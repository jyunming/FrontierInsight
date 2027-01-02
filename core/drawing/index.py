"""Which object is seen where.  Draws an index picture of the scene (every triangle, with depth), so that the record knows
what is really visible, contents can be spread inside a body, and hidden edges can be dashed.  Also the final render."""
import json
import math
import os
import bpy
import numpy as np
import parts
from view import even

PPM = 5.0          # index picture: pixels per mm


def triangles(o):
    """World corners (T x 3 x 3) of an object as rendered."""
    ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    me.calc_loop_triangles()
    co, tr = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loop_triangles) * 3, np.int32)
    me.vertices.foreach_get("co", co)
    me.loop_triangles.foreach_get("vertices", tr)
    ev.to_mesh_clear()
    M = np.array(o.matrix_world)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    return co[tr.reshape(-1, 3)], co


def raster(o):
    """Near and far depth of an object in its window of the index picture: (x0, y0, near, far, triangles, points)."""
    V, key = parts.VIEW, ("raster", o.name, o.data.name)
    if key in parts._store:
        return parts._store[key]
    t, co = triangles(o)
    W, H = int(V.w * PPM), int(V.h * PPM)
    d = co - V.mid
    pg = np.c_[V.w / 2 + d @ V.right, V.h / 2 + d @ V.up]
    q = t - V.mid
    X, Y, Z = (V.w / 2 + q @ V.right) * PPM, (V.h / 2 + q @ V.up) * PPM, q @ V.back
    ax, bx = np.maximum(np.ceil(X.min(1) - .5), 0).astype(int), np.minimum(np.floor(X.max(1) - .5), W - 1).astype(int)
    ay, by = np.maximum(np.ceil(Y.min(1) - .5), 0).astype(int), np.minimum(np.floor(Y.max(1) - .5), H - 1).astype(int)
    den = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    ok = (bx >= ax) & (by >= ay) & (np.abs(den) > 1e-9)
    if not ok.any():
        parts._store[key] = None, pg, co
        return parts._store[key]
    X, Y, Z, ax, bx, ay, by, den = (k[ok] for k in (X, Y, Z, ax, bx, ay, by, den))
    x0, y0, w, h = ax.min(), ay.min(), bx.max() - ax.min() + 1, by.max() - ay.min() + 1
    near, far = np.full(w * h, -np.inf), np.full(w * h, np.inf)
    bw, bh = (2 ** np.ceil(np.log2(k + 1)).astype(int) for k in (bx - ax, by - ay))      # triangles of like size together
    for kw, kh in np.unique(np.c_[bw, bh], axis=0):
        idx = np.nonzero((bw == kw) & (bh == kh))[0]
        oy, ox = np.divmod(np.arange(kw * kh), kw)
        for c in np.array_split(idx, max(1, len(idx) * kw * kh // 1000000)):
            px, py = ax[c][:, None] + ox, ay[c][:, None] + oy
            u, v = px + .5 - X[c, :1], py + .5 - Y[c, :1]
            e1x, e1y, e2x, e2y = (A[c, j:j + 1] - A[c, :1] for j in (1, 2) for A in (X, Y))
            l1, l2 = (u * e2y - v * e2x) / den[c][:, None], (v * e1x - u * e1y) / den[c][:, None]
            i = (l1 >= -1e-6) & (l2 >= -1e-6) & (l1 + l2 <= 1 + 1e-6) & (px <= bx[c][:, None]) & (py <= by[c][:, None])
            z = Z[c, :1] + l1 * (Z[c, 1:2] - Z[c, :1]) + l2 * (Z[c, 2:3] - Z[c, :1])
            p = ((py - y0) * w + px - x0)[i]
            np.maximum.at(near, p, z[i])
            np.minimum.at(far, p, z[i])
    parts._store[key] = (x0, y0, near.reshape(h, w), far.reshape(h, w)), pg, co
    return parts._store[key]


def cover(o):
    m = o.data.materials[0] if o.data.materials else None
    return list(m["cover"]) if m and "cover" in m else [1, 1]


def page_map(objs, fill=-np.inf, far=False, opaque=False):
    """Nearest (or farthest) depth of a set of objects over the whole page."""
    V = parts.VIEW
    out = np.full((int(V.h * PPM), int(V.w * PPM)), np.inf if far else -np.inf)
    for o in objs:
        r = raster(o)[0] if not opaque or min(cover(o)) > .95 else None
        if r:
            x, y, n, f = r
            a = out[y:y + n.shape[0], x:x + n.shape[1]]
            (np.minimum if far else np.maximum)(a, f if far else n, out=a)
    return out


def grow(area, r):
    """Area made wider by r pixels."""
    out, k = area.copy(), int(math.ceil(r))
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            if dx * dx + dy * dy <= r * r + .5:
                a = np.roll(np.roll(area, dy, 0), dx, 1)
                out |= a
    return out


def family(name):
    """The latest object of that name with all its parts."""
    top = [it for it in parts.ITEMS if it["name"] == name]
    if not top:
        raise ValueError(f"no object is named {name!r}; there are: {sorted({it['name'] for it in parts.ITEMS})}")
    ids, objs = {top[-1]["id"]}, []
    for it in parts.ITEMS:
        if it["id"] in ids or it["part_of"] in ids:
            ids.add(it["id"])
            objs += it["objs"]
    return objs, top[-1]


def fill(n, body, r, gap=0.5, keep_off=(), taken=(), seed=1):
    """n places inside the named body, spread evenly on the page, never one over the other, and spread in depth.
    r = radius of one piece (half its length when it is long); gap = free room between two.
    keep_off = names of things to stay clear of; taken = [(point, r)...] of pieces already there."""
    V, s = parts.VIEW, float(np.linalg.norm(parts._now()[:3, 0]))
    I = np.linalg.inv(parts._now())
    rr, gg = r * s, gap * s
    own = family(body)[1]["objs"]
    near, far = page_map(own), page_map(own, far=True)
    a, b = np.full_like(near, np.inf), np.full_like(near, -np.inf)         # where the middle of a piece may lie, wall to wall
    for q in (0, .4, .75, 1):
        lift = rr * math.sqrt(1 - q * q)
        for t in np.linspace(0, 2 * math.pi, 1 if q == 0 else 13)[:12]:
            move = (round(rr * PPM * q * math.sin(t)), round(rr * PPM * q * math.cos(t)))
            np.minimum(a, np.roll(near, move, (0, 1)) - lift, out=a)
            np.maximum(b, np.roll(far, move, (0, 1)) + lift, out=b)
    a, b = a - .25 * s, b + .25 * s
    ok = a > b
    for k in keep_off:
        ok &= ~grow(np.isfinite(page_map(family(k)[0])), (rr + .2 * s) * PPM)
    yy, xx = np.nonzero(ok)
    w = [(*V.proj((parts._now() @ [*p, 1])[:3]), q * s + gg / 2) for p, q in taken]
    pts = even(n, np.c_[(xx + .5) / PPM, (yy + .5) / PPM], rr + gg / 2, w, seed)
    out = []
    for i, (x, y) in enumerate(pts):
        j = int(y * PPM), int(x * PPM)
        d = a[j] + (b[j] - a[j]) * ((i * .618 + .3) % 1)
        out.append(tuple(float(q) for q in (I @ [*V.unproj(x, y, d), 1])[:3]))
    return out


# ---------------------------------------------------------------- edges
def lines(lns, r, col, front, it):
    if not lns:
        return
    cu = bpy.data.curves.new("edge", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = "3D", r, 1, True
    for ln in lns:
        q = np.array(ln) + parts.VIEW.back * front
        s = cu.splines.new("POLY")
        s.points.add(len(q) - 1)
        s.points.foreach_set("co", np.c_[q, np.ones(len(q))].ravel())
    cu.materials.append(parts.flat(col))
    o = bpy.data.objects.new("edge", cu)
    o.visible_shadow = False
    bpy.context.scene.collection.objects.link(o)
    o["edge_of"] = it["id"] if it else 0


def chain(seg):
    """Joins pieces that share an end, so that dashes run on round a curve."""
    key = lambda p: tuple(np.round(p, 2))
    ends, used, out = {}, set(), []
    for i, (a, b) in enumerate(seg):
        for p in (a, b):
            ends.setdefault(key(p), []).append(i)
    for i, (a, b) in enumerate(seg):
        if i in used:
            continue
        used.add(i)
        ln = [a, b]
        for turn in (0, 1):
            while True:
                nxt = [j for j in ends[key(ln[-1])] if j not in used]
                if len(ends[key(ln[-1])]) != 2 or not nxt:
                    break
                used.add(nxt[0])
                p, q = seg[nxt[0]]
                ln.append(q if key(p) == key(ln[-1]) else p)
            ln.reverse()
        out.append(ln)
    return out


def dashes(ln, on, off):
    q = np.array(ln, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    at = lambda t: [np.interp(t, s, q[:, i]) for i in range(3)]
    n = max(1, round((s[-1] + off) / (on + off)))
    k = s[-1] / (n - off / (on + off))
    return [[at(k * i + k * on / (on + off) * j / 4) for j in range(5)] for i in range(n)]


# ---------------------------------------------------------------- record
def record(stem):
    """stem.json: every named object, its count, place, size and the share of it that is seen; stem.npz: the index picture."""
    V = parts.VIEW
    W, H = int(V.w * PPM), int(V.h * PPM)
    pix, dep, cov, own, stats = [], [], [], [], {}
    loose = [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVE") and "item" not in o and "edge_of" not in o]
    for it in parts.ITEMS + [dict(id=0, name="(no name)", kind="", part_of=0, objs=loose, hidden_ok=True, frame=np.eye(4))]:
        lo, hi, on, tot = np.full(3, np.inf), np.full(3, -np.inf), 0, 0
        I = np.linalg.inv(it["frame"])
        for o in it["objs"]:
            r, pg, co = raster(o)
            tr = V.shear(co, -1) @ I[:3, :3].T + I[:3, 3]
            lo, hi = np.minimum(lo, tr.min(0)), np.maximum(hi, tr.max(0))
            on += ((pg[:, 0] >= 0) & (pg[:, 0] <= V.w) & (pg[:, 1] >= 0) & (pg[:, 1] <= V.h)).sum()
            tot += len(pg)
            if r is None:
                continue
            x, y, n, f = r
            c = cover(o)
            j, i = np.nonzero(np.isfinite(n))
            p = (y + j) * W + x + i
            for d, k in ((n[j, i], c[0]),) if min(c) > .95 else ((n[j, i], c[0]), (f[j, i] - 1e-3, c[1])):
                pix.append(p), dep.append(d), cov.append(np.full(len(p), k)), own.append(np.full(len(p), it["id"]))
        stats[it["id"]] = (lo, hi, on / max(tot, 1), tot)
    pix, dep, cov, own = (np.concatenate(q) for q in (pix, dep, cov, own))
    s = np.lexsort((-dep, pix))
    pix, cov, own = pix[s], cov[s], own[s]
    lc = np.log1p(-np.minimum(cov, .9999))
    cum = np.cumsum(lc) - lc
    first = np.r_[True, pix[1:] != pix[:-1]]
    open_ = np.exp(cum - cum[np.maximum.accumulate(np.where(first, np.arange(len(pix)), 0))])
    key = own.astype(np.int64) * (W * H) + pix
    u, i, inv = np.unique(key, return_index=True, return_inverse=True)
    clear_ = open_[i]                                             # what of the light from the object gets to the reader
    share = np.bincount(inv, open_ * cov)                         # how much of the pixel's colour is the object's
    uo, up = (u // (W * H)).astype(np.uint16), (u % (W * H)).astype(np.uint32)
    top = np.zeros(W * H, np.uint16)
    b = np.lexsort((share, up))
    last = np.r_[up[b][1:] != up[b][:-1], True]
    top[up[b][last]] = np.where(share[b][last] > .04, uo[b][last], 0)
    np.savez_compressed(stem + ".npz", top=top.reshape(H, W), obj=uo, pix=up, clear=(clear_ * 250).astype(np.uint8), share=(np.minimum(share, 1) * 250).astype(np.uint8))
    unit, mm = (V.unit if V.unit else ("mm on paper", 1.0))
    groups = {}
    for it in parts.ITEMS:
        lo, hi, on, tot = stats[it["id"]]
        if not tot:
            it_kids = [k for k in parts.ITEMS if k["part_of"] == it["id"]]
            if not it_kids:
                continue
            lo, hi, on = np.min([stats[k["id"]][0] for k in it_kids], 0), np.max([stats[k["id"]][1] for k in it_kids], 0), 1.0
        ids = {it["id"]} if tot else {k["id"] for k in it_kids}
        m = np.isin(uo, list(ids))
        see = m & (clear_ >= .4)
        q = up[see] if see.any() else up[m]
        x, y = (q % W + .5) / PPM, (q // W + .5) / PPM
        g = groups.setdefault(it["name"], dict(name=it["name"], kind=it["kind"], count=0, each=[]))
        g["count"] += 1
        front = [parts.ITEMS[k - 1]["name"] for k in np.unique(top[up[m & (clear_ < .4)]]) if k] if (m & (clear_ < .4)).any() else []
        g["each"].append(dict(id=it["id"], part_of=it["part_of"], copy_of=it.get("copy_of"), at=[round(float(k) / mm, 2) for k in (lo + hi) / 2], size=[round(float(k) / mm, 3) for k in hi - lo],
                              box=[[round(float(k), 3) for k in q] for q in (lo, hi)], frame=np.round(it["frame"], 5).tolist(), made_of=it["made"], axis_mm=_on_page(it["axis"]),
                              page_mm=[round(float(k), 1) for k in (x.min(), y.min(), x.max(), y.max())] if len(q) else None,
                              visible=round(float(see.sum() / max(1, m.sum())), 2), seen_mm2=round(float(see.sum()) / PPM ** 2, 1), on_page=round(float(on), 2), covered_by=front, hidden_ok=it["hidden_ok"]))
    view = dict(right=V.right.tolist(), up=V.up.tolist(), mid=V.mid.tolist(), oblique=V.oblique)
    json.dump(dict(page_mm=[V.w, V.h], pixels_per_mm=PPM, view=view, unit=unit, mm_per_unit=mm, unnamed_parts=len(loose), objects=list(groups.values())),
              open(stem + ".json", "w", encoding="utf8"), indent=1, ensure_ascii=False)


def _on_page(line):
    """Page points of a line in the scene."""
    V = parts.VIEW
    return None if line is None else [[round(float(q), 2) for q in (V.w / 2 + (p - V.mid) @ V.right, V.h / 2 + (p - V.mid) @ V.up)] for p in line]


# ---------------------------------------------------------------- render
def pick_device():
    p = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            found = p.get_devices_for_type(kind)
        except (TypeError, ValueError):           # a kind this build does not have
            continue
        if found:
            p.compute_device_type = kind
            for d in found:
                d.use = d.type == kind
            return kind
    return "CPU"


def render(path, dpi, samples=32, threads=3, device="auto"):
    """Fast final render: graphics chip when there is one, few samples, colour and open page both cleaned of grain."""
    sc, V = bpy.context.scene, parts.VIEW
    r, c = sc.render, sc.cycles
    r.engine = "CYCLES"
    kind = pick_device() if device == "auto" else "CPU"
    chip = kind != "CPU"
    c.device = "GPU" if chip else "CPU"
    r.threads_mode, r.threads = "FIXED", threads
    c.seed, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = 0, samples, True, 0.02
    c.time_limit = 42 if chip else 75                          # seconds; what is drawn by then is cleaned of grain and kept
    dpi = dpi if chip else min(dpi, 300)                       # without a graphics chip a finer picture takes longer than three minutes
    c.use_denoising, c.denoiser, c.denoising_use_gpu = True, "OPENIMAGEDENOISE", chip
    c.denoising_quality = "HIGH" if chip else "BALANCED"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.min_light_bounces = 8, 3, 3, 2
    c.transparent_max_bounces, c.min_transparent_bounces = 48, 24
    c.caustics_reflective = c.caustics_refractive = False
    r.film_transparent = True
    r.compositor_device, r.compositor_denoise_device = "CPU", "GPU" if chip else "CPU"
    g = bpy.data.node_groups.new("page", "CompositorNodeTree")
    g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    sc.compositing_node_group, r.use_compositing = g, True
    a, d, s, o = (g.nodes.new(q) for q in ("CompositorNodeRLayers", "CompositorNodeDenoise", "CompositorNodeSetAlpha", "NodeGroupOutput"))
    d.inputs["HDR"].default_value = False
    s.inputs["Type"].default_value = "Replace Alpha"
    for q, w in ((a.outputs["Alpha"], d.inputs["Image"]), (a.outputs["Image"], s.inputs["Image"]), (d.outputs[0], s.inputs["Alpha"]), (s.outputs[0], o.inputs[0])):
        g.links.new(q, w)
    r.resolution_x, r.resolution_y, r.resolution_percentage = round(V.w / 25.4 * dpi), round(V.h / 25.4 * dpi), 100
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGBA", "8"
    r.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)
    return kind
