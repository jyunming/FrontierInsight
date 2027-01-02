"""The finish of the render, put on after the record is written, so that no place, name or size in the record depends on it:
curves get as many pieces as their size on paper needs, true edges get a fine bevel that catches the light, outlines are thin and tinted."""
import math
import bmesh
import bpy
import numpy as np
import index
import parts
from smooth import CURVE, smooth_line, unit

FINE = .008              # mm on paper that a drawn curve may lie off the true one
BEVEL = .17              # mm on paper, at most; less on thin parts
SAME = 16                # two colours closer than this (CIE Lab) on flush bodies are steps of one gradient
HAIR = .012              # mm on paper between a see-through body and what it touches
LINE = .62               # part of the asked width of an outline that is drawn
MOST = 260000            # faces of one mesh


def finish():
    datas = {}
    joints = flush()
    for o in [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVE") and "item" in o or o.type == "MESH" and "edge_of" not in o]:
        datas.setdefault(o.data.name, []).append(o)
    for obs in datas.values():
        s = max(float(np.linalg.norm(np.array(o.matrix_world)[:3, 0])) for o in obs)
        if obs[0].type == "CURVE":
            finer_rod(obs[0].data, s)
        else:
            finer_body(obs, s, joints)
    outlines()


def lab(col):
    x = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]) @ np.array(parts.lin(col)[:3]) / (.9505, 1, 1.089)
    f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def flush():
    """Edges where two bodies of nearly one colour lie flush against each other: one body drawn in slices, so no bevel there.  (object, edge) pairs by name."""
    at, plain = {}, {m.name: k[1] for k, m in parts._mats.items() if k[0] == "solid"}
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and "item" in o and o.data.materials and 0 < len(o.data.edges) < 400 and o.data.materials[0] and o.data.materials[0].name in plain:
            v = np.array([v.co for v in o.data.vertices], float)
            M = np.array(o.matrix_world)
            v = np.round((v @ M[:3, :3].T + M[:3, 3]) / .02).astype(int)
            t = lab(plain[o.data.materials[0].name])
            for e in o.data.edges:
                a, b = sorted(tuple(v[k]) for k in e.vertices)
                at.setdefault((a, b), []).append((o.data.name, tuple(sorted(e.vertices)), t))
    out = set()
    for L in at.values():
        for n, e, t in L:
            if any(m != n and np.linalg.norm(t - u) < SAME for m, _, u in L):
                out.add((n, e))
    return out


# ---------------------------------------------------------------- lines of points
def finer_rod(cu, s):
    r = cu.bevel_depth
    if r <= 0:
        return
    cu.bevel_resolution = int(min(14, max(4, math.pi / math.sqrt(2 * FINE / max(r * s, FINE)) / 2)))
    lines = []
    for sp in cu.splines:
        q = np.empty(len(sp.points) * 4, np.float32)
        sp.points.foreach_get("co", q)
        q = q.reshape(-1, 4)[:, :3].astype(float)
        if "given" in cu:
            q = np.array(cu["given"], float).reshape(-1, 3)
        q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > max(1e-6, .01 * r)]]
        closed = sp.use_cyclic_u
        if not closed and len(q) > 4 and np.linalg.norm(q[0] - q[-1]) < .25 * r + 1e-4:
            q, closed = q[:-1], True
        lines.append((smooth_line(q, closed, FINE / s, r, cu.get("corner")), closed))
    cu.splines.clear()
    for q, closed in lines:
        rad = np.ones(len(q))
        if not closed and len(q) > 1:                          # ends with a fine round rim
            e = min(.3 * r, .2 / s, .3 * np.linalg.norm(q[1] - q[0]), .3 * np.linalg.norm(q[-1] - q[-2]))
            a = np.linspace(0, math.pi / 2, 6)
            k = e - e * np.cos(a)
            ra = (r - e + e * np.sin(a)) / r
            u, w = unit(q[1] - q[0]), unit(q[-2] - q[-1])
            k, x = k[:, None], (e * (1 - np.cos(a)))[:, None]
            q = np.concatenate([q[0] + u * x, q[1:-1], (q[-1] + w * x)[::-1]])
            rad = np.concatenate([ra, rad[1:-1], ra[::-1]])
        sp = cu.splines.new("POLY")
        sp.points.add(len(q) - 1)
        sp.points.foreach_set("co", np.c_[q, np.ones(len(q))].ravel())
        sp.points.foreach_set("radius", rad)
        sp.use_cyclic_u, sp.use_smooth = closed, True


# ---------------------------------------------------------------- bodies
class Net:
    """A mesh as plain arrays."""

    def __init__(self, me):
        n = len(me.vertices)
        self.v = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", self.v)
        self.v = self.v.reshape(-1, 3).astype(float)
        self.lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", self.lv)
        self.ls, self.lt, self.mat = (np.empty(len(me.polygons), np.int32) for _ in range(3))
        me.polygons.foreach_get("loop_start", self.ls)
        me.polygons.foreach_get("loop_total", self.lt)
        me.polygons.foreach_get("material_index", self.mat)
        self.smooth = np.empty(len(me.polygons), bool)
        me.polygons.foreach_get("use_smooth", self.smooth)
        self.extra = {}
        for a in me.attributes:
            if a.domain == "POINT" and a.data_type in ("FLOAT_VECTOR", "FLOAT_COLOR") and a.name != "position":
                w, k = (3, "vector") if a.data_type == "FLOAT_VECTOR" else (4, "color")
                q = np.empty(n * w, np.float32)
                a.data.foreach_get(k, q)
                self.extra[a.name] = q.reshape(-1, w).astype(float), a.data_type, k
        self.weld_edges()

    def weld_edges(self):
        """Edges: (a, b) with a < b, the faces beside each, and for every corner the edge that starts there."""
        F = np.repeat(np.arange(len(self.ls)), self.lt)
        nx = np.arange(len(self.lv)) + 1
        nx[self.ls + self.lt - 1] = self.ls
        a, b = self.lv, self.lv[nx]
        key = np.minimum(a, b).astype(np.int64) * (len(self.v) + 1) + np.maximum(a, b)
        u, i, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        self.le, self.face, self.nx = inv, F, nx
        self.e = np.c_[np.minimum(a, b)[i], np.maximum(a, b)[i]]
        self.cnt = cnt
        o = np.argsort(inv, kind="stable")
        st = np.r_[0, np.cumsum(cnt)[:-1]]
        self.c1, self.c2 = o[st], np.where(cnt > 1, o[np.minimum(st + 1, len(o) - 1)], -1)        # the two corners that start the edge
        # Newell normals
        p, q = self.v[a], self.v[b]
        N = np.cross(p, q)
        self.nf = np.stack([np.bincount(F, N[:, k], len(self.ls)) for k in range(3)], 1) / 2
        self.area = np.linalg.norm(self.nf, axis=1)
        self.nf = self.nf / np.maximum(self.area, 1e-15)[:, None]
        f1, f2 = F[self.c1], F[self.c2]
        self.turn = np.where(cnt == 2, np.degrees(np.arccos(np.clip((self.nf[f1] * self.nf[f2]).sum(1), -1, 1))), 180.0)
        self.f1, self.f2 = f1, np.where(cnt > 1, f2, -1)

    def set_sharp(self):
        """Smooth over an edge when both faces are round there; also in a body given with plain faces when it is a strip of small bends."""
        both = self.cnt == 2
        sm = both & self.smooth[self.f1] & self.smooth[self.f2] & (self.turn < 35)
        bend = both & ~sm & (self.turn > .3) & (self.turn < 25)
        lab = np.arange(len(self.e))
        if bend.any():
            idx = np.nonzero(bend)[0]
            for _ in range(200):                             # bends joined through a common face form one strip
                old = lab[idx].copy()
                low = np.full(len(self.ls), len(self.e))
                np.minimum.at(low, self.f1[idx], lab[idx])
                np.minimum.at(low, self.f2[idx], lab[idx])
                lab[idx] = np.minimum(low[self.f1[idx]], low[self.f2[idx]])
                if (lab[idx] == old).all():
                    break
            n = np.bincount(lab[idx], minlength=len(self.e))
            sm[idx] |= n[lab[idx]] >= 4
        sm |= both & (self.turn <= .3)
        self.sharp = ~sm

    def corner_normals(self):
        """Normal at each corner: mean of the faces round the point up to the next sharp edge, large faces first."""
        lab = np.arange(len(self.lv))
        e = np.nonzero(~self.sharp)[0]
        c1, c2 = self.c1[e], self.c2[e]
        # at each of its two points a smooth edge joins two corners
        same = self.lv[c1] == self.lv[c2]
        A = np.r_[c1, self.nx[c1]]
        B = np.r_[np.where(same, c2, self.nx[c2]), np.where(same, self.nx[c2], c2)]
        for _ in range(400):
            m = np.minimum(lab[A], lab[B])
            old = lab.copy()
            np.minimum.at(lab, A, m)
            np.minimum.at(lab, B, m)
            lab = lab[lab]
            if (lab == old).all():
                break
        w = (self.area[self.face])[:, None] * self.nf[self.face]
        S = np.stack([np.bincount(lab, w[:, k], len(lab)) for k in range(3)], 1)
        n = unit(S[lab])
        worst = np.ones(len(lab))
        np.minimum.at(worst, lab, (n * self.nf[self.face]).sum(1))
        self.tip = worst[lab] < .8                            # the faces round this point look far apart: a tip (of a cone), which has no normal
        return n

    def crease_tangents(self):
        """{for each sharp edge, the tangents at its two points, when the crease is a sampled curve}."""
        E = np.nonzero(self.sharp)[0]
        ta, tb = np.full((len(self.e), 3), np.nan), np.full((len(self.e), 3), np.nan)
        if not len(E):
            return ta, tb
        a, b = self.e[E].T
        deg = np.bincount(np.r_[a, b], minlength=len(self.v))
        ends = np.r_[a, b]
        o = np.argsort(ends, kind="stable")
        st = np.searchsorted(ends[o], np.arange(len(self.v)))
        two = np.nonzero(deg == 2)[0]
        x, y = o[st[two]] % len(E), o[st[two] + 1] % len(E)            # the two creases that meet at the point
        far = lambda k, p: self.e[E[k]].sum(1) - p
        pa, pb = self.v[far(x, two)], self.v[far(y, two)]
        d1, d2 = self.v[two] - pa, pb - self.v[two]
        l1, l2 = np.linalg.norm(d1, axis=1)[:, None], np.linalg.norm(d2, axis=1)[:, None]
        c = (d1 * d2).sum(1) / np.maximum((l1 * l2)[:, 0], 1e-15)
        bend = np.degrees(np.arccos(np.clip(c, -1, 1)))
        ok = bend < CURVE
        t = np.full((len(self.v), 3), np.nan)
        t[two[ok]] = unit(d1 / np.maximum(l1, 1e-12) * l2 + d2 / np.maximum(l2, 1e-12) * l1)[ok]
        bends, both, way = np.zeros(len(self.v)), np.zeros(len(self.v)), np.zeros((len(self.v), 3))
        bends[two[ok]], both[two[ok]] = bend[ok], (l1 + l2)[ok, 0]
        way[two[ok]] = unit(unit(d2) - unit(d1))[ok]               # to which side it bends
        # a crease piece is bent when a like bend, to the same side, goes on at both of its points and it is not a long straight piece between two of them
        L = np.linalg.norm(self.v[b] - self.v[a], axis=1)
        on = (bends[a] > .2) & (bends[b] > .2) & ((way[a] * way[b]).sum(1) > .3) & (L < 2.2 * np.minimum(both[a] - L, both[b] - L)) & (np.maximum(bends[a], bends[b]) < 4.5 * np.minimum(bends[a], bends[b]) + 1)
        end = ((bends[a] > .2) | (bends[b] > .2)) & ~on                # the last piece of an arc: as in a circle, when it is as short as the others
        med = np.median(L[on]) if on.any() else 0
        near = np.zeros(len(self.v), bool)
        near[np.r_[a[on], b[on]]] = True
        end &= (L < 1.7 * med) & (near[a] | near[b])
        d = unit(self.v[b] - self.v[a])
        for T, me, other in ((ta, a, b), (tb, b, a)):
            q = t[me] * np.sign((t[me] * d).sum(1))[:, None]
            r = t[other] * np.sign((t[other] * d).sum(1))[:, None]
            mirror = 2 * (r * d).sum(1)[:, None] * d - r
            T[E] = np.where(on[:, None], q, np.where(end[:, None], np.where((bends[me] > .2)[:, None], q, mirror), np.nan))
        return ta, tb

    def middles(self):
        """The middle of each edge, moved out to the round body it stands for; and how far at most."""
        a, b = self.e.T
        A, B = self.v[a], self.v[b]
        m, shift = (A + B) / 2, np.zeros_like(A)
        nc = self.corner_normals()
        s = ~self.sharp
        c = self.c1
        first = self.lv[c] == a
        na, nb = nc[np.where(first, c, self.nx[c])], nc[np.where(first, self.nx[c], c)]
        da, db = ((m - A) * na).sum(1)[:, None], ((m - B) * nb).sum(1)[:, None]
        pa, pb = self.tip[np.where(first, c, self.nx[c])][:, None], self.tip[np.where(first, self.nx[c], c)][:, None]
        shift[s] = (-np.where(pa, 0, np.where(pb, .5, .25)) * da * na - np.where(pb, 0, np.where(pa, .5, .25)) * db * nb)[s]
        ta, tb = self.crease_tangents()
        k = self.sharp & np.isfinite(ta[:, 0]) & np.isfinite(tb[:, 0])
        L = np.linalg.norm(B - A, axis=1)[:, None]
        shift[k] = (L / 8 * (ta - tb))[k]
        h = np.linalg.norm(shift, axis=1)
        far = h > .2 * L[:, 0]
        shift[far] = 0
        return m + shift, float(h[~far].max(initial=0))

    def split(self, mid):
        """Every edge cut at its middle; triangles and squares into four, larger faces keep their shape."""
        nv, ne = len(self.v), len(self.e)
        quad, tri = self.lt == 4, self.lt == 3
        big = ~(quad | tri)
        c = self.ls[quad][:, None] + np.arange(4)
        lv, le = self.lv, self.le + nv
        mean = lambda X, M: M[self.le[c]].sum(1) / 2 - X[lv[c]].sum(1) / 4
        cen = mean(self.v, mid)
        new = Net.__new__(Net)
        new.extra = {k: (np.concatenate([x, (x[self.e[:, 0]] + x[self.e[:, 1]]) / 2, x[lv[c]].mean(1)]), t, w) for k, (x, t, w) in self.extra.items()}
        new.v = np.concatenate([self.v, mid, cen])
        ci = np.arange(len(c)) + nv + ne
        F4 = np.concatenate([np.stack([lv[c[:, k]], le[c[:, k]], ci, le[c[:, k - 1]]], 1) for k in range(4)]) if len(c) else np.zeros((0, 4), int)
        t = self.ls[tri][:, None] + np.arange(3)
        F3 = np.concatenate([np.stack([lv[t[:, k]], le[t[:, k]], le[t[:, k - 1]]], 1) for k in range(3)] + [le[t]]) if len(t) else np.zeros((0, 3), int)
        bl, bn, bi = [], [], np.nonzero(big)[0]
        for i in bi:
            j = np.arange(self.ls[i], self.ls[i] + self.lt[i])
            bl.append(np.stack([lv[j], le[j]], 1).ravel())
            bn.append(2 * len(j))
        new.lv = np.concatenate([F4.ravel(), F3.ravel()] + bl).astype(np.int32)
        new.lt = np.r_[np.full(len(F4), 4), np.full(len(F3), 3), np.array(bn, int)].astype(np.int32)
        new.ls = np.r_[0, np.cumsum(new.lt)[:-1]].astype(np.int32)
        pick = lambda x: np.concatenate([np.tile(x[quad], 4), np.tile(x[tri], 4), x[bi]])
        new.mat, new.smooth = pick(self.mat), pick(self.smooth)
        new.weld_edges()
        # an edge stays sharp in both halves; all new edges inside a face are smooth
        key = lambda a, b: np.minimum(a, b).astype(np.int64) * (len(new.v) + 1) + np.maximum(a, b)
        E = np.nonzero(self.sharp)[0]
        half = lambda E: np.r_[key(self.e[E, 0], E + nv), key(self.e[E, 1], E + nv)]
        mine = key(new.e[:, 0], new.e[:, 1])
        new.sharp = np.isin(mine, half(E)) | (new.cnt != 2)
        new.joint = np.isin(mine, half(np.nonzero(self.joint)[0]))
        return new

    def write(self, me):
        """Back into a Blender mesh that keeps its name and materials."""
        me.clear_geometry()
        me.vertices.add(len(self.v))
        me.vertices.foreach_set("co", self.v.astype(np.float32).ravel())
        me.loops.add(len(self.lv))
        me.loops.foreach_set("vertex_index", self.lv)
        me.polygons.add(len(self.ls))
        me.polygons.foreach_set("loop_start", self.ls)
        me.polygons.foreach_set("material_index", self.mat)
        me.update(calc_edges=True)
        me.polygons.foreach_set("use_smooth", np.ones(len(self.ls), bool))
        for k, (x, t, w) in self.extra.items():
            me.attributes.new(k, t, "POINT").data.foreach_set(w, x.astype(np.float32).ravel())
        e = np.empty(len(me.edges) * 2, np.int32)
        me.edges.foreach_get("vertices", e)
        e = np.sort(e.reshape(-1, 2), 1)
        key = lambda e: e[:, 0].astype(np.int64) * (len(self.v) + 1) + e[:, 1]
        k = key(self.e)
        at = np.searchsorted(k, key(e))
        at = np.minimum(at, len(k) - 1)
        me.edges.foreach_set("use_edge_sharp", self.sharp[at])
        w = self.sharp[at] & (self.cnt[at] == 2) & (self.turn[at] > 38) & ~self.joint[at]
        if w.any():
            me.attributes.new("bevel_weight_edge", "FLOAT", "EDGE").data.foreach_set("value", w.astype(np.float32))
        return bool(w.any())


def finer_body(obs, s, joints=()):
    me = obs[0].data
    if not len(me.polygons):
        return
    own = [m.type for m in obs[0].modifiers]
    if "BEVEL" in own:                                         # a block that was asked for with round edges
        for o in obs:
            o.modifiers["b"].segments = 10
        return
    if len(me.polygons) > MOST / 3:
        return
    net = Net(me)
    net.set_sharp()
    net.joint = np.array([(me.name, tuple(int(k) for k in e)) in joints for e in net.e], bool) if joints else np.zeros(len(net.e), bool)
    for _ in range(4):
        mid, off = net.middles()
        if off * s < FINE or len(net.ls) * 4 > MOST:
            break
        net = net.split(mid)
    cov = min(index.cover(obs[0]))
    if cov < .95 and (net.cnt == 2).all():                    # its faces leave those of the bodies it touches by a hair: two faces in one place are drawn as streaks
        n = net.corner_normals()
        k = np.unique(np.c_[net.lv, np.round(n * 50)], axis=0, return_index=True)[1]
        net.v -= HAIR / s * np.stack([np.bincount(net.lv[k], n[k, i], len(net.v)) for i in range(3)], 1)
    hard = net.write(me)
    if net.joint.any():                                        # no light and dark within one slice
        me.use_auto_texspace, me.texspace_size = False, (1e4, 1e4, 1e4)
    plain = me.materials and me.materials[0] and me.materials[0].get("flat")
    size = (net.v.max(0) - net.v.min(0)) * s
    thin = float(np.sort(size)[0]) if len(obs) else 0
    w = min(BEVEL, .09 * thin if thin > 1e-3 else 0)
    for o in obs:
        if hard and not plain and cov > .95 and w > .02:
            m = o.modifiers.new("edge", "BEVEL")
            m.limit_method, m.width, m.segments, m.use_clamp_overlap, m.harden_normals = "WEIGHT", w / s, 3, True, False
            m.miter_outer = "MITER_ARC"
        m = o.modifiers.new("n", "WEIGHTED_NORMAL")
        m.keep_sharp, m.weight = True, 50


# ---------------------------------------------------------------- outlines
def outlines(dash=(1.2, .8)):
    """Outlines asked for with edge=: thin and tinted round a solid body, its inner edges left to light and bevel; all edges of a see-through body.
    Hidden edges dashed or pale, when asked for."""
    V = parts.VIEW
    if not parts.EDGES:
        return
    wall = index.page_map([o for it in parts.ITEMS for o in it["objs"]], opaque=True)
    pad = np.pad(wall, 1, constant_values=-np.inf)
    H, W = wall.shape
    low = np.min([pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)
    for o, col, pt, hidden in parts.EDGES:
        net = net_of(o)
        if net is None:
            continue
        thin = min(index.cover(o)) < .95
        rim, inner, rear = contour(net, V.back)
        ask = thin or hidden
        lo = low
        if hidden == "others":
            lo = index.page_map([q for it in parts.ITEMS for q in it["objs"] if q is not o], opaque=True)
        seen, dark = [rim], []
        if ask:
            seg = np.concatenate([rim, inner, rear]) if len(rear) else np.concatenate([rim, inner])
            back = np.r_[np.zeros(len(rim) + len(inner), bool), np.full(len(rear), hidden != "others")]
            m = seg.mean(1) - V.mid
            # long edges in pieces, each seen or not
            n = np.maximum(1, (np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) / .3).astype(int))
            i = np.repeat(np.arange(len(seg)), n)
            k = np.arange(len(i)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
            d = (seg[i, 1] - seg[i, 0]) / n[i][:, None]
            a = seg[i, 0] + d * k[:, None]
            b = a + d
            m = (a + b) / 2 - V.mid
            ix = np.clip(((V.w / 2 + m @ V.right) * index.PPM).astype(int), 0, W - 1)
            iy = np.clip(((V.h / 2 + m @ V.up) * index.PPM).astype(int), 0, H - 1)
            hid = (lo[iy, ix] > m @ V.back + .3) | back[i]
            P = np.stack([a, b], 1)
            seen, dark = [P[~hid]], joined(P, hid, i)
        it = next((i for i in parts.ITEMS if i["id"] == o.get("item", 0)), None)
        w = pt * parts.PT * LINE
        tint = col if thin else parts.shade(col, .12)
        ribbons(np.concatenate(seen), w, tint, .12, it)
        if hidden and dark:
            c = index.chain(dark)
            if hidden != "pale":
                c = [q for ln in c for q in index.dashes(ln, *dash)]
            index.lines(c, w * .45, parts.shade(col, .35) if hidden == "pale" else col, .12 if thin else 400, it)
    parts.EDGES.clear()


def joined(P, hid, i):
    """Hidden pieces of one edge put together again."""
    out, j, n = [], 0, len(P)
    while j < n:
        if hid[j]:
            k = j
            while k + 1 < n and hid[k + 1] and i[k + 1] == i[j]:
                k += 1
            out.append((P[j, 0], P[k, 1]))
            j = k
        j += 1
    return out


def net_of(o):
    """The fine body of an object in the scene, without its bevel."""
    if o.type == "CURVE":
        ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = bpy.data.meshes.new_from_object(ev)
        bm = bmesh.new()                                       # its caps are loose
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        bm.to_mesh(me)
        bm.free()
    elif "b" in o.modifiers:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    else:
        me = o.data
    if not len(me.polygons):
        return None
    net = Net(me)
    net.smooth[:] = True
    net.sharp = ~((net.cnt == 2) & (net.turn < 35))
    M = np.array(o.matrix_world)
    net.v = net.v @ M[:3, :3].T + M[:3, 3]
    net.weld_edges()
    if me is not o.data:
        bpy.data.meshes.remove(me)
    return net


def contour(net, back):
    """(outline, inner edges that are seen, edges on the far side), each N x 2 x 3: the outline runs where the round body turns away."""
    g = net.corner_normals() @ back
    g = np.where(net.tip, net.nf[net.face] @ back, g)
    g = np.where(np.abs(g) < 1e-4, -1e-4, g)                  # a face seen exactly from its edge counts as turned away
    E = np.nonzero(net.sharp)[0]
    one = net.cnt[E] != 2
    # how far each of the two faces is turned to the reader at the start and at the end of the edge; where that changes, the edge is cut
    at = lambda c: np.where((net.lv[c] == net.e[E, 0])[:, None], np.c_[g[c], g[net.nx[c]]], np.c_[g[net.nx[c]], g[c]])
    G = np.stack([at(net.c1[E]), at(np.where(one, net.c1[E], net.c2[E]))])
    d = G[..., 0] - G[..., 1]
    t = np.where((G[..., 0] > 0) != (G[..., 1] > 0), G[..., 0] / np.where(np.abs(d) < 1e-12, 1, d), 0)
    T = np.sort(np.stack([np.zeros(len(E)), t[0], t[1], np.ones(len(E))]), 0)
    rim, inner, rear = [], [], []
    A, B = net.v[net.e[E, 0]], net.v[net.e[E, 1]]
    for k in range(3):
        lo, hi = T[k], T[k + 1]
        f1, f2 = (G[..., 0] - d * (lo + hi) / 2 > 0)
        seg, ok = np.stack([A + (B - A) * lo[:, None], A + (B - A) * hi[:, None]], 1), hi - lo > 1e-6
        rim.append(seg[ok & ((f1 != f2) | one)])
        inner.append(seg[ok & f1 & f2 & ~one])
        rear.append(seg[ok & ~f1 & ~f2 & ~one])
    rim, inner, rear = (np.concatenate(q) for q in (rim, inner, rear))
    a, b = g, g[net.nx]
    cross = (a > 0) != (b > 0)
    t = a / np.where(np.abs(a - b) < 1e-12, 1, a - b)
    P = net.v[net.lv] * (1 - t)[:, None] + net.v[net.lv[net.nx]] * t[:, None]
    n = np.bincount(net.face, cross, len(net.ls)).astype(int)
    ok = cross & (n[net.face] == 2)
    if ok.any():
        rim = np.concatenate([rim, P[ok].reshape(-1, 2, 3)])           # two places in each face, one after the other
    return rim, inner, rear


def ribbons(seg, w, col, front, it):
    """Flat lines that face the reader."""
    V = parts.VIEW
    if not len(seg):
        return
    d = (seg[:, 1] - seg[:, 0])
    d = d - (d @ V.back)[:, None] * V.back
    L = np.linalg.norm(d, axis=1)
    seg, d, L = seg[L > 1e-5], d[L > 1e-5], L[L > 1e-5]
    if not len(seg):
        return
    d = d / L[:, None]
    n = np.cross(V.back, d) * w / 2
    e = d * w * .3
    a, b = seg[:, 0] - e + V.back * front, seg[:, 1] + e + V.back * front
    v = np.stack([a - n, b - n, b + n, a + n], 1).reshape(-1, 3)
    me = bpy.data.meshes.new("edge")
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.astype(np.float32).ravel())
    me.loops.add(len(v))
    me.loops.foreach_set("vertex_index", np.arange(len(v), dtype=np.int32))
    me.polygons.add(len(seg))
    me.polygons.foreach_set("loop_start", np.arange(0, len(v), 4, dtype=np.int32))
    me.update(calc_edges=True)
    me.materials.append(parts.flat(col))
    o = bpy.data.objects.new("edge", me)
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    bpy.context.scene.collection.objects.link(o)
    o["edge_of"] = it["id"] if it else 0
