"""Scene, materials and shapes for clean 3D drawings of set-ups, built in Blender.  No part belongs to one subject.
Every shape takes sizes in print millimetres and a material, and also:
  name=, kind=   plain name for the record (each call with the same name counts as one more of it)
  edge=, pt=     colour and width of its edge lines (only true edges and outlines that are seen)
  hidden=        also draw the hidden edges: "dash", "pale" (thin and light), or "others" (dashed, only behind other bodies)
  hidden_ok=     True when it is meant to be hidden (else the check reports it)"""
import functools
import math
from contextlib import contextmanager
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

PT = 25.4 / 72
VIEW, ITEMS, STACK, PLACES, EDGES = None, [], [], [], []
_mats, _store = {}, {}


# ---------------------------------------------------------------- names and places
@contextmanager
def item(name, kind="part", hidden_ok=False, apart=False):
    """All parts made inside are one named object.  Items may be nested: the inner one is then a part of the outer,
    unless apart=True (contents)."""
    it = dict(id=len(ITEMS) + 1, name=name, kind=kind, part_of=STACK[-1]["id"] if STACK and not apart else 0, objs=[], hidden_ok=hidden_ok,
              frame=_frame(), axis=None, made=None)
    ITEMS.append(it)
    STACK.append(it)
    try:
        yield it
    finally:
        STACK.pop()


@contextmanager
def placed(*places):
    """All parts made inside are moved: places come from V.move(...) or V.spot(...); the first is applied last."""
    n = len(PLACES)
    PLACES.extend(places)
    try:
        yield
    finally:
        del PLACES[n:]


def _now():
    M = np.eye(4)
    for p in PLACES:
        M = M @ p.M
    return M


def _frame():
    M, out = np.eye(4), np.eye(4)
    for p in PLACES:
        M = M @ p.M
        if p.spot:
            out = M.copy()
    return out


def _axis(pts):
    """The way of a long body, from its first point to its last: arrows "into", "out of" and "along" it follow this line."""
    if STACK:
        q = to_world(pts)
        n, old = np.linalg.norm(q[-1] - q[0]), STACK[-1]["axis"]
        if old is None or n > np.linalg.norm(old[-1] - old[0]):
            STACK[-1]["axis"] = q


def to_world(v):
    """Own coordinates to Blender's: the open places, then the slant of an oblique view."""
    v = np.atleast_2d(np.array(v, float))
    M = _now()
    return VIEW.shear(v @ M[:3, :3].T + M[:3, 3])


def link(o, shadow=True):
    o.visible_shadow = shadow
    bpy.context.scene.collection.objects.link(o)
    m = o.data.materials[0] if o.data.materials else None
    if m and "cover" in m and max(m["cover"]) < .99:          # a see-through body takes no light from its contents
        o.visible_diffuse = o.visible_glossy = False
    if STACK:
        STACK[-1]["objs"].append(o)
        o["item"] = STACK[-1]["id"]
        STACK[-1]["made"] = STACK[-1]["made"] or m and m.get("made")
    return o


def again(names, prefix, skip=()):
    """Ready bodies once more, with all their parts and contents, at the open place:
    with placed(S): again(["vessel", "liquid", "cell"], "small")  makes "small vessel", "small liquid", ...  skip = names left out."""
    H = np.eye(4)
    if VIEW.oblique:
        H[0, 1], H[2, 1] = VIEW.oblique
    names, new = [names] if isinstance(names, str) else list(names), {}
    missing = [n for n in names if n not in {it["name"] for it in ITEMS}]
    if missing:
        raise ValueError(f"nothing is named {missing}; there are: {sorted({it['name'] for it in ITEMS})}")
    edges = {o.name: (col, pt, hidden) for o, col, pt, hidden in EDGES}
    for it in list(ITEMS):
        if it["name"] in skip or not (it["name"] in names or it["part_of"] in new):
            continue
        s = np.linalg.norm(_now()[:3, 0])
        A = H @ _now() @ np.linalg.inv(it["frame"]) @ np.linalg.inv(H)
        c = dict(it, id=len(ITEMS) + 1, copy_of=it.get("copy_of") or it["name"], name=f"{prefix} {it['name']}", part_of=new.get(it["part_of"], 0), objs=[], frame=_frame())
        c["axis"] = None if it["axis"] is None else it["axis"] @ A[:3, :3].T + A[:3, 3]
        new[it["id"]] = c["id"]
        ITEMS.append(c)
        for o in it["objs"]:
            q, W = o.copy(), A @ np.array(o.matrix_world)
            if np.allclose(W[:3, :3].T @ W[:3, :3], np.eye(3) * (W[:3, 0] @ W[:3, 0]), atol=1e-4):
                q.matrix_world = Matrix(W.tolist())
            else:                                        # turned in an oblique view: slanted, which no object matrix can hold
                q.data = o.data.copy()
                q.data.transform(Matrix(W.tolist()))
                q.matrix_world = Matrix.Identity(4)
                if o.type == "CURVE":
                    q.data.bevel_depth *= s
            bpy.context.scene.collection.objects.link(q)
            q["item"] = c["id"]
            c["objs"].append(q)
            if o.name in edges:
                col, pt, hidden = edges[o.name]
                EDGES.append((q, col, pt * min(1, max(.75, s)), hidden))


def shape(f):
    """Gives a shape the shared arguments name, kind, edge, pt, hidden."""
    @functools.wraps(f)
    def g(*a, name=None, kind=None, hidden_ok=False, edge=None, pt=0.45, hidden=None, **k):
        if name:
            with item(name, kind or f.__name__, hidden_ok):
                return g(*a, edge=edge, pt=pt, hidden=hidden, **k)
        o = f(*a, **k)
        if edge and o is not None:
            EDGES.append((o, edge, pt, hidden))
        return o
    return g


# ---------------------------------------------------------------- scene and light
def lin(c):
    c = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


def shade(c, f):
    """Lighter (f > 0) or darker (f < 0) tone of a colour, f from -1 to 1."""
    t = 255 if f > 0 else 0
    return "#" + "".join("%02X" % round(int(c[i:i + 2], 16) * (1 - abs(f)) + t * abs(f)) for i in (1, 3, 5))


def sunward(view):
    """Where the light comes from: over the shoulder of the reader, set by the faces that are seen and not by the slant of the view,
    so that in every view the top is a little lighter than the front and the front a little lighter than the side."""
    b, ob = view.back, view.oblique
    k = int(abs(b[1]) < abs(b[0]))                                # 0: the front is a y face, 1: an x face
    front, side = np.zeros(3), np.zeros(3)
    front[1 - k] = np.sign(b[1 - k])
    side[k] = np.sign(ob[0]) if ob and ob[0] else np.sign(b[k]) if abs(b[k]) > .02 else -np.sign(view.right[k])
    return front * .62 + side * .24 + np.array((0, 0, -.74 if b[2] < -.02 else .74))


def start(view, sun=1.0, sky=1.0):
    global VIEW
    VIEW = view
    for q in (ITEMS, STACK, PLACES, EDGES, _mats, _store):
        q.clear()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.world = studio(view, sky)
    L = bpy.data.lights.new("key", "SUN")
    L.energy, L.angle = sun * math.pi * 0.66, math.radians(16)
    o = bpy.data.objects.new("key", L)
    o.visible_glossy = False                                      # the mirror image of the lamps comes from the studio, not from a point
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector(sunward(view)).to_track_quat("Z", "Y")
    sc.collection.objects.link(o)
    cam = bpy.data.cameras.new("cam")
    cam.type, cam.sensor_fit, cam.ortho_scale, cam.clip_end = "ORTHO", "HORIZONTAL", view.w, 5000
    c = bpy.data.objects.new("cam", cam)
    M = np.eye(4)
    M[:3, :3] = np.array([view.right, view.up, view.back]).T
    M[:3, 3] = view.mid + view.back * 1500
    c.matrix_world = Matrix(M.tolist())
    sc.collection.objects.link(c)
    sc.camera = c


def studio(view, sky=1.0):
    """The room round the scene.  As light: white, a little brighter from above.  As a mirror image: a bright wall with a large soft lamp at the
    upper left and a narrow one at the right, so that round and polished bodies show their form.  Fixed to the eye, so the same in every view."""
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    at, path = N("ShaderNodeTexCoord"), N("ShaderNodeLightPath")

    def dot(v):
        n = N("ShaderNodeVectorMath")
        n.operation, n.inputs[1].default_value = "DOT_PRODUCT", tuple(float(q) for q in v)
        L(at.outputs["Generated"], n.inputs[0])
        return n.outputs["Value"]

    def step(x, a, b, lo=0.0, hi=1.0):
        n = N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        for i, q in enumerate((a, b, lo, hi), 1):
            n.inputs[i].default_value = q
        L(x, n.inputs[0])
        return n.outputs[0]

    def calc(op, a, b):
        n = N("ShaderNodeMath")
        n.operation = op
        for i, q in enumerate((a, b)):
            if isinstance(q, (int, float)):
                n.inputs[i].default_value = q
            else:
                L(q, n.inputs[i])
        return n.outputs[0]
    R, U, B = view.right, view.up, view.back

    def lamp(x, y, z, wide, high, soft, power):
        """Square lamp seen in the direction (x, y, z) of the eye's own axes."""
        c = np.array(R * x + U * y + B * z)
        c /= np.linalg.norm(c)
        r = np.cross(U, c)
        r /= np.linalg.norm(r)
        u, k = np.cross(c, r), None
        for v, h in ((r, wide), (u, high)):
            q = N("ShaderNodeMath")
            q.operation = "ABSOLUTE"
            L(dot(v), q.inputs[0])
            q = step(q.outputs[0], h + soft, h - soft)
            k = q if k is None else calc("MULTIPLY", k, q)
        return calc("MULTIPLY", calc("MULTIPLY", k, step(dot(c), 0, .2)), power)
    up = dot(U)
    wall = step(up, -.65, .30, .50, 1.08)
    seen = calc("ADD", calc("ADD", wall, lamp(-.62, .70, .42, .34, .30, .07, 5.0)), lamp(.86, .15, .30, .07, .5, .05, 2.2))
    light = step(dot((0, 0, 1)), -1, 1, .66 * sky, .77 * sky)
    mix = N("ShaderNodeMix")
    L(path.outputs["Is Glossy Ray"], mix.inputs[0])
    L(light, mix.inputs[2])
    L(seen, mix.inputs[3])
    bg = N("ShaderNodeBackground")
    L(mix.outputs[0], bg.inputs[1])
    L(bg.outputs[0], N("ShaderNodeOutputWorld").inputs[0])
    return w


# ---------------------------------------------------------------- materials
def _mat(key, cover=(1, 1)):
    m = bpy.data.materials.new(str(key))
    m.use_nodes = True
    m.node_tree.nodes.clear()
    m["cover"] = [float(q) for q in cover]         # how much its front and its far side hide of what is behind
    _mats[key] = m
    nt = m.node_tree
    return m, nt, nt.nodes.new("ShaderNodeOutputMaterial")


def _skin(nt, col, rough, spec, metal=0.0):
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = lin(col)
    b.inputs["Roughness"].default_value, b.inputs["Specular IOR Level"].default_value, b.inputs["Metallic"].default_value = rough, spec, metal
    return b


def is_steel(col, rough, spec):
    """A plain grey that is not asked for as a dull one stands for steel, silicon, solder, wire: it gets the look of satin metal."""
    c = [int(col[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return max(c) - min(c) < .1 and .33 < max(c) < .86 and rough < .58 and spec >= .2


def solid(col, rough=0.55, spec=0.25, metal=0.0):
    """Plain coloured surface.  rough < .5: glossy like lacquer or hard plastic; rough > .6: dull like paint or card; grey: satin metal."""
    k = ("solid", col, rough, spec, metal)
    if k not in _mats:
        m, nt, out = _mat(k)
        L = nt.links.new
        steel = metal > 0 or is_steel(col, rough, spec)
        b = _skin(nt, col, rough, max(spec, .3) if rough < .6 else spec, max(metal, .62) if steel else 0)
        if steel:
            b.inputs["Roughness"].default_value = max(.26, rough * .68)
        L(tone_of(nt, col), b.inputs["Base Color"])
        b.inputs["Coat Weight"].default_value, b.inputs["Coat Roughness"].default_value = (.10, .2) if steel else (float(np.interp(rough, (.3, .5, .6, .7), (.55, .38, .2, 0))), .16)
        L(lit_inside(nt, b, col), out.inputs[0])
    return _mats[k]


def lit_inside(nt, b, col):
    """The inner side of an open sheet gets no light at all; it is drawn in a deeper tone of the colour, not black."""
    N, L = nt.nodes.new, nt.links.new
    g, e, m = N("ShaderNodeNewGeometry"), N("ShaderNodeEmission"), N("ShaderNodeMixShader")
    e.inputs[0].default_value, e.inputs[1].default_value = lin(col), .55
    L(g.outputs["Backfacing"], m.inputs[0])
    L(b.outputs[0], m.inputs[1])
    L(e.outputs[0], m.inputs[2])
    return m.outputs[0]


def tone_of(nt, col, source=None):
    """The colour, a little deeper towards the foot of the body and where other bodies come near."""
    N, L = nt.nodes.new, nt.links.new
    at = N("ShaderNodeTexCoord")
    mix = N("ShaderNodeVectorMath")
    mix.operation, mix.inputs[1].default_value = "DOT_PRODUCT", (0, .25, .75)
    L(at.outputs["Generated"], mix.inputs[0])
    fall = N("ShaderNodeMapRange")
    fall.interpolation_type = "SMOOTHSTEP"
    fall.inputs[3].default_value, fall.inputs[4].default_value = .92, 1.05
    L(mix.outputs["Value"], fall.inputs[0])
    ao = N("ShaderNodeAmbientOcclusion")
    ao.samples, ao.inputs["Distance"].default_value = 6, 2.6
    near = N("ShaderNodeMapRange")
    near.inputs[3].default_value, near.inputs[4].default_value = .60, 1.0
    L(ao.outputs["AO"], near.inputs[0])
    k = N("ShaderNodeMath")
    k.operation = "MULTIPLY"
    L(fall.outputs[0], k.inputs[0])
    L(near.outputs[0], k.inputs[1])
    t = N("ShaderNodeVectorMath")
    t.operation = "SCALE"
    if source is None:
        c = np.array(lin(col)[:3])
        most = float(c.max())
        t.inputs[0].default_value = c * ((.7 + (most - .7) * .67) / most if most > .7 else 1)          # room above a very light colour, so that its lit faces keep their tint
    else:
        L(source, t.inputs[0])
    L(k.outputs[0], t.inputs["Scale"])
    return t.outputs[0]


def metal(col="#C6CCD1"):
    return solid(col, .32, .5, .25)


def _through(k, cover, shader, build, glint=0.0):
    m, nt, out = _mat(k, cover)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    nt.links.new(shader(nt).outputs[0], mix.inputs[2])
    build(nt, mix.inputs[0])
    if glint:                                                     # the lamps of the room mirrored in its near side
        N, L = nt.nodes.new, nt.links.new
        add, gl, fr, g, c = N("ShaderNodeAddShader"), N("ShaderNodeBsdfGlossy"), N("ShaderNodeFresnel"), N("ShaderNodeNewGeometry"), N("ShaderNodeMath")
        gl.inputs["Roughness"].default_value, fr.inputs["IOR"].default_value = .06, 1.4
        c.operation, c.use_clamp = "MULTIPLY_ADD", True
        L(g.outputs["Backfacing"], c.inputs[0])
        c.inputs[1].default_value = -glint
        c.inputs[2].default_value = glint
        k2 = N("ShaderNodeMath")
        k2.operation = "MULTIPLY"
        L(fr.outputs[0], k2.inputs[0])
        L(c.outputs[0], k2.inputs[1])
        L(k2.outputs[0], gl.inputs["Color"])
        L(mix.outputs[0], add.inputs[0])
        L(gl.outputs[0], add.inputs[1])
        mix = add
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m


def clear(col="#C9D6E2", a=0.10, rim=0.45, rough=0.15, spec=0.5):
    """Glass, plastic, a pale old position.  a = how much it covers seen straight on, a + rim along its outline."""
    k = ("clear", col, a, rim, rough, spec)

    def build(nt, fac):
        lw, mr = nt.nodes.new("ShaderNodeLayerWeight"), nt.nodes.new("ShaderNodeMapRange")
        lw.inputs[0].default_value = 0.35
        mr.inputs[3].default_value, mr.inputs[4].default_value = a, min(1, a + rim)
        nt.links.new(lw.outputs["Facing"], mr.inputs[0])
        nt.links.new(mr.outputs[0], fac)
    return _mats.get(k) or _through(k, (a, a), lambda nt: _skin(nt, col, rough, spec), build, glint=.55)


def liquid(col="#A9D3EA", front=0.05, back=0.92):
    """A body to look into (liquid, gel, gas, tissue): its far side carries the colour, its near side is almost open,
    so that the contents keep their own bright colours."""
    k = ("liquid", col, front, back)

    def build(nt, fac):
        g, mr = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeMapRange")
        mr.inputs[3].default_value, mr.inputs[4].default_value = front, back
        nt.links.new(g.outputs["Backfacing"], mr.inputs[0])
        nt.links.new(mr.outputs[0], fac)
    m = _mats.get(k) or _through(k, (front, back), lambda nt: _skin(nt, col, .6, .1), build)
    m["tone"] = col
    return m


def flat(col, a=1.0):
    """Unshaded colour: light, beams, lines, plain backgrounds."""
    k = ("flat", col, a)

    def shader(nt):
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs[0].default_value = lin(col)
        return e
    return _mats.get(k) or _through(k, (a, a), shader, lambda nt, fac: setattr(fac, "default_value", a))


# ---------------------------------------------------------------- shapes
def _finish(o, smooth, deg=35):
    """Outward faces; round where round, sharp at real edges."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = smooth
    for e in bm.edges:
        if len(e.link_faces) == 2:
            e.smooth = e.calc_face_angle(0) < math.radians(deg)
    bm.to_mesh(o.data)
    bm.free()


@shape
def mesh(verts, faces, mat, smooth=False, shadow=True):
    """Any body from points and faces."""
    me = bpy.data.meshes.new("part")
    me.from_pydata(to_world(verts).tolist(), [], [tuple(int(i) for i in f) for f in faces])
    s = math.sqrt(np.linalg.norm(_now()[:3, 0]))              # a small copy has smaller grain, but still grain that is seen
    me.attributes.new("rest", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", (np.array(verts, float) * s).ravel())   # grain moves with the body
    me.materials.append(mat)
    o = bpy.data.objects.new("part", me)
    _finish(o, smooth)
    return link(o, shadow)


@shape
def rod(pts, r, mat, closed=False, shadow=True, front=0.0, res=3):
    """Round line of radius r through points: wires, thin tubes, fibres.  pts may be a list of several lines.
    front: moved so far to the reader; its place on the page stays."""
    if not isinstance(pts[0][0], (list, tuple, np.ndarray)):
        _axis(pts)
    cu = bpy.data.curves.new("rod", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = "3D", r * np.linalg.norm(_now()[:3, 0]), res, True
    for ln in pts if isinstance(pts[0][0], (list, tuple, np.ndarray)) else [pts]:
        s = cu.splines.new("POLY")
        q = to_world(ln) + VIEW.back * front
        s.points.add(len(q) - 1)
        s.points.foreach_set("co", np.c_[q, np.ones(len(q))].ravel())
        s.use_cyclic_u, s.use_smooth = closed, True
    cu.materials.append(mat)
    return link(bpy.data.objects.new("rod", cu), shadow)


BOX = {"-z": (0, 2, 3, 1), "+z": (4, 5, 7, 6), "-y": (0, 1, 5, 4), "+y": (2, 6, 7, 3), "-x": (0, 4, 6, 2), "+x": (1, 3, 7, 5)}


@shape
def box(p0, p1, mat, round_=0.0, skip=(), shadow=True):
    """Block between two corners; round_ = radius of its edges; skip = faces left out, any of -x +x -y +y -z +z."""
    v = [(x, y, z) for z in (p0[2], p1[2]) for y in (p0[1], p1[1]) for x in (p0[0], p1[0])]
    o = mesh(v, [q for k, q in BOX.items() if k not in skip], mat, shadow=shadow)
    if round_:
        m = o.modifiers.new("b", "BEVEL")
        m.width, m.segments, m.limit_method = round_ * np.linalg.norm(_now()[:3, 0]), 4, "NONE"
        o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
        o.data.edges.foreach_set("use_edge_sharp", [False] * len(o.data.edges))
        o.modifiers.new("n", "WEIGHTED_NORMAL")
    return o


@shape
def extrude(outline, y0, y1, mat, smooth=False, shadow=True):
    """A flat outline [(x, z)...] given depth from y0 (front) to y1."""
    n = len(outline)
    v = [(x, y, z) for y in (y0, y1) for x, z in outline]
    f = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return mesh(v, f, mat, smooth=smooth, shadow=shadow)


def frame(axis):
    a = np.array(axis, float) / np.linalg.norm(axis)
    u = np.cross((0, 0, 1.0) if abs(a[2]) < 0.9 else (1.0, 0, 0), a)
    u /= np.linalg.norm(u)
    return a, u, np.cross(a, u)


@shape
def lathe(profile, base, axis, mat, n=96, arc=(0, 360), shadow=True):
    """Turned body: profile = [(distance along the axis, radius)...] from one end to the other."""
    a, u, w = frame(axis)
    full = arc[1] - arc[0] >= 360
    m = n if full else n + 1
    t = np.radians(arc[0] + (arc[1] - arc[0]) * np.arange(m) / n)[:, None]
    ringd = u * np.cos(t) + w * np.sin(t)
    v = np.concatenate([np.array(base, float) + a * d + ringd * r for d, r in profile])
    f = [(i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k) for i in range(len(profile) - 1) for k in range(n)]
    if full:
        f += [tuple(range(m)), tuple((len(profile) - 1) * m + k for k in range(m))]
    return mesh(v, f, mat, smooth=True, shadow=shadow)


@shape
def tube(p0, p1, r, mat, r1=None, wall=None, round_=0.0, shadow=True):
    """Cylinder from p0 to p1; r1 = radius at the far end (cone); wall = thickness, then it is a hollow pipe."""
    _axis([p0, p1])
    d = np.array(p1, float) - p0
    L, e, q = float(np.linalg.norm(d)), round_, r if r1 is None else r1
    if wall:
        pr = [(0, r - wall), (0, r), (L, q), (L, q - wall), (0, r - wall)]
        a, u, w = frame(d)
        n = 96
        t = 2 * math.pi * np.arange(n)[:, None] / n
        v = np.concatenate([np.array(p0, float) + a * k + (u * np.cos(t) + w * np.sin(t)) * s for k, s in pr[:4]])
        return mesh(v, [(i * n + k, i * n + (k + 1) % n, (i + 1) % 4 * n + (k + 1) % n, (i + 1) % 4 * n + k) for i in range(4) for k in range(n)], mat, smooth=True, shadow=shadow)
    t = np.linspace(0, math.pi / 2, 7) if e else [0]
    pr = [(0, 0)] + [(e - e * math.cos(s), r - e + e * math.sin(s)) for s in t] + [(L - e + e * math.sin(s), q - e + e * math.cos(s)) for s in t] + [(L, 0)]
    return lathe(pr, p0, d, mat, shadow=shadow)


@shape
def capsule(c, along, length, r, mat, shadow=True):
    """Rod with round ends, middle at c: a cell, a fibre piece, a pill, a bond."""
    a = np.array(along, float) / np.linalg.norm(along)
    h, t = length / 2 - r, np.linspace(0, math.pi / 2, 9)
    pr = [(-h - r * math.cos(s), r * math.sin(s)) for s in t] + [(h + r * math.sin(s), r * math.cos(s)) for s in t]
    k = ("capsule", length, r, mat.name)
    if k not in _store:
        with _aside():
            _store[k] = lathe(pr, (0, 0, 0), (0, 0, 1), mat, n=32).data
    return stamp(_store[k], c, 1.0, Vector(a).to_track_quat("Z", "Y").to_matrix(), shadow)


@contextmanager
def _aside():
    """Make a body at the origin only to keep its mesh."""
    global PLACES, STACK
    keep = PLACES, STACK, VIEW.oblique
    PLACES, STACK, VIEW.oblique = [], [], None
    old = set(bpy.data.objects)
    yield
    PLACES, STACK, VIEW.oblique = keep
    for o in set(bpy.data.objects) - old:
        bpy.data.objects.remove(o)


def stamp(me, at, size=1.0, turn=None, shadow=True):
    """One more copy of a ready mesh.  turn = degrees about the upright axis, or a 3 x 3 matrix."""
    R = np.eye(3) if turn is None else np.array(Matrix.Rotation(math.radians(turn), 3, "Z")) if np.isscalar(turn) else np.array(turn)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R * size, at
    M = _now() @ M
    M[:3, 3] = VIEW.shear(M[:3, 3])
    o = bpy.data.objects.new("copy", me)
    o.matrix_world = Matrix(M.tolist())
    return link(o, shadow)


@shape
def ball(c, r, mat, squash=(1, 1, 1), shadow=True):
    if "grain" in mat.name:                                  # its own mesh, so that the grain keeps its size
        t = np.linspace(0, math.pi, 25)
        return lathe([(-math.cos(q) * r * squash[2], math.sin(q) * r * squash[0]) for q in t], c, (0, 0, 1), mat, n=48, shadow=shadow)
    k = ("ball", mat.name, tuple(squash))
    if k not in _store:
        t = np.linspace(0, math.pi, 25)
        with _aside():
            o = lathe([(-math.cos(q), math.sin(q)) for q in t], (0, 0, 0), (0, 0, 1), mat, n=48)
            o.data.transform(Matrix.Diagonal((*squash, 1)))
            _store[k] = o.data
    return stamp(_store[k], c, r, shadow=shadow)


@shape
def lens(c, axis, r, thick, rim, mat):
    """Glass lens, thicker in the middle (thick) than at the edge (rim)."""
    s = (thick - rim) / 2
    R = (r * r + s * s) / (2 * s)
    pr = [(-(rim / 2 + math.sqrt(R * R - q * q) - (R - s)), q) for q in np.linspace(0, r, 24)]
    return lathe(pr + [(-d, q) for d, q in reversed(pr)], c, axis, mat)


@shape
def beam(p0, p1, r0, r1, col, a=0.22):
    """Light, sound or any other ray bundle as a see-through body, radius r0 at the start and r1 at the end."""
    _axis([p0, p1])
    d = np.array(p1, float) - p0
    L = float(np.linalg.norm(d))
    for q, k in ((1, a), (.55, a * .32)):            # a brighter core
        o = lathe([(0, r0 * q), (L, r1 * q)], p0, d, flat(col, k), shadow=False)
    return o


def bend(pts, r, n=8):
    """Line with its corners rounded to radius r."""
    p = [np.array(q, float) for q in pts]
    out = [p[0]]
    for a, b, c in zip(p, p[1:], p[2:]):
        u, w = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        out += [(1 - t) ** 2 * (b + u * r) + 2 * t * (1 - t) * b + t * t * (b + w * r) for t in np.linspace(0, 1, n)]
    return [tuple(q) for q in out + [p[-1]]]


def along(line, f):
    """Point at the part f (0 to 1) of a line's length."""
    q = np.array(line, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return tuple(float(np.interp(f * s[-1], s, q[:, i])) for i in range(3))


@shape
def pipe(pts, r, mat, fill=None, corner=None):
    """Bent pipe through points, corners rounded.  fill = material of what runs in it."""
    ln = bend(pts, corner or 2.2 * r)
    if fill:
        _given(rod(ln, r * .74, fill, shadow=False, res=8), pts, corner or 2.2 * r)
    return _given(rod(ln, r, mat, shadow=False, res=8), pts, corner or 2.2 * r)


def _given(o, pts, corner):
    """Keeps the points a pipe was asked for, for the finish: points closer than its corner radius make the bent line run back and forth."""
    q = to_world(pts)
    L = np.linalg.norm(np.diff(q, axis=0), axis=1)
    corner = corner * float(np.linalg.norm(_now()[:3, 0]))
    if len(q) > 2 and min(L.min() / 2 if len(L) > 2 else L[0], L[0], L[-1]) < corner:
        o.data["given"], o.data["corner"] = [float(k) for k in q.ravel()], corner
    return o


@shape
def rotor(c, axis, r, mat, blades=6, height=None, hub=None, pitch=0.0):
    """Hub with blades: stirrer, fan, turbine, wheel of paddles.  pitch = slant of the blades in degrees."""
    a, u, w = frame(axis)
    c, h, q = np.array(c, float), height or r * .5, hub or r * .22
    o = tube(c - a * h * .45, c + a * h * .45, q, mat, round_=q * .2)
    for k in range(blades):
        t = 2 * math.pi * (k + .23) / blades
        d, s = u * math.cos(t) + w * math.sin(t), -u * math.sin(t) + w * math.cos(t)
        up = a * math.cos(math.radians(pitch)) + s * math.sin(math.radians(pitch))
        side = np.cross(up, d) * r * .035
        mesh([c + d * x + up * z * h / 2 + side * y for z in (-1, 1) for y in (-1, 1) for x in (q * .8, r)], list(BOX.values()), mat)
    return o


@shape
def coil(p0, p1, r, turns, wire, mat):
    """Spring or winding from p0 to p1."""
    _axis([p0, p1])
    a, u, w = frame(np.array(p1, float) - p0)
    L, t = np.linalg.norm(np.array(p1, float) - p0), np.linspace(0, 1, int(turns * 40))
    return rod([np.array(p0, float) + a * L * k + (u * math.cos(2 * math.pi * turns * k) + w * math.sin(2 * math.pi * turns * k)) * r for k in t], wire, mat)


@shape
def vessel(base, r, h, level=None, fill=None, holds="liquid", glass=None, lid=None, foot=None, wall=0.9):
    """Round see-through vessel standing at base.  level = height of its liquid, fill = its material (liquid(...)), holds = its
    name; the upper face of the liquid is then named "<holds> surface".  lid = material of a lid (named lid), foot = radius of the rounded bottom."""
    b, up, q = np.array(base, float), (0, 0, 1), foot if foot is not None else r * .13
    t = np.linspace(0, math.pi / 2, 8)
    curve = [(q - q * math.cos(s), r - q + q * math.sin(s)) for s in t] if q else [(0, r)]
    if level:
        fill = fill or liquid()
        tone = fill.get("tone", "#A9D3EA")
        with item(holds, "liquid", apart=True):
            lathe([(.1, 0)] + [(max(.1, d), k - wall) for d, k in curve] + [(level, r - wall)], b, up, fill, shadow=False)
        with item(holds + " surface", "surface", apart=True):
            tube(b + [0, 0, level - .02], b + [0, 0, level + .02], r - wall, clear(shade(tone, .5), .75, 0), edge=shade(tone, -.42), shadow=False)
    o = lathe([(0, 0)] + curve + [(h, r)], b, up, glass or clear(rim=.28), shadow=False)
    EDGES.append((o, "#8A9AA9", .5, None))
    if lid:
        with item("lid", "lid"):
            tube(b + [0, 0, h], b + [0, 0, h + r * .14], r * 1.07, lid, round_=r * .02, edge="#6E7378", shadow=False)
    return o


def cut(names, at, facing, mat=None):
    """Cut open: takes away all of the named objects that lies on the side `facing` of the plane through at.
    mat = material of the cut face, one for all or a list; without it the body's own.  Name inner bodies after outer ones."""
    names = [names] if isinstance(names, str) else names
    M = _now()                                           # the plane moves with the open places, as the parts do
    n, at = M[:3, :3] @ np.array(facing, float), (M @ [*at, 1])[:3]
    n /= np.linalg.norm(n)
    for i, nm in enumerate(names):
        for o in [o for it in ITEMS if it["name"] == nm for o in it["objs"]]:
            if o.type != "MESH":
                continue
            me = o.data = o.data.copy()
            bm = bmesh.new()
            bm.from_mesh(me)
            W = np.array(o.matrix_world)
            co = np.array([v.co[:] for v in bm.verts])
            tr = VIEW.shear(co @ W[:3, :3].T + W[:3, 3], -1)
            for v, q in zip(bm.verts, tr):
                v.co = q
            r = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-5, plane_co=Vector(at + n * (.04 * i + .0037)), plane_no=Vector(n), clear_outer=True)
            ed = [e for e in r["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
            f = bmesh.ops.triangle_fill(bm, edges=ed, use_beauty=True, use_dissolve=True, normal=Vector(n))["geom"] if ed else []
            m = (mat[i] if isinstance(mat, (list, tuple)) else mat) or me.materials[0]
            me.materials.append(m)
            for q in f:
                if isinstance(q, bmesh.types.BMFace):
                    q.material_index, q.smooth = len(me.materials) - 1, False
            I, rest = np.linalg.inv(W), bm.verts.layers.float_vector.get("rest")
            for v in bm.verts:
                if rest and o.name.startswith("copy"):       # grain in mm, not in parts of the ball
                    v[rest] = v.co
                v.co = Vector(I[:3, :3] @ VIEW.shear(np.array(v.co)) + I[:3, 3])
            for e in ed:
                if e.is_valid:
                    e.smooth = False
            bm.to_mesh(me)
            bm.free()
            me.update()


def zoom(at, r, fill="#EAF4FA"):
    """Plain round background of a zoom at page point at; draw into it with placed(V.spot(at, scale, toward=80))."""
    c = np.array(VIEW.unproj(*at, 60))
    R, U = VIEW.right, VIEW.up
    v = [VIEW.shear(VIEW.shear(c) + (R * math.cos(t) + U * math.sin(t)) * r, -1) for t in np.linspace(0, 2 * math.pi, 181)[:-1]]
    with item("zoom background", "background"):
        return mesh(v, [tuple(range(180))], flat(fill), shadow=False)
