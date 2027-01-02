"""Natural things: grained materials, blocks and stones with irregular faces, plants, trees."""
import math
import numpy as np
import parts
from parts import _mat, _mats, _skin, tone_of, along, ball, box, item, lathe, lin, mesh, rod, shade, shape, solid

# How a material is drawn: way, colour, then its grain: layers of (true grain in mm, smallest and largest cell drawn in mm,
# part of the cells that hold a grain, largest grain in its cell, contrast).  Finer ones stay finer than coarser ones at every scale.
MATERIAL = {
    "clay": ("grains", "#B98A6C", ((.002, .3, .3, .5, .4, .07),)),
    "silt": ("grains", "#CDB596", ((.03, .34, .5, .7, .45, .22),)),
    "sand": ("grains", "#F2D6A8", ((.5, .5, 1.6, .9, .5, .5),)),
    "soil": ("grains", "#A98B70", ((.4, .55, 1.4, .7, .5, .4), (5, 1.5, 4, .2, .44, .6))),
    "gravel": ("stones", "#B3ABA0", (25, 2.4, 4.5)),
    "concrete": ("grains", "#C6CBD0", ((1, .6, 1.6, .5, .42, .3), (14, 1.7, 3, .4, .44, .45))),
    "asphalt": ("grains", "#62666B", ((1, .6, 1.4, .6, .45, .4), (9, 1.3, 4, .6, .46, .5))),
    "rock": ("bands", "#B8B2A9", ((1, .8, 2, .4, .34, .35),)),
    "wood": ("streaks", "#D9B98C", ()),
    "fibre": ("streaks", "#C9CDD2", ()),
    "tissue": ("cells", "#F0B7AC", ()),
    "crystal": ("facets", "#C2C8CE", ()),
    "bone": ("grains", "#EFE6D2", ((.4, .7, 2, .6, .42, -.5),)),
    "ceramic": ("grains", "#E9E4DC", ((.01, .35, .5, .5, .4, .12),)),
    "snow": ("grains", "#F3F7FB", ((1, .5, 1.5, .5, .4, .06),)),
    "ice": ("cracks", "#C6E2F0", ()),
    "metal": ("plain", "#C6CCD1", (.32, .5, .25)), "polymer": ("plain", "#E3D9C6", (.38, .4, 0)), "rubber": ("plain", "#4A4E53", (.75, .15, 0)),
    "glass": ("glass", "#C9D6E2", ()), "water": ("liquid", "#A9D3EA", ()), "oil": ("liquid", "#F3DDA4", ())}
IN_MM = {"km": 1e6, "m": 1000, "cm": 10, "mm": 1, "µm": 1e-3, "μm": 1e-3, "um": 1e-3, "nm": 1e-6}


def material(name, col=None, size=1.0, fade=0.0):
    """A material by what it is: clay, sand, concrete, wood, tissue, steel-like "metal", "glass", "water" ...  Its grain goes on over all
    faces and cut faces; it is as large as in nature at the scale of the drawing (View(unit=...)), kept between what can be
    seen and what stays grain.  col = another colour, size = scale of the grain (seldom needed).
    fade = 0 to 1: the same material gone pale, for a part whose state the study does not know yet."""
    if name not in MATERIAL:
        raise ValueError(f"no material is named {name!r}; there are: {', '.join(MATERIAL)}.  Any other plain surface: solid(colour)")
    kind, base, layers = MATERIAL[name]
    base = col or base
    k = ("grain", name, base, size, fade)
    if k in _mats:
        return _mats[k]
    if kind in ("plain", "glass", "liquid"):
        base = shade(base, fade)
        m = _mats[k] = (parts.solid(base, *layers) if kind == "plain" else parts.clear(base) if kind == "glass" else parts.liquid(base)).copy()
        m["made"] = name
        if name == "polymer":                                     # light goes a little way into it
            b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            b.inputs["Subsurface Weight"].default_value, b.inputs["Subsurface Scale"].default_value = .25, .8
        return m
    m, nt, out = _mat(k)
    m["made"] = name
    unit = parts.VIEW.unit
    true = unit[1] / IN_MM[unit[0]] if unit and unit[0] in IN_MM else 0
    N, L = nt.nodes.new, nt.links.new
    at = N("ShaderNodeAttribute")
    at.attribute_name = "rest"

    def calc(op, a, b):
        n = N("ShaderNodeMath")
        n.operation = op
        for i, q in enumerate((a, b)):
            if isinstance(q, (int, float)):
                n.inputs[i].default_value = q
            else:
                L(q, n.inputs[i])
        return n.outputs[0]

    def mix(fac, a, b):
        n = N("ShaderNodeMix")
        n.data_type = "RGBA"
        for i, q in ((0, fac), (6, a), (7, b)):
            if hasattr(q, "is_output"):
                L(q, n.inputs[i])
            else:
                n.inputs[i].default_value = q
        return n.outputs[2]

    def noise(scale, stretch=(1, 1, 1), detail=2):
        mp, n = N("ShaderNodeMapping"), N("ShaderNodeTexNoise")
        mp.inputs["Scale"].default_value = [scale * q for q in stretch]
        n.inputs["Detail"].default_value, n.inputs["Scale"].default_value = detail, 1
        L(at.outputs["Vector"], mp.inputs[0])
        L(mp.outputs[0], n.inputs["Vector"])
        return n.outputs[0]

    def cells(mm, feature="F1"):
        v = N("ShaderNodeTexVoronoi")
        v.feature = feature
        v.inputs["Scale"].default_value = 1 / (mm * size)
        L(at.outputs["Vector"], v.inputs["Vector"])
        s = N("ShaderNodeSeparateColor")
        if feature == "F1":
            L(v.outputs["Color"], s.inputs[0])
        return v.outputs["Distance"], s.outputs

    def tone(f):
        return lin(shade(shade(base, f), fade))

    def tones(fac, steps, smooth=False):
        r = N("ShaderNodeValToRGB")
        r.color_ramp.interpolation = "LINEAR" if smooth else "CONSTANT"
        e = r.color_ramp.elements
        while len(e) < len(steps):
            e.new(.5)
        for i, f in enumerate(steps):
            e[i].position, e[i].color = i / (len(steps) - 1 if smooth else len(steps)), tone(f)
        L(fac, r.inputs[0])
        return r.outputs[0]

    def drawn(grain, low, high):
        return min(max(grain * true / max(size, .01), low), high)

    if kind == "bands":
        c = tones(noise(.35 / size, (.12, .12, 1.6), 4), (-.2, -.2, -.12, .06, -.05, .16, .22, .22), True)
    elif kind == "streaks":
        c = tones(noise(1.2 / size, (.06, 1, 1), 3), (-.3, -.22, -.02, .12, .24), True)
    elif kind in ("cells", "facets", "cracks", "stones"):
        mm = dict(cells=2.6, facets=3.4, cracks=6)[kind] if kind != "stones" else drawn(*layers)
        layers = ()
        (d, rnd), (e, _) = cells(mm), cells(mm, "DISTANCE_TO_EDGE")
        if kind == "cracks":
            c = mix(calc("LESS_THAN", e, .012), tones(rnd[0], (-.05, .1, .22)), tone(.75))
        elif kind == "stones":
            c = mix(calc("LESS_THAN", e, calc("ADD", calc("MULTIPLY", d, .09), .01)), tones(rnd[0], (-.22, -.1, .05, .2, .34)), tone(-.42))
        elif kind == "cells":
            c = mix(calc("LESS_THAN", d, .26), tones(rnd[0], (-.05, .06, .16)), tone(-.38))
            c = mix(calc("LESS_THAN", e, .045), c, tone(-.24))
        else:
            c = mix(calc("LESS_THAN", e, .02), tones(rnd[0], (-.2, -.08, .05, .2, .36)), tone(-.5))
    else:
        c = tones(noise(.12 / size), (-.10, .10), True)
    high_ = None                                                  # the relief of the grain: each one stands out a little, or is a hole
    for grain, low, high, part, big, con in layers:
        d, rnd = cells(drawn(grain, low, high))
        r = calc("MULTIPLY", calc("ADD", calc("MULTIPLY", rnd[1], .7), .3), big)
        on = calc("MULTIPLY", calc("LESS_THAN", d, r), calc("LESS_THAN", rnd[2], part))
        c = mix(on, c, tones(rnd[0], [f * con for f in ((-.34, -.2, .3, .55, -.1) if con > 0 else (.9, .7, .8, .6, .75))]))
        if abs(con) > .2:
            q = calc("MULTIPLY", on, calc("SUBTRACT", 1, calc("DIVIDE", d, calc("ADD", r, .001))))
            high_ = q if high_ is None else calc("MAXIMUM", high_, q)
    b = _skin(nt, base, *((.2, .55) if kind == "cracks" else (.8, .1)))
    L(tone_of(nt, base, c), b.inputs["Base Color"])
    if kind in ("stones", "cells", "facets"):
        high_ = calc("MINIMUM", calc("MULTIPLY", e, {"stones": 5, "cells": 4, "facets": 9}[kind]), 1)
    elif kind in ("bands", "streaks"):
        high_ = noise(*((2.2, (.5, .5, 1.5), 5) if kind == "bands" else (3.2, (.05, 1, 1), 4)))
    if high_ is not None:
        h = N("ShaderNodeBump")
        h.inputs["Strength"].default_value, h.inputs["Distance"].default_value = (.5, .25) if kind != "streaks" else (.3, .12)
        L(high_, h.inputs["Height"])
        L(h.outputs[0], b.inputs["Normal"])
    if name in ("tissue", "snow", "ice", "ceramic"):
        b.inputs["Subsurface Weight"].default_value, b.inputs["Subsurface Scale"].default_value = (.12, .4) if name == "ceramic" else (.3, .9)
    if name in ("ceramic", "ice", "crystal", "tissue"):           # a smooth skin over it
        b.inputs["Coat Weight"].default_value, b.inputs["Coat Roughness"].default_value = .35, .15
    L(b.outputs[0], out.inputs[0])
    return m


def uneven(seed, size):
    """A smooth irregular height, about -1 to 1, over two coordinates."""
    g = np.random.default_rng(seed)
    w = [(1 / f, g.uniform(0, math.pi), g.uniform(0, 6.3), a) for f, a in ((1.7, .5), (1.0, .42), (.62, .3), (.36, .2), (.2, .11)) for _ in (0, 1)]
    return lambda a, b: sum(k * np.sin(2 * math.pi * f / size * (a * math.cos(t) + b * math.sin(t)) + p) for f, t, p, k in w)


@shape
def block(p0, p1, mat, rough=None, size=9.0, step=.6, skin=None, shadow=True):
    """Block whose faces may be irregular: rough = {"+z": .8, "-z": 1.2, "+x": .6} gives the height of the unevenness in mm
    ((height, seed) makes two blocks fit each other); size = length of the waves.  For broken ends, ground, layer borders.
    skin = other material of its upper face (grass, a coat)."""
    rough = {k: (*v, False) if isinstance(v, tuple) else (v, 7 + i, k == "-z") for i, (k, v) in enumerate((rough or {}).items())}
    p0, p1 = np.array(p0, float), np.array(p1, float)
    if not rough:
        return _skinned(box(p0, p1, mat, shadow=shadow), skin)
    n = [max(1, int(round(q / step))) if any(k[1] != "xyz"[i] for k in rough) else 1 for i, q in enumerate(p1 - p0)]
    ax = [np.linspace(p0[i], p1[i], n[i] + 1) for i in range(3)]
    V, F, k = [], [], 0
    for i in range(3):
        a, b = [j for j in range(3) if j != i]
        A, B = np.meshgrid(ax[a], ax[b], indexing="ij")
        for e in (p0[i], p1[i]):
            v = np.empty((A.size, 3))
            v[:, a], v[:, b], v[:, i] = A.ravel(), B.ravel(), e
            V.append(v)
            s = B.shape[1]
            q = (np.arange(n[a])[:, None] * s + np.arange(n[b])).ravel() + k
            F.append(np.c_[q, q + 1, q + s + 1, q + s])
            k += len(v)
    V, F = np.concatenate(V), np.concatenate(F)
    out = V.copy()
    for f, (h, seed, free) in rough.items():
        i = "xyz".index(f[1])
        a, b = [j for j in range(3) if j != i]
        far = p0[i] if f[0] == "+" else p1[i]
        w = (np.abs(V[:, i] - far) / (p1 - p0)[i]) ** 3                # points further in move along a little: no folds
        # a broken lower end has the same outline at every depth, as seen on the page: its dark underside never shows
        at = (parts.VIEW.shear(V) @ parts.VIEW.right, 0) if free else (V[:, a], V[:, b])
        out[:, i] += w * h * .6 * uneven(seed, size)(*at)
    return _skinned(mesh(out, F, mat, smooth=True, shadow=shadow), skin)


def _skinned(o, skin):
    if skin:
        o.data.materials.append(skin)
        for f in o.data.polygons:
            f.material_index = int(f.normal.z > .7)
    return o


def layers(p0, p1, stack, rough=0.0, seed=1):
    """Films, strata, tissue layers: blocks one on the other, from the corner p0 up, reaching to the x and y of p1.
    stack = [(name, thickness, material, edge colour or None)...] from the bottom; rough = unevenness of the borders."""
    z = p0[2]
    for i, (name, t, mat, e) in enumerate(stack):
        ro = {k: (rough, seed + j) for k, j, on in (("-z", i, i > 0), ("+z", i + 1, i < len(stack) - 1)) if rough and on}
        block((p0[0], p0[1], z), (p1[0], p1[1], z + t), mat, rough=ro, name=name, kind="layer", edge=e)
        z += t
    return z


@shape
def stone(c, r, mat, seed=1, squash=.75, rough=.16):
    """Pebble, lump, aggregate, void, clump of leaves: an irregular rounded body."""
    g = np.random.default_rng(seed)
    n, m = 40, 24
    t, p = np.meshgrid(np.linspace(0, math.pi, m + 1), 2 * math.pi * np.arange(n) / n, indexing="ij")
    d = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
    k = 1 + sum(rough * a * np.sin(d @ (g.normal(size=3) * f) + g.uniform(0, 6)) for f, a in ((1.6, 1), (1.9, .8), (2.8, .5), (3.6, .35)))
    v = (d * k[..., None] * r * [1, g.uniform(.8, 1), squash]).reshape(-1, 3) + np.array(c, float)
    f = [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(m) for j in range(n)]
    return mesh(v, f, mat, smooth=True)


# ---------------------------------------------------------------- plants
def _leaf(p, d, up, L, w, sag=.3, n=7):
    """Points and faces of a bent leaf from p along d."""
    d = np.array(d, float) / np.linalg.norm(d)
    s = np.cross(d, np.array(up, float))
    s /= np.linalg.norm(s)
    v, f = [], []
    for i in range(n + 1):
        t = i / n
        c = np.array(p, float) + d * L * t + np.array((0, 0, -sag * L * t * t))
        h = w * math.sin(math.pi * min(1, .04 + t * .96)) ** .8 / 2 if t < 1 else 0.0
        lift = np.cross(s, d) * h * .35
        v += [c - s * h + lift, c, c + s * h + lift]
        if i:
            k = 3 * i
            f += [(k - 3, k - 2, k + 1, k), (k - 2, k - 1, k + 2, k + 1)]
    return v, f


@shape
def plant(at, height, leaves=9, col="#6FA15A", stem="#7F9A55", spread=.42, roots=0.0, fruit=None, seed=1):
    """Leafy plant or seedling.  roots = depth of its roots in mm below `at`; fruit = colour of small fruits or flowers."""
    g, a0 = np.random.default_rng(seed), np.array(at, float)
    line = [tuple(a0 + (math.sin(t * 2.5 + seed) * height * .02, 0, height * t)) for t in np.linspace(0, .93, 12)]
    rod(line, height * .014, solid(stem, .7))
    for k in range(leaves):
        t = .16 + .80 * k / max(1, leaves - 1)
        a, L = k * 2.4 + g.uniform(-.2, .2) + seed, height * spread * (1.05 - .55 * t) * g.uniform(.9, 1.1)
        d, p = np.array((math.cos(a), math.sin(a), .35 + .75 * t)), np.array(along(line, t))
        mesh(*_leaf(p, d, (0, 0, 1), L, L * .42), solid(shade(col, round(g.uniform(-.12, .14), 2)), .6), smooth=True)
        if fruit and k % 3 == 1:
            ball(p + d * L * .35 + (0, 0, -height * .03), height * .032, solid(fruit, .4))
    for k in range(7 if roots else 0):
        a, r = 2 * math.pi * k / 7 + seed, roots * (1 if k % 2 else .65)
        rod([tuple(a0 + (math.cos(a) * r * .55 * t ** .8 + g.uniform(-.03, .03) * r * t, math.sin(a) * r * .55 * t ** .8, -r * t)) for t in np.linspace(0, 1, 9)],
            height * .008, solid("#D8C3A0", .8))


@shape
def tree(at, height, kind="broad", col=None, trunk="#8C6B4F", seed=1):
    """Tree: broad (round crown of leaf clumps), conifer or bare."""
    g, a0, h = np.random.default_rng(seed), np.array(at, float), height
    col, bark = col or ("#7FA867" if kind == "broad" else "#5F8A68"), solid(trunk, .8)
    lathe([(0, h * .045), (h * .05, h * .030), (h * .45, h * .020), (h * (.9 if kind == "conifer" else .7), h * .006)], a0, (0, 0, 1), bark, n=24)
    if kind == "conifer":
        n, m = 7, 14
        for k in range(n):                                       # skirts of branches with a jagged rim
            z, r = h * (.16 + .115 * k), h * .20 * (1 - .82 * k / (n - 1)) + h * .02
            rim = [(r * (1.0 if i % 2 else .80) * g.uniform(.94, 1.06), math.pi * i / m + k, z - (h * .015 if i % 2 else 0)) for i in range(2 * m)]
            v = [a0 + (0, 0, z + h * .196)] + [a0 + (q * math.cos(t), q * math.sin(t), y) for q, t, y in rim] + [a0 + (0, 0, z + h * .02)]
            f = [q for i in range(2 * m) for q in ((0, 1 + i, 1 + (i + 1) % (2 * m)), (2 * m + 1, 1 + (i + 1) % (2 * m), 1 + i))]
            mesh(v, f, solid(shade(col, round(.05 * (k - 3) / 3, 2)), .8))
        return
    for k in range(9):
        a, t = k * 2.4 + seed, .34 + .045 * k
        e, s = a0 + (math.cos(a) * h * .19, math.sin(a) * h * .19, h * (t + .24)), a0 + (0, 0, h * t)
        rod([tuple(s), tuple((s + e) / 2 + (0, 0, h * .03)), tuple(e)], h * .008, bark)
        for j in (-1, 1) if kind == "bare" else ():
            b = (s + e) / 2 + (0, 0, h * .03)
            rod([tuple(b), tuple(b + (math.cos(a + j * .8) * h * .09, math.sin(a + j * .8) * h * .09, h * .13))], h * .005, bark)
    if kind == "broad":
        c0 = a0 + (0, 0, h * .68)
        for k in range(34):                                      # clumps evenly round an egg-shaped crown
            z = 1 - 2 * (k + .5) / 34
            q, a = math.sqrt(1 - z * z), k * 2.39996
            c = c0 + np.array((q * math.cos(a) * h * .21, q * math.sin(a) * h * .21, z * h * .23)) * g.uniform(.85, 1.08)
            stone(c, h * g.uniform(.085, .115), solid(shade(col, round(.10 * z + g.uniform(-.06, .06), 2)), .85), seed=k + seed * 50, squash=.85, rough=.13)
        ball(c0, h * .2, solid(shade(col, -.12), .9), squash=(1, 1, 1.1))


def grass(places, height, col="#86A86B", seed=1):
    """Small tufts at the given ground points."""
    g, V, F = np.random.default_rng(seed), [], []
    for p in places:
        for _ in range(5):
            a = g.uniform(0, 6.28)
            v, f = _leaf(p, (math.cos(a) * .45, math.sin(a) * .45, 1), (math.sin(a), -math.cos(a), .2), height * g.uniform(.7, 1.1), height * .14, .05, 4)
            F += [tuple(i + len(V) for i in q) for q in f]
            V += v
    with item("grass", "plant", hidden_ok=True):
        return mesh(V, F, solid(col, .8), smooth=True)
