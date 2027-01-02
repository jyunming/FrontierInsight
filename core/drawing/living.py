"""People and animals: round shapes fused into one skin, each place with its own colour.  All face +x, feet at `at`."""
import math
import bpy
import numpy as np
from parts import _mat, _mats, _skin, tone_of, _store, lin, shade, shape, stamp


class Body:
    """Overlapping round shapes, each with its colour, fused into one skin.  Also for any other soft body."""

    def __init__(self):
        self.b, self.dots = [], []

    def blob(self, c, r, col, tilt=0.0):
        self.b.append((np.array(c, float), np.array(r, float), math.radians(tilt), col))

    def limb(self, pts, rs, col, flat=1.0):
        """Chain of balls through points with changing radius; flat < 1: thin from side to side."""
        for a, b, r, s in zip(pts, pts[1:], rs, rs[1:]):
            n = max(2, int(math.dist(a, b) / (max(min(r, s), .012) * .35)))
            for t in np.linspace(0, 1, n + 1):
                q = r + (s - r) * t
                self.blob(np.array(a, float) + (np.array(b, float) - a) * t, (q, q * flat, q), col)

    def dot(self, c, r, col="#22262B"):
        self.dots.append((np.array(c, float), r, col))

    def skin(self, voxel, smooth=4, rough=.6):
        n, m = 16, 10
        t, p = np.meshgrid(np.linspace(0, math.pi, m + 1), 2 * math.pi * np.arange(n) / n, indexing="ij")
        u = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1).reshape(-1, 3)
        f = np.array([(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(m) for j in range(n)])

        def turned(q, a):
            return np.stack([q[..., 0] * math.cos(a) - q[..., 2] * math.sin(a), q[..., 1], q[..., 0] * math.sin(a) + q[..., 2] * math.cos(a)], -1)
        me = bpy.data.meshes.new("raw")
        me.from_pydata(np.concatenate([c + turned(u * r, a) for c, r, a, _ in self.b]).tolist(), [],
                       np.concatenate([f + i * len(u) for i in range(len(self.b))]).tolist())
        o = bpy.data.objects.new("raw", me)
        bpy.context.scene.collection.objects.link(o)
        q = o.modifiers.new("r", "REMESH")
        q.mode, q.voxel_size = "VOXEL", voxel
        q = o.modifiers.new("s", "SMOOTH")
        q.factor, q.iterations = .5, smooth
        me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        bpy.data.objects.remove(o)
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        best, who = np.full(len(v), 1e9), np.zeros(len(v), int)
        for i, (c, r, a, _) in enumerate(self.b):                  # each place takes the colour of the shape it lies on
            d = (np.linalg.norm(turned(v - c, -a) / r, axis=1) - 1) * r.min()
            k = d < best - 1e-4
            best[k], who[k] = d[k], i
        cols = np.array([lin(b[3]) for b in self.b])[who]
        faces = [tuple(p.vertices) for p in me.polygons]
        for c, r, col in self.dots:
            faces += [tuple(int(j) + len(v) for j in q) for q in f]
            v, cols = np.concatenate([v, c + u * r]), np.concatenate([cols, np.tile(lin(col), (len(u), 1))])
        out = bpy.data.meshes.new("figure")
        out.from_pydata(v.tolist(), [], faces)
        out.attributes.new("tone", "FLOAT_COLOR", "POINT").data.foreach_set("color", cols.astype(np.float32).ravel())
        out.polygons.foreach_set("use_smooth", [True] * len(out.polygons))
        k = ("toned", rough)
        if k not in _mats:
            m_, nt, end = _mat(k)
            b, a = _skin(nt, "#FFFFFF", rough, .2), nt.nodes.new("ShaderNodeAttribute")
            a.attribute_name = "tone"
            nt.links.new(tone_of(nt, "#FFFFFF", a.outputs["Color"]), b.inputs["Base Color"])
            b.inputs["Subsurface Weight"].default_value, b.inputs["Subsurface Scale"].default_value = .12, .5
            nt.links.new(b.outputs[0], end.inputs[0])
        out.materials.append(_mats[k])
        return out


def _kept(key, make):
    if key not in _store:
        _store[key] = make()
    return _store[key]


SKINS = ("#E3B08F", "#C98F6B", "#8F5F45", "#F0C6A8")
HAIRS = ("#4A3B33", "#2B2A2C", "#8A6A4A", "#B9B2AA")
CLOTH = (("#4F86A3", "#46505A"), ("#C27B4E", "#5A5F66"), ("#6E8F6B", "#4B4F58"), ("#8A6FA8", "#555B63"), ("#D3D7DB", "#4F86A3"))


@shape
def person(at, height, turn=0.0, pose="stand", look=0, shirt=None, trousers=None, hair="short", build=1.0, coat=False):
    """A person, `height` mm tall, turned by `turn` degrees.  pose: stand, walk, reach (one arm forward), carry (both), sit.
    look = 0, 1, 2 ...: another skin, hair and clothes; hair: short, long, hat, helmet; build: 0.9 slim to 1.15 broad;
    coat: long coat (white when no shirt colour is given)."""
    top, leg = shirt or ("#F3F5F7" if coat else CLOTH[look % 5][0]), trousers or CLOTH[look % 5][1]
    face, hc, shoe, w = SKINS[look % 4], HAIRS[(look * 3 + look // 4) % 4], "#33383E", build
    sit = pose == "sit"

    def z(q):
        return q - (.225 if sit else 0)

    def make():
        b = Body()
        b.blob((.004, 0, z(.918)), (.060, .052, .070), face)       # head, a little large: clear and friendly when small
        b.blob((.030, 0, z(.900)), (.036, .040, .044), face)
        b.blob((.066, 0, z(.908)), (.010, .009, .012), face)
        for s in (1, -1):
            b.blob((0, s * .053, z(.910)), (.012, .008, .018), face)
        b.limb([(-.006, 0, z(.86)), (-.004, 0, z(.80))], [.028, .034], face)
        if hair in ("helmet", "hat"):
            c, q = ("#E8C04A", 0) if hair == "helmet" else ("#C9A36B", 1)
            b.blob((-.004, 0, z(.950)), (.066, .059, .048), c)
            b.blob((.012, 0, z(.945)), (.078 + .016 * q, .062 + .024 * q, .009), c)
        else:
            b.blob((-.010, 0, z(.944)), (.063, .057, .052), hc)
            b.blob((-.030, 0, z(.915)), (.044, .054, .056), hc)
            if hair == "long":
                b.limb([(-.034, 0, z(.92)), (-.046, 0, z(.81))], [.050, .040], hc)
        for q in np.linspace(0, 1, 16):                            # trunk: chest wider than the waist
            b.blob((.013 * math.sin(6.5 * q - 1.2), 0, z(.52 + .27 * q)),       # hollow at the waist, round at the shoulders
                   (np.interp(q, (0, .3, .75, 1), (.062, .056, .066, .046)) * w, np.interp(q, (0, .35, .8, 1), (.086, .076, .104, .088)) * w, .035), top)
        b.limb([(0, -.085 * w, z(.785)), (0, .085 * w, z(.785))], [.036, .036], top)
        for h in np.linspace(.34, .54, 32) if coat and not sit else ():
            b.blob((0, 0, h), (.080 * w, .112 * w, .03), top)
        b.blob((-.004, 0, z(.505)), (.063 * w, .086 * w, .045), leg)
        for s in (1, -1):
            f, back = .125 * s if pose == "walk" else .012 * s, pose == "walk" and s < 0
            if sit:
                knee, ank = (.225, s * .056, .285), (.225, s * .056, .05)
            else:
                knee, ank = (f * .62 + .012, s * .048 * w, .275), (f - .035 * back, s * .048 * w, .055 + .018 * back)
            b.limb([(0, s * .046 * w, z(.50)), knee, ank], [.057 * w, .040 * w, .029], leg)
            b.limb([(ank[0] - .008, ank[1], ank[2] - .025), (ank[0] + .058, ank[1] * 1.12, ank[2] - .034)], [.027, .021], shoe)
            if pose == "carry" or (pose == "reach" and s < 0):
                el, ha = (.055, s * .140 * w, z(.655)), (.185, s * .110, z(.665 if pose == "reach" else .625))
            elif sit:
                el, ha = (.03, s * .142 * w, z(.64)), (.15, s * .085, z(.545))
            else:
                el, ha = (-f * .28 - .008, s * .150 * w, z(.625)), (-f * .55 + .035, s * .150 * w, z(.495))
            b.limb([(0, s * .118 * w, z(.778)), el, tuple(np.array(el) + (np.array(ha) - el) * .85)], [.036 * w, .029 * w, .023], top)
            b.blob(ha, (.023, .017, .026), face)
        for c, *_ in b.b:                                          # nobody stands like a post: the body leans from the hips
            c[0] += {"walk": .17, "carry": -.05, "sit": .10}.get(pose, .04) * max(0, c[2] - z(.52))
        return b.skin(.0085, 3)
    return stamp(_kept(("person", pose, top, leg, look, hair, w, coat), make), at, height, turn)


# body length, body depth, leg, neck (length, angle), head (length, depth), ear (length, 1 upright, 0 to the side, -1 hanging),
# tail (length, thickness, angle), coat, second colour (belly, muzzle, tail end), radius of a leg
ANIMALS = {"dog": (.62, .25, .35, (.19, 50), (.27, .10), (.11, -1), (.34, .024, 40), "#B98A5E", "#EFE3D3", .024),
           "fox": (.60, .19, .36, (.17, 42), (.27, .085), (.12, 1), (.52, .068, -22), "#CF7A45", "#F6EEE6", .020),
           "cat": (.52, .19, .27, (.11, 45), (.145, .095), (.075, 1), (.46, .022, 55), "#8C9298", "#E6E8EA", .020),
           "mouse": (.44, .23, .13, (.06, 25), (.24, .10), (.10, 1), (.52, .012, 5), "#A9A39F", "#F0D9D2", .016),
           "sheep": (.62, .33, .32, (.14, 38), (.22, .09), (.09, 0), (.12, .035, -60), "#F1EEE6", "#5B5550", .022),
           "pig": (.74, .38, .21, (.08, 15), (.27, .135), (.10, 1), (.12, .012, 30), "#EDB7A8", "#E29E8E", .032),
           "cow": (.86, .45, .38, (.22, 26), (.32, .125), (.12, 0), (.44, .018, -78), "#9A6B4C", "#F2EADF", .033),
           "horse": (.78, .34, .52, (.38, 52), (.34, .10), (.09, 1), (.48, .040, -62), "#A56A42", "#4A3B33", .026),
           "deer": (.66, .27, .50, (.33, 60), (.25, .08), (.13, 1), (.10, .030, -30), "#B9875A", "#F3EADD", .019)}
HOOF = ("sheep", "pig", "cow", "horse", "deer")


@shape
def animal(at, size, kind="dog", turn=0.0, pose="stand", look=0, coat=None, belly=None):
    """Four-legged animal; `size` = length of its body in mm, chest to rump.
    kind: dog fox cat mouse sheep pig cow horse deer rabbit, or an own row like those of ANIMALS.
    pose: stand, walk, graze (head down).  look = 0, 1, 2: slightly other stand and tone, for groups."""
    g = look % 3
    if kind == "rabbit":
        c1, c2 = shade(coat or "#A89584", (0, .12, -.10)[g]), belly or "#F2ECE6"
        return stamp(_kept(("rabbit", pose, c1, c2, g), lambda: _rabbit(pose, c1, c2, g)), at, size / .75, turn)
    row = ANIMALS.get(kind) if isinstance(kind, str) else kind
    c1, c2 = shade(coat or row[7], (0, .12, -.10)[g]), belly or row[8]
    return stamp(_kept(("animal", kind, pose, c1, c2, g), lambda: _four_legs(kind, row, pose, c1, c2, g)), at, size / row[0], turn)


def _four_legs(kind, row, pose, c1, c2, g):
    L, D, leg, (nl, na), (hl, hd), (el, eu), (tl, tr, ta), _, _, thin = row
    b, r, zb = Body(), D / 2, leg + D * .42
    x1, x0, side = L / 2 - r * .7, -L / 2 + r * .7, .80 if D < .3 else .72
    Y = np.array((0.0, 1.0, 0.0))
    for q in np.linspace(0, 1, 20):                                # trunk: deep chest, drawn-in belly
        k = np.interp(q, (0, .15, .45, .78, 1), (.86, 1.0, .82, 1.04, .84))
        back = r * np.interp(q, (0, .18, .5, .8, 1), (-.16, .10, -.10, .10, .06)) * (-1.6 if kind in ("cat", "mouse") else 1)      # hollow or arched, high at rump and shoulders
        b.blob((x0 + (x1 - x0) * q, 0, zb + r * (1 - k) * .8 + back), (r * .8, r * side * k, r * k), c1)
    if kind not in ("sheep", "horse", "pig"):
        b.blob(((x0 + x1) / 2, 0, zb - r * .22), ((x1 - x0) * .52, r * side * .72, r * .80), c2)
    # neck and head
    down = pose == "graze"
    a = math.radians(-38 if down else na + (0, -7, 6)[g])
    s0 = np.array((x1 + r * .25, 0, zb + r * .32))
    n1 = s0 + np.array((math.cos(a), 0, math.sin(a))) * (max(nl, leg * .55) if down else nl)
    b.limb([s0 - (r * .3, 0, r * .1), s0 + (n1 - s0) * .5, n1], [r * .78, (r * .78 + min(r * .72, hd * 1.35)) * .46, hd * .82], c1)
    t = math.radians(-62 if down else -24)
    d, up = np.array((math.cos(t), 0, math.sin(t))), np.array((-math.sin(t), 0, math.cos(t)))
    fc, long = c2 if kind == "sheep" else c1, hl > .3
    b.blob(n1 + d * hd * .2, (hd, hd * .84, hd * .92), fc, math.degrees(t))
    tip = n1 + d * (hl - hd * .5)
    b.limb([n1 + d * hd * .5 - up * hd * .12, tip - up * hd * .22], [hd * .70, hd * (.52 if long or kind == "pig" else .36)], fc)
    b.blob(tip - up * hd * .32, (hd * .42, hd * .36, hd * .30), shade(fc, -.12) if kind in ("horse", "pig") else c2, math.degrees(t))
    if kind not in ("horse", "pig", "cow", "sheep"):
        b.dot(tip + d * hd * .34 - up * hd * .08, hd * .16, "#33302E")
    for s in (1, -1):
        e0 = n1 - d * hd * .30 + up * hd * .62 + Y * s * hd * .52
        round_ = kind == "mouse"
        if eu > 0:
            b.limb([e0, e0 + up * el * .55 - d * el * .1 + Y * s * el * .18, e0 + up * el - d * el * .25 + Y * s * el * .22],
                   [hd * .36, hd * (.7 if round_ else .40), hd * (.55 if round_ else .10)], c1, .55)
        else:
            b.limb([e0, e0 + Y * s * el * (.35 if eu else .9) - up * el * (.9 if eu else .15)], [hd * .30, hd * .24], shade(fc, -.18), .7)
        b.dot(n1 + d * hd * .55 + up * hd * .34 + Y * s * hd * .70, hd * .13)
        # legs
        y, w = s * r * side * .52, max(thin * 1.7, r * .36)
        f = (.40 * leg * s if pose == "walk" else .015 * s * (1 + g)) * 1.1
        foot, fx, bx = "#4A443F" if kind in HOOF else c1, x1 + r * .02, x0 - r * .05
        b.limb([(fx, y, zb - r * .25), (fx + f * .55 + leg * .02, y, leg * .50), (fx + f, y, thin * 1.1)], [w, thin * 1.25, thin], c1)
        b.limb([(bx, y, zb - r * .1), (bx + leg * .09 - f * .4, y, leg * .66), (bx - leg * .10 - f * .8, y, leg * .40), (bx - leg * .05 - f, y, thin * 1.1)],
               [w * 1.45, w * .85, thin * 1.15, thin], c1)
        for x in (fx + f, bx - leg * .05 - f):
            b.limb([(x, y, thin * 1.5), (x + thin * .9, y, thin * .85)], [thin * 1.12, thin * .95], foot)
    # tail
    a, t0 = math.radians(ta), np.array((x0 - r * .65, 0, zb + r * .52))
    q = [t0 + np.array((-math.cos(a) * k * tl, 0, math.sin(a) * k * tl + .10 * tl * math.sin(3 * k))) for k in (0, .3, .65, 1)]
    b.limb(q[:3], [tr * .7, tr * 1.05, tr], c2 if kind == "horse" else c1)
    b.limb(q[2:], [tr, tr * (1.5 if kind == "cow" else .3)], c2 if kind in ("fox", "horse") else c1)
    # what only some have
    if kind == "horse":
        n = np.array((-math.sin(math.radians(na)), 0, math.cos(math.radians(na))))
        for k in np.linspace(.1, 1.05, 9):
            b.blob(s0 + (n1 - s0) * k + n * hd * 1.4 * (1.05 - .25 * k), (.035, .016, .035), c2)
    for s in (1, -1):
        if kind == "deer" and g != 1:
            q = n1 + up * hd * .7 + Y * s * hd * .3
            k = [q, q + (-.05, s * .06, .11), q + (.0, s * .10, .22), q + (.05, s * .09, .30)]
            for ln, rr in ((k, [.013, .012, .011, .008]), ([k[1], k[1] + (.07, 0, .07)], [.011, .008]), ([k[2], k[2] + (-.05, s * .03, .07)], [.010, .008])):
                b.limb(ln, rr, "#6B5844")
        if kind == "cow":
            q = n1 + up * hd * .72 + Y * s * hd * .45
            b.limb([q, q + (0, s * .06, .02), q + (.02, s * .08, .08)], [.018, .015, .008], "#E9E0CF")
    if kind == "sheep":
        rnd = np.random.default_rng(g)
        for _ in range(150):
            v = rnd.normal(size=3)
            v /= np.linalg.norm(v)
            b.blob(np.array(((x0 + x1) / 2, 0, zb)) + v * ((x1 - x0) / 2 + r * .75, r * side * 1.02, r), (.042,) * 3, c1)
    return b.skin(.0105 if thin < .03 else .012)


def _rabbit(pose, c1, c2, g):
    b, lean = Body(), (.0, .06, -.05)[g]
    b.blob((-.20, 0, .27), (.27, .17, .22), c1, 8)
    b.blob((.07, 0, .25), (.23, .135, .16), c1)
    b.blob((-.02, 0, .17), (.26, .11, .11), c2)
    h = np.array((.40, 0, .20) if pose == "graze" else (.33, 0, (.46, .43, .49)[g]))
    b.limb([(.15, 0, .28), h - (.06, 0, .02)], [.12, .085], c1)
    b.blob(h, (.125, .088, .098), c1, -22)
    b.blob(h + (.09, 0, -.042), (.07, .058, .055), c2, -20)
    b.dot(h + (.158, 0, -.045), .014, "#7A5650")
    for s in (1, -1):
        b.limb([h + (-.05, s * .040, .07), h + (-.10 - lean * .5, s * .062, .20), h + (-.17 - lean, s * .080, .335)], [.032, .046, .020], c1, .6)
        b.dot(h + (.045, s * .074, .028), .0165)
        b.blob((-.20, s * .10, .19), (.165, .08, .165), c1)
        b.blob((-.09, s * .13, .04), (.155, .048, .04), c1)
        b.limb([(.19, s * .065, .2), (.23, s * .065, .05)], [.052, .036], c1)
        b.blob((.26, s * .065, .035), (.065, .038, .033), c2)
    b.blob((-.47, 0, .30), (.075, .075, .075), c2)
    return b.skin(.012)


@shape
def bird(at, size, turn=0.0, pose="stand", coat="#5E88A6", belly="#F1E6D8", beak="#D9952F"):
    """Small bird, about `size` mm from beak to tail end.  pose: stand, or fly (wings spread, `at` = its middle)."""
    def make():
        b, dark, fly = Body(), shade(coat, -.25), pose == "fly"
        z = .0 if fly else .34
        b.blob((0, 0, z), (.26, .15, .155), coat, 4 if fly else 18)
        b.blob((.05, 0, z - .035), (.22, .135, .135), belly, 4 if fly else 18)
        h = np.array((.25, 0, z + (.07 if fly else .17)))
        b.limb([(.13, 0, z + .05), h], [.13, .10], coat)
        b.blob(h, (.112, .10, .10), coat)
        b.limb([h + (.09, 0, -.01), h + (.19, 0, -.03)], [.034, .008], beak)
        b.limb([(-.2, 0, z - .01), (-.36, 0, z - (.02 if fly else .10)), (-.58, 0, z - (.02 if fly else .18))], [.09, .055, .05], dark, .9)
        for s in (1, -1):
            b.dot(h + (.045, s * .088, .022), .016)
            if fly:
                for k in np.linspace(0, 1, 22):
                    b.blob((.03 - .16 * k ** 2, s * (.10 + .55 * k), z + .05 + .16 * math.sin(k * 2.2)), (.15 * (1 - .75 * k ** 2), .035, .020), dark if k > .72 else coat)
            else:
                b.blob((-.07, s * .135, z + .01), (.24, .032, .095), dark, 16)
                b.limb([(.0, s * .05, .22), (.03, s * .05, .02)], [.018, .013], beak)
                b.limb([(-.01, s * .05, .014), (.09, s * .05, .014)], [.014, .012], beak)
        return b.skin(.010, 3)
    return stamp(_kept(("bird", pose, coat, belly, beak), make), at, size, turn)


@shape
def fish(at, size, turn=0.0, coat="#6C9DB8", belly="#EAF1F3", fin=None):
    """Fish, `size` mm long, its middle at `at`."""
    def make():
        b, f = Body(), fin or shade(coat, -.28)
        for q in np.linspace(0, 1, 60):
            k = math.sin(math.pi * (.10 + .86 * (1 - q) ** 1.15)) ** .8
            b.blob((.44 - .72 * q, 0, 0), (.05, .072 * k + .008, .155 * k + .015), coat)
            b.blob((.44 - .72 * q, 0, -.055 * k), (.05, .064 * k + .004, .10 * k + .006), belly)
        for s in (1, -1):
            b.limb([(-.27, 0, 0), (-.40, 0, s * .085), (-.50, 0, s * .155)], [.034, .048, .024], f, .28)
            b.limb([(.13, s * .062, -.04), (.02, s * .12, -.10)], [.036, .020], f, .5)
            b.dot((.34, s * .044, .028), .020)
        b.limb([(.12, 0, .13), (.0, 0, .195), (-.12, 0, .15), (-.17, 0, .09)], [.030, .042, .034, .02], f, .28)
        b.limb([(-.06, 0, -.13), (-.15, 0, -.145)], [.03, .018], f, .3)
        return b.skin(.0085, 3, .4)
    return stamp(_kept(("fish", coat, belly, fin), make), at, size, turn)
