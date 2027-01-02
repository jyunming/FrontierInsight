"""The view and all places, shared by the renderer (Blender) and the page (matplotlib).  Pure numpy.
World units are millimetres in print: x to the right, y away from the reader, z up.  Page: mm from the lower left."""
import math
import numpy as np


class Place:
    """A move, turn or scale of a group of parts.  Call it with a point to know where that point goes."""

    def __init__(self, M, spot=False):
        self.M, self.spot = np.array(M, float), spot

    def __call__(self, *p):
        p = p[0] if len(p) == 1 else p
        return tuple(float(q) for q in (self.M @ [*p, 1])[:3])

    def __matmul__(self, o):
        return Place(self.M @ o.M, self.spot or o.spot)

    @property
    def scale(self):
        return float(np.linalg.norm(self.M[:3, 0]))


def turn_matrix(axis, deg):
    a = np.array(axis, float) / np.linalg.norm(axis)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) * c + s * K + (1 - c) * np.outer(a, a)


class View:
    def __init__(self, w, h, yaw=0.0, pitch=0.0, look=(0, 0, 0), at=None, oblique=None, unit=None):
        """w, h: page in mm.  yaw > 0: seen more from the right.  pitch > 0: seen from above.
        look = the world point that lies at page point at (middle of the page when not given).
        oblique=(a, b): front faces stay true to scale, depth y runs a to the right and b up (then yaw = pitch = 0).
        unit=("m", 14.6): 1 m is drawn 14.6 mm long; give it when the drawing is to scale: sizes are then checked."""
        if w > 160 or h > 100:
            raise SystemExit(f"the page is {w:g} x {h:g} mm; it may be at most 160 x 100 mm")
        self.w, self.h, self.oblique, self.unit = w, h, oblique, unit
        y, p = math.radians(yaw), math.radians(pitch)
        self.right = np.array([math.cos(y), math.sin(y), 0.0])
        self.back = np.array([math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p)])
        self.up = np.cross(self.back, self.right)
        at = at or (w / 2, h / 2)
        self.mid = self.shear(look) + self.right * (w / 2 - at[0]) + self.up * (h / 2 - at[1])

    def shear(self, p, sign=1):
        p = np.array(p, float)
        if self.oblique:
            y = p[..., 1:2]
            p = p + sign * y * np.array([self.oblique[0], 0, self.oblique[1]])
        return p

    def proj(self, *p):
        """Place on the page of a world point."""
        d = self.shear(p[0] if len(p) == 1 else p) - self.mid
        return (self.w / 2 + float(d @ self.right), self.h / 2 + float(d @ self.up))

    def unproj(self, x, y, toward=0.0):
        """World point seen at page (x, y), `toward` mm nearer to the reader."""
        s = self.mid + self.right * (x - self.w / 2) + self.up * (y - self.h / 2) + self.back * toward
        return tuple(float(q) for q in self.shear(s, -1))

    def spot(self, at, scale=1.0, look=(0, 0, 0), toward=0.0):
        """Another place on the page (second panel, small copy, zoom): the world point look lands at page point at."""
        M = np.eye(4)
        M[:3, :3] *= scale
        M[:3, 3] = np.array(self.unproj(*at, toward)) - scale * np.array(look, float)
        return Place(M, True)

    def move(self, by=(0, 0, 0), turn=0.0, about=(0, 0, 0), axis=(0, -1, 0), scale=1.0):
        """Shift, turn, scale.  With the usual axis, turn > 0 is anticlockwise on the page."""
        M, a = np.eye(4), np.array(about, float)
        M[:3, :3] = turn_matrix(axis, turn) * scale
        M[:3, 3] = a - M[:3, :3] @ a + np.array(by, float)
        return Place(M)

    def ghost(self, middle):
        """For the pale earlier or later place of a body: a hair smaller and behind, so that it never cuts through the solid one."""
        return self.move(self.shear(-1.2 * self.back, -1), about=middle, scale=.994)


def even(n, free, r, taken=(), seed=1, rounds=50):
    """n places spread evenly over the free page points (N x 2), at least 2 r apart, also from taken [(x, y, r)...]."""
    g = np.random.default_rng(seed)
    c = np.array(free, float)
    for x, y, q in taken:
        c = c[np.hypot(c[:, 0] - x, c[:, 1] - y) > r + q]
    if len(c) == 0:
        raise ValueError("no free room at all for the contents: make them smaller or fewer")
    c = c[g.permutation(len(c))[:7000]]
    s, d = [c[0]], np.full(len(c), 1e9)
    while len(s) < n:                                    # each next one the farthest from all others
        d = np.minimum(d, ((c - s[-1]) ** 2).sum(1))
        s.append(c[d.argmax()])
    s = np.array(s)
    best, bd = s, 0.0
    for k in range(rounds):                              # then each to the middle of its own room
        D = ((s[:, None] - s[None]) ** 2).sum(-1) + np.eye(n) * 1e9
        if D.min() > min(bd, 4.4 * r * r):               # the most even one that has no overlap
            best, bd = s.copy(), D.min()
        near = ((c[:, None] - s[None]) ** 2).sum(-1).argmin(1)
        m = np.array([c[near == i].mean(0) if (near == i).any() else s[i] for i in range(n)])
        s = c[((c[:, None] - m[None]) ** 2).sum(-1).argmin(0)]
    if n > 1 and math.sqrt(bd) < 2 * r * .97:
        raise ValueError(f"{n} pieces of radius {r:.2f} mm do not fit without overlap (room for a radius of "
                         f"{math.sqrt(bd) / 2:.2f} mm): draw fewer or smaller ones")
    return [tuple(map(float, q)) for q in best]


def scatter(n, area, keep_off=(), r=1.0, seed=1):
    """n even places in a rectangle (x0, y0, x1, y1), off the rectangles keep_off."""
    x0, y0, x1, y1 = area
    c = np.random.default_rng(seed).uniform((x0 + r, y0 + r), (x1 - r, y1 - r), (9000, 2))
    for a, b, k, d in keep_off:
        c = c[~((c[:, 0] > a - r) & (c[:, 0] < k + r) & (c[:, 1] > b - r) & (c[:, 1] < d + r))]
    return even(n, c, r, seed=seed)
