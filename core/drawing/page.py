"""Words, leaders, arrows, sizes and small charts put on the rendered picture as vectors, in mm from the lower left.
Everything is also kept in the record, with what it belongs to, so that check.py can test it on the picture.
A place: "bead" (its best seen place), ("bead", 3) the third one, ("bead", (x, y, z)) a point in the bead's own mm;
for words and plain lines also a page point (x, y) or a point of the scene (x, y, z)."""
import json
import math
import re
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as _fm
FONTS = [q for q in ("Arial", "Liberation Sans", "DejaVu Sans") if q in {e.name for e in _fm.fontManager.ttflist}][:1]
matplotlib.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.family": FONTS})
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL import Image
from seen import WAYS, Seen, runs_through
from smooth import smooth_flat

PT = 25.4 / 72
INK, SOFT, GREY = "#1F2328", "#58606A", "#8D949B"
COLOUR = dict(force="#B8371F", flow="#1D5F8A", motion=INK, link=INK, step="#C9CDD1")
LONG = dict(force=10, flow=11, motion=9, link=9, step=10)          # usual length of an arrow that ends free, mm
LINE = .78                                   # part of the asked width that a line of the page is drawn with
LEAD = "#4A525A"                             # leaders, zoom lines
SUP, SUB, SMALL = 0.33, -0.16, 0.75          # height of raised and lowered text, and its size


def plain(s):
    return re.sub(r"[*{}^_]", "", s).replace("\n", " ") if s else None


def way_of(way):
    if isinstance(way, str) and way not in WAYS:
        raise SystemExit(f"way={way!r} is not known: {', '.join(WAYS)}, along, or a direction in the scene (dx, dy, dz)")
    w = np.array(WAYS[way] if isinstance(way, str) else way, float)
    return w / np.linalg.norm(w)


class Page:
    def __init__(self, view, stem=None):
        self.v = view      # a whole number of 300 dpi pixels: else one row of the render is dropped and edges get a step
        self.fig = plt.figure(figsize=[(round(q / 25.4 * 300) + 1e-4) / 300 for q in (view.w, view.h)], facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, view.w)
        self.ax.set_ylim(0, view.h)
        self.ax.axis("off")
        self.words, self.lines, self.leaders, self.arrows, self.sizes, self.cross, self.panels, self.drawn, self.rings, self.marks = ([] for _ in range(10))
        self.seen, self.stem = Seen(stem), stem
        self.ax.imshow(Image.open(stem + ".png"), extent=(view.w * 2e-6, view.w * (1 - 2e-6), view.h * 2e-6, view.h * (1 - 2e-6)), zorder=2, interpolation="none", aspect="auto")

    # ---- places
    def p(self, q, near=None):
        if isinstance(q, str) or isinstance(q[0], str) and isinstance(q[1], int):
            return self.seen.best(q, near)
        if isinstance(q[0], str):
            return tuple(self.seen.world(self.seen.own(q)[0], q[1]))
        return self.v.proj(q) if len(q) == 3 else (float(q[0]), float(q[1]))

    @staticmethod
    def _name(q):
        """The object that a place belongs to: "name" or ["name", 3]; None for a bare point."""
        return q if isinstance(q, str) else None if q is None or not isinstance(q[0], str) else list(q) if isinstance(q[1], int) else q[0]

    # ---- plain shapes
    def poly(self, pts, fc, a=1.0, ec="none", lw=0.4, z=3):
        q = np.array([self.p(s) for s in pts])
        self.ax.add_patch(Polygon(q, closed=True, fc=fc, ec=ec, lw=lw, alpha=a, zorder=z, joinstyle="round"))
        self.drawn.append(_r([*q.min(0), *q.max(0)]))

    def disc(self, c, r, fc="white", ec=INK, lw=0.5, z=6):
        self.ax.add_patch(Circle(self.p(c), r, fc=fc, ec=ec, lw=lw, zorder=z))

    def ring(self, at, r=.9, fill="white", col=INK, lw=.9):
        """Small ring that marks a point (a pivot, a joint, a sensor).  Leaders to it stop at its rim."""
        self.disc(at, r, fill, col, lw * .8, z=7.5)
        self.rings.append((self.p(at), r))
        self.marks.append(dict(kind="ring", on=self._name(at) or (self.seen.at(self.p(at)) or [None])[0], at=_r(self.p(at))))

    def line(self, pts, col=INK, lw=0.5, z=5, dash=None, *, name=None):
        """Thin line through places.  name = what it stands for; it is needed, and WORDS has an entry for it."""
        if not name:
            raise SystemExit("p.line needs name=, the words that say what the line stands for")
        self._line(pts, col, lw, z, dash, name=name, own=True)

    def _line(self, pts, col=INK, lw=0.5, z=5, dash=None, *, watch=True, name=None, own=False):
        """Thin line through places.  dash=(3, 2).  name = the words of the figure that say what it is (needed when a dashed
        line runs over a body).  watch: words must keep off it."""
        q = [self.p(s) for s in pts]
        f = smooth_flat([s[:2] for s in q])
        self.ax.plot(f[:, 0], f[:, 1], color=col, lw=max(.3, lw * (LINE if lw < 1.5 else 1)), zorder=z, solid_capstyle="butt", solid_joinstyle="round", dashes=dash or (None, None))
        if watch or dash or own:
            self.lines.append(dict(path=[_r(s) for s in q], half=round(lw * PT / 2, 3), dashed=bool(dash), name=name, own=own))

    # ---- arrows: said by what they start on, what they end on and which way they point; the places are found on the picture
    def arrow(self, start=None, end=None, kind="link", way=None, text=None, at=None, length=None, bend=0.0, size=1.0, col=None, off=0.0, *, free=None, tsize=8, tcol=None):
        """arrow("rabbit", "fox")                     from one to the other, rim to rim (bend: curved to the left of its way)
        arrow("block", way="down", kind="force")   starts on the block: a force in its middle (with a dot), the others at its rim
        arrow(end="block", way="left")             comes from the right and ends on the block
        arrow(end="pipe"), arrow("pipe")           into, out of: a long body has its own way, from its first point to its last
        arrow("pipe", way="along")                 inside it, along that way
        way: left right up down front back, or (dx, dy, dz) in the scene; a list of ways gives equal arrows, one each.
        at: where on the body: how far up it (from the left when the way is upright), 0 to 1; "rim"; or (x, y, z) in its own mm.
        off: so many mm beside the body, to the left of the way (< 0: right).  length: true mm in the scene.
        free="reason": the arrow belongs to no object (an axis of values, ...); start and end are then page or scene points."""
        if isinstance(way, list):
            for i, w in enumerate(way):
                self.arrow(start, end, kind, w, None if i else text, at, length, bend, size, col, off, free=free, tsize=tsize, tcol=tcol)
            return
        rec = dict(kind=kind, text=plain(text), raw=text, start_on=self._name(start), end_on=self._name(end), way=way, off=off, free=free, true_mm=None)
        if free:
            q = self._bow(np.array(self.p(start)), np.array(self.p(end)), bend)
        elif any(q is not None and self._name(q) is None for q in (start, end)) or start is None and end is None:
            raise SystemExit('an arrow starts on and ends on objects, given by name; or say free="why it belongs to none"')
        elif start and end:
            q = self._between(start, end, bend)
        else:
            q, rec["way"], rec["true_mm"] = self._on_one(start, end, kind, way, at, length or LONG[kind] * size ** .5, bend, off)
        if np.linalg.norm(q[-1] - q[0]) < 1.5:
            raise SystemExit(f"arrow {text or kind!r} from {start} to {end} has no room: move the objects apart, or give a way and length")
        dot = kind == "force" and bool(start) and at != "rim" and not off and not free
        self._keep(rec, q, self._draw(q, kind, size, col or COLOUR[kind], dot))
        if text:
            self._name_arrow(q, self._head, text, tsize, tcol or (INK if kind == "step" else col or COLOUR[kind]), rec)

    @staticmethod
    def _bow(A, B, bend=0.0):
        t, n = np.linspace(0, 1, 81)[:, None], np.array([-(B - A)[1], (B - A)[0]])
        return (1 - t) ** 2 * A + 2 * t * (1 - t) * ((A + B) / 2 + n * bend * 2) + t * t * B

    def _keep(self, rec, q, half):
        self.lines += [dict(path=[_r(q[i]), _r(q[i + 8])], half=half, dashed=False, name=None) for i in range(0, 80, 8)]
        self.arrows.append(dict(rec, start_mm=_r(q[0]), end_mm=_r(q[-1]), path=[_r(k) for k in q[::4]]))

    def _between(self, a, b, bend):
        """From rim to rim of two objects.  Of a name with many the two nearest ones are taken."""
        S = self.seen
        mid = {i: np.array(S.box([i])).reshape(2, 2).mean(0) for i in S.own(a) + S.own(b)}
        i, j = min(((i, j) for i in S.own(a) for j in S.own(b) if i != j), key=lambda k: np.linalg.norm(mid[k[0]] - mid[k[1]]))
        ends = []
        for k, o in ((i, j), (j, i)):                    # small things: through the middle; large ones: from their near side
            x0, y0, x1, y1 = S.box([k])
            n = S.all[k]["name"]
            ends.append(mid[k] if min(x1 - x0, y1 - y0) < 14 and S.touches([k], mid[k], .3) else np.array(S.best((n, S.ids[n].index(k) + 1), mid[o])))
        q = self._bow(*ends, bend)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        q = np.array([[np.interp(t, s, q[:, k]) for k in (0, 1)] for t in np.linspace(0, s[-1], 401)])
        px = tuple(np.clip((q[:, ::-1] * S.k).astype(int), 0, np.array(S.top.shape) - 1).T)
        last = int(np.r_[S.pixels_of([j])[px], True].argmax())
        first = int(max(np.nonzero(S.pixels_of([i])[px][:last])[0], default=0))
        step = s[-1] / 400
        if (last - first) * step > 4.5:
            first, last = first + .6 / step, last - .5 / step
        else:                                            # they touch: from inside the one to inside the other
            first, last = max(0, (first + last) / 2 - 4.5 / step), min(400, (first + last) / 2 + 4.5 / step)
        return np.array([[np.interp(t, np.arange(401), q[:, k]) for k in (0, 1)] for t in np.linspace(first, last, 81)])

    def _on_one(self, start, end, kind, way, at, length, bend, off):
        """An arrow that has an object at one end only: its way on the page, the way it was asked for, its true length."""
        S, body = self.seen, start or end
        i = max(S.own(body), key=lambda k: S.all[k]["seen_mm2"])
        if way in (None, "along"):
            ln = max((np.array(S.all[k]["axis_mm"]) for k in S.family([i]) if S.all[k]["axis_mm"]), key=lambda q: np.linalg.norm(q[-1] - q[0]), default=None)
            if ln is None:
                raise SystemExit(f"{body!r} has no way of its own (only tubes, pipes, rods, beams have one): give way=")
            if way:
                return np.array([along(ln, f) for f in np.linspace(.12, .88, 81)]), "along", None
            p, d = (ln[-1], ln[-1] - along(ln, .97)) if start else (ln[0], along(ln, .03) - ln[0])
            d = d / np.linalg.norm(d)
            q = (p + d * .6, p + d * (.6 + length)) if start else (p - d * (.6 + length), p - d * .6)
            return self._bow(*q, bend), "out of" if start else "into", None
        w = way_of(way)
        way = way if isinstance(way, str) else [round(float(q), 3) for q in w]
        g = S.flow(w)
        if np.linalg.norm(g) < .3:
            raise SystemExit(f"an arrow {way!r} points at the reader in this view: it cannot be seen")
        u = g / np.linalg.norm(g)
        if off:                                          # beside the body, about its middle
            m = np.array([-u[1], u[0]])
            y, x = np.nonzero(S.pixels_of([i]))
            t = np.c_[x, y] / S.k
            far = (t @ m).max() + off if off > 0 else (t @ m).min() + off
            p = m * far + u * ((t @ u).max() + (t @ u).min()) / 2 - g * length / 2
        elif start and kind == "force" and at != "rim":
            lo, hi = np.array(S.all[i]["box"])
            c, k = (lo + hi) / 2, 0 if abs(w[2]) > .7 else 2
            c[1] = lo[1] if self.v.oblique else c[1]     # in an oblique view the front face is the drawing plane
            if isinstance(at, (int, float)):
                c[k] = lo[k] + (hi - lo)[k] * at
            p = S.world(i, at if isinstance(at, (tuple, list)) else c)
        else:
            p = S.meets(i, w, None if at == "rim" else at, leave=bool(start))
            p = p + u * (.6 if kind != "force" else 0) if start else p - u * .3 - g * length
        return self._bow(p, p + g * length, bend), way, length

    def load(self, on, way="down", sizes=(8, 8), n=7, text=None, col=COLOUR["force"], size=.42, part=(0, 1)):
        """Load spread over a face (pressure, wind, own weight): small arrows that all end on the object `on`.
        way as in arrow: the face that it meets carries the load, drawn along its front edge; sizes = length of the arrows at the
        lower (or left) end and at the other end, 0 allowed; part = (from, to) of the face.
        way="in": square on the whole seen outline of a round body, from outside; way="out": from within."""
        S, i = self.seen, max(self.seen.own(on), key=lambda k: self.seen.all[k]["seen_mm2"])
        if way in ("in", "out"):
            m = S.pixels_of([i])
            c, R = np.array(np.nonzero(m)[::-1]).mean(1) / S.k, np.arange(0, 200, .1)[:, None]

            def rim(a):
                q = c + np.array([math.cos(a), math.sin(a)]) * R
                x, y = (q * S.k).astype(int).T
                ok = (x >= 0) & (y >= 0) & (x < m.shape[1]) & (y < m.shape[0])
                return q[ok][np.nonzero(m[y[ok], x[ok]])[0].max()]
            ends = []
            for a in 2 * math.pi * (np.arange(n) + .5) / n:
                t = rim(a + .15) - rim(a - .15)
                d = np.array([t[1], -t[0]]) / np.linalg.norm(t) * (1 if way == "out" else -1)
                ends.append((rim(a) - d * (sizes[0] + .2), rim(a) - d * .2))
        else:
            w, (lo, hi) = way_of(way), np.array(S.all[i]["box"])
            k, q = 0 if abs(w[2]) > .7 else 2, (lo + hi) / 2 - w * (hi - lo) / 2
            q[1], ends = lo[1] if abs(w[1]) < .7 else q[1], []
            for t, s in zip(np.linspace(*part, n), np.linspace(*sizes, n)):
                q[k] = lo[k] + (hi - lo)[k] * t
                ends.append((S.world(i, q) - S.flow(w) * s, S.world(i, q)))
            self.ax.add_patch(Polygon([e[0] for e in ends] + [e[1] for e in ends[::-1]], closed=True, fc=col, ec="none", alpha=.14, zorder=3.5))
            self._line([tuple(e[0]) for e in ends], col, .7)
        for a, b in ends:
            if np.linalg.norm(b - a) > 1.2:
                q = self._bow(a, b)
                self._keep(dict(kind="load", text=plain(text), raw=text, start_on=None, end_on=on, way=way, off=0, free=None, true_mm=None), q, self._draw(q, "force", size, col))
        if text:
            t = np.array([e[0] for e in ends])           # beside the tails, on the side away from the body
            k = len(ends) // 2
            u = ends[k][0] - ends[k][1]
            if way not in ("in", "out"):
                d = t[-1] - t[0]
                u = np.array([-d[1], d[0]]) * np.sign(-d[1] * u[0] + d[0] * u[1])
            self._beside(t[k], u / np.linalg.norm(u), text, 8, col, "arrow")

    def _on(self, bx):
        """The one object that lies under the whole of a page box, or None."""
        u = self.seen.under(bx)
        return next((n for n in u if u[n] > .93 and n != "zoom background"), None)

    def _beside(self, q, u, text, size, col, src):
        """Words that touch the point q from the side u."""
        w, h = self._size(text, size)
        c = q + u * (1.2 + (w * abs(u[0]) + h * abs(u[1])) / 2)
        self.text(tuple(c), text, size, col, "center", on=self._on((c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)), src=src)

    def _name_arrow(self, q, half, text, size, col, rec):
        """The words of an arrow: beside its way, where they hide nothing."""
        w, h = self._size(text, size)
        mine, best = {n if isinstance(n, str) else n[0] for n in (rec["start_on"], rec["end_on"]) if n}, None
        for j, f in enumerate((.5, .3, .7, .1, .9)):
            k = min(int(f * len(q)), len(q) - 2)
            d = q[k + 1] - q[k]
            for s in (1, -1):
                u = np.array([-d[1], d[0]]) / np.linalg.norm(d) * s
                c = q[k] + u * (half + .9 + (w * abs(u[0]) + h * abs(u[1])) / 2)
                bx = c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2
                part = self.seen.under(bx)
                part.pop("zoom background", None)
                on = next((m for m in sorted(part, key=lambda m: m not in mine) if part[m] > .93), None)
                bad = .1 * j + (.05 if s < 0 else 0) + (.5 + (on not in mine) if on else 4 * max(part.values(), default=0))
                bad += sum(5 for o in self.words if bx[0] < o["box"][2] + .5 and o["box"][0] < bx[2] + .5 and bx[1] < o["box"][3] + .5 and o["box"][1] < bx[3] + .5)
                bad += sum(1 for l in self.lines if runs_through(l, bx, .3)) + 9 * (bx[0] < 1 or bx[1] < 1 or bx[2] > self.v.w - 1 or bx[3] > self.v.h - 1)
                if best is None or bad < best[0]:
                    best = bad, c, on
        self.text(tuple(best[1]), text, size, col, "center", on=best[2], src="arrow")

    def _draw(self, q, kind, size, col, dot=False):
        """Each kind of arrow has its own look; gives back half its width, the room that words and lines keep from it.  q: 81 points."""
        L = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
        wide, lw = dict(force=(3.0, 2.2), flow=(4.4, 0), motion=(2.0, 1.0), link=(1.6, 1.0), step=(7.0, 0))[kind]
        half = (2.3 if kind == "flow" else 3.6) * size / 2 if kind in ("flow", "step") else lw * size ** .8 * PT / 2
        self._head = max(half, wide * size * .4)
        #             head: long, wide, notch; shaft at its tail and at the head, mm
        long, broad, notch, w0, w1 = dict(force=(3.5, 2.45, .16, .62, .68), flow=(3.5, 3.5, .0, .9, 1.75), motion=(2.1, 1.35, .22, .30, .30), link=(2.1, 1.3, .22, .28, .30), step=(3.7, 5.6, .0, 2.9, 2.9))[kind]
        k = size if kind in ("flow", "step") else size ** .85
        long, broad, w0, w1 = min(long * k, .48 * L), broad * k, w0 * size ** .8 if kind not in ("flow", "step") else w0 * size, w1 * size ** .8 if kind not in ("flow", "step") else w1 * size
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        at = lambda t: np.stack([np.interp(t, s, q[:, i]) for i in (0, 1)], -1)
        B, neck = q[-1], s[-1] - long * (1 - notch)
        d = B - at(s[-1] - long)
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        t = np.linspace(0, neck, 80)
        body = at(t)
        body[-1] = B - d * long * (1 - notch)
        g = np.gradient(body, axis=0)
        nn = np.stack([-g[:, 1], g[:, 0]], 1) / np.linalg.norm(g, axis=1)[:, None]
        nn[-1] = n
        w = (w0 + (w1 - w0) * t / max(neck, 1e-6))[:, None] / 2
        base = B - d * long
        if kind == "motion":
            self.ax.plot(body[:, 0], body[:, 1], color=col, lw=w1 / PT, zorder=6, dashes=(2.6, 2.1), dash_capstyle="round", solid_capstyle="round")
            self.ax.add_patch(Polygon([base + n * broad / 2, B, base - n * broad / 2, body[-1]], closed=True, fc=col, ec=col, lw=.25, joinstyle="round", zorder=6))
            return round(half, 3)
        o = np.concatenate([body + nn * w, [base + n * broad / 2, B, base - n * broad / 2], (body - nn * w)[::-1]])
        if kind == "flow":
            self._fading(np.concatenate([body, [B]]), o, col)
        else:
            self.ax.add_patch(Polygon(o, closed=True, fc=col, ec=col, lw=.25, zorder=6, joinstyle="round"))
            if dot:
                self.disc(tuple(q[0]), .62 * size ** .5, col, "white", .35, z=6.5)
        return round(half, 3)

    def _fading(self, q, outline, col, k=8):
        """An arrow that grows out of nothing: its colour is a small picture, its outline a true line, so that it has no seam."""
        lo, hi = outline.min(0) - .3, outline.max(0) + .3
        X, Y = np.meshgrid(np.arange(lo[0], hi[0], 1 / k), np.arange(lo[1], hi[1], 1 / k))
        best, at = np.full(X.shape, 1e9), np.zeros(X.shape)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        for a, b, s0, s1 in zip(q, q[1:], s, s[1:]):
            d = b - a
            u = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-12), 0, 1)
            e = np.hypot(X - a[0] - u * d[0], Y - a[1] - u * d[1])
            m = e < best
            best[m], at[m] = e[m], (s0 + u[m] * (s1 - s0)) / s[-1]
        im = np.zeros((*X.shape, 4))
        im[..., :3] = matplotlib.colors.to_rgb(col)
        im[..., 3] = .10 + .88 * np.clip(at / .72, 0, 1) ** 1.1
        h = self.ax.imshow(im, extent=(lo[0], lo[0] + X.shape[1] / k, lo[1], lo[1] + X.shape[0] / k), origin="lower", zorder=6, aspect="auto", interpolation="bicubic")
        h.set_clip_path(Polygon(outline, closed=True, transform=self.ax.transData))

    def spin(self, name, at=.5, r=5, back=False, col=INK, size=1.0):
        """Turning arrow round the upright middle line of an object; at = how far up it (0 to 1), r = radius in mm.
        Anticlockwise seen from above; back=True: the other way."""
        box, F = (np.array(self.seen.all[self.seen.own(name)[0]][k]) for k in ("box", "frame"))
        c = F[:3, :3] @ (box[0] + (box[1] - box[0]) * (.5, .5, at)) + F[:3, 3]
        a, (a0, a1) = np.array((0, 0, 1.0)), (150, 345) if not back else (390, 195)
        u = self.v.right - a * (self.v.right @ a)
        u = u if np.linalg.norm(u) > .2 else self.v.up - a * (self.v.up @ a)
        u /= np.linalg.norm(u)
        w = np.cross(a, u)
        t = np.radians(np.linspace(a0, a1, 80))
        P = c + (u * np.cos(t)[:, None] + w * np.sin(t)[:, None]) * r
        q = np.array([self.v.proj(k) for k in P])
        front = (P - c) @ self.v.back >= -1e-6
        for i in range(75):
            self.ax.plot(q[i:i + 2, 0], q[i:i + 2, 1], color=col, lw=(.95 if front[i] else .5) * size, zorder=6, alpha=1 if front[i] else .5, solid_capstyle="round")
        d = (q[-1] - q[-8]) / np.linalg.norm(q[-1] - q[-8])
        n = np.array([-d[1], d[0]])
        b, h = q[-1], 2.1 * size
        self.ax.add_patch(Polygon([b, b - d * h + n * h * .32, b - d * h * .8, b - d * h - n * h * .32], closed=True, fc=col, ec="none", zorder=6))
        self._keep(dict(kind="turning", text=None, raw=None, start_on=None, end_on=None, about=name, way=("" if back else "anti") + "clockwise seen from above", off=0, free=None, true_mm=None),
                   np.array([along(q, f) for f in np.linspace(0, 1, 81)]), .2)

    # ---- sizes
    def dim(self, name, what, text=None, side=None, off=4.0, part=(0, 1), to=None, size=8, col=INK):
        """Size line that measures the object itself, in the scale of the copy it lies on.
        what: "height", "width", "depth"; "gap" (free room to the object `to`); or two points ((x, y, z), (x, y, z)) in its own mm.
        text: "*H* = {}" gets the measured length and unit put in (needs View(unit=...)); a number typed by hand is checked.
        side: left, right, above, below: where the line stands, `off` mm clear of the body (0: on the measured edge).
        part=(0, 1/3): only that part of the length, for "*H*/3"."""
        S, i = self.seen, max(self.seen.own(name), key=lambda k: self.seen.all[k]["seen_mm2"])
        lo, hi = np.array(S.all[i]["box"])
        k, raw = {"width": 0, "depth": 1, "height": 2}.get(what), text
        side = side or ("left" if k == 2 else "below")
        n = np.array(dict(left=(-1, 0), right=(1, 0), above=(0, 1), below=(0, -1))[side], float)
        if what == "gap":
            o = S.all[S.own(to)[0]]
            l2, h2 = np.array(o["box"])
            room = np.maximum(l2 - hi, lo - h2)
            k = int(room.argmax())
            if o["frame"] != S.all[i]["frame"] or room[k] <= 0:
                raise SystemExit(f"there is no gap between {name!r} and {to!r}, or they lie in two different copies")
            a = (np.maximum(lo, l2) + np.minimum(hi, h2)) / 2
            a[1], a[2], off = lo[1], max(lo[2], l2[2]) if k != 2 else a[2], 0
            b = a.copy()
            a[k], b[k] = (hi[k], l2[k]) if l2[k] >= hi[k] else (h2[k], lo[k])
        elif k is None:
            a, b = (np.array(q, float) for q in what)
        else:                                            # of its twelve edges and its middle lines the seen one farthest out on that side
            tries = []
            seen = S.box([i])
            if k == 0 and np.ptp((hi - lo)[:2]) < .1 and abs((seen[2] - seen[0]) / np.linalg.norm(np.array(S.all[i]["frame"])[:3, 0]) - (hi - lo)[0]) < .6:
                c, r = (lo + hi) / 2, self.v.right * (hi - lo)[0]           # round: its breadth square to the reader
                tries = [(99, c + r * (part[0] - .5), c + r * (part[1] - .5))]
            for u in [(s, t) for s in (0, .5, 1) for t in (0, .5, 1)]:
                a = lo + (hi - lo) * np.insert(np.array(u, float), k, 0)
                b = a.copy()
                a[k], b[k] = (lo[k] + (hi - lo)[k] * f for f in part)
                on = sum(S.touches([i], S.world(i, e), .6) for e in (a, b))
                tries.append((20 * on + float(S.world(i, (a + b) / 2) @ n) - .02 * a[1], a, b))
            _, a, b = max(tries, key=lambda t: t[0])
        A, B = S.world(i, a), S.world(i, b)
        true = float(np.linalg.norm(b - a)) / self.v.unit[1] if self.v.unit else None
        if text and "{}" in text:
            if true is None:
                raise SystemExit('a measured length needs the scale: View(unit=("cm", mm for one cm))')
            num = next(q for q in (float(f"{true:.{k}g}") for k in (2, 3)) if abs(q - true) < .006 * true)
            text = text.replace("{}", f"{num:g} {self.v.unit[0]}")
        d = (B - A) / np.linalg.norm(B - A)
        m = np.array([-d[1], d[0]])
        m = m if m @ n > 0 else -m
        if off:                                          # clear of the whole seen body, not only of the measured edge
            q = np.array(np.nonzero(S.pixels_of([i]))[::-1]).T / S.k - A
            on = (q @ d > 0) & (q @ d < np.linalg.norm(B - A))
            off += max(0.0, float((q[on] @ m).max())) if on.any() else 0
        a1, b1 = A + m * off, B + m * off
        for e, q in ((A, a1), (B, b1)) if off else ():
            self._line([tuple(e + m * .6), tuple(q + m * .6)], GREY, .35, watch=not text or np.linalg.norm(B - A) > self._size(text, size)[0] + 2)
        self._line([tuple(a1), tuple(b1)], col, .5)
        for q, s in ((a1, 1), (b1, -1)):
            h = min(1.5, np.linalg.norm(b1 - a1) / 3)
            self.ax.add_patch(Polygon([q, q + d * s * h + m * .36, q + d * s * h * .84, q + d * s * h - m * .36], closed=True, fc=col, ec="none", zorder=5))
            if not off:
                self._line([tuple(q - m * .75), tuple(q + m * .75)], col, .5, watch=False)
        if text:
            self._beside((a1 + b1) / 2, m, text, size, col, "size")
        self.cross.append(dict(text=f"size line {plain(text) or ''}", path=[_r(a1), _r(b1)]))
        self.sizes.append(dict(text=plain(text), raw=raw, to=to, of=self._name(name), what=what if isinstance(what, str) else "between two points", part=list(part), points=[_r(a), _r(b)],
                               start_mm=_r(A), end_mm=_r(B), drawn=None if true is None else round(true, 3), unit=self.v.unit[0] if self.v.unit else None))

    def scalebar(self, at, length, text):
        """Bar of a true length (in the unit of the view) at page point at."""
        w = length * self.v.unit[1]
        self._line([at, (at[0] + w, at[1])], INK, 1.8)
        self.text((at[0] + w / 2, at[1] + 1.7), text, 8, ha="center", va="bottom", src="size")
        self.sizes.append(dict(text=text, raw=text, to=None, of=None, what="scale bar", drawn=length, unit=self.v.unit[0]))

    def axes(self, at, r=8, names=("*x*", "*y*", "*z*")):
        """The three directions of the scene at page point at."""
        o = np.array(self.v.proj(0, 0, 0))
        for e, s in zip(np.eye(3), names):
            d = np.array(self.v.proj(e * r)) - o
            if np.linalg.norm(d) > .15 * r:
                e = np.array(at) + d
                self._draw(self._bow(np.array(at, float), e), "link", .8, INK)
                u = d / np.linalg.norm(d)
                self.text(tuple(e + u * 2.4), s, 8, ha="center", src="axes")
        self.marks.append(dict(kind="axes", on=None, at=_r(at)))

    # ---- words
    @staticmethod
    def runs(s):
        """*x* italic, **x** bold, ^{x} raised, _{x} lowered."""
        out = []
        for m in re.finditer(r"\*\*([^*]+)\*\*|\*([^*]+)\*|\^\{([^}]*)\}|_\{([^}]*)\}|([^*^_]+)", s):
            bo, i, up, lo, t = m.groups()
            out.append((bo, "b", 0, 1) if bo else (i, "i", 0, 1) if i else (up, "n", SUP, SMALL) if up else (lo, "n", SUB, SMALL) if lo else (t, "n", 0, 1))
        return out

    def _size(self, s, size, bold=False):
        """Width and height of words in mm; their rows of (text, font, x, y) are kept in self._rows."""
        self._rows, W = [], 0.0
        for row in s.split("\n"):
            rs, w = [], 0.0
            for t, st, dy, k in self.runs(row):
                fp = FontProperties(family=FONTS, style="italic" if st == "i" else "normal", weight="bold" if bold or st == "b" else "normal", size=size * k)
                rs.append((t, fp, w, dy * size * PT))
                w += (TextPath((0, 0), t + "|", prop=fp).get_extents().x1 - TextPath((0, 0), "|", prop=fp).get_extents().x1) * PT    # trailing blanks counted
            self._rows.append((rs, w))
            W = max(W, w)
        return W, (0.716 + 1.24 * (len(self._rows) - 1)) * size * PT

    def text(self, at, s, size=8, col=INK, ha="left", va="center", bold=False, on=None, plate=None, z=8, *, near=False, role="words", src=None):
        """Words; a new line with \\n.  on = name of the object the words are meant to lie on (else they must lie on nothing).
        plate = colour of a small background when they must lie on a grained or busy place."""
        x, y = self.p(at)
        h, lh, cap = self._size(s, size, bold)[1], 1.24 * size * PT, 0.716 * size * PT
        y0 = y - {"center": h / 2, "bottom": 0, "top": h}[va] + h - cap
        bx = [1e9, 1e9, -1e9, -1e9]
        for j, (rs, w) in enumerate(self._rows):
            x0, yb = x - {"left": 0, "center": w / 2, "right": w}[ha], y0 - j * lh
            for t, fp, dx, dy in rs:
                o = self.ax.text(x0 + dx, yb + dy, t, fontproperties=fp, color=col, ha="left", va="baseline", zorder=z)
                if plate:
                    o.set_path_effects([pe.withStroke(linewidth=2.2, foreground=plate)])
            bx = [min(bx[0], x0), min(bx[1], yb - .2 * size * PT), max(bx[2], x0 + w), max(bx[3], yb + cap)]
        self.words.append(dict(text=plain(s), raw=s, size=size, box=_r(bx), on=on, near=near, role=role, src=src))
        return bx

    def unknown(self, name, at, height=9, col=INK, a=.55):
        """A large question mark on an object whose state the study does not know yet (draw it in P.material(..., fade=.6)).
        at = its middle: a page point or a point of the scene; height in mm."""
        t = TextPath((0, 0), "?", size=height / .716, prop=FontProperties(family=FONTS, weight="bold"))
        e = t.get_extents()
        x, y = self.p(at)
        self.ax.add_patch(PathPatch(Affine2D().translate(x - (e.x0 + e.x1) / 2, y - (e.y0 + e.y1) / 2).transform_path(t), fc=col, ec="none", alpha=a, zorder=7))
        self.words.append(dict(text="?", raw="?", src="unknown", size=height / PT, box=_r([x - e.width / 2, y - e.height / 2, x + e.width / 2, y + e.height / 2]), on=name, near=False, role="mark"))

    def panel(self, letter, title, at):
        """Panel letter and title, 9 pt, at = its left end.  The panel reaches from there down and to the right."""
        self.text(at, f"**{letter}**  {title}", 9, role="title", src="title")
        self.panels.append(dict(letter=letter, title=plain(title), at=_r(at)))

    def fraction(self, at, top, bottom, size=8, col=INK):
        """Fraction, its line starting at `at`; returns the x of its right end."""
        x, y = at
        w = max(self._size(t, size)[0] for t in (top, bottom))
        self.text((x + w / 2 + .6, y + .9), top, size, col, "center", "bottom", near=True)
        self.text((x + w / 2 + .6, y - .9), bottom, size, col, "center", "top", near=True, role="lower half")
        self._line([(x, y), (x + w + 1.2, y)], col, .5)
        return x + w + 1.2

    def label(self, at, to, s, size=8, col=INK, line=None, ha=None, va=None, dot=True, on=None):
        """Word at `at`, thin leader to the object `to`: "name", ("name", 3) or ("name", (x, y, z)) in its own mm.  It ends in a dot."""
        a, want, S = np.array(self.p(at), float), self._name(to), self.seen
        if want is None:
            raise SystemExit(f"label {plain(s)!r}: say by name which object it means")
        b = np.array(self.p(to, near=a), float)
        for i in (0, 1):                                 # nearly level or upright: make it exactly so when it still ends on the object
            c = np.where(np.arange(2) == i, a, b)
            if abs(a[i] - b[i]) < 1.8 and S.at(c) == S.at(b):
                b = c
        ids = S.own(want)
        small = [e for i in ids for e in [S.all[i]["page_mm"]] if e and e[0] <= b[0] <= e[2] and e[1] <= b[1] <= e[3]]
        if small and min(min(e[2] - e[0], e[3] - e[1]) for e in small) < 2.3:      # on a small thing the line ends at its edge: a dot would cover it
            hit = [t for t in np.linspace(0, 1, 400) if S.all[ids[0]]["name"] in S.at(a + (b - a) * t)]
            b, dot = a + (b - a) * hit[min(3, len(hit) - 1)] if hit else b, False
        d = b - a
        flat = abs(d[0]) > abs(d[1])
        ha = ha or (("right" if d[0] > 0 else "left") if flat else "center")
        va = va or ("center" if flat else ("top" if d[1] > 0 else "bottom"))
        x0, y0, x1, y1 = self.text(tuple(a), s, size, col=col, ha=ha, va=va, on=on, near=True, src=["label", want])
        st = a.copy()                                    # the line starts where it leaves the word's box
        while x0 - .9 < st[0] < x1 + .9 and y0 - .45 < st[1] < y1 + .9:
            st = st + d / np.linalg.norm(d) * .05
        self.leaders.append(dict(text=plain(s), to=want, path=[st, b], look=(line or INK, dot)))

    def _draw_leaders(self):
        """Drawn last: a leader to a ring stops at its rim."""
        for l in self.leaders:
            (a, b), (col, dot) = l["path"], l.pop("look")
            for c, r in self.rings:
                t = np.linspace(0, 1, 500)[:, None]
                hit = np.hypot(*(a + (b - a) * t - c).T) < r + .1
                if hit[-1]:
                    b, dot = a + (b - a) * t[hit.argmax()], False
            col = LEAD if col == INK else col
            self._line([tuple(a), tuple(b)], col, .5, z=7)
            if dot:
                self.disc(tuple(b), .36, col, "white", .35, z=7.2)
            l["path"] = [_r(a), _r(b)]

    def labels(self, rows, x, side="left", y=None, gap=1.6, size=8):
        """A tidy column of labels: rows = [(text, target) or (text, target, colour)...].  x = where the words end (side "left" of the
        object) or start ("right").  They are put in the order of their targets, so that leaders do not cross, and moved apart.
        y = (lowest, highest) for the column."""
        lo, hi = y or (4, self.v.h - 4)
        it = []
        for r in rows:
            q = self.p(r[1], near=(x, (lo + hi) / 2) if len(rows) > 1 else None)
            it.append([q[1], (1 + r[0].count("\n")) * 1.24 * size * PT, r, q])
        it.sort(key=lambda k: -k[0])
        ys = [min(max(k[0], lo), hi) for k in it]
        for _ in range(200):
            for i in range(len(it) - 1):
                need = (it[i][1] + it[i + 1][1]) / 2 + gap - (ys[i] - ys[i + 1])
                if need > 0:
                    ys[i], ys[i + 1] = min(ys[i] + need / 2, hi), max(ys[i + 1] - need / 2, lo)
        S, t = self.seen, 1 if side == "left" else -1
        for i, (_, h, r, _) in enumerate(it):            # each a little up or down when its leader is then free of other things
            top = ys[i - 1] - (it[i - 1][1] + h) / 2 - gap if i else hi
            low = ys[i + 1] + (it[i + 1][1] + h) / 2 + gap if i < len(it) - 1 else lo

            def over(v):
                q = S.best(r[1], (x + t, v))
                return sum(S.crossed([(x + t, v), q], S.layers(q, .3)).values()) + .1 * abs(v - ys[i])
            ys[i] = min([ys[i]] + [v for v in np.arange(low, top, .8)], key=over)
            self.label((x, ys[i]), r[1], r[0], size, col=r[2] if len(r) > 2 else INK, ha="right" if side == "left" else "left", va="center")

    def key(self, at, rows, size=8, gap=4.2):
        """Small key: rows = [(colour, text)...], round marks, from `at` down."""
        for i, (c, s) in enumerate(rows):
            y = at[1] - i * gap
            self.disc((at[0], y), 1.1, c, "none", 0)
            self.text((at[0] + 2.4, y), s, size, src="key")

    def lens(self, at, r, to, small=1.8, col="#6E7378"):
        """Rim of a zoom circle at page point at (its background: P.zoom) with two lines to the small circle, radius `small`, round `to`."""
        c, q = np.array(at, float), np.array(self.p(to, near=at), float)
        self.disc(tuple(c), r, "none", col, .6, z=7)
        self.disc(tuple(q), small, "none", "#FFFFFFB0", 1.3, z=6.9)
        self.disc(tuple(q), small, "none", LEAD, .7, z=7)
        self.rings.append((q, small))
        rim = [_r(c + r * np.array([math.cos(t), math.sin(t)])) for t in np.linspace(0, 2 * math.pi, 73)]
        self.lines.append(dict(path=rim, half=.13, dashed=False, name=None, own=False))
        self.marks.append(dict(kind="lens", on=self._name(to), at=_r(c)))
        d = np.linalg.norm(c - q)
        base = math.atan2(*(c - q)[::-1])
        for s in (1, -1):
            t = base + s * math.acos((small - r) / d)
            m = np.array([math.cos(t), math.sin(t)])
            self._line([tuple(q + m * small), tuple(c + m * r)], LEAD, .45)
            self.cross.append(dict(text="zoom line", path=[_r(q + m * small), _r(c + m * r)]))
        arc = lambda m, r, a, b, to: [m + r * np.array([math.cos(t), math.sin(t)]) for t in min((np.linspace(a, a + (b - a + math.pi) % (2 * math.pi) - math.pi + w, 40) for w in (0, 2 * math.pi, -2 * math.pi)), key=lambda T: abs(math.remainder((T[0] + T[-1]) / 2 - to, 2 * math.pi)) + .01 * abs(T[-1] - T[0]))]
        ang = math.acos((small - r) / d)
        self.ax.add_patch(Polygon(arc(q, small, base - ang, base + ang, base) + arc(c, r, base + ang, base - ang, base + math.pi), closed=True, fc="#8A95A0", ec="none", alpha=.10, zorder=1))          # a pale beam behind everything

    def chart(self, box, x, y, xlabel="", ylabel="", xticks=(), yticks=(), size=8):
        """Small chart in box = (x0, y0, width, height) in mm; x, y = (from, to) of its axes.  Returns it for lines and words."""
        return Chart(self, box, x, y, xlabel, ylabel, xticks, yticks, size)

    # ---- saving
    def save(self, stem, caption="", dpi=300, pdf=True):
        self._draw_leaders()
        from record import scale_line                    # FI's own line about the scale, measured from the record; the writer never writes it
        line = scale_line(dict(self.seen.rec, words=self.words, arrows=self.arrows, sizes=self.sizes, lines=self.lines))
        w, h, s = self.v.w, self.v.h, 5.0
        self.fig.set_size_inches((round(w / 25.4 * 300) + 1e-4) / 300, (round((h + s) / 25.4 * 300) + 1e-4) / 300)
        self.ax.set_position([0, s / (h + s), 1, h / (h + s)])
        self.fig.text(2 / w, 2.2 / (h + s), line, fontsize=7, color="#7B838B", ha="left", va="center", family=FONTS)
        if pdf:
            self.fig.savefig(stem + ".pdf", dpi=600)
        self.fig.savefig(stem + ".png", dpi=dpi)
        plt.close(self.fig)
        rec = dict(self.seen.rec, caption=caption, index=self.stem, words=self.words, leaders=self.leaders, arrows=self.arrows, sizes=self.sizes, lines=self.lines,
                   scale_line=line, crossing=self.cross, panels=self.panels, drawn=self.drawn, marks=self.marks)
        json.dump(rec, open(stem + "_scene.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)


class Chart:
    def __init__(self, page, box, x, y, xlabel, ylabel, xticks, yticks, size):
        self.pg, self.b, self.x, self.y, self.s = page, box, x, y, size
        X, Y, W, H = box
        page.line([(X, Y + H), (X, Y), (X + W, Y)], INK, .6)
        page.drawn.append(_r((X, Y, X + W, Y + H)))
        tw = 0
        for t in xticks:
            q = self.at(t, y[0])
            page.line([q, (q[0], Y - 1)], INK, .5, watch=False)
            page.text((q[0], Y - 1.7), f"{t:g}", size, ha="center", va="top", role="tick")
        for t in yticks:
            q = self.at(x[0], t)
            page.line([q, (X - 1, q[1])], INK, .5, watch=False)
            b = page.text((X - 1.7, q[1]), f"{t:g}", size, ha="right", role="tick")
            tw = max(tw, b[2] - b[0])
        if xlabel:
            page.text((X + W / 2, Y - (5.6 if xticks else 1.8)), xlabel, size, ha="center", va="top", role="tick")
        if ylabel:
            page.text((X - 2.6 - tw, Y + H + 2.6), ylabel, size, ha="left", va="bottom", role="tick")

    def at(self, x, y):
        X, Y, W, H = self.b
        return (X + W * (x - self.x[0]) / (self.x[1] - self.x[0]), Y + H * (y - self.y[0]) / (self.y[1] - self.y[0]))

    def line(self, xs, ys, col=INK, lw=1.3, dash=None):
        self.pg.line([self.at(a, b) for a, b in zip(xs, ys)], col, lw, z=6, dash=dash)

    def dots(self, xs, ys, col=INK, r=.7):
        for a, b in zip(xs, ys):
            self.pg.disc(self.at(a, b), r, col, "none", 0)

    def area(self, x0, x1, y0, y1, col, z=2.5):
        self.pg.poly([self.at(x0, y0), self.at(x1, y0), self.at(x1, y1), self.at(x0, y1)], col, z=z)

    def bars(self, xs, ys, width, col):
        for a, b in zip(xs, ys):
            self.area(a - width / 2, a + width / 2, self.y[0], b, col if isinstance(col, str) else col[list(xs).index(a)], z=3)

    def text(self, x, y, s, **k):
        self.pg.text(self.at(x, y), s, k.pop("size", self.s), **k)


def along(line, f):
    """Point at the part f (0 to 1) of a line's length."""
    q = np.array(line, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.array([np.interp(f * s[-1], s, k) for k in q.T])


def _r(q):
    return [round(float(k), 2) for k in q]
