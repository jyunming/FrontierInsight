"""What is really seen where: reads the record of a scene (stem.json) and its index picture (stem.npz).
Used to find places on the page (page.py) and, on its own again, to test the finished figure (check.py)."""
import json
import numpy as np

WAYS = dict(right=(1, 0, 0), left=(-1, 0, 0), up=(0, 0, 1), down=(0, 0, -1), back=(0, 1, 0), front=(0, -1, 0))


def runs_through(line, bx, gap):
    """Does a line of the record run through a box, or nearer to it than gap?"""
    k, t = gap + line["half"], np.linspace(0, 1, 60)[:, None]
    for a, b in zip(line["path"], line["path"][1:]):
        q = np.array(a) + (np.array(b) - a) * t
        if ((q > (bx[0] - k, bx[1] - k)) & (q < (bx[2] + k, bx[3] + k))).all(1).any():
            return True
    return False


class Seen:
    def __init__(self, stem, rec=None):
        self.rec = rec or json.load(open(stem + ".json", encoding="utf8"))
        z = np.load(stem + ".npz")
        s = np.argsort(z["pix"], kind="stable")
        self.top, self.obj, self.pix, self.share, self.open = z["top"], z["obj"][s], z["pix"][s], z["share"][s], z["clear"][s]
        self.k = self.rec["pixels_per_mm"]
        self.all = {e["id"]: {**e, "name": g["name"], "kind": g["kind"]} for g in self.rec["objects"] for e in g["each"]}
        self.ids = {g["name"]: [e["id"] for e in g["each"]] for g in self.rec["objects"]}
        self._m, self.hidden = {}, set()

    # ---- names
    def chain(self, i):
        """Number of an object and of all it is a part of."""
        out = []
        while i in self.all:
            out.append(i)
            i = self.all[i]["part_of"]
        return out

    def names(self, i):
        return [self.all[k]["name"] for k in self.chain(i)]

    def own(self, q):
        """Numbers of the objects meant by "name" or ("name", 3)."""
        name, n = (q, None) if isinstance(q, str) else (q[0], q[1] if isinstance(q[1], int) else None)
        if name not in self.ids:
            raise SystemExit(f"no object is named {name!r}; there are: {', '.join(self.ids)}")
        if n and n > len(self.ids[name]):
            raise SystemExit(f"there are only {len(self.ids[name])} of {name!r}")
        return self.ids[name] if n is None else [self.ids[name][n - 1]]

    def family(self, ids):
        out = set(ids)
        for i in sorted(self.all):
            if self.all[i]["part_of"] in out:
                out.add(i)
        return out

    # ---- pixels
    def at(self, q):
        """Names seen at page point q, the object itself first, then what it is a part of."""
        x, y = int(q[0] * self.k), int(q[1] * self.k)
        h, w = self.top.shape
        return self.names(int(self.top[y, x])) if 0 <= x < w and 0 <= y < h else []

    def layers(self, q, r=.0):
        """Numbers of everything at page point q (within r mm), also what is seen through or lies behind."""
        out, w, n = set(), self.top.shape[1], int(r * self.k)
        x, y = int(q[0] * self.k), int(q[1] * self.k)
        for j in range(y - n, y + n + 1):
            a, b = np.searchsorted(self.pix, (j * w + x - n, j * w + x + n + 1))
            out |= set(self.obj[a:b].tolist())
        return {k for i in out for k in self.chain(i)}

    def pixels_of(self, ids):
        """Where these objects are seen, also through glass or liquid; not where they are hidden."""
        key = tuple(ids)
        if key not in self._m:
            m = np.zeros(self.top.size, bool)
            k = np.isin(self.obj, list(self.family(ids)))
            m[self.pix[k & (self.open >= 100)]] = True
            if not m.any():                              # nothing of it is seen: where it lies behind other things
                m[self.pix[k]] = True
                self.hidden.add(key)
            if not m.any():
                raise SystemExit(f"{self.all[ids[0]]['name']!r} is not on the page")
            self._m[key] = m.reshape(self.top.shape)
        return self._m[key]

    def touches(self, ids, q, r=1.2):
        """Is one of these objects seen within r mm of page point q?"""
        m, k = self.pixels_of(ids), self.k
        n = int(np.ceil(r * k))
        x, y = int(q[0] * k), int(q[1] * k)
        a, b = max(0, y - n), max(0, x - n)
        j, i = np.nonzero(m[a:max(0, y + n + 1), b:max(0, x + n + 1)])
        return bool(len(j) and (np.hypot(j + a - y, i + b - x) <= n).any())

    def box(self, ids):
        """Page box of what is seen of it (x0, y0, x1, y1) in mm."""
        y, x = np.nonzero(self.pixels_of(ids))
        return x.min() / self.k, y.min() / self.k, (x.max() + 1) / self.k, (y.max() + 1) / self.k

    def crossed(self, path, allowed):
        """{name: mm} of the things that a line runs over, without the numbers in `allowed`, their parts and a zoom background."""
        out, h, w = {}, *self.top.shape
        for a, b in zip(path, path[1:]):
            a, b = np.array(a, float), np.array(b, float)
            L = float(np.linalg.norm(b - a))
            n = max(1, int(L / .2))
            for t in (np.arange(n) + .5) / n:
                x, y = ((a + (b - a) * t) * self.k).astype(int)
                c = self.chain(int(self.top[y, x])) if 0 <= x < w and 0 <= y < h else []
                if c and not allowed & set(c) and self.all[c[0]]["kind"] != "background":
                    out[self.all[c[0]]["name"]] = out.get(self.all[c[0]]["name"], 0) + L / n
        return out

    def best(self, q, near=None):
        """Page point where the object is seen best: well inside it, near the word, with a free way there."""
        ids = self.own(q)
        m = np.isin(self.top, ids)
        m = m if m.sum() > 6 else np.isin(self.top, list(self.family(ids)))
        m = m if m.sum() > 3 else self.pixels_of(ids)
        depth, a = m.astype(int), m
        for _ in range(9):                               # how far inside, up to 1.8 mm
            a = np.pad(a, 1)[1:-1, 1:-1] & np.pad(a, 1)[:-2, 1:-1] & np.pad(a, 1)[2:, 1:-1] & np.pad(a, 1)[1:-1, :-2] & np.pad(a, 1)[1:-1, 2:]
            if not a.any():
                break
            depth = depth + a
        y, x = np.nonzero(m)
        X, Y, s = (x + .5) / self.k, (y + .5) / self.k, np.minimum(depth[y, x], 9) / self.k * 5.0
        if near is None:
            i = s.argmax()
            return X[i], Y[i]
        s = s - .22 * np.hypot(X - near[0], Y - near[1])
        top = None
        for _ in range(14):                              # the best few places, far apart; the one with the freest way wins
            i = s.argmax()
            if not np.isfinite(s[i]) or top and s[i] < top[0]:
                break
            v = s[i] - 1.5 * sum(self.crossed([near, (X[i], Y[i])], self.layers((X[i], Y[i]))).values())
            if top is None or v > top[0]:
                top = v, X[i], Y[i]
            s[np.hypot(X - X[i], Y - Y[i]) < 1.5] = -np.inf
        return top[1:]

    def under(self, bx):
        """{name: part of a page box} of what is seen there."""
        k, part = self.k, {}
        a = self.top[max(0, int(bx[1] * k)):int(bx[3] * k) + 1, max(0, int(bx[0] * k)):int(bx[2] * k) + 1]
        for j in np.unique(a):
            for n in self.names(int(j)):
                part[n] = part.get(n, 0) + float((a == j).mean())
        return part

    # ---- the body in space
    def world(self, i, q):
        """Page point of a point given in the own mm of object i (of the copy it lies on)."""
        F = np.array(self.all[i]["frame"])
        return self.page(F[:3, :3] @ np.array(q, float) + F[:3, 3])

    def page(self, p):
        v = self.rec["view"]
        return np.array(self.rec["page_mm"]) / 2 + self.flow(np.array(p, float)) - self.flow(np.array(v["mid"]), False)

    def flow(self, d, slant=True):
        """Direction (or shift) on the page of a direction in the scene; its length shows how foreshortened it is."""
        v = self.rec["view"]
        d = np.array(d, float)
        if slant and v["oblique"]:
            d = d + d[1] * np.array([v["oblique"][0], 0, v["oblique"][1]])
        return np.array([d @ np.array(v["right"]), d @ np.array(v["up"])])

    def meets(self, i, way, at=None, leave=False):
        """Page point where a line along `way` meets the seen body i on the side it comes from (leave: goes out of it).
        at = how far up (or, for an upright way, from the left) it does, 0 to 1; or a point in the body's own mm."""
        w = np.array(way, float) * (1 if leave else -1)
        lo, hi = (np.array(q) for q in self.all[i]["box"])
        if isinstance(at, (tuple, list)):
            tries = [np.array(at, float)]
        else:
            c = (lo + hi) / 2
            up = 0 if abs(w[2]) > .7 else 2
            c[up] = lo[up] + (hi[up] - lo[up]) * (.5 if at is None else at)
            half = np.where(w > 0, hi - c, c - lo)
            t = min(h / abs(k) for h, k in zip(half, w) if abs(k) > 1e-6)
            f = c + w * t
            tries = [f, np.array([f[0], lo[1], f[2]])] if abs(w[1]) < .7 else [f]
        for f in tries:
            q = self.world(i, f)
            if self.touches([i], q, .4):
                return q
        g = self.flow(w)
        g = g / max(np.linalg.norm(g), 1e-6)
        m, k = self.pixels_of([i]), self.k                    # the box is wider than the body: the outline on that line
        out = None
        for s in np.arange(-150, 150, .2):
            x, y = ((q + g * s) * k).astype(int)
            if 0 <= x < m.shape[1] and 0 <= y < m.shape[0] and m[y, x]:
                out = q + g * s
        if out is None:
            raise SystemExit(f"an arrow along {way} never meets {self.all[i]['name']!r}: give another at=")
        return out
