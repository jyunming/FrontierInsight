"""Facts that FI has from its own scene record: colours, faces, what stands where, how large an angle is drawn, what a written range stands on.  No model, no Blender."""
import math
import re
import sys
import os
import numpy as np
from PIL import Image, ImageDraw
try:                                    # inside FI
    from .check import said, typed
    from .seen import WAYS, Seen
    from .words import COUNT_WORDS, copies, drawn_only, flat, of, same
except ImportError:                     # run flat, from this folder
    from check import said, typed
    from seen import WAYS, Seen
    from words import COUNT_WORDS, copies, drawn_only, flat, of, same

NAMED = {"white": "#FFFFFF", "pale grey": "#DDE0E3", "light grey": "#BFC4C9", "grey": "#8F959B", "dark grey": "#55595E", "black": "#1E2022", "red": "#C8402F", "dark red": "#7E2A22", "pink": "#E9A9A0", "pale red": "#CF8478",
         "orange": "#EE8A30", "pale orange": "#F5BE90", "brown": "#8A5A3C", "dark brown": "#553A2C", "reddish brown": "#B0664A", "tan": "#CFAE80", "sand yellow": "#EBD3A0", "cream": "#F7EBD0", "yellow": "#F2C73C", "olive": "#77762F",
         "green": "#5E9E50", "dark green": "#3B5F33", "pale green": "#B4D2A8", "teal": "#4E8F8A", "blue": "#3F7FB5", "dark blue": "#1F4A74", "light blue": "#8CBFE0", "pale blue": "#D0E4F0", "grey blue": "#9DB0BF", "purple": "#7B4A78"}


def lab(rgb):
    c = np.asarray(rgb, float) / 255
    c = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92)
    x = c @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / (.9505, 1, 1.089)
    f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


_K = list(NAMED)
_L = lab([[int(NAMED[k][i:i + 2], 16) for i in (1, 3, 5)] for k in _K])


def colours(S, img, ids):
    """"dark grey above, grey below": the colours of what is seen of these objects, in the render without words; "" when nothing of it is on top."""
    m = np.isin(S.top, ids)
    if m.sum() < 12:
        m = S.pixels_of(ids)
    y, x = np.nonzero(m)
    n = np.linalg.norm(lab(img[y, x])[:, None] - _L[None], axis=2).argmin(1)
    out, lo, hi, l2, h2 = [], y.min(), max(y.max(), y.min() + 1), x.min(), max(x.max(), x.min() + 1)
    share = np.bincount(n, minlength=len(_K)) / len(n)
    for k in np.argsort(-share):
        if share[k] < (.14 if not out or share[out[0][0]] < .6 else .07):
            break
        out.append((k, float((y[n == k].mean() - lo) / (hi - lo)), float((x[n == k].mean() - l2) / (h2 - l2))))
    if len(out) < 2:
        return _K[out[0][0]] if out else ""
    up = sorted(out[:4], key=lambda q: -q[1])
    if up[0][1] - up[-1][1] > .25:
        return ", ".join(_K[q[0]] + (" above" if i == 0 else " below" if i == len(up) - 1 else " between") for i, q in enumerate(up))
    return " and ".join(_K[q[0]] for q in out[:3])


def picture(rec, png):
    W, H = rec["page_mm"]
    k = rec["pixels_per_mm"]
    return np.asarray(Image.open(png).convert("RGB").resize((int(W * k), int(H * k)), Image.BOX))[::-1]


def shown_names(rec, layers=()):
    """{object: its name in the picture}: a label whose leader ends on it; its own name written on it."""
    out = {}
    for l in rec["leaders"]:
        if l["text"] not in layers:
            out.setdefault(of(l["to"]), l["text"])
    names, c = {same(g["name"]): g["name"] for g in rec["objects"]}, copies(rec)
    for w in rec["words"]:
        on = w["on"]
        if on and w["src"] is None and w["role"] not in ("title", "mark") and (same(w["text"]) in (same(on), same(c.get(on, on))) or same(on).endswith(" " + same(w["text"]))):
            out.setdefault(on, w["text"])            # the name of the original, written on its copy
            continue
        k = names.get(same(w["text"]))
        if k and w["role"] not in ("title", "mark"):
            out.setdefault(k, w["text"])
        elif w["on"] and w["src"] is None and w["on"] not in out and same(w["text"]).startswith(same(w["on"]).split(" surface")[0]):
            out[w["on"]] = w["text"]
    return out


def names_a_layer(rec, S, img):
    """{words: (object, colour there)}: names whose line ends on one layer of a body that is made of several, and that do not use the body's own name.  They name that layer, not the body."""
    out = {}
    for l in rec["leaders"]:
        n, (x, y) = of(l["to"]), l["path"][-1]
        word = lambda t: {re.sub(r"(es|s)$", "", w) for w in re.findall(r"[^\W\d_]{3,}", same(t))}
        if word(n) & word(l["text"]):
            continue
        m = np.isin(S.top, [e["id"] for g in rec["objects"] if g["name"] == n for e in g["each"]])
        i, j, r = int(y * S.k), int(x * S.k), max(1, int(.6 * S.k))
        spot = np.zeros_like(m)
        spot[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1] = True
        if (m & spot).sum() < 4:
            continue
        here = np.median(lab(img[m & spot]), 0)
        d = np.linalg.norm(lab(img[m]) - here, axis=1)
        if (d < 20).mean() < .6 and np.median(d[d >= 20]) > 28:
            out[l["text"]] = n, _K[np.linalg.norm(_L - here, axis=1).argmin()]
    return out


def dist(bx, path):
    """Least distance of a box and a line of page points."""
    t = np.linspace(0, 1, 30)[:, None]
    q = np.vstack([np.array(a) + (np.array(b) - a) * t for a, b in zip(path, path[1:])]) if len(path) > 1 else np.array(path, float)
    d = np.maximum(0, np.maximum(np.array(bx[:2]) - q, q - np.array(bx[2:])))
    return float(np.hypot(*d.T).min())


def marks_of(rec):
    """Lines that mark something: the lines of the page half, and thin bodies (rods) that are drawn as a line."""
    out = [dict(name=f"the line '{l['name']}'", path=l["path"], id=None) for l in rec["lines"] if l.get("own")]
    for g in rec["objects"]:
        for e in g["each"]:
            p = e["axis_mm"]
            if p and len(p) > 1 and e["seen_mm2"] > 0:
                L = sum(math.dist(a, b) for a, b in zip(p, p[1:]))
                if L > 4 and e["seen_mm2"] / L < 2.2:
                    out.append(dict(name=g["name"], path=p, id=e["id"]))
    return out


def circle_of(path):
    """(drawn angle in degrees, radius) of a line that is a part of a circle, else None."""
    p = np.array(path, float)
    if len(p) < 5:
        return None
    A = np.c_[2 * p, np.ones(len(p))]
    s, *_ = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)
    c, r = s[:2], math.sqrt(max(s[2] + s[:2] @ s[:2], 0))
    if r < .5 or np.abs(np.hypot(*(p - c).T) - r).max() > .04 * r:
        return None
    a = np.unwrap(np.arctan2(*(p - c).T[::-1]))
    g = abs(math.degrees(a[-1] - a[0]))
    return (g, r) if 1 < g < 200 else None


DEG = re.compile(r"(-?\d[\d.,]*)\s*(?:(?:°|deg(?:rees?)?)\s*)?(?:(?:to|-|…|\.\.\.)\s*(-?\d[\d.,]*)\s*)?(?:°|deg(?:rees?)?\b)(?!\s*[CFK]\b)")


def angles(rec):
    """[(words, written low, written high, drawn or None)]: every angle that is written, and how large the arc beside it is drawn, whatever its radius."""
    out = []
    arcs = [(l, c) for l in marks_of(rec) if (c := circle_of(l["path"]))]
    for w in rec["words"]:
        m = DEG.search(flat(w["text"]))
        if not m:
            continue
        a = float(m[1].replace(",", ""))
        b = float(m[2].replace(",", "")) if m[2] else a
        near = sorted(((dist(w["box"], l["path"]), c[0]) for l, c in arcs), key=lambda q: q[0])
        out.append((w["text"], min(a, b), max(a, b), near[0][1] if near and near[0][0] < 12 else None))
    return out


def scale_line(rec):
    """FI's own line about the scale, from the record alone."""
    good, bad, scales = 0, [], set()
    num = lambda t: re.fullmatch(r"(?:\S+\s*=\s*)?(\d+(?:\.\d+)?)", (t or "").strip())
    first = {g["name"]: g["each"] for g in rec["objects"]}
    for s in rec["sizes"]:
        if s["text"] and s.get("drawn") is not None and re.search(r"\d", s["text"]):
            v = typed(s["text"], s["unit"]) or ((float(num(s["text"])[1]),) * 2 if num(s["text"]) else None)       # in the unit of the drawing
            right = "{}" in (s.get("raw") or "") or s["what"] == "scale bar" or v and .97 * v[0] <= s["drawn"] <= 1.03 * v[1]
            if v and not right:
                bad.append(f"'{s['text']}'")
            if right:
                good += 1
                if s["of"]:
                    F = np.array(first[of(s["of"])][0]["frame"])[:3, :3]
                    scales.add(round(float(np.linalg.norm(F[:, 0])), 2))
    A = [q for q in angles(rec) if q[3] is not None and not q[1] * .9 - 1 <= q[3] <= q[2] * 1.1 + 1]          # no arc, no word about the angle
    big = A and all(q[3] > q[2] for q in A)
    size = "Only the sizes marked with a line are to scale" + (", each in its own picture" if len(scales) > 1 else "") + (f", but not {' and '.join(dict.fromkeys(bad))}" if bad else "") if good else "Not to scale"
    return size + ("; angles are drawn much larger than they are." if big else "; angles are not drawn to scale." if A else ".")


RANGE = re.compile(r"(?<![\w.^{-])(-?\d+(?:[.,]\d+)?)\s*(?:[^\W\d_]{1,8}|°C?|%)?\s*(?:\bto\b|…|\.\.\.|(?<=[\d\s])-(?=[\s\d]))\s*(-?\d+(?:[.,]\d+)?)")


def ranges(rec):
    """[(words, low, high, where they stand)]: every written range and the thing it stands on, from the record."""
    S, out = Seen(rec["index"].replace("\\", "/"), rec), []
    own = marks_of(rec)
    area = {g["name"]: sum(q["seen_mm2"] for q in g["each"]) for g in rec["objects"]}

    def along(l):
        """What a marking line joins and runs over."""
        ends, me = [], S.all[l["id"]]["name"] if l["id"] else None
        for e in (l["path"][0], l["path"][-1]):
            o = next((k["name"] for k in own if k["id"] is None and k is not l and dist([e[0] - .8, e[1] - .8, e[0] + .8, e[1] + .8], k["path"]) < .1), None)
            L = sorted({S.all[i]["name"] for i in S.layers(e, 1.2)} - {"zoom background", me}, key=lambda n: area[n])
            ends.append(o or (L[0] if L else "free room"))
        near = {S.all[i]["name"] for q in l["path"] for i in S.layers(q, .2)} - {me, "zoom background"}
        mid = sorted(n for n in near if n not in ends and area[n] < 400)
        c, out = circle_of(l["path"]), []
        if c:                                            # other lines that start where the arc has its middle and that it does not reach
            A = np.c_[2 * np.array(l["path"]), np.ones(len(l["path"]))]
            v = np.linalg.lstsq(A, (np.array(l["path"]) ** 2).sum(1), rcond=None)[0][:2]
            for k in own:
                if k is not l and k["name"] not in ends + mid and min(math.dist(v, k["path"][0]), math.dist(v, k["path"][-1])) < .25 * c[1]:
                    out.append(k["name"])
        return f"{l['name']}, which goes from {ends[0]} to {ends[1]}" + (f" and crosses {', '.join(mid)}" if mid else "") + (f"; {', '.join(out)} starts at the same point and lies outside it" if out else "")
    for w in rec["words"]:
        m = RANGE.search(flat(w["text"]))
        if not m or w["role"] in ("title", "mark", "tick"):
            continue
        lo, hi = (float(q.replace(",", ".")) for q in m.groups())
        if not lo < hi:
            continue
        src = w["src"][0] if isinstance(w["src"], list) else w["src"]
        a = next((a for a in rec["arrows"] if a["text"] == w["text"]), None)
        s = next((s for s in rec["sizes"] if s["text"] == w["text"]), None)
        if src == "label":
            at = f"{of(w['src'][1])} (a line leads from the words to it)"
        elif a:
            at = "an arrow " + (f"from {of(a['start_on'])} to {of(a['end_on'])}" if a["start_on"] and a["end_on"] else f"that starts on {of(a['start_on'])}" if a["start_on"] else f"that ends on {of(a['end_on'])}")
        elif s:
            at = f"a size line on {of(s['of'])}" if s["of"] else "the scale bar"
        else:
            near = [(dist(w["box"], l["path"]), along(l)) for l in own] + [(dist(w["box"], a["path"]), "the arrow" + (f" '{a['text']}'" if a["text"] else "") + f" on {of(a['start_on'] or a['end_on'])}") for a in rec["arrows"] if a["start_on"] or a["end_on"]]
            near += [(dist(w["box"], [s["start_mm"], s["end_mm"]]), f"the size line '{s['text']}' on {of(s['of'])}") for s in rec["sizes"] if s.get("start_mm")]
            arc = [q for q, l in zip(near, own) if circle_of(l["path"]) and q[0] < 12]
            arc = arc if DEG.search(flat(w["text"])) else []
            near = sorted(arc or near)
            at = near[0][1] if near and (arc or near[0][0] < 9) else f"{w['on']}, the words lie on it" if w["on"] else "free room"
        out.append((w["text"], lo, hi, at))
    return out


def course(rec, S, a):
    """How an arrow that only starts on a thing X lies to X, from the record: "into" (begins at the rim of X and ends inside it), "away" (leaves X at once), "out" (begins inside X and
    leaves it, or begins on its face), "across" (from the rim through X and out again), "within" (begins and ends inside X); None when it is not told (beside X, along X, bent, or with an end on two things).
    Inside = on the page within the outline of X, and in space within its box at the place nearest to the reader: what only lies before or behind X is not inside it."""
    way = WAYS.get(a["way"]) if isinstance(a["way"], str) else a["way"]
    if not a["start_on"] or a["end_on"] or a["off"] or a["free"] or not way or a["kind"] in ("step", "turning", "load"):
        return None
    q = a["start_on"]
    i = max(S.own(tuple(q) if isinstance(q, list) else q), key=lambda k: S.all[k]["seen_mm2"])
    p, e = np.array(a["start_mm"]), np.array(a["end_mm"])
    n = float(np.linalg.norm(e - p))
    if n < 1.5 or max(abs((np.array(k) - p) @ np.array([p[1] - e[1], e[0] - p[0]])) / n for k in a["path"]) > .1 * n:
        return None
    u = (e - p) / n
    m = np.zeros(S.top.size, bool)
    m[S.pix[np.isin(S.obj, list(S.family([i])))]] = True
    m = m.reshape(S.top.shape)

    seen = S.pixels_of([i])                                                       # the rim behind the arrow is the one that the reader sees, where another thing stands before X too

    def on(t, m=m):
        x, y = ((p + u * t) * S.k).astype(int)
        return bool(0 <= x < m.shape[1] and 0 <= y < m.shape[0] and m[y, x])
    first = next((t for t in np.arange(0, 1.6, .2) if on(t)), None)          # an arrow may begin a hair's breadth off the outline
    ahead = behind = 0.
    if first is not None:
        ahead = first
        while ahead < 300 and on(ahead + .2):
            ahead += .2
        while behind < 300 and on(first - behind - .2, seen):
            behind += .2
    F = np.array(S.all[i]["frame"])
    G, t0 = F[:3, :3], F[:3, 3]
    M = np.stack([S.flow(c) for c in G.T], 1)                                 # own mm of the body -> mm on the page
    lo, hi = np.array(S.all[i]["box"], float)
    v = np.linalg.solve(G, np.array(way, float))
    far = np.linalg.svd(M)[2][-1]                                            # along the look of the reader, away from him
    far = far if (G @ far) @ -np.cross(rec["view"]["right"], rec["view"]["up"]) > 0 else -far
    o = np.linalg.lstsq(M, p - S.page(t0), rcond=None)[0]

    def span(o, d, room):
        """From where to where the line o + t d lies in the box, or None."""
        a, b = -np.inf, np.inf
        for k in range(3):
            l, h = lo[k] - room - o[k], hi[k] + room - o[k]
            if abs(d[k]) < 1e-9:
                if l > 0 or h < 0:
                    return None
                continue
            a, b = max(a, min(l / d[k], h / d[k])), min(b, max(l / d[k], h / d[k]))
        return (a, b) if a <= b else None
    k = span(o, far, .05) or span(o, far, .8)
    if k:
        r, size = span(o + far * k[0], v, .8), float(np.linalg.norm(M @ v))
        if r:
            ahead, behind = min(ahead, r[1] * size), min(behind, -r[0] * size)
    rim = behind <= min(3, max(1.5, .1 * (ahead + behind)))                   # mm on paper; on a large thing the eye takes a little more for its rim
    if ahead <= max(1.5, .15 * n):
        return "away"
    return ("into" if rim else "within") if ahead >= .9 * n else "across" if rim else "out"


_c = np.linspace(0, 2 * np.pi, 48, endpoint=False)
_r = np.stack([np.cos(_c), np.sin(_c)])
_BAR = np.stack([np.repeat([-1., 1.], 48), *np.tile(_r, 2)], 1)               # two rims of a round bar that lies along the first direction
_h = np.linspace(-1, 1, 15)
FORMS = dict(box=np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float), ball=np.concatenate([np.stack([np.full(48, h), *(_r * math.sqrt(1 - h * h))], 1) for h in _h]),
             **{f"bar{k}": np.roll(_BAR, k, 1) for k in range(3)})              # points of the surface, in halves of the box


def outline(P):
    """The corners of the convex outline of page points, in order."""
    P = sorted(map(tuple, P))
    out = []
    for Q in (P, P[::-1]):
        h = []
        for q in Q:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        out += h[:-1]
    return out


def fits(rec, S, i):
    """{form: how well it covers what the index picture has of thing i, 0 to 1}: each form drawn into the box of the thing.  Counted are all of its pixels, also those that lie behind other things."""
    H, W = S.top.shape
    m = np.zeros(S.top.size, bool)
    m[S.pix[S.obj == i]] = True
    m, e = m.reshape(H, W), S.all[i]
    if not m.any():
        return {}
    (lo, hi), F, out = np.array(e["box"], float), np.array(e["frame"]), {}
    M = np.stack([S.flow(c) for c in F[:3, :3].T], 1)
    for name, u in FORMS.items():
        q = ((lo + hi) / 2 + u * (hi - lo) / 2) @ M.T + S.page(F[:3, 3])
        im = Image.new("1", (W, H))
        ImageDraw.Draw(im).polygon([(x * S.k - .5, y * S.k - .5) for x, y in outline(q)], fill=1)
        a = np.asarray(im)
        out[name] = float((a & m).sum() / max((a | m).sum(), 1))
    return out


def round_forms(rec, S, i):
    """The round forms ("ball", "bar0", "bar1", "bar2": round along x, y or z) that the outline of thing i clearly has and a box has not; two when the outline alone does not tell them apart; [] = FI knows no more than its box."""
    f = fits(rec, S, i)
    top = max(f.values(), default=0)
    return [k for k in f if k != "box" and f[k] >= max(.88, top - .04) and f[k] > f["box"] + .04]


def holds(rec, S, f, e, loose=.3):
    """Does thing f hold the whole of thing e (numbers, one frame)?  What e may stick out is at most `loose` mm and at most a quarter of its own size in that direction.
    A round f is taken as round: the corners of its box are outside it.  Of e the corners of its box count only when its outline is that of a box."""
    (l, u), (l2, u2) = (np.array(S.all[k]["box"], float) for k in (e, f))
    free = np.minimum(loose, .25 * (u - l))
    if (l < l2 - free - 1e-3).any() or (u > u2 + free + 1e-3).any():
        return False
    forms = round_forms(rec, S, f)
    if not forms:
        return True
    mine = round_forms(rec, S, e)
    P = FORMS[mine[0] if mine else "box" if fits(rec, S, e).get("box", 0) >= .9 else "ball"]
    q = ((l + u) / 2 + P * (u - l) / 2 - (l2 + u2) / 2) / ((u2 - l2) / 2 + free + 1e-3)                  # places of e, in halves of f
    return all((np.linalg.norm(q if k == "ball" else np.delete(q, int(k[3]), 1), axis=1) <= 1).all() for k in forms)


def head_at(rec, S, a, near=2.):
    """What the head of an arrow that only starts on a thing stands at, as the reader sees it: (name, True) when the head lies on it, (name, False) when it is the first other thing straight before the head,
    at most `near` mm on paper further on; None when there is none, or only the thing the arrow starts on."""
    if not a["start_on"] or a["end_on"] or a["free"]:
        return None
    k = np.array(a["path"][-1]) - np.array(a["path"][-2 if len(a["path"]) < 4 else -4])
    u, e = k / max(float(np.linalg.norm(k)), 1e-6), np.array(a["end_mm"])
    for t in np.arange(0, near + .01, .2):
        q = S.at(e + u * t)
        if q and of(a["start_on"]) not in q and q[0] != "zoom background":
            return q[0], t < .1
    return None


UNIT = set("mm cm m km um nm s h min ms kg g mg n kn w kw k c v a pa kpa mpa bar l ml mol hz khz percent degree degrees deg hour hours day days minute minutes second seconds year years metre metres meter meters times per by x".split())


def counts(rec, facts, words):
    """Numbers up to thirty, in figures or in words, that the text says of a thing and that are not the number drawn."""
    bad, c, shown = [], copies(rec), shown_names(rec)
    text = same(facts)
    names = [g["name"] for g in rec["objects"]]
    for g in rec["objects"]:
        if g["name"] in c or g["kind"] in ("surface", "background"):
            continue
        N = set()
        for n in {same(g["name"]), same(shown.get(g["name"], g["name"]))}:
            clean = re.sub(r"(\d+|" + COUNT_WORDS + r")\s+(" + "|".join(sorted(UNIT, key=len, reverse=True)) + r")\b", "#", text)
            N |= {k for k in said(clean, n, names) if 2 <= k <= 30}
        if N and g["count"] not in N:
            bad.append(f"The text says {' or '.join(map(str, sorted(N)))} {shown.get(g['name'], g['name'])}, the picture has {g['count']}.")
    return bad


def unseen(rec):
    """What the page says and a reader cannot see: words that run over the edge of the page, a thing with a name or an arrow of its own that lies wholly behind others."""
    W, H = rec["page_mm"]
    bad = [f"The words '{w['text']}' are cut off at the edge of the page." for w in rec["words"] if w["box"][0] < -.2 or w["box"][1] < -.2 or w["box"][2] > W + .2 or w["box"][3] > H + .2]
    to = {}
    for what, L in (("the name", [(l["to"], l["text"]) for l in rec["leaders"]]), ("an arrow", [(e, a["text"]) for a in rec["arrows"] for e in (a["start_on"], a["end_on"])])):
        for e, t in L:
            if of(e):
                to.setdefault(of(e), f"{what}{f' {t!r}' if t else ''}")
    return bad + [f"{g['name']} cannot be seen, it lies behind other things, but {to[g['name']]} leads to it." for g in rec["objects"] if g["name"] in to and sum(e["seen_mm2"] for e in g["each"]) <= 0]
