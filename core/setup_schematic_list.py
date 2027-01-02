"""What a drawing of the studied object shows, in words, from FI's own record of it (``core/drawing``).

Two lists, made by code alone: :func:`list1` for the reader of the picture (each line says one thing the picture shows; some
lines must also be said by the study's text), with one untrue line among them (:func:`untrue`, :func:`numbered`), and
:func:`list2` for the reader of the text, who sees no picture (the things with their places, the arrows with their ends, the
written ranges). ``core/setup_schematic_read.py`` asks with them and judges the answers."""
from __future__ import annotations

import hashlib
import re

import numpy as np

from .drawing import record as R
from .drawing.words import base, copies, drawn_only, numbers, of, same

WAY = dict(up="upward", down="downward", left="to the left", right="to the right", front="toward the reader", back="away from the reader")


def page_way(a):
    """The way an arrow points on the page, in words."""
    x, y = (q - p for p, q in zip(a["start_mm"], a["end_mm"]))
    n = (x * x + y * y) ** .5 or 1
    s = " ".join(q for q in ("up" if y > .38 * n else "down" if y < -.38 * n else "", "left" if x < -.38 * n else "right" if x > .38 * n else "") if q)
    return {"up": "upward", "down": "downward", "left": "to the left", "right": "to the right"}.get(s, "to the " + s.replace("up", "upper").replace("down", "lower"))


COURSE = dict(into=("at the rim of {0}", "into {0}"), away=("at the rim of {0}", "away from {0}"), out=("on {0}", "out of {0}"), across=("at the rim of {0}", "through {0} and out of it"))


def course_of(A, turned):
    """How the whole group lies to the thing it starts on, when it is the same for all of it (record.course)."""
    C = {a.get("course") for a in A}
    c = C.pop() if len(C) == 1 else "leave" if C <= {"away", "across", "out"} else None           # all of them leave it, each from another place
    return dict(into="away", away="into", leave="into").get(c, c) if turned else c


def arrow_line(A, turned=False, full=False):
    """One group of equal arrows in words.  full: also whether they point into the thing they start on or away from it (for the reader who gets no picture; the one who sees the picture
    sees that, and with the longer lines he overlooks other things)."""
    a, w = A[0], f"'{A[0]['text']}'" if A[0]["text"] else "without words"
    ways, s, e = list(dict.fromkeys(WAY.get(q["way"]) if isinstance(q["way"], str) and q["way"] in WAY else page_way(q) for q in A)), of(a["start_on"]), of(a["end_on"])
    many = len(ways) > 2
    if a["kind"] == "step":
        return f"A grey arrow {w} leads from one picture to the next." if a["free"] else f"A grey arrow {w} leads from {s} to {e}."
    if s and e:
        return f"An arrow {w} goes from {e if turned else s} to {s if turned else e}."
    on, sp = s or e, a["way"] if isinstance(a["way"], str) else None
    if sp in ("into", "out of", "along"):
        return f"An arrow {w} goes {dict(into='out of', along='along').get(sp, 'into') if turned else sp} {on}."
    if a["kind"] == "load" and sp in ("in", "out"):
        return f"A load {w} acts all round {on}, {'outward' if (sp == 'out') != turned else 'inward'}."
    c = course_of(A, turned) if full else None
    if c == "leave":
        return f"{'Arrows' if many else 'An arrow'} {w} {'point' if many else 'points'} away from {on}, {'toward several sides' if many else ' and '.join(ways)}."
    if many and c:
        side = "from several sides" if c == "into" else "toward several sides"
        return f"Arrows {w} start and end inside {on}, {side}." if c == "within" else f"Arrows {w} start {COURSE[c][0].format(on)} and point {COURSE[c][1].format(on)}, {side}."
    if many:
        return f"Arrows {w} {'point at' if bool(e) != turned else 'start on'} {on}, {'from' if bool(e) != turned else 'toward'} several sides."
    back = {"upward": "downward", "downward": "upward", "to the left": "to the right", "to the right": "to the left", "toward the reader": "away from the reader", "away from the reader": "toward the reader",
            "to the upper left": "to the lower right", "to the lower right": "to the upper left", "to the upper right": "to the lower left", "to the lower left": "to the upper right"}
    way = " and ".join(back[q] if turned else q for q in ways)
    if c and a["kind"] != "force":
        return f"An arrow {w} starts and ends inside {on}, pointing {way}." if c == "within" else f"An arrow {w} starts {COURSE[c][0].format(on)} and points {COURSE[c][1].format(on)}, {way}."
    tail = "" if not c else "; it starts and ends inside it" if c == "within" else f"; it starts {COURSE[c][0].format(on)} and points {COURSE[c][1].format(on)}"
    verb = "is spread over" if a["kind"] == "load" else "acts on" if a["kind"] == "force" else "runs beside" if a["off"] else "starts on" if s else "ends on"
    return f"{'A load' if a['kind'] == 'load' else 'An arrow'} {w} {verb} {on}, {'pointing ' if a['kind'] not in ('force', 'load') else ''}{way}{tail}."


def again_of(g, G):
    """The thing that ``g`` shows once more, or None: an "enlarged bead" made at another place of the page (V.spot) is the
    bead (the library reads names in the same way)."""
    F = g["each"][0]["frame"]
    L = [h["name"] for h in G if h is not g and g["name"].endswith(" " + h["name"]) and h["each"][0]["frame"] != F]
    return max(L, key=len) if L else None


#: Said once to the reader of the picture, after the list.
NOTE = ("(FI made this list from its own record of the drawing, so nothing is missing in it. Names outside quotation marks are the drawer's own words and need not be good ones. Colours are rough names, given only to find the thing. "
        "One body can show several faces (top, front, end, cut face) in different shades, with a line between them: that is still one body. Panel letters, leader lines and their dots, arrowheads, the dot an arrow starts from, edges, shadows, "
        "grain, plain backgrounds and free room are only the way of drawing. The small grey line at the very bottom about the scale is written by FI from its own measurements; it is right.)")


def groups(rec):
    return [g for g in rec["objects"] if g["name"] != "zoom background" and g["kind"] != "background" and not (g["kind"] == "surface" and g["name"].endswith(" surface")) and sum(e["seen_mm2"] for e in g["each"]) > 0]


LINES = {"path", "line", "ray"}                              # kinds of a part that is a line of the drawing, not a body
TOUCH = .15                                                  # mm on paper: a smaller gap is not seen


def is_line(g):
    return g["kind"].lower() in LINES


def is_light(g):
    return g["kind"].lower() == "light"                      # a beam or a ray of light: seen, but no body


def levels(g):
    """How many of one thing lie one on the other, touching: 1 = side by side."""
    E = sorted(g["each"], key=lambda e: e["box"][0][2])
    high = [1] * len(E)
    for i, e in enumerate(E):
        for j, f in enumerate(E[:i]):
            (l, u), (l2, u2) = e["box"], f["box"]
            over = [min(u[k], u2[k]) - max(l[k], l2[k]) for k in (0, 1)]
            least = [min(u[k] - l[k], u2[k] - l2[k]) for k in (0, 1)]
            if e["frame"] == f["frame"] and abs(l[2] - u2[2]) <= TOUCH and min(over) > 0 and over[0] * over[1] > .5 * least[0] * least[1]:
                high[i] = max(high[i], high[j] + 1)
    return max(high) if sum(h > 1 for h in high) >= len(high) / 3 else 1          # a few of many pieces that touch by chance are no order


def rests(G, skip):
    """[(upper, lower, they touch)]: two things of one frame whose faces meet, or come nearer than 1 mm, each with its nearest carrier only.
    Of a thing with many pieces it is said only when it holds for half of them or more, and never of two things of which the one lies inside the other: what
    holds by chance for one piece of many, or for the boxes of two neighbours that only overlap, is no fact about the two things."""
    G = [g for g in G if not is_line(g)]
    out, foot, gap, hold, nested = [], {}, {}, {}, set()
    for g in G:
        for h in G:
            if g is h or {g["name"], h["name"]} & skip:
                continue
            for e in g["each"]:
                for f in h["each"]:
                    if e["frame"] != f["frame"] or e["part_of"] == f["id"] or f["part_of"] == e["id"]:
                        continue
                    (l, u), (l2, u2) = e["box"], f["box"]
                    if all(l[k] - .3 <= l2[k] and u2[k] <= u[k] + .3 for k in range(3)) or all(l2[k] - .3 <= l[k] and u[k] <= u2[k] + .3 for k in range(3)):
                        nested |= {(g["name"], h["name"])}
                    if abs(l[2] - u2[2]) < 1 and all(min(u[k], u2[k]) - max(l[k], l2[k]) > 1 for k in (0, 1)) and u[2] > u2[2] + .3 and l2[2] < l[2] - .3:
                        k2 = g["name"], h["name"]
                        hold.setdefault(k2, set()).add(e["id"])
                        gap[k2] = min(gap.get(k2, 9), l[2] - u2[2])
                        if k2 in out:
                            continue
                        out.append(k2)
                        foot.setdefault((g["name"], h["name"]), [[max(l[k], l2[k]) for k in (0, 1)] + [min(u[k], u2[k]) for k in (0, 1)], [l2[0], l2[1], u2[0], u2[1]]])

    many = {g["name"]: len(g["each"]) for g in G}
    out = [q for q in out if q not in nested and 2 * len(hold[q]) >= many[q[0]]]

    def between(g, h):
        """Another carrier of g, no larger than h, lies where the two boxes meet: g stands on that one (a person on a disc inside a fence)."""
        m, b = foot[g, h]
        for (a, k), (_, q) in foot.items():
            if a == g and k != h and all(q[i] <= m[i] + .3 and m[i + 2] <= q[i + 2] + .3 for i in (0, 1)) and (q[2] - q[0]) * (q[3] - q[1]) < (b[2] - b[0]) * (b[3] - b[1]) - .5:
                return True
        return False
    return [(*q, gap[q] <= TOUCH) for q in out if not between(*q)]


def inside(G, g, rec, S):
    """The smallest thing of the same frame that holds the whole of g, or None (record.holds: the allowance goes with the size of g, a round thing is taken as round)."""
    e, best = g["each"][0], None
    for h in G:
        for f in h["each"] if h is not g else ():
            if e["frame"] == f["frame"] and R.holds(rec, S, f["id"], e["id"]):
                v = float(np.prod(np.subtract(f["box"][1], f["box"][0]) + .01))
                if v > 1.02 * float(np.prod(np.subtract(e["box"][1], e["box"][0]) + .01)) and (best is None or v < best[0]):
                    best = v, h["name"]
    return best and best[1]


def round_it(G, g):
    """Names of the nearest thing that lies round g and of the nearest that g lies round (a shell, a pipe, a wire in its jacket)."""
    e, out, into = g["each"][0], [], []
    a = np.array(e["box"])
    for h in G:
        for f in h["each"] if h is not g else ():
            b = np.array(f["box"])
            if e["frame"] != f["frame"]:
                continue
            mid, size, other = np.abs(a.mean(0) - b.mean(0)) < .6, a[1] - a[0], b[1] - b[0]
            k = [i for i in range(3) if mid[i] and abs(size[i] - other[i]) > .5]
            j = [i for i in range(3) if i not in k]
            if len(k) < 2 or any(min(a[1][i], b[1][i]) - max(a[0][i], b[0][i]) < .5 for i in j):
                continue
            s = [other[i] > size[i] for i in k]
            if all(s):
                out.append((float(other[k[0]]), h["name"]))
            elif not any(s):
                into.append((-float(other[k[0]]), h["name"]))
    return (min(out)[1] if out else None), (min(into)[1] if into else None)


def circle_at(rec, q):
    """Whether a page point lies in a zoom circle."""
    for m in rec["marks"]:
        if m["kind"] == "lens":
            rim = next((l for l in rec["lines"] if len(l["path"]) == 73 and abs(np.mean([p[0] for p in l["path"][:-1]]) - m["at"][0]) < .5 and abs(np.mean([p[1] for p in l["path"][:-1]]) - m["at"][1]) < .5), None)
            if rim and np.hypot(q[0] - m["at"][0], q[1] - m["at"][1]) < np.hypot(rim["path"][0][0] - m["at"][0], rim["path"][0][1] - m["at"][1]):
                return True
    return False


def sorted_arrows(rec, S):
    """Groups of equal arrows: [(those with words or the whole group), (those without words of a group that has words)]; each arrow with its course (record.course)."""
    g, out = {}, []
    for a in rec["arrows"]:
        a["course"] = R.course(rec, S, a)
    for a in rec["arrows"]:
        if a["kind"] != "turning":
            g.setdefault((a["kind"], of(a["start_on"]), of(a["end_on"]), bool(a["off"])), []).append(a)
    for A in g.values():
        T = list(dict.fromkeys(a["text"] for a in A if a["text"]))
        for i, t in enumerate(T or [None]):
            mine = [a for a in A if a["text"] == t]
            rest = [a for a in A if not a["text"]] if i == 0 and T else []
            # equal arrows drawn in one row belong to the one with the words; a single head elsewhere on the thing does not
            row = [a for a in rest if same_way(a, mine[0]) or len(rest) > 2]
            out.append((mine + row, [a for a in rest if a not in row]))
    return out


def same_way(a, b):
    u, v = (np.subtract(q["end_mm"], q["start_mm"]) for q in (a, b))
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return n > 0 and u @ v / n > .97 and abs(np.linalg.norm(u) / np.linalg.norm(v) - 1) < .1


def begins(line, A, S):
    """Where the arrows are seen to begin, when that is more than 2 mm from everything that is seen of the thing they start on."""
    line = line.replace("leads from None to", "leads to").replace(" to None.", ".")
    s = of(A[0]["start_on"])
    if not s or A[0]["kind"] == "step" or s.startswith("the arrow"):
        return line
    T = {(S.at(a["start_mm"]) or [None])[0] for a in A} - {"zoom background"}
    near = any(s in S.at((a["start_mm"][0] + r * np.cos(q), a["start_mm"][1] + r * np.sin(q))) for a in A for q in np.linspace(0, 2 * np.pi, 16, endpoint=False) for r in (1, 2))
    return line if near or None in T or s in T or not T else line[:-1] + f" (in the picture {'it begins' if len(A) == 1 else 'they begin'} at {' and '.join(sorted(T))})."


def size_line(rec, s, G):
    """A size in words: only the things that the record gives for it (`of`, `to`), and where on them its two ends lie.  What else has the same height is not named."""
    if s["what"] == "scale bar":
        return f"The bar '{s['text']}' is the scale of the drawing."
    on, lab, P = of(s["of"]), s["what"], s.get("points")
    head, part = f"The size '{s['text']}' ", "a part of " if s.get("part") and list(s["part"]) != [0, 1] else ""
    if lab == "gap":
        return f"{head}is the free room between {on} and {of(s['to'])}."
    if lab in ("height", "width", "depth"):
        return f"{head}is {part}" + dict(height=f"the height of {on}.", width=f"the length of {on} from left to right.", depth=f"the length of {on} from front to back.")[lab]
    each = {g["name"]: g["each"] for g in rec["objects"]}
    mine = lambda q: [] if q is None else [(of(q), np.array(e["box"])) for i, e in enumerate(each.get(of(q), []), 1) if isinstance(q, str) or not isinstance(q[1], int) or q[1] == i]
    first, other = mine(s["of"])[:1], mine(s.get("to") if not isinstance(s.get("to"), (int, float)) else None)
    if P and first:
        d, (name, box) = np.abs(np.subtract(*P)), first[0]
        inside_ = lambda q, b: not ((np.array(q) < b[0] - .6).any() or (np.array(q) > b[1] + .6).any())

        def end(q):
            """Where one end lies, on the things of this size only ("the top of sand")."""
            n, b = next(((n, b) for n, b in first + other if inside_(q, b)), (None, None))
            if n is None:
                return None
            near = min(.6, .3 * (b[1][2] - b[0][2]))
            mid = np.sort(np.abs(np.array(q) - b.mean(0)))[1] < near and abs(q[2] - b[:, 2].mean()) < near
            return ("the middle of " if mid else "the bottom of " if abs(q[2] - b[0][2]) < near else "the top of " if abs(q[2] - b[1][2]) < near else "a place in ") + n
        if d[2] > .95 * np.linalg.norm(d):
            low, top = (end(q) for q in sorted(P, key=lambda q: q[2]))
            if low and top and low != top:
                return f"{head}goes from {low} up to {top}."
            if (low or top) and low != top:
                return f"{head}goes from {low} upward and ends above it." if low else f"{head}goes from {top} straight down and ends below it."
        elif not other:
            far = [np.abs(np.array(q) - box.mean(0)) for q in P]
            k = int(np.argmin([f.max() for f in far]))
            size = box[1] - box[0]
            if far[k].max() < .6 or np.sort(far[k])[1] < .6 and far[k].argmax() != d.argmax():                # one end in the middle, or on the axis of a long thing
                r = np.linalg.norm(np.subtract(*P))
                return f"{head}goes from the middle of {name} " + ("to its edge." if abs(r - size[d.argmax()] / 2) < .6 or abs(r - np.sort(size)[1] / 2) < .6 else "outward.")
            for i, w in ((0, "left to right"), (1, "front to back")):
                if d[i] > .95 * np.linalg.norm(d) and abs(d[i] - size[i]) < .6:
                    return f"{head}is the length of {name} from {w}."
    return f"{head}is {part}" + (f"the distance between {on} and {of(s['to'])}." if other else f"a distance on {on}.")


def look_of(g, S, img, shown, tell=True, layers=()):
    made = next((e["made_of"] for e in g["each"] if e["made_of"]), None)
    col = R.colours(S, img, [e["id"] for e in g["each"]])
    said = [f"named '{shown[g['name']]}' in the picture" if g["name"] in shown else "without a name in the picture" if tell else "", *[f"the {c} part of it is named '{t}'" for t, (n, c) in dict(layers).items() if n == g["name"]], f"with the look of {made}" if made else "", col]
    return ", ".join(q for q in said if q)


def list1(rec, words, png):
    """[(sort, text, arrows?)]: sort said = its words are judged; page = as said, but it may speak of the drawing itself; seen = only the picture and "against"; rest = what lies on what, only "against"."""
    S, img, c, only = R.Seen(rec["index"], rec), R.picture(rec, png), copies(rec), drawn_only(rec, words)
    layers = R.names_a_layer(rec, S, img)
    G, shown, out = groups(rec), R.shown_names(rec, layers), []
    for g in G:
        n, look, orig = g["count"], look_of(g, S, img, shown, False, layers), base(g["name"], c)
        many = f"{n} times" if n in (2, 3) else "several times" if n > 3 else ""
        if g["name"] in only:
            out.append(("seen", f"{g['name']}, {look}: it only helps the drawing and is no part of the study."))
        elif orig != g["name"] or again_of(g, G):
            out.append(("seen", f"{orig if orig != g['name'] else again_of(g, G)} is shown once more{' (' + many + ')' if many else ''}, as {g['name']}, {look}."))
        elif is_line(g):
            out.append(("said", f"A line{' (' + many + ')' if many else ''} is drawn as '{g['name']}', {look}."))
        elif is_light(g):
            out.append(("said", f"Light{' (' + many + ')' if many else ''} is drawn as '{g['name']}', {look}."))
        else:
            out.append(("seen", f"{g['name']}{' (' + many + ')' if many else ''}, {look}."))
    out += [("seen", f"{g['name']}: they do not all lie side by side, they lie on one another, {levels(g) if levels(g) < 4 else 'many'} high.") for g in G if g["name"] not in only and not is_line(g) and levels(g) > 1]
    out += [("rest", f"{a} {'rests on' if t else 'comes down to just above'} {b}.") for a, b, t in rests(G, only | set(c))]
    out += [("seen", f"Panel {p['letter']} is titled '{p['title']}'.") for p in rec["panels"]]
    out += [("seen", f"{a['about']} turns, {a['way']}.") for a in rec["arrows"] if a["kind"] == "turning"]
    for A, rest in sorted_arrows(rec, S):
        out.append(("seen" if A[0]["kind"] == "step" and not A[0]["text"] else "arrow", begins(arrow_line(A), A, S), A))
        out += [("seen", arrow_line([a])) for a in rest]
    out += [("said", size_line(rec, s, G)) for s in rec["sizes"]]
    names = {same(g["name"]) for g in rec["objects"]} | {same(v) for v in shown.values()}
    for w in rec["words"]:
        src = w["src"][0] if isinstance(w["src"], list) else w["src"]
        if src == "label":
            to = of(w["src"][1])
            out.append(("seen" if same(w["text"]) == same(to) else "said", f"The words '{w['text']}' name the {layers[w['text']][1]} part of {to} (a line leads there)." if w["text"] in layers else f"The words '{w['text']}' name {to} (a line leads to it)."))
        elif src == "key":
            out.append(("said", f"The key says '{w['text']}'."))
        elif src is None and w["role"] != "mark":
            mid = ((w["box"][0] + w["box"][2]) / 2, (w["box"][1] + w["box"][3]) / 2)
            out.append(("seen" if same(w["text"]) in names else "page", f"The words '{w['text']}' stand {'on ' + w['on'] if w['on'] and w['on'] != 'zoom background' else 'in the large circle' if circle_at(rec, mid) else 'over ' + S.at(mid)[0] if S.at(mid) and S.at(mid)[0] != 'zoom background' else 'beside the drawing'}."))
    out += [("said", f"A line stands for '{l['name']}'.") for l in rec["lines"] if l.get("own")]
    out += [("said", f"A large question mark on {w['on']}: its state is not known yet.") for w in rec["words"] if w["src"] == "unknown"]
    out += [("seen", f"A small ring round {m['on']} and two lines lead to a large circle, which shows it enlarged on a plain background." if m["kind"] == "lens" else f"A small ring marks a point{' of ' + m['on'] if m['on'] else ''}.") for m in rec["marks"] if m["kind"] in ("lens", "ring")]
    out += [("page", f"The caption, printed under the picture later, will say: '{q}' (seen: does the picture agree with it?)") for q in re.split(r"(?<=[.!?])\s+(?=\S)", (rec.get("caption") or "").strip()) if q]
    once, have = [], set()
    for q in out:
        if q[1] not in have:
            have.add(q[1])
            once.append(q)
    return once


def untrue(L, facts, rec):
    """(place, text) of the one untrue line, or None. A turned line that says no more than a true one of the list (only its
    bracket is gone) is none, nor is "Y rests on X" when X is not clearly the higher one."""
    def bare(q):
        return re.sub(r"\s*\([^()]*\)", "", q)

    def pair(q):
        return q[1][:-1].split(" rests on ")

    true = {bare(q[1]) for q in L}
    mid = {g["name"]: float(np.mean([np.mean([e["box"][0][2], e["box"][1][2]]) for e in g["each"]])) for g in rec["objects"]}
    thin = {g["name"] for g in rec["objects"] if is_line(g) or is_light(g)}              # a beam or a path rests on nothing, and starts where it is said to rest
    A = [q for q in L if q[0] == "arrow" and q[2][0]["kind"] != "step" and bare(arrow_line(q[2], True)) not in true]
    two = [q for q in A if q[2][0]["start_on"] and q[2][0]["end_on"]]
    one = [q for q in A if q not in two and arrow_line(q[2], True) != q[1]]
    lies = [pair(q) for q in L if q[0] == "rest" and re.fullmatch(r"[^,]+ rests on [^,]+\.", q[1]) and not thin & set(pair(q)) and mid[pair(q)[0]] > mid[pair(q)[1]] + 1]
    if two or one:
        text = arrow_line((two or one)[0][2], True)
    elif lies:                                               # best over one thing between them: of two that touch, the text may well say "on" of the lower one (it hangs on the upper one)
        far = [(a, d) for a, b in lies for c, d in lies if b == c and a != d]
        a, b = (far or lies)[0]
        text = f"{b} rests on {a}."
    else:
        return None
    return int(hashlib.sha256(facts.encode()).hexdigest(), 16) % (len(L) + 1), text


def numbered(L, lie):
    N = [("said" if q[0] == "arrow" else q[0], q[1]) for q in L]                # said, page: marked * for the reader
    if lie:
        N.insert(lie[0], ("untrue", lie[1]))
    return [(i, *q) for i, q in enumerate(N, 1)]


def list2(rec, words, png, facts=""):
    """dict(bodies=[...], arrows=[...], ranges=[...]): facts for the reader of the text, who gets no picture."""
    S, img, c, only = R.Seen(rec["index"], rec), R.picture(rec, png), copies(rec), drawn_only(rec, words)
    layers = R.names_a_layer(rec, S, img)
    G, shown = [g for g in groups(rec) if not is_line(g) and not is_light(g)], R.shown_names(rec, layers)               # a path, a beam: call 1 asks for their words
    own = [g for g in G if g["name"] not in c and not again_of(g, G)]
    near = [q for q in rests(G, set()) if q[2] or not {q[0], q[1]} & only]
    on = [(a, b) for a, b, t in near if t]
    B = []
    for g in own:
        if g["name"] in only:
            continue
        n, e = g["count"], g["each"][0]
        drawn_as_said = numbers(facts, True)
        where = [f"{'rests on' if t else 'comes down to just above'} {b}" for a, b, t in near if a == g["name"]] + [f"carries {a}" for a, b in on if b == g["name"]]
        where += [f"they lie on one another, {levels(g) if levels(g) < 4 else 'many'} high"] if levels(g) > 1 else []
        box = inside(G, g, rec, S)
        o, i = round_it(G, g)
        where += [f"{i} lies inside it"] if i else []
        where += [f"{o} lies round it"] if o and o != box else []
        where += [f"lies inside {box}"] if box else []
        size = np.subtract(e["box"][1], e["box"][0])
        flat = size[2] < .25 * min(size[0], 1e9) and any(a == g["name"] for a, _ in on)
        say = "" if n == 1 else f" ({n} of them)" if n < 4 or n in drawn_as_said else " (several; how many are drawn has no meaning)"
        B.append(f"{g['name']}{say}, {look_of(g, S, img, shown, True, layers)}{'; a flat layer with a thickness of its own' if flat else ''}{'; ' + ', '.join(where[:5]) if where else ''}")
    A, E = [], []
    for M, rest in sorted_arrows(rec, S):
        if M[0]["kind"] == "step":
            continue
        a, t, at = M[0], arrow_line(M, full=True), {R.head_at(rec, S, q) for q in M}
        if len(at) == 1 and (e := at.pop()):                 # the same for the whole group
            t = t[:-1] + f"; {'its head' if len(M) == 1 else 'each head'} {'lies on' if e[1] else 'stands just before'} {e[0]}."
        A.append(t)
        E.append((of(a["start_on"]), of(a["end_on"])))
    Q = [f"'{t}' stands at {at}" for t, _, _, at in R.ranges(rec)]
    names = [g["name"] for g in own]
    return dict(bodies=B, arrows=A, ranges=Q, names=names, ends=E)


def marks(rec, words, png):
    """What points at or measures something in the picture, and where it stands, from the record: size lines, lines and brackets
    with a name, arrows with words, names with a leader. For the reader who holds them against what they measure."""
    S, G, out = R.Seen(rec["index"], rec), groups(rec), []
    for s in rec["sizes"]:
        a, b = s.get("start_mm"), s.get("end_mm")
        lies = s.get("drawn") and s["what"] != "scale bar" and a and b
        out.append(size_line(rec, s, G) + (f" (It is drawn {'level' if abs(b[0] - a[0]) > abs(b[1] - a[1]) else 'upright'}, {np.hypot(*np.subtract(b, a)):.0f} mm long on paper.)" if lies else ""))
    area = {g["name"]: sum(q["seen_mm2"] for q in g["each"]) for g in rec["objects"]}
    paths: dict[str, list] = {}
    for line in rec["lines"]:
        if line.get("own"):
            paths.setdefault(line["name"], []).append(line["path"])

    def at(q, name):                                         # the smallest thing there: a pointer on a part of a large one ends on the part
        T = sorted({S.all[i]["name"] for i in S.layers(q, 1.2)} - {"zoom background", name}, key=lambda n: area.get(n, 9e9))
        return T[0] if T else "free room"

    for name, P in paths.items():
        P = [q for i, q in enumerate(P) if q not in P[:i]]
        ends = [q for a in P for q in (a[0], a[-1])]
        free = [q for i, q in enumerate(ends) if not any(np.hypot(*np.subtract(q, k)) < .3 for j, k in enumerate(ends) if j != i)
                and not any(R.dist([q[0] - .1, q[1] - .1, q[0] + .1, q[1] + .1], a) < .1 for j, a in enumerate(P) if j != i // 2)]
        T = [at(q, name) for q in free]
        closed = len(P) == 1 and np.hypot(*np.subtract(P[0][0], P[0][-1])) < .3
        out.append(f"{'A line' if len(P) == 1 else f'A bracket or line of {len(P)} pieces'} stands for '{name}'"
                   + ("." if closed or not T else f"; its {len(T)} end{'s' if len(T) > 1 else ''} stand{'' if len(T) > 1 else 's'} at: {', '.join(T)}."))
    out += [q[1] for q in list1(rec, words, png) if q[0] == "arrow"]
    for w in rec["words"]:
        if (w["src"][0] if isinstance(w["src"], list) else w["src"]) == "label":
            out.append(f"A line leads from the words '{w['text']}' to {of(w['src'][1])}.")
    return list(dict.fromkeys(out))
