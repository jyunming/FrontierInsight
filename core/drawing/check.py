"""python check.py FIG_scene.json     Tests a finished figure on its record and on the index picture of its render:
every arrow, leader and size line is measured again where it was drawn.  Lists what is wrong."""
import json
import re
import sys
import numpy as np
try:                                    # inside FI
    from .seen import WAYS, Seen, runs_through
except ImportError:                     # run flat, from this folder
    from seen import WAYS, Seen, runs_through

WORDS, MAIN = 12, .30                  # most word pieces in a figure; least part of the page that the main picture takes
MATERIALS = "clay silt sand soil gravel concrete asphalt rock wood bone ceramic snow ice rubber".split()
NUMBER = {w: i for i, w in enumerate("two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), 2)}
NUMBER = {f"twenty-{w}": 20 + i for i, w in enumerate("one two three four five six seven eight nine".split(), 1)} | {"thirty": 30} | NUMBER      # the longest first
LENGTH = {"km": 1e3, "m": 1.0, "cm": 1e-2, "mm": 1e-3, "µm": 1e-6, "μm": 1e-6, "um": 1e-6, "nm": 1e-9}


def typed(text, unit):
    """(low, high) of the length that stands in a text, in the unit of the drawing; None when there is none, or one of another kind."""
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text or "")
    u = "|".join(map(re.escape, LENGTH if unit in LENGTH else [unit]))
    n = r"(\d+(?:\.\d+)?)"
    m = re.search(rf"{n}\s*({u})?\s*(?:to|–|-)\s*{n}\s*({u})(?![\w/])", t)
    if m:
        k = [LENGTH[q] / LENGTH[unit] if unit in LENGTH else 1 for q in (m[2] or m[4], m[4])]
        return float(m[1]) * k[0], float(m[3]) * k[1]
    m = re.search(rf"{n}\s*({u})(?![\w/])", t)
    v = m and float(m[1]) * (LENGTH[m[2]] / LENGTH[unit] if unit in LENGTH else 1)
    return (v, v) if m else None


def forms(name):
    """The name and its plural, as a pattern."""
    n = re.escape(name.lower())
    return rf"\b(?:{n[:-1]}(?:y|ies)|{n})\b" if n.endswith("y") else rf"\b{n}(?:s|es)?\b"


def said(text, name, names=()):
    """Numbers said of this object: "12 glass beads", "twelve beads" (at most two words between; not when they make
    the longer name of another object)."""
    out = []
    for m in re.finditer(rf"(?<![\w.,=−-])(\d+|{'|'.join(NUMBER)})\s+((?:[a-z]+\s+){{0,2}}?)({forms(name)})", text.lower()):
        if any(len(n) > len(name) and re.search(forms(n), m[2] + m[3]) for n in names):
            continue
        out.append(int(m[1]) if m[1].isdigit() else NUMBER[m[1]])
    return out


def quoted(a):
    return repr(a["text"] or a["kind"])


def name_of(q):
    return None if q is None else q if isinstance(q, str) else f"{q[0]} no. {q[1]}"


def says_arrow(a):
    """An arrow in words: the author compares it with the study."""
    if a["free"]:
        return f"belongs to nothing ({a['free']})"
    if a.get("about"):
        return f"turns about {a['about']}, {a['way']}"
    way = a["way"] if isinstance(a["way"], str) else "" if a["way"] is None else "along " + str(tuple(a["way"]))
    if a["kind"] == "load":
        return f"load on {name_of(a['end_on'])}, {way}"
    if a["off"]:
        return f"beside {name_of(a['start_on'] or a['end_on'])}, {way}"
    return " ".join(q for q in (f"from {name_of(a['start_on'])}" if a["start_on"] else "", f"to {name_of(a['end_on'])}" if a["end_on"] else "", f"({way})" if way else "") if q)


def arrows(r, S, says, bad):
    A = r["arrows"]
    bad += [f"arrow {quoted(a)} is tied to nothing: name the thing it starts on or ends on" for a in A if a["free"] and a["kind"] != "step"]
    for a in A:
        p, q = np.array(a["start_mm"]), np.array(a["end_mm"])
        if a["free"] or a.get("about"):
            continue
        ids = [S.own(tuple(n) if isinstance(n, list) else n) if n else None for n in (a["start_on"], a["end_on"])]
        for e, i, z in (("start", ids[0], p), ("end", ids[1], q)):
            if i and not a["off"] and not S.touches(i, z):
                bad.append(f"arrow {quoted(a)}: its {e} should touch {name_of(a[e + '_on'])}, but {(S.at(z) or ['nothing'])[0]} is seen there")
            elif i and tuple(i) in S.hidden:
                bad.append(f"arrow {quoted(a)}: its {e} on {name_of(a[e + '_on'])} lies hidden behind {(S.at(z) or ['another part'])[0]}")
        if a["off"] and not S.touches(ids[0] or ids[1], (p + q) / 2, abs(a["off"]) + 2):
            bad.append(f"arrow {quoted(a)} should run beside {name_of(a['start_on'] or a['end_on'])}; it lies elsewhere")
        i, d = (ids[0] or ids[1])[0], (q - p) / max(np.linalg.norm(q - p), 1e-6)
        want, way = None, a["way"]
        if way in ("into", "out of", "along"):
            ln = max((np.array(S.all[k]["axis_mm"]) for k in S.family([i]) if S.all[k]["axis_mm"]), key=lambda k: np.linalg.norm(k[-1] - k[0]))
            want = ln[min(4, len(ln) - 1)] - ln[0] if way == "into" else ln[-1] - ln[-min(5, len(ln))] if way == "out of" else ln[-1] - ln[0]
        elif way in ("in", "out"):
            x0, y0, x1, y1 = S.box([i])
            want = (np.array([x0 + x1, y0 + y1]) / 2 - q) * (1 if way == "in" else -1)
        elif way:
            want = S.flow(WAYS[way] if isinstance(way, str) else way)
        if want is not None and d @ want / np.linalg.norm(want) < (.8 if way not in ("in", "out") else .2):
            bad.append(f"arrow {quoted(a)} does not point {way if isinstance(way, str) else 'along ' + str(tuple(way))} {'' if way not in ('into', 'out of') else S.all[i]['name']}".rstrip())
        # what it runs over
        there = S.layers(p) | (S.layers(q) if a["end_on"] else set()) | {k for g, z in zip(ids, (p, q)) for k in g or () if S.touches([k], z)}
        for n, mm in S.crossed(a["path"], there).items():
            if mm > 1.2 and a["kind"] not in ("force", "load"):
                bad.append(f"arrow {quoted(a)} runs over {n}")
    same = {}
    for a in A:
        if a["kind"] == "force" and a["true_mm"]:
            same.setdefault((a["text"] or "", str(a["start_on"] or a["end_on"])), []).append(a["true_mm"])
    for (t, on), L in same.items():
        if t and max(L) > 1.03 * min(L):
            bad.append(f"forces {t!r} on {on} are drawn with different true lengths: {', '.join(f'{k:g}' for k in L)} mm")
    free = [a for a in A if a["free"]]
    if len(free) > max(1, len(A) / 3):
        bad.append(f"{len(free)} of {len(A)} arrows belong to nothing: tie them to objects by name")
    facts = {k: v for k, v in (says or {}).items() if isinstance(v, str)}
    meant = lambda key, a: a["text"] and re.search(rf"(?<!\w){re.escape(key)}(?!\w)", a["text"])
    lost = sorted({a["text"] for a in A if a["text"] and not a["free"] and not any(meant(k, a) for k in facts)})
    if lost:
        bad.append(f"SAYS does not tell what these arrows join in the study: {', '.join(map(repr, lost))}")
    for key, fact in facts.items():                      # "rabbit -> fox", "-> pipe", "wall down"
        hit = [a for a in A if meant(key, a)]
        if not hit:
            bad.append(f"the study has {key!r} ({fact}), no arrow has these words")
        m = re.fullmatch(r"\s*(.*?)\s*->\s*(.*?)\s*", fact)
        for a in hit:
            ends = [name_of(a[e]).split(" no. ")[0] if a[e] else "" for e in ("start_on", "end_on")]
            want = [m[1], m[2]] if m else [fact.rsplit(" ", 1)[0], fact.rsplit(" ", 1)[-1]]
            have = ends if m else [ends[0] or ends[1], str(a["way"])]
            if any(w != q and not q.endswith(" " + w) or not w and q for w, q in zip(want, have)):        # "small block" is a block
                bad.append(f"arrow {quoted(a)} goes {says_arrow(a)}; the study says {fact}")


def sizes(r, S, bad):
    known = {}
    for s in r["sizes"]:
        t = s["text"] or ""
        if s["drawn"] is None:
            continue
        if s["of"]:                                      # measured again: own points, and where the line really stands
            i = next(k for k in S.own(tuple(s["of"]) if isinstance(s["of"], list) else s["of"]))
            box = np.array(S.all[i]["box"])
            if s["what"] in ("width", "depth", "height"):
                k = ("width", "depth", "height").index(s["what"])
                true = (box[1] - box[0])[k] * abs(s["part"][1] - s["part"][0]) / r["mm_per_unit"]
                if abs(true - s["drawn"]) > .03 * true:
                    bad.append(f"size {t!r} says {s['drawn']:g} {s['unit']}, the {s['what']} of {S.all[i]['name']} is {true:.3g}")
            elif s["what"] == "between two points":
                other = [np.array(S.all[k]["box"]) for k in (S.own(tuple(s["to"]) if isinstance(s["to"], list) else s["to"]) if s.get("to") else []) if S.all[k]["frame"] == S.all[i]["frame"]]
                lies = lambda q, b: not ((np.array(q) < b[0] - 1).any() or (np.array(q) > b[1] + 1).any())
                a, b = (np.array(q) for q in s["points"])
                if not other and not (lies(a, box) and lies(b, box)):
                    bad.append(f"size {t!r}: its ends lie outside {S.all[i]['name']}; when one end lies on another body, name it with to=")
                elif other and not any(lies(a, box) and lies(b, o) or lies(b, box) and lies(a, o) for o in other):
                    bad.append(f"size {t!r}: its ends do not lie one on {S.all[i]['name']} and one on {s['to']}")
            scale = np.linalg.norm(np.array(S.all[i]["frame"])[:3, 0])
            a, b = (np.array(q) for q in s["points"])
            page = np.linalg.norm(S.flow((b - a) * scale))
            if abs(page - np.linalg.norm(np.subtract(s["end_mm"], s["start_mm"]))) > .4:
                bad.append(f"size {t!r} is not drawn in the scale of {S.all[i]['name']}")
        m = typed(t, s["unit"])                          # "60 cm" in a drawing measured in mm is 600
        if m and not .97 * m[0] <= s["drawn"] <= 1.03 * m[1]:
            bad.append(f"size: {t!r} is drawn {s['drawn']:g} {s['unit']} long")
        y = re.match(r"\s*([^\W\d_]\w{0,2})\s*(?:/\s*(\d+))?\s*(?:=.*)?$", t)                 # the same letter is the same length in all panels
        if y:
            full = s["drawn"] * int(y[2] or 1)
            if abs(known.setdefault(y[1], full) - full) > .03 * full:
                bad.append(f"size {t!r}: {y[1]} is {full:.3g} {s['unit']} here and {known[y[1]]:.3g} {s['unit']} elsewhere")


def words(r, S, bad):
    W, (w_, h_) = r["words"], r["page_mm"]
    for i, w in enumerate(W):
        x0, y0, x1, y1 = w["box"]
        if x0 < .5 or y0 < .3 or x1 > w_ - .5 or y1 > h_ - .3:
            bad.append(f"off the page: {w['text']}")
        if not 8 <= w["size"] <= 9 and w["role"] != "mark":
            bad.append(f"letters not 8 to 9 pt: {w['text']}")
        for u in W[i + 1:]:
            a = u["box"]
            if x0 < a[2] and a[0] < x1 and y0 < a[3] and a[1] < y1:
                bad.append(f"words touch: {w['text']} / {u['text']}")
        if any(runs_through(l, w["box"], .1 if w["near"] else .3) for l in r["lines"]):
            bad.append(f"line at word: {w['text']}")
        part = S.under(w["box"])
        if w["on"]:
            if part.get(w["on"], 0) < .9:
                bad.append(f"word not on {w['on']}: {w['text']}")
        else:
            part.pop("zoom background", None)
            if part and max(part.values()) > .06:
                bad.append(f"word lies on {max(part, key=part.get)}: {w['text']}")
    n = [w for w in W if w["role"] == "words" and len(re.sub(r"\W", "", w["text"])) > 3]
    if len(n) > WORDS:
        bad.append(f"{len(n)} pieces of words, more than {WORDS}: leave out what the caption can say (names of one to three letters, titles and the numbers of a chart are not counted)")


def pictures(r, S, bad):
    """Things made at one place form one picture; pictures must not touch, one is the main one, and no panel has only words."""
    groups, (w_, h_) = {}, r["page_mm"]
    for i, e in S.all.items():
        if e["page_mm"]:
            groups.setdefault("zoom circle %d" % i if e["kind"] == "background" else str(e["frame"]), []).append(i)
    box = {k: np.array([S.all[i]["page_mm"] for i in g]) for k, g in groups.items()}
    box = {k: np.r_[b[:, :2].min(0), b[:, 2:].max(0)] for k, b in box.items()}
    for z in [k for k in groups if k.startswith("zoom")]:            # what is drawn in a zoom circle belongs to it
        for k in [k for k in groups if not k.startswith("zoom")]:
            if (box[k][:2] > box[z][:2] - .5).all() and (box[k][2:] < box[z][2:] + .5).all():
                groups[z] += groups.pop(k)
                del box[k]
    K, m = list(groups), {}
    first = lambda k: next((S.all[i]["name"] for i in groups[k] if not S.all[i]["part_of"] and S.all[i]["kind"] != "background"), k)
    for a, k in enumerate(K):
        for j in K[a + 1:]:
            if (box[k][:2] - 1 < box[j][2:]).all() and (box[j][:2] - 1 < box[k][2:]).all():
                for g in (k, j):
                    if g not in m:
                        m[g] = np.argwhere(S.pixels_of(groups[g]))[::3]
                p, q = m[k], m[j]
                p = p[(p > q.min(0) - 6).all(1) & (p < q.max(0) + 6).all(1)]
                if len(p) and min(np.hypot(*(c[:, None] - q[None]).transpose(2, 0, 1)).min() for c in np.array_split(p, max(1, len(p) // 200))) < .8 * S.k:
                    bad.append(f"two pictures touch: the one with {first(k)} and the one with {first(j)}")
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1]) / (w_ * h_)
    if box and max(map(area, box.values())) < MAIN:
        bad.append(f"no main picture: the largest one ({first(max(box, key=lambda k: area(box[k])))}) takes {max(map(area, box.values())):.0%} of the page, make it larger (at least {MAIN:.0%})")
    P = r["panels"]
    full = set()
    for b in [S.all[i]["page_mm"] for i in S.all if S.all[i]["page_mm"]] + r["drawn"]:
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        own = [p for p in P if p["at"][0] <= x + 2 and p["at"][1] >= y - 2]
        if own:
            full.add(max(own, key=lambda p: (p["at"][0], -p["at"][1]))["letter"])
    bad += [f"panel {p['letter']} has no drawing in it, only words: put them in the caption" for p in P if p["letter"] not in full]


def check(path, says=None):
    """says = what the study gives: {"bead": 12} a count, {"eaten": "rabbit -> fox"} what an arrow with these words must join."""
    r = json.load(open(path, encoding="utf8"))
    S, bad, obj = Seen(r["index"], r), [], {g["name"]: g for g in r["objects"]}
    counts = {k: v for k, v in (says or {}).items() if isinstance(v, int)}
    if r["page_mm"][0] > 160 or r["page_mm"][1] > 100:
        bad.append(f"the page is {r['page_mm'][0]:g} x {r['page_mm'][1]:g} mm, more than 160 x 100")
    bad += [f"{g['name']} has the kind background, which only P.zoom may give" for g in r["objects"] if g["kind"] == "background" and g["name"] != "zoom background"]
    if r.get("unnamed_parts"):
        bad.append(f"{r['unnamed_parts']} parts of the scene have no name")
    for g in r["objects"]:
        lost = [i for i, e in enumerate(g["each"], 1) if e["visible"] < .25 and e["seen_mm2"] < 25 and not e["hidden_ok"]]
        if lost:
            by = sorted({b for i in lost for b in g["each"][i - 1]["covered_by"]})
            bad.append(f"hidden: {g['name']}" + (f" (no. {', '.join(map(str, lost[:8]))} of {g['count']})" if g["count"] > 1 else "") + (f", behind {', '.join(by)}" if by else ""))
        if any(e["on_page"] < .97 and not e["hidden_ok"] for e in g["each"]):
            bad.append(f"runs off the page: {g['name']}")
    text = " . ".join([r.get("caption", "")] + [w["text"] for w in r.get("words", [])])
    for name, g in obj.items():
        for n in sorted(set(said(text, name, obj) + ([counts[name]] if name in counts else []))):
            if n != g["count"]:
                bad.append(f"count: the text says {n} of {name}, the drawing has {g['count']}")
    for n in counts:
        if n not in obj:
            bad.append(f"the paper speaks of {n}, nothing in the drawing has that name")
    for g in r["objects"]:
        made = {e["made_of"] for e in g["each"]} - {None}
        for n in MATERIALS:
            if made and re.search(rf"\b{n}\b", g["name"].lower()) and n not in made:
                bad.append(f"{g['name']} is drawn as {', '.join(made)}")
    for q in r["leaders"]:
        to, end = tuple(q["to"]) if isinstance(q["to"], list) else q["to"], q["path"][-1]
        name = to if isinstance(to, str) else to[0]
        if not S.touches(S.own(to), end, .5):
            bad.append(f"label {q['text']!r} should point at {name_of(q['to'])}, but {(S.at(end) or ['nothing'])[0]} is seen there")
        other = [n for n in obj if n != name and n not in name and re.search(forms(n), q["text"].lower())]
        if other and not re.search(forms(name), q["text"].lower()):           # the word itself names another object
            bad.append(f"label {q['text']!r} names {other[0]}, but points at {name}")
        for n, mm in S.crossed(q["path"], S.layers(end, .3)).items():
            if mm > .8:
                bad.append(f"the leader of {q['text']!r} runs over {n}")
    text_ = text.lower()
    for l in r["lines"]:
        if l["dashed"] and not (l["name"] and l["name"].lower() in text_):
            over = S.crossed(l["path"], set())
            if sum(over.values()) > 2:
                bad.append(f"a dashed line runs over {max(over, key=over.get)} and no words say what it is: name it (line(..., name=words of the figure)) or leave it out")
    arrows(r, S, says, bad)
    sizes(r, S, bad)
    words(r, S, bad)
    pictures(r, S, bad)
    ln = [dict(text=q["text"], path=q["path"], leader=True) for q in r["leaders"]] + [dict(text=q["text"], path=q["path"]) for q in r["crossing"]] + [dict(text=f"arrow {quoted(a)}", path=a["path"][::5]) for a in r["arrows"] if a["kind"] != "load"]
    segs = [(i, np.array(l["path"][j]), np.array(l["path"][j + 1])) for i, l in enumerate(ln) for j in range(len(l["path"]) - 1)]
    cr = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    for k, (i, a, b) in enumerate(segs):
        for j, c, d in segs[k + 1:]:
            if i != j and cr(a, b, c) * cr(a, b, d) < 0 and cr(c, d, a) * cr(c, d, b) < 0:
                bad.append(("leaders cross: " if ln[i].get("leader") and ln[j].get("leader") else "lines cross: ") + f"{ln[i]['text']} / {ln[j]['text']}")
    return sorted(set(bad))


def taste(fault):
    """Faults that are sent back but never refuse a drawing."""
    return bool(re.search(r"pieces of words, more than|^no main picture|^the leader of .* runs over|^leaders cross", fault))


def reading(path):
    """What the picture says, in words: to be compared with the study."""
    r = json.load(open(path, encoding="utf8"))
    out = [f"arrow {quoted(a)}: {says_arrow(a)}" for a in r["arrows"]]
    out += [f"size {s['text']!r}: {s['what']}" + (f" of {name_of(s['of'])}" if s["of"] else "") + (f", drawn {s['drawn']:g} {s['unit']}" if s["drawn"] is not None else ", not to scale") for s in r["sizes"]]
    return [q + (f" ({out.count(q)} times)" if out.count(q) > 1 else "") for q in dict.fromkeys(out)]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for path in sys.argv[1:]:
        b = check(path)
        print(path, "OK" if not b else "\n  " + "\n  ".join(b))
