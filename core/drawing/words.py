"""The checks on the text of a scene file: that its WORDS are quotes of the study, that each number stands in its own quote,
and that its CAPTION says only what may be said. No model, no Blender."""
import re
import unicodedata
ONLY = "only for the drawing"
COINED = ": a name that only this study uses; the picture carries instead: \""          # the line of the build note for it (core/setup_schematic_note.py)
UP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ", "0123456789+-=()n")
LOW = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎", "0123456789+-=()")
_TO20 = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
COUNT = {w: float(i) for i, w in enumerate(_TO20)} | {f"twenty-{w}": 21.0 + i for i, w in enumerate(_TO20[1:10])} | {"thirty": 30.0}
COUNT_WORDS = "|".join(sorted(COUNT, key=len, reverse=True))          # the longest first: twenty-four is not twenty


def flat(s):
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ]+", lambda m: "^{" + m[0].translate(UP) + "}", str(s))
    s = re.sub(r"[₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎]+", lambda m: "_{" + m[0].translate(LOW) + "}", s)
    return re.sub(r"[‐‑‒–—―−﹣-]", "-", unicodedata.normalize("NFKC", s))


def same(s):
    """One form for comparing."""
    return " ".join(re.sub(r"[*$_^{}\\]", "", flat(s).lower()).split())


def pieces(words):
    return [q for q in (same(k).strip(" .,;:\"'") for k in re.split(r"\s*(?:\.\.\.|…)\s*", str(words))) if q]


def found(words, facts):
    """Every piece stands in the facts, whole words only."""
    F = same(facts)                                      # a reader joins several quotes in many ways: each piece is looked up by itself
    P = [q for q in (same(k).strip(" .,;:\"'()[]") for k in re.split(r"[\[(]?\s*(?:\.\.\.|…)\s*[\])]?|[\"'“”]\s*(?:and|or|,|;|/|\+)?\s*[\"'“”]|\s[/;|]\s", str(words))) if q]
    return bool(P) and all(re.search(rf"(?<!\w){re.escape(q)}(?!\w)", F) for q in P)


def with_note(note):
    """The words of the build note (its text) as a quote may use them: without its calculations, and with no number, so that a number on the page always comes from the text of the study."""
    L = [re.sub(r"\s*\[(?:text|field|calculated)\b.*\]\s*$", "", q) for q in note.splitlines()]
    return "\n" + "\n".join(re.sub(r"\d[\d.,]*", "#", re.sub(r"^\d+\.\s*", "", q)) for q in L if q and not q.startswith("#") and "The text says \"" not in q) if note else ""


def coined(rec, note):
    """Names that only this study uses, standing on the page without all of the plain words that the build note (its text) gives for them: nobody outside the study knows them, or they mean something else in the field."""
    def core(s):
        return {re.sub(r"(?<=\w\w\w)(es|s|ed)$", "", w) for w in re.findall(r"[^\W_]{3,}", same(s))} - {"the", "and", "for", "with", "its", "are", "when", "that", "this"}
    out = []
    for code, plain in re.findall(rf"^\d+\.\s*(.+?){re.escape(COINED)}([^\"]+)\"", note, re.M):
        for w in rec["words"]:
            if re.search(rf"(?<!\w){re.escape(same(code))}(?!\w)", same(w["text"])) and not core(plain) <= core(w["text"]):
                out.append(f"'{' '.join(w['text'].split())}': '{code}' is a name that only this study uses, no reader knows it. Say what it is instead: {plain}")
    return out


def sketches(rec):
    """A curve beside two axes looks like a result. FI did not calculate it, so words near it say that it is a sketch."""
    def level(p):                                        # every piece runs along the page's width or height
        return all(abs(a[0] - b[0]) < .2 or abs(a[1] - b[1]) < .2 for a, b in zip(p, p[1:]))

    def box(p):
        return [min(q[0] for q in p), min(q[1] for q in p), max(q[0] for q in p), max(q[1] for q in p)]

    L = [(l, l["path"]) for l in rec["lines"] if l["name"]]
    two = [p for _, p in L if len(p) == 2 and level(p)]
    axes = [box(p) for _, p in L if level(p) and len(p) > 2] + [
        box(p + q) for p in two for q in two if abs(p[0][1] - p[1][1]) < .2 and abs(q[0][0] - q[1][0]) < .2
        and min(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a in p for b in q) < 1.5]
    for a in axes:
        if min(a[2] - a[0], a[3] - a[1]) < 8:
            continue
        near = [l["name"] for l, p in L if len(p) > 3 and not level(p) and (b := box(p)) and b[0] > a[0] - 2 and b[1] > a[1] - 2 and b[2] < a[2] + 2 and b[3] < a[3] + 2 and min(b[2] - b[0], b[3] - b[1]) > 3]
        if near and not any(re.search(r"sketch|schematic", w["text"], re.I) and w["box"][0] < a[2] + 25 and w["box"][2] > a[0] - 25 and w["box"][1] < a[3] + 15 and w["box"][3] > a[1] - 15 for w in rec["words"]):
            return [f"The curve '{near[0]}' beside its axes looks like a result of the study. Say in its title that it is a sketch."]
    return []


def about_scale(rec):
    """Words of the one who drew about the scale: FI measures the drawing and writes that line itself, and only a scale bar has its length as words."""
    bars = {s["text"] for s in rec["sizes"] if s["what"] == "scale bar"}
    return [f"{w['text']!r} speaks about the scale: take it out, FI measures the drawing and writes that line itself"
            for w in rec["words"] if re.search(r"\bscale\b|\bnot to size\b", w["text"], re.I) and w["text"] not in bars]


def quoted(words, facts, parts=()):
    """Why the words are no quote of the facts, or None."""
    P, F = pieces(words), same(facts)
    if not P:
        return "there is no quote"
    n, blanks = sum(len(q.split()) for q in P), " " in F
    if len(P) > 2:
        return "more than two pieces"
    if blanks and not 2 <= n <= 40 and not (n == 1 and (re.search(r"\d", P[0]) or P[0] in {same(q) for q in parts})):
        return "one word is no quote: copy more of the sentence" if n < 2 else "longer than 40 words"
    if not blanks and not 4 <= sum(map(len, P)) <= 80:
        return "between 4 and 80 characters"
    at = 0
    for q in P:
        m = re.compile(rf"(?<!\w){re.escape(q)}(?!\w)").search(F, at)
        if not m:
            return f"these words are not in the text{' in this order' if re.search(re.escape(q), F) else ''}: \"{q}\""
        at = m.end()
    return None


def numbers(s, said=False):
    """The numbers in a text, before its markup is taken out; not the digits of a symbol or a unit.  said: also twelve, two ..."""
    s = flat(s)
    s = re.sub(r"(\d(?:[\d,.]*\d)?)\s*[x×·]\s*10\s*\^?\s*\{?([+-]?\d+)\}?", r"\1e\2", s)
    s = re.sub(r"(?<![\w.])10\s*\^\s*\{?([+-]?\d+)\}?", r"1e\1", s)
    s = re.sub(r"_\{[^}]*\}|_\w+|\^\{[^}]*\}|\^[+-]?\w+", "", s.replace("*", ""))
    out = []
    for m in re.finditer(r"(?<![\w.])(-?)(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)([eE][+-]?\d+)?(?:\s*/\s*(\d+(?:\.\d+)?)(?![\d.]))?(?!\d)", s):
        if m[2] == "1" and not m[3] and not m[4] and re.match(r"\s*/\s*[^\W\d]", s[m.end():]):          # 1/day is a unit
            continue
        v = float(m[2].replace(",", "") + (m[3] or "")) / (float(m[4]) if m[4] and float(m[4]) else 1)
        out.append(-v if m[1] and not re.search(r"\d\s*$", s[:m.start()]) else v)
    if said:
        out += [COUNT[w] for w in re.findall(rf"(?<![a-z])(?:{COUNT_WORDS})(?![a-z])", s.lower())]
    return out


def base(name, copies):
    return copies.get(name, name)


def of(q):
    """The object's name of an end, a target: "bead", ["bead", 3]."""
    return None if q is None else q if isinstance(q, str) else q[0]


def copies(rec):
    return {g["name"]: g["each"][0]["copy_of"] for g in rec["objects"] if g["each"][0].get("copy_of")}


def drawn_only(rec, words):
    """Names of the things that only help the drawing, with their copies and the upper face of a liquid."""
    c = copies(rec)
    own = {same(k) for k, v in words.items() if same(v) == ONLY}
    return {g["name"] for g in rec["objects"] if same(entry_name(base(g["name"], c), g)) in own}


def entry_name(name, g):
    return name.removesuffix(" surface") if g["kind"] == "surface" and name.endswith(" surface") else name


def check_words(rec, words, facts, parts=()):
    """Everything on the page that needs words of the study has them; every fault refuses."""
    if not isinstance(words, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in words.items()):
        return ["WORDS must be a dictionary of texts: what stands on the page -> the words of the study"]
    bad, W, c = [], {same(k): v for k, v in words.items()}, copies(rec)
    G = [g for g in rec["objects"] if g["name"] != "zoom background"]
    names = {same(entry_name(base(g["name"], c), g)): entry_name(base(g["name"], c), g) for g in G}
    only = {k for k in names if same(W.get(k, "")) == ONLY}
    names_all = {same(g["name"]): same(entry_name(base(g["name"], c), g)) for g in G}

    def look(shown, raw, what, tol=1e-6):
        keys = [k for k in (same(shown), same(raw or "")) if k]
        k = next((k for k in keys if k in W), None)
        if k is None:
            return bad.append(f"WORDS has no entry for the {what} {shown!r}")
        if same(W[k]) == ONLY:
            return bad.append(f"the {what} {shown!r} cannot be \"{ONLY}\": it needs words of the study, or it goes")
        why = quoted(W[k], facts, parts)
        if why:
            return bad.append(f"WORDS of the {what} {shown!r}: {why}")
        have = numbers(W[k], True)
        for v in numbers(raw if raw and "{}" not in raw else shown):
            if not any(abs(v - h) <= tol * max(abs(v), abs(h)) or abs(v - h) < 1e-15 for h in have):
                bad.append(f"the number {v:g} in {shown!r} does not stand in the words given for it: \"{W[k]}\"")
    for k, n in names.items():
        if k not in W:
            bad.append(f"WORDS has no entry for the thing {n!r}")
        elif k not in only:
            why = quoted(W[k], facts, parts)
            if why:
                bad.append(f"WORDS of the thing {n!r}: {why}")
    if len(only) > 2:
        bad.append(f"{len(only)} things are \"{ONLY}\", at most two may be: {', '.join(sorted(names[k] for k in only))}")
    helps = lambda q: q is not None and names_all.get(same(of(q))) in only
    for l in rec["leaders"]:
        if helps(l["to"]):
            bad.append(f"{of(l['to'])!r} is \"{ONLY}\" and has the name {l['text']!r} on the page: take the name away, or give the words of the study")
    for a in rec["arrows"]:
        for e in (a["start_on"], a["end_on"], a.get("about")):
            if helps(e):
                bad.append(f"{of(e)!r} is \"{ONLY}\" and has an arrow: nothing may act on it or come from it")
        if a["text"]:
            look(a["text"], a["raw"], "arrow")
    ends = lambda a: (a["kind"], base(of(a["start_on"]), c), base(of(a["end_on"]), c))
    named = {ends(a) for a in rec["arrows"] if a["text"]}
    for a in rec["arrows"]:
        if not a["text"] and a["kind"] not in ("step", "turning") and ends(a) not in named:
            bad.append(f"an arrow ({a['kind']}, {' to '.join(q for q in map(of, (a['start_on'], a['end_on'])) if q)}) has no words, and no arrow of the same kind with the same ends has any")
    for s in rec["sizes"]:
        if helps(s["of"]) or helps(s.get("to") if not isinstance(s.get("to"), (int, float)) else None):
            bad.append(f"{of(s['of'])!r} is \"{ONLY}\" and has a size on it")
        if s["text"]:
            look(s["text"], s["raw"], "size", .005 if "{}" in (s["raw"] or "") else 1e-6)
        else:
            bad.append("a size line has no words")
    for l in rec["lines"]:
        if l.get("own"):
            look(l["name"], None, "line")
    for w in rec["words"]:
        src = w["src"][0] if isinstance(w["src"], list) else w["src"]
        if src in ("arrow", "size", "axes", "unknown") or w["role"] == "mark":
            continue
        if src == "title":
            if re.search(r"\d", w["text"].split(" ", 1)[-1]):
                bad.append(f"the panel title {w['text']!r} holds a digit")
        elif same(w["text"]) in names_all:
            if names_all[same(w["text"])] in only:
                bad.append(f"{w['text']!r} is \"{ONLY}\" and its name stands on the page")
        else:
            look(w["text"], w["raw"], "words")
    return list(dict.fromkeys(bad))


def check_caption(cap):
    if not isinstance(cap, str) or not cap.strip():
        return ["CAPTION is missing"]
    n = len([q for q in re.split(r"(?<=[.!?])\s+(?=\S)", cap.strip()) if q])
    return ([f"CAPTION has {n} sentences, at most two are allowed"] if n > 2 else []) + ([f"CAPTION holds a digit: {cap!r}"] if re.search(r"\d", cap) else [])
