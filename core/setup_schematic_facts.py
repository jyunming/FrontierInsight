"""The text of one study that the drawing of the studied object is made from and read against (``facts_text``).

Made by code alone from what FI holds once the plan is settled, never from a result, an analysis or the paper:

- the question: ``config.yaml`` ``topic``, or ``question`` of ``inputs/commission.json``;
- the person's own words: the CONTEXT and SCOPE of that topic, or the commission's ``scope``;
- the plan: the design block of ``plan.md`` (``variables.controls`` and ``method``);
- the protocol (``needs/FROZEN_PROTOCOL.json``, or the plan's before it is frozen): ``system``, ``model``, ``labels``, ``grid``, ``optimisation``,
  ``constants``, ``simplifications`` (S1), ``sub_studies`` and ``topic_map`` (S2).

Left out by rule, for every study alike (why in brackets):

- R1 code names, file names, citations, formulas, LaTeX signs [a reader of a picture knows none of them]
- R2 sentences on computing, statistics, checks, reporting [they say how the number is made, not what the thing is]
- R3 expected outcomes, the hypothesis, every reported quantity [a set-up picture shows no result]
- R4 tolerances, thresholds, numerical settings held at one value [no property of the thing]
- R5 factors that only scale another setting [a sensitivity test, no property of the thing]
- R6 the sentences after the limit of words, the plan's method first [one text that is read in one go]
- R7 the topic's GOALS and CONSTRAINTS; the bullets of its SCOPE come last, while there is room [orders to the author]
- R8 a sentence of the plan's method that holds a formula or a code name; a sentence that points back to one left out
  [half of such a sentence can say something untrue]. In the person's own words a formula is cut out and the sentence
  kept; where the sentence needs it, "[formula]" stands there.

Taken over and left out by rule too:

- S1 from the plan's list of simplifications, the parts of its reasons (``because``) that say what is part of what, what is
  joined to what or where a thing lies; never what was replaced, never an effect; they do not count to the limit of words
- S2 a varied setting that the plan itself calls a check is left out: the plan's list of what is varied names it so, or every
  part of the study that varies it is named so; never one that the plan ties to something the question asks
- S3 a setting whose values are names (also code names, "level2") is shown with these names, written apart, and with the plan's own
  bracket behind it ("drive (belt / gear)"); what the plan says of a name that the text does not explain follows at the end, word
  for word.

A setting whose name is only code is shown when its words are words of the study's own prose, else it is left out.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

WORDS_PERSON, WORDS_TOTAL, MAX_ROWS = 170, 330, 30

# ------------------------------------------------------------------------------------------------ what is no fact (R2, R3)
_COMPUTING = r"""python|numpy|scipy|numba|matplotlib|networkx|librar\w+|script\w*|code|codes|coded|solver\w*|solve|solved|solves|solving|
integrat\w+|runge|rk4|quadrature|brentq|newton|spline\w*|interpolat\w+|trapezoid(?:al)?\ (?:rule|integration)|simpson|eigen\w+|fft|chebyshev|collocation|spectral|
dealias\w+|imex|cfl|time[- ]step\w*|step\ size|finite[- ]difference|finite[- ]element|algorithm\w*|optimi[sz]er|optimi[sz]ation|
numerical\w*|implement\w*|vectori[sz]ed|sparse|discreti[sz]\w+|truncat\w+\ (?:error|check)|converge\w*|refine\w*|refinement|resolution|
monte\ carlo|settings|simulat\w+|sampl\w+|seed\w*|random\ number\w*|draws?|iterat\w+|restart\w*|search\w*|scan|loop|cpu|runtime|workstation|hours?|
closed[- ]form|reference\ value|benchmark\w*|reproduc\w+|validat\w+|verif\w+|cross[- ]check\w*|check|checks|checked|probe|skill\w*|independent\ methods?|
reduced\ model|root[- ]finding|least[- ]squares|equations?|evaluat\w+|sub-stud\w+|timing|normali[sz]\w+|baseline|objective|
candidate\w*|within\ [\d.]+(?:e-?\d+)?|per\ evaluation|phase\ diagram|sums?|full\ steps?|step\ counts?|per\ step|
transient|method\ \d|finite-size|settling|sensitivity|coefficient\ (?:sets?|reference)|order\ count|window|
initial[- ]noise|spectra|lattice"""
_STATISTICS = r"""bootstrap\w*|confidence|interval\w*|standard\ error|uncertaint\w+|error\ bars?|statistic\w*|regress\w+|replicat\w+|
student|wilson|variance|p-?values?|half-?width|errors?|accurac\w+|estimat\w+|tolerance\w*|threshold\ cut|averag\w+|runs?|fitted|fit"""
_REPORTING = r"""figures?|plots?|plotted|panels?|paper|report\w*|cite\w*|sources?\ (?:actually|you)|literature|published|table|listed|stated|state\ plainly|
say|says|review|study'?s?|stud(?:y|ies)|topic|user|commission|named|deliverable\w*|compare|compared|comparison\w*"""
_EXPECTED = r"""expect\w*|should|must|hypothes\w+|predict\w*|unconfirmed|from\ memory|assumption|claim\w*|agree\w*|known|theory|new\ results?|reference|bar"""


def _rx(words: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w-])(?:" + re.sub(r"\n", "", words) + r")(?![\w-])", re.I)


_NO_FACT = [_rx(w) for w in (_COMPUTING, _STATISTICS, _REPORTING, _EXPECTED)]
_COMPUTING_PART = _rx(_COMPUTING + r"""|model|method|detector|classifier|detection|approximation|integrator|fit|fitted|store|protocol|measure\w*""")
_BOOKKEEPING_ROW = _rx(r"""study\ part|part\ of\ the\ study""")
_NUMERICS_ROW = _rx(r"""steps?|grid|spacing|mesh|resolution|seeds?|samples?|settling|integration|iterations?|tolerance|runs|order|part""")
_SCALE_ROW = _rx(r"""scale|scale\ factor|multiplier""")

# ------------------------------------------------------------------------------------------------- signs and names (R1)
_TEX = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "µ",
        "nu": "ν", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω", "pi": "π", "Gamma": "Γ", "Delta": "Δ", "Omega": "Ω",
        "times": "x", "cdot": " ", "langle": "<", "rangle": ">", "circ": "°", "log": "log", "ln": "ln", "sqrt": "sqrt"}
_IDENT = re.compile(r"(?<![\w.])(?:[A-Za-z]\w{2,}_\w+|[A-Za-z]\w*_\w*_\w+|[a-z]{3,}[A-Z]\w*|[a-z]{2,}\.[a-z]\w+)(?![\w])")
_CITE = re.compile(r"\s*\[(?:W?\d+)(?:\s*[,-]\s*W?\d+)*\]")
_MATH = re.compile(r"[=^|]|<=|>=|(?<=\s)[*<>](?=\s)|\w[*]\w|\bsin\(|\bcos\(|\bexp\(|\bln\(|\bsqrt\(|\blog\(|\berfc\(")
_PLAIN_EQ = re.compile(  # a plain value, "x = 9.15" or "g = 9.8 m/s"; not the start of a longer formula
    r"(?<![\w(])[A-Za-zα-ωΑ-Ω]{1,6}\d?(?:_\w{1,4})?\s*[=<>]\s*(?:[-−]?\d[\d.,e-]*(?:\s*(?:,|and|or|to)\s*(?=\d)\d[\d.]*)*"
    r"|[A-Z](?=\s*(?:$|[,;:)]|\.(?:\s|$)|and\b)))(?![\d.]*\d|[*^+(|/]|\s+[-+*/^]\s|\s*(?:pi\b|log|ln\b|exp|sqrt)"
    r"|\s+(?![A-Za-zµ]{1,4}/[A-Za-zµ]{1,4}[²³\d]?\b)\w{1,5}\s*[-+*/^=(_])")
_UNITS = {"m": "m", "cm": "cm", "mm": "mm", "um": "µm", "nm": "nm", "km": "km", "kg": "kg", "g": "g", "s": "s", "ns": "ns", "ps": "ps",
          "us": "µs", "K": "K", "C": "C", "V": "V", "mV": "mV", "A": "A", "mA": "mA", "W": "W", "mW": "mW", "Hz": "Hz", "kHz": "kHz", "GHz": "GHz",
          "Pa": "Pa", "kPa": "kPa", "MPa": "MPa", "GPa": "GPa", "N": "N", "J": "J", "deg": "degrees", "pct": "%", "rads": "rad/s", "ohm": "ohm"}


_UP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
_GREEK = {k.lower(): v for k, v in _TEX.items() if len(v) == 1 and v.isalpha()} | {"delta": "Δ"}
_QUANTITY = set("""angle area density depth diameter distance energy field flow force frequency gap height humidity length level
load mass fraction half number pitch power pressure radius rate size slope speed spin temperature thickness velocity voltage volume wavelength
weight width typical inner outer upper lower top bottom left right""".split())
_BOUNDARY = {"wall": "solid", "periodic": "repeats itself", "symmetry": "mirror plane"}


def _clean(text: Any) -> str:
    """Text without LaTeX signs, in one line."""
    t = re.sub(r"\\(?:mathrm|text|rm)\{([^}]*)\}", r"\1", str(text))
    t = re.sub(r"\\([A-Za-z]+)", lambda m: _TEX.get(m.group(1), m.group(1)), t)
    t = re.sub(r"_\{([^}]*)\}", r"_\1", t).replace("$", "").replace("{", "").replace("}", "").replace("\\", "")
    t = re.sub(r"(?<=[a-zµ])\^-?\d\b", lambda m: m.group(0)[1:].translate(_UP), t.replace("**", "^"))  # cm^3 is cm³
    return " ".join(t.split())


def _num(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int) and abs(v) >= 10000:
        return f"{v:,}"
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---------------------------------------------------------------------------------------------------------- the sources
def plan_of(folder: Path, protocol: dict[str, Any] | None = None) -> dict[str, Any]:
    """What FI holds of the study once its plan is settled: ``topic``, ``order`` (the commission), ``design``, ``protocol``."""
    def text(path: str) -> str:
        return (folder / path).read_text(encoding="utf-8") if (folder / path).is_file() else ""

    config = yaml.safe_load(text("config.yaml")) or {}
    order = yaml.safe_load(text("inputs/commission.json")) or {}
    plan = text("plan.md")
    block = re.search(r"(?ms)^## The design \(used as written\)\n.*?```yaml\n(.*?)^```", plan)
    design = (yaml.safe_load(block.group(1)) or {}) if block else {}
    if protocol is None:
        protocol = json.loads((folder / "needs" / "FROZEN_PROTOCOL.json").read_text(encoding="utf-8"))["protocol"]
    return {"topic": str(config.get("topic") or ""), "order": order, "design": design, "protocol": protocol}


def _sections(topic: str) -> dict[str, str]:
    """A topic written in headed blocks ("CONTEXT. ..."), by heading; the words before any heading are ``TOPIC``."""
    out, head = {"TOPIC": ""}, "TOPIC"
    for line in topic.splitlines():
        m = re.match(r"([A-Z][A-Z ]{3,})[.:](?:\s+|$)(.*)", line)
        if m:
            head, line = m.group(1).strip(), m.group(2)
        out[head] = out.get(head, "") + "\n" + line
    return out


def _sentences(text: str) -> list[str]:
    out = []
    for block in re.split(r"\n\s*(?:\n|[-*]\s+|\(\d+\)\s*)|^\s*[-*]\s+", text):
        block = " ".join(block.split())
        out += re.split(r"(?<=[.?!])\s+(?=[A-Z(])(?<!e\.g\. )(?<!i\.e\. )(?<!al\. )", block)
    return [s.strip() for s in out if s.strip()]


# --------------------------------------------------------------------------------------------------------- the sentences
def _bare(text: str) -> str:
    """The text without citations and without the brackets that hold a formula, a code name or a citation."""
    text = re.sub(r",?\s+(?:from|see|in|by)(?=\s*(?:[),;.]|$))", "", _CITE.sub("", text)) if _CITE.search(text) else text
    return re.sub(r"(?:^|\s+)\(([^()]*(?:\([^()]*\)[^()]*)*)\)",
                  lambda m: "" if _IDENT.search(m.group(1)) or _MATH.search(_PLAIN_EQ.sub("", m.group(1)))
                  or any(r.search(m.group(1)) for r in _NO_FACT) else m.group(0), text)


def _mathy(token: str) -> bool:
    """Whether a word of a sentence is a piece of a formula: a sign, a number, a one-letter name, a Greek or function name."""
    w = token.strip(",;:.")
    return (not re.search(r"[A-Za-zµ]{3,}", re.sub(r"(?:rho|tau|theta|omega|alpha|beta|gamma|kappa|lambda|sigma|phi|psi|epsilon|eps|exp|sin|cos|log|"
                                                   r"sqrt|erfc|tan|conj|delta|Delta|mean)(?![a-z])|_\w+", "", w))
            and (w if len(w) == 1 else w.lower()) not in ("a", "at", "of", "in", "is", "to", "by", "or", "as", "if", "on", "it", "we", "no", "an", "so", "do", "be"))


def _cut_formulas(text: str) -> str:
    """The text with each formula cut out ("drag F = k v^2 opposite to the motion" is "drag opposite to the motion"); a plain
    value ("x = 9.15") stays. ``""`` when a formula stands where the sentence needs it ("the force is F = ...")."""
    kept = {}
    text = _PLAIN_EQ.sub(lambda m: kept.setdefault(f"PLAINVALUE{'abcdefghij'[len(kept) % 10]}", m.group(0)) and list(kept)[-1], text)
    words, i = text.split(), 0
    while i < len(words):
        if re.search(r"[=^|]|[A-Za-z0-9)]\*[A-Za-z(]|\b(?:sqrt|exp|ln|log|sin|cos|erfc)\(|\d/\(", words[i]) or words[i] in ("*", "<", ">", "<=", ">="):
            a = b = i
            while a and _mathy(words[a - 1]) and not words[a - 1].endswith((",", ";", ":")):
                a -= 1
            while b + 1 < len(words) and _mathy(words[b + 1]) and not words[b].endswith((",", ";", ":", ".")):
                b += 1
            before = words[a - 1].lower() if a else ""
            if not before:
                return ""
            if before in _NEEDS:
                end = re.search(r"[,;:.]$", words[b])
                words[a:b + 1] = ["[formula]" + (end.group(0) if end else "")]
                i = a + 1
                continue
            end = re.search(r"[,;:.]$", words[b])
            words[a - 1] += end.group(0) if end and not words[a - 1].endswith((",", ";", ":")) else ""
            del words[a:b + 1]
            i = a
        else:
            i += 1
    out = " ".join(words)
    for k, v in kept.items():
        out = out.replace(k, v)
    return re.sub(r",(?:\s*,)+", ",", out)


_NEEDS = set("""is are was be by of as has have gives give giving for from with if at that to than where when and or the a an in on
between over under form obeys follows equals equal becomes reads near about approximately order""".split())


def _named(text: str, names: dict[str, str]) -> str:
    """Code names of the plan in a sentence as its reader's names, Greek ones as letters ("alpha_beta" is "αβ")."""
    def one(m: re.Match[str]) -> str:
        word = m.group(0)
        if all(w.lower() in _GREEK for w in word.split("_")):
            return "".join(_GREEK[w.lower()] for w in word.split("_"))
        return names.get(word, word)
    return re.sub(r"(?<![\w.])[A-Za-z]\w*_\w+", one, text)


def _reader_names(protocol: dict[str, Any]) -> dict[str, str]:
    labels = protocol.get("labels") if isinstance(protocol.get("labels"), dict) else {}
    out = {}
    for key, label in labels.items():
        short = " ".join(re.sub(r"\([^()]*\)", "", re.sub(r"\$[^$]*\$", "", str(label))).split())
        if short and "_" in key:
            out[key] = short if re.match(r"[A-Z]{2}|\S+-", short) else short[0].lower() + short[1:]
    return out


def _is_fact(text: str) -> bool:
    return not (any(r.search(text) for r in _NO_FACT) or _IDENT.search(text) or _MATH.search(_PLAIN_EQ.sub("", text))
                or re.search(r"\.(?:png|csv|json|py|md)\b", text))


_ORDER = re.compile(r"(?:Repeat|Express|Report|Show|State|Give|Plot|Find|Compare|Use|Run|Solve|Measure|Compute|Keep|Implement|Fit)\b")


_BACK = re.compile(r"(?:It|They|This|These|Its|Their|Such|Both|Each of)\b")


def _whole(text: str) -> bool:
    """Whether nothing of a sentence was lost: its brackets close, no sign of a formula stands alone, its end is no open word."""
    words = text.split()
    return (len([w for w in words if "[formula]" not in w]) >= 5 and text.count("[formula]") <= 1
            and all(text.count(a) == text.count(b) for a, b in ("()", "[]")) and not re.search(r"[{}]|\s[,.;)]|\(\s|\.,|\beq\b", text)
            and words[-1].lower().strip(".") not in _NEEDS - {"has", "have", "form", "order", "equal"})


def _facts(text: str, seen: set[str], names: dict[str, str] | None = None, strict: bool = False) -> list[str]:
    """The sentences of ``text`` that say what the thing is, what acts on it and what is varied; a sentence made of parts
    joined by ";" is judged part by part. ``strict`` (the plan's method): a part with a formula or a code name goes whole."""
    out, before = [], False
    for sentence in _sentences(_clean_lines(text)):
        sentence = re.sub(r"^(?:\(?\d+\)|\(?[a-z]\))\s*", "", sentence)
        pointed, before = before, False
        if _ORDER.match(sentence) or (_BACK.match(sentence) and not pointed):
            continue
        parts = []
        for p in re.split(r";\s+(?![^()]*\))", sentence):
            bare = _bare(_named(p, names or {})).strip(" .")
            cut = _cut_formulas(bare).strip(" .,")
            parts.append("" if strict and (cut != " ".join(bare.split()) or re.search(r"\w_\w", bare)) else cut)
        good = [bool(p) and _whole(p) and _is_fact(p.replace("[formula]", "")) for p in parts]
        keep = [p for i, p in enumerate(parts) if good[i] and not (i and not good[i - 1] and re.match(r"(?:and|or|but|so)\b", p))]
        if keep and keep[0] != parts[0] and re.match(r"[^.;]{2,40}:\s", sentence):  # the heading of the list is gone
            keep = []
        before = bool(keep)
        lines = ["; ".join(keep)] if sum(len(p.split()) for p in keep) <= 40 else keep
        for line in lines:
            if line and line.lower() not in seen:
                seen.add(line.lower())
                out.append(line[0].upper() + line[1:] + ("" if line.endswith(("?", "!")) else "."))
    return out


def _clean_lines(text: str) -> str:
    return "\n".join(_clean(x) if x.strip() else "" if not x else x for x in text.splitlines()) if "$" in text or "\\" in text else text


def _system(system: Any) -> list[str]:
    """The parts of the studied system and what passes between them, as the plan names them; a part that is a piece of the
    computation is left out with its links."""
    if not isinstance(system, dict):
        return []
    parts = {str(p["id"]): p for p in system.get("parts") or [] if not _COMPUTING_PART.search(str(p.get("name")))}
    if not parts:
        return []
    name = {k: _clean(p["name"]) for k, p in parts.items()}
    low = {k: (v if re.match(r"[A-Z]{2}|\w-", v) else v[0].lower() + v[1:]) for k, v in name.items()}
    edge = {k for k, p in parts.items() if p.get("boundary")}
    out = ["The parts of the system are: " + "; ".join(low[k] for k in parts) + "."]
    if kinds := [f"{low[k]} ({_BOUNDARY.get(parts[k]['boundary'], parts[k]['boundary'])})" for k in parts
                 if k in edge and parts[k]["boundary"] not in low[k]]:
        out.append("Of these, the boundaries are: " + "; ".join(kinds) + ".")
    plain = {k: re.sub(r"\s*\([^()]*\)", "", v) for k, v in low.items()}
    links = [f"{plain[str(x['from'])]} to {plain[str(x['to'])]}: {_clean(x['what'])}" for x in system.get("links") or []
             if str(x.get("from")) in parts and str(x.get("to")) in parts and x.get("what")]
    if links:
        out.append("What passes between them: " + "; ".join(links) + ".")
    way = system.get("direction")
    if isinstance(way, dict) and way.get("what"):
        out.append(f"The {_clean(way['what'])} points {way['points']}.")
    return out


def _model(protocol: dict[str, Any], names: dict[str, str]) -> list[str]:
    model = protocol.get("model") if isinstance(protocol.get("model"), dict) else {}
    first = re.sub(r",?\s+(?:and\s+)?(?:solved|integrated|simulated|computed|evaluated|compared|fitted)\b.*?(?=\.\s|\.?$)", "",
                   _clean(model.get("summary") or ""))
    out = _facts(first, set(), names)
    kept = [t for a in model.get("assumptions") or [] if (t := _bare(_named(_clean(a), names)).strip(" .")) and _is_fact(t)]
    return [*out, *(["It is assumed: " + "; ".join(kept) + "."] if kept else [])]


# ------------------------------------------------------------------------ what is part of, joined to or lies by what (S1)
_SPOT = r"(?:top|bottom|cent(?:er|re)|middle|edge|edges|end|ends|side|sides|left|right|surface|tip|base|root|inlet|outlet|wall|walls|corner|corners|front|back)"
_JOINT = r"(?:node|edge|side|face|wall|corner|vertex|boundary|border|end|axis|plane|cent(?:er|re)|link|electrode|surface|point)s?"
_FEW = r"(?:at\ most\ |exactly\ |only\ |just\ )?(?:a|an|one|two|three|four|no|the|its|their|each|both|\d+)"
_STRUCTURE = re.compile(r"""(?<![\w-])(?:
  (?:is|are|form|forms)\ (?:\w+\ )?(?:an?\ )?(?:part|parts|piece|pieces|member|members|layer|layers)\ of
 |belongs?\ to|(?:consists?|composed|made\ up|made|built\ up|built)\ of|(?:contains?|comprises?)\ """ + _FEW + r"""
 |(?:joined|connected|attached|linked|bonded|glued|clamped|hinged|fastened|anchored|pinned|mounted|tied|soldered|wired|welded)
    \ (?:directly\ |rigidly\ |only\ )?(?:to|with|by|through|together|(?:at|on|in|along|across)\ (?:the|its|their|each|both|one)\ (?:\w+\ )?""" + _JOINT + r""")
 |shares?\ """ + _FEW + r"""\ (?:common\ )?""" + _JOINT + r"""|touch(?:es)?|in\ contact\ with
 |(?:lies?|lands?|sits?|stands?(?!\ in\b)|rests?(?=\ (?:on|against|in)\b)|(?:is|are)\ (?:\w+ly\ )?(?:located|placed|positioned|cent(?:er|re)d|embedded|buried|enclosed|surrounded|immersed|stacked))
    \ (?:directly\ |just\ )?(?:in|inside|on|at|between|above|below|under|beneath|beside|behind|around|along|by|over|next\ to|within|outside|against|near|parallel|perpendicular)
 |(?:is|are)\ (?:directly\ |just\ )?(?:inside|beneath|underneath|on\ top\ of|beside|next\ to|adjacent\ to|between|above|below|under|behind|around|outside|parallel\ to|
    perpendicular\ to|(?:at|on)\ (?:the|its|each|both|one)\ """ + _SPOT + r""")
 )(?![\w-])(?!\s*(?:(?:the|a|an)\s+)?(?:about|around|roughly|~|±|[-+]?[\d(\[<>]))""", re.I | re.X)
_NO_THING = _rx(r"""sources?\ (?:give|state|define|read|name|report)\w*|retrieved|quot\w+|plan|planned|budget|cost|costs|affordable|feasible|infeasible|
metrics?|definitions?|defined|curves?|grids?|scope|range|ranges|values?|limits?|effects?|trials?|settings?|models?|methods?|families|family|class|
formula|rule|stand-in|would|could|might|may|can|cannot|assumed|ignored|neglected""")


def _joints(protocol: dict[str, Any], names: dict[str, str], told: list[str]) -> list[str]:
    """S1: what the plan's reasons for its simplifications say of the thing itself: parts, joints, places."""
    said = {w for line in told for w in re.findall(r"\w+", line.lower())}
    out: list[str] = []
    for item in protocol.get("simplifications") or []:
        because = str(item.get("because") or "") if isinstance(item, dict) else ""
        for sentence in _sentences(_clean(because)):
            for part in re.split(r";\s+(?![^()]*\))", sentence):
                part = _bare(_named(part, names)).strip(" .")
                words = set(re.findall(r"\w+", part.lower()))
                if (_STRUCTURE.search(part) and 4 <= len(part.split()) <= 40 and not _BACK.match(part) and not _ORDER.match(part)
                        and _is_fact(part) and not _NO_THING.search(part) and _cut_formulas(part).strip(" .,") == " ".join(part.split())
                        and len(words - said) > 0.3 * len(words)):
                    said |= words
                    out.append(part[0].upper() + part[1:] + ".")
    return out[:5]


def _controls(design: dict[str, Any], names: dict[str, str], told: list[str]) -> list[str]:
    items = (design.get("variables") or {}).get("controls") if isinstance(design.get("variables"), dict) else None
    said = {w for line in told for w in re.findall(r"\w+", line.lower())}
    kept = [t for a in items or [] if (t := _bare(_named(_clean(a), names)).strip(" .")) and _is_fact(t)]
    kept = [k for k in kept if len(set(re.findall(r"\w+", k.lower())) - said) > 0.3 * len(set(re.findall(r"\w+", k.lower())))]
    return ["The same in every case: " + "; ".join(kept) + "."] if kept else []


# ---------------------------------------------------------------------------------------------------------- the settings
def _label(protocol: dict[str, Any], key: str) -> str:
    labels = protocol.get("labels") if isinstance(protocol.get("labels"), dict) else {}
    return _clean(labels.get(key) or "")


def _name_of(key: str, prose: set[str], short: dict[str, str]) -> str:
    """A reader's name made from a code name whose every word is a word of the study's own prose, the unit from its end;
    ``""`` when one is not."""
    words = key.split("_")
    unit = ""
    if len(words) > 1 and words[-1] == "ms":
        unit = "m/s" if {"speed", "velocity"} & set(words) else "ms"
    elif len(words) > 1:
        unit = _UNITS.get(words[-1], "")
    words = [short.get(w, w) for w in (words[:-1] if unit else words)]
    if not all(w.replace(" ", "").isalpha() and len(w) >= 3 and all(x.lower() in prose | _QUANTITY for x in w.split()) for w in words):
        return ""
    if not {x.lower() for w in words for x in w.split()} & (_QUANTITY - {"typical", "half"}) or (len(words) < 2 and not unit):
        return ""
    return " ".join(words) + (f" ({unit})" if unit else "")


def _apart(name: str) -> str:
    """A code name as it is read: "level2" is "level 2", "plate_1p5mm" is "plate 1.5 mm"."""
    name = re.sub(r"(?<=\d)p(?=\d)", ".", name.replace("_", " "))
    name = re.sub(r"(?<=\d)(?=(?:" + "|".join(sorted(map(re.escape, _UNITS), key=len, reverse=True)) + r")\b)", " ", name)
    return re.sub(r"(?<![A-Za-z])([A-Za-z]{3,})(?=\d)", r"\1 ", name)


def _varied(src: dict[str, Any]) -> list[str]:
    """The plan's own list of what is varied."""
    variables = src["design"].get("variables")
    return [str(v) for v in (variables.get("independent") if isinstance(variables, dict) else None) or []]


def _bracket(src: dict[str, Any], key: str, label: str, shown: str) -> str:
    """S3: what the plan's own list of what is varied says in brackets behind this setting, when it says more than the names."""
    def words(t: str) -> set[str]:
        return set(re.findall(r"[a-z\d]+", re.sub(r"\([^()]*\)", "", t).lower()))

    for entry in _varied(src):
        m = re.match(r"([^(:]{2,60}?)\s*\((.+)\)[^()]*$", _clean(entry))
        if m and (words(m[1]) in (words(label), words(key.replace("_", " "))) or len(words(m[1])) > 1 and words(m[1]) <= words(label)):
            new = {w for w in re.findall(r"[A-Za-z]{3,}", m[2].lower())} - set(re.findall(r"[a-z]{2,}", shown.lower()))
            return f" ({m[2]})" if new and len(m[2]) <= 200 and not _CHECK.search(m[2]) else ""
    return ""


#: A Greek letter spelled out before an index ("rho_s"), and the number or letter of an item of a list.
_SPELLED = re.compile(r"(?<![A-Za-z_])(" + "|".join(k for k in _GREEK if len(k) > 1) + r")(?=_[a-z\d]{1,3}(?![a-z\d_]))", re.I)
_ITEM = r"\((?:[ivx]+|[a-z]|\d)\)\s+"


def _explained(src: dict[str, Any], told: str) -> list[str]:
    """S3: for each name among the values of a varied setting that the text does not explain, the first words of the plan that do."""
    p = src["protocol"]
    search = p.get("optimisation") if isinstance(p.get("optimisation"), dict) else {}
    grid = {**(search.get("grid") or {}), **(p.get("grid") or {})}
    aside, out, room = _side_checks(src, list(grid)), [], 130
    sources = [str(src["order"].get("scope") or ""), src["topic"], str(src["design"].get("method") or "")]
    parts = [q.strip(" .,") for s in sources for x in _sentences(_clean(s)) for q in re.split(rf";\s+|:\s+(?=\()|(?<=[,;:.])\s*{_ITEM}|^{_ITEM}", x)]
    for key, values in grid.items():
        meant = (p.get("value_meanings") or {}).get(key) or {}
        if key in aside or not _label(p, key) or not isinstance(values, list) or not 1 < len(values) <= 6:
            continue
        for v in values:
            name = _apart(v) if isinstance(v, str) else ""
            if not re.search(r"[A-Za-z]{2,}", name) or v in meant:
                continue
            rx = re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])", 0 if name.isupper() else re.I)
            if rx.search(told) or any(rx.search(q) for q in out):
                continue
            says = re.compile(rx.pattern + r"\s*(?:\(|[,:]|is\b|are\b|means?\b)", rx.flags)      # words that explain the name, not words that only use it
            hit = next((q for q in parts if says.search(q) and 5 <= len(q.split()) <= 45 and q.count("(") == q.count(")") and not _NO_FACT[3].search(q)
                        and not _IDENT.search(_SPELLED.sub("α", q)) and not re.search(r"\w\(|[*^|]", q)), "")
            hit = _bare(re.sub(rf"^{_ITEM}", "", _SPELLED.sub(lambda m: _GREEK[m[1].lower()], hit)))
            if hit and len(hit.split()) <= room:
                room -= len(hit.split())
                out.append(hit[0].upper() + hit[1:] + ".")
    return out


def _values(protocol: dict[str, Any], key: str, values: Any) -> str:
    """The values of a setting as a reader reads them."""
    values = values if isinstance(values, list) else [values]
    if all(_is_num(v) for v in values):
        return (", ".join(_num(v) for v in values) if len(values) <= 4
                else f"{_num(min(values))} to {_num(max(values))} ({len(values)} values)")
    meanings = (protocol.get("value_meanings") or {}).get(key) or {}
    out = []
    for v in values:
        name = str(v).replace("_", " ")
        if isinstance(meanings, dict) and v in meanings:
            said = _clean(meanings[v]).split(";")[0]
            name = said if name.lower() in said.lower() or len(name) > 12 else f"{name}: {said}"
        else:
            name = _apart(name)
        out.append(name)
    return ("; " if any("," in t or len(t) > 24 for t in out) else ", ").join(out)


_CHECK = re.compile(r"(?<![\w-])(?:checks?|sensitivity)(?![\w-])", re.I)


def _side_checks(src: dict[str, Any], keys: list[str]) -> set[str]:
    """S2: the settings of ``keys`` that the plan itself calls a check: its list of what is varied names them so ("X check: a
    and b", "a (check only)"), or every part of the study that varies them has such a name. Never one that answers a part of
    the question (``topic_map``)."""
    p = src["protocol"]
    search = p.get("optimisation") if isinstance(p.get("optimisation"), dict) else {}
    asked = {str(t.get("by")).split(":", 1)[-1] for t in p.get("topic_map") or [] if isinstance(t, dict)}
    parts = [x for x in [*(p.get("sub_studies") or []), *(search.get("sub_studies") or [])] if isinstance(x, dict)]
    named: list[set[str]] = []
    for entry in _varied(src):
        bracket = re.search(r"\(([^()]*)\)\s*$", entry)
        if re.match(r"[^:()]*(?<![\w-])checks?:\s", entry, re.I):
            named.append(set(re.findall(r"[a-z\d]+", entry.lower())))
        elif bracket and re.search(r"(?:^|[;,]\s*)(?:\w+\s)?(?:check|sensitivity)(?:\sonly)?$", bracket.group(1).strip(), re.I):
            named.append(set(re.findall(r"[a-z\d]+", entry[:bracket.start()].lower())))
    out = set()
    for key in keys:
        if key in asked:
            continue
        where = [str(x.get("name")) for x in parts if key in (x.get("vary") or [])]
        words = key.lower().split("_")
        words = set(words[:-1] if len(words) > 1 and words[-1] in {u.lower() for u in _UNITS} else words)
        if (where and all(_CHECK.search(w) for w in where)) or any(words <= n for n in named):
            out.add(key)
    return out


def _rows(src: dict[str, Any]) -> list[str]:
    p = src["protocol"]
    search = p.get("optimisation") if isinstance(p.get("optimisation"), dict) else {}
    grid = {**(search.get("in_each_run") or {}), **(p.get("in_each_run") if isinstance(p.get("in_each_run"), dict) else {}),
            **(search.get("grid") or {}), **(p.get("grid") or {})}
    numerics = set(p.get("numerical_settings") or {}) | set(search.get("numerical_settings") or {})
    ranges = {str(v["name"]): [v["low"], v["high"]] for v in search.get("design_variables") or []
              if v.get("low") is not None and v.get("high") is not None}
    meant = {str(v["name"]): v.get("meaning") for v in search.get("design_variables") or []}
    fixed = {**(p.get("constants") or {}), **(search.get("fixed") or {})}
    text = " ".join([src["topic"], str(src["order"].get("question") or ""), str(src["order"].get("scope") or ""),
                     str(src["design"].get("method") or ""), json.dumps(src["design"].get("variables") or {})])
    prose = {w.lower() for w in re.findall(r"(?<![\w])[A-Za-z]{3,}(?![\w])", text)}
    short = {"".join(w[0] for w in v.split("_")): v.replace("_", " ") for vs in grid.values() if isinstance(vs, list)
             for v in vs if isinstance(v, str) and re.fullmatch(r"[a-z]+(?:_[a-z]+)+", v)}
    names: dict[str, tuple[str, Any, bool]] = {}
    aside = _side_checks(src, [*ranges, *grid])
    for key in [*ranges, *grid, *fixed]:
        if key in aside:
            continue
        label = _label(p, key) or _clean(meant.get(key) or "") or _name_of(key, prose, short)
        values = grid.get(key, fixed.get(key))
        if not _label(p, key) and key not in ranges and not all(_is_num(v) for v in (values if isinstance(values, list) else [values])):
            continue  # a choice the plan gives no reader's name
        many = key in ranges or (isinstance(values, list) and len(values) > 1)
        if (not label or key in numerics or _SCALE_ROW.search(label) or _BOOKKEEPING_ROW.search(label) or (not many and _NUMERICS_ROW.search(label))
                or any(r.search(label) for r in _NO_FACT[1:2]) or isinstance(values, dict)):
            continue
        if key in ranges:
            shown = f"{_num(ranges[key][0])} to {_num(ranges[key][1])}"
        else:
            if label in names and isinstance(values, list) and isinstance(names[label][1], list):  # one quantity, two lists
                values = sorted({*names[label][1], *values}) if all(_is_num(v) for v in [*names[label][1], *values]) else values
            shown = _values(p, key, values)
            if any(isinstance(v, str) for v in (values if isinstance(values, list) else [values])) and not (p.get("value_meanings") or {}).get(key):
                shown += _bracket(src, key, label, shown)
        if shown and len(shown) <= 420 and not (label in names and key in fixed):
            names[label] = (shown, values, many)
    rows = sorted(names.items(), key=lambda kv: not kv[1][2])  # what is varied first, in the plan's order
    return [f"- {k}: {v[0]}" for k, v in rows][:MAX_ROWS]


# ------------------------------------------------------------------------------------------------------------- the text
def facts_text(folder: str | Path, protocol: dict[str, Any] | None = None) -> str:
    """The text of the study in ``folder``: its question, its settings (one line each) and its method in a few sentences.
    ``protocol``: the plan's, while it is settled but not frozen yet; without it, a study that has no frozen plan raises."""
    src = plan_of(Path(folder), protocol)
    blocks = _sections(src["topic"])
    question = " ".join((str(src["order"].get("question") or "") or blocks["TOPIC"] or next(iter(
        v for k, v in blocks.items() if v.strip()), "")).split())
    seen: set[str] = set()
    names = _reader_names(src["protocol"])
    scope = re.split(r"\n\s*[-*]\s", blocks.get("SCOPE", ""))[0]  # R7: its prose, not its list of deliverables
    person = [x for part in (blocks.get("CONTEXT", ""), scope, str(src["order"].get("scope") or ""))
              for x in _facts(part, seen, names)]

    def count(lines: list[str]) -> int:
        return sum(len(x.split()) for x in lines)

    while count(person) > WORDS_PERSON:
        person.pop()
    fixed = _system(src["protocol"].get("system")) + _model(src["protocol"], names)
    joints = _joints(src["protocol"], names, fixed)
    fixed += _controls(src["design"], names, fixed)
    method = _facts(str(src["design"].get("method") or ""), seen, names, strict=True)
    method += [x for x in _facts("\n- ".join(["", *re.split(r"\n\s*[-*]\s", blocks.get("SCOPE", ""))[1:]]), seen, names)
               if "[formula]" not in x]
    while method and count([*person, *fixed, *method]) > WORDS_TOTAL:
        method.pop()
    rows = _rows(src)
    body = " ".join([*person, *fixed, *joints, *method])
    body = " ".join([body, *_explained(src, _clean(question) + " " + body)])
    return ("The question of the study:\n" + _clean(question) + ("\n\nIts settings:\n" + "\n".join(rows) if rows else "")
            + "\n\nIts method:\n" + body + "\n")

