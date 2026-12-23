"""Rule R1: a number the writer types is a number of the plan, a number of the topic, or a label.

FI fills every result number a paper states from its own records (:mod:`core.paper_values`), so the writer types none. This
module is the other half: it reads the writer's own text (never the values FI filled in, and never the sources) and asks of
each number only one question, is it

* a number of the frozen plan (a numeric field of ``needs/FROZEN_PROTOCOL.json``, a number in one of its formulas, or one the
  plan states in its text, :func:`core.paper_facts.plan_text_numbers`) or of the topic, written exactly as the plan writes it (a percent may be written as the plan's fraction times 100), or
* a structural label (``Figure 2``, ``Section 3``, ``Table 1``, ``[4]``, a heading's or list's number; not a percentile's
  or a confidence level's number), or
* a whole number from 0 to 10 inside math (an exponent, an index, the 2 in ``sqrt(2(n-1))``)?

Anything else is a number the writer typed that FI did not fill, and is reported. There is no tolerance, no "near a record
value" and no pool of candidates anywhere here: a typed result is wrong because the writer typed it, whether or not it
happens to be right. A number in a sentence that cites a source is left to the claim check, which reads the source.

A run fact the paper gets from FI (the runs per setting and the seeds) is not read from the plan's fields: those are FI's,
written in the paragraph ``{{run_facts}}``. Holding the writer to the plan's fields alone made true sentences about the method
false: of 151 numbers it flagged in stored studies, 122 stood in the plan's text, and the writer was told to leave them out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from core.figure_facts import RUN_FIGURE_RE

#: What FI puts where a result key it cannot fill stood (:mod:`core.paper_facts`); a typed number is never replaced.
REMOVED = "[number removed]"
#: The most sentences one report names; the rest are counted in one more line.
MAX_SENTENCES = 30
#: Plan fields whose numbers are run facts: the paper gets them through placeholders, never typed.
_RUN_FACT_FIELDS = re.compile(r"runs_per_setting|min_runs_per_setting|seed")
_FORMULA_PATH = re.compile(r"(formula|expected_formula)$")
_PLAN_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE]-?\d+)?")

# --- what is FI's or not the writer's: blanked out, length kept, before any number is read --------------------------------

_FI_V = re.compile(r"<!-- fi:v \{\{v:.*?\}\} -->.*?<!-- /fi:v -->|<!-- fi:v-span .*? -->.*?<!-- /fi:v-span -->", re.S)
# FI's own blocks (a fact it filled in, the best-design section, the phase note) are its text, not the writer's. The engine's
# paragraphs (attempts, run record, code findings) are taken out of the paper before this check, and a pair that is none of
# FI's names hides nothing from it.
_FI_PAIR = re.compile(r"<!-- fi:((?:fact-[\w-]+|best-design|phased|marks-note))(?::[0-9a-f]+)? -->.*?<!-- /fi:\1 -->", re.S)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_PLACEHOLDER = re.compile(r"\{\{[^{}\n]+\}\}")  # no length bound: a key names every axis of the trials
# A closed fenced block is a code listing and is left out. An unclosed fence hides only its own paragraph (up to the next blank
# line), never the rest of the paper. Inline code is the writer's text like any other and is checked.
_FENCE = re.compile(r"^[ \t]*(?P<f>```|~~~)[^\n]*\n.*?^[ \t]*(?P=f)[^\n]*$|^[ \t]*(?:```|~~~).*?(?=\n[ \t]*\n|\Z)",
                    re.M | re.S)
# The sources: from a References-style heading to the next heading of the same or a higher level (an appendix or a section
# placed after the list is the writer's text and is checked).
_TAIL_HEAD = re.compile(r"^(#{1,6})[ \t]+(?:\d+\.?[ \t]*)?(?:references|further reading|bibliography|works cited)\b[^\n]*$",
                        re.I | re.M)
_ANY_HEAD = re.compile(r"^(#{1,6})[ \t]+\S", re.M)
_IMG_TARGET = re.compile(r"\]\([^)]*\)")
_RUN_FIGURE = RUN_FIGURE_RE  # a figure of the run with the caption FI wrote for it
_URL = re.compile(r"https?://\S+")
_HEADING_NUMBER = re.compile(r"^(#{1,6}[ \t]+)(?:\d+(?:\.\d+)*\.?[ \t]|[IVXLC]+\.[ \t])", re.M)
_LIST_NUMBER = re.compile(r"^([ \t]*(?:[-*+][ \t]+)?)\d+[.)][ \t]", re.M)
# An inline enumeration inside one paragraph: "(1) ... (2) ... (3) ...". Each label is followed by text.
_ENUM_LABEL = re.compile(r"(?<![\w)])\((\d{1,2})\)(?=[ \t]+[^\s\d(])")
_PARAGRAPH = re.compile(r"[^\n]+(?:\n[^\n\S]*(?=\S)[^\n]+)*")
MATH = re.compile(r"\$\$.+?\$\$|\\\[.+?\\\]|\\\(.+?\\\)|(?<![\\$])\$(?=\S)[^$\n]+?(?<=\S)\$(?!\d)", re.S)
#: A label word, then its number: ``Figure 2``, ``Section 3.1``, ``Step 4``; for a whole number also a list of them after
#: the label (``Figures 2 and 3``, ``Tables 1, 2``). A decimal after a list is a value, not a label.
_LABEL_WORDS = (r"(?:Figures?|Figs?\.|Tables?|Eqs?\.|Equations?|Sections?|§§?|Steps?|Stages?|Panels?|Appendix|Appendices|"
                r"Supplement\w*)[ \t\u00a0]*\(?")
_LABEL = re.compile(_LABEL_WORDS + r"$")
_LABEL_LIST = re.compile(_LABEL_WORDS + r"(?:\d+[a-z]?[ \t]*(?:,|and|&|or|to|\u2013|-)[ \t]*)+$")
_CITE = re.compile(r"\[\s*W?\d+(?:\s*[–-]\s*\d+)?(?:\s*[,;]\s*W?\d+(?:\s*[–-]\s*\d+)?)*\s*\]")


_TAGS = re.compile(r"<!-- (?:/fi:[\w-]+|fi:v \{\{v:.*?\}\}|fi:v-span .*?|fi:fact-[\w-]+) -->")


def _plain(sentence: str) -> str:
    """A sentence as a reader sees it: FI's value markers taken out, the values kept."""
    return _TAGS.sub("", sentence)


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group(0))


def _blank_sources(t: str) -> str:
    """``t`` with each References-style section blanked: from its heading to the next heading of the same or a higher level."""
    for head in list(_TAIL_HEAD.finditer(t)):
        level = len(head.group(1))
        end = len(t)
        for nxt in _ANY_HEAD.finditer(t, head.end()):
            if len(nxt.group(1)) <= level:
                end = nxt.start()
                break
        t = t[:head.start()] + re.sub(r"[^\n]", " ", t[head.start():end]) + t[end:]
    return t


def _enumeration_labels(text: str, maths: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The spans of the labels of every inline enumeration in ``text``: within one paragraph, the parenthesised integers that run
    ``(1)``, ``(2)``, ... in order from 1 (at least ``(1)`` and ``(2)``). A label is document structure like a list's number.
    A lone ``(6)``, a run that does not start at 1 or skips a number, and anything inside math stay numbers to be checked."""
    spans: list[tuple[int, int]] = []
    for para in _PARAGRAPH.finditer(text):
        run: list[tuple[int, int]] = []
        for m in _ENUM_LABEL.finditer(text, para.start(), para.end()):
            if any(x <= m.start() < y for x, y in maths):
                continue
            if int(m.group(1)) == len(run) + 1:
                run.append(m.span())
        if len(run) >= 2:
            spans.extend(run)
    return spans


def writers_text(markdown: str) -> str:
    """``markdown`` with everything that is not the writer's own words blanked out (same length, so offsets hold): FI's value
    markers and blocks, other HTML comments, double-brace placeholders, fenced code, the run's figures with the captions FI
    wrote for them, URLs, other image targets, a heading's or list's
    number, an inline enumeration's labels "(1) ... (2) ...", and the sources under a ``References`` / ``Further reading``
    heading. A closed fenced block is left out, an unclosed fence only to the end of its paragraph; inline code is kept."""
    t = markdown or ""
    for pattern in (_FI_V, _FI_PAIR, _COMMENT, _FENCE):
        t = pattern.sub(_blank, t)
    t = _blank_sources(t)
    for pattern in (_PLACEHOLDER, _RUN_FIGURE, _IMG_TARGET, _URL):
        t = pattern.sub(_blank, t)
    t = _HEADING_NUMBER.sub(lambda m: m.group(1) + re.sub(r"[^\n]", " ", m.group(0)[len(m.group(1)):]), t)
    t = _LIST_NUMBER.sub(lambda m: m.group(1) + " " * (len(m.group(0)) - len(m.group(1))), t)
    for a, b in _enumeration_labels(t, [m.span() for m in MATH.finditer(markdown or "")]):
        t = t[:a] + " " * (b - a) + t[b:]
    return t


# --- numbers ---------------------------------------------------------------------------------------------------------


def _normalise(t: str) -> str:
    """LaTeX spellings of a number, with length kept: ``2{,}000``, ``50\\,000`` and a subscript digit (notation)."""
    t = t.replace("{,}", ",  ")
    t = re.sub(r"(\d),  (\d{3})", lambda m: m.group(1) + "," + m.group(2) + "  ", t)
    t = re.sub(r"(\d)\\[,;:!]", lambda m: m.group(1) + "  ", t)
    t = re.sub(r"_\{[^}]*\}", lambda m: " " * len(m.group(0)), t)
    t = re.sub(r"_[0-9A-Za-z]", "  ", t)
    return re.sub(r"[₀-₉]+", lambda m: " " * len(m.group(0)), t)


_POWER_OF_TEN = re.compile(r"(?<![\d.])10\s*\^\s*\{?\s*$")
_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"
_NUM = re.compile(
    r"(?P<sign>[−\-+±]\s?)?"
    r"(?P<int>\d{1,3}(?:,\d{3})+(?!\d|,\d)|\d{1,3}(?:[   ]{1,2}\d{3})+(?!\d)|\d+)"
    r"(?P<frac>\.\d+)?"
    r"(?P<exp>(?:[eE][−\-+]?\d+)|(?:\s?(?:×|\\times|x)\s?10(?:\^\{?[−\-+]?\d+\}?|[" + _SUP + r"]+)))?"
    r"(?P<pct>\s?%|\s?percent(?:age points?)?|\s?pp\b)?"
)


def _exponent(text: str) -> int:
    if not text:
        return 0
    m = re.search(r"[eE]([−\-+]?\d+)", text) or re.search(r"\^\{?([−\-+]?\d+)\}?", text)
    if m:
        return int(m.group(1).replace("−", "-"))
    sup = re.search("[" + _SUP + "]+", text)
    return int(sup.group(0).translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-"))) if sup else 0


@dataclass(frozen=True)
class Typed:
    """One number as the writer typed it."""

    token: str
    start: int
    end: int
    value: Decimal
    pct: bool
    integer: bool  # written without decimals or an exponent
    in_math: bool
    structural: bool
    sentence: str
    # A citation stands in the number's own clause (from the previous ";" or the sentence start to the next ";" or the
    # sentence end), before or after it. A number in another clause, after a ";", is the paper's own and is not left to the
    # claim check.
    cited: bool
    # The number is the exponent of a written power of ten (``10^{-12}``): the number meant is 10 to that power.
    power_of_ten: bool = False


def _sentence(text: str, start: int, end: int) -> tuple[int, int]:
    a = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start))
    ends = [x for x in (text.find(". ", end), text.find("\n", end)) if x != -1]
    return a + 1, (min(ends) + 1 if ends else len(text))


def sentence_around(markdown: str, start: int, end: int) -> str:
    """The sentence of ``markdown`` that holds ``start:end``, on one line, with FI's value markers taken out."""
    a, b = _sentence(markdown, start, end)
    return _plain(re.sub(r"\s+", " ", markdown[a:b]).strip())


def _clause_breaks(text: str, cites: list[tuple[int, int]]) -> list[int]:
    """The places of the ";" that end a clause: not inside a citation ("[W1; W2]") and not inside brackets or parentheses
    ("(Smith 2020; Lee 2021)"). The depth starts again on every line, so one unclosed bracket hides no later clause."""
    out: list[int] = []
    depth = 0
    for i, ch in enumerate(text):
        if ch == "\n":
            depth = 0
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0 and not any(x <= i < y for x, y in cites):
            out.append(i)
    return out


def numbers(markdown: str) -> list[Typed]:
    """Every number in the writer's own words, with where it is and whether it is a label or inside math."""
    text = writers_text(markdown)
    t = _normalise(text)
    maths = [m.span() for m in MATH.finditer(markdown or "")]
    cites = [m.span() for m in _CITE.finditer(text)]
    breaks = _clause_breaks(text, cites)
    out: list[Typed] = []
    for m in _NUM.finditer(t):
        s, e = m.span()
        before = t[max(0, s - 1):s]
        if before and (before.isalpha() or before in "_\\^" or before in _SUP):
            continue  # glued to a word or a symbol: m2, z196, fig1, x^2
        digits = re.sub(r"[ ,  ]", "", m.group("int")) + (m.group("frac") or "")
        sign = (m.group("sign") or "").strip()
        # A "-" or "+" is a sign only when no operand stands before it; between two operands ("a - 2.5", "5-10") it is an
        # operator and stays out of the span, so replacing the number never eats it.
        if m.group("sign") and m.group("sign").strip() != "±" and re.search(r"[\w)\]}%]\s*$", t[max(0, s - 3):s]):
            if re.search(r"[\d)\]}%]\s*$", t[max(0, s - 3):s]):
                sign = ""  # after a number or a closing bracket it is an operator; after a word ("was -0.5") the value keeps it
            s = m.start("int")
        while s < e and t[s].isspace():
            s += 1
        while e > s and t[e - 1].isspace():
            e -= 1
        negative = sign in ("−", "-")
        if negative and re.search(r"\d\s?$", t[max(0, s - 3):s]):
            negative = False  # a dash between two numbers is a range, not a sign
        exp = _exponent(m.group("exp") or "")
        try:
            value = Decimal(digits).scaleb(exp)
        except InvalidOperation:
            continue
        if negative:
            value = -value
        a, b = _sentence(text, s, e)
        before_s = [x for x in breaks if a <= x < s]
        after_e = [x for x in breaks if e <= x < b]
        clause_start = before_s[-1] + 1 if before_s else a
        clause_end = after_e[0] if after_e else b
        sentence = re.sub(r"\s+", " ", (markdown or "")[a:b]).strip()
        near = text[max(0, s - 24):s]
        label = bool(_LABEL.search(near)) or (digits.isdigit() and bool(_LABEL_LIST.search(near)))
        out.append(Typed(
            token=(markdown or "")[s:e].strip(), start=s, end=e, value=value, pct=bool(m.group("pct")),
            integer=not m.group("frac") and exp == 0 and not m.group("pct"),
            in_math=any(x <= s < y for x, y in maths),
            structural=label or any(x <= s < y for x, y in cites),
            sentence=_plain(sentence), cited=bool(_CITE.search(text[clause_start:clause_end])),
            power_of_ten=bool(_POWER_OF_TEN.search(t[max(0, m.start() - 8):m.start()]))))
    return out


# --- the plan's numbers ----------------------------------------------------------------------------------------------


def _decimal(x: Any) -> Decimal | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        return Decimal(str(x)) if isinstance(x, (int, float)) else Decimal(x)
    except (InvalidOperation, ValueError, TypeError):
        return None


def declared_names(protocol: dict[str, Any] | None) -> dict[str, float]:
    """The numbers the plan names: each numeric leaf under ``protocol.constants`` and ``protocol.thresholds``, by its key
    (``{"alpha": 0.05}`` is ``alpha``; a nested key is read by its own name). A ``{{calc:}}`` may write such a name and FI
    puts the plan's value in, so that a number is the plan's because the plan named it, never because a typed digit happens
    to equal a declared value. A key that is not a plain name, or that two different values share, is left out. Other
    numeric fields (settings, runs, seeds) are not named."""
    found: dict[str, float] = {}
    clash: set[str] = set()

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    d = _decimal(v)
                    if isinstance(k, str) and k.isidentifier() and d is not None and d.is_finite():
                        if k in found and found[k] != float(v):
                            clash.add(k)
                        found[k] = float(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    if isinstance(protocol, dict):
        for part in ("constants", "thresholds"):
            walk(protocol.get(part))
    return {k: v for k, v in found.items() if k not in clash}


def plan_numbers(protocol: dict[str, Any] | None, topic: str = "") -> frozenset[Decimal]:
    """The numbers the writer may type as the plan writes them: every numeric field of the frozen protocol (not the run
    facts), every number in one of its formulas, and every number of the topic. The plan's ``constants`` are among its
    fields, which is how a constant the method uses (1.96, the gas constant) is allowed."""
    found: set[Decimal] = set()

    def take(x: Any) -> None:
        d = _decimal(x)
        if d is not None and d.is_finite():
            found.add(d)

    def walk(o: Any, path: str) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}/{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            if not _RUN_FACT_FIELDS.search(path):
                take(o)
        elif isinstance(o, str) and _FORMULA_PATH.search(path):
            for m in _PLAN_NUMBER.finditer(o):
                take(m.group(0))

    walk(protocol if isinstance(protocol, dict) else {}, "protocol")
    for m in _PLAN_NUMBER.finditer(topic or ""):
        take(m.group(0))
    return frozenset(found)


#: A minus that follows no word or number is a sign ("[-0.5, 0.5]", "from -2"), not a range ("3-5", "3 - 5").
_SIGN = re.compile(r"(?<![\w)\]}.%])(?<![\w)\]}.%] )[-\u2212]$|(?<=[A-Za-z] )[-\u2212]$")
_THOUSANDS = re.compile(r"(?<![\d.,])([1-9]\d{0,2})((?:(?:,|\{,\})\d{3})+)(?![\d]|,\d)")
_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")


def numbers_in_text(text: str) -> set[Decimal]:
    """Every number written in ``text``: one with separated thousands ("5,000", "5{,}000") is one number, but not two numbers
    of a list in brackets ("[1,500]"); a minus that follows no word or number is its sign; a date is no number."""
    def joined(m: re.Match[str]) -> str:
        return m.group(0) if plain[max(0, m.start() - 1):m.start()] == "[" and plain[m.end():m.end() + 1] == "]" else (
            m.group(1) + re.sub(r"\D", "", m.group(2)))

    plain = _DATE.sub(" ", text or "")
    plain = _THOUSANDS.sub(joined, plain)
    found = {_decimal(("-" if _SIGN.search(plain[max(0, m.start() - 3):m.start()]) else "") + m.group(0))
             for m in _PLAN_NUMBER.finditer(plain)}
    return {d for d in found if d is not None and d.is_finite()}


def allowed(n: Typed, plan: frozenset[Decimal], facts: frozenset[Decimal] = frozenset()) -> bool:
    """Rule R1 for one typed number. ``facts`` are the numbers of FI's own records of the run (how many settings and trials,
    the sizes of the plan's grid: :func:`core.paper_facts.run_numbers`) and the numbers the plan states in its text
    (:func:`core.paper_facts.plan_text_numbers`), which the writer may state as they stand there."""
    if n.structural:
        return True
    if n.power_of_ten and n.value == n.value.to_integral_value() and abs(n.value) < 400 and Decimal(10) ** int(n.value) in plan:
        return True  # ``10^{-12}`` writes the plan's 1e-12
    known = plan | facts
    # A KEPT EXCEPTION (maintainer decision pending): a number equal, digit for digit, to a number of the plan or of FI's
    # records passes as that number, though a result that happens to equal a plan number is traced as the plan's. Nothing
    # looser passes: not a "95%" (the level is FI's ``{{interval_level}}``), not a number that only rounds to a plan number
    # (a rounded constant or quantile is a ``{{calc:}}``), and not an "Nth percentile" (its level is a number to trace).
    if n.value in known or (n.pct and n.value / 100 in known):
        return True
    return n.in_math and n.integer and abs(n.value) <= 10


@dataclass(frozen=True)
class Report:
    """The typed numbers R1 does not allow, by sentence, and the ones it leaves to the claim check."""

    sentences: tuple[tuple[str, tuple[str, ...]], ...]  # (sentence, its numbers as written)
    left_to_claim_check: int = 0

    @property
    def count(self) -> int:
        return sum(len(tokens) for _s, tokens in self.sentences)


def typed_outside_the_plan(markdown: str, plan: frozenset[Decimal],
                           facts: frozenset[Decimal] = frozenset()) -> list[Typed]:
    """The numbers of ``markdown`` that R1 does not allow and the claim check does not own (a cited sentence's)."""
    return [n for n in numbers(markdown) if not allowed(n, plan, facts) and not n.cited]


def report(markdown: str, plan: frozenset[Decimal], facts: frozenset[Decimal] = frozenset()) -> Report:
    bad = typed_outside_the_plan(markdown, plan, facts)
    by: dict[str, list[str]] = {}
    for n in bad:
        by.setdefault(n.sentence, []).append(n.token)
    cited = sum(1 for n in numbers(markdown) if n.cited and not n.structural and not allowed(n, plan, facts))
    return Report(tuple((s, tuple(dict.fromkeys(t))) for s, t in by.items()), cited)


def hits(markdown: str, plan: frozenset[Decimal], name: str = "paper_record_mismatch",
         facts: frozenset[Decimal] = frozenset()) -> list[str]:
    """One must-fix hit per sentence that holds a number R1 does not allow, shaped ``name: message — “sentence”`` (the shape
    the passage editor locates, :mod:`core.paper_patch`). ``markdown`` is the paper with FI's values as the writer's keys
    (:func:`core.paper_facts.to_placeholders`), so the sentence quoted is the writer's own text."""
    rep = report(markdown, plan, facts)
    out: list[str] = []
    for sentence, tokens in rep.sentences[:MAX_SENTENCES]:
        many = len(tokens) > 1
        shown = " and ".join(tokens) if len(tokens) <= 3 else ", ".join(tokens[:3]) + f" and {len(tokens) - 3} more"
        out.append(
            f"{name}: you typed {shown}, which {'are not numbers' if many else 'is not a number'} of the plan or the topic. "
            "If it is a result, place its key from the \"Results you can place\" list (FI fills it in); if no key gives it, "
            "leave it out or say it in words. A number of the method is written exactly as the plan writes it; one the plan "
            "does not state but that is computed from the plan's numbers (a quantile, a confidence level, a reference value, "
            "a count from the grid, a cutoff or bound from a formula of the plan's constants, also one shown after an "
            "equals sign) is written as {{calc:EXPR}} with the plan's declared constant names in it, which FI computes; the "
            "confidence level of FI's intervals is written {{interval_level}}% (FI fills the number). "
            f"— “{sentence[:400]}”")
    rest = sum(len(tokens) for _s, tokens in rep.sentences[MAX_SENTENCES:])
    if rest:
        out.append(f"{name}: a further {rest} typed number(s) in other sentences are not numbers of the plan or the topic.")
    return out


def untraced(markdown: str, plan: frozenset[Decimal],
             facts: frozenset[Decimal] = frozenset()) -> list[tuple[str, str]]:
    """``(number, sentence)`` for each number R1 does not allow, as written. The paper is not changed: when no round is left
    to write it again, the number stays where the writer put it and is listed in the quality report as not traced."""
    return [(n.token, n.sentence) for n in typed_outside_the_plan(markdown, plan, facts)]
