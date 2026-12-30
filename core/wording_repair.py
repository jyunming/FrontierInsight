"""Sentences a reviewer could not read as written: the parts of repairing them that need no model and no engine state.

A review that finds a sentence with its words doubled or out of order, a formula that is broken, or a sentence that
contradicts itself used to write it into its free-text weaknesses, where it went to the quality report and nowhere else:
only a must-fix hit reaches a rewrite or the sentence editor, and a hit costs a whole round of the review budget. The
reviewer now cites such a sentence by FI's own id in ``wording_places`` (the same ids as ``must_flag_places``), FI reads the
sentence from its own table of ids, and ``Engine._repair_named_wording`` asks one model call, once, when the paper is
about to be delivered, for the same sentence written so that it reads right.

A repaired sentence says what the sentence said. It keeps every number, every ``{{...}}`` key and every citation mark the
sentence had and adds none, and each formula in it is one the sentence had (:func:`problem`); a reply that fails that
leaves the sentence as it was. FI finds no
garbled sentence by itself: the reviewer names it, and nothing here reads a sentence for faults.

A formula is the exception, since whether it closes is no matter of reading: FI names a paragraph whose math does not
close, and one LaTeX stops on, and only the signs that open and close a formula may differ in its repair, with what a
pair of braces holds left as it was (:func:`formula_problem`).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from . import paper_patch
from . import paper_scope as _paper_scope
from . import refuted_sentences as _refuted

#: The most sentences one repair call is given.
MAX_PLACES = 12
#: The most characters of the reviewer's words about one sentence that are kept.
_FAULT_CHARS = 240
_PLACEHOLDER_RE = re.compile(r"\{\{.*?\}\}")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[^\W\d_]+|[<>=\u2264\u2265~\u00b1]")
#: How many words and signs before a number say what the number is (a bound, a comparison, a negation).
_CONTEXT_WORDS = 3
_NOT_PROSE = ("|", "#", "![", "```", "~~~", "<!--")


def read_places(raw: Any, table: dict[str, Any]) -> list[dict[str, str]]:
    """The reviewer's ``wording_places`` (``[{"ids": [...], "fault": "..."}]``) as records read from FI's own table of ids:
    ``{"id", "section", "passage", "fault"}``. An id FI never issued, a heading's or a whole section's id, and a sentence
    already named are dropped; the reviewer's words about the fault are kept as said (cut), never read."""
    out: list[dict[str, str]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        fault = " ".join(str(item.get("fault") or "").split())[:_FAULT_CHARS]
        for place in _paper_scope.read_places(item.get("ids"), table):
            if place["id"].startswith("section ") or any(o["id"] == place["id"] for o in out):
                continue
            out.append({**place, "fault": fault})
    return out[:MAX_PLACES]


def merge(lists: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    """The places of several reviewers (a panel) as one list: a sentence named by two is kept once, with the first's words."""
    out: list[dict[str, str]] = []
    for places in lists:
        out += [p for p in places if not any(o["id"] == p["id"] for o in out)]
    return out[:MAX_PLACES]


def is_prose(text: str) -> bool:
    """Whether ``text`` is a sentence of the writer's prose (not a table row, heading, figure, code or one of FI's blocks)."""
    stripped = text.strip()
    return bool(stripped) and not stripped.startswith(_NOT_PROSE) and "<!--" not in stripped \
        and not re.fullmatch(r"\{\{[^{}\s]+\}\}", stripped)


def _paragraph(keyed: str, start: int, end: int) -> str:
    """The paragraph of ``keyed`` that holds ``keyed[start:end]``."""
    first = keyed.rfind("\n\n", 0, start)
    last = keyed.find("\n\n", end)
    return keyed[first + 2 if first >= 0 else 0:last if last >= 0 else len(keyed)].strip()


def passages_block(places: list[tuple[int, str, str, str]]) -> str:
    """The prompt's list: ``places`` are ``(id, the reviewer's words, the sentence, its paragraph)``. The sentence and its
    paragraph go in as JSON strings, so a backslash or a quote is already written as the reply needs it."""
    return "\n\n".join(
        f"### {ident}\nWhat is wrong: {fault or '(no reason given)'}\n"
        + (f"The sentence: {json.dumps(sentence, ensure_ascii=False)}\n" if sentence != paragraph else "")
        + f"Its paragraph: {json.dumps(paragraph, ensure_ascii=False)}"
        for ident, fault, sentence, paragraph in places)


def locate(keyed: str, end: int, passage: str) -> tuple[int, int, str] | None:
    """``(start, stop, paragraph)`` of ``passage`` (spacing aside) when it stands exactly once in ``keyed[:end]`` as prose,
    else ``None``: a sentence the paper no longer holds, or holds twice, is not edited."""
    words = passage.split()
    if not words:
        return None
    found = list(re.finditer(r"\s+".join(re.escape(w) for w in words), keyed[:end]))
    if len(found) != 1:
        return None
    s, e = found[0].start(), found[0].end()
    return (s, e, _paragraph(keyed, s, e)) if is_prose(keyed[s:e]) else None


def _marks(text: str) -> set[str]:
    return {m.group() for m in paper_patch._CITE_RE.finditer(text)}


def _numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(_PLACEHOLDER_RE.sub(" ", text)))


def _stated(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """Each distinct number of ``text`` at its first place, in order, with the words (and signs) just before it: what the
    number is said to be (``at least``, ``at most``, ``more than``, ``not``, ``<``)."""
    plain = paper_patch._CITE_RE.sub(" ", _PLACEHOLDER_RE.sub(" ", text))
    out: list[tuple[str, tuple[str, ...]]] = []
    for m in _NUMBER_RE.finditer(plain):
        if all(m.group() != number for number, _ in out):
            words: list[str] = []
            for word in _WORD_RE.findall(plain[:m.start()].lower()):
                if not words or words[-1] != word:  # a word said twice is one (the doubled words of a garbled sentence)
                    words.append(word)
            out.append((m.group(), tuple(words[-_CONTEXT_WORDS:])))
    return out


def problem(original: str, new: str) -> str:
    """``""`` when ``new`` may stand for the sentence ``original``, else why not, in plain words. The same sentence in
    better words: the same set of numbers, ``{{...}}`` keys and citation marks (a number said twice may be said once), the
    numbers in the same order with the same few words just before each (so a bound or a comparison is not dropped or turned
    round), no formula ``original`` does not hold (one may lose what was wrong at its ends), no mark of FI's, no formula left
    open, one paragraph of about the same length, and not the same words."""
    if not new.strip():
        return "it is empty"
    if " ".join(new.split()) == " ".join(original.split()):
        return "it is the sentence as it was"
    if re.search(r"\n\s*(\n|[-*+] |\d+[.)] |#|\|)", new) or new.lstrip().startswith(("#", "![", "|", "<!--")):
        return "it is more than a passage of text"
    if "fi:" in new and "<!--" in new:
        return "it holds one of FI's markers"
    if set(_PLACEHOLDER_RE.findall(new)) != set(_PLACEHOLDER_RE.findall(original)):
        return "it does not keep the value keys the sentence had"
    if _marks(new) != _marks(original):
        return "it does not keep the citations the sentence had"
    if _numbers(new) != _numbers(original):
        return "it does not keep the numbers the sentence had"
    if _stated(new) != _stated(original):
        return "it changes the words that say what a number is (a bound, a comparison)"
    if not all(_holds(original, formula) for formula in _formulas(new)):
        return "it changes a formula of the sentence"
    if len(new) > 2 * len(original) + 100:
        return "it is much longer than the sentence"
    return _still_open(new)


def _still_open(new: str) -> str:
    from generation.paper import formula_left_open

    return "a formula in it does not close" if formula_left_open(new) else ""


def _formulas(text: str) -> list[str]:
    from generation._pandoc import formulas_before_digits
    from generation.paper import _split_math_segments

    return [segment for segment, is_math in _split_math_segments(formulas_before_digits(text)) if is_math]


#: One piece of a text: a sign that opens and closes a formula, a command, a brace, a number, a word or another sign.
_PIECE_RE = re.compile(r"(?P<closing>\\[()\[\]$]|\$)|\\[A-Za-z]+|\\\S|\d+|[^\W\d_]+|\S")


def _pieces(text: str) -> tuple[list[str], Counter[tuple[int, int]], int]:
    """The commands, words, numbers and other signs of ``text``, each whole (``{1}{20}`` is not ``{12}{0}``, nor ``1 2``
    ``12``) and without the signs that open and close a formula; the pieces each pair of braces holds, as ``(first, end)``
    (an empty pair holds none); and how many braces have no partner."""
    pieces: list[str] = []
    held: Counter[tuple[int, int]] = Counter()
    opened: list[int] = []
    loose = 0
    for m in _PIECE_RE.finditer(text):
        if m.group() == "{":
            opened.append(len(pieces))
        elif m.group() == "}" and opened:
            held[opened.pop(), len(pieces)] += 1
        elif m.group() == "}":
            loose += 1
        elif not m.group("closing"):
            pieces.append(m.group())
    return pieces, Counter({pair: n for pair, n in held.items() if pair[0] < pair[1]}), loose + len(opened)


def _holds(original: str, part: str, *, braces_stand: bool = True) -> bool:
    """Whether ``part`` stands in ``original``, the signs that open and close a formula apart: the same pieces in a row, and
    every pair of braces there holding what it held. ``braces_stand``: a pair is added only for a brace of ``original``
    that has no partner."""
    (whole, held, loose), (own, now, _) = _pieces(original), _pieces(part)
    for at in range(len(whole) - len(own) + 1):
        end = at + len(own)
        if whole[at:end] != own:
            continue
        # a pair round all of it changes nothing in it
        was = Counter({p: n for p, n in held.items() if p[0] < end and p[1] > at and not (p[0] <= at and end <= p[1])})
        new = Counter({(a + at, b + at): n for (a, b), n in now.items() if b - a < len(own)})
        if not was - new and (not braces_stand or sum((new - was).values()) <= loose):
            return True
    return False


def formula_problem(original: str, new: str) -> str:
    """``""`` when ``new`` is ``original`` with a formula closed: every word, number and other sign is the same, in the
    same order, and what a pair of braces held it still holds. Braces are added only for one without a partner, or to a
    text whose formulas all close (LaTeX stops on ``a^b^c``)."""
    if " ".join(new.split()) == " ".join(original.split()):
        return "it is the passage as it was"
    if "\n\n" in new or _PLACEHOLDER_RE.findall(new) != _PLACEHOLDER_RE.findall(original) \
            or len(_pieces(new)[0]) != len(_pieces(original)[0]) \
            or not _holds(original, new, braces_stand=bool(_still_open(original))):
        return "it changes more than the signs that open and close a formula"
    return _still_open(new)


def paragraphs(keyed: str, end: int) -> list[tuple[int, int]]:
    """``(start, stop)`` of each paragraph of the writer's prose in ``keyed[:end]`` (one directly under its heading too)."""
    return [m.span() for m in re.finditer(r"(?m)^(?!#{1,6} )[ \t]*\S(?:.|\n(?![ \t]*\n|#{1,6} ))*", keyed[:end])
            if is_prose(m.group())]


def _said_words(text: str) -> Counter[str]:
    return Counter(re.findall(r"[A-Za-z]{3,}", re.sub(r"\\[A-Za-z]+|\{\{.*?\}\}", " ", text)))


def paragraph_of(keyed: str, places: list[tuple[int, int]], latex: str) -> tuple[int, int] | None:
    """The one of ``places`` whose words are those of the paragraph ``latex`` of the LaTeX source, or ``None`` when none
    has nearly all of them (the paragraph is a caption, a table or another text of FI's)."""
    words = _said_words(latex)
    alike = [(2 * sum((words & own).values()) / ((sum(words.values()) + sum(own.values())) or 1), span)
             for span in places for own in [_said_words(keyed[span[0]:span[1]])]]
    best = max(alike, default=(0.0, None), key=lambda a: a[0])
    return best[1] if best[0] >= 0.8 else None


def parse_reply(reply: str, originals: dict[str, str] | None = None) -> dict[str, str]:
    """``{id: repaired sentence}`` from the reply: a JSON array of ``{"id", "replace"}`` (or an object holding it as
    ``edits``). A sentence the reply leaves out stays as it is. ``originals`` are the sentences it repairs, by id. Raises
    :class:`paper_patch.PatchError` for a reply that is not that."""
    text = (reply or "").strip()
    if not text:
        raise paper_patch.PatchError("the reply is empty")
    if text.startswith("#"):
        raise paper_patch.PatchError("the reply is a whole paper, not sentences")
    data = paper_patch._load_json(text)
    if isinstance(data, dict):
        data = data.get("edits", data.get("corrections"))
    if not isinstance(data, list):
        raise paper_patch.PatchError("the reply is not a list of sentences")
    out: dict[str, str] = {}
    for item in data:
        if not isinstance(item, dict) or not str(item.get("id") or "").strip():
            raise paper_patch.PatchError("a repaired sentence has no id")
        replace = item.get("replace")
        if isinstance(replace, str):
            ident = str(item["id"]).strip()
            out[ident] = _refuted._with_latex(replace, (originals or {}).get(ident)).strip()
    return out
