"""Sentences the study's own results contradict: the parts of correcting them that need no model and no engine state.

FI's last claim check (``Engine._node_claim_check``) finds sentences whose words the results contradict (a statement that
holds at one setting written as if it held at all, an exception the sentence leaves out) and writes the evidence. Such a
sentence has fault ``wording``, so FI used to deliver it as written and list it in QUALITY.md, where a reader of the paper
never sees the evidence. Deleting them was measured and rejected (most flagged sentences are true), so
``Engine._correct_refuted_sentences`` asks one model call to correct each one to what the evidence shows, reads the changed
paper once more with the same claim check, and keeps a corrected sentence only when that reading accepts it.

This module holds: which claims go to the correction (:func:`is_candidate`), every place of the paper that states one
(:func:`plan`), the prompt's blocks (:func:`claims_block`, :func:`passages_block`), the reply (:func:`parse_reply`), what a
corrected sentence may not do (:func:`replacement_problem`) and the second reading's verdict (:func:`flagged_in`). The
edits are applied by :func:`core.paper_patch.apply_edits`, so every character outside a corrected sentence stays as it was.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from . import paper_patch

#: The most places one correction call is given.
MAX_PLACES = 24
#: The most headings it is shown beside them.
MAX_HEADINGS = 24
_PLACEHOLDER_RE = re.compile(r"\{\{.*?\}\}")
_NOT_PROSE = ("|", "#", "![", "```", "~~~", "<!--")
_TWICE_RE = re.compile(r"(?<!\\)\\{2}[A-Za-z(\[]")
_ONCE_RE = re.compile(r"(?<!\\)\\[A-Za-z(\[]")
_BLOCK_ONLY_RE = re.compile(r"\{\{[^{}\s]+\}\}")


def is_candidate(claim: Any) -> bool:
    """Whether ``claim`` (one of the claim check's) is a sentence to correct: unsupported with fault ``wording``, and the
    check says the study's own results or code show it (``about``: ``study``), or with fault ``scope`` (a true value under
    a name or a setting that is not its own: "recovers 70" where 70 is the result and not the gain) and the evidence says
    what the value is. A sentence on earlier work or on the field in general, which nothing here speaks for or against, is
    left: a correction could only make it vaguer. A ``scope`` sentence that cannot be corrected is taken out, as before."""
    if not isinstance(claim, dict) or claim.get("basis") != "unsupported":
        return False
    if claim.get("fault") == "scope":
        if not str(claim.get("evidence") or "").strip():
            return False
    elif claim.get("fault") != "wording" or claim.get("about") != "study":
        return False
    text = str(claim.get("claim") or "").strip()
    return bool(text) and claim.get("citation_index") is None and not paper_patch._CITE_RE.search(text)


@dataclass
class Place:
    """One passage of the paper (in the writer's placeholder form) that states a claim to correct."""

    id: int
    start: int
    end: int
    text: str
    claims: list[int] = field(default_factory=list)  # indexes into the claims given to :func:`plan`
    beside: list[int] = field(default_factory=list)  # a neighbour sentence: the ids of the places of its paragraph


def _find_once(keyed: str, end: int, passage: str) -> tuple[int, int] | None:
    """Where ``passage`` (spacing aside) stands exactly once in ``keyed[:end]``, else ``None``."""
    words = passage.split()
    if not words:
        return None
    found = list(re.finditer(r"\s+".join(re.escape(w) for w in words), keyed[:end]))
    return (found[0].start(), found[0].end()) if len(found) == 1 else None


def _prose(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and not stripped.startswith(_NOT_PROSE) and not _BLOCK_ONLY_RE.fullmatch(stripped) \
        and "<!--" not in stripped


def plan(keyed: str, end: int, claims: list[dict[str, Any]], same_statement: Callable[[str, str], bool],
         tried: set[str] | None = None, again: Iterable[str] = ()) -> list[Place]:
    """The places to correct: for each claim, every passage the check stored for it that stands exactly once in ``keyed``
    (the paper in the writer's placeholder form, before ``end`` where the source lists begin), and every other sentence
    that states the same thing (``same_statement``, so the Abstract, Results, Discussion and Conclusion are corrected
    together). A passage with a citation marker is taken only where the check itself placed the claim (the claim is what the
    sentence says about this study; its citations stay as they are, :func:`replacement_problem`); left out is anything that is not
    the writer's prose (a heading, a table row, a figure, one of FI's blocks). Places never overlap. ``tried``: passages an
    earlier round was given or wrote; a claim with one of them is left out whole, never asked about twice, unless it also has
    a passage of ``again`` (:func:`failed`: one whose first correction could not stand)."""
    units = [(s, e) for s, e, _b in paper_patch.sentence_units(keyed[:end]) if _prose(keyed[s:e])]
    places: list[Place] = []

    def add(index: int, start: int, stop: int, placed: bool = False) -> None:
        text = keyed[start:stop]
        if not _prose(text) or (not placed and paper_patch._CITE_RE.search(text)):
            return
        for p in places:
            if start < p.end and p.start < stop:
                if (p.start, p.end) == (start, stop) and index not in p.claims:
                    p.claims.append(index)
                return
        places.append(Place(len(places) + 1, start, stop, text, [index]))

    for index, claim in enumerate(claims):
        for w in claim.get("where") or []:
            passage = " ".join(str(w.get("passage") or "").split()) if isinstance(w, dict) else ""
            if span := _find_once(keyed, end, passage):
                add(index, *span, placed=True)
        said = str(claim.get("claim") or "")
        for s, e in units:
            if same_statement(said, keyed[s:e]):
                add(index, s, e)
    done = {i for p in places if tried and " ".join(p.text.split()) in tried for i in p.claims}
    done -= {i for p in places if " ".join(p.text.split()) in set(again) for i in p.claims}
    places = sorted((p for p in places if not done.intersection(p.claims)), key=lambda p: p.start)[:MAX_PLACES]
    for n, p in enumerate(places, 1):
        p.id = n
    return places


def failed(record: dict[str, Any] | None) -> dict[str, tuple[str, str]]:
    """``{passage: (the correction that could not stand, why)}`` of the first round's record. The passage went back to words
    the study's results contradict, so it is given once more with what was wrong with the correction."""
    return {" ".join(str(p.get("before") or "").split()): (str(p["proposed"]), str(p["why"]))
            for p in (record or {}).get("places") or [] if isinstance(p, dict) and p.get("proposed") and p.get("why")}


#: The most sentences on each side of a place that are shown as its neighbours.
NEIGHBOURS_EACH_SIDE = 3
#: The most neighbour sentences one correction call is given.
MAX_NEIGHBOURS = 48


def neighbours(keyed: str, end: int, places: list[Place], first_id: int) -> list[Place]:
    """The sentences beside each place in its own paragraph (up to :data:`NEIGHBOURS_EACH_SIDE` each side), numbered on
    from ``first_id``: a sentence that rests on the statement a corrected sentence contradicts says the opposite once its
    neighbour is corrected. They are given to the correction as context, and it may correct one that rests on the same
    statement. A neighbour carries the claims of the places it stands beside (so the places and it are put back together),
    and never overlaps a place, cites a source or is anything but the writer's prose."""
    units = [(s, e, b) for s, e, b in paper_patch.sentence_units(keyed[:end]) if _prose(keyed[s:e])]
    found: dict[tuple[int, int], Place] = {}
    for place in places:
        mine = [k for k, (s, e, _b) in enumerate(units) if s < place.end and place.start < e]
        if not mine:
            continue
        block = units[mine[0]][2]
        for k in range(max(0, mine[0] - NEIGHBOURS_EACH_SIDE), min(len(units), mine[-1] + NEIGHBOURS_EACH_SIDE + 1)):
            s, e, b = units[k]
            text = keyed[s:e]
            if b != block or k in mine or paper_patch._CITE_RE.search(text) or any(s < p.end and p.start < e for p in places):
                continue
            near = found.setdefault((s, e), Place(0, s, e, text))
            near.beside.append(place.id)
            near.claims.extend(i for i in place.claims if i not in near.claims)
    ordered = sorted(found.values(), key=lambda p: p.start)[:MAX_NEIGHBOURS]
    for n, p in enumerate(ordered, first_id):
        p.id = n
    return ordered


_CODE_BLOCK_RE = re.compile(r"^(```|~~~).*?^\1", re.M | re.S)


def _heading_lines(text: str) -> list[re.Match[str]]:
    """The heading lines (level 3 and below) of ``text`` outside its code blocks; group 1 is the words."""
    fenced = [m.span() for m in _CODE_BLOCK_RE.finditer(text)]
    return [m for m in re.finditer(r"^#{3,6}[ \t]+(\S.*?)[ \t]*$", text, re.M)
            if not any(a <= m.start() < b for a, b in fenced)]


def headings(keyed: str, end: int, after: int) -> list[Place]:
    """The headings inside the paper's sections (level 3 and below) as places with no claim of their own, numbered on from
    ``after``: a heading often says the finding ("X carries a continuum of states"), and the claim check, which reads
    sentences, never names it. One that stands twice, or cites a source, is left out."""
    found = _heading_lines(keyed[:end])
    lines = [m.group(0).rstrip() for m in found]
    kept = [m for m in found if lines.count(m.group(0).rstrip()) == 1 and not paper_patch._CITE_RE.search(m.group(1))][:MAX_HEADINGS]
    return [Place(after + n, m.start(1), m.end(1), m.group(1)) for n, m in enumerate(kept, 1)]


def heading_problem(original: str, new: str, untraced: Callable[[str], set[str]]) -> str:
    """``""`` when ``new`` may stand for the heading ``original``, else why not: a heading is one short line."""
    if "\n" in new or len(new) > len(original) + 80:
        return "it is not one short line"
    return replacement_problem(original, new, untraced)


def heading_line(keyed: str, head: Place) -> str:
    """The whole line of a heading of :func:`headings`: its marks and its words (it stands once in the paper)."""
    return keyed[keyed.rfind("\n", 0, head.start) + 1:head.end].rstrip()


def with_headings(text: str, changed: dict[str, str]) -> str:
    """``text`` with the words of each heading of ``changed`` (``{its line, :func:`heading_line`: the new words}``) replaced."""
    for m in reversed(_heading_lines(text)):
        if (new := changed.get(m.group(0).rstrip())) is not None:
            text = text[:m.start(1)] + new + text[m.end(1):]
    return text


def stands_over(keyed: str, head: Place, place: Place) -> bool:
    """Whether ``place`` is in the part of the paper the heading ``head`` opens: no heading of its level or a higher one
    stands between them."""
    level = len(re.match(r"#*", heading_line(keyed, head)).group(0))  # type: ignore[union-attr]
    between = _CODE_BLOCK_RE.sub("", keyed[head.end:place.start])
    return head.end <= place.start and not re.search(rf"^#{{1,{level}}}[ \t]", between, re.M)


def claims_block(claims: list[dict[str, Any]], places: list[Place], before: dict[str, tuple[str, str]] | None = None) -> str:
    """What the check said about each claim that has a place, for the prompt, with the first corrections that could not stand
    (``before``: :func:`failed`)."""
    lines: list[str] = []
    for index, claim in enumerate(claims):
        where = [p.id for p in places if index in p.claims and not p.beside]
        if not where:
            continue
        lines.append(f"### Claim {index + 1} (stated in passage{'s' if len(where) > 1 else ''} "
                     f"{', '.join(str(i) for i in where)})\n"
                     f"The check read: {' '.join(str(claim.get('claim') or '').split())}\n"
                     f"What the evidence shows: {' '.join(str(claim.get('evidence') or '').split()) or '(none given)'}"
                     + "".join(f"\nA first correction of passage {p.id} could not stand: {json.dumps(tried[0], ensure_ascii=False)}\n"
                               f"Why: {tried[1]}" for p in places if index in p.claims and not p.beside
                               and (tried := (before or {}).get(" ".join(p.text.split())))))
    return "\n\n".join(lines)


def passages_block(places: list[Place]) -> str:
    """The passages with their ids, each as a JSON string (its quotes and backslashes already as the reply needs them)."""
    def whose(p: Place) -> str:
        if p.beside:
            return f"a sentence of the same paragraph, beside passage{'s' if len(p.beside) > 1 else ''} " \
                   f"{', '.join(str(i) for i in p.beside)}"
        return f"claim{'s' if len(p.claims) > 1 else ''} {', '.join(str(i + 1) for i in p.claims)}" if p.claims else "a heading"

    return "\n".join(f"{p.id}. ({whose(p)}) {json.dumps(p.text, ensure_ascii=False)}" for p in places)


def parse_reply(reply: str, originals: dict[int, str] | None = None) -> dict[int, str]:
    """``{place id: corrected text}`` from the reply: a JSON array of ``{"id", "replace"}`` (or an object holding it as
    ``edits``). A passage the reply leaves out stays as it is. ``originals`` are the passages it corrects, by id. Raises
    :class:`paper_patch.PatchError` for a reply that is not that (a whole paper, prose, JSON of another shape)."""
    text = (reply or "").strip()
    if not text:
        raise paper_patch.PatchError("the reply is empty")
    if text.startswith("#"):
        raise paper_patch.PatchError("the reply is a whole paper, not corrections")
    data = paper_patch._load_json(text)
    if isinstance(data, dict):
        data = data.get("edits", data.get("corrections"))
    if not isinstance(data, list):
        raise paper_patch.PatchError("the reply is not a list of corrections")
    out: dict[int, str] = {}
    for item in data:
        if not isinstance(item, dict):
            raise paper_patch.PatchError("a correction is not an id with a replacement")
        try:
            ident = int(item.get("id"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise paper_patch.PatchError("a correction has no id") from None
        replace = item.get("replace")
        if isinstance(replace, str):
            out[ident] = _with_latex(replace, (originals or {}).get(ident)).strip()
    return out


def _with_latex(text: str, original: str | None = None) -> str:
    """``text`` with the LaTeX commands a JSON reply broke by writing one backslash put back: ``\\times`` reads as a tab and
    ``imes``. A line break inside inline math is one too (``\\nu``): a formula in a sentence never holds a real one. When
    ``original`` (the passage ``text`` stands for) has no doubled backslash and every command of ``text`` came with one, the
    reply was escaped twice, and each is one again."""
    text = paper_patch._latex_from_json_escapes(text.replace("\r\n", "\n"))
    if original is not None and "\\\\" not in original and _TWICE_RE.search(text) and not _ONCE_RE.search(text):
        text = text.replace("\\\\", "\\")
    parts = re.split(r"(?<!\\)(\$)", text)
    inside = False
    for i, part in enumerate(parts):
        if part == "$":
            inside = not inside
        elif inside:
            parts[i] = part.replace("\n", "\\n")
    return text if inside else "".join(parts)  # an odd dollar: which part is math is not known


def replacement_problem(original: str, new: str, untraced: Callable[[str], set[str]]) -> str:
    """``""`` when ``new`` may stand for ``original``, else why not, in plain words. A corrected sentence is one passage of
    words: it keeps FI's keys it had and adds none, cites exactly what the original cites, types no number FI cannot trace that the original did not
    already hold (``untraced``: the numbers of a text FI cannot trace to the plan, the topic or its records), and stays
    one paragraph of about the same length. It opens no formula it does not close: that stops LaTeX for the whole paper."""
    from generation.paper import formula_left_open

    if not new.strip():
        return "it is empty"
    if re.search(r"\n\s*(\n|[-*+] |\d+[.)] |#|\|)", new) or new.lstrip().startswith(("#", "![", "|", "<!--")):
        return "it is more than a passage of text"
    if not set(_PLACEHOLDER_RE.findall(new)) <= set(_PLACEHOLDER_RE.findall(original)):
        return "it adds a value key or placeholder the passage did not have"
    # a list that repeats a number ("block sizes [48, 1, 1]") is data: a citation names each source once
    def cited(text: str) -> list[str]:
        marks = [re.findall(r"W?\d+", m.group()) for m in paper_patch._CITE_RE.finditer(text)]
        return [label for m in marks if len(set(m)) == len(m) for label in m]

    if (now := cited(new)) != (was := cited(original)):
        return ("it adds a citation" if set(now) - set(was) or len(now) > len(was)
                else "it drops a citation" if len(now) < len(was) else "it moves a citation")
    if "fi:" in new and "<!--" in new:
        return "it holds one of FI's markers"
    if typed := untraced(new) - untraced(original):
        return f"it types a number FI cannot trace to the plan or its records ({', '.join(sorted(typed))})"
    if len(new) > 3 * len(original) + 300:
        return "it is much longer than the passage"
    if formula_left_open(new) and not formula_left_open(original):
        return "a formula in it does not close"
    return ""


def about(claim: dict[str, Any], text: str, same_statement: Callable[[str, str], bool]) -> bool:
    """Whether ``claim`` (of a claim check) is about ``text``: the passage the check stored for it and the text hold one
    another; a claim the check did not place is about the text it says (``same_statement``). A claim with its own passage
    elsewhere is never matched by shared words: a long corrected passage shares words with many claims."""
    flat = " ".join(text.split())
    passages = [" ".join(str(w.get("passage") or "").split()) for w in claim.get("where") or [] if isinstance(w, dict)]
    passages = [p for p in passages if p]
    if passages:  # the check placed the claim: it is about this text only where it placed it, never by shared words
        return any(p in flat or flat in p for p in passages)
    return same_statement(str(claim.get("claim") or ""), flat)


def flagged_in(claims: list[dict[str, Any]], text: str, same_statement: Callable[[str, str], bool]) -> str:
    """The fault of the first claim of the second reading that is unsupported and about ``text`` (a corrected passage);
    ``""`` when the reading finds nothing wrong with it. Any fault counts, ``wording`` too: a corrected sentence the claim
    check still cannot accept is not delivered (measured on three stored papers: a model that corrects from evidence the
    check itself later doubts writes a new account of the study that the second reading flags again as ``wording``)."""
    claim = _flagged(claims, text, same_statement)
    return str(claim.get("fault") or "unsupported") if claim else ""


def why_flagged(claims: list[dict[str, Any]], text: str, same_statement: Callable[[str, str], bool]) -> str:
    """What the second reading's evidence says against ``text`` (:func:`flagged_in`)."""
    return " ".join(str((_flagged(claims, text, same_statement) or {}).get("evidence") or "").split())


def _flagged(claims: list[dict[str, Any]], text: str, same_statement: Callable[[str, str], bool]) -> dict[str, Any] | None:
    return next((c for c in claims if isinstance(c, dict) and c.get("basis") == "unsupported"
                 and about(c, text, same_statement)), None)


def spread(places: list[Place], bad: set[int], corrected: set[int]) -> set[int]:
    """``bad`` (ids of places that cannot keep their correction) widened to every corrected place of a claim that has one:
    a correction that cannot stand in one of its places is made in none of them. (A place the step was not given, such as a
    sentence that cites a source, or one the model left as right, does not count.)"""
    bad = set(bad)
    while True:
        grew = False
        for index in {i for p in places for i in p.claims}:
            ids = {p.id for p in places if index in p.claims}
            if ids & bad and (ids & corrected) - bad:
                bad |= ids & corrected
                grew = True
        if not grew:
            return bad
