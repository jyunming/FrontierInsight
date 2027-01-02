"""The points a commission asks a study to show, read against the first draft of its paper (``Engine._add_what_was_asked``).

The writer is given the question and the study's results, and leaves out points the record answers: which results are new and
which reproduce a source, a limit's second unit, a theme of the introduction. Giving the writer the list of points up front
changed nothing; a reader who compares the finished draft with the list names what is missing, and one more call adds it from
the record. This module holds the parts that need no model: the list, reading the two replies, and putting the additions in.
An addition never changes a character of the draft: it goes right after a sentence that occurs exactly once."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from generation._tables import printed_lines

from .paper_patch import _latex_from_json_escapes, _load_json

#: What the reader missed, what was added and what was not, with the reason (``.fi/asked_points.json``).
FILE = Path(".fi") / "asked_points.json"

#: What a point says before a condition of the commission's ``failure``.
AGAINST = "the paper says in words whether this happened, and how large it was where it did: "

#: What stands before the commission's scope, the last point: what it asks to be varied, compared or stated is asked for
#: nowhere else (five of five papers never gave the reason for their grid, which their scope asked for).
SCOPE = ("the study did what its scope asks, or the paper says in words which part it did not do, and the paper states what "
         "the scope asks the study to state (a choice and its reason); the machine, the time allowed and the length or format "
         "of the paper are no part of this point: ")

#: The point FI adds for the figures no sentence of the draft names (:func:`unnamed_figures`).
FIGURES = "every figure of the paper is named in its text, beside what it shows of the question"

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s", re.M)
_FIGURE = re.compile(r"!\[\*\*Figure (\d+)\.\*\*(.*)\]\(figures/[^)]*\)\s*$", re.M)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
#: A block of FI's own ({{results_table}}): FI places those. A result key ({{v:...}}, {{calc:...}}) or a citation is no block.
_BLOCK = re.compile(r"\{\{\s*(?!v:|calc:|cite\b|interval_level\b)[^{}]*\}\}")


def points(data: dict[str, Any]) -> list[str]:
    """The commission's points, one text each, in its order: what the study shows, then each thing that would count against
    it, for the paper to say whether it happened. A paper was silent on one that had: its own check table showed it."""
    out = []
    for key, head in (("success", ""), ("failure", AGAINST)):
        for item in data.get(key) or []:
            if isinstance(item, dict) and str(item.get("condition") or "").strip():
                verify = " ".join(str(item.get("verify") or "").split())
                out.append(head + " ".join(str(item["condition"]).split()) + (f" (checked by: {verify})" if verify else ""))
    return out


def scope_point(data: dict[str, Any]) -> list[str]:
    """The commission's scope as one more point for the finished draft; ``[]`` when it has none."""
    scope = data.get("scope")
    return [SCOPE + " ".join(scope.split())] if isinstance(scope, str) and scope.strip() else []


def said_before(data: dict[str, Any]) -> str:
    """What the commission says of the study, for the check of the paper's claims: what was known or done beforehand and why a
    choice was made stand nowhere in the study's own record, so a paper that disclosed an earlier run as it was asked to lost
    the sentence as one nothing supports. ``""`` when there is no commission."""
    asked = points(data) + scope_point(data)
    return ("WHAT WAS SAID OF THE STUDY BEFORE IT RAN (by the person who ordered it; it counts only for what was known, done or "
            "changed before this study and for the reason of a choice, never for what the study did or found):\n"
            + numbered(asked)) if asked else ""


def reasons(protocol: Any) -> str:
    """Why the plan chose what it did, in its own words (its ``simplifications`` and its precision target), one line each, for
    the step that adds what the paper leaves out: the record of the run holds what was chosen, never why. ``"(none)"``."""
    protocol = protocol if isinstance(protocol, dict) else {}
    entries = protocol.get("simplifications")
    lines = []
    for e in entries if isinstance(entries, list) else []:
        if isinstance(e, dict) and str(e.get("replaces") or "").strip() and str(e.get("because") or "").strip():
            lines.append(f"- {' '.join(str(e['replaces']).split())}: {' '.join(str(e['because']).split())}")
    precision = protocol.get("precision")
    if isinstance(precision, dict) and str(precision.get("reason") or "").strip():
        lines.append(f"- the precision aimed for: {' '.join(str(precision['reason']).split())}")
    return "\n".join(lines) or "(none)"


def numbered(items: list[str]) -> str:
    return "\n".join(f"{n}. {t}" for n, t in enumerate(items, 1))


def unnamed_figures(seen: str) -> list[str]:
    """What the draft leaves out about each figure that stands in it (``seen``, FI's figures in place) and that no sentence
    names: a reader meets a picture nothing refers to. Three of sixteen papers of one set of studies had one."""
    from generation._figure_captions import numbers_named

    text = as_read(seen)
    figures = {int(m.group(1)): " ".join(m.group(2).split()) for m in _FIGURE.finditer(text)}
    prose = [line for line in text.split("\n") if not _FIGURE.search(line)]
    named = set().union(*(numbers_named(line) for line in prose)) if prose else set()
    return [f"a sentence that names Figure {n} (\"Figure {n} shows ...\") and says what a reader takes from it for the question; "
            f"its caption: {caption[:600]}" for n, caption in sorted(figures.items()) if n not in named]


def as_read(markdown: str) -> str:
    """The paper as a reader has it: without FI's comments around its own values and blocks."""
    return _COMMENT.sub("", markdown)


def parse_missing(reply: str, n_points: int) -> tuple[list[tuple[int, str]], bool] | None:
    """``(point, part)`` of everything the reader did not find, and whether the reply spoke of every point (saying nothing of
    one is not the same as "nothing is missing"); ``None`` when it is not the list that was asked for."""
    data = _load_json(str(reply or "").strip())
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    rows = [r for r in data if isinstance(r, dict) and "missing" in r] if isinstance(data, list) else []
    out: list[tuple[int, str]] = []
    said: set[int] = set()
    for row in rows:
        try:
            point = int(row.get("point"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        parts = row["missing"] if isinstance(row["missing"], list) else [row["missing"]]
        if 1 <= point <= n_points:
            said.add(point)
            out += [(point, " ".join(str(p).split())) for p in parts if str(p or "").strip()]
    return (out, len(said) == n_points) if said else None


def parse_additions(reply: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """``(additions, parts not added)`` of the second reply; ``None`` when it is not the object that was asked for."""
    data = _load_json(str(reply or "").strip())
    if isinstance(data, list):  # the additions alone
        data = {"edits": data}
    if not isinstance(data, dict) or not isinstance(data.get("edits"), list):
        return None
    edits = [e for e in data["edits"] if isinstance(e, dict) and isinstance(e.get("after"), str) and isinstance(e.get("add"), str)]
    left = [{"point": e.get("point"), "part": " ".join(str(e.get("part") or "").split()), "why": " ".join(str(e.get("why") or "").split())}
            for e in data.get("not_added") or [] if isinstance(e, dict)]
    return edits, left


def problem_of(add: str) -> str:
    """Why an addition is not text that may be put into the paper; ``""`` when it may."""
    if not add.strip():
        return "it is empty"
    if _HEADING.search(add) or "![" in add or "<!--" in add:
        return "it holds a heading, a figure or a comment"
    return "it holds a block FI places itself" if _BLOCK.search(add) else ""


_RULE_ROW = re.compile(r"(?m)^\s*\|[ :|-]*-[ :|-]*\|\s*$")


def tables_in(text: str) -> int:
    """How many tables ``text`` holds."""
    return len(_RULE_ROW.findall(text))


def supplement_tables(text: str) -> str:
    """The title, the columns and the rows (their first cells, up to 12) of each table of the supplement's text, one line
    each, so a table that stops short of a setting asked for is not taken to hold it; ``"(none)"`` without one."""
    out = []
    for part in re.split(r"(?m)^(?=\*\*Table )", text or ""):
        if part.startswith("**Table "):
            grid = [line for line in part.split("\n") if line.startswith("|")]
            first = list(dict.fromkeys(line.strip("| ").split("|")[0].strip() for line in grid[2:]))
            rows = ", ".join(first[:12]) + (f", ... {first[-1]}" if len(first) > 12 else "")
            out.append(f"- {part.split(chr(10), 1)[0].strip()[:300]} Columns: {grid[0].strip(' |')[:300] if grid else ''}. "
                       f"{max(0, len(grid) - 2)} rows, for {rows}")
    return "\n".join(out) or "(none)"


def put_in(draft: str, end: int, edits: list[dict[str, Any]],
           tables_left: int | None = None, lines_left: float = float("inf")) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """``draft`` with each addition right after its sentence: ``(text, the edits used, the others with "why")``. ``end`` is
    where the source lists start. ``tables_left``: how many more tables the paper may show (``None``: any number); an
    addition with one more is not used (one step put five tables into a paper whose supplement held them all), nor one
    whose table takes more than ``lines_left`` (:func:`generation._tables.printed_lines`). The
    places are found in the draft as it was given, so one addition never moves another."""
    body = draft[:end]
    places: list[tuple[int, int, str, dict[str, Any]]] = []
    refused: list[dict[str, Any]] = []
    for n, e in enumerate(edits):
        after, add = e["after"].strip(), e["add"].strip()
        if after not in body:
            after, add = _latex_from_json_escapes(after), _latex_from_json_escapes(add)
        held, high = tables_in(add), printed_lines(add)
        why = problem_of(add) or ("the paper has as many tables as a reader is given" if tables_left is not None and held and (held > tables_left or high > lines_left) else "") or ("" if after and body.count(after) == 1 else "its sentence is not in the draft exactly once")
        if not why:
            at = body.index(after) + len(after)
            rest = body[at:].split("\n", 1)[0]
            if rest[:1] == "." and not rest[1:2].strip():  # the sentence was copied without its stop
                at, rest, after = at + 1, rest[1:], after + "."
            table = add.startswith("|") or "\n|" in add
            if body[:at].rsplit("\n", 1)[-1].lstrip().startswith(("#", "|")):
                why = "its place is a heading or a table"
            elif rest.strip() and (table or not rest[0].isspace() or after[-1] not in ".!?:)]\u201d\""):
                # A table inside a paragraph goes after the whole paragraph; text never goes into the middle of a sentence.
                if table:
                    at += len(rest)
                else:
                    why = "its place is inside a sentence"
        if why:
            refused.append({**e, "why": why})
            continue
        if tables_left is not None:
            tables_left -= held
            lines_left -= high
        places.append((at, n, ("\n\n" if table else " ") + add, e))
    text = draft
    for at, _n, add, _e in sorted(places, key=lambda p: (p[0], p[1]), reverse=True):
        text = text[:at] + add + text[at:]
    return text, [p[3] for p in sorted(places, key=lambda p: p[1])], refused


def write(quest_root: Path | str, record: dict[str, Any]) -> None:
    path = Path(quest_root) / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def left_out(quest_root: Path | str) -> list[dict[str, Any]]:
    """The parts the paper was asked for and does not show, with the reason given (for QUALITY.md)."""
    try:
        record = json.loads((Path(quest_root) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = record.get("not_added") if isinstance(record, dict) else None
    return [r for r in rows or [] if isinstance(r, dict) and r.get("part")]
