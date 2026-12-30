"""What ends the paper's body when something the reader could not otherwise see stands in it.

The paper carries no mark beside a value and no note about how FI got it. Six cases still matter to a reader: a printed value
outside the range the plan expected (FI kept it, :func:`core.result_checks.kept_bound_breaks`), a result whose check against a known answer did not pass and the study went on
(:func:`has_failed_check`) or a control of the plan that failed on the full run (:func:`has_failed_control`), a result that rests on an
equation not confirmed before the run (:func:`core.equation_tests.unconfirmed_marks`), a result from fewer runs than the plan
asked for (:func:`core.result_checks.fewer_runs_marks`), a curve or map FI left out of a figure the paper places because the
drawn values were not its record (:func:`has_left_out_figure`) and a statement the final claim check found unsupported that
stays in the paper (``claims`` of :data:`core.paper_facts.UNSUPPORTED_RECORD`). The first five are named, only the kinds that
occur, in a single sentence. It does not point to the quality report: a reader of the paper does not have it, and the
paragraph on the run says the outcome of each check. The statements are listed in the paper itself, each with its
reason (:func:`unsupported_list`): a reader who has only the paper could otherwise not know which they are, and took their
count for an admission of faults left in it. Both stand in FI's block ``{{quality_pointer}}`` (core/paper_facts.py
``BLOCK_NAMES``): put in after every write round and replaced, never repeated, and gone when the last case is gone.
QUALITY.md lists every value and statement it stands for.

This module builds the text and finds the place; the engine writes the file (``Engine._place_blocks``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import math_safe_cut as _math_safe

#: Where the engine keeps the sentence (the block's file, core/paper_facts.py ``_BLOCK_FILES``). Absent: no case.
FILE = Path(".fi") / "quality_pointer.md"

_PLACEHOLDER = re.compile(r"\{\{\s*quality_pointer\s*\}\}")
_BLOCK = re.compile(r"<!-- fi:fact-quality_pointer -->.*?<!-- /fi:fact-quality_pointer -->", re.S)
#: The sections that follow the paper's body: the reference list (and what a paper puts next to it).
_AFTER_BODY = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+)?(?:references?|bibliography|works cited|further reading|acknowledg)", re.I)


def _unsupported(quest_root: Path | str) -> list[dict[str, str]]:
    """The statements the last claim check left in the paper that it found unsupported (``claims`` of the record), each once."""
    from . import paper_facts as _facts

    try:
        record = json.loads((Path(quest_root) / _facts.UNSUPPORTED_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows: dict[str, dict[str, str]] = {}
    for c in (record.get("claims") if isinstance(record, dict) else None) or []:
        if not isinstance(c, dict):
            continue
        # The paper's own sentences are quoted; the check's words for a claim FI placed in none are not.
        quoted = [q if q[-1] in ".!?" else q + "." for x in c.get("sentences") or [] if (q := _facts._quoted_claim(x))]
        shown = " ".join(f'"{q}"' for q in dict.fromkeys(quoted)) or _facts._quoted_claim(c.get("claim"))
        if not shown:
            continue
        # ``said`` alone is written for a reader: ``evidence`` holds FI's own notes, and an older FI wrote no ``said``
        why = str(c.get("said") or "").strip()
        row = rows.setdefault(shown, {"shown": shown if shown[-1] in '".!?' else shown + ".", "why": why})
        if why and why not in row["why"]:  # one sentence that two claims are about
            row["why"] = f"{row['why'].rstrip('.')}. {why}"
    return list(rows.values())


def has_unsupported(quest_root: Path | str) -> bool:
    """Whether the last claim check left a statement in the paper it found unsupported (``claims`` of the record)."""
    return bool(_unsupported(quest_root))


#: A reason longer than this is cut after a whole sentence, or a whole word.
_WHY_CHARS = 300
#: What markdown would read as markup in a reason that is plain text, outside its formulas.
_MARKUP = re.compile(r"([\\*_~^`<>|#$\[\]])")
#: A source named by its number in the reference list, which a later change of the list can give to another source.
_BY_NUMBER = re.compile(r"(?:\b[Ss]ources?\s+)?(?<![\w\]])\[W?\d+(?:\s*[,;\u2013-]\s*W?\d+)*\]")


def _reason(why: str) -> str:
    """A reason as the paper prints it: on one line, cut when long, no source by its number, and no markup or placeholder
    outside its formulas."""
    why = " ".join(_math_safe.no_placeholder(why).split())
    why = _math_safe.outside_math(why, lambda part: _BY_NUMBER.sub("the cited source", part))
    if len(why) > _WHY_CHARS:
        head = why[:_WHY_CHARS]
        stop = max((m.end() for m in re.finditer(r"[.;](?= )", head)), default=0)
        stop = stop if stop > _WHY_CHARS // 3 else head.rfind(" ")
        why = _math_safe.head_before_math(why, stop).rstrip(" ,;:")
        why += "" if why.endswith(".") else " ..."
    return _math_safe.outside_math(why, lambda part: _MARKUP.sub(r"\\\1", part))


def unsupported_list(quest_root: Path | str) -> str:
    """The statements of the paper that its results and sources do not support, as a short list with the reason of each;
    ``""`` when there is none."""
    rows = _unsupported(quest_root)
    if not rows:
        return ""
    head = ("One statement of this paper is not supported by the study's results or the cited sources:" if len(rows) == 1 else
            "These statements of this paper are not supported by the study's results or the cited sources:")
    items = []
    for r in rows:
        why = _reason(r["why"])
        items.append(f"- {r['shown']}" + (f" {why[0].upper()}{why[1:]}{'' if why[-1] in '.!?' else '.'}" if why else ""))
    return head + "\n\n" + "\n".join(items)


def has_outside_range(quest_root: Path | str) -> bool:
    """Whether a quantity FI kept although its values break a range the plan expected is in the results (never one FI left
    out): FI's tables of every setting print every such value."""
    from . import result_checks as _checks

    try:
        return bool(_checks.kept_bound_breaks(quest_root))
    except Exception:  # noqa: BLE001 -- a record that cannot be read names no case
        return False


def _gone_on_without(quest_root: Path | str) -> list[dict[str, Any]]:
    """The known-answer checks the study went on without (``went_on`` of ``needs/ORACLE_CHECK.json``,
    core/accepted_checks.py): failed, in disagreement with the plan's own working, or not decided."""
    from . import accepted_checks as _accepted

    try:
        record = json.loads((Path(quest_root) / "needs" / _accepted.ORACLE_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(record, dict) or record.get("status") != _accepted.WENT_ON:
        return []
    return [e for e in record.get("went_on") or [] if isinstance(e, dict) and (e.get("name") or e.get("unmeasured"))]


def has_failed_check(quest_root: Path | str) -> bool:
    """Whether a known-answer check did not pass (it failed, or disagreed with the plan's own working) and the study went on,
    so the results are not checked against that known answer. One the trials could not decide is told apart
    (:func:`has_undecided_check`), as the paragraph on the run tells it."""
    return any(not e.get("undecided") for e in _gone_on_without(quest_root))


def has_undecided_check(quest_root: Path | str) -> bool:
    """Whether the study went on with a known-answer check its trials could not decide."""
    return any(e.get("undecided") for e in _gone_on_without(quest_root))


def has_failed_control(quest_root: Path | str) -> bool:
    """Whether a control of the plan (a setting whose answer is known before the run, core/controls.py) failed on the full
    run: a result checked against a known answer that did not pass, named by the same words. A control not decided is
    the quality report's only."""
    from . import controls as _controls

    try:
        return _controls.has_failed(quest_root)
    except Exception:  # noqa: BLE001 -- a record that cannot be read names no case
        return False


def has_unconfirmed_equation(quest_root: Path | str) -> bool:
    """Whether a result of the plan rests on an equation the test could not confirm before the run, and the study went on
    with it (:func:`core.equation_tests.unconfirmed_marks`; never a quantity FI left out)."""
    from . import equation_tests as _eq

    try:
        return bool(_eq.unconfirmed_marks(quest_root))
    except Exception:  # noqa: BLE001 -- a record that cannot be read names no case
        return False


def has_fewer_runs(quest_root: Path | str) -> bool:
    """Whether the run had fewer runs per setting than the plan's own minimum because the time allowed did not fit it
    (:func:`core.result_checks.fewer_runs_marks`)."""
    from . import result_checks as _checks

    try:
        return bool(_checks.fewer_runs_marks(quest_root))
    except Exception:  # noqa: BLE001 -- a record that cannot be read names no case
        return False


def has_left_out_figure(quest_root: Path | str, paper_md: str | None = None) -> str:
    """What FI left out of a figure the paper places because the drawn values were not its record (``left_out`` of the
    figure's call record, :func:`core.figure_text_check.quest_neutral_declared`): ``"curves"``, ``"maps"``, ``"curves and
    maps"``, or ``""`` when nothing was left out. ``paper_md``: the paper as it is being written (the figures it places),
    else the saved paper."""
    from . import figure_text_check as _ftc

    try:
        kinds = {f.get("kind") for f in _ftc.quest_neutral_declared(Path(quest_root), paper_md) if not f.get("drawn", True)}
    except Exception:  # noqa: BLE001 -- a record that cannot be read names no case
        return ""
    return " and ".join(w for k, w in (("curve", "curves"), ("image", "maps")) if k in kinds)


#: The words for what FI left out of a figure (:func:`has_left_out_figure`): a curve FI compared and found is not the result it
#: was drawn as; a map FI could not tie to the result it was drawn as.
_LEFT_OUT = {"curves": "Curves were left out of a figure because their values did not match the study's results.",
             "maps": "Maps were left out of a figure because their values could not be confirmed as the study's results.",
             "curves and maps": "Curves and maps were left out of a figure because their values could not be confirmed as the "
                                "study's results."}


#: The most results one kind of the sentence names.
_MOST_NAMED = 4


def _of(quest_root: Path | str, ids: Any) -> str:
    """The results ``ids`` as the sentence names them, in brackets, by the plan's labels (an identifier of the code as
    words); ``""`` for none, or for more than a sentence can name."""
    from . import paper_facts as _facts
    from . import results_by_setting as _rbs

    ids = [str(i) for i in ids]
    if not 0 < len(ids) <= _MOST_NAMED:
        return ""
    protocol = _facts.plan_protocol(quest_root)
    named = [label if (label := _rbs.plain_label(protocol, i)) != i else i.replace("_", " ") for i in ids]
    bare = [re.sub(r"\s*\([^()]*\)$", "", n) or n for n in named]  # without the unit a label ends with
    return " (" + "; ".join(bare if len(set(bare)) == len(bare) else named) + ")"


def _named_results(quest_root: Path | str) -> dict[str, str]:
    """Which results (or controls) the kinds of the sentence are about (:func:`_of`): it points to no list elsewhere, so it says
    which they are."""
    from . import equation_tests as _eq
    from . import result_checks as _checks

    from . import controls as _controls

    try:
        controls = [str(v.get("name") or "") for v in _controls.failed(_controls.last(_controls.read_record(quest_root)))]
        return {"range": _of(quest_root, _checks.kept_bound_breaks(quest_root)),
                "equation": _of(quest_root, _eq.unconfirmed_marks(quest_root)),
                # the checks before the run are named in the paragraph on the run; a control of the full run only here
                "failed_check": _of(quest_root, [c for c in controls if c])}
    except Exception:  # noqa: BLE001 -- a record that cannot be read names nothing
        return {}


def sentence(outside_range: bool, equation: bool = False, fewer_runs: bool = False, failed_check: bool = False,
             left_out: str = "", named: dict[str, str] | None = None, undecided_check: bool = False) -> str:
    """The sentence that says what the paper holds, for the kinds that occur, in this order: values outside the expected range, results whose check against a known answer did not pass (or, ``undecided_check``, could not be decided), results resting on an
    equation not confirmed before the run, results from fewer runs than planned, curves or maps left out of a figure
    (a sentence of its own; ``left_out``: what :func:`has_left_out_figure` gives). One kind is named plainly; several are a
    short list joined with commas and "and". ``named``: which results a kind is about (:func:`_named_results`). ``""`` when
    none occurs."""
    checked = " or ".join(w for on, w in ((failed_check, "did not pass"), (undecided_check, "could not be decided")) if on)
    kinds = [text for on, text in (
        (outside_range, "values that fell outside the range the study expected" + (named or {}).get("range", "")),
        (bool(checked), f"results whose check against a known answer {checked}" + (named or {}).get("failed_check", "")),
        (equation, "results that rest on an equation not confirmed before the run" + (named or {}).get("equation", "")),
        (fewer_runs, "results from fewer runs than planned")) if on]
    said = []
    if kinds:
        what = kinds[0] if len(kinds) == 1 else ", ".join(kinds[:-1]) + (", and " if len(kinds) > 2 else " and ") + kinds[-1]
        said.append(f"This paper includes {what}.")
    if left_out:
        said.append(_LEFT_OUT.get(left_out, _LEFT_OUT["curves"]))
    return " ".join(said)


def text(quest_root: Path | str, paper_md: str | None = None) -> str:
    """What FI's records call for now: the sentence, the list of unsupported statements, both, or ``""`` with no case.
    ``paper_md``: the paper as it is being written, whose figures decide whether a figure FI left something out of is in it
    (else the saved paper)."""
    said = sentence(has_outside_range(quest_root), has_unconfirmed_equation(quest_root), has_fewer_runs(quest_root),
                    has_failed_check(quest_root) or has_failed_control(quest_root), has_left_out_figure(quest_root, paper_md),
                    _named_results(quest_root), has_undecided_check(quest_root))
    return "\n\n".join(t for t in (said, unsupported_list(quest_root)) if t)


def in_paper(markdown: str) -> str:
    """What the paper carries now (the text of the filled block, on one line), ``""`` when it carries none."""
    m = re.search(r"<!-- fi:fact-quality_pointer -->(.*?)<!-- /fi:fact-quality_pointer -->", markdown, re.S)
    return " ".join(m.group(1).split()) if m else ""


def with_block(markdown: str) -> str:
    """``markdown`` with the placeholder ``{{quality_pointer}}`` on a line of its own at the end of the paper's body: right
    before the reference list (and what is put beside it), else at the end of the paper. Nothing is changed when the draft
    holds the block already, as a placeholder or filled in."""
    if _PLACEHOLDER.search(markdown) or _BLOCK.search(markdown):
        return markdown
    from . import best_design_report as _best

    lines = markdown.split("\n")
    level = _best.heading_level(markdown)
    hit = next((i for i, lv, t in _best._headings(lines) if lv <= level and _AFTER_BODY.match(t)), None)
    at = len(lines) if hit is None else _best._before_rule(lines, hit)
    return _best._insert_at(lines, at, ["{{quality_pointer}}"])
