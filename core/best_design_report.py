"""What a search for the best design hands over: the paper's *Best design found* section, one line for the person, and
the files to open.

The numbers come from FI's own record, never from the writer's memory: ``results/best_design.json`` (the search,
:mod:`core.optimise`) and ``needs/OPTIMUM_CHECK.json`` (the check at finer numerical settings, :mod:`core.optimum_check`).

* :func:`section` is the section the ENGINE puts into the paper after the writer has finished (:func:`mark_paper`,
  between ``<!-- fi:best-design -->`` markers, before the discussion): what was optimised, the baseline against the
  best design at every level of the numerical settings with the improvement and its numerical error, how the search
  ran (ending with FI's own account of what ran, :func:`search_account`, which the analysis, the writer, the claim
  check and the review are given too, :func:`account_note`), the check's verdict and each check in plain words, the
  target a person asked for and whether it was reached, and the limits of the result. Whatever the writer put between the markers is taken out first (:func:`without_block`).
  The writer is told the section is there (:func:`write_note`) and may discuss it, not restate its numbers or give a
  section of its own the same heading; when it does, FI's record goes at the end of the writer's section, under its
  heading, so the paper never has that heading twice.
* The numbers checks read the section like the rest of the paper: ``core/number_provenance.py`` is given the two
  records (:func:`records`), so every number in it traces to them. The claim check, which asks a model whether a
  sentence is grounded in the literature or the results, leaves the section out only when it is exactly the text FI
  writes (:func:`strip_for_checks`): it is FI's record, not a claim of the paper's.
* :func:`summary_line` is the ``[FI] best design:`` line the CLI prints and the VS Code chat shows; :func:`files` the
  files a person opens (``results/best_design.md``, the same text as a file of its own: :func:`write_readable`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from . import asked_results as _asked
from . import better_cases as _better
from . import optimise as _optimise
from . import optimise_search as _search
from . import optimum_check as _check
from .supplement import SHOWN as _SUPPLEMENT

BEGIN = "<!-- fi:best-design -->"
END = "<!-- /fi:best-design -->"
HEADING = "Best design found"
_OPENING = ("The numbers in this section are FI's own record of the search, every evaluation of it included, and of its "
            "check at finer numerical settings.")
# The same, when the section goes under a heading of the writer's own (:func:`mark_paper`): FI's record ends the section.
_OPENING_UNDER = ("The numbers from here to the end of this section are FI's own record of the search, every evaluation of "
                  "it included, and of its check at finer numerical settings.")
# The same in the paper, whose section is the short one: the record itself is in the supplement (:func:`supplement_text`).
_FULL_RECORD = f"The full record of the search is in the supplement (`{_SUPPLEMENT}`)."
_OPENING_SHORT = "The numbers in this section are read from the record of the search, not typed by the writer. " + _FULL_RECORD
_OPENING_SHORT_UNDER = ("The numbers from here to the end of this section are read from the record of the search, not typed by "
                        "the writer. " + _FULL_RECORD)
READABLE_PATH = Path("results") / "best_design.md"
PROGRESS_FIGURE = Path("figures") / "search_progress.png"

#: The verdict of the check, as the one line says it.
_VERDICT_SHORT = {
    "verified": "it holds at finer numerical settings",
    "improvement_not_shown": "the improvement is not shown at finer numerical settings",
    "infeasible": "no design meets every limit at finer numerical settings",
    "not_local_optimum": "a nearby design is better at finer numerical settings (the search had not finished)",
    "unverified": "not checked at finer numerical settings",
}
#: A check that ran the baseline and the best design at every finer level, a part of which could not be done (verdict
#: ``unverified``): said so, never "not checked".
_PARTLY = "checked at finer numerical settings, but not every part of the check could be done"


def _verdict_short(check: Any) -> str:
    """The check's verdict as the one line and the writer's note say it, in the headline's words (:func:`_partly`)."""
    check = check if isinstance(check, dict) else {}
    verdict = str(check.get("verdict") or "unverified")
    return _PARTLY if _partly(check) else _VERDICT_SHORT.get(verdict, verdict)


def _partly(check: dict[str, Any]) -> bool:
    """The check ran the best design at every finer level, but a part of it could not be done (``unverified``)."""
    chosen = check.get("best") if isinstance(check.get("best"), dict) else None
    return str(check.get("verdict") or "unverified") == "unverified" and _all_levels_ok(chosen) and _refined(check)


_CHECK_LABELS = {"refinement": "Finer settings", "constraints": "Limits", "improvement": "Better than the baseline",
                 "starts": "Starting points", "neighbourhood": "Nearby designs", "budget": "Search budget"}
_STATUS = {"passed": "passed", "failed": "not passed", "not_checked": "not checked"}
_STOPPED = {
    "budget": "its evaluation budget ran out",
    "share": "each starting point converged or used its share of the budget",
    "converged": "every starting point converged",
    "finished": "every combination was evaluated",
    "time": "the time limit set for the run was reached",
    "not_run": "it did not run: the search before it had stopped (its time limit, or every evaluation failed)",
    "failures": "the first evaluations all failed",
    "not_searched": "its first evaluation returned no objective, as the alternative searched before it did",
    "not_searched_time": "the time allowed fitted no search of it after the alternatives before it",
    "library_error": "the library's method stopped with an error",
    "target": "a design reached the target asked for",
    "no_effect": "its first designs, which between them changed every number of the design, all gave the baseline's results",
    "flat_objective": "its first designs across the whole range, which between them changed every number of the design, "
                      "all gave the baseline's objective or one of a few values",
    "stepped_objective": "its objective was counted in whole steps of one of its numerical settings, so it had no "
                         "direction to follow",
    "scan_unchanged": "its coarse scan found settings it compares that changed no result of the simulation",
    "design_unread": "its coarse scan's rows never used a design variable that FI's own call of the simulation at the "
                     "same setting used",
}


_NOT_BETTER_VERDICTS = frozenset({"improvement_not_shown", "infeasible", "not_local_optimum"})


def _better_shown(check: Any) -> bool:
    """The check's own record shows the best design better than the baseline at finer settings although its verdict is
    ``not_local_optimum``: a nearby design is better still (the search had not finished), which says the design is not
    the best nearby, not that it is no better than the baseline. Read from the check's ``improvement`` entry, so a
    summary without the per-check record is read as before."""
    if not isinstance(check, dict) or check.get("verdict") != "not_local_optimum":
        return False
    entry = (check.get("checks") or {}).get("improvement") if isinstance(check.get("checks"), dict) else None
    return isinstance(entry, dict) and entry.get("status") == _check.PASSED


def not_better_why(best_design: Any, optimum_check: Any) -> str:
    """Why FI's record says the search did not find a better design than the baseline, in plain words; ``""`` when it
    says nothing of the kind (no search, a better design, or a check that could not decide)."""
    if not isinstance(best_design, dict):
        return ""
    improvement = best_design.get("improvement")
    verdict = str((optimum_check or {}).get("verdict") or (best_design.get("check") or {}).get("verdict") or "")
    if verdict in _NOT_BETTER_VERDICTS and not _better_shown(optimum_check):
        says = str((optimum_check or {}).get("says") or (best_design.get("check") or {}).get("says") or "").strip()
        return f"FI's check of the best design at finer settings ended '{verdict.replace('_', ' ')}'" + (
            f" ({says[:160]})" if says else "")
    if best_design.get("best") is None and "best" in best_design:
        return "the search found no design that meets every limit, so there is no best design"
    if isinstance(improvement, dict) and improvement.get("better") is False:
        return "the search found no design better than the baseline"
    return ""


def search_outcome(best_design: Any, optimum_check: Any) -> str:
    """The first line of the section: what the search found against the baseline, said once by FI from its own record,
    in the words a scientist reads at a glance (no number: the table under it has them). ``""`` without a search.
    The design and the improvement are the ones the section reports (the check's, when it replaced the search's best:
    as :func:`summary_line`), and a verified improvement is worded as the check words it (:func:`core.optimum_check.verdict_phrase`).
    "Better" is the check's own test (``improvement.shown``: more than the plan's threshold or the numerical error of the
    two designs), never the sign of the difference. When the plan names designs to compare with (``known_designs``), the
    line also states the search's best against them (:func:`reference_outcome`)."""
    if not isinstance(best_design, dict):
        return ""
    if best_design.get("best") is None and "best" in best_design:
        return "The search found no design that meets every limit, so there is no best design."
    check = optimum_check if isinstance(optimum_check, dict) else (
        best_design.get("check") if isinstance(best_design.get("check"), dict) else {})
    against = reference_outcome(best_design, check)
    chosen = check.get("best") if isinstance(check.get("best"), dict) else None
    if against and chosen and chosen.get("reference"):
        # The design reported is one the plan names: said first, then how it stands against the baseline.
        return f"{against} {_baseline_outcome(best_design, check, subject='It')}".strip()
    return " ".join(x for x in (_baseline_outcome(best_design, check), against) if x)


def _baseline_outcome(best_design: dict[str, Any], check: dict[str, Any],
                      subject: str = "The best design the search found") -> str:
    """:func:`search_outcome`'s sentence about the baseline. ``subject``: ``"It"`` when the design reported is one the plan
    names (said in the sentence before)."""
    verdict = str(check.get("verdict") or "")
    named = subject != "The best design the search found"
    if _better_shown(check):
        return (f"{subject} is better than the baseline at finer numerical settings, but it is not the best design "
                "nearby: " + _VERDICT_SHORT["not_local_optimum"] + ".")
    if verdict in _NOT_BETTER_VERDICTS:
        return (f"{subject} is not shown to be better than the baseline" if named else
                "The search did not find a design shown to be better than the baseline") + (
            f" ({_VERDICT_SHORT.get(verdict, verdict)}).")
    chosen = check.get("best") if isinstance(check.get("best"), dict) else None
    imp = check.get("improvement") if chosen else best_design.get("improvement")
    value = imp.get("value") if isinstance(imp, dict) else None
    better = (value > 0 if _num(value) else imp.get("better") if isinstance(imp, dict) else None)
    if chosen and isinstance(imp, dict) and isinstance(imp.get("shown"), bool) and better is True and not imp["shown"]:
        # Ahead by less than the bar the check holds "better" to (the plan's threshold, or the numerical error of the two
        # designs; with randomness, the lower end of the interval): not shown to be better.
        return (f"{subject} is not shown to be better than the baseline." if named else
                "The search did not find a design shown to be better than the baseline.")
    if better is False:
        if named:
            return f"{subject} is no better than the baseline."
        # FI's own count says the search that gave the best evaluated only its start: said so, never "the best design found"
        # (unless the check reported another design, which the section then reports).
        only = (_search.record_only_start(best_design) if _search.reported_design(check)[0] is None else None)
        return ("The search did not find a design better than the baseline; " + (
            f"{_search.only_start_says(only, best_design.get('best'))}." if only is not None
            else "the best design found is no better than it."))
    if better is True:
        phrase = _check.verdict_phrase(verdict, check.get("improvement")) if verdict in _check.VERDICTS else ""
        if _partly(check):
            # The check ran at every finer level; a part of it could not be done (it says which): not "could not be checked".
            phrase = _PARTLY
        return f"{subject} is better than the baseline" + (f" ({phrase})." if phrase else ".")
    return ""


def _refined(check: dict[str, Any]) -> bool:
    """The check ran the designs at finer numerical settings (the plan names one): its own word, not the count of levels
    (a plan that names none has one level, the same settings again)."""
    settings = check.get("settings") if isinstance(check.get("settings"), dict) else {}
    refinement = (check.get("checks") or {}).get("refinement") if isinstance(check.get("checks"), dict) else None
    return bool(settings.get("named")) or (isinstance(refinement, dict) and refinement.get("status") == _check.PASSED)


def _all_levels_ok(chosen: Any) -> bool:
    status = chosen.get("status") if isinstance(chosen, dict) else None
    return isinstance(status, list) and bool(status) and all(x == "ok" for x in status)


def describe_named(design: Any, baseline: Any) -> str:
    """FI's own description of a design the plan names: its design-variable values, said against the baseline's (the
    plan's own label for it is never the description)."""
    design = design if isinstance(design, dict) else {}
    baseline = baseline if isinstance(baseline, dict) else {}
    moved = [f"{k} = {_fmt(v)}" for k, v in design.items() if k not in baseline or not _alike(baseline[k], v)]
    return "the baseline's design with " + ", ".join(moved) if moved else "the baseline's design"


def _alike(a: Any, b: Any) -> bool:
    if _num(a) and _num(b):
        return abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(a)), abs(float(b)))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_alike(x, y) for x, y in zip(a, b))
    return a == b


def _named_here(best_design: dict[str, Any]) -> list[dict[str, Any]]:
    """The designs the plan names that the search evaluated at the reported design's alternative (all of them for a
    study that compares none), as ``results/best_design.json`` has them."""
    level = (best_design.get("best") or {}).get("level") if isinstance(best_design.get("best"), dict) else None
    return [e for e in best_design.get("references") or [] if isinstance(e, dict) and e.get("used")
            and e.get("evaluated") and (not level or e.get("level") in (None, level))]


def reference_outcome(best_design: Any, optimum_check: Any) -> str:
    """The search's best design against the designs the plan names, in FI's numbers only and by the check's own test
    (``references`` of the check: the difference more than the plan's threshold or the numerical error of the two
    designs); each named design by its values (:func:`describe_named`). A named design the check reports says so, with the
    check's own reason (``reported_because``); one the search itself found best is said to be that design, never compared
    with itself. ``""`` when the plan names none, or none was evaluated. The check not finished: the comparison at the
    search's settings, said so."""
    if not isinstance(best_design, dict):
        return ""
    check = optimum_check if isinstance(optimum_check, dict) else {}
    base = (best_design.get("baseline") or {}).get("design") or {}
    sign = _sign(best_design)
    entries = [r for r in check.get("references") or [] if isinstance(r, dict)]
    search_best = best_design.get("best") if isinstance(best_design.get("best"), dict) else None
    reported = next((r for r in entries if r.get("reported")), None)
    if reported is not None and reported.get("search_pick"):
        return f"The best design the search found is the design the plan names ({describe_named(reported.get('design'), base)})."
    if reported is not None and reported.get("candidate"):
        # One of the search's own best designs, reported in place of the search's pick (the section says why).
        return (f"The design reported is one the search found, and the plan names it "
                f"({describe_named(reported.get('design'), base)}).")
    judged = [r for r in entries if isinstance(r.get("against"), dict)]
    chosen = check.get("best") if isinstance(check.get("best"), dict) else {}
    if reported is not None and chosen.get("only_named") == "no_value":
        # The check's verdict is this design's: no design the search found gave a value at the finest settings.
        return (f"The only design evaluated at the finest settings beside the baseline is one the plan names, "
                f"{describe_named(reported.get('design'), base)}; no design the search found could be evaluated there.")
    if reported is not None and chosen.get("only_named"):
        # The check's verdict is this design's: no design the search found meets every limit at the finest settings.
        return (f"The design that meets every limit at the finest settings is one the plan names, "
                f"{describe_named(reported.get('design'), base)}; no design the search found meets them.")
    if reported is not None and not isinstance(reported.get("against"), dict):
        because = str(reported.get("reported_because") or "")
        name = describe_named(reported.get("design"), base)
        return (f"{because[0].upper()}{because[1:]}; the design reported is one the plan names, {name}." if because
                else f"The design reported is one the plan names, {name}.")
    if judged:
        ref = reported if reported is not None else min(judged, key=lambda r: sign * r["against"]["value"])
        a = ref["against"]
        name = describe_named(ref.get("design"), base)
        bar = (f"the plan's threshold {_fmt(a['bar'])}" if a.get("rule") == "plan" else f"numerical error {_fmt(a['bar'])}"
               if _num(a.get("bar")) else "numerical error not estimated")
        why = f"; {a['why']}" if a.get("why") else ""
        if a.get("search_better"):
            return f"The best design the search found is better than {name}, by {_fmt(a['gap'])}."
        if a.get("reference_better") and reported is ref:
            return (f"The search found no design better than {name}: that design is better than the best design found, "
                    f"by {_fmt(-a['gap'])} ({bar}), and is the one reported.")
        if _num(a.get("gap")) and a["gap"] <= 0:
            tail = "that design is the one reported" if reported is ref else "the search's best is the one reported"
            return (f"The search found no design better than {name} ({_fmt(abs(a['gap']))} apart at the finest settings, "
                    f"{bar}{why}); {tail}.")
        return (f"The search found no design shown to be better than {name} ({_fmt(a['gap'])} apart at the finest "
                f"settings, {bar}{why}); the search's best is the one reported.")
    if search_best is None or not _num(search_best.get("objective")):
        return ""
    found = next((e for e in entries if e.get("search_pick")), None)
    if found is None:
        found = next((e for e in _named_here(best_design) if isinstance(e.get("design"), dict)
                      and _alike_designs(e["design"], search_best.get("design"))), None)
    if found is not None:
        return f"The best design the search found is the design the plan names ({describe_named(found.get('design'), base)})."
    here = [e for e in _named_here(best_design) if e.get("status") == "ok" and e.get("feasible") and _num(e.get("objective"))]
    if not here:
        return ""
    ref = min(here, key=lambda e: sign * e["objective"])
    name = describe_named(ref.get("design"), base)
    gap = sign * (ref["objective"] - search_best["objective"])
    left = next((str(r.get("why")) for r in entries if r.get("why")), "")
    unfinished = (f"at the search's settings (not compared at finer settings: {left})" if left else
                  "at the search's settings (not compared at finer settings)")
    if gap > 0:
        return f"The best design the search found is better than {name} {unfinished}; the design reported is the search's."
    return f"The search found no design better than {name} {unfinished}; the design reported is the search's."


def _alike_designs(a: Any, b: Any) -> bool:
    return (isinstance(a, dict) and isinstance(b, dict) and set(map(str, a)) == set(map(str, b))
            and all(_alike(a[k], b[k]) for k in a))


def flat_went_on(ev: dict[str, Any]) -> str:
    """The search's objective did not move, and the search went on (``flat_objective`` recorded, not stopped: the plan
    was already revised for it, or no revision was left): one plain clause, or empty."""
    fact = ev.get("flat_objective") if isinstance(ev, dict) else None
    if not isinstance(fact, dict) or fact.get("stopped", True):
        return ""
    if fact.get("values"):
        levels = ", ".join(_fmt(level[0]) for level in fact["values"])
        return (f"the objective moved only between a few values: the first {fact.get('designs')} designs across the whole "
                f"range of the design gave only {levels}, and the search went on to its budget")
    return (f"the objective did not move: the first {fact.get('designs')} designs across the whole range of the design "
            f"all gave {_fmt(fact.get('objective'))}, as the starting design did, and the search went on to its budget")


def stepped_went_on(ev: dict[str, Any]) -> str:
    """The search recorded that many of its objective's values were whole multiples of the step of one of its numerical
    settings, and went on (``stepped_objective`` recorded, not stopped: the simulation was already sent back for it once):
    one plain clause, or empty. The clause says what the record counted and no more: FI's record shows how many values
    sat on the step, not that the objective moves only in those steps."""
    fact = ev.get("stepped_objective") if isinstance(ev, dict) else None
    if not isinstance(fact, dict) or fact.get("stopped", True):
        return ""
    unit = f" {fact.get('unit')}" if fact.get("unit") else ""
    return (f"{fact.get('on_step')} of the {fact.get('nonzero')} values of the objective other than zero among the "
            f"first {fact.get('designs')} designs across the whole range were whole multiples of {fact.get('setting')} "
            f"({_fmt(fact.get('step'))}{unit}, the step the search ran it at), and the search went on to its budget")


def _num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _printed(value: float, digits: int) -> str:
    """A float printed to ``digits`` significant digits, as :func:`_fmt` prints one at 4: whole, or ``0`` for a value that
    rounds to nothing."""
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    text = f"{value:.{digits}g}"
    return "0" if float(text) == 0.0 else text


def _fmt(value: Any) -> str:
    """A number as the paper prints it. A negative zero (``-0.0``, what ``0 - 0`` or ``-1 * 0`` gives, and what a tiny
    negative becomes once rounded) is printed as ``0``: no reader means anything by the sign of nothing."""
    if isinstance(value, float):
        return _printed(value, 4)
    if isinstance(value, list):  # an array design variable: short ones in full, long ones by their first values
        leaves = [x for item in value for x in (item if isinstance(item, list) else [item])]
        if len(leaves) > 16:
            return "[" + ", ".join(_fmt(x) for x in leaves[:8]) + f", ... ({len(leaves)} values)]"
        return "[" + ", ".join(_fmt(x) for x in value) + "]"
    return str(value)


#: The search methods FI has, as a scientist reads them. The paper names what the method does, never FI's identifier.
_METHOD_NAMES = {
    "bounded_local": "a local search inside the ranges, from several starting points",
    "global_then_local": "a search over the whole range first, then a local search from the best point found",
    "exhaustive": "every combination evaluated",
    "scan": "a coarse scan of the design space",
}
_LIBRARY_METHOD = re.compile(r"^(scipy|optuna):([A-Za-z][A-Za-z0-9_.-]*)$")


def method_name(method: Any) -> str:
    """The plain-language name of a search method id (``bounded_local``, ``scipy:differential_evolution``, ...), a
    neutral phrase for one this function does not know (an id is never printed in the paper)."""
    key = str(method or "").strip()
    if key in _METHOD_NAMES:
        return _METHOD_NAMES[key]
    library = _LIBRARY_METHOD.match(key)
    if library:
        where = "SciPy" if library.group(1) == "scipy" else "Optuna"
        return f"the {library.group(2)} method of {where}"
    return "a search method chosen for this study"


#: The local searches of FI's own search (:func:`core.optimise_search.local_search`), by the names the field gives them.
_LOCAL_NAMES = {"cma": "a CMA-ES (covariance matrix adaptation evolution strategy)", "simplex": "a Nelder-Mead simplex"}


def ran_as(best: dict[str, Any], block: dict[str, Any] | None) -> str:
    """The method the search ran with; for FI's own search, by the names the field gives its parts and with the designs it
    began from (``optimise_search._Search._global_then_local`` and ``_starting_points``): a reader cannot repeat "a local
    search", and a writer who is told no name takes the one the plan's text gives. Evaluations added after the first result
    begin with a simplex from the best design, whichever method ran before (``_Search._round``). :func:`method_name` alone
    when no local search began."""
    used, ev = str((best.get("method") or {}).get("used") or ""), best.get("evaluations") or {}
    starts = best.get("starts")
    if not isinstance(block, dict) or not starts:
        return method_name(used)
    local = _search.local_search(block, used) if used in _METHOD_NAMES else None
    levels = [x for x in (best.get("compared") or {}).get("levels") or [] if isinstance(x, dict)]
    # The rounds of a continued search that ran, and the starts before them (not known of a record without the count).
    added = [r for r in best.get("continued") or [] if isinstance(r, dict) and int(r.get("evaluations") or 0) > 0]
    first = len(starts) - sum(int(r["starts"]) for r in added) if all("starts" in r for r in added) else 0
    said = method_name(used)
    if local and used == "global_then_local" and len(levels) < 2:
        said = ("a coarse scan of the designs" if ev.get("scan") else "differential evolution over the whole range of the designs"
                ) + f", then {_LOCAL_NAMES[local]} from the best of them"
    elif local:
        named = " designs the plan names and" if best.get("references") else ""
        others = "the best designs of the coarse scan or designs" if ev.get("scan") else "designs"
        said = f"{_LOCAL_NAMES[local]} that began at the baseline" + (
            f" and, with evaluations left, at{named} {others} spread over the ranges" if first > max(len(levels), 1) else "")
        said += ", for each alternative on its own" if len(levels) > 1 else ""
    if added and local != "simplex":
        said += f", and {_LOCAL_NAMES['simplex']} from the best design with the evaluations added after the first result"
    return said


def _plain(text: Any) -> str:
    """``text`` with every method id in it replaced by its plain name."""
    out = str(text or "")
    for key in sorted(_METHOD_NAMES, key=len, reverse=True):
        out = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(key) + r"(?![A-Za-z0-9_])", _METHOD_NAMES[key], out)
    return _LIBRARY_METHOD.sub(lambda m: method_name(m.group(0)), out)


def _design(design: dict[str, Any] | None) -> str:
    return ", ".join(f"{k} = {_fmt(v)}" for k, v in (design or {}).items())


def _settings(settings: dict[str, Any] | None) -> str:
    return ", ".join(f"{k} = {_fmt(v)}" for k, v in (settings or {}).items())


def _check_who(check: dict[str, Any] | None) -> str:
    """FI's check, named by what it did: at finer settings, unless its record says the plan named no numerical setting
    (``settings.named`` false: it evaluated the designs again at the search's own settings). Named as the best design's:
    "FI's check at finer settings" is what a writer calls the study's own check (core/refinement_check.py)."""
    settings = (check or {}).get("settings")
    return ("FI's check" if isinstance(settings, dict) and settings.get("named") is False
            else "FI's check of the best design at finer settings")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def records(quest_root: Path) -> dict[str, Any]:
    """``{"best_design": results/best_design.json, "optimum_check": needs/OPTIMUM_CHECK.json}`` as FI wrote them (each
    ``None`` when missing): what the paper's section is built from, and what the numbers checks trace it to."""
    root = Path(quest_root)
    return {"best_design": _read_json(root / _optimise.BEST_PATH), "optimum_check": _check.read(root)}


def _sign(best: dict[str, Any]) -> float:
    return 1.0 if str((best.get("objective") or {}).get("direction") or "minimise") == "minimise" else -1.0


#: What the section says of a picked value FI's check evaluated again (:func:`_again`), by the check's own settings,
#: when the check's rows of that design are printed beside it (the objective's table).
AGAIN_FINER = "evaluated again at finer settings by the check (see its rows)"
AGAIN_SAME = "evaluated again at the same settings by the check"
NOT_AGAIN = "not evaluated again"


def _ledger_rows(quest_root: Path, best: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The search's evaluation rows from its ledger, only when the ledger is the one the record names (its SHA-256,
    ``ledger_sha256``); ``None`` otherwise or when it cannot be read. For a record written before FI kept its fact of each
    pick (``picked``)."""
    sha = best.get("ledger_sha256")
    if not isinstance(sha, str) or not sha:
        return None
    try:
        data = (Path(quest_root) / str(best.get("ledger") or _optimise.LEDGER_PATH.as_posix())).read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != sha:
        return None
    rows = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("event") == "evaluation":
            rows.append(row)
    return rows


def _protocol_facts(quest_root: Path) -> tuple[bool, str | None]:
    """For a record without FI's fact: ``(the quest's frozen protocol declares the search's objective exact, the name FI
    keeps the objective's own error under or None)`` (core/optimise_search.py ``objective_exact``, ``error_names``: a
    result the plan declares under that name is never read as one evaluation's error)."""
    try:
        from . import frozen_protocol as _frozen

        protocol = _frozen.protocol_of(Path(quest_root))
        return _search.objective_exact(protocol), next(iter(_search.error_names(protocol)), None)
    except Exception:  # noqa: BLE001 -- a protocol FI cannot read declares nothing exact and names no error
        return False, None


def picked_facts(quest_root: Path, best: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any], bool]:
    """``(the best design's fact, {alternative key: its fact}, exact)``: what each picked value was picked among
    (core/optimise_search.py ``picked_value``), as the search's record keeps it (``picked``) or, for a record written
    before FI kept it, from the search's own ledger when that ledger is the one the record names
    (core/optimise_search.py ``record_picked``, the rule run.log follows too). ``exact``: the plan declares the objective
    exact. A value with neither has no fact (``None``)."""
    winner, by_level = _search.record_picked(best)
    exact = any(isinstance(f, dict) and f.get("exact") for f in [winner, *by_level.values()])
    if _search.record_lacks_picked(best):
        declared_exact, error = _protocol_facts(quest_root)
        rows = _ledger_rows(quest_root, best)
        if rows is not None:
            winner, by_level = _search.record_picked(best, rows, error)
        exact = exact or declared_exact
    return winner, by_level, exact


def _check_values(entry: Any, design: Any) -> list[Any]:
    """The check's values of ``design`` (coarse to fine) in one entry of its record, ``[]`` when the entry is of another
    design or holds none."""
    if not (isinstance(entry, dict) and isinstance(entry.get("design"), dict)
            and _search._alike(entry["design"], design)):
        return []
    values = list((entry.get("objective") or {}).get("check") or [])
    return values if any(_num(v) for v in values) else []


_ORDINAL = ("first", "second", "third", "fourth", "fifth")


def _again(check: Any, design: Any, *, winner: bool, level: Any = None, unit: str = "") -> str:
    """Whether FI's check evaluated that same design again, as its own record says. The winner, when it is the design the
    check reports (``best``, not another design and not one the plan names): its rows are in the objective's table
    beside it, "(see its rows)". Any other design whose value the check's record holds (the search's pick: its entry of
    the check's ``candidates``, or its ``baseline`` when the pick is the baseline design; an alternative: its own entry
    of the check's comparison of the alternatives): that value
    on its line, at the level it has ("evaluated again by the check: X at the finest settings", "... at the first finer
    settings only" when the finest has none). "Not evaluated again" only when the record holds no value of it."""
    if not isinstance(check, dict) or not isinstance(design, dict):
        return NOT_AGAIN
    named = bool((check.get("settings") or {}).get("named"))
    if winner:
        best = check.get("best") if isinstance(check.get("best"), dict) else None
        if (best is not None and not best.get("replaces_search_best") and not best.get("reference")
                and _check_values(best, design)):
            return AGAIN_FINER if named else AGAIN_SAME
        # the check's candidates carry no alternative: only the pick's own design is read there; a pick that is the
        # baseline design is the check's baseline entry (core/optimum_check.py ``candidates`` leaves the baseline out)
        entries = [*(check.get("candidates") or []), check.get("baseline")]
    else:
        alts = check.get("alternatives") if isinstance(check.get("alternatives"), dict) else {}
        entries = [a for a in (alts.get("against") or []) if alts.get("checked") and isinstance(a, dict)
                   and _search.level_key(a.get("level")) == _search.level_key(level)]
    values = next((v for v in (_check_values(e, design) for e in entries) if v), [])
    return _again_words(values, named, unit) if values else NOT_AGAIN


def _again_words(values: list[Any], named: bool, unit: str = "") -> str:
    """The check's last value of a design and the settings it is at, as the line of that design says it."""
    u = f" {unit}" if unit else ""
    last = max(i for i, v in enumerate(values) if _num(v))
    if not named:
        where = "at the same settings"
    elif last == len(values) - 1:
        where = "at the finest settings"
    else:
        where = f"at the {_ORDINAL[last] if last < len(_ORDINAL) else f'{last + 1}th'} finer settings only"
    return f"evaluated again by the check: {_fmt(values[last])}{u} {where}"


def _own_value(check: Any, design: Any, *, level: Any = None, unit: str = "") -> str:
    """What FI's check measured of the best design itself, as ``_again`` says it but with the value even where its rows
    are printed beside the pick (the pick is the largest or smallest of many evaluations, so its own value is another
    number); ``""`` when the check holds none."""
    best = check.get("best") if isinstance(check, dict) and isinstance(check.get("best"), dict) else None
    if (best is not None and not best.get("replaces_search_best") and not best.get("reference")
            and (values := _check_values(best, design))):
        return _again_words(values, bool((check.get("settings") or {}).get("named")), unit)
    said = _again(check, design, winner=True, level=level, unit=unit)
    return "" if said == NOT_AGAIN else said


def _listed(values: list[str]) -> str:
    return values[0] if len(values) == 1 else ", ".join(values[:-1]) + " and " + values[-1]


def fresh_sentences(check: Any, top: Any, unit: str = "") -> list[str]:
    """What the section says of the search's best design run again at the search's settings on new random numbers (FI's
    check, ``search_best.fresh``; core/optimum_check.py): the values, as they are and with their mean (a few runs are no
    error estimate), when they print differently from each other or their mean prints differently from the search's value;
    and, when the check found the error the simulation returned with each of them contradicted
    (``zero_error_contradicted``), the values always, at as many digits as it takes for them to print differently, and
    that this error is contradicted, with how far apart the values printed are. ``[]`` when the check holds no such runs
    of ``top`` (the search's best design)."""
    search_best = (check or {}).get("search_best") if isinstance(check, dict) else None
    fresh = (search_best or {}).get("fresh") if isinstance(search_best, dict) else None
    if not (isinstance(fresh, dict) and isinstance(top, dict) and isinstance(top.get("design"), dict)
            and isinstance(search_best.get("design"), dict) and _search._alike(search_best["design"], top["design"])):
        return []
    values = [float(v) for v in fresh.get("values") or [] if _num(v)]
    if not values or not _num(fresh.get("mean")):
        return []
    u = f" {unit}" if unit else ""
    mean, search = float(fresh["mean"]), top.get("objective")
    contradicted = bool(fresh.get("zero_error_contradicted"))
    # What the table prints decides: values that print alike beside a mean that prints as the search's value say nothing.
    if not (contradicted or len({_fmt(v) for v in values}) > 1 or (_num(search) and _fmt(mean) != _fmt(float(search)))):
        return []
    shown, digits = _shown(values, contradicted)
    sets = int(fresh.get("search_runs") or 1)
    used = "the one set of random numbers" if sets == 1 else f"the {sets} sets of random numbers"
    out = [f"The same design run again on {len(values)} new sets of random numbers at the search's settings gave "
           f"{_listed(shown)}{u} (mean {_printed(mean, digits)}{u}); the search's value was found on {used} it used for "
           "every design."]
    if contradicted:
        how = "as 0" if _check.returned_as_zero(fresh.get("returned_errors")) else "as too small to move a printed digit"
        out.append(f"The error the simulation returned {how} with each of these values is contradicted by FI's runs of "
                   f"the same design on new random numbers: they are {_apart(shown)}{u} apart.")
    return out


def _shown(values: list[float], contradicted: bool) -> tuple[list[str], int]:
    """``values`` as printed, and the digits they are printed at: 4, and, when the check found them to differ
    (``contradicted``), as many more as it takes for every two values further apart than half the last digit run.log
    prints (:data:`core.optimum_check.FRESH_DIGITS` significant digits, the digit the check judges by) to print
    differently, never more than one digit past run.log's: values closer than that (float noise) may print alike."""
    digits = 4
    if contradicted:
        half = _search._rounding(sum(values) / len(values), _check.FRESH_DIGITS)
        apart = [(a, b) for i, a in enumerate(values) for b in values[i + 1:] if abs(a - b) > half]
        while digits <= _check.FRESH_DIGITS and any(_printed(a, digits) == _printed(b, digits) for a, b in apart):
            digits += 1
    return [_printed(v, digits) for v in values], digits


def _apart(shown: list[str]) -> str:
    """How far apart the values printed are, read from what is printed."""
    return _fmt(max(float(s) for s in shown) - min(float(s) for s in shown))


def contradicted_error_note(quest_root: Path) -> str:
    """One sentence for FI's record of the run (core/disclosure.py ``run_record``, printed in QUALITY.md): the error the
    simulation returned with each run of the search's best design on new random numbers at the search's settings is
    contradicted by those runs (FI's check, ``search_best.fresh.zero_error_contradicted``), with the values, as the paper's
    section says it (:func:`fresh_sentences`); it stands on its own, so it names the values itself. ``""`` otherwise, and
    when the check is not of this search's best design."""
    rec = records(quest_root)
    best, check = rec["best_design"], rec["optimum_check"]
    top = (best or {}).get("best") if isinstance(best, dict) else None
    search_best = (check or {}).get("search_best") if isinstance(check, dict) else None
    fresh = (search_best or {}).get("fresh") if isinstance(search_best, dict) else None
    if not (isinstance(fresh, dict) and fresh.get("zero_error_contradicted") and isinstance(top, dict)
            and isinstance(top.get("design"), dict) and isinstance(search_best.get("design"), dict)
            and _search._alike(search_best["design"], top["design"])):
        return ""
    values = [float(v) for v in fresh.get("values") or [] if _num(v)]
    if len(values) < 2:
        return ""
    objective = best.get("objective") or {}
    quantity = str(objective.get("quantity") or "the objective")
    unit = str(objective.get("unit") or "")
    u = f" {unit}" if unit else ""
    shown, _digits = _shown(values, True)
    how = "as 0" if _check.returned_as_zero(fresh.get("returned_errors")) else "as too small to move a printed digit"
    return (f"The error the simulation returned {how} for {quantity} is contradicted by FI's runs of the search's best "
            f"design on {len(values)} new sets of random numbers at the search's settings: they gave {_listed(shown)}{u}, "
            f"{_apart(shown)}{u} apart.")


def _variables_table(block: dict[str, Any] | None, baseline: dict[str, Any], chosen: dict[str, Any]) -> list[str]:
    variables = [v for v in ((block or {}).get("design_variables") or []) if isinstance(v, dict) and v.get("name")]
    names = [str(v["name"]) for v in variables] or list(dict.fromkeys([*baseline, *chosen]))
    by_name = {str(v["name"]): v for v in variables}
    rows = ["| Design variable | Range | Baseline | Best design |", "|---|---|---|---|"]
    for name in names:
        v = by_name.get(name) or {}
        unit = f" ({v['unit']})" if v.get("unit") else ""
        if isinstance(v.get("shape"), list):
            shape = "x".join(str(n) for n in v["shape"])
            allowed = (f"an array, {shape}; each element {_fmt(v['low'])} to {_fmt(v['high'])}"
                       if _num(v.get("low")) and _num(v.get("high")) else f"an array, {shape}; each element in its own range")
        elif isinstance(v.get("values"), list):
            allowed = "one of " + ", ".join(_fmt(x) for x in v["values"])
        elif _num(v.get("low")) and _num(v.get("high")):
            allowed = f"{_fmt(v['low'])} to {_fmt(v['high'])}"
        else:
            allowed = ""
        rows.append(f"| {name}{unit} | {allowed} | {_fmt(baseline.get(name, ''))} | {_fmt(chosen.get(name, ''))} |")
    return rows


def _objective_rows(best: dict[str, Any], check: dict[str, Any] | None, quantity: str, unit: str, *, pick: bool = False,
                    short: bool = False) -> list[str]:
    """Baseline against best design at the search's settings and at each finer level; the improvement at the search's
    and at the finest settings (with its numerical error, or its 95% interval with randomness). ``pick``: the best's value
    at the search's settings is the largest or smallest of several evaluations with an error, so its difference from one
    evaluation of the baseline is not an improvement and its cell is left empty. ``short``: the table of the paper's body,
    which names no numerical setting by its name in the code and, when the check evaluated both designs again, leaves out a
    value that is a pick: it is no measurement of its design."""
    u = f" {unit}" if unit else ""
    search_best = best.get("best") or {}
    search_base = best.get("baseline") or {}
    imp = best.get("improvement") or {}
    chosen = (check or {}).get("best") if isinstance((check or {}).get("best"), dict) else None
    if chosen and chosen.get("replaces_search_best"):
        # The design reported is not the search's own best: its row is the reported design's, at the search's settings.
        search_best = {"objective": (chosen.get("objective") or {}).get("search")}
        imp = {"value": ((check or {}).get("improvement") or {}).get("search")}
    search_settings = best.get("search_settings") or {}
    rows = [f"| {quantity}{f' ({unit})' if unit else ''} | Baseline | Best design | Improvement over the baseline |",
            "|---|---|---|---|"]
    where = f" ({_settings(search_settings)})" if search_settings and not short else ""
    measured = [((check or {}).get(k) or {}).get("objective") or {} for k in ("baseline", "best")]
    again = any(_num(b) and _num(c) for b, c in zip(*(m.get("check") or [] for m in measured)))  # both designs, side by side
    if not (short and pick and again):
        rows.append(f"| at the search's settings{where} | {_fmt(search_base.get('objective', ''))} | "
                    f"{_fmt(search_best.get('objective', ''))} | "
                    f"{_fmt(imp['value']) + u if _num(imp.get('value')) and not pick else ''} |")
    if not check or not isinstance(check.get("best"), dict):
        return rows
    levels = (check.get("settings") or {}).get("levels") or []
    named = bool((check.get("settings") or {}).get("named"))
    b_vals = ((check.get("baseline") or {}).get("objective") or {}).get("check") or []
    c_vals = ((check["best"].get("objective") or {}).get("check")) or []
    cimp = check.get("improvement") or {}
    for i in range(max(len(b_vals), len(c_vals))):
        finest = i == max(len(b_vals), len(c_vals)) - 1
        step = "the finest" if finest else f"the {_ORDINAL[i]} finer" if short and i < len(_ORDINAL) else "finer"
        label = ("at the same settings again" if not named else f"at {step} settings" + (
            "" if short else f" ({_settings(levels[i] if i < len(levels) else {})})"))
        improvement = ""
        if finest and _num(cimp.get("value")):
            sizes = [abs(v[i]) for v in (b_vals, c_vals) if i < len(v) and _num(v[i])]
            nothing = abs(cimp["value"]) <= 1e-12 * max(sizes, default=0.0)  # the rounding of the two values, not a difference
            improvement = f"{_fmt(0.0 if nothing else cimp['value'])}{u}"
            interval = cimp.get("interval") or {}
            if _num(interval.get("ci_lower")) and _num(interval.get("ci_upper")):
                improvement += f" (95% interval {_fmt(interval['ci_lower'])} to {_fmt(interval['ci_upper'])}{u})"
            elif _num(cimp.get("numerical_error")):
                improvement += f" ± {_fmt(cimp['numerical_error'])}{u} (numerical error of the two designs)"
        b = b_vals[i] if i < len(b_vals) else None
        c = c_vals[i] if i < len(c_vals) else None
        rows.append(f"| {label} | {_fmt(b) if _num(b) else 'no value'} | {_fmt(c) if _num(c) else 'no value'} | "
                    f"{improvement} |")
    return rows


def _limit_rows(check: dict[str, Any] | None, best: dict[str, Any]) -> list[str]:
    """Each limited quantity, baseline against best design, at the finest settings (else at the search's)."""
    chosen = (check or {}).get("best") if isinstance((check or {}).get("best"), dict) else None
    base = (check or {}).get("baseline") if chosen else None
    c_values = (chosen or {}).get("constraints") or ((best.get("best") or {}).get("constraints") or {})
    b_values = (base or {}).get("constraints") or ((best.get("baseline") or {}).get("constraints") or {})
    names = [n for n in dict.fromkeys([*c_values, *b_values])]
    if not names:
        return []
    where = "the finest settings" if chosen else "the search's settings"
    rows = [f"| Limited quantity (at {where}) | Baseline | Best design |", "|---|---|---|"]
    for name in names:
        bv, cv = b_values.get(name), c_values.get(name)
        limit = cv.get("limit") if isinstance(cv, dict) else None
        if limit:
            name = f"{name} (limit {limit})"
        if isinstance(cv, dict):
            cv = cv.get("value")
        if isinstance(bv, dict):
            bv = bv.get("value")
        rows.append(f"| {name} | {_fmt(bv) if _num(bv) else ''} | {_fmt(cv) if _num(cv) else ''} |")
    return rows


def _named_rows(best: dict[str, Any], check: dict[str, Any] | None, quantity: str, unit: str) -> list[str]:
    """The designs the plan names, each by FI's own description (its values against the baseline's), with FI's values of
    it at the search's settings and at the finest; the plan's own label only in its column, headed as the plan's."""
    here = _named_here(best)
    if not here:
        return []
    base = (best.get("baseline") or {}).get("design") or {}
    checked = {json.dumps(r.get("design"), sort_keys=True, default=str): r for r in (check or {}).get("references") or []
               if isinstance(r, dict)}
    u = f" ({unit})" if unit else ""
    rows = [f"| Design the plan names | The plan's description | {quantity}{u} at the search's settings | "
            f"{quantity}{u} at the finest settings |", "|---|---|---|---|"]
    for e in here:
        mine = checked.get(json.dumps(e.get("design"), sort_keys=True, default=str)) or {}
        finest = [v for v in ((mine.get("objective") or {}).get("check") or [])]
        last = finest[-1] if finest else None
        label = _plain(e.get("source")).replace("|", "/").replace("\n", " ")
        rows.append(f"| {_plain(describe_named(e.get('design'), base))} | {label} | "
                    f"{_fmt(e['objective']) if _num(e.get('objective')) else 'no value'} | "
                    f"{_fmt(last) if _num(last) else ('no value' if finest else 'not checked')} |")
    return rows


# ---- FI's own account of its search ------------------------------------------------------------------------------

#: The Run paragraph's one sentence about the search (core/paper_facts.py ``run_facts_text``, :func:`run_pointer`) when
#: the full record states both the conditions the search held and the design each setting ran at.
RUN_POINTER = ("How the search ran, the conditions it held and the design each setting ran at are in the supplement "
               f"(`{_SUPPLEMENT}`).")
_PLAN_TEXT = ("The plan's text about how designs are searched (its method, model steps, metrics and definitions) was "
              "written before FI's search was adopted; it is not FI's record of what ran.")
#: Said to the analysis, the writer, the claim check and the review after FI's account (:func:`account_note`) when FI
#: adopted the search's block itself (:func:`block_adopted`): the plan's prose about a search was written before that
#: search existed, and a model reads it as a record of what ran.
PLAN_TEXT_NOTE = _PLAN_TEXT + " State a search as having run only as FI's record above or the code shows it."
#: The same line when FI has no account of its search to put before it (the search stopped before it wrote its record,
#: or the record cannot be read): the plan's prose is then the only description of the search there is.
PLAN_TEXT_NOTE_ALONE = _PLAN_TEXT + " State a search as having run only as FI's own records or the code show it."
#: FI's records that it took a search block a model wrote: the plan's (core/engine_plan.py ``_ask_plan_to_complete``) and
#: a redesign's (``_complete_a_drafted_search``); ``adopted`` stays true once a block was taken (an older record says
#: only ``outcome: kept``).
_SEARCH_ASKED = Path(".fi") / "search_block_asked.json"
_DRAFTED_SEARCH_ASKED = Path(".fi") / "drafted_search_asked.json"
_TRIALS = Path("raw") / "trials.json"
#: What FI's record of what the code read (``never_read`` of the trial record) covers, and what it does not: it is used
#: only when the record is the one the pass at the best design wrote (core/optimise_search.py ``pass_never_read``), so
#: its rows are the runs of the study's settings, never the search's own evaluations, and it says nothing of those.
_READ_SCOPE = "FI's record of what the code read covers the runs of the study's settings, not the search's own evaluations"
_LOG = logging.getLogger("frontier_insight.engine")


def _fmt_value(value: Any) -> str:
    return _fmt(value) if _num(value) else str(value)


def held_conditions(best: dict[str, Any] | None, block: dict[str, Any] | None) -> list[tuple[str, Any, list[Any]]]:
    """``[(condition, the value the search held it at, its other values)]``: each condition of the study's grid with more
    than one value that FI's search held at one value. Held means not among the conditions the search compared
    (``compared.conditions`` of its record), not a value every run goes through itself (``in_each_run``), and held at a
    value (``fixed``, the record's, else the block's)."""
    compared = set(((best or {}).get("compared") or {}).get("conditions") or []) if isinstance(
        (best or {}).get("compared"), dict) else set()
    grid = (block or {}).get("grid") if isinstance((block or {}).get("grid"), dict) else {}
    fixed = (best or {}).get("fixed") or (block or {}).get("fixed") or {}
    inside = _search.in_each_run(block or {})
    out = []
    for axis, values in grid.items():
        if (not isinstance(values, list) or len(values) < 2 or axis in compared or axis in inside
                or not isinstance(fixed, dict) or axis not in fixed):
            continue
        out.append((str(axis), fixed[axis], [v for v in values if not _search._alike(v, fixed[axis])]))
    return out


def search_account(quest_root: Path, block: dict[str, Any] | None, best: dict[str, Any] | None = None) -> list[str]:
    """The sentences that end the section's *How the search ran* paragraph, from FI's records only: the conditions the
    search held (:func:`held_conditions`), what it used of each run (its objective; every other result is the run's own),
    which design each setting ran at (``.fi/optimisation/at_best.json``, :func:`core.optimise_search.at_best_says`), and
    which design variables the runs of the settings never read (every one when FI's record of what the code read shows the
    runs ignored the design, :func:`core.optimise_search.design_never_read`, said once: not again after the sentence of
    the pass that says so; else ``never_read``, only when the record holds it and is the one the finished pass wrote). ``[]`` without a record of the search or without its block.
    ``best``: the search's record, when the caller has it."""
    root = Path(quest_root)
    best = best if isinstance(best, dict) else _read_json(root / _optimise.BEST_PATH)
    if not isinstance(best, dict) or not isinstance(block, dict):
        return []
    quantity = str((best.get("objective") or {}).get("quantity") or "the objective")
    # The search ranks a design that breaks a limit by how far it breaks it (core/optimise_search.py ``judge``): the
    # quantities limits are set on are used too.
    limits = list(dict.fromkeys(str(c["quantity"]) for c in block.get("constraints") or []
                                if isinstance(c, dict) and c.get("quantity")))
    if limits:
        quantity += f" and the limit{'s' if len(limits) > 1 else ''} on {' and '.join(limits)}"
    said: list[str] = []
    held = held_conditions(best, block)
    if held:
        said.append("FI's search ran with " + " and ".join(f"{a} = {_fmt_value(v)}" for a, v, _ in held)
                    + " only; it did not search at "
                    + ", nor at ".join(f"{a} = {' or '.join(_fmt_value(o) for o in others)}" for a, _, others in held)
                    + ".")
    inside = _search.in_each_run(block)
    if inside:
        said.append("Each run was given one design and returned its results for " + " and ".join(
            f"each {a} ({', '.join(_fmt_value(v) for v in vs)})" for a, vs in inside.items())
            + f" itself; FI's search used only {quantity} from those runs, and every other result is what the runs "
            "returned, not a value FI searched for.")
    else:
        said.append(f"FI's search used only {quantity}; every other result is what the runs returned, not a value FI "
                    "searched for.")
    names = [str(v["name"]) for v in block.get("design_variables") or [] if isinstance(v, dict) and "name" in v]
    at_best_path = root / _search.AT_BEST_RECORD
    rec = _read_json(at_best_path) if at_best_path.is_file() else None
    try:
        trials = (root / _TRIALS).read_bytes()
    except OSError:
        trials = b""
    recorded = set(_search.design_never_read(rec, trials))
    never = [n for n in names if n in recorded]
    none_read = bool(names) and len(never) == len(names)
    told_unused = told_own = False
    if at_best_path.is_file():
        # The count form: the settings at the starting design are counted here and named once, in the note to FI's tables
        # of every setting (where those tables put it, :func:`core.results_by_setting.list_pointer`).
        from . import results_by_setting as _rbs

        said.append(_search.at_best_says(rec, never, counted=True, pointer=_rbs.list_pointer(root)))
        told_unused = _search.AT_BEST_NONE_READ in said[-1]
        told_own = _search.AS_SCANNED_OWN in said[-1]  # the runs ignored the design: already said, not again
        rows = [r for r in (rec or {}).get("rows") or [] if isinstance(r, dict)] if (rec or {}).get("done") else []
        for axis, value, others in held:
            at_others = [r for r in rows if isinstance(r.get("cell"), dict)
                         and any(_search._alike(r["cell"].get(axis), o) for o in others)]
            if at_others and all(r.get("at") == "best" for r in at_others) and not none_read:
                said.append(f"The settings at {axis} = {' and '.join(_fmt_value(o) for o in others)} were therefore "
                            f"given the design found at {axis} = {_fmt_value(value)}.")
    if none_read and told_own:
        pass
    elif none_read:
        said.append(f"{_READ_SCOPE}; it lists all {len(names)} design variables FI's search set as never read in those "
                    f"runs ({', '.join(names)})." if told_unused else
                    f"{_READ_SCOPE}: those runs read none of the {len(names)} design variables FI's search set "
                    f"({', '.join(names)}), so they did not use the design FI gave them.")
    elif never:
        said.append(f"{_READ_SCOPE}: those runs never read {len(never)} of the {len(names)} design variables FI's search "
                    f"set ({', '.join(never)}).")
    return said


def search_block(quest_root: Path) -> dict[str, Any] | None:
    """The search's block as the section is built from it: the frozen protocol's ``optimisation`` block, read
    (core/optimisation_plan.py ``normalize``) when it can be, else as written; ``None`` for a study with none."""
    from . import frozen_protocol as _frozen
    from . import optimisation_plan as _plan

    block = _optimise.block_of(_frozen.protocol_of(Path(quest_root)))
    if block is None:
        return None
    try:
        return _plan.normalize(block)[0] or block
    except Exception:  # noqa: BLE001 -- a block that cannot be read is used as written
        return block


def block_adopted(quest_root: Path) -> bool:
    """Whether FI took a search block a model wrote (the plan's model, ``.fi/search_block_asked.json``, or the design
    step's for a redesign, ``.fi/drafted_search_asked.json``): ``adopted`` in either record, or an older plan record's
    ``outcome: kept``."""
    root = Path(quest_root)
    asked = _read_json(root / _SEARCH_ASKED) or {}
    drafted = _read_json(root / _DRAFTED_SEARCH_ASKED) or {}
    return (asked.get("adopted") is True or drafted.get("adopted") is True
            or str(asked.get("outcome") or "") == "kept")


def account_parts(quest_root: Path) -> tuple[list[str], str]:
    """``(FI's account of its search, the line about the plan's text)``: the account (:func:`search_account`, the same
    sentences as the section; ``[]`` without a record FI can read) and, when FI adopted the search's block, the line that
    the plan's prose about a search is not FI's record (:data:`PLAN_TEXT_NOTE`, or :data:`PLAN_TEXT_NOTE_ALONE` with no
    account before it). Both empty for a study with no search block. Never raises: a record FI cannot read is said in
    run.log and loses only the account."""
    root = Path(quest_root)
    try:
        block = search_block(root)
    except Exception as e:  # noqa: BLE001 -- a protocol FI cannot read adds nothing, never a reason to stop
        _LOG.warning("[search] FI's account of its search could not be read (%s: %s)", type(e).__name__, str(e)[:200])
        return [], ""
    if block is None:
        return [], ""
    try:
        said = search_account(root, block)
        if said:
            best = _read_json(root / _optimise.BEST_PATH) or {}
            said = [f"What looked for the best design was {ran_as(best, block)}, and no other search method, whatever the plan or the "
                    "study's code names. " + ("Besides the designs the plan names, it" if best.get("references") else "It")
                    + " was given no other design to begin from.", *said]
        if (root / _optimise.BEST_PATH).is_file() and (known := _better.said(root, block, _fmt)[0]):
            said = [*said, known]
    except Exception as e:  # noqa: BLE001 -- a record FI cannot read loses only the account
        _LOG.warning("[search] FI's account of its search could not be read (%s: %s)", type(e).__name__, str(e)[:200])
        said = []
    line = (PLAN_TEXT_NOTE if said else PLAN_TEXT_NOTE_ALONE) if block_adopted(root) else ""
    return said, line


def account_note(quest_root: Path) -> str:
    """FI's account of its search and the line about the plan's text (:func:`account_parts`) as one text, for the
    analysis, the writer, the claim check and the review; ``""`` for a study with no search block."""
    said, line = account_parts(quest_root)
    return " ".join([*said, *([line] if line else [])])


def run_pointer(quest_root: Path) -> str:
    """The Run paragraph's one sentence naming where FI's account of its search is (the section), with what the section
    says (the conditions held, the design each setting ran at); ``""`` when the section carries no account."""
    root = Path(quest_root)
    try:
        block = search_block(root)
        best = _read_json(root / _optimise.BEST_PATH)
        if block is None or not search_account(root, block, best) or not section(root, block):
            return ""
        held = held_conditions(best, block)
    except Exception:  # noqa: BLE001 -- no account in the section: nothing to point to (account_parts logs why)
        return ""
    parts = ["How the search ran", *(["the conditions it held"] if held else []),
             *(["the design each setting ran at"] if (root / _search.AT_BEST_RECORD).is_file() else [])]
    what = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"{what} {'is' if len(parts) == 1 else 'are'} in the supplement (`{_SUPPLEMENT}`)."


#: The most alternatives the paper lists in words, one line each with its design; more of them are one table.
LISTED_IN_WORDS = 5
#: What each table of the section holds, with its rank among the tables of the paper (:func:`core.asked_results.split`).
_TABLES = {"the baseline against the best design at each numerical setting": _asked.BASELINE,
           "the best value found for each alternative that was searched": _asked.ALTERNATIVES,
           "the limited quantities of the baseline and of the best design": _asked.DESIGN,
           "the designs the plan names": _asked.DESIGN,
           "the design variables, with their ranges and their values in the baseline and in the best design": _asked.VARIABLES}
_BASELINE, _ALTERNATIVES, _LIMITED, _NAMED, _VARIABLES = _TABLES


def _capital(what: str) -> str:
    return what[0].upper() + what[1:] + "."


def _in_supplement(quest_root: Path) -> dict[str, str]:
    """``{what it holds: its number}`` of the section's tables that stand in the paper's supplement."""
    moved = _asked.in_supplement(quest_root)
    return {what: n for what in _TABLES for title, n in moved.items() if title.startswith(_capital(what))}


def _alternatives_table(rows: list[tuple[dict[str, Any], dict[str, Any], str, str, dict[str, Any]]], *, quantity: str, unit: str,
                        sign: float, won: Any, own: str = "") -> list[str]:
    """The best of each searched alternative as one table: the conditions that differ between them, the value, the standard
    error of one evaluation, the evaluations, and what FI's check found for that same design when it evaluated one beside the
    best again. ``rows``: ``(the alternative, its best, the kind of core/optimise_search.py picked_kind, the words of _again,
    its entry of the comparison)``. ``own``: what FI's check measured of the best design itself, said beside its mark when its
    value is a pick (it can sit past that design's own value). What the rows share is said once above it; the designs stand in
    ``results/best_design.md`` (:func:`write_readable`)."""
    names = list(dict.fromkeys(k for p, *_ in rows for k in (p.get("level") or {})))
    differ = [k for k in names if len({json.dumps((p.get("level") or {}).get(k), default=str) if k in (p.get("level") or {})
                                       else "" for p, *_ in rows}) > 1]
    same = [f"{k} = {(rows[0][0].get('level') or {}).get(k)}" for k in names if k not in differ]
    kinds = [kind for _, _, kind, _, _ in rows]
    again = any(kinds) and any(a != NOT_AGAIN and p.get("level") != won for p, _, _, a, _ in rows)
    starts = [mine.get("starts") for *_, mine in rows]
    starts_differ = len({str(s) for s in starts}) > 1
    errors = "error" in kinds or len(set(kinds)) > 1
    error = {"zero": "returned as 0", "none": "not recorded", "": "-"}
    head = [*differ, f"{quantity}{f' ({unit})' if unit else ''}", *(["Standard error of one evaluation"] if errors else []),
            *(["Starting points"] if starts_differ else []), "Evaluations", *(["The same design evaluated again"] if again else [])]

    def row_of(cells: list[str]) -> str:
        return "| " + " | ".join(" ".join(c.split()).replace("|", "\\|") for c in cells) + " |"

    out = [row_of(head), "|" + "---|" * len(head)]
    for p, top, kind, once_more, mine in rows:
        level, failed = p.get("level") or {}, mine.get("failed")
        out.append(row_of([
            *(str(level.get(k, "")) for k in differ),
            _fmt(top.get("objective")) + ((f" (the best design found; {own})" if own and kind else " (the best design found)")
                                          if level == won else ""),
            *([_fmt((top.get("picked") or {}).get("error")) if kind == "error" else error[kind]] if errors else []),
            *(["-" if mine.get("starts") is None else str(mine["starts"])] if starts_differ else []),
            f"{p.get('evaluations')}" + (f" ({failed} failed)" if failed else ""),
            *([once_more] if again else [])]))
    said = ["The values are at the search's settings."]
    if any(kinds):
        word, side = ("smallest", "below") if sign > 0 else ("largest", "above")
        facts = [top.get("picked") or {} for _, top, *_ in rows]
        kept = any(isinstance(f.get("among"), int) and isinstance(f.get("of"), int)
                   and f["among"] - int(f.get("scan") or 0) < f["of"] for f in facts)
        said.append(f"Each is the {word} of its alternative's evaluations"
                    + (" that worked and met every limit" if kept else "")
                    + (", those of the coarse scan too" if any(int(f.get("scan") or 0) for f in facts) else "")
                    + f", which can sit {side} its design's own value"
                    + ("; a dash stands where its evaluations show no error that could change the value printed" if errors and "" in kinds else "") + ".")
        if not errors:
            said.append({"zero": "Their errors were returned as 0, but the objective is not declared exact.",
                         "none": "Their errors were not recorded."}[kinds[0]])
        if not again:
            found = any(p.get("level") == won and a != NOT_AGAIN for p, _, _, a, _ in rows)
            said.append("Only the best design found was evaluated again." if found else "None of these designs was evaluated again.")
    if not starts_differ and _num(starts[0]):
        said.append(f"Each search ran from {starts[0]} starting point{'' if starts[0] == 1 else 's'}.")
    if same:
        said.append(f"All of them hold {', '.join(same)}.")
    return [" ".join(said) + " The design of each is in `results/best_design.md`.", "", *out, ""]


def tables(quest_root: Path, block: dict[str, Any] | None = None) -> list[tuple[int, str]]:
    """Every table of the section with its rank for the paper's body, captioned for the supplement, its number ``{n}``."""
    out: list[tuple[int, str]] = []
    section(quest_root, block, tables=out)
    return out


def _label(quest_root: Path, name: str) -> str:
    """What the paper calls the result the search was for: the plan's label of it, else its name in words."""
    from . import frozen_protocol as _frozen

    try:
        return _asked._title(_frozen.protocol_of(Path(quest_root)), name)
    except Exception:  # noqa: BLE001 -- a protocol FI cannot read labels nothing
        return name


def _search_short(ev: dict[str, Any], method: str, alternatives: int) -> str:
    """How the search ran, in the paper: the method, the evaluations and why it stopped, with what went wrong with its
    objective. The budgets, the starting points and what each run was given are in the supplement."""
    said = f"**How the search ran.** {_capitalised(method)}; {ev.get('search')} "
    said += (f"evaluations in all over {alternatives} alternatives, each searched with a budget of its own." if alternatives > 1 else
             f"of {ev.get('budget')} evaluations allowed were used; it stopped because {_STOPPED.get(str(ev.get('stopped_because')), ev.get('stopped_because'))}.")
    return " ".join([said, *(f"{_capitalised(x)}." for x in (flat_went_on(ev), stepped_went_on(ev)) if x)])


def _check_short(check: dict[str, Any]) -> str:
    """The check at finer settings, in the paper: what it found, and which of its parts passed; why is in the supplement."""
    by: dict[str, list[str]] = {}
    for name, label in _CHECK_LABELS.items():
        c = (check.get("checks") or {}).get(name)
        if isinstance(c, dict):
            by.setdefault(_STATUS.get(str(c.get("status")), str(c.get("status"))), []).append(label.lower())
    verdict = str(check.get("verdict") or "unverified")
    said = (f"the best design was {_PARTLY}" if _partly(check) else
            _check.verdict_phrase(verdict, check.get("improvement")) if verdict in _check.VERDICTS else verdict)
    return f"**Check at finer numerical settings.** {_capitalised(said)}." + "".join(
        f" {_capitalised(status)}: {_listed(labels)}." for status, labels in by.items())


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def supplement_text(quest_root: Path, block: dict[str, Any] | None) -> str:
    """The full record of the search for the paper's supplement: the section with everything in it, without its heading and
    opening line (a table that is in the supplement already is named by its number); ``""`` for a study with none."""
    text = section(quest_root, block) if block is not None else ""
    return text.split(_OPENING, 1)[1].strip() if text else ""


def section(quest_root: Path, block: dict[str, Any] | None = None, *, heading_level: int = 2, full: bool = False,
            tables: list[tuple[int, str]] | None = None, short: bool = False) -> str:
    """The *Best design found* section (without its markers), or ``""`` when the quest has no record of a search.
    ``block`` (the plan's optimisation block) gives each design variable's range and unit. ``full``: every alternative with
    its design in words, however many there are (the file of the section; the paper has one table of many). In the
    paper a sentence stands for a table that is in the supplement (:func:`core.asked_results.split` says which).
    ``tables`` takes them all (:func:`tables`). ``short``: the section as the paper has it (:func:`for_paper`): what the search
    found, how it ran in one sentence, which checks passed, and the limits; the full text is in the supplement."""
    rec = records(quest_root)
    best, check = rec["best_design"], rec["optimum_check"]
    if not isinstance(best, dict):
        return ""
    objective = best.get("objective") or {}
    quantity = str(objective.get("quantity") or "the objective")
    unit = str(objective.get("unit") or "")
    u = f" {unit}" if unit else ""
    sign = _sign(best)
    hashes = "#" * max(1, min(6, heading_level))
    if short:
        quantity = _label(quest_root, quantity)
        if unit and quantity.endswith(f"({unit})"):
            quantity = quantity[:-len(f"({unit})")].rstrip()
    lines = [f"{hashes} {HEADING}", "", _OPENING_SHORT if short else _OPENING, ""]
    entry = best.get("entry")
    won_fact, level_facts, exact = picked_facts(quest_root, best)

    def words(fact: Any, value: Any) -> str:
        """What a picked value is printed with (core/optimise_search.py ``picked_words``), at the section's digits."""
        return _search.picked_words(fact, value, sign=sign, unit=unit, entry=entry, exact=exact, digits=4, fmt=_fmt)

    def one_count(fact: Any, evaluations: Any) -> bool:
        """The words count the line's evaluations already: the line's own count is not said again."""
        return (isinstance(fact, dict) and not fact.get("scan") and isinstance(fact.get("among"), int)
                and fact.get("among") == evaluations)
    if said := search_outcome(best, check):
        lines += [f"**What the search found.** {said}", ""]
    what = f"**What was optimised.** {quantity}"
    if objective.get("meaning"):
        what += f" ({str(objective['meaning']).strip().rstrip('.')})"
    what += f", made as {'low' if sign > 0 else 'high'} as possible"
    limits = [c for c in ((block or {}).get("constraints") or []) if isinstance(c, dict) and c.get("quantity")]
    if limits:
        what += "; limits: " + "; ".join(
            f"{c['quantity']} {c.get('limit')}{' ' + str(c['unit']) if c.get('unit') else ''}" for c in limits)
    lines += [what + ".", ""]
    chosen_check = (check or {}).get("best") if isinstance((check or {}).get("best"), dict) else None
    chosen = (chosen_check or {}).get("design") or (best.get("best") or {}).get("design") or {}
    baseline_design = (best.get("baseline") or {}).get("design") or {}
    moved = {} if full else _in_supplement(quest_root)

    def placed(what: str, rows: list[str]) -> list[str]:
        """``rows`` (a table of ``what``, with the sentences over it), or the sentence that says where in the supplement it is."""
        if tables is not None:
            said = [line for line in rows if line and not line.startswith("|")]
            tables.append((_TABLES[what], "\n".join([" ".join([f"**Table {_asked.NUMBER}.** {_capital(what)}", *said]), "",
                                                     *(line for line in rows if line.startswith("|"))])))
        return rows if what not in moved else [f"The table of {what} is Table {moved[what]} of the supplement (`{_SUPPLEMENT}`).",
                                               *([""] if rows[-1:] == [""] else [])]

    if chosen or baseline_design:
        lines += [*placed(_VARIABLES, _variables_table(block, baseline_design, chosen)), ""]
    if best.get("best") is None:
        says = str(best.get("says") or "").strip()
        if not said:
            lines += [f"No design that meets every limit was found: {says}", ""]
        elif says and says not in said:  # the outcome line already says no design met every limit
            lines += [says, ""]
    else:
        top = best["best"]
        said = words(won_fact, top.get("objective"))
        replaced = bool(chosen_check and chosen_check.get("replaces_search_best"))
        # The row at the search's settings is the pick (not a design the check reported in its place) and it is the largest
        # or smallest of several evaluations: no improvement is printed for it.
        rows = _objective_rows(best, check, quantity, unit, pick=bool(said) and not replaced, short=short)
        unmeasured = short and rows[2:3] and "at the search's settings" not in rows[2]  # the pick is not in this table
        lines += [*placed(_BASELINE, rows), ""]
        # The best design's value at the search's settings is a pick: said under the table whenever the table's row at the
        # search's settings is that pick. The check's rows beside it are other runs; they do not say how the value printed
        # at the search's settings was found.
        again = _again(check, top.get("design"), winner=True, unit=unit)
        listed = isinstance(best.get("compared"), dict) and bool(best["compared"].get("levels"))
        # Said when the check holds no value of the best design, or holds one that no line of a list says (one search).
        if unmeasured:
            lines += [f"The {'smallest' if sign > 0 else 'largest'} value the search itself saw is the "
                      f"{'smallest' if sign > 0 else 'largest'} of many evaluations with an error each, so it is not given as a "
                      "result: the table has the values of the best design evaluated again.", ""]
        elif (said and not (chosen_check and (chosen_check.get("replaces_search_best") or chosen_check.get("reference")))
                and (again == NOT_AGAIN or not listed)):
            lines += [f"{quantity} of the best design at the search's settings (and so the improvement there): {said}; "
                      f"{again}.", ""]
        elif said and not replaced:
            lines += [f"The improvement at the search's settings is not printed: {quantity} of the best design there is {said}, "
                      "so it is not one evaluation set against the baseline's.", ""]
        if not (chosen_check and (chosen_check.get("replaces_search_best") or chosen_check.get("reference"))):
            if (again_on_new := fresh_sentences(check, top, unit)) and not unmeasured:
                lines += [" ".join(again_on_new), ""]
        limit_rows = _limit_rows(check, best)
        if limit_rows:
            lines += [*placed(_LIMITED, limit_rows), ""]
        if chosen_check and chosen_check.get("reference"):
            because = next((str(r.get("reported_because")) for r in (check or {}).get("references") or []
                            if isinstance(r, dict) and r.get("reported") and r.get("reported_because")),
                           "it is better at the finest settings than every design the search found")
            lines += [f"The design reported is one the plan names (the table below), not one the search found: {because} "
                      f"(the search chose {_design((best.get('best') or {}).get('design'))}).", ""]
        elif chosen_check and chosen_check.get("replaces_search_best") and short:
            lines += [f"The design reported is another of the search's best designs, not its first choice: {_check_who(check)} "
                      "chose it.".replace("FI's check", "the check"), ""]
        elif chosen_check and chosen_check.get("replaces_search_best"):
            lines += [f"The design reported is not the one the search chose ({_design((best.get('best') or {}).get('design'))}"
                      f"): {_check_who(check)} reported another of the search's best designs (see the check below).", ""]
        named = _named_rows(best, check, quantity, unit)
        if named:
            lines += [*placed(_NAMED, named), ""]
    ev = best.get("evaluations") or {}
    method = best.get("method") or {}
    compared_all = best.get("compared")
    alts = [x for x in (compared_all.get("levels") or []) if isinstance(x, dict)] if isinstance(compared_all, dict) else []
    search = (f"**How the search ran.** Method: {ran_as(best, block)}"
              + (f" ({method_name(method.get('requested'))} was asked for, but {_plain(method.get('why'))})"
                 if method.get("why") else "")
              + (f"; {ev.get('search')} evaluations in all over {len(alts)} alternatives, each with a budget of its own ("
                 + _search.alternatives_budget_says(
                     alts, lambda r: re.sub(r"^its ", "the ", _STOPPED.get(r, r))) + ")"
                 if len(alts) > 1 else f"; {ev.get('search')} of {ev.get('budget')} evaluations allowed were used"))
    if _num(ev.get("starts")) and _num(ev.get("per_start")):
        search += f" (a budget of {ev['per_start']} evaluations for each of {ev['starts']} starting points"
        if isinstance(best.get("compared"), dict) and best["compared"].get("levels"):
            search += f", for each of the {len(best['compared']['levels'])} alternatives compared"
        ran = best.get("starts")
        if isinstance(ran, list) and ran and len(ran) != ev["starts"]:
            # The record of the starts that ran, not the plan's count: a search over many continuous numbers spends its
            # budget from one start and starts again only when it converges (core/optimise_search.py _cma_restarts).
            search += f"; the local search ran from {len(ran)} starting point{'s' if len(ran) > 1 else ''}"
        if _num(ev.get("added_budget")):
            search += f", and {ev['added_budget']} more asked for after the first result"
        search += ")"
    if ev.get("scan"):
        search += f", after a coarse scan of {ev['scan']} design(s) not counted in the budget"
    search += ("." if len(alts) > 1 else
               f"; the search stopped because {_STOPPED.get(str(ev.get('stopped_because')), ev.get('stopped_because'))}.")
    if flat := flat_went_on(ev):
        search += f" {flat[0].upper()}{flat[1:]}."
    if stepped := stepped_went_on(ev):
        search += f" {stepped[0].upper()}{stepped[1:]}."
    try:
        account = search_account(quest_root, block, best)
    except Exception:  # noqa: BLE001 -- a record FI cannot read loses only its account, never the section
        account = []
    if account:
        search += " " + " ".join(account)
    if short:
        search = _search_short(ev, ran_as(best, block), len(alts))
    lines += [search, ""]
    known, left_out = _better.said(quest_root, block, _fmt) if block else ("", [])
    if known:
        lines += [f"**Could this search find a better design?** {known}", ""]
    compared = (best.get("compared") or {}).get("levels") if isinstance(best.get("compared"), dict) else None
    # FI's own count says the best's search evaluated only its start (core/optimise_search.py ``record_only_start``):
    # neither its mark in the list nor the limits call it the best design found. A design FI's check reported in place of
    # the search's pick comes first, as in the rows of the pass at the best design (``at_best_plan``): the section reports it.
    only_start = _search.record_only_start(best) if _search.reported_design(check)[0] is None else None
    if compared:
        won = (best.get("best") or {}).get("level")
        # The design FI's check reported, when it is not the search's pick: its alternative is marked with that design's
        # own value (core/optimise_search.py ``reported_design``, the check's own flags).
        reported, _how = _search.reported_design(check)
        comparison = (best.get("compared") or {}).get("comparison")
        by_level = {_search.level_key(a.get("level")): a for a in (comparison or {}).get("alternatives") or []
                    if isinstance(a, dict)}
        many = short and len(compared) > LISTED_IN_WORDS
        none = sum(1 for p in compared if p.get("status") != "not_searched" and not isinstance(p.get("best"), dict)
                   and not p.get("same_as"))
        lines += [f"**Alternatives compared.** {len(compared)} alternatives were compared"
                  + (f"; for {none} of them no design that meets every limit was found" if many and none else "")
                  + (f"; the best design found is at {_search.level_says(best['best']['level'])}" if many
                     and isinstance(best.get("best"), dict) and best["best"].get("level") else "")
                  + ("." if many else ". The comparison is made between "
                     "the best designs of the alternatives that were searched on their own, with the plan's own variables "
                     "and budget:"), ""]
        same_done = False
        # The alternatives not searched for the same reason, two or more of them, when the note that opens FI's tables of
        # every setting names each of them (FI's own names in FI's own note): one line that counts them and says where
        # that note is. Each alternative that was searched keeps its own line, as does one not searched alone.
        from . import results_by_setting as _rbs

        def _unsearched_why(p: dict[str, Any]) -> str:
            return str(p.get("not_searched_because") or "its first evaluation also returned no objective")

        unsearched: dict[str, list[dict[str, Any]]] = {}
        for p in compared:
            if p.get("status") == "not_searched":
                unsearched.setdefault(_unsearched_why(p), []).append(p)
        pointer = ""
        if any(len(alike) > 1 for alike in unsearched.values()):
            try:
                note, pointer = _rbs.design_note(quest_root), _rbs.list_pointer(quest_root)
            except Exception:  # noqa: BLE001 -- a record FI cannot read keeps one line per alternative, never loses the section
                note = ""
            unsearched = {why: alike for why, alike in unsearched.items()
                          if note and all(any(f"{_search.level_says(q.get('level') or {})} {end}" in note
                                                  for end in ("(", "at ")) for q in alike)}
        told: set[str] = set()
        # Many alternatives, each with its design in words, filled five pages of a paper: there they are one table. The one
        # whose line needs words of its own (the check reported another design, or only its start ran) keeps its line.
        tabled = [] if full else [p for p in compared if isinstance(p.get("best"), dict) and p.get("status") != "not_searched"
                                  and not p.get("same_as")
                                  and not (p.get("level") == won and (reported is not None or only_start is not None))]
        if len(tabled) <= LISTED_IN_WORDS:
            tabled = []
        if many:  # their lines are in the supplement
            compared = [p for p in compared if any(p is t for t in tabled)]
        bare = False  # a line prints a value at the search's settings with no words of its own (core/optimise_search.py)
        for p in [p for p in compared if not any(p is t for t in tabled)]:
            name = ", ".join(f"{k} = {v}" for k, v in (p.get("level") or {}).items())
            top = p.get("best") if isinstance(p.get("best"), dict) else None
            fact = level_facts.get(_search.level_key(p.get("level"))) if top else None
            # The alternative's value is the largest (smallest) of its evaluations: said on the value itself, with whether
            # FI's check evaluated that same design again (core/optimise_search.py ``picked_words``).
            said = words(fact, top.get("objective")) if top else ""
            again = (_again(check, top.get("design"), winner=p.get("level") == won, level=p.get("level"), unit=unit)
                     if said else "")
            value = f"{_fmt(top.get('objective'))}{u}" + (f" ({said}; {again})" if said else "") if top else ""
            tally = ("" if said and one_count(fact, p.get("evaluations"))
                     else f"; {p.get('evaluations')} evaluation(s)")
            text = (f"{quantity} = {value} at {_design(top.get('design'))}" if top
                    else "no design that meets every limit was found")
            if p.get("status") == "not_searched":
                why = _unsearched_why(p)
                alike = unsearched.get(why) or []
                if len(alike) < 2:
                    lines.append(f"- {name}: not searched, because {why}; {p.get('evaluations')} evaluation(s).")
                elif why not in told:
                    told.add(why)
                    lines.append(f"- {len(alike)} alternatives were not searched, each because {why}; "
                                 f"{sum(int(q.get('evaluations') or 0) for q in alike)} evaluation(s) in all; each is "
                                 f"named in {pointer}.")
                continue
            if p.get("same_as"):
                if not same_done:
                    same_done = True
                    lines += [f"- {x}; {sum(int(q.get('evaluations') or 0) for q in compared if q.get('same_as'))} "
                              "evaluation(s) in all." for x in _search.same_as_group_says([q for q in compared if q.get("same_as")])]
                continue
            bare = bare or (top is not None and not said)
            mine = by_level.get(_search.level_key(p.get("level"))) or {}
            counts = (f" ({mine.get('starts')} starting point(s); {mine.get('answered')} answered, {mine.get('failed')} "
                      "failed)" if mine else "")
            if p.get("level") == won and reported is not None:
                value = (((check or {}).get("best") or {}).get("objective") or {}).get("search")
                here = (f"{quantity} = {_fmt(value)}{u} at the design reported (the table above)" if _num(value)
                        else "the design reported is in the table above")
                own = (f"the search's own best here gave {_fmt(top.get('objective'))}{u}"
                       + (f" ({said}; {again})" if said else " at the search's settings") if top
                       else "the search found no design here that meets every limit")
                lines.append(f"- {name} (the design reported is from here): {here}; {own}{tally}{counts}.")
                continue
            mark = ("" if p.get("level") != won else " (the best design found is here)" if only_start is None
                    else f" (the best value recorded is here; {only_start[0]})")
            lines.append(f"- {name}{mark}: {text}{tally}{counts}.")
        if tabled:
            if lines[-1]:
                lines.append("")
            rows = []
            for p in tabled:
                fact, value = level_facts.get(_search.level_key(p.get("level"))), p["best"].get("objective")
                kind = _search.picked_kind(fact, value, entry=entry, exact=exact, digits=4)
                rows.append((p, {**p["best"], "picked": fact}, kind, _again(check, p["best"].get("design"), winner=p.get("level") == won,
                                                        level=p.get("level"), unit=unit),
                             by_level.get(_search.level_key(p.get("level"))) or {}))
            own = _own_value(check, (best.get("best") or {}).get("design"), unit=unit)
            lines += placed(_ALTERNATIVES, _alternatives_table(rows, quantity=quantity, unit=unit, sign=sign, won=won, own=own))
        else:
            lines.append("")
        finer = (check or {}).get("alternatives")
        if (bare and reported is not None and isinstance(won, dict)
                and not (isinstance(finer, dict) and finer.get("checked"))):
            # A line without words of its own keeps the note that its value is at the search's settings and that the check
            # did not look at it (each line with words says that itself).
            lines += [f"The values in this list are at the search's settings; {_check_who(check)} looked only at the "
                      f"designs of {', '.join(f'{k} = {v}' for k, v in won.items())}.", ""]
        if isinstance(comparison, dict) and comparison.get("says_1"):
            said = [str(comparison["says_1"])]
            if comparison.get("statement_1"):
                said.append(_search.second_statement(comparison, (check or {}).get("alternatives")))
            elif not short and any(a.get("kind") == "searched" for a in comparison.get("alternatives") or []):
                said.append("Neither statement is made, so FI names no best alternative.")
            same = ("The searched alternatives started from the same designs, with the same budget and method."
                    if comparison.get("same_setup") else
                    "The searched alternatives did not start from the same designs with the same budget and method.")
            lines += [" ".join(x for x in [*said, "" if short else same] if x), ""]
        if best.get("first_round") and not short:
            lines += ["**What the search's first round showed.** " + " ".join(best["first_round"]), ""]
    elif best.get("first_round") and not short:
        lines += ["**What the search's first round showed.** " + " ".join(best["first_round"]), ""]
    if best.get("notes") and not short:
        lines += ["**Notes on the search.** " + "; ".join(_plain(n) for n in best["notes"]) + ".", ""]
    for r in _optimise.continued_rounds(best):
        toward = f", toward {quantity} = {_fmt(r['target'])}{u}" if _num(r.get("target")) else ""
        who = ("by FI, still improving when its budget ran out" if r.get("by") == "FI" else "at the person's request")
        lines += [f"*Continued {who} (round {r.get('round')}):* {r.get('evaluations')} of "
                  f"{r.get('added')} more evaluations{toward}, from {_design(r.get('from'))}; stopped because "
                  f"{_STOPPED.get(str(r.get('stopped_because')), r.get('stopped_because'))}.", ""]
    if check and short:
        lines += [_check_short(check), ""]
    elif check:
        lines += [f"**Check at finer numerical settings.** {_plain(_check.says_of(check))}", ""]
        for name, label in _CHECK_LABELS.items():
            c = (check.get("checks") or {}).get(name)
            if isinstance(c, dict):
                lines.append(f"- {label}: {_STATUS.get(str(c.get('status')), c.get('status'))}: {_plain(c.get('says'))}.")
        if check.get("checks"):
            lines.append("")
    else:
        lines += ["**Check at finer numerical settings.** The best design has not been checked at finer numerical "
                  "settings: part of the improvement may be a numerical error.", ""]
    target = best.get("target") if isinstance(best.get("target"), dict) else None
    if target and _num(target.get("value")):
        asked = "the target asked for after the first result" if target.get("from") == "refine" else "the plan's target"
        relation = "at most" if sign > 0 else "at least"
        finest = (check or {}).get("best") if check else None
        f_values = [v for v in (((finest or {}).get("objective") or {}).get("check") or []) if _num(v)]
        reached = target.get("reached_at_finest_settings")
        if reached is True:
            outcome = f"reached at the finest settings ({quantity} = {_fmt(f_values[-1])}{u})" if f_values else "reached"
        elif reached is False:
            outcome = (f"not reached at the finest settings ({quantity} = {_fmt(f_values[-1])}{u})" if f_values
                       else "not reached")
        else:
            outcome = (f"{'reached' if target.get('reached') else 'not reached'} at the search's settings; not "
                       "confirmed at finer settings")
        lines += [f"**Target.** {asked[0].upper() + asked[1:]}: {quantity} {relation} {_fmt(target['value'])}{u}; "
                  f"{outcome}.", ""]
    limits_text = [*(check or {}).get("blind_spots", _check.BLIND_SPOTS)][:1 if short else None]
    if not (check or {}).get("passed"):
        limits_text.insert(0, "Not every check passed (see above), so this is the best design the search found, not "
                              "one shown to be the best there is." if only_start is None else
                           f"Not every check passed (see above), and {_search.only_start_says(only_start, best.get('best'))}, "
                           "so this is the starting design, not one shown to be the best there is.")
    limits_text += left_out
    lines += ["**Limits of this result.** " + " ".join(limits_text), ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).rstrip() + "\n"


# ---- the paper ---------------------------------------------------------------------------------------------------

_BLOCK = re.compile(re.escape(BEGIN) + r"[ \t]*\r?\n(.*?)\r?\n?[ \t]*" + re.escape(END), re.S)
_ANY_BLOCK = re.compile(r"\n*[ \t]*" + re.escape(BEGIN) + r".*?" + re.escape(END) + r"[ \t]*\n*", re.S)
_STRAY = re.compile(r"[ \t]*(?:" + re.escape(BEGIN) + "|" + re.escape(END) + r")[ \t]*\n?")
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*)$")
_NUMBERED = r"^(?:\d+(?:\.\d+)*\.?\s+)?"
#: Where the section goes, in order: before the first of these that comes after the results (or the methods).
_BEFORE = [re.compile(_NUMBERED + w, re.I) for w in (
    r"discussion", r"conclusions?\b", r"limitations\b", r"references\b|further reading\b|acknowledg")]
_RESULTS = re.compile(_NUMBERED + r"(?:results|findings|methods?|methodology)\b", re.I)


def without_block(markdown: str) -> str:
    """``markdown`` with every block between the markers (and any marker left on its own) taken out."""
    def gap(m: re.Match[str]) -> str:
        return "" if m.start() == 0 else "\n" if m.end() == len(m.string) else "\n\n"

    text = markdown
    while True:
        before = text
        text = _ANY_BLOCK.sub(gap, text)
        text = _STRAY.sub("", text)
        if text == before:
            return text


def _headings(lines: list[str]) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    fenced = False
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        m = None if fenced else _HEADING.match(line)
        if m:
            out.append((i, len(m.group(1)), m.group(2).strip()))
    return out


def heading_level(markdown: str) -> int:
    """The level of the paper's sections: its second-level headings usually, the first level when every heading is
    one (a title and sections alike). The section uses the same."""
    levels = [lv for _i, lv, _t in _headings(markdown.split("\n"))]
    sections = [lv for lv in levels if lv > 1]
    if sections:
        return min(sections)
    return 1 if levels.count(1) > 1 else 2


_OWN_HEADING = re.compile(_NUMBERED + re.escape(HEADING) + r"[ \t]*[.:]?[ \t]*$", re.I)


def _writer_section(lines: list[str]) -> tuple[int, int] | None:
    """``(heading line, end line)`` of the first section of the paper whose heading is FI's own (:data:`HEADING`, the one
    the writer is told FI's section has), or ``None``. The section ends at the next heading of its level or above."""
    headings = _headings(lines)
    for n, (i, lv, t) in enumerate(headings):
        if _OWN_HEADING.match(t):
            end = next((j for j, lv2, _t in headings[n + 1:] if lv2 <= lv), len(lines))
            return i, end
    return None


def _under_heading(text: str) -> str:
    """The section ``text`` (:func:`section`) as it goes under a heading of the writer's own: without its heading line,
    its opening sentence saying where FI's record starts."""
    lines = text.split("\n")
    if lines and _HEADING.match(lines[0]):
        lines = lines[1:]
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines).replace(_OPENING, _OPENING_UNDER, 1).replace(_OPENING_SHORT, _OPENING_SHORT_UNDER, 1)


def mark_paper(markdown: str, text: str) -> str:
    """``markdown`` with the section ``text`` (:func:`section`) once: before the discussion that follows the results
    (else the conclusions, the limitations, the references), else at the end. An empty ``text`` leaves no section.

    A paper whose writer gave a section of its own FI's heading keeps that one heading: FI's record goes at the end of
    that section, without its own heading (:func:`for_paper` gives it so), so the paper never has the heading twice. The
    writer's heading and text are outside the markers, so the next draft keeps them and FI's record goes in again."""
    markdown = without_block(markdown)
    if not text:
        return markdown
    lines = markdown.split("\n")
    own = _writer_section(lines)
    if own is not None:
        return _insert_at(lines, _before_rule(lines, own[1]), [BEGIN, _under_heading(text).rstrip("\n"), END])
    return insert_before_discussion(markdown, [BEGIN, text.rstrip("\n"), END])


def _before_rule(lines: list[str], at: int) -> int:
    """``at`` moved back over blank lines and the rule line the engine's references follow."""
    while at > 0 and not lines[at - 1].strip():
        at -= 1
    if at > 0 and lines[at - 1].strip() == "---":
        at -= 1
    return at


def insert_before_discussion(markdown: str, block: list[str]) -> str:
    """``markdown`` with the lines ``block`` as a paragraph of their own before the discussion that follows the results
    (else the conclusions, the limitations, the references), else at the end (:func:`before_discussion_line`). Also where
    FI's table of every setting goes (core/paper_facts.py ``place_blocks``)."""
    lines = markdown.split("\n")
    at = before_discussion_line(lines)
    head = lines[:at]
    while head and not head[-1].strip():
        head.pop()
    tail = lines[at:]
    while tail and not tail[0].strip():
        tail.pop(0)
    return "\n".join([*head, *([""] if head else []), *block, *([""] if tail else []), *tail]) + (
        "" if tail else "\n")


def before_discussion_line(lines: list[str]) -> int:
    """Where in ``lines`` (a paper) a block that closes the results goes: the index of the first blank line (or of the
    rule line) before the heading of the discussion that follows the results, else of the conclusions, the limitations
    or the references; ``len(lines)`` when the paper has none of them. Where FI puts its best-design section and its
    tables (:func:`insert_before_discussion`) and a figure the prose never names (``core/engine.py:_place_figures``)."""
    headings = _headings(lines)
    level = heading_level("\n".join(lines))
    title = next((i for i, lv, _t in headings if lv == 1), None) if level == 1 else None
    sections = [(i, t) for i, lv, t in headings if lv <= level and i != title]
    after = next((i for i, t in sections if _RESULTS.match(t)), -1)
    at = len(lines)
    for pattern in _BEFORE:
        hit = next((i for i, t in sections if i > after and pattern.match(t)), None)
        if hit is not None:
            # The engine's references follow a rule line: the section goes before it.
            at = _before_rule(lines, hit)
            break
    return at


def _insert_at(lines: list[str], at: int, block: list[str]) -> str:
    """``lines`` joined with ``block`` as a paragraph of its own before line ``at``."""
    head = lines[:at]
    while head and not head[-1].strip():
        head.pop()
    tail = lines[at:]
    while tail and not tail[0].strip():
        tail.pop(0)
    return "\n".join([*head, *([""] if head else []), *block, *([""] if tail else []), *tail]) + (
        "" if tail else "\n")


def for_paper(quest_root: Path, block: dict[str, Any] | None, markdown: str) -> str:
    """The section as it goes into ``markdown`` (at the level of the paper's own sections; without its heading when the
    writer gave a section of that heading, which it then ends: :func:`mark_paper`)."""
    paper = without_block(markdown)
    text = section(quest_root, block, heading_level=heading_level(paper), short=True)
    return _under_heading(text) if text and _writer_section(paper.split("\n")) is not None else text


def strip_for_checks(text: str, expected: str) -> str:
    """``text`` with the section left out when it is exactly what FI writes (``expected``: :func:`section`), for the
    claim check; anything else between the markers stays and is checked."""
    if BEGIN not in text or not expected:
        return text
    want = expected.strip()
    return _BLOCK.sub(lambda m: " " if m.group(1).strip() == want else m.group(0), text)


#: The most values of one compared setting the note to the writer names; the rest are counted.
NAMED_VALUES = 6


def not_all_searched(best: dict[str, Any]) -> str:
    """One sentence for the writer when only some of the compared alternatives were searched on their own (the comparison's
    ``alternatives``, each ``kind`` ``searched`` or not): how many were, and for each compared setting that has a value no
    searched alternative holds, which values were searched and which were not. ``""`` when all were searched or none."""
    compared = best.get("compared") if isinstance(best.get("compared"), dict) else {}
    alts = [a for a in ((compared.get("comparison") or {}).get("alternatives") or []) if isinstance(a, dict)]
    done = [a for a in alts if a.get("kind") == "searched"]
    if not done or len(done) == len(alts):
        return ""

    def named(values: list[Any]) -> str:
        shown = [str(v) for v in values[:NAMED_VALUES]]
        return f"{', '.join(shown)} and {len(values) - NAMED_VALUES} more" if len(values) > NAMED_VALUES else _listed(shown)

    parts = []
    for name in compared.get("conditions") or []:
        every = list(dict.fromkeys(json.dumps((a.get("level") or {}).get(name), default=str) for a in alts if name in (a.get("level") or {})))
        got = {json.dumps((a.get("level") or {}).get(name), default=str) for a in done}
        searched = [v for v in every if v in got]
        missed = [v for v in every if v not in got]
        if missed:
            parts.append(f"{name}: searched {named([json.loads(v) for v in searched])}; not searched "
                         f"{named([json.loads(v) for v in missed])}")
    by_setting = (" By setting, " + "; ".join(parts) + ".") if parts else ""
    return (f" Only {len(done)} of the {len(alts)} alternatives compared were searched on their own.{by_setting} Never write "
            "that the alternatives not searched were searched or that any design came from them: their numbers are the "
            "starting design's.")


def write_note(quest_root: Path, study_check: str = "") -> str:
    """What the writer is told: the section is FI's, with these numbers; discuss it, do not restate it. ``study_check``:
    the name of the study's own check at finer settings when the plan has one (core/refinement_check.py
    ``STUDY_CHECK``, passed by the caller: that module reads this one), so a check that did not pass is never given as
    it; ``""`` when the plan names no numerical setting."""
    rec = records(quest_root)
    best, check = rec["best_design"], rec["optimum_check"]
    if not isinstance(best, dict):
        # No record of the search (it stopped before writing one): no section, but an adopted block's line still goes.
        return account_note(quest_root)
    verdict = str((check or {}).get("verdict") or "unverified")
    passed = bool((check or {}).get("passed"))
    note = ("This study searched for the best design. FI puts a section titled \"" + HEADING + "\" into the paper "
            "itself after you finish, with the numbers from its own record: the objective, the baseline against the "
            "best design at each numerical setting, the improvement and its numerical error, how the search ran, its "
            "check of the best design at finer settings, any target asked for, and the limits. That heading is FI's: do "
            "not give a section of your own that heading, write that table or restate its numbers; refer to the section "
            "and discuss what it "
            "means. FI also states, in the section's first lines, what the search found against the baseline (a better design "
            "or not): do not state that yourself in your own sentence (not in the abstract, the results or the "
            "conclusions), and do not call any design optimal, optimised or the best, in words or in a figure caption, "
            "beyond what that line says; refer to the section. Every number you do "
            "write about the best design, the baseline or the improvement must be one of FI's (the results' "
            "`fi_search`).")
    if moved := _in_supplement(quest_root):
        note += (" The paper has no room for these tables of the section, which are in its supplement: " + "; ".join(moved)
                 + ". Say \"in the supplement\" where you refer to one, never that it is in the section or below.")
    if verdict != "verified" or not passed:
        note += (" Not every check of the best design passed (" + _verdict_short(check) + "): call it "
                 "\"the best design found\", never optimal or the best possible. FI's section states what this check "
                 "found: refer to it there" + (f", and never give it as {study_check}, which is a different check."
                                               if study_check else "."))
    # What a search reached is a bound on the best the design space holds, never that best itself: a search that found no
    # design past a value has not shown that none exists. True of every search, whatever its checks.
    ev = best.get("evaluations") if isinstance(best.get("evaluations"), dict) else {}
    compared = best.get("compared") if isinstance(best.get("compared"), dict) else {}
    every_one = ((best.get("method") or {}).get("used") == "exhaustive" and ev.get("stopped_because") == "finished"
                 and not ev.get("failed") and not compared.get("levels"))
    if every_one:
        # Every combination was evaluated and none failed: none of them does better, at the search's settings. The best is
        # chosen among those that meet every limit, so a combination that broke one may give a better objective; with none
        # that meets them there is no best to compare with. Still nothing about designs outside the combinations searched.
        if isinstance(best.get("best"), dict):
            those = "of those that meet every limit" if ev.get("infeasible") else ""
            note += (" The search evaluated every combination of the designs it searched, and none failed: say that none "
                     f"{those or 'of them'} does better at the search's numerical settings, never that no design outside "
                     "those combinations could.")
    else:
        lowest = str((best.get("objective") or {}).get("direction") or "minimise") == "minimise"
        word, bound = ("smallest", "an upper bound on the smallest") if lowest else ("largest", "a lower bound on the largest")
        note += (f" The {word} value the search reached (in any setting or alternative) is {bound} value the designs it "
                 "searched can give, not that value itself: never write, from it, that no design does better, that a "
                 "value past it cannot occur, or that a hypothesis that one exists is refuted; say that the search found "
                 "none.")
    note += not_all_searched(best)
    if reference_outcome(best, check):
        # The plan named designs to compare with: FI states the best design found against them, by their values. The
        # plan's own label for one is the plan's description, not a fact FI checked, and its value is FI's.
        note += (" The plan named designs to compare the best design with; the section states the best design found "
                 "against them, each by its design-variable values. Do not restate that comparison, do not call such a "
                 "design known or its value confirmed, and do not name it by the plan's label as if FI had checked the "
                 "label: name it by its values, or refer to the section.")
    starts = ((check or {}).get("checks") or {}).get("starts") if isinstance(check, dict) else None
    if isinstance(starts, dict) and starts.get("status") == "failed":
        # Only a failed comparison: ``unverified`` is one start, or starts with nothing to compare.
        note += " The search's starting points found different best designs, so even the search's own best is not settled."
    target = best.get("target") if isinstance(best.get("target"), dict) else None
    if target and target.get("from") == "refine":
        reached = target.get("reached_at_finest_settings")
        note += (" The person running the study asked for a target after the first result; the section says whether it was reached ("
                 + ("reached" if reached else "not reached" if reached is False else "not confirmed") + "): say so "
                 "plainly in the abstract or the conclusions.")
    if account := account_note(quest_root):
        note += "\n\n" + account
    return note


# ---- the person ----------------------------------------------------------------------------------------------------


def summary_line(quest_root: Path) -> str:
    """One plain line: the best design, its improvement over the baseline, what the check says, the target. ``""``
    without a search."""
    rec = records(quest_root)
    best, check = rec["best_design"], rec["optimum_check"]
    if not isinstance(best, dict):
        return ""
    objective = best.get("objective") or {}
    quantity = str(objective.get("quantity") or "the objective")
    u = f" {objective['unit']}" if objective.get("unit") else ""
    chosen = (check or {}).get("best") if isinstance((check or {}).get("best"), dict) else None
    design = (chosen or {}).get("design") or (best.get("best") or {}).get("design")
    if not design:
        return f"no design that meets every limit was found ({_VERDICT_SHORT.get(str((check or {}).get('verdict')), 'not checked')})"
    imp = (check or {}).get("improvement") if chosen else None
    value = (imp or {}).get("value") if imp else (best.get("improvement") or {}).get("value")
    text = _design(design)
    # FI's own count says the winner's search evaluated only its start (unless the check reported another design): the
    # line says so, by the rule the section follows, never as an ordinary result.
    only = _search.record_only_start(best) if _search.reported_design(check or {})[0] is None else None
    if only is not None:
        text += f" (at the starting design: {_search.only_start_says(only, best.get('best'))})"
    if _num(value) and value > 0 and isinstance(imp, dict) and imp.get("shown") is False:
        # Ahead by less than the bar the check holds "better" to: worded as the headline words it (:func:`search_outcome`).
        text += f" — {quantity} not shown to be better than the baseline ({_fmt(value)}{u} ahead"
        if _num(imp.get("numerical_error")):
            text += f", ± {_fmt(imp['numerical_error'])}{u}"
        text += ")"
    elif _num(value):
        text += (f" — {quantity} {_fmt(abs(value))}{u} {'better' if value > 0 else 'worse'} than the baseline"
                 if value else f" — {quantity} no better than the baseline")
        if imp and _num(imp.get("numerical_error")):
            text += f" (± {_fmt(imp['numerical_error'])}{u})"
    top = best.get("best") if isinstance(best.get("best"), dict) else None
    if top is not None and chosen is None:
        # The best design's value is the search's pick and FI's check reported no design: said with the section's words,
        # and with the check's own value of the pick at the level it has when the check holds one.
        won_fact, _levels, exact = picked_facts(quest_root, best)
        unit = str(objective.get("unit") or "")
        said = _search.picked_words(won_fact, top.get("objective"), sign=_sign(best), unit=unit,
                                    entry=best.get("entry"), exact=exact, digits=4, fmt=_fmt)
        if said:
            again = _again(check, top.get("design"), winner=True, unit=unit)
            text += f" (the best design's {quantity}: {said}; {again})"
    verdict = str((check or {}).get("verdict") or "unverified")
    if verdict == "verified" and _check.verdict_phrase(verdict, (check or {}).get("improvement")) != _check.VERDICTS[verdict]:
        # Above the plan's threshold, but not more than the numerical error of the two designs: not said to "hold".
        text += "; above the plan's threshold at finer numerical settings, but not shown to be more than their numerical error"
    else:
        text += f"; {_verdict_short(check)}"
    if _better.missed(quest_root):
        text += "; at a setting where a better design is known, the same search did not find one"
    if named := reference_outcome(best, check):
        text += "; " + named[0].lower() + named[1:].rstrip(".")
    comparison = (best.get("compared") or {}).get("comparison") if isinstance(best.get("compared"), dict) else None
    if isinstance(comparison, dict) and comparison.get("says_1"):
        text += "; " + str(comparison["says_1"]).rstrip(".")
        if comparison.get("statement_1"):
            text += "; " + _search.second_statement(comparison, (check or {}).get("alternatives")).rstrip(".")
    target = best.get("target") if isinstance(best.get("target"), dict) else None
    if target and _num(target.get("value")):
        reached = target.get("reached_at_finest_settings")
        text += (f"; target {_fmt(target['value'])}{u}: "
                 + ("reached" if reached else "not reached" if reached is False else "not confirmed"))
    return text


def files(quest_root: Path) -> list[dict[str, str]]:
    """The files of a search for the best design a person opens, those that exist: ``[{"label", "path"}]`` (``path``
    relative to the quest folder)."""
    root = Path(quest_root)
    out = []
    for label, rel in (("The best design (readable)", READABLE_PATH), ("The best design (data)", _optimise.BEST_PATH),
                       ("Every evaluation of the search", _optimise.LEDGER_PATH),
                       ("The check at finer numerical settings", _check.CHECK_PATH),
                       ("The search's progress", PROGRESS_FIGURE)):
        if (root / rel).is_file():
            out.append({"label": label, "path": rel.as_posix()})
    return out


def write_readable(quest_root: Path, block: dict[str, Any] | None = None) -> Path | None:
    """``results/best_design.md``: the section as a file of its own, for a person to open. ``None`` without a search
    (or when it cannot be written: never a reason to stop)."""
    text = section(quest_root, block, heading_level=1, full=True)
    if not text:
        return None
    path = Path(quest_root) / READABLE_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        return None
    return path
