"""FI checks the best design its search found, at finer numerical settings, before anything is written about it.

A search scores every design at the search's own numerical settings (a coarse mesh, a large time step, few runs): the
cheapest settings at which the search can afford its budget. A search is also very good at finding where those settings
are wrong: a coarse mesh that underestimates the temperature at one fin spacing makes that spacing look best. So after
the search (:mod:`core.optimise`), the ENGINE (never the simulation's script, which does not know it is being checked)
evaluates again, through the same harness and in a process of its own for each design:

1. **Refinement**: the best designs of the search (the best of each starting point, up to
   :data:`core.optimisation_plan.CHECK_CANDIDATES`) and the baseline, at each finer level of the numerical settings (the
   plan's ``check`` values, or FI's fixed rule: half, then a quarter of the search value; which one is recorded). The
   best design is chosen at the finest level, not at the search's: the best there of these designs that meets every
   limit (when nothing the search found beat the baseline, the baseline is the search's best design and is one of them,
   the first of equals: reported, it is the design that is nudged); each design's numerical error is estimated from how
   its value changes from level to level (Roache's grid-convergence index: a safety factor of 1.25 and the observed order
   with three levels or more, 3 with two).
2. **Limits**: every limit is checked at the finest level (with the plan's ``constraint_margin``). When the search's best
   breaks one there, the next candidate that meets every limit is used, and the record says so.
3. **Improvement over the baseline**: at the finest level, against the plan's threshold for "better" when it gives one,
   else against the numerical error of the two designs (the improvement must be larger than their errors added). Whether
   it is larger than that error is recorded either way. With randomness, the baseline and the best design are run again
   with fresh seeds the search never used (the same seeds for both, so they are compared run by run), and the improvement
   is the lower end of its 95% interval.
4. **Starting points**: whether the best designs from different starting points agree at the finest level.
5. **Neighbourhood**: each variable of the best design nudged both ways (2% of its range, or one whole number), at the
   finest level: a nearby design that is better means the search had not finished; a variable whose nudge changes nothing
   is probably not used by the simulation; a design at the edge of its range may be better outside it.
6. **Budget**: whether the search stopped because it converged, or because its budget or its time ran out.

With randomness, the search's own best design is also run again at the search's own settings, on seeds the search never
used (:data:`core.optimisation_plan.FRESH_RUNS` runs at the least, as many as the check's own runs when those are more):
the search's best value is the best of many evaluations that all used the same random numbers, so it sits above (or
below) its design's own value; these runs are values that were not picked (``search_best.fresh``). They judge nothing
the verdict rests on. When the simulation returned the objective's error as 0 (or as too small to move a printed digit)
with each of them while two of them differ by more than 4 standard errors of their difference plus half a printed digit,
that error is contradicted by FI's own runs, and the record says so.

The check never stops the quest: a failed check is the study's honest result ("the improvement over the baseline
disappears at finer settings"), written into ``needs/OPTIMUM_CHECK.json`` (one plain verdict and a plain sentence per
check, with the numbers) and run.log, and it limits the evidence level (:func:`evidence_gaps`). Its evaluations are its
own: they are not taken from the search's budget, and they share the one time limit (``execution.timeout_s``) with the search, the check
getting what the search left; a check cut short by it is ``unverified``, never a pass.

Like :mod:`core.optimise_search`, the check itself is a generator that asks for evaluations and is sent the answers
(:func:`check`), so the same logic runs through FI's harness (:func:`run_check`) and in-process (:func:`check_sync`).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

from . import optimisation_plan as _plan
from . import optimise_search as _search
from . import stats as _stats

SCHEMA = "fi.optimum-check/v1"
CHECK_PATH = Path("needs") / "OPTIMUM_CHECK.json"
RECORD = Path(".fi") / "optimisation" / "check.json"
#: Seconds between the progress lines of a running check in run.log.
PROGRESS_EVERY_S = 30
#: The environment variable that tells the analysis script where FI's check is.
CHECK_ENV = "FI_OPTIMUM_CHECK"
#: How far each variable is nudged around the best design, as a share of its range.
NUDGE = 0.02
#: The seed family of the check's fresh runs (never one the search used).
SEED_KEY = "fi-optimum-check"
VERDICTS = {
    "verified": "the improvement over the baseline holds at finer numerical settings",
    "improvement_not_shown": "the improvement over the baseline is not shown at finer numerical settings",
    "infeasible": "no design found meets every limit at finer numerical settings",
    "not_local_optimum": "a nearby design is better at finer numerical settings, so the search had not finished",
    "unverified": "the best design could not be checked at finer numerical settings",
}
PASSED, FAILED, NOT_CHECKED = "passed", "failed", "not_checked"
#: What a ``verified`` check says when the improvement is above the plan's threshold but FI's own estimate of the numerical
#: error of the two designs is as large or larger (``improvement.beyond_numerical_error`` is ``False``): the improvement is
#: not said to "hold".
VERIFIED_NOT_BEYOND_ERROR = ("the improvement over the baseline is above the plan's threshold at finer numerical settings, "
                             "but is not shown to be more than their numerical error")


def verdict_phrase(verdict: str, improvement: Any = None) -> str:
    """The verdict as a phrase, from the check's own record: a ``verified`` improvement that is not beyond the numerical
    error of the two designs is said so, never as one that "holds"."""
    if verdict == "verified" and isinstance(improvement, dict) and improvement.get("beyond_numerical_error") is False:
        return VERIFIED_NOT_BEYOND_ERROR
    return VERDICTS.get(verdict, verdict)


def says_of(record: Any) -> str:
    """The check's one sentence for a reader, from its record. A record written before the verdict was qualified (a
    ``verified`` improvement not beyond the numerical error, opening "The improvement ... holds") is said the qualified way
    too: the opening FI's own template wrote is replaced, the check's reason after it is kept."""
    if not isinstance(record, dict):
        return ""
    says = str(record.get("says") or "")
    old = VERDICTS["verified"][0].upper() + VERDICTS["verified"][1:] + ":"
    new = verdict_phrase(str(record.get("verdict") or ""), record.get("improvement"))
    if says.startswith(old) and new != VERDICTS["verified"]:
        return new[0].upper() + new[1:] + ":" + says[len(old):]
    return says


BLIND_SPOTS = [
    "Refining the numerical settings rules out a numerical error only: an error of the model itself (an assumption, a "
    "material value) is the same at every setting, so the improvement is an improvement within the model.",
    "The numerical error is estimated from how the values change from one setting to the next (a grid-convergence "
    "estimate); a simulation that is far from converged at every level can look converged.",
]


class _Stop(Exception):
    """The check's time is up."""


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fmt(value: Any) -> str:
    if isinstance(value, list):  # a design variable that is an array: as the paper's section on the best design prints it
        from . import best_design_report as _report

        return _report._fmt(value)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.4g}"
    return str(value)


def _describe(design: dict[str, Any]) -> str:
    return ", ".join(f"{k} = {_fmt(v)}" for k, v in design.items())


# --- the numerical settings of each level ----------------------------------------------------------------------------


def levels_of(block: dict[str, Any]) -> dict[str, Any]:
    """The finer levels the check evaluates at: ``levels`` (one dict of setting values per level, coarse to fine),
    ``ratios`` (the refinement ratio from the level before, the search's settings first: the smallest among the settings
    that change at that step), ``where`` (``plan`` or ``rule`` for each setting) and ``search``. With no numerical setting
    named, one level at the search's own settings (a repeat, which cannot show a numerical error)."""
    settings = block.get("numerical_settings") if isinstance(block.get("numerical_settings"), dict) else {}
    search = _search.search_settings(block)
    if not settings:
        return {"search": search, "levels": [{}], "ratios": [None], "where": {}, "named": False}
    per: dict[str, tuple[float, list[float], str, str]] = {}
    for name, setting in settings.items():
        setting = setting if isinstance(setting, dict) else {"search": setting}
        values, where = _plan.check_levels(setting)
        per[str(name)] = (setting["search"], list(values), where, str(setting.get("finer") or "smaller"))
    count = max(len(v[1]) for v in per.values())
    levels = [{name: vals[min(i, len(vals) - 1)] for name, (_s, vals, _w, _f) in per.items()} for i in range(count)]
    ratios: list[float | None] = []
    before = {name: s for name, (s, _v, _w, _f) in per.items()}
    for level in levels:
        changed = []
        for name, value in level.items():
            prev, finer = float(before[name]), per[name][3]
            ratio = (prev / float(value)) if finer == "smaller" else (float(value) / prev)
            if ratio > 1.0 + 1e-12:
                changed.append(ratio)
        ratios.append(min(changed) if changed else None)
        before = dict(level)
    return {"search": search, "levels": levels, "ratios": ratios,
            "where": {name: w for name, (_s, _v, w, _f) in per.items()}, "named": True}


# --- the numerical error of one design -------------------------------------------------------------------------------


def numerical_error(values: list[float], ratios: list[float | None]) -> dict[str, Any]:
    """The numerical error of the finest of ``values`` (coarse to fine; ``ratios[i]`` is the refinement ratio from
    ``values[i]`` to ``values[i + 1]``), after Roache's grid-convergence index: with three levels or more, the observed
    order from the finest three and a safety factor of 1.25; with two, a safety factor of 3 and an assumed first order;
    3 as well when the finest step changed the value more than the step before it (not converging) or the value swings
    back and forth. ``{"error": None}`` when there is no finer level to compare with."""
    vals = [float(v) for v in values if _number(v)]
    if len(vals) != len(values) or len(vals) < 2:
        return {"error": None, "order": None, "how": "no finer level to compare with"}
    f1, f2 = vals[-1], vals[-2]
    r21 = ratios[-1] if ratios and ratios[-1] else None
    e21 = f2 - f1
    tiny = 1e-12 * (1.0 + abs(f1))
    if r21 is None or r21 <= 1.0:
        return {"error": None, "order": None, "how": "the settings did not change between the last two levels"}
    if len(vals) == 2:
        return {"error": 3.0 * abs(e21) / (r21 - 1.0), "order": None,
                "how": "two levels only: a safety factor of 3 and an assumed first order (a third level would show "
                       "whether the values are converging)"}
    f3 = vals[-3]
    r32 = ratios[-2] if len(ratios) >= 2 and ratios[-2] else r21
    e32 = f3 - f2
    if abs(e21) <= tiny:
        return {"error": 0.0, "order": None, "how": "the two finest levels give the same value"}
    if abs(e32) <= tiny or abs(e21) > abs(e32):
        return {"error": 3.0 * abs(e21) / (r21 - 1.0), "order": None, "asymptotic": False,
                "how": "the finest step changed the value more than the step before it: not converging yet (safety "
                       "factor 3)"}
    s = 1.0 if e32 / e21 > 0 else -1.0
    if s < 0:
        # No order can be observed: the error is bounded by the largest change itself, three times over (on sequences
        # with a known value -- smooth and slowly decaying swings, no convergence, values counted on a grid, noise --
        # this covered the true error at least 96.5% of the time; dividing by r21 - 1 as well, as for a first order,
        # covered it at most 0.7 points more with an error twice as wide).
        return {"error": 3.0 * max(abs(e21), abs(e32)), "order": None, "asymptotic": False,
                "how": "the value swings back and forth as the settings get finer (three times its largest change)"}
    p = 1.0
    for _ in range(200):
        q = math.log((r21 ** p - s) / (r32 ** p - s)) if abs(r21 - r32) > 1e-12 else 0.0
        new = abs(math.log(abs(e32 / e21)) + q) / math.log(r21)
        if not math.isfinite(new):
            break
        if abs(new - p) < 1e-10:
            p = new
            break
        p = new
    p = min(max(p, 0.5), 8.0)
    return {"error": 1.25 * abs(e21) / (r21 ** p - 1.0), "order": round(p, 4), "asymptotic": True,
            "how": f"three levels: observed order {p:.2f}, safety factor 1.25"}


# --- the check -------------------------------------------------------------------------------------------------------


def _limits(block: dict[str, Any]) -> list[tuple[str, str, float, str]]:
    out = []
    for c in block.get("constraints") or []:
        parsed = _search._parse_limit(c.get("limit"))
        if parsed is not None:
            out.append((str(c["quantity"]), parsed[0], parsed[1], str(c.get("unit") or "")))
    return out


def _slack(op: str, bound: float, value: float) -> float:
    return bound - value if op == "<=" else value - bound


def candidates(block: dict[str, Any], rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """The designs the check recomputes besides the baseline: the best design (other than the baseline) that met every
    limit from each starting point (the global stage, a coarse scan and an exhaustive run count as one each), best first,
    at most ``count``. A design two starting points both found is recomputed once; ``also_found_by`` names the others."""
    space = _search.Space(block["design_variables"])
    sign = _search._sign(block)
    base_key = space.key(space.canonical(block["baseline"]["values"]))
    # (a design the plan names, ``stage`` ``reference``, is not one the search found: it is checked beside the baseline)
    feasible = [r for r in rows if isinstance(r, dict) and r.get("event", "evaluation") == "evaluation"
                and r.get("status") == "ok" and r.get("feasible") and _number(r.get("objective"))
                and r.get("stage") != _search.REFERENCE]
    groups: dict[str, dict[str, Any]] = {}
    for row in sorted(feasible, key=lambda r: (sign * r["objective"], r.get("n") or 0)):
        key = space.key(space.canonical(row["design"]))
        if key == base_key:
            continue
        group = str(row.get("start")) if row.get("start") is not None else str(row.get("stage"))
        groups.setdefault(group, {**row, "group": group, "key": key, "also_found_by": []})
    out: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    for row in sorted(groups.values(), key=lambda r: (sign * r["objective"], r.get("n") or 0)):
        if row["key"] in by_key:
            by_key[row["key"]]["also_found_by"].append(row["group"])
            continue
        if len(out) >= max(1, count):
            continue
        by_key[row["key"]] = row
        out.append(row)
    return out


def _starts(rows: list[dict[str, Any]]) -> set[Any]:
    """The starting points the search ran from (a local search's ``start``), among the evaluations that worked."""
    return {r.get("start") for r in rows if isinstance(r, dict) and r.get("status") == "ok"
            and r.get("start") is not None and r.get("stage") not in ("baseline", "scan", "global", _search.REFERENCE)}


def _threshold(block: dict[str, Any], base_value: float) -> tuple[float | None, dict[str, Any] | None]:
    tolerance = block.get("improvement_tolerance")
    value = tolerance.get("value") if isinstance(tolerance, dict) else tolerance
    if not _number(value):
        return None, None
    mode = str(tolerance.get("mode") or "absolute") if isinstance(tolerance, dict) else "absolute"
    in_unit = float(value) * abs(base_value) if mode == "relative" else float(value)
    return in_unit, {"value": value, "mode": mode, "in_unit": in_unit}


def check(block: dict[str, Any], search_record: dict[str, Any], rows: list[dict[str, Any]], *, noisy: bool = False,
          check_runs: int = 1, error_name: str | None = None):
    """The check as a generator of requests (see the module docstring); returns the record (without the file hashes
    and the seeds, which :func:`run_check` adds). A request is ``{"kind": "evaluate", "cell", "design", "level", "role"}``
    and its answer ``{"values": {...}, "trials": [{...}, ...]}``, ``{"failed": why}`` or ``{"stop": "time"}``. The run of
    the search's best design again at the search's settings (``noisy`` only) is the one request with ``"role": "fresh"``
    and ``"runs"``, its own number of runs, and ``"first"``, the number of its first run in the check's family of seeds
    when the check's own runs used the ones before it at that same cell (no numerical setting named); ``error_name``: the name the simulation returns the objective's error under
    (:func:`core.optimise_search.error_names`), ``None`` when the plan declares the objective exact or names none."""
    if not isinstance(search_record.get("best"), dict):
        return _nothing_to_check(block, search_record)
    best_level = search_record["best"].get("level")
    whole_block = block  # the plan's block, before it is held at the best alternative's conditions
    if isinstance(best_level, dict) and best_level:
        # A study that compares named alternatives searched each one: the best design belongs to one of them, and so do
        # the baseline and the other designs the check recomputes (a design means something only under its alternative).
        block = _search.level_block(block, best_level)
        rows = [r for r in rows if isinstance(r, dict) and r.get("level") == best_level]
    objective = block["objective"]
    quantity = str(objective["quantity"])
    space = _search.Space(block["design_variables"])
    info = levels_of(block)
    levels = info["levels"]
    finest = len(levels) - 1
    limits = _limits(block)
    margin = float(block["constraint_margin"]) if _number(block.get("constraint_margin")) else 0.0
    sign = _search._sign(block)
    counts = {"designs": 0, "failed": 0}
    # Everything the check asks, answers or remembers is keyed by alternative + design + finer level: the best design of
    # another alternative (the empty key is the best alternative's own) is recomputed under its own conditions and two
    # alternatives with the same design numbers never share an answer.
    cache: dict[tuple[str, str, int], dict[str, Any]] = {}
    pending: dict[tuple[str, str, int], Any] = {}  # answers asked for together (evaluate_level), each used once by evaluate
    alt_blocks: dict[str, dict[str, Any]] = {}  # the plan's block held at each other alternative, by its key

    def block_of(alt: str) -> dict[str, Any]:
        return alt_blocks[alt] if alt else block

    def evaluate(design: dict[str, Any], level: int, role: str, alt: str = ""):
        design = space.canonical(design)
        key = (alt, space.key(design), level)
        if key in cache:
            return cache[key]
        if key in pending:
            reply = pending.pop(key)
        else:
            cell = {**_search.cell_of(block_of(alt), design), **levels[level]}
            reply = yield {"kind": "evaluate", "cell": cell, "design": dict(design), "level": level, "role": role,
                           **({"alternative": alt} if alt else {})}
        return judge(key, reply)

    def ask_together(asks: list[tuple]):
        """Every ``(design, level, role[, alternative])`` in ``asks`` asked for as ONE request: they do not depend on
        each other's answers, so they run at the same time. The answers wait in ``pending`` and are judged, one by one in
        the order of ``asks``, by :func:`evaluate`, as one after another would be (the caller clears ``pending``)."""
        todo, keys = [], []
        for design, level, role, *more in asks:
            alt = more[0] if more else ""
            design = space.canonical(design)
            key = (alt, space.key(design), level)
            if key in cache or key in keys:
                continue
            keys.append(key)
            todo.append({"kind": "evaluate", "cell": {**_search.cell_of(block_of(alt), design), **levels[level]},
                         "design": dict(design), "level": level, "role": role, **({"alternative": alt} if alt else {})})
        if len(todo) > 1:
            replies = yield {"kind": "evaluate_many", "requests": todo}
            replies = list(replies) if isinstance(replies, list) else []
            pending.update({key: replies[k] if k < len(replies) else None for k, key in enumerate(keys)})

    def judge(key: tuple[str, str, int], reply: Any) -> dict[str, Any]:
        reply = reply if isinstance(reply, dict) else {"failed": "no answer for this design"}
        if reply.get("stop"):
            raise _Stop()
        part = "alternatives" if key[0] else "designs"
        counts[part] = counts.get(part, 0) + 1
        judged = _search.judge(block, reply.get("values") if "values" in reply else None,
                               str(reply.get("failed") or ""))
        if judged["status"] != "ok":
            counts["failed_alternatives" if key[0] else "failed"] = counts.get(
                "failed_alternatives" if key[0] else "failed", 0) + 1
        runs = [float(t[quantity]) for t in reply.get("trials") or [] if isinstance(t, dict) and _number(t.get(quantity))]
        judged = {**judged, "runs": runs}
        cache[key] = judged
        return judged

    def has_answer(design: dict[str, Any], level: int, alt: str = "") -> bool:
        """An answer exists for this design at this level: it came with the batch, or an earlier request had it."""
        key = (alt, space.key(space.canonical(design)), level)
        return key in pending or key in cache

    def judge_together(asks: list[tuple]):
        """Judge, in the order of ``asks``, the answers :func:`ask_together` left in ``pending``. Every run that finished
        is recorded, wherever it stands in the batch; a design that was not run (its answer is a stop) is left as not run;
        and only after all the finished answers are recorded does the check stop. (Run one after another, the answers
        before the first stop are the ones that exist, so with no stop the record is the same.)"""
        stopped = False
        for design, level, role, store, *more in asks:
            alt = more[0] if more else ""
            if stopped and not has_answer(design, level, alt):
                continue  # no answer exists for this one and the time is up: not run
            try:
                store((yield from evaluate(design, level, role, alt)))
            except _Stop:
                stopped = True
        if stopped:
            raise _Stop

    search_base = search_record.get("baseline") or {}
    k = min(_plan.CHECK_CANDIDATES, max(1, int((search_record.get("evaluations") or {}).get("starts") or 1)))
    base = {"design": space.canonical(block["baseline"]["values"]), "role": "baseline",
            "search": search_base.get("objective"), "search_constraints": dict(search_base.get("constraints") or {}),
            "levels": [None] * len(levels)}
    cands = [{"design": space.canonical(c["design"]), "role": "candidate", "search": c["objective"],
              "search_constraints": dict(c.get("constraints") or {}), "levels": [None] * len(levels),
              "group": c["group"], "search_n": c.get("n"), "also_found_by": list(c["also_found_by"])}
             for c in candidates(block, rows, k)]
    refs, linked = _references(block, rows, search_record, space, base, cands, levels)
    probes: dict[str, Any] = {}
    finished = True
    try:
        # The baseline and the best designs at every finer level, coarse to fine, are asked for as one request (they do
        # not depend on each other); then the neighbourhood of the design chosen at the finest level, at the finest
        # level, as another. Each is judged in the order one after another would be, so a stop keeps what came before.
        every = [(item, level) for level in range(len(levels)) for item in [base, *cands, *(refs or [])]]
        try:
            yield from ask_together([(item["design"], level, item["role"]) for item, level in every])
            yield from judge_together([(item["design"], level, item["role"], _store(item["levels"], level))
                                       for item, level in every])
        finally:
            pending.clear()
        chosen = _choose_reported(base, cands, search_record, space, refs, finest, limits, margin, sign)
        if chosen is not None:
            try:
                yield from _probe(space, chosen, finest, evaluate, probes, ask_together, has_answer)
            finally:
                pending.clear()
    except _Stop:
        finished = False
    # Statement 2 of a comparison ("still ahead at finer settings"): when the search earned the first statement, the best
    # design of EVERY other searched alternative is recomputed here too, at each finer level, under its own conditions.
    # Cut short by the time limit, it leaves the check of the best design as it is and the second statement unmade.
    others: list[dict[str, Any]] = []
    others_done = True
    comparison = (search_record.get("compared") or {}).get("comparison") if isinstance(search_record.get("compared"), dict) else None
    if (isinstance(comparison, dict) and comparison.get("statement_1") and finished and info["named"]
            and isinstance(best_level, dict) and best_level):
        for entry in (search_record.get("compared") or {}).get("levels") or []:
            if (isinstance(entry, dict) and isinstance(entry.get("best"), dict) and entry.get("level") != best_level
                    and not entry.get("same_as") and entry.get("status") != "not_searched"):
                alt = _search.level_key(entry["level"])
                alt_blocks[alt] = _search.level_block(whole_block, entry["level"])
                others.append({"design": space.canonical(entry["best"]["design"]), "role": "alternative",
                               "search": entry["best"].get("objective"),
                               "search_constraints": dict(entry["best"].get("constraints") or {}),
                               "levels": [None] * len(levels), "alt": alt, "level": dict(entry["level"])})
        try:
            every_other = [(item, level) for level in range(len(levels)) for item in others]
            try:
                yield from ask_together([(item["design"], level, item["role"], item["alt"]) for item, level in every_other])
                yield from judge_together([(item["design"], level, item["role"], _store(item["levels"], level), item["alt"])
                                           for item, level in every_other])
            finally:
                pending.clear()
        except _Stop:
            others_done = False
    # The search's own best design again at the search's own settings, on the check's seeds (never the search's): values
    # that were not picked among the search's evaluations. Last, so a time limit here leaves every part of the check as it
    # was; it judges nothing the verdict rests on.
    fresh = None
    if noisy:
        pick = space.canonical(search_record["best"]["design"])
        runs = _plan.fresh_runs(check_runs)
        cell = _search.cell_of(block, pick)
        # With no numerical setting named, a level of the check is the search's own settings: the check has run this cell
        # on the family's first ``check_runs`` seeds already, so these runs take the seeds after them (``first``).
        first = check_runs if any({**cell, **level} == cell for level in levels) else 0
        reply = (yield {"kind": "evaluate", "cell": cell, "design": dict(pick), "level": None, "role": "fresh",
                        "runs": runs, **({"first": first} if first else {})}) if finished and others_done else {"stop": "time"}
        fresh = _fresh(reply, quantity, error_name, search_record["best"].get("objective"),
                       int(search_record.get("runs_per_evaluation") or 1), asked=runs)
    return _record(block, search_record, info, base, cands, probes, rows=rows, finished=finished, limits=limits,
                   margin=margin, noisy=noisy, check_runs=check_runs, counts=counts,
                   alternatives=(others, others_done, best_level if others else None), refs=refs, linked=linked,
                   fresh=fresh)


#: A run's value of the objective and the error returned with it are read to the digits run.log prints them with.
FRESH_DIGITS = 6


def _fresh(reply: Any, quantity: str, error_name: str | None, search_value: Any, search_runs: int, *,
           asked: int) -> dict[str, Any]:
    """The record of the search's best design run again at the search's settings (``asked`` runs): each run's value of
    the objective (``values``), the error the simulation returned with it (``returned_errors``, ``None`` when it returned
    none), their ``mean``, the search's value minus that mean (``gap``), and ``zero_error_contradicted``: every run
    returned an error no larger than half the last digit printed (:data:`FRESH_DIGITS` significant digits), and two of
    the values differ by more than 4 x sqrt(e1^2 + e2^2) (their own two errors) plus that half digit. ``attempted``: the
    runs made (``asked`` once the request ran, 0 when the time limit came first). Fewer than ``asked`` finite values
    (a NaN, an inf, a run with no row) give no values at all: fewer runs are not the check that was set. ``not_run``
    says why there are no values."""
    def none(why: str, attempted: int = 0) -> dict[str, Any]:
        return {"values": [], "runs": 0, "attempted": attempted, "not_run": why, "search_runs": search_runs}

    reply = reply if isinstance(reply, dict) else {}
    if reply.get("stop") or not reply:
        return none("the check's time limit ran out")
    if reply.get("failed") is not None:
        return none(f"the run failed: {str(reply.get('failed'))[:200]}", asked)
    trials = [t for t in reply.get("trials") or [] if isinstance(t, dict) and _number(t.get(quantity))]
    if len(trials) < asked:
        return none(f"only {len(trials)} of the {asked} runs returned a finite value of the objective"
                    if trials else "the runs returned no value of the objective", asked)
    values = [float(t[quantity]) for t in trials]
    errors = [float(t[error_name]) if error_name and _number(t.get(error_name)) else None for t in trials]
    mean = math.fsum(values) / len(values)
    half = _search._rounding(mean, FRESH_DIGITS)
    # Two runs contradict the errors returned with them when their values differ by more than 4 standard errors of the
    # difference, sqrt(e1^2 + e2^2), plus half the last digit printed (with errors of 0: any difference a digit shows).
    contradicted = (all(e is not None and abs(e) <= half for e in errors)
                    and any(abs(values[i] - values[j]) > 4.0 * math.hypot(errors[i], errors[j]) + half
                            for i in range(len(values)) for j in range(i + 1, len(values))))
    return {"values": values, "runs": len(values), "attempted": asked, "returned_errors": errors, "mean": mean,
            "gap": float(search_value) - mean if _number(search_value) else None,
            "zero_error_contradicted": contradicted, "search_runs": search_runs}


def _references(block: dict[str, Any], rows: list[dict[str, Any]], search_record: dict[str, Any], space: Any,
                base: dict[str, Any], cands: list[dict[str, Any]],
                levels: list[Any]) -> tuple[list[dict[str, Any]] | None, list[tuple[dict[str, Any], Any]]]:
    """``(refs, linked)``. ``refs``: the designs the plan names (``known_designs``,
    :func:`core.optimise_search.reference_designs`) that the check evaluates beside the baseline at every finer level,
    outside the cut of :func:`candidates`; ``None`` when the plan names none. ``linked``: each design the plan names that
    is one of the search's own best designs (a candidate, or the search's best), with that candidate (``None`` for a
    search's best outside the candidates): it is not evaluated twice, and never compared with itself. ``search_pick``
    says that it is the search's own pick (its ``best``), not only one of the candidates."""
    if "known_designs" not in block:
        return None, []
    best = search_record.get("best") if isinstance(search_record.get("best"), dict) else None
    by_key = {space.key(c["design"]): c for c in cands}
    best_key = space.key(space.canonical(best["design"])) if best is not None else None
    out, linked = [], []
    for ref in _search.reference_designs(block)[0]:
        key = space.key(ref["design"])
        info = {"design": ref["design"], "role": "reference", "index": ref["index"], "source": ref["source"],
                "stated": ref.get("stated"), "tolerance": ref.get("tolerance"), "at": ref.get("at")}
        if key in by_key or key == best_key:
            linked.append(({**info, "search_pick": key == best_key}, by_key.get(key)))
            continue
        row = next((r for r in rows if isinstance(r, dict) and isinstance(r.get("design"), dict)
                    and space.key(space.canonical(r["design"])) == key), None)
        out.append({**info, "search": (row or {}).get("objective"),
                    "search_constraints": dict((row or {}).get("constraints") or {}), "levels": [None] * len(levels)})
    return out, linked


#: The check's floor: two values closer than this times (1 + the baseline's value) are the same value (float noise).
FLOOR = 1e-9


#: Why a named design is reported when no design the search found is (``only_named`` of the check's best).
ALONE_BECAUSE = {"limits": "no design the search found meets every limit at the finest settings",
                 "no_value": "no design the search found could be evaluated at the finest settings"}


def _named_alone_says(design: dict[str, Any], alone: str | None) -> str:
    """The sentence of a named design reported because no design the search found meets every limit at the finest
    settings (``alone`` ``"limits"``), or none gave a value there (``"no_value"``): the verdict is then that design's."""
    if alone == "no_value":
        return (f"the only design evaluated at the finest settings beside the baseline is one the plan names "
                f"({_describe(design)}); no design the search found could be evaluated there")
    return (f"the design that meets every limit at the finest settings is one the plan names ({_describe(design)}); no "
            "design the search found meets them")


def _choose_reported(base: dict[str, Any], cands: list[dict[str, Any]], search_record: dict[str, Any], space: Any,
                     refs: list[dict[str, Any]] | None, level: int, limits: list[tuple[str, str, float, str]],
                     margin: float, sign: float) -> dict[str, Any] | None:
    """The design the check reports at ``level``: the best of the search's own designs (:func:`_reportable`), or a design
    the plan names when it meets every limit there and is better than every design the search found by more than the
    check's floor (float noise is no difference), or when no design the search found meets every limit there."""
    chosen = _choose(_reportable(base, cands, search_record, space, refs), level, limits, margin, sign)
    if chosen is None or chosen.get("role") != "reference":
        return chosen
    own = _choose(_reportable(base, cands, search_record, space), level, limits, margin, sign)
    if own is None:
        return chosen
    base_value = (base["levels"][level] or {}).get("objective")
    tiny = FLOOR * (1.0 + abs(base_value)) if _number(base_value) else FLOOR
    ahead = sign * (own["levels"][level]["objective"] - chosen["levels"][level]["objective"])
    return chosen if ahead > tiny else own


def _meets(judged: dict[str, Any] | None, limits: list[tuple[str, str, float, str]], margin: float) -> bool:
    if not judged or judged.get("status") != "ok":
        return False
    for name, op, bound, _unit in limits:
        value = (judged.get("constraints") or {}).get(name)
        if not _number(value) or _slack(op, bound, float(value)) < margin:
            return False
    return True


def _choose(entries: list[dict[str, Any]], level: int, limits: list[tuple[str, str, float, str]], margin: float,
            sign: float) -> dict[str, Any] | None:
    ok = [e for e in entries if _meets(e["levels"][level], limits, margin)]
    if not ok:
        return None
    return min(ok, key=lambda e: sign * e["levels"][level]["objective"])


def _reportable(base: dict[str, Any], cands: list[dict[str, Any]], search_record: dict[str, Any],
                space: Any, refs: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The designs the check may report, the search's own best first (:func:`_choose` keeps the first of equals): the
    best designs the search found, and before them the baseline when the search's best IS the baseline. Nothing beat it
    then, so it is the design the search reports; :func:`candidates` leaves it out because it is evaluated anyway. The
    designs the plan names come last: one is reported only when it is strictly better at the finest settings than every
    design the search found."""
    best = search_record.get("best") if isinstance(search_record.get("best"), dict) else None
    if best is not None and space.key(space.canonical(best["design"])) == space.key(base["design"]):
        return [base, *cands, *(refs or [])]
    return [*cands, *(refs or [])]


def _store(slots: list, level: int) -> Callable:
    def put(judged: dict[str, Any]) -> None:
        slots[level] = judged

    return put


def _probe(space: Any, chosen: dict[str, Any], level: int, evaluate: Callable, out: dict[str, Any],
           ask: Callable | None = None, answered: Callable | None = None):
    """Each variable of the chosen design nudged both ways (2% of its range; one whole number), inside its range, into
    ``out`` (filled as it goes, so a check cut short keeps what it did). A design within half a nudge of an edge of its
    range is at that edge, and is not nudged past it. The nudges do not depend on each other's answers: with ``ask``
    they are asked for as one request, then judged one by one in the order below."""
    design = chosen["design"]
    flat = space.flat(design)
    plan: list[tuple[str, dict[str, Any], list[tuple[str, dict[str, Any], int]]]] = []
    for k in _probed(space):
        variable, kind = space.scalars[k], space.scalar_kinds[k]
        name = str(variable["name"])  # an element of an array variable is named `source[1,3]`
        if kind == "choice":
            continue
        low, high, x = float(variable["low"]), float(variable["high"]), float(flat[k])
        step = 1.0 if kind == "integer" else NUDGE * (high - low)
        edge = "low" if x - low < step / 2 else "high" if high - x < step / 2 else None
        sides: list[tuple[str, dict[str, Any], int]] = []
        for side, value in (("down", max(low, x - step)), ("up", min(high, x + step))):
            if (side == "down" and edge == "low") or (side == "up" and edge == "high"):
                continue
            moved = list(flat)
            moved[k] = int(round(value)) if kind == "integer" else _search._snap(value)
            nudged = space.fold(moved)
            if space.key(space.canonical(nudged)) == space.key(space.canonical(design)):
                continue
            sides.append((side, nudged, k))
        plan.append((name, {"at_bound": edge, "step": step, "sides": {}, "value": flat[k]}, sides))
    if ask is not None:
        yield from ask([(nudged, level, "probe") for _n, _e, sides in plan for _s, nudged, _k in sides])
    stopped = False
    for name, entry, sides in plan:
        for side, nudged, k in sides:
            if stopped and not (answered is not None and answered(nudged, level)):
                continue  # not run: the time is up and no answer exists for this one
            if not stopped:
                out.setdefault(name, entry)
            try:
                judged = yield from evaluate(nudged, level, "probe")
            except _Stop:
                stopped = True
                continue
            out.setdefault(name, entry)  # (after a stop, a variable is named once one of its nudges was run)
            entry["sides"][side] = {"value": space.flat(space.canonical(nudged))[k], "judged": judged}
        if not sides and not stopped:
            out[name] = entry  # a variable at both of its edges has no nudge, and is still named
    if stopped:
        raise _Stop


def _array_of(name: str) -> str:
    """The array variable an element's name belongs to (``source[1,3]`` -> ``source``); a scalar's own name."""
    return name.split("[", 1)[0] if name.endswith("]") and "[" in name else name


def _by_array(items: list[tuple[str, str]]) -> dict[tuple[str, str], list[int]]:
    """The positions of ``(name, side)`` items, grouped by the array the name belongs to and the side: the elements of
    one array that share a finding are said once, with their count, not once each."""
    out: dict[tuple[str, str], list[int]] = {}
    for i, (name, side) in enumerate(items):
        out.setdefault((_array_of(name), side), []).append(i)
    return out


def _probed_count(probes: dict[str, Any], array: str) -> int:
    return sum(1 for name in probes if _array_of(name) == array)


def _probed(space: Any) -> list[int]:
    """The coordinates the check nudges: every number of a scalar variable, and at most ``PROBE_ELEMENTS`` elements of an
    array variable, spread evenly over it (two evaluations per element would otherwise be the whole check)."""
    groups: dict[str, list[int]] = {}
    for k in getattr(space, "free", range(len(space.scalars))):  # an element held at its one value is not nudged
        v = space.scalars[k]
        groups.setdefault(str(v.get("of") or v["name"]), []).append(k)
    out: list[int] = []
    for members in groups.values():
        if len(members) > _plan.PROBE_ELEMENTS:
            members = [members[int(j * len(members) / _plan.PROBE_ELEMENTS)] for j in range(_plan.PROBE_ELEMENTS)]
        out.extend(members)
    return sorted(out)


def _same(a: dict[str, Any], b: dict[str, Any], space: Any) -> bool:
    ua, ub = space.unit(space.canonical(a)), space.unit(space.canonical(b))
    return max((abs(x - y) for x, y in zip(ua, ub)), default=0.0) < 0.01


def _series(item: dict[str, Any], name: str | None = None) -> list[Any]:
    """The value of the objective (or of one constrained quantity) at the search's settings, then at each level."""
    if name is None:
        return [item.get("search"), *[(j or {}).get("objective") for j in item["levels"]]]
    return [(item.get("search_constraints") or {}).get(name),
            *[((j or {}).get("constraints") or {}).get(name) for j in item["levels"]]]


def _o(op: str) -> str:
    return "at most" if op == "<=" else "at least"


def _record(block, search_record, info, base, cands, probes, *, rows, finished, limits, margin, noisy, check_runs,
            counts, alternatives=None, refs=None, linked=(), fresh=None):  # noqa: ANN001,C901 -- one pass over what the check measured, check by check
    objective = block["objective"]
    unit = str(objective.get("unit") or "")
    u = f" {unit}" if unit else ""
    sign = _search._sign(block)
    space = _search.Space(block["design_variables"])
    levels, ratios, named = info["levels"], info["ratios"], info["named"]
    finest = len(levels) - 1
    floor = FLOOR
    checks: dict[str, dict[str, Any]] = {}

    def at(item: dict[str, Any] | None) -> dict[str, Any] | None:
        return item["levels"][finest] if item else None

    def estimate(item: dict[str, Any], name: str | None = None) -> dict[str, Any]:
        if not named:
            return {"error": None, "order": None, "how": "no numerical setting is named, so there is no finer level"}
        if noisy:
            # With randomness the search's value came from other seeds (and a lucky design looked better there than it
            # is): only the check's levels, all run with the same fresh seeds, show the numerical error.
            return numerical_error(_series(item, name)[1:], ratios[1:])
        return numerical_error(_series(item, name), ratios)

    def err(item: dict[str, Any], name: str | None = None) -> float | None:
        """The design's numerical error; 0 with no numerical setting named (nothing finer to compare with, said by the
        refinement check), ``None`` when it could not be estimated (a level gave no value, or too few levels)."""
        if not named:
            return 0.0
        e = estimate(item, name).get("error")
        return float(e) if _number(e) else None

    search_best = search_record.get("best") if isinstance(search_record.get("best"), dict) else None
    # Every design has a result at every level (a result may be a failure): what the time limit may have cut short.
    measured_all = all(all(j is not None for j in x["levels"]) for x in [base, *cands, *(refs or [])])
    base_final = at(base)
    base_ok = bool(base_final and base_final.get("status") == "ok")
    pool = _reportable(base, cands, search_record, space, refs)
    baseline_was_best = bool(pool) and pool[0] is base
    chosen = _choose_reported(base, cands, search_record, space, refs, finest, limits, margin, sign) if measured_all else None
    # The best of the search's own designs at the finest settings (never a design the plan names); ``None`` when none of
    # them meets every limit there, or none gave a value there (``only_named``: which). A named design reported then is the
    # only design checked that meets the limits, or that was evaluated there.
    own = _choose(_reportable(base, cands, search_record, space), finest, limits, margin, sign) if measured_all else None
    named_alone = chosen is not None and chosen.get("role") == "reference" and own is None
    only_named = ("limits" if any((at(x) or {}).get("status") == "ok" for x in _reportable(base, cands, search_record, space))
             else "no_value") if named_alone else None
    ran_finest = [c for c in pool if (at(c) or {}).get("status") == "ok"]
    # The search's own best: the baseline when nothing beat it, else the first of the candidates when it is that one.
    first = (base if baseline_was_best else
             cands[0] if cands and search_best is not None and space.key(cands[0]["design"]) ==
             space.key(space.canonical(search_best["design"])) else None)

    # --- 1. refinement
    if not measured_all:
        checks["refinement"] = {"status": NOT_CHECKED, "says": "the check's time limit (execution.timeout_s) ran out "
                                                               "before every design was evaluated at the finer settings"}
    elif not base_ok:
        checks["refinement"] = {"status": FAILED, "says": "the baseline could not be evaluated at the finer settings ("
                                + str((base_final or {}).get("reason") or "no value") + ")"}
    elif not named:
        checks["refinement"] = {"status": NOT_CHECKED, "says": (
            "the plan names no numerical setting (a mesh size, a time step, a tolerance), so the designs could only be "
            "evaluated again at the same settings: whether an improvement is a numerical error was not checked")}
    else:
        failed = [(x, j) for x in [base, *cands] for j in x["levels"] if (j or {}).get("status") != "ok"]
        says = "the baseline and the best designs were evaluated again at each finer level"
        if failed:
            says = (f"{len({id(x) for x, _j in failed})} design(s) could not be evaluated at every finer level ("
                    + "; ".join(str(j.get("reason") or "no value") for _x, j in failed[:2]) + ")")
        if (first is not None and chosen is not None and chosen is not first and _meets(at(first), limits, margin)
                and chosen.get("role") == "reference"):
            says += (f"; at the finest settings a design the plan names ({_describe(chosen['design'])}) is better than "
                     "every design the search found, so it is the one reported")
        elif first is not None and chosen is not None and chosen is not first and _meets(at(first), limits, margin):
            says += (f"; at the finest settings another of the search's best designs ({_describe(chosen['design'])}) is "
                     "better than the one the search chose, so it is the one reported")
        checks["refinement"] = {"status": FAILED if failed else PASSED, "says": says}

    # --- 2. limits
    broke = []
    if first is not None and measured_all and (at(first) or {}).get("status") == "ok":
        for name, op, bound, cu in limits:
            value = (at(first).get("constraints") or {}).get(name)
            if _number(value) and _slack(op, bound, float(value)) < margin:
                broke.append((name, op, bound, cu, float(value)))
    constraints_out: dict[str, Any] = {}
    if chosen is not None:
        for name, op, bound, cu in limits:
            value = float((at(chosen).get("constraints") or {})[name])
            slack = _slack(op, bound, value)
            e = err(chosen, name)
            constraints_out[name] = {"value": value, "limit": f"{op} {_fmt(bound)}", "unit": cu, "slack": slack,
                                     "numerical_error": e if named else None,
                                     "active": bool(abs(slack) <= max(e or 0.0, floor * (1.0 + abs(bound))))}
    if not measured_all:
        checks["constraints"] = {"status": NOT_CHECKED, "says": "not every design was evaluated at the finest settings"}
    elif not limits:
        checks["constraints"] = {"status": PASSED, "says": "the plan sets no limit"}
    elif pool and not ran_finest:
        checks["constraints"] = {"status": NOT_CHECKED, "says": "none of the best designs could be evaluated at the "
                                                                "finest settings"}
    elif broke:
        name, op, bound, cu, value = broke[0]
        c_u = f" {cu}" if cu else ""
        margin_text = f" with a margin of {_fmt(margin)}" if margin else ""
        tail = (f"; {_named_alone_says(chosen['design'], only_named)}" if named_alone else
                f"; the design reported is the next best that meets every limit ({_describe(chosen['design'])})"
                if chosen is not None else "; no other design checked meets every limit there")
        checks["constraints"] = {"status": FAILED, "broken": [
            {"quantity": n, "limit": f"{o} {_fmt(b)}", "value": v} for n, o, b, _c, v in broke],
            "says": f"the best design the search found breaks the limit on {name} at finer settings ({_fmt(value)}{c_u} "
                    f"against a limit of {_o(op)} {_fmt(bound)}{c_u}{margin_text}){tail}"}
    elif chosen is None and pool:
        checks["constraints"] = {"status": FAILED, "says": "none of the best designs meets every limit at the finest "
                                                           "settings"}
    else:
        active = [n for n, c in constraints_out.items() if c["active"]]
        checks["constraints"] = {"status": PASSED, "says": "every limit is met at the finest settings" + (
            f"; the design sits on the limit on {', '.join(active)} (it is met by less than its numerical error)"
            if active else "")}

    # --- 3. better than the baseline
    improvement: dict[str, Any] | None = None
    search_base_value = (search_record.get("baseline") or {}).get("objective")
    if chosen is base and base_ok:
        # Nothing the search found beat the baseline, and nothing it found is better at the finest settings: the design
        # reported is the baseline, so there is no improvement to measure (and no gap of another design to print).
        e_base = err(base)
        threshold, threshold_info = _threshold(block, base_final["objective"])
        improvement = {"value": 0.0, "search": 0.0, "unit": unit, "relative": 0.0 if base_final["objective"] else None,
                       "numerical_error": None, "numerical_error_best": e_base if named else None,
                       "numerical_error_baseline": e_base if named else None, "threshold": threshold_info,
                       "bar": threshold, "rule": "plan" if threshold is not None else "rule", "interval": None,
                       "shown": False, "beyond_numerical_error": None}
        other = _choose(cands, finest, limits, margin, sign)
        if not cands:
            says = "the search found no design other than the baseline that meets every limit, so nothing improves on it"
        elif other is None:
            says = ("the search found no design better than the baseline (the other designs it found could not be "
                    "evaluated at the finest settings or break a limit there)")
        else:
            mean = " on average" if noisy else ""
            # Only a design that ran at the finest settings within every limit was compared: the others are counted.
            compared = sum(1 for c in cands if _meets(at(c), limits, margin))
            none = ("none is" if compared == len(cands) else
                    f"none of the {compared} other design(s) that could be compared there is")
            rest = (f"; {len(cands) - compared} other design(s) could not be evaluated there or break a limit there"
                    if compared < len(cands) else "")
            says = (f"the search found no design better than the baseline, and {none} better at the finest settings (the "
                    f"best other design found gives {_fmt(at(other)['objective'])}{u}{mean} there, the baseline "
                    f"{_fmt(base_final['objective'])}{u}{rest})")
        checks["improvement"] = {"status": FAILED, "says": says}
    elif chosen is not None and base_ok:
        base_value, best_value = base_final["objective"], at(chosen)["objective"]
        value = sign * (base_value - best_value)
        # The same design at the search's settings (not the search's best, when another one is reported).
        search_value = (sign * (search_base_value - chosen["search"])
                        if _number(search_base_value) and _number(chosen.get("search")) else None)
        e_best, e_base = err(chosen), err(base)
        e_sum = e_best + e_base if e_best is not None and e_base is not None else None
        threshold, threshold_info = _threshold(block, base_value)
        bar = threshold if threshold is not None else e_sum
        interval, measure, why_not = None, value, ""
        if noisy:
            diffs = [sign * (b - c) for b, c in zip(base_final.get("runs") or [], at(chosen).get("runs") or [])]
            interval = _stats.paired_permutation_test(diffs) if len(diffs) >= 2 else None
            if interval is None:
                measure = None
                why_not = ("a study with randomness needs at least two fresh runs of each design to tell an improvement "
                           "from chance")
            else:
                measure = interval["ci_lower"]
        if bar is None and not why_not:
            why_not = ("the numerical error of the two designs could not be estimated (a finer level gave no value, or "
                       "there is only one finer level: give a second finer `check` value)")
        tiny = floor * (1.0 + abs(base_value))
        shown = measure is not None and bar is not None and measure > bar + tiny
        beyond_error = (measure is not None and measure > e_sum + tiny) if named and e_sum is not None else None
        improvement = {"value": value, "search": search_value, "unit": unit,
                       "relative": value / abs(base_value) if base_value else None,
                       "numerical_error": e_sum if named else None, "numerical_error_best": e_best if named else None,
                       "numerical_error_baseline": e_base if named else None, "threshold": threshold_info,
                       "bar": bar, "rule": "plan" if threshold is not None else "rule", "interval": interval,
                       "shown": bool(shown), "beyond_numerical_error": beyond_error}
        what = (f"{_fmt(abs(value))}{u} {'better' if value > 0 else 'worse'} than the baseline at the finest settings"
                + (" on average" if noisy else ""))
        if chosen.get("role") == "reference":
            what += " (a design the plan names, not one the search found)"
        elif baseline_was_best:
            what += " (at the search's own settings no design beat the baseline; this is the best other design found)"
        elif search_value is not None:
            what += (f" (at the search's own settings: {_fmt(abs(search_value))}{u} "
                     f"{'better' if search_value > 0 else 'worse'})")
        ci = f" (the lower end of its 95% interval is {_fmt(measure)}{u})" if noisy and measure is not None else ""
        e_text = _fmt(e_sum) if e_sum is not None else "?"
        if not named and value > 0 and not why_not:
            # Nothing finer to compare with: the improvement is measured again, but its numerical error is not known.
            status, says = NOT_CHECKED, (f"{what}; the plan names no numerical setting, so its numerical error was not "
                                         "estimated")
        elif why_not:
            status, says = NOT_CHECKED, f"{what}; {why_not}"
        elif shown:
            status = PASSED
            says = (f"{what}, more than the plan's threshold of {_fmt(threshold)}{u}{ci}" if threshold is not None else
                    f"{what}, more than the numerical error of the two designs ({e_text}{u}){ci}")
            if beyond_error is False:
                says += (f"; but not more than the numerical error of the two designs ({e_text}{u}), so it is not "
                         "shown to be more than a numerical error")
            elif named and beyond_error is None:
                says += "; the numerical error of the two designs could not be estimated"
        else:
            status = FAILED
            if value <= 0:
                says = (f"the improvement over the baseline disappears at finer settings: the best design is {what}"
                        if search_value is not None and search_value > 0 else f"the best design is {what}")
            elif noisy and measure is not None and measure <= bar + tiny and measure <= 0:
                says = (f"the best design is {what}{ci}, so the improvement over the baseline is not shown to be more "
                        "than chance")
            elif threshold is not None:
                says = f"{what}, not more than the plan's threshold of {_fmt(threshold)}{u}{ci}"
            elif named:
                says = (f"{what}, within the numerical error of the two designs ({e_text}{u}){ci}: the "
                        "improvement over the baseline is not shown to be more than a numerical error")
            else:
                says = f"{what}{ci}, not better than the baseline"
        if limits and not _meets(base_final, limits, margin):
            says += "; the baseline itself breaks a limit at the finest settings"
        checks["improvement"] = {"status": status, "says": says}
    elif not measured_all or not base_ok:
        checks["improvement"] = {"status": NOT_CHECKED, "says": "the baseline and the best design were not both "
                                                                "evaluated at the finest settings"}
    elif pool and not ran_finest:
        checks["improvement"] = {"status": NOT_CHECKED, "says": "none of the best designs could be evaluated at the "
                                                                "finest settings"}
    elif not cands:
        checks["improvement"] = {"status": FAILED, "says": (
            "the search found no design other than the baseline that meets every limit, so nothing improves on it")}
    else:
        checks["improvement"] = {"status": NOT_CHECKED, "says": "none of the best designs meets every limit at the "
                                                                "finest settings"}

    # --- 4. the starting points (of the search's own designs: a design the plan names is not a start's best)
    reported = chosen
    chosen = own if chosen is not None and chosen.get("role") == "reference" else chosen
    method = str((search_record.get("method") or {}).get("used") or "")
    starts = _starts(rows)
    if method == "exhaustive":
        checks["starts"] = {"status": PASSED, "says": "every combination of the design variables was evaluated"}
    elif chosen is None:
        checks["starts"] = {"status": NOT_CHECKED, "says": "no design was chosen at the finest settings"}
    elif len(starts) < 2:
        checks["starts"] = {"status": NOT_CHECKED, "says": (
            "the search ran from one starting point, so whether another start finds a different design was not checked")}
    else:
        others = [c for c in cands if c is not chosen and _meets(at(c), limits, margin)]
        worse, flat = [], []
        chosen_value = at(chosen)["objective"]
        threshold, _t = _threshold(block, chosen_value)
        for other in others:
            diff = sign * (at(other)["objective"] - chosen_value)
            tol = max(threshold or 0.0, (err(chosen) or 0.0) + (err(other) or 0.0), floor * (1.0 + abs(chosen_value)))
            if _same(other["design"], chosen["design"], space):
                continue
            (flat if diff <= tol else worse).append((other, diff))
        agreeing = len(chosen.get("also_found_by") or [])
        if worse and chosen is base and not flat:
            # The baseline is reported: the other starts' designs are worse than it, which is no disagreement. One that
            # could not be compared at the finest settings is counted, and the check is then not a pass.
            left_out = sum(1 for c in cands if not _meets(at(c), limits, margin))
            checks["starts"] = ({"status": PASSED, "says": (
                                    f"none of the {len(cands)} other design(s) checked at the finest settings (the "
                                    "best of each starting point) is better than the baseline")}
                                if not left_out else
                                {"status": NOT_CHECKED, "says": (
                                    "the other starting points' designs that could be compared are not better than the "
                                    f"baseline, but {left_out} of them could not be evaluated at the finest settings or "
                                    "break a limit there")})
        elif worse and chosen is not base:
            other, diff = worse[0]
            checks["starts"] = {"status": FAILED, "says": (
                f"the starting points found different designs: another start's best ({_describe(other['design'])}) is "
                f"{_fmt(diff)}{u} worse at the finest settings, so the best design found may not be the best there is")}
        elif flat:
            checks["starts"] = {"status": PASSED, "says": (
                f"another starting point found a different design ({_describe(flat[0][0]['design'])}) that is as good "
                "within the numerical error: more than one design is about as good here")}
        elif agreeing or others:
            checks["starts"] = {"status": PASSED, "says": "the starting points found the same design"}
        else:
            checks["starts"] = {"status": NOT_CHECKED, "says": (
                "the other starting points' best designs break a limit or could not be evaluated at the finest "
                "settings (or none was found), so there is nothing to compare this design with")}

    chosen = reported

    # --- 5. the neighbourhood
    at_bound, no_effect, better, sensitivity = [], [], [], {}
    if chosen is not None:
        centre = at(chosen)
        c_err = err(chosen) or 0.0
        for name, probe in probes.items():
            if probe["at_bound"]:
                at_bound.append({"variable": name, "edge": probe["at_bound"], "value": probe["value"]})
            sides = {s: p for s, p in probe["sides"].items() if (p["judged"] or {}).get("status") == "ok"}
            if not sides:
                continue
            if all(abs(p["judged"]["objective"] - centre["objective"]) <= 1e-12 * (1.0 + abs(centre["objective"]))
                   and all(abs(v - float((centre.get("constraints") or {}).get(n, v))) <= 1e-12 * (1.0 + abs(v))
                           for n, v in (p["judged"].get("constraints") or {}).items())
                   for p in sides.values()):
                no_effect.append(name)
            xs = {s: float(p["value"]) for s, p in sides.items()}
            fs = {s: float(p["judged"]["objective"]) for s, p in sides.items()}
            if "down" in xs and "up" in xs:
                sensitivity[name] = (fs["up"] - fs["down"]) / (xs["up"] - xs["down"])
            else:
                s = next(iter(xs))
                sensitivity[name] = (fs[s] - centre["objective"]) / (xs[s] - float(probe["value"]))
            for p in sides.values():
                judged = p["judged"]
                if not _meets(judged, limits, margin):
                    continue
                gain = sign * (centre["objective"] - judged["objective"])
                if noisy:
                    diffs = [sign * (a - b) for a, b in zip(centre.get("runs") or [], judged.get("runs") or [])]
                    test = _stats.paired_permutation_test(diffs) if len(diffs) >= 2 else None
                    clear = test is not None and test["ci_lower"] > c_err
                else:
                    clear = gain > c_err + floor * (1.0 + abs(centre["objective"]))
                if clear:
                    better.append({"variable": name, "value": p["value"], "objective": judged["objective"], "gain": gain})
    if chosen is None:
        checks["neighbourhood"] = {"status": NOT_CHECKED, "says": "no design was chosen at the finest settings"}
    elif not probes and finished:
        checks["neighbourhood"] = {"status": NOT_CHECKED, "says": "the design variables are all choices: nothing to nudge"}
    else:
        parts: list[str] = []
        edges: list[str] = []  # a note only: whether an edge is a physical bound is not something this check can know
        if better:
            b = max(better, key=lambda x: x["gain"])
            parts.append(f"moving {b['variable']} to {_fmt(b['value'])} gives a design {_fmt(b['gain'])}{u} better at the "
                         "finest settings, more than the numerical error: this is not the best design nearby (the search "
                         "had not finished, or its coarser settings misled it)")
        for (variable, side), members in _by_array([(e["variable"], e["edge"]) for e in at_bound]).items():
            where = (f"{variable} ({_fmt(at_bound[members[0]]['value'])})" if len(members) == 1 and variable in probes
                     else f"{len(members)} of the {_probed_count(probes, variable)} elements of {variable} that were "
                          "nudged")
            edges.append(f"the best design sits at the {'lower' if side == 'low' else 'upper'} edge of the range allowed "
                         f"for {where}; designs outside the range were not tried")
        if no_effect:
            quiet = [v if len(m) == 1 and v in probes else f"{len(m)} of the {_probed_count(probes, v)} elements of {v} "
                     "that were nudged" for (v, _), m in _by_array([(n, "") for n in no_effect]).items()]
            parts.append(f"nudging {', '.join(quiet)} changes nothing the simulation returns: the simulation may not "
                         "use it")
        status = FAILED if parts else PASSED
        says = "; ".join(parts) if parts else "no nearby design is better, and every variable changes the result"
        if edges:
            says = (says if parts else "no nearby design is better") + "; note: " + "; ".join(edges)
        if not finished:
            status = FAILED if better else NOT_CHECKED
            if not parts:
                says = "no nudge evaluated so far gives a better design" + ("; note: " + "; ".join(edges) if edges else "")
            says += " (the check's time ran out before every nudge was evaluated)"
        checks["neighbourhood"] = {"status": status, "says": says, "at_bound": at_bound, "no_effect": no_effect,
                                   "better_neighbour": sorted(better, key=lambda x: -x["gain"])[:3],
                                   "sensitivity": sensitivity, "nudge": NUDGE, "probed": list(probes)}

    # --- 6. the search's budget
    ev = search_record.get("evaluations") or {}
    stopped = str(ev.get("stopped_because") or "")
    if stopped in ("converged", "finished"):
        checks["budget"] = {"status": PASSED, "says": ("every combination was evaluated" if stopped == "finished"
                                                       else "every starting point converged")}
    else:
        compared = search_record.get("compared")
        # The compared alternatives of the search, not the check's own ``levels`` of numerical settings (that name is
        # kept for the record's "settings" below).
        searched_alternatives = [x for x in ((compared or {}).get("levels") or []) if isinstance(x, dict)] if isinstance(compared, dict) else []
        alone = {"budget": "its evaluation budget ran out",
                 "share": "each starting point converged or used its share of the budget"}
        why = {"budget": f"the search used its whole budget ({ev.get('search')} of {ev.get('budget')} evaluations) "
                         "before every starting point converged",
               "share": "at least one starting point used its whole share of the budget before it converged",
               "time": "the search's time limit (execution.timeout_s) was reached before every starting point "
                       "converged",
               "target": "the continued search stopped as soon as a design reached the target asked for",
               "no_effect": "the search stopped early: its first designs, which between them changed every number of "
                            "the design, all gave the baseline's results",
               "stepped_objective": "the search stopped early: its objective was counted in whole steps of one of its "
                                    "numerical settings",
               "scan_unchanged": "the search stopped before it began: its coarse scan found settings it compares that "
                                 "changed no result of the simulation",
               "design_unread": "the search stopped before it began: its coarse scan's rows never used a design "
                                "variable that FI's own call of the simulation at the same setting used",
               "flat_objective": "the search stopped early: its first designs across the whole range, which between them "
                                 "changed every number of the design, all gave the baseline's objective or one of a few "
                                 "values"
               }.get(stopped, f"the search stopped because {stopped or 'of an unknown reason'}")
        if len(searched_alternatives) > 1 and stopped in ("budget", "share"):
            # Each alternative has a budget of its own: the sums over them are not one budget that was used.
            why = ("the search did not finish in every alternative (" + _search.alternatives_budget_says(
                searched_alternatives, lambda reason: alone.get(reason, reason)) + ")")
        checks["budget"] = {"status": FAILED, "says": (
            f"{why}: the design is the best of {ev.get('search')} evaluations, not shown to be the best the search "
            "would find with more")}

    # --- the verdict
    imp_status = (checks.get("improvement") or {}).get("status")
    if not measured_all or not base_ok:
        verdict, reason = "unverified", (checks["refinement"]["says"])
    elif pool and not ran_finest:
        # The best designs did not run at the finest settings: nothing is known about their limits.
        verdict, reason = "unverified", checks["refinement"]["says"]
    elif pool and chosen is None:
        verdict, reason = "infeasible", checks["constraints"]["says"]
    elif imp_status == FAILED:
        verdict, reason = "improvement_not_shown", checks["improvement"]["says"]
    elif not named:
        # Evaluated again at the same settings only: nothing was checked at finer ones.
        verdict, reason = "unverified", checks["refinement"]["says"]
    elif any((j or {}).get("status") != "ok" for x in (base, chosen) if x for j in x["levels"]):
        # The reported design (or the baseline) gave no value at some finer level: its numbers are not all there.
        verdict, reason = "unverified", checks["refinement"]["says"]
    elif imp_status != PASSED:
        verdict, reason = "unverified", checks["improvement"]["says"]
    elif better:
        verdict, reason = "not_local_optimum", checks["neighbourhood"]["says"]
    elif not finished:
        verdict, reason = "unverified", ("the check's time limit (execution.timeout_s) ran out before every nudge "
                                         "around the best design was evaluated")
    else:
        verdict, reason = "verified", checks["improvement"]["says"]
    # The best design WAS evaluated at the finer settings, but a part of the check could not be done.
    partly = verdict == "unverified" and chosen is not None and base_ok and named and all(
        (j or {}).get("status") == "ok" for x in (base, chosen) for j in x["levels"])
    if reason.startswith(("the improvement over the baseline", "the search found no design")):
        says = reason[0].upper() + reason[1:] + "."  # the check's own sentence already says it
    elif partly:
        says = ("The best design was checked at finer numerical settings, but not every part of the check could be "
                f"done: {reason}.")
    else:
        phrase = verdict_phrase(verdict, improvement if verdict == "verified" else None)
        says = phrase[0].upper() + phrase[1:] + (f": {reason}." if reason else ".")
    if named_alone:
        # The verdict is the named design's: the sentence says that it is the only design checked that meets every limit,
        # so the verdict never passes for one of the search's designs.
        sentence = _named_alone_says(chosen["design"], only_named)
        says += f" {sentence[0].upper()}{sentence[1:]}" + (
            f" (the search chose {_describe(first['design'])})." if first is not None and first is not base else ".")
    elif chosen is not None and first is not None and chosen is not first:
        # The one sentence a person reads must not let the search's own best pass for the one that was checked.
        j = at(first) or {}
        why_other = ("could not be evaluated there" if j.get("status") != "ok" else
                     "breaks a limit there" if not _meets(j, limits, margin) else "is not as good there")
        if chosen.get("role") == "reference":
            says += (f" The design reported is one the plan names ({_describe(chosen['design'])}), not one the search "
                     f"found; the search chose {_describe(first['design'])}, which {why_other}.")
        else:
            says += (f" The design reported is not the one the search chose ({_describe(first['design'])}), which "
                     f"{why_other}.")

    def view(item: dict[str, Any] | None) -> dict[str, Any] | None:
        if item is None:
            return None
        e = estimate(item)
        out = {"design": item["design"],
               "objective": {"search": item.get("search"), "check": [(j or {}).get("objective") for j in item["levels"]]},
               "status": [(j or {}).get("status") for j in item["levels"]],
               "constraints": dict((at(item) or {}).get("constraints") or {}),
               "meets_every_limit": _meets(at(item), limits, margin) if at(item) else None,
               "numerical_error": e.get("error"), "error_estimate": e.get("how"), "observed_order": e.get("order")}
        if item.get("group") is not None:
            out["start"] = item["group"]
            out["also_found_by"] = item.get("also_found_by") or []
        return out

    best_view = view(chosen)
    if best_view is not None:
        best_view["constraints"] = constraints_out
        best_view["replaces_search_best"] = first is not None and chosen is not first
        if chosen.get("role") == "reference":
            best_view["reference"] = True
        if named_alone:
            best_view["only_named"] = only_named

    # --- the other alternatives at the finer settings (statement 2 of a comparison)
    finer_alternatives = None
    compared_search = search_record.get("compared") if isinstance(search_record.get("compared"), dict) else {}
    held = (compared_search.get("comparison") or {}) if isinstance(compared_search.get("comparison"), dict) else {}
    if held.get("statement_1"):
        others, others_done, leader_level = alternatives or ([], True, None)
        if not named:
            finer_alternatives = {"checked": False, "why": "the plan names no numerical setting, so there is no finer level"}
        elif not finished or chosen is None or not measured_all or not base_ok:
            finer_alternatives = {"checked": False, "why": "the best design itself was not checked at the finest settings"}
        elif not others_done or any(any(j is None for j in x["levels"]) for x in others):
            finer_alternatives = {"checked": False, "why": "the check's time limit (execution.timeout_s) ran out before "
                                                           "every alternative's best design was evaluated"}
        else:
            lead = at(chosen)
            against = []
            for x in others:
                final = at(x)
                entry: dict[str, Any] = {"level": dict(x["level"]), "design": x["design"],
                                         "objective": {"search": x.get("search"),
                                                       "check": [(j or {}).get("objective") for j in x["levels"]]},
                                         "ahead": False, "better_at_finer": False}
                if not final or final.get("status") != "ok" or any((j or {}).get("status") != "ok" for j in x["levels"]):
                    entry["why"] = "its best design could not be evaluated at every finer level"
                elif not _meets(final, limits, margin):
                    entry["value"] = final["objective"]
                    entry["why"] = "its best design breaks a limit at the finest settings"
                else:
                    gap = sign * (final["objective"] - lead["objective"])  # positive: the best design is ahead
                    e_l, e_x = err(chosen), err(x)
                    threshold, _info = _threshold(block, final["objective"])
                    entry.update({"value": final["objective"], "gap": gap})
                    if e_l is None or e_x is None:
                        entry["why"] = "the numerical error of the two designs could not be estimated"
                    else:
                        bar = (threshold or 0.0) + e_l + e_x
                        tiny = floor * (1.0 + abs(final["objective"]))
                        measure, why = gap, ""
                        if noisy:
                            diffs = [sign * (a - b) for a, b in zip(final.get("runs") or [], lead.get("runs") or [])]
                            test = _stats.paired_permutation_test(diffs) if len(diffs) >= 2 else None
                            if test is None:
                                measure, why = None, ("a study with randomness needs at least two fresh runs of each "
                                                      "design to tell a difference from chance")
                            else:
                                measure = test["ci_lower"]
                        if measure is not None and measure > bar + tiny:
                            entry["ahead"] = True
                        elif gap < -(bar + tiny):
                            entry["better_at_finer"] = True
                            entry["why"] = "it is better than the best design at the finest settings"
                        else:
                            entry["why"] = why or ("the difference is not more than the plan's tolerance and the numerical "
                                                   "error of the two designs")
                against.append(entry)
            finer_alternatives = {"checked": True, "leader": dict(leader_level or {}), "against": against,
                                  "still_ahead": bool(against) and all(a["ahead"] for a in against),
                                  "evaluations": counts.get("alternatives", 0),
                                  "failed": counts.get("failed_alternatives", 0)}
    return {
        "schema": SCHEMA,
        "objective": {k: objective.get(k) for k in ("quantity", "direction", "unit", "meaning") if objective.get(k)},
        "settings": {"search": info["search"], "levels": levels, "ratios": ratios, "where": info["where"],
                     "named": named},
        # ``planned`` counts runs (each evaluation × ``runs_each``), as plan.md does.
        "evaluations": {"check": counts["designs"], "failed": counts["failed"], "runs_each": check_runs if noisy else 1,
                        "runs": counts["designs"] * (check_runs if noisy else 1) + int((fresh or {}).get("attempted") or 0),
                        "planned": _plan.budget(block, random=noisy)["check"], "search": ev.get("search"),
                        "budget": ev.get("budget"), "stopped_because": stopped},
        "baseline": view(base),
        "best": best_view,
        "search_best": {"design": search_best.get("design"), "objective": search_best.get("objective"),
                        **({"fresh": fresh} if fresh is not None else {})},
        "candidates": [view(c) for c in cands],
        "improvement": improvement,
        "checks": checks,
        "verdict": verdict,
        "passed": verdict == "verified" and all(c.get("status") == PASSED for c in checks.values()),
        "finished": finished,
        "says": says,
        "blind_spots": list(BLIND_SPOTS),
        **({"alternatives": finer_alternatives} if finer_alternatives is not None else {}),
        **({"references": _against_references(refs, linked, own, chosen, base, at, err, block, finest, limits, margin,
                                              sign, noisy, named, measured_all, view, floor, only_named)}
           if refs is not None else {}),
    }


def _against_references(refs, linked, own, reported, base, at, err, block, finest, limits, margin, sign, noisy, named,
                        measured_all, view, floor, alone=None):  # noqa: ANN001,C901 -- the pieces of _record's one pass, passed on
    """Each design the plan names, at every finer level, against the best design the search itself found (``own``, chosen
    at the finest settings among the search's designs), by the test the improvement over the baseline is held to: the
    difference (with randomness, the lower end of its 95% interval) is more than the plan's threshold, or else the
    numerical error of the two designs, plus the check's floor. ``gap`` is positive when the search's design is the
    better one. One that is one of the search's own best designs (``linked``: ``candidate``) is compared through that
    design, and the one that IS the search's own pick is said to be (``search_pick``), never compared with itself. The one the check
    reports (``reported``) says why (``reported_because``). A stated value is compared with FI's value at the finest
    settings the check ran (``stated_check``), at the alternative it is given at only. The plan's own description is kept
    apart (``source``), and nothing here says a value is known."""
    out = []
    base_value = (at(base) or {}).get("objective")
    tiny = floor * (1.0 + abs(base_value)) if _number(base_value) else floor
    items = [(r, r) for r in refs] + [(info, item) for info, item in linked]
    for info, r in sorted(items, key=lambda pair: pair[0]["index"]):
        if r is None:
            entry = {"design": info["design"], "index": info["index"], "source": info["source"], "against": None,
                     "search_pick": True, "why": "it is the search's own best design"}
            out.append(entry)
            continue
        entry = {**view(r), "design": info["design"], "index": info["index"], "source": info["source"], "against": None}
        if r is not info:
            entry["candidate"] = True
            if info.get("search_pick"):
                entry["search_pick"] = True
        final = at(r)
        if (info.get("stated") is not None and measured_all and final and final.get("status") == "ok"
                and _number(final.get("objective")) and _search.at_alternative(info.get("at"), block)):
            agrees, tol = _search.stated_agrees(info, final["objective"])
            entry["stated_check"] = {"fi_value": final["objective"], "stated": info["stated"], "tolerance": tol,
                                     "agrees": agrees, "where": "the finest settings the check ran"}
        if reported is not None and r is reported:
            entry["reported"] = True
            entry["reported_because"] = (
                "it is the best design the search found" if r is own else
                ALONE_BECAUSE.get(alone or "limits", ALONE_BECAUSE["limits"]) if own is None else
                "it is better at the finest settings than every design the search found")
        if not measured_all:
            entry["why"] = "not every design was evaluated at the finest settings before the check's time ran out"
        elif r is own:
            entry["why"] = "it is the best design the search found"
        elif own is None:
            entry["why"] = ALONE_BECAUSE["no_value" if alone == "no_value" else "limits"]
        elif not final or final.get("status") != "ok" or any((j or {}).get("status") != "ok" for j in r["levels"]):
            entry["why"] = "it could not be evaluated at every finer level"
        elif not _meets(final, limits, margin):
            entry["why"] = "it breaks a limit at the finest settings"
        else:
            gap = sign * (final["objective"] - at(own)["objective"])
            e_own, e_ref = err(own), err(r)
            e_sum = e_own + e_ref if e_own is not None and e_ref is not None else None
            threshold, _info = _threshold(block, final["objective"])
            bar = threshold if threshold is not None else e_sum
            interval, measure, back, why = None, gap, -gap, ""
            if noisy:
                diffs = [sign * (a - b) for a, b in zip(final.get("runs") or [], at(own).get("runs") or [])]
                interval = _stats.paired_permutation_test(diffs) if len(diffs) >= 2 else None
                if interval is None:
                    measure = back = None
                    why = "one run of each design cannot tell them apart from chance"
                else:
                    measure, back = interval["ci_lower"], -interval["ci_upper"]
            entry["against"] = {
                "design": own["design"], "own_value": at(own)["objective"], "value": final["objective"], "gap": gap,
                "bar": bar, "rule": "plan" if threshold is not None else "rule",
                "numerical_error": e_sum if named else None, "interval": interval,
                "search_better": bool(measure is not None and bar is not None and measure > bar + tiny),
                "reference_better": bool(back is not None and bar is not None and back > bar + tiny),
                **({"why": why} if why else {})}
        out.append(entry)
    return out


def check_sync(block: dict[str, Any], search_record: dict[str, Any], rows: list[dict[str, Any]],
               evaluate: Callable[[dict[str, Any]], Any], *, noisy: bool = False, check_runs: int = 1,
               error_name: str | None = None) -> dict[str, Any]:
    """Run the check here, calling ``evaluate(cell)`` for each design: a dict of numbers, or (with randomness) a list of
    such dicts, one per fresh run; an exception is a failed evaluation. A request that asks for its own number of runs
    (``runs``: the search's best design again) gets that many: ``evaluate`` is called again until there are enough, and
    the runs past that number are left out."""
    gen = check(block, search_record, rows, noisy=noisy, check_runs=check_runs, error_name=error_name)

    def answer(cell: dict[str, Any], runs: Any = None) -> dict[str, Any]:
        try:
            got = evaluate(dict(cell))
            if runs:
                got = got if isinstance(got, list) else [got]
                while got and len(got) < int(runs):
                    more = evaluate(dict(cell))
                    got = [*got, *(more if isinstance(more, list) else [more])]
                got = got[:int(runs)]
            if isinstance(got, list):
                names = set.intersection(*(set(t) for t in got)) if got else set()
                return {"values": {n: sum(float(t[n]) for t in got) / len(got) for n in names},
                        "trials": [dict(t) for t in got]}
            return {"values": dict(got), "trials": [dict(got)]}
        except Exception as exc:  # noqa: BLE001 -- a failed evaluation is recorded, not raised
            return {"failed": f"{type(exc).__name__}: {exc}"[:300]}

    try:
        request = next(gen)
        while True:
            if request.get("kind") == "evaluate_many":
                request = gen.send([answer(r["cell"], r.get("runs")) for r in request["requests"]])
            else:
                request = gen.send(answer(request["cell"], request.get("runs")))
    except StopIteration as done:
        return done.value


# --- through FI's harness ---------------------------------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_seeds(base_seed: int, runs: int, search_runs: int) -> tuple[list[int], list[int], str]:
    """``(the check's seeds, the search's seeds, the family the check's come from)``: fresh ones, none of which the
    search used (FI's harness derives each run's seed from the family and the run's number)."""
    from . import trial_runner as _trials

    search = [_trials.trial_seed(base_seed, "", t) for t in range(max(1, search_runs))]
    key = SEED_KEY
    for attempt in range(100):
        seeds = [_trials.trial_seed(base_seed, key, t) for t in range(max(1, runs))]
        if not set(seeds) & set(search) and len(set(seeds)) == len(seeds):
            return seeds, search, key
        key = f"{SEED_KEY}|{attempt + 1}"
    raise RuntimeError("no fresh seeds could be found for the check")


def _key(search_key: str, entry: str) -> str:
    """What decides the check: the search (its key covers the simulation, the plan's block and the seed), the entry,
    and FI's own check, search and harness code."""
    from . import trial_runner as _trials

    from . import optimise as _optimise

    code = [Path(m.__file__).read_bytes() for m in (_search, _plan, _optimise, _stats)]
    return _sha(b"\1".join([search_key.encode(), entry.encode(), Path(__file__).read_bytes(), *code,
                            _trials.HARNESS_SOURCE.encode()]))


def restore(quest_root: Path, text: str | None = None, key: str | None = None) -> bool:
    """Put FI's check back where a script changed or removed it: ``text`` is FI's copy from memory, else the one kept in
    ``.fi/optimisation/check.json``; with ``key`` (FI's copy from memory too), that record is put back as well.
    ``True`` when something was put back."""
    quest_root = Path(quest_root)
    put_back = False
    if text is not None and key is not None:
        record_text = json.dumps({"key": key, "text": text})
        try:
            current_record = (quest_root / RECORD).read_bytes()
        except OSError:
            current_record = None
        if current_record != record_text.encode("utf-8"):
            (quest_root / RECORD).parent.mkdir(parents=True, exist_ok=True)
            (quest_root / RECORD).write_bytes(record_text.encode("utf-8"))
            put_back = True
    if text is None:
        try:
            saved = json.loads((quest_root / RECORD).read_text(encoding="utf-8"))
            text = saved.get("text") if isinstance(saved, dict) else None
        except (OSError, ValueError):
            return False
    if not isinstance(text, str):
        return put_back
    path = quest_root / CHECK_PATH
    try:
        current = path.read_bytes()
    except OSError:
        current = None
    if current == text.encode("utf-8"):
        return put_back
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return True


def read(quest_root: Path) -> dict[str, Any] | None:
    """``needs/OPTIMUM_CHECK.json`` as FI wrote it, or ``None``."""
    try:
        data = json.loads((Path(quest_root) / CHECK_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write(quest_root: Path, record: dict[str, Any], key: str) -> str:
    text = json.dumps(_search.plain_zero(record), indent=1, allow_nan=False, default=str) + "\n"
    path = Path(quest_root) / CHECK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    saved = Path(quest_root) / RECORD
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_bytes(json.dumps({"key": key, "text": text}).encode("utf-8"))
    return text


def _clean(value: Any) -> Any:
    """A record with every non-finite number as ``None`` (JSON has none)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, float) and value == 0.0:
        return 0.0  # never -0.0
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


async def run_check(executor: Any, python: Any, quest_root: Path, module: str, protocol: dict[str, Any], search: Any,
                    *, base_seed: int, timeout_s: int, env: dict[str, str] | None = None,
                    log: Any = None, fresh: bool = False, at_once: int = 1) -> tuple[dict[str, Any], str, str]:
    """Check the search's best design (see the module docstring) and write ``needs/OPTIMUM_CHECK.json``:
    ``(the record, its text, the key it is kept under)``. ``search`` is the :class:`core.optimise.SearchRun`; ``timeout_s`` bounds the check alone.
    Never raises for a problem of the simulation: a check that cannot finish is ``unverified``. ``fresh``: never reuse
    a kept check (the confirm run of a frozen search: its check runs once more, on the confirm run's new seeds)."""
    from . import optimise as _optimise

    quest_root = Path(quest_root)
    block, _why = _plan.normalize((protocol or {}).get("optimisation"))
    record_in = search.record or {}
    entry = str(record_in.get("entry") or "run_cell")
    noisy = entry == "run_trial"
    files = getattr(search, "files", None) or {}
    try:
        search_saved = json.loads(files.get(_optimise.RECORD.as_posix(), "{}"))
    except ValueError:
        search_saved = {}
    search_key = str(search_saved.get("key") or "") if isinstance(search_saved, dict) else ""
    # The hash of the check FI attached to the search's record (which FI puts back from memory): a check kept on disk is
    # reused only when it is that one, so a script that rewrote it cannot have its version reused.
    kept_sha = search_saved.get("check_sha256") if isinstance(search_saved, dict) else None
    key = _key(search_key, entry)
    try:
        saved = json.loads((quest_root / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = None
    if (not fresh and isinstance(saved, dict) and saved.get("key") == key and search_key
            and isinstance(saved.get("text"), str)
            and kept_sha and _sha(saved["text"].encode("utf-8")) == kept_sha):
        try:
            again = json.loads(saved["text"])
        except ValueError:
            again = None
        # A check that finished is kept whatever its verdict; one its time limit cut short runs again.
        if isinstance(again, dict) and again.get("finished") is not False:
            restore(quest_root, saved["text"], key)
            if log is not None:
                log.info("[optimise] the search is unchanged: the check at finer settings FI already ran is used")
            return again, saved["text"], key
    ledger_text = files.get(_optimise.LEDGER_PATH.as_posix()) or ""
    rows = [json.loads(line) for line in ledger_text.splitlines() if line.strip()]
    rows = [r for r in rows if isinstance(r, dict) and r.get("event") == "evaluation"]
    runs = int(block.get("check_runs") or block.get("runs_per_evaluation") or 1) if (noisy and block) else 1
    search_runs = int(record_in.get("runs_per_evaluation") or 1)
    # The check's runs and the runs of the search's best design again at the search's settings take the first seeds of
    # one family the search never used (each request's run t has the family's seed t).
    # (after the check's own when the check ran that cell itself: no numerical setting named; the request's ``first``)
    fresh_runs = _plan.fresh_runs(runs) if noisy else 0
    fresh_first = 0
    fresh_sent = False  # the runs again were asked of the simulation (their seeds are recorded only then)
    seeds, search_seeds, seed_key = (check_seeds(int(base_seed), runs + fresh_runs, search_runs) if noisy
                                     else ([], [], ""))
    error_name = next(iter(_search.error_names(protocol or {})), None)
    started = time.monotonic()
    deadline = started + max(1, int(timeout_s))
    thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None
    if block is None or record_in.get("best") is None:
        record = _nothing_to_check(block, record_in)
    else:
        planned = _plan.budget(block, random=noisy)["check"]
        if log is not None:
            log.info("[optimise] checking the best design at finer numerical settings (at most %s runs of the "
                     "simulation, apart from the search's budget)", planned)
        gen = check(block, record_in, rows, noisy=noisy, check_runs=runs, error_name=error_name)
        load_error = ""
        done_runs, last_line = 0, time.monotonic()

        def progress(answer: dict[str, Any], count: int = runs) -> None:
            """One line in run.log as designs finish (at most one in ``PROGRESS_EVERY_S`` seconds): how many of the
            runs the check planned are done, so a long check shows it is moving and how far it has come."""
            nonlocal done_runs, last_line
            if "values" not in answer and "failed" not in answer:
                return
            done_runs += count
            if log is not None and time.monotonic() - last_line >= PROGRESS_EVERY_S:
                last_line = time.monotonic()
                log.info("[optimise] checking at finer settings: %d of at most %s run(s) done", done_runs, planned)

        try:
            request = next(gen)
            while True:
                left = deadline - time.monotonic()
                if request.get("kind") == "evaluate_many" and left <= 0:
                    request = gen.send([{"stop": "time"}] * len(request["requests"]))
                    continue
                if request.get("kind") == "evaluate_many":
                    # Designs that do not depend on each other: up to ``at_once`` at the same time (execution.settings_at_once)
                    answers = await _optimise.evaluate_many(
                        executor, python, quest_root, module, entry, [r["cell"] for r in request["requests"]],
                        at_once=at_once, runs=runs, base_seed=int(base_seed), deadline=deadline, env=env,
                        thresholds=thresholds, seed_key=seed_key, log=log,
                        in_each_run=_search.in_each_run(block) or None,
                        on_done=lambda _k, answer, _loaded: progress(answer)) if not load_error else []
                    load_error = load_error or next((le for _r, _e, le in answers if le), "")
                    replies = [r for r, _e, _le in answers] or [{"failed": load_error}] * len(request["requests"])
                    request = gen.send(replies)
                    continue
                if left <= 0:
                    reply: dict[str, Any] = {"stop": "time"}
                elif load_error:
                    reply = {"failed": load_error}
                else:
                    asked = int(request.get("runs") or runs)
                    if request.get("role") == "fresh":
                        fresh_first, fresh_sent = int(request.get("first") or 0), True
                    reply, _err, load_error = await _optimise._evaluate(
                        executor, python, quest_root, module, entry, request["cell"], runs=asked,
                        base_seed=int(base_seed), timeout_s=left, env=env, thresholds=thresholds, seed_key=seed_key,
                        in_each_run=_search.in_each_run(block) or None, first=int(request.get("first") or 0))
                    progress(reply, asked)
                request = gen.send(reply)
        except StopIteration as done:
            record = done.value
    record = _clean(record)
    record["ledger_sha256"] = _sha(ledger_text.encode("utf-8")) if ledger_text else None
    record["entry"] = entry
    record["time"] = {"seconds": round(time.monotonic() - started, 3), "limit_seconds": int(timeout_s)}
    if noisy:
        record["seeds"] = {"check": seeds[:runs], "search": search_seeds,
                           "fresh": seeds[fresh_first:fresh_first + fresh_runs] if fresh_sent else []}
    text = _write(quest_root, record, key)
    return json.loads(text), text, key


def _nothing_to_check(block: dict[str, Any] | None, search_record: dict[str, Any]) -> dict[str, Any]:
    verdict = "infeasible" if block is not None else "unverified"
    says = ("The search found no design that meets every limit, so there was nothing to check at finer settings."
            if block is not None else
            VERDICTS[verdict][0].upper() + VERDICTS[verdict][1:] + ": the plan's optimisation block cannot be read.")
    return {"schema": SCHEMA, "verdict": verdict, "passed": False, "finished": True, "says": says,
            "checks": {}, "best": None, "baseline": None, "improvement": None,
            "evaluations": {"check": 0, "failed": 0, **{k: (search_record.get("evaluations") or {}).get(k)
                                                        for k in ("search", "budget", "stopped_because")}},
            "blind_spots": list(BLIND_SPOTS), "notes": []}


# --- plain words ------------------------------------------------------------------------------------------------------

_LABELS = {"refinement": "finer settings", "constraints": "limits", "improvement": "better than the baseline",
           "starts": "starting points", "neighbourhood": "nearby designs", "budget": "search budget"}


def summary_lines(record: dict[str, Any]) -> list[str]:
    """Plain lines for run.log about the check."""
    if not isinstance(record, dict) or not record:
        return []
    ev = record.get("evaluations") or {}
    lines = [f"[optimise] check at finer numerical settings: {record.get('says')}"]
    best = record.get("best")
    if isinstance(best, dict):
        objective = record.get("objective") or {}
        unit = f" {objective['unit']}" if objective.get("unit") else ""
        values = [v for v in (best.get("objective") or {}).get("check") or [] if _number(v)]
        if values:
            lines.append(f"[optimise] checked best design: {_describe(best.get('design') or {})}: "
                         f"{objective.get('quantity', 'the objective')} = {_fmt(values[-1])}{unit} at the finest settings")
    fresh = (record.get("search_best") or {}).get("fresh")
    if isinstance(fresh, dict):
        lines.append(f"[optimise]   {fresh_line(record)}")
    finer = record.get("alternatives")
    if isinstance(finer, dict):
        lead = {"statement_1": True, "leader": finer.get("leader") or {}, "unit": (record.get("objective") or {}).get("unit")}
        lines.append(f"[optimise] {_search.second_statement(lead, finer)}")
    for name, label in _LABELS.items():
        c = (record.get("checks") or {}).get(name)
        if isinstance(c, dict):
            mark = {"passed": "ok", "failed": "NOT PASSED", "not_checked": "not checked"}.get(str(c.get("status")),
                                                                                                  str(c.get("status")))
            lines.append(f"[optimise]   {label}: {mark}: {c.get('says')}")
    where = (record.get("settings") or {}).get("where") or {}
    if where:
        rule = "FI's fixed rule (the plan gives no finer values)"
        lines.append("[optimise]   the finer settings come from "
                     + "; ".join(f"{n}: {'the plan' if w == 'plan' else rule}" for n, w in where.items()))
    runs = ev.get("runs", ev.get("check", 0))
    lines.append(f"[optimise]   the check ran the simulation {runs} time(s) (at most {ev.get('planned', '?')} planned), "
                 "apart from the search's budget")
    return lines


def fresh_line(record: dict[str, Any]) -> str:
    """run.log's line of the search's best design run again at the search's settings (``search_best.fresh``)."""
    fresh = (record.get("search_best") or {}).get("fresh") or {}
    quantity = (record.get("objective") or {}).get("quantity") or "the objective"
    if not fresh.get("values"):
        if fresh.get("attempted"):
            return (f"the runs of the search's best design again at the search's settings are not reported: "
                    f"{fresh.get('not_run')}")
        return f"the search's best design was not run again at the search's settings: {fresh.get('not_run')}"
    unit = (record.get("objective") or {}).get("unit")
    u = f" {unit}" if unit else ""

    def six(value: Any) -> str:
        return f"{float(value):.{FRESH_DIGITS}g}" if _number(value) else str(value)

    line = (f"the search's best design run again at the search's settings on {fresh['runs']} new set(s) of random numbers: "
            f"{quantity} = {', '.join(six(v) for v in fresh['values'])}{u} (the search's value "
            f"{six((record.get('search_best') or {}).get('objective'))}{u})")
    if fresh.get("zero_error_contradicted"):
        errors = fresh.get("returned_errors") or []
        if returned_as_zero(errors):
            line += "; the error the simulation returned as 0 with each of these values is contradicted by these runs"
        else:
            line += (f"; the error the simulation returned with each of these values ({', '.join(six(e) for e in errors)}"
                     f"{u}) is contradicted by these runs")
    return line


def returned_as_zero(errors: Any) -> bool:
    """Every run of ``search_best.fresh`` returned the objective's error as exactly 0 (the paper and run.log then say "as
    0"; otherwise the paper says "too small to move a printed digit" and run.log gives the errors)."""
    return bool(errors) and all(_number(e) and float(e) == 0.0 for e in errors)


def summary_line(record: dict[str, Any]) -> str:
    """One plain sentence: the verdict and why."""
    return str((record or {}).get("says") or "The best design has not been checked at finer numerical settings.")


def attach_summary(record: dict[str, Any], text: str | None = None) -> dict[str, Any]:
    """What ``results/best_design.json`` carries of the check (the full record is ``needs/OPTIMUM_CHECK.json``, whose
    hash is ``record_sha256`` when ``text`` is given). ``improvement_numerical_error`` is the numerical error of the two
    designs added (the bar for the improvement by default); ``best_numerical_error`` the best design's own. When the
    check reported another design than the search's pick (``best.replaces_search_best``), it says so, with that design's
    value and improvement at the search's settings (``objective_search``, ``improvement_search``), so a reader of
    ``best_design.json`` alone reports the same design (:func:`core.optimise_search.reported_design`)."""
    best = record.get("best") or {}
    base = record.get("baseline") or {}
    imp = record.get("improvement") or {}

    def finest(part: dict[str, Any]) -> Any:
        values = (part.get("objective") or {}).get("check") or []
        return values[-1] if values else None

    replaced = ({"replaces_search_best": True, "objective_search": (best.get("objective") or {}).get("search"),
                 "improvement_search": imp.get("search")} if best.get("replaces_search_best") else {})
    return {"verdict": record.get("verdict"), "says": record.get("says"), "passed": record.get("passed"),
            "design": best.get("design"), "objective": finest(best), "baseline_objective": finest(base),
            "improvement": imp.get("value"), "improvement_numerical_error": imp.get("numerical_error"),
            "best_numerical_error": best.get("numerical_error"), "interval": imp.get("interval"),
            "record": CHECK_PATH.as_posix(),
            **({"reference": True} if best.get("reference") else {}), **replaced,
            **({"record_sha256": _sha(text.encode("utf-8"))} if text is not None else {})}


# --- the evidence ladder ----------------------------------------------------------------------------------------------


def evidence_gaps(quest_root: Path, protocol: dict[str, Any] | None) -> dict[str, list[str]]:
    """What the check says against each level of the evidence ladder, for a search for the best design (empty for any
    other study): one plain sentence per gap, keyed by the level it keeps the quest below."""
    from . import optimise as _optimise

    out: dict[str, list[str]] = {"protocol_runtime_matched": [], "independently_validated": [],
                                 "statistically_adequate": [], "publication_ready": []}
    block_raw = _optimise.block_of(protocol)
    if block_raw is None:
        return {}
    quest_root = Path(quest_root)
    block, _why = _plan.normalize(block_raw)
    best_path = quest_root / _optimise.BEST_PATH
    ledger_path = quest_root / _optimise.LEDGER_PATH
    if not best_path.is_file() or not ledger_path.is_file():
        out["protocol_runtime_matched"].append(
            "FI's record of the search for the best design (results/best_design.json and raw/optimisation_ledger.jsonl) "
            "is missing: nothing shows FI ran the search")
        return out
    ledger_bytes = ledger_path.read_bytes()
    record = read(quest_root)
    if block is not None:
        rows = []
        for line in ledger_bytes.decode("utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("event") == "evaluation":
                rows.append(row)
        budget = _plan.evaluations(block)[0]
        counted = sum(1 for r in rows if r.get("counted", True))
        # A round that continues the search (a person's request, or FI's own while it was still improving) adds to the
        # plan's budget, by the amount FI recorded for it
        # (core/optimise_refine.py): the rounds in FI's own file, for this plan, not the search record's word for it.
        added = sum(int(r["added"]) for r in _optimise.read_rounds(quest_root, block))
        if budget is not None and counted > budget + added:
            out["protocol_runtime_matched"].append(
                f"the search's record holds {counted} evaluations, more than the {budget + added} the plan allows"
                + (f" ({budget} planned and {added} added by continuing the search)" if added else ""))
        space = _search.Space(block["design_variables"])
        outside = [r for r in rows if isinstance(r.get("design"), dict) and (
            set(r["design"]) != set(space.names) or not space.inside(r["design"]))]
        if outside:
            out["protocol_runtime_matched"].append(
                f"{len(outside)} evaluation(s) in the search's record are of a design outside the plan's ranges")
    if record is None:
        out["independently_validated"].append(
            "the best design was not checked at finer numerical settings (needs/OPTIMUM_CHECK.json is missing): an "
            "improvement that is only a numerical error cannot be ruled out")
        return out
    from . import better_cases as _better

    if _better.missed(quest_root):
        out["independently_validated"].append(
            "the search did not find a better design at a setting where one is known, so finding nothing better elsewhere does "
            "not show that nothing better exists")
    checks = record.get("checks") or {}
    verdict = str(record.get("verdict") or "")
    if record.get("ledger_sha256") and record["ledger_sha256"] != _sha(ledger_bytes):
        out["protocol_runtime_matched"].append(
            "the search's record (raw/optimisation_ledger.jsonl) changed after FI checked the best design")
    elif not record.get("ledger_sha256") and checks:
        out["protocol_runtime_matched"].append(
            "the check of the best design does not say which record of the search it checked")
    try:
        attached = json.loads(best_path.read_text(encoding="utf-8")).get("check") or {}
    except (OSError, ValueError, AttributeError):
        attached = {}
    if not attached.get("record_sha256"):
        out["independently_validated"].append(
            "the check of the best design was not recorded in results/best_design.json, so the check file cannot be "
            "shown to be the one FI wrote for this search")
    elif attached.get("record_sha256") != _sha((quest_root / CHECK_PATH).read_bytes()):
        out["independently_validated"].append(
            "the check of the best design (needs/OPTIMUM_CHECK.json) is not the one FI recorded in "
            "results/best_design.json: it changed after FI wrote it")

    def says(name: str) -> str:
        return str((checks.get(name) or {}).get("says") or "")

    if record.get("finished") is False:
        out["independently_validated"].append(
            f"the check of the best design at finer numerical settings was not finished ({record.get('says')})")
    elif verdict == "unverified" and not checks:
        out["independently_validated"].append(str(record.get("says") or "the best design was not checked"))
    elif (verdict == "unverified" and (checks.get("constraints") or {}).get("status") == NOT_CHECKED
          and (checks.get("refinement") or {}).get("status") != FAILED):
        out["independently_validated"].append(str(record.get("says")))
    if (checks.get("refinement") or {}).get("status") == NOT_CHECKED and "no numerical setting" in says("refinement"):
        out["independently_validated"].append(
            "the plan names no numerical setting (a mesh size, a time step), so the best design could not be recomputed "
            "at finer settings: an improvement that is only a numerical error cannot be ruled out")
    elif (checks.get("refinement") or {}).get("status") == FAILED:
        out["independently_validated"].append(says("refinement"))
    if (checks.get("constraints") or {}).get("status") == FAILED:
        out["independently_validated"].append(says("constraints"))
    if verdict == "infeasible" and not checks:
        out["independently_validated"].append(str(record.get("says") or "no design meets every limit"))
    imp = checks.get("improvement") or {}
    named = bool((record.get("settings") or {}).get("named"))
    if imp.get("status") in (FAILED, NOT_CHECKED) and imp.get("says"):
        out["statistically_adequate"].append(says("improvement"))
    elif imp.get("status") == PASSED and (record.get("improvement") or {}).get("beyond_numerical_error") is False:
        out["statistically_adequate"].append(
            "the improvement over the baseline is above the plan's threshold but within the numerical error of the two "
            "designs, so it is not shown to be more than a numerical error")
    elif imp.get("status") == PASSED and named and (record.get("improvement") or {}).get("beyond_numerical_error") is None:
        out["statistically_adequate"].append(
            "the numerical error of the two designs could not be estimated, so the improvement over the baseline is not "
            "shown to be more than a numerical error")
    for name in ("neighbourhood", "starts", "budget"):
        c = checks.get(name) or {}
        if c.get("status") in (FAILED, NOT_CHECKED) and c.get("says"):
            if name == "neighbourhood" and c.get("status") == NOT_CHECKED and "all choices" in str(c.get("says")):
                continue
            out["publication_ready"].append(str(c["says"]))
    return {k: list(dict.fromkeys(v)) for k, v in out.items() if v}
