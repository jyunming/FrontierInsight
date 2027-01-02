"""FI's own table of what every trial gave, per setting, from its trial record (``raw/trials.json``).

The analysis script and the analysis model both summarise the trials, and the writer copies numbers from the analysis:
two model copies between a trial's value and the paper. A real quest's analysis gave an SD of 1,920 where the trials
give 1,849.0, and the paper printed it. This table is computed by FI from the trial values themselves, with no model
in between, so a number the paper quotes from it is a number the run produced.

What it holds, and what it does not: for each setting and each value ``run_trial`` returned, the trials that gave it
(n), their mean and SD, and a 95% interval of the mean -- a Wilson interval when every trial gave 0 or 1 (a
proportion), otherwise a t interval. A quantity the analysis derives from several values (a coverage from an estimate
and its truth, a power from two counts) is not here; the table covers what the trials themselves recorded. A value
that is the same in every trial of every setting (a setting echoed back, a constant) and a trial index (a value equal,
in every trial, to the trial number FI's record gives that trial) are left out: they have no spread to report.

Written to ``paper/results_table.md`` beside the paper and given to the writer while it is short enough.
"""

from __future__ import annotations

import hashlib
import json
import math
from array import array
from pathlib import Path
from typing import Any

from core import extremes as _extremes
from core import frame_table as _frame_table
from core import in_run as _in_run
from core import optimise_search as _optimise_search
from core import stats as _stats

#: The table goes into the writer's evidence only up to this many rows; a longer one stays in its file.
WRITER_MAX_ROWS = 200

#: A row's ``status`` when no number stands in it. "not run": no trial ran for that setting (the record holds no value
#: for it and no trial that succeeded), so there is nothing to describe, not even a failure. "no finite value": trials
#: ran and every value they gave was NaN, infinite or missing (an overflow, a divergence); the row carries how many
#: and the reasons the runs gave. Told apart here, from FI's own record, because a model reading the analysis sees
#: ``None`` for both and has labelled a setting that never ran as an overflow.
NOT_RUN = "not run"
NO_FINITE = "no finite value"


def _record(quest_root: Path) -> list[dict[str, Any]]:
    """The cells of ``raw/trials.json`` that carry metrics, without a quantity FI left out of the results."""
    try:
        data = json.loads((Path(quest_root) / "raw" / "trials.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    cells = data.get("cells") if isinstance(data, dict) else None
    if not isinstance(cells, list):
        return []
    from core.result_checks import left_out_by_record  # here: that module reads the tables, which read this one

    gone = set(left_out_by_record(quest_root))  # the one source of what FI left out (core/result_checks.py)
    out = [c for c in cells if isinstance(c, dict) and isinstance(c.get("metrics"), dict)]
    from . import trial_checks as _checks

    # the error and interval of a setting whose reported uncertainty FI measured not to match (the estimate stays)
    out = _checks.without_withheld(out, _checks.withheld_values(quest_root))
    from . import refinement_check as _refine

    # the numerical error FI measured at finer numerical settings, which an interval narrower than it is widened by
    out = with_sides(_refine.with_numerical_error(out, _refine.numerical_errors(quest_root)))
    if not gone:
        return out
    # FI's own record (raw/trials.json) is unchanged; what the writer and the reader are shown has no left-out quantity.
    return [{**c, "metrics": {k: v for k, v in c["metrics"].items() if str(k) not in gone}} for c in out]


def _values(metric: Any) -> list[float]:
    raw = metric.get("values") if isinstance(metric, dict) else metric
    if not isinstance(raw, (list, tuple)):
        return []
    if set(map(type, raw)) == {float} and math.isfinite(sum(raw)):
        return list(raw)  # the usual case, asked for again and again in a long study: a sum is finite only when every value is
    return [float(v) for v in raw
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]


def _is_index(metric: Any) -> bool:
    """Whether a value is the trial number itself: FI's record says which trial each value came from (``trials``, the
    number FI gave ``run_trial``), and every one of at least two finite values equals the number of its own trial. Read
    from FI's record, never from the values' pattern: a count that gave 0, 1 and 2 in some order is a result. A record
    without the trial numbers (an older one) has no index."""
    raw = metric.get("values") if isinstance(metric, dict) else None
    trials = metric.get("trials") if isinstance(metric, dict) else None
    if not isinstance(raw, (list, tuple)) or not isinstance(trials, (list, tuple)) or len(raw) != len(trials):
        return False
    pairs = [(float(v), t) for v, t in zip(raw, trials)
             if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]
    return len(pairs) > 1 and all(isinstance(t, int) and not isinstance(t, bool) and v == float(t) for v, t in pairs)


#: The method a mean gets; a result that gave only 0 and 1 though the plan does not declare it a proportion gets this said too.
T_INTERVAL = "t interval of the mean"
UNDECLARED = " (the plan does not declare it a proportion)"


def summary(values: list[float], proportion: bool = False, index: bool = False) -> dict[str, Any]:
    """What the table needs of one value's trials in one setting, without the trials themselves: ``n``, ``mean``,
    ``sd``, whether the value is a proportion (the plan declares it one, or :func:`core.frame_table.yes_no_results`) and every trial gave 0 or 1
    (``binary``: the only case with a binomial interval; ``zero_one`` says only that every trial gave 0 or 1, and ``successes`` counts those), whether the
    values are the trial number FI gave each trial (``index``: :func:`_is_index` on FI's record, given by the caller), whether they are all one number (``constant``), the smallest and the largest (``low``, ``high``: a value at the limit the study's code returns is read from them, core/capped_values.py), and a ``digest`` of the values (two settings with the
    same digest gave the very same trials: copies, not independent runs)."""
    mean, sd, n = _stats.mean_std(values)
    zero_one = bool(values) and all(v in (0.0, 1.0) for v in values)
    return {"n": n, "mean": mean, "sd": sd, "binary": bool(proportion) and zero_one, "zero_one": zero_one,
            "successes": sum(values) if zero_one else None,
            "index": bool(index), "constant": len(set(values)) <= 1,
            "low": min(values) if values else None, "high": max(values) if values else None,
            "digest": hashlib.sha256(array("d", values).tobytes()).hexdigest()[:16]}


def missing(metric: Any) -> dict[str, Any]:
    """How many of a result's runs gave no number (``missing``) and why, as the runs said (``why_missing``:
    ``{reason: runs}``, :data:`core.in_run.WHY_MISSING`); ``{}`` when every run gave one."""
    raw = metric.get("values") if isinstance(metric, dict) else metric
    if not isinstance(raw, (list, tuple)):
        return {}
    count = sum(1 for v in raw if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))))
    if not count:
        return {}
    why = metric.get(_in_run.WHY_MISSING) if isinstance(metric, dict) else None
    return {"missing": count, **({"why_missing": dict(why)} if isinstance(why, dict) and why else {})}


def status_of(s: dict[str, Any], counts: dict[str, Any]) -> str:
    """``""`` for a value some trials gave; :data:`NO_FINITE` when trials ran and none gave a finite number (``missing``
    says how many, ``why_missing`` why); :data:`NOT_RUN` when the setting has no value at all and no trial that
    succeeded or failed (``counts``: the record's ``ok`` and ``failed``, both present and 0). A setting with no value
    and no such counts, or with trials that succeeded or failed, has no status."""
    if s.get("n"):
        return ""
    if s.get("missing"):
        return NO_FINITE
    ok, failed = counts.get("ok"), counts.get("failed")
    # "Not run" claims that no trial ran, so only the record's own counts may say it: ok and failed both present, both 0.
    # Without counts (an older record) a setting with no value may as well be one whose every trial failed.
    return NOT_RUN if ok == 0 and failed == 0 and isinstance(ok, int) and isinstance(failed, int) else ""


def not_run_summary() -> dict[str, Any]:
    """The summary of a value for a setting that never ran (see :data:`NOT_RUN`)."""
    return {**summary([]), "status": NOT_RUN}


def declared_results(protocol: dict[str, Any] | None) -> frozenset[str]:
    """The names the plan declares as its results, under every form a trial may return them (``protocol.metrics`` ids and
    :func:`core.skeleton.declared_names`): a declared result is never taken for the trial index, whatever it gave."""
    from . import metric_spec as _metric_spec
    from . import skeleton as _skeleton

    ids = {str(s["id"]) for s in _metric_spec.declared(protocol)}
    forms = {form for ident in ids for form in _metric_spec.result_forms(ident)}
    return frozenset(forms | set(_skeleton.declared_names(protocol)))


def summaries(cells: list[dict[str, Any]], proportions: Any = (), results: Any = ()) -> list[dict[str, Any]]:
    """Each record of ``raw/trials.json`` as ``{"cell", "key", "level", "metrics": {name: summary}}`` (see
    :func:`summary`; ``proportions``: the ids the plan declares proportions, :func:`core.metric_spec.proportion_ids`;
    a result that :func:`core.frame_table.yes_no_results` finds, and the plan does not name, is one too; ``results``: the names the plan declares results, :func:`declared_results`, never a trial index), in the record's order, with the record's counts of runs (``planned``, ``ok``, ``failed``) when it
    has them, whether a value is one the analysis worked out from the setting's runs (``derived``:
    :func:`core.paper_values.with_derived`; it has no interval, whatever it is), and which design it ran at in a search study (``design_from``, :func:`core.optimise_search.design_from`). A
    record with no metrics (the per-value records a study that compares values inside each run writes with nothing in them)
    is kept, with an empty ``metrics``."""
    out: list[dict[str, Any]] = []
    named = {str(r) for r in results or ()}
    shares = {str(p) for p in proportions or ()} | (_frame_table.yes_no_results(cells) - named)
    for c in cells:
        cell, level = c.get("cell"), c.get("level")
        setting: dict[str, Any] = dict(cell) if isinstance(cell, dict) else {}
        label = str(c.get("key") or ", ".join(f"{k}={v}" for k, v in setting.items()) or "the one setting")
        entry: dict[str, Any] = {
            "cell": setting, "key": label, "level": dict(level) if isinstance(level, dict) and level else None,
            "metrics": {}}
        entry.update({k: c[k] for k in ("planned", "ok", "failed")
                      if isinstance(c.get(k), int) and not isinstance(c.get(k), bool)})
        if isinstance(c.get(_optimise_search.DESIGN_FROM), dict):  # which design a search study's row ran at
            entry[_optimise_search.DESIGN_FROM] = dict(c[_optimise_search.DESIGN_FROM])
        for name, metric in c["metrics"].items():
            one = {**summary(_values(metric), str(name) in shares, str(name) not in named and _is_index(metric)),
                   **missing(metric), **numerical(metric)}
            if isinstance(metric, dict) and metric.get("derived"):  # one value worked out from the setting's runs, not a run
                one.update(derived=True, binary=False)
            one["status"] = status_of(one, entry)
            entry["metrics"][str(name)] = one
        # The record says in numbers that no trial of this setting succeeded or failed: it never ran, whatever values
        # (none) it holds. It then stands in every value's table as "not run", though it names none of them.
        entry["not_run"] = entry.get("ok") == 0 and entry.get("failed") == 0
        out.append(entry)
    return out


#: A trial that finds the value of a setting where its answer changes returns the two values it lies between under these names
#: beside its own (agents/implement_body.md): ``<name>_low`` and ``<name>_high``.
SIDES = ("_low", "_high")

#: What the method of an interval says when it was widened by them.
TO_SIDES = "widened to the two sides each trial gives the value between"


def _aligned(metric: Any) -> dict[Any, float]:
    """A metric's finite values by trial number (by position in a record without the trial numbers)."""
    raw = metric.get("values") if isinstance(metric, dict) else None
    if not isinstance(raw, (list, tuple)):
        return {}
    trials = metric.get("trials")
    keys = trials if isinstance(trials, (list, tuple)) and len(trials) == len(raw) else range(len(raw))
    return {k: float(v) for k, v in zip(keys, raw)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))}


def with_sides(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``cells`` with each result whose trials also returned the two sides it lies between (:data:`SIDES`) carrying how far
    they are from it, ``sides``: the mean distance below and above. The spread between trials says nothing of that
    distance (a scan that stops at the same step in every trial has none), so every interval of the result is widened by it
    (:func:`widened`). A result with a trial whose two sides are missing or do not hold the value carries none. The cells
    themselves are not changed."""
    out = []
    for c in cells:
        metrics = c.get("metrics") if isinstance(c, dict) else None
        added = {}
        for name, m in (metrics.items() if isinstance(metrics, dict) else ()):
            low, high = (metrics.get(f"{name}{end}") for end in SIDES)
            if not isinstance(m, dict) or low is None or high is None:
                continue
            values, lows, highs = _aligned(m), _aligned(low), _aligned(high)
            if not values or not all(k in lows and k in highs and lows[k] <= v <= highs[k] for k, v in values.items()):
                continue
            below = math.fsum(v - lows[k] for k, v in values.items()) / len(values)
            above = math.fsum(highs[k] - v for k, v in values.items()) / len(values)
            if below > 0 or above > 0:
                added[name] = {**m, "sides": (below, above)}
        out.append({**c, "metrics": {**metrics, **added}} if added else c)
    return out


def sides(metric: Any) -> tuple[float, float]:
    """How far below and above the result its two sides lie on average (:func:`with_sides`); ``(0.0, 0.0)`` without them."""
    found = metric.get("sides") if isinstance(metric, dict) else None
    return (float(found[0]), float(found[1])) if found else (0.0, 0.0)


def numerical(metric: Any) -> dict[str, Any]:
    """What widens this result's interval here beyond its spread, as a summary carries it: the two sides its trials gave
    (:func:`with_sides`) and the numerical error FI's check measured (core/refinement_check.py ``with_numerical_error``);
    ``{}`` when there is neither."""
    given = {"sides": sides(metric)} if any(sides(metric)) else {}
    e = metric.get("numerical_error") if isinstance(metric, dict) else None
    if not isinstance(e, (int, float)) or isinstance(e, bool) or not math.isfinite(float(e)) or e <= 0:
        return given
    return {**given, "numerical_error": float(e), "numerical_error_measured": bool(metric.get("numerical_error_measured")),
            "numerical_error_settings": int(metric.get("numerical_error_settings") or 0),
            **({"limits": metric["limits"]} if metric.get("limits") else {})}


def widened(mean: float, lower: float | None, upper: float | None, method: str,
            s: dict[str, Any]) -> tuple[float | None, float | None, str]:
    """``(lower, upper, method)`` widened to the two sides the trials gave the value between (:func:`with_sides`), always,
    and by the summary's numerical error (:func:`numerical`) on each side when that error is larger than the interval's own
    half-width: an interval narrower than either would claim a precision the result does not have. Unchanged otherwise."""
    if lower is None or upper is None:
        return lower, upper, method
    e, (below, above) = s.get("numerical_error"), s.get("sides") or (0.0, 0.0)
    if isinstance(e, float) and e > max(mean - lower, upper - mean):
        from . import refinement_check as _refine

        where = ("" if s.get("numerical_error_measured") else
                 f"; that of the nearest of the {s.get('numerical_error_settings') or 'few'} settings it ran again")
        lower, upper, method = lower - e, upper + e, f"{method}, {_refine.WIDENED} ({e:.3g}{where})"
    elif not (below or above):
        return lower, upper, method
    if below or above:
        lower, upper, method = lower - below, upper + above, f"{method}, {TO_SIDES}"
    low, high = s.get("limits") or (None, None)  # a share or a modulus is not said to reach where it cannot be
    return (lower if low is None else max(lower, min(low, mean)), upper if high is None else min(upper, max(high, mean)), method)


def interval(s: dict[str, Any]) -> tuple[float | None, float | None, str]:
    """``(lower, upper, method)`` of the 95% interval of the mean from a :func:`summary`: Wilson for a
    proportion (:func:`summary` ``binary``), otherwise a t interval, which says so when every trial gave 0 or 1 though the plan
    does not declare a proportion (the same numbers :func:`core.stats.wilson_interval` and
    :func:`core.stats.confidence_interval` give from the values)."""
    n = int(s.get("n") or 0)
    if n <= 0:
        return None, None, ""
    if s.get("binary"):
        ci = _stats.wilson_interval(s["successes"], n)
        return (ci[0], ci[1], "Wilson") if ci else (None, None, "")
    if n < 2:
        return None, None, ""
    half = _stats._t95(n - 1) * (s["sd"] / math.sqrt(n))
    return widened(s["mean"], s["mean"] - half, s["mean"] + half, T_INTERVAL + (UNDECLARED if s.get("zero_one") else ""), s)


def _extreme_precision(entry: dict[str, Any], metric: str, target: float) -> dict[str, Any] | None:
    """:func:`per_setting_precision` of a declared largest or smallest: each group's reported candidate's own error (pooled
    over its runs) times the distance FI reports at, against the target: 1.96 for a candidate picked on a separate sample
    (its two-sided 95% interval), and for "at least" / "at most" the one-sided quantile that holds over the group's m
    candidates at once (:func:`core.extremes.quantiles`: the bound is that far from its point). A group with no value is
    never counted as met. A result 0 or 1 in every run (``how: count``) is said as a count, but its precision is judged the
    same way, on the errors the code recorded (:func:`core.extremes.judge` without the count): the record cannot tell a 0/1
    outcome from an estimated probability whose every estimate came out 0 or 1, and a count's zero width would claim a
    precision those runs cannot show; with no error recorded it has no precision to meet."""
    met = settings = without = 0
    no_value: list[str] = []
    widest, widest_at = -1.0, ""
    for key, g in (entry.get("groups") or {}).items():
        settings += 1
        if g.get("how") == "count":
            g = _extremes.judge(g.get("candidates") or [], entry.get("kind") or "largest", entry.get("select_by"),
                                entry.get("exact") is True, numerical=entry.get("numerical") is True)
        se = (g.get("winner") or {}).get("se")
        if g.get("how") is None or not isinstance(se, (int, float)):
            no_value.append(key)
            continue
        two, one = _extremes.quantiles(int(g.get("m") or 1), entry.get("numerical") is True)
        z = two if g.get("how") == "split" else one
        half = z * float(se)
        met += half <= target
        if half > widest:
            widest, widest_at = half, key
    if widest < 0:
        return None
    return {"target": float(target), "metric": metric, "settings": settings, "met": met, "widest": widest,
            "widest_setting": widest_at, "without_interval": without, "without_value": no_value}


def per_setting_precision(quest_root: Path, metric: str, target: float, proportions: Any = (),
                          protocol: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """How the plan's precision target (a 95% interval of the mean no wider than ``target`` either side) holds for
    ``metric`` in each setting of FI's trial record, the interval worked out from that setting's own trials: ``{"target",
    "metric", "settings"`` (every setting of the record, so a setting that never gave a value is in the count),
    ``"met"`` (those within the target), ``"widest"`` (the widest half-width, ``-1`` when no setting has an interval),
    ``"widest_setting"``, ``"without_interval"`` (settings whose trials give none: a single trial), ``"without_value"``
    (names of the settings that ran no trial or gave no finite value for it: never counted as met)``}``.
    Settings are never pooled: their true values differ, and one interval over them all would be narrower than any of
    theirs. ``None`` when no setting has an interval for it. A result ``protocol`` declares largest or smallest is judged by
    the error of the candidate FI reports in each group (:func:`_extreme_precision`), never by a mean's interval."""
    if metric in _extremes.declared_ids(protocol):
        return _extreme_precision(extremes_of(_record(quest_root), protocol).get(metric) or {}, metric, target)
    met = settings = without = 0
    no_value: list[str] = []
    widest, widest_at = -1.0, ""
    judged = 0
    for c in summaries(_record(quest_root), proportions):
        s = c["metrics"].get(metric)
        if not c["metrics"] and not c.get("planned"):
            continue  # a per-value record with nothing in it is not a setting
        settings += 1
        if not s or not s["n"]:
            no_value.append(c["key"])
            continue
        # A value that gave only 0 and 1 is judged by the Wilson interval though the plan does not declare it a proportion:
        # a t interval of 39 successes in 39 trials has width 0, which claims a precision 39 trials cannot show. (The
        # results table keeps its t interval, and says it is undeclared, for a result no setting shows to be a yes/no outcome.)
        lower, upper, _method = interval({**s, "binary": True} if s.get("zero_one") else s)
        if lower is None or upper is None:
            without += 1
            continue
        half = (upper - lower) / 2.0
        judged += 1
        met += half <= target
        if half > widest:
            widest, widest_at = half, c["key"]
    if not judged:
        return None
    return {"target": float(target), "metric": metric, "settings": settings, "met": met, "widest": widest,
            "widest_setting": widest_at, "without_interval": without, "without_value": no_value}


def _constant_everywhere(shown: list[dict[str, Any]]) -> bool:
    """Whether a value is one number in every trial of every setting. A setting with one trial cannot show that on its
    own (one number is always "constant"), so when every setting has one trial (a deterministic study) the settings must
    also all give the same number; when some setting has several trials, those decide."""
    several = [s for s in shown if s["n"] > 1]
    if several:
        return all(s["constant"] for s in several)
    return len({s["mean"] for s in shown}) == 1


def kept_values(summarised: list[dict[str, Any]], hide: Any = ()) -> list[str]:
    """The value names the table reports, in the order they first appear: not a trial index (the trial number of FI's
    record in every trial of every setting that gave values, :func:`_is_index`, and never a result the plan declares),
    not one number in every
    trial of every setting (a constant; see :func:`_constant_everywhere`; one whose trials gave the two sides it lies between
    was found, not set, and is kept with them: :func:`with_sides`), and not a name in ``hide`` (the names a plan in
    the contract form lets a trial return that are not its results: :func:`core.skeleton.diagnostic_names`)."""
    hidden = set(hide)
    by_metric: dict[str, list[dict[str, Any]]] = {}
    for c in summarised:
        for name, s in c["metrics"].items():
            by_metric.setdefault(name, []).append(s)
    # a value found between two sides, and the two sides themselves, which the paper names
    found = {f"{n}{end}" for n, per_cell in by_metric.items() if any(s.get("sides") for s in per_cell) for end in ("", *SIDES)}
    out = []
    for name, per_cell in by_metric.items():
        if name in hidden:
            continue
        shown = [s for s in per_cell if s["n"]]
        if not shown:  # no setting gave a number: kept only when the table can say why (not run / no finite value)
            if any(s.get("status") for s in per_cell):
                out.append(name)
        elif not all(s["index"] for s in shown) and (name in found or not _constant_everywhere(shown)):
            out.append(name)
    return out


def extremes_of(cells: list[dict[str, Any]], protocol: dict[str, Any] | None) -> dict[str, Any]:
    """FI's value of each result the plan declares largest or smallest (:func:`core.extremes.compute`), from the same cells
    the table is made of (:func:`_record`); ``{}`` when the plan declares none."""
    if not _extremes.declared(protocol):
        return {}
    return _extremes.compute({"cells": cells}, protocol)


def _reserved(extremes: dict[str, Any], name: str) -> bool:
    """Whether ``name`` is returned beside a declared extreme (its error, its design record, the value it was picked on):
    read by FI's computation of it, not a result of its own."""
    for ident, entry in (extremes or {}).items():
        if name in (ident + _extremes.ERROR_SUFFIX, ident + _extremes.DESIGN_SUFFIX, entry.get("select_by")):
            return True
        if name.startswith(ident + _extremes.DESIGN_SUFFIX + "_"):
            return True
    return False


def how_words(entry: dict[str, Any]) -> str:
    """What a declared extreme's value is, in a few words (the table's method column), with the candidates left out for an
    error not recorded (:func:`core.extremes.unrecorded_words`), beside a split pick how many candidates there are (all of
    them, judged or left out, the total the left-out words count of), the judged ones that returned no selection value
    (:func:`core.extremes.unselected_words`) and the designs found with a confirmed value past it
    (:func:`core.extremes.higher_words`), and beside an at-least value over several candidates the candidate it comes from
    and where it is (:func:`core.extremes.point_words`); a result 0 or 1 in every run, how many runs gave its value
    (:func:`core.extremes.count_words`)."""
    if entry.get("how") == "count":
        return _extremes.count_words(entry)
    if entry.get("how") == "no_interval":
        worked = all(c.get("worked_out") for c in entry.get("candidates") or [{}])
        return f"{'worked out from the runs of the setting together' if worked else 'one candidate, no selection'}; {_extremes.no_interval_words(entry)}"
    left = _extremes.unrecorded_words(entry)
    tail = f"; {left}" if left else ""
    numerical = entry.get("numerical") is True  # no random numbers: the error is how far the value can be off
    interval = "the interval is its numerical error" if numerical else "95% interval of its own value"
    if entry.get("how") == "split":
        higher = _extremes.higher_words(entry)
        unselected = _extremes.unselected_words(entry)
        # every candidate, judged (m) or left out for no recorded error: one total for one group, as the left-out words
        # count them; the judged ones are said "judged" where they are counted (unselected_words)
        total = int(entry.get("m") or 0) + len(entry.get("unrecorded") or [])
        if total == 1:
            return f"one candidate, no selection; {interval}"
        return (f"the candidate picked on a separate sample (`{entry.get('select_by')}`), {interval}; "
                f"{total} candidates" + (f"; {unselected}" if unselected else "")
                + (f"; {higher}" if higher else "") + tail)
    if entry.get("how") in ("at_least", "at_most"):
        word = "at least" if entry["how"] == "at_least" else "at most"
        if entry.get("m") == 1:
            return (f"{word}: " + ("bound (its numerical error)" if numerical else "one-sided 95% bound") + " of one candidate"
                    + (" judged" if left else "") + ", no selection" + tail)
        point = _extremes.point_words(entry)
        return (f"{word}: " + ("bound" if numerical else "one-sided bound") + f" over {entry.get('m')} candidates judged together "
                + ("(their numerical errors); " if numerical else "(95%); ")
                + (f"{point}; the candidate it comes from was picked on the same data" if point else
                   "its point was picked on the same data")
                + tail)
    return ""


def extreme_rows(extremes: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per group of each declared extreme: FI's value (:func:`core.extremes.judge`), never a mean over its runs."""
    out: list[dict[str, Any]] = []
    for ident, entry in (extremes or {}).items():
        for key, g in (entry.get("groups") or {}).items():
            runs = sum(len(c.get("runs") or []) for c in g.get("candidates") or [])
            row = {"setting": key, "metric": ident, "n": runs, "mean": g.get("value"), "sd": None,
                   "ci_lower": None, "ci_upper": None, "method": how_words(g), "cell": dict(g.get("where") or {}),
                   "status": "", "extreme": g.get("how") or "", "m": g.get("m")}
            if g.get("how") == "split":
                row.update(ci_lower=g["low"], ci_upper=g["high"])
            elif g.get("how") in ("count", "no_interval"):  # its value, with what it is in the method words: no interval
                pass
            elif g.get("how") in ("at_least", "at_most"):
                row.update(bound=g["bound"], shown=f"{_extremes.bound_text(g['how'], g['bound'], lambda x, d: _num(x), 6)}"
                                                   f" (point {_num(g['value'])})")
            else:
                row.update(status=f"no value: {g.get('why') or 'no candidate'}", n=runs)
            out.append(row)
    return out


def rows_of(summarised: list[dict[str, Any]], hide: Any = (), extremes: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """:func:`rows` from :func:`summaries` (``hide``: see :func:`kept_values`). A result the plan declares largest or
    smallest (``extremes``: :func:`extremes_of`) has FI's value per group instead of a mean per setting, and the names
    returned beside it (its error, its design record, its selection value) are not tabulated as results."""
    out: list[dict[str, Any]] = []
    hide = set(hide)
    if extremes:
        names = {n for c in summarised for n in c["metrics"]}
        hide |= {n for n in names if n in extremes or _reserved(extremes, n)}
    for name in kept_values(summarised, hide):
        for c in summarised:
            s = c["metrics"].get(name)
            if s is None and c.get("not_run"):
                s = not_run_summary()  # the setting never ran, so it names none of the values it would have given
            if not s or not (s["n"] or s.get("status")):
                continue
            lower, upper, method = interval(s)
            row = {"setting": c["key"], "metric": name, "n": s["n"], "mean": s["mean"] if s["n"] else None,
                   "sd": s["sd"] if s["n"] else None, "ci_lower": lower, "ci_upper": upper,
                   "method": method if lower is not None else "", "cell": c["cell"], "status": s.get("status") or ""}
            if row["status"] == NO_FINITE:
                row.update({k: s[k] for k in ("missing", "why_missing") if k in s})
            out.append(row)
    return out + extreme_rows(extremes or {})


def rows(quest_root: Path, hide: Any = (), proportions: Any = (), results: Any = (),
         protocol: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """One row per setting and per value the trials returned: ``{"setting", "metric", "n", "mean", "sd",
    "ci_lower", "ci_upper", "method", "cell"}``; ``[]`` without a trial record (``proportions``, ``results``: see
    :func:`summaries`; ``protocol``: the plan, for the results it declares largest or smallest, :func:`rows_of`)."""
    cells = _record(quest_root)
    return rows_of(summaries(cells, proportions, results), hide, extremes_of(cells, protocol))


def _num(x: Any) -> str:
    return "" if x is None else f"{x:.6g}"


def _status_text(r: dict[str, Any]) -> str:
    """The mean cell of a row with no number: ``not run``, or ``no finite value (overflow: 3)`` -- the reasons the runs
    gave, each with the runs it covers (``no finite value (3 runs)`` when they gave none)."""
    if r.get("status") != NO_FINITE:
        return str(r.get("status") or "")
    why = r.get("why_missing") or {}
    if why:
        return f"{NO_FINITE} (" + "; ".join(f"{k}: {v}" for k, v in sorted(why.items(), key=lambda kv: -kv[1])) + ")"
    count = int(r.get("missing") or 0)
    return f"{NO_FINITE} ({count} run{'s' if count != 1 else ''})" if count else NO_FINITE


def markdown(table: list[dict[str, Any]]) -> str:
    """The rows as a Markdown table, with a line saying what they are; ``""`` for no rows."""
    if not table:
        return ""
    lines = [
        "Computed by FI from the value every trial returned (raw/trials.json), with no model in between: per setting, "
        "the trials that gave the value (n), their mean and SD, and a 95% interval of the mean (Wilson for a "
        "share of the trials, otherwise a t interval). Quantities the analysis derives from several values are not here."
        + (" A result the plan declares the largest or smallest of several candidates has FI's own value instead, with how "
           "it was found." if any(r.get("extreme") is not None and "m" in r for r in table) else ""),
        "",
        "| setting | value | n | mean | SD | 95% interval of the mean | interval |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table:
        interval = f"{_num(r['ci_lower'])} to {_num(r['ci_upper'])}" if r["ci_lower"] is not None else ""
        mean = _status_text(r) if r.get("status") else r.get("shown") or _num(r["mean"])
        lines.append(f"| {r['setting']} | {r['metric']} | {r['n']} | {mean} | {_num(r['sd'])} | {interval} "
                     f"| {r['method']} |")
    return "\n".join(lines) + "\n"


def write(quest_root: Path, hide: Any = (), proportions: Any = (), results: Any = (),
          protocol: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Write ``paper/results_table.md`` from the trial record and return its rows; nothing is written without one (``hide``:
    see :func:`kept_values`; ``proportions``, ``results``: see :func:`summaries`; ``protocol``: see :func:`rows`)."""
    table = rows(quest_root, hide, proportions, results, protocol)
    if table:
        paper = Path(quest_root) / "paper"
        paper.mkdir(parents=True, exist_ok=True)
        (paper / "results_table.md").write_text("# What every trial gave, per setting\n\n" + markdown(table),
                                                encoding="utf-8")
    return table


def write_note(table: list[dict[str, Any]]) -> str:
    """The writer's note: the table itself, while it has at most ``WRITER_MAX_ROWS`` rows; ``""`` otherwise (a longer
    one stays in its file)."""
    if not table or len(table) > WRITER_MAX_ROWS:
        return ""
    return ("FI's table of what every trial gave, per setting (also in paper/results_table.md). Take a number about "
            "these values from here rather than working it out again:\n\n" + markdown(table))
