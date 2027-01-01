"""FI's own value of a result the plan declares the largest or the smallest of several candidates. Standard library only.

A plan declares such a result with ``kind: largest`` (or ``smallest``), ``over`` (what the candidates are: ``run``,
``design`` and/or settings of the protocol) and, when the candidate is picked on one sample and measured again on a
separate one, ``select_by`` (the name the run returns for the value it was picked on). Read as a mean over runs, such a
result is a different number: the mean of two runs' largest is neither run's largest, and a mean over runs that ran
different designs is the value of no design. This module is the one place that computes it, from FI's own record of the
trials (``raw/trials.json``); every reader (the results table, the paper's values, the statistics, FI's own figure) and the
analysis itself (through ``raw/extremes.json``, named by ``FI_EXTREMES``) read this one computation.

**Groups and candidates.** One group per combination of the settings the result's records vary that are not in ``over``
(the grid's settings with more than one value, the plan's search grid, and the values compared inside each run). The
candidates of a group are the runs of its records. Inside one record, runs that return the same design record (the
numbers the run returns as ``<id>_design``, or ``<id>_design_<part>``) are one candidate measured again: their values
pool (mean, standard error sqrt(sum se_i^2)/n). A run that returns no design record is a candidate of its own, never
pooled. Runs of different records are never pooled: a record is a setting.

**Errors.** A candidate's error is the run's ``<id>_error`` (finite and above 0). With the metric's ``exact: true``
every candidate's error is 0. Otherwise a returned 0, a negative or a missing error is "error not recorded": the
candidate is listed, never picked, never separates anything and is not counted among the m candidates judged.
In a study without random numbers (every record says so, :data:`NO_RANDOM`) that error is how far the value can be off, a
bound and not the spread of repeated runs: the interval ends at value +- error and a bound over m candidates is as far
from its point as one candidate's (:func:`quantiles`). Taken for a standard error, a grid step of 5 read as "60.2 to
79.8" around 70.

**With ``select_by``.** The winner is the candidate with the largest (smallest) value of ``select_by`` (a candidate
without one cannot win). Its own value, measured on the other sample, is reported with its 95% interval
(value +- 1.96 x error, ``how: split``). Beside it are named the candidates whose one-sided bound that holds over all m
candidates at once lies past the winner's interval ("higher, among the designs found"). A pick from two or more
candidates says, wherever the paper's values, the results table and :func:`says` show it, that it is one candidate picked
on a separate sample and of how many (:func:`pick_words`), so it never reads as a mean over them.

**One candidate.** A group whose one candidate has a recorded error (none left out) picked nothing: its value is that
candidate's own, with its 95% interval (``how: split``, ``m`` 1), like any measured value. A bound in its place read as a
lower value than the run gave: beside a plain result measured the same way, bars that changed nothing looked like a loss.

**Without it.** The value of two or more candidates is "at least L" (``how: at_least``; ``at_most`` for a smallest): L is the largest of the
candidates' one-sided lower bounds v - z_m x error that hold over all of them at once, z_m the normal quantile at
1 - 0.05/m. The candidate it comes from is the point, picked on the same data; the candidates whose upper
bound reaches L are "not separated" from it. Over candidates at two or more settings the value says which candidate it
comes from (:func:`point_words`): that candidate's value and its settings along every setting whose values differ among the
candidates (runs are never listed), and how many candidates are not shown to fall below L. When a candidate at another
place prints the same number at four significant figures, no place is named and the words say how many give it. Without
them a value taken over several settings would not say which setting it comes from, and could not be matched with the same
candidate's value shown elsewhere. Candidates left out for an error not recorded are always said beside the value (:func:`unrecorded_words`): one of
them may be the highest, or hold the best selection value.

**No recorded error.** One candidate and no error recorded for it (``how: no_interval``): nothing is picked, so its value is
that candidate's own, said with no interval (:func:`no_interval_words`: also when it is the mean of several runs of one
design, and how many runs gave no value). So is a value the study's analysis worked out for a
setting from its runs together (``derived`` in the record the paper's readers hand in; the candidate is then marked
``worked_out``): it is the one value FI holds there, and no run of a count (below). Two or more candidates and no recorded error at all give no value, with
the reason: which of them is the largest is a difference no error supports.

**A result that is 0 or 1 in every run** (``how: count``). When FI's own records say so, the result is a count, not an
estimate: the metric's ``range`` is the physical range 0..1 (``physical: true``, the roles answer FI writes into the
plan), every value of the record is exactly 0 or 1, and so is every candidate's own value (runs pooled by design record).
Its value is then the largest (smallest) candidate value, or with ``select_by`` the picked candidate's (the pick reads no
error), said with how many runs gave it (:func:`count_words`: "0 in all 40 runs, 12 candidates"; beside a split pick,
the group's count too, the candidates that returned no selection value as for a split pick (:func:`unselected_words`), and
the candidates whose value is past the pick's are its ``beyond``, marked and named as past any pick). The runs it
counts are those that gave a value; runs of its records that gave none are said beside it ("; 1 of the 3 runs gave no
value"). A count reads no ``<id>_error``: no bound and no interval is built from an error the code was
asked to return, and no candidate is left out for one not recorded. One candidate whose runs disagree (a rate estimated at
that design) keeps the whole result on the rule above. Not told apart: an estimated probability whose every estimate came
out exactly 0 or 1 is said by the record the same way. So the count changes the words only: the plan's precision target is
still judged on the errors the code recorded, by the rule above (``trial_table.per_setting_precision``), never met by a
count's zero width.

This file runs alone in a quest too (copied as ``code/fi_extremes.py``), so ``code/run.py`` writes the same file without
FI, and the analysis draws a declared extreme from it with :func:`draw`.
"""

from __future__ import annotations

import json
import math
import os
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from statistics import NormalDist

SCHEMA = "fi.extremes/v1"
#: The file FI writes beside the trial record the analysis reads, and the variable that names it to the analysis.
FILE_NAME = "extremes.json"
ENV = "FI_EXTREMES"
#: The name this file has beside the study's code.
HELPER_FILE = "fi_extremes.py"
#: The tag :func:`draw` gives a line it draws, ``fi_extreme:<id>``: the figure record keeps it, so a line is FI's by a record.
GID_PREFIX = "fi_extreme:"
KINDS = ("largest", "smallest")
_KIND_WORDS = {"max": "largest", "maximum": "largest", "min": "smallest", "minimum": "smallest"}
#: ``over`` names that are always what the candidates are: every run and every design record is a candidate anyway.
ALWAYS = ("run", "design")
#: The returned names that belong to a declared extreme ``<id>``: its error and its design record.
ERROR_SUFFIX = "_error"
DESIGN_SUFFIX = "_design"
LEVEL = 0.95
ALPHA = 0.05
#: What every reader says beside a value given without an interval (``how: no_interval``).
NO_INTERVAL = "no interval: no error above 0 is recorded for it"
#: What a setting's record (``raw/trials.json``) says when its runs were given no seed: the study draws no random numbers.
NO_RANDOM = "no_random"

#: What the agent writing the analysis is told (spliced into its request by the engine).
AGENT_RULE = (
    "A result the plan declares `largest` or `smallest` is FI's to compute: return, from each run, the result itself, "
    "its standard error as `<id>_error` (in a study without random numbers, how far the value can be off; never 0 unless "
    "the plan declares the metric exact) and the design the value "
    "was computed at as `<id>_design` (one number) or `<id>_design_<part>` (one number per part), and the value it was "
    "picked on under the plan's `select_by` name when it has one. Draw such a result only with "
    "`fi_extremes.draw(ax, \"<id>\", x=\"<setting>\")` (import fi_extremes; it reads FI's file `FI_EXTREMES`); it "
    "draws one line for each value of the other settings, so a panel for one value of another setting passes it as "
    "`where={\"<other setting>\": value}`. Over a map (both axes are settings) say which axis the value is measured along: "
    "`value_on=\"x\"` or `value_on=\"y\"`. Never "
    "pick the largest or smallest over runs or designs yourself, in a figure or in a printed number."
)

_NORMAL = NormalDist()


def _z_two(level: float = LEVEL) -> float:
    return _NORMAL.inv_cdf(1.0 - (1.0 - level) / 2.0)


def z_simultaneous(m: int) -> float:
    """The one-sided normal quantile that holds over ``m`` candidates at once (each at level 0.05 / m): 1 - 0.05 / m."""
    return _NORMAL.inv_cdf(1.0 - ALPHA / max(1, int(m)))


def quantiles(m, numerical=False):
    """``(two-sided, one-sided over m candidates)``: how many of a candidate's errors its interval and its bound reach. One
    error each when the error is itself a bound (``numerical``: no random numbers)."""
    return (1.0, 1.0) if numerical else (_z_two(), z_simultaneous(m))


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


# ---- what the plan declares ------------------------------------------------------------------------------------------

def _zero_one_range(metric):
    """Whether the metric's ``range`` is the physical range 0..1: ``physical`` true and both ends numbers (never bools)."""
    rng = metric.get("range") if isinstance(metric, dict) else None
    if not isinstance(rng, dict) or rng.get("physical") is not True:
        return False
    return _finite(rng.get("min")) and _finite(rng.get("max")) and float(rng["min"]) == 0.0 and float(rng["max"]) == 1.0


def _limits(metric):
    """The ends of the metric's physical ``range`` (``physical: true``) as ``[min, max]``, ``None`` for an end it does not
    give; ``None`` when it has no such range."""
    rng = metric.get("range") if isinstance(metric, dict) else None
    if not isinstance(rng, dict) or rng.get("physical") is not True:
        return None
    ends = [float(rng[k]) if _finite(rng.get(k)) else None for k in ("min", "max")]
    return ends if ends != [None, None] else None


def declared(protocol):
    """The plan's metrics of kind largest or smallest, each ``{"id", "kind", "over", "select_by", "exact"}``, and
    ``"zero_one": True`` when its range is the physical range 0..1 (:func:`_zero_one_range`), and ``limits``, the ends of
    its physical range (:func:`_limits`)."""
    out = []
    metrics = (protocol or {}).get("metrics") if isinstance(protocol, dict) else None
    for m in metrics if isinstance(metrics, list) else []:
        if not isinstance(m, dict) or not str(m.get("id") or "").strip():
            continue
        kind = str(m.get("kind") or "").strip().lower()
        kind = _KIND_WORDS.get(kind, kind)
        if kind not in KINDS:
            continue
        over = m.get("over")
        over = [over] if isinstance(over, str) else over if isinstance(over, list) else []
        select_by = m.get("select_by")
        out.append({"id": str(m["id"]).strip(), "kind": kind,
                    "over": [str(o).strip() for o in over if isinstance(o, str) and o.strip()],
                    "select_by": select_by.strip() if isinstance(select_by, str) and select_by.strip() else None,
                    "exact": m.get("exact") is True, **({"zero_one": True} if _zero_one_range(m) else {}),
                    **({"limits": _limits(m)} if _limits(m) else {})})
    return out


def declared_ids(protocol):
    """The ids of :func:`declared`, as a set."""
    return {d["id"] for d in declared(protocol)}


def reserved_names(protocol):
    """The names a run returns beside a declared extreme that are not results of their own: ``<id>_error``,
    ``<id>_design`` and every ``<id>_design_<part>`` (as prefixes, ``(exact names, prefixes)``), and each ``select_by``."""
    exact, prefixes = set(), set()
    for d in declared(protocol):
        exact.update({d["id"] + ERROR_SUFFIX, d["id"] + DESIGN_SUFFIX})
        prefixes.add(d["id"] + DESIGN_SUFFIX + "_")
        if d["select_by"]:
            exact.add(d["select_by"])
    return exact, prefixes


def is_reserved(name, protocol):
    """Whether ``name`` is one of :func:`reserved_names`."""
    exact, prefixes = reserved_names(protocol)
    return str(name) in exact or any(str(name).startswith(p) for p in prefixes)


def _grid_axes(protocol):
    """The settings the plan varies across runs: the grid's and the search grid's settings with more than one value."""
    out = []
    protocol = protocol if isinstance(protocol, dict) else {}
    block = protocol.get("optimisation") if isinstance(protocol.get("optimisation"), dict) else {}
    for grid in (protocol.get("grid"), block.get("grid")):
        for name, values in (grid.items() if isinstance(grid, dict) else ()):
            if isinstance(values, (list, tuple)) and len(values) > 1 and name not in out:
                out.append(str(name))
    return out


def _in_run_axes(protocol):
    """The settings the plan compares inside each run (``in_each_run``, of the study or of its search)."""
    out = []
    protocol = protocol if isinstance(protocol, dict) else {}
    block = protocol.get("optimisation") if isinstance(protocol.get("optimisation"), dict) else {}
    for inside in (protocol.get("in_each_run"), block.get("in_each_run")):
        for name in (inside if isinstance(inside, dict) else ()):
            if name not in out:
                out.append(str(name))
    return out


def _design_names(protocol):
    block = (protocol or {}).get("optimisation") if isinstance(protocol, dict) else None
    names = []
    for v in (block or {}).get("design_variables") or [] if isinstance(block, dict) else []:
        if isinstance(v, dict) and v.get("name"):
            names.append(str(v["name"]))
    return names


# ---- the record ------------------------------------------------------------------------------------------------------

def _by_trial(metric):
    """``{trial: value}`` of one returned name in one record (the record lists the trial of each value)."""
    if not isinstance(metric, dict):
        return {}
    values = metric.get("values")
    if not isinstance(values, (list, tuple)):
        return {}
    trials = metric.get("trials")
    if not isinstance(trials, (list, tuple)) or len(trials) != len(values):
        trials = list(range(len(values)))
    return {t: v for t, v in zip(trials, values)}


def _cells(summary):
    cells = summary.get("cells") if isinstance(summary, dict) else summary
    return [c for c in cells or [] if isinstance(c, dict) and isinstance(c.get("metrics"), dict)]


def _label(where):
    return ", ".join(f"{a}={v}" for a, v in where.items()) if where else "the one setting"


def _reader_names(protocol, names):
    """The plan's own words for ``names`` (``labels``, else the metric's ``label``), only those that tell them apart."""
    protocol = protocol if isinstance(protocol, dict) else {}
    given = protocol.get("labels") if isinstance(protocol.get("labels"), dict) else {}
    metrics = {str(m.get("id")): m.get("label") for m in protocol.get("metrics") or [] if isinstance(m, dict)}
    said = {n: " ".join(t.split()) for n in names for t in [given.get(n) or metrics.get(n)] if isinstance(t, str) and t.strip()}
    words = [said.get(n, n).casefold() for n in names]
    return {n: t for n, t in said.items() if words.count(t.casefold()) == 1}


def line_name(entry, ident, rest):
    """What a reader is shown for the line of the extreme ``ident`` at the settings ``rest``: the plan's words for it (``labels``
    of its entry in FI's file), then the settings that tell its lines apart: one with the same value wherever the result has
    a value does not."""
    words = entry.get("labels") if isinstance(entry.get("labels"), dict) else {}
    taken = [g.get("where") or {} for g in (entry.get("groups") or {}).values() if g.get("how") is not None]
    told = [a for a, v in rest.items() if any(a not in w or f"{w[a]}" != f"{v}" for w in taken)]
    return words.get(ident, ident) + (f" ({', '.join(f'{words.get(a, a)} = {rest[a]}' for a in told)})" if told else "")


def plain_text(text):
    """``text`` without its formula marks."""
    return str(text).replace("$", "").replace("\\", "")


def _drawable(text):
    """``text``, or its plain words when matplotlib cannot set the formula in it: a plan's label never stops a figure."""
    if "$" not in text:
        return text
    try:
        from matplotlib import mathtext

        mathtext.MathTextParser("path").parse(text)
    except Exception:  # noqa: BLE001 -- not matplotlib's TeX, or no matplotlib
        return plain_text(text)
    return text


def _candidates(cells, spec, axes, never):
    """Every candidate of the records ``cells`` (all carrying ``spec['id']``): ``{"at", "runs", "value", "se",
    "select", "design", "design_from"}``; ``se`` None when its error is not recorded; ``"worked_out": True`` for a
    value the analysis worked out from the setting's runs together."""
    ident, exact = spec["id"], spec["exact"]
    out = []
    for c in cells:
        metrics = c["metrics"]
        values = _by_trial(metrics.get(ident))
        errors = _by_trial(metrics.get(ident + ERROR_SUFFIX))
        chosen = _by_trial(metrics.get(spec["select_by"])) if spec["select_by"] else {}
        parts = sorted(n for n in metrics if n == ident + DESIGN_SUFFIX or str(n).startswith(ident + DESIGN_SUFFIX + "_"))
        part_values = {n: _by_trial(metrics[n]) for n in parts}
        cell = c.get("cell") if isinstance(c.get("cell"), dict) else {}
        at = {a: cell[a] for a in axes if a in cell}
        read = {n: cell[n] for n in never.get("names", ()) if n in cell and n not in never.get("never", ())}
        pools = {}
        order = []
        for t, v in values.items():
            if not _finite(v):
                continue
            record = tuple((n, part_values[n].get(t)) for n in parts if _finite(part_values[n].get(t)))
            key = ("design", record) if record else ("run", t)
            if key not in pools:
                pools[key] = []
                order.append(key)
            e = errors.get(t)
            se = 0.0 if exact else (float(e) if _finite(e) and float(e) > 0 else None)
            s = chosen.get(t)
            pools[key].append((t, float(v), se, float(s) if _finite(s) else None, dict(record)))
        for key in order:
            rows = pools[key]
            n = len(rows)
            ses = [r[2] for r in rows]
            sels = [r[3] for r in rows]
            out.append({
                "at": dict(at), "setting": _label(at), "runs": [r[0] for r in rows],
                **({"record": c["key"]} if isinstance(c.get("key"), str) else {}),
                "value": sum(r[1] for r in rows) / n,
                "se": None if any(x is None for x in ses) else math.sqrt(sum(x * x for x in ses)) / n,
                "select": None if any(x is None for x in sels) else sum(sels) / n,
                "design": {**read, **rows[0][4]},
                **({"design_from": c["design_from"]} if isinstance(c.get("design_from"), dict) else {}),
                **({"worked_out": True} if metrics[ident].get("derived") else {}),
            })
    return out


def _short(c):
    return {"at": c["at"], "setting": c["setting"], "runs": c["runs"], "value": c["value"], "se": c["se"]}


def _runs_at(candidates, value):
    """How many runs of ``candidates`` gave ``value`` (each candidate of a counted result holds runs of one value)."""
    return sum(len(c.get("runs") or []) for c in candidates if c.get("value") == value)


def _gone(missing):
    """What an entry keeps of the runs that gave no value (``missing``, :func:`_missing`): nothing when every run gave one."""
    return ({"missing": [dict(x) for x in missing], "n_missing": sum(len(x.get("runs") or []) for x in missing)}
            if missing else {})


def _count(candidates, kind, select_by, missing=None):
    """The entry of a counted result (``how: count``, see the module docstring) over ``candidates``: the largest (smallest)
    candidate value, or the picked candidate's; how many runs gave it; no error is read. ``missing`` (``[{"at", "runs"}]``,
    :func:`_missing`) are the runs of the same records that gave no value: kept as ``missing`` and ``n_missing`` only when
    there are any, so the words never count only the runs that gave one as every run."""
    pick = max if kind == "largest" else min
    entry = {"kind": kind, "m": len(candidates), "unrecorded": [], "candidates": [dict(c) for c in candidates]}
    gone = _gone(missing)
    if not candidates:
        why = ("none of the %d runs gave a value" % gone["n_missing"]) if gone.get("n_missing") else "no run gave a value"
        return {**entry, "value": None, "low": None, "high": None, "how": None, "why": why,
                "winner": None, "beyond": [], "not_separated": [], **gone}
    top = pick(c["value"] for c in candidates)
    selectable = [c for c in candidates if c["select"] is not None] if select_by else []
    sign = 1.0 if kind == "largest" else -1.0
    w = (max(selectable, key=lambda c: sign * c["select"]) if selectable
         else next(c for c in candidates if c["value"] == top))
    out = {**entry, "value": w["value"], "low": w["value"], "high": w["value"], "bound": w["value"], "how": "count",
           "winner": {k: w[k] for k in ("at", "setting", "runs", "value", "se", "select", "design") if k in w}
           | ({"design_from": w["design_from"]} if "design_from" in w else {}),
           "beyond": [], "not_separated": [], "same_data": False,
           "n_runs": sum(len(c["runs"]) for c in candidates), "n_at_value": _runs_at(candidates, w["value"])}
    out.update(gone)
    if selectable:
        # the candidates whose value is past the pick's: by the record alone, as a count reads no error. Every reader that
        # marks a design found past a pick (the paper's range, FI's figure, draw) reads them here, so a 1 the pick missed is
        # never hidden
        past = sorted((c for c in candidates if c is not w and sign * c["value"] > sign * w["value"]),
                      key=lambda c: -sign * c["value"])
        out.update(select_by=select_by, top=top, n_at_top=_runs_at(candidates, top),
                   picked={"n_runs": len(w["runs"]), "n_at_value": len(w["runs"])}, beyond=[_short(c) for c in past])
    return out


def judge(candidates, kind="largest", select_by=None, exact=False, counted=False, missing=None, limits=None, numerical=False):
    """The rule of the module docstring on one list of candidates: the entry FI reports. ``select_by`` None (or no
    candidate with a selection value) gives the at-least (at-most) rule; ``counted`` (a result 0 or 1 in every run and
    every candidate, :func:`compute`) gives the count, which reads no error, unless a candidate is ``worked_out``; the runs
    ``missing`` that gave no value are kept in the entry; ``numerical``: the errors are bounds, not standard errors (:func:`quantiles`). A bound never lies past ``limits``, the ends of the result's physical range: "at least -2.4" of a length says
    less than what is known of it."""
    if counted and not any(c.get("worked_out") for c in candidates):  # worked out from the runs together: no run to count
        return _count(candidates, kind, select_by, missing)
    sign = 1.0 if kind == "largest" else -1.0
    judged = [c for c in candidates if c["se"] is not None]
    unrecorded = [_short(c) for c in candidates if c["se"] is None]
    m = len(judged)
    entry = {"kind": kind, "m": m, "unrecorded": unrecorded, "candidates": [dict(c) for c in candidates],
             **({"numerical": True} if numerical else {}), **_gone(missing)}
    if len(candidates) == 1 and not judged:  # nothing was picked, so the value is its own; no error, so no interval
        w = candidates[0]
        return {**entry, "m": 1, "unrecorded": [], "value": w["value"], "low": None, "high": None, "how": "no_interval",
                "n_runs": len(w["runs"]),
                "winner": {k: w[k] for k in ("at", "setting", "runs", "value", "se", "select", "design", "design_from") if k in w},
                "beyond": [], "not_separated": [], "same_data": False}
    if not judged:
        why = ("no candidate has a recorded error (`<id>_error`, above 0, or the metric declared exact), so FI cannot say "
               "which is the " + kind) if candidates else "no run gave a value"
        return {**entry, "value": None, "low": None, "high": None, "how": None, "why": why, "winner": None,
                "beyond": [], "not_separated": []}
    two, z = quantiles(m, numerical)
    selectable = [c for c in judged if c["select"] is not None] if select_by else []
    if m == 1 and not unrecorded:  # nothing was picked: the candidate's own value and interval, inside the physical range
        w, (low, high) = judged[0], limits or (None, None)
        half = two * w["se"]
        ends = [w["value"] - half, w["value"] + half]
        if low is not None and ends[0] < low <= w["value"]:
            ends[0] = low
        if high is not None and ends[1] > high >= w["value"]:
            ends[1] = high
        return {**entry, "value": w["value"], "low": ends[0], "high": ends[1], "how": "split",
                "winner": {k: w[k] for k in ("at", "setting", "runs", "value", "se", "select", "design") if k in w}
                | ({"design_from": w["design_from"]} if "design_from" in w else {}),
                "beyond": [], "not_separated": [], "same_data": False, **({"select_by": select_by} if selectable else {})}
    if selectable:
        w = max(selectable, key=lambda c: sign * c["select"])
        half = two * w["se"]
        edge = sign * w["value"] + half
        beyond = [c for c in judged if c is not w and sign * c["value"] - z * c["se"] > edge]
        beyond.sort(key=lambda c: -sign * c["value"])
        return {**entry, "value": w["value"], "low": w["value"] - half, "high": w["value"] + half, "how": "split",
                "winner": {k: w[k] for k in ("at", "setting", "runs", "value", "se", "select", "design")
                           if k in w} | ({"design_from": w["design_from"]} if "design_from" in w else {}),
                "beyond": [_short(c) for c in beyond], "not_separated": [],
                "same_data": False, "select_by": select_by}
    p = max(judged, key=lambda c: sign * c["value"] - z * c["se"])
    bound = p["value"] - sign * z * p["se"]
    if numerical:  # the largest measured is the point (nothing drew it by chance); the bound is still the best one of all
        p = max(judged, key=lambda c: (sign * c["value"], -c["se"]))
    near = [c for c in judged if c is not p and sign * c["value"] + z * c["se"] >= sign * bound]
    end = (limits or [None, None])[0 if sign > 0 else 1]
    if end is not None and sign * bound < sign * end <= sign * p["value"]:
        bound = end
    out = {**entry, "value": p["value"], "how": "at_least" if sign > 0 else "at_most",
           "low": bound if sign > 0 else None, "high": bound if sign < 0 else None, "bound": bound,
           "winner": {k: p[k] for k in ("at", "setting", "runs", "value", "se", "design") if k in p}
           | ({"design_from": p["design_from"]} if "design_from" in p else {}),
           "beyond": [], "not_separated": [_short(c) for c in near], "same_data": m > 1}
    if select_by:
        out["why_not_split"] = f"no candidate returned `{select_by}`, so the pick and the value come from the same data"
    return out


def runs_words(candidate):
    """A candidate's runs in words: "run 1", "runs 0, 2"."""
    runs = candidate.get("runs") or []
    return ("run " if len(runs) == 1 else "runs ") + ", ".join(str(r) for r in runs)


def place(candidate):
    """Where a candidate is, in words: its settings and its runs."""
    return f"{candidate.get('setting') or 'the one setting'} ({runs_words(candidate)})"


#: How many of the higher candidates :func:`higher_words` names; the rest are counted.
HIGHER_NAMED = 4


def higher_words(entry, number=None, where=None):
    """The candidates whose confirmed value lies past a split pick's interval (``beyond``), in one phrase every reader
    prints beside the pick: "higher, among the designs found: 1.42 at temperature=350, run 0" ("lower" for a smallest); ``""``
    when there are none. ``number`` formats a value (four significant figures by default); ``where`` says where a candidate
    is (its settings and runs by default). Without it the pick would read as the best design the study found."""
    found = entry.get("beyond") or []
    if not found:
        return ""
    number = number or (lambda x: f"{x:.4g}")
    where = where or (lambda c: f"{c.get('setting') or 'the one setting'}, {runs_words(c)}")
    shown = ", ".join(f"{number(c['value'])} at {where(c)}" for c in found[:HIGHER_NAMED])
    more = f", and {len(found) - HIGHER_NAMED} more" if len(found) > HIGHER_NAMED else ""
    return f"{'higher' if entry.get('kind', 'largest') == 'largest' else 'lower'}, among the designs found: {shown}{more}"


def _check_where(entry, metric, where):
    """Raise KeyError when ``where`` names a setting the groups of ``entry`` are not told apart by, a value no group
    has, or values no one group has together: a panel drawn from it would hold every line, or none, without saying why."""
    by = list(entry.get("by") or [])
    groups = [g.get("where") or {} for g in (entry.get("groups") or {}).values()]
    if not groups:
        # no record holds the result yet (the file a test gets before the run): nothing tells a wrong value from a right
        # one, and the panel is empty with or without where (FI's empty-panel check judges it after a run)
        return
    for name, value in where.items():
        if name not in by:
            raise KeyError(f"`{metric}` in FI's file of declared extremes is not split by `{name}`; "
                           f"its values are split by: {', '.join(by) or 'no setting'}")
        held = list(dict.fromkeys(str(g[name]) for g in groups if name in g))
        if not any(name in g and _same(g[name], value) for g in groups):
            raise KeyError(f"`{metric}` in FI's file of declared extremes has no value at {name}={value!r}; "
                           f"it holds {name} = {', '.join(held)}")
    if not any(all(n in g and _same(g[n], v) for n, v in where.items()) for g in groups):
        # each value is held, but by different groups: a panel drawn from it would be empty
        held = list(dict.fromkeys(_label({n: g[n] for n in where}) for g in groups if all(n in g for n in where)))
        raise KeyError(f"`{metric}` in FI's file of declared extremes has no value at {_label(where)}; it holds "
                       f"{'; '.join(held[:12]) or 'none of these settings together'}{' ...' if len(held) > 12 else ''}")


def higher_points(points):
    """The higher (lower) candidates of :func:`higher_words` along a figure's x: ``[(x, value)]`` from ``[(x, entry)]``."""
    return [(x, c["value"]) for x, g in points for c in g.get("beyond") or [] if _finite(c.get("value"))]


#: The legend label of the marks :func:`draw` and FI's own figure put at the higher candidates.
HIGHER_LABEL = "higher, among the designs found"


#: The significant figures the candidate an "at least" value comes from is printed at, as the value itself
#: (:func:`point_words`).
POINT_DIGITS = 4


def _sig(x, digits=4):
    """``x`` to ``digits`` significant figures, trailing zeros kept, as the paper prints a value (``paper_values.sig``)."""
    x = float(x)
    if x == 0:
        return "0"
    exp = math.floor(math.log10(abs(x)))
    if exp >= 6 or exp < -4:
        return f"{x:.{digits - 1}e}"
    rounded = float(f"{x:.{digits - 1}e}")  # 0.99996 rounds up to 1: the exponent is that of the rounded number
    place = math.floor(math.log10(abs(rounded))) - (digits - 1)
    text = f"{round(x, -place):.{max(0, -place)}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def _setting_words(at):
    return ", ".join(f"{a} = {v}" for a, v in at.items())


def _how_many(k, m):
    return "both candidates" if k == m == 2 else f"all {m} candidates" if k == m else f"{k} of the {m} candidates"


def point_words(entry, number=None, where=None, design=None, leads=False):
    """The candidate an "at least" ("at most") value over candidates at two or more settings comes from, in one phrase every
    reader prints beside the value: "from the candidate at temperature = 350, material = B, which gives 1.420; 2 of the 4
    candidates are not shown to fall below 1.380". The place is the candidate's settings along every setting whose values
    differ among the judged candidates; ``""`` when they all ran at one setting (no place to name; its runs are never
    listed), for a split pick, one candidate or no value. When a candidate at another place prints the same number,
    naming one place would mislead, so none is named: "all 4 candidates give 1.000 to four significant figures". The
    candidates whose own bound reaches the value (``not_separated``, and the one it comes from) are counted against it.
    ``number(x, digits)`` formats a value (:func:`_sig` by default); ``where`` says a ``{setting: value}`` in words;
    ``design(winner)`` the design the candidate ran at, in a few words (``""`` for none). ``leads``: the text beside it
    already leads with the candidate's own value, so only the place is said ("at temperature = 350", or
    "2 of the 4 candidates give it")."""
    if entry.get("how") not in ("at_least", "at_most") or int(entry.get("m") or 0) < 2:
        return ""
    w = entry.get("winner") or {}
    if not _finite(entry.get("value")) or not w:
        return ""
    number = number or _sig
    where = where or _setting_words
    judged = [c for c in entry.get("candidates") or [] if c.get("se") is not None]
    point = w.get("at") or {}
    axes = [a for a in dict.fromkeys(a for c in judged for a in (c.get("at") or {}))
            if any(a not in (c.get("at") or {}) or a not in point or not _same(c["at"][a], point[a]) for c in judged)]
    at = {a: point[a] for a in axes if a in point}
    if not at:  # every candidate ran at one setting: the value's own setting is the place
        return ""
    shown = number(entry["value"], POINT_DIGITS)
    near = len(entry.get("not_separated") or [])
    tail = (f"; {_how_many(near + 1, len(judged))} are not shown to "
            f"{'fall below' if entry.get('kind', 'largest') == 'largest' else 'rise above'} "
            f"{number(outward(entry['bound'], POINT_DIGITS, entry.get('how')), POINT_DIGITS)}"
            if near and _finite(entry.get("bound")) else "")
    # only a candidate at another place can be mistaken for the one named: one at the same settings is at that place too
    elsewhere = [c for c in judged if _finite(c.get("value"))
                 and not all(a in (c.get("at") or {}) and _same(c["at"][a], v) for a, v in at.items())]
    if any(number(c["value"], POINT_DIGITS) == shown for c in elsewhere):
        alike = sum(1 for c in judged if _finite(c.get("value")) and number(c["value"], POINT_DIGITS) == shown)
        if leads:
            return f"{_how_many(alike, len(judged))} give it"
        return f"{_how_many(alike, len(judged))} give {shown} to four significant figures" + tail
    own = design(w) if design else ""
    place_said = f"at {where(at)}" + (f" ({own})" if own else "")
    return place_said if leads else f"from the candidate {place_said}, which gives {shown}" + tail


def unrecorded_words(entry):
    """The candidates left out of the judging because their error is not recorded, in words ("2 of 3 candidates had no
    recorded error above 0 and were not judged"); ``""`` when there are none. Said wherever FI's value is, so "one candidate" or a
    split pick never reads as the study's whole choice: a candidate left out may hold the best selection value."""
    n = len(entry.get("unrecorded") or [])
    if not n:
        return ""
    total = n + int(entry.get("m") or 0)
    return f"{n} of {total} candidates had no recorded error above 0 and were not judged"


def zero_one_text(x):
    """A value of a counted result as printed: "0" or "1"."""
    return f"{float(x):g}" if _finite(x) else "?"


def no_interval_words(*entries):
    """What a value with no interval is (``how: no_interval``), the one text every reader prints beside it: "no interval: no
    error above 0 is recorded for it", then, when they hold, "; the mean of its 3 runs" and "; 4 of the 5 runs gave no value".
    With several ``entries`` (the values of a table or a range) the same of all of them."""
    runs = [0 if any(c.get("worked_out") for c in e.get("candidates") or []) else int(e.get("n_runs") or 0) for e in entries]
    mean = ("" if max(runs, default=0) < 2 else f"; the mean of its {runs[0]} runs" if len(runs) == 1 else
            "; where one design ran more than once, the mean of its runs")
    return NO_INTERVAL + mean + _missing_said({k: sum(int(e.get(k) or 0) for e in entries) for k in ("n_missing", "n_runs")})


def _missing_said(entry, whose=""):
    """The runs of a counted result, or behind a value with no interval, that gave no value, "; 1 of the 3 runs gave no value" (``whose`` "the group's"); ``""``
    when every run gave one."""
    gone = int(entry.get("n_missing") or 0)
    if not gone:
        return ""
    total = gone + int(entry.get("n_runs") or 0)
    return f"; {gone} of {whose or 'the'} {total} runs gave no value"


def _runs_said(value, k, n, whose=""):
    """``k`` of ``n`` runs gave ``value`` (0 or 1) and the rest the other: "0 in all 40 runs", "1 in 3 of the 40 runs, 0
    in the other 37"; ``whose`` "its" or "the group's"."""
    v, other = zero_one_text(value), zero_one_text(1.0 - float(value))
    if k == n:
        if n == 1:
            return f"{v} in {whose or 'the'} one run"
        return f"{v} in all {n} of {whose} runs" if whose else f"{v} in all {n} runs"
    return f"{v} in {k} of {whose or 'the'} {n} runs, {other} in the other {n - k}"


def _candidates_said(m):
    return "one candidate" if m == 1 else f"{m} candidates"


def count_words(entry):
    """What a counted result's value is (``how: count``), the one text every reader prints beside it: how many runs gave
    it, "0 in all 40 runs, 12 candidates"; beside a split pick the picked candidate's runs and the group's count, so a
    1 elsewhere in the group is never hidden: "the candidate picked on `pick_score`: 0 in all 2 of its runs; 1 in 2 of the
    group's 8 runs, 0 in the other 6 (3 candidates)", then the candidates that returned no selection value
    (:func:`unselected_words`) when there are any. ``""`` for any other entry."""
    if entry.get("how") != "count" or not _finite(entry.get("value")):
        return ""
    m = int(entry.get("m") or 0)
    n, k = int(entry.get("n_runs") or 0), int(entry.get("n_at_value") or 0)
    if not counted_pick(entry):  # no pick, or one candidate: nothing was picked from several
        return f"{_runs_said(entry['value'], k, n)}, {_candidates_said(m)}" + _missing_said(entry)
    picked = entry["picked"]
    own = _runs_said(entry["value"], int(picked.get("n_at_value") or 0), int(picked.get("n_runs") or 0), "its")
    group = _runs_said(entry.get("top", entry["value"]), int(entry.get("n_at_top") or 0), n, "the group's")
    left = unselected_words(entry)
    return (f"the candidate picked on `{entry.get('select_by')}`: {own}; {group} ({_candidates_said(m)})"
            + (f"; {left}" if left else "") + _missing_said(entry, "the group's"))


def counted_pick(entry):
    """Whether a counted result's value (``how: count``) is one candidate picked on ``select_by`` from two or more, as a
    split pick of several is (:func:`pick_words`); its own words say the pick (:func:`count_words`)."""
    return entry.get("how") == "count" and isinstance(entry.get("picked"), dict) and int(entry.get("m") or 0) >= 2


def unselected_words(entry):
    """The judged candidates of a split pick that returned no selection value (``select_by``), so could not be picked:
    "1 of the 4 judged candidates returned no selection value"; for a counted pick (:func:`counted_pick`), which reads no
    error and so counts every candidate in m, "1 of the 3 candidates returned no selection value". ``""`` when there are
    none, or for any other entry (and for an entry that lists no candidates)."""
    m = int(entry.get("m") or 0)
    if entry.get("how") == "count" and isinstance(entry.get("picked"), dict):
        n = sum(1 for c in entry.get("candidates") or [] if c.get("select") is None)
        return f"{n} of the {m} candidates returned no selection value" if n else ""
    if entry.get("how") != "split" or m < 2:  # one candidate is not picked, so it needs no selection value
        return ""
    n = sum(1 for c in entry.get("candidates") or [] if c.get("se") is not None and c.get("select") is None)
    return f"{n} of the {m} judged candidates returned no selection value" if n else ""


def pick_words(entry):
    """What a split pick of two or more candidates is, in the words every reader prints beside it: "the candidate picked on
    a separate sample, one of 4 candidates" (then "; " and :func:`unselected_words` when there are any); ``""`` for one
    candidate, a bound or no value. ``m`` counts the judged candidates, those with a recorded error; when some candidates
    were left out for no recorded error the words say "one of m judged candidates", so the count of all candidates that
    :func:`unrecorded_words` gives beside it never reads as the same group. Without it a picked candidate's value, read with
    a mean's key, reads as the mean over the candidates."""
    head = _picked_from(entry)
    if not head:
        return ""
    left = unselected_words(entry)
    return head + (f"; {left}" if left else "")


def _picked_from(entry):
    """The first part of :func:`pick_words`, "the candidate picked on a separate sample, one of 4 candidates", with no
    count of the candidates that returned no selection value; ``""`` where :func:`pick_words` is."""
    m = int(entry.get("m") or 0)
    if entry.get("how") != "split" or m < 2:
        return ""
    judged = "judged " if entry.get("unrecorded") else ""
    return f"the candidate picked on a separate sample, one of {m} {judged}candidates"


def says(entry, ident="", digits=4):
    """One plain sentence of an entry (for the statistics, RESULT_JSON, the figure and the paper's notes). A split pick of
    two or more candidates is said in :func:`pick_words`' words, with the place of the picked candidate after its count:
    "the candidate picked on a separate sample, one of 4 candidates, at temperature=300 (run 2); 1 of the 4 judged
    candidates returned no selection value"."""
    def f(x):
        return f"{x:.{digits}g}" if _finite(x) else "?"
    name = f"`{ident}` " if ident else ""
    if entry.get("how") is None:
        return f"{name}has no value: {entry.get('why') or 'no candidate'}"
    if entry["how"] == "count":
        return f"{name}{zero_one_text(entry['value'])} ({count_words(entry)})"
    if entry["how"] == "no_interval":
        return f"{name}{f(entry['value'])} ({no_interval_words(entry)}): one candidate, no selection, at {place(entry['winner'])}"
    if entry["how"] == "split":
        head = _picked_from(entry) or ("one candidate, no selection" if int(entry.get("m") or 0) == 1
                                       else "the candidate picked on a separate sample")
        spread = "within its numerical error" if entry.get("numerical") else "95% interval"
        text = (f"{name}{f(entry['value'])} ({spread} {f(entry['low'])} to {f(entry['high'])}): {head}, at "
                f"{place(entry['winner'])}")
        if unselected_words(entry):
            text += "; " + unselected_words(entry)
        if higher_words(entry):
            text += "; " + higher_words(entry, f)
        if unrecorded_words(entry):
            text += "; " + unrecorded_words(entry)
        return text
    bound = entry.get("bound")
    shown = f(outward(bound, digits, entry["how"])) if _finite(bound) else f(bound)
    bound_word = "at least" if entry["how"] == "at_least" else "at most"
    if entry["m"] == 1:
        how = "one candidate judged, no selection" if entry.get("unrecorded") else "one candidate, no selection"
    else:
        said = point_words(entry)
        if said:  # its bound as the words beside it print it
            shown = _sig(outward(bound, POINT_DIGITS, entry["how"]), POINT_DIGITS) if _finite(bound) else f(bound)
        how = (f"the {entry['kind']} of {entry['m']} candidates judged together; {said}; the candidate it comes from was "
               "picked on the same data" if said else
               f"the {entry['kind']} of {entry['m']} candidates judged together; its point {f(entry['value'])} was picked "
               "on the same data" + (f", not separated from {len(entry['not_separated'])} other(s)"
                                     if entry.get("not_separated") else ""))
    if unrecorded_words(entry):
        how += "; " + unrecorded_words(entry)
    return f"{name}{bound_word} {shown} ({how})"


def compute(summary, protocol):
    """FI's value of every declared largest or smallest of ``protocol`` from ``summary`` (a ``raw/trials.json`` record,
    or its list of cells): ``{id: {"kind", "over", "by", "notes", "groups": {key: entry}}}``. ``by`` is the settings
    that tell the groups apart; each entry holds ``where`` (their values), ``value``, ``low``, ``high``, ``how``
    (``split`` / ``at_least`` / ``at_most`` / ``count`` / ``no_interval``, or None with ``why``), ``m``, ``winner``, ``beyond`` (the
    candidates past the split winner, or past a counted pick), ``not_separated``, ``unrecorded`` and every candidate; a
    ``count`` also ``n_runs`` and ``n_at_value`` (the runs that gave a value, and those at its value), with ``select_by``
    ``top``, ``n_at_top`` and ``picked``; every entry ``missing`` / ``n_missing`` when some runs gave no value. The metric entry
    holds ``counted`` (True) only for a counted result. Pure."""
    cells = _cells(summary)
    never = {"names": _design_names(protocol),
             "never": {str(n) for n in ((summary or {}).get("never_read") or [] if isinstance(summary, dict) else [])}}
    grid, inside = _grid_axes(protocol), _in_run_axes(protocol)
    out = {}
    for spec in declared(protocol):
        ident = spec["id"]
        records = [c for c in cells if ident in c["metrics"]]
        levels = [str(k) for c in records for k in (c.get("level") or {}) if isinstance(c.get("level"), dict)]
        axes = [a for a in dict.fromkeys(grid + inside + levels)
                if any(isinstance(c.get("cell"), dict) and a in c["cell"] for c in records)]
        over = [a for a in spec["over"] if a in axes]
        notes = [f"`{n}` in the `over` of `{ident}` is not a setting its records vary, so it changes nothing"
                 for n in spec["over"] if n not in axes and n not in ALWAYS]
        by = [a for a in axes if a not in over]
        groups = {}
        members = {}
        for c in records:
            cell = c.get("cell") if isinstance(c.get("cell"), dict) else {}
            where = {a: cell.get(a) for a in by if a in cell}
            key = _label(where)
            members.setdefault(key, (where, []))[1].append(c)
        found = {key: (where, _candidates(group, spec, axes, never)) for key, (where, group) in members.items()}
        numerical = bool(records) and all(c.get(NO_RANDOM) is True for c in records)
        # the runs alone say whether the result is a count: a value the analysis worked out for another setting is no run
        counted = bool(spec.get("zero_one")) and _all_zero_one(
            [c for c in records if not c["metrics"][ident].get("derived")], ident,
            [c for _w, cs in found.values() for c in cs if not c.get("worked_out")])
        for key, (where, candidates) in found.items():
            entry = judge(candidates, spec["kind"], spec["select_by"], spec["exact"], counted,
                          _missing(members[key][1], ident, axes), spec.get("limits"), numerical)
            groups[key] = {"where": where, **entry}
        out[ident] = {"kind": spec["kind"], "over": spec["over"], "select_by": spec["select_by"],
                      "exact": spec["exact"], **({"counted": True} if counted else {}),
                      **({"numerical": True} if numerical else {}),
                      **({"limits": spec["limits"]} if spec.get("limits") else {}), "by": by, "axes": axes,
                      "notes": notes, "groups": groups,
                      **({"labels": names} if (names := _reader_names(protocol, [ident, *by])) else {})}
    return out


def _missing(records, ident, axes):
    """The runs of ``records`` whose value of ``ident`` is not a finite number (a run that returned none, or NaN): ``[{"at",
    "runs"}]``, one per record that has any. A run that failed before returning anything is not in the record's values and
    is not counted here."""
    out = []
    for c in records:
        gone = [t for t, v in _by_trial(c["metrics"].get(ident)).items() if not _finite(v)]
        if gone:
            cell = c.get("cell") if isinstance(c.get("cell"), dict) else {}
            out.append({"at": {a: cell[a] for a in axes if a in cell}, "runs": gone})
    return out


def _all_zero_one(records, ident, candidates):
    """Whether FI's record says the result is 0 or 1 at every design: every finite value of ``ident`` in ``records`` and
    every candidate's own value (runs pooled by design record) is exactly 0.0 or 1.0 (and there is at least one)."""
    values = [float(v) for c in records for v in _by_trial(c["metrics"].get(ident)).values() if _finite(v)]
    return (bool(values) and bool(candidates) and all(v in (0.0, 1.0) for v in values)
            and all(c["value"] in (0.0, 1.0) for c in candidates))


def union(metric_entry, keys=None):
    """One entry over the candidates of several groups of one metric (``metric_entry``: one value of :func:`compute`),
    every group when ``keys`` is None: always the at-least (at-most) rule, m counted again over all of them (a counted
    result: the count over all of them)."""
    groups = metric_entry.get("groups") or {}
    chosen = [groups[k] for k in (groups if keys is None else keys) if k in groups]
    pooled = [c for g in chosen for c in g.get("candidates") or []]
    entry = judge(pooled, metric_entry.get("kind") or "largest", None, metric_entry.get("exact", False),
                  metric_entry.get("counted") is True, [x for g in chosen for x in g.get("missing") or []],
                  metric_entry.get("limits"), metric_entry.get("numerical") is True)
    return {"where": {}, "groups": len(chosen), **entry}


def within(metric_entry, keys, fixed, select=True):
    """One entry over the candidates of the groups ``keys`` that ran at the settings ``fixed`` (``{setting: value}``, settings
    in ``over``: "the largest at one method" is the largest of that method's candidates, never a mean of its runs). Inside
    one group (and ``select``) the plan's ``select_by`` still picks; otherwise it is the at-least (at-most) rule, as
    :func:`union`."""
    groups = metric_entry.get("groups") or {}
    chosen = [groups[k] for k in keys if k in groups]
    pooled = [c for g in chosen for c in g.get("candidates") or []
              if all(a in (c.get("at") or {}) and _same(c["at"][a], v) for a, v in fixed.items())]
    gone = [x for g in chosen for x in g.get("missing") or []
            if all(a in (x.get("at") or {}) and _same(x["at"][a], v) for a, v in fixed.items())]
    select_by = metric_entry.get("select_by") if select and len(chosen) == 1 else None
    entry = judge(pooled, metric_entry.get("kind") or "largest", select_by, metric_entry.get("exact", False),
                  metric_entry.get("counted") is True, gone, metric_entry.get("limits"), metric_entry.get("numerical") is True)
    return {"where": dict(chosen[0].get("where") or {}) if len(chosen) == 1 else {}, "groups": len(chosen), **entry}


def matching(metric_entry, picks):
    """The keys of the groups whose ``where`` agrees with ``picks`` (``{setting: value}``; a setting not named, or not a
    setting that tells groups apart, matches every group)."""
    out = []
    for key, g in (metric_entry.get("groups") or {}).items():
        where = g.get("where") or {}
        if all(a not in where or _same(where[a], v) for a, v in picks.items()):
            out.append(key)
    return out


def _same(a, b):
    if _finite(a) and _finite(b):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=0.0)
    return str(a) == str(b)


# ---- the file --------------------------------------------------------------------------------------------------------

def document(summary, protocol):
    """What :func:`write` writes: ``{"schema", "metrics": compute(...)}``."""
    return {"schema": SCHEMA, "metrics": compute(summary, protocol)}


def write(summary_path, protocol, out_path=None):
    """Write FI's values of the declared extremes of ``protocol``, from the record at ``summary_path``, to ``out_path``
    (``extremes.json`` beside the record by default); returns the path written, or None when the plan declares none or
    the record cannot be read (an older file there is then removed, so the analysis never reads a stale one)."""
    summary_path = Path(summary_path)
    target = Path(out_path) if out_path is not None else summary_path.with_name(FILE_NAME)
    summary = None
    if declared(protocol):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = None
    if summary is None:
        try:
            target.unlink()
        except OSError:
            pass
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(document(summary, protocol), indent=1, allow_nan=False, default=str), encoding="utf-8")
    os.replace(tmp, target)
    return target


def provide(env, root, summary_path, protocol):
    """Before an analysis runs in ``root``: FI's file of the declared extremes of ``protocol`` written from the record at
    ``summary_path`` (:func:`write`, beside it) and this file beside the study's code (``root/code``,
    :func:`ensure_helper`). ``env``, the analysis's environment, is changed in place and returned: :data:`ENV` names the file,
    relative to ``root`` (absolute for a record kept outside it). When the plan declares none or the record cannot be read
    an older file is removed and so is an :data:`ENV` that ``env`` already held (from another run, or the shell FI was
    started in): the analysis never reads a file that is not its own. Every run of an analysis FI makes (a measurement's,
    a search's, a rerun's, a gate's) gets the file this one way."""
    env.pop(ENV, None)
    written = write(summary_path, protocol)
    if written is None:
        return env
    ensure_helper(Path(root) / "code", protocol)
    try:
        env[ENV] = Path(written).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        env[ENV] = str(Path(written).resolve())
    return env


def helper_text():
    """The text of this file, as FI copies it beside the study's code (:data:`HELPER_FILE`)."""
    return Path(__file__).read_text(encoding="utf-8")


def ensure_helper(code_dir, protocol):
    """Write :data:`HELPER_FILE` into ``code_dir`` when the plan declares a largest or smallest and the file there is not
    this one; returns whether it was written. The analysis imports it to draw FI's value (:func:`draw`)."""
    if not declared(protocol):
        return False
    path = Path(code_dir) / HELPER_FILE
    text = helper_text()
    try:
        if path.read_text(encoding="utf-8").replace("\r\n", "\n") == text.replace("\r\n", "\n"):
            return False
    except (OSError, UnicodeDecodeError):
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def is_helper(text):
    """Whether ``text`` is this file as FI writes it (a study's own module of the same name is not)."""
    try:
        return str(text).replace("\r\n", "\n") == helper_text().replace("\r\n", "\n")
    except OSError:
        return False


def read(path=None):
    """The file :func:`write` wrote (``path``, else the one ``FI_EXTREMES`` names); ``{}`` without one."""
    path = path or os.environ.get(ENV)
    if not path:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data.get("metrics") if isinstance(data, dict) and isinstance(data.get("metrics"), dict) else {}


#: How far (as a share of the bound) a bound may lie past its nearest rounding and still be printed at it: float round-off
#: of a sum or a difference (a few units in the last place, about 2e-16 each), never a real shortfall of the bound.
ROUND_OFF = Decimal("1e-14")


def outward(x, digits=POINT_DIGITS, how=None, scale=1.0):
    """``x * scale`` rounded to ``digits`` significant figures so that a printed one-sided bound never claims more than the
    bound: an "at least" (``how: at_least``) toward minus infinity, an "at most" (``at_most``) toward plus infinity, in
    decimal (a float floor would print 0.3 as 0.2999). A bound within float round-off of its nearest rounding (1e-14 of it,
    :data:`ROUND_OFF`: 0.8999999999999984 is 0.9) keeps it. Any other ``how`` (a point, a two-sided interval) is the
    nearest. Returns a float that prints at ``digits`` figures exactly; ``x * scale`` itself when its rounding leaves the
    floats (the largest float rounded up), so the reader prints it as before."""
    d = Decimal(repr(float(x))) * Decimal(repr(float(scale))) if scale != 1.0 else Decimal(repr(float(x)))
    v = float(d)
    if v == 0 or not math.isfinite(v):
        return v
    near = float(f"{v:.{digits - 1}e}")
    if how not in ("at_least", "at_most"):
        return near if math.isfinite(near) else v
    if math.isfinite(near) and (abs(Decimal(repr(near)) - d) <= ROUND_OFF * abs(d)
                                or (how == "at_least" and near <= v) or (how == "at_most" and near >= v)):
        return near
    mode = ROUND_FLOOR if how == "at_least" else ROUND_CEILING
    exp = d.adjusted()
    q = d.quantize(Decimal(1).scaleb(exp - (digits - 1)), rounding=mode)
    if q != 0 and q.adjusted() != exp:  # 0.99996 up is 1.000: the place is that of the rounded number
        q = d.quantize(Decimal(1).scaleb(q.adjusted() - (digits - 1)), rounding=mode)
    return float(q) if math.isfinite(float(q)) else v


def bound_text(how, bound, number=None, digits=POINT_DIGITS, scale=1.0):
    """The one text of a one-sided bound every reader prints: "at least 0.7321" / "at most 1.020", rounded outward
    (:func:`outward`); ``number(x, digits)`` is the reader's own style of a number (:func:`_sig` by default)."""
    number = number or _sig
    word = "at least" if how == "at_least" else "at most"
    return f"{word} {number(outward(bound, digits, how, scale), digits)}"


# ---- drawing ---------------------------------------------------------------------------------------------------------

def series(metric_entry, x, where=None):
    """The points of FI's value of one metric along the setting ``x``: ``{label of the other settings: [(x, entry)]}``,
    each list in the order of ``x``. Groups without a value are left out. With ``where`` (``{setting: value}``), only the
    groups that hold each named setting at that value (a group without the setting is not at the value), labelled as
    without it."""
    out = {}
    for g in (metric_entry.get("groups") or {}).values():
        at = g.get("where") or {}
        if x not in at or g.get("how") is None:
            continue
        if where and not all(a in at and _same(at[a], v) for a, v in where.items()):
            continue
        rest = {a: v for a, v in at.items() if a != x}
        out.setdefault(_label(rest) if rest else "", []).append((at[x], g))
    for points in out.values():
        try:
            points.sort(key=lambda p: (float(p[0]) if _finite(p[0]) else math.inf, str(p[0])))
        except TypeError:
            pass
    return out


#: After the name of the points drawn beside a line of bounds: values with no interval (:func:`on_one_line`).
NO_INTERVAL_SIDE = " (no interval)"


def on_one_line(points):
    """``(line, beside)``: the points of one line, and those drawn beside it as points of their own. Among bounds ("at
    least") a value with no interval is no point of the line, whose mark and name would say of it what FI does not know."""
    if any(g["how"] in ("at_least", "at_most") for _x, g in points):
        return [p for p in points if p[1]["how"] != "no_interval"], [p for p in points if p[1]["how"] == "no_interval"]
    return points, []


def _axes(settings, values, flat):
    """The two lists in matplotlib's order: the setting along the horizontal axis, or the value there when ``flat``."""
    return (values, settings) if flat else (settings, values)


def _holds_a_map(ax):
    """Whether ``ax`` already shows a map (an image, a mesh, filled contours): both of its axes are settings."""
    return bool(getattr(ax, "images", None)) or any(
        type(c).__name__ in ("QuadMesh", "PolyQuadMesh", "PolyCollection", "QuadContourSet", "TriContourSet")
        and getattr(c, "get_array", lambda: None)() is not None for c in getattr(ax, "collections", None) or [])


def _told_apart(ax, metric, name, full, call):
    """The name to draw a line of ``metric`` under on ``ax``, and what to call with the drawn artist: ``name``, or
    ``full`` (with the settings the call fixed) when an earlier ``call`` drew another line of ``metric`` there; the
    earlier lines then take their full names too, so each line of one panel says what tells it from the others."""
    before = ax.__dict__.setdefault("_fi_extreme_names", {}).setdefault(metric, [])
    alike = [b for b in before if b[3] is not call and b[0] != full]
    for whole, artist, end, _call in alike:
        if hasattr(artist, "set_label"):
            artist.set_label(whole + end)
    return (full if alike else name), lambda artist, end="": before.append((full, artist, end, call))


def _named_beside(ax, metric, flat):
    """Whether another panel that shares the axis a value is drawn along (``sharey=True``) shows its numbers and holds
    ``metric`` too: that panel names it, and a name here stood over the neighbour's data. A panel of another result, or the
    only one drawn, keeps its name."""
    def numbers(a):
        return (a.xaxis if flat else a.yaxis).get_tick_params().get("labelbottom" if flat else "labelleft", True)
    try:
        shared = (ax.get_shared_x_axes() if flat else ax.get_shared_y_axes()).get_siblings(ax)
        return not numbers(ax) and any(
            numbers(a) and set(a.__dict__.get("_fi_extreme_names", {})) == {metric} for a in shared if a is not ax)
    except Exception:  # noqa: BLE001 -- an axes of another kind, or an older matplotlib: it takes its name
        return False


def _said_by_axis(ax, metric, words, flat):
    """Whether the lines of ``metric`` drawn now on ``ax`` need no word of the result itself: they are the first lines with a
    name there, so the axis says what they show (its label is set when it has none yet) and each line only what tells it from
    the others. Lines of another result drawn there before then take their full names (one axis cannot say two)."""
    for other, before in ax.__dict__.get("_fi_extreme_names", {}).items():
        for whole, artist, end, _call in before if other != metric else ():
            if hasattr(artist, "set_label"):
                artist.set_label(whole + end)
    label = getattr(ax, "get_xlabel" if flat else "get_ylabel", None)
    if label is None:
        return False
    name, set_label = _drawable(words.get(metric, metric)), ax.set_xlabel if flat else ax.set_ylabel
    if ax.get_legend_handles_labels()[1]:
        if label() and label() == ax.__dict__.get("_fi_axis_name") != name:
            set_label("")  # the name set here was the first result's alone
        return False
    if not label() and not _named_beside(ax, metric, flat):
        ax.__dict__["_fi_axis_name"] = name
        set_label(name)
    return True


def draw(ax, metric, x, path=None, where=None, value_on=None, **style):
    """Draw FI's value of the declared extreme ``metric`` along the setting ``x`` on the matplotlib axes ``ax``, from
    FI's file (``path``, else ``FI_EXTREMES``): a value picked on a separate sample with its 95% interval; an "at least"
    as its bound, drawn as an upward triangle (a downward one for "at most"); a counted result (0 or 1 in every run) and a
    value with no recorded error as plain points, beside the line when it is one of bounds. One line for each value of the other settings; ``where`` (``{setting: value}``) keeps only the lines
    at those values (a panel for one value of another setting), and a setting, value or combination of values the
    file does not hold raises KeyError naming what it holds. Each line is named by :func:`line_name`
    without the settings ``where`` fixes (they are the panel's), unless two calls draw on one axes, and several lines of one
    result alone on their axes only by what tells them apart (:func:`_said_by_axis`); a ``label`` given is used in place of the result's own words. The value goes on the vertical axis and the setting on the
    horizontal one; ``value_on="x"`` turns them round (a threshold over a map whose horizontal axis is what it is measured in).
    On an axes that holds a map both are settings, so ``value_on`` (``"x"`` or ``"y"``) must be given there. Each line is tagged ``fi_extreme:<metric>``. Returns the
    lines drawn."""
    entry = read(path).get(metric)
    if not entry:
        raise KeyError(f"FI's file of declared extremes has no `{metric}` (is it declared largest or smallest?)")
    if where:
        _check_where(entry, metric, where)
    if value_on not in (None, "x", "y"):
        raise ValueError(f"value_on is 'x' or 'y' (the axis `{metric}` is measured along), not {value_on!r}")
    if value_on is None and _holds_a_map(ax):
        raise ValueError(f"these axes hold a map, so say which of them `{metric}` is measured along: "
                         f"draw(ax, {metric!r}, x={x!r}, value_on='x') when it is the horizontal one, value_on='y' when it is the vertical one")
    flat = value_on == "x"
    drawn = []
    given = style.pop("label", None)
    marked = False  # the marks past the picks are named once for the call, not once for each line
    lines = series(entry, x, where)
    short = _said_by_axis(ax, metric, entry.get("labels") or {}, flat) and len(lines) > 1 and not given
    for label, points in lines.items():
        points, beside = on_one_line(points)
        xs = [p[0] for p in points]
        # a setting the call fixed is the panel's, not a line's: it is no part of a line's name, unless a second call sets
        # another line of the result on these axes (see _told_apart)
        rest = {a: v for a, v in (points[0][1].get("where") or {}).items() if a != x}
        words = {**(entry.get("labels") or {}), **({metric: str(given)} if given else {})}
        full = given if given and len(lines) == 1 else _drawable(line_name({**entry, "labels": words}, metric, rest))
        name = full if full == given else _drawable(line_name(
            {**entry, "labels": words}, metric, {a: v for a, v in rest.items() if a not in (where or {})}))
        if short and name.startswith(own := _drawable((entry.get("labels") or {}).get(metric, metric)) + " (") and name.endswith(")"):
            name = name[len(own):-1]
        name, named = _told_apart(ax, metric, name, full, lines)
        if all(p[1]["how"] in ("count", "no_interval") for p in points):  # its values, with no bound and no interval
            line = ax.plot(*_axes(xs, [g["value"] for _x, g in points], flat), marker="o", label=name, **style)[0]
            named(line)
        elif all(p[1]["how"] in ("split", "no_interval") for p in points):
            ys = [g["value"] for _x, g in points]
            ends = [(g["low"], g["high"]) if g["how"] == "split" else (math.nan, math.nan) for _x, g in points]  # nan: no bar
            err = [[y - low for y, (low, _high) in zip(ys, ends)], [high - y for y, (_low, high) in zip(ys, ends)]]
            made = ax.errorbar(*_axes(xs, ys, flat), **{"xerr" if flat else "yerr": err}, marker="o", capsize=3, label=name, **style)
            line = made.lines[0]
            named(made)
        else:
            ys = [g.get("bound", g["value"]) if g["how"] != "split" else g["value"] for _x, g in points]
            largest = entry.get("kind") == "largest"
            mark = (">" if flat else "^") if largest else ("<" if flat else "v")  # it points where the value may still go
            side = " (at least)" if largest else " (at most)"
            line = ax.plot(*_axes(xs, ys, flat), marker=mark, label=name + side, **style)[0]
            named(line, side)
        line.set_gid(GID_PREFIX + metric)
        drawn.append(line)
        if beside:
            alone = ax.plot(*_axes([p[0] for p in beside], [g["value"] for _x, g in beside], flat), marker="o", linestyle="none",
                            color=line.get_color(), label=name + NO_INTERVAL_SIDE)[0]
            named(alone, NO_INTERVAL_SIDE)
            alone.set_gid(GID_PREFIX + metric)
            drawn.append(alone)
        marks = higher_points(points)
        if marks:  # a design found with a confirmed value past the pick: marked, so the pick never reads as the best found
            word = HIGHER_LABEL if entry.get("kind") == "largest" else HIGHER_LABEL.replace("higher", "lower", 1)
            # in its series' colour, given outright: a mark takes no colour from the cycle, so the next series keeps its own
            mark = ax.plot(*_axes([p[0] for p in marks], [p[1] for p in marks], flat), marker="o", linestyle="none",
                           markerfacecolor="none", color=line.get_color(),
                           label="_nolegend_" if marked else word)[0]
            marked = True
            mark.set_gid(GID_PREFIX + metric)
            drawn.append(mark)
    return drawn
