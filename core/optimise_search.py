"""The search for the best design: which design to evaluate next, and which one is best. Standard library only.

This file is self-contained on purpose (no import of FI): FI runs it in its own process, and writes a copy of it into
the quest, where it runs in the quest's own Python (``code/fi_search.py``, so ``code/run.py`` repeats the same search
without FI installed; ``.fi/optimisation/optimise_search.py``, where it drives a scipy or Optuna method, which only the quest's
environment may have).

The search never calls the simulation itself. :func:`search` is a generator that yields a request and is sent the
answer:

* ``{"kind": "evaluate", "cell": ..., "design": ..., "stage": ..., "start": ...}``: evaluate this design. The answer
  is ``{"values": {...}}`` (what the simulation returned), ``{"failed": "why"}``, or ``{"stop": "why"}`` (the time is up);
  ``elapsed_s`` may ride along.
* ``{"kind": "evaluate_many", "requests": [...]}`` (with ``batch``): designs chosen before any of their answers is read;
  the answer is a list, one answer per request, in order.
* ``{"kind": "evaluate_stream", "requests": [...]}`` (with ``stream``): the starting points running side by side ask for
  their designs without waiting for each other; each request has an ``id``, and the answer is a list of
  ``(id, answer)`` for the designs that have finished (at least one; the list of requests may be empty while designs run).
  A start goes on as soon as its own designs are answered; the rows are listed in the order of the step-by-step search.
* ``{"kind": "drive", "spec": ...}``: run one step of a library method (:func:`drive`) where the library is installed;
  the answer is what :func:`drive` returned there.

So the caller owns every evaluation (FI runs each in a process of its own and writes the record; ``run.py`` does the
same without FI), and the search owns the budget: it never asks for more evaluations than ``starts × per_start``, and
a design already evaluated is not evaluated (or counted) again.

A search can be continued (``rounds``: a person asked, after seeing the result, to search further, perhaps toward a
target value of the objective). Each round adds its evaluations to the budget and runs the local search again from the
best design found so far (and, when the added budget holds more than one start's share, from new points of a Latin
hypercube sample), and stops as soon as a design that meets every limit reaches the round's target. The search before
the rounds is the same search, with the same seed: what the rounds add is recorded under ``continued``.

Methods (``search_method`` in the plan):

* ``bounded_local``: a Nelder-Mead simplex inside the ranges from each starting point, each with ``per_start``
  evaluations; the first starting point is the baseline, the others the best points of the coarse scan and then a
  Latin hypercube sample.
* ``global_then_local``: the coarse scan (or, without one, a differential-evolution search with 15% of the budget) over
  the whole range, then the local search from the best points found.
* ``exhaustive``: every combination, when every variable is whole-numbered or a choice and they all fit the budget.
* ``scipy:<name>`` / ``optuna:<sampler>``: the library's method, when the quest's environment has it; otherwise
  ``bounded_local``, and the record says why.

A search whose design changes none of its results stops early (``no_effect``): when ``results`` names the results the
plan gives (besides the objective and the limits), and the first :data:`NO_EFFECT_DESIGNS` designs after the baseline,
which between them moved every number of the design, all returned exactly the baseline's value of every one of them.
That is what a simulation that does not use the design at the settings the search holds looks like; spending the rest of
the budget on it only finds the same numbers again.

A search whose objective does not move stops early too (``flat_objective``): when the first
:data:`NO_EFFECT_DESIGNS` designs after the baseline, which between them moved every number of the design, all gave the
baseline's value of the objective (other results may have moved). In FI's records of real searches, every search whose
objective ever moved did so at the first design after the baseline, and every one that had not moved by then gave the
same value for its whole budget (thousands of evaluations): the search has no direction to follow there. It is not a
fault of the simulation; the best design is the baseline, and the record says why.
The record also names which results beside the objective stayed at the baseline's value in every one of those designs
and which moved. With ``stop_flat`` off (the plan was already revised for it once) the fact is recorded the same way
and the search runs its whole budget.
A search whose objective is counted in whole steps of one of its own numerical settings stops before those two
(``stepped_objective``): when, among the same designs (and the baseline), at least :data:`STEPPED_MIN_VALUES` gave an
objective other than zero and at least :data:`STEPPED_SHARE` of those are whole multiples of the value the search uses
of a setting that is finer when smaller and has the objective's unit (a scan's spacing: a length counted as the number
of scan points inside times their spacing). The record names the setting; FI sends the simulation back to be repaired
once (read between the points of that scan), and with ``stop_stepped`` off the fact is only recorded.
The same stop, with the values in the record, ends a search whose objective moves only between a few values: when those
designs (and the baseline) gave no more than :data:`FEW_OBJECTIVE_VALUES` different values of it, and at least two of
them gave the same value away from the most common one (a single design apart may sit in a narrow region where the
objective moves smoothly). An objective that jumps between a few levels gives the search no direction either.

A design that breaks a limit is recorded and never chosen; a failed evaluation (an exception, a missing or non-finite
number) is recorded and never chosen. The random choices (the sample, the evolution) come from the quest's seed, so the
same seed gives the same search.
"""

from __future__ import annotations

import collections
import copy
import hashlib
import itertools
import json
import math
import random
import re
import sys
import time
from statistics import NormalDist

LEDGER_SCHEMA = "fi.optimisation-ledger/v1"
RECORD_SCHEMA = "fi.best-design/v1"
BUILT_IN = ("bounded_local", "global_then_local", "exhaustive")
_LIMIT = re.compile(r"^\s*(<=|>=|<|>|≤|≥|=<|=>)\s*(\S+)\s*$")
_OPS = {"<=": "<=", "<": "<=", "≤": "<=", "=<": "<=", ">=": ">=", ">": ">=", "≥": ">=", "=>": ">="}
# After this many evaluations in a row that all failed, with none that worked, the simulation is broken, not the design.
_FAILURES_BEFORE_GIVING_UP = 10
#: The ``kind`` :func:`judge` gives a failed evaluation whose answer has results but not the objective: a fact about what
#: the simulation returns, not about the design, so a search that failed every evaluation this way says the same of the
#: alternatives it did not search (``every_failure``, :func:`compare`).
NO_OBJECTIVE = "no_objective"
#: Designs after the baseline that must all return the baseline's results before the search stops for ``no_effect``.
#: In FI's records of searches that do use their design, the first design that differs from the baseline was the first
#: or the third one tried; 50 leaves room for a design that does act but only past a threshold the first few miss.
NO_EFFECT_DESIGNS = 50
_SAME_RESULT = 1e-9
#: At most this many different values of the objective among the designs the ``flat_objective`` watch counts (and the
#: baseline) stop the search as one whose objective does not move. In FI's records of searches that found better designs,
#: their first 52 such designs gave 18 to 35 different values; the searches that found nothing gave 1, or 3 (an objective
#: read in whole steps of a setting of the simulation).
FEW_OBJECTIVE_VALUES = 3
#: The fewest values other than zero, among the designs the ``flat_objective`` watch counts and the baseline, and the
#: share of them that are whole multiples of one step setting, for the search to stop as ``stepped_objective``. In FI's
#: records, searches whose objective is a length counted in whole steps of a scan had 100% and 37% of their values on that
#: step; searches whose objective moved smoothly had none.
STEPPED_MIN_VALUES = 5
STEPPED_SHARE = 0.25


#: From how many design numbers, all continuous, the local stage is a CMA-ES (:meth:`_Search._cma_restarts`) instead of
#: Nelder-Mead simplexes: on test functions with known minima (8, 16 and 64 numbers, 600 to 18,000 evaluations) it found
#: the better design in most cases, and it asks for a whole population at a time instead of one design. Fewer numbers
#: were not measured, so they keep the simplex.
CMA_FROM_DIMS = 8
#: Whether the starting points of a CMA-ES local stage are each searched on their own share of the budget, side by side
#: (:meth:`_Search._side_by_side`), as the plan's ``starts`` ask. Off: one CMA-ES spends the budget from the first
#: starting point and begins again from the next ones only when it converges (:meth:`_Search._cma_restarts`). Measured on
#: analytic test functions with a known optimum (a smooth bowl and a multimodal one; 16, 64 and 144 numbers; 100, 300 and
#: 1000 evaluations per start; 3 seeds each; both ``bounded_local`` and ``global_then_local``), the shared-out search found
#: the worse design in 35 of 36 cases and tied in the other (both stuck at the same value); at 144 numbers and 1000
#: evaluations per start the bowl's best was 86 of 100 against 99.7. The search says so in its notes.
CMA_SPLIT = False
#: Whether differential evolution (the global stage, when the coarse scan gave no starting design) asks for a whole
#: generation of trials at a time instead of one trial after another. Steady-state (off) is the search as it was;
#: generational (on) lets the trials run at the same time. Measured on analytic test functions with a known optimum (3, 5
#: and 7 numbers, 100, 300 and 1000 evaluations per start, 3 seeds, a smooth and a multimodal function): the design the
#: whole search ended with was 0.12 of 100 worse on average (worse in 8 of 18 cases, better in 3, equal in 7) with 5 to
#: 10 times fewer waits for answers; over 144 numbers (the recorded plans) it was as good (99.76 against 99.70 on the
#: smooth one, 82.1 against 82.1 on the multimodal one) and the wait for answers was 13 times fewer. On by the
#: maintainer's decision (2026-10-23): a recorded 144-number plan's search, 8 at once, took 36 h of simulation time
#: instead of 97 h, with the same best design.
DE_GENERATIONAL = True
#: The share of the evaluation budget the global stage of ``global_then_local`` spends when there is no coarse scan (never
#: fewer evaluations than the watches of a flat objective count, ``NO_EFFECT_DESIGNS`` after the baseline); the
#: rest goes to the local stage. At equal wall-clock time on test functions with 8, 32 and 144 design numbers, 15% ranked
#: best in 14 of 26 cases and half the budget in 4 of 26.
GLOBAL_SHARE = 0.15
#: The CMA-ES's first step, as a share of each design number's range.
CMA_SIGMA0 = 0.3


class _Stop(Exception):
    """The whole search stops (the budget or the time is spent)."""


class _StartDone(Exception):
    """One local search stops (its share of the budget is spent, or it converged)."""


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


#: The objective's own standard error for one search call is returned under the objective's name followed by this
#: (FI asks for it, core/engine_base.py ``_SEARCH_PROTOCOL``): the suffix of a declared extreme's error
#: (core/extremes.py ``ERROR_SUFFIX``). This file imports nothing of FI, so the two must stay the same.
ERROR_SUFFIX = "_error"
#: The level a value picked among several is read at (core/extremes.py ``ALPHA``), kept the same here for that reason.
_PICK_ALPHA = 0.05


def objective_error(block):
    """The name the objective's own error is returned under: ``<objective.quantity>_error``."""
    return str(block["objective"]["quantity"]) + ERROR_SUFFIX


def objective_exact(protocol):
    """Whether the plan declares the search's objective exact: a metric of the plan with the objective's id and
    ``exact: true`` (a number with no error at all)."""
    block = protocol.get("optimisation") if isinstance(protocol, dict) else None
    objective = block.get("objective") if isinstance(block, dict) else None
    quantity = str(objective.get("quantity") or "").strip() if isinstance(objective, dict) else ""
    metrics = protocol.get("metrics") if isinstance(protocol, dict) else None
    return bool(quantity) and any(isinstance(m, dict) and str(m.get("id") or "").strip() == quantity
                                  and m.get("exact") is True for m in (metrics if isinstance(metrics, list) else []))


def error_names(protocol):
    """The names a search's rows keep besides the plan's results (:func:`compare`'s ``keep``): the objective's own error,
    unless the plan declares the objective exact, or declares a result (or a limit's quantity) under that same name itself:
    that name is then the plan's, never one evaluation's standard error. ``[]`` for a plan with no search."""
    block = protocol.get("optimisation") if isinstance(protocol, dict) else None
    objective = block.get("objective") if isinstance(block, dict) else None
    if not isinstance(objective, dict) or not str(objective.get("quantity") or "").strip() or objective_exact(protocol):
        return []
    name = str(objective["quantity"]).strip() + ERROR_SUFFIX
    metrics = protocol.get("metrics") if isinstance(protocol.get("metrics"), list) else []
    taken = {str(m.get("id") or "").strip() for m in metrics if isinstance(m, dict)}
    taken |= {str(c.get("quantity") or "").strip() for c in block.get("constraints") or [] if isinstance(c, dict)}
    return [] if name in taken else [name]


def error_of_mean(errors):
    """The standard error of a mean of runs, from each run's own: sqrt(sum e^2) / R."""
    return math.sqrt(math.fsum(float(e) ** 2 for e in errors)) / len(errors)


def z_simultaneous(m):
    """The one-sided normal quantile that holds over ``m`` values at once (core/extremes.py ``z_simultaneous``, kept the
    same here): how many of one evaluation's errors a value picked as the largest of ``m`` can sit from its own."""
    return NormalDist().inv_cdf(1.0 - _PICK_ALPHA / max(1, int(m)))


def _rounding(value, digits):
    """Half the unit of the last digit ``value`` is printed to with ``digits`` significant digits; 0 for a value of 0. A
    whole number held as an int is printed whole (half a unit). A float is judged by the digits it is printed with, never by
    whether it happens to be whole: 10.0 prints as "10", but a value its error could move it to (10.28) prints "10.28"."""
    if not _number(value) or value == 0:
        return 0.0
    if isinstance(value, int):
        return 0.5
    return 0.5 * 10.0 ** (math.floor(math.log10(abs(float(value)))) - (digits - 1))


def picked_value(rows, block, level=None, error=None):
    """What a search's best value was picked among, from the search's own rows: the rows its best is picked among (they
    worked, met every limit and are not a design the plan names, as ``_Search._best_row`` reads them), of one alternative
    (``level``) or of every one (the best of the whole search). ``{"among": how many, "scan": how many of them are the
    coarse scan's, "distinct": how many different values they hold, "error": the objective's own error the picked row
    recorded or None, "evaluation": the picked row's number}``; None when no row qualifies. ``error``: the name FI kept
    the objective's own error under (:func:`error_names`); without it no error is read, so a result the plan declares
    under that name is never taken for one."""
    sign = _sign(block)
    key = level_key(level) if level is not None else None
    among = [r for r in rows or [] if isinstance(r, dict) and r.get("status") == "ok" and r.get("feasible")
             and r.get("stage") != REFERENCE and _number(r.get("objective"))
             and (key is None or level_key(r.get("level") or {}) == key)]
    if not among:
        return None
    top = min(among, key=lambda r: (sign * r["objective"], r["n"]))
    error = top["results"].get(error) if error and isinstance(top.get("results"), dict) else None
    return {"among": len(among), "scan": sum(1 for r in among if r.get("stage") == "scan"),
            "distinct": len({float(r["objective"]) for r in among}), "error": float(error) if _number(error) else None,
            "evaluation": top["n"]}


def _picked_levels(record):
    top = record.get("best") if isinstance(record.get("best"), dict) else None
    compared = record.get("compared") if isinstance(record.get("compared"), dict) else {}
    return top, [p for p in compared.get("levels") or [] if isinstance(p, dict) and isinstance(p.get("best"), dict)]


def record_lacks_picked(record):
    """Whether a best-design record was written before FI kept its fact of each pick (a best value with no ``picked``)."""
    top, levels = _picked_levels(record if isinstance(record, dict) else {})
    return bool(top is not None and "picked" not in top) or any("picked" not in p["best"] for p in levels)


def record_picked(record, rows=None, error=None):
    """``(the best design's fact, {alternative key: its fact})`` of a best-design record: the fact the record keeps
    (``picked``, :func:`best_design`), and, for a value written before FI kept it, the fact from the search's own ``rows``
    when they are given (:func:`picked_value`, with ``error``: the name FI keeps the objective's own error under, or
    None). A value with neither has none. The one rule the report and run.log read a pick by."""
    record = record if isinstance(record, dict) else {}
    top, levels = _picked_levels(record)
    winner = top.get("picked") if top else None
    by_level = {level_key(p.get("level")): p["best"].get("picked") for p in levels}
    if rows is None:
        return winner, by_level
    objective = record.get("objective") or {}
    block = {"objective": {"quantity": str(objective.get("quantity") or ""),
                           "direction": str(objective.get("direction") or "minimise")}}
    if top is not None and "picked" not in top:
        winner = picked_value(rows, block, None, error)
        if winner is not None:
            winner["of"] = (record.get("evaluations") or {}).get("search")
    for p in levels:
        if "picked" not in p["best"]:
            fact = picked_value(rows, block, p.get("level") or {}, error)
            if fact is not None:
                fact["of"] = p.get("evaluations")
            by_level[level_key(p.get("level"))] = fact
    return winner, by_level


def picked_kind(fact, value, *, entry=None, exact=False, digits=6):
    """Which words a picked value (``fact``: :func:`picked_value`'s, or None when FI holds none) is printed with: ``""``
    (as it is: the objective is declared exact, the value was picked among one value, its recorded error cannot move the
    printed digits, or FI has no fact that the values vary), ``"error"`` (its recorded error), ``"zero"`` (an error
    returned as 0 in a study with randomness) or ``"none"`` (no error recorded in a study with randomness). ``entry``: the
    simulation's entry point (``run_trial`` is a study with randomness); ``digits``: the significant digits it is printed
    with."""
    fact = fact if isinstance(fact, dict) else None
    if exact or (fact or {}).get("exact"):
        return ""
    if fact is not None and int(fact.get("distinct") or 0) <= 1:
        return ""
    error = (fact or {}).get("error")
    if _number(error) and error > 0:
        return "" if z_simultaneous(int(fact.get("among") or 1)) * error < _rounding(value, digits) else "error"
    if entry != "run_trial":
        return ""
    return "zero" if _number(error) else "none"


def picked_words(fact, value, *, sign, unit="", entry=None, exact=False, digits=6, fmt=None):
    """The words a picked value is printed with (:func:`picked_kind`), ``""`` when none: "the largest of N evaluations
    at the search's settings, which can sit above its design's own value; one evaluation's standard error e" (smallest
    and below for a minimised objective). Never an interval: the pick is not one evaluation's estimate of its design."""
    kind = picked_kind(fact, value, entry=entry, exact=exact, digits=digits)
    if not kind:
        return ""
    fmt = fmt or _fmt
    word, side = ("smallest", "below") if sign > 0 else ("largest", "above")
    u = f" {unit}" if unit else ""
    fact = fact if isinstance(fact, dict) else {}
    among, of, scan = fact.get("among"), fact.get("of"), int(fact.get("scan") or 0)
    if not isinstance(among, int):
        count = "its evaluations"
    elif scan:
        count = f"{among} evaluated designs, {scan} of them in the coarse scan,"
    elif isinstance(of, int) and among < of:
        count = f"the {among} of its {of} evaluations that worked and met every limit,"
    else:
        count = f"{among} evaluations"
    text = f"the {word} of {count} at the search's settings, which can sit {side} its design's own value"
    if kind == "error":
        return text + f"; one evaluation's standard error {fmt(fact['error'])}{u}"
    if kind == "zero":
        return text + "; its error was returned as 0, but the objective is not declared exact"
    return text + "; its error was not recorded"


def picked_note(fact, value, *, unit="", entry=None, exact=False, digits=6, fmt=None):
    """The short note one value of a list of picked values takes (:func:`picked_kind`), ``""`` when none; the list then
    carries :func:`picked_shared` once."""
    kind = picked_kind(fact, value, entry=entry, exact=exact, digits=digits)
    u = f" {unit}" if unit else ""
    if kind == "error":
        return f"one evaluation's standard error {(fmt or _fmt)(fact['error'])}{u}"
    return {"zero": "its error returned as 0, the objective not declared exact", "none": "its error not recorded"}.get(
        kind, "")


def picked_shared(sign):
    """The one sentence a list of picked values with a note (:func:`picked_note`) carries."""
    word, side = ("smallest", "below") if sign > 0 else ("largest", "above")
    return (f"Each value given with its error (or a note that it has none) is the {word} of that alternative's "
            f"evaluations at the search's settings, which can sit {side} its design's own value.")


def _kind(variable):
    kind = str(variable.get("kind") or "").strip().lower()
    if kind:
        return kind
    return "choice" if isinstance(variable.get("values"), list) else "continuous"


def _snap(value):
    """A continuous value to twelve significant digits: a design taken into the unit cube and back (2.711 comes back as
    2.7110000000000003) is the same design, and is not evaluated, or counted, again."""
    return float(f"{float(value):.12g}")


def _fmt(value):
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.6g}"
    if isinstance(value, list):
        leaves = _leaves(value)
        if len(leaves) > 16:  # a long array is shown by its first values and its size
            return "[" + ", ".join(_fmt(x) for x in leaves[:8]) + f", ... ({len(leaves)} values)]"
        return "[" + ", ".join(_fmt(x) for x in value) + "]"
    return str(value)


def _leaves(value):
    return [x for item in value for x in _leaves(item)] if isinstance(value, list) else [value]


def _cell_fmt(value):
    """A value as a cell key writes it: the text of ``core.in_run.fmt``. This file runs alone in a quest (code/fi_search.py),
    so it cannot import that module; the two must stay the same."""
    if isinstance(value, float) and value.is_integer():
        return repr(value)
    if isinstance(value, list):
        return "[" + ";".join(_cell_fmt(x) for x in value) + "]"
    return str(value)


def _level_key(level):
    """``"procedure=bh"``: the same text as ``core.in_run.level_key``."""
    return ",".join("{}={}".format(name, _cell_fmt(value)) for name, value in level.items())


# --- array design variables --------------------------------------------------------------------------------------------
# A design variable with a ``shape`` is an array of numbers (``core.optimisation_plan`` checks the block). The search
# moves in one coordinate per element; a design carries the array back in its shape (a nested list), so the simulation,
# the ledger and the record see the array, not its elements.


def _shape(variable):
    shape = variable.get("shape")
    return [int(n) for n in shape] if isinstance(shape, list) else None


def _bound_at(bound, index):
    for i in index:
        if not isinstance(bound, list):
            break
        bound = bound[i]
    return bound


def element_name(name, index):
    return f"{name}[{','.join(str(i) for i in index)}]"


def scalar_variables(variables):
    """The numbers the search changes: a scalar variable as it is, an array variable as one scalar variable per element
    (named ``name[i,j]``, with its own ``low`` and ``high``), in row-major order."""
    out = []
    for v in variables:
        shape = _shape(v)
        if shape is None:
            out.append(v)
            continue
        for index in itertools.product(*[range(n) for n in shape]):
            out.append({"name": element_name(str(v["name"]), index), "kind": _kind(v), "of": str(v["name"]),
                        "index": list(index), "low": _bound_at(v["low"], index), "high": _bound_at(v["high"], index),
                        **({"unit": v["unit"]} if v.get("unit") else {})})
    return out


def _nest(shape, flat):
    """``flat`` (row-major) as a nested list of ``shape``."""
    if len(shape) == 1:
        return list(flat)
    step = math.prod(shape[1:])
    return [_nest(shape[1:], flat[i * step:(i + 1) * step]) for i in range(shape[0])]


def _flatten_to(shape, value):
    """The row-major values of a nested list of ``shape`` (``ValueError`` when it is not of that shape)."""
    if not shape:
        if isinstance(value, list):
            raise ValueError("an array has more levels than its shape")
        return [value]
    if not isinstance(value, list) or len(value) != shape[0]:
        raise ValueError(f"an array must be a list of {shape[0]}")
    return [x for item in value for x in _flatten_to(shape[1:], item)]


# --- the design space ------------------------------------------------------------------------------------------------


class Space:
    """The design variables, and the unit cube the search moves in (one coordinate per variable, 0 to 1)."""

    def __init__(self, variables):
        self.variables = [dict(v) for v in variables]
        self.names = [str(v["name"]) for v in self.variables]
        self.kinds = [_kind(v) for v in self.variables]
        # One coordinate per number: an array variable is one coordinate per element.
        self.scalars = scalar_variables(self.variables)
        self.scalar_kinds = [_kind(v) for v in self.scalars]
        # The coordinates the search moves: an array element whose low equals its high is held at that value.
        self.free = [k for k, (v, kind) in enumerate(zip(self.scalars, self.scalar_kinds))
                     if kind == "choice" or "of" not in v or v["low"] != v["high"]]

    @property
    def dims(self):
        return len(self.free)

    def flat(self, design):
        """The values of a design, one per coordinate (an array variable's elements, row-major)."""
        out = []
        for v in self.variables:
            value = design[str(v["name"])]
            shape = _shape(v)
            out.extend(_flatten_to(shape, value) if shape is not None else [value])
        return out

    def fold(self, flat):
        """A design from one value per coordinate: an array variable is a nested list of its shape."""
        design, at = {}, 0
        for v in self.variables:
            shape = _shape(v)
            if shape is None:
                design[str(v["name"])] = flat[at]
                at += 1
            else:
                n = math.prod(shape)
                design[str(v["name"])] = _nest(shape, flat[at:at + n])
                at += n
        return design

    def element_design(self, flat_by_element):
        """A design from a mapping of coordinate names (``name`` or ``name[i,j]``) to values, as a library method gives it."""
        return self.fold([flat_by_element.get(str(v["name"]), v.get("low")) if "of" in v and v["low"] == v["high"]
                          else flat_by_element[str(v["name"])] for v in self.scalars])

    def value(self, index, u):
        """The value of the ``index``-th coordinate the search moves (one of :attr:`free`) at ``u`` of its range."""
        k = self.free[index]
        v, kind = self.scalars[k], self.scalar_kinds[k]
        u = 0.5 if not _number(u) else min(1.0, max(0.0, float(u)))
        if kind == "choice":
            values = v["values"]
            return values[min(int(u * len(values)), len(values) - 1)]
        low, high = float(v["low"]), float(v["high"])
        x = low + u * (high - low)
        if kind == "integer":
            return int(min(max(round(x), int(v["low"])), int(v["high"])))
        return min(max(_snap(x), low), high)  # rounded, then kept inside the range

    def design(self, u):
        """The design at a point of the unit cube (clipped into it; whole numbers rounded)."""
        flat = [v.get("low") for v in self.scalars]  # an element held at its one value stays there
        for i, k in enumerate(self.free):
            flat[k] = self.value(i, u[i])
        return self.fold(flat)

    def canonical(self, design):
        """A design with each value in its variable's type: an int for a whole-numbered one, a float otherwise."""
        flat = []
        for value, kind, v in zip(self.flat(design), self.scalar_kinds, self.scalars):
            if kind == "integer":
                flat.append(int(round(float(value))))
            elif kind == "choice":
                flat.append(next((c for c in v["values"] if c == value or str(c) == str(value)), value))
            else:
                flat.append(min(max(_snap(value), float(v["low"])), float(v["high"])))
        return self.fold(flat)

    def unit(self, design):
        """Where a design is in the unit cube the search moves in (one coordinate per number it changes)."""
        out = []
        flat = self.flat(design)
        for k in self.free:
            value, kind, v = flat[k], self.scalar_kinds[k], self.scalars[k]
            if kind == "choice":
                values = [str(c) for c in v["values"]]
                index = values.index(str(value)) if str(value) in values else 0
                out.append((index + 0.5) / len(values))
            else:
                low, high = float(v["low"]), float(v["high"])
                out.append(min(1.0, max(0.0, (float(value) - low) / (high - low))))
        return out

    def key(self, design):
        return json.dumps([design[name] for name in self.names])

    def inside(self, design):
        try:
            flat = self.flat(design)
        except (KeyError, ValueError, TypeError):
            return False
        for value, kind, v in zip(flat, self.scalar_kinds, self.scalars):
            if kind == "choice":
                if not any(value == c for c in v["values"]):
                    return False
            elif not _number(value) or not (v["low"] <= value <= v["high"]):
                return False
            elif kind == "integer" and not float(value).is_integer():
                return False
        return True

    def combos(self):
        """Every design, when every variable is whole-numbered or a choice (``None`` otherwise)."""
        axes = []
        for kind, v in zip(self.scalar_kinds, self.scalars):
            if kind == "choice":
                axes.append(list(v["values"]))
            elif kind == "integer":
                axes.append(list(range(int(v["low"]), int(v["high"]) + 1)))
            else:
                return None
        return [self.fold(list(combo)) for combo in itertools.product(*axes)]

    def count(self):
        total = 1
        for kind, v in zip(self.scalar_kinds, self.scalars):
            if kind == "choice":
                total *= len(v["values"])
            elif kind == "integer":
                total *= int(v["high"]) - int(v["low"]) + 1
            else:
                return None
        return total

    def steps(self):
        """The first step of a local search along each coordinate: a tenth of the range, at least one whole number
        or one choice."""
        out = []
        for k in self.free:
            kind, v = self.scalar_kinds[k], self.scalars[k]
            if kind == "choice":
                out.append(max(0.1, 1.0 / len(v["values"])))
            elif kind == "integer":
                out.append(max(0.1, 1.0 / max(1, int(v["high"]) - int(v["low"]))))
            else:
                out.append(0.1)
        return out


def search_settings(block):
    """The value each numerical setting takes during the search."""
    settings = block.get("numerical_settings") if isinstance(block.get("numerical_settings"), dict) else {}
    return {str(name): (s["search"] if isinstance(s, dict) else s) for name, s in settings.items()}


def check_settings(block):
    """The finer values each numerical setting will be checked at: the plan's, or half then a quarter of the search
    value (twice and four times when larger is finer). Kept equal to ``core.optimisation_plan.check_levels``."""
    settings = block.get("numerical_settings") if isinstance(block.get("numerical_settings"), dict) else {}
    out = {}
    for name, s in settings.items():
        s = s if isinstance(s, dict) else {"search": s}
        if isinstance(s.get("check"), list) and s["check"]:
            out[str(name)] = list(s["check"])
            continue
        search = s["search"]
        levels = [search * 2, search * 4] if str(s.get("finer") or "smaller") == "larger" else [search / 2, search / 4]
        if float(search).is_integer() and all(float(v).is_integer() for v in levels):
            levels = [int(v) for v in levels]
        out[str(name)] = levels
    return out


def in_each_run(block):
    """The values every evaluation goes through together (``in_each_run``: all of them in one run, as in a measurement),
    each a list; ``{}`` when the block has none."""
    inside = block.get("in_each_run") if isinstance(block.get("in_each_run"), dict) else {}
    return {str(k): list(v) for k, v in inside.items() if isinstance(v, list)}


def held_settings(protocol):
    """The settings of a measurement's grid that have one value: every cell of the study has them at that value, whatever
    a check's case leaves out. ``{}`` for a grid whose axes all take several values. The values each run compares inside
    it (:func:`core.in_run.of_study`) are not settings of a cell, and are left out."""
    grid = study_grid(protocol)
    inside = protocol.get("in_each_run") if isinstance(protocol, dict) and isinstance(protocol.get("in_each_run"), dict) else {}
    return {str(a): v[0] for a, v in grid.items()
            if isinstance(v, (list, tuple)) and len(v) == 1 and str(a) not in inside}


def cell_of(block, design):
    """What the simulation is called with: the conditions held fixed, the search's numerical settings, the values every
    evaluation goes through together (each list whole), the design."""
    fixed = block.get("fixed") if isinstance(block.get("fixed"), dict) else {}
    return {**{str(k): v for k, v in fixed.items()}, **search_settings(block), **in_each_run(block), **design}


def supplied_names(block):
    """``(axes, names)`` the study's code is given: exactly what :func:`cell_of` puts in a cell, the design variables (whole,
    as :func:`scan_grid` and the search give them) and the finer values of the numerical settings (:func:`check_settings`).
    The axes are the grid's settings that a cell has, the design variables, and what each run compares inside it. The check
    of the code's reads (core/grid_keys.py) takes its names from here and from nowhere else, so it cannot disagree with the
    cells FI hands the code."""
    block = block if isinstance(block, dict) else {}
    grid = block.get("grid") if isinstance(block.get("grid"), dict) else {}
    designs = [str(v["name"]) for v in block.get("design_variables") or [] if isinstance(v, dict) and v.get("name")]
    names = set(cell_of(block, {})) | set(designs) | set(check_settings(block))
    axes = list(dict.fromkeys([*(str(k) for k in grid if str(k) in names), *designs, *in_each_run(block)]))
    return axes, names


def scan_grid(block):
    """The coarse scan as a grid of cells: every fixed condition and search setting at its one value, each design
    variable over the scan's values (or at the baseline's value when the scan leaves it out). A condition held fixed that
    the scan names is compared over the scan's values: those cells are measured and kept, and none but the cells at the
    value the plan holds can start the search (:func:`scan_rows`). With ``sub_studies`` the scan is a :class:`StudyGrid`:
    each part varies only some of the scan's settings, the others held, as a measurement's sub-studies do. The values
    every evaluation goes through together (:func:`in_each_run`) are not settings of the scan: the trial runner gives each
    cell all of them."""
    grid = block.get("grid") if isinstance(block.get("grid"), dict) else {}
    baseline = block["baseline"]["values"]
    inside = in_each_run(block)
    out = {name: [value] for name, value in cell_of(block, {}).items() if name not in inside}
    for name, values in grid.items():
        if str(name) in out and isinstance(values, list) and values:
            out[str(name)] = list(values)
    for v in block["design_variables"]:
        name = str(v["name"])
        values = grid.get(name)
        out[name] = list(values) if isinstance(values, list) and values else [baseline[name]]
    subs = block.get("sub_studies")
    if isinstance(subs, list) and subs and all(isinstance(s, dict) for s in subs):
        return StudyGrid(out, subs)
    return out


def _same(a, b):
    if _number(a) and _number(b):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def _in_every_run(values, record):
    """Whether every run of a setting that ended well (``ok`` of its ``record``) gave a number. Only then does a design have
    one: a run that left the name out counts as one that gave it as not a number. A search is not given the mean over the
    runs that have a value: it picks the best of many designs, so it would find the designs that lose their bad runs."""
    return bool(values) and all(_number(x) for x in values) and len(values) >= int(record.get("ok") or 0)


def scan_rows(summary, block, skip=(), errors=()):
    """The coarse scan's results (a ``fi.trials/v1`` summary: one entry per setting) as evaluated designs. ``skip``: the
    conditions whose cells at another value are kept too (:func:`scan_candidates`: the named alternatives of a comparison).
    ``errors``: the names FI keeps as the objective's own error (:func:`error_names`), whose value over a setting's runs
    is the error of their mean; every other number is their mean."""
    names = [str(v["name"]) for v in block["design_variables"]]
    held = cell_of(block, {})
    compared = [str(k) for k in (block.get("grid") if isinstance(block.get("grid"), dict) else {})
                if str(k) in held and str(k) not in skip]
    out = []
    for cell in (summary or {}).get("cells") or []:
        if cell.get("level") is not None:
            continue  # the numbers one run gave per value it went through: the same design, already its own row
        # A cell at another value of a condition the plan holds fixed is a comparison: it is kept in the trial record,
        # but it is not a design evaluated under the search's conditions, so it never seeds the search.
        if any(not _same(cell.get("cell", {}).get(k), held[k]) for k in compared):
            continue
        design = {name: cell["cell"][name] for name in names if name in cell.get("cell", {})}
        if len(design) != len(names):
            continue
        metrics = cell.get("metrics") or {}
        if cell.get("failed") or not cell.get("ok"):
            out.append({"design": design, "values": None,
                        "reason": cell.get("reason") or f"{cell.get('failed', 0)} of {cell.get('planned', 0)} run(s) of "
                                                         "this setting failed"})
            continue
        values = {}
        for name, m in metrics.items():
            vals = m.get("values") or []
            if _in_every_run(vals, cell):
                # the objective's own error over the setting's runs is the error of their mean, not a mean of errors
                values[name] = error_of_mean(vals) if name in errors else math.fsum(vals) / len(vals)
        # Returned per value of what each run compares inside it: the numbers are in the value rows of this setting only.
        # They are given as an evaluation gives them, a number per value, so the objective and each limit's quantity are
        # judged the same way.
        for quantity in [str(block["objective"]["quantity"])] + [str(c["quantity"]) for c in block.get("constraints") or []]:
            if quantity not in values:
                per_value = _per_value(summary, cell, quantity)
                if per_value:
                    values[quantity] = per_value
        out.append({"design": design, "values": values, "reason": "", "elapsed_s": cell.get("elapsed_s")})
    return out


def scan_candidates(summary, block, errors=()):
    """The coarse scan's results that can start the search of ANY alternative a study compares: the cells at the
    plan's held numerical conditions, at every value of the named conditions the study compares
    (:func:`compared_levels`). A cell measured at one alternative is a design, not an answer for another: each search
    evaluates it again under its own alternative (:func:`compare`)."""
    levels = compared_levels(block)
    return scan_rows(summary, block, skip=tuple(levels[0]) if levels else (), errors=errors)


def shared_starts(block, rows):
    """The designs every searched alternative starts from, from ``rows`` (:func:`scan_candidates`): the ones that worked,
    best measured objective first (feasible ones before the others, as the search ranks), each design once. The caller
    leaves out the baseline and keeps as many as the search has starting points."""
    space = Space(block["design_variables"])
    sign = _sign(block)
    seen, ranked = {}, []
    for row in rows or []:
        if not isinstance(row, dict) or not isinstance(row.get("values"), dict):
            continue
        judged = judge(block, row["values"], str(row.get("reason") or ""))
        if judged["status"] != "ok":
            continue
        try:
            design = space.canonical(row["design"])
        except (KeyError, TypeError, ValueError):
            continue
        key = space.key(design)
        if key in seen:  # one design measured at several alternatives is ranked by its best measurement
            if _rank(judged, sign) < ranked[seen[key]][0]:
                ranked[seen[key]] = (_rank(judged, sign), seen[key], design)
            continue
        seen[key] = len(ranked)
        ranked.append((_rank(judged, sign), len(ranked), design))
    ranked.sort(key=lambda item: item[:2])
    return [d for _r, _n, d in ranked]


#: The stage (and the start) of a row that evaluates a design the plan names (``known_designs``): a reference the search's
#: best design is compared with, never one of the search's own designs (:func:`reference_designs`).
REFERENCE = "reference"


def _at_problem(at, block):
    """Why ``at`` (the alternative a stated value is given at) does not name exactly one alternative the study has: every
    condition it compares at one of its values, and any other condition at the value the plan holds it at; ``""`` when it
    does."""
    if not isinstance(at, dict):
        return "`at` must map each condition the study compares to the value the stated value is given at"
    axes = compared_axes(block)
    fixed = block.get("fixed") if isinstance(block.get("fixed"), dict) else {}
    for name, values in axes.items():
        if name not in {str(k) for k in at}:
            return f"`at` does not name `{name}`, which the study compares (one of {_fmt(values)})"
        value = next(v for k, v in at.items() if str(k) == name)
        if not any(_same(value, v) for v in values):
            return f"`at` gives `{name}` = {_fmt(value)}, which is not one of the values the study compares ({_fmt(values)})"
    for name, value in at.items():
        if str(name) in axes:
            continue
        held = next((v for k, v in fixed.items() if str(k) == str(name)), _MISSING)
        if held is _MISSING:
            return f"`at` names `{name}`, which is not a condition of the study"
        if not _same(value, held):
            return f"`at` gives `{name}` = {_fmt(value)}, but the study holds it at {_fmt(held)}"
    return ""


_MISSING = object()


def _outside_name(space, values):
    """The first design variable whose value a design the plan names gives outside what the search may use."""
    try:
        flat = space.flat(values)
    except (KeyError, ValueError, TypeError):
        return "a value could not be read"
    for value, kind, v in zip(flat, space.scalar_kinds, space.scalars):
        if kind == "choice":
            bad = not any(value == c for c in v["values"])
        else:
            bad = (not _number(value) or not (v["low"] <= value <= v["high"])
                   or (kind == "integer" and not float(value).is_integer()))
        if bad:
            return f"`{v['name']}` = {value!r}"
    return "a value could not be read"


def reference_designs(block):
    """``(admitted, not used)``: the designs the plan names in ``known_designs`` (a reference the search's best design is
    compared with), as FI admits them. Each entry must give every design variable a value inside its range (read as
    written, before :meth:`Space.canonical` would clip a value into another design), and a stated ``value`` must say the
    one alternative it is given at (``at``, every condition the study compares) when the study compares any. An entry
    with the baseline's design is the baseline (reported once, as the baseline), and a design named twice is kept once.
    Admitted: ``{"index", "design", "source", "at", "stated", "tolerance"}`` (``index`` counts from 1, as written); not
    used: ``{"index", "why", "values", "source"}`` (``"baseline": True`` for the baseline's design)."""
    entries = block.get("known_designs")
    if entries is None:
        return [], []
    entries = [entries] if isinstance(entries, dict) else entries if isinstance(entries, list) else [entries]
    space = Space(block["design_variables"])
    base_key = space.key(space.canonical(block["baseline"]["values"]))
    names = set(space.names)
    admitted, rejected, seen = [], [], {base_key}
    for index, entry in enumerate(entries, start=1):
        values = entry.get("values") if isinstance(entry, dict) else None
        source = entry.get("source") if isinstance(entry, dict) else None
        source = str(source) if isinstance(source, (str, int, float)) and not isinstance(source, bool) else ""

        def refuse(why, **extra):
            rejected.append({"index": index, "why": why, "values": values, "source": source, **extra})

        if not isinstance(values, dict):
            refuse("it gives no `values` (a value for every design variable)")
            continue
        missing = [n for n in space.names if n not in {str(k) for k in values}]
        extra = sorted(str(k) for k in values if str(k) not in names)
        if missing:
            refuse(f"it gives no value for `{missing[0]}` (a design the plan names gives every design variable)")
            continue
        if extra:
            refuse(f"it names `{extra[0]}`, which is not a design variable")
            continue
        values = {str(k): v for k, v in values.items()}
        if not space.inside(values):
            refuse(f"a value is outside the range the search may use (or not a value that variable takes): "
                   f"{_outside_name(space, values)}")
            continue
        stated = entry.get("value")
        if stated is not None and not _number(stated):
            refuse("its stated `value` is not a number")
            continue
        tolerance = entry.get("tolerance")
        if tolerance is not None and (not _number(tolerance) or tolerance < 0):
            refuse("its `tolerance` is not a number of at least 0")
            continue
        at = entry.get("at")
        if at is not None or (stated is not None and compared_axes(block)):
            why = _at_problem(at, block)
            if why:
                refuse(f"{why} (a stated value is compared only at the one alternative it is given at)")
                continue
        design = space.canonical(values)
        key = space.key(design)
        if key == base_key:
            refuse("it is the baseline's design, which the search evaluates and reports as the baseline", baseline=True)
            continue
        if key in seen:
            refuse("it names the same design as an entry before it")
            continue
        seen.add(key)
        admitted.append({"index": index, "design": design, "source": source,
                         "at": {str(k): v for k, v in at.items()} if isinstance(at, dict) else None,
                         "stated": float(stated) if stated is not None else None,
                         "tolerance": float(tolerance) if tolerance is not None else None})
    return admitted, rejected


def at_alternative(at, block):
    """Whether ``block`` (one alternative's block) is the alternative ``at`` names (``None``: every alternative)."""
    if at is None:
        return True
    fixed = block.get("fixed") if isinstance(block.get("fixed"), dict) else {}
    return all(_same(v, next((h for k, h in fixed.items() if str(k) == str(name)), _MISSING)) for name, v in at.items())


def stated_agrees(entry, value):
    """``(agrees, tolerance used)``: FI's ``value`` of a design against the value the plan states for it, within the
    entry's own ``tolerance`` (the check's floor, ``1e-9`` of the value, when it gives none)."""
    stated = entry.get("stated")
    tolerance = entry.get("tolerance")
    tol = float(tolerance) if _number(tolerance) else 1e-9 * (1.0 + abs(float(stated)))
    return abs(float(value) - float(stated)) <= tol, tol


def named_count(block):
    """How many designs the plan names that each search of ``block`` evaluates once, outside its own budget but inside
    its time (:func:`reference_designs`); 0 when it names none, and 0 for an exhaustive search whose combinations fit its
    budget (each named design is one of them, and is not evaluated again)."""
    if "known_designs" not in block:
        return 0
    if str(block.get("search_method") or "") == "exhaustive":
        budget = block.get("evaluation_budget") if isinstance(block.get("evaluation_budget"), dict) else {}
        count = Space(block["design_variables"]).count()
        if count is not None and count <= int(budget.get("starts") or 0) * int(budget.get("per_start") or 0):
            return 0
    return len(reference_designs(block)[0])


def least_with_references(block):
    """The fewest evaluations one search of ``block`` takes in time: :func:`least_evaluations` and one evaluation of each
    design the plan names (:func:`named_count`), which runs outside the search's own budget."""
    return least_evaluations(block) + named_count(block)


def search_share(block, each):
    """``(own, least)``: of ``each`` evaluations one search fits in time, the search's own (the designs the plan names
    taken off, :func:`named_count`), and the fewest a search of ``block`` needs (:func:`least_evaluations`). The one rule
    a search is too small by: ``own < least`` (the size check before the run and the record of the search alike)."""
    return int(each) - named_count(block), least_evaluations(block)


def beyond_the_scan(block):
    """What a search's own evaluations come after, in words: the coarse scan, and the designs the plan names when it names
    any (:func:`named_count`: one evaluation of each in every search, outside its budget, inside its time). Said where FI
    finds none of the search's own fits (core/run_checks.py, :func:`_left_out`, :func:`best_design`)."""
    n = named_count(block)
    return "beyond the coarse scan" + (f" and the {n:,} design{'' if n == 1 else 's'} the plan names" if n else "")


def each_of(block, small):
    """The ``each`` of :func:`compare` (what one search fits, the designs the plan names included) that the record's
    ``search_too_small`` (``small``, the search's own share) was made from; ``None`` without one."""
    if not isinstance(small, dict) or not isinstance(small.get("evaluations"), int):
        return None
    return int(small["evaluations"]) + named_count(block)


def _per_value(summary, cell, quantity):
    """``{value key: mean}`` of ``quantity`` over the value rows of ``cell`` (the rows the trial record keeps of a run's
    numbers per value), or ``{}`` when it has none."""
    out = {}
    for row in (summary or {}).get("cells") or []:
        level = row.get("level")
        if not isinstance(level, dict) or row.get("ok") != row.get("planned"):
            continue
        parent = {k: v for k, v in (row.get("cell") or {}).items() if k not in level}
        vals = ((row.get("metrics") or {}).get(quantity) or {}).get("values") or []
        if parent == cell.get("cell") and _in_every_run(vals, row):
            out[_level_key(level)] = math.fsum(vals) / len(vals)
    return out


# --- judging one evaluation --------------------------------------------------------------------------------------------


def _parse_limit(text):
    """``("<=" or ">=", number)``, read the way ``core.optimisation_plan`` reads a limit (a bound is inclusive)."""
    match = _LIMIT.match(str(text))
    if not match:
        return None
    try:
        number = float(match.group(2))
    except ValueError:
        return None
    return (_OPS[match.group(1)], number) if math.isfinite(number) else None


def _per_value_reason(kind, name, block):
    """Why a quantity returned per value of what each run compares inside it cannot be judged: a search needs one number."""
    inside = ", ".join(sorted(in_each_run(block))) or "the values each run compares"
    return (f"the {kind} `{name}` is returned per value of {inside}, but a search needs one number per design "
            f"(the plan's {kind} must name one number)")


def judge(block, values, reason=""):
    """What one evaluation gave: ``status`` (ok / failed), the ``objective``, each constrained quantity, how far past
    its limits the design is (``violation``, 0 when it meets every limit) and whether it is ``feasible``."""
    failed = {"status": "failed", "objective": None, "constraints": {}, "violation": None, "feasible": False,
              "reason": reason or "the simulation reported nothing for this design"}
    if not isinstance(values, dict):
        return failed
    quantity = block["objective"]["quantity"]
    if quantity not in values:
        return {**failed, "kind": NO_OBJECTIVE,
                "reason": f"the simulation returned {', '.join(sorted(map(str, values))[:8]) or 'nothing'} "
                          f"but not the objective `{quantity}`"}
    objective = values[quantity]
    if isinstance(objective, dict):
        return {**failed, "reason": _per_value_reason("objective", quantity, block)}
    if not _number(objective):
        return {**failed, "reason": f"the objective `{quantity}` is not a finite number ({objective!r})"}
    constraints, violation = {}, 0.0
    for c in block.get("constraints") or []:
        name = str(c["quantity"])
        limit = _parse_limit(c.get("limit"))
        if limit is None:  # never dropped: a limit that cannot be read is not a design that meets it
            return {**failed, "reason": f"the limit on `{name}` ({c.get('limit')!r}) cannot be read"}
        if name not in values:
            return {**failed, "reason": f"the simulation did not return `{name}`, which a limit is set on"}
        value = values[name]
        if isinstance(value, dict):
            return {**failed, "reason": _per_value_reason("constraint", name, block)}
        if not _number(value):
            return {**failed, "reason": f"`{name}` is not a finite number ({value!r})"}
        constraints[name] = float(value)
        op, bound = limit
        over = max(0.0, value - bound) if op == "<=" else max(0.0, bound - value)
        violation += over / max(1.0, abs(bound))
    return {"status": "ok", "objective": float(objective), "constraints": constraints, "violation": violation,
            "feasible": violation == 0.0, "reason": ""}


def _sign(block):
    return 1.0 if block["objective"]["direction"] == "minimise" else -1.0


def _rank(judged, sign):
    """Smaller is better: a feasible design by its objective, then an infeasible one by how far past its limits it is,
    then a failed one."""
    if judged["status"] != "ok":
        return (2, 0.0, 0.0)
    if judged["feasible"]:
        return (0, sign * judged["objective"], 0.0)
    return (1, judged["violation"], sign * judged["objective"])


def effective_method(block):
    """``(method, where it comes from)``: the plan's ``search_method``, or the rule ``core.optimisation_plan`` shows in
    plan.md (``exhaustive`` when every design fits the budget, ``global_then_local`` with a coarse scan, else
    ``bounded_local``). Kept equal to ``core.optimisation_plan.effective_method``."""
    method = block.get("search_method")
    if isinstance(method, str) and method:
        return method, "plan"
    space = Space(block["design_variables"])
    budget = block.get("evaluation_budget") if isinstance(block.get("evaluation_budget"), dict) else None
    count = space.count()
    if count is not None and budget is not None and count <= int(budget["starts"]) * int(budget["per_start"]):
        return "exhaustive", "rule"
    if isinstance(block.get("grid"), dict) and block["grid"]:
        return "global_then_local", "rule"
    return "bounded_local", "rule"


# --- the search ------------------------------------------------------------------------------------------------------


def _reached(value, target, sign):
    """Whether an objective ``value`` reaches ``target`` (a minimised objective at or below it, a maximised one at or
    above it)."""
    return bool(_number(value) and _number(target) and sign * (value - target) <= 0)


def _unit(value):
    """A unit as written, compared without case or spaces (``nm`` and `` NM`` are one unit); empty when none."""
    return "".join(str(value or "").split()).lower()


def _whole_multiple(value, step):
    """Whether ``value`` is a whole number of ``step`` (other than none), up to rounding."""
    k = value / step
    return round(k) != 0 and abs(k - round(k)) <= 1e-6 * max(1.0, abs(k))


def _same_result(a, b):
    """Two values a simulation returned are the same: numbers within a relative ``1e-9`` (two NaN alike), anything else
    equal."""
    if _number(a) and _number(b):
        return abs(float(a) - float(b)) <= _SAME_RESULT * max(abs(float(a)), abs(float(b)))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


class _Search:
    def __init__(self, block, seed, method, rounds=None, results=None, batch=False, stop_flat=True,
                 stop_stepped=True, stream=False, first_reply=None, shared=None, keep=None):
        self.block = block
        #: In a comparison of alternatives (:func:`compare`): the starting designs every alternative's search is given
        #: (:func:`shared_starts`; a list the comparison fills before any search starts), so every alternative starts
        #: from the same designs and none runs a global stage of its own. ``None`` for a search of one alternative.
        self.shared = shared
        #: The designs the local search was started from, in order (the first is the baseline): what the comparison
        #: of alternatives compares to say they were searched alike.
        self.start_designs = []
        #: What each Nelder-Mead start's first build showed (:meth:`_nelder_mead`).
        self.build_log = []
        #: The baseline's answer when it was asked for already (:func:`_first_evaluation`): used, counted and recorded
        #: as the search's first evaluation, not asked for again.
        self.first_reply = first_reply
        self.batch = bool(batch)
        #: Whether the starts running side by side are answered as each design finishes (:meth:`_stream`), not step by step.
        self.stream = bool(stream) and self.batch
        self.stop_flat = bool(stop_flat)
        self.stop_stepped = bool(stop_stepped)
        #: Answers asked for together (:meth:`evaluate_many`), by design key, each used once by :meth:`evaluate`.
        self.prefetched = {}
        self.space = Space(block["design_variables"])
        self.sign = _sign(block)
        self.seed = int(seed)
        self.rng = random.Random(f"fi-optimise|{self.seed}")
        budget = block.get("evaluation_budget") if isinstance(block.get("evaluation_budget"), dict) else {}
        self.starts = max(1, int(budget.get("starts") or 1))
        self.per_start = max(1, int(budget.get("per_start") or 1))
        self.total = self.starts * self.per_start
        requested, _where = (method, "plan") if method else effective_method(block)
        self.method_requested = requested
        self.method_used = requested
        self.method_why = ""
        self.rows = []
        #: For each row, where it stands in the step-by-step order (``(step, start)``), set only while the starts are
        #: answered as designs finish (:meth:`_stream`), which puts the rows back in that order afterwards.
        self.row_order = []
        self.order = None
        self.cache = {}
        self.used = 0
        #: Evaluations counted per starting point; while the starts run side by side (``own_caps``), each start's share
        #: of the budget is counted on its own evaluations, not on the whole search's.
        self.used_by_start = {}
        self.own_caps = False
        #: While the starts run side by side, each start's current share of the budget: what a start that converged did
        #: not spend is given to the starts still running (:meth:`_give_back`).
        self.shares = {}
        self.stopped = None
        self.notes = []
        self.run_not_used = []  # designs that finished when a stop fired but were not part of the search's record
        self.start_log = []
        self.start_order = []  # where each start's line stands in the step-by-step order, as ``row_order`` does
        self.failures_in_a_row = 0
        self.any_ok = False
        self.baseline = self.space.canonical(block["baseline"]["values"])
        #: The designs the plan names (``known_designs``, :func:`reference_designs`): each evaluated once, outside the
        #: budget and every watch, and a starting point after the baseline; ``None`` when the plan names none.
        self.references = reference_designs(block) if "known_designs" in block else None
        self.reference_log = []
        # A continued search (see the module docstring): each round asked for, and what it did.
        self.rounds = [r for r in (rounds or []) if isinstance(r, dict)]
        self.round_log = []
        self.target = None
        self.local_stage = "local"
        # Whether the design changes any result (see the module docstring): the results compared, the baseline's values
        # of them, the coordinates no design has moved yet, and how many designs returned the baseline's values.
        held = {str(block["objective"]["quantity"])} | {str(c.get("quantity")) for c in block.get("constraints") or []
                                                         if isinstance(c, dict)}
        self.held_results = held
        # The results the plan names besides the objective and the limits, and the names kept with them (``keep``: the
        # objective's own error, :func:`error_names`): each evaluation's row keeps them, so a search continued from FI's
        # record (core/optimise.py) has every design's results as the simulation gave them. ``keep`` is recorded only, never
        # watched: an error that may sit at 0 is rightly left out of the watch, and is still FI's fact of the evaluation.
        self.named = sorted(({str(r) for r in results or []} | {str(k) for k in keep or []}) - held)
        self.results = sorted({str(r) for r in results or []} | held) if set(results or []) - held else []
        self.base_results = None
        self.unmoved = set(self.space.free)
        self.as_baseline = 0
        self.no_effect = None
        # Whether the objective moves at all (``flat_objective``): the baseline's objective and whether it meets every
        # limit, the coordinates no design with that objective has moved yet, and how many designs gave it. Only designs
        # sampled across the whole space count (the coarse scan's and the global stage's); a local step near the baseline
        # shows nothing of the rest. The watch ends at the first design that gives another value, meets the limits
        # differently or fails.
        self.base_objective = None
        self.base_feasible = None
        self.flat_unmoved = set(self.space.free)
        self.flat_designs = 0
        self.flat_watch = True
        self.flat_objective = None
        # The plan's results beside the objective: their own copy of the names (``results`` is cleared once one moves),
        # the baseline's value of each, and the ones every counted flat design has left at that value.
        self.flat_names = sorted({str(r) for r in results or []} - {str(block["objective"]["quantity"])})
        self.flat_base = None
        self.flat_stayed = set()
        # Whether the objective takes more than a few values over the same designs (the same fact, with ``values``):
        # each value seen, with how many designs gave it and whether they met every limit (a value met both ways is two:
        # the search ranks them apart), and the coordinates none of them has moved yet. A failed design is not counted;
        # the watch ends at the first value past FEW_OBJECTIVE_VALUES.
        self.step_counts = []
        self.step_unmoved = set(self.space.free)
        self.step_designs = 0
        self.step_watch = True
        self.step_base = None
        # Whether the objective is counted in whole steps of one of the search's numerical settings
        # (``stepped_objective``): the settings that can be such a step (finer when smaller, in the objective's unit),
        # how many counted values other than zero are a whole multiple of each, and the coordinates not yet moved.
        unit = _unit(self.block.get("objective", {}).get("unit"))
        self.stepped_settings = {}
        for name, spec in (self.block.get("numerical_settings") or {}).items():
            if (isinstance(spec, dict) and _number(spec.get("search")) and spec["search"] > 0 and unit
                    and str(spec.get("finer") or "smaller") == "smaller" and _unit(spec.get("unit")) == unit):
                self.stepped_settings[str(name)] = float(spec["search"])
        self.stepped_hits = dict.fromkeys(self.stepped_settings, 0)
        self.stepped_nonzero = 0
        self.stepped_designs = 0
        self.stepped_unmoved = set(self.space.free)
        self.stepped_watch = bool(self.stepped_settings)
        self.stepped_objective = None

    def _take_scan(self, scan):
        """The coarse scan's evaluated designs (not counted against the budget)."""
        for item in scan or []:
            try:
                design = self.space.canonical(item["design"])
            except (KeyError, TypeError, ValueError):
                continue
            key = self.space.key(design)
            if key in self.cache:
                continue
            judged = judge(self.block, item.get("values"), str(item.get("reason") or ""))
            self.cache[key] = judged
            self.any_ok = self.any_ok or judged["status"] == "ok"
            self._row(design, judged, "scan", None, item.get("elapsed_s"), counted=False, values=item.get("values"))
            self._watch_objective(design, key, judged, "scan", item.get("values"), stop=False)
        # Decided on the whole scan, every setting recorded first: one that gives another value ends the watch.
        self._stepped_stop()
        self._flat_stop()
        self._steps_stop()

    # one evaluation

    def _row(self, design, judged, stage, start, elapsed, counted=True, values=None):
        row = {"event": "evaluation", "n": len(self.rows) + 1, "stage": stage, "start": start, "design": dict(design),
               "objective": judged["objective"], "constraints": dict(judged["constraints"]),
               "feasible": judged["feasible"], "status": judged["status"],
               "method": ("scan" if stage == "scan" else "bounded_local" if stage == "continued" else
                          self.method_used), "counted": counted,
               "elapsed_s": elapsed if _number(elapsed) else None}
        if judged.get("reason"):
            row["reason"] = judged["reason"]
        if judged.get("kind"):
            row["failure"] = judged["kind"]
        named = {n: values[n] for n in self.named if n in values} if isinstance(values, dict) else {}
        if named:
            row["results"] = named
        self.rows.append(row)
        self.row_order.append(self.order)
        return row

    def evaluate(self, design, stage, start, cap=None):
        """Evaluate one design (a generator: it yields the request). A design already evaluated is not evaluated again
        and costs nothing; ``cap`` is where the current local search's share of the budget ends."""
        design = self.space.canonical(design)
        key = self.space.key(design)
        if key in self.cache:
            return self.cache[key]
        if self.stopped is not None:
            raise _Stop()
        cap = self._cap(start, cap)
        if cap is not None and (self.used_by_start.get(start, 0) if self.own_caps else self.used) >= cap:
            raise _StartDone("budget")
        if self.used >= self.total:
            self.stopped = "budget"
            raise _Stop()
        if key in self.prefetched:
            reply = self.prefetched.pop(key)
        else:
            reply = yield {"kind": "evaluate", "cell": cell_of(self.block, design), "design": dict(design),
                           "stage": stage, "start": start}
        reply = reply if isinstance(reply, dict) else {"failed": "no answer for this design"}
        if reply.get("stop"):
            self.stopped = str(reply["stop"])
            raise _Stop()
        if key in self.cache:
            # Another start, running beside this one, asked for the same design in the same batch and was answered
            # first: as one after another, the second costs nothing.
            return self.cache[key]
        judged = judge(self.block, reply.get("values") if "values" in reply else None, str(reply.get("failed") or ""))
        self.used += 1
        self.used_by_start[start] = self.used_by_start.get(start, 0) + 1
        self.cache[key] = judged
        self._row(design, judged, stage, start, reply.get("elapsed_s"), values=reply.get("values"))
        self._watch_effect(design, key, reply.get("values") if judged["status"] == "ok" else None)
        self._watch_objective(design, key, judged, stage, reply.get("values"))
        if judged["status"] == "ok":
            self.any_ok, self.failures_in_a_row = True, 0
            if self.target is not None and judged["feasible"] and _reached(judged["objective"], self.target, self.sign):
                # A continued search stops as soon as a design that meets every limit reaches the person's target.
                self.stopped = "target"
                raise _Stop()
        else:
            self.failures_in_a_row += 1
            if not self.any_ok and self.failures_in_a_row >= _FAILURES_BEFORE_GIVING_UP:
                self.stopped = "failures"
                raise _Stop()
        return judged

    def _evaluate_references(self):
        """Evaluate each design the plan names (a generator), once, at this alternative: outside the budget (not counted,
        no budget or share stop), and outside every watch, the failure count and a continued search's target, so the
        search's own designs and stops are the ones it has without them. A design the search or its scan has evaluated
        already is not evaluated again: its row is the reference's value. A time stop ends the search as for any design."""
        if not self.references:
            return
        for ref in self.references[0]:
            if any(entry["index"] == ref["index"] for entry in self.reference_log):
                continue
            design = ref["design"]
            key = self.space.key(design)
            if key in self.cache:
                row = self._judged_row(design)
                self.reference_log.append({"index": ref["index"], "evaluation": row["n"] if row else None,
                                           "stage": row["stage"] if row else None})
                continue
            if self.stopped is not None:
                raise _Stop()
            reply = yield {"kind": "evaluate", "cell": cell_of(self.block, design), "design": dict(design),
                           "stage": REFERENCE, "start": REFERENCE}
            reply = reply if isinstance(reply, dict) else {"failed": "no answer for this design"}
            if reply.get("stop"):
                self.stopped = str(reply["stop"])
                raise _Stop()
            judged = judge(self.block, reply.get("values") if "values" in reply else None, str(reply.get("failed") or ""))
            self.cache[key] = judged
            row = self._row(design, judged, REFERENCE, REFERENCE, reply.get("elapsed_s"), counted=False,
                            values=reply.get("values"))
            self.reference_log.append({"index": ref["index"], "evaluation": row["n"], "stage": REFERENCE})

    def _with_references(self, points):
        """``points`` (units of the cube, the baseline's first) with the designs the plan names after the first, each
        once, cut to ``starts``: a design the plan names is also a starting point of the local search."""
        if not self.references or not self.references[0] or not points:
            return points
        keys = {self.space.key(self.space.canonical(self.space.design(p))) for p in points[:1]}
        added = []
        for ref in self.references[0]:
            key = self.space.key(ref["design"])
            if key not in keys:
                keys.add(key)
                added.append(self.space.unit(ref["design"]))
        return (points[:1] + added + points[1:])[: max(self.starts, 1)]

    def evaluate_many(self, designs, stage, start, cap=None):
        """Evaluate designs chosen before any of their answers is read (a generator): with ``batch``, the ones the
        budget still allows are asked for together, then each is judged in order by :meth:`evaluate`, as one after
        another would be (a design after a stop is evaluated but never judged or recorded)."""
        designs = [self.space.canonical(d) for d in designs]
        if (self.batch or self.own_caps) and self.stopped is None and len(designs) > 1:
            room = self.total - self.used
            cap = self._cap(start, cap)
            if cap is not None:
                room = min(room, cap - (self.used_by_start.get(start, 0) if self.own_caps else self.used))
            todo, keys = [], set()
            for design in designs:
                key = self.space.key(design)
                if key in self.cache or key in keys or key in self.prefetched:
                    continue
                if len(todo) >= room:
                    break
                keys.add(key)
                todo.append(design)
            if len(todo) > 1:
                # Inside starts run side by side, one request: the batch of every start is made from it (_side_by_side).
                replies = yield from self._ask_all([
                    {"kind": "evaluate", "cell": cell_of(self.block, d), "design": dict(d), "stage": stage,
                     "start": start} for d in todo], together=self.batch or self.own_caps)
                for k, design in enumerate(todo):
                    self.prefetched[self.space.key(design)] = replies[k] if k < len(replies) else None
                mine = [self.space.key(d) for d in todo]
            else:
                mine = []
        else:
            mine = []
        out = []
        try:
            for design in designs:
                out.append((yield from self.evaluate(design, stage, start, cap)))
        finally:
            # Only this call's answers: starts running side by side each hold their own.
            for key in mine:
                self.prefetched.pop(key, None)
        return out

    def _fs(self, points, stage, start, cap):
        """:meth:`_f` for points chosen together (:meth:`evaluate_many`)."""
        judged = yield from self.evaluate_many([self.space.design(u) for u in points], stage, start, cap)
        return [_rank(j, self.sign) for j in judged]

    def _watch_effect(self, design, key, values):
        """Stop the search (``no_effect``) once enough designs, moving every number of the design between them, returned
        the baseline's value of every result compared. A design that changes one of them ends the watch."""
        if not self.results or not isinstance(values, dict):
            return
        got = {n: values[n] for n in self.results if n in values}
        if key == self.space.key(self.baseline):
            # Only the objective and the limits back from the simulation: a plateau of the objective is not a sign.
            self.base_results = got if set(got) - self.held_results else None
            if self.base_results is None:
                self.results = []
            return
        if self.base_results is None:
            return
        if set(got) != set(self.base_results) or not all(_same_result(got[n], self.base_results[n]) for n in got):
            self.results = []
            return
        here, base = self.space.flat(design), self.space.flat(self.baseline)
        self.unmoved -= {k for k in self.unmoved if not _same_result(here[k], base[k])}
        self.as_baseline += 1
        if self.as_baseline >= NO_EFFECT_DESIGNS and not self.unmoved:
            self.no_effect = {"designs": self.as_baseline, "results": sorted(self.base_results)}
            self.stopped = "no_effect"
            self.results = []  # the watch has fired: a design evaluated after the stop (the best one's report) is not watched
            raise _Stop()

    def _watch_objective(self, design, key, judged, stage, values=None, stop=True):
        """The watches of the objective: whole steps of a setting first (its record names the setting), then one value
        (its record also names the results that stayed), then a few values."""
        self._watch_stepped(design, key, judged, stage, stop)
        self._watch_flat(design, key, judged, stage, values, stop)
        self._watch_steps(design, key, judged, stage, stop)

    def _watch_flat(self, design, key, judged, stage, values=None, stop=True):
        """Stop the search (``flat_objective``) once enough designs sampled across the space (the coarse scan's and the
        global stage's), moving every number of the design between them, gave the baseline's value of the objective and
        met the limits as it did. A design that gives another value, meets them differently or fails ends the watch.
        ``stop=False`` only counts the design (the coarse scan's, decided once all of it is recorded: :meth:`_flat_stop`).
        ``values``: the results the simulation gave for the design, for the tally of those that stayed at the baseline's."""
        if not self.flat_watch or self.stopped is not None:
            return
        if judged["status"] != "ok" or not _number(judged.get("objective")):
            self.flat_watch = False
            return
        if key == self.space.key(self.baseline):
            self.base_objective, self.base_feasible = float(judged["objective"]), bool(judged["feasible"])
            if isinstance(values, dict):
                self.flat_base = {n: values[n] for n in self.flat_names if n in values}
                self.flat_stayed = set(self.flat_base)
            return
        if self.base_objective is None:
            return
        if not _same_result(judged["objective"], self.base_objective) or bool(judged["feasible"]) != self.base_feasible:
            self.flat_watch = False
            return
        if stage not in ("scan", "global"):
            return
        here, base = self.space.flat(design), self.space.flat(self.baseline)
        self.flat_unmoved -= {k for k in self.flat_unmoved if not _same_result(here[k], base[k])}
        self.flat_designs += 1
        if self.flat_base:
            got = values if isinstance(values, dict) else {}
            self.flat_stayed -= {n for n in self.flat_stayed if n not in got or not _same_result(got[n], self.flat_base[n])}
        if stop:
            self._flat_stop()

    def _flat_stop(self):
        """Record the fact (``flat_objective``) when the watch still holds over enough designs moving every number, and
        stop the search then unless ``stop_flat`` is off (the plan has been revised for it already): the watch ends."""
        if (self.flat_watch and self.stopped is None and self.flat_objective is None
                and self.flat_designs >= NO_EFFECT_DESIGNS and not self.flat_unmoved):
            base = set(self.flat_base or {})
            self.flat_objective = {"designs": self.flat_designs, "objective": self.base_objective,
                                   "feasible": bool(self.base_feasible), "stayed": sorted(self.flat_stayed),
                                   "moved": sorted(base - self.flat_stayed), "stopped": self.stop_flat}
            self.flat_watch = False
            if self.stop_flat:
                self.stopped = "flat_objective"
                raise _Stop()

    def _watch_stepped(self, design, key, judged, stage, stop=True):
        """Count whether the objective of a design sampled across the space (or of the baseline) is a whole multiple of
        each step setting; ``stop=False`` only counts it (:meth:`_stepped_stop` decides)."""
        if not self.stepped_watch or self.stopped is not None:
            return
        if judged["status"] != "ok" or not _number(judged.get("objective")):
            return
        baseline = key == self.space.key(self.baseline)
        if not baseline and stage not in ("scan", "global"):
            return
        value = float(judged["objective"])
        if abs(value) > _SAME_RESULT:
            self.stepped_nonzero += 1
            for name, step in self.stepped_settings.items():
                if _whole_multiple(value, step):
                    self.stepped_hits[name] += 1
        if baseline:
            return
        here, base = self.space.flat(design), self.space.flat(self.baseline)
        self.stepped_unmoved -= {k for k in self.stepped_unmoved if not _same_result(here[k], base[k])}
        self.stepped_designs += 1
        if stop:
            self._stepped_stop()

    def _stepped_stop(self):
        """Record the fact (``stepped_objective``) when enough designs moving every number gave enough values other than
        zero and enough of them sit on the step of one setting; stop the search then unless ``stop_stepped`` is off.
        Decided once, at the same point as the other watches: the watch ends either way."""
        if not (self.stepped_watch and self.stopped is None and self.stepped_designs >= NO_EFFECT_DESIGNS
                and not self.stepped_unmoved):
            return
        self.stepped_watch = False
        name, hits = max(self.stepped_hits.items(), key=lambda item: item[1])
        if self.stepped_nonzero < STEPPED_MIN_VALUES or hits < STEPPED_SHARE * self.stepped_nonzero:
            return
        self.stepped_objective = {"designs": self.stepped_designs, "setting": name, "step": self.stepped_settings[name],
                                  "unit": str(self.block.get("objective", {}).get("unit") or ""), "on_step": hits,
                                  "nonzero": self.stepped_nonzero, "stopped": self.stop_stepped}
        if self.stop_stepped:
            self.stopped = "stepped_objective"
            raise _Stop()

    def _watch_steps(self, design, key, judged, stage, stop=True):
        """Count the objective's value of a design sampled across the space (the coarse scan's and the global stage's)
        or of the baseline; ``stop=False`` only counts it (:meth:`_steps_stop` decides)."""
        if not self.step_watch or self.stopped is not None:
            return
        if judged["status"] != "ok" or not _number(judged.get("objective")):
            return
        baseline = key == self.space.key(self.baseline)
        if not baseline and stage not in ("scan", "global"):
            return
        value, feasible = float(judged["objective"]), bool(judged["feasible"])
        for level in self.step_counts:
            if _same_result(level[0], value) and level[2] == feasible:
                level[1] += 1
                break
        else:
            self.step_counts.append([value, 1, feasible])
            if len(self.step_counts) > FEW_OBJECTIVE_VALUES:
                self.step_watch = False
                return
        if baseline:
            self.step_base = value
            return
        here, base = self.space.flat(design), self.space.flat(self.baseline)
        self.step_unmoved -= {k for k in self.step_unmoved if not _same_result(here[k], base[k])}
        self.step_designs += 1
        if stop:
            self._steps_stop()

    def _steps_stop(self):
        """Record the fact (``flat_objective`` with ``values``, the most common first) when enough designs moving every
        number gave the objective no more than a few values, and two of them gave the same value away from the most
        common one (a step, given again), unless the one-value watch has recorded it already; stop the search then
        unless ``stop_flat`` is off."""
        if (self.step_watch and self.stopped is None and self.flat_objective is None
                and self.step_designs >= NO_EFFECT_DESIGNS and not self.step_unmoved):
            values = sorted((list(level) for level in self.step_counts), key=lambda level: -level[1])
            if not any(level[1] >= 2 for level in values[1:]):
                # Every design away from the common value gave a value of its own: the objective may move smoothly in a
                # region the sampled designs only touched (a window that opens), not in steps. Watched on.
                return
            self.flat_objective = {"designs": self.step_designs, "objective": values[0][0], "values": values,
                                   "start": self.step_base, "stayed": [], "moved": [], "stopped": self.stop_flat}
            self.step_watch = False
            if self.stop_flat:
                self.stopped = "flat_objective"
                raise _Stop()

    def rank(self, design):
        return _rank(self.cache[self.space.key(self.space.canonical(design))], self.sign)

    def _f(self, u, stage, start, cap):
        judged = yield from self.evaluate(self.space.design(u), stage, start, cap)
        return _rank(judged, self.sign)

    # starting points

    def _lhs(self, n):
        """``n`` points of a Latin hypercube in the unit cube."""
        if n <= 0:
            return []
        columns = []
        for _ in range(self.space.dims):
            strata = list(range(n))
            self.rng.shuffle(strata)
            columns.append([(s + self.rng.random()) / n for s in strata])
        return [[columns[d][i] for d in range(self.space.dims)] for i in range(n)]

    def _best_designs(self, n, *, exclude=(), stages=None):
        """The best ``n`` distinct designs evaluated so far (feasible ones first), leaving out ``exclude``."""
        seen, out = set(exclude), []
        # (a design the plan names is not one the search found: never one of its best designs)
        rows = [r for r in self.rows if r["status"] == "ok" and r["stage"] != REFERENCE
                and (stages is None or r["stage"] in stages)]
        for row in sorted(rows, key=lambda r: self.rank(r["design"])):
            key = self.space.key(self.space.canonical(row["design"]))
            if key in seen:
                continue
            seen.add(key)
            out.append(row["design"])
            if len(out) >= n:
                break
        return out

    def _starting_points(self):
        """The baseline, then the designs the plan names, then the best points of the coarse scan, then a Latin hypercube
        sample: ``starts`` in all."""
        points = self._with_references([self.space.unit(self.baseline)])
        taken = [self.space.key(self.space.canonical(self.space.design(p))) for p in points]
        if self.shared is not None:
            # The same designs for every alternative of a comparison; each is evaluated under this alternative (a design
            # the scan measured at this very alternative is already its own row, free as in any search).
            extra = [d for d in self.shared if self.space.key(d) not in taken][: self.starts - len(points)]
        else:
            extra = self._best_designs(self.starts - len(points), exclude=taken, stages=("scan",))
        points += [self.space.unit(d) for d in extra]
        points += self._lhs(self.starts - len(points))
        points = points[: self.starts]
        self.start_designs = [self.space.canonical(self.space.design(p)) for p in points]
        return points

    # the methods

    def run(self):
        try:
            probe, starts = None, None
            library = self.method_used.startswith(("scipy:", "optuna:"))
            if not library and self.method_used not in BUILT_IN:
                self._fall_back(f"{self.method_used} is not a method FI knows")
            if (not library and self.method_used in ("bounded_local", "global_then_local") and self.space.dims + 1 > self.per_start
                    and any(_shape(v) is not None for v in self.space.variables) and not self._cma_fits()):
                self.notes.append(
                    f"the design has {self.space.dims} numbers to change, so a local search needs {self.space.dims + 1} "
                    f"evaluations just to start; {self.per_start} are allowed from each starting point, so a search may stop "
                    "before it improves anything (a library method, or more evaluations per starting point, fits better)")
            # The baseline first, always, at the search's settings; then the coarse scan (not counted in the budget).
            if self.first_reply is not None:
                self.prefetched[self.space.key(self.baseline)] = self.first_reply
            yield from self.evaluate(self.baseline, "baseline", 0)
            if isinstance(self.block.get("grid"), dict) and self.block["grid"]:
                scan = yield {"kind": "scan", "grid": scan_grid(self.block)}
                self._take_scan(scan if isinstance(scan, list) else [])
            if self.method_used != "exhaustive":
                # The designs the plan names, before the search's own stages (an exhaustive run evaluates them among its
                # combinations, and names them after).
                yield from self._evaluate_references()
            if library:
                # A library the quest's environment lacks is said once, before anything else is evaluated.
                starts = self._starting_points()
                probe = yield {"kind": "drive", "spec": self._drive_spec([], starts)}
                if not self._library_usable(probe):
                    self._fall_back(self._library_why(probe))
            if self.method_used == "exhaustive":
                yield from self._exhaustive()
            elif self.method_used.startswith(("scipy:", "optuna:")):
                yield from self._library(probe, starts)
            elif starts is not None:
                yield from self._local_starts(starts, first_cap=self.per_start)
            elif self.method_used == "global_then_local":
                yield from self._global_then_local()
            else:
                yield from self._local_starts(self._starting_points(), first_cap=self.per_start)
        except _Stop:
            pass
        if self.stopped is None:
            # Every starting point converged, or used its share of the budget before it did (``share``).
            self.stopped = ("budget" if self.used >= self.total else
                            "share" if any(s["stopped_because"] == "budget" for s in self.start_log) else "converged")
        for index, spec in enumerate(self.rounds if self.stopped not in ("no_effect", "flat_objective", "stepped_objective",
                                                                         "scan_unchanged", "design_unread")
                                     else []):
            yield from self._round(index, spec)
        return self._outcome()

    # a continued search

    def _best_row(self):
        feasible = [r for r in self.rows if r["status"] == "ok" and r["feasible"] and r["stage"] != REFERENCE]
        return min(feasible, key=lambda r: (self.sign * r["objective"], r["n"])) if feasible else None

    def _round(self, index, spec):
        """One round of a continued search: ``added`` more evaluations, from the best design so far, toward the target
        when one is given (``search_target``, the person's target moved to the search's own settings, when the check
        at finer settings showed how far apart they are)."""
        added = max(1, int(spec.get("added") or self.per_start))
        target = float(spec["target"]) if _number(spec.get("target")) else None
        aim = float(spec["search_target"]) if _number(spec.get("search_target")) else target
        before = self._best_row()
        log = {"round": index + 1, "added": added, "target": target, "asked": str(spec.get("asked") or "")[:300],
               "from": dict(before["design"]) if before else dict(self.baseline),
               "best_before": before["objective"] if before else None, "evaluations": 0}
        if aim is not None and aim != target:
            log["search_target"] = aim
        if spec.get("auto"):
            log["by"] = "FI"  # FI continued it itself: the search was still improving when its budget ran out
        # The round spends what it was given, never what an earlier part of the search left unused; the budget the
        # record states is the plan's and every round's.
        budget_after = self.total + added
        if self.stopped in ("time", "failures", "the simulation could not be loaded"):
            log.update(stopped_because="not_run", not_run_because=self.stopped)
        elif aim is not None and before is not None and _reached(before["objective"], aim, self.sign):
            log.update(stopped_because="target")
        else:
            used, starts_before = self.used, len(self.start_log)
            first = 1 + max((r["start"] for r in self.rows if isinstance(r.get("start"), int)), default=-1)
            self.total = self.used + added
            self.stopped, self.target, self.local_stage = None, aim, "continued"
            try:
                # From the best design so far, with the whole added budget; what it leaves when it converges goes to new
                # starting points (a share of ``per_start`` each), so the search does not stay in one valley.
                yield from self._local(self.space.unit(log["from"]), first, self.total)
                left = self.total - self.used
                if left > 0:
                    yield from self._local_starts(self._lhs(max(1, left // self.per_start)), offset=first + 1)
            except _Stop:
                pass
            finally:
                self.target, self.local_stage = None, "local"
            if self.stopped is None:
                mine = self.start_log[starts_before:]
                self.stopped = ("budget" if self.used >= self.total else
                                "share" if any(s["stopped_because"] == "budget" for s in mine) else "converged")
            log.update(evaluations=self.used - used, starts=len(self.start_log) - starts_before, stopped_because=self.stopped)
        self.total = budget_after
        after = self._best_row()
        log.update(best_after=after["objective"] if after else None,
                   design_after=dict(after["design"]) if after else None,
                   target_reached=bool(target is not None and after is not None
                                       and _reached(after["objective"], target, self.sign)))
        self.round_log.append(log)

    def _fall_back(self, why):
        self.method_why = f"{why}; the built-in bounded_local search was used instead"
        self.notes.append(f"{self.method_requested} was asked for, but {self.method_why}")
        for row in self.rows:  # the baseline, evaluated before the method was known not to run: under the one that did
            if row["method"] == self.method_used:
                row["method"] = "bounded_local"
        self.method_used = "bounded_local"

    def _local_starts(self, points, *, first_cap=None, offset=0):
        if self._cma_fits():
            if len(points) > 1 and CMA_SPLIT:
                # Many continuous design numbers: a CMA-ES from each starting point, side by side, each on its share of
                # the budget (what a start that converged leaves goes to the others, :meth:`_give_back`), whichever method
                # placed the starting points. When every start converged before the budget was spent, the rest goes to
                # restarts with a larger population (:meth:`_cma_restarts`).
                yield from self._side_by_side(points, offset, cma=True)
                if self.used < self.total and self.stopped is None:
                    yield from self._cma_restarts(points, offset, first=len(points), lam=2 * self._cma_lam())
                return
            if len(points) > 1:
                note = (f"the design has {self.space.dims} continuous numbers, so the local search is one CMA-ES that spends "
                        f"the budget from the first starting point and begins again from the next only when it converges, "
                        f"not {len(points)} separate searches (on test functions with a known optimum, one run found the "
                        "better design than separate ones in 35 of 36 cases)")
                if note not in self.notes:
                    self.notes.append(note)
            yield from self._cma_restarts(points, offset)
            return
        if len(points) > 1:
            # The starting points do not depend on each other's answers: they run side by side (_side_by_side), however
            # many evaluations run at the same time, so the search is the same on any machine.
            yield from self._side_by_side(points, offset)
            return
        for index, u0 in enumerate(points):
            if self.used >= self.total:
                self.stopped = "budget"
                break
            left = len(points) - index
            share = self.per_start if first_cap is not None else max(1, (self.total - self.used) // left)
            first = index == 0 and first_cap is not None
            cap = first_cap if first else self.used + share
            # The first starting point is the baseline, whose evaluation (the search's first) is its own.
            yield from self._local(u0, offset + index, min(cap, self.total),
                                   began=cap - self.per_start if first else None)

    def _ask_all(self, requests, together):
        """The answers to ``requests`` (designs chosen before any answer is read), in order: asked for in one request
        when ``together``, else one after another."""
        if len(requests) == 1:
            return [(yield requests[0])]
        if together:
            replies, todo = [], list(requests)
            while todo:
                # While no answer has worked, ask only for as many designs as it takes to give up if all of them fail,
                # and look at the answers before asking for more: a broken simulation costs those, not the whole batch.
                # Once one works (or one is known to), the rest are asked for together, as before.
                step = len(todo)
                if not self._worked(replies):
                    step = min(step, max(1, _FAILURES_BEFORE_GIVING_UP - self.failures_in_a_row - len(replies)))
                if step == 1:
                    got = [(yield todo[0])]
                else:
                    got = yield {"kind": "evaluate_many", "requests": todo[:step]}
                    got = list(got) if isinstance(got, list) else []
                replies.extend(got)
                todo = todo[len(got):] if got else []
                if not self._worked(replies) and self.failures_in_a_row + len(replies) >= _FAILURES_BEFORE_GIVING_UP:
                    break  # the search gives up on the answers so far: it asks for no more
                if any(isinstance(r, dict) and r.get("stop") for r in got):
                    break
            return replies
        out = []
        for request in requests:
            out.append((yield request))
        return out

    def _worked(self, replies):
        """Whether the search has an answer that worked: one it judged already, or one of ``replies``."""
        return self.any_ok or any(
            judge(self.block, r.get("values") if isinstance(r, dict) else None,
                  str(r.get("failed") or "") if isinstance(r, dict) else "")["status"] == "ok" for r in replies)

    def _cap(self, start, cap):
        """Where a local search's share of the budget ends: its ``cap``, or, while the starts run side by side, the share
        it holds now (a start that converged gave its unused evaluations to the others)."""
        if cap is not None and self.own_caps:
            return self.shares.get(start, cap)
        return cap

    def _give_back(self, finished, live):
        """The evaluations the start ``finished`` did not use of its share, shared out evenly among the starts ``live``
        (the lowest numbers take the remainder), so the plan's whole budget is spent across its starts."""
        left = self.shares.get(finished, 0) - self.used_by_start.get(finished, 0)
        if left <= 0 or not live:
            return
        self.shares[finished] -= left
        each, extra = divmod(left, len(live))
        for k, other in enumerate(sorted(live)):
            self.shares[other] = self.shares.get(other, 0) + each + (1 if k < extra else 0)

    def _side_by_side(self, points, offset, cma=False):
        """The local searches from ``points`` at the same time, each on its own share of the budget (``per_start``, or an
        even share of what is left; a start that converges first gives what it did not use to the others): every step,
        each start's next design (or designs) are asked for together in one batch, and each start goes on from its own
        answers exactly as it would alone. A design two starts ask for at
        once is evaluated once. A stop of the whole search (budget, time) ends every start, each recorded."""
        # Each start's share counts what it has used already (the first start's is the baseline's evaluation): an even
        # share of what is left and what the starts used, at most ``per_start``. When it is short of ``per_start``, the
        # remainder goes to the first starts, so none of the budget is left over.
        n = max(1, len(points))
        room = self.total - self.used + sum(self.used_by_start.get(offset + i, 0) for i in range(n))
        share = max(1, min(self.per_start, room // n))
        extra = room - share * n if share < self.per_start else 0
        self.own_caps = True
        self.shares = {offset + i: share + (1 if i < extra else 0) for i in range(n)}
        # Streamed: each start also has a look-ahead copy (:meth:`_look_ahead`), made before any start takes its first step.
        look = ([self._look_ahead(u0, offset + i, i, cma) for i, u0 in enumerate(points)]
                if self.stream and len(points) > 1 else [])
        gens = {i: self._local(u0, offset + i, self.shares[offset + i], cma=cma) for i, u0 in enumerate(points)}
        pending = {}
        try:
            for i, gen in list(gens.items()):
                try:
                    pending[i] = next(gen)
                except StopIteration:
                    del gens[i]
                    self._give_back(offset + i, [offset + j for j in gens])
            while pending and not self.stream:
                asked, where, index = [], [], {}
                for i in sorted(pending):
                    request = pending[i]
                    parts = request["requests"] if request["kind"] == "evaluate_many" else [request]
                    slots = []
                    for part in parts:
                        key = self.space.key(self.space.canonical(part["design"]))
                        if key not in index:  # a design two starts ask for at once is evaluated once
                            index[key] = len(asked)
                            asked.append(part)
                        slots.append(index[key])
                    where.append((i, slots, request["kind"]))
                replies = yield from self._ask_all(asked, together=self.batch)
                pending = {}
                for i, slots, kind in where:
                    got = [replies[k] if k < len(replies) else None for k in slots]
                    answer = got if kind == "evaluate_many" else got[0]
                    try:
                        pending[i] = gens[i].send(answer)
                    except StopIteration:
                        del gens[i]
                        self._give_back(offset + i, [offset + j for j in gens])
            if pending and self.stream:
                yield from self._stream(gens, pending, offset, look)
        except _Stop:
            for i, gen in gens.items():
                try:
                    gen.throw(_Stop())
                except (_Stop, StopIteration):
                    pass
            raise
        finally:
            self.own_caps = False
            self.shares = {}

    def _look_ahead(self, u0, start, number, cma):
        """A light copy of the search that runs the local search of one start alone, for :meth:`_stream` to see what the start
        will ask for next. It is made before any start takes a step, with the random draws the earlier starts take at their
        first step already taken, so it asks for the designs the start asks for; it shares the block, the space and a read
        layer of the cache with the search (its own writes stay in the copy), and what it does is never recorded (a design it asks for that the search does not is only run, and listed apart if the
        search stops). Returns ``[copy, its generator, its pending request or None]``."""
        # Only what this start's search changes is copied. The record (rows, start log, notes, the rounds and the designs run
        # but not used) starts empty, the designs already evaluated are read through from the search's own cache, and the
        # block and the space are shared: with many starts over a large coarse scan, a full copy for each start would hold
        # the scan once per start.
        shared = ("rows", "row_order", "start_log", "start_order", "cache", "block", "space", "notes", "run_not_used",
                  "rounds", "round_log")
        copy_ = copy.copy(self)
        for name, value in vars(self).items():
            if name not in shared:
                setattr(copy_, name, copy.deepcopy(value))
        copy_.rows, copy_.row_order, copy_.start_log, copy_.start_order = [], [], [], []
        copy_.notes, copy_.run_not_used, copy_.rounds, copy_.round_log = [], [], [], []
        copy_.cache = collections.ChainMap({}, self.cache)
        for _ in range(number):
            copy_.rng.randrange(2 ** 32)
        gen = copy_._local(u0, start, copy_.shares[start], cma=cma)
        return [copy_, gen, None]

    def _stream(self, gens, pending, offset, look=()):
        """:meth:`_side_by_side` with every start's designs sent to the pool at once and answered as they finish: every
        design a start asks for goes to the pool when it is asked (``{"kind": "evaluate_stream", "requests": [...]}``,
        each with an ``id``), the driver answers with the ones that finished (``[(id, answer), ...]``, at least one), and a
        place in the pool is refilled the moment a design ends. The answers are used in the order the starts asked, not the
        order the designs finished in: a start goes on once all the designs of its own step are answered and every start
        that asked before it has gone on, so the rows, the budget charged and the design at which a count-threshold stop
        (``no_effect``, ``flat_objective``, ``stepped_objective``) fires depend on the plan alone, whatever the timing. The
        search itself therefore waits for a slow design, but the pool does not: each start also has a look-ahead copy
        (:meth:`_look_ahead`) that goes on as soon as its own answers are in and sends the designs it asks for to the pool
        early, so the search finds them answered when its turn comes. The copy changes nothing that is recorded: a design
        it asked for that the search never asks is only run, and listed apart if the search stops. A design two starts ask
        for is evaluated once and charged to the one that asked first. When a stop fires, designs that had already finished
        but come after it in that order are no part of
        the rows, the budget or the best; they are listed apart in the outcome (``run_not_used``)."""
        steps = {i: 0 for i in gens}
        needs = {}  # start -> the keys of the designs its step asks for, in order
        line = []  # the starts in the order they asked: they are answered in this order, whatever order designs finish in
        answers = {}  # key -> answer
        inflight = set()
        first_row, first_start = len(self.rows), len(self.start_log)
        new = []  # designs asked for and not yet handed to the pool
        asked = {}  # key -> the design asked for
        ahead = {}  # start -> [look-ahead copy, its generator, the request it waits on]
        for number, (copy_, gen, _none) in enumerate(look):
            try:
                ahead[number] = [copy_, gen, next(gen)]
            except Exception:  # noqa: BLE001 -- a look-ahead only helps: whatever ends it, the search goes on without it
                pass

        def look_ahead():
            """Let every look-ahead copy go on as far as the answers in hand take it; the designs it asks for next go to
            the pool at once, so a place in the pool is not idle while the search waits for a slow design."""
            moved = True
            while moved:
                moved = False
                for number in sorted(ahead):
                    copy_, gen, request = ahead[number]
                    parts = request["requests"] if request["kind"] == "evaluate_many" else [request]
                    keys = []
                    for part in parts:
                        key = self.space.key(self.space.canonical(part["design"]))
                        keys.append(key)
                        if key not in answers and key not in inflight:
                            inflight.add(key)
                            asked[key] = part["design"]
                            new.append(dict(part, id=key))
                    if not all(k in answers for k in keys):
                        continue
                    got = [answers[k] for k in keys]
                    try:
                        ahead[number][2] = gen.send(got if request["kind"] == "evaluate_many" else got[0])
                        moved = True
                    except Exception:  # noqa: BLE001 -- over (converged, stopped or its share spent), or a fault: drop it
                        del ahead[number]

        try:
            while pending:
                for i in sorted(pending):
                    if i in needs:
                        continue
                    request = pending[i]
                    parts = request["requests"] if request["kind"] == "evaluate_many" else [request]
                    keys = []
                    for part in parts:
                        key = self.space.key(self.space.canonical(part["design"]))
                        keys.append(key)
                        if key not in answers and key not in inflight and key not in self.cache:
                            inflight.add(key)
                            asked[key] = part["design"]
                            new.append(dict(part, id=key))
                    needs[i] = (keys, request["kind"])
                    line.append(i)
                look_ahead()
                went = False
                # Designs may finish in any order, but a start goes on only once every start that asked before it has:
                # what is recorded, what is charged and where a count-threshold stop fires then depend on the plan alone.
                while line and all(k in answers or k in self.cache for k in needs[line[0]][0]):
                    i = line.pop(0)
                    keys, kind = needs.pop(i)
                    got = [answers.get(k) for k in keys]
                    steps[i] += 1
                    self.order = (steps[i], i)
                    went = True
                    try:
                        pending[i] = gens[i].send(got if kind == "evaluate_many" else got[0])
                    except StopIteration:
                        del gens[i], pending[i]
                        self._give_back(offset + i, [offset + j for j in gens])
                    finally:
                        self.order = None
                    break  # the start that went on may ask for more: those go to the pool before the next start goes on
                if went:
                    continue
                if not new and not inflight:
                    raise RuntimeError("the search waits for a design nobody asked for")
                asked_now, new = new, []
                if not self._worked(list(answers.values())):
                    # As in :meth:`_ask_all`: while no answer has worked, only as many designs go to the pool as it takes
                    # to give up if all of them fail; the others wait until those are answered.
                    held = {n["id"] for n in asked_now}
                    running = len(inflight - held)
                    unjudged = sum(1 for k, a in answers.items()
                                   if k not in self.cache and not (isinstance(a, dict) and a.get("stop")))
                    out = running + unjudged
                    if not running and self.failures_in_a_row + unjudged >= _FAILURES_BEFORE_GIVING_UP:
                        # Nothing runs and no answer has worked: the answers in hand, not judged yet (the first designs of
                        # a step whose others are held back), already make as many failures as the search allows. Asking
                        # the pool for nothing would spin, and sending the held designs would run the whole step: the
                        # search ends as a judged run of failures ends it.
                        self.stopped = "failures"
                        raise _Stop()
                    room = _FAILURES_BEFORE_GIVING_UP - self.failures_in_a_row - out
                    room = max(room, 1 if not running else 0)
                    asked_now, new = asked_now[:room], asked_now[room:]
                replies = yield {"kind": "evaluate_stream", "requests": asked_now}
                for key, reply in replies if isinstance(replies, list) else []:
                    answers[key] = reply
                    inflight.discard(key)
        except _Stop:
            # The search stops at the design its request order says. Designs that had already run to the end are not
            # part of its rows, its budget or its best (those do not depend on the timing); they are listed apart so the
            # designs run are all accounted for.
            self.run_not_used = [
                {"design": dict(asked[k]),
                 **({"values": dict(a["values"])} if "values" in a else {"failed": str(a.get("failed"))[:200]})}
                for k, a in answers.items()
                if k in asked and k not in self.cache and isinstance(a, dict) and ("values" in a or "failed" in a)]
            raise
        finally:
            for copy_, gen, _request in list(ahead.values()):
                gen.close()
            # Put this stretch's rows in the order of the step-by-step search, and number them again.
            tail = sorted(range(first_row, len(self.rows)), key=lambda k: (self.row_order[k] or (0, 0), k))
            rows = [self.rows[k] for k in tail]
            orders = [self.row_order[k] for k in tail]
            self.rows[first_row:] = rows
            self.row_order[first_row:] = orders
            for n, row in enumerate(self.rows[first_row:], start=first_row + 1):
                row["n"] = n
            tail = sorted(range(first_start, len(self.start_log)), key=lambda k: (self.start_order[k] or (0, 0), k))
            self.start_log[first_start:] = [self.start_log[k] for k in tail]
            self.start_order[first_start:] = [self.start_order[k] for k in tail]

    def _local(self, u0, start, cap, began=None, cma=False):
        began = self.used if began is None else max(0, began)
        try:
            yield from (self._cma(u0, start, cap) if cma else self._nelder_mead(u0, start, cap))
            why = "converged"
        except _StartDone as done:
            why = str(done)
        except _Stop:
            # The whole search stops (its budget or time): this starting point is still recorded.
            self._log_start(start, u0, began, self.stopped or "budget")
            raise
        self._log_start(start, u0, began, why)

    def _log_start(self, start, u0, began, why):
        used = self.used_by_start.get(start, 0) if self.own_caps else self.used - began
        self.start_log.append({"start": start, "from": self.space.design(u0), "evaluations": used,
                               "stopped_because": why, "best_objective": self._best_of_start(start)})
        self.start_order.append(self.order)

    def _best_of_start(self, start):
        rows = [r for r in self.rows if r["start"] == start and r["feasible"]]
        if not rows:
            return None
        return min(rows, key=lambda r: self.sign * r["objective"])["objective"]

    def _cma_fits(self):
        """Whether a local search here is a CMA-ES: at least :data:`CMA_FROM_DIMS` free design numbers, every one of
        them continuous, and numpy to compute it with."""
        if self.space.dims < CMA_FROM_DIMS:
            return False
        if any(self.space.scalar_kinds[k] != "continuous" for k in self.space.free):
            return False
        try:
            import numpy  # noqa: F401
        except ImportError:
            return False
        return True

    def _cma_lam(self):
        return 4 + int(3 * math.log(self.space.dims))

    def _cma_restarts(self, points, offset, first=0, lam=None):
        """A CMA-ES from the starting point number ``first`` with what is left of the budget; when it converges first, it
        starts again from the next starting point (and from the first again after the last) with twice the population
        (the "IPOP" restarts), until the budget is spent. A search with several starting points runs them side by side
        first (:meth:`_side_by_side`) and comes here only for what they left."""
        lam = lam or self._cma_lam()
        k = first
        while self.used < self.total:
            u0 = points[k % len(points)] if points else self.space.unit(self.baseline)
            began, start = self.used, offset + k
            try:
                yield from self._cma(u0, start, None, lam=lam)
                why = "converged"
            except _StartDone as done:
                why = str(done)
            except _Stop:
                self._log_start(start, u0, began, self.stopped or "budget")
                raise
            self._log_start(start, u0, began, why)
            if self.used == began:
                break  # nothing new was evaluated: every design it asked for was evaluated already
            k += 1
            lam *= 2
        self.stopped = self.stopped or ("budget" if self.used >= self.total else "converged")

    def _cma(self, u0, start, cap, lam=None):
        """A CMA-ES (covariance matrix adaptation evolution strategy) in the unit cube from ``u0``: each generation asks
        for a population of designs together, every point clipped into the cube, and moves its mean, step size and
        shape from their ranks only (feasible by objective, then infeasible by how far past the limits, then failed), as
        the simplex does. The standard settings (Hansen, "The CMA evolution strategy: a tutorial"); its random numbers
        come from the search's own seed, so the search is the same on any machine."""
        import numpy as np

        n = self.space.dims
        rng = np.random.default_rng(self.rng.randrange(2 ** 32))
        lam = int(lam or 4 + int(3 * math.log(n)))
        mu = lam // 2
        weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        weights = weights / weights.sum()
        mueff = 1.0 / float((weights ** 2).sum())
        cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        cs = (mueff + 2) / (n + mueff + 5)
        c1 = 2 / ((n + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
        chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        mean = np.clip(np.asarray(u0, dtype=float), 0.0, 1.0)
        sigma = CMA_SIGMA0
        pc, ps = np.zeros(n), np.zeros(n)
        b, d = np.eye(n), np.ones(n)
        c = np.eye(n)
        best, stale, generation = None, 0, 0
        most = 20 * self.per_start + 50
        while True:
            generation += 1
            if generation > most:
                raise _StartDone("converged")
            z = rng.standard_normal((lam, n))
            y = z @ (b * d).T
            x = np.clip(mean + sigma * y, 0.0, 1.0)
            values = yield from self._fs([list(map(float, row)) for row in x], self.local_stage, start, cap)
            order = sorted(range(lam), key=lambda k: values[k])
            if best is None or values[order[0]] < best:
                best, stale = values[order[0]], 0
            else:
                stale += 1
            # The steps actually taken (the clipped points), so a point held at a bound moves the search as it was run.
            steps = (x[order[:mu]] - mean) / sigma
            old = mean
            mean = mean + sigma * (weights @ steps)
            shift = (mean - old) / sigma
            inv_sqrt = b @ np.diag(1 / d) @ b.T
            ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (inv_sqrt @ shift)
            norm_ps = float(np.linalg.norm(ps))
            hsig = norm_ps / math.sqrt(1 - (1 - cs) ** (2 * generation)) / chi_n < 1.4 + 2 / (n + 1)
            pc = (1 - cc) * pc + (math.sqrt(cc * (2 - cc) * mueff) * shift if hsig else 0.0)
            rank_mu = (steps.T * weights) @ steps
            c = ((1 - c1 - cmu) * c + c1 * (np.outer(pc, pc) + (0.0 if hsig else cc * (2 - cc)) * c)
                 + cmu * rank_mu)
            sigma = min(1.0, sigma * math.exp((cs / damps) * (norm_ps / chi_n - 1)))
            c = (c + c.T) / 2
            evals, vecs = np.linalg.eigh(c)
            d = np.sqrt(np.maximum(evals, 1e-20))
            b = vecs
            # Converged: every step is a ten-thousandth of each range (as the simplex's), or many generations in a row
            # found nothing better.
            if sigma * float(d.max()) < 1e-4 or stale > 10 + int(30 * n / lam):
                raise _StartDone("converged")

    def _note_build(self, start, simplex):
        """What a simplex's first build showed (the search itself is not changed by it): for each design variable, how many
        of the one-step moves from the starting point (each vertex moves one number) gave exactly the starting point's
        answer (objective, each limited quantity, feasibility), under the starting point's values of the choices. A move
        that left the design as it was (a whole number that rounds back) or has no answer is not counted."""
        space = self.space
        judged = [self.cache.get(space.key(space.canonical(space.design(p)))) for p in simplex]
        base = judged[0]
        if base is None or base["status"] != "ok":
            return
        here = space.key(space.canonical(space.design(simplex[0])))
        choice = {str(space.scalars[k]["name"]): space.value(i, simplex[0][i])
                  for i, k in enumerate(space.free) if space.scalar_kinds[k] == "choice"}
        numbers: dict[str, dict[str, int]] = {}
        for i, (point, got) in enumerate(zip(simplex[1:], judged[1:])):
            if got is None or got["status"] != "ok" or space.key(space.canonical(space.design(point))) == here:
                continue
            v = space.scalars[space.free[i]]
            entry = numbers.setdefault(str(v.get("of") or v["name"]), {"tried": 0, "unchanged": 0})
            entry["tried"] += 1
            entry["unchanged"] += int(got["objective"] == base["objective"] and got["constraints"] == base["constraints"]
                                      and got["feasible"] == base["feasible"])
        self.build_log.append({"start": start, "choice": choice, "numbers": numbers})

    def _nelder_mead(self, u0, start, cap):
        """A Nelder-Mead simplex in the unit cube, every point clipped into it. It compares designs by their rank only
        (feasible by objective, then infeasible by how far past the limits, then failed)."""
        d = self.space.dims
        steps = self.space.steps()
        simplex = [list(u0)]
        for i in range(d):
            p = list(u0)
            p[i] = p[i] + steps[i] if p[i] + steps[i] <= 1.0 else p[i] - steps[i]
            simplex.append(p)
        values = yield from self._fs(simplex, self.local_stage, start, cap)
        self._note_build(start, simplex)
        proposals, most = 0, 20 * self.per_start + 50
        while True:
            order = sorted(range(d + 1), key=lambda k: values[k])
            simplex, values = [simplex[k] for k in order], [values[k] for k in order]
            diameter = max(max(abs(a - b) for a, b in zip(p, simplex[0])) for p in simplex[1:])
            # Converged: the simplex is a ten-thousandth of each range across (or all its points are one design, for
            # whole-numbered variables), or it is a thousandth across and every point gives the same value.
            if diameter < 1e-4 or len({self.space.key(self.space.design(p)) for p in simplex}) == 1:
                raise _StartDone("converged")
            if (all(v[0] == 0 for v in values) and diameter < 1e-3
                    and abs(values[-1][1] - values[0][1]) <= 1e-10 * (1.0 + abs(values[0][1]))):
                raise _StartDone("converged")
            proposals += 1
            if proposals > most:
                raise _StartDone("converged")
            centroid = [sum(p[j] for p in simplex[:-1]) / d for j in range(d)]
            worst = simplex[-1]

            def along(t):
                return [min(1.0, max(0.0, c + t * (c - w))) for c, w in zip(centroid, worst)]

            reflected = along(1.0)
            fr = yield from self._f(reflected, self.local_stage, start, cap)
            if fr < values[0]:
                expanded = along(2.0)
                fe = yield from self._f(expanded, self.local_stage, start, cap)
                simplex[-1], values[-1] = (expanded, fe) if fe < fr else (reflected, fr)
                continue
            if fr < values[-2]:
                simplex[-1], values[-1] = reflected, fr
                continue
            if fr < values[-1]:
                contracted = along(0.5)
                fc = yield from self._f(contracted, self.local_stage, start, cap)
                accepted = fc <= fr
            else:
                contracted = along(-0.5)
                fc = yield from self._f(contracted, self.local_stage, start, cap)
                accepted = fc < values[-1]
            if accepted:
                simplex[-1], values[-1] = contracted, fc
                continue
            best = simplex[0]
            for k in range(1, d + 1):
                simplex[k] = [b + 0.5 * (p - b) for b, p in zip(best, simplex[k])]
            values[1:] = yield from self._fs(simplex[1:], self.local_stage, start, cap)

    def _global_then_local(self):
        if self.shared is not None:
            # A comparison: every alternative starts from the same designs and none spends part of its budget on a global
            # stage of its own that would give it other ones.
            yield from self._local_starts(self._starting_points())
            return
        if not any(r["stage"] == "scan" for r in self.rows):
            # At least the designs the watches of a flat objective need (the baseline and NO_EFFECT_DESIGNS others), so what
            # they can detect does not depend on how small a share of a small budget the global stage gets.
            yield from self._evolution(max(self.space.dims + 2, int(self.total * GLOBAL_SHARE), NO_EFFECT_DESIGNS + 1))
        points = [self.space.unit(d) for d in self._best_designs(self.starts)] or [self.space.unit(self.baseline)]
        yield from self._local_starts(self._with_references(points))

    def _evolution(self, cap):
        """Differential evolution over the whole range until ``cap`` evaluations are spent (the baseline is one of the
        population). By default each trial is made from the population as it stands and kept at once when it is no worse
        than the member it was made for, so the trials follow one another; with :data:`DE_GENERATIONAL` the trials of a
        whole generation are made from the population as the generation began and asked for together."""
        d = self.space.dims
        size = max(4, min(10 * d, cap // 3))
        population = [self.space.unit(self.baseline)] + self._lhs(size - 1)
        try:
            fitness = yield from self._fs(population, "global", None, cap)
            proposals, most = 0, 20 * cap + 50
            while True:
                if DE_GENERATIONAL:
                    trials = []
                    for i in range(size):
                        proposals += 1
                        if proposals > most:
                            return
                        trials.append(self._de_trial(population, i, size, d))
                    results = yield from self._fs(trials, "global", None, cap)
                    for i in range(size):
                        if results[i] <= fitness[i]:
                            population[i], fitness[i] = trials[i], results[i]
                    continue
                for i in range(size):
                    proposals += 1
                    if proposals > most:
                        return
                    trial = self._de_trial(population, i, size, d)
                    ft = yield from self._f(trial, "global", None, cap)
                    if ft <= fitness[i]:
                        population[i], fitness[i] = trial, ft
        except _StartDone:
            return

    def _de_trial(self, population, i, size, d):
        """The trial for member ``i``: a mutant of three other members, crossed with member ``i`` (rand/1/bin)."""
        a, b, c = self.rng.sample([k for k in range(size) if k != i], 3)
        mutant = [population[a][j] + 0.7 * (population[b][j] - population[c][j]) for j in range(d)]
        mutant = [min(1.0, max(0.0, m)) for m in mutant]
        keep = self.rng.randrange(d)
        return [mutant[j] if (self.rng.random() < 0.9 or j == keep) else population[i][j] for j in range(d)]

    def _exhaustive(self):
        count = self.space.count()
        combos = self.space.combos() if count is not None and count <= self.total else None
        if combos is None:
            why = ("exhaustive needs every variable to be whole-numbered or a choice" if count is None else
                   f"exhaustive needs all {count} combinations within the budget of {self.total} evaluations")
            self._fall_back(why)
            yield from self._evaluate_references()
            yield from self._local_starts(self._starting_points(), first_cap=self.per_start)
            return
        yield from self.evaluate_many(list(combos), "exhaustive", 0)
        yield from self._evaluate_references()
        self.stopped = "finished"

    # a library's method, run where the library is

    def _drive_spec(self, answers, starts):
        free = [self.space.scalars[k] for k in self.space.free]  # an element held at its one value is not given
        flat = self.space.flat(self.baseline)
        return {"method": self.method_used, "seed": self.seed, "variables": free,
                "baseline": {str(self.space.scalars[k]["name"]): flat[k] for k in self.space.free},
                "starts": starts, "per_start": self.per_start, "total": self.total,
                "answers": answers}

    @staticmethod
    def _library_usable(reply):
        return isinstance(reply, dict) and ("ask" in reply or "done" in reply)

    def _library_why(self, reply):
        lib = self.method_requested.split(":", 1)[0]
        if isinstance(reply, dict) and reply.get("unavailable"):
            return f"{lib} is not installed in the quest's environment (FI does not install it)"
        why = str((reply or {}).get("error") or "it gave no answer") if isinstance(reply, dict) else "it gave no answer"
        return f"{self.method_requested} could not be run ({why[:200]})"

    def _scalar(self, judged):
        """The one number a library minimises: the objective (made smaller-is-better) for a feasible design, a large
        penalty that grows with the violation for an infeasible one, a larger one for a failed one."""
        base = self.cache.get(self.space.key(self.baseline))
        scale = abs(base["objective"]) if base and _number(base.get("objective")) else 1.0
        big = 1e6 * (1.0 + scale)
        if judged["status"] != "ok":
            return big * 10.0
        value = self.sign * judged["objective"]
        if judged["feasible"]:
            return value
        return big * (1.0 + judged["violation"]) + abs(value)

    def _library(self, reply, starts):
        answers, known = [], set()
        # A design the method asks for again under another point (two points that round to one whole number) costs
        # nothing and does not count against its share; so the number of steps is bounded here instead.
        steps, most = 0, 20 * self.total + 50
        while True:
            steps += 1
            if steps > most:
                self.notes.append(f"{self.method_used} kept asking for designs already evaluated; the search stopped")
                self.stopped = "converged"
                return
            if reply is None:
                reply = yield {"kind": "drive", "spec": self._drive_spec(answers, starts)}
            if isinstance(reply, dict) and reply.get("stop"):
                self.stopped = str(reply["stop"])
                return
            if not isinstance(reply, dict) or reply.get("error") or reply.get("unavailable"):
                self.notes.append(f"{self.method_used} stopped: {self._library_why(reply)}")
                self.stopped = "library_error"
                return
            if "done" in reply:
                self.notes.append(str(reply.get("done"))[:200])
                self.stopped = "budget" if self.used >= self.total else "converged"
                return
            ask = reply["ask"]
            reply = None
            if "u" in ask:
                design = self.space.design(ask["u"])
            else:
                design = self.space.canonical(self.space.element_design(ask["design"]))
                if not self.space.inside(design):
                    design = self.space.design(self.space.unit(design))
            start = int(ask.get("start") or 0)
            before = self.used
            judged = yield from self.evaluate(design, "library", start)
            if ask["key"] not in known:
                known.add(ask["key"])
                answers.append({"key": ask["key"], "start": start, "value": self._scalar(judged),
                                "free": self.used == before})

    # the result

    def _judged_row(self, design):
        key = self.space.key(self.space.canonical(design))
        return next((r for r in self.rows if self.space.key(self.space.canonical(r["design"])) == key), None)

    def _outcome(self):
        # The search's best is one of its own designs: a design the plan names is reported beside it (``references``).
        feasible = [r for r in self.rows if r["status"] == "ok" and r["feasible"] and r["stage"] != REFERENCE]
        best = min(feasible, key=lambda r: (self.sign * r["objective"], r["n"])) if feasible else None
        base_row = self._judged_row(self.baseline)
        baseline = {"design": dict(self.baseline), "status": base_row["status"] if base_row else "not_run",
                    "objective": base_row["objective"] if base_row else None,
                    "constraints": dict(base_row["constraints"]) if base_row else {},
                    "feasible": bool(base_row and base_row["feasible"]),
                    **({"reason": base_row["reason"]} if base_row and base_row.get("reason") else {})}
        counted = [r for r in self.rows if r["counted"]]
        own = [r for r in self.rows if r["stage"] != REFERENCE]
        return {
            "rows": self.rows, "evaluations": self.used,
            "scan_evaluations": len(own) - len(counted),
            "budget": self.total, "starts": self.starts, "per_start": self.per_start,
            "stopped_because": self.stopped,
            "budget_ran_out": self.used >= self.total,
            "method_requested": self.method_requested, "method_used": self.method_used, "method_why": self.method_why,
            "notes": list(self.notes), "baseline": baseline, "start_log": self.start_log, "seed": self.seed,
            "start_designs": [dict(d) for d in self.start_designs], "build": list(self.build_log),
            # (the search's own designs and its scan's: a design the plan names is not one of them, ``references``)
            "failed": sum(1 for r in own if r["status"] != "ok"),
            "infeasible": sum(1 for r in own if r["status"] == "ok" and not r["feasible"]),
            "scan_failed": sum(1 for r in own if not r["counted"] and r["status"] != "ok"),
            "scan_infeasible": sum(1 for r in own if not r["counted"] and r["status"] == "ok" and not r["feasible"]),
            **({"every_failure": NO_OBJECTIVE}
               if self.stopped == "failures" and self.rows and all(r.get("failure") == NO_OBJECTIVE for r in self.rows)
               else {}),
            "best": ({"design": dict(best["design"]), "objective": best["objective"],
                      "constraints": dict(best["constraints"]), "feasible": True, "evaluation": best["n"],
                      "start": best["start"], "stage": best["stage"]} if best else None),
            "rounds": list(self.round_log),
            **({"run_not_used": {"count": len(self.run_not_used), "designs": list(self.run_not_used)}}
               if self.run_not_used else {}),
            **({"no_effect": dict(self.no_effect)} if self.no_effect else {}),
            **({"flat_objective": dict(self.flat_objective)} if self.flat_objective else {}),
            **({"stepped_objective": dict(self.stepped_objective)} if self.stepped_objective else {}),
            **({"references": self._references_out()} if self.references is not None else {}),
        }

    def _references_out(self):
        """What became of each design the plan names, in the order written: its value at the search's settings (FI's
        own), and the value the plan states for it compared with FI's at the alternative it is given at (never
        elsewhere); an entry FI could not use says why."""
        admitted, rejected = self.references
        out = []
        for ref in admitted:
            log = next((e for e in self.reference_log if e["index"] == ref["index"]), None)
            row = next((r for r in self.rows if log and r["n"] == log.get("evaluation")), None)
            entry = {"index": ref["index"], "design": dict(ref["design"]), "source": ref["source"], "used": True,
                     "evaluated": row is not None,
                     **({"at": dict(ref["at"])} if ref["at"] is not None else {}),
                     **({"stated": ref["stated"]} if ref["stated"] is not None else {}),
                     **({"tolerance": ref["tolerance"]} if ref["tolerance"] is not None else {})}
            if row is not None:
                entry.update(objective=row["objective"], status=row["status"], feasible=row["feasible"],
                             evaluation=row["n"], **({"found_by_search": row["stage"]} if row["stage"] != REFERENCE
                                                     else {}))
                if row.get("reason"):
                    entry["reason"] = row["reason"]
                if (ref["stated"] is not None and at_alternative(ref["at"], self.block) and row["status"] == "ok"
                        and _number(row["objective"])):
                    agrees, tol = stated_agrees(ref, row["objective"])
                    entry["stated_check"] = {"fi_value": row["objective"], "stated": ref["stated"], "tolerance": tol,
                                             "agrees": agrees, "where": "the search's numerical settings"}
            out.append(entry)
        for ref in rejected:
            out.append({"index": ref["index"], "values": ref["values"], "source": ref["source"], "used": False,
                        "why": ref["why"], **({"baseline": True} if ref.get("baseline") else {})})
        return sorted(out, key=lambda e: e["index"])


def search(block, *, seed, method=None, rounds=None, results=None, batch=False, stop_flat=True, stop_stepped=True,
           stream=False, first_reply=None, shared=None, keep=None):
    """The search as a generator of requests (see the module docstring); returns the outcome. ``rounds``: the rounds of
    a continued search, in order (each ``{"added": evaluations, "target": a value of the objective or None}``).
    ``results``: the names of the results the plan gives, watched for a design that changes none of them. ``batch``:
    designs the method chooses before it reads any of their answers (a starting population, a simplex's first corners, a
    shrunk simplex) are asked for together, ``{"kind": "evaluate_many", "requests": [...]}`` answered by a list in their
    order, so a driver can run them at the same time; each answer is then judged in that order exactly as one after
    another, so the search and its record are the same. ``stop_flat``: whether a search whose objective never moves stops
    early (``flat_objective``); off, the fact is recorded and the search runs its budget. ``keep``: names each row keeps
    beside ``results`` without watching them (:func:`error_names`)."""
    return (yield from _Search(block, seed, method, rounds, results, batch=batch, stop_flat=stop_flat,
                               stop_stepped=stop_stepped, stream=stream, first_reply=first_reply,
                               shared=shared, keep=keep).run())


# --- a comparison across named alternatives: one search for each -----------------------------------------------------


def _combinations_in_the_study(block, axes):
    """The combinations of values of ``axes`` (``{axis: [values]}``) that settings of the study have, from the plan's
    ``sub_studies`` (each one varies some settings of the grid and holds the others at one value, a setting it neither
    varies nor holds at its first value), as a set of value tuples in the order of ``axes``; ``None`` when the plan has no
    sub-studies that read, so every combination is a setting of the study."""
    grid = block.get("grid") if isinstance(block.get("grid"), dict) else {}
    subs = block.get("sub_studies")
    if not isinstance(subs, list) or not subs or not all(isinstance(s, dict) for s in subs):
        return None
    if not getattr(study_grid({"grid": grid, "sub_studies": subs}), "sub_studies", None):
        return None  # sub-studies that do not read are not used by the scan either
    found = []
    for sub in subs:
        vary, hold = sub["vary"], sub.get("hold") or {}
        choices = []
        for axis in axes:
            values = list(grid[axis])
            choices.append(values if axis in vary else [hold[axis]] if axis in hold else values[:1])
        found.extend(itertools.product(*choices))
    return found


#: The most alternatives FI lists for a comparison. A plan that compares more (each value of many conditions held on the
#: scan) is counted without listing them, and is sent back by the time check: so many searches never fit (a plan that
#: held 13 conditions at numbers and scanned each had 19 billion combinations, and listing them filled the memory).
MAX_LISTED_ALTERNATIVES = 10_000


class TooManyAlternatives(ValueError):
    """A comparison with more alternatives than FI lists (:data:`MAX_LISTED_ALTERNATIVES`)."""


def compared_axes(block):
    """``{condition: its values, the held one first}`` for the conditions a study compares (:func:`compared_levels`)."""
    grid = block.get("grid") if isinstance(block.get("grid"), dict) else {}
    fixed = block.get("fixed") if isinstance(block.get("fixed"), dict) else {}
    varied = {str(a) for sub in (block.get("sub_studies") if isinstance(block.get("sub_studies"), list) else [])
              if isinstance(sub, dict) and isinstance(sub.get("vary"), list) for a in sub["vary"]}
    asked = block.get("search_at_each")
    varied |= {str(a) for a in asked} if isinstance(asked, list) else set()
    axes = {}
    for axis, values in grid.items():
        names = [v for v in (values if isinstance(values, list) else [values])]
        named = names and all(isinstance(v, str) and v.strip() for v in names)
        # A condition the plan holds at one number is compared too when one of its sub-studies varies it: the study then
        # asks for the best design at each of its values, and a search held at one of them says nothing of the others (a
        # recorded study varied a level over three values, searched at one, and its paper gave the starting design's
        # values as the best found at the other two), or when the plan names it under ``search_at_each`` (FI asks which
        # ones the study needs, core/search_values.py). Any other number stays what it was: measured by the scan at the
        # starting design, held at one value by the search.
        numbered = (names and all(_number(v) for v in names) and _number(fixed.get(str(axis)))
                    and str(axis) in varied)
        if str(axis) in fixed and (named or numbered):
            held = fixed[str(axis)] if (isinstance(fixed[str(axis)], str) or numbered) else None
            ordered = ([held] if held is not None and held != "" else []) + [v for v in dict.fromkeys(names) if v != held]
            if len(ordered) > 1:
                axes[str(axis)] = ordered
    return axes


def _most_alternatives(block, axes):
    """An upper bound on the alternatives (:func:`compared_levels`), counted without listing them: every combination of
    the compared conditions' values, or, with sub-studies that read, at most the combinations each one has."""
    full = math.prod(len(v) for v in axes.values())
    grid = block.get("grid") if isinstance(block.get("grid"), dict) else {}
    subs = block.get("sub_studies")
    if (isinstance(subs, list) and subs and all(isinstance(s, dict) for s in subs)
            and getattr(study_grid({"grid": grid, "sub_studies": subs}), "sub_studies", None)):
        each = sum(math.prod(len(axes[a]) if a in sub["vary"] else 1 for a in axes) for sub in subs)
        return min(full, each + 1)  # (+1: the plan's own held combination)
    return full


def compared_count(block):
    """How many alternatives the study compares (``0`` for none), counted without listing more than
    :data:`MAX_LISTED_ALTERNATIVES`: beyond that, an upper bound."""
    axes = compared_axes(block)
    if not axes:
        return 0
    most = _most_alternatives(block, axes)
    return len(compared_levels(block)) if most <= MAX_LISTED_ALTERNATIVES else most


def compared_levels(block):
    """The alternatives a study compares while it also searches for the best design: the combinations of the values
    listed on the scan (``grid``) for a condition the plan holds fixed (``fixed``). When the plan has ``sub_studies`` the
    study has only the combinations its sub-studies have (an axis one sub-study varies is held by the others), as the
    coarse scan has; the plan's own held combination is always one. Each is a dict ``{condition: name}``;
    the first is the one the plan holds. A condition held at a number that a sub-study varies over several numbers, or that
    the plan names under ``search_at_each``, is
    compared the same way, one alternative for each number. ``[]`` when the study compares no condition. FI searches
    each alternative on its own (:func:`compare`): the comparison is made between their best designs, not by searching
    only the first. More than :data:`MAX_LISTED_ALTERNATIVES` raises :class:`TooManyAlternatives` (never listed)."""
    grid = block.get("grid") if isinstance(block.get("grid"), dict) else {}
    axes = compared_axes(block)
    if not axes:
        return []
    most = _most_alternatives(block, axes)
    if most > MAX_LISTED_ALTERNATIVES:
        raise TooManyAlternatives(f"the plan compares up to {most:,} alternatives, more than the "
                                  f"{MAX_LISTED_ALTERNATIVES:,} FI lists")
    combos = list(itertools.product(*axes.values()))
    in_study = _combinations_in_the_study(block, {a: grid[a] for a in axes})
    if in_study is not None:
        kept = set(in_study)
        combos = combos[:1] + [c for c in combos[1:] if c in kept]
    return [dict(zip(axes, combo)) for combo in combos]


def level_count(block):
    """How many searches the plan's block runs: one for each alternative it compares, else one."""
    return max(1, compared_count(block))


def axis_names(block):
    """``{condition: number of its names}`` of the alternatives a study compares (:func:`level_names`), or of the values
    of each compared condition when there are too many alternatives to list."""
    try:
        return level_names(compared_levels(block))
    except TooManyAlternatives:
        return {k: len(v) for k, v in compared_axes(block).items()}


def level_names(levels):
    """``{condition: number of its names}`` over the alternatives :func:`compared_levels` gives, in their order."""
    axes = {}
    for level in levels:
        for k, v in level.items():
            axes.setdefault(str(k), {})[v] = None
    return {k: len(v) for k, v in axes.items()}


def compared_says(count, names):
    """What ``count`` alternatives the plan compares are, in plain words. Several named conditions are said as their
    combinations, with each condition's number of names (``names``, :func:`level_names`), so a count that is a product
    is never read as that many alternatives of one condition."""
    if len(names) <= 1:
        return f"{count} alternatives the plan compares"
    full = 1
    for n in names.values():
        full *= n
    shape = " x ".join(f"{n} names of {k}" for k, n in names.items())
    return (f"{count} combinations of {' and '.join(names)} the plan compares ({shape}"
            + ("" if count == full else f"; {count} of the {full} are in the study") + ")")


def level_block(block, level):
    """``block`` with the conditions of one alternative held at its names."""
    fixed = dict(block.get("fixed") if isinstance(block.get("fixed"), dict) else {})
    fixed.update(level)
    return {**block, "fixed": fixed}


def level_key(level):
    """A short text naming an alternative (empty for no alternative), for keys of records."""
    return json.dumps(level, sort_keys=True) if level else ""


def level_says(level):
    return ", ".join(f"{k} = {v}" for k, v in level.items())


def compare(block, *, seed, method=None, rounds=None, results=None, batch=False, stop_flat=True, stop_stepped=True,
            stream=False, most=None, each=None, keep=None):
    """:func:`search`, once for each alternative the plan compares (:func:`compared_levels`), one after another, each with
    the plan's own design variables, ranges, budget and seed; the comparison is made between the best design of each.
    Every request it yields says its alternative (``"level"``), and a scan request the alternative's block (``"block"``)
    so the scan, which measures every alternative together, is read for the one it starts. Without a compared condition it
    is exactly :func:`search`. The outcome is the one of :func:`search`, over every alternative: the best design is the best
    of the alternatives (it names its ``level``), the baseline is the one of that alternative, and ``levels`` has the best
    design, the baseline and the evaluations of each. An alternative after the first is first asked for a few designs the
    first one evaluated (:func:`_probe_alternative`); when it gives exactly the same results for every one, it is not
    searched (``same_as`` in its entry of ``levels``). ``most``: the searches the time allowed fits (a commissioned study
    whose time does not fit one search of every alternative, :func:`least_evaluations`); the alternatives after the
    ``most``-th searched one are neither asked nor searched, and their entries say so (``not_searched``). ``each``: the
    evaluations each of those searches fits; fewer than :func:`least_evaluations` is kept on the outcome
    (``search_too_small``), and the record says the best design found may be far from the best. The alternative the plan names
    under ``search_first`` (core/better_cases.py) is searched before the others. ``keep``: names every row
    keeps beside ``results``, never compared or watched (:func:`error_names`)."""
    levels = compared_levels(block)
    if isinstance(block.get("search_first"), dict):
        levels.sort(key=lambda level: not all(_same(level.get(k), v) for k, v in block["search_first"].items()))
    small = _too_small(block, each)
    if not levels:
        alone = yield from search(block, seed=seed, method=method, rounds=rounds, results=results, batch=batch,
                                  stop_flat=stop_flat, stop_stepped=stop_stepped, stream=stream, keep=keep)
        return dict(alone, search_too_small=small) if small else alone
    outcomes = []
    seen = {}  # the first alternative's answers, by design: what the probe of each later alternative is compared with
    names = compared_names(block, results)
    moving = {}  # the quantities that differ between two calls of the same design, once the first probe has shown them
    baseline_reply = None  # the answer a later alternative's first evaluation already got, handed to its search
    check_first = False  # an alternative before had no objective in any answer: each later one shows its own first
    # The starting designs every searched alternative is given (:func:`shared_starts`), filled from the coarse scan before
    # the first search starts; empty when the plan has no scan (every search then starts from the baseline and a Latin
    # hypercube, the same one for each).
    shared: list[dict[str, Any]] = []
    spread_asked = False
    searches = 0  # the alternatives searched so far (one that gives the first one's results is not)
    for number, level in enumerate(levels):
        sub = level_block(block, level)
        baseline_reply = None
        if number > 0 and most is not None and searches >= max(1, int(most)):
            outcomes.append(_left_out(sub, outcomes[0], int(most), small))
            continue
        if number > 0 and check_first:
            lone, baseline_reply = yield from _first_evaluation(sub, level, outcomes[0])
            if lone is not None:
                outcomes.append(lone)
                continue
        if number > 0:
            if not spread_asked:
                # The first alternative's answers at the spread designs every alternative is also asked for (the ones the
                # time estimate asked too, :func:`sizing_designs`): designs the first one's search did not evaluate.
                spread_asked = True
                if any(seen.values()):  # the first alternative gave no compared number: nothing to compare with
                    yield from _ask_spread(level_block(block, levels[0]), levels[0], seen, names)
            same = yield from _probe_alternative(sub, level, outcomes[0], seen, names, moving,
                                                 repeat=(level_block(block, levels[0]), levels[0]) if number == 1 else None,
                                                 spread=sizing_designs(block)[1:],
                                                 keep=sorted(({str(r) for r in results or []}
                                                               | {str(k) for k in keep or []}) - set(names)))
            if same is not None:
                outcomes.append(_same_outcome(outcomes[0], levels[0], same))
                continue
        searches += 1
        gen = search(sub, seed=seed, method=method, rounds=rounds, results=results, batch=batch, stop_flat=stop_flat,
                     stop_stepped=stop_stepped, stream=stream, first_reply=baseline_reply,
                     shared=shared if len(levels) > 1 else None, keep=keep)
        asked = {}  # a streamed design, by its id
        try:
            request = next(gen)
            while True:
                if request["kind"] == "scan" and number == 0 and len(levels) > 1:
                    # Asked once, before the first search reads its own scan: the scan's cells at every alternative.
                    pool = yield dict(request, pool=True, level=dict(level), block=sub)
                    shared[:] = shared_starts(sub, pool if isinstance(pool, list) else [])
                request = dict(request, level=dict(level))
                if request["kind"] in ("evaluate_many", "evaluate_stream"):
                    request["requests"] = [dict(r, level=dict(level)) for r in request["requests"]]
                if request["kind"] == "evaluate_stream":
                    # A design id carries its alternative: a late answer of one alternative is never taken for the
                    # same design of the next.
                    request["requests"] = [dict(r, id=(number, r["id"])) for r in request["requests"]]
                if request["kind"] == "scan":
                    request["block"] = sub
                reply = yield request
                if request["kind"] == "evaluate_stream" and isinstance(reply, list):
                    reply = [(ident[1], answer) for ident, answer in reply if ident[0] == number]
                if number == 0:
                    _remember(seen, request, reply, asked, names)
                request = gen.send(reply)
        except StopIteration as finished:
            outcomes.append(finished.value)
        if outcomes[-1].get("every_failure"):
            # Every evaluation failed because the simulation's answer had no objective (the outcome's own record of why,
            # :data:`NO_OBJECTIVE`). Whether it has one can depend on the alternative, so each later one is first asked
            # for its baseline alone (:func:`_first_evaluation`): it is searched when that answer has the objective.
            check_first = True
    merged = merge_outcomes(outcomes, levels, block)
    if most is not None and any(o["stopped_because"] == NOT_SEARCHED_TIME for o in outcomes):
        merged["searches_that_fit"] = max(1, int(most))  # kept in the record, so code/run.py searches the same ones
    if small:
        merged["search_too_small"] = small
    return merged


def _too_small(block, each):
    """``{"evaluations": own, "least": ...}`` when the search's own share of ``each`` (the evaluations one search fits,
    the designs the plan names included: :func:`search_share`) is fewer than :func:`least_evaluations`; ``None``
    otherwise."""
    if each is None:
        return None
    own, least = search_share(block, each)
    return {"evaluations": max(0, own), "least": least} if own < least else None


def _ask_spread(sub, level, seen, names):
    """The first alternative's answers at the spread designs (a generator): one request, outside every budget and row,
    kept in ``seen`` for the probes of the alternatives after it."""
    designs = [d for d in sizing_designs(sub)[1:] if _design_key(d) not in seen]
    if not designs:
        return
    requests = [{"kind": "evaluate", "cell": cell_of(sub, d), "design": dict(d), "stage": "probe", "start": 0,
                 "level": dict(level)} for d in designs]
    replies = yield {"kind": "evaluate_many", "requests": requests, "level": dict(level)}
    if isinstance(replies, list) and len(replies) == len(requests):
        _remember(seen, {"kind": "evaluate_many", "requests": requests}, replies, {}, names)


NOT_SEARCHED = "not_searched"
NOT_SEARCHED_BECAUSE = "its first evaluation also returned no objective"


def _first_evaluation(sub, level, first):
    """For an alternative after one whose every answer lacked the objective (a generator): its baseline, evaluated alone.
    When the answer also lacks the objective the alternative is not searched, and its outcome (``not_searched``) holds
    that one evaluation; otherwise ``None``, and the alternative is searched as any other. Returns ``(outcome, reply)``:
    the reply is then the search's own first evaluation (``first_reply``), not asked for again."""
    design = Space(sub["design_variables"]).canonical(sub["baseline"]["values"])
    reply = yield {"kind": "evaluate", "cell": cell_of(sub, design), "design": dict(design), "stage": "baseline",
                   "start": 0, "level": dict(level)}
    reply = reply if isinstance(reply, dict) else {"failed": "no answer for this design"}
    judged = judge(sub, reply.get("values") if "values" in reply else None, str(reply.get("failed") or ""))
    if judged.get("kind") != NO_OBJECTIVE:
        return None, reply
    row = {"event": "evaluation", "n": 1, "stage": "baseline", "start": 0, "design": dict(design), "objective": None,
           "constraints": {}, "feasible": False, "status": "failed", "method": first["method_used"], "counted": True,
           "elapsed_s": reply.get("elapsed_s") if _number(reply.get("elapsed_s")) else None,
           "reason": judged["reason"], "failure": NO_OBJECTIVE}
    return ({
        "rows": [row], "evaluations": 1, "scan_evaluations": 0, "budget": 1, "starts": first["starts"],
        "per_start": first["per_start"], "stopped_because": NOT_SEARCHED, "not_searched": NOT_SEARCHED_BECAUSE,
        "budget_ran_out": False, "method_requested": first["method_requested"], "method_used": first["method_used"],
        "method_why": first["method_why"], "notes": [],
        "baseline": {"design": dict(design), "status": "failed", "objective": None, "constraints": {},
                     "feasible": False, "reason": judged["reason"]},
        "start_log": [], "seed": first["seed"], "failed": 1, "infeasible": 0, "best": None, "rounds": [],
    }, reply)


#: An alternative the time allowed had no search for (``compare``'s ``most``): its ``stopped_because``.
NOT_SEARCHED_TIME = "not_searched_time"


def _left_out(sub, first, most, small=None):
    """The outcome of an alternative the time allowed had no search for: nothing evaluated, and why (``not_searched``).
    ``small``: the one search that fits is itself too small (:func:`_too_small`), and the sentence says so."""
    design = Space(sub["design_variables"]).canonical(sub["baseline"]["values"])
    # The count is FI's estimate before the run (:func:`best_design` says it so too): the one search may record more.
    if small and not small["evaluations"]:
        why = (f"FI's estimate of the time before the run fitted no evaluation {beyond_the_scan(sub)}, and the time there "
               "was went to the alternative before it")
    elif small:
        why = (f"FI's estimate of the time before the run fitted one search, of about {small['evaluations']:,} "
               f"evaluations, fewer than the "
               f"{small['least']:,} a search of this design needs to find a good one, and it went to the alternative "
               "before it")
    else:
        why = (f"the time allowed fits {most} search{'' if most == 1 else 'es'} of at least {least_evaluations(sub):,} "
               f"evaluations, and {'it went' if most == 1 else 'they went'} to the alternatives before it")
    return {
        "rows": [], "evaluations": 0, "scan_evaluations": 0, "budget": 0, "starts": first["starts"],
        "per_start": first["per_start"], "stopped_because": NOT_SEARCHED_TIME, "not_searched": why,
        "budget_ran_out": False, "method_requested": first["method_requested"], "method_used": first["method_used"],
        "method_why": first["method_why"], "notes": [],
        "baseline": {"design": dict(design), "status": "not_evaluated", "objective": None, "constraints": {},
                     "feasible": False, "reason": why},
        "start_log": [], "seed": first["seed"], "failed": 0, "infeasible": 0, "best": None, "rounds": [],
    }


PROBE_DESIGNS = 8  # the designs an alternative is asked for before it is searched (see :func:`_probe_alternative`)
#: The fewest evaluations one search is given, per number of the design it moves: a search cut below it finds little. On
#: analytic test functions with a known best (a smooth bowl and a multimodal one, 14 and 19 numbers, 3 seeds; the bench
#: in the maintainer's records), this search covered 86-99% of the way from the baseline to the best at about 30
#: evaluations per number (560), 64-89% at about 16 per number (300) and nothing at 4 per number (80).
EVALUATIONS_PER_NUMBER = 30


def least_evaluations(block):
    """The fewest evaluations one search of ``block`` is given (:data:`EVALUATIONS_PER_NUMBER` per number it moves)."""
    return EVALUATIONS_PER_NUMBER * max(1, Space(block["design_variables"]).dims)


def _design_key(design):
    return json.dumps(design, sort_keys=True, default=str)


def compared_names(block, results=None):
    """The results two alternatives are compared on: the objective and every limited quantity, the numbers the search
    reads. A result the plan names besides them is not read by the search, so an alternative that differs only in one of
    those is searched no differently (``results`` is accepted for the callers that pass it)."""
    names = {str(block["objective"]["quantity"])}
    names |= {str(c.get("quantity")) for c in block.get("constraints") or [] if isinstance(c, dict)}
    return sorted(names)


def varying_names(block, names, wanted, again):
    """The quantities of ``names`` that are not the same in two calls of one design (``wanted``, ``again``: the values of
    each): a result the simulation reports that changes by itself from call to call (how long it took) says nothing about the
    alternative it was asked at, so it is left out of the comparison. The objective and every limited quantity are never left
    out: when one of those varies, the alternatives cannot be told apart and each is searched."""
    kept = {str(block["objective"]["quantity"])} | {str(c.get("quantity")) for c in block.get("constraints") or []
                                                      if isinstance(c, dict)}
    return {n for n in names if n not in kept and ((n in wanted) != (n in again) or (n in wanted and wanted[n] != again[n]))}


def probe_answer(sub, values, names):
    """What an alternative gave for one design, for the comparison: the value of each of ``names`` it reported, or ``None``
    when the simulation gave no values (a failed or missing answer cannot show two alternatives are the same). A design
    neither alternative can judge (a null objective) still counts as agreement when every value is the same."""
    if not isinstance(values, dict):
        return None
    return {n: values[n] for n in names if n in values}


def _remember(seen, request, reply, asked, names):
    """Keep, for each design the first alternative's search evaluated, what the simulation gave for ``names``."""
    kind = request["kind"]
    if kind == "evaluate":
        pairs = [(request.get("design"), reply)]
    elif kind == "evaluate_many" and isinstance(reply, list):
        pairs = [(r.get("design"), a) for r, a in zip(request["requests"], reply)]
    elif kind == "evaluate_stream":
        for r in request["requests"]:
            asked[r["id"][1]] = r.get("design")
        pairs = [(asked.get(i), a) for i, a in reply] if isinstance(reply, list) else []
    else:
        return
    for design, answer in pairs:
        if isinstance(design, dict) and isinstance(answer, dict) and isinstance(answer.get("values"), dict):
            seen[_design_key(design)] = {n: answer["values"][n] for n in names if n in answer["values"]}


def _probe_designs(first, seen):
    """Up to :data:`PROBE_DESIGNS` designs the first alternative evaluated and answered: its baseline, then ones spread
    over its run (the first, the best, and evenly spaced ones). Deterministic."""
    chosen, keys = [], set()
    base = first["baseline"]
    if base.get("status") == "ok" and _design_key(base["design"]) in seen:
        chosen.append(dict(base["design"]))
        keys.add(_design_key(base["design"]))
    best = first.get("best")
    if best and _design_key(best["design"]) in seen and _design_key(best["design"]) not in keys:
        # The first alternative's best design is always tried: it is where a difference matters most.
        chosen.append(dict(best["design"]))
        keys.add(_design_key(best["design"]))
    pool = []
    for row in first["rows"]:
        key = _design_key(row["design"])
        if row["counted"] and row["status"] == "ok" and key in seen and key not in keys:
            keys.add(key)
            pool.append(dict(row["design"]))
    room = PROBE_DESIGNS - len(chosen)
    n = len(pool)
    if n <= room:
        return chosen + pool
    if room <= 0:
        return chosen
    order = [round(i * (n - 1) / max(1, room - 1)) for i in range(room)]  # from the first design to the last
    order = list(dict.fromkeys(order))
    order += [i for i in range(n) if i not in order][:room - len(order)]  # where two of them fell on the same design
    return chosen + [pool[i] for i in order[:room]]


def sizing_designs(block):
    """The designs a size estimate asks of every alternative before any search has run (so the search's own designs are
    not known yet): the baseline and :data:`PROBE_DESIGNS` - 1 designs spread over the space by a fixed rule, the same on
    every run."""
    space = Space(block["design_variables"])
    out = [dict(block["baseline"]["values"])]
    for i in range(PROBE_DESIGNS - 1):
        u = [(0.5 + 0.618034 * (i + 1) + 0.37 * k) % 1.0 for k in range(space.dims)]
        out.append(space.design(u))
    return out


def alternatives_searched(block, levels, replies, repeat, names):
    """How many of ``levels`` the run would search, from the values each gave for the designs of :func:`sizing_designs`
    (``replies``: a list, one entry for each alternative, of the values for each design, ``None`` for one that did not
    answer) and ``repeat`` (the first alternative's first design asked again): by the rule :func:`compare` applies, an
    alternative that gives exactly the first one's values for every design (of the quantities that do not vary between
    calls) is not searched. The first is always searched, and so is an alternative that did not answer every design."""
    first = replies[0]
    if not first or any(v is None for v in first):
        return len(levels)
    stable = [n for n in names if n not in varying_names(block, names, first[0], repeat or {})] if repeat else list(names)
    mine = [probe_answer(level_block(block, levels[0]), v, stable) for v in first]
    if any(m is None for m in mine):
        return len(levels)
    designs = sizing_designs(block)
    if len({_design_key(d) for d, v in zip(designs, first)
            if judge(level_block(block, levels[0]), v)["status"] == "ok"}) < 2:
        return len(levels)
    searched = 1
    for number in range(1, len(levels)):
        theirs = replies[number]
        got = ([probe_answer(level_block(block, levels[number]), v, stable) for v in theirs]
               if theirs and all(v is not None for v in theirs) else None)
        if got is None or got != mine:
            searched += 1
    return searched


def _probe_alternative(sub, level, first, seen, names, moving=None, repeat=None, spread=(), keep=()):
    """Before an alternative after the first is searched (a generator): ask the simulation for a few designs the first
    alternative evaluated, at this alternative (one ``evaluate_many`` request, answered in order). When every one gives
    exactly the first alternative's value of the objective, every limited quantity and every result the plan names (never
    a timing), the alternative changes nothing the study reads and a search of it would find the same numbers again: the
    rows of the probe are returned and the alternative is not searched. When any differs, or the simulation did not
    answer, ``None``: the alternative is searched as usual, and these evaluations stay outside its budget and its rows
    (a repeated search asks them again). Exact equality: a simulation whose answers vary between calls fails the test and
    is searched, except for a result that varies by itself from call to call: ``repeat`` (``(the first alternative's
    block, its level)``, given with the first probe) asks the first alternative's first probe design once more, outside
    the rows, and a named result that is not the same in the two calls is left out of every comparison (kept in
    ``moving["names"]``; :func:`varying_names`)."""
    probes = _probe_designs(first, seen)
    kept = {_design_key(d) for d in probes}
    for d in spread:  # the spread designs (the ones the time estimate asked too) the first alternative answered
        if _design_key(d) in seen and _design_key(d) not in kept:
            kept.add(_design_key(d))
            probes.append(dict(d))
    if len(probes) < 2:
        return None
    requests = [{"kind": "evaluate", "cell": cell_of(sub, d), "design": dict(d), "stage": "probe", "start": 0,
                 "level": dict(level)} for d in probes]
    replies = yield {"kind": "evaluate_many", "requests": requests, "level": dict(level)}
    if repeat is not None:
        again_block, again_level = repeat
        again = yield {"kind": "evaluate", "cell": cell_of(again_block, probes[0]), "design": dict(probes[0]),
                       "stage": "probe", "start": 0, "level": dict(again_level), "repeat": True}
        values = again.get("values") if isinstance(again, dict) else None
        if moving is not None:
            wanted = seen[_design_key(probes[0])]
            moving["names"] = (varying_names(sub, names, wanted, {n: values[n] for n in names if n in values})
                               if isinstance(values, dict) else set())
    used = [n for n in names if n not in (moving or {}).get("names", ())]
    if not isinstance(replies, list) or len(replies) != len(probes):
        return None
    rows = []
    for design, reply in zip(probes, replies):
        if not isinstance(reply, dict) or not isinstance(reply.get("values"), dict):
            return None
        values = reply["values"]
        wanted = seen[_design_key(design)]
        if any((n in wanted) != (n in values) or (n in wanted and values[n] != wanted[n]) for n in used):
            return None
        judged = judge(sub, values)
        if judged["status"] != "ok":
            continue  # exactly the first alternative's answer at a design neither can judge: it agrees, but is no row
        rows.append({"event": "evaluation", "n": len(rows) + 1, "stage": "probe", "start": 0, "design": dict(design),
                     "objective": judged["objective"], "constraints": dict(judged["constraints"]),
                     "feasible": judged["feasible"], "status": "ok", "method": first["method_used"], "counted": True,
                     "elapsed_s": reply.get("elapsed_s") if _number(reply.get("elapsed_s")) else None})
        named = {n: values[n] for n in (*names, *keep) if n in values and n != str(sub["objective"]["quantity"])
                 and n not in judged["constraints"]}
        if named:
            rows[-1]["results"] = named
    return rows if len(rows) >= 2 else None


def _same_outcome(first, first_level, rows):
    """The outcome of an alternative that was not searched because it gave the first one's objective and limits at every
    design tried at both (``same_as``): the probe's rows as its own evaluations and the first alternative's baseline (which
    the probe showed it shares). It has no best design: a finite probe shows those designs agree, not that this alternative
    has none better. Its budget is the probe."""
    out = {
        "rows": rows, "evaluations": len(rows), "scan_evaluations": 0, "budget": len(rows),
        "starts": first["starts"], "per_start": first["per_start"], "stopped_because": "same_as_first",
        "budget_ran_out": False, "method_requested": first["method_requested"], "method_used": first["method_used"],
        "method_why": first["method_why"], "notes": [], "baseline": first["baseline"], "start_log": [],
        "seed": first["seed"], "failed": 0, "infeasible": sum(1 for r in rows if not r["feasible"]),
        "best": None, "rounds": [], "start_designs": [], "build": [],
        "same_as": dict(first_level), "probes": len(rows),
    }
    for key in ("no_effect", "flat_objective", "stepped_objective"):
        if first.get(key):
            out[key] = dict(first[key])
    return out


def alternatives_budget_says(levels, say):
    """How a search over compared alternatives ended, from the entries of ``levels``, in the terms of its budget rule: each
    alternative has a budget of its own (and each starting point a share of it), so the sums over alternatives are not one
    budget. One clause for each way the alternatives ended: how many used how many evaluations of how many allowed, and
    ``say(reason)`` for why they stopped. An alternative that failed every evaluation, while others gave results, names no
    end (its own entry does); one that was not searched is not said to have used a budget."""
    groups = {}
    for p in levels:
        groups.setdefault(str(p.get("stopped_because")), []).append(p)
    parts = []
    for reason, mine in groups.items():
        used, allowed = sum(int(p.get("evaluations") or 0) for p in mine), sum(int(p.get("budget") or 0) for p in mine)
        many = f"{len(mine)} alternative{'' if len(mine) == 1 else 's'}"
        if reason in (NOT_SEARCHED, NOT_SEARCHED_TIME, "same_as_first"):
            parts.append(f"{many} not searched ({used} evaluation(s) to tell): {say(reason)}")
        elif reason == "failures" and len(groups) > 1:
            parts.append(f"{many} used {used} of the {allowed} allowed and gave no result")
        else:
            parts.append(f"{many} used {used} of the {allowed} allowed and stopped because {say(reason)}")
    return "; ".join(parts)


def merge_outcomes(outcomes, levels, block):
    """The outcome of a search over every alternative (see :func:`compare`)."""
    sign = _sign(block)
    rows = []
    for outcome, level in zip(outcomes, levels):
        for row in outcome["rows"]:
            rows.append(dict(row, level=dict(level), n=len(rows) + 1))
    offset = 0
    per = []
    for outcome, level in zip(outcomes, levels):
        best = outcome["best"]
        shift = offset
        per.append({"level": dict(level), "best": dict(best, evaluation=best["evaluation"] + shift) if best else None,
                    "baseline": outcome["baseline"], "evaluations": outcome["evaluations"],
                    "budget": outcome["budget"], "stopped_because": outcome["stopped_because"],
                    **({"status": NOT_SEARCHED, "not_searched_because": outcome["not_searched"]}
                       if outcome.get("not_searched") else {}),
                    **({"same_as": dict(outcome["same_as"]), "probes": outcome["probes"]}
                       if outcome.get("same_as") else {})})
        offset += len(outcome["rows"])
    winners = [p for p in per if p["best"] is not None]
    win = min(winners, key=lambda p: sign * p["best"]["objective"]) if winners else per[0]
    comparison = build_comparison(outcomes, per, block)
    best = dict(win["best"], level=dict(win["level"])) if win["best"] else None
    # The search's own end is that of the alternatives that were searched and gave results: one that failed every
    # evaluation, or was not searched, is reported by its own entry (``levels``) and does not name the search's end.
    stops = [o["stopped_because"] for o in outcomes
             if o["stopped_because"] not in ("failures", NOT_SEARCHED, NOT_SEARCHED_TIME)]
    stops = stops or [o["stopped_because"] for o in outcomes]
    stopped = next((s for s in ("time", "the simulation could not be loaded", "failures", "scan_unchanged",
                                "design_unread") if s in stops),
                   "budget" if "budget" in stops else
                   "share" if "share" in stops and stops[0] == "converged" else stops[0])
    first = outcomes[0]
    out = {
        "rows": rows, "evaluations": sum(o["evaluations"] for o in outcomes),
        "scan_evaluations": sum(o["scan_evaluations"] for o in outcomes), "budget": sum(o["budget"] for o in outcomes),
        "plan_budget": first["budget"] * len(outcomes),  # the first alternative is always searched, with the plan's whole budget
        "starts": first["starts"], "per_start": first["per_start"], "levels": per, "level_count": len(outcomes),
        "stopped_because": stopped, "budget_ran_out": any(o["budget_ran_out"] for o in outcomes),
        "method_requested": first["method_requested"], "method_used": first["method_used"],
        "method_why": first["method_why"],
        "notes": list(dict.fromkeys(n for o in outcomes for n in o["notes"])),
        "baseline": win["baseline"],
        "start_log": [dict(s, level=dict(lv)) for o, lv in zip(outcomes, levels) for s in o["start_log"]],
        "seed": first["seed"], "failed": sum(o["failed"] for o in outcomes),
        "infeasible": sum(o["infeasible"] for o in outcomes), "best": best,
        "scan_failed": sum(o.get("scan_failed", 0) for o in outcomes),
        "scan_infeasible": sum(o.get("scan_infeasible", 0) for o in outcomes),
        "rounds": [dict(r, level=dict(lv)) for o, lv in zip(outcomes, levels) for r in o["rounds"]],
        "fixed": dict(level_block(block, win["level"])["fixed"]),
        "comparison": comparison,
        "build": build_facts(outcomes, levels),
    }
    if any("references" in o for o in outcomes):
        # Each design the plan names, as each searched alternative evaluated it (its row's number in the rows above); one
        # FI could not use is said once.
        refs, offset, said = [], 0, set()
        for o, lv in zip(outcomes, levels):
            for e in o.get("references") or []:
                if e.get("used"):
                    refs.append(dict(e, level=dict(lv), **({"evaluation": e["evaluation"] + offset}
                                                            if isinstance(e.get("evaluation"), int) else {})))
                elif e["index"] not in said:
                    said.add(e["index"])
                    refs.append(dict(e))
            offset += len(o["rows"])
        out["references"] = refs
    unused = [dict(d, level=dict(lv)) for o, lv in zip(outcomes, levels)
              for d in (o.get("run_not_used") or {}).get("designs", [])]
    if unused:
        out["run_not_used"] = {"count": len(unused), "designs": unused}
    # A stop that is a fact about the simulation (it does not move the objective) is the search's only when every
    # alternative's search found it: one alternative that did move it shows the simulation reaches the objective.
    for key in ("no_effect", "flat_objective", "stepped_objective"):
        if all(o.get(key) for o in outcomes):
            out[key] = dict(first[key])
    return out


#: The ways a search ends that mean it ran to its own end (or its whole budget): a comparison is earned only between
#: searches that ended like this, not between ones cut by time, by failures, a load error or an early stop.
COMPLETE_STOPS = ("converged", "share", "budget", "finished")


def _tolerance(block, other):
    """The plan's ``improvement_tolerance`` in the objective's unit for a gap against ``other``'s value (relative mode: of
    the other value); ``None`` when the plan gives none."""
    tolerance = block.get("improvement_tolerance")
    value = tolerance.get("value") if isinstance(tolerance, dict) else tolerance
    if not _number(value):
        return None
    mode = str(tolerance.get("mode") or "absolute") if isinstance(tolerance, dict) else "absolute"
    return float(value) * abs(other) if mode == "relative" else float(value)


def build_comparison(outcomes, per, block):
    """What a comparison of alternatives knows about how it was made, and the first of the two statements it may make
    ("ahead at the search's settings", written at the search's end; the second, "still ahead at finer settings", is the
    check's, :func:`second_statement`). Per alternative: whether it was searched, the starting points it ran from, the
    evaluations that answered and that failed, why it stopped, its best value. ``same_setup``: every searched alternative
    had the same starting designs, budget and method (not the same effort: the counts are listed). The statement holds
    only when every alternative was searched to its own end, with the same setup, and the leader beats each other one by
    more than the plan's tolerance (no tolerance: any difference). Otherwise it names why not."""
    if len(outcomes) < 2:
        return None
    sign = _sign(block)
    objective = block["objective"]
    alts = []
    for outcome, entry in zip(outcomes, per):
        kind = "agrees" if outcome.get("same_as") else "not_searched" if outcome.get("not_searched") else "searched"
        counted = [r for r in outcome["rows"] if r.get("counted", True) and r.get("stage") != "scan"]
        answered = sum(1 for r in counted if r.get("status") == "ok")
        best = outcome.get("best") if kind == "searched" else None
        alts.append({"level": dict(entry["level"]), "kind": kind, "starts": len(outcome.get("start_log") or []),
                     "evaluations": outcome["evaluations"], "answered": answered, "failed": len(counted) - answered,
                     "stopped_because": outcome["stopped_because"],
                     "complete": kind == "searched" and outcome["stopped_because"] in COMPLETE_STOPS,
                     "best": best["objective"] if best else None,
                     **({"agrees_with": dict(outcome["same_as"]), "designs_tried": outcome.get("probes")}
                        if kind == "agrees" else {})})
    searched = [o for o, a in zip(outcomes, alts) if a["kind"] == "searched"]
    setups = {json.dumps([o["method_used"], o["budget"], o["starts"], o["per_start"],
                          [json.dumps(d, sort_keys=True, default=str) for d in o.get("start_designs") or []]])
              for o in searched}
    same_setup = len(setups) <= 1
    out = {"alternatives": alts, "same_setup": same_setup, "unit": str(objective.get("unit") or ""),
           "quantity": str(objective["quantity"]), "leader": None, "statement_1": False}
    unit = f" {out['unit']}" if out["unit"] else ""
    skipped = [a for a in alts if a["kind"] != "searched"]
    cut = [a for a in alts if a["kind"] == "searched" and not a["complete"]]
    ranked = sorted((a for a in alts if a["complete"] and a["best"] is not None), key=lambda a: sign * a["best"])
    if skipped:
        out["says_1"] = (f"{len(skipped)} of the {len(alts)} alternatives ("
                         + ", ".join(level_says(a["level"]) for a in skipped[:4]) + (", ..." if len(skipped) > 4 else "")
                         + (") was not searched on its own" if len(skipped) == 1 else ") were not searched on their own")
                         + ", so no best alternative is named.")
    elif cut:
        out["says_1"] = (f"The search of {level_says(cut[0]['level'])} did not run to its own end ("
                         f"{cut[0]['stopped_because']}), so no best alternative is named.")
    elif not same_setup:
        out["says_1"] = ("The alternatives were not searched from the same starting designs with the same budget, so no best "
                         "alternative is named.")
    elif not ranked:
        out["says_1"] = "No alternative has a design that meets every limit."
    else:
        leader, rest = ranked[0], ranked[1:]
        close = [a for a in rest if sign * (a["best"] - leader["best"]) <= (_tolerance(block, a["best"]) or 0.0)]
        if len(ranked) < len(alts):
            out["says_1"] = ("Only " + ", ".join(level_says(a["level"]) for a in ranked) + " reached a design that meets "
                             "every limit; no best alternative is named.")
        elif not rest:
            out["says_1"] = "No best alternative is named."
        elif close:
            near = close[0]
            tol = _tolerance(block, near["best"])
            tied = [a for a in ranked if sign * (a["best"] - leader["best"]) == 0]
            if len(tied) > 1:
                names = [level_says(a["level"]) for a in tied]
                out["says_1"] = (f"{', '.join(names[:-1])} and {names[-1]} all reach " if len(tied) > 2 else
                                 f"{names[0]} and {names[1]} both reach ") + f"{_fmt(leader['best'])}{unit}; no alternative is shown better."
            else:
                out["says_1"] = (f"{level_says(leader['level'])} reaches {_fmt(leader['best'])}{unit} and "
                                 f"{level_says(near['level'])} {_fmt(near['best'])}{unit}; the difference is not more than "
                                 f"the plan's tolerance ({_fmt(tol)}{unit}), so no alternative is shown better.")
        else:
            next_best = rest[0]
            out["leader"] = dict(leader["level"])
            out["statement_1"] = True
            out["says_1"] = (f"At the search's settings, {level_says(leader['level'])} is ahead of every other alternative"
                             + (" by more than the plan's tolerance" if _tolerance(block, next_best["best"]) is not None
                                else "")
                             + f" ({level_says(leader['level'])} {_fmt(leader['best'])}{unit}, next "
                             f"{level_says(next_best['level'])} {_fmt(next_best['best'])}{unit}).")
    return out


#: The most alternatives one sentence of the comparison names; the others are counted.
_MOST_NAMED = 3


def _levels_named(levels):
    """The alternatives as one list: the first :data:`_MOST_NAMED` by name and how many more."""
    names = [level_says(x) for x in levels[:_MOST_NAMED]]
    more = len(levels) - len(names)
    names += [f"{more} more"] if more else []
    return names[0] if len(names) == 1 else "; ".join(names[:-1]) + " and " + names[-1]


def second_statement(comparison, finer):
    """The second statement, "still ahead at finer settings", from the comparison's first (:func:`build_comparison`) and
    the check's record of every searched alternative's best design at the finer settings (``finer``: the check's
    ``alternatives`` entry, :mod:`core.optimum_check`; ``None`` when the check did not run). Returns the sentence to add
    after the first one, or ``""`` when the first statement is not made (nothing was claimed to hold). The alternatives with
    one reason are said together: a clause for each, every one with the same reason, filled a page of a paper."""
    if not isinstance(comparison, dict) or not comparison.get("statement_1"):
        return ""
    if not isinstance(finer, dict) or not finer.get("checked"):
        why = (finer or {}).get("why") if isinstance(finer, dict) else None
        why = why or "FI's check of the best design at finer settings did not run"
        return f"Not checked at finer settings ({why})."
    lead = level_says(comparison["leader"])
    unit = f" {comparison.get('unit')}" if comparison.get("unit") else ""
    against = [x for x in finer.get("against") or [] if isinstance(x, dict)]
    held = [x for x in against if x.get("ahead")]
    if against and len(held) == len(against):
        return "It is still ahead of every other alternative at finer settings."
    better = sorted((x for x in against if x.get("better_at_finer") and not x.get("ahead")),
                    key=lambda x: abs(x.get("gap") or 0.0), reverse=True)
    parts = [f"{level_says(x['level'])} reaches {_fmt(x.get('value'))}{unit} there, better than {lead}" for x in better[:_MOST_NAMED]]
    if len(better) > _MOST_NAMED:
        parts.append(f"{len(better) - _MOST_NAMED} more are better than it there too")
    by_reason: dict[str, list[Any]] = {}
    for x in against:
        if not x.get("ahead") and not x.get("better_at_finer"):
            by_reason.setdefault(str(x.get("why") or "not checked"), []).append(x["level"])
    for why, levels in by_reason.items():
        whom = "any other alternative" if len(levels) == len(against) > 1 else _levels_named(levels)
        parts.append(f"it is not shown ahead of {whom} ({why})")
    ahead = _levels_named([x["level"] for x in held]) if held else ""
    lead_in = f"At finer settings it is ahead of {ahead}; " if ahead else "At finer settings: "
    return lead_in + "; ".join(parts) + "."


def build_facts(outcomes, levels):
    """The plain sentences for what the starting points' first builds showed (:meth:`_Search._note_build`): for each design
    variable that every one-step move of left the answer exactly as it was, under the same choices, how many starting
    points and numbers. Said as what was measured (one step at a time from each starting point); a larger or joint change
    was not tried as such. The search itself is not changed by it. A variable gets one sentence, however many alternatives
    and choices the search started under: one for each made 162 sentences, 12 of the 20 pages of a paper."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for outcome, level in zip(outcomes, levels):
        for entry in outcome.get("build") or []:
            choice = ", ".join(f"{k} = {v}" for k, v in sorted((entry.get("choice") or {}).items()))
            where = ", ".join(x for x in (level_says(level) if level else "", choice) if x)
            for name, n in (entry.get("numbers") or {}).items():
                g = groups.setdefault((name, where), {"starts": 0, "tried": 0, "unchanged": 0, "numbers": 0})
                g["starts"] += 1
                g["tried"] += n["tried"]
                g["unchanged"] += n["unchanged"]
                g["numbers"] = max(g["numbers"], n["tried"])
    out, several = [], False
    by_name: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for (name, where), g in sorted(groups.items()):
        by_name.setdefault(name, []).append((where, g))
    for name, places in by_name.items():
        if len(places) > 1:
            tried, unchanged = (sum(g[k] for _, g in places) for k in ("tried", "unchanged"))
            if unchanged:
                several = True
                still = [where for where, g in places if g["unchanged"] == g["tried"]]
                out.append(f"Over the {len(places)} combinations of what was held fixed, {unchanged} of {tried} one-step moves of "
                           f"`{name}` from the starting points changed neither the objective nor any limited quantity"
                           + ("" if not still or len(still) == len(places) else "; none of its moves did at "
                              + ("; ".join(still) if len(still) <= 3 else f"{len(still)} of the combinations")) + ".")
            continue
        where, g = places[0]
        if not g["unchanged"]:
            continue
        at = f" at {where}" if where else ""
        many = f"each of the {g['numbers']} numbers of `{name}`" if g["numbers"] > 1 else f"`{name}`"
        if g["unchanged"] == g["tried"]:
            out.append(f"In {g['starts']} starting point{'s' if g['starts'] != 1 else ''}, a one-step move of {many} "
                       f"changed neither the objective nor any limited quantity{at}; a larger or joint change was not tried as such.")
        else:
            out.append(f"In {g['starts']} starting point{'s' if g['starts'] != 1 else ''}, {g['unchanged']} of "
                       f"{g['tried']} one-step moves of `{name}` changed neither the objective nor any limited quantity{at}; a larger or "
                       "joint change was not tried as such.")
    return [*out, "Larger or joint changes were not tried as such."] if several else out


def local_search(block, method=None):
    """Which local search of FI's this plan's search runs: ``"cma"`` or ``"simplex"``; ``None`` for a method with none (every
    combination, a scan, a library's) or a block that cannot be read."""
    try:
        probe = _Search(block, 0, method)
    except (KeyError, TypeError, ValueError):
        return None
    if probe.method_used not in ("bounded_local", "global_then_local"):
        return None
    return "cma" if probe._cma_fits() else "simplex"


def start_build(block, method=None):
    """For the time estimate, before any evaluation: what each starting point of a Nelder-Mead local search spends first.
    ``{"numbers": n, "evaluations": n + 1, "per_start": the plan's evaluations for each starting point}`` when the local
    search of this plan is a simplex (it first moves each of the design's numbers once); ``None`` for a CMA-ES, an
    exhaustive or a library method (they have no such build). The search's own record keeps the method it ran."""
    if local_search(block, method) != "simplex":
        return None
    probe = _Search(block, 0, method)
    return {"numbers": probe.space.dims, "evaluations": probe.space.dims + 1, "per_start": probe.per_start}


def not_searched_says(entry):
    """The plain sentence for an alternative that was not searched (``status`` ``not_searched``) and why."""
    return f"{level_says(entry['level'])} was not searched: {entry.get('not_searched_because') or NOT_SEARCHED_BECAUSE}"


def same_as_group_says(entries):
    """One sentence for every alternative that was not searched because it gave the results of the same other one: how many,
    which, and at how many designs. One entry reads as :func:`same_as_says`."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        groups.setdefault(level_key(e["same_as"]), []).append(e)
    out = []
    for group in groups.values():
        if len(group) == 1:
            out.append(same_as_says(group[0]))
            continue
        n = max(int(e.get("probes") or 0) for e in group)
        out.append(f"{len(group)} alternatives gave the same objective and limits as {level_says(group[0]['same_as'])} at "
                   f"the {n} designs checked and were not searched on their own: "
                   + ", ".join(level_says(e["level"]) for e in group) + " (their other results at those designs are their own)")
    return out


def same_as_says(entry):
    """The plain sentence for an alternative that was not searched because it gave the results of another (no final stop)."""
    n = int(entry.get("probes") or 0)
    return (f"{level_says(entry['level'])} was not searched on its own: at each of the {n} designs tried at both, it gave "
            f"{level_says(entry['same_as'])}'s objective and limits (its other results at those designs are its own)")


class PartRehearsed(list):
    """The requests a rehearsal reached in its ``within_s``: the start of the search's order, not all of it."""


def rehearse(block, *, batch, seed=0, within_s=None):
    """How many designs the search asks for together, request by request after its coarse scan (a list of counts), from
    the search itself run on a stand-in objective with the same ``batch`` as the run: how many designs a method asks for at
    a time (its starting points side by side, a population, a simplex's corners) is how it is written, not what the
    designs give. The stand-in gives each design a fixed objective from its key, so it never looks flat, and every limited
    quantity at its limit, so no design fails; ``None`` for a library method (it runs in the quest's own Python, one step
    at a time) or a block the search cannot run. ``within_s``: a search of many evaluations of a large design takes
    minutes to rehearse, so the rehearsal stops after that many seconds and gives the requests reached, as
    :class:`PartRehearsed`."""
    import hashlib

    if str(block.get("search_method") or "").startswith(("scipy:", "optuna:")):
        return None
    quantity = str((block.get("objective") or {}).get("quantity") or "objective")
    limits = {str(c.get("quantity")): (_parse_limit(c.get("limit")) or ("<=", 0.0))[1]
              for c in block.get("constraints") or [] if isinstance(c, dict)}

    def value(design):
        key = json.dumps(design, sort_keys=True, default=str).encode()
        return {**limits, quantity: int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") / 2 ** 64}

    widths = []
    try:
        deadline = None if within_s is None else time.monotonic() + within_s
        gen = search(block, seed=seed, batch=batch, stop_flat=False, stop_stepped=False)
        request = next(gen)
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                gen.close()
                return PartRehearsed(widths)
            if request["kind"] == "scan":
                rows = [{"design": cell, "values": value(cell)} for cell in grid_cells(request["grid"])]
                request = gen.send(rows)
            elif request["kind"] == "evaluate_many":
                widths.append(len(request["requests"]))
                request = gen.send([{"values": value(r["design"])} for r in request["requests"]])
            elif request["kind"] == "evaluate":
                if request.get("stage") != REFERENCE:
                    widths.append(1)  # (a design the plan names is counted apart, once per search: named_count)
                request = gen.send({"values": value(request["design"])})
            else:
                return None
    except StopIteration:
        return widths
    except (KeyError, TypeError, ValueError, TooManySettings):
        return None


#: The most settings FI lists (or runs) from one grid: each listed setting is a dict, about a kilobyte with its key, so this
#: many is about half a gigabyte; a plan that asks for more is stopped with its count, never cut and never listed.
MAX_LISTED_SETTINGS = 500_000


class TooManySettings(ValueError):
    """A grid has more settings than FI lists. The message is what a person reads."""


class StudyGrid(dict):
    """A protocol's ``grid`` (each setting with every value it takes) together with its ``sub_studies``: separate parts of
    the study that each vary only some of the settings, the others held at one value. Everywhere but in counting and
    listing the settings it is the plain dict of axes, so every reader of the grid keeps working. ``sub_studies``: a list of
    ``{"name", "vary": [axes], "hold": {axis: value}}`` (a setting a sub-study neither varies nor holds is held at its first
    value; ``runs``, when the part gives each of its settings fewer runs than the study: :func:`runs_of`). ``everywhere``: settings every setting of the study is crossed with (what each run compares inside it)."""

    def __init__(self, grid, sub_studies=(), everywhere=()):
        super().__init__(grid)
        self.sub_studies = [dict(s) for s in sub_studies]
        self.everywhere = tuple(everywhere)


def _value_index(values, wanted):
    for i, value in enumerate(values):
        if value == wanted:
            return i
    return None


def study_grid(protocol):
    """The ``grid`` of a protocol (``{}`` when it has none). With ``sub_studies`` that read (each one varying settings of the
    grid, each held value one of its values) it is a :class:`StudyGrid`, so counting and listing the settings give the union
    of the sub-studies' settings; sub-studies that do not read are left out (the plan check names what is wrong with them)."""
    protocol = protocol if isinstance(protocol, dict) else {}
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    subs = protocol.get("sub_studies")
    if not grid or not isinstance(subs, list) or not subs:
        return grid
    found = []
    for sub in subs:
        vary, hold = (sub.get("vary"), sub.get("hold") or {}) if isinstance(sub, dict) else (None, None)
        if (not isinstance(vary, list) or not vary or not all(isinstance(a, str) and a in grid for a in vary)
                or not isinstance(hold, dict)
                or not all(isinstance(a, str) and a in grid and isinstance(grid[a], (list, tuple))
                           and _value_index(grid[a], v) is not None for a, v in hold.items())):
            return grid
        found.append({"name": str(sub.get("name") or ""), "vary": list(vary), "hold": dict(hold),
                      **({"runs": int(sub["runs"])} if _whole_count(sub.get("runs")) else {})})
    return StudyGrid(grid, found)


def part_runs(grid):
    """The runs of each setting that the sub-studies of a grid (:func:`study_grid`) give of their own, one per sub-study
    (``None``: the study's count); ``[]`` when none does."""
    runs = [sub.get("runs") for sub in getattr(grid, "sub_studies", None) or []]
    return runs if any(runs) else []


def runs_of(grid, cell, runs):
    """How many runs the setting ``cell`` gets in a study of ``runs`` runs per setting: the ``runs`` of its sub-study when
    that gives fewer (a setting several sub-studies have gets the most any of them gives it), never more than ``runs``."""
    own = part_runs(grid)
    if not own:
        return runs
    at = parts_with(grid, index_of(grid, cell))
    return min(runs, max(own[k] or runs for k in at)) if at else runs


def runs_range(grid, runs):
    """The fewest and the most runs any setting of the grid gets (:func:`runs_of`); above the settings FI lists, by the
    sub-studies' own numbers."""
    own = part_runs(grid)
    if not own:
        return runs, runs
    if grid_size(grid) > MAX_LISTED_SETTINGS:
        got = [min(runs, r or runs) for r in own]
    else:
        got = [runs_of(grid, cell, runs) for cell in iter_grid_cells(grid)] or [runs]
    return min(got), max(got)


def count_trials(grid, runs):
    """The runs of all settings of a grid together (:func:`runs_of`), a setting two sub-studies share counted once; above
    the settings FI lists, or with too many sub-studies to count exactly, the sum of the sub-studies' (at least the count)."""
    own = part_runs(grid)
    if not own:
        return grid_size(grid) * runs
    each = [min(runs, r or runs) for r in own]
    if grid_size(grid) > MAX_LISTED_SETTINGS:
        return sum(size * r for (_name, size), r in zip(sub_study_sizes(grid), each))
    # the sub-study with the most runs first: a setting several have is counted with it
    once = settings_once(grid, sorted(range(len(each)), key=lambda k: -each[k]))
    return sum(once[k] * r for k, r in enumerate(each))


def runs_words(protocol):
    """The runs of each setting as a reader is told them: "100", or "100 (10 in the part `sweeps`)" when a part of the study
    gives its settings fewer. ``""`` for a protocol with no count."""
    runs = _whole_count(protocol.get("runs_per_setting")) if isinstance(protocol, dict) else None
    if not runs:
        return ""
    subs = getattr(study_grid(protocol), "sub_studies", None) or []
    fewer = [(sub["name"] or f"sub-study {i}", sub["runs"]) for i, sub in enumerate(subs, start=1)
             if sub.get("runs") and sub["runs"] < runs]
    return f"{runs}" + (" (" + ", ".join(f"{r} in the part `{name}`" for name, r in fewer) + ")" if fewer else "")


def not_set_words(protocol, vary, at):
    """``{setting: words}`` of the settings the plan says have no value of their own (``not_set`` of a part of the study) in
    the part that varies every setting of ``vary`` and holds the others as ``at`` does: what each is there, in the plan's
    words. ``{}`` when no part does, or when a part that gives the setting a value fits as well."""
    grid = protocol.get("grid") if isinstance(protocol, dict) and isinstance(protocol.get("grid"), dict) else {}
    subs = protocol.get("sub_studies") if grid else None
    fits = []
    for sub in subs if isinstance(subs, list) else []:
        if not isinstance(sub, dict) or not isinstance(sub.get("vary"), list):
            continue
        loose = sub["not_set"] if isinstance(sub.get("not_set"), dict) else {}
        hold = sub["hold"] if isinstance(sub.get("hold"), dict) else {}
        if all(a in sub["vary"] for a in vary) and all(a in loose or a in sub["vary"] or a not in hold or hold[a] == v
                                                       for a, v in at.items()):
            fits.append(loose)
    return {a: w for a, w in fits[0].items() if all(a in other for other in fits)} if fits else {}


def with_everywhere(grid, inside):
    """``grid`` with the settings ``inside`` (a dict) added, each crossed with every setting of the study; a grid with
    sub-studies stays one."""
    merged = {**grid, **inside}
    if not getattr(grid, "sub_studies", None):
        return merged
    return StudyGrid(merged, grid.sub_studies, tuple(getattr(grid, "everywhere", ())) + tuple(inside))


def with_axes(grid, axes):
    """``axes`` (a dict) as a grid of the same kind as ``grid``: with its sub-studies when it has them."""
    if not getattr(grid, "sub_studies", None):
        return axes
    return StudyGrid(axes, grid.sub_studies, getattr(grid, "everywhere", ()))


def _axis_choices(grid, sub):
    """For one sub-study, the indexes of the values each axis of ``grid`` takes in it (all of them, or the one it is held at)."""
    out = []
    for name, values in grid.items():
        if name in sub["vary"] or name in grid.everywhere:
            out.append(list(range(len(values))))
        else:
            held = _value_index(values, sub["hold"][name]) if name in sub["hold"] else 0
            out.append([held or 0])
    return out


#: Counting the settings that two or more sub-studies share by inclusion-exclusion takes 2^n steps, so it is done for up to this
#: many sub-studies; beyond it :func:`grid_size` lists the settings to count them when the sum of the parts is under the limit
#: FI lists, and otherwise gives that sum (an upper bound: the study is stopped for its size either way).
MAX_EXACT_SUB_STUDIES = 12


def grid_weight(grid, weights=None):
    """The sum, over the settings of a grid, of the product of one weight per axis (``weights``: ``{axis: [a weight for
    each of its values]}``; an axis without one weighs 1 per value, so the sum is the number of settings). For a grid
    with sub-studies it is the sum over the settings in at least one of them (one two share is counted once), worked out
    without listing any: the weight of the settings in all of a set of sub-studies is the product, axis by axis, of the
    weights of the values they all have, and a setting in several sub-studies is taken out of the sum as often as it was
    added. A time estimate that gives each value a cost ratio sums them the same way."""
    names = list(grid)
    each = [list(weights.get(name) or [1] * len(grid[name])) if weights else [1] * len(grid[name]) for name in names]
    subs = getattr(grid, "sub_studies", None)
    if not subs:
        return math.prod(sum(w) for w in each)
    choices = [_axis_choices(grid, sub) for sub in subs]
    if len(subs) > MAX_EXACT_SUB_STUDIES:
        return sum(math.prod(sum(each[k][i] for i in c) for k, c in enumerate(one)) for one in choices)
    total = 0
    for bits in range(1, 1 << len(subs)):
        chosen = [choices[i] for i in range(len(subs)) if bits >> i & 1]
        shared = 1
        for k in range(len(names)):
            shared *= sum(each[k][i] for i in set.intersection(*(set(one[k]) for one in chosen)))
            if not shared:
                break
        total += shared if len(chosen) % 2 else -shared
    return total


def grid_size(grid):
    """How many settings a grid names, counted without listing any: the product of its axes' lengths; for a grid with
    sub-studies, the settings in at least one of them (a setting two of them share is counted once). Always the length of
    :func:`grid_cells`, except above :data:`MAX_EXACT_SUB_STUDIES` sub-studies and more settings than FI lists, where it is the
    sum of the sub-studies' (at least the count, over the limit either way)."""
    subs = getattr(grid, "sub_studies", None)
    total = grid_weight(grid)
    if subs and len(subs) > MAX_EXACT_SUB_STUDIES and total <= MAX_LISTED_SETTINGS:
        return sum(1 for _ in iter_grid_indexes(grid))
    return total


def sub_study_sizes(grid):
    """``[(name, settings)]`` of the sub-studies of a :class:`StudyGrid` (a setting two share is in both), else ``[]``."""
    return [(sub.get("name") or f"sub-study {i}", math.prod(len(c) for c in _axis_choices(grid, sub)))
            for i, sub in enumerate(getattr(grid, "sub_studies", None) or [], start=1)]


def settings_once(grid, order):
    """``{sub-study: settings}`` of a :class:`StudyGrid`, a setting two sub-studies share counted only in the one that comes
    first in ``order`` (indexes of its sub-studies): the settings add up to the ones that run."""
    subs, seen, out = getattr(grid, "sub_studies", None) or [], set(), {}
    for k in order:
        before = len(seen)
        seen.update(itertools.product(*_axis_choices(grid, subs[k])))
        out[k] = len(seen) - before
    return out


def own_settings(grid):
    """``{sub-study: [setting indexes]}`` of a :class:`StudyGrid`: the settings no other of its sub-studies has. What a run
    computes can depend on which sub-study asks for the setting, so a setting two share says nothing of the rest of either."""
    each = [set(itertools.product(*_axis_choices(grid, sub))) for sub in getattr(grid, "sub_studies", None) or []]
    count = {}
    for picked in itertools.chain.from_iterable(each):
        count[picked] = count.get(picked, 0) + 1
    return {k: sorted(p for p in one if count[p] == 1) for k, one in enumerate(each)}


def parts_with(grid, at):
    """The sub-studies of a :class:`StudyGrid` that have the setting ``at`` (:func:`index_of`)."""
    return [k for k, sub in enumerate(getattr(grid, "sub_studies", None) or [])
            if all(i in choices for i, choices in zip(at, _axis_choices(grid, sub)))]


def index_of(grid, cell):
    """A setting of the study as the index of its value on every axis (:func:`iter_grid_indexes`); ``None`` for an axis without
    that value."""
    return tuple(_value_index(values, cell.get(name)) for name, values in grid.items())


def part_cells(grid):
    """``[(name, setting)]``: for each sub-study of a :class:`StudyGrid`, one real setting of it (every setting it varies at its
    middle value, every other at the value it holds), else ``[]``. A part can cost far more than another (what a run of it
    computes differs), so timing a setting of every part is how its cost is known."""
    out = []
    for i, sub in enumerate(getattr(grid, "sub_studies", None) or [], start=1):
        picks = [c[len(c) // 2] for c in _axis_choices(grid, sub)]
        out.append((sub.get("name") or f"sub-study {i}", {name: values[k] for (name, values), k in zip(grid.items(), picks)}))
    return out


def costly_part_cells(grid):
    """``[(name, setting)]``: for each sub-study of a :class:`StudyGrid`, the setting of it that looks the costliest, else ``[]``:
    every setting it varies at its largest number (a count, a size, a number of steps is what a run's work grows with; a
    setting whose values are not numbers stays at its middle value), every other at the value it holds. The middle setting
    of :func:`part_cells` can be far cheaper than the part's biggest one (a sub-study whose settings load many more inputs
    at its large values was timed only at its cheap middle), so a part is timed at both and costed at the dearer."""
    out = []
    for i, sub in enumerate(getattr(grid, "sub_studies", None) or [], start=1):
        picks = []
        for (name, values), choices in zip(grid.items(), _axis_choices(grid, sub)):
            numbers = [(float(values[k]), k) for k in choices
                       if isinstance(values[k], (int, float)) and not isinstance(values[k], bool)]
            picks.append(max(numbers)[1] if len(choices) > 1 and len(numbers) == len(choices) else choices[len(choices) // 2])
        out.append((sub.get("name") or f"sub-study {i}", {name: values[k] for (name, values), k in zip(grid.items(), picks)}))
    return out


def own_costly_cells(grid, timed=()):
    """``[(sub-study, setting)]``: for each sub-study of a :class:`StudyGrid`, the setting only it has (:func:`own_settings`) that
    looks the costliest: its numbers are the largest. Left out when it has no setting of its own, or when one that looks as
    costly is among the settings ``timed`` anyway."""
    names, out, given = list(grid), [], {index_of(grid, c) for c in timed}
    for k, own in own_settings(grid).items():
        varied = [i for i, choices in enumerate(_axis_choices(grid, grid.sub_studies[k])) if len(choices) > 1]
        ranked = [(i, sorted(range(len(grid[names[i]])), key=grid[names[i]].__getitem__)) for i in varied
                  if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in grid[names[i]])]
        size = {p: sum(order.index(p[i]) / len(order) for i, order in ranked) for p in own}
        best = max(own, key=size.__getitem__, default=None)
        if own and not any(p in given and size[p] >= size[best] for p in own):
            out.append((k, {name: grid[name][i] for name, i in zip(names, best)}))
    return out


def has_setting(grid, cell):
    """Whether ``cell`` is a setting the study runs: for a :class:`StudyGrid`, one of at least one of its sub-studies."""
    subs = getattr(grid, "sub_studies", None)
    if not subs:
        return True
    at = [_value_index(values, cell.get(name)) for name, values in grid.items()]
    return any(all(i in choices for i, choices in zip(at, _axis_choices(grid, sub))) for sub in subs)


def check_listable(grid):
    """Raise :class:`TooManySettings` when listing the whole grid would hold more than :data:`MAX_LISTED_SETTINGS`."""
    size = grid_size(grid)
    if size > MAX_LISTED_SETTINGS:
        raise TooManySettings(
            f"the plan asks for {size:,} settings (every combination of the settings' values); FI does not "
            f"list or run more than {MAX_LISTED_SETTINGS:,} settings. Fewer settings or fewer values for each must be "
            "planned; FI does not choose which to leave out.")


def grid_too_large(grid):
    """``""`` when a protocol's ``grid`` is a size FI lists, else one plain sentence: the count (the same
    :func:`grid_size` that :func:`check_listable` stops on, which the trial runner, the run manifest and the script's own
    list all hold to), each setting with its number of values (the most first), and FI's limit. Only ``grid`` multiplies
    the settings: what every run compares inside it (``in_each_run``) is not in it, and ``constants`` have one value. With
    ``sub_studies`` only the settings of one sub-study multiply: the sentence gives each sub-study's count."""
    if not isinstance(grid, dict) or not grid:
        return ""
    listed = {str(k): (v if isinstance(v, (list, tuple)) else [v]) for k, v in grid.items()}
    if getattr(grid, "sub_studies", None):
        listed = StudyGrid(listed, grid.sub_studies, grid.everywhere)
    counts = {k: len(v) for k, v in listed.items()}
    size = grid_size(listed)
    if size <= MAX_LISTED_SETTINGS:
        return ""
    if getattr(listed, "sub_studies", None):
        parts = ", ".join(f"`{name}` {n:,}" for name, n in sorted(sub_study_sizes(listed), key=lambda kv: -kv[1]))
        return (f"the settings in `protocol.grid` and `protocol.sub_studies` are {size:,}, and FI does not list or run more "
                f"than {MAX_LISTED_SETTINGS:,} (the settings of each sub-study, every combination of the values of the "
                f"settings it varies): {parts}")
    axes = ", ".join(f"`{k}` {n} value{'s' if n != 1 else ''}"
                     for k, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n > 1)
    # The limit before the list: a console line cut at its length still says it.
    return (f"the settings in `protocol.grid` are {size:,}, and FI does not list or run more than {MAX_LISTED_SETTINGS:,} "
            f"(every combination of the values of its {len(counts)} settings, each multiplying every other): {axes}")


def iter_grid_indexes(grid):
    """The settings of :func:`grid_cells` one at a time, each as the index of its value on every axis (axes in order),
    without the size check (a caller that takes only the first few)."""
    subs = getattr(grid, "sub_studies", None)
    if not subs:
        yield from itertools.product(*(range(len(v)) for v in grid.values()))
        return
    seen = set()
    for sub in subs:
        for picked in itertools.product(*_axis_choices(grid, sub)):
            if picked not in seen:
                seen.add(picked)
                yield picked


def iter_grid_cells(grid):
    """The settings of :func:`grid_cells` one at a time, without the size check."""
    axes = list(grid.items())
    for picked in iter_grid_indexes(grid):
        yield {a: v[i] for (a, v), i in zip(axes, picked)}


def _spread_values(n):
    """The indexes ``0 .. n-1`` in an order that covers their range early: both ends, then the middle of each gap, level by
    level (``0, n-1, n//2, ...``). A permutation; no randomness."""
    if n <= 0:
        return []
    if n == 1:
        return [0]
    out, gaps = [0, n - 1], [(0, n - 1)]
    while gaps:
        wider = []
        for lo, hi in gaps:
            if hi - lo >= 2:
                mid = (lo + hi) // 2
                out.append(mid)
                wider += [(lo, mid), (mid, hi)]
        gaps = wider
    return out


def _spread_product(choices):
    """Every combination of ``choices`` (for each axis, the list of its value indexes) once, lazily, in an order that reaches
    every value of every axis within the first ``max(len)`` combinations. The longest axis (the first of them) is the
    counter ``p``; every other axis takes ``(p + shift) mod n`` of its own spread-out order (:func:`_spread_values`), one
    block of ``max(len)`` combinations for each vector of shifts, the shifts taken in turn. Each combination is in exactly
    one block (its shift on each axis is fixed by its position on the longest one), so this is a permutation."""
    sizes = [len(c) for c in choices]
    if not choices:
        yield ()
        return
    if not all(sizes):
        return
    lead = sizes.index(max(sizes))
    orders = [[c[i] for i in _spread_values(len(c))] for c in choices]
    others = [a for a in range(len(sizes)) if a != lead]
    for shift in itertools.product(*(range(sizes[a]) for a in others)):
        offset = dict(zip(others, shift))
        for p in range(sizes[lead]):
            yield tuple(orders[a][p] if a == lead else orders[a][(p + offset[a]) % sizes[a]] for a in range(len(sizes)))


def iter_spread_indexes(grid):
    """The settings of :func:`grid_cells`, each once, in an order that reaches every value of every setting early (each as
    the index of its value on every axis), lazily, without the size check: what a study cut at the time limit runs, so the
    part that runs is spread over the plan's values rather than its first few (:func:`_spread_product`). With sub-studies
    they take turns, one new setting each, so every part of the study starts early. Deterministic: no model, no randomness."""
    subs = getattr(grid, "sub_studies", None)
    if not subs:
        yield from _spread_product([list(range(len(v))) for v in grid.values()])
        return
    seen = set()
    parts = [_spread_product(_axis_choices(grid, sub)) for sub in subs]
    while parts:
        alive = []
        for part in parts:
            for picked in part:
                if picked not in seen:
                    seen.add(picked)
                    yield picked
                    alive.append(part)
                    break
        parts = alive


def iter_spread_cells(grid):
    """The settings of :func:`iter_spread_indexes` as settings (``{axis: value}``)."""
    axes = list(grid.items())
    for picked in iter_spread_indexes(grid):
        yield {a: v[i] for (a, v), i in zip(axes, picked)}


def plan_position(grid):
    """A function giving, for a setting's value indexes (as :func:`iter_grid_indexes` yields them), a key that sorts settings
    in the plan's own order (:func:`grid_cells`), without listing the grid."""
    subs = getattr(grid, "sub_studies", None)
    if not subs:
        return lambda picked: (0, tuple(picked))
    choices = [[set(c) for c in _axis_choices(grid, sub)] for sub in subs]

    def key(picked):
        part = next((i for i, one in enumerate(choices) if all(k in c for k, c in zip(picked, one))), len(choices))
        return (part, tuple(picked))

    return key


def first_grid_cells(grid, n):
    """The first ``n`` settings of :func:`grid_cells` (the plan's order), listed lazily: a grid of more settings than FI lists
    is never built whole."""
    return list(itertools.islice(iter_grid_cells(grid), max(1, int(n))))


def grid_cells(grid):
    """Every setting of a grid, as the trial runner makes them: every combination of the values (axes in order), or, for a
    grid with sub-studies, the settings of each sub-study in turn without the ones an earlier sub-study already has."""
    check_listable(grid)
    return list(iter_grid_cells(grid))


def run_sync(block, evaluate, *, seed, method=None, scan_step=None, drive_step=None, deadline=None,
             max_evaluations=None, rounds=None, results=None, most=None, each=None, keep=None):
    """Run the search here, calling ``evaluate(cell) -> dict`` for each design (an exception is a failed evaluation),
    ``scan_step(grid) -> rows`` for the coarse scan (default: ``evaluate`` on each of its cells) and
    ``drive_step(spec)`` (default: :func:`drive` in this process) for a library's method. ``deadline`` is a
    ``time.monotonic()`` time after which no evaluation starts; ``max_evaluations`` stops the search where an earlier
    one was stopped by its time limit (so ``code/run.py`` repeats that search, not a longer one)."""
    gen = compare(block, seed=seed, method=method, rounds=rounds, results=results, most=most, each=each, keep=keep)
    done = 0
    names = [str(v["name"]) for v in block["design_variables"]]
    scanned = {}

    def one(cell):
        started = time.monotonic()
        try:
            values = evaluate(dict(cell))
            if not isinstance(values, dict):
                raise TypeError(f"the simulation returned {type(values).__name__}, not a dict of numbers")
            reply = {"values": {str(k): (float(v) if _number(v) else v) for k, v in values.items()}}
        except Exception as exc:  # noqa: BLE001 -- a failed design is recorded, not raised
            reply = {"failed": f"{type(exc).__name__}: {exc}"[:300]}
        reply["elapsed_s"] = round(time.monotonic() - started, 4)
        return reply

    try:
        request = next(gen)
        while True:
            if request["kind"] == "scan":
                if scan_step is not None:
                    # An alternative's scan is read for its own block (the scan measures every alternative together).
                    reply = (scan_step(request["grid"], block=request["block"], **({"pool": True} if request.get("pool") else {}))
                             if "block" in request else scan_step(request["grid"]))
                else:
                    # the scan measures every alternative together: once for the grid, however often it is asked for
                    grid_key = json.dumps({k: list(v) for k, v in request["grid"].items()}, sort_keys=True, default=str)
                    if grid_key not in scanned:
                        scanned[grid_key] = []
                        for cell in grid_cells(request["grid"]):
                            answer = one(cell)
                            scanned[grid_key].append({"design": {n: cell[n] for n in names},
                                                      "values": answer.get("values"), "reason": answer.get("failed", ""),
                                                      "elapsed_s": answer["elapsed_s"]})
                    reply = list(scanned[grid_key])
            elif request["kind"] in ("evaluate", "evaluate_many"):
                # ``evaluate_many`` (the probe of an alternative, see :func:`compare`): one after another here.
                replies = []
                for one_request in request["requests"] if request["kind"] == "evaluate_many" else [request]:
                    if ((deadline is not None and time.monotonic() >= deadline)
                            or (max_evaluations is not None and done >= max_evaluations)):
                        replies.append({"stop": "time"})
                    else:
                        replies.append(one(one_request["cell"]))
                        done += 1
                reply = replies if request["kind"] == "evaluate_many" else replies[0]
            else:
                reply = (drive_step or drive)(request["spec"])
            request = gen.send(reply)
    except StopIteration as finished:
        return finished.value


# --- the record ------------------------------------------------------------------------------------------------------


def _describe(design):
    return ", ".join(f"{k} = {_fmt(v)}" for k, v in design.items())


def best_design(outcome, block, *, seed, check=None, extra=None, entry=None, exact=False, errors=None):
    """``results/best_design.json``: the best design that meets every limit, the baseline at the same settings, the
    improvement, the method, the evaluations used and why the search stopped. Found at the search's numerical settings
    only: nothing here says the design was checked at finer ones (``checked_at_finer_settings`` is false). The best design
    and each alternative's carry what their value was picked among (``picked``, :func:`picked_value`, with ``of``: the
    evaluations counted for it, and ``exact`` when the plan declares the objective exact), so every reader says the pick
    from one fact. ``entry``: the simulation's entry point (kept on the record as ``entry``); ``exact``: the plan declares
    the objective exact; ``errors``: the names FI kept as the objective's own error (:func:`error_names`), the only name a
    pick's error is read under."""
    objective = block["objective"]
    sign = _sign(block)
    unit = str(objective.get("unit") or "")
    best, baseline = outcome["best"], outcome["baseline"]
    rows = outcome.get("rows") or []
    error = objective_error(block) if objective_error(block) in (errors or ()) else None

    def picked(level, of):
        fact = picked_value(rows, block, level, error)
        if fact is not None:
            fact["of"] = of
            if exact:
                fact["exact"] = True
        return fact

    if best is not None:
        best = dict(best, picked=picked(None, outcome["evaluations"]))
    levels = [dict(p, best=dict(p["best"], picked=picked(p["level"], p.get("evaluations"))))
              if isinstance(p.get("best"), dict) else p for p in outcome.get("levels") or []]

    def value_says(top):
        words = picked_words(top.get("picked"), top["objective"], sign=sign, unit=unit, entry=entry, exact=exact)
        return f"{_fmt(top['objective'])}{f' {unit}' if unit else ''}" + (f" ({words})" if words else "")
    improvement = None
    if best is not None and _number(baseline.get("objective")):
        value = sign * (baseline["objective"] - best["objective"])
        # The plan's threshold for "better", when it gives one. Without one the rule is "more than the numerical error
        # of the two designs", which only the check at finer settings can apply: not done here, so not decided here.
        tolerance = block.get("improvement_tolerance")
        tol_value = tolerance.get("value") if isinstance(tolerance, dict) else tolerance
        mode = str(tolerance.get("mode") or "absolute") if isinstance(tolerance, dict) else "absolute"
        threshold = None
        if _number(tol_value):
            threshold = tol_value * abs(baseline["objective"]) if mode == "relative" else tol_value
        improvement = {"value": value,
                       "relative": value / abs(baseline["objective"]) if baseline["objective"] else None,
                       "unit": unit, "better": value > 0, "baseline_feasible": bool(baseline["feasible"]),
                       "threshold": ({"value": tol_value, "mode": mode, "in_unit": threshold}
                                     if threshold is not None else None),
                       "beyond_threshold": (value > threshold) if threshold is not None else None}
    target = block.get("target")
    target_value = target.get("value") if isinstance(target, dict) else target
    evaluations = {"search": outcome["evaluations"], "budget": outcome["budget"], "starts": outcome["starts"],
                   "per_start": outcome["per_start"], "scan": outcome["scan_evaluations"],
                   "failed": outcome["failed"], "infeasible": outcome["infeasible"],
                   "scan_failed": outcome.get("scan_failed", 0), "scan_infeasible": outcome.get("scan_infeasible", 0),
                   "budget_ran_out": outcome["budget_ran_out"], "stopped_because": outcome["stopped_because"],
                   **({"run_not_used": outcome["run_not_used"]["count"]} if outcome.get("run_not_used") else {}),
                   **({"no_effect": outcome["no_effect"]} if outcome.get("no_effect") else {}),
                   **({"flat_objective": outcome["flat_objective"]} if outcome.get("flat_objective") else {}),
                   **({"stepped_objective": outcome["stepped_objective"]} if outcome.get("stepped_objective") else {})}
    u = f" {unit}" if unit else ""
    if best is None and not outcome["rows"] and outcome["stopped_because"] == "time":
        says = "No design was evaluated before the time limit (execution.timeout_s) ran out."
    elif best is None:
        says = (f"No design that meets every limit was found in {outcome['evaluations']} evaluation(s) "
                f"(of {outcome['budget']} allowed).")
        for p in outcome.get("levels") or []:
            if p.get("status") == NOT_SEARCHED:
                says += " " + not_searched_says(p) + "."
    else:
        plan = outcome.get("plan_budget")
        allowed = (f"of {outcome['budget']} allowed; the plan allowed {plan}" if plan and plan > outcome["budget"]
                   else f"of {outcome['budget']} allowed")
        only = _best_only_start(outcome, best)
        if only is not None:
            # FI's own count says the best's search evaluated its start alone: that is said, never "Best design found"
            # (the rule the rows of the pass at the best design follow, :func:`at_best_plan`). In a comparison the counts
            # are that search's own (its entry), never the comparison's merged ones.
            own = _best_entry(outcome, best)
            did = only_start_says(only, best if own is not None else None)
            used, of = ((outcome["evaluations"], allowed) if own is None else
                        (own.get("evaluations"), f"of {own.get('budget')} allowed"))
            says = (f"{did[0].upper()}{did[1:]} ({used} evaluation(s), {of}): {_describe(best['design'])}; "
                    f"{objective['quantity']} = {value_says(best)}")
        else:
            says = (f"Best design found in {outcome['evaluations']} evaluation(s) ({allowed}): "
                    f"{_describe(best['design'])}; {objective['quantity']} = {value_says(best)}")
        if improvement is not None and only is None:
            says += (f", against {_fmt(baseline['objective'])}{u} for the baseline "
                     f"({abs(improvement['value']):.6g}{u} {'better' if improvement['better'] else 'not better'}")
            if improvement["beyond_threshold"] is False and improvement["better"]:
                says += ", less than the plan's threshold for better"
            says += ")"
        says += "."
        if outcome.get("levels"):
            same = [p for p in levels if p.get("same_as")]

            def noted(top):
                note = picked_note(top.get("picked"), top["objective"], unit=unit, entry=entry, exact=exact)
                return f", {note}" if note else ""

            listed = [p for p in levels if not (p.get("same_as") or p.get("status") == NOT_SEARCHED)]
            shown = "; ".join(level_says(p["level"]) + (
                ": " + _fmt(p["best"]["objective"]) + u + noted(p["best"]) if p["best"] else
                ": no design that meets every limit") for p in listed)
            if same or any(p.get("status") == NOT_SEARCHED for p in outcome["levels"]):
                shown += ("; " if shown else "") + "the others were not searched on their own, named below"
            skipped = [p for p in outcome["levels"] if p.get("status") == NOT_SEARCHED]
            says += (f" It is the {'best value recorded' if only is not None else 'best design found'} over "
                     f"{len(outcome['levels'])} alternatives ({shown}), under {level_says(best['level'])}.")
            if any(p["best"] and noted(p["best"]) for p in listed):
                says += " " + picked_shared(sign)
            comparison = outcome.get("comparison")
            if isinstance(comparison, dict) and comparison.get("says_1"):
                says += " " + comparison["says_1"]
            for sentence in same_as_group_says(same):
                says += " " + sentence + "."
            for p in skipped:
                says += " " + not_searched_says(p) + "."
    rounds = [r for r in outcome.get("rounds") or [] if isinstance(r, dict)]
    if rounds:
        by_fi = sum(1 for r in rounds if r.get("by") == "FI")
        who = ("at the person's request" if not by_fi else
               "by FI, because it was still improving when its budget ran out" if by_fi == len(rounds) else
               f"({len(rounds) - by_fi} at the person's request, {by_fi} by FI because it was still improving when its "
               "budget ran out)")
        says += (f" The search was continued {len(rounds)} time(s) {who} "
                 f"({sum(int(r.get('added') or 0) for r in rounds)} more evaluation(s) allowed).")
    small = outcome.get("search_too_small")
    if isinstance(small, dict):
        only = _best_only_start(outcome, best) if best is not None else None
        # The count is FI's estimate before the run; the search may record more designs than it fitted, so what it
        # recorded is given beside it (the searched alternatives' own evaluations).
        searched = [p for p in outcome.get("levels") or [] if p.get("status") != NOT_SEARCHED and not p.get("same_as")]
        recorded = sum(int(p.get("evaluations") or 0) for p in searched) if outcome.get("levels") else int(
            outcome.get("evaluations") or 0)
        fitted = (f"fitted about {small['evaluations']:,} evaluations for the search" if small["evaluations"]
                  else f"fitted no evaluation {beyond_the_scan(block)} for the search")
        says += (f" FI's estimate of the time before the run {fitted} (it recorded {recorded:,}), fewer than the "
                 f"{small['least']:,} a search over a design of {Space(block['design_variables']).dims} numbers needs to "
                 "find a good one, " + ("and the search evaluated no design but its start." if only is not None else
                                        "so the best design found may be far from the best there is."))
    says += (" Found and scored at the search's own numerical settings only; it has not been recomputed at finer "
             "settings.")
    record = {
        "schema": RECORD_SCHEMA,
        "objective": {k: objective.get(k) for k in ("quantity", "direction", "unit", "meaning") if objective.get(k)},
        "best": best,
        "baseline": {**baseline, "source": block["baseline"].get("source")},
        "improvement": improvement,
        "method": {"requested": outcome["method_requested"], "used": outcome["method_used"],
                   "why": outcome["method_why"]},
        "evaluations": evaluations,
        "starts": outcome["start_log"],
        "seed": seed,
        "fixed": dict(outcome.get("fixed") or block.get("fixed") or {}),
        "search_settings": search_settings(block),
        "check_settings": dict(check) if check is not None else check_settings(block),
        "checked_at_finer_settings": False,
        "notes": outcome["notes"],
        "says": says,
        **({"search_too_small": dict(small)} if isinstance(small, dict) else {}),
        # The designs the plan names (``known_designs``), with FI's values of them: only when the plan names any.
        **({"references": outcome["references"]} if "references" in outcome else {}),
    }
    if outcome.get("levels"):
        record["compared"] = {"conditions": sorted({k for p in outcome["levels"] for k in p["level"]}),
                              "levels": levels,
                              **({"comparison": outcome["comparison"]} if outcome.get("comparison") else {}),
                              **({"searches_that_fit": outcome["searches_that_fit"]}
                                 if outcome.get("searches_that_fit") else {})}
    facts = list(outcome["build"]) if outcome.get("levels") else build_facts([outcome], [{}])
    if facts:
        record["first_round"] = facts
    asked = next((r for r in reversed(rounds) if _number(r.get("target"))), None)
    if asked is not None:
        # The person's latest target (a refine) is the one the result is held to.
        target_value, where = asked["target"], "refine"
    else:
        where = "plan"
    if _number(target_value):
        record["target"] = {"value": target_value, "from": where,
                            "reached": bool(best is not None and sign * (best["objective"] - target_value) <= 0)}
    if rounds:
        record["continued"] = rounds
        record["evaluations"]["planned_budget"] = outcome["starts"] * outcome["per_start"] * outcome.get("level_count", 1)
        record["evaluations"]["added_budget"] = sum(int(r.get("added") or 0) for r in rounds)
    if extra:
        record.update(extra)
    if entry and "entry" not in record:
        # The entry point the record's words were said by, kept on the record itself (code/run.py gives no ``extra``), so
        # what is made from it later (run.log's lines, the report) says the picks by the same entry point.
        record["entry"] = entry
    return plain_zero(json.loads(json.dumps(record, allow_nan=False, default=str)))


def plain_zero(value):
    """``value`` with every negative zero written as 0.0, at any depth: -0.0 (what ``0 - 0.0`` or a product with a
    negative number leaves) reads as a number with a sign when it is printed, and is no different from zero."""
    if isinstance(value, float):
        return 0.0 if value == 0.0 else value
    if isinstance(value, dict):
        return {k: plain_zero(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_zero(v) for v in value]
    return value


def ledger_lines(outcome, block):
    """The ledger: one line saying what the search was, then one line per evaluation."""
    head = {"schema": LEDGER_SCHEMA, "event": "search", "objective": block["objective"],
            "method": outcome["method_used"], "method_requested": outcome["method_requested"],
            "budget": outcome["budget"], "starts": outcome["starts"], "per_start": outcome["per_start"],
            "seed": outcome["seed"], "search_settings": search_settings(block)}
    if outcome.get("levels"):
        head["compared"] = [p["level"] for p in outcome["levels"]]
    return [json.dumps(plain_zero(head), default=str)] + [json.dumps(plain_zero(row), default=str) for row in outcome["rows"]]


# --- a library's method, where the library is installed ------------------------------------------------------------


class _Ask(Exception):
    pass


class _Enough(Exception):
    pass


def _keyword_seed(function, seed):
    import inspect

    try:
        names = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return {}
    if "rng" in names:
        return {"rng": seed}
    if "seed" in names:
        return {"seed": seed}
    return {}


def _drive_scipy(spec, name, answers, counts):
    try:
        import scipy.optimize as so
    except ImportError:
        return {"unavailable": "scipy"}
    d = len(spec["variables"])
    bounds = [(0.0, 1.0)] * d
    starts, per, total, seed = spec["starts"], int(spec["per_start"]), int(spec["total"]), int(spec["seed"])

    def objective(start, limit):
        def f(x):
            point = [float(v) for v in x]
            key = json.dumps([start, point])
            if key in answers:
                return answers[key]
            if counts.get(start, 0) >= limit:
                raise _Enough()
            raise _Ask({"u": [min(1.0, max(0.0, v)) for v in point], "start": start, "key": key})
        return f

    lname = name.lower()
    try:
        if lname == "differential_evolution":
            so.differential_evolution(objective(0, total), bounds, x0=starts[0],
                                      **_keyword_seed(so.differential_evolution, seed))
        elif lname == "dual_annealing":
            so.dual_annealing(objective(0, total), bounds, x0=starts[0], maxfun=total,
                              **_keyword_seed(so.dual_annealing, seed))
        elif lname == "direct":
            so.direct(objective(0, total), bounds, maxfun=total)
        else:
            method = "Nelder-Mead" if lname == "minimize" else name
            spent = False
            for index, x0 in enumerate(starts):
                try:
                    so.minimize(objective(index, per), x0, method=method, bounds=bounds)
                except _Enough:
                    spent = True
            return {"done": f"scipy.optimize.minimize ({method}) finished from every starting point"
                            + (" (some within their share of the budget only)" if spent else ""), "budget": spent}
        return {"done": f"scipy.optimize.{name} finished"}
    except _Ask as ask:
        return {"ask": ask.args[0]}
    except _Enough:
        return {"done": f"scipy.optimize.{name} used the whole budget", "budget": True}
    except (ValueError, TypeError, AttributeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


_SAMPLERS = {"tpe": "TPESampler", "random": "RandomSampler", "cmaes": "CmaEsSampler", "cma-es": "CmaEsSampler",
             "qmc": "QMCSampler", "gp": "GPSampler", "nsgaii": "NSGAIISampler"}


def _drive_optuna(spec, name, answers, counts):
    try:
        import optuna
    except ImportError:
        return {"unavailable": "optuna"}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cls = getattr(optuna.samplers, _SAMPLERS.get(name.lower(), name), None)
    if cls is None:
        return {"error": f"optuna has no sampler named {name}"}
    try:
        sampler = cls(seed=int(spec["seed"]))
    except TypeError:
        sampler = cls()
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(dict(spec["baseline"]))
    paid = counts.get(0, 0)
    for _ in range(20 * int(spec["total"]) + 50):
        if paid >= int(spec["total"]):
            break
        trial = study.ask()
        params = {}
        for v in spec["variables"]:
            kind, vname = _kind(v), str(v["name"])
            if kind == "choice":
                params[vname] = trial.suggest_categorical(vname, list(v["values"]))
            elif kind == "integer":
                params[vname] = trial.suggest_int(vname, int(v["low"]), int(v["high"]))
            else:
                params[vname] = trial.suggest_float(vname, float(v["low"]), float(v["high"]))
        key = json.dumps([0, params], sort_keys=True)
        if key in answers:
            study.tell(trial, answers[key])
            continue
        return {"ask": {"design": params, "start": 0, "key": key}}
    return {"done": "optuna used every trial of the budget", "budget": True}


def drive(spec):
    """One step of a library's method, replayed from the answers so far: ``{"ask": ...}`` (the next design it wants),
    ``{"done": why}``, ``{"unavailable": library}`` or ``{"error": why}``. The method is run afresh each time with the
    same seed and fed the answers already known, so it asks for the next design it has not been told about."""
    method = str(spec.get("method") or "")
    lib, _, name = method.partition(":")
    answers = {a["key"]: a["value"] for a in spec.get("answers") or []}
    counts = {}  # the evaluations each starting point has spent (a design already evaluated was free)
    for a in spec.get("answers") or []:
        if not a.get("free"):
            counts[a["start"]] = counts.get(a["start"], 0) + 1
    if lib == "scipy":
        return _drive_scipy(spec, name, answers, counts)
    if lib == "optuna":
        return _drive_optuna(spec, name, answers, counts)
    return {"error": f"no library named {lib!r}"}


def _main(argv):
    if argv[1:2] != ["--drive"] or len(argv) < 4:
        sys.stderr.write("usage: optimise_search.py --drive <spec.json> <out.json>\n")
        return 2
    with open(argv[2], encoding="utf-8") as fh:
        spec = json.load(fh)
    try:
        reply = drive(spec)
    except BaseException as exc:  # noqa: BLE001 -- reported to FI, which decides
        if isinstance(exc, KeyboardInterrupt):
            raise
        reply = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    reply["nonce"] = spec.get("nonce")
    with open(argv[3], "w", encoding="utf-8") as fh:
        json.dump(reply, fh)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))


# --- every setting at the best design found ---------------------------------------------------------------------------

#: FI's record of the settings of the coarse scan run again at the best design found (:func:`at_best_plan`): which design
#: each row of the trial record is at, and why a row is at the starting design. Written by FI, read by its tables.
AT_BEST_RECORD = ".fi/optimisation/at_best.json"
AT_BEST_SCHEMA = "fi.at_best/v1"
#: Added to the study's seed for that run: the settings are run on seeds the search did not choose its best design on.
AT_BEST_SEED_OFFSET = 1


def _alike(a, b):
    """Two values of a cell are the same number, list or text (numbers to a relative 1e-9)."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_alike(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_alike(a[k], b[k]) for k in a)
    return _same(a, b)


def reported_design(check):
    """``(design, how)``: the design FI's check at finer settings reported when it is not the search's own pick, read
    from the check's record (``check``: the full record, ``needs/OPTIMUM_CHECK.json``, or its summary in
    ``results/best_design.json``, ``check``). ``how`` is ``"named"`` for a design the plan names (tested first: one that
    replaced the pick carries both flags) and ``"check"`` for another of the search's best designs the check kept; it is
    ``(None, None)`` when the check kept the search's pick, gave no design, or there is no check. The check's own flags
    decide it, never a comparison of designs here."""
    if not isinstance(check, dict):
        return None, None
    best = check.get("best") if isinstance(check.get("best"), dict) else check
    design = best.get("design")
    if not isinstance(design, dict):
        return None, None
    if best.get("reference"):
        return dict(design), "named"
    if best.get("replaces_search_best"):
        return dict(design), "check"
    return None, None


def at_best_plan(summary, record, block, as_scanned=False):
    """``(cells, rows, why)``: the settings of the coarse scan (``summary``, a ``fi.trials/v1`` record) to run again, each
    at the best design the search found for its alternative (``record``: the search's ``best_design.json``). ``rows``
    says for each cell its alternative, the design and ``at``: ``"best"``, or ``"start"`` with why (an alternative that
    was not searched, or one with no design that meets every limit, keeps the starting design, the baseline). ``why`` is
    not empty when nothing is run again: the scan maps the design itself (its rows are already at the designs it scanned),
    or there is no scan. ``as_scanned`` (FI's record shows the scan's runs read none of the design, :func:`design_ignored`):
    the scan's own settings, with no design swapped in (:func:`_as_scanned_plan`)."""
    names = [str(v["name"]) for v in block["design_variables"]]
    base = dict(block["baseline"]["values"])
    top = [c for c in (summary or {}).get("cells") or [] if c.get("level") is None and isinstance(c.get("cell"), dict)]
    if not top:
        return [], [], "the study has no coarse scan"
    if any(not _alike(c["cell"].get(n), base.get(n)) for c in top for n in names):
        return [], [], SCAN_MAPS_DESIGN
    if as_scanned:
        return _as_scanned_plan(top, names, record)
    record = record if isinstance(record, dict) else {}
    best = record.get("best") if isinstance(record.get("best"), dict) else None
    levels = [p for p in ((record.get("compared") or {}).get("levels") or [])
              if isinstance(p, dict) and isinstance(p.get("level"), dict)]
    # The design FI's check reports when it is not the search's pick (:func:`reported_design`: one the plan names, or
    # another of the search's best designs the check kept): the settings of the reported design's alternative run at it,
    # so the tables are at the design the section reports.
    reported, how = reported_design(record.get("check"))
    winner = (best or {}).get("level") if isinstance((best or {}).get("level"), dict) else None

    def entry_of(level):
        return next((p for p in levels if set(p["level"]) == set(level)
                     and all(_alike(p["level"][k], level[k]) for k in level)), None)

    def design_for(cell):
        if not levels:
            if reported is not None:
                return {}, reported, how, "", ""
            if best is not None:
                counts = record.get("evaluations") if isinstance(record.get("evaluations"), dict) else {}
                only = _only_its_start(counts.get("search"), best, record.get("baseline"), counts.get("stopped_because"))
                if only is not None:
                    return ({}, base, "start") + only
                return {}, dict(best["design"]), "best", "", ""
            return {}, base, "start", NO_DESIGN_AT_ALL, KIND_NO_DESIGN
        entry = next((p for p in levels if all(_alike(cell.get(k), v) for k, v in p["level"].items())), None)
        if entry is None:
            return {}, base, "start", NO_ALTERNATIVE_MATCHES, KIND_NO_ALTERNATIVE
        level = dict(entry["level"])
        if entry.get("same_as"):
            agreed = entry_of(entry["same_as"])
            entry = agreed if agreed is not None else entry
        # The winner's alternative, or one whose every probe gave the winner's results (``same_as``): at the design
        # reported, as such an alternative follows the winner's own best otherwise.
        is_winner = winner is not None and any(set(winner) == set(at_level) and all(
            _alike(winner[k], at_level[k]) for k in at_level) for at_level in (level, dict(entry["level"])))
        if entry.get("status") == NOT_SEARCHED:
            why = NOT_SEARCHED_PREFIX + str(entry.get("not_searched_because") or NOT_SEARCHED_BECAUSE)
            # the time allowed fitted no search of it (``_left_out``): FI's own end of the alternative, not its words
            return level, base, "start", why, (KIND_NOT_REACHED if entry.get("stopped_because") == NOT_SEARCHED_TIME
                                               else KIND_NOT_SEARCHED)
        top_design = entry.get("best") if isinstance(entry.get("best"), dict) else None
        if top_design is None and not int(entry.get("evaluations") or 0):
            timed = entry.get("stopped_because") == "time"
            why = NOT_SEARCHED_PREFIX + "no evaluation of it ran" + (" before the time limit" if timed else "")
            return level, base, "start", why, KIND_NOT_REACHED if timed else KIND_NOT_SEARCHED
        if reported is not None and is_winner and not entry.get("same_as"):
            return level, reported, how, "", ""
        if top_design is None:
            return level, base, "start", NONE_FOUND_HERE, KIND_NONE_FOUND
        only = _only_its_start(entry.get("evaluations"), top_design, entry.get("baseline"), entry.get("stopped_because"))
        if only is not None:
            return (level, base, "start") + only
        return level, dict(top_design["design"]), "best", "", ""

    cells, rows, seen = [], [], set()
    for c in top:
        level, design, at, why, kind = design_for(c["cell"])
        # A row at the design FI's check reported: ``named`` (one the plan names) or ``check_kept`` (another of the
        # search's best designs); either is at ``best``.
        flag = {"named": True} if at == "named" else {"check_kept": True} if at == "check" else {}
        at = "best" if flag else at
        cell = {**c["cell"], **{n: design[n] for n in names if n in design}}
        key = json.dumps(cell, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        cells.append(cell)
        rows.append({"cell": cell, "alternative": level, "design": {n: cell.get(n) for n in names}, "at": at,
                     **flag, **({"why": why} if why else {}), **({START_KIND: kind} if kind else {})})
    return cells, rows, ""


#: How many times the two designs' combined error the best design's fresh value must fall short of the starting design's,
#: at a setting, before that setting's rows go back to the starting design (:func:`keep_start_where_worse`).
WORSE_BY_ERRORS = 3.0
#: Why a setting's rows are at the starting design after all (:func:`keep_start_where_worse`).
WORSE_THAN_START = ("the best design found gave a worse value than the starting design on the fresh runs at this "
                    "setting")
#: FI's own whys of a row at the starting design that :func:`at_best_plan` writes (besides :data:`NOT_SEARCHED_PREFIX` and
#: its reason): the whole search found no design that meets every limit; no alternative the search compared has the
#: setting's conditions; the alternative's own search found none.
NO_DESIGN_AT_ALL = "the search found no design that meets every limit"
NO_ALTERNATIVE_MATCHES = "the search compared no alternative with this setting's conditions"
NONE_FOUND_HERE = "its search found no design that meets every limit"
NOT_SEARCHED_PREFIX = "it was not searched: "
#: Why a row is at the starting design when its search was given time but recorded no design past its start
#: (:func:`_only_its_start`): stopped by the time limit, or otherwise.
ONLY_THE_START_TIME = "its search reached the time limit before it evaluated any design but the starting design"
ONLY_THE_START = "its search evaluated no design but the starting design"
#: The field of a row of :data:`AT_BEST_RECORD` at the starting design that says what kind of why it has, written where the
#: row is made (:func:`at_best_plan`, :func:`keep_start_where_worse`, :func:`start_where_none_ran`). Two kinds are results
#: of the search, so the count form of :func:`at_best_says` names their alternatives: :data:`KIND_WORSE` (the best design
#: found measured worse than the start on the fresh runs) and :data:`KIND_NONE_FOUND` (the alternative's own search found
#: no design that meets every limit). The others are counted: :data:`KIND_NOT_SEARCHED`, :data:`KIND_NOT_REACHED` (the
#: time allowed fitted no search of the alternative), :data:`KIND_ONLY_START` (its search ran and evaluated no design but
#: its start, :func:`_only_its_start`), :data:`KIND_NO_DESIGN` (the whole search found none),
#: :data:`KIND_NO_ALTERNATIVE` and :data:`KIND_TIME` (the pass's time ran out before the setting's first run).
START_KIND = "kept"
KIND_WORSE, KIND_NONE_FOUND = "worse", "none_found"
KIND_NOT_SEARCHED, KIND_NOT_REACHED, KIND_NO_DESIGN, KIND_NO_ALTERNATIVE, KIND_TIME = (
    "not_searched", "not_reached", "no_design", "no_alternative", "time")
KIND_ONLY_START = "only_start"


def _best_entry(outcome, best):
    """The entry of ``outcome``'s ``levels`` (a comparison) whose alternative gave ``best``; ``None`` for a search without
    alternatives, or a best that names none of them."""
    level = best.get("level") if isinstance(best.get("level"), dict) else None
    if level is None:
        return None
    return next((p for p in outcome.get("levels") or [] if isinstance(p.get("level"), dict)
                 and set(p["level"]) == set(level) and all(_alike(p["level"][k], level[k]) for k in level)), None)


def _best_only_start(outcome, best):
    """:func:`_only_its_start` for the search that gave ``best``, the best of ``outcome``: the alternative's own entry
    (FI's count of its evaluations, its start and how it stopped) in a comparison, else the search itself. The merged
    count of a comparison is never read for it: six alternatives of one evaluation each are six searches of their start."""
    if outcome.get("levels"):
        entry = _best_entry(outcome, best)
        if entry is None or entry.get("same_as") or entry.get("status") == NOT_SEARCHED:
            return None
        return _only_its_start(entry.get("evaluations"), best, entry.get("baseline"), entry.get("stopped_because"))
    return _only_its_start(outcome.get("evaluations"), best, outcome.get("baseline"), outcome.get("stopped_because"))


def record_only_start(record):
    """:func:`_best_only_start` read from FI's stored record of the search (``results/best_design.json``, written by
    :func:`best_design`): ``(why, kind)`` when FI's own count says the search that gave the record's best evaluated only
    its start (the alternative's own entry in a comparison), else ``None``. What the paper's section reads
    (core/best_design_report.py), by the rule the rows (:func:`at_best_plan`) and the record's sentence follow."""
    record = record if isinstance(record, dict) else {}
    best = record.get("best") if isinstance(record.get("best"), dict) else None
    if best is None:
        return None
    counts = record.get("evaluations") if isinstance(record.get("evaluations"), dict) else {}
    compared = record.get("compared") if isinstance(record.get("compared"), dict) else {}
    levels = [p for p in compared.get("levels") or [] if isinstance(p, dict)]
    return _best_only_start({"levels": levels, "evaluations": counts.get("search"), "baseline": record.get("baseline"),
                             "stopped_because": counts.get("stopped_because")}, best)


def only_start_says(only, best=None):
    """The clause for a search that evaluated only its start (``only``, from :func:`_only_its_start`): "the search [of
    <alternative>] reached the time limit before it evaluated any design but its starting design" (or "evaluated no design
    but its starting design" when it stopped otherwise). ``best``: the best of a comparison, whose alternative is named."""
    level = (best or {}).get("level") if isinstance((best or {}).get("level"), dict) else None
    who = "the search" if level is None else f"the search of {level_says(level)}"
    did = ("reached the time limit before it evaluated any design but its starting design"
           if only[0] == ONLY_THE_START_TIME else "evaluated no design but its starting design")
    return f"{who} {did}"


def _only_its_start(evaluations, best, baseline, stopped):
    """``(why, kind)`` when FI's own count says a search evaluated one design, its start, and its best is that start (by
    design, :func:`_design_key`): its settings are at the starting design, never at a "best design found". ``None``
    otherwise (a search with two evaluations, its start and a named design, made a comparison; one of 51 whose best is
    its start found nothing better; a stored count of none, or below, did not evaluate its start). The why says when the search stopped on the time limit; the kind is
    :data:`KIND_ONLY_START` either way: the search ran, so it is never counted with alternatives that were not searched
    (:data:`KIND_NOT_SEARCHED`) or that the time fitted no search of (:data:`KIND_NOT_REACHED`)."""
    try:
        count = int(evaluations)
    except (TypeError, ValueError):
        return None
    start = (baseline or {}).get("design") if isinstance(baseline, dict) else None
    if count != 1 or not isinstance(start, dict) or not isinstance((best or {}).get("design"), dict):
        return None
    if _design_key(best["design"]) != _design_key(start):
        return None
    return (ONLY_THE_START_TIME if stopped == "time" else ONLY_THE_START), KIND_ONLY_START


def start_kind(row):
    """The kind of why of a row at the starting design (:data:`START_KIND`); ``""`` for a why FI has no kind of. A record
    written before FI wrote the kind has none: its why is then compared for equality with FI's own constants (FI's
    strings, never free text; one that starts with FI's :data:`NOT_SEARCHED_PREFIX` is not searched), and any other why
    has no kind, so the count form keeps its text."""
    kind = (row or {}).get(START_KIND)
    if isinstance(kind, str) and kind:
        return kind
    why = str((row or {}).get("why") or "")
    known = {WORSE_THAN_START: KIND_WORSE, NONE_FOUND_HERE: KIND_NONE_FOUND, NO_DESIGN_AT_ALL: KIND_NO_DESIGN,
             NO_ALTERNATIVE_MATCHES: KIND_NO_ALTERNATIVE, AT_BEST_NONE_RAN: KIND_TIME,
             ONLY_THE_START_TIME: KIND_ONLY_START, ONLY_THE_START: KIND_ONLY_START}
    if why in known:
        return known[why]
    return KIND_NOT_SEARCHED if why.startswith(NOT_SEARCHED_PREFIX) else ""


def _finite(values):
    return [float(v) for v in values or [] if isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v)]


def _mean_and_error(entry, name):
    """The mean of ``name`` over an entry's trials and its error: the spread of the trials plus the largest standard
    error the code returned for it (``<name>_se``); ``None`` when the entry has no value of it."""
    metrics = (entry or {}).get("metrics") or {}
    values = _finite((metrics.get(name) or {}).get("values"))
    if not values:
        return None
    mean = sum(values) / len(values)
    spread = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)) if len(values) > 1 else 0.0
    se = _finite((metrics.get(f"{name}_se") or {}).get("values"))
    return mean, spread + (max(abs(s) for s in se) if se else 0.0)


def _alt_key(row):
    return json.dumps((row or {}).get("alternative") or {}, sort_keys=True, default=str)


def _whole_spread(entries, rows, name):
    """``{alternative: (runs, spread)}``: for each alternative of the pass's rows, the most runs any of its settings got
    and the pooled spread of ``name`` between the runs of the settings that got that many (two or more); the noise of one
    run there, which :func:`keep_start_where_worse` gives a setting the time left with fewer runs."""
    got = {}
    for entry in entries:
        row = next((r for r in rows if _alike(r.get("cell"), entry["cell"])), None)
        if row is None:
            continue
        values = _finite((((entry.get("metrics") or {}).get(name)) or {}).get("values"))
        got.setdefault(_alt_key(row), []).append(values)
    out = {}
    for alt, lists in got.items():
        most = max((len(v) for v in lists), default=0)
        whole = [v for v in lists if len(v) == most and most > 1]
        if not whole:
            continue
        squares = [sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v) for v in whole]
        out[alt] = (most, math.sqrt(sum(squares) / len(squares)))
    return out


def keep_start_where_worse(again, scan, rows, block, skip=()):
    """``(again, rows, reverted)``: the trial record of the settings run again at the best design (``again``, a
    ``fi.trials/v1`` record) with each setting whose objective there is worse than the starting design's value at the same
    setting in the coarse scan (``scan``), by more than :data:`WORSE_BY_ERRORS` times their combined error, put back to the
    scan's entries (the setting's rows at the starting design); ``rows`` (from :func:`at_best_plan`) say so. The search
    chose its best on the search's own noisy values; a design that measures worse than the start on fresh runs is not the
    worst (or best) case found at that setting, the start is. ``reverted``: the keys of the entries taken out, each with
    the key of the scan's entry put in its place. ``skip``: alternatives whose rows read none of the design
    (:func:`unread_alternatives`): a value difference between two designs the rows never read is the seeds', so their
    settings keep their rows. A setting the time left with fewer runs than its alternative's others, whose code returns no
    standard error, is judged with their spread between runs (:func:`_whole_spread`), not with an error of about zero."""
    objective = block.get("objective") or {}
    name = str(objective.get("quantity") or "")
    sign = -1.0 if str(objective.get("direction") or "").startswith("min") else 1.0
    names = {str(v["name"]) for v in block.get("design_variables") or []}
    cells = list((again or {}).get("cells") or [])
    scan_cells = list((scan or {}).get("cells") or [])
    if not name or not cells or not scan_cells:
        return again, rows, []

    def top(entries):
        return [c for c in entries if c.get("level") is None and isinstance(c.get("cell"), dict)
                and isinstance(c.get("key"), str)]

    def own(entries, key):
        return [c for c in entries if c.get("key") == key or str(c.get("key") or "").startswith(key + ",")]

    reverted, rows = [], [dict(r) for r in rows]
    spread = _whole_spread(top(cells), rows, name)
    for entry in top(cells):
        row = next((r for r in rows if r.get("at") == "best" and _alike(r.get("cell"), entry["cell"])), None)
        if row is None or any(_alike(row.get("alternative") or {}, s) for s in skip or ()):
            continue
        start = next((s for s in top(scan_cells) if set(s["cell"]) == set(entry["cell"]) and all(
            _alike(s["cell"][k], entry["cell"][k]) for k in entry["cell"] if k not in names)), None)
        best_value, start_value = _mean_and_error(entry, name), _mean_and_error(start, name)
        if start is None or best_value is None or start_value is None:
            continue
        borrowed = spread.get(_alt_key(row))
        if (borrowed is not None and len(_finite(((entry.get("metrics") or {}).get(name) or {}).get("values")))
                < borrowed[0] and not _finite(((entry.get("metrics") or {}).get(f"{name}_se") or {}).get("values"))):
            # fewer runs than the alternative's other settings got (the time cut them off) and no standard error: one
            # run carries the noise those settings' runs show, not none
            best_value = (best_value[0], max(best_value[1], borrowed[1]))
        error = max(best_value[1] + start_value[1], 1e-9 * max(1.0, abs(start_value[0])))
        if sign * (best_value[0] - start_value[0]) >= -WORSE_BY_ERRORS * error:
            continue
        taken = own(cells, entry["key"])
        at = cells.index(taken[0])
        cells = [c for c in cells if c not in taken]
        cells[at:at] = own(scan_cells, start["key"])
        row.update({"cell": dict(start["cell"]), "design": {n: start["cell"].get(n) for n in names},
                    "at": "start", "why": WORSE_THAN_START, START_KIND: KIND_WORSE})
        reverted.append((entry["key"], start["key"]))
    return ({**again, "cells": cells} if reverted else again), rows, reverted


#: Why a setting of a pass at the best design is at the starting design when the time left cut off every one of its runs
#: there (:func:`start_where_none_ran`).
AT_BEST_NONE_RAN = "the time left ran out before its first run at the best design"


def start_where_none_ran(again, scan, rows, block, keys):
    """``(again, rows, reverted)`` as :func:`keep_start_where_worse` gives them, for the settings of a pass at the best
    design that the time left cut off before any of their runs finished (``keys``: their entries' keys in ``again``): each
    gets the coarse scan's entries back (the setting's rows at the starting design), and its row says so
    (:data:`AT_BEST_NONE_RAN`); a row already at the starting design (an alternative that was not searched) keeps its own
    why. A setting the scan has no entry for keeps its entry; the caller sees it missing from ``reverted``."""
    names = {str(v["name"]) for v in block.get("design_variables") or []}
    cells = list((again or {}).get("cells") or [])
    scan_cells = list((scan or {}).get("cells") or [])
    starts = [c for c in scan_cells if c.get("level") is None and isinstance(c.get("cell"), dict)
              and isinstance(c.get("key"), str)]
    reverted, rows = [], [dict(r) for r in rows]

    def own(entries, key):
        return [c for c in entries if c.get("key") == key or str(c.get("key") or "").startswith(key + ",")]

    for entry in [c for c in cells if c.get("level") is None and c.get("key") in set(keys or ())
                  and isinstance(c.get("cell"), dict)]:
        row = next((r for r in rows if _alike(r.get("cell"), entry["cell"])), None)
        start = next((s for s in starts if set(s["cell"]) == set(entry["cell"]) and all(
            _alike(s["cell"][k], entry["cell"][k]) for k in entry["cell"] if k not in names)), None)
        if row is None or start is None:
            continue
        taken = own(cells, entry["key"])
        at = cells.index(taken[0])
        cells = [c for c in cells if c not in taken]
        cells[at:at] = own(scan_cells, start["key"])
        row.update({"cell": dict(start["cell"]), "design": {n: start["cell"].get(n) for n in names},
                    "at": "start", "why": row.get("why") if row.get("at") == "start" else AT_BEST_NONE_RAN,
                    START_KIND: (start_kind(row) if row.get("at") == "start" else KIND_TIME) or None})
        if row[START_KIND] is None:  # a why FI has no kind of: no kind written, so a reader keeps its text
            del row[START_KIND]
        reverted.append((entry["key"], start["key"]))
    return ({**again, "cells": cells} if reverted else again), rows, reverted


# --- how many runs each setting gets at the best design ------------------------------------------------------------------

#: The margin a pass at the best design is priced with over the coarse scan's own wall time (:func:`rerun_price`). Measured
#: on stored studies with randomness, the scan's price was 1.01 to 2.0 times the real pass; on two without it, 0.91 and 0.99.
RERUN_PRICE_MARGIN = 1.2


def _whole_count(value):
    """``value`` as a whole number of runs (1 or more), or ``None`` when it is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 1:
        return None
    return int(value)


def settings_runs(protocol, block, entry):
    """``(today, wanted, fewest)`` for the pass at the best design: FI's own count (``today``: at least two runs, the
    fewest that give a spread between runs, or the search's runs per design when higher; one for a simulation with no
    randomness, ``entry`` ``"run_cell"``), the count the pass asks for (``wanted``: the plan's ``runs_per_setting`` when it
    is higher, never fewer than FI's own) and the plan's ``min_runs_per_setting`` (``fewest``; ``None`` when it gives
    none). The coarse scan's own count is not this: it stays the search's runs per design."""
    protocol = protocol if isinstance(protocol, dict) else {}
    fewest = _whole_count(protocol.get("min_runs_per_setting"))
    if entry != "run_trial":
        return 1, 1, fewest
    today = max(2, _whole_count((block or {}).get("runs_per_evaluation")) or 1)
    return today, max(today, _whole_count(protocol.get("runs_per_setting")) or 0), fewest


def rerun_price(trials_run, settings, search_key):
    """The seconds one run at each of ``settings`` settings at the best design is priced at, so that the time left over
    this price is how many runs per setting fit: the coarse scan's own wall time per run (FI's run record, ``trials_run``
    of ``.fi/run_facts.json``: its wall time over the runs it holds, ``trials``, which is its settings times the search's
    runs per design) times :data:`RERUN_PRICE_MARGIN`. A scan of one run per design gives the same price per setting. The
    pass never has fewer runs per setting than the scan (:func:`settings_runs`), so a setting's own start-up time is never
    spread over more runs than the scan spread it over. ``None`` (no price) unless the record is this search's scan (its
    ``key`` is the search's, ``search_key``) with a wall time and a count of its runs: a cluster job has no wall time, and
    a record of another search or of a measurement is not this scan."""
    if not isinstance(trials_run, dict) or not search_key or trials_run.get("key") != search_key:
        return None
    wall, cells = trials_run.get("wall_s"), _whole_count(trials_run.get("cells"))
    runs = _whole_count(trials_run.get("trials"))
    if isinstance(wall, bool) or not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall <= 0:
        return None
    if cells is None or runs is None or runs < cells or not settings or settings < 1:
        return None
    return float(wall) * int(settings) / runs * RERUN_PRICE_MARGIN


def rerun_count(today, wanted, fit):
    """The runs the pass at the best design asks for: ``wanted`` when the time left fits that many runs per setting
    (``fit``: the time left over :func:`rerun_price`), as many as fit when that is fewer but at least FI's own count
    (``today``), else ``today``; ``today`` when there is no price (``fit`` ``None``). Never fewer than ``today``, so the pass is never smaller than it was before it followed the
    plan, and never more than fit unless ``today`` itself is more."""
    if fit is None or fit < today:
        return today
    return min(wanted, fit)


def at_best_inputs(cells, seed, asked):
    """The hash that identifies a pass at the best design: its settings, its seed and the runs it asked for (``asked``,
    fixed by the plan and the search; not the count the time left fitted, so a re-entry with another time left finds the
    same pass)."""
    return hashlib.sha256(json.dumps({"cells": cells, "seed": seed, "asked": asked}, sort_keys=True,
                                     default=str).encode("utf-8")).hexdigest()


def at_best_kept(old, cells, seed, asked, written):
    """Whether the finished pass ``old`` (:data:`AT_BEST_RECORD` as it is on disk) is the one these settings, this seed and
    this ask would run, and the trial record is still the one it wrote (``written``: the record's hash). A pass FI recorded
    before it asked for the plan's count hashed ``{cells, seed, runs}`` with the runs it ran: that pass stays kept too."""
    if not isinstance(old, dict) or not old.get("done") or not written or old.get("trials_sha256") != written:
        return False
    before = hashlib.sha256(json.dumps({"cells": cells, "seed": seed, "runs": old.get("runs")}, sort_keys=True,
                                       default=str).encode("utf-8")).hexdigest()
    return old.get("inputs") in (at_best_inputs(cells, seed, asked), before)


_ORDINAL = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth",
            10: "tenth"}


def _whole_counts(runs_each):
    """The counts of ``runs_each`` (``{setting key: runs that ran}`` of :data:`AT_BEST_RECORD`) that are whole numbers."""
    if not isinstance(runs_each, dict):
        return []
    return [n for n in runs_each.values() if isinstance(n, int) and not isinstance(n, bool) and n >= 0]


def pass_none_ran_why(settings, as_scanned=False, at_best=None):
    """Why a pass at the best design was not kept when the time left cut off the first run of each of its ``settings``
    (``as_scanned``: a pass that runs the settings as the coarse scan ran them, :func:`_as_scanned_plan`). ``at_best``: the
    settings at the best design, when only those finished no run (the others, of an alternative not searched, did)."""
    if at_best is not None:
        if at_best == 1:
            return "the time left ran out before the one setting at the best design finished a run"
        return f"the time left ran out before any of the {at_best} settings at the best design finished a run"
    where = "as the coarse scan ran them" if as_scanned else "at the best design"
    if settings == 1:
        return f"the time left ran out before its one setting finished a run {where.replace('them', 'it')}"
    return f"the time left ran out before any of the {settings} settings finished a run {where}"


def pass_short_why(runs, runs_each):
    """What the time left cut off of a kept pass at the best design that asked ``runs`` runs per setting (``runs_each``:
    the runs that ran at each setting, before any went back to the starting design), or ``""`` when it cut off none."""
    counts = _whole_counts(runs_each)
    lower = {}
    for n in counts:
        if n < runs:
            lower[n] = lower.get(n, 0) + 1
    if not lower:
        return ""
    parts = []
    for n in sorted(lower, reverse=True):
        what = ("every run" if n == 0 else f"the {_ORDINAL.get(runs, 'last')} run" if runs - n == 1
                else f"the last {runs - n} runs")
        parts.append(f"{what} at {lower[n]} of the {len(counts)} settings")
    return "the time left cut off " + " and ".join(parts)


def _runs_said(rec, zeros=False):
    """``(head, tail)``: the runs :func:`at_best_says` gives a finished pass. ``head``: ``"2 runs each"`` (with ``"of the 3
    asked"`` when no setting got the count asked); ``tail``: ``""``, or, when the time left cut off some runs
    (``runs_each`` of the record, the runs that ran at each setting), the settings with fewer and what the time cut off
    ("1 run at 2 of the 12 settings: the time left cut off the second"). A setting with no run is said in the list of
    settings at the starting design, or, with ``zeros`` (a sentence with no such list), here: it keeps the coarse scan's
    own runs."""
    runs = int(rec.get("runs") or 1)
    every = _whole_counts(rec.get("runs_each"))
    counts = [n for n in every if n > 0]
    if not counts:
        return f"{runs} run{'' if runs == 1 else 's'} each", ""
    most = max(counts)
    head = f"{most} run{'' if most == 1 else 's'} each" + (f" of the {runs} asked" if most < runs else "")
    lower = {}
    for n in counts:
        if n < most:
            lower[n] = lower.get(n, 0) + 1
    none = len(every) - len(counts) if zeros else 0
    total = len(every)
    parts = []
    if lower:
        said = [f"{n} run{'' if n == 1 else 's'} at {lower[n]}" for n in sorted(lower, reverse=True)]
        parts.append(" and ".join(said) + f" of the {total} settings")
    if none:
        parts.append(f"the coarse scan's own runs at {none} of the {total} settings")
    if not parts and most >= runs:
        return head, ""
    short = {runs - n for n in (every if zeros else counts) if n < runs}
    reason = f"the time left cut off the {(_ORDINAL.get(runs) if short == {1} else None) or 'rest'}"
    return head, ("; ".join(parts) + ": " + reason) if parts else reason


def runs_short_of_plan(root, protocol):
    """What a search study's paper says when FI's trial ledger holds fewer runs at some setting than the plan's
    ``runs_per_setting``: ``None`` when the study is no search, the plan gives no count, there is no ledger, every
    setting has at least the plan's count, or FI ran every setting once because the simulation has no randomness (the
    ledger says FI called ``run_cell``: the plan's count is not one such a run can miss, as
    :func:`core.run_manifest.once_per_setting` rules, and a grid study run that way has no such item either). Otherwise the record :func:`core.paper_facts.fewer_runs_text` words
    (``limit: "search"``): the plan's count (``from``), the ledger's fewest and most (``to``), whether that is below the
    plan's minimum, and the case, from FI's record of the pass at the best design (:data:`AT_BEST_RECORD`):
    ``no_rerun`` (no record), ``not_run`` (with its recorded why) or ``ran`` (with ``runs``, ``asked`` and ``fit``, and
    ``groups``: the record's rows grouped as :func:`at_best_says` groups them, best, named and each starting-design why
    (or one ``as_scanned`` group for a pass run as the scan ran it),
    each with the runs the ledger holds for its settings, joined by FI's own key of a setting). No runs are taken from the
    record's ``runs`` or from which design a row is at: only from the ledger."""
    from pathlib import Path

    from . import disclosure as _disclosure
    from .trial_runner import cell_key

    try:
        block = protocol.get("optimisation") if isinstance(protocol, dict) else None
        if not (isinstance(block, dict) and block.get("design_variables")):
            return None
        plan = _whole_count(protocol.get("runs_per_setting"))
        counts = _disclosure.runs_each_setting(Path(root)) if plan is not None else {}
        if not counts or _disclosure.ledger_entries(Path(root)) == {"run_cell"}:
            return None
        low, high = min(counts.values()), max(counts.values())
        if low >= plan:
            return None
        least = _whole_count(protocol.get("min_runs_per_setting"))
        out = {"limit": "search", "from": {"runs_per_setting": plan}, "to": {"runs_per_setting": low, "most": high},
               "settings": len(counts), "plan_minimum": least, "below_plan_minimum": least is not None and low < least}
        try:
            rec = json.loads((Path(root) / AT_BEST_RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rec = None
        if not isinstance(rec, dict):
            return {**out, "case": "no_rerun"}
        if not rec.get("done"):
            return {**out, "case": "not_run", "why": str(rec.get("why") or "")}
        groups = {}
        # A pass run as the coarse scan ran it (its scan's rows read none of the design, :func:`_as_scanned_plan`): one
        # group of its own, never "at the starting design" or "at the best design".
        scanned = bool(rec.get("as_scanned"))
        for row in rec.get("rows") or []:
            if not isinstance(row, dict) or not isinstance(row.get("cell"), dict):
                continue
            at = ("as_scanned" if scanned else "start" if row.get("at") == "start" else "named" if row.get("named")
                  else "best")
            why = str(row.get("why") or "") if at == "start" else ""
            group = groups.setdefault((at, why), {"at": at, "why": why, "settings": 0, "runs": []})
            group["settings"] += 1
            if (n := counts.get(cell_key(row["cell"]))) is not None:
                group["runs"].append(n)
        order = {"best": 0, "named": 1, "start": 2, "as_scanned": 3}
        listed = sorted(groups.values(), key=lambda g: (order[g["at"]], -g["settings"]))
        fit = rec.get("fit")
        return {**out, "case": "ran", "runs": _whole_count(rec.get("runs")), "asked": _whole_count(rec.get("asked")),
                "fit": fit if isinstance(fit, int) and not isinstance(fit, bool) else None,
                **({"why": str(rec["why"])} if isinstance(rec.get("why"), str) and rec["why"] else {}),
                "groups": [{"at": g["at"], "why": g["why"], "settings": g["settings"],
                            "fewest": min(g["runs"]) if g["runs"] else None,
                            "most": max(g["runs"]) if g["runs"] else None} for g in listed]}
    except Exception:  # noqa: BLE001 -- a record FI cannot read gives no item, never a wrong one
        return None


# --- which design variables the runs read (FI's record, ``design_reads``) -------------------------------------------------

#: Why every row of a pass run as the scan ran it is where it is (:func:`at_best_plan` with ``as_scanned``).
AS_SCANNED_WHY = ("FI's record of what the code read shows the coarse scan's runs read none of the design variables, so "
                  "the settings were run again as the coarse scan ran them")
#: What :func:`at_best_says` ends with when the runs read none of the design variables while the search's own calls read
#: some (:func:`design_ignored`).
AS_SCANNED_OWN = ("FI's record of what the code read shows these runs read none of the design variables FI gave them, "
                  "so their results are what the code computed on its own")


def design_ignored(reads):
    """Whether FI's record of what the code read (``reads``: ``design_reads`` of the search's ``run.json`` and of
    :data:`AT_BEST_RECORD`) shows the runs of the settings ignored the design: every design variable is measurable and
    unread in the coarse scan's rows, while the search's own calls took the value of at least one (else the design may
    reach the code another way, and no claim is made). The pass's own rows, when it ran, withdraw the claim only when they
    measurably took the value of one; a pass that cannot tell (a run failed or was cut short) adds nothing."""
    if not isinstance(reads, dict):
        return False
    names = {str(n) for n in reads.get("names") or []}
    if not names:
        return False
    scan = reads.get("scan")
    if not (isinstance(scan, dict) and scan.get("measurable") and names <= {str(n) for n in scan.get("never") or []}):
        return False
    passed = reads.get("pass")
    if isinstance(passed, dict) and passed.get("measurable") and names & {str(n) for n in passed.get("read") or []}:
        return False
    search = reads.get("search") if isinstance(reads.get("search"), dict) else {}
    return bool(names & {str(n) for n in search.get("read") or []})


def design_unread_at(scan, search):
    """The design variables a search-kind call at one alternative took the value of and no scan-kind row there did
    (``scan`` and ``search``: FI's record of what each kind of call read, as :func:`core.trial_runner.design_read_facts`
    gives it, both measurable): the scan's rows then compute a design of their own (a search inside each row) instead of
    the one FI gives them. ``[]`` when either cannot tell, and at an alternative whose search-kind call read none of the
    design (it has none to compute, or the design reaches the code another way)."""
    if not (isinstance(scan, dict) and isinstance(search, dict) and scan.get("measurable") and search.get("measurable")):
        return []
    never = {str(n) for n in scan.get("never") or []}
    return [str(n) for n in search.get("read") or [] if str(n) in never]


def unread_alternatives(reads):
    """The alternatives (each a ``level``) whose coarse-scan rows read none of the design variables, measurably
    (``alternatives`` of ``reads``, FI's record of what the code read)."""
    if not isinstance(reads, dict):
        return []
    names = {str(n) for n in reads.get("names") or []}
    return [dict(a["alternative"]) for a in reads.get("alternatives") or []
            if names and isinstance(a, dict) and isinstance(a.get("alternative"), dict) and a.get("measurable")
            and names <= {str(n) for n in a.get("never") or []}]


def design_never_read(rec, trials_bytes):
    """The design variables FI says the runs of the settings never read: every one when FI's record of what the code read
    shows they ignored the design (:func:`design_ignored`, ``design_reads`` of ``rec``); else, for a record without it or
    where it makes no such claim, :func:`pass_never_read` as before."""
    reads = rec.get("design_reads") if isinstance(rec, dict) else None
    if design_ignored(reads):
        return [str(n) for n in reads.get("names") or []]
    return pass_never_read(rec, trials_bytes)


def _as_scanned_plan(top, names, record):
    """:func:`at_best_plan` for rows that read none of the design: each setting of the scan as it ran, at ``start`` (its
    design is the scan's), with its alternative, and why."""
    record = record if isinstance(record, dict) else {}
    levels = [dict(p["level"]) for p in ((record.get("compared") or {}).get("levels") or [])
              if isinstance(p, dict) and isinstance(p.get("level"), dict)]
    cells, rows, seen = [], [], set()
    for c in top:
        cell = dict(c["cell"])
        key = json.dumps(cell, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        level = next((lv for lv in levels if all(_alike(cell.get(k), v) for k, v in lv.items())), {})
        cells.append(cell)
        rows.append({"cell": cell, "alternative": level, "design": {n: cell.get(n) for n in names}, "at": "start",
                     "why": AS_SCANNED_WHY})
    return cells, rows, ""


def at_best_unread(rec, never_read=()):
    """``(design variables of the pass at the best design, those of them no run of the settings read)``: the names come
    from the record's rows (``rec``, :data:`AT_BEST_RECORD`), the unread ones from ``never_read`` (FI's record of what the
    code read in the runs of the settings, ``never_read`` of the trial record). Both empty when the pass did not run."""
    if not isinstance(rec, dict) or not rec.get("done"):
        return [], []
    names = list(dict.fromkeys(str(n) for r in rec.get("rows") or [] if isinstance(r, dict)
                               and isinstance(r.get("design"), dict) for n in r["design"]))
    never = {str(n) for n in never_read or ()}
    return names, [n for n in names if n in never]


def pass_never_read(rec, trials_bytes):
    """``never_read`` of the trial record (``raw/trials.json`` as bytes, ``trials_bytes``), only when it is the record the
    finished pass at the best design wrote (``rec``, :data:`AT_BEST_RECORD`: its ``trials_sha256`` is the record's hash, as
    ``core/optimise.py`` ``stamp_stored`` pairs them); ``[]`` otherwise. A pass that was not kept (no setting finished a run)
    puts the coarse scan's record back, and an older run has no pass: those rows are the scan's, which may be the search's own evaluations, and a
    record rewritten since the pass is not the pass's, so their reads are never said of the runs of the settings."""
    if not isinstance(rec, dict) or not rec.get("done") or not trials_bytes:
        return []
    if rec.get("trials_sha256") != hashlib.sha256(trials_bytes).hexdigest():
        return []
    try:
        trials = json.loads(trials_bytes)
    except ValueError:
        return []
    never = trials.get("never_read") if isinstance(trials, dict) else None
    return [str(n) for n in never] if isinstance(never, list) else []


#: The design :func:`at_best_says` names for rows at the design FI's check reported when the check kept another of the
#: search's best designs (``check_kept`` rows of :func:`at_best_plan`).
AT_CHECK_KEPT = "the design FI's check reported (another of the search's best designs)"
#: What :func:`at_best_says` adds when the runs of the settings read none of the design variables they were given.
AT_BEST_NONE_READ = ("FI's record of what the code read shows that these runs read none of the design variables, so they "
                     "did not use the design FI gave them.")
#: Where the count form of :func:`at_best_says` says the settings it counts are named: the note that opens FI's tables of
#: every setting, when FI's block of those tables holds it whole (core/results_by_setting.py ``list_pointer``; a block that
#: holds a table always goes to the supplement, under its title "Results for every setting": core/supplement.py ``ALWAYS``,
#: ``_TITLES``), else the file that always holds it.
LIST_IN_TABLES = 'the note that opens "Results for every setting" in the supplement (`paper/supplement.md`)'
LIST_IN_FILE = "`paper/results_by_setting.md`"
#: How many alternatives of one kind that is a result of the search (:data:`KIND_WORSE`, :data:`KIND_NONE_FOUND`) the
#: count form names; with more, they are counted.
WORSE_NAMED = 3
#: The count form's words of why the settings of each kind it counts are at the starting design, for one setting and for
#: several (:func:`_starts_counted`).
_COUNTED_SAYS = {
    KIND_NOT_SEARCHED: ("its alternative was not searched", "their alternatives were not searched"),
    KIND_NOT_REACHED: ("the time allowed fitted no search of its alternative",
                       "the time allowed fitted no search of their alternatives"),
    KIND_ONLY_START: ("its alternative's search evaluated no design but the starting design",
                      "their alternatives' searches evaluated no design but the starting design"),
    KIND_NO_DESIGN: ("the search found no design that meets every limit",) * 2,
    KIND_NO_ALTERNATIVE: ("the search compared no alternative with its conditions",
                          "the search compared no alternative with their conditions"),
    KIND_TIME: ("the time left ran out before its first run at the best design",
                "the time left ran out before their first run at the best design"),
    KIND_WORSE: ("the best design found measured worse there than the starting design on fresh runs",) * 2,
    KIND_NONE_FOUND: ("the search of its alternative found no design that meets every limit",
                      "the searches of their alternatives found no design that meets every limit"),
}
#: The count form's words of a kind whose settings have no alternative (a search without alternatives), where
#: :data:`_COUNTED_SAYS` speaks of one.
_COUNTED_SAYS_ALONE = {KIND_ONLY_START: "the search evaluated no design but the starting design"}
#: The count form's words of each kind whose alternatives it names, for one alternative and for several (after "whose",
#: "its" or "their").
_NAMED_SAYS = {
    KIND_WORSE: ("best design measured worse than the starting design on fresh runs",
                 "best designs measured worse than the starting design on fresh runs"),
    KIND_NONE_FOUND: ("search found no design that meets every limit", "searches found no design that meets every limit"),
}


def _names_joined(names):
    """``names`` as one list in a sentence: "a", "a and b", "a, b and c" (semicolons when a name holds a comma)."""
    if len(names) < 2:
        return "".join(names)
    sep = "; " if any("," in n for n in names) else ", "
    return sep.join(names[:-1]) + " and " + names[-1]


def _starts_counted(rows, of_alt, pointer):
    """The count form's clauses of the settings at the starting design among ``rows``, worded from the kind of each why
    (:func:`start_kind`, FI's own field), never from the why's text: one clause per kind counting its settings; up to
    :data:`WORSE_NAMED` alternatives of a kind that is a result of the search (:data:`_NAMED_SAYS`) named in a clause of
    their own; and, when anything is counted, one last clause saying where each counted setting is named (``pointer``). A
    why FI has no kind of keeps its own text, one clause per why. The first clause names the starting design as the
    baseline; the later ones refer back to it."""
    total = len(rows)
    by_kind = {}
    for r in rows:
        if r.get("at") != "start":
            continue
        kind = start_kind(r)
        key = kind if kind in _COUNTED_SAYS else ("", str(r.get("why") or ""))
        alt = level_says(r.get("alternative") or {})
        group = by_kind.setdefault(key, {})
        group[alt] = group.get(alt, 0) + 1
    counted, named = [], []
    for key, alts in by_kind.items():
        if key in _NAMED_SAYS and len(alts) <= WORSE_NAMED and all(alts):
            named.append((key, alts))
            continue
        k = sum(alts.values())
        head = "every setting" if k == total else f"{k} of the {total} settings"
        why = (key[1] if isinstance(key, tuple) else _COUNTED_SAYS_ALONE[key] if key in _COUNTED_SAYS_ALONE
               and not any(alts) else _COUNTED_SAYS[key][0 if k == 1 else 1])
        start = "the starting design (the baseline)" if not counted else "the starting design"
        counted.append(f"{head} {'is' if k in (1, total) else 'are'} at {start}" + (f", as {why}" if why else ""))
    clauses = list(counted)
    for key, alts in named:
        one = len(alts) == 1
        who = _names_joined([a if n == of_alt.get(a) else f"{a} ({n} of its {of_alt.get(a)} settings)"
                             for a, n in alts.items()])
        words = _NAMED_SAYS[key][0 if one else 1]
        clauses.append(f"so {'is' if one else 'are'} {who}, whose {words}" if clauses else
                       f"{who} {'is' if one else 'are'} at the starting design (the baseline): "
                       f"{'its' if one else 'their'} {words}")
    if counted and pointer:
        clauses.append(f"each setting counted is named in {pointer}")
    return clauses


def at_best_says(rec, never_read=(), *, counted=False, pointer=""):
    """The sentence FI's tables of every setting open with in a search study: which design the rows are at. ``rec``: the
    record (:data:`AT_BEST_RECORD`), or ``None`` when there is none (an older run): the rows are then the coarse scan's,
    at the starting design. ``never_read``: the settings no run of the study's settings read (``never_read`` of the trial
    record, FI's record of what the code asked for): when it holds a design variable, the runs were given the best design
    as their input, not shown to be at it; when it holds every one, the runs did not use it (:data:`AT_BEST_NONE_READ`).

    ``counted``: the count form, for where the paper's body speaks (the writer's note, the "Best design found" section, a
    table cut to fit): the settings at the starting design are counted per kind of why rather than listed, the alternatives
    whose search measured worse than the start or found no design that meets every limit named (:func:`_starts_counted`),
    and ``pointer`` (:data:`LIST_IN_TABLES` or :data:`LIST_IN_FILE`) says, once, where each counted setting is named. The listed form (the default) is the one list: the tables' note, run.log, run.py."""
    if not isinstance(rec, dict):
        return ("Each setting is at the starting design (the baseline), as the coarse scan ran it, not at the best design "
                "the search found.")
    # The runs ignored the design (FI's record of what the code read, :func:`design_ignored`): said, never "at" a design.
    if design_ignored(rec.get("design_reads")) and not rec.get("done"):
        return ("Each setting is as the coarse scan ran it, not at the best design the search found: "
                f"{rec.get('why') or 'it was not run again'}. {AS_SCANNED_OWN}, not at the starting design.")
    if rec.get("done") and rec.get("as_scanned"):  # run as the coarse scan ran them (:func:`_as_scanned_plan`)
        head, tail = _runs_said(rec, zeros=True)
        each = f"The settings were run again as the coarse scan ran them ({head}{'; ' + tail if tail else ''})"
        if design_ignored(rec.get("design_reads")):
            return f"{each}: {AS_SCANNED_OWN}, not at the starting design or at the best design found."
        # The pass's own runs took the value of a design variable: the claim is withdrawn, the way they ran is said.
        return (f"{each}, not at the best design the search found: FI's record of what the code read shows the coarse "
                "scan's runs read none of the design variables FI gave them, so no design was swapped in.")
    if not rec.get("done"):
        return ("Each setting is at the starting design (the baseline), as the coarse scan ran it, not at the best design "
                f"the search found: {rec.get('why') or 'it was not run again'}.")
    rows = [r for r in rec.get("rows") or [] if isinstance(r, dict)]
    names, unread = at_best_unread(rec, never_read)
    best_rows = [r for r in rows if r.get("at") == "best"]
    if best_rows and all(r.get("named") for r in best_rows):
        # FI's check reports a design the plan names: the rows are at it, not at a design the search found.
        what = "the design reported, one the plan names (not one the search found)"
    elif best_rows and all(r.get("check_kept") for r in best_rows):
        what = AT_CHECK_KEPT
    else:
        what = "the best design the search found for its alternative"
    # Every row at the starting design: no design the search found is named; the clauses below say where the rows are.
    how = "" if not best_rows else f" with {what} as its input" if unread else f" at {what}"
    head, tail = _runs_said(rec)
    says = f"Each setting was run again{how} ({head}, on seeds the search did not use{'; ' + tail if tail else ''})"
    # The settings at the starting design: each alternative with each of its whys (one alternative may have two, say one
    # setting the time cut off and one that measured worse); with no alternatives, how many of the settings.
    starts, of_alt = {}, {}
    for r in rows:
        alt = level_says(r.get("alternative") or {})
        of_alt[alt] = of_alt.get(alt, 0) + 1
        if r.get("at") == "start":
            starts[(alt, str(r.get("why") or ""))] = starts.get((alt, str(r.get("why") or "")), 0) + 1
    whys_of = {}
    for alt, _why in starts:
        whys_of[alt] = whys_of.get(alt, 0) + 1
    listed = []
    for (alt, why), k in starts.items():
        if not alt:
            name = "every setting" if k == len(rows) else f"{k} of the {len(rows)} settings"
        else:
            name = alt if whys_of[alt] == 1 else f"{alt} at {k} of its {of_alt[alt]} settings"
        listed.append(f"{name} ({why})" if why else name)
    named_alts = {level_says(r.get("alternative") or {}) or "every setting" for r in best_rows if r.get("named")}
    if named_alts and not all(r.get("named") for r in best_rows):
        says += ("; these are at the design reported, one the plan names (not one the search found): "
                 + ", ".join(sorted(named_alts)))
    kept_alts = {level_says(r.get("alternative") or {}) or "every setting" for r in best_rows if r.get("check_kept")}
    if kept_alts and not all(r.get("check_kept") for r in best_rows):
        says += f"; these are at {AT_CHECK_KEPT}: " + ", ".join(sorted(kept_alts))
    if listed and counted:
        says += "; " + "; ".join(_starts_counted(rows, of_alt, pointer))
    elif listed:
        says += (f"; these are at the starting design (the baseline){' instead' if best_rows else ''}: "
                 + "; ".join(listed))
    if names and len(unread) == len(names):
        return says + ". " + AT_BEST_NONE_READ
    return says + "."


# --- which design each row of the trial record ran at -------------------------------------------------------------------

#: The field FI writes beside each entry's ``key`` in a search study's trial record (``raw/trials.json``) and on each line of
#: its ledger (``raw/ledger.jsonl``): which design the row ran at (:func:`design_from`). Never inside ``cell``, which holds
#: the settings. A record without it is not a search study's.
DESIGN_FROM = "design_from"
#: Why :func:`at_best_plan` leaves the rows of a scan that maps the design itself where they are.
SCAN_MAPS_DESIGN = "the coarse scan maps the design itself, so its rows stay at the designs it scanned"


def design_says(entries):
    """The words FI puts after the label of a result whose rows ran at the designs ``entries`` say (``design_from`` of
    each row): ``""`` when no row is at the starting design or at a best design found (a scan that maps the design, or
    code that read none of the design variables: the plan's label stands)."""
    got = [e for e in entries if isinstance(e, dict) and e.get("at") in ("start", "best")]
    start = [e for e in got if e["at"] == "start"]
    best = [e for e in got if e["at"] == "best"]
    # A row at the design FI's check reported (one the plan names, or another of the search's best designs) and a row at
    # its alternative's own best design found are named for what each is, so no label says one of them for both.
    reported = [e for e in best if e.get("named") or e.get("check_kept")]
    if start and best:
        what = ("best design found" if not reported else "design reported" if len(reported) == len(best) else
                "design reported or best design found")
        return f"{what} at {len(best)} setting{'' if len(best) == 1 else 's'}, starting design at {len(start)}"
    if best:
        named = {json.dumps(e.get("alternative") or {}, sort_keys=True) for e in best}
        if reported and len(reported) < len(best):
            mine = {json.dumps(e.get("alternative") or {}, sort_keys=True) for e in reported}
            own = {json.dumps(e.get("alternative") or {}, sort_keys=True) for e in best if e not in reported}
            alone = reported[0].get("alternative")
            name = level_says(alone) if len(mine) == 1 and not mine & own and isinstance(alone, dict) else ""
            return (f"at the design reported for {name} and at the best design found for the others" if name else
                    "at the design reported or the best design found, by alternative")
        what = ("the design reported (one the plan names)" if all(e.get("named") for e in best) else
                "the design reported" if reported else "the best design found")
        if len(named) > 1:
            return f"at {what} for each setting's alternative"
        name = level_says(best[0].get("alternative") or {}) if isinstance(best[0].get("alternative"), dict) else ""
        return f"at {what} for {name}" if name else f"at {what}"
    if start:
        whys = {str(e.get("why") or "") for e in start}
        if len(whys) > 1:
            return "at the starting design"
        return f"at the starting design ({whys.pop() or 'as the coarse scan ran it'})"
    return ""


def design_tail(entries):
    """The short words FI puts after a value whose rows ran at the designs ``entries`` say: ``", at the starting design"``
    when every one is at the starting design, ``", at the starting design at some settings"`` when some are; ``""``
    otherwise (the label already says the rest)."""
    got = [e.get("at") for e in entries if isinstance(e, dict) and e.get("at") in ("start", "best")]
    if "start" not in got:
        return ""
    return ", at the starting design" if "best" not in got else ", at the starting design at some settings"


def _design_entry(at, *, alternative=None, why="", results=(), named=False, check_kept=False):
    entry = {"at": at}
    if at == "best":
        entry["alternative"] = dict(alternative or {})
        if named:
            entry["named"] = True  # the design FI's check reports, one the plan names
        elif check_kept:
            entry["check_kept"] = True  # the design FI's check reports, another of the search's best designs
    if at == "start" and why:
        entry["why"] = str(why)
    entry["says"] = design_says([entry])
    if results:
        entry["results"] = list(results)
    return entry


def design_from(summary, rec, block, results=(), design_reads=None):
    """``summary`` (a ``fi.trials/v1`` record) with each entry stamped :data:`DESIGN_FROM`: which design it ran at, from
    FI's records only. In order: the code read none of the design variables (``never_read`` holds every one) -> ``code``;
    the pass at the best design (``rec``, :data:`AT_BEST_RECORD`; ``None`` before it) did not run and the scan maps the
    design itself -> ``scanned``; a finished pass -> its row's ``best`` (with its alternative) or ``start`` (with why);
    else ``start``, with the pass's reason. ``says`` is the row's words (:func:`design_says`); ``results`` the results the
    search watches, the only ones those words go after. A per-value record takes its setting's. ``code`` also when FI's
    record of what the code read (``design_reads``, else the one ``rec`` carries) shows the runs ignored the design
    (:func:`design_ignored`), whether or not the pass finished. Pure: a new record."""
    names = [str(v["name"]) for v in (block or {}).get("design_variables") or [] if isinstance(v, dict) and "name" in v]
    cells = [dict(c) if isinstance(c, dict) else c for c in (summary or {}).get("cells") or []]
    rec = rec if isinstance(rec, dict) else None
    never = {str(n) for n in (summary or {}).get("never_read") or []}
    ignored = design_ignored(design_reads if isinstance(design_reads, dict) else (rec or {}).get("design_reads"))
    done = bool(rec and rec.get("done"))
    maps = False
    if not done:
        try:
            maps = at_best_plan(summary, {}, block)[2] == SCAN_MAPS_DESIGN
        except (KeyError, TypeError, ValueError):
            maps = False
    rows = [r for r in (rec or {}).get("rows") or [] if isinstance(r, dict)] if done else []

    def entry_of(cell):
        if ignored or (names and all(n in never for n in names)):
            return _design_entry("code", results=results)
        if maps or (rec and not done and rec.get("why") == SCAN_MAPS_DESIGN):
            return _design_entry("scanned", results=results)
        if not done:
            return _design_entry("start", why=(rec or {}).get("why") or "", results=results)
        row = next((r for r in rows if isinstance(r.get("cell"), dict) and _alike(r["cell"], cell)), None)
        if row is not None and row.get("at") == "best":
            return _design_entry("best", alternative=row.get("alternative"), results=results,
                                 named=bool(row.get("named")), check_kept=bool(row.get("check_kept")))
        return _design_entry("start", why=(row or {}).get("why") or "", results=results)

    own = {}
    for c in cells:
        if isinstance(c, dict) and c.get("level") is None and isinstance(c.get("cell"), dict) and isinstance(c.get("key"), str):
            c[DESIGN_FROM] = own[c["key"]] = entry_of(c["cell"])
    for c in cells:
        if isinstance(c, dict) and c.get("level") is not None and isinstance(c.get("key"), str):
            parent = max((k for k in own if c["key"].startswith(k + ",")), key=len, default=None)
            if parent is not None:
                c[DESIGN_FROM] = dict(own[parent])
    return {**(summary or {}), "cells": cells}


def design_ledger_lines(lines, summary):
    """The lines of a trial ledger (``raw/ledger.jsonl``), each line of a setting stamped with that setting's
    :data:`DESIGN_FROM` from ``summary`` (a record :func:`design_from` stamped), without the list of results. A line FI
    cannot read, or of a setting the record does not hold, is kept as it is."""
    own = {c["key"]: c[DESIGN_FROM] for c in (summary or {}).get("cells") or []
           if isinstance(c, dict) and isinstance(c.get("key"), str) and isinstance(c.get(DESIGN_FROM), dict)}
    out = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            out.append(line)
            continue
        entry = own.get(row.get("cell")) if isinstance(row, dict) and isinstance(row.get("cell"), str) else None
        if entry is None:
            out.append(line)
            continue
        row[DESIGN_FROM] = {k: v for k, v in entry.items() if k != "results"}
        out.append(json.dumps(row, allow_nan=True, default=str))
    return out
