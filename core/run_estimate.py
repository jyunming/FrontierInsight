"""How long the whole run will take, measured on a few trials before it starts.

A study is every setting of the plan's grid times its runs per setting, each setting in its own process
(``core/trial_runner.py``). Before the full run FI times a handful of real trials, adds them up and compares the total
with the time the study is allowed (the topic's own limit when it states one, else ``execution.timeout_s``):

* **What is timed.** One *base* setting (the middle value of every setting that varies) and, for each varying setting, the
  base with that one setting at its first and at its last value (and its quarter points, below): at most
  ``1 + 4 * MAX_AXES`` settings, plus the second runs. A numerical
  resolution that dominates the cost (a finer mesh, a smaller step) is a setting like any other, so it shows up as a
  large factor between the base and one end. A setting of many values (:data:`QUARTERS_FROM`) is timed at its quarter
  points too, since a cost can peak inside its range. The base is run a second time: when that takes far less
  (:data:`ONCE`), the settings share what they compute (a cache), so every timed setting that took far longer than the
  base's second run is run again as well, and its cost is split into what each setting pays (the second run) and what a
  new value pays once (the rest, ``Probe.once_s``). Each timed setting runs its first trial (the process start, the loading of
  the simulation and the first call, as the real run pays them) and, for a stochastic simulation, more trials until the
  later ones have taken :data:`TIMING_LATER_S` (at most :data:`TIMING_TRIALS`), timed on a fine clock: their mean is what
  each further run costs (``Probe.per_trial_s``), and the rest is what the setting costs once whatever its runs
  (``Probe.fixed_s``), so a smaller run is costed with its process start paid once (:meth:`Probe.at`).
* **What is added up.** The cost of the setting a value belongs to is the base's cost times, for each varying setting,
  the ratio measured for that value (values in between are read between their timed neighbours, in proportion), so the
  total is the number of settings times the base's cost times the mean ratio of each varying setting, plus what is paid once:
  per new value of each setting whose values pay it (:func:`_once_cost`), or once for the study. A trial that does
  not finish within its allowance is a lower bound, and the estimate says it is "at least".
* **What it is compared with.** The estimate with a margin of :data:`SAFETY` (one half more) against the time allowed.
  A run that would not fit is given fewer runs per setting (:func:`fit_runs`), never fewer settings, and the 95% interval
  those runs give is stated (:func:`expected_precision`), or said to be unknown before the run. For FI's own limit the
  runs go down only to the fewest the plan states; for the topic's own limit they may go down to
  :data:`MIN_RUNS_FOR_LIMIT` whether or not the plan states a fewest. Every cut is an item the paper must name
  (:data:`core.paper_facts.FEWER_RUNS`).

None of the timed trials is a result: they are run apart from the study, write nothing into FI's ledger and are not
kept. Everything here is arithmetic on the measurements; nothing is a judgement about the science.

The same trials are also a **correctness pilot** (:func:`pilot_problems`): what they returned is read before the full run,
so a simulation that measures nothing is found in minutes, not after the study:

* a metric of the protocol that the trials return (``protocol.metrics``) and that is not a number in ANY pilot trial at ANY
  pilot setting is undefined everywhere. Before it counts, every value of every setting is tried (the others at the base) and
  the settings with few values (at most three) in every combination (:func:`confirm_cells`), so a metric that applies only to
  some of the settings is not mistaken for a broken one; if those cannot all be tried, nothing is claimed;
* a ``mean`` metric that is exactly one value in every pilot trial although the settings change and other results move, and a
  simulation whose every returned number is the same at every setting (:func:`core.flat_output.flat_sweep`). Values that did
  not change are only an observation (a conserved quantity or a true absence of effect look the same), so each of these, and
  the stuck proportions below, is a finding only with evidence from the simulation's own code that the returned value is
  built from no setting (:func:`core.flat_output.unused_outputs`, :func:`core.flat_output.unread_settings`); without the
  code's text, or when the code cannot be followed with certainty, nothing is claimed;
* proportions stuck at a bound: **at least two different** ``proportion`` metrics that are each exactly 0 (or each exactly 1)
  in every pilot trial that returned them, over at least :data:`MIN_STUCK_TRIALS` trials at :data:`MIN_STUCK_SETTINGS`
  settings. The protocol has no structured field that tells a rare-event probability (where 0 is the expected outcome of a
  small pilot) from any other, so one metric at a bound is never a finding; two or more at once are the sign of a simulated
  object that is itself degenerate. Names the plan expects to stay put (``expected_constants``) are exempt. Several proportions
  at opposite bounds that flip only between settings are deliberately **not** a finding: a sharp but honest transition sampled
  by a few settings looks the same, and a pilot of a few trials cannot tell the two apart.

A metric that is undefined at some settings and has a value at others is the plan's own business and is never a finding. The
findings go to the existing repair of the simulation (``RunChecksMixin._pilot_gate``); a metric the trials do not return at all
(a quantity the analysis derives) is left to the checks that follow the run.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import os
import platform
import statistics
import time
from dataclasses import dataclass, field, fields, replace as _replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from . import execution as _execution
from . import in_run as _in_run
from . import metric_spec as _metric_spec
from . import optimise_search as _search
from . import outside_run as _outside
from . import skeleton as _skeleton
from . import trial_checks as _checks
from . import trial_runner as _tr

#: The margin added to the measured total before it is compared with the time allowed.
SAFETY = 1.5
#: The most varying settings that are timed one by one (the first ones, largest range first); the rest are taken as 1.
MAX_AXES = 6
#: A varying setting with at least this many values is also timed at its quarter points, not only at its ends: a cost that
#: peaks inside the range is missed by its ends (a study measured 6 times either end's cost in the middle of a range).
QUARTERS_FROM = 9
#: A setting that takes at least this many times longer the first time it runs than the second reuses what it computed:
#: the settings share a cache, so a new value pays once and the later settings with it pay the second time.
ONCE = 2.0
#: A timed stochastic setting runs its first trial and then more, until the later ones have taken this many seconds, at
#: most :data:`TIMING_TRIALS` in all: one short trial on a coarse clock measured nothing (r12: 0 or 16 ms for a 4 ms trial).
TIMING_LATER_S = 1.0
TIMING_TRIALS = 2000
#: The fewest runs per setting FI goes down to for the topic's own time limit, whatever the plan states (and never below what
#: the plan's checks need, :func:`runs_checks_need`). The paper names every such cut (``core.paper_facts.FEWER_RUNS``).
MIN_RUNS_FOR_LIMIT = 10
#: A study FI's own timing says does not fit, of which fewer than this share of the plan's settings fit the time allowed,
#: goes back to the plan once for a study that fits before it is cut (``RunChecksMixin._cut_grid``): a cut that keeps so
#: little of the plan says little of what the plan asked.
FEW_FIT_SHARE = 0.10
RECORD = Path(".fi") / "run_estimate.json"
#: The settings timed so far, kept while the timing goes on (:func:`keep_timed`).
TIMED_RECORD = Path(".fi") / "timed_settings.json"
#: The range FI's time estimate could be in (kept in the record only, as the reference the running study is checked against), from the share of the study's settings it timed: the estimate divided by
#: ``RANGE_LOW / sqrt(share timed)`` up to the estimate times ``RANGE_HIGH``. Chosen on 246 stored studies (actual wall time inside
#: the range at the start: 90%; the other candidates are scored in C:/fi_runs/replays/2026-11-25_s6_time_range/scores.md).
RANGE_LOW = 5.0
RANGE_HIGH = 2.0
#: The range is said, and watched, only for an estimate over this many seconds (a shorter study's range is not worth a line).
RANGE_FROM_S = 3600.0
#: Under this share of the settings timed, the start line adds that the estimate may be far off.
FEW_TIMED_SHARE = 0.5
#: A running study is told that it left the range once at least this share of its trials is done (on the stored studies:
#: the same true alarms as at 10%, fewer false ones).
ALARM_FROM = 0.2


def few_fit(fit: dict[str, Any] | None) -> bool:
    """Whether FI's measure of a study too long to run (``RunChecksMixin._what_fits``) says fewer than
    :data:`FEW_FIT_SHARE` of its settings fit the time allowed; ``False`` when nothing was measured."""
    if not isinstance(fit, dict):
        return False
    try:
        settings, fits = int(fit.get("settings") or 0), int(fit.get("settings_that_fit") or 0)
    except (TypeError, ValueError):
        return False
    return settings > 0 and fits / settings < FEW_FIT_SHARE


def plain_duration(seconds: float) -> str:
    """``"45 seconds"``, ``"12 minutes"``, ``"3 h 20 min"``, ``"2 days 4 h"``: a length of time as a person says it."""
    s = max(0.0, float(seconds))
    if s < 90:
        n = max(1, round(s))
        return f"{n} second{'s' if n != 1 else ''}"
    minutes = s / 60.0
    if minutes < 60:
        return f"{round(minutes)} minutes"
    hours = minutes / 60.0
    if hours < 48:
        whole = int(hours)
        rest = round((hours - whole) * 60)
        if rest == 60:
            whole, rest = whole + 1, 0
        return f"{whole} h" + (f" {rest} min" if rest and whole < 10 else "")
    days = int(hours // 24)
    return f"{days} days" + (f" {round(hours - 24 * days)} h" if round(hours - 24 * days) else "")


def timed_line(probe: "Probe", count: int) -> str:
    """What the log says when a setting tried before the study took a minute or longer (``count``: settings tried so far),
    so a slow simulation is seen while FI still times it, not only when the timing ends; ``""`` for a quick one."""
    if probe.seconds < 60:
        return ""
    end = " and had not finished" if probe.at_least else ""
    return f"Setting {count} tried before the study: {plain_duration(probe.seconds)}{end}"


def axes_of(grid: dict[str, list[Any]]) -> list[tuple[str, list[Any]]]:
    """The settings of ``grid`` as ``(name, values)``, in the grid's order."""
    return [(str(k), list(v)) for k, v in grid.items() if isinstance(v, list) and v]


def cell_count(grid: dict[str, list[Any]]) -> int:
    """How many settings the study has: every combination of the values, or, for a grid with sub-studies, the settings in
    at least one of them."""
    if getattr(grid, "sub_studies", None) and len(axes_of(grid)) == len(grid):
        return _search.grid_size(grid)
    n = 1
    for _name, values in axes_of(grid):
        n *= len(values)
    return n


def trial_count(grid: dict[str, list[Any]], runs: int, deterministic: bool) -> int:
    each = 1 if deterministic else max(1, int(runs))
    return _search.count_trials(grid, each) if _search.part_runs(grid) else cell_count(grid) * each


@dataclass
class Probe:
    """One timed setting: the whole setting's cost as the real run would pay it (``seconds``), and whether it is only a
    lower bound (the timed trial did not finish within its allowance)."""

    axis: Any  # the setting's name; None for the base; CORNER or PART for the probes that are not one setting's end
    index: int | None
    cell: dict[str, Any]
    seconds: float
    at_least: bool = False
    #: ``{metric: sample standard deviation}`` of the timed trials of a stochastic simulation (empty otherwise): the spread
    #: a precision target on a mean is judged by.
    spread: dict[str, float] = field(default_factory=dict)
    #: What the first two timed trials returned (``{metric: number}``, not-a-number kept): the pilot's evidence of correctness.
    trials: list[dict[str, float]] = field(default_factory=list)
    #: What the setting costs that does not depend on its runs (the process, the loading, the first call's extra), and what
    #: each run costs (the mean of the timed trials after the first): ``seconds`` is ``fixed_s + runs * per_trial_s``.
    #: ``None`` when they were not measured apart (a probe made by hand, or a setting run once): the cost is then taken to
    #: follow the runs in proportion.
    fixed_s: float | None = None
    per_trial_s: float | None = None
    #: How many trials of the setting were timed.
    timed_trials: int = 0
    #: The time the timed trials spent inside the simulation itself (without the process start and the loading), when known.
    call_s: float | None = None
    #: The setting's time the first time it ran, when it was run a second time and took far less (:data:`ONCE`): what it
    #: computed the first time was kept and used again (a cache the settings share), and ``seconds`` is the second time.
    first_s: float | None = None
    #: The most memory (MB) the timed process held, when the executor measured it.
    peak_mb: float | None = None
    #: The time the timed run was allowed (s): a lower bound is learned no better by a run allowed no more than this.
    given_s: float | None = None

    @property
    def once_s(self) -> float:
        """What the setting paid the first time only (0 when it was run once, or cost the same the second time)."""
        return max(0.0, self.first_s - self.seconds) if self.first_s is not None else 0.0

    def at(self, runs: int, runs_now: int) -> "Probe":
        """This setting's cost with ``runs`` runs instead of ``runs_now``."""
        if self.fixed_s is not None and self.per_trial_s is not None:
            seconds = max(0.0, self.fixed_s) + max(1, int(runs)) * self.per_trial_s
        else:
            seconds = self.seconds * max(1, int(runs)) / max(1, int(runs_now))
        seconds = max(seconds, 1e-6)
        return Probe(self.axis, self.index, dict(self.cell), seconds, self.at_least, dict(self.spread),
                     [dict(t) for t in self.trials], self.fixed_s, self.per_trial_s, self.timed_trials,
                     first_s=seconds + self.once_s if self.first_s is not None else None)


@dataclass
class Estimate:
    seconds: float
    at_least: bool
    complete: bool
    cells: int
    trials: int
    #: ``{setting: {value text: how many times the base's cost}}`` for the values that were timed.
    ratios: dict[str, dict[str, float]] = field(default_factory=dict)
    base: dict[str, Any] = field(default_factory=dict)
    base_seconds: float = 0.0
    timed: int = 0
    #: When two or more settings are each costly, the settings at their costly ends together and how many times the base's
    #: cost that was measured: ``{"cell": {...}, "ratio": 3.2}``.
    together: dict[str, Any] | None = None
    #: ``{metric: the largest standard deviation any timed setting's trials showed}``.
    spreads: dict[str, float] = field(default_factory=dict)
    #: A study of separate parts: how many parts it has, and how many of them had a setting timed (a part not timed makes the
    #: estimate a lower bound). ``0, 0`` for a study of one grid.
    parts: int = 0
    parts_timed: int = 0
    #: ``[(part, its settings, the seconds one of its settings took)]``: the cost summed per part.
    part_costs: list[tuple[str, int, float]] = field(default_factory=list)
    #: How many settings run at the same time, and how many times longer a setting takes then than alone (as FI measured
    #: it): ``seconds`` is then the time the run takes, ``work_seconds`` what its settings take one after another.
    at_once: int = 1
    slowdown: float = 1.0
    work_seconds: float = 0.0
    #: What the study pays once per new value rather than at every setting (part of ``seconds``): the first setting with a
    #: value computes what the later ones with it reuse. ``once_axes``: the settings whose every new value pays it (empty
    #: when it is paid once for the whole study, or not at all).
    once_s: float = 0.0
    once_axes: list[str] = field(default_factory=list)


def probe_key(cell: dict[str, Any], runs: int, grid: Any = None) -> str:
    """What a timing of one setting depends on: the setting and its runs (the cost of the whole setting): the study's
    ``runs``, or those its part of ``grid`` gives it."""
    return f"{int(_search.runs_of(grid, cell, runs))}|{_tr.cell_key(cell)}"


def _timed_inputs(quest_root: Path, *, deterministic: bool, thresholds: dict[str, Any] | None,
                  in_each_run: dict[str, list[Any]] | None, where: Sequence[str]) -> Any:
    from . import reuse_key as _reuse

    return _reuse.computed("timings", quest_root, None, config={
        "deterministic": deterministic, "thresholds": dict(thresholds or {}), "in_each_run": dict(in_each_run or {}),
        "machine": [platform.node(), os.cpu_count(), *where]})


def _written(p: Probe) -> dict[str, Any]:
    """A timed setting as the record holds it: a label that is not a setting's name (:data:`PART`) is written as ``label``."""
    out = {f.name: getattr(p, f.name) for f in fields(p)}
    return {**out, "axis": None, "label": p.axis.name} if isinstance(p.axis, _Label) else out


def keep_timed(quest_root: Path, timed: dict[str, Probe], *, deterministic: bool, thresholds: dict[str, Any] | None = None,
               in_each_run: dict[str, list[Any]] | None = None, where: Sequence[str] = ()) -> bool:
    """Keep the settings timed so far (``timed``, by :func:`probe_key`), so a study stopped during its timing does not time them
    again when it goes on (``where``: what runs the simulation, the executor and its python). Whether they were kept: a record
    that cannot be written only means they are timed again."""
    from . import reuse_key as _reuse

    try:
        inputs = _timed_inputs(quest_root, deterministic=deterministic, thresholds=thresholds, in_each_run=in_each_run, where=where)
        if not inputs.complete:
            return False
        path = Path(quest_root) / TIMED_RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"reuse": _reuse.stamp(inputs), "timed": {k: _written(p) for k, p in timed.items()}}), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return False


def timed_before(quest_root: Path, limit_s: float, *, deterministic: bool, thresholds: dict[str, Any] | None = None,
                 in_each_run: dict[str, list[Any]] | None = None, where: Sequence[str] = ()) -> dict[str, Probe]:
    """The settings timed before (:func:`keep_timed`) on the same simulation, data, thresholds and machine; ``{}`` without any.
    One that did not finish in less than this ``limit_s`` would give it is left out (a part's is given its time by
    :func:`measure` itself)."""
    from . import reuse_key as _reuse

    try:
        record = json.loads((Path(quest_root) / TIMED_RECORD).read_text(encoding="utf-8"))
        inputs = _timed_inputs(quest_root, deterministic=deterministic, thresholds=thresholds, in_each_run=in_each_run, where=where)
        labels = {CORNER.name: CORNER, PART.name: PART}
        if not _reuse.matches(record, inputs, "timings"):
            return {}
        timed: dict[str, Probe] = {}
        for key, kept in record["timed"].items():
            label = kept.pop("label", None)
            timed[str(key)] = Probe(**kept)
            if label is not None:
                timed[str(key)].axis = labels[label]
        return {k: p for k, p in timed.items() if not p.at_least or p.axis == PART or 1.1 * (p.given_s or 0.0) >= limit_s / 20.0}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}


def _staged(grid: dict[str, list[Any]]) -> bool:
    """Whether the study is one of sub-studies (its settings are theirs, not every combination of the values)."""
    return bool(getattr(grid, "sub_studies", None)) and len(axes_of(grid)) == len(grid)


def base_indexes(grid: dict[str, list[Any]]) -> dict[str, int]:
    """The place of each setting's value in the base, the setting every other timing is compared with: the middle value of
    each; in a study of sub-studies, the middle setting of its largest one. The middle of every axis together is no setting
    of such a study, and one it never runs can cost thousands of times what its settings do."""
    axes = axes_of(grid)
    mids = {name: len(values) // 2 for name, values in axes}
    if not _staged(grid):
        return mids
    sizes = [size for _name, size in _search.sub_study_sizes(grid)]
    cell = _search.part_cells(grid)[sizes.index(max(sizes))][1]
    return {name: next((i for i, v in enumerate(values) if v == cell[name]), mids[name]) for name, values in axes}


def probe_cells(grid: dict[str, list[Any]]) -> list[tuple[str | None, int | None, dict[str, Any]]]:
    """The settings to time: ``(setting, index of its value, the cell)``; the first is the base (``None, None``). Each is a
    setting the study runs: in a study of sub-studies an end none of them has together with the base's other values is
    left out (the parts' own settings are timed too, :func:`measure`)."""
    axes = axes_of(grid)
    mids = base_indexes(grid)
    base = {name: values[mids[name]] for name, values in axes}
    out: list[tuple[str | None, int | None, dict[str, Any]]] = [(None, None, dict(base))]
    varying = sorted([a for a in axes if len(a[1]) >= 2], key=lambda a: -len(a[1]))[:MAX_AXES]
    order = {name: i for i, (name, _v) in enumerate(axes)}
    inner: list[tuple[str | None, int | None, dict[str, Any]]] = []
    for name, values in sorted(varying, key=lambda a: order[a[0]]):
        n = len(values)
        for index in sorted({0, n - 1} - {mids[name]}):
            out.append((name, index, {**base, name: values[index]}))
        # a setting of many values is timed at its quarter points too (its cost can peak between its two ends), after
        # every setting's ends, so a timing cut short by its budget has the ends of every setting first
        if n >= QUARTERS_FROM:
            inner.extend((name, index, {**base, name: values[index]})
                         for index in sorted({n // 4, (3 * n) // 4} - {mids[name], 0, n - 1}))
    return [out[0], *(p for p in out[1:] + inner if not _staged(grid) or _search.has_setting(grid, p[2]))]


def part_end_cells(grid: dict[str, list[Any]], timed: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    """``[(number of the sub-study, setting)]``: the first and last value of each setting that only sub-studies without the
    base vary (:func:`probe_cells` has no end of it), at the middle setting of the largest sub-study that varies it. ``timed``:
    the settings timed anyway, not given again."""
    if not _staged(grid):
        return []
    ends = {axis for axis, _i, _c in probe_cells(grid) if axis is not None}
    sizes, middles = [size for _n, size in _search.sub_study_sizes(grid)], _search.part_cells(grid)
    out: list[tuple[int, dict[str, Any]]] = []
    for name, values in axes_of(grid):
        parts = [k for k, sub in enumerate(grid.sub_studies) if name in sub["vary"]]  # type: ignore[attr-defined]
        if name in ends or len(values) < 2 or not parts:
            continue
        k = max(parts, key=lambda k: sizes[k])
        for value in (values[0], values[-1]):
            cell = {**middles[k][1], name: value}
            if cell not in timed and (k, cell) not in out:
                out.append((k, cell))
    return out


#: A setting whose end costs at least this many times the base is "costly".
COSTLY = 2.0
#: Up to this many settings are added one by one when the settings interact; beyond it the mean ratios are used, capped.
ENUM_LIMIT = 50000


class _Label:
    """A probe's label that is not a setting's name (:attr:`Probe.axis` holds either). It equals only itself, so a study
    whose setting is called ``part`` or ``together`` is timed and summed like any other setting."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return self.name


#: The label of the probe that times the most expensive setting (every costly end together).
CORNER = _Label("together")
#: The label of a probe that times one setting of a sub-study (``Probe.index``: the number of the sub-study, from 0).
PART = _Label("part")


def _cost_ratio(p: Probe, base: Probe) -> float:
    """How many times the base a setting costs, for deciding which ends are costly. The time inside the simulation is compared
    when both were measured: a slow process start (a loaded machine) is the same for both and would hide a costly end."""
    if p.call_s is not None and base.call_s is not None and base.call_s > 0:
        return max(p.call_s / base.call_s, p.seconds / base.seconds if p.seconds > 0 else 0.0)
    return p.seconds / base.seconds


def costly_ends(grid: dict[str, list[Any]], probes: list[Probe]) -> dict[str, int]:
    """For each setting whose timed end costs at least :data:`COSTLY` times the base, the index of its costlier end."""
    base = next((p for p in probes if p.axis is None), None)
    if base is None or base.seconds <= 0:
        return {}
    out: dict[str, int] = {}
    for name, _values in axes_of(grid):
        ends = [(_cost_ratio(p, base), p.index) for p in probes if p.axis == name and p.index is not None]
        if ends:
            ratio, index = max(ends)
            if ratio >= COSTLY and index is not None:
                out[name] = index
    return out


def corner_cell(grid: dict[str, list[Any]], costly: dict[str, int]) -> dict[str, Any]:
    """The base with every costly setting at its costly end: the most expensive setting the study has. In a study of
    sub-studies that may be no setting of it; then the one with the most of them at their costly end."""
    cell = dict(probe_cells(grid)[0][2])
    ends = {name: values[costly[name]] for name, values in axes_of(grid) if name in costly}
    for n in range(len(ends), 0, -1):
        for names in itertools.combinations(ends, n):
            corner = {**cell, **{name: ends[name] for name in names}}
            if not _staged(grid) or _search.has_setting(grid, corner):
                return corner
    return cell


def _interpolated(known: dict[int, float], n: int) -> list[float]:
    """The ratio at each of ``n`` positions: the timed ones as measured, the others in proportion between their timed
    neighbours (a straight line on a logarithmic scale), never below the smaller or above the larger of the two."""
    out: list[float] = []
    points = sorted(known)
    for i in range(n):
        if i in known:
            out.append(known[i])
            continue
        lower = max((p for p in points if p < i), default=None)
        upper = min((p for p in points if p > i), default=None)
        if lower is None or upper is None:
            out.append(known[points[0]] if lower is None else known[lower])
            continue
        a, b = math.log(max(known[lower], 1e-9)), math.log(max(known[upper], 1e-9))
        out.append(math.exp(a + (b - a) * (i - lower) / (upper - lower)))
    return out


def estimate(grid: dict[str, list[Any]], runs: int, deterministic: bool, probes: list[Probe], *, at_once: int = 1,
             slowdown: float = 1.0) -> Estimate | None:
    """The total time of the study from the timed settings, or ``None`` when the base was not timed.

    ``at_once`` settings running at the same time, each ``slowdown`` times slower than alone (:func:`slowdown_at_once`):
    the run takes the settings' time spread over them, and never less than its costliest timed setting takes then.

    Each setting alone changes the cost by the ratio measured for its values (read in proportion between timed ones). Settings
    are not assumed to multiply: when two or more are each costly, the base with all of them at their costly ends was timed
    too (``together``), and no setting costs more than that one (the study's most expensive setting), nor is any cost taken
    beyond what the product of the ratios measured one by one says; a setting measured dearer than that product raises every
    setting's cost in the same proportion."""
    base = next((p for p in probes if p.axis is None), None)
    if base is None or base.seconds <= 0:
        return None
    axes = axes_of(grid)
    ratios: dict[str, dict[str, float]] = {}
    per_axis: list[list[float]] = []
    complete = sum(1 for p in probes if p.axis not in (CORNER, PART)) == len(probe_cells(grid))
    at_base = base_indexes(grid)
    for name, values in axes:
        known = {at_base[name]: 1.0}
        for p in probes:
            if p.axis == name and p.index is not None:
                known[p.index] = p.seconds / base.seconds
                ratios.setdefault(name, {})[str(values[p.index])] = round(p.seconds / base.seconds, 3)
        per_axis.append(_interpolated(known, len(values)))
    cells = cell_count(grid)
    mean_ratio = 1.0
    for per_value in per_axis:
        mean_ratio *= sum(per_value) / len(per_value)
    total_ratio = cells * mean_ratio
    # Sub-studies: the settings of the study are those of each sub-study (not every combination), so the cost is summed over them.
    staged = _staged(grid)
    if staged:
        total_ratio = _search.grid_weight(grid, {name: per_axis[k] for k, (name, _v) in enumerate(axes)})
    costly = costly_ends(grid, probes)
    corner = next((p for p in probes if p.axis == CORNER), None)
    together = None
    if corner is not None and len(costly) >= 2:
        c = corner.seconds / base.seconds
        product = 1.0
        # in a study of sub-studies the corner may leave out a costly end no setting has with the others: the corner is then
        # not the dearest setting, and caps none
        ends = {name for name, values in axes if name in costly and corner.cell.get(name) == values[costly[name]]}
        cap = max(c, 1.0) if len(ends) == len(costly) else math.inf
        for (name, _values), per_value in zip(axes, per_axis):
            if name in ends:
                product *= per_value[costly[name]]
        scale = max(1.0, c / product) if product > 0 else 1.0
        together = {"cell": dict(corner.cell), "ratio": round(c, 3)}
        if cells <= ENUM_LIMIT:
            total_ratio = 0.0
            for combo in (itertools.product(*per_axis) if not staged else
                          ([per_axis[k][i] for k, i in enumerate(picked)] for picked in _search.iter_grid_indexes(grid))):
                total_ratio += min(math.prod(combo) * scale, cap)
        else:
            total_ratio = min(total_ratio * scale, cells * cap)
    seconds, at_least = base.seconds * total_ratio, any(p.at_least for p in probes)
    sizes = _search.sub_study_sizes(grid) if staged else []
    timed_parts: dict[int | None, Probe] = {}
    for p in probes:  # a part timed at more than one setting is costed at the dearer
        if p.axis == PART and (p.index not in timed_parts or p.seconds > timed_parts[p.index].seconds):
            timed_parts[p.index] = p
    part_costs: list[tuple[str, int, float]] = []
    if sizes and timed_parts:
        # Settings of different parts can cost very different amounts (what a run computes differs), so the cost is summed
        # per part: its settings times the time of a setting of it that was timed (the base's time for a part not timed, and
        # then the total is only a lower bound). The larger of this and the per-setting reading above is taken.
        for k, (name, size) in enumerate(sizes):
            probe = timed_parts.get(k)
            part_costs.append((name, size, probe.seconds if probe is not None else base.seconds))
        # A setting two parts share runs once: it is counted in the dearer of them.
        dearest = sorted(range(len(sizes)), key=lambda k: -part_costs[k][2])
        once = _search.settings_once(grid, dearest) if cells <= ENUM_LIMIT else {k: size for k, (_n, size) in enumerate(sizes)}
        # The settings only this part has are costed at the dearest one of them that was timed: a setting two parts share does
        # the work of both, so it says nothing of the rest of either.
        own = _search.own_settings(grid) if cells <= ENUM_LIMIT else {}
        own_cost: dict[int, float] = {}
        shared_cost: dict[int, float] = {}
        for p in probes if own else []:
            at = _search.index_of(grid, p.cell)
            for k in _search.parts_with(grid, at):
                held = own_cost if at in own[k] else shared_cost
                held[k] = max(held.get(k, 0.0), p.seconds)
        by_part = 0.0
        for k, (name, size, cost) in enumerate(part_costs):
            alone = len(own.get(k) or [])
            mine, both = alone * own_cost.get(k, cost), shared_cost.get(k, cost)
            by_part += mine + (once[k] - alone) * both
            part_costs[k] = (name, size, (mine + (size - alone) * both) / max(1, size))  # what the plan is told a setting takes
        # The per-setting reading stays the floor: it knows of a dear value no part's own timed setting has.
        seconds = max(seconds, by_part)
        at_least = at_least or len(timed_parts) < len(sizes)
    once_s, once_axes = _once_cost(grid, probes, base, axes, staged)
    # a part of the study pays at least what its own timed setting paid the first time
    once_s = max(once_s, sum(p.once_s for p in timed_parts.values()))
    work, n, slower = seconds + once_s, max(1, int(at_once or 1)), max(1.0, float(slowdown or 1.0))
    seconds = work
    if n > 1:
        # Spread over the settings running at once, each as much slower as FI measured; the costliest setting timed is
        # the shortest such a run can be (it runs in one process, however many others run beside it). What is paid once is
        # not spread: the settings that run beside the first one with a value need what it computes.
        seconds = max((work - once_s) * slower / n + once_s * slower,
                      max((p.first_s or p.seconds) for p in probes) * slower)
    return Estimate(seconds=seconds, at_least=at_least, complete=complete,
                    cells=cells, trials=trial_count(grid, runs, deterministic), ratios=ratios, base=dict(base.cell),
                    base_seconds=base.seconds, timed=len(probes), together=together, spreads=spreads_of(probes),
                    parts=len(sizes) if timed_parts else 0, parts_timed=len(timed_parts), part_costs=part_costs,
                    at_once=n, slowdown=slower if n > 1 else 1.0, work_seconds=work, once_s=once_s, once_axes=once_axes)


def _reused(first: Probe, again: Probe) -> bool:
    """Whether the second run of a setting took far less than its first because it reused what the first computed: judged
    on the time inside the simulation when both runs measured it, so a slower first process start (files not yet read
    from disk) is not taken for a cache."""
    if first.call_s is not None and again.call_s is not None and first.call_s > 0:
        # per timed trial: a warm stochastic setting fits more trials into the same timing time
        each, each_again = first.call_s / max(1, first.timed_trials), again.call_s / max(1, again.timed_trials)
        return each_again * ONCE <= each and again.seconds * ONCE <= first.seconds
    return again.seconds * ONCE <= first.seconds


def with_once(est: Estimate | None, seen: Estimate | None) -> Estimate | None:
    """``est`` with at least the cost paid once that an earlier timing of the same study saw (``seen``): the earlier timing
    filled the cache the settings share, so a later one (fewer runs, a faster simulation) finds it warm and sees no such
    cost, while the real run, on a cache of its own, pays it again."""
    if est is None or seen is None or seen.once_s <= est.once_s:
        return est
    extra = seen.once_s - est.once_s
    return _replace(est, seconds=est.seconds + extra * est.slowdown, work_seconds=est.work_seconds + extra,
                               once_s=seen.once_s, once_axes=list(seen.once_axes))


def _once_cost(grid: dict[str, list[Any]], probes: list[Probe], base: Probe, axes: list[tuple[str, list[Any]]],
               staged: bool) -> tuple[float, list[str]]:
    """What the study pays once rather than at every setting, and the settings whose every new value pays it.

    The base was run twice; what its first run took beyond its second is what a new value pays once. A setting whose other
    values, timed after the base, also took far longer the first time is one whose every new value computes something new:
    the cost is paid once per value of it, read between the timed values in proportion, and per combination of values when
    several are such settings (the larger count: their caches may be kept per combination). When no setting is, it is paid
    once for the whole study."""
    paid = base.once_s
    if paid <= 0:
        return 0.0, []
    per_axis: dict[int, list[float]] = {}
    for k, (name, values) in enumerate(axes):
        timed = [p for p in probes if p.axis == name and p.index is not None]
        if any(p.once_s > 0 for p in timed):
            known = {base_indexes(grid)[name]: 1.0}
            for p in timed:
                known[int(p.index)] = max(p.once_s / paid, 1e-6)  # type: ignore[arg-type]
            per_axis[k] = _interpolated(known, len(values))
    if not per_axis:
        return paid, []
    names = [axes[k][0] for k in sorted(per_axis)]
    total = math.prod(sum(v) for v in per_axis.values())
    if staged:
        # only the combinations the sub-studies have, each paid once however many settings share it
        seen: set[tuple[int, ...]] = set()
        listed = 0.0
        for count, picked in enumerate(_search.iter_grid_indexes(grid)):
            if count >= ENUM_LIMIT:
                listed = total
                break
            key = tuple(picked[k] for k in sorted(per_axis))
            if key not in seen:
                seen.add(key)
                listed += math.prod(per_axis[k][picked[k]] for k in sorted(per_axis))
        total = listed
    return paid * total, names


def setting_cost(grid: dict[str, list[Any]], probes: list[Probe]) -> Any:
    """``cost(cell)``: what one setting is expected to take, from the timed settings (each setting's value read in
    proportion between the timed ones, as :func:`estimate` reads them), for running the costliest first; ``None`` when the
    base was not timed."""
    base = next((p for p in probes if p.axis is None), None)
    if base is None or base.seconds <= 0:
        return None
    by_axis: dict[str, dict[str, float]] = {}
    at_base = base_indexes(grid)
    for name, values in axes_of(grid):
        known = {at_base[name]: 1.0}
        for p in probes:
            if p.axis == name and p.index is not None:
                known[p.index] = p.seconds / base.seconds
        by_axis[name] = {_tr.cell_key({name: v}): r for v, r in zip(values, _interpolated(known, len(values)))}

    def cost(cell: dict[str, Any]) -> float:
        return base.seconds * math.prod(by_axis.get(k, {}).get(_tr.cell_key({k: v}), 1.0) for k, v in cell.items())

    return cost


def spreads_of(probes: list[Probe]) -> dict[str, float]:
    """The largest spread of each metric over the timed settings (the most cautious reading of the pilot trials)."""
    out: dict[str, float] = {}
    for p in probes:
        for name, sd in p.spread.items():
            out[name] = max(out.get(name, 0.0), sd)
    return out


def room(est: Estimate, limit_s: float) -> tuple[float, float]:
    """What the time allowed leaves, with FI's margin, in seconds of a setting run on its own: for all the settings together,
    and for one setting. The settings share the time between those running at once, but the runs of one setting are made one
    after another, so a study with room for all its work still does not fit when one setting is longer than the run
    (:func:`estimate` takes the larger of the two)."""
    one = limit_s / SAFETY / max(1.0, est.slowdown)
    return max(0.0, (one - est.once_s) * est.at_once) + est.once_s, one


def one_setting_decides(est: Estimate) -> bool:
    """Whether the study takes as long as it does because of its longest setting alone (:func:`room`): fewer settings would
    then not make it shorter."""
    shared = (est.work_seconds - est.once_s) * est.slowdown / max(1, est.at_once) + est.once_s * est.slowdown
    return est.at_once > 1 and est.seconds > shared * (1 + 1e-9)


def fits(est: Estimate, limit_s: float) -> bool:
    return est.seconds * SAFETY <= limit_s


def one_fits(seconds: float | None, limit_s: float) -> bool:
    """Whether one setting (or one design of a search), at ``seconds`` with FI's margin, fits the time allowed. A study too
    long to finish is run up to the limit when this holds for the cheapest setting FI timed; when it does not, not even
    one setting could finish, and the quest stops. ``None`` or zero (nothing was timed) is not a reason to stop."""
    return not seconds or seconds * SAFETY <= limit_s


def cheapest_setting_s(probes: list[Probe] | None) -> float | None:
    """What the cheapest timed setting takes, with what the first setting pays once added, or ``None`` when none was
    timed: the least a study's first result costs."""
    timed = [p for p in probes or [] if p.seconds > 0]
    if not timed:
        return None
    return min(p.seconds for p in timed) + max(p.once_s for p in timed)


def known_too_long(est: Estimate, limit_s: float, *, timed_again: bool = False) -> bool:
    """Whether the study cannot fit: the padded total is over the limit, and when it is only a lower bound it is over
    already. A lower bound that is under the limit says nothing. ``timed_again``: the smaller run FI chose (with the
    margin) timed a second time; it is over only when it is over the limit without the margin, since the margin was spent
    choosing it and a second timing of the same run differs by about as much."""
    return est.seconds * (1.0 if timed_again else SAFETY) > limit_s


#: The first setting took at least this long to time: the others are timed several at a time (:func:`measure`).
SLOW_FIRST_S = 60.0
#: At most this many settings are timed at the same time.
TIMED_BESIDE = 6


async def measure(
    executor: Any, python: Path | str, quest_root: Path, module: Path | str, grid: dict[str, list[Any]], *, runs: int,
    deterministic: bool, limit_s: float, budget_s: float, env: dict[str, str] | None = None,
    thresholds: dict[str, Any] | None = None, cached: dict[str, Probe] | None = None,
    in_each_run: dict[str, list[Any]] | None = None, keep: Callable[[Probe], None] | None = None, at_once: int = 1,
) -> tuple[list[Probe] | None, str]:
    """Time the settings of :func:`probe_cells`. ``(probes, "")``, or ``(None, why)`` when the simulation could not be timed
    (it failed, or could not be loaded: the real run's repair is what handles that). ``budget_s`` is the most time all the
    timing together may take; the settings not reached are left out (the estimate then says it is not complete).
    ``cached``: settings already timed on this grid (by their key), not timed again. ``keep`` is given each setting as soon as
    it is timed. ``in_each_run``: the values each run
    goes through together; a timed run is given all of them, as the study gives them, so one run's time is one trial's.
    ``at_once``: how many settings the study runs at the same time. When the first setting took :data:`SLOW_FIRST_S` or more
    the others are timed that many (at most :data:`TIMED_BESIDE`) at a time, beside the first one again when it finished, and
    their times are brought back to what they take alone by what it took there (:func:`_alone`): one study of slow settings
    timed nine of them one after another for two hours."""
    quest_root = Path(quest_root)
    total_trials = trial_count(grid, runs, deterministic)
    allowance = max(60.0, 3.0 * limit_s / max(1, total_trials))
    started = time.monotonic()
    probes: list[Probe] = []
    # Whether the settings share what they compute (a cache): the base is run a second time to find out, and then every
    # timed setting that took far longer than the base's second time is run again too, so its cost is split into what a
    # new value pays once and what each setting pays. ``None`` until the base was timed.
    shares: list[bool | None] = [None]

    def runs_at(cell: dict[str, Any]) -> int:
        """The runs the study gives this setting (a part of it can give its settings fewer)."""
        return _search.runs_of(grid, cell, runs)

    def key_of(cell: dict[str, Any]) -> str:
        return probe_key(cell, runs, grid)

    async def time_cell(axis: str | None, index: int | None, cell: dict[str, Any], *,
                        longer_now: bool = True) -> tuple[bool, str]:
        """Time one setting into ``probes``; ``(False, why)`` when the simulation could not be timed."""
        key = key_of(cell)
        # a setting two parts share, or the base again, is timed once
        hit = next((p for p in probes if key_of(p.cell) == key), None) or (cached or {}).get(key) or beside.get(key)
        if hit is not None:
            probes.append(Probe(axis, index, cell, hit.seconds, hit.at_least, dict(hit.spread), [dict(t) for t in hit.trials],
                                hit.fixed_s, hit.per_trial_s, hit.timed_trials, hit.call_s, hit.first_s, given_s=hit.given_s))
            if axis is None:
                shares[0] = hit.first_s is not None
            return True, ""
        left = budget_s - (time.monotonic() - started)
        if probes and left < 5:
            return True, "budget"
        timeout = int(max(5, min(allowance, max(left, 60.0) if not probes else left)))
        probe, why = await _time_one(executor, python, quest_root, module, cell, runs=runs_at(cell), deterministic=deterministic,
                                     timeout_s=timeout, env=env, thresholds=thresholds, in_each_run=in_each_run)
        if probe is None:
            return False, f"at {_tr.cell_key(cell) or 'its only setting'}: {why}"
        left = budget_s - (time.monotonic() - started)
        longer = int(min(max(allowance, limit_s / 20.0), left))
        if probe.at_least and longer_now and longer > timeout:
            # A setting ran past its share of the time allowed: a lower bound says nothing of what it costs, and its first
            # run may pay what later settings reuse, so it is given up to a twentieth of the time allowed (within the time
            # for timing) before the study is sized on a lower bound.
            again, why = await _time_one(executor, python, quest_root, module, cell, runs=runs_at(cell), deterministic=deterministic,
                                         timeout_s=longer, env=env, thresholds=thresholds, in_each_run=in_each_run)
            if again is None:
                return False, f"at {_tr.cell_key(cell) or 'its only setting'}: {why}"
            probe, timeout = again, longer
        if not probe.at_least and (axis is None or (shares[0] and probes and probe.seconds >= ONCE * probes[0].seconds)):
            left = budget_s - (time.monotonic() - started)
            again = None
            if left >= 5:
                again, _why = await _time_one(executor, python, quest_root, module, cell, runs=runs_at(cell),
                                              deterministic=deterministic, timeout_s=int(max(5, min(timeout, left))),
                                              env=env, thresholds=thresholds, in_each_run=in_each_run)
            if again is not None and not again.at_least and _reused(probe, again):
                again.first_s, again.spread, again.trials = probe.seconds, probe.spread, probe.trials
                probe = again
            if axis is None:
                shares[0] = probe.first_s is not None
        probe.axis, probe.index = axis, index
        probes.append(probe)
        if keep is not None:
            keep(probe)
        return True, ""

    cells = probe_cells(grid)
    # A study of separate parts: one setting of every part is timed right after the base, before the time for timing runs out.
    parts = [(PART, k, cell) for k, (_name, cell) in enumerate(_search.part_cells(grid))]
    sizes = [size for _name, size in _search.sub_study_sizes(grid)]
    # The part's costliest-looking setting is timed too (after every part's middle one): a part whose middle setting is cheap
    # but whose large settings are not was costed at the cheap one, and the study's estimate missed hours.
    big = [(PART, k, cell) for k, (_name, cell) in enumerate(_search.costly_part_cells(grid))
           if cell != parts[k][2]]
    big += [(PART, k, cell) for k, cell in part_end_cells(grid, [c for _a, _k, c in cells + parts + big])]
    # One setting that only this part has: the ones above can all be settings it shares with a dearer part (:func:`estimate`).
    # Timed last: without it the part is costed at its dearest timed setting.
    last: list[tuple[str | None, int | None, dict[str, Any]]] = []
    if parts and cell_count(grid) <= ENUM_LIMIT:
        given = [c for _a, _k, c in cells + parts + big]
        last = [(PART, k, cell) for k, cell in _search.own_costly_cells(grid, given)]
    each = 1 if deterministic else max(1, int(runs))
    beside: dict[str, Probe] = {}  # the settings timed several at a time, by their key

    async def several(todo: list[dict[str, Any]]) -> None:
        """Time ``todo`` several at a time into ``beside``."""
        base = probes[0]
        n = _execution.at_once_for_memory(min(int(at_once), TIMED_BESIDE), base.peak_mb)
        finished = not base.at_least
        left_cells = [c for k, c in dict((key_of(c), c) for c in todo).items()
                      if k != key_of(base.cell) and k not in (cached or {})]
        if n < 2 or len(left_cells) < 2 or shares[0]:
            return  # (settings that reuse what the first computed are timed one by one: each is run twice to split its cost)
        room = n - 1 if finished else n
        while left_cells:
            now, left_cells = left_cells[:max(1, room)], left_cells[max(1, room):]
            left = budget_s - (time.monotonic() - started)
            if left < 5:
                return
            timeout = int(min(max(allowance, limit_s / 20.0), left))
            run = ([base.cell] if finished else []) + now
            env_n = _execution.threads_beside(env, len(run), _execution.quest_cores(executor))
            got = await asyncio.gather(*(
                _time_one(executor, python, quest_root, module, c, runs=runs_at(c), deterministic=deterministic, timeout_s=timeout,
                          env=env_n, thresholds=thresholds, in_each_run=in_each_run, name=f"beside{i}") for i, c in enumerate(run)))
            first = got[0][0] if finished else None
            for p, _why in got[1:] if finished else got:
                if p is None:
                    continue  # it failed beside the others: timed alone below, which says whether the simulation fails at it
                beside[key_of(p.cell)] = p = _alone(p, base, first)
                if keep is not None:
                    keep(p)

    for axis, index, cell in cells[:1] + parts + big + cells[1:] + last:
        if len(probes) == 1 and int(at_once) > 1:
            took = (probes[0].given_s if probes[0].at_least else probes[0].call_s) or 0.0
            if max(took, time.monotonic() - started) >= SLOW_FIRST_S:
                await several([c for _a, _k, c in parts + big + cells[1:] + last])
        ok, why = await time_cell(axis, index, cell, longer_now=axis != PART)
        if not ok:
            return None, why
        if why == "budget":
            return probes, ""
        if probes[-1].at_least and axis is None and not parts:
            return probes, ""  # the base alone is already past what the study allows: nothing more to learn by timing the rest
    # A part's setting that ran past the allowance is given more time only now, the largest part first: every other setting has
    # been timed, so one part that does not finish says nothing of what the others cost.
    slow = sorted((k for k, p in enumerate(probes) if p.axis == PART and p.at_least), key=lambda k: -sizes[probes[k].index or 0])
    for n, k in enumerate(slow):
        p = probes[k]
        share = math.ceil(limit_s / max(1, sizes[p.index or 0] * min(each, runs_at(p.cell)))) + 1  # past it, the part alone is over the limit
        longer = int(min(max(share, limit_s / 20.0), (budget_s - (time.monotonic() - started)) / (len(slow) - n)))
        if longer <= allowance or ((p.given_s or 0.0) > allowance and longer <= 1.1 * (p.given_s or 0.0)):
            continue  # (the second: it was given its longer time before the study was stopped and went on)
        again, why = await _time_one(executor, python, quest_root, module, p.cell, runs=runs_at(p.cell), deterministic=deterministic,
                                     timeout_s=longer, env=env, thresholds=thresholds, in_each_run=in_each_run)
        if again is None:
            return None, f"at {_tr.cell_key(p.cell) or 'its only setting'}: {why}"
        if again.seconds > p.seconds or not again.at_least:
            again.axis, again.index = p.axis, p.index
            probes[k] = again
        else:
            p.given_s = again.given_s
        if keep is not None:
            keep(probes[k])
    # Settings that are each costly may not multiply: the most expensive setting (all costly ends together) is timed itself.
    costly = costly_ends(grid, probes)
    corner = corner_cell(grid, costly)
    if sum(corner[name] == values[costly[name]] for name, values in axes_of(grid) if name in costly) >= 2:
        ok, why = await time_cell(CORNER, None, corner)
        if not ok:
            return None, why
    return probes, ""


def _alone(p: Probe, base: Probe, first: Probe | None) -> Probe:
    """``p``, timed beside other settings, at what it takes alone: its times by what the first setting (``base``) takes alone
    over what it took beside them (``first``), when that finished in both. Otherwise as it was timed: the study runs its
    settings beside each other too."""
    if first is None or first.at_least or first.seconds <= base.seconds:
        return p
    share = base.seconds / first.seconds
    for name in ("seconds", "fixed_s", "per_trial_s", "call_s"):
        if getattr(p, name) is not None:
            setattr(p, name, getattr(p, name) * share)
    return p


async def _time_one(
    executor: Any, python: Path | str, quest_root: Path, module: Path | str, cell: dict[str, Any], *, runs: int,
    deterministic: bool, timeout_s: int, env: dict[str, str] | None, thresholds: dict[str, Any] | None,
    in_each_run: dict[str, list[Any]] | None = None, name: str = "pilot", kind: str = "scan", only_run: int | None = None,
    seed_key: str | None = None, fixed_trials: int | None = None, first_trial: int = 0,
) -> tuple[Probe | None, str]:
    """Time one setting as FI calls it (``kind``: what the call is told it is, ``FI_CELL_KIND``: ``"scan"`` for a row of
    the study, ``"search"`` for a design a search evaluates; a code that does more for one than for the other is timed
    at what the run will ask of it). ``only_run``: time that one run of the setting alone (its number, from 0).
    ``seed_key``: the trials' seeds come from this key instead of the setting's own, so two settings given the same one run
    trial ``t`` on the same seed. ``fixed_trials`` (a stochastic setting): run exactly that many trials, all of which must
    finish, and keep every one's values in the probe (the timing's own rule stops early and keeps two); from trial number
    ``first_trial`` on, for more trials of a setting that ran some."""
    work = quest_root / ".fi" / "trials"
    work.mkdir(parents=True, exist_ok=True)
    harness = quest_root / _tr.HARNESS_PATH
    # Written only when it is not already FI's: a run started beside this one may be reading it now.
    try:
        same = harness.read_text(encoding="utf-8") == _tr.HARNESS_SOURCE
    except (OSError, ValueError):  # missing, unreadable, or not text: written again
        same = False
    if not same:
        harness.write_text(_tr.HARNESS_SOURCE, encoding="utf-8")
    spec, out = work / f"{name}.json", work / f"{name}.out.jsonl"
    out.unlink(missing_ok=True)
    key = _tr.cell_key(cell)
    # A stochastic setting: its first trial, then more until the later ones have taken TIMING_LATER_S (at most
    # TIMING_TRIALS, never more than the setting's runs), so what one run costs is measured, not read off one short trial.
    exact = fixed_trials is not None and not deterministic
    n = (1 if deterministic or only_run is not None else max(1, int(fixed_trials)) if fixed_trials is not None
         else min(max(1, int(runs)), TIMING_TRIALS))
    seeds_from = key if seed_key is None else seed_key
    trials = [{"trial": t, "seed": None if deterministic else _tr.trial_seed(0, seeds_from, t)}
              for t in (range(first_trial, first_trial + n) if only_run is None else [int(only_run)])]
    nonce = f"pilot{time.time_ns()}"
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    spec.write_text(json.dumps({"module": str(module).replace("\\", "/"), "entry": "run_cell" if deterministic else "run_trial",
                                "cell": {**cell, **inside}, "kind": kind, "levels": _in_run.levels_json(_in_run.level_cells(inside)), "trials": trials,
                                "nonce": nonce, "thresholds": dict(thresholds or {}),
                                **({"stop_after_s": TIMING_LATER_S} if n > 1 and not exact else {})},
                               default=str), encoding="utf-8")
    t0 = time.monotonic()
    cmd = [str(python), _tr.HARNESS_PATH.as_posix(), spec.relative_to(quest_root).as_posix(),
           out.relative_to(quest_root).as_posix()]
    if isinstance(executor, _outside.OutsideExecutor):
        # A run from its own copy: the copy's executor keeps what came back and cleans up after a stopped run itself,
        # with its rules for runs beside each other; a cleanup of the quest folder around it could take another's file.
        result = await executor.execute(cmd, cwd=quest_root, timeout_s=timeout_s, env=env)
    else:
        result = await _outside.execute_keeping_only_finished(executor, cmd, cwd=quest_root, timeout_s=timeout_s, env=env)
    wall = time.monotonic() - t0
    try:
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        rows = []
    for name in (spec, out):
        name.unlink(missing_ok=True)
    rows = [r for r in rows if isinstance(r, dict) and r.get("nonce") == nonce]
    loaded = next((r for r in rows if r.get("load_error")), None)
    if loaded is not None:
        return None, f"the simulation could not be loaded ({loaded['load_error']})"
    done = sorted((r for r in rows if r.get("status") == "ok"), key=lambda r: int(r.get("trial") or 0))
    failures = [r for r in rows if r.get("status") == "failed"]
    # One trial, or for a stochastic setting at least two (the harness stops once the later ones took TIMING_LATER_S).
    wanted = n if exact else min(n, 2)
    # A trial that fails now and then is judged as the full run judges it (core/trial_checks.py: more than half failing at
    # a setting is a fault): the timing does not hold the simulation to a stricter rule than the run does. A setting where
    # too few trials finish to time it, or more than that share failed, is a setting the simulation fails at.
    if failures and (len(done) < wanted or len(failures) > _checks.FAULT_FRACTION * (len(done) + len(failures))):
        failed = failures[0]
        where = _tr.last_frame(str(failed.get("traceback") or ""), quest_root)
        return None, f"a trial failed: {failed.get('reason') or 'no reason given'}" + (f" (at {where})" if where else "")
    if getattr(result, "timed_out", False) and len(done) < wanted:
        # Past its allowance with `len(done)` trials in: the next one costs at least what is left of the allowance.
        per_trial = timeout_s / (len(done) + 1)
        seconds = per_trial * (1 if deterministic else max(1, int(runs)))
        return Probe(None, None, cell, seconds, at_least=True, timed_trials=len(done),
                     peak_mb=getattr(result, "peak_mb", None), given_s=float(timeout_s)), ""
    if len(done) < wanted:
        return None, f"the trial did not report (exit code {getattr(result, 'returncode', '?')})"
    durations = [float(r.get("duration_s") or 0.0) for r in done]
    overhead = max(0.0, wall - sum(durations))  # the process, the loading and the harness
    if n > 1 and len(done) >= 1 and _skeleton.gives_batch(module):
        # The setting's trials were answered by one call (``trial_batch``), which the harness timed as the first trial's: its
        # time is the n trials', so one run costs the share of it, and the process and the loading are the rest.
        per_trial = sum(durations) / n
        fixed = overhead
        seconds = fixed + int(runs) * per_trial
    elif len(done) == 1:
        seconds, fixed, per_trial = wall, (wall if deterministic else None), (0.0 if deterministic else None)
    else:
        # The process, the loading and the first call once; every later run costs what the later timed ones did on average,
        # from one trial's start to the next (the call and the harness writing its result), when the harness says when.
        starts = [r.get("at_s") for r in done]
        if len(done) >= 3 and all(isinstance(s, (int, float)) and not isinstance(s, bool) for s in starts):
            per_trial = max(0.0, (float(starts[-1]) - float(starts[1])) / (len(done) - 2))
        else:
            per_trial = sum(durations[1:]) / (len(durations) - 1)
        # never negative: later trials slower than the start and the first call would under-cost a small run
        fixed = max(0.0, overhead + durations[0] - per_trial)
        seconds = fixed + int(runs) * per_trial
    spread: dict[str, float] = {}
    if len(done) >= 2:
        # a number per value spreads as the widest of its values does: the precision is wanted at every one of them
        values: dict[str, dict[Any, list[float]]] = {}
        for r in done:
            for k, name, v in _in_run.flat("", dict(r.get("values") or {})):
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                    values.setdefault(str(name), {}).setdefault(k, []).append(float(v))
        for name, by_value in values.items():
            for xs in by_value.values():
                if len(xs) >= 2:
                    spread[name] = max(spread.get(name, 0.0), statistics.stdev(xs))  # the sample standard deviation
    # The allowance ran out with some trials in (at least the two needed to time it) but not all asked for: what is
    # extrapolated from them is what the run costs at the least, not a measurement of the whole.
    cut_short = bool(getattr(result, "timed_out", False)) and len(done) < n
    return Probe(None, None, cell, max(seconds, 1e-6), at_least=cut_short, spread=spread,
                 trials=[dict(r.get("values") or {}) for r in (done if exact else done[:2])], fixed_s=fixed, per_trial_s=per_trial,
                 timed_trials=len(done), call_s=sum(durations), peak_mb=getattr(result, "peak_mb", None), given_s=float(timeout_s)), ""


#: A setting's last run that takes less than this share of its first ones does less work than they do.
LATE_SHARE = 1.0 / 3.0
#: Fewer dear first runs than this may be chance, not something the simulation does in its first runs only.
DEAR_RUNS = 4


def runs_alone_too_long(grid: dict[str, list[Any]], runs: int, deterministic: bool, probes: list[Probe], limit_s: float, *,
                        at_once: int = 1, slowdown: float = 1.0) -> bool:
    """Whether the study's runs take longer than ``limit_s`` and half again (:data:`SAFETY`, here for an estimate that may be
    too high) with every setting's start left out. Settings that
    share a process save the starts and nothing else, so trying it (it runs every setting) cannot make such a study fit.
    ``False`` when a timed setting's start and runs were not measured apart."""
    bare = []
    for p in probes:
        if p.per_trial_s is None or p.fixed_s is None:
            return False
        seconds = max(max(1, int(_search.runs_of(grid, p.cell, runs))) * p.per_trial_s, 1e-6)
        bare.append(Probe(p.axis, p.index, dict(p.cell), seconds, p.at_least, fixed_s=0.0, per_trial_s=p.per_trial_s))
    est = estimate(grid, runs, deterministic, bare, at_once=at_once, slowdown=slowdown)
    return est is not None and est.seconds > limit_s * SAFETY


async def later_runs(
    executor: Any, python: Path | str, quest_root: Path, module: Path | str, probes: list[Probe], *, runs: int,
    budget_s: float, env: dict[str, str] | None = None, thresholds: dict[str, Any] | None = None,
    in_each_run: dict[str, list[Any]] | None = None, grid: Any = None,
) -> tuple[list[Probe], int | None]:
    """``(the timings with what every run of a setting costs, how many of the first runs are the dear ones)``.

    A setting is timed on its first runs, and its cost was those times all of its runs. A simulation may do more in its
    first runs than in the rest (a sweep the plan asks for in ten of three hundred runs): the study was then costed at up to
    thirty times what it takes. So the last run of each timed setting is timed too, the dearest setting first; where it takes
    less than :data:`LATE_SHARE` of the first ones, FI finds how many runs are dear by timing runs in between (one that has
    not finished in a few times the last run's time is a dear one), once for the study. Fewer than :data:`DEAR_RUNS` dear ones
    say nothing of a rule (a run's time can differ by its random numbers, and the first pays what later ones reuse): a run is
    then costed at the mean of all the runs timed. A setting of a part of ``grid`` with fewer runs of its own is costed for
    those. ``None``: every run costs the same, the few dear ones may be chance, or it
    could not be measured in ``budget_s``."""
    started = time.monotonic()
    out = list(probes)
    dear: int | None = None

    def left() -> float:
        return budget_s - (time.monotonic() - started)

    async def one(cell: dict[str, Any], run: int, timeout_s: float) -> Probe | None:
        got, _why = await _time_one(executor, python, quest_root, module, cell, runs=runs, deterministic=False,
                                    timeout_s=int(max(5, timeout_s)), env=env, thresholds=thresholds, in_each_run=in_each_run,
                                    only_run=run)
        return got

    done: dict[str, Probe] = {}
    most = int(runs)
    for k in sorted(range(len(out)), key=lambda k: -out[k].seconds):
        p = out[k]
        runs = int(_search.runs_of(grid, p.cell, most))
        first = p.per_trial_s if p.per_trial_s is not None else p.seconds / max(1, int(runs))
        key = _tr.cell_key(p.cell)
        if key in done:
            q = done[key]
            out[k] = Probe(p.axis, p.index, p.cell, q.seconds, q.at_least, dict(p.spread), [dict(t) for t in p.trials],
                           q.fixed_s, q.per_trial_s, p.timed_trials, p.call_s, p.first_s, p.peak_mb)
            continue
        if int(runs) <= max(2, p.timed_trials) or first < TIMING_LATER_S or left() < 5:
            continue
        # Past this it is no cheaper than the first ones, which is all that is asked (of first runs that did not finish only
        # the least they cost is known, so the last one gets all of that): no use in waiting for its end.
        enough = (first if p.at_least else LATE_SHARE * first) + max(30.0, p.fixed_s or 0.0)  # (its start is not the run)
        allowed = min(left(), enough)
        last = await one(p.cell, int(runs) - 1, allowed)
        if last is None or last.at_least or last.call_s is None or last.call_s >= LATE_SHARE * first:
            if dear is None and runs == most and last is not None and (not last.at_least or allowed >= enough):
                return out, None  # the dearest setting's runs all cost the same: so do the others'
            continue
        cheap = [last.call_s]  # this setting's own: another setting's runs say nothing of what its runs cost
        if dear is None:
            # Runs 0 and 1 were timed as dear, the last one is not: doubled until one is cheap, then halved in between.
            quick = 3 * last.seconds + 5  # the whole process of the last run, its start included
            low, high, step = min(1, int(runs) - 2), int(runs) - 1, 2
            while high - low > 1 and left() >= 5:
                at = min(low + step, high - 1) if high == int(runs) - 1 else (low + high) // 2
                mid = await one(p.cell, at, min(quick, left()))
                if mid is None:
                    return out, None
                if mid.at_least or (mid.call_s or 0.0) >= LATE_SHARE * first:
                    low, step = at, step * 2
                else:
                    high = at
                    cheap.append(mid.call_s or 0.0)
            dear = high  # when the time ran out in between, every run not shown cheap counts as dear
        start = max(0.0, last.seconds - last.call_s)
        if dear < DEAR_RUNS or dear >= runs:  # (the second: found at a setting with more runs than this one has)
            some = min(dear, runs - len(cheap))
            mean = (some * first + sum(cheap)) / (some + len(cheap))
            done[key] = out[k] = Probe(p.axis, p.index, p.cell, start + int(runs) * mean, p.at_least, dict(p.spread),
                                       [dict(t) for t in p.trials], start, mean, p.timed_trials, p.call_s, p.first_s, p.peak_mb)
            continue
        fixed = start + dear * max(0.0, first - last.call_s)
        done[key] = out[k] = Probe(p.axis, p.index, p.cell, fixed + int(runs) * last.call_s, p.at_least, dict(p.spread),
                                   [dict(t) for t in p.trials], fixed, last.call_s, p.timed_trials, p.call_s, p.first_s, p.peak_mb)
    return out, dear if dear is None or dear >= DEAR_RUNS else None


async def slowdown_at_once(
    executor: Any, python: Path | str, quest_root: Path, module: Path | str, cell: dict[str, Any], *, at_once: int,
    runs: int, deterministic: bool, timeout_s: int, env: dict[str, str] | None, thresholds: dict[str, Any] | None,
    in_each_run: dict[str, list[Any]] | None = None,
) -> tuple[float | None, str]:
    """How many times longer ``cell`` takes when ``at_once`` copies of it run at the same time than when it runs alone, both
    timed now, one after the other (so a cache an earlier timing filled serves both): what running the study's settings at
    once costs each of them on this machine. ``(None, why)`` when a timing did not finish or failed."""
    kw: dict[str, Any] = dict(runs=runs, deterministic=deterministic, env=env, thresholds=thresholds,
                              in_each_run=in_each_run)
    t0 = time.monotonic()
    alone, why = await _time_one(executor, python, quest_root, module, cell, timeout_s=timeout_s, name="alone", **kw)
    took = time.monotonic() - t0  # what the timing itself took (it times a few trials, not the whole setting)
    if alone is None or alone.at_least or alone.seconds <= 0:
        return None, why or "the setting did not finish alone in the time for timing"
    allowance = int(max(10, math.ceil(2 * took * max(1, int(at_once))) + 10))  # twice as slow as one after another
    # Beside the others each process gets its share of the cores, as the study's settings do when they run at once.
    kw["env"] = _execution.threads_beside(env, int(at_once), _execution.quest_cores(executor))
    together = await asyncio.gather(*(
        _time_one(executor, python, quest_root, module, cell, timeout_s=allowance, name=f"at_once{i}", **kw)
        for i in range(max(1, int(at_once)))))
    if any(p is None or p.at_least for p, _w in together):
        return None, next((w for p, w in together if w), "") or "a setting did not finish beside the others"
    mean = sum(p.seconds for p, _w in together if p is not None) / len(together)
    return max(1.0, mean / alone.seconds), ""


# ---- the correctness pilot -----------------------------------------------------------------------------------------------

#: Settings that take at most this many values are tried in every combination before a metric is called undefined.
SMALL_AXIS = 3
#: The most settings tried for that (one trial each); beyond it nothing is claimed about a metric that looks undefined.
CONFIRM_MAX = 40
#: A metric is called constant only when it was returned in at least this many pilot trials, at this many different settings.
MIN_CONSTANT_TRIALS = 6
MIN_CONSTANT_SETTINGS = 3
#: A proportion is called stuck at a bound only when it was returned in at least this many pilot trials at this many settings.
MIN_STUCK_TRIALS = 4
MIN_STUCK_SETTINGS = 2
PILOT_RECORD = Path(".fi") / "pilot_check.json"
#: The version of what the pilot record holds; a record of another version is read again, never reused.
PILOT_SCHEMA = 2


@dataclass
class PilotProblem:
    """What the pilot found wrong with one metric (or with the whole output), in plain words."""

    metric: str
    kind: str  # "undefined" | "constant" | "flat"
    says: str


@dataclass
class Pilot:
    """What the pilot trials showed: how many trials at how many settings, the metrics read, and what was wrong."""

    trials: int = 0
    settings: int = 0
    checked: list[str] = field(default_factory=list)
    problems: list[PilotProblem] = field(default_factory=list)
    #: Metrics that looked undefined but whose subsets could not all be tried: nothing is claimed about them.
    unsure: list[str] = field(default_factory=list)
    #: The metrics read that were a number in at least one pilot trial (the results the study can still give).
    with_values: list[str] = field(default_factory=list)


def headline_metrics(protocol: dict[str, Any] | None) -> set[str]:
    """The plan's main quantity, from the frozen protocol's own record: ``precision.metric`` (a name, or a list of names; a
    list of precision entries is read the same way). Empty when the protocol names none."""
    if not isinstance(protocol, dict):
        return set()
    precision = protocol.get("precision")
    entries = precision if isinstance(precision, list) else [precision]
    out: set[str] = set()
    for entry in entries:
        named = entry.get("metric") if isinstance(entry, dict) else None
        for n in (named if isinstance(named, (list, tuple)) else [named]):
            if isinstance(n, str) and n.strip():
                out.add(n.strip())
    return out


def left_out_metrics(pilot: Pilot, headline: Iterable[str] = ()) -> list[str]:
    """The metrics to leave out once the repairs have ended: when every finding of the pilot is a metric that is never a
    number (at any setting FI tried, the cell cover of :func:`pilot` included) and at least one other metric of the protocol
    was a number in the pilot, those metrics are left out and the study runs for the rest. Any other finding beside them, no
    metric with a value, or a metric that is the plan's main quantity (``headline``: :func:`headline_metrics`) gives none:
    the study stops as before."""
    if not pilot.problems or not pilot.with_values:
        return []
    if any(p.kind != "undefined" or not p.metric for p in pilot.problems):
        return []
    # The same reading of "the main quantity" as the code review's (core/code_review.py: a metric is the main one when its
    # name, in any case, is the plan's precision metric or contains it, as a per-trial or prefixed name does).
    heads = {h.strip().lower() for h in headline if isinstance(h, str) and h.strip()}
    if any(m == h or h in m for m in (p.metric.lower() for p in pilot.problems) for h in heads):
        return []
    return [p.metric for p in pilot.problems]


def left_out_sentence(name: str, settings: int) -> str:
    """The plain reason the paper and the quality report give for a result that was not obtained (:func:`left_out_metrics`)."""
    return (f"`{name}` was not obtained: it was not a number at any of the {settings} settings FI tried, which include every "
            "value of every setting, and the repairs of the simulation did not give it a value; the paper reports no value, "
            "table cell, figure point or claim for it")


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def observations(probes: list[Probe],
                 in_each_run: dict[str, list[Any]] | None = None) -> list[tuple[dict[str, Any], dict[str, float]]]:
    """Every pilot trial as ``(its setting, what it returned)``. A run that compared values inside it is its setting's
    numbers per run, and one observation per value with that value's numbers (its setting names the value too, read from
    ``in_each_run``, what the plan has each run compare, before the key's own text)."""
    out: list[tuple[dict[str, Any], dict[str, float]]] = []
    levels = _in_run.level_cells(in_each_run)
    for p in probes:
        for t in p.trials:
            per_run, per_level = _in_run.split(t)
            if per_run or not per_level:  # a run that gives numbers per value only has nothing per run
                out.append((dict(p.cell), dict(per_run)))
            for lk, named in per_level.items():
                out.append(({**p.cell, **_in_run.parse_level_key(lk, levels)}, dict(named)))
    return out


def _settings_text(obs: list[tuple[dict[str, Any], dict[str, float]]], limit: int = 6) -> str:
    seen: list[str] = []
    for cell, _v in obs:
        key = ", ".join(f"{k} = {v}" for k, v in cell.items())
        if key not in seen:
            seen.append(key)
    shown = "; ".join(seen[:limit])
    return shown + (f"; and {len(seen) - limit} more" if len(seen) > limit else "")


def _setting_count(obs: list[tuple[dict[str, Any], dict[str, float]]], inside: Iterable[str] = ()) -> int:
    """How many settings the observations were made at; ``inside``: the names of what each run compares inside it, which
    are values of a run and not settings (left out of the count)."""
    skip = set(inside)
    return len({_tr.cell_key({k: v for k, v in c.items() if k not in skip}) for c, _v in obs})


def undefined_metrics(obs: list[tuple[dict[str, Any], dict[str, float]]], ids: list[str]) -> list[str]:
    """The metrics (of ``ids``) that the pilot trials returned and that were not a number in any of them."""
    out = []
    for name in ids:
        values = [v[name] for _c, v in obs if name in v]
        if values and not any(_finite(x) for x in values):
            out.append(name)
    return out


def confirm_cells(grid: dict[str, list[Any]], ran: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """``(settings still to try, whether that covers everything)``: every combination of the settings that take at most
    :data:`SMALL_AXIS` values and every value of every setting on its own (the others at the base value), without those
    already run. ``False`` when there are more than :data:`CONFIRM_MAX` of them: only the first are returned and the set is
    not whole."""
    axes = axes_of(grid)
    base = dict(probe_cells(grid)[0][2])
    small = [(n, v) for n, v in axes if 2 <= len(v) <= SMALL_AXIS]
    wanted: list[dict[str, Any]] = [
        {**base, **dict(zip((n for n, _v in small), values))} for values in itertools.product(*(v for _n, v in small))]
    for name, values in axes:
        wanted += [{**base, name: value} for value in values]
    done = {_tr.cell_key(c) for c in ran}
    todo: list[dict[str, Any]] = []
    for cell in wanted:
        key = _tr.cell_key(cell)
        if key not in done:
            done.add(key)
            todo.append(cell)
    return todo[:CONFIRM_MAX], len(todo) <= CONFIRM_MAX


def _say_undefined(name: str, obs: list[tuple[dict[str, Any], dict[str, float]]], tried_all: str) -> str:
    own = [(c, v) for c, v in obs if name in v]
    sample = sorted({repr(v[name]) for _c, v in own})[:3]
    return (f"the metric `{name}` was not a number in any of the {len(own)} pilot trials, at any of the {_setting_count(own)} "
            f"settings tried ({_settings_text(own)}){tried_all}. The values that came back: {', '.join(sample)}. A metric may be "
            "undefined at the settings it does not apply to, but it must have a value at the settings it does apply to")


def pilot_problems(obs: list[tuple[dict[str, Any], dict[str, float]]], kinds: dict[str, str], *,
                   exempt: set[str] | frozenset[str] = frozenset(), tried_all: str = "",
                   unsure: set[str] | frozenset[str] = frozenset(), axes: set[str] | frozenset[str] = frozenset(),
                   source: str | None = None, inside: Iterable[str] = (), stochastic: bool = False,
                   quest_root: Path | str | None = None, protocol: dict[str, Any] | None = None) -> Pilot:
    """What the pilot trials show. ``inside``: the names of what each run compares inside it (``protocol.in_each_run``), whose
    values are not settings. ``kinds``: the protocol's metrics (``{id: kind}``); only those the trials returned are read.
    ``tried_all``: a clause saying that every combination of the small settings was tried (when it was); ``unsure``: metrics
    that looked undefined but whose subsets were not all tried (nothing is claimed about them). ``exempt``: names the plan
    expects to stay put; with the ``protocol``, a result the trials show to be the value of the plan's own formula for it
    (:func:`core.reference_values.formula_values`) may stay put as well. ``source``: the text of the simulation, for the
    evidence a value that never changed needs (see the module's notes); without it only an undefined metric is a finding.
    Nothing here is a judgement about the science: a metric undefined everywhere, and, when the code shows it is built from no
    setting, one that never moves while others do and an output that is the same everywhere. ``stochastic``: the study runs ``run_trial`` once per trial (not ``run_cell``); then a
    ``run_trial`` that runs ``run_cell`` (FI's record of a call of it, :func:`core.trial_runner.trial_aggregates`) is a
    finding: every trial of the study would be the setting's whole mean, as long as a cell and with the statistics of a
    mean, whatever the pilot's few trials returned."""
    from . import flat_output as _flat
    from . import reference_values as _reference_values

    # As flat as its formula. Not for the whole output (``flat`` below): a simulation that returns only what the plan expects
    # and reads no setting measured nothing.
    still = set(exempt) | _reference_values.formula_values(
        protocol, [{"cell": c, "metrics": {n: [x] for n, x in v.items()}} for c, v in obs])
    pilot = Pilot(trials=len(obs), settings=_setting_count(obs, inside))
    if stochastic and source is not None and (why := _tr.trial_aggregates(source, quest_root)):
        pilot.problems.append(PilotProblem("", "aggregate", why))
    returned = sorted({n for _c, v in obs for n in v})
    pilot.checked = [n for n in kinds if n in returned]
    pilot.with_values = [n for n in pilot.checked if any(_finite(v[n]) for _c, v in obs if n in v)]
    if not obs:
        return pilot
    for name in undefined_metrics(obs, pilot.checked):
        if name in unsure:
            pilot.unsure.append(name)
            continue
        pilot.problems.append(PilotProblem(name, "undefined", _say_undefined(name, obs, tried_all)))
    ignoring = set(_flat.unused_outputs(source, pilot.checked) or []) if source is not None else set()
    moved = {n for n in returned
             if len({v[n] for _c, v in obs if n in v and _finite(v[n])}) > 1}
    varied_cells = {_tr.cell_key(c) for c, _v in obs}
    if len(obs) >= MIN_CONSTANT_TRIALS and len(varied_cells) >= MIN_CONSTANT_SETTINGS and moved:
        for name in pilot.checked:
            if (kinds.get(name) not in ("mean", "largest", "smallest") or name in still or name in axes or name in moved
                    or name not in ignoring):
                continue
            own = [v[name] for _c, v in obs if name in v]
            if len(own) >= MIN_CONSTANT_TRIALS and all(_finite(x) for x in own) and _flat._all_same([float(x) for x in own]):
                pilot.problems.append(PilotProblem(
                    name, "constant",
                    f"the metric `{name}` was exactly {float(own[0]):g} in all {len(own)} pilot trials, at "
                    f"{_setting_count([(c, v) for c, v in obs if name in v])} settings ({_settings_text(obs)}), although "
                    f"other results changed with the settings: a result that never responds to them is not computed from them"))
    stuck: list[tuple[str, float, list[tuple[dict[str, Any], dict[str, float]]]]] = []
    if len(varied_cells) >= 2:
        for name in pilot.checked:
            if kinds.get(name) != "proportion" or name in still or name in axes or name not in ignoring:
                continue
            own_obs = [(c, v) for c, v in obs if name in v]
            own = [v[name] for _c, v in own_obs]
            if (len(own) >= MIN_STUCK_TRIALS and _setting_count(own_obs) >= MIN_STUCK_SETTINGS
                    and all(_finite(x) for x in own) and (all(float(x) == 0.0 for x in own) or all(float(x) == 1.0 for x in own))):
                stuck.append((name, float(own[0]), own_obs))
    # Only proportions stuck at the SAME bound count together: one at 1 beside its complement at 0 (a success and a
    # failure fraction) is what a deterministic study gives, not a sign that the simulated object is degenerate.
    by_bound = {b: [t for t in stuck if t[1] == b] for b in (0.0, 1.0)}
    stuck = max(by_bound.values(), key=len)
    if len(stuck) >= 2:
        names = ", ".join(f"`{n}`" for n, _b, _o in stuck)
        for name, bound, own_obs in stuck:
            pilot.problems.append(PilotProblem(
                name, "stuck",
                f"the proportion `{name}` was exactly {bound:g} in all {len(own_obs)} pilot trials, at {_setting_count(own_obs)} "
                f"settings ({_settings_text(own_obs)}), and so were {', '.join(f'`{n}`' for n, _b, _o in stuck if n != name)}: "
                f"{len(stuck)} proportions ({names}) each gave the same outcome in every trial, which a simulated object that "
                "is sampled does not do"))
    by_cell: dict[str, Any] = {}
    for cell, values in obs:
        run = by_cell.setdefault(_tr.cell_key(cell), type("PilotCell", (), {
            "cell": dict(cell), "rows": [], "level": any(k in cell for k in inside)})())
        run.rows.append({"status": "ok", "values": values})
    flat = _flat.flat_sweep(list(by_cell.values()), source=source, expected=set(exempt))
    if flat:
        pilot.problems.append(PilotProblem("", "flat", f"in the {len(obs)} pilot trials, {flat}"))
    return pilot


def directive(pilot: Pilot) -> str:
    """The plain message the simulation's repair is given: what the pilot trials showed, exactly, and what to make true.
    No expected value is in it."""
    return (
        f"FI ran {pilot.trials} trials of the simulation at {pilot.settings} settings before the full study, to check that "
        "it measures what the protocol names, and found:\n"
        + "\n".join(f"- {p.says}" for p in pilot.problems)
        + "\n\nRepair the simulation so that each of these results is computed from the trial's inputs and has a value "
        "wherever it applies. Keep everything else as it is."
    )


async def run_values(
    executor: Any, python: Path | str, quest_root: Path, module: Path | str, cell: dict[str, Any], *, deterministic: bool,
    timeout_s: int, env: dict[str, str] | None, thresholds: dict[str, Any] | None,
    in_each_run: dict[str, list[Any]] | None = None,
) -> dict[str, Any] | None:
    """What one trial of ``cell`` returns (nothing is written to FI's ledger), or ``None`` when it failed or did not finish.
    With values compared inside each run, the run is given all of them and may return a number per value."""
    quest_root = Path(quest_root)
    work = quest_root / ".fi" / "trials"
    work.mkdir(parents=True, exist_ok=True)
    (quest_root / _tr.HARNESS_PATH).write_text(_tr.HARNESS_SOURCE, encoding="utf-8")
    spec, out = work / "pilot.json", work / "pilot.out.jsonl"
    out.unlink(missing_ok=True)
    key = _tr.cell_key(cell)
    nonce = f"pilot{time.time_ns()}"
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    spec.write_text(json.dumps({"module": str(module).replace("\\", "/"), "entry": "run_cell" if deterministic else "run_trial",
                                "cell": {**cell, **inside}, "kind": "scan", "levels": _in_run.levels_json(_in_run.level_cells(inside)),
                                "trials": [{"trial": 0, "seed": None if deterministic else _tr.trial_seed(0, key, 0)}],
                                "nonce": nonce, "thresholds": dict(thresholds or {})}, default=str), encoding="utf-8")
    await _outside.execute_keeping_only_finished(
        executor, [str(python), _tr.HARNESS_PATH.as_posix(), spec.relative_to(quest_root).as_posix(),
                   out.relative_to(quest_root).as_posix()], cwd=quest_root, timeout_s=timeout_s, env=env)
    try:
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        rows = []
    for name in (spec, out):
        name.unlink(missing_ok=True)
    row = next((r for r in rows if isinstance(r, dict) and r.get("nonce") == nonce and r.get("status") == "ok"), None)
    return dict(row.get("values") or {}) if row else None


async def entry_returns_study(
    executor: Any, python: Path | str, quest_root: Path, module: Path | str, cell: dict[str, Any], *,
    wanted: Iterable[str], timeout_s: int, env: dict[str, str] | None = None, thresholds: dict[str, Any] | None = None,
    in_each_run: dict[str, list[Any]] | None = None,
) -> str:
    """After a repair of the simulation: ``""`` when the function FI calls for the study (:func:`core.trial_runner.study_entry`),
    called the way the pilot calls it for one setting (:func:`run_values`) and read the way the pilot reads it
    (:func:`observations`: a number per value of a run compared inside it is read at that value), returns at least one of the
    names the study must return (``wanted``), else a plain sentence for the log. ``""`` also when nothing is named, there is no
    entry to call, or the call failed or did not finish (a crash is judged by the runs that follow, never here)."""
    wanted = {str(n) for n in wanted if str(n)}
    path = Path(module) if Path(module).is_absolute() else Path(quest_root) / module
    have = _tr.entries(path)
    entry = _tr.study_entry(have)
    if not wanted or not entry:
        return ""
    values = await run_values(executor, python, quest_root, module, dict(cell), deterministic="run_trial" not in have,
                              timeout_s=timeout_s, env=env, thresholds=thresholds, in_each_run=in_each_run)
    if values is None:
        return ""
    returned = {n for _c, v in observations([Probe(None, None, dict(cell), 0.0, trials=[values])], in_each_run) for n in v}
    # A metric is returned as its id, or as the counts or values it is estimated from (core/metric_spec.py::result_forms).
    if returned & {form for n in wanted for form in _metric_spec.result_forms(n)}:
        return ""
    return (f"the repaired code no longer returns the study's results: {entry}() on the plan's first setting returned "
            f"{', '.join(sorted(returned)[:8]) or 'nothing'}, none of {', '.join(sorted(wanted)[:6])}")


async def pilot(
    executor: Any, python: Path | str, quest_root: Path, module: Path | str, grid: dict[str, list[Any]],
    probes: list[Probe], kinds: dict[str, str], *, deterministic: bool, budget_s: float, allowance_s: float,
    env: dict[str, str] | None = None, thresholds: dict[str, Any] | None = None,
    exempt: set[str] | frozenset[str] = frozenset(), in_each_run: dict[str, list[Any]] | None = None,
    protocol: dict[str, Any] | None = None,
) -> Pilot:
    """Read what the timed trials returned (:func:`pilot_problems`). When a metric looks undefined everywhere, the settings with
    few values are first tried in every combination, one trial each, within ``budget_s``: a metric that applies to only some
    of the settings has a value there. If they cannot all be tried, none is, and the metric is left alone (nothing is claimed)."""
    obs = observations(probes, in_each_run)
    axes = {name for name, _v in axes_of(grid)}
    try:
        source = (Path(quest_root) / str(module)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        source = None
    suspects = undefined_metrics(obs, [n for n in kinds if any(n in v for _c, v in obs)])
    tried_all, unsure = "", set()
    if suspects:
        inside = set(in_each_run or ())
        todo, whole = confirm_cells(grid, [{k: v for k, v in c.items() if k not in inside} for c, _v in obs])
        started = time.monotonic()
        reached = True
        # Only every combination tried can show that a metric has no value anywhere: with more of them than FI tries, or once one
        # did not finish, the other trials would show nothing, so they are not run.
        for cell in todo if whole else ():
            left = budget_s - (time.monotonic() - started)
            if left < 5:
                reached = False
                break
            values = await run_values(executor, python, quest_root, module, cell, deterministic=deterministic,
                                      timeout_s=int(max(5, min(allowance_s, left))), env=env, thresholds=thresholds,
                                      in_each_run=in_each_run)
            if values is None:
                reached = False
                break
            obs.extend(observations([Probe(None, None, dict(cell), 0.0, trials=[values])], in_each_run))
        if whole and reached:
            tried_all = (f"; FI also tried every value of every setting and every combination of the settings that take few "
                         f"values ({_setting_count(obs, tuple(in_each_run or ()))} settings in all)")
        else:
            unsure = set(suspects)
    return pilot_problems(obs, kinds, exempt=exempt, tried_all=tried_all, unsure=unsure, axes=axes, source=source,
                          inside=tuple(in_each_run or ()), stochastic=not deterministic, quest_root=quest_root, protocol=protocol)


# ---- the record: so a resume neither times nor asks again -------------------------------------------------------------


def read_pilot_record(quest_root: Path) -> dict[str, Any]:
    try:
        record = json.loads((Path(quest_root) / PILOT_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def write_pilot_record(quest_root: Path, record: dict[str, Any]) -> bool:
    try:
        path = Path(quest_root) / PILOT_RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
        return True
    except OSError:
        return False


# ---- the record: so a resume neither times nor asks again -------------------------------------------------------------


def read_record(quest_root: Path) -> dict[str, Any]:
    try:
        record = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def write_record(quest_root: Path, record: dict[str, Any]) -> bool:
    try:
        path = Path(quest_root) / RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        spread = None
        if isinstance(record.get("estimate_s"), (int, float)) and not record.get("at_least"):
            spread = time_range(float(record["estimate_s"]), int(record.get("timed") or 0), int(record.get("cells") or 0))
        record = {k: v for k, v in record.items() if k != "range_s"}
        if spread is not None:
            record["range_s"] = [round(spread[0], 1), round(spread[1], 1)]  # what the start line said
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, path)  # an interrupted write never leaves broken JSON
        return True
    except OSError:
        return False


# ---- words ---------------------------------------------------------------------------------------------------------------


def time_range(seconds: float, timed: int, cells: int) -> tuple[float, float] | None:
    """``(least, most)`` seconds the study could take when FI says ``seconds`` and timed ``timed`` of its ``cells`` settings: the
    fewer settings timed, the lower the least. ``None`` for an estimate FI does not give a range for (not over an hour)."""
    if seconds <= RANGE_FROM_S or cells <= 0:
        return None
    share = min(1.0, max(int(timed), 1) / cells)
    return seconds / (RANGE_LOW / share ** 0.5), seconds * RANGE_HIGH


def says(est: Estimate, limit_s: float, *, topic: bool = False) -> str:
    """The one plain line for run.log and the console. ``topic``: the limit is the one the topic states."""
    whose = "the topic's" if topic else "the"
    line = (f"FI estimates the experiment takes {'at least ' if est.at_least else 'about '}"
            f"{plain_duration(est.seconds * SAFETY)}; {whose} limit is {plain_duration(limit_s)}")
    if est.at_once > 1:
        slower = f", each taking {est.slowdown:.1f} times as long as alone, as FI measured" if est.slowdown >= 1.05 else ""
        line += (f" ({est.at_once} settings run at the same time{slower}; one after another they would take "
                 f"{plain_duration(est.work_seconds * SAFETY)}, and the run takes at least as long as its costliest setting)")
    if est.once_s > 0:
        what = (f"each new value of {', '.join(est.once_axes)}" if est.once_axes else "the first setting")
        line += (f" ({plain_duration(est.once_s * SAFETY)} of it is paid once by {what}: the settings reuse what it "
                 "computed)")
    if est.parts and est.parts_timed < est.parts:
        line += (f" (the time FI allows for timing ran out after {est.parts_timed} of the study's {est.parts} parts, so the "
                 "rest are counted at the cost of the base: this is a lower bound)")
    if not est.at_least and est.seconds * SAFETY > RANGE_FROM_S and 0 < est.cells and est.timed / est.cells < FEW_TIMED_SHARE:
        line += (f" (only {min(est.timed, est.cells)} of the study's {est.cells} setting{'s' if est.cells != 1 else ''} "
                 f"{'was' if est.timed == 1 else 'were'} timed, so this may be far off)")
    return line


def time_left(settings: Sequence[tuple[int, float | None, float | None]], at_once: int) -> float | None:
    """The seconds a running study still needs, from what its own trials took. ``settings``: for each one ``(trials still to
    do, seconds a trial of it takes now or None, seconds FI expected of a trial before the run or None)``. A setting
    with no trial done yet counts at the expected cost, corrected by what the others really took against theirs, else at the
    mean of the others. The trials of one setting run one after another, so the study needs at least as long as its longest
    setting still does; and at least all the work left shared between the ``at_once`` settings that run at the same time.
    ``None`` when no trial has been timed."""
    seen = [s for _n, s, _c in settings if s is not None]
    if not seen:
        return None
    both = [(s, c) for _n, s, c in settings if s is not None and c]
    expected = sum(c for _s, c in both)
    ratio = sum(s for s, _c in both) / expected if expected > 0 else None
    mean = sum(seen) / len(seen)
    left = [n * (s if s is not None else c * ratio if c and ratio is not None else mean) for n, s, c in settings if n > 0]
    return max(max(left), sum(left) / max(1, int(at_once))) if left else 0.0


def progress_line(done_cells: int, cells: int, done_trials: int, trials: int, elapsed_s: float,
                  left_s: float | None = None) -> str:
    """``"3 of 96 settings done, about 6 h left"``: where the study is, for the "still running" line. The time left is
    ``left_s`` (:func:`time_left`), or, when the trials were not timed one by one, what the trials done so far took for the
    trials still to do; with none done yet it is not guessed."""
    if cells <= 0:
        return ""
    head = f"{done_cells} of {cells} setting{'s' if cells != 1 else ''} done"
    if done_trials <= 0 or trials <= done_trials or (left_s is None and elapsed_s <= 0):
        return head
    if left_s is None:
        left_s = elapsed_s / done_trials * (trials - done_trials)
    return f"{head}, about {plain_duration(left_s)} left"


def left_the_range(done_trials: int, trials: int, elapsed_s: float, range_s: Sequence[float] | None,
                   said_s: float | None, left_s: float | None = None) -> str:
    """The one sentence that tells a running study's projected total is outside the range kept at the start (``range_s``), once at
    least :data:`ALARM_FROM` of the trials are done; ``""`` otherwise. ``said_s`` is the estimate first said;
    ``left_s`` the time still needed (:func:`time_left`), else every trial counts the same."""
    try:
        low, high = (float(x) for x in range_s) if isinstance(range_s, (list, tuple)) and len(range_s) == 2 else (None, None)
    except (TypeError, ValueError):
        return ""  # a record that does not hold numbers has no range to leave
    try:
        said_s = float(said_s) if said_s else None
    except (TypeError, ValueError):
        said_s = None  # the estimate first said is not a number: the sentence leaves it out
    if low is None or trials <= 0 or done_trials <= 0 or elapsed_s <= 0 or done_trials / trials < ALARM_FROM:
        return ""
    total = elapsed_s + left_s if left_s is not None else elapsed_s / done_trials * trials
    if low <= total <= high:
        return ""
    first = f", not about {plain_duration(said_s)} as first said" if said_s else ""
    return f"FI now expects the study to take about {plain_duration(total)} in all{first}."


def _stated_min(protocol: dict[str, Any] | None) -> int | None:
    """The plan's own `protocol.min_runs_per_setting`, or ``None``."""
    least = protocol.get("min_runs_per_setting") if isinstance(protocol, dict) else None
    return int(least) if isinstance(least, (int, float)) and not isinstance(least, bool) and least >= 1 else None


def precision_known(protocol: dict[str, Any] | None, spreads: dict[str, float] | None = None) -> bool:
    """Whether the runs a precision target needs can be worked out before the run: always, but for a target on a mean
    whose spread the timed trials did not show (fewer than two trials, or all equal)."""
    if not isinstance(protocol, dict):
        return True
    precision = protocol.get("precision")
    target = precision.get("target_half_width") if isinstance(precision, dict) else None
    if not (isinstance(target, (int, float)) and not isinstance(target, bool) and float(target) > 0):
        return True
    metric, kind = precision_metric(protocol)
    if kind != "mean":
        return True
    sd = (spreads or {}).get(metric or "")
    return isinstance(sd, (int, float)) and not isinstance(sd, bool) and sd > 0


def precision_metric(protocol: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """``(the metric the precision target is on, its kind)``: `protocol.precision.metric` looked up among `protocol.metrics`; with
    no metric named, the only metric the plan has. ``(name, None)`` when its kind is not known."""
    if not isinstance(protocol, dict):
        return None, None
    precision = protocol.get("precision")
    named = str(precision.get("metric")).strip() if isinstance(precision, dict) and precision.get("metric") else None
    metrics = [m for m in protocol.get("metrics") or [] if isinstance(m, dict)]
    pick = next((m for m in metrics if named and str(m.get("id")) == named), None)
    if pick is None and not named and len(metrics) == 1:
        pick = metrics[0]
    if pick is not None:
        return str(pick.get("id")), (str(pick.get("kind")) if pick.get("kind") else None)
    return named, None


def runs_floor(protocol: dict[str, Any] | None, before_runs: int, spreads: dict[str, float] | None = None) -> int:
    """The fewest runs per setting a smaller run may have: the plan's own minimum (`protocol.min_runs_per_setting`) and what its
    stated precision needs, never more than the run already had; 1 when the plan states neither.

    The precision target is read by the kind of the metric it is on: a proportion needs `trials_for_half_width` (the worst case,
    a probability near 0.5); a mean needs n >= (z * s / h) ** 2 with `s` the spread the timed trials of the same setting
    showed (`spreads`, two trials or more), and when that spread is not known or is zero no run may be cut at all."""
    from .stats import _Z95, trials_for_half_width

    floor = 1
    if isinstance(protocol, dict):
        least = protocol.get("min_runs_per_setting")
        if isinstance(least, (int, float)) and not isinstance(least, bool) and least >= 1:
            floor = max(floor, int(least))
        precision = protocol.get("precision")
        target = precision.get("target_half_width") if isinstance(precision, dict) else None
        if isinstance(target, (int, float)) and not isinstance(target, bool) and 0 < float(target):
            metric, kind = precision_metric(protocol)
            if kind in ("largest", "smallest"):
                # Its precision is the winning candidate's own recorded error (core/extremes.py), which no count of runs
                # gives: no cut below the plan's own runs.
                return int(before_runs)
            if kind == "mean":
                sd = (spreads or {}).get(metric or "")
                if not isinstance(sd, (int, float)) or isinstance(sd, bool) or not sd > 0:
                    # The spread cannot be estimated, and two equal timed values (a 0/1 outcome both 0, a count) are not
                    # evidence of zero variance: no cut below the plan's own runs.
                    return int(before_runs)
                floor = max(floor, int(math.ceil(round((_Z95 * sd / float(target)) ** 2, 9))))
            else:
                need = trials_for_half_width(float(target))
                if need:
                    floor = max(floor, need)
    return min(int(before_runs), floor)


def runs_checks_need(protocol: dict[str, Any] | None, grid: dict[str, list[Any]]) -> int:
    """The most runs per setting any check of the plan needs to be judged (``core.criteria.runs_per_setting_needed``: a
    standard-error criterion needs 32 per setting); 0 when none needs any."""
    from .criteria import runs_per_setting_needed

    return runs_per_setting_needed(protocol, cell_count(grid) if grid else 1)


def fewest_for_topic(protocol: dict[str, Any] | None, grid: dict[str, list[Any]], runs: int) -> int:
    """The fewest runs per setting the topic's own limit may take a run down to: :data:`MIN_RUNS_FOR_LIMIT`, or what the
    plan's checks need when that is more (:func:`runs_checks_need`), never more than the run already has."""
    return min(int(runs), max(MIN_RUNS_FOR_LIMIT, runs_checks_need(protocol, grid)))


def fewest_runs_by_part(protocol: dict[str, Any] | None, probes: list[Probe]) -> list[int]:
    """The fewest runs per setting each part (``sub_studies`` entry) of a commissioned study may be cut to; ``[]`` for a
    study without parts or with no minimum stated.

    The plan states one minimum for the study, and its precision target is on one number. A part that measures that number
    keeps the minimum. A part that does not (none of its timed runs returned the number, while another part's did) may go
    down to :func:`fewest_for_topic`, as for a time limit the topic states: its own numbers are then known less well than the
    plan says, which the plan's model is told and the paper has to say, where the study would else be handed back.
    When the timed runs do not tell (no target, a number no run returned, a part whose runs gave nothing yet), the part
    keeps the minimum. A part the plan gave fewer runs than that already is not asked for more."""
    grid = _search.study_grid(protocol if isinstance(protocol, dict) else {})
    least, runs = _stated_min(protocol), (protocol or {}).get("runs_per_setting")
    subs = getattr(grid, "sub_studies", None) or []
    if not subs or least is None or isinstance(runs, bool) or not isinstance(runs, int):
        return []
    target, _kind = precision_metric(protocol)
    returned: list[set[str]] = [set() for _ in subs]
    for p in probes:
        try:
            at = _search.index_of(grid, p.cell)
        except (KeyError, ValueError, TypeError):
            continue
        for k in _search.parts_with(grid, at):
            for t in p.trials:
                per_run, per_level = _in_run.split(t)
                returned[k].update(m for named in (per_run, *per_level.values()) for m, v in named.items() if _finite(v))
    known = any(target in names for names in returned)
    out = []
    for sub, names in zip(subs, returned):
        own = min(runs, sub.get("runs") or runs)
        fewest = min(own, least)
        out.append(min(fewest, fewest_for_topic(protocol, grid, own)) if known and names and target not in names else fewest)
    return out


def at_fewest_runs(protocol: dict[str, Any] | None, probes: list[Probe], est: Estimate) -> Estimate | None:
    """The study of ``est`` with every value kept and each setting at the fewest runs it may be cut to
    (:func:`fewest_runs_by_part`, or the plan's minimum in a study without parts), from the settings timed: what fewer runs
    alone can do. ``None`` when the plan states no minimum."""
    least, runs = _stated_min(protocol), (protocol or {}).get("runs_per_setting")
    if least is None or isinstance(runs, bool) or not isinstance(runs, int) or not probes:
        return None
    grid, fewest = _search.study_grid(protocol), fewest_runs_by_part(protocol, probes)
    cut = {**(protocol or {}), "sub_studies": [{**s, "runs": n} for s, n in zip((protocol or {})["sub_studies"], fewest)]
           } if fewest else protocol
    small, n = _search.study_grid(cut), max(fewest) if fewest else min(runs, least)
    timed = [p.at(_search.runs_of(small, p.cell, n), _search.runs_of(grid, p.cell, runs)) for p in probes]
    return with_once(estimate(small, n, False, timed, at_once=est.at_once, slowdown=est.slowdown), est)


def floor_is_stated(protocol: dict[str, Any] | None) -> bool:
    """Whether the plan itself states how few runs per setting it may have (`protocol.min_runs_per_setting`, or a precision
    target): only then may FI lower the runs to fit its own limit (``execution.timeout_s``). The topic's own time limit is
    the one exception: it may take the runs down to :data:`MIN_RUNS_FOR_LIMIT` whatever the plan states, and the paper then
    names the cut with the numbers (:func:`fit_runs`)."""
    if not isinstance(protocol, dict):
        return False
    least = protocol.get("min_runs_per_setting")
    if isinstance(least, (int, float)) and not isinstance(least, bool) and least >= 1:
        return True
    precision = protocol.get("precision")
    target = precision.get("target_half_width") if isinstance(precision, dict) else None
    return isinstance(target, (int, float)) and not isinstance(target, bool) and float(target) > 0


def seconds_at(grid: dict[str, list[Any]], runs: int, runs_now: int, deterministic: bool, probes: list[Probe], *,
               at_once: int = 1, slowdown: float = 1.0) -> float | None:
    """The estimate (without the margin) of the same study with ``runs`` runs per setting, from the settings timed for
    ``runs_now``: each setting's process and first call are paid once whatever the runs, the rest scales with them."""
    at = [p.at(_search.runs_of(grid, p.cell, runs), _search.runs_of(grid, p.cell, runs_now)) for p in probes]
    est = estimate(grid, runs, deterministic, at, at_once=at_once, slowdown=slowdown)
    return None if est is None else est.seconds


#: The fewest runs per setting FI goes down to for a plan whose own minimum does not fit the time allowed (a random study needs two
#: to show any spread).
MIN_RUNS_ANY = 2


@dataclass
class Fit:
    """FI's smaller run: ``runs`` per setting, every setting kept. ``below_plan`` when that is fewer than the plan's own
    minimum (``plan_floor``: its `min_runs_per_setting` and what its precision target needs, ``None`` when the plan states
    neither or the target's needs are not known), which only the topic's own time limit may ask for. ``precision_known``:
    False for a precision target on a mean whose spread the timed trials did not show, so the precision those runs give is
    not known before the run."""

    runs: int
    seconds: float
    plan_floor: int | None
    below_plan: bool
    precision_known: bool = True


def fit_runs(grid: dict[str, list[Any]], runs: int, deterministic: bool, probes: list[Probe], protocol: dict[str, Any] | None,
             *, limit_s: float, topic_limit: bool, spreads: dict[str, float] | None = None, at_once: int = 1,
             slowdown: float = 1.0, any_runs: bool = False) -> Fit | None:
    """The most runs per setting (fewer than ``runs``) whose estimate, with its margin, fits ``limit_s``, every setting kept;
    ``None`` when none does. For FI's own limit the fewest allowed is the plan's own (:func:`runs_floor`, when the plan
    states one: FI invents no number of runs for its own limit, and with a target on a mean whose spread is not known it
    does not cut at all). For the limit the topic itself states (``topic_limit``) the runs may go down to
    :data:`MIN_RUNS_FOR_LIMIT`, below the plan's minimum or with none stated: the topic's limit comes before the plan's
    runs, and the paper names the cut with its numbers. Neither goes below the runs the plan's checks need to be judged
    (:func:`runs_checks_need`). The result is timed again before it is used."""
    if deterministic or int(runs) <= 1 or not probes:
        return None
    known = precision_known(protocol, spreads)
    if not floor_is_stated(protocol):
        floor = None
    elif known:
        floor = runs_floor(protocol, runs, spreads)
    else:
        # The precision target's needs are not known, so the plan's fewest is only its stated minimum, if any: never the
        # plan's own runs read as a "minimum".
        stated = _stated_min(protocol)
        floor = min(int(runs), stated) if stated is not None else None
        if not topic_limit and not any_runs:
            return None  # FI's own limit never cuts below a precision it cannot work out
    need = runs_checks_need(protocol, grid)
    if any_runs:
        if floor is None or topic_limit:
            return None
        lowest = MIN_RUNS_ANY
    elif topic_limit:
        lowest = max(MIN_RUNS_FOR_LIMIT, need)
    else:
        lowest = None if floor is None else max(floor, need)
    if lowest is None or lowest >= int(runs):
        return None

    def fits_at(n: int) -> float | None:
        s = seconds_at(grid, n, runs, deterministic, probes, at_once=at_once, slowdown=slowdown)
        return s if s is not None and s * SAFETY <= limit_s else None

    if fits_at(lowest) is None:
        return None
    lo, hi = lowest, int(runs) - 1  # lo fits; find the largest that does (the cost grows with the runs)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits_at(mid) is not None:
            lo = mid
        else:
            hi = mid - 1
    return Fit(runs=lo, seconds=float(fits_at(lo) or 0.0), plan_floor=floor, below_plan=floor is not None and lo < floor,
               precision_known=known)


def expected_precision(protocol: dict[str, Any] | None, runs: int, spreads: dict[str, float] | None = None) -> dict[str, Any] | None:
    """The 95% interval half-width ``runs`` runs per setting give, for the metric the plan's precision target is on (or, with
    no target, its first proportion, else its first mean whose spread the timed trials showed): a proportion at its worst
    case (near 0.5), a mean from the spread the timed trials showed. ``None`` when there is nothing to say it of (no such
    metric, or a mean whose spread is not known)."""
    from .stats import _Z95

    if not isinstance(protocol, dict) or runs < 1:
        return None
    metric, kind = precision_metric(protocol)
    precision = protocol.get("precision") if isinstance(protocol.get("precision"), dict) else {}
    target = precision.get("target_half_width")
    target = float(target) if isinstance(target, (int, float)) and not isinstance(target, bool) and target > 0 else None
    if metric is None:
        metrics = [m for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("id")]
        first = next((m for m in metrics if m.get("kind") == "proportion"), None)
        if first is not None:
            metric, kind = str(first.get("id")), "proportion"
        else:
            spread_known = [m for m in metrics if m.get("kind") == "mean" and isinstance((spreads or {}).get(str(m["id"])), (int, float))
                            and (spreads or {})[str(m["id"])] > 0]
            if not spread_known:
                return None
            metric, kind = str(spread_known[0]["id"]), "mean"
    if kind in ("largest", "smallest"):
        return None  # its precision is its winning candidate's recorded error, known only after the run
    if kind == "mean":
        sd = (spreads or {}).get(metric)
        if not isinstance(sd, (int, float)) or not sd > 0:
            return None
        half, how = _Z95 * float(sd) / math.sqrt(runs), "from the spread the timed trials showed"
    else:
        half, how = _Z95 * math.sqrt(0.25 / runs), "at most: a proportion's interval is widest near 0.5"
    return {"metric": metric, "runs": int(runs), "half_width": round(half, 4), "how": how, "target": target}
