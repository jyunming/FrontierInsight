"""After FI's small run, FI asks whether one option of a setting is another with a sign turned round, and whether a setting
does anything at all.

A study compares options of a setting whose values are labels (three forms of a term, two kinds of a rule). Two of them
can be the same computation with the sign of another setting turned round; the study then runs both, reports a
difference between them (which is only the effect of that sign) and counts two options where there is one. The study's own
function shows it in milliseconds, with no reading of text: called with one seed (the same random numbers) at option A, at
option B, and at option B with a signed setting negated, the last answer is the first to every digit.

For a study with FI's trial contract and no search block, for each setting of the grid whose values are all labels (two or
more) and each pair of its labels, FI calls the study's own trial function through its own harness
(:mod:`core.trial_runner`, from a copy of ``code/`` outside the quest, as the small run does), never in FI's process:

* at up to five different settings of the small run (:func:`core.small_run.settings`, the compared setting replaced by
  each label), with trial 0 and one seed for every call (a paired plan);
* first A as it is and B as it is; then, when the two gave different numbers at two settings or more, B with one
  numeric grid setting negated, for each, and B with all of them negated when there are at most three. A setting whose value is 0 at a setting gives no evidence there; a call that fails (a negative the
  simulation cannot take) gives none either. A numeric grid setting is left alone when it is a size or a count (every
  value a positive whole number of 10 or more) or one of the plan's numerical settings (:func:`core.trial_runner.numerical_axes`).

A pair is one option when turning the sign makes B into A: at every setting where the turn changes B's numbers at all, and at
least at two of them, every finite number then agrees with A's (relative 1e-9, or 1e-12 of the largest size that number has in
the calls compared). A setting where the turn changes nothing says nothing (the simulation does not read it there). Two
options that agree as they are say nothing about a sign. The
first variant that holds is the one said, the fewest settings negated first. What is said is the relation and the number of
settings that showed it, since other settings were not tried.

The same calls show a setting that does nothing (:func:`unused`), for a setting whose values are labels or yes/no. A code can read a
setting and never use it (``kind = cell["kind"]`` and nothing after it), which no record of what the code asked for
shows, and in a study with random draws every setting has its own seeds, so the results look different. FI calls each
option with the same random numbers, :data:`SETTINGS` times and, where they all agree, :data:`CONFIRM` times and then
:data:`TIMES` while the time lasts, each time at another of the study's own settings and with another seed. The settings are chosen so that they take every value of the others (a setting may
matter under one method only, or for some draws only); a study of fewer settings gives them more seeds. The setting does
nothing when every option gave the same numbers every time, and those numbers do change from one time to another. A
setting of numbers is not asked: a threshold can be used by the code and still change a result once in many draws. For a setting the study compares, the simulation is sent back once to be repaired
(``core/run_checks.py`` ``_unused_in_small_run``).

The check has its own small time (a quarter of the small run's, at least :data:`MIN_S` seconds); a call it did not reach
is recorded as not tried. It never stops the quest and never raises. The result is kept in
``.fi/small_run.json`` (``same_option``, keyed as that record is), so the same code is not called again. A pair is said in
plan.md and run.log, and the analysis and the writer are given it with the instruction to say the relation, to count the
two options as one, and to report a difference between them only as the effect of that sign (:func:`note`). Nothing here knows a field of science.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import random
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import execution as _execution
from . import small_run as _small
from . import trial_runner as _trials

#: The check's own time is this share of the small run's, and never less than :data:`MIN_S` seconds.
SHARE = 0.25
MIN_S = 20.0
#: How many different settings are tried, and the fewest at which a pair can be said.
SETTINGS = 5
LEAST = 2
#: How many times (settings and seeds) a setting that seems to do nothing is tried before it is said: at least, at most.
CONFIRM = 20
TIMES = 100
#: A study of more settings than this is not asked whether a setting does nothing (its settings are not listed for it).
MOST_LISTED = 20_000
#: Negating every numeric setting together is tried only up to this many.
ALL_AT_MOST = 3
#: A numeric setting whose every value is a positive whole number of at least this is a size or a count: not negated.
COUNT_FROM = 10
REL, ABS = 1e-9, 1e-12
FOLDER = Path(".fi") / "same_option"


def budget(small_budget_s: float) -> float:
    return max(MIN_S, SHARE * float(small_budget_s))


def _number(v: Any) -> bool:
    """A finite number a float can hold (an integer too large for one is not)."""
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:
        return False


def label_axes(grid: Any) -> dict[str, list[str]]:
    """The settings of the grid whose values are all labels (text), two or more different."""
    out: dict[str, list[str]] = {}
    for name, values in (grid or {}).items():
        if isinstance(values, (list, tuple)) and all(isinstance(v, str) for v in values):
            labels = list(dict.fromkeys(values))
            if len(labels) >= 2:
                out[str(name)] = labels
    return out


def signed_axes(grid: Any, compared: str, skip: set[str]) -> list[str]:
    """The numeric settings of the grid that may be negated (see the module docstring)."""
    out = []
    for name, values in (grid or {}).items():
        if name == compared or name in skip or not isinstance(values, (list, tuple)) or not values:
            continue
        if not all(_number(v) for v in values):
            continue
        if all(isinstance(v, int) and v >= COUNT_FROM for v in values):
            continue  # a size or a count of things
        out.append(str(name))
    return out


def variants(names: list[str]) -> list[tuple[str, ...]]:
    """The negations tried, in the order they are said: each alone, all together (when few and more than one)."""
    out: list[tuple[str, ...]] = [(n,) for n in names]
    if 2 <= len(names) <= ALL_AT_MOST:
        out.append(tuple(names))
    return out


def _flat(values: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(values, dict):
        for k, v in values.items():
            out.update(_flat(v, f"{prefix}/{k}" if prefix else str(k)))
    elif _number(values):
        out[prefix] = float(values)
    return out


def agree(a: dict[str, float], b: dict[str, float], sizes: dict[str, float]) -> bool:
    """Every finite number the two calls returned is the same; a number one has and the other has not is a difference.
    ``sizes``: the largest size each number has in the calls compared, which is what a rounding error is measured by."""
    return a.keys() == b.keys() and all(
        abs(a[k] - b[k]) <= max(ABS * sizes.get(k, 0.0), REL * max(abs(a[k]), abs(b[k]))) for k in a)


def _sizes(calls: list[dict[str, float] | None]) -> dict[str, float]:
    """The largest size each number has in ``calls``."""
    out: dict[str, float] = {}
    for call in calls:
        for k, v in (call or {}).items():
            out[k] = max(out.get(k, 0.0), abs(v))
    return out


def settings_apart(a: list[dict[str, float] | None], b: list[dict[str, float] | None]) -> list[int]:
    """The settings (by their place) where both options ran as they are and gave different numbers."""
    sizes = _sizes([*a, *b])
    return [i for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None and not agree(x, y, sizes)]


def pair_is_one(a: list[dict[str, float] | None], b: list[dict[str, float] | None],
                turned: list[dict[str, float] | None]) -> int:
    """How many settings show that option ``a`` is option ``b`` with the sign turned (``turned``), else ``0``. A setting where
    turning the sign changes nothing in ``b`` says nothing (the simulation does not read it there); at every other one
    ``turned`` must be ``a``, and there must be :data:`LEAST` of them."""
    ran = [(x, y, z) for x, y, z in zip(a, b, turned) if x is not None and y is not None and z is not None]
    sizes = _sizes([c for one in ran for c in one])
    told = [(x, z) for x, y, z in ran if not agree(y, z, sizes)]
    return len(told) if len(told) >= LEAST and all(agree(x, z, sizes) for x, z in told) else 0


def _name(cell: dict[str, Any]) -> str:
    return json.dumps(cell, sort_keys=True, default=str)


def _pairs(cell: dict[str, Any], axis: str) -> set[tuple[str, str]]:
    return {(k, json.dumps(v, sort_keys=True, default=str)) for k, v in cell.items() if k != axis}


def settings_that_compare(grid: Any, axis: str) -> list[tuple[dict[str, Any], list[Any]]]:
    """Up to :data:`CONFIRM` of the study's own settings where ``axis`` takes two values or more, each with those values.
    They come in the order that shows a new value of another
    setting soonest."""
    seen: dict[str, tuple[dict[str, Any], list[Any]]] = {}
    listed = _trials.cells(grid, MOST_LISTED + 1)
    for cell in listed if len(listed) <= MOST_LISTED else ():
        if axis in cell:
            values = seen.setdefault(_name({k: v for k, v in cell.items() if k != axis}), (cell, []))[1]
            if cell[axis] not in values:
                values.append(cell[axis])
    left = [(cell, v, _pairs(cell, axis)) for cell, v in seen.values() if len(v) >= 2]
    random.Random(0).shuffle(left)  # what follows once every value was shown: no pattern of the grid's own order
    out: list[tuple[dict[str, Any], list[Any]]] = []
    shown: set[tuple[str, str]] = set()
    while left and len(out) < CONFIRM:
        cell, values, pairs = left.pop(max(range(len(left)), key=lambda i: len(left[i][2] - shown)))
        out.append((cell, values))
        shown |= pairs
    return out


def does_nothing(settings: list[list[dict[str, float] | None]]) -> bool:
    """Whether every option gave the same numbers each time (``settings``: for each, the numbers of its options) all of them
    ran, :data:`LEAST` times at least, and those numbers are not the same every time (numbers that never change say
    nothing)."""
    ran = [calls for calls in settings if all(calls)]
    sizes = _sizes([c for calls in ran for c in calls])
    return (len(ran) >= LEAST and all(agree(calls[0], other, sizes) for calls in ran for other in calls[1:])  # type: ignore[arg-type]
            and any(not agree(ran[0][0], calls[0], sizes) for calls in ran[1:]))  # type: ignore[arg-type]


def kind_axes(grid: Any) -> list[str]:
    """The settings of the grid whose values are all labels or yes/no, two or more different."""
    return [str(name) for name, values in (grid or {}).items()
            if isinstance(values, (list, tuple)) and all(isinstance(v, (str, bool)) for v in values) and len(set(values)) >= 2]


async def unused(calls: "_Calls", grid: Any, deterministic: bool) -> list[dict[str, Any]]:
    """The settings of the grid that change no result (see the module docstring): for each, its ``setting``, the ``values``
    tried, how many settings (``at``) and how many times (``times``) they were tried. A call that failed or that the time did
    not reach is no evidence, and a value that was never tried, of this setting or another, leaves the question open."""
    plan = {axis: found for axis in kind_axes(grid) if (found := settings_that_compare(grid, axis))}

    def time_(axis: str, i: int) -> list[tuple[Any, dict[str, Any]]]:
        """The calls of the ``i``-th time: their keys and cells, one per option."""
        cell, values = plan[axis][i % len(plan[axis])]
        cells = [{**cell, axis: v} for v in values]
        return [((0 if deterministic else i, _name(c)), c) for c in cells]

    def ran(axis: str, times: int) -> list[list[dict[str, float] | None]]:
        return [[calls.results.get(k) for k, _c in time_(axis, i)] for i in range(times)]

    def wanted(axes: list[str], times: int) -> dict[Any, dict[str, Any]]:
        return {k: c for axis in axes for i in range(times) for k, c in time_(axis, i)}

    suspects = list(plan)
    for times in (SETTINGS, CONFIRM, TIMES):
        await calls.batch(wanted(suspects, times), seed=lambda key: key[0])
        suspects = [a for a in suspects if does_nothing(ran(a, times))]
    out = []
    for axis in suspects:
        got = ran(axis, TIMES)
        done = [c for i, one in enumerate(got) if all(one) for _k, c in time_(axis, i)]
        tried = [v for v in grid[axis] if any(c[axis] == v for c in done)]
        shown = {p for c in done for p in _pairs(c, "")}
        asked = {p for cell, values in plan[axis] for v in values for p in _pairs({**cell, axis: v}, "")}
        times = sum(1 for one in got if all(one))
        if asked <= shown and times >= (min(CONFIRM, len(plan[axis])) if deterministic else CONFIRM):
            out.append({"setting": axis, "values": tried, "times": times,
                        "at": len({_name({k: v for k, v in c.items() if k != axis}) for c in done})})
    return out


def _distinct(settings: list[dict[str, Any]], axis: str, names: list[str]) -> list[dict[str, Any]]:
    """Up to :data:`SETTINGS` settings that differ in something other than the compared setting and where one of ``names``
    has a sign to turn (the cheapest first when :func:`check` was given what each cost)."""
    out: list[dict[str, Any]] = []
    seen: list[dict[str, Any]] = []
    for cell in settings:
        rest = {k: v for k, v in cell.items() if k != axis}
        if axis in cell and rest not in seen and _negate(cell, tuple(names)) is not None:
            seen.append(rest)
            out.append(cell)
    return out[:SETTINGS]


def _negate(cell: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any] | None:
    """``cell`` with each of ``names`` negated; ``None`` when none of them is a non-zero number there (no evidence)."""
    out, done = dict(cell), 0
    for n in names:
        v = cell.get(n)
        if _number(v) and v != 0:
            out[n], done = -v, done + 1
    return out if done else None


class _Calls:
    """The study's own trial function, called through FI's harness. The calls of a batch are dealt to at most ``slots``
    processes, each running its share one after another (as the study's own run shares a process between settings), so
    that a simulation that is slow to load (compiled kernels, a large import) is loaded once for many calls."""

    def __init__(self, executor: Any, python: Any, quest_root: Path, module: str, *, deterministic: bool,
                 thresholds: dict[str, Any] | None, inside: dict[str, list[Any]] | None, env: dict[str, str] | None,
                 slots: int, deadline: float, clock: Any) -> None:
        self.executor, self.python, self.root, self.module = executor, python, quest_root, module
        self.deterministic, self.thresholds, self.inside = deterministic, thresholds, inside
        self.env, self.slots, self.deadline, self.clock = env, max(1, slots), deadline, clock
        self.results: dict[Any, dict[str, float] | None] = {}  # key -> numbers, or None for a call that gave none
        self.skipped = 0  # calls the time did not reach
        self.made = 0
        self.folder = quest_root / FOLDER
        self._index = 0

    def left(self) -> float:
        return self.deadline - self.clock()

    async def _start(self, unit: dict[str, Any]) -> Any:
        left = self.left()
        if left <= 0:
            return None
        harness = _trials.GROUP_HARNESS_PATH if unit.get("members") else _trials.HARNESS_PATH
        return await self.executor.execute([str(self.python), harness.as_posix(), unit["spec"], unit["out"]],
                                           cwd=self.root, timeout_s=max(1, int(left)), env=self.env)

    async def batch(self, wanted: dict[Any, dict[str, Any]], seed: Any = None) -> None:
        """Every call in ``wanted`` (key -> cell) not made yet, within the time: what is still running at the end is
        cancelled and its process tree stopped, as the small run does. ``seed``: the seed of a call from its key (one
        seed for all without it)."""
        todo = {k: c for k, c in wanted.items() if k not in self.results}
        if not todo or self.left() <= 0:
            self.skipped += len(todo)
            return
        tasks, keys = [], {}
        for key, cell in todo.items():
            self._index += 1
            # paired: trial 0 of every cell gets the same seed (the same random numbers), whatever the cell
            task = _trials._plan(self.root, self.module, {}, runs_per_setting=1, base_seed=seed(key) if seed else 0,
                                 deterministic=self.deterministic,
                                 folder=self.folder, out_name="call{index}.out.jsonl", paired=True,
                                 thresholds=self.thresholds, in_each_run=self.inside, cell_list=[cell],
                                 offset=self._index)[0]
            tasks.append(task)
            keys[task["index"]] = key
        units = _trials._units(self.root, tasks, math.ceil(len(tasks) / self.slots), None, self.folder)
        jobs = {asyncio.ensure_future(self._start(u)): u for u in units}
        try:
            done, _pending = await asyncio.wait(jobs, timeout=max(0.0, self.left()) + _small.CLEANUP_S)
            for job in done:
                if job.exception() is not None:
                    raise job.exception()  # type: ignore[misc]
        finally:
            for job in jobs:
                if not job.done():
                    job.cancel()
            running = [j for j in jobs if not j.done()]
            if running:
                await asyncio.wait(running, timeout=_small.STOP_WAIT_S)
        stopped = SimpleNamespace(timed_out=True)
        for job, unit in jobs.items():
            result = job.result() if job.done() and not job.cancelled() else None
            for member in unit.get("members") or [unit]:
                setting = _small.Setting(member["key"], len(member["trials"]), cell=dict(member["cell"]))
                error = _small._read_setting(self.root, member, setting, result if result is not None else stopped)
                key = keys[member["index"]]
                if setting.timed_out:
                    self.skipped += 1  # the time ran out before it was called
                    continue
                self.made += 1
                self.results[key] = _flat({n: v[0] for n, v in setting.values.items()}) if not error and setting.ok == 1 \
                    else None  # it failed: no evidence


async def check(executor: Any, python: Any, quest_root: Path, module: str, grid: Any, *, deterministic: bool,
                thresholds: dict[str, Any] | None = None, inside: dict[str, list[Any]] | None = None,
                skip: set[str] | None = None, costs: list[float | None] | None = None, env: dict[str, str] | None = None,
                at_once: int = 1,
                budget_s: float = MIN_S, log: Any = None, clock: Any = time.monotonic) -> dict[str, Any]:
    """The check on ``grid`` (see the module docstring): ``{"pairs": [...], "calls": n, "not_tried": n, "seconds": s,
    "settings": n, "alike": [...]}``. Each pair: ``setting``, ``a``, ``b``, ``negated`` (names), ``at`` (settings it held at);
    ``alike``: the settings that change no result (:func:`unused`)."""
    began = clock()
    axes = label_axes(grid)
    out: dict[str, Any] = {"pairs": [], "calls": 0, "not_tried": 0, "seconds": 0.0, "settings": 0, "alike": []}
    quest_root = Path(quest_root)
    shutil.rmtree(quest_root / FOLDER, ignore_errors=True)
    (quest_root / FOLDER).mkdir(parents=True, exist_ok=True)
    (quest_root / _trials.HARNESS_PATH).parent.mkdir(parents=True, exist_ok=True)
    (quest_root / _trials.HARNESS_PATH).write_text(_trials.HARNESS_SOURCE, encoding="utf-8")
    runner = _trials._outside_executor(executor, quest_root)
    slots = max(1, int(at_once or 1))
    (quest_root / _trials.GROUP_HARNESS_PATH).write_text(_trials.GROUP_HARNESS_SOURCE, encoding="utf-8")
    run_env = _execution.threads_beside(env, slots, _execution.quest_cores(executor)) if slots > 1 else env
    calls = _Calls(runner, python, quest_root, module, deterministic=deterministic, thresholds=thresholds, inside=inside,
                   env=run_env, slots=slots, deadline=began + float(budget_s), clock=clock)
    base_settings = _small.settings(grid)
    if costs and len(costs) == len(base_settings):
        # the settings the small run found cheapest first: the time of this check goes to calls, not to one slow setting
        base_settings = [c for _i, c in sorted(enumerate(base_settings), key=lambda ic: (costs[ic[0]] is None, costs[ic[0]] or 0.0, ic[0]))]
    plan: dict[str, tuple[list[dict[str, Any]], list[tuple[str, ...]]]] = {}
    for axis in axes:
        names = signed_axes(grid, axis, skip or set())
        cells, vs = _distinct(base_settings, axis, names), variants(names)
        if len(cells) >= LEAST and vs:
            plan[axis] = (cells, vs)
    out["settings"] = max((len(c) for c, _v in plan.values()), default=0)
    # Whether each setting does anything comes first: a study of a setting that does nothing is worth nothing.
    calls.deadline = began + float(budget_s) / 2
    out["alike"] = await unused(calls, grid, deterministic)
    # Then every option as it is, in half the time left (the cheapest setting of every compared setting first); then, with the
    # sign turned, only the options that were apart as they are at two settings or more.
    calls.deadline = calls.clock() + max(0.0, began + float(budget_s) - calls.clock()) / 2
    await calls.batch({(axis, label, s, ()): {**cells[s], axis: label} for s in range(SETTINGS)
                       for axis, (cells, _vs) in plan.items() if s < len(cells) for label in axes[axis]})
    calls.deadline = began + float(budget_s)

    def at(axis: str, label: str, names: tuple[str, ...] = ()) -> list[dict[str, float] | None]:
        return [calls.results.get((axis, label, s, names)) for s in range(len(plan[axis][0]))]

    apart: list[tuple[str, str, str]] = []
    turned: dict[Any, dict[str, Any]] = {}
    later: dict[Any, dict[str, Any]] = {}  # where the two agree as they are: only a turn that parts them says something
    for axis, (cells, vs) in plan.items():
        for a, b in itertools.combinations(axes[axis], 2):
            where = settings_apart(at(axis, a), at(axis, b))
            if len(where) < LEAST:
                continue
            apart.append((axis, a, b))
            for names in vs:
                for s in range(len(cells)):
                    cell = _negate({**cells[s], axis: b}, names)
                    if cell is not None:
                        (turned if s in where else later)[(axis, b, s, names)] = cell
    first = dict(sorted(turned.items(), key=lambda kv: kv[0][2]))
    await calls.batch({**first, **{k: c for k, c in later.items() if k not in first}})
    for axis, a, b in apart:
        for names in plan[axis][1]:
            held = pair_is_one(at(axis, a), at(axis, b), at(axis, b, names))
            if held:
                out["pairs"].append({"setting": axis, "a": a, "b": b, "negated": list(names), "at": held})
                break
    out.update(calls=calls.made, not_tried=calls.skipped, seconds=round(clock() - began, 2))
    if log is not None:
        log.info("[execute] FI called the study's function at the options of one setting: %d call(s) in %.1f s, %d not "
                 "tried (no time), %d pair(s) found as one option, %d setting(s) that change nothing", calls.made, out["seconds"],
                 calls.skipped, len(out["pairs"]), len(out["alike"]))
    return out


def costs_of(quest_root: Path | str, count: int) -> list[float | None]:
    """What each of the small run's ``count`` settings cost (the mean seconds of its trials, read from what the small run
    wrote under :data:`core.small_run.DIR`), in the order of :func:`core.small_run.settings`; ``None`` where unknown."""
    out: list[float | None] = []
    for i in range(count):
        seen: list[float] = []
        try:
            for path in (Path(quest_root) / _small.DIR / f"s{i}").glob("cell*.out.jsonl"):
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line) if line.strip().startswith("{") else {}
                    if isinstance(row, dict) and _number(row.get("duration_s")):
                        seen.append(float(row["duration_s"]))
        except (OSError, ValueError):
            seen = []
        out.append(sum(seen) / len(seen) if seen else None)
    return out


def says(pair: dict[str, Any], deterministic: bool = False) -> str:
    """One plain line for a person: what was found and what it means."""
    names = [f"`{n}`" for n in pair.get("negated") or []]
    signs = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    has = "has" if len(names) == 1 else "have"
    same = "" if deterministic else "same random numbers, "
    return (f"`{pair['setting']}` = {pair['b']} gives exactly what `{pair['setting']}` = {pair['a']} gives when {signs} "
            f"{has} the opposite sign ({same}{int(pair.get('at') or 0)} settings): it is {pair['a']} with the sign "
            f"of {signs} turned round, not a separate option.")


def note(quest_root: Path | str) -> str:
    """For the analysis and the writer: the pairs found, with the instruction to count and report each as one case.
    ``""`` when there are none."""
    record = _small.read_record(quest_root)
    found = record.get("same_option") if isinstance(record.get("same_option"), dict) else {}
    lines = [str(s) for s in found.get("says") or [] if str(s).strip()]
    if not lines:
        return ""
    return ("FI called the study's own function with the same random numbers at options of one setting and found an option "
            "that is another with a sign turned round:\n" + "\n".join(f"- {s}" for s in lines)
            + "\nState this relation where the options are defined, and count each such pair as ONE option in the number of "
            "options compared. A difference between the two at the same setting is the effect of that sign: report it as "
            "that, never as a finding about a separate option.")


async def disclose(engine: Any, state: Any, py: Any, exec_env: Any, small_record: dict[str, Any] | None) -> None:
    """After FI's small run, when it did not crash: the check (kept in the small run's record for the same code), its
    line in run.log and plan.md for each pair, never a stop: whatever goes wrong here is a warning and the quest goes on."""
    try:
        if not small_record or small_record.get("crashed") or not small_record.get("key"):
            return
        from . import optimisation_plan as _optim
        from . import optimise as _optimise
        from . import optimise_search as _search
        from . import split_run as _split_run

        protocol = engine._protocol_block(state) or {}
        if _optimise.block_of(protocol) is not None or _optim.has_block(state.get("design")):
            return  # a search for the best design: its options are the design's own
        grid = _search.study_grid(protocol) if isinstance(protocol.get("grid"), dict) else {}
        if not grid:
            return
        key = str(small_record["key"])
        kept = small_record.get("same_option")
        deterministic = "run_trial" not in set(getattr(engine, "_trial_entries", set()) or ())
        if not (isinstance(kept, dict) and kept.get("key") == key):
            simulate = engine.quest_root / "code" / _split_run.SIMULATE_NAME
            inside = protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else None
            got = await check(
                engine.executor, py, engine.quest_root, simulate.relative_to(engine.quest_root).as_posix(), grid,
                deterministic=deterministic,
                thresholds=protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None,
                inside=inside, skip=_trials.numerical_axes(protocol),
                costs=costs_of(engine.quest_root, len(_small.settings(grid))), env=dict(exec_env or {}),
                at_once=engine._settings_at_once(),
                budget_s=budget(_small.budget(engine.config.execution.timeout_s)), log=engine._log)
            kept = {"key": key, **got, "says": [says(p, deterministic) for p in got["pairs"]]}
            _small.update_record(engine.quest_root, same_option=kept)
        for line in kept.get("says") or []:
            engine._note_unread_setting(str(line), why="FI called the study's function at the options of one setting")
    except Exception as exc:  # noqa: BLE001 -- a check that could not be made never stops the quest
        log = getattr(engine, "_log", None)
        if log is not None:
            log.warning("[execute] FI could not check whether two options of a setting are one: %r", exc)
