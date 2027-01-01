"""FI's own check of a measurement's numerical settings: the headline results run again at finer settings.

A measurement's plan names the numerical resolutions of its simulation (a sampling density, a step, a mesh size) in
``protocol.numerical_settings``: the one value the study runs each at (``search``) and finer values (``check``; FI's fixed
rule when left out, :func:`core.optimisation_plan.check_levels`). Nothing in the plan's prose is read: after the run, with
the simulation's code as it ran, FI itself runs the settings where each headline result was lowest and highest (and a
few more spread over the study) once at the study's value and once at each finer value of one numerical setting, the
others at the study's values, through the same harness the run used, and judges each result by these rules:

* **a value that exists at one level and not at another** (it could be computed at the study's setting and not at a
  finer one, or the other way round) is not converged, whatever the numbers;
* **a refinement that changed nothing** (every result at every setting the very same number at every level) checked
  nothing: the code may not read the setting at all. It is said so, and is not a sign of convergence;
* otherwise the numerical error of the study's value is how far the value moved from the study's level to the finest
  one, plus the error left at the finest level (:func:`core.optimum_check.numerical_error`: the grid-convergence index
  with the observed order from three levels, a safety factor of 3 from two), and it is compared with the spread of that
  result over the whole study (the largest minus the smallest value the study measured), never with the value itself,
  so a result near zero is not judged by a relative error; only a result the study never moves is compared with its own
  value. It is converged when that error is at most the plan's ``tolerance`` (a fraction of the spread), else
  :data:`DEFAULT_TOLERANCE`. Only the headline results are judged (for a search, what it optimises and what limits it);
  the others count only for whether the refinement changed anything.

**A numerical setting is refined where the study reads it.** A setting can belong to a part of the study only (one of two
models compared), and the others hold it at a value they never use: run again finer there, nothing moves and nothing is
checked. FI's record of the trials names, for each setting of the study, what its code never took the value of
(``never_read`` of ``raw/trials.json``), so each numerical setting is run again only at settings that read it
(:func:`readers`), and the results measured nowhere among them do not depend on it. Where that leaves no headline result, the
results the plan declares there are judged in their place (:func:`judged_there`), and the paper says which (:func:`_where_read`).
A numerical setting no setting of the study reads is run again as before, changes nothing, and is said to have checked
nothing.

A simulation with random numbers (``run_trial``) is run at each level with the same few trials (:data:`STOCHASTIC_TRIALS`),
trial ``t`` on the same seed at every level, so what differs between levels is the setting and not the draw. Each result
is judged on the level means as above, and the trial-by-trial differences between the study's level and the finest give
the noise left in that gap (its 95% margin, from the t value for that many trials): converged when the error stays within
the tolerance even with that margin added, not converged when it exceeds it even with the margin taken off, else it could not be told from
noise (a gap too).

**A trial that has no value of a result is not a failed trial** (:func:`core.trial_checks.kind_of`, one rule with the
known-answer checks): a result can exist in only some trials by its definition. It is compared on the trials that have it,
trial by trial, so the comparison stays paired. That is the study's comparison only as long as the same
trials have it at every level: which trials have a value can itself change with the setting, and then the trials left out
are not the same draw at each level. So the share of the trials whose value comes or goes with the level is part of what
must agree: beyond the tolerance the result is not shown converged, whatever its numbers; within it, such a trial still
moves the mean of the levels where it has a value, as it moves the study's own number. A few trials hold too few values
of such a result, so once every setting has run, the settings short of it run more trials on further seeds, the same at
every level, as many as the study's own share says it takes for :data:`STOCHASTIC_TRIALS` values, never more than the study
ran there, while the time given lasts (:func:`more_trials`). A trial that crashes there ends its setting as in the first
ones. The record keeps how many trials ran and how many have no value (``trials_run``, ``no_value``), and the paper says it.

The record
(``needs/REFINEMENT_CHECK.json``) keeps the hash of the code it ran and a key of the settings it judged (:func:`key`); a
setting not converged, a refinement that changed nothing, a setting run again only in part or not at all are gaps in the
evidence (:func:`evidence_gaps`). It never stops the quest.

The same runs, made on the settings FI timed before the study, choose the value the study runs at
(core/run_checks.py ``_finer_first``): a numerical setting whose results still move is set to its next finer value while
the study fits its time (:func:`with_values`), kept in :data:`FIRST_RECORD` and said in the paper (:func:`first_sentence`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable

from . import best_design_report as _best_report
from . import contract as _contract
from . import criteria as _criteria
from . import execution as _execution
from . import frozen_protocol as _frozen
from . import hidden_check as _hidden
from . import optimise as _optimise
from . import in_run as _in_run
from . import optimisation_plan as _optim
from . import mc_error as _mc
from . import optimum_check as _optimum
from . import outside_run as _outside
from . import reference_values as _reference_values
from . import stats as _stats
from . import trial_checks as _trial_checks
from . import trial_runner as _trial_runner

RECORD = "needs/REFINEMENT_CHECK.json"
#: The numerical settings FI made finer before the study ran, and why.
FIRST_RECORD = ".fi/finer_before_the_run.json"
#: The most settings run again (each is one run per level of each numerical setting).
MAX_CELLS = 8
#: A result is converged when its numerical error is at most this share of its spread over the study, unless the plan
#: gives its own ``tolerance``.
DEFAULT_TOLERANCE = 0.05
#: The trials a simulation with random numbers runs at each level, each on the same seed at every level.
STOCHASTIC_TRIALS = 4
#: No trial with a value of a result is no loss while chance alone gives that at least this often, at the share of trials
#: the study itself has a value in.
NONE_BY_CHANCE = 0.05
#: The study's check, by one name in every line FI writes of it (the writer's note, FI's sentence in the Run paragraph,
#: the record's lines, the evidence gaps): a search's best design has a check at finer settings of its own
#: (core/optimum_check.py), and a second name for this one read as a third check.
STUDY_CHECK = "FI's check of the study's results at finer numerical settings"
#: The same check as the paper names it (:func:`run_sentence`).
_STUDY_CHECK_SAID = "The check of the study's results at finer numerical settings"
#: The same, with what it runs again, in the record's own lines.
CHECK_NAME = f"{STUDY_CHECK} (up to {MAX_CELLS} of its settings run again at finer values)"
#: Why an older FI did not judge a simulation with random numbers, as its records say it (FI now runs those too).
NOT_JUDGED_WHY = ("the simulation uses random numbers: the levels would differ by noise as well, and FI does not tell the "
                  "two apart here")


def settings(protocol: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The measurement's numerical settings, each with its ``levels`` (the study's value, then the finer ones) and the
    ``ratios`` from one level to the next: a measurement's ``protocol.numerical_settings``, or for a search with a first
    scan the search's own (``protocol.optimisation.numerical_settings``); ``{}`` for a search without a scan (its best
    designs have their own check: core/optimum_check.py) or none."""
    if not isinstance(protocol, dict):
        return {}
    block = protocol.get("optimisation")
    if block is not None:
        # A search's first scan is a measurement of its own (core/optimise_search.py::scan_grid): its results are run
        # again at the search's finer numerical settings too. The best designs have their own check (optimum_check).
        if not (isinstance(block, dict) and isinstance(block.get("grid"), dict) and block["grid"]):
            return {}
        raw = block.get("numerical_settings")
    else:
        raw = protocol.get("numerical_settings")
    out: dict[str, dict[str, Any]] = {}
    for name, item in (raw.items() if isinstance(raw, dict) else []):
        if not isinstance(item, dict) or not isinstance(item.get("search"), (int, float)) \
                or isinstance(item.get("search"), bool):
            continue
        finer, where = _optim.check_levels(item)
        levels = [item["search"], *finer]
        larger = str(item.get("finer") or "smaller") == "larger"
        ratios = [(b / a if larger else a / b) if a and b else None for a, b in zip(levels, levels[1:])]
        tol = item.get("tolerance")
        out[str(name)] = {"levels": levels, "ratios": ratios, "from": where,
                          "tolerance": float(tol) if isinstance(tol, (int, float)) and not isinstance(tol, bool)
                          and 0 < tol < 1 else DEFAULT_TOLERANCE}
    return out


def key(protocol: dict[str, Any] | None) -> str:
    """A fingerprint of what the check judged: the numerical settings and the study's settings (its grid, its parts and
    what each run goes through, a search's scan too). A change to one calls for the check again."""
    block = protocol.get("optimisation") if isinstance(protocol, dict) and isinstance(protocol.get("optimisation"), dict) \
        else {}
    study = {part: (protocol or {}).get(part) for part in ("grid", "sub_studies", "in_each_run", "constants",
                                                           "thresholds")} if isinstance(protocol, dict) else {}
    scan = {part: block.get(part) for part in ("grid", "sub_studies", "in_each_run", "fixed", "design_variables",
                                               "baseline")}
    return hashlib.sha256(json.dumps([settings(protocol), study, scan], sort_keys=True, default=str).encode(
        "utf-8")).hexdigest()


def next_finer(item: dict[str, Any], value: float) -> float | int | None:
    """The next value finer than ``value`` for one numerical setting: the plan's own nearest ``check`` value, else FI's
    rule (half; twice where larger is finer). ``None`` when there is none."""
    larger = str(item.get("finer") or "smaller") == "larger"
    named = [v for v in item.get("check") or [] if isinstance(v, (int, float)) and not isinstance(v, bool)
             and (v > value if larger else 0 < v < value)]
    if named:
        return min(named) if larger else max(named)
    finer, _where = _optim.check_levels({"search": value, "finer": item.get("finer")})
    return finer[0] if finer and finer[0] and finer[0] != value else None


def one_value(protocol: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The numerical settings of a measurement the study runs at ONE value of its grid, each as the plan has it: the ones
    whose value reaches the simulation with every setting, so FI can set another."""
    if not isinstance(protocol, dict) or isinstance(protocol.get("optimisation"), dict):
        return {}
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    raw = protocol.get("numerical_settings") if isinstance(protocol.get("numerical_settings"), dict) else {}
    return {name: raw[name] for name in settings(protocol) if grid.get(name) == [raw[name]["search"]]}


def with_values(protocol: dict[str, Any], values: dict[str, float]) -> dict[str, Any]:
    """The protocol with the study's value of each numerical setting in ``values`` changed wherever the protocol holds it
    under the setting's name (its grid, a part's held value, a check's condition). A known answer's own case is left as it
    is: it is a check of the code, not a setting of the study."""
    raw = protocol["numerical_settings"]
    old = {name: raw[name]["search"] for name in values}

    def moved(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: ([values[k]] if v == [old[k]] else values[k]) if k in values and not isinstance(v, (dict, bool))
                    and v in (old[k], [old[k]]) else moved(v) for k, v in o.items()}
        if isinstance(o, list):
            return [moved(v) for v in o]
        if isinstance(o, str):
            for name, v in values.items():
                o = re.sub(rf"(?<![\w.]){re.escape(name)}\s*=\s*{re.escape(str(old[name]))}(?!\w|\.\d)",
                           lambda m, n=name, x=v: f"{n}={x}", o)
        return o

    out = {k: v if k in ("oracles", "numerical_settings") else moved(v) for k, v in protocol.items()}
    out["numerical_settings"] = {name: _set_finer(item, values[name]) if name in values else item for name, item in raw.items()}
    return out


def _set_finer(item: dict[str, Any], value: float) -> dict[str, Any]:
    """One numerical setting at its new value, with as many finer values to check at as the plan gave (none given: FI's
    rule goes on from the new value)."""
    given = len(item.get("check") or []) if isinstance(item.get("check"), list) else 0
    levels: list[Any] = []
    while len(levels) < given and (finer := next_finer(item, levels[-1] if levels else value)) is not None:
        levels.append(finer)
    return {**{k: v for k, v in item.items() if k != "check"}, "search": value, **({"check": levels} if levels else {})}


def _numbers_of(probe: Any) -> set[str]:
    """The result names a timed setting's trials gave a number of (not-a-number and nothing do not count)."""
    return {name for t in getattr(probe, "trials", None) or [] if isinstance(t, dict)
            for name, v in _flat(t).items() if not math.isnan(v)}


def _shape(name: str) -> str:
    """A result's name with its numbers blanked: a name that carries a setting's value (``w_at_0p05``) changes with it."""
    return re.sub(r"\d+(?:p\d+)?", "#", name)


def lost_after_move(known: list[Any], now: list[Any], to: dict[str, Any]) -> list[str]:
    """The results the code gave a number of at the plan's value of a numerical setting FI then made finer (``to``: the
    new value of each) and gives none of at the new value, on the settings FI timed at both: FI's own record of the same
    setting at the old and the new value, not a reading of the code. A name counts only when it has no number at ANY of
    the paired settings now: a result that exists at one setting only is not lost by a move. A name with no number at the old
    value either has none by its definition and is not named; nor is a name that differs from one with a number now only by
    its numbers (it carries the setting's value). A pair counts only when the finer one finished and returned trials: a
    timing that ran past its allowance says nothing of what the code returns. Each probe has ``cell`` and ``trials``."""
    fresh = {_trial_runner.cell_key(p.cell): p for p in now}
    had: set[str] = set()
    has: set[str] = set()
    for p in known:
        where = {**p.cell, **to}
        if where == p.cell or (q := fresh.get(_trial_runner.cell_key(where))) is None or q.at_least or not q.trials:
            continue
        had |= _numbers_of(p)
        has |= _numbers_of(q)
    shapes = {_shape(n) for n in has}
    return sorted(n for n in had - has if _shape(n) not in shapes)


def still_lost(lost: list[str], now: list[Any]) -> list[str]:
    """Of the results named lost, those no timed setting now gives a number of."""
    has = set().union(*[_numbers_of(p) for p in now]) if now else set()
    shapes = {_shape(n) for n in has}
    return [n for n in lost if n not in has and _shape(n) not in shapes]


def before_the_change(quest_root: Path) -> dict[str, Any] | None:
    """The plan's parts as they were before FI made a numerical setting finer, from its record; ``None`` when none was, or
    when they are back in the plan."""
    try:
        record = json.loads((Path(quest_root) / FIRST_RECORD).read_text(encoding="utf-8"))
        return record.get("before") or None
    except (OSError, ValueError, AttributeError):
        return None


def as_planned(quest_root: Path, protocol: Any) -> Any:
    """The protocol with the plan's own numerical settings where FI made them finer for the study: what a known answer's
    case is filled up from. A known answer checks the code, with the tolerance and the cost the plan gave it at its own
    settings; at the study's finer ones a reference sum of a few seconds ran past two hours."""
    try:
        moved = json.loads((Path(quest_root) / FIRST_RECORD).read_text(encoding="utf-8")).get("moved") or {}
        raw = protocol["numerical_settings"]
        back = {n: m["from"] for n, m in moved.items() if raw[n]["search"] == m["to"]}
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return protocol
    return with_values(protocol, back) if back else protocol


def being_put_back(quest_root: Path) -> bool:
    """Whether a run stopped between taking the change back in the record and in the plan."""
    try:
        record = json.loads((Path(quest_root) / FIRST_RECORD).read_text(encoding="utf-8"))
        return bool(record.get("before")) and not record.get("moved")
    except (OSError, ValueError, AttributeError):
        return False


def first_sentence(quest_root: Path, protocol: dict[str, Any] | None = None) -> str:
    """What FI changed before the run, for its Run paragraph: each numerical setting the study ran finer than planned, and
    why, in a reader's words (:func:`_in_a_readers_words`). ``""`` when none was."""
    try:
        record = json.loads((Path(quest_root) / FIRST_RECORD).read_text(encoding="utf-8"))
        moved = record.get("moved") or {}
        said = [f"{_code(name)} from {m['from']:g} to {m['to']:g}" for name, m in moved.items()]
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return ""
    if not said:
        return ""
    left = [str(n) for n in record.get("lost_left") or []]
    gap = (f" The simulation gave no number of {_names(left, 3)} at the finer value, though it gave one at the plan's value "
           "(the same settings were run at both), so these are not measured in this study.") if left else ""
    tried = _count(record.get("settings_run")) or 0
    return _in_a_readers_words(
        f"Before the study ran, {tried or 'a few'} of its settings {'was' if tried == 1 else 'were'} tried at finer numerical "
        "settings. Results still moved by more than the tolerance, so the study ran finer than planned: "
        f"{', '.join(said)}.{gap}", protocol)


def not_findings(protocol: dict[str, Any] | None) -> set[str]:
    """The results the plan does not report as findings, by the role it gives them (:func:`core.contract.raw_roles`): kept
    for checking, a run's time, a reference. A finer value changes some of them by what they are (a run's time grows with
    it), so they never say whether the study is fine enough."""
    return {n for n, role in _contract.raw_roles(protocol).items() if role in ("diagnostic", "timing", "reference")}


def _judged(name: str, names: set[str], aside: set[str] | frozenset[str] = frozenset()) -> bool:
    """A headline result, or a headline result at one value compared inside each run (``speed=2: drag``), the names
    compared as the headline check compares them (``mean_width`` is ``Mean width``); every result when no headline is
    named. Never one of ``aside`` (:func:`not_findings`)."""
    own = {_criteria._key(name), _criteria._key(str(name).split(": ", 1)[-1])}
    if own & {_criteria._key(n) for n in aside}:
        return False
    return not names or bool(own & {_criteria._key(n) for n in names})


def _mean(metric: Any) -> float | None:
    values = metric.get("values") if isinstance(metric, dict) else None
    xs = [float(v) for v in values or [] if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    return sum(xs) / len(xs) if xs else None


def readers(cells: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """The records of the study's settings whose own runs may read the numerical setting ``name``: every one but those FI's
    record says never took its value (``never_read``; a record that does not say leaves its setting in). All of them when no
    setting reads it: the runs again then show that nothing does."""
    return [c for c in cells if not isinstance(c, dict) or name not in (c.get("never_read") or [])] or cells


def judged_there(protocol: dict[str, Any] | None, here: set[str], everywhere: set[str], names: set[str],
                 aside: set[str]) -> tuple[set[str], set[str], bool]:
    """``(the results judged, those never judged, whether they stand in for the headline ones)`` for a numerical setting
    whose settings measured the results ``here``, of the ones the study measured ``everywhere``. The headline results
    (``names``) where one is measured here. A numerical setting that touches none of them still has to be shown fine enough
    for what is computed with it: the declared results here that are reported, else the ones kept for checking or comparison
    (never a run's time)."""
    named = _headline_names(names, everywhere, aside)
    if here == everywhere or any(_judged(n, named, aside) for n in here):
        return names, aside, False
    roles = _contract.raw_roles(protocol)
    times = {n for n, role in roles.items() if role == "timing"}
    own = {n for m in here if _judged(n := str(m).split(": ", 1)[-1], set(), times)}
    if not own:
        return names, aside, False
    instead = {n for n in own if _judged(n, set(roles))} or own
    instead = {n for n in instead if _judged(n, set(), aside)} or instead
    return instead, {a for a in aside if a not in instead}, True


def _in_common(inside: list[dict[str, Any]], outside: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """The one setting of the study whose values tell the settings ``inside`` from those ``outside``, with its values inside:
    ``{"model": ["wave"]}``; ``{}`` when no single one does. The one with the fewest values."""
    found: list[tuple[int, str, list[Any]]] = []
    for axis in inside[0] if inside else ():
        mine = list(dict.fromkeys(_trial_runner._fmt(c.get(axis)) for c in inside))
        if not set(mine) & {_trial_runner._fmt(c.get(axis)) for c in outside}:
            found.append((len(mine), str(axis), mine))
    return {axis: values for _n, axis, values in sorted(found)[:1]}


def pick_cells(cells: list[dict[str, Any]], names: set[str], most: int = MAX_CELLS,
               aside: set[str] | frozenset[str] = frozenset()) -> list[dict[str, Any]]:
    """The settings to run again: for each headline result (``names``; every result when none is named), the setting
    where the study measured it lowest and the one where it was highest, then settings spread evenly over the study, at
    most ``most`` in all. ``cells``: the records of ``raw/trials.json``; a result computed at each value compared inside
    a run (a per-value record) picks the run setting it came from, lowest and highest over every value."""
    records = [c for c in cells if isinstance(c, dict) and isinstance(c.get("cell"), dict)]
    runs = [c for c in records if c.get("level") is None]
    picked: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(cell: dict[str, Any]) -> None:
        key = _trial_runner.cell_key(cell)
        if key not in seen and len(picked) < most:
            seen.add(key)
            picked.append(dict(cell))

    def run_setting(c: dict[str, Any]) -> dict[str, Any]:
        level = c.get("level") if isinstance(c.get("level"), dict) else {}
        return {k: v for k, v in c["cell"].items() if k not in level}

    every = sorted({str(n) for c in records for n in (c.get("metrics") or {})})
    # a headline named as no result is: every result the plan reports, then every result
    wanted = [n for n in every if _judged(n, names, aside)] or [n for n in every if _judged(n, set(), aside)] or every
    for name in wanted:
        scored = [(m, run_setting(c)) for c in records
                  if (m := _mean((c.get("metrics") or {}).get(name))) is not None]
        if scored:
            add(min(scored, key=lambda s: s[0])[1])
            add(max(scored, key=lambda s: s[0])[1])
    # Spread over the settings that measured a headline result: a setting of a part of the study that never returns one
    # (another kind of run) would judge nothing and read as a result lost.
    measured = [c for c in runs if any(_mean(m) is not None for n, m in (c.get("metrics") or {}).items() if n in wanted)]
    spread_over = measured or runs
    step = max(1, len(spread_over) // max(1, most))
    for c in spread_over[::step]:
        add(c["cell"])
    return picked


def spreads(cells: list[dict[str, Any]]) -> dict[str, float]:
    """``{result (record key and name): the largest minus the smallest value the study measured}``."""
    seen: dict[str, list[float]] = {}
    for c in cells:
        if not isinstance(c, dict):
            continue
        level = c.get("level")
        for name, metric in (c.get("metrics") or {}).items():
            m = _mean(metric)
            if m is not None:
                seen.setdefault(_result_name(level, name), []).append(m)
    return {k: max(v) - min(v) for k, v in seen.items()}


def _result_name(level: Any, name: str) -> str:
    """A result's name with the value it was computed at inside the run, when it was one (``speed=2: drag``)."""
    if isinstance(level, dict) and level:
        return f"{_in_run.level_key(level)}: {name}"
    return str(name)


def _flat(values: dict[str, Any]) -> dict[str, float]:
    """One run's numbers by result name (each value's numbers under the value's name), not-a-number kept."""
    out: dict[str, float] = {}
    for key, name, v in _in_run.flat("", values or {}):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{key}: {name}" if key else str(name)] = float(v)
    return out


def measured_at(cells: list[dict[str, Any]]) -> dict[str, dict[str, tuple[int, int]]]:
    """``{setting (its key): {result: (the study's trials with a number of it, the trials that ran to the end)}}`` for the
    results the study's own runs gave a number of there, named as :func:`_flat` names them. A
    result the study has no number of at a setting (it does not exist there, or no run reached it) has nothing the paper
    prints there, so nothing is lost when the runs at finer values give none either."""
    out: dict[str, dict[str, tuple[int, int]]] = {}
    for c in cells:
        if not isinstance(c, dict) or not isinstance(c.get("cell"), dict):
            continue
        level = c.get("level") if isinstance(c.get("level"), dict) else {}
        here = out.setdefault(_trial_runner.cell_key({k: v for k, v in c["cell"].items() if k not in level}), {})
        for name, metric in (c.get("metrics") or {}).items():
            if _mean(metric) is not None:
                values = metric["values"]
                here[_result_name(level, name)] = (sum(_trial_checks.kind_of(v) == "value" for v in values),
                                                   max(int(c.get("ok") or 0), len(values)))
    return out


def _headline_names(names: set[str] | None, seen: set[str], aside: set[str] | frozenset[str]) -> set[str]:
    """``names``, or none when the headline is named as no result of ``seen``: then every result is judged, never none."""
    return names if names and any(_judged(n, names, aside) for n in seen) else set()


def more_trials(levels: list[list[dict[str, float]]], known: dict[str, tuple[int, int]], names: set[str]) -> int:
    """How many more trials a setting runs at every level so that each of its judged results (``names``) the study has a value
    of in only some trials has one in :data:`STOCHASTIC_TRIALS` of them: by the study's share of the trials with a value
    (``known``, :func:`measured_at`) and by what the trials so far (``levels``) gave, never past the trials the study ran
    there. 0 when none is short, and for a result the study itself has in a single trial (nothing would show its scatter)."""
    ran, total = min(len(level) for level in levels), 0
    for name in names:
        with_value, finished = known.get(name, (0, 0))
        if not 2 <= with_value < finished:
            continue
        have = sum(any(_trial_checks.kind_of(level[t].get(name)) == "value" for level in levels) for t in range(ran))
        if have < STOCHASTIC_TRIALS:
            total = max(total, min(finished, max(
                math.ceil(STOCHASTIC_TRIALS * finished / with_value),
                ran + _mc.trials_to_start(STOCHASTIC_TRIALS, have, ran))))
    return max(0, total - ran)


def judge(setting: dict[str, Any], runs: dict[str, list[dict[str, float]]], spread: dict[str, float],
          names: set[str] | None = None, had: dict[str, dict[str, tuple[int, int]]] | None = None,
          aside: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
    """The verdict on one numerical setting. ``runs``: for each setting run again (by its key), what each level returned
    (the study's value first). ``spread``: each result's spread over the study. ``names``: the headline results, the
    only ones judged (every result when none is named); every result counts for whether anything changed. ``had``:
    :func:`measured_at`; a result the study has no number of at a setting is not lost there. ``aside``: results never judged
    (:func:`not_findings`), whatever the headline names; they still count for whether anything changed."""
    results: list[dict[str, Any]] = []
    changed = False
    returned = {n for levels in runs.values() for level in levels for n in level}
    names = _headline_names(names, returned | set(spread), aside)
    # The headline results the study measured or another setting returned: each setting run again must return one.
    expected = sorted(n for n in returned | set(spread) if _judged(n, names or set(), aside))
    for cell_key, levels in runs.items():
        if expected and not any(_judged(n, names or set(), aside) for level in levels for n in level):
            # No headline number at any level (the levels returned nothing, or only other results): adding nothing
            # would let the others carry the verdict, so each expected headline result is lost for this setting.
            for name in (n for n in expected if _expected_at(n, cell_key, had)):
                results.append({"setting": cell_key, "result": name, "values": [None] * len(levels), "status": "lost",
                                "how": f"the setting returned no `{name}` at any level"})
        for name in sorted({n for level in levels for n in level}):
            values = [level.get(name) for level in levels]
            finite = [v is not None and math.isfinite(v) for v in values]
            if not any(finite):
                if _judged(name, names or set(), aside) and _expected_at(name, cell_key, had):  # a headline result with no number at any level is not judged, never passed
                    results.append({"setting": cell_key, "result": name, "values": values, "status": "lost",
                                    "how": "it has no number at any level"})
                continue
            if len(set(json.dumps(v) for v in values)) > 1:
                changed = True
            if not _judged(name, names or set(), aside):
                continue
            if not all(finite):
                results.append({"setting": cell_key, "result": name, "values": values, "status": "lost",
                                "how": "it has a value at one level and none at another"})
                continue
            finest = _optimum.numerical_error(values, setting["ratios"])
            # The paper's numbers are the study's value (the first level): its error is how far it is from the finest
            # level, plus what the finest level may still be off by.
            error = None if finest.get("error") is None else abs(values[0] - values[-1]) + finest["error"]
            scale, against = spread.get(name) or 0.0, "spread"
            if scale <= 1e-6 * max(abs(v) for v in values):
                # A result the study never moves (its spread is nothing, or round-off): there is no spread to judge
                # by, so its own value is the scale.
                scale, against = abs(values[-1]), "value"
            share = (error / scale) if error is not None and scale > 0 else None
            tiny = error is not None and error <= 1e-12 * (1.0 + abs(values[-1]))
            ok = tiny or (share is not None and share <= setting["tolerance"])
            results.append({"setting": cell_key, "result": name, "values": values, "error": error,
                            "error_at_finest": finest.get("error"), "share_of_spread": share, "against": against,
                            "how": finest.get("how"), "status": "converged" if ok else "not_converged"})
    if not results:
        return {"verdict": "not_run", "results": [], "why": "no setting could be run again at the finer levels"}
    if not changed and not any(r["status"] == "lost" for r in results):
        return {"verdict": "no_effect", "results": results,
                "why": "every result was the very same number at every level: the refinement checked nothing (the code "
                       "may not read this setting)"}
    bad = [r for r in results if r["status"] != "converged"]
    return {"verdict": "not_converged" if bad else "converged", "results": results,
            "worst": max(results, key=lambda r: (r["status"] != "converged", r.get("share_of_spread") or 0.0))}


def _noise(r: dict[str, Any]) -> float | None:
    """The 95% margin of the change a result's paired trials show (its standard error times the t value for that many
    trials: with 4 trials 3.18, not 2); ``None`` with fewer than two trials, which cannot tell a change from noise."""
    se, trials = r.get("se"), r.get("trials", STOCHASTIC_TRIALS)
    if not isinstance(se, (int, float)) or not isinstance(trials, int) or trials < 2:
        return None
    return _stats._t95(trials - 1) * float(se)


def _expected_at(name: str, cell_key: str, had: dict[str, dict[str, tuple[int, int]]] | None) -> bool:
    """Whether the study has a number of ``name`` at the setting, so that a run giving none has lost it; yes when the
    study's record does not say."""
    return not had or cell_key not in had or name in had[cell_key]


def judge_trials(setting: dict[str, Any], runs: dict[str, list[list[dict[str, float]]]], spread: dict[str, float],
                 names: set[str] | None = None, had: dict[str, dict[str, tuple[int, int]]] | None = None,
                 aside: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
    """The verdict on one numerical setting of a simulation with random numbers. ``runs``: for each setting run again (by
    its key), for each level (the study's value first) the trials' results, trial ``t`` on the same seed at every level,
    so trial ``t`` is paired across levels. A result is judged on its mean over the trials at each level as :func:`judge`
    judges it, and the trial-by-trial differences between the study's level and the finest give the standard error
    (``se``) of that gap: ``converged`` when the error plus its 95% margin (:func:`_noise`) is within the tolerance,
    ``not_converged`` when the error less that margin is beyond it, else ``undecided`` (told from noise by neither), as is
    a result fewer than two trials have. ``had``, ``aside``: as :func:`judge`.

    Judged on the trials that have the result (``trials`` at every level, of the ``trials_run``; ``no_value``: those that
    have it at none, which is no failed trial). A trial that has it at one level and not at another changed with the
    setting (``changed``) and moves the mean of the levels where it has it: when those are more than the tolerance's share of the trials that have it at all, the levels no
    longer compare the same trials and the result is ``lost``, as it is when a trial gave an infinite number, or when no
    trial has it at any level though the study's own share of trials with it says some of so many should."""
    results: list[dict[str, Any]] = []
    changed: set[str] = set()  # the results a finer value moved in some trial
    returned = {n for levels in runs.values() for level in levels for trial in level for n in trial}
    names = _headline_names(names, returned | set(spread), aside)
    expected = {n for n in returned | set(spread) if _judged(n, names, aside)}
    for cell_key, levels in runs.items():
        here = {n for level in levels for trial in level for n in trial}
        known = (had or {}).get(cell_key)
        # A result the trials leave out has no value there, as one they give as not a number: those the study has here are
        # looked for too (every headline result, when the setting returned none and the study's record does not say).
        here |= {n for n in expected if n in known} if known is not None else set() if here & expected else expected
        for name in sorted(here):
            per = [[trial.get(name) for trial in level] for level in levels]  # [level][trial]
            count = min(len(level) for level in per)
            kinds = [[_trial_checks.kind_of(level[t]) for level in per] for t in range(count)]
            if any(set(k) != {"none"} and len({json.dumps(level[t]) for level in per}) > 1 for t, k in enumerate(kinds)):
                changed.add(name)
            if name not in expected:
                continue
            kept = [t for t, k in enumerate(kinds) if set(k) == {"value"}]
            none = sum(set(k) == {"none"} for k in kinds)
            moved = count - len(kept) - none
            entry = {"setting": cell_key, "result": name, "values": [None] * len(levels), "trials": len(kept),
                     "trials_run": count, "no_value": none}
            if not kept and not moved:
                if not _expected_at(name, cell_key, had):
                    continue
                with_value, finished = (known or {}).get(name, (1, 1))
                # So few trials that none having it is what the study's own share leads to expect: not compared, not lost.
                few = (1 - with_value / finished) ** count > NONE_BY_CHANCE
                results.append({**entry, "status": "undecided" if few else "lost", "how": "it has no number at any level"})
                continue
            if any("unusable" in k for k in kinds):
                results.append({**entry, "status": "lost", "how": "a trial gave an infinite number"})
                continue
            if moved > setting["tolerance"] * (count - none):
                results.append({**entry, "changed": moved, "status": "lost",
                                "how": "it has a value at one level and none at another"})
                continue
            # The study's number at a level is the mean of the trials that have a value there, so that is what is compared: a
            # trial that gained or lost its value moves it, and counts as that mean at the level where it has none.
            per = [[level[t] for t, k in enumerate(kinds) if set(k) != {"none"}] for level in per]
            own = [[v for v in level if _trial_checks.kind_of(v) == "value"] for level in per]
            values = [sum(level) / len(level) for level in own]
            per = [[mean if _trial_checks.kind_of(v) == "none" else v for v in level] for level, mean in zip(per, values)]
            finest = _optimum.numerical_error(values, setting["ratios"])
            error = None if finest.get("error") is None else abs(values[0] - values[-1]) + finest["error"]
            diffs = [a - b for a, b in zip(per[0], per[-1])]
            se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) >= 2 else None
            margin = _noise({"se": se, "trials": len(kept)})
            scale, against = spread.get(name) or 0.0, "spread"
            if scale <= 1e-6 * max(abs(v) for v in values):
                scale, against = abs(values[-1]), "value"
            share = (error / scale) if error is not None and scale > 0 else None
            allowed = setting["tolerance"] * scale
            tiny = error is not None and error <= 1e-12 * (1.0 + abs(values[-1]))
            if margin is None:
                status = "undecided"
            elif tiny or (error is not None and error + margin <= allowed):
                status = "converged"
            elif error is None or error - margin > allowed:
                status = "not_converged"
            else:
                status = "undecided"
            results.append({**entry, **({"changed": moved} if moved else {}), "values": values, "error": error, "se": se,
                            "error_at_finest": finest.get("error"), "share_of_spread": share,
                            "against": against, "how": finest.get("how"), "status": status})
    if not results:
        return {"verdict": "not_run", "results": [], "why": "no setting could be run again at the finer levels"}
    # (a result no setting could compare may read the setting: that nothing else changed says nothing of it)
    compared = {r["result"] for r in results if r["trials"]}
    if not changed and compared.issuperset(r["result"] for r in results) and not any(r["status"] == "lost" for r in results):
        return {"verdict": "no_effect", "results": results,
                "why": "every result was the very same number in every trial at every level, on the same seeds: the "
                       "refinement checked nothing (the code may not read this setting)"}
    # Every trial compared gave the very same number of a result at every value, while another result moved: the numerical
    # setting does not reach it, so a setting where too few of the trials run again have a value of it leaves nothing open.
    compared = {r["result"] for r in results if r["trials"] >= 2}
    free = [r for r in results if changed and r["status"] == "undecided" and r["trials"] < 2
            and r["result"] in compared - changed]
    set_aside = {id(r) for r in free}
    results = [r for r in results if id(r) not in set_aside]
    bad = [r for r in results if r["status"] not in ("converged", "undecided")]
    verdict = ("not_converged" if bad else "undecided" if any(r["status"] == "undecided" for r in results)
               else "converged")
    return {"verdict": verdict, "results": results, **({"unmoved_elsewhere": [
        {k: r[k] for k in ("setting", "result", "trials", "trials_run")} for r in free]} if free else {}),
            "worst": max(results, key=lambda r: (r["status"] != "converged", r.get("share_of_spread") or 0.0))}


async def run(executor: Any, python: Path | str, quest_root: Path, protocol: dict[str, Any], *, deterministic: bool,
              timeout_s: int, env: dict[str, str] | None, thresholds: dict[str, Any] | None,
              in_each_run: dict[str, list[Any]] | None, names: set[str], at_once: int = 1,
              progress: Callable[[str], None] | None = None,
              measured: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run the settings :func:`pick_cells` chooses, among those that read it (:func:`readers`), again at every level of each
    numerical setting and judge them:
    ``at_once`` settings beside each other, ``progress`` told one plain line as each setting is done. ``measured``: the
    settings to choose from, in the form of ``raw/trials.json``'s ``cells`` (default: the study's own)."""
    from . import run_estimate as _estimate  # one setting through the harness, outside FI's record (as when timed)

    quest_root = Path(quest_root)
    wanted = settings(protocol)
    record: dict[str, Any] = {"code_sha256": _hidden.code_sha(quest_root), "key": key(protocol), "settings": {}}
    if not wanted:
        return {**record, "status": "none"}
    try:
        cells = measured if measured is not None else json.loads(
            (quest_root / "raw" / "trials.json").read_text(encoding="utf-8")).get("cells") or []
    except (OSError, ValueError, AttributeError):
        cells = []
    # a theory value the code writes out has no fineness to judge, by FI's own record of it
    aside = not_findings(protocol) | _reference_values.formula_values(protocol, cells)
    spread, had = spreads(cells), measured_at(cells)
    parts: dict[str, dict[str, Any]] = {}  # each numerical setting: its settings to run again, and what is judged there
    for name in wanted:
        own = readers(cells, name)
        near = spreads(own) if len(own) < len(cells) else spread
        there = {n: v for n, v in spread.items() if n in near}
        judged, never, instead = judged_there(protocol, set(there), set(spread), names, aside)
        parts[name] = {"chosen": pick_cells(own, judged, aside=never), "names": judged, "aside": never, "spread": there}
        if len(own) < len(cells):
            reads = {id(c) for c in own}
            runs = [c for c in cells if isinstance(c, dict) and isinstance(c.get("cell"), dict) and c.get("level") is None]
            whole = [[c["cell"] for c in runs if (id(c) in reads) is side] for side in (True, False)]
            parts[name]["read"] = {"read_in": len(whole[0]), "of_settings": sum(map(len, whole)), "where": _in_common(*whole),
                                   **({} if all("never_read" in c for c in runs) else {"not_all_said": True}),
                                   **({"instead_of_headline": True} if instead else {})}
    # Each setting chosen is run at the study's level, then at each finer one (a level that fails ends that setting: a
    # finer one would cost more and could not be judged), and the settings run beside each other like the study's own
    # settings: ``at_once`` at a time, fewer when the computer's memory would not hold them (core/execution.py).
    slots = max(1, int(at_once or 1))
    gate = _execution.SettingsGate(slots)
    run_env = _execution.threads_beside(env, slots, _execution.quest_cores(executor)) if slots > 1 else env
    # Each run from a copy of the code outside the quest folder, giving back only the result file FI named: runs beside
    # each other never read or remove what another wrote, and none of them changes the study's own files
    # (core/outside_run.py; the study's shared folder of kept values is shared as the study's own settings share it).
    box = _outside.OutsideExecutor(executor, quest_root, only_named=True)
    # The time is shared by what is left: a finer level costs more than the study's own, and gets what the coarser runs
    # did not use (one equal share each would run out first at the finest level). With n runs running together (as many
    # as the memory lets run now, not the slots asked for), each may take n shares, never past the end.
    left = sum(len(s["levels"]) * max(1, len(parts[n]["chosen"])) for n, s in wanted.items())
    deadline = time.monotonic() + timeout_s
    jobs = [(name, k, cell) for name in wanted for k, cell in enumerate(parts[name]["chosen"])]
    got_by: dict[tuple[str, int], list[Any]] = {}
    took: dict[tuple[str, int], list[float]] = {}
    costs: dict[tuple[str, int], list[Any]] = {}  # what each level cost: the first trials' own timing
    failed_by: dict[tuple[str, int], str] = {}
    finished = 0
    started = time.monotonic()

    async def at_level(name: str, cell: dict[str, Any], level: Any, each: int, run_name: str, first: int = 0,
                       trials: int = STOCHASTIC_TRIALS) -> tuple[Any, str]:
        """One setting at one level, in ``each`` seconds: ``trials`` trials from number ``first`` on (one run without random
        numbers). ``(the timed run, "")``, or ``(None, why)`` when it failed, or a run that did not finish and why ``""``."""
        # Each run its own files (the name): runs beside each other would overwrite one another's. With random numbers: the
        # same trials at every level, trial t on the same seed (the seeds come from the setting without the numerical
        # setting being refined).
        more = {} if deterministic else {
            "seed_key": _trial_runner.cell_key({c: v for c, v in cell.items() if c != name}), "fixed_trials": trials,
            **({"first_trial": first} if first else {})}
        try:
            probe, why = await _estimate._time_one(
                box, python, quest_root, "code/simulate.py", {**cell, name: level}, runs=1 if deterministic else trials,
                deterministic=deterministic, timeout_s=each, env=run_env, thresholds=thresholds,
                in_each_run=in_each_run, name=run_name, **more)
        except Exception as e:  # noqa: BLE001 -- one setting that could not be run is that setting's gap
            return None, f"FI could not run it ({e!r})"
        if probe is not None:
            gate.note(probe.peak_mb)
        return probe, why

    async def one(j: int, name: str, k: int, cell: dict[str, Any]) -> None:
        nonlocal left, finished
        setting = wanted[name]
        got: list[Any] = []
        cost: list[Any] = []
        for i, level in enumerate(setting["levels"]):
            probe, why = None, ""
            async with gate.slot():
                remaining = deadline - time.monotonic()
                left -= 1
                if remaining < 5:
                    why = "the time for this check ran out before it started"
                else:
                    # The runs that will run together: the slots, no more than the settings not yet done, and once
                    # a run's memory is known no more than the memory holds (core/execution.py at_once_for_memory).
                    lanes = _execution.at_once_for_memory(min(slots, max(1, len(jobs) - finished)), gate.per_setting_mb)
                    each = max(5, min(int(remaining), int(remaining * max(1, lanes) / max(1, left + 1))))
                    probe, why = await at_level(name, cell, level, each, f"refine_{j}_{i}")
            if probe is None or probe.at_least or not probe.trials \
                    or (not deterministic and len(probe.trials) < STOCHASTIC_TRIALS):
                failed_by[(name, k)] = f"{_trial_runner.cell_key(cell)} at {name}={level}: {why or 'did not finish in time'}"
                left -= len(setting["levels"]) - i - 1
                break
            got.append([_flat(t) for t in probe.trials] if not deterministic else _flat(probe.trials[0]))
            cost.append(probe)
        if len(got) == len(setting["levels"]):
            got_by[(name, k)] = got
            took[(name, k)] = [float(p.seconds) for p in cost]
            costs[(name, k)] = cost
        finished += 1
        if progress is not None:
            try:
                progress(f"{finished} of {len(jobs)} setting(s) run again at the finer numerical settings "
                         f"({(time.monotonic() - started) / 60:.0f} min so far)")
            except Exception:  # noqa: BLE001 -- a line not written never stops the check
                pass

    short_of = 0  # the settings that still wait for their further trials, or run them

    async def further(j: int, name: str, k: int, cell: dict[str, Any], known: dict[str, tuple[int, int]],
                      judged: set[str]) -> None:
        """More trials of one setting, the same at every level, while a judged result only some trials have a value of is
        short of :data:`STOCHASTIC_TRIALS` of them (:func:`more_trials`) and its share of the time left holds them. A batch
        counts only when every level finished it."""
        nonlocal short_of
        got, cost = got_by[(name, k)], costs[(name, k)]
        starts, trial_s = sum(p.fixed_s or 0.0 for p in cost), sum(p.per_trial_s or 0.0 for p in cost)
        try:
            while extra := more_trials(got, known, judged):
                first, batch = len(got[0]), []
                async with gate.slot():
                    lanes = _execution.at_once_for_memory(min(slots, max(1, short_of)), gate.per_setting_mb)
                    share_s = (deadline - time.monotonic()) * min(1.0, lanes / max(1, short_of))
                    # Half of the share: what the trials cost beside others is not known, and a batch cut short is lost.
                    extra = min(extra, int((share_s / 2 - starts) / trial_s) if trial_s > 0 else extra)
                    if share_s < 5 or extra < 1:
                        return
                    until = time.monotonic() + share_s
                    for i, level in enumerate(wanted[name]["levels"]):
                        probe, why = await at_level(name, cell, level, max(1, int(until - time.monotonic())),
                                                    f"refine_more_{j}_{i}_{first}", first, extra)
                        if probe is None:  # it failed, or FI could not run it: as in the first trials
                            failed_by[(name, k)] = f"{_trial_runner.cell_key(cell)} at {name}={level}: {why}"
                            del got_by[(name, k)], took[(name, k)]
                            return
                        if probe.at_least or len(probe.trials) < extra:
                            return
                        batch.append([_flat(t) for t in probe.trials])
                got_by[(name, k)] = got = [[*level, *new] for level, new in zip(got, batch)]
        finally:
            short_of -= 1

    try:
        async with asyncio.TaskGroup() as group:
            for j, (name, k, cell) in enumerate(jobs):
                group.create_task(one(j, name, k, cell))
        if not deterministic:
            # Only now: no setting's own first trials ever wait for another's further ones. The shortest first.
            judged_of: dict[str, set[str]] = {}
            for name, part in parts.items():
                seen = {n for (of, _k), got in got_by.items() if of == name for level in got for trial in level for n in trial} \
                    | set(part["spread"])
                named = _headline_names(part["names"], seen, part["aside"])  # once: it reads every result's name
                judged_of[name] = {n for n in seen if _judged(n, named, part["aside"])}
            short = []
            for j, (name, k, cell) in enumerate(jobs):
                known = had.get(_trial_runner.cell_key(cell)) or {}
                if (name, k) in got_by and (n := more_trials(got_by[(name, k)], known, judged_of[name])):
                    short.append((n * sum(p.per_trial_s or 0.0 for p in costs[(name, k)]), j, name, k, cell, known))
            short_of = len(short)
            async with asyncio.TaskGroup() as group:
                for _cost, j, name, k, cell, known in sorted(short, key=lambda s: s[:2]):
                    group.create_task(further(j, name, k, cell, known, judged_of[name]))
    finally:
        # What a run stopped for its time beside others left in the shared folder (a lock, a half-written file).
        await box.settle()
    for name, setting in wanted.items():
        # In the order the settings were chosen, whichever finished first.
        part = parts[name]
        chosen = part["chosen"]
        runs = {_trial_runner.cell_key(cell): got_by[(name, k)] for k, cell in enumerate(chosen) if (name, k) in got_by}
        failed = [failed_by[(name, k)] for k in range(len(chosen)) if (name, k) in failed_by]
        verdict = (judge if deterministic else judge_trials)(setting, runs, part["spread"], part["names"], had, part["aside"])
        record["settings"][name] = {"levels": setting["levels"], "from": setting["from"],
                                    "tolerance": setting["tolerance"], "settings_run": len(runs),
                                    "settings_chosen": len(chosen), "not_run": len(failed), **part.get("read", {}),
                                    "seconds": [round(sum(x), 3) for x in zip(*(
                                        took[(name, k)] for k in range(len(chosen)) if (name, k) in took))],
                                    **({} if deterministic else {"trials": STOCHASTIC_TRIALS, "most_trials": max(
                                        (len(got[0]) for got in runs.values()), default=STOCHASTIC_TRIALS)}),
                                    **({"could_not_run": failed[:5]} if failed else {}), **verdict}
    verdicts = {s["verdict"] for s in record["settings"].values()}
    partial = any(s.get("not_run") for s in record["settings"].values())
    record["status"] = "converged" if verdicts == {"converged"} and not partial else "gaps"
    return record


def write(quest_root: Path, record: dict[str, Any]) -> None:
    path = Path(quest_root) / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")


def read(quest_root: Path) -> dict[str, Any]:
    try:
        data = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _plain(value: float | None) -> str:
    return "none" if value is None or not math.isfinite(value) else f"{value:.4g}"


def lines(record: dict[str, Any]) -> list[str]:
    """One plain sentence per numerical setting, for run.log and the evidence (the quality report); the paper's
    sentence is :func:`run_sentence`'s."""
    out: list[str] = []
    if record.get("status") == "not_judged":
        # A record an older FI wrote for a simulation with random numbers (FI now runs those too). Named for what it is:
        # this one check did not run. A search's check of its best design runs at finer settings by
        # itself (core/optimum_check.py), and "the numerical settings were not run again" read as if nothing had: one
        # paper said so, and the claim check called the sentence unsupported.
        return [f"{CHECK_NAME} did not run: {record.get('why')}"]
    for name, s in (record.get("settings") or {}).items():
        levels = ", ".join(_plain(v) for v in s.get("levels") or [])
        verdict = s.get("verdict")
        part = (f"; {s['not_run']} of the {s.get('settings_chosen')} setting(s) chosen could not be run again: "
                + "; ".join(s.get("could_not_run") or []) if s.get("not_run") and verdict != "not_run" else "")
        same = f" with the same {_trials_said(s)} trials at each level" if s.get("trials") else ""
        few, unsure = _undecided_of(s)
        part = "".join(f"; {r['result']} at {r['setting']} has a value in only {r.get('trials') or 0} of the "
                       + (f"{r['trials_run']} " if r.get("trials_run") else "")
                       + "trials run again, too few to compare" for r in few[:4]) \
            + (f"; {len(few) - 4} more likewise" if len(few) > 4 else "") + _partly_said(s) + part
        part += "".join(f"; {r['result']} at {r['setting']} has a value in only {r['trials']} of the {r['trials_run']} trials run "
                        "again, and changed in no trial of any other setting" for r in (s.get("unmoved_elsewhere") or [])[:4])
        part += "".join(f"; {x}" for x in _where_read({name: s}, plain=True))
        if verdict == "undecided" and not unsure:
            out.append(f"`{name}` run again at finer values ({levels}){same}: {len(few)} result(s) could not be compared{part}")
        elif verdict == "undecided":
            shown = "; ".join(
                f"{r['result']} at {r['setting']}: " + ", ".join(_plain(v) for v in r.get("values") or [])
                + (f" (numerical error of the study's value {_plain(r['share_of_spread'] * 100)}% of its "
                   + ("spread" if r.get("against") != "value" else "value, which the study never moves")
                   + f", give or take {_plain(2 * (r.get('se') or 0) / (r.get('error') or 1) * r['share_of_spread'] * 100)}% "
                   "from the trials' own scatter)" if isinstance(r.get("share_of_spread"), (int, float))
                   and r.get("error") else "")
                for r in unsure[:4])
            out.append(f"`{name}` run again at finer values ({levels}){same}: {len(unsure)} result(s) could not be told "
                       f"from noise: {shown}{part}")
        elif verdict == "converged":
            worst = s.get("worst") or {}
            out.append(f"`{name}` run again at finer values ({levels}){same} at {s.get('settings_run')} setting(s): every result "
                       f"is converged (the largest numerical error of the study's value is "
                       f"{_plain((worst.get('share_of_spread') or 0) * 100)}% of that result's spread over the study, "
                       f"within {s.get('tolerance', 0) * 100:g}%){part}")
        elif verdict == "no_effect":
            out.append(f"`{name}` run again at finer values ({levels}): {s.get('why')}{part}")
        elif verdict == "not_run":
            out.append(f"`{name}` could not be run again at finer values ({levels}): "
                       + "; ".join(s.get("could_not_run") or [s.get("why") or ""]))
        else:
            bad = [r for r in s.get("results") or [] if r.get("status") not in ("converged", "undecided")]
            shown = "; ".join(
                f"{r['result']} at {r['setting']}: " + ", ".join(_plain(v) for v in r.get("values") or [])
                + (_missing(r) if r.get("status") == "lost" else
                   (f" (numerical error of the study's value {_plain(r['share_of_spread'] * 100)}% of "
                    + ("its spread" if r.get("against") != "value" else "its value, which the study never moves") + ")"
                    if isinstance(r.get("share_of_spread"), (int, float)) else
                    (f" (numerical error of the study's value {_plain(r['error'])}, with no spread or value to "
                     "compare it with)" if isinstance(r.get("error"), (int, float)) else
                     " (its numerical error could not be estimated)")))
                for r in bad[:4])
            also = (f"; {len(unsure)} more could not be told from noise: "
                    + ", ".join(f"{r['result']} at {r['setting']}" for r in unsure[:4])) if unsure else ""
            out.append(f"`{name}` run again at finer values ({levels}){same}: {_bad_count(bad)}: {shown}{also}{part}")
    return out


def _undecided_of(s: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The undecided results of one numerical setting's record: those fewer than two of the trials run again have a value
    of, so nothing could be compared, and those whose change the trials' scatter hides."""
    rows = [r for r in s.get("results") or [] if isinstance(r, dict) and r.get("status") == "undecided"]
    few: list[dict[str, Any]] = []
    unsure: list[dict[str, Any]] = []
    for r in rows:
        (few if isinstance(r.get("trials"), int) and r["trials"] < 2 else unsure).append(r)
    return few, unsure


def _partly(s: dict[str, Any]) -> list[dict[str, Any]]:
    """The results of one numerical setting's record judged on the trials that have a value of them, not on all."""
    return [r for r in s.get("results") or [] if isinstance(r, dict) and r.get("no_value") and (r.get("trials") or 0) >= 2
            and r.get("status") != "lost"]


def _partly_said(s: dict[str, Any]) -> str:
    rows = _partly(s)
    shown = ", ".join(f"{r['result']} at {r['setting']} in {r['trials']} of {r.get('trials_run')}" for r in rows[:4])
    return (f"; compared on the trials that have a value, in the others it has none (not failed trials): {shown}"
            + (f" and {len(rows) - 4} more" if len(rows) > 4 else "")) if rows else ""


def _trials_said(s: dict[str, Any]) -> str:
    """How many trials ran at every level: one number, or from the fewest to the most (a result only some trials have a
    value of needs more of them)."""
    first, most = _count(s.get("trials")) or 0, _count(s.get("most_trials")) or 0
    return f"{first} to {most}" if most > first else str(first)


def _missing(result: dict[str, Any]) -> str:
    """What a lost result is missing, from its values: a number at every level, or at some."""
    if result.get("changed"):
        return (f" (in {result['changed']} of the {result['trials_run'] - result['no_value']} trials with a value it has one "
                "at one level and none at another)")
    if "infinite" in str(result.get("how")):
        return " (a trial gave an infinite number)"
    values = result.get("values") or []
    if not any(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return " (has no number at any level)"
    return " (has a value at one level and none at another)"


def _bad_count(bad: list[dict[str, Any]]) -> str:
    """How many results of a setting are not shown converged. A result with a number missing at a level is counted
    apart: it stays not converged in the verdict, but no number of it was shown off, so FI never calls it "not
    converged" in its own words (a paper said a check found results not converged where only values were missing)."""
    lost = sum(1 for r in bad if r.get("status") == "lost")
    off = len(bad) - lost
    missing = f"{lost} result(s) could not be shown converged (a number is missing at one level or more)"
    if not lost:
        return f"{off} result(s) are not converged"
    return missing if not off else f"{off} result(s) are not converged and {missing}"


#: What the writer's note says in place of asking for a sentence on this check: FI states it (:func:`run_sentence`).
RUN_POINTER = ("FI's Run paragraph (the {{run_facts}} block) states this check and its outcome in FI's own words; do not "
               "state this check's outcome or its details yourself.")


def _facts(quest_root: Path, protocol: dict[str, Any] | None) -> tuple[str, str, dict[str, Any]] | None:
    """``(kind, header, record)`` of this check for the code and settings that ran, ``kind`` one of ``other`` (a record
    made on other code or other settings), ``not_run``, ``ran`` (the header then says whether every headline result was
    shown converged) and ``none_run`` (no setting could be run again). ``None`` with no numerical settings, no record,
    a record with no line, or one not in FI's shape (its settings not a mapping of mappings). One producer for the writer's note (:func:`write_note`) and FI's sentence
    (:func:`run_sentence`)."""
    if not settings(protocol) or not (record := read(quest_root)):
        return None
    if not _hidden.same_code(record.get("code_sha256"), quest_root) or record.get("key") != key(protocol):
        return ("other", f"There is no record of {STUDY_CHECK} for the code and settings that ran ({RECORD} holds one "
                "made on other code or other settings).", record)
    try:
        if not isinstance(record.get("settings", {}), dict) or not lines(record):
            return None
    except (AttributeError, TypeError, KeyError):  # not FI's shape of the record: FI says nothing of it, as of none
        return None
    if record.get("status") == "not_judged":
        return "not_run", f"{STUDY_CHECK} did not run ({RECORD}).", record
    if any(s.get("verdict") != "not_run" for s in (record.get("settings") or {}).values()):
        what = _what(record["settings"])
        outcome = (f"The numerical error of every {what} was within this check's own tolerance; whether a limit the "
                   "topic sets is met is read from the study's results." if record.get("status") == "converged"
                   else f"Not every {what} was shown converged at the finer settings.")
        return ("ran", f"FI ran the headline results again at finer numerical settings ({RECORD}). This is "
                f"{STUDY_CHECK}. {outcome}", record)
    return "none_run", f"{STUDY_CHECK} could not run any setting again ({RECORD}).", record


def write_note(quest_root: Path, protocol: dict[str, Any] | None) -> str:
    """What the writer is told about this check, from its record (``""`` with no numerical settings or no record):
    which check it is, whether it ran and what it showed in one phrase, that FI's Run paragraph states it
    (:func:`run_sentence`), and nothing of a record made on other code or other settings (:func:`evidence_gaps`'s
    tests). The writer is not asked for a sentence on it: asked, it dropped which check it meant, and with a search FI's
    section states the best design's own check (:func:`_other_check`)."""
    if (got := _facts(quest_root, protocol)) is None:
        return ""
    kind, header, _record = got
    other = _other_check(quest_root, protocol)
    if kind == "other":
        # Nothing of this check to say, and nothing of it in FI's Run paragraph: the writer is only kept from taking the
        # best design's check for it.
        return header + (f" {other}" if other else "")
    return f"{header} {RUN_POINTER}" + (f" {other}" if other else "")


#: Why a setting could not be run again, in FI's sentence: one fixed phrase for each reason FI's own runs write
#: (core/run_estimate.py ``_time_one``, :func:`run`), found by the start FI gave it. The reason's own text can carry a
#: simulation's exception, a path, a ``$`` pair the PDF reads as maths or the code's own words, and no check reads FI's
#: sentence, so it never goes into the paper; it stays in :func:`lines` (the quality report). This maps FI's own fixed
#: wording, not free text: a reason it does not know is said as :data:`_REASON_OTHER`.
_REASON_PHRASES = (
    ("did not finish in time", "did not finish in time"),
    ("the time for this check ran out", "the time for this check ran out"),
    ("a trial failed", "a trial failed with an error"),
    ("the simulation could not be loaded", "the simulation could not be loaded"),
    ("the trial did not report", "the trial reported no result"),
    ("FI could not run it", "FI could not run it"),
)
_REASON_OTHER = "FI could not run it"
#: The most names FI's sentence spells out in one list (of results, or of numerical settings).
_MOST_NAMED = 3
#: The most outcomes (results not shown converged, settings not run again) it spells out, each in one sentence.
_MOST_OUTCOMES = 2
#: Said once in the sentence, after the first result with a number missing.
_MISSING = "(a number was missing at one level or more)"


def _reason_phrase(text: Any, name: str) -> str:
    """The fixed phrase for why one setting could not be run again (``<key> at <name>=<level>: <why>`` in the record)."""
    said = str(text or "")
    at = said.find(f" at {name}=")
    if at >= 0 and (colon := said.find(": ", at)) >= 0:
        said = said[colon + 2:]
    said = said.strip()
    return next((phrase for start, phrase in _REASON_PHRASES if said.startswith(start)), _REASON_OTHER)


def _why(recorded: list[tuple[Any, str]]) -> str:
    """`` (recorded reason: <phrase>)`` for the reasons the record keeps (``(text, numerical setting)``; it keeps the
    first five of each numerical setting, so no count is said of them); ``""`` with none."""
    phrases = list(dict.fromkeys(_reason_phrase(text, name) for text, name in recorded if text))
    if not phrases:
        return ""
    return f" (recorded reason{'s' if len(phrases) > 1 else ''}: {', '.join(phrases)})"


def _count(value: Any) -> int | None:
    """A count the record holds (``None`` when it holds none), never a number made up for a missing one."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _code(name: Any) -> str:
    """A name from a record in code marks, on one line and without a mark of its own inside."""
    return "`" + " ".join(str(name).split()).replace("`", "'")[:80] + "`"


def _names(names: list[Any], most: int | None = None) -> str:
    """``a``, ``a and b``, ``a, b and c``; past ``most`` names, the first ``most`` and how many more."""
    quoted = [_code(n) for n in names]
    if most is not None and len(quoted) > most:
        return ", ".join(quoted[:most]) + f" and {len(quoted) - most} more"
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + f" and {quoted[-1]}"


def _percent(value: float) -> str:
    """A percentage as a plain decimal (two significant figures, whole numbers from 10 up), never in e-notation; below
    0.001 it is "less than 0.001"."""
    if not value:
        return "0"
    if value < 0.001:
        return "less than 0.001"
    if value >= 10:
        return f"{value:.0f}"
    said = f"{value:.{max(0, 1 - math.floor(math.log10(value)))}f}"
    return said.rstrip("0").rstrip(".") if "." in said else said


def _headline(name: Any) -> str:
    """A result's own name, without the value it was computed at inside the run (``speed=2: drag`` is ``drag``): one
    headline result at several such values is one result."""
    head, sep, tail = str(name).partition(": ")
    return tail if sep and "=" in head else str(name)


def _opening(ran: dict[str, dict[str, Any]]) -> str:
    """What was run again: how many of the study's settings, with finer values of which numerical setting."""
    counts = {n: _count(s.get("settings_run")) for n, s in ran.items()}
    counted = {"trials": max((_count(s.get("trials")) or 0 for s in ran.values()), default=0),
               "most_trials": max((_count(s.get("most_trials")) or 0 for s in ran.values()), default=0)}
    paired = (f", with the same {_trials_said(counted)} trials (the same random seeds) at every value"
              if counted["trials"] else "")
    which = (f"the numerical setting {_code(next(iter(ran)))}" if len(ran) == 1
             else f"the numerical settings {_names(list(ran))}, one at a time")
    if None in counts.values():  # a record without its counts: no number FI does not hold
        return f"The study's settings were run again with finer values of {which}{paired}."
    by: dict[tuple[int, str], list[str]] = {}  # apart for those run at another part of the study's settings
    for n, c in counts.items():
        by.setdefault((c, json.dumps([ran[n].get("read_in"), ran[n].get("where")])), []).append(n)
    if len(by) == 1:
        only = next(iter(by))[0]
        return f"Of the study's settings, {only} {'was' if only == 1 else 'were'} run again with finer values of {which}{paired}."
    each = [f"{c} {('setting ' if c == 1 else 'settings ') if i == 0 else ''}for {_names(ns)}" for i, ((c, _part), ns) in enumerate(by.items())]
    return "The study's settings were run again with finer values of one numerical setting at a time (" + ", ".join(each) + ")" + paired + "."


def _what(found: dict[str, dict[str, Any]]) -> str:
    """What the verdict is of: the headline results, or also those compared where none is measured (:func:`judged_there`)."""
    return "result compared" if any(s.get("instead_of_headline") for s in found.values()) else "headline result"


def _where_read(ran: dict[str, dict[str, Any]], plain: bool = False) -> list[str]:
    """For the numerical settings only a part of the study reads: which settings do, that the results of the others do not
    depend on them, and what was compared where no headline result is measured. One sentence for those alike (``plain``: as
    clauses, for the record's own lines)."""
    alike: dict[str, list[str]] = {}
    for n, s in ran.items():
        if not _count(s.get("read_in")) or not _count(s.get("of_settings")) or s.get("verdict") in ("no_effect", "not_run"):
            continue
        # what the finer values moved, else everything compared
        rows = [r for r in s.get("results") or [] if isinstance(r, dict)]
        moved = [r for r in rows if len({json.dumps(v) for v in r.get("values") or []}) > 1] or rows
        own = list(dict.fromkeys(_headline(r.get("result")) for r in moved)) if s.get("instead_of_headline") else []
        alike.setdefault(json.dumps([s["read_in"], s["of_settings"], s.get("where") or {}, own, bool(s.get("not_all_said"))]), []).append(n)
    out = []
    for key, names in alike.items():
        count, total, where, own, unsaid = json.loads(key)
        those = "".join(f", those with {_code(axis)} at {_names(values, _MOST_NAMED)}" for axis, values in where.items())
        made, it = ("it was", "it") if len(names) == 1 else ("they were", "them")
        said = (f"Only {count} of the study's {total} settings {'may ' if unsaid else ''}use {_names(names, _MOST_NAMED)}{those}, so {made} made finer "
                f"there; the results of the other settings do not depend on {it}")
        if own:
            said += f". No headline result is measured there, so {_names(own, _MOST_NAMED)} {'was' if len(own) == 1 else 'were'} compared"
        out.append(said if plain else said + ".")
    return out


def _not_converged(ran: dict[str, dict[str, Any]]) -> list[str]:
    """For the one numerical setting that ran (:func:`check_table` has several): which results were not converged and which
    could not be shown converged, each named once by its own name, with how many of the settings run again it was found at."""
    out: list[str] = []
    for n, s in ran.items():
        bad = [r for r in s.get("results") or [] if isinstance(r, dict) and r.get("status") not in ("converged", "undecided")]
        if not bad or s.get("verdict") in ("converged", "no_effect"):
            continue
        off_rows = [r for r in bad if r.get("status") != "lost"]
        off = list(dict.fromkeys(_headline(r.get("result")) for r in off_rows))
        # A result with a number missing at one setting and not converged at another is said not converged; only a
        # result missing a number wherever it failed is said could not be shown converged.
        lost_rows = [r for r in bad if r.get("status") == "lost" and _headline(r.get("result")) not in off]
        lost = list(dict.fromkeys(_headline(r.get("result")) for r in lost_rows))
        run = _count(s.get("settings_run"))

        def at(rows: list[dict[str, Any]], names: list[str]) -> str:
            return "" if run is None else (f" {'across' if len(names) > 1 else 'at'} {len({str(r.get('setting')) for r in rows})} of the "
                                           f"{run} settings run again")
        said = [f"{_names(off, _MOST_NAMED)} {'was' if len(off) == 1 else 'were'} not converged{at(off_rows, off)}"] if off else []
        said += [f"{_names(lost, _MOST_NAMED)} could not be shown converged{at(lost_rows, lost)} {_MISSING}"] if lost else []
        out.append(f"With finer values of {_code(n)}, {' and '.join(said)}.")
    return out


def _undecided(ran: dict[str, dict[str, Any]]) -> list[str]:
    """One sentence for the results whose change at finer values was too close to the trials' own scatter to call, and one for
    those too few of the trials run again have a value of; a result already said to be not converged at another setting is
    not named again."""
    rows = [(n, r) for n, s in ran.items() if s.get("verdict") != "no_effect"
            for r in s.get("results") or [] if isinstance(r, dict)]
    off = {_headline(r.get("result")) for _n, r in rows if r.get("status") not in ("converged", "undecided")}
    out = []
    for kind, said in ((1, "the change of {} could not be told from the scatter of the trials run again at one setting or more"),
                       (0, "{} could not be compared at one setting or more, because too few of the trials run again have a "
                           "value of it")):
        left = [(n, name) for n, s in ran.items() if s.get("verdict") != "no_effect"
                for r in _undecided_of(s)[kind] if (name := _headline(r.get("result"))) not in off]
        if left:
            out.append(f"With finer values of {_names(list(dict.fromkeys(n for n, _name in left)), _MOST_NAMED)}, "
                       + said.format(_names(list(dict.fromkeys(name for _n, name in left)), _MOST_NAMED)) + ".")
    return out


def _compared_on(ran: dict[str, dict[str, Any]]) -> str:
    """The sentence naming the results only some trials have a value of, compared on those; ``""`` with none."""
    names = list(dict.fromkeys(_headline(r.get("result")) for s in ran.values() for r in _partly(s)))
    return f" Only some of the trials have a value of {_names(names, _MOST_NAMED)}, and the comparison is on those." if names else ""


def _unmoved(ran: dict[str, dict[str, Any]]) -> list[str]:
    """The sentence naming the results left out of the verdict at a setting where too few trials have them, because they
    changed at no other (``unmoved_elsewhere``, :func:`judge_trials`); none without one."""
    rows = [(n, _headline(r.get("result"))) for n, s in ran.items() for r in s.get("unmoved_elsewhere") or []]
    if not rows:
        return []
    names, results = (list(dict.fromkeys(x)) for x in zip(*rows))
    return [f"With finer values of {_names(names, _MOST_NAMED)}, too few of the trials run again have a value of "
            f"{_names(results, _MOST_NAMED)} to compare at one setting or more; no trial changed at the others."]


def _not_run(found: dict[str, dict[str, Any]], chosen: int) -> list[str]:
    """What could not be run again, for each numerical setting; the settings with the same count and reasons said
    together. Past :data:`_MOST_OUTCOMES` such sentences, one sentence for all of them."""
    groups: dict[tuple[str, str], list[str]] = {}
    recorded_all: list[tuple[Any, str]] = []
    for n, s in found.items():
        recorded = [(x, n) for x in s.get("could_not_run") or []]
        of = _count(s.get("settings_chosen")) or chosen
        missed = _count(s.get("not_run")) or 0
        if s.get("verdict") == "not_run" and not of:
            said, why = "no setting of the study was found to run again", ""
        elif s.get("verdict") == "not_run":
            said, why = f"none of the {of} settings chosen could be run again", _why(recorded)
        elif missed > 0:
            said = f"{missed} of the {f'{of} ' if of else ''}settings chosen could not be run again"
            why = _why(recorded)
        else:
            continue
        recorded_all += recorded
        groups.setdefault((said, why), []).append(n)
    if len(groups) > _MOST_OUTCOMES:
        names = [n for members in groups.values() for n in members]
        return [f"With finer values of one or more of {_names(names, _MOST_NAMED)}, some of the settings chosen could "
                f"not be run again{_why(recorded_all)}."]
    return [f"With finer values of {_names(names, _MOST_NAMED)}, {said}{' for each' if len(names) > 1 else ''}{why}."
            for (said, why), names in groups.items()]


#: What :func:`check_table` is called in the paper.
TABLE_NAME = "Results at finer numerical settings"


def _outcome(rows: list[dict[str, Any]], few: list[dict[str, Any]]) -> str:
    """What the settings run again showed of one result, with the number of settings of each outcome when they differ (a
    setting where the result was compared at several values counts once, by the worst)."""
    kinds = ("not converged", "a number was missing at one level or more", "change not told from the scatter of the trials",
             "too few trials have a value of it to compare", "converged")
    at: dict[str, int] = {}
    for r in rows:
        status = r.get("status")
        kind = (4 if status == "converged" else 1 if status == "lost" else 0 if status != "undecided" else 3 if r in few else 2)
        at[str(r.get("setting"))] = min(kind, at.get(str(r.get("setting")), 4))
    counts = {k: list(at.values()).count(k) for k in sorted(set(at.values()))}
    return kinds[next(iter(counts))] if len(counts) == 1 else "; ".join(f"{kinds[k]} at {n}" for k, n in counts.items())


def _ran_of(found: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {n: s for n, s in found.items() if s.get("verdict") != "not_run"}


def check_table(quest_root: Path, protocol: dict[str, Any] | None) -> str:
    """The table of FI's check of the study at finer numerical settings: for each numerical setting its values, how many of the
    study's settings were run again, and what they showed of each result; its caption says on which trials and settings the
    results were compared and why some could not be run. ``""`` unless the check ran for several numerical settings and
    something was not shown converged: the paper's sentence then says it all (:func:`run_sentence`)."""
    got = _facts(quest_root, protocol)
    if got is None or got[0] in ("other", "not_run", "none_run") or got[2].get("status") == "converged":
        return ""
    found = {str(n): s for n, s in (got[2].get("settings") or {}).items() if isinstance(s, dict)}
    ran = _ran_of(found)
    if len(ran) < 2:
        return ""
    lines = []
    for n, s in found.items():
        done, of = _count(s.get("settings_run")), _count(s.get("settings_chosen"))
        head = (f"{_code(n)} | {', '.join(f'{v:.10g}' if isinstance(v, (int, float)) else str(v) for v in s.get('levels') or []) or '-'} | "
                + ("not recorded" if done is None else f"{done}{f' of {of}' if of and of > done else ''}"))
        rows = [r for r in s.get("results") or [] if isinstance(r, dict)]
        if n not in ran or not rows:
            lines.append(f"| {head} | - | {'no result to compare' if n in ran else 'not run'} |")
            continue
        if s.get("verdict") == "no_effect":
            lines.append(f"| {head} | all | no result changed, so nothing was checked |")
            continue
        few, by = _undecided_of(s)[0], {}
        for name in dict.fromkeys(_headline(r.get("result")) for r in rows):
            by.setdefault(_outcome([r for r in rows if _headline(r.get("result")) == name], few), []).append(name)
        lines += [f"| {head} | {'; '.join(map(_code, names))} | {outcome} |" for outcome, names in by.items()]
    trials = {"trials": min(_count(s.get("trials")) or 0 for s in ran.values()),
              "most_trials": max(_count(s.get(k)) or 0 for s in ran.values() for k in ("trials", "most_trials"))}
    notes = [f"Every value ran with the same {_trials_said(trials)} trials (the same random seeds)."
             if trials["trials"] else "",
             _compared_on(ran).strip(), *_where_read(ran), *_unmoved(ran)]
    recorded = [(x, n) for n, s in found.items() for x in s.get("could_not_run") or []]
    if recorded:
        notes.append(f"Some of the settings chosen could not be run again{_why(recorded)}.")
    return _in_a_readers_words(
        f"**Table {{n}}.** {TABLE_NAME}, one numerical setting at a time: what the settings of the study that were run again "
        f"showed of each result. {' '.join(x for x in notes if x)}".rstrip()
        + "\n\n| Numerical setting | Values | Settings run again | Result | Outcome |\n|---|---|---|---|---|\n"
        + "\n".join(lines), protocol, cell=True)


def _short_sentence(quest_root: Path, found: dict[str, dict[str, Any]], table: str) -> str:
    """What the check found when :func:`check_table` gives the detail: each result not shown converged once, by name, and where
    the table is, once it stands in the paper or its supplement."""
    from . import asked_results as _asked
    from . import supplement as _supplement

    title, body = _asked.title_of(table), Path(quest_root) / _asked.FILE
    where = _asked.IN_SUPPLEMENT if title in _supplement.more_tables(quest_root) else ""
    stands = bool(where) or body.is_file() and title in body.read_text(encoding="utf-8")
    ran = _ran_of(found)
    rows = [r for s in ran.values() if s.get("verdict") != "no_effect" for r in s.get("results") or [] if isinstance(r, dict)]
    off, lost, unclear = (list(dict.fromkeys(_headline(r.get("result")) for r in rows if test(r.get("status")))) for test in (
        lambda x: x not in ("converged", "lost", "undecided"), lambda x: x == "lost", lambda x: x == "undecided"))
    lost = [n for n in lost if n not in off]
    unclear = [n for n in unclear if n not in off + lost]
    said = [f"{words} {_names(names, _MOST_NAMED)}" for names, words in (
        (off, "not converged at one setting or more:"), (lost, "without a number at one value or more:"),
        (unclear, "not decided from the trials run again:")) if names]
    if idle := [n for n, s in ran.items() if s.get("verdict") == "no_effect"]:
        said.append(f"the finer values of {_names(idle, _MOST_NAMED)} changed no result, so they checked nothing")
    if not said and (missed := [n for n, s in found.items() if s.get("verdict") == "not_run" or _count(s.get("not_run"))]):
        said.append(f"not every setting chosen could be run again with finer values of {_names(missed, _MOST_NAMED)}")
    which = _names(list(ran), _MOST_NAMED) if len(ran) <= _MOST_NAMED else f"{len(ran)} numerical settings"
    return (f"Settings of the study were run again with finer values of {which}, one at a time, and not every {_what(ran)} was shown "
            f"converged{' (' + '; '.join(said) + ')' if said else ''}."
            + (f" The table \"{TABLE_NAME}\"{where} gives the outcome for each." if stands else ""))


def run_sentence(quest_root: Path, protocol: dict[str, Any] | None) -> str:
    """:func:`_run_sentence` in a reader's words."""
    return _in_a_readers_words(_run_sentence(quest_root, protocol), protocol)


def _in_a_readers_words(text: str, protocol: dict[str, Any] | None, *, cell: bool = False) -> str:
    """``text`` with each name of the code, in code marks, by its label in the plan (its unit in brackets left out), one
    with no label with spaces in it (``cell``: inside a table, where a bar is escaped)."""
    labels = (protocol or {}).get("labels")
    labels = labels if isinstance(labels, dict) else {}

    def words(m: re.Match[str]) -> str:
        label = labels.get(m[1])
        if not (isinstance(label, str) and label.strip()):
            label = m[1].replace("_", " ")
            return label.replace("|", r"\|") if cell else label
        label = re.sub(r"\s*\([^()]*\)$", "", label.strip()) or label.strip()
        label = label[0].lower() + label[1:] if label[1:2].islower() else label
        return re.sub(r"(?<!\\)\|", r"\\|", " ".join(label.split())) if cell else label

    return re.sub(r"`([^`]+)`", words, text)


def _run_sentence(quest_root: Path, protocol: dict[str, Any] | None) -> str:
    """FI's own sentences on this check for its Run paragraph (core/paper_facts.py ``run_facts_text``), on one line,
    from the same facts as the writer's note (:func:`_facts`): that it did not run (with FI's reason when the record's
    is FI's own), what it found when it ran (how many settings ran with finer values of which numerical setting, the
    results not shown converged by name, each result once whatever the settings it failed at, and what could not be
    run again, with a fixed phrase for each reason; the quality report keeps the record's lines through
    :func:`evidence_gaps`), or that it could not run any setting again. ``""`` with no numerical settings, no record, a
    record FI cannot read, or a record made on other code or other settings. The writer was asked for this sentence
    and dropped which check it meant; FI's paragraph is never judged as the writer's text."""
    got = _facts(quest_root, protocol)
    if got is None or got[0] == "other":
        return ""
    kind, _header, record = got
    if kind == "not_run":
        because = (", because the simulation uses random numbers, so its results at finer values would differ by noise "
                   "as well" if record.get("why") == NOT_JUDGED_WHY else "")
        return f"{_STUDY_CHECK_SAID} did not run{because}."
    found = {str(n): s for n, s in (record.get("settings") or {}).items() if isinstance(s, dict)}
    chosen = max((_count(s.get("settings_chosen")) or 0 for s in found.values()), default=0)
    if kind == "none_run":
        if not chosen:
            return f"{_STUDY_CHECK_SAID} found no setting of the study to run again."
        recorded = [(x, n) for n, s in found.items() for x in s.get("could_not_run") or []]
        return f"{_STUDY_CHECK_SAID} could not run any of the {chosen} settings it chose again{_why(recorded)}."
    ran = _ran_of(found)
    if table := check_table(quest_root, protocol):
        return _short_sentence(quest_root, found, table)
    opening = " ".join([_opening(ran) + _compared_on(ran), *_where_read(ran), *_unmoved(ran)])
    what = _what(ran)
    if record.get("status") == "converged":
        def ratio(s: dict[str, Any]) -> tuple[float, dict[str, Any]]:
            worst = max((r for r in s.get("results") or [] if isinstance(r, dict)),
                        key=lambda r: _share(r) or 0.0, default=s.get("worst") or {})
            return (_share(worst) or 0.0) / (s.get("tolerance") or DEFAULT_TOLERANCE), worst
        name = max(ran, key=lambda n: ratio(ran[n])[0])
        worst = ratio(ran[name])[1]
        if (share := _share(worst)) is None:  # no share FI holds: none is said
            return f"{opening} At the settings run again, the numerical error of every {what} was within the tolerance."
        scale = ("that result's own value (the study did not change it)" if worst.get("against") == "value"
                 else "that result's range over the study")
        return (f"{opening} At the settings run again, the numerical error of every {what} was within the tolerance; "
                f"the largest was {_percent(share * 100)}% of {scale} (tolerance "
                f"{_percent((ran[name].get('tolerance') or DEFAULT_TOLERANCE) * 100)}%).")
    said = [opening, f"Not every {what} was shown converged."] + _not_converged(ran) + _undecided(ran)
    if idle := [n for n, s in ran.items() if s.get("verdict") == "no_effect"]:
        said.append(f"The finer values of {_names(idle, _MOST_NAMED)} changed no result, so they checked nothing (the "
                    f"code may not read {'this setting' if len(idle) == 1 else 'these settings'}).")
    return " ".join(said + _not_run(found, chosen))


def _share(result: dict[str, Any]) -> float | None:
    share = result.get("share_of_spread") if isinstance(result, dict) else None
    return float(share) if isinstance(share, (int, float)) and not isinstance(share, bool) and math.isfinite(share) \
        else None


def _other_check(quest_root: Path, protocol: dict[str, Any] | None) -> str:
    """The best design's own check at finer settings, named apart, when FI's section of the paper states it: the plan
    searches (the section's own test, core/engine_write.py) and the search's record is there (the section is written
    from it, core/best_design_report.py); ``""`` otherwise, so a record left by an earlier search names no section.
    Papers gave one check's result as the other's."""
    if _optimise.block_of(protocol) is None or not isinstance(_best_report.records(quest_root)["best_design"], dict):
        return ""
    return (f"FI's check of the search's best design at finer settings is a different check, stated in FI's section "
            f"\"{_best_report.HEADING}\": never give one check's result as the other's, and for that check point to "
            "that section.")


def evidence_gaps(quest_root: Path, protocol: dict[str, Any] | None) -> list[str]:
    """Why the numerical settings are not shown converged: a setting not converged, a refinement that changed nothing, a
    setting that could not be run again, or a record missing or on other code. Empty with no numerical settings."""
    if not settings(protocol):
        return []
    record = read(quest_root)
    if not record:
        return [f"there is no record of {CHECK_NAME}"]
    if not _hidden.same_code(record.get("code_sha256"), quest_root):  # main's rule for a record an older FI wrote
        return [f"{STUDY_CHECK} ran on other code than the code as it is now"]
    if record.get("key") != key(protocol):
        return [f"{STUDY_CHECK} ran on other settings than the plan's as they are now"]
    if record.get("status") == "not_judged":
        return [f"numerical settings: {line}" for line in lines(record)]
    return [f"numerical settings: {line}" for name, s in (record.get("settings") or {}).items()
            if s.get("verdict") != "converged" or s.get("not_run") for line in lines({"settings": {name: s}})]


# --- the numerical error in a result's reported interval --------------------------------------------------------------

#: The words a widened interval's method carries (core/trial_table.py ``interval``).
WIDENED = "widened by the numerical error FI measured at finer numerical settings"


def numerical_errors(quest_root: Path) -> dict[str, dict[str, Any]]:
    """``{result: {"by_setting": {setting key: error}, "largest": error, "measured": settings measured, "limits": [lowest,
    highest]}}`` (``limits``: the range the plan says the result cannot leave by what it is, ``null`` at an open end) from FI's
    record of the check (:data:`RECORD`): for each result, the numerical error of each setting the check ran again at
    finer numerical settings (``error``: the change from the study's level to the finest plus what is left at the
    finest), the largest over every numerical setting. With random numbers, a change within the 95% margin of the
    trials' own differences is not told from noise and is no error measured. ``by_numerical``: the same errors for each
    numerical setting apart, and ``run``: the settings it was run again at (each has its own, :func:`readers`). ``{}`` without
    a record."""
    out: dict[str, dict[str, Any]] = {}
    ran: dict[str, dict[str, set[str]]] = {}
    for numerical, setting in (read(quest_root).get("settings") or {}).items():
        for r in (setting.get("results") or []) if isinstance(setting, dict) else []:
            if isinstance(r, dict):
                ran.setdefault(str(r.get("result")), {}).setdefault(str(numerical), set()).add(str(r.get("setting") or ""))
            e = r.get("error") if isinstance(r, dict) else None
            if not isinstance(e, (int, float)) or isinstance(e, bool) or not math.isfinite(float(e)):
                continue
            values = r.get("values") or []
            if "se" in r and len(values) >= 2:
                margin = _noise(r)
                if margin is None or abs(values[0] - values[-1]) <= margin:
                    continue
            entry = out.setdefault(str(r.get("result")), {"by_setting": {}, "by_numerical": {}, "largest": 0.0})
            key = str(r.get("setting") or "")
            entry["by_numerical"].setdefault(str(numerical), {})[key] = float(e)
            entry["by_setting"][key] = max(float(e), entry["by_setting"].get(key, 0.0))
            entry["largest"] = max(entry["largest"], float(e))
    limits = _limits(quest_root) if out else {}
    for name, entry in out.items():
        entry["measured"] = len(entry["by_setting"])
        entry["run"] = ran[name]
        entry["limits"] = limits.get(name.rpartition(": ")[2])
    return out


def _limits(quest_root: Path) -> dict[str, list[float | None]]:
    """The range each result cannot leave by what it is (a share, a modulus), as the frozen plan declares it (``range``
    with ``physical: true``). A range the plan only expects is none."""
    try:
        metrics = (_frozen.protocol_of(Path(quest_root)) or {}).get("metrics")
    except Exception:  # noqa: BLE001 -- no readable plan: no limit is known
        return {}
    out: dict[str, list[float | None]] = {}
    for m in metrics if isinstance(metrics, list) else []:
        r = m.get("range") if isinstance(m, dict) else None
        if isinstance(r, dict) and r.get("physical") is True:
            out[str(m.get("id"))] = [float(v) if isinstance(v := r.get(end), (int, float)) and not isinstance(v, bool)
                                     and math.isfinite(v) else None for end in ("min", "max")]
    return out


def with_numerical_error(cells: list[dict[str, Any]], errors: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """``cells`` (records of ``raw/trials.json``) with each result FI's check measured carrying its numerical error
    (``numerical_error`` in the result's entry; ``numerical_error_measured`` is ``False`` where the setting was not run
    again and the error of the nearest setting it ran again is given). Every reader of the trial record's intervals widens by it where it is
    larger than the interval (core/trial_table.py ``interval``). A numerical setting the cell never reads
    (``never_read``) gives its results no error. The cells themselves are not changed."""
    if not errors:
        return cells
    by_key = {str(c.get("key") or ""): c.get("cell") for c in cells
              if isinstance(c, dict) and c.get("level") is None and isinstance(c.get("cell"), dict)}

    def nearest(by_setting: dict[str, float], cell: Any) -> float:
        # A setting the check did not run again takes the error of the setting it ran again that shares the most of its
        # values (the largest of those that share as many): the error depends on where in the study it is measured.
        if not isinstance(cell, dict):
            return max(by_setting.values())
        scored = []
        for k, e in by_setting.items():
            other = by_key.get(k)
            same = sum(1 for n, v in cell.items() if isinstance(other, dict) and other.get(n) == v)
            scored.append((same, e))
        return max(scored)[1]

    def error_at(entry: dict[str, Any], key: str, cell: Any, unread: Any) -> tuple[float, bool] | None:
        """``(the error, whether every numerical setting that counts here was run again here)``."""
        parts = entry.get("by_numerical") or {"": entry["by_setting"]}
        parts = {n: by for n, by in parts.items() if n not in (unread or ())}
        own = [by[key] for by in parts.values() if key in by]
        # with an error measured here, only a numerical setting never tried here is taken from elsewhere
        away = [by for n, by in parts.items() if key not in by and not (own and key in (entry.get("run") or {}).get(n, {key}))]
        if not own and away:
            merged: dict[str, float] = {}
            for by in away:
                merged.update({k: max(e, merged.get(k, 0.0)) for k, e in by.items()})
            return nearest(merged, cell), False
        return (max([*own, *(nearest(by, cell) for by in away)]), not away) if own else None

    out = []
    for c in cells:
        metrics = c.get("metrics") if isinstance(c, dict) else None
        if not isinstance(metrics, dict):
            out.append(c)
            continue
        key, cell, level = str(c.get("key") or ""), c.get("cell"), c.get("level")
        if isinstance(level, dict) and level:  # a result at one value compared inside a run: its run's setting, its own name
            cell = {k: v for k, v in cell.items() if k not in level} if isinstance(cell, dict) else None
            key = _trial_runner.cell_key(cell) if cell else ""
        elif level is not None:
            out.append(c)
            continue
        added = {}
        for name, m in metrics.items():
            entry = errors.get(_result_name(level, name))
            if entry is None or not isinstance(m, dict):
                continue
            if (found := error_at(entry, key, cell, c.get("never_read"))) is None:
                continue
            added[name] = {**m, "numerical_error": found[0],
                           **({"limits": entry["limits"]} if entry.get("limits") else {}),
                           "numerical_error_measured": found[1], "numerical_error_settings": entry["measured"]}
        out.append({**c, "metrics": {**metrics, **added}} if added else c)
    return out
