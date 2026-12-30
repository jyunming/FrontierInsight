"""The run is timed on a few real trials before it starts (core/run_estimate.py): the arithmetic, the timing of a toy
simulation whose per-trial time is set by its settings, and the plain words."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from core import optimise_search as search
from core import run_estimate as est
from core import trial_runner
from core.execution import ExecutionResult, SharedInterpreterExecutor


def test_a_length_of_time_is_said_as_a_person_says_it() -> None:
    assert est.plain_duration(1) == "1 second" and est.plain_duration(45) == "45 seconds"
    assert est.plain_duration(600) == "10 minutes" and est.plain_duration(3 * 3600 + 20 * 60) == "3 h 20 min"
    assert est.plain_duration(3600) == "1 h" and est.plain_duration(5400) == "1 h 30 min"
    assert est.plain_duration(13 * 3600) == "13 h" and est.plain_duration(60 * 3600) == "2 days 12 h"


def test_the_settings_timed_are_the_base_and_each_setting_at_its_ends() -> None:
    grid = {"mesh": [8, 16, 32, 64], "damping": [0.1, 0.5], "mass": [2.0]}
    cells = est.probe_cells(grid)
    assert cells[0][0] is None and cells[0][2] == {"mesh": 32, "damping": 0.5, "mass": 2.0}
    timed = [(axis, c) for axis, _i, c in cells[1:]]
    assert ("mesh", {"mesh": 8, "damping": 0.5, "mass": 2.0}) in timed
    assert ("mesh", {"mesh": 64, "damping": 0.5, "mass": 2.0}) in timed
    assert ("damping", {"mesh": 32, "damping": 0.1, "mass": 2.0}) in timed
    assert len(cells) == 1 + 2 + 1, "a setting with one value is not timed; the base is a value of the other"
    assert est.probe_cells({}) == [(None, None, {})]


def test_the_total_is_the_base_times_the_mean_ratio_of_each_setting() -> None:
    grid = {"mesh": [8, 16, 32], "damping": [0.1, 0.5]}
    # Base is mesh 16 / damping 0.5 (the middle value; the upper of two). mesh 8 costs half, mesh 32 four times.
    probes = [est.Probe(None, None, {"mesh": 16, "damping": 0.5}, 10.0),
              est.Probe("mesh", 0, {"mesh": 8, "damping": 0.5}, 5.0),
              est.Probe("mesh", 2, {"mesh": 32, "damping": 0.5}, 40.0),
              est.Probe("damping", 0, {"mesh": 16, "damping": 0.1}, 20.0)]
    e = est.estimate(grid, 5, False, probes)
    assert e is not None and e.complete and e.cells == 6 and e.trials == 30
    # mesh mean ratio (0.5 + 1 + 4) / 3; damping mean ratio (2 + 1) / 2
    assert abs(e.seconds - 6 * 10.0 * ((0.5 + 1 + 4) / 3) * 1.5) < 1e-9
    assert e.ratios["mesh"] == {"8": 0.5, "32": 4.0}


def test_a_value_between_two_timed_ones_is_read_between_them() -> None:
    grid = {"mesh": [1, 2, 3, 4, 5]}
    probes = [est.Probe(None, None, {"mesh": 3}, 4.0), est.Probe("mesh", 0, {"mesh": 1}, 1.0),
              est.Probe("mesh", 4, {"mesh": 5}, 16.0)]
    e = est.estimate(grid, 1, True, probes)
    assert e is not None
    ratios = est._interpolated({0: 0.25, 2: 1.0, 4: 4.0}, 5)
    assert abs(ratios[1] - 0.5) < 1e-9 and abs(ratios[3] - 2.0) < 1e-9, "in proportion, on a logarithmic scale"
    assert e.seconds > 5 * 4.0 * 0.99


def test_an_estimate_needs_the_base_and_fits_with_a_margin() -> None:
    assert est.estimate({"n": [1, 2]}, 1, True, []) is None
    e = est.estimate({"n": [1]}, 4, False, [est.Probe(None, None, {"n": 1}, 10.0)])
    assert e is not None and e.seconds == 10.0
    assert est.fits(e, 15.0) and not est.fits(e, 14.9)
    assert est.known_too_long(e, 14.9) and not est.known_too_long(e, 15.0)


def test_the_progress_line_says_settings_done_and_time_left() -> None:
    assert est.progress_line(3, 96, 30, 960, 600) == "3 of 96 settings done, about 5 h 10 min left"
    assert est.progress_line(0, 96, 0, 960, 600) == "0 of 96 settings done"
    assert est.progress_line(1, 1, 5, 5, 10) == "1 of 1 setting done"
    assert est.progress_line(0, 0, 0, 0, 0) == ""


def test_the_estimate_keeps_the_measured_ratios_of_each_setting() -> None:
    grid = {"mesh": [8, 16, 32]}
    probes = [est.Probe(None, None, {"mesh": 16}, 100.0), est.Probe("mesh", 0, {"mesh": 8}, 50.0),
              est.Probe("mesh", 2, {"mesh": 32}, 400.0)]
    e = est.estimate(grid, 1000, False, probes)
    assert e is not None and e.cells == 3 and 4 in e.ratios["mesh"].values()


# --- timing a toy simulation ------------------------------------------------------------------------------------------

TOY = '''
import time

def run_trial(cell, trial, seed):
    time.sleep(0.05 * cell["n"])
    return {"y": float(cell["n"]) * 2.0 + (seed % 3)}
'''
TOY_CELL = '''
import time

def run_cell(cell):
    time.sleep(0.2 * cell["n"])
    return {"y": float(cell["n"])}
'''


def _quest(tmp_path: Path, source: str) -> Path:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(source, encoding="utf-8")
    return root


def _measure(root: Path, grid: dict, runs: int, deterministic: bool, limit_s: float = 600.0, executor=None):  # noqa: ANN001, ANN201
    return asyncio.run(est.measure(
        executor or SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", grid,
        runs=runs, deterministic=deterministic, limit_s=limit_s, budget_s=600.0))


def test_a_stochastic_simulation_is_timed_on_two_trials_and_its_cost_follows_its_settings(tmp_path: Path) -> None:
    root = _quest(tmp_path, TOY)
    grid = {"n": [1, 2, 4]}
    probes, why = _measure(root, grid, 20, False)
    assert why == "" and probes is not None and len(probes) == 3
    by = {p.cell["n"]: p.seconds for p in probes}
    # 20 runs of 0.05 * n seconds each, plus the start of the process: n=4 costs about twice n=2
    assert 3.5 < by[4] < 6.0 and 1.7 < by[2] < 3.0 and by[4] > 1.5 * by[2]
    e = est.estimate(grid, 20, False, probes)
    assert e is not None and e.complete and e.cells == 3 and e.trials == 60
    assert 5.0 < e.seconds < 14.0, "about 20 x 0.05 x (1 + 2 + 4) = 7 s"


def test_nothing_the_timing_ran_is_kept_or_counted_as_a_result(tmp_path: Path) -> None:
    root = _quest(tmp_path, TOY)
    _measure(root, {"n": [1, 2]}, 4, False)
    assert not (root / "raw").exists(), "no ledger, no summary"
    assert not (root / ".fi" / "trials" / "pilot.json").exists() and not (root / ".fi" / "trials" / "pilot.out.jsonl").exists()


def test_a_simulation_run_once_per_setting_is_timed_as_one_call(tmp_path: Path) -> None:
    root = _quest(tmp_path, TOY_CELL)
    probes, why = _measure(root, {"n": [1, 3]}, 1, True)
    assert why == "" and probes is not None
    by = {p.cell["n"]: p.seconds for p in probes}
    assert 0.55 < by[3] < 1.5 and by[3] > 1.8 * by[1]


def test_a_setting_named_like_a_probe_label_is_timed_like_any_other(tmp_path: Path) -> None:
    """A study may call a setting ``part`` or ``together``: the labels of the probes that are not one setting's end must
    not be taken for it (a plain grid with a setting ``part`` crashed the timing)."""
    source = TOY_CELL.replace('cell["n"]', 'cell["part"]').replace('0.2 *', '0.01 *')
    for name in ("part", "together"):
        root = _quest(tmp_path / name, source.replace('"part"', f'"{name}"'))
        grid = {name: [1, 2, 3], "other": [0, 1]}
        probes, why = _measure(root, grid, 1, True)
        assert why == "" and probes is not None
        e = est.estimate(grid, 1, True, probes)
        assert e is not None and e.complete and e.parts == 0 and set(e.ratios) == {name, "other"}


SOMETIMES_FAILS = '''
import time

def run_trial(cell, trial, seed):
    time.sleep(0.25)
    if trial COND:
        raise RuntimeError("this trial did not converge")
    return {"y": float(cell["n"]) + (seed % 3)}
'''


def test_a_trial_that_fails_now_and_then_is_timed_as_the_run_judges_it(tmp_path: Path) -> None:
    """One failed trial among those timed is not a setting the simulation fails at: the full run judges the share that
    fail (more than half at a setting is a fault), and the timing holds the simulation to that rule, not a stricter one."""
    root = _quest(tmp_path / "a", SOMETIMES_FAILS.replace("COND", "== 1"))
    probes, why = _measure(root, {"n": [1, 2]}, 50, False)
    assert why == "" and probes is not None and all(p.seconds > 0 for p in probes), why
    root = _quest(tmp_path / "b", SOMETIMES_FAILS.replace("COND", "% 4"))  # three of every four fail
    probes, why = _measure(root, {"n": [1, 2]}, 50, False)
    assert probes is None and "a trial failed: RuntimeError: this trial did not converge" in why, why


def test_a_simulation_that_fails_when_timed_says_where_and_why(tmp_path: Path) -> None:
    root = _quest(tmp_path, "def run_trial(cell, trial, seed):\n    raise RuntimeError('broken')\n")
    probes, why = _measure(root, {"n": [1, 2]}, 3, False)
    assert probes is None and why == "at n=2: a trial failed: RuntimeError: broken (at code/simulate.py line 2)"
    root2 = _quest(tmp_path / "b", "def not_the_entry():\n    return 1\n")
    probes, why = _measure(root2, {"n": [1]}, 3, False)
    assert probes is None and "could not be loaded" in why


def _two_axis(corner: float) -> list[est.Probe]:
    return [est.Probe(None, None, {"a": 2, "b": 2}, 10.0),
            est.Probe("a", 0, {"a": 1, "b": 2}, 10.0), est.Probe("a", 2, {"a": 4, "b": 2}, 100.0),
            est.Probe("b", 0, {"a": 2, "b": 1}, 10.0), est.Probe("b", 2, {"a": 2, "b": 4}, 100.0),
            est.Probe(est.CORNER, None, {"a": 4, "b": 4}, corner)]


def test_a_slow_process_start_does_not_hide_a_costly_end() -> None:
    # A loaded machine starts each process in 10 s: the whole times are 11 s against 14 s (ratio 1.3), the time inside the
    # simulation is 1 s against 4 s. The costly end is judged on the latter, so the corner is still timed.
    grid = {"a": [1, 2, 4], "b": [1, 2, 4]}
    probes = [est.Probe(None, None, {"a": 2, "b": 2}, 11.0, call_s=1.0),
              est.Probe("a", 0, {"a": 1, "b": 2}, 10.5, call_s=0.5), est.Probe("a", 2, {"a": 4, "b": 2}, 14.0, call_s=4.0),
              est.Probe("b", 0, {"a": 2, "b": 1}, 10.5, call_s=0.5), est.Probe("b", 2, {"a": 2, "b": 4}, 14.0, call_s=4.0)]
    assert est.costly_ends(grid, probes) == {"a": 2, "b": 2}
    for p in probes:
        p.call_s = None  # without the split the whole times are all there is, as before
    assert est.costly_ends(grid, probes) == {}


def test_two_costly_settings_are_not_assumed_to_multiply() -> None:
    grid = {"a": [1, 2, 4], "b": [1, 2, 4]}
    assert est.costly_ends(grid, _two_axis(100.0)) == {"a": 2, "b": 2}
    assert est.corner_cell(grid, {"a": 2, "b": 2}) == {"a": 4, "b": 4}
    # The cost is the larger of the two (the corner costs no more than one of them): 5 settings at 100, 4 at 10.
    cheap = est.estimate(grid, 1, True, _two_axis(100.0))
    assert cheap is not None and abs(cheap.seconds - (5 * 100.0 + 4 * 10.0)) < 1e-6
    assert cheap.together == {"cell": {"a": 4, "b": 4}, "ratio": 10.0}
    # Taken as multiplying, the same measurements would say 4 * mean ratio... far more.
    without = est.estimate(grid, 1, True, _two_axis(100.0)[:-1])
    assert without is not None and without.seconds > 2.5 * cheap.seconds
    # A corner dearer than the product raises the cost in the same proportion; one equal to it changes nothing.
    product = est.estimate(grid, 1, True, _two_axis(1000.0))
    assert product is not None and abs(product.seconds - without.seconds) < 1e-6
    dearer = est.estimate(grid, 1, True, _two_axis(2000.0))
    assert dearer is not None and dearer.seconds > 1.9 * product.seconds


def test_the_estimate_keeps_the_corner_of_costly_settings() -> None:
    grid = {"a": [1, 2, 4], "b": [1, 2, 4]}
    e = est.estimate(grid, 1, True, _two_axis(100.0))
    assert e is not None and e.together["cell"] == {"a": 4, "b": 4} and round(e.together["ratio"]) == 10


TWO_AXES = '''
import time

def run_cell(cell):
    time.sleep(0.05 * max(cell["a"], cell["b"]))
    return {"y": float(cell["a"] + cell["b"])}
'''


def test_the_most_expensive_corner_is_timed_when_two_settings_are_each_costly(tmp_path: Path) -> None:
    root = _quest(tmp_path, TWO_AXES)
    grid = {"a": [1, 2, 8], "b": [1, 2, 8]}
    probes, why = _measure(root, grid, 1, True)
    assert why == "" and probes is not None
    corner = [p for p in probes if p.axis == est.CORNER]
    assert len(probes) == 6 and len(corner) == 1 and corner[0].cell == {"a": 8, "b": 8}
    e = est.estimate(grid, 1, True, probes)
    assert e is not None and e.complete and e.together is not None
    # True cost: 0.05 s x the larger value, summed over the 9 settings (47) = 2.35 s plus a process start each; not the product.
    assert 2.0 < e.seconds < 7.0


def test_one_costly_setting_times_no_corner(tmp_path: Path) -> None:
    root = _quest(tmp_path, TWO_AXES)
    probes, _why = _measure(root, {"a": [1, 2, 8], "b": [2]}, 1, True)
    assert probes is not None and all(p.axis != est.CORNER for p in probes)


class _NeverFinishes:
    """An executor whose process runs out of its allowance without reporting a trial."""

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, cmd, *, cwd, timeout_s, env=None):  # noqa: ANN001, ANN201
        self.calls += 1
        return ExecutionResult(returncode=-1, stdout="", stderr="", duration_s=float(timeout_s), timed_out=True)


def test_a_trial_that_runs_out_of_its_allowance_is_a_lower_bound_and_the_rest_is_not_timed(tmp_path: Path) -> None:
    root = _quest(tmp_path, TOY)
    ex = _NeverFinishes()
    grid = {"n": [1, 2, 4]}
    probes, why = _measure(root, grid, 1000, False, limit_s=3600.0, executor=ex)
    # cut at its allowance, then given a twentieth of the time allowed once more, and cut again: a lower bound
    assert why == "" and probes is not None and len(probes) == 1 and ex.calls == 2
    e = est.estimate(grid, 1000, False, probes)
    assert e is not None and e.at_least and not e.complete
    assert est.known_too_long(e, 3600.0)
    assert est.says(e, 3600.0).startswith("FI estimates the experiment takes at least ")


MEAN_PLAN = {"metrics": [{"id": "y", "kind": "mean", "estimand": "mean y", "unit": "one run"}],
             "precision": {"target_half_width": 0.5, "metric": "y"}}
PROP_PLAN = {"metrics": [{"id": "hit", "kind": "proportion", "estimand": "hit rate", "unit": "one run"}],
             "precision": {"target_half_width": 0.1, "metric": "hit"}}


def test_the_precision_floor_follows_the_kind_of_the_metric() -> None:
    assert est.precision_metric(MEAN_PLAN) == ("y", "mean") and est.precision_metric(PROP_PLAN) == ("hit", "proportion")
    only = {"metrics": MEAN_PLAN["metrics"], "precision": {"target_half_width": 0.5}}
    assert est.precision_metric(only) == ("y", "mean"), "the plan's only metric"
    # A proportion: the worst case near 0.5, 97 trials for +-0.1; a plan with more runs may cut down to it.
    assert est.runs_floor(PROP_PLAN, 400) == 97 and est.runs_floor(PROP_PLAN, 40) == 40
    # A mean: n >= (1.96 * s / h) ** 2 with s the spread of the timed trials. s = 1.0, h = 0.5 -> 16 runs.
    assert est.runs_floor(MEAN_PLAN, 400, {"y": 1.0}) == 16
    assert est.runs_floor(MEAN_PLAN, 400, {"y": 3.0}) == 139
    assert est.runs_floor(MEAN_PLAN, 10, {"y": 3.0}) == 10, "never more than the run already had"
    # Not estimable (no trials to take a spread from, or no spread at all): no cut below the plan's own runs.
    assert est.runs_floor(MEAN_PLAN, 400, None) == 400 and est.runs_floor(MEAN_PLAN, 400, {}) == 400
    assert est.runs_floor(MEAN_PLAN, 400, {"y": 0.0}) == 400 and est.runs_floor(MEAN_PLAN, 400, {"other": 1.0}) == 400
    # A stated minimum still applies on top.
    assert est.runs_floor({**MEAN_PLAN, "min_runs_per_setting": 50}, 400, {"y": 1.0}) == 50


LARGEST_PLAN = {"metrics": [{"id": "top", "kind": "largest", "over": ["run"], "estimand": "the largest y found",
                             "unit": "one run"}],
                "precision": {"target_half_width": 0.1, "metric": "top"}}


def test_a_precision_target_on_a_largest_cuts_no_run_and_promises_no_width() -> None:
    # The precision of a largest is its winning candidate's own recorded error, which no count of runs gives: read as a
    # proportion it was cut to the 97 runs a probability near 0.5 needs, with a half-width it never had.
    assert est.precision_known(LARGEST_PLAN)
    assert est.runs_floor(LARGEST_PLAN, 400) == 400
    assert est.runs_floor({**LARGEST_PLAN, "min_runs_per_setting": 3}, 40) == 40
    assert est.expected_precision(LARGEST_PLAN, 10) is None
    smallest = {**LARGEST_PLAN, "metrics": [{**LARGEST_PLAN["metrics"][0], "kind": "smallest"}]}
    assert est.runs_floor(smallest, 400) == 400 and est.expected_precision(smallest, 10) is None


def test_a_largest_that_never_moves_is_found_in_the_pilot_as_a_mean_is() -> None:
    source = "def run_trial(cell, trial, seed):\n    return {'top': 4.0, 'other': cell['n'] * 1.5 + seed}\n"
    obs = [({"n": n}, {"top": 4.0, "other": n * 1.5 + t}) for n in (1, 2, 3) for t in range(4)]
    for kind in ("mean", "largest", "smallest"):
        pilot = est.pilot_problems(obs, {"top": kind, "other": "mean"}, source=source)
        assert [(p.metric, p.kind) for p in pilot.problems] == [("top", "constant")], kind


NOISY = '''\
import time

def run_trial(cell, trial, seed):
    return {"y": float(seed % 7) * 0.5}
'''


def test_the_timed_trials_give_the_spread_of_each_metric(tmp_path: Path) -> None:
    import statistics

    root = _quest(tmp_path, NOISY)
    probes, why = _measure(root, {"n": [1, 2, 4]}, 10, False)
    assert why == "" and probes is not None
    assert all(set(p.spread) == {"y"} for p in probes)
    from core import trial_runner
    # Instant trials: all 10 runs of the setting are timed, and the spread is their sample standard deviation.
    assert probes[0].timed_trials == 10
    values = [(trial_runner.trial_seed(0, trial_runner.cell_key(probes[0].cell), t) % 7) * 0.5 for t in range(10)]
    assert abs(probes[0].spread["y"] - statistics.stdev(values)) < 1e-9
    assert len(probes[0].trials) == 2, "the pilot still reads the first two trials of each setting"
    assert est.spreads_of(probes)["y"] == max(p.spread["y"] for p in probes)
    e = est.estimate({"n": [1, 2, 4]}, 10, False, probes)
    assert e is not None and e.spreads == est.spreads_of(probes)
    # A simulation run once per setting has no second trial to take a spread from.
    root2 = _quest(tmp_path / "b", TOY_CELL)
    probes2, _ = _measure(root2, {"n": [1, 3]}, 1, True)
    assert probes2 is not None and all(p.spread == {} for p in probes2)


def test_a_smaller_run_timed_again_is_held_to_the_limit_without_the_margin() -> None:
    e = est.Estimate(seconds=100.0, at_least=False, complete=True, cells=1, trials=1)
    assert est.known_too_long(e, 120.0) and not est.known_too_long(e, 120.0, timed_again=True)
    assert est.known_too_long(e, 90.0, timed_again=True)


# --- a study of separate parts: the cost is timed and summed per part ---------------------------------------------------------

PARTS_GRID = {"kind": ["b", "a"], "n": [1, 2, 3, 4, 5, 6], "m": [1, 2, 3]}
PARTS = [{"name": "as", "vary": ["n"], "hold": {"kind": "a", "m": 2}}, {"name": "bs", "vary": ["n"], "hold": {"kind": "b", "m": 1}},
         {"name": "ms", "vary": ["m"], "hold": {"kind": "a", "n": 4}}]


def _parts_grid() -> search.StudyGrid:
    return search.study_grid({"grid": PARTS_GRID, "sub_studies": PARTS})


def test_a_setting_of_every_part_is_a_real_setting_of_that_part() -> None:
    cells = search.part_cells(_parts_grid())
    assert cells == [("as", {"kind": "a", "n": 4, "m": 2}), ("bs", {"kind": "b", "n": 4, "m": 1}),
                     ("ms", {"kind": "a", "n": 4, "m": 2})]
    assert search.part_cells({"kind": ["a", "b"]}) == []  # a grid without parts has none


def test_a_setting_two_parts_share_is_counted_once_in_the_dearer_of_them() -> None:
    grid = search.study_grid({"grid": {"kind": ["a", "b"], "n": [1, 2]}, "sub_studies": [
        {"name": "one", "vary": ["n"], "hold": {"kind": "a"}}, {"name": "two", "vary": ["n"], "hold": {"kind": "a"}},
        {"name": "kinds", "vary": ["kind"], "hold": {"n": 2}}]})
    assert search.grid_size(grid) == 3 and search.settings_once(grid, [1, 0, 2]) == {1: 2, 0: 0, 2: 1}
    base = est.Probe(None, None, {"kind": "a", "n": 2}, 1.0)
    parts = [est.Probe(est.PART, 0, {"kind": "a", "n": 2}, 1.0), est.Probe(est.PART, 1, {"kind": "a", "n": 2}, 1.0),
             est.Probe(est.PART, 2, {"kind": "b", "n": 2}, 10.0)]
    got = est.estimate(grid, 1, True, [base, *parts])
    assert got is not None and got.seconds == 10.0 + 2 * 1.0, "three settings run, not six"
    assert [(n, size) for n, size, _c in got.part_costs] == [("one", 2), ("two", 2), ("kinds", 2)]


def test_the_cost_is_summed_per_part_so_one_costly_part_is_not_averaged_away() -> None:
    grid = _parts_grid()
    base = est.Probe(None, None, {"kind": "a", "n": 4, "m": 2}, 1.0)
    fast = est.Probe(est.PART, 0, {"kind": "a", "n": 4, "m": 2}, 1.0)
    slow = est.Probe(est.PART, 1, {"kind": "b", "n": 4, "m": 1}, 100.0)
    last = est.Probe(est.PART, 2, {"kind": "a", "n": 4, "m": 2}, 1.0)
    old = est.estimate(grid, 1, True, [base])  # what the timing of the base alone says: every setting costs about 1 s
    new = est.estimate(grid, 1, True, [base, fast, slow, last])
    assert old is not None and new is not None and old.seconds < 20 and not old.at_least
    assert new.seconds == 5 * 1.0 + 6 * 100.0 + 3 * 1.0 and new.parts == 3 and new.parts_timed == 3
    assert [(n, size) for n, size, _c in new.part_costs] == [("as", 6), ("bs", 6), ("ms", 3)]
    # a part not timed counts at the base's cost, and the estimate says it is a lower bound
    cut = est.estimate(grid, 1, True, [base, fast])
    assert cut is not None and cut.at_least and cut.parts_timed == 1
    assert "lower bound" in est.says(cut, 100.0) and "1 of the study's 3 parts" in est.says(cut, 100.0)
    # a study of one grid is estimated as before
    plain = {"n": [1, 2, 3]}
    one = est.estimate(plain, 1, True, [est.Probe(None, None, {"n": 2}, 1.0), est.Probe("n", 0, {"n": 1}, 1.0),
                                        est.Probe("n", 2, {"n": 3}, 1.0)])
    assert one is not None and one.parts == 0 and abs(one.seconds - 3.0) < 1e-9


class _SlowPart(SharedInterpreterExecutor):
    """Runs the toy simulation, except that a setting of kind ``b`` with m = 1 runs out of its allowance."""

    def __init__(self) -> None:
        super().__init__(python_version="3.11")

    async def execute(self, cmd, *, cwd, timeout_s, env=None):  # noqa: ANN001, ANN201
        import json

        cell = json.loads((Path(cwd) / cmd[2]).read_text(encoding="utf-8"))["cell"]
        if cell.get("kind") == "b" and cell.get("m") == 1:
            return ExecutionResult(returncode=-1, stdout="", stderr="", duration_s=float(timeout_s), timed_out=True)
        return await super().execute(cmd, cwd=cwd, timeout_s=timeout_s, env=env)


def test_replay_a_part_that_never_finishes_makes_the_estimate_a_lower_bound_over_the_limit(tmp_path: Path) -> None:
    root = _quest(tmp_path, TOY_CELL.replace("0.2 * cell[\"n\"]", "0.01 * cell[\"n\"]"))
    grid, ex = _parts_grid(), _SlowPart()
    probes, why = asyncio.run(est.measure(ex, sys.executable, root, "code/simulate.py", grid, runs=1, deterministic=True,
                                          limit_s=600.0, budget_s=600.0))
    assert why == "" and probes is not None
    # each part is timed (a part whose costliest-looking setting differs from its middle one is timed at both)
    assert sorted({p.index for p in probes if p.axis == est.PART}) == [0, 1, 2], "a setting of every part was timed"
    e = est.estimate(grid, 1, True, probes)
    assert e is not None and e.at_least and est.known_too_long(e, 600.0)
    # timed as before (no setting of the parts), the same study looks small: the slow part is never reached
    before = est.estimate(grid, 1, True, [p for p in probes if p.axis != est.PART])
    assert before is not None and not est.known_too_long(before, 600.0)


def test_settings_run_at_once_spread_the_work_but_never_beat_the_costliest_setting() -> None:
    grid = {"mesh": [8, 16, 32], "damping": [0.1, 0.5]}
    probes = [est.Probe(None, None, {"mesh": 16, "damping": 0.5}, 10.0),
              est.Probe("mesh", 0, {"mesh": 8, "damping": 0.5}, 5.0),
              est.Probe("mesh", 2, {"mesh": 32, "damping": 0.5}, 40.0),
              est.Probe("damping", 0, {"mesh": 16, "damping": 0.1}, 20.0)]
    serial = est.estimate(grid, 5, False, probes)
    assert serial is not None and serial.at_once == 1
    # Four at once, each twice as slow as alone: the work spread over four, each setting doubled.
    four = est.estimate(grid, 5, False, probes, at_once=4, slowdown=2.0)
    assert four is not None and abs(four.seconds - serial.seconds * 2.0 / 4) < 1e-9
    assert four.work_seconds == serial.seconds and four.at_once == 4 and four.slowdown == 2.0
    # Eight at once with no slowdown: spread over eight would be less than the costliest timed setting (40 s) takes.
    eight = est.estimate(grid, 5, False, probes, at_once=8)
    assert eight is not None and eight.seconds == 40.0
    line = est.says(four, 3600)
    assert "4 settings run at the same time, each taking 2.0 times as long as alone, as FI measured" in line
    assert "the run takes at least as long as its costliest setting" in line
    assert "at the same time" not in est.says(serial, 3600)
    # The fit for the time allowed reads the same wall time.
    assert est.seconds_at(grid, 5, 5, False, probes, at_once=4, slowdown=2.0) == four.seconds


def test_each_setting_s_expected_cost_follows_the_timed_ones() -> None:
    grid = {"mesh": [8, 16, 32], "damping": [0.1, 0.5]}
    probes = [est.Probe(None, None, {"mesh": 16, "damping": 0.5}, 10.0),
              est.Probe("mesh", 2, {"mesh": 32, "damping": 0.5}, 40.0),
              est.Probe("damping", 0, {"mesh": 16, "damping": 0.1}, 20.0)]
    cost = est.setting_cost(grid, probes)
    assert cost is not None
    assert abs(cost({"mesh": 32, "damping": 0.1}) - 80.0) < 1e-9 and abs(cost({"mesh": 16, "damping": 0.5}) - 10.0) < 1e-9
    assert est.setting_cost(grid, probes[1:]) is None, "no cost without the base"


def test_a_setting_of_many_values_is_timed_at_its_quarter_points_too() -> None:
    grid = {"length": list(range(12)), "rate": [1, 2, 3]}
    timed = sorted(i for axis, i, _c in est.probe_cells(grid) if axis == "length")
    assert timed == [0, 3, 9, 11], "the ends and the quarter points; the middle is the base"
    assert sorted(i for axis, i, _c in est.probe_cells(grid) if axis == "rate") == [0, 2]


def _warm(axis, index, cell, seconds, first=None):  # noqa: ANN001, ANN202
    return est.Probe(axis, index, dict(cell), seconds, first_s=first)


def test_what_a_new_value_pays_once_is_counted_once_per_value_not_at_every_setting() -> None:
    # 7 values of "material" x 9 of "size": each new material costs 100 s once, every setting 10 s after that.
    grid = {"material": list(range(7)), "size": list(range(9))}
    base = {"material": 3, "size": 4}
    probes = [_warm(None, None, base, 10.0, 110.0),
              _warm("material", 0, {**base, "material": 0}, 10.0, 110.0), _warm("material", 6, {**base, "material": 6}, 10.0, 110.0),
              *[_warm("size", i, {**base, "size": i}, 10.0) for i in (0, 2, 6, 8)]]
    e = est.estimate(grid, 1, True, probes)
    assert e is not None and e.once_axes == ["material"]
    assert abs(e.once_s - 700.0) < 1 and abs(e.seconds - (63 * 10.0 + 700.0)) < 1, "7 x 100 once, 63 x 10 per setting"
    old = est.estimate(grid, 1, True, [est.Probe(p.axis, p.index, p.cell, p.first_s or p.seconds) for p in probes])
    assert old is not None and old.seconds > 1.2 * e.seconds, "each material's first time counted at all its sizes"
    assert "paid once by each new value of material" in est.says(e, 3600)


def test_a_simulation_that_shares_nothing_between_settings_is_timed_as_before() -> None:
    grid = {"a": [1, 2, 3], "b": [1, 2, 3]}
    probes = [est.Probe(None, None, {"a": 2, "b": 2}, 10.0), est.Probe("a", 0, {"a": 1, "b": 2}, 10.0),
              est.Probe("a", 2, {"a": 3, "b": 2}, 10.0), est.Probe("b", 0, {"a": 2, "b": 1}, 10.0),
              est.Probe("b", 2, {"a": 2, "b": 3}, 10.0)]
    e = est.estimate(grid, 1, True, probes)
    assert e is not None and e.once_s == 0 and e.once_axes == [] and abs(e.seconds - 90.0) < 1e-6


def test_a_cost_paid_once_for_the_whole_study_is_counted_once() -> None:
    grid = {"a": [1, 2, 3]}
    probes = [est.Probe(None, None, {"a": 2}, 1.0, first_s=31.0), est.Probe("a", 0, {"a": 1}, 1.0),
              est.Probe("a", 2, {"a": 3}, 1.0)]
    e = est.estimate(grid, 1, True, probes)
    assert e is not None and e.once_axes == [] and abs(e.seconds - 33.0) < 1e-6


CACHED = '''
import json, time
from pathlib import Path

def run_cell(cell):
    store = Path("cache_{}.json".format(cell["material"]))
    if not store.exists():
        time.sleep(3.0)
        store.write_text("{}")
    time.sleep(0.05)
    return {"y": float(cell["material"] + cell["size"])}
'''


def test_a_simulation_whose_settings_share_a_cache_is_timed_for_what_a_new_value_pays_once(tmp_path: Path) -> None:
    root = _quest(tmp_path, CACHED)
    grid = {"material": [1, 2, 3], "size": list(range(10))}
    probes, why = _measure(root, grid, 1, True)
    assert why == "" and probes is not None
    base = probes[0]
    assert base.first_s is not None and base.once_s > 1.0, "the base was run again and took far less"
    e = est.estimate(grid, 1, True, probes)
    assert e is not None and e.once_axes == ["material"]
    # 3 new materials at 3 s once, 30 settings at 0.05 s plus a process start each; without the split every setting
    # with a timed material would count its 1.5 s
    assert 4.5 < e.once_s < 13.5, "about 3 x 3 s"
    first = est.estimate(grid, 1, True, [est.Probe(p.axis, p.index, p.cell, p.first_s or p.seconds) for p in probes])
    assert first is not None and e.seconds < first.seconds


def test_a_base_past_its_allowance_is_given_longer_before_the_study_is_called_too_long(monkeypatch) -> None:  # noqa: ANN001
    """A first run that fills a cache took longer than its share of the time allowed: cut there, the study looked many times
    longer than it takes. The base is run again with up to a twentieth of the time allowed, then split as usual."""
    calls: list[int] = []

    async def fake(executor, python, root, module, cell, *, runs, deterministic, timeout_s, **_k):  # noqa: ANN001, ANN202
        calls.append(timeout_s)
        if len(calls) == 1:
            return est.Probe(None, None, dict(cell), float(timeout_s), at_least=True), ""
        if len(calls) == 2:
            return est.Probe(None, None, dict(cell), 400.0), ""
        return est.Probe(None, None, dict(cell), 12.0), ""

    monkeypatch.setattr(est, "_time_one", fake)
    probes, why = asyncio.run(est.measure(None, sys.executable, Path("."), "code/simulate.py", {"a": list(range(240))}, runs=1,
                                          deterministic=True, limit_s=28800.0, budget_s=3600.0))
    assert why == "" and probes is not None
    assert calls[:2] == [360, 1440], "the allowance (3 x 8 h / 240) first, then a twentieth of 8 h"
    base = probes[0]
    assert not base.at_least and base.seconds == 12.0 and base.first_s == 400.0


def test_the_slowdown_beside_others_is_timed_with_each_process_on_its_share_of_the_cores(monkeypatch) -> None:  # noqa: ANN001
    """What running settings at once costs is timed as the study runs them: alone as the setting was timed, beside the
    others each with its share of the cores."""
    seen: list[str | None] = []

    async def timed(*a, name, env, **k):  # noqa: ANN001, ANN003
        seen.append((env or {}).get("OMP_NUM_THREADS"))
        return est.Probe(None, None, {}, 1.0), ""

    monkeypatch.setattr(est, "_time_one", timed)
    monkeypatch.setattr("os.cpu_count", lambda: 16)
    factor, _ = asyncio.run(est.slowdown_at_once(None, sys.executable, Path("."), "m.py", {}, at_once=4, runs=1,
                                                 deterministic=True, timeout_s=10, env={"PATH": "p"}, thresholds={}))
    assert factor == 1.0 and seen == [None, "4", "4", "4", "4"]



# ---- the time range: one number and a clause at the start, the range kept in the record, a running study told once -----------


def _long_estimate(timed: int, cells: int) -> est.Estimate:
    return est.Estimate(seconds=4 * 3600.0 / est.SAFETY, at_least=False, complete=True, cells=cells, trials=cells, timed=timed)


def test_a_long_estimate_with_few_settings_timed_says_so_and_gives_no_range() -> None:
    line = est.says(_long_estimate(1, 16), 10 * 3600.0)
    assert line.startswith("FI estimates the experiment takes about 4 h;")
    assert "only 1 of the study's 16 settings was timed, so this may be far off" in line
    assert " to " not in line.split("limit is")[1]  # no range on screen
    assert "may be far off" not in est.says(_long_estimate(12, 16), 10 * 3600.0)  # most settings timed


def test_a_short_estimate_says_no_clause() -> None:
    short = est.Estimate(seconds=600.0, at_least=False, complete=True, cells=10, trials=10, timed=2)
    assert "far off" not in est.says(short, 3600.0) and est.time_range(600.0, 2, 10) is None


def test_the_record_carries_the_range(tmp_path: Path) -> None:
    assert est.write_record(tmp_path, {"estimate_s": 4 * 3600.0, "timed": 1, "cells": 100})
    low, high = est.read_record(tmp_path)["range_s"]
    assert 0 < low < 4 * 3600.0 < high
    assert est.write_record(tmp_path, {"estimate_s": 600.0, "timed": 1, "cells": 100})
    assert "range_s" not in est.read_record(tmp_path)


def test_the_time_left_is_what_the_longest_setting_still_needs() -> None:
    # 30 quick settings done, one slow one with 40 trials of 6 minutes to go: 4 h, not the mean of the trials so far
    quick = [(0, 2.0, None)] * 30
    assert est.time_left([*quick, (40, 360.0, None)], 16) == 40 * 360.0
    # many settings left share the processes
    assert est.time_left([(10, 5.0, None)] * 32, 16) == 32 * 50.0 / 16
    # a setting not started yet: what FI expected of it, corrected by what the others took against theirs
    assert est.time_left([(0, 4.0, 2.0), (10, None, 30.0)], 4) == 10 * 60.0
    assert est.time_left([(0, 4.0, None), (10, None, None)], 4) == 40.0  # nothing expected: the mean of the others
    assert est.time_left([(10, None, 3.0)], 4) is None  # no trial timed yet: not guessed
    assert est.time_left([(0, 3.0, 1.0)], 4) == 0.0
    assert est.progress_line(30, 31, 310, 350, 7200.0, 40 * 360.0) == "30 of 31 settings done, about 4 h left"
    assert est.left_the_range(310, 350, 7200.0, [3600.0, 10800.0], 7200.0, 14400.0) == (
        "FI now expects the study to take about 6 h in all, not about 2 h as first said.")


def test_the_sentence_for_a_study_that_left_the_range() -> None:
    rng = [1800.0, 20000.0]
    assert est.left_the_range(30, 100, 3600.0, rng, 14400.0) == ""          # projects 3 h 20 min: inside
    assert est.left_the_range(5, 100, 10.0, rng, 14400.0) == ""             # under 20% done
    assert est.left_the_range(30, 100, 36000.0, None, 14400.0) == ""        # no range kept
    assert est.left_the_range(30, 100, 36000.0, rng, 14400.0) == "FI now expects the study to take about 33 h in all, not about 4 h as first said."


def test_a_study_that_left_the_range_is_told_once_on_the_console(tmp_path: Path) -> None:
    from core.engine_review import ReviewStageMixin

    shown: list[str] = []

    class Eng(ReviewStageMixin):
        _log = type("L", (), {"info": staticmethod(lambda *a, **k: None)})()

        def _progress(self, text: str) -> None:
            shown.append(text)

    sentences = iter(["FI now expects the study to take about 9 h in all.", "", ""])

    async def work() -> int:
        await asyncio.sleep(0.3)
        return 1

    assert asyncio.run(Eng()._await_with_heartbeat(work(), label="x", interval_s=0.05, alarm=lambda: next(sentences, ""))) == 1
    assert shown == ["[execute] FI now expects the study to take about 9 h in all."]


# ---- the running study's check of the time range: where its clock, its counts and its "told" mark come from ---------------


def _runner(root: Path, **kw):  # type: ignore[no-untyped-def]
    (root / "code").mkdir(parents=True, exist_ok=True)
    (root / "code" / "simulate.py").write_text("def run_trial(cell, trial, seed):\n    return {}\n", encoding="utf-8")
    runner = trial_runner.TrialsRunner(
        SharedInterpreterExecutor(python_version="3.11"), quest_root=root, protocol={"grid": {"n": [1, 2]}, "runs_per_setting": 4},
        deterministic=False, simulate=root / "code" / "simulate.py", analysis=root / "code" / "simulate.py")
    for k, v in kw.items():
        setattr(runner, k, v)
    return runner


def _task(root: Path, name: str, done: int, total: int = 4) -> dict:
    line = '{"status": "ok", "nonce": "%s"}\n' % name
    (root / f"{name}.jsonl").write_text(line * done, encoding="utf-8")
    return {"out": f"{name}.jsonl", "nonce": name, "trials": list(range(total))}


def _kept_range(root: Path) -> None:
    assert est.write_record(root, {"estimate_s": 4 * 3600.0, "timed": 1, "cells": 100})


def test_the_running_study_says_the_time_its_slowest_setting_still_needs(tmp_path: Path) -> None:
    """Quick settings done and a slow one still running: each setting's own trials say what it still needs."""
    def task(name: str, took: float, done: int, total: int) -> dict:
        # the simulation returned a value named like FI's own: FI's stands last in the line
        line = '{"nonce": "%s", "status": "ok", "values": {"duration_s": 9999.0}, "duration_s": %s}\n' % (name, took)
        (tmp_path / f"{name}.jsonl").write_text(line * done, encoding="utf-8")
        return {"out": f"{name}.jsonl", "nonce": name, "trials": list(range(total)), "cell": {}, "index": 0}

    runner = _runner(tmp_path, at_once=4)
    runner._note_plan([task("quick", 0.5, 0, 100), task("slow", 360.0, 0, 50)])
    task("quick", 0.5, 100, 100)
    slow = task("slow", 360.0, 10, 50)
    assert runner.progress_text() == "1 of 2 settings done, about 4 h left"
    # the file grows: only its new lines are read, and none counts twice
    with open(tmp_path / slow["out"], "a", encoding="utf-8") as fh:
        fh.write((tmp_path / slow["out"]).read_text(encoding="utf-8"))
    assert runner.progress_text() == "1 of 2 settings done, about 3 h left"


def test_a_setting_still_running_is_read_in_the_copy_it_runs_in(tmp_path: Path) -> None:
    """A setting's file reaches the quest only when the setting ends: until then its trials are counted in its copy."""
    import sys
    import time

    from core import outside_run

    (tmp_path / "code").mkdir()
    (tmp_path / ".fi" / "trials").mkdir(parents=True)
    (tmp_path / "code" / "slow.py").write_text(
        "import sys, time, pathlib\n"
        "out = open(sys.argv[1], 'w', encoding='utf-8')\n"
        "line = '{\"nonce\": \"n\", \"status\": \"ok\", \"duration_s\": 360.0}\\n'\n"
        "out.write(line * 10); out.flush()\n"
        "stop = pathlib.Path(sys.argv[2])\n"
        "while not stop.exists():\n    time.sleep(0.05)\n"
        "out.write(line * 40); out.close()\n", encoding="utf-8")
    task = {"out": ".fi/trials/cell0.out.jsonl", "nonce": "n", "trials": list(range(50)), "cell": {}, "index": 0}
    stop = tmp_path.parent / f"{tmp_path.name}_stop"
    said: list[str] = []

    async def study() -> None:
        runner = _runner(tmp_path, at_once=4)
        runner._note_plan([task])
        box = outside_run.OutsideExecutor(SharedInterpreterExecutor(python_version="3.11"), tmp_path, base=tmp_path / "copies")
        run = asyncio.ensure_future(box.execute([sys.executable, "code/slow.py", task["out"], str(stop)], cwd=tmp_path, timeout_s=60))
        until = time.monotonic() + 40
        while time.monotonic() < until and not run.done() and "left" not in runner.progress_text():
            await asyncio.sleep(0.05)
        said.append(runner.progress_text())
        assert not (tmp_path / task["out"]).exists()
        stop.write_text("", encoding="utf-8")
        await run
        said.append(runner.progress_text())

    asyncio.run(study())
    assert said == ["0 of 1 setting done, about 4 h left", "1 of 1 setting done"]
    assert not outside_run._copies and not list((tmp_path / "copies").iterdir())


def test_a_batch_planned_later_does_not_restart_the_clock(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner._note_plan([_task(tmp_path, "a", 0)])
    first = runner._plan_started
    import time

    time.sleep(0.05)
    runner._note_plan([_task(tmp_path, "a", 0), _task(tmp_path, "b", 0)])
    assert runner._plan_started == first


def test_a_study_planned_a_batch_at_a_time_gets_no_range_sentence(tmp_path: Path) -> None:
    _kept_range(tmp_path)
    runner = _runner(tmp_path, first_cells=50)
    runner._note_plan([_task(tmp_path, "a", 2)])
    runner._plan_started -= 36000.0
    runner.progress_text()
    assert runner.progress_alarm() == ""


def test_trials_already_in_the_results_are_not_this_runs_work(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner._note_plan([_task(tmp_path, "a", 4), _task(tmp_path, "b", 0)])  # "a" was run by an earlier check
    _task(tmp_path, "b", 1)
    runner.progress_text()
    assert runner._counts == (1, 4)  # one of the four trials this run has to do, not five of eight


def test_the_range_sentence_is_said_once_and_not_again_after_a_resume(tmp_path: Path) -> None:
    _kept_range(tmp_path)
    runner = _runner(tmp_path)
    runner._note_plan([_task(tmp_path, "a", 0), _task(tmp_path, "b", 0)])
    _task(tmp_path, "a", 4)  # half of the trials done after (pretend) 40 hours: the total projects to 80 h
    runner._plan_started -= 40 * 3600.0
    runner.progress_text()
    assert runner.progress_alarm().startswith("FI now expects the study to take about 3 days 8 h in all")
    assert runner.progress_alarm() == ""
    assert est.read_record(tmp_path).get("range_said") is True
    resumed = _runner(tmp_path)  # the quest is started again from its record
    resumed._note_plan([_task(tmp_path, "a", 0), _task(tmp_path, "b", 0)])
    _task(tmp_path, "a", 4)
    resumed._plan_started -= 40 * 3600.0
    resumed.progress_text()
    assert resumed.progress_alarm() == ""


def test_the_range_sentence_reads_no_result_file_again(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    _kept_range(tmp_path)
    runner = _runner(tmp_path)
    runner._note_plan([_task(tmp_path, "a", 0)])
    _task(tmp_path, "a", 3)
    runner._plan_started -= 40 * 3600.0
    runner.progress_text()
    monkeypatch.setattr(runner, "_trials_in", lambda task: (_ for _ in ()).throw(AssertionError("read again")))
    assert runner.progress_alarm() != ""


def test_a_study_partly_done_before_this_run_gets_no_range_sentence(tmp_path: Path) -> None:
    _kept_range(tmp_path)
    runner = _runner(tmp_path)
    runner._note_plan([_task(tmp_path, "a", 4), _task(tmp_path, "b", 0)])  # half of the trials were run by an earlier check
    _task(tmp_path, "b", 4)
    runner._plan_started -= 40 * 3600.0
    runner.progress_text()
    assert runner.progress_alarm() == ""


def test_a_setting_run_again_alone_gets_no_range_sentence(tmp_path: Path) -> None:
    _kept_range(tmp_path)
    runner = _runner(tmp_path)
    plan = [_task(tmp_path, "a", 0), _task(tmp_path, "b", 0)]
    runner._note_plan(plan)
    plan[0]["out"] = "a.alone.jsonl"  # a shared process died: the setting gets a results file of its own
    _task(tmp_path, "b", 4)
    runner._plan_started -= 40 * 3600.0
    runner.progress_text()
    assert runner.progress_alarm() == ""


def test_the_sentence_waits_when_its_mark_cannot_be_kept(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    _kept_range(tmp_path)
    runner = _runner(tmp_path)
    runner._note_plan([_task(tmp_path, "a", 0)])
    _task(tmp_path, "a", 3)
    runner._plan_started -= 40 * 3600.0
    runner.progress_text()
    monkeypatch.setattr(est, "write_record", lambda *a, **k: False)
    assert runner.progress_alarm() == ""
    monkeypatch.undo()
    assert runner.progress_alarm() != ""  # the next heartbeat says it, and keeps the mark


def test_a_record_whose_range_is_not_numbers_means_no_range(tmp_path: Path) -> None:
    assert est.left_the_range(30, 100, 36000.0, "ab", 14400.0) == ""
    assert est.left_the_range(30, 100, 36000.0, ["x", None], 14400.0) == ""
    assert est.left_the_range(30, 100, 36000.0, [1800.0, 20000.0], "soon").startswith("FI now expects")


def test_a_write_that_cannot_finish_leaves_the_record_as_it_was(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    assert est.write_record(tmp_path, {"estimate_s": 7.0})
    monkeypatch.setattr(est.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("full")))
    assert est.write_record(tmp_path, {"estimate_s": 9.0}) is False
    monkeypatch.undo()
    assert est.read_record(tmp_path)["estimate_s"] == 7.0


KIND_AWARE = '''
import os
import time

def run_cell(cell):
    if os.environ.get("FI_CELL_KIND") != "search":
        time.sleep(3.0)  # a whole row of the study: a search of its own
    return {"y": float(cell["n"])}
'''


def test_a_setting_is_timed_as_the_call_it_stands_for(tmp_path: Path) -> None:
    """A code that does a whole search for a row of the study and one design for a search's evaluation: a search's
    design is timed as a search evaluation, not as a row of the study."""
    root = _quest(tmp_path, KIND_AWARE)

    def timed(**kind: str) -> float:
        probe, why = asyncio.run(est._time_one(
            SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", {"n": 1},
            runs=1, deterministic=True, timeout_s=60, env=None, thresholds=None, **kind))
        assert probe is not None, why
        return probe.seconds

    assert timed() - timed(kind="search") > 2.0  # the process start is in both


# --- only settings the study runs are timed ------------------------------------------------------------------------------------

OUTLETS_GRID = {"flow": ["free", "piped"], "tanks": [10, 20, 30], "head": [0, 1, 2, 3]}
OUTLETS = [{"name": "heads", "vary": ["head", "tanks"], "hold": {"flow": "free"}},
           {"name": "piped", "vary": ["flow"], "hold": {"tanks": 10, "head": 0}}]


def test_replay_a_study_of_sub_studies_is_timed_at_its_own_settings_only() -> None:
    """The middle of every setting together (piped, 20 tanks, head 2) is in no sub-study. FI timed it first, it did not finish,
    and the whole study was costed at it: 6,711 times the time left, for a study whose settings take seconds."""
    grid = search.study_grid({"grid": OUTLETS_GRID, "sub_studies": OUTLETS})
    assert search.has_setting(grid, {"flow": "free", "tanks": 20, "head": 2})
    assert not search.has_setting(grid, {"flow": "piped", "tanks": 20, "head": 2})
    assert search.has_setting({"flow": ["free"]}, {"flow": "free"}), "a plain grid has every combination"
    cells = est.probe_cells(grid)
    assert cells[0] == (None, None, {"flow": "free", "tanks": 20, "head": 2}), "the middle of the largest sub-study"
    assert len(cells) > 1 and all(search.has_setting(grid, c) for _a, _i, c in cells)
    # every end the study has is still timed, and none of them is the base's own value
    assert sorted((a, i) for a, i, _c in cells[1:]) == [("head", 0), ("head", 3), ("tanks", 0), ("tanks", 2)]
    # the costly ends together: only a setting the study has
    assert est.corner_cell(grid, {"flow": 1, "tanks": 2}) in (
        {"flow": "free", "tanks": 30, "head": 2}, {"flow": "piped", "tanks": 10, "head": 0})


class _PipedNeverEnds(SharedInterpreterExecutor):
    """Runs the toy simulation; a piped setting runs out of its allowance."""

    def __init__(self) -> None:
        super().__init__(python_version="3.11")
        self.piped: list[int] = []
        self.cells: list[dict] = []

    async def execute(self, cmd, *, cwd, timeout_s, env=None):  # noqa: ANN001, ANN201
        import json

        cell = json.loads((Path(cwd) / cmd[2]).read_text(encoding="utf-8"))["cell"]
        self.cells.append(cell)
        if cell["flow"] == "piped":
            self.piped.append(int(timeout_s))
            return ExecutionResult(returncode=-1, stdout="", stderr="", duration_s=float(timeout_s), timed_out=True)
        return await super().execute(cmd, cwd=cwd, timeout_s=timeout_s, env=env)


def test_replay_one_part_that_never_finishes_is_not_what_the_others_are_costed_at(tmp_path: Path) -> None:
    root = _quest(tmp_path, TOY_CELL.replace('0.2 * cell["n"]', '0.001 * cell["tanks"]').replace('cell["n"]', 'cell["head"]'))
    grid, ex = search.study_grid({"grid": OUTLETS_GRID, "sub_studies": OUTLETS}), _PipedNeverEnds()
    probes, why = asyncio.run(est.measure(ex, sys.executable, root, "code/simulate.py", grid, runs=1, deterministic=True,
                                          limit_s=6000.0, budget_s=6000.0))
    assert why == "" and probes is not None
    assert all(search.has_setting(grid, c) for c in ex.cells)
    # the part that does not finish is given more time only after every other setting was timed
    assert ex.cells[-1]["flow"] == "piped" and ex.piped[-1] > ex.piped[0]
    e = est.estimate(grid, 1, True, probes)
    assert e is not None and e.at_least
    costs = {name: cost for name, _size, cost in e.part_costs}
    assert costs["heads"] < 30 < costs["piped"], "each part at its own cost"


FIRST_RUNS_DEAR = '''
import time

def run_trial(cell, trial, seed):
    time.sleep(cell["slow"] if trial < 7 else 0.01)
    return {"y": 1.0 + trial}
'''


def test_replay_a_setting_whose_first_runs_do_more_is_not_costed_at_them(tmp_path: Path) -> None:
    """A simulation that sweeps in the first runs of a setting only was costed at all its runs: 30 times too long."""
    root = _quest(tmp_path, FIRST_RUNS_DEAR)
    ex = SharedInterpreterExecutor(python_version="3.11")

    def timed(slow: float) -> est.Probe:
        got, why = asyncio.run(est._time_one(ex, sys.executable, root, "code/simulate.py", {"slow": slow}, runs=200,
                                             deterministic=False, timeout_s=60, env=None, thresholds=None))
        assert got is not None, why
        return got

    dear, dearer = timed(2.0), timed(3.0)
    assert dear.seconds > 390, "every run at the first ones' time"
    out, first = asyncio.run(est.later_runs(ex, sys.executable, root, "code/simulate.py", [dear, dearer], runs=200, budget_s=300))
    assert first == 7, "found by timing runs in between"
    assert [p.cell for p in out] == [{"slow": 2.0}, {"slow": 3.0}]
    assert 14 < out[0].seconds < 30 and 21 < out[1].seconds < 40
    assert 14 < out[0].at(100, 200).seconds < 30, "fewer runs leave the dear ones"


def test_a_setting_whose_runs_all_cost_the_same_keeps_its_timing(tmp_path: Path) -> None:
    root = _quest(tmp_path, FIRST_RUNS_DEAR.replace("trial < 7", "True"))
    ex = SharedInterpreterExecutor(python_version="3.11")
    p, _why = asyncio.run(est._time_one(ex, sys.executable, root, "code/simulate.py", {"slow": 1.2}, runs=200,
                                        deterministic=False, timeout_s=60, env=None, thresholds=None))
    assert p is not None
    assert asyncio.run(est.later_runs(ex, sys.executable, root, "code/simulate.py", [p], runs=200, budget_s=300)) == ([p], None)


def test_a_last_run_as_dear_as_the_first_ones_is_not_waited_for(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A setting whose runs take half an hour each: the last run is stopped once it is known to be no cheaper, and no other
    setting is asked (it was given twice the first runs' time, then the next setting the same)."""
    given: list[tuple[dict, int]] = []

    async def never_ends(_ex, _py, _root, _module, cell, *, timeout_s, **_kw):  # noqa: ANN001, ANN003, ANN202
        given.append((cell, timeout_s))
        return est.Probe(None, None, cell, float(timeout_s), at_least=True, given_s=float(timeout_s)), ""

    monkeypatch.setattr(est, "_time_one", never_ends)
    unfinished = [est.Probe(None, None, {"n": n}, 200 * 1600.0, at_least=True) for n in (1, 2)]
    out, dear = asyncio.run(est.later_runs(None, "python", tmp_path, "m.py", unfinished, runs=200, budget_s=9000))
    assert (out, dear) == (unfinished, None) and given == [({"n": 1}, 1630)]
    given.clear()
    timed = [est.Probe(None, None, {"n": n}, 200 * 900.0, fixed_s=0.0, per_trial_s=900.0, timed_trials=2) for n in (1, 2)]
    asyncio.run(est.later_runs(None, "python", tmp_path, "m.py", timed, runs=200, budget_s=9000))
    assert given == [({"n": 1}, 330)], "a third of what the first ones took"
    given.clear()
    timed[0].fixed_s = 90.0
    asyncio.run(est.later_runs(None, "python", tmp_path, "m.py", timed, runs=200, budget_s=9000))
    assert given == [({"n": 1}, 390)], "a slow start is not taken for a dear run"
    timed[0].fixed_s = 0.0
    given.clear()
    asyncio.run(est.later_runs(None, "python", tmp_path, "m.py", timed, runs=200, budget_s=100))
    assert [c for c, _t in given] == [{"n": 1}, {"n": 2}], "stopped by the time for timing: nothing is known of it"


def test_two_slow_first_runs_may_be_chance_and_count_in_the_mean_of_the_timed_runs(tmp_path: Path) -> None:
    root = _quest(tmp_path, FIRST_RUNS_DEAR.replace("trial < 7", "trial < 2"))
    ex = SharedInterpreterExecutor(python_version="3.11")
    p = est.Probe(None, None, {"slow": 2.0}, 400.0, fixed_s=0.0, per_trial_s=2.0, timed_trials=2)
    out, first = asyncio.run(est.later_runs(ex, sys.executable, root, "code/simulate.py", [p], runs=200, budget_s=300))
    assert first is None
    assert 100 < out[0].seconds < 300, "two of the four runs timed were slow: neither all of them nor none"
    slower = est.Probe(None, None, {"slow": 1.5}, 300.0, fixed_s=0.0, per_trial_s=1.5, timed_trials=2)
    out, _first = asyncio.run(est.later_runs(ex, sys.executable, root, "code/simulate.py", [p, slower], runs=200, budget_s=300))
    assert 190 < out[1].seconds < 260, "its own three timed runs, not the other setting's cheap ones"


def test_the_ask_for_a_smaller_study_says_which_part_takes_the_time() -> None:
    from core.engine_base import _resize_request

    timed = est.Estimate(seconds=2000.0, at_least=False, complete=True, cells=14, trials=140, work_seconds=2000.0,
                         part_costs=[("heads", 12, 10.0), ("piped", 2, 940.0)])
    said = _resize_request("too long", timed, 900.0, {"grid": OUTLETS_GRID, "sub_studies": OUTLETS, "runs_per_setting": 10})
    assert "`piped`: 2 settings of about 940 s each, 94% of the time" in said
    assert "`heads`: 12 settings of about 10 s each, 6% of the time" in said and said.index("`piped`:") < said.index("`heads`:")
    assert "take at most 600 s (now 2,000 s)" in said and "Cut no further than this needs" in said
    assert "no single setting takes more than" not in said, "one setting after another: the total is the only limit"


def test_a_setting_only_a_smaller_sub_study_varies_is_timed_at_both_its_ends() -> None:
    grid = search.study_grid({"grid": {"a": list(range(1, 10)), "b": list(range(1, 10)), "m": ["p", "q", "r", "s"]},
                              "sub_studies": [{"name": "map", "vary": ["a", "b"], "hold": {"m": "p"}},
                                              {"name": "methods", "vary": ["m"], "hold": {"a": 1, "b": 1}}]})
    assert "m" not in {axis for axis, _i, _c in est.probe_cells(grid)}
    ends = est.part_end_cells(grid, [])
    assert [(k, c["m"]) for k, c in ends] == [(1, "p"), (1, "s")]
    assert all(search.has_setting(grid, c) for _k, c in ends)
    assert est.part_end_cells(grid, [ends[0][1]]) == ends[1:]
    assert est.part_end_cells({"a": [1, 2]}, []) == []


def test_sharing_processes_is_not_tried_when_the_runs_alone_do_not_fit() -> None:
    grid = {"a": list(range(20))}

    def timed(start: float, run: float) -> list[est.Probe]:
        return [est.Probe(axis, index, cell, start + 10 * run, fixed_s=start, per_trial_s=run, timed_trials=3)
                for axis, index, cell in est.probe_cells(grid)]

    # 20 settings of 10 runs: 40 s of runs each is 800 s, whatever the starts cost
    assert est.runs_alone_too_long(grid, 10, False, timed(1.0, 4.0), 500.0)
    assert not est.runs_alone_too_long(grid, 10, False, timed(100.0, 1.0), 500.0), "the starts are what does not fit"
    assert not est.runs_alone_too_long(grid, 10, False, timed(1.0, 4.0), 500.0, at_once=4, slowdown=2.0)
    unknown = [est.Probe(p.axis, p.index, p.cell, p.seconds) for p in timed(1.0, 4.0)]
    assert not est.runs_alone_too_long(grid, 10, False, unknown, 500.0), "not measured apart: it is tried"


# --- a study stopped during its timing ----------------------------------------------------------------------------------

def test_the_settings_timed_before_a_stop_are_not_timed_again(tmp_path: Path) -> None:
    root = _quest(tmp_path, TOY_CELL)
    kept: dict[str, est.Probe] = {}

    def keep(p: est.Probe) -> None:
        kept[est.probe_key(p.cell, 1)] = p
        assert est.keep_timed(root, kept, deterministic=True)
        if len(kept) == 2:
            raise KeyboardInterrupt  # the study is stopped after its second timed setting

    def timing(cached: dict[str, est.Probe], keep) -> list[est.Probe]:  # noqa: ANN001
        probes, why = asyncio.run(est.measure(
            SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", {"n": [1, 2, 3]}, runs=1,
            deterministic=True, limit_s=600.0, budget_s=600.0, cached=cached, keep=keep))
        assert probes is not None and why == ""
        return probes

    try:
        timing({}, keep)
    except KeyboardInterrupt:
        pass
    before = est.timed_before(root, 600.0, deterministic=True)
    assert before == kept and len(before) == 2
    timed_now: list[est.Probe] = []
    probes = timing(before, timed_now.append)
    assert len(probes) == 3 and len(timed_now) == 1, "only the setting the stop left out"
    # another simulation, or other thresholds: timed again
    assert est.timed_before(root, 600.0, deterministic=True, thresholds={"tall": 2}) == {}
    assert est.timed_before(root, 600.0, deterministic=True, where=["DockerExecutor", "python"]) == {}
    (root / "code" / "simulate.py").write_text(TOY_CELL + "# another\n", encoding="utf-8")
    assert est.timed_before(root, 600.0, deterministic=True) == {}


def test_a_setting_that_did_not_finish_is_given_more_time_only_when_there_is_more(tmp_path: Path) -> None:
    root = _quest(tmp_path, TOY_CELL)
    slow = est.Probe("n", 1, {"n": 9}, 30.0, at_least=True, given_s=30.0)
    part = est.Probe(est.PART, 0, {"n": 8}, 10.0, at_least=True, given_s=10.0)
    assert est.keep_timed(root, {"1|a": slow, "1|b": part}, deterministic=True)
    same = est.timed_before(root, 600.0, deterministic=True)
    assert same == {"1|a": slow, "1|b": part} and same["1|b"].axis is est.PART
    assert set(est.timed_before(root, 6000.0, deterministic=True)) == {"1|b"}, "a twentieth of the time allowed is now 300 s"
# ---- settings two parts share do the work of both ----------------------------------------------------------------------------

SHARED = {"grid": {"form": ["a", "b", "c", "d"], "k": [0, 1, 2, 3, 4], "load": [0, 5, 10, 15, 20]}, "sub_studies": [
    {"name": "sweep", "vary": ["form", "k"], "hold": {"load": 10}},
    {"name": "census", "vary": ["form", "k", "load"], "hold": {}}]}


def _shared_probes(grid: search.StudyGrid) -> list[est.Probe]:
    """A setting at load 10 is also swept: 125 s; one of the census alone: 25 s. What :func:`est.measure` would time."""
    cells = est.probe_cells(grid)
    timed = [(a, i, c) for a, i, c in cells]
    timed += [(est.PART, k, c) for k, (_n, c) in enumerate(search.part_cells(grid))]
    timed += [(est.PART, k, c) for k, (_n, c) in enumerate(search.costly_part_cells(grid))]
    return [est.Probe(a, i, c, 125.0 if c["load"] == 10 else 25.0) for a, i, c in timed]


def test_replay_the_settings_of_one_part_alone_are_not_costed_at_one_another_part_sweeps() -> None:
    """A real study's largest part was costed at a setting that another part also swept, and the study was cut for it."""
    grid = search.study_grid(SHARED)
    assert {k: len(v) for k, v in search.own_settings(grid).items()} == {0: 0, 1: 80}
    got = est.estimate(grid, 1, True, _shared_probes(grid))
    assert got is not None and 20 * 125.0 + 80 * 25.0 <= got.seconds < 6000.0, "it was 100 x 125 s"
    assert got.part_costs == [("sweep", 20, 125.0), ("census", 100, (20 * 125.0 + 80 * 25.0) / 100)]


def test_a_part_whose_own_settings_are_dear_is_still_costed_at_them() -> None:
    grid = search.study_grid(SHARED)
    probes = [est.Probe(p.axis, p.index, p.cell, 300.0 if p.cell["load"] == 20 else p.seconds) for p in _shared_probes(grid)]
    got = est.estimate(grid, 1, True, probes)
    assert got is not None and got.seconds == 20 * 125.0 + 80 * 300.0


def test_a_part_whose_own_settings_were_not_timed_is_costed_as_before() -> None:
    grid = search.study_grid(SHARED)
    probes = [p for p in _shared_probes(grid) if p.cell["load"] == 10]
    got = est.estimate(grid, 1, True, probes)
    assert got is not None and got.seconds == 100 * 125.0


def test_a_setting_only_one_part_has_is_timed_when_the_others_are_all_shared() -> None:
    grid = search.study_grid(SHARED)
    shared = [{"form": "a", "k": 2, "load": 10}]
    assert search.own_costly_cells(grid, shared) == [(1, {"form": "a", "k": 4, "load": 20})]
    assert search.own_costly_cells(grid, [*shared, {"form": "c", "k": 4, "load": 20}]) == []
    assert search.own_costly_cells({"form": ["a", "b"]}) == []


def test_a_dear_value_the_parts_own_timed_setting_does_not_have_still_counts() -> None:
    """The step's cost is known from the settings timed value by value; the part's own timed setting has the cheap step."""
    grid = search.study_grid({"grid": {"step": [0.001, 0.01, 0.1], "load": [0, 5, 10, 15, 20]}, "sub_studies": [
        {"name": "sweep", "vary": ["step"], "hold": {"load": 10}}, {"name": "census", "vary": ["step", "load"], "hold": {}}]})

    def cost(c: dict) -> float:
        return 2.0 * (0.1 / c["step"]) * (1 + c["load"] / 20)

    timed = [*est.probe_cells(grid), *((est.PART, k, c) for k, (_n, c) in enumerate(search.part_cells(grid))),
             *((est.PART, k, c) for k, (_n, c) in enumerate(search.costly_part_cells(grid)))]
    got = est.estimate(grid, 1, True, [est.Probe(a, i, c, cost(c)) for a, i, c in timed])
    truth = sum(cost({"step": s, "load": n}) for s in grid["step"] for n in grid["load"])
    assert got is not None and abs(got.seconds - truth) < 0.05 * truth


def test_a_setting_three_parts_share_is_counted_once_and_own_settings_apart() -> None:
    grid = search.study_grid({"grid": {"n": [1, 2, 3], "k": [1, 2], "m": [1, 2]}, "sub_studies": [
        {"name": "one", "vary": ["n"], "hold": {"k": 1, "m": 1}}, {"name": "two", "vary": ["k"], "hold": {"n": 1, "m": 1}},
        {"name": "three", "vary": ["m"], "hold": {"n": 1, "k": 1}}]})
    probes = [est.Probe(None, None, {"n": 1, "k": 1, "m": 1}, 9.0), est.Probe(est.PART, 0, {"n": 3, "k": 1, "m": 1}, 1.0),
              est.Probe(est.PART, 1, {"n": 1, "k": 2, "m": 1}, 2.0), est.Probe(est.PART, 2, {"n": 1, "k": 1, "m": 2}, 4.0)]
    assert [len(v) for v in search.own_settings(grid).values()] == [2, 1, 1]
    got = est.estimate(grid, 1, True, probes)
    assert got is not None and [c for _n, _s, c in got.part_costs] == [(2 * 1.0 + 9.0) / 3, (2.0 + 9.0) / 2, (4.0 + 9.0) / 2]


def test_the_timing_of_a_study_ends_with_a_setting_only_one_part_has(monkeypatch) -> None:  # noqa: ANN001
    grid = search.study_grid({"grid": {"form": ["a", "b"], "k": [1, 2], "load": [5, 10]}, "sub_studies": [
        {"name": "sweep", "vary": ["form", "k"], "hold": {"load": 10}},
        {"name": "low", "vary": ["form", "k", "load"], "hold": {}}]})
    seen: list[dict] = []

    async def fake(executor, python, root, module, cell, **_k):  # noqa: ANN001, ANN202
        seen.append(dict(cell))
        return est.Probe(None, None, dict(cell), 1.0), ""

    monkeypatch.setattr(est, "_time_one", fake)
    monkeypatch.setattr(search, "own_costly_cells", lambda g, given: [(1, {"form": "b", "k": 2, "load": 5})])
    probes, why = asyncio.run(est.measure(None, sys.executable, Path("."), "code/simulate.py", grid, runs=1,
                                          deterministic=True, limit_s=28800.0, budget_s=3600.0))
    assert why == "" and probes is not None
    assert seen[-1] == {"form": "b", "k": 2, "load": 5} and (probes[-1].axis, probes[-1].index) == (est.PART, 1)


# ---- a results file many settings share ----------------------------------------------------------------------------------


def _row(nonce: str, trial: int, **more) -> str:  # type: ignore[no-untyped-def]
    return json.dumps({"nonce": nonce, "trial": trial, "seed": None, "status": "ok", **more}) + "\n"


def test_a_results_file_many_settings_share_is_read_once_for_all_of_them(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The file was read whole again for each of its settings: 365,070 settings computed in minutes took days to take in."""
    names = [f"n{i}" for i in range(50)]
    (tmp_path / "g.jsonl").write_text("".join(_row(n, t, values={"y": i + t}) for i, n in enumerate(names) for t in (0, 1)), encoding="utf-8")
    plan = [{"index": i, "key": n, "cell": {"k": i}, "entry": "run_trial", "nonce": n, "out": "g.jsonl",
             "trials": [{"trial": 0, "seed": None}, {"trial": 1, "seed": None}]} for i, n in enumerate(names)]
    indexed = []
    search = trial_runner._NONCE_IN_LINE

    class Counting:
        def search(self, line):  # type: ignore[no-untyped-def]
            indexed.append(1)
            return search.search(line)

    monkeypatch.setattr(trial_runner, "_NONCE_IN_LINE", Counting())
    with open(tmp_path / "ledger.jsonl", "w", encoding="utf-8") as fh:
        runs = trial_runner._collect_cells(tmp_path, plan, {i: trial_runner._ProcessEnd(None, clean=True) for i in range(50)}, fh,
                                           run_id="r", not_reported="")
    assert [[r["values"]["y"] for r in run.rows] for run in runs] == [[i, i + 1] for i in range(50)]
    assert len(indexed) == 100, "each line is looked at once, not once per setting"


def test_a_growing_results_file_is_read_on_and_another_file_under_its_name_from_its_start(tmp_path: Path) -> None:
    path, a, b = tmp_path / "g.jsonl", {"out": "g.jsonl", "nonce": "a"}, {"out": "g.jsonl", "nonce": "b"}
    rows = trial_runner.RowLines(tmp_path)
    assert rows.trials(a) == 0 and rows.lines(a) == []
    path.write_text(_row("a", 0) + _row("b", 0)[:20], encoding="utf-8")  # b's line is being written
    assert rows.sweep().trials(a) == 1 and rows.trials(b) == 0
    path.write_text(_row("a", 0) + _row("b", 0) + _row("a", 1).rstrip("\n"), encoding="utf-8")  # whole, but for its line end
    assert rows.trials(b) == 0, "looked at once until the next sweep"
    assert rows.sweep().trials(a) == 2 and rows.trials(b) == 1 and json.loads(rows.lines(b)[0])["trial"] == 0
    path.write_text(_row("a", 0) + _row("b", 0) + _row("a", 1) + _row("b", 1), encoding="utf-8")
    assert rows.sweep().trials(a) == 2 and rows.trials(b) == 2
    path.write_text(_row("b", 7) + _row("b", 8) * 5, encoding="utf-8")
    assert rows.sweep().trials(a) == 0 and rows.trials(b) == 6
    path.unlink()
    assert rows.sweep().trials(b) == 0


def test_a_results_file_that_could_not_be_opened_is_asked_for_again_by_the_next_setting(tmp_path: Path) -> None:
    a, b = {"out": "g.jsonl", "nonce": "a"}, {"out": "g.jsonl", "nonce": "b"}
    rows = trial_runner.RowLines(tmp_path).sweep()
    assert rows.trials(a) == 0
    (tmp_path / "g.jsonl").write_text(_row("a", 0) + _row("b", 0), encoding="utf-8")
    assert rows.trials(b) == 1 and rows.trials(a) == 1


def test_a_slow_setting_is_said_while_the_others_are_still_timed() -> None:
    """A real study's log stood still for over an hour while FI timed settings that each ran past 11 minutes."""
    slow = est.Probe(None, 0, {"size": 3}, 1678.0, True)
    assert est.timed_line(slow, 1) == f"Setting 1 tried before the study: {est.plain_duration(1678.0)} and had not finished"
    assert "not finished" not in est.timed_line(est.Probe(None, 0, {"size": 3}, 90.0, False), 2)
    assert est.timed_line(est.Probe(None, 0, {"size": 3}, 4.0, False), 1) == ""


# --- settings that are each slow are timed several at a time -----------------------------------------------------------

class _Counted(SharedInterpreterExecutor):
    """Counts how many settings run at the same time; ``fails_beside``: a setting that fails unless it runs alone."""

    def __init__(self, never: tuple = (), fails_beside: Any = None) -> None:
        super().__init__(python_version="3.11")
        self.now = self.most = self.calls = 0
        self.never, self.fails_beside = never, fails_beside

    async def execute(self, cmd, *, cwd, timeout_s, env=None):  # noqa: ANN001, ANN201
        import json

        cell = json.loads((Path(cwd) / cmd[2]).read_text(encoding="utf-8"))["cell"]
        self.calls += 1
        self.now += 1
        self.most = max(self.most, self.now)
        try:
            await asyncio.sleep(0.05)
            if cell["n"] in self.never:
                return ExecutionResult(returncode=-1, stdout="", stderr="", duration_s=float(timeout_s), timed_out=True)
            if cell["n"] == self.fails_beside and self.now > 1:
                return ExecutionResult(returncode=1, stdout="", stderr="out of memory", duration_s=0.1)
            return await super().execute(cmd, cwd=cwd, timeout_s=timeout_s, env=env)
        finally:
            self.now -= 1


def _slow_first(monkeypatch: Any, tmp_path: Path, ex: _Counted, grid: dict, at_once: int = 4) -> tuple[Any, list]:
    monkeypatch.setattr(est, "SLOW_FIRST_S", 0.1)
    kept: list = []
    probes, why = asyncio.run(est.measure(ex, sys.executable, _quest(tmp_path, TOY_CELL), "code/simulate.py", grid, runs=1,
                                          deterministic=True, limit_s=6000.0, budget_s=600.0, keep=kept.append, at_once=at_once))
    assert why == "" and probes is not None
    return probes, kept


def test_slow_settings_are_timed_several_at_a_time(monkeypatch: Any, tmp_path: Path) -> None:
    ex, grid = _Counted(), {"n": [1, 2, 3, 4, 5]}
    probes, kept = _slow_first(monkeypatch, tmp_path, ex, grid)
    assert ex.most == 3, "the first one again beside the two others"
    assert [p.cell["n"] for p in probes] == [3, 1, 5] and len(kept) == 3
    assert probes[1].seconds < probes[0].seconds < probes[2].seconds
    alone, _kept = _slow_first(monkeypatch, tmp_path / "alone", one := _Counted(), grid, at_once=1)
    assert one.most == 1 and [p.cell for p in alone] == [p.cell for p in probes]


def test_settings_that_do_not_finish_are_bounds_and_one_that_fails_beside_others_is_timed_alone(
        monkeypatch: Any, tmp_path: Path) -> None:
    probes, _kept = _slow_first(monkeypatch, tmp_path, _Counted(never=(5,), fails_beside=1), {"n": [1, 2, 3, 4, 5]})
    by = {p.cell["n"]: p for p in probes}
    assert by[5].at_least and not by[1].at_least and by[1].seconds < by[3].seconds


def test_a_time_beside_others_is_brought_back_to_what_the_setting_takes_alone() -> None:
    p = est._alone(est.Probe("n", 0, {"n": 1}, 30.0, fixed_s=10.0, per_trial_s=2.0), est.Probe(None, None, {}, 20.0),
                   est.Probe(None, None, {}, 40.0))
    assert (p.seconds, p.fixed_s, p.per_trial_s) == (15.0, 5.0, 1.0)
    bound = est.Probe(None, None, {}, 40.0, at_least=True)
    assert est._alone(est.Probe("n", 0, {"n": 1}, 30.0), est.Probe(None, None, {}, 20.0), bound).seconds == 30.0
