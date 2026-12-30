"""A part of the study can give its settings fewer runs than the study (``runs`` of a ``sub_studies`` entry): the runs FI
makes, the time it expects, the record's check, the rerun script and what a reader is told all go by it. (A recorded study
whose long sweeps needed three runs was timed at the 100 of its cheap settings and handed back as thirty times too long.)
A made-up mixer; no model is called."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from core import code_project, frozen_protocol, grid_keys, plan, protocol_check, run_estimate, run_manifest, setup_flow, trial_runner
from core import optimise_search as search
from core.commission import too_long_problem
from core.engine_base import (RESIZE_NOTE, _fit_count_sentence, _fit_size, _made_smaller_text, _resize_problems,
                              _resize_request)
from core.run_checks import RunChecksMixin

GRID = {"mode": ["quick", "sweep"], "speed": [1, 2, 3], "tank": [10, 20]}
PARTS = [{"name": "quick runs", "vary": ["speed", "tank"], "hold": {"mode": "quick"}},
         {"name": "long sweeps", "vary": ["tank"], "hold": {"mode": "sweep", "speed": 1}, "runs": 3}]
PROTOCOL: dict[str, Any] = {"grid": GRID, "sub_studies": PARTS, "runs_per_setting": 100, "min_runs_per_setting": 50}
SWEEP = {"mode": "sweep", "speed": 1, "tank": 10}
QUICK = {"mode": "quick", "speed": 2, "tank": 10}


def test_a_setting_gets_the_runs_of_its_part_and_never_more_than_the_study() -> None:
    grid = search.study_grid(PROTOCOL)
    assert search.runs_of(grid, SWEEP, 100) == 3 and search.runs_of(grid, QUICK, 100) == 100
    assert search.runs_of(grid, SWEEP, 2) == 2, "FI lowered the study's runs below the part's"
    assert search.count_trials(grid, 100) == 6 * 100 + 2 * 3 == run_estimate.trial_count(grid, 100, False)
    assert run_estimate.trial_count(grid, 100, True) == 8 and _fit_size(PROTOCOL)["trials"] == 606
    # a setting two parts share gets the most either gives it, and is counted once
    shared = {**PROTOCOL, "sub_studies": [*PARTS, {"name": "one", "vary": ["speed"], "hold": {"mode": "quick", "tank": 10}, "runs": 5}]}
    both = search.study_grid(shared)
    assert search.runs_of(both, QUICK, 100) == 100 and search.count_trials(both, 100) == 606
    # a study whose parts say nothing is as it was
    plain = search.study_grid({**PROTOCOL, "sub_studies": [{k: v for k, v in p.items() if k != "runs"} for p in PARTS]})
    assert search.runs_of(plain, SWEEP, 100) == 100 and search.count_trials(plain, 100) == 800


def test_the_plan_keeps_a_parts_runs_and_refuses_one_that_is_no_count() -> None:
    read, why = plan.normalize_protocol(json.loads(json.dumps(PROTOCOL)))
    assert why is None and [p.get("runs") for p in read["sub_studies"]] == [None, 3]
    for bad in (0, 2.5, "ten"):
        _read, why = plan.normalize_protocol({**PROTOCOL, "sub_studies": [PARTS[0], {**PARTS[1], "runs": bad}]})
        assert why is not None and "`runs` must be a whole number of at least 1" in str(why)


def test_the_runner_plans_each_setting_its_own_runs(tmp_path: Path) -> None:
    folder = tmp_path / ".fi" / "trials"
    folder.mkdir(parents=True)
    tasks = trial_runner._plan(tmp_path, "code/simulate.py", search.study_grid(PROTOCOL), runs_per_setting=100, base_seed=0,
                               deterministic=False, folder=folder, out_name="cell{index}.out.jsonl")
    assert sorted({(t["cell"]["mode"], len(t["trials"])) for t in tasks}) == [("quick", 100), ("sweep", 3)]


def _attempted(**runs: int) -> dict[str, int]:
    return {trial_runner.cell_key(c): runs[c["mode"]] for c in search.grid_cells(search.study_grid(PROTOCOL))}


def test_the_records_check_expects_each_settings_own_runs() -> None:
    def said(attempted: dict[str, int]) -> list[str]:
        manifest = {"schema": run_manifest.SCHEMA, "realized_grid": GRID, "attempted_per_cell": attempted,
                    "successful_per_cell": attempted, "failed_trials": []}
        return [p for p in run_manifest.problems(PROTOCOL, manifest) if "runs per setting" in p]

    assert said(_attempted(quick=100, sweep=3)) == []
    short = said(_attempted(quick=100, sweep=2))
    assert len(short) == 1 and "100 (3 in the part `long sweeps`) runs per setting; 2 setting(s) ran another number" in short[0]
    assert said(_attempted(quick=3, sweep=3))


def test_a_count_the_plan_gives_a_part_is_no_fault_of_the_script() -> None:
    script = "N_TRIALS = {n}\n\ndef run_trial(cell, trial_id, seed):\n    return {{'x': 1}}\n\nfor t in range(N_TRIALS):\n    run_trial({{}}, t, t)\n"
    known = [r for r in grid_keys.problems({"s.py": script.format(n=7)}, PROTOCOL) if r.planned == 100]
    assert known and not [r for r in grid_keys.problems({"s.py": script.format(n=3)}, PROTOCOL) if r.planned == 100]


def test_the_project_script_makes_the_same_runs(tmp_path: Path) -> None:
    code = tmp_path / "q" / "code"
    code.mkdir(parents=True)
    (code / "simulate.py").write_text("def run_trial(cell, trial_id, seed):\n    return {'seed': float(seed)}\n", encoding="utf-8")
    (code / "experiment.py").write_text(
        "import json, os\ndata = json.load(open(os.environ['FI_TRIALS']))\n"
        "print('RESULT_JSON: ' + json.dumps({c['key']: len(c['metrics']['seed']['values']) for c in data['cells']}))\n",
        encoding="utf-8")
    small = {**PROTOCOL, "runs_per_setting": 4, "min_runs_per_setting": 2}
    code_project.refresh(code.parent, deps=[], protocol=small)
    done = subprocess.run([sys.executable, "run.py"], cwd=code, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout.split("RESULT_JSON: ")[-1])
    assert {k.split(",")[0]: n for k, n in got.items()} == {"mode=quick": 4, "mode=sweep": 3} and len(got) == 8
    assert "4 (3 in the part `long sweeps`) run(s) each" in (code / "README.md").read_text(encoding="utf-8")


def test_the_set_up_figure_says_the_runs_the_plan_gives() -> None:
    assert setup_flow._runs_line(PROTOCOL, None) == ("Runs per setting: 3 to 100", False)
    assert setup_flow._runs_line(PROTOCOL, (3, 100)) == ("Runs per setting: 3 to 100", False)
    one = {**PROTOCOL, "sub_studies": [{**p, "runs": 3} for p in PARTS]}
    assert setup_flow._runs_line(one, (3, 3)) == ("Runs per setting: 3", False)
    same = {**PROTOCOL, "sub_studies": [*PARTS, {**PARTS[1], "name": "again", "runs": 100}]}
    assert setup_flow._runs_line({**same, "sub_studies": same["sub_studies"][1:]}, None) == ("Runs per setting: 100", False)
    assert setup_flow._runs_line(PROTOCOL, (3, 60)) == ("Runs per setting: 3 to 60 (plan: 100)", True)


def test_a_smaller_study_may_lower_a_parts_runs_and_never_raise_them() -> None:
    def said(first: int | None, second: int | None) -> list[str]:
        parts = [{**p, **({"runs": n} if n else {})} for p, n in zip(PARTS, (first, second))]
        return [p for p in _resize_problems(PROTOCOL, {**PROTOCOL, "sub_studies": parts}) if "`runs`" in p]

    assert said(None, None) == [] and said(50, 3) == []
    assert "allows 50 to 100" in said(20, None)[0], "never below the plan's minimum"
    assert "allows 3 to 3" in said(None, 8)[0]
    capped = {**PROTOCOL, "runs_per_setting": 3, "sub_studies": [PARTS[0], {**PARTS[1], "runs": 100}]}
    assert not any("long sweeps" in p and "`runs`" in p for p in _resize_problems(PROTOCOL, capped)), "it still runs 3"
    dropped = {**PROTOCOL, "sub_studies": [PARTS[0], {k: v for k, v in PARTS[1].items() if k != "runs"}]}
    assert any("has 100 `runs`" in p for p in _resize_problems(PROTOCOL, dropped)), "left out, it would run the study's count"


#: The plan's precision is for the share the quick runs measure; the long sweeps read off where the mixing starts.
MIXER: dict[str, Any] = {
    "grid": GRID, "sub_studies": [PARTS[0], {**PARTS[1], "runs": 100}], "runs_per_setting": 100, "min_runs_per_setting": 50,
    "in_each_run": {"stirring": [0, 1, 2, 3, 4, 5, 6, 7]},
    "metrics": [{"id": "blended", "kind": "proportion", "estimand": "the share of runs that blend", "unit": "a run"},
                {"id": "start_speed", "kind": "mean", "estimand": "the mean speed at which mixing starts", "unit": "a run"}],
    "precision": {"target_half_width": 0.1, "metric": "blended"}}


def _timed(sweep_run_s: float = 60.0, quick: dict[str, float] | None = None, sweep: dict[str, float] | None = None) -> list[Any]:
    """FI's timing of a setting of each part: a quick run takes 2 s and returns the share, a sweep the start."""
    got = [(None, None, QUICK, 2.0, quick or {"blended": 1.0, "start_speed": float("nan")}),
           (run_estimate.PART, 0, QUICK, 2.0, quick or {"blended": 1.0, "start_speed": float("nan")}),
           (run_estimate.PART, 1, SWEEP, sweep_run_s, sweep or {"blended": float("nan"), "start_speed": 3.0})]
    return [run_estimate.Probe(axis, index, dict(cell), 1.0 + 100 * each, trials=[values, values], fixed_s=1.0, per_trial_s=each,
                               timed_trials=2) for axis, index, cell, each, values in got]


def _estimated(probes: list[Any], protocol: dict[str, Any] = MIXER) -> Any:
    return run_estimate.estimate(search.study_grid(protocol), 100, False, probes, at_once=8, slowdown=2.0)


def test_the_plans_minimum_binds_the_parts_that_measure_the_number_it_is_for() -> None:
    """A recorded study's minimum, worked out for a share of its quick runs, held its long sweeps too: the sweeps lost their
    values instead, and the study was handed back."""
    assert run_estimate.fewest_runs_by_part(MIXER, _timed()) == [50, 10]
    # FI cannot tell what a part measures: it keeps the plan's minimum
    assert run_estimate.fewest_runs_by_part(MIXER, []) == [50, 50]
    assert run_estimate.fewest_runs_by_part(MIXER, _timed()[:2]) == [50, 50], "the sweeps returned nothing yet"
    assert run_estimate.fewest_runs_by_part(MIXER, _timed(sweep={"blended": 0.0, "start_speed": 3.0})) == [50, 50]
    unnamed = {**MIXER, "precision": {"target_half_width": 0.1, "metric": "the share that blends (each tank)"}}
    assert run_estimate.fewest_runs_by_part(unnamed, _timed()) == [50, 50]
    # what the plan's own checks need holds, and so does a smaller count the plan gave
    checked = {**MIXER, "criteria": [{"name": "noise", "trials": "solver_error", "direction": "lower", "tolerance": 0.1}]}
    assert run_estimate.fewest_runs_by_part(checked, _timed()) == [50, 32]
    assert run_estimate.fewest_runs_by_part({**MIXER, "sub_studies": PARTS}, _timed()) == [50, 3]
    assert run_estimate.fewest_runs_by_part({**MIXER, "min_runs_per_setting": None}, _timed()) == []
    assert run_estimate.fewest_runs_by_part({**MIXER, "sub_studies": None}, _timed()) == []


def test_a_smaller_study_never_measures_the_share_on_fewer_runs_than_the_plans_minimum() -> None:
    fewest = run_estimate.fewest_runs_by_part(MIXER, _timed())

    def said(quick: int, sweep: int) -> list[str]:
        parts = [{**p, "runs": n} for p, n in zip(MIXER["sub_studies"], (quick, sweep))]
        return _resize_problems(MIXER, {**MIXER, "sub_studies": parts}, fewest)

    assert said(50, 10) == []
    assert "`quick runs` has 40 `runs`, where the plan allows 50 to 100" in said(40, 10)[0]
    assert "`long sweeps` has 9 `runs`, where the plan allows 10 to 100" in said(50, 9)[0]


def test_the_ask_for_a_smaller_study_says_what_the_longest_setting_and_each_part_need() -> None:
    probes = _timed()
    timed = _estimated(probes)
    assert run_estimate.one_setting_decides(timed), "one sweep setting takes longer than all the work shared out"
    said = _resize_request("too long", timed, 9000.0, MIXER, probes)
    assert "no single setting takes more than 3,000 s (the longest FI timed takes 6,001 s)" in said
    assert "49 such runs meet the limit for one setting); at least 10 runs" in said and "; at least 50 runs" in said
    assert "precision names `blended`: the parts that measure it keep the plan's minimum of 50 runs" in said
    assert "minimum of 50 runs are for" not in said, "why the plan chose its minimum is the plan's to say"
    assert "fewer runs alone can make it fit, and no value has to go" in said and "`stirring` has 8" in said
    assert "±0.10 with 100 runs, ±0.13 with 50 runs, ±0.20 with 20 runs, ±0.26 with 10 runs" in said
    assert "settings fit the" not in said, "a count of settings that fit misleads where one setting is too long"
    # too little time for the fewest runs: the lists that have values to give are named
    tight = _resize_request("too long", timed, 900.0, MIXER, probes)
    assert "fewer runs alone do not make it fit, so values of `stirring` have to go as well" in tight
    short = {**MIXER, "in_each_run": {"stirring": [0, 1, 2]}}
    assert "no swept number has more than 5 values to give" in _resize_request("too long", timed, 900.0, short, probes)


def test_the_ask_of_a_study_of_one_run_a_setting_says_nothing_of_runs() -> None:
    once = {**{k: v for k, v in MIXER.items() if k not in ("runs_per_setting", "min_runs_per_setting", "precision")},
            "sub_studies": [{k: v for k, v in part.items() if k != "runs"} for part in PARTS]}
    probes = [p.at(1, 100) for p in _timed()]
    timed = run_estimate.estimate(search.study_grid(once), 1, True, probes, at_once=8, slowdown=2.0)
    said = _resize_request("too long", timed, 30.0, once, probes)
    assert "only less to go through inside each run" in said and "`long sweeps`: 2 settings of about 61 s each, 87% of the time\n" in said
    assert "fewer runs" not in said.lower() and "such runs" not in said and "runs a setting" not in said


def test_what_fewer_runs_alone_can_do_keeps_the_cost_paid_once() -> None:
    """An earlier timing saw what the first setting pays for all of them; the later one finds it paid. Told without it, the
    plan's model hears that no value has to go of a study that does not fit."""
    probes = _timed()
    seen = run_estimate.with_once(_estimated(probes), run_estimate.Estimate(
        seconds=0.0, at_least=False, complete=True, cells=0, trials=0, once_s=2500.0))
    assert run_estimate.at_fewest_runs(MIXER, probes, seen).once_s == 2500.0
    assert "fewer runs alone can make it fit" in _resize_request("too long", _estimated(probes), 9000.0, MIXER, probes)
    assert "fewer runs alone do not make it fit" in _resize_request("too long", seen, 9000.0, MIXER, probes)


def test_a_study_too_long_for_one_setting_is_said_so_not_as_settings_that_do_not_fit() -> None:
    def said(sweep_run_s: float) -> tuple[str, str]:
        timed = _estimated(_timed(sweep_run_s))
        fit = RunChecksMixin._what_fits(timed, 9000.0)
        return RunChecksMixin._over_text(timed, 9000.0, fit), too_long_problem(fit, "")

    over, returned = said(60.0)
    assert "because the longest of them takes that long, however many" in over and "of them fit" not in over
    assert "the longest of the study's 8 settings alone takes about 3 h 20 min of the run" in returned and "of them fit" not in returned
    over, returned = said(2.0)
    assert "of them fit" in over and "of them fit the" in returned


def test_the_record_of_a_smaller_study_says_which_parts_got_fewer_runs(tmp_path: Path) -> None:
    small = {**MIXER, "sub_studies": [{**MIXER["sub_studies"][0], "runs": 50}, {**MIXER["sub_studies"][1], "runs": 20}]}
    assert _fit_count_sentence(MIXER, small) == ("FI's count: 8 settings -> 8, 100 runs each -> 100, 800 trials -> 340, "
                                                 "100 runs each -> 50 in `quick runs`, 100 runs each -> 20 in `long sweeps`")
    lower = {**small, "runs_per_setting": 50}
    assert _fit_count_sentence(MIXER, lower).endswith("800 trials -> 340, 100 runs each -> 20 in `long sweeps`")
    for text, by, note in ((MIXER, "model", "written"), (lower, "engine", RESIZE_NOTE)):
        whole = f"## {plan.DESIGN_HEADING}\n\n```yaml\n{json.dumps({'protocol': text})}\n```\n"
        plan.plan_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        plan.plan_path(tmp_path).write_text(whole, encoding="utf-8")
        plan.record_version(tmp_path, whole, by=by, note=note)
    frozen_protocol.freeze(tmp_path, lower, approved_by="config", source="plan.md")
    assert _made_smaller_text(tmp_path) == "50 runs each instead of 100, 20 runs each instead of 100 in `long sweeps`"


@pytest.mark.asyncio
async def test_each_setting_is_timed_at_its_own_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: dict[str, set[int]] = {}

    async def timed(_ex: Any, _py: Any, _root: Any, _module: Any, cell: dict[str, Any], *, runs: int, **kw: Any) -> Any:
        asked.setdefault(cell["mode"], set()).add(runs)
        each = 100.0 if cell["mode"] == "sweep" else 0.1
        return run_estimate.Probe(None, None, cell, each * runs, fixed_s=0.0, per_trial_s=each, timed_trials=2), ""

    monkeypatch.setattr(run_estimate, "_time_one", timed)
    grid = search.study_grid(PROTOCOL)
    probes, why = await run_estimate.measure(None, "python", tmp_path, "m.py", grid, runs=100, deterministic=False,
                                             limit_s=3600, budget_s=1e9)
    assert not why and asked == {"quick": {100}, "sweep": {3}}
    est = run_estimate.estimate(grid, 100, False, probes)
    assert est is not None and est.trials == 606 and 600 <= est.seconds < 1500, est  # 2 x 3 x 100 s and 6 x 100 x 0.1 s
    fewer = run_estimate.seconds_at(grid, 50, 100, False, probes)
    assert fewer is not None and est.seconds - fewer == pytest.approx(6 * 50 * 0.1, rel=0.5), "the sweeps' runs stay"


def test_a_timing_is_kept_for_the_runs_it_was_made_for() -> None:
    grid = search.study_grid(PROTOCOL)
    assert run_estimate.probe_key(SWEEP, 100, grid) == run_estimate.probe_key(SWEEP, 3) != run_estimate.probe_key(SWEEP, 100)
    assert run_estimate.probe_key(QUICK, 100, grid) == run_estimate.probe_key(QUICK, 100)


def test_whether_the_runs_alone_are_too_long_goes_by_each_settings_runs() -> None:
    grid = search.study_grid(PROTOCOL)
    probes = [run_estimate.Probe(None, None, c, 1.0, fixed_s=0.0, per_trial_s=100.0 if c["mode"] == "sweep" else 0.1)
              for c in search.grid_cells(grid)]
    assert not run_estimate.runs_alone_too_long(grid, 100, False, probes, 3600)


@pytest.mark.asyncio
async def test_the_last_run_timed_is_one_the_setting_has(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, int]] = []

    async def timed(_ex: Any, _py: Any, _root: Any, _module: Any, cell: dict[str, Any], *, only_run: int, **kw: Any) -> Any:
        asked.append((cell["mode"], only_run))
        call = 100.0 if cell["mode"] == "sweep" else 1.0  # the sweep's runs cost the same, the quick setting's later ones less
        return run_estimate.Probe(None, None, cell, call, fixed_s=0.0, per_trial_s=call, call_s=call), ""

    monkeypatch.setattr(run_estimate, "_time_one", timed)
    parts = [PARTS[0], {**PARTS[1], "runs": 40}]
    probes = [run_estimate.Probe(None, None, SWEEP, 40 * 100.0, fixed_s=0.0, per_trial_s=100.0, timed_trials=2),
              run_estimate.Probe(None, None, QUICK, 100 * 30.0, fixed_s=0.0, per_trial_s=30.0, timed_trials=2)]
    out, _dear = await run_estimate.later_runs(None, "python", tmp_path, "m.py", probes, runs=100, budget_s=1e6,
                                               grid=search.study_grid({**PROTOCOL, "sub_studies": parts}))
    assert asked[0] == ("sweep", 39) and asked[1] == ("quick", 99)
    assert out[0].seconds == 4000.0 and out[1].seconds < 3000.0


@pytest.mark.asyncio
async def test_a_setting_with_few_runs_is_not_costed_by_the_dear_runs_of_another(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def timed(_ex: Any, _py: Any, _root: Any, _module: Any, cell: dict[str, Any], *, only_run: int, **kw: Any) -> Any:
        dear = only_run < (50 if cell["mode"] == "quick" else 2)
        return run_estimate.Probe(None, None, cell, 10.0 if dear else 1.0, fixed_s=0.0, call_s=10.0 if dear else 1.0), ""

    monkeypatch.setattr(run_estimate, "_time_one", timed)
    probes = [run_estimate.Probe(None, None, c, n * 10.0, fixed_s=0.0, per_trial_s=10.0, timed_trials=2)
              for c, n in ((QUICK, 100), (SWEEP, 3))]
    out, dear = await run_estimate.later_runs(None, "python", tmp_path, "m.py", probes, runs=100, budget_s=1e6,
                                              grid=search.study_grid(PROTOCOL))
    assert dear == 50 and out[0].seconds == pytest.approx(550) and out[1].seconds == pytest.approx(21)


def test_a_script_of_its_own_may_hold_a_parts_count() -> None:
    def runs_found(*counts: int) -> list[Any]:
        script = "".join(f"N_RUNS_{k} = {n}\nfor r in range(N_RUNS_{k}):\n    pass\n" for k, n in enumerate(counts))
        return [m for m in protocol_check.check(PROTOCOL, {"experiment.py": script}) if m.kind == "runs"]

    assert runs_found(7) and runs_found(3) and not runs_found(100) and not runs_found(100, 3)
    least = {**PROTOCOL, "sub_studies": [{**p, "runs": 3} for p in PARTS]}
    assert not [m for m in protocol_check.check(least, {"experiment.py": "N_RUNS = 3\nfor r in range(N_RUNS):\n    pass\n"}) if m.kind == "runs"]
