"""Replay of a real stop: a study of 104 settings x 1000 trials ran for about two hours before FI found that two of the
protocol's metrics had never been a number (not-a-number in every trial that returned them: "0 with a value and 52000 with
none"), and then stopped with its repairs spent. The pilot that already times a few real trials now reads what they
returned, so the same fault is found in minutes and goes to the existing repair of the simulation; a metric that is
undefined at some settings and has a value at others is not a finding. The evidence is the real per-trial record of that
quest (tests/fixtures/replay/pilot_undefined_metric/: the first two trials of twenty real settings). No model is called and
no simulation is run: a stand-in executor answers each trial from the record. The names in these tests are read from the
record, not written here."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core import quality_report, run_estimate as est, trial_runner
from tests.test_plan_optimisation import _engine

FIXTURE = Path(__file__).parent / "fixtures" / "replay" / "pilot_undefined_metric"


def _record() -> dict[str, Any]:
    return json.loads((FIXTURE / "pilot_trials.json").read_text(encoding="utf-8"))


def _nan_cells(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in record["cells"] if any(math.isnan(v) for t in c["trials"] for v in t.values())]


def _facts(record: dict[str, Any]) -> SimpleNamespace:
    """What the record shows, by name: the metrics that are never a number, the setting (name and value) at which they are
    returned, and the setting with the most values with its base value."""
    nan = _nan_cells(record)
    broken = sorted({m for c in nan for t in c["trials"] for m, v in t.items() if math.isnan(v)})
    big = max(record["grid"], key=lambda a: len(record["grid"][a]))
    shared = [(a, v) for a, v in nan[0]["cell"].items() if a != big and all(c["cell"][a] == v for c in nan)
              and not all(c["cell"][a] == v for c in record["cells"])]
    axis, value = shared[0]
    return SimpleNamespace(broken=broken, axis=axis, value=value, big=big, base=record["grid"][big][len(record["grid"][big]) // 2],
                           nan=nan, where=f"{axis} = {value}")


def _honest(record: dict[str, Any]) -> dict[str, Any]:
    """The same record where the undefined metrics have values at one of the settings that return them (as they would where
    something is produced) and stay undefined at the others."""
    out = copy.deepcopy(record)
    facts = _facts(record)
    target = _nan_cells(out)[0]
    for i, trial in enumerate(target["trials"]):
        for k, name in enumerate(facts.broken):
            trial[name] = 2.4 + 0.7 * k + 0.2 * i
    # the proportions of an honest record are sampled: one is a rare event that stays 0 in a small pilot, the others vary
    proportions = [m["id"] for m in record["metrics"] if m["kind"] == "proportion"]
    rare = next((m for m in proportions if any(m in t for c in out["cells"] for t in c["trials"])), None)
    for c in out["cells"]:
        for i, trial in enumerate(c["trials"]):
            for m in proportions:
                if m in trial:
                    trial[m] = 0.0 if m == rare else float(i % 2)
    return out


def _all_undefined(record: dict[str, Any]) -> dict[str, Any]:
    """The same record where no metric is ever a number (nothing the plan asks for has a value)."""
    out = copy.deepcopy(record)
    for c in out["cells"]:
        for trial in c["trials"]:
            for name in trial:
                trial[name] = float("nan")
    return out


def _key(cell: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(sorted(cell.items()))


class Answers:
    """An executor that answers each trial from the record instead of running a simulation."""

    def __init__(self, record: dict[str, Any]) -> None:
        self.by_cell = {_key(c["cell"]): c["trials"] for c in record["cells"]}
        self.calls = 0

    async def execute(self, cmd: list[str], *, cwd: Path, timeout_s: int, env: Any = None) -> Any:
        self.calls += 1
        spec_path, out_path = Path(cwd) / cmd[2], Path(cwd) / cmd[3]
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if spec.get("members"):  # FI's call of run_trial on several settings to see what it reaches: nothing is entered
            rows = [{"nonce": m["nonce"], "trial": 0, "seed": m["trials"][0].get("seed"), "status": "ok", "duration_s": 0.01,
                     "values": next(iter(self.by_cell.values()))[0], "warnings": [],
                     "call_record": {"entered": 0, "spawned": 0}} for m in spec["members"]]
            out_path.write_text(chr(10).join(json.dumps(r, allow_nan=True) for r in rows) + chr(10), encoding="utf-8")
            return SimpleNamespace(returncode=0, timed_out=False, stdout="", stderr="")
        trials = self.by_cell[_key(spec["cell"])]
        rows = [{"nonce": spec["nonce"], "trial": t["trial"], "seed": t.get("seed"), "status": "ok", "duration_s": 0.01,
                 "values": trials[t["trial"] % len(trials)], "warnings": []} for t in spec["trials"]]
        out_path.write_text("\n".join(json.dumps(r, allow_nan=True) for r in rows) + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, timed_out=False, stdout="", stderr="")

    def python_path(self, root: Path) -> str:
        return "python"


def _kinds(record: dict[str, Any]) -> dict[str, str]:
    return {m["id"]: m["kind"] for m in record["metrics"]}


def _observations(record: dict[str, Any], cells: list[dict[str, Any]] | None = None) -> list[tuple[dict[str, Any], dict[str, float]]]:
    wanted = {_key(c) for c in cells} if cells is not None else None
    return [(dict(item["cell"]), dict(t)) for item in record["cells"] if wanted is None or _key(item["cell"]) in wanted
            for t in item["trials"]]


def test_the_evidence_is_what_the_run_log_says() -> None:
    log = (FIXTURE / "run_log_excerpt.txt").read_text(encoding="utf-8")
    assert "0 with a value and 52000 with none" in log and "takes about 1 h 28 min" in log
    record = _record()
    facts = _facts(record)
    assert len(facts.broken) == 2 and facts.nan
    assert all(math.isnan(t[m]) for c in facts.nan for t in c["trials"] for m in facts.broken)
    others = [c for c in record["cells"] if c not in facts.nan]
    assert all(m not in t for c in others for t in c["trials"] for m in facts.broken), \
        "the other settings do not return these metrics at all"
    assert "the code does not compute the study's main quantity" in (FIXTURE / "STUCK.json").read_text(encoding="utf-8")


def test_the_pilot_reads_the_real_trials_and_names_the_metric_the_settings_and_the_values() -> None:
    record = _record()
    facts = _facts(record)
    pilot = est.pilot_problems(_observations(record), _kinds(record), tried_all="; FI also tried every value of every setting")
    found = {p.metric: p for p in pilot.problems}
    assert set(facts.broken) <= set(found) and all(found[m].kind == "undefined" for m in facts.broken)
    # its proportions sit at opposite bounds (one always 1, another always 0): not the stuck-proportion rule, which
    # needs two at the SAME bound; the record is still sent back for the metric no trial measured
    assert {p.kind for p in pilot.problems} == {"undefined"}
    first = facts.broken[0]
    text = found[first].says
    assert text.startswith(f"the metric `{first}` was not a number in any of the 8 pilot trials, at any of the 4 settings tried")
    assert facts.where in text and "The values that came back: nan" in text
    assert "may be undefined at the settings it does not apply to" in text
    assert pilot.trials == 40 and pilot.settings == 20 and not pilot.unsure
    message = est.directive(pilot)
    assert message.startswith("FI ran 40 trials of the simulation at 20 settings") and f"`{facts.broken[1]}`" in message
    assert "expected" not in message.lower(), "the repair is never given an expected value"


def test_a_metric_that_has_a_value_somewhere_is_not_a_finding_though_it_is_undefined_elsewhere() -> None:
    record = _honest(_record())
    facts = _facts(_record())
    pilot = est.pilot_problems(_observations(record), _kinds(record))
    assert pilot.problems == [], [p.says for p in pilot.problems]
    assert facts.broken[0] in pilot.checked
    name = facts.broken[0]
    values = [t[name] for c in record["cells"] for t in c["trials"] if name in t]
    assert any(math.isnan(v) for v in values) and any(not math.isnan(v) for v in values)


def test_nothing_is_claimed_about_a_subset_the_pilot_could_not_all_try() -> None:
    record = _record()
    facts = _facts(record)
    ran = [c["cell"] for c in record["cells"] if c["cell"][facts.big] == facts.base][:2]
    pilot = est.pilot_problems(_observations(record, ran), _kinds(record), unsure=set(facts.broken))
    assert pilot.problems == [] and pilot.unsure == facts.broken


def test_the_other_findings_are_a_constant_mean_and_an_output_that_never_changes() -> None:
    cells = [{"a": a} for a in (1, 2, 3)]
    moving = [({**c}, {"x": float(c["a"]) + 0.1 * t, "m": 5.0}) for c in cells for t in range(2)]
    # Values that did not change are an observation. They are a finding only with evidence from the code that the value is
    # built from no setting (core/flat_output.py).
    fixed = 'def run_trial(cell, trial, seed):\n    return {"x": cell["a"] + trial * 0.1, "m": 5.0}\n'
    responding = 'def run_trial(cell, trial, seed):\n    return {"x": cell["a"] + trial * 0.1, "m": 5.0 + 0.0 * cell["a"]}\n'
    pilot = est.pilot_problems(moving, {"x": "mean", "m": "mean"}, source=fixed)
    assert [(p.metric, p.kind) for p in pilot.problems] == [("m", "constant")]
    assert "exactly 5" in pilot.problems[0].says and "never responds" in pilot.problems[0].says
    assert est.pilot_problems(moving, {"x": "mean", "m": "mean"}).problems == [], "no code to read: no evidence"
    assert est.pilot_problems(moving, {"x": "mean", "m": "mean"}, source=responding).problems == [], "the code reads the setting"
    # a proportion that is 0 everywhere in a small pilot is a rare event, not a fault; nor is a metric the plan expects constant
    rare = [({**c}, {"x": float(c["a"]) + 0.1 * t, "p": 0.0}) for c in cells for t in range(2)]
    assert est.pilot_problems(rare, {"x": "mean", "p": "proportion"}, source=fixed).problems == []
    assert est.pilot_problems(moving, {"x": "mean", "m": "mean"}, exempt={"m"}, source=fixed).problems == []
    # every number the same at every setting, from code that lets no setting reach them
    flat = [({**c}, {"x": 1.0, "m": 5.0}) for c in cells for _ in range(2)]
    ignoring = 'def run_trial(cell, trial, seed):\n    return {"x": 1.0, "m": 5.0}\n'
    assert [p.kind for p in est.pilot_problems(flat, {"x": "mean"}, source=ignoring).problems] == ["flat"]
    # the same numbers from code that reads the settings (a conserved quantity) are an observation: nothing is sent back
    conserved = ('def run_trial(cell, trial, seed):\n    a = cell["a"]\n    b = 10.0 - a\n    return {"x": 1.0 + 0 * (a + b), "m": a + b}\n')
    assert est.pilot_problems(flat, {"x": "mean"}, source=conserved).problems == []
    assert est.pilot_problems(flat, {"x": "mean"}).problems == []


@pytest.mark.asyncio
async def test_the_pilot_tries_the_small_settings_in_every_combination_before_it_says_a_metric_never_had_a_value(
    tmp_path: Path,
) -> None:
    record = _record()
    facts = _facts(record)
    ex = Answers(record)
    quest = tmp_path / "quest"
    quest.mkdir()
    grid = record["grid"]
    probes, why = await est.measure(ex, "python", quest, quest / "simulate.py", grid, runs=1000, deterministic=False,
                                    limit_s=8 * 3600, budget_s=600)
    assert probes is not None and why == ""
    # the base, the first and last of each setting, and the quarter points of the 13-value setting (core/run_estimate.py)
    assert len(probes) == len(est.probe_cells(grid)) == 8 and all(len(p.trials) == 2 for p in probes)
    assert [c for c, _v in est.observations(probes) if c[facts.axis] == facts.value] != []
    # the six settings alone cannot say whether a metric applies only to some combinations of the small settings
    todo, whole = est.confirm_cells(grid, [p.cell for p in probes])
    # the 4 other combinations of the small settings, and the other values of the largest setting (its ends and quarter
    # points, which are timed, are not among them)
    assert whole and len(todo) == 12, "the 4 other combinations of the small settings and the 8 other values of the largest"
    assert len([c for c in todo if c[facts.big] != facts.base]) == 8
    result = await est.pilot(ex, "python", quest, quest / "simulate.py", grid, probes, _kinds(record), deterministic=False,
                             budget_s=600, allowance_s=60)
    assert set(facts.broken) <= {p.metric for p in result.problems} and result.settings == 20 and result.trials == 28
    assert ("FI also tried every value of every setting and every combination of the settings that take few values "
            "(20 settings in all)") in next(p for p in result.problems if p.kind == "undefined").says
    assert not (quest / "raw").exists(), "the pilot trials are not results"


@pytest.mark.asyncio
async def test_a_subset_that_cannot_all_be_tried_is_never_a_stop(tmp_path: Path) -> None:
    record = _record()
    facts = _facts(record)
    ex = Answers(record)
    quest = tmp_path / "quest"
    quest.mkdir()
    probes, _why = await est.measure(ex, "python", quest, quest / "simulate.py", record["grid"], runs=1000,
                                     deterministic=False, limit_s=8 * 3600, budget_s=600)
    result = await est.pilot(ex, "python", quest, quest / "simulate.py", record["grid"], probes, _kinds(record),
                             deterministic=False, budget_s=1, allowance_s=60)  # no time to try the combinations
    assert result.problems == [] and set(result.unsure) == set(facts.broken)


@pytest.mark.asyncio
async def test_no_trial_is_run_when_the_combinations_tried_could_not_show_anything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """More combinations than FI tries, or one that did not finish: nothing can be said of the metric, so no more trials."""
    record = _record()
    facts = _facts(record)
    ex = Answers(record)
    quest = tmp_path / "quest"
    quest.mkdir()
    probes, _why = await est.measure(ex, "python", quest, quest / "simulate.py", record["grid"], runs=1000,
                                     deterministic=False, limit_s=8 * 3600, budget_s=600)

    async def pilot() -> Any:
        ex.calls = 0
        return await est.pilot(ex, "python", quest, quest / "simulate.py", record["grid"], probes, _kinds(record),
                               deterministic=False, budget_s=600, allowance_s=60)

    async def not_finished(*_a: Any, **_k: Any) -> None:
        ex.calls += 1

    with monkeypatch.context() as m:
        m.setattr(est, "CONFIRM_MAX", 11)  # one fewer than there are
        result = await pilot()
    assert ex.calls == 0 and result.problems == [] and set(result.unsure) == set(facts.broken)
    monkeypatch.setattr(est, "run_values", not_finished)
    result = await pilot()
    assert ex.calls == 1 and result.problems == [] and set(result.unsure) == set(facts.broken)


def _engine_and_runner(tmp_path: Path, record: dict[str, Any]) -> tuple[Any, Any, Answers]:
    eng = _engine(tmp_path, [])
    eng.config.execution.timeout_s = 8 * 3600  # the quest's own limit
    protocol = {"grid": record["grid"], "runs_per_setting": 1000, "metrics": record["metrics"]}
    eng._protocol_block = lambda state: protocol  # type: ignore[method-assign]
    code = eng.quest_root / "code"
    code.mkdir(parents=True, exist_ok=True)
    (code / "simulate.py").write_text("def run_trial(cell, trial, seed):\n    return {'y': 1.0}\n", encoding="utf-8")
    (code / "experiment.py").write_text("print('RESULT_JSON: {}')\n", encoding="utf-8")
    ex = Answers(record)
    eng.executor = ex  # type: ignore[assignment]
    runner = trial_runner.TrialsRunner(
        ex, quest_root=eng.quest_root, protocol=lambda: protocol, deterministic=False,  # type: ignore[arg-type]
        simulate=code / "simulate.py", analysis=code / "experiment.py", log=eng._log)
    return eng, runner, ex


@pytest.mark.asyncio
async def test_the_pilot_sends_the_simulation_back_with_the_exact_finding_and_then_ends_in_the_honest_stop_when_no_result_has_a_value(
    tmp_path: Path,
) -> None:
    record = _all_undefined(_record())
    facts = _facts(_record())
    first, second = facts.broken
    eng, runner, ex = _engine_and_runner(tmp_path, record)
    state: dict[str, Any] = {"iteration": 0, "exec_reflect_iter": 0}
    patch = await eng._size_the_run(state, runner, "python", None)
    assert patch is not None
    result = patch["exec_result"]
    assert result["failed_script"] == "simulate.py" and result["directive"] is True
    said = result["stderr_tail"]
    assert f"the metric `{first}` was not a number in any of the 5 pilot trials, at any of the 4 settings tried" in said
    assert facts.where in said and "The values that came back: nan" in said and f"`{second}`" in said
    assert eng._route_after_execute_reflect({"exec_result": result, "exec_reflect_iter": 0}) == "retry"
    assert ex.calls <= 24, "found in a couple of dozen trials, not after the study"
    pilot = est.read_pilot_record(eng.quest_root)
    assert pilot["outcome"] == "repairing" and pilot["repairs"] == 1 and pilot["problems"]
    assert not (eng.quest_root / "raw").exists() and est.read_record(eng.quest_root).get("fits") is None
    # the repairs are spent: the honest stop, with the same finding, in the same few trials
    state["exec_reflect_iter"] = eng.config.engine.exec_reflect_max_iterations
    stop = await eng._size_the_run(state, runner, "python", None)
    assert stop is not None and stop["exec_result"]["cannot_repair"].startswith("a small trial run before the study")
    assert f"`{first}`" in stop["exec_result"]["cannot_repair"] and ex.calls <= 48
    verdict = eng._no_results_verdict({**state, "exec_result": stop["exec_result"], "result_json": {}})
    assert verdict is not None and verdict["stuck_reason"] == "cannot_repair"
    final = est.read_pilot_record(eng.quest_root)
    assert final["outcome"] == "stopped" and final["repairs"] == 1
    # QUALITY.md says what the pilot found and how many repairs it caused
    report = quality_report.build(eng.quest_root, running=False)
    assert report["pilot"]["outcome"] == "stopped" and report["pilot"]["repairs"] == 1
    shown = quality_report.render(report)
    run_items = [p for s in report["stages"] if s["stage"] == "run" for p in s["problems"]["items"]]
    assert any(p["found_by"] == "FI's pilot check" and p["status"] == "not fixed" for p in run_items)
    assert "Pilot check:" in shown and "Repairs it caused: 1." in shown


@pytest.mark.asyncio
async def test_a_result_that_is_never_a_number_is_left_out_after_the_repairs_and_the_study_runs_for_the_rest(
    tmp_path: Path,
) -> None:
    """The decision: the repairs ended and two of the plan's results are still never a number while the others have values:
    the two are left out with their reason (the record the paper and QUALITY.md read), the study is not stopped."""
    from core import paper_facts

    record = _record()
    facts = _facts(record)
    eng, runner, ex = _engine_and_runner(tmp_path, record)
    state: dict[str, Any] = {"iteration": 0, "exec_reflect_iter": 0}
    assert await eng._size_the_run(state, runner, "python", None) is not None, "the repairs come first, as before"
    assert est.read_pilot_record(eng.quest_root)["outcome"] == "repairing"
    assert not eng._topic_covered_read().get("not_done")
    state["exec_reflect_iter"] = eng.config.engine.exec_reflect_max_iterations
    assert await eng._size_the_run(state, runner, "python", None) is None, "no stop: the other results have values"
    pilot = est.read_pilot_record(eng.quest_root)
    assert pilot["outcome"] == "passed" and pilot["problems"] == []
    assert [d["metric"] for d in pilot["left_out"]] == facts.broken
    entries = eng._topic_covered_read()["not_done"]
    assert [e["name"] for e in entries] == facts.broken and {e["kind"] for e in entries} == {"never_a_number"}
    assert "was not obtained: it was not a number at any of the" in entries[0]["sentence"]
    # the paper must say it (the Limitations), through the path every other thing not done takes
    items = {i.name: i for i in paper_facts.required_items(eng.quest_root)}
    assert set(facts.broken) <= set(items) and all("not obtained" in items[n].sentence for n in facts.broken)
    report = quality_report.build(eng.quest_root, running=False)
    assert "left out and the study ran for the rest" in report["pilot"]["says"] and facts.broken[0] in report["pilot"]["says"]
    # a resume with the same simulation reads nothing again and keeps them
    before = ex.calls
    assert await eng._size_the_run(state, runner, "python", None) is None
    assert ex.calls == before, "nothing is timed or read again"
    eng._refresh_not_done(state)
    assert [e["name"] for e in eng._topic_covered_read()["not_done"]] == facts.broken
    # the pilot's record no longer names them (a new version of the code that gives them values): they are taken away
    est.write_pilot_record(eng.quest_root, {**est.read_pilot_record(eng.quest_root), "left_out": []})
    eng._refresh_not_done(state)
    assert not eng._topic_covered_read().get("not_done")


@pytest.mark.asyncio
async def test_a_left_out_result_is_withheld_even_where_the_full_run_gives_it_a_value(tmp_path: Path) -> None:
    """The full run returns a finite value for a result the pilot left out, at a setting the pilot did not try: no value
    for it reaches the results the analysis sees, the tables or the paper's facts; the Limitations note stands."""
    from core import paper_facts, result_checks, trial_table

    record = _record()
    facts = _facts(record)
    eng, runner, _ex = _engine_and_runner(tmp_path, record)
    state: dict[str, Any] = {"iteration": 0, "exec_reflect_iter": eng.config.engine.exec_reflect_max_iterations}
    assert await eng._size_the_run(state, runner, "python", None) is None
    gone = facts.broken[0]
    assert gone in result_checks.left_out_by_record(eng.quest_root)
    run = {"results": {gone: 3.21, f"{gone}_values": [3.1, 3.3], "kept": 7.5}, "by_setting": [{"x": 1, gone: 2.2, "kept": 1.0}]}
    seen = eng._without_typed_results(run)
    assert gone not in json.dumps(seen) and seen["results"]["kept"] == 7.5, seen
    raw = eng.quest_root / "raw"
    raw.mkdir(exist_ok=True)
    (raw / "trials.json").write_text(json.dumps({"cells": [{"cell": {"x": 1}, "metrics": {gone: {"values": [3.2, 3.4]},
                                                                                         "kept": {"values": [1.0, 2.0]}}}]}),
                                     encoding="utf-8")
    shown = trial_table._record(eng.quest_root)
    assert shown and all(gone not in c["metrics"] and "kept" in c["metrics"] for c in shown)
    items = {i.name: i for i in paper_facts.required_items(eng.quest_root)}
    assert gone in items and "not obtained" in items[gone].sentence, "the Limitations note stands"
    # nothing was left out for a pilot that did not leave anything out
    est.write_pilot_record(eng.quest_root, {**est.read_pilot_record(eng.quest_root), "left_out": []})
    assert gone not in result_checks.left_out_by_record(eng.quest_root)


@pytest.mark.asyncio
@pytest.mark.parametrize("as_list", [False, True])
async def test_a_result_that_is_the_plans_main_quantity_is_never_left_out_the_study_stops(tmp_path: Path, as_list: bool) -> None:
    """The plan's own record names its main quantity (``protocol.precision.metric``, a name or a list of names): when that
    result is never a number, the study stops as before even though others have values."""
    record = _record()
    facts = _facts(record)
    eng, runner, _ex = _engine_and_runner(tmp_path, record)
    head = facts.broken[1]
    eng._protocol_block({})["precision"] = {"target_half_width": 0.1, "metric": [head, "other"] if as_list else head}
    state: dict[str, Any] = {"iteration": 0, "exec_reflect_iter": eng.config.engine.exec_reflect_max_iterations}
    stop = await eng._size_the_run(state, runner, "python", None)
    assert stop is not None and stop["exec_result"]["cannot_repair"].startswith("a small trial run before the study")
    assert est.read_pilot_record(eng.quest_root)["outcome"] == "stopped"
    assert not eng._topic_covered_read().get("not_done")


@pytest.mark.asyncio
async def test_a_result_that_is_not_the_main_quantity_is_still_left_out_when_the_plan_names_another(tmp_path: Path) -> None:
    record = _record()
    facts = _facts(record)
    eng, runner, _ex = _engine_and_runner(tmp_path, record)
    valued = next(m["id"] for m in record["metrics"] if m["id"] not in facts.broken)
    eng._protocol_block({})["precision"] = {"target_half_width": 0.1, "metric": valued}
    state: dict[str, Any] = {"iteration": 0, "exec_reflect_iter": eng.config.engine.exec_reflect_max_iterations}
    assert await eng._size_the_run(state, runner, "python", None) is None
    assert [d["metric"] for d in est.read_pilot_record(eng.quest_root)["left_out"]] == facts.broken


def test_the_main_quantity_is_read_from_the_protocols_precision() -> None:
    assert est.headline_metrics({"precision": {"metric": "a"}}) == {"a"}
    assert est.headline_metrics({"precision": {"metric": ["a", " b ", 3]}}) == {"a", "b"}
    assert est.headline_metrics({"precision": [{"metric": "a"}, {"metric": ["c"]}]}) == {"a", "c"}
    assert est.headline_metrics({"precision": {"target": 1}}) == set() and est.headline_metrics(None) == set()
    pilot = est.Pilot(problems=[est.PilotProblem("a", "undefined", "s")], with_values=["b"])
    assert est.left_out_metrics(pilot, {"a"}) == [] and est.left_out_metrics(pilot, {"b"}) == ["a"]


@pytest.mark.asyncio
async def test_a_pilot_record_of_an_older_version_is_read_again_not_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A record an older FI wrote has no list of the metrics that had a value, so reusing it would bring back the stop that
    leaving a result out removes: it is not reused."""
    record = _honest(_record())
    eng, runner, ex = _engine_and_runner(tmp_path, record)
    state = {"iteration": 0, "exec_reflect_iter": 0}
    assert await eng._size_the_run(state, runner, "python", None) is None
    pilot = est.read_pilot_record(eng.quest_root)
    assert pilot["schema"] == est.PILOT_SCHEMA
    seen: list[float] = []
    real = est.pilot

    async def watching(*a: Any, **kw: Any) -> Any:
        seen.append(float(kw["budget_s"]))
        return await real(*a, **kw)

    monkeypatch.setattr(est, "pilot", watching)
    grid, runs, thresholds = eng._grid_and_runs(state)
    probes, _why = await est.measure(ex, "python", eng.quest_root, runner.simulate, grid, runs=runs, deterministic=False,
                                     limit_s=8 * 3600, budget_s=600)
    assert await eng._pilot_gate(state, runner, "python", None, grid, probes, thresholds, 8 * 3600, 600.0) is None
    assert seen == [], "a record of this version is reused"
    legacy = {k: v for k, v in pilot.items() if k not in ("schema", "metrics_with_values")}
    est.write_pilot_record(eng.quest_root, legacy)
    assert await eng._pilot_gate(state, runner, "python", None, grid, probes, thresholds, 8 * 3600, 600.0) is None
    assert len(seen) == 1, "a record without the version is read again"


def test_only_a_pilot_whose_every_finding_is_a_never_a_number_metric_with_another_result_valued_leaves_it_out() -> None:
    def problem(metric: str, kind: str = "undefined") -> est.PilotProblem:
        return est.PilotProblem(metric, kind, "says")

    assert est.left_out_metrics(est.Pilot(problems=[problem("a")], with_values=["b"])) == ["a"]
    assert est.left_out_metrics(est.Pilot(problems=[problem("a"), problem("b")], with_values=["c"])) == ["a", "b"]
    assert est.left_out_metrics(est.Pilot(problems=[problem("a")], with_values=[])) == [], "nothing has a value: the stop stays"
    assert est.left_out_metrics(est.Pilot(problems=[problem("a"), problem("b", "constant")], with_values=["c"])) == []
    assert est.left_out_metrics(est.Pilot(problems=[problem("", "aggregate")], with_values=["c"])) == []
    assert est.left_out_metrics(est.Pilot(problems=[], with_values=["c"])) == []
    # The main quantity is matched as the code review matches it: in any case, and inside a per-trial or prefixed name.
    assert est.left_out_metrics(est.Pilot(problems=[problem("headline")], with_values=["aux"]), {"Headline"}) == []
    assert est.left_out_metrics(est.Pilot(problems=[problem("per_trial_outcome")], with_values=["aux"]), {"outcome"}) == []
    assert est.left_out_metrics(est.Pilot(problems=[problem("a")], with_values=["b"]), {"b"}) == ["a"]


def test_the_pilot_names_the_metrics_that_were_a_number_somewhere() -> None:
    obs = [({"x": 1}, {"a": float("nan"), "b": 1.0, "c": None}), ({"x": 2}, {"a": float("nan"), "b": float("nan"), "c": None})]
    pilot = est.pilot_problems(obs, {"a": "mean", "b": "mean", "c": "mean"})
    assert pilot.with_values == ["b"] and {p.metric for p in pilot.problems} == {"a", "c"}


@pytest.mark.asyncio
async def test_an_honest_record_with_some_undefined_values_goes_on_and_is_recorded(tmp_path: Path) -> None:
    record = _honest(_record())
    eng, runner, ex = _engine_and_runner(tmp_path, record)
    patch = await eng._size_the_run({"iteration": 0, "exec_reflect_iter": 0}, runner, "python", None)
    assert patch is None, "no false stop"
    pilot = est.read_pilot_record(eng.quest_root)
    assert pilot["outcome"] == "passed" and pilot["repairs"] == 0 and pilot["problems"] == []
    report = quality_report.build(eng.quest_root, running=False)
    assert report["pilot"]["says"].endswith("nothing was wrong") and report["pilot"]["repairs"] == 0
    # a resume with the same simulation does not read it again
    before = ex.calls
    assert await eng._size_the_run({"iteration": 0, "exec_reflect_iter": 0}, runner, "python", None) is None
    assert ex.calls == before


@pytest.mark.asyncio
async def test_a_pilot_reading_an_older_fi_made_of_the_same_code_is_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older FI (main) keyed the pilot's reading with its own hash of ``code/``: on the same code it is reused and its
    extra trials are not run again; a key no rule gives for this code is read again."""
    from core import hidden_check

    record = _honest(_record())
    eng, runner, ex = _engine_and_runner(tmp_path, record)
    state = {"iteration": 0, "exec_reflect_iter": 0}
    assert await eng._size_the_run(state, runner, "python", None) is None
    pilot = est.read_pilot_record(eng.quest_root)
    assert pilot["outcome"] == "passed"
    old = hidden_check.main_code_sha(eng.quest_root)
    assert old and old != hidden_check.code_sha(eng.quest_root)
    kinds = pilot["code_key"].partition("|")[2]
    seen: list[float] = []
    real = est.pilot

    async def watching(*a: Any, **kw: Any) -> Any:
        seen.append(float(kw["budget_s"]))
        return await real(*a, **kw)

    monkeypatch.setattr(est, "pilot", watching)
    grid, runs, thresholds = eng._grid_and_runs(state)
    probes, _why = await est.measure(ex, "python", eng.quest_root, runner.simulate, grid, runs=runs, deterministic=False,
                                     limit_s=8 * 3600, budget_s=600)
    est.write_pilot_record(eng.quest_root, {**pilot, "code_key": f"{old}|{kinds}"})
    assert await eng._pilot_gate(state, runner, "python", None, grid, probes, thresholds, 8 * 3600, 600.0) is None
    assert seen == [], "the older FI's reading of the same code is reused"
    est.write_pilot_record(eng.quest_root, {**pilot, "code_key": f"{'0' * 64}|{kinds}"})
    assert await eng._pilot_gate(state, runner, "python", None, grid, probes, thresholds, 8 * 3600, 600.0) is None
    assert len(seen) == 1, "a reading keyed by no rule for this code is made again"


@pytest.mark.asyncio
async def test_the_confirmation_is_made_once_per_version_of_the_code_and_counts_against_the_sizing_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _honest(_record())
    eng, runner, ex = _engine_and_runner(tmp_path, record)
    # this study is long enough to be sped up before it is sized; the runs counted here are the timing's only
    eng.config.engine.improve_rounds = 0
    seen: list[float] = []
    real = est.pilot

    async def watching(*a: Any, **kw: Any) -> Any:
        seen.append(float(kw["budget_s"]))
        return await real(*a, **kw)

    monkeypatch.setattr(est, "pilot", watching)
    state = {"iteration": 0, "exec_reflect_iter": 0}
    assert await eng._size_the_run(state, runner, "python", None) is None
    assert len(seen) == 1 and eng._pilot_spent > 0
    # the run is made smaller (the same code): it is timed again, but the correctness reading is reused, not made again
    protocol = eng._protocol_block(state)
    protocol["runs_per_setting"] = 500
    before = ex.calls
    assert await eng._size_the_run(state, runner, "python", None) is None
    assert len(seen) == 1, "the confirmation is not run again for the same code"
    assert ex.calls - before == len(est.probe_cells(record["grid"])) + 1, "only the timing trials ran (each setting once, the base again)"
    # a changed version of the code is read again, with what is left of the sizing's budget (the time already spent is deducted)
    code = eng.quest_root / "code" / "simulate.py"
    code.write_text(code.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    grid, runs, thresholds = eng._grid_and_runs(state)
    probes, _why = await est.measure(ex, "python", eng.quest_root, runner.simulate, grid, runs=runs, deterministic=False,
                                     limit_s=8 * 3600, budget_s=600)
    eng._pilot_spent = 100.0
    assert await eng._pilot_gate(state, runner, "python", None, grid, probes, thresholds, 8 * 3600, 600.0) is None
    assert len(seen) == 2 and seen[1] == 300.0 - 100.0, seen
    assert est.read_pilot_record(eng.quest_root)["code_key"].split("|")[0]


@pytest.mark.asyncio
async def test_a_finding_for_unchanged_code_is_reused_without_new_trials(tmp_path: Path) -> None:
    eng, runner, ex = _engine_and_runner(tmp_path, _record())
    state: dict[str, Any] = {"iteration": 0, "exec_reflect_iter": 0}
    first = await eng._size_the_run(state, runner, "python", None)
    assert first is not None
    before = ex.calls
    second = await eng._size_the_run(state, runner, "python", None)  # the repair changed nothing
    assert second is not None and est.read_pilot_record(eng.quest_root)["repairs"] == 2
    assert ex.calls == before, "neither the timing of the same simulation nor the pilot ran again"
