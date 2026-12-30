"""The two checks the engine makes on the simulation (core/run_checks.py): a result typed into the code is sent back to be
computed and, when it stays, left out of the paper; the whole run is timed on a few real trials before it starts, made
smaller by the plan's model when it would not fit the time allowed, and stops the quest plainly when it still would not.
Fake model, toy simulations (a cooling cup, a damped spring), real subprocesses."""

from __future__ import annotations

from tests._engine_text import engine_text
import asyncio
import copy
import json
import math
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from core import plan, run_checks, run_estimate, trial_runner
from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
from core.engine import Engine
from core.execution import SharedInterpreterExecutor
from tests import exact_timing
from tests.exact_timing import VIRTUAL_CLOCK
from tests.test_plan_optimisation import EXTRA, HEAT_SINK, _NO_OBJECTIONS, _engine as _plan_engine

pytestmark = pytest.mark.usefixtures("a_process_for_each_design")

# ---- an exact clock for the timing (tests/exact_timing.py) ------------------------------------------------------------


@pytest.fixture(autouse=True)
def _exact_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    exact_timing.install(monkeypatch)

# ---- a result typed into the code ---------------------------------------------------------------------------------------

TYPED_SIM = '''\
import random

def run_trial(cell, trial, seed):
    rng = random.Random(seed)
    temp = 90.0
    for _ in range(int(cell["n"])):
        temp += (20.0 - temp) * 0.01 + rng.gauss(0, 0.1)
    return {"final_temp": temp, "lid_on": 1.0}
'''
COMPUTED_SIM = TYPED_SIM.replace('"lid_on": 1.0', '"lid_on": float(temp < 80.0)')


class _Client:
    def __init__(self, replies: list[str], asked: list[str]) -> None:
        self.replies, self.asked = replies, asked
        self.last_usage = None
        self.last_model = "test-model"

    async def chat(self, messages: list[dict[str, str]], **kw: Any) -> str:
        self.asked.append(messages[-1]["content"])
        return self.replies[min(len(self.asked), len(self.replies)) - 1]


def _typed_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replies: list[str]) -> tuple[Engine, list[str]]:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    asked: list[str] = []
    eng = Engine(Config(
        topic="a neutral topic about a cooling cup", title="typed", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, oracle_check="off"),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60, split_analysis=True),
        knowledge=KnowledgeConfig(enabled=False), output=OutputConfig(output_dir=tmp_path / "outputs"),
    ))
    eng._client = _Client(replies, asked)  # type: ignore[assignment]
    (eng.quest_root / "code").mkdir(parents=True, exist_ok=True)
    (eng.quest_root / "code" / "simulate.py").write_text(TYPED_SIM, encoding="utf-8")
    return eng, asked


@pytest.mark.asyncio
async def test_a_typed_in_result_is_sent_back_and_a_repair_that_computes_it_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng, asked = _typed_engine(tmp_path, monkeypatch, [json.dumps({"code": COMPUTED_SIM, "patch_summary": "computed"})])
    assert await eng._results_from_computation({}) is True and len(asked) == 1
    assert "simulate.py line 8: `lid_on` is returned as 1.0, a number typed into the code" in asked[0]
    assert "compute it from the simulation" in asked[0]
    assert (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == COMPUTED_SIM
    assert eng._left_out_quantities() == set() and eng._run_checks_note() == ""
    assert not (eng.quest_root / "needs" / "TYPED_RESULTS_CHECK.json").exists()


@pytest.mark.asyncio
async def test_a_typed_in_result_that_stays_is_left_out_with_a_plain_note_and_is_not_asked_about_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng, asked = _typed_engine(tmp_path, monkeypatch, [json.dumps({"code": TYPED_SIM, "patch_summary": "no change"})])
    assert await eng._results_from_computation({}) is False
    assert len(asked) == 2, "asked twice, the simulation kept as written"
    assert eng._left_out_quantities() == {"lid_on"}
    record = json.loads((eng.quest_root / "needs" / "TYPED_RESULTS_CHECK.json").read_text(encoding="utf-8"))
    assert record["removed_quantities"] == ["lid_on"] and "typed into the code" in record["note"]
    note = eng._run_checks_note()
    assert "`lid_on` was left out" in note and "in the discussion" in note and "not computed by the simulation" in note
    log = (eng.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")
    assert "The paper does not use it and says so." in log
    # The quantity is not in the result the analysis hands on.
    assert eng._without_typed_results({"final_temp": 1.0, "lid_on": 1.0, "rows": [{"lid_on": 1}]}) == {
        "final_temp": 1.0, "rows": [{}]}
    # A resume (the same simulation) asks no more, and still leaves it out.
    assert await eng._results_from_computation({}) is False and len(asked) == 2
    assert eng._left_out_quantities() == {"lid_on"}
    # Once the simulation computes it, the record goes.
    (eng.quest_root / "code" / "simulate.py").write_text(COMPUTED_SIM, encoding="utf-8")
    await eng._results_from_computation({})
    assert eng._left_out_quantities() == set() and eng._run_checks_note() == ""


@pytest.mark.asyncio
async def test_a_repair_that_is_not_the_same_simulation_is_not_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for reply in ("{}", json.dumps({"code": "print('hello')\n"}), json.dumps({"code": "def broken(:\n"}),
                  json.dumps({"code": TYPED_SIM})):
        eng, asked = _typed_engine(tmp_path / re.sub(r"\W", "", reply)[:8], monkeypatch, [reply])
        assert await eng._results_from_computation({}) is False
        assert (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == TYPED_SIM, reply


@pytest.mark.asyncio
async def test_a_simulation_with_nothing_typed_in_is_not_asked_about(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, asked = _typed_engine(tmp_path, monkeypatch, ["{}"])
    (eng.quest_root / "code" / "simulate.py").write_text(COMPUTED_SIM, encoding="utf-8")
    assert await eng._results_from_computation({}) is False and asked == []


@pytest.mark.asyncio
async def test_a_later_text_of_the_simulation_is_read_again_and_an_unchanged_one_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The text a gate's repair leaves: a literal the first reading never saw.
    eng, asked = _typed_engine(tmp_path, monkeypatch, [json.dumps({"code": TYPED_SIM, "patch_summary": "no change"})])
    sim = eng.quest_root / "code" / "simulate.py"
    sim.write_text(COMPUTED_SIM, encoding="utf-8")
    assert await eng._results_from_computation({}) is False and asked == [] and eng._left_out_quantities() == set()
    sim.write_text(TYPED_SIM, encoding="utf-8")  # an oracle repair (or an equation's) typed a result in
    await eng._results_from_computation({})
    assert len(asked) == 2 and eng._left_out_quantities() == {"lid_on"}, "caught, asked twice, then left out"
    # The same text again (the next entry of the node, a retry of the run): nothing is asked, the answer stands.
    await eng._results_from_computation({})
    await eng._results_from_computation({})
    assert len(asked) == 2 and eng._left_out_quantities() == {"lid_on"}
    assert (eng.quest_root / "needs" / "TYPED_RESULTS_CHECK.json").is_file()
    # Another text has its own budget.
    sim.write_text(TYPED_SIM + "\n# repaired elsewhere\n", encoding="utf-8")
    await eng._results_from_computation({})
    assert len(asked) == 4


def test_the_node_reads_the_simulation_again_after_each_gate() -> None:
    src = engine_text()
    node = src[src.index("async def _node_execute("):]
    node = node[:node.index("pilot_run and not self.config.execution.background_jobs")]
    assert "self._gate_pass(state, py, exec_env, seed_path)" in node, "the node makes the checks through one function"
    gates = src[src.index("async def _gate_pass("):src.index("async def _verify_gated_code(")]
    assert gates.count("self._results_from_computation(state)") == 2, "before the gates, and after the equation gate"
    assert "self._typed_results_stable(" in gates, "and until the text the oracle gate leaves has been read"


def _fake_gate(eng: Engine, texts: list[str | None]) -> list[int]:
    """An oracle gate whose repairs write the next text of the simulation (``None``: it leaves the text as it is)."""
    calls: list[int] = []

    async def gate(state: Any, py: Any, env: Any, seed_path: Path) -> str | None:
        calls.append(1)
        text = texts[min(len(calls), len(texts)) - 1]
        if text is None:
            return None
        seed_path.write_text(text, encoding="utf-8")
        return text

    eng._oracle_gate = gate  # type: ignore[method-assign]
    return calls


@pytest.mark.asyncio
async def test_a_second_oracle_repair_that_types_a_result_in_again_is_read_again_until_the_text_is_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng, asked = _typed_engine(tmp_path, monkeypatch, [json.dumps({"code": COMPUTED_SIM, "patch_summary": "computed"})])
    sim = eng.quest_root / "code" / "simulate.py"
    # The first gate left a typed-in result; its repair (the check's) was followed by a second gate repair that typed one in again.
    calls = _fake_gate(eng, [TYPED_SIM + "\n# the gate wrote this\n", None])
    code, stop = await eng._typed_results_stable({}, sys.executable, None, sim, None)
    assert stop is None and len(calls) == 2 and len(asked) == 2, "read, repaired, gated, read, repaired, gated, read"
    assert sim.read_text(encoding="utf-8") == COMPUTED_SIM and code == COMPUTED_SIM
    assert eng._left_out_quantities() == set() and not eng._typed_text_unread(sim)


@pytest.mark.asyncio
async def test_a_simulation_that_never_settles_is_not_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, asked = _typed_engine(tmp_path, monkeypatch, [json.dumps({"code": COMPUTED_SIM, "patch_summary": "computed"})])
    sim = eng.quest_root / "code" / "simulate.py"
    n = {"i": 0}

    async def gate(state: Any, py: Any, env: Any, seed_path: Path) -> str | None:
        n["i"] += 1
        text = TYPED_SIM + f"\n# rewritten {n['i']}\n"
        seed_path.write_text(text, encoding="utf-8")
        return text

    eng._oracle_gate = gate  # type: ignore[method-assign]
    code, stop = await eng._typed_results_stable({}, sys.executable, None, sim, None)
    assert n["i"] == Engine.TYPED_GATE_ROUNDS and stop is not None
    text = stop["exec_result"]["not_run"]
    assert "the text FI would run was not checked for typed-in results" in text and stop["exec_give_up_reason"] == text
    assert eng._typed_text_unread(sim)
    # The repair step leaves it alone and the gate ends the quest without a second design or a paper.
    assert await eng._node_execute_reflect({"exec_result": stop["exec_result"], "exec_give_up_reason": text}) == {}
    verdict = eng._no_results_verdict({"exec_result": stop["exec_result"], "result_json": {}, "iteration": 0})
    assert verdict is not None and verdict["stuck"] is True and verdict["stuck_reason"] == "not_run"
    stuck = await eng._node_stuck_no_findings({"evidence_assessment": {"stuck_reason": "not_run"},
                                               "exec_result": stop["exec_result"]})
    assert "No paper was written" in stuck["stuck"]["say"] and "not checked for typed-in results" in stuck["stuck"]["say"]


ANALYSIS = '''\
import json, os
data = json.load(open(os.environ["FI_TRIALS"]))
names = sorted({m for c in data["cells"] for m in c["metrics"]})
print("RESULT_JSON: " + json.dumps({"seen": names}))
'''


def test_the_analysis_is_not_given_a_left_out_quantity_but_the_ledger_keeps_every_value(tmp_path: Path) -> None:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(TYPED_SIM, encoding="utf-8")
    (root / "code" / "experiment.py").write_text(ANALYSIS, encoding="utf-8")
    cmd = [sys.executable, str(root / "code" / "experiment.py")]

    def run(leave_out: Any):  # noqa: ANN202
        runner = trial_runner.TrialsRunner(
            SharedInterpreterExecutor(python_version="3.11"), quest_root=root,
            protocol={"grid": {"n": [3]}, "runs_per_setting": 2}, deterministic=False,
            simulate=root / "code" / "simulate.py", analysis=root / "code" / "experiment.py", leave_out=leave_out)
        return asyncio.run(runner.execute(cmd, cwd=root, timeout_s=60, env={}))

    assert '"lid_on"' in run(None).stdout
    result = run(lambda: {"lid_on"})
    assert result.returncode == 0 and '"seen": ["final_temp"]' in result.stdout
    ledger = (root / "raw" / "ledger.jsonl").read_text(encoding="utf-8")
    assert "values_sha256" in ledger
    summary = json.loads((root / "raw" / "trials.json").read_text(encoding="utf-8"))
    assert "lid_on" in summary["cells"][0]["metrics"], "FI's own summary is not changed"


# ---- the run fits the time allowed -------------------------------------------------------------------------------------

SLOW_SIM = VIRTUAL_CLOCK + '''
def run_trial(cell, trial, seed):
    time.sleep(0.05 * cell["n"])
    return {"y": float(cell["n"]) * 2.0 + (seed % 3)}
'''
TOPIC = "Measure how a damped spring settles"


def _draft(grid: dict[str, list[int]], runs: int, **protocol: Any) -> dict[str, Any]:
    draft = copy.deepcopy(HEAT_SINK)
    draft["study_type"] = "measure"
    draft["protocol"] = {"oracles": copy.deepcopy(HEAT_SINK["protocol"]["oracles"]), "grid": grid,
                         "runs_per_setting": runs, **protocol}
    return draft


MARK = "would take longer than the time it is allowed"


class Model:
    """The plan's model: drafts the plan. A request to make the run smaller (MARK) is recorded: FI must make none."""

    def __init__(self, eng: Engine, draft: dict[str, Any]) -> None:
        self.eng, self.draft = eng, draft
        self.asked: list[str] = []
        self.drafted = False
        eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=self.chat)})()

    async def chat(self, messages: list[dict[str, str]], **kw: Any) -> str:
        prompt = messages[-1]["content"]
        if MARK in prompt:
            self.asked.append(prompt)
            raise RuntimeError("FI must not ask the model to make the run smaller")
        if not self.drafted:
            self.drafted = True
            return json.dumps({**self.draft, "plan": EXTRA})
        return _NO_OBJECTIONS


class _Counting(SharedInterpreterExecutor):
    """Counts every call (``calls``) and, apart, the calls that time the experiment (``timings``): every call except FI's
    call of run_trial that sees whether it runs one trial. That call has the run's own limit; on a busy machine a 1 s limit
    can end it before it reports, and an unfinished one is made again on a resume by design (core/trial_runner.py
    settle_aggregate), which is not a timing."""

    def __init__(self) -> None:
        super().__init__(python_version="3.11")
        self.calls = 0
        self.timings = 0

    async def execute(self, cmd, **kw):  # noqa: ANN001, ANN003
        self.calls += 1
        if not (len(cmd) > 1 and str(cmd[1]) == trial_runner.AGGREGATE_HARNESS_PATH.as_posix()):  # the check's own script
            self.timings += 1
        return await super().execute(cmd, **kw)


async def _sizing(tmp_path: Path, *, timeout_s: int, grid: dict[str, list[int]] | None = None,
                  runs: int = 40, sharing: bool = False, source: str = "",
                  **protocol: Any) -> tuple[Engine, Model, Any, _Counting]:
    eng = _plan_engine(tmp_path, [])
    eng.config.execution.timeout_s = timeout_s
    model = Model(eng, _draft(grid or {"n": [1, 2, 4]}, runs, **protocol))
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    code = eng.quest_root / "code"
    code.mkdir(parents=True, exist_ok=True)
    (code / "simulate.py").write_text(source or SLOW_SIM, encoding="utf-8")
    (code / "experiment.py").write_text("print('RESULT_JSON: {}')\n", encoding="utf-8")
    eng.executor = _Counting()  # type: ignore[assignment]

    async def _no_sharing(*_a: Any, **_k: Any) -> None:
        return None  # most tests here cover the sizing and the cut; sharing processes has its own tests (test_settings_per_process.py)

    if not sharing:
        eng._group_settings = _no_sharing  # type: ignore[method-assign]
    state: dict[str, Any] = {"topic": TOPIC, "iteration": 0}
    runner = trial_runner.TrialsRunner(
        eng.executor, quest_root=eng.quest_root, protocol=lambda: eng._protocol_block(state) or {}, deterministic=False,
        simulate=code / "simulate.py", analysis=code / "experiment.py", log=eng._log)
    return eng, model, runner, eng.executor  # type: ignore[return-value]


def _cut(eng: Engine) -> dict[str, Any]:
    """FI's record of a study it runs only up to the time limit (``.fi/run_estimate.json`` ``truncated``)."""
    cut = run_estimate.read_record(eng.quest_root).get("truncated")
    assert isinstance(cut, dict), "the study was not recorded as cut at the time limit"
    return cut


def _log(eng: Engine) -> str:
    return (eng.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_run_that_fits_goes_on_after_one_plain_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=3600)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert model.asked == []
    line = re.search(r"FI estimates the experiment takes about (.+?); the limit is 1 h", _log(eng))
    assert line, _log(eng)
    assert "FI estimates the experiment takes about" in capsys.readouterr().out
    assert not (eng.quest_root / "raw").exists(), "the timed trials are not results"
    record = run_estimate.read_record(eng.quest_root)
    assert record["fits"] is True and record["timed"] == 3 and eng._run_checks_note() == ""
    # A resume with the same simulation and plan does not time it again.
    before = ex.timings
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert ex.timings == before and "timed before" in _log(eng)
    # A changed simulation is timed again.
    (eng.quest_root / "code" / "simulate.py").write_text(SLOW_SIM + "\n# changed\n", encoding="utf-8")
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert ex.timings > before


@pytest.mark.asyncio
async def test_a_run_that_is_too_long_has_its_runs_lowered_by_fi_without_asking_and_then_goes_on(tmp_path: Path) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=8, min_runs_per_setting=8)
    before = copy.deepcopy(plan.load_design(eng.quest_root)[0]["protocol"]["oracles"])
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert model.asked == [], "no request to the plan's model"
    protocol = plan.load_design(eng.quest_root)[0]["protocol"]
    assert protocol["grid"] == {"n": [1, 2, 4]} and 8 <= protocol["runs_per_setting"] < 40, "every setting is kept"
    assert protocol["oracles"] == before
    assert eng._design_after_sizing({"design": {"hypothesis": "h"}})["protocol"]["runs_per_setting"] == protocol["runs_per_setting"]
    log = _log(eng)
    assert "FI made the experiment smaller" in log and "the checks, thresholds and tolerances are unchanged" in log
    assert re.search(r"FI estimates the experiment takes about .+; the limit is 8 seconds", log)
    assert "FI's facts about this run" in eng._run_checks_note()
    assert run_estimate.read_record(eng.quest_root)["fits"] is True
    assert not (eng.quest_root / "raw").exists()


@pytest.mark.asyncio
async def test_a_run_that_cannot_fit_at_the_fewest_runs_stops_plainly_and_a_resume_times_nothing_again(
        tmp_path: Path) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=1)  # the plan states no fewest runs; even the cheapest setting (about 2 s) cannot finish
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and model.asked == []
    text = patch["exec_result"]["too_long"]
    assert re.fullmatch(r"the experiment.s \d+ settings would take about .+, more than the 1 second allowed; FI does not run a smaller study "
                        r"than the plan's settings, and they cannot fit even with the fewest runs per setting the plan allows",
                        text), text
    assert patch["exec_give_up_reason"] == text and patch["result_json"] == {} and patch["exec_result"]["returncode"] == 1
    assert plan.load_design(eng.quest_root)[0]["protocol"]["runs_per_setting"] == 40
    # The repair step does not try to fix a script, the quest goes from the run step straight to the stop (no analysis,
    # no second design), and the stop says it plainly.
    assert await eng._node_execute_reflect({"exec_result": patch["exec_result"],
                                            "exec_give_up_reason": text}) == {}
    assert eng._route_after_execute_reflect({"exec_result": patch["exec_result"], "exec_give_up_reason": text}) == "stuck"
    # The plan was written before anything was timed: its model is asked once, with what FI measured, for a study that
    # fits; asked once already, the stop stands.
    fit = patch["exec_result"]["too_long_fit"]
    assert fit["settings"] == 3 and fit["limit_s"] == 1 and fit["settings_that_fit"] >= 1 and fit["seconds_per_setting"] > 0
    first = eng._no_results_verdict({"exec_result": patch["exec_result"], "result_json": {},
                                     "exec_give_up_reason": text, "iteration": 0})
    assert first is not None and first["redesign"] is True and not first.get("stuck")
    assert f"about {fit['settings_that_fit']} settings fit" in first["fit_request"]
    assert "every check, threshold and tolerance as it is" in first["fit_request"]
    verdict = eng._no_results_verdict({"exec_result": patch["exec_result"], "result_json": {},
                                       "exec_give_up_reason": text, "iteration": 0, "evidence_fit_redesigns": 1})
    assert verdict is not None and verdict["stuck"] is True and verdict["stuck_reason"] == "too_long"
    stuck = await eng._node_stuck_no_findings({"evidence_assessment": {"stuck_reason": "too_long"},
                                               "exec_result": patch["exec_result"]})
    assert "more than the 1 second allowed" in stuck["stuck"]["say"] and "does not run a smaller study" in stuck["stuck"]["say"]
    assert "No paper was written" in stuck["stuck"]["say"]
    assert (eng.quest_root / "needs" / "STUCK.json").is_file() and not (eng.quest_root / "paper.md").exists()
    timings = ex.timings
    again = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert again is not None and again["exec_result"]["too_long"] == text and ex.timings == timings


# a count kept between settings: a number depends on how many ran before it in the same process
STATE_SIM = VIRTUAL_CLOCK + '''
_calls = 0

def run_trial(cell, trial, seed):
    global _calls
    _calls += 1
    time.sleep(0.05 * cell["n"])
    return {"y": float(cell["n"]) * 2.0 + (seed % 3) + _calls}
'''


@pytest.mark.asyncio
async def test_a_study_that_keeps_state_is_refused_sharing_by_the_real_check_and_still_gets_its_runs_lowered(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_estimate, "runs_alone_too_long", lambda *_a, **_k: False)  # the check itself is what is tested
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=8, min_runs_per_setting=8, sharing=True, source=STATE_SIM)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    protocol = plan.load_design(eng.quest_root)[0]["protocol"]
    assert 8 <= protocol["runs_per_setting"] < 40, "the usual lowering still happens"
    assert runner.per_process == 1 and runner.shared_groups is None and runner.group_allowance_s is None
    record = run_estimate.read_record(eng.quest_root)
    assert not record.get("shared_groups") and int(record.get("per_process") or 1) == 1
    assert "differed" in _log(eng) and "FI made the experiment smaller" in _log(eng)


@pytest.mark.asyncio
async def test_a_study_whose_runs_alone_are_far_too_long_is_not_checked_for_sharing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def never(*_a: Any, **_k: Any) -> None:
        raise AssertionError("the check runs every setting and cannot make this study fit")

    monkeypatch.setattr(trial_runner, "measure_grouping", never)
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=8, min_runs_per_setting=8, sharing=True)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "saves only their starts" in _log(eng) and "FI made the experiment smaller" in _log(eng)


@pytest.mark.asyncio
async def test_the_groups_of_a_checked_study_are_kept_in_the_record_and_restored_on_a_resume(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=12, min_runs_per_setting=8, sharing=True)
    # The sharing check times its grouped pass with trial_runner's clock, which is the real wall clock: a process start-up
    # under load would decide whether the study fits. Here each process started costs a fixed 0.1 s on a clock of its own
    # (the simulation's sleeps are virtual), so the check's time is the same on every machine.
    clock = {"now": 0.0}
    monkeypatch.setattr(trial_runner, "time", SimpleNamespace(
        monotonic=lambda: clock["now"], time=time.time, time_ns=time.time_ns, perf_counter=time.perf_counter, sleep=time.sleep))
    started = ex.execute

    async def start(cmd: list[str], **kw: Any) -> Any:
        clock["now"] += 0.1
        return await started(cmd, **kw)

    monkeypatch.setattr(ex, "execute", start)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert runner.per_process > 1 and runner.shared_groups and runner.group_allowance_s, _log(eng)
    assert plan.load_design(eng.quest_root)[0]["protocol"]["runs_per_setting"] == 40, "shared, not lowered"
    record = run_estimate.read_record(eng.quest_root)
    assert record["fits"] is True and record["shared_groups"] == runner.shared_groups
    assert record["per_process"] == runner.per_process and record["group_allowance_s"] == runner.group_allowance_s
    # A resume: a fresh runner is given the kept groups, with nothing timed again.
    kept = (runner.per_process, [list(g) for g in runner.shared_groups], runner.group_allowance_s)
    runner.per_process, runner.shared_groups, runner.group_allowance_s = 1, None, None
    timings = ex.timings
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert ex.timings == timings and "timed before" in _log(eng)
    assert (runner.per_process, runner.shared_groups, runner.group_allowance_s) == kept


@pytest.mark.asyncio
async def test_a_resume_after_the_runs_were_lowered_does_not_lower_them_a_second_time(tmp_path: Path) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=6, min_runs_per_setting=2)
    run_estimate.write_record(eng.quest_root, {"fits": False, "reduced": {"note": "FI lowered the runs per setting"}})
    # still too long after the cut: the cheapest setting fits, so the study runs up to the limit (it is not stopped)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None and model.asked == []
    assert plan.load_design(eng.quest_root)[0]["protocol"]["runs_per_setting"] == 40, "it was not cut again"
    assert _cut(eng)["kind"] == "grid"


@pytest.mark.asyncio
async def test_nothing_is_timed_for_a_later_pass_or_a_cluster_job(tmp_path: Path) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=8)
    # A redesign (iteration 1) cannot be cut but IS timed, so its estimate is said before it runs (a redesign once ran four
    # hours with nothing said); it is never stopped or recorded as sized.
    assert await eng._size_the_run({"iteration": 1}, runner, sys.executable, None) is None and ex.calls > 0
    assert not (eng.fi_dir / "run_estimate.json").exists()
    eng.config.execution.background_jobs = True
    after_redesign = ex.timings
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None and ex.timings == after_redesign
    assert await eng._size_the_run({"iteration": 1}, runner, sys.executable, None) is None and ex.timings == after_redesign


FAILS_AT_END = '''\
import time

def run_trial(cell, trial, seed):
    if cell["n"] == 4:
        raise ValueError("the grid cannot take this size")
    return {"y": float(cell["n"])}
'''
FAILS_TOGETHER = VIRTUAL_CLOCK + '''
def run_cell(cell):
    time.sleep(0.05 * max(cell["a"], cell["b"]))
    if cell["a"] == 8 and cell["b"] == 8:
        raise ValueError("both too large")
    return {"y": float(cell["a"])}
'''


@pytest.mark.asyncio
async def test_a_setting_that_fails_when_timed_goes_to_the_repair_of_the_simulation_naming_it(tmp_path: Path) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=3600)
    (eng.quest_root / "code" / "simulate.py").write_text(FAILS_AT_END, encoding="utf-8")
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and patch["exec_result"]["returncode"] == 1
    assert patch["exec_result"]["failed_script"] == "simulate.py" and "exec_give_up_reason" not in patch
    said = patch["exec_result"]["stderr_tail"]
    assert "at n=4: a trial failed: ValueError: the grid cannot take this size" in said and "expected" not in said.lower()
    assert model.asked == [], "the plan is not asked; the simulation is repaired"
    assert eng._route_after_execute_reflect({"exec_result": patch["exec_result"], "exec_reflect_iter": 0}) == "retry"


@pytest.mark.asyncio
async def test_a_corner_that_fails_is_a_failing_setting_too(tmp_path: Path) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=3600, grid={"a": [1, 2, 8], "b": [1, 2, 8]}, runs=1)
    (eng.quest_root / "code" / "simulate.py").write_text(FAILS_TOGETHER, encoding="utf-8")
    runner.deterministic = True
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None
    assert "at a=8,b=8: a trial failed: ValueError: both too large" in patch["exec_result"]["stderr_tail"]
    assert patch["exec_result"]["failed_script"] == "simulate.py"


# ---- "N of M settings done, about T left" -------------------------------------------------------------------------------

PROGRESS_SIM = '''\
import time

def run_trial(cell, trial, seed):
    time.sleep(0.15)
    return {"y": float(cell["n"])}
'''


@pytest.mark.asyncio
async def test_the_still_running_line_says_how_many_settings_are_done_and_how_long_is_left(tmp_path: Path) -> None:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(PROGRESS_SIM, encoding="utf-8")
    (root / "code" / "experiment.py").write_text("print('RESULT_JSON: {}')\n", encoding="utf-8")
    runner = trial_runner.TrialsRunner(
        SharedInterpreterExecutor(python_version="3.11"), quest_root=root,
        protocol={"grid": {"n": [1, 2, 3, 4]}, "runs_per_setting": 3}, deterministic=False,
        simulate=root / "code" / "simulate.py", analysis=root / "code" / "experiment.py")
    assert runner.progress_text() == "", "nothing to say before the settings are run"
    seen: list[str] = []
    task = asyncio.ensure_future(runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root,
                                                timeout_s=120, env={}))
    while not task.done():
        text = runner.progress_text()
        if text and (not seen or seen[-1] != text):
            seen.append(text)
        await asyncio.sleep(0.05)
    await task
    assert seen and all(re.fullmatch(r"\d of 4 settings done(, about .+ left)?", t) for t in seen), seen
    assert any("about" in t for t in seen), "once a trial has finished, a time left is given"
    assert runner.progress_text() == "", "and nothing once the settings are done"


@pytest.mark.asyncio
async def test_the_heartbeat_puts_that_line_into_the_log(tmp_path: Path) -> None:
    eng = _plan_engine(tmp_path, [])

    async def work() -> int:
        await asyncio.sleep(0.25)
        return 7

    out = await eng._await_with_heartbeat(work(), label="running experiment.py", interval_s=0.05,
                                          progress=lambda: "3 of 96 settings done, about 2 h left")
    assert out == 7
    assert "running experiment.py — still running, 1 second elapsed: 3 of 96 settings done, about 2 h left" in _log(eng)
    # Without a line to add, the heartbeat is the one it always was.
    await eng._await_with_heartbeat(work(), label="running x.py", interval_s=0.05)
    assert re.search(r"running x\.py — still running, \d+s elapsed", _log(eng))


AGGREGATING_SIM = '''\
import random

def run_trial(cell, trial, seed):
    return run_cell(cell)

def run_cell(cell):
    # a mean over many random draws: the numbers change from one call to the next
    return {"y": sum(float(cell["n"]) * random.random() for _ in range(1000)) / 1000}
'''


@pytest.mark.asyncio
async def test_a_run_trial_that_is_a_cell_aggregate_goes_back_to_the_code_not_to_the_plan(tmp_path: Path) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=3600)
    (eng.quest_root / "code" / "simulate.py").write_text(AGGREGATING_SIM, encoding="utf-8")
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and patch["exec_result"]["failed_script"] == "simulate.py"
    assert "run_trial must run ONE trial" in patch["exec_result"]["stderr_tail"]
    # the plan is not asked to shrink the grid and no setting is timed; FI called the code once, and the record of that call
    # (run_cell entered, random numbers drawn in it) settled it
    assert model.asked == [] and ex.calls == 1
    assert "too_long" not in patch["exec_result"]
    assert "run_trial must run ONE trial" in _log(eng)


# The same mean, reached through a name the reading of the code does not follow: only FI's record of a call sees it.
AGGREGATING_BY_LOOKUP = '''import random, types

def run_trial(cell, trial, seed):
    return getattr(types.SimpleNamespace(**globals()), "run_" + "cell")(cell)

def run_cell(cell):
    rng = random.Random(5)
    return {"y": sum(float(cell["n"]) * rng.random() for _ in range(1000)) / 1000}
'''


@pytest.mark.asyncio
async def test_a_run_trial_that_reaches_a_cell_aggregate_by_a_lookup_goes_back_to_the_code(tmp_path: Path) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=3600)
    (eng.quest_root / "code" / "simulate.py").write_text(AGGREGATING_BY_LOOKUP, encoding="utf-8")
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and patch["exec_result"]["failed_script"] == "simulate.py"
    assert "run_trial must run ONE trial" in patch["exec_result"]["stderr_tail"]
    assert model.asked == [] and ex.calls == 1


@pytest.mark.asyncio
async def test_an_honest_run_trial_that_calls_a_method_named_run_cell_is_not_sent_back(tmp_path: Path) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=3600)
    honest = SLOW_SIM.replace("    return {", "    sim_cell = type('S', (), {'run_cell': staticmethod(lambda s: s)})\n"
                                              "    sim_cell.run_cell(seed)\n    return {")
    (eng.quest_root / "code" / "simulate.py").write_text(honest + "\ndef run_cell(cell):\n    return {'y': 1.0}\n",
                                                         encoding="utf-8")
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert ex.calls > 0, "the experiment was timed as usual"


# ---- a smaller run keeps every setting ---------------------------------------------------------------------------

FDR_SIM = '''\
import time

def run_trial(cell, trial, seed):
    time.sleep(0.04)
    return {"y": float(cell["m"]) * 0.001 + (seed % 3)}
'''
FDR_GRID = {"m": [20, 200, 2000], "pi1": [0.0, 0.05, 0.2], "procedure": ["uncorrected", "bonferroni", "Benjamini-Hochberg"]}


async def _fdr_sizing(tmp_path: Path, *, runs: int = 1600, **protocol: Any) -> tuple[Engine, Model, Any]:
    eng, model, runner, _ex = await _sizing(tmp_path, timeout_s=900, grid=FDR_GRID, runs=runs, **protocol)
    (eng.quest_root / "code" / "simulate.py").write_text(FDR_SIM, encoding="utf-8")
    return eng, model, runner


@pytest.mark.asyncio
async def test_a_run_that_cannot_fit_at_the_plans_fewest_runs_runs_the_most_runs_that_fit_marked_unconfirmed(
        tmp_path: Path) -> None:
    # The real numbers: 27 settings x 1600 runs, about 43 minutes (28 in the real run) against 15 minutes allowed, and the
    # plan's fewest runs (its precision) is 1537: no model is asked and no setting is taken out of the plan. The study is not
    # stopped and not cut to some settings: every setting runs with the most runs that fit (at least two), FI's own reduction
    # is recorded below the plan's minimum, and the results that rest on it are marked unconfirmed.
    eng, model, runner = await _fdr_sizing(tmp_path, min_runs_per_setting=1537)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert model.asked == []
    design = plan.load_design(eng.quest_root)[0]
    assert design["protocol"]["grid"] == FDR_GRID and 2 <= design["protocol"]["runs_per_setting"] < 1537
    record = run_estimate.read_record(eng.quest_root)
    reduced = record["reduced"]
    assert reduced["marked_unconfirmed"] and reduced["below_plan_minimum"] and "truncated" not in record and "stopped" not in record
    assert reduced["from"]["runs_per_setting"] == 1600 and reduced["to"]["runs_per_setting"] == design["protocol"]["runs_per_setting"]
    # A resume with the same simulation and plan goes on the same way and times nothing again.
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert plan.load_design(eng.quest_root)[0]["protocol"]["runs_per_setting"] == design["protocol"]["runs_per_setting"]


@pytest.mark.asyncio
async def test_a_study_whose_cheapest_setting_alone_cannot_finish_still_stops(tmp_path: Path) -> None:
    # The known positive: the cheapest setting takes about 2 s (40 runs of 0.05 s) and 1 s is allowed, so running the study
    # up to the limit would not give even one result of it. With 6 s allowed the cheapest fits and the study is cut instead.
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=1)
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and "more than the 1 second allowed" in patch["exec_result"]["too_long"]
    assert "truncated" not in run_estimate.read_record(eng.quest_root)
    eng.config.execution.timeout_s = 6
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert _cut(eng)["settings"] == 3 and _cut(eng)["limit_s"] == 6


@pytest.mark.asyncio
async def test_fi_lowers_the_runs_itself_down_to_the_fewest_the_plan_states_without_asking(tmp_path: Path) -> None:
    eng, model, runner = await _fdr_sizing(tmp_path, min_runs_per_setting=200)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert model.asked == [], "no request to the plan's model"
    design = plan.load_design(eng.quest_root)[0]
    runs = design["protocol"]["runs_per_setting"]
    assert design["protocol"]["grid"] == FDR_GRID and 200 <= runs < 1600
    assert eng._design_after_sizing({"design": {"hypothesis": "h"}})["protocol"]["runs_per_setting"] == runs
    assert f"FI lowered the runs per setting from 1600 to {runs} and kept all 27 setting(s)" in eng._run_checks_note()


_K_GRID = {"k": list(range(27))}
# 27 settings, each 1 s to start its process and 0.02 s per run: at 1600 runs, 27 x 33 = 891 s (1336.5 s with the margin).
_K_PROBES = [run_estimate.Probe(None, None, {"k": 13}, 1.0 + 1600 * 0.02, fixed_s=1.0, per_trial_s=0.02)]


def _fit(protocol: dict[str, Any], limit_s: float, topic: bool = False, deterministic: bool = False) -> Any:
    return run_estimate.fit_runs(_K_GRID, 1600, deterministic, _K_PROBES, protocol, limit_s=limit_s, topic_limit=topic)


def test_the_runs_that_fit_need_a_fewest_the_plan_itself_states() -> None:
    assert _fit({}, 900.0) is None, "FI invents no number of runs"
    fit = _fit({"min_runs_per_setting": 100}, 900.0)
    # The most runs whose estimate with its margin fits: 27 x (1 + 0.02 n) x 1.5 <= 900 -> n = 1061 (the process starts do
    # not shrink with the runs, so this is fewer than 1600 x 900 / 1336.5 = 1077).
    assert fit is not None and fit.runs == 1061 and not fit.below_plan and fit.plan_floor == 100
    assert _fit({"min_runs_per_setting": 1537}, 900.0) is None
    assert _fit({"min_runs_per_setting": 1}, 900.0, deterministic=True) is None


def test_the_topics_own_limit_may_take_the_runs_below_the_plans_minimum_and_says_so() -> None:
    fit = _fit({"min_runs_per_setting": 1000}, 60.0, topic=True)
    # 27 x (1 + 0.02 n) x 1.5 <= 60 -> n = 24, below the plan's 1000: allowed for the topic's limit, and marked.
    assert fit is not None and fit.runs == 24 and fit.below_plan and fit.plan_floor == 1000
    assert _fit({}, 60.0, topic=True).runs == 24, "the topic's limit needs no stated minimum"
    # Even 10 runs per setting do not fit 30 s: the process starts alone are 27 s (40.5 s with the margin).
    assert _fit({"min_runs_per_setting": 1000}, 30.0, topic=True) is None
    # The same limit, not the topic's: never below the plan's minimum.
    assert _fit({"min_runs_per_setting": 1000}, 60.0) is None


def test_a_probe_without_its_parts_follows_the_runs_in_proportion() -> None:
    probe = run_estimate.Probe(None, None, {"k": 1}, 100.0)
    assert probe.at(50, 100).seconds == 50.0
    split = run_estimate.Probe(None, None, {"k": 1}, 21.0, fixed_s=1.0, per_trial_s=0.2)
    assert abs(split.at(50, 100).seconds - 11.0) < 1e-9


def test_the_precision_a_smaller_run_gives_is_stated() -> None:
    plan = {"metrics": [{"id": "hit", "kind": "proportion"}], "precision": {"target_half_width": 0.03, "metric": "hit"}}
    got = run_estimate.expected_precision(plan, 24)
    assert got["metric"] == "hit" and got["half_width"] == 0.2 and got["target"] == 0.03 and "near 0.5" in got["how"]
    mean = {"metrics": [{"id": "y", "kind": "mean"}], "precision": {"target_half_width": 0.1, "metric": "y"}}
    assert run_estimate.expected_precision(mean, 100, {"y": 2.0})["half_width"] == 0.392
    assert run_estimate.expected_precision(mean, 100, {}) is None, "a mean's spread is not known: nothing is claimed"
    assert run_estimate.expected_precision({"metrics": [{"id": "hit", "kind": "proportion"}]}, 100)["target"] is None


# ---- the coarse scan of a search is counted before it is listed ---------------------------------------------------------

_SCAN_BLOCK: dict[str, Any] = {
    "objective": {"quantity": "f", "direction": "minimise", "unit": "J"},
    "design_variables": [{"name": "x", "low": -5.0, "high": 5.0, "kind": "continuous"}],
    "fixed": {f"axis{i}": 0 for i in range(13)}, "baseline": {"values": {"x": 0.0}, "source": "the design in use"},
    "numerical_settings": {"mesh": {"search": 0.5}},
    "evaluation_budget": {"starts": 2, "per_start": 10},
    "grid": {f"axis{i}": list(range(n)) for i, n in enumerate((5, 33, 10, 5, 6, 6, 3, 4, 5, 3, 18, 10, 2))},
}


async def _search_engine(tmp_path: Path, block: dict[str, Any]) -> tuple[Engine, Any]:
    from core import optimise

    eng = _plan_engine(tmp_path, [])
    eng.config.execution.timeout_s = 3600
    code = eng.quest_root / "code"
    code.mkdir(parents=True, exist_ok=True)
    (code / "simulate.py").write_text("def run_cell(cell):\n    return {'f': cell['x'] ** 2}\n", encoding="utf-8")
    (code / "experiment.py").write_text("print('RESULT_JSON: {}')\n", encoding="utf-8")
    eng.executor = _Counting()  # type: ignore[assignment]
    protocol = {"optimisation": block, "thresholds": {}}
    eng._protocol_block = lambda state: protocol  # type: ignore[method-assign]
    runner = optimise.OptimisationRunner(
        eng.executor, quest_root=eng.quest_root, protocol=lambda: protocol, simulate=code / "simulate.py",
        analysis=code / "experiment.py", log=eng._log)
    return eng, runner


def _nothing_is_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("the settings were listed before the run-size check stopped the run")

    monkeypatch.setattr(trial_runner, "cells", boom)
    monkeypatch.setattr("core.optimise_search.grid_cells", boom)


@pytest.mark.asyncio
async def test_a_scan_of_billions_of_settings_stops_before_any_is_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = copy.deepcopy(_SCAN_BLOCK)
    block["evaluation_budget"]["seconds_per_evaluation"] = 20
    eng, runner = await _search_engine(tmp_path, block)
    _nothing_is_listed(monkeypatch)
    started = time.monotonic()
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert time.monotonic() - started < 5
    assert patch is not None and patch["exec_result"]["returncode"] == 1
    text = patch["exec_result"]["too_long"]
    assert re.fullmatch(r"the plan asks for 19,245,600,000 settings .+; FI does not list or run more than 500,000 settings\. "
                        r"Fewer settings or fewer values for each must be planned; FI does not choose which to leave out\.",
                        text), text
    assert eng.executor.calls == 0  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_a_scan_with_no_stated_time_is_timed_on_one_real_evaluation_and_is_cut_at_the_limit_before_listing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": list(range(5)), "axis1": list(range(33)), "axis2": list(range(10)), "axis3": list(range(5))}
    eng, runner = await _search_engine(tmp_path, block)
    eng.config.execution.timeout_s = 1
    # One evaluation costs half a second of the simulation's own clock: 8,250 settings cannot fit in one second, but one does.
    (eng.quest_root / "code" / "simulate.py").write_text(
        VIRTUAL_CLOCK + "\ndef run_cell(cell):\n    time.sleep(0.5)\n    return {'f': cell['x'] ** 2}\n", encoding="utf-8")
    _nothing_is_listed(monkeypatch)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "8,250 settings" in _cut(eng)["detail"] and _cut(eng)["scan"] == 8250
    assert eng.executor.calls >= 1  # type: ignore[attr-defined]
    # Not even one evaluation fits: the stop stays.
    eng.config.execution.timeout_s = 0.2  # type: ignore[assignment]
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and "8,250 settings" in patch["exec_result"]["too_long"]
    assert "truncated" not in run_estimate.read_record(eng.quest_root) and runner.check_reserve_s == 0.0


@pytest.mark.asyncio
async def test_a_small_scan_that_fits_goes_on(tmp_path: Path) -> None:
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["evaluation_budget"]["seconds_per_evaluation"] = 20
    eng, runner = await _search_engine(tmp_path, block)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None


@pytest.mark.asyncio
async def test_a_frozen_protocol_still_gets_the_scan_check_and_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import frozen_protocol

    block = copy.deepcopy(_SCAN_BLOCK)
    block["evaluation_budget"]["seconds_per_evaluation"] = 20
    eng, runner = await _search_engine(tmp_path, block)
    frozen_protocol.freeze(eng.quest_root, {"optimisation": block, "thresholds": {}}, approved_by="engine", source="test")
    assert frozen_protocol.load(eng.quest_root) is not None
    _nothing_is_listed(monkeypatch)
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and "19,245,600,000 settings" in patch["exec_result"]["too_long"]
    eng.config.execution.background_jobs = True
    patch = await eng._size_the_run({"iteration": 1}, runner, sys.executable, None)
    assert patch is not None and "19,245,600,000 settings" in patch["exec_result"]["too_long"]


@pytest.mark.asyncio
async def test_a_tiny_claimed_time_with_a_huge_grid_still_stops_without_listing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = copy.deepcopy(_SCAN_BLOCK)
    block["evaluation_budget"]["seconds_per_evaluation"] = 1e-9
    eng, runner = await _search_engine(tmp_path, block)
    _nothing_is_listed(monkeypatch)
    started = time.monotonic()
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert time.monotonic() - started < 5
    assert patch is not None and "19,245,600,000 settings" in patch["exec_result"]["too_long"]
    assert "FI does not list or run more than" in patch["exec_result"]["too_long"]


_MID_GRID = {"axis0": list(range(5)), "axis1": list(range(33)), "axis2": list(range(10)), "axis3": list(range(5))}


@pytest.mark.asyncio
async def test_a_tiny_claimed_time_is_raised_to_the_measured_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under the ceiling, the plan's claim alone does not decide: one real evaluation of the baseline is timed too."""
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = dict(_MID_GRID)
    block["evaluation_budget"]["seconds_per_evaluation"] = 1e-9
    eng, runner = await _search_engine(tmp_path, block)

    async def slow(*a: Any, **k: Any) -> Any:
        return run_estimate.Probe(None, None, {}, 60.0), ""

    monkeypatch.setattr(run_estimate, "_time_one", slow)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "8,250 settings" in _cut(eng)["detail"]


@pytest.mark.asyncio
async def test_a_scan_evaluation_cut_at_its_allowance_is_timed_again_before_the_study_is_cut_at_the_limit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real scan's one timed evaluation was cut at 60 s, so FI knew only "at least 60 s" while one setting took 98 s: a
    plan sized to the lower bound would not fit either. The one setting is timed again with longer, and the plan is asked
    to fit the time measured."""
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = dict(_MID_GRID)
    eng, runner = await _search_engine(tmp_path, block)
    allowed: list[int] = []

    async def timed(*a: Any, timeout_s: int, **k: Any) -> Any:
        allowed.append(timeout_s)
        if timeout_s <= 60:
            return run_estimate.Probe(None, None, {}, 60.0, at_least=True), ""
        return run_estimate.Probe(None, None, {}, 98.0), ""

    monkeypatch.setattr(run_estimate, "_time_one", timed)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "8,250 settings" in _cut(eng)["detail"]
    assert allowed[:2] == [60, 180]  # a twentieth of the hour allowed
    fit = _cut(eng)["fit"]
    assert fit["seconds_per_setting"] == 98.0 and fit["at_least"] is False and fit["search"] is True
    assert fit["settings_that_fit"] == int(3600 / (1.5 * 98.0))
    # FI's own check of the best design comes after the search and is counted for the plan too.
    assert fit["check"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("claimed", [None, 3.1])
async def test_a_scan_run_several_settings_at_once_is_counted_at_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, claimed: float | None) -> None:
    """A scan whose settings one after another would take far longer than allowed, run 8 at a time (each 1.2 times slower
    beside the others), fits: a real scan was stopped as too long when it was counted one after another. The same when the
    plan claims a little more time per setting than FI timed: its claim was counted one setting after another."""
    block = copy.deepcopy(_SCAN_BLOCK)
    block["evaluation_budget"].pop("seconds_per_evaluation", None)
    if claimed:
        block["evaluation_budget"]["seconds_per_evaluation"] = claimed / int(block.get("runs_per_evaluation") or 1)
    block["grid"] = dict(_MID_GRID)
    eng, runner = await _search_engine(tmp_path, block)
    # 4 h: the scan, then (after the search) every scan setting run again at the best design, each about 1.5 h at once
    eng.config.execution.timeout_s = 14400

    async def timed(*a: Any, **k: Any) -> Any:
        return run_estimate.Probe(None, None, {}, 3.0), ""

    async def slower(*a: Any, at_once: int, **k: Any) -> Any:
        assert at_once == 8
        return 1.2, ""

    monkeypatch.setattr(run_estimate, "_time_one", timed)
    monkeypatch.setattr(run_estimate, "slowdown_at_once", slower)
    # 8,250 settings x 3 s one after another: about 10 h with FI's margin, more than the 4 h allowed.
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "8,250 settings" in _cut(eng)["detail"]
    runner.at_once = 8  # execution.settings_at_once
    # 8 at a time, 1.2 times slower: 8,250 x 3 x 1.2 / 8 = 3,713 s, about 1.5 h with the margin, twice (the scan and the
    # run at the best design): about 3 h.
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "truncated" not in run_estimate.read_record(eng.quest_root), "a study that now fits is not described as cut"
    assert runner.check_reserve_s == 0.0


@pytest.mark.asyncio
async def test_a_search_that_fails_when_timed_is_repaired_with_or_without_the_plans_claim(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = dict(_MID_GRID)
    block["evaluation_budget"]["seconds_per_evaluation"] = 20
    eng, runner = await _search_engine(tmp_path, block)

    async def broken(*a: Any, **k: Any) -> Any:
        return None, "a trial failed: boom"

    monkeypatch.setattr(run_estimate, "_time_one", broken)
    for _claim in (True, False):
        patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
        assert patch is not None and "too_long" not in patch["exec_result"]
        assert "boom" in patch["exec_result"]["stderr_tail"]
        block["evaluation_budget"].pop("seconds_per_evaluation", None)


@pytest.mark.asyncio
async def test_the_scan_probe_gets_the_allowance_of_a_measurement_not_the_whole_limit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": list(range(5)), "axis1": list(range(33))}
    eng, runner = await _search_engine(tmp_path, block)
    seen: list[int] = []

    async def fast(*a: Any, **k: Any) -> Any:
        seen.append(k["timeout_s"])
        return run_estimate.Probe(None, None, {}, 0.01), ""

    monkeypatch.setattr(run_estimate, "_time_one", fast)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert seen and seen[0] < 3600  # max(60, 3 * 3600 / 165) -> 65 s


def test_a_grid_too_large_to_list_ends_the_execute_step_in_the_plain_stop(tmp_path: Path) -> None:
    """The engine turns the listing's own refusal into the quest's stop (no crash, no smaller study)."""
    from core import optimise_search

    eng = _plan_engine(tmp_path, [])
    exc = optimise_search.TooManySettings("the plan asks for 9 settings")
    assert isinstance(exc, ValueError)
    patch = eng._stop_too_long(str(exc))
    assert patch["exec_result"]["too_long"] == "the plan asks for 9 settings" and patch["exec_give_up_reason"]


_TRIALS_CRITERION = {"criteria": [{"name": "se rate", "trials": "x", "direction": "target", "target": 0.5, "tolerance": 0.1},
                                  {"name": "se rate 2", "trials": "y", "direction": "target", "target": 0.5, "tolerance": 0.1}]}


def test_the_topics_cut_never_goes_below_what_the_plans_checks_need_nor_below_ten() -> None:
    # 27 settings: the standard-error criterion needs 32 trials per setting (and 256 in all), so 24 is not allowed
    assert _fit({}, 60.0, topic=True).runs == 24
    assert _fit(_TRIALS_CRITERION, 60.0, topic=True) is None
    assert _fit(_TRIALS_CRITERION, 80.0, topic=True).runs == 48
    assert run_estimate.runs_checks_need(_TRIALS_CRITERION, _K_GRID) == 32
    assert run_estimate.runs_checks_need({}, _K_GRID) == 0
    # a plan whose own minimum is 5: the topic's limit still goes no lower than 10 (7 would fit 47 s)
    assert _fit({"min_runs_per_setting": 5}, 47.0, topic=True) is None
    # FI's own limit keeps the plan's minimum, and what the checks need
    assert _fit({**_TRIALS_CRITERION, "min_runs_per_setting": 5}, 60.0) is None


@pytest.mark.asyncio
async def test_settings_run_at_once_make_a_run_fit_that_one_after_another_would_not(tmp_path: Path) -> None:
    """The estimate uses the same number at once as the run: the settings' work spread over them, each as much slower
    as FI measured on this machine, and never less than the costliest setting."""
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=40, grid={"n": [1, 2, 4], "m": [1, 2, 3, 4]})
    serial_key = eng._sizing_key(runner, {"n": [1, 2, 4], "m": [1, 2, 3, 4]}, 40, 40)
    runner.at_once = 6
    assert eng._sizing_key(runner, {"n": [1, 2, 4], "m": [1, 2, 3, 4]}, 40, 40) == serial_key + "|6"
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    log = _log(eng)
    assert re.search(r"with 6 settings running at the same time, each took [\d.]+ times as long as alone \(timed on a setting that took .+ alone\)", log), log
    line = re.search(r"FI estimates the experiment takes about .+; the limit is 40 seconds \(6 settings run at the same "
                     r"time.*; one after another they would take (.+?), and the run takes at least as long as its "
                     r"costliest setting\)", log)
    assert line, log
    record = run_estimate.read_record(eng.quest_root)
    assert record["fits"] is True and model.asked == []
    assert plan.load_design(eng.quest_root)[0]["protocol"]["runs_per_setting"] == 40, "the runs were not lowered"
    assert runner.cost is not None and runner.cost({"n": 4, "m": 1}) > runner.cost({"n": 1, "m": 1}), \
        "the run starts the costliest settings first"


@pytest.mark.asyncio
async def test_a_kept_speed_up_makes_fi_measure_again_before_it_chooses_how_settings_share_processes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A study over the time allowed was checked for sharing processes on the slow simulation, then a speed-up was kept, and
    the faster simulation was never checked again: it ran one process per setting on timings of the slow one (the slowdown
    at once, the verdict on sharing). After a kept speed-up both are measured again, once."""
    monkeypatch.setattr(run_estimate, "runs_alone_too_long", lambda *_a, **_k: False)  # so the check of sharing is tried
    _every_study_is_long(monkeypatch)
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=8, min_runs_per_setting=8, grid={"n": [1, 2, 4], "m": [1, 2, 3, 4]})
    runner.at_once = 4
    eng._pilot_spent = 0.0
    eng.config.engine.improve_rounds = 1
    calls: list[str] = []
    real_slowdown = eng._slowdown_at_once

    async def sharing(*a: Any, **k: Any) -> None:
        calls.append("sharing")
        return None

    async def slowdown(*a: Any, **k: Any) -> Any:
        calls.append("slowdown")
        return await real_slowdown(*a, **k)

    async def speed_up(*a: Any, **k: Any) -> dict[str, Any]:
        calls.append("speed_up")
        return {"kept": True, "probes": []}

    eng._group_settings = sharing  # type: ignore[method-assign]
    eng._slowdown_at_once = slowdown  # type: ignore[method-assign]
    eng._speed_up = speed_up  # type: ignore[method-assign]
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    after = calls[calls.index("speed_up"):]
    assert "sharing" in after and "slowdown" in after, calls
    assert calls.count("speed_up") == 1, calls


@pytest.mark.asyncio
async def test_the_slowdown_is_measured_on_the_costliest_setting_that_finished_and_fits_the_time_left(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=3600)
    eng._pilot_spent = 0.0
    timed: list[dict[str, Any]] = []

    async def fake(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001, ANN003
        timed.append(cell)
        return 2.5, ""

    monkeypatch.setattr(run_estimate, "slowdown_at_once", fake)
    probes = [run_estimate.Probe(None, None, {"n": 2}, 10.0),
              run_estimate.Probe("n", 0, {"n": 1}, 1.0),
              run_estimate.Probe("n", 2, {"n": 4}, 500.0, at_least=True),  # did not finish
              run_estimate.Probe(run_estimate.CORNER, None, {"n": 3}, 100.0)]  # finished, too long to time again
    factor = await eng._slowdown_at_once(runner, sys.executable, None, probes, 40, {}, None, 4, budget_s=300.0)
    assert factor == 2.5 and timed == [{"n": 2}], "the costliest that finished and can be timed in the time left"
    timed.clear()
    assert await eng._slowdown_at_once(runner, sys.executable, None, probes[2:3], 40, {}, None, 4, 300.0) is None
    assert timed == [] and "no timed setting finished" in _log(eng)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_s, too_long", [(60, False), (20, True)])
async def test_a_lower_bound_is_too_long_only_when_the_run_side_by_side_is(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit_s: int, too_long: bool) -> None:
    """No timed setting finished, so how much settings slow each other could not be measured. The study was then counted one
    setting after another (12 settings of at least 10 s, with the margin 180 s) and called too long for 60 s, though six run at
    the same time and the least it can take is 30 s. Over 20 s it is too long whatever they do to each other."""
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=limit_s, grid={"n": [1, 2, 4], "m": [1, 2, 3, 4]})
    runner.at_once = 6

    async def unfinished(*a: Any, **k: Any) -> Any:
        return [run_estimate.Probe(None, None, {"n": 2, "m": 2}, 10.0, at_least=True)], ""

    async def no_gate(*a: Any, **k: Any) -> None:
        return None

    judged: list[Any] = []

    async def speed(state: Any, runner: Any, python: Any, env: Any, grid: Any, runs: Any, thresholds: Any, inside: Any,
                    est: Any, limit: float, **k: Any) -> None:
        judged.append(run_estimate.known_too_long(est, limit))
        raise asyncio.CancelledError

    monkeypatch.setattr(run_estimate, "measure", unfinished)
    monkeypatch.setattr(eng, "_pilot_gate", no_gate)
    monkeypatch.setattr(eng, "_speed_up_if_long", speed)
    runner.deterministic = True
    with pytest.raises(asyncio.CancelledError):
        await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert judged == [too_long]
    assert "counts them as if they did not slow each other, the least the run can take" in _log(eng)


def test_a_study_too_long_names_what_a_new_value_pays_once_apart_from_each_setting() -> None:
    """A study whose settings share a cache: 7 new materials at 300 s once and 240 settings at 12 s. The settings that fit are
    counted from the time left after what is paid once, and the plan is told which values cost the most."""
    from core.engine import _fit_request
    from core.run_checks import RunChecksMixin

    e = run_estimate.Estimate(seconds=240 * 12.0 + 2100.0, at_least=False, complete=True, cells=240, trials=240,
                              once_s=2100.0, once_axes=["material"])
    fit = RunChecksMixin._what_fits(e, 3600.0)
    assert fit is not None and fit["seconds_per_setting"] == 12.0 and fit["once_s"] == 2100.0
    assert fit["settings_that_fit"] == int((3600.0 / run_estimate.SAFETY - 2100.0) / 12.0)
    text = _fit_request("too long", fit)
    assert "Every new value of material costs extra the first time" in text and "fewer values of material" in text
    plain = RunChecksMixin._what_fits(run_estimate.Estimate(seconds=240 * 12.0, at_least=False, complete=True, cells=240,
                                                            trials=240), 3600.0)
    assert plain is not None and "once_s" not in plain and "first time" not in _fit_request("too long", plain)


def test_a_study_handed_back_as_too_long_names_one_budget_with_what_fi_takes_off_it() -> None:
    """A study handed back named two budgets as allowed: its stop said 9 h 17 min, the sentence handed back said the
    7.85 h left after the check at finer settings, and the margin that cut it again was not said. One budget, the stop's,
    with the margin and the time kept for the check named; the settings that fit are counted as before."""
    from core.commission import too_long_problem
    from core.engine import _fit_request
    from core.run_checks import RunChecksMixin

    e = run_estimate.Estimate(seconds=1632 * 12.57, at_least=False, complete=True, cells=1632, trials=1632)
    fit = RunChecksMixin._what_fits(e, 33420.0, kept_s=5154.0, search=True)
    assert fit is not None and fit["limit_s"] == 33420.0 and fit["kept_s"] == 5154.0
    assert fit["settings_that_fit"] == int(((33420.0 - 5154.0) / run_estimate.SAFETY) / 12.57)
    said = too_long_problem(fit, "")
    assert "fit the 9 h 17 min allowed, with FI's margin of 1.5 times its timing and 1 h 26 min of it kept for FI's "            "check of the best design at finer settings" in said
    assert "7.85" not in said
    ask = _fit_request("too long", {**fit, "check": 22})
    assert "fit the 9 h 17 min allowed with FI's margin, after the 1 h 26 min kept for FI's check" in ask
    assert "(the check is not counted in these settings)" in ask
    over = RunChecksMixin._what_fits(e, 3600.0, kept_s=5400.0, search=True)
    assert over is not None and over["kept_s"] == 5400.0 and over["settings_that_fit"] >= 1  # the real time kept is recorded
    assert f"have at most {fit['settings_that_fit']}." in ask  # the check's time is already off: not its runs again
    plain = RunChecksMixin._what_fits(e, 33420.0, search=True)
    assert plain is not None and "kept_s" not in plain
    assert "kept for FI's check" not in too_long_problem(plain, "")
    assert f"have at most {plain['settings_that_fit'] - 22}." in _fit_request("too long", {**plain, "check": 22})


@pytest.mark.asyncio
async def test_a_search_whose_evaluations_do_not_fit_the_time_left_after_its_scan_is_run_up_to_the_limit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real search claimed 0.3 s per evaluation and planned 20,000 of them; one new design took about 15 s, so the search
    could not have finished a tenth of its budget in the time it shares with its scan. The scan alone fits; the scan and
    the search together do not, and the plan is asked to fit them."""
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["evaluation_budget"] = {"starts": 8, "per_start": 2500, "seconds_per_evaluation": 0.3}
    eng, runner = await _search_engine(tmp_path, block)

    async def fifteen(*a: Any, **k: Any) -> Any:
        return run_estimate.Probe(None, None, {}, 15.0), ""

    monkeypatch.setattr(run_estimate, "_time_one", fifteen)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    cut = _cut(eng)
    assert "the coarse scan's 3 settings and the search's 20,000 evaluations" in cut["detail"], cut["detail"]
    # the baseline and the coarse scan come first, then the search, then FI's check, which keeps the time it needs
    assert cut["scan"] == 3 and cut["evaluations"] == 20000 and cut["check_runs"] == 10 and cut["order"] == "plan"
    assert cut["check_reserve_s"] == 1.5 * 10 * 15.0 and runner.check_reserve_s == 1.5 * 10 * 15.0
    fit = cut["fit"]
    assert fit["search"] is True and fit["settings"] == 20003
    # FI's check of the best design (10 runs, at least 15 s each) takes its share of the time out of the room for settings
    # and so does the run of the 3 scan settings again at the best design (15 s each, with the margin)
    assert fit["settings_that_fit"] == int((3600 - 1.5 * 10 * 15.0 - 1.5 * 3 * 15.0) / (1.5 * 15.0))
    block["evaluation_budget"]["per_start"] = 10  # 80 evaluations: 83 x 15 s = 21 min, 31 min with the margin
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "truncated" not in run_estimate.read_record(eng.quest_root) and runner.check_reserve_s == 0.0


@pytest.mark.asyncio
async def test_a_search_that_asks_for_designs_together_is_counted_at_the_settings_run_at_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real search was stopped as too long because its evaluations were counted one after another, although most of
    them were simplex corners asked for together and run 8 at a time. The search is rehearsed to see which evaluations it
    asks for together: those run ``at_once`` at a time, each as much slower as FI measured; a method that asks for one
    design at a time (a library method) is still counted one after another, and so is every search with one at a time."""
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["design_variables"] = [{"name": f"x{i}", "low": 0.0, "high": 1.0, "kind": "continuous"} for i in range(20)]
    block["baseline"] = {"values": {f"x{i}": 0.5 for i in range(20)}, "source": "the design in use"}
    block["evaluation_budget"] = {"starts": 2, "per_start": 500}
    block["search_method"] = "bounded_local"
    eng, runner = await _search_engine(tmp_path, block)
    eng.config.execution.timeout_s = 5 * 3600
    slowdowns: list[int] = []

    async def fifteen(*a: Any, **k: Any) -> Any:
        return run_estimate.Probe(None, None, {}, 15.0), ""

    async def slower(*a: Any, at_once: int, **k: Any) -> Any:
        slowdowns.append(at_once)
        return 1.2, ""

    monkeypatch.setattr(run_estimate, "_time_one", fifteen)
    monkeypatch.setattr(run_estimate, "slowdown_at_once", slower)
    # One after another: 1,003 x 15 s, about 6.3 h with FI's margin, more than the 5 h allowed.
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "the search's 1,000 evaluations" in _cut(eng)["detail"]
    assert slowdowns == []
    # 8 at a time: the simplexes' corners together, the rest one at a time, about 4 h with the margin.
    runner.at_once = 8
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert slowdowns == [8]
    # The line a person reads counts the search too, not the coarse scan alone (3 settings: about a minute).
    said = (eng.fi_dir / "run.log").read_text(encoding="utf-8")
    line = next(x for x in said.splitlines()[::-1] if "the search's coarse scan" in x)
    # the check of the best design at finer settings is counted too (a lower bound), run 8 at a time like the rest
    assert "and its 1,000 evaluations: FI estimates the experiment takes at least 1 h" in line, line
    assert "(the coarse scan alone: 27 seconds)" in line
    # A library method runs in the quest's own Python one design at a time: counted one after another.
    block["search_method"] = "scipy:minimize"
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "the search's 1,000 evaluations" in _cut(eng)["detail"]


def test_the_search_rehearsal_counts_every_evaluation_and_the_designs_asked_together() -> None:
    from core import optimisation_plan
    from core.run_checks import _search_rounds

    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["design_variables"] = [{"name": f"x{i}", "low": 0.0, "high": 1.0, "kind": "continuous"} for i in range(20)]
    block["baseline"] = {"values": {f"x{i}": 0.5 for i in range(20)}, "source": "the design in use"}
    block["evaluation_budget"] = {"starts": 2, "per_start": 500}
    block["constraints"] = [{"quantity": "g", "limit": "<= 3"}]
    normal, why = optimisation_plan.normalize(block)
    assert normal is not None, why
    alone, batches, together = _search_rounds(normal, 1000, 8)
    assert alone + together == 1000 and together > 0 and batches >= together / 8
    assert _search_rounds(normal, 1000, 1) == (1000, 0, 0)


def test_the_search_rehearsal_stops_at_its_deadline_and_counts_the_rest_as_the_part_it_reached(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A search of many evaluations of a large design took over 3 minutes to rehearse in a live run, unbounded: the
    rehearsal stops at the end of its time, and the evaluations it did not reach wait the way those it reached did (not all one
    at a time)."""
    import time as _time

    from core import optimisation_plan, optimise_search
    from core.run_checks import _search_rounds

    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["design_variables"] = [{"name": f"x{i}", "low": 0.0, "high": 1.0, "kind": "continuous"} for i in range(150)]
    block["baseline"] = {"values": {f"x{i}": 0.5 for i in range(150)}, "source": "the design in use"}
    block["evaluation_budget"] = {"starts": 6, "per_start": 5000}
    block["constraints"] = [{"quantity": "g", "limit": "<= 3"}]
    normal, why = optimisation_plan.normalize(block)
    assert normal is not None, why
    started = _time.monotonic()
    widths = optimise_search.rehearse(normal, batch=True, within_s=0.5)
    assert _time.monotonic() - started < 5.0, "the rehearsal ran past its deadline"
    assert isinstance(widths, optimise_search.PartRehearsed) and widths, "a part was rehearsed"

    monkeypatch.setattr(optimise_search, "rehearse",
                        lambda block, batch, within_s=None: optimise_search.PartRehearsed([8, 8, 1, 1]))
    assert _search_rounds(normal, 1800, 8, within_s=0.0) == (200, 200, 1600)
    for widths, n, at_once in (([1, 2], 4, 2), ([3, 1], 7, 2), ([5], 12, 4), ([1], 9, 2), ([0], 3, 2)):
        monkeypatch.setattr(optimise_search, "rehearse",
                            lambda block, batch, within_s=None, w=widths: optimise_search.PartRehearsed(w))
        alone, batches, together = _search_rounds(normal, n, at_once, within_s=0.0)
        assert alone + together == n, (widths, n, alone, together)
        assert together == 0 or batches >= together / at_once
    monkeypatch.setattr(optimise_search, "rehearse", lambda block, batch, within_s=None: [8, 8, 1, 1])
    assert _search_rounds(normal, 1800, 8) == (1784, 2, 16), "a finished rehearsal counts what it did not spend alone"


@pytest.mark.asyncio
async def test_a_stochastic_search_counts_each_evaluation_once_with_its_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An evaluation of a search with randomness is a whole setting with its runs: 100 evaluations of 20 runs at 30 s a
    setting take 50 min, not 20 times that."""
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["evaluation_budget"] = {"starts": 2, "per_start": 50}
    block["runs_per_evaluation"] = 20
    eng, runner = await _search_engine(tmp_path, block)
    eng.config.execution.timeout_s = 8 * 3600
    (eng.quest_root / "code" / "simulate.py").write_text(
        "def run_trial(cell, trial_id, seed):\n    return {'f': cell['x'] ** 2}\n", encoding="utf-8")

    async def thirty(*a: Any, **k: Any) -> Any:
        return run_estimate.Probe(None, None, {}, 30.0), ""

    monkeypatch.setattr(run_estimate, "_time_one", thirty)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None


# ---- a search too slow to fit is made faster first, as a measurement is -------------------------------------------------


@pytest.mark.asyncio
async def test_a_search_whose_simulation_fails_when_timed_goes_to_the_repair_not_to_the_plans_claim(
        tmp_path: Path) -> None:
    """A live search's every timed setting failed (the simulation returned a list where FI reads numbers), yet FI sized the
    study from the plan's own claim of one second an evaluation ("about 76 seconds"), froze the protocol and started; the
    fault was repaired only later. A setting that fails when timed now goes to the repair of the simulation, as a
    measurement's does, before anything is frozen."""
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["evaluation_budget"] = {"starts": 2, "per_start": 5, "seconds_per_evaluation": 1}
    eng, runner = await _search_engine(tmp_path, block)
    (eng.quest_root / "code" / "simulate.py").write_text(
        "def run_cell(cell):\n    return {'f': float(cell['x']), 'which': [1, 2]}\n", encoding="utf-8")
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and patch["exec_result"]["returncode"] == 1
    assert "too_long" not in patch["exec_result"]
    assert patch["exec_result"]["failed_script"] == "simulate.py"
    assert "which" in patch["exec_result"]["stderr_tail"]
    assert "FI estimates" not in _log(eng)


#: A search's simulation that wastes most of its time: the same wait taken many times over. The cost is a sleep, not CPU work,
#: so it is the same on a fast or a slow machine (a CPU burn timed under the limit on a fast runner and recorded no cut).
_SLOW_SEARCH = (
    "import time\n\n"
    "def run_cell(cell):\n"
    "    x = float(cell['x'])\n"
    "    for _ in range(40):\n"
    "        time.sleep(0.02)\n"
    "    return {'f': x ** 2}\n"
)
_WASTE = "    for _ in range(40):\n        time.sleep(0.02)\n"
_ONCE = "    time.sleep(0.02)\n"
#: Faster, and the same at the scan's one design (x = 0), but not at designs the search tries elsewhere.
_ONLY_AT_THE_BASE = "    time.sleep(0.02)\n    if abs(x) > 1:\n        return {'f': x}\n"


def _speed_reply(find: str, replace: str) -> str:
    return json.dumps({"file": "simulate.py", "find": find, "replace": replace, "why": "the same sum, worked out once"})


def _every_study_is_long(monkeypatch: pytest.MonkeyPatch, seconds: float = 0.0) -> None:
    """The tests' studies take seconds; the speed-up's gate (ten minutes on a real study) is set to ``seconds`` here."""
    from core import improve_speed

    monkeypatch.setattr(improve_speed, "WORTH_SPEEDING_UP_S", seconds)
    # and the price of the step's sample against the study (8% of a real study) never stops it
    monkeypatch.setattr(improve_speed, "MOST_OF_STUDY", math.inf)


async def _slow_search(tmp_path: Path, replies: list[str], monkeypatch: pytest.MonkeyPatch) -> tuple[Engine, Any, AsyncMock]:
    _every_study_is_long(monkeypatch)
    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["evaluation_budget"] = {"starts": 2, "per_start": 50}
    eng, runner = await _search_engine(tmp_path, block)
    eng.config.execution.timeout_s = 25  # far below what the sleeping simulation costs at the search's size, on any machine
    eng.config.engine.improve_rounds = 2
    (eng.quest_root / "code" / "simulate.py").write_text(_SLOW_SEARCH, encoding="utf-8")
    chat = AsyncMock(side_effect=list(replies))
    eng._client = type("Stub", (), {"chat": chat})()
    return eng, runner, chat


@pytest.mark.asyncio
async def test_a_search_too_slow_to_fit_gets_a_faster_simulation_with_the_same_numbers_before_the_plan_is_asked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real search was timed at 12 days for 8 h allowed and went straight to asking the plan for a smaller study: the step
    that makes the simulation faster with the same numbers ran for measurements only. The same simulation is sped up for a
    search, and timed again: here the whole study then fits."""
    eng, runner, chat = await _slow_search(tmp_path, [_speed_reply(_WASTE, _ONCE), "{}"], monkeypatch)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    # the first round is kept; a second is asked only when it can still pay for itself, and saves nothing here
    assert chat.await_count in (1, 2)
    assert _ONCE in (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")
    record = json.loads((eng.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert record["kept"] is True and record["speedup"] > 5 and record["rounds"][0]["outcome"] == "kept"
    # The timing right after the change is of the scan only; the line says so (the whole study is timed again after).
    assert "the search's coarse scan would now take" in _log(eng) and "the study would now take" not in _log(eng)


@pytest.mark.asyncio
async def test_a_search_speed_up_that_changes_a_number_only_away_from_the_scan_is_not_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The scan here computes one design only; a change that keeps its number but alters the ones the search would compute
    elsewhere is caught on the search's own designs, and the plan is then asked to fit, as before."""
    eng, runner, chat = await _slow_search(tmp_path, [_speed_reply(_WASTE, _ONLY_AT_THE_BASE)], monkeypatch)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert "fit" in _cut(eng)
    record = json.loads((eng.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert record["kept"] is False and record["rounds"][0]["outcome"] == "not kept"
    assert "changed" in record["rounds"][0]["reason"]
    assert _WASTE in (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


def _only_the_base_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The time for timing holds only the settings at the base design (x = 0), as on a slow or busy machine: every other
    design of the sample is left out for time, whatever the machine measures. The base settings are taken from all the
    sample's settings, not from those this machine's own timing kept: on a busy CI runner that bound left out the base
    too, the step had nothing to sample, and the test failed on the machine instead of on FI."""
    from core import improve_speed

    real = improve_speed.bounded_sample

    from core import trial_runner

    def squeezed(cells: list[dict[str, Any]], probes: Any, **kw: Any) -> Any:
        base = [c for c in cells if float(c.get("x", 0.0)) == 0.0]
        assert base, cells
        # the cap the timing gives each base setting, or the bound's own floor (60 s) when its timing did not finish
        _kept, timeouts, _why = real(base, probes, **{**kw, "budget_s": 1e9})
        timeouts = {trial_runner.cell_key(c): timeouts.get(trial_runner.cell_key(c), 60) for c in base}
        over = len(cells) - len(base)
        return base, timeouts, f"{over} would not fit in the time left for timing" if over else ""

    monkeypatch.setattr(improve_speed, "bounded_sample", squeezed)
    # and the check on the settings left out has room for all of them on any machine (its budget has a unit test)
    real_left = improve_speed.left_out_settings
    monkeypatch.setattr(improve_speed, "left_out_settings",
                        lambda *a, **kw: real_left(*a, **{**kw, "budget_s": 1e9}))


@pytest.mark.asyncio
async def test_a_speed_up_that_changes_a_number_only_at_settings_left_out_for_time_is_not_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a slow machine the sample left out every design away from the base for time, and a speed-up that changed the
    numbers only there was kept with 'the same numbers'. A kept change is run once more, old and new, on the settings
    left out that FI's timing saw finish, and is undone when a number differs there."""
    _only_the_base_fits(monkeypatch)
    eng, runner, chat = await _slow_search(tmp_path, [_speed_reply(_WASTE, _ONLY_AT_THE_BASE)], monkeypatch)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert (eng.quest_root / ".fi" / "improve_speed.json").is_file(), _log(eng)[-4000:]
    record = json.loads((eng.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert record["kept"] is False
    assert record["left_out_check"]["passed"] is False and "changed" in record["left_out_check"]["why"]
    assert all(r["outcome"] != "kept" for r in record["rounds"]), "no round reads as kept once the change is undone"
    assert _WASTE in (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_speed_up_with_the_same_numbers_at_settings_left_out_for_time_is_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same squeeze with an honest change: the settings left out give the same numbers old and new, and it is kept."""
    _only_the_base_fits(monkeypatch)
    eng, runner, chat = await _slow_search(tmp_path, [_speed_reply(_WASTE, _ONCE), "{}"], monkeypatch)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert (eng.quest_root / ".fi" / "improve_speed.json").is_file(), _log(eng)[-4000:]
    record = json.loads((eng.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert record["kept"] is True and record["left_out_check"]["passed"] is True
    assert record["left_out_check"]["settings"] >= 1
    assert _ONCE in (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_number_that_varies_only_at_settings_left_out_for_time_does_not_undo_an_honest_speed_up(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A number the unchanged code itself does not fix (a clock reading), at the left-out settings only, is not a change:
    the unchanged code is run there again and what differs between its own two runs is left out."""
    _only_the_base_fits(monkeypatch)
    eng, runner, chat = await _slow_search(tmp_path, [_speed_reply(_WASTE, _ONCE), "{}"], monkeypatch)
    noisy = _SLOW_SEARCH.replace("return {'f': x ** 2}",
                                 "return {'f': x ** 2, 'clock': time.perf_counter() if abs(x) > 1 else 0.0}")
    (eng.quest_root / "code" / "simulate.py").write_text(noisy, encoding="utf-8")
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    record = json.loads((eng.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert record["kept"] is True and record["left_out_check"]["passed"] is True


@pytest.mark.asyncio
async def test_a_step_with_no_setting_it_can_sample_says_why_in_its_record(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When no setting of the sample fits the time for timing, the step ends without trying a change, and its record says
    why, as every other way it ends (it said so only in run.log, and a later reader of the record found none)."""
    from core import improve_speed

    eng, runner, chat = await _slow_search(tmp_path, [_speed_reply(_WASTE, _ONCE), "{}"], monkeypatch)
    monkeypatch.setattr(improve_speed, "bounded_sample", lambda cells, probes, **kw: ([], {}, "no setting fits"))
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    record = json.loads((eng.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert record["kept"] is False and record["calls"] == 0 and "no setting fits" in record["stopped"]
    assert chat.await_count == 0


@pytest.mark.asyncio
async def test_a_study_that_fits_is_not_sped_up_when_its_sample_costs_too_much_of_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A study that fit its time allowed spent half its own length sampling before the model was asked, and kept nothing.
    A study that fits is not sped up when the sample, priced from FI's own timings, would cost too much of it:
    no model call, and one line says why."""
    from core import improve_speed

    eng, runner, chat = await _slow_search(tmp_path, [_speed_reply(_WASTE, _ONCE), "{}"], monkeypatch)
    monkeypatch.setattr(improve_speed, "MOST_OF_STUDY", 0.08)
    eng.config.execution.timeout_s = 3600  # the study fits
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert chat.await_count == 0
    assert "The simulation is not sped up: the study fits, and trying a change would take at least" in _log(eng)
    record = json.loads((eng.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert record["calls"] == 0 and record["sample_price_s"] > 0 and "trying a change would take" in record["stopped"]
    assert _WASTE in (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_study_that_does_not_fit_is_sped_up_whatever_its_sample_costs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A faster simulation is the only way a study that does not fit gets in: the price of the sample never stops it."""
    from core import improve_speed

    eng, runner, chat = await _slow_search(tmp_path, [_speed_reply(_WASTE, _ONCE), "{}"], monkeypatch)
    monkeypatch.setattr(improve_speed, "MOST_OF_STUDY", 0.0)
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert chat.await_count >= 1
    assert "trying a change would take at least" not in _log(eng)


_TABLE_SEARCH = (
    "import json\nimport os\nimport time\n\n"
    "def _table(mesh):\n"
    "    time.sleep(0.8)\n"
    "    return 1.0 + mesh\n\n"
    "def run_cell(cell):\n"
    "    return {'f': float(cell['x']) ** 2 + _table(float(cell['mesh']))}\n"
)
_TABLE_WORK = "    time.sleep(0.8)\n    return 1.0 + mesh\n"


def _kept_on_disk(key: str) -> str:
    """The table kept in data/results/cache/ under ``key`` (a Python expression), written whole."""
    return ("    path = os.path.join('data', 'results', 'cache', 'table_' + " + key + " + '.json')\n"
            "    try:\n        with open(path) as f:\n            return json.load(f)\n"
            "    except (OSError, ValueError):\n        pass\n"
            "    time.sleep(0.8)\n    value = 1.0 + mesh\n"
            "    os.makedirs(os.path.dirname(path), exist_ok=True)\n"
            "    with open(path + '.tmp', 'w') as f:\n        json.dump(value, f)\n"
            "    os.replace(path + '.tmp', path)\n    return value\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("key, kept", [("'all'", False), ("repr(mesh)", True)])
async def test_a_value_kept_on_disk_under_a_key_without_a_numerical_setting_is_caught(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, kept: bool) -> None:
    """Each design of a search runs in a process of its own, and the speed-up is told to keep a value that does not depend
    on the design in data/results/cache/. A key that leaves out the numerical setting gives FI's check at finer settings
    the search's value: the sample's design one step coarser reads it and the change is not kept.
    The same table keyed on that setting is kept."""
    eng, runner, chat = await _slow_search(tmp_path, [_speed_reply(_TABLE_WORK, _kept_on_disk(key)), "{}"], monkeypatch)
    (eng.quest_root / "code" / "simulate.py").write_text(_TABLE_SEARCH, encoding="utf-8")
    # time enough for the whole sample (with 25 s the timing's share left one row of it, and nothing could be caught)
    eng.config.execution.timeout_s = 3600
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert "settings are left out" not in _log(eng)
    record = json.loads((eng.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    first = record["rounds"][0]
    assert first["outcome"] == ("kept" if kept else "not kept"), first
    # the model was pointed at the folder: the sample holds the design one step coarser that catches a wrong key
    assert "data/results/cache/" in chat.await_args_list[0].args[0][-1]["content"]
    if not kept:
        assert "changed" in first["reason"] and "mesh=1.0" in first["reason"], first["reason"]


def test_a_search_speed_up_is_held_to_the_baseline_and_designs_spread_over_the_space() -> None:
    from core import run_checks

    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["fixed"] = {**block["fixed"], "axis0": 2}  # the search holds a setting that is not the scan's base (1)
    cells = run_checks._search_sample({"optimisation": block, "thresholds": {}}, block)
    *cells, finer = cells
    xs = [c["x"] for c in cells]
    assert xs[0] == 0.0 and len(cells) == 1 + run_checks.SEARCH_SAMPLE_DESIGNS
    assert len(set(xs)) == len(xs) and min(xs) < -1 and max(xs) > 1
    # each design as the search calls it: at the setting the plan holds for the search, with its numerical setting
    assert all(c["axis0"] == 2 and c["mesh"] == 0.5 for c in cells)
    # last, the baseline one step coarser (the mirror of the check's first finer level, 0.25), so a value kept under a key
    # without the mesh is caught at no more than a design's cost
    assert finer == {**cells[0], "mesh": 1.0}
    bad = {"design_variables": "not a list"}
    assert run_checks._search_sample({"optimisation": bad}, bad) == []


def test_each_numerical_setting_is_made_coarser_alone_so_a_key_without_any_one_of_them_is_caught() -> None:
    """Both settings made coarser in one design: a key holding only one of them still differs there, so a value kept
    without the other was not caught. Each is made coarser in a design of its own; the cache folder is suggested only when
    the sample holds, for every setting, two designs that differ in it alone."""
    from core import run_checks

    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    block["numerical_settings"] = {"mesh": {"search": 0.5}, "steps": {"search": 200, "finer": "larger"}}
    guards = run_checks._search_sample({"optimisation": block, "thresholds": {}}, block)[-2:]
    base = run_checks._search_sample({"optimisation": block, "thresholds": {}}, block)[0]
    assert {(g["mesh"], g["steps"]) for g in guards} == {(1.0, 200), (0.5, 100)}
    assert run_checks._each_setting_alone([base, *guards], ["mesh", "steps"])
    both = {**base, "mesh": 1.0, "steps": 100}
    assert not run_checks._each_setting_alone([base, both], ["mesh", "steps"])
    assert not run_checks._each_setting_alone([base], ["mesh"]) and not run_checks._each_setting_alone([base, both], [])


TWO_TYPED_SIM = TYPED_SIM.replace('"lid_on": 1.0}', '"lid_on": 1.0, "lid_off": 2.0}')


@pytest.mark.asyncio
async def test_a_typed_results_rewrite_that_a_later_try_writes_over_is_kept_on_a_side_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil
    import subprocess

    from core import code_project

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    first = TWO_TYPED_SIM.replace('"lid_on": 1.0', '"lid_on": float(temp < 80.0)')
    second = first.replace('"lid_off": 2.0', '"lid_off": float(temp > 80.0)')
    eng, asked = _typed_engine(tmp_path, monkeypatch, [json.dumps({"code": first}), json.dumps({"code": second})])
    code = eng.quest_root / "code"
    (code / "simulate.py").write_text(TWO_TYPED_SIM, encoding="utf-8")

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=code, capture_output=True, text=True, check=True).stdout

    code_project.record_change(eng.quest_root, "code written")
    head = git("rev-parse", "HEAD")
    assert await eng._results_from_computation({}) is True and len(asked) == 2
    assert (code / "simulate.py").read_text(encoding="utf-8") == second
    assert git("for-each-ref", "--format=%(refname)", "refs/fi/refused/").split() == ["refs/fi/refused/typed-simulate-1"]
    assert git("show", "refs/fi/refused/typed-simulate-1:simulate.py") == first
    assert git("rev-parse", "HEAD") == head
    assert set(git("status", "--porcelain").split()) <= {"M", "simulate.py"}  # the working folder is the newest try only


# ---- a study that compares named alternatives is sized from the alternatives the run will search -------------------------

_ALTERNATIVES_BLOCK: dict[str, Any] = {
    "objective": {"quantity": "f", "direction": "minimise", "unit": "J"},
    "design_variables": [{"name": "x", "low": -5.0, "high": 5.0, "kind": "continuous"}],
    "fixed": {"shape": "cup"}, "baseline": {"values": {"x": 0.0}, "source": "the design in use"},
    "numerical_settings": {"mesh": {"search": 0.5}},
    "evaluation_budget": {"starts": 2, "per_start": 50},
    "grid": {"shape": ["cup", "mug", "bowl"]},
    "search_method": "bounded_local",
}
_IGNORES_THE_SHAPE = "def run_cell(cell):\n    return {'f': cell['x'] ** 2, 'clock': 1.0}\n"
_READS_THE_SHAPE = ("def run_cell(cell):\n    shift = {'cup': 0.0, 'mug': 1.0, 'bowl': 2.0}[cell['shape']]\n"
                    "    return {'f': cell['x'] ** 2 + shift, 'clock': 1.0}\n")


async def _alternatives_engine(tmp_path: Path, simulate: str, monkeypatch: pytest.MonkeyPatch) -> tuple[Engine, Any]:
    block = copy.deepcopy(_ALTERNATIVES_BLOCK)
    eng, runner = await _search_engine(tmp_path, block)
    (eng.quest_root / "code" / "simulate.py").write_text(simulate, encoding="utf-8")

    async def fifteen(*a: Any, **k: Any) -> Any:
        return run_estimate.Probe(None, None, {}, 15.0), ""

    monkeypatch.setattr(run_estimate, "_time_one", fifteen)
    return eng, runner


@pytest.mark.asyncio
async def test_alternatives_that_give_the_first_ones_results_are_not_counted_as_searches(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A live plan compared 84 combinations of two conditions and was stopped as 28 days long, every one of them counted as
    a whole search. The simulation is asked what the run asks (the same designs at every alternative): the three
    alternatives give the same results, so one search and the probes are counted, and the study fits."""
    eng, runner = await _alternatives_engine(tmp_path, _IGNORES_THE_SHAPE, monkeypatch)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    said = (eng.fi_dir / "run.log").read_text(encoding="utf-8")
    assert "the others give the first one's results, so the search is counted for 1 of them, not 3" in said, said
    # the line a person reads counts one search of 100 evaluations and the 16 designs asked at the other alternatives
    assert "the search's coarse scan and its 116 evaluations" in said


@pytest.mark.asyncio
async def test_alternatives_that_differ_are_each_counted_and_the_cut_says_where_the_count_comes_from(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, runner = await _alternatives_engine(tmp_path, _READS_THE_SHAPE, monkeypatch)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    text = _cut(eng)["detail"]
    assert "the search's 316 evaluations (3 alternatives the plan compares, each searched with 100 evaluations" in text, text
    fit = _cut(eng)["fit"]
    assert fit["alternatives"] == 3 and fit["alternatives_searched"] == 3 and fit["per_alternative"] == 100
    assert fit["alternative_conditions"] == ["shape"] and fit["probes"] == 16
    from core.engine import _fit_request

    ask = _fit_request("too long", fit)
    assert "come from 3 alternatives the plan compares" in ask and "each searched one is searched on its own with 100" in ask
    assert "FI does not choose which" in ask


def test_the_request_to_fit_says_how_many_alternatives_are_searched_and_leaves_the_choice_to_the_plan() -> None:
    from core.engine import _fit_request

    fit = {"seconds_per_setting": 3.0, "at_least": False, "settings": 20000, "settings_that_fit": 900, "limit_s": 28800.0,
           "search": True, "alternatives": 19, "alternatives_searched": 4, "per_alternative": 8000, "probes": 144,
           "alternative_conditions": ["axis_a", "axis_b"]}
    text = _fit_request("too long", fit)
    assert ("come from 19 alternatives the plan compares (the names of axis_a, axis_b the study has), 4 of which give "
            "results different from the first one's and are searched: each searched one is searched on its own with 8,000 "
            "evaluations, 32,000 in all, and 144 more evaluations") in text
    plain = _fit_request("too long", {**fit, "alternatives": 0})
    assert "alternatives the plan compares" not in plain


@pytest.mark.asyncio
async def test_a_study_sized_again_that_fits_is_not_cut_to_the_first_settings_of_the_last_sizing(tmp_path: Path) -> None:
    eng, _model, runner, _ex = await _sizing(tmp_path, timeout_s=3600)
    runner.first_cells = 5
    runner.run_id = "stale"
    assert await eng._size_the_run({"topic": TOPIC, "iteration": 0}, runner, sys.executable, None) is None
    assert runner.first_cells is None and runner.run_id == ""


@pytest.mark.asyncio
async def test_the_shared_process_check_runs_with_the_environment_the_run_is_given_so_its_first_run_is_the_runs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=12, runs=3, grid={"n": [10, 20, 30, 40]}, sharing=True)
    clock = {"now": 0.0}
    monkeypatch.setattr(trial_runner, "time", SimpleNamespace(
        monotonic=lambda: clock["now"], time=time.time, time_ns=time.time_ns, perf_counter=time.perf_counter, sleep=time.sleep))
    started = ex.execute

    async def start(cmd: list[str], **kw: Any) -> Any:
        clock["now"] += 0.1
        return await started(cmd, **kw)

    monkeypatch.setattr(ex, "execute", start)
    # The engine's own order: the run's environment is worked out before the size check, which is given it, and the run is
    # given the same one (it adds the replicate's seed and index to the inherited environment).
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, eng._first_run_env(None, record=False)) is None
    assert runner.group_reuse is not None, _log(eng)
    assert "is kept as the study's own results" not in _log(eng), "said only when it is kept, by the run"
    code = eng.quest_root / "code"
    first_run = eng._first_run_env(None)
    assert first_run["FI_REPLICATE_SEED"] == "0" and first_run["FI_REPLICATE_INDEX"] == "0"
    await runner.execute([sys.executable, str(code / "experiment.py")], cwd=eng.quest_root, timeout_s=60, env=first_run)
    text = _log(eng)
    assert "was this very study with the same seeds" in text and "not used as the run" not in text, text


@pytest.mark.asyncio
async def test_a_check_given_another_environment_than_the_runs_is_still_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The comparison stays strict: the check that ran without the replicate keys the run adds is not the run."""
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=12, runs=3, grid={"n": [10, 20, 30, 40]}, sharing=True)
    clock = {"now": 0.0}
    monkeypatch.setattr(trial_runner, "time", SimpleNamespace(
        monotonic=lambda: clock["now"], time=time.time, time_ns=time.time_ns, perf_counter=time.perf_counter, sleep=time.sleep))
    started = ex.execute

    async def start(cmd: list[str], **kw: Any) -> Any:
        clock["now"] += 0.1
        return await started(cmd, **kw)

    monkeypatch.setattr(ex, "execute", start)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    await runner.execute([sys.executable, str(eng.quest_root / "code" / "experiment.py")], cwd=eng.quest_root, timeout_s=60,
                         env=eng._first_run_env(None))
    assert "not used as the run (its env is not the real run's)" in _log(eng)


# ---- every long study is sped up before it is sized, fitting or not; a short one is not ---------------------------------


@pytest.mark.asyncio
async def test_a_measurement_that_fits_but_is_long_is_sped_up_before_it_is_sized_and_a_short_one_is_not(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A study that fit its time but would take hours was never sped up: the step ran only when it did not fit. Now the
    padded whole-study estimate decides (ten minutes on a real study; the gate is set to this test's scale)."""
    calls: list[Any] = []

    async def speed_up(*a: Any, **k: Any) -> dict[str, Any]:
        calls.append(a[8])  # the estimate it was given
        return {"kept": False}

    _every_study_is_long(monkeypatch)
    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=3600)
    eng._speed_up = speed_up  # type: ignore[method-assign]
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert len(calls) == 1 and run_estimate.read_record(eng.quest_root)["fits"] is True
    # under the gate: no speed-up, one line saying why
    _every_study_is_long(monkeypatch, 1e9)
    eng, model, runner, ex = await _sizing(tmp_path / "short", timeout_s=3600)
    eng._speed_up = speed_up  # type: ignore[method-assign]
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert len(calls) == 1
    assert _log(eng).count("so FI does not try to make the simulation faster") == 1


@pytest.mark.asyncio
async def test_a_search_that_fits_but_is_long_is_sped_up_on_its_whole_estimate_and_a_short_one_is_not(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The search path had the same gap: its fitting branch returned before the speed-up. The estimate it is given is the
    whole study's (the scan with the search's evaluations), not the coarse scan alone."""
    calls: list[Any] = []

    async def speed_up(*a: Any, **k: Any) -> dict[str, Any]:
        calls.append((a[8], k.get("extra_cells")))
        return {"kept": False}

    block = copy.deepcopy(_SCAN_BLOCK)
    block["grid"] = {"axis0": [0, 1, 2]}
    _every_study_is_long(monkeypatch)
    eng, runner = await _search_engine(tmp_path, block)
    eng._speed_up = speed_up  # type: ignore[method-assign]
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert len(calls) == 1 and calls[0][1], "the search's own designs are in the sample"
    whole = calls[0][0]
    assert whole.cells > 3, "the estimate given is the scan with the search's evaluations"
    _every_study_is_long(monkeypatch, 1e9)
    eng, runner = await _search_engine(tmp_path / "short", block)
    eng._speed_up = speed_up  # type: ignore[method-assign]
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert len(calls) == 1 and "so FI does not try to make the simulation faster" in _log(eng)


@pytest.mark.asyncio
async def test_a_short_measurement_that_does_not_fit_is_sped_up_before_it_is_cut(tmp_path: Path) -> None:
    """The ten-minute skip is for a study that fits: one that does not fit its time allowed is sped up first, however
    short, and only then cut (the runs lowered). The real ten-minute gate stands here; the study takes seconds."""
    calls: list[str] = []

    async def speed_up(*a: Any, **k: Any) -> dict[str, Any]:
        calls.append("speed_up")
        return {"kept": False}

    eng, model, runner, ex = await _sizing(tmp_path, timeout_s=8, min_runs_per_setting=8)
    eng._speed_up = speed_up  # type: ignore[method-assign]
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert calls == ["speed_up"], "a study over its time is sped up before it is cut"
    assert run_estimate.read_record(eng.quest_root).get("reduced"), "and then cut"
    assert "so FI does not try to make the simulation faster" not in _log(eng)
