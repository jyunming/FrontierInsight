"""A finished run is sent back for a repair only when the repair, FI's checks after it and the run again fit in the time
left (core/engine_run.py ``_repair_would_not_fit``, used by core/result_checks.py and the declared-bound path). The repair's
seconds are the coding agent's own record (core/agent_build.py ``repair_cycle_s``). Neutral toy records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import agent_build
from core.execution import ExecutionResult
from tests.test_degenerate_results import _engine, _run

RAN_S = 196.5


def _record(eng: Any, rounds: list[dict[str, Any]]) -> None:
    path = eng.quest_root / ".fi" / "agent_coder.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rounds": rounds}), encoding="utf-8")


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left_s: float, rounds: list[dict[str, Any]] | None,
           deadline: bool = True) -> Any:
    eng = _engine(tmp_path, monkeypatch)
    eng.config.execution.timeout_s = 4 * 3600
    eng._time_left_s = lambda: min(left_s, 4 * 3600.0)  # type: ignore[method-assign]
    eng._time_room_s = lambda: left_s if deadline else None  # type: ignore[method-assign]  # a commission's clock, or none
    if rounds is not None:
        _record(eng, rounds)
    return eng


def _finished() -> ExecutionResult:
    run = _run()
    return ExecutionResult(0, run.stdout, "", RAN_S, False)


REPAIR_ROUNDS = [{"n": 1, "kind": "write", "status": "done", "duration_s": 750.0, "checks_s": 300.0},
                 {"n": 2, "kind": "fix", "status": "done", "duration_s": 150.0, "checks_s": 40.0}]


@pytest.mark.asyncio
async def test_a_finished_run_is_kept_when_a_repair_and_a_rerun_do_not_fit_in_the_time_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 215 s left; the run took 196.5 s (so the run alone would fit); the last repair took 150 s and its checks 40 s
    eng = _setup(tmp_path, monkeypatch, 215.0, REPAIR_ROUNDS)
    result, script = await eng._results_match_run({"iteration": 0}, _finished(), None, True)
    assert result.returncode == 0 and script is None  # not sent back
    record = json.loads((eng.quest_root / "needs" / "RESULT_CHECK.json").read_text(encoding="utf-8"))
    assert record["removed_quantities"] == ["level"]  # the flagged part is left out and said


@pytest.mark.asyncio
async def test_a_finished_run_is_still_sent_back_with_time_to_repair_and_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a deadline binds (3 h left of a 4 h limit) and the cycle (about 387 s) fits in it
    eng = _setup(tmp_path, monkeypatch, 3 * 3600.0, REPAIR_ROUNDS)
    no_fit, need_s, _ = eng._repair_would_not_fit(RAN_S)
    assert no_fit is False and need_s == RAN_S + 190.0
    result, script = await eng._results_match_run({"iteration": 0}, _finished(), None, True)
    assert result.returncode == 1 and script == "simulate.py"


@pytest.mark.asyncio
async def test_with_no_deadline_a_finished_run_is_sent_back_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # no clock but the run's own limit: the repair is not counted, even with little time left over the run itself
    eng = _setup(tmp_path, monkeypatch, 215.0, REPAIR_ROUNDS, deadline=False)
    assert eng._repair_would_not_fit(RAN_S)[0] is False
    result, script = await eng._results_match_run({"iteration": 0}, _finished(), None, True)
    assert result.returncode == 1 and script == "simulate.py"


@pytest.mark.asyncio
async def test_a_quest_with_no_recorded_round_counts_the_run_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch, 215.0, None)
    assert eng._repair_would_not_fit(RAN_S)[0] is False  # 196.5 s fit in 215 s: sent back, as today
    eng = _setup(tmp_path / "short", monkeypatch, 150.0, None)
    assert eng._repair_would_not_fit(RAN_S)[0] is True


def test_the_declared_bound_path_counts_the_repair_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch, 215.0, REPAIR_ROUNDS)
    state = {"exec_result": {"returncode": 0, "duration_s": RAN_S}, "result_json": {"a": 1}}
    assert eng._no_time_to_run_again(state) is True  # the run alone (196.5 s) would fit in 215 s; the repair does not
    ample = _setup(tmp_path / "ample", monkeypatch, 3 * 3600.0, REPAIR_ROUNDS)
    assert ample._no_time_to_run_again(state) is False


def test_the_repair_cycle_is_the_latest_repair_round_with_its_checks_else_the_first_round(tmp_path: Path) -> None:
    root = tmp_path
    assert agent_build.repair_cycle_s(root) == 0.0
    path = root / ".fi" / "agent_coder.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"rounds": [REPAIR_ROUNDS[0]]}), encoding="utf-8")
    assert agent_build.repair_cycle_s(root) == 1050.0  # no repair yet: the round that wrote the code
    path.write_text(json.dumps({"rounds": REPAIR_ROUNDS}), encoding="utf-8")
    assert agent_build.repair_cycle_s(root) == 190.0
    newest = [{"n": 3, "kind": "fix", "status": "done", "duration_s": 60.0}]  # not judged yet: the one judged stands
    path.write_text(json.dumps({"rounds": [*REPAIR_ROUNDS, *newest]}), encoding="utf-8")
    assert agent_build.repair_cycle_s(root) == 190.0


def test_a_round_is_judged_with_the_seconds_its_checks_took(tmp_path: Path) -> None:
    import time

    path = tmp_path / ".fi" / "agent_coder.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"rounds": [{"n": 1, "kind": "fix", "status": "done", "duration_s": 5.0,
                                            "ended_at": time.time() - 42.0}]}), encoding="utf-8")
    agent_build.note_judgement(tmp_path, claimed="", found=[], passed=False, after_freeze=True)  # right after the round
    assert "checks_s" not in json.loads(path.read_text(encoding="utf-8"))["rounds"][0]
    agent_build.note_judgement(tmp_path, claimed="", found=[], passed=True, checks_done=True)  # after all FI's checks
    first = json.loads(path.read_text(encoding="utf-8"))["rounds"][0]["checks_s"]
    agent_build.note_judgement(tmp_path, claimed="", found=[], passed=True, checks_done=True)  # a later one keeps it
    assert json.loads(path.read_text(encoding="utf-8"))["rounds"][0]["checks_s"] == first
    assert 42.0 <= first < 60.0


def test_a_repair_round_that_was_stopped_at_its_limit_still_counts(tmp_path: Path) -> None:
    path = tmp_path / ".fi" / "agent_coder.json"
    path.parent.mkdir(parents=True)
    rows = [REPAIR_ROUNDS[0], {"n": 2, "kind": "fix", "status": "timed_out", "duration_s": 1200.0}]
    path.write_text(json.dumps({"rounds": rows}), encoding="utf-8")
    assert agent_build.repair_cycle_s(tmp_path) == 1200.0
