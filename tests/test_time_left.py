"""A commission's compute step is handed the time its commission leaves it, and that time covers the whole step: writing
and checking the code, timing the study, speeding it up and the main run (core/run_checks.py ``_time_left_s``). The study is
sized to what is left, a speed-up round that would push a study that fits out of it is not started, and the main run stops
at what is left. Outside a compute step nothing changes: the main run is sized to the whole of ``execution.timeout_s``.
No real model is called."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.config import StepConfig
from core.run_checks import RunChecksMixin
from tests.test_improve_speed import fake_clock  # noqa: F401  # the fixture


def _fake(timeout_s: float, step: str | None, spent_s: float | None) -> Any:
    return SimpleNamespace(
        config=SimpleNamespace(execution=SimpleNamespace(timeout_s=timeout_s),
                               step=SimpleNamespace(name=step) if step else None),
        _run_started_at=(time.time() - spent_s) if spent_s is not None else None)


def test_a_compute_step_counts_what_it_has_spent_and_nothing_else_does() -> None:
    left = RunChecksMixin._time_left_s(_fake(1000.0, "compute", 300.0))  # type: ignore[arg-type]
    assert 695.0 <= left <= 700.0
    assert RunChecksMixin._time_left_s(_fake(1000.0, None, 300.0)) == 1000.0  # type: ignore[arg-type]
    assert RunChecksMixin._time_left_s(_fake(1000.0, "design", 300.0)) == 1000.0  # type: ignore[arg-type]
    assert RunChecksMixin._time_left_s(_fake(1000.0, "compute", None)) == 1000.0  # type: ignore[arg-type]
    assert RunChecksMixin._time_left_s(_fake(1000.0, "compute", 5000.0)) == 0.0  # type: ignore[arg-type]


def test_the_main_run_stops_at_what_is_left_of_a_compute_step_and_at_the_whole_limit_elsewhere() -> None:
    compute = _fake(1000.0, "compute", 300.0)
    compute._time_left_s = lambda: RunChecksMixin._time_left_s(compute)  # type: ignore[arg-type]
    assert 695 <= RunChecksMixin._run_stop_s(compute) <= 700  # type: ignore[arg-type]
    whole = _fake(1000.0, None, 300.0)
    whole._time_left_s = lambda: RunChecksMixin._time_left_s(whole)  # type: ignore[arg-type]
    assert RunChecksMixin._run_stop_s(whole) == 1000  # type: ignore[arg-type]
    late = _fake(1000.0, "compute", 990.0)
    late._time_left_s = lambda: RunChecksMixin._time_left_s(late)  # type: ignore[arg-type]
    assert RunChecksMixin._run_stop_s(late) == 60  # type: ignore[arg-type]  # at least a minute


# ---- the size of the study ------------------------------------------------------------------------------------------------

@pytest.fixture
def _timing(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine import Engine
    from tests import exact_timing

    exact_timing.install(monkeypatch)

    async def off(self: Any, state: Any) -> None:
        return None

    monkeypatch.setattr(Engine, "_read_topic_before_the_prompt", off)


def _in_compute_step(eng: Any, tmp_path: Path, spent_s: float) -> None:
    eng.config.step = StepConfig(name="compute", after=tmp_path / "design_step")
    eng._run_started_at = time.time() - spent_s


@pytest.mark.asyncio
@pytest.mark.parametrize("spent_s", [None, 0.0])
async def test_a_study_that_fits_the_time_left_is_neither_cut_nor_stopped(tmp_path: Path, _timing: None,
                                                                         spent_s: float | None) -> None:
    from core import run_estimate
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=3600, grid={"n": [1, 2, 4], "k": [0, 1]})
    if spent_s is not None:
        _in_compute_step(eng, tmp_path, spent_s)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    record = run_estimate.read_record(eng.quest_root)
    assert record["fits"] is True and "truncated" not in record


@pytest.mark.asyncio
async def test_a_study_that_fits_the_whole_limit_but_not_what_the_compute_step_left_is_not_run_as_if_it_did(
        tmp_path: Path, _timing: None) -> None:
    """The real study: sized against the whole 7 h 28 min after its code and checks had taken an hour, and its speed-up
    rounds another hour. Here the step has spent all but 2 s of its hour, so the same study no longer fits."""
    from core import run_estimate
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=3600, grid={"n": [1, 2, 4], "k": [0, 1]})
    _in_compute_step(eng, tmp_path, 3598.0)
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    record = run_estimate.read_record(eng.quest_root)
    assert patch is not None or "truncated" in record, "the study was run as if it had the whole limit"
    assert record.get("fits") is not True
    assert float(record["limit_s"]) <= 2.0 + 1e-6
    assert "allowed for this step is spent" in (eng.quest_root / ".fi" / "run.log").read_text(
        encoding="utf-8")


@pytest.mark.asyncio
async def test_a_search_is_sized_to_what_the_compute_step_left(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import run_estimate
    from tests.test_cost_wiring import _engine, _size

    eng, runner, block = await _engine(tmp_path, per_start=10)  # a small search: it fits the 1 h limit
    cut, result = await _size(eng, runner, block, monkeypatch)
    assert cut is None and result is None, "the known negative: with the whole hour the search fits"
    _in_compute_step(eng, tmp_path, 3600.0 - 120.0)  # 2 minutes left of the hour
    run_estimate.write_record(eng.quest_root, {})
    cut, result = await _size(eng, runner, block, monkeypatch)
    assert cut is not None or result is not None, "the search was sized to the whole hour"
    if cut is not None:
        assert float(cut["limit_s"]) <= 120.0


# ---- the speed-up rounds ------------------------------------------------------------------------------------------------

async def _rounds(tmp_path: Path, left: list[float]) -> dict[str, Any]:
    """Three speed-up rounds on a study FI estimates at 10,000 s (15,000 s with its margin) in a compute step whose time
    left is ``left`` before each round (the last value repeats)."""
    from tests.test_improve_speed import FAST, LOOP, _edit, _engine, _Model

    engine = _engine(tmp_path, rounds=3)
    engine.config.execution = engine.config.execution.model_copy(update={"timeout_s": 10_000_000})
    engine._client = _Model([_edit(LOOP, FAST), _edit("this text is not in the file", "x")])
    asked = list(left)
    engine._time_left_s = lambda: asked.pop(0) if len(asked) > 1 else asked[0]  # type: ignore[method-assign]
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=False)
    return await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"s": [1, 2, 3]}, 50, {}, {},
                                  SimpleNamespace(seconds=10_000.0), 100_000.0)


@pytest.mark.asyncio
async def test_a_round_that_would_push_a_study_that_fits_out_of_the_time_left_is_not_started(fake_clock: None,
                                                                                             tmp_path: Path) -> None:
    out = await _rounds(tmp_path, [15_000.05])
    assert out["rounds"] == [] and out["calls"] == 0
    assert "would then not fit" in out["stopped"] and "left of the time allowed" in out["stopped"]


@pytest.mark.asyncio
async def test_the_rounds_stop_once_the_time_left_has_no_room_for_another(fake_clock: None, tmp_path: Path) -> None:
    out = await _rounds(tmp_path, [9_000_000.0, 7_500.05])
    assert len(out["rounds"]) == 1 and out["rounds"][0]["outcome"] == "kept"
    assert "would then not fit" in out["stopped"]


@pytest.mark.asyncio
async def test_with_room_or_with_a_study_that_does_not_fit_the_rounds_go_on(fake_clock: None, tmp_path: Path) -> None:
    roomy = await _rounds(tmp_path / "a", [9_000_000.0])
    assert roomy["calls"] == 3 and roomy["stopped"] == "all 3 round(s) of engine.improve_rounds were used"
    # A study that does not fit what is left: a faster simulation is its only way in, so the rounds are tried.
    short = await _rounds(tmp_path / "b", [10_000.0])
    assert short["calls"] == 3 and short["stopped"] == "all 3 round(s) of engine.improve_rounds were used"
