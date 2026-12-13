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
from core.run_checks import WRITING_RESERVE_S, RunChecksMixin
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
    assert 9 <= RunChecksMixin._run_stop_s(late) <= 10  # type: ignore[arg-type]  # never more than is left
    gone = _fake(1000.0, "compute", 5000.0)
    gone._time_left_s = lambda: RunChecksMixin._time_left_s(gone)  # type: ignore[arg-type]
    assert RunChecksMixin._run_stop_s(gone) == 1  # type: ignore[arg-type]


def test_the_next_round_is_at_least_its_sample_runs_and_only_a_study_that_fits_is_held_back() -> None:
    from core import improve_speed as sp

    assert sp.next_round_s(0.0, 10.0) == (1 + 2 * sp.CONFIRM_PAIRS) * 10.0
    assert sp.next_round_s(600.0, 10.0) == 600.0
    assert sp.round_leaves_no_room(100.0, 10.0, 105.0)
    assert not sp.round_leaves_no_room(100.0, 10.0, 120.0)
    assert not sp.round_leaves_no_room(100.0, 10.0, 90.0)  # does not fit, and the round costs under a third of the time
    # a study that does not fit: a round costing more than a third of the time left does not start (a stored study's
    # second round: 1670 s with 4185 s left, the study 4 days long; its first round, timed at 9 runs of a 74 s sample, did)
    assert sp.round_leaves_no_room(395719.0, 1670.0, 4185.0)
    assert not sp.round_leaves_no_room(395719.0, 9 * 74.0, 5855.0)
    assert sp.round_leaves_no_room(100.0, 30.0, 90.0)  # exactly a third is not under a third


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
async def test_a_fit_recorded_earlier_in_the_step_is_decided_again_when_less_is_left(tmp_path: Path,
                                                                                      _timing: None) -> None:
    from core import run_estimate
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=3600, grid={"n": [1, 2, 4], "k": [0, 1]})
    _in_compute_step(eng, tmp_path, 0.0)
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert run_estimate.read_record(eng.quest_root)["fits"] is True
    eng._run_started_at = time.time() - 3598.0  # the same study, with 2 s of the step left
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert run_estimate.read_record(eng.quest_root).get("fits") is not True, "the earlier fit was taken as it stood"


@pytest.mark.asyncio
async def test_the_fit_is_decided_on_what_is_left_after_a_speed_up_that_was_not_kept(tmp_path: Path,
                                                                                     _timing: None) -> None:
    from core import run_estimate
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=3600, grid={"n": [1, 2, 4], "k": [0, 1]})
    _in_compute_step(eng, tmp_path, 0.0)

    async def rounds_that_took_the_hour(*_a: Any, **_k: Any) -> dict[str, Any]:
        eng._run_started_at -= 3598.0  # the rounds spent all but 2 s of the step
        return {"kept": False}

    eng._speed_up_if_long = rounds_that_took_the_hour  # type: ignore[method-assign]
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert run_estimate.read_record(eng.quest_root).get("fits") is not True, "the fit was decided on the time before"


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


@pytest.mark.asyncio
async def test_a_search_whose_speed_up_rounds_spent_the_step_s_time_is_not_run_as_if_it_fitted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_cost_wiring import _engine, _size

    eng, runner, block = await _engine(tmp_path, per_start=10)
    _in_compute_step(eng, tmp_path, 0.0)
    asked: list[bool] = []

    async def rounds_that_took_the_hour(*_a: Any, **_k: Any) -> dict[str, Any]:
        asked.append(True)
        eng._run_started_at -= 3600.0 - 60.0  # the rounds left a minute of the hour
        return {"kept": False}

    eng._speed_up_if_long = rounds_that_took_the_hour  # type: ignore[method-assign]
    _cut, result = await _size(eng, runner, block, monkeypatch)
    assert asked, "the speed-up was not tried, so this test shows nothing"
    assert result is not None and "left of the time allowed after the timing and the speed-up" in str(result)


def _commissioned(timeout_s: float, step: str | None, spent_s: float | None, *, hours: Any, study_spent_s: float | None,
                  commission: Any = "commission.yaml") -> Any:
    """A fake engine of a commissioned study: the chain's first step started ``study_spent_s`` ago (``None``: no start
    in the traces)."""
    from datetime import datetime, timezone

    eng = _fake(timeout_s, step, spent_s)
    eng.config.commission = commission
    eng._commission_data = lambda: {"limits": {"hours": hours, "model_calls": 100}}
    events = [] if study_spent_s is None else [
        {"kind": "quest_started", "ts": datetime.fromtimestamp(time.time() - study_spent_s, timezone.utc).isoformat()},
        {"kind": "quest_started", "ts": datetime.fromtimestamp(time.time() - 60.0, timezone.utc).isoformat()}]
    eng._chain_events = lambda: events
    return eng


def test_a_commission_s_hours_cover_the_whole_study_and_keep_time_for_the_analysis_and_the_paper() -> None:
    """The 1 h chain of 2026-12-05: the design took 13.5 min, the compute step was handed the rest of the hour, the search
    ran to it, and the analysis and the paper came after the hour. Now the run is held to the hour less the writing."""
    from core.run_checks import WRITING_RESERVE_S

    # The compute step was handed 2674 s (the hour less the design) and has spent 1000 s; the study began 1810 s ago.
    eng = _commissioned(2674.0, "compute", 1000.0, hours=1, study_spent_s=1810.0)
    left = RunChecksMixin._time_left_s(eng)  # type: ignore[arg-type]
    assert 3600.0 - 1810.0 - WRITING_RESERVE_S - 5.0 <= left <= 3600.0 - 1810.0 - WRITING_RESERVE_S + 0.01  # a trace's
    # time is kept to the microsecond
    # the step's own limit still bounds it when it is the smaller (a caller handing a shorter time)
    tight = _commissioned(1200.0, "compute", 1000.0, hours=1, study_spent_s=1810.0)
    assert 195.0 <= RunChecksMixin._time_left_s(tight) <= 200.0  # type: ignore[arg-type]
    # the whole study run at once is held to the hour too
    whole = _commissioned(3600.0, None, 1810.0, hours=1, study_spent_s=1810.0)
    assert RunChecksMixin._time_left_s(whole) <= 3600.0 - 1810.0 - WRITING_RESERVE_S + 0.01  # type: ignore[arg-type]
    # the hour spent: nothing is left for the run, never a negative time
    gone = _commissioned(2674.0, "compute", 100.0, hours=1, study_spent_s=3500.0)
    assert RunChecksMixin._time_left_s(gone) == 0.0  # type: ignore[arg-type]


def test_without_a_commission_s_hours_or_a_recorded_start_the_limit_is_as_before() -> None:
    no_commission = _commissioned(1000.0, "compute", 300.0, hours=1, study_spent_s=3500.0, commission=None)
    assert 695.0 <= RunChecksMixin._time_left_s(no_commission) <= 700.0  # type: ignore[arg-type]
    no_start = _commissioned(1000.0, "compute", 300.0, hours=1, study_spent_s=None)
    assert 695.0 <= RunChecksMixin._time_left_s(no_start) <= 700.0  # type: ignore[arg-type]
    bad_hours = _commissioned(1000.0, "compute", 300.0, hours="soon", study_spent_s=3500.0)
    assert 695.0 <= RunChecksMixin._time_left_s(bad_hours) <= 700.0  # type: ignore[arg-type]
    # the steps after the run are never cut by it (their work is what the reserve is kept for)
    for later in ("design", "analysis", "paper"):
        eng = _commissioned(1000.0, later, 300.0, hours=1, study_spent_s=3500.0)
        assert RunChecksMixin._time_left_s(eng) == 1000.0  # type: ignore[arg-type]


def test_the_log_names_the_commission_only_when_its_hours_are_the_limit_that_binds(caplog: pytest.LogCaptureFixture) -> None:
    """The sizing line says the commission's time set the study only when it did; when the step's own time is the smaller,
    the line says the step's time is spent."""
    import logging

    def said(eng: Any) -> str:
        eng._log = logging.getLogger("fi.test_time_left")
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="fi.test_time_left"):
            RunChecksMixin._say_time_left(eng, RunChecksMixin._time_left_s(eng))  # type: ignore[arg-type]
        return caplog.text

    # the step's own time binds: 200 s left of it, while the hour still has about 1190 s for the run
    assert "allowed for this step is spent" in said(_commissioned(1200.0, "compute", 1000.0, hours=1, study_spent_s=1810.0))
    # the commission's hours bind
    assert "left of the commission's time" in said(_commissioned(2674.0, "compute", 1000.0, hours=1, study_spent_s=1810.0))


@pytest.mark.parametrize("study_left_s, expected", [(None, 900.0), (3600.0, 900.0), (480.0 + 300.0, 300.0), (500.0, None)])
async def test_the_paper_s_clean_try_of_the_code_gets_only_what_the_commission_s_hours_leave(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, study_left_s: float | None, expected: float | None) -> None:
    """The clean try of code/ at the start of the paper ran to its 15 min cap on two of five commissioned chains; within a
    commission's hours it gets only what is left beyond the paper's own work, and none when less than a minute is."""
    import logging

    from core import code_project
    from core.engine_write import WriteStageMixin

    asked: list[float] = []
    monkeypatch.setattr(code_project, "code_digest", lambda root: "d1")
    monkeypatch.setattr(code_project, "verify", lambda root, run_timeout_s: asked.append(run_timeout_s) or {"ok": True,
                                                                                                         "says": "ran"})
    eng = SimpleNamespace(
        config=SimpleNamespace(execution=SimpleNamespace(sandbox="venv", background_jobs=False, clean_check_timeout_s=900,
                                                         timeout_s=40000)),
        quest_root=tmp_path, fi_dir=tmp_path / ".fi", _progress=lambda text: None, _log=logging.getLogger("t"),
        _code_runs=None, _study_left_s=lambda: study_left_s)
    await WriteStageMixin._check_code_project(eng)  # type: ignore[arg-type]
    assert asked == ([] if expected is None else [pytest.approx(expected)])


def test_time_spent_now_counts_against_the_run_only_where_the_run_is_sized_to_what_is_left() -> None:
    """``_run_time_counted``: in a compute step (or under a commission's hours that bind) what FI spends before the run
    is taken from it; elsewhere the run gets its whole ``execution.timeout_s`` whatever came before."""
    for step, spent, counted in (("compute", 300.0, True), (None, 300.0, False), ("design", 300.0, False)):
        eng = _fake(1000.0, step, spent)
        eng._time_left_s = lambda eng=eng: RunChecksMixin._time_left_s(eng)  # type: ignore[arg-type]
        assert RunChecksMixin._run_time_counted(eng) is counted, step  # type: ignore[arg-type]
    hours = _fake(1000.0, None, 300.0)
    hours._time_left_s = lambda: 400.0  # the commission's hours bind
    assert RunChecksMixin._run_time_counted(hours) is True  # type: ignore[arg-type]


@pytest.mark.parametrize("study_left_s, expected", [
    (700.0 + WRITING_RESERVE_S, True),    # 700 s left after the writing reserve: the referee's 300 s would leave the run 400 s
    (10800.0, False),        # 3 h left: ample slack, the run keeps its whole time
    (None, False),             # no commission clock and no step limit: no deadline at all
])
def test_time_a_referee_could_take_counts_when_it_would_make_the_deadline_bind(
        monkeypatch: pytest.MonkeyPatch, study_left_s: float | None, expected: bool) -> None:
    """A study with 700 s left for its run (``execution.timeout_s`` 600) is not yet short of time, so the run's own
    deadline does not bind now; a referee that may take up to its bound (300 s) would leave only 400 s, so its time is
    counted. Without that spend (or with room to spare, or no deadline) the old rule holds."""
    monkeypatch.setattr(RunChecksMixin, "_study_left_s", lambda self: study_left_s)
    eng = _fake(600.0, None, None)
    eng._time_left_s = lambda: RunChecksMixin._time_left_s(eng)  # type: ignore[arg-type]
    assert RunChecksMixin._run_time_counted(eng, 300.0) is expected  # type: ignore[arg-type]
    assert RunChecksMixin._run_time_counted(eng) is False  # nothing spent, nothing binds now  # type: ignore[arg-type]
