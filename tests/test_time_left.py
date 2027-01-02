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
    # A study that does not fit what is left by less than half again (1.25 times here): the rounds are tried, each only
    # while it costs under a third of the time left. One that needs 1.5 times or more gets none (the gate's test below).
    short = await _rounds(tmp_path / "b", [12_000.0])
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
    eng.quest_root = Path("no such folder")  # no earlier trace can be read there: the time since the first start counts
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


def test_the_wait_between_two_steps_does_not_use_the_commission_s_hours(monkeypatch: pytest.MonkeyPatch) -> None:
    """A design step that took 900 s, then a compute step started eleven hours later that has run for 1000 s so far."""
    from datetime import datetime, timezone

    from core import rerun_from

    eng = _commissioned(90000.0, "compute", 1000.0, hours=12, study_spent_s=None)
    now = time.time()

    def event(kind: str, ago_s: float, **more: Any) -> dict[str, Any]:
        return {"kind": kind, "ts": datetime.fromtimestamp(now - ago_s, timezone.utc).isoformat(), **more}

    design = {"_trace": ".fi/earlier/design/audit.jsonl"}
    events = [event("quest_started", 41500.0, **design), event("step_receipt", 40600.0, **design),
              event("quest_started", 1000.0), event("node_completed", 500.0)]
    renamed = [*events[:2], event("title_changed", 2000.0, **design), *events[2:]]  # long after the step ended
    unread: list[str] = []
    monkeypatch.setattr(rerun_from, "unread_steps", lambda root, step: unread)
    for given in (events, renamed):
        eng._chain_events = lambda given=given: given
        left = RunChecksMixin._study_left_s(eng)  # type: ignore[arg-type]
        assert left is not None and 12 * 3600.0 - 1900.0 - 5.0 <= left <= 12 * 3600.0 - 1900.0 + 0.01
    # a trace that cannot be read gives no event: the start in the name of its folder counts, so its hours are not taken
    # as unused
    unread.append("design")
    eng._chain_events = lambda: events[2:]
    eng.config.step.after = f"D:/runs/{int(now - 41500.0)}-a-study-1a2b3c"
    left = RunChecksMixin._study_left_s(eng)  # type: ignore[arg-type]
    assert left is not None and 12 * 3600.0 - 41501.0 - 5.0 <= left <= 12 * 3600.0 - 41500.0 + 1.01


def test_the_time_no_process_ran_the_study_does_not_use_the_commission_s_hours(monkeypatch: pytest.MonkeyPatch) -> None:
    """A study stopped from outside and gone on with three hours later: its run had one second left, so its last script was
    cut off and it ended with no result. Each start says how long no process ran it before."""
    from datetime import datetime, timezone

    from core import rerun_from

    now = time.time()
    unread: list[str] = []
    monkeypatch.setattr(rerun_from, "unread_steps", lambda root, step: unread)
    eng = _commissioned(90000.0, "compute", 100.0, hours=12, study_spent_s=None)
    eng.config.step.after = ""

    def event(kind: str, ago_s: float, **more: Any) -> dict[str, Any]:
        return {"kind": kind, "ts": datetime.fromtimestamp(now - ago_s, timezone.utc).isoformat(), **more}

    def used(*events: dict[str, Any]) -> float:
        eng._chain_events = lambda: list(events)
        left = RunChecksMixin._study_left_s(eng)  # type: ignore[arg-type]
        assert left is not None
        return 12 * 3600.0 - left

    design = {"_trace": ".fi/earlier/design/audit.jsonl"}
    # this step: 20000 s since its first start, stopped twice; a stop before the first start in the trace is not in them
    own = [event("quest_started", 20000.0, stopped_s=7000.0), event("quest_started", 14000.0, stopped_s=1000.0),
           event("quest_started", 100.0, stopped_s=10000.0)]
    assert used(*own) == pytest.approx(9000.0, abs=5.0)
    # the step before it was stopped too: 18000 s from its start to its receipt, 14400 of them stopped
    earlier = [event("quest_started", 60000.0, stopped_s=0.0, **design),
               event("quest_started", 43800.0, stopped_s=14400.0, **design), event("step_receipt", 42000.0, **design)]
    assert used(*earlier, *own) == pytest.approx(3600.0 + 9000.0, abs=5.0)
    # a start after the receipt (it failed at once) takes nothing off the time before the receipt
    late = event("quest_started", 30000.0, stopped_s=12000.0, **design)
    assert used(*earlier, late, *own) == pytest.approx(3600.0 + 9000.0, abs=5.0)
    # a trace from before the starts said so counts all of the time, as before
    assert used(*({k: v for k, v in e.items() if k != "stopped_s"} for e in own)) == pytest.approx(20000.0, abs=5.0)
    # the step before cannot be read: all the time since the start in its folder's name, less this step's own stops
    unread.append("design")
    eng.config.step.after = f"D:/runs/{int(now - 41500.0)}-a-study-1a2b3c"
    assert used(*own) == pytest.approx(41500.0 - 11000.0, abs=5.0)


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
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "run.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(code_project, "verify", lambda root, run_timeout_s, beside_picture: asked.append(run_timeout_s) or {"ok": True,
                                                                                                         "says": "ran"})
    eng = SimpleNamespace(
        config=SimpleNamespace(output=SimpleNamespace(system_schematic=False), execution=SimpleNamespace(
                sandbox="venv", background_jobs=False, clean_check_timeout_s=900,
                                                         timeout_s=40000)),
        quest_root=tmp_path, fi_dir=tmp_path / ".fi", _progress=lambda text: None, _log=logging.getLogger("t"),
        _code_runs=None, _study_left_s=lambda: study_left_s)
    await WriteStageMixin._check_code_project(eng)  # type: ignore[arg-type]
    assert asked == ([] if expected is None else [pytest.approx(expected)])


@pytest.mark.parametrize("took, expected", [(2757.0, 120.0), (850.0, 900.0), (None, 900.0)])
async def test_a_run_that_cannot_end_within_the_clean_try_is_only_started(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, took: float | None, expected: float) -> None:
    """Every paper of a study of 46 min waited 17 min for a try of its code that was stopped at 15 min each time."""
    import logging

    from core import code_project, run_facts
    from core.engine_write import WriteStageMixin

    asked: list[float] = []
    monkeypatch.setattr(code_project, "code_digest", lambda root: "d1")
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "run.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(run_facts, "run_seconds", lambda root, fallback=None: took)
    monkeypatch.setattr(code_project, "verify", lambda root, run_timeout_s, beside_picture: asked.append(run_timeout_s) or {"says": "ran"})
    eng = SimpleNamespace(
        config=SimpleNamespace(output=SimpleNamespace(system_schematic=False), execution=SimpleNamespace(
                sandbox="venv", background_jobs=False, clean_check_timeout_s=900,
                                                         timeout_s=40000)),
        quest_root=tmp_path, fi_dir=tmp_path / ".fi", _progress=lambda text: None, _log=logging.getLogger("t"),
        _code_runs=None, _study_left_s=lambda: None)
    await WriteStageMixin._check_code_project(eng)  # type: ignore[arg-type]
    assert asked == [pytest.approx(expected)]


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


async def _gate(tmp_path: Path, *, timeout_s: float, left_s: float, limit_s: float, rounds: int = 3,
                seconds: float = 10_000.0, at_least: bool = False) -> tuple[dict[str, Any] | None, list[tuple[Any, ...]], Any]:
    """The speed-up's gate on a study FI estimates at ``seconds`` (10,000 s: 15,000 s with its margin) that does not fit,
    with ``left_s`` of the time left, ``limit_s`` the time the sizing handed it and ``execution.timeout_s`` at
    ``timeout_s``; ``_speed_up`` is a spy."""
    from core import run_estimate
    from tests.test_improve_speed import _engine

    engine = _engine(tmp_path, rounds=rounds)
    engine.config.execution = engine.config.execution.model_copy(update={"timeout_s": timeout_s})
    engine._time_left_s = lambda: left_s  # type: ignore[method-assign]
    called: list[tuple[Any, ...]] = []

    async def spy(*a: Any, **k: Any) -> dict[str, Any]:
        called.append(a)
        return {"kept": False, "rounds": [{"outcome": "kept"}], "calls": 1}

    engine._speed_up = spy  # type: ignore[method-assign]
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=False)
    study = run_estimate.Estimate(seconds=seconds, at_least=at_least, complete=not at_least, cells=3, trials=50)
    out = await engine._speed_up_if_long({}, runner, engine.executor.python_path(root), None, {"s": [1, 2, 3]}, 50, {}, {},
                                         study, limit_s, fits=False)
    return out, called, engine


@pytest.mark.asyncio
async def test_a_counted_study_that_needs_half_again_the_time_left_gets_no_speed_up_rounds(tmp_path: Path) -> None:
    """A study whose time is counted and that needs 1.5 times the time left or more is not sped up at all: no round, and
    none of the step's set-up (timing, sample, profile). The run log and improve_speed.json say so in one sentence."""
    import json

    out, called, engine = await _gate(tmp_path, timeout_s=10_000_000.0, left_s=10_000.0, limit_s=10_000.0)
    assert not called, "the speed-up was tried"
    assert out is not None and out["kept"] is False and out["rounds"] == [] and out["calls"] == 0
    assert out["tried"] is False, "the sizing's stop reads this to say the speed-up spent no time"
    saved = json.loads((engine.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert "about 1.5 times" in saved["stopped"] and "leaves the simulation as it is" in saved["stopped"]
    assert saved["needed"] == pytest.approx(1.5) and saved["needed_now"] == pytest.approx(1.5)
    log = (engine.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")
    assert "The simulation is not sped up: the study needs about 1.5 times" in log


@pytest.mark.asyncio
async def test_a_study_not_counted_or_under_half_again_keeps_its_speed_up_rounds(tmp_path: Path) -> None:
    """The known negatives: the same study (exactly 1.5 times) whose time is not counted is sped up as before; a counted
    study that needs 1.25 times the time left is too; with ``engine.improve_rounds`` 0 nothing is tried."""
    out, called, _e = await _gate(tmp_path / "a", timeout_s=10_000.0, left_s=10_000.0, limit_s=10_000.0)
    assert called and out is not None and out["calls"] == 1, "a study whose time is not counted lost its rounds"
    out, called, _e = await _gate(tmp_path / "b", timeout_s=10_000_000.0, left_s=12_000.0, limit_s=12_000.0)
    assert called and out is not None and out["calls"] == 1, "a counted study under 1.5 times lost its rounds"
    out, called, _e = await _gate(tmp_path / "c", timeout_s=10_000_000.0, left_s=10_000.0, limit_s=10_000.0, rounds=0)
    assert out is None and not called


@pytest.mark.asyncio
async def test_the_gate_decides_on_the_time_left_now_not_on_the_time_the_sizing_handed_it(tmp_path: Path) -> None:
    """The decision is on the study's time left now (:meth:`_time_left_s`), which the rounds would spend. A topic's own
    limit, shorter than that, is not the time left: a study at 1.5 times a one-hour topic limit with nearly ten hours of
    the step left keeps its rounds (they come out of the step's time, not the topic's run). A limit read before the
    sizing's later work is not either: a study at 1.25 times that read and 1.67 times what is left now gets none."""
    out, called, _e = await _gate(tmp_path / "topic", timeout_s=36_000.0, left_s=35_400.0, limit_s=3_600.0,
                                  seconds=3_600.0)
    assert called and out is not None and out["calls"] == 1, "a counted study at 0.15 times the time left lost its rounds"
    out, called, engine = await _gate(tmp_path / "stale", timeout_s=10_000_000.0, left_s=9_000.0, limit_s=12_000.0)
    assert not called and out is not None and out["calls"] == 0, "the stale limit was taken as the time left"
    assert out["needed_now"] == pytest.approx(15_000.0 / 9_000.0) and out["left_s"] == 9_000.0
    assert "about 1.7 times the 2 h 30 min left" in out["stopped"]


@pytest.mark.asyncio
async def test_a_lower_bound_estimate_is_said_as_at_least(tmp_path: Path) -> None:
    """FI's own estimate of a study it did not see finish is a lower bound ("would take at least"); the refusal says so."""
    out, called, _e = await _gate(tmp_path, timeout_s=10_000_000.0, left_s=4_000.0, limit_s=4_000.0, seconds=56_000.0,
                                  at_least=True)
    assert not called and out is not None
    assert "needs at least 21 times the 1 h 7 min left" in out["stopped"] and "about" not in out["stopped"]


@pytest.mark.asyncio
async def test_a_search_stopped_after_a_refused_speed_up_does_not_say_the_speed_up_spent_the_time(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the speed-up was refused (no round ran), the stop of a search that no longer fits says the time left is what
    the timing left, not "the timing and the speed-up"."""
    from tests.test_cost_wiring import _engine, _size

    eng, runner, block = await _engine(tmp_path, per_start=10)
    _in_compute_step(eng, tmp_path, 0.0)

    async def refused_after_the_timing_took_the_hour(*_a: Any, **_k: Any) -> dict[str, Any]:
        eng._run_started_at -= 3600.0 - 60.0  # the timing left a minute of the hour; the gate refused the rounds
        return {"kept": False, "rounds": [], "calls": 0, "probes": None, "tried": False, "stopped": "the study needs ..."}

    eng._speed_up_if_long = refused_after_the_timing_took_the_hour  # type: ignore[method-assign]
    _cut, result = await _size(eng, runner, block, monkeypatch)
    assert result is not None and "left of the time allowed after the timing;" in str(result)
    assert "speed-up" not in str(result)


@pytest.mark.asyncio
async def test_a_counted_study_refused_its_rounds_goes_on_to_be_cut_on_the_time_left(tmp_path: Path, _timing: None) -> None:
    """Through the sizing itself: a study in a compute step that needs far more than its time gets no speed-up (the step
    is not run), the refusal is said before the sizing's own line, and the sizing goes on to its cut or stop on the time
    left (which of the two depends on how much of the 8 s the real clock left)."""
    from core import run_estimate
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=8, grid={"n": [1, 2, 4], "k": [0, 1]})  # 6 settings, 1 fits
    eng.config.engine.improve_rounds = 3
    _in_compute_step(eng, tmp_path, 0.0)
    tried: list[bool] = []

    async def speed_up(*_a: Any, **_k: Any) -> dict[str, Any]:
        tried.append(True)
        return {"kept": True, "probes": []}

    eng._speed_up = speed_up  # type: ignore[method-assign]
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert not tried, "the speed-up ran in a counted study that needs far more than its time"
    record = run_estimate.read_record(eng.quest_root)
    assert patch is not None or record.get("truncated"), "the sizing neither cut nor stopped the study"
    assert record.get("fits") is not True
    log = (eng.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")
    refused = log.index("The simulation is not sped up: the study needs")
    assert refused < log.index("FI estimates the experiment"), "the refusal is said after the sizing's line"


async def test_a_study_without_code_is_not_told_that_its_code_did_not_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """A literature review has an empty code/ folder: its log said that code/ was run again and did NOT run."""
    import logging

    from core import code_project
    from core.engine_write import WriteStageMixin

    (tmp_path / "code").mkdir()
    tried: list[str] = []
    monkeypatch.setattr(code_project, "verify", lambda root, run_timeout_s, beside_picture: tried.append("x") or {"ok": False, "says": "did NOT run"})
    said: list[str] = []
    eng = SimpleNamespace(
        config=SimpleNamespace(output=SimpleNamespace(system_schematic=False), execution=SimpleNamespace(
                sandbox="venv", background_jobs=False, clean_check_timeout_s=900,
                                                         timeout_s=40000)),
        quest_root=tmp_path, fi_dir=tmp_path / ".fi", _progress=said.append, _log=logging.getLogger("t"), _code_runs=None,
        _study_left_s=lambda: None)
    with caplog.at_level(logging.INFO):
        await WriteStageMixin._check_code_project(eng)  # type: ignore[arg-type]
    assert not tried and not said and not caplog.records and not (tmp_path / "needs").exists()
    (tmp_path / "code" / "run.py").write_text("", encoding="utf-8")  # known positive: code that is there is tried
    await WriteStageMixin._check_code_project(eng)  # type: ignore[arg-type]
    assert tried == ["x"]
