"""Before a study runs, FI tries the settings it just timed at finer numerical settings (core/run_checks.py
``_finer_first``): where results still move, the study runs at the finer value when that fits its time, and the paper says
so. The check after the run then judged a study whose numbers still moved, with hours of its time unused. No model."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core import plan, refinement_check as rc, run_estimate
from tests import exact_timing
from tests.test_run_checks import _sizing

#: The width moves with the square of the step: 0.1 to 0.05 is too much of its range, 0.05 to 0.025 is not.
SIM = exact_timing.VIRTUAL_CLOCK + """
def run_cell(cell):
    time.sleep(SECONDS * (0.1 / cell["step_mm"]) ** COST)
    return {"width": 10.0 * cell["gap_mm"] + 100.0 * cell["step_mm"] ** 2 * MOVES}
"""


def _source(seconds: float = 1.0, cost: int = 1, moves: int = 1) -> str:
    return SIM.replace("SECONDS", str(seconds)).replace("COST", str(cost)).replace("MOVES", str(moves))


@pytest.fixture(autouse=True)
def _exact(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine import Engine

    exact_timing.install(monkeypatch)

    async def off(self: Any, state: Any) -> None:
        return None

    monkeypatch.setattr(Engine, "_read_topic_before_the_prompt", off)


async def _sized(tmp_path: Path, *, timeout_s: int = 3600, source: str, step: dict[str, Any] | None = None) -> tuple[Any, Any]:
    settings = {"step_mm": step or {"search": 0.1, "check": [0.05]}}
    eng, model, runner, _ex = await _sizing(
        tmp_path, timeout_s=timeout_s, grid={"gap_mm": [1.0, 2.0, 3.0, 4.0], "step_mm": [settings["step_mm"]["search"]]},
        runs=1, source=source, numerical_settings=settings)
    eng.config.engine.improve_rounds = 0
    runner.deterministic = True
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert model.asked == [], "no model is asked"
    return eng, patch


def _protocol(eng: Any) -> dict[str, Any]:
    return eng._protocol_block({"iteration": 0})


@pytest.mark.asyncio
async def test_a_study_whose_results_still_move_runs_at_the_finer_value(tmp_path: Path) -> None:
    eng, patch = await _sized(tmp_path, source=_source())
    assert patch is None
    now = _protocol(eng)
    assert now["grid"]["step_mm"] == [0.05]
    assert now["numerical_settings"]["step_mm"]["search"] == 0.05
    assert now["numerical_settings"]["step_mm"]["check"] == [0.025], "the check after the run has a finer value to go to"
    assert eng._sized_protocol["grid"]["step_mm"] == [0.05], "the run, its freeze and its record hold the same value"
    record = run_estimate.read_record(eng.quest_root)
    assert record["fits"] is True and record["estimate_s"] == pytest.approx(4 * 2.0 * run_estimate.SAFETY), "timed again"
    said = rc.first_sentence(eng.quest_root)
    assert "from 0.1 to 0.05" in said and "ran finer than planned" in said
    assert plan.history(eng.quest_root)[-1]["by"] == "engine"


@pytest.mark.asyncio
async def test_a_resume_does_not_look_again(tmp_path: Path) -> None:
    eng, _patch = await _sized(tmp_path, source=_source())
    versions = len(plan.history(eng.quest_root))
    assert await eng._finer_first({"iteration": 0}, None, sys.executable, None, [], None, 1.0, 1.0, None, None) is None
    assert len(plan.history(eng.quest_root)) == versions


@pytest.mark.asyncio
async def test_a_simulation_with_random_numbers_is_left_to_the_check_after_the_run(tmp_path: Path) -> None:
    eng, _model, _runner, _ex = await _sizing(
        tmp_path, timeout_s=3600, grid={"gap_mm": [1.0, 2.0], "step_mm": [0.1]}, runs=4, source=_source(),
        numerical_settings={"step_mm": {"search": 0.1, "check": [0.05]}})
    random = SimpleNamespace(deterministic=False)
    assert await eng._finer_first({"iteration": 0}, random, sys.executable, None, [], None, 1.0, 1.0, None, None) is None
    assert not (eng.quest_root / rc.FIRST_RECORD).exists() and _protocol(eng)["grid"]["step_mm"] == [0.1]


@pytest.mark.asyncio
async def test_a_study_already_fine_enough_keeps_the_plan_s_value(tmp_path: Path) -> None:
    eng, patch = await _sized(tmp_path, source=_source(), step={"search": 0.05, "check": [0.025]})
    assert patch is None and _protocol(eng)["grid"]["step_mm"] == [0.05]
    assert json.loads((eng.quest_root / rc.FIRST_RECORD).read_text(encoding="utf-8"))["moved"] == {}
    assert rc.first_sentence(eng.quest_root) == ""


@pytest.mark.asyncio
async def test_a_finer_study_that_would_not_fit_is_not_taken(tmp_path: Path) -> None:
    # four settings of 100 s each fit in 1000 s; at half the step each takes 800 s
    eng, patch = await _sized(tmp_path, timeout_s=1000, source=_source(100.0, cost=3))
    assert patch is None and _protocol(eng)["grid"]["step_mm"] == [0.1]
    assert run_estimate.read_record(eng.quest_root)["fits"] is True


@pytest.mark.asyncio
async def test_a_finer_study_that_does_not_fit_when_timed_again_goes_back_to_the_plan_s_value(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import run_checks

    run = rc.run

    async def cheap(*a: Any, **k: Any) -> dict[str, Any]:  # the finer runs looked no dearer than the study's own
        record = await run(*a, **k)
        for s in record["settings"].values():
            s["seconds"] = [1.0, 1.0]
        return record

    monkeypatch.setattr(run_checks._refine, "run", cheap)
    eng, patch = await _sized(tmp_path, timeout_s=1000, source=_source(100.0, cost=3))
    assert patch is None and _protocol(eng)["grid"]["step_mm"] == [0.1]
    assert _protocol(eng)["numerical_settings"]["step_mm"]["check"] == [0.05]
    assert run_estimate.read_record(eng.quest_root)["fits"] is True and rc.first_sentence(eng.quest_root) == ""


@pytest.mark.asyncio
async def test_a_stop_before_the_finer_study_was_timed_still_puts_it_back(tmp_path: Path) -> None:
    """The change was made and the session ended before the finer study was timed: a resume finds it does not fit."""
    eng, model, runner, _ex = await _sizing(
        tmp_path, timeout_s=1000, grid={"gap_mm": [1.0, 2.0, 3.0, 4.0], "step_mm": [0.1]}, runs=1,
        source=_source(100.0, cost=3), numerical_settings={"step_mm": {"search": 0.1, "check": [0.05]}})
    eng.config.engine.improve_rounds = 0
    runner.deterministic = True
    plan_was = _protocol(eng)
    finer = rc.with_values(plan_was, {"step_mm": 0.05})
    before = {k: plan_was[k] for k in ("grid", "numerical_settings")}
    assert eng._set_protocol({k: finer[k] for k in before}, "finer")
    (eng.quest_root / rc.FIRST_RECORD).write_text(json.dumps(
        {"moved": {"step_mm": {"from": 0.1, "to": 0.05}}, "settings_run": 4, "before": before}), encoding="utf-8")
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert _protocol(eng)["grid"]["step_mm"] == [0.1] and rc.first_sentence(eng.quest_root) == ""


@pytest.mark.asyncio
async def test_a_stop_while_the_change_was_taken_back_is_finished_by_the_resume(tmp_path: Path) -> None:
    """The record no longer says a change, the plan still has it: the resume writes the plan's own value back, although the
    finer study would fit the time it is given now."""
    eng, model, runner, _ex = await _sizing(
        tmp_path, timeout_s=3600, grid={"gap_mm": [1.0, 2.0, 3.0, 4.0], "step_mm": [0.1]}, runs=1,
        source=_source(), numerical_settings={"step_mm": {"search": 0.1, "check": [0.05]}})
    eng.config.engine.improve_rounds = 0
    runner.deterministic = True
    plan_was = _protocol(eng)
    finer = rc.with_values(plan_was, {"step_mm": 0.05})
    before = {k: plan_was[k] for k in ("grid", "numerical_settings")}
    assert eng._set_protocol({k: finer[k] for k in before}, "finer")
    (eng.quest_root / rc.FIRST_RECORD).write_text(json.dumps({"moved": {}, "before": before}), encoding="utf-8")
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert _protocol(eng)["grid"]["step_mm"] == [0.1] and rc.first_sentence(eng.quest_root) == ""
    assert rc.before_the_change(eng.quest_root) is None


def test_no_finer_value_left_leaves_no_check_at_the_study_s_own_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rc, "next_finer", lambda item, value: None)
    assert "check" not in rc._set_finer({"search": 0.1, "check": [0.05]}, 0.05)


@pytest.mark.asyncio
async def test_a_setting_the_code_does_not_read_is_left_alone(tmp_path: Path) -> None:
    eng, patch = await _sized(tmp_path, source=_source(moves=0))
    assert patch is None and _protocol(eng)["grid"]["step_mm"] == [0.1]


def test_the_new_value_reaches_every_place_of_the_protocol_that_holds_the_old_one() -> None:
    protocol = {
        "grid": {"gap_mm": [1, 2], "step_mm": [0.1], "other": [0.1]},
        "sub_studies": [{"name": "a", "vary": ["gap_mm"], "hold": {"step_mm": 0.1, "other": 0.1}}],
        "criteria": [{"at": "gap_mm=1, step_mm=0.1", "not": "fine_step_mm=0.1, step_mm=0.15"}],
        "oracles": [{"name": "known", "case": {"step_mm": 0.1}}],
        "numerical_settings": {"step_mm": {"search": 0.1, "check": [0.05]}, "points": {"search": 64, "finer": "larger"}},
    }
    protocol["criteria"][0]["power"] = "step_mm=0.1e-3; step_mm=0.1."
    out = rc.with_values(protocol, {"step_mm": 0.05})
    assert out["criteria"][0].pop("power") == "step_mm=0.1e-3; step_mm=0.05."
    two = rc.with_values({**protocol, "numerical_settings": {"step_mm": {"search": 0.1, "check": [0.05, 0.02]}}}, {"step_mm": 0.05})
    assert two["numerical_settings"]["step_mm"]["check"] == [0.02, 0.01], "as many finer values as the plan gave"
    none = rc.with_values({**protocol, "numerical_settings": {"step_mm": {"search": 0.1}}}, {"step_mm": 0.05})
    assert "check" not in none["numerical_settings"]["step_mm"], "FI's own rule goes on from the new value"
    assert out["grid"] == {"gap_mm": [1, 2], "step_mm": [0.05], "other": [0.1]}
    assert out["sub_studies"][0]["hold"] == {"step_mm": 0.05, "other": 0.1}
    assert out["criteria"][0] == {"at": "gap_mm=1, step_mm=0.05", "not": "fine_step_mm=0.1, step_mm=0.15"}
    assert out["oracles"] == protocol["oracles"], "a known answer's own case is a check of the code"
    assert out["numerical_settings"]["step_mm"] == {"search": 0.05, "check": [0.025]}
    assert out["numerical_settings"]["points"] == protocol["numerical_settings"]["points"]


def test_the_next_finer_value_is_the_plan_s_then_fi_s_rule() -> None:
    assert rc.next_finer({"check": [0.05, 0.02]}, 0.1) == 0.05
    assert rc.next_finer({"check": [0.05, 0.02]}, 0.05) == 0.02
    assert rc.next_finer({"check": [0.05]}, 0.05) == 0.025
    assert rc.next_finer({"finer": "larger"}, 64) == 128
    assert rc.one_value({"grid": {"a": [1], "s": [0.1]}, "numerical_settings": {"s": {"search": 0.1}}}).keys() == {"s"}
    assert rc.one_value({"optimisation": {}, "numerical_settings": {"s": {"search": 0.1}}}) == {}
