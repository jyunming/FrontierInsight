"""A search's evaluations are priced at designs at the setting the plan holds, not at the coarse scan's first timed
setting, which is another setting.

A real study held a small size for its search while the coarse scan's first timed setting was a larger one: every
evaluation was priced at the larger setting's time, about twice what the search's own designs take, and the study was
sized as too long for its time. A made-up search here: the held setting is cheap, every other setting of the scan is
slow."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from core import cost_model, run_estimate
from tests.test_cost_wiring import _engine

pytestmark = pytest.mark.usefixtures("a_process_for_each_design")

HELD, SLOW = 2.0, 30.0


def _timing(fresh_s: float, baseline_s: float = HELD, calls: list[dict[str, Any]] | None = None, slow_s: float = SLOW):
    async def timed(*a: Any, name: str = "pilot", **k: Any) -> Any:
        cell = a[4] if len(a) > 4 else k.get("cell") or {}
        if calls is not None:
            calls.append({**cell, "_kind": k.get("kind", "scan"), "_name": name})
        if cell.get("axis0", 0) != 0:
            return run_estimate.Probe(None, None, dict(cell), slow_s), ""
        seconds = baseline_s if cell.get("x", 0.0) == 0.0 else fresh_s
        return run_estimate.Probe(None, None, dict(cell), seconds), ""
    return timed


async def _priced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> tuple[Any, list[dict[str, Any]]]:
    eng, runner, block = await _engine(tmp_path, per_start=50)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(run_estimate, "_time_one", _timing(calls=calls, **kw))
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    return cost_model.read(eng.quest_root), calls


@pytest.mark.asyncio
async def test_the_search_is_priced_at_its_own_designs_not_at_another_settings_time(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, calls = await _priced(tmp_path, monkeypatch, fresh_s=2.5)
    assert any(c.get("axis0", 0) != 0 for c in calls), "the scan timed a setting other than the held one"
    per = model.terms["per_evaluation"].seconds
    assert per == pytest.approx(2.5), f"each evaluation priced at {per} s, not at the held setting's designs"


@pytest.mark.asyncio
async def test_a_baseline_already_worked_out_does_not_make_the_search_look_cheap(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The known positive the old floor stood for: the baseline answers at once (its result was kept from an earlier
    run), a design nothing has computed takes its real time, and that time is the price."""
    model, calls = await _priced(tmp_path, monkeypatch, fresh_s=12.0, baseline_s=0.1)
    assert any(c.get("x", 0.0) != 0.0 for c in calls), "a new design was timed"
    assert model.terms["per_evaluation"].seconds == pytest.approx(12.0)


async def _priced_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timed: Any,
                       designs: Any = None) -> tuple[Any, Any]:
    eng, runner, block = await _engine(tmp_path, per_start=50)
    monkeypatch.setattr(run_estimate, "_time_one", timed)
    if designs is not None:
        monkeypatch.setattr("core.optimise_search.sizing_designs", designs)
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    return eng, cost_model.read(eng.quest_root)


@pytest.mark.asyncio
async def test_the_new_design_is_one_that_is_not_the_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A spread design that rounds onto the baseline is the baseline again (answered at once from a kept result); the
    first one that differs is the new design timed."""
    def designs(block: Any) -> list[dict[str, Any]]:
        base = dict(block["baseline"]["values"])
        return [base, dict(base), {**base, "x": 1.0}]

    _, model = await _priced_with(tmp_path, monkeypatch, _timing(fresh_s=12.0, baseline_s=0.1), designs)
    assert model.terms["per_evaluation"].seconds == pytest.approx(12.0)


@pytest.mark.asyncio
async def test_a_baseline_timed_alone_is_floored_by_the_scans_first_setting(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The new design's timing fails: the baseline alone may be a kept result, so the price is no less than the scan's
    first timed setting, as before the search's own designs were timed."""
    inner = _timing(fresh_s=12.0, baseline_s=0.1)

    async def timed(*a: Any, **k: Any) -> Any:
        cell = a[4] if len(a) > 4 else k.get("cell") or {}
        if cell.get("axis0", 0) == 0 and cell.get("x", 0.0) != 0.0:
            return None, "the simulation stopped"
        return await inner(*a, **k)

    _, model = await _priced_with(tmp_path, monkeypatch, timed)
    assert model.terms["per_evaluation"].seconds == pytest.approx(SLOW)


@pytest.mark.asyncio
async def test_a_design_whose_timing_ran_out_makes_the_price_an_at_least(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The baseline finished in 10 s, the new design ran out of its time at 5 s: its real cost is unknown and may be more,
    so the price is a lower bound, not a measurement."""
    async def timed(*a: Any, **k: Any) -> Any:
        cell = a[4] if len(a) > 4 else k.get("cell") or {}
        if cell.get("axis0", 0) != 0:
            return run_estimate.Probe(None, None, dict(cell), SLOW), ""
        if cell.get("x", 0.0) == 0.0:
            return run_estimate.Probe(None, None, dict(cell), 10.0), ""
        return run_estimate.Probe(None, None, dict(cell), 5.0, at_least=True), ""

    _, model = await _priced_with(tmp_path, monkeypatch, timed)
    term = model.terms["per_evaluation"]
    assert term.seconds == pytest.approx(10.0) and term.at_least is True


@pytest.mark.asyncio
async def test_the_study_is_sized_to_the_time_left_after_the_search_was_timed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Timing the search's designs spends the step's time too: the study is sized to what is left after it."""
    eng, runner, block = await _engine(tmp_path, per_start=50)
    inner = _timing(fresh_s=2.5)
    spent = {"search": False}

    async def timed(*a: Any, **k: Any) -> Any:
        cell = a[4] if len(a) > 4 else k.get("cell") or {}
        if cell.get("axis0", 0) == 0 and cell.get("x", 0.0) != 0.0:
            spent["search"] = True
        return await inner(*a, **k)

    monkeypatch.setattr(run_estimate, "_time_one", timed)
    monkeypatch.setattr(eng, "_time_left_s", lambda: 600.0 if spent["search"] else 3600.0)
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    cut = run_estimate.read_record(eng.quest_root).get("truncated")
    assert isinstance(cut, dict), "the study fits the whole hour but not the 10 minutes left"
    assert cut["search_deadline_s"] <= 600.0


@pytest.mark.asyncio
async def test_the_study_is_sized_to_the_time_left_after_the_speed_up(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The speed-up (and the search's rehearsal) run after the search was timed and spend the step's time too: the search,
    its deadline, the check's reserve and the record of the cut are sized to what is left after them. A live run sized
    its search to the 593 s left before them; its run had 279 s, and the check's reserve, half of 593 s, left the search
    nothing."""
    eng, runner, block = await _engine(tmp_path, per_start=50)
    spent = {"speed": False}

    async def speed_up(*a: Any, **k: Any) -> None:
        spent["speed"] = True
        return None

    # the scan's other settings take 3 s, so the search cut to the time left still has the evaluations a search needs (a
    # search cut below them is sent back to the plan, not cut)
    monkeypatch.setattr(run_estimate, "_time_one", _timing(fresh_s=2.5, slow_s=3.0))
    monkeypatch.setattr(eng, "_speed_up_if_long", speed_up)
    monkeypatch.setattr(eng, "_time_left_s", lambda: 280.0 if spent["speed"] else 600.0)
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert spent["speed"], "the speed-up was tried"
    cut = run_estimate.read_record(eng.quest_root).get("truncated")
    assert isinstance(cut, dict)
    assert cut["limit_s"] == pytest.approx(280.0), f"the cut was sized to {cut['limit_s']} s, not the 280 s left"
    assert cut["check_reserve_s"] <= 140.0
    assert cut.get("search_deadline_s") is None or cut["search_deadline_s"] <= 280.0


@pytest.mark.asyncio
async def test_a_baseline_that_ran_out_of_time_keeps_the_price_an_at_least_when_the_floor_is_higher(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the baseline was timed and it ran out of its time at 5 s; the scan's first setting (30 s) is the price, but the
    baseline's real cost is unknown and may be more, so the price is still a lower bound."""
    async def timed(*a: Any, **k: Any) -> Any:
        cell = a[4] if len(a) > 4 else k.get("cell") or {}
        if cell.get("axis0", 0) != 0:
            return run_estimate.Probe(None, None, dict(cell), SLOW), ""
        if cell.get("x", 0.0) == 0.0:
            return run_estimate.Probe(None, None, dict(cell), 5.0, at_least=True), ""
        return None, "the simulation stopped"

    _, model = await _priced_with(tmp_path, monkeypatch, timed)
    term = model.terms["per_evaluation"]
    assert term.seconds == pytest.approx(SLOW) and term.at_least is True


@pytest.mark.asyncio
async def test_the_searchs_designs_are_timed_as_search_evaluations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A code may do more for a row of the study than for one design of a search: the search's designs are timed as the
    search calls them, the scan's settings as rows."""
    _, calls = await _priced(tmp_path, monkeypatch, fresh_s=2.5)
    held = [c for c in calls if c["_name"] == "pilot" and c.get("axis0", 0) == 0 and c["_kind"] == "search"]
    assert len(held) == 2, calls  # the baseline and a new design
    assert all(c["_kind"] == "scan" for c in calls if c.get("axis0", 0) != 0)


@pytest.mark.asyncio
async def test_the_check_at_finer_settings_is_timed_as_the_check_calls_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FI's check of the best design evaluates it as a search does: its timing is told so too."""
    kinds: list[str] = []
    inner = _timing(fresh_s=2.5)

    async def timed(*a: Any, name: str = "pilot", **k: Any) -> Any:
        if name == "pilot_finer":
            kinds.append(k.get("kind", "scan"))
        return await inner(*a, name=name, **k)

    await _priced_with(tmp_path, monkeypatch, timed)
    assert kinds == ["search"]
