"""The size of a search comes from FI's own cost model, not from the plan's count (core/run_checks.py::_size_the_scan).

A neutral made-up search: 20,000 planned evaluations of a design that takes 15 s each, in a 1 h limit. The plan model's count
cannot be run; FI's measured cost per evaluation gives the number that fits after the coarse scan, the check of the best
design (its runs times one measured run, with FI's margin) and the analysis."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from core import cost_model, plan, run_estimate
from tests.test_plan_optimisation import HEAT_SINK
from tests.test_run_checks import _SCAN_BLOCK, _cut, _log, _search_engine

pytestmark = pytest.mark.usefixtures("a_process_for_each_design")


def _plan_budget(eng: Any) -> tuple[int, int]:
    block = plan.load_design(eng.quest_root)[0]["protocol"]["optimisation"]["evaluation_budget"]
    return int(block["starts"]), int(block["per_start"])


async def _engine(tmp_path: Path, per_start: int = 2500, grid: dict[str, Any] | None = None,
                  sub_studies: list[dict[str, Any]] | None = None) -> tuple[Any, Any, dict[str, Any]]:
    block = copy.deepcopy(_SCAN_BLOCK)
    if sub_studies:
        block["sub_studies"] = sub_studies
    block["grid"] = grid or {"axis0": [0, 1, 2]}
    block["evaluation_budget"] = {"starts": 8, "per_start": per_start, "seconds_per_evaluation": 0.3}
    eng, runner = await _search_engine(tmp_path, block)
    design = {**HEAT_SINK, "protocol": {"optimisation": block, "thresholds": {}}}
    (eng.quest_root / "plan.md").write_text(plan.render("a made-up search", None, design), encoding="utf-8")
    return eng, runner, block


async def _size(eng: Any, runner: Any, block: dict[str, Any], monkeypatch: pytest.MonkeyPatch, per_eval: float = 15.0,
                finer: Any = 15.0, freeze: bool = False, iteration: int = 0) -> tuple[dict[str, Any] | None, Any]:
    """Size the search again. ``finer``: what the check's one finest-settings run is timed at (a number; ``None`` for a timing
    that fails; an exception to raise). Returns FI's cut record (``None`` when the quest stopped) and the sizing's result."""

    async def timed(*a: Any, name: str = "pilot", **k: Any) -> Any:
        if name == "pilot_finer":
            if isinstance(finer, Exception):
                raise finer
            if finer is None:
                return None, "the simulation failed"
            return run_estimate.Probe(None, None, {}, finer), ""
        return run_estimate.Probe(None, None, {}, per_eval), ""

    monkeypatch.setattr(run_estimate, "_time_one", timed)
    if freeze:
        from core import frozen_protocol

        frozen_protocol.freeze(eng.quest_root, {"optimisation": block, "thresholds": {}}, approved_by="test", source="plan.md")
    result = await eng._size_the_run({"iteration": iteration}, runner, sys.executable, None)
    record = run_estimate.read_record(eng.quest_root).get("truncated")
    return (record if isinstance(record, dict) else None), result


async def _sized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, per_start: int = 2500, **kw: Any) -> tuple[Any, Any, Any, Any]:
    eng, runner, block = await _engine(tmp_path, per_start)
    cut, result = await _size(eng, runner, block, monkeypatch, **kw)
    return eng, runner, cut, result


@pytest.mark.asyncio
async def test_the_search_is_given_the_evaluations_the_cost_model_says_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, runner, cut, _ = await _sized(tmp_path, monkeypatch)
    model = cost_model.read(eng.quest_root)
    assert model is not None
    # after the search and its check, every scan setting runs again at the best design (one run each: the simulation
    # has no randomness), so the scan's time is kept a second time
    want = cost_model.search_plan(model, 3600.0, planned_evaluations=20000, check_runs=10, scan_s=model.seconds("scan"),
                                  design=model.search_key, margin=run_estimate.SAFETY, after_s=model.seconds("scan"))
    assert want.evaluations is not None and 0 < want.evaluations < 20000 / 10
    starts, per = _plan_budget(eng)
    assert cut["evaluations_lowered_to"] == starts * per <= want.evaluations  # the count in the paper is the count in plan.md
    assert runner.search_deadline_s == pytest.approx(want.deadline_s) and cut["search_deadline_s"] == pytest.approx(want.deadline_s, abs=0.1)


@pytest.mark.asyncio
async def test_a_commissioned_search_too_long_for_its_time_is_made_smaller_and_run_not_handed_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A commission fixes no search size, so the plan's 20,000 evaluations are the plan's own: FI lowers them to what its
    cost model says fits and runs the search to its deadline, as without a commission, instead of handing the study back."""
    from tests.test_commission import _commission

    eng, runner, block = await _engine(tmp_path)
    eng.config.commission = _commission(tmp_path / "commission")
    cut, result = await _size(eng, runner, block, monkeypatch)
    assert result is None and cut is not None, "the commissioned search stopped instead of running to its limit"
    starts, per = _plan_budget(eng)
    assert 0 < starts * per < 20000 and cut["evaluations_lowered_to"] == starts * per
    assert runner.search_deadline_s is not None
    assert not (eng.quest_root / "needs" / "STUCK.json").exists()


@pytest.mark.asyncio
async def test_the_check_reserve_is_the_finer_run_times_the_safety_factor_not_the_search_design(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, runner, cut, _ = await _sized(tmp_path, monkeypatch, per_eval=15.0, finer=45.0)
    assert runner.check_reserve_s == pytest.approx(10 * 45.0 * run_estimate.SAFETY)  # 675 s; the design's own 15 s would give 225
    # less the run of every scan setting again at the best design (the scan's own time)
    assert runner.search_deadline_s == pytest.approx(3600 - runner.check_reserve_s - cost_model.ANALYSIS_RESERVE_S
                                                     - cost_model.read(eng.quest_root).seconds("scan"))
    model = cost_model.read(eng.quest_root)
    assert "includes the start" in model.term("finer_check_unit").basis  # the probe did not separate the start from the run
    search_s = min(3600 - runner.check_reserve_s, runner.search_deadline_s)  # as OptimisationRunner.run gives the search its time
    assert search_s <= 3600 - 10 * 45.0 - cost_model.ANALYSIS_RESERVE_S


@pytest.mark.asyncio
async def test_the_plan_is_given_the_count_as_a_version_of_the_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, runner, cut, _ = await _sized(tmp_path, monkeypatch)
    starts, per_start = _plan_budget(eng)
    assert 0 < starts * per_start < 20000
    assert any(row.get("by") == "engine" for row in plan.history(eng.quest_root))
    assert "FI made the search smaller" in _log(eng)


@pytest.mark.asyncio
async def test_a_frozen_protocol_keeps_its_plan_and_still_gets_the_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, runner, cut, _ = await _sized(tmp_path, monkeypatch, freeze=True)
    assert "FI made the search smaller" not in _log(eng) and "evaluations_lowered_to" not in cut
    assert _plan_budget(eng) == (8, 2500) and runner.search_deadline_s is not None
    assert "the protocol is frozen" in _log(eng)


@pytest.mark.asyncio
async def test_a_redesign_keeps_its_plan_and_still_gets_the_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, runner, cut, _ = await _sized(tmp_path, monkeypatch, iteration=1)
    assert _plan_budget(eng) == (8, 2500) and "evaluations_lowered_to" not in cut and runner.search_deadline_s is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("finer", [None, RuntimeError("boom")])
async def test_a_finer_timing_that_fails_does_not_stop_the_run_and_the_check_stays_a_lower_bound(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finer: Any) -> None:
    eng, runner, cut, result = await _sized(tmp_path, monkeypatch, finer=finer)
    assert result is None and cut is not None
    assert cost_model.read(eng.quest_root).seconds("finer_check_unit") is None  # the search design's cost stands, as a lower bound
    assert runner.check_reserve_s >= 10 * 15.0
    assert "could not time one run of its check" in _log(eng)


@pytest.mark.asyncio
async def test_a_study_that_stops_as_too_long_leaves_plan_md_alone_and_says_nothing_of_a_smaller_search(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    eng, runner, cut, result = await _sized(tmp_path, monkeypatch, per_eval=4000.0, finer=4000.0)  # one design takes > 1 h
    assert result is not None and cut is None  # the quest's plain stop
    assert _plan_budget(eng) == (8, 2500)
    assert "made the search smaller" not in _log(eng) and "made the search smaller" not in capsys.readouterr().out
    assert not eng._size_edit_after_read()


@pytest.mark.asyncio
async def test_nothing_measured_through_the_real_cost_model_keeps_the_old_size_and_says_why(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    real = cost_model.keep_measured

    def without_the_cost_of_an_evaluation(root: Any, **kw: Any) -> bool:
        kw.pop("per_evaluation_s", None)
        return real(root, **kw)

    monkeypatch.setattr(cost_model, "keep_measured", without_the_cost_of_an_evaluation)
    eng, runner, cut, _ = await _sized(tmp_path, monkeypatch)
    assert "evaluations_lowered_to" not in cut and runner.search_deadline_s is None and _plan_budget(eng) == (8, 2500)
    assert "no cost per evaluation was measured" in _log(eng) and "FI could not work out how many evaluations" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_a_sizing_again_after_a_resume_keeps_what_the_plan_asked_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import disclosure

    eng, runner, block = await _engine(tmp_path)
    cut, _ = await _size(eng, runner, block, monkeypatch)
    to = cut["evaluations_lowered_to"]
    starts, per = _plan_budget(eng)
    block["evaluation_budget"] = {"starts": starts, "per_start": per, "seconds_per_evaluation": 0.3}  # the resume reads plan.md
    again, _ = await _size(eng, runner, block, monkeypatch)
    assert again["evaluations"] == 20000 and again["evaluations_lowered_to"] == to
    assert f"the plan asked for 20,000 search evaluations; FI lowered them to {to:,}" in disclosure.cut_short_text(eng.quest_root)


@pytest.mark.asyncio
async def test_the_record_of_who_approved_the_plan_learns_that_fi_changed_it_after_it_was_read(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, runner, cut, _ = await _sized(tmp_path, monkeypatch)
    assert eng._size_edit_after_read()


@pytest.mark.asyncio
async def test_a_fast_evaluation_is_said_as_under_a_second(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    eng, runner, cut, _ = await _sized(tmp_path, monkeypatch, per_start=5000, per_eval=0.2, finer=0.2)
    assert "one takes under a second" in capsys.readouterr().out


def test_a_margin_on_the_check_reserve_keeps_the_half_limit_cap() -> None:
    model = cost_model.CostModel(plan={"check_runs": 100}, terms={"wall_per_evaluation": cost_model.Term(1.0, cost_model.MEASURED),
                                                                  "finer_check_unit": cost_model.Term(40.0, cost_model.MEASURED)})
    assert cost_model.search_plan(model, 10_000.0, margin=1.5).check_reserve_s == 5000.0  # 6000 wanted, half the limit given
    assert cost_model.search_plan(model, 100_000.0, margin=1.5).check_reserve_s == 6000.0
    assert cost_model.search_plan(model, 100_000.0).check_reserve_s == 4000.0


def test_the_paper_says_the_search_was_made_smaller_from_fis_record(tmp_path: Path) -> None:
    from core import disclosure

    (tmp_path / ".fi").mkdir()
    cut = {"kind": "search", "estimate_s": 4.5e5, "at_least": True, "limit_s": 3600.0, "settings": 3, "evaluations": 20000,
           "evaluations_lowered_to": 216}
    (tmp_path / ".fi" / "run_estimate.json").write_text(json.dumps({"truncated": cut}), encoding="utf-8")
    assert "asked for 20,000 search evaluations; FI lowered them to 216" in disclosure.cut_short_text(tmp_path)


@pytest.mark.asyncio
async def test_a_tiny_limit_that_leaves_the_measured_deadline_nothing_keeps_the_usual_cut(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, runner, block = await _engine(tmp_path)
    eng.config.execution.timeout_s = 100
    cut, _ = await _size(eng, runner, block, monkeypatch, per_eval=3.0, finer=3.0)
    assert runner.search_deadline_s is None and "search_deadline_s" not in cut and "evaluations_lowered_to" not in cut
    assert runner.check_reserve_s == pytest.approx(10 * 3.0 * run_estimate.SAFETY)  # the usual cut: the search keeps 55 s
    assert _plan_budget(eng) == (8, 2500)


@pytest.mark.asyncio
async def test_a_person_who_approved_after_fis_edit_stays_human_and_a_lowered_grid_keeps_its_label(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, runner, cut, _ = await _sized(tmp_path, monkeypatch)
    assert eng._size_edit_after_read()
    text = (eng.quest_root / "plan.md").read_text(encoding="utf-8")
    plan.record_version(eng.quest_root, text, by="user", note="edited on disk before the quest went on")
    assert not eng._size_edit_after_read()  # the person read it after FI's edit
    grid = tmp_path / "grid"
    grid.mkdir()
    eng2, _r, _b = await _engine(grid)
    plan.record_version(eng2.quest_root, "x", by="engine", note="fewer runs per setting, so the experiment fits the time allowed, set by FI")
    assert not eng2._size_edit_after_read()


@pytest.mark.asyncio
async def test_a_comparison_whose_searches_would_be_too_small_sends_the_plan_back_with_the_numbers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cut to the time, each of the comparison's searches would get fewer evaluations than a search needs to find
    anything: the plan is sent back with FI's numbers instead of running searches that only return their starting design."""
    # the condition held at 0 is compared at 12 values: 12 searches
    eng, runner, block = await _engine(tmp_path, grid={"axis0": list(range(12))},
                                       sub_studies=[{"name": "by axis0", "vary": ["axis0"], "hold": {}}])
    # each value of the condition gives other results, so every alternative is searched
    (eng.quest_root / "code" / "simulate.py").write_text(
        "def run_cell(cell):\n    return {'f': (cell['x'] - cell['axis0']) ** 2}\n", encoding="utf-8")
    cut, result = await _size(eng, runner, block, monkeypatch)
    assert cut is None and result is not None, "the too-small searches ran"
    fit = result["exec_result"]["too_long_fit"]
    assert fit["alternatives"] == 12 and fit["least_evaluations_per_search"] == 30
    assert fit["evaluations_per_search_that_fit"] < 30
    assert _plan_budget(eng) == (8, 2500), "a plan sent back is not made smaller"
    assert "fewer than the 30 a search over a design of 1 numbers needs" in _log(eng)


@pytest.mark.asyncio
async def test_a_commissioned_comparison_too_big_for_its_time_searches_what_fits_and_is_not_handed_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A commission's question cannot be sent back: the same too-big comparison searches as many alternatives as its time
    fits, each with at least the evaluations a search needs, and the rest are left unsearched (and said so)."""
    from tests.test_commission import _commission

    eng, runner, block = await _engine(tmp_path, grid={"axis0": list(range(12))},
                                       sub_studies=[{"name": "by axis0", "vary": ["axis0"], "hold": {}}])
    (eng.quest_root / "code" / "simulate.py").write_text(
        "def run_cell(cell):\n    return {'f': (cell['x'] - cell['axis0']) ** 2}\n", encoding="utf-8")
    eng.config.commission = _commission(tmp_path / "commission")
    cut, result = await _size(eng, runner, block, monkeypatch)
    assert result is None and cut is not None, "the commissioned comparison stopped instead of searching what fits"
    fits = cut["searches_that_fit"]
    assert 1 <= fits < 12 and runner.searches_that_fit == fits
    starts, per = _plan_budget(eng)
    assert starts * per >= 30, "each search the run makes keeps at least the evaluations a search needs"
    assert "the alternatives after it are not searched" in _log(eng)
    assert not (eng.quest_root / "needs" / "STUCK.json").exists()


@pytest.mark.asyncio
async def test_a_commissioned_study_whose_time_fits_no_search_big_enough_runs_one_and_says_it_is_too_small(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not even one search of the size a search needs fits: the first alternative is searched with what fits, and the
    runner carries that count so the record says the search was too small (it is never passed off as a good search)."""
    from tests.test_commission import _commission

    eng, runner, block = await _engine(tmp_path, grid={"axis0": list(range(12))},
                                       sub_studies=[{"name": "by axis0", "vary": ["axis0"], "hold": {}}])
    (eng.quest_root / "code" / "simulate.py").write_text(
        "def run_cell(cell):\n    return {'f': (cell['x'] - cell['axis0']) ** 2}\n", encoding="utf-8")
    eng.config.commission = _commission(tmp_path / "commission")
    cut, result = await _size(eng, runner, block, monkeypatch, per_eval=100.0)
    assert result is None and cut is not None, "the commissioned study stopped instead of running what fits"
    assert cut["searches_that_fit"] == 1 and cut["evaluations_per_search"] < 30
    assert runner.searches_that_fit == 1 and runner.evaluations_each == cut["evaluations_per_search"]
    assert "fewer than the 30 a search of this design needs" in _log(eng)
    assert "for each of 1 of the 12 alternatives; the others are not searched" in _log(eng)


@pytest.mark.asyncio
async def test_a_named_design_is_counted_in_what_fits_and_the_search_s_own_share_is_what_the_log_and_record_say(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each design the plan names is one evaluation of each search, outside its budget: the size check holds the search's
    own share of what fits to the fewest a search needs, and says that share; the record of the search says the same."""
    from core import optimise_search
    from tests.test_commission import _commission

    eng, runner, block = await _engine(tmp_path, grid={"axis0": list(range(12))},
                                       sub_studies=[{"name": "by axis0", "vary": ["axis0"], "hold": {}}])
    block["known_designs"] = [{"values": {"x": 4.0}, "source": "a corner"}]
    design = {**HEAT_SINK, "protocol": {"optimisation": block, "thresholds": {}}}
    (eng.quest_root / "plan.md").write_text(plan.render("a made-up search", None, design), encoding="utf-8")
    (eng.quest_root / "code" / "simulate.py").write_text(
        "def run_cell(cell):\n    return {'f': (cell['x'] - cell['axis0']) ** 2}\n", encoding="utf-8")
    eng.config.commission = _commission(tmp_path / "commission")
    cut, result = await _size(eng, runner, block, monkeypatch, per_eval=100.0)
    assert result is None and cut is not None
    each = cut["evaluations_per_search"]
    assert each < 31
    own = each - 1
    assert f"fits one search of about {own:,} evaluations, fewer than the 30 a search of this design needs" in _log(eng)
    normalized, _why = __import__("core.optimisation_plan", fromlist=["x"]).normalize(block)
    assert optimise_search._too_small(normalized, each) == {"evaluations": own, "least": 30}



USUAL_CUT = "the search keeps FI's usual cut"


async def _commissioned_comparison(tmp_path: Path, commissioned: bool = True,
                                   alternatives: int = 12) -> tuple[Any, Any, dict[str, Any]]:
    """The 12-alternative comparison above, every alternative giving other results, in a 100 s limit."""
    eng, runner, block = await _engine(tmp_path, grid={"axis0": list(range(alternatives))},
                                       sub_studies=[{"name": "by axis0", "vary": ["axis0"], "hold": {}}])
    (eng.quest_root / "code" / "simulate.py").write_text(
        "def run_cell(cell):\n    return {'f': (cell['x'] - cell['axis0']) ** 2}\n", encoding="utf-8")
    if commissioned:
        from tests.test_commission import _commission

        eng.config.commission = _commission(tmp_path / "commission")
    eng.config.execution.timeout_s = 100
    return eng, runner, block


def _usual_cut_count(eng: Any, cut: dict[str, Any]) -> int:
    """What FI's cost model fits in the time the usual cut gives the search: the limit less the check's reserve and the
    coarse scan, with no time kept for the analysis or the pass after the search (the usual cut keeps neither)."""
    model = cost_model.read(eng.quest_root)
    assert model is not None
    plan_ = cost_model.search_plan(model, float(cut["limit_s"]), planned_evaluations=20000, check_runs=10,
                                   scan_s=model.seconds("scan"), analysis_s=0.0, after_s=0.0, design=model.search_key,
                                   margin=run_estimate.SAFETY)
    assert plan_.evaluations is not None and plan_.check_reserve_s == pytest.approx(cut["check_reserve_s"], abs=0.1)
    return int(plan_.evaluations)


@pytest.mark.asyncio
async def test_a_commissioned_comparison_whose_measured_deadline_is_nothing_still_searches_only_what_fits(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The measured time leaves the search no deadline (the check and the analysis fill the limit), so the search keeps
    FI's usual cut for its time. That clock is not a reason to drop the commission's rule: the searches that fit in it are
    counted at FI's measured price, the first alternative alone when not even one search of the size a search needs fits,
    and the others are not searched, instead of every alternative getting an even share too small to leave its start."""
    eng, runner, block = await _commissioned_comparison(tmp_path)
    cut, result = await _size(eng, runner, block, monkeypatch, per_eval=3.0, finer=3.0)
    log = _log(eng)
    assert USUAL_CUT in log, "the set-up no longer leaves the measured deadline nothing"
    assert result is None and cut is not None
    assert cut.get("searches_that_fit") == 1 and runner.searches_that_fit == 1
    fitted = _usual_cut_count(eng, cut)
    assert 0 < fitted < 30
    assert cut["evaluations_per_search"] == fitted and runner.evaluations_each == fitted
    # the clock is the usual cut's, as before: no measured deadline, the check keeps its own time
    assert runner.search_deadline_s is None and "search_deadline_s" not in cut
    assert runner.check_reserve_s == pytest.approx(10 * 3.0 * run_estimate.SAFETY)
    assert "for the first of the 12 alternatives only" in log
    assert _plan_budget(eng) == (8, 2500), "plan.md is not lowered on the usual cut"
    assert not (eng.quest_root / "needs" / "STUCK.json").exists()


@pytest.mark.asyncio
async def test_a_comparison_without_a_commission_whose_measured_deadline_is_nothing_keeps_the_usual_cut(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Known negative: without a commission the same study keeps the usual cut and is not sent back. A send-back judged on
    a scan priced with no measured slowdown could stop a study that fits; the price is fixed first."""
    eng, runner, block = await _commissioned_comparison(tmp_path, commissioned=False)
    cut, result = await _size(eng, runner, block, monkeypatch, per_eval=3.0, finer=3.0)
    assert USUAL_CUT in _log(eng)
    assert result is None and cut is not None, "sent back on a deadline of nothing"
    assert "searches_that_fit" not in cut and runner.searches_that_fit is None and runner.evaluations_each is None
    assert runner.search_deadline_s is None
    assert runner.check_reserve_s == pytest.approx(10 * 3.0 * run_estimate.SAFETY)


@pytest.mark.asyncio
async def test_a_commissioned_comparison_on_the_usual_cut_that_fits_every_search_runs_as_before(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Known negative: the measured deadline is nothing (a slow check fills half the limit and the analysis the rest),
    but one evaluation is so cheap that the usual cut fits a search of each of the two alternatives: nothing is left
    unsearched and nothing is flagged as too small."""
    eng, runner, block = await _commissioned_comparison(tmp_path, alternatives=2)
    cut, result = await _size(eng, runner, block, monkeypatch, per_eval=0.01, finer=10.0)
    log = _log(eng)
    assert USUAL_CUT in log, "the set-up no longer leaves the measured deadline nothing"
    assert result is None and cut is not None
    assert _usual_cut_count(eng, cut) >= 2 * 30
    assert "searches_that_fit" not in cut and runner.searches_that_fit is None and runner.evaluations_each is None
    assert "fewer than the 30" not in log and "are not searched" not in log
    assert runner.search_deadline_s is None


@pytest.mark.asyncio
async def test_a_commissioned_comparison_whose_usual_cut_fits_nothing_past_the_scan_runs_the_first_and_says_so(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The coarse scan, priced at FI's measured cost, fills what the usual cut gives the search: no evaluation of a search
    fits FI's estimate. The first alternative still runs (its start and what the clock allows), the others are not
    searched, the study is not stopped, and the line says so plainly instead of "one search of about 0 evaluations"."""
    eng, runner, block = await _commissioned_comparison(tmp_path)
    cut, result = await _size(eng, runner, block, monkeypatch, per_eval=5.0, finer=3.0)
    log = _log(eng)
    assert USUAL_CUT in log, "the set-up no longer leaves the measured deadline nothing"
    assert result is None and cut is not None, "stopped instead of running the first alternative"
    assert _usual_cut_count(eng, cut) == 0
    assert cut.get("searches_that_fit") == 1 and runner.searches_that_fit == 1
    assert cut["evaluations_per_search"] == 0 and runner.evaluations_each == 0
    assert ("no evaluation beyond the coarse scan fits FI's estimate of the time; it runs for the first of the 12 "
            "alternatives only") in log
    assert "about 0 evaluations" not in log


async def _two_named_designs(tmp_path: Path) -> tuple[Any, Any, dict[str, Any]]:
    """The commissioned 12-alternative comparison above, with two designs the plan names (each one evaluation of every
    search, outside its budget, inside its time)."""
    eng, runner, block = await _commissioned_comparison(tmp_path)
    block["known_designs"] = [{"values": {"x": 4.0}, "source": "a corner"}, {"values": {"x": -4.0}, "source": "another"}]
    design = {**HEAT_SINK, "protocol": {"optimisation": block, "thresholds": {}}}
    (eng.quest_root / "plan.md").write_text(plan.render("a made-up search", None, design), encoding="utf-8")
    return eng, runner, block


@pytest.mark.asyncio
async def test_a_fit_smaller_than_the_designs_the_plan_names_leaves_the_search_none_of_its_own_never_a_negative_count(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FI's usual cut fits one evaluation and the plan names two designs: the search's own share is none, as the record
    of the search counts it (``_too_small`` holds it at 0), never "about -1 evaluations" in the log or ``-1`` in the cut.
    The line says plainly that nothing of the search's own fits beyond the coarse scan and the designs the plan names."""
    from core import optimisation_plan, optimise_search
    from core.run_checks import _search_floor

    eng, runner, block = await _two_named_designs(tmp_path)
    cut, result = await _size(eng, runner, block, monkeypatch, per_eval=3.8, finer=3.0)
    log = _log(eng)
    assert USUAL_CUT in log, "the set-up no longer leaves the measured deadline nothing"
    assert result is None and cut is not None
    assert cut["evaluations_per_search"] == 1 and runner.evaluations_each == 1, "the set-up no longer fits one evaluation"
    assert cut["fit"]["evaluations_per_search_that_fit"] == 0
    assert "about -1" not in log and "about 0 evaluations" not in log
    assert ("no evaluation beyond the coarse scan and the 2 designs the plan names fits FI's estimate of the time; it "
            "runs for the first of the 12 alternatives only") in log
    normalized, _why = optimisation_plan.normalize(block)
    assert _search_floor(normalized, 1, 12, True) == (1, 0, 30, 0)
    assert _search_floor(normalized, 1, 12, False) == (None, None, 30, 0)
    assert optimise_search._too_small(normalized, 1) == {"evaluations": 0, "least": 30}


@pytest.mark.asyncio
async def test_a_commission_on_the_usual_cut_that_fi_cannot_size_says_so_and_keeps_the_plan_s_number(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The usual cut's count for a commission's floor has no number (FI's cost model gives none): the run says so, as an
    unsized study does (the plan's number stands and the search is stopped at the time limit), and no floor is judged;
    never a silent fall back to an even share for every alternative."""
    real = cost_model.search_plan

    def no_count_on_the_usual_cut(*a: Any, **k: Any) -> Any:
        plan_ = real(*a, **k)
        if k.get("check_reserve_s") is None:
            return plan_
        return cost_model.SearchPlan(None, None, 0.0, plan_.check_runs, 0.0, plan_.scan_s, None, cost_model.UNKNOWN,
                                     "the timings kept are of an earlier design of this study, so no number of "
                                     "evaluations is given")

    monkeypatch.setattr(cost_model, "search_plan", no_count_on_the_usual_cut)
    eng, runner, block = await _commissioned_comparison(tmp_path)
    cut, result = await _size(eng, runner, block, monkeypatch, per_eval=3.0, finer=3.0)
    log = _log(eng)
    assert USUAL_CUT in log, "the set-up no longer leaves the measured deadline nothing"
    assert result is None and cut is not None
    assert ("FI could not work out how many evaluations the search can use in FI's usual cut (the timings kept are of an "
            "earlier design of this study, so no number of evaluations is given), so the plan's number stands and the "
            "search is stopped at the time limit") in log
    assert "searches_that_fit" not in cut and runner.searches_that_fit is None and runner.evaluations_each is None


def test_the_unsized_usual_cut_is_said_only_when_a_search_is_planned() -> None:
    """The usual cut's count has no number for a commission (here: no cost model): the reason is given only when the run
    plans search evaluations; with none planned, "the plan's number stands" would say nothing, so nothing is said."""
    from types import SimpleNamespace

    from core.run_checks import _search_clock

    block = copy.deepcopy(_SCAN_BLOCK)
    sized = SimpleNamespace(evaluations=5, deadline_s=0.0, check_runs=10, check_reserve_s=0.0)
    kw = dict(limit_s=100.0, check_s=10.0, scan_s=5.0, design="", searching=1, commissioned=True)
    planned = _search_clock(sized, None, block, searched=True, **kw)
    assert planned["usual_cut"] and planned["unsized"] == "FI's record of what was measured cannot be read", planned
    none = _search_clock(sized, None, block, searched=False, **kw)
    assert none["usual_cut"] and none["unsized"] == "" and none["floor"] is None, none


@pytest.mark.asyncio
async def test_a_send_back_whose_searches_would_have_nothing_of_their_own_says_so_never_about_0(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a commission, a comparison whose time leaves each search nothing beyond the coarse scan and the designs
    the plan names is sent back saying so, in the words the record uses for that case, never "about 0 evaluations"."""
    eng, runner, block = await _engine(tmp_path, grid={"axis0": list(range(12))},
                                       sub_studies=[{"name": "by axis0", "vary": ["axis0"], "hold": {}}])
    (eng.quest_root / "code" / "simulate.py").write_text(
        "def run_cell(cell):\n    return {'f': (cell['x'] - cell['axis0']) ** 2}\n", encoding="utf-8")
    block["known_designs"] = [{"values": {"x": 4.0}, "source": "a corner"}, {"values": {"x": -4.0}, "source": "another"}]
    design = {**HEAT_SINK, "protocol": {"optimisation": block, "thresholds": {}}}
    (eng.quest_root / "plan.md").write_text(plan.render("a made-up search", None, design), encoding="utf-8")
    cut, result = await _size(eng, runner, block, monkeypatch, per_eval=60.0)
    assert cut is None and result is not None, "the searches ran"
    fit = result["exec_result"]["too_long_fit"]
    assert fit["evaluations_per_search_that_fit"] == 0, "the set-up no longer leaves each search none of its own"
    text = result["exec_give_up_reason"]
    assert ("the search would have no evaluation beyond the coarse scan and the 2 designs the plan names for each of the "
            "12 searches it makes") in text, text
    assert "about 0 evaluations" not in text and "about 0 evaluations" not in _log(eng)
    assert "fewer than the 30 a search over a design of 1 numbers needs" in text


_TRIAL_SIM = "def run_trial(cell, trial_id, seed):\n    return {'f': cell['x'] ** 2 + 1e-9 * (seed % 7)}\n"


@pytest.mark.asyncio
async def test_a_study_with_randomness_is_sized_with_the_runs_of_the_best_design_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A simulation that draws random numbers (its entry is ``run_trial``) gets FI's check's runs of the search's best
    design again at the search's settings: the study is sized with them, at each place the check is counted (the cost
    model's check runs and its requests, what fits, and the plan's count in the record); a simulation without randomness
    (``run_cell``) is sized as before."""
    from core import optimisation_plan

    def sized(entry_code: str, name: str) -> tuple[Any, Any, dict[str, Any]]:
        async def go() -> tuple[Any, Any, dict[str, Any]]:
            eng, runner, block = await _engine(tmp_path / name)
            (eng.quest_root / "code" / "simulate.py").write_text(entry_code, encoding="utf-8")
            cut, _ = await _size(eng, runner, block, monkeypatch)
            return cost_model.read(eng.quest_root), cut, block
        return go()

    model, cut, block = await sized(_TRIAL_SIM, "trial")
    plain_model, plain_cut, _ = await sized("def run_cell(cell):\n    return {'f': cell['x'] ** 2}\n", "cell")
    plain = optimisation_plan.budget(block)["check"]
    more = optimisation_plan.fresh_runs(int(optimisation_plan.budget(block)["check_runs"]))
    assert plain_model.plan["check_runs"] == plain and model.plan["check_runs"] == plain + more
    assert plain_model.plan["check_batches"] == optimisation_plan.check_batches(block)
    assert model.plan["check_batches"] == optimisation_plan.check_batches(block, random=True) != plain_model.plan["check_batches"]
    assert plain_cut["check_runs"] == plain and cut["check_runs"] == plain + more
    assert plain_cut["fit"]["check"] == plain and cut["fit"]["check"] == plain + more


_SEARCHED_TRIAL_SIM = ("def run_trial(cell, trial_id, seed):\n"
                       "    return {'f': (cell['x'] - 1) ** 2 + 0.1 * cell['axis0'] + 1e-9 * (seed % 7)}\n")


@pytest.mark.asyncio
async def test_a_search_started_before_the_runs_again_were_counted_keeps_its_evaluations_on_resume(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An FI that did not count the check's runs of the best design again sized the study and started the search, which
    stopped before its end (its journal holds the evaluations done). Sized again on resume with those runs counted, the
    search keeps the evaluations it was started with (plan.md, so its key and its journal), and the runs again get no
    time of their own, which run.log and the record of the cut say."""
    from core import optimisation_plan, optimise
    from tests.test_optimise_runner import _Killed, _KilledAfter

    eng, runner, block = await _engine(tmp_path)
    (eng.quest_root / "code" / "simulate.py").write_text(_SEARCHED_TRIAL_SIM, encoding="utf-8")
    with monkeypatch.context() as older:
        older.setattr(optimisation_plan, "fresh_runs", lambda _check_runs: 0)
        await _size(eng, runner, block, older, finer=45.0)  # the check's finer runs cost three evaluations each
    starts, per = _plan_budget(eng)
    assert starts * per < 20000
    block["evaluation_budget"] = {"starts": starts, "per_start": per, "seconds_per_evaluation": 0.3}  # read from plan.md
    protocol = eng._protocol_block({})
    stops = {"stop_flat": bool(runner._stop_flat() if callable(runner._stop_flat) else runner._stop_flat),
             "stop_stepped": runner._stepped_repair_left(), "stop_unchanged": runner._unchanged_repair_left(),
             "stop_unread": runner._unread_repair_left()}
    with pytest.raises(_Killed):
        await optimise.run_search(_KilledAfter(6), sys.executable, eng.quest_root, "code/simulate.py", protocol,
                                  base_seed=0, timeout_s=300, **stops)
    done = len((eng.quest_root / optimise.JOURNAL).read_text(encoding="utf-8").splitlines()) - 1
    assert done > 0
    cut, _ = await _size(eng, runner, block, monkeypatch, finer=45.0)
    assert _plan_budget(eng) == (starts, per), "the search that had started was made smaller"
    block["evaluation_budget"] = {"starts": starts, "per_start": per, "seconds_per_evaluation": 0.3}  # read from plan.md

    class _Said:
        lines: list[str] = []

        def info(self, msg: str, *args: Any) -> None:
            self.lines.append(msg % args if args else msg)

        warning = info

    said = _Said()
    with pytest.raises(_Killed):
        await optimise.run_search(_KilledAfter(0), sys.executable, eng.quest_root, "code/simulate.py", protocol,
                                  base_seed=0, timeout_s=300, log=said, **stops)
    assert any("continuing the search that stopped before its end" in line for line in said.lines), said.lines
    assert "the runs of its best design again get no time of their own" in _log(eng)
    assert cut is not None and cut["runs_again_reserved"] is False and cut["resumed_search_evaluations"] == done


@pytest.mark.asyncio
async def test_a_search_started_by_this_fi_keeps_the_time_of_the_runs_again_on_resume(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A study with randomness sized by this FI (the check's runs of the best design again counted) and started, then
    sized again on resume: the search keeps its evaluations, and the check keeps the time of the runs again (the count of
    the check's runs is the same as at the first sizing); run.log and the cut record do not say they got no time."""
    from core import optimise
    from tests.test_optimise_runner import _Killed, _KilledAfter

    eng, runner, block = await _engine(tmp_path)
    (eng.quest_root / "code" / "simulate.py").write_text(_SEARCHED_TRIAL_SIM, encoding="utf-8")
    first, _ = await _size(eng, runner, block, monkeypatch, finer=45.0)
    starts, per = _plan_budget(eng)
    block["evaluation_budget"] = {"starts": starts, "per_start": per, "seconds_per_evaluation": 0.3}
    protocol = eng._protocol_block({})
    stops = {"stop_flat": bool(runner._stop_flat() if callable(runner._stop_flat) else runner._stop_flat),
             "stop_stepped": runner._stepped_repair_left(), "stop_unchanged": runner._unchanged_repair_left(),
             "stop_unread": runner._unread_repair_left()}
    with pytest.raises(_Killed):
        await optimise.run_search(_KilledAfter(6), sys.executable, eng.quest_root, "code/simulate.py", protocol,
                                  base_seed=0, timeout_s=300, **stops)
    done = len((eng.quest_root / optimise.JOURNAL).read_text(encoding="utf-8").splitlines()) - 1
    assert done > 0
    again, _ = await _size(eng, runner, block, monkeypatch, finer=45.0)
    assert _plan_budget(eng) == (starts, per), "the search that had started was made smaller"
    assert again is not None and first is not None and again["resumed_search_evaluations"] == done
    assert again["check_runs"] == first["check_runs"], "the runs again lost their place in the check's count"
    assert "runs_again_reserved" not in again
    assert "get no time of their own" not in _log(eng)
