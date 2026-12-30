"""A search is tried where a source says a better design is known (core/better_cases.py): the plan's model names such designs
once, FI computes each beside the baseline, and only where one really is better does the same search, not told of it, look for
one. Made-up studies only (the loss of a kiln at a draught); fake model."""
from __future__ import annotations

import copy
import json
import logging
import sys
from pathlib import Path
from random import Random
from typing import Any
from unittest.mock import AsyncMock

import pytest

from core import best_design_report as report
from core import better_cases as better
from core import engine_base, optimise, optimum_check, plan, rerun_from
from core import optimisation_plan as op
from core import optimise_search as search
from tests.test_optimise_runner import LocalExecutor
from tests.test_replay_misplaced_part import _setup

BLOCK: dict[str, Any] = {
    "objective": {"quantity": "loss_kw", "direction": "minimise", "unit": "kW", "meaning": "heat lost in one firing."},
    "design_variables": [{"name": "damper", "low": 0, "high": 10, "kind": "continuous"},
                         {"name": "slope", "low": 0, "high": 10, "kind": "continuous"}],
    "baseline": {"values": {"damper": 5, "slope": 5}, "source": "the kiln in use"},
    "evaluation_budget": {"starts": 3, "per_start": 40},
    "search_method": "bounded_local",
    "fixed": {"draught": 0, "brick": "red"},
}
PAPER = {"label": "1", "name": "Oduya (2019)", "text": "At a draught of 3 the kiln with damper 8.3 and slope 1.6 lost half as much."}
QUOTE = "the kiln with damper 8.3 and slope 1.6 lost half as much"


def _entry(**over: Any) -> dict[str, Any]:
    return {"values": {"damper": 8.3, "slope": 1.6}, "at": {"draught": 3}, "chosen": False, "quote": QUOTE, "source": "Oduya (2019)",
            **over}


def _block(**over: Any) -> dict[str, Any]:
    block, why = op.normalize({**copy.deepcopy(BLOCK), **over})
    assert why is None and block is not None, why
    return block


def _loss(cell: dict[str, Any]) -> dict[str, float]:
    """Best at the kiln in use with no draught; at a draught of 3, best at damper 8.3 and slope 1.6."""
    d, s = (8.3, 1.6) if cell["draught"] else (5, 5)
    return {"loss_kw": 5 + (cell["damper"] - d) ** 2 + (cell["slope"] - s) ** 2, "smoke": cell["damper"]}


def _pit(radius: float) -> Any:
    """At a draught the loss is 10 everywhere but within ``radius`` of the known design."""
    def loss(cell: dict[str, Any]) -> dict[str, float]:
        off = ((cell["damper"] - 8.3) ** 2 + (cell["slope"] - 1.6) ** 2) ** 0.5
        return {"loss_kw": 5 + off if cell["draught"] and off < radius else 10.0}
    return loss


async def _test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block: dict[str, Any], *named: dict[str, Any], loss: Any = _loss,
                seconds: Any = 0.01, limit_s: float = 1000, record: Any = None, lucky: Any = lambda cell: False,
                random: bool = False, late: Any = lambda cell, runs: False) -> tuple[dict[str, Any], list[Any]]:
    """The test as the runner makes it, on a simulation answered in this process."""
    made: list[Any] = []

    async def evaluate_many(_ex: Any, _py: Any, _root: Any, _mod: Any, _entry: Any, cells: list[Any], **kw: Any) -> list[Any]:
        out = []
        for n, cell in enumerate(cells):
            made.append((cell, kw["seed_key"]))
            took = seconds(cell) if callable(seconds) else seconds
            if late(cell, kw["runs"]):
                out.append({"stop": "time", "elapsed_s": took})
                kw["on_done"](n, out[-1], "")
                continue
            if random:  # each run its own number, no error given by the simulation
                runs = [loss(cell, (kw["seed_key"], run)) for run in range(kw["runs"])]
                out.append({"values": {"loss_kw": sum(r["loss_kw"] for r in runs) / len(runs)}, "trials": runs, "elapsed_s": took})
                kw["on_done"](n, out[-1], "")
                continue
            try:
                out.append({"values": loss(cell) if kw["seed_key"] or not lucky(cell) else {"loss_kw": 0.0}, "trials": [], "elapsed_s": took})
            except ValueError as e:
                out.append({"failed": str(e), "elapsed_s": took})
            kw["on_done"](n, out[-1], "")
        return out

    monkeypatch.setattr(optimise, "evaluate_many", evaluate_many)
    (tmp_path / "code").mkdir(exist_ok=True)
    (tmp_path / ".fi").mkdir(exist_ok=True)
    (tmp_path / "code" / "simulate.py").write_text(
        "def run_trial(cell, trial, seed):\n    return {}\n" if random else "def run_cell(cell):\n    return {}\n", encoding="utf-8")
    (tmp_path / ".fi" / better.FILE).write_text(json.dumps({"about": better.about(block), "known_designs": list(named),
                                                            "left_out": []}), encoding="utf-8")
    test = better.Test(LocalExecutor(), sys.executable, tmp_path, "code/simulate.py", {"optimisation": block}, base_seed=0,
                       env=None, log=logging.getLogger("t"), at_once=1)
    held = await test.before(limit_s)
    assert held == better.held_s(tmp_path) and held <= better.SHARE * limit_s + 1
    await test.after(record or {}, [])
    return json.loads((tmp_path / ".fi" / better.RECORD).read_text(encoding="utf-8")), made


# --- the outcomes ----------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_search_finds_a_better_design_where_one_is_known(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, made = await _test(tmp_path, monkeypatch, _block(), _entry())
    assert state["outcome"] == "found" and state["values"]["best"]["value"] < 5.1
    # the search is never told of the design: it is computed once before the search and once after it, on other seeds
    here = [k for c, k in made if (c["damper"], c["slope"]) == (8.3, 1.6)]
    assert len(here) == 2 and here[0] == "" and here[1]
    [(first, _), (second, _)] = [m for m in made if m[1]][:2]
    assert (first["damper"], second["damper"]) == (8.3, 5)
    said, left = better.said(tmp_path, _block())
    assert said.startswith("Where Oduya (2019) reports a better design (at draught = 3), the same search, not told of it, found one:")
    assert "against 5 for that design and 27.45 for the baseline, in kW." in said and left == [] and not better.missed(tmp_path)
    assert all(c["draught"] == 3 for c, _k in made)


@pytest.mark.asyncio
async def test_a_design_not_as_good_as_the_known_one_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def loss(cell: dict[str, Any]) -> dict[str, float]:
        return {"loss_kw": 1.0 if (cell["damper"], cell["slope"]) == (8.3, 1.6) else _loss(cell)["loss_kw"]}

    state, _made = await _test(tmp_path, monkeypatch, _block(), _entry(), loss=loss)
    assert state["outcome"] == "found_less" and "but not as good as that one" in better.said(tmp_path, _block())[0]
    assert not better.missed(tmp_path)


@pytest.mark.asyncio
async def test_a_search_too_small_to_find_it_is_said_to_miss_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small = _block(evaluation_budget={"starts": 1, "per_start": 6})
    state, _made = await _test(tmp_path, monkeypatch, small, _entry(), loss=_pit(2.0))
    assert state["outcome"] == "missed" and better.missed(tmp_path)
    said = better.said(tmp_path, small)[0]
    assert "did not find one" in said and "does not show that nothing better exists" in said
    # it takes the claim's evidence down and is in the study's one line; the study itself goes on
    for name, text in (("results/best_design.json", "{}"), ("raw/optimisation_ledger.jsonl", ""),
                       ("needs/OPTIMUM_CHECK.json", '{"finished": true, "checks": {}}')):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    gaps = optimum_check.evidence_gaps(tmp_path, {"optimisation": small})
    assert any("did not find a better design at a setting where one is known" in g for rung in gaps.values() for g in rung)
    # the same problem with a search of a fair size
    (tmp_path / "fair").mkdir()
    fair = _block(evaluation_budget={"starts": 20, "per_start": 40}, search_method="global_then_local")
    state, _made = await _test(tmp_path / "fair", monkeypatch, fair, _entry(), loss=_pit(2.0))
    assert state["outcome"] == "found"


@pytest.mark.asyncio
async def test_a_lucky_number_at_the_top_of_the_search_does_not_hide_what_it_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first of the search's designs is a number that new evaluations do not repeat: its other best designs are judged
    too, as FI's check of a study's own search judges them."""
    state, _made = await _test(tmp_path, monkeypatch, _block(), _entry(), lucky=lambda c: c["slope"] > 8)
    assert state["outcome"] == "found" and state["best"]["slope"] < 3


@pytest.mark.asyncio
async def test_an_invented_case_only_says_it_was_not_better(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, made = await _test(tmp_path, monkeypatch, _block(), _entry(at={}))
    assert state["outcome"] == "not_better" and len(made) == 2, "two evaluations and no search"
    assert "was not better than the baseline here" in better.said(tmp_path, _block())[0]


@pytest.mark.asyncio
async def test_a_design_that_breaks_a_limit_of_the_study_is_not_better(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    limited = _block(constraints=[{"quantity": "smoke", "limit": "<= 6"}])
    state, _made = await _test(tmp_path, monkeypatch, limited, _entry())
    assert state["outcome"] == "not_better" and "which breaks a limit" in better.said(tmp_path, limited)[0]


@pytest.mark.asyncio
async def test_no_time_for_a_search_there_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, made = await _test(tmp_path, monkeypatch, _block(), _entry(), seconds=30.0)
    assert state["outcome"] == "not_tested" and len(made) == 2
    said = better.said(tmp_path, _block())[0]
    assert "FI's own evaluation agrees" in said and "did not fit the time allowed" in said
    assert state["held_s"] < 100, "the study's search keeps the time"


@pytest.mark.asyncio
async def test_a_slow_simulation_is_searched_at_coarser_numerical_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = _block(numerical_settings={"samples": {"search": 6400, "check": [12800], "finer": "larger"}})
    state, made = await _test(tmp_path, monkeypatch, block, _entry(), seconds=lambda c: c["samples"] / 1600)
    assert state["outcome"] == "found" and state["coarser"]["samples"] < 6400
    assert "at coarser numerical settings than the study" in better.said(tmp_path, block)[0]
    assert {c["samples"] for c, k in made if k} == {6400}, "what is said is judged at the study's own settings"


@pytest.mark.asyncio
async def test_a_case_that_cannot_be_computed_changes_nothing_but_a_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(cell: dict[str, Any]) -> dict[str, float]:
        raise ValueError("no such draught")

    state, _made = await _test(tmp_path, monkeypatch, _block(), _entry(), loss=broken)
    assert state["outcome"] == "not_computed" and "could not be compared with the baseline here" in better.said(tmp_path, _block())[0]
    for wrong in ({"at": {"colour": 3}}, {"at": {"brick": "blue"}}, {"values": {"damper": 7}}):
        state, made = await _test(tmp_path, monkeypatch, _block(), _entry(**wrong))
        assert state["outcome"] == "not_computed" and not made
    state, made = await _test(tmp_path, monkeypatch, _block(), _entry(values={"damper": 5, "slope": 5}))
    assert not made and "is the baseline itself" in better.said(tmp_path, _block())[0]


@pytest.mark.asyncio
async def test_a_resumed_study_computes_nothing_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, made = await _test(tmp_path, monkeypatch, _block(), _entry())
    again, more = await _test(tmp_path, monkeypatch, _block(), _entry())
    assert again == state and made and not more
    # cut short during its search: what was evaluated is used again
    record = tmp_path / ".fi" / better.RECORD
    record.write_text(json.dumps({k: v for k, v in state.items() if k not in ("outcome", "values", "best")}
                                 | {"values": state["computed"][0]["values"]}), encoding="utf-8")
    again, more = await _test(tmp_path, monkeypatch, _block(), _entry())
    assert again["outcome"] == "found" and not more
    # another simulation is another test
    (tmp_path / "code" / "other.py").write_text("X = 1\n", encoding="utf-8")
    assert (await _test(tmp_path, monkeypatch, _block(), _entry()))[1]


def test_a_setting_every_evaluation_goes_through_is_held_at_the_known_one() -> None:
    block = _block(in_each_run={"draught": [0, 1, 3]}, fixed={"brick": "red"})
    case = better.case_of(_entry(), block)
    assert case["block"]["in_each_run"] == {"draught": [3]} and case["level"] is None and case["at"] == {"draught": 3}


def test_a_range_too_narrow_for_the_known_design_is_widened_for_the_test_alone() -> None:
    narrow = [{"name": "damper", "low": 4, "high": 6, "kind": "continuous"}, BLOCK["design_variables"][1]]
    block = _block(design_variables=narrow)
    case = better.case_of(_entry(), block)
    assert case["widened"] == {"damper": [4, 8.3]} and case["block"]["design_variables"][0]["high"] == 8.3
    assert better.in_plan(block, [_entry()], "") == {} and block["design_variables"][0]["high"] == 6


def _noise(cell: dict[str, Any], run: Any) -> dict[str, float]:
    """Every design is worth the same; a run differs by chance alone."""
    return {"loss_kw": 10 + Random(json.dumps([cell, run], sort_keys=True)).gauss(0, 1)}


@pytest.mark.asyncio
async def test_a_difference_by_chance_is_not_a_better_design(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A simulation that draws random numbers, runs each design once and gives no error of its own: one run of two designs always
    makes one of them the better one, so both are run again until their spread is known."""
    said = []
    for n in range(12):
        (tmp_path / str(n)).mkdir()
        state, _made = await _test(tmp_path / str(n), monkeypatch, _block(baseline={"values": {"damper": 5, "slope": n / 2}}),
                                   _entry(), loss=_noise, random=True)
        said.append(state["outcome"])
        assert state["values"]["named"]["error"] and state["values"]["baseline"]["error"]
    assert said.count("not_better") >= 11, said
    (tmp_path / "real").mkdir()
    state, made = await _test(tmp_path / "real", monkeypatch, _block(), _entry(), random=True, loss=lambda cell, run: {
        "loss_kw": _loss(cell)["loss_kw"] + _noise(cell, run)["loss_kw"] / 10})
    assert state["outcome"] == "found" and state["values"]["best"]["error"]


@pytest.mark.asyncio
async def test_better_is_by_more_than_the_study_counts_as_better(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = _block(improvement_tolerance={"value": 0.9, "mode": "relative"})
    state, made = await _test(tmp_path, monkeypatch, block, _entry())
    assert state["outcome"] == "not_better" and len(made) == 2  # 5 kW against 27.45 kW: 82 % less, where 90 % counts
    assert "by as much as the study asks" in better.said(tmp_path, block)[0]


@pytest.mark.asyncio
async def test_the_study_gives_up_only_the_time_the_test_needs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, made = await _test(tmp_path, monkeypatch, _block(), _entry(), limit_s=100_000)
    assert state["outcome"] == "found" and state["held_s"] < 60, "120 evaluations of 0.01 s do not hold 20,000 s of the search"


@pytest.mark.asyncio
async def test_a_study_whose_searches_had_less_than_the_test_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The test ran the plan's whole budget; the study's own searches ran out of time before it."""
    cut = {"evaluations": {"search": 7, "stopped_because": "time"}}
    await _test(tmp_path, monkeypatch, _block(), _entry(), record=cut)
    assert "ran out of time after 7" in better.said(tmp_path, _block())[0]
    (tmp_path / "many").mkdir()
    levels = [{"level": {"brick": b}, "evaluations": n, "stopped_because": why} for b, n, why in (
        ("red", 7, "time"), ("blue", 120, "budget"), ("grey", 9, "converged"), ("white", 0, "not_searched_time"))]
    await _test(tmp_path / "many", monkeypatch, _block(), _entry(), record={"compared": {"levels": levels}, **cut})
    assert "1 of the study's own 3 searches ran out of time before that many" in better.said(tmp_path / "many", _block())[0]
    (tmp_path / "whole").mkdir()
    await _test(tmp_path / "whole", monkeypatch, _block(), _entry(), record={
        "evaluations": {"search": 90, "stopped_because": "converged"}})
    assert "ran out of time" not in better.said(tmp_path / "whole", _block())[0]


@pytest.mark.asyncio
async def test_a_design_only_the_time_kept_from_being_computed_is_said_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, _made = await _test(tmp_path, monkeypatch, _block(), _entry(), late=lambda cell, runs: cell["damper"] == 8.3)
    said = better.said(tmp_path, _block())[0]
    assert state["outcome"] == "not_computed" and said.startswith("Oduya (2019) reports") and "in the time allowed" in said


@pytest.mark.asyncio
async def test_a_known_design_that_is_not_better_again_names_only_its_own_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, _made = await _test(tmp_path, monkeypatch, _block(), _entry(), lucky=lambda c: c["damper"] == 8.3, loss=lambda c: {"loss_kw": 10.0})
    assert state["outcome"] == "not_better"
    assert "(loss_kw 10 for that design, 10 for the baseline, in kW)" in better.said(tmp_path, _block())[0]


@pytest.mark.asyncio
async def test_a_design_the_plan_gives_the_search_is_no_test_of_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A person's plan may name the design itself (``known_designs``): the study's own search then starts from it."""
    block = _block(fixed={"draught": 3, "brick": "red"}, known_designs=[{"values": {"damper": 8.3, "slope": 1.6}}])
    state, _made = await _test(tmp_path, monkeypatch, block, _entry(at={}))
    assert state["outcome"] == "not_tested" and "the plan itself gives the search that design" in better.said(tmp_path, block)[0]


@pytest.mark.asyncio
async def test_a_search_there_that_time_ended_is_not_said_to_miss_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block, calls = _block(), []
    state, _made = await _test(tmp_path, monkeypatch, block, _entry(), loss=_pit(0.01),
                               late=lambda cell, runs: calls.append(1) or len(calls) == 31)
    assert state["outcome"] == "not_tested" and not better.missed(tmp_path)
    assert "did not run to its end" in better.said(tmp_path, block)[0]


def test_a_whole_number_the_answer_writes_as_a_decimal_is_given_as_one() -> None:
    at = better.case_of(_entry(at={"draught": 3.0}), _block())["block"]["fixed"]["draught"]
    assert at == 3 and isinstance(at, int)


@pytest.mark.asyncio
async def test_a_test_that_cannot_be_set_up_does_not_stop_the_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    await _test(tmp_path, monkeypatch, _block(), _entry())
    monkeypatch.setattr(optimise, "_run_key", lambda *a: 1 / 0)
    test = better.Test(LocalExecutor(), sys.executable, tmp_path, "code/simulate.py", {"optimisation": _block()}, base_seed=0,
                       env=None, log=None, at_once=1)
    assert not test.active and await test.before(100) == 0


# --- in the study's own search --------------------------------------------------------------------------------------


GRID = {"grid": {"draught": [0, 1, 3]}, "search_at_each": ["draught"]}


def test_a_setting_the_study_searches_is_searched_first() -> None:
    block = _block(**GRID)
    assert better.in_plan(block, [_entry()], "") == {"search_first": {"draught": 3}}
    asked: list[Any] = []

    def evaluate(cell: dict[str, Any]) -> dict[str, float]:
        asked.append(cell["draught"])
        return _loss(cell)

    search.run_sync(_block(**GRID, search_first={"draught": 3}), evaluate, seed=0)
    assert asked[0] == 3 and set(asked) == {0, 1, 3}


def test_a_range_a_person_gave_is_never_widened() -> None:
    narrow = [{"name": "damper", "low": 4, "high": 6, "kind": "continuous"}, BLOCK["design_variables"][1]]
    block = _block(**GRID, design_variables=narrow)
    change = better.in_plan(block, [_entry()], "Which kiln loses the least heat?")
    assert change["design_variables"][0]["high"] == 8.3 and "`damper` to 4 to 8.3" in change["said"]
    assert "design_variables" not in better.in_plan(block, [_entry()], "Which kiln with a damper from 4 to 6 loses the least?")
    row = _block(**GRID, design_variables=[{"name": "damper", "shape": [2], "low": [4, 4], "high": [6, 7], "kind": "continuous"}],
                 baseline={"values": {"damper": [5, 5]}, "source": "the kiln in use"})
    entry = _entry(values={"damper": [8.3, 5]})
    assert better.in_plan(row, [entry], "Which kiln?")["design_variables"][0]["high"] == [8.3, 7]
    assert "design_variables" not in better.in_plan(row, [entry], "Which kiln with its second damper up to 7?")


@pytest.mark.asyncio
async def test_a_design_outside_a_range_a_person_gave_is_not_said_to_be_missed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The study's own search ran at that setting, in a range that does not hold the source's design: not a failing of the search."""
    narrow = [{"name": "damper", "low": 4, "high": 6, "kind": "continuous"}, BLOCK["design_variables"][1]]
    block = _block(design_variables=narrow, fixed={"draught": 3, "brick": "red"})
    state, _made = await _test(tmp_path, monkeypatch, block, _entry(at={}), loss=_pit(1.0),
                               record={"best": None, "evaluations": {"search": 120, "stopped_because": "budget"}})
    assert state["outcome"] == "not_tested" and not better.missed(tmp_path)
    assert "outside the ranges the study searched" in better.said(tmp_path, block)[0]


def test_a_lowest_value_of_zero_a_person_gave_is_kept() -> None:
    block, entry = _block(**GRID), _entry(values={"damper": -2, "slope": 1.6})
    assert better.in_plan(block, [entry], "Which kiln loses the least heat?")["design_variables"][0]["low"] == -2
    assert "design_variables" not in better.in_plan(block, [entry], "Which kiln with a damper of at least 0 loses the least?")


@pytest.mark.asyncio
async def test_a_design_the_search_found_that_fails_when_computed_again_is_no_miss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: set[Any] = set()

    def loss(cell: dict[str, Any]) -> dict[str, float]:
        key = (cell["damper"], cell["slope"])
        if key in seen and key not in ((8.3, 1.6), (5, 5)):
            raise ValueError("no convergence")
        seen.add(key)
        return _loss(cell)

    state, _made = await _test(tmp_path, monkeypatch, _block(), _entry(), loss=loss)
    assert state["outcome"] == "not_tested" and not better.missed(tmp_path)
    assert "could not be computed again" in better.said(tmp_path, _block())[0]


@pytest.mark.asyncio
async def test_the_test_at_a_setting_the_study_searches_takes_no_more_than_its_share(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = _block(fixed={"draught": 3, "brick": "red"})
    state, _made = await _test(tmp_path, monkeypatch, block, _entry(at={}), seconds=9.0, limit_s=100)  # 5 designs again: 45 s
    assert state["outcome"] == "not_tested" and state["held_s"] <= 20
    assert "did not fit the time allowed" in better.said(tmp_path, block)[0]


SIMULATE = '''
import os, uuid


def run_cell(cell):
    os.makedirs(r"__COUNT__", exist_ok=True)
    open(os.path.join(r"__COUNT__", uuid.uuid4().hex), "w").close()
    d, s = (8.3, 1.6) if cell["draught"] else (5, 5)
    return {"loss_kw": 5 + (cell["damper"] - d) ** 2 + (cell["slope"] - s) ** 2}
'''
ANALYSIS = ("import json, os\nbest = json.load(open(os.environ['FI_BEST_DESIGN']))\n"
            "print('RESULT_JSON: ' + json.dumps({'best': best['best']['objective']}))\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("over", [{}, {**GRID, "search_first": {"draught": 3}}])
async def test_a_whole_run_reports_the_test_and_keeps_it_out_of_its_results(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, over: dict[str, Any]) -> None:
    count = tmp_path / "count"
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / ".fi").mkdir()
    (root / "code" / "simulate.py").write_text(SIMULATE.replace("__COUNT__", str(count)), encoding="utf-8")
    (root / "code" / "experiment.py").write_text(ANALYSIS, encoding="utf-8")
    # (without the grid, a search large enough for processes that stay open, core/search_workers.py)
    block = _block(evaluation_budget={"starts": 1, "per_start": 25} if over else {"starts": 3, "per_start": 40}, **over)
    opened: list[Any] = []
    begin = better.Test._open
    monkeypatch.setattr(better.Test, "_open", lambda self, *a: (begin(self, *a), opened.append(self.workers))[0])
    (root / ".fi" / better.FILE).write_text(json.dumps(
        {"about": better.about(block), "known_designs": [_entry()], "left_out": [
            {"case": "A kiln with two chimneys lost less", "why": "This search has one chimney", "source": "Oduya (2019)"}]}),
        encoding="utf-8")

    async def run() -> dict[str, Any]:
        runner = optimise.OptimisationRunner(LocalExecutor(), quest_root=root, protocol={"optimisation": block},
                                             simulate=root / "code" / "simulate.py", analysis=root / "code" / "experiment.py",
                                             at_once=2)
        result = await runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=900)
        assert result.returncode == 0, result.stderr
        return json.loads((root / ".fi" / better.RECORD).read_text(encoding="utf-8"))

    state = await run()
    assert state["outcome"] == "found", state
    assert over or len(opened) == 2 and opened[-1].evaluated > 20 and not opened[-1].wrong
    evaluated = len(list(count.iterdir()))
    text = report.section(root, block)
    assert "**Could this search find a better design?** Where Oduya (2019) reports a better design (at draught = 3)" in text
    assert "Not covered by this search (Oduya (2019)): A kiln with two chimneys lost less. This search has one chimney." in text
    monkeypatch.setattr(report, "search_block", lambda _root: block)
    assert any("same search, not told of it" in s for s in report.account_parts(root)[0])
    if not over:  # the study is at no draught, where nothing beats the kiln in use: no record of it holds the test's search
        rows = (root / "raw" / "optimisation_ledger.jsonl").read_text(encoding="utf-8")
        assert '"draught": 3' not in rows and "reports" not in report.section(root, block).split("**Could")[0]
    assert (await run()) == state and len(list(count.iterdir())) == evaluated


# --- the question ---------------------------------------------------------------------------------------------------


def _answer(*named: dict[str, Any], left_out: Any = ()) -> dict[str, Any]:
    return {"known_designs": [{**n, "source": "[1]"} for n in named], "left_out": list(left_out)}


STATE = {"topic": "Which kiln loses the least heat?", "iteration": 0, "literature": [
    {"content": PAPER["text"], "metadata": {"title": "Kilns", "authors": ["Ada Oduya"], "year": 2019, "doi": "10.1/kiln"}}]}


def _engine(tmp_path: Path, answers: list[Any], **over: Any) -> tuple[Any, list[str]]:
    eng, _asked, _paused = _setup(tmp_path, [])
    asked: list[str] = []

    async def chat(messages: list[dict[str, str]], **kw: Any) -> str:
        asked.append(messages[-1]["content"])
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return json.dumps(answer)

    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=chat)})()
    design = {"study_type": "find_best_design", "title": "Kiln", "hypothesis": "h", "method": "Simulate the kiln.",
              "protocol": {"optimisation": {**copy.deepcopy(BLOCK), **over}, "metrics": [
                  {"id": "loss_kw", "label": "Loss", "kind": "mean", "estimand": "loss of a firing", "unit": "a firing"}]}}
    plan.plan_path(eng.quest_root).write_text(plan.render(STATE["topic"], {}, design), encoding="utf-8")
    return eng, asked


@pytest.mark.asyncio
async def test_the_sources_are_asked_about_once_and_the_plan_searches_there_first(tmp_path: Path) -> None:
    made_up = {**_entry(), "quote": "a kiln with no loss at all"}
    eng, asked = _engine(tmp_path, [_answer(_entry(), made_up)], **GRID)
    design, sha = await eng._ask_better_cases(STATE, *eng._design_from_plan())
    assert design["protocol"]["optimisation"]["search_first"] == {"draught": 3}
    assert PAPER["text"] in asked[0] and "loss_kw" in asked[0] and "$" not in asked[0]
    answer = better.load(eng.fi_dir)
    assert [e["source"] for e in answer["known_designs"]] == ["Oduya (2019)"], "a quote in no source is not used"
    again, _sha = await eng._ask_better_cases(STATE, design, sha)
    assert again == design and len(asked) == 1
    assert better.FILE in "".join(rerun_from._PLAN_LOOK)


@pytest.mark.asyncio
async def test_a_failed_question_leaves_the_plan_and_is_said(tmp_path: Path) -> None:
    eng, asked = _engine(tmp_path, [RuntimeError("no answer"), {"known_designs": "none"}, _answer()])
    before = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    for _ in range(2):
        await eng._ask_better_cases(STATE, *eng._design_from_plan())
        assert "could not ask" in better.said(eng.quest_root, _block())[0]
    assert plan.plan_path(eng.quest_root).read_text(encoding="utf-8") == before
    await eng._ask_better_cases(STATE, *eng._design_from_plan())
    assert "FI found no design in the sources" in better.said(eng.quest_root, _block())[0]
    await eng._ask_better_cases(STATE, *eng._design_from_plan())
    assert len(asked) == 3


@pytest.mark.asyncio
async def test_a_plan_a_person_wrote_and_a_study_with_no_source_keep_their_search(tmp_path: Path) -> None:
    eng, asked = _engine(tmp_path, [_answer(_entry())], **GRID)
    design, sha = eng._design_from_plan()
    assert (await eng._ask_better_cases({**STATE, "literature": []}, design, sha))[0] == design and not asked
    plan.record_version(eng.quest_root, plan.plan_path(eng.quest_root).read_text(encoding="utf-8"), by="user", note="mine")
    assert (await eng._ask_better_cases(STATE, design, sha))[0] == design and len(asked) == 1
    assert better.load(eng.fi_dir)["known_designs"], "FI still computes it when the study runs"


def test_the_question_is_the_one_tried_on_stored_studies() -> None:
    asked = better.prompt(engine_base._load_prompts()["plan_better_cases"], {"method": "Simulate the kiln."}, _block(), "Which?",
                          [PAPER])
    assert "[1] " + PAPER["text"] in asked and "known_designs" in asked and '"draught": 0' in asked


def test_a_source_is_named_by_its_authors_or_its_title() -> None:
    assert better.source_name({"authors": ["Ada Oduya", "Lin, B.", "C. Rey"], "year": "2020-01"}) == "Oduya et al. (2020)"
    assert better.source_name({"title": " A  kiln "}) == '"A kiln"'
