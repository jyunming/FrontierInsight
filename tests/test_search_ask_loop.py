"""The plan step's request for a search block stops asking when the plan was refused for something other than the block,
quotes the reader's reason in the next request when it was the block, and does not say a search was completed when it
never was. Fake model only; neutral made-up names (see tests/test_search_block_converges.py for the plan used)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from core import plan
from core.engine_base import _PlanBeyondTheBlock
from tests.test_replay_misplaced_part import STATE, _setup
from tests.test_search_block_converges import BASE, _reply
from tests.test_search_controls import _plan_without_a_block

BEYOND = "the plan with your block in it cannot be read: `protocol.thresholds` entry 1: not a number"


def _raiser(error: Exception, seen: list[str]) -> Any:
    def keep(before_text: str, answer: dict[str, Any]) -> str | None:
        seen.append("kept")
        raise error

    return keep


@pytest.mark.asyncio
async def test_a_plan_refused_for_something_other_than_the_block_is_not_asked_again(tmp_path: Path) -> None:
    """Before: the same refusal cost a second request (and, as FI's own notes changed the plan's hash, a fresh pair of
    requests at each later step). Now: one request, and no more for as long as the plan's design block is the same."""
    eng, asked, _paused = _setup(tmp_path, [_reply(BASE), _reply(BASE), _reply(BASE)])
    seen: list[str] = []
    eng._keep_only_the_search = _raiser(_PlanBeyondTheBlock(BEYOND), seen)  # type: ignore[method-assign]
    design, sha = eng._design_from_plan()
    await eng._ask_plan_for_the_search(STATE, design, sha)
    assert len(asked) == 1, "one request, not two"
    record = json.loads((eng.fi_dir / "search_block_asked.json").read_text(encoding="utf-8"))
    assert record["outcome"] == "refused beyond the block" and "not a number" in record["problem"]
    # FI's own note in plan.md changes the plan's hash but not its design block: still not asked
    path = plan.plan_path(eng.quest_root)
    path.write_text(path.read_text(encoding="utf-8") + "\n\nA note FI wrote beside the plan.\n", encoding="utf-8")
    design, sha = eng._design_from_plan()
    await eng._ask_plan_for_the_search(STATE, design, sha)
    assert len(asked) == 1
    log = (eng.fi_dir / "run.log").read_text(encoding="utf-8")
    assert "FI does not ask the plan's model for the search again" in log and "not a number" in log


@pytest.mark.asyncio
async def test_a_plan_whose_design_changed_since_that_refusal_is_asked_again(tmp_path: Path) -> None:
    eng, asked, _paused = _setup(tmp_path, [_reply(BASE), _reply(BASE)])
    eng._keep_only_the_search = _raiser(_PlanBeyondTheBlock(BEYOND), [])  # type: ignore[method-assign]
    design, sha = eng._design_from_plan()
    await eng._ask_plan_for_the_search(STATE, design, sha)
    path = plan.plan_path(eng.quest_root)
    changed = path.read_text(encoding="utf-8").replace("hypothesis:", "hypothesis: (reworded)", 1)
    assert changed != path.read_text(encoding="utf-8")
    path.write_text(changed, encoding="utf-8")
    design, sha = eng._design_from_plan()
    await eng._ask_plan_for_the_search(STATE, design, sha)
    assert len(asked) == 2


@pytest.mark.asyncio
async def test_known_positive_a_refused_block_is_still_asked_again_with_the_readers_reason(tmp_path: Path) -> None:
    """The refusal of the block itself keeps its second request, and that request quotes the reader's reason."""
    bad = copy.deepcopy(BASE)
    bad["constraints"] = [{"quantity": "loss", "max": 3}]
    eng, asked, _paused = _setup(tmp_path, [_reply(bad), _reply(bad)])
    design, sha = eng._design_from_plan()
    await eng._ask_plan_for_the_search(STATE, design, sha)
    assert len(asked) >= 2 and "you wrote `max`" in asked[1]


@pytest.mark.asyncio
async def test_the_retry_after_a_refusal_of_the_plan_quotes_the_reason(tmp_path: Path) -> None:
    eng, asked, _paused = _setup(tmp_path, [_reply(BASE), _reply(BASE)])
    # a plan with no block at all (the fixture's own block is unreadable, which would ask for its faulted paths instead)
    plan.plan_path(eng.quest_root).write_text(_plan_without_a_block([]), encoding="utf-8")
    (eng.fi_dir / "search_refused.json").unlink(missing_ok=True)
    eng._keep_only_the_search = _raiser(ValueError("the plan with your block in it cannot be read: marker_reason"), [])  # type: ignore[method-assign]
    design, sha = eng._design_from_plan()
    await eng._ask_plan_for_the_search(STATE, design, sha)
    assert len(asked) == 2 and "marker_reason" not in asked[0] and "marker_reason" in asked[1]


@pytest.mark.asyncio
async def test_a_search_that_was_never_completed_is_not_logged_as_completed(tmp_path: Path) -> None:
    eng, asked, _paused = _setup(tmp_path, [])
    design, sha = eng._design_from_plan()
    await eng._ask_again_for_a_search_lost_since(STATE, design, sha)
    log = (eng.fi_dir / "run.log").read_text(encoding="utf-8")
    assert "the plan still has no search FI can run" in log
    assert "after its search was completed" not in log


# --- a fix may be written at a place FI's own reason names, not only at the refused path --------------------------------

def _scans_a_setting_that_is_not_held(tmp_path: Path) -> Any:
    """A plan whose search block scans ``fin_counts``, which FI cannot tell from a typo of the design variable ``fin_count``:
    FI refuses the block and keeps it whole beside its faults, as in the live quest."""
    from tests.test_plan_optimisation import BLOCK
    from tests.test_search_block_asked import _with_block

    eng, _asked, _paused = _setup(tmp_path, [])
    block = copy.deepcopy(BLOCK)
    block["grid"] = {"fin_count": [10, 20], "fin_counts": [0.01, 0.05]}
    path = plan.plan_path(eng.quest_root)
    path.write_text(_with_block(path.read_text(encoding="utf-8"), block), encoding="utf-8")
    return eng


def _refused_for_fin_counts(tmp_path: Path) -> tuple[Any, str]:
    eng = _scans_a_setting_that_is_not_held(tmp_path)
    text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    from core import optimisation_plan as op

    block = copy.deepcopy(plan.raw_design_block(text)["protocol"]["optimisation"])
    faults = op.block_faults(block)[1]
    assert [f.path for f in faults] == ["protocol.optimisation.grid.fin_counts"]
    assert faults[0].also == ("protocol.optimisation.fixed.fin_counts",)
    eng._keep_search_refused(block, faults, text)
    return eng, text


def test_the_request_names_the_place_the_reason_tells_the_model_to_write(tmp_path: Path) -> None:
    eng, _text_ = _refused_for_fin_counts(tmp_path)
    request = eng._path_only_search_request(eng._search_refused())
    assert "You may also write `protocol.optimisation.fixed.fin_counts`" in request


def test_a_fix_at_the_held_fixed_entry_the_reason_names_is_placed(tmp_path: Path) -> None:
    eng, text = _refused_for_fin_counts(tmp_path)
    answer = {"protocol": {"fixes": {"protocol.optimisation.fixed.fin_counts": 0.01}}}
    out = eng._keep_only_the_search(text, answer)
    assert out is not None
    block = plan.raw_design_block(out)["protocol"]["optimisation"]
    assert block["fixed"]["fin_counts"] == 0.01 and block["fixed"]["heat_load_W"] == 40
    assert block["grid"]["fin_counts"] == [0.01, 0.05]


def test_the_held_fixed_entry_is_created_when_the_block_has_none(tmp_path: Path) -> None:
    from core import optimisation_plan as op
    from tests.test_plan_optimisation import BLOCK
    from tests.test_search_block_asked import _with_block

    eng, _asked, _paused = _setup(tmp_path, [])
    block = {k: v for k, v in copy.deepcopy(BLOCK).items() if k != "fixed"}
    block["grid"] = {"fin_counts": [0.01, 0.05]}
    path = plan.plan_path(eng.quest_root)
    text = _with_block(path.read_text(encoding="utf-8"), block)
    path.write_text(text, encoding="utf-8")
    eng._keep_search_refused(block, op.block_faults(block)[1], text)
    placed = eng._keep_only_the_search(text, {"protocol": {"fixes": {"protocol.optimisation.fixed.fin_counts": 0.01}}})
    assert placed is not None
    assert plan.raw_design_block(placed)["protocol"]["optimisation"]["fixed"] == {"fin_counts": 0.01}


def test_a_fix_with_no_value_never_takes_a_compared_setting_out(tmp_path: Path) -> None:
    """A model answered a refused scan with null at its path (meaning "take it out"): that would drop a compared setting
    the commission may require, so it is not used and the setting is asked about again."""
    eng, text = _refused_for_fin_counts(tmp_path)
    with pytest.raises(ValueError, match="none of the asked paths"):
        eng._keep_only_the_search(text, {"protocol": {"fixes": {"protocol.optimisation.grid.fin_counts": None}}})


def test_a_fix_at_an_unrelated_place_is_still_not_used(tmp_path: Path) -> None:
    eng, text = _refused_for_fin_counts(tmp_path)
    with pytest.raises(ValueError, match="none of the asked paths"):
        eng._keep_only_the_search(text, {"protocol": {"fixes": {"protocol.optimisation.fixed.other": 1,
                                                                 "protocol.optimisation.evaluation_budget": {"starts": 1}}}})


def _listed_twice(tmp_path: Path) -> tuple[Any, str]:
    """The live quest's whole shape: ``level`` scanned in ``grid`` without a held value, and listed again under
    ``in_each_run``."""
    from tests.test_plan_optimisation import BLOCK
    from tests.test_search_block_asked import _with_block
    from core import optimisation_plan as op

    eng, _asked, _paused = _setup(tmp_path, [])
    block = copy.deepcopy(BLOCK)
    block["grid"] = {"fin_count": [10, 20], "level": [0.01, 0.05]}
    block["in_each_run"] = {"level": [0.01, 0.05]}
    path = plan.plan_path(eng.quest_root)
    path.write_text(_with_block(path.read_text(encoding="utf-8"), block), encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    raw = copy.deepcopy(plan.raw_design_block(text)["protocol"]["optimisation"])
    faults = op.block_faults(raw)[1]
    assert "protocol.optimisation.in_each_run.level" in [f.path for f in faults]
    eng._keep_search_refused(raw, faults, text)
    return eng, text


def test_a_second_copy_of_a_setting_can_be_taken_out_and_the_setting_stays_compared(tmp_path: Path) -> None:
    """A live plan listed a compared setting both in ``grid`` and in ``in_each_run``; the model wrote null for the second
    copy four times and every answer was refused. A null for that copy now takes it out; the setting stays in ``grid``."""
    eng, text = _listed_twice(tmp_path)
    request = eng._path_only_search_request(eng._search_refused())
    assert "which takes this copy out" in request
    out = eng._keep_only_the_search(text, {"protocol": {"fixes": {
        "protocol.optimisation.in_each_run.level": None}}})
    assert out is not None
    block = plan.raw_design_block(out)["protocol"]["optimisation"]
    assert "level" not in (block.get("in_each_run") or {})
    assert block["grid"]["level"] == [0.01, 0.05]
    from core import optimisation_plan as op

    read, faults = op.block_faults(block)
    assert faults == [] and read["fixed"]["level"] == 0.05, "the block is readable, and FI holds the setting itself"


def _in_two_places(tmp_path: Path, **parts: Any) -> tuple[Any, str]:
    """A search block with ``level`` gone through in every evaluation and standing in another part too (``parts``)."""
    from tests.test_plan_optimisation import BLOCK
    from tests.test_search_block_asked import _with_block
    from core import optimisation_plan as op

    eng, _asked, _paused = _setup(tmp_path, [])
    block = copy.deepcopy(BLOCK)
    block["in_each_run"] = {"level": [0.01, 0.05]}
    block.update(copy.deepcopy(parts))
    path = plan.plan_path(eng.quest_root)
    path.write_text(_with_block(path.read_text(encoding="utf-8"), block), encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    raw = copy.deepcopy(plan.raw_design_block(text)["protocol"]["optimisation"])
    eng._keep_search_refused(raw, op.block_faults(raw)[1], text)
    return eng, text


IN_RUN, HELD, SCAN = (f"protocol.optimisation.{part}.level" for part in ("in_each_run", "fixed", "grid"))


def _block_after(eng: Any, text: str, fixes: dict[str, Any]) -> dict[str, Any]:
    from core import optimisation_plan as op

    out = eng._keep_only_the_search(text, {"protocol": {"fixes": fixes}})
    assert out is not None
    block = plan.raw_design_block(out)["protocol"]["optimisation"]
    assert op.block_faults(block)[1] == [], "the block is readable"
    return block


def test_a_setting_held_and_gone_through_can_be_kept_in_either_place(tmp_path: Path) -> None:
    """A live plan held a setting at one value and also went through all its values in every evaluation. The request named
    only the second place and gave no way to take either copy out, so the model wrote the same list back and the planning
    stopped. The request now says where else the setting stands and what is written there, and takes either way out."""
    eng, text = _in_two_places(tmp_path, fixed={"level": 0.01})
    request = eng._path_only_search_request(eng._search_refused())
    assert "also stands in `protocol.optimisation.fixed` (0.01)" in request
    assert f"write null for `{HELD}`" in request and f"write null for `{IN_RUN}`" in request and f"`{SCAN}`" in request
    block = _block_after(eng, text, {HELD: None})
    assert block["in_each_run"] == {"level": [0.01, 0.05]} and "level" not in (block.get("fixed") or {})
    eng, text = _in_two_places(tmp_path / "scan", fixed={"level": 0.01})
    block = _block_after(eng, text, {IN_RUN: None, SCAN: [0.01, 0.05]})
    assert block["grid"]["level"] == [0.01, 0.05] and block["fixed"]["level"] == 0.01 and not block.get("in_each_run")


def test_a_setting_scanned_and_gone_through_can_be_kept_in_each_evaluation(tmp_path: Path) -> None:
    eng, text = _in_two_places(tmp_path, grid={"level": [0.01, 0.05]}, fixed={"level": 0.05})
    block = _block_after(eng, text, {HELD: None, SCAN: None})
    assert block["in_each_run"] == {"level": [0.01, 0.05]} and not block.get("grid") and not block.get("fixed")


def test_taking_a_copy_out_never_loses_a_value_of_the_study(tmp_path: Path) -> None:
    """Review case: a null is used only when the place that stays lists every value of the copy taken out."""
    for n, (parts, fixes) in enumerate((
            ({"fixed": {"level": 0.01}}, {IN_RUN: None}),
            ({"fixed": {"level": 0.01}}, {IN_RUN: None, SCAN: [0.01]}),
            ({"fixed": {"level": 0.01}}, {IN_RUN: None, HELD: None}),
            ({"fixed": {"level": 0.2}}, {HELD: None}),
            ({"fixed": {"level": 0.2}}, {HELD: 0.01, IN_RUN: None, SCAN: [0.01, 0.05]}),
            ({"grid": {"fin_count": [10, 20], "level": [0.01, 0.2]}, "fixed": {"level": 0.01}}, {IN_RUN: None, SCAN: [0.01, 0.05]}),
            ({"grid": {"fin_count": [10, 20], "level": [0.01, 0.2]}, "fixed": {"level": 0.01}}, {SCAN: None, HELD: None}),
            ({"grid": {"fin_count": [10, 20], "level": [0.01]}, "fixed": {"level": 0.01}}, {IN_RUN: None}))):
        eng, text = _in_two_places(tmp_path / str(n), **parts)
        with pytest.raises(ValueError, match="no longer compares every value"):
            eng._keep_only_the_search(text, {"protocol": {"fixes": fixes}})


def test_a_place_that_lacks_a_value_of_the_other_can_be_given_it(tmp_path: Path) -> None:
    """Review case: the scan had only some of the values each evaluation goes through; the way out FI offers (compare them in
    the scan) must be one it takes."""
    eng, text = _in_two_places(tmp_path, grid={"fin_count": [10, 20], "level": [0.01]}, fixed={"level": 0.01})
    assert f"`{SCAN}` with every value that stood in either place" in eng._path_only_search_request(eng._search_refused())
    assert _block_after(eng, text, {IN_RUN: None, SCAN: [0.01, 0.05]})["grid"]["level"] == [0.01, 0.05]
    eng, text = _in_two_places(tmp_path / "held", fixed={"level": 0.2})
    assert _block_after(eng, text, {HELD: None, IN_RUN: [0.01, 0.05, 0.2]})["in_each_run"] == {"level": [0.01, 0.05, 0.2]}


def test_a_setting_the_search_changes_or_that_sets_its_accuracy_is_not_taken_out_with_null() -> None:
    from tests.test_plan_optimisation import BLOCK
    from core import optimisation_plan as op

    block = copy.deepcopy(BLOCK)
    block["in_each_run"] = {"fin_count": [10, 20]}
    fault = next(f for f in op.block_faults(block)[1] if f.path == "protocol.optimisation.in_each_run.fin_count")
    assert not fault.removable and not fault.copies and "`protocol.optimisation.design_variables`" in fault.reason


def test_a_fault_record_carries_its_further_places_and_removability() -> None:
    from core.answer_reading import Fault
    from core.engine_base import _fault_from_record, _fault_record

    fault = Fault("a.b", "conflict", "r", also=("a.c",), removable=True, copies=("a.d",))
    back = _fault_from_record(_fault_record(fault))
    assert back.also == ("a.c",) and back.removable is True and back.copies == ("a.d",)


def test_a_copy_is_not_taken_out_when_the_same_answer_narrows_the_scan(tmp_path: Path) -> None:
    """Second-review case: the answer takes the in-run copy out and, in the same answer, scans fewer values: a value of the
    study would be lost. The scan was not asked about, so it stays as the plan had it (in either order of the fixes)."""
    for n, fixes in enumerate(({"protocol.optimisation.in_each_run.level": None, "protocol.optimisation.grid.level": [0.01],
                   "protocol.optimisation.fixed.level": 0.01},
                  {"protocol.optimisation.fixed.level": 0.01, "protocol.optimisation.grid.level": [0.01],
                   "protocol.optimisation.in_each_run.level": None})):
        eng, text = _listed_twice(tmp_path / str(n))
        out = eng._keep_only_the_search(text, {"protocol": {"fixes": fixes}})
        assert out is not None
        assert plan.raw_design_block(out)["protocol"]["optimisation"]["grid"]["level"] == [0.01, 0.05]


def test_a_scanned_setting_is_held_at_one_of_its_scanned_values() -> None:
    """A live answer held a scanned setting at its whole list of values; it was read as usable and the list would reach
    every evaluation as one value. A held value of a scanned setting must be one of the values the scan compares."""
    from tests.test_plan_optimisation import BLOCK
    from core import optimisation_plan as op

    for held, ok in (([0.01, 0.05], False), (0.2, False), (0.05, True)):
        block = copy.deepcopy(BLOCK)
        block["grid"] = {"fin_count": [10, 20], "level": [0.01, 0.05]}
        block["fixed"] = {**(block.get("fixed") or {}), "level": held}
        faults = [f for f in op.block_faults(block)[1] if f.path == "protocol.optimisation.fixed.level"]
        assert (not faults) == ok, (held, faults)


def test_a_copy_that_could_not_be_taken_out_is_not_checked_as_removed(tmp_path: Path, monkeypatch: Any) -> None:
    """PR review case: a null for a removable copy whose place cannot be reached takes nothing out, so it is not recorded
    as removed (the check of removed copies must not refuse the answer for a removal that never happened)."""
    from core import answer_reading

    eng, text = _listed_twice(tmp_path)
    monkeypatch.setattr(answer_reading, "remove_at", lambda *a, **k: None)
    try:
        eng._keep_only_the_search(text, {"protocol": {"fixes": {
            "protocol.optimisation.in_each_run.level": None, "protocol.optimisation.grid.level": [0.01],
            "protocol.optimisation.fixed.level": 0.01}}})
    except ValueError as exc:
        assert "no longer compares every value" not in str(exc)


def test_a_held_value_that_is_not_plain_json_gives_a_fault_not_a_crash() -> None:
    """PR review case: YAML reads a date as a date object; a held value of a scanned setting that is one must give a fault,
    not a TypeError from writing the reason."""
    import datetime

    from tests.test_plan_optimisation import BLOCK
    from core import optimisation_plan as op

    block = copy.deepcopy(BLOCK)
    block["grid"] = {"fin_count": [10, 20], "level": [0.01, 0.05]}
    block["fixed"] = {**(block.get("fixed") or {}), "level": datetime.date(2026, 1, 1)}
    faults = [f for f in op.block_faults(block)[1] if f.path == "protocol.optimisation.fixed.level"]
    assert faults and "2026-01-01" in faults[0].reason
