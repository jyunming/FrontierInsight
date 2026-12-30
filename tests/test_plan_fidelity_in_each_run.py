"""What each run compares inside it (``protocol.in_each_run``) is never dropped in silence when it cannot be read: the plan's
model is asked again once with the plain reason, and what is still unusable is a requirement of the study not done, which
the paper must state.

The real case (round s1, first-order kinetics, plan.md line 106 and run.log 17:39:45): the plan wrote
``in_each_run.temperature_1_over_T`` with ONE value; FI wrote "it is not used" and went on, and the five temperatures stayed
as a grid setting the simulation never read. Fake model only.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core import plan
from core import topic_requirements as tr
from tests.test_plan_parts import RawModel, _design, _text
from tests.test_plan_optimisation import _engine
from tests.test_protocol_part_asked import GOOD_GRID, TOPIC, _draft

FIX = Path(__file__).parent / "fixtures" / "plan_fidelity"
ONE_VALUE = {"wall_material": ["aluminium"]}
TWO_VALUES = {"wall_material": ["aluminium", "copper"]}


def _covered(eng) -> dict:
    path = eng.fi_dir / tr.COVERED_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def test_the_s1_protocol_with_one_value_is_marked_to_be_asked_not_dropped():
    design = plan.parse((FIX / "s1_kinetics" / "plan.v1.md").read_text(encoding="utf-8")).design
    protocol = {**design["protocol"], "in_each_run": {"temperature_1_over_T": [0.003125]}}
    fixed, notes = plan.repair_protocol(protocol)
    assert fixed is not None and "in_each_run" not in fixed
    note = next(n for n in notes if "`protocol.in_each_run`" in n)
    assert "has one value" in note and plan.ASK_MARK in note and "it is not used" not in note


@pytest.mark.asyncio
async def test_an_in_each_run_with_one_value_is_asked_again_once_and_the_answer_is_kept(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    model = RawModel(eng, [json.dumps({"protocol": {"in_each_run": TWO_VALUES}})],
                     _draft(grid=GOOD_GRID, in_each_run=ONE_VALUE))
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    assert len(model.asked) == 1
    asked = model.asked[0]
    assert "`protocol.in_each_run`" in asked and "has one value" in asked, "the plain reason goes with the request"
    after = _design(eng)["protocol"]
    assert after["in_each_run"] == TWO_VALUES and after["grid"] == GOOD_GRID
    assert "`protocol.in_each_run` again, and it is now in the plan" in _text(eng)
    assert not _covered(eng).get("not_done")


@pytest.mark.asyncio
async def test_a_factor_the_answer_puts_in_each_run_leaves_the_grid(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    grid = {**GOOD_GRID, "wall_material": ["aluminium", "copper"]}
    RawModel(eng, [json.dumps({"protocol": {"in_each_run": TWO_VALUES}})], _draft(grid=grid, in_each_run=ONE_VALUE))
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    after = _design(eng)["protocol"]
    assert after["in_each_run"] == TWO_VALUES
    assert after["grid"] == GOOD_GRID, "a factor every run goes through together is not also run on its own"


@pytest.mark.asyncio
async def test_still_unusable_after_one_ask_is_a_requirement_not_done_and_the_paper_says_it(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    still_bad = json.dumps({"protocol": {"in_each_run": ONE_VALUE}})
    model = RawModel(eng, [still_bad, still_bad, still_bad], _draft(grid=GOOD_GRID, in_each_run=ONE_VALUE))
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    # Asked once; an answer refused for its form earns the one retry every part gets, with the reader's exact reason.
    assert 1 <= len(model.asked) <= 2
    if len(model.asked) == 2:
        assert "Your last answer was not used" in model.asked[1] and "has one value" in model.asked[1]
    asked = len(model.asked)
    assert "in_each_run" not in _design(eng)["protocol"]
    (left,) = _covered(eng).get("not_done")
    assert left["name"] == "comparison inside each run" and left["kind"] == "in_each_run"
    assert "has one value" in left["sentence"] and "the plan was written again once" in left["sentence"]
    # Said as what FI recorded, not as what the code did (the code may compare those values in each run anyway).
    assert "no comparison of those values inside each run was recorded" in left["sentence"]
    assert "no run compares" not in left["sentence"]
    assert "still not readable (the experiment goes on without it)" in _text(eng)
    # An item QUALITY.md lists from FI's records (the paper is not given it), and said in the run record.
    from core import disclosure, paper_facts

    items = paper_facts.required_items(eng.quest_root)
    (item,) = [i for i in items if i.kind == paper_facts.NOT_DONE]
    assert item.name == "comparison inside each run" and "has one value" in item.sentence
    assert item.sentence not in paper_facts.writer_section(eng.quest_root)
    assert "has one value" in disclosure.run_record(eng.quest_root)
    # A resume asks no more.
    design, sha = eng._design_from_plan()
    await eng._ask_plan_for_the_parts({"topic": TOPIC, "iteration": 0}, design, sha)
    assert len(model.asked) == asked


def test_with_nobody_to_ask_an_unusable_in_each_run_is_still_recorded(tmp_path: Path) -> None:
    """The early return (no model to ask): the unusable part is not dropped in silence."""
    eng = _engine(tmp_path, [])
    eng._client = None
    fixed, notes = plan.repair_protocol({"grid": GOOD_GRID, "in_each_run": ONE_VALUE, "runs_per_setting": 5})
    assert "in_each_run" not in fixed
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Plan\n\n" + "\n".join(f"- {n}" for n in notes) + "\n", encoding="utf-8")
    import asyncio

    asyncio.run(eng._ask_plan_for_the_parts({"topic": TOPIC, "iteration": 0}, {"protocol": fixed}, "sha"))
    (left,) = _covered(eng).get("not_done")
    assert left["name"] == "comparison inside each run" and "has one value" in left["sentence"]
    assert "asked the plan's model" not in left["sentence"]


@pytest.mark.parametrize("nothing", [{}, None, []])
def test_an_empty_in_each_run_says_that_no_run_compares_anything_and_is_not_asked_about(nothing) -> None:
    fixed, notes = plan.repair_protocol({"grid": GOOD_GRID, "in_each_run": nothing, "runs_per_setting": 5})
    assert "in_each_run" not in fixed and fixed["grid"] == GOOD_GRID and not notes


def test_one_setting_with_one_value_does_not_cost_the_others_their_comparison() -> None:
    protocol = {"grid": GOOD_GRID, "in_each_run": {**TWO_VALUES, "step_mm": [5]}, "constants": {"g": 9.81}}
    fixed, notes = plan.repair_protocol(protocol)
    assert fixed["in_each_run"] == TWO_VALUES and fixed["constants"] == {"g": 9.81, "step_mm": 5}
    (note,) = notes
    assert "`step_mm`" in note and plan.ASK_MARK not in note
    reading = plan.read_protocol(protocol)
    assert not reading.faults and [m.to for m in reading.moved] == ["protocol.constants.step_mm"]
    assert plan.normalize_protocol(protocol)[1] is not None, "a person's plan is still refused with the reason"
    axis = next(iter(GOOD_GRID))
    fixed, notes = plan.repair_protocol({"grid": GOOD_GRID, "in_each_run": {**TWO_VALUES, axis: GOOD_GRID[axis][:1]}})
    assert fixed["in_each_run"] == TWO_VALUES and fixed["grid"] == GOOD_GRID and "constants" not in fixed
    finer = {"mesh": {"search": 3, "check": [2, 1], "finer": "smaller"}}
    fixed, notes = plan.repair_protocol({"grid": GOOD_GRID, "in_each_run": {**TWO_VALUES, "mesh": [5]}, "numerical_settings": finer})
    assert fixed["in_each_run"] == TWO_VALUES and "constants" not in fixed and fixed["numerical_settings"]["mesh"]["search"] == 3
    assert any("written as 5" in n and "the plan gives it elsewhere" in n for n in notes)


@pytest.mark.parametrize("emptied", [{}, None])
def test_an_audit_that_empties_what_each_run_compares_does_not_drop_it_without_a_word(tmp_path: Path, emptied) -> None:
    eng = _engine(tmp_path, [])
    before = {"grid": GOOD_GRID, "in_each_run": TWO_VALUES, "runs_per_setting": 5}
    kept, items = eng._read_the_audits_protocol(before, {**before, "in_each_run": emptied, "runs_per_setting": 9})
    assert kept["in_each_run"] == TWO_VALUES and kept["runs_per_setting"] == 9
    assert [i["key"] for i in items] == ["protocol.in_each_run"]
