"""Whether each value of a setting gets a search of its own (core/search_values.py): FI asks the plan's model about the
settings the search does not go through value by value, and searches at each value of those the study needs. Fake model only;
the study is a made-up mixer."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from core import engine_base, optimisation_plan, plan, rerun_from, search_values
from core.optimise_search import compared_levels
from tests.test_replay_misplaced_part import STATE, _setup

BLOCK: dict[str, Any] = {
    "objective": {"quantity": "yield_kg", "direction": "maximise", "meaning": "yield of one batch."},
    "design_variables": [{"name": "blade", "low": 1, "high": 9, "kind": "continuous"}],
    "baseline": {"values": {"blade": 5}, "source": "the topic"},
    "evaluation_budget": {"starts": 2, "per_start": 10},
    "fixed": {"speed": 2, "fluid": "water"},
    "grid": {"speed": [1, 2, 4], "fluid": ["water", "oil"]},
    "in_each_run": {"tank": [10, 20, 40]},
}


def _design(**over: Any) -> dict[str, Any]:
    block = {k: v for k, v in {**copy.deepcopy(BLOCK), **over}.items() if v is not None}
    return {"study_type": "find_best_design", "title": "Mixer", "hypothesis": "h", "method": "Simulate the mixer.",
            "protocol": {"optimisation": block, "metrics": [
                {"id": "yield_kg", "label": "Yield", "kind": "mean", "estimand": "yield of a batch", "unit": "a batch"}]}}


def test_the_settings_with_no_search_of_their_own_are_found() -> None:
    assert search_values.settings(_design()) == {"speed": [1, 2, 4], "tank": [10, 20, 40]}
    # a setting whose values are names, one a part of the scan varies and one already searched at each are not asked about
    parts = [{"name": "speeds", "vary": ["speed", "fluid"], "hold": {}}]
    assert search_values.settings(_design(sub_studies=parts)) == {"tank": [10, 20, 40]}
    assert search_values.settings(_design(search_at_each=["speed"], in_each_run=None)) == {}
    assert search_values.settings({"protocol": {"grid": {"speed": [1, 2]}}}) == {}


def test_a_setting_fi_cannot_search_value_by_value_is_not_asked_about() -> None:
    pairs = {"tank": [10, 20, 40], "port": [[1, 2], [3, 4]]}
    assert set(search_values.settings(_design(in_each_run=pairs))) == {"speed", "tank"}
    asked = search_values.prompt(engine_base._load_prompts()["plan_search_values"], _design(in_each_run=pairs), "Which blade?")
    assert "`port`" not in asked.split("exactly these entries:")[1] and "- `port`" not in asked


def test_the_question_says_how_the_search_treats_each_setting_and_names_the_answers() -> None:
    template = engine_base._load_prompts()["plan_search_values"]
    asked = search_values.prompt(template, _design(), "Which blade mixes best at each speed?",
                                 {"success": [{"condition": "a yield for each speed", "verify": "table 1"}]})
    assert "- `speed`: 1, 2, 4. The search is made at 2 only" in asked
    assert "- `tank`: 10, 20, 40. Every evaluation tries one design and goes through all these values" in asked
    assert "a yield for each speed; table 1" in asked and "each combination of `fluid`" in asked
    assert list(json.loads(asked[asked.rindex("exactly these entries:") + 22:])) == ["speed", "tank"]


def test_a_search_at_each_value_is_one_the_runner_makes() -> None:
    before = _design()
    assert len(compared_levels(before["protocol"]["optimisation"])) == 2  # the two fluids
    now = search_values.moved(before, ["speed", "tank"])
    block, why = optimisation_plan.normalize(now["protocol"]["optimisation"])
    assert why is None and "in_each_run" not in block
    assert len(compared_levels(block)) == 2 * 3 * 3
    assert search_values.settings(now) == {} and "at each value of `speed`, `tank`" in now["method"]
    assert before == _design()


def test_a_scan_in_parts_compares_the_moved_setting_in_every_part() -> None:
    parts = [{"name": "water", "vary": ["speed"], "hold": {"fluid": "water"}},
             {"name": "oil", "vary": ["speed"], "hold": {"fluid": "oil"}}]
    now = search_values.moved(_design(sub_studies=parts), ["tank"])
    block, why = optimisation_plan.normalize(now["protocol"]["optimisation"])
    assert why is None and len(compared_levels(block)) == 2 * 3 * 3


def _engine(tmp_path: Path, answers: list[Any], **over: Any) -> tuple[Any, list[str]]:
    eng, _asked, _paused = _setup(tmp_path, [])
    asked: list[str] = []

    async def chat(messages: list[dict[str, str]], **kw: Any) -> str:
        asked.append(messages[-1]["content"])
        if len(asked) > len(answers):
            raise RuntimeError("no answer")
        answer = answers[len(asked) - 1]
        return json.dumps(answer) if isinstance(answer, dict) else answer

    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=chat)})()
    plan.plan_path(eng.quest_root).write_text(plan.render("Which blade mixes best at each speed?", {}, _design(**over)),
                                              encoding="utf-8")
    return eng, asked


def _levels(design: dict[str, Any]) -> int:
    return len(compared_levels(design["protocol"]["optimisation"]))


@pytest.mark.asyncio
async def test_the_plan_is_changed_for_what_the_study_needs_and_not_asked_twice(tmp_path: Path) -> None:
    answer = {"speed": {"needs": "each", "why": "a yield for each speed"}, "tank": {"needs": "together", "why": "one blade"}}
    eng, asked = _engine(tmp_path, [answer])
    design, sha = await eng._search_each_value(STATE, *eng._design_from_plan())
    block = design["protocol"]["optimisation"]
    assert _levels(design) == 6 and block["search_at_each"] == ["speed"] and block["in_each_run"] == {"tank": [10, 20, 40]}
    text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    assert "FI searches for the best design at each value of `speed` on its own" in text
    again, _sha = await eng._search_each_value(STATE, design, sha)
    assert len(asked) == 1 and again == design
    # a plan written again without it is given the same answer, with no new question
    plan.plan_path(eng.quest_root).write_text(plan.render("t", {}, _design()), encoding="utf-8")
    design, _sha = await eng._search_each_value(STATE, *eng._design_from_plan())
    assert _levels(design) == 6 and len(asked) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("over", [{"in_each_run": {"tank": [10, 80]}},
                                  {"objective": {"quantity": "worst_yield_kg", "direction": "maximise", "meaning": "the least yield."}}])
async def test_a_redesign_with_other_values_or_another_aim_is_asked_about_again(tmp_path: Path, over: dict[str, Any]) -> None:
    first = {"speed": {"needs": "one", "why": "x"}, "tank": {"needs": "each", "why": "a blade for each tank"}}
    now = {"speed": {"needs": "one", "why": "x"}, "tank": {"needs": "together", "why": "one blade for all tanks"}}
    eng, asked = _engine(tmp_path, [first, now])
    design, _sha = await eng._search_each_value(STATE, _design(), "")
    assert _levels(design) == 6 and len(asked) == 1
    design, _sha = await eng._search_each_value(STATE, _design(**over), "")
    assert _levels(design) == 2 and len(asked) == 2
    design, _sha = await eng._search_each_value(STATE, _design(**over), "")
    assert _levels(design) == 2 and len(asked) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", [
    [{"speed": {"needs": "one", "why": ""}, "tank": {"needs": "together", "why": ""}}],
    ["no idea"], [{"fluid": {"needs": "each", "why": ""}}], [],
])
async def test_any_other_answer_leaves_the_plan_as_it_is(tmp_path: Path, answers: list[Any]) -> None:
    eng, asked = _engine(tmp_path, answers)
    before = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    design, _sha = await eng._search_each_value(STATE, *eng._design_from_plan())
    assert plan.plan_path(eng.quest_root).read_text(encoding="utf-8") == before and _levels(design) == 2 and asked


@pytest.mark.asyncio
async def test_a_search_with_nothing_open_asks_nothing(tmp_path: Path) -> None:
    eng, asked = _engine(tmp_path, [], search_at_each=["speed"], in_each_run=None)
    design, _sha = await eng._search_each_value(STATE, *eng._design_from_plan())
    assert not asked and _levels(design) == 6


@pytest.mark.asyncio
async def test_the_design_step_searches_at_each_value_in_a_plan_rewritten_since_and_in_a_design_it_drafted(tmp_path: Path) -> None:
    eng, asked = _engine(tmp_path, [{"speed": {"needs": "each", "why": "x"}, "tank": {"needs": "together", "why": "y"}}])
    seen: list[Any] = []

    class Seen(Exception):
        pass

    async def after(_state: Any, design: Any, *_a: Any, **_k: Any) -> Any:
        seen.append(design)
        raise Seen

    eng._ask_plan_for_the_parts = eng._complete_drafted_parts = after
    # the plan as it was rewritten for a smaller study, without what FI had put in it
    with pytest.raises(Seen):
        await eng._node_design({**STATE, "design": _design(), "design_from_plan": True})
    assert _levels(seen[-1]) == 6 and len(asked) == 1
    # a design the step wrote itself is given the same answers, and plan.md is left alone
    before = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    design, sha = await eng._search_each_value(STATE, _design(), "")
    assert _levels(design) == 6 and sha == "" and len(asked) == 1
    assert plan.plan_path(eng.quest_root).read_text(encoding="utf-8") == before


@pytest.mark.asyncio
async def test_a_plan_whose_parts_cannot_be_read_does_not_stop_the_question(tmp_path: Path) -> None:
    eng, _asked = _engine(tmp_path, [])
    broken = _design(sub_studies=[{"name": "bad", "vary": 3}, {"name": "worse", "vary": "speed"}])
    assert await eng._search_each_value(STATE, broken, "sha") == (broken, "sha")


def test_the_answers_go_when_the_plan_is_made_again() -> None:
    assert f".fi/{search_values.FILE}" in rerun_from._PLAN_LOOK


@pytest.mark.asyncio
async def test_what_a_person_took_out_of_the_plan_is_not_put_back(tmp_path: Path) -> None:
    eng, asked = _engine(tmp_path, [{"speed": {"needs": "each", "why": "x"}, "tank": {"needs": "each", "why": "y"}}])
    design, _sha = await eng._search_each_value(STATE, *eng._design_from_plan())
    assert _levels(design) == 18
    path = plan.plan_path(eng.quest_root)

    def without_speed(block: dict[str, Any]) -> dict[str, Any]:
        block["protocol"]["optimisation"]["search_at_each"] = ["tank"]
        return block

    path.write_text(plan.edit_design_block(path.read_text(encoding="utf-8"), without_speed) or "", encoding="utf-8")
    plan.note_edit(eng.quest_root, path.read_text(encoding="utf-8"))
    design, _sha = await eng._search_each_value(STATE, *eng._design_from_plan())
    assert _levels(design) == 6 and len(asked) == 1
    # nor after FI wrote another such version of the plan
    plan.record_version(eng.quest_root, path.read_text(encoding="utf-8"), by="engine", note=search_values.NOTE)
    design, _sha = await eng._search_each_value(STATE, *eng._design_from_plan())
    assert _levels(design) == 6


@pytest.mark.asyncio
async def test_a_frozen_plan_is_left_alone_unless_it_was_rewritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, _asked = _engine(tmp_path, [{"speed": {"needs": "each", "why": "x"}, "tank": {"needs": "one", "why": "y"}}])
    monkeypatch.setattr("core.engine_plan._frozen.load", lambda _root: {"protocol": {}})
    design, sha = await eng._search_each_value(STATE, *eng._design_from_plan())
    assert _levels(design) == 2
    design, _sha = await eng._search_each_value(STATE, design, sha, rewritten=True)
    assert _levels(design) == 6
