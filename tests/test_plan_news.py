"""The coding agent is told what changed in the plan since it was given it (core/plan_news.py): it works from its task alone,
and FI can complete the plan after that, so its code was judged against a plan it never saw."""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

import pytest

from core import agent_build, plan, plan_news
from core.agent_build import PLAN_CHANGED, RepairForAgent
from core.agent_coder import AgentResult
from tests.test_agent_build import (  # noqa: F401 -- the autouse fixture keeps the agent's copy in the test's folder
    _Agent, _copies_in_the_test_folder, _engine, _gate_wanting, _no_code_checks, _write,
)

DESIGN: dict[str, Any] = {
    "hypothesis": "a cup cools faster with a lid off",
    "protocol": {
        "metrics": [{"id": "half_time", "kind": "mean", "unit": "one run", "estimand": "Time until half the excess is gone."},
                    {"id": "loss", "kind": "mean", "unit": "one run", "estimand": "Heat lost over the run."}],
        "oracles": [{"name": "c1", "kind": "special_case", "metric": "half_time", "expected": 0.62, "tolerance": 0.01}],
    },
}
OTHER = "Time until half the excess over the room is gone, counted from the first reading."


def _changed() -> dict[str, Any]:
    design = copy.deepcopy(DESIGN)
    design["protocol"]["metrics"][0]["estimand"] = OTHER
    return design


def _save(eng: Any, design: dict[str, Any]) -> None:
    plan.plan_path(eng.quest_root).write_text(plan.render("a cooling cup", {}, design), encoding="utf-8")


def test_a_part_is_known_by_its_name_so_one_put_in_front_changes_no_other() -> None:
    now = copy.deepcopy(DESIGN)
    now["protocol"]["metrics"].insert(0, {"id": "peak", "estimand": "The highest reading."})
    del now["protocol"]["metrics"][2]["estimand"]
    got = plan_news.changes(plan_news.parts(DESIGN), plan_news.parts(now))
    assert got == [("protocol > metrics > peak > id", None, "peak"),
                   ("protocol > metrics > peak > estimand", None, "The highest reading."),
                   ("protocol > metrics > loss > estimand", "Heat lost over the run.", None)]
    said, parts = plan_news.told(got)
    assert parts == [p for p, _, _ in got]
    assert "- protocol > metrics > loss > estimand\n  was: Heat lost over the run.\n  is now: (not there)" in said
    assert plan_news.told([]) == ("", []) and plan_news.changes(plan_news.parts(DESIGN), plan_news.parts(DESIGN)) == []


def test_two_entries_of_one_name_are_both_kept_and_a_long_list_says_what_did_not_fit() -> None:
    assert len(plan_news.parts({"steps": [{"name": "a", "does": "x"}, {"name": "a", "does": "y"}]})) == 4
    many = [(f"part {n}", "x" * 2000, "y" * 2000) for n in range(30)]
    said, parts = plan_news.told(many)
    assert len(said) < plan_news.ALL_CHARS + 6000 and f"{30 - len(parts)} more parts changed" in said
    assert parts == [f"part {n}" for n in range(len(parts))] and 0 < len(parts) < 30


def test_of_a_long_part_the_place_that_differs_is_told() -> None:
    was = "a " * 4000 + "one litre" + " b" * 4000
    said, parts = plan_news.told([("summary", was, was.replace("one litre", "two litres"))])
    assert parts == ["summary"] and "one litre b" in said and "two litres b" in said and len(said) < 3000


def _written(tmp_path: Path, agent: _Agent) -> Any:
    eng = _engine(tmp_path, agent=agent)
    _save(eng, DESIGN)
    asyncio.run(eng._implement_by_agent({"design": DESIGN}, {}, []))
    assert "half the excess is gone" in agent.prompts[0]
    return eng


@pytest.fixture(autouse=True)
def _no_project(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine import Engine

    async def none(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(Engine, "_refresh_code_project", none)


def test_the_next_round_tells_the_agent_what_changed_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _Agent([_write(1), _write(2), _write(3)])
    eng = _written(tmp_path, agent)
    _save(eng, _changed())
    _no_code_checks(monkeypatch)
    # each round meets another check, so that there is a round after the one that was told
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(
        eng, lambda value: {1: "implement_oracle", 2: "implement_figures"}.get(value)))
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False) and len(agent.prompts) == 3
    told = agent.prompts[1]
    assert plan_news.INTRO in told and f"is now: {OTHER}" in told and "was: Time until half the excess is gone." in told
    assert "the check 'c1' measured" in told, "what the checks found goes with it"
    assert "0.62" not in told, "a value a check compares with never reaches the agent"
    assert plan_news.INTRO not in agent.prompts[2]
    assert eng._plan_changes()[0] == ""
    task = json.loads(
        (eng.quest_root / ".fi" / "agent_coder.json").read_text(encoding="utf-8"))["task"]
    assert f"is now: {OTHER}" in task, "a session that is started anew knows it too"


def test_a_round_that_broke_off_is_told_again_and_what_did_not_fit_comes_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _written(tmp_path, _Agent([_write(1)]))
    design = _changed()
    design["protocol"]["metrics"][1]["estimand"] = "Heat lost until the last reading."
    _save(eng, design)
    monkeypatch.setattr(plan_news, "ALL_CHARS", 10)
    sent: list[str] = []
    ends = iter([False, True, True])

    class Coder:
        last_cheats = last_not_kept = staticmethod(lambda: [])
        add_to_task = staticmethod(lambda text: None)

    async def round_(_coder: Any, feedback: str, *_a: Any, **_k: Any) -> Any:
        sent.append(feedback)
        return AgentResult(ok=next(ends))

    monkeypatch.setattr(agent_build._agent_scope, "scoped_continue", round_)
    monkeypatch.setattr(eng, "_judged_on", lambda _c: {})
    for n in range(4):
        if eng._plan_changes()[0]:
            asyncio.run(eng._give_round(Coder(), "found", False, n))
    assert [("half_time" in s, "> loss" in s) for s in sent] == [(True, False), (True, False), (False, True)]


def test_a_write_taken_from_the_record_does_not_make_todays_plan_known(tmp_path: Path) -> None:
    eng = _written(tmp_path, _Agent([_write(1)]))
    (eng.quest_root / plan_news.KNOWN).unlink()                 # a quest an older FI began
    _save(eng, _changed())
    asyncio.run(eng._implement_by_agent({"design": DESIGN}, {}, []))
    assert not plan_news.load(eng.quest_root)


def test_a_plan_that_did_not_change_or_an_older_quest_tells_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for case in ("the same plan", "an older quest"):
        agent = _Agent([_write(1), _write(2)])
        (tmp_path / case).mkdir()
        eng = _written(tmp_path / case, agent)
        if case == "an older quest":
            (eng.quest_root / plan_news.KNOWN).unlink()
            _save(eng, _changed())
        _no_code_checks(monkeypatch)
        monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
        asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
        assert len(agent.prompts) == 2 and plan_news.INTRO not in agent.prompts[1]


def _reading(eng: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A reading whose one finding is the plan's own contradiction: the plan is changed for it, and nothing is shown."""
    async def conflicts(*_a: Any, **_k: Any) -> None:
        _save(eng, _changed())

    async def nothing(_env: Any) -> list[str]:
        return []

    async def baseline(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(eng, "_route_plan_conflicts", conflicts)
    monkeypatch.setattr("core.finding_repair.repair_issues", nothing)
    monkeypatch.setattr(eng, "_gate_baseline", baseline)


def test_a_change_of_the_plan_asks_for_a_round_when_no_finding_does(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _written(tmp_path, _Agent([_write(1)]))
    _reading(eng, monkeypatch)
    with pytest.raises(RepairForAgent) as asked:
        asyncio.run(eng._repair_review_findings({"design": DESIGN}, {}, DESIGN["protocol"], "code_review"))
    assert asked.value.check == PLAN_CHANGED and "the plan as it is now" in asked.value.what
    assert agent_build._from_gate(PLAN_CHANGED) and agent_build.is_reading(PLAN_CHANGED), "past it is progress, and it stops no study"


def test_with_no_round_left_the_study_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _written(tmp_path, _Agent([_write(1)]))
    _reading(eng, monkeypatch)
    eng._no_agent_round_after = True
    assert asyncio.run(eng._repair_review_findings({"design": DESIGN}, {}, DESIGN["protocol"], "code_review")) is False
