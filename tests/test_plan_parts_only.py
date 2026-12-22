"""Every repair of the plan asks its model for the faulty parts only, never for the whole file.

A live study that was too long to run asked the plan's model to rewrite the whole plan (about 55,000 tokens); the YAML of
the long reply broke at one line and the quest stopped. Now each of FI's repairs (the study's size, a search whose
objective did not move, the checks' sources, a missing check, a request about the checks) shows the plan read-only and
asks for ONE small JSON object of the parts that repair concerns; FI merges those parts into the plan, writes it and
shows again the sections it renders from the block. A reply that names any other part is refused with FI's reason and
asked once more. Fake model only; neutral toy topics.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from core import plan, plan_scope
from core.engine import Engine, _fit_request
from tests.plan_parts_helpers import parts_of
from tests.test_plan_optimisation import EXTRA, HEAT_SINK, _engine

TOPIC = "Find the fin spacing that minimises the base temperature"
ENTIRE = "Return the **entire** file"


def _design(**protocol: Any) -> dict[str, Any]:
    design = copy.deepcopy(HEAT_SINK)
    design["protocol"] = {**design["protocol"], "thresholds": {"max_error": 0.05},
                          "oracles": [
                              {"name": "energy_balance", "kind": "invariant", "check": "heat in = heat out", "expected": 0,
                               "tolerance": 0.01, "reference": "derivation: steady state, so the net flux is 0"},
                              {"name": "no_gain", "kind": "invariant", "check": "no fin adds heat", "expected": 0,
                               "tolerance": 0.02, "reference": ""}], **protocol}
    return design


class Scripted:
    """A plan model that answers each request with the next of ``replies`` and keeps what it was asked."""

    def __init__(self, eng: Engine, replies: list[Any]) -> None:
        self.prompts: list[str] = []
        self.replies = list(replies)
        eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=self.chat)})()

    async def chat(self, messages: list[dict[str, str]], **kw: Any) -> str:
        self.prompts.append(messages[-1]["content"])
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)


def _planned(tmp_path: Path, design: dict[str, Any] | None = None) -> tuple[Engine, Path, str]:
    eng = _engine(tmp_path, [])
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = plan.render(TOPIC, EXTRA, plan.normalize_design(design or _design())[0])
    path.write_text(text, encoding="utf-8")
    return eng, path, text


def _only_these_changed(before: str, after: str, *parts: str, prose: bool = True) -> None:
    """Every protocol part of the design block but ``parts``, and every byte of the prose outside the sections FI renders
    from the block, is as it was."""
    old, new = plan.raw_design_block(before) or {}, plan.raw_design_block(after) or {}
    assert {k: v for k, v in old.items() if k != "protocol"} == {k: v for k, v in new.items() if k != "protocol"}
    left = {k for k in {*old["protocol"], *new["protocol"]} if old["protocol"].get(k) != new["protocol"].get(k)}
    assert left and left <= set(parts), left
    if not prose:  # the section FI shows from the block appears with the checks added to a plan that had none
        def sections(text: str) -> dict[str, str]:
            return {p.split("\n", 1)[0]: p for p in text.split("\n## ")[1:]}

        was, now = sections(before), sections(after)
        for title, body in was.items():
            if title not in (plan.MODEL_HEADING, plan.DESIGN_HEADING):
                assert now.get(title) == body, title
        return
    block = plan.design_block(before)[2]
    again = plan.replace_design_block(after, block)
    fresh = plan.refresh_optimisation_section(plan.refresh_model_section(before))
    assert plan.refresh_optimisation_section(plan.refresh_model_section(again)) == fresh, "the prose is as it was"


def _asked_for_parts(prompt: str, *parts: str) -> None:
    assert ENTIRE not in prompt and "You are revising the plan" not in prompt
    assert "# What is asked" in prompt and "Change only these parts of the plan" in prompt
    asked = prompt.split("Change only these parts of the plan", 1)[1].split("\n", 1)[0]
    for part in parts:
        assert f"`{part}`" in asked, (part, asked)


# --- the scope itself ----------------------------------------------------------------------------------------------


def test_a_scope_merges_only_what_it_names_into_the_plans_own() -> None:
    scope = plan_scope.PartScope(
        parts=("criteria",), inside={"optimisation": ("evaluation_budget",)},
        entries={"oracles": plan_scope.EntryScope("name", frozenset({"reference"})),
                 "simplifications": plan_scope.EntryScope("id", frozenset(), True)})
    old = {"optimisation": {"objective": {"x": 1}, "evaluation_budget": {"starts": 4}},
           "oracles": [{"name": "a", "expected": 0, "reference": ""}, {"name": "b", "expected": 1}],
           "simplifications": [{"id": "X1", "because": "b"}]}
    answer = {"protocol": {"optimisation": {"evaluation_budget": {"starts": 2}},
                           "oracles": [{"name": "A", "reference": "[1]"}],
                           "simplifications": [{"id": "X1", "because": "b"}, {"id": "X2", "because": "new"}]}}
    out, problems = plan_scope.translate(scope, old, answer)
    assert problems == []
    assert out["protocol"]["optimisation"] == {"objective": {"x": 1}, "evaluation_budget": {"starts": 2}}
    assert out["protocol"]["oracles"] == [{"name": "a", "expected": 0, "reference": "[1]"}, {"name": "b", "expected": 1}]
    assert [s["id"] for s in out["protocol"]["simplifications"]] == ["X1", "X2"]


@pytest.mark.parametrize("answer, words", [
    ({"protocol": {"thresholds": {"max_error": 1}}}, "`protocol.thresholds`"),
    ({"hypothesis": "another claim"}, "`hypothesis`"),
    ({"protocol": {"optimisation": {"constraints": []}}}, "`constraints`"),
    ({"protocol": {"oracles": [{"name": "a", "expected": 5}]}}, "changes `expected`"),
    ({"protocol": {"oracles": [{"name": "new", "reference": "[1]"}]}}, "does not have"),
    ({"protocol": {"simplifications": [{"id": "X1", "because": "changed"}]}}, "changes `because`"),
])
def test_a_reply_that_names_more_than_the_scope_is_refused_with_the_reason(answer: dict[str, Any], words: str) -> None:
    scope = plan_scope.PartScope(
        inside={"optimisation": ("evaluation_budget",)},
        entries={"oracles": plan_scope.EntryScope("name", frozenset({"reference"})),
                 "simplifications": plan_scope.EntryScope("id", frozenset(), True)})
    old = {"optimisation": {"evaluation_budget": {"starts": 4}}, "oracles": [{"name": "a", "expected": 0}],
           "simplifications": [{"id": "X1", "because": "b"}]}
    _out, problems = plan_scope.translate(scope, old, answer)
    assert problems and words in " ".join(problems), problems


# --- the size of a study that does not fit the time (the evidence gate) -----------------------------------------------

FIT = {"seconds_per_setting": 2.0, "at_least": False, "settings": 9000, "settings_that_fit": 400, "limit_s": 3600.0,
       "search": True}
SMALLER = {"starts": 2, "per_start": 20, "seconds_per_evaluation": 2.0}
FIT_STATE = {"topic": TOPIC, "iteration": 0, "result_json": {}, "exec_result": {
    "returncode": 1, "duration_s": 1.0, "timed_out": False, "stdout_tail": "", "stderr_tail": "", "failed_script": None,
    "too_long": "the study's 9,000 settings would take about 5 h, more than the 1 h allowed", "too_long_fit": FIT}}


@pytest.mark.asyncio
async def test_the_sizing_fit_asks_for_the_parts_that_set_the_size_and_changes_only_those(tmp_path: Path) -> None:
    eng, path, before = _planned(tmp_path)
    model = Scripted(eng, [{"protocol": {"optimisation": {"evaluation_budget": SMALLER}}}])
    patch = await eng._node_evidence_gate(dict(FIT_STATE))
    assert len(model.prompts) == 1
    _asked_for_parts(model.prompts[0], "optimisation")
    assert patch["evidence_assessment"]["route"] == "redesign", patch["evidence_assessment"]
    assert "about 400 settings fit" in model.prompts[0] and "`thresholds`" not in model.prompts[0].split("Change only")[1]
    after = path.read_text(encoding="utf-8")
    assert plan.raw_design_block(after)["protocol"]["optimisation"]["evaluation_budget"] == SMALLER
    _only_these_changed(before, after, "optimisation", "simplifications")
    assert (eng.fi_dir / "plan_answers" / "001.txt").is_file(), "the raw reply is kept"
    assert plan.history(eng.quest_root)[-1]["by"] == "engine"


@pytest.mark.asyncio
async def test_a_sizing_reply_that_names_a_part_outside_the_size_is_refused_and_asked_once_more(tmp_path: Path) -> None:
    eng, path, before = _planned(tmp_path)
    wide = {"protocol": {"optimisation": {"evaluation_budget": SMALLER}, "thresholds": {"max_error": 9.0}}}
    model = Scripted(eng, [wide, {"protocol": {"optimisation": {"evaluation_budget": SMALLER}}}])
    patch = await eng._node_evidence_gate(dict(FIT_STATE))
    assert patch["evidence_assessment"]["route"] == "redesign"
    assert len(model.prompts) == 2
    assert "Your last answer was not used" in model.prompts[1] and "protocol.thresholds" in model.prompts[1]
    after = path.read_text(encoding="utf-8")
    assert plan.raw_design_block(after)["protocol"]["thresholds"] == {"max_error": 0.05}, "the threshold is the plan's own"
    _only_these_changed(before, after, "optimisation", "simplifications")
    assert len(list((eng.fi_dir / "plan_answers").glob("*.txt"))) == 2, "both raw replies are kept"


@pytest.mark.asyncio
async def test_a_sizing_reply_refused_twice_leaves_plan_md_untouched_and_the_stop_stands(tmp_path: Path) -> None:
    eng, path, before = _planned(tmp_path)
    wide = {"protocol": {"thresholds": {"max_error": 9.0}}}
    Scripted(eng, [wide, wide])
    patch = await eng._node_evidence_gate(dict(FIT_STATE))
    assert patch["evidence_assessment"]["route"] == "stuck"
    assert path.read_text(encoding="utf-8") == before


def test_the_parts_a_sizing_fit_may_change_come_from_what_the_request_asks_and_the_plans_own_keys() -> None:
    from core.engine import _fit_scope

    sweep = {"grid": {"a": [1, 2]}, "sub_studies": [], "runs_per_setting": 3, "oracles": [], "thresholds": {}}
    assert set(_fit_scope({"search": False}, sweep).names()) == {"grid", "sub_studies", "runs_per_setting", "simplifications"}
    searched = _fit_scope(FIT, {"optimisation": {"evaluation_budget": {}, "grid": {"a": [1]}, "constraints": []}})
    assert searched.inside == {"optimisation": ("evaluation_budget", "grid")}
    assert "evaluation_budget" in _fit_request("too long", FIT)


# --- a search whose objective did not move ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_flat_objective_repair_asks_for_how_the_design_is_described_and_nothing_else(tmp_path: Path) -> None:
    from tests.test_flat_objective_redesign import FACT, _flat_state, _planned as planned_flat

    eng, _model = await planned_flat(tmp_path)
    path = plan.plan_path(eng.quest_root)
    before = path.read_text(encoding="utf-8")
    block = copy.deepcopy(plan.raw_design_block(before)["protocol"]["optimisation"])
    block["design_variables"][0]["high"] = 9.5
    model = Scripted(eng, [{"protocol": {"optimisation": block}}])
    from core.engine import _flat_request

    done = await eng._flat_rewrite(_flat_state(), _flat_request(FACT))
    assert done["version"] >= 2
    _asked_for_parts(model.prompts[0], "optimisation", "grid", "in_each_run", "sub_studies", "numerical_settings")
    after = path.read_text(encoding="utf-8")
    assert plan.raw_design_block(after)["protocol"]["optimisation"]["design_variables"][0]["high"] == 9.5
    _only_these_changed(before, after, "optimisation")


@pytest.mark.asyncio
async def test_the_flat_objective_repair_refuses_a_reply_that_eases_a_check(tmp_path: Path) -> None:
    from tests.test_flat_objective_redesign import FACT, _flat_state, _planned as planned_flat
    from core.engine import _flat_request

    eng, _model = await planned_flat(tmp_path)
    path = plan.plan_path(eng.quest_root)
    before = path.read_text(encoding="utf-8")
    eased = [{**o, "tolerance": 0.5} for o in plan.raw_design_block(before)["protocol"]["oracles"]]
    model = Scripted(eng, [{"protocol": {"oracles": eased}}] * 2)
    with pytest.raises(ValueError, match="protocol.oracles"):
        await eng._flat_rewrite(_flat_state(), _flat_request(FACT))
    assert len(model.prompts) == 2
    assert path.read_text(encoding="utf-8") == before


# --- where a check's expected value comes from ------------------------------------------------------------------------


def _research_plan(tmp_path: Path) -> tuple[Engine, Path, str]:
    """A plan under rigor_profile research whose checks do not say where their expected values come from."""
    from tests.test_plan_sources_way_forward import GOOD_MODEL, SOURCES, _cfg, _oracles

    eng = Engine(_cfg(tmp_path))
    eng.config = eng.config.model_copy(update={"rigor_profile": "research"})
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    design = {"hypothesis": "a wider source prints the line best", "method": "sweep sigma",
              "protocol": {"grid": {"sigma": [0.3, 0.5]}, "oracles": _oracles(), "model": GOOD_MODEL}}
    path.write_text(plan.render("source", {}, design, sources=SOURCES), encoding="utf-8")
    return eng, path, path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_the_sources_fill_asks_for_the_checks_sources_and_changes_only_those(tmp_path: Path) -> None:
    from tests.test_plan_sources_way_forward import STATE

    eng, path, before = _research_plan(tmp_path)
    names = [o["name"] for o in plan.raw_design_block(before)["protocol"]["oracles"]]
    reply = {"protocol": {"oracles": [{"name": names[0], "reference": "derivation: sum of S = 1 by definition",
                                       "kind": "invariant"}]}}
    model = Scripted(eng, [reply])
    await eng._fill_plan_sources(dict(STATE))
    _asked_for_parts(model.prompts[0], "oracles")
    after = path.read_text(encoding="utf-8")
    old, new = plan.raw_design_block(before)["protocol"]["oracles"], plan.raw_design_block(after)["protocol"]["oracles"]
    assert new[0]["reference"] == "derivation: sum of S = 1 by definition" and new[1] == old[1]
    _only_these_changed(before, after, "oracles")


@pytest.mark.asyncio
async def test_the_sources_fill_refuses_a_reply_that_changes_a_checks_number(tmp_path: Path) -> None:
    from tests.test_plan_sources_way_forward import STATE

    eng, path, before = _research_plan(tmp_path)
    name = plan.raw_design_block(before)["protocol"]["oracles"][0]["name"]
    bad = {"protocol": {"oracles": [{"name": name, "reference": "derivation: x = 1 by definition", "expected": 7.0}]}}
    model = Scripted(eng, [bad, bad])
    await eng._fill_plan_sources(dict(STATE))
    assert len(model.prompts) == 2 and "changes `expected`" in model.prompts[1]
    assert path.read_text(encoding="utf-8") == before


# --- a protocol that declares no check, and the checks' numbers -----------------------------------------------------------

ORACLE = {"name": "closed_form", "kind": "special_case", "check": "the limit with no fins", "expected": 0.5,
          "tolerance": 0.01, "reference": "derivation: the no-fin limit gives 0.5 by definition", "case": {"n": 1},
          "measure": "ratio"}


@pytest.mark.asyncio
async def test_declaring_a_check_asks_for_the_checks_alone(tmp_path: Path) -> None:
    design = _design()
    design["protocol"].pop("oracles")
    eng, path, before = _planned(tmp_path, design)
    model = Scripted(eng, [{"protocol": {"oracles": [ORACLE]}}])
    assert await eng._declare_oracles() is True
    _asked_for_parts(model.prompts[0], "oracles", "criteria")
    after = path.read_text(encoding="utf-8")
    assert [o["name"] for o in plan.raw_design_block(after)["protocol"]["oracles"]] == ["closed_form"]
    _only_these_changed(before, after, "oracles", prose=False)


@pytest.mark.asyncio
async def test_declaring_a_check_refuses_a_reply_that_also_moves_the_thresholds(tmp_path: Path) -> None:
    design = _design()
    design["protocol"].pop("oracles")
    eng, path, before = _planned(tmp_path, design)
    wide = {"protocol": {"oracles": [ORACLE], "thresholds": {"max_error": 9.0}}}
    model = Scripted(eng, [wide, {"protocol": {"oracles": [ORACLE]}}])
    assert await eng._declare_oracles() is True
    assert len(model.prompts) == 2 and "protocol.thresholds" in model.prompts[1]
    _only_these_changed(before, path.read_text(encoding="utf-8"), "oracles", prose=False)


@pytest.mark.asyncio
async def test_completing_a_checks_numbers_may_change_those_numbers_alone(tmp_path: Path) -> None:
    eng, path, before = _planned(tmp_path)
    bad = {"protocol": {"oracles": [{"name": "no_gain", "expected": 0, "tolerance": 0.02, "check": "no fin removes heat"}]}}
    good = {"protocol": {"oracles": [{"name": "no_gain", "expected": 0, "tolerance": 0.03}]}}
    model = Scripted(eng, [bad, good])
    assert await eng._declare_oracles(["The check 'no_gain' has no numeric expected value."]) is True
    assert len(model.prompts) == 2 and "changes `check`" in model.prompts[1]
    after = path.read_text(encoding="utf-8")
    assert plan.raw_design_block(after)["protocol"]["oracles"][1]["tolerance"] == 0.03
    assert plan.raw_design_block(after)["protocol"]["oracles"][1]["check"] == "no fin adds heat"
    _only_these_changed(before, after, "oracles")


# --- a request about the checks (a reader's objection, a test run, a missing worked example) ---------------------------


@pytest.mark.asyncio
async def test_a_request_about_the_checks_asks_for_the_checks_and_keeps_every_other_part(tmp_path: Path) -> None:
    eng, path, before = _planned(tmp_path)
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    new = [{**old[0], "tolerance": 0.005}, old[1]]
    model = Scripted(eng, [{"protocol": {"oracles": new}}])
    failed = await eng._revise_checks_only("The check 'energy_balance' is too loose; tighten it.")
    assert failed == ""
    _asked_for_parts(model.prompts[0], "oracles", "criteria")
    assert "`model`" not in model.prompts[0].split("Change only")[1]
    after = path.read_text(encoding="utf-8")
    assert plan.raw_design_block(after)["protocol"]["oracles"][0]["tolerance"] == 0.005
    _only_these_changed(before, after, "oracles")


@pytest.mark.asyncio
async def test_a_request_about_the_checks_refuses_a_reply_that_also_names_the_grid(tmp_path: Path) -> None:
    eng, path, before = _planned(tmp_path)
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    wide = {"protocol": {"oracles": [{**old[0], "tolerance": 0.005}, old[1]], "grid": {"fin_spacing": [1, 2]}}}
    model = Scripted(eng, [wide, wide])
    failed = await eng._revise_checks_only("Tighten the check 'energy_balance'.")
    assert "could not be rewritten" in failed and "protocol.grid" in failed
    assert len(model.prompts) == 2
    assert path.read_text(encoding="utf-8") == before


# --- a reply with no JSON, and the sections shown from the block ---------------------------------------------------------


@pytest.mark.asyncio
async def test_a_reply_with_no_json_is_asked_once_more_and_then_ends_as_a_failed_repair(tmp_path: Path) -> None:
    from tests.test_plan_sources_way_forward import STATE

    eng, path, before = _research_plan(tmp_path)
    name = plan.raw_design_block(before)["protocol"]["oracles"][0]["name"]
    prose = "I filled the sources in, as asked."
    good = {"protocol": {"oracles": [{"name": name, "reference": "derivation: x = 1 by definition"}]}}
    # no JSON twice (the shorter re-ask inside one request), then the repair's own re-ask gets a usable reply
    model = Scripted(eng, [prose, prose, good])
    await eng._fill_plan_sources(dict(STATE))
    assert len(model.prompts) == 3 and "Your last answer was not used" in model.prompts[2]
    assert "not one JSON object" in model.prompts[2]
    assert plan.raw_design_block(path.read_text(encoding="utf-8"))["protocol"]["oracles"][0]["reference"].startswith("derivation")


@pytest.mark.asyncio
async def test_a_reply_with_no_json_at_all_leaves_the_plan_and_raises_the_error_callers_catch(tmp_path: Path) -> None:
    eng, path, before = _planned(tmp_path)
    Scripted(eng, ["no json here"] * 4)
    with pytest.raises(ValueError, match="plan.md is unchanged"):
        await eng._revise_plan_parts("change it", path, scope=plan_scope.PartScope(parts=("thresholds",)), note="n")
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.asyncio
async def test_the_sections_shown_from_the_block_follow_a_change_without_a_finish(tmp_path: Path) -> None:
    eng, path, before = _planned(tmp_path)
    Scripted(eng, [{"protocol": {"optimisation": {"evaluation_budget": SMALLER}}}])
    await eng._revise_plan_parts("smaller", path, scope=plan_scope.PartScope(inside={"optimisation": ("evaluation_budget",)}),
                                 note="n")
    after = path.read_text(encoding="utf-8")
    assert plan.refresh_optimisation_section(plan.refresh_model_section(after)) == after
    assert "2 starting points × 20" in after


# --- a change of the checks may not hold a commission's limit against its direction ------------------------------------
# A made-up commission states the drain rate at ten cells only as "at least 0.5". A rewrite of the checks that adds a cap
# on that quantity at that case would fail an honest 0.53; FI does not take it, says so in plan.md and records it.

TEN = {"n_cells": 10}
FLOOR = {"name": "drain rate floor", "kind": "published_value", "check": "the drain rate at ten cells", "case": TEN,
         "measure": "drain_rate", "expected": 0.5, "tolerance": 0.005, "reference": "the commission"}
CAP = {"name": "drain rate not overestimated", "kind": "special_case", "check": "the drain rate is not above the floor",
       "case": TEN, "measure": "max(0, drain_rate - 0.51)", "expected": 0, "tolerance": 1e-6,
       "reference": "derivation: the floor is about the value"}
FLOOR_MET = {"name": "floor met", "oracle": "drain rate floor", "use": "error", "direction": "lower", "target": 0,
             "tolerance": 1e-6}


def _with_limit(tmp_path: Path, *extra: dict[str, Any], criteria: list[Any] | None = None) -> tuple[Engine, Path, str]:
    from core import commission

    design = _design()
    design["protocol"]["oracles"] = [*design["protocol"]["oracles"], copy.deepcopy(FLOOR), *copy.deepcopy(list(extra))]
    if criteria is not None:
        design["protocol"]["criteria"] = copy.deepcopy(criteria)
    eng, path, text = _planned(tmp_path, design)
    data = {"known_values": [{"name": "drain rate floor", "value": 0.5, "tolerance": 0.005, "bound": "at_least",
                              "case": "ten cells", "passage": "the drain rate is at least 0.5",
                              "source": {"title": "A made-up note", "file": "note.md"}}]}
    staged = commission.staged_path(eng.quest_root)
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text(json.dumps(data), encoding="utf-8")
    return eng, path, text


def _names(text: str) -> list[str]:
    return [str(o.get("name") if isinstance(o, dict) else o) for o in plan.raw_design_block(text)["protocol"]["oracles"]]


def _versions(eng: Engine) -> list[str]:
    return [p.read_text(encoding="utf-8") for p in sorted((eng.quest_root / ".fi" / "plan_versions").glob("plan.v*.md"))]


@pytest.mark.asyncio
async def test_a_cap_on_an_at_least_value_that_a_change_of_the_checks_adds_is_not_taken(tmp_path: Path) -> None:
    eng, path, before = _with_limit(tmp_path)
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    crit = {"name": "not overestimated", "oracle": CAP["name"], "use": "error", "direction": "lower", "target": 0,
            "tolerance": 1e-6}
    Scripted(eng, [{"protocol": {"oracles": [{**old[0], "tolerance": 0.005}, *old[1:], CAP], "criteria": [crit]}}])
    assert await eng._revise_checks_only("The reader asks for an upper check on the drain rate.") == ""
    after = path.read_text(encoding="utf-8")
    assert plan.parse(after).design is not None
    assert CAP["name"] not in _names(after) and "drain rate floor" in _names(after)
    assert plan.raw_design_block(after)["protocol"]["oracles"][0]["tolerance"] == 0.005, "the rest of the change is taken"
    assert not plan.raw_design_block(after)["protocol"].get("criteria"), "the criterion that read the cap is left out"
    assert f"FI did not take the check '{CAP['name']}'" in after and "at least 0.5" in after and "It was not added." in after
    assert "The criterion 'not overestimated' that read it was not taken from the change." in after
    assert after.count(f"FI did not take the check '{CAP['name']}'") == 1
    assert all("max(0, drain_rate - 0.51)" not in v for v in _versions(eng)), "no written version holds the cap"
    refused = json.loads((eng.quest_root / ".fi" / "oracle_review.json").read_text(encoding="utf-8"))["direction_refused"]
    assert [r["check"] for r in refused] == [CAP["name"]] and refused[0]["known_value"] == "drain rate floor"


@pytest.mark.asyncio
async def test_a_check_a_change_turned_into_a_point_on_an_at_least_value_gets_its_earlier_version_back(tmp_path: Path) -> None:
    sane = {"name": "drain rate sane", "kind": "special_case", "check": "the drain rate is not far below the floor",
            "case": TEN, "measure": "max(0, 0.45 - drain_rate)", "expected": 0, "tolerance": 1e-6,
            "reference": "derivation: a loose floor"}
    eng, path, before = _with_limit(tmp_path, sane)
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    point = {**sane, "measure": "drain_rate", "expected": 0.5, "tolerance": 1e-3}
    Scripted(eng, [{"protocol": {"oracles": [*old[:-1], point]}}])
    assert await eng._revise_checks_only("Compare the drain rate with the printed value.") == ""
    after = path.read_text(encoding="utf-8")
    assert plan.raw_design_block(after)["protocol"]["oracles"][-1] == plan.raw_design_block(before)["protocol"]["oracles"][-1]
    assert "The earlier version is kept." in after
    # the known negative: a change that keeps to the floor's side is taken
    tighter = {**sane, "measure": "max(0, 0.49 - drain_rate)"}
    Scripted(eng, [{"protocol": {"oracles": [*old[:-1], tighter]}}])
    assert await eng._revise_checks_only("Tighten the loose floor.") == ""
    assert plan.raw_design_block(path.read_text(encoding="utf-8"))["protocol"]["oracles"][-1]["measure"] == tighter["measure"]


@pytest.mark.asyncio
async def test_a_change_that_drops_the_commission_check_for_a_point_gets_the_check_and_its_criterion_back(
        tmp_path: Path) -> None:
    eng, path, before = _with_limit(tmp_path, criteria=[FLOOR_MET])
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    point = {"name": "drain rate equals the quoted figure", "kind": "published_value", "check": "the quoted figure",
             "case": TEN, "measure": "abs(drain_rate - 0.5002)", "expected": 0, "tolerance": 2e-5,
             "reference": "the source's quoted figure"}
    Scripted(eng, [{"protocol": {"oracles": [*old[:2], point], "criteria": [{**FLOOR_MET, "oracle": point["name"]}]}}])
    assert await eng._revise_checks_only("Compare the limit with the quoted figure.") == ""
    after = path.read_text(encoding="utf-8")
    assert plan.parse(after).design is not None
    assert point["name"] not in _names(after)
    assert [o for o in plan.raw_design_block(after)["protocol"]["oracles"] if o["name"] == "drain rate floor"] == [
        plan.raw_design_block(before)["protocol"]["oracles"][2]], "the commission check comes back whole"
    assert plan.raw_design_block(after)["protocol"]["criteria"] == plan.raw_design_block(before)["protocol"]["criteria"]


@pytest.mark.asyncio
async def test_a_plan_with_no_commission_takes_the_same_cap(tmp_path: Path) -> None:
    eng, path, before = _planned(tmp_path, _design(oracles=[*_design()["protocol"]["oracles"], FLOOR]))
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    Scripted(eng, [{"protocol": {"oracles": [*old, CAP]}}])
    assert await eng._revise_checks_only("Add an upper check.") == ""
    after = path.read_text(encoding="utf-8")
    assert CAP["name"] in _names(after) and "FI did not take" not in after


@pytest.mark.asyncio
async def test_a_checks_numbers_moved_against_the_direction_come_back_with_the_criterion_that_reads_it(
        tmp_path: Path) -> None:
    """The ask for a check's numbers (``_declare_scope(True)``) may change only its numbers; numbers that make a plan's
    own check a point on the floor's quantity are not taken, the check keeps its earlier numbers, and the plan's own
    criterion that reads it stays (no criterion of the change read it, so none is named)."""
    sane = {"name": "drain rate sane", "kind": "special_case", "check": "the drain rate is near its usual value",
            "case": TEN, "measure": "drain_rate", "expected": 0.6, "tolerance": 0.2, "reference": "derivation: a wide band"}
    met = {"name": "sane met", "oracle": "drain rate sane", "use": "error", "direction": "lower", "target": 0,
           "tolerance": 0.2}
    eng, path, before = _with_limit(tmp_path, sane, criteria=[met])
    Scripted(eng, [{"protocol": {"oracles": [{"name": "drain rate sane", "expected": 0.5, "tolerance": 1e-3}]}}])
    assert await eng._declare_oracles(["The check 'drain rate sane' needs its numbers."]) is True
    after = path.read_text(encoding="utf-8")
    assert plan.parse(after).design is not None
    block = plan.raw_design_block(after)["protocol"]
    assert [o for o in block["oracles"] if o["name"] == "drain rate sane"] == [
        o for o in plan.raw_design_block(before)["protocol"]["oracles"] if o["name"] == "drain rate sane"]
    assert block["criteria"] == plan.raw_design_block(before)["protocol"]["criteria"]
    assert "FI did not take the check 'drain rate sane'" in after and "The earlier version is kept." in after
    assert "The criterion" not in after


@pytest.mark.asyncio
async def test_a_criterion_the_rewrite_dropped_with_a_check_it_changed_stays_out_when_the_check_is_kept_by_name(
        tmp_path: Path) -> None:
    """The rewrite changed the floor's tolerance (FI keeps the commission's) and replaced the floor's criterion with one on
    a new check, five criteria in all. The commission check comes through by its name, but the floor was changed, not
    dropped, so its criterion is the rewrite's: it does not come back on top of the five (a sixth made the plan
    unreadable and the whole rewrite was put back, the new check with it)."""
    def crit(name: str, oracle: str) -> dict[str, Any]:
        return {"name": name, "oracle": oracle, "use": "error", "direction": "lower", "target": 0, "tolerance": 0.01}

    own = [crit("balance one", "energy_balance"), crit("balance two", "energy_balance"), crit("gain one", "no_gain"),
           crit("gain two", "no_gain")]
    eng, path, before = _with_limit(tmp_path, criteria=[*own, crit("floor met", "drain rate floor")])
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    new_check = {"name": "heat out of the fins", "kind": "invariant", "check": "heat out equals heat in", "case": {"n": 1},
                 "measure": "abs(heat_out - heat_in)", "expected": 0, "tolerance": 0.01, "reference": "derivation: steady state"}
    reply = {"protocol": {"oracles": [*old[:2], {**old[2], "tolerance": 0.001}, new_check],
                          "criteria": [*own, crit("heat out", "heat out of the fins")]}}
    Scripted(eng, [reply])
    assert await eng._revise_checks_only("Add a check of the heat out.") == ""
    after = path.read_text(encoding="utf-8")
    assert plan.parse(after).design is not None
    assert "heat out of the fins" in _names(after) and "drain rate floor" in _names(after)
    assert len(plan.raw_design_block(after)["protocol"]["criteria"]) == 5


SANE_AT_TWENTY = {"name": "drain rate sane", "kind": "special_case", "check": "the drain rate at twenty cells",
                  "case": {"n_cells": 20}, "measure": "drain_rate", "expected": 0.5, "tolerance": 0.001,
                  "reference": "derivation: a made-up point at another case"}


@pytest.mark.asyncio
@pytest.mark.parametrize("flags", [{"isolation": True}, {"equations": True}, {"isolation": True, "equations": True}])
async def test_a_check_the_tolerance_guard_tightens_into_a_point_on_an_at_least_value_gets_its_earlier_version_back(
        tmp_path: Path, flags: dict[str, bool]) -> None:
    """A reader objected to a check's case. The rewrite moves the plan's own point check to the commission's case with a
    wide tolerance (it passes every honest value, so the merge of the reply takes it); then FI's guard that no tolerance
    loosens puts the earlier tight one back, and the check FI would write is a point on the at-least value at its case.
    FI judges the list it writes, not the reply: the check keeps its earlier version and plan.md says why once."""
    eng, path, before = _with_limit(tmp_path, SANE_AT_TWENTY)
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    moved = {**SANE_AT_TWENTY, "case": dict(TEN), "tolerance": 0.2}
    Scripted(eng, [{"protocol": {"oracles": [*old[:-1], moved]}}])
    assert await eng._revise_checks_only("The case of 'drain rate sane' was objected to.", **flags) == ""
    after = path.read_text(encoding="utf-8")
    assert plan.parse(after).design is not None
    written = [o for o in plan.raw_design_block(after)["protocol"]["oracles"] if o["name"] == "drain rate sane"]
    assert written == [old[-1]], written
    assert after.count("FI did not take the check 'drain rate sane'") == 1 and "The earlier version is kept." in after
    refused = json.loads((eng.quest_root / ".fi" / "oracle_review.json").read_text(encoding="utf-8"))["direction_refused"]
    assert [r["check"] for r in refused] == ["drain rate sane"]
    assert all(not (o.get("case") == TEN and o.get("tolerance") == 0.001)
               for v in _versions(eng) for o in (plan.raw_design_block(v) or {}).get("protocol", {}).get("oracles") or []
               if isinstance(o, dict) and o.get("name") == "drain rate sane"), "no written version holds the point"


@pytest.mark.asyncio
async def test_without_the_tolerance_guard_the_same_moved_band_is_taken(tmp_path: Path) -> None:
    """The known negative of the test above: with no objection to the case, the moved check keeps its wide tolerance,
    which every honest value passes, and is taken."""
    eng, path, before = _with_limit(tmp_path, SANE_AT_TWENTY)
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    Scripted(eng, [{"protocol": {"oracles": [*old[:-1], {**SANE_AT_TWENTY, "case": dict(TEN), "tolerance": 0.2}]}}])
    assert await eng._revise_checks_only("Move the check to the commission's case.") == ""
    after = path.read_text(encoding="utf-8")
    written = [o for o in plan.raw_design_block(after)["protocol"]["oracles"] if o["name"] == "drain rate sane"][0]
    assert written["case"] == TEN and written["tolerance"] == 0.2 and "FI did not take" not in after


@pytest.mark.asyncio
async def test_an_expected_value_put_back_from_its_own_formula_never_makes_a_point_on_an_at_least_value(
        tmp_path: Path) -> None:
    """The rewrite moved a check's expected value off its own formula (0.5525 for a formula that gives 0.5) and narrowed
    it, a band every honest value passes; FI puts a number the rewrite moved off its formula back afterwards, which
    would leave 0.5 +- 0.0476 at the commission's case, failing an honest 0.55. FI judges a check by the number its own
    formula gives as well as the one typed, so the change is not taken and the check keeps its earlier version."""
    wide = {"name": "drain rate sane", "kind": "special_case", "check": "the drain rate near its usual value",
            "case": dict(TEN), "measure": "drain_rate", "expected": 0.5, "expected_formula": "0.5", "tolerance": 0.2,
            "reference": "derivation: a made-up wide band"}
    eng, path, before = _with_limit(tmp_path, wide)
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    Scripted(eng, [{"protocol": {"oracles": [*old[:-1], {**wide, "expected": 0.5525, "tolerance": 0.0476}]}}])
    assert await eng._revise_checks_only("Narrow the check of the usual value.") == ""
    after = path.read_text(encoding="utf-8")
    written = [o for o in plan.raw_design_block(after)["protocol"]["oracles"] if o["name"] == "drain rate sane"][0]
    assert written["tolerance"] == 0.2 and written["expected"] == 0.5, written
    assert "FI did not take the check 'drain rate sane'" in after


@pytest.mark.asyncio
async def test_a_dropped_commission_check_comes_back_with_its_criterion_only_while_there_is_room_and_says_so(
        tmp_path: Path) -> None:
    """The rewrite dropped the floor and its criterion and added a check with its own criterion, five criteria in all.
    The floor comes back whole; its criterion would be a sixth (the most a plan may have), so it does not come back,
    and plan.md says which criterion of the check put back was not put back and why."""
    def crit(name: str, oracle: str) -> dict[str, Any]:
        return {"name": name, "oracle": oracle, "use": "error", "direction": "lower", "target": 0, "tolerance": 0.01}

    own = [crit("balance one", "energy_balance"), crit("balance two", "energy_balance"), crit("gain one", "no_gain"),
           crit("gain two", "no_gain")]
    eng, path, before = _with_limit(tmp_path, criteria=[*own, crit("floor met", "drain rate floor")])
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    new_check = {"name": "heat out of the fins", "kind": "invariant", "check": "heat out equals heat in", "case": {"n": 1},
                 "measure": "abs(heat_out - heat_in)", "expected": 0, "tolerance": 0.01, "reference": "derivation: steady state"}
    Scripted(eng, [{"protocol": {"oracles": [*old[:2], new_check], "criteria": [*own, crit("heat out", "heat out of the fins")]}}])
    assert await eng._revise_checks_only("Add a check of the heat out.") == ""
    after = path.read_text(encoding="utf-8")
    assert plan.parse(after).design is not None
    block = plan.raw_design_block(after)["protocol"]
    assert [o for o in block["oracles"] if o["name"] == "drain rate floor"] == [old[2]], "the floor comes back whole"
    assert [c["name"] for c in block["criteria"]] == ["balance one", "balance two", "gain one", "gain two", "heat out"]
    assert "'floor met'" in after and "was not put back" in after
    # the known positive: with room for it, the criterion comes back and nothing is said
    eng, path, before = _with_limit(tmp_path / "room", criteria=[*own[:3], crit("floor met", "drain rate floor")])
    old = plan.raw_design_block(before)["protocol"]["oracles"]
    Scripted(eng, [{"protocol": {"oracles": [*old[:2], new_check], "criteria": [*own[:3], crit("heat out", "heat out of the fins")]}}])
    assert await eng._revise_checks_only("Add a check of the heat out.") == ""
    after = path.read_text(encoding="utf-8")
    assert "floor met" in [c["name"] for c in plan.raw_design_block(after)["protocol"]["criteria"]]
    assert "was not put back" not in after


def test_a_change_whose_design_cannot_be_read_is_taken_as_it_came_with_a_warning(tmp_path: Path, monkeypatch: Any) -> None:
    """The direction rule never stops a change it cannot apply: when either plan's design cannot be read it takes the
    change as it came, and run.log says so."""
    eng, _path, before = _with_limit(tmp_path)
    said: list[str] = []
    monkeypatch.setattr(eng._log, "warning", lambda msg, *args, **kw: said.append(msg % args if args else msg))
    unreadable = "# Plan\n\nno design block\n"
    assert eng._keep_limits_direction(before, unreadable) == unreadable
    assert any("could not be read" in s and "taken as it came" in s for s in said), said


# --- the plan says it was made smaller only when FI's own count of what it keeps is smaller ---------------------------

GRID_FIT = {"seconds_per_setting": 2.0, "at_least": False, "settings": 12, "settings_that_fit": 6, "limit_s": 36.0,
            "search": False}
GRID_STATE = {**FIT_STATE, "exec_result": {**FIT_STATE["exec_result"], "too_long_fit": GRID_FIT}}
SMALLER_NOTE = {"id": "S9", "replaces": "every value of x", "because": "made smaller to fit the time; its own claim: 3 settings",
                "effect": "the curve in x is coarser", "probe": "rerun at the dropped values of x and compare"}


def _grid_design() -> dict[str, Any]:
    design = _design()
    design["study_type"] = "measure"
    design["protocol"].pop("optimisation")
    design["protocol"].update({"grid": {"x": [1, 2, 3, 4], "y": [10, 20, 30]}, "runs_per_setting": 4})
    return design


def _grid_planned(tmp_path: Path) -> tuple[Engine, Path, str]:
    eng, path, text = _planned(tmp_path, _grid_design())
    assert plan.raw_design_block(text)["protocol"]["grid"]["x"] == [1, 2, 3, 4], "the fixture's grid is read"
    return eng, path, text


def _simplifications(text: str) -> list[Any]:
    return plan.raw_design_block(text)["protocol"].get("simplifications") or []


def _refused_grid_reply() -> dict[str, Any]:
    # drops `y` altogether: FI's reader refuses the grid (a setting the plan compared may not leave), the entry is readable
    return {"protocol": {"grid": {"x": [1, 2]}, "simplifications": [SMALLER_NOTE]}}


@pytest.mark.asyncio
async def test_an_answer_whose_grid_is_refused_records_no_cut_and_is_asked_once_more(tmp_path: Path) -> None:
    eng, path, before = _grid_planned(tmp_path)
    model = Scripted(eng, [_refused_grid_reply(),
                           {"protocol": {"grid": {"x": [1, 4], "y": [10, 20, 30]}, "simplifications": [SMALLER_NOTE]}}])
    patch = await eng._node_evidence_gate(dict(GRID_STATE))
    assert len(model.prompts) == 2, "the one second ask the engine already made"
    assert "Your last answer was not used" in model.prompts[1] and "`y`" in model.prompts[1]
    assert patch["evidence_assessment"]["route"] == "redesign"
    after = path.read_text(encoding="utf-8")
    assert plan.raw_design_block(after)["protocol"]["grid"]["x"] == [1, 4]
    assert [e["id"] for e in _simplifications(after)] == ["S9"]


@pytest.mark.asyncio
async def test_an_answer_whose_grid_is_refused_twice_leaves_the_plan_without_the_entry_and_the_stop_stands(tmp_path: Path) -> None:
    eng, path, before = _grid_planned(tmp_path)
    Scripted(eng, [_refused_grid_reply(), _refused_grid_reply()])
    patch = await eng._node_evidence_gate(dict(GRID_STATE))
    assert patch["evidence_assessment"]["route"] == "stuck"
    assert path.read_text(encoding="utf-8") == before and not _simplifications(before)


@pytest.mark.asyncio
async def test_an_accepted_smaller_grid_is_recorded_with_its_entry(tmp_path: Path) -> None:
    eng, path, before = _grid_planned(tmp_path)
    model = Scripted(eng, [{"protocol": {"grid": {"x": [1, 4], "y": [10, 20, 30]}, "simplifications": [SMALLER_NOTE]}}])
    patch = await eng._node_evidence_gate(dict(GRID_STATE))
    assert len(model.prompts) == 1 and patch["evidence_assessment"]["route"] == "redesign"
    after = path.read_text(encoding="utf-8")
    assert plan.raw_design_block(after)["protocol"]["grid"]["x"] == [1, 4]
    assert [e["id"] for e in _simplifications(after)] == ["S9"]
    why = _simplifications(after)[0]["because"]
    assert "FI's count: 12 settings -> 6, 4 runs each -> 4, 48 trials -> 24" in why, why
    assert "its own claim" not in why, "the model's own reason is dropped"
    entry = _simplifications(after)[0]
    assert entry["replaces"] == "the study as planned: 12 settings, 4 runs each, 48 trials", entry["replaces"]


@pytest.mark.asyncio
async def test_a_runs_only_answer_is_taken_and_the_entry_states_fis_counts(tmp_path: Path) -> None:
    eng, path, before = _grid_planned(tmp_path)
    model = Scripted(eng, [{"protocol": {"runs_per_setting": 1, "simplifications": [SMALLER_NOTE]}}])
    patch = await eng._node_evidence_gate(dict(GRID_STATE))
    assert len(model.prompts) == 1 and patch["evidence_assessment"]["route"] == "redesign"
    after = path.read_text(encoding="utf-8")
    assert plan.raw_design_block(after)["protocol"]["runs_per_setting"] == 1
    why = _simplifications(after)[0]["because"]
    assert "FI's count: 12 settings -> 12, 4 runs each -> 1, 48 trials -> 12" in why, why


@pytest.mark.asyncio
async def test_an_accepted_grid_that_is_not_smaller_records_no_cut(tmp_path: Path) -> None:
    eng, path, before = _grid_planned(tmp_path)
    same = {"protocol": {"grid": {"x": [1, 2, 3, 4], "y": [10, 20, 30]}, "simplifications": [SMALLER_NOTE]}}
    Scripted(eng, [same, same])
    patch = await eng._node_evidence_gate(dict(GRID_STATE))
    assert patch["evidence_assessment"]["route"] == "stuck"
    assert path.read_text(encoding="utf-8") == before and not _simplifications(path.read_text(encoding="utf-8"))


def test_what_counts_as_a_study_made_smaller_is_fi_own_count_of_settings_and_evaluations() -> None:
    from core.engine import _fit_made_smaller

    grid = {"x": [1, 2, 3, 4], "y": [10, 20]}
    assert _fit_made_smaller({"grid": grid}, {"grid": {"x": [1, 4], "y": [10, 20]}})
    assert not _fit_made_smaller({"grid": grid}, {"grid": grid})
    assert _fit_made_smaller({"grid": grid, "runs_per_setting": 8}, {"grid": grid, "runs_per_setting": 2}), "fewer trials"
    assert _fit_made_smaller({"grid": grid, "runs_per_setting": 2}, {"grid": {"x": [1], "y": [10]}, "runs_per_setting": 5}), "fewer trials"
    assert not _fit_made_smaller({"grid": grid, "runs_per_setting": 2}, {"grid": {"x": [1, 2, 3, 4], "y": [10]}, "runs_per_setting": 6})
    big = {"optimisation": {"evaluation_budget": {"starts": 4, "per_start": 60}}}
    small = {"optimisation": {"evaluation_budget": SMALLER}}
    assert _fit_made_smaller(big, small) and not _fit_made_smaller(small, big) and not _fit_made_smaller(big, big)
    assert _fit_made_smaller({}, {"grid": grid}), "a protocol FI cannot count is not judged"


@pytest.mark.asyncio
async def test_an_answer_taken_with_no_entry_of_its_own_gets_one_written_by_fi(tmp_path: Path) -> None:
    eng, path, before = _grid_planned(tmp_path)
    Scripted(eng, [{"protocol": {"runs_per_setting": 1}}])
    patch = await eng._node_evidence_gate(dict(GRID_STATE))
    assert patch["evidence_assessment"]["route"] == "redesign"
    entry, = _simplifications(path.read_text(encoding="utf-8"))
    assert entry["id"] == "FIT1" and entry["replaces"] == "the study as planned: 12 settings, 4 runs each, 48 trials"
    assert "FI's count: 12 settings -> 12, 4 runs each -> 1, 48 trials -> 12" in entry["because"], entry["because"]
    assert entry["effect"] and entry["probe"]
