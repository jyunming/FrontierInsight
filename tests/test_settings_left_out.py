"""A number the small run gives per value of what each run compares inside it, where the plan says it changes with none of
those settings (RunChecksMixin._settings_the_plan_left_out, contract_parts.changes_inside_a_run): the plan's model is asked
that question afresh; the settings it names go into the plan and the study goes on, and a number it still gives none for is
the code's fault, sent back as before."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

import pytest

from core import contract_parts, frozen_protocol, in_run, plan, small_run

RAIN = {"rainfall": [200, 400, 600]}
DESIGN: dict[str, Any] = {
    "title": "Wheat yield", "hypothesis": "Yield rises with rain.", "method": "Each run grows one field at every rainfall, then fits one slope through the yields.",
    "protocol": {
        "grid": {"nitrogen": [0, 50, 100]}, "in_each_run": RAIN, "runs_per_setting": 5,
        "metrics": [
            {"id": "yield_t", "estimand": "yield at each rainfall", "kind": "mean", "unit": "field",
             "role": "result", "depends_on": ["nitrogen"], "returned": "each_run"},
            {"id": "rain_slope", "estimand": "slope of yield over rainfall", "kind": "mean", "unit": "field",
             "role": "result", "depends_on": ["nitrogen"], "returned": "each_run"}]},
}
PER_RAIN = {"rainfall=200": 1.0, "rainfall=400": 2.0, "rainfall=600": 2.5}


def _record(**values: Any) -> dict[str, Any]:
    return {"key": "k", "crashed": False, "returned": sorted(values), "settings": [
        {"key": "nitrogen=50", "planned": 1, "ok": 1, "failed": 0, "timed_out": False, "values": {k: [v] for k, v in values.items()}}]}


def _engine(tmp_path: Path, answers: dict[str, list[str]], record: dict[str, Any], design: dict[str, Any] = DESIGN) -> tuple[Any, list[str], dict[str, Any]]:
    from core.engine import Engine
    from tests.test_criteria_engine import _config

    eng, prompts = Engine(_config(tmp_path)), []
    eng.fi_dir.mkdir(parents=True, exist_ok=True)
    text = plan.render("wheat", {"in_short": "We grow wheat."}, design)
    plan.plan_path(eng.quest_root).write_text(text, encoding="utf-8")
    (eng.quest_root / small_run.RECORD).write_text(json.dumps(record), encoding="utf-8")

    async def chat(prompt: str, **_kw: Any) -> str:
        prompts.append(prompt)
        return json.dumps({"results": {n: {"role": "result", "depends_on": d, "returned": "each_run", "shape": "number", "bound": None,
                                           "capped": None} for n, d in answers.items()}, "system": None})

    eng._chat, eng._client = chat, object()
    return eng, prompts, {"design": plan.parse(text).design, "iteration": 0}


def _check(eng: Any, state: dict[str, Any]) -> Any:
    return asyncio.run(eng._small_run_checks(state, small_run.read_record(eng.quest_root)))


def _said(eng: Any) -> dict[str, list[str]]:
    protocol = plan.parse(plan.plan_path(eng.quest_root).read_text(encoding="utf-8")).design["protocol"]
    return {m["id"]: m["depends_on"] for m in protocol["metrics"]}


def test_a_right_program_is_not_sent_back_for_a_setting_the_plan_left_out(tmp_path: Path) -> None:
    """The failure: the plan left the rainfall out of both numbers; the code returned the yield at each one, and was sent
    back until the study stopped."""
    record = _record(yield_t=PER_RAIN, rain_slope=0.004)
    eng, prompts, state = _engine(tmp_path, {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]}, record)
    assert [f.quantity for f in small_run.shape_faults(DESIGN["protocol"], record)] == ["yield_t"]
    assert _check(eng, state) is None
    assert _said(eng) == {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]}
    text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    assert "`yield_t` may change with `rainfall`" in text and "`yield_t`: a measured result; may change with `nitrogen`, `rainfall`" in text
    kept = small_run.sent(small_run.read_record(eng.quest_root))
    assert (kept["faults"], kept["count"]) == ([], 0) and kept["asked_again"]["yield_t"]["settings"] == ["rainfall"]
    assert len(prompts) == 1 and "1.0" not in prompts[0] and "may change with `nitrogen`" not in prompts[0], \
        "asked afresh: neither its first answer nor what the code gave is shown"
    # the protocol every later step reads, on a resume too, is the corrected one: nothing is asked or sent again
    assert "yield_t" not in in_run.per_run_names(eng._protocol_block(state))
    assert _check(eng, state) is None and len(prompts) == 1


def test_a_really_wrong_shape_is_still_sent_back(tmp_path: Path) -> None:
    """The slope is one number per run and the code gave one per rainfall: the plan's model still says so."""
    eng, prompts, state = _engine(tmp_path, {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]},
                                  _record(yield_t=PER_RAIN, rain_slope=PER_RAIN))
    sent = _check(eng, state)
    assert sent is not None and "`rain_slope` came back as one number per value" in sent["exec_result"]["stderr_tail"]
    assert "`yield_t` came back" not in sent["exec_result"]["stderr_tail"], "the plan's own omission is not the code's fault"
    assert _said(eng) == {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]}
    kept = small_run.sent(small_run.read_record(eng.quest_root))
    assert (kept["faults"], kept["count"]) == (["per_value:rain_slope"], 1)
    assert {n: a["settings"] for n, a in kept["asked_again"].items()} == {"rain_slope": [], "yield_t": ["rainfall"]}
    assert _check(eng, state) is None and len(prompts) == 1, "each number is asked about once in the quest"


def test_an_answer_that_cannot_be_used_leaves_the_judgement_as_it_was(tmp_path: Path) -> None:
    eng, _prompts, state = _engine(tmp_path, {"yield_t": ["wind"]}, _record(yield_t=PER_RAIN, rain_slope=0.004))
    assert _check(eng, state) is not None and _said(eng)["yield_t"] == ["nitrogen"]

    async def broken(*_a: Any, **_kw: Any) -> str:
        raise RuntimeError("no connection")

    eng, _prompts, state = _engine(tmp_path / "b", {}, _record(yield_t=PER_RAIN, rain_slope=0.004))
    eng._chat = broken
    assert _check(eng, state) is not None and _said(eng)["yield_t"] == ["nitrogen"]


def test_a_searchs_objective_stays_one_number_per_design(tmp_path: Path) -> None:
    """The search reads its objective as one number per design, so the plan is not asked about it."""
    design = copy.deepcopy(DESIGN)
    p = design["protocol"]
    del p["grid"], p["in_each_run"]
    p["optimisation"] = {"objective": {"quantity": "rain_slope", "direction": "minimise"}, "in_each_run": RAIN,
                         "design_variables": [{"name": "nitrogen", "low": 0.0, "high": 100.0, "kind": "continuous"}],
                         "baseline": {"values": {"nitrogen": 50.0}}, "budget": {"evaluations": 50}}
    eng, prompts, state = _engine(tmp_path, {}, _record(rain_slope=PER_RAIN), design)
    protocol = state["design"]["protocol"]
    assert in_run.search_one_number_names(protocol) == ["rain_slope"]
    assert asyncio.run(eng._settings_the_plan_left_out(state, protocol, small_run.read_record(eng.quest_root))) == protocol
    assert prompts == []


@pytest.mark.parametrize("results", [False, True])
def test_a_frozen_plan_is_corrected_only_before_the_study_has_results(tmp_path: Path, results: bool) -> None:
    eng, prompts, state = _engine(tmp_path, {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]},
                                  _record(yield_t=PER_RAIN, rain_slope=0.004))
    frozen_protocol.freeze(eng.quest_root, state["design"]["protocol"], approved_by="auto", source="plan.md")
    if results:
        eng._study_results_recorded = lambda: True
    sent = _check(eng, state)
    now = frozen_protocol.load(eng.quest_root)
    if results:
        assert sent is not None and prompts == [] and now["amendments"] == 0
        return
    assert sent is None and now["amendments"] == 1 and eng._protocol_block(state)["metrics"][0]["depends_on"] == ["nitrogen", "rainfall"]
    assert frozen_protocol.post_hoc(eng.quest_root) == [] and "before any result was seen" in frozen_protocol.disclosure(eng.quest_root)


def test_the_question_says_when_a_setting_every_run_goes_through_belongs_to_a_number() -> None:
    lines = contract_parts._settings_lines(DESIGN["protocol"]).splitlines()
    assert lines == ["- nitrogen: [0, 50, 100]", "- rainfall: [200, 400, 600] (one run is given all of these values)"]
    asked = (Path(__file__).parent.parent / "agents" / "plan_roles.md").read_text(encoding="utf-8")
    assert '"one run is given all of these values"' in asked, "the question names the mark the settings carry"


def test_what_a_search_judges_a_design_by_never_changes_with_a_setting_inside_an_evaluation() -> None:
    """A search refuses an objective given per value, whatever the plan says of it. When the plan's model listed the setting for
    it, the code was not told to return one number, and the search could judge no design."""
    p = {"optimisation": {"objective": {"quantity": "rain_slope", "direction": "minimise"}, "in_each_run": RAIN,
                          "constraints": [{"quantity": "cost", "limit": "<= 3"}]},
         "metrics": [{"id": "rain_slope"}, {"id": "cost"}, {"id": "yield_t"}]}
    row = {"role": "result", "depends_on": ["nitrogen", "rainfall"], "returned": "each_run"}
    out = contract_parts._apply_roles(p, {"rain_slope": row, "cost": row, "yield_t": row})
    assert {m["id"]: m["depends_on"] for m in out["metrics"]} == {
        "rain_slope": ["nitrogen"], "cost": ["nitrogen"], "yield_t": ["nitrogen", "rainfall"]}
    assert in_run.search_one_number_names(out) == ["rain_slope", "cost"] and "one plain number" in in_run.one_number_rule(out)


def test_a_quantity_the_search_limits_is_not_asked_about(tmp_path: Path) -> None:
    """Also when the objective is said to change with the setting (an older plan): the search still needs one number of each."""
    design = copy.deepcopy(DESIGN)
    p = design["protocol"]
    del p["grid"], p["in_each_run"]
    p["metrics"][0]["depends_on"] = ["nitrogen", "rainfall"]
    p["optimisation"] = {"objective": {"quantity": "yield_t", "direction": "maximise"}, "in_each_run": RAIN,
                         "constraints": [{"quantity": "rain_slope", "limit": "<= 3"}],
                         "design_variables": [{"name": "nitrogen", "low": 0.0, "high": 100.0, "kind": "continuous"}],
                         "baseline": {"values": {"nitrogen": 50.0}}, "budget": {"evaluations": 50}}
    record = _record(rain_slope=PER_RAIN)
    eng, prompts, state = _engine(tmp_path, {}, record, design)
    protocol = state["design"]["protocol"]
    assert [f.quantity for f in small_run.shape_faults(protocol, record)] == ["rain_slope"]
    assert asyncio.run(eng._settings_the_plan_left_out(state, protocol, small_run.read_record(eng.quest_root))) == protocol
    assert prompts == []


def test_numbers_per_value_of_another_setting_than_the_plan_names_are_the_codes_fault(tmp_path: Path) -> None:
    """The plan's model says the yield changes with the rainfall; the code gave one per soil, or one that moves with the soil
    alone: the code did something else than the plan says."""
    design = copy.deepcopy(DESIGN)
    design["protocol"]["in_each_run"] = {**RAIN, "soil": ["clay", "sand"]}
    along_soil = {f"rainfall={r},soil={s}": {"clay": 1.0, "sand": 2.0}[s] for r in RAIN["rainfall"] for s in ("clay", "sand")}
    for n, given in enumerate(({"soil=clay": 1.0, "soil=sand": 2.0}, along_soil)):
        eng, prompts, state = _engine(tmp_path / str(n), {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]},
                                      _record(yield_t=given, rain_slope=0.004), design)
        sent = _check(eng, state)
        assert sent is not None and "`yield_t` came back" in sent["exec_result"]["stderr_tail"], given
        assert _said(eng)["yield_t"] == ["nitrogen"] and len(prompts) == 1
    inside, both = design["protocol"]["in_each_run"], {k: float(i) for i, k in enumerate(along_soil)}
    assert small_run.given_along(_record(yield_t=both), "yield_t", inside, ["rainfall"])
    assert small_run.given_along(_record(yield_t={k: 0.0 for k in both}), "yield_t", inside, ["rainfall"]), "all the same: no fact"
    assert small_run.given_along(_record(yield_t={"200": 1.0, "400": 2.0}), "yield_t", RAIN, ["rainfall"]), "the value alone"


@pytest.mark.parametrize("fails", [False, True])
def test_a_call_that_failed_or_an_answer_that_could_not_be_used_is_asked_again(tmp_path: Path, fails: bool) -> None:
    """No answer is not "it changes with none of them": a study that met the account's limit there blamed its code for good."""
    eng, _prompts, state = _engine(tmp_path, {"yield_t": ["wind"]}, _record(yield_t=PER_RAIN, rain_slope=0.004))

    async def broken(*_a: Any, **_kw: Any) -> str:
        raise RuntimeError("no connection")

    if fails:
        eng._chat = broken
    assert _check(eng, state) is not None
    eng._chat = _engine(tmp_path / "g", {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]}, {})[0]._chat
    assert _check(eng, state) is None and _said(eng)["yield_t"] == ["nitrogen", "rainfall"]


def test_a_setting_a_person_took_out_again_stays_out(tmp_path: Path) -> None:
    eng, prompts, state = _engine(tmp_path, {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]},
                                  _record(yield_t=PER_RAIN, rain_slope=0.004))
    assert _check(eng, state) is None
    plan.plan_path(eng.quest_root).write_text(plan.render("wheat", {"in_short": "We grow wheat."}, DESIGN), encoding="utf-8")
    assert _check(eng, state) is not None and _said(eng)["yield_t"] == ["nitrogen"] and len(prompts) == 1


def test_a_later_design_round_keeps_what_was_answered_and_a_changed_result_is_asked_again(tmp_path: Path) -> None:
    """Before the freeze a later round is read from the study's saved state, not from plan.md: the correction holds for the
    rest of the step, is put back for the next one without a question, and is not taken for another design's."""
    eng, prompts, state = _engine(tmp_path, {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]},
                                  _record(yield_t=PER_RAIN, rain_slope=0.004))
    state["iteration"] = 1
    saved = copy.deepcopy(state)
    for turn in (state, copy.deepcopy(saved)):  # the second one as the next step reads it from the saved state
        assert _check(eng, turn) is None
        assert eng._protocol_block(turn)["metrics"][0]["depends_on"] == ["nitrogen", "rainfall"]
    assert len(prompts) == 1
    changed = copy.deepcopy(saved)
    changed["design"]["protocol"]["metrics"][0]["estimand"] = "yield of the whole field"
    assert _check(eng, changed) is None and len(prompts) == 2


@pytest.mark.parametrize("frozen", [False, True])
def test_the_saved_state_and_plan_md_hold_what_is_in_force(tmp_path: Path, frozen: bool) -> None:
    """The prompts after the run print the design of the saved state, and a person reads plan.md."""
    eng, _prompts, state = _engine(tmp_path, {"yield_t": ["nitrogen", "rainfall"], "rain_slope": ["nitrogen"]},
                                   _record(yield_t=PER_RAIN, rain_slope=0.004))
    if frozen:
        frozen_protocol.freeze(eng.quest_root, state["design"]["protocol"], approved_by="auto", source="plan.md")
    saved = copy.deepcopy(state)
    assert eng._design_after_sizing(saved) is None
    assert _check(eng, state) is None and _said(eng)["yield_t"] == ["nitrogen", "rainfall"]
    if frozen:
        assert frozen_protocol.sha256(plan.load_design(eng.quest_root)[0]["protocol"]) == frozen_protocol.load(eng.quest_root)["sha256"]
    later = _engine(tmp_path / "x", {}, {})[0]  # a resumed study: another process, the same folder
    later.quest_root, later.fi_dir = eng.quest_root, eng.fi_dir
    for e in (eng, later):
        assert e._design_after_sizing(copy.deepcopy(saved))["protocol"]["metrics"][0]["depends_on"] == ["nitrogen", "rainfall"]
