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
    assert small_run.sent(small_run.read_record(eng.quest_root)) == {"faults": [], "count": 0, "asked_again": ["yield_t"]}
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
    assert kept == {"faults": ["per_value:rain_slope"], "count": 1, "asked_again": ["rain_slope", "yield_t"]}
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
