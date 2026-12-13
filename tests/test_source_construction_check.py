"""A commission's known value given as a limit is met by any number on its right side, so a study whose code fitted its
own parameters (or cut off part of a sum) passed the limit's check and its paper reported its own model as the
source's. FI also checks the code against its own computation of the source's construction (core/known_values.py
``construction_value`` / ``fill_checks``): one repair, told the source's parameters, then the check goes on unconfirmed
and is said as that. The topic is a made-up draining tank; no real model is called.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core import accepted_checks, commission, known_values, oracle_challenge, oracle_check, plan
from core.engine import Engine

TOL = 0.001  # the commission's tolerance of the known value
FLOOR = {"name": "drain constant", "value": 0.25, "tolerance": TOL, "bound": "at_least", "case": "the reference tank",
         "passage": "The drain constant exceeds 0.25 per hour", "source": {"title": "A made-up tank note",
                                                                          "file": "tank_note.md"}}
CASE_USED = {"diameter": 0.1, "height": 2.0, "outlets": [1, 2, 3]}
OWN = "drain constant (the source's construction)"  # FI's name for it (known_values.construction_name)


def _program(*routes: tuple[str, float, float], verdict: str = "match", case: Any = CASE_USED) -> dict[str, Any]:
    return {"verdict": verdict, "routes": [{"route": r, "value": v, "error": e} for r, v, e in routes],
            **({"case_used": case} if case is not None else {})}


def _record(*programs: dict[str, Any], **value: Any) -> dict[str, Any]:
    return {"values": [{"name": "drain constant", "value": 0.25, "tolerance": TOL, "bound": "at_least",
                        "verdict": programs[0]["verdict"] if programs else "cannot_judge", "why": "",
                        "programs": list(programs), **value}]}


def _plans_check() -> dict[str, Any]:
    return {"name": "drain constant", "check": "the drain constant of the reference tank", "case": {"outlet": "open"},
            "measure": "k", "per_trial": True}


def _fill(record: dict[str, Any] | None, check: dict[str, Any] | None = None, data: dict[str, Any] | None = None):
    design = {"protocol": {"oracles": [check or _plans_check()]}}
    return known_values.fill_checks(design, data or {"known_values": [FLOOR]}, {"tank_note.md": "2"}, record)[
        "protocol"]["oracles"]


def test_a_limit_with_fis_own_value_of_the_source_construction_gets_a_second_check_and_the_limits_check_is_unchanged():
    """The precise route gives the value (an imprecise one beside it is not held against it); the tolerance is the
    larger of 1e-4 of the value, three of the route's error and the commission's own tolerance; the plan's floor check
    is as without the record."""
    record = _record(_program(("formula", 0.2817, 2e-9), ("definition", 0.262, 1.4e-3), verdict="cannot_judge"))
    floor, own = _fill(record)
    assert floor == _fill(None)[0], "the plan's own check of the limit is unchanged"
    assert floor["measure"] == known_values.wrap("k", 0.25, "at_least") and floor["expected"] == 0.0
    assert own["name"] == OWN and own["kind"] == "published_value" and own["measure"] == "k"
    assert own["case"] == {"outlet": "open"} and own["per_trial"] is True and "bound" not in own
    assert own["expected"] == 0.2817 and own["tolerance"] == TOL, "never tighter than the commission's own tolerance"
    assert own["tolerance_mode"] == "absolute"
    assert own["reference"].startswith("[2]") and "not a value the source prints" in own["reference"]
    # with a tighter commission, 1e-4 of the value or three of a larger route error set it
    tight = {"tolerance": 1e-6}
    assert known_values.construction_value({**_record(_program(("formula", 0.2817, 2e-9)))["values"][0], **tight})[
        "tolerance"] == pytest.approx(1e-4 * 0.2817)
    assert known_values.construction_value({**_record(_program(("formula", 0.2817, 2e-5)))["values"][0], **tight})[
        "tolerance"] == pytest.approx(6e-5)
    # the measured quantity of a fitted model fails it; the source's own passes it, the floor passes both
    for k, ok in ((0.2817 + 1e-4, True), (0.27, False)):
        judged = oracle_check.judged([own], {"checks": [{"name": OWN, "value": k}]})[0]
        assert judged["passed_by_engine"] is ok, k


def test_the_second_check_is_written_afresh_on_every_fill_and_never_as_a_plan_wrote_it():
    record = _record(_program(("definition", 0.2817, 1e-9)))
    once = _fill(record)
    forged = {**once[1], "expected": 0.27, "tolerance": 0.5}
    again = known_values.fill_checks({"protocol": {"oracles": [once[0], forged]}}, {"known_values": [FLOOR]},
                                     {"tank_note.md": "2"}, record)["protocol"]["oracles"]
    assert again == once
    # a plan that lists FI's check by its name alone does not keep a second, empty one
    bare = known_values.fill_checks({"protocol": {"oracles": [once[0], OWN]}}, {"known_values": [FLOOR]},
                                    {"tank_note.md": "2"}, record)["protocol"]["oracles"]
    assert bare == once
    # the plan's check written as the shortfall itself: the quantity is still the name it measures
    shortfall = _fill(record, {**_plans_check(), "measure": "max(0.25 - k, 0)"})[1]
    assert shortfall["measure"] == "k"


@pytest.mark.parametrize("why, record, data, check", [
    ("a value to equal", _record(_program(("definition", 0.2817, 1e-9))),
     {"known_values": [{**FLOOR, "bound": None}]}, None),
    ("no record", None, None, None),
    ("a program that missed the limit", _record(_program(("definition", 0.2817, 1e-9), verdict="no_match")), None, None),
    ("a route beyond the limit", _record(_program(("definition", 0.2, 1e-9), verdict="cannot_judge")), None, None),
    ("no case the program ran with", _record(_program(("definition", 0.2817, 1e-9), case=None)), None, None),
    ("only imprecise routes", _record(_program(("definition", 0.2817, 1e-3))), None, None),
    ("two precise routes that disagree", _record(_program(("formula", 0.2817, 1e-9), ("definition", 0.29, 1e-9),
                                                          verdict="cannot_judge")), None, None),
    ("two programs that computed another number", _record(_program(("definition", 0.2817, 1e-9)), computed_other=True),
     None, None),
    ("a precise route of another program disputes it (one that missed the limit included)",
     _record(_program(("definition", 0.2, 1e-9), verdict="no_match"), _program(("definition", 0.2817, 1e-9)),
             verdict="cannot_judge"), None, None),
    ("a precise route of the same program beyond the limit disputes it",
     _record(_program(("formula", 0.2817, 1e-9), ("definition", 0.2, 1e-9), verdict="cannot_judge")), None, None),
    ("a precise route of a program that ran without its case disputes it",
     _record(_program(("definition", 0.2817, 1e-9)), _program(("definition", 0.2950, 1e-9), case=None)), None, None),
    ("a value cut for time", _record(_program(("definition", 0.2817, 1e-9)), time_cut=True), None, None),
    ("the plan's check has no case", _record(_program(("definition", 0.2817, 1e-9))), None,
     {"name": "drain constant", "measure": "k"}),
    ("the plan's check has no measure", _record(_program(("definition", 0.2817, 1e-9))), None,
     {"name": "drain constant", "case": {"outlet": "open"}}),
])
def test_nothing_is_added_without_a_limit_a_precise_value_of_fis_own_or_a_check_to_take_the_case_from(
        why: str, record: Any, data: Any, check: Any) -> None:
    oracles = _fill(record, check, data)
    assert [o["name"] for o in oracles] == ["drain constant"], why
    # a known value the plan has no check for gets FI's own (no case, no measure): nothing to measure the second by
    assert [o["name"] for o in known_values.fill_checks({"protocol": {}}, {"known_values": [FLOOR]}, {},
                                                        _record(_program(("definition", 0.2817, 1e-9))))[
        "protocol"]["oracles"]] == ["drain constant"]


def test_the_repair_is_told_the_codes_number_fis_number_and_the_source_parameters():
    own = {"known_value": "drain constant", "value": 0.2817, "tolerance": 2.8e-5, "case_used": CASE_USED}
    note = known_values.repair_note(OWN, 0.27, own)
    assert "the code gives 0.27" in note and "FI's program computed 0.2817" in note
    assert json.dumps(CASE_USED) in note and "never fitted" in note and "without cutting off any part of it" in note
    blind = known_values.repair_note(OWN, 0.27, own, numbers=False)
    assert "0.27" not in blind and "0.2817" not in blind, "the coding agent never sees the check's expected value"
    assert json.dumps(CASE_USED) in blind and "never fitted" in blind


def test_the_check_is_rebuilt_on_every_read_of_the_plan_only_from_the_quests_own_record(tmp_path: Path) -> None:
    from tests.test_known_values import _commission

    path = _commission(tmp_path / "c", 0.25, 0.01)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["known_values"][0]["bound"] = "at_least"
    path.write_text(json.dumps(data), encoding="utf-8")
    root = tmp_path / "quest"
    commission.stage(path, root)
    design = {"hypothesis": "The tank drains faster with a wider outlet.", "method": "Integrate the level equation.",
              "expected_outcome": "the drain time falls", "protocol": {"oracles": [_plans_check()]}}
    (root / "plan.md").write_text(plan.render("A made-up tank", {}, design), encoding="utf-8")
    assert [o["name"] for o in plan.load_design(root)[0]["protocol"]["oracles"]] == ["drain constant"]
    record = {**_record(_program(("definition", 0.2817, 1e-9))), "commission_sha256": "another commission"}
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    (root / ".fi" / known_values.RECORD).write_text(json.dumps(record), encoding="utf-8")
    assert known_values.construction_checks(root) == {}, "a record of another commission is not read"
    record["commission_sha256"] = commission.recorded_sha(root)
    (root / ".fi" / known_values.RECORD).write_text(json.dumps(record), encoding="utf-8")
    loaded = plan.load_design(root)[0]
    assert [o["name"] for o in loaded["protocol"]["oracles"]] == ["drain constant", OWN]
    assert known_values.kept(loaded, root) == loaded, "applying it again changes nothing"
    (own,) = known_values.construction_checks(root).values()
    assert own["known_value"] == "drain constant" and own["value"] == 0.2817 and own["case_used"] == CASE_USED


def test_the_unconfirmed_check_is_said_as_fis_computation_the_code_did_not_reproduce_and_never_hands_the_study_back():
    entry = {"name": OWN, "expected": 0.2817, "limit": 2.8e-5, "tolerance": 2.8e-5, "tolerance_mode": "absolute",
             "case": {"outlet": "open"}, "measured": 0.27, "by": accepted_checks.AUTOMATIC,
             "source_construction": "drain constant"}
    said = accepted_checks.gap(entry)
    assert "did not reproduce FI's own computation of the source's construction of the known value 'drain constant'" in said
    assert accepted_checks.UNCONFIRMED in said
    own = _fill(_record(_program(("definition", 0.2817, 1e-9))))[1]
    referee = {"outcome": "unsettled", "numeric": {"value": 0.26, "error": 1e-6}}
    judged = {"passed_by_engine": False, "value": 0.27, "mc": {"se": 1e-6}}
    assert oracle_challenge.three_disagree(own, judged, referee) is None, "FI's own value never hands a study back"


def test_one_repair_that_landed_then_the_check_goes_on_in_the_chat_gate_and_after_an_agent_round(tmp_path: Path) -> None:
    own = {OWN: {"known_value": "drain constant", "value": 0.2817, "tolerance": TOL, "case_used": CASE_USED}}
    fake = SimpleNamespace(_oracle_fi_computed=own, _repairs_go_to="chat", quest_root=tmp_path,
                           _oracle_construction_carried={})
    fake._construction_spent = lambda a, p: Engine._construction_spent(fake, a, p)
    failing, prints = {OWN}, {OWN: "v1"}
    landed = {"repair": "applied", "sent_back": [OWN]}
    assert Engine._construction_repaired(fake, [landed], failing, prints) == {}, "the attempt now is not counted"
    aside = Engine._construction_repaired(fake, [landed, {}], failing, prints)
    assert list(aside) == [OWN] and "still fails after its one repair" in aside[OWN]
    assert Engine._construction_repaired(fake, [landed, {}], set(), prints) == {}, "a passing check goes on as it is"
    assert Engine._construction_repaired(fake, [{"repair": "no_code"}, {}], failing, prints) == {}, "no repair landed"
    reverted = {"repair": "reverted_disputed_changed", "sent_back": [OWN]}
    assert Engine._construction_repaired(fake, [reverted, {}], failing, prints) == {}, "a repair put back did not land"
    # an earlier run of the gate's repair counts while the check is the same version
    fake._oracle_construction_carried = {OWN: "v1"}
    assert list(Engine._construction_repaired(fake, [{}], failing, prints)) == [OWN]
    assert Engine._construction_repaired(fake, [{}], failing, {OWN: "v2"}) == {}, "a changed check starts afresh"
    fake._oracle_construction_carried = {}
    fake._repairs_go_to = "agent"
    (tmp_path / ".fi").mkdir()
    (tmp_path / ".fi" / "agent_coder.json").write_text(json.dumps({"rounds": [
        {"n": 1, "checks": {f"implement_oracle:{OWN}": False}}]}), encoding="utf-8")
    assert list(Engine._construction_repaired(fake, [{}], failing, prints)) == [OWN]
    fake._oracle_round_now = 2
    assert list(Engine._construction_repaired(fake, [{}], failing, prints)) == [OWN], "the round before this one"
    fake._oracle_round_now = 1
    assert Engine._construction_repaired(fake, [{}], failing, prints) == {}, "a round judged again on a resume is not its repair"


def test_the_coding_agent_is_told_the_source_parameters_never_the_checks_numbers(tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate sends FI's check back to the coding agent (a stand-in for the gate that does what the real one does
    before it asks for the repair): the agent's next task carries the parameters and not FI's value or the code's
    number, and the round is recorded as this check sent back, which is its one repair."""
    from core import agent_coder as ac
    from tests.test_agent_build import _Agent, _engine, _first_write, _no_code_checks, _write

    agent = _Agent([_write(1), _write(1)], says=["done", "done"])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    own = {OWN: {"known_value": "drain constant", "value": 0.2817, "tolerance": TOL, "case_used": CASE_USED}}
    eng._oracle_fi_computed, eng._oracle_construction_carried = own, {}

    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        eng._oracle_failing = (OWN,)
        eng._construction_notes([{"name": OWN, "value": 0.27, "passed_by_engine": False}])
        await eng._chat("repair it", node="implement_oracle")
        raise AssertionError("the chat model was asked to repair the agent's code")

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    sent = agent.prompts[1]
    assert json.dumps(CASE_USED) in sent and "never fitted" in sent
    assert "0.2817" not in sent and "0.27" not in sent
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert rounds[0]["checks"].get(f"implement_oracle:{OWN}") is False
    eng._repairs_go_to, eng._oracle_round_now = "agent", 2
    assert list(eng._construction_repaired([{}], {OWN}, {OWN: "v1"})) == [OWN]


REPAIRED = "def run_cell(cell):\n    return {'k': 0.27}  # still the code's own constant\n"


class _Model:
    """Answers a repair with each of ``replies`` in turn (the last one again after them)."""

    def __init__(self, replies: list[dict[str, Any]] | None = None) -> None:
        self.replies = replies or [{"code": REPAIRED, "patch_summary": "kept the constant"}]
        self.repairs: list[str] = []
        self.rechecks: list[str] = []

    async def chat(self, messages, **kw):  # noqa: ANN001
        from tests.test_engine_smoke import _fake_response_for

        prompt = messages[-1]["content"]
        if "Work Out a Known Answer Again" in prompt[:200]:
            self.rechecks.append(prompt)
            return json.dumps({"expected": getattr(self, "recheck_value", 0.27), "how": "a guess"})
        if "has NOT run its experiment yet" in prompt:
            self.repairs.append(prompt)
            return json.dumps(self.replies[min(len(self.repairs), len(self.replies)) - 1])
        return _fake_response_for(prompt)

    async def aclose(self) -> None:
        return None


async def _gate(tmp_path: Path, source: str, model: _Model | None = None,
                more: list[dict[str, Any]] | None = None) -> tuple[Engine, _Model, dict[str, Any]]:
    from tests.test_known_answer_self_checks import _config
    from tests.test_known_values import _commission
    from core.execution import SharedInterpreterExecutor

    path = _commission(tmp_path / "c", 0.25, TOL)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["known_values"][0]["bound"] = "at_least"
    path.write_text(json.dumps(data), encoding="utf-8")
    engine = Engine(_config(tmp_path))
    engine._commissioned = lambda: True  # type: ignore[method-assign]
    commission.stage(path, engine.quest_root)
    record = {**_record(_program(("definition", 0.2817, 1e-9))), "commission_sha256": commission.recorded_sha(engine.quest_root)}
    engine.fi_dir.mkdir(parents=True, exist_ok=True)
    (engine.fi_dir / known_values.RECORD).write_text(json.dumps(record), encoding="utf-8")
    design = {"hypothesis": "the tank drains",
              "protocol": {"grid": {"outlet": ["open"]}, "oracles": [_plans_check(), *(more or [])]}}
    text = plan.render(engine.config.topic, {}, design)
    plan.plan_path(engine.quest_root).write_text(text, encoding="utf-8")
    plan.record_version(engine.quest_root, text, by="user")
    seed = engine.quest_root / "code" / "simulate.py"
    seed.parent.mkdir(parents=True, exist_ok=True)
    seed.write_text(source, encoding="utf-8")
    model = model or _Model()
    engine._client = model
    engine.executor = SharedInterpreterExecutor(python_version="3.11")
    engine._trial_mode = True
    engine._gate_design = design  # type: ignore[attr-defined]
    return engine, model, await _again(engine)


async def _again(engine: Engine) -> dict[str, Any]:
    """One more run of the gate on the same quest (a resume, or a later pass of the implement step)."""
    seed = engine.quest_root / "code" / "simulate.py"
    await engine._oracle_gate({"topic": engine.config.topic, "iteration": 0, "design": engine._gate_design},
                              sys.executable, None, seed)
    return json.loads((engine.quest_root / "needs" / "ORACLE_CHECK.json").read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_the_gate_sends_a_fitted_model_to_one_repair_then_goes_on_with_the_check_unconfirmed(tmp_path: Path) -> None:
    engine, model, record = await _gate(tmp_path, "def run_cell(cell):\n    return {'k': 0.27}  # fitted\n")
    assert len(model.repairs) == 1, "one repair, though the gate's budget is two"
    assert model.rechecks == [], "no model is asked to work FI's own value out again"
    asked = model.repairs[0]
    assert "FI found: At the case of the check" in asked and "the code gives 0.27" in asked
    assert "FI's program computed 0.2817" in asked and json.dumps(CASE_USED) in asked
    assert record["status"] == accepted_checks.WENT_ON
    (went_on,) = record["went_on"]
    assert went_on["name"] == OWN and went_on["source_construction"] == "drain constant"
    assert "did not reproduce FI's own computation of the source's construction" in record["summary"]
    assert record["construction_repaired"] == {OWN: known_values_print(record, OWN)} and "set_aside" not in record
    floor = next(j for j in record["attempts"][-1]["judged"] if j["name"] == "drain constant")
    assert floor["passed_by_engine"] is True, "the limit itself is met"


@pytest.mark.asyncio
async def test_the_gate_passes_the_sources_own_model_without_a_repair(tmp_path: Path) -> None:
    _engine, model, record = await _gate(tmp_path, "def run_cell(cell):\n    return {'k': 0.2817}  # the source's\n")
    assert model.repairs == [] and record["status"] == "ok"
    assert {j["name"] for j in record["attempts"][-1]["judged"]} == {"drain constant", OWN}


@pytest.mark.asyncio
async def test_a_repair_that_calls_fis_value_wrong_is_not_taken_and_one_that_brought_no_code_is_not_its_repair(
        tmp_path: Path) -> None:
    change = {"oracle_change": [{"name": OWN, "expected": 0.27, "tolerance": 0.001, "tolerance_mode": "absolute",
                                 "reason": "the fitted model is better"}], "code": REPAIRED, "patch_summary": "kept it"}
    _engine, model, record = await _gate(tmp_path / "a", "def run_cell(cell):\n    return {'k': 0.27}\n", _Model([change]))
    assert len(model.repairs) == 1 and "disputed" not in record and "proposed_changes" not in record
    assert record["went_on"][0]["source_construction"] == "drain constant"
    nothing = {"code": "", "patch_summary": "nothing to change"}
    _engine, model, record = await _gate(tmp_path / "b", "def run_cell(cell):\n    return {'k': 0.27}\n",
                                         _Model([nothing, {"code": REPAIRED, "patch_summary": "kept it"}]))
    assert len(model.repairs) == 2, "a reply with no code was not the check's one repair"
    assert record["went_on"][0]["source_construction"] == "drain constant"


def test_the_paper_says_the_code_did_not_reproduce_fis_computation_of_the_source_construction(tmp_path: Path) -> None:
    from core import paper_facts

    entry = {"name": OWN, "expected": 0.2817, "limit": 2.8e-5, "tolerance": 2.8e-5, "tolerance_mode": "absolute",
             "case": {"outlet": "open"}, "measured": 0.27, "by": accepted_checks.AUTOMATIC,
             "source_construction": "drain constant"}
    (tmp_path / "needs").mkdir()
    (tmp_path / "needs" / accepted_checks.ORACLE_RECORD).write_text(
        json.dumps({"status": accepted_checks.WENT_ON, "went_on": [entry]}), encoding="utf-8")
    ((_key, _name, said),) = paper_facts.known_answer_items(tmp_path)
    assert "did not reproduce FI's own computation of the source's construction of the known value" in said
    assert '"drain constant"' in said and "0.27" in said and "0.2817" in said


def known_values_print(record: dict[str, Any], name: str) -> str:
    return record["fingerprints"][name]


def _code(k: float, m: float = 2.0) -> str:
    return f"def run_cell(cell):\n    return {{'k': {k}, 'm': {m}}}\n"


@pytest.mark.asyncio
async def test_a_later_repair_that_fixes_the_construction_check_with_another_is_kept(tmp_path: Path) -> None:
    """The floor and FI's check both fail; the first repair fixes neither, the second fixes both. FI's check is past its
    one repair, but it is not a check found wrong: the second repair is kept and the checks pass (it was put back as a
    repair bent to a disputed check, and the floor failed again)."""
    model = _Model([{"code": _code(0.2), "patch_summary": "first"}, {"code": _code(0.2817), "patch_summary": "second"}])
    engine, model, record = await _gate(tmp_path, _code(0.2), model)
    assert len(model.repairs) == 2
    assert record["status"] == "ok", record.get("summary")
    assert "0.2817" in (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_the_one_repair_is_kept_across_runs_of_the_gate_while_the_check_is_the_same(tmp_path: Path) -> None:
    engine, model, record = await _gate(tmp_path, _code(0.27))
    assert len(model.repairs) == 1 and OWN in record["construction_repaired"]
    for _ in range(2):  # a resume, then a later pass: no second repair for the same check
        record = await _again(engine)
        assert len(model.repairs) == 1, "an earlier run's repair is its one repair"
        assert record["went_on"][0]["source_construction"] == "drain constant"
        assert OWN in record["construction_repaired"]


@pytest.mark.asyncio
async def test_a_repair_put_back_for_a_disputed_check_is_not_the_construction_checks_one_repair(tmp_path: Path) -> None:
    """Another check D is disputed (a recheck sides with the code); the first repair for FI's check also makes D pass,
    so FI puts it back. That repair did not land: FI's check gets its repair."""
    d = {"name": "outflow at rest", "kind": "special_case", "check": "the outflow of a closed tank", "expected": 1.0,
         "tolerance": 0.01, "case": {"outlet": "open"}, "measure": "m",
         "reference": "derivation: a closed tank loses one unit"}
    model = _Model([{"code": _code(0.27, 1.0), "patch_summary": "bent"}, {"code": _code(0.27, 2.0), "patch_summary": "x"}])
    model.recheck_value = 2.0
    _engine, model, record = await _gate(tmp_path, _code(0.27, 2.0), model, more=[d])
    assert record["attempts"][0].get("repair") == "reverted_disputed_changed" or any(
        a.get("repair") == "reverted_disputed_changed" for a in record["attempts"]), record["attempts"]
    assert len(model.repairs) == 2, "the put-back repair was not FI's check's one repair"
