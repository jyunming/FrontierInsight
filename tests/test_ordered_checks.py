"""The checks a person orders in a commission (its ``checks`` key, beside ``known_values``) are held by the same code that
holds a known value: named in the plan's prompt, written into the plan's checks by name with the commission's number and
tolerance, put back whole when a later step drops or loosens them, shown to the reviewers as a person's order, and
reported in the paper by FI's own record as met, not met, not shown or not run.

No model is called; the study is made up here (a cup of tea cooling in a room)."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from string import Template

from core import asked_points, commission, design_parts, known_values, oracle_check, oracle_review, plan
from core import paper_facts as pf
from core.config import Config, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
from core.engine import Engine
from core.engine_ideas import IdeasStageMixin
from tests.test_design_critique_record import DRAFT, _engine as _critique_engine

SLOPE = {"name": "log slope is minus the rate", "case": "a cup at 90 C in a 20 C room, rate 0.05 per minute",
         "cases": ["rate 0.01 per minute", "rate 0.20 per minute"], "expected": -0.05, "tolerance": 1e-6,
         "why": "T(t) - T_room = (T0 - T_room) exp(-k t), so d ln(T - T_room) / dt = -k"}
ROOM = {"name": "the cup ends at room temperature", "case": "the same cup after 20 hours", "expected": 20.0,
        "tolerance": 0.001, "why": "T(t) -> T_room as t -> infinity, since exp(-k t) -> 0"}


def commission_with(*checks: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {"question": "How fast does a cup of tea cool?", "scope": "a cup in a room", "limits": {"hours": 1, "model_calls": 20},
            "known_values": [], "no_known_values": True, "success": [{"condition": "the cooling rate is reported",
                                                                       "verify": "a table"}],
            "failure": [{"condition": "none is reported", "verify": "a table"}], "doubts": [],
            **({"checks": list(checks)} if checks else {}), **more}


def plan_with(*oracles: dict[str, Any]) -> dict[str, Any]:
    return {"protocol": {"oracles": list(oracles)}}


def judged(name: str, value: float, expected: float, limit: float, *, passed: bool | None = True, **more: Any) -> dict[str, Any]:
    return {"name": name, "value": value, "expected": expected, "limit": limit, "passed_by_engine": passed,
            "measured_by": "engine", **more}


def quest(root: Path, data: dict[str, Any], rows: list[dict[str, Any]], **record: Any) -> Path:
    (root / "needs").mkdir(parents=True, exist_ok=True)
    (root / "inputs").mkdir(exist_ok=True)
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(
        {"status": "ok", "judged_by": "engine", "attempts": [{"attempt": 0, "judged": rows,
                                                              "checks": [{"name": r["name"], "value": r["value"]} for r in rows]}],
         **record}), encoding="utf-8")
    commission.staged_path(root).write_text(json.dumps(data), encoding="utf-8")
    return root


# ---- 1. the commission's key -----------------------------------------------------------------------------------------


def test_a_commission_without_the_key_is_as_before_and_a_well_formed_check_is_accepted() -> None:
    assert commission.form_problems(commission_with()) == []
    assert commission.ordered(commission_with()) == []
    data = commission_with(SLOPE, ROOM)
    assert commission.form_problems(data) == []
    first = commission.ordered(data)[0]
    assert (first["name"], first["value"], first["tolerance"], first["ordered"]) == (SLOPE["name"], -0.05, 1e-6, True)
    assert "rate 0.01 per minute" in first["case"] and "rate 0.20 per minute" in first["case"]


def test_a_malformed_check_is_refused_in_plain_words() -> None:
    bad = {"name": "cooling", "case": "", "expected": "zero", "tolerance": 0, "why": "it cools"}
    said = " | ".join(commission.form_problems(commission_with(bad)))
    assert "has no `case`" in said and "`expected` of the check 'cooling' is not a number" in said
    assert "`tolerance` of the check 'cooling' is not a number above 0" in said
    assert not any("`why`" in p for p in commission.form_problems(commission_with({**ROOM, "why": "Fourier law (Incropera 2011)"})))
    assert any("`name`" in p for p in commission.form_problems(commission_with({**ROOM, "name": ["a"]})))
    twice = " | ".join(commission.form_problems(commission_with(ROOM, copy.deepcopy(ROOM))))
    assert "is used twice" in twice
    assert any("not a list" in p for p in commission.form_problems({**commission_with(), "checks": "all of them"}))
    assert any("`cases`" in p for p in commission.form_problems(commission_with({**ROOM, "cases": "many"})))


def test_a_check_may_not_take_the_name_of_a_known_value() -> None:
    known = {"name": ROOM["name"], "value": 20.0, "tolerance": 0.1, "case": "c", "passage": "the cup ends at 20.0 degrees",
             "source": {"title": "t", "file": "f.txt"}}
    said = commission.form_problems(commission_with(ROOM, known_values=[known]))
    assert any("is used twice" in p for p in said)


# ---- 2. FI treats them as it treats a known value --------------------------------------------------------------------


def test_the_plans_prompt_names_each_ordered_check_with_its_number() -> None:
    block = commission.prompt_block(commission_with(SLOPE), {})
    assert "Ordered checks." in block and repr(SLOPE["name"]) in block and "-0.05 with tolerance 1e-06" in block
    assert "none of these may be left out or loosened" in block
    assert "Ordered checks." not in commission.prompt_block(commission_with(), {})


def test_a_check_the_plan_leaves_out_is_put_in_and_a_loosened_one_is_put_back() -> None:
    data = commission_with(SLOPE, ROOM)
    loosened = {"name": SLOPE["name"], "kind": "special_case", "tolerance": 1e-3, "tolerance_mode": "relative",
                "expected": -0.04, "measure": "slope"}
    gaps = commission.oracle_gaps(data, plan_with(loosened)["protocol"])
    assert len(gaps) == 1 and "ordered check" in gaps[0] and ROOM["name"] in gaps[0]
    out = known_values.fill_checks(plan_with(loosened), data, {})["protocol"]["oracles"]
    by = {o["name"]: o for o in out}
    assert by[SLOPE["name"]]["expected"] == -0.05 and by[SLOPE["name"]]["tolerance"] == 1e-6
    assert by[SLOPE["name"]]["tolerance_mode"] == "absolute" and by[SLOPE["name"]]["measure"] == "slope"
    assert "measure" not in by[ROOM["name"]], "no quantity is made up for a check the plan gave none"
    assert "expected" not in by[ROOM["name"]] and "tolerance" not in by[ROOM["name"]], \
        "with nothing to measure it names no number: the gate sets it aside (tests/test_order_match.py)"
    assert by[ROOM["name"]]["reference"] == f"derivation: {ROOM['why']}"
    assert "rate 0.01 per minute" in by[SLOPE["name"]].get("check", "") or "measure" in by[SLOPE["name"]]


def test_a_check_the_plan_has_right_is_left_as_it_is() -> None:
    data = commission_with(ROOM)
    same = {"name": ROOM["name"], "kind": "published_value", "expected": 20.0, "tolerance": 0.001, "tolerance_mode": "absolute",
            "measure": "final", "reference": f"derivation: {ROOM['why']}"}
    assert known_values.fill_checks(plan_with(same), data, {})["protocol"]["oracles"] == [same]


def test_a_check_at_least_as_hard_as_the_order_keeps_its_own_numbers() -> None:
    data = commission_with(SLOPE)
    stricter = {"name": SLOPE["name"], "expected": -0.05, "tolerance": 1e-9, "measure": "slope"}
    inside = {**stricter, "expected": -0.0500000004, "tolerance": 5e-7}
    outside = {**stricter, "expected": -0.0500008, "tolerance": 5e-7}
    relative = {**stricter, "tolerance": 1e-9, "tolerance_mode": "relative"}
    wide = {**relative, "tolerance": 1e-3}
    out = known_values.fill_checks(plan_with(relative), data, {})["protocol"]["oracles"][0]
    assert abs(out["tolerance"] - 5e-11) < 1e-20 and out["tolerance_mode"] == "absolute", "the same band, said absolutely"
    for plan, kept_as_is in ((stricter, True), (inside, True), (outside, False), (wide, False)):
        out = known_values.fill_checks(plan_with(plan), data, {})["protocol"]["oracles"][0]
        assert (out["expected"], out["tolerance"]) == ((plan["expected"], plan["tolerance"]) if kept_as_is else (-0.05, 1e-6))
        assert out["measure"] == "slope" and out["kind"] == "published_value"


def test_a_relative_band_around_zero_is_no_band_so_the_order_keeps_its_own() -> None:
    kv = {"value": 0.0, "tolerance": 1e-3}
    assert known_values.no_looser({"expected": 0, "tolerance": 0.05, "tolerance_mode": "relative"}, kv) is None


def test_the_plan_as_read_back_always_carries_the_orders(tmp_path: Path) -> None:
    """A commission with ordered checks and no known value: the plan read from plan.md is held to them (the early exits for a
    commission without a known value kept the plan as a revision wrote it)."""
    quest(tmp_path, commission_with(ROOM), [])
    design = plan_with({"name": ROOM["name"], "expected": 25.0, "tolerance": 5.0, "measure": "final"})
    out = known_values.kept(design, tmp_path)["protocol"]["oracles"][0]
    assert (out["expected"], out["tolerance"]) == (20.0, 0.001)  # (it has a measure: a check with none carries no number)
    # FI writes every number of an ordered check, so the gate sets one with no measure aside without asking the plan for it
    assert known_values.check_names(commission_with(ROOM)) == {ROOM["name"].lower()}


def test_a_rewrite_of_the_checks_cannot_drop_an_ordered_one() -> None:
    data = commission_with(ROOM)
    before = [{"name": ROOM["name"], "measure": "final", "expected": 20.0, "tolerance": 0.001}, {"name": "other", "expected": 1}]
    out, back = known_values.keep_by_name(before, [{"name": "other", "expected": 1}, {"name": "a stronger check"}], data)
    assert back == [ROOM["name"]] and [o["name"] for o in out][-1] == ROOM["name"]
    renamed, nothing = known_values.keep_by_name(before, [{"name": ROOM["name"], "measure": "last", "expected": 99.0,
                                                           "tolerance": 50.0}], data)
    assert nothing == [] and renamed[0]["expected"] == 20.0 and renamed[0]["tolerance"] == 0.001
    assert renamed[0]["measure"] == "last", "the plan may still change what a check measures"


def test_the_audit_of_the_plan_cannot_take_an_ordered_check_away_by_its_name(tmp_path: Path) -> None:
    """The plan's own audit wrote an ordered check again under a name of its own; FI, which finds an order by its name, then
    added it back with no measure, so no run could judge it (19 checks in 13 stored audits). The check the plan had stays,
    the audit's other changes are made, and what was not made is said."""
    floor = {"name": "the cup is above the room", "case": "the same cup", "value": 21.0, "tolerance": 0.001, "bound": "at_least",
             "source": {"file": "handbook.pdf"}, "passage": "above 21", "why": "it only cools towards the room"}
    data = commission_with(ROOM, known_values=[floor], no_known_values=False)
    eng = _critique_engine(tmp_path, [])
    eng._commissioned, eng._commission_data = (lambda: True), (lambda: data)  # type: ignore[method-assign]
    mine = [{"name": ROOM["name"], "measure": "final", "case": {"hours": 20}, "expected": 20.0, "tolerance": 0.001},
            {"name": floor["name"], "measure": "final", "case": {"hours": 20}, "expected": 21.0, "tolerance": 0.001},
            {"name": "energy is kept", "measure": "drift", "case": {"hours": 1}, "expected": 0, "tolerance": 1e-9}]
    before = {**DRAFT, "protocol": {"runs_per_setting": 300, "oracles": mine}}

    renamed = {**mine[1], "name": "final is not below the room", "measure": "max(0, 21.0 - final)", "expected": 0}
    edited = {**mine[0], "case": {"hours": 30}}
    after = {**DRAFT, "protocol": {"runs_per_setting": 300, "oracles": [edited, renamed]}}
    design, notes = eng._hold_audit_repairs_to_the_schema(copy.deepcopy(before), copy.deepcopy(after))
    got = {o["name"]: o for o in design["protocol"]["oracles"]}
    assert list(got) == [ROOM["name"], renamed["name"], floor["name"]], "a check of the plan's own may still be left out"
    assert got[floor["name"]] == mine[1] and got[ROOM["name"]] == edited, "a change inside a named check is the audit's"
    (note,) = [n for n in notes if n["key"] == "protocol.oracles"]
    assert floor["name"] in note["reason"] and note["applied"] and not note.get("part"), "said, and not asked about again"
    assert eng._audit_reasons(notes)["protocol.oracles"].startswith("its other changes of the checks were made")
    filled = known_values.fill_checks(design, data, {})["protocol"]["oracles"]
    assert not oracle_check.unjudgeable([o for o in filled if o["name"] == floor["name"]])

    # known negatives: nothing ordered is missing, and a study nobody ordered checks of
    kept_name = {**DRAFT, "protocol": {"runs_per_setting": 300, "oracles": [edited, mine[1]]}}
    assert eng._hold_audit_repairs_to_the_schema(copy.deepcopy(before), copy.deepcopy(kept_name)) == (kept_name, [])
    eng._commissioned = lambda: False  # type: ignore[method-assign]
    assert eng._hold_audit_repairs_to_the_schema(copy.deepcopy(before), copy.deepcopy(after)) == (after, [])


def test_a_failed_ordered_check_is_a_commissioned_value_not_the_plans_own() -> None:
    assert commission.mismatch_reason({"name": ROOM["name"], "kind": "special_case"}, commission_with(ROOM)) == \
        "known_value_mismatch"
    assert commission.mismatch_reason({"name": "other", "kind": "special_case"}, commission_with(ROOM)) == \
        "plan_contradicts_sources"


def test_the_code_writer_is_told_the_settings_and_never_the_number() -> None:
    warm = {**ROOM, "expected": 23.7}
    data = commission_with(warm, success=[{"condition": "the cup ends at 23.7 degrees after 20 hours", "verify": "a table"}])
    text = commission.study_text(data)
    assert "the same cup after 20 hours" in text and "0.001" not in text and "23.7" not in text
    assert "23.7" not in " ".join(commission.shown_at_the_end(data)), "the ordered number is left out of the items"
    # an expected value of 0 hides nothing: it would hide every 0 of the commission's own words
    zero = commission_with({**ROOM, "expected": 0.0}, success=[{"condition": "6 cups are timed from 0 minutes", "verify": "a table"}])
    assert commission.shown_at_the_end(zero) == ["6 cups are timed from 0 minutes; shown as: a table"]


# ---- 3. the reviewers are told a person ordered them -----------------------------------------------------------------


def test_the_reviewers_are_shown_the_orders_and_that_a_person_gave_them() -> None:
    engine = SimpleNamespace(_commissioned=lambda: True, _commission_data=lambda: commission_with(SLOPE))
    said = IdeasStageMixin._ordered_given(engine)  # type: ignore[arg-type]
    assert "A person ordered these checks" in said and "each stays at that case" in said and SLOPE["name"] in said
    none = SimpleNamespace(_commissioned=lambda: True, _commission_data=lambda: commission_with())
    assert IdeasStageMixin._ordered_given(none) == ""  # type: ignore[arg-type]
    plain = SimpleNamespace(_commissioned=lambda: False)
    assert IdeasStageMixin._ordered_given(plain) == ""  # type: ignore[arg-type]
    prompt = Template((Path(__file__).resolve().parent.parent / "agents" / "oracle_review.md").read_text(encoding="utf-8"))
    shown = prompt.substitute(topic="t", model="{}", oracles="[]", ordered=said.strip())
    assert "A person ordered these checks" in shown
    assert oracle_review is not None


def test_the_plans_model_is_told_the_ordered_cases_when_it_rewrites_its_checks(tmp_path: Path) -> None:
    """A reader advised a better case for a check, the plan's model moved an ordered check there, and the paper said the
    ordered check was met: the request named no check a person had ordered, nor its case."""
    engine = Engine(Config(
        topic="tea", title="tea", provider=ProviderConfig(name="openai"), knowledge=KnowledgeConfig(enabled=False),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60), output=OutputConfig(output_dir=tmp_path / "out")))
    path = plan.plan_path(engine.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Plan: t\n", encoding="utf-8")
    sent: list[str] = []

    async def revise(request: str, **_kw: object) -> None:
        sent.append(request)

    engine.revise_plan = revise  # type: ignore[method-assign]
    engine._commissioned = lambda: True  # type: ignore[method-assign]
    engine._commission_data = lambda: commission_with(ROOM)  # type: ignore[method-assign]
    asyncio.run(engine._revise_checks_only("Use a clearer case."))
    assert sent[0].startswith("Use a clearer case.") and "the same cup after 20 hours" in sent[0] and "one more check" in sent[0]
    assert sent[0].index("Use a clearer case.") < sent[0].index("This holds over anything asked above")
    engine._commission_data = lambda: commission_with()  # type: ignore[method-assign]
    asyncio.run(engine._revise_checks_only("Use a clearer case."))
    assert sent[1] == "Use a clearer case.", "known positive: with no ordered check the request is as it was"


def test_the_plans_audit_is_shown_each_point_the_study_must_show() -> None:
    """The audit read the question and the scope alone, so a number a point asked for and the plan never ran was found
    missing only in the finished paper."""
    data = commission_with(success=[{"condition": "the cooling time at 5 and 25 degrees", "verify": "a table"}])
    said = IdeasStageMixin._points_given(SimpleNamespace(_commissioned=lambda: True, _commission_data=lambda: data))  # type: ignore[arg-type]
    assert "What the study must show, point by point:\n1. the cooling time at 5 and 25 degrees (checked by: a table)" in said
    assert IdeasStageMixin._points_given(SimpleNamespace(_commissioned=lambda: False)) == ""  # type: ignore[arg-type]
    prompt = (Path(__file__).resolve().parent.parent / "agents" / "design_self_critique.md").read_text(encoding="utf-8")
    assert "**17. A number the study is asked for and the design does not produce**" in prompt and "| asked_number |" in prompt
    assert Template(prompt).substitute(topic="t", study=said, clarify_block="", draft_design="{}")


def test_the_audits_part_for_an_asked_number_leaves_the_plans_own_parts_as_they_were() -> None:
    """What item 17 of the audit asks for, as the audit writes it: a factor on a numerical setting, in a part of its own."""
    old = {"grid": {"room": [5, 15, 25], "cup": ["thin", "thick"]}, "metrics": [{"id": "time_min"}]}
    new_grid = {**old["grid"], "part": ["main", "steps"], "step_factor": [1, 0.5], "check_room": [5, 25]}
    parts = [{"name": "main", "vary": ["room", "cup"], "hold": {"part": "main", "step_factor": 1}, "not_set": {"check_room": "not used"}},
             {"name": "half step", "vary": ["check_room", "cup", "step_factor"], "hold": {"part": "steps"}, "not_set": {"room": "check_room"}}]
    objections = [{"check": "asked_number", "where": "protocol.grid", "changes": [
        {"path": "protocol.grid", "value": new_grid}, {"path": "protocol.sub_studies", "value": parts}]}]
    amended, refused, _ = design_parts.amended_from_audit({"protocol": old}, objections)
    assert not refused and amended["protocol"]["metrics"] == old["metrics"]
    kept, why, left = plan.audit_scan_division(old, amended["protocol"], "protocol")
    assert why is None and not left
    subs, problem = plan._sub_studies(kept["sub_studies"], kept["grid"], {})
    assert problem is None and [s["vary"] for s in subs] == [["room", "cup"], ["check_room", "cup", "step_factor"]]


# ---- 4. the paper ----------------------------------------------------------------------------------------------------


def up(name: str) -> str:
    return name[0].upper() + name[1:]


def test_the_paper_counts_the_ordered_checks_that_are_met_and_names_the_others(tmp_path: Path) -> None:
    """Before: a paper whose checks were all met listed each one with its numbers (0 against 0 ± 1e-06) in its Run paragraph,
    though the table of the checks holds them."""
    rows = [judged("the cup at the start", 90.0, 90.0, 0.01), judged(ROOM["name"], 20.0, 20.0, 0.001)]
    data = commission_with(ROOM, {**ROOM, "name": "the cup at the start", "expected": 90.0, "tolerance": 0.01})
    out = pf.checks_sentences(quest(tmp_path / "q", data, rows))
    assert out[0] == ("The study required 2 checks of the code, set before the study ran, to pass before any result was "
                      "reported: 2 met.")


def test_the_paper_lists_each_ordered_check_from_fis_record(tmp_path: Path) -> None:
    data = commission_with(SLOPE, ROOM, {**ROOM, "name": "the cup at the start", "expected": 90.0, "tolerance": 0.01},
                           {**ROOM, "name": "cooling is monotone"})
    rows = [judged(SLOPE["name"], -0.05, -0.05, 1e-6),
            judged("the cup at the start", 90.3, 90.0, 0.01, passed=False),
            judged("cooling is monotone", 20.0, 20.0, 0.5)]  # a wider band than the order: shows nothing of it
    out = pf.checks_sentences(quest(tmp_path / "q", data, rows))
    said = " ".join(out)
    assert out[0].startswith("The study required 4 checks of the code, set before the study ran, to pass before any result was reported: ")
    assert "1 met, 1 not met, 1 not shown, 1 not run" in out[0]
    assert f"{up(SLOPE['name'])}: met (required at 3 settings, judged on one number)" in said, "its numbers are in the table of the checks"
    assert "the cup at the start: not met (90.3 against 90 ± 0.01)" in said
    assert "cooling is monotone: not shown" in said
    assert f"{ROOM['name']}: not run (it was not measured)" in said


def test_an_ordered_check_the_gate_set_aside_reads_not_run_and_is_named_once(tmp_path: Path) -> None:
    rows = [judged("a check of the plan", 0.0, 0.0, 1e-9)]
    root = quest(tmp_path / "q", commission_with(ROOM), rows, no_numbers={ROOM["name"]: "the plan gives it no measure"})
    out = pf.checks_sentences(root)
    assert f"{up(ROOM['name'])}: not run (the plan gave it no quantity to measure)" in out[0]
    assert sum("set aside" in line for line in out) == 0, "named in its own row, not again"
    assert out[1] == "Before the main run the code was checked against 1 known answer given in the study's plan: 1 met."


def test_an_ordered_check_with_nothing_judged_still_reads_not_run(tmp_path: Path) -> None:
    out = pf.checks_sentences(quest(tmp_path / "q", commission_with(SLOPE, ROOM), []))
    assert len(out) == 1 and "2 not run" in out[0]
    # the known negative: without ordered checks the paragraph is what it was
    assert pf.checks_sentences(quest(tmp_path / "plain", commission_with(), [])) == []


def test_the_table_of_the_checks_gives_a_row_to_each_ordered_check(tmp_path: Path) -> None:
    rows = [judged(SLOPE["name"], -0.05, -0.05, 1e-6)]
    table = pf.checks_table(quest(tmp_path / "q", commission_with(SLOPE, ROOM), rows))
    assert f"| {SLOPE['name']} | -0.05 | -0.05 |" in table and "| met |" in table
    assert f"| {ROOM['name']} | - | 20 | 0.001 | not run |" in table
    assert pf.checks_table(quest(tmp_path / "plain", commission_with(), rows)) == ""


def test_the_step_that_adds_what_was_asked_never_asks_for_an_ordered_check() -> None:
    data = commission_with(SLOPE, ROOM)
    assert asked_points.points(data) == ["the cooling rate is reported (checked by: a table)",
                                         asked_points.AGAINST + "none is reported (checked by: a table)"]
    agents = Path(__file__).resolve().parent.parent / "agents"
    for name in ("write_add.md", "write_asked.md"):
        assert "reported by FI itself" in (agents / name).read_text(encoding="utf-8")


def test_the_paper_says_at_how_many_settings_a_check_was_ordered(tmp_path: Path) -> None:
    root = quest(tmp_path / "q", commission_with(SLOPE), [judged(SLOPE["name"], -0.05, -0.05, 1e-6)])
    (root / "needs" / "FROZEN_PROTOCOL.json").write_text(json.dumps(
        {"protocol": {"oracles": [{"name": SLOPE["name"], "measure": "slope", "case": {"rate": 0.01}}]}}), encoding="utf-8")
    said = " ".join(pf.checks_sentences(root))
    assert "required at 3 settings" in said and "{" not in said, "no record text in the paper's sentence"


def test_a_band_inside_the_order_is_met_and_a_check_with_no_value_is_not_run() -> None:
    kv = commission.ordered(commission_with(ROOM))[0]
    inside = judged(ROOM["name"], 20.0003, 20.0004, 0.0002)
    assert pf._ordered_verdict(kv, inside) == "met"
    assert pf._ordered_verdict(kv, {**inside, "value": None, "passed_by_engine": None}) == "not run"


def test_the_writer_is_told_of_each_ordered_check_that_is_not_met(tmp_path: Path) -> None:
    root = quest(tmp_path / "q", commission_with(SLOPE, ROOM), [judged(SLOPE["name"], -0.05, -0.05, 1e-6)])
    note = pf.ordered_note(root, [judged(SLOPE["name"], -0.05, -0.05, 1e-6)])
    assert f"- {ROOM['name']}: ordered by the commission, not run" in note and SLOPE["name"] not in note
    met = [judged(SLOPE["name"], -0.05, -0.05, 1e-6), judged(ROOM["name"], 20.0, 20.0, 0.001)]
    assert pf.ordered_note(root, met) == ""


def test_one_name_given_twice_in_a_file_that_was_not_checked_is_kept_once() -> None:
    assert len(commission.ordered(commission_with(ROOM, copy.deepcopy(ROOM)))) == 1
