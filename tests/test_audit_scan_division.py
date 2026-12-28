"""The settings to compare and the parts of the study are written against each other: FI does not invent a crossed part on
top of the parts an answer declares, and an audit's change to the settings and to the parts is made together or not at
all (with the real reason kept when it is not). Neutral made-up settings; fake model only."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from core import audit_open_items as audit_open
from core import optimise_search as search
from core import plan
from core import topic_requirements as topic
from tests.test_design_critique_record import DRAFT, _engine as _critique_engine
from tests.test_plan_optimisation import HEAT_SINK, _engine as _search_engine

# -- a setting added for the topic to a plan that has no parts (topic_requirements.joined_sub_studies) -------------------

OLD = {"grid": {"alpha": [1, 2, 3], "beta": [1, 2], "gamma": ["x", "y"]}}


def _cells(protocol: dict[str, Any]) -> int:
    fixed, why = plan.normalize_protocol(protocol)
    assert fixed is not None, why
    return search.grid_size(search.study_grid(fixed))


def test_the_old_grid_is_not_crossed_again_with_settings_the_answers_parts_vary() -> None:
    grid = {**OLD["grid"], "delta": [1, 2, 3]}
    answer = [{"name": "bd", "vary": ["beta", "delta"]}, {"name": "g", "vary": ["gamma"]}]
    subs = topic.joined_sub_studies(OLD, grid, answer)
    unnamed = [s for s in subs if s["name"] == ""]
    assert [s["vary"] for s in unnamed] == [["alpha"]], "only the setting no answer part varies stays in the old part"
    assert not any({"alpha", "beta"} <= set(s["vary"]) for s in subs)
    # 3 (alpha alone) + 6 (beta x delta) + 2 (gamma) minus the base cell they share
    assert _cells({"grid": grid, "sub_studies": subs}) == 3 + 6 + 2 - 2


def test_no_old_part_is_made_when_the_answers_parts_vary_every_old_setting() -> None:
    grid = {**OLD["grid"], "delta": [1, 2, 3]}
    answer = [{"name": "ab", "vary": ["alpha", "beta", "delta"]}, {"name": "g", "vary": ["gamma"]}]
    subs = topic.joined_sub_studies(OLD, grid, answer)
    assert [s["name"] for s in subs] == ["ab", "g"]
    assert _cells({"grid": grid, "sub_studies": subs}) == 18 + 2 - 1


def test_known_positive_parts_that_do_not_touch_the_old_settings_leave_the_old_grid_crossed() -> None:
    """The plan had no parts and the answer's parts vary only the added setting: the old grid stays one crossed part, as
    before (nothing the answer's parts vary was in it)."""
    grid = {**OLD["grid"], "delta": [1, 2, 3]}
    subs = topic.joined_sub_studies(OLD, grid, [{"name": "d", "vary": ["delta"]}])
    assert subs[0] == {"name": "", "vary": ["alpha", "beta", "gamma"], "hold": {"delta": 1}}
    assert [s["name"] for s in subs] == ["", "d"]
    # and no answer for the parts at all: the setting joins the one grid, nothing is divided
    assert topic.joined_sub_studies(OLD, grid, None) is None


# -- an audit's change to the settings and to the parts (Engine._hold_audit_repairs_to_the_schema) ---------------------

PARTS = [
    {"name": "p1", "vary": ["alpha", "beta"], "hold": {"gamma": "x"}},
    {"name": "p2", "vary": ["gamma"], "hold": {"alpha": 1, "beta": 1}},
]


def _measure(grid: dict[str, Any], subs: list[dict[str, Any]] | None) -> dict[str, Any]:
    return {**DRAFT, "protocol": {"runs_per_setting": 300, "grid": grid, **({"sub_studies": subs} if subs else {})}}


def test_a_grid_change_that_would_drop_the_plans_parts_is_refused_with_its_parts(tmp_path: Path) -> None:
    eng = _critique_engine(tmp_path, [])
    before = _measure(OLD["grid"], PARTS)
    amended = _measure({"alpha": [1, 2, 3]}, PARTS)  # the settings the parts vary are gone
    design, not_applied = eng._hold_audit_repairs_to_the_schema(copy.deepcopy(before), amended)
    assert design["protocol"]["grid"] == OLD["grid"]
    assert [s["name"] for s in design["protocol"]["sub_studies"]] == ["p1", "p2"], "the parts are not dropped"
    keys = {n["key"]: n["reason"] for n in not_applied}
    assert "protocol.grid" in keys and "protocol.sub_studies" not in keys, "only the change the audit made is named"
    assert "together" in keys["protocol.grid"] and "`beta`" in keys["protocol.grid"]


def test_known_positive_a_grid_and_parts_change_that_read_together_is_made(tmp_path: Path) -> None:
    """Neither half reads alone (a new setting no old part varies; a part that varies a setting the old grid lacks), both
    read together: the audit's change is made whole."""
    eng = _critique_engine(tmp_path, [])
    before = _measure(OLD["grid"], PARTS)
    grid = {**OLD["grid"], "delta": [1, 2]}
    subs = [*PARTS, {"name": "p3", "vary": ["delta"], "hold": {"alpha": 1, "beta": 1, "gamma": "x"}}]
    subs = [{**s, "hold": {**s["hold"], **({"delta": 1} if "delta" not in s["vary"] else {})}} for s in subs]
    design, not_applied = eng._hold_audit_repairs_to_the_schema(copy.deepcopy(before), _measure(grid, subs))
    assert design["protocol"]["grid"] == grid and [s["name"] for s in design["protocol"]["sub_studies"]] == ["p1", "p2", "p3"]
    assert not not_applied


def test_known_positive_a_parts_free_grid_change_is_still_made(tmp_path: Path) -> None:
    eng = _critique_engine(tmp_path, [])
    design, not_applied = eng._hold_audit_repairs_to_the_schema(
        _measure(OLD["grid"], None), _measure({**OLD["grid"], "alpha": [1, 2, 3, 4]}, None))
    assert design["protocol"]["grid"]["alpha"] == [1, 2, 3, 4] and not not_applied


def test_the_audits_parts_that_vary_settings_its_own_grid_change_removed_are_refused_with_that_reason(tmp_path: Path) -> None:
    eng = _critique_engine(tmp_path, [])
    before = _measure(OLD["grid"], PARTS)
    other_parts = [{"name": "q", "vary": ["beta"], "hold": {"alpha": 1, "gamma": "x"}}]
    design, not_applied = eng._hold_audit_repairs_to_the_schema(
        copy.deepcopy(before), _measure({"alpha": [1, 2, 3], "gamma": ["x", "y"]}, other_parts))
    assert design["protocol"] == before["protocol"], "both halves are put back"
    reasons = eng._audit_reasons(not_applied)
    assert "`beta`" in reasons["protocol.sub_studies"] and reasons["protocol.grid"] == reasons["protocol.sub_studies"]


# -- a setting with one value gets more: the parts that do not say it stay at the value they had -------------------------

ONE = {**OLD["grid"], "delta": [0.1]}


def test_a_part_that_does_not_say_a_setting_that_had_one_value_stays_at_it(tmp_path: Path) -> None:
    """The plan had one value of ``delta``, so no part had to say it; the audit gives it a second one and adds it to one
    part. The change used to be refused whole, since the other part did not say its value."""
    eng = _critique_engine(tmp_path, [])
    before = _measure(ONE, PARTS)
    subs = [PARTS[0], {**PARTS[1], "vary": ["gamma", "delta"]}]
    design, not_applied = eng._hold_audit_repairs_to_the_schema(
        copy.deepcopy(before), _measure({**ONE, "delta": [0.1, 0.5]}, subs))
    assert not not_applied
    assert design["protocol"]["grid"]["delta"] == [0.1, 0.5]
    first, second = design["protocol"]["sub_studies"]
    assert first["hold"] == {"gamma": "x", "delta": 0.1} and second["vary"] == ["gamma", "delta"]
    assert "delta" not in second["hold"]


def test_known_positive_a_value_no_part_would_run_is_refused_and_named(tmp_path: Path) -> None:
    eng = _critique_engine(tmp_path, [])
    before = _measure(ONE, PARTS)
    design, not_applied = eng._hold_audit_repairs_to_the_schema(
        copy.deepcopy(before), _measure({**ONE, "delta": [0.1, 0.5]}, PARTS))
    assert design["protocol"] == before["protocol"]
    assert [n["key"] for n in not_applied] == ["protocol.grid"], "only the change the audit made is named"
    assert "0.5" in not_applied[0]["reason"] and "never be run" in not_applied[0]["reason"]


def test_known_positive_nothing_is_filled_that_the_plan_did_not_say() -> None:
    old = {"grid": ONE, "sub_studies": PARTS}
    gone = {**old, "grid": {**ONE, "delta": [0.3, 0.5]}}  # the value the parts ran at has left the setting
    assert plan.parts_at_the_value_they_had(old, gone) == (PARTS, [])
    added = {**old, "grid": {**ONE, "epsilon": [1, 2]}}  # a setting the plan did not have
    assert plan.parts_at_the_value_they_had(old, added) == (PARTS, [])
    silent = [PARTS[0], {"name": "p2", "vary": ["gamma"], "hold": {"beta": 1}}]  # alpha had three values in the plan
    kept, why, refused = plan.audit_scan_division(old, {"grid": {**ONE, "alpha": [1, 2, 3, 4]}, "sub_studies": silent})
    assert why is not None and "`alpha`" in why and refused == ["sub_studies"], "the added value stands with the plan's parts"
    assert kept == {"grid": {**ONE, "alpha": [1, 2, 3, 4]}, "sub_studies": PARTS}


def test_values_the_audit_adds_are_not_lost_with_parts_that_cannot_be_read() -> None:
    old = {"grid": OLD["grid"], "sub_studies": PARTS}
    unread = [PARTS[0], {"name": "p2", "vary": ["gamma"]}]  # its other settings are not said
    kept, why, refused = plan.audit_scan_division(old, {"grid": {**OLD["grid"], "alpha": [1, 1.5, 2, 3]}, "sub_studies": unread})
    assert kept["grid"]["alpha"] == [1, 1.5, 2, 3] and kept["sub_studies"] == PARTS and refused == ["sub_studies"]
    assert why is not None and "with the settings the audit wrote" in why
    alone = {"grid": OLD["grid"]}  # a plan without parts has none to keep
    assert plan.audit_scan_division(alone, {"grid": {**OLD["grid"], "alpha": [1, 1.5, 2, 3]}, "sub_studies": unread})[0] == alone
    # known positive: a setting with fewer values may have lost what the unread part ran: neither is taken
    kept, _why, refused = plan.audit_scan_division(old, {"grid": {**OLD["grid"], "alpha": [1, 2]}, "sub_studies": unread})
    assert kept == old and refused == ["grid", "sub_studies"]


# -- the same for a search's scan (the block's own grid and sub_studies) ------------------------------------------------

SCAN = {"fin_spacing": [2.0, 3.0, 4.0], "fin_thickness": [0.5, 1.0], "fin_count": [10, 20]}
SCAN_PARTS = [
    {"name": "spacing", "vary": ["fin_spacing", "fin_thickness"], "hold": {"fin_count": 10}},
    {"name": "count", "vary": ["fin_count"], "hold": {"fin_spacing": 2.0, "fin_thickness": 0.5}},
]


def _search(grid: dict[str, Any], subs: list[dict[str, Any]] | None, **more: Any) -> dict[str, Any]:
    design = copy.deepcopy(HEAT_SINK)
    block = design["protocol"]["optimisation"]
    block["grid"] = grid
    if subs is not None:
        block["sub_studies"] = subs
    block.update(more)
    return design


def test_a_search_scan_cut_to_one_setting_does_not_drop_its_parts(tmp_path: Path) -> None:
    eng = _search_engine(tmp_path, [])
    before = _search(SCAN, SCAN_PARTS)
    assert plan.normalize_design(copy.deepcopy(before))[0] is not None
    design, not_applied = eng._hold_audit_repairs_to_the_schema(copy.deepcopy(before), _search({"fin_spacing": [2.0, 3.0, 4.0]}, SCAN_PARTS))
    block = design["protocol"]["optimisation"]
    assert block["grid"] == SCAN and [s["name"] for s in block["sub_studies"]] == ["spacing", "count"]
    reasons = eng._audit_reasons(not_applied)
    assert "together" in reasons["protocol.optimisation.grid"] and "`fin_thickness`" in reasons["protocol.optimisation.grid"]
    assert "protocol.optimisation.sub_studies" not in reasons, "the audit did not change the parts"


def test_known_positive_a_search_scan_and_parts_cut_together_are_made(tmp_path: Path) -> None:
    eng = _search_engine(tmp_path, [])
    cut_parts = [{"name": "spacing", "vary": ["fin_spacing"], "hold": {}}]
    design, not_applied = eng._hold_audit_repairs_to_the_schema(
        _search(SCAN, SCAN_PARTS), _search({"fin_spacing": [2.0, 3.0, 4.0]}, cut_parts))
    block = design["protocol"]["optimisation"]
    assert block["grid"] == {"fin_spacing": [2.0, 3.0, 4.0]} and [s["vary"] for s in block["sub_studies"]] == [["fin_spacing"]]
    assert not not_applied


def test_a_part_left_out_of_a_partly_applied_block_keeps_its_own_reason(tmp_path: Path) -> None:
    """A rewrite of the search block applied except one part: the open item of that part (not the block's others) carries
    the reader's reason, not the generic 'FI did not apply it'."""
    eng = _search_engine(tmp_path, [])
    bad_budget = {"starts": 4, "per_start": 60, "seconds_per_evaluation": "measured on a few evaluations first"}
    _design, not_applied = eng._hold_audit_repairs_to_the_schema(
        _search(SCAN, SCAN_PARTS), _search(SCAN, SCAN_PARTS, evaluation_budget=bad_budget, baseline={
            "values": {"fin_spacing": 2.5, "fin_thickness": 1.2, "fin_count": 18}, "source": "[4] Table 1"}))
    reasons = eng._audit_reasons(not_applied)
    assert "protocol.optimisation" not in reasons, "the block as a whole was applied"
    path = "protocol.optimisation.evaluation_budget"
    assert path in reasons and "could not be read" in reasons[path]
    props = [{"path": path, "value": bad_budget, "objection": "o", "fix": "f", "check": "c"}]
    held, missing = audit_open.split(props, _search(SCAN, SCAN_PARTS))
    assert not held and missing
    audit_open.record(tmp_path, held, missing, reasons=reasons, default_reason="", iteration=0)
    items = audit_open._load(tmp_path)["open"]
    assert items and "could not be read" in items[0]["reason"] and items[0]["reason"] != "FI did not apply it"


def test_the_audit_may_change_how_the_study_is_divided_not_what_it_is_judged_by(tmp_path: Path) -> None:
    """``sub_studies`` goes with ``grid`` as something the audit may change, so a compatible pair is taken together."""
    eng = _critique_engine(tmp_path, [])
    assert eng._audit_may_not_change("protocol.sub_studies") is False
    before = _measure(OLD["grid"], PARTS)
    grid = {**OLD["grid"], "delta": [1, 2]}
    subs = [{**s, "hold": {**s["hold"], "delta": 1}} for s in PARTS] + [
        {"name": "p3", "vary": ["delta"], "hold": {"alpha": 1, "beta": 1, "gamma": "x"}}]
    got, changed = eng._keep_what_the_results_are_judged_by(before, _measure(grid, subs))
    assert got["protocol"]["grid"] == grid and [s["name"] for s in got["protocol"]["sub_studies"]] == ["p1", "p2", "p3"]
    assert not changed


# -- a part taken out of the settings for one that cannot be read ------------------------------------------------------

SETUPS = {"alpha": [1, 2, 3], "setup": ["main", "printed_case"]}
SETUP_PARTS = [{"name": "main", "vary": ["alpha"], "hold": {"setup": "main"}},
               {"name": "beside the printed value", "vary": ["setup"], "hold": {"alpha": 2}}]


def test_a_part_the_study_runs_is_not_lost_for_a_replacement_that_cannot_be_read(tmp_path: Path) -> None:
    """The audit took a value out of the settings and wrote the part that ran it anew, holding a name the settings do not
    have: applying the first and refusing the second would leave the study without the part."""
    before = _measure(SETUPS, SETUP_PARTS)
    amended = _measure({"alpha": [1, 2, 3], "setup": ["main"]},
                       [SETUP_PARTS[0], {"name": "beside the printed value", "vary": ["alpha"], "hold": {"width_mm": 4}}])
    design, not_applied = _critique_engine(tmp_path, [])._hold_audit_repairs_to_the_schema(copy.deepcopy(before), amended)
    assert design["protocol"]["grid"] == SETUPS and design["protocol"]["sub_studies"] == SETUP_PARTS
    assert {n["key"] for n in not_applied} == {"protocol.grid", "protocol.sub_studies"}
    assert "`setup=printed_case`" in not_applied[0]["reason"] and "width_mm" in not_applied[0]["reason"]


def test_known_positive_an_unreadable_part_that_costs_no_value_is_left_out_alone(tmp_path: Path) -> None:
    amended = _measure({**SETUPS, "alpha": [1, 2, 3, 4]}, [*SETUP_PARTS, {"name": "extra", "vary": ["width_mm"], "hold": {}}])
    design, not_applied = _critique_engine(tmp_path, [])._hold_audit_repairs_to_the_schema(_measure(SETUPS, SETUP_PARTS), amended)
    assert design["protocol"]["grid"]["alpha"] == [1, 2, 3, 4] and design["protocol"]["sub_studies"] == SETUP_PARTS
    assert len(not_applied) == 1 and "width_mm" in not_applied[0]["reason"]


def test_known_positive_a_value_and_its_part_taken_out_together_are_made(tmp_path: Path) -> None:
    amended = _measure({"alpha": [1, 2, 3], "setup": ["main"]}, SETUP_PARTS[:1])
    design, not_applied = _critique_engine(tmp_path, [])._hold_audit_repairs_to_the_schema(_measure(SETUPS, SETUP_PARTS), amended)
    assert design["protocol"]["grid"]["setup"] == ["main"] and not not_applied


# -- a fixed number of the plan that one part needs at another value ----------------------------------------------------


def test_the_value_one_part_needs_is_not_put_on_the_whole_study(tmp_path: Path) -> None:
    """The plan fixes ``load`` at 5; the audit let one part hold it at 2 and listed only 2 in the grid. A setting with one
    value is that for every part, so the main part would have run at 2 as well. Listing both, each part at its own, is made."""
    before = {**OLD, "sub_studies": PARTS, "constants": {"load": 5, "alpha": 2}}
    at_two = [PARTS[0], {**PARTS[1], "hold": {**PARTS[1]["hold"], "load": 2}}]
    only_two = {**before, "grid": {**OLD["grid"], "load": [2]}, "sub_studies": at_two}
    kept, why, refused = plan.audit_scan_division(before, only_two)
    assert refused == ["grid", "sub_studies"] and kept["grid"] == OLD["grid"] and kept["sub_studies"] == PARTS
    assert "`load` is 5 in `protocol.constants`" in why and "at 2 only" in why and "`alpha`" not in why
    kept, _why, refused = plan.audit_scan_division({**OLD, "constants": {"load": 5}}, {
        **OLD, "constants": {"load": 5}, "grid": {**OLD["grid"], "load": [2]}})
    assert refused == ["grid"] and "load" not in kept["grid"], "a plan without parts would run at 2 throughout too"
    assert "or leave `load` out of `protocol.grid`" in _why and "`hold`" not in _why, "it has no parts to write a value in"
    both = {**only_two, "grid": {**OLD["grid"], "load": [5, 2]},
            "sub_studies": [{**PARTS[0], "hold": {**PARTS[0]["hold"], "load": 5}}, at_two[1]]}
    assert plan.audit_scan_division(before, both) == (both, None, [])
    moved = {**only_two, "constants": {"load": 2}}
    assert plan.audit_scan_division(before, moved)[2] == [], "a number the audit changed itself agrees with the grid"


@pytest.mark.asyncio
async def test_a_correction_of_the_settings_may_give_the_parts_that_hold_them(tmp_path: Path) -> None:
    """The refusal said that settings and parts are changed together, and the correction of the parts was then thrown away
    as "not asked about", so the change to the settings could not be read a second time."""
    eng = _critique_engine(tmp_path, [])
    before = _measure(OLD["grid"], PARTS)
    grid = {**OLD["grid"], "delta": [1, 2]}
    amended = _measure(grid, PARTS)
    design, not_applied = eng._hold_audit_repairs_to_the_schema(copy.deepcopy(before), amended)
    assert [n["key"] for n in not_applied] == ["protocol.grid"]
    subs = [{**PARTS[0], "vary": ["alpha", "beta", "delta"]}, {**PARTS[1], "hold": {**PARTS[1]["hold"], "delta": 1}}]
    asked = []

    async def reply(prompt: str, **_k: Any) -> tuple[str, dict[str, Any]]:
        asked.append(prompt)
        return "", {"fixes": {"protocol.grid": grid, "protocol.sub_studies": subs}}

    eng._chat_json = reply
    design, not_applied = await eng._ask_the_audit_to_correct_parts(before, amended, design, not_applied, "design_self_critique")
    assert len(asked) == 1 and "give both when one needs the other changed" in asked[0]
    assert not not_applied and design["protocol"]["grid"] == grid and design["protocol"]["sub_studies"] == subs


def test_the_second_audit_may_add_a_result_and_may_not_touch_the_ones_there_are(tmp_path: Path) -> None:
    """A number a point asked for, named by the audit after FI had completed the plan, was refused with "the audit may
    change how the study is run, not what its results are judged by", though it changed nothing the plan had."""
    eng = _critique_engine(tmp_path, [])
    own = [{"id": "flow", "kind": "value"}, {"id": "loss", "kind": "value"}]
    before = {"method": "m", "protocol": {"grid": {"gap": [1, 2]}, "metrics": own, "oracles": [{"name": "mass"}]}}
    first = {"id": "fails_first", "kind": "value"}
    added = {**before, "protocol": {**before["protocol"], "metrics": [*own, first], "derived": [{"id": "worst_gap", "how": "argmax"}]}}
    got, changed = eng._keep_what_the_results_are_judged_by(before, added)
    assert got["protocol"] == added["protocol"] and not changed
    moved = {**before, "protocol": {**before["protocol"], "metrics": [{"id": "flow", "kind": "ratio"}, first], "oracles": []}}
    got, changed = eng._keep_what_the_results_are_judged_by(before, moved)
    assert got["protocol"]["metrics"] == [*own, first] and got["protocol"]["oracles"] == [{"name": "mass"}] and changed


def _share(name: str) -> dict[str, str]:
    return {"id": name, "kind": "proportion", "unit": "1", "estimand": f"the share of runs counted as {name}"}


def test_a_result_the_audit_adds_leaves_the_precision_target_on_the_metric_it_was_on(tmp_path: Path) -> None:
    from core.run_estimate import precision_metric

    eng = _critique_engine(tmp_path, [])
    own, other = _share("share"), _share("late_share")
    before = {"method": "m", "protocol": {"grid": {"gap": [1, 2]}, "metrics": [own], "precision": {"target_half_width": 0.03}}}
    got, changed = eng._keep_what_the_results_are_judged_by(
        before, {**before, "protocol": {**before["protocol"], "metrics": [own, other]}})
    assert got["protocol"]["metrics"] == [own, other] and not changed
    assert precision_metric(got["protocol"]) == precision_metric(before["protocol"]) == ("share", "proportion")
    # a target that names no metric of several holds every share: a new share would be judged by it, a mean would not
    two = {**before, "protocol": {**before["protocol"], "metrics": [own, _share("early_share")]}}
    mean = {**_share("delay"), "kind": "mean"}
    got, _changed = eng._keep_what_the_results_are_judged_by(
        two, {**two, "protocol": {**two["protocol"], "metrics": [*two["protocol"]["metrics"], other, mean]}})
    assert [m["id"] for m in got["protocol"]["metrics"]] == ["share", "early_share", "delay"]
    assert got["protocol"]["precision"] == {"target_half_width": 0.03}
    # nothing added: the target is written as the plan wrote it
    same, _changed = eng._keep_what_the_results_are_judged_by(before, before)
    assert same["protocol"] == before["protocol"]


def test_an_added_result_that_clashes_with_the_plan_costs_only_itself(tmp_path: Path) -> None:
    from core import plan as _plan

    eng = _critique_engine(tmp_path, [])
    own = _share("share")
    good = _share("late_share")
    before = {"method": "m", "protocol": {"grid": {"mode": ["fast", "slow"]}, "metrics": [own]}}
    assert _plan.protocol_fault(before["protocol"])[1] is None
    clash = _share("fast")
    assert _plan.protocol_fault({**before["protocol"], "metrics": [own, clash]})[1] is not None  # the clash is a real one
    asked = {"grid": {"mode": ["fast", "slow", "idle"]}, "metrics": [own, clash, good],
             "derived": [{"id": "late_share", "how": "the largest"}]}
    got, changed = eng._keep_what_the_results_are_judged_by(before, {**before, "protocol": asked})
    assert got["protocol"]["grid"] == asked["grid"] and got["protocol"]["metrics"] == [own, good] and changed
    assert "derived" not in got["protocol"] and _plan.protocol_fault(got["protocol"])[1] is None


def test_a_proposal_taken_in_part_is_recorded_as_taken_in_part(tmp_path: Path) -> None:
    from core import audit_open_items as items

    eng = _critique_engine(tmp_path, [])
    own, new = _share("share"), _share("late_share")
    before = {"hypothesis": "h", "method": "m", "protocol": {"grid": {"gap": [1, 2]}, "metrics": [own]}}
    asked = [{**own, "kind": "value"}, new]
    said = [{"objection": "o", "changes": [{"path": "protocol.metrics", "value": asked}]}]
    amended, _changed = eng._keep_what_the_results_are_judged_by(before, {**before, "protocol": {**before["protocol"], "metrics": asked}})
    eng._reconcile_audit_changes(before, amended, said, amended, iteration=0)
    (item,) = items.read(eng.quest_root)["open"]
    assert "added the results it names that the plan did not have (late_share)" in item["reason"]
    # known positive: a proposal that adds nothing is recorded as before
    only = [{"objection": "o", "changes": [{"path": "protocol.metrics", "value": [{**own, "kind": "value"}]}]}]
    eng._reconcile_audit_changes(before, before, only, before, iteration=0)
    assert any("not what its results are judged by" in x["reason"] for x in items.read(eng.quest_root)["open"])
