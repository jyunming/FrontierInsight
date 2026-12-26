"""A commission's ordered check the plan wrote under a name of its own (core/order_match.py).

The plan's model is asked once, for all such checks together, which of its own checks each is; FI believes the answer only
as far as its numbers show, renames the plan's check so no bare duplicate is left, and sets aside what stays without a
measure. The study is made up here (a cup of tea cooling in a room); the model is a function that returns a fixed answer."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from string import Template
from types import SimpleNamespace
from typing import Any

from core import known_values, order_match
from core import oracle_check as oracle
from core.engine_plan import PlanStageMixin

PROMPT = Template((Path(__file__).resolve().parent.parent / "agents" / "plan_orders.md").read_text(encoding="utf-8"))

SLOPE = {"name": "log slope is minus the rate", "case": "a cup at 90 C in a 20 C room, rate 0.05 per minute",
         "expected": -0.05, "tolerance": 1e-6, "why": "d ln(T - T_room) / dt = -k"}
ROOM = {"name": "the cup ends at room temperature", "case": "the same cup after 20 hours", "expected": 20.0,
        "tolerance": 0.001, "why": "T(t) -> T_room as t -> infinity"}
EVEN = {"name": "cooling does not depend on the sign of the offset", "case": "offset +5 C and -5 C", "expected": 0.0,
        "tolerance": 1e-6, "why": "the law is linear"}
KNOWN = {"name": "halving time of the cup's excess temperature, in minutes", "value": 13.863, "tolerance": 0.01,
         "case": "rate 0.05 per minute", "passage": "the halving time is ln 2 / k",
         "source": {"file": "source/a.txt", "title": "a", "year": 2000, "authors": ["A"]}}

# the plan's own checks, under names of their own
OWN_SLOPE = {"name": "cooling_rate_recovered", "check": "slope of ln(T - T_room)", "kind": "special_case", "expected": -0.05,
             "tolerance": 1e-6, "case": {"rate": 0.05, "t0": 90}, "measure": "slope"}
OWN_ROOM = {"name": "late_time_temperature", "check": "temperature at 20 hours", "kind": "special_case", "expected": 20.0,
            "tolerance": 0.0005, "case": {"rate": 0.05, "hours": 20}, "measure": "t_final"}
OWN_OTHER = {"name": "heat_loss_is_positive", "check": "power out of the cup", "kind": "invariant", "expected": 1.0,
             "tolerance": 0.1, "case": {"rate": 0.05}, "measure": "power_out"}


def commission_with(*checks: dict[str, Any], known: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    return {"question": "How fast does a cup of tea cool?", "scope": "a cup in a room", "limits": {"hours": 1, "model_calls": 20},
            "known_values": list(known), "no_known_values": not known,
            "success": [{"condition": "the cooling rate is reported", "verify": "a table"}],
            "failure": [{"condition": "none is reported", "verify": "a table"}], "doubts": [],
            **({"checks": list(checks)} if checks else {})}


def protocol_with(*oracles: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {"grid": {"rate": [0.01, 0.05]}, "constants": {"t0": 90, "hours": 20}, "oracles": list(oracles), **more}


def asking(reply: Any) -> tuple[Any, list[str]]:
    seen: list[str] = []

    async def ask(prompt: str) -> Any:
        seen.append(prompt)
        return reply

    return ask, seen


def ided(protocol: dict[str, Any], data: dict[str, Any], reply: Any) -> Any:
    """``reply`` with each answer, written here under the order's name, put under the id the question gives the order."""
    if not isinstance(reply, dict) or not isinstance(reply.get("orders"), dict):
        return reply
    ids = {kv["name"]: order_match.order_id(i) for i, kv in enumerate(order_match.wanted(protocol, data))}
    return {"orders": {ids.get(k, k): v for k, v in reply["orders"].items()}}


def run(protocol: dict[str, Any], data: dict[str, Any], reply: Any) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    ask, seen = asking(ided(protocol, data, reply))
    out, record, _answer = asyncio.run(order_match.match(protocol, data, ask, PROMPT))
    return out, record, seen


def names(protocol: dict[str, Any]) -> list[str]:
    return [o["name"] for o in protocol["oracles"]]


# ---- the asking --------------------------------------------------------------------------------------------------------


def test_a_plan_whose_checks_are_named_right_makes_no_call() -> None:
    data = commission_with(SLOPE, ROOM)
    right = [{**OWN_SLOPE, "name": SLOPE["name"]}, {**OWN_ROOM, "name": ROOM["name"]}]
    out, record, seen = run(protocol_with(*right), data, {"orders": {}})
    assert seen == [] and record == {} and out == protocol_with(*right)
    assert order_match.wanted(protocol_with(*right), commission_with()) == [], "a commission with no orders asks nothing"


def test_every_check_with_no_measure_is_asked_in_one_call_with_the_plans_own_checks_shown() -> None:
    data = commission_with(SLOPE, ROOM, EVEN, known=(KNOWN,))
    bare = {"name": ROOM["name"], "expected": 20.0, "tolerance": 0.001}  # named right, but nothing to measure
    ask_what = {"orders": {}}
    _out, _record, seen = run(protocol_with(OWN_SLOPE, OWN_ROOM, OWN_OTHER, bare), data, ask_what)
    assert len(seen) == 2, "one call for all of them, and one more for what could not be used"
    assert "FI could not use the answer" not in seen[0] and "- C4: the answer has nothing for it" in seen[1]
    said = seen[0]
    for text in (SLOPE["name"], ROOM["name"], EVEN["name"], KNOWN["name"], "cooling_rate_recovered", "late_time_temperature",
                 "slope of ln(T - T_room)", "t_final", "C1", "C4"):
        assert text in said
    assert "C3 (ordered check) `the cup ends at room temperature`" in said, "a check named right but with no measure is asked"


# ---- what FI believes of the answer ------------------------------------------------------------------------------------


def test_a_check_the_plan_has_under_its_own_name_is_renamed_and_no_duplicate_is_left() -> None:
    data = commission_with(SLOPE, ROOM, EVEN)
    criterion = {"name": "recovers the rate", "oracle": "cooling_rate_recovered", "use": "error", "direction": "lower",
                 "target": 1e-3, "tolerance": 1e-4}
    protocol = protocol_with(OWN_SLOPE, OWN_ROOM, OWN_OTHER, criteria=[criterion])
    reply = {"orders": {SLOPE["name"]: {"same_as": "cooling_rate_recovered"}, ROOM["name"]: {"same_as": "Late_Time_Temperature"},
                        EVEN["name"]: {"cannot": "the simulation returns one offset only"}}}
    out, record, _seen = run(protocol, data, reply)
    assert [r["outcome"] for r in record.values()] == ["matched", "matched", "cannot"]
    assert names(out) == [SLOPE["name"], ROOM["name"], "heat_loss_is_positive"]
    assert out["criteria"][0]["oracle"] == SLOPE["name"], "a criterion follows the check it names"
    filled = known_values.fill_checks({"protocol": out}, data, {})["protocol"]["oracles"]
    by = {o["name"]: o for o in filled}
    assert len(filled) == 4, "the plan's three, and the third order bare: no duplicate of a matched one"
    assert by[SLOPE["name"]]["measure"] == "slope" and by[SLOPE["name"]]["expected"] == -0.05
    assert by[ROOM["name"]]["tolerance"] == 0.0005, "a check harder than the order keeps its own tolerance"
    assert "expected" not in by[EVEN["name"]] and "measure" not in by[EVEN["name"]], "no number is written for what cannot be measured"


def test_a_check_the_plan_does_not_have_gets_the_case_and_measure_the_model_gives() -> None:
    data = commission_with(EVEN)
    reply = {"orders": {EVEN["name"]: {"case": {"rate": 0.05, "t0": 95}, "measure": "abs(t_plus - t_minus)"}}}
    out, record, _ = run(protocol_with(OWN_OTHER), data, reply)
    assert record[EVEN["name"]]["outcome"] == "completed"
    filled = {o["name"]: o for o in known_values.fill_checks({"protocol": out}, data, {})["protocol"]["oracles"]}
    assert filled[EVEN["name"]]["case"] == {"rate": 0.05, "t0": 95} and filled[EVEN["name"]]["measure"] == "abs(t_plus - t_minus)"
    assert (filled[EVEN["name"]]["expected"], filled[EVEN["name"]]["tolerance"]) == (0.0, 1e-6)


def test_a_match_is_refused_when_the_numbers_or_the_names_do_not_bear_it_out() -> None:
    data = commission_with(SLOPE, ROOM, EVEN)
    protocol = protocol_with(OWN_SLOPE, OWN_ROOM, OWN_OTHER)
    # (a) another expected value; (b) a check that is not in the plan; (c) one check named for two orders
    reply = {"orders": {SLOPE["name"]: {"same_as": "heat_loss_is_positive"}, ROOM["name"]: {"same_as": "no_such_check"},
                        EVEN["name"]: {"same_as": "heat_loss_is_positive"}}}
    out, record, _ = run(protocol, data, reply)
    assert {n: r["outcome"] for n, r in record.items()} == {SLOPE["name"]: "refused", ROOM["name"]: "refused",
                                                            EVEN["name"]: "refused"}
    assert "is not the order's" in record[SLOPE["name"]]["why"] or "more than one order" in record[SLOPE["name"]]["why"]
    assert "no check with a measure named" in record[ROOM["name"]]["why"]
    assert names(out) == names(protocol), "nothing was renamed"
    twice = run(protocol_with(OWN_SLOPE), commission_with(SLOPE, {**SLOPE, "name": "the same, again"}),
                {"orders": {SLOPE["name"]: {"same_as": "cooling_rate_recovered"},
                            "the same, again": {"same_as": "cooling_rate_recovered"}}})[1]
    assert all("more than one order" in r["why"] for r in twice.values()), "one check serves one order only"


def test_the_plans_nearest_check_that_measures_something_else_is_never_matched() -> None:
    """The planted fault: the order is not in the plan, and the nearest check has another expected value or none that fits."""
    data = commission_with(ROOM)
    near = {**OWN_ROOM, "name": "late_time_temperature", "expected": 25.0}
    out, record, _ = run(protocol_with(near), data, {"orders": {ROOM["name"]: {"same_as": "late_time_temperature"}}})
    assert record[ROOM["name"]]["outcome"] == "refused" and names(out) == ["late_time_temperature"]
    absent, record, _ = run(protocol_with(OWN_OTHER), data, {"orders": {ROOM["name"]: {"cannot": "no end temperature is returned"}}})
    assert record[ROOM["name"]]["outcome"] == "cannot" and names(absent) == ["heat_loss_is_positive"]


def test_only_the_order_whose_measure_cannot_be_read_is_asked_again_with_the_reason() -> None:
    """A live plan: a measure written "max(...) for z in [-500, 500]" left the ordered check without one, so not run."""
    data = commission_with(SLOPE, EVEN)
    replies = [{"orders": {"C1": {"same_as": "cooling_rate_recovered"},
                           "C2": {"case": {"offset_c": 5}, "measure": "max(loss(z) - loss(-z)) for z in [-5, 5]"}}},
               {"orders": {"C1": {"case": {"offset_c": 5}, "measure": "max_asymmetry"}}}]
    seen: list[str] = []

    async def ask(prompt: str) -> Any:
        seen.append(prompt)
        return replies[len(seen) - 1]

    out, record, answer = asyncio.run(order_match.match(protocol_with(OWN_SLOPE), data, ask, PROMPT))
    assert record[SLOPE["name"]]["outcome"] == "matched" and record[EVEN["name"]]["measure"] == "max_asymmetry"
    assert SLOPE["name"] not in seen[1].split("Ordered checks (each")[1] and "- C1: its measure cannot be read" in seen[1]
    assert names(out) == [SLOPE["name"], EVEN["name"]] and len(json.loads(answer)) == 2


def test_a_case_or_measure_FI_cannot_check_is_refused() -> None:
    data = commission_with(EVEN)
    protocol = protocol_with(OWN_OTHER)
    for case, measure, said in (({"rate": 0.05}, "0.0", "holds no name the simulation returns"),
                                ({"rate": 0.05}, "abs(a - ", "cannot be read"),
                                ({"rate": 0.05}, "", "gives no measure")):
        out, record, _ = run(protocol, data, {"orders": {EVEN["name"]: {"case": case, "measure": measure}}})
        assert record[EVEN["name"]]["outcome"] == "refused" and said in record[EVEN["name"]]["why"], (case, measure)
        assert names(out) == names(protocol)
    _, record, _ = run(protocol, data, None)
    assert record[EVEN["name"]]["outcome"] == "refused" and "no answer" in record[EVEN["name"]]["why"]
    _, record, _ = run(protocol, data, {"orders": {EVEN["name"]: "it is the heat loss one"}})
    assert record[EVEN["name"]]["outcome"] == "refused"


def test_an_exact_known_value_is_matched_the_same_way_and_a_limit_is_not_asked() -> None:
    limit = {**KNOWN, "name": "the halving time is at most one hour", "value": 60.0, "bound": "at_most", "tolerance": 0.01}
    data = commission_with(known=(KNOWN, limit))
    own = {**OWN_OTHER, "name": "half_life", "expected": 13.863, "tolerance": 0.005, "measure": "half_life"}
    assert [kv["name"] for kv in order_match.wanted(protocol_with(own), data)] == [KNOWN["name"]]
    out, record, _ = run(protocol_with(own), data, {"orders": {KNOWN["name"]: {"same_as": "half_life"}}})
    assert record[KNOWN["name"]]["outcome"] == "matched" and names(out) == [KNOWN["name"]]


def test_the_same_commission_asked_again_makes_no_new_duplicate() -> None:
    data = commission_with(SLOPE)
    out, _record, _ = run(protocol_with(OWN_SLOPE), data, {"orders": {SLOPE["name"]: {"same_as": "cooling_rate_recovered"}}})
    once = known_values.fill_checks({"protocol": out}, data, {})
    twice = known_values.fill_checks(copy.deepcopy(once), data, {})
    assert once == twice and names(once["protocol"]) == [SLOPE["name"]]


# ---- the check that stays bare is set aside ---------------------------------------------------------------------------


def test_an_ordered_check_with_no_measure_names_no_number_and_the_gate_sets_it_aside() -> None:
    data = commission_with(SLOPE, ROOM)
    plan = {"protocol": protocol_with({**OWN_ROOM, "name": ROOM["name"]})}
    filled = known_values.fill_checks(plan, data, {})["protocol"]["oracles"]
    bare = next(o for o in filled if o["name"] == SLOPE["name"])
    assert "expected" not in bare and "tolerance" not in bare and "measure" not in bare
    assert oracle.unjudgeable([bare]), "no number: the engine cannot judge it"
    run_these, aside = oracle.judgeable(filled, ask=True, fi_numbers=known_values.check_names(data))
    assert [o["name"] for o in run_these] == [ROOM["name"]] and set(aside) == {SLOPE["name"]}
    assert "no expected value" in aside[SLOPE["name"]] and "measure" in aside[SLOPE["name"]]
    # the orders are the commission's, still: the paper reads them from the commission, never from the plan's check
    assert {kv["name"] for kv in known_values._commission.ordered(data)} == {SLOPE["name"], ROOM["name"]}


def test_a_plan_check_named_right_but_with_no_measure_is_written_without_numbers_too() -> None:
    data = commission_with(ROOM)
    plan = {"protocol": protocol_with({"name": ROOM["name"], "expected": 25.0, "tolerance": 5.0, "case": {"hours": 20}})}
    out = known_values.fill_checks(plan, data, {})["protocol"]["oracles"][0]
    assert "expected" not in out and "tolerance" not in out and out["case"] == {"hours": 20}


# ---- the engine's step -------------------------------------------------------------------------------------------------


def _engine(tmp_path: Path, reply: str | None, *, client: Any = object()) -> tuple[Any, list[str]]:
    calls: list[str] = []

    async def chat(prompt: str, node: str = "") -> str:
        calls.append(node)
        if reply is None:
            raise RuntimeError("the model is away")
        return reply

    log = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    engine = SimpleNamespace(fi_dir=tmp_path / ".fi", _client=client, _log=log, _prompts={"plan_orders": PROMPT}, _chat=chat,
                             _runs_code=lambda state: True)
    return engine, calls


def test_the_engine_asks_once_records_the_answer_and_does_not_ask_again(tmp_path: Path) -> None:
    data = commission_with(SLOPE, ROOM)
    design = {"protocol": protocol_with(OWN_SLOPE, OWN_ROOM)}
    reply = json.dumps({"orders": {"C1": {"same_as": "`cooling_rate_recovered`"}, "C2": {"cannot": "none"}}})
    engine, calls = _engine(tmp_path, reply)
    out, notes = asyncio.run(PlanStageMixin._match_the_orders(engine, {}, design, data))
    assert calls == ["plan_contract"] and names(out["protocol"])[0] == SLOPE["name"]
    assert any(SLOPE["name"] in n and "cooling_rate_recovered" in n for n in notes) and any("cannot be judged" in n for n in notes)
    record = json.loads((tmp_path / ".fi" / order_match.FILE).read_text(encoding="utf-8"))
    assert record["asked"] == [SLOPE["name"], ROOM["name"]] and record["outcome"][SLOPE["name"]]["outcome"] == "matched"
    again, notes = asyncio.run(PlanStageMixin._match_the_orders(engine, {}, design, data))
    assert calls == ["plan_contract"] and again == out, "a quest that asked does not ask again: the answer kept is used again"


def test_the_engine_does_not_ask_without_a_model_or_a_study_that_runs_code_and_a_failed_call_is_no_stop(tmp_path: Path) -> None:
    data = commission_with(SLOPE)
    design = {"protocol": protocol_with(OWN_SLOPE)}
    for engine, calls in (_engine(tmp_path / "a", "{}", client=None), ):
        assert asyncio.run(PlanStageMixin._match_the_orders(engine, {}, design, data)) == (design, []) and calls == []
    engine, calls = _engine(tmp_path / "b", "{}")
    engine._runs_code = lambda state: False
    assert asyncio.run(PlanStageMixin._match_the_orders(engine, {}, design, data)) == (design, []) and calls == []
    engine, calls = _engine(tmp_path / "c", None)
    out, notes = asyncio.run(PlanStageMixin._match_the_orders(engine, {}, design, data))
    assert out == design and calls == ["plan_contract"] and "could not be asked" in notes[0]


# ---- what a review found ----------------------------------------------------------------------------------------------


def test_a_measure_that_gives_one_number_whatever_the_simulation_returns_is_refused() -> None:
    data = commission_with(ROOM)
    protocol = protocol_with(OWN_OTHER)
    for measure in ("max(20, 1)", "abs(0)", "y - y", "0 * y", "sqrt(4)", "round(20.0)", "pi", "y / y"):
        _, record, _ = run(protocol, data, {"orders": {ROOM["name"]: {"case": {"rate": 0.05}, "measure": measure}}})
        assert record[ROOM["name"]]["outcome"] == "refused", measure
    _, record, _ = run(protocol, data, {"orders": {ROOM["name"]: {"case": {"rate": 0.05}, "measure": "max(t_final, 1)"}}})
    assert record[ROOM["name"]]["outcome"] == "completed"


def test_a_check_that_serves_another_order_of_the_commission_is_never_taken_over() -> None:
    a = {**EVEN, "name": "order a"}
    b = {**EVEN, "name": "order b"}
    data = commission_with(a, b)
    served = {**OWN_OTHER, "name": "order a", "expected": 0.0, "tolerance": 1e-6, "measure": "asym"}
    protocol = protocol_with(served)
    assert [kv["name"] for kv in order_match.wanted(protocol, data)] == ["order b"]
    out, record, _ = run(protocol, data, {"orders": {"order b": {"same_as": "order a"}}})
    assert record["order b"]["outcome"] == "refused" and names(out) == ["order a"]


def test_an_answer_that_could_not_be_read_is_not_kept_and_a_rewritten_plan_is_asked_again(tmp_path: Path) -> None:
    data = commission_with(SLOPE)
    design = {"protocol": protocol_with(OWN_SLOPE)}
    engine, calls = _engine(tmp_path, "not json at all")
    asyncio.run(PlanStageMixin._match_the_orders(engine, {}, design, data))
    assert calls == ["plan_contract", "plan_contract"], "asked once more when nothing could be read"
    assert not (tmp_path / ".fi" / order_match.FILE).exists()
    engine, calls = _engine(tmp_path, json.dumps({"orders": {"C1": {"same_as": "cooling_rate_recovered"}}}))
    out, _ = asyncio.run(PlanStageMixin._match_the_orders(engine, {}, design, data))
    assert calls == ["plan_contract"] and names(out["protocol"]) == [SLOPE["name"]]
    renamed = {"protocol": protocol_with({**OWN_SLOPE, "name": "another_name_of_it"})}
    asyncio.run(PlanStageMixin._match_the_orders(engine, {}, renamed, data))
    assert calls == ["plan_contract"] * 3, "a plan with other checks is a new question (its answer names a check gone: asked again)"


def test_a_bare_ordered_check_is_set_aside_even_when_the_plan_has_no_other_check_with_numbers() -> None:
    data = commission_with(SLOPE, ROOM)
    filled = known_values.fill_checks({"protocol": protocol_with()}, data, {})["protocol"]["oracles"]
    keep, aside = oracle.judgeable(filled, fi_numbers=known_values.check_names(data))
    assert keep == [] and set(aside) == {SLOPE["name"], ROOM["name"]}
    # a plan check with no numbers that is not the commission's is left to the caller's own path, as before
    own = {"name": "mine"}
    keep, aside = oracle.judgeable([own], fi_numbers=known_values.check_names(data))
    assert keep == [own] and aside == {}
