"""A known-answer check whose number FI cannot compute from the plan's own `measure` (a formula FI cannot read, decided
from the plan alone) is the plan's to fix: it is not run, never counted against the code, and said in the paper's
limitations. A check whose readable measure names a value the simulation does not return stays the code's."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from core import code_checks, criteria, disclosure, oracle_check, oracle_forms, trial_runner

UNREADABLE = "abs(rate_a - rate_b) + (0 if 5 <= share <= 95 else 1000)"  # if/else: no formula FI reads


def _check(name: str, measure: str, **more: Any) -> dict[str, Any]:
    return {"name": name, "kind": "invariant", "check": "the two rates agree", "case": {"n": 4}, "expected": 0.0,
            "tolerance": 0.01, "measure": measure, "reference": "derivation: the two rates are the same quantity", **more}


@pytest.mark.parametrize("measure", [UNREADABLE, "corr(a_hat, b_hat) over trials", "mean(v)/(s^2/3)", "ratio_of(a) - 1"])
def test_a_formula_fi_cannot_read_is_named(measure: str) -> None:
    assert oracle_forms.unreadable_measure(_check("c", measure))


@pytest.mark.parametrize("measure", ["rate_gap", "error rate", "abs(rate_a - rate_b)", "mean(gap)", "p-value"])
def test_a_name_plain_words_or_a_readable_formula_is_not(measure: str) -> None:
    assert oracle_forms.unreadable_measure(_check("c", measure)) is None


def test_a_check_with_no_case_is_not_judged_here() -> None:
    assert oracle_forms.unreadable_measure({k: v for k, v in _check("c", UNREADABLE).items() if k != "case"}) is None


def test_computable_keeps_the_rest_and_names_the_one_left_out() -> None:
    kept, left = oracle_check.computable([_check("gap", "abs(rate_a - rate_b)"), _check("bad", UNREADABLE)])
    assert [o["name"] for o in kept] == ["gap"]
    assert list(left) == ["bad"] and "cannot be read" in left["bad"]


def _quest(tmp_path: Path) -> Path:
    root = tmp_path / "q"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text("def run_trial(**kw):\n    return {'rate_a': 1.0}\n", encoding="utf-8")
    return root


def _fake_measure(seen: list[list[str]]) -> Any:
    async def fake(*args: Any, **_kw: Any) -> tuple[list[dict[str, Any]], list[str], bool]:
        oracles = args[4]
        seen.append([o["name"] for o in oracles])
        checks, problems = [], []
        for o in oracles:
            if o["measure"] == "abs(rate_a - 1)":
                checks.append({"name": o["name"], "value": 0.0, "measured_by": "engine"})
            else:  # what the real run gives: no number (unreadable, or a name the simulation did not return)
                problems.append(f"the oracle {o['name']!r}: the simulation returned rate_a but the oracle measures "
                                f"{o['measure']!r}")
        return checks, problems, False
    return fake


@pytest.mark.asyncio
async def test_an_unreadable_check_is_not_counted_against_the_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path)
    seen: list[list[str]] = []
    monkeypatch.setattr(trial_runner, "measure_oracles", _fake_measure(seen))
    protocol = {"oracles": [_check("gap", "abs(rate_a - 1)"), _check("bad", UNREADABLE)]}
    got = await code_checks._oracle_verdict(root, protocol, executor=None, python=sys.executable, env={}, log=None,
                                            timeout_s=10)
    # The old code ran both and counted 'bad' as "no number could be measured", a failure of the code.
    assert got.passed is True, got.says
    assert seen == [["gap"]]
    assert got.details["not_computed"] == ["bad"] and "not run" in got.says


@pytest.mark.asyncio
async def test_a_readable_check_naming_a_value_not_returned_still_counts(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path)
    monkeypatch.setattr(trial_runner, "measure_oracles", _fake_measure([]))
    for measure in ("abs(rate_b - 1)", "rate_b", "abs(rat_a - 1)"):  # a missing name, a missing bare name, a typo
        protocol = {"oracles": [_check("gap", "abs(rate_a - 1)"), _check("other", measure)]}
        got = await code_checks._oracle_verdict(root, protocol, executor=None, python=sys.executable, env={}, log=None,
                                                timeout_s=10)
        assert got.passed is False and "no number could be measured" in got.says, measure


@pytest.mark.asyncio
async def test_with_no_check_left_nothing_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path)
    monkeypatch.setattr(trial_runner, "measure_oracles", _fake_measure([]))
    got = await code_checks._oracle_verdict(root, {"oracles": [_check("bad", UNREADABLE)]}, executor=None,
                                            python=sys.executable, env={}, log=None, timeout_s=10)
    assert got.passed is None and "FI can compute" in got.says


def test_a_criterion_on_an_unreadable_check_is_not_measured() -> None:
    protocol = {"oracles": [_check("gap", "abs(rate_a - 1)"), _check("bad", UNREADABLE)],
                "criteria": [{"name": "agree", "oracle": "gap", "direction": "lower", "target": 0.01, "tolerance": 0.001},
                             {"name": "agree too", "oracle": "bad", "direction": "lower", "target": 0.01,
                              "tolerance": 0.001}]}
    assert [c["name"] for c in criteria.countable(protocol)] == ["agree"]
    assert [c["oracle"] for c in criteria.from_checks(protocol)] == ["gap"]


def test_the_paper_says_which_checks_were_not_run(tmp_path: Path) -> None:
    root = tmp_path / "q"
    (root / "needs").mkdir(parents=True)
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(
        {"status": "passed", "not_computed": {"bad": "FI cannot compute its number"}}), encoding="utf-8")
    said = disclosure._not_computed_sentence(root)
    assert said.startswith('The known-answer check "bad" was not run') and "checks nothing" in said
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": "passed"}), encoding="utf-8")
    assert disclosure._not_computed_sentence(root) == ""


@pytest.mark.asyncio
async def test_with_every_check_unreadable_the_plan_is_asked_to_rewrite_their_measures() -> None:
    import logging

    from core.engine_improve import ImproveStageMixin

    asked: list[str] = []

    class Fake:
        _log = logging.getLogger("test")

        def _planned_oracles(self) -> dict[str, Any]:
            return {}

        def _put_back_moved_expected(self, _before: Any) -> None:
            return None

        async def revise_plan(self, request: str, **_kw: Any) -> None:
            asked.append(request)

    ok = await ImproveStageMixin._declare_oracles(Fake(), None, unreadable={"bad": "FI cannot compute its number"})  # type: ignore[arg-type]
    assert ok is True
    assert "Rewrite each check's `measure`" in asked[0] and "the check 'bad'" in asked[0]
    assert "declares no oracle" not in asked[0]
    # the known positive: with nothing declared, the plan is still asked to add a check
    await ImproveStageMixin._declare_oracles(Fake())  # type: ignore[arg-type]
    assert asked[1].startswith("The protocol declares no oracle")


@pytest.mark.asyncio
async def test_a_cap_on_an_at_least_value_that_the_rewrite_of_unreadable_checks_adds_is_not_taken(tmp_path: Path) -> None:
    """The rewrite of checks FI cannot compute may add checks and change every field (``_declare_scope(False)``): a cap it
    adds on a quantity the commission states only as "at least", at that value's case, is not taken, and the plan says
    why (made-up drain rate; the merge of every scoped answer about the checks holds this)."""
    from core import plan
    from tests.test_plan_parts_only import CAP, Scripted, _names, _with_limit

    eng, path, before = _with_limit(tmp_path)
    fixed = {"name": "no_gain", "measure": "max(0, gain)", "case": {"n": 1}, "expected": 0, "tolerance": 0.02}
    Scripted(eng, [{"protocol": {"oracles": [fixed, CAP]}}])
    assert await eng._declare_oracles(unreadable={"no_gain": "it has no measure"}) is True
    after = path.read_text(encoding="utf-8")
    assert CAP["name"] not in _names(after) and plan.parse(after).design is not None
    assert [o for o in plan.raw_design_block(after)["protocol"]["oracles"] if o["name"] == "no_gain"][0]["measure"] == "max(0, gain)"
    assert f"FI did not take the check '{CAP['name']}'" in after



def _commission_check_as_fi_loads_it(eng: Any, text: str) -> dict[str, Any]:
    from core import known_values, plan
    from tests.test_plan_parts_only import FLOOR

    design = known_values.kept(plan.parse(text).design, eng.quest_root)
    return [o for o in design["protocol"]["oracles"] if o["name"] == FLOOR["name"]][0]


REWRITTEN = {"name": "no_gain", "measure": "max(0, gain)", "case": {"n": 1}, "expected": 0, "tolerance": 0.02}


@pytest.mark.asyncio
async def test_the_commission_check_that_the_rewrite_of_unreadable_checks_turns_into_a_cap_gets_its_earlier_version_back(
        tmp_path: Path) -> None:
    """The merge of that rewrite (``_declare_scope(False)``, every field may change) judges the commission-named check
    too: a measure turned into a cap just above an "at least" value (``max(0, drain_rate - 0.51)``, which FI then holds
    to the floor, so it fails an honest 0.53) is not taken; the earlier measure stays, so 0.53 passes and 0.49 still
    fails, and the plan says why (made-up drain rate). The oracle gate itself makes this ask only when no check can be
    computed, which a commission check measured by its quantity prevents: this drives the merge directly."""
    from core import known_values, plan
    from tests.test_plan_parts_only import FLOOR, Scripted, _with_limit

    eng, path, _before = _with_limit(tmp_path)
    Scripted(eng, [{"protocol": {"oracles": [REWRITTEN, {**FLOOR, "measure": "max(0, drain_rate - 0.51)"}]}}])
    assert await eng._declare_oracles(unreadable={"no_gain": "it has no measure"}) is True
    after = path.read_text(encoding="utf-8")
    assert plan.parse(after).design is not None
    check = _commission_check_as_fi_loads_it(eng, after)
    assert known_values._fails(check, "drain_rate", 0.53) is False, f"an honest 0.53 fails {check['measure']!r}"
    assert known_values._fails(check, "drain_rate", 0.49) is True
    assert f"FI did not take the check '{FLOOR['name']}'" in after and "The earlier version is kept." in after
    assert [o for o in plan.raw_design_block(after)["protocol"]["oracles"] if o["name"] == "no_gain"][0]["measure"] == "max(0, gain)"
    refused = json.loads((eng.quest_root / ".fi" / "oracle_review.json").read_text(encoding="utf-8"))["direction_refused"]
    assert [r["check"] for r in refused] == [FLOOR["name"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [{"case": {"n_cells": 20}}, {"measure": "outflow_rate"}, {"measure": "mean(drain_rate)"}])
async def test_the_commission_check_moved_or_measured_by_one_quantity_alone_in_that_rewrite_is_taken(
        tmp_path: Path, change: dict[str, Any]) -> None:
    """The known negative on the same path: the commission check moved to another case, or measured by one quantity
    alone, is taken as the rewrite gave it, and an honest value passes it."""
    from core import known_values, plan
    from tests.test_plan_parts_only import FLOOR, Scripted, _with_limit

    eng, path, _before = _with_limit(tmp_path)
    Scripted(eng, [{"protocol": {"oracles": [REWRITTEN, {**FLOOR, **change}]}}])
    assert await eng._declare_oracles(unreadable={"no_gain": "it has no measure"}) is True
    after = path.read_text(encoding="utf-8")
    assert "FI did not take the check" not in after
    raw = [o for o in plan.raw_design_block(after)["protocol"]["oracles"] if o["name"] == FLOOR["name"]][0]
    assert {k: raw[k] for k in change} == change
    check = _commission_check_as_fi_loads_it(eng, after)
    quantity = known_values._over_trials(change.get("measure", "drain_rate"))
    assert known_values._fails(check, quantity, 0.53) is False and known_values._fails(check, quantity, 0.49) is True
