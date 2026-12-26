"""A known-answer check that fixes no number to judge by is set aside, and every other check is still measured and judged
(core/oracle_check.py ``judgeable``): one such check never silences the rest. The set-aside check is recorded apart
(``no_numbers``), has its own evidence gap and its own sentence in the run record (the quality report), and the
paper's Run paragraph names it: under the commission's published value it was for, else after the judged checks. When no check has numbers, nothing changes: the plan is asked, else nothing is judged.

No model is called; the study is made up here (a tank whose drain rate the commission bounds from below, and a decay
constant the plan checks)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from core import accepted_checks, code_checks, commission, disclosure, known_values, oracle_check, trial_runner
from core import paper_facts as pf

DRAIN = "drain rate at full tank"
DECAY = {"name": "decay constant", "kind": "special_case", "check": "the level decays at the closed-form rate",
         "case": {"n": 4}, "expected": 0.5, "tolerance": 0.01, "measure": "decay"}
#: FI's check of a commission limit the plan gave no measure: FI writes its source and tolerance, never a number.
BARE = {"name": DRAIN, "check": "the commission's known value for a full tank", "kind": "published_value",
        "tolerance": 0.02, "tolerance_mode": "absolute", "bound": "at_least"}
COMMISSION = {"known_values": [
    {"name": DRAIN, "value": 0.5, "tolerance": 0.02, "bound": "at_least", "case": "a full tank",
     "passage": "the drain rate is at least 0.5", "source": {"file": "tank_notes.txt", "title": "Tanks"}}]}


# ---- the split -------------------------------------------------------------------------------------------------------


def test_a_check_with_no_number_is_set_aside_and_the_others_are_kept() -> None:
    kept, aside = oracle_check.judgeable([DECAY, BARE])
    assert kept == [DECAY]
    assert list(aside) == [DRAIN] and "no an expected value" not in aside[DRAIN]
    assert aside[DRAIN] == "the plan gives it no expected value, case or measure, so it names no number FI can judge it by"


def test_a_check_with_every_field_but_a_negative_tolerance_is_set_aside_with_its_reason() -> None:
    """A check that names every part but allows a negative difference fixes no number either: it is set aside with
    that reason (the reason once listed the missing parts only, and with none missing it raised)."""
    negative = {**DECAY, "name": "level at half time", "tolerance": -0.01}
    kept, aside = oracle_check.judgeable([DECAY, negative])
    assert kept == [DECAY]
    assert aside == {"level at half time": "its tolerance is negative, so it allows nothing"}


def test_a_check_with_no_number_under_another_checks_name_is_not_set_aside() -> None:
    """Two checks under one name cannot be told apart in any record kept by name: nothing is set aside, so the guard
    against a duplicate name (and the bare check's own path) still sees both, as before."""
    twin = {**BARE, "name": " Decay CONSTANT "}
    assert oracle_check.judgeable([DECAY, twin]) == ([DECAY, twin], {})
    assert oracle_check.duplicate_names([DECAY, twin]), "the same pair the duplicate guard names"
    # names the duplicate guard tells apart (inner spaces differ) are two checks: the bare one is set aside
    spaced = {**BARE, "name": "decay  constant"}
    assert not oracle_check.duplicate_names([DECAY, spaced])
    assert list(oracle_check.judgeable([DECAY, spaced])[1]) == ["decay  constant"]
    assert oracle_check.judgeable([DECAY, twin, BARE]) == ([DECAY, twin], {DRAIN: oracle_check.judgeable(
        [DECAY, BARE])[1][DRAIN]})
    found = oracle_check.problems([DECAY], {"checks": [{"name": DECAY["name"], "value": 0.7}]}, 0)
    judged = oracle_check.judged([DECAY], {"checks": [{"name": DECAY["name"], "value": 0.7}], "engine_measured": True})
    assert accepted_checks.offer(found, [DECAY, twin], judged)[0] == []


def test_with_no_check_that_has_numbers_nothing_is_set_aside() -> None:
    """The known negative: the caller's own path for a plan with no number to judge by stays as it was."""
    assert oracle_check.judgeable([BARE]) == ([BARE], {})
    assert oracle_check.judgeable([]) == ([], {})
    assert oracle_check.judgeable([DECAY]) == ([DECAY], {})


def test_while_the_plan_can_be_asked_only_a_check_whose_numbers_are_fis_is_set_aside() -> None:
    plans_own = {"name": "level after one hour", "check": "the level after one hour", "tolerance": "small"}
    kept, aside = oracle_check.judgeable([DECAY, BARE, plans_own], ask=True,
                                         fi_numbers=known_values.check_names(COMMISSION))
    assert kept == [DECAY, plans_own], "the plan's own check is kept, to be asked for its numbers"
    assert list(aside) == [DRAIN]
    kept, aside = oracle_check.judgeable([DECAY, BARE, plans_own], ask=False,
                                         fi_numbers=known_values.check_names(COMMISSION))
    assert kept == [DECAY] and list(aside) == [DRAIN, "level after one hour"]


def test_the_checks_fi_writes_the_numbers_of_are_the_commissions_known_values() -> None:
    assert known_values.check_names(COMMISSION) == {DRAIN}
    assert known_values.check_names({"known_values": [{"name": "  Drain   rate at FULL tank "}]}) == {DRAIN}
    assert known_values.check_names({}) == set() and known_values.check_names(None) == set()


# ---- the code check ------------------------------------------------------------------------------------------------------


def _quest(tmp_path: Path) -> Path:
    root = tmp_path / "q"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text("def run_trial(**kw):\n    return {'decay': 0.5}\n", encoding="utf-8")
    return root


def _fake_measure(seen: list[list[str]], value: float) -> Any:
    async def fake(*args: Any, **_kw: Any) -> tuple[list[dict[str, Any]], list[str], bool]:
        oracles = args[4]
        seen.append([o["name"] for o in oracles])
        return [{"name": o["name"], "value": value, "measured_by": "engine"} for o in oracles], [], False
    return fake


@pytest.mark.asyncio
@pytest.mark.parametrize("value, passed", [(0.7, False), (0.5, True)])
async def test_the_code_check_judges_the_other_checks_and_names_the_set_aside_one(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: float, passed: bool) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(trial_runner, "measure_oracles", _fake_measure(seen, value))
    got = await code_checks._oracle_verdict(_quest(tmp_path), {"oracles": [DECAY, BARE]}, executor=None,
                                            python=sys.executable, env={}, log=None, timeout_s=10)
    # The old code ran nothing: "a known-answer check of the plan has no numbers FI can judge it by, so none was run".
    assert got.passed is passed, got.says
    assert seen == [[DECAY["name"]]]
    assert got.details["no_numbers"] == [DRAIN]
    # its twin without the bare check decides the same: the agent's rounds are sent back for the same checks
    twin = await code_checks._oracle_verdict(_quest(tmp_path / "twin"), {"oracles": [DECAY]}, executor=None,
                                             python=sys.executable, env={}, log=None, timeout_s=10)
    assert twin.passed is got.passed and twin.details["checks"] == got.details["checks"]
    assert "no_numbers" not in twin.details


@pytest.mark.asyncio
async def test_the_code_check_with_every_check_bare_runs_none_as_before(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(trial_runner, "measure_oracles", _fake_measure(seen, 0.5))
    got = await code_checks._oracle_verdict(_quest(tmp_path), {"oracles": [BARE]}, executor=None,
                                            python=sys.executable, env={}, log=None, timeout_s=10)
    assert got.passed is None and "none was run" in got.says and seen == []


# ---- going on with the measured failures ---------------------------------------------------------------------------------


def test_the_measured_failure_is_gone_on_with_beside_a_check_with_no_number() -> None:
    judged = oracle_check.judged([DECAY], {"checks": [{"name": DECAY["name"], "value": 0.7}], "engine_measured": True})
    found = oracle_check.problems([DECAY], {"checks": [{"name": DECAY["name"], "value": 0.7}]}, 0)
    checks, why = accepted_checks.offer(found, [DECAY, BARE], judged)
    # The old code: "a check gives no number to compare with, so nothing was judged and there is no failure to record".
    assert why == "" and [c["name"] for c in checks] == [DECAY["name"]] and checks[0]["measured"] == 0.7
    # every check bare: still nothing to go on with
    assert accepted_checks.offer(found, [BARE], [])[0] == []


# ---- what the paper says -------------------------------------------------------------------------------------------------


def _record(root: Path, **more: Any) -> Path:
    (root / "needs").mkdir(parents=True, exist_ok=True)
    judged = [{"name": DECAY["name"], "value": 0.5, "expected": 0.5, "limit": 0.01, "passed_by_engine": True,
               "measured_by": "engine"}]
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(
        {"status": "ok", "judged_by": "engine", "attempts": [{"attempt": 0, "judged": judged,
                                                              "checks": [{"name": DECAY["name"], "value": 0.5}]}],
         **more}), encoding="utf-8")
    return root


def test_the_run_record_names_the_set_aside_check_in_its_own_sentence(tmp_path: Path) -> None:
    root = _record(tmp_path / "q", no_numbers={DRAIN: "the plan gives it no measure"})
    said = disclosure._no_numbers_sentence(root)
    assert said.startswith(f'The known-answer check "{DRAIN}" was not run') and "checks nothing" in said
    # nothing is said of the other checks: one of them may have crashed, so "the others were judged" is not FI's to say
    assert "the other checks" not in said
    assert disclosure._no_numbers_sentence(_record(tmp_path / "none")) == ""


def test_the_run_paragraph_names_a_set_aside_check_of_the_plans_own(tmp_path: Path) -> None:
    """The paper's Run paragraph (FI's own words) names a set-aside check beside the judged ones: a paper that said only
    "1 known answer: 1 met" left a declared check out without a word."""
    root = _record(tmp_path / "q", no_numbers={"level after one hour": "the plan gives it no expected value"})
    out = pf.checks_sentences(root)
    assert out[0] == "Before the main run the code was checked against 1 known answer given in the study's plan: 1 met."
    assert out[-1] == ("1 other check declared in the plan, \"level after one hour\", was set aside: the plan gives it no "
                       "number to judge by, so it checks nothing in this study.")
    # the known negative: with no check set aside, the paragraph is the count and the checks only
    assert len(pf.checks_sentences(_record(tmp_path / "none"))) == 2
    # the checks with numbers gave no report: the set-aside one is still named (nothing is counted as checked)
    crashed = _record(tmp_path / "crashed", no_numbers={"level after one hour": "the plan gives it no expected value"})
    record = json.loads((crashed / "needs" / "ORACLE_CHECK.json").read_text(encoding="utf-8"))
    record["attempts"][0]["judged"] = []
    (crashed / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(record), encoding="utf-8")
    assert pf.checks_sentences(crashed) == [
        "1 check declared in the plan, \"level after one hour\", was set aside: the plan gives it no number to judge by, so it "
        "checks nothing in this study."], "no other check was judged, so it is not called another one"


def test_the_commissions_value_says_its_check_was_set_aside_and_the_judged_checks_keep_their_verdicts(
        tmp_path: Path) -> None:
    root = _record(tmp_path / "q", no_numbers={DRAIN: "the plan gives it no measure"})
    (root / "inputs").mkdir()
    commission.staged_path(root).write_text(json.dumps(COMMISSION), encoding="utf-8")
    out = pf.checks_sentences(root)
    assert out[0] == "Before the main run the code was checked against 1 known answer given in the study's plan: 1 met."
    # The old row: "no check was judged under this name", as if the plan had none.
    assert (f"{DRAIN} (published at least 0.5): its check names no number that can be judged (the plan gave it no "
            "quantity to measure), so it was set aside and not judged") in out[1]
    assert out[2] == "The other check of the code was met as well."
    # named once, in its published value's row: no second sentence for it
    assert sum("set aside" in line for line in out) == 1
    # the known positive: a known value with no check under its name at all still says so
    plain = _record(tmp_path / "plain")
    (plain / "inputs").mkdir()
    commission.staged_path(plain).write_text(json.dumps(COMMISSION), encoding="utf-8")
    assert "no check was judged under this name" in pf.checks_sentences(plain)[1]
