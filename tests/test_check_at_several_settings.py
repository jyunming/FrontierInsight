"""A known-answer check that must hold at several settings of the study is measured at each of them (core/oracle_check.py
``settings_of``, core/trial_runner.py ``_one_of_settings``).

The real case: a check ordered for every combination of a study was written with the combinations in words. FI called the
simulation once with that text, the code took its own default for the settings, that one combination was right and the check
was called met while the code was wrong at another. A made-up mixer study stands in for it here; the simulation runs through
the real trial runner in its own process, and no model is called.
"""

from __future__ import annotations

import asyncio
import json
import random
import string
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

from core import accepted_checks, code_layout, degenerate_results, engine_base, hidden_check, improve_speed, oracle_check
from core import oracle_forms, oracle_review, oracle_triage, order_match, paper_facts, reference_values, trial_runner
from core import optimise_search as search
from core.execution import SharedInterpreterExecutor

# The mass lost in a mixer must be 0 whatever the mixer and the load; the code is wrong for one mixer at one load.
SIMULATION = '''
import time

def run_cell(cell):
    mixer, load = cell.get("mixer", "paddle"), cell.get("load", 1)
    if mixer == "broken":
        raise ValueError("no such mixer")
    if mixer == "slow":
        time.sleep(30)
    return {"lost": 0.25 if (mixer, load) == ("drum", 5) else 0.01 * (mixer == "ribbon"), "dt_used": cell["dt"]}
'''
GRID = {"mixer": ["paddle", "ribbon", "drum"], "load": [1, 5], "dt": [0.1]}
PROTOCOL: dict[str, Any] = {"grid": GRID}


def _check(case: Any, tolerance: float = 0.05, **more: Any) -> dict[str, Any]:
    return {"name": "no mass is lost", "kind": "invariant", "check": "mass in minus mass out", "expected": 0,
            "tolerance": tolerance, "case": case, "measure": "lost", "reference": "derivation: mass is conserved", **more}


def _measure(tmp_path: Path, checks: list[dict[str, Any]], protocol: Any = PROTOCOL, code: str = SIMULATION, timeout_s: int = 300,
             **kw: Any) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True, exist_ok=True)
    (root / "code" / "simulate.py").write_text(code, encoding="utf-8")
    got, problems, _ = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", checks,
        timeout_s=timeout_s, in_each_run=None, most_trials=4, protocol=protocol, **kw))
    return got, problems, oracle_check.judged(checks, {"checks": got, "engine_measured": True})


@pytest.mark.parametrize("at_once", [1, 3])
def test_one_wrong_setting_among_right_ones_is_not_met(tmp_path: Path, at_once: int) -> None:
    check = _check({"mixer": "every", "load": "every"})
    got, _problems, judged = _measure(tmp_path, [check], at_once=at_once)
    assert judged[0]["passed_by_engine"] is False and judged[0]["value"] == 0.25
    assert judged[0]["settings"] == {"count": 6, "measured": 6, "met": 5, "at": {"mixer": "drum", "load": 5}}
    said = oracle_check.problems([check], {"checks": got, "engine_measured": True}, 0)
    assert "the farthest of 6 settings, at mixer=drum, load=5" in said[0]
    assert oracle_check.measured_case(check, judged[0], PROTOCOL) == ({"mixer": "drum", "load": 5}, {})


def test_every_setting_right_is_met_and_the_record_says_how_many(tmp_path: Path) -> None:
    check = _check({"mixer": ["ribbon", "paddle"], "load": "every", "dt": 0.1})
    got, problems, judged = _measure(tmp_path, [check])
    assert judged[0]["passed_by_engine"] is True and not problems and len(got) == 1
    assert judged[0]["settings"] == {"count": 4, "measured": 4, "met": 4, "at": {"mixer": "ribbon", "load": 1}}
    assert "the farthest of 4 settings" in oracle_check.analysis_note(judged)


def test_a_setting_that_cannot_run_leaves_the_check_without_a_number(tmp_path: Path) -> None:
    protocol = {"grid": {**GRID, "mixer": ["paddle", "broken", "ribbon"]}}
    unrun: dict[str, str] = {}
    _got, problems, judged = _measure(tmp_path, [_check({"mixer": "every"})], protocol, unrun=unrun)
    assert judged[0]["passed_by_engine"] is None and judged[0]["value"] is None
    assert judged[0]["settings"]["count"] == 3 and judged[0]["settings"]["measured"] == 2
    assert len(problems) == 1 and "no such mixer" in problems[0] and "at 1 of its 3 settings: mixer=broken" in problems[0]
    assert "no such mixer" in unrun["no mass is lost"]


def test_settings_there_was_no_time_for_leave_the_check_open_and_ask_for_more_time(tmp_path: Path) -> None:
    protocol = {"grid": {**GRID, "mixer": ["paddle", "slow", "ribbon"]}}
    unrun: dict[str, str] = {}
    check = _check({"mixer": "every"})
    got, problems, judged = _measure(tmp_path, [check], protocol, timeout_s=8, unrun=unrun)
    assert judged[0]["passed_by_engine"] is None and judged[0]["undecided"] is True and not unrun
    assert any("ran out of time" in p for p in problems)  # what the gate reads to run the checks once more with twice the time
    # It says nothing against the code: the look at a failing check sets it aside, as one its trials did not decide.
    text = oracle_triage.trials_entry(check, judged[0])["cause"]["text"]
    said = oracle_check.problems([check], {"checks": got, "engine_measured": True}, 0)[0]
    n = judged[0]["settings"]["measured"]
    assert 1 <= n < 3 and f"FI had time for {n} of the 3 settings" in text and "was not decided" in said and " on ." not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("lost, repairs", [("0.0", False), ("0.25", True)])
async def test_the_gate_asks_no_repair_for_a_right_code_that_is_slow(tmp_path: Path, lost: str, repairs: bool) -> None:
    """One mixer takes longer than the gate allows, at twice the time too. A code right at the others is not sent to a repair
    and the check goes on not decided; a code wrong at one of the others is repaired."""
    from core.engine import Engine
    from tests import test_known_answer_self_checks as gates

    engine = Engine(gates._config(tmp_path))
    engine.config = engine.config.model_copy(update={"execution": engine.config.execution.model_copy(update={"timeout_s": 5})})
    model = gates._Model(recompute={"expected": 0, "how": "mass is conserved"})
    engine._client = model
    code = SIMULATION.replace("time.sleep(30)", "time.sleep(200)").replace("0.01 * (mixer == \"ribbon\")", lost)
    grid = {"mixer": ["paddle", "slow"], "load": [1, 5], "dt": [0.1]}
    write = gates._write_plan
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gates, "_write_plan", lambda e, oracles: write(e, oracles, grid))
        await gates._gate(engine, [_check({"mixer": "every", "load": 1})], code)
    record = gates._record(engine)
    judged = record["attempts"][-1]["judged"][0]
    assert bool(model.repairs) is repairs, record["attempts"]
    if not repairs:
        assert judged["undecided"] is True and record["went_on"][0]["undecided"] is True and record["status"] != "ok"
        assert "FI had time for 1 of the 2 settings" in record["went_on"][0]["undecided_words"]


def test_a_wrong_setting_fails_the_check_whatever_there_was_no_time_for(tmp_path: Path) -> None:
    protocol = {"grid": {**GRID, "mixer": ["drum", "slow"]}}
    _got, _problems, judged = _measure(tmp_path, [_check({"mixer": "every", "load": 5})], protocol, timeout_s=8)
    assert judged[0]["passed_by_engine"] is False and judged[0]["value"] == 0.25


def test_the_time_other_checks_hold_the_processes_is_not_the_checks_own(tmp_path: Path, monkeypatch: Any) -> None:
    """Three checks at the same three settings, 3 s a run on a made-up clock, 10 s for each check: each needs 9 s of its own at
    the most, and waits for the others. One that needs more than its own 10 s still runs out."""
    now = [0.0]

    async def run(*_a: Any, timeout_s: int, **_kw: Any) -> tuple[dict[str, Any] | None, str]:
        end = now[0] + min(cost, timeout_s)
        await asyncio.sleep(0.05)  # the runs beside it start on the same clock
        now[0] = max(now[0], end)
        return ({"lost": 0.0}, "") if timeout_s >= cost else (None, trial_runner.TimeLimit("run_cell() ran out of time"))

    monkeypatch.setattr(trial_runner, "time", types.SimpleNamespace(**{**vars(time), "monotonic": lambda: now[0]}))
    monkeypatch.setattr(trial_runner, "run_case", run)
    checks = [_check({"mixer": "every"}, name=n) for n in "abc"]
    for cost, met in ((3, True), (6, None)):
        now[0] = 0.0
        _got, problems, judged = _measure(tmp_path, checks, timeout_s=10, at_once=2)
        assert [j["passed_by_engine"] for j in judged] == [met] * 3, problems


def test_a_code_that_never_reads_the_setting_was_measured_at_one_setting_only(tmp_path: Path) -> None:
    code = 'def run_cell(cell):\n    return {"lost": 0.0, "dt_used": cell["dt"]}\n'
    check = _check({"mixer": "every"})
    _got, problems, judged = _measure(tmp_path, [check], code=code)
    assert judged[0]["passed_by_engine"] is None
    assert any("measured at 1 of its 3 settings only" in p and "'mixer'" in p for p in problems)
    assert judged[0]["settings"] == {"count": 3, "measured": 1, "met": 1, "at": {"mixer": "paddle"}, "unread": ["mixer"]}


def test_a_code_that_asks_for_the_setting_under_another_name_did_not_use_it(tmp_path: Path) -> None:
    code = 'def run_cell(cell):\n    m = cell.get("mixer_type", "paddle")\n    return {"lost": 0.25 if m == "drum" else 0.0}\n'
    _got, problems, judged = _measure(tmp_path, [_check({"mixer": "every"})], {"grid": {"mixer": GRID["mixer"]}}, code=code)
    assert judged[0]["passed_by_engine"] is None and any("never used 'mixer'" in p for p in problems)


def test_a_code_that_asks_for_nothing_and_returns_one_answer_was_measured_once(tmp_path: Path) -> None:
    _got, problems, judged = _measure(tmp_path, [_check({"mixer": "every"})], code='def run_cell(cell):\n    return {"lost": 0.0}\n')
    assert judged[0]["passed_by_engine"] is None and judged[0]["settings"]["measured"] == 1
    assert any("never used 'mixer'" in p for p in problems) and "asked_nothing" not in _got[0]


def test_a_setting_the_number_does_not_need_is_measured_in_whole_runs(tmp_path: Path) -> None:
    """A code told what the check reads skips the part that needs the load. Told nothing, it asks for the load, and the check
    is judged on those runs: met when they are right, not met when the study's own way gives another number at one of them."""
    code = """
import json, os

def run_cell(cell):
    wanted = json.loads(os.environ.get("FI_CHECK_READS") or "null")
    mixer, out = cell["mixer"], {"lost": 0.0, "dt_used": cell["dt"]}
    if wanted is None or "power" in wanted:
        out["power"] = 2.0 * cell["load"]
        WRONG
    return out
"""
    assert oracle_check.CHECK_READS_ENV in code
    check = _check({"mixer": "every", "load": "every"})
    _got, problems, judged = _measure(tmp_path / "a", [check], code=code.replace("WRONG", "pass"), at_once=2)
    assert judged[0]["passed_by_engine"] is True and judged[0]["settings"]["measured"] == 6 and not problems
    wrong = code.replace("WRONG", 'out["lost"] = 0.3 * (cell["load"] == 5)')
    _got, _problems, judged = _measure(tmp_path / "b", [check], code=wrong)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["at"]["load"] == 5


def test_a_wrong_number_of_a_code_that_ignores_the_setting_is_said_as_it_is(tmp_path: Path) -> None:
    code = 'def run_cell(cell):\n    return {"lost": 0.25, "dt_used": cell["dt"]}\n'
    check = _check({"mixer": "every"})
    got, _problems, judged = _measure(tmp_path, [check], code=code)
    said = oracle_check.problems([check], {"checks": got, "engine_measured": True}, 0)[0]
    assert judged[0]["passed_by_engine"] is False and "no number" not in said
    assert "measured at 1 of its 3 settings, as the code never used 'mixer'" in said


def test_listed_values_the_study_does_not_run_are_measured_too(tmp_path: Path) -> None:
    """A value outside the study in the list, or a value the study ran before FI made it smaller, once sent the whole list to
    the code as one value, and one good default passed the check."""
    code = 'def run_cell(cell):\n    return {"lost": 0.25 if cell["mixer"] in ("drum", 8) else 0.0, "dt_used": cell["dt"]}\n'
    slip = _check({"mixer": ["paddle", "ribbon", "drum", "drums"]})
    _got, _problems, judged = _measure(tmp_path / "a", [slip], code=code)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["count"] == 4
    assert judged[0]["settings"]["at"] == {"mixer": "drum"}
    whole, smaller = [1, 2, 3, 4, 5, 6, 8], [1, 2, 4, 6, 8]
    assert engine_base._resize_values_problem("mixer", whole, smaller) == ""
    _got, _problems, judged = _measure(tmp_path / "b", [_check({"mixer": whole})], {"grid": {"mixer": smaller, "dt": [0.1]}}, code=code)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["count"] == 7


def test_a_listed_value_the_study_does_not_run_goes_with_the_studys_other_settings() -> None:
    subs = [{"name": "mixers", "vary": ["mixer"], "hold": {"load": 1}}, {"name": "loads", "vary": ["load"], "hold": {"mixer": "drum"}}]
    protocol = {"grid": GRID, "sub_studies": subs}
    got = oracle_check.settings_of(_check({"mixer": ["drum", "none"], "load": [1, 5, 0]}), protocol)
    assert got == [{"mixer": "drum", "load": 1}, {"mixer": "drum", "load": 5}, {"mixer": "drum", "load": 0},
                   {"mixer": "none", "load": 1}, {"mixer": "none", "load": 5}, {"mixer": "none", "load": 0}]
    asked = oracle_forms.enforce({**PROTOCOL, "oracles": [_check({"mixer": ["paddle", "drums"]})]}).requests
    assert len(asked) == 1 and "'drums' for `mixer`" in asked[0] and "'paddle', 'ribbon', 'drum'" in asked[0]


RATE = ('import random\n\ndef run_trial(cell, trial_id, seed):\n    mixer = cell["mixer"]\n'
        '    return {"hit": 1.0 if random.Random(seed).random() < RIGHT else 0.0}\n')


@pytest.mark.parametrize("rate, met", [("0.95", True), ("0.95 - 0.1 * (mixer == 'k3')", False), ("2", False)])
def test_a_right_rate_at_many_settings_is_not_failed_by_a_run_of_equal_trials(tmp_path: Path, rate: str, met: bool) -> None:
    """Twenty ones in a row, and twenty more, are what a rate of 0.95 gives at one setting in eight: over twelve settings a
    right code was called wrong four times in five (the seeds of setting k5 give ninety). A rate that is wrong, at one setting or at all, still fails."""
    protocol = {"grid": {"mixer": ["k3", "k5"], "dt": [0.1]}}
    check = {"name": "hits", "kind": "special_case", "check": "rate", "expected": 0.95, "tolerance": 0.02,
             "measure": "mean(hit)", "reference": "derivation: made up", "case": {"mixer": "every"}}
    code = RATE.replace("RIGHT", rate)
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(code, encoding="utf-8")
    got, problems, _ = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", [check],
        timeout_s=600, in_each_run=None, protocol=protocol, at_once=2, repeated=True))
    judged = oracle_check.judged([check], {"checks": got, "engine_measured": True})[0]
    assert judged["passed_by_engine"] is met, (judged, problems)


def test_a_random_simulation_is_judged_at_every_setting_on_its_trials(tmp_path: Path) -> None:
    code = ('import random\n\ndef run_trial(cell, trial_id, seed):\n    x = random.Random(seed).random()\n'
            '    return {"lost": x * (0.5 if cell["mixer"] == "drum" else 0.01)}\n')
    _got, _problems, judged = _measure(tmp_path, [_check({"mixer": "every"}, per_trial=True)], code=code, repeated=True)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["at"] == {"mixer": "drum"}
    assert judged[0]["settings"]["met"] == 2


def test_a_case_of_one_setting_is_read_as_before(tmp_path: Path) -> None:
    for case in ({"mixer": "drum", "load": 5}, {"mixer": "drum", "load": 7}, {"speeds": [1, 2]}, {"load": [[1, 9]]},
                 {"dt": [0.1]}, {"mixer": "all three"}, {}):
        assert oracle_check.settings_of(_check(case), PROTOCOL) == [case]
        assert oracle_check.several_values(_check(case), PROTOCOL) == {}
    got, _problems, judged = _measure(tmp_path, [_check({"mixer": "drum", "load": 1})])
    assert "settings" not in got[0] and "settings" not in judged[0]


def test_a_list_that_is_one_value_of_the_setting_is_one_value() -> None:
    protocol = {"grid": {"blades": [[1, 2], [3, 4]], "load": [1, 5]}}
    assert oracle_check.settings_of(_check({"blades": [1, 2]}), protocol) == [{"blades": [1, 2]}]
    assert oracle_check.settings_of(_check({"blades": [[1, 2], [3, 4]]}), protocol) == [{"blades": [1, 2]}, {"blades": [3, 4]}]


def test_what_one_run_compares_inside_it_is_no_setting_of_its_own() -> None:
    protocol = {"grid": {**GRID}, "in_each_run": {"load": [1, 5]}}
    assert oracle_check.settings_of(_check({"load": [1, 5]}), protocol) == [{"load": [1, 5]}]
    assert "not a setting the study varies" in str(oracle_check.settings_problem(_check({"load": "every"}), protocol))


def test_a_check_of_a_search_is_measured_at_each_setting_the_search_compares(tmp_path: Path) -> None:
    """A search has its grid in its own block. Its checks were not read against it: the code was handed the word "every" as a
    value, seven checks of eleven stopped on it, and the study went on with none of them."""
    protocol = {"optimisation": {"grid": GRID, "fixed": {"mixer": "paddle", "load": 1}, "design_variables": [{"name": "speed", "low": 1, "high": 5}],
                                 "baseline": {"values": {"speed": 2}},
                                 "sub_studies": [{"name": "light", "vary": ["mixer"], "hold": {"load": 1}},
                                                 {"name": "heavy", "vary": ["mixer"], "hold": {"load": 5}}]}}
    check = _check({"mixer": "every", "load": [1, 5]})
    assert len(oracle_check.settings_of(check, protocol)) == 6 and oracle_check.settings_problem(check, protocol) is None
    got, _problems, judged = _measure(tmp_path, [_check({"mixer": "every", "load": [1, 5], "dt": 0.1})], protocol)
    assert got[0].get("value") == 0.25 and judged[0]["passed_by_engine"] is False
    # a setting the search does not compare has no "every": the plan is asked, and the code is never handed the word
    said = oracle_check.settings_problem(_check({"speed": "every"}), protocol)
    assert "not a setting the study varies" in str(said) and "it varies mixer, load" in str(said)
    alone = {"optimisation": {"fixed": {"mixer": "paddle"}, "design_variables": [{"name": "load", "low": 1, "high": 5}]}}
    assert "not a setting the study varies" in str(oracle_check.settings_problem(_check({"mixer": "every"}), alone))
    assert oracle_check.settings_problem(_check({"mixer": "drum"}), alone) is None
    assert order_match.settings_of(protocol, [])["mixer"] == json.dumps(GRID["mixer"])


def test_only_the_combinations_the_study_runs_are_measured() -> None:
    subs = [{"name": "mixers", "vary": ["mixer"], "hold": {"load": 1}}, {"name": "loads", "vary": ["load"], "hold": {"mixer": "drum"}}]
    protocol = {"grid": GRID, "sub_studies": subs}
    every = _check({"mixer": "every", "load": "every"})
    assert oracle_check.settings_of(every, protocol) == [
        {"mixer": "paddle", "load": 1}, {"mixer": "ribbon", "load": 1}, {"mixer": "drum", "load": 1}, {"mixer": "drum", "load": 5}]
    assert oracle_check.settings_of(_check({"mixer": "every", "load": 5}), protocol) == [{"mixer": "drum", "load": 5}]
    # A value the study does not run (a limiting case) is kept as written, at every mixer of the study.
    assert [s["mixer"] for s in oracle_check.settings_of(_check({"mixer": "every", "load": 0}), protocol)] == GRID["mixer"]
    none = _check({"mixer": ["paddle", "ribbon"], "load": 5})
    assert oracle_check.settings_of(none, protocol) == [] and "no run of the study" in str(oracle_check.settings_problem(none, protocol))
    assert oracle_check.computable([none], protocol)[0] == []


def test_the_settings_are_those_of_the_studys_own_list_whatever_its_parts() -> None:
    rng = random.Random(3)
    for _ in range(200):
        grid = {a: list(range(rng.randint(1, 4))) for a in "abcd"}
        subs = [{"name": str(i), "vary": rng.sample("abcd", rng.randint(1, 3)), "hold": {}} for i in range(rng.randint(0, 3))]
        for sub in subs:
            sub["hold"] = {a: rng.choice(v) for a, v in grid.items() if a not in sub["vary"] and rng.random() < 0.5}
        protocol = {"grid": grid, **({"sub_studies": subs} if subs else {})}
        varied = [a for a, v in grid.items() if len(v) > 1]
        several = [a for a in varied if rng.random() < 0.6]
        fixed = {a: rng.choice(grid[a]) for a in varied if a not in several and rng.random() < 0.5}
        case = {**fixed, **{a: "every" for a in several}}
        if not several:
            continue
        cells = [c for c in search.grid_cells(search.study_grid(protocol)) if all(c[a] == v for a, v in fixed.items())]
        want = {tuple(c[a] for a in several) for c in cells}
        got = [tuple(s[a] for a in several) for s in oracle_check.settings_of(_check(case), protocol)]
        assert len(got) == len(set(got)) and set(got) == want


def test_every_on_something_the_study_does_not_vary_is_the_plans_to_fix() -> None:
    for case in ({"stirrers": "every"}, {"dt": "every"}):
        check = _check(case)
        assert "is not a setting the study varies between its runs" in str(oracle_check.settings_problem(check, PROTOCOL))
        kept, left = oracle_check.computable([check, _check({"load": 1}, name="other")], PROTOCOL)
        assert [o["name"] for o in kept] == ["other"] and "at which settings" in left["no mass is lost"]
        asked = oracle_forms.enforce({**PROTOCOL, "oracles": [check]}).requests
        assert len(asked) == 1 and "FI cannot tell at which settings" in asked[0]


def test_settings_named_in_words_are_asked_about_and_nothing_else_is() -> None:
    def asked(case: dict[str, Any]) -> list[str]:
        return oracle_forms.enforce({**PROTOCOL, "oracles": [_check(case)]}).requests

    for case in ({"combinations": "all 6 (each mixer at both loads)"}, {"mixer": "paddle to drum"}, {"mixer": "all"},
                 {"which": "paddle, ribbon", "load": 1}):
        assert len(asked(case)) == 1 and "must hold at several settings" in asked(case)[0], case
    for case in ({"mixer": "drum"}, {"mixer": "every"}, {"start": "a level surface at rest"}, {"mixer": "tall drum"},
                 {"mixer": "every", "load": 1, "walls": "both rough"}, {"load": 1}):
        assert not asked(case), case
    assert not oracle_forms.enforce({**PROTOCOL, "oracles": [_check({"mixer": "all"})]}, fi_runs=False).requests


def test_a_formula_that_names_a_setting_of_several_values_goes_back_to_the_plan() -> None:
    check = _check({"load": "every"}, kind="special_case", expected=2, expected_formula="2 * load")
    found = oracle_forms.formula_findings({**PROTOCOL, "oracles": [check]})
    assert found[0]["state"] == "unusable" and "one check for each value" in oracle_forms.formula_request(found)


def _delivered(tmp_path: Path, check: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    code = tmp_path / "quest" / "code"
    (code / "tests").mkdir(parents=True, exist_ok=True)
    (code / "simulate.py").write_text(SIMULATION, encoding="utf-8")
    protocol = {**PROTOCOL, "oracles": [check]}
    (code / "tests" / "test_oracles.py").write_text(str(code_layout.oracle_tests(protocol)), encoding="utf-8")
    code_layout.write_check_values(code, protocol)
    return subprocess.run([sys.executable, str(code / "tests" / "test_oracles.py")], capture_output=True, text=True, timeout=120)


def test_the_test_file_fi_writes_agrees_with_fi(tmp_path: Path) -> None:
    case = {"mixer": "every", "load": "every", "dt": 0.1}
    bad = _delivered(tmp_path / "a", _check(case))
    assert bad.returncode == 1 and "'mixer': 'drum', 'load': 5" in bad.stdout
    good = _delivered(tmp_path / "b", _check({**case, "mixer": ["paddle", "ribbon"]}))
    assert good.returncode == 0, good.stdout + good.stderr


def test_the_other_readers_of_a_case_take_its_settings() -> None:
    check = _check({"mixer": "every"}, kind="special_case")
    assert degenerate_results._runs_on_fixed_inputs(check, PROTOCOL) is False  # each is a setting of the study
    assert degenerate_results._runs_on_fixed_inputs(_check({"mixer": "every", "load": 9}), PROTOCOL) is True
    cells = improve_speed.sample_cells(GRID, [check], PROTOCOL)
    assert all(c["mixer"] in GRID["mixer"] for c in cells) and {"dt": 0.1, "mixer": "ribbon"} in cells
    added = oracle_review._add_item({"name": "new", "case": {"mixer": ["paddle", "drum"], "nested": [[1]]}, "measure": "lost"}, set())
    assert added is not None and added["case"] == {"mixer": ["paddle", "drum"]}


def test_a_reference_is_compared_at_every_setting_of_the_check() -> None:
    def state(formula: str) -> str:
        metric = {"id": "lost", "reference": {"value": "lost_reference", "formula": formula, "source": "derivation"}}
        return reference_values.cross_check({**PROTOCOL, "oracles": [_check({"load": "every"})]}, metric)["state"]

    assert state("0 * load") == "agrees"
    assert state("load - 1") == "disagrees"  # right at the first load, wrong at the second


def test_a_person_reads_how_many_settings_and_which_was_farthest(tmp_path: Path) -> None:
    check = _check({"mixer": "every", "load": "every"})
    _got, _problems, judged = _measure(tmp_path, [check])
    entry = accepted_checks.offer([f"the oracle {check['name']!r} failed"], [check], judged)[0][0]
    assert "the farthest of 6 settings, at mixer=drum, load=5" in entry["mc_words"]
    root = tmp_path / "quest"
    (root / "needs").mkdir()
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(
        {"status": "ok", "attempts": [{"judged": judged, "checks": _got}]}), encoding="utf-8")
    assert "(the farthest of 6 settings, at mixer=drum, load=5)" in " ".join(paper_facts.checks_sentences(root))


def test_a_check_measured_on_the_codes_own_values_says_so(tmp_path: Path) -> None:
    """A stored plan whose case names the settings in words is measured on one setting, as before: the note to the analysis and
    the paper say which settings the code took from itself (FI's record of the run, not a reading of the words)."""
    check = _check({"combinations": "all 6 (each mixer at both loads)", "dt": 0.1})
    got, _problems, judged = _measure(tmp_path, [check])
    assert judged[0]["passed_by_engine"] is True
    said = "measured at one setting only: the code used no 'combinations' of the check's case"
    assert said in oracle_check.analysis_note(judged) and "'load', 'mixer', which the study varies" in oracle_check.analysis_note(judged)
    root = tmp_path / "quest"
    (root / "needs").mkdir()
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(
        {"status": "ok", "attempts": [{"judged": judged, "checks": got}]}), encoding="utf-8")
    assert said in " ".join(paper_facts.checks_sentences(root))


def test_the_question_about_the_ordered_checks_shows_the_values_the_study_runs() -> None:
    known = order_match.settings_of({**PROTOCOL, "constants": {"depth": 3}}, [])
    text = order_match.prompt(string.Template("$settings"), PROTOCOL, [], [], known)
    assert text == 'depth; dt; load (the study runs [1, 5]); mixer (the study runs ["paddle", "ribbon", "drum"])'


def test_the_plan_and_the_writers_of_the_code_are_told() -> None:
    assert '"every"' in engine_base._PLAN_DIRECTIVE and "never in words" in engine_base._PLAN_DIRECTIVE
    # A real plan added the settings of its checks to the study's own grid, which then ran them all.
    assert "never add a parameter or a value to it for the sake of a check" in engine_base._PLAN_DIRECTIVE
    assert "one call for each value" in oracle_check.CHECK_READS_RULE


def test_a_setting_that_another_check_names_among_several_is_not_a_hidden_one() -> None:
    whole = _check({"load": [1, 5]}, name="at both loads")
    protocol = {"grid": {"load": [1, 5]}, "oracles": [whole, _check({"load": 1})]}
    got, why = hidden_check.derive(protocol["oracles"][1], protocol, random.Random(0))
    assert got is None, (got, why)  # load 5 is where the first check runs: no setting is left that no check has shown


@pytest.mark.parametrize("grid, first, second", [
    ({"load": [1, 5], "mass": [1, 2]}, {"load": [1, 5], "mass": 2}, {"load": "every", "mass": 1}),  # moved, it is a list too
    ({"load": [1, 5], "mass": [7]}, {"load": [1, 5], "mass": 7}, {"load": 1}),  # a setting of one value, left out
])
def test_a_hidden_setting_is_compared_by_the_runs_it_makes_not_by_how_a_case_is_written(grid: Any, first: Any, second: Any) -> None:
    protocol = {"grid": grid, "oracles": [_check(first, name="first"), _check(second)]}
    got, why = hidden_check.derive(protocol["oracles"][1], protocol, random.Random(0))
    assert got is None, (got, why)
    # Known positive: without the first check the same setting is new.
    assert hidden_check.derive(protocol["oracles"][1], {"grid": grid, "oracles": protocol["oracles"][1:]}, random.Random(0))[0]


def test_values_that_are_objects_are_listed_like_any_other() -> None:
    fine, coarse = {"steps": 100}, {"steps": 10}
    protocol = {"grid": {"solver": [coarse, fine]}}
    assert oracle_check.settings_of(_check({"solver": [coarse, fine]}), protocol) == [{"solver": coarse}, {"solver": fine}]
    finer = {"steps": 1000}  # one the study does not run
    assert oracle_check.settings_of(_check({"solver": [coarse, finer]}), protocol) == [{"solver": coarse}, {"solver": finer}]
