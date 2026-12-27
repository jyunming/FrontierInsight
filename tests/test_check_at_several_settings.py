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
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from core import accepted_checks, code_layout, degenerate_results, improve_speed, oracle_check, oracle_forms, oracle_review
from core import paper_facts, reference_values, trial_runner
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
    assert oracle_check.measured_case(check, judged[0]) == {"mixer": "drum", "load": 5}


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
    _got, problems, judged = _measure(tmp_path, [_check({"mixer": "every"})], protocol, timeout_s=8)
    assert judged[0]["passed_by_engine"] is None
    assert any("ran out of time" in p for p in problems)  # what the gate reads to run the checks once more with twice the time


def test_a_code_that_never_reads_the_setting_was_measured_at_one_setting_only(tmp_path: Path) -> None:
    code = 'def run_cell(cell):\n    return {"lost": 0.0, "dt_used": cell["dt"]}\n'
    check = _check({"mixer": "every"})
    _got, problems, judged = _measure(tmp_path, [check], code=code)
    assert judged[0]["passed_by_engine"] is None
    assert any("not measured at its 3 settings" in p and "'mixer'" in p for p in problems)


def test_a_random_simulation_is_judged_at_every_setting_on_its_trials(tmp_path: Path) -> None:
    code = ('import random\n\ndef run_trial(cell, trial_id, seed):\n    x = random.Random(seed).random()\n'
            '    return {"lost": x * (0.5 if cell["mixer"] == "drum" else 0.01)}\n')
    _got, _problems, judged = _measure(tmp_path, [_check({"mixer": "every"}, per_trial=True)], code=code, repeated=True)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["at"] == {"mixer": "drum"}
    assert judged[0]["settings"]["met"] == 2


def test_a_case_of_one_setting_is_read_as_before(tmp_path: Path) -> None:
    for case in ({"mixer": "drum", "load": 5}, {"mixer": "drum", "load": 7}, {"speeds": [1, 2]}, {"load": [1, 9]},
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


def test_a_search_is_unchanged() -> None:
    protocol = {"grid": GRID, "optimisation": {"design_variables": [{"name": "load", "low": 1, "high": 5}]}}
    check = _check({"mixer": "every", "load": [1, 5]})
    assert oracle_check.settings_of(check, protocol) == [check["case"]]
    assert oracle_check.settings_problem(check, protocol) is None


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


def test_the_plan_and_the_writers_of_the_code_are_told() -> None:
    from core import engine_base

    assert '"every"' in engine_base._PLAN_DIRECTIVE and "never in words" in engine_base._PLAN_DIRECTIVE
    # A real plan added the settings of its checks to the study's own grid, which then ran them all.
    assert "never add a parameter or a value to it for the sake of a check" in engine_base._PLAN_DIRECTIVE
    assert "one call for each value" in oracle_check.CHECK_READS_RULE
