"""A known-answer check whose case lists values of what each run compares inside it, and one whose case names an equation.

Two real faults. A check with ``{"blade": [1, 2, 3]}`` (values of a factor in ``protocol.in_each_run``) was refused as naming
"a value each run compares that the run is not given", and four of a plan's 23 checks were lost that way. And a check at the
worked example of one of the plan's equations was run without the example's inputs, so a right program took the study's own
values and missed the expected number. A made-up mill study stands in here; the simulation runs through the real trial runner
in its own process, and no model is called.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from core import code_layout, degenerate_results, equation_tests, improve, in_run, oracle_check, reference_values, trial_runner
from core.execution import SharedInterpreterExecutor

INSIDE = {"blade": [1, 2, 3], "gap": [0.0, 1.0, 3.0], "feed": ["wet", "dry"]}

# Grain in = grain ground + grain lost, for each gap; the rest of the numbers are one per run.
SIMULATION = '''
import random

def run_trial(cell, trial_id, seed):
    gaps, blades = cell["gap"], cell["blade"]
    wrong = WRONG
    put_in = {"gap=%s" % g: 100.0 + g for g in gaps}
    lost = {"gap=%s" % g: 2.0 * g for g in gaps}
    ground = {"gap=%s" % g: 100.0 - g + (5.0 if g == wrong else 0.0) for g in gaps}
    noise = random.Random(seed).gauss(0.0, 0.01)
    return {"put_in": put_in, "lost": lost, "ground": ground, "n_gaps": float(len(gaps)), "n_blades": float(len(blades)),
            "wear": {"blade=%s" % b: 0.5 + noise + (0.2 if b == wrong else 0.0) for b in blades},
            "worst_wear": 0.01 * len(blades), "first_blade": float(blades[0])}
'''
BALANCE = "abs(put_in - lost - ground) / put_in"


def _check(case: Any, measure: str, expected: float, tolerance: float = 1e-9, **more: Any) -> dict[str, Any]:
    return {"name": "mill", "kind": "special_case", "check": "made up", "expected": expected, "tolerance": tolerance,
            "tolerance_mode": "absolute", "case": case, "measure": measure, "reference": "derivation: made up = made up",
            "per_trial": True, **more}


def _root(tmp_path: Path, code: str) -> Path:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True, exist_ok=True)
    (root / "code" / "simulate.py").write_text(code, encoding="utf-8")
    return root


def _measure(tmp_path: Path, checks: list[dict[str, Any]], *, wrong: Any = None, code: str = SIMULATION, inside: Any = INSIDE,
             protocol: Any = None, **kw: Any) -> tuple[list[dict[str, Any]], list[str]]:
    root = _root(tmp_path, code.replace("WRONG", repr(wrong)))
    protocol = {**(protocol or {}), "in_each_run": inside} if inside else protocol
    got, problems, _ = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", checks,
        timeout_s=kw.pop("timeout_s", 120), in_each_run=inside, most_trials=kw.pop("most_trials", 4), protocol=protocol, **kw))
    return oracle_check.judged(checks, {"checks": got, "engine_measured": True}), problems


# --- a list of values of what each run compares --------------------------------------------------------------------------

def test_a_check_that_lists_values_holds_at_every_one(tmp_path: Path) -> None:
    judged, problems = _measure(tmp_path, [_check({"gap": [0.0, 1.0, 3.0]}, BALANCE, 0.0)])
    assert problems == [] and judged[0]["passed_by_engine"] is True and judged[0]["value"] == 0.0
    assert judged[0]["settings"]["count"] == judged[0]["settings"]["met"] == 3


@pytest.mark.parametrize("wrong", [0.0, 1.0, 3.0])
def test_a_program_wrong_at_one_of_the_values_only_still_fails(tmp_path: Path, wrong: float) -> None:
    check = _check({"gap": [0.0, 1.0, 3.0]}, BALANCE, 0.0)
    judged, _problems = _measure(tmp_path, [check], wrong=wrong)
    assert judged[0]["passed_by_engine"] is False and judged[0]["value"] == pytest.approx(5.0 / (100.0 + wrong))
    assert judged[0]["settings"] == {"count": 3, "measured": 3, "met": 2, "at": {"gap": wrong}}
    assert f"the farthest of 3 settings, at gap={wrong}" in oracle_check.how_measured(judged[0])


def test_a_list_of_one_value_reads_as_that_value(tmp_path: Path) -> None:
    checks = [_check({"gap": 1.0, "blade": 2}, "ground", 99.0, name="one"), _check({"gap": [1.0], "blade": [2]}, "ground", 99.0, name="list"),
              _check({"gap": [1.0], "blade": [2]}, "first_blade", 2.0, name="plain")]
    judged, problems = _measure(tmp_path, checks)
    assert problems == [] and [j["passed_by_engine"] for j in judged] == [True] * 3
    assert all("settings" not in j for j in judged)


def test_a_number_the_run_gives_once_is_read_as_it_is_on_exactly_the_listed_values(tmp_path: Path) -> None:
    checks = [_check({"blade": [3, 1]}, "worst_wear", 0.02, name="whole"), _check({"blade": [3, 1]}, "n_blades", 2.0, name="count"),
              _check({"blade": [3, 1]}, "n_gaps", 3.0, name="left out")]
    judged, problems = _measure(tmp_path, checks)
    assert problems == [] and [j["passed_by_engine"] for j in judged] == [True] * 3, judged
    assert all("settings" not in j for j in judged)


def test_a_choice_the_study_does_not_have_is_refused_and_a_number_is_added(tmp_path: Path) -> None:
    checks = [_check({"feed": ["wet", "frozen"]}, "n_gaps", 3.0, name="unknown"), _check({"gap": []}, "n_gaps", 0.0, name="none"),
              _check({"gap": [0.0, 0.5]}, "ground - put_in + 2 * gap", 0.0, name="added")]
    judged, problems = _measure(tmp_path, checks)
    assert [j["value"] is None for j in judged] == [True, True, False] and judged[2]["passed_by_engine"] is True
    assert len(problems) == 2 and all("that the run is not given" in p for p in problems)
    assert judged[2]["settings"]["count"] == 2                      # and the formula's `gap` is each value in turn


def test_two_lists_are_read_at_every_combination(tmp_path: Path) -> None:
    code = ('def run_trial(cell, trial_id, seed):\n    return {"y": {"blade=%s,gap=%s" % (b, g): b * g + (g == 3.0 and b == WRONG)\n'
            '            for b in cell["blade"] for g in cell["gap"]}}\n')
    check = _check({"blade": [1, 2], "gap": [1.0, 3.0]}, "y - blade * gap", 0.0)
    inside = {k: INSIDE[k] for k in ("blade", "gap")}
    judged, problems = _measure(tmp_path / "a", [check], code=code, inside=inside)
    assert judged[0]["passed_by_engine"] is True and judged[0]["settings"]["count"] == 4, problems
    judged, _problems = _measure(tmp_path / "b", [check], code=code, inside=inside, wrong=2)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["at"] == {"blade": 2, "gap": 3.0}


def test_a_measure_over_all_the_values_of_a_run_is_one_number(tmp_path: Path) -> None:
    checks = [_check({"gap": [1.0, 3.0]}, "sum(put_in)", 204.0, name="sum"), _check({"gap": [1.0, 3.0]}, "max(lost)", 6.0, name="max")]
    judged, problems = _measure(tmp_path, checks)
    assert problems == [] and [j["passed_by_engine"] for j in judged] == [True, True]
    assert all("settings" not in j for j in judged)


def test_a_mean_over_the_trials_is_judged_at_each_value(tmp_path: Path) -> None:
    check = _check({"blade": [1, 2, 3]}, "wear", 0.5, 0.05, per_trial=False)
    judged, problems = _measure(tmp_path / "a", [check], most_trials=40)
    assert judged[0]["passed_by_engine"] is True and judged[0]["settings"]["met"] == 3, problems
    judged, _problems = _measure(tmp_path / "b", [check], most_trials=40, wrong=3)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["at"] == {"blade": 3}
    assert judged[0]["value"] == pytest.approx(0.7, abs=0.02)


@pytest.mark.parametrize("per_trial, most", [(True, 4), (False, 12)])
def test_the_values_of_one_check_share_one_run(tmp_path: Path, monkeypatch: Any, per_trial: bool, most: int) -> None:
    given: list[tuple[Any, list[int]]] = []
    real = trial_runner._run_batch

    async def counted(*args: Any, **kw: Any) -> Any:
        given.append((kw["cell"], [t["trial"] for t in kw["trials"]]))
        return await real(*args, **kw)

    monkeypatch.setattr(trial_runner, "_run_batch", counted)
    judged, problems = _measure(tmp_path, [_check({"gap": [0.0, 3.0], "size": 4}, BALANCE, 0.0, per_trial=per_trial)], most_trials=most)
    assert problems == [] and judged[0]["settings"]["met"] == 2
    trials = [t for _cell, ts in given for t in ts]
    assert len(trials) == len(set(trials)) and all(cell == {"size": 4, **INSIDE, "gap": [0.0, 3.0]} for cell, _ts in given)


def test_two_checks_that_share_the_trials_of_one_run_are_each_read_at_every_value(tmp_path: Path) -> None:
    """The second check lists the same values in another order, so it runs nothing and reads the first one's trials."""
    checks = [_check({"gap": [1.0, 3.0]}, BALANCE, 0.0, name="one"), _check({"gap": [3.0, 1.0]}, BALANCE, 0.0, name="other order"),
              _check({"gap": [1.0, 3.0, 3.0]}, BALANCE, 0.0, name="twice")]
    for wrong in (1.0, 3.0):
        judged, _problems = _measure(tmp_path / str(wrong), checks, wrong=wrong)
        assert [j["passed_by_engine"] for j in judged] == [False] * 3 and {j["settings"]["at"]["gap"] for j in judged} == {wrong}


def test_numbers_per_value_may_be_returned_as_a_plain_list(tmp_path: Path) -> None:
    code = "def run_trial(cell, trial_id, seed):\n    return {'y': [float(b == WRONG) for b in cell['blade']]}\n"
    judged, _problems = _measure(tmp_path, [_check({"blade": [1, 2]}, "y", 0.0)], code=code, inside={"blade": INSIDE["blade"]}, wrong=2)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["at"] == {"blade": 2}


def test_a_study_with_no_random_part_is_called_once(tmp_path: Path, monkeypatch: Any) -> None:
    calls: list[Any] = []
    real = trial_runner._run_batch

    async def counted(*args: Any, **kw: Any) -> Any:
        calls.append(kw["cell"])
        return await real(*args, **kw)

    monkeypatch.setattr(trial_runner, "_run_batch", counted)
    code = 'def run_cell(cell):\n    return {"y": {str(g): g * g + (g == WRONG) for g in cell["gap"]}}\n'
    check = _check({"gap": [1.0, 3.0]}, "y - gap**2", 0.0)
    judged, problems = _measure(tmp_path / "a", [check], code=code, inside={"gap": INSIDE["gap"]})
    assert problems == [] and judged[0]["settings"]["met"] == 2 and calls == [{"gap": [1.0, 3.0]}]
    judged, _problems = _measure(tmp_path / "b", [check], code=code, inside={"gap": INSIDE["gap"]}, wrong=1.0)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["at"] == {"gap": 1.0}


def test_a_code_that_names_the_values_itself_is_asked_as_the_study_asks_it(tmp_path: Path) -> None:
    code = 'def run_trial(cell, trial_id, seed):\n    return {"y": {"1": 0.0, "2": 0.0, "3": 0.0 if WRONG != 3 else 1.0}, "n": 3.0}\n'
    check = _check({"blade": [2, 3]}, "y", 0.0)
    inside = {"blade": INSIDE["blade"]}
    judged, problems = _measure(tmp_path / "a", [check], code=code, inside=inside)
    assert problems == [] and judged[0]["settings"]["met"] == 2
    judged, _problems = _measure(tmp_path / "b", [check], code=code, inside=inside, wrong=3)
    assert judged[0]["passed_by_engine"] is False and judged[0]["settings"]["at"] == {"blade": 3}
    # One number of a run that was given more values than the case lists belongs to no list of the case.
    judged, problems = _measure(tmp_path / "c", [_check({"blade": [2, 3]}, "y + n", 3.0)], code=code, inside=inside)
    assert judged[0]["value"] is None and "FI cannot tell which value it belongs to" in problems[0]


def test_a_value_the_run_has_no_number_for_leaves_the_check_without_one(tmp_path: Path) -> None:
    code = 'def run_trial(cell, trial_id, seed):\n    return {"y": {str(b): None if b == 2 else 0.0 for b in cell["blade"]}}\n'
    judged, _problems = _measure(tmp_path, [_check({"blade": [1, 2]}, "y", 0.0)], code=code, inside={"blade": INSIDE["blade"]})
    assert judged[0]["value"] is None and judged[0]["settings"]["measured"] == 1


def test_a_list_goes_with_a_setting_the_study_varies(tmp_path: Path) -> None:
    """A check at several settings of the grid, each of whose runs is read at several values: one check, the worst of all."""
    code = 'def run_trial(cell, trial_id, seed):\n    return {"y": {str(b): float(cell["speed"] == 9 and b == 2) for b in cell["blade"]}}\n'
    judged, _problems = _measure(tmp_path, [_check({"speed": "every", "blade": [1, 2]}, "y", 0.0)], code=code,
                                 inside={"blade": INSIDE["blade"]}, protocol={"grid": {"speed": [5, 9]}})
    assert judged[0]["passed_by_engine"] is False
    assert judged[0]["settings"] == {"count": 2, "measured": 2, "met": 1, "at": {"speed": 9, "blade": 2}}


def test_no_time_left_starts_no_run_for_the_next_value(tmp_path: Path) -> None:
    """The second value is read from the trials the first one ran, whatever the time left: all of them, and no new one."""
    store: dict[str, Any] = {}
    kw: dict[str, Any] = dict(cell={"gap": [0.0, 3.0]}, timeout_s=60, in_each_run=INSIDE, store=store)
    root, run = _root(tmp_path, SIMULATION.replace("WRONG", "None")), SharedInterpreterExecutor(python_version="3.11")
    first = asyncio.run(trial_runner.run_case_trials(run, sys.executable, root, "code/simulate.py", trials=[0, 1], budget_s=30.0,
                                                     at={"gap": 0.0}, **kw))
    then = asyncio.run(trial_runner.run_case_trials(run, sys.executable, root, "code/simulate.py", trials=[0, 1, 2, 3], budget_s=0.0,
                                                    at={"gap": 3.0}, **kw))
    assert [r["lost"] for r in first[0]] == [0.0, 0.0] and [r["lost"] for r in then[0]] == [6.0, 6.0] and then[3] == 2


def test_the_look_at_a_failing_check_runs_the_same_case_and_reads_the_same_value() -> None:
    protocol = {"in_each_run": INSIDE, "grid": {"speed": [5, 9]}}
    check = _check({"speed": "every", "gap": [1.0, 3.0]}, BALANCE, 0.0)
    record = {"settings": {"count": 2, "measured": 2, "met": 1, "at": {"speed": 9, "gap": 3.0}}}
    assert oracle_check.measured_case(check, record, protocol) == ({"speed": 9, "gap": [1.0, 3.0]}, {"gap": 3.0})


def test_every_reader_of_a_case_takes_the_listed_values_one_by_one() -> None:
    protocol = {"in_each_run": INSIDE}
    check = _check({"gap": [1.0, 3.0]}, "lost", 2.0)
    assert oracle_check.settings_of(check, protocol) == [{"gap": [1.0, 3.0]}]           # one run
    assert oracle_check.readings_of(check, protocol) == [{"gap": 1.0}, {"gap": 3.0}]     # two numbers
    assert oracle_check.readings_of({**check, "measure": "max(lost)"}, protocol) == [{"gap": [1.0, 3.0]}]
    # Both are values the study runs: the check is no case of its own inputs.
    assert not degenerate_results._runs_on_fixed_inputs(check, protocol)
    assert degenerate_results._runs_on_fixed_inputs({**check, "case": {"gap": [7.0, 8.0]}}, protocol)
    assert improve.guards(protocol, [check], [], set())[2] == {"gap": [1.0, 3.0]}


def test_the_main_runs_own_trials_are_read_at_each_listed_value() -> None:
    protocol = {"in_each_run": {"gap": INSIDE["gap"]}, "grid": {"speed": [5]}}
    rows = [{"trial": t, "status": "ok", "values": {"lost": {"gap=0.0": 0.0, "gap=1.0": 0.0, "gap=3.0": 4.0}}} for t in range(5)]
    levels = in_run.level_cells(protocol["in_each_run"])
    cells = in_run.summary_cells({"speed": 5}, "speed=5", 5, rows, levels)
    says = oracle_check._main_run_says(_check({"speed": 5, "gap": [1.0, 3.0]}, "lost", 0.0, 0.1), protocol, cells, True)
    assert says is not None and says["said"] == "fail" and says["settings"]["at"] == {"gap": 3.0} and says["settings"]["met"] == 1
    says = oracle_check._main_run_says(_check({"speed": 5, "gap": [0.0, 1.0]}, "lost", 0.0, 0.1), protocol, cells, True)
    assert says is not None and says["said"] == "pass" and says["settings"]["count"] == 2


def _delivered(root: Path, protocol: dict[str, Any]) -> tuple[list[str], str]:
    """What the test file FI writes into ``code/tests`` says of each check, run as a program."""
    text = code_layout.oracle_tests(protocol, root)
    assert text is not None
    path = root / "code" / code_layout.TEST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    folder = equation_tests.checks_dir(root / "code")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / code_layout.ORACLE_VALUES_NAME).write_text(json.dumps(code_layout.oracle_values(protocol)), encoding="utf-8")
    ran = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
    return [line for line in ran.stdout.splitlines() if line.startswith(("ok", "FAIL"))], ran.stdout + ran.stderr


def test_a_number_that_varies_over_some_of_the_listed_factors_is_read_at_each_value(tmp_path: Path) -> None:
    code = ("def run_trial(cell, trial_id, seed):\n    return {'y': {'gap=%s' % g: float(g == WRONG) for g in reversed(cell['gap'])},\n"
            "            'z': {'blade=%s, gap=%s' % (b, g): float(g == WRONG) for g in reversed(cell['gap']) for b in cell['blade']}}\n")
    checks = [_check({"blade": [1, 2], "gap": [1.0, 3.0]}, "y", 0.0, name="varies over one"),
              _check({"blade": 2, "gap": [1.0, 3.0]}, "z", 0.0, name="keyed by both")]
    inside = {k: INSIDE[k] for k in ("blade", "gap")}
    for wrong in (None, 1.0, 3.0):
        judged, problems = _measure(tmp_path / str(wrong), checks, code=code, inside=inside, wrong=wrong)
        assert [j["passed_by_engine"] for j in judged] == [wrong is None] * 2, problems
        said, output = _delivered(tmp_path / str(wrong) / "quest", {"in_each_run": inside, "oracles": checks})
        assert [s.startswith("ok") for s in said] == [wrong is None] * 2, output


def test_a_value_missing_among_named_ones_does_not_pass_in_the_delivered_file(tmp_path: Path) -> None:
    check = _check({"gap": [1.0, 3.0]}, "y", 0.0)
    for n, named in enumerate(("{'gap=1': 0.0, 'gap=9': 0.0}", "{'gap=1': 0.0}")):
        root = _root(tmp_path / str(n), f"def run_trial(cell, trial_id, seed):\n    return {{'y': {named}}}\n")
        said, output = _delivered(root, {"in_each_run": {"gap": INSIDE["gap"]}, "oracles": [check]})
        assert [s.split()[0].rstrip(":") for s in said] == ["FAIL"], output


def test_a_formula_of_a_whole_list_and_one_of_its_numbers_has_no_verdict(tmp_path: Path) -> None:
    judged, _problems = _measure(tmp_path, [_check({"gap": [1.0, 3.0]}, "max(lost) - lost", 0.0)])
    assert judged[0]["value"] is None and not judged[0].get("passed_by_engine")


def test_the_delivered_test_file_judges_each_listed_value(tmp_path: Path) -> None:
    protocol = {"in_each_run": INSIDE, "oracles": [_check({"gap": [0.0, 1.0, 3.0]}, BALANCE, 0.0), _check(
        {"blade": [3, 1]}, "n_blades", 2.0, name="count"), _check({"blade": [3, 1]}, "wear", 0.5, 0.1, name="listed numbers")]}
    for wrong, fails in ((None, set()), (3.0, {"mill", "listed numbers"})):
        root = _root(tmp_path / str(wrong), SIMULATION.replace("WRONG", repr(wrong)))
        said, output = _delivered(root, protocol)
        assert len(said) == 3 and len([s for s in said if s.startswith("FAIL")]) == len(fails), output
        assert not fails or "gap': 3.0" in output


# --- a check of one of the plan's equations at its example inputs ----------------------------------------------------------

EQUATIONS = [
    {"id": "E1", "formula": "power = torque * speed", "role": "generates", "source": "derivation",
     "example": {"inputs": {"torque": 2.0, "speed": 30.0}, "expected_formula": "60"}},
    {"id": "E2", "formula": "spread = noise * sqrt(1 + ratio^2) / length", "role": "analyses", "source": "derivation",
     "example": {"inputs": {"noise": 0.3, "ratio": 0.75, "length": 5}, "expected_formula": "0.3 * 1.25 / 5"}}]
STUDY: dict[str, Any] = {"model": {"equations": EQUATIONS}, "grid": {"speed": [5, 9]}}
# The program takes the inputs of the equation from its cell, and the study's own where the cell has none.
EQUATION_CODE = '''
import math

def run_trial(cell, trial_id, seed):
    noise, ratio, length = cell.get("noise", 0.2), cell.get("ratio", 0.5), cell.get("length", 4.0)
    return {"spread": noise * math.sqrt(1 + ratio ** 2) / length * WRONG, "asked": float(cell.get("check_of") == "E2")}
'''


def _spread(**more: Any) -> dict[str, Any]:
    return _check({"check_of": "E2"}, "spread", 0.075, 1e-4, expected_formula="0.3 * sqrt(1 + 0.75**2) / 5", **more)


def test_a_check_of_an_equation_is_run_at_the_equations_example_inputs(tmp_path: Path) -> None:
    judged, problems = _measure(tmp_path / "a", [_spread()], code=EQUATION_CODE, wrong=1.0, inside=None, protocol=STUDY)
    assert problems == [] and judged[0]["passed_by_engine"] is True and judged[0]["value"] == pytest.approx(0.075)
    judged, _problems = _measure(tmp_path / "b", [_spread()], code=EQUATION_CODE, wrong=1.1, inside=None, protocol=STUDY)
    assert judged[0]["passed_by_engine"] is False and judged[0]["value"] == pytest.approx(0.0825)


@pytest.mark.parametrize("measure, expected, more", [
    ("abs(spread - 0.075) / 0.075", 0.0, {}), ("mean(spread)", 0.075, {"per_trial": False}), ("spread", 0.075, {})])
def test_the_example_is_known_by_its_own_output_however_the_number_is_written(measure: str, expected: float, more: Any) -> None:
    got = oracle_check.settings_of(_check({"check_of": "E2"}, measure, expected, 1e-4, **more), STUDY)
    assert got == [{"check_of": "E2", "noise": 0.3, "ratio": 0.75, "length": 5}]


@pytest.mark.parametrize("case, expected, why", [
    ({"check_of": "E2"}, 0.09, "a number the example does not give: the check is made at other inputs"),
    ({"check_of": "E9"}, 0.075, "no equation of the plan"),
    ({"speed": "E2"}, 0.075, "a value of one of the study's own settings"),
    ({"check_of": "the same as E2"}, 0.075, "words that hold an id"),
    ({"noise": 0.3}, 0.075, "a case that names no equation")])
def test_no_other_check_is_given_inputs(case: dict[str, Any], expected: float, why: str) -> None:
    assert oracle_check.settings_of(_check(case, "spread", expected, 1e-4), STUDY) == [case], why


def test_what_the_case_itself_names_stands() -> None:
    got = oracle_check.settings_of(_check({"check_of": "E2", "length": 5.0, "mill": "a"}, "spread", 0.075, 1e-4), STUDY)
    assert got == [{"check_of": "E2", "noise": 0.3, "ratio": 0.75, "length": 5.0, "mill": "a"}]


def test_a_case_that_gives_an_input_another_value_is_not_made_at_the_example() -> None:
    case = {"check_of": "E2", "length": 10}
    assert oracle_check.settings_of(_check(case, "spread", 0.075, 1e-4), STUDY) == [case]


def test_an_equation_the_plan_gives_no_usable_example_for_gives_none() -> None:
    for example in (None, {"untestable": "no closed form"}, {"inputs": {"noise": "large"}, "expected_formula": "1"}):
        study = {"model": {"equations": [{**EQUATIONS[1], "example": example}]}}
        assert oracle_check.settings_of(_spread(), study) == [{"check_of": "E2"}]


def test_the_look_at_a_failing_check_of_an_equation_has_its_inputs() -> None:
    assert oracle_check.measured_case(_spread(), {}, STUDY)[0] == {"check_of": "E2", "noise": 0.3, "ratio": 0.75, "length": 5}


def test_the_code_writer_is_told_what_such_a_case_holds() -> None:
    assert "names one of the model's equations" in oracle_check.CHECK_READS_RULE


def test_a_formula_a_metric_rests_on_is_compared_at_each_listed_value() -> None:
    """The formula gives 2 at one listed value and 6 at the other: a check that expects 2 at both does not agree with it."""
    protocol = {"in_each_run": INSIDE}
    check = _check({"gap": [1.0, 3.0]}, "lost", 2.0)
    cases = oracle_check.readings_of(check, protocol)
    assert [reference_values._forms._formula_result({"expected_formula": "2 * gap", "case": c}, None)[0] for c in cases] == [2.0, 6.0]
