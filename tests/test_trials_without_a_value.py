"""A trial that ran to the end without a value of a result is not a failed trial, in a known-answer check as in the main run.

A result can exist in only some trials by its definition: the wait of a customer who had to queue has no value in a trial whose
customer was served at once. FI's record of the main run says so ("has no value in 112 of 300 trials"); the known-answer check
counted such a trial as failed, so a right simulation was "not met" or "not decided", was sent to repair, and its paper said
the result was not confirmed (two real studies whose number lay well inside the tolerance). A trial that really failed still
counts, and a result no trial has a value of is still a fault. The real records are replayed in
``D:/fi_runs/replays/2026-12-29_valueless_trials``. Nothing here calls a model.

The other readers of trials follow the same rule (:func:`core.trial_checks.kind_of`): the check at finer numerical settings, the
comparison of a function's two versions at a known value, and the known-answer tests delivered with the code. A search keeps
its own: a design has a number only when every run of it gave one.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from core import code_layout as layout, mc_error as mc, optimise_search as search, oracle_check as oc, plan, trial_runner
from core import refinement_check as rc
from core.execution import SharedInterpreterExecutor
from tests import test_second_impl_known_value as kv
from tests.test_mc_tolerance import _plain, _synth
from tests.test_rejudge_on_delivered import _oracle, _protocol, _record, _trials, _undecided, VERSION, N_GATE

#: One customer a trial: the wait of those who queue (a share of QUEUES) is about MEAN; the others have none.
QUEUE = '''
import random

def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    out = {"queued": 1.0 if rng.random() < QUEUES else 0.0}
    wait = rng.gauss(MEAN, 0.01)
    FAULT
    if out["queued"]:
        out["wait"] = wait
    else:
        NONE
    return out
'''
NO_WAIT = {"null": 'out["wait"] = None', "nan": 'out["wait"] = float("nan")', "left out": "pass",
           "null and why": 'out["wait"] = None; out["why_missing"] = {"wait": "served at once"}'}
CHECK = {"name": "mean_wait", "kind": "special_case", "expected": 2.0, "tolerance": 0.02, "case": {"n": 1},
         "measure": "mean(wait)", "reference": "derivation: the wait of a customer who queues"}


def _queue(tmp_path: Path, queues: float = 0.4, mean: float = 2.0, fault: str = "pass", none: str = "null") -> Path:
    return _synth(tmp_path, f"QUEUES = {queues}\nMEAN = {mean}\n" + QUEUE.replace("FAULT", fault).replace("NONE", NO_WAIT[none]))


@pytest.mark.parametrize("measure", ["mean(wait)", "wait", "abs(wait - 2.0) + 2.0"])
@pytest.mark.parametrize("none", sorted(NO_WAIT))
def test_a_result_some_trials_have_no_value_of_is_judged_on_the_trials_that_have_one(
        tmp_path: Path, none: str, measure: str) -> None:
    """The real case. Old code: 'failed' or 'not decided', with a repair asked for the first."""
    _c, problems, judged, found = _plain(_queue(tmp_path, none=none), [{**CHECK, "measure": measure}], timeout_s=60)
    (j,) = judged
    assert j["passed_by_engine"] is True and not found and not problems, (j, found, problems)
    record = j["mc"]
    assert record["failed_trials"] == 0 and record["verdict"] == "pass"
    assert record["trials"] >= mc.MIN_TRIALS and record["no_value"] > 0
    assert record["trials"] + record["no_value"] == record["started"]
    words = oc.how_measured(j)
    assert f"no value in {record['no_value']} of the {record['started']} trials" in words and "case failed" not in words


def test_a_wrong_result_some_trials_have_no_value_of_still_fails(tmp_path: Path) -> None:
    _c, _p, judged, found = _plain(_queue(tmp_path, mean=2.1), [CHECK], timeout_s=60)
    assert judged[0]["passed_by_engine"] is False, judged
    assert any("failed" in f for f in found) and not any("trials on its case failed" in f for f in found), found


def test_a_trial_that_fails_still_counts_as_failed_beside_those_without_a_value(tmp_path: Path) -> None:
    _c, _p, judged, found = _plain(_queue(tmp_path, fault='if trial_id == 3: raise OverflowError("blew up")'), [CHECK], timeout_s=60)
    (j,) = judged
    assert j["passed_by_engine"] is None and j["undecided"], j
    assert j["mc"]["why"] == "failed_trials" and j["mc"]["failed_trials"] == 1 and j["mc"]["no_value"] > 0
    assert any(f"1 of {j['mc']['started']} trials on its case failed" in f for f in found), found


def test_more_than_half_of_the_trials_failing_still_fails_the_check(tmp_path: Path) -> None:
    fault = 'if trial_id > 0 and rng.random() < 0.8: raise OverflowError("blew up")'
    _c, _p, judged, found = _plain(_queue(tmp_path, queues=0.9, fault=fault), [CHECK], timeout_s=60)
    assert judged[0]["passed_by_engine"] is False and judged[0]["mc"]["why"] == "failed_trials", judged
    assert any("trials on its case failed" in f for f in found), found


@pytest.mark.parametrize("per_trial", [False, True])
@pytest.mark.parametrize("measure", ["mean(wait)", "wait"])
def test_a_result_no_trial_has_a_value_of_is_a_fault(tmp_path: Path, measure: str, per_trial: bool) -> None:
    """The known positive: code that never gives the value is sent to repair, after more trials than the first batch."""
    if per_trial and measure != "wait":
        pytest.skip("a mean over the trials is no rule of one trial")
    check = {**CHECK, "measure": measure, **({"per_trial": True} if per_trial else {})}
    _c, problems, judged, found = _plain(_queue(tmp_path, queues=0.0), [check], timeout_s=20, most_trials=100)
    (j,) = judged
    assert j["passed_by_engine"] is not True and not j.get("undecided") and j["value"] is None, j
    assert j["mc"]["why"] == "no_value" and j["mc"]["started"] == 100 and j["mc"]["failed_trials"] == 0
    (said,) = oc.with_run_problems(problems, found, [check])
    assert "none of the 100 trials on its case that ran to the end gave a value" in said


def test_code_that_fails_in_every_trial_with_a_value_is_a_fault_at_once(tmp_path: Path, monkeypatch) -> None:
    first, batch = [], trial_runner._run_batch

    async def seen(*args, **kwargs):
        first.append(kwargs["trials"][0]["trial"])
        return await batch(*args, **kwargs)

    monkeypatch.setattr(trial_runner, "_run_batch", seen)
    fault = "if trial_id > 0 and out['queued']: raise OverflowError('blew up')\n    out['queued'] = 0.0"
    _c, problems, judged, _found = _plain(_queue(tmp_path, queues=0.8, fault=fault), [CHECK], timeout_s=60)
    (j,) = judged
    assert j["passed_by_engine"] is not True and not j.get("undecided"), j
    assert j["mc"]["why"] == "failed_trials" and j["mc"]["started"] >= mc.PILOT_TRIALS and j["mc"]["no_value"] > 0
    assert first and max(first) < mc.PILOT_TRIALS, "no process is started after those of the first batch"
    assert any("more trials failed, the first: OverflowError: blew up" in p for p in problems), problems


def test_a_rare_value_the_first_batch_does_not_hold_is_found_and_judged(tmp_path: Path) -> None:
    """About one trial in 50 has the value: none of the first 20 says nothing yet, and enough of them are started."""
    fault = "out['queued'] = 1.0 if trial_id >= 20 and trial_id % 50 == 7 else 0.0"
    _c, _p, judged, found = _plain(_queue(tmp_path, fault=fault), [CHECK], timeout_s=60)
    (j,) = judged
    assert j["passed_by_engine"] is True and not found, (j, found)
    assert j["mc"]["trials"] >= mc.MIN_TRIALS and j["mc"]["started"] >= 50 * (mc.MIN_TRIALS - 1)


def test_the_trials_started_are_as_many_as_give_the_values_wanted() -> None:
    assert mc.trials_to_start(40, 20, 20) == 20  # every trial has a value: as before
    assert mc.trials_to_start(40, 5, 20) == 140  # one in four has: four times the 35 missing
    assert mc.trials_to_start(20, 20, 60) == 1


def test_a_number_that_does_not_move_is_a_constant_only_on_enough_trials_that_have_it(tmp_path: Path) -> None:
    source = ("def run_trial(cell, trial_id, seed):\n"
              "    return {'wait': 2.0 if trial_id % SHARE == 1 else None}\n")
    for share, started in ((2, 20), (10, 100)):
        root = _synth(tmp_path / str(share), f"SHARE = {share}\n" + source)
        _c, _p, judged, found = _plain(root, [{**CHECK, "measure": "wait"}], timeout_s=60)
        (j,) = judged
        assert j["passed_by_engine"] is True and not found, (j, found)
        assert j["mc"]["trials"] >= mc.MIN_TRIALS and j["mc"]["started"] >= started, j["mc"]


def test_a_rule_of_every_trial_is_judged_on_the_trials_that_have_its_number(tmp_path: Path) -> None:
    rule = {**CHECK, "measure": "wait", "tolerance": 0.2, "per_trial": True}
    _c, _p, judged, found = _plain(_queue(tmp_path / "right"), [rule], timeout_s=60)
    assert judged[0]["passed_by_engine"] is True and not found, (judged, found)
    assert judged[0]["mc"]["no_value"] > 0 and "judged on" not in oc.how_measured(judged[0])
    broken = _queue(tmp_path / "broken", fault="if trial_id == 4: out['queued'], wait = 1.0, 3.0")
    _c, _p, judged, found = _plain(broken, [rule], timeout_s=60)
    assert judged[0]["passed_by_engine"] is False and judged[0]["value"] == 3.0 and found


def _some_without(trials: dict[str, Any], every: int = 3) -> dict[str, Any]:
    out = copy.deepcopy(trials)
    for cell in out["cells"]:
        hit = cell["metrics"]["hit"]
        hit["values"] = [float("nan") if i % every else v for i, v in enumerate(hit["values"])]
    return out


def test_a_check_left_open_is_decided_on_the_main_runs_trials_that_have_a_value() -> None:
    oracle = _oracle("hit_at_ten")
    new, names, _ = oc.rejudge_on_delivered(_record(_undecided(oracle)), _some_without(_trials(10, n=6000)), _protocol(oracle), VERSION)
    assert names == ["hit_at_ten"]
    (j,) = oc.last_judged(new)
    assert j["passed_by_engine"] is True and (j["mc"]["trials"], j["mc"]["no_value"], j["mc"]["failed_trials"]) == (2000, 4000, 0)
    # no more trials with a value than the check had decide nothing new
    few = _some_without(_trials(10, n=3 * N_GATE))
    assert oc.rejudge_on_delivered(_record(_undecided(oracle)), few, _protocol(oracle), VERSION) == (None, [], [])


def test_the_main_runs_trials_without_a_value_do_not_hold_back_what_the_others_say() -> None:
    protocol = _protocol(_oracle("hit_at_ten"))
    says = oc._main_run_says(protocol["oracles"][0], protocol, _some_without(_trials(10, n=6000))["cells"], True)
    assert says["said"] == "pass" and says["lost"] == 0 and says["trials"] == 2000 and says["mc"]["no_value"] == 4000
    failed = _some_without(_trials(10, n=6000))
    failed["cells"][0].update(planned=6001, failed=1)
    says = oc._main_run_says(protocol["oracles"][0], protocol, failed["cells"], True)
    assert says["said"] is None and says["lost"] == 1, "a trial that failed still leaves a pass open"


# ---- numbers that are there but say nothing are no missing values -----------------------------------------------------


@pytest.mark.parametrize("fault, measure, why", [
    ('wait = float("inf") if rng.random() < 0.2 else wait', "wait", "infinite 'wait'"),
    ('wait = float("inf") if rng.random() < 0.2 else wait', "mean(wait)", "infinite 'wait'"),
    ("wait = -1.0 if rng.random() < 0.2 else wait * wait", "sqrt(wait)", "`sqrt(wait)` gives no number"),
    ("wait = -1.0 if rng.random() < 0.2 else wait * wait", "mean(sqrt(wait))", "`sqrt(wait)` gives no number"),
])
def test_an_infinite_number_or_one_the_formula_cannot_take_is_never_left_out_of_a_pass(
        tmp_path: Path, fault: str, measure: str, why: str) -> None:
    """A simulation that blows up in some trials: the mean of the others is right, and is not the case's mean."""
    _c, _p, judged, found = _plain(_queue(tmp_path, queues=0.7, fault=fault), [{**CHECK, "measure": measure}], timeout_s=60)
    (j,) = judged
    assert j["passed_by_engine"] is None and j["undecided"] and j["mc"]["why"] == "failed_trials", j
    assert j["mc"]["failed_trials"] > 0 and j["mc"]["no_value"] > 0 and why in j["mc"]["failed_example"]
    assert j["mc"]["trials"] + j["mc"]["no_value"] + j["mc"]["failed_trials"] == j["mc"]["started"]


@pytest.mark.parametrize("measure, means", [("mean(queued) * mean(wait)", ()), ("queued * wait", ("queued", "wait"))])
@pytest.mark.parametrize("expected, met", [(0.8, True), (2.0, False)])
def test_each_mean_of_a_measure_is_over_the_trials_that_have_that_result(
        tmp_path: Path, measure: str, means: tuple[str, ...], expected: float, met: bool) -> None:
    """The mean time queued per customer, 0.4 times 2.0. Over the queueing customers alone ``mean(queued)`` is 1, so the
    right number was "not met" and a wrong one of 2.0 was met."""
    check = {**CHECK, "measure": measure, "expected": expected, "tolerance": 0.2}
    (measured,), _p, judged, found = _plain(_queue(tmp_path), [check], timeout_s=60, mean_names=frozenset(means))
    (j,) = judged
    assert j["passed_by_engine"] is met and bool(found) is not met, (j, found)
    assert abs(j["value"] - 0.8) < 0.3 and abs(measured["returned"]["queued"] - 0.4) < 0.15, j


def test_the_error_of_a_formula_of_means_is_the_same_whichever_trials_are_joined() -> None:
    """Two names every trial has keep their covariance; two names of different trials have none to keep."""
    both = [{"a": float(i % 5), "b": float(i % 5) + 0.1 * (i % 2)} for i in range(40)]
    d = [r["a"] - r["b"] for r in both]
    spread = (sum((x - sum(d) / 40) ** 2 for x in d) / 39 / 40) ** 0.5
    assert mc.summarise(both, "a - b")["se"] == pytest.approx(spread, rel=1e-4)
    apart = [{"a": r["a"]} if i % 2 else {"b": r["b"]} for i, r in enumerate(both)]
    got = mc.summarise(apart, "a - b")
    assert got["trials"] == 20 and got["se"] > 5 * spread
    assert mc.pooled_summary(apart, "mean(a) - mean(b)")["se"] == pytest.approx(got["se"], rel=0.15)


def test_the_error_of_a_formula_of_means_takes_each_spread_over_its_own_trials() -> None:
    """10 trials have ``a`` and 1000 others ``b``: the variance of each mean is its own trials' alone. The smaller count was
    used for both, so the error came out too large and a right check could stay undecided."""
    xs, ys = [float(i % 2) for i in range(10)], [10.0 * (i % 2) for i in range(1000)]

    def of_mean(v: list[float]) -> float:
        m = sum(v) / len(v)
        return sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)

    got = mc.summarise([{"a": x} for x in xs] + [{"b": y} for y in ys], "a - b")
    assert got["se"] == pytest.approx((of_mean(xs) + of_mean(ys)) ** 0.5, rel=1e-6)


def test_a_spread_of_a_result_one_trial_of_the_first_batch_has_is_judged_on_more_trials(tmp_path: Path) -> None:
    fault = "out['queued'] = 1.0 if trial_id % 19 == 5 else 0.0"
    check = {**CHECK, "measure": "sd(wait)", "expected": 0.01, "tolerance": 0.006}
    _c, _p, judged, found = _plain(_queue(tmp_path, fault=fault), [check], timeout_s=60)
    assert judged[0]["passed_by_engine"] is True and not found, (judged, found)
    assert judged[0]["mc"]["trials"] >= mc.SD_MIN_TRIALS


def test_a_rule_whose_number_only_the_first_trial_has_is_judged_on_it(tmp_path: Path) -> None:
    """A real study makes its slow comparison of two methods in one trial of 300: that is the rule's number, said as such."""
    rule = {**CHECK, "measure": "wait", "tolerance": 0.2, "per_trial": True}
    for mean, met in ((2.0, True), (3.0, False)):
        fault = "out['queued'] = 1.0 if trial_id == 0 else 0.0"
        _c, _p, judged, _found = _plain(_queue(tmp_path / str(met), mean=mean, fault=fault), [rule], timeout_s=60)
        assert judged[0]["passed_by_engine"] is met, judged
        assert "the worst of 1 trial; it has no value in 199 of the 200 trials" in oc.how_measured(judged[0]) or not met


@pytest.mark.parametrize("per_trial", [False, True])
def test_a_trial_that_fails_first_in_a_later_batch_is_a_failed_trial(tmp_path: Path, per_trial: bool) -> None:
    """Trial 20 opens the second batch. It was dropped with its whole batch, as if the time had run out."""
    check = {**CHECK, "measure": "wait", "tolerance": 0.2 if per_trial else 0.004, "per_trial": per_trial}
    fault = 'if trial_id == 20: raise OverflowError("blew up")'
    _c, _p, judged, _found = _plain(_queue(tmp_path, queues=1.0, fault=fault), [check], timeout_s=60)
    (j,) = judged
    assert j["passed_by_engine"] is None and j["mc"]["why"] == "failed_trials", j
    assert j["mc"]["failed_trials"] == 1 and "blew up" in j["mc"]["failed_example"] and j["mc"]["trials"] > 20


def test_the_main_run_counts_an_infinite_number_as_a_failed_trial_and_joins_no_means() -> None:
    oracle = _oracle("hit_at_ten")
    trials = _some_without(_trials(10, n=6000))
    trials["cells"][0]["metrics"]["hit"]["values"][0] = float("inf")
    says = oc._main_run_says(oracle, _protocol(oracle), trials["cells"], True)
    assert says["said"] is None and says["lost"] == 1 and says["mc"]["no_value"] == 4000 and says["mc"]["trials"] == 1999
    assert oc.rejudge_on_delivered(_record(_undecided(oracle)), trials, _protocol(oracle), VERSION) == (None, [], [])
    # gain has a value in every trial, hit in one of three: its mean is still the one of all the trials
    trials = _trials(10, n=6000)
    gain = trials["cells"][0]["metrics"]["gain"]
    gain["values"] = [0.0 if i % 3 else 0.6 + 0.01 * (i % 2) for i in range(6000)]
    both = {**oracle, "measure": "mean(gain) * mean(hit)", "expected": 0.1, "tolerance": 0.03}
    says = oc._main_run_says(both, _protocol(both), _some_without(trials)["cells"], True)
    assert says["said"] == "pass" and says["trials"] == 2000 and says["mc"]["no_value"] == 4000, says


# ---- the check at finer numerical settings: the same trials at every level, on those that have a value -----------------

FINER: dict[str, Any] = {"grid": {"n": [1.0, 2.0, 3.0]}, "numerical_settings": {"step": {"search": 0.1, "check": [0.05, 0.025]}}}
#: One customer in four has a wait, by the trial's own seed; the wait carries an error of STEP_ERROR times the step.
FINER_SIM = '''
import random

def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    step, queued = cell["step"], rng.random() < 0.25
    wait = 10.0 * cell["n"] + rng.gauss(0, 0.5) + STEP_ERROR * step
    FAULT
    return {"wait": wait if queued else None}
'''


async def _finer(tmp_path: Path, fault: str = "pass", error: float = 0.01, had: int = 15, ran: int = 60) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(f"STEP_ERROR = {error}\n" + FINER_SIM.replace("FAULT", fault), encoding="utf-8")
    (root / "raw").mkdir()
    nan = float("nan")
    cells = [{"cell": {"n": n, "step": 0.1}, "ok": ran, "failed": 0,
              "metrics": {"wait": {"values": [10.0 * n] * had + [nan] * (ran - had)}}} for n in FINER["grid"]["n"]]
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    protocol, why = plan.normalize_protocol(copy.deepcopy(FINER))
    assert why is None, why
    record = await rc.run(SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, protocol, deterministic=False,
                          timeout_s=300, env=None, thresholds=None, in_each_run=None, names={"wait"})
    rc.write(root, record)
    return root, record


@pytest.mark.asyncio
async def test_a_finer_step_is_judged_on_the_trials_that_have_a_value(tmp_path: Path) -> None:
    """The real case: one trial in four has the result, so four trials hold one of it or none. Old code: "lost"."""
    root, record = await _finer(tmp_path)
    step = record["settings"]["step"]
    assert record["status"] == "converged" and step["verdict"] == "converged", record
    assert 4 < step["most_trials"] <= 60
    for r in step["results"]:
        assert 2 <= r["trials"] < r["trials_run"] and r["trials"] + r["no_value"] == r["trials_run"], r
    protocol = plan.normalize_protocol(copy.deepcopy(FINER))[0]
    assert "in the others it has none (not failed trials): wait at" in rc.lines(record)[0]
    said = rc._run_sentence(root, protocol)
    assert "with the same 4 to " in said and "Only some of the trials have a value of `wait`" in said, said


@pytest.mark.asyncio
@pytest.mark.parametrize("fault, error, status, words", [
    ("pass", 40.0, "not_converged", ""),  # a real difference between the steps, in the trials that have the wait
    ("queued = False", 0.01, "lost", "has no number at any level"),
    ("wait = float('inf') if seed % 2 else wait", 0.01, "lost", "a trial gave an infinite number"),
    ("queued = queued and (step > 0.06 or seed % 2 == 0)", 0.01, "lost", "at one level and none at another"),
])
async def test_a_finer_step_that_changes_a_result_some_trials_have_is_still_found(
        tmp_path: Path, fault: str, error: float, status: str, words: str) -> None:
    _root, record = await _finer(tmp_path, fault, error)
    assert record["status"] == "gaps" and record["settings"]["step"]["verdict"] == "not_converged", record
    assert any(r["status"] == status for r in record["settings"]["step"]["results"])
    assert words in rc.lines(record)[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("trial", [2, 7])
async def test_a_trial_that_crashes_at_a_finer_step_is_no_trial_without_a_value(tmp_path: Path, trial: int) -> None:
    """In the first trials, and in the further ones a result some trials have needs."""
    _root, record = await _finer(tmp_path, f'if trial_id == {trial}: raise OverflowError("blew up")')
    step = record["settings"]["step"]
    assert step["verdict"] == "not_run" and step["not_run"] == 3 and "blew up" in step["could_not_run"][0], step


def _levels(*rows: list[float | None]) -> list[list[dict[str, Any]]]:
    return [[{"wait": v} for v in row] for row in rows]


def test_the_share_of_trials_with_a_value_is_part_of_what_must_agree_between_steps() -> None:
    """Which trials have a value can change with the step: then the trials left out are not the same at each level."""
    setting = {"levels": [0.1, 0.05], "ratios": [2.0], "tolerance": 0.05}
    values = [10.0 + 0.01 * i for i in range(40)]
    for moved, status in ((1, "converged"), (4, "lost")):
        finer = [None if t < moved else v + 0.001 for t, v in enumerate(values)]
        (r,) = rc.judge_trials(setting, {"n=1": _levels([*values, None, None], [*finer, None, None])}, {"wait": 30.0}, {"wait"})["results"]
        assert r["status"] == status and r["changed"] == moved and r["no_value"] == 2 and r["trials_run"] == 42, r


@pytest.mark.parametrize("gained, status", [(10.5, "converged"), (35.0, "undecided"), (1e6, "not_converged")])
@pytest.mark.parametrize("at", ["first", "finest"])
def test_a_trial_that_gains_or_loses_its_value_with_the_step_moves_the_mean_it_is_in(at: str, gained: float, status: str) -> None:
    """The study's number is the mean of the trials that have a value at its step. One trial in forty with a value at one step only
    was left out of both means, so a mean of 10 that became 25000 at the finer step was "converged"."""
    setting = {"levels": [0.1, 0.05], "ratios": [2.0], "tolerance": 0.05}
    with_it, without = [gained, *[10.0 + 0.01 * i for i in range(39)]], [None, *[10.001 + 0.01 * i for i in range(39)]]
    levels = _levels(with_it, without) if at == "first" else _levels(without, with_it)
    (r,) = rc.judge_trials(setting, {"n=1": levels}, {"wait": 30.0}, {"wait"})["results"]
    assert r["status"] == status and r["changed"] == 1 and r["trials"] == 39, r
    has = 0 if at == "first" else -1
    assert r["values"][has] == pytest.approx(sum(with_it) / 40)


def test_a_result_no_trial_run_again_has_is_not_said_to_be_the_same_at_every_step() -> None:
    """Nothing was compared: that says nothing of whether the code reads the step."""
    setting = {"levels": [0.1, 0.05], "ratios": [2.0], "tolerance": 0.05}
    none = _levels([None] * 4, [None] * 4)
    got = rc.judge_trials(setting, {"n=1": none}, {"wait": 30.0}, {"wait"}, {"n=1": {"wait": (15, 60)}})
    assert got["verdict"] == "undecided", got
    # ... also beside another result, one the step does not change
    both = [[{**trial, "load": 1.0 + t} for t, trial in enumerate(level)] for level in none]
    beside = rc.judge_trials(setting, {"n=1": both}, {"wait": 30.0, "load": 9.0}, None, {"n=1": {"wait": (15, 60), "load": (60, 60)}})
    assert beside["verdict"] == "undecided", beside
    record = {"settings": {"step": {"levels": [0.1, 0.05], "trials": 4, "settings_run": 1, **got}}}
    assert "could not be compared" in rc.lines(record)[0] and "very same number" not in rc.lines(record)[0]


def test_no_trial_with_a_value_is_a_loss_only_when_chance_does_not_explain_it() -> None:
    setting = {"levels": [0.1, 0.05], "ratios": [2.0], "tolerance": 0.05}
    none = _levels([None] * 4, [None] * 4)
    for had, status in (((15, 60), "undecided"), ((40, 60), "lost"), ((60, 60), "lost")):
        (r,) = rc.judge_trials(setting, {"n=1": none}, {"wait": 30.0}, {"wait"}, {"n=1": {"wait": had}})["results"]
        assert r["status"] == status, (had, r)


def test_more_trials_are_run_only_for_a_result_the_study_has_in_some_and_never_past_the_study() -> None:
    one = _levels([10.0, None, None, None], [10.0, None, None, None])
    assert rc.more_trials(one, {"wait": (15, 60)}, {"wait"}) == 12  # four values at one in four
    assert rc.more_trials(one, {"wait": (3, 10)}, {"wait"}) == 6  # all the study ran there
    for known in ({"wait": (60, 60)}, {"wait": (1, 60)}, {}):
        assert rc.more_trials(one, known, {"wait"}) == 0
    assert rc.more_trials(one, {"wait": (15, 60)}, {"other"}) == 0
    assert rc.more_trials(_levels([1.0] * 4, [1.0] * 4), {"wait": (15, 60)}, {"wait"}) == 0


# ---- the second version of a function at a known value -----------------------------------------------------------------

LATE = '''from pkg import model


def run_trial(cell, trial_id, seed):
    return {"rate": model.spin_rate(cell["turn_time"]) if trial_id >= FROM else None}
'''


@pytest.mark.parametrize("first_with, kept", [(0, True), (3, True), (mc.MIN_TRIALS, False)])
def test_two_versions_are_compared_on_the_first_trial_that_has_a_value(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_with: int, kept: bool) -> None:
    """Old code read trial 0 alone: with no value there the check said nothing and the judge was asked. In none of the
    trials tried (the known positive): the study's version gives no number for the check, as before."""
    monkeypatch.setattr(kv, "SIMULATE", LATE.replace("FROM", str(first_with)))
    fake = kv.Fake(write=[kv.fenced(kv.WRONG_REF)], adjudicate=[kv.verdict("card_ambiguous")])
    _root, record, _sent = kv.run_it(tmp_path, fake, main=kv.RIGHT)
    e = record["functions"]["spin_rate"]
    assert bool(e.get("known_value")) is kept and ("second_impl.adjudicate" in fake.prompts) is not kept, e
    assert (e.get("known_value_first_none") == ["known_rate"]) is not kept


# ---- a search: a design has a number only when every run of it has one ---------------------------------------------------


@pytest.mark.parametrize("values, number", [([1.0, 2.0, 3.0], 2.0), ([1.0, 2.0], None), ([1.0, 2.0, float("nan")], None)])
def test_a_scanned_design_a_run_has_no_value_of_has_no_number_however_the_run_says_so(
        values: list[float], number: float | None) -> None:
    """A search picks the best of many designs: a mean over the runs with a value would find the designs that lose their bad
    runs. A run that left the name out was skipped there, one that gave it as not a number was not."""
    block = {"design_variables": [{"name": "x", "low": 0.0, "high": 1.0}], "objective": {"quantity": "wait", "sense": "min"}}
    cell = {"cell": {"x": 0.5}, "ok": 3, "failed": 0, "planned": 3, "metrics": {"wait": {"values": values}}}
    (row,) = search.scan_rows({"cells": [cell]}, block)
    assert row["values"].get("wait") == number


# ---- the known-answer tests delivered with the code ----------------------------------------------------------------------


DELIVERED: dict[str, Any] = {"grid": {"n": [1, 2]}, "constants": {"limit": 5.0}, "numerical_settings": {"step": {"search": 0.1}}}


def _delivered(tmp_path: Path, sim: str, check: dict[str, Any], trials: int | None = 60, **plan_parts: Any) -> subprocess.CompletedProcess:
    """The delivered test file, run as a person runs it, for a study whose check FI ran on ``trials`` trials."""
    code = tmp_path / "quest" / "code"
    (code / "tests").mkdir(parents=True)
    (code / "simulate.py").write_text(sim, encoding="utf-8")
    protocol, why = plan.normalize_protocol({**DELIVERED, **plan_parts, "oracles": [check]})
    assert why is None, why
    if trials:
        (tmp_path / "quest" / "needs").mkdir()
        (tmp_path / "quest" / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(
            {"attempts": [{"judged": [{"name": check["name"], "mc": {"started": trials}}]}]}), encoding="utf-8")
    (code / layout.TEST_PATH).write_text(layout.project_files(code, protocol, "model")[layout.TEST_PATH], encoding="utf-8")
    layout.write_check_values(code, protocol)
    return subprocess.run([sys.executable, layout.TEST_PATH], cwd=code, capture_output=True, text=True, timeout=120)


def _queue_code(queues: float = 0.4, mean: float = 2.0, fault: str = "pass", none: str = "null") -> str:
    return f"QUEUES = {queues}\nMEAN = {mean}\n" + QUEUE.replace("FAULT", fault).replace("NONE", NO_WAIT[none])


@pytest.mark.parametrize("measure", ["wait", "mean(wait)", "abs(wait - 2.0) + 2.0", "mean(wait) - 0 * sd(wait)"])
@pytest.mark.parametrize("none", sorted(NO_WAIT))
def test_the_delivered_tests_read_the_trials_that_have_a_value(tmp_path: Path, none: str, measure: str) -> None:
    """Old file: trial 0 alone, which has no wait there, and any formula was a KeyError."""
    code = _queue_code(none=none, fault="out['queued'] = 0.0 if trial_id == 0 else out['queued']")
    done = _delivered(tmp_path, code, {**CHECK, "measure": measure})
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("change, words", [
    ({"mean": 2.1}, "the plan expects 2.0"),
    ({"queues": 0.0}, "none of the 60 trial(s) has a value of wait"),
    ({"fault": 'if trial_id == 9: raise OverflowError("blew up")'}, "blew up"),
    ({"fault": 'wait = float("inf") if trial_id % 5 == 0 else wait'}, "infinite number"),
])
def test_the_delivered_tests_still_fail_on_wrong_code(tmp_path: Path, change: dict[str, Any], words: str) -> None:
    done = _delivered(tmp_path, _queue_code(**change), {**CHECK, "measure": "wait"})
    assert done.returncode == 1 and words in done.stdout + done.stderr, done.stdout + done.stderr


def test_the_delivered_tests_hold_a_rule_of_every_trial_in_each_trial_with_a_value(tmp_path: Path) -> None:
    rule = {**CHECK, "measure": "wait", "tolerance": 0.2, "per_trial": True}
    assert _delivered(tmp_path / "right", _queue_code(), rule).returncode == 0
    broken = _queue_code(fault="if trial_id == 41: out['queued'], wait = 1.0, 3.0")
    assert _delivered(tmp_path / "broken", broken, rule).returncode == 1


def test_the_delivered_tests_give_the_simulation_the_settings_the_study_holds(tmp_path: Path) -> None:
    """A real study: the check's case names the settings it varies, and the code reads the held ones from the cell too."""
    code = "def run_cell(cell):\n    return {'wait': 2.0 * cell['n'] if cell['step'] == 0.1 else 0.0}\n"
    done = _delivered(tmp_path, code, {**CHECK, "measure": "wait"}, trials=None)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_delivered_tests_measure_the_number_fi_measured(tmp_path: Path) -> None:
    """The same trials on the same seeds: a number made of the seeds alone is the same in FI's check and in the test."""
    code = "def run_trial(cell, trial_id, seed):\n    return {'wait': float(seed % 100003) if trial_id % 3 else None}\n"
    for shared in (False, True):
        root = tmp_path / str(shared)
        check = {**CHECK, "measure": "wait"}
        protocol = plan.normalize_protocol({**DELIVERED, "shared_draws": shared, "oracles": [check]})[0]
        _c, _p, (j,), _found = _plain(_synth(root / "fi", code), protocol["oracles"], timeout_s=60, protocol=protocol, paired=shared)
        assert j["passed_by_engine"] is False and j["mc"]["no_value"] > 0, j
        done = _delivered(root, code, check, trials=j["mc"]["started"], shared_draws=shared)
        found = re.search(r"measured ([-+.e0-9]+), the plan expects", done.stdout + done.stderr)
        assert found and float(found.group(1)) == pytest.approx(j["value"], rel=1e-9), (j, done.stdout + done.stderr)


def test_a_trial_that_lacks_both_parts_of_a_difference_is_left_out_of_the_ratio():
    """One number put in for every missing name made the difference 0, so the trial counted as one that added nothing."""
    measure = "sum((a - b) * event) / sum(event)"
    assert mc.pooled_summary([{"a": 2.0, "b": 1.0, "event": 1.0}, {"event": 1.0}], measure)["value"] == pytest.approx(1.0)
    no_event = mc.pooled_summary([{"a": 2.0, "b": 1.0, "event": 1.0}, {"event": 0.0}], measure)  # the product is 0 whatever they are
    assert no_event["value"] == pytest.approx(1.0)
