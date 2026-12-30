"""A known-answer check whose measure is a ratio of two totals over the trials, ``sum(wait * queued) / sum(queued)``.

A total of one returned number says nothing inside one trial, so whoever writes it means the total over the trials of the case,
as mean() and sd() do. Worked out in each trial it is 0/0 in every trial without the event: a right simulation had 9 of its 20
trials counted as failed, its check was "not decided" and its paper said the main result was not confirmed. The real check is
replayed in ``D:/fi_runs/replays/2026-12-29_ratio_of_sums``. Nothing here calls a model."""

from __future__ import annotations

import math
import random
import statistics
from pathlib import Path
from typing import Any

import pytest

from core import known_values, mc_error as mc, oracle_check as oc, oracle_forms as forms, trial_runner
from tests.test_mc_tolerance import _plain, _synth
from tests.test_trials_without_a_value import CHECK, NO_WAIT, QUEUE, _delivered

RATIO = "sum(wait * queued) / (n * sum(queued))"
#: The wait of a customer served at once is 0, a number: the ratio in that trial is 0/0.
SERVED = {**NO_WAIT, "zero": 'out["wait"] = 0.0'}


def _code(queues: float = 0.4, mean: float = 2.0, fault: str = "pass", none: str = "zero") -> str:
    return f"QUEUES = {queues}\nMEAN = {mean}\n" + QUEUE.replace("FAULT", fault).replace("NONE", SERVED[none])


def _judge(tmp_path: Path, measure: str = RATIO, check: dict[str, Any] | None = None, timeout_s: int = 60, most: int | None = None,
           **code: Any) -> tuple[dict[str, Any], list[str], list[str]]:
    _c, problems, (j,), found = _plain(_synth(tmp_path, _code(**code)), [{**CHECK, "measure": measure, **(check or {})}],
                                       timeout_s=timeout_s, **({"most_trials": most} if most else {}))
    return j, problems, found


@pytest.mark.parametrize("measure", [RATIO, "2 - abs(sum(wait * queued) / sum(queued) - 2)"])
@pytest.mark.parametrize("none", sorted(SERVED))
def test_a_ratio_of_totals_is_worked_out_on_the_trials_together(tmp_path: Path, none: str, measure: str) -> None:
    """Old code: the trials without the event count as failed, and the check is not decided."""
    j, problems, found = _judge(tmp_path, measure, none=none)
    assert j["passed_by_engine"] is True and not problems and not found, (j, found)
    record = j["mc"]
    assert record["across"] and record["failed_trials"] == 0
    assert record["no_value"] > 0 and record["trials"] + record["no_value"] == record["started"]


def test_a_wrong_expected_value_is_still_not_met(tmp_path: Path) -> None:
    j, _p, found = _judge(tmp_path, mean=2.1)
    assert j["passed_by_engine"] is False and j["value"] == pytest.approx(2.1, abs=0.01) and found


def test_a_trial_that_crashed_still_counts_as_failed(tmp_path: Path) -> None:
    j, _p, found = _judge(tmp_path, fault='if trial_id == 3: raise OverflowError("blew up")')
    assert j["passed_by_engine"] is None and j["mc"]["why"] == "failed_trials" and j["mc"]["failed_trials"] == 1
    assert any("trials on its case failed" in f for f in found), found


def test_an_event_no_trial_has_is_a_fault_and_a_rare_one_is_waited_for(tmp_path: Path) -> None:
    j, _p, _f = _judge(tmp_path / "never", queues=0.0, timeout_s=20, most=100)
    assert j["passed_by_engine"] is not True and j["mc"]["why"] == "no_value" and j["mc"]["started"] == 100, j
    rare = "out['queued'] = 1.0 if trial_id >= 20 and trial_id % 50 == 7 else 0.0"
    j, _p, found = _judge(tmp_path / "rare", fault=rare)
    assert j["passed_by_engine"] is True and not found and j["mc"]["trials"] >= mc.MIN_TRIALS, j


def test_the_error_of_a_ratio_of_totals_keeps_each_trials_results_together() -> None:
    """The two totals go together trial by trial: 3 +- 0.1 per event, whatever the number of events a trial has."""
    rng = random.Random(3)
    rows = []
    for _ in range(400):
        events = float(rng.randint(0, 9))
        rows.append({"events": events, "cost": 3.0 * events + rng.gauss(0.0, 0.1) * events})
    stat = mc.statistic(rows, "sum(cost) / sum(events)", (), 3.0, 0.05, (), repeated=True)
    with_event = [r for r in rows if r["events"]]
    total = sum(r["events"] for r in rows)
    assert stat["value"] == pytest.approx(sum(r["cost"] for r in rows) / total)
    assert stat["trials"] == len(with_event) and stat["dropped"] == 400 - len(with_event)
    exact = math.sqrt(sum((r["cost"] - stat["value"] * r["events"]) ** 2 for r in rows)) / total  # a ratio estimate's error
    assert stat["se"] == pytest.approx(exact, rel=0.25)
    apart = stat["value"] * math.sqrt(sum((statistics.stdev(r[k] for r in rows) / statistics.fmean(r[k] for r in rows)) ** 2
                                          for k in ("cost", "events")) / 400)
    assert stat["se"] < apart / 5, "the totals taken as independent would give many times that error"
    assert mc.mean_verdict(stat, 3.0, 0.05) == "pass" and mc.mean_verdict(stat, 3.2, 0.05) == "fail"
    # few trials with the event are few trials, however many ran
    few = [{"events": 0.0, "cost": 0.0}] * 90 + with_event[:5]
    assert mc.mean_verdict(mc.statistic(few, "sum(cost) / sum(events)", (), 3.0, 0.5, (), repeated=True), 3.0, 0.5) is None


def test_a_total_is_over_the_trials_only_where_the_number_of_trials_cancels() -> None:
    for text in ("sum(a * h) / (n * sum(h))", "abs(sum(a) / sum(b) - 1)", "(sum(a) - sum(b)) / sum(c)", "sqrt(sum(a)**2 / sum(b)**2)"):
        assert forms.across_form(text) is not None and not forms.growing_total(text), text
    for text in ("sum(a)", "sum(a) / 300", "sum(a) - sum(b)", "sum(a) * sum(b)"):
        assert forms.across_form(text) is None and forms.growing_total(text) == "sum(a)", text
    for text in ("sum(a, b) / 2", "a + b", "mean(sum(a))"):  # the sum of several numbers of one trial, and a mean of one
        assert not forms.growing_total(text), text
    assert forms.across_form("mean(sum(a))").aliases == {"__mean_0__": ("mean", "sum(a)")}
    assert known_values._value_at("sum(a) / sum(a) + sum(a * a) / sum(a)", "a", 5.0) == 6.0


def test_the_plan_is_asked_about_a_total_no_known_answer_fits_and_not_how_a_ratio_holds() -> None:
    ratio = {**CHECK, "measure": RATIO}
    assert not forms.enforce({"oracles": [ratio]}).requests
    (asked,) = forms.enforce({"oracles": [{**CHECK, "measure": "sum(wait) / 300"}]}).requests
    assert "`sum(wait)` grows with how many FI runs" in asked and "mean(x)" in asked
    (asked,) = forms.enforce({"oracles": [{**ratio, "per_trial": True}]}).requests
    assert "one trial has no value for" in asked
    # one number per value compared inside each run: a sum over them is one run's own
    inside = {"in_each_run": {"load": [1, 2]}}
    for check in ({**CHECK, "measure": "sum(share)"}, {**ratio, "per_trial": True}):
        assert not forms.enforce({**inside, "oracles": [check]}).requests
    assert mc.unsaid_reading({"runs_per_setting": 50, "oracles": [ratio, {**CHECK, "name": "own", "measure": "wait"}]}) == ["own"]
    got, problem = trial_runner._check_from("own", "sum(share) / 2", {"share": [1.0, 3.0]})
    assert got["value"] == 2.0 and not problem


def test_the_delivered_tests_and_the_main_run_read_the_ratio_the_same_way(tmp_path: Path) -> None:
    right = _delivered(tmp_path / "right", _code(), {**CHECK, "measure": RATIO})
    assert right.returncode == 0, right.stdout + right.stderr
    wrong = _delivered(tmp_path / "wrong", _code(mean=2.1), {**CHECK, "measure": RATIO})
    assert wrong.returncode == 1 and "the plan expects 2.0" in wrong.stdout + wrong.stderr
    # the main run's own trials, with ``n`` a setting of the run that no trial returned
    waits = [2.0 + 0.01 * (i % 5 - 2) for i in range(300)]
    metrics = {"queued": [float(i % 3 == 0) for i in range(300)], "wait": [w if i % 3 == 0 else 0.0 for i, w in enumerate(waits)]}
    cell = {"cell": {"n": 1}, "key": "n=1", "planned": 300, "ok": 300, "failed": 0,
            "metrics": {k: {"values": v, "trials": list(range(300))} for k, v in metrics.items()}}
    says = oc._main_run_at(cell, {**CHECK, "measure": RATIO}, 2.0, 0.02, (), (), True)
    assert says["said"] == "pass" and says["value"] == pytest.approx(2.0, abs=1e-3)
    assert (says["trials"], says["mc"]["no_value"], says["lost"]) == (100, 200, 0)
    assert oc._main_run_at(cell, {**CHECK, "measure": RATIO}, 2.5, 0.02, (), (), True)["said"] == "fail"


def test_a_ratio_divides_by_no_trial_its_other_total_lacks(tmp_path: Path) -> None:
    """A trial with the event and no value of the result is in neither total; one without the event adds 0 to both."""
    rng = random.Random(1)
    rows: list[dict[str, Any]] = [{"queued": float(i % 2), "wait": rng.gauss(2.0, 0.1) if i % 2 and i % 10 != 1 else None}
                                  for i in range(200)]
    stat = mc.statistic(rows, "sum(wait * queued) / sum(queued)", (), 2.0, 0.1, (), repeated=True)
    assert stat["value"] == pytest.approx(2.0, abs=0.05) and stat["trials"] == 80, "1.6 when the event is counted and its wait is not"
    # a number missing only where its factor is 0 leaves the trial in the other totals of the ratio
    split = [{"a": 2.0, "b": None, "g": 1.0} if i % 2 else {"a": None, "b": 4.0, "g": 0.0} for i in range(40)]
    assert mc.statistic(split, "(sum(a * g) + sum(b * (1 - g))) / sum(1 + 0 * g)", (), 3.0, 0.1, (), repeated=True)["value"] == 3.0
    three = mc.statistic([{"a": 2.0, "b": None if i % 2 else 1.0, "h": 1.0} for i in range(40)], "sum(a) / sum(h) + sum(b) / sum(h)",
                         (), 3.0, 0.1, (), repeated=True)
    assert three["value"] == 3.0 and three["trials"] == 20, "a total in two ratios is over the same trials in both"
    lost = 'if trial_id % 5 == 1: out["wait"] = None'
    for folder, measure in (("two", RATIO), ("three", "(sum(wait * queued) + sum(2 * (1 - queued))) / sum(n + 0 * queued)")):
        fault = lost if folder == "two" else 'if not out["queued"]: out["wait"] = None'
        delivered = _delivered(tmp_path / folder, _code(fault=fault), {**CHECK, "measure": measure})
        assert delivered.returncode == 0, delivered.stdout + delivered.stderr


def test_each_ratio_of_a_measure_needs_its_own_trials() -> None:
    form = forms.across_form("sum(a * g) / sum(g) - sum(b * h) / (2 * sum(h))")
    assert [[form.aliases[a][1] for a in ratio] for ratio in form.ratios] == [["a * g", "g"], ["b * h", "h"]]
    rng = random.Random(2)
    rows = [{"a": rng.gauss(2.0, 0.01), "g": float(i != 7), "b": 1.5, "h": float(i == 7)} for i in range(100)]
    stat = mc.statistic(rows, "sum(a * g) / sum(g) + sum(b * h) / sum(h)", (), 3.5, 0.05, (), repeated=True)
    assert stat["trials"] == 1 and mc.mean_verdict(stat, 3.5, 0.05) is None, "one event decides nothing"


def test_a_ratio_that_never_moves_is_a_constant_but_an_outcome_that_has_not_changed_yet_misses_nothing() -> None:
    def verdict(rows: list[dict[str, float]], expected: float, limit: float, proportions: tuple[str, ...] = ()) -> str | None:
        stat = mc.statistic(rows, "sum(x) / sum(h)", (), expected, limit, proportions, repeated=True)
        return mc.mean_verdict(stat, expected, limit) if stat else None

    fixed = [{"x": 3.0 * i, "h": float(i)} for i in range(1, 21)]
    assert verdict(fixed, 3.0, 0.01) == "pass" and verdict(fixed, 2.0, 0.01) == "fail"
    for h in ((1.0, 0.0), (1.0,)):  # all of the trials with the event, or all trials
        always = [{"x": v, "h": v} for v in h * 20]
        assert verdict(always, 1.0, 0.05) == "pass" and verdict(always, 1.0, 0.05, ("x",)) is None
        assert verdict(always, 0.85, 0.1) is None and verdict(always * 20, 0.85, 0.1) == "fail"
    assert mc.statistic([{"x": 1.0, "h": 0.0}] * 20, "sum(x) / sum(h)", repeated=True) is None, "no event yet: more trials"
