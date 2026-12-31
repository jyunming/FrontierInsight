"""A known-answer check on a random quantity is judged on enough trials for its tolerance (core/mc_error.py).

The real case: the s1 false-discovery quest of 2026-10-15 (fixture ``tests/fixtures/mc_tolerance_s1_fdr``: its
simulation, its model package, its frozen protocol and the oracle record it left). Its check ``bh_fdr_upper_bound``
(expected 0 within 0.01 of ``max(0, fdr_bh - 0.04)`` at m=200, pi1=0.2) was judged on one trial, whose false discovery
proportion was 1/17: it measured 0.0188 and failed, while an independent 400,000-repeat simulation gives an FDR of
0.0401 +- 0.00007, inside the bound. The simulation was right and the check wrong. The bound is on the false discovery
RATE, an average over repeats, but the plan wrote it as an ``invariant``: judged as written it is a rule of every trial
and still fails; declared ``per_trial: false`` (what the plan prompt now asks for such a bound) it is judged on the mean.

The same simulation with a planted fault must still fail: BH at twice its level, the false discovery proportion doubled
in the tally, no correction at all, and the wrong tail of the p-value. The review of the first version of this fix
found seven ways a wrong simulation passed or a check cost far too much; each is a
test below (A5, B, C, D, E, F, G). Everything runs through the real trial runner in its own process; no model is called.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from core import accepted_checks as ac, in_run, mc_error as mc, oracle_check as oc, trial_runner
from core.execution import SharedInterpreterExecutor

FIXTURE = Path(__file__).parent / "fixtures" / "mc_tolerance_s1_fdr"
PROTOCOL = json.loads((FIXTURE / "FROZEN_PROTOCOL.json").read_text(encoding="utf-8"))
PROTOCOL = PROTOCOL.get("protocol", PROTOCOL)
ORACLES = {o["name"]: o for o in PROTOCOL["oracles"]}
BOUND = ORACLES["bh_fdr_upper_bound"]
#: The bound as the plan should write it: a bound on the false discovery RATE, an average over repeats, says so.
MEAN_BOUND = {**BOUND, "per_trial": False}
#: The s1 checks with the bound written that way.
S1_CHECKS = [MEAN_BOUND if o is BOUND else o for o in ORACLES.values()]


def _quest(tmp_path: Path, *, simulate: dict[str, str] | None = None, model: dict[str, str] | None = None) -> Path:
    """A quest folder holding the s1 simulation, with each ``old -> new`` replacement planted in it."""
    root = tmp_path / "quest"
    shutil.copytree(FIXTURE / "code", root / "code", ignore=shutil.ignore_patterns("__pycache__"))
    for rel, edits in (("code/simulate.py", simulate), ("code/fdr_bonferroni_vs_bh/model.py", model)):
        if edits:
            path = root / rel
            text = path.read_text(encoding="utf-8")
            for old, new in edits.items():
                assert old in text, old
                text = text.replace(old, new)
            path.write_text(text, encoding="utf-8")
    return root


def _measure(root: Path, oracles: list[dict[str, Any]], *, timeout_s: int = 120,
             **kw: Any) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], list[str]]:
    kw.setdefault("mean_names", mc.mean_names(PROTOCOL))
    kw.setdefault("in_each_run", in_run.of(PROTOCOL))
    checks, problems, _ = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", oracles,
        timeout_s=timeout_s, **kw))
    reported = {"checks": checks, "engine_measured": True}
    return checks, problems, oc.judged(oracles, reported), oc.problems(oracles, reported, 0)


# --- the s1 record, before -------------------------------------------------------------------------------------------


def test_the_s1_record_failed_the_bound_on_one_trial() -> None:
    record = json.loads((FIXTURE / "ORACLE_CHECK.json").read_text(encoding="utf-8"))
    (check,) = [c for c in record["attempts"][-1]["checks"] if c["name"] == "bh_fdr_upper_bound"]
    assert check["value"] == pytest.approx(1 / 17 - 0.04), "one trial's false discovery proportion, 1 of 17"
    assert "n_trials" not in check["returned"], "one run_trial, not a mean over repeats"
    assert record["status"] == "went_on_failing"
    assert BOUND["kind"] == "invariant" and "R=4000 repeats" in BOUND["check"]
    assert "fdr_bh" in mc.mean_names(PROTOCOL), "the plan declares fdr_bh as E[V/max(R,1)], a mean over repeats"


def test_judged_on_one_trial_the_bound_still_fails_as_it_did(tmp_path: Path) -> None:
    """``per_trial: true`` makes the bound a rule of every trial. On trial 0 alone the s1 measurement is reproduced
    exactly (the same seed); on the first batch the worst trial decides, never better than trial 0."""
    one = {**BOUND, "per_trial": True}
    checks, problems, judged, found = _measure(_quest(tmp_path / "one"), [one], most_trials=1)
    assert not problems and judged[0]["value"] == pytest.approx(0.0188235, abs=1e-6)
    assert judged[0]["passed_by_engine"] is False and "mc" not in checks[0]
    assert found and "0.0188235" in found[0]
    checks, problems, judged, found = _measure(_quest(tmp_path / "all"), [one])
    assert judged[0]["passed_by_engine"] is False and judged[0]["value"] >= 0.0188235 - 1e-6
    assert checks[0]["mc"]["read_as"] == "every_trial" and checks[0]["mc"]["trials"] == mc.PILOT_TRIALS
    assert "the worst of 20 trials" in found[0]


# --- the s1 record, after --------------------------------------------------------------------------------------------


def test_the_s1_bound_declared_on_the_average_is_judged_on_the_mean_over_enough_trials_and_passes(
        tmp_path: Path) -> None:
    checks, problems, judged, found = _measure(_quest(tmp_path), [MEAN_BOUND])
    assert not problems and found == [], (problems, found)
    (j,) = judged
    record = j["mc"]
    assert j["passed_by_engine"] is True and j["value"] < 0.01
    assert record["read_as"] == "mean" and record["varies"] is True and record["verdict"] == "pass"
    # Trials are added until three standard errors around the mean fit inside the plan's own tolerance.
    assert record["trials"] >= 30 and abs(record["inner_mean"]) + 3 * record["se"] <= 0.01
    assert record["shape"] == "bound" and record["inner"] == "fdr_bh - 0.04"
    assert abs(record["inner_mean"]) < 3 * record["se"] + 0.002, "the mean FDR sits at about pi0*alpha = 0.04"


def test_the_other_s1_checks_keep_their_verdicts(tmp_path: Path) -> None:
    """The invariant and the second implementation are judged on every trial (the worst counts); the special cases
    and the bound on the average carry the trials they were judged on."""
    checks, problems, judged, found = _measure(_quest(tmp_path), S1_CHECKS)
    verdicts = {j["name"]: j["passed_by_engine"] for j in judged}
    assert all(verdicts.values()) and not found, (verdicts, found, problems)
    by_name = {c["name"]: c for c in checks}
    for name in ("bonferroni_power_exact", "uncorrected_fwer_null", "bh_fwer_all_null", "null_p_uniform",
                 "bh_fdr_upper_bound"):
        assert by_name[name]["mc"]["read_as"] == "mean", name


@pytest.mark.asyncio
async def test_the_s1_gate_passes_every_check_with_no_repair_and_no_failed_check_for_the_paper(tmp_path: Path) -> None:
    """The oracle gate itself, on the s1 simulation and the s1 protocol's checks, metrics and values compared in each
    run: every check passes on the first measurement, no repair is asked for, and nothing goes to the paper as failed."""
    from core import plan
    from core.engine import Engine
    from tests.test_known_answer_self_checks import _config, _Model

    engine = Engine(_config(tmp_path))
    # The checks share one time budget, a fifth of the run's timeout: 480 s here, for seven checks that need some
    # thousands of trials between them. It is large so that the verdicts do not depend on how busy the machine is (at
    # 120 s, a loaded machine ran out of time on the check that needs the most trials and left it undecided).
    engine.config.execution.timeout_s = 2400
    model = _Model()
    engine._client = model
    protocol = {k: PROTOCOL[k] for k in ("grid", "in_each_run", "metrics", "thresholds")}
    protocol["oracles"] = S1_CHECKS
    design = {"hypothesis": "BH keeps its FDR at pi0*q", "protocol": protocol}
    text = plan.render(engine.config.topic, {}, design)
    plan.plan_path(engine.quest_root).write_text(text, encoding="utf-8")
    plan.record_version(engine.quest_root, text, by="user")
    shutil.copytree(FIXTURE / "code", engine.quest_root / "code", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    engine.executor = SharedInterpreterExecutor(python_version="3.11")
    engine._trial_mode = True
    await engine._oracle_gate({"topic": engine.config.topic, "iteration": 0, "design": design}, sys.executable, None,
                              engine.quest_root / "code" / "simulate.py")
    record = json.loads((engine.quest_root / "needs" / "ORACLE_CHECK.json").read_text(encoding="utf-8"))
    judged = {j["name"]: j for j in record["attempts"][-1]["judged"]}
    assert record["status"] == "ok", record.get("problems")
    assert model.repairs == [] and len(record["attempts"]) == 1
    assert judged["bh_fdr_upper_bound"]["passed_by_engine"] is True and judged["bh_fdr_upper_bound"]["mc"]["trials"] > 100
    assert ac.failing_disclosure(record) == ""


# --- planted faults: still fail, at the same number of trials --------------------------------------------------------

PLANTED = {
    "bh_at_twice_its_level": {"model.bh_stepup(p, ALPHA)": "model.bh_stepup(p, 2 * ALPHA)"},
    "fdp_doubled_in_the_tally": {'out["fdr_" + s] = float(fdp)': 'out["fdr_" + s] = float(2 * fdp)'},
    "no_correction_called_bh": {'masks[meth] = model.bh_stepup(p, ALPHA)': 'masks[meth] = p <= ALPHA'},
}
SAME_TRIALS = 3000


@pytest.mark.parametrize("fault", sorted(PLANTED))
def test_a_planted_fault_still_fails_the_bound_within_the_same_number_of_trials(tmp_path: Path, fault: str) -> None:
    _c, _p, right, _f = _measure(_quest(tmp_path / "right"), [MEAN_BOUND], most_trials=SAME_TRIALS)
    _c, problems, wrong, found = _measure(_quest(tmp_path / "wrong", simulate=PLANTED[fault]), [MEAN_BOUND],
                                          most_trials=SAME_TRIALS)
    assert right[0]["passed_by_engine"] is True and right[0]["mc"]["verdict"] == "pass"
    assert wrong[0]["passed_by_engine"] is False and found, (fault, wrong, problems)
    assert wrong[0]["mc"]["verdict"] == "fail", "beyond the Monte Carlo error: a fault, decided by the trials"
    assert wrong[0]["mc"]["trials"] <= SAME_TRIALS and right[0]["mc"]["trials"] <= SAME_TRIALS


def test_the_wrong_tail_of_the_p_value_is_invisible_to_the_bound_and_caught_by_the_power_check(tmp_path: Path) -> None:
    """With the p-value's lower tail the real effects are never rejected: every rejection is a null, BH still keeps the
    FDR at about pi0*q, and the bound passes, rightly. The power check fails."""
    planted = {"return norm.sf(z)": "return norm.cdf(z)"}
    power = ORACLES["bonferroni_power_exact"]
    _c, _p, bound, _f = _measure(_quest(tmp_path / "bound", model=planted), [MEAN_BOUND])
    assert bound[0]["passed_by_engine"] is True
    _c, _p, right, _f = _measure(_quest(tmp_path / "right"), [power], most_trials=SAME_TRIALS)
    _c, _p, wrong, found = _measure(_quest(tmp_path / "wrong", model=planted), [power], most_trials=SAME_TRIALS)
    assert right[0]["passed_by_engine"] is True and right[0]["mc"]["trials"] <= SAME_TRIALS
    # No real effect is ever rejected: the power is 0 in every trial. The plan declares it a mean, not a proportion, so
    # it is a constant that disagrees with its expected value: a fail at once.
    assert wrong[0]["passed_by_engine"] is False and found and wrong[0]["value"] == 0.0


EQUALS_PI0_Q = {"name": "bh_fdr_equals_pi0_q", "kind": "special_case",
                "check": "BH's FDR at m=200, pi1=0.2 equals pi0*q for independent p-values", "expected": 0.04,
                "tolerance": 0.004, "case": {"m": 200, "pi1": 0.2}, "measure": "fdr_bh",
                "reference": "derivation: for independent continuous p-values FDR_BH = pi0*q exactly"}


def test_bh_at_pi0_q_passes_a_bound_but_fails_a_check_of_its_value(tmp_path: Path) -> None:
    """BH run at pi0*q has an FDR of pi0**2*q = 0.032, inside the bound 0.04: a bound cannot see a procedure that is too
    strict. A check of the value itself (BH attains pi0*q exactly) does."""
    planted = {"model.bh_stepup(p, ALPHA)": "model.bh_stepup(p, 0.8 * ALPHA)"}
    _c, _p, bound, _f = _measure(_quest(tmp_path / "bound", simulate=planted), [MEAN_BOUND])
    assert bound[0]["passed_by_engine"] is True
    _c, _p, right, _f = _measure(_quest(tmp_path / "right"), [EQUALS_PI0_Q])
    _c, _p, wrong, found = _measure(_quest(tmp_path / "wrong", simulate=planted), [EQUALS_PI0_Q])
    assert right[0]["passed_by_engine"] is True and right[0]["mc"]["verdict"] == "pass"
    assert wrong[0]["passed_by_engine"] is False and found and wrong[0]["mc"]["verdict"] == "fail"


# --- synthetic: a rate over repeats ----------------------------------------------------------------------------------

RATE = '''
import random

def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    k = int(cell["k"])
    return {"rate": sum(rng.random() < P for _ in range(k)) / k}
'''
RATE_CHECK = {"name": "null_rate", "kind": "special_case", "check": "the rejection rate under the null", "expected": 0.05,
              "tolerance": 0.01, "case": {"k": 100}, "measure": "rate",
              "reference": "derivation: a level-0.05 test rejects a true null with probability 0.05"}


def _rate_quest(tmp_path: Path, p: float) -> Path:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(f"P = {p}\n" + RATE, encoding="utf-8")
    return root


def _rate(tmp_path: Path, p: float, oracle: dict[str, Any] = RATE_CHECK, **kw: Any):
    kw.setdefault("mean_names", frozenset())
    kw.setdefault("in_each_run", None)
    return _measure(_rate_quest(tmp_path, p), [oracle], **kw)


def test_a_correct_random_simulation_passes_on_enough_trials(tmp_path: Path) -> None:
    checks, problems, judged, found = _rate(tmp_path, 0.05)
    (j,) = judged
    assert not problems and not found and j["passed_by_engine"] is True
    assert j["mc"]["trials"] > mc.PILOT_TRIALS, "the first batch's spread asked for more trials"
    assert abs(j["value"] - 0.05) + 3 * j["mc"]["se"] <= 0.01 and j["mc"]["verdict"] == "pass"
    assert checks[0]["returned"]["n_trials"] == j["mc"]["trials"]


def test_a_twice_biased_random_simulation_fails(tmp_path: Path) -> None:
    larger = {**RATE_CHECK, "case": {"k": 400}}
    _c, _p, right, _f = _rate(tmp_path / "right", 0.05, larger)
    _c, _p, wrong, found = _rate(tmp_path / "wrong", 0.10, larger)
    assert right[0]["passed_by_engine"] is True and right[0]["mc"]["verdict"] == "pass"
    assert wrong[0]["passed_by_engine"] is False and found and wrong[0]["mc"]["verdict"] == "fail"
    assert wrong[0]["mc"]["confirm"]["verdict"] == "fail", "and shown again on as many fresh trials"


@pytest.mark.parametrize("most", [5, 40])
def test_a_tolerance_the_trials_cannot_resolve_is_not_decided_and_never_widened(tmp_path: Path, most: int) -> None:
    tight = {**RATE_CHECK, "tolerance": 0.001}
    _c, _p, right, found_right = _rate(tmp_path / "right", 0.05, tight, most_trials=most)
    _c, _p, wrong, found = _rate(tmp_path / "wrong", 0.10, tight, most_trials=most)
    record = right[0]["mc"]
    assert record["trials"] == most and record["verdict"] == "undecided"
    assert right[0]["passed_by_engine"] is None and right[0]["undecided"] is True and right[0]["limit"] == 0.001
    assert found_right and "not decided" in found_right[0]
    assert "not decided" in oc.analysis_note(right)
    if most == 40:
        assert wrong[0]["passed_by_engine"] is False and found, "a 2x bias is far outside three standard errors"


RARE = '''
import random

def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    return {"event": 1.0 if rng.random() < P else 0.0, "noise": rng.random()}
'''
RARE_CHECK = {"name": "rare_event_rate", "kind": "special_case", "check": "the rate of a rare event", "expected": 0.02,
              "tolerance": 0.01, "case": {"n": 1}, "measure": "event",
              "reference": "derivation: the event has probability 0.02 by construction"}


@pytest.mark.parametrize("p, passes", [(0.02, True), (0.04, False)])
def test_a_rare_event_that_did_not_happen_in_the_first_batch_is_not_judged_on_trial_0(
        tmp_path: Path, p: float, passes: bool) -> None:
    """20 trials of an event with probability 0.02 are all 0 two times in three. The simulation is random (another number
    it returns differs), so the check is sized from what a proportion at its expected value spreads and judged on the
    mean; a rate twice the expected one still fails."""
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(f"P = {p}\n" + RARE, encoding="utf-8")
    checks, problems, judged, found = _measure(root, [RARE_CHECK], mean_names=frozenset(), in_each_run=None,
                                               proportion_names=frozenset({"event"}))
    (j,) = judged
    assert j["mc"]["trials"] > 1000 and j["passed_by_engine"] is passes, j
    assert bool(found) is not passes and j["mc"]["verdict"] == ("pass" if passes else "fail")


def test_a_check_whose_trials_all_agree_is_judged_as_before(tmp_path: Path) -> None:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(
        "def run_trial(cell, trial_id, seed):\n    return {'x': 2.0 * cell['a']}\n", encoding="utf-8")
    check = {"name": "double", "kind": "special_case", "expected": 3.0, "tolerance": 1e-9, "case": {"a": 1.5},
             "measure": "x"}
    checks, problems, judged, found = _measure(root, [check], mean_names=frozenset(), in_each_run=None)
    assert not problems and not found and judged[0]["passed_by_engine"] is True
    assert "mc" not in checks[0] and "mc" not in judged[0], "deterministic: unchanged"


def test_a_check_is_read_on_a_mean_unless_it_says_per_trial_true() -> None:
    """A check that leaves ``per_trial`` unset is about the mean over trials, whatever its kind (the s1 bound
    ``max(0, fdr_bh - 0.04)`` is an FDR, a mean; one trial's proportion can be anything); only ``per_trial: true``
    makes it a rule of every trial. Fails on the reading that took an unset rule per trial."""
    assert "fdr_bh" in mc.mean_names(PROTOCOL)
    assert "per_trial" not in BOUND and BOUND["kind"] == "invariant", "the bound as the planner wrote it"
    assert mc.reads_a_mean(BOUND), "an unset per_trial on the graded s1 bound is the mean"
    assert mc.reads_a_mean(MEAN_BOUND) and mc.reads_a_mean({**BOUND, "per_trial": "false"})
    assert mc.reads_a_mean(ORACLES["bh_superset_of_bonferroni"]), "unset: the mean, whatever the kind"
    assert not mc.reads_a_mean({**ORACLES["bh_superset_of_bonferroni"], "per_trial": True}), "a per-trial count, said"
    assert not mc.reads_a_mean({**BOUND, "per_trial": True}), "per_trial: true always means every trial"
    assert mc.reads_a_mean(ORACLES["bonferroni_power_exact"]), "a special case is a number of the setting"
    assert not mc.reads_a_mean({**ORACLES["bonferroni_power_exact"], "per_trial": True})
    given = {"metrics": [{"id": "size", "estimand": "E[size | outbreak]", "kind": "mean", "unit": "a run",
                          "given": "outbreak"},
                         {"id": "outbreak", "estimand": "P(outbreak)", "kind": "proportion", "unit": "a run"}]}
    assert mc.mean_names(given) == frozenset({"outbreak"}), "a mean over a subset of the runs is not a plain mean"


# --- the rules, on numbers -------------------------------------------------------------------------------------------


def test_the_band_belongs_to_the_quantity_inside_a_bound_or_a_distance() -> None:
    assert mc.inner("max(0, fdr_bh - 0.04)") == ("fdr_bh - 0.04", "bound")
    assert mc.inner("max(x - 1, 0)") == ("x - 1", "bound")
    assert mc.inner("abs(a - b)") == ("a - b", "abs")
    assert mc.inner("max(a, b)") == ("max(a, b)", "")
    rows = [{"x": v} for v in (0.0, 0.1) * 50]
    got = mc.summarise(rows, "max(0, x - 0.04)")
    assert got["value"] == pytest.approx(0.01) and got["inner_mean"] == pytest.approx(0.01)
    sd = (sum((r["x"] - 0.05) ** 2 for r in rows) / 99) ** 0.5
    assert got["se"] == pytest.approx(sd / 10), "one name: its standard deviation over sqrt(n)"


def test_a_difference_of_two_paired_names_uses_their_covariance() -> None:
    rows = [{"a": v, "b": v + 0.5} for v in (0.0, 1.0) * 20]
    got = mc.summarise(rows, "a - b")
    assert got["value"] == pytest.approx(-0.5) and got["se"] == pytest.approx(0.0, abs=1e-9)


def test_the_trials_decide_a_check_only_when_three_standard_errors_put_it_on_one_side_of_its_tolerance() -> None:
    assert mc.decide(0.0565, 0.04, 0.01, 0.0025) is None, "0.0165 is outside 0.01 by less than 3 x 0.0025"
    assert mc.decide(0.0675, 0.04, 0.01, 0.0025) == "fail", "0.0275 - 0.0075 is outside"
    assert mc.decide(0.045, 0.04, 0.01, 0.0025) is None, "0.005 + 0.0075 does not fit inside 0.01"
    assert mc.decide(0.045, 0.04, 0.01, 0.001) == "pass"
    assert mc.decide(0.05, 0.05, 1e-14, 0.001) is None, "a tolerance of 0 is never widened"
    assert mc.decide(0.05, 0.05, 1e-14, 0.0) == "pass", "exactly equal, with no spread"
    # A bound max(0, X) expecting 0 is judged on its one side: X far below 0 passes.
    assert mc.decide(-0.03, 0.0, 0.01, 0.005, shape="bound") == "pass"
    assert mc.decide(0.03, 0.0, 0.01, 0.01, shape="bound") is None
    assert mc.decide(0.04, 0.0, 0.01, 0.005, shape="bound") == "fail"


def _outcomes(ones: int, n: int) -> list[dict[str, float]]:
    """``n`` trials of a 0/1 outcome, ``ones`` of them 1, in a random simulation (another number varies)."""
    return [{"hit": 1.0 if i < ones else 0.0, "wall": float(i)} for i in range(n)]


@pytest.mark.parametrize("means", [(), ("hit",)])
def test_a_0_1_outcome_is_judged_on_its_binomial_interval_at_every_number_of_trials(means: tuple[str, ...]) -> None:
    """Review pass 2, the rare-outcome corner: the uncertainty of a 0/1 outcome is never its sample spread (ten zeros
    have a spread of 0, which says nothing). Every 0/1 outcome of a random simulation is judged on its Wilson interval
    at the checks' three standard errors: ten zeros against 0.05 within 0.01 are not decided (their interval reaches
    about 0.47); 2000 zeros fail; 400 in 8000 pass. 200 in 4000 is not decided: at three standard errors the interval
    is ±0.0104, wider than the tolerance."""
    def verdict(ones: int, n: int) -> str | None:
        stat = mc.statistic(_outcomes(ones, n), "hit", means, 0.05, None, {"hit"})
        assert stat is not None and stat["binary"], stat
        return mc.mean_verdict(stat, 0.05, 0.01)

    assert verdict(0, 10) is None
    assert verdict(0, 2000) == "fail"
    assert verdict(400, 8000) == "pass"
    assert verdict(200, 4000) is None
    assert verdict(4000, 4000) == "fail"
    lo, hi = mc.wilson(0, 10)
    assert lo == 0.0 and 0.46 < hi < 0.48


def test_a_0_1_number_of_a_simulation_that_never_varies_is_judged_at_once() -> None:
    """A flag that is 1 in every trial of a simulation whose numbers never vary is a constant, as before; so is a
    distance that is exactly 0 in every trial of a random simulation and expected to be 0 (``test_b``)."""
    stat = mc.statistic([{"converged": 1.0}] * 10, "converged", (), 1.0)
    assert stat is not None and not stat.get("binary")
    assert mc.mean_verdict(stat, 1.0, 0.0) == "pass"
    zero = mc.statistic([{"gap": 0.0, "wall": float(i)} for i in range(10)], "gap", (), 0.0)
    assert zero is not None and not zero.get("binary") and mc.mean_verdict(zero, 0.0, 1e-9) == "pass"
    # Both values seen: an outcome when the plan declares a proportion, whatever is expected; else a number like any other.
    seen = mc.statistic(_outcomes(1, 10), "hit", (), 0.0, None, {"hit"})
    assert seen is not None and seen["binary"] and mc.mean_verdict(seen, 0.0, 0.01) is None
    undeclared = mc.statistic(_outcomes(1, 10), "hit", (), 0.0)
    assert undeclared is not None and not undeclared.get("binary") and "interval" not in undeclared


def test_a_declared_proportion_is_judged_on_its_binomial_interval_even_when_every_trial_gave_its_expected_value() -> None:
    """The protocol declares ``hit`` a proportion, and the check says it is 0 within 0.01. Twenty zeros are not a rate
    of 0 (a rate of 0.05 gives twenty zeros 36% of the time): not decided, where they passed at once. 2000 zeros put
    the Wilson bound (0.0045) inside the tolerance: a pass. With a tolerance of exactly 0 the claim is exact (never
    once), read as a constant. A number not declared a proportion (a distance exactly 0) keeps the constant reading."""
    declared = {"hit"}
    twenty = mc.statistic(_outcomes(0, 20), "hit", (), 0.0, 0.01, declared)
    assert twenty is not None and twenty["binary"] and mc.mean_verdict(twenty, 0.0, 0.01) is None
    many = mc.statistic(_outcomes(0, 2000), "hit", (), 0.0, 0.01, declared)
    assert many is not None and mc.mean_verdict(many, 0.0, 0.01) == "pass"
    ones = mc.statistic(_outcomes(20, 20), "hit", ("hit",), 1.0, 0.01, declared)
    assert ones is not None and ones["binary"] and mc.mean_verdict(ones, 1.0, 0.01) is None
    exact = mc.statistic(_outcomes(0, 20), "hit", (), 0.0, 0.0, declared)
    assert exact is not None and not exact.get("binary") and mc.mean_verdict(exact, 0.0, 0.0) == "pass"
    distance = mc.statistic([{"gap": 0.0, "wall": float(i)} for i in range(20)], "gap", (), 0.0, 0.0, declared)
    assert distance is not None and not distance.get("binary") and mc.mean_verdict(distance, 0.0, 0.0) == "pass"
    protocol = {"metrics": [{"id": "hit", "estimand": "P(hit)", "kind": "proportion", "unit": "a run"},
                            {"id": "wall", "estimand": "E[wall]", "kind": "mean", "unit": "a run"}]}
    assert mc.proportion_names(protocol) == frozenset({"hit"})


def test_whether_trials_repeat_is_read_from_the_plan_not_from_the_numbers_a_trial_returns() -> None:
    """A trial returns only ``{"hit": 0}``: nothing it returns varies, which once read a random simulation as
    deterministic and passed "0 within 0.01" at once. The plan says whether trials repeat: with 200 runs per setting
    the declared proportion is judged on its binomial interval (twenty zeros: not decided); with one run per setting
    (a deterministic study) it keeps the constant reading."""
    rows = [{"hit": 0.0}] * 20
    assert mc.repeats_trials({"runs_per_setting": 200}) is True
    assert mc.repeats_trials({"runs_per_setting": 1}) is False
    assert mc.repeats_trials({}) is None
    many = mc.statistic(rows, "hit", (), 0.0, 0.01, {"hit"}, repeated=True)
    assert many is not None and many["binary"] and mc.mean_verdict(many, 0.0, 0.01) is None
    once = mc.statistic(rows, "hit", (), 0.0, 0.01, {"hit"}, repeated=False)
    assert once is not None and not once.get("binary") and mc.mean_verdict(once, 0.0, 0.01) == "pass"


ONLY_HIT = '''
def run_trial(cell, trial_id, seed):
    return {"hit": 0.0}
'''


@pytest.mark.parametrize("runs, judged_at_once", [(200, False), (1, True)])
def test_a_trial_that_returns_only_its_0_1_outcome_is_judged_as_the_plan_repeats_it(
        tmp_path: Path, runs: int, judged_at_once: bool) -> None:
    """Through the measurement: ``run_trial`` returns only ``{"hit": 0}``, the protocol declares ``hit`` a proportion.
    With 200 runs per setting it runs past its first batch (no constant reading); with one, it is judged at once."""
    protocol = {"runs_per_setting": runs,
                "metrics": [{"id": "hit", "estimand": "P(hit)", "kind": "proportion", "unit": "a run"}]}
    check = {"name": "no_hits", "kind": "special_case", "expected": 0.0, "tolerance": 0.01, "case": {"n": 1},
             "measure": "hit", "reference": "derivation: never"}
    _c, problems, judged, _f = _plain(_synth(tmp_path, ONLY_HIT), [check], timeout_s=120,
                                      proportion_names=mc.proportion_names(protocol),
                                      repeated=mc.repeats_trials(protocol))
    (j,) = judged
    assert j["passed_by_engine"] is True, (j, problems)
    if judged_at_once:
        assert "mc" not in j or j["mc"].get("trials", 0) <= mc.PILOT_TRIALS
    else:
        assert j["mc"]["trials"] > mc.PILOT_TRIALS and j["mc"]["binomial_interval"][1] <= 0.01


ALL_ZERO = '''
import random

def run_trial(cell, trial_id, seed):
    return {"hit": 0.0, "wall": random.Random(seed).random()}
'''


def test_a_declared_proportion_reaches_the_check_through_the_measurement(tmp_path: Path) -> None:
    """The same rule when FI measures the check: an all-zero proportion expected 0 within 0.01 is run until its
    interval fits (hundreds of trials), not judged on its first batch."""
    check = {"name": "no_hits", "kind": "special_case", "expected": 0.0, "tolerance": 0.01, "case": {"n": 1},
             "measure": "hit", "reference": "derivation: never"}
    _c, problems, judged, _f = _plain(_synth(tmp_path, ALL_ZERO), [check], timeout_s=120,
                                      proportion_names=frozenset({"hit"}))
    (j,) = judged
    assert j["passed_by_engine"] is True and j["mc"]["trials"] > mc.PILOT_TRIALS, (j, problems)
    assert j["mc"]["binomial_interval"][1] <= 0.01


def test_the_paper_says_a_check_that_could_not_be_decided_was_not_decided_in_neutral_words() -> None:
    """An undecided check is said plainly as not decided and not validated against: neither a hint that the method is
    wrong nor a reassurance that it is right."""
    undecided = {"name": "bh_fdr_upper_bound", "expected": 0.0, "limit": 0.01, "tolerance": 0.01,
                 "tolerance_mode": "absolute", "case": {"m": 200, "pi1": 0.2}, "measure": "max(0, fdr_bh - 0.04)",
                 "measured": 0.0188, "by": ac.AUTOMATIC, "undecided": True,
                 "mc_words": "the mean over 20 trials, Monte Carlo error ±0.0098 (one standard error)"}
    text = ac.failing_disclosure({"status": ac.WENT_ON, "went_on": [undecided]})
    assert "not decided" in text and "not validated" in text, text
    assert "FAILED" not in text and "imply" not in text and "may be wrong" not in text, text
    broken = {**undecided, "undecided": False}
    assert "FAILED" in ac.failing_disclosure({"status": ac.WENT_ON, "went_on": [broken]})
    assert "not decided" in ac.gap(undecided) and "unconfirmed" in ac.gap(undecided)


# --- the review's probes: each a fault the check must not pass, or a cost it must not have ---------------------------

SLOW_RATE = '''
import random, time

def run_trial(cell, trial_id, seed):
    if SLEEP:
        time.sleep(SLEEP)
    rng = random.Random(seed)
    k = int(cell["k"])
    return {"rate": sum(rng.random() < P for _ in range(k)) / k}
'''


def _synth(tmp_path: Path, source: str) -> Path:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(source, encoding="utf-8")
    return root


def _plain(root: Path, oracles: list[dict[str, Any]], **kw: Any):
    kw.setdefault("mean_names", frozenset())
    kw.setdefault("in_each_run", None)
    return _measure(root, oracles, **kw)


@pytest.mark.parametrize("base", ["1", "2"])
def test_a5_a_tolerance_the_trials_cannot_resolve_in_the_time_is_not_decided_never_passed(
        tmp_path: Path, base: str) -> None:
    """P0-1. The true rate is 0.06, twice the plan's tolerance (0.005) from the expected 0.05, and the simulation is slow:
    the trials FI can run in the time cannot put three standard errors inside 0.005. That is not a pass at a wider
    tolerance: the check is not decided (or, if the trials do show the gap, failed), and never counts as validated."""
    tight = {**RATE_CHECK, "tolerance": 0.005, "case": {"k": 50}}
    root = _synth(tmp_path, "P = 0.06\nSLEEP = 0.05\n" + SLOW_RATE)
    checks, problems, judged, found = _plain(root, [tight], timeout_s=3, env={"FI_REPLICATE_SEED": base})
    (j,) = judged
    assert j["passed_by_engine"] is not True and oc.engine_passed(judged) == [], j
    assert found, "a check that is not a pass is a problem the gate sees"
    if j["passed_by_engine"] is None:
        assert j.get("undecided") is True and any("not decided" in f for f in found), (j, found)


def test_a_tolerance_of_0_on_a_random_mean_is_never_widened(tmp_path: Path) -> None:
    """P0-3(a): exact means exact. A random rate against a tolerance of 0 cannot pass."""
    exact = {**RATE_CHECK, "tolerance": 0.0}
    root = _synth(tmp_path, "P = 0.05\nSLEEP = 0\n" + SLOW_RATE)
    _c, _p, judged, found = _plain(root, [exact], timeout_s=20)
    assert judged[0]["passed_by_engine"] is not True and found, judged


DECAY = '''
import math, random

def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    x0 = rng.gauss(0.0, 1.0)
    exact = x0 * math.exp(-cell["k"] * 1.0)
    num = x0 * math.exp(-W * cell["k"] * 1.0)
    return {"x_num": num, "x_exact": exact}
'''
DECAY_CHECK = {"name": "matches_closed_form", "kind": "special_case",
               "check": "the integrator matches the closed form x0*exp(-k t) at t=1", "expected": 0.0,
               "tolerance": 0.01, "case": {"k": 1.0}, "measure": "abs(x_num - x_exact)",
               "reference": "derivation: dx/dt = -k x has x(t) = x0 exp(-k t)"}


@pytest.mark.parametrize("w", [1.5, 3.0])
def test_b_a_distance_between_two_numbers_of_each_trial_is_not_cancelled_by_averaging_them_first(
        tmp_path: Path, w: float) -> None:
    """P0-2. ``abs(x_num - x_exact)`` on a random initial condition: on the means the two cancel (x0 is symmetric), so
    a wrong decay rate passed. The names are not declared means: the formula is taken per trial and then averaged."""
    root = _synth(tmp_path, f"W = {w}\n" + DECAY)
    _c, problems, judged, found = _plain(root, [DECAY_CHECK], timeout_s=60)
    assert judged[0]["passed_by_engine"] is False and found, (judged, problems)
    assert judged[0]["value"] > 0.05


def test_b_the_right_decay_rate_passes_on_its_first_batch(tmp_path: Path) -> None:
    """P0-2 / P1-6. With the right rate the per-trial distance is 0 in every trial: judged at once, not run to 20000."""
    root = _synth(tmp_path, "W = 1.0\n" + DECAY)
    t0 = time.monotonic()
    checks, problems, judged, found = _plain(root, [DECAY_CHECK], timeout_s=60)
    assert judged[0]["passed_by_engine"] is True and not found, (judged, problems)
    assert (checks[0].get("mc") or {}).get("trials", 1) <= mc.PILOT_TRIALS and time.monotonic() - t0 < 15


FDP_AT_MOST_ONE = {"name": "fdp_at_most_one", "kind": "invariant", "check": "a false discovery proportion never exceeds 1",
                   "expected": 0, "tolerance": 0.0, "case": {"m": 200, "pi1": 0.2}, "measure": "max(0, fdr_bh - 1)",
                   "reference": "derivation: V <= R, so V/max(R,1) <= 1 in every repeat"}


@pytest.mark.parametrize("planted", [False, True])
def test_c_an_invariant_on_a_declared_mean_is_judged_on_every_trial(tmp_path: Path, planted: bool) -> None:
    """A rule each trial keeps, on a name the plan declares a mean (``fdr_bh``), says ``per_trial: true`` and is then
    never averaged: FDP + 1.2 in most trials fails, as it did on one trial before. (Unset, a check is about the mean.)"""
    edits = {'out["fdr_" + s] = float(fdp)': 'out["fdr_" + s] = float(fdp) + (1.2 if V >= 1 else 0.0)'} if planted else None
    _c, problems, judged, found = _measure(_quest(tmp_path, simulate=edits), [{**FDP_AT_MOST_ONE, "per_trial": True}], timeout_s=60)
    assert judged[0]["passed_by_engine"] is (not planted), (judged, problems, found)
    if planted:
        assert judged[0]["value"] >= 0.2 and found


TWO = '''
import random

def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    a = sum(rng.random() < 0.3 for _ in range(50))
    b = a + BUG
    return {"count_a": float(a), "count_b": float(b)}
'''
TWO_CHECK = {"name": "two_counts_agree", "kind": "second_implementation", "check": "two counters agree",
             "expected": 0, "tolerance": 0.0, "case": {"n": 1}, "measure": "abs(count_a - count_b)",
             "reference": "second implementation: an independent counter"}


@pytest.mark.parametrize("bug, passes", [("0", True), ("rng.choice((-1, 1))", False)])
def test_d_two_implementations_that_disagree_by_one_in_each_trial_fail_at_a_tolerance_of_0(
        tmp_path: Path, bug: str, passes: bool) -> None:
    """Both counts are declared means, yet +1 in one trial and -1 in another is a disagreement in every trial: said
    ``per_trial: true``, it is never averaged away, and a tolerance of 0 is never widened."""
    root = _synth(tmp_path, TWO.replace("BUG", bug))
    _c, problems, judged, found = _plain(root, [{**TWO_CHECK, "per_trial": True}], timeout_s=60,
                                         mean_names=frozenset({"count_a", "count_b"}))
    assert judged[0]["passed_by_engine"] is passes, (judged, problems)
    assert bool(found) is not passes


@pytest.mark.parametrize("rep", [0, 1])
def test_e_a_real_bias_on_a_fast_simulation_is_decided_as_a_failure(tmp_path: Path, rep: int) -> None:
    """P1-4. A 30% bias (0.065 against 0.05, tolerance 0.01) with time left: FI keeps adding trials until the trials
    decide it, and it fails as a fault (sent to repair), not as 'within the error'."""
    root = _synth(tmp_path, f"P = 0.065\nSLEEP = 0\n" + SLOW_RATE.replace("random.Random(seed)",
                                                                           f"random.Random(seed + {rep} * 7919)"))
    _c, problems, judged, found = _plain(root, [RATE_CHECK], timeout_s=120)
    (j,) = judged
    assert j["passed_by_engine"] is False and found, (j, problems)
    assert not j.get("within_error") and not j.get("undecided"), j
    assert "not decided" not in " ".join(found)


@pytest.mark.asyncio
async def test_e_the_gate_sends_a_biased_random_simulation_to_repair(tmp_path: Path) -> None:
    """P1-4, through the gate: the biased rate is a fault, so the script is repaired (here to the right rate) and the
    check then passes."""
    from core.engine import Engine
    from tests.test_known_answer_self_checks import _config, _gate, _Model, _record

    right = "P = 0.05\nSLEEP = 0\n" + SLOW_RATE
    engine = Engine(_config(tmp_path))
    model = _Model(recompute={"expected": 0.05, "how": "a level-0.05 test"}, repair_code=right)
    engine._client = model
    await _gate(engine, [RATE_CHECK], "P = 0.065\nSLEEP = 0\n" + SLOW_RATE)
    record = _record(engine)
    assert model.repairs, "a decided failure goes to repair"
    assert record["status"] == "ok", record.get("problems")


#: Every tenth trial on the case of ``mean_wait`` (``b``) crashes, so its trials do not decide it; ``double`` is
#: deterministic and gives ``YVALUE``.
SOME_CRASH = '''
import random

def run_trial(cell, trial_id, seed):
    if "b" in cell and trial_id % 10 == 3:
        raise OverflowError("blew up")
    return {"y": YVALUE, "x": random.Random(seed).expovariate(1.0)}
'''
WAIT = {"name": "mean_wait", "kind": "special_case", "expected": 1.0, "tolerance": 0.2, "case": {"b": 1},
        "measure": "x", "reference": "derivation: an exponential with rate 1 has mean 1"}
DOUBLE = {"name": "double", "kind": "special_case", "expected": 2.0, "tolerance": 1e-9, "case": {"a": 1},
          "measure": "y", "reference": "derivation: 2 * 1"}


@pytest.mark.asyncio
async def test_the_gate_asks_no_repair_for_a_check_its_trials_did_not_decide(tmp_path: Path) -> None:
    """Review pass 2, P1-1: the only problem is a check its trials did not decide. It is set aside, not the script's to
    fix: no repair is asked for (its "was not decided" sentence was left in what the repair was told to fix)."""
    from core.engine import Engine
    from tests.test_known_answer_self_checks import _config, _gate, _Model, _record

    engine = Engine(_config(tmp_path))
    model = _Model()
    engine._client = model
    await _gate(engine, [WAIT], SOME_CRASH.replace("YVALUE", "2.0"))
    record = _record(engine)
    judged = {j["name"]: j for j in record["attempts"][-1]["judged"]}
    assert judged["mean_wait"].get("undecided"), judged
    assert model.repairs == [], "no repair is asked for a check the trials did not decide"
    assert len(record["attempts"]) == 1 and record["status"] != "ok"


@pytest.mark.asyncio
async def test_a_repair_is_kept_when_a_check_its_trials_had_not_decided_passes_after_it(tmp_path: Path) -> None:
    """Review pass 2, P1-2: ``double`` fails and is repaired; the repair also stops the crashes, so ``mean_wait``, not
    decided before, now passes. That is a decided pass, not a check bent by the repair: the repair is kept (the guard
    put the old code back, and ``double`` failed again)."""
    from core.engine import Engine
    from tests.test_known_answer_self_checks import _config, _gate, _Model, _record

    fixed = SOME_CRASH.replace("YVALUE", "2.0").replace('"b" in cell and ', "False and ")
    engine = Engine(_config(tmp_path))
    model = _Model(recompute={"expected": 2.0, "how": "2 * 1"}, repair_code=fixed)
    engine._client = model
    await _gate(engine, [DOUBLE, WAIT], SOME_CRASH.replace("YVALUE", "3.0"))
    record = _record(engine)
    judged = {j["name"]: j for j in record["attempts"][-1]["judged"]}
    assert model.repairs, "the failing check is repaired"
    assert judged["double"]["passed_by_engine"] is True, judged["double"]
    assert judged["mean_wait"]["passed_by_engine"] is True, judged["mean_wait"]
    assert record["status"] == "ok", record.get("problems")
    assert "False and" in (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


DET = '''
import time

def run_trial(cell, trial_id, seed):
    time.sleep(0.01)
    return {"x": 2.0 * cell["a"], "wall": time.perf_counter()}
'''


def test_f_a_number_that_is_the_same_in_every_trial_is_judged_at_once(tmp_path: Path) -> None:
    """P1-6. The check's own number does not move; another number the simulation returns (a clock) does. Judged on the
    first batch, not run to the time limit."""
    check = {"name": "double", "kind": "special_case", "expected": 3.0, "tolerance": 1e-9, "case": {"a": 1.5},
             "measure": "x", "reference": "derivation: 2*1.5"}
    t0 = time.monotonic()
    checks, problems, judged, found = _plain(_synth(tmp_path, DET), [check], timeout_s=40)
    assert judged[0]["passed_by_engine"] is True and not found, (judged, problems)
    assert time.monotonic() - t0 < 8 and (checks[0].get("mc") or {}).get("trials", 1) <= mc.PILOT_TRIALS


FIRST_TWO = '''
import random

def run_trial(cell, trial_id, seed):
    if trial_id < 2:
        return {"hits": 2.0}
    return {"hits": float(sum(random.Random(seed).random() < 0.75 for _ in range(2)))}
'''


def test_two_equal_trials_of_a_random_number_are_not_taken_for_a_constant(tmp_path: Path) -> None:
    """Review pass 2, P1-3 (input M): the number is random (its mean is 1.5, the check expects 2 within 0.3), but the
    only two trials there was time for both gave 2. Fewer than MIN_TRIALS trials that agree do not show a constant: the
    check is not decided. It was judged at once on trial 0, and passed."""
    check = {"name": "mean_hits", "kind": "special_case", "expected": 2.0, "tolerance": 0.3, "case": {"n": 1},
             "measure": "hits", "reference": "derivation: two hits"}
    _c, problems, judged, found = _plain(_synth(tmp_path, FIRST_TWO), [check], timeout_s=60, most_trials=2)
    (j,) = judged
    assert j["passed_by_engine"] is None and j.get("undecided"), (j, problems)
    assert j["mc"]["why"] == "most_trials" and j["mc"]["trials"] == 2, j["mc"]
    assert "mean_hits" not in oc.engine_passed(judged) and any("was not decided" in f for f in found), found


CRASH = '''
import random

def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    x = rng.expovariate(1.0 / SCALE)
    if trial_id > 0 and x > 3.0:
        raise OverflowError("blew up")
    return {"x": x}
'''


def test_g_trials_that_failed_are_never_dropped_into_a_pass(tmp_path: Path) -> None:
    """P1-5. The mean is 2 against an expected 1; the trials with a large value crash (about a fifth of them). The mean
    of the others must not pass: more than a small share failed, and the check says how many."""
    check = {"name": "mean_wait", "kind": "special_case", "expected": 1.0, "tolerance": 0.2, "case": {"n": 1},
             "measure": "x", "reference": "derivation: an exponential with rate 1 has mean 1"}
    _c, problems, judged, found = _plain(_synth(tmp_path, "SCALE = 2.0\n" + CRASH), [check], timeout_s=60)
    (j,) = judged
    assert j["passed_by_engine"] is not True and found, (j, problems)
    assert any("trials" in f and "failed" in f for f in found), found


ONE_LOST = '''
import random

def run_trial(cell, trial_id, seed):
    if trial_id == 7:
        LOSE
    return {"x": random.Random(seed).expovariate(1.0)}
'''


def test_a_check_with_any_failed_trial_is_never_a_pass(tmp_path: Path) -> None:
    """Review pass 2, P0-2: one trial of hundreds raises. The others' mean is right, but a mean of the trials that
    survived is not the case's mean (a wrong simulation whose largest draws crash passed so): the check is not decided,
    and says how many trials failed. It is never a pass. (A trial that ran to the end without a value is not a failed one:
    tests/test_trials_without_a_value.py.)"""
    lost = 'raise OverflowError("blew up")'
    check = {"name": "mean_wait", "kind": "special_case", "expected": 1.0, "tolerance": 0.2, "case": {"n": 1},
             "measure": "x", "reference": "derivation: an exponential with rate 1 has mean 1"}
    _c, problems, judged, found = _plain(_synth(tmp_path, ONE_LOST.replace("LOSE", lost)), [check], timeout_s=60)
    (j,) = judged
    assert j["passed_by_engine"] is None and j.get("undecided"), (j, problems)
    assert j["mc"]["why"] == "failed_trials" and j["mc"]["failed_trials"] == 1, j["mc"]
    assert any("was not decided" in f and f"1 of {j['mc']['started']} trials" in f for f in found), found
    assert "mean_wait" not in oc.engine_passed(judged)


def test_any_failed_trial_leaves_a_pass_undecided_and_more_than_half_fails() -> None:
    assert mc.failed_share_verdict(1, 10_000, "pass") == ("undecided", "failed_trials")
    assert mc.failed_share_verdict(1, 10_000, None) == ("undecided", "failed_trials")
    assert mc.failed_share_verdict(1, 10_000, "fail") == ("fail", "")
    assert mc.failed_share_verdict(6, 10, "pass") == ("fail", "failed_trials")
    assert mc.failed_share_verdict(0, 10, "pass") == ("pass", "")


# --- not decided is never validated --------------------------------------------------------------------------------


def test_a_check_its_trials_could_not_decide_is_not_validated_anywhere() -> None:
    """P0-1, downstream: a check the trials could not decide is not in ``engine_passed``, is a problem the gate sees,
    can be gone on with as unconfirmed, and is said as not decided."""
    oracle = {**RATE_CHECK, "tolerance": 0.005, "case": {"k": 50}}
    record = {"read_as": "mean", "varies": True, "trials": 57, "se": 0.0042, "verdict": "undecided",
              "why": "time"}
    reported = {"checks": [{"name": "null_rate", "value": 0.0533, "measured_by": "engine", "mc": record}],
                "engine_measured": True}
    judged = oc.judged([oracle], reported)
    (j,) = judged
    assert j["passed_by_engine"] is None and j["undecided"] is True, j
    assert oc.engine_passed(judged) == [] and oc.not_passed(judged) == ["null_rate"]
    found = oc.problems([oracle], reported, 0)
    assert len(found) == 1 and "not decided" in found[0], found
    offered, why = ac.offer(found, [oracle], judged)
    assert offered and offered[0]["undecided"] is True, why
    (entry,) = ac.went_on_entries(found, [oracle], judged)
    assert entry["undecided"] is True
    note = oc.analysis_note(judged)
    assert "not decided" in note and "passed" not in note.split("null_rate", 1)[1].split("\n", 1)[0]


def test_a_hidden_check_its_trials_could_not_decide_is_a_gap_not_a_pass(tmp_path: Path) -> None:
    """P0-1, the hidden check: a case not decided at a setting the code never saw is ``undecided``, not passed, and the
    evidence names it as a gap."""
    import random

    from core import hidden_check as hc

    bound = {"name": "rate_at_most_q", "kind": "invariant", "check": "the rate stays at most 0.05 on average",
             "per_trial": False, "expected": 0, "tolerance": 0.002, "case": {"k": 100},
             "measure": "max(0, rate - 0.05)", "reference": "derivation: a level-0.05 test"}
    # The rate is a declared proportion, so the bound is on the rate's mean (the formula on the mean).
    protocol = {"grid": {"k": [100, 200]}, "oracles": [bound],
                "metrics": [{"id": "rate", "estimand": "P(reject)", "kind": "proportion", "unit": "a run"}]}
    assert mc.mean_names(protocol) == frozenset({"rate"})
    root = _synth(tmp_path, "P = 0.05\nSLEEP = 0.02\n" + SLOW_RATE)
    record = asyncio.run(hc.run(SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, protocol,
                                timeout_s=3, env={}, engine_callable=True, rng=random.Random(1)))
    (case,) = record["cases"]
    assert case["passed"] is None and case["undecided"] is True and record["status"] == "not_decided", record
    sha = hc.write(root, record)
    written = [{"sha256": sha, "status": record["status"], "code_sha256": record.get("code_sha256"),
                "checks_key": record.get("checks_key")}]
    gaps = hc.evidence_gaps(root, protocol, written)
    assert any("was not decided at a setting the code never saw" in g for g in gaps), gaps


def test_the_stop_card_does_not_lean_either_way_on_a_check_that_was_not_decided() -> None:
    """An undecided check says nothing about which side is wrong: FI's look points to neither the check nor the
    script (the old within-the-error entry pointed to the tolerance, so the card leaned towards the check)."""
    from core import oracle_card, oracle_triage

    oracle = {**RATE_CHECK, "tolerance": 0.005, "case": {"k": 50}}
    judged = {"name": "null_rate", "value": 0.0533, "undecided": True,
              "mc": {"read_as": "mean", "trials": 57, "se": 0.0042, "verdict": "undecided", "why": "time",
                     "started": 57}}
    entry = oracle_triage.trials_entry(oracle, judged)
    assert entry["verdict"] == "undecided" and entry["points_to"] == ""
    assert "not decided" in entry["cause"]["text"]
    assert oracle_card.leaning([{"id": "null_rate", "status": "failed"}], [entry], []) == "unclear"


def test_quality_md_names_a_check_that_was_not_decided(tmp_path: Path) -> None:
    """P0-1, QUALITY.md: the gate's "was not decided" problem is listed as a known-answer problem left out."""
    from core import quality_report as qr
    from tests.test_quality_report import _audit, _stage, _w

    oracle = {**RATE_CHECK, "tolerance": 0.005, "case": {"k": 50}}
    record = {"read_as": "mean", "varies": True, "trials": 57, "se": 0.0042, "verdict": "undecided", "why": "time",
              "started": 57}
    reported = {"checks": [{"name": "null_rate", "value": 0.0533, "measured_by": "engine", "mc": record}],
                "engine_measured": True}
    found = oc.problems([oracle], reported, 0)
    root = tmp_path / "q"
    _audit(root, [{"kind": "check_result", "check": "oracle", "status": "went_on_failing", "problems": found}])
    _w(root / "paper" / "paper.md", "x")
    items = _stage(qr.build(root), "run")["problems"]["items"]
    assert any("not decided" in i["text"] and i["status"] == "left out" for i in items), items


# --- time and seeds -------------------------------------------------------------------------------------------------


def test_the_checks_share_one_time_budget(tmp_path: Path) -> None:
    """P1-6. Two checks that cannot be decided in the time do not each take the whole of it."""
    tight = {**RATE_CHECK, "tolerance": 0.001}
    other = {**tight, "name": "null_rate_again"}
    root = _synth(tmp_path, "P = 0.05\nSLEEP = 0.02\n" + SLOW_RATE)
    t0 = time.monotonic()
    _c, _p, judged, _f = _plain(root, [tight, other], timeout_s=6)
    assert time.monotonic() - t0 < 10, "about 6 s in all, not 6 s per check"
    assert all(j["passed_by_engine"] is not True for j in judged)


# The count is kept outside the quest folder: every case runs from a copy of code/ outside it (core/outside_run.py), and a
# file the copy writes at the top of the quest is brought back as written in that one run, not added to.
COUNTED = '''
import random

def run_trial(cell, trial_id, seed):
    import os as _os, uuid as _uuid
    _os.makedirs(CALLS, exist_ok=True)
    with open(_os.path.join(CALLS, f"{seed}-{_uuid.uuid4().hex}"), "w") as fh:
        fh.write("x")
    rng = random.Random(seed)
    return {"rate": sum(rng.random() < 0.05 for _ in range(100)) / 100}
'''


def _calls(root: Path) -> list[str]:
    """The seed of each trial run so far, one entry a run."""
    path = root.parent / "calls.txt"
    return [p.name.split("-")[0] for p in path.iterdir()] if path.is_dir() else []


def test_two_checks_on_one_case_share_their_trials_in_one_run_of_the_checks_and_never_across_runs(
        tmp_path: Path) -> None:
    """Two checks on the same case, in one run of the checks, share its trials (each trial is run once). A second run of
    the checks runs them again: trials are never kept from one run of the checks to the next, since no key can name
    everything a trial reads (a data file, an environment variable, an installed package)."""
    root = _synth(tmp_path, f"CALLS = {str(tmp_path / 'calls.txt')!r}\n" + COUNTED)
    _c, _p, alone, _f = _plain(root, [RATE_CHECK], timeout_s=60)
    once = _calls(root)
    assert len(once) == len(set(once)) >= mc.PILOT_TRIALS
    two = [RATE_CHECK, {**RATE_CHECK, "name": "null_rate_again", "measure": "rate * 1.0"}]
    _c, _p, both, _f = _plain(root, two, timeout_s=60)
    twice = [s for s in set(once) if _calls(root).count(s) == 2]
    assert len(twice) >= mc.PILOT_TRIALS, "the second run of the checks runs its trials again"
    assert max(Counter(_calls(root)).values()) == 2, "and the two checks share them"
    assert both[0]["value"] == both[1]["value"]


STALE = '''
import json, os, random
from pathlib import Path

def run_trial(cell, trial_id, seed):
    params = Path("data") / "params.json"
    p = json.loads(params.read_text())["p"] if params.is_file() else float(os.environ.get("MY_P", "0.05"))
    rng = random.Random(seed)
    return {"rate": sum(rng.random() < p for _ in range(100)) / 100}
'''


@pytest.mark.parametrize("changed", ["a data file", "an environment variable"])
def test_a_simulation_whose_input_changed_is_run_again_not_read_from_earlier_trials(tmp_path: Path, changed: str) -> None:
    """Review pass 2, P0-1 (input J): the simulation reads its rate from ``data/params.json`` (outside ``code/``) or an
    environment variable that is not FI's. Right (0.05), the check passes; changed to 0.20, the check is measured again
    and fails. It was read from the trials kept from the first run, and passed."""
    root = _synth(tmp_path, STALE)
    params = root / "data" / "params.json"
    if changed == "a data file":
        params.parent.mkdir(parents=True)
        params.write_text('{"p": 0.05}', encoding="utf-8")
    _c, problems, judged, _f = _plain(root, [RATE_CHECK], timeout_s=60)
    assert judged[0]["passed_by_engine"] is True, (judged, problems)
    env = None
    if changed == "a data file":
        params.write_text('{"p": 0.20}', encoding="utf-8")
    else:
        env = {"MY_P": "0.20"}
    _c, problems, judged, found = _plain(root, [RATE_CHECK], timeout_s=60, env=env)
    assert judged[0]["passed_by_engine"] is False and found, (judged, problems)


ECHO = '''
def run_trial(cell, trial_id, seed):
    return {"seed": float(seed), "x": float(seed % 7)}
'''


def test_a_paired_design_gives_the_check_the_seeds_of_the_reported_trials(tmp_path: Path) -> None:
    """P2. A paired study runs trial t of every setting on the same seed (``key=""``); the check's trials use the same."""
    root = _synth(tmp_path, ECHO)
    outcomes = asyncio.run(trial_runner.run_case_trials(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", cell={"n": 3},
        trials=[0, 1, 2], timeout_s=60, env={"FI_REPLICATE_SEED": "5"}, paired=True))
    rows = outcomes[0]
    assert [r["seed"] for r in rows] == [float(trial_runner.trial_seed(5, "", t)) for t in range(3)]


# --- a simulation that is slow to load and quick to run: a process runs trials for as long as it took to load ----------

SLOW_TO_LOAD = '''
import random, time

time.sleep(1.0)  # a large library

def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    return {"size": SCALE * (200.0 if rng.random() < 0.05 else rng.random())}
'''
MEAN_SIZE = {"name": "mean_size", "kind": "special_case", "expected": 10.475, "tolerance": 3.0, "case": {"n": 3},
             "measure": "mean(size)"}


@pytest.mark.parametrize("scale, passes", [("1.0", True), ("0.5", False), ("1.8", False)])
def test_a_mean_carried_by_rare_large_values_is_judged_on_many_trials_of_a_simulation_slow_to_load(
        tmp_path: Path, monkeypatch, scale: str, passes: bool) -> None:
    """A real study: a millisecond a trial, four seconds to start a process, and a check judged on 96 trials that held none of the
    rare large outcomes: a correct simulation failed, 3.7 for an expected 10. Here some two thousand trials are needed, and
    the check has them after its first start, or its second when it fails (which must show again on fresh trials)."""
    steps, run = [], trial_runner.run_case_trials

    async def counted(*args, **kwargs):
        steps.append(len(kwargs["trials"]))
        return await run(*args, **kwargs)

    monkeypatch.setattr(trial_runner, "run_case_trials", counted)
    root = _synth(tmp_path, SLOW_TO_LOAD.replace("SCALE", scale))
    checks, problems, judged, found = _plain(root, [MEAN_SIZE], timeout_s=60)
    assert judged[0]["passed_by_engine"] is passes and bool(found) is not passes, (judged, problems)
    assert checks[0]["mc"]["trials"] > 500 and len(steps) <= 2, (checks[0]["mc"], steps)


@pytest.mark.parametrize("expected, passes", [(7.5, True), (7.0, False)])
def test_a_number_that_moves_only_after_the_first_batch_is_no_constant(tmp_path: Path, expected: float, passes: bool) -> None:
    """The first twenty trials all give 7 and one in a hundred gives 57: judged as a constant, 7, the right expected value
    failed and the wrong one passed, although the same process had run thousands of trials that say 7.5."""
    root = _synth(tmp_path, SLOW_TO_LOAD.replace("SCALE * (200.0 if rng.random() < 0.05 else rng.random())",
                                                 "57.0 if trial_id >= 20 and rng.random() < 0.01 else 7.0"))
    check = {**MEAN_SIZE, "expected": expected, "tolerance": 0.2, "measure": "size"}
    checks, problems, judged, _found = _plain(root, [check], timeout_s=60)
    assert judged[0]["passed_by_engine"] is passes and checks[0]["mc"]["varies"] is True, (judged, problems)


def _asked(root: Path, trials: list[int], **kw: Any) -> tuple[list[dict[str, Any]], int]:
    rows, why, failed, started = asyncio.run(trial_runner.run_case_trials(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", cell={"n": 3},
        trials=trials, timeout_s=60, **kw))
    assert not why and not failed
    return rows, started


def test_a_process_goes_on_past_the_trials_asked_only_while_they_cost_less_than_loading_did(tmp_path: Path) -> None:
    root = _synth(tmp_path, ECHO.replace("def run_trial", "import time\n\ndef run_trial").replace(
        "    return", "    time.sleep(0.5)\n    return"))
    assert _asked(root, [0, 1], up_to=40)[1] == 2  # two trials took longer than loading: no more of them
    (root / "code" / "simulate.py").write_text(ECHO.replace("def", "import time\ntime.sleep(1.0)\n\ndef", 1), encoding="utf-8")
    assert _asked(root, [0, 1])[1] == 2  # asked for two, and given two, unless more are allowed
    store: dict[str, Any] = {}
    rows, started = _asked(root, [0, 1], up_to=40, store=store)
    assert started == 40 and [r["seed"] for r in rows[:2]] == [r["seed"] for r in _asked(root, [0, 1])[0]]
    # all of them held already: read from there, with no process started (the simulation is gone)
    (root / "code" / "simulate.py").unlink()
    assert _asked(root, [0, 1, 2], up_to=80, store=store) == (rows, 40)


# --- the s1 bound, as the plan wrote it and as the plan should write it ---------------------------------------------


def test_the_s1_bound_as_frozen_is_about_the_mean_and_passes_correct_code(tmp_path: Path) -> None:
    """The bound as the s1 plan froze it (kind ``invariant``, no ``per_trial``) is about the mean FDR: the correct
    simulation passes it (read per trial it failed: trial 0's false discovery proportion was 1/17 against a bound of
    0.04), it is judged on the mean, and ``per_trial: true`` still makes it a rule of every trial."""
    assert "per_trial" not in BOUND
    checks, problems, judged, found = _measure(_quest(tmp_path), [BOUND], timeout_s=60)
    assert judged[0]["passed_by_engine"] is True and not found, (judged, problems)
    assert checks[0]["mc"]["read_as"] == "mean"


# --- the plan is asked once whether a check on an average holds in every trial or on average --------------------------

#: The words of the request (core/plan.py::PART_RULES["per_trial"]).
READING_ASK = "does it hold in every single trial, or only on average over trials?"


class _PlanModel:
    """The plan step's model: each request for parts is answered with the next of ``answers`` (a dict), and kept."""

    def __init__(self, answers: list[dict[str, Any]]) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []

    async def chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        self.asked.append(prompt)
        return json.dumps(self.answers.pop(0) if self.answers else {})

    async def aclose(self) -> None:
        return None


def _s1_plan(tmp_path: Path, answers: list[dict[str, Any]]):
    """An engine whose plan.md holds the s1 protocol as the planner wrote it (the bound with no ``per_trial``)."""
    from core import plan
    from core.engine import Engine
    from tests.test_known_answer_self_checks import _config

    engine = Engine(_config(tmp_path))
    model = _PlanModel(answers)
    engine._client = model
    protocol = {k: PROTOCOL[k] for k in ("grid", "in_each_run", "metrics", "thresholds")}
    protocol["oracles"] = [dict(o) for o in PROTOCOL["oracles"]]
    design = {"hypothesis": "BH keeps its FDR at pi0*q", "protocol": protocol}
    text = plan.render(engine.config.topic, {}, design)
    plan.plan_path(engine.quest_root).write_text(text, encoding="utf-8")
    plan.record_version(engine.quest_root, text, by="user")
    return engine, model


def _plan_checks(engine: Any) -> dict[str, dict[str, Any]]:
    design, _sha = engine._design_from_plan()
    return {o["name"]: o for o in design["protocol"]["oracles"]}


def test_the_checks_on_a_declared_average_with_no_reading_are_the_ones_asked_about() -> None:
    """The s1 protocol as frozen: the bound (an invariant on ``fdr_bh``) uses a number the protocol declares as an
    average over trials and says nothing of how it holds; a check that says it is not. A check of a quantity (the
    Bonferroni power, a special case on ``power_bonferroni``) is read on the mean already and is not asked about:
    ``per_trial: true`` would only make a random quantity a rule of every trial (review pass 2, P2)."""
    cased = [o["name"] for o in PROTOCOL["oracles"] if o.get("case") and o.get("measure")]
    assert mc.unsaid_reading(PROTOCOL) == cased and "bh_fdr_upper_bound" in cased
    # A reading the plan volunteered while writing it is not an answer to the question: still unsaid.
    assert mc.unsaid_reading({**PROTOCOL, "oracles": S1_CHECKS}) == cased
    every = [{**o, "per_trial": True} for o in PROTOCOL["oracles"]]
    assert mc.unsaid_reading({**PROTOCOL, "oracles": every}) == cased
    # Answered to the focused question: not asked again.
    answered = [{**o, "per_trial": False, mc.ASKED_KEY: True} for o in PROTOCOL["oracles"]]
    assert mc.unsaid_reading({**PROTOCOL, "oracles": answered}) == []
    # A study that runs one trial per setting has nothing to ask.
    assert mc.unsaid_reading({**PROTOCOL, "runs_per_setting": 1, "min_runs_per_setting": 1}) == []
    assert mc.unsaid_reading(None) == []


def test_a_volunteered_reading_on_a_check_of_a_quantity_is_not_an_answer() -> None:
    """The fault: a plan wrote ``per_trial: true`` on checks whose own definition is a mean (a mean squared standardised
    error, a coverage fraction), so each was judged on its worst trial and failed. The old code asked about no
    check of a quantity and took the volunteered flag; now the flag counts for nothing until the question is answered."""
    quantity = {"name": "coverage", "kind": "special_case", "case": {"n": 20}, "measure": "covered", "per_trial": True,
                "expected": 0.95, "tolerance": 0.06}
    protocol = {"runs_per_setting": 200, "oracles": [quantity]}
    assert mc.unsaid_reading(protocol) == ["coverage"]
    answered = {**quantity, "per_trial": False, mc.ASKED_KEY: True}
    assert mc.unsaid_reading({**protocol, "oracles": [answered]}) == [] and mc.reads_a_mean(answered)
    kept_true = {**quantity, mc.ASKED_KEY: True}  # the known positive: answered "every trial" stays a worst-trial rule
    assert mc.unsaid_reading({**protocol, "oracles": [kept_true]}) == [] and not mc.reads_a_mean(kept_true)


@pytest.mark.asyncio
async def test_the_plan_is_asked_once_and_the_s1_bound_ends_up_declared_on_the_average_in_the_frozen_protocol(
        tmp_path: Path) -> None:
    """The s1 false stop does not hang on the planner remembering a field: at plan time FI asks the plan's model, once,
    whether each such check holds in every single trial or only on average, takes ONLY ``per_trial`` from the answer
    (a changed tolerance or expected value is not taken), and the frozen protocol carries it."""
    from core import frozen_protocol as frozen

    engine, model = _s1_plan(tmp_path, [{"protocol": {"oracles": [
        {"name": "bh_fdr_upper_bound", "per_trial": False, "tolerance": 0.5, "expected": 7},
        {"name": "bonferroni_power_exact", "per_trial": True},  # a quantity, not asked about: not taken
        {"name": "bh_superset_of_bonferroni", "per_trial": False},  # not asked about: not taken
    ]}}])
    state = {"topic": engine.config.topic, "iteration": 0}
    design, sha = engine._design_from_plan()
    await engine._ask_plan_for_the_parts(state, design, sha)
    assert len(model.asked) == 1
    assert READING_ASK in model.asked[0]
    # The s1 plan's metric definitions ride in the same request; its opening says both.
    assert "has also not yet said, for its known-answer checks, whether each holds in every single trial or only on average" in model.asked[0]
    assert "'bh_fdr_upper_bound'" in model.asked[0] and "has not been asked whether" in model.asked[0]
    checks = _plan_checks(engine)
    assert checks["bh_fdr_upper_bound"]["per_trial"] is False and checks["bh_fdr_upper_bound"][mc.ASKED_KEY] is True
    # Every check run on a case of its own is asked about, a quantity too: its answer is taken and marked answered.
    answered = [c for c in checks.values() if c.get(mc.ASKED_KEY)]
    assert sorted(c["per_trial"] for c in answered) == [False, False, True]  # the three answers, a quantity's included
    for key in ("tolerance", "expected", "measure", "kind"):
        assert checks["bh_fdr_upper_bound"].get(key) == BOUND.get(key), key
    left = mc.unsaid_reading(engine._design_from_plan()[0]["protocol"])
    assert len(left) == len(checks) - 3  # the checks the answer left out are still unsaid
    # Asked again (the design step of the same run): nothing is left to ask, and nothing is asked.
    design, sha = engine._design_from_plan()
    await engine._ask_plan_for_the_parts(state, design, sha)
    assert len(model.asked) == 1
    engine._freeze_protocol_if_due({"iteration": 0})
    frozen_bound = {o["name"]: o for o in frozen.protocol_of(engine.quest_root)["oracles"]}["bh_fdr_upper_bound"]
    assert frozen_bound["per_trial"] is False and mc.reads_a_mean(frozen_bound)
    assert frozen_bound[mc.ASKED_KEY] is True, "the frozen protocol keeps that the question was answered"


@pytest.mark.asyncio
async def test_an_answer_that_does_not_say_leaves_the_check_judged_on_every_trial_and_is_not_asked_again(
        tmp_path: Path) -> None:
    """The answer names the checks and says nothing of how they hold: nothing is taken, FI never guesses, the bound
    stays a rule of every trial (as before), plan.md says so, and the same problem is not asked about again."""
    from core import plan

    silent = {"protocol": {"oracles": [{"name": "bh_fdr_upper_bound"}, {"name": "bonferroni_power_exact"}]}}
    engine, model = _s1_plan(tmp_path, [silent] * 6)
    state = {"topic": engine.config.topic, "iteration": 0}
    design, sha = engine._design_from_plan()
    await engine._ask_plan_for_the_parts(state, design, sha)
    first = len(model.asked)
    # One request, plus the one more a refused answer earns with its reason (the plan step's per-part request).
    assert 1 <= first <= 2, first
    if first == 2:
        assert "`per_trial` true or false" in model.asked[1]
    checks = _plan_checks(engine)
    assert "per_trial" not in checks["bh_fdr_upper_bound"] and mc.reads_a_mean(checks["bh_fdr_upper_bound"])
    assert "a check is still unanswered" in plan.plan_path(engine.quest_root).read_text(encoding="utf-8")
    design, sha = engine._design_from_plan()
    await engine._ask_plan_for_the_parts(state, design, sha)
    assert len(model.asked) == first, "the same problem is not asked about again"


@pytest.mark.asyncio
async def test_how_a_check_holds_is_asked_only_before_the_first_run(tmp_path: Path) -> None:
    """Review pass 2, P2: after a design round (results may exist), the model would answer having seen them, and
    ``false`` would loosen a failing rule. It is asked only in the first round, before anything ran."""
    engine, model = _s1_plan(tmp_path, [{"protocol": {"oracles": [{"name": "bh_fdr_upper_bound", "per_trial": False}]}}])
    design, sha = engine._design_from_plan()
    await engine._ask_plan_for_the_parts({"topic": engine.config.topic, "iteration": 1}, design, sha)
    assert not any(READING_ASK in p for p in model.asked)
    assert "per_trial" not in _plan_checks(engine)["bh_fdr_upper_bound"]


def test_the_answer_sets_per_trial_only_on_the_checks_the_question_named(tmp_path: Path) -> None:
    """Review pass 2, P1-4: the request asks for the metrics and for how ``fdp_le_one`` holds. The answer adds two
    metrics declared as means and, with them, sets ``per_trial: false`` on ``counts_agree``, a second implementation
    with a tolerance of 0 and no case of its own, that was never asked about: that would read ``abs(count_a - count_b)`` on the means, where
    the two counters may disagree by one in every trial. Only the checks named in the question take ``per_trial``."""
    import logging
    import types

    from core import plan
    from core.engine import Engine

    metrics = [{"id": "fdr_bh", "estimand": "E[FDP]", "kind": "mean", "unit": "a repeat"}]
    oracles = [
        {"name": "fdp_le_one", "kind": "invariant", "expected": 0, "tolerance": 0, "case": {"m": 10},
         "measure": "max(0, fdr_bh - 1)", "reference": "derivation: V <= R"},
        {"name": "counts_agree", "kind": "second_implementation", "expected": 0, "tolerance": 0,
         "measure": "abs(count_a - count_b)", "reference": "second implementation: independent counter"},
    ]  # no `case` of its own: FI cannot run it by itself, so the question does not name it
    before = plan.render("topic", {}, {"hypothesis": "h", "protocol": {"grid": {"m": [10]}, "metrics": metrics,
                                                                      "oracles": oracles}})
    more = metrics + [{"id": "count_a", "estimand": "E[count a]", "kind": "mean", "unit": "a repeat"},
                      {"id": "count_b", "estimand": "E[count b]", "kind": "mean", "unit": "a repeat"}]
    answer = {"protocol": {"metrics": more, "oracles": [{"name": "fdp_le_one", "per_trial": True},
                                                        {"name": "counts_agree", "per_trial": False}]}}
    owner = types.SimpleNamespace(_log=logging.getLogger("test"), _ledger_problems=lambda *a, **k: {})
    kept = Engine._keep_only_the_parts(owner, before, answer, ["metrics", "per_trial"])  # type: ignore[arg-type]
    assert kept is not None
    after = {o["name"]: o for o in plan.raw_design_block(kept)["protocol"]["oracles"]}
    assert after["fdp_le_one"]["per_trial"] is True
    assert "per_trial" not in after["counts_agree"], after["counts_agree"]
    assert mc.reads_a_mean(after["counts_agree"]), "unset: the mean"


def test_a_volunteered_reading_is_dropped_when_the_answer_leaves_the_check_out() -> None:
    """A check asked about that the model does not answer loses the reading it volunteered while writing the plan (it
    was not an answer to this question) and is not marked answered, so it is read as an average and said unsaid."""
    import logging
    import types

    from core import plan
    from core.engine import Engine

    oracles = [{"name": "rate", "kind": "special_case", "expected": 0.05, "tolerance": 0.01, "case": {"m": 10},
                "measure": "rate_hat", "per_trial": True, "reference": "derivation: rate = alpha"},
               {"name": "other", "kind": "special_case", "expected": 1, "tolerance": 0.1, "case": {"m": 10},
                "measure": "x_hat", "reference": "derivation: x = 1"}]
    before = plan.render("topic", {}, {"hypothesis": "h", "protocol": {"grid": {"m": [10]}, "runs_per_setting": 100,
                                                                      "oracles": oracles}})
    answer = {"protocol": {"oracles": [{"name": "other", "per_trial": True}]}}
    owner = types.SimpleNamespace(_log=logging.getLogger("test"), _ledger_problems=lambda *a, **k: {})
    kept = Engine._keep_only_the_parts(owner, before, answer, ["per_trial"])  # type: ignore[arg-type]
    assert kept is not None
    after = {o["name"]: o for o in plan.raw_design_block(kept)["protocol"]["oracles"]}
    assert "per_trial" not in after["rate"] and mc.ASKED_KEY not in after["rate"] and mc.reads_a_mean(after["rate"])
    assert after["other"]["per_trial"] is True and after["other"][mc.ASKED_KEY] is True


UNLUCKY = '''
import random, time

def run_trial(cell, trial_id, seed):
    time.sleep(0.02)  # as long as the simulation takes to load: a process runs the trials asked for, and no more
    rng = random.Random(seed)
    hit = 1.0 if (trial_id < UNLUCKY_FIRST or rng.random() < P) else 0.0
    return {"event": hit, "noise": rng.random()}
'''


@pytest.mark.parametrize("first, p, passes", [(6, 0.05, True), (0, 0.3, False)])
def test_a_fail_of_the_first_trials_counts_only_when_fresh_trials_show_it_again(
        tmp_path: Path, first: int, p: float, passes: bool) -> None:
    """The trials' seeds are fixed, so a rare draw of the first batch (6 events in 20 of a rate of 0.05, as the seeds of
    a real run gave) would fail correct code at every run of the checks. A fail is confirmed on as many fresh trials;
    a real fault (a rate of 0.3 in every trial) fails there too."""
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(f"P = {p}\nUNLUCKY_FIRST = {first}\n" + UNLUCKY, encoding="utf-8")
    check = {**RARE_CHECK, "name": "error_rate_bound", "expected": 0.05, "tolerance": 0.05}
    _c, _p, judged, found = _measure(root, [check], mean_names=frozenset(), in_each_run=None,
                                     proportion_names=frozenset({"event"}))
    (j,) = judged
    assert j["mc"]["verdict"] == ("pass" if passes else "fail") and j["passed_by_engine"] is passes, j
    assert bool(found) is not passes
    confirm = j["mc"].get("confirm") or (_c[0].get("mc") or {}).get("confirm")
    assert confirm and confirm["trials"] == mc.PILOT_TRIALS
    assert (confirm["verdict"] == "fail") is (not passes)


@pytest.mark.parametrize(
    "written, expected",
    [(1, True), (0, False), (2, None), (True, True), (False, False), ("yes", True), (None, None), (1.0, None)],
)
def test_a_per_trial_flag_written_as_a_whole_number_is_read(written: Any, expected: Any) -> None:
    oracle = {"name": "rule", "per_trial": written} if written is not None else {"name": "rule"}
    assert mc.per_trial_flag(oracle) is expected


def test_an_undecided_outcome_is_described_by_the_interval_that_decided_it() -> None:
    # A 0/1 outcome is decided on its binomial interval, so the message shows that interval, not a three-standard-error band.
    record = {"trials": 200, "se": 0.02, "why": "time", "binomial_interval": [0.031, 0.12]}
    words = mc.undecided_words(record, 0.01)
    assert "0.031" in words and "0.12" in words and "standard errors" not in words, words
    plain = {"trials": 200, "se": 0.02, "why": "time"}
    assert "standard errors" in mc.undecided_words(plain, 0.01)


# --- a rate or a spread over the trials of a case: mean() and sd() ------------------------------------------------------
#
# A check on a quantity that exists only across trials (the share of trials whose interval held the truth, the standard
# deviation of an estimate) was evaluated trial by trial and averaged: ``abs(covered - 0.95)`` came out 0.095 on a simulation
# whose coverage is exactly 0.95. A measure written with ``mean(x)`` / ``sd(x)`` of the per-trial result is worked out once on
# the trials together; every other measure is read as before. The numbers below are made up.


def _trials(n: int, *, cover: float = 0.95, spread: float = 10.0, seed: int = 7) -> list[dict[str, float]]:
    import random

    rng = random.Random(seed)
    return [{"hit": 1.0 if rng.random() < cover else 0.0, "est": rng.gauss(100.0, spread), "sd_ref": 10.0,
             "k": 4.0 + rng.random(), "zero": 0.0} for _ in range(n)]


def test_mean_and_sd_over_trials_are_the_numbers_of_all_the_trials_together() -> None:
    import statistics

    rows = _trials(400)
    stat = mc.pooled_summary(rows, "sd(est)")
    assert stat["value"] == pytest.approx(statistics.stdev(r["est"] for r in rows)), "the sample sd, n - 1"
    assert stat["trials"] == 400 and stat["on"] == "means" and stat["across"] is True
    stat = mc.pooled_summary(rows, "sd(est) / k")  # another name is its mean over the trials
    assert stat["value"] == pytest.approx(statistics.stdev(r["est"] for r in rows) / statistics.fmean(r["k"] for r in rows))
    assert mc.pooled_summary(rows, "mean(est / sd_ref)")["value"] == pytest.approx(
        statistics.fmean(r["est"] / 10 for r in rows))
    # The error is a bootstrap with a fixed seed: repeatable, and about s / sqrt(2 (n - 1)) for the sd of n draws.
    again = mc.pooled_summary(rows, "sd(est)")["se"]
    assert again == mc.pooled_summary(rows, "sd(est)")["se"] and again == pytest.approx(10 / (2 * 399) ** 0.5, rel=0.3)
    assert mc.pooled_summary(rows[:1], "sd(est)")["value"] is None, "a standard deviation needs two trials"
    assert mc.pooled_summary(rows, "abs(est - 100)") is None, "a measure without mean() / sd() is not pooled"


def test_a_coverage_written_with_mean_passes_a_correct_simulation_and_the_per_trial_alias_fails_it() -> None:
    rows = _trials(4000)
    for r in rows:
        r["covered"] = r["hit"]
    alias = mc.statistic(rows, "abs(covered - 0.95)", (), 0.0, 0.03, (), repeated=True)
    assert alias["value"] == pytest.approx(0.0955, abs=0.01) and mc.mean_verdict(alias, 0.0, 0.03) == "fail"
    stat = mc.statistic(rows, "abs(mean(covered) - 0.95)", (), 0.0, 0.03, {"covered"}, repeated=True)
    assert stat["value"] < 0.01 and stat["across"] is True and stat["binary"] is True, "a 0/1 rate keeps its Wilson interval"
    assert mc.mean_verdict(stat, 0.0, 0.03) == "pass"
    low = mc.statistic(_trials(4000, cover=0.88), "abs(mean(hit) - 0.95)", (), 0.0, 0.03, (), repeated=True)
    assert mc.mean_verdict(low, 0.0, 0.03) == "fail", "a coverage that is really 0.88 fails (a known positive)"


@pytest.mark.parametrize("limit", [0.02, 0.06])
def test_twenty_hits_in_twenty_trials_do_not_decide_a_coverage(limit: float) -> None:
    rows = [{"hit": 1.0, "est": float(i)} for i in range(20)]  # random study, every trial a hit
    stat = mc.statistic(rows, "abs(mean(hit) - 0.95)", (), 0.0, limit, {"hit"}, repeated=True)
    assert stat["binary"] is True and mc.mean_verdict(stat, 0.0, limit) is None
    big = mc.statistic(rows * 25, "abs(mean(hit) - 0.95)", (), 0.0, 0.06, {"hit"}, repeated=True)
    assert mc.mean_verdict(big, 0.0, 0.06) == "pass", "enough hits do show it"


def test_a_spread_passes_the_right_sd_and_fails_a_planted_wrong_one_and_waits_for_thirty_trials() -> None:
    measure = "abs(sd(est) / sd_ref - 1)"
    right = mc.statistic(_trials(3000), measure, (), 0.0, 0.1, (), repeated=True)
    assert right["value"] < 0.05 and mc.mean_verdict(right, 0.0, 0.1) == "pass"
    wrong = mc.statistic(_trials(3000, spread=14.0), measure, (), 0.0, 0.1, (), repeated=True)
    assert wrong["value"] == pytest.approx(0.4, abs=0.06) and mc.mean_verdict(wrong, 0.0, 0.1) == "fail"
    few = mc.statistic(_trials(20, spread=40.0), measure, (), 0.0, 0.1, (), repeated=True)
    assert few["sd_small"] is True and mc.mean_verdict(few, 0.0, 0.1) is None, "no sd() is decided on under 30 trials"
    enough = mc.statistic(_trials(30, spread=40.0), measure, (), 0.0, 0.1, (), repeated=True)
    assert "sd_small" not in enough and mc.mean_verdict(enough, 0.0, 0.1) == "fail"
    # The sd of a number that never moves in a random study is 0: the check is missed, however many trials more.
    flat = mc.statistic([{**r, "est": 5.0} for r in _trials(60)], measure, (), 0.0, 0.1, (), repeated=True)
    assert flat["se"] == 0.0 and mc.mean_verdict(flat, 0.0, 0.1) == "fail"


def test_an_exact_invariant_written_with_mean_passes_and_a_broken_one_fails() -> None:
    rows = _trials(40)  # random study; the drift is exactly 0 in every trial
    stat = mc.statistic(rows, "abs(mean(zero))", (), 0.0, 1e-6, (), repeated=True)
    assert stat["value"] == 0.0 and not stat.get("binary") and stat["se"] == 0.0
    assert mc.mean_verdict(stat, 0.0, 1e-6) == "pass"
    broken = mc.statistic([{**r, "zero": 1.0} for r in rows], "abs(mean(zero))", (), 0.0, 1e-6, (), repeated=True)
    assert mc.mean_verdict(broken, 0.0, 1e-6) == "fail"
    # An exact constant that is not 0 (a mean of an integer count) is a constant as well.
    count = mc.statistic([{**r, "n": 7.0} for r in rows], "abs(mean(n) - 7)", (), 0.0, 1e-6, (), repeated=True)
    assert mc.mean_verdict(count, 0.0, 1e-6) == "pass"


def test_measures_without_mean_or_sd_give_exactly_what_they_gave_before() -> None:
    """``tests/fixtures/mc_pooled/per_trial_before.json`` is what the code before this change returned for each of these
    (statistic, verdict, trials wanted, names read) on the same trials: it came from a ``git archive`` of ``core/`` at
    commit df3ca309 run on exactly these cases, so it can be regenerated from that commit."""
    rows = _trials(50)
    cases = [("abs(est - 100)", (), 0.0, 5.0, (), True), ("est", (), 100.0, 5.0, (), True),
             ("est", ("est",), 100.0, 5.0, (), True), ("max(0, est - 100)", ("est",), 0.0, 5.0, (), True),
             ("abs(est / sd_ref - 10)", (), 0.0, 0.5, (), True), ("est * k", ("est", "k"), 400.0, 10.0, (), None),
             ("hit", (), 0.95, 0.05, ("hit",), True), ("abs(hit - 0.95)", (), 0.0, 0.05, ("hit",), True),
             ("hit", (), 0.95, 0.05, ("hit",), False), ("zero", (), 0.0, 1e-6, (), True),
             ("abs(zero)", (), 0.0, 0.0, (), True), ("abs(zero)", (), 0.0, 1e-6, ("zero",), True),
             ("sd_ref", (), 10.0, 0.1, (), None)]
    now = []
    for measure, means, expected, limit, props, rep in cases:
        st = mc.statistic(rows, measure, means, expected, limit, props, repeated=rep)
        now.append({"measure": measure, "stat": st, "verdict": mc.mean_verdict(st, expected, limit) if st else None,
                    "want": mc.trials_wanted(st, expected, limit) if st else None,
                    "names": mc.measure_names(measure, rows[0])})
    before = json.loads((Path(__file__).parent / "fixtures" / "mc_pooled" / "per_trial_before.json").read_text(encoding="utf-8"))
    assert json.loads(json.dumps(now)) == before


def test_mean_and_sd_are_read_in_a_measure_and_in_no_other_formula() -> None:
    from core import oracle_forms as forms

    assert forms.problem("abs(mean(hit) - 0.95)") is None
    assert forms.names("abs(sd(est) / sd_ref - 1)", across=True) == ["est", "sd_ref"]
    assert forms.names("abs(mean(hit))") == [], "another reader of formulas never sees them"
    assert forms.formula_problem("mean(x)") and forms.evaluate("mean(x)", {"x": 1.0}).unreadable
    assert "another mean() or sd()" in forms.problem("mean(sd(x))") and "exactly one" in forms.problem("sd(a, b)")
    assert "takes nothing the simulation returns" in forms.problem("mean(2)")
    assert forms.names("sd * 2") == ["sd"] and forms.across_form("sd * 2") is None, "a setting called sd stays a name"


def test_a_per_trial_check_with_mean_or_sd_is_refused_at_plan_time_with_the_reason() -> None:
    from core import oracle_forms as forms

    base = {"name": "cov", "kind": "special_case", "case": {"a": 1}, "expected": 0, "tolerance": 0.03,
            "measure": "abs(mean(hit) - 0.95)", "reference": "derivation: x"}
    asked = forms.enforce({"oracles": [{**base, "per_trial": True}]}).requests
    assert len(asked) == 1 and "per_trial" in asked[0] and "mean() or sd()" in asked[0] and "'cov'" in asked[0]
    for ok in ({**base}, {**base, "per_trial": False}, {**base, "measure": "abs(hit - 0.95)", "per_trial": True}):
        assert not forms.enforce({"oracles": [ok]}).requests, ok


GAUGE_SIM = '''
import random


def run_trial(cell: dict, trial_id: int, seed: int) -> dict:
    rng = random.Random(seed)
    return {"hit": 1.0 if rng.random() < float(cell.get("cover", 0.95)) else 0.0,
            "est": rng.gauss(100.0, float(cell.get("spread", 10.0))), "sd_ref": 10.0, "drift": 0.0}
'''


def test_the_engine_decides_coverage_spread_and_invariant_checks_on_the_trials_of_a_real_simulation(tmp_path: Path) -> None:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(GAUGE_SIM, encoding="utf-8")
    coverage = {"name": "coverage", "kind": "special_case", "case": {"cover": 0.95}, "expected": 0, "tolerance": 0.04,
                "measure": "abs(mean(hit) - 0.95)", "reference": "derivation: by construction"}
    spread = {"name": "spread", "kind": "special_case", "case": {"spread": 10.0}, "expected": 0, "tolerance": 0.1,
              "measure": "abs(sd(est) / sd_ref - 1)", "reference": "derivation: by construction"}
    drift = {"name": "drift", "kind": "invariant", "case": {}, "expected": 0, "tolerance": 1e-9,
             "measure": "abs(mean(drift))", "reference": "derivation: by construction"}
    wrong = {**spread, "name": "wrong_spread", "case": {"spread": 15.0}}
    low = {**coverage, "name": "low_coverage", "case": {"cover": 0.85}}
    oracles = [coverage, spread, drift, wrong, low]
    checks, problems, _t = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", oracles,
        timeout_s=120, repeated=True))
    assert not problems, problems
    judged = {j["name"]: j for j in oc.judged(oracles, {"checks": checks, "engine_measured": True})}
    assert [judged[n]["passed_by_engine"] for n in ("coverage", "spread", "drift", "wrong_spread", "low_coverage")] == [
        True, True, True, False, False], judged
    assert judged["spread"]["mc"]["trials"] >= mc.SD_MIN_TRIALS


def test_a_measure_with_mean_names_what_the_simulation_must_return_and_is_not_asked_how_it_holds() -> None:
    check, problem = trial_runner._check_from("cov", "abs(mean(covered) - 0.95)", {"hit": 1.0})
    assert check is None and "'covered'" in problem and "did not return" in problem and "cannot be read" not in problem
    check, problem = trial_runner._check_from("cov", "abs(mean(hit) - 0.95)", {"hit": 1.0})
    assert check is None and "run_trial" in problem
    cases = [{"name": "cov", "case": {"a": 1}, "measure": "abs(mean(hit) - 0.95)"},
             {"name": "rule", "case": {"a": 2}, "measure": "abs(hit - 0.95)"}]
    assert mc.unsaid_reading({"runs_per_setting": 500, "oracles": cases}) == ["rule"], "a mean over trials is not asked"
    # a constant beside the rate does not take the 0/1 rate off its interval
    rows = [{"hit": 1.0, "target": 0.95, "est": float(i)} for i in range(20)]
    stat = mc.statistic(rows, "abs(mean(hit) - target)", (), 0.0, 0.02, {"hit"}, repeated=True)
    assert stat["binary"] is True and mc.mean_verdict(stat, 0.0, 0.02) is None


def test_a_slightly_moving_bare_name_beside_a_correct_rate_does_not_false_fail() -> None:
    """Bench (500 studies per row, after the confirm rule): the rate keeps its Wilson interval with the other name at its
    mean: 0% false fails at 20/30/60/200 trials on four cases; the bootstrap of the 0/1 column gave up to 35% at 20."""
    import random

    rng = random.Random(11)
    fails = 0
    for _ in range(60):
        rows = [{"hit": 1.0 if rng.random() < 0.95 else 0.0, "ref": 0.95 + rng.gauss(0, 0.002)} for _ in range(20)]
        stat = mc.statistic(rows, "abs(mean(hit) - ref)", (), 0.0, 0.03, {"hit"}, repeated=True)
        assert stat["binary"] is True
        fails += mc.mean_verdict(stat, 0.0, 0.03) == "fail"
    assert fails == 0


def test_no_trial_with_every_name_is_a_failed_share_not_a_missing_run_trial(tmp_path: Path) -> None:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(
        "def run_trial(cell, trial_id, seed):\n    return {'x': float('nan')}\n", encoding="utf-8")
    oracle = {"name": "s", "kind": "special_case", "case": {}, "expected": 0, "tolerance": 0.1,
              "measure": "abs(mean(x) - 1)", "reference": "derivation: x"}
    checks, problems, _t = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", [oracle],
        timeout_s=60, repeated=True))
    assert problems and all("run_trial" not in p for p in problems), problems
    assert checks[0]["mc"]["started"] >= 1 and checks[0]["value"] is None


def test_an_undecided_sd_says_it_is_an_sd() -> None:
    stat = mc.statistic(_trials(20), "abs(sd(est) / sd_ref - 1)", (), 0.0, 0.1, (), repeated=True)
    record = mc.record(stat, read_as="mean", verdict=None, why="time", failed=0, started=20)
    words = mc.undecided_words(record, 0.1)
    assert "sd()" in words and "30" in words and "mean of" not in words


def test_an_sd_check_is_not_called_a_mean_and_too_few_numbers_leave_the_failed_share_to_decide() -> None:
    rows = _trials(40)
    stat = mc.statistic(rows, "abs(sd(est) / sd_ref - 1)", (), 0.0, 0.1, (), repeated=True)
    words = mc.words(mc.record(stat, read_as="mean", verdict=None, why="time", failed=0, started=40))
    assert "the mean over" not in words and "together" in words


def test_ten_trials_with_one_number_do_not_get_the_needs_run_trial_message(tmp_path: Path) -> None:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(
        "def run_trial(cell, trial_id, seed):\n    return {'x': 1.0} if trial_id == 0 else {'y': 1.0}\n",
        encoding="utf-8")
    oracle = {"name": "s", "kind": "special_case", "case": {}, "expected": 0, "tolerance": 0.1, "measure": "abs(sd(x) - 1)",
              "reference": "derivation: x"}
    _checks, problems, _t = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", [oracle],
        timeout_s=60, repeated=True))
    assert not any("run_trial" in p and "needs the simulation" in p for p in problems), problems


def test_a_0_1_result_the_plan_does_not_declare_a_proportion_gets_the_ordinary_interval() -> None:
    """Ten trials of a result that gave only 0 and 1, which the plan calls a mean (here a count that happened to be 0 or
    1): its error is its sample spread, not a binomial interval, whatever the check expects, per trial or pooled over the
    trials. Declared a proportion, the same trials keep the Wilson interval (the known positive)."""
    values = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    rows = [{"hits": float(v), "wall": float(i)} for i, v in enumerate(values)]
    for measure in ("hits", "mean(hits)"):
        for expected in (0.5, 2.0):
            plain = mc.statistic(rows, measure, ("hits",), expected, 0.1, (), repeated=True)
            assert plain is not None and not plain.get("binary") and "interval" not in plain, (measure, expected, plain)
            assert plain["se"] > 0.1, "a spread of the values, not 0 and not a binomial one"
        kept = mc.statistic(rows, measure, ("hits",), 0.5, 0.1, {"hits"}, repeated=True)
        assert kept is not None and kept["binary"] is True and kept["successes"] == 7
        assert kept["interval"] == list(mc.wilson(7, 10))
    per_trial = mc.statistic(rows, "hits", ("hits",), 0.5, 0.1, (), repeated=True)
    assert per_trial["se"] == pytest.approx((7 * 3 / (10 * 9)) ** 0.5 / 10 ** 0.5, rel=1e-6)
    assert mc.mean_verdict(mc.statistic(rows, "hits", ("hits",), 2.0, 0.1, (), repeated=True), 2.0, 0.1) == "fail"


def test_a_known_answer_missed_by_far_on_the_few_trials_the_time_allowed_is_a_failure() -> None:
    """Old code: a check the time left with fewer than MIN_TRIALS trials was never decided, even one missed by far, and
    its words said three standard errors lay "neither inside nor outside" a tolerance they lay far outside."""
    stat = {"value": 1.8, "se": 0.001, "trials": 6, "varies": True, "on": "trials"}
    assert mc.mean_verdict(stat, 2.0, 0.01) is None, "a check is still never decided on so few while trials can run"
    assert mc.missed_on_few(stat, 2.0, 0.01)
    assert mc.band_se(6) == pytest.approx(5.507) and mc.band_se(2) == pytest.approx(235.801)
    assert mc.band_se(10) == mc.BAND_SE
    # Never a pass on so few, and a miss within the wide band is not a failure.
    assert not mc.missed_on_few({**stat, "value": 2.0}, 2.0, 0.01)
    assert not mc.missed_on_few({**stat, "value": 2.0 + 0.012}, 2.0, 0.01)
    # A number that does not move, one trial, a 0/1 outcome, an sd(), a number over all trials, ten trials: not here.
    assert not mc.missed_on_few({**stat, "se": 0.0, "varies": False}, 2.0, 0.01)
    assert not mc.missed_on_few({**stat, "trials": 1}, 2.0, 0.01)
    assert not mc.missed_on_few({**stat, "binary": True}, 2.0, 0.01)
    assert not mc.missed_on_few({**stat, "sd_small": True}, 2.0, 0.01)
    assert not mc.missed_on_few({**stat, "across": True}, 2.0, 0.01)
    assert not mc.missed_on_few({**stat, "on": "means"}, 2.0, 0.01)
    assert not mc.missed_on_few({**stat, "trials": 10}, 2.0, 0.01)
    words = mc.undecided_words({"trials": 6, "se": 0.001, "varies": True, "why": "time"}, 0.01)
    assert "fewer than the 10 a check needs to pass" in words and "neither inside nor outside" not in words
    assert "only a miss" in words
    same = mc.undecided_words({"trials": 4, "se": 0.0, "varies": False, "why": "time"}, 0.01)
    assert "all gave the same number" in same
    one = mc.undecided_words({"trials": 1, "se": None, "why": "time"}, 0.01)
    assert "same number" not in one and "fewer than the 10" in one


FAR_OFF = '''
import random

def run_trial(cell, trial_id, seed):
    return {"x": 1.8 + random.Random(seed).uniform(-0.001, 0.001)}
'''


def test_a_check_the_trials_run_out_on_fails_when_its_few_trials_miss_by_far(tmp_path: Path) -> None:
    """Through the trial loop: only 4 trials may run (the most for this check), all far from the expected value.
    Old code: "not decided" (most_trials) and the study went on; now a failure, sent to repair like any other."""
    check = {"name": "mean_x", "kind": "special_case", "expected": 2.0, "tolerance": 0.01, "case": {"n": 1},
             "measure": "x", "reference": "derivation: a made-up value"}
    _c, problems, judged, found = _plain(_synth(tmp_path, FAR_OFF), [check], timeout_s=60, most_trials=4)
    (j,) = judged
    assert j["mc"]["trials"] == 4 and j["mc"]["verdict"] == "fail", j["mc"]
    assert j["passed_by_engine"] is False, (j, problems)


FAR_OFF_ONE_FAILS = """
import random

def run_trial(cell, trial_id, seed):
    if trial_id == 1:
        raise RuntimeError("a trial that fails")
    return {"x": 1.8 + random.Random(seed).uniform(-0.001, 0.001)}
"""


def test_a_few_trials_with_one_failed_are_not_decided_by_the_band_for_so_few(tmp_path: Path) -> None:
    """The trials that survived a failed one cannot stand for the case: a miss on few trials is not decided then."""
    check = {"name": "mean_x", "kind": "special_case", "expected": 2.0, "tolerance": 0.01, "case": {"n": 1},
             "measure": "x", "reference": "derivation: a made-up value"}
    _c, problems, judged, found = _plain(_synth(tmp_path, FAR_OFF_ONE_FAILS), [check], timeout_s=60, most_trials=4)
    (j,) = judged
    assert j["mc"]["verdict"] == "undecided" and j["mc"]["failed_trials"] == 1, j["mc"]


def test_the_spread_of_a_number_that_never_changes_is_zero_and_is_judged() -> None:
    """A random simulation whose trials all give one number (its seed is set again in each trial): the spread is 0, and a
    check that expects one is missed, whether the number it is held against moves or not. More trials cannot say more."""
    def verdict(rows: list[dict[str, float]], measure: str, expected: float, limit: float) -> str | None:
        stat = mc.statistic(rows, measure, ["x", "err"], expected, limit, [], repeated=True)
        assert stat is not None
        return mc.mean_verdict(stat, expected, limit)

    def same(n: int, x: float = 4.27) -> list[dict[str, float]]:
        return [{"x": x, "err": 1.0 + 0.001 * (i % 7)} for i in range(n)]

    assert verdict(same(29), "abs(sd(x) / 1.0 - 1)", 0.0, 0.1) is None, "too few trials for any spread"
    assert verdict(same(30), "abs(sd(x) / 1.0 - 1)", 0.0, 0.1) == "fail"
    assert verdict(same(30), "abs(sd(x) / mean(err) - 1)", 0.0, 0.1) == "fail"
    assert verdict(same(30), "sd(x)", 0.0, 0.01) == "pass"
    # Nothing but 0 may be an outcome that has not come yet: missed once no rate the trials leave open gives the spread.
    assert verdict(same(30, 0.0), "sd(x)", 0.3, 0.05) is None
    assert verdict(same(400, 0.0), "sd(x)", 0.3, 0.05) == "fail"
    two = [{"x": 0.0, "err": 0.0} for _ in range(30)]  # each with a rate of its own
    assert verdict(two, "sd(x) - sd(err)", 0.1, 0.02) is None
