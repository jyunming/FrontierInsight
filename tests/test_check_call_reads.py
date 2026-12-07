"""A call of a check's case is told which numbers the plan's checks read from it (core/trial_runner.py ``case_reads``).

The real case: FI called a study's function on each check's case with only ``FI_CELL_KIND=check``. The code could not tell
what the check needed, so every check trial ran the study's full final evaluation (47 s), while the numbers the checks read
took 0.9 s; three checks that hold in every trial reached 35 of their 200 trials in the time they had. FI knows what each
check reads (its ``measure``) and now says so in ``FI_CHECK_READS``; code that honours it computes those numbers only. Every
run goes through the real trial runner in its own process; no model is called.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from core import oracle_check, trial_runner
from core.execution import SharedInterpreterExecutor

# A neutral simulation: a cheap per-trial count (``hits``, a fixed ``offset``) and a costly study result (``total``) that
# only a call that is not told, or is told it is read, computes. Each call writes what it was told to a file of its own.
SIMULATION = '''
import json, os, random, time

LOG = {log!r}

def run_trial(cell, trial_id, seed):
    told = os.environ.get("FI_CHECK_READS")
    reads = json.loads(told) if told else None
    rng = random.Random(seed)
    out = {{"hits": float(sum(rng.random() < 0.5 for _ in range(20))), "offset": 1.0 + {fault}}}
    slow = reads is None or "total" in reads
    if slow:
        out["total"] = sum(rng.random() for _ in range(200))
    with open(os.path.join(LOG, f"{{cell['k']}}-{{trial_id}}-{{os.getpid()}}-{{time.time_ns()}}"), "w", encoding="utf-8") as f:
        json.dump({{"k": cell["k"], "trial": trial_id, "kind": os.environ.get("FI_CELL_KIND"), "reads": reads,
                   "slow": slow}}, f)
    return out
'''

HITS = {"name": "half the draws hit", "kind": "special_case", "check": "mean hits of 20 fair draws", "expected": 10.0,
        "tolerance": 3.0, "case": {"k": 1}, "measure": "mean(hits)",
        "reference": "derivation: 20 draws with probability 0.5 give 20 * 0.5 = 10 hits on average"}
OFFSET = {"name": "offset stays one", "kind": "invariant", "check": "the offset of every trial", "expected": 0.0,
          "tolerance": 1e-9, "case": {"k": 1}, "measure": "abs(offset - 1)", "per_trial": True,
          "reference": "derivation: the offset is set to 1 in every trial, so abs(offset - 1) = 0"}
TOTAL = {"name": "total is about half", "kind": "special_case", "check": "mean of 200 uniform draws", "expected": 100.0,
         "tolerance": 5.0, "case": {"k": 2}, "measure": "mean(total)",
         "reference": "derivation: 200 uniform draws sum to 200 * 0.5 = 100 on average"}


def _measure(tmp_path: Path, oracles: list[dict[str, Any]], fault: float = 0.0,
             ) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    log = tmp_path / "calls"
    log.mkdir()
    (root / "code" / "simulate.py").write_text(SIMULATION.format(log=str(log), fault=fault), encoding="utf-8")
    checks, problems, _ = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", oracles,
        timeout_s=300, mean_names=frozenset(), in_each_run=None, most_trials=12, at_once=2))
    calls = [json.loads(p.read_text(encoding="utf-8")) for p in log.iterdir()]
    return checks, problems, calls


def _passed(oracles: list[dict[str, Any]], checks: list[dict[str, Any]]) -> dict[str, Any]:
    """Each check's verdict as FI judges it (pass True, fail False)."""
    return {j["name"]: j["passed_by_engine"] for j in oracle_check.judged(oracles, {"checks": checks, "engine_measured": True})}


def test_a_check_call_is_told_what_the_checks_on_its_case_read(tmp_path: Path) -> None:
    checks, problems, calls = _measure(tmp_path, [HITS, OFFSET, TOTAL])
    assert not problems, problems
    assert {c["kind"] for c in calls} == {"check"}
    by_case = {c["k"]: c["reads"] for c in calls}
    # Both checks of case 1, in the checks' order, in one list (each measure as FI reads it: itself, then its names).
    assert by_case[1] == ["mean(hits)", "hits", "abs(offset - 1)", "offset"]
    assert by_case[2] == ["mean(total)", "total"]
    assert all(c["reads"] == by_case[c["k"]] for c in calls), "every call of a case is told the same list"


def test_code_that_honours_it_skips_what_no_check_reads_and_the_verdicts_hold(tmp_path: Path) -> None:
    checks, problems, calls = _measure(tmp_path, [HITS, OFFSET, TOTAL])
    assert not problems, problems
    assert not any(c["slow"] for c in calls if c["k"] == 1), "no check of case 1 reads the costly result"
    assert all(c["slow"] for c in calls if c["k"] == 2), "the check of case 2 reads it, so it is computed"
    assert _passed([HITS, OFFSET, TOTAL], checks) == {
        "half the draws hit": True, "offset stays one": True, "total is about half": True}


def test_the_checks_on_one_case_still_share_its_trials(tmp_path: Path) -> None:
    # One list per case, never one per check: the environment is part of what names a stored trial, so a list per check
    # would run every trial of the case once per check.
    _checks, _problems, calls = _measure(tmp_path, [HITS, OFFSET])
    trials = [c["trial"] for c in calls if c["k"] == 1]
    assert len(trials) == len(set(trials)), "each trial of the shared case ran once"


def test_a_planted_fault_in_a_number_a_check_reads_is_still_caught(tmp_path: Path) -> None:
    checks, _problems, calls = _measure(tmp_path, [HITS, OFFSET, TOTAL], fault=0.25)
    assert _passed([HITS, OFFSET, TOTAL], checks)["offset stays one"] is False
    assert not any(c["slow"] for c in calls if c["k"] == 1)


FRAMED_DESIGN: dict[str, Any] = {"hypothesis": "hits do not depend on k", "protocol": {
    "form": "contract", "grid": {"k": [1, 2]}, "runs_per_setting": 3,
    "metrics": [{"id": "hits", "kind": "mean", "role": "result"}, {"id": "total", "kind": "mean", "role": "result"},
                {"id": "offset", "kind": "mean", "role": "diagnostic"}],
    "oracles": [HITS, OFFSET, TOTAL]}}

FRAMED_TRIAL = '''
def trial(cell, ctx):
    import json, os
    told = os.environ.get("FI_CHECK_READS")
    reads = json.loads(told) if told else None
    out = TrialResult()
    out["hits"] = float(sum(ctx.rng.random() < 0.5 for _ in range(20)))
    out["offset"] = 1.0
    if reads is None or "total" in reads:
        out["total"] = sum(ctx.rng.random() for _ in range(200))
    return out
'''


def test_a_framed_trial_that_skips_a_declared_result_on_a_check_call_still_passes_its_checks(tmp_path: Path) -> None:
    """With FI's frame (a plan of the contract form, strict), a declared result the trial leaves unset on a check call is
    not a failed trial: only a name outside the plan's list is."""
    from core import skeleton

    root = tmp_path / "quest"
    code = root / "code"
    code.mkdir(parents=True)
    frame = skeleton.frame_source(FRAMED_DESIGN, stochastic=True, strict=True)
    source, why = skeleton.fill(frame, FRAMED_TRIAL)
    assert source is not None, why
    (code / "simulate.py").write_text(source, encoding="utf-8")
    skeleton.ensure_runtime(code, source)
    oracles = [HITS, OFFSET, TOTAL]
    checks, problems, _ = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", oracles,
        timeout_s=300, mean_names=frozenset(), in_each_run=None, most_trials=12, at_once=2))
    assert not problems, problems
    assert _passed(oracles, checks) == {"half the draws hit": True, "offset stays one": True, "total is about half": True}
    returned = {c["name"]: set(c.get("returned") or {}) for c in checks}
    assert "total" not in returned["offset stays one"], "the check call of case 1 skipped the result no check reads"


def test_every_request_that_describes_a_check_call_says_it() -> None:
    from core.engine_base import _SPLIT_PROTOCOL

    rule = oracle_check.CHECK_READS_RULE
    assert oracle_check.CHECK_READS_ENV in rule
    for text in (_SPLIT_PROTOCOL, oracle_check._TRIAL_CONTRACT, oracle_check._FRAME_CONTRACT):
        assert rule in text
    assert "$" not in rule, "the split protocol is filled as a template"
