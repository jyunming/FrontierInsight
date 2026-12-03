"""The known-answer checks on different cases run side by side (core/trial_runner.py ``measure_oracles(at_once=...)``).

The real case: a study's eight checks on six cases ran one after another in one process at a time before the main run,
53 minutes on one busy core of sixteen, and four of them ran out of their share of the time before they were decided.
Run per case side by side, the same eight gave the same value, trials and verdict for every check in a third of the
time. The checks on one case still run in turn, so they share that case's trials; the checks and problems are given in
the same order as one at a time, and each check gets the same share of the time either way. Every run goes through the real trial runner in its own process; no
model is called.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

from core import trial_runner
from core.execution import SharedInterpreterExecutor

SIMULATION = '''
import os, random, time

LOG = {log!r}

def run_trial(cell, trial_id, seed):
    k = int(cell["k"])
    start = time.time()
    time.sleep(0.15)
    rng = random.Random(seed)
    rate = sum(rng.random() < (P_WRONG if k == WRONG_K else 0.05) for _ in range(k)) / k
    # One file per trial: processes side by side never write into one file.
    with open(os.path.join(LOG, f"{{k}}-{{trial_id}}-{{os.getpid()}}-{{time.time_ns()}}"), "w", encoding="utf-8") as f:
        f.write(f"{{k}} {{trial_id}} {{start}} {{time.time()}}")
    return {{"rate": rate}}

P_WRONG = 0.10
WRONG_K = {wrong_k}
'''


def _check(name: str, k: int, tolerance: float = 0.03) -> dict[str, Any]:
    return {"name": name, "kind": "special_case", "check": "the rejection rate under the null", "expected": 0.05,
            "tolerance": tolerance, "case": {"k": k}, "measure": "mean(rate)",
            "reference": "derivation: a level-0.05 test rejects a true null with probability 0.05"}


def _quest(tmp_path: Path, wrong_k: int = -1) -> tuple[Path, Path]:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    log = tmp_path / "trials"
    log.mkdir()
    (root / "code" / "simulate.py").write_text(SIMULATION.format(log=str(log), wrong_k=wrong_k), encoding="utf-8")
    return root, log


def _measure(root: Path, oracles: list[dict[str, Any]], at_once: int) -> tuple[list[dict[str, Any]], list[str]]:
    checks, problems, _ = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", oracles,
        timeout_s=300, mean_names=frozenset(), in_each_run=None, most_trials=20, at_once=at_once))
    return checks, problems


def _rows(log: Path) -> list[tuple[int, str, float, float]]:
    """Every trial run, in the order they started: its case ``k``, trial, start and end."""
    rows = []
    for path in log.iterdir():
        k, trial, start, end = path.read_text(encoding="utf-8").split()
        rows.append((int(k), trial, float(start), float(end)))
    return sorted(rows, key=lambda r: r[2])


def _spans(log: Path) -> dict[int, tuple[float, float]]:
    """Per case (its ``k``): when its first trial started and its last trial ended."""
    spans: dict[int, tuple[float, float]] = {}
    for k, _trial, start, end in _rows(log):
        a, b = spans.get(k, (float("inf"), 0.0))
        spans[k] = (min(a, start), max(b, end))
    return spans


def _overlap(spans: dict[int, tuple[float, float]]) -> bool:
    items = sorted(spans.values())
    return any(later[0] < earlier[1] for earlier, later in zip(items, items[1:]))


def _verdicts(checks: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [(c["name"], c["value"], c["mc"]["trials"], c["mc"]["verdict"]) for c in checks]


ORACLES = [_check("rate_a", 100), _check("rate_b", 120), _check("rate_c", 140)]


def test_checks_on_different_cases_run_side_by_side(tmp_path: Path) -> None:
    root, log = _quest(tmp_path)
    _measure(root, ORACLES, at_once=3)
    assert _overlap(_spans(log)), "the three cases ran at the same time"


def test_with_one_at_a_time_no_two_cases_overlap(tmp_path: Path) -> None:
    root, log = _quest(tmp_path)
    _measure(root, ORACLES, at_once=1)
    assert not _overlap(_spans(log)), "one at a time, as before"


def test_side_by_side_gives_the_same_checks_problems_and_verdicts_in_the_oracles_order(tmp_path: Path) -> None:
    oracles = [_check("rate_a", 100), _check("rate_wrong", 160), _check("rate_b", 120)]
    root1, _ = _quest(tmp_path / "one", wrong_k=160)
    root3, _ = _quest(tmp_path / "three", wrong_k=160)
    checks1, problems1 = _measure(root1, oracles, at_once=1)
    checks3, problems3 = _measure(root3, oracles, at_once=3)
    assert _verdicts(checks3) == _verdicts(checks1)
    assert problems3 == problems1
    assert [c["name"] for c in checks3] == ["rate_a", "rate_wrong", "rate_b"]
    assert [v[3] for v in _verdicts(checks3)] == ["pass", "fail", "pass"], "a planted fault still fails side by side"


def test_checks_on_one_case_still_share_its_trials(tmp_path: Path) -> None:
    oracles = [_check("rate_a", 100), _check("rate_a_again", 100, tolerance=0.04), _check("rate_b", 120)]
    root, log = _quest(tmp_path)
    checks, _problems = _measure(root, oracles, at_once=3)
    trials_of_a = [t for k, t, _s, _e in _rows(log) if k == 100]
    assert len(trials_of_a) == len(set(trials_of_a)), "each trial of the shared case ran once"
    assert {c["name"] for c in checks} == {"rate_a", "rate_a_again", "rate_b"}


def test_no_batch_leaves_its_case_behind(tmp_path: Path) -> None:
    root, _log = _quest(tmp_path)
    _measure(root, ORACLES, at_once=3)
    left = [p.name for p in (root / ".fi" / "trials").iterdir() if p.name.startswith("oracle")]
    assert left == [], "the batch files (the case a check ran) are removed once read"


def test_one_at_a_time_keeps_the_oracles_own_order(tmp_path: Path) -> None:
    # A check of case 100, one of case 120, then one more of case 100 that needs more trials than the first batch: one
    # at a time, the last one's trials run after case 120's, in the order the plan gives the checks.
    oracles = [_check("rate_a", 100), _check("rate_b", 120), _check("rate_a_tight", 100, tolerance=0.004)]
    root, log = _quest(tmp_path)
    asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", oracles,
        timeout_s=300, mean_names=frozenset(), in_each_run=None, most_trials=40, at_once=1))
    ks = [k for k, _t, _s, _e in _rows(log)]
    last_b = max(i for i, k in enumerate(ks) if k == 120)
    assert any(k == 100 for k in ks[last_b + 1:]), "the third check ran after the second, as the plan orders them"


def _fake_mean(seen: dict[str, float], fail_on: str | None = None, takes_s: float = 0.05):
    async def fake(*_args: Any, oracle: dict[str, Any], budget_s: float, **_kw: Any):
        seen[oracle["name"]] = budget_s
        if oracle["name"] == fail_on:
            raise RuntimeError("the batch could not be written")
        await asyncio.sleep(takes_s if oracle["case"]["k"] == 100 else 0.0)
        return {"name": oracle["name"], "value": 0.05, "measured_by": "engine"}, "", False
    return fake


@pytest.mark.parametrize("at_once", [1, 2])
def test_each_check_gets_an_equal_part_of_the_limit_at_any_number_at_once(tmp_path: Path, monkeypatch: Any,
                                                                         at_once: int) -> None:
    # The real case: with "what is left over the checks still to start", the last check to start side by side was given
    # 8052 s of an 8394 s limit (the others had used little wall-clock time), and a rule every trial keeps spends a set
    # part of its share on more trials. Each check now gets the limit over the number of checks, so its share does not
    # depend on what ran beside it or before it. Case 100 has three checks that take time, one after another.
    seen: dict[str, float] = {}
    monkeypatch.setattr(trial_runner, "_measure_mean", _fake_mean(seen, takes_s=0.3))
    oracles = [_check("a1", 100), _check("b1", 120), _check("a2", 100, 0.02), _check("a3", 100, 0.01)]
    root, _log = _quest(tmp_path)
    asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", oracles,
        timeout_s=1200, mean_names=frozenset(), in_each_run=None, at_once=at_once))
    assert seen == pytest.approx({"a1": 300, "b1": 300, "a2": 300, "a3": 300}), "a quarter of the limit each"


def test_a_case_that_raises_stops_the_others_before_the_checks_return(tmp_path: Path, monkeypatch: Any) -> None:
    seen: dict[str, float] = {}
    finished: list[str] = []
    fake = _fake_mean(seen, fail_on="b1")

    async def slow(*args: Any, oracle: dict[str, Any], **kw: Any):
        if oracle["case"]["k"] == 100:
            await asyncio.sleep(2.0)
            finished.append(oracle["name"])
        return await fake(*args, oracle=oracle, **kw)

    monkeypatch.setattr(trial_runner, "_measure_mean", slow)
    oracles = [_check("a1", 100), _check("b1", 120)]
    root, _log = _quest(tmp_path)

    async def run() -> None:
        try:
            await trial_runner.measure_oracles(
                SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", oracles,
                timeout_s=60, mean_names=frozenset(), in_each_run=None, at_once=2)
        except RuntimeError:
            pass
        await asyncio.sleep(2.5)  # a case left running would finish here

    asyncio.run(run())
    assert finished == [], "the other case was stopped, not left running after the error"


def test_the_harness_is_not_rewritten_when_it_already_reads_as_fi_wrote_it(tmp_path: Path) -> None:
    # Batches side by side each copy the quest's code as they start: a harness rewritten in place by one batch while
    # another copied it ran half written, and that batch reported nothing ("did not report (exit code 0)").
    path = tmp_path / "harness.py"
    trial_runner._put_harness(path, "print('fi')\n")
    before = path.stat().st_mtime_ns
    trial_runner._put_harness(path, "print('fi')\n")
    assert path.stat().st_mtime_ns == before, "left as it is"
    path.write_text("print('the experiment')\n", encoding="utf-8")
    trial_runner._put_harness(path, "print('fi')\n")
    assert path.read_text(encoding="utf-8") == "print('fi')\n", "anything else is replaced: nothing the experiment wrote is run"
    assert [p.name for p in tmp_path.iterdir()] == ["harness.py"], "no temporary file is left"


def test_a_harness_another_batch_holds_open_is_used_when_the_spare_copy_cannot_be_removed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # On Windows a file another process holds open can be neither replaced nor removed: the harness that batch wrote is
    # used, and the spare copy left behind does not stop this batch.
    path = tmp_path / "harness.py"
    path.write_text("print('fi')\n", encoding="utf-8")
    real_read = Path.read_text
    reads = iter([OSError("held open"), None])

    def read_text(self: Path, *a: Any, **k: Any) -> str:
        if self == path and (step := next(reads, None)) is not None:
            raise step  # the first look finds the file busy, so FI writes its own copy
        return real_read(self, *a, **k)

    def busy(*_a: Any, **_k: Any) -> None:
        raise PermissionError("held open by another batch")

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(trial_runner.os, "replace", busy)
    monkeypatch.setattr(Path, "unlink", busy)
    trial_runner._put_harness(path, "print('fi')\n")
    assert real_read(path, encoding="utf-8") == "print('fi')\n"


def test_many_batches_side_by_side_all_report(tmp_path: Path) -> None:
    oracles = [_check(f"rate_{k}", k) for k in range(100, 180, 10)]
    root, _log = _quest(tmp_path)
    checks, problems = _measure(root, oracles, at_once=8)
    assert not problems and len(checks) == 8
    assert all(c["mc"]["verdict"] == "pass" for c in checks)


# A check's trials in the processes the cases leave free. The real case: a study's checks on four cases, with sixteen
# settings allowed at once, used 2.7 cores of sixteen; each check's trials ran one after another in one process.

def _pids(log: Path) -> dict[int, set[str]]:
    """Per case (its ``k``): the processes its trials ran in."""
    pids: dict[int, set[str]] = {}
    for path in log.iterdir():
        k, _trial, pid, _ns = path.name.split("-")
        pids.setdefault(int(k), set()).add(pid)
    return pids


def test_one_case_s_trials_run_in_the_processes_left_free_with_the_same_numbers(tmp_path: Path) -> None:
    oracles = [_check("rate_a", 100), _check("rate_a_tight", 100, tolerance=0.004)]
    root1, log1 = _quest(tmp_path / "one")
    root4, log4 = _quest(tmp_path / "four")
    checks1, problems1 = _measure(root1, oracles, at_once=1)
    checks4, problems4 = _measure(root4, oracles, at_once=4)
    assert len(_pids(log1)[100]) == 1 and len(_pids(log4)[100]) > 1, "one case's trials ran in several processes"
    assert _verdicts(checks4) == _verdicts(checks1) and problems4 == problems1
    trials = [t for k, t, _s, _e in _rows(log4) if k == 100]
    assert len(trials) == len(set(trials)), "each trial ran once"


def test_a_planted_fault_still_fails_with_a_case_s_trials_split(tmp_path: Path) -> None:
    root, _log = _quest(tmp_path, wrong_k=160)
    checks, _problems = _measure(root, [_check("rate_wrong", 160), _check("rate_a", 100)], at_once=6)
    assert [v[3] for v in _verdicts(checks)] == ["fail", "pass"]


def test_trials_never_run_in_more_processes_at_once_than_the_settings_at_once(tmp_path: Path) -> None:
    # Two cases and four settings at once: each case's trials in two processes. Measured on the trials' own spans (a
    # process's start-up and end are not seen).
    root, log = _quest(tmp_path)
    _measure(root, [_check("rate_a", 100), _check("rate_b", 120)], at_once=4)
    assert all(len(p) == 2 for p in _pids(log).values()), "each case's trials in two processes"
    spans: dict[str, tuple[float, float]] = {}  # per process: its first trial's start, its last trial's end
    for path in log.iterdir():
        _k, _trial, start, end = path.read_text(encoding="utf-8").split()
        pid = path.name.split("-")[2]
        a, b = spans.get(pid, (float("inf"), 0.0))
        spans[pid] = (min(a, float(start)), max(b, float(end)))
    peak = max(sum(1 for a, b in spans.values() if a <= t < b) for t, _ in spans.values())
    assert 2 < peak <= 4, f"{peak} processes ran trials at once"


def test_trials_past_a_gap_are_not_counted_and_are_read_from_the_store_when_asked(tmp_path: Path,
                                                                                    monkeypatch: Any) -> None:
    # Processes side by side stop at their time limit at different places: one ran trials 0 and 2, the other only 1,
    # not 3. The callers ask next for the trials after those counted, so trial 2 must not be counted before 3 is run.
    root, _log = _quest(tmp_path)
    asked: list[list[int]] = []

    async def batch(*_a: Any, trials: list[dict[str, Any]], **_kw: Any):
        asked.append([t["trial"] for t in trials])
        done = [t for t in trials if t["trial"] != 3] if len(asked) <= 2 else trials
        return [{"trial": t["trial"], "status": "ok", "values": {"rate": 0.01 * t["trial"]}} for t in done], None

    monkeypatch.setattr(trial_runner, "_run_batch", batch)
    store: dict[str, Any] = {}

    async def ask(trials: list[int]):
        return await trial_runner.run_case_trials(
            SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py",
            cell={"k": 100}, trials=trials, timeout_s=60, store=store, parts=2)

    rows, _why, _failed, started = asyncio.run(ask([0, 1, 2, 3, 4, 5]))
    assert started == 3 and [r["rate"] for r in rows] == [0.0, 0.01, 0.02], "only the trials before the gap"
    rows, _why, _failed, started = asyncio.run(ask([3, 4, 5, 6, 7]))
    assert [r["rate"] for r in rows] == [0.03, 0.04, 0.05, 0.06, 0.07] and started == 5
    assert sorted(t for got in asked[2:] for t in got) == [3, 6, 7], "trials 4 and 5 were read from the store, not run again"
