"""After a repair of the simulation, the search FI already ran answers the new one only when a sample of its evaluations,
run again on the repaired code with the same cells and seeds, gives the same numbers (and the coarse scan does too).

Each planted fault below changes a number the search reads; the search must run again. Each honest repair changes no
number the search reads; the record must answer the search, at the cost of the sample and the scan only.
"""

from __future__ import annotations

import asyncio
import copy
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from core import optimisation_plan as op
from core import optimise
from core.execution import ExecutionResult


SIMULATE = '''\
import random

from model.core import bowl

SCALE = 1.0


def run_trial(cell, trial_id, seed):
    with open(r"__COUNT__", "a", encoding="utf-8") as fh:
        fh.write("1\\n")
    rng = random.Random(seed)
    draws = [rng.gauss(0.0, 1.0) for k in range(8)]
    noise = 0.001 * sum(draws) / len(draws)
    x, y = cell["x"], cell["y"]
    f = SCALE * bowl(x, y) + noise
    f += 0.5 if cell.get("shape") == "mug" else 0.0
    return {"f": f, "g": x + y, "h": x * y}
'''

MODEL = '''\
def bowl(x, y):
    return (x - 2) ** 2 + (y + 1) ** 2
'''

BLOCK: dict[str, Any] = {
    "objective": {"quantity": "f", "direction": "minimise", "unit": "J"},
    "design_variables": [
        {"name": "x", "low": -5.0, "high": 5.0, "kind": "continuous"},
        {"name": "y", "low": -5.0, "high": 5.0, "kind": "continuous"},
    ],
    "fixed": {"scale": 1.0},
    "baseline": {"values": {"x": 0.0, "y": 0.0}, "source": "the design in use"},
    "constraints": [{"quantity": "g", "limit": "<= 20"}],
    "runs_per_evaluation": 2,
    "evaluation_budget": {"starts": 2, "per_start": 20},
    "search_method": "bounded_local",
}

# (the text replaced, its replacement, the file) for each planted fault: every one changes a number the search reads.
PLANTED = {
    "a change only in the later random draws": (
        "draws = [rng.gauss(0.0, 1.0) for k in range(8)]",
        "draws = [rng.gauss(0.0, 1.0) * (1.5 if k >= 6 else 1.0) for k in range(8)]", "simulate.py"),
    "a module constant": ("SCALE = 1.0", "SCALE = 1.000001", "simulate.py"),
    "a helper in another file": ("(y + 1) ** 2", "(y + 1.0001) ** 2", "model/core.py"),
    "a limit's quantity pointed at another value": ('"g": x + y', '"g": x - y', "simulate.py"),
}

# Repairs that change no number the search reads.
HONEST = {
    "the same computation written another way": (
        "    f = SCALE * bowl(x, y) + noise\n", "    base = bowl(x, y)\n    f = SCALE * base + noise\n", "simulate.py"),
    "a returned value the search does not read renamed": ('"h": x * y', '"xy": x * y', "simulate.py"),
}


class LocalExecutor:
    async def execute(self, cmd: list[str], *, cwd: Path, timeout_s: int, env: dict[str, str] | None = None) -> ExecutionResult:
        started = time.monotonic()
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(cwd), stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE, env=env)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            timed_out = False
        except asyncio.TimeoutError:
            proc.kill()
            out, err = await proc.communicate()
            timed_out = True
        return ExecutionResult(proc.returncode if proc.returncode is not None else -1, out.decode(errors="replace"),
                               err.decode(errors="replace"), time.monotonic() - started, timed_out)


class _Log:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def _add(self, msg: str, *args: Any) -> None:
        self.lines.append(msg % args if args else msg)

    info = warning = error = _add


def _block(**changes: Any) -> dict[str, Any]:
    block = copy.deepcopy(BLOCK)
    block.update(changes)
    fixed, why = op.normalize(block)
    assert why is None, why
    return fixed


def _quest(tmp_path: Path) -> Path:
    root = tmp_path / "quest"
    (root / "code" / "model").mkdir(parents=True)
    (root / ".fi").mkdir()
    (root / "code" / "simulate.py").write_text(SIMULATE.replace("__COUNT__", str(tmp_path / "count.txt")),
                                               encoding="utf-8")
    (root / "code" / "model" / "core.py").write_text(MODEL, encoding="utf-8")
    return root


def _repair(root: Path, old: str, new: str, name: str) -> None:
    path = root / "code" / name
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    path.write_text(text.replace(old, new), encoding="utf-8")


def _count(root: Path) -> int:
    path = root.parent / "count.txt"
    return len(path.read_text(encoding="utf-8").splitlines()) if path.is_file() else 0


MASS = [{"id": "mass", "kind": "mean", "label": "mass", "estimand": "the mass of the design", "unit": "one design"}]


async def _run(root: Path, block: dict[str, Any], log: Any = None, **protocol: Any) -> optimise.SearchRun:
    return await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                     {"optimisation": block, **protocol}, base_seed=0, timeout_s=300, log=log)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", sorted(PLANTED))
async def test_a_repair_that_changes_a_number_the_search_reads_runs_the_search_again(tmp_path: Path, fault: str) -> None:
    root = _quest(tmp_path)
    block = _block()
    first = await _run(root, block)
    assert first.record["evaluations"]["search"] > optimise.REUSE_SAMPLE
    _repair(root, *PLANTED[fault])
    log = _Log()
    again = await _run(root, block, log)
    said = again.record["reused_on_sample"]
    assert said.get("differs"), f"{fault}: the sample must find the change"
    assert "evaluations_from_record" not in said
    assert any("runs again" in line for line in log.lines)
    # The search ran on the repaired code: its every evaluation is this code's (none is the earlier record's).
    rows = [r for r in again.rows if r.get("status") == "ok"]
    assert rows
    if fault == "a limit's quantity pointed at another value":
        assert all(r["constraints"]["g"] == pytest.approx(r["design"]["x"] - r["design"]["y"]) for r in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("repair", sorted(HONEST))
async def test_a_repair_that_changes_no_number_the_search_reads_is_answered_from_the_record(
    tmp_path: Path, repair: str,
) -> None:
    root = _quest(tmp_path)
    block = _block()
    first = await _run(root, block)
    searched = _count(root)
    _repair(root, *HONEST[repair])
    log = _Log()
    again = await _run(root, block, log)
    said = again.record["reused_on_sample"]
    assert "differs" not in said, said
    assert said["evaluations_from_record"] == first.record["evaluations"]["search"]
    runs = block["runs_per_evaluation"]
    assert _count(root) - searched == said["compared"] * runs, "only the sample ran again"
    assert said["compared"] <= optimise.REUSE_SAMPLE
    assert again.record["best"] == first.record["best"]
    assert any("gave the same numbers" in line for line in log.lines)


@pytest.mark.asyncio
async def test_a_repair_that_changes_only_a_coarse_scan_setting_runs_the_search_again(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    block = _block(grid={"x": [-4.0, 0.0, 4.0], "y": [-4.0, 0.0, 4.0]})
    await _run(root, block)
    searched = _count(root)
    # Only at one design of the scan, which no evaluation of the search is at.
    _repair(root, "    f = SCALE * bowl(x, y) + noise\n",
            "    f = SCALE * bowl(x, y) + noise + (1.0 if (x, y) == (-4.0, 4.0) else 0.0)\n", "simulate.py")
    log = _Log()
    again = await _run(root, block, log)
    said = again.record["reused_on_sample"]
    assert "differs" not in said, "the sample does not reach the scan's corner"
    assert said["scan_differs"], "the scan, run again, finds it"
    assert any("not used after all" in line for line in log.lines)
    rows = [r for r in again.rows if r.get("stage") != "scan"]
    assert _count(root) - searched >= (len(rows) - said["compared"]) * block["runs_per_evaluation"], \
        "every evaluation but the sample's ran again on the repaired code"


@pytest.mark.asyncio
async def test_a_change_of_the_plan_runs_the_search_again_without_a_sample(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    await _run(root, _block())
    searched = _count(root)
    _repair(root, *HONEST["the same computation written another way"])
    again = await _run(root, _block(evaluation_budget={"starts": 2, "per_start": 21}))
    assert "reused_on_sample" not in again.record, "only a change of the simulation's files may be answered from a sample"
    assert _count(root) > searched


def test_the_sample_takes_each_baseline_best_and_start_first() -> None:
    rows = [{"n": i + 1, "stage": "baseline" if i == 0 else "search", "start": 0 if i < 20 else 1, "status": "ok",
             "objective": float(abs(i - 13)), "design": {"x": float(i)}} for i in range(40)]
    rows[5]["status"], rows[5]["objective"] = "failed", None
    picked = [r["n"] for r in optimise._reuse_sample(rows, "minimise")]
    assert len(picked) == optimise.REUSE_SAMPLE and picked == sorted(picked)
    assert {1, 14, 21, 6} <= set(picked), "the baseline, the best, the first of each start and a failed one"


@pytest.mark.parametrize(("old", "new", "same"), [
    ({"values": {"f": 1.0}}, {"values": {"f": 1.0}}, True),
    ({"values": {"f": 1.0}}, {"values": {"f": 1.0 + 1e-15}}, False),
    ({"values": {"f": True}}, {"values": {"f": 1}}, False),
    ({"values": {"f": 2}}, {"values": {"f": 2.0}}, True),
    ({"values": {"f": float("nan")}}, {"values": {"f": float("nan")}}, True),
    ({"values": {"f": 1.0, "g": 2.0}}, {"values": {"f": 1.0}}, False),
    ({"failed": "a"}, {"failed": "a"}, True),
    ({"failed": "a"}, {"failed": "b"}, False),
    ({"failed": "a"}, {"values": {"f": 1.0}}, False),
    ({"values": {"f": 1.0}}, {"failed": "a"}, False),
    ({"values": {"f": 1.0}}, {"values": {"f": 1.0, "mass": 2.0}}, False),
    ({"values": {"f": 1.0}}, {"values": {"f": 1.0, "unread": 2.0}}, True),
])
def test_same_answer_compares_every_recorded_number(old: dict[str, Any], new: dict[str, Any], same: bool) -> None:
    assert (optimise.same_answer(old, new, {"f", "mass"}) == "") is same


@pytest.mark.asyncio
async def test_a_repair_that_adds_a_result_the_plan_names_runs_the_search_again(tmp_path: Path) -> None:
    """The record has no value of the named result (the old code did not return it): reusing the record would leave the
    repaired result out of every row of the search."""
    root = _quest(tmp_path)
    block = _block()
    await _run(root, block, metrics=MASS)
    _repair(root, '"h": x * y', '"h": x * y, "mass": x * x', "simulate.py")
    again = await _run(root, block, metrics=MASS)
    said = again.record["reused_on_sample"]
    assert "mass" in said.get("differs", ""), said
    assert all("mass" in (r.get("results") or {}) for r in again.rows if r.get("status") == "ok")


@pytest.mark.asyncio
@pytest.mark.parametrize("grid", [
    {"x": [-4.0, 0.0, 4.0], "y": [-4.0, 0.0, 4.0]},
    {"shape": ["cup", "mug"], "x": [-4.0, 4.0]},
])
async def test_an_honest_repair_of_a_search_with_a_scan_or_alternatives_is_answered_from_the_record(
    tmp_path: Path, grid: dict[str, Any],
) -> None:
    root = _quest(tmp_path)
    block = _block(grid=grid, fixed={"scale": 1.0, **({"shape": "cup"} if "shape" in grid else {})})
    first = await _run(root, block)
    searched = _count(root)
    _repair(root, *HONEST["the same computation written another way"])
    again = await _run(root, block)
    said = again.record["reused_on_sample"]
    assert "differs" not in said and said["scan_differs"] == "", said
    assert said["evaluations_from_record"] == first.record["evaluations"]["search"]
    assert again.record["best"] == first.record["best"]
    evaluated = [r for r in first.rows if r.get("stage") != "scan"]
    runs = block["runs_per_evaluation"]
    assert _count(root) - searched <= searched - (len(evaluated) - said["compared"]) * runs,         "no evaluation of the record ran again but the sample's (the scan and the sample did)"


def test_the_sample_takes_the_best_design_that_meets_every_limit() -> None:
    rows = [{"n": i + 1, "stage": "baseline" if i == 0 else "search", "start": 0, "status": "ok",
             "objective": float(40 - i), "feasible": i < 30, "design": {"x": float(i)}} for i in range(40)]
    picked = {r["n"] for r in optimise._reuse_sample(rows, "minimise")}
    assert 30 in picked, "the best design that meets every limit (the one the search reports)"


def test_the_sample_takes_one_failed_design_of_each_reason() -> None:
    rows = [{"n": i + 1, "stage": "search", "start": 0, "status": "failed" if i in (3, 4, 25) else "ok",
             "reason": "diverged" if i in (3, 4) else "nan" if i == 25 else "", "objective": float(i),
             "design": {"x": float(i)}} for i in range(60)]
    picked = {r["n"] for r in optimise._reuse_sample(rows, "minimise")}
    assert {4, 26} <= picked


@pytest.mark.asyncio
async def test_a_scan_with_no_time_left_to_run_leaves_nothing_of_the_record_to_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _quest(tmp_path)
    block = _block(grid={"x": [-4.0, 0.0, 4.0], "y": [-4.0, 0.0, 4.0]})
    await _run(root, block)
    _repair(root, *HONEST["the same computation written another way"])
    late = {"on": False}
    real_time = optimise.time

    class Clock:  # optimise's clock only: once the search has started, its time is up
        def __getattr__(self, name: str) -> Any:
            return getattr(real_time, name)

        @staticmethod
        def monotonic() -> float:
            return real_time.monotonic() + (10_000.0 if late["on"] else 0.0)

    real_compare = optimise._search.compare

    def compare(*a: Any, **k: Any) -> Any:
        late["on"] = True
        return real_compare(*a, **k)

    monkeypatch.setattr(optimise, "time", Clock())
    monkeypatch.setattr(optimise._search, "compare", compare)
    again = await _run(root, block)
    said = again.record["reused_on_sample"]
    assert said["scan_differs"] == "the coarse scan had no time left to run", said
    assert len([r for r in again.rows if r.get("stage") != "scan"]) <= said["compared"],         "no recorded answer but the sample's reached the search"
