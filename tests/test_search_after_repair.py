"""After a repair of the simulation, every evaluation of the search FI already ran is run again on the repaired code, at
once, with the cell and seeds the search gives it; the search then takes those answers instead of waiting on each design
one after another. Whatever the repair changed, the search's result is the one a fresh search of the repaired code gives.

Each planted fault below changes a number the search reads; each honest repair changes none.
"""

from __future__ import annotations

import asyncio
import copy
import json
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
    import os as _os, uuid as _uuid
    _os.makedirs(r"__COUNT__", exist_ok=True)
    with open(_os.path.join(r"__COUNT__", _uuid.uuid4().hex), "w", encoding="utf-8") as fh:
        fh.write("1")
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
    return len(list(path.iterdir())) if path.is_dir() else 0


MASS = [{"id": "mass", "kind": "mean", "label": "mass", "estimand": "the mass of the design", "unit": "one design"}]


async def _run(root: Path, block: dict[str, Any], log: Any = None, at_once: int = 1, timeout_s: int = 300,
               **protocol: Any) -> optimise.SearchRun:
    return await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                     {"optimisation": block, **protocol}, base_seed=0, timeout_s=timeout_s, log=log,
                                     at_once=at_once)


async def _fresh(root: Path, block: dict[str, Any], **protocol: Any) -> optimise.SearchRun:
    """A search of the code as it is now with FI's record of the earlier one removed: what the answer must be."""
    (root / optimise.RECORD).unlink()
    return await _run(root, block, **protocol)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", sorted(PLANTED))
async def test_a_repair_that_changes_a_number_the_search_reads_gives_the_fresh_search_s_result(
    tmp_path: Path, fault: str,
) -> None:
    root = _quest(tmp_path)
    block = _block()
    first = await _run(root, block)
    _repair(root, *PLANTED[fault])
    log = _Log()
    again = await _run(root, block, log)
    said = again.record["checked_again"]
    assert said["designs"] == said["answered"] == len({json.dumps(r["design"], sort_keys=True) for r in first.rows})
    assert said["same"] < said["designs"] and said["first_difference"], f"{fault}: the change is seen"
    assert any("gave other numbers" in line for line in log.lines)
    fresh = await _fresh(root, block)
    assert again.record["best"] == fresh.record["best"]
    assert [r["objective"] for r in again.rows] == [r["objective"] for r in fresh.rows]
    if fault == "a limit's quantity pointed at another value":
        rows = [r for r in again.rows if r.get("status") == "ok"]
        assert rows and all(r["constraints"]["g"] == r["design"]["x"] - r["design"]["y"] for r in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("radius", [1e-9, 0.3])
async def test_a_repair_that_changes_the_simulation_only_near_one_design_the_earlier_search_ran_gives_the_fresh_result(
    tmp_path: Path, radius: float,
) -> None:
    """A change at one design of the earlier search, or in a small ball around it (a fixed sample of the search missed
    such a change 7 times in 7)."""
    root = _quest(tmp_path)
    block = _block()
    first = await _run(root, block)
    one = [r for r in first.rows if r.get("status") == "ok"][len(first.rows) // 3]["design"]
    _repair(root, "    f = SCALE * bowl(x, y) + noise\n",
            f"    f = SCALE * bowl(x, y) + noise - (10.0 if (x - {one['x']!r}) ** 2 + (y - {one['y']!r}) ** 2 "
            f"<= {radius} ** 2 else 0.0)\n", "simulate.py")
    again = await _run(root, block)
    assert again.record["checked_again"]["same"] < again.record["checked_again"]["designs"]
    fresh = await _fresh(root, block)
    assert again.record["best"] == fresh.record["best"] and again.record["best"]["objective"] < -5


@pytest.mark.asyncio
@pytest.mark.parametrize("at_once", [1, 3])
@pytest.mark.parametrize("repair", sorted(HONEST))
async def test_a_repair_that_changes_no_number_the_search_reads_runs_each_design_once_more(
    tmp_path: Path, repair: str, at_once: int,
) -> None:
    root = _quest(tmp_path)
    block = _block()
    first = await _run(root, block, at_once=at_once)
    searched = _count(root)
    _repair(root, *HONEST[repair])
    log = _Log()
    again = await _run(root, block, log, at_once=at_once)
    said = again.record["checked_again"]
    designs = len({json.dumps(r["design"], sort_keys=True) for r in first.rows})
    assert said["same"] == said["answered"] == said["designs"] == designs, said
    assert "first_difference" not in said
    # Each design once more; with several at once, the baseline (which the search runs on its own) once again on its own.
    alone = 1 if at_once > 1 else 0
    assert _count(root) - searched == (designs + alone) * block["runs_per_evaluation"], \
        "each design of the record ran once more, and the search ran none itself but the baseline"
    assert again.record["best"] == first.record["best"]
    assert any("every one answered gave the same numbers" in line for line in log.lines)


@pytest.mark.asyncio
async def test_a_repair_that_adds_a_result_the_plan_names_reaches_every_row(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    block = _block()
    await _run(root, block, metrics=MASS)
    _repair(root, '"h": x * y', '"h": x * y, "mass": x * x', "simulate.py")
    again = await _run(root, block, metrics=MASS)
    assert "mass" in again.record["checked_again"]["first_difference"]
    assert all("mass" in (r.get("results") or {}) for r in again.rows if r.get("status") == "ok")


@pytest.mark.asyncio
@pytest.mark.parametrize("grid", [
    {"x": [-4.0, 0.0, 4.0], "y": [-4.0, 0.0, 4.0]},
    {"shape": ["cup", "mug"], "x": [-4.0, 4.0], "y": [-4.0, 4.0]},
])
async def test_a_search_with_a_scan_or_alternatives_after_a_repair_gives_the_fresh_search_s_result(
    tmp_path: Path, grid: dict[str, Any],
) -> None:
    root = _quest(tmp_path)
    block = _block(grid=grid, fixed={"scale": 1.0, **({"shape": "cup"} if "shape" in grid else {})})
    first = await _run(root, block)
    searched = _count(root)
    # An honest repair, then one that changes only one design of the scan (at each alternative there is one).
    _repair(root, *HONEST["the same computation written another way"])
    again = await _run(root, block)
    said = again.record["checked_again"]
    assert said["same"] == said["designs"] and again.record["best"] == first.record["best"], said
    scan_runs = searched - len([r for r in first.rows if r.get("stage") != "scan"]) * block["runs_per_evaluation"]
    assert _count(root) - searched <= scan_runs + said["designs"] * block["runs_per_evaluation"]
    _repair(root, "    f = SCALE * base + noise\n",
            "    f = SCALE * base + noise + (1.0 if (x, y) == (-4.0, 4.0) else 0.0)\n", "simulate.py")
    third = await _run(root, block)
    assert any(r["design"] == {"x": -4.0, "y": 4.0} for r in third.rows if r.get("stage") == "scan"), \
        "the changed design is one of the scan's"
    fresh = await _fresh(root, block)
    assert third.record["best"] == fresh.record["best"]
    assert [(r["design"], r["objective"]) for r in third.rows] == [(r["design"], r["objective"]) for r in fresh.rows]


@pytest.mark.asyncio
async def test_a_change_of_the_plan_runs_the_search_again_without_running_the_record_again(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    await _run(root, _block())
    _repair(root, *HONEST["the same computation written another way"])
    again = await _run(root, _block(evaluation_budget={"starts": 2, "per_start": 21}))
    assert "checked_again" not in again.record, "only a change of the simulation's files is run again from the record"


def test_an_answer_run_again_after_a_repair_answers_only_its_own_cell() -> None:
    space = optimise._search.Space(_block()["design_variables"])
    design = {"x": 1.0, "y": 2.0}
    key = optimise._replay_key(space, design, None)
    replay = {key: {"values": {"f": 3.0}, "_cell": {"x": 1.0, "y": 2.0, "scale": 1.0}}}
    asked = {"design": design, "cell": {"x": 1.0, "y": 2.0, "scale": 1.0}}
    assert optimise._answered(replay, space, asked) == {"values": {"f": 3.0}}
    assert optimise._answered(replay, space, {**asked, "cell": {"x": 1.0, "y": 2.0, "scale": 2.0}}) is None
    assert optimise._answered({key: {"values": {"f": 3.0}}}, space, {**asked, "cell": {}}) == {"values": {"f": 3.0}}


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
def test_same_answer_compares_every_number_the_search_reads(old: dict[str, Any], new: dict[str, Any], same: bool) -> None:
    assert (optimise.same_answer(old, new, {"f", "mass"}) == "") is same


@pytest.mark.asyncio
async def test_a_repair_is_searched_again_as_it_is_when_running_the_record_again_would_take_half_its_time(
    tmp_path: Path,
) -> None:
    root = _quest(tmp_path)
    block = _block()
    first = await _run(root, block)
    took = sum(float(r.get("elapsed_s") or 0) for r in first.rows)
    _repair(root, *HONEST["the same computation written another way"])
    log = _Log()
    again = await _run(root, block, log, timeout_s=max(2, int(took * 1.5)))
    assert "checked_again" not in again.record
    assert any("so the search runs again as it is" in line for line in log.lines)


def test_an_answer_from_a_pool_does_not_answer_a_design_the_search_runs_alone() -> None:
    space = optimise._search.Space(_block()["design_variables"])
    design = {"x": 1.0, "y": 2.0}
    cell = {"x": 1.0, "y": 2.0, "scale": 1.0}
    replay = {optimise._replay_key(space, design, None): {"values": {"f": 3.0}, "_cell": cell, "_pooled": True}}
    asked = {"design": design, "cell": cell}
    assert optimise._answered(replay, space, asked) == {"values": {"f": 3.0}}
    assert optimise._answered(replay, space, asked, alone=True) is None
