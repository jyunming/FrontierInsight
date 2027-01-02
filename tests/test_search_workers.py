"""A search's designs are evaluated in processes that stay open (core/search_workers.py). Neutral toy objectives only.

A search started the interpreter, imported the libraries and loaded the simulation again for every design: a design of
0.1 s was counted at 4 to 23 s in seven stored searches, and the search ended after a few of its comparisons."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from core import optimise, search_workers
from core.execution import VenvExecutor
from tests.test_optimise_runner import _block, _quest

PLAIN = '''\
import os


def run_cell(cell):
    return {"f": (cell["x"] - 1.0) ** 2 + (cell["y"] + 1) ** 2, "pid": os.getpid()}
'''
COUNTS = '''\
CALLS = [0]


def run_cell(cell):
    CALLS[0] += 1
    return {"f": cell["x"] + 0.1 * CALLS[0]}
'''
# What it keeps for one scale it uses for every scale.
KEEPS = '''\
KEPT = {}


def run_cell(cell):
    return {"f": cell["x"] * KEPT.setdefault("scale", cell["scale"])}
'''
FAILS_LATER = '''\
CALLS = [0]


def run_cell(cell):
    CALLS[0] += 1
    if CALLS[0] == 3:
        raise ValueError("the third call of this process")
    return {"f": cell["x"]}
'''
DIES = '''\
import os


def run_cell(cell):
    if cell["x"] == 2.0:
        os._exit(7)
    if cell["x"] == 3.0:
        raise ValueError("no such length")
    return {"f": cell["x"]}
'''


def _workers(root: Path, at_once: int = 2, **more: Any) -> search_workers.SearchWorkers:
    return search_workers.SearchWorkers(VenvExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", "run_cell",
                                        at_once=at_once, runs=1, base_seed=0, env=None, thresholds=None, **more)


def _key(root: Path, **more: Any) -> str:
    return search_workers.key_of(_block(**more), root / "code" / "simulate.py", None)


async def _measure(root: Path, cells: list[dict[str, Any]], at_once: int = 2) -> dict[str, Any]:
    return await search_workers.measure(
        VenvExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", "run_cell", cells, objective="f", key=_key(root),
        at_once=at_once, runs=1, base_seed=0, env=None, thresholds=None, budget_s=120)


CELLS = [{"x": float(x), "y": 0.0, "scale": float(1 + x % 2)} for x in range(4)]


@pytest.mark.asyncio
async def test_many_designs_share_a_few_processes_and_give_what_each_gives_on_its_own(tmp_path: Path) -> None:
    root = _quest(tmp_path, PLAIN)
    workers = _workers(root)
    try:
        cells = [{"x": 0.1 * k, "y": -0.2 * k} for k in range(24)]
        got = [a for a, _e, _l in await asyncio.gather(*(workers.evaluate(c, left_s=60) for c in cells))]
    finally:
        await workers.close()
    assert [a["values"]["f"] for a in got] == [(c["x"] - 1.0) ** 2 + (c["y"] + 1) ** 2 for c in cells]
    assert len({a["values"]["pid"] for a in got}) <= 2 and not workers.stopped
    alone, _err, _load = await optimise._evaluate(VenvExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py",
                                                  "run_cell", cells[5], runs=1, base_seed=0, timeout_s=60, env=None,
                                                  thresholds=None)
    assert alone["values"]["f"] == got[5]["values"]["f"] and set(alone) == set(got[5])
    assert not workers._live and not any(p.exists() for p in workers._scratch), "no process and no folder is left"


@pytest.mark.asyncio
async def test_processes_are_shared_only_when_the_results_are_the_same(tmp_path: Path) -> None:
    plain = await _measure(_quest(tmp_path / "a", PLAIN), CELLS)
    assert plain["ok"] and plain["unsteady"] == ["pid"], plain  # (a number that changes by itself is not compared)
    assert plain["alone_s"] < plain["own_process_s"]
    counts = await _measure(_quest(tmp_path / "b", COUNTS), CELLS)
    assert not counts["ok"] and "f differed" in counts["why"], counts
    keeps = await _measure(_quest(tmp_path / "c", KEEPS), CELLS)
    assert not keeps["ok"] and "f differed" in keeps["why"], keeps


@pytest.mark.asyncio
async def test_what_was_found_is_of_the_code_and_the_plan_it_was_found_for(tmp_path: Path) -> None:
    root = _quest(tmp_path, PLAIN)
    assert search_workers.found(root, _key(root)) is None
    assert (await _measure(root, CELLS))["ok"] and search_workers.found(root, _key(root))["ok"]
    assert search_workers.found(root, _key(root, runs_per_evaluation=7)) is None
    (root / "code" / "simulate.py").write_text(COUNTS, encoding="utf-8")
    assert search_workers.found(root, _key(root)) is None


def test_runs_that_differ_under_the_same_mean_are_not_the_same_result() -> None:
    a, b = ({"values": {"f": 2.0}, "trials": [{"f": x}, {"f": y}]} for x, y in ((1.0, 3.0), (3.0, 1.0)))
    assert search_workers.differing(a, b) == {"f"} and not search_workers.differing(a, dict(a))


@pytest.mark.asyncio
async def test_a_failure_is_not_blamed_on_the_design_before_it_ran_on_its_own(tmp_path: Path) -> None:
    root = _quest(tmp_path, FAILS_LATER)
    workers = _workers(root, at_once=1)
    try:
        got = [(await workers.evaluate({"x": float(k)}, left_s=60))[0] for k in range(5)]
    finally:
        await workers.close()
    assert [a.get("values", {}).get("f") for a in got] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert "not on its own" in workers.stopped


@pytest.mark.asyncio
async def test_a_design_that_ends_its_process_fails_alone(tmp_path: Path) -> None:
    root = _quest(tmp_path, DIES)
    workers = _workers(root, at_once=1)
    try:
        got = [(await workers.evaluate({"x": float(k)}, left_s=60))[0] for k in (1, 2, 3, 4)]
    finally:
        await workers.close()
    assert got[0]["values"]["f"] == 1.0 and got[3]["values"]["f"] == 4.0
    assert got[1].get("process") and "stopped" in got[1]["failed"]
    assert "no such length" in got[2]["failed"] and not workers.stopped


def _replaced_after(monkeypatch: pytest.MonkeyPatch, designs: int) -> None:
    """A process is replaced after ``designs`` designs, however long its start took."""
    monkeypatch.setattr(search_workers, "DESIGNS_PER_PROCESS", designs)
    monkeypatch.setattr(search_workers, "STARTS_WORTH", 0.0)


@pytest.mark.asyncio
async def test_a_process_is_kept_until_its_designs_took_many_times_its_start(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Of designs done in milliseconds, a fixed number is over long before the next process has started: the search
    waited for starts most of its time."""
    monkeypatch.setattr(search_workers, "DESIGNS_PER_PROCESS", 2)
    workers = _workers(_quest(tmp_path, PLAIN), at_once=1, unsteady={"pid"})
    try:
        got = [(await workers.evaluate({"x": float(k), "y": 0.0}, left_s=60))[0] for k in range(6)]
        assert len({a["values"]["pid"] for a in got}) == 1, "six quick designs are not worth a second start"
        (worker,) = workers._live
        assert 0 < worker.busy_s < search_workers.STARTS_WORTH * worker.start_s
        worker.busy_s = search_workers.STARTS_WORTH * worker.start_s
        later = [(await workers.evaluate({"x": float(k), "y": 0.0}, left_s=60))[0] for k in range(2)]
    finally:
        await workers.close()
    assert later[0]["values"]["pid"] == got[0]["values"]["pid"] != later[1]["values"]["pid"] and not workers.wrong


@pytest.mark.asyncio
async def test_a_leftover_seen_late_ends_the_sharing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _replaced_after(monkeypatch, 3)
    root = _quest(tmp_path, COUNTS)
    workers = _workers(root, at_once=1)
    try:
        got = [(await workers.evaluate({"x": float(k)}, left_s=60))[0] for k in range(5)]
    finally:
        await workers.close()
    assert workers.wrong.startswith("f differed") and workers.stopped == workers.wrong
    assert got[4]["values"]["f"] == pytest.approx(4.1), "the designs after it have a process each"
    assert workers.gate.most_at_once == 1, "no process ran beside the one the memory was asked for"


@pytest.mark.asyncio
async def test_the_last_design_of_a_process_is_evaluated_again_when_the_search_ends(tmp_path: Path) -> None:
    for source, wrong in ((COUNTS, True), (PLAIN, False)):
        workers = _workers(_quest(tmp_path / str(wrong), source), at_once=2, unsteady={"pid"})
        for k in range(3):
            await workers.evaluate({"x": float(k), "y": 0.0}, left_s=60)
        await workers.close(check_s=60)
        assert bool(workers.wrong) is wrong, workers.wrong


@pytest.mark.asyncio
async def test_designs_that_wait_get_the_process_that_takes_the_place_of_one_that_ended(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _replaced_after(monkeypatch, 2)
    workers = _workers(_quest(tmp_path, PLAIN), at_once=1, unsteady={"pid"})
    try:
        got = [a for a, _e, _l in await asyncio.gather(*(workers.evaluate({"x": float(k), "y": 0.0}, left_s=60) for k in range(6)))]
    finally:
        await workers.close()
    assert all("values" in a for a in got), got
    assert len({a["values"]["pid"] for a in got}) >= 3 and not workers.wrong and workers.gate.most_at_once == 1


@pytest.mark.asyncio
async def test_what_a_process_wrote_is_kept_when_a_later_design_runs_out_of_its_time(tmp_path: Path) -> None:
    root = _quest(tmp_path, "import time\nfrom pathlib import Path\n\n\ndef run_cell(cell):\n    time.sleep(cell['x'])\n"
                            "    Path('raw').mkdir(exist_ok=True)\n    Path(f\"raw/{cell['x']}.txt\").write_text('whole')\n"
                            "    return {'f': cell['x']}\n")
    workers = _workers(root, at_once=1)
    try:
        assert "values" in (await workers.evaluate({"x": 0.0}, left_s=60))[0]
        assert (await workers.evaluate({"x": 2.0}, left_s=0.5))[0]["stop"] == "time"
        assert (await workers.evaluate({"x": 0.01}, left_s=60))[0]["values"]["f"] == 0.01
    finally:
        await workers.close()
    assert (root / "raw" / "0.0.txt").read_text(encoding="utf-8") == "whole" and workers._number == 1


@pytest.mark.asyncio
async def test_a_design_past_its_time_is_stopped_and_the_next_one_runs(tmp_path: Path) -> None:
    root = _quest(tmp_path, "import time\n\n\ndef run_cell(cell):\n    time.sleep(cell['x'])\n    return {'f': cell['x']}\n")
    workers = _workers(root, at_once=1)
    try:
        assert "values" in (await workers.evaluate({"x": 0.0}, left_s=60))[0]
        assert (await workers.evaluate({"x": 600.0}, left_s=1.0))[0]["stop"] == "time"
        assert (await workers.evaluate({"x": 0.01}, left_s=60))[0]["values"]["f"] == 0.01
    finally:
        await workers.close()


@pytest.mark.asyncio
async def test_a_search_gives_the_same_record_with_and_without_shared_processes(tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    block = _block(evaluation_budget={"starts": 2, "per_start": 60})
    block.pop("numerical_settings", None)
    simulate = PLAIN.replace(', "pid": os.getpid()', "")
    records = {}

    async def worth_it(*_a: Any, **_k: Any) -> dict[str, Any]:  # whether it saves time is measured, and a busy computer finds it does not
        return {"ok": True, "why": "", "alone_s": 0.01, "together_s": 0.01, "start_s": 0.3, "own_process_s": 0.5, "unsteady": []}

    monkeypatch.setattr(search_workers, "measure", worth_it)
    for share in (True, False):
        if not share:
            monkeypatch.setattr(search_workers, "can_share", lambda *_a: False)
        root = _quest(tmp_path / str(share), simulate)
        await optimise.run_search(VenvExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py",
                                  {"optimisation": block}, base_seed=0, timeout_s=400, at_once=4)
        records[share] = json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))
    assert records[True]["processes"]["designs"] >= 50 and not records[True]["processes"]["why_ended"]
    assert "processes" not in records[False]
    assert records[True]["best"] == records[False]["best"] and records[True]["evaluations"] == records[False]["evaluations"]


@pytest.mark.asyncio
async def test_a_search_whose_processes_carried_something_over_is_made_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What the first comparison of a few designs did not show (here: a counter that matters from the 9th call on)."""
    _replaced_after(monkeypatch, 12)
    simulate = ("CALLS = [0]\n\n\ndef run_cell(cell):\n    CALLS[0] += 1\n"
                "    return {'f': (cell['x'] - 1.0) ** 2 + (cell['y'] + 1) ** 2 + (5.0 if CALLS[0] > 8 else 0.0)}\n")
    block = _block(evaluation_budget={"starts": 2, "per_start": 60})
    block.pop("numerical_settings", None)
    root = _quest(tmp_path, simulate)
    await optimise.run_search(VenvExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py",
                              {"optimisation": block}, base_seed=0, timeout_s=400, at_once=4)
    record = json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))
    assert "processes" not in record and record["evaluations"]["search"] >= 50, record["evaluations"]
    ledger = [json.loads(line) for line in (root / optimise.LEDGER_PATH).read_text(encoding="utf-8").splitlines()]
    seen = [r for r in ledger if isinstance(r.get("design"), dict) and isinstance(r.get("objective"), (int, float))]
    assert seen and all(r["objective"] == pytest.approx((r["design"]["x"] - 1) ** 2 + (r["design"]["y"] + 1) ** 2) for r in seen)


async def _search(root: Path, at_once: int) -> dict[str, Any]:
    block = _block(evaluation_budget={"starts": 2, "per_start": 60})
    block.pop("numerical_settings", None)
    await optimise.run_search(VenvExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py",
                              {"optimisation": block}, base_seed=0, timeout_s=400, at_once=at_once)
    return json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_a_search_that_goes_on_after_a_stop_checks_the_processes_it_had(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stopped after 90 designs of one process, the results from the 40th on carry something over; the designs left to
    evaluate are too few for the next process to show it."""
    simulate = ("CALLS = [0]\n\n\ndef run_cell(cell):\n    CALLS[0] += 1\n"
                "    return {'f': (cell['x'] - 1.0) ** 2 + (cell['y'] + 1) ** 2 + (5.0 if CALLS[0] >= 40 else 0.0)}\n")
    root = _quest(tmp_path, simulate)
    journal, written = optimise._journal, [0]

    class Stopped(BaseException):
        pass

    def stop_after_90(*args: Any) -> None:
        journal(*args)
        written[0] += 1
        if written[0] == 90:
            raise Stopped

    monkeypatch.setattr(optimise, "_journal", stop_after_90)
    with pytest.raises(Stopped):
        await _search(root, 1)
    monkeypatch.setattr(optimise, "_journal", journal)
    await _search(root, 1)
    ledger = [json.loads(line) for line in (root / optimise.LEDGER_PATH).read_text(encoding="utf-8").splitlines()]
    seen = [r for r in ledger if isinstance(r.get("design"), dict) and isinstance(r.get("objective"), (int, float))]
    assert len(seen) > 90
    assert all(r["objective"] == pytest.approx((r["design"]["x"] - 1) ** 2 + (r["design"]["y"] + 1) ** 2) for r in seen)


@pytest.mark.asyncio
async def test_a_search_that_goes_on_keeps_what_sound_processes_gave(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path, PLAIN.replace(', "pid": os.getpid()', ""))
    journal, written = optimise._journal, [0]

    class Stopped(BaseException):
        pass

    def stop_after_90(*args: Any) -> None:
        journal(*args)
        written[0] += 1
        if written[0] == 90:
            raise Stopped

    monkeypatch.setattr(optimise, "_journal", stop_after_90)
    monkeypatch.setattr(search_workers.SearchWorkers, "_check", lambda *_a: asyncio.sleep(0))  # stopped before it could check
    with pytest.raises(Stopped):
        await _search(root, 1)
    monkeypatch.undo()
    lines = (root / optimise.JOURNAL).read_text(encoding="utf-8").splitlines()[1:]
    assert len(search_workers.unchecked([json.loads(line) for line in lines])) == 1
    record = await _search(root, 1)
    assert record["resumed"]["evaluations_taken_from_the_stopped_search"] == 90
    assert record["processes"]["last_designs_not_run_again"] == 0 and not record["notes"]


@pytest.mark.asyncio
@pytest.mark.parametrize("again", [{"stop": "time"}, {"failed": "the process was stopped", "process": True}])
async def test_a_process_whose_check_gave_no_answer_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, again: dict[str, Any]) -> None:
    alone = search_workers.SearchWorkers.alone

    async def no_answer(self: Any, cell: Any, left_s: float, seed_key: str = "", name: str = "eval") -> Any:
        return (dict(again), "", "") if name == "again" else await alone(self, cell, left_s, seed_key, name)

    monkeypatch.setattr(search_workers.SearchWorkers, "alone", no_answer)
    record = await _search(_quest(tmp_path, PLAIN.replace(', "pid": os.getpid()', "")), 1)
    assert record["best"] and record["processes"]["last_designs_not_run_again"] == 1
    assert any("second evaluation gave no answer" in line for line in optimise.summary_lines(record))


@pytest.mark.asyncio
async def test_a_check_cut_off_by_the_end_of_the_search_is_still_to_be_made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _replaced_after(monkeypatch, 2)
    workers = _workers(_quest(tmp_path, "import time\n\n\ndef run_cell(cell):\n    time.sleep(cell['x'])\n    return {'f': cell['x']}\n"), at_once=1)
    for x in (0.0, 3.0):
        await workers.evaluate({"x": x}, left_s=60)
    waiting = asyncio.ensure_future(workers.evaluate({"x": 0.0}, left_s=60))
    while not any(w.number == 2 and w.given for w in workers._live):  # the new process evaluates the last design again
        await asyncio.sleep(0.02)
    await workers.close()
    await asyncio.gather(waiting, return_exceptions=True)
    assert len(workers._to_check) == 1


@pytest.mark.asyncio
async def test_a_design_does_not_wait_for_memory_when_another_process_gets_free(tmp_path: Path) -> None:
    """Memory for one process only: the second design is given to the first process, not kept for one that cannot start."""
    from core.execution import SettingsGate

    gate = SettingsGate(2, free_mb=lambda: 100.0, total_mb=8000.0)
    gate.note(50.0)  # what one holds; the free memory is under the computer's reserve
    workers = _workers(_quest(tmp_path, PLAIN), gate=gate)
    try:
        got = await asyncio.gather(*(workers.evaluate({"x": float(k), "y": 0.0}, left_s=30) for k in range(4)))
        assert all("values" in a for a, _e, _l in got) and gate.most_at_once == 1
        assert "values" in (await workers.alone({"x": 9.0, "y": 0.0}, 30))[0], "an idle process gives up its place"
    finally:
        await workers.close()


def test_what_a_search_in_shared_processes_takes_and_how_many_designs_fit() -> None:
    cost = {"alone_s": 0.5, "together_s": 2.0, "start_s": 30.0}
    # 150.5 s of designs are not worth a second start of 30 s; of a start of 1 s they are, after each hundred designs
    assert search_workers.search_seconds(cost, 101, 50) == pytest.approx(50.5 + 100.0 + 2 * 30.0)
    assert search_workers.search_seconds({**cost, "start_s": 1.0}, 101, 50) == pytest.approx(50.5 + 100.0 + 3 * 1.0)
    from core import cost_model as cm

    model = cm.CostModel(terms={"wall_per_evaluation": cm.Term(0.5, cm.MEASURED), "search_start": cm.Term(30.0, cm.MEASURED),
                                "scan": cm.Term(0.0, cm.MEASURED)})
    assert cm.search_plan(model, 100.0, analysis_s=0.0, check_runs=0).evaluations == 140


def test_a_newer_price_of_a_process_for_each_design_replaces_the_shared_one(tmp_path: Path) -> None:
    from core import cost_model as cm

    cm.keep_measured(tmp_path, per_evaluation_s=0.5, wall_per_evaluation_s=0.1, search_start_s=20.0, design="d")
    assert cm.read(tmp_path).seconds("wall_per_evaluation") == 0.1
    cm.keep_measured(tmp_path, per_evaluation_s=9.0, design="d")
    assert cm.read(tmp_path).seconds("wall_per_evaluation") is None and cm.read(tmp_path).seconds("search_start") is None


@pytest.mark.parametrize("coarse", [False, True])
@pytest.mark.asyncio
async def test_the_study_is_priced_at_what_a_design_costs_in_a_process_that_stays_open(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coarse: bool) -> None:
    import time
    from types import SimpleNamespace

    from core import cost_model as cm
    from tests.test_cost_wiring import _engine

    if coarse:  # a clock that moves in steps longer than a design takes (Windows: 16 ms) must not price a design at nothing
        monkeypatch.setattr(search_workers, "time", SimpleNamespace(
            monotonic=lambda: float(time.monotonic() // 5 * 5), perf_counter=time.perf_counter, time=time.time, sleep=time.sleep))
    eng, runner, block = await _engine(tmp_path, per_start=200)
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    kept, model = search_workers.found(eng.quest_root, search_workers.key_of(block, runner.simulate, {})), cm.read(eng.quest_root)
    assert kept and kept["ok"], kept
    assert model.seconds("per_evaluation") == kept["alone_s"] < kept["own_process_s"] / 2
    assert model.seconds("search_start") == pytest.approx(2 * kept["start_s"]) and model.seconds("wall_per_evaluation") < kept["own_process_s"]
