"""Every setting of a search study's coarse scan is run again at the best design found, and FI's tables say so.

core/optimise.py ``run_at_best`` and core/optimise_search.py ``at_best_plan`` / ``at_best_says``: after the search and
its check, the scan's settings (at the starting design) are run again at the best design found for their alternative, on
seeds the search did not use; the trial record then holds those values, the per-setting tables open with which design
the rows are at, and a scan that maps the design itself is left as it is (and said so). Neutral toy simulations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from core import optimise
from core import optimise_search as osearch
from core import results_by_setting
from tests.test_optimise_runner import LocalExecutor, _block, _quest

ANALYSIS = ("import json, os\nbest = json.load(open(os.environ['FI_BEST_DESIGN']))\n"
            "print('RESULT_JSON: ' + json.dumps({'best_f': best['best']['objective']}))\n")


def _top(path: Path) -> list[dict]:
    return [c for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c.get("level") is None]


async def _execute(tmp_path: Path, **changes) -> tuple[Path, dict]:
    root = _quest(tmp_path)
    (root / "code" / "experiment.py").write_text(ANALYSIS, encoding="utf-8")
    protocol = {"optimisation": _block(evaluation_budget={"starts": 2, "per_start": 20}, **changes)}
    runner = optimise.OptimisationRunner(LocalExecutor(), quest_root=root, protocol=protocol,
                                         simulate=root / "code" / "simulate.py", analysis=root / "code" / "experiment.py")
    result = await runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=300)
    assert result.returncode == 0, result.stderr
    return root, json.loads((root / osearch.AT_BEST_RECORD).read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_the_scan_settings_are_run_again_at_the_best_design_and_the_tables_say_so(tmp_path: Path) -> None:
    root, rec = await _execute(tmp_path, grid={"scale": [1.0, 2.0, 3.0]})
    best = json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))["best"]["design"]
    assert rec["done"] is True and rec["settings"] == 3 and rec["seed"] == 0 + osearch.AT_BEST_SEED_OFFSET
    again = _top(root / "raw" / "trials.json")
    assert sorted(c["cell"]["scale"] for c in again) == [1.0, 2.0, 3.0]
    assert all(c["cell"]["x"] == best["x"] and c["cell"]["y"] == best["y"] for c in again), "every row at the best design"
    assert all(c["cell"]["x"] == 0.0 for c in _top(root / optimise.SCAN_DIR / "trials.json")), "the scan's copy is kept"
    note = results_by_setting.design_note(root)
    assert note.startswith("Each setting was run again at the best design the search found")


@pytest.mark.asyncio
async def test_a_scan_that_maps_the_design_itself_is_left_as_scanned_and_said_so(tmp_path: Path) -> None:
    root, rec = await _execute(tmp_path, grid={"x": [-2.0, 1.0]})
    assert rec["done"] is False and "maps the design itself" in rec["why"]
    assert sorted(c["cell"]["x"] for c in _top(root / "raw" / "trials.json")) == [-2.0, 1.0]
    assert "starting design (the baseline)" in results_by_setting.design_note(root)


def test_each_alternative_gets_its_own_best_and_one_not_searched_keeps_the_start() -> None:
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug", "bowl"]})
    base = {"x": 0.0, "y": 0.0}
    summary = {"cells": [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, **base}} for s in ("cup", "mug", "bowl")]}
    record = {"best": {"design": {"x": 2.0, "y": -1.0}}, "compared": {"levels": [
        {"level": {"shape": "cup"}, "best": {"design": {"x": 2.0, "y": -1.0}}},
        {"level": {"shape": "mug"}, "best": None, "same_as": {"shape": "cup"}},
        {"level": {"shape": "bowl"}, "best": None, "status": osearch.NOT_SEARCHED,
         "not_searched_because": "the time allowed fits 1 search"}]}}
    cells, rows, why = osearch.at_best_plan(summary, record, block)
    assert why == "" and len(cells) == 3
    by = {r["cell"]["shape"]: r for r in rows}
    assert by["cup"]["at"] == "best" and by["cup"]["design"] == {"x": 2.0, "y": -1.0}
    assert by["mug"]["at"] == "best" and by["mug"]["design"] == {"x": 2.0, "y": -1.0}, "same_as takes the agreed best"
    assert by["bowl"]["at"] == "start" and by["bowl"]["design"] == base
    record["compared"]["levels"][1] = {"level": {"shape": "mug"}, "best": None, "evaluations": 0,
                                       "stopped_because": "time"}
    _cells, cut_rows, _why = osearch.at_best_plan(summary, record, block)
    mug = next(r for r in cut_rows if r["cell"]["shape"] == "mug")
    assert mug["at"] == "start" and mug["why"] == "it was not searched: no evaluation of it ran before the time limit"
    says = osearch.at_best_says({"done": True, "runs": 2, "rows": rows})
    assert "2 runs each" in says and "shape = bowl (it was not searched: the time allowed fits 1 search)" in says


def test_without_a_record_a_search_table_says_its_rows_are_at_the_starting_design(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    assert results_by_setting.design_note(tmp_path) == ""
    (tmp_path / "results" / "best_design.json").write_text("{}", encoding="utf-8")
    assert "starting design (the baseline)" in results_by_setting.design_note(tmp_path)


@pytest.mark.asyncio
async def test_code_run_py_runs_the_settings_again_at_the_best_design_as_fi_did(tmp_path: Path) -> None:
    import subprocess

    from core import code_project

    root, rec = await _execute(tmp_path, grid={"scale": [1.0, 2.0]})
    assert rec["done"] is True
    protocol = {"optimisation": _block(evaluation_budget={"starts": 2, "per_start": 20}, grid={"scale": [1.0, 2.0]})}
    code_project.refresh(root, protocol=protocol)
    study = json.loads((root / "code" / "study.json").read_text(encoding="utf-8"))
    assert study["at_best"] == {"seed": rec["seed"], "runs": rec["runs"]}
    done = subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    ours = {c["key"]: c["metrics"]["f"]["values"] for c in _top(root / "raw" / "trials.json")}
    theirs = {c["key"]: c["metrics"]["f"]["values"] for c in _top(root / "run_output" / "raw" / "trials.json")}
    assert theirs == ours, "the same settings at the same design, with the same numbers"


@pytest.mark.asyncio
async def test_a_pass_already_done_for_the_same_designs_is_kept_not_run_again(tmp_path: Path) -> None:
    """The analysis runs again on a kept search (a later step, a repair): the settings are not run again when FI's record
    of the pass matches these designs and seeds and the trial record is the one it wrote; a changed trial record is run
    again (known positive)."""
    from tests.test_optimise_runner import _count

    root, rec = await _execute(tmp_path, grid={"scale": [1.0, 2.0]})
    protocol = {"optimisation": _block(evaluation_budget={"starts": 2, "per_start": 20}, grid={"scale": [1.0, 2.0]})}
    before = _count(root)
    again = await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol,
                                       base_seed=0, timeout_s=300)
    assert again == rec and _count(root) == before, "kept: no setting ran again"
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": []}), encoding="utf-8")
    redone = await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol,
                                        base_seed=0, timeout_s=300)
    assert redone["done"] is True and _count(root) > before
