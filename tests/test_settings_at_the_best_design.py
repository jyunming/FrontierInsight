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
    protocol = {"optimisation": _block(**{"evaluation_budget": {"starts": 2, "per_start": 20}, **changes})}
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
async def test_the_settings_are_run_again_at_a_named_design_the_check_reports(tmp_path: Path) -> None:
    """The plan names the design at the toy's optimum; the search, which never reports it as its own, stops short of it,
    so FI's check reports the named design, and the scan's settings are run again at it, as the tables then say."""
    root, rec = await _execute(tmp_path, grid={"scale": [1.0, 2.0]}, evaluation_budget={"starts": 2, "per_start": 4},
                               known_designs=[{"values": {"x": 2.0, "y": -1.0}, "source": "a corner"}])
    best = json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))
    assert best["check"].get("reference") is True and best["check"]["design"] == {"x": 2.0, "y": -1.0}
    assert best["best"]["design"] != {"x": 2.0, "y": -1.0}
    assert rec["done"] is True and all(r.get("named") for r in rec["rows"])
    assert all(c["cell"]["x"] == 2.0 and c["cell"]["y"] == -1.0 for c in _top(root / "raw" / "trials.json"))
    assert "one the plan names" in results_by_setting.design_note(root)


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


PICK, KEPT, OWN = {"x": 2.0, "y": -1.0}, {"x": 1.5, "y": -0.5}, {"x": -1.0, "y": 1.0}


def _two_alternatives(check: dict | None) -> tuple[dict, dict, dict]:
    """A search over two alternatives (cup, mug): its pick (``PICK``) is at cup, mug's own best is ``OWN``; ``check``
    is the check's summary as ``results/best_design.json`` carries it."""
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug"]})
    summary = {"cells": [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, "x": 0.0, "y": 0.0}} for s in ("cup", "mug")]}
    record = {"best": {"design": dict(PICK), "level": {"shape": "cup"}}, "compared": {"levels": [
        {"level": {"shape": "cup"}, "best": {"design": dict(PICK)}, "evaluations": 8},
        {"level": {"shape": "mug"}, "best": {"design": dict(OWN)}, "evaluations": 8}]},
        **({"check": check} if check is not None else {})}
    return summary, record, block


def test_the_settings_run_at_the_design_the_check_kept_not_the_search_pick() -> None:
    """FI's check at finer settings reported another of the search's best designs: the settings of the reported design's
    alternative run again at it, not at the search's pick, so the tables are at the design the section reports; the other
    alternative keeps its own best."""
    summary, record, block = _two_alternatives({"design": dict(KEPT), "replaces_search_best": True})
    _cells, rows, why = osearch.at_best_plan(summary, record, block)
    by = {r["cell"]["shape"]: r for r in rows}
    assert why == "" and by["cup"]["at"] == "best" and by["cup"]["design"] == KEPT
    assert by["cup"].get("check_kept") is True and "named" not in by["cup"]
    assert by["mug"]["at"] == "best" and by["mug"]["design"] == OWN and "check_kept" not in by["mug"]
    says = osearch.at_best_says({"done": True, "runs": 2, "rows": rows})
    assert ("; these are at the design FI's check reported (another of the search's best designs): shape = cup"
            in says), says
    # One alternative only: every row is at the design reported.
    one = {"best": {"design": dict(PICK)}, "check": {"design": dict(KEPT), "replaces_search_best": True}}
    _cells, rows_one, _why = osearch.at_best_plan(summary, one, block)
    assert all(r["design"] == KEPT and r.get("check_kept") and r["at"] == "best" for r in rows_one)
    assert osearch.at_best_says({"done": True, "runs": 2, "rows": rows_one}).startswith(
        "Each setting was run again at the design FI's check reported (another of the search's best designs) (2 runs")
    # A design the plan names that replaced the pick (both flags): named, never counted as kept by the check.
    _s, named_record, _b = _two_alternatives({"design": dict(KEPT), "reference": True, "replaces_search_best": True})
    named = {r["cell"]["shape"]: r for r in osearch.at_best_plan(summary, named_record, block)[1]}
    assert named["cup"]["design"] == KEPT and named["cup"].get("named") is True and "check_kept" not in named["cup"]
    # known negatives: no check, a check that kept the pick, or a check without a design: the search's pick, as before.
    plain = osearch.at_best_plan(summary, _two_alternatives(None)[1], block)[1]
    assert [(r["cell"]["shape"], r["design"], r["at"]) for r in plain] == [("cup", PICK, "best"), ("mug", OWN, "best")]
    assert all("check_kept" not in r and "named" not in r for r in plain)
    for check in ({"design": dict(PICK)}, {"design": None, "replaces_search_best": True}, {"verdict": "unverified"}):
        assert osearch.at_best_plan(summary, _two_alternatives(check)[1], block)[1] == plain, check


@pytest.mark.parametrize("check", [{"design": dict(KEPT), "replaces_search_best": True},
                                   {"design": dict(KEPT), "reference": True, "replaces_search_best": True}])
def test_a_same_as_sibling_of_the_winner_runs_at_the_design_reported(check: dict) -> None:
    """An alternative whose every probe gave the same results as the winner's (``same_as``) follows the winner to the
    design reported, as it follows the winner's own best when the check kept the pick."""
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug", "bowl"]})
    summary = {"cells": [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, "x": 0.0, "y": 0.0}}
                         for s in ("cup", "mug", "bowl")]}
    record = {"best": {"design": dict(PICK), "level": {"shape": "cup"}}, "check": check, "compared": {"levels": [
        {"level": {"shape": "cup"}, "best": {"design": dict(PICK)}, "evaluations": 8},
        {"level": {"shape": "mug"}, "best": None, "same_as": {"shape": "cup"}, "evaluations": 8},
        {"level": {"shape": "bowl"}, "best": {"design": dict(OWN)}, "evaluations": 8}]}}
    by = {r["cell"]["shape"]: r for r in osearch.at_best_plan(summary, record, block)[1]}
    assert by["cup"]["design"] == KEPT and by["mug"]["design"] == KEPT, "the sibling follows the winner"
    assert by["mug"]["alternative"] == {"shape": "mug"}, "each row keeps its own alternative"
    assert by["bowl"]["design"] == OWN and "named" not in by["bowl"] and "check_kept" not in by["bowl"]
    flag = "named" if check.get("reference") else "check_kept"
    assert by["cup"].get(flag) is True and by["mug"].get(flag) is True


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
async def test_code_run_py_runs_the_settings_again_at_the_named_design_fi_reported(tmp_path: Path) -> None:
    """FI's check reported a design the plan names, and FI ran the scan's settings again at it: code/run.py, which runs
    no check, reads the design reported from FI's record and runs them at the same design, so it gives the paper's
    per-setting tables."""
    import subprocess

    from core import code_project

    changes = {"grid": {"scale": [1.0, 2.0]}, "evaluation_budget": {"starts": 2, "per_start": 4},
               "known_designs": [{"values": {"x": 2.0, "y": -1.0}, "source": "a corner"}]}
    root, rec = await _execute(tmp_path, **changes)
    assert rec["done"] is True and all(r.get("named") for r in rec["rows"])
    code_project.refresh(root, protocol={"optimisation": _block(**changes)})
    study = json.loads((root / "code" / "study.json").read_text(encoding="utf-8"))
    assert study["reported_check"]["design"] == {"x": 2.0, "y": -1.0} and study["reported_check"]["reference"] is True
    done = subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    theirs = _top(root / "run_output" / "raw" / "trials.json")
    assert all(c["cell"]["x"] == 2.0 and c["cell"]["y"] == -1.0 for c in theirs), "at the design FI reported"
    ours = {c["key"]: c["metrics"]["f"]["values"] for c in _top(root / "raw" / "trials.json")}
    assert {c["key"]: c["metrics"]["f"]["values"] for c in theirs} == ours, "the paper's per-setting numbers"
    assert "one the plan names" in done.stderr
    search_record = json.loads((root / "run_output" / "results" / "best_design.json").read_text(encoding="utf-8"))
    assert "check" not in search_record, "run.py ran no check: its own record of the search carries none"


@pytest.mark.asyncio
async def test_code_run_py_runs_the_settings_again_at_the_design_the_check_kept(tmp_path: Path) -> None:
    """FI's check at finer settings reported another of the search's best designs, and FI ran the scan's settings again
    at it: code/run.py, which runs no check, takes the check's own record of the design reported from FI's record and
    runs them at the same design, so its per-setting rows are FI's."""
    import subprocess

    from core import code_project

    changes = {"grid": {"scale": [1.0, 2.0]}}
    root, rec = await _execute(tmp_path, **changes)
    protocol = {"optimisation": _block(evaluation_budget={"starts": 2, "per_start": 20}, **changes)}
    path = root / "results" / "best_design.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    kept = {"x": 1.0, "y": 0.5}
    assert record["best"]["design"] != kept
    # The check's summary as FI writes it when the check kept another of the search's best designs.
    record["check"] = {**record["check"], "design": kept, "replaces_search_best": True}
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    again = await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol,
                                       base_seed=0, timeout_s=300)
    assert again["done"] is True and all(r.get("check_kept") and r["design"] == kept for r in again["rows"])
    ours = _top(root / "raw" / "trials.json")
    assert all(c["cell"]["x"] == 1.0 and c["cell"]["y"] == 0.5 for c in ours)
    code_project.refresh(root, protocol=protocol)
    study = json.loads((root / "code" / "study.json").read_text(encoding="utf-8"))
    assert study["reported_check"] == {"design": kept, "replaces_search_best": True}
    done = subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    theirs = _top(root / "run_output" / "raw" / "trials.json")
    assert all(c["cell"]["x"] == 1.0 and c["cell"]["y"] == 0.5 for c in theirs), "at the design FI's check reported"
    assert ({c["key"]: c["metrics"]["f"]["values"] for c in theirs}
            == {c["key"]: c["metrics"]["f"]["values"] for c in ours}), "the paper's per-setting numbers"
    assert "another of the search's best designs" in done.stderr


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


def _entry(key: str, cell: dict, values: list[float], se: float | None = None, level=None) -> dict:
    metrics = {"f": {"values": values}}
    if se is not None:
        metrics["f_se"] = {"values": [se] * len(values)}
    return {"key": key, "cell": cell, "level": level, "metrics": metrics}


def test_a_setting_where_the_best_design_measures_worse_than_the_start_keeps_the_start() -> None:
    """A search chose its best on noisy values; at every setting the fresh runs at that design gave less than the
    starting design's exact value, and the tables called those values the best found. Such a setting keeps the scan's
    rows at the starting design; a setting where the best is better, or worse only within the error, keeps the best."""
    block = _block(grid={"scale": [1.0, 2.0, 3.0]}, objective={"quantity": "f", "direction": "maximise", "unit": "J"})
    start = {n: block["baseline"]["values"][n] for n in ("x", "y")}
    best = {"x": 1.5, "y": -0.5}
    scan = {"cells": [c for s in (1.0, 2.0, 3.0) for c in (
        _entry(f"s{s}", {"scale": s, **start}, [1.0]), _entry(f"s{s},K=3", {"scale": s, **start, "K": 3}, [1.0], level={"K": 3}))]}
    again = {"cells": [
        _entry("b1", {"scale": 1.0, **best}, [0.80, 0.80002], se=1e-4),     # worse by far: back to the start
        _entry("b1,K=3", {"scale": 1.0, **best, "K": 3}, [0.8, 0.8], level={"K": 3}),
        _entry("b2", {"scale": 2.0, **best}, [1.2, 1.21], se=1e-3),         # better: kept
        _entry("b3", {"scale": 3.0, **best}, [0.999, 0.997], se=0.002),     # worse within 3 errors: kept
    ]}
    rows = [{"cell": c["cell"], "alternative": {}, "design": best, "at": "best"} for c in again["cells"] if c["level"] is None]
    kept, new_rows, reverted = osearch.keep_start_where_worse(again, scan, rows, block)
    assert reverted == [("b1", "s1.0")]
    assert [c["key"] for c in kept["cells"]] == ["s1.0", "s1.0,K=3", "b2", "b3"], "the setting's own entries swapped in place"
    assert [r["at"] for r in new_rows] == ["start", "best", "best"] and new_rows[0]["design"] == start
    assert "worse value than the starting design" in osearch.at_best_says({"done": True, "runs": 2, "rows": new_rows})
    # a search that minimises: a lower fresh value is better, so the same numbers send setting 2 back instead
    low = _block(grid={"scale": [1.0, 2.0, 3.0]})  # the toy's own objective is minimised
    _kept, _rows, back = osearch.keep_start_where_worse(again, scan, rows, low)
    assert [k for k, _ in back] == ["b2"]
