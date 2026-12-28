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

from core import engine_base, optimise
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
    # What the code's writer is told of the record is where FI writes it: a figure of the best design looked for the check
    # under the pick, and for a held setting in the design, found neither and typed its own.
    told = engine_base._SEARCH_PROTOCOL
    assert 'record["check"]["design"]' in told and '"fixed": {...}, "search_settings": {...}' in told and 'best["check"]' not in told
    assert "check" not in best["best"] and isinstance(best["fixed"], dict) and isinstance(best["search_settings"], dict) and not set(best["fixed"]) & set(best["best"]["design"])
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


# ---- a pass the time left cut short keeps the runs that finished ----------------------------------------------------


class CutExecutor:
    """Runs each process as :class:`LocalExecutor` does, then, for a setting of the pass that ``keep`` names (by its
    ``scale``: how many of its runs finished), drops the rows of its later runs and reports the process stopped at its
    time limit: what a setting the time left cut off leaves."""

    def __init__(self, keep: dict[float, int], only_away_from_start: bool = False) -> None:
        self.keep, self.inner, self.away = keep, LocalExecutor(), only_away_from_start

    async def execute(self, cmd: list[str], *, cwd: Path, timeout_s: int, env: dict[str, str] | None = None):
        from core.execution import ExecutionResult

        try:
            spec = json.loads((Path(cwd) / cmd[2]).read_text(encoding="utf-8"))
        except (IndexError, OSError, ValueError):
            spec = None
        result = await self.inner.execute(cmd, cwd=cwd, timeout_s=timeout_s, env=env)
        cell = ((spec or {}).get("cell") or {}) if isinstance(spec, dict) else {}
        keep = self.keep.get(cell.get("scale"))
        if self.away and cell.get("x", 0.0) == 0.0:  # only the pass's settings, at the best design, are cut
            keep = None
        if keep is None:
            return result
        out = Path(cwd) / cmd[3]

        def kept(line: str) -> bool:
            try:
                row = json.loads(line)
            except ValueError:
                return True
            return not (isinstance(row, dict) and isinstance(row.get("trial"), int) and row["trial"] >= keep)

        out.write_text("".join(line + "\n" for line in out.read_text(encoding="utf-8").splitlines() if kept(line)),
                       encoding="utf-8")
        return ExecutionResult(-1, result.stdout, result.stderr, result.duration_s, True)


@pytest.fixture(scope="module")
def searched(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """One noisy search with its scan and its check done, before its pass at the best design (two runs per setting, the
    plan asks for no more); each test copies it."""
    import asyncio

    from tests.test_search_runs_follow_the_plan import _protocol as _noisy_protocol
    from tests.test_search_runs_follow_the_plan import _searched

    protocol = _noisy_protocol(plan=None, least=None)
    return asyncio.run(_searched(tmp_path_factory.mktemp("searched"), protocol)), protocol


def _copy_of(searched: tuple[Path, dict], tmp_path: Path) -> tuple[Path, dict]:
    import shutil

    root = tmp_path / "quest"
    shutil.copytree(searched[0], root)
    return root, searched[1]


async def _pass(root: Path, protocol: dict, executor) -> dict:
    return await optimise.run_at_best(executor, sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                      timeout_s=300)


def _by_scale(path: Path) -> dict[float, dict]:
    """Each setting's entry, without FI's stamp of which design it ran at (:data:`core.optimise_search.DESIGN_FROM`)."""
    return {c["cell"]["scale"]: {k: v for k, v in c.items() if k != osearch.DESIGN_FROM} for c in _top(path)}


def _ledger_lines(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / "raw" / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.asyncio
async def test_a_pass_whose_second_run_was_cut_at_one_setting_keeps_every_finished_run(searched, tmp_path: Path) -> None:
    """The time left cut off the second run of one setting after every setting had finished its first: the pass is kept
    (before, it was thrown away whole and every setting said to be at the starting design), the cut setting at the best
    design with its one run, and the record and the tables' sentence say which runs the time cut off."""
    root, protocol = _copy_of(searched, tmp_path)
    rec = await _pass(root, protocol, CutExecutor({2.0: 1}))
    assert rec["done"] is True and rec["runs"] == 2, rec
    assert [r["at"] for r in rec["rows"]] == ["best", "best", "best"]
    assert sorted(rec["runs_each"].values()) == [1, 2, 2] and len(rec["runs_each"]) == 3
    assert rec["short"] == {"whole": 2, "part": 1, "none": 0, "not_run": 1}
    assert rec["why"] == "the time left cut off the second run at 1 of the 3 settings"
    again = _by_scale(root / "raw" / "trials.json")
    assert (again[2.0]["ok"], again[2.0]["failed"]) == (1, 1) and len(again[2.0]["metrics"]["f"]["values"]) == 1
    assert all(again[s]["ok"] == 2 for s in (1.0, 3.0))
    best = json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))["best"]["design"]
    assert all(c["cell"]["x"] == best["x"] for c in again.values()), "every row at the best design"
    says = osearch.at_best_says(rec)
    assert ("(2 runs each, on seeds the search did not use; 1 run at 1 of the 3 settings: the time left cut off the "
            "second)" in says), says
    assert results_by_setting.design_note(root) == says


@pytest.mark.asyncio
async def test_a_setting_with_no_finished_run_goes_back_to_the_start_and_the_others_stay(searched, tmp_path: Path) -> None:
    root, protocol = _copy_of(searched, tmp_path)
    rec = await _pass(root, protocol, CutExecutor({2.0: 0}))
    assert rec["done"] is True, rec
    rows = {r["cell"]["scale"]: r for r in rec["rows"]}
    assert rows[2.0]["at"] == "start" and rows[2.0]["why"] == osearch.AT_BEST_NONE_RAN
    assert rows[1.0]["at"] == "best" and rows[3.0]["at"] == "best"
    assert rec["short"] == {"whole": 2, "part": 0, "none": 1, "not_run": 2}
    assert sorted(rec["runs_each"].values()) == [0, 2, 2]
    again, scan = _by_scale(root / "raw" / "trials.json"), _by_scale(root / optimise.SCAN_DIR / "trials.json")
    assert again[2.0] == scan[2.0], "the scan's entry put back, at the starting design"
    assert again[1.0]["cell"]["x"] != scan[1.0]["cell"]["x"]
    keys = {r["cell"] for r in _ledger_lines(root) if r.get("event") == "trial"}
    assert scan[2.0]["key"] in keys and again[2.0]["key"] == scan[2.0]["key"]
    assert not any(str(r.get("reason") or "").startswith("the study's time") for r in _ledger_lines(root)), (
        "the cut setting's rows left the ledger with its entry")
    says = osearch.at_best_says(rec)
    assert "(2 runs each, on seeds the search did not use)" in says, says
    assert f"instead: 1 of the 3 settings ({osearch.AT_BEST_NONE_RAN})" in says, says


@pytest.mark.asyncio
async def test_a_pass_where_no_setting_finished_a_run_puts_the_scan_back(searched, tmp_path: Path) -> None:
    """Known positive: when the time cut off every setting's first run, the scan's record is put back whole, as before,
    and the why counts the settings that finished a run (it used to count settings with rows, "3 of the 3")."""
    root, protocol = _copy_of(searched, tmp_path)
    rec = await _pass(root, protocol, CutExecutor({1.0: 0, 2.0: 0, 3.0: 0}))
    assert rec["done"] is False
    assert rec["why"] == "the time left ran out before any of the 3 settings finished a run at the best design"
    assert _by_scale(root / "raw" / "trials.json") == _by_scale(root / optimise.SCAN_DIR / "trials.json")
    scan_lines = [json.loads(line) for line in (root / optimise.SCAN_DIR / "ledger.jsonl").read_text(
        encoding="utf-8").splitlines() if line]
    assert ([{k: v for k, v in r.items() if k != osearch.DESIGN_FROM} for r in _ledger_lines(root)]
            == [{k: v for k, v in r.items() if k != osearch.DESIGN_FROM} for r in scan_lines])
    assert osearch.at_best_says(rec).endswith(f"the search found: {rec['why']}.")


@pytest.mark.asyncio
async def test_a_short_pass_is_kept_as_it_is_on_a_re_entry(searched, tmp_path: Path) -> None:
    """The analysis runs again on a kept search: a short pass is a finished one, kept with its record and its words, not
    run again into the same shortage of time."""
    from tests.test_optimise_runner import _count

    root, protocol = _copy_of(searched, tmp_path)
    rec = await _pass(root, protocol, CutExecutor({2.0: 1}))
    trials = (root / "raw" / "trials.json").read_bytes()
    before = _count(searched[0])  # the toy counts its runs beside the quest it was written for
    assert before > 0
    again = await _pass(root, protocol, LocalExecutor())
    assert again == rec and _count(searched[0]) == before, "kept: no setting ran again"
    assert (root / "raw" / "trials.json").read_bytes() == trials
    assert osearch.at_best_says(again) == osearch.at_best_says(rec)


@pytest.mark.asyncio
async def test_runs_each_are_the_pass_own_before_a_setting_goes_back_for_measuring_worse(searched, tmp_path: Path) -> None:
    """Known negative: a whole pass where one setting measures worse at the best design than the start goes back to the
    scan's rows (one run each); the pass's own runs stay two at every setting, and the sentence stays word for word."""
    root, protocol = _copy_of(searched, tmp_path)
    path = root / optimise.SCAN_DIR / "trials.json"
    scan = json.loads(path.read_text(encoding="utf-8"))
    for c in scan["cells"]:
        if c.get("level") is None and c["cell"]["scale"] == 1.0:
            c["metrics"]["f"]["values"] = [-100.0 for _ in c["metrics"]["f"]["values"]]  # the start far better there
    path.write_text(json.dumps(scan), encoding="utf-8")
    rec = await _pass(root, protocol, LocalExecutor())
    rows = {r["cell"]["scale"]: r for r in rec["rows"]}
    assert rec["done"] is True and rows[1.0]["at"] == "start" and rows[2.0]["at"] == "best"
    assert sorted(rec["runs_each"].values()) == [2, 2, 2] and rec["short"]["part"] == 0 and "why" not in rec
    assert "(2 runs each, on seeds the search did not use)" in osearch.at_best_says(rec)


@pytest.mark.asyncio
async def test_code_run_py_repeats_a_short_pass_as_fi_kept_it(searched, tmp_path: Path) -> None:
    """code/run.py runs the pass again with the runs FI kept at each setting, so its per-setting rows are the paper's: one
    run where the time cut off the second, the setting with none at the starting design."""
    import subprocess

    from core import code_project

    root, protocol = _copy_of(searched, tmp_path)
    rec = await _pass(root, protocol, CutExecutor({2.0: 1, 3.0: 0}))
    assert rec["done"] is True
    code_project.refresh(root, protocol=protocol)
    done = subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]

    def table(path: Path) -> dict:
        return {c["key"]: (c["metrics"]["f"]["values"], c["ok"], c["failed"]) for c in _top(path)}

    assert table(root / "run_output" / "raw" / "trials.json") == table(root / "raw" / "trials.json")


def test_a_setting_with_one_run_and_no_standard_error_is_compared_on_the_floor() -> None:
    """Known negative: every setting has one run (as a simulation with no randomness gives) and the code returns no
    ``<name>_se``: the comparison with the start runs on the floor of the error, as before (a better value keeps the best,
    a far worse one goes back). Only a setting with fewer runs than its alternative's others borrows their spread."""
    block = _block(grid={"scale": [1.0, 2.0]})  # the toy's objective is minimised
    start = {n: block["baseline"]["values"][n] for n in ("x", "y")}
    best = {"x": 1.5, "y": -0.5}
    scan = {"cells": [_entry(f"s{s}", {"scale": s, **start}, [1.0]) for s in (1.0, 2.0)]}
    again = {"cells": [_entry("b1", {"scale": 1.0, **best}, [0.5]), _entry("b2", {"scale": 2.0, **best}, [3.0])]}
    rows = [{"cell": c["cell"], "alternative": {}, "design": best, "at": "best"} for c in again["cells"]]
    _kept, new_rows, reverted = osearch.keep_start_where_worse(again, scan, rows, block)
    assert reverted == [("b2", "s2.0")] and [r["at"] for r in new_rows] == ["best", "start"]


def test_a_setting_of_an_alternative_not_searched_with_no_run_takes_the_scans_rows_and_keeps_its_why() -> None:
    """An alternative that was not searched runs again at the starting design; when the time cut off every run of one of
    its settings, that setting takes the scan's rows like any other (the pass is not thrown away for it) and keeps the why
    it already had."""
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "bowl"]})
    start, best = {"x": 0.0, "y": 0.0}, {"x": 2.0, "y": -1.0}
    scan = {"cells": [_entry(f"s-{c}", {"scale": 1.0, "shape": c, **start}, [5.0]) for c in ("cup", "bowl")]}
    again = {"cells": [_entry("b-cup", {"scale": 1.0, "shape": "cup", **best}, [0.1, 0.2]),
                       _entry("b-bowl", {"scale": 1.0, "shape": "bowl", **start}, [])]}
    rows = [{"cell": again["cells"][0]["cell"], "alternative": {"shape": "cup"}, "design": best, "at": "best"},
            {"cell": again["cells"][1]["cell"], "alternative": {"shape": "bowl"}, "design": start, "at": "start",
             "why": "it was not searched: the time allowed fits 1 search"}]
    kept, new_rows, reverted = osearch.start_where_none_ran(again, scan, rows, block, ["b-bowl"])
    assert reverted == [("b-bowl", "s-bowl")] and [c["key"] for c in kept["cells"]] == ["b-cup", "s-bowl"]
    assert new_rows[1]["at"] == "start" and new_rows[1]["why"] == "it was not searched: the time allowed fits 1 search"
    assert new_rows[0]["at"] == "best"


@pytest.mark.asyncio
async def test_a_search_whose_pass_the_time_cut_short_runs_on_and_says_the_cut_runs_apart_from_failures(
        tmp_path: Path) -> None:
    """Through the whole search (OptimisationRunner): the time cuts off the second run of one setting of the pass at the
    best design. The run ends normally, FI's check of the failed trials (made before the pass) raises no fault, and the
    paper's counts call that run cut off by the time limit, not failed."""
    from core import paper_facts
    from tests.test_search_runs_follow_the_plan import NOISY
    from tests.test_search_runs_follow_the_plan import _protocol as _noisy_protocol
    from tests.test_optimise_runner import _quest

    root = _quest(tmp_path, NOISY)
    (root / "code" / "experiment.py").write_text(ANALYSIS, encoding="utf-8")
    protocol = _noisy_protocol(plan=None, least=None)
    runner = optimise.OptimisationRunner(CutExecutor({2.0: 1}, only_away_from_start=True), quest_root=root,
                                         protocol=protocol, simulate=root / "code" / "simulate.py",
                                         analysis=root / "code" / "experiment.py")
    result = await runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=300)
    assert result.returncode == 0, result.stderr
    assert runner.trial_fault is None
    rec = json.loads((root / osearch.AT_BEST_RECORD).read_text(encoding="utf-8"))
    assert rec["done"] is True and rec["short"] == {"whole": 2, "part": 1, "none": 0, "not_run": 1}, rec
    assert paper_facts._trial_counts(root)[2] == "0"
    assert paper_facts._counts_sentences(root)[-1] == "No trial failed; 1 was cut off by the time limit."


# ---- review fixes: a pass run as the scan ran it, a pass with no setting left at the best design, the one-run guard ----


def _as_scanned(root: Path) -> None:
    """FI's record of what the code read says the scan's runs read none of the design while the search's calls read one,
    so the pass runs the scan's own settings again (:func:`core.optimise_search.design_ignored`)."""
    path = root / optimise.RECORD
    run = json.loads(path.read_text(encoding="utf-8"))
    run["design_reads"] = {"names": ["x", "y"],
                           "scan": {"measurable": True, "read": [], "never": ["x", "y"], "why": ""},
                           "search": {"measurable": True, "read": ["x"], "never": [], "why": ""}}
    path.write_text(json.dumps(run), encoding="utf-8")


@pytest.mark.asyncio
async def test_a_pass_run_as_the_scan_ran_it_that_the_time_cut_short_says_its_runs(searched, tmp_path: Path) -> None:
    """A pass run as the coarse scan ran it (no design swapped in) where the time cut off the second run of one setting and
    every run of another: its sentence says those runs, not "(2 runs each)" (the review's failing input), and the setting
    with no run keeps the scan's runs, said in the same sentence (this sentence has no list of settings at the start)."""
    root, protocol = _copy_of(searched, tmp_path)
    _as_scanned(root)
    rec = await _pass(root, protocol, CutExecutor({2.0: 1, 3.0: 0}))
    assert rec["done"] is True and rec.get("as_scanned") is True, rec
    assert sorted(rec["runs_each"].values()) == [0, 1, 2]
    assert all(r["at"] == "start" and r["why"] == osearch.AS_SCANNED_WHY for r in rec["rows"]), rec["rows"]
    says = osearch.at_best_says(rec)
    assert says.startswith("The settings were run again as the coarse scan ran them (2 runs each; 1 run at 1 of the 3 "
                           "settings; the coarse scan's own runs at 1 of the 3 settings: the time left cut off the rest)"), says


@pytest.mark.asyncio
async def test_a_pass_run_as_the_scan_ran_it_with_no_run_finished_says_how_it_ran(searched, tmp_path: Path) -> None:
    root, protocol = _copy_of(searched, tmp_path)
    _as_scanned(root)
    rec = await _pass(root, protocol, CutExecutor({1.0: 0, 2.0: 0, 3.0: 0}))
    assert rec["done"] is False
    assert rec["why"] == "the time left ran out before any of the 3 settings finished a run as the coarse scan ran them"
    assert "at the best design" not in rec["why"]


def _cell_run(key: str, kept: int, planned: int = 2):
    from types import SimpleNamespace

    from core import trial_runner

    rows = [{"trial": t, "status": "ok"} if t < kept else
            {"trial": t, "status": "failed", "reason": trial_runner.OUT_OF_TIME} for t in range(planned)]
    return SimpleNamespace(key=key, rows=rows, planned=planned, timed_out=kept < planned)


def _cup_and_bowl(root: Path) -> tuple[dict, list[dict], list[dict]]:
    """A quest folder with the scan's and the pass's trial records of two alternatives: cup (not searched, at the start)
    and bowl (searched, at its best design)."""
    from core import trial_runner

    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "bowl"]})
    start, best = {"x": 0.0, "y": 0.0}, {"x": 2.0, "y": -1.0}
    scan = {"cells": [_entry(f"s-{c}", {"scale": 1.0, "shape": c, **start}, [5.0]) for c in ("cup", "bowl")]}
    again = {"cells": [_entry("b-cup", {"scale": 1.0, "shape": "cup", **start}, [5.1, 5.2]),
                       _entry("b-bowl", {"scale": 1.0, "shape": "bowl", **best}, [])]}
    for where, record in ((root / optimise.SCAN_DIR, scan), (root / trial_runner.RAW_DIRNAME, again)):
        where.mkdir(parents=True, exist_ok=True)
        (where / trial_runner.SUMMARY_NAME).write_text(json.dumps(record), encoding="utf-8")
        (where / trial_runner.LEDGER_NAME).write_text("", encoding="utf-8")
    rows = [{"cell": again["cells"][0]["cell"], "alternative": {"shape": "cup"}, "design": start, "at": "start",
             "why": "it was not searched: the time allowed fits 1 search"},
            {"cell": again["cells"][1]["cell"], "alternative": {"shape": "bowl"}, "design": best, "at": "best"}]
    return block, [c["cell"] for c in again["cells"]], rows


def test_a_pass_with_no_setting_left_at_the_best_design_is_not_kept(tmp_path: Path) -> None:
    """The time cut off every run of the one searched alternative's setting; only the setting of the alternative not
    searched finished, at the starting design. Kept, the tables would open with "run again at the best design" over rows
    none of which is (the review's failing input): the scan is put back, and the why says the setting at the best design
    finished no run. Old code kept it ("done")."""
    block, cells, rows = _cup_and_bowl(tmp_path)
    got = optimise._keep_finished(tmp_path, [_cell_run("b-cup", 2), _cell_run("b-bowl", 0)], cells, rows, block, 2,
                                  None)
    assert got == "the time left ran out before the one setting at the best design finished a run", got


def test_a_pass_with_a_setting_at_the_best_design_that_ran_is_kept_beside_one_cut_whole(tmp_path: Path) -> None:
    """Known negative: one setting at the best design finished its runs, so the pass is kept; and a whole pass whose
    every row is at the starting design by plan (nothing was searched) is kept as it ran, as before."""
    block, cells, rows = _cup_and_bowl(tmp_path)
    got = optimise._keep_finished(tmp_path, [_cell_run("b-cup", 0), _cell_run("b-bowl", 1)], cells, rows, block, 2, None)
    assert isinstance(got, tuple) and [r["at"] for r in got[0]] == ["start", "best"], got
    plan_start = [dict(rows[0]), {**rows[1], "at": "start", "design": rows[0]["design"], "why": "it was not searched"}]
    got = optimise._keep_finished(tmp_path, [_cell_run("b-cup", 2), _cell_run("b-bowl", 2)], cells, plan_start, block,
                                  2, None)
    assert isinstance(got, tuple) and got[1]["runs_each"] == {"b-cup": 2, "b-bowl": 2}, got


def test_a_setting_the_time_cut_to_one_run_is_judged_on_the_spread_of_the_whole_settings() -> None:
    """A setting the time cut to one run, whose code returns no ``<name>_se``, is compared with the start on the spread of
    the alternative's settings that got every run (one run carries that much noise), not on an error of about zero. The
    review's failing input: b1 [1.001] went back to the start while b2 [0.5, 1.502], the same mean, stayed. A cut setting
    worse by far still goes back (known positive)."""
    block = _block(grid={"scale": [1.0, 2.0, 3.0]})  # the toy's objective is minimised
    start = {n: block["baseline"]["values"][n] for n in ("x", "y")}
    best = {"x": 1.5, "y": -0.5}
    scan = {"cells": [_entry(f"s{s}", {"scale": s, **start}, [1.0]) for s in (1.0, 2.0, 3.0)]}
    again = {"cells": [_entry("b1", {"scale": 1.0, **best}, [1.001]), _entry("b2", {"scale": 2.0, **best}, [0.5, 1.502]),
                       _entry("b3", {"scale": 3.0, **best}, [9.0])]}
    rows = [{"cell": c["cell"], "alternative": {}, "design": best, "at": "best"} for c in again["cells"]]
    _kept, new_rows, reverted = osearch.keep_start_where_worse(again, scan, rows, block)
    assert reverted == [("b3", "s3.0")], reverted
    assert [r["at"] for r in new_rows] == ["best", "best", "start"]


@pytest.mark.asyncio
async def test_a_setting_cut_to_one_run_that_measures_worse_goes_back_and_the_sentence_says_both(searched,
                                                                                                tmp_path: Path) -> None:
    """The time cut the second run of one setting, and that setting then measured worse than the start: it goes back to
    the start with that why; the runs said are the pass's own, and the start list names the one setting, not every one."""
    root, protocol = _copy_of(searched, tmp_path)
    path = root / optimise.SCAN_DIR / "trials.json"
    scan = json.loads(path.read_text(encoding="utf-8"))
    for c in scan["cells"]:
        if c.get("level") is None and c["cell"]["scale"] == 2.0:
            c["metrics"]["f"]["values"] = [-100.0 for _ in c["metrics"]["f"]["values"]]  # the start far better there
    path.write_text(json.dumps(scan), encoding="utf-8")
    rec = await _pass(root, protocol, CutExecutor({2.0: 1}))
    rows = {r["cell"]["scale"]: r for r in rec["rows"]}
    assert rec["done"] is True and rows[2.0]["at"] == "start" and rows[2.0]["why"] == osearch.WORSE_THAN_START
    assert rec["short"] == {"whole": 2, "part": 1, "none": 0, "not_run": 1}
    says = osearch.at_best_says(rec)
    assert ("(2 runs each, on seeds the search did not use; 1 run at 1 of the 3 settings: the time left cut off the "
            "second); these are at the starting design (the baseline) instead: 1 of the 3 settings (the best design "
            "found gave a worse value") in says, says


def test_a_setting_cut_whole_takes_the_scans_entries_of_each_value_compared_inside_its_runs() -> None:
    """A study that compares values inside each run (``in_each_run``) records an entry per value beside the setting's own
    (``<key>,K=3``): a setting the time cut off whole takes the scan's entries of every one of them, in place."""
    block = _block(grid={"scale": [1.0, 2.0]})
    start = {n: block["baseline"]["values"][n] for n in ("x", "y")}
    best = {"x": 1.5, "y": -0.5}
    scan = {"cells": [c for s in (1.0, 2.0) for c in (
        _entry(f"s{s}", {"scale": s, **start}, [1.0]), _entry(f"s{s},K=3", {"scale": s, **start, "K": 3}, [1.0],
                                                               level={"K": 3}))]}
    again = {"cells": [_entry("b1", {"scale": 1.0, **best}, [0.5, 0.6]),
                       _entry("b1,K=3", {"scale": 1.0, **best, "K": 3}, [0.5, 0.6], level={"K": 3}),
                       _entry("b2", {"scale": 2.0, **best}, []), _entry("b2,K=3", {"scale": 2.0, **best, "K": 3}, [],
                                                                        level={"K": 3})]}
    rows = [{"cell": c["cell"], "alternative": {}, "design": best, "at": "best"} for c in again["cells"]
            if c["level"] is None]
    kept, new_rows, reverted = osearch.start_where_none_ran(again, scan, rows, block, ["b2"])
    assert reverted == [("b2", "s2.0")]
    assert [c["key"] for c in kept["cells"]] == ["b1", "b1,K=3", "s2.0", "s2.0,K=3"]
    assert [r["at"] for r in new_rows] == ["best", "start"] and new_rows[1]["why"] == osearch.AT_BEST_NONE_RAN


# ---- the count form: the start rows counted where the paper's body speaks, listed once in the tables' note ---------------

#: Why a widget line was not searched, as FI's plan of the pass writes it (a neutral made-up record).
NOT_SEARCHED = "it was not searched: the time allowed fits 4 searches of at least 100 evaluations"


def _widget_record(*, starts: int = 40, worse: int = 1, best: int = 4, whys: tuple[str, ...] = (NOT_SEARCHED,),
                   kind: bool = True, none_found: int = 0) -> dict:
    """A finished pass over widget lines, each line one alternative with one setting: ``starts`` lines not searched (their
    why taken in turn from ``whys``; :data:`osearch.AT_BEST_NONE_RAN` is the pass's time running out), ``worse`` lines
    whose best design measured worse than the start on the fresh runs, ``none_found`` lines whose own search found no
    design that meets every limit, ``best`` lines at their best design found. ``kind``: whether each start row carries
    FI's kind of why (``kept``), as a record written before FI wrote it does not."""
    kinds = {NOT_SEARCHED: "not_searched", osearch.AT_BEST_NONE_RAN: "time"}
    rows = []
    for i in range(starts + worse + none_found + best):
        line = {"widget_line": f"L{i:02d}"}
        cell = {**line, "batch": 1, "alpha": 0.0, "beta": 0.0}
        if i < starts:
            why = whys[i % len(whys)]
            row = {"at": "start", "why": why, **({"kept": kinds.get(why, "")} if kind and kinds.get(why) else {})}
        elif i < starts + worse:
            row = {"at": "start", "why": osearch.WORSE_THAN_START, **({"kept": "worse"} if kind else {})}
        elif i < starts + worse + none_found:
            row = {"at": "start", "why": osearch.NONE_FOUND_HERE, **({"kept": "none_found"} if kind else {})}
        else:
            row = {"at": "best"}
            cell = {**cell, "alpha": 1.0, "beta": 2.0}
        rows.append({"cell": cell, "alternative": line, "design": {"alpha": cell["alpha"], "beta": cell["beta"]}, **row})
    return {"done": True, "runs": 2, "rows": rows}


#: The count form's words, worded from the kind of each why (FI's own field), never from the why's text.
NOT_SEARCHED_SAYS = "at the starting design (the baseline), as their alternatives were not searched"
POINTER_SAYS = f"; each setting counted is named in {osearch.LIST_IN_FILE}."


def test_the_count_form_counts_the_settings_not_searched_and_names_the_one_measured_worse() -> None:
    rec = _widget_record()
    says = osearch.at_best_says(rec, counted=True, pointer=osearch.LIST_IN_FILE)
    assert "; 40 of the 45 settings are " + NOT_SEARCHED_SAYS + ";" in says, says
    assert "L00" not in says and "L39" not in says, "no alternative that was not searched is named"
    assert ("; so is widget_line = L40, whose best design measured worse than the starting design on fresh runs;"
            in says), "the alternative measured worse on the fresh runs is a finding, named"
    assert says.endswith(POINTER_SAYS) and says.count(osearch.LIST_IN_FILE) == 1, "the pointer once, at the end"
    assert "it was not searched" not in says and "the time allowed fits" not in says, "no why's text under a count"
    assert len(says) < 400, len(says)
    listed = osearch.at_best_says(rec)
    assert all(f"widget_line = L{i:02d}" in listed for i in range(41)), "known positive: the listed form names all 41"


def test_the_count_form_gives_one_clause_per_kind_and_the_pointer_after_them_all() -> None:
    says = osearch.at_best_says(_widget_record(whys=(NOT_SEARCHED, osearch.AT_BEST_NONE_RAN)), counted=True,
                                pointer=osearch.LIST_IN_FILE)
    first = "; 20 of the 45 settings are " + NOT_SEARCHED_SAYS
    second = ("; 20 of the 45 settings are at the starting design, as the time left ran out before their first run at the "
              "best design")
    assert first in says and second in says, says
    assert says.index(first) < says.index(second) < says.index(POINTER_SAYS), "the pointer stands after every count"
    assert says.count("(the baseline)") == 1, "the baseline is said once, in the first clause"


def test_each_kind_is_worded_for_one_setting_and_for_several() -> None:
    one = osearch.at_best_says(_widget_record(starts=1, worse=0, best=2), counted=True, pointer=osearch.LIST_IN_FILE)
    assert ("; 1 of the 3 settings is at the starting design (the baseline), as its alternative was not searched;"
            in one), one
    every = osearch.at_best_says(_widget_record(starts=3, worse=0, best=0, whys=(osearch.AT_BEST_NONE_RAN,)),
                                 counted=True, pointer=osearch.LIST_IN_FILE)
    assert ("; every setting is at the starting design (the baseline), as the time left ran out before their first "
            "run at the best design;") in every, every
    for kind, plural in (("not_reached", "the time allowed fitted no search of their alternatives"),
                         ("no_design", "the search found no design that meets every limit"),
                         ("no_alternative", "the search compared no alternative with their conditions")):
        rec = _widget_record(starts=2, worse=0, best=1)
        for row in rec["rows"][:2]:
            row["kept"] = kind
        says = osearch.at_best_says(rec, counted=True, pointer=osearch.LIST_IN_FILE)
        assert f"; 2 of the 3 settings are at the starting design (the baseline), as {plural};" in says, says


def test_the_count_form_names_an_alternative_whose_search_found_no_design() -> None:
    """A search that ran and found no design meeting every limit is a result of the search, as "measured worse" is: its
    alternative is named, up to three; more are counted."""
    says = osearch.at_best_says(_widget_record(starts=2, worse=0, none_found=1, best=2), counted=True,
                                pointer=osearch.LIST_IN_FILE)
    assert "; so is widget_line = L02, whose search found no design that meets every limit;" in says, says
    many = osearch.at_best_says(_widget_record(starts=0, worse=0, none_found=4, best=1), counted=True,
                                pointer=osearch.LIST_IN_FILE)
    assert ("4 of the 5 settings are at the starting design (the baseline), as the searches of their alternatives "
            "found no design that meets every limit") in many and "widget_line =" not in many, many
    alone = osearch.at_best_says(_widget_record(starts=0, worse=0, none_found=1, best=1), counted=True,
                                 pointer=osearch.LIST_IN_FILE)
    assert alone.endswith("; widget_line = L00 is at the starting design (the baseline): its search found no design "
                          "that meets every limit."), "named alone: nothing counted, no pointer"


def test_the_count_form_counts_many_settings_measured_worse_and_names_none() -> None:
    says = osearch.at_best_says(_widget_record(starts=0, worse=10, best=2), counted=True, pointer=osearch.LIST_IN_FILE)
    assert ("; 10 of the 12 settings are at the starting design (the baseline), as the best design found measured worse "
            "there than the starting design on fresh runs") in says, says
    assert "widget_line =" not in says, says
    assert says.endswith(POINTER_SAYS) and len(says) < 400, says
    three = osearch.at_best_says(_widget_record(starts=0, worse=3, best=2), counted=True, pointer=osearch.LIST_IN_FILE)
    assert ("; widget_line = L00, widget_line = L01 and widget_line = L02 are at the starting design (the baseline): "
            "their best designs measured worse than the starting design on fresh runs.") in three, three
    assert osearch.LIST_IN_FILE not in three, "nothing counted: no pointer"


def test_a_stored_record_without_the_kind_reads_as_one_with_it() -> None:
    """A record written before FI wrote the kind: its why is compared with FI's own constants, one by one."""
    for parts in ({}, {"starts": 0, "worse": 10, "best": 2}, {"whys": (NOT_SEARCHED, osearch.AT_BEST_NONE_RAN)},
                  {"starts": 2, "worse": 0, "none_found": 1, "best": 2}, {"starts": 0, "worse": 0, "none_found": 5}):
        assert (osearch.at_best_says(_widget_record(kind=False, **parts), counted=True, pointer=osearch.LIST_IN_FILE)
                == osearch.at_best_says(_widget_record(**parts), counted=True, pointer=osearch.LIST_IN_FILE)), parts
    for why, kind in ((osearch.WORSE_THAN_START, "worse"), (osearch.AT_BEST_NONE_RAN, "time"),
                      (osearch.NONE_FOUND_HERE, "none_found"), (osearch.NO_DESIGN_AT_ALL, "no_design"),
                      (osearch.NO_ALTERNATIVE_MATCHES, "no_alternative"), (NOT_SEARCHED, "not_searched"),
                      ("a reason FI has no kind of", "")):
        assert osearch.start_kind({"at": "start", "why": why}) == kind, why


def test_a_why_fi_has_no_kind_of_keeps_its_own_text() -> None:
    rec = _widget_record(starts=2, worse=0, best=1, whys=("a reason FI has no kind of",), kind=False)
    says = osearch.at_best_says(rec, counted=True, pointer=osearch.LIST_IN_FILE)
    assert ("; 2 of the 3 settings are at the starting design (the baseline), as a reason FI has no kind of"
            + POINTER_SAYS) in says, says


def test_the_listed_form_is_unchanged_by_the_kind_field() -> None:
    """Known negative: the tables' note (the listed form) reads word for word as before, with or without the kind."""
    rec = _widget_record(starts=2, worse=1, best=1)
    assert osearch.at_best_says(rec) == osearch.at_best_says(_widget_record(starts=2, worse=1, best=1, kind=False)) == (
        "Each setting was run again at the best design the search found for its alternative (2 runs each, on seeds the "
        "search did not use); these are at the starting design (the baseline) instead: widget_line = L00 "
        f"({NOT_SEARCHED}); widget_line = L01 ({NOT_SEARCHED}); widget_line = L02 ({osearch.WORSE_THAN_START}).")


def test_each_start_row_carries_the_kind_of_its_why_where_it_is_made() -> None:
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug", "bowl"]})
    base = {"x": 0.0, "y": 0.0}
    summary = {"cells": [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, **base}} for s in ("cup", "mug", "bowl")]}
    record = {"best": {"design": {"x": 2.0, "y": -1.0}}, "compared": {"levels": [
        {"level": {"shape": "cup"}, "best": {"design": {"x": 2.0, "y": -1.0}}},
        {"level": {"shape": "mug"}, "status": osearch.NOT_SEARCHED},
        {"level": {"shape": "bowl"}, "best": None, "evaluations": 3}]}}
    _cells, rows, _why = osearch.at_best_plan(summary, record, block)
    kinds = {r["cell"]["shape"]: r.get("kept") for r in rows}
    assert kinds == {"cup": None, "mug": "not_searched", "bowl": "none_found"}, kinds
    # an alternative the time allowed fitted no search of (FI's own end of it, not its words); one with no evaluation
    # before the time limit; one with no alternative compared at its conditions; a search that found no design at all
    record["compared"]["levels"][1].update(stopped_because=osearch.NOT_SEARCHED_TIME, not_searched_because="no time")
    record["compared"]["levels"][2] = {"level": {"shape": "bowl"}, "best": None, "evaluations": 0, "stopped_because": "time"}
    _cells, rows, _why = osearch.at_best_plan(summary, record, block)
    assert {r["cell"]["shape"]: r.get("kept") for r in rows} == {"cup": None, "mug": "not_reached", "bowl": "not_reached"}
    record["compared"]["levels"] = record["compared"]["levels"][:1]
    _cells, rows, _why = osearch.at_best_plan(summary, record, block)
    assert {r["cell"]["shape"]: r.get("kept") for r in rows} == {"cup": None, "mug": "no_alternative",
                                                                 "bowl": "no_alternative"}
    _cells, rows, _why = osearch.at_best_plan(summary, {"best": None}, block)
    assert {r.get("kept") for r in rows} == {"no_design"} and rows[0]["why"] == osearch.NO_DESIGN_AT_ALL
    # the guard that puts a setting back because the best measured worse, and the one for a setting no run reached
    worse_block = _block(grid={"scale": [1.0]}, objective={"quantity": "f", "direction": "maximise", "unit": "J"})
    start, best = {"x": 0.0, "y": 0.0}, {"x": 1.5, "y": -0.5}
    scan = {"cells": [_entry("s1", {"scale": 1.0, **start}, [1.0])]}
    again = {"cells": [_entry("b1", {"scale": 1.0, **best}, [0.80, 0.80002], se=1e-4)]}
    row = [{"cell": again["cells"][0]["cell"], "alternative": {}, "design": best, "at": "best"}]
    assert osearch.keep_start_where_worse(again, scan, row, worse_block)[1][0]["kept"] == "worse"
    gone = osearch.start_where_none_ran(again, scan, row, worse_block, ["b1"])[1][0]
    assert gone["kept"] == "time" and gone["why"] == osearch.AT_BEST_NONE_RAN
    kept = osearch.start_where_none_ran(again, scan, [{**row[0], "at": "start", "why": NOT_SEARCHED,
                                                       "kept": "not_searched"}], worse_block, ["b1"])[1][0]
    assert kept["kept"] == "not_searched", "a row already at the start keeps its own kind"
    other = osearch.start_where_none_ran(again, scan, [{**row[0], "at": "start", "why": "a reason FI has no kind of"}],
                                         worse_block, ["b1"])[1][0]
    assert "kept" not in other and other["why"] == "a reason FI has no kind of", "no empty kind is written"


START = {"x": 0.0, "y": 0.0}
LIMIT_WHY = "its search reached the time limit before it evaluated any design but the starting design"


def _searched_to_its_start() -> tuple[dict, dict, dict]:
    """Five alternatives: cup's search ran out of time after its first evaluation, the starting design (its best is that
    start); mug gave cup's results; bowl's search evaluated 51 designs and none beat its start (the design moved no
    result); plate evaluated its start and a design the plan names, which was no better; dish stopped after its start
    on its budget."""
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug", "bowl", "plate", "dish"]})
    summary = {"cells": [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, **START}}
                         for s in ("cup", "mug", "bowl", "plate", "dish")]}

    def entry(shape: str, evaluations: int, stopped: str) -> dict:
        return {"level": {"shape": shape}, "best": {"design": dict(START), "objective": 1.0},
                "baseline": {"design": dict(START), "objective": 1.0}, "evaluations": evaluations,
                "stopped_because": stopped}

    record = {"best": {"design": dict(START), "objective": 1.0, "level": {"shape": "bowl"}},
              "baseline": {"design": dict(START), "objective": 1.0},
              "compared": {"levels": [
                  entry("cup", 1, "time"),
                  {"level": {"shape": "mug"}, "best": None, "same_as": {"shape": "cup"}, "evaluations": 0},
                  entry("bowl", 51, "no_effect"), entry("plate", 2, "time"), entry("dish", 1, "budget")]}}
    return summary, record, block


def test_an_alternative_whose_search_recorded_only_its_start_is_at_the_start_not_the_best_design_found() -> None:
    """FI's own count says the alternative's search evaluated one design, its start: its settings are at the starting
    design, and the row says why from that count (the time limit, when that is how the search stopped), never "best
    design found". An alternative that gave its results (``same_as``) follows it. Known negatives stay at the best design
    found: a search of 51 evaluations whose best is its start, and one that evaluated its start and a named design."""
    summary, record, block = _searched_to_its_start()
    _cells, rows, why = osearch.at_best_plan(summary, record, block)
    assert why == ""
    by = {r["cell"]["shape"]: r for r in rows}
    assert by["cup"]["at"] == "start" and by["cup"]["design"] == START
    # searched, nothing past its start: a kind of its own, never one of an alternative the time fitted no search of
    assert by["cup"]["why"] == LIMIT_WHY and by["cup"]["kept"] == osearch.KIND_ONLY_START
    assert not by["cup"]["why"].startswith(osearch.NOT_SEARCHED_PREFIX), "the alternative was searched"
    assert by["mug"]["at"] == "start" and by["mug"]["kept"] == osearch.KIND_ONLY_START, "same_as follows cup"
    assert by["mug"]["alternative"] == {"shape": "mug"}
    # stopped on its budget after its start: searched too, so not "not searched"
    assert by["dish"]["at"] == "start" and by["dish"]["kept"] == osearch.KIND_ONLY_START
    assert by["dish"]["why"] == "its search evaluated no design but the starting design"
    assert by["bowl"]["at"] == "best" and "kept" not in by["bowl"]
    assert by["plate"]["at"] == "best" and "kept" not in by["plate"]


def test_one_search_that_recorded_only_its_start_is_at_the_start_not_the_best_design_found() -> None:
    """The same rule for a search without alternatives: FI's count of its evaluations (``evaluations.search``, which
    counts the start as an alternative's ``evaluations`` does) is one and its best is its start. Known negative: two
    evaluations stay at the best design found."""
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"scale": [1.0, 2.0]})
    summary = {"cells": [{"cell": {"scale": s, "mesh": 0.5, "shape": "cup", **START}} for s in (1.0, 2.0)]}
    record = {"best": {"design": dict(START), "objective": 1.0}, "baseline": {"design": dict(START), "objective": 1.0},
              "evaluations": {"search": 1, "stopped_because": "time"}}
    _cells, rows, _why = osearch.at_best_plan(summary, record, block)
    assert [(r["at"], r.get("kept"), r.get("why")) for r in rows] == [("start", osearch.KIND_ONLY_START, LIMIT_WHY)] * 2
    record["evaluations"]["search"] = 2
    _cells, rows, _why = osearch.at_best_plan(summary, record, block)
    assert [r["at"] for r in rows] == ["best", "best"] and not any("kept" in r for r in rows)


def test_a_stored_count_of_no_evaluation_is_never_said_to_have_evaluated_its_start() -> None:
    """The rule reads exactly one evaluation: a stored count of 0 (or below) whose best is the start is not a search that
    "evaluated no design but the starting design" (the record says it evaluated none), with or without alternatives."""
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"scale": [1.0, 2.0]})
    summary = {"cells": [{"cell": {"scale": s, "mesh": 0.5, "shape": "cup", **START}} for s in (1.0, 2.0)]}
    for count in (0, -1):
        record = {"best": {"design": dict(START), "objective": 1.0}, "baseline": {"design": dict(START), "objective": 1.0},
                  "evaluations": {"search": count, "stopped_because": "time"}}
        _cells, rows, _why = osearch.at_best_plan(summary, record, block)
        assert not any(r.get("kept") == osearch.KIND_ONLY_START for r in rows), (count, rows)
        assert not any(r.get("why") == LIMIT_WHY for r in rows), (count, rows)
    two = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug"]})
    cells = {"cells": [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, **START}} for s in ("cup", "mug")]}
    record = {"best": {"design": dict(START), "level": {"shape": "cup"}}, "compared": {"levels": [
        {"level": {"shape": "cup"}, "best": {"design": dict(START)}, "baseline": {"design": dict(START)},
         "evaluations": 0, "stopped_because": "time"},
        {"level": {"shape": "mug"}, "best": {"design": dict(OWN)}, "baseline": {"design": dict(START)},
         "evaluations": 8, "stopped_because": "budget"}]}}
    by = {r["cell"]["shape"]: r for r in osearch.at_best_plan(cells, record, two)[1]}
    assert by["cup"].get("kept") != osearch.KIND_ONLY_START and by["cup"].get("why") != LIMIT_WHY, by["cup"]


def test_the_count_of_a_search_without_alternatives_counts_its_start() -> None:
    """Pins the counter the rule above reads: a search without alternatives that ran out of time after its start records
    one evaluation, as an alternative's entry does."""
    from tests.test_optimise_runner import _f

    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"scale": [1.0]})
    outcome = osearch.run_sync(block, _f, seed=0, max_evaluations=1)
    record = osearch.best_design(outcome, block, seed=0)
    assert record["evaluations"]["search"] == 1 and record["evaluations"]["stopped_because"] == "time"
    assert record["best"]["design"] == record["baseline"]["design"]


def test_the_count_form_says_a_search_that_ran_recorded_only_its_start_never_that_it_was_not_searched() -> None:
    """Rows whose search ran and recorded only its start (stopped on the time limit or on its budget) are counted under
    their own words, apart from alternatives the time fitted no search of and from ones never searched; and when every
    setting is at the starting design the sentence does not open with "at the best design the search found"."""
    summary, record, block = _searched_to_its_start()
    _cells, rows, _why = osearch.at_best_plan(summary, record, block)
    rows = [r for r in rows if r["cell"]["shape"] in ("cup", "mug", "dish")]
    rows.append({"cell": {"shape": "pan"}, "alternative": {"shape": "pan"}, "design": dict(START), "at": "start",
                 "why": osearch.NOT_SEARCHED_PREFIX + "no evaluation of it ran before the time limit",
                 "kept": osearch.KIND_NOT_REACHED})
    rec = {"done": True, "runs": 2, "rows": rows}
    says = osearch.at_best_says(rec, counted=True, pointer=osearch.LIST_IN_FILE)
    assert ("3 of the 4 settings are at the starting design (the baseline), as their alternatives' searches evaluated no "
            "design but the starting design") in says, says
    assert "1 of the 4 settings is at the starting design, as the time allowed fitted no search of its alternative" in says
    assert "were not searched" not in says
    one = osearch.at_best_says({"done": True, "runs": 2, "rows": rows[:1]}, counted=True, pointer=osearch.LIST_IN_FILE)
    assert ("every setting is at the starting design (the baseline), as its alternative's search evaluated no design "
            "but the starting design") in one, one
    # a search without alternatives: no alternative is spoken of
    lone = [{**r, "alternative": {}} for r in rows[:2]]
    alone = osearch.at_best_says({"done": True, "runs": 2, "rows": lone}, counted=True, pointer=osearch.LIST_IN_FILE)
    assert ("every setting is at the starting design (the baseline), as the search evaluated no design but the starting "
            "design") in alone, alone


def test_a_pass_with_every_setting_at_the_start_does_not_open_at_the_best_design_found() -> None:
    """Every row of the pass is at the starting design: the sentence (count form and listed form) opens with the runs,
    not "at the best design the search found", and the listed form does not say "instead". Known negative: with a row
    at the best design found the opening still names it."""
    summary, record, block = _searched_to_its_start()
    _cells, rows, _why = osearch.at_best_plan(summary, record, block)
    rec = {"done": True, "runs": 2, "rows": [r for r in rows if r["at"] == "start"]}
    says = osearch.at_best_says(rec, counted=True, pointer=osearch.LIST_IN_FILE)
    assert says.startswith("Each setting was run again (2 runs each, on seeds the search did not use); every setting is "
                           "at the starting design (the baseline), as "), says
    assert "the best design the search found" not in says
    listed = osearch.at_best_says(rec)
    assert listed.startswith("Each setting was run again (2 runs each, on seeds the search did not use); these are at "
                             "the starting design (the baseline): "), listed
    assert "best design" not in listed and "instead" not in listed
    mixed = osearch.at_best_says(_widget_record(starts=1, worse=0, best=2), counted=True, pointer=osearch.LIST_IN_FILE)
    assert mixed.startswith("Each setting was run again at the best design the search found for its alternative"), mixed
