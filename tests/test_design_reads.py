"""FI keeps its own record of which design variables the runs read, and the pass at the best design, its revert, the
stamp of each row and the words follow it.

``core/trial_runner.py`` ``design_read_facts`` reduces trial rows to the design variables the code took the value of (a
key only tested with ``in`` is not one); ``core/optimise.py`` writes the record (``design_reads``) into the search's
``run.json`` and into every exit of the pass at the best design; ``core/optimise_search.py`` ``design_ignored`` is the
rule: every design variable measurable and unread in the runs of the settings while the search's own calls read at least
one. Then the pass runs the scan's own settings with no design swapped in and no revert (``as_scanned``), every row is
stamped ``code``, and the words say the runs read none of the design. Neutral made-up topics: a toy cost surface and a
pump with nine design variables. No model is called."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import pytest

from core import best_design_report as report
from core import code_project
from core import optimise
from core import optimise_search as osearch
from core import results_by_setting
from core import trial_runner
from tests.test_optimise_runner import LocalExecutor, _block, _quest


def _row(read: list[str], *, tested: list[str] | None = None, status: str = "ok", whole: bool = False) -> dict:
    return {"status": status, "read": read, "unknown_reads": [], "read_all": whole,
            **({"tested": tested} if tested else {})}


# --- the reduction of rows (pure) ----------------------------------------------------------------------------------------

def test_a_value_read_is_a_read_and_a_key_only_tested_is_not() -> None:
    facts = trial_runner.design_read_facts([_row(["a", "b", "load"], tested=["b"]), _row(["load"])], ["a", "b", "c"])
    assert facts == {"measurable": True, "read": ["a"], "never": ["b", "c"], "why": ""}


def test_rows_that_only_test_the_design_read_none_of_it() -> None:
    names = [f"w{i}" for i in range(1, 6)]
    facts = trial_runner.design_read_facts([_row(["w1", "load"], tested=["w1"])] * 3, names)
    assert facts["measurable"] and facts["read"] == [] and facts["never"] == names


@pytest.mark.parametrize("rows", [
    [_row(["a"], whole=True)],                       # the cell taken as a whole
    [_row(["load"]), _row(["load"], status="failed")],  # a trial failed or was cut short
    [_row([])],                                      # nothing asked for by name
    [{"status": "ok"}],                              # an older row with no record of its reads
    [],                                              # no trial
])
def test_no_claim_where_the_record_cannot_tell(rows: list[dict]) -> None:
    facts = trial_runner.design_read_facts(rows, ["a", "b"])
    assert facts["measurable"] is False and facts["never"] == [] and facts["why"]


def test_a_cell_cut_short_makes_no_claim() -> None:
    cut = trial_runner.CellRun(key="k", cell={"load": 1}, planned=2, rows=[_row(["load"])])
    assert trial_runner.design_read_facts(trial_runner.cell_rows([cut]), ["a"])["measurable"] is False


# --- the rule (pure) -----------------------------------------------------------------------------------------------------

def _reads(scan_never: list[str] | None, search_read: list[str], names=("a", "b"), passed: dict | None = None,
           alternatives: list | None = None) -> dict:
    def facts(never):
        if never is None:
            return {"measurable": False, "read": [], "never": [], "why": "no claim"}
        return {"measurable": True, "read": [n for n in names if n not in never], "never": list(never), "why": ""}

    out = {"names": list(names), "scan": facts(scan_never),
           "search": {"measurable": True, "read": list(search_read), "never": [], "why": ""}}
    if passed is not None:
        out["pass"] = passed
    if alternatives is not None:
        out["alternatives"] = alternatives
    return out


def test_the_design_is_ignored_only_when_the_scan_reads_none_and_the_search_reads_some() -> None:
    assert osearch.design_ignored(_reads(["a", "b"], ["a"]))
    assert not osearch.design_ignored(_reads(["a", "b"], [])), "the search reads none either: the design may come in another way"
    assert not osearch.design_ignored(_reads(["b"], ["a", "b"])), "the scan reads one"
    assert not osearch.design_ignored(_reads(None, ["a"])), "no claim from the scan"
    assert not osearch.design_ignored(None) and not osearch.design_ignored({})
    read_in_pass = {"measurable": True, "read": ["a"], "never": ["b"], "why": ""}
    assert not osearch.design_ignored(_reads(["a", "b"], ["a"], passed=read_in_pass)), "the pass's rows read one"


def test_an_alternative_whose_scan_rows_read_none_of_the_design_is_listed() -> None:
    none = {"measurable": True, "read": [], "never": ["a", "b"], "why": ""}
    some = {"measurable": True, "read": ["a"], "never": ["b"], "why": ""}
    reads = _reads(["b"], ["a"], alternatives=[{"alternative": {"shape": "cup"}, **none},
                                                {"alternative": {"shape": "mug"}, **some},
                                                {"alternative": {"shape": "bowl"}, **{**none, "measurable": False}}])
    assert osearch.unread_alternatives(reads) == [{"shape": "cup"}]
    assert osearch.unread_alternatives(None) == []


# --- the pass's plan and its revert (pure) ---------------------------------------------------------------------------------

def test_as_scanned_the_pass_runs_the_scans_own_settings_with_no_design_swapped_in() -> None:
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug"]})
    base = {"x": 0.0, "y": 0.0}
    summary = {"cells": [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, **base}} for s in ("cup", "mug")]}
    record = {"best": {"design": {"x": 2.0, "y": -1.0}}, "compared": {"levels": [
        {"level": {"shape": "cup"}, "best": {"design": {"x": 2.0, "y": -1.0}}, "evaluations": 9},
        {"level": {"shape": "mug"}, "best": {"design": {"x": 1.0, "y": -1.0}}, "evaluations": 9}]}}
    cells, rows, why = osearch.at_best_plan(summary, record, block, as_scanned=True)
    assert why == "" and cells == [c["cell"] for c in summary["cells"]]
    assert [r["at"] for r in rows] == ["start", "start"] and all(r["why"] == osearch.AS_SCANNED_WHY for r in rows)
    assert [r["alternative"] for r in rows] == [{"shape": "cup"}, {"shape": "mug"}]
    swapped, _rows, _ = osearch.at_best_plan(summary, record, block)
    assert swapped != cells, "without the record the designs are swapped in, as before"


@pytest.mark.parametrize("check", [
    {"design": {"x": 1.5, "y": -0.5}, "reference": True},  # a design the plan names
    {"design": {"x": 1.5, "y": -0.5}, "replaces_search_best": True},  # another of the search's best designs
])
def test_as_scanned_the_pass_runs_as_the_scan_ran_whatever_design_the_check_reported(check: dict) -> None:
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug"]})
    base = {"x": 0.0, "y": 0.0}
    summary = {"cells": [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, **base}} for s in ("cup", "mug")]}
    record = {"best": {"design": {"x": 2.0, "y": -1.0}, "level": {"shape": "cup"}}, "check": check, "compared": {"levels": [
        {"level": {"shape": "cup"}, "best": {"design": {"x": 2.0, "y": -1.0}}, "evaluations": 9},
        {"level": {"shape": "mug"}, "best": {"design": {"x": 1.0, "y": -1.0}}, "evaluations": 9}]}}
    reported, _rows, _ = osearch.at_best_plan(summary, record, block)
    assert {"x": 1.5, "y": -0.5}.items() <= reported[0].items(), "known positive: the check's design is run otherwise"
    cells, rows, why = osearch.at_best_plan(summary, record, block, as_scanned=True)
    assert why == "" and cells == [c["cell"] for c in summary["cells"]]
    assert all(r["at"] == "start" and r["why"] == osearch.AS_SCANNED_WHY and not r.get("named") and not r.get("check_kept")
               for r in rows)


def _entry(key: str, cell: dict, values: list[float]) -> dict:
    return {"key": key, "cell": cell, "level": None, "metrics": {"f": {"values": values}}}


def test_an_alternative_whose_rows_read_none_of_the_design_keeps_its_rows_and_the_others_revert_as_before() -> None:
    block = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug"]},
                   objective={"quantity": "f", "direction": "maximise", "unit": "J"})
    start, best = {"x": 0.0, "y": 0.0}, {"x": 1.5, "y": -0.5}
    scan = {"cells": [_entry(f"s-{s}", {"scale": 1.0, "shape": s, **start}, [1.0]) for s in ("cup", "mug")]}
    again = {"cells": [_entry(f"b-{s}", {"scale": 1.0, "shape": s, **best}, [0.5, 0.5]) for s in ("cup", "mug")]}
    rows = [{"cell": c["cell"], "alternative": {"shape": c["cell"]["shape"]}, "design": best, "at": "best"}
            for c in again["cells"]]
    _k, every, reverted = osearch.keep_start_where_worse(again, scan, rows, block)
    assert [k for k, _ in reverted] == ["b-cup", "b-mug"], "known positive: both revert without the record"
    _k, new_rows, reverted = osearch.keep_start_where_worse(again, scan, rows, block, skip=[{"shape": "cup"}])
    assert [k for k, _ in reverted] == ["b-mug"]
    assert new_rows[0] == rows[0] and new_rows[1] == every[1], "the mug's revert and its reason are as before"
    assert new_rows[1]["why"] == osearch.WORSE_THAN_START


# --- the stamp and the words (pure) ---------------------------------------------------------------------------------------

PUMP = [f"w{i}" for i in range(1, 10)]  # nine design variables; three of them the best design leaves at the start
PUMP_BLOCK = {"design_variables": [{"name": n} for n in PUMP], "baseline": {"values": {n: 1.0 for n in PUMP}},
              "grid": {"flow": [1, 2, 3, 4, 5]}}
PUMP_BEST = {**{n: 2.0 for n in PUMP[:6]}, **{n: 1.0 for n in PUMP[6:]}}


def _pump_summary(scan: bool = False) -> dict:
    """The trial record after the pass (one setting at the best design), or the scan's own (``scan``: every one at the
    start, which a pass that did not finish puts back)."""
    cells = []
    for k in range(1, 6):
        design = PUMP_BEST if k == 5 and not scan else {n: 1.0 for n in PUMP}
        cells.append({"key": f"flow={k}", "cell": {"flow": k, **design}, "level": None})
    return {"cells": cells, **({} if scan else {"never_read": PUMP[:6]})}  # main's record: only the six that varied


def _pump_rec(reads: dict | None, done: bool = True, why: str = "") -> dict:
    rows = [{"cell": c["cell"], "alternative": {}, "design": {n: c["cell"][n] for n in PUMP},
             "at": "best" if c["cell"]["flow"] == 5 else "start",
             **({} if c["cell"]["flow"] == 5 else {"why": "it was not searched"})} for c in _pump_summary()["cells"]]
    return {"done": done, "runs": 2, **({"rows": rows} if done else {"why": why}),
            **({"design_reads": reads} if reads is not None else {})}


IGNORED = _reads(PUMP, PUMP, names=PUMP)


def test_rows_that_read_none_of_the_design_are_stamped_code_where_main_stamped_start_and_best() -> None:
    old = osearch.design_from(_pump_summary(), _pump_rec(None), PUMP_BLOCK)
    assert sorted(c["design_from"]["at"] for c in old["cells"]) == ["best"] + ["start"] * 4, "main's stamp"
    new = osearch.design_from(_pump_summary(), _pump_rec(IGNORED), PUMP_BLOCK)
    assert [c["design_from"]["at"] for c in new["cells"]] == ["code"] * 5


@pytest.mark.parametrize("why", ["the search's record of its coarse scan or of its best design could not be read",
                                 "the simulation defines neither run_cell nor run_trial", "the study has no coarse scan",
                                 "no time was left after the search and its check",
                                 "the run of the settings at the best design stopped on an error",
                                 "the time left ran out after 1 of the 5 settings ran again"])
def test_a_pass_that_did_not_finish_is_code_too_when_the_rows_ignored_the_design(why: str) -> None:
    got = osearch.design_from(_pump_summary(scan=True), _pump_rec(IGNORED, done=False, why=why), PUMP_BLOCK)
    assert [c["design_from"]["at"] for c in got["cells"]] == ["code"] * 5
    plain = osearch.design_from(_pump_summary(scan=True), _pump_rec(None, done=False, why=why), PUMP_BLOCK)
    assert {c["design_from"]["at"] for c in plain["cells"]} == {"start"}, "without the record: as before"


def test_the_record_given_beside_the_pass_is_read_as_well() -> None:
    got = osearch.design_from(_pump_summary(), None, PUMP_BLOCK, design_reads=IGNORED)
    assert [c["design_from"]["at"] for c in got["cells"]] == ["code"] * 5


def test_a_search_that_read_none_either_makes_no_claim_and_stamps_as_before() -> None:
    guard = _reads(PUMP, [], names=PUMP)
    assert (osearch.design_from(_pump_summary(), _pump_rec(guard), PUMP_BLOCK)
            == osearch.design_from(_pump_summary(), _pump_rec(None), PUMP_BLOCK))


def test_a_design_the_check_reported_does_not_outrank_rows_that_read_none_of_it() -> None:
    rec = _pump_rec(IGNORED)
    rec["rows"][4]["named"] = True
    got = osearch.design_from(_pump_summary(), rec, PUMP_BLOCK)
    assert [c["design_from"]["at"] for c in got["cells"]] == ["code"] * 5
    rec_read = _pump_rec(_reads([], PUMP, names=PUMP))
    rec_read["rows"][4]["named"] = True
    kept = osearch.design_from(_pump_summary(), rec_read, PUMP_BLOCK)
    assert kept["cells"][4]["design_from"].get("named") is True, "rows that read the design keep the check's label"


def _pump_quest(root: Path, rec: dict) -> Path:
    (root / "results").mkdir(parents=True)
    (root / ".fi" / "optimisation").mkdir(parents=True)
    best = {"objective": {"quantity": "head", "unit": "m", "direction": "maximise"},
            "baseline": {"design": {n: 1.0 for n in PUMP}, "objective": 3.0},
            "best": {"design": PUMP_BEST, "objective": 4.0}, "evaluations": {"search": 30}}
    (root / "results" / "best_design.json").write_text(json.dumps(best), encoding="utf-8")
    trials = (root / "raw" / "trials.json")
    trials.parent.mkdir(parents=True)
    trials.write_text(json.dumps(_pump_summary()), encoding="utf-8")
    import hashlib

    rec = {**rec, "trials_sha256": hashlib.sha256(trials.read_bytes()).hexdigest()}
    (root / osearch.AT_BEST_RECORD).write_text(json.dumps(rec), encoding="utf-8")
    return root


def test_the_account_says_the_runs_read_none_of_the_design_never_a_part_of_it(tmp_path: Path) -> None:
    block = {**PUMP_BLOCK, "objective": {"quantity": "head", "direction": "maximise"}}
    old = " ".join(report.search_account(_pump_quest(tmp_path / "old", _pump_rec(None)), block))
    assert "never read 6 of the 9" in old, "main's words on a record without the field"
    new = " ".join(report.search_account(_pump_quest(tmp_path / "new", _pump_rec(IGNORED)), block))
    assert "never read 6 of the 9" not in new and "all 9 design variables" in new


def test_as_scanned_the_words_say_the_runs_computed_on_their_own() -> None:
    rec = {"done": True, "runs": 3, "as_scanned": True, "design_reads": IGNORED,
           "rows": [{"cell": {"flow": 1}, "alternative": {}, "design": {}, "at": "start", "why": osearch.AS_SCANNED_WHY}]}
    says = osearch.at_best_says(rec, PUMP)
    assert says.startswith("The settings were run again as the coarse scan ran them (3 runs each)")
    assert "cells" not in says
    assert "read none of the design variables FI gave them" in says
    assert "worse value than the starting design" not in says and "as its input" not in says


#: What origin/main's tables note says of the stored record below (computed once with main's code, pinned as text).
MAINS_NOTE = ("Each setting was run again with the best design the search found for its alternative as its input (2 runs "
              "each, on seeds the search did not use); these are at the starting design (the baseline) instead: every "
              "setting (it was not searched).")


def test_the_tables_note_of_a_stored_record_keeps_mains_words(tmp_path: Path) -> None:
    root = _pump_quest(tmp_path, _pump_rec(None))
    # one intended change since: with no alternatives, the start list counts its settings when not every one is at the
    # start (4 of the 5 here), where main said "every setting" after saying they were all run with the best design
    assert results_by_setting.design_note(root) == MAINS_NOTE.replace("every setting (", "4 of the 5 settings (")


def test_the_account_of_a_pass_run_as_scanned_says_the_runs_read_none_of_the_design_once(tmp_path: Path) -> None:
    block = {**PUMP_BLOCK, "objective": {"quantity": "head", "direction": "maximise"}}
    rows = [{"cell": c["cell"], "alternative": {}, "design": {n: 1.0 for n in PUMP}, "at": "start",
             "why": osearch.AS_SCANNED_WHY} for c in _pump_summary(scan=True)["cells"]]
    rec = {"done": True, "runs": 2, "as_scanned": True, "rows": rows, "design_reads": IGNORED}
    said = " ".join(report.search_account(_pump_quest(tmp_path, rec), block))
    assert said.count("read none of the design variables") == 1, said
    assert "it lists all" not in said and "cells" not in said


# --- a pass run as the scan ran it that cannot tell, or that read the design --------------------------------------------

def test_a_pass_with_a_failed_run_adds_nothing_and_the_claim_stands() -> None:
    passed = trial_runner.design_read_facts([_row(["flow"]), _row(["flow"], status="failed")], PUMP)
    assert passed["measurable"] is False
    reads = {**IGNORED, "pass": passed}
    assert osearch.design_ignored(reads), "a pass that cannot tell withdraws nothing"
    rows = [{"cell": c["cell"], "alternative": {}, "design": {n: 1.0 for n in PUMP}, "at": "start",
             "why": osearch.AS_SCANNED_WHY} for c in _pump_summary(scan=True)["cells"]]
    rec = {"done": True, "runs": 2, "as_scanned": True, "rows": rows, "design_reads": reads}
    got = osearch.design_from(_pump_summary(scan=True), rec, PUMP_BLOCK)
    assert [c["design_from"]["at"] for c in got["cells"]] == ["code"] * 5
    says = osearch.at_best_says(rec, PUMP)
    assert says.startswith("The settings were run again as the coarse scan ran them (2 runs each)"), says
    assert osearch.AS_SCANNED_OWN in says


def test_a_pass_run_as_scanned_that_read_the_design_is_never_said_to_be_at_the_best_design(tmp_path: Path) -> None:
    read_some = {"measurable": True, "read": ["w1"], "never": PUMP[1:], "why": ""}
    reads = {**IGNORED, "pass": read_some}
    assert not osearch.design_ignored(reads), "known positive: a pass that measurably read one withdraws the claim"
    rows = [{"cell": c["cell"], "alternative": {}, "design": {n: 1.0 for n in PUMP}, "at": "start",
             "why": osearch.AS_SCANNED_WHY} for c in _pump_summary(scan=True)["cells"]]
    rec = {"done": True, "runs": 2, "as_scanned": True, "rows": rows, "design_reads": reads}
    says = osearch.at_best_says(rec, [])
    assert says.startswith("The settings were run again as the coarse scan ran them (2 runs each)"), says
    assert "at the best design the search found for its alternative" not in says
    assert osearch.AS_SCANNED_OWN not in says, "no claim that the runs computed on their own"
    from tests.test_search_runs_follow_the_plan import CELLS, _fewer_runs, _study

    plan_rows = [(c, "start", osearch.AS_SCANNED_WHY, False, 2) for c in CELLS]
    one = {"measurable": True, "read": ["wall_mm"], "never": [], "why": ""}
    reads = {**_reads(["wall_mm"], ["wall_mm"], names=("wall_mm",)), "pass": one}
    root, protocol = _study(tmp_path, plan_rows, {"done": True, "runs": 2, "as_scanned": True, "design_reads": reads})
    said = _fewer_runs(root, protocol)
    assert "run again as the coarse scan ran it" in said and "at the starting design" not in said, said


def test_the_tables_note_with_no_pass_record_follows_the_searchs_record_as_the_stamp_does(tmp_path: Path) -> None:
    root = _pump_quest(tmp_path, _pump_rec(None))
    (root / osearch.AT_BEST_RECORD).unlink()
    plain = results_by_setting.design_note(root)
    assert plain.startswith("Each setting is at the starting design"), "known negative: no record of the reads"
    (root / optimise.RECORD).write_text(json.dumps({"design_reads": IGNORED}), encoding="utf-8")
    note = results_by_setting.design_note(root)
    assert not note.startswith("Each setting is at the starting design") and osearch.AS_SCANNED_OWN in note, note


# --- the run of a study (the harness, the search, the pass, run.py) --------------------------------------------------------

#: The code reads the design only when the search calls it; a row of the scan (or of the pass) runs at a design of its own.
OWN_DESIGN = '''\
import os


def run_cell(cell):
    if os.environ.get("FI_CELL_KIND") == "search":
        x, y = cell["x"], cell["y"]
    else:
        x, y = 1.0, -0.5
    return {"f": cell["scale"] * ((x - 2) ** 2 + (y + 1) ** 2) + 0.25 * cell["scale"]}
'''
ANALYSIS = ("import json, os\nbest = json.load(open(os.environ['FI_BEST_DESIGN']))\n"
            "print('RESULT_JSON: ' + json.dumps({'best_f': best['best']['objective']}))\n")


def _protocol() -> dict:
    return {"optimisation": _block(evaluation_budget={"starts": 2, "per_start": 20}, grid={"scale": [1.0, 2.0, 3.0]})}


async def _execute(root: Path, protocol: dict) -> dict:
    # The search's simulation was sent back once already for scan rows that ignore the design (UNREAD_SENT, checked in
    # tests/test_design_send_back.py) and stayed so: these tests are of what FI does with such rows after that.
    (root / optimise.UNREAD_SENT).parent.mkdir(parents=True, exist_ok=True)
    (root / optimise.UNREAD_SENT).write_text("{}\n", encoding="utf-8")
    runner = optimise.OptimisationRunner(LocalExecutor(), quest_root=root, protocol=protocol,
                                         simulate=root / "code" / "simulate.py", analysis=root / "code" / "experiment.py")
    result = await runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=300)
    assert result.returncode == 0, result.stderr
    return json.loads((root / osearch.AT_BEST_RECORD).read_text(encoding="utf-8"))


async def _run(tmp_path: Path, simulate: str, protocol: dict | None = None) -> tuple[Path, dict]:
    root = _quest(tmp_path, simulate)
    (root / "code" / "experiment.py").write_text(ANALYSIS, encoding="utf-8")
    return root, await _execute(root, protocol or _protocol())


def _top(path: Path) -> list[dict]:
    return [c for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c.get("level") is None]


@pytest.mark.asyncio
async def test_code_that_ignores_the_design_in_its_rows_is_run_again_as_scanned_and_stamped_code(tmp_path: Path) -> None:
    root, rec = await _run(tmp_path, OWN_DESIGN)
    reads = json.loads((root / optimise.RECORD).read_text(encoding="utf-8"))["design_reads"]
    assert reads["names"] == ["x", "y"] and reads["scan"]["never"] == ["x", "y"] and reads["search"]["read"] == ["x", "y"]
    assert rec["done"] is True and rec["as_scanned"] is True and osearch.design_ignored(rec["design_reads"])
    assert rec["design_reads"]["pass"]["never"] == ["x", "y"], "the pass's own rows read none of it either"
    scan_cells = [c["cell"] for c in _top(root / optimise.SCAN_DIR / "trials.json")]
    again = _top(root / "raw" / "trials.json")
    assert [c["cell"] for c in again] == scan_cells, "no design swapped in"
    assert all(r["at"] == "start" and r["why"] == osearch.AS_SCANNED_WHY for r in rec["rows"]), "no revert"
    assert {c["design_from"]["at"] for c in again} == {"code"}
    note = results_by_setting.design_note(root)
    assert note.startswith("The settings were run again as the coarse scan ran them")
    # run.py does the same: the scan's settings, no revert, the same numbers
    code_project.refresh(root, protocol=_protocol())
    study = json.loads((root / "code" / "study.json").read_text(encoding="utf-8"))
    assert study["at_best"]["as_scanned"] is True and study["design_reads"] == rec["design_reads"]
    done = subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    theirs = _top(root / "run_output" / "raw" / "trials.json")
    assert [c["cell"] for c in theirs] == scan_cells
    assert ({c["key"]: c["metrics"]["f"]["values"] for c in theirs}
            == {c["key"]: c["metrics"]["f"]["values"] for c in again})
    assert {c["design_from"]["at"] for c in theirs} == {"code"}
    assert "The settings were run again as the coarse scan ran them" in done.stderr


@pytest.mark.asyncio
async def test_code_that_reads_its_design_is_run_again_at_the_best_design_as_before(tmp_path: Path) -> None:
    from tests.test_optimise_runner import SIMULATE

    root, rec = await _run(tmp_path, SIMULATE)
    assert rec["done"] is True and "as_scanned" not in rec and not osearch.design_ignored(rec["design_reads"])
    best = json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))["best"]["design"]
    assert all(c["cell"]["x"] == best["x"] for c in _top(root / "raw" / "trials.json"))
    code_project.refresh(root, protocol=_protocol())
    study = json.loads((root / "code" / "study.json").read_text(encoding="utf-8"))
    assert "as_scanned" not in study["at_best"]


def test_the_papers_item_on_fewer_runs_says_the_settings_were_run_as_scanned_never_at_the_start(tmp_path: Path) -> None:
    from tests.test_search_runs_follow_the_plan import CELLS, _fewer_runs, _study

    rows = [(c, "start", osearch.AS_SCANNED_WHY, False, 2) for c in CELLS]
    reads = _reads(["wall_mm"], ["wall_mm"], names=("wall_mm",))
    root, protocol = _study(tmp_path / "scanned", rows, {"done": True, "runs": 2, "as_scanned": True,
                                                         "design_reads": reads})
    said = _fewer_runs(root, protocol)
    assert ("run again as the coarse scan ran it (the coarse scan's runs read none of the design variables FI gave them)"
            in said), said
    assert "at the starting design" not in said
    plain, protocol = _study(tmp_path / "plain", rows, {"done": True, "runs": 2})
    assert "at the starting design" in _fewer_runs(plain, protocol), "without the record: as before"


# --- every way out of the pass, a key only tested, a mixed study, a continued search, an earlier pass (real runs) ---------

async def _again_at_best(root: Path, timeout_s: int) -> dict:
    return await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", _protocol(), base_seed=0,
                                      timeout_s=timeout_s)


@pytest.mark.asyncio
async def test_a_pass_that_did_not_finish_keeps_the_record_the_code_stamp_and_says_so(tmp_path: Path) -> None:
    root, _rec = await _run(tmp_path, OWN_DESIGN)
    (root / osearch.AT_BEST_RECORD).unlink()  # else the finished pass is kept before the time left is looked at
    out = await _again_at_best(root, 0)
    assert out["done"] is False and out["why"] == "no time was left after the search and its check"
    for why in (out["why"], None):
        if why is None:  # the second way out: the search's copy of its scan cannot be read
            (root / optimise.SCAN_DIR / trial_runner.SUMMARY_NAME).unlink()
            out = await _again_at_best(root, 120)
            assert out["done"] is False and out["why"].startswith("the search's record of its coarse scan")
        on_disk = json.loads((root / osearch.AT_BEST_RECORD).read_text(encoding="utf-8"))
        assert osearch.design_ignored(on_disk["design_reads"])
        assert {c["design_from"]["at"] for c in _top(root / "raw" / "trials.json")} == {"code"}
        note = results_by_setting.design_note(root)
        assert note.startswith("Each setting is as the coarse scan ran it, not at the best design the search found: "
                               + out["why"]), note


#: As :data:`OWN_DESIGN`, but the rows test whether one design variable is there before running a design of their own.
TESTS_ONLY = OWN_DESIGN.replace("        x, y = 1.0, -0.5\n", '        x, y = (1.0 if "x" in cell else 0.0), -0.5\n')


@pytest.mark.asyncio
async def test_a_design_variable_the_rows_only_test_for_is_not_one_they_read(tmp_path: Path) -> None:
    assert TESTS_ONLY != OWN_DESIGN
    root, rec = await _run(tmp_path, TESTS_ONLY)
    reads = json.loads((root / optimise.RECORD).read_text(encoding="utf-8"))["design_reads"]
    assert reads["scan"]["measurable"] and reads["scan"]["never"] == ["x", "y"], reads
    assert rec["done"] is True and rec["as_scanned"] is True


#: Two alternatives: the cup's rows read the design, the mug's run a design of their own (the search's calls read it at
#: both). Once the mark is there (the pass), every run measures worse than the scan did.
MIXED = '''\
import os


def run_cell(cell):
    late = 100.0 if os.path.exists(r"__MARK__") else 0.0
    shift = 1.0 if cell["shape"] == "mug" else 0.0
    if os.environ.get("FI_CELL_KIND") == "search" or cell["shape"] == "cup":
        x, y = cell["x"], cell["y"]
    else:
        x, y = 1.0, -0.5
    return {"f": cell["scale"] * ((x - 2) ** 2 + (y + 1) ** 2) + shift + late}
'''


@pytest.mark.asyncio
async def test_in_a_mixed_study_only_the_alternative_whose_rows_read_none_of_the_design_skips_the_revert(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mark = tmp_path / "mark"
    real = optimise.run_at_best

    async def later(*args, **kwargs):
        mark.write_text("1", encoding="utf-8")  # the pass's runs measure worse than the scan's
        return await real(*args, **kwargs)

    monkeypatch.setattr(optimise, "run_at_best", later)
    protocol = {"optimisation": _block(evaluation_budget={"starts": 2, "per_start": 20},
                                       fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug"]})}
    root, rec = await _run(tmp_path, MIXED.replace("__MARK__", str(mark)), protocol)
    reads = rec["design_reads"]
    assert not osearch.design_ignored(reads) and osearch.unread_alternatives(reads) == [{"shape": "mug"}], reads
    assert rec["done"] is True and "as_scanned" not in rec
    by = {r["alternative"].get("shape"): r for r in rec["rows"]}
    assert by["cup"]["at"] == "start" and by["cup"]["why"] == osearch.WORSE_THAN_START, "known positive: as before"
    assert by["mug"]["at"] == "best" and "why" not in by["mug"], by["mug"]


@pytest.mark.asyncio
async def test_a_continued_search_keeps_the_record_of_what_the_runs_read(tmp_path: Path) -> None:
    # The search's baseline is evaluated before its coarse scan, so a scan at the starting design leaves no scan row in
    # the ledger to answer from: a continued search runs its scan again and writes the record from it.
    root, _first = await _run(tmp_path, OWN_DESIGN)
    norm = optimise._plan.normalize(_protocol()["optimisation"])[0]
    (root / optimise.ROUNDS_PATH).write_text(json.dumps({"block_sha256": optimise.block_sha(norm), "rounds": [
        {"added": 10, "target": None, "asked": "FI: the search was still improving when its budget ran out",
         "read_as": None, "auto": 1}]}), encoding="utf-8")
    rec = await _execute(root, _protocol())
    best = json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))
    assert optimise.continued_rounds(best), "the search was continued"
    reads = json.loads((root / optimise.RECORD).read_text(encoding="utf-8")).get("design_reads")
    assert reads and reads["scan"]["never"] == ["x", "y"] and reads["search"]["read"] == ["x", "y"], reads
    assert rec["done"] is True and rec["as_scanned"] is True


@pytest.mark.asyncio
async def test_a_search_after_a_repair_counts_the_reads_of_the_evaluations_it_ran_again(tmp_path: Path) -> None:
    root, _first = await _run(tmp_path, OWN_DESIGN)
    simulate = root / "code" / "simulate.py"
    simulate.write_text(simulate.read_text(encoding="utf-8") + "\n# a repair that changes no number\n", encoding="utf-8")
    rec = await _execute(root, _protocol())
    reads = json.loads((root / optimise.RECORD).read_text(encoding="utf-8")).get("design_reads")
    assert reads and reads["scan"]["never"] == ["x", "y"] and reads["search"]["read"] == ["x", "y"], reads
    assert rec["done"] is True and rec["as_scanned"] is True


@pytest.mark.asyncio
async def test_a_search_that_runs_its_own_scan_drops_an_earlier_pass_record(tmp_path: Path) -> None:
    from tests.test_optimise_runner import SIMULATE

    root = _quest(tmp_path, SIMULATE)
    earlier = root / osearch.AT_BEST_RECORD
    earlier.parent.mkdir(parents=True, exist_ok=True)
    earlier.write_text(json.dumps({"done": True, "runs": 2, "as_scanned": True, "rows": [],
                                   "design_reads": _reads(["x", "y"], ["x"], names=("x", "y"))}), encoding="utf-8")
    await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", _protocol(), base_seed=0,
                              timeout_s=300)
    assert not earlier.is_file(), "a record of a pass over another search's scan does not stand beside this one"
    assert "design_reads" in json.loads((root / optimise.RECORD).read_text(encoding="utf-8"))


# --- the run.log line of a kept pass, the reason of a pass that stopped on an error, run.py with no pass record --------


class _Log:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, msg: str, *args) -> None:
        self.lines.append(msg % args if args else msg)

    warning = info


@pytest.mark.asyncio
async def test_a_kept_pass_run_as_scanned_is_logged_as_the_scan_ran_it_never_at_the_best_design(tmp_path: Path) -> None:
    root, rec = await _run(tmp_path, OWN_DESIGN)
    assert rec["as_scanned"] is True
    log = _Log()
    out = await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", _protocol(), base_seed=0,
                                     timeout_s=120, log=log)
    assert out["done"] is True
    kept = [line for line in log.lines if line.endswith("kept")]
    assert kept and all("as the coarse scan ran them" in line and "best design" not in line for line in kept), log.lines
    # known positive: a pass that read the design keeps main's line
    from tests.test_optimise_runner import SIMULATE

    plain, _ = await _run(tmp_path / "plain", SIMULATE)
    log = _Log()
    await optimise.run_at_best(LocalExecutor(), sys.executable, plain, "code/simulate.py", _protocol(), base_seed=0,
                               timeout_s=120, log=log)
    assert any("already run again at the best design found" in line and line.endswith("kept") for line in log.lines)


@pytest.mark.asyncio
async def test_a_pass_run_as_scanned_that_stops_on_an_error_never_names_the_best_design(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _rec = await _run(tmp_path, OWN_DESIGN)
    (root / osearch.AT_BEST_RECORD).unlink()  # else the finished pass is kept

    async def boom(*args, **kwargs):
        raise RuntimeError("stopped")

    monkeypatch.setattr(optimise._trials, "run_trials", boom)
    log = _Log()
    out = await _again_at_best_logged(root, log)
    assert out["done"] is False and out["error"] == "RuntimeError"
    assert "best design" not in out["why"] and "as the coarse scan ran them" in out["why"], out["why"]
    assert any("as the coarse scan ran them stopped on an error" in line for line in log.lines), log.lines
    note = results_by_setting.design_note(root)
    assert note.count("best design") == 1, note  # only "not at the best design the search found"


async def _again_at_best_logged(root: Path, log: _Log) -> dict:
    return await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", _protocol(), base_seed=0,
                                      timeout_s=120, log=log)


@pytest.mark.asyncio
async def test_run_py_with_no_pass_record_stamps_as_fi_does_from_the_searchs_record(tmp_path: Path) -> None:
    root, _rec = await _run(tmp_path, OWN_DESIGN)
    (root / osearch.AT_BEST_RECORD).unlink()  # a run with no pass record (stopped between the search and the pass)
    reads = json.loads((root / optimise.RECORD).read_text(encoding="utf-8"))["design_reads"]
    assert osearch.design_ignored(reads)
    code_project.refresh(root, protocol=_protocol())
    study = json.loads((root / "code" / "study.json").read_text(encoding="utf-8"))
    assert "at_best" not in study and study.get("design_reads") == reads
    done = subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    theirs = _top(root / "run_output" / "raw" / "trials.json")
    assert theirs and {c["design_from"]["at"] for c in theirs} == {"code"}, "FI's stamp_stored stamps code here"
