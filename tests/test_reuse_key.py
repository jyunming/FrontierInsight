"""One key per kind of work FI reuses a record for (core/reuse_key.py): the trials, the search for the best design, the
timing of a run. A neutral toy simulation; no model call.

What must hold: a change to any file the run can read (the simulation, a module, the person's ``inputs/``, a file of
``data/``, a comment) is another key; the analysis FI writes and what a run writes under ``data/results/`` are not; an
unreadable file makes the key one no other read can match; a record an older FI wrote is not reused; and a frozen
study's record of an older FI is still kept (no new stop)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from core import optimise, reuse_key, trial_runner
from tests.test_optimise_runner import _count, _protocol, _quest, _run

SIM = "def run_cell(cell):\n    return {'f': cell['x'] ** 2}\n"


def _toy(tmp_path: Path) -> Path:
    root = tmp_path / "toy"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(SIM, encoding="utf-8")
    (root / "inputs").mkdir()
    (root / "inputs" / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "readings.csv").write_text("t,v\n0,1\n", encoding="utf-8")
    return root


def _trial_key(root: Path) -> str:
    return trial_runner._run_key(root / "code" / "simulate.py", {"grid": {"x": [1, 2]}}, 3, 0, True)


def test_the_same_files_give_the_same_key(tmp_path: Path) -> None:
    root = _toy(tmp_path)
    assert _trial_key(root) == _trial_key(root)


@pytest.mark.parametrize("path,text", [
    ("code/simulate.py", SIM + "# a comment\n"),   # bytes, not tokens: a comment may hold a value the run reads
    ("code/model_helper.py", "K = 1\n"),
    ("inputs/table.csv", "a,b\n1,3\n"),
    ("data/readings.csv", "t,v\n0,2\n"),            # in the run's copy, in no key before
    ("data/more/extra.csv", "x\n1\n"),
])
def test_a_change_to_a_file_the_run_can_read_is_another_key(tmp_path: Path, path: str, text: str) -> None:
    root = _toy(tmp_path)
    before = _trial_key(root)
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    assert _trial_key(root) != before


def test_what_a_run_writes_and_the_analysis_are_not_the_simulation(tmp_path: Path) -> None:
    root = _toy(tmp_path)
    before = _trial_key(root)
    (root / "data" / "results").mkdir()
    (root / "data" / "results" / "cache.bin").write_bytes(b"\x00\x01")
    (root / "code" / "fi_table.py").write_text("X = 1\n", encoding="utf-8")
    (root / "code" / "experiment.py").write_text("print(1)\n", encoding="utf-8")
    assert _trial_key(root) == before


def test_the_harness_is_part_of_the_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _toy(tmp_path)
    before = _trial_key(root)
    monkeypatch.setattr(trial_runner, "HARNESS_SOURCE", trial_runner.HARNESS_SOURCE + "\n# another harness\n")
    assert _trial_key(root) != before


def test_an_unreadable_file_is_never_reused_and_never_matches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _toy(tmp_path)
    real = reuse_key.digest

    def digest(path: Any) -> str:
        if Path(path).name == "table.csv":
            raise PermissionError("locked")
        return real(path)

    monkeypatch.setattr(reuse_key, "digest", digest)
    first = reuse_key.computed("trials", root, {"grid": {}}, seed=0, config={"runs": 1, "deterministic": True})
    second = reuse_key.computed("trials", root, {"grid": {}}, seed=0, config={"runs": 1, "deterministic": True})
    assert not first.complete and first.unreadable == ["inputs/table.csv"]
    assert first.key != second.key, "two unreadable reads must not match"
    assert not reuse_key.matches({"reuse": reuse_key.stamp(first)}, second)
    assert "inputs/table.csv" in reuse_key.why_not({"reuse": reuse_key.stamp(first)}, second)


def test_changed_names_what_moved(tmp_path: Path) -> None:
    root = _toy(tmp_path)
    old = reuse_key.computed("trials", root, {"grid": {}}, seed=0, config={"runs": 1, "deterministic": True})
    (root / "data" / "readings.csv").write_text("t,v\n0,9\n", encoding="utf-8")
    new = reuse_key.computed("trials", root, {"grid": {}}, seed=1, config={"runs": 1, "deterministic": True})
    assert new.changed(old) == ["data/readings.csv", "the seed"]
    assert "data/readings.csv" in reuse_key.why_not({"reuse": reuse_key.stamp(old)}, new)


def _run_record(root: Path) -> trial_runner.TrialRun:
    ledger, summary = root / "raw" / "ledger.jsonl", root / "raw" / "trials.json"
    ledger.parent.mkdir(exist_ok=True)
    ledger.write_text("{}\n", encoding="utf-8")
    summary.write_text("{}", encoding="utf-8")
    return trial_runner.TrialRun(cells=[], ledger_path=ledger, summary_path=summary)


def test_a_trial_record_of_an_older_fi_is_not_used_and_a_current_one_is(tmp_path: Path) -> None:
    root = _toy(tmp_path)
    (root / ".fi" / "trials").mkdir(parents=True)
    inputs = trial_runner._run_inputs(root / "code" / "simulate.py", {"grid": {}}, 1, 0, True)
    run = _run_record(root)
    trial_runner._save_run(root, inputs.key, run)  # no reuse block: what an older FI wrote
    assert trial_runner._load_run(root, inputs.key, inputs) is None
    assert "older version" in trial_runner._why_not_reused(root, inputs)
    trial_runner._save_run(root, inputs.key, run, inputs)
    assert trial_runner._load_run(root, inputs.key, inputs) is not None
    (root / "data" / "readings.csv").write_text("t,v\n0,7\n", encoding="utf-8")
    moved = trial_runner._run_inputs(root / "code" / "simulate.py", {"grid": {}}, 1, 0, True)
    assert trial_runner._load_run(root, moved.key, moved) is None
    assert "data/readings.csv" in trial_runner._why_not_reused(root, moved)


def test_the_sizing_key_names_the_rule_it_was_made_by() -> None:
    assert reuse_key.RULES["sizing"] >= 2


# --- the search --------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_search_is_kept_until_a_file_it_can_read_changes(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6})
    first = await _run(root, protocol)
    assert first.reused is False and reuse_key.is_current(json.loads((root / optimise.RECORD).read_text(encoding="utf-8")),
                                                         "search")
    spent = _count(root)
    again = await _run(root, protocol)
    assert again.reused is True and _count(root) == spent
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "readings.csv").write_text("t,v\n0,1\n", encoding="utf-8")  # a file the run can read, new
    after = await _run(root, protocol)
    assert after.reused is False and _count(root) > spent, "a changed data/ file is another search"


@pytest.mark.asyncio
async def test_a_search_does_not_depend_on_the_file_others_write(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6}, grid={"x": [-1.0, 1.0]})
    run = await _run(root, protocol)
    assert run.scan, "this search has a coarse scan"
    spent = _count(root)
    # another run of the trials (the improve step's measurement) rewrites the shared scan file
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": [], "other": "run"}), encoding="utf-8")
    again = await _run(root, protocol)
    assert again.reused is True and _count(root) == spent, "the search keeps its own copy of its scan"
    # its own copy changed: the record no longer stands for it
    (root / optimise.SCAN_DIR / "trials.json").write_text("{}", encoding="utf-8")
    third = await _run(root, protocol)
    assert third.reused is False


@pytest.mark.asyncio
async def test_a_search_record_of_an_older_fi_is_run_again(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6})
    await _run(root, protocol)
    spent = _count(root)
    path = root / optimise.RECORD
    record = json.loads(path.read_text(encoding="utf-8"))
    record.pop("reuse")
    path.write_text(json.dumps(record), encoding="utf-8")
    again = await _run(root, protocol)
    assert again.reused is False and _count(root) > spent


def test_the_stop_variants_and_the_rounds_come_from_the_one_builder(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    block = _protocol(evaluation_budget={"starts": 1, "per_start": 6})["optimisation"]
    rounds = [{"added": 5, "target": None}, {"added": 7, "target": 1.0}]
    inputs = optimise._run_inputs(root, block, 0, "run_cell", None, rounds, False, True, True)
    assert inputs.prefix(1).key == optimise._run_key(root, root / "code" / "simulate.py", block, 0, "run_cell", None,
                                                    rounds[:1], False, True, True)
    assert inputs.prefix(0).key == optimise._run_key(root, root / "code" / "simulate.py", block, 0, "run_cell", None, [],
                                                    False, True, True)
    variants = inputs.stop_variants()
    assert inputs.key in variants and len(variants) == 2
    assert variants[inputs.key] == frozenset()


@pytest.mark.asyncio
async def test_a_frozen_studys_record_of_an_older_fi_is_kept_and_stays_kept(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6}, grid={"x": [-1.0, 1.0]})
    run = await _run(root, protocol)
    spent = _count(root)
    # the record as an FI before this check wrote it: its own study key, no reuse block
    block = optimise._plan.normalize(protocol["optimisation"])[0]
    path = root / optimise.RECORD
    record = json.loads(path.read_text(encoding="utf-8"))
    record.pop("reuse")
    record["study_key"] = optimise._legacy_study_key(root, root / "code" / "simulate.py", block, "run_cell", None)
    path.write_text(json.dumps(record), encoding="utf-8")
    kept = await _run(root, protocol, frozen=True)
    assert kept.reused is True and not kept.problems and _count(root) == spent, kept.problems
    assert reuse_key.is_current(json.loads(path.read_text(encoding="utf-8")), "search"), "adopted: its scan is bound now"
    # the confirm run's own trials rewrite the shared scan file: the confirm still completes
    assert run.scan
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": [], "other": "run"}), encoding="utf-8")
    again = await _run(root, protocol, frozen=True)
    assert again.reused is True and not again.problems and _count(root) == spent


@pytest.mark.asyncio
async def test_a_frozen_study_whose_comments_changed_after_its_search_keeps_it_and_says_so(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6}, grid={"x": [-1.0, 1.0]})
    await _run(root, protocol)
    spent = _count(root)
    sim = root / "code" / "simulate.py"
    sim.write_text(sim.read_text(encoding="utf-8") + "\n# a note added after the search\n", encoding="utf-8")
    kept = await _run(root, protocol, frozen=True)
    assert kept.reused is True and not kept.problems and _count(root) == spent
    note = json.loads((root / optimise.RECORD).read_text(encoding="utf-8"))["reuse"]["note"]
    assert "code/simulate.py" in note and "was not repeated" in note
    # a change that is more than a comment is not the same study: no search record to keep
    sim.write_text(sim.read_text(encoding="utf-8").replace("** 2", "** 3"), encoding="utf-8")
    moved = await _run(root, protocol, frozen=True)
    assert moved.reused is False and moved.problems


@pytest.mark.asyncio
async def test_a_frozen_study_keeps_its_search_after_fi_is_updated_and_says_so(tmp_path: Path,
                                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """FI's own harness and search code are not what a frozen study's search was made from: after an update of FI the
    confirm stage keeps the search (it may not search again) and says what changed; a change to the simulation still stops."""
    root = _quest(tmp_path)
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6}, grid={"x": [-1.0, 1.0]})
    await _run(root, protocol)
    spent = _count(root)
    monkeypatch.setattr(trial_runner, "HARNESS_SOURCE", trial_runner.HARNESS_SOURCE + "\n# an updated harness\n")
    kept = await _run(root, protocol, frozen=True)
    assert kept.reused is True and not kept.problems and _count(root) == spent, kept.problems
    note = json.loads((root / optimise.RECORD).read_text(encoding="utf-8"))["reuse"]["note"]
    assert "FI's own trial harness" in note and "was not repeated" in note
    sim = root / "code" / "simulate.py"
    sim.write_text(sim.read_text(encoding="utf-8").replace("** 2", "** 3"), encoding="utf-8")
    moved = await _run(root, protocol, frozen=True)
    assert moved.reused is False and moved.problems


def test_the_quality_report_says_a_kept_search_met_changed_comments(tmp_path: Path) -> None:
    from core import quality_report

    root = tmp_path / "quest"
    (root / ".fi" / "optimisation").mkdir(parents=True)
    note = "the simulation's comments or line endings changed after its search (code/simulate.py); the search was not repeated"
    (root / ".fi" / "optimisation" / "run.json").write_text(json.dumps({"reuse": {"schema": 2, "note": note}}),
                                                            encoding="utf-8")
    rows = quality_report._run_problems(quality_report._Quest(root))
    assert any("comments or line endings changed" in str(r) for r in rows), rows


@pytest.mark.asyncio
async def test_a_frozen_study_is_not_stopped_by_a_missing_scan_copy_or_an_unreadable_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path)
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6}, grid={"x": [-1.0, 1.0]})
    await _run(root, protocol)
    spent = _count(root)
    # the search's own copy of its scan is gone: main kept the search while the scan file in raw/ was there
    shutil_rmtree = __import__("shutil").rmtree
    shutil_rmtree(root / optimise.SCAN_DIR)
    kept = await _run(root, protocol, frozen=True)
    assert kept.reused is True and not kept.problems and _count(root) == spent
    # a file of the study that cannot be read: main skipped it in the key, so the frozen study is not refused for it
    real = reuse_key.digest

    def digest(path: Any) -> str:
        if Path(path).name == "simulate.py":
            raise PermissionError("locked")
        return real(path)

    monkeypatch.setattr(reuse_key, "digest", digest)
    again = await _run(root, protocol, frozen=True)
    assert again.reused is True and not again.problems and _count(root) == spent


@pytest.mark.asyncio
async def test_a_frozen_record_from_before_study_keys_is_kept_by_its_exploration_seed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import phased

    root = _quest(tmp_path)
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6}, grid={"x": [-1.0, 1.0]})
    await _run(root, protocol)
    spent = _count(root)
    block = optimise._plan.normalize(protocol["optimisation"])[0]
    path = root / optimise.RECORD
    record = json.loads(path.read_text(encoding="utf-8"))
    record.pop("reuse")
    record.pop("study_key")
    record["key"] = optimise._legacy_run_key(root, root / "code" / "simulate.py", block, 0, "run_cell", None)
    path.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(phased, "load", lambda _root: {"explore_seed_bases": [0]})
    kept = await _run(root, protocol, frozen=True)
    assert kept.reused is True and not kept.problems and _count(root) == spent, kept.problems


@pytest.mark.asyncio
async def test_a_file_that_becomes_unreadable_after_the_search_does_not_stop_a_frozen_study(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path)
    (root / "code" / "params.txt").write_text("k = 1\n", encoding="utf-8")
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6})
    await _run(root, protocol)
    spent = _count(root)
    real = reuse_key.version_digest

    def version_digest(path: Any) -> str:
        if Path(path).name == "params.txt":
            raise PermissionError("locked")
        return real(path)

    monkeypatch.setattr(reuse_key, "version_digest", version_digest)
    kept = await _run(root, protocol, frozen=True)
    assert kept.reused is True and not kept.problems and _count(root) == spent, kept.problems
    # a readable file that really changed is still another study
    (root / "code" / "simulate.py").write_text(SIM.replace("** 2", "** 3"), encoding="utf-8")
    assert (await _run(root, protocol, frozen=True)).problems


def test_a_scan_copy_that_cannot_be_made_leaves_no_copy_of_an_earlier_search(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    root = _toy(tmp_path)
    (root / "raw").mkdir()
    (root / "raw" / "trials.json").write_text("{}", encoding="utf-8")
    (root / optimise.SCAN_DIR).mkdir(parents=True)
    (root / optimise.SCAN_DIR / "trials.json").write_text('{"older": true}', encoding="utf-8")
    monkeypatch.setattr(shutil, "copyfile", lambda *a, **k: (_ for _ in ()).throw(PermissionError("no")))
    optimise.keep_scan_copy(root)
    assert optimise.scan_hashes(root) == {}


@pytest.mark.asyncio
async def test_a_data_file_changed_after_the_freeze_does_not_stop_the_confirm_stage(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    protocol = _protocol(evaluation_budget={"starts": 1, "per_start": 6}, grid={"x": [-1.0, 1.0]})
    await _run(root, protocol)
    spent = _count(root)
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "readings.csv").write_text("t,v\n0,5\n", encoding="utf-8")
    kept = await _run(root, protocol, frozen=True)
    assert kept.reused is True and not kept.problems and _count(root) == spent, kept.problems


def test_the_small_records_follow_the_same_list_including_data(tmp_path: Path) -> None:
    from core import cost_model, outside_run

    root = _toy(tmp_path)
    sim = root / "code" / "simulate.py"
    before = (outside_run.code_version(root), trial_runner.code_inputs_sha(root, SIM), cost_model.design_key({"g": 1}, sim))
    (root / "data" / "readings.csv").write_text("t,v\n0,3\n", encoding="utf-8")
    after = (outside_run.code_version(root), trial_runner.code_inputs_sha(root, SIM), cost_model.design_key({"g": 1}, sim))
    assert all(a != b for a, b in zip(before, after))
    (root / "data" / "results").mkdir()
    (root / "data" / "results" / "x.bin").write_bytes(b"1")
    assert (outside_run.code_version(root), trial_runner.code_inputs_sha(root, SIM), cost_model.design_key({"g": 1}, sim)) == after


# --- what a run actually opened (the files the key leaves out) ---------------------------------------------------------

READS_OTHER = '''
import os

def run_cell(cell):
    base = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base, "notes_for_run.txt"), encoding="utf-8") as fh:
        return {"f": float(len(fh.read()))}
'''

READS_DATA = '''
import os

def run_cell(cell):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "data", "readings.csv"), encoding="utf-8") as fh:
        n = len(fh.read())
    os.makedirs(os.path.join(root, "data", "results", "cache"), exist_ok=True)
    with open(os.path.join(root, "data", "results", "cache", "tmp.txt"), "w", encoding="utf-8") as fh:
        fh.write("x")
    return {"f": float(n)}
'''


def _opened_run(tmp_path: Path, source: str, extra: dict[str, str]) -> tuple[Path, Any]:
    import asyncio

    from core.execution import SharedInterpreterExecutor

    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(source, encoding="utf-8")
    (root / "data").mkdir()
    (root / "data" / "readings.csv").write_text("t,v\n0,1\n", encoding="utf-8")
    for rel, text in extra.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    run = asyncio.run(trial_runner.run_trials(
        SharedInterpreterExecutor(python_version=f"{sys.version_info[0]}.{sys.version_info[1]}"), sys.executable, root, "code/simulate.py", {"x": [1]},
                                              runs_per_setting=1, base_seed=0, deterministic=True, timeout_s=120))
    return root, run


def test_the_files_a_run_opened_are_recorded_and_the_run_written_folders_are_left_out(tmp_path: Path) -> None:
    root, run = _opened_run(tmp_path, READS_DATA, {})
    opened = run.opened()
    assert "data/readings.csv" in [o.lower() for o in opened] or any(o.endswith("data/readings.csv") for o in opened), opened
    files = reuse_key.files(root, "simulation").digests
    assert reuse_key.left_out(opened, files) == [], "the data file is in the key; the cache folder is written by the run"


def test_a_run_that_read_a_file_the_key_leaves_out_is_not_reused_and_the_file_is_named(tmp_path: Path) -> None:
    # a note beside the simulation: FI writes notes like README.md itself, so the key leaves them out
    root, run = _opened_run(tmp_path, READS_OTHER.replace("notes_for_run.txt", "README.md"), {"code/README.md": "hello"})
    inputs = trial_runner._run_inputs(root / "code" / "simulate.py", {"grid": {"x": [1]}}, 1, 0, True)
    left = reuse_key.left_out(run.opened(), inputs.files)
    assert left == ["code/README.md"], (left, run.opened())
    (root / ".fi" / "trials").mkdir(parents=True, exist_ok=True)
    (root / "raw").mkdir(exist_ok=True)
    trial_runner._save_run(root, inputs.key, run, inputs)
    assert trial_runner._load_run(root, inputs.key, inputs) is None
    assert "code/README.md" in trial_runner._why_not_reused(root, inputs)


IMPORTS_DRAWING_CALLS = '''
import fi_figure_calls  # as FI's frame runtime does when it loads

def run_cell(cell):
    return {"f": float(fi_figure_calls.X)}
'''


def _with_drawing_calls(tmp_path: Path) -> tuple[Path, Any, Any]:
    root, run = _opened_run(tmp_path, IMPORTS_DRAWING_CALLS, {"code/fi_figure_calls.py": "X = 1\n"})
    inputs = trial_runner._run_inputs(root / "code" / "simulate.py", {"grid": {"x": [1]}}, 1, 0, True)
    return root, run, inputs


def test_a_run_that_imported_fi_s_drawing_calls_is_reused_after_an_analysis_only_change(tmp_path: Path) -> None:
    # every trial imports the drawing calls through FI's frame, so a record that read them must still be reusable
    root, run, inputs = _with_drawing_calls(tmp_path)
    assert "code/fi_figure_calls.py" in run.opened(), run.opened()
    assert reuse_key.left_out(run.opened(), inputs.files) == []
    (root / ".fi" / "trials").mkdir(parents=True, exist_ok=True)
    (root / "raw").mkdir(exist_ok=True)
    trial_runner._save_run(root, inputs.key, run, inputs)
    (root / "code" / "experiment.py").write_text("print('analysis repaired')\n", encoding="utf-8")  # an analysis repair
    again = trial_runner._run_inputs(root / "code" / "simulate.py", {"grid": {"x": [1]}}, 1, 0, True)
    assert again.key == inputs.key
    assert trial_runner._load_run(root, again.key, again) is not None


def test_a_change_to_fi_s_drawing_calls_runs_the_trials_again(tmp_path: Path) -> None:
    root, _run, inputs = _with_drawing_calls(tmp_path)
    (root / "code" / "fi_figure_calls.py").write_text("X = 2\n", encoding="utf-8")
    again = trial_runner._run_inputs(root / "code" / "simulate.py", {"grid": {"x": [1]}}, 1, 0, True)
    assert again.key != inputs.key


def test_every_fi_file_the_frame_runtime_imports_when_it_loads_is_in_the_key(tmp_path: Path) -> None:
    # the rule, not one name: a trial process loads fi_frame.py, which opens each fi_* module it imports at the top; the key
    # must list each of them, or the record of the trials is refused after every analysis-only repair
    import ast

    from core import code_layout, skeleton

    tree = ast.parse(skeleton.RUNTIME)  # the text FI writes as code/fi_frame.py
    loaded: set[str] = set()
    for top in tree.body:  # the module level, and a try block at the module level
        for node in ast.walk(top) if isinstance(top, ast.Try) else [top]:
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("fi_"):
                loaded.add(node.module + ".py")
            elif isinstance(node, ast.Import):
                loaded.update(a.name + ".py" for a in node.names if a.name.startswith("fi_"))
    assert skeleton.FIGURE_CALLS_FILE in loaded, loaded
    root = tmp_path / "q"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(SIM, encoding="utf-8")
    for name in loaded:
        (root / "code" / name).write_text("X = 1", encoding="utf-8")
    listed = {p.name for p in code_layout.simulation_inputs(root)}
    assert loaded <= listed, sorted(loaded - listed)


# ---- slice 4: the checks and the numeric-warnings resume read the same files ------------------------------------------


def test_the_hidden_check_version_follows_the_simulation_files_and_not_the_analysis(tmp_path: Path) -> None:
    from core import hidden_check

    root = tmp_path / "q"
    (root / "code").mkdir(parents=True)
    (root / "inputs").mkdir()
    (root / "code" / "simulate.py").write_text("def run_cell(c):\n    return 1\n", encoding="utf-8")
    (root / "inputs" / "p.csv").write_text("a\n1\n", encoding="utf-8")
    base = hidden_check.code_sha(root)
    assert base
    (root / "code" / "experiment.py").write_text("x = 1\n", encoding="utf-8")  # the analysis: no new check
    assert hidden_check.code_sha(root) == base
    (root / "inputs" / "p.csv").write_text("a\n2\n", encoding="utf-8")  # the person's file: the simulation may read it
    assert hidden_check.code_sha(root) != base


def main_digest(files: dict[str, bytes]) -> str:
    """The hash an older FI (main) wrote into its check records for a ``code/`` folder of these files (top level only):
    each file's name and bytes, in name order, ``inputs/`` and ``data/`` not hashed."""
    import hashlib

    d = hashlib.sha256()
    for name in sorted(files):
        d.update(name.encode("utf-8") + b"\0" + files[name] + b"\0")
    return d.hexdigest()


_SIMULATE_BYTES = b"def run_cell(cell):\n    return {'a': float(cell['n']), 'b': float(cell['n'])}\n"
_INVARIANT = {"name": "balance", "kind": "invariant", "check": "a equals b", "expected": 0, "tolerance": 1e-9,
              "case": {"n": 4}, "measure": "abs(a - b)"}


def _main_written_quest(tmp_path: Path) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    """A quest whose hidden-check and dependence records an older FI (main) wrote on the code as it is now."""
    from core import hidden_check, second_impl

    root = tmp_path / "q"
    (root / "code").mkdir(parents=True)
    (root / "inputs").mkdir()
    (root / "code" / "simulate.py").write_bytes(_SIMULATE_BYTES)
    (root / "code" / "requirements.txt").write_text("numpy\n", encoding="utf-8")  # FI's own project file: not hashed
    (root / "inputs" / "p.csv").write_text("a\n1\n", encoding="utf-8")
    old = main_digest({"simulate.py": _SIMULATE_BYTES})
    protocol = {"grid": {"n": [4, 8]}, "oracles": [_INVARIANT]}
    key = hidden_check.checks_key(protocol)
    sha = hidden_check.write(root, {"code_sha256": old, "checks_key": key, "not_covered": [], "status": "passed",
                                    "cases": [{"name": "balance", "kind": "invariant", "case": {"n": 8},
                                               "changed": "n = 8", "value": 0.0, "expected": 0, "limit": 1e-9,
                                               "passed": True}]})
    (root / second_impl.DEPENDENCE).parent.mkdir(parents=True, exist_ok=True)
    (root / second_impl.DEPENDENCE).write_text(json.dumps({"code_sha256": old, "names": ["solve", "edge"], "functions": {
        "solve": {"status": second_impl.FEEDS}, "edge": {"status": second_impl.DISCARDED}}}), encoding="utf-8")
    return root, protocol, [{"sha256": sha, "status": "passed", "code_sha256": old, "checks_key": key}]


def test_check_records_an_older_fi_wrote_on_the_same_code_read_as_made_on_it(tmp_path: Path) -> None:
    """Records main wrote keep its hash of ``code/``: read by main's rule, they are not stale on the same code (a quest
    resumed on a newer FI keeps its checks, its earlier failure and its dependence verdicts)."""
    from core import hidden_check, second_impl

    root, protocol, written = _main_written_quest(tmp_path)
    assert hidden_check.code_sha(root) != written[0]["code_sha256"], "this FI's own rule hashes other files"
    assert hidden_check.evidence_gaps(root, protocol, written) == []
    earlier = hidden_check.evidence_gaps(root, protocol, [{**written[0], "status": "failed", "sha256": "x"}, *written])
    assert len(earlier) == 1 and "an earlier run of this same code failed" in earlier[0]
    assert set(second_impl.read_dependence(root)) == {"solve", "edge"}
    assert any("`edge`" in g and "thrown away" in g for g in second_impl.dependence_gaps(root))
    # main's coverage is kept for its own records: a change under inputs/ alone (which main never hashed) leaves them as made
    (root / "inputs" / "p.csv").write_text("a\n2\n", encoding="utf-8")
    assert hidden_check.evidence_gaps(root, protocol, written) == []


def test_check_records_an_older_fi_wrote_on_other_code_still_read_as_other_code(tmp_path: Path) -> None:
    from core import hidden_check, second_impl

    root, protocol, written = _main_written_quest(tmp_path)
    (root / "code" / "simulate.py").write_bytes(_SIMULATE_BYTES + b"# changed\n")
    gaps = hidden_check.evidence_gaps(root, protocol, written)
    assert len(gaps) == 1 and "changed after FI ran them" in gaps[0]
    earlier = hidden_check.evidence_gaps(root, protocol, [{**written[0], "status": "failed", "sha256": "x"}, *written])
    assert not any("earlier run of this same code" in g for g in earlier)
    assert second_impl.read_dependence(root) == {} and second_impl.dependence_gaps(root) == []
    # a value no rule gives for this code is other code too
    (root / "code" / "simulate.py").write_bytes(_SIMULATE_BYTES)
    record = hidden_check.load(root)
    sha = hidden_check.write(root, {**record, "code_sha256": "0" * 64})
    gaps = hidden_check.evidence_gaps(root, protocol, [{**written[0], "sha256": sha, "code_sha256": "0" * 64}])
    assert len(gaps) == 1 and "changed after FI ran them" in gaps[0]


def test_a_check_record_this_fi_writes_follows_its_own_rule(tmp_path: Path) -> None:
    from core import hidden_check

    root, protocol, written = _main_written_quest(tmp_path)
    now = hidden_check.code_sha(root)
    record = hidden_check.load(root)
    sha = hidden_check.write(root, {**record, "code_sha256": now})
    mine = [{**written[0], "sha256": sha, "code_sha256": now}]
    assert hidden_check.evidence_gaps(root, protocol, mine) == []
    (root / "inputs" / "p.csv").write_text("a\n2\n", encoding="utf-8")  # this rule covers the person's files
    assert "changed after FI ran them" in hidden_check.evidence_gaps(root, protocol, mine)[0]


def test_a_repair_in_the_package_is_not_accepted_as_unchanged_after_a_numeric_stop(tmp_path: Path) -> None:
    from core.engine import Engine
    from tests.test_numeric_warnings import _cfg

    engine = Engine(_cfg(tmp_path))
    code = engine.quest_root / "code"
    (code / "pkg").mkdir(parents=True, exist_ok=True)
    (code / "simulate.py").write_text("import pkg\n", encoding="utf-8")
    (code / "experiment.py").write_text("print(1)\n", encoding="utf-8")
    (code / "pkg" / "__init__.py").write_text("K = 1\n", encoding="utf-8")
    marker = engine.fi_dir / "numeric_stop.json"
    marker.parent.mkdir(parents=True, exist_ok=True)

    def stop(rule: int) -> None:
        marker.write_text(json.dumps({"scripts_sha": engine._scripts_sha(rule), "scripts_rule": rule}), encoding="utf-8")

    stop(2)
    assert engine._resume_after_numeric_stop() == {"numeric_warnings_accepted": True}
    stop(2)
    (code / "pkg" / "__init__.py").write_text("K = 2\n", encoding="utf-8")
    assert engine._resume_after_numeric_stop().get("exec_patch_pending") is True
    # a marker written by the first rule (two scripts only) is read by it: the package is not looked at
    marker.write_text(json.dumps({"scripts_sha": engine._scripts_sha(1)}), encoding="utf-8")
    (code / "pkg" / "__init__.py").write_text("K = 3\n", encoding="utf-8")
    assert engine._resume_after_numeric_stop() == {"numeric_warnings_accepted": True}


def test_a_frozen_studys_old_search_key_is_made_from_the_texts_the_record_was_written_with() -> None:
    """The confirm stage may not search again: the old rule's key holds the harness text and the search code of the FI that
    wrote the record, kept whole in ``core/legacy_keys/`` (the text of main before the recording of opened files), never
    today's files, which differ from them. Their hashes are pinned: changing one makes records of that FI strangers."""
    import hashlib

    assert "addaudithook" in trial_runner.HARNESS_SOURCE and "addaudithook" not in trial_runner.LEGACY_HARNESS_SOURCE
    assert hashlib.sha256(trial_runner.LEGACY_HARNESS_SOURCE.encode()).hexdigest() == (
        "831539879b828b617986db62e3137e8d6026958d2463d008c5eea4fb53019f9c")
    assert hashlib.sha256(optimise._LEGACY_SEARCH_LF).hexdigest() == (
        "2021750ea1b0c98244144b278258a142ac8ca3127ed7c93131fb694df52038af")


# ---- the known-answer checks ----------------------------------------------------------------------------------------------

CHECK = {"name": "square of two", "expected": 4.0, "tolerance": 0.1, "case": {"x": 2}, "measure": "f"}


def _answers(root: Path, check: dict[str, Any] = CHECK, limit_s: int = 60, **reading: Any) -> reuse_key.Inputs:
    return reuse_key.computed("known_answers", root, {"oracles": [check]}, config={"checks": [check], "reading": reading, "limit_s": limit_s})


def _measured(**mc: Any) -> list[dict[str, Any]]:
    return [{"name": "square of two", "value": 4.0, "measured_by": "engine", **({"mc": mc} if mc else {})}]


def test_the_checks_are_measured_once_per_version_of_the_simulation(tmp_path: Path) -> None:
    root = _toy(tmp_path)
    assert trial_runner.kept_known_answers(root, _answers(root)) is None
    assert trial_runner.keep_known_answers(root, _answers(root), _measured(), [])
    (root / "code" / "experiment.py").write_text("print('the analysis changed')\n", encoding="utf-8")
    assert trial_runner.kept_known_answers(root, _answers(root)) == _measured()
    # another check, another reading of the trials, another simulation: measured again
    assert trial_runner.kept_known_answers(root, _answers(root, {**CHECK, "expected": 5.0})) is None
    assert trial_runner.kept_known_answers(root, _answers(root, paired=True)) is None
    assert trial_runner.kept_known_answers(root, _answers(root, limit_s=120)) is None  # more time: more trials could run
    (root / "code" / "simulate.py").write_text(SIM.replace("** 2", "** 3"), encoding="utf-8")
    assert trial_runner.kept_known_answers(root, _answers(root)) is None
    assert trial_runner.keep_known_answers(root, _answers(root), [{**_measured()[0], "value": 8.0}], [])
    (root / "code" / "simulate.py").write_text(SIM, encoding="utf-8")  # a change given up: the version before it is still known
    assert trial_runner.kept_known_answers(root, _answers(root)) == _measured()


@pytest.mark.parametrize("checks, problems, kept", [
    (_measured(verdict="pass", why=""), [], True),
    (_measured(verdict="partial", why="time"), [], True),  # it passed on the trials there was time for, in the same time
    (_measured(verdict="fail", why=""), [], True),
    (_measured(verdict="undecided", why="failed_trials", failed_example="a settled state was not reached"), [], False),
    (_measured(verdict="undecided", why="time"), [], False),
    (_measured(verdict="undecided", why="failed_trials", failed_example="MemoryError"), [], False),
    (_measured(verdict="fail", why="", confirm={"trials": 0, "value": None, "verdict": None}), [], False),
    ([{**_measured()[0], "value": None}], [], False),
    ([{**_measured()[0], "measured_by": "script"}], [], False),
    (_measured(), ["the simulation could not be run on its case"], False),
    ([], [], False),
])
def test_only_a_measurement_a_second_run_could_not_better_is_kept(tmp_path: Path, checks: Any, problems: Any, kept: bool) -> None:
    root = _toy(tmp_path)
    assert trial_runner.keep_known_answers(root, _answers(root), checks, problems) is kept
    assert (trial_runner.kept_known_answers(root, _answers(root)) is not None) is kept


def test_a_check_that_could_not_be_settled_does_not_send_the_others_through_again(tmp_path: Path) -> None:
    root = _toy(tmp_path)
    plan = [{**CHECK, "name": n} for n in ("first", "second", "third")]
    passed = [{"name": n, "value": 4.0, "measured_by": "engine", "mc": {"verdict": "pass", "why": ""}} for n in ("first", "third")]
    opened = {"name": "second", "value": 0.0, "measured_by": "engine", "mc": {"verdict": "undecided", "why": "failed_trials"}}
    assert trial_runner.keep_known_answers(root, _answers(root), [passed[0], opened, passed[1]], [])
    kept = trial_runner.kept_known_answers(root, _answers(root))
    assert kept == passed
    assert trial_runner.still_to_measure(plan, kept) == [plan[1]] and trial_runner.still_to_measure(plan, None) == plan
    assert trial_runner.in_plan_order(plan, kept, [opened]) == [passed[0], opened, passed[1]]
    twins = [plan[0], {**plan[0], "expected": 5.0}]  # two checks of one name: whose number it is could not be told
    assert trial_runner.still_to_measure(twins, passed) == twins


def test_checks_whose_runs_read_a_file_the_key_does_not_compare_are_not_kept(tmp_path: Path) -> None:
    root = _toy(tmp_path)
    assert not trial_runner.keep_known_answers(root, _answers(root), _measured(), [], {"code/simulate.py", "code/table.npy"})
    assert trial_runner.kept_known_answers(root, _answers(root)) is None
    assert trial_runner.keep_known_answers(root, _answers(root), _measured(), [], {"code/simulate.py"})


def test_any_change_of_fis_own_code_measures_the_checks_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _toy(tmp_path)
    assert trial_runner.keep_known_answers(root, _answers(root), _measured(), [])
    fi = tmp_path / "fi"
    fi.mkdir()
    for f in Path(reuse_key.__file__).parent.glob("*.py"):
        (fi / f.name).write_bytes(f.read_bytes() + (b"\n# fixed\n" if f.name == "oracle_forms.py" else b""))
    monkeypatch.setattr(reuse_key, "__file__", str(fi / "reuse_key.py"))
    assert trial_runner.kept_known_answers(root, _answers(root)) is None


# ---- FI's own file beside the code, written by an earlier version of FI ------------------------------------------------


def test_fis_own_file_of_an_earlier_version_is_not_part_of_the_simulation(tmp_path: Path) -> None:
    """A study that goes on under a newer FI: the helper FI wrote for the analysis holds FI's text of then. It counted as the
    study's own file, so a main run of an hour and a half was made again for nothing."""
    import hashlib

    from core import code_layout, code_project, extremes, finding_repair

    root = tmp_path / "q"
    (root / "code").mkdir(parents=True)
    (root / ".fi").mkdir()
    (root / "code" / "simulate.py").write_text(SIM, encoding="utf-8")
    helper = root / "code" / extremes.HELPER_FILE
    helper.write_text(extremes.helper_text(), encoding="utf-8")
    same = {p.name for p in code_layout.simulation_inputs(root)}
    old = "# FI's helper as an earlier version wrote it\n" + extremes.helper_text()
    helper.write_bytes(old.encode("utf-8"))
    assert extremes.HELPER_FILE in {p.name for p in code_layout.simulation_inputs(root)}  # nothing says FI wrote it
    (root / code_project.RECORD).write_text(
        json.dumps({extremes.HELPER_FILE: hashlib.sha256(old.encode("utf-8")).hexdigest()}), encoding="utf-8")
    assert {p.name for p in code_layout.simulation_inputs(root)} == same
    assert finding_repair._is_fis_helper(helper)
    helper.write_bytes(old.replace("\n", "\r\n").encode("utf-8"))  # the same text as Windows writes it
    assert {p.name for p in code_layout.simulation_inputs(root)} == same
    helper.write_bytes((old + "VALUE = 3\n").encode("utf-8"))  # changed after FI wrote it: the study's own from then on
    assert extremes.HELPER_FILE in {p.name for p in code_layout.simulation_inputs(root)}
    assert not finding_repair._is_fis_helper(helper)
