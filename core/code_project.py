"""The quest's ``code/`` folder as a project that runs on its own.

FI runs the experiment through its own runner (:mod:`core.trial_runner`, :mod:`core.split_run`), but a person who
opens ``code/`` should find something they can run and keep: a ``README.md`` saying in plain words what it computes and
which file is which, a ``requirements.txt``, and ``run.py``, one command that does what FI does (the simulation, then
the analysis). :func:`refresh` writes them after the code is written and after every run or refine that changed it, so
they follow the scripts. A file a person edited is never overwritten: FI records the hash of what it last wrote
(``.fi/code_project.json``) and leaves a file whose bytes differ, or one FI did not write, exactly as it is.

``run.py`` is standard library only. For a simulation that follows the trial contract it repeats what FI's runner does
for replicate 0 (the same cells, the same seeds, one process per setting, the same per-setting summary); the settings
it needs are in ``study.json`` beside it. It works in a folder of its own (``run_output/`` beside ``code/`` inside a
quest, ``output/`` when the folder has been copied elsewhere), so running it never touches the quest's own results.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from . import experiment_deps as _experiment_deps
from .execution import scrub_secrets
from . import proc_tree as _proc_tree
from . import study_runs as _study_runs
from .proc_tree import ProcessTree as _ProcessTree
from . import mc_error as _mc_error
from . import metric_spec as _metric_spec
from . import optimise_search as _search
from . import split_run as _split_run
from . import trial_runner as _trial_runner

RECORD = Path(".fi") / "code_project.json"
INSTALLED = Path(".fi") / "installed_deps.json"
README = "README.md"
REQUIREMENTS = "requirements.txt"
RUN = "run.py"
STUDY = "study.json"
#: The search for the best design, copied beside run.py so it repeats FI's search without FI (core/optimise_search.py).
SEARCH = "fi_search.py"
#: FI's value of a result the plan declares largest or smallest, copied beside run.py so it writes the same file without FI
#: (core/extremes.py), and the analysis draws it from there.
EXTREMES = "fi_extremes.py"

RUN_SOURCE = r'''"""Runs this study: the simulation (when there is one), then the analysis. Written by Frontier Insight.

    python run.py

Needs the packages in requirements.txt. Inside a quest folder it works in ../run_output/ (so the quest's own results
stay as FI wrote them); copied elsewhere, in ./output/. Raw results go to raw/ there, and so do the figures and files
the analysis writes.
"""
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUEST = HERE.parent if (HERE.parent / ".fi").is_dir() else None
WORK = (QUEST / "run_output") if QUEST else (HERE / "output")


# @IN_RUN@ (the text of core/in_run.py: what a run returned, read as FI reads it)

# @ONLY_COUNTED@ (core/metric_spec.py: the runs a mean over some of them is over)

MAX_SETTINGS = 500000  # the most settings listed from one grid (core.optimise_search.MAX_LISTED_SETTINGS)


def cells(grid, sub_studies=None):
    axes = list(grid.items())
    if sub_studies:  # the settings of each sub-study in turn, none twice (core.optimise_search.grid_cells)
        out, seen = [], set()
        for sub in sub_studies:
            held = sub.get("hold") or {}
            choices = [range(len(v)) if a in sub["vary"] else [next((i for i, x in enumerate(v) if a in held and x == held[a]), 0)]
                       for a, v in axes]
            for picked in itertools.product(*choices):
                if picked not in seen:
                    seen.add(picked)
                    out.append({a: v[i] for (a, v), i in zip(axes, picked)})
                    if len(out) > MAX_SETTINGS:
                        raise SystemExit("the study asks for more than {:,} settings; this script does not list or run more".format(MAX_SETTINGS))
        return out
    size = math.prod(len(v) for v in grid.values())
    if size > MAX_SETTINGS:
        raise SystemExit("the study asks for {:,} settings; this script does not list or run more than {:,}".format(size, MAX_SETTINGS))
    if not axes:
        return [{}]
    return [dict(zip((a for a, _ in axes), combo)) for combo in itertools.product(*(v for _, v in axes))]


def runs_each(study, cell):
    """The runs of one setting: the study's, or fewer when its part gives its settings fewer
    (core.optimise_search.runs_of)."""
    runs, subs = int(study.get("runs_per_setting") or 1), study.get("sub_studies") or []
    own = [sub.get("runs") or runs for sub in subs
           if all(a in sub["vary"] or cell.get(a) == (sub.get("hold") or {}).get(a, v[0]) for a, v in study["grid"].items())]
    return min(runs, max(own)) if own else runs


def cell_key(cell):
    return ",".join(f"{axis}={fmt(value)}" for axis, value in cell.items())


def trial_seed(base, key, trial):
    digest = hashlib.sha256(f"{int(base)}|{key}|{int(trial)}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def load_simulation():
    import importlib.util

    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("simulate", HERE / "simulate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["simulate"] = module
    spec.loader.exec_module(module)
    return module


def run_cell_child(study, index, out_path):
    """One setting's trials, in a process of its own (as FI runs them)."""
    module = load_simulation()
    os.environ[KIND_ENV] = "scan"  # a row of the scan or the comparison grid, as FI tells the code
    entry = study["entry"]
    fn = getattr(module, entry)
    cell = study_cells(study)[index]
    key = cell_key(cell)
    inside = study.get("in_each_run") or {}
    levels = level_cells(inside)
    # FI's time cut off runs of this setting at the best design: the runs FI kept
    kept_runs = (study.get("runs_each") or {}).get(key)
    if isinstance(kept_runs, int) and kept_runs > 0:
        study = dict(study, runs_per_setting=min(int(study.get("runs_per_setting") or 1), kept_runs))
    runs = 1 if entry == "run_cell" else runs_each(study, cell)
    rows = []
    for trial in range(runs):
        seed = trial_seed(int(study.get("base_seed") or 0), "" if study.get("paired") else key, trial)
        try:
            given = dict(cell, **inside)  # every value each run compares inside it, as FI gives them
            value = fn(given) if entry == "run_cell" else fn(given, trial, seed)
            kept, why = read_returned(value, levels, entry)
            if kept is None:
                raise refusal_error(why)
            kept = only_counted(kept, study.get("subset_means") or {})
            rows.append({"trial": trial, "ok": True, "values": kept,
                         **({WHY_MISSING: missing_reasons(value, kept)} if missing_reasons(value, kept) else {})})
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            traceback.print_exc()
            rows.append({"trial": trial, "ok": False, "reason": f"{type(exc).__name__}: {exc}"[:300]})
    Path(out_path).write_text(json.dumps(rows), encoding="utf-8")


def study_cells(study):
    """The settings a run of the trials runs: the ones it lists (``cell_list``, as FI ran every setting again at the best
    design found), or every cell of its grid."""
    if isinstance(study.get("cell_list"), list):
        return [dict(c) for c in study["cell_list"]]
    return cells(study.get("grid") or {}, study.get("sub_studies"))


def run_trials(study):
    out = []
    levels = level_cells(study.get("in_each_run") or {})
    each = study.get("runs_each") or {}
    for index, cell in enumerate(study_cells(study)):
        planned = 1 if study["entry"] == "run_cell" else runs_each(study, cell)
        key = cell_key(cell)
        if each.get(key) == 0:  # FI's time cut off every run of this setting at the best design: none runs here either
            out.extend(summary_cells(cell, key, planned, [], levels))
            continue
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "rows.json"
            study_file = Path(tmp) / "study.json"
            study_file.write_text(json.dumps(study), encoding="utf-8")
            subprocess.call([sys.executable, str(HERE / "run.py"), "--cell", str(index), str(result), str(study_file)])
            rows = json.loads(result.read_text(encoding="utf-8")) if result.is_file() else []
        records = summary_cells(cell, key, planned, rows, levels)
        if rows and study["entry"] == "run_cell":  # no seed is given: an error the simulation returns is numerical
            records = [dict(r, no_random=True) for r in records]
        out.extend(records)
        ok = sum(1 for r in rows if r.get("ok"))
        print(f"[run] {key or 'the one setting'}: {ok} of {planned} ok", file=sys.stderr)
    return {"schema": "fi.trials/v1", "thresholds": study.get("thresholds") or {}, "cells": out}


def evaluate_child(spec_path, out_path):
    """One design of the search, in a process of its own (as FI runs it)."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    module = load_simulation()
    os.environ[KIND_ENV] = "search"  # a design of the search, as FI tells the code
    entry = spec["entry"]
    fn = getattr(module, entry)
    levels = levels_of(spec.get("levels"))  # as the harness reads its spec (FI's evaluation names none)
    rows = []
    for trial in spec["trials"]:
        try:
            value = fn(dict(spec["cell"])) if entry == "run_cell" else fn(dict(spec["cell"]), trial["trial"], trial["seed"])
            # Read as FI's trial harness reads it: None is a value that does not exist (NaN), the reasons under
            # why_missing are kept on the row, and a per-value result is read when the spec names its levels.
            kept, why = read_returned(value, levels, entry)
            if kept is None:
                raise refusal_error(why)
            reasons = missing_reasons(value, kept)
            rows.append({"trial": trial["trial"], "ok": True, "values": kept, **({WHY_MISSING: reasons} if reasons else {})})
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            traceback.print_exc()
            rows.append({"trial": trial["trial"], "ok": False, "reason": f"{type(exc).__name__}: {exc}"[:300]})
    Path(out_path).write_text(json.dumps(rows), encoding="utf-8")


def search(study):
    """The search for the best design, as FI ran it (fi_search.py is FI's own search, copied here): the coarse scan
    first when the plan has one, then every design in a process of its own, with the same seed."""
    sys.path.insert(0, str(HERE))
    import fi_search

    block = study["optimisation"]
    entry = study["entry"]
    base = int(study.get("base_seed") or 0)
    runs = 1 if entry == "run_cell" else int(study.get("runs_per_evaluation") or 1)

    scanned = {}

    def stamped(summary, rec, reads=None):
        return fi_search.design_from(summary, rec, block, study.get("results") or (), design_reads=reads)

    def scan(grid, block=block, pool=False):
        # The scan's parts and what every evaluation goes through, as FI ran them (a part is not kept by JSON).
        # The scan measures every alternative of a compared condition together: it runs once, and is read for the
        # alternative each search starts (``block``).
        key = json.dumps({k: list(v) for k, v in grid.items()}, sort_keys=True, default=str)
        rows_of = fi_search.scan_candidates if pool else fi_search.scan_rows
        if key in scanned:
            return rows_of(scanned[key], block, errors=study.get("keep") or ())
        summary = scanned[key] = run_trials({"entry": entry, "grid": dict(grid), "runs_per_setting": runs, "base_seed": base,
                              "paired": True, "thresholds": study.get("thresholds") or {},
                              "sub_studies": getattr(grid, "sub_studies", None) or block.get("sub_studies"),
                              "in_each_run": block.get("in_each_run") or {}})
        # Which design each row ran at, as FI writes it (fi_search.design_from).
        (WORK / "raw" / "trials.json").write_text(json.dumps(stamped(summary, None), indent=2), encoding="utf-8")
        os.environ["FI_TRIALS"] = "raw/trials.json"
        return rows_of(summary, block, errors=study.get("keep") or ())

    def evaluate(cell):
        trials = [{"trial": t, "seed": None if entry == "run_cell" else trial_seed(base, "", t)} for t in range(runs)]
        with tempfile.TemporaryDirectory() as tmp:
            spec, result = Path(tmp) / "spec.json", Path(tmp) / "rows.json"
            spec.write_text(json.dumps({"entry": entry, "cell": cell, "trials": trials}), encoding="utf-8")
            subprocess.call([sys.executable, str(HERE / "run.py"), "--evaluate", str(spec), str(result)])
            rows = json.loads(result.read_text(encoding="utf-8")) if result.is_file() else []
        if len(rows) != len(trials) or not all(r.get("ok") for r in rows):
            raise RuntimeError(next((r.get("reason") for r in rows if r.get("reason")),
                                    "the evaluation's process stopped before it reported"))
        names = set.intersection(*(set(r["values"]) for r in rows))
        # the objective's own error (``keep``) over the runs is the error of their mean, as FI's search takes it
        errors = set(study.get("keep") or ())
        return {name: (math.sqrt(sum(r["values"][name] ** 2 for r in rows)) / len(rows) if name in errors
                       else sum(r["values"][name] for r in rows) / len(rows)) for name in names}

    # A search FI stopped at its time limit is repeated to the same point, not further.
    outcome = fi_search.run_sync(block, evaluate, seed=base, method=study.get("method"), scan_step=scan,
                                 max_evaluations=study.get("max_evaluations"), rounds=study.get("rounds"),
                                 results=study.get("results"), most=study.get("searches_that_fit"),
                                 each=fi_search.each_of(block, study.get("search_too_small")), keep=study.get("keep"))
    record = fi_search.best_design(outcome, block, seed=base, check=study.get("check_settings"), entry=entry,
                                   exact=bool(study.get("exact")), errors=study.get("keep"))
    (WORK / "raw" / "optimisation_ledger.jsonl").write_bytes(
        ("\n".join(fi_search.ledger_lines(outcome, block)) + "\n").encode("utf-8"))
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "results" / "best_design.json").write_bytes((json.dumps(record, indent=1) + "\n").encode("utf-8"))
    os.environ["FI_OPTIMISATION"] = "raw/optimisation_ledger.jsonl"
    os.environ["FI_BEST_DESIGN"] = "results/best_design.json"
    print(f"[run] {record['says']}", file=sys.stderr)
    again = study.get("at_best")
    if isinstance(again, dict) and scanned:
        # Every setting of the scan run again at the best design found for its alternative, as FI did, with its seed. When
        # FI's check at finer settings reported another design than the search's pick (one the plan names, or another of
        # the search's best designs), FI ran them at that design: run.py, which runs no check, reads the check's own record
        # of it (``reported_check``), so its tables are the paper's.
        reported = study.get("reported_check")
        at = dict(record, check=dict(reported)) if isinstance(reported, dict) else record
        cell_list, _rows, why = fi_search.at_best_plan(next(iter(scanned.values())), at, block)
        reads = study.get("design_reads")
        if not why and again.get("as_scanned"):
            # FI's record showed the scan's runs read none of the design: FI ran the scan's own settings again, with no
            # design swapped in and no revert (fi_search.design_ignored).
            cell_list, _rows, why = fi_search.at_best_plan(next(iter(scanned.values())), record, block, as_scanned=True)
        if not why:
            each = again.get("runs_each") if isinstance(again.get("runs_each"), dict) else {}
            summary = run_trials({"entry": entry, "cell_list": cell_list, "runs_per_setting": int(again["runs"]),
                                  "base_seed": int(again["seed"]), "paired": True,
                                  "thresholds": study.get("thresholds") or {},
                                  "in_each_run": block.get("in_each_run") or {}, "runs_each": each})
            # A setting FI's time cut off before any of its runs there finished keeps the scan's rows, as FI did; so does one
            # where the best design measured worse than the start, not at an alternative whose rows read none of the design.
            summary, _rows, _ = fi_search.start_where_none_ran(summary, next(iter(scanned.values())), _rows, block,
                                                               [k for k, n in each.items() if n == 0])
            if not again.get("as_scanned"):
                summary, _rows, _ = fi_search.keep_start_where_worse(summary, next(iter(scanned.values())), _rows, block,
                                                                     skip=fi_search.unread_alternatives(reads))
            summary = stamped(summary, {"done": True, "rows": _rows}, reads)
            (WORK / "raw" / "trials.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            told = dict(again, done=True, rows=_rows, **({"design_reads": reads} if isinstance(reads, dict) else {}))
            print(f"[run] {fi_search.at_best_says(told)}", file=sys.stderr)
    elif scanned and (WORK / "raw" / "trials.json").is_file():
        # FI did not run the settings again at the best design: its rows stay at the starting design, for FI's reason.
        summary = json.loads((WORK / "raw" / "trials.json").read_text(encoding="utf-8"))
        summary = stamped(summary, {"done": False, "why": study.get("at_best_why") or ""}, study.get("design_reads"))
        (WORK / "raw" / "trials.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not any(r["status"] == "ok" for r in outcome["rows"]):
        sys.exit("[run] no design produced a result: see the errors above")


def write_extremes(study):
    """FI's value of each result the plan declares largest or smallest, from the trials just written, beside them (as FI
    did: fi_extremes.py is FI's own code); the analysis reads it through FI_EXTREMES."""
    plan = study.get("extremes_plan")
    trials = WORK / "raw" / "trials.json"
    if not plan or not trials.is_file() or not (HERE / "fi_extremes.py").is_file():
        return
    sys.path.insert(0, str(HERE))
    import fi_extremes

    if fi_extremes.write(trials, plan) is not None:
        os.environ["FI_EXTREMES"] = "raw/" + fi_extremes.FILE_NAME


def stage_inputs():
    """The quest's own data/ and example inputs, for a script that reads them by their relative path."""
    if QUEST is None:
        return
    data = QUEST / "data"
    if data.is_dir() and not (WORK / "data").exists():
        size = sum(f.stat().st_size for f in data.rglob("*") if f.is_file())
        if size <= 200 * 1024 * 1024:
            shutil.copytree(data, WORK / "data")
        else:
            print("[run] data/ is over 200 MB: not copied; copy what the study reads into run_output/data/",
                  file=sys.stderr)
    examples = QUEST / "inputs" / "examples"
    if examples.is_dir():
        os.environ.setdefault("FI_INPUT_DIR", str(examples))


def main():
    if sys.argv[1:2] == ["--cell"]:
        study_path = Path(sys.argv[4]) if len(sys.argv) > 4 else HERE / "study.json"
        study = json.loads(study_path.read_text(encoding="utf-8"))
        os.environ["FI_THRESHOLDS"] = json.dumps(study.get("thresholds") or {})
        run_cell_child(study, int(sys.argv[2]), sys.argv[3])
        return
    if sys.argv[1:2] == ["--evaluate"]:
        study = json.loads((HERE / "study.json").read_text(encoding="utf-8"))
        os.environ["FI_THRESHOLDS"] = json.dumps(study.get("thresholds") or {})
        evaluate_child(sys.argv[2], sys.argv[3])
        return
    (WORK / "raw").mkdir(parents=True, exist_ok=True)
    os.chdir(WORK)
    os.environ.setdefault("FI_REPLICATE_SEED", "0")
    os.environ.setdefault("FI_REPLICATE_INDEX", "0")
    os.environ["FI_RAW_DIR"] = "raw"
    stage_inputs()
    study_path = HERE / "study.json"
    simulate = HERE / "simulate.py"
    study = json.loads(study_path.read_text(encoding="utf-8")) if study_path.is_file() else {}
    if study.get("simulate") is False:
        pass  # this study's analysis does not use a simulation script
    elif study.get("optimisation") and study.get("entry") and simulate.is_file():
        os.environ["FI_THRESHOLDS"] = json.dumps(study.get("thresholds") or {})
        search(study)
        os.environ.pop("FI_THRESHOLDS")
    elif study.get("entry") and simulate.is_file():
        os.environ["FI_THRESHOLDS"] = json.dumps(study.get("thresholds") or {})
        summary = run_trials(study)
        if summary["cells"] and not any(c["ok"] for c in summary["cells"]):
            sys.exit("[run] no setting produced a result: see the errors above")
        (WORK / "raw" / "trials.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.environ.pop("FI_THRESHOLDS")
        os.environ["FI_TRIALS"] = "raw/trials.json"
    elif simulate.is_file():
        code = subprocess.call([sys.executable, str(simulate)])
        if code:
            sys.exit(code)
    write_extremes(study)
    sys.exit(subprocess.call([sys.executable, str(HERE / "experiment.py")]))


if __name__ == "__main__":
    main()
'''
# The text of core/in_run.py goes where the marker is: run.py reads what a run returned as FI does.
RUN_SOURCE = RUN_SOURCE.replace(
    "# @IN_RUN@ (the text of core/in_run.py: what a run returned, read as FI reads it)\n",
    (Path(__file__).with_name("in_run.py")).read_text(encoding="utf-8"), 1).replace(
    "# @ONLY_COUNTED@ (core/metric_spec.py: the runs a mean over some of them is over)\n",
    inspect.getsource(_metric_spec.only_counted), 1)


def run_source(code_dir: Path | str | None = None) -> str:
    """The text of ``run.py``. For a simulation whose ``simulate.py`` has FI's frame (core/skeleton.py) it also carries the
    frame's runtime (``fi_frame.py``): ``run.py`` writes it beside ``simulate.py`` when a copy of ``code/`` has lost it, and tells
    the simulation which seeds its setting has, as FI's harness does. Any other simulation gets ``RUN_SOURCE`` as it is."""
    from . import skeleton as _skeleton

    try:
        framed = code_dir is not None and _skeleton.has_frame((Path(code_dir) / _split_run.SIMULATE_NAME).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        framed = False
    if not framed:
        return RUN_SOURCE
    text = RUN_SOURCE
    for old, new in _FRAMED_EDITS + (_ANALYSIS_EDITS if _fis_analysis(code_dir) else ()):
        if text.count(old) != 1:
            # The template moved on and this edit did not: a run.py without the frame's runtime would fail at the first trial,
            # so this is a fault of FI's (a test of the framed run.py fails), never a silent fall back.
            raise RuntimeError("FI's run.py template changed and its edit for a framed simulation no longer applies: "
                               + old.strip().splitlines()[0][:80])
        text = text.replace(old, new)
    if _fis_analysis(code_dir):
        text = text.replace("@FI_ANALYSIS_FILES@", repr(_analysis_files()), 1)
    return text.replace("@FI_FRAME_RUNTIME@", repr(_quest_runtime(code_dir)), 1)


def _fis_analysis(code_dir: Path | str | None) -> bool:
    """Whether the analysis of the code folder ``code_dir`` is the one FI writes (core/analysis_frame.py)."""
    from . import analysis_frame as _analysis

    return code_dir is not None and _analysis.is_fis_file(Path(code_dir) / _analysis.EXPERIMENT_FILE)


def _analysis_files() -> list[str]:
    """The names, in the code folder, of the analysis FI writes: what ``run.py`` needs beside ``experiment.py`` to run it."""
    from . import analysis_frame as _analysis

    tops = {rel.split("/", 1)[0] for rel in _analysis.carried_files()}
    return sorted({_analysis.EXPERIMENT_FILE, _analysis.DERIVE_FILE, "fi_table.py", "fi_figure_calls.py", *tops})


def _quest_runtime(code_dir: Path | str) -> str:
    """The frame runtime the quest has (its own ``fi_frame.py`` when that is FI's), else the current one. A quest made by an older
    FI keeps its runtime (:func:`core.skeleton.ensure_runtime`), and ``run.py`` is part of what the trials' cache key hashes, so
    it must carry that text, not today's: a newer FI would otherwise run the trials of an unchanged quest again."""
    from . import skeleton as _skeleton

    try:
        have = (Path(code_dir) / _skeleton.RUNTIME_FILE).read_text(encoding="utf-8").lstrip("\ufeff")
    except (OSError, UnicodeDecodeError):
        return _skeleton.RUNTIME
    return have if have.startswith(_skeleton.RUNTIME_HEAD) else _skeleton.RUNTIME


#: What a ``run.py`` adds when FI wrote the analysis (core/analysis_frame.py). FI's ``experiment.py`` reads the record of the trials
#: in the folder its code folder is in and writes its results and figures there, so ``run.py`` runs it from a copy of this folder
#: inside its own work folder: the analysis reads this run's record, through the same ``fi_table.py`` FI's own run uses, and the
#: quest's results stay as FI wrote them. The files are not carried inside ``run.py``: it is part of what the trials' cache key
#: hashes, and FI's analysis files are not, so a newer FI's analysis never runs the trials of an unchanged quest again.
_ANALYSIS_EDITS = (
    ("""    sys.exit(subprocess.call([sys.executable, str(HERE / "experiment.py")]))
""", """    # FI wrote this study's analysis: it runs from a copy of this folder in WORK, so it reads this run's record of the trials
    # and writes its results and figures in WORK.
    missing = [name for name in FI_ANALYSIS_FILES if not (HERE / name).exists()]
    if missing:
        sys.exit("[run] FI's analysis needs " + ", ".join(missing) + " beside run.py; copy the whole code folder")
    copy = WORK / "code"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("output", "__pycache__", ".*"))
    sys.exit(subprocess.call([sys.executable, str(copy / "experiment.py")]))
"""),
    ("""def load_simulation():
""", """FI_ANALYSIS_FILES = @FI_ANALYSIS_FILES@  # the analysis FI wrote (experiment.py and the files it uses)


def load_simulation():
"""),
)


#: What a ``run.py`` for a framed simulation adds: the runtime's text, written beside ``simulate.py`` when it is missing, and the
#: seeds of the setting (a file, named by ``FI_TRIAL_SEEDS_FILE``, as the harness reads them) in the process that runs its trials.
_FRAMED_EDITS = (
    ("""def load_simulation():
    import importlib.util

    sys.path.insert(0, str(HERE))
""", """FI_FRAME_RUNTIME = @FI_FRAME_RUNTIME@  # FI's frame of simulate.py (fi_frame.py), for a copy of this folder that lost it


def load_simulation():
    import importlib.util

    if not (HERE / "fi_frame.py").is_file():
        (HERE / "fi_frame.py").write_text(FI_FRAME_RUNTIME, encoding="utf-8")
    sys.path.insert(0, str(HERE))
"""),
    ("""    runs = 1 if entry == "run_cell" else runs_each(study, cell)
    rows = []
    for trial in range(runs):
        seed = trial_seed(int(study.get("base_seed") or 0), "" if study.get("paired") else key, trial)
""", """    runs = 1 if entry == "run_cell" else runs_each(study, cell)
    rows = []
    seeds_file = Path(out_path).with_name("trial_seeds.json")  # beside the rows, in the setting's own temporary folder
    seeds_file.write_text(json.dumps([[t, None if entry == "run_cell" else trial_seed(
        int(study.get("base_seed") or 0), "" if study.get("paired") else key, t)] for t in range(runs)]), encoding="utf-8")
    os.environ["FI_TRIAL_SEEDS_FILE"] = str(seeds_file)
    for trial in range(runs):
        seed = trial_seed(int(study.get("base_seed") or 0), "" if study.get("paired") else key, trial)
"""),
    ("""    levels = levels_of(spec.get("levels"))  # as the harness reads its spec (FI's evaluation names none)
    rows = []
""", """    levels = levels_of(spec.get("levels"))  # as the harness reads its spec (FI's evaluation names none)
    rows = []
    seeds_file = Path(out_path).with_name("trial_seeds.json")
    seeds_file.write_text(json.dumps([[t["trial"], t.get("seed")] for t in spec["trials"]]), encoding="utf-8")
    os.environ["FI_TRIAL_SEEDS_FILE"] = str(seeds_file)
"""),
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def written_by_fi(quest_root: Path, name: str) -> bool:
    """Whether ``code/<name>`` is the file FI last wrote there (:data:`RECORD`), line endings aside. It says so of a file
    an earlier version of FI wrote too, which FI's text of today does not match."""
    kept = _read_record(Path(quest_root)).get(name)
    try:
        text = (Path(quest_root) / "code" / name).read_bytes().decode("utf-8")
        return bool(kept) and kept in (_sha(text), _sha(text.replace("\r\n", "\n")))
    except (OSError, UnicodeDecodeError):
        return False


def _read_record(quest_root: Path) -> dict[str, str]:
    try:
        data = json.loads((quest_root / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _installed(quest_root: Path) -> list[str] | None:
    try:
        data = json.loads((quest_root / INSTALLED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return [str(d).strip() for d in data if str(d).strip()] if isinstance(data, list) else None


def record_installed(quest_root: Path, deps: list[str]) -> None:
    """Remember the packages FI really installed into the quest's environment (best effort)."""
    try:
        path = Path(quest_root) / INSTALLED
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sorted({d.strip() for d in deps if d and d.strip()}), indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def fi_module_names() -> frozenset[str]:
    """The import names of the modules FI itself writes beside a study's code (the frame's runtime, its reader of the record, its
    drawing calls, its figure module, its formula calculator, its search). They come from the file names FI writes them under,
    so a module FI adds to that list is never taken for a package to install: a copy of ``code/`` that lacks one (a study whose
    analysis is the model's own never gets the reader of the record) imports it only where it is used, and it is not on PyPI."""
    from . import skeleton as _skeleton
    from . import analysis_frame as _analysis

    files = (_skeleton.RUNTIME_FILE, _skeleton.TABLE_FILE, _skeleton.FIGURE_CALLS_FILE, SEARCH, EXTREMES,
             f"{_analysis.FIGURES_MODULE}.py")
    return frozenset({Path(f).stem for f in files} | {_analysis.CORE_DIR})


def requirements_for(code_dir: Path, deps: list[str], *, installed: bool = False) -> list[str]:
    """What the scripts need: ``deps`` (the list FI actually installed, when ``installed``) plus each package the
    scripts import (outside an optional ``try/except ImportError``) that the list lacks. A quest environment can see
    packages it never installed (the ones already on the machine), so the imports are checked either way."""
    deps_mod = _experiment_deps
    lines = [d.strip() for d in deps if d and d.strip()]
    local = deps_mod.local_module_names(code_dir)
    have = {deps_mod.normalize(deps_mod.requirement_name(d) or d) for d in lines}
    # The modules the listed packages already provide (opencv-python-headless is cv2: no second cv2 package).
    provided = {m for d in lines for m in (deps_mod.import_names(d) or [])}
    scripts = deps_mod.code_sources(code_dir)  # every script, sub-folders too, except run.py
    full: set[str] = set()
    for script in scripts:
        full |= deps_mod.imported_modules(script, optional=False) or set()
    # A well-known module under a shared namespace (google.protobuf is protobuf) before the namespace is dropped.
    wanted = [m for m in sorted(deps_mod.IMPORT_TO_PIP) if "." in m and any(n == m or n.startswith(m + ".") for n in full)]
    wanted += sorted(deps_mod.third_party_of(scripts, local, optional=False) - deps_mod.NOT_A_PACKAGE - fi_module_names())
    for name in wanted:
        pip = deps_mod.pip_name(name) or name
        if name in provided or deps_mod.normalize(pip) in have or deps_mod.normalize(name) in have:
            continue
        lines.append(pip)
        have.add(deps_mod.normalize(pip))
    return lines


def simulation_left_out(code_dir: Path, split: bool) -> bool:
    """A ``simulate.py`` is there but this quest's two-script split is off: FI does not run it, so ``run.py`` must not."""
    return not split and (code_dir / _split_run.SIMULATE_NAME).is_file()


def extremes_plan(protocol: dict[str, Any] | None) -> dict[str, Any] | None:
    """What ``run.py`` needs to write FI's value of each result the plan declares largest or smallest
    (:func:`core.extremes.compute` reads no more of the plan): those metrics, the grid and what each run compares, and of a
    search its grid, what each evaluation compares and its design variables. ``None`` when the plan declares none."""
    from . import extremes as _extremes

    if not isinstance(protocol, dict) or not _extremes.declared(protocol):
        return None
    out: dict[str, Any] = {"metrics": [m for m in protocol.get("metrics") or [] if isinstance(m, dict)
                                       and str(m.get("id") or "").strip() in _extremes.declared_ids(protocol)]}
    for key in ("grid", "in_each_run"):
        if isinstance(protocol.get(key), dict):
            out[key] = protocol[key]
    block = protocol.get("optimisation")
    if isinstance(block, dict):
        out["optimisation"] = {k: block[k] for k in ("grid", "in_each_run", "design_variables") if k in block}
    return out


def study_of(code_dir: Path, protocol: dict[str, Any] | None, *, split: bool = True,
             design: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """:func:`_study_of`, with the part of the plan ``run.py`` needs for FI's value of a declared largest or smallest
    (:func:`extremes_plan`) when the plan has one."""
    study = _study_of(code_dir, protocol, split=split, design=design)
    plan = extremes_plan(protocol) if study is not None else None
    return {**study, "extremes_plan": plan} if plan and study is not None else study


def _study_of(code_dir: Path, protocol: dict[str, Any] | None, *, split: bool = True,
              design: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The settings ``run.py`` needs to run FI's trial contract, or None when the simulation is not on that contract
    (or the two-script split is off, so FI itself does not run the simulation)."""
    simulate = code_dir / _split_run.SIMULATE_NAME
    if not split or not simulate.is_file():
        return None
    entries = _trial_runner.entries(simulate)
    entry = _trial_runner.study_entry(entries)
    if not entry:
        return None
    protocol = protocol or {}
    thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else {}
    block = protocol.get("optimisation")
    if isinstance(block, dict):
        # A search for the best design: run.py repeats FI's search (fi_search.py beside it is FI's own search code).
        from . import optimisation_plan as _optimisation_plan

        # The block as FI's search reads it (through the plan's own check), so run.py searches the same way.
        block = _optimisation_plan.normalize(block)[0] or block
        settings = block.get("numerical_settings") if isinstance(block.get("numerical_settings"), dict) else {}
        # The seed FI's search used, and where the time limit stopped it, from FI's own record of it.
        try:
            done = json.loads((code_dir.parent / "results" / "best_design.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            done = {}
        done = done if isinstance(done, dict) else {}
        evaluations = done.get("evaluations") if isinstance(done.get("evaluations"), dict) else {}
        study = {
            "entry": entry,
            "optimisation": block,
            "method": _optimisation_plan.effective_method(block)[0],
            "runs_per_evaluation": int(block.get("runs_per_evaluation") or 1),
            "base_seed": int(done["seed"]) if isinstance(done.get("seed"), int) else 0,
            "thresholds": thresholds,
            "check_settings": {str(n): _optimisation_plan.check_levels(s if isinstance(s, dict) else {"search": s})[0]
                               for n, s in settings.items()},
        }
        # The results FI's search compares (a design or an alternative that changes none of them), so run.py stops
        # and skips the same way.
        from . import optimise as _optimise

        study["results"] = _optimise.watched_results(protocol, design)
        # What FI's search keeps beside them in every row (the objective's own error), and whether the plan declares the
        # objective exact: run.py's record then says its picks as FI's does.
        study["keep"] = _search.error_names(protocol)
        if _search.objective_exact(protocol):
            study["exact"] = True
        if evaluations.get("stopped_because") == "time" and isinstance(evaluations.get("search"), int):
            study["max_evaluations"] = evaluations["search"]
        # The searches FI's time fitted, when it compared more alternatives than that: run.py searches the same ones.
        # Every setting run again at the best design found (core/optimise.py ``run_at_best``): run.py does the same,
        # with the same seed and runs, when FI's record says it was done.
        try:
            again = json.loads((code_dir.parent / _search.AT_BEST_RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            again = None
        # FI's record of which design variables the runs read: run.py stamps its rows from it as FI did, and skips the
        # same reverts (core/optimise_search.py ``design_ignored``, ``unread_alternatives``).
        # With no record of the pass, FI's record of what the code read is the search's own (``design_reads`` of its
        # ``run.json``), as FI stamps its rows from it (core/optimise.py ``stamp_stored``).
        reads = again.get("design_reads") if isinstance(again, dict) else None
        if not isinstance(again, dict):
            try:
                reads = json.loads((code_dir.parent / _optimise.RECORD).read_text(encoding="utf-8")).get("design_reads")
            except (OSError, ValueError, AttributeError):
                reads = None
        if isinstance(reads, dict):
            study["design_reads"] = reads
        if isinstance(again, dict) and again.get("done"):
            study["at_best"] = {"seed": int(again["seed"]), "runs": int(again["runs"])}
            # A pass FI's time cut short: the runs it kept at each setting, so run.py repeats it as FI kept it.
            each = again.get("runs_each") if isinstance(again.get("runs_each"), dict) else {}
            if any(isinstance(n, int) and n < int(again["runs"]) for n in each.values()):
                study["at_best"]["runs_each"] = {str(k): int(n) for k, n in each.items() if isinstance(n, int)}
            # The design FI's check reported when it is not the search's pick: FI ran the settings again at it. The
            # check's own record of it, as FI reads it (core/optimise_search.py ``reported_design``).
            checked = done.get("check") if isinstance(done.get("check"), dict) else {}
            if _search.reported_design(checked) != (None, None):
                study["reported_check"] = {k: checked[k] for k in ("design", "reference", "replaces_search_best")
                                           if k in checked}
        elif isinstance(again, dict) and again.get("why"):
            study["at_best_why"] = str(again["why"])  # why the rows stay at the starting design (their design_from)
        if isinstance(again, dict) and again.get("done") and again.get("as_scanned"):
            study["at_best"]["as_scanned"] = True  # FI ran the scan's own settings again, no design swapped in
        compared = done.get("compared") if isinstance(done.get("compared"), dict) else {}
        if isinstance(compared.get("searches_that_fit"), int):
            study["searches_that_fit"] = compared["searches_that_fit"]
        if isinstance(done.get("search_too_small"), dict):
            study["search_too_small"] = dict(done["search_too_small"])
        # The rounds the search was continued with (a person's, core/optimise_refine.py, or FI's own while it was still
        # improving, core/optimise.py): run.py continues it the same.
        rounds = _optimise.read_rounds(code_dir.parent, block)
        if rounds:
            study["rounds"] = [{k: r[k] for k in ("added", "target", "search_target", "auto") if k in r} for r in rounds]
        return study
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    sub_studies = getattr(_search.study_grid(protocol), "sub_studies", None)
    metrics = protocol.get("metrics") or []
    inside = protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else {}
    return {
        "entry": entry,
        "grid": grid,
        **({"sub_studies": sub_studies} if sub_studies else {}),
        **({"in_each_run": inside} if inside else {}),
        **({"subset_means": subset} if (subset := _metric_spec.subset_means(protocol)) else {}),
        "runs_per_setting": int(protocol.get("runs_per_setting") or 1),
        "base_seed": 0,
        "paired": _mc_error.paired(protocol, code_dir.parent),
        "thresholds": protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else {},
    }


def study_differences(code_dir: Path, protocol: dict[str, Any] | None, *, split: bool = True,
                      design: dict[str, Any] | None = None) -> list[str]:
    """One plain sentence per setting of ``code/study.json`` (what ``run.py`` runs) that is not what the protocol says: the
    runs per setting and each setting to vary. The protocol is the source of truth. Nothing when there is no
    ``study.json``, the study is a search for the best design, or the protocol says nothing about the setting (a protocol
    without a run count leaves ``study.json`` its own)."""
    path = Path(code_dir) / STUDY
    wanted = study_of(Path(code_dir), protocol, split=split, design=design)
    try:
        have = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(have, dict) or not isinstance(wanted, dict) or "optimisation" in wanted:
        return []
    protocol = protocol if isinstance(protocol, dict) else {}
    found: list[str] = []
    runs = protocol.get("runs_per_setting")
    if isinstance(runs, (int, float)) and not isinstance(runs, bool) and have.get("runs_per_setting") != wanted.get("runs_per_setting"):
        found.append(f"it runs {have.get('runs_per_setting')} per setting, the protocol says {wanted.get('runs_per_setting')}")
    grid = wanted.get("grid") if isinstance(wanted.get("grid"), dict) else {}
    have_grid = have.get("grid") if isinstance(have.get("grid"), dict) else {}
    if not grid:
        return found  # the protocol names no setting to vary: nothing to compare the file's with
    for name, values in grid.items():
        if have_grid.get(name) != values:
            found.append(f"it varies `{name}` over {have_grid.get(name)}, the protocol says {values}")
    for name in have_grid:
        if name not in grid:
            found.append(f"it varies `{name}`, which the protocol does not")
    if (wanted.get("sub_studies") or None) != (have.get("sub_studies") or None):
        found.append("it divides the settings into sub-studies differently from the protocol")
    inside, have_inside = wanted.get("in_each_run") or {}, have.get("in_each_run") or {}
    for name, values in inside.items():
        if have_inside.get(name) != values:
            found.append(f"each run compares `{name}` over {have_inside.get(name)}, the protocol says {values}")
    for name in have_inside:
        if name not in inside:
            found.append(f"each run compares `{name}`, which the protocol does not")
    return found


def _readme(code_dir: Path, *, title: str, question: str, study: dict[str, Any] | None, split: bool = True,
            layout: list[str] | None = None) -> str:
    two = (code_dir / _split_run.SIMULATE_NAME).is_file() and split
    lines = [f"# {title or 'Study code'}", ""]
    if question:
        lines += [question.strip(), ""]
    lines += ["## Run it", "", "```", "pip install -r requirements.txt", "python run.py", "```", ""]
    lines += [
        "`run.py` works in its own folder (`run_output/` next to this one inside a Frontier Insight quest, `output/` "
        "here if you copied this folder elsewhere), so the quest's own results are never touched. "
        "The raw results, the figures and the numbers land there.", "",
    ]
    if two and study and study.get("optimisation"):
        block = study["optimisation"]
        budget = block.get("evaluation_budget") or {}
        scan = " It first runs the coarse scan the plan names, then" if block.get("grid") else " It"
        lines += [
            f"This study searches for the best design.{scan} searches the way Frontier Insight did ({study['method']}, "
            f"at most {budget.get('starts', '?')} starting points x {budget.get('per_start', '?')} evaluations, seed {study.get('base_seed', 0)}), "
            "calling the simulation once per design, each in a process of its own; then it runs the analysis. The "
            "record of every evaluation goes to `raw/optimisation_ledger.jsonl` and the best design to "
            "`results/best_design.json` in the output folder.", "",
        ]
    elif two:
        lines += ["It runs the simulation, then the analysis.", ""]
        if study:
            settings = _search.grid_size(_search.study_grid({"grid": study["grid"], "sub_studies": study.get("sub_studies")}))
            runs = 1 if study["entry"] == "run_cell" else _search.runs_words(study) or study["runs_per_setting"]
            lines += [
                f"It runs {settings} setting(s) x {runs} run(s) each, once (seed 0). "
                "Frontier Insight repeats the study with more seeds, so the numbers in its paper can differ from "
                "a single `run.py`.", "",
            ]
    else:
        lines += ["It runs `experiment.py`.", ""]
    lines += ["## Files", ""]
    if two:
        lines += ["- `simulate.py`: what one run of the study does (the simulation itself).",
                  "- `experiment.py`: reads the simulation's results, computes the numbers and draws the figures."]
        lines += list(layout or [])
    else:
        lines += ["- `experiment.py`: the study: it runs, computes the numbers and draws the figures."]
    if study and study.get("optimisation"):
        lines += ["- `fi_search.py`: the search for the best design (Frontier Insight's own, standard library only; a "
                  "scipy or Optuna method runs only when that package is installed)."]
    lines += ["- `run.py`: the one command that runs it all.",
              "- `requirements.txt`: the packages it needs, with the versions FI used.",
              "- `CHANGELOG.md`: what changed each time the code was changed, why, and whether the results changed."]
    if study or not two and (code_dir / _split_run.SIMULATE_NAME).is_file():
        lines += ["- `study.json`: the settings `run.py` uses (from the plan's frozen protocol)."]
    lines += ["", "## Changes and older versions", "",
              "Every change to this folder is one commit in its own git history (`git log`). To go back to an "
              "earlier version of a file: `git checkout <id> -- <file>`.", "",
              "Frontier Insight keeps `README.md`, `requirements.txt`, `run.py` and `study.json` up to date"
              + (" (and `METHODS.md` and `tests/test_oracles.py`)" if layout else "") + ". "
              "If you edit one of them, it asks before replacing it (an unattended run keeps your version and says "
              "so); to get its version back, delete yours.", ""]
    return "\n".join(lines)


def _json_file(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _write_json(path: Path, data: dict[str, str], log: Any = None) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if data:
            path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        elif path.exists():
            path.unlink()
        return True
    except OSError as exc:
        if log is not None:
            log.warning("[code] could not write %s (%s): your edits to code/ may not be recognised next time", path.name, exc)
        return False


CONFLICTS = Path(".fi") / "code_project_conflicts.json"
ASKED = Path(".fi") / "code_project_asked.json"


def unasked_conflicts(quest_root: Path) -> list[str]:
    """Files a person edited that FI would now change and has not yet asked about."""
    wanted = _json_file(Path(quest_root) / CONFLICTS)
    asked = _json_file(Path(quest_root) / ASKED)
    return sorted(name for name, sha in wanted.items() if asked.get(name) != sha)


def mark_asked(quest_root: Path, names: list[str]) -> None:
    wanted = _json_file(Path(quest_root) / CONFLICTS)
    asked = _json_file(Path(quest_root) / ASKED)
    for name in names:
        if name in wanted:
            asked[name] = wanted[name]
    if not _write_json(Path(quest_root) / ASKED, asked):
        raise OSError("could not record which files were asked about")


def refresh(quest_root: Path, *, deps: list[str] | None = None, protocol: dict[str, Any] | None = None,
            title: str = "", question: str = "", split: bool = True, log: Any = None,
            extra_files: dict[str, str] | None = None, readme_files: list[str] | None = None,
            design: dict[str, Any] | None = None) -> list[str]:
    """Write or update the project files in ``code/``; return the names written. Best effort: a quest never stops
    for these files. A file a person edited is not replaced; it is listed for :func:`unasked_conflicts`.
    ``extra_files`` (``{path in code/: text}``) and ``readme_files`` (README lines for them) are the research-tool
    layout's own files (``core/code_layout.py``), kept the same way."""
    quest_root = Path(quest_root)
    code_dir = quest_root / "code"
    if not (code_dir / "experiment.py").is_file():
        return []
    study = study_of(code_dir, protocol, split=split, design=design)
    installed = _installed(quest_root)
    wanted = {
        README: _readme(code_dir, title=title, question=question, study=study, split=split, layout=readme_files),
        REQUIREMENTS: "\n".join(
            requirements_for(code_dir, installed if installed is not None else list(deps or []),
                             installed=installed is not None)) + "\n",
        RUN: run_source(code_dir),
    }
    wanted.update(extra_files or {})
    if study:
        wanted[STUDY] = json.dumps(study, indent=2) + "\n"
    elif simulation_left_out(code_dir, split):
        wanted[STUDY] = json.dumps({"simulate": False}, indent=2) + "\n"
    if study and study.get("optimisation"):
        from . import optimise_search as _optimise_search

        wanted[SEARCH] = Path(_optimise_search.__file__).read_text(encoding="utf-8")
    if study and study.get("extremes_plan"):
        from . import extremes as _extremes

        wanted[EXTREMES] = _extremes.helper_text()
    record = _read_record(quest_root)
    written: list[str] = []
    conflicts: dict[str, str] = {}
    for name, text in wanted.items():
        path = code_dir / name
        try:
            if path.is_file():
                current = path.read_bytes().decode("utf-8")
                plain = current.replace("\r\n", "\n")  # a checkout that turned line endings into CRLF is not an edit
                if plain == text:
                    record[name] = _sha(current)
                    continue
                if record.get(name) not in (_sha(current), _sha(plain)):
                    conflicts[name] = _sha(text)  # edited by a person, or not written by FI: left as it is
                    continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
            record[name] = _sha(text)
            written.append(name)
        except (OSError, UnicodeDecodeError) as exc:
            if log is not None:
                log.warning("[code] could not write code/%s: %s", name, exc)
    for name in (STUDY, SEARCH, EXTREMES):
        stale = code_dir / name
        try:
            if name not in wanted and stale.is_file() and record.get(name) == _sha(stale.read_bytes().decode("utf-8")):
                stale.unlink()  # the simulation left the trial contract (or the search): run.py must not use an old one
                record.pop(name, None)
                written.append(name)
        except (OSError, UnicodeDecodeError):
            pass
    _write_json(quest_root / RECORD, record, log)
    _write_json(quest_root / CONFLICTS, conflicts, log)
    if written and log is not None:
        log.info("[code] code/ is a project you can run on its own: updated %s", ", ".join(written))
    return written


def pin(python: Path | str, deps: list[str]) -> list[str]:
    """``deps`` with each package's exact installed version (``numpy==1.26.4``), read from the environment
    ``python`` belongs to. A requirement that cannot be resolved there (a URL, a name not installed) is kept as given."""
    import subprocess

    names = {}
    for dep in deps:
        name = _experiment_deps.requirement_name(dep) or ""
        if name and ";" not in dep and "@" not in dep:
            names[dep] = name
    if not names:
        return list(deps)
    script = (
        "import json,sys\nfrom importlib import metadata\nout={}\nfor n in json.loads(sys.argv[1]):\n"
        "    try:\n        out[n]=metadata.version(n)\n    except Exception:\n        pass\nprint(json.dumps(out))\n"
    )
    try:
        done = _proc_tree.run_quietly([str(python), "-c", script, json.dumps(sorted(set(names.values())))],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                              env=scrub_secrets())
        versions = json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else {}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return list(deps)
    return [f"{names[d]}=={versions[names[d]]}" if d in names and names[d] in versions else d for d in deps]


def _git(code_dir: Path, *args: str, stdin: str | bytes | None = None, env_extra: dict[str, str] | None = None,
         raw: bool = False) -> Any:
    import subprocess

    import os

    # No hook and no file-system monitor runs at FI's own commits, and no system or personal git config is read:
    # code/ is written by the experiment's code, which could otherwise plant one. The null device, named absolutely, is
    # never a folder of hooks.
    null = "\\\\.\\nul" if os.name == "nt" else os.devnull
    # And git never looks above code/ for a repository: with code/.git gone or broken, a commit must fail, never land in
    # a repository that happens to hold the quest folder (with whatever that repository has uncommitted).
    env = {**scrub_secrets(), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_CEILING_DIRECTORIES": str(Path(code_dir).resolve().parent), **(env_extra or {})}
    return _proc_tree.run_quietly(
        ["git", "-c", "user.name=Frontier Insight", "-c", "user.email=fi@localhost", "-c", "commit.gpgsign=false",
         "-c", "core.autocrlf=false", "-c", f"core.hooksPath={null}", "-c", "core.fsmonitor=false",
         "-c", f"safe.directory={code_dir.as_posix()}", *args],
        cwd=code_dir, capture_output=True, timeout=60, env=env, input=stdin,
        **({} if raw else {"text": True, "encoding": "utf-8", "errors": "replace"}),
    )


def record_change(quest_root: Path, note: str, *, category: str = "changed", results: str | None = None,
                  undo_pending: str | None = None, why: list[str] | None = None, log: Any = None) -> bool:
    """One commit in ``code/``'s own git history, and one entry in ``code/CHANGELOG.md``, when the folder changed since
    the last one (your own edits included). Returns whether it made a commit (a change to CHANGELOG.md alone is
    committed with no entry about itself). Best effort; without git it says so.

    ``category`` is the kind of change (:data:`core.changelog.CATEGORIES`), decided by the step that made it; a change
    to ``README.md`` alone is always ``tidied``. ``results`` is the entry's "Did the results change" line when it is
    known now (:mod:`core.changelog`); without it the line says "not measured yet" until :func:`fill_pending`.
    ``undo_pending``: this change puts back a version that ran before, so every earlier entry still waiting for its run
    says it was not measured, and why. ``why``: the lines :func:`core.changelog.detail` makes (the step, the fault, the
    functions changed, the repair's summary); they are the body of the commit message and sit in the entry."""
    import shutil
    import subprocess
    import time

    from . import changelog as _changelog

    code_dir = Path(quest_root) / "code"
    if not code_dir.is_dir():
        return False
    if shutil.which("git") is None:
        if log is not None:
            log.warning("[code] git was not found: code/ has no change history this time")
        return False
    try:
        if not (code_dir / ".git").exists():
            _git(code_dir, "init", "-q")
            if not (code_dir / ".git").is_dir():
                if log is not None:
                    log.warning("[code] git could not start a history in code/: no .git folder was made")
                return False
            for key, value in (("core.autocrlf", "false"), ("user.name", "Frontier Insight"),
                               ("user.email", "fi@localhost"), ("commit.gpgsign", "false")):
                _git(code_dir, "config", "--local", key, value)  # so a person's own commits and checkouts here behave
            exclude = code_dir / ".git" / "info" / "exclude"
            exclude.parent.mkdir(parents=True, exist_ok=True)
            exclude.write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
        _git(code_dir, "add", "-A")
        changed = _git(code_dir, "diff", "--cached", "--quiet").returncode
        if changed != 1:
            if changed != 0:
                if log is not None:
                    log.warning("[code] git could not compare code/ with its last version (code %s)", changed)
            elif undo_pending:
                fill_pending(quest_root, _changelog.not_measured(undo_pending), together=False, log=log)
            return False
        files = _git(code_dir, "diff", "--cached", "--name-status").stdout.split("\n")
        changed_files = [ln.split("\t")[-1].strip() for ln in files if ln.strip() and "CHANGELOG.md" not in ln]
        if not changed_files:
            # Only CHANGELOG.md (a person's note in it, or a fill-in that could not be committed): committed as it is,
            # with no entry about itself.
            done = _git(code_dir, "commit", "-q", "-m", "CHANGELOG.md")
            if done.returncode != 0:
                if log is not None:
                    log.warning("[code] could not commit code/CHANGELOG.md: %s", (done.stderr or "").strip()[-200:])
                return False
            if undo_pending:
                fill_pending(quest_root, _changelog.not_measured(undo_pending), together=False, log=log)
            return True  # a new commit (of the same code): whoever asked reads the commit again
        names = ", ".join(ln.split("\t", 1)[-1].strip() for ln in files if ln.strip() and "CHANGELOG.md" not in ln)
        kind = _changelog.category(category, log=log)
        line = results if results is not None else _changelog.PENDING
        if _changelog.documentation_only(changed_files):
            kind, line = "tidied", _changelog.documentation_line(changed_files)
        entry = (f"{_changelog.heading(time.strftime('%Y-%m-%d %H:%M'), kind, note)}\n\n"
                 f"Files: {names or 'none'}\n\n" + ("\n".join(f"- {w}" for w in why) + "\n\n" if why else "") + f"{line}\n\n")
        changelog = code_dir / "CHANGELOG.md"
        before = changelog.read_bytes() if changelog.is_file() else None
        head = before.decode("utf-8") if before is not None else _changelog.HEADER
        if undo_pending:
            head = head.replace(_changelog.PENDING, _changelog.not_measured(undo_pending))
        changelog.write_bytes((head + entry).encode("utf-8"))
        _git(code_dir, "add", "-A")
        done = _git(code_dir, "commit", "-q", "-m", _changelog.message(note, why))
        if done.returncode != 0:
            _git(code_dir, "reset", "-q")
            if before is None:
                changelog.unlink(missing_ok=True)
            else:
                changelog.write_bytes(before)
            if log is not None:
                log.warning("[code] could not record this change in code/'s history: %s", (done.stderr or "").strip()[-200:])
            return False
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        if log is not None:
            log.warning("[code] could not record this change in code/'s history: %s", exc)
        return False


REFUSED_KEPT = 200  # the newest refused tries kept under refs/fi/refused/; older ones are dropped
RERUN_KEPT = 200  # the newest reruns' code kept under refs/fi/rerun/; older ones are dropped


def keep_refused(quest_root: Path, ref: str | None, files: dict[str, str], message: str, *,
                 extras: dict[str, str] | None = None, log: Any = None) -> bool:
    """Keep a version of ``rel`` that was tried and refused in ``code/``'s own git repository, on the side reference
    ``refs/fi/refused/<ref>``: one commit whose parent is the current HEAD and whose tree is HEAD's with each file of
    ``files`` (path -> text) set to its text. A reference of that name already there is never overwritten: the try is
    kept beside it (``<ref>-2``, ...); no ``ref`` takes the next number (``001``, ``002``, ...). The tree also holds
    ``.fi_refused/reason.txt`` (the whole ``message``) and each of ``extras`` (name -> text, e.g. ``result.json``, what
    the refused try returned) under ``.fi_refused/``. The branch, the index and the working folder are not touched;
    only the newest :data:`REFUSED_KEPT` refused tries stay. Best effort: ``False`` (and a log line) when git cannot do
    it."""
    return _keep_side(quest_root, "refused", ref, files, message, extras=extras, log=log, kept=REFUSED_KEPT)


def keep_rerun(quest_root: Path, ref: str | None, files: dict[str, str], message: str, *,
               extras: dict[str, str] | None = None, log: Any = None) -> bool:
    """Keep the code a rerun of the study with a repair ran (:func:`core.rerun_check.judge`) in ``code/``'s own git
    repository, on ``refs/fi/rerun/<ref>`` (``ref``: the finding's id), as :func:`keep_refused` keeps a refused try: one
    commit on HEAD with ``files`` set, ``.fi_rerun/reason.txt`` and ``extras`` (the verdict, the result record the rerun
    wrote) under ``.fi_rerun/``, a second rerun of the same finding beside it (``<ref>-2``, ...), the branch, the index and
    the working folder untouched, and only the newest :data:`RERUN_KEPT` kept. Best effort: ``False`` when git cannot."""
    return _keep_side(quest_root, "rerun", ref, files, message, extras=extras, log=log, kept=RERUN_KEPT)


def _keep_side(quest_root: Path, space: str, ref: str | None, files: dict[str, str], message: str, *,
               extras: dict[str, str] | None, log: Any, kept: int) -> bool:
    """One commit on a side reference ``refs/fi/<space>/<ref>`` of ``code/``'s own repository (git plumbing only)."""
    import os
    import re
    import subprocess

    code_dir = Path(quest_root) / "code"
    git_dir = code_dir / ".git"
    if not git_dir.is_dir():
        return False
    import tempfile

    # one index file per call: two refusals at the same time never share a tree
    fd, index_name = tempfile.mkstemp(prefix=f"fi_{space}_", suffix=".index", dir=git_dir)
    os.close(fd)
    index = Path(index_name)
    # a name git takes: no "..", no ".lock" ending, no part starting with "."
    name = re.sub(r"\.{2,}", ".", re.sub(r"[^A-Za-z0-9._-]+", "-", ref or "")).strip("-.")
    if name.endswith(".lock"):
        name = name[: -len(".lock")] + "-lock"
    try:
        index.unlink(missing_ok=True)  # an empty file is not an index: read-tree makes it
        extra = {"GIT_INDEX_FILE": str(index)}
        head = _git(code_dir, "rev-parse", "--verify", "-q", "HEAD")
        parent = head.stdout.strip() if head.returncode == 0 else ""
        if _git(code_dir, "read-tree", *([parent] if parent else ["--empty"]), env_extra=extra).returncode != 0:
            return False
        notes = {f".fi_{space}/{k}": v for k, v in (extras or {}).items() if k != "reason.txt"}
        for rel, text in {**files, **notes, f".fi_{space}/reason.txt": message}.items():
            blob = _git(code_dir, "hash-object", "-w", "--stdin", stdin=text)
            if blob.returncode != 0:
                return False
            cache = f"100644,{blob.stdout.strip()},{Path(rel).as_posix()}"
            if _git(code_dir, "update-index", "--add", "--cacheinfo", cache, env_extra=extra).returncode != 0:
                return False
        tree = _git(code_dir, "write-tree", env_extra=extra)
        if tree.returncode != 0:
            return False
        made = _git(code_dir, "commit-tree", tree.stdout.strip(), *(["-p", parent] if parent else []), "-m", message)
        if made.returncode != 0:
            return False
        side = f"refs/fi/{space}/"
        for n in range(1, 100):
            if name:
                target = f"{side}{name}" + ("" if n == 1 else f"-{n}")
            else:  # the next number, asked again each time: another refusal may have taken it
                have = _git(code_dir, "for-each-ref", "--format=%(refname:lstrip=3)", side).stdout.split()
                target = f"{side}{max([int(r) for r in have if r.isdigit()] or [0]) + 1:03d}"
            # an empty old value: made only when no reference of that name is there yet
            if _git(code_dir, "update-ref", target, made.stdout.strip(), "").returncode == 0:
                every = _git(code_dir, "for-each-ref", "--format=%(refname:lstrip=3)", side).stdout.split()
                numbered = sorted((r for r in every if r.isdigit()), key=int, reverse=True)
                for stale in numbered[kept:]:  # exactly the newest `kept` numbered tries stay
                    _git(code_dir, "update-ref", "-d", f"{side}{stale}")
                named = _git(code_dir, "for-each-ref", "--sort=-committerdate", "--format=%(refname:lstrip=3)",
                             side).stdout.split()
                for stale in [r for r in named if not r.isdigit()][kept:]:
                    if f"{side}{stale}" != target:
                        _git(code_dir, "update-ref", "-d", f"{side}{stale}")
                return True
        return False
    except (OSError, subprocess.SubprocessError) as exc:
        if log is not None:
            log.warning("[code] could not keep a %s version in code/'s history: %s", space, exc)
        return False
    finally:
        try:
            index.unlink(missing_ok=True)
        except OSError:
            pass


def refused_patches(quest_root: Path, finding_id: str, *, log: Any = None) -> list[tuple[int, str]]:
    """The repairs of a finding FI tried and refused (kept by :func:`keep_refused`), newest first, each as ``(try number,
    patch)``: what the try changed against its parent (a refused try is HEAD-at-the-time plus the model's files, so the patch
    is the model's own change, not a copy of files the code has since moved on from). Empty when none is kept."""
    import re
    import subprocess

    code_dir = Path(quest_root) / "code"
    if not (code_dir / ".git").is_dir() or not re.fullmatch(r"[A-Za-z0-9_-]+", str(finding_id or "")):
        return []
    out: list[tuple[int, str]] = []
    try:
        refs = _git(code_dir, "for-each-ref", "--format=%(refname)", f"refs/fi/refused/{finding_id}-*").stdout.split()
        pattern = re.compile(rf"refs/fi/refused/{re.escape(finding_id)}-(\d+)")
        for number, ref in sorted(((int(m.group(1)), r) for r in refs if (m := pattern.fullmatch(r))), reverse=True):
            # as bytes: a line ending is part of the line a patch must match (text mode would turn CRLF into LF)
            patch = _git(code_dir, "diff", "--no-color", "--ignore-cr-at-eol", f"{ref}^", ref, "--", ".", ":(exclude).fi_refused", raw=True)
            if patch.returncode == 0 and patch.stdout.strip():
                out.append((number, patch.stdout.decode("utf-8", errors="surrogateescape")))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        if log is not None:
            log.warning("[code] could not read a refused version from code/'s history: %s", exc)
    return out


def _in_line_endings_of(code_dir: Path, patch: bytes) -> bytes:
    """The patch with each file's hunk lines ending the way that file in ``code_dir`` does (CRLF or LF): a patch read with
    ``--ignore-cr-at-eol`` mixes both, and ``git apply`` matches a line's bytes. Nothing else about the lines changes."""
    out: list[bytes] = []
    crlf = False
    in_hunk = False
    for line in patch.splitlines(keepends=True):
        if line.startswith(b"diff --git "):
            in_hunk = False
            target = line.split(b" b/", 1)[-1].strip().decode("utf-8", errors="surrogateescape")
            try:
                crlf = b"\r\n" in (Path(code_dir) / target).read_bytes()
            except OSError:
                crlf = False
        elif line.startswith(b"@@"):
            in_hunk = True
        elif in_hunk and line[:1] in (b" ", b"-", b"+"):
            line = line.rstrip(b"\r\n") + (b"\r\n" if crlf else b"\n")
        out.append(line)
    return b"".join(out)


def apply_patch(code_dir: Path, patch: str) -> bool:
    """Apply a patch from :func:`refused_patches` to a folder of code (a copy, not the quest's own ``code/``); ``False``
    when it does not apply there, and nothing is changed. The lines must match exactly (a line ending of the file's own
    kind is not a difference), so a patch never lands on text that only looks like what it was written against."""
    done = _git(Path(code_dir), "apply", "--whitespace=nowarn", "--recount", "-",
                stdin=_in_line_endings_of(Path(code_dir), patch.encode("utf-8", errors="surrogateescape")), raw=True)
    return done.returncode == 0


def _fingerprint(code_dir: Path) -> tuple[tuple[str, str], ...] | None:
    """Each file of ``code/`` (path, hash of its bytes), git's own folder and Python's caches left out; ``None``
    without the folder. About a millisecond on a quest's code, so it is read before every run; the bytes, not the
    modification time, so a rewrite of the same size within one tick of a coarse clock is still seen."""
    if not code_dir.is_dir():
        return None
    import os

    out: list[tuple[str, str]] = []
    for here, dirs, files in os.walk(code_dir):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for name in files:
            path = os.path.join(here, name)
            try:
                with open(path, "rb") as fh:
                    digest = hashlib.sha256(fh.read()).hexdigest()
            except OSError:
                continue
            out.append((os.path.relpath(path, code_dir), digest))
    return tuple(sorted(out))


class CodeRuns:
    """Before each run of ``code/``, the code as it is goes into ``code/``'s history when it changed since the last
    commit: every version that ran is a commit, whichever step wrote it (a repair, a fix of a crashed script, a change
    a check asked for). The check is a listing of the files; git is called only on a difference.

    A step that commits each version it tries with its own words (the improve rounds, the speed-up, the finding
    repairs) runs inside :meth:`held`, so its commits keep their messages and results."""

    def __init__(self, quest_root: Path, *, node: Any = None, log: Any = None) -> None:
        import asyncio

        self.quest_root = Path(quest_root)
        self._node = node
        self._log = log
        self._lock = asyncio.Lock()
        self._seen: Any = None
        self._held = 0
        self._why: list[str] | None = None

    def held(self) -> Any:
        import contextlib

        @contextlib.contextmanager
        def hold() -> Any:
            self._held += 1
            try:
                yield
            finally:
                self._held -= 1
        return hold()

    def describe(self, why: list[str]) -> None:
        """Why the code changed (:func:`core.changelog.detail`), for the commit the next run makes of it."""
        self._why = why or None

    async def before_run(self) -> None:
        import asyncio

        if self._held:
            return
        code_dir = self.quest_root / "code"
        try:
            async with self._lock:  # settings that start at once commit once
                now = await asyncio.to_thread(_fingerprint, code_dir)
                why, self._why = self._why, None
                if now is None or now == self._seen:
                    return
                step = (self._node() if callable(self._node) else "") or "a check"
                if (code_dir / ".git").is_dir():
                    # git skips a file whose size and time match its index entry; a rewrite of the same size within
                    # one tick of the clock would not be committed. --renormalize reads every tracked file again (the
                    # index keeps every entry, whatever happens to the commit after).
                    await asyncio.to_thread(_git, code_dir, "add", "--renormalize", "--", ".")
                await asyncio.to_thread(record_change, self.quest_root, f"the code as it ran ({step})",
                                        category="changed", why=why, log=self._log)
                # Seen only once code/ is committed: a commit git could not make now (a lock left for a moment) is
                # tried again before the next run.
                _commit, dirty = await asyncio.to_thread(head, self.quest_root)
                self._seen = await asyncio.to_thread(_fingerprint, code_dir) if dirty is False else None
        except Exception as exc:  # noqa: BLE001 -- the record never stops a run
            if self._log is not None:
                self._log.warning("[code] could not record the code before a run: %s", exc)


def record_note(quest_root: Path, note: str, *, log: Any = None) -> bool:
    """An entry in ``code/CHANGELOG.md`` (and its commit) when nothing else in the folder changed: something about the
    code a person should read beside its history, such as the study's results changing after a change kept earlier.
    Without a history yet (no git), nothing is written."""
    import shutil
    import subprocess
    import time

    from . import changelog as _changelog

    code_dir = Path(quest_root) / "code"
    if not (code_dir / ".git").exists() or shutil.which("git") is None:
        return False
    changelog = code_dir / "CHANGELOG.md"
    try:
        head_text = changelog.read_bytes().decode("utf-8") if changelog.is_file() else _changelog.HEADER
        changelog.write_bytes((head_text + f"## {time.strftime('%Y-%m-%d %H:%M')} - Note: {note}\n\n").encode("utf-8"))
    except OSError as exc:
        if log is not None:
            log.warning("[code] could not add a note to code/CHANGELOG.md: %s", exc)
        return False
    try:
        _git(code_dir, "add", "-A")
        done = _git(code_dir, "commit", "-q", "-m", note)
    except (OSError, subprocess.SubprocessError) as exc:
        if log is not None:
            log.warning("[code] could not record the note in code/'s history: %s", exc)
        return False
    return done.returncode == 0


def fill_pending(quest_root: Path, line: str, *, together: bool = True, log: Any = None) -> int:
    """Put ``line`` (a "Did the results change" line, :mod:`core.changelog`) in place of every entry of
    ``code/CHANGELOG.md`` still waiting for its run, and commit only that file. With ``together``, an entry measured with
    others by the same run says so. Returns how many entries were filled; best effort, never raises."""
    import shutil
    import subprocess

    from . import changelog as _changelog

    code_dir = Path(quest_root) / "code"
    changelog = code_dir / "CHANGELOG.md"
    if not changelog.is_file() or not (code_dir / ".git").exists() or shutil.which("git") is None:
        return 0
    before: bytes | None = None
    try:
        before = changelog.read_bytes()
        text = before.decode("utf-8")
        count = text.count(_changelog.PENDING)
        if not count:
            return 0
        filled = _changelog.together(line, count - 1) if together else line
        changelog.write_bytes(text.replace(_changelog.PENDING, filled).encode("utf-8"))
        # Only CHANGELOG.md is committed: anything else changed in code/ is left for the next recorded change.
        _git(code_dir, "add", "--", "CHANGELOG.md")
        done = _git(code_dir, "commit", "-q", "-m", _changelog.message("CHANGELOG: whether the results changed, from the run that followed", [filled]),
                    "--", "CHANGELOG.md")
        if done.returncode != 0:
            changelog.write_bytes(before)
            _git(code_dir, "reset", "-q", "--", "CHANGELOG.md")
            if log is not None:
                log.warning("[code] could not record in code/CHANGELOG.md whether the results changed: %s",
                            (done.stderr or "").strip()[-200:])
            return 0
        return count
    except (OSError, UnicodeDecodeError, subprocess.SubprocessError) as exc:
        # Put the file back as it was committed: an uncommitted CHANGELOG.md would read as a change to the code.
        if before is not None:
            try:
                changelog.write_bytes(before)
            except OSError:
                pass
            try:
                _git(code_dir, "reset", "-q", "--", "CHANGELOG.md")
            except (OSError, subprocess.SubprocessError):
                pass
        if log is not None:
            log.warning("[code] could not record in code/CHANGELOG.md whether the results changed: %s", exc)
        return 0


def head(quest_root: Path) -> tuple[str | None, bool | None]:
    """``(the commit code/ is at, whether code/ has changed since it)`` from code/'s own git history; ``(None, None)``
    when it has none (no git, or nothing recorded yet)."""
    import shutil
    import subprocess

    code_dir = Path(quest_root) / "code"
    if not (code_dir / ".git").exists() or shutil.which("git") is None:
        return None, None
    try:
        rev = _git(code_dir, "rev-parse", "HEAD")
        if rev.returncode != 0:
            return None, None
        status = _git(code_dir, "status", "--porcelain")
        changed = bool(status.stdout.strip()) if status.returncode == 0 else None
        return rev.stdout.strip() or None, changed
    except (OSError, subprocess.SubprocessError):
        return None, None


def _remove_env(env_dir: Path) -> None:
    """Remove the clean environment; on Windows a process still holding a file can leave it half deleted, which is
    said once in the log (the next check removes it again before it builds a new one)."""
    import logging
    import shutil

    shutil.rmtree(env_dir, ignore_errors=True)
    if env_dir.exists():
        logging.getLogger("frontier_insight.code_project").warning(
            "[code] could not remove %s completely (a file is still in use); it is removed again at the next check", env_dir)


def _drain(proc: Any) -> str:
    """What is left on a stopped run's pipes, never waiting for ever: a process that survived the stop and still
    holds a pipe open would otherwise hold FI with it."""
    import subprocess

    try:
        return proc.communicate(timeout=30)[1] or ""
    except subprocess.TimeoutExpired as exc:
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass
        # The error text already read before the timeout is the reason the run failed; keep it.
        if isinstance(exc.stderr, bytes):
            return exc.stderr.decode(errors="replace")
        if isinstance(exc.stderr, str):
            return exc.stderr
        return ""
    except (OSError, ValueError):
        pass
    return ""


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:g} min" if seconds >= 60 else f"{seconds:g} s"


#: The records FI's clean run of ``run.py`` is judged by, in ``run_output/``: :func:`verify` removes them before the run,
#: so one that is there afterwards was written by that run.
_RUN_RECORDS = (Path("raw") / "trials.json", Path("data") / "results" / "derived.json")


def _count(value: Any) -> int | None:
    """A trial count from a record: a whole number, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    if isinstance(value, float) and not value.is_integer():  # 1.9, an infinity or NaN is no count
        return None
    return int(value)


def _cells(path: Path) -> dict[str, tuple[int, int]] | None:
    """The trials a record holds, setting for setting: ``{key: (ok, failed)}``; ``None`` when it cannot be read."""
    try:
        cells = json.loads(path.read_text(encoding="utf-8")).get("cells")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(cells, list):
        return None
    out: dict[str, tuple[int, int]] = {}
    for c in cells:
        if not isinstance(c, dict):
            return None
        ok, failed = _count(c.get("ok") or 0), _count(c.get("failed") or 0)
        if ok is None or failed is None:
            return None
        out[str(c.get("key"))] = (ok, failed)
    return out


def _whole_run(quest_root: Path, since: float) -> bool:
    """Whether FI's clean run of ``run.py`` that ended just now ran the study as the study's own run did, so its time is a
    whole run: the trials it records (``run_output/raw/trials.json``, written by this run) came out, setting for setting,
    with at least as many results and no more failures than the study's own run (``raw/trials.json``); with no record of
    the study's own, none failed. A study whose own run used FI's runner needs this run's record; one that did not (no
    record either side) is taken as it ran."""
    mine = Path(quest_root) / "run_output" / "raw" / "trials.json"
    own_path = Path(quest_root) / "raw" / "trials.json"
    if not mine.is_file():
        return not own_path.is_file()
    try:
        if mine.stat().st_mtime < since:
            return False
    except OSError:
        return False
    cells = _cells(mine)
    if cells is None:
        return False
    if not own_path.is_file():
        return all(failed == 0 for _ok, failed in cells.values())
    own = _cells(own_path)
    if own is None:
        return False
    return all(key in cells and cells[key][0] >= ok and cells[key][1] <= failed for key, (ok, failed) in own.items())


def _figures_only_failed(quest_root: Path, returncode: int, stdout: str, since: float | None = None) -> str:
    """When the clean rerun of ``run.py`` exited 1 but produced its results and only figures failed, in the same sense as the
    run itself (``analysis_frame.run_produced``, the rule behind ``results_produced``): a plain sentence naming the figures
    that were not drawn; else ``""``. The rerun works in ``run_output/``, where its own record of the analysis is."""
    from . import analysis_frame as _analysis
    from .engine import _extract_result_json

    record_path = Path(quest_root) / "run_output" / _analysis.DERIVED_PATH
    try:
        if since is not None and record_path.stat().st_mtime < since:
            return ""  # the record of an earlier run: this run never reached the analysis
    except OSError:
        return ""
    record = _analysis.read_record(Path(quest_root) / "run_output")
    on = _analysis.is_fis_file(Path(quest_root) / "code" / _analysis.EXPERIMENT_FILE)
    if not _analysis.run_produced(returncode, bool(_extract_result_json(stdout)), record, on):
        return ""
    names = [f"`{o.get('id')}`" for o in record.get("figures") or [] if isinstance(o, dict) and o.get("status") in ("failed", "refused")]
    return ("figure " if len(names) == 1 else "figures ") + ", ".join(names) + " not drawn" if names else ""


def pip_error(stderr: str | None, *, limit: int = 1000) -> str:
    """What pip said was wrong: its ``ERROR`` lines (all of them when it printed any, else every line), never its ``[notice]``
    lines about a newer pip, which come last and would push the real error out of a fixed-length tail."""
    lines = [ln.rstrip() for ln in (stderr or "").splitlines() if ln.strip() and not ln.lstrip().startswith("[notice]")]
    errors = [ln for ln in lines if ln.lstrip().startswith("ERROR")]
    return "\n".join(errors or lines)[:limit].strip()


#: The record of FI's run of ``code/`` in a clean environment (:func:`verify`), relative to the quest folder.
CHECK_RECORD = "needs/CODE_PROJECT_CHECK.json"


def code_digest(quest_root: Path) -> str:
    """One hash of every file a person gets in ``code/`` (``run.py`` and FI's other files included; not ``__pycache__``,
    git's own folder or the change log): the code :func:`verify` ran, so its time is read only for that code."""
    code = Path(quest_root) / "code"
    h = hashlib.sha256()
    if code.is_dir():
        for path in sorted(p for p in code.rglob("*") if p.is_file()):
            rel = path.relative_to(code)
            if "__pycache__" in rel.parts or ".git" in rel.parts or rel.as_posix() == "CHANGELOG.md":
                continue
            try:
                data = path.read_bytes()
            except OSError:
                continue
            h.update(rel.as_posix().encode("utf-8") + b"/" + hashlib.sha256(data).digest())
    return h.hexdigest()


def delivered_seconds(quest_root: Path) -> float | None:
    """How long ``python run.py`` took when FI ran the delivered code once in a clean environment (:func:`verify`), the
    install not counted: ``None`` unless that run finished (without an error, or with only a figure not drawn) and
    ``code/`` is still the code it ran. It is a
    whole run as a reader makes it, one setting after another, so it decides a time limit (core/run_facts.py). A run that
    produced every result and could not draw a figure (``ran_figures_failed``, as in the study's own run) ran to its end
    too: its time counts."""
    try:
        record = json.loads((Path(quest_root) / CHECK_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("status") not in ("ran", "ran_figures_failed"):
        return None
    t = record.get("run_seconds")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t < float("inf"):
        return None
    return float(t) if record.get("code") == code_digest(quest_root) else None


def verify(quest_root: Path, *, run_timeout_s: float = 900.0, install_timeout_s: float = 900.0,
           beside_picture: bool = False) -> dict[str, Any]:
    """Run ``code/`` the way a person would: a fresh environment, only ``requirements.txt`` installed, then
    ``python run.py``. Never raises; returns ``{"ok": bool, "status": "ran" | "ran_figures_failed" | "failed" |
    "not_finished", "reason": plain words, "says": ...}`` (also saved to ``needs/CODE_PROJECT_CHECK.json``). ``ran_figures_failed``
    is a rerun that reproduced the results and only a figure was not drawn, as in the run: ``ok`` is True. ``not_finished`` is a run that
    installed and was still going when ``run_timeout_s`` ran out: FI stopped it (the whole process tree), and that
    is not a failure, so ``ok`` is False but only ``failed`` deserves a warning. ``beside_picture``: the study asks for a
    picture, whose render is to stand still beside this run (``core/study_runs.py``)."""
    import subprocess
    import time

    quest_root = Path(quest_root)
    code_dir = quest_root / "code"
    started = time.monotonic()
    result: dict[str, Any] = {"ok": False, "reason": ""}
    env_dir = quest_root / ".fi" / "project_check"
    step = "creating the clean environment"
    try:
        if not (code_dir / RUN).is_file() or not (code_dir / REQUIREMENTS).is_file():
            result["reason"] = "code/ has no run.py or requirements.txt to try"
        else:
            _remove_env(env_dir)
            _proc_tree.run_quietly([sys.executable, "-m", "venv", str(env_dir)], check=True, capture_output=True, timeout=300)
            py = env_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            wanted = [ln for ln in (code_dir / REQUIREMENTS).read_text(encoding="utf-8").split("\n") if ln.strip()]
            step = "installing requirements.txt"
            if wanted:
                # Packages' install hooks and run.py are code FI did not write: they run without FI's API keys.
                done = _proc_tree.run_quietly([str(py), "-m", "pip", "install", "-q", "-r", str(code_dir / REQUIREMENTS)],
                                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                                      timeout=install_timeout_s, env=scrub_secrets())
                if done.returncode != 0:
                    result["reason"] = f"installing requirements.txt failed: {pip_error(done.stderr)}"
            if not result["reason"]:
                step = "running run.py"
                result["code"] = code_digest(quest_root)  # the code this run timed (delivered_seconds)
                for rel in _RUN_RECORDS:  # an earlier run's records: one there after this run was written by it
                    (quest_root / "run_output" / rel).unlink(missing_ok=True)
                run_started = time.monotonic()
                # a record copied in from the study's folder keeps its old time (stage_inputs): this run's are newer
                run_since = time.time() - 1.0
                # A tree, not just the child: run.py starts a worker process per cell, and a timeout must stop them all.
                with _study_runs.Runs(beside_picture), _ProcessTree(
                    [str(py), str(code_dir / RUN)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    encoding="utf-8", errors="replace", cwd=code_dir, env=scrub_secrets(),
                ) as tree:
                    out = err = ""
                    try:
                        out, err = tree.proc.communicate(timeout=run_timeout_s)
                    except subprocess.TimeoutExpired:
                        # Still running, unless run.py already exited (non-zero) and a worker it left behind holds the pipes.
                        if tree.proc.poll() is None:
                            result["status"] = "not_finished"  # set first: nothing below may turn it into a failure
                            result["reason"] = (
                                f"it installed and was still running after {_minutes(run_timeout_s)}, so FI stopped "
                                "it there (the full run takes longer; this is not a failure)"
                            )
                        tree.kill()
                        err = _drain(tree.proc)
                    if result.get("status") != "not_finished":
                        took = time.monotonic() - run_started  # run.py alone, unrounded: it is compared with a limit
                        if tree.proc.returncode == 0:
                            result["ok"] = True
                            if _whole_run(quest_root, run_since):
                                result["run_seconds"] = took
                        elif (figures := _figures_only_failed(quest_root, tree.proc.returncode, out or "", run_since)):
                            result["ok"] = True  # the results were produced, as in the run; only a figure was not drawn
                            # The analysis records a figure it cannot draw and goes on, so run.py ran to its end: its time
                            # is a whole run, as a reader gets it (when its trials came out as the study's own did).
                            if _whole_run(quest_root, run_since):
                                result["run_seconds"] = took
                            result["status"] = "ran_figures_failed"
                            result["figures_note"] = figures
                        else:
                            result["reason"] = f"run.py stopped with an error: {(err or '').strip()[-300:]}"
    except subprocess.TimeoutExpired:
        result["reason"] = f"{step} took too long and was stopped"
    except (OSError, subprocess.SubprocessError) as exc:
        result["reason"] = f"the check could not start: {exc}"
    finally:
        _remove_env(env_dir)
    result["seconds"] = round(time.monotonic() - started)
    result["status"] = result.get("status") or ("ran" if result["ok"] else "failed")
    result["says"] = (
        "code/ was run again in a clean environment from requirements.txt and it ran."
        if result["status"] == "ran" else
        "code/ was run again in a clean environment from requirements.txt and it reproduced the results; "
        f"{result['figures_note']}, as in the run."
        if result["status"] == "ran_figures_failed" else
        f"code/ was started again in a clean environment from requirements.txt; {result['reason']}. "
        "The results above are not affected."
        if result["status"] == "not_finished" else
        "code/ was run again in a clean environment from requirements.txt and it did NOT run "
        f"({result['reason']}). The results above are not affected; fix requirements.txt or run.py before sharing code/."
    )
    try:
        out = quest_root / CHECK_RECORD
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass
    return result
