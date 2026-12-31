"""FI runs the search for the best design and keeps its record; the simulation only says what one design gives.

For a quest whose plan is a search for the best design (``study_type: find_best_design``, a ``protocol.optimisation``
block: :mod:`core.optimisation_plan`), the simulation defines ``run_cell(cell)`` (or ``run_trial(cell, trial_id, seed)``
for a study with randomness), as for every other study (:mod:`core.trial_runner`). The ENGINE then runs the search:

- which design comes next is decided in FI's process by :mod:`core.optimise_search` (standard library only; a scipy or
  Optuna method named in the plan runs in the quest's own Python when that environment has the library, one step at a
  time, and never evaluates anything itself: FI is told which design it wants and evaluates it);
- every design is evaluated by the same harness the trials use, in a process of its own, with a nonce the simulation
  never sees: the cell is the design, the conditions held fixed and the search's numerical settings; with randomness,
  ``runs_per_evaluation`` trials with FI's seeds, the same seeds for every design, and their mean;
- the budget (``starts × per_start``) is counted by FI, and ``execution.timeout_s`` bounds the whole search;
- an optional coarse scan (``optimisation.grid``) runs first through the trial runner itself (``raw/trials.json``,
  which the analysis can plot), and is counted apart from the search's budget;
- FI, and only FI, writes the record: ``raw/optimisation_ledger.jsonl`` (one line per evaluation: the design, the
  objective, each constrained quantity, whether it met every limit, the method, the starting point, the time) and
  ``results/best_design.json`` (the best design that meets every limit, the baseline at the same settings, the
  improvement, the method, the evaluations used and whether the budget ran out). Both are written after the last
  evaluation, from FI's own memory, so nothing a simulation wrote there stands; and FI keeps their hashes, so a copy the
  analysis script changed is put back (:func:`restore`).

The best design is found and scored at the search's own numerical settings. Then FI checks it (:mod:`core.optimum_check`):
it evaluates the best designs and the baseline again at the finer settings the plan names, nudges the best one, compares
the starting points, and writes ``needs/OPTIMUM_CHECK.json``; ``results/best_design.json`` then carries the check's
verdict under ``check`` (``checked_at_finer_settings`` is true), and run.log says what each check found. The analysis
runs after the check, with ``FI_OPTIMUM_CHECK`` naming the check's file.

A person who sees the result can ask FI to search further, perhaps toward a target value of the objective (a refine;
:mod:`core.optimise_refine` reads the request and writes ``.fi/optimisation/continue.json``). The search is then the same
search followed by the rounds asked for (:mod:`core.optimise_search`): the part already run is answered from FI's own
record of it when the simulation and the plan are unchanged (nothing is evaluated twice), the rounds' evaluations are
new, and the check runs again on the result.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import execution as _execution
from . import flat_output as _flat
from . import in_run as _in_run
from . import metric_spec as _metric_spec
from . import optimisation_plan as _plan
from . import optimise_search as _search
from . import outside_run as _outside
from . import reuse_key as _reuse
from . import run_facts as _run_facts
from . import search_workers as _workers
from . import step_writes as _step_writes
from . import trial_runner as _trials

LEDGER_PATH = Path(_trials.RAW_DIRNAME) / "optimisation_ledger.jsonl"
BEST_PATH = Path("results") / "best_design.json"
WORK_DIR = Path(".fi") / "optimisation"
RECORD = WORK_DIR / "run.json"
#: The search's own copy of what its coarse scan wrote (``raw/trials.json`` and the ledger): ``raw/`` belongs to whichever
#: run of the trials wrote it last, so the search reads its scan from here and never depends on a file others write.
SCAN_DIR = WORK_DIR / "scan"
#: Each evaluation the search has had answered, written as it is answered (the first line names the search's key), so a
#: search stopped before its end (the quest killed or the machine restarted) is continued on resume, not run again from
#: its start. Removed once the search's record is written.
JOURNAL = WORK_DIR / "searched.jsonl"
SEARCH_SOURCE = WORK_DIR / "optimise_search.py"
#: The rounds of a continued search a person asked for (core/optimise_refine.py), kept for the plan they were asked under.
ROUNDS_PATH = WORK_DIR / "continue.json"
#: Written when the simulation was sent back once because the search's objective is counted in whole steps of one of its
#: numerical settings (``stepped_objective``): after it, the fact is only recorded (once per quest).
STEPPED_SENT = WORK_DIR / "stepped_sent.json"
#: A coarse scan in which a compared setting changed no result the simulation returned (``scan_unchanged``) stops the
#: search before its budget and sends the simulation back to be repaired: after it, the fact is only recorded (once per
#: quest).
UNCHANGED_SENT = WORK_DIR / "scan_unchanged_sent.json"
#: Written when the simulation was sent back once because its scan rows read none of a design variable that FI's
#: search-kind call at the same alternative read (a search of the code's own inside each row): by the small run
#: (core/small_run.py ``design_faults``) or by the search's coarse scan (``design_unread``). After it, the fact is only
#: recorded (once per quest, whichever found it).
UNREAD_SENT = WORK_DIR / "design_unread_sent.json"
#: The alternatives the coarse scan's check (:func:`scan_design_unread`) found quiet, with the key of the code they are of
#: (:func:`core.small_run.code_key`) and the design variables judged: a later search of the same code and variables does not
#: make those calls again.
UNREAD_QUIET = WORK_DIR / "design_read_quiet.json"
#: The environment variables that tell the analysis script where FI's record of the search is.
LEDGER_ENV = "FI_OPTIMISATION"
BEST_ENV = "FI_BEST_DESIGN"
#: Whether FI recomputes the best design at the finer numerical settings after the search (core/optimum_check.py).
CHECKS_AT_FINER_SETTINGS = True
_STDERR_KEEP = 20000


def block_of(protocol: Any) -> dict[str, Any] | None:
    """The protocol's optimisation block, or ``None`` for a measurement."""
    block = protocol.get("optimisation") if isinstance(protocol, dict) else None
    return block if isinstance(block, dict) else None


def complete_case(protocol: Any, case: dict[str, Any], *, keep_inside: bool = False) -> dict[str, Any]:
    """An oracle's case as the simulation is called with it during the search: the conditions held fixed, the search's
    numerical settings and the baseline design, with what the case itself names on top (a check of the baseline may
    name only some of its variables).

    The values every evaluation goes through together (``in_each_run``, each a whole list) are the run's, not the
    case's: a check's case names one value of such a factor or none, and the trial runner gives the run all of them
    (:func:`core.trial_runner.run_case`). So they are left out here unless the case names them, or ``keep_inside`` (the
    call is a search evaluation, which is given each list whole)."""
    block = block_of(protocol)
    if not isinstance(case, dict):
        return dict(case or {})
    if block is None:
        # A measurement over a grid: a setting every cell holds at one value is held in the case too, as in the study's own cells.
        return {**_search.held_settings(protocol), **case}
    baseline = (block.get("baseline") or {}).get("values") if isinstance(block.get("baseline"), dict) else None
    full = _search.cell_of(block, dict(baseline) if isinstance(baseline, dict) else {})
    if not keep_inside:
        inside = _search.in_each_run(block)
        full = {k: v for k, v in full.items() if k not in inside or k in case}
    return {**full, **case}


@dataclass
class SearchRun:
    """What one search did, as FI recorded it."""

    record: dict[str, Any]
    rows: list[dict[str, Any]]
    stderr: str = ""
    reused: bool = False
    scan: bool = False
    load_error: str = ""
    problems: list[str] = field(default_factory=list)
    #: FI's own text of each file it wrote (the ledger, the best design, its record), by path relative to the quest:
    #: what :func:`restore` puts back, from memory, after the analysis ran.
    files: dict[str, str] = field(default_factory=dict)
    #: ``problems`` is the plain stop of a study whose kept search cannot be used (:func:`_no_search_to_keep`): no script
    #: can repair it, so the engine ends the quest at once instead of sending the run to a repair.
    frozen_stop: bool = False

    @property
    def ok_evaluations(self) -> int:
        return sum(1 for r in self.rows if r.get("status") == "ok")


# What a person is told when a study in its second stage (the design was chosen on data one stage saw, and is now checked
# on new data) cannot use the search that chose the design: what happened and what to do, in plain words. FI's own
# detail (which record, which key, which file differed) goes to run.log only (:func:`_no_search_to_keep`).
OLDER_FI_SEARCH = ("This study's search was made by an earlier version of FI and cannot be checked by this one: finish the "
                   "study with the FI version that started it, or start the study again.")
NO_SEARCH_SAVED = ("FI has no saved result of the search that chose this study's best design, so that design cannot be "
                   "checked on new data (searching again on that data would choose the design on the data meant to check "
                   "it): start the study again.")
SEARCH_OF_ANOTHER_STUDY = ("The simulation or the plan is no longer the one this study's search was made for, so the "
                           "search's best design cannot be checked on new data: put them back as they were, or start the "
                           "study again.")
NO_DESIGN_FOUND = ("The search that was to choose this study's best design found no design that worked, so there is "
                   "nothing to check on new data: start the study again.")


def _scan_file_missing() -> str:
    return (f"The scan file the search left ({_trials.RAW_DIRNAME}/{_trials.SUMMARY_NAME}) is missing, so the search's "
            "result cannot be used to check its best design on new data: put the file back, or start the study again.")


def _no_search_to_keep(log: Any, said: str, detail: str) -> SearchRun:
    """The stop of a study in its second stage whose kept search cannot be used. ``said`` is what a person reads (what
    happened, what to do); ``detail`` is FI's own account of it, kept in run.log. The search is never run again here:
    that would choose the design on the new data meant to check it."""
    if log is not None:
        log.warning("[optimise] the second stage has no search to keep (%s); the study stops, because a search on the new "
                    "data would choose the design on the data meant to check it", detail)
    return SearchRun(record={}, rows=[], problems=[said], frozen_stop=True)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# What a search left unfinished for a reason another attempt may not share (a package installed since, a longer time
# limit, a repaired helper module): such a search is never reused.
# (A search the time limit stopped is kept for a limit no longer than the one it had.)
# A search stopped because its scan rows ignore the design it gives them is a search of other code (it is repaired).
_NOT_REUSED = {"failures", "the simulation could not be loaded", "design_unread"}
_NOT_THE_SIMULATION = {"experiment.py", "run.py", "fi_search.py", "fi_extremes.py", "submit.py", "replot_figures.py",
                       "replot_layout.py", "web_plots.py"}


def block_sha(block: dict[str, Any]) -> str:
    """The plan's optimisation block, as a hash: the rounds of a continued search hold only for the plan they were asked
    under (a new plan is a new study)."""
    return _sha(json.dumps(block, sort_keys=True, default=str).encode("utf-8"))


def read_rounds(quest_root: Path, block: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The rounds of a continued search asked for under this plan (``block``, normalised), in order; none for another
    plan or without a request."""
    try:
        data = json.loads((Path(quest_root) / ROUNDS_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict) or block is None or data.get("block_sha256") != block_sha(block):
        return []
    return [r for r in data.get("rounds") or [] if isinstance(r, dict) and isinstance(r.get("added"), int)
            and r["added"] > 0]


def _key_rounds(rounds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"added": int(r.get("added") or 0), "target": r.get("target"),
             **({"search_target": r["search_target"]} if r.get("search_target") is not None else {})} for r in rounds]


def _simulation_modules(quest_root: Path, simulate: Path) -> list[Path]:
    """The simulation and the Python files beside it in ``code/`` it may import, in order: not the analysis FI writes
    and runs on the recorded results (the files :func:`core.code_layout.simulation_inputs` leaves out: ``derive.py``
    with FI's frame, ``fi_table.py``), so a repair of the analysis is not another search. FI's drawing calls
    (``fi_figure_calls.py``) are in: FI's frame runtime imports them when a trial loads."""
    from . import code_layout as _code_layout

    code = Path(quest_root) / "code"
    inputs = {p.resolve() for p in _code_layout.simulation_inputs(quest_root)}
    return sorted([Path(simulate), *(p for p in code.glob("*.py") if p.name not in _NOT_THE_SIMULATION
                                     and p.resolve() != Path(simulate).resolve() and p.resolve() in inputs)])


def _run_key(quest_root: Path, simulate: Path, block: dict[str, Any], base: int, entry: str, thresholds: Any,
             rounds: list[dict[str, Any]] | None = None, stop_flat: bool = True, stop_stepped: bool = True,
             stop_unchanged: bool = True, stop_unread: bool = True) -> str:
    """What decides a search, as :func:`core.reuse_key.computed` builds it: every file the simulation may read (the
    simulation and its modules, the model's package, the parameter files, the person's ``inputs/`` and ``data/``), the
    optimisation block, the seed, the entry, the thresholds, the rounds of a continued search, the stops, and FI's own
    harness and search code. (A package installed since is not in it: a search that got no result is never kept, so a
    search that failed for a missing package runs again anyway.)"""
    return _run_inputs(quest_root, block, base, entry, thresholds, rounds, stop_flat, stop_stepped, stop_unchanged,
                       stop_unread).key


def _run_inputs(quest_root: Path, block: dict[str, Any], base: int, entry: str, thresholds: Any,
                rounds: list[dict[str, Any]] | None = None, stop_flat: bool = True, stop_stepped: bool = True,
                stop_unchanged: bool = True, stop_unread: bool = True) -> Any:
    return _reuse.computed("search", quest_root, block, seed=int(base),
                           config={"entry": entry, "thresholds": thresholds, "rounds": list(rounds or []),
                                   "stops": {"stop_flat": stop_flat, "stop_stepped": stop_stepped,
                                             "stop_unchanged": stop_unchanged, "stop_unread": stop_unread}})


def _legacy_run_key(quest_root: Path, simulate: Path, block: dict[str, Any], base: int, entry: str, thresholds: Any,
             rounds: list[dict[str, Any]] | None = None, stop_flat: bool = True, stop_stepped: bool = True,
             stop_unchanged: bool = True, search: bytes | None = None) -> str:
    """The key an FI before :mod:`core.reuse_key` made of a search (it left out ``data/``), kept to read a frozen study's record
    by the rule it was written with. What decided a search: the simulation and the modules beside it, the files below ``code/`` it may use (the
    model's package, a parameter file), the person's files in ``inputs/`` it may read
    (:func:`core.code_layout.simulation_inputs`), the optimisation block, the seed, the entry, the thresholds, and FI's
    own harness and search code. (A package installed since is not in it: a search that got no result is never kept, so a search
    that failed for a missing package runs again anyway.)"""
    parts: list[bytes] = []
    code = Path(quest_root) / "code"
    for path in _simulation_modules(quest_root, simulate):
        try:
            parts.append(path.name.encode() + b"\0" + path.read_bytes())
        except OSError:
            parts.append(path.name.encode() + b"\0")
    # A repair of the model's package changes what the simulation computes: a search of the code before it is another
    # search. (Only files below code/, so a quest with none keeps the key it had.)
    for path in _below_code(code):
        rel = path.relative_to(code).as_posix().encode()
        try:
            parts.append(rel + b"\0" + path.read_bytes())
        except OSError:
            parts.append(rel + b"\0")
    # Every other file the simulation may read (core/code_layout.py::simulation_inputs): a helper module beside it, a
    # parameter file in code/, a file the person put in the quest's inputs/. Changing one is another search.
    from . import code_layout as _code_layout

    for path in _code_layout.simulation_inputs(quest_root):
        rel = _code_layout.input_label(path, quest_root).encode()
        try:
            parts.append(rel + b"\0" + path.read_bytes())
        except OSError:
            parts.append(rel + b"\0")
    parts.append(_trials.LEGACY_HARNESS_SOURCE.encode("utf-8"))
    parts.append(_LEGACY_SEARCH_LF if search is None else search)
    what: list[Any] = [block, base, entry, thresholds]
    if rounds:
        # A continued search is another search; without rounds the key is the one an earlier version of FI kept.
        what.append(_key_rounds(rounds))
    if not stop_flat:
        # A search that goes on although its objective does not move is another search than one that stops there.
        what.append({"stop_flat": False})
    if not stop_stepped:
        what.append({"stop_stepped": False})
    if not stop_unchanged:
        what.append({"stop_unchanged": False})
    return _sha(b"\1".join(parts) + json.dumps(what, sort_keys=True, default=str).encode())


def _below_code(code: Path) -> list[Path]:
    """The files in folders below ``code/`` the simulation may use (the model's package, a parameter file or a note in it):
    the same list every other key uses (:func:`core.code_layout.simulation_inputs`), so no file is left out by its suffix
    or a leading dot; not the package's unit tests, the analysis FI writes or tool caches."""
    from . import code_layout as _code_layout

    return sorted(p for p in _code_layout.simulation_inputs(code.parent, code)
                  if p.is_relative_to(code) and len(p.relative_to(code).parts) > 1)


#: FI's search code as the FI that wrote a frozen study's search record had it (the text its key hashed), kept whole in the
#: repository like the harness (:data:`core.trial_runner.LEGACY_HARNESS_SOURCE`): the old key hashed the file's bytes, so a
#: record written on Linux holds the text with ``\n`` and one written on Windows (a checkout with ``\r\n``) the same text with
#: ``\r\n``; a record is matched by either.
_LEGACY_SEARCH_LF = (Path(__file__).parent / "legacy_keys" / "main_search.txt").read_bytes()
_LEGACY_SEARCH_FORMS = (_LEGACY_SEARCH_LF, _LEGACY_SEARCH_LF.replace(b"\n", b"\r\n"))


def _legacy_study_key(quest_root: Path, simulate: Path, block: dict[str, Any], entry: str, thresholds: Any,
                      search: bytes | None = None) -> str:
    """The study key an FI before :mod:`core.reuse_key` wrote (it left out ``data/``): what a frozen study's search record
    of that FI must have been made from, read by the rule it was written with. :func:`_run_key` without the seed, each file read
    the way ``core/phased.py`` decides what is the same version (line endings and comments do not count), so a study
    the confirm stage takes for the same version always finds its search."""
    from . import phased as _phased

    parts: list[bytes] = []
    code = Path(quest_root) / "code"
    for path in _simulation_modules(quest_root, simulate):
        try:
            parts.append(path.name.encode() + b"\0" + _phased._code_digest(path).encode())
        except OSError:
            parts.append(path.name.encode() + b"\0")
    for path in _below_code(code):  # the model's package, as in :func:`_run_key`
        rel = path.relative_to(code).as_posix().encode()
        try:
            parts.append(rel + b"\0" + (_phased._code_digest(path).encode() if path.suffix == ".py"
                                         else path.read_bytes()))
        except OSError:
            parts.append(rel + b"\0")
    # Every other file the simulation may read (core/code_layout.py::simulation_inputs), read the same way as above.
    from . import code_layout as _code_layout

    for path in _code_layout.simulation_inputs(quest_root):
        rel = _code_layout.input_label(path, quest_root).encode()
        try:
            parts.append(rel + b"\0" + (_phased._code_digest(path).encode() if path.suffix == ".py"
                                         else path.read_bytes()))
        except OSError:
            parts.append(rel + b"\0")
    parts.append(_trials.LEGACY_HARNESS_SOURCE.encode("utf-8"))
    parts.append(_LEGACY_SEARCH_LF if search is None else search)
    return _sha(b"\1".join(parts) + json.dumps([block, entry, thresholds], sort_keys=True, default=str).encode())


def _study_keys(quest_root: Path, block: dict[str, Any], entry: str, thresholds: Any) -> tuple[Any, Any]:
    """``(by the study's version, by its bytes)``: what a frozen study's search record must have been made from, the
    inputs of :func:`_run_key` without the seed, the rounds and the stops. The first reads each Python file the way
    ``core/phased.py`` decides what is the same version (line endings and comments do not count), so a study the confirm
    stage takes for the same version always finds its search; the second reads the bytes."""
    config = {"entry": entry, "thresholds": thresholds}
    return (_reuse.computed("search_study", quest_root, block, config=config),
            _reuse.computed("search_study_bytes", quest_root, block, config=config))


def _files(ledger_text: str, best_text: str, record_text: str) -> dict[str, str]:
    return {LEDGER_PATH.as_posix(): ledger_text, BEST_PATH.as_posix(): best_text, RECORD.as_posix(): record_text}


def _scan_names() -> tuple[str, ...]:
    return (_trials.SUMMARY_NAME, _trials.LEDGER_NAME)


def keep_scan_copy(quest_root: Path) -> None:
    """Take the search's own copy of the coarse scan the trial runner just wrote (``raw/``), in the same call that ran it."""
    root = Path(quest_root)
    for name in _scan_names():
        source = root / _trials.RAW_DIRNAME / name
        target = root / SCAN_DIR / name
        try:
            target.unlink(missing_ok=True)  # never a copy of an earlier search beside this one's record
            if source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        except OSError:
            pass


def scan_hashes(quest_root: Path) -> dict[str, str]:
    """``{name: sha256}`` of the files of the search's own scan copy that are there."""
    out: dict[str, str] = {}
    for name in _scan_names():
        try:
            out[(SCAN_DIR / name).as_posix()] = _reuse.digest(Path(quest_root) / SCAN_DIR / name)
        except OSError:
            continue
    return out


def _scan_there(quest_root: Path, record: dict[str, Any], frozen: bool = False) -> bool:
    """Whether the coarse scan a kept search stands for is there: a record written by :mod:`core.reuse_key`'s rule needs
    the search's own copy, byte for byte as it was taken (a later writer of ``raw/`` changes nothing); a record of an older
    FI keeps its old condition, the scan file in ``raw/`` (and the copy is made from it when the record is adopted)."""
    if not record.get("scan"):
        return True
    if _reuse.is_current(record, "search"):
        wanted = {k: v for k, v in ((record.get("reuse") or {}).get("outputs") or {}).items() if k.startswith(SCAN_DIR.as_posix())}
        if wanted and scan_hashes(quest_root) == wanted:
            return True
        if not frozen:
            return False
        # A frozen study's confirm stage may not search again: its search is kept on today's old condition (the scan file
        # is there) even when the search's own copy is gone, so no new stop is added.
    return (Path(quest_root) / _trials.RAW_DIRNAME / _trials.SUMMARY_NAME).is_file()


def _save(quest_root: Path, key: str, ledger_text: str, best_text: str, stderr: str, scan: bool,
          study_key: str = "", reuse: dict[str, Any] | None = None, design_reads: dict[str, Any] | None = None) -> str:
    record = {"key": key, "study_key": study_key, **({"reuse": reuse} if reuse else {}),
              "ledger": {"sha256": _sha(ledger_text.encode("utf-8")), "text": ledger_text},
              "best": {"sha256": _sha(best_text.encode("utf-8")), "text": best_text},
              "stderr": stderr[-_STDERR_KEEP:], "scan": scan,
              **({"design_reads": design_reads} if design_reads is not None else {})}
    text = json.dumps(record)
    path = Path(quest_root) / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return text


#: The name of the files of the small run's evaluation of the search's baseline design (core/small_run.py
#: ``baseline_answer``), kept in :data:`WORK_DIR`: one of the search's own calls (:func:`design_reads_of`).
BASELINE_EVAL_NAME = "small_run_baseline"


def baseline_rows(quest_root: Path, module: str) -> list[dict[str, Any]]:
    """The rows of the small run's search-kind call of the baseline design (:data:`BASELINE_EVAL_NAME`), only when written
    since the simulation last changed (an older one is of other code); ``[]`` otherwise."""
    rows: list[dict[str, Any]] = []
    baseline = Path(quest_root) / WORK_DIR / f"{BASELINE_EVAL_NAME}.out.jsonl"
    try:
        if baseline.stat().st_mtime >= (Path(quest_root) / module).stat().st_mtime:
            for line in baseline.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and isinstance(row.get("trial"), int):
                    rows.append(row)
    except OSError:
        pass
    return rows


def design_reads_of(quest_root: Path, module: str, block: dict[str, Any], scan_cells: list[Any],
                    search_rows: list[dict[str, Any]], record: dict[str, Any] | None) -> dict[str, Any]:
    """FI's record of which design variables the runs read (``design_reads`` of the search's :data:`RECORD`, carried into
    every exit of :func:`run_at_best`): ``names`` (the design variables), ``scan`` (what the coarse scan's rows took the
    value of, ``scan_cells`` being its settings' runs), ``search`` (the search's own calls: ``search_rows``, which
    :func:`_evaluate` collected, and the small run's evaluation of the baseline design when it is of this simulation) and,
    when the search compared alternatives (``record``: its ``best_design.json``), ``alternatives``: the scan's rows of
    each, by its ``level``. Each part as :func:`core.trial_runner.design_read_facts` gives it; the rule that reads it is
    :func:`core.optimise_search.design_ignored`."""
    names = [str(v["name"]) for v in block.get("design_variables") or [] if isinstance(v, dict) and "name" in v]
    rows = [*search_rows, *baseline_rows(quest_root, module)]
    levels = [dict(p["level"]) for p in (((record or {}).get("compared") or {}).get("levels") or [])
              if isinstance(p, dict) and isinstance(p.get("level"), dict)]
    alternatives = []
    for level in levels:
        mine = [c for c in scan_cells if isinstance(getattr(c, "cell", None), dict)
                and all(_search._alike(c.cell.get(k), v) for k, v in level.items())]
        if mine:
            alternatives.append({"alternative": level,
                                 **_trials.design_read_facts(_trials.cell_rows(mine), names)})
    return {"names": names, "scan": _trials.design_read_facts(_trials.cell_rows(scan_cells), names),
            "search": _trials.design_read_facts(rows, names), **({"alternatives": alternatives} if alternatives else {})}


def _small_run_judged(quest_root: Path, module: str, names: list[str]) -> set[str]:
    """The alternatives (:func:`core.optimise_search.level_key`) FI already found quiet on this same code (its key,
    :func:`core.small_run.code_key`) for these same design variables (``names``, the plan's; a plan revision that keeps
    the code but names other variables is judged again): where the small run's search-kind call could tell and found the
    rows read what it read, and where an earlier coarse scan's check found the same (:data:`UNREAD_QUIET`). An
    alternative the small run flagged is not in it: when the small run could not send it back (no send-back of its own
    left), the coarse scan judges it again and sends it on its own counter."""
    from . import small_run as _small

    try:
        key = _small.code_key(quest_root, module)
    except (OSError, ValueError):
        return set()
    out: set[str] = set()
    same = sorted(str(n) for n in names)
    reads = _small.read_record(quest_root).get("design_reads")
    if isinstance(reads, dict) and reads.get("code") == key and sorted(str(n) for n in reads.get("names") or []) == same:
        out |= {_search.level_key(dict(item.get("alternative") or {}))
                for item in reads.get("alternatives") or []
                if isinstance(item, dict) and isinstance(item.get("search"), dict) and item["search"].get("measurable")
                and not _search.design_unread_at(item.get("scan"), item.get("search"))}
    try:
        quiet = json.loads((Path(quest_root) / UNREAD_QUIET).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        quiet = None
    if isinstance(quiet, dict) and quiet.get("code") == key and sorted(str(n) for n in quiet.get("names") or []) == same:
        out |= {str(k) for k in quiet.get("quiet") or []}
    return out


async def scan_design_unread(executor: Any, python: Any, quest_root: Path, module: str, entry: str, block: dict[str, Any],
                             cells: list[Any], *, deadline: float, env: dict[str, str] | None,
                             thresholds: dict[str, Any] | None, budget_s: float) -> dict[str, Any] | None:
    """After the coarse scan (``cells``, its settings' runs): at each alternative the search compares whose scan rows that
    finished read none of a design variable, and that FI did not already find quiet on this code for these design
    variables (:func:`_small_run_judged`), one search-kind call at a cell whose rows finished (the kind is the only
    difference). The calls share ``budget_s`` (the small run's time) within the search's time, each taking at most its
    share of what is left (:func:`core.small_run.call_time`), so a study whose alternatives have no design pays at most
    that once; the alternatives found quiet are kept for the same code and design variables (:data:`UNREAD_QUIET`). The
    record (``{"names", "code", "alternatives"}``, as :func:`core.small_run.design_reads` keeps it) when a search-kind
    call read a design variable no scan row there read (:func:`core.small_run.design_unread`), else ``None``. A call cut short, one there was no time for, or one that could
    not be made makes no claim."""
    from . import small_run as _small

    names = [str(v["name"]) for v in block.get("design_variables") or [] if isinstance(v, dict) and v.get("name")]
    if not names:
        return None
    try:
        levels = _search.compared_levels(block) or [{}]
    except _search.TooManyAlternatives:
        return None
    judged = _small_run_judged(quest_root, module, names)
    items = []
    pending: list[tuple[int, dict[str, Any], Any]] = []
    for i, level in enumerate(levels):
        mine = [c for c in cells if isinstance(getattr(c, "cell", None), dict)
                and all(_search._alike(c.cell.get(k), v) for k, v in level.items())]
        scan = _trials.design_read_facts([r for c in mine for r in c.rows if isinstance(r, dict)], names, finished=True)
        item: dict[str, Any] = {"alternative": dict(level), "settings": [c.key for c in mine], "scan": scan, "search": None}
        items.append(item)
        done = next((c for c in mine if any(isinstance(r, dict) and r.get("status") == "ok" for r in c.rows)), None)
        if scan["measurable"] and scan["never"] and done is not None and _search.level_key(level) not in judged:
            pending.append((i, item, done))
    whole = max(1.0, float(budget_s))
    until = min(deadline, time.monotonic() + whole)
    for made, (i, item, done) in enumerate(pending):
        # each call takes at most its share of the time left, never less than a floor (a quick one hands what it did not
        # use on)
        left = _small.call_time(until - time.monotonic(), len(pending) - made, whole)
        if left < 1:
            continue
        rows: list[dict[str, Any]] = []
        try:
            answer, _stderr, loaded = await _evaluate(
                executor, python, Path(quest_root), module, entry, dict(done.cell), runs=1, base_seed=0, timeout_s=left,
                env=env, thresholds=thresholds, name=f"design_read_{i}", in_each_run=_search.in_each_run(block) or None,
                reads=rows)
        except (OSError, KeyError, TypeError, ValueError):
            continue  # the check could not be made here: no claim
        if not loaded and not answer.get("stop"):
            item["search"] = _trials.design_read_facts(rows, names)
    try:
        key = _small.code_key(quest_root, module)
    except (OSError, ValueError):
        key = ""
    reads = {"names": names, "code": key, "alternatives": items}
    quiet = sorted({_search.level_key(item["alternative"]) for item in items
                    if isinstance(item.get("search"), dict) and item["search"].get("measurable")
                    and not _search.design_unread_at(item.get("scan"), item.get("search"))} | judged)
    if key and quiet:
        try:
            (Path(quest_root) / UNREAD_QUIET).parent.mkdir(parents=True, exist_ok=True)
            (Path(quest_root) / UNREAD_QUIET).write_text(
                json.dumps({"code": key, "names": names, "quiet": quiet}) + "\n", encoding="utf-8")
        except OSError:
            pass  # the calls are made again next time
    return reads if _small.design_unread(reads) else None


def _record_files(record: dict[str, Any], record_text: str) -> dict[str, str]:
    """FI's files as a saved record holds them (the paths are FI's own, never read from the record)."""
    ledger, best = (record.get("ledger") or {}).get("text"), (record.get("best") or {}).get("text")
    if not isinstance(ledger, str) or not isinstance(best, str):
        return {}
    return _files(ledger, best, record_text)


def restore(quest_root: Path, files: dict[str, str] | None = None) -> bool:
    """Put FI's own ledger and best-design file (and its record of them) back where a script changed or removed them.
    ``files`` is FI's copy from memory (:attr:`SearchRun.files`); without it, the record in ``.fi/optimisation/``.
    Only FI's own paths are ever written. ``True`` when one was put back."""
    quest_root = Path(quest_root)
    if files is None:
        try:
            record_text = (quest_root / RECORD).read_text(encoding="utf-8")
            record = json.loads(record_text)
        except (OSError, ValueError):
            return False
        files = _record_files(record, record_text) if isinstance(record, dict) else {}
    restored = False
    for rel in (LEDGER_PATH.as_posix(), BEST_PATH.as_posix(), RECORD.as_posix()):
        text = files.get(rel)
        if not isinstance(text, str):
            continue
        path = quest_root / rel
        try:
            current = path.read_bytes()
        except OSError:
            current = None
        if current != text.encode("utf-8"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
            restored = True
    return restored


def searches_itself(texts: dict[str, str]) -> list[str]:
    """What in the simulation's own code may search for a design (an optimiser imported or called): FI runs the search,
    so a simulation that searches inside ``run_cell`` would report the value of a design FI did not ask for. Solving an
    equation (``brentq``, ``fsolve``, ``root``, ``newton``) or fitting a curve is not listed. A physical model can
    minimise on its own (an equilibrium shape by its least energy), so this is a warning on the record, not a stop."""
    import ast

    optimisers = {"minimize", "minimize_scalar", "differential_evolution", "dual_annealing", "basinhopping", "shgo",
                  "direct", "brute"}
    packages = {"optuna", "skopt", "nevergrad", "hyperopt", "bayes_opt", "pyswarms", "deap"}
    found: list[str] = []
    for name, text in texts.items():
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in packages:
                        found.append(f"{name} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in packages:
                    found.append(f"{name} imports {node.module}")
                elif node.module.startswith("scipy.optimize"):
                    found += [f"{name} imports scipy.optimize.{a.name}" for a in node.names if a.name in optimisers]
            elif isinstance(node, ast.Attribute) and node.attr in optimisers:
                base = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                if base.endswith("optimize") or base in {"so", "opt", "sopt"}:
                    found.append(f"{name} calls {base}.{node.attr}")
    return list(dict.fromkeys(found))


def read(quest_root: Path) -> dict[str, Any] | None:
    """``results/best_design.json`` as FI wrote it (put back first if a script changed it), or ``None``."""
    restore(quest_root)
    try:
        data = json.loads((Path(quest_root) / BEST_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _mean_values(rows: list[dict[str, Any]], errors: Any = ()) -> dict[str, Any]:
    """Each returned quantity averaged over the runs. A plain number gives a number; a quantity returned per value of what
    each run compares inside it (``{level key: number}``) is averaged per key and stays a mapping (the harness gives every
    run the same keys, so none is left out). A name in ``errors`` (the objective's own error, which FI's search keeps,
    :func:`core.optimise_search.error_names`) is each run's standard error: the mean's is sqrt(sum e^2) / R."""
    errors = {str(e) for e in errors or ()}
    names = set.intersection(*(set(r.get("values") or {}) for r in rows)) if rows else set()
    out: dict[str, Any] = {}
    for name in sorted(names):
        parts = [r["values"][name] for r in rows]
        if isinstance(parts[0], dict):
            keys = [k for k in parts[0] if all(isinstance(p, dict) and k in p for p in parts)]
            out[name] = {k: (_search.error_of_mean([p[k] for p in parts]) if name in errors
                             else sum(float(p[k]) for p in parts) / len(parts)) for k in keys}
        elif name in errors:
            out[name] = _search.error_of_mean(parts)
        else:
            out[name] = sum(float(p) for p in parts) / len(parts)
    return out


async def _evaluate(executor: Any, python: Any, quest_root: Path, module: str, entry: str, cell: dict[str, Any], *,
                    runs: int, base_seed: int, timeout_s: int, env: dict[str, str] | None,
                    thresholds: dict[str, Any] | None, seed_key: str = "", name: str = "eval",
                    outside: Any = None, in_each_run: dict[str, list[Any]] | None = None,
                    reads: list[dict[str, Any]] | None = None, errors: Any = (),
                    first: int = 0) -> tuple[dict[str, Any], str, str]:
    """One design, in a process of its own through FI's harness: ``(answer for the search, stderr, load error)``. The
    answer's ``trials`` holds each run's own values (in trial order), beside their mean in ``values``. ``seed_key`` picks
    another family of seeds (the check at finer settings uses seeds the search never used). ``name``: the files of this
    evaluation, and ``outside``: the executor several evaluations at once share, with the harness already written
    (:func:`evaluate_many`). ``reads``: when given, each run's record of what the code asked of its cell is added to it
    (:func:`core.trial_runner.design_read_facts` reads them); the answer is the same either way. ``errors``: the names
    whose mean over the runs is the error of a mean (:func:`_mean_values`). ``first``: where in the family the seeds start,
    for runs that must not repeat earlier runs of the same family. The code is still given runs 0, 1, ...: a simulation
    may share its work out by the run number, and must do the same work here."""
    work = quest_root / WORK_DIR
    work.mkdir(parents=True, exist_ok=True)
    spec, out = work / f"{name}.json", work / f"{name}.out.jsonl"
    out.unlink(missing_ok=True)
    trials = [{"trial": t, "seed": None if entry == "run_cell"
               else _trials.trial_seed(base_seed, seed_key, max(0, first) + t)}
              for t in range(1 if entry == "run_cell" else max(1, runs))]
    nonce = _sha(f"optimise|{time.time_ns()}|{id(trials)}".encode())[:24]
    # The values each run compares inside it are given whole, as the scan and the timing give them, and the run may return
    # a number per value (core/in_run.py::read_returned).
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    spec.write_text(json.dumps({"module": module, "entry": entry,
                                "cell": {**cell, **inside}, "kind": "search",
                                "levels": _in_run.levels_json(_in_run.level_cells(inside)), "trials": trials,
                                "nonce": nonce, "thresholds": dict(thresholds or {})}, default=str), encoding="utf-8")
    if outside is None:
        # Fresh for every evaluation: nothing an earlier evaluation wrote there is run.
        (quest_root / _trials.HARNESS_PATH).write_text(_trials.HARNESS_SOURCE, encoding="utf-8")
    started = time.monotonic()
    # From a copy of code/ outside the quest folder (core/outside_run.py), as every cell of the study runs.
    result = await (outside or _outside.OutsideExecutor(executor, quest_root)).execute(
        [str(python), _trials.HARNESS_PATH.as_posix(), spec.relative_to(quest_root).as_posix(),
         out.relative_to(quest_root).as_posix()],
        cwd=quest_root, timeout_s=max(1, math.ceil(timeout_s)), env=env,
    )
    elapsed = round(time.monotonic() - started, 4)
    stderr = getattr(result, "stderr", "") or ""
    if getattr(result, "timed_out", False):
        # Cut off by the search's clock: not a failed design, and not counted.
        return {"stop": "time", "elapsed_s": elapsed}, stderr, ""
    try:
        lines = out.read_text(encoding="utf-8").splitlines() if out.is_file() else []
    except OSError:
        lines = []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("nonce") == nonce:  # else not written by the harness FI started for this design
            rows.append(row)
    answer, load_error = answer_of(rows, trials, elapsed_s=elapsed, errors=errors, reads=reads,
                                   returncode=f"exit code {getattr(result, 'returncode', '?')}")
    return answer, stderr, load_error


def answer_of(written: list[dict[str, Any]], trials: list[dict[str, Any]], *, elapsed_s: float, errors: Any = (),
              reads: list[dict[str, Any]] | None = None, returncode: str = "") -> tuple[dict[str, Any], str]:
    """``(answer for the search, load error)`` from the rows a harness wrote for one design (:func:`_evaluate`, and
    core/search_workers.py, whose process goes on to the next design)."""
    elapsed = elapsed_s
    reported: dict[int, dict[str, Any]] = {}
    twice: set[int] = set()
    for row in written:
        if reads is not None and isinstance(row.get("trial"), int):
            seen = {k: row[k] for k in ("status", "read", "tested", "read_all", "unknown_reads") if k in row}
            if seen not in reads:  # one of each kind is enough (design_read_facts reads any and all of them)
                reads.append(seen)
        if row.get("load_error"):
            why = f"the simulation could not be loaded ({row['load_error']})"
            return {"failed": why, "elapsed_s": elapsed}, why
        if isinstance(row.get("trial"), int):
            if row["trial"] in reported:
                twice.add(row["trial"])
            reported.setdefault(row["trial"], row)
    rows = []
    for t in trials:
        row = reported.get(t["trial"])
        if row is None:
            why = f"the evaluation's process stopped ({returncode}) before it reported"
            # Stopped from outside (memory, a kill) as often as by the design: not an answer a resume may take again.
            return {"failed": why, "elapsed_s": elapsed, "process": True}, ""
        if t["trial"] in twice:
            return {"failed": "a run of this design was reported more than once", "elapsed_s": elapsed, "process": True}, ""
        if row.get("status") != "ok" or row.get("seed") != t["seed"]:
            why = str(row.get("reason") or "the reported seed is not the one FI gave") if row.get("status") != "ok" \
                else "the reported seed is not the one FI gave"
            return {"failed": why, "elapsed_s": elapsed}, ""
        rows.append(row)
    return {"values": _mean_values(rows, errors), "trials": [dict(r.get("values") or {}) for r in rows],
            "elapsed_s": elapsed}, ""


async def search_entry_returns_objective(
    executor: Any, python: Any, quest_root: Path, module: str, block: dict[str, Any], cell: dict[str, Any], *,
    timeout_s: int, env: dict[str, str] | None, thresholds: dict[str, Any] | None, log: Any = None,
) -> str:
    """After a repair of the simulation: ``""`` when the search's own evaluation of one design (:func:`_evaluate`, with the
    function the search calls, :func:`core.trial_runner.study_entry`) gives a reply the search reads an objective from
    (:func:`core.optimise_search.judge` finds the objective in it), else a plain sentence. ``""`` also when the evaluation
    failed or did not finish (judged by the runs that follow)."""
    entry = _trials.study_entry(_trials.entries(quest_root / module))
    if not entry:
        return ""
    answer, _stderr, load_error = await _evaluate(executor, python, quest_root, module, entry, dict(cell), runs=1, base_seed=0,
                                                  timeout_s=timeout_s, env=env, thresholds=thresholds, name="entry_check",
                                                  in_each_run=_search.in_each_run(block) or None)
    values = answer.get("values") if isinstance(answer, dict) else None
    if load_error or not isinstance(values, dict):
        if log is not None:
            log.warning("[execute] the repaired code was not judged on the search's baseline design: its own evaluation "
                        "gave no result (%s)", load_error or (answer.get("failed") if isinstance(answer, dict) else None)
                        or ("it ran out of time" if isinstance(answer, dict) and answer.get("stop") else "no reason given"))
        return ""
    quantity = str(block["objective"]["quantity"])
    if quantity in values:
        return ""
    return (f"the repaired code no longer returns the study's results: {entry}() on the search's baseline design returned "
            f"{', '.join(sorted(map(str, values))[:8]) or 'nothing'}, not the objective `{quantity}`")


async def design_response(
    executor: Any, python: Any, quest_root: Path, module: str, block: dict[str, Any], *,
    timeout_s: int, env: dict[str, str] | None, thresholds: dict[str, Any] | None, log: Any = None,
    notes: list[str] | None = None,
) -> dict[str, Any] | None:
    """What the study's entry returns on two different designs, each called as the search calls it
    (:func:`core.optimise_search.cell_of`, :func:`_evaluate`): the plan's baseline and the first design of FI's fixed spread
    over the declared ranges that is not the baseline (:func:`core.optimise_search.sizing_designs`, the same on every run).
    ``{"quantity": name, "values": [the objective on the baseline, on the other], "numbers": [each reply's numbers by
    path, ``{"m[1].left": 2.0}``]}``;
    ``None`` when there is no entry, no second design, or either evaluation did not return the objective (judged by the runs
    that follow). A code that returns the same numbers on both designs is blind to the design: a search over it finds nothing
    (:func:`core.finding_repair.design_blind` compares before and after a repair)."""
    entry = _trials.study_entry(_trials.entries(quest_root / module))
    if not entry:
        return None
    base = block["baseline"]["values"]
    designs = _search.sizing_designs(block)
    other = next((d for d in designs[1:] if _search._design_key(d) != _search._design_key(base)), None)
    if other is None:
        return None
    quantity = str(block["objective"]["quantity"])
    replies: list[dict[str, Any]] = []
    # In a throwaway copy of the quest: the harness's files, the study's own files and its shared cache stay out of the quest.
    with _outside.observation_copy(quest_root, notes=notes, log=log) as work:
        for number, design in enumerate((dict(base), other)):
            answer, _stderr, load_error = await _evaluate(
                executor, python, work, module, entry, _search.cell_of(block, design), runs=1, base_seed=0,
                timeout_s=timeout_s, env=env, thresholds=thresholds, name=f"design_response{number}",
                in_each_run=_search.in_each_run(block) or None)
            got = answer.get("values") if isinstance(answer, dict) else None
            if load_error or not isinstance(got, dict) or quantity not in got:
                if log is not None:
                    log.info("[code_review] the study's entry was not measured on design %d of 2 (%s)", number + 1,
                             load_error or "it did not return the objective")
                return None
            replies.append(got)
    numbers = [_leaves(r) for r in replies]
    return {"quantity": quantity,
            "values": [r[quantity] if isinstance(r.get(quantity), (int, float)) else None for r in replies],
            "numbers": numbers}


def _leaves(value: Any, path: str = "") -> dict[str, float]:
    """Every number a returned value holds, by its path (``m[1].left``: dict keys and list indices); a NaN or an infinity is
    kept as it is, for the reader to see that it is not a finite number. Booleans and text are not numbers."""
    if isinstance(value, bool):
        return {}
    if isinstance(value, (int, float)):
        return {path: float(value)}
    out: dict[str, float] = {}
    if isinstance(value, dict):
        for k in sorted(value, key=str):
            out.update(_leaves(value[k], f"{path}.{k}" if path else str(k)))
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            out.update(_leaves(item, f"{path}[{i}]"))
    return out



#: The share of a search's time FI may use to find out whether processes can be shared, when the sizing did not
#: (core/search_workers.py ``measure``), and at its end to evaluate the last design of every shared process again.
SHARED_CHECK_SHARE = 0.05


def workers_sample(block: dict[str, Any]) -> list[dict[str, Any]]:
    """The designs FI evaluates both ways before a search's designs share processes: the first of its fixed spread over the
    declared ranges, the starting design among them, each at another alternative of the comparison (something kept for one
    setting and used for another shows only between two settings), as the search calls them."""
    try:
        levels = _search.compared_levels(block) or [{}]
        designs = _search.sizing_designs(block)[:_workers.COMPARED]
        return [_search.cell_of(_search.level_block(block, level) if level else block, design)
                for design, level in zip(designs, (levels[k * len(levels) // len(designs)] for k in range(len(designs))))]
    except (KeyError, TypeError, ValueError, IndexError):
        return []


class LevelClock:
    """The time each alternative of a comparison may search (core/optimise_search.py ``compare``): the alternatives run
    one after another, and each is given an even share of the time left when it starts, so the first one never takes the
    whole limit and leaves the others none. Time an alternative does not use (it ended on its budget, or was found the
    same as the first) goes to the ones after it. Work done once for every alternative (the coarse scan, the check of the
    shared processes) is in nobody's share (:meth:`after_shared_work`), though it runs while the first one is asked for.
    Without a compared condition the one search has the whole limit."""

    def __init__(self, deadline: float, levels: int) -> None:
        self.deadline, self.levels = deadline, max(1, int(levels))
        self.ends: dict[str, float] = {}
        self.current = ""
        self.pending: float | None = None

    def until(self, level: Any, now: float | None = None, probe: bool = False) -> float:
        """The time (``time.monotonic``) by which a design of the alternative ``level`` stops being evaluated. A
        ``probe`` (a design of an earlier alternative the comparison asks for before it searches the next one) is in the
        time of the alternative it is asked for: the next one's share, opened here and kept for it."""
        key = json.dumps(level or {}, sort_keys=True, default=str)
        now = time.monotonic() if now is None else now
        if key not in self.ends:
            end = self.pending if self.pending is not None else self._share(now)
            self.pending = None
            self.ends[key], self.current = end, key
            return min(self.deadline, end)
        end = self.ends[self.current]
        if probe and now >= end and len(self.ends) < self.levels:
            if self.pending is None:
                self.pending = self._share(now)
            end = self.pending
        return min(self.deadline, end)

    def after_shared_work(self, now: float | None = None) -> None:
        """Give the alternative being searched its even share anew, of the time left now: what ran since its share was
        opened was for every alternative."""
        if self.current in self.ends:
            now = time.monotonic() if now is None else now
            self.ends[self.current] = now + max(0.0, self.deadline - now) / max(1, self.levels - len(self.ends) + 1)

    def _share(self, now: float) -> float:
        return now + max(0.0, self.deadline - now) / max(1, self.levels - len(self.ends))


def _probe(requests: list[Any]) -> bool:
    """Whether ``requests`` are a comparison's probes (designs asked for to compare alternatives, not to search one)."""
    return bool(requests) and all(isinstance(r, dict) and r.get("stage") == "probe" for r in requests)


class EvaluationPool:
    """Designs that do not depend on each other's answers, up to ``at_once`` at the same time, each in a process of its
    own exactly as :func:`_evaluate` runs one (the same seeds, so the answers are those of one after another). A design
    joins the pool the moment it is submitted and a place frees up the moment another finishes: nothing waits for the
    slowest design of a group. :meth:`submit` starts a design, :meth:`wait` returns the ones that have finished, and
    :meth:`close` waits for the rest and clears the shared folder (the locks and temporary files a design stopped for its
    time left there, :meth:`core.outside_run.OutsideExecutor.settle`). A design not started before ``deadline`` is
    answered ``{"stop": "time"}``. ``on_done(id, answer, load error)`` is called as each one finishes (its journal line,
    the progress), so a long run keeps what it finished if the quest is stopped."""

    def __init__(self, executor: Any, python: Any, quest_root: Path, module: str, entry: str, *, at_once: int, runs: int,
                 base_seed: int, deadline: float, env: dict[str, str] | None, thresholds: dict[str, Any] | None,
                 seed_key: str = "", on_done: Any = None, log: Any = None, gate: Any = None,
                 in_each_run: dict[str, list[Any]] | None = None, reads: list[dict[str, Any]] | None = None,
                 errors: Any = (), workers: Any = None):
        self.workers = workers  # processes that stay open (core/search_workers.py), instead of one for each design
        self.executor, self.python, self.quest_root = executor, python, quest_root
        self.errors = tuple(errors or ())  # the names whose mean over the runs is the error of a mean (``_evaluate``)
        self.in_each_run = in_each_run
        self.reads = reads  # what the code asked of each design's cell, when the caller keeps it (``_evaluate``)
        self.module, self.entry, self.runs, self.base_seed = module, entry, runs, base_seed
        self.deadline, self.thresholds, self.seed_key, self.on_done = deadline, thresholds, seed_key, on_done
        (quest_root / _trials.HARNESS_PATH).write_text(_trials.HARNESS_SOURCE, encoding="utf-8")
        self.outside = _outside.OutsideExecutor(executor, quest_root, log=log)
        self.log = log
        # Fewer at once when the memory would not hold them. A search passes the one gate it shares by all its batches, so
        # the size measured by the batches before is kept; a gate made here starts again from nothing.
        self.gate = gate if gate is not None else _execution.SettingsGate(max(1, at_once), log=log)
        self.outside.meter = self.gate.note
        # Each process its share of the cores: of the quest's share in a fleet.
        self.env = _execution.threads_beside(env, max(1, at_once), _execution.quest_cores(executor))
        self.work = quest_root / WORK_DIR
        self.tasks: dict[asyncio.Task, Any] = {}
        self.serial = 0

    def submit(self, ident: Any, cell: dict[str, Any]) -> None:
        self.serial += 1
        name = f"eval{self.serial}"
        task = asyncio.ensure_future(self._one(ident, name, cell))
        self.tasks[task] = ident

    async def _one(self, ident: Any, name: str, cell: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
        if self.workers is not None:
            left = self.deadline - time.monotonic()
            try:
                shared = (await self.workers.evaluate(cell, left_s=left, seed_key=self.seed_key, name=name) if left > 0
                          else ({"stop": "time"}, "", ""))
            except Exception as exc:  # noqa: BLE001 -- as below: one design's trouble is its answer
                shared = {"failed": f"FI could not run this design ({type(exc).__name__}: {exc})"[:300]}, "", ""
            if self.on_done is not None:
                self.on_done(ident, shared[0], shared[2])
            return shared
        async with self.gate.slot():
            left = self.deadline - time.monotonic()
            if left <= 0:
                got: tuple[dict[str, Any], str, str] = ({"stop": "time"}, "", "")
            else:
                try:
                    got = await _evaluate(self.executor, self.python, self.quest_root, self.module, self.entry, cell,
                                          runs=self.runs, base_seed=self.base_seed, timeout_s=left, env=self.env,
                                          thresholds=self.thresholds, seed_key=self.seed_key, name=name,
                                          outside=self.outside, in_each_run=self.in_each_run, reads=self.reads,
                                          errors=self.errors)
                except Exception as exc:  # noqa: BLE001 -- one design's trouble (a file it could not write) is its answer
                    got = {"failed": f"FI could not run this design ({type(exc).__name__}: {exc})"[:300]}, "", ""
                finally:
                    for left_over in (self.work / f"{name}.json", self.work / f"{name}.out.jsonl"):
                        left_over.unlink(missing_ok=True)
            if self.on_done is not None:
                self.on_done(ident, got[0], got[2])
            return got

    @property
    def running(self) -> int:
        return len(self.tasks)

    async def wait(self) -> list[tuple[Any, tuple[dict[str, Any], str, str]]]:
        """The designs that finished, ``[(id, (answer, stderr, load error))]``: waits until there is one (at least one
        design must be running)."""
        if not self.tasks:
            return []
        done, _pending = await asyncio.wait(list(self.tasks), return_when=asyncio.FIRST_COMPLETED)
        out = []
        for task in [t for t in self.tasks if t in done]:  # in the order they were submitted
            out.append((self.tasks.pop(task), task.result()))
        return out

    async def close(self, discard: bool = False) -> list[tuple[Any, tuple[dict[str, Any], str, str]]]:
        """Every design still running, waited for and returned; then the shared folder is cleared. With ``discard`` (the
        search no longer wants them, or the quest was stopped) the designs still running are not waited for: their
        processes are stopped first, then the folder is cleared."""
        out = []
        try:
            while self.tasks and not discard:
                out.extend(await self.wait())
        finally:
            running = list(self.tasks)  # only left when discarding, or when the wait itself was cut short
            for task in running:
                task.cancel()
            try:
                for task, ended in zip(running, await asyncio.gather(*running, return_exceptions=True)):
                    if isinstance(ended, BaseException) and not isinstance(ended, asyncio.CancelledError):
                        # a real fault of a design's run, not the stop we asked for: say so once, with what it was
                        (getattr(self, "log", None) or logging.getLogger(__name__)).warning(
                            "[optimise] a design that was running when the search stopped failed: %s: %s",
                            type(ended).__name__, str(ended)[:300])
            finally:
                self.tasks.clear()
                await self.outside.settle()
        return out


async def evaluate_many(executor: Any, python: Any, quest_root: Path, module: str, entry: str,
                        cells: list[dict[str, Any]], *, at_once: int, runs: int, base_seed: int, deadline: float,
                        env: dict[str, str] | None, thresholds: dict[str, Any] | None,
                        seed_key: str = "", on_done: Any = None, log: Any = None,
                        gate: Any = None,
                        in_each_run: dict[str, list[Any]] | None = None,
                        reads: list[dict[str, Any]] | None = None,
                        errors: Any = (), workers: Any = None) -> list[tuple[dict[str, Any], str, str]]:
    """Designs that do not depend on each other's answers, up to ``at_once`` at the same time, each in a process of its
    own exactly as :func:`_evaluate` runs one (the same seeds, so the answers are those of one after another):
    ``[(answer, stderr, load error)]`` in the order of ``cells``. A design not started before ``deadline`` is answered
    ``{"stop": "time"}``. ``on_done(k, answer, load error)`` is called as each one finishes (its journal line, the
    progress), so a long batch keeps what it finished if the quest is stopped."""
    if len(cells) <= 1 or at_once <= 1:
        out = []
        for cell in cells:
            left = deadline - time.monotonic()
            got = (({"stop": "time"}, "", "") if left <= 0 else
                   await workers.evaluate(cell, left_s=left, seed_key=seed_key) if workers is not None else
                   await _evaluate(executor, python, quest_root, module, entry, cell, runs=runs, base_seed=base_seed,
                                   timeout_s=left, env=env, thresholds=thresholds, seed_key=seed_key,
                                   in_each_run=in_each_run, reads=reads, errors=errors))
            if on_done is not None:
                on_done(len(out), got[0], got[2])
            out.append(got)
        return out
    pool = EvaluationPool(executor, python, quest_root, module, entry, at_once=at_once, runs=runs, base_seed=base_seed,
                          deadline=deadline, env=env, thresholds=thresholds, seed_key=seed_key, on_done=on_done, log=log,
                          gate=gate, in_each_run=in_each_run, reads=reads, errors=errors, workers=workers)
    for k, cell in enumerate(cells):
        pool.submit(k, cell)
    answers: dict[int, tuple[dict[str, Any], str, str]] = {}
    for ident, got in await pool.close():
        answers[ident] = got
    return [answers[k] for k in range(len(cells))]


def _read_journal(path: Path, key: str, space: Any) -> tuple[dict[str, dict[str, Any]], float, list[Any]]:
    """The answers a stopped search of ``key`` had (keyed as the replay is), the seconds its evaluations took, and the last
    designs of its shared processes that were still to be evaluated again (:func:`core.search_workers.unchecked`). A
    journal of another key (other code, plan or seed) is not this search's: nothing is taken from it."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}, 0.0, []
    try:
        head = json.loads(lines[0]) if lines else None
    except ValueError:
        head = None
    if not isinstance(head, dict) or head.get("key") != key:
        return {}, 0.0, []
    answers: dict[str, dict[str, Any]] = {}
    seconds = 0.0
    shared: list[Any] = []
    for line in lines[1:]:
        try:
            row = json.loads(line)
        except ValueError:
            continue  # the line being written when the search stopped
        if isinstance(row, dict) and "process" in row:
            shared.append(row)
            continue
        if not (isinstance(row, dict) and isinstance(row.get("design"), dict) and isinstance(row.get("reply"), dict)):
            continue
        try:
            at = _replay_key(space, row["design"], row.get("level"))
        except (KeyError, TypeError, ValueError):
            continue
        answers[at] = row["reply"]
        if isinstance(row["reply"].get("elapsed_s"), (int, float)):
            seconds += float(row["reply"]["elapsed_s"])
    return answers, seconds, _workers.unchecked(shared)


def _replay_key(space: Any, design: dict[str, Any], level: dict[str, Any] | None) -> str:
    """What an evaluation already answered is found by: the design, and the alternative it was evaluated under when the
    study compares named alternatives (the same design is another evaluation under each of them)."""
    return f"{_search.level_key(level)}|{space.key(space.canonical(design))}"


def _recorded_answers(ledger_text: str, block: dict[str, Any]
                      ) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """What an earlier search's ledger answered, as the search reads it: ``(evaluations by :func:`_replay_key`, the coarse
    scan's rows by alternative, the evaluation rows in order)``. An answer is the objective, the limits and the plan's
    named results as the simulation gave them, or the reason a design failed."""
    space = _search.Space(block["design_variables"])
    quantity = str(block["objective"]["quantity"])
    replay: dict[str, dict[str, Any]] = {}
    scan_seen: dict[str, list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    for line in ledger_text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get("event") != "evaluation" or not isinstance(row.get("design"), dict):
            continue
        answer: dict[str, Any] = ({"values": {quantity: row["objective"], **(row.get("constraints") or {}),
                                              **(row.get("results") if isinstance(row.get("results"), dict) else {})}}
                                  if row.get("status") == "ok" else {"failed": str(row.get("reason") or "failed")})
        answer["elapsed_s"] = row.get("elapsed_s")
        if row.get("stage") == "scan":
            scan_seen.setdefault(_search.level_key(row.get("level")), []).append(
                {"design": row["design"], "values": answer.get("values"), "reason": answer.get("failed", ""),
                 "elapsed_s": row.get("elapsed_s")})
        else:
            try:
                replay[_replay_key(space, row["design"], row.get("level"))] = answer
            except (KeyError, TypeError, ValueError):
                continue
            rows.append({**row, "answer": answer})
    return replay, scan_seen, rows


def _only_files_changed(record: Any, inputs: Any) -> list[str]:
    """The files that changed since ``record`` was made, when nothing else did (the plan's block, the seed, the entry, the
    thresholds, the rounds, the stops, FI's own code): only then are the record's designs run again at once on the code
    as it is now, and the search takes those answers. Empty when anything else changed, or the record cannot say."""
    if not (isinstance(record, dict) and _reuse.is_current(record, "search") and inputs.complete):
        return []
    block = record.get("reuse") or {}
    old = block.get("inputs") if isinstance(block.get("inputs"), dict) else None
    if old is None or not block.get("complete", True) or block.get("opened_left_out"):
        return []
    files = set(old.get("files") or {}) | set(inputs.files)
    names = inputs.changed(old)
    return names if names and all(n in files for n in names) else []


def _answered(replay: dict[str, dict[str, Any]], space: Any, request: dict[str, Any],
              alone: bool = False) -> dict[str, Any] | None:
    """The answer ``replay`` holds for the design ``request`` asks, if any: a record's (a continued search), a stopped
    search's journal, or one run again after a repair. One run again after a repair (``_cell``) answers only the very cell
    it was run at, and one run in a pool (``_pooled``) never a design the search runs ``alone``."""
    if space is None or not isinstance(request.get("design"), dict):
        return None
    got = replay.get(_replay_key(space, request["design"], request.get("level")))
    if got is None or "_cell" not in got:
        return got
    if got["_cell"] != request.get("cell") or (alone and got.get("_pooled")):
        return None
    return {k: v for k, v in got.items() if k not in ("_cell", "_pooled")}


def _read_names(block: dict[str, Any], protocol: dict[str, Any], design: dict[str, Any] | None = None) -> set[str]:
    """The returned values a search's ledger row keeps: the objective, each limited quantity, the plan's named results."""
    return ({str(block["objective"]["quantity"])} | {str(c["quantity"]) for c in block.get("constraints") or []}
            | set(watched_results(protocol, design)))


def same_answer(old: dict[str, Any], new: dict[str, Any], names: Any = ()) -> str:
    """Empty when ``new`` (a design evaluated on the code as it is now) gives the answer ``old`` recorded: the same
    failure for the same reason, or every value the record holds exactly the same (two not-a-numbers are the same; a
    true/false is never a number), and no value of ``names`` (what the search's row keeps) that the record lacks; else
    what differs. Exactly, not within a tolerance: the same code path on the same seeds gives the same bits, and the
    smallest change can reorder two designs or move one across a limit."""
    if "failed" in old or "failed" in new or "values" not in new:
        if "failed" in old and "failed" in new and str(old["failed"]) == str(new["failed"]):
            return ""
        return (f"recorded {'a failure (' + str(old['failed']) + ')' if 'failed' in old else 'an answer'}, now "
                f"{new.get('failed') or 'an answer'}")[:200]
    for name, x in (old.get("values") or {}).items():
        y = (new.get("values") or {}).get(name)
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            if type(x) is not type(y) or x != y:
                return f"{name}: {x!r} -> {y!r}"[:200]
            continue
        if math.isnan(x) and math.isnan(y):
            continue
        if x != y:
            return f"{name}: {x!r} -> {y!r}"
    for name in sorted(str(n) for n in names):
        # A value the repaired code now returns that the record does not hold (a result the repair added) is a change.
        if name in (new.get("values") or {}) and name not in (old.get("values") or {}):
            return f"{name}: not returned -> {new['values'][name]!r}"[:200]
    return ""


def _journal(path: Path, design: dict[str, Any], reply: dict[str, Any], level: dict[str, Any] | None = None) -> None:
    _journal_row(path, {"design": design, "reply": reply, **({"level": level} if level else {})})


def _journal_row(path: Path, row: dict[str, Any]) -> None:
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    except OSError:
        pass  # the journal only saves time on a resume; the search goes on without it


def _fmt_pace(per_minute: float) -> str:
    return f"{per_minute:.0f}" if per_minute >= 10 else f"{per_minute:.2g}"


async def _drive(executor: Any, python: Any, quest_root: Path, spec: dict[str, Any], *, timeout_s: int,
                 env: dict[str, str] | None) -> dict[str, Any]:
    """One step of a library's method, in the quest's own Python (where the library is, or is not, installed)."""
    work = quest_root / WORK_DIR
    spec_path, out = work / "drive.json", work / "drive.out.json"
    out.unlink(missing_ok=True)
    nonce = _sha(f"drive|{time.time_ns()}".encode())[:24]
    spec_path.write_text(json.dumps({**spec, "nonce": nonce}), encoding="utf-8")
    # FI's own search code, fresh for every step: nothing an evaluation wrote there is run.
    (quest_root / SEARCH_SOURCE).write_text(Path(_search.__file__).read_text(encoding="utf-8"), encoding="utf-8")
    result = await _outside.OutsideExecutor(executor, quest_root).execute(
        [str(python), SEARCH_SOURCE.as_posix(), "--drive", spec_path.relative_to(quest_root).as_posix(),
         out.relative_to(quest_root).as_posix()],
        cwd=quest_root, timeout_s=max(1, math.ceil(timeout_s)), env=env,
    )
    try:
        reply = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tail = (getattr(result, "stderr", "") or "").strip()[-300:]
        return {"error": f"the method's step did not answer (exit code {getattr(result, 'returncode', '?')}){': ' + tail if tail else ''}"}
    if not isinstance(reply, dict) or reply.get("nonce") != nonce:
        return {"error": "the method's answer was not the one FI asked for"}
    reply.pop("nonce", None)
    return reply


#: The stop each of a search's stops hands back (``evaluations.stopped_because``), by the argument that arms it.
_STOP_REASONS = {"stop_flat": "flat_objective", "stop_stepped": "stepped_objective", "stop_unchanged": "scan_unchanged",
                 "stop_unread": "design_unread"}


def _keys(quest_root: Path, simulate: Path, block: dict[str, Any], base: int, entry: str, thresholds: Any,
          rounds: list[dict[str, Any]], **stops: bool) -> dict[str, frozenset[str]]:
    """``{key: the stops the record must not have stopped on}`` of the searches a record of which is this search
    (:meth:`core.reuse_key.Inputs.stop_variants`): the key with the stops as they are (nothing to rule out), and the key
    with a stop that is off now turned on, when the search the record holds did not stop on it."""
    return _run_inputs(quest_root, block, base, entry, thresholds, rounds, stops.get("stop_flat", True),
                       stops.get("stop_stepped", True), stops.get("stop_unchanged", True),
                       stops.get("stop_unread", True)).stop_variants()


def _kept(quest_root: Path, record: Any, record_text: str, key: str | dict[str, frozenset[str]], *, frozen: bool,
          timeout_s: int | None) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str]] | None:
    """``(best design, ledger rows, files)`` of the search FI's record holds, when :func:`run_search` uses it instead of
    searching again: the record is of this search (``key``, or one of :func:`_keys` and not stopped by the stop that key
    arms; any, for a ``frozen`` study's confirm run), it found a design (one evaluation that worked), its coarse scan's
    trials are on disk, and it did not stop for failures. A search the clock stopped stands for the same limit (an
    analysis repair), not a longer one (``timeout_s``; ``None``: not asked)."""
    keys = {key: frozenset()} if isinstance(key, str) else key
    if not (isinstance(record, dict) and ((record.get("key") in keys and _reuse.is_current(record, "search")
                                           and not (record.get("reuse") or {}).get("opened_left_out")) or frozen)):
        return None  # a record an older FI wrote is read by its own rule only for a frozen study (run_search)
    files = _record_files(record, record_text)
    rows = [json.loads(line) for line in files.get(LEDGER_PATH.as_posix(), "").splitlines() if line.strip()]
    try:
        best = json.loads(files.get(BEST_PATH.as_posix(), ""))
    except ValueError:
        best = None
    scan_there = _scan_there(quest_root, record, frozen)
    worked = any(r.get("event") == "evaluation" and r.get("status") == "ok" for r in rows)
    stopped = ((best or {}).get("evaluations") or {}).get("stopped_because")
    limit = ((best or {}).get("time") or {}).get("limit_seconds")
    timely = stopped != "time" or timeout_s is None or (isinstance(limit, (int, float)) and int(timeout_s) <= limit)
    if not frozen and stopped in keys.get(record.get("key"), frozenset()):
        return None  # it stopped on a stop that is off now: with it off, the search would have gone on
    if isinstance(best, dict) and worked and scan_there and (frozen or (stopped not in _NOT_REUSED and timely)):
        return best, rows, files
    return None


def kept_search(quest_root: Path, module: str, protocol: dict[str, Any], *, base_seed: int,
                stop_flat: bool = True, stop_stepped: bool = True, stop_unchanged: bool = True,
                stop_unread: bool = False) -> dict[str, Any] | None:
    """The best-design record of the search FI already ran for this simulation and plan, as :func:`run_search` would use
    it instead of searching again (the same key: the simulation's code and inputs, the plan's block, the seed, the
    thresholds, the stops, and the evaluations and targets of the rounds FI asked it to go on for, read from
    ``continue.json`` as :func:`run_search` reads them), with the time limit it stood for not asked (the caller compares
    it); ``None`` when there is none. A change to the simulation's code or a round's evaluations or target changes the
    key, so its record is not this one: the record of the search before it was continued is not the continued search.
    The stops default as :func:`run_search`'s do (the coarse scan's check of the reads off), so a record either writes
    the other finds."""
    quest_root = Path(quest_root)
    raw_block = block_of(protocol)
    block = _plan.normalize(raw_block)[0] if raw_block is not None else None
    if block is None:
        return None
    rounds = read_rounds(quest_root, block)
    simulate = quest_root / module
    entry = _trials.study_entry(_trials.entries(simulate))
    if not entry:
        return None
    thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None
    keys = _keys(quest_root, simulate, block, int(base_seed), entry, thresholds, rounds, stop_flat=stop_flat,
                 stop_stepped=stop_stepped, stop_unchanged=stop_unchanged, stop_unread=stop_unread)
    try:
        record_text = (quest_root / RECORD).read_text(encoding="utf-8")
        record = json.loads(record_text)
    except (OSError, ValueError):
        return None
    kept = _kept(quest_root, record, record_text, keys, frozen=False, timeout_s=None)
    return kept[0] if kept is not None else None


def started_search(quest_root: Path, module: str, protocol: dict[str, Any], *, base_seed: int,
                   stop_flat: bool = True, stop_stepped: bool = True, stop_unchanged: bool = True,
                   stop_unread: bool = False) -> int:
    """How many evaluations a search of this simulation and plan that stopped before its end holds in its journal
    (:data:`JOURNAL`), as :func:`run_search` would take them when it goes on: the same key (the simulation's code and
    inputs, the plan's block, the seed, the thresholds, the stops and the rounds, as :func:`kept_search` builds it). ``0``
    when there is none, or the journal is of another search."""
    quest_root = Path(quest_root)
    raw_block = block_of(protocol)
    block = _plan.normalize(raw_block)[0] if raw_block is not None else None
    if block is None or not isinstance(block.get("evaluation_budget"), dict):
        return 0
    simulate = quest_root / module
    entry = _trials.study_entry(_trials.entries(simulate))
    if not entry:
        return 0
    thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None
    try:
        key = _run_key(quest_root, simulate, block, int(base_seed), entry, thresholds, read_rounds(quest_root, block),
                       stop_flat, stop_stepped, stop_unchanged, stop_unread)
        return len(_read_journal(quest_root / JOURNAL, key, _search.Space(block["design_variables"]))[0])
    except (KeyError, TypeError, ValueError):
        return 0


def _same_study(record: dict[str, Any], study: Any) -> list[str] | None:
    """Whether a frozen study's kept search was made from this study, judged by what decides the search's result and not by
    FI's own code: ``None`` when it was not; else the plain names of FI's own code that changed since (empty when none). The
    confirm stage may not search again, so a search record is not refused because FI was upgraded since it ran (its trials
    and the check of the best design on new seeds run on FI's code as it is now, and run.log and the quality report say
    so). Every file of the simulation, the plan's block, the entry and the thresholds must be as recorded; a file that could
    be read when the search was kept and cannot be read now is skipped (the study key has one file less), every other file
    must match."""
    old = (record.get("reuse") or {}).get("study_token_inputs")
    if not isinstance(old, dict) or not isinstance(old.get("files"), dict):
        return None
    now = study.as_json()
    if old.get("kind") != now["kind"] or old.get("rule") != now["rule"] or old.get("settings") != now["settings"]:
        return None
    if study.complete:
        if old["files"] != now["files"]:
            return None
    elif not all(old["files"].get(name) == digest for name, digest in now["files"].items()):
        return None
    old_code = old.get("fi_code") if isinstance(old.get("fi_code"), dict) else {}
    return [_reuse._FI_WORDS.get(name, f"FI's {name}") for name in sorted(set(old_code) | set(now["fi_code"]))
            if old_code.get(name) != now["fi_code"].get(name)]


def _adopt(quest_root: Path, record: dict[str, Any], files: dict[str, str], log: Any) -> dict[str, str]:
    """A frozen study's search record of an older FI is kept by the rule it was written with; from now on the search's own
    copy of its scan file is bound into the record, so a later change to the scan file is seen. FI cannot show that the
    scan file in ``raw/`` is the one that search wrote (the record never said), which run.log says. Once FI has run every
    setting again at the best design (:func:`run_at_best`), ``raw/`` holds that run, not the scan: nothing is copied."""
    try:
        again = json.loads((Path(quest_root) / _search.AT_BEST_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        again = None
    if not (isinstance(again, dict) and again.get("done")):
        keep_scan_copy(quest_root)
    if record.get("scan") and not scan_hashes(quest_root):
        return files  # the copy could not be made: the record stays as it was, read by its own rule again next time
    try:
        saved = json.loads(files[RECORD.as_posix()])
    except (KeyError, ValueError, TypeError):
        return files
    saved["reuse"] = {"schema": _reuse.SCHEMA, "kind": "search", "rule": 1, "adopted": True, "key": saved.get("key"),
                      "complete": True, "inputs": {}, "outputs": scan_hashes(quest_root)}
    text = json.dumps(saved)
    (Path(quest_root) / RECORD).write_bytes(text.encode("utf-8"))
    if log is not None:
        log.info("[optimise] the search was kept by the rule of the FI that froze this study; FI cannot show that its "
                 "scan file is the one that search wrote")
    return {**files, RECORD.as_posix(): text}


def _note_reuse(quest_root: Path, files: dict[str, str], note: str) -> None:
    """Keep what a kept search of a frozen study says about its files in the search's record (the quality report reads it)."""
    try:
        saved = json.loads(files[RECORD.as_posix()])
    except (KeyError, ValueError, TypeError):
        return
    block = saved.get("reuse") if isinstance(saved.get("reuse"), dict) else {}
    saved["reuse"] = {**block, "note": note}
    text = json.dumps(saved)
    (Path(quest_root) / RECORD).write_bytes(text.encode("utf-8"))
    files[RECORD.as_posix()] = text


def keep_search_time(quest_root: Path, rows: list[Any], *, scan_ran: bool, scan_s: float, scan_replayed: bool) -> float:
    """Keep what the evaluations of a search cost in FI's run record (``.fi/run_facts.json``, beside the coarse scan's, which
    the scan wrote as it finished): how many designs were evaluated and their process times added up, from the search's own
    rows (the scan's rows are the scan's). Returns the seconds of the coarse scan inside this call's wall time, so its record
    says them apart: this call's scan, or 0 for a search that continues an earlier one and took its scan from it (that scan
    ran before this call's time began; the run record keeps its wall time, which counts it once)."""
    if not scan_ran:
        scan_s = 0.0
    done = [r for r in rows if isinstance(r, dict) and r.get("event", "evaluation") == "evaluation" and r.get("stage") != "scan"]
    spent = [r["elapsed_s"] for r in done if isinstance(r.get("elapsed_s"), (int, float))
             and not isinstance(r["elapsed_s"], bool) and math.isfinite(r["elapsed_s"])]
    _run_facts.record_evaluations(quest_root, evaluations=len(done), evaluations_s=sum(spent) if spent else None,
                                  keep_scan=scan_ran or scan_replayed)
    return scan_s


async def run_search(executor: Any, python: Any, quest_root: Path, module: str, protocol: dict[str, Any], *,
                     base_seed: int, timeout_s: int, env: dict[str, str] | None = None, log: Any = None,
                     frozen: bool = False, at_once: int = 1, stop_flat: bool = True,
                     stop_stepped: bool = True, stop_unchanged: bool = True, run_id: str = "",
                     design: dict[str, Any] | None = None, most: int | None = None,
                     each: int | None = None, stop_unread: bool = False) -> SearchRun:
    """Run the search for the best design (see the module docstring) and write its record. ``module`` is the simulation
    file relative to ``quest_root``; ``timeout_s`` bounds the whole search, the coarse scan included.

    ``frozen``: the study is frozen for its confirm run (explore, then confirm: ``core/phased.py``). The search is not
    run again: the best design exploration's search found, for this same simulation and plan, is kept, and only FI's
    check of it (with the confirm run's new seeds, :mod:`core.optimum_check`) runs. Searching again on the confirm seeds
    would choose the design on the data meant only to confirm it. A frozen study whose search record is not there to
    keep cannot be confirmed without searching again: it gets no result, and the run stops with a plain message of what
    happened and what to do (``problems``, ``frozen_stop``); no script can repair that.

    ``stop_flat``: whether a search whose objective does not move stops early and hands that fact back (the plan is then
    revised); off, the search runs its budget and only records the fact. ``stop_stepped``: the same for an objective
    counted in whole steps of one of the search's numerical settings (the simulation is then repaired).
    ``stop_unread``: after the coarse scan, FI judges whether the scan's rows read the design they are given
    (:func:`scan_design_unread`); a search whose rows ignore it stops there, before its budget is spent on designs the rows
    never use, and hands the fact back (``design_unread``; the simulation is then repaired once)."""
    quest_root = Path(quest_root)
    raw_block = block_of(protocol)
    if raw_block is None:
        raise ValueError("the protocol has no optimisation block")
    # Read through the plan's own check, so a limit, a budget or a kind means here what plan.md says it means.
    block, why = _plan.normalize(raw_block)
    if block is None or not isinstance(block.get("evaluation_budget"), dict):
        why = (f"the plan's optimisation block cannot drive a search ({why})" if block is None else
               "the plan's optimisation block has no evaluation budget (`evaluation_budget`: `starts` and `per_start`)")
        return SearchRun(record={}, rows=[], problems=[why])
    simulate = quest_root / module
    have = _trials.entries(simulate)
    entry = _trials.study_entry(have)
    thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None
    if not entry:
        why = (f"{Path(module).name} defines neither run_cell(cell) nor run_trial(cell, trial_id, seed): FI calls one of "
               "them for each design the search tries")
        return SearchRun(record={}, rows=[], load_error=why, problems=[why])
    rounds = read_rounds(quest_root, block)
    inputs = _run_inputs(quest_root, block, int(base_seed), entry, thresholds, rounds, stop_flat, stop_stepped,
                         stop_unchanged, stop_unread)
    key = inputs.key
    # The same simulation and plan whatever the seed: what a frozen study's search record must have been made from, by
    # the study's version and by its bytes.
    study_tokens, study_bytes = _study_keys(quest_root, block, entry, thresholds)
    study_key = study_tokens.key
    try:
        record_text = (quest_root / RECORD).read_text(encoding="utf-8")
        record = json.loads(record_text)
    except (OSError, ValueError):
        record_text, record = "", None
    note = ""  # what a kept search of a frozen study says about its files (run.log and the quality report)
    adopt = False  # a frozen study's search record of an older FI, read by the rule it was written with
    legacy = False  # the record is of an older FI (read by the rule it was written with), whether or not it matched
    if frozen and isinstance(record, dict):
        legacy = not _reuse.is_current(record, "search") or bool((record.get("reuse") or {}).get("adopted"))
        if legacy:
            # Written before FI's keys were one function: read by the rule it was written with, under today's scan
            # condition only (the confirm stage may not search again, so a record that did nothing wrong is not refused).
            if not record.get("study_key"):
                # A search record from before FI kept its study key: it is exploration's when its key is one exploration's
                # seeds give (core/phased.py keeps them).
                from . import phased as _phased

                seeds = (_phased.load(quest_root) or {}).get("explore_seed_bases") or []
                if record.get("key") in {_legacy_run_key(quest_root, simulate, block, int(s), entry, thresholds, search=form)
                                         for s in seeds for form in _LEGACY_SEARCH_FORMS}:
                    record = {**record, "study_key": study_key}
                    adopt = True
            elif record.get("study_key") in {_legacy_study_key(quest_root, simulate, block, entry, thresholds, search=form)
                                             for form in _LEGACY_SEARCH_FORMS}:
                record = {**record, "study_key": study_key}
                adopt = not (record.get("reuse") or {}).get("adopted")
        elif record.get("study_key") == study_key or (fi_moved := _same_study(record, study_tokens)) is not None:
            fi_moved = [] if record.get("study_key") == study_key else fi_moved
            record = {**record, "study_key": study_key}
            fi_words = set(_reuse._FI_WORDS.values())
            moved = [m for m in study_bytes.changed((record.get("reuse") or {}).get("study_inputs")) if m not in fi_words]
            notes = []
            if (record.get("reuse") or {}).get("study_bytes") not in (None, study_bytes.key) and moved:
                notes.append("the simulation's comments or line endings changed after its search (" + ", ".join(moved[:4])
                             + ")")
            if fi_moved:
                notes.append(", ".join(fi_moved) + " changed after its search (FI was updated)")
            if notes:
                note = ("; ".join(notes) + "; the search was not repeated, because the confirm stage may not search on the "
                        "confirm seeds. The confirm run's own trials and the check of the best design on new seeds ran on "
                        "the code as it is now")
    if frozen and not (isinstance(record, dict) and record.get("study_key") == study_key):
        if not isinstance(record, dict):
            return _no_search_to_keep(log, NO_SEARCH_SAVED, f"{RECORD.as_posix()} is missing or cannot be read")
        if legacy:
            # Written under the one key an older FI made of the simulation, the plan and FI's own code: it cannot say which
            # of them differs now, so the study is told only that this FI cannot check it.
            return _no_search_to_keep(
                log, OLDER_FI_SEARCH,
                f"{RECORD.as_posix()} was written by an older FI (key {str(record.get('key') or 'none')[:12]}, study key "
                f"{str(record.get('study_key') or 'none')[:12]}) and does not match the key FI computes by the rule it was "
                "written with: the simulation, the plan, FI's trial harness or FI's search code differs now")
        return _no_search_to_keep(
            log, SEARCH_OF_ANOTHER_STUDY,
            f"{RECORD.as_posix()} has study key {str(record.get('study_key') or 'none')[:12]}, this study's is "
            f"{study_key[:12]}, and the files it was made from differ")
    # A continued search repeats the search it continues: when FI's record of that one (the same simulation, plan, seed
    # and the rounds before this one) is on disk, its evaluations are answered from the record, not run again.
    replay: dict[str, dict[str, Any]] = {}
    replay_scan: dict[str, list[dict[str, Any]]] | None = None
    scan_carried: dict[str, Any] = {}
    if rounds and not frozen and isinstance(record, dict) and record.get("key") != key and any(
            record.get("key") == _run_key(quest_root, simulate, block, int(base_seed), entry, thresholds, rounds[:k], stop_flat,
                                          stop_stepped, stop_unchanged, stop_unread)
            for k in range(len(rounds))):
        earlier = _record_files(record, record_text).get(LEDGER_PATH.as_posix(), "")
        # The objective, the limits and the plan's named results (the row keeps them), as the simulation gave them.
        replay, scan_seen, _rows = _recorded_answers(earlier, block)
        if scan_seen and _scan_there(quest_root, record):
            replay_scan = scan_seen
            # The scan is not run again, so what FI measured in it (settings that changed no result, numbers that differ
            # on a second call) is taken from the record of the search being continued: a continued search says it too.
            try:
                earlier_best = json.loads(_record_files(record, record_text).get(BEST_PATH.as_posix(), ""))
            except ValueError:
                earlier_best = None
            if isinstance(earlier_best, dict):
                scan_carried = {k: earlier_best[k] for k in ("scan_settings_without_effect", "unsteady")
                                if earlier_best.get(k)}
        if log is not None and replay:
            log.info("[optimise] continuing the search FI already ran (%d evaluation(s) of it are taken from its record, "
                     "not run again), with %d more evaluation(s) asked for", len(replay),
                     sum(int(r.get("added") or 0) for r in rounds[-1:]))
    kept = _kept(quest_root, record, record_text,
                 _keys(quest_root, simulate, block, int(base_seed), entry, thresholds, rounds, stop_flat=stop_flat,
                       stop_stepped=stop_stepped, stop_unchanged=stop_unchanged, stop_unread=stop_unread),
                 frozen=frozen, timeout_s=timeout_s)
    if kept is not None:
        best, rows, files = kept
        if adopt:
            files = _adopt(quest_root, record, files, log)
        restore(quest_root, files)
        if log is not None:
            log.info("[optimise] %s", "confirm run: the best design exploration's search found is kept and checked "
                     "once more on new seeds; the search is not run again (that would choose the design on the "
                     "confirm seeds)" if frozen else
                     "the simulation and the plan are unchanged: the search FI already ran is used " + _reuse.COMPARED)
            if note:
                log.warning("[optimise] %s", note)
            # A record written before FI kept its fact of each pick is read from its own rows and the plan, as the paper
            # reads it (core/best_design_report.py ``picked_facts``).
            for line in summary_lines(best, rows=[r for r in rows if r.get("event") == "evaluation"],
                                      exact=_search.objective_exact(protocol),
                                      error=next(iter(_search.error_names(protocol)), None)):
                log.info("%s", line)
        if note:
            _note_reuse(quest_root, files, note)
        return SearchRun(record=best, rows=[r for r in rows if r.get("event") == "evaluation"],
                         stderr=str(record.get("stderr") or ""), reused=True, scan=bool(record.get("scan")),
                         files=files)
    if frozen:
        if isinstance(record, dict) and record.get("scan") \
                and not (quest_root / _trials.RAW_DIRNAME / _trials.SUMMARY_NAME).is_file():
            return _no_search_to_keep(
                log, _scan_file_missing(),
                f"the recorded search's scan file {_trials.RAW_DIRNAME}/{_trials.SUMMARY_NAME} is not there")
        return _no_search_to_keep(
            log, NO_DESIGN_FOUND,
            "the recorded search has no best design, or none of its evaluations worked, or its scan copy "
            f"({SCAN_DIR.as_posix()}) is not there")
    # Only files of the simulation changed since FI's record of this search (a repair): every evaluation of the record is
    # run again on the code as it is now, at once (the search ran them one after another, each waiting on the last), with
    # the cell and seeds the search gives it. The search then runs as always, and each design it asks that was run here
    # is answered from here: what it gets is the repaired code's own answer, whether or not it equals the record's.
    checked_again: dict[str, Any] = {}
    check_s = 0.0
    search_reads: list[dict[str, Any]] = []  # what the search's own calls asked of their cells (``design_reads``)
    changed_files = [] if frozen or replay else _only_files_changed(record, inputs)
    if changed_files and isinstance(record, dict):
        _old, _scan_old, rows_old = _recorded_answers(
            _record_files(record, record_text).get(LEDGER_PATH.as_posix(), ""), block)
        space = _search.Space(block["design_variables"])
        todo: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}  # key -> (row, block, cell)
        for row in rows_old:
            level = row.get("level") if isinstance(row.get("level"), dict) and row.get("level") else None
            sub = _search.level_block(block, level) if level else block
            todo[_replay_key(space, row["design"], level)] = (row, sub, _search.cell_of(sub, row["design"]))
        # It runs only when it fits in half the search's time at the pace the record took: the search keeps the rest.
        guess = sum(float(r.get("elapsed_s") or 0) for r, _b, _c in todo.values()) / max(1, at_once)
        if todo and guess > timeout_s / 2:
            if log is not None:
                log.info("[optimise] %s changed since the search FI already ran; running its %d evaluations again first "
                         "would take about %.0f s of the %d s allowed, so the search runs again as it is",
                         ", ".join(changed_files[:4]), len(todo), guess, int(timeout_s))
            todo = {}
        if todo:
            began = time.monotonic()
            names = _read_names(block, protocol, design)
            # As the search's own batches run (several at once: in a pool, each with its share of the threads); a design
            # the search asks on its own (the baseline) is run alone, so an answer from a pool does not answer it.
            pooled = at_once > 1 and len(todo) > 1
            got = await evaluate_many(
                executor, python, quest_root, module, entry, [cell for _r, _b, cell in todo.values()],
                at_once=max(1, at_once), runs=int(block.get("runs_per_evaluation") or 1) if entry == "run_trial" else 1,
                base_seed=int(base_seed), deadline=began + max(1, int(timeout_s) // 2), env=env, thresholds=thresholds,
                log=log, gate=_execution.SettingsGate(max(1, at_once), log=log),
                in_each_run=_search.in_each_run(block) or None, reads=search_reads,
                errors=_search.error_names(protocol))  # the search's calls, on today's code
            check_s = time.monotonic() - began
            same = done = 0
            first = ""
            for (key, (row, sub, cell)), (answer, _err, loaded) in zip(todo.items(), got):
                if ("values" in answer or "failed" in answer) and not loaded and not answer.get("process"):
                    replay[key] = {**answer, "_cell": cell, "_pooled": pooled}
                    done += 1
                judged = answer
                if "values" in answer and _search.judge(sub, answer["values"])["status"] != "ok":
                    # A design the search judges failed (no objective, a limit it cannot read) is a failure to it.
                    judged = {"failed": _search.judge(sub, answer["values"])["reason"]}
                if loaded or "stop" in answer or answer.get("process"):
                    continue  # not answered here: the search runs it itself if it asks it
                differs = same_answer(row["answer"], judged, names)
                same += not differs
                if differs and not first:
                    first = f"evaluation {row.get('n')} of the earlier search: {differs}"
            checked_again = {"designs": len(todo), "answered": done, "same": same, "changed": changed_files[:8],
                             "seconds": round(check_s, 3), **({"first_difference": first[:300]} if first else {})}
            if log is not None:
                log.info("[optimise] %s changed since the search FI already ran: its %d designs were run again on the "
                         "code as it is now, %d at a time, in %.0f s (%d answered); %s", ", ".join(changed_files[:4]),
                         len(todo), max(1, at_once), check_s, done,
                         "every one answered gave the same numbers; the search takes them and does not wait on each one "
                         "again" if same == done else
                         f"{done - same} of those answered gave other numbers ({first}); the search takes the new answers")
    if log is not None and not frozen and not checked_again:
        said = _reuse.why_not(record, inputs)
        if said:
            log.info("[optimise] the search for the best design runs again: %s", said)
    work = quest_root / WORK_DIR
    work.mkdir(parents=True, exist_ok=True)
    if replay_scan is None:
        # The earlier search's scan copy is that search's: a search that runs its own scan takes its own. So is FI's record
        # of the pass that ran the earlier scan's settings again (with its record of what that code read).
        shutil.rmtree(quest_root / SCAN_DIR, ignore_errors=True)
        (quest_root / _search.AT_BEST_RECORD).unlink(missing_ok=True)
    # An earlier search's record and files never stand beside this one's (a search cut short is not kept either).
    # The same goes for an earlier search's check at finer settings (core/optimum_check.py).
    for rel in (RECORD, LEDGER_PATH, BEST_PATH, Path("needs") / "OPTIMUM_CHECK.json", WORK_DIR / "check.json",
                Path("results") / "best_design.md"):
        (quest_root / rel).unlink(missing_ok=True)
    (quest_root / _trials.HARNESS_PATH).parent.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    try:
        texts = {p.name: p.read_text(encoding="utf-8") for p in
                 [simulate, *((quest_root / "code").glob("*.py"))] if p.name not in _NOT_THE_SIMULATION}
        warnings = searches_itself(texts)
    except OSError:
        pass
    if warnings and log is not None:
        log.warning("[optimise] the simulation's own code may search for a design itself (%s): FI runs the search and "
                    "each call must compute the one design it is given", "; ".join(warnings[:5]))
    # A search of this same key stopped before its end: the evaluations it had answered are taken from its journal.
    # The search is the same from the same seed, so it asks for them again in the same order and goes on from there.
    journal = quest_root / JOURNAL
    journaled, before_s, to_check = _read_journal(journal, key, _search.Space(block["design_variables"]))
    sharing_key = _workers.key_of(block, simulate, thresholds)
    sharing = _workers.found(quest_root, sharing_key) or {}
    if to_check and not (sharing.get("ok") and _workers.can_share(executor, _workers.SHARE_FROM)):
        journaled, before_s = {}, 0.0  # processes that may not be shared any more cannot be checked either
    if journaled:
        replay.update(journaled)
        try:
            with journal.open("rb") as fh:
                fh.seek(-1, 2)
                cut = fh.read(1) != b"\n"
            if cut:
                with journal.open("a", encoding="utf-8") as fh:
                    fh.write("\n")
        except OSError:
            pass
        if log is not None:
            log.info("[optimise] continuing the search that stopped before its end: %d evaluation(s) it had done are "
                     "taken from FI's record of them, not run again", len(journaled))
    else:
        to_check = []
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text(json.dumps({"key": key}) + "\n", encoding="utf-8")
    started = time.monotonic()
    deadline = started + max(1, int(timeout_s - check_s))  # the evaluations run again after a repair are in its time
    runs = int(block.get("runs_per_evaluation") or 1) if entry == "run_trial" else 1
    stderr_parts: list[str] = []
    method, _where = _plan.effective_method(block)

    scan_rows: list[dict[str, Any]] = []
    scan_note: list[str] = []
    scan_unsteady: set[str] = set()
    scan_unchanged: list[tuple[str, int]] = []  # the compared settings that changed no result (stop_unchanged)
    scan_unread: dict[str, Any] = {}  # the scan's rows read none of a design variable a search-kind call read (stop_unread)

    def scan_stop() -> str:
        """Why every design asked after the coarse scan is answered with a stop, ``""`` when none is."""
        return "scan_unchanged" if scan_unchanged else "design_unread" if scan_unread else ""
    if not (isinstance(block.get("grid"), dict) and block["grid"]):
        # No coarse scan: an earlier measurement's trial record is not this search's.
        for rel in (Path(_trials.RAW_DIRNAME) / _trials.LEDGER_NAME, Path(_trials.RAW_DIRNAME) / _trials.SUMMARY_NAME,
                    _trials.RUN_RECORD):
            (quest_root / rel).unlink(missing_ok=True)

    # Kept in every row beside the watched results, never watched: the objective's own error the code returns (FI asks for
    # it unless the plan declares the objective exact, or declares a result of that name itself), so FI's record holds the
    # error of each value it may pick.
    keep = _search.error_names(protocol)
    scanned: dict[str, dict[str, Any]] = {}
    scan_runs: list[tuple[Any, float]] = []  # the coarse scans this call ran, with the wall seconds of each
    scan_opened: set[str] = set()  # the files the scan's processes opened to read (core/reuse_key.py::left_out)

    async def scan(grid: dict[str, list[Any]], scan_block: dict[str, Any] | None = None,
                   level: dict[str, Any] | None = None, pool: bool = False) -> list[dict[str, Any]]:
        """The coarse scan, through the trial runner itself (``raw/trials.json``, which the analysis can plot). It
        measures every alternative of a compared condition together and runs once: each alternative's search is given
        the designs of the scan at its own alternative (``scan_block``). With ``pool`` it returns the cells at every
        alternative instead (:func:`core.optimise_search.scan_candidates`), the designs every alternative's search starts
        from."""
        if replay_scan is not None:
            if pool:
                every = [row for rows in replay_scan.values() for row in rows]
                return every
            return replay_scan.get(_search.level_key(level), [])
        grid_key = json.dumps({k: list(v) for k, v in grid.items()}, sort_keys=True, default=str)
        if grid_key in scanned:
            return (_search.scan_candidates if pool else _search.scan_rows)(scanned[grid_key], scan_block or block,
                                                                            errors=keep)
        left = deadline - time.monotonic()
        if left <= 0:
            return []
        scan_began = time.monotonic()
        trial_run = await _trials.run_trials(
            executor, python, quest_root, module, grid, runs_per_setting=runs, base_seed=int(base_seed),
            deterministic=entry == "run_cell", timeout_s=max(1, math.ceil(left)), env=env,
            thresholds=thresholds, paired=True, in_each_run=_search.in_each_run(block) or None, at_once=at_once,
            run_id=run_id,
        )
        scan_opened.update(trial_run.opened())
        # Which design each row ran at (the starting design, or the designs a scan of the design itself ran), written
        # before the copy is taken, so the search's copy and raw/ hold the same rows.
        stamp_design_from(quest_root, None, block, watched_results(protocol, design), log)
        keep_scan_copy(quest_root)  # the search's own copy, taken in the same call that ran the scan
        stderr_parts.append(trial_run.stderr())
        # How long the scan took is kept in FI's run record, as for a measurement (core/run_facts.py).
        scan_runs.append((trial_run, trial_run.wall_s if trial_run.wall_s is not None else time.monotonic() - scan_began))
        _trials.keep_runs_time(quest_root, key, [r for r, _w in scan_runs], sum(w for _r, w in scan_runs))
        summary = json.loads(trial_run.summary_path.read_text(encoding="utf-8"))
        scanned[grid_key] = summary
        reasons = {c.key: next((r.get("reason") for r in c.rows if r.get("reason")), "") for c in trial_run.cells}
        for cell in summary.get("cells") or []:
            cell["reason"] = reasons.get(cell.get("key"), "")
        rows = _search.scan_rows(summary, scan_block or block, errors=keep)
        # A number that differs when the same setting is called again (a timing) is no result of any setting.
        unsteady = await _trials.unsteady_names(
            executor, python, quest_root, module, trial_run.cells,
            timeout_s=max(1, math.ceil(deadline - time.monotonic())), env=env, thresholds=thresholds,
            in_each_run=_search.in_each_run(block) or None,
            log=log) if entry == "run_cell" and deadline - time.monotonic() > 1 else set()
        scan_unsteady.update(unsteady)
        # Every returned number is compared here, not only the plan's declared metrics: a search's results are also its
        # objective and its limits' quantities (not metrics), and an alternative that differs in one of them is not
        # "unchanged" (a level that gives the first one's results is skipped later, not sent back).
        unchanged = _flat.unchanged_axes(trial_run.cells, skip=_trials.numerical_axes(protocol), ignore=unsteady)
        if unchanged:
            scan_note.append(_flat.unchanged_axes_note(unchanged))
            if log is not None:
                log.warning("[optimise] the coarse scan: %s", scan_note[-1])
            if stop_unchanged:
                # FI measured that these settings reach no result: the search would compare one result repeated, so it
                # stops here and the simulation is sent back (OptimiseRunner._unchanged_result).
                scan_unchanged[:] = unchanged
        if stop_unread and not scan_unchanged and not scan_unread:
            # The scan's rows ignore the design FI gives them while a search-kind call reads it (a search of the code's
            # own inside each row): the search stops here and the simulation is sent back (OptimiseRunner._unread_result).
            from . import small_run as _small_budget

            try:
                found = await scan_design_unread(executor, python, quest_root, module, entry, block, trial_run.cells,
                                                 deadline=deadline, env=env, thresholds=thresholds,
                                                 budget_s=_small_budget.budget(timeout_s))
            except Exception as exc:  # noqa: BLE001 -- a check that could not be made is not a fault of the code
                found = None
                if log is not None:
                    log.warning("[optimise] FI could not check whether the coarse scan's rows read the design: %s", exc)
            if found is not None:
                scan_unread.update(found)
                if log is not None:
                    from . import small_run as _small

                    log.warning("[optimise] %s", _small.design_why(found, "the coarse scan"))
        if log is not None:
            ran = sum(1 for c in summary.get("cells") or [] if c.get("level") is None)
            worked = sum(1 for r in rows if r.get("values") is not None)
            if ran > len(rows):
                log.info("[optimise] the coarse scan ran %d setting(s), not counted in the search's budget: %d of them "
                         "under the conditions the search holds (%d worked) can start the search, the other %d are "
                         "comparisons kept for the paper", ran, len(rows), worked, ran - len(rows))
            else:
                log.info("[optimise] the coarse scan ran %d design(s) after the baseline (%d worked); it is not counted "
                         "in the search's budget", len(rows), worked)
        return _search.scan_candidates(summary, scan_block or block, errors=keep) if pool else rows

    results = watched_results(protocol, design)
    gen = _search.compare(block, seed=int(base_seed), method=method, rounds=rounds, results=results, batch=at_once > 1,
                          stop_flat=stop_flat, stop_stepped=stop_stepped, stream=at_once > 1, most=most, each=each,
                          keep=keep)
    replay_space = _search.Space(block["design_variables"]) if replay else None
    load_error = ""
    done_outcome: dict[str, Any] | None = None
    last_note = time.monotonic()
    evaluated = 0
    pool: EvaluationPool | None = None  # the designs running now, when the search is answered as each one finishes
    # One memory gate for the whole search: every batch and pool of it shares the size of a setting measured so far.
    gate = _execution.SettingsGate(max(1, at_once), log=log)
    streamed: dict[Any, dict[str, Any]] = {}  # the request of each design in the pool, by its id
    # Each alternative of a comparison searches in its own even share of the time left (LevelClock); the scan, which
    # measures every alternative together, keeps the whole limit.
    # A commissioned study whose time fits fewer searches than it compares (``most``) shares it among those it searches.
    clock = LevelClock(deadline, min(_search.level_count(block), max(1, int(most))) if most else _search.level_count(block))

    def finished_streamed(ident: Any, answer: dict[str, Any], loaded: str) -> None:
        nonlocal evaluated, last_note
        asked_one = streamed.get(ident) or {}
        if ("values" in answer or "failed" in answer) and not loaded and not answer.get("process") \
                and isinstance(asked_one.get("design"), dict):
            _journal(journal, asked_one["design"], answer, asked_one.get("level"))
        if "values" in answer or "failed" in answer:
            evaluated += 1
        if log is not None and time.monotonic() - last_note > 60:
            last_note = time.monotonic()
            log.info("[optimise] still searching: %d evaluation(s) so far (%d at the same time)", evaluated, at_once)

    def open_processes_for(known: dict[str, Any]) -> Any:
        return _workers.SearchWorkers(
            executor, python, quest_root, module, entry, at_once=at_once, runs=runs, base_seed=int(base_seed), env=env,
            thresholds=thresholds, gate=gate, in_each_run=_search.in_each_run(block) or None, reads=search_reads,
            errors=keep, unsteady=known.get("unsteady") or (), limit_s=timeout_s + 600.0, log=log,
            keep=lambda row: _journal_row(journal, row), to_check=to_check)

    # The processes that stay open for this search's designs (core/search_workers.py). A search that goes on after a stop and
    # took results of such processes opens them at once: their last designs are evaluated again whatever is still to search.
    workers: Any = open_processes_for(sharing) if to_check else None
    asked_to_share = workers is not None

    async def shared_processes() -> Any:
        """Those processes, made at the first design the search asks for (after its coarse scan), or ``None``: each design
        in a process of its own."""
        nonlocal workers, asked_to_share
        if asked_to_share:
            return workers
        asked_to_share = True
        try:
            planned_n = int(_plan.evaluations(block)[0] or 0)
        except (KeyError, TypeError, ValueError):
            planned_n = 0
        if not _workers.can_share(executor, planned_n):
            return None
        known = sharing or await _workers.measure(
            executor, python, quest_root, module, entry, workers_sample(block), key=sharing_key,
            objective=str(block["objective"]["quantity"]), at_once=1, runs=runs, base_seed=int(base_seed), env=env,
            thresholds=thresholds, in_each_run=_search.in_each_run(block) or None, errors=keep,
            budget_s=max(0.0, deadline - time.monotonic()) * SHARED_CHECK_SHARE, log=log)
        if not sharing:
            clock.after_shared_work()
        if known.get("ok"):
            workers = open_processes_for(known)
        return workers

    try:
        request = next(gen)
        while workers is None or not workers.wrong:
            if pool is not None and pool.running and request["kind"] != "evaluate_stream":
                # designs asked for before a stop (or by a start that is over): not needed now, and never taken for the
                # same design of the next alternative
                await pool.close(discard=True)
                pool = None
                streamed.clear()
            if request["kind"] == "scan":
                reply = await scan(request["grid"], request.get("block"), request.get("level"),  # type: ignore[assignment]
                                   bool(request.get("pool")))
                scan_rows = scan_rows or list(reply)
                if request.get("pool"):  # the scan of every alternative, asked for while the first one is searched
                    clock.after_shared_work()
            elif request["kind"] == "evaluate_many":
                # Designs the method chose before reading any of their answers: up to ``at_once`` at the same time.
                asked = request["requests"]
                answers: list[Any] = [None] * len(asked)
                fresh = []
                for k, one in enumerate(asked):
                    replayed = _answered(replay, replay_space, one)
                    if scan_stop():
                        answers[k] = {"stop": scan_stop()}
                    elif replayed is not None:
                        answers[k] = dict(replayed)
                    elif load_error:
                        answers[k] = {"stop": "the simulation could not be loaded"}
                    else:
                        fresh.append(k)
                def finished(j: int, answer: dict[str, Any], loaded: str) -> None:
                    nonlocal evaluated, last_note
                    if ("values" in answer or "failed" in answer) and not loaded and not answer.get("process"):
                        _journal(journal, asked[fresh[j]]["design"], answer, asked[fresh[j]].get("level"))
                    if "values" in answer or "failed" in answer:
                        evaluated += 1
                    if log is not None and time.monotonic() - last_note > 60:
                        last_note = time.monotonic()
                        log.info("[optimise] still searching: %d evaluation(s) so far (%d at the same time)", evaluated,
                                 at_once)

                open_processes = await shared_processes()  # before the share is read: checking them is in nobody's
                got = await evaluate_many(executor, python, quest_root, module, entry, [asked[k]["cell"] for k in fresh],
                                          at_once=at_once, runs=runs, base_seed=int(base_seed),
                                          deadline=clock.until(request.get("level"), probe=_probe(asked)),
                                          env=env, thresholds=thresholds, on_done=finished, log=log, gate=gate,
                                          in_each_run=_search.in_each_run(block) or None, reads=search_reads,
                                          errors=keep, workers=open_processes)
                for k, (answer, err, loaded) in zip(fresh, got):
                    if err:
                        stderr_parts.append(err)
                    # one after another, the designs after the one whose simulation could not be loaded are not run
                    answers[k] = {"stop": "the simulation could not be loaded"} if load_error else answer
                    load_error = load_error or loaded
                reply = answers  # type: ignore[assignment]
            elif request["kind"] == "evaluate_stream":
                # Designs the starts chose, answered as each one finishes: a place in the pool is refilled the moment
                # another design ends, and the search goes on with the ones that finished.
                if not request["requests"] and (pool is None or not pool.running):
                    # An empty request is only a wait for designs already running; with none running there is nothing to
                    # wait for, and answering [] at once would send the search round again without end.
                    raise RuntimeError("internal error: the search asked the pool for nothing while no design is running")
                if pool is None:
                    pool = EvaluationPool(executor, python, quest_root, module, entry, at_once=at_once, runs=runs,
                                          base_seed=int(base_seed), deadline=deadline, env=env, thresholds=thresholds,
                                          on_done=finished_streamed, log=log, gate=gate,
                                          in_each_run=_search.in_each_run(block) or None, reads=search_reads,
                                          errors=keep, workers=await shared_processes())
                pool.deadline = clock.until(request.get("level"), probe=_probe(request["requests"]))
                ready: list[Any] = []
                for one in request["requests"]:
                    replayed = _answered(replay, replay_space, one)
                    if scan_stop():
                        ready.append((one["id"], {"stop": scan_stop()}))
                    elif replayed is not None:
                        ready.append((one["id"], dict(replayed)))
                    elif load_error:
                        ready.append((one["id"], {"stop": "the simulation could not be loaded"}))
                    else:
                        streamed[one["id"]] = one
                        pool.submit(one["id"], one["cell"])
                while not ready and pool.running:
                    for ident, (answer, err, loaded) in await pool.wait():
                        if err:
                            stderr_parts.append(err)
                        # one after another, the designs after the one whose simulation could not be loaded are not run
                        ready.append((ident, {"stop": "the simulation could not be loaded"} if load_error else answer))
                        load_error = load_error or loaded
                        streamed.pop(ident, None)
                reply = ready  # type: ignore[assignment]
            elif request["kind"] == "evaluate":
                left = clock.until(request.get("level"), probe=_probe([request])) - time.monotonic()
                # A design asked again to see what varies between calls (``repeat``) is never taken from the journal or
                # put in it: it would be the very answer it is compared with.
                again = bool(request.get("repeat"))
                replayed = _answered(replay, replay_space, request, alone=True) if not again else None
                if scan_stop():
                    reply: dict[str, Any] = {"stop": scan_stop()}
                elif replayed is not None:
                    reply = dict(replayed)
                elif load_error:
                    reply = {"stop": "the simulation could not be loaded"}
                elif left <= 0:
                    reply = {"stop": "time"}
                else:
                    # (a design asked again to see what varies runs as the first time did: in a process of its own)
                    open_processes = await shared_processes() if not again else None
                    left = clock.until(request.get("level"), probe=_probe([request])) - time.monotonic()
                    reply, err, load_error = ({"stop": "time"}, "", "") if left <= 0 else await (
                        open_processes.evaluate(request["cell"], left_s=left) if open_processes is not None else
                        workers.alone(request["cell"], left) if workers is not None else _evaluate(
                            executor, python, quest_root, module, entry, request["cell"], runs=runs,
                            base_seed=int(base_seed), timeout_s=left, env=env, thresholds=thresholds,
                            in_each_run=_search.in_each_run(block) or None, reads=search_reads, errors=keep))
                    if err:
                        stderr_parts.append(err)
                    if (("values" in reply or "failed" in reply) and not load_error and not reply.get("process")
                            and isinstance(request.get("design"), dict) and not again):
                        _journal(journal, request["design"], reply, request.get("level"))
            else:
                left = deadline - time.monotonic()
                reply = (await _drive(executor, python, quest_root, request["spec"], timeout_s=left, env=env)
                         if left > 0 else {"stop": "time"})
                if reply.get("error") and time.monotonic() >= deadline:
                    reply = {"stop": "time"}
            if request["kind"] == "evaluate" and ("values" in reply or "failed" in reply):
                evaluated += 1
            if log is not None and time.monotonic() - last_note > 60:
                last_note = time.monotonic()
                limit = _plan.budget(block).get("search")
                minutes = (time.monotonic() - started) / 60
                pace = (f", about {_fmt_pace((evaluated - len(journaled)) / minutes)} a minute"
                        if minutes > 0 and evaluated > len(journaled) else "")
                log.info("[optimise] still searching: %d%s evaluation(s) so far%s", evaluated,
                         f" of at most {limit}" if isinstance(limit, int) and limit > 0 else "", pace)
            request = gen.send(reply)
    except StopIteration as stop:
        done_outcome = stop.value
    finally:
        if pool is not None:
            await pool.close(discard=True)
        if workers is not None:
            start_s = workers.start_cost_s or float(sharing.get("start_s") or 0.0)
            await workers.close(check_s=max(30.0, min(4.0 * start_s, timeout_s * SHARED_CHECK_SHARE)))
    if workers is not None and workers.wrong:
        # What a process kept from one design changed another's result, so none of these results is used: the search is made
        # again in the time it has left, with a process for each design.
        if log is not None:
            log.warning("[optimise] the search starts again with a process for each design, as %s after others in its "
                        "process", workers.wrong)
        _workers.forbid(quest_root, sharing_key, workers.wrong)
        journal.unlink(missing_ok=True)
        return await run_search(
            executor, python, quest_root, module, protocol, base_seed=base_seed,
            timeout_s=max(1, int(deadline - time.monotonic())), env=env, log=log, frozen=frozen, at_once=at_once,
            stop_flat=stop_flat, stop_stepped=stop_stepped, stop_unchanged=stop_unchanged, run_id=run_id, design=design,
            most=most, each=each, stop_unread=stop_unread)
    outcome = done_outcome or {}
    elapsed = time.monotonic() - started + before_s + check_s
    planned = _plan.budget(block)
    scan_s = keep_search_time(quest_root, outcome.get("rows") or [], scan_ran=bool(scan_runs), scan_s=sum(w for _r, w in scan_runs),
                              scan_replayed=replay_scan is not None)
    extra = {
        "time": {"seconds": round(elapsed, 3),
                 **({"scan_seconds": round(min(scan_s, elapsed), 3)} if scan_s > 0 else {}),
                 "seconds_per_evaluation": (round(elapsed / outcome["evaluations"], 4)
                                            if outcome.get("evaluations") else None),
                 "estimated_seconds": planned.get("seconds"),
                 "estimated_seconds_per_evaluation": planned.get("seconds_per_evaluation")},
        "ledger": LEDGER_PATH.as_posix(),
        "runs_per_evaluation": runs,
        "entry": entry,
        **({"run_id": run_id} if run_id else {}),
        **({"processes": {"designs": workers.evaluated, "why_ended": workers.stopped,
                          "last_designs_not_run_again": workers.not_checked}} if workers is not None else {}),
    }
    if outcome.get("stopped_because") == "time":
        extra["time"]["limit_seconds"] = int(timeout_s)
    if checked_again:
        # After a repair: the earlier search's evaluations run again on the repaired code, and how many gave its numbers.
        extra["checked_again"] = dict(checked_again)
    if journaled:
        # "resumed", never "continued": that key is the list of rounds a search went on for (optimise_search)
        extra["resumed"] = {"evaluations_taken_from_the_stopped_search": len(journaled),
                              "seconds_before_the_stop": round(before_s, 3)}
    record = _search.best_design(outcome, block, seed=int(base_seed),
                                 check={str(n): _plan.check_levels(s if isinstance(s, dict) else {"search": s})[0]
                                        for n, s in (block.get("numerical_settings") or {}).items()},
                                 extra=extra, entry=entry, exact=_search.objective_exact(protocol), errors=keep)
    if warnings:
        record["simulation_may_search_itself"] = warnings
    if workers is not None and workers.not_checked:
        record["notes"] = [*(record.get("notes") or []), (
            f"FI ran many designs one after another in the same process and evaluated the last one of each process again on its "
            f"own, to see that nothing carried over between designs; for {workers.not_checked} process(es) that second "
            "evaluation gave no answer, so this is not shown for their designs")]
    record.update({k: v for k, v in scan_carried.items() if k not in record})
    if scan_note:
        record["scan_settings_without_effect"] = scan_note[-1]
    if scan_unchanged:
        record["scan_unchanged"] = {"settings": [a for a, _ in scan_unchanged],
                                    "pairs": min(p for _, p in scan_unchanged)}
    if scan_unread:
        record["design_unread"] = dict(scan_unread)
    if scan_unsteady:
        record["unsteady"] = sorted(scan_unsteady)
    ledger_text = "\n".join(_search.ledger_lines(outcome, block)) + "\n"
    record["ledger_sha256"] = _sha(ledger_text.encode("utf-8"))
    best_text = json.dumps(record, indent=1) + "\n"
    # Written now, after the last evaluation, from FI's own memory: whatever a simulation wrote to these paths is gone.
    # As bytes, so the file is exactly the text whose hash is kept (no newline translation on Windows).
    (quest_root / LEDGER_PATH).parent.mkdir(parents=True, exist_ok=True)
    (quest_root / LEDGER_PATH).write_bytes(ledger_text.encode("utf-8"))
    (quest_root / BEST_PATH).parent.mkdir(parents=True, exist_ok=True)
    (quest_root / BEST_PATH).write_bytes(best_text.encode("utf-8"))
    stderr = "\n".join(p for p in stderr_parts if p)[-_STDERR_KEEP:]
    reuse = {**_reuse.stamp(inputs, outputs=scan_hashes(quest_root) if scan_rows else {}),
             "opened_left_out": _reuse.left_out(sorted(scan_opened), inputs.files),
             "study_bytes": study_bytes.key, "study_inputs": study_bytes.as_json(),
             "study_token_inputs": study_tokens.as_json()}
    reads = (design_reads_of(quest_root, module, block, [c for r, _w in scan_runs for c in r.cells], search_reads,
                             record) if scan_runs else None)
    record_text = _save(quest_root, key, ledger_text, best_text, stderr, bool(scan_rows), study_key, reuse, reads)
    journal.unlink(missing_ok=True)
    record = json.loads(best_text)
    return SearchRun(record=record, rows=outcome.get("rows") or [], stderr=stderr, scan=bool(scan_rows),
                     load_error=load_error, files=_files(ledger_text, best_text, record_text))


# --- a search still improving when its budget runs out -----------------------------------------------------------------


def still_improving(rows: list[dict[str, Any]], direction: str) -> dict[str, float] | None:
    """Whether the best design was still improving when the search ended, from the search's own ledger rows: the last
    tenth of its counted evaluations (the baseline's is not one of them) gave more than 5% of the whole improvement over
    the baseline (or over the first design that met every limit, when the baseline did not). ``{"gain_last_tenth", "total", "share"}`` (in the objective's unit, the share a fraction) when it
    was, else ``None``."""
    sign = 1.0 if direction == "maximise" else -1.0
    ordered = sorted((r for r in rows if isinstance(r, dict) and r.get("event", "evaluation") == "evaluation"
                      and r.get("counted", True) and r.get("stage") != "scan"),
                     key=lambda r: r.get("n") if isinstance(r.get("n"), (int, float)) else 0)

    def value(row: dict[str, Any]) -> float | None:
        v = row.get("objective")
        ok = row.get("status") == "ok" and row.get("feasible") is not False
        return float(v) if ok and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None

    # The improvement is counted from the first design that meets every limit: the baseline when it does, else the
    # first such design the search found (a baseline that breaks a limit has no value to improve on).
    base = next((value(r) for r in ordered if r.get("stage") == "baseline"), None)
    searched = [r for r in ordered if r.get("stage") != "baseline"]
    if not searched:
        return None
    cut = len(searched) - max(1, math.ceil(len(searched) / 10))  # evaluations before the last tenth
    best_at = best_final = base
    for i, row in enumerate(searched):
        if i == cut:
            best_at = best_final
        v = value(row)
        if v is not None and (base is None or sign * (v - best_final) > 0):
            if base is None:
                base = v
            best_final = v
    if base is None:
        return None
    if best_at is None:  # the first design that meets every limit came in the last tenth: all of it is recent
        best_at = base
    total = sign * (best_final - base)
    gain = sign * (best_final - best_at)
    if total > 0 and gain > 0.05 * total:
        return {"gain_last_tenth": gain, "total": total, "share": gain / total}
    return None


def _still_improving_somewhere(run: SearchRun, direction: str) -> dict[str, float] | None:
    """:func:`still_improving` for the search as it was run: a search compared across the levels of a condition
    (``compared``) is one search per level, each with its own baseline, budget and end, so each level whose own budget
    ran out is judged on its own rows; the first one still improving is the answer."""
    levels = (((run.record or {}).get("compared") or {}).get("levels")) or []
    if not levels:
        return still_improving(run.rows, direction)
    for part in levels:
        if not isinstance(part, dict) or part.get("stopped_because") != "budget":
            continue
        mine = [r for r in run.rows if isinstance(r, dict) and r.get("level") == part.get("level")]
        fired = still_improving(mine, direction)
        if fired is not None:
            return {**fired, "level": part.get("level")}
    return None


def _seconds_per_evaluation(run: SearchRun) -> float | None:
    """What one evaluation of this search cost, in wall seconds, from FI's record of it."""
    spent = (run.record or {}).get("time") or {}
    per = spent.get("seconds_per_evaluation")
    if isinstance(per, (int, float)) and per > 0:
        return float(per)
    used = ((run.record or {}).get("evaluations") or {}).get("search")
    seconds = spent.get("seconds")
    if isinstance(seconds, (int, float)) and isinstance(used, int) and used > 0:
        return float(seconds) / used
    return None


# --- run.log ---------------------------------------------------------------------------------------------------------

_STOPPED = {
    "budget": "the evaluation budget ran out",
    "share": "each starting point converged or used its share of the budget",
    "converged": "every starting point converged",
    "finished": "every combination was evaluated",
    "time": "the time limit (execution.timeout_s) was reached",
    "failures": "the first evaluations all failed",
    "not_searched": "its first evaluation returned no objective, as the alternative searched before it did",
    "not_searched_time": "the time allowed fitted no search of it after the alternatives before it",
    "same_as_first": "it gave the first alternative's objective and limits at every design tried at both, so it was not "
                     "searched on its own",
    "library_error": "the library's method stopped with an error",
    "the simulation could not be loaded": "the simulation could not be loaded",
    "target": "a design reached the target asked for",
    "not_run": "it did not run: the search before it had stopped (its time limit, or every evaluation failed)",
    "no_effect": "the first designs it tried, which between them changed every number of the design, all gave the "
                 "baseline's results",
    "stepped_objective": "its objective was counted in whole steps of one of its numerical settings, so the search had "
                         "no direction to follow; the simulation was sent back to read it between the steps",
    "scan_unchanged": "its coarse scan found settings it compares that changed no result the simulation returned; the "
                      "simulation was sent back so that each of them reaches the results",
    "design_unread": "its coarse scan's rows never used a design variable that FI's own call of the simulation at the "
                     "same setting, made as the search makes it, used; the simulation was sent back so that each row "
                     "computes the design it is given",
    "flat_objective": "the first designs it tried, which between them changed every number of the design, all gave the "
                      "baseline's value of the objective or one of a few values, so the search had no direction to "
                      "follow (more of the same budget would not have found one)",
}


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _design(design: dict[str, Any]) -> str:
    return ", ".join(f"{k} = {_fmt(v)}" for k, v in design.items())


def _osearch_budget(levels, say):
    from . import optimise_search as _osearch

    return _osearch.alternatives_budget_says(levels, say)


def comparison_lines(compared: dict[str, Any]) -> list[str]:
    """Plain lines about how a comparison of alternatives was made and the statement it earned (the first of the two,
    "ahead at the search's settings"): for each alternative that was searched, its starting points, the evaluations that
    answered and that failed, and why it ended; whether the searched ones had the same setup; the statement itself."""
    comparison = compared.get("comparison") if isinstance(compared, dict) else None
    if not isinstance(comparison, dict):
        return []
    from . import optimise_search as _osearch

    out = []
    for a in comparison.get("alternatives") or []:
        if a.get("kind") != "searched":
            continue
        ended = ("it gave no result" if a.get("stopped_because") == "failures" else
                 f"stopped because {_STOPPED.get(str(a.get('stopped_because')), a.get('stopped_because'))}")
        out.append(f"{_osearch.level_says(a['level'])} was searched: {a.get('starts')} starting point(s), "
                   f"{a.get('evaluations')} evaluation(s) ({a.get('answered')} answered, {a.get('failed')} failed); {ended}")
    searched = [a for a in comparison.get("alternatives") or [] if a.get("kind") == "searched"]
    if len(searched) > 1:
        out.append("The searched alternatives started from the same designs, with the same budget and method."
                   if comparison.get("same_setup") else
                   "The searched alternatives did not start from the same designs with the same budget and method.")
    if comparison.get("says_1"):
        out.append(str(comparison["says_1"]))
    return out


def continued_rounds(record: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The rounds a search went on for (`record["continued"]`, a list). A record an older FI wrote after resuming a
    search stopped before its end holds a count under that key instead (now `record["resumed"]`): no round. Kept here,
    not in optimise_search, whose text is part of every search's reuse key."""
    rounds = (record or {}).get("continued")
    return [r for r in rounds if isinstance(r, dict)] if isinstance(rounds, list) else []


def summary_lines(record: dict[str, Any], *, rows: list[dict[str, Any]] | None = None, exact: bool = False,
                  error: str | None = None) -> list[str]:
    """Plain lines for run.log about a finished search. A record written before FI kept its fact of each pick (a search
    used again) is read with its own ledger ``rows``, whether the plan declares the objective ``exact`` and the name FI
    keeps the objective's own ``error`` under (:func:`core.optimise_search.record_picked`), as the paper reads it."""
    if not record:
        return []
    won_fact, level_facts = _search.record_picked(record, rows, error)
    ev = record.get("evaluations") or {}
    method = record.get("method") or {}
    objective = record.get("objective") or {}
    unit = f" {objective['unit']}" if objective.get("unit") else ""
    quantity = objective.get("quantity", "the objective")
    stopped = _STOPPED.get(str(ev.get("stopped_because")), str(ev.get("stopped_because")))
    sign = 1.0 if str(objective.get("direction") or "minimise") == "minimise" else -1.0
    compared = record.get("compared")
    levels = [p for p in (compared.get("levels") or []) if isinstance(p, dict)] if isinstance(compared, dict) else []
    failed, broke = ev.get("failed", 0), ev.get("infeasible", 0)
    scan_note = ""
    if ev.get("scan"):
        if "scan_failed" in ev:
            # ``failed`` and ``infeasible`` count the scan's designs too; the sentence counts the evaluations it names.
            failed, broke = failed - ev["scan_failed"], broke - ev.get("scan_infeasible", 0)
            bad = [f"{ev['scan_failed']} failed" if ev["scan_failed"] else "",
                   f"{ev['scan_infeasible']} broke a limit" if ev.get("scan_infeasible") else ""]
            scan_note = "; " + ", ".join(b for b in bad if b) if any(bad) else ""
        scan = f", after a coarse scan of {ev['scan']} design(s) (not counted in the budget{scan_note})"
        counts_say = ("" if "scan_failed" in ev else " (the coarse scan's designs included)")
    else:
        scan, counts_say = "", ""
    if len(levels) > 1:
        # Each alternative is searched with the whole budget of its own, so the sum of the budgets is not one budget that
        # ran out: say, for each way the alternatives ended, how many evaluations of how many allowed they used.
        parts = _osearch_budget(levels, lambda reason: _STOPPED.get(reason, reason))
        head = (f"{ev.get('search', 0)} evaluation(s) in all over {len(levels)} alternatives, each with a budget "
                f"of its own ({parts})")
        lines = [f"[optimise] {head}{scan}, method {method.get('used')}; {failed} failed, {broke} broke a limit{counts_say}"]
    else:
        lines = [f"[optimise] {ev.get('search', 0)} evaluation(s) of the {ev.get('budget', 0)} allowed{scan}, method "
                 f"{method.get('used')}; stopped because {stopped}; {failed} failed, {broke} broke a limit{counts_say}"]
    if method.get("why"):
        lines.append(f"[optimise] {method.get('requested')} was asked for, but {method['why']}")
    from . import best_design_report as _report

    if flat := _report.flat_went_on(ev):
        lines.append(f"[optimise] {flat}")
    if stepped := _report.stepped_went_on(ev):
        lines.append(f"[optimise] {stepped}")
    baseline = record.get("baseline") or {}
    base_text = (f"{_fmt(baseline.get('objective'))}{unit}" if baseline.get("objective") is not None
                 else f"no value ({baseline.get('reason') or 'its evaluation failed'})")
    if not baseline.get("feasible") and baseline.get("objective") is not None:
        base_text += ", and it breaks a limit"
    best = record.get("best")
    if best is None:
        lines.append(f"[optimise] no design that meets every limit was found; the baseline "
                     f"({_design(baseline.get('design') or {})}) gives {quantity} = {base_text}")
    else:
        # The value is the largest (smallest) of the search's evaluations: said so from FI's fact of the pick
        # (core/optimise_search.py ``picked_words``), before any check evaluates it again.
        words = _search.picked_words(won_fact, best["objective"], sign=sign, unit=str(objective.get("unit") or ""),
                                     entry=record.get("entry"), exact=exact, fmt=_fmt)
        lines.append(f"[optimise] best design: {_design(best['design'])}: {quantity} = {_fmt(best['objective'])}{unit}"
                     + (f" ({words})" if words else ""))
        imp = record.get("improvement")
        change = (f"; {abs(imp['value']):.6g}{unit} {'better' if imp['better'] else 'not better'}" if imp else "")
        if imp and imp.get("better") and imp.get("beyond_threshold") is False:
            change += ", less than the plan's threshold for better"
        lines.append(f"[optimise] the baseline ({_design(baseline.get('design') or {})}) gives {base_text}{change}")
    compared = (record.get("compared") or {}).get("levels") if isinstance(record.get("compared"), dict) else None
    from . import optimise_search as _osearch

    skipped = [p for p in compared or [] if isinstance(p, dict) and p.get("status") == _osearch.NOT_SEARCHED]
    if compared and best is not None:
        same = [p for p in compared if p.get("same_as")]

        def note(p: dict[str, Any]) -> str:
            top = p.get("best") if isinstance(p.get("best"), dict) else None
            said = (_osearch.picked_note(level_facts.get(_osearch.level_key(p.get("level"))), top["objective"],
                                         unit=str(objective.get("unit") or ""), entry=record.get("entry"), exact=exact,
                                         fmt=_fmt) if top else "")
            return f", {said}" if said else ""

        def shown(p: dict[str, Any]) -> str:
            if p.get("same_as") or p.get("status") == _osearch.NOT_SEARCHED:
                return "not searched on its own"
            return f"{_fmt(p['best']['objective'])}{unit}{note(p)}" if p.get("best") else "no design that meets every limit"

        searched = [p for p in compared if not (p.get("same_as") or p.get("status") == _osearch.NOT_SEARCHED)]
        lines.append(f"[optimise] {len(compared)} alternatives were compared; the best design found is under "
                     f"{_osearch.level_says(best.get('level') or {})}. Best of each: "
                     + "; ".join(f"{_osearch.level_says(p['level'])}: {shown(p)}" for p in searched)
                     + (f"{'; ' if searched else ''}the others were not searched on their own, named below"
                        if len(searched) < len(compared) else "")
                     + (f". {_osearch.picked_shared(sign)}" if any(note(p) for p in searched) else ""))
        lines += [f"[optimise] {x}" for x in comparison_lines(record.get("compared") or {})]
        lines += [f"[optimise] {x}" for x in _osearch.same_as_group_says(same)]
    for p in skipped:  # named whether or not a best design was found
        lines.append(f"[optimise] {_osearch.not_searched_says(p)}")
    lines += [f"[optimise] {x}" for x in record.get("first_round") or []]
    lines += [f"[optimise] note: {x}" for x in record.get("notes") or []]
    for r in continued_rounds(record):
        target = f", toward {quantity} = {_fmt(r['target'])}{unit}" if r.get("target") is not None else ""
        reached = ("; the target was reached at the search's settings" if r.get("target_reached") else
                   "; the target was not reached at the search's settings" if r.get("target") is not None else "")
        who = ("by FI, still improving when its budget ran out" if r.get("by") == "FI" else "at the person's request")
        lines.append(f"[optimise] continued {who} (round {r.get('round')}): {r.get('evaluations')} of "
                     f"{r.get('added')} more evaluation(s){target}, from {_design(r.get('from') or {})}; stopped "
                     f"because {_STOPPED.get(str(r.get('stopped_because')), r.get('stopped_because'))}{reached}")
    settings = record.get("search_settings") or {}
    at = f" ({_design(settings)})" if settings else ""
    if not CHECKS_AT_FINER_SETTINGS:
        lines.append(f"[optimise] the best design is not checked at finer numerical settings in this version of FI: it "
                     f"was found and scored at the search's own settings{at} only, so part of an improvement may be a "
                     "numerical error")
    elif at:
        lines.append(f"[optimise] these values are at the search's own settings{at}; FI checks them at finer settings "
                     "next")
    return lines


def attach_check(quest_root: Path, run: SearchRun, check: dict[str, Any], text: str | None = None) -> None:
    """Put what FI's check at finer settings found (:func:`core.optimum_check.attach_summary`) into
    ``results/best_design.json`` (``check``, ``checked_at_finer_settings``, and its sentence), and keep FI's record of the
    file in step, with the check's hash, so :func:`restore` puts back this copy and a check kept on disk is reused only
    when it is this one. Idempotent: an earlier check's part is replaced."""
    from . import optimum_check as _check

    quest_root = Path(quest_root)
    best_rel, record_rel = BEST_PATH.as_posix(), RECORD.as_posix()
    try:
        best = json.loads(run.files[best_rel])
        saved = json.loads(run.files[record_rel])
    except (KeyError, ValueError, TypeError):
        return
    summary = _check.attach_summary(check, text)
    best["check"] = summary
    target = best.get("target")
    if isinstance(target, dict):
        # Whether the target holds for the design FI checked, at the finest settings (the number a person relies on).
        direction = str((best.get("objective") or {}).get("direction") or "minimise")
        sign = 1.0 if direction == "minimise" else -1.0
        value = summary.get("objective")
        target["reached_at_finest_settings"] = (
            bool(sign * (float(value) - float(target["value"])) <= 0)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and check.get("finished") is not False
            else None)
    # Only a check that finished and had finer settings to use checked anything at finer settings.
    best["checked_at_finer_settings"] = bool(
        check.get("finished") and (check.get("settings") or {}).get("named")
        and (check.get("evaluations") or {}).get("check", 0) > 0)
    if text is not None:
        saved["check_sha256"] = _sha(text.encode("utf-8"))
    says = str(best.get("says") or "")
    for old in (" Found and scored at the search's own numerical settings only; it has not been recomputed at finer "
                "settings.", " Checked at finer numerical settings:"):
        if old in says:
            says = says[:says.index(old)]
    best["says"] = f"{says} Checked at finer numerical settings: {summary['says']}".strip()
    best_text = json.dumps(_search.plain_zero(best), indent=1) + "\n"
    saved["best"] = {"sha256": _sha(best_text.encode("utf-8")), "text": best_text}
    record_text = json.dumps(saved)
    for rel, body in ((BEST_PATH, best_text), (RECORD, record_text)):
        (quest_root / rel).parent.mkdir(parents=True, exist_ok=True)
        (quest_root / rel).write_bytes(body.encode("utf-8"))
    run.files = _files(run.files.get(LEDGER_PATH.as_posix(), ""), best_text, record_text)
    run.record = json.loads(best_text)


# --- the runner the engine uses --------------------------------------------------------------------------------------


#: The one setting the search's own evaluations are judged as by FI's check of the failed trials.
EVALUATIONS_KEY = "the search's evaluations"
NO_CALIBRATION = ("a search for the best design: its intervals and standard errors are not checked against true values "
                  "(only its failed trials are)")


def trial_cells(run: SearchRun, quest_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """What FI's check of the failed trials (core/trial_checks.py) reads for a search: each setting of the coarse scan
    with its own trials (``raw/trials.json``), then the search's evaluations together as one setting, a failed evaluation
    counted as failed. ``(cells, reasons by key)``."""
    from collections import Counter

    from . import trial_checks as _checks

    cells: list[dict[str, Any]] = []
    reasons: dict[str, Any] = {}
    if run.scan:
        try:
            data = json.loads((Path(quest_root) / _trials.RAW_DIRNAME / _trials.SUMMARY_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        cells = [c for c in data.get("cells") or [] if isinstance(c, dict)]
        reasons = dict(_checks.ledger_reasons(quest_root))
    rows = [r for r in run.rows if r.get("event", "evaluation") == "evaluation" and r.get("stage") != "scan"]
    if rows:
        failed = [r for r in rows if r.get("status") != "ok"]
        cells.append({"key": EVALUATIONS_KEY, "planned": len(rows), "ok": len(rows) - len(failed), "failed": len(failed),
                      "metrics": {}})
        reasons[EVALUATIONS_KEY] = Counter(str(r.get("reason") or "the evaluation failed") for r in failed)
    return cells, reasons


def watched_results(protocol: dict[str, Any], design: dict[str, Any] | None = None) -> list[str]:
    """The plan's results, watched for a design that changes none of them (core/optimise_search.py, ``no_effect``) and
    for a compared alternative that gives the same results as the first. Not a result the plan itself expects to stay
    put (an invariant, a fixed-input check, a result the design marks ``may_equal_bound``): its staying put says nothing
    about the design."""
    from . import degenerate_results as _degenerate

    constant = _degenerate.expected_constants(protocol, design)
    return [str(s["id"]) for s in _metric_spec.declared(protocol) if s.get("id") and str(s["id"]) not in constant]


def stamp_design_from(quest_root: Path, rec: dict[str, Any] | None, block: dict[str, Any], results: list[str],
                      log: Any = None, design_reads: dict[str, Any] | None = None) -> bool:
    """Write into the trial record (``raw/trials.json``) and its ledger (``raw/ledger.jsonl``) which design each row ran
    at (:func:`core.optimise_search.design_from`, from ``rec``, FI's record of the pass at the best design, ``None``
    before it). A file is written only when it changes, so stamping twice leaves the bytes as they were. FI's record of
    the run of the trials (``trial_runner.RUN_RECORD``) that held these files keeps holding them: the stamp is FI's own
    writing, not a change of the trials. Returns whether a file changed; never raises (the record stays as it ran).
    ``design_reads``: FI's record of what the code read, when ``rec`` does not carry it (:func:`design_reads_of`)."""
    raw = Path(quest_root) / _trials.RAW_DIRNAME
    summary_path, ledger_path = raw / _trials.SUMMARY_NAME, raw / _trials.LEDGER_NAME
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            return False
        before = _trials._file_hashes(Path(quest_root))
        stamped = _search.design_from(summary, rec, block, results, design_reads=design_reads)
        changed = False
        if stamped != summary:
            summary_path.write_text(json.dumps(stamped, indent=1, allow_nan=True), encoding="utf-8")
            changed = True
        if ledger_path.is_file():
            lines = ledger_path.read_text(encoding="utf-8").splitlines()
            new = _search.design_ledger_lines(lines, stamped)
            if new != lines:
                ledger_path.write_text("\n".join(new) + "\n", encoding="utf-8")
                changed = True
        if changed:
            try:
                run = json.loads((Path(quest_root) / _trials.RUN_RECORD).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                run = None
            if isinstance(run, dict) and run.get("files") == before:
                run["files"] = _trials._file_hashes(Path(quest_root))
                if isinstance(run.get("reuse"), dict) and run["reuse"].get("outputs") == before:
                    run["reuse"]["outputs"] = run["files"]
                (Path(quest_root) / _trials.RUN_RECORD).write_text(json.dumps(run, allow_nan=True, default=str),
                                                                    encoding="utf-8")
        return changed
    except Exception as exc:  # noqa: BLE001 -- the record stays as it ran; the tables still open with which design
        if log is not None:
            log.warning("[optimise] could not record which design each setting ran at (%s)", type(exc).__name__)
        return False


def _restamp(quest_root: Path, rec: dict[str, Any] | None, block: dict[str, Any], results: list[str], log: Any = None,
             design_reads: dict[str, Any] | None = None) -> bool:
    """:func:`stamp_design_from` for a trial record FI wrote before it stamped its rows, from ``rec`` (FI's record of the
    pass at the best design, :data:`core.optimise_search.AT_BEST_RECORD`, as it is on disk). A finished pass whose hash was
    of the record as it stood gets the hash of the stamped one, so the pass stays kept. Returns whether a file changed."""
    summary_path = Path(quest_root) / _trials.RAW_DIRNAME / _trials.SUMMARY_NAME
    try:
        before = _sha(summary_path.read_bytes())
    except OSError:
        return False
    if not stamp_design_from(quest_root, rec, block, results, log, design_reads):
        return False
    if isinstance(rec, dict) and rec.get("done") and rec.get("trials_sha256") == before:
        try:
            rec = {**rec, "trials_sha256": _sha(summary_path.read_bytes())}
            (Path(quest_root) / _search.AT_BEST_RECORD).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        except OSError:
            pass
    return True


def stamp_stored(quest_root: Path, protocol: Any, design: dict[str, Any] | None = None, log: Any = None) -> bool:
    """A search study's trial record that an FI before :func:`stamp_design_from` wrote (a stored study, or one resumed
    after its run) gets which design each row ran at, from FI's record of the pass at the best design as it stands (none:
    the rows are the coarse scan's). Only a search with a coarse scan, and only a record none of whose settings is stamped
    yet; the search's own copy of the scan is left as it was taken. Returns whether a file changed; never raises."""
    try:
        block = _plan.normalize(block_of(protocol))[0] or block_of(protocol) or {}
        if not (isinstance(block.get("grid"), dict) and block["grid"]):
            return False
        summary_path = Path(quest_root) / _trials.RAW_DIRNAME / _trials.SUMMARY_NAME
        if not summary_path.is_file():
            return False  # no trial record (yet): nothing to stamp, and nothing to say at every write
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        top = [c for c in (summary.get("cells") or []) if isinstance(c, dict) and c.get("level") is None
               and isinstance(c.get("cell"), dict)] if isinstance(summary, dict) else []
        if not top or any(isinstance(c.get(_search.DESIGN_FROM), dict) for c in top):
            return False
        try:
            rec = json.loads((Path(quest_root) / _search.AT_BEST_RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rec = None
        if isinstance(rec, dict) and rec.get("done") and rec.get("trials_sha256") != _sha(summary_path.read_bytes()):
            if log is not None:  # as the kept pass of run_at_best: a finished pass of another trial record is not this one's
                log.info("[optimise] the stored pass at the best design is of another trial record: its rows are left unstamped")
            return False
        reads = None
        if not isinstance(rec, dict):  # no record of the pass: FI's record of what the code read is the search's own
            try:
                reads = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8")).get("design_reads")
            except (OSError, ValueError, AttributeError):
                reads = None
        return _restamp(quest_root, rec if isinstance(rec, dict) else None, block, watched_results(protocol, design), log,
                        reads if isinstance(reads, dict) else None)
    except Exception as exc:  # noqa: BLE001 -- the record stays as it is; its tables still open with which design
        if log is not None:
            log.warning("[optimise] could not record which design each setting of the stored study ran at (%s)",
                        type(exc).__name__)
        return False


def _keep_start_where_worse(quest_root: Path, rows: list[dict[str, Any]], block: dict[str, Any], log: Any,
                            skip: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """After the settings ran again at the best design: a setting where that design measured worse than the starting design
    did in the coarse scan (:func:`core.optimise_search.keep_start_where_worse`) gets the scan's rows back, in the trial
    record and its ledger; ``rows`` then say so; not at an alternative in ``skip`` (its rows read none of the design).
    Never raises: on any fault the record stays as it ran."""
    raw = quest_root / _trials.RAW_DIRNAME
    try:
        again = json.loads((raw / _trials.SUMMARY_NAME).read_text(encoding="utf-8"))
        scan = json.loads((quest_root / SCAN_DIR / _trials.SUMMARY_NAME).read_text(encoding="utf-8"))
        kept, new_rows, reverted = _search.keep_start_where_worse(again, scan, rows, block, skip=skip or ())
        if not reverted:
            return rows
        _swap_in_scan(quest_root, kept, reverted)
        if log is not None:
            log.warning("[optimise] at %d of the settings the best design found measured worse than the starting design "
                        "on the fresh runs; those settings keep the starting design's rows", len(reverted))
        return new_rows
    except Exception as exc:  # noqa: BLE001 -- the record stays as it ran; the tables still say which design it is at
        if log is not None:
            log.warning("[optimise] could not compare the settings at the best design with the starting design (%s)",
                        type(exc).__name__)
        return rows


def _swap_in_scan(quest_root: Path, kept: dict[str, Any], reverted: list[tuple[str, str]]) -> None:
    """Write ``kept`` as the trial record (``raw/trials.json``) and its ledger with the lines of each entry taken out
    (``reverted``: ``(key taken out, key of the scan's entry put in)``) replaced by the coarse scan's lines of the entry put
    in (:func:`_keep_start_where_worse`, :func:`_keep_finished`)."""
    raw = quest_root / _trials.RAW_DIRNAME
    taken = {old for old, _ in reverted}
    put = {start for _, start in reverted}

    def ours(key: Any, keys: set[str]) -> bool:
        return isinstance(key, str) and any(key == k or key.startswith(k + ",") for k in keys)

    def lines(path: Path) -> list[str]:
        return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []

    def cell_of(line: str) -> Any:
        try:
            return json.loads(line).get("cell")
        except (ValueError, AttributeError):
            return None

    ledger = [line for line in lines(raw / _trials.LEDGER_NAME) if not ours(cell_of(line), taken)]
    ledger += [line for line in lines(quest_root / SCAN_DIR / _trials.LEDGER_NAME) if ours(cell_of(line), put)]
    (raw / _trials.SUMMARY_NAME).write_text(json.dumps(kept, indent=2), encoding="utf-8")
    (raw / _trials.LEDGER_NAME).write_text("\n".join(ledger) + "\n", encoding="utf-8")


def _keep_finished(quest_root: Path, ran: list[Any], cells: list[dict[str, Any]], rows: list[dict[str, Any]],
                   block: dict[str, Any], runs: int, log: Any,
                   as_scanned: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]] | str:
    """After the settings ran again at the best design (``ran``: the trial runner's cells, one per setting of ``cells``):
    a setting the time left cut off keeps the runs that finished (every run whose row is not
    :data:`core.trial_runner.OUT_OF_TIME`; one that failed for another reason ran), and one with none gets the coarse scan's
    entries back (:func:`core.optimise_search.start_where_none_ran`). Returns ``(rows, record fields)``: the pass's own
    ``runs_each`` (``{setting key: runs that ran}``) and ``short`` (``whole``, ``part``, ``none``, ``not_run``, as
    :func:`core.disclosure._setting_counts` counts a ledger), both before any setting goes back for measuring worse than
    the start, and ``why`` when the time cut off a run. Returns why the pass cannot be kept instead (no setting finished a
    run; no setting at the best design is left once those with none go back, the others being of an alternative not
    searched; or the scan's rows could not be put back), and the caller puts the scan back whole. ``as_scanned``: the
    pass runs the settings as the coarse scan ran them (its whys say so)."""
    def finished(cell: Any) -> int:
        return sum(1 for r in getattr(cell, "rows", None) or []
                   if not str((r or {}).get("reason") or "").startswith(_trials.OUT_OF_TIME))

    if len(ran) != len(cells):  # FI's trial runner gives one per setting; a record without one cannot be kept
        return (f"the time left ran out after {sum(1 for c in ran if finished(c))} of the {len(cells)} settings ran "
                "again")
    runs_each: dict[str, int] = {}
    planned: dict[str, int] = {}
    for cell in ran:
        got = list(getattr(cell, "rows", None) or [])
        runs_each[cell.key] = finished(cell)
        planned[cell.key] = int(getattr(cell, "planned", 0) or len(got))
    if not any(runs_each.values()):
        return _search.pass_none_ran_why(len(cells), as_scanned)
    none = [k for k, n in runs_each.items() if n == 0]
    if none:
        why_not = ("a setting the time left cut off had no row of the coarse scan to go back to, so the whole scan was put "
                   "back")
        best = sum(1 for r in rows if r.get("at") == "best")
        try:
            raw = quest_root / _trials.RAW_DIRNAME
            again = json.loads((raw / _trials.SUMMARY_NAME).read_text(encoding="utf-8"))
            scan = json.loads((quest_root / SCAN_DIR / _trials.SUMMARY_NAME).read_text(encoding="utf-8"))
            kept, swapped, reverted = _search.start_where_none_ran(again, scan, rows, block, none)
            if len(reverted) < len(none):
                return why_not
            if best and not any(r.get("at") == "best" for r in swapped):
                # only settings of an alternative not searched finished: no row is left at the best design, and the
                # tables would open with it
                return _search.pass_none_ran_why(len(cells), at_best=best)
            _swap_in_scan(quest_root, kept, reverted)
            rows = swapped
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return why_not
        if log is not None:
            log.warning("[optimise] the time left cut off every run of %d of the settings at the best design; those "
                        "settings keep the starting design's rows", len(none))
    short = {"whole": sum(1 for k, n in runs_each.items() if n >= planned[k]),
             "part": sum(1 for k, n in runs_each.items() if 0 < n < planned[k]), "none": len(none),
             "not_run": sum(max(0, planned[k] - n) for k, n in runs_each.items())}
    why = _search.pass_short_why(runs, runs_each)
    return rows, {"runs_each": runs_each, "short": short, **({"why": why} if why else {})}


async def run_at_best(executor: Any, python: Any, quest_root: Path, module: str, protocol: dict[str, Any], *,
                      base_seed: int, timeout_s: int, env: dict[str, str] | None = None, log: Any = None,
                      at_once: int = 1, run_id: str = "", design: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every setting of the coarse scan run again at the best design the search found for its alternative
    (:func:`core.optimise_search.at_best_plan`), on seeds the search did not choose it on. A simulation with randomness
    gets the plan's ``runs_per_setting`` when the time left (``timeout_s``) fits that many runs per setting at the price
    of a run in the search's own coarse scan, as many as fit when fewer, and never fewer than FI's own count: two runs, the
    fewest that give a spread between runs, or the search's runs per design when higher
    (:func:`core.optimise_search.settings_runs`, :func:`~core.optimise_search.rerun_price`,
    :func:`~core.optimise_search.rerun_count`). The record keeps the count asked for (``asked``), the plan's fewest, the
    runs per setting that fit (``fit``), the price of one run at every setting (``price_s``), the time left and, once the
    pass finished, its settings' process times added up (``settings_s``, which a rerun of the delivered study needs as
    well: :func:`core.rerun_check.time_allowed`). It writes the trial record (``raw/trials.json``,
    ``raw/ledger.jsonl``) that the analysis, FI's tables and the paper's numbers read, and FI's record of which design each
    row is at (:data:`core.optimise_search.AT_BEST_RECORD`). When the time left cuts off runs, the runs that finished are
    kept (``runs_each`` and ``short`` say how many, :func:`_keep_finished`) and a setting with none keeps the scan's rows;
    when no setting finished a run, the scan's own record (the search's copy) is put back, and the record says the rows are
    at the starting design and why. Every way out
    writes into the trial record which design each row ran at (:func:`stamp_design_from`). Returns the record."""
    quest_root = Path(quest_root)
    block = _plan.normalize(block_of(protocol))[0] or block_of(protocol) or {}
    entry = _trials.study_entry(_trials.entries(quest_root / module))
    thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None
    seed = int(base_seed) + _search.AT_BEST_SEED_OFFSET
    today, wanted, fewest = _search.settings_runs(protocol, block, entry)
    runs = today
    rec: dict[str, Any] = {"schema": _search.AT_BEST_SCHEMA, "done": False, "seed": seed, "runs": runs, "asked": wanted,
                           "fewest": fewest}
    # FI's record of which design variables the runs read (the search's, :func:`design_reads_of`), on every way out: when
    # the scan's rows read none of the design while the search's calls read some, the settings are run again as the scan
    # ran them, with no design swapped in and no revert (core/optimise_search.py ``design_ignored``).
    try:
        reads = json.loads((quest_root / RECORD).read_text(encoding="utf-8")).get("design_reads")
    except (OSError, ValueError, AttributeError):
        reads = None
    reads = reads if isinstance(reads, dict) else None
    as_scanned = _search.design_ignored(reads)
    if reads is not None:
        rec["design_reads"] = reads

    def put_scan_back() -> None:
        for name in _scan_names():
            source = quest_root / SCAN_DIR / name
            if source.is_file():
                shutil.copyfile(source, quest_root / _trials.RAW_DIRNAME / name)

    results = watched_results(protocol, design)

    def write(out: dict[str, Any]) -> dict[str, Any]:
        stamp_design_from(quest_root, out, block, results, log)
        if out.get("done"):
            try:  # the hash is of the trial record as it stands, stamped
                out = {**out, "trials_sha256": _sha((quest_root / _trials.RAW_DIRNAME / _trials.SUMMARY_NAME).read_bytes())}
            except OSError:
                pass
        path = quest_root / _search.AT_BEST_RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        if log is not None:
            log.info("[optimise] %s", _search.at_best_says(out))
        return out

    try:
        summary = json.loads((quest_root / SCAN_DIR / _trials.SUMMARY_NAME).read_text(encoding="utf-8"))
        best = json.loads((quest_root / BEST_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return write({**rec, "why": "the search's record of its coarse scan or of its best design could not be read"})
    if not entry:
        return write({**rec, "why": "the simulation defines neither run_cell nor run_trial"})
    cells, rows, why = _search.at_best_plan(summary, best, block, as_scanned=as_scanned)
    if why:
        return write({**rec, "why": why})
    # Already done for these settings, these designs, this seed and this ask, and the trial record is still the one it
    # wrote (the analysis is run again on a kept search, or repaired): kept, not run again. This comes before the count is
    # fitted to the time left, which differs on a re-entry.
    inputs = _search.at_best_inputs(cells, seed, wanted)
    try:
        old = json.loads((quest_root / _search.AT_BEST_RECORD).read_text(encoding="utf-8"))
        written = _sha((quest_root / _trials.RAW_DIRNAME / _trials.SUMMARY_NAME).read_bytes())
    except (OSError, ValueError):
        old, written = None, ""
    if _search.at_best_kept(old, cells, seed, wanted, written):
        if log is not None:
            log.info("[optimise] every setting was already run again %s, for these designs and seeds: kept",
                     "as the coarse scan ran them" if as_scanned else "at the best design found")
        # A record written before FI stamped its rows gets the stamp now, and the record the new hash, so it stays kept.
        if _restamp(quest_root, old, block, results, log):
            try:
                old = json.loads((quest_root / _search.AT_BEST_RECORD).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return old
    if timeout_s < 1:
        put_scan_back()
        return write({**rec, "why": "no time was left after the search and its check"})
    # The runs: the plan's count when the time left fits it at the price of a run in the search's own coarse scan (only
    # when FI's record of that scan's wall time is this search's), as many as fit when fewer, never fewer than FI's own.
    try:
        search_key = json.loads((quest_root / RECORD).read_text(encoding="utf-8")).get("key")
    except (OSError, ValueError, AttributeError):
        search_key = None
    price = _search.rerun_price(_run_facts.read(quest_root).get("trials_run"), len(cells), search_key)
    fit = int(timeout_s // price) if price else None
    runs = _search.rerun_count(today, wanted, fit)
    rec = {**rec, "runs": runs, "fit": fit, "price_s": None if price is None else round(price, 2),
           "left_s": int(timeout_s)}
    try:
        trial_run = await _trials.run_trials(
            executor, python, quest_root, module, {}, runs_per_setting=runs, base_seed=seed,
            deterministic=entry == "run_cell", timeout_s=int(timeout_s), env=env, thresholds=thresholds, paired=True,
            in_each_run=_search.in_each_run(block) or None, at_once=at_once, run_id=run_id, cell_list=cells,
            kind="scan")
    except Exception as exc:  # noqa: BLE001 -- the tables then show the scan, and say so
        put_scan_back()
        why = (f"the run of the settings {'as the coarse scan ran them' if as_scanned else 'at the best design'} "
               "stopped on an error")
        if log is not None:
            log.warning("[optimise] %s (%s)", why, type(exc).__name__)
        return write({**rec, "why": why, "error": type(exc).__name__})
    # A setting the time left cut off keeps the runs that finished, one with none the scan's rows; the scan is put back
    # whole only when no setting finished a run (:func:`_keep_finished`).
    kept = _keep_finished(quest_root, list(trial_run.cells), cells, rows, block, runs, log, as_scanned)
    if isinstance(kept, str):
        put_scan_back()
        return write({**rec, "why": kept})
    rows, rec = kept[0], {**rec, **kept[1]}
    if reads is not None:  # what the pass's own rows read, beside the scan's
        rec = {**rec, "design_reads": {**reads, "pass": _trials.design_read_facts(
            _trials.cell_rows(trial_run.cells), reads.get("names") or [])}}
    if not as_scanned:
        rows = _keep_start_where_worse(quest_root, rows, block, log, skip=_search.unread_alternatives(reads))
    # The pass's own time, each setting's process added up (None when one has none): a rerun of the delivered study runs
    # the pass one setting after another, so it needs this much too (core/rerun_check.py ``time_allowed``).
    walls = [getattr(c, "wall_s", None) for c in trial_run.cells]
    own = (round(float(sum(walls)), 2) if walls and all(isinstance(w, (int, float)) and not isinstance(w, bool)
                                                         for w in walls) else None)
    return write({**rec, "done": True, "rows": rows, "settings": len(cells), "inputs": inputs, "settings_s": own,
                  **({"as_scanned": True} if as_scanned else {})})


class OptimisationRunner:
    """Stands in for the executor when the plan is a search for the best design, as ``trial_runner.TrialsRunner`` does
    for a measurement: running ``experiment.py`` first runs the search (:func:`run_search`), then the analysis, with
    ``FI_OPTIMISATION`` naming FI's ledger and ``FI_BEST_DESIGN`` its best-design file (and ``FI_TRIALS`` the coarse
    scan's per-setting results, when there was one). ``failed_script`` says which script to repair; ``last`` keeps the
    search for the checks after it."""

    def __init__(self, executor: Any, *, quest_root: Path, protocol: Any, simulate: Path, analysis: Path,
                 log: Any = None, frozen: Any = False, repairs_left: Any = None, at_once: int = 1,
                 stop_flat: Any = True, design: Any = None) -> None:
        self.executor = executor
        #: The plan's design (a dict, or a callable asked at each run): its ``result_assertions`` say which results may
        #: honestly sit on their bound (``may_equal_bound``), so a search is not sent back for them.
        self._design = design
        #: How many evaluations that do not depend on each other run at the same time (the coarse scan's settings, the
        #: check's designs at each finer level): ``execution.settings_at_once``.
        self.at_once = max(1, int(at_once or 1))
        #: Seconds of the time limit kept for FI's check of the best design when the study was too long to finish (set by
        #: the run's sizing, core/run_checks.py): the coarse scan and the search stop that much sooner.
        self.check_reserve_s = 0.0
        #: Seconds from the start of the run at which the search must stop, from FI's cost model (core/cost_model.py): the
        #: time left for the check and for the analysis is kept. ``None``: only ``check_reserve_s`` is kept.
        self.search_deadline_s: float | None = None
        #: The searches the time allowed fits, when a commissioned study compares more alternatives than that
        #: (core/run_checks.py); the others are not searched and the record says so. ``None``: every one is searched.
        self.searches_that_fit: int | None = None
        #: The evaluations each of those searches fits, when fewer than a search needs (the record then says so).
        self.evaluations_each: int | None = None
        #: The id of a cut study (set by the run's sizing): written into the scan's ledger and the search's record, so the
        #: disclosure reads only this run's files.
        self.run_id = ""
        #: Whether a repair of the simulation is left (a bool, or a callable asked at each run): FI's check of the failed
        #: trials (core/trial_checks.py) sends a fault back only while one is.
        self._repairs_left = repairs_left
        #: The fault FI's check of the failed trials found on the last run (the engine's stop once the repairs are spent).
        self.trial_fault: dict[str, Any] | None = None
        #: Whether the study is frozen for its confirm run (a bool, or a callable asked at each run): the search is
        #: then not run again (:func:`run_search`).
        self._frozen = frozen
        #: Whether a search whose objective does not move stops and hands that fact back (a bool, or a callable asked at
        #: each run): off once the plan has been revised for it.
        self._stop_flat = stop_flat
        self.quest_root = Path(quest_root)
        self._protocol = protocol
        self.simulate = Path(simulate)
        self.analysis = Path(analysis)
        self.log = log
        self.failed_script: str | None = None
        #: The seconds the analysis alone took in the last run (``None``: it did not run): what running it again takes.
        self.analysis_s: float | None = None
        #: Why the last run was sent back as a simulation that does not use its inputs (core/flat_output.py), or ``None``.
        self.flat: str | None = None
        #: What FI measured of a search that stopped because its objective did not move (the search's fact, with the
        #: results that are timings named ``unsteady``), or ``None``.
        self.flat_objective: dict[str, Any] | None = None
        #: The plain stop of a study whose kept search cannot be used (:attr:`SearchRun.frozen_stop`), or ``None``: the
        #: engine ends the quest with it, with no repair of any script (it reads this right after the run).
        self.plain_stop: str | None = None
        #: The observation of settings that changed no result (core/flat_output.py), for the analysis and the writer.
        self.no_difference: str | None = None
        self.last: SearchRun | None = None
        #: FI's check at finer settings, from memory: ``(its text, the key it is kept under)``.
        self.last_check: tuple[str | None, str | None] = (None, None)
        #: The rounds a person asked for (``.fi/optimisation/continue.json``) as FI wrote them, before any script ran.
        self._rounds: bytes | None = None
        self._rounds_read = False

    def _design_now(self) -> dict[str, Any] | None:
        design = self._design() if callable(self._design) else self._design
        return design if isinstance(design, dict) else None

    def _put_back_rounds(self) -> bool:
        """Put back the rounds file FI wrote, wherever a script changed or removed it (its budget is the evidence
        ladder's allowance)."""
        if not self._rounds_read:
            return False
        path = self.quest_root / ROUNDS_PATH
        try:
            now = path.read_bytes() if path.is_file() else None
        except OSError:
            now = None
        if now == self._rounds:
            return False
        if self._rounds is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self._rounds)
        return True

    def _is_frozen(self) -> bool:
        return bool(self._frozen() if callable(self._frozen) else self._frozen)

    def kept_search(self, env: dict[str, str] | None = None) -> dict[str, Any] | None:
        """The best-design record of the search FI already ran for this simulation and plan, as the next run would use it
        (:func:`kept_search`, with the seed and the stops that run is given); ``None`` when there is none, and for a
        frozen study's confirm run (which keeps exploration's search in its own way)."""
        if self._is_frozen():
            return None
        protocol = (self._protocol() if callable(self._protocol) else self._protocol) or {}
        if not isinstance(protocol, dict) or block_of(protocol) is None:
            return None
        return kept_search(self.quest_root, self.simulate.relative_to(self.quest_root).as_posix(), protocol,
                           **self._search_key_args(env))

    def _search_key_args(self, env: dict[str, str] | None) -> dict[str, Any]:
        """The seed and the stops the next run gives :func:`run_search` (parts of the search's key)."""
        return {"base_seed": int((env or {}).get("FI_REPLICATE_SEED") or 0),
                "stop_flat": bool(self._stop_flat() if callable(self._stop_flat) else self._stop_flat),
                "stop_stepped": self._stepped_repair_left(), "stop_unchanged": self._unchanged_repair_left(),
                "stop_unread": self._unread_repair_left()}

    def started_evaluations(self, env: dict[str, str] | None = None) -> int:
        """The evaluations a search the next run would go on with holds in its journal (:func:`started_search`, with the
        seed and the stops that run is given): ``0`` when no search of this simulation and plan stopped before its end."""
        protocol = (self._protocol() if callable(self._protocol) else self._protocol) or {}
        if not isinstance(protocol, dict) or block_of(protocol) is None:
            return 0
        return started_search(self.quest_root, self.simulate.relative_to(self.quest_root).as_posix(), protocol,
                              **self._search_key_args(env))

    def put_back(self) -> bool:
        """Put FI's own record of the search and of its check back, from memory, wherever a script changed them."""
        from . import optimum_check as _check

        put_back = self._put_back_rounds()
        put_back = (restore(self.quest_root, self.last.files) if self.last is not None and self.last.files
                    else False) or put_back
        text, key = self.last_check
        if text is not None:
            put_back = _check.restore(self.quest_root, text, key) or put_back
        return put_back

    async def execute(self, cmd: list[str], *, cwd: Path, timeout_s: int, env: dict[str, str] | None = None) -> Any:
        with _step_writes.watching(self.quest_root) as self._steps:  # which step wrote which result file (core/step_writes.py)
            return await self._execute(cmd, cwd=cwd, timeout_s=timeout_s, env=env)

    async def _execute(self, cmd: list[str], *, cwd: Path, timeout_s: int, env: dict[str, str] | None = None) -> Any:
        from core.execution import ExecutionResult

        if len(cmd) != 2 or Path(cmd[1]).name != self.analysis.name:
            # Any other script (a replot, a helper) runs as it is; what it changed of FI's record is put back after it.
            result = await self.executor.execute(cmd, cwd=cwd, timeout_s=timeout_s, env=env)
            if self.put_back() and self.log is not None:
                self.log.warning("[optimise] %s changed FI's record of the search or of its check; FI's own copy was "
                                 "put back", Path(cmd[-1]).name if cmd else "a script")
            return result
        started = time.monotonic()
        self.analysis_s = None
        self.flat = None
        self.flat_objective = None
        self.plain_stop = None
        self.trial_fault = None
        protocol = (self._protocol() if callable(self._protocol) else self._protocol) or {}
        if block_of(protocol) is None:
            self.failed_script = None
            return ExecutionResult(returncode=1, stdout="", duration_s=0.0,
                                   stderr="the plan is a search for the best design but its protocol has no "
                                          "optimisation block: nothing can be searched")
        if not self.simulate.is_file():
            self.failed_script = None
            return ExecutionResult(returncode=1, stdout="", duration_s=0.0,
                                   stderr=f"code/{self.simulate.name} is missing: a search for the best design needs the "
                                          "simulation in its own script, defining run_cell(cell) (or run_trial(cell, "
                                          "trial_id, seed)), which FI calls once for each design it tries; the analysis "
                                          f"is {self.analysis.name}. Nothing was searched.")
        base = int((env or {}).get("FI_REPLICATE_SEED") or 0)
        try:
            self._rounds = (self.quest_root / ROUNDS_PATH).read_bytes() if (self.quest_root / ROUNDS_PATH).is_file() \
                else None
        except OSError:
            self._rounds = None
        self._rounds_read = True
        most, each = self.searches_that_fit, self.evaluations_each

        async def search(limit_s: int) -> SearchRun:
            return await run_search(self.executor, cmd[0], self.quest_root,
                                    self.simulate.relative_to(self.quest_root).as_posix(), protocol,
                                    timeout_s=limit_s, env=env, log=self.log,
                                    frozen=self._is_frozen(), at_once=self.at_once, run_id=self.run_id,
                                    design=self._design_now(), most=most, each=each, **self._search_key_args(env))

        # The check never keeps more than half the run's limit, the rule the sizing follows (core/cost_model.py): a reserve
        # sized against an earlier, longer limit (FI's timing or a speed-up attempt ran in between and spent some of it)
        # is held to half of the limit the run has now, so the search is never left with nothing by a stale number.
        search_s = int(timeout_s - min(float(self.check_reserve_s), float(timeout_s) / 2.0))
        if self.search_deadline_s is not None:
            search_s = min(search_s, int(self.search_deadline_s))
        if search_s < 1:
            # Nothing is left for the scan and the search once the check's time is kept: they do not start, and the check
            # does not lose its time to a search given a second it does not have.
            self.failed_script = None
            return ExecutionResult(
                returncode=1, stdout="", duration_s=time.monotonic() - started, timed_out=True,
                stderr=f"The run's time limit (execution.timeout_s = {timeout_s} s) leaves nothing for the search once the time "
                       "for FI's check of the best design is kept: the search was not started.")
        # The designs the sources report as better, computed beside the baseline (core/better_cases.py): the search gives up
        # the time of this test of it. A frozen study's search is not run again, and neither is its test.
        from . import better_cases as _better

        known = None if self._is_frozen() else _better.Test(
            self.executor, cmd[0], self.quest_root, self.simulate.relative_to(self.quest_root).as_posix(), protocol,
            base_seed=base, env=env, log=self.log, at_once=self.at_once)
        held = await known.before(search_s) if known is not None else 0
        searching = time.monotonic()
        if held and most and each:
            block = _plan.normalize(block_of(protocol))[0] or {}
            fits = int(most * each * (search_s - held) / search_s)
            most = max(1, min(most, fits // _search.least_with_references(block)))
            each = fits // most
        search_s = max(1, search_s - held)
        run = await search(search_s)
        run = await self._continue_while_improving(run, search, protocol, searching, search_s)
        self.last = run
        # The coarse scan's settings that changed no result (core/flat_output.py), kept in the search's record so a
        # search used again says it too.
        self.no_difference = str((run.record or {}).get("scan_settings_without_effect") or "") or None
        if self.log is not None and not run.reused:
            for line in summary_lines(run.record):
                self.log.info("%s", line)
        if run.problems and not run.load_error:
            # The plan's block cannot drive a search, or a study's kept search cannot be used: nothing in the scripts can
            # fix that. The second is handed to the engine as a plain stop (it never goes to a repair).
            self.failed_script = None
            if run.frozen_stop:
                self.plain_stop = "; ".join(run.problems)
            return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                                   stderr="FI's search for the best design could not start: " + "; ".join(run.problems))
        if run.ok_evaluations == 0:
            self.failed_script = self.simulate.name
            stopped = ((run.record or {}).get("evaluations") or {}).get("stopped_because")
            if stopped == "time":
                return ExecutionResult(
                    returncode=1, stdout="", duration_s=time.monotonic() - started, timed_out=True,
                    stderr=f"{run.stderr}\nThe run's time limit (execution.timeout_s = {timeout_s} s) ran out before any "
                           "design was evaluated. Each evaluation of the simulation must fit, many times over, in "
                           "that time: make one evaluation faster, or raise execution.timeout_s.".strip())
            reason = run.load_error or next((r.get("reason") for r in run.rows if r.get("reason")),
                                            "every evaluation failed")
            return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                                   stderr=f"{run.stderr}\nFI's search for the best design got no result from the "
                                          f"simulation: {reason}".strip())
        # More than half of the search's evaluations (or of a scan setting's trials) failed: the best design would rest on
        # the few that survived. Sent back to be repaired while a repair is left, then a stop (core/trial_checks.py).
        if (sent := self._check_trials(run, started)) is not None:
            return sent
        # The first designs of the search, which between them moved every number of the design, all gave the baseline's
        # results (core/optimise_search.py stopped it then, not after its whole budget): FI measured that the design
        # changes nothing at the settings the search holds, whatever the code seems to read.
        no_effect = ((run.record or {}).get("evaluations") or {}).get("no_effect")
        if isinstance(no_effect, dict):
            return self._flat_result(_flat.no_effect_search(no_effect, _plan.normalize(block_of(protocol))[0]
                                                            or block_of(protocol) or {}), run, started)
        # The objective did not move at any of the designs sampled across the whole range (core/optimise_search.py stopped
        # it then): nothing to check and nothing to analyse. The plan is told what FI measured.
        evaluations = (run.record or {}).get("evaluations") or {}
        # The objective is counted in whole steps of one of the search's numerical settings: the simulation is sent back
        # once to read it between the points of that setting's scan.
        unchanged = (run.record or {}).get("scan_unchanged")
        if evaluations.get("stopped_because") == "scan_unchanged" and isinstance(unchanged, dict):
            return self._unchanged_result(unchanged, run, started)
        # The scan's rows ignore the design FI gives them (a search of the code's own inside each row): sent back once.
        unread = (run.record or {}).get("design_unread")
        if evaluations.get("stopped_because") == "design_unread" and isinstance(unread, dict):
            return self._unread_result(unread, run, started)
        stepped = evaluations.get("stepped_objective")
        if evaluations.get("stopped_because") == "stepped_objective" and isinstance(stepped, dict):
            return self._stepped_result(stepped, run, started, _plan.normalize(block_of(protocol))[0] or {})
        fact = evaluations.get("flat_objective")
        if evaluations.get("stopped_because") == "flat_objective" and isinstance(fact, dict):
            return self._flat_objective_result(fact, run, started)
        # A search in which every design gave the very same numbers, and whose simulation's code never lets the design reach
        # what it returns, is not a result: the simulation does not use the design it is given. It is sent back to be repaired
        # like one that does not run (core/flat_output.py). The same numbers from a simulation that does read the design are
        # an observed plateau, not a fault.
        norm_block = _plan.normalize(block_of(protocol))[0] or block_of(protocol) or {}
        from . import degenerate_results as _degenerate

        try:
            sim_text = self.simulate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            sim_text = None
        flat = _flat.flat_search(run.rows, str((norm_block.get("objective") or {}).get("quantity") or "the objective"),
                                 source=sim_text, expected=_degenerate.expected_constants(protocol, self._design_now()))
        if flat is not None:
            return self._flat_result(flat, run, started)
        if known is not None:
            await known.after(run.record, run.rows)
        # FI checks the best design at finer settings (core/optimum_check.py), within the same time limit as the search. A check that
        # fails is the study's result, reported and carried on with; one that cannot run is recorded as not finished.
        # The check shares the one time limit with the search (``execution.timeout_s`` bounds the whole call): it gets what the
        # search left, not a whole limit of its own, which let a search that used the limit be followed by a check of up to
        # as long again (72 runs past an 8 h limit). A check that finds no time left is recorded as not finished.
        check_left = max(1, int(timeout_s) - int(time.monotonic() - started))
        check_text, check_key = await self._check(cmd[0], run, protocol, base, check_left, env)
        self.last_check = (check_text, check_key)
        try:
            checked = json.loads(check_text) if check_text else None
        except ValueError:
            checked = None
        flat = _flat.flat_search_check(checked, norm_block, source=sim_text,
                                       expected=_degenerate.expected_constants(protocol, self._design_now()))
        if flat is not None:
            return self._flat_result(flat, run, started)
        if run.scan:
            from .cost_model import ANALYSIS_RESERVE_S

            # Every setting the scan ran, run again at the best design found for its alternative: the per-setting
            # tables, the figures and the paper's numbers then show the design the study found, not the one it started
            # from (core/optimise_search.py ``at_best_plan``). What it could not do, it says, and the scan stays.
            await run_at_best(self.executor, cmd[0], self.quest_root, self.simulate.relative_to(self.quest_root).as_posix(),
                              protocol, base_seed=base, env=env, log=self.log, at_once=self.at_once, run_id=self.run_id,
                              design=self._design_now(),
                              timeout_s=max(0, int(timeout_s) - int(time.monotonic() - started) - int(ANALYSIS_RESERVE_S)))
        else:  # no scan: no setting was run again, and an earlier run's record of it does not stand for this one
            (self.quest_root / _search.AT_BEST_RECORD).unlink(missing_ok=True)
        analysis_env = {**(env or {}), LEDGER_ENV: LEDGER_PATH.as_posix(), BEST_ENV: BEST_PATH.as_posix(),
                        "FI_RAW_DIR": _trials.RAW_DIRNAME}
        if check_text is not None:
            from . import optimum_check as _check

            analysis_env[_check.CHECK_ENV] = _check.CHECK_PATH.as_posix()
        from . import extremes as _extremes

        trials = Path(_trials.RAW_DIRNAME) / _trials.SUMMARY_NAME
        if run.scan:
            analysis_env[_trials.RESULTS_ENV] = trials.as_posix()
            # FI's own value of each result the plan declares largest or smallest, from the scan's record the analysis
            # reads (rewritten at the best design above), beside it, as for a measurement (core/trial_runner.py): the
            # analysis is told to draw such a result only from there (core/extremes.py ``AGENT_RULE``).
            _extremes.provide(analysis_env, self.quest_root, self.quest_root / trials, protocol)
        else:  # no scan, no record of this run's trials: an older file is never handed on
            (self.quest_root / Path(_trials.RAW_DIRNAME) / _extremes.FILE_NAME).unlink(missing_ok=True)
            analysis_env.pop(_extremes.ENV, None)
        from .finding_repair import note_files_given

        note_files_given(self.quest_root, analysis_env)
        self._steps.mark(_step_writes.SIMULATION)
        result = await self.executor.execute(cmd, cwd=cwd, timeout_s=timeout_s, env=analysis_env)
        self.analysis_s = result.duration_s
        self._steps.mark(_step_writes.ANALYSIS)
        # FI's own copy, from memory: a script that also rewrote FI's record of the files cannot make its version stand.
        put_back = self._put_back_rounds()
        put_back = restore(self.quest_root, run.files or None) or put_back
        if check_text is not None:
            from . import optimum_check as _check

            put_back = _check.restore(self.quest_root, check_text, check_key) or put_back
        # (self.last was set by the search; self.last_check just above: put_back() restores both the same way.)
        if put_back and self.log is not None:
            self.log.warning("[optimise] %s changed FI's record of the search (%s, %s, %s, %s or %s); FI's own copy "
                             "was put back", self.analysis.name, LEDGER_PATH.as_posix(), BEST_PATH.as_posix(),
                             RECORD.as_posix(), "needs/OPTIMUM_CHECK.json", ".fi/optimisation/check.json")
        stdout = result.stdout
        if result.returncode == 0:
            stdout, differs = with_fi_record(stdout, run.record)
            if differs and self.log is not None:
                self.log.warning("[optimise] experiment.py reports %s, which FI's record of the search does not hold; "
                                 "FI's own numbers are in its result under `fi_search`", "; ".join(differs[:5]))
        from . import analysis_frame as _analysis

        # the analysis FI writes: a function of the study's derive.py is what is repaired, never FI's experiment.py
        self.failed_script = None if result.returncode == 0 else _analysis.failed_script(self.analysis, result.returncode)
        return ExecutionResult(
            returncode=result.returncode, stdout=stdout, duration_s=time.monotonic() - started,
            stderr=(run.stderr + "\n" + (result.stderr or "")).strip(), timed_out=result.timed_out,
        )

    async def _continue_while_improving(self, run: SearchRun, search: Any, protocol: dict[str, Any], started: float,
                                        timeout_s: int) -> SearchRun:
        """A search that stopped only because its evaluation budget ran out, while its best design was still improving
        (:func:`still_improving`), goes on by itself with one more round (one start's share of the budget) as long as
        the round fits in what is left of this call's time limit. The earlier evaluations are answered from FI's record
        of them, so only the new round runs the simulation. Any other end of a search is left as it is."""
        from . import optimise_refine as _refine

        norm = _plan.normalize(block_of(protocol))[0]
        per_start = int((((norm or {}).get("evaluation_budget") or {}).get("per_start")) or 0)
        if norm is None or per_start <= 0 or run.reused or self._is_frozen():
            return run
        direction = str((norm.get("objective") or {}).get("direction") or "minimise")
        per = _seconds_per_evaluation(run)
        while (((run.record or {}).get("evaluations") or {}).get("stopped_because") == "budget"
               and not run.load_error and not run.problems and not run.reused):
            fired = _still_improving_somewhere(run, direction)
            # A round continues every level of a compared search that was searched: it costs per_start evaluations
            # for each (a level that gave the first level's results is not searched, core/optimise_search.py).
            parts = max(1, sum(1 for part in ((run.record or {}).get("compared") or {}).get("levels") or []
                               if isinstance(part, dict) and not part.get("same_as")
                               and part.get("status") != "not_searched"))
            # Whole seconds, as the search is given them: a round that fits only in a fraction of a second more is not
            # started, and the search is never given more than is left.
            left = int(timeout_s - (time.monotonic() - started))
            if fired is None or per is None or left < 1 or per_start * parts * per > left:
                break
            rounds = read_rounds(self.quest_root, norm)
            number = max([int(r["auto"]) for r in rounds if isinstance(r.get("auto"), int)] or [0]) + 1
            asked = (f"FI: the search was still improving when its budget ran out (the last tenth of its evaluations "
                     f"gave {round(100 * fired['share'])}% of its improvement)")
            _refine.add_round(self.quest_root, norm, {"added": per_start, "target": None, "asked": asked,
                                                      "auto": number})
            if self.log is not None:
                self.log.info("[optimise] the search was still improving when its budget ran out (the last tenth of "
                              "its evaluations gave %d%% of its improvement): FI continues it with %d more "
                              "evaluation(s)%s, %d s left of the time limit", round(100 * fired["share"]), per_start,
                              f" for each of its {parts} compared levels" if parts > 1 else "", int(left))
            left = int(timeout_s - (time.monotonic() - started))  # again: writing the round took time too
            if left < 1:
                break
            round_started = time.monotonic()
            run = await search(left)
            path = self.quest_root / ROUNDS_PATH
            self._rounds = path.read_bytes() if path.is_file() else None
            per = max(per, (time.monotonic() - round_started) / (per_start * parts))
        return run

    def _check_trials(self, run: SearchRun, started: float) -> Any:
        """FI's check of the failed trials on a search (:func:`trial_cells`): a fault is a failed run of the simulation
        while a repair is left, then the engine's stop; a failed design is never chosen, so nothing is left out. The
        intervals are not checked here (the record says so). ``None`` to go on."""
        from core.execution import ExecutionResult

        from . import trial_checks as _checks

        cells, reasons = trial_cells(run, self.quest_root)
        if not cells:
            return None
        left = self._repairs_left() if callable(self._repairs_left) else bool(self._repairs_left)
        from . import skeleton as _skeleton

        try:
            level_rule = _skeleton.level_rule(self._protocol, self.simulate.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            level_rule = ""
        verdict = _checks.judge(cells, reasons=reasons, repairs_left=bool(left), no_calibration=NO_CALIBRATION,
                                level_rule=level_rule)
        if verdict.action == _checks.LEAVE_OUT:
            # the search never chooses a design whose evaluation failed: nothing to leave out, the failures are stated
            verdict.action, verdict.left_out = _checks.OK, []
        _checks.write_record(self.quest_root, verdict.record())
        if self.log is not None:
            for f in verdict.fails:
                if f.stated and not f.fault:
                    self.log.info("[optimise] %s (recorded; the paper states it)", f.says())
            self.log.info("[optimise] calibration not checked: %s", NO_CALIBRATION)
        if verdict.action == _checks.OK:
            return None
        self.failed_script = self.simulate.name
        self.trial_fault = {"action": verdict.action, "say": verdict.say, "tried": list(verdict.tried),
                            "partial": verdict.partial}
        if self.log is not None:
            self.log.warning("[optimise] FI's check of the failed trials found a fault; %s:\n%s",
                             "sending the simulation back to be repaired" if verdict.action == _checks.REPAIR
                             else "the repairs are spent, the quest stops", verdict.directive[:1500])
        directive = verdict.directive if len(verdict.directive) <= 1800 else verdict.directive[:1797] + "..."
        return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                               stderr=f"{run.stderr[-4000:]}\n{directive}".strip())

    def _flat_objective_result(self, fact: dict[str, Any], run: SearchRun, started: float) -> Any:
        """The run, handed back with what FI measured: the objective gave one value at every design across the range.
        Numbers that differ when the same design runs twice (timings) are in neither list."""
        from core.execution import ExecutionResult

        unsteady = sorted(str(n) for n in (run.record or {}).get("unsteady") or [])
        self.flat_objective = {**fact, "unsteady": unsteady,
                               "stayed": [n for n in fact.get("stayed") or [] if n not in unsteady],
                               "moved": [n for n in fact.get("moved") or [] if n not in unsteady]}
        self.failed_script = None
        say = ((f"The search's objective moved only between {len(fact['values'])} values over {fact.get('designs')} "
                "designs across the whole range, so the search had no direction to follow. FI sends the design back to "
                "the plan.") if fact.get("values") else
               (f"The search's objective did not move: {fact.get('designs')} designs across the whole range all gave the "
                "starting design's value, so there was nothing to improve. FI sends the design back to the plan."))
        if self.log is not None:
            self.log.warning("[optimise] %s", say)
        return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started, stderr=say)

    def _stepped_repair_left(self) -> bool:
        """Whether a search whose objective is counted in whole steps of a setting stops and sends the simulation back:
        once per quest, while a repair is left."""
        left = self._repairs_left() if callable(self._repairs_left) else self._repairs_left
        return (left is None or bool(left)) and not (self.quest_root / STEPPED_SENT).is_file()

    def _unchanged_repair_left(self) -> bool:
        """Whether a coarse scan with a compared setting that changed no result stops the search and sends the
        simulation back: once per quest, while a repair is left."""
        left = self._repairs_left() if callable(self._repairs_left) else self._repairs_left
        return (left is None or bool(left)) and not (self.quest_root / UNCHANGED_SENT).is_file()

    def _unread_repair_left(self) -> bool:
        """Whether a coarse scan whose rows ignore the design FI gives them stops the search and sends the simulation
        back: once per quest (whichever of the small run and the scan found it first), while a repair is left."""
        left = self._repairs_left() if callable(self._repairs_left) else self._repairs_left
        return (left is None or bool(left)) and not (self.quest_root / UNREAD_SENT).is_file()

    def _unread_result(self, fact: dict[str, Any], run: SearchRun, started: float) -> Any:
        """The run, sent back to be repaired once: the coarse scan's rows at an alternative read none of a design variable
        that FI's search-kind call there read (:func:`scan_design_unread`). Told that FI's search replaces the in-row
        search, never to repair the code to the plan."""
        from core.execution import ExecutionResult

        from . import small_run as _small

        try:
            (self.quest_root / UNREAD_SENT).parent.mkdir(parents=True, exist_ok=True)
            (self.quest_root / UNREAD_SENT).write_text(json.dumps({"found_by": "coarse_scan", **fact}, indent=1,
                                                                  default=str) + "\n", encoding="utf-8")
        except OSError as exc:
            if self.log is not None:
                self.log.warning("[optimise] FI could not write down that it sent the simulation back for this, so it may "
                                 "send it back again: %r", exc)
        self.failed_script = self.simulate.name
        say = _small.design_message(fact, "FI's coarse scan of the search")
        if self.log is not None:
            self.log.warning("[optimise] %s", _small.design_why(fact, "FI's coarse scan of the search"))
        return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                               stderr=f"{run.stderr[-4000:]}\n{say}".strip())

    def _unchanged_result(self, fact: dict[str, Any], run: SearchRun, started: float) -> Any:
        """The run, sent back to be repaired once: settings the coarse scan compares changed no result the simulation
        returned (core/flat_output.py ``unchanged_axes``, with the numbers that differ on a second call left out)."""
        from core.execution import ExecutionResult

        try:
            (self.quest_root / UNCHANGED_SENT).parent.mkdir(parents=True, exist_ok=True)
            (self.quest_root / UNCHANGED_SENT).write_text(json.dumps(fact, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        self.failed_script = self.simulate.name
        names = ", ".join(str(n) for n in fact.get("settings") or [])
        say = (f"FI's coarse scan found that changing {names} changed no number the simulation returned: in each of at "
               f"least {fact.get('pairs')} pairs of settings that differ in one of them alone, every result was the "
               "same (numbers that differ when the same setting is run again, such as a timing, were left out). The "
               "simulation does not let these settings reach its results, so the study would compare one result "
               f"repeated. Repair simulate.py so that each of {names} changes what the simulation computes as the plan "
               "says it should (a setting that chooses between alternatives must decide which one is computed, even "
               "when the design the search changes is also given). If simulate.py already lets a setting reach what it "
               "computes and the plan's own equations give it no effect there, leave that setting's code as it is; "
               "change nothing else.")
        if self.log is not None:
            self.log.warning("[optimise] %s", say)
        return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                               stderr=f"{run.stderr[-4000:]}\n{say}".strip())

    def _stepped_result(self, fact: dict[str, Any], run: SearchRun, started: float, block: dict[str, Any]) -> Any:
        """The run, sent back to be repaired once: the search's objective is a whole multiple of the step of one of its
        numerical settings in most of the designs it sampled (core/optimise_search.py, ``stepped_objective``)."""
        from core.execution import ExecutionResult

        try:
            (self.quest_root / STEPPED_SENT).parent.mkdir(parents=True, exist_ok=True)
            (self.quest_root / STEPPED_SENT).write_text(json.dumps(fact, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        self.failed_script = self.simulate.name
        quantity = str((block.get("objective") or {}).get("quantity") or "the objective")
        unit = f" {fact.get('unit')}" if fact.get("unit") else ""
        say = (f"FI's search for the best design found that {quantity} is a whole multiple of {fact.get('setting')} "
               f"({_fmt(fact.get('step'))}{unit}, the step the search runs at) in {fact.get('on_step')} of the "
               f"{fact.get('nonzero')} designs that gave it a value other than zero, among the first "
               f"{fact.get('designs')} designs sampled across the whole range of the design. It is counted in whole steps "
               f"of {fact.get('setting')}: most small changes of the design leave it where it was, so the search has no "
               f"direction to follow. Repair simulate.py so that {quantity} is read between the points of that scan "
               "(interpolate where the quantity crosses its limit) and changes smoothly with the design; change nothing "
               "else.")
        if self.log is not None:
            self.log.warning("[optimise] %s", say)
        return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                               stderr=f"{run.stderr[-4000:]}\n{say}".strip())

    def _flat_result(self, why: str, run: SearchRun, started: float) -> Any:
        """The run, sent back: the simulation gives the same numbers whatever design it is given."""
        from core.execution import ExecutionResult

        self.flat = why
        self.failed_script = self.simulate.name
        if self.log is not None:
            self.log.warning("[optimise] the simulation does not use the design it is given: %s", why)
        return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                               stderr=f"{run.stderr}\nFI's search for the best design got a result that is not usable: "
                                      f"{why}".strip())

    async def _check(self, python: Any, run: SearchRun, protocol: dict[str, Any], base: int, timeout_s: int,
                     env: dict[str, str] | None) -> tuple[str | None, str | None]:
        """Run FI's check of the best design and put its verdict into ``results/best_design.json``: ``(the check's text
        (needs/OPTIMUM_CHECK.json), the key it is kept under)``, or ``(None, None)`` when it could not be written at
        all. Nothing here stops the quest: a check that cannot run, or cannot be recorded, is said in run.log."""
        from . import optimum_check as _check

        key: str | None = None
        try:
            check, text, key = await _check.run_check(
                self.executor, python, self.quest_root, self.simulate.relative_to(self.quest_root).as_posix(),
                protocol, run, base_seed=base, timeout_s=timeout_s, env=env, log=self.log, at_once=self.at_once,
                # The confirm run of a frozen search: the kept best design is checked once more, on the new seeds.
                fresh=self._is_frozen())
        except Exception as exc:  # noqa: BLE001 -- the check reports; it never stops the quest
            if self.log is not None:
                self.log.warning("[optimise] the check at finer numerical settings could not run (%s: %s); the best "
                                 "design is reported as not checked", type(exc).__name__, str(exc)[:300])
            record = _check._nothing_to_check(None, run.record)
            record["finished"] = False
            record["says"] = (f"The best design could not be checked at finer numerical settings: the check could not "
                              f"run ({type(exc).__name__}).")
            try:
                key = ""
                text = _check._write(self.quest_root, record, key)
                check = json.loads(text)
            except Exception:  # noqa: BLE001
                return None, None
        try:
            attach_check(self.quest_root, run, check, text)
            # The same, readable: results/best_design.md (core/best_design_report.py).
            from . import best_design_report as _report

            _report.write_readable(self.quest_root, _plan.normalize(block_of(protocol))[0] or block_of(protocol))
            if self.log is not None:
                for line in _check.summary_lines(check):
                    self.log.info("%s", line)
        except Exception as exc:  # noqa: BLE001 -- e.g. a file another program holds open: said, never a stop
            if self.log is not None:
                self.log.warning("[optimise] the check's verdict could not be written into %s (%s: %s); the check is in "
                                 "needs/OPTIMUM_CHECK.json", BEST_PATH.as_posix(), type(exc).__name__, str(exc)[:300])
        return text, key


def _record_numbers(record: dict[str, Any]) -> list[float]:
    out: list[float] = []
    for part in (record.get("best") or {}, record.get("baseline") or {}):
        if isinstance(part.get("objective"), (int, float)):
            out.append(float(part["objective"]))
        for value in list((part.get("design") or {}).values()) + list((part.get("constraints") or {}).values()):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out.append(float(value))
    imp = record.get("improvement") or {}
    for key in ("value", "relative"):
        if isinstance(imp.get(key), (int, float)):
            out.append(float(imp[key]))
            if key == "relative":
                out.append(float(imp[key]) * 100.0)
    ev = record.get("evaluations") or {}
    out += [float(ev[k]) for k in ("search", "budget", "scan", "planned_budget", "added_budget")
            if isinstance(ev.get(k), (int, float))]
    target = record.get("target") or {}
    if isinstance(target.get("value"), (int, float)) and not isinstance(target.get("value"), bool):
        out.append(float(target["value"]))
    # What FI's check at finer settings measured (results/best_design.json's ``check``), with the value and improvement
    # at the search's settings of the design it reported when that is not the search's pick.
    check = record.get("check") or {}
    for key in ("objective", "baseline_objective", "improvement", "improvement_numerical_error",
                "best_numerical_error", "objective_search", "improvement_search"):
        if isinstance(check.get(key), (int, float)) and not isinstance(check.get(key), bool):
            out.append(float(check[key]))
    for value in (check.get("design") or {}).values():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out.append(float(value))
    interval = check.get("interval") or {}
    for key in ("ci_lower", "ci_upper", "diff"):
        if isinstance(interval.get(key), (int, float)):
            out.append(float(interval[key]))
    return out


def with_fi_record(stdout: str, record: dict[str, Any]) -> tuple[str, list[str]]:
    """The analysis's output with FI's own numbers of the search added to its RESULT_JSON (under ``fi_search``), so what
    is analysed and written up next to them is FI's record, not only the script's report of it; and the numbers the
    script reports about the best design, the baseline or the improvement that FI's record does not hold."""
    lines = (stdout or "").splitlines()
    index = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].startswith("RESULT_JSON:")), None)
    if index is None:
        return stdout, []
    try:
        result = json.loads(lines[index][len("RESULT_JSON:"):].strip())
    except ValueError:
        return stdout, []
    if not isinstance(result, dict):
        return stdout, []
    known = _record_numbers(record)
    differs = []
    for key, value in result.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not any(
                w in str(key).lower() for w in ("best", "baseline", "improv", "optim")):
            continue
        if not any(math.isclose(float(value), k, rel_tol=1e-6, abs_tol=1e-12) for k in known):
            differs.append(f"{key} = {value}")
    best = record.get("best") or {}
    result["fi_search"] = {
        "best_design": best.get("design"), "best_objective": best.get("objective"),
        "baseline_objective": (record.get("baseline") or {}).get("objective"),
        "improvement": (record.get("improvement") or {}).get("value"),
        "evaluations": (record.get("evaluations") or {}).get("search"),
        "checked_at_finer_settings": record.get("checked_at_finer_settings"),
        **({"target": record["target"]} if isinstance(record.get("target"), dict) else {}),
        **({"not_in_fi_record": differs} if differs else {}),
    }
    check = record.get("check") or {}
    if check:
        # FI's check at finer settings: the verdict, and the numbers at the finest settings (the ones to report).
        result["fi_search"]["check"] = {k: check.get(k) for k in ("verdict", "says", "design", "objective",
                                                                  "baseline_objective", "improvement",
                                                                  "improvement_numerical_error",
                                                                  "best_numerical_error")}
        # The check reported another design than the search's pick (``fi_search.best_design``): said, with that design's
        # value and improvement at the search's settings (``reference``: a design the plan names); absent otherwise.
        result["fi_search"]["check"].update({k: check[k] for k in ("replaces_search_best", "reference", "objective_search",
                                                                   "improvement_search") if k in check})
    result = _search.plain_zero(result)
    lines[index] = "RESULT_JSON: " + json.dumps(result, allow_nan=True, default=str)
    return "\n".join(lines) + ("\n" if (stdout or "").endswith("\n") else ""), differs
