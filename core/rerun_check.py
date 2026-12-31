"""Does a fault a failing test showed change a number the study reports? Answered by running, not by reasoning about the test.

The evidence gate (``Engine._shown_fault_check``) used to stop the paper, or leave results out, when a test written by a model
failed and the code it reaches feeds the main result. A test can check something the plan does not ask for, a faulty branch
may never fire in the run, and a fault may sit in text FI wrote; each of those stopped a paper whose numbers were right.
Here the question is put to the study itself: a repair of the finding is applied to a COPY of the study's code, the study is
run again with the same seeds, and the numbers it reports are compared with the delivered ones. The study is run again the
way the delivered run ran it: FI's own trial runner, with as many settings at the same time as the delivered run had, then
the analysis on the trials it recorded (:func:`run_copy`); only the analysis again, on the recorded trials, when only the
analysis changed. Only the settings the delivered run ran are run again: a setting the study's time limit cut off has no
delivered number, is not run and is not compared (it is neither a change nor a failure). A search for the best design, and a
study FI does not run through its trial runner, run through the study's own entry (``code/run.py``), one setting after another.
Through the trial runner, a sample of the settings is run first (:func:`judge`, :func:`sample_size`): a change it shows is the
answer, with the verdict marked as a sample's; a sample that shows none is followed by the whole study.

* A number counts as changed only when it moves by more than its Monte Carlo uncertainty. The uncertainty is read from FI's
  own record of the trials (``raw/trials.json``): a mean's spread over the trials divided by their square root, a share's
  binomial error, a standard deviation's own error. It is applied only when the repair changes how random numbers are drawn
  (read from the code); a repair that draws the same numbers moves a number only by what it changes. Counts of trials are
  compared exactly.
* A number the frozen protocol declares as a reference (a known answer, an analytic value) is not computed by the code: a
  repair that changes it repairs the plan, not the code, and it does not count. A result the plan compares with a formula is
  no such number (:func:`core.contract.settled_role`): what the code returns for it counts like any other.
* A result the frozen protocol holds to a precision (``precision.target_half_width`` on ``precision.metric``) is not changed by
  a move of its estimate or interval ends within the delivered run's own standard error of it (:func:`plan_allowance`; no
  fixed share of the target or of the value), with or without redrawn numbers. A result with no standard error in the record
  has no allowance: any move counts, and the verdict says so. One number of a setting that
  counts, or an interval whose width moves by more than that, takes the allowance from the whole setting. A result with no
  declared precision keeps the rules above.
* A change that only reshapes the same value (a number against ``{"value": ..., "lo": ..., "hi": ...}``) is not a change.
* The rerun is bounded by the quest's own record of how long the study took (:func:`time_allowed`). It is not started when
  that record says it would not fit in the time left (:func:`expected_seconds`); when it does not fit, when the repaired
  code does not run, or when no result is written, the answer is "could not rerun".

This module only runs and compares; the repair itself is asked for by the engine (``core/finding_repair.py``).
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import math
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

#: A rerun may take this much of what the study's own record says it needs.
SLACK = 1.5
#: The study's own entry (``run.py``, used only for a search for the best design and a study FI does not run through its trial
#: runner) runs the settings one after another, each in a process of its own, where FI's run had several at once and the
#: settings' own time (``settings_s``, summed) is what a serial run needs before it pays each process's start. Measured on one
#: study: the serial entry took 1.8 to 2.9 times ``settings_s``; 3 is used for its limit. Not measured on other studies.
SERIAL_FACTOR = 3.0
#: Never less than this (starting the interpreter and the packages).
FLOOR_S = 60
#: All the reruns of the whole study in one check together may take this many times what one of them is allowed, or the
#: quest's own limit for one run when that is longer (:func:`total_allowed`). A rerun of the analysis alone is not counted.
TOTAL_FACTOR = 2.0
#: Standard errors a number must move by (the difference of two runs has sqrt(2) times one run's error).
Z = 3.0
#: A number with no uncertainty recorded counts as changed when it moves by more than this share of its value. Added
#: exception: FI's records hold no error for it, so a smaller move is called rounding.
REL_TOL = 5e-4
#: The same, when the repair draws no random number differently: the rerun then repeats the delivered run, so only rounding
#: can differ.
EXACT_TOL = 1e-9
#: A whole-study rerun first runs a sample of the settings (:func:`sample_size`): this share of the settings the delivered run
#: ran, spread over the plan, and never fewer than ``SAMPLE_MIN``. Measured on the reruns kept in 7 stored studies: a sample of
#: a tenth showed a change in each of the 8 whole-study reruns that found one (3 settings: 6 of 8).
SAMPLE_SHARE = 0.10
SAMPLE_MIN = 3
#: The mode of a rerun of a sample of the settings (:func:`judge`).
SAMPLE_MODE = "sample of settings"
#: Before a sample, the delivered code itself is run again on this many of its settings (:func:`_varying`): a result that
#: moves there moves on any run (a timing the study measures, a draw from an unseeded source) and is not compared.
VARYING_SETTINGS = 3
#: Files whose repair cannot change the trials: only the analysis is run again, on the recorded trials.
ANALYSIS_FILES = frozenset({"derive.py", "experiment.py", "fi_figures.py", "fi_table.py", "fi_frame.py", "fi_figure_calls.py"})
_SKIP_KEYS = frozenset({"seconds", "bodies", "figures", "figures_said", "fi_faults", "notes", "wall_s", "elapsed_s", "elapsed",
                        "runtime", "run_time", "time_s", "timestamp", "wall", "wall_time", "duration"})
#: How FI's analysis marks a result whose function did not give a value it can use (core/analysis_frame.py).
_BROKE = ("failed", "refused")
_COPY_SKIP = shutil.ignore_patterns(".git", ".venv", "__pycache__", "output", "*.pyc", ".pytest_cache")


@dataclass
class Verdict:
    """What the rerun showed. ``status``: ``changed`` (a reported number moved: ``metrics`` names the results, ``keys`` the
    numbers), ``unchanged`` (no reported number moved) or ``could_not`` (``why`` says why)."""

    status: str
    why: str = ""
    metrics: list[str] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    mode: str = ""
    seconds: float = 0.0
    source: str = ""
    files: list[str] = field(default_factory=list)
    crashed: bool = False  # could_not because the repaired code did not run (not for time, not for a missing record)
    unplaced: list[str] = field(default_factory=list)  # changed numbers that belong to no result FI can name
    unwritten: list[str] = field(default_factory=list)  # delivered result files the repaired run did not write that the changed code can affect
    carried: list[str] = field(default_factory=list)  # delivered result files the repaired run did not write and no changed code writes: kept as delivered
    redrawn: bool = False  # the repair changes how random numbers are drawn (changes are judged against their uncertainty)
    timed_out: bool = False  # could_not because the rerun ran out of the time it was given (not the estimate made before it)
    sampled: int = 0  # changed on a sample of this many settings (mode SAMPLE_MODE): numbers were not compared at the others

    def record(self) -> dict[str, Any]:
        return {"status": self.status, "why": self.why, "metrics": self.metrics[:20], "keys": self.keys[:12],
                "notes": self.notes[:6], "mode": self.mode, "seconds": round(self.seconds, 1), "source": self.source,
                "files": self.files, "crashed": self.crashed, "unplaced": self.unplaced[:8], "unwritten": self.unwritten[:8], "carried": self.carried[:8],
                "redrawn": self.redrawn, "timed_out": self.timed_out, "sampled": self.sampled}


# ---- how long ---------------------------------------------------------------------------------------------------------
def expected_seconds(quest_root: Path | str, at_once: int | None = None) -> float | None:
    """How long a rerun of the whole study is expected to take, from FI's record of the delivered run (never from the plan),
    ``None`` when the record says nothing: the delivered run's own wall time (:func:`core.run_facts.run_seconds`). With
    ``at_once`` (FI's trial runner, that many settings at the same time) it is longer in proportion when fewer settings run
    at once than the delivered run had. Without (the study's own ``run.py``, one setting after another) it is a floor: such a
    rerun took 1.0 to 85 times the delivered run's time on stored studies, and the settings' own times added up said nothing
    better (a search run again that way took a tenth of them), so only what is certain decides that a rerun is not started."""
    from . import run_facts as _run_facts

    wall = _run_facts.run_seconds(quest_root)
    if wall is None or at_once is None:
        return wall
    had = _run_facts.settings_at_once(quest_root) or int(at_once)
    return wall * max(1.0, had / max(1, int(at_once)))


def too_long(quest_root: Path | str, at_once: int | None, left_s: float) -> str:
    """Why a rerun of the whole study is not started, in one plain sentence: FI's record of the delivered run says it would
    take longer than the ``left_s`` seconds left for it (:func:`expected_seconds`); ``""`` when it may start."""
    need = expected_seconds(quest_root, at_once)
    if need is None or need <= left_s:
        return ""
    from .run_estimate import plain_duration

    return (f"FI expects running the study again to take about {plain_duration(need)}, as long as its own run took, which is "
            f"more than the {plain_duration(max(0.0, left_s))} left for it, so it was not started")


def _seconds_of(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < float("inf") else None


def total_allowed(allowed: float | None, limit_s: float | None) -> float:
    """The seconds all the reruns of the whole study in one check may take together: :data:`TOTAL_FACTOR` times what one is
    allowed, or the quest's own limit for one run (``limit_s``) when that is longer."""
    return max(TOTAL_FACTOR * float(allowed or 0.0), float(limit_s or 0.0))


def _pass_seconds(quest_root: Path | str) -> float | None:
    """The settings' process times of FI's finished pass at the best design, added up (``settings_s`` of
    :data:`core.optimise_search.AT_BEST_RECORD`), or ``None``: no such pass, or one recorded without its time."""
    from .optimise_search import AT_BEST_RECORD

    try:
        rec = json.loads((Path(quest_root) / AT_BEST_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _seconds_of(rec.get("settings_s")) if isinstance(rec, dict) and rec.get("done") else None


def time_allowed(quest_root: Path | str, limit_s: float | None = None, at_once: int | None = None) -> float | None:
    """The seconds a rerun may take, from the run record, ``None`` when the record says nothing; never above ``limit_s``
    (the quest's own limit for one run) and never below :data:`FLOOR_S`.

    With ``at_once`` the rerun runs as the delivered run ran (FI's trial runner, that many settings at the same time): it
    may take :data:`SLACK` times the delivered run's own time at that many at once (:func:`expected_seconds`).

    Without, the study's entry runs the settings one after another, so what it needs is what the run's settings took in all
    (``settings_s``, times :data:`SERIAL_FACTOR`), or the wall time when that is longer; the answer is :data:`SLACK` times that.
    For a search for the best design the entry runs the coarse scan and then every evaluation one after another, so the
    evaluations' own times (``evaluations_s``) are settings' times too, and the wall time is the scan's, the search's and
    FI's check of its best design (:func:`core.run_facts.run_seconds`; the entry does not run the check, so it is a
    generous floor). When FI ran every setting again at the best design found, the entry runs that pass as well, with
    FI's runs per setting: its settings' times (``settings_s`` of :data:`core.optimise_search.AT_BEST_RECORD`) are
    settings' times too. A pass with no recorded time adds nothing."""
    from . import run_facts as _run_facts

    if at_once is not None:
        need = expected_seconds(quest_root, at_once)
        if need is None:
            return None
        allowed = max(FLOOR_S, SLACK * need)
        return min(allowed, float(limit_s)) if limit_s else allowed
    run = _run_facts.read(quest_root).get("trials_run")

    def seconds(name: str) -> float | None:
        v = run.get(name) if isinstance(run, dict) else None
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < float("inf") else None

    wall = _run_facts.run_seconds(quest_root)
    # each setting's, evaluation's and setting run again at the best design's process
    own = [x for x in (seconds("settings_s"), seconds("evaluations_s"), _pass_seconds(quest_root)) if x is not None]
    seen = [x for x in (wall, SERIAL_FACTOR * sum(own) if own else None) if x is not None]
    if not seen:
        return None
    allowed = max(FLOOR_S, SLACK * max(seen))
    return min(allowed, float(limit_s)) if limit_s else allowed


def analysis_only(files: list[str] | set[str] | tuple[str, ...]) -> bool:
    """Whether a repair that changed ``files`` (paths in ``code/``) changed only the analysis: only the analysis is run again,
    on the recorded trials, and such a rerun is not counted against the time of the check."""
    return bool(files) and all(Path(f).name in ANALYSIS_FILES and "/" not in f for f in files)


def inputs_of(quest_root: Path | str) -> dict[str, str | None]:
    """The hash of every file of the quest, other than the repaired code, that a rerun of the whole study reads
    (:func:`_run_like_main` and the study's own ``run.py``): the frozen protocol (grid, trials per setting, what each run is
    given, thresholds), FI's record of the two stages (the seed base), FI's ledger of the delivered trials, its run record
    and sizing (settings at once, shared processes), and the files under ``inputs/`` and ``data/`` but the results. ``None``
    for a file that is not there; ``complete`` is ``"no"`` when a file is there but cannot be read. An answer kept
    for a repair is reused only while these are the same."""
    from . import frozen_protocol as _frozen
    from . import phased as _phased
    from . import reuse_key as _reuse_key
    from . import run_estimate as _estimate
    from . import run_facts as _run_facts

    root = Path(quest_root)
    named = (_frozen.frozen_path(root), _phased.record_path(root), root / "raw" / "ledger.jsonl", root / _run_facts.PATH,
             root / _estimate.RECORD)
    out: dict[str, str | None] = {}
    unread = False
    for path in named:
        try:
            out[path.relative_to(root).as_posix()] = _reuse_key.digest(path)
        except OSError:
            out[path.relative_to(root).as_posix()] = None
            unread = unread or path.exists()  # there but not readable: the key would not tell its versions apart
    found = _reuse_key.files(root, "simulation")
    out.update({k: v for k, v in found.digests.items() if not k.startswith("code/")})
    out["complete"] = "yes" if found.complete and not unread else "no"
    return out


# ---- FI's ledger of the delivered run ---------------------------------------------------------------------------------
@dataclass
class Ledger:
    """What FI's ledger of a run of the trials (``raw/ledger.jsonl``) says: the settings it planned, in its order, with the
    trials each was planned with; the seed of each trial; and the trials the study's time limit cut off
    (:data:`core.trial_runner.OUT_OF_TIME`), by setting."""

    planned: dict[str, int] = field(default_factory=dict)
    seeds: dict[tuple[str, int], Any] = field(default_factory=dict)
    cut: dict[str, set[int]] = field(default_factory=dict)

    def cut_settings(self) -> set[str]:
        """The settings none of whose planned trials ran because the study's time ran out: no number was delivered for them."""
        return {k for k, n in self.planned.items() if n > 0 and len(self.cut.get(k, ())) >= n}


def ledger_of(root: Path | str) -> Ledger | None:
    """FI's ledger of the run whose trials are stored under ``root`` (:class:`Ledger`), ``None`` when there is none."""
    from .trial_runner import OUT_OF_TIME

    path = Path(root) / "raw" / "ledger.jsonl"
    if not path.is_file():
        return None
    out = Ledger()
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or not isinstance(row.get("cell"), str):
                    continue
                key = row["cell"]
                if row.get("event") == "planned" and isinstance(row.get("trials"), int):
                    out.planned[key] = int(row["trials"])
                elif row.get("event") == "trial" and isinstance(row.get("trial"), int):
                    out.seeds[(key, int(row["trial"]))] = row.get("seed")
                    if str(row.get("reason") or "").startswith(OUT_OF_TIME):
                        out.cut.setdefault(key, set()).add(int(row["trial"]))
    except OSError:
        return None
    return out


def cut_settings(root: Path | str) -> set[str]:
    """The settings of the run stored under ``root`` that its time limit cut off whole (:meth:`Ledger.cut_settings`); empty
    when FI has no ledger of it."""
    ledger = ledger_of(root)
    return ledger.cut_settings() if ledger is not None else set()


def _of_settings(setting: str | None, settings: set[str]) -> bool:
    """Whether ``setting`` (a key :func:`metric_of` gives) is one of ``settings`` or the record of a value compared inside a
    run of one (``"<setting>,<value>"``, :func:`core.in_run.record_key`)."""
    if setting is None or not settings:
        return False
    if setting in settings:
        return True
    at = setting.find(",")
    while at != -1:  # a value's record is "<setting>,<value>": each shorter key it starts with
        if setting[:at] in settings:
            return True
        at = setting.find(",", at + 1)
    return False


def without_settings(numbers: dict[str, float], settings: set[str]) -> dict[str, float]:
    """``numbers`` (:func:`results_of`) without the ones of ``settings``: their counts of trials and their means, and the
    numbers a result gives at them."""
    if not settings:
        return numbers
    return {k: v for k, v in numbers.items() if not _of_settings(metric_of(k)[1], settings)}


# ---- reading the results ----------------------------------------------------------------------------------------------
def _flat(x: Any, prefix: str = ""):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in _SKIP_KEYS:
                continue
            # a number given as {"value": v, "lo": ..., "hi": ...} is the same number as a plain one
            yield from _flat(v, prefix if (k == "value" and not isinstance(v, (dict, list))) else f"{prefix}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _flat(v, f"{prefix}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)):
        yield prefix, float(x)


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def results_of(root: Path | str, derived: str = "data/results/derived.json", trials: str = "raw/trials.json") -> dict[str, float]:
    """The numbers a run reported: every number of ``derived.json``, and for each setting the count of trials that finished
    and failed and the mean of each metric of ``trials.json``."""
    root = Path(root)
    out: dict[str, float] = {}
    d = _json(root / derived)
    if d is not None:
        out.update({"derived" + k: v for k, v in _flat(d)})
    for extra in sorted((root / Path(derived).parent).glob("*.json")) if (root / Path(derived).parent).is_dir() else []:
        # the other result files the paper may read (a table, a ledger): compared the same way
        if extra.name != Path(derived).name and extra.stat().st_size <= 8_000_000:
            doc = _json(extra)
            if doc is not None:
                out.update({f"file:{extra.name}" + k: v for k, v in _flat(doc)})
    t = _json(root / trials)
    for c in (t.get("cells") if isinstance(t, dict) else None) or []:
        if not isinstance(c, dict):
            continue
        k = c.get("key")
        out[f"trials/{k}/ok"], out[f"trials/{k}/failed"] = float(c.get("ok") or 0), float(c.get("failed") or 0)
        for m, rec in (c.get("metrics") or {}).items():
            vs = _values(rec)
            if vs and m not in _SKIP_KEYS:
                out[f"trials/{k}/{m}/mean"] = sum(vs) / len(vs)
    return out


def result_files(root: Path | str, derived: str = "data/results/derived.json") -> set[str]:
    """The names of the other result files (``file:<name>`` in :func:`results_of`) a run wrote."""
    folder = Path(root) / Path(derived).parent
    return {p.name for p in folder.glob("*.json")} - {Path(derived).name} if folder.is_dir() else set()


def setting_of(key: str) -> dict[str, str] | None:
    """The setting FI's name of it stands for (``"a=1,b=[1;2]"`` -> ``{"a": "1", "b": "[1;2]"}``, as
    ``trial_runner.cell_key`` writes it; ``""`` is no setting at all). ``None`` for a name FI cannot read as one: a part
    without exactly one ``=``, an empty name, or a name given twice. Nothing is dropped to make a name readable."""
    if key == "":
        return {}
    out: dict[str, str] = {}
    for part in key.split(","):
        name, eq, value = part.partition("=")
        if not eq or not name or "=" in value or name in out:
            return None
        out[name] = value
    return out


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _grain(rec: Any) -> tuple[frozenset[str], list[tuple[str | None, dict[str, str], float]]] | None:
    """The one grain of settings a result of FI's record is given at, and its numbers: ``(setting names, [(key in
    ``by_setting`` or None for ``value``, setting, number)])``. ``None`` when the record holds no single grain FI can read:
    a result not obtained, a number and settings at once, settings of two grains, a name FI cannot read as a setting, or a
    setting given as anything but a number or nothing."""
    if not isinstance(rec, dict) or rec.get("status", "ok") != "ok":
        return None
    by = rec.get("by_setting")
    if rec.get("value") is not None:
        if by or not _number(rec["value"]):
            return None
        return frozenset(), [(None, {}, float(rec["value"]))]
    if not isinstance(by, dict) or not by:
        return None
    names: frozenset[str] | None = None
    rows: list[tuple[str | None, dict[str, str], float]] = []
    for k, v in by.items():
        s = setting_of(str(k))
        if s is None or (names is not None and frozenset(s) != names):
            return None
        names = frozenset(s)
        if _number(v):
            rows.append((str(k), s, float(v)))
        elif v is not None:
            return None
    return names, rows


def grid_of(trials: Any) -> list[dict[str, str]] | None:
    """The settings of the frozen grid, from FI's record of the trials (``raw/trials.json``, each cell's ``key``); ``None``
    when the record lists none or holds a name FI cannot read as a setting."""
    cells = (trials.get("cells") if isinstance(trials, dict) else None) or []
    grid = [setting_of(str(c.get("key"))) for c in cells if isinstance(c, dict) and c.get("key") is not None]
    return None if not grid or any(g is None for g in grid) else grid  # type: ignore[return-value]


def regrained(base_doc: Any, new_doc: Any, grid: list[dict[str, str]] | None) -> dict[str, float]:
    """The repaired numbers of a result the repair gives at another grain of settings, under the delivered keys, so that
    :func:`compare` judges each delivered number of each result at each setting (``{key of results_of: number}``). FI's own
    record (``derived.json``: ``value`` or ``by_setting``) is read, never the paths of other files. A result is mapped only
    when every delivered number of it is covered:

    * the repaired settings are coarser (their names a part of the delivered ones): each delivered number maps to the one
      repaired number with the same values on the repaired names;
    * the repaired settings are finer: every setting of the frozen ``grid`` that restricts to the delivered one must be there,
      and the delivered number is compared with every repaired number that restricts to it, settings the grid does not hold
      included, through the one farthest from it (so one that differs is a change).

    Same names, unrelated names, a setting missing, two grains in one record or a name FI cannot read: nothing is mapped,
    and a delivered key the repaired record lacks stays "no number" as before."""
    base = base_doc.get("derived") if isinstance(base_doc, dict) else None
    new = new_doc.get("derived") if isinstance(new_doc, dict) else None
    if not isinstance(base, dict) or not isinstance(new, dict):
        return {}
    out: dict[str, float] = {}
    for rid, rec in base.items():
        old, got = _grain(rec), _grain(new.get(rid))
        if old is None or got is None or old[0] == got[0]:
            continue
        on, nn = old[0], got[0]
        for key, s, v in old[1]:
            if nn < on:
                cover = [w for _k, t, w in got[1] if all(t[x] == s[x] for x in nn)]
                if len(cover) != 1:
                    continue
            elif on < nn:
                if grid is None:
                    continue
                want = {frozenset((x, g[x]) for x in nn) for g in grid if nn <= set(g) and all(g[x] == s[x] for x in on)}
                have = {frozenset(t.items()): w for _k, t, w in got[1] if all(t[x] == s[x] for x in on)}
                if not want or not want <= set(have):
                    continue
                cover = list(have.values())
            else:
                continue
            out[f"derived/derived/{rid}" + ("" if key is None else f"/by_setting/{key}")] = max(cover, key=lambda w: abs(w - v))
    return out
def result_names(root: Path | str, derived: str = "data/results/derived.json") -> list[str]:
    """The result files, relative to ``root``, that a run of the study must write for a rerun to have written results: the
    ones the delivered run was read from. FI's record of the analysis (``derived``) when the delivered run has it; else every
    result file the delivered run left (an older study writes its own, ``result.json`` or ``results.json``, and FI reads
    them all in :func:`results_of`). Only when the delivered run holds no result file at all does the record's own name
    stand in (an added fallback: FI has no record of another name)."""
    root = Path(root)
    if (root / derived).is_file():
        return [derived]
    folder = Path(derived).parent
    names = sorted(f"{folder.as_posix()}/{n}" for n in result_files(root, derived))
    return names or [derived]


def wrote_results(out: Path | str, names: list[str]) -> bool:
    """Whether the run in ``out`` wrote a result file of ``names`` (:func:`result_names`)."""
    return any((Path(out) / n).is_file() for n in names)


def _values(rec: Any) -> list[float]:
    vs = rec.get("values") if isinstance(rec, dict) else rec
    return [float(v) for v in vs or [] if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]


def compare(base: dict[str, float], new: dict[str, float], tol: float = REL_TOL) -> list[dict[str, Any]]:
    """The numbers of ``base`` that ``new`` reports differently: ``[{key, old, new}]``. A delivered number the rerun does not
    report is changed (``new`` is ``None``); one only ``new`` has is not (a repair may add a result: nothing delivered changed).
    ``tol``: the share of its value a number may move by (rounding)."""
    out = []
    for k, b in base.items():
        n = new.get(k)
        if n is None:
            out.append({"key": k, "old": b, "new": None})
        elif k.endswith("/ok") or k.endswith("/failed"):
            if n != b:
                out.append({"key": k, "old": b, "new": n})
        elif abs(n - b) > tol * max(abs(b), 1e-12):
            out.append({"key": k, "old": b, "new": n})
    return out


def metric_of(key: str) -> tuple[str | None, str | None]:
    """``(metric, setting)`` a compared key is about."""
    if key.startswith("trials/"):
        parts = key.split("/")
        return (parts[-2] if len(parts) >= 4 else "failed trials"), parts[1]
    m = re.match(r"derived/derived/([^/]+)/by_setting/([^/]+)", key)
    if m:
        return m.group(1), m.group(2)
    m = re.match(r"derived/derived/([^/\[]+)", key)
    return (m.group(1), None) if m else (None, None)


# ---- noise ------------------------------------------------------------------------------------------------------------
def rng_signature(source: str) -> dict[str, list[str]]:
    """Per function (and ``module``): the calls that draw or seed random numbers, in order, as source text."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return {"?": ["unparsable"]}

    def calls(node: ast.AST) -> list[str]:
        got = []
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and re.search(r"rng|random|seed|SeedSequence|spawn|shuffle|permutation", ast.unparse(n.func)):
                got.append((getattr(n, "lineno", 0), getattr(n, "col_offset", 0), ast.unparse(n)))
        return [c[2] for c in sorted(got)]

    out = {"module": calls(ast.Module(body=[s for s in tree.body if not isinstance(
        s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))], type_ignores=[]))}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[n.name] = calls(n)
    return out


def draws_changed(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """The functions (``file:function``) whose random draws differ between two versions of the code (``{path: text}``)."""
    why = []
    for rel, text in new.items():
        if not rel.endswith(".py"):
            continue
        so, sn = rng_signature(old.get(rel, "")), rng_signature(text)
        why += [f"{rel}:{k}" for k in sorted(set(so) | set(sn)) if so.get(k, []) != sn.get(k, [])]
    return why


def trial_stats(trials: Any) -> tuple[dict[tuple[str, str], tuple[int, float, float]], dict[str, float]]:
    """``{(setting, metric): (n, mean, sd)}`` and ``{setting: trials that finished}`` from a record of the trials."""
    stats: dict[tuple[str, str], tuple[int, float, float]] = {}
    ok: dict[str, float] = {}
    for c in (trials.get("cells") if isinstance(trials, dict) else None) or []:
        if not isinstance(c, dict):
            continue
        k = str(c.get("key"))
        ok[k] = float(c.get("ok") or 0)
        for m, rec in (c.get("metrics") or {}).items():
            vs = _values(rec)
            if len(vs) > 1:
                mu = sum(vs) / len(vs)
                stats[(k, m)] = (len(vs), mu, math.sqrt(sum((v - mu) ** 2 for v in vs) / (len(vs) - 1)))
    return stats, ok


_ESTIMATE = frozenset({"value", "mean", "estimate", "est", "proportion", "share", "rate", "median"})
_ERROR = frozenset({"se", "sem", "stderr", "std_err", "standard_error"})
_SPREAD = frozenset({"sd", "std", "stdev"})
_ENDS = frozenset({"lo", "hi", "low", "high", "lower", "upper", "ci", "ci_lo", "ci_hi", "ci_low", "ci_high", "ci_lower",
                   "ci_upper", "interval", "ci95", "ci95_lo", "ci95_hi"})


def number_kind(key: str) -> str:
    """What a compared number is: ``estimate`` (a mean or a share a trial's values average to), ``error`` (a standard
    error), ``spread`` (a standard deviation), ``end`` (an end of an interval) or ``other`` (a count, a coverage, anything FI
    knows no sampling error of)."""
    if key.startswith("trials/"):
        return "estimate" if key.endswith("/mean") else "other"
    m = re.match(r"derived/derived/[^/]+(?:/by_setting/[^/]+)?(?:/([^/]+))?$", key)
    leaf = re.sub(r"\[\d+\]$", "", (m.group(1) if m and m.group(1) else "")).lower()
    if not leaf or leaf in _ESTIMATE:
        return "estimate"
    return "error" if leaf in _ERROR else "spread" if leaf in _SPREAD else "end" if leaf in _ENDS else "other"


def uncertainty(key: str, old: float, stats: dict, ok: dict[str, float], kinds: dict[str, str]) -> float | None:
    """The Monte Carlo error of the number at ``key`` in the delivered run, when FI's records give one: for a mean or a share
    its standard error, for an end of an interval the same, for a standard error or a deviation its own sampling error (its
    value over sqrt(2(n-1))); ``None`` for a count, a coverage or anything else, which then counts as changed beyond
    :data:`REL_TOL`."""
    metric, setting = metric_of(key)
    if metric is None or setting is None:
        return None
    kind = number_kind(key)
    s = stats.get((setting, metric))
    if kind in ("error", "spread"):
        return abs(old) / math.sqrt(2 * (s[0] - 1)) if s and s[0] > 1 else None
    named = re.search(r"coverage|rate|fraction", key.split("derived/derived/")[-1], re.IGNORECASE) is not None
    if (not key.startswith("trials/") and 0 <= old <= 1 and kind in ("estimate", "other")
            and (kinds.get(metric) == "proportion" or named)):
        # a share (declared, or named a coverage, rate or fraction): its binomial error over the trials
        n = s[0] if s else ok.get(setting)
        return math.sqrt(max(old * (1 - old), 1e-12) / n) if n and n >= 2 else None
    if kind not in ("estimate", "end"):
        return None
    return s[2] / math.sqrt(s[0]) if s else None


def declared_precision(protocol: Any) -> tuple[str, float] | None:
    """``(metric, half width)`` of the precision the frozen protocol holds a result to (``precision.target_half_width`` on
    ``precision.metric``, or on the plan's only metric), in the unit of that result; ``None`` when the plan declares none, or
    names no metric it declares. Read from the record only: nothing is taken from the plan's text."""
    from . import run_estimate as _run_estimate

    if not isinstance(protocol, dict) or not isinstance(protocol.get("precision"), dict):
        return None
    width = protocol["precision"].get("target_half_width")
    metric, _kind = _run_estimate.precision_metric(protocol)
    # a result worked out afterwards from the results (the plan's ``derived``) can carry the plan's precision as well
    declared = {str(m.get("id")) for key in ("metrics", "derived") for m in protocol.get(key) or [] if isinstance(m, dict)}
    if (isinstance(width, bool) or not isinstance(width, (int, float)) or not 0 < float(width) < float("inf")
            or not metric or metric not in declared):
        return None
    return metric, float(width)


def plan_allowance(se: float | None) -> float | None:
    """How far a number the plan holds to a precision may move and still be unchanged: the delivered run's own measured
    standard error of that number, nothing else. ``None`` when FI's record has no standard error for it: nothing is excused,
    because no measured noise says the move is noise (the plan's target half-width is what the plan needs the noise to
    reach, not a bias it accepts, and no fixed share of it or of the value is measured)."""
    return se


def _end_side(key: str) -> str:
    """``lo`` or ``hi`` for the key of an end of an interval, else an empty string."""
    last = key.rsplit("/", 1)[-1].lower()
    indexed = re.fullmatch(r"(?:ci|ci95|ci_95|interval|ci_bounds|bounds)\[([01])\]", last)
    if indexed:  # an interval stored as a pair: index 0 is its lower end, 1 its upper end
        return "lo" if indexed.group(1) == "0" else "hi"
    leaf = re.sub(r"\[\d+\]$", "", last)
    if leaf in ("lo", "low", "lower", "ci_lo", "ci_low", "ci_lower", "ci95_lo"):
        return "lo"
    return "hi" if leaf in ("hi", "high", "upper", "ci_hi", "ci_high", "ci_upper", "ci95_hi") else ""


def counted(changes: list[dict[str, Any]], protocol: Any, base_trials: Any, redrawn: bool) -> tuple[list[dict[str, Any]], list[str]]:
    """Which of the compared changes count, and why the others do not (``notes``). ``redrawn``: the repair changes how random
    numbers are drawn, so every Monte Carlo number moves a little and only a move beyond its uncertainty counts."""
    metrics = [m for m in (protocol.get("metrics") if isinstance(protocol, dict) else None) or [] if isinstance(m, dict)]
    from . import contract as _contract

    roles = _contract.raw_roles(protocol)
    kinds = {m.get("id"): m.get("kind") for m in metrics}
    stats, ok = trial_stats(base_trials)
    notes: list[str] = []
    keep: list[dict[str, Any]] = []
    refs = 0
    unmeasured: set[str] = set()  # results held to a precision whose record has no standard error
    plan_precision = declared_precision(protocol)
    pending: list[tuple[dict[str, Any], tuple[str | None, str | None], float]] = []  # inside the plan's precision, not yet excused
    for c in changes:
        metric, setting = metric_of(c["key"])
        if metric and roles.get(metric) == "reference":
            refs += 1
            continue
        counts = not (c["key"].endswith("/ok") or c["key"].endswith("/failed"))
        if redrawn and c["new"] is not None and counts:
            se = uncertainty(c["key"], c["old"], stats, ok, kinds)
            move = abs(c["new"] - c["old"])
            # a constant metric has no noise: a move beyond floating-point rounding is beyond it, rounding is no change
            if se is not None and ((se == 0 and math.isclose(c["new"], c["old"], rel_tol=1e-9, abs_tol=1e-12))
                                   or (se > 0 and move / (math.sqrt(2) * se) <= Z)):
                continue  # inside the Monte Carlo noise
        if plan_precision and metric == plan_precision[0] and c["new"] is not None and counts and number_kind(c["key"]) in ("estimate", "end"):
            allowed = plan_allowance(uncertainty(c["key"], c["old"], stats, ok, kinds))
            if allowed is None:
                unmeasured.add(metric)
            elif abs(c["new"] - c["old"]) <= allowed:
                pending.append((c, (metric, setting), allowed))
                continue
        keep.append(c)
    # One unit per (result, setting): a number of it that counts takes the plan's allowance from all the others, and so does an
    # interval whose width moves by more than the allowance.
    blocked = {(m, st) for c in keep for m, st in [metric_of(c["key"])] if plan_precision and m == plan_precision[0]}
    for pair in {p for _c, p, _a in pending}:
        ends = [(c, a) for c, q, a in pending if q == pair and _end_side(c["key"])]
        lo = sum(c["new"] - c["old"] for c, _a in ends if _end_side(c["key"]) == "lo")
        hi = sum(c["new"] - c["old"] for c, _a in ends if _end_side(c["key"]) == "hi")
        if ends and abs(hi - lo) > min(a for _c, a in ends):
            blocked.add(pair)
    inside: dict[str, float] = {}  # result -> the largest move that stayed inside the plan's precision
    for c, pair, _a in pending:
        if pair in blocked:
            keep.append(c)
        else:
            inside[pair[0] or ""] = max(inside.get(pair[0] or "", 0.0), abs(c["new"] - c["old"]))
    keep.sort(key=lambda c: next((i for i, x in enumerate(changes) if x is c), 0))
    if refs:
        notes.append(f"{refs} changed value(s) are references the plan declares: that repairs the plan, not the code")
    for m, move in sorted(inside.items()):
        notes.append(f"{m} moves by {move:.3g}, within its own standard error")
    for m in sorted(unmeasured):
        notes.append(f"{m} has no standard error in FI's record, so a move of it is not excused as noise")
    if redrawn:
        notes.append("the repair changes how random numbers are drawn: a number counts only beyond its Monte Carlo uncertainty")
    return keep, notes


# ---- running a copy of the study --------------------------------------------------------------------------------------
def copy_code(quest_root: Path | str, dest: Path | str) -> Path:
    """A copy of the quest's ``code/`` (no history, caches or earlier output) under ``dest``; the folder it is in."""
    dest = Path(dest) / "code"
    shutil.copytree(Path(quest_root) / "code", dest, ignore=_COPY_SKIP)
    return dest


def changed_files(quest_root: Path | str, copy: Path | str) -> dict[str, tuple[str, str]]:
    """``{path: (old text, new text)}`` of the ``.py`` files the copy has changed (or added) against the quest's ``code/``."""
    root, copy = Path(quest_root) / "code", Path(copy)
    out: dict[str, tuple[str, str]] = {}
    for p in sorted(copy.rglob("*.py")):
        rel = p.relative_to(copy)
        if {"output", "__pycache__"} & set(rel.parts):
            continue
        new = p.read_text(encoding="utf-8")
        old = (root / rel).read_text(encoding="utf-8") if (root / rel).is_file() else ""
        if new != old:
            out[rel.as_posix()] = (old, new)
    return out


async def _run(executor: Any, python: Path | str, argv: list[str], cwd: Path, timeout_s: int, env: dict[str, str] | None):
    return await executor.execute([str(python), "-B", *argv], cwd=cwd, timeout_s=int(timeout_s), env=env)


#: How often a rerun that is still going says where it is (the main run's "still running" line uses 30 s too).
PROGRESS_EVERY_S = 30.0
_MARK = "_fi_rerun_progress.txt"
#: Runs the study's own ``run.py`` unchanged and notes each setting (or design of the search) it finishes in ``_MARK`` beside it,
#: with the number of settings first when the study's grid gives it; ``run.py`` is not edited (its text is part of what the
#: trials' cache key hashes). A note that cannot be written is skipped: the line then says only that the study is running.
_WRAPPER = r'''import os, runpy, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
mark = os.path.join(here, "_fi_rerun_progress.txt")
run = os.path.join(here, "run.py")
try:
    import json
    study = json.load(open(os.path.join(here, "study.json"), encoding="utf-8"))
    if study.get("entry") and not study.get("optimisation") and not study.get("sub_studies"):
        n = 1
        for values in (study.get("grid") or {}).values():
            n *= len(values)
        print("total=%d" % n, file=open(mark, "a"))
except BaseException:
    pass
_call = subprocess.call
def _noted(args, *a, **k):
    r = _call(args, *a, **k)
    try:
        for word, tag in (("--cell", "c"), ("--evaluate", "e")):
            if word in args:
                print(tag, file=open(mark, "a"))
    except BaseException:
        pass
    return r
subprocess.call = _noted
sys.argv = ["run.py"] + sys.argv[1:]
runpy.run_path(run, run_name="__main__")
'''


def progress_of(copy: Path, elapsed_s: float) -> str:
    """Where a rerun of the whole study is, in the words of the main run's "still running" line (core/run_estimate.py:
    ``progress_line``): how many settings are done and about how long is left; empty when nothing was noted."""
    try:
        notes = (copy / _MARK).read_text(encoding="utf-8").split()
    except OSError:
        return ""
    total = next((int(n[6:]) for n in notes if n.startswith("total=") and n[6:].isdigit()), 0)
    done = notes.count("c")
    designs = notes.count("e")
    if total > 0:
        from . import run_estimate as _estimate

        return _estimate.progress_line(min(done, total), total, min(done, total), total, elapsed_s)
    bits = ([f"{done} setting{'s' if done != 1 else ''} done"] if done else []) +            ([f"{designs} design{'s' if designs != 1 else ''} tried"] if designs else [])
    return ", ".join(bits)


async def _say_while(task: Any, where: Any, say: Any, finding: str) -> Any:
    """Await ``task``; every ``PROGRESS_EVERY_S`` seconds say where the rerun is (``where(elapsed seconds)``), as the main run
    does."""
    from .run_estimate import plain_duration

    began = time.monotonic()
    who = f"the rerun of finding {finding}" if finding else "the rerun of the study with a repair"
    try:
        while True:
            done, _pending = await asyncio.wait({task}, timeout=PROGRESS_EVERY_S)
            if done:
                return task.result()
            try:
                at = where(time.monotonic() - began)
                say(f"{who} is still running, {plain_duration(time.monotonic() - began)} elapsed" + (f": {at}" if at else ""))
            except Exception:  # noqa: BLE001 - a line about progress never stops the rerun
                pass
    finally:
        if not task.done():  # the caller was cancelled: the study's process is stopped with it, as when it is awaited directly
            task.cancel()
            await asyncio.wait({task})  # its clean-up (the process tree) is finished before the cancel goes on


def parallel(quest_root: Path | str, protocol: Any, default: int = 1) -> int | None:
    """How many settings at the same time a rerun of the whole study runs, ``None`` when it runs through the study's own
    ``run.py`` (one setting after another). A study whose stored trials FI's trial runner ran (FI's ledger of them and its
    run record are there) and that is no search for the best design is run again the way that run ran: as many settings at
    once as it had (:func:`core.run_facts.settings_at_once`), or ``default`` when FI did not count them."""
    from . import run_facts as _run_facts
    from . import trial_runner as _tr
    from .split_run import SIMULATE_NAME

    root = Path(quest_root)
    if not isinstance(protocol, dict) or isinstance(protocol.get("optimisation"), dict):
        return None
    if not (_tr.entries(root / "code" / SIMULATE_NAME) & {"run_trial", "run_cell"}):
        return None
    if not ((root / "raw" / "trials.json").is_file() and (root / "raw" / "ledger.jsonl").is_file()):
        return None
    if not isinstance(_run_facts.read(root).get("trials_run"), dict):
        return None
    return _run_facts.settings_at_once(root) or max(1, int(default or 1))


async def _analysis(executor: Any, python: Path | str, code: Path, trials: Path, out: Path, timeout_s: float,
                    env: dict[str, str] | None, raw: Path | None = None, protocol: Any = None,
                    launch: list[str] | None = None) -> Any:
    """The study's analysis (``experiment.py`` of ``code``) on the record of the trials ``trials``, in ``out``; with ``raw``,
    the other files of that folder too (a search's record of the designs it evaluated). FI's value of each result
    ``protocol`` declares largest or smallest is written again from these trials (core/extremes.py), after the copy, so the
    analysis never reads the delivered run's. ``launch``: a script that runs ``code/experiment.py`` in place of python itself
    (the observer of core/not_a_number.py)."""
    from . import extremes as _extremes

    (out / "raw").mkdir(parents=True)
    if raw is not None and raw.is_dir():
        for item in raw.iterdir():
            if item.is_file() and item.name != "trials.json":
                shutil.copy2(item, out / "raw" / item.name)
    shutil.copy2(trials, out / "raw" / "trials.json")
    shutil.copytree(code, out / "code", ignore=_COPY_SKIP)
    env = {**(env or {}), "FI_TRIALS": "raw/trials.json", "FI_RAW_DIR": "raw", "FI_REPLICATE_SEED": "0", "FI_REPLICATE_INDEX": "0"}
    _extremes.provide(env, out, out / "raw" / "trials.json", protocol)
    return await _run(executor, python, [*(launch or []), "code/experiment.py"], out, max(1, int(timeout_s)), env)


def _ended(ran: Any, out: Path, names: list[str], timeout_s: float, mode: str, secs: float,
           info: dict[str, Any]) -> tuple[str, Path | None, str, float, bool]:
    # no result file to write (the delivered numbers are FI's record of the trials, rewritten by the trial runner): the
    # analysis must still end cleanly, so a crash in it is never read as a run
    wrote = (wrote_results(out, names) if names else ran.returncode == 0) and (out / "raw" / "trials.json").is_file()
    if getattr(ran, "timed_out", False):
        info["timed_out"] = True
        return mode, None, f"the repaired study did not finish within {int(timeout_s)} s", secs, False
    if ran.returncode != 0 and not wrote:
        return mode, None, f"the repaired code did not run to the end ({_error_of(ran)})", secs, True
    if not wrote:
        return mode, None, "the repaired study wrote no results", secs, True
    return mode, out, "", secs, False


def sample_size(settings: int) -> int:
    """How many of ``settings`` a sample rerun runs (:data:`SAMPLE_SHARE`, at least :data:`SAMPLE_MIN`); 0 when that would be
    half of them or more, where a sample saves too little to be worth a second run."""
    k = max(SAMPLE_MIN, math.ceil(SAMPLE_SHARE * settings))
    return k if 2 * k <= settings else 0


def spliced(delivered: Any, sample: dict[str, Any], keys: set[str]) -> dict[str, Any]:
    """The record of the trials the analysis reads after a sample rerun: the delivered record, with the settings in ``keys``
    (and every record of a value their runs compared inside them, :func:`core.in_run.record_key`) replaced by the sample's
    (``sample``, the summary of the sampled settings). The settings not sampled keep the delivered run's numbers, so a number
    that differs from the delivered one was moved by the repair."""
    from . import in_run as _in_run

    def owned(c: Any) -> bool:
        key = c.get("key") if isinstance(c, dict) else None
        if key in keys:
            return True
        level = c.get("level") if isinstance(c, dict) else None
        return isinstance(level, dict) and any(key == _in_run.record_key(k, _in_run.level_key(level)) for k in keys)

    doc = dict(delivered) if isinstance(delivered, dict) else {"schema": "fi.trials/v1", "cells": []}
    new = {c.get("key"): c for c in sample.get("cells") or [] if isinstance(c, dict)}
    cells: list[Any] = []
    for c in doc.get("cells") or []:
        key = c.get("key") if isinstance(c, dict) else None
        if owned(c):
            if key in new:
                cells.append(new.pop(key))
            continue  # a record the repaired run no longer gives
        cells.append(c)
    cells.extend(new.values())
    doc["cells"] = cells
    return doc


async def run_copy(executor: Any, python: Path | str, quest_root: Path | str, copy: Path, files: list[str], timeout_s: float,
                   env: dict[str, str] | None, work: Path, results_root: Path | str | None = None, *, say: Any = None,
                   finding: str = "", derived: str = "data/results/derived.json", protocol: Any = None,
                   at_once: int | None = None, info: dict[str, Any] | None = None,
                   sample: int = 0) -> tuple[str, Path | None, str, float, bool]:
    """Run the study of a copy of ``code/``: ``(mode, folder holding data/ and raw/ it wrote or None, why not, seconds, crashed)``.
    Only the analysis, on the recorded trials, when the changed ``files`` are all analysis files (:func:`analysis_only`). Else
    the whole study: with ``at_once`` (:func:`parallel`) as the delivered run ran it, through FI's trial runner with that many
    settings at the same time and only the settings it ran, then the analysis on the trials recorded (:func:`_run_like_main`);
    without, through the study's own entry (``run.py``). The whole study is not started when FI's record of the delivered run
    says it would take longer than ``timeout_s`` (:func:`expected_seconds`): the answer is then "could not rerun" at 0 s. A
    run that ends with a non-zero code after writing its results counts as a run (FI's analysis frame ends some studies that
    way). The run wrote results when it wrote what the delivered run's numbers are read from (:func:`result_names`), not a
    file name this module fixes: an older study writes ``result.json``, and a study whose delivered run left no result file FI
    reads is read, through FI's trial runner, from FI's record of its trials alone. ``info`` gets ``timed_out`` when the run ran out of
    its time. ``sample``: run only that many of the delivered run's settings, spread over the plan, and the analysis on the
    delivered record of the trials with those settings replaced (:func:`spliced`); only through FI's trial runner (mode
    :data:`SAMPLE_MODE`)."""
    began = time.monotonic()
    quest_root = Path(quest_root)
    base_root = Path(results_root or quest_root)
    raw_trials = base_root / "raw" / "trials.json"
    names = result_names(base_root, derived)
    info = info if info is not None else {}
    if analysis_only(files) and raw_trials.is_file():
        mode = "analysis only"
        out = work / "ao"
        ran = await _analysis(executor, python, copy, raw_trials, out, timeout_s, env, protocol=protocol)
        return _ended(ran, out, names, timeout_s, mode, time.monotonic() - began, info)
    mode = "whole study"
    why = "" if sample else too_long(quest_root, at_once, timeout_s)
    if why:
        return mode, None, why, 0.0, False
    if at_once is not None and isinstance(protocol, dict):
        # a delivered run with no result file FI reads has its numbers in FI's record of the trials alone: that record,
        # which the trial runner writes again, is what the rerun must write (only on this path: an analysis-only rerun
        # copies the delivered record, so there the analysis's own result file is still required)
        trials_only = raw_trials.is_file() and not wrote_results(base_root, names)
        return await _run_like_main(executor, python, quest_root, base_root, copy, protocol, timeout_s, env, work, int(at_once),
                                    [] if trials_only else names, say=say, finding=finding, info=info, began=began,
                                    sample=sample)
    if sample and searched_by_fi(base_root, protocol, copy):
        return await _run_designs(executor, python, quest_root, base_root, copy, protocol, timeout_s, env, work,
                                  names, say=say, finding=finding, info=info, began=began, sample=sample)
    if sample:
        return SAMPLE_MODE, None, "a sample of the settings is run only through FI's trial runner", 0.0, False
    out = copy / "output"
    if not (copy / "run.py").is_file():
        return mode, None, "the code has no run.py to run the study again with", time.monotonic() - began, False
    wrapped = False
    if say is not None:
        try:
            (copy / "_fi_rerun_run.py").write_text(_WRAPPER, encoding="utf-8")
            (copy / _MARK).unlink(missing_ok=True)
            wrapped = True
        except OSError:  # no note of progress then: the study itself still runs
            pass
    if not wrapped:
        ran = await _run(executor, python, ["run.py"], copy, max(1, int(timeout_s)), env)
    else:
        ran = await _say_while(asyncio.ensure_future(
            _run(executor, python, ["_fi_rerun_run.py"], copy, max(1, int(timeout_s)), env)),
            lambda elapsed: progress_of(copy, elapsed), say, finding)
    return _ended(ran, out, names, timeout_s, mode, time.monotonic() - began, info)


def _plan_progress(root: Path, seen: list[Any], elapsed_s: float, at_once: int = 1) -> str:
    """Where a rerun through FI's trial runner is (the plan it was told, ``seen``), in the words of the main run's line."""
    if not seen:
        return ""
    from . import run_estimate as _estimate
    from .trial_runner import RowLines

    plan, rows = seen[-1], RowLines(root, running=True)
    done_trials = done_cells = 0
    settings: list[tuple[int, float | None, float | None]] = []
    for task in plan:
        got = rows.trials(task)
        settings.append((max(0, len(task["trials"]) - got), rows.trial_seconds(task), None))
        done_trials += got
        done_cells += got >= len(task["trials"])
    return _estimate.progress_line(done_cells, len(plan), done_trials, sum(len(t["trials"]) for t in plan), elapsed_s,
                                   _estimate.time_left(settings, at_once))


#: The record a search for the best design keeps of the designs it evaluated (written by ``code/fi_search.py``).
SEARCH_RECORD = "raw/optimisation_ledger.jsonl"


def searched_by_fi(base_root: Path | str, protocol: Any, copy: Path) -> bool:
    """Whether the delivered study is a search for the best design whose every evaluation FI's trial runner made (its record
    of the trials, its ledger and the search's record of the designs are there, and the repaired simulation has an entry FI
    calls), each on one cell with no values compared inside the run (FI's record of the trials holds no record per value):
    a sample of its designs can then be evaluated alone, on the very cells the record holds."""
    from . import trial_runner as _tr
    from .split_run import SIMULATE_NAME

    root = Path(base_root)
    if not isinstance(protocol, dict) or not isinstance(protocol.get("optimisation"), dict):
        return False
    if not all((root / rel).is_file() for rel in ("raw/trials.json", "raw/ledger.jsonl", SEARCH_RECORD)):
        return False
    if not _tr.entries(copy / SIMULATE_NAME) & {"run_trial", "run_cell"}:
        return False
    record = _json(root / "raw" / "trials.json")
    cells = record.get("cells") if isinstance(record, dict) else None
    return isinstance(cells, list) and bool(cells) and not any(isinstance(c, dict) and "level" in c for c in cells)


def _design_order(base_root: Path, block: dict[str, Any], keys: list[str], n: int,
                  cells: dict[str, dict[str, Any]]) -> list[str]:
    """``n`` of the evaluated designs ``keys`` (in the order the search evaluated them; ``cells``: FI's record of each, by
    key): the baseline and the best feasible design the search's own record names first (what a paper's numbers are read
    at), each found as the recorded cell that holds its values, then designs spread over the rest."""
    evals: list[dict[str, Any]] = []
    direction = str((block.get("objective") or {}).get("direction") or "") if isinstance(block.get("objective"), dict) else ""
    try:
        lines = (base_root / SEARCH_RECORD).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("event") == "search" and isinstance(event.get("objective"), dict):
            direction = str(event["objective"].get("direction") or direction)
        elif event.get("event") == "evaluation" and isinstance(event.get("design"), dict):
            evals.append(event)
    known = set(keys)
    first: list[str] = []

    def add(design: dict[str, Any]) -> None:
        for key in keys:
            cell = (cells.get(key) or {}).get("cell")
            if isinstance(cell, dict) and all(k in cell and cell[k] == v for k, v in design.items()):
                if key in known and key not in first:
                    first.append(key)
                return

    for event in evals:
        if event.get("stage") == "baseline":
            add(event["design"])
    feasible = [e for e in evals if e.get("feasible") is not False and isinstance(e.get("objective"), (int, float))
                and not isinstance(e.get("objective"), bool) and math.isfinite(e["objective"])]
    if feasible:
        pick = max if direction.lower().startswith("max") else min
        add(pick(feasible, key=lambda e: e["objective"])["design"])
    first = first[:n]
    rest = [k for k in keys if k not in first]
    m = n - len(first)
    spread = [rest[(i * len(rest)) // m] for i in range(m)] if m > 0 and rest else []
    return first + [k for k in dict.fromkeys(spread)]


async def _run_designs(executor: Any, python: Path | str, quest_root: Path, base_root: Path, copy: Path, protocol: dict[str, Any],
                       timeout_s: float, env: dict[str, str] | None, work: Path, names: list[str], *, say: Any, finding: str,
                       info: dict[str, Any], began: float, sample: int) -> tuple[str, Path | None, str, float, bool]:
    """A sample of the designs a search for the best design evaluated (:func:`searched_by_fi`), each evaluated alone through
    FI's trial runner as the search evaluated it (the trials and the seeds FI's ledger recorded for it, as a design of the
    search), and the analysis on the delivered record of the trials with those designs replaced (:func:`spliced`). The search
    itself is not run: which designs it would evaluate after a repair is not known, so a sample shows a change or a repair
    that does not run, never that the search gives the same numbers."""
    from . import phased as _phased
    from . import run_facts as _run_facts
    from . import trial_runner as _tr
    from .split_run import SIMULATE_NAME

    mode = SAMPLE_MODE
    block = protocol["optimisation"]
    ledger = ledger_of(base_root)
    delivered = _json(base_root / "raw" / "trials.json")
    if ledger is None or not ledger.planned or not isinstance(delivered, dict):
        return mode, None, "FI has no ledger of the delivered search's trials to run them again from", 0.0, False
    cells = {c["key"]: c for c in delivered.get("cells") or []
             if isinstance(c, dict) and isinstance(c.get("key"), str) and isinstance(c.get("cell"), dict)}
    # The trials each design ran: a design some of whose trials the delivered run's time limit cut off is evaluated with
    # the trials that ran, when those are its first ones (as a pass at the best design the time cut short leaves them):
    # alone, with every planned trial, its numbers would differ for that reason only. One whose cut trials are not its last
    # is not sampled, nor one cut off whole.
    ran = {k: n - len(ledger.cut.get(k, ())) for k, n in ledger.planned.items()
           if ledger.cut.get(k, set()) == set(range(n - len(ledger.cut.get(k, ())), n))}
    order = [k for k in ledger.planned if k in cells and ran.get(k, 0) > 0]
    picked = _design_order(base_root, block, order, sample, cells)
    if len(picked) < sample:
        return mode, None, "FI could not spread a sample over the designs the delivered search evaluated", 0.0, False
    info["sampled_keys"] = list(picked)
    base = int(_phased.seed_env(quest_root, {"FI_REPLICATE_SEED": "0", "FI_REPLICATE_INDEX": "0"}, record=False)
               .get("FI_REPLICATE_SEED") or 0)
    deterministic = "run_trial" not in _tr.entries(copy / SIMULATE_NAME)
    # One seed for trial t of every design, or one per design: the seeds FI's ledger recorded say which the search used.
    paired = None
    for candidate in (True, False):
        if all(ledger.seeds.get((k, t), None if deterministic else -1)
               == (None if deterministic else _tr.trial_seed(base, "" if candidate else k, t))
               for k in picked for t in range(ledger.planned[k]) if (k, t) in ledger.seeds):
            paired = candidate
            break
    if paired is None:
        return mode, None, "the rerun would give the designs' trials other seeds than the delivered search gave them", 0.0, False
    root = work / "trials"
    root.mkdir(parents=True)

    def copy_inputs() -> None:
        shutil.copytree(copy, root / "code", ignore=_COPY_SKIP)
        for name in ("inputs", "data"):
            src = quest_root / name
            if src.is_dir():
                shutil.copytree(src, root / name, ignore=lambda folder, items, src=src: (
                    {"results"} if Path(folder) == src and name == "data" else set()))

    await asyncio.to_thread(copy_inputs)
    thresholds = delivered.get("thresholds") if isinstance(delivered.get("thresholds"), dict) else None
    at_once = max(1, int(_run_facts.settings_at_once(base_root) or 1))  # as many at once as the delivered run had, else one
    groups: dict[int, list[str]] = {}
    for key in picked:  # designs with as many trials that ran, run together (a search's check runs may have more)
        groups.setdefault(int(ran[key]), []).append(key)
    ran_cells: list[Any] = []
    seen: list[Any] = []
    for trials_each, keys in groups.items():
        left = timeout_s - (time.monotonic() - began)
        if left < 1:
            info["timed_out"] = True
            return mode, None, f"the repaired designs did not finish within {int(timeout_s)} s", time.monotonic() - began, False
        task = asyncio.ensure_future(_tr.run_trials(
            executor, python, root, f"code/{SIMULATE_NAME}", {}, runs_per_setting=1 if deterministic else trials_each,
            base_seed=base, deterministic=deterministic, timeout_s=max(1, int(left)), env=env, thresholds=thresholds,
            paired=paired, on_plan=seen.append, at_once=at_once, cell_list=[cells[k]["cell"] for k in keys], kind="search"))
        run = await (_say_while(task, lambda elapsed: _plan_progress(root, seen, elapsed, at_once), say, finding)
                     if say is not None else task)
        ran_cells.extend(run.cells)
    secs = time.monotonic() - began
    loaded = sorted({c.load_error for c in ran_cells if c.load_error})
    if loaded:
        return mode, None, f"the repaired simulation could not be loaded ({loaded[0][:300]})", secs, True
    late = [c.key for c in ran_cells for r in c.rows if str(r.get("reason") or "").startswith(_tr.OUT_OF_TIME)
            and r.get("trial") not in ledger.cut.get(c.key, set())]
    if late:
        info["timed_out"] = True
        return mode, None, (f"the repaired designs did not finish within {int(timeout_s)} s ({len(set(late))} design(s) "
                            "not reached)"), secs, False
    if ran_cells and not any(r.get("status") == "ok" for c in ran_cells for r in c.rows):
        reason = next((str(r.get("reason")) for c in ran_cells for r in c.rows if r.get("reason")), "every trial failed")
        return mode, None, f"the repaired code did not run to the end (no trial ran: {reason[:300]})", secs, True
    # a trial the delivered run's time limit cut off is recorded as it was cut off there (as :func:`_run_like_main` does)
    for cell_run in ran_cells:
        lost = sorted(ledger.cut.get(cell_run.key, set()))
        cell_run.rows = list(cell_run.rows) + [
            {"trial": t, "seed": ledger.seeds.get((cell_run.key, t)), "status": "failed", "reason": _tr.OUT_OF_TIME}
            for t in lost]
        cell_run.planned = max(int(cell_run.planned or 0), int(ledger.planned.get(cell_run.key, 0)))
    trials = root / "raw" / "trials.json"
    trials.parent.mkdir(parents=True, exist_ok=True)
    summary = spliced(delivered, _tr.summary_of(ran_cells, thresholds), set(picked))
    trials.write_text(json.dumps(summary, indent=1, allow_nan=True), encoding="utf-8")
    left = timeout_s - (time.monotonic() - began)
    if left < 1:
        info["timed_out"] = True
        return mode, None, f"the repaired designs did not finish within {int(timeout_s)} s", time.monotonic() - began, False
    out = work / "ao"
    ran_analysis = await _analysis(executor, python, copy, trials, out, left, env, raw=base_root / "raw", protocol=protocol)
    if ran_analysis.returncode != 0 and not getattr(ran_analysis, "timed_out", False):
        # the analysis read the search's own record beside the replaced designs: a number it wrote before it failed may
        # come from that mix, so it is no evidence (the whole search runs then)
        return mode, None, f"the analysis of the sampled designs did not end cleanly ({_error_of(ran_analysis)})", \
            time.monotonic() - began, False
    return _ended(ran_analysis, out, names, timeout_s, mode, time.monotonic() - began, info)


async def _run_like_main(executor: Any, python: Path | str, quest_root: Path, base_root: Path, copy: Path, protocol: dict[str, Any],
                         timeout_s: float, env: dict[str, str] | None, work: Path, at_once: int, names: list[str], *,
                         say: Any, finding: str, info: dict[str, Any], began: float,
                         sample: int = 0) -> tuple[str, Path | None, str, float, bool]:
    """The whole study of ``copy`` run as the delivered run ran it (the settings, the seeds and the trial runner of
    ``core.trial_runner.TrialsRunner``, with as many settings at once and, when it shared processes after FI's check that
    sharing gives the same numbers, the same groups of settings to a process), in a folder of its own under ``work``: never
    in the quest, whose record of the trials stays as it is. Only the settings the delivered run planned are run, and of them
    not the ones its time limit cut off whole; a trial it cut off is recorded the same way in the rerun's record of the
    trials, so the analysis reads the same settings as the delivered one did. The seeds are checked against FI's ledger
    before anything runs. ``sample``: only that many of those settings, the first of the plan's spread-out order
    (:func:`core.optimise_search.iter_spread_cells`), and the analysis on the delivered record with them replaced."""
    from . import in_run as _in_run
    from . import mc_error as _mc
    from . import metric_spec as _metric_spec
    from . import optimise_search as _search
    from . import phased as _phased
    from . import run_estimate as _estimate
    from . import run_facts as _run_facts
    from . import trial_runner as _tr
    from .split_run import SIMULATE_NAME

    mode = SAMPLE_MODE if sample else "whole study"
    ledger = ledger_of(base_root)
    if ledger is None or not ledger.planned:
        return mode, None, "FI has no ledger of the delivered run's trials to run them again from", 0.0, False
    grid = _search.study_grid(protocol)
    runs = int(protocol.get("runs_per_setting") or 1)
    inside = protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else None
    thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None
    paired = _mc.paired(protocol, quest_root)
    deterministic = "run_trial" not in _tr.entries(copy / SIMULATE_NAME)
    per = 1 if deterministic else max(1, runs)
    # The seed base the delivered run was given (moved for the confirm stage of a study run in two stages).
    base = int(_phased.seed_env(quest_root, {"FI_REPLICATE_SEED": "0", "FI_REPLICATE_INDEX": "0"}, record=False)
               .get("FI_REPLICATE_SEED") or 0)
    cells: dict[str, dict[str, Any]] = {}
    # A study cut at the time limit planned the first settings of the order it ran in (core/run_checks.py records it).
    sized = _estimate.read_record(quest_root).get("truncated")
    spread = isinstance(sized, dict) and sized.get("order") == _tr.ORDER_SPREAD
    for listed, cell in enumerate(_search.iter_spread_cells(grid) if spread else _search.iter_grid_cells(grid)):
        key = _tr.cell_key(cell)
        if key in ledger.planned:
            cells.setdefault(key, cell)
        if len(cells) == len(ledger.planned) or listed >= _search.MAX_LISTED_SETTINGS:
            break
    missing = [k for k in ledger.planned if k not in cells]
    if missing:
        return mode, None, ("the delivered run's record of the trials holds settings the plan's grid does not list now ("
                            + (missing[0] or "its one setting") + ")"), 0.0, False
    for key, planned in ledger.planned.items():
        wanted = _search.runs_of(grid, cells[key], per)
        if planned != wanted:
            return mode, None, (f"the delivered run planned {planned} trial(s) of {key or 'its one setting'} and the rerun "
                                f"would plan {wanted}"), 0.0, False
        for t in range(planned):
            want = None if deterministic else _tr.trial_seed(base, "" if paired else key, t)
            if (key, t) in ledger.seeds and ledger.seeds[(key, t)] != want:
                return mode, None, ("the rerun would give its trials other seeds than the delivered run gave them (trial "
                                    f"{t} of {key or 'its one setting'})"), 0.0, False
    cut = ledger.cut_settings()
    run_keys = [k for k in cells if k not in cut]
    if sample:
        picked: list[str] = []
        for listed, cell in enumerate(_search.iter_spread_cells(grid)):
            key = _tr.cell_key(cell)
            if key in cells and key not in cut and key not in picked:
                picked.append(key)
            if len(picked) >= sample or listed >= _search.MAX_LISTED_SETTINGS:
                break
        if len(picked) < sample:
            return mode, None, "FI could not spread a sample over the delivered run's settings", 0.0, False
        run_keys = [k for k in run_keys if k in set(picked)]
        info["sampled_keys"] = list(run_keys)
    root = work / "trials"
    root.mkdir(parents=True)

    def copy_inputs() -> None:
        shutil.copytree(copy, root / "code", ignore=_COPY_SKIP)
        for name in ("inputs", "data"):
            src = quest_root / name
            if src.is_dir():  # what a setting's process is given besides code/ (core/outside_run.py), without data/results/
                shutil.copytree(src, root / name, ignore=lambda folder, items, src=src: (
                    {"results"} if Path(folder) == src and name == "data" else set()))

    await asyncio.to_thread(copy_inputs)
    # Settings that shared a process in the delivered run share one here too, in the groups its sizing kept
    # (core/run_checks.py records them with the estimate); without the groups, as many to a process as it had.
    shared = _run_facts.settings_shared(quest_root)
    sizing = _estimate.read_record(quest_root) if shared else {}
    groups = [[str(k) for k in g] for g in sizing.get("shared_groups") or [] if isinstance(g, list)] or None
    allowance = sizing.get("group_allowance_s") if groups and isinstance(sizing.get("group_allowance_s"), (int, float)) else None
    seen: list[Any] = []
    task = asyncio.ensure_future(_tr.run_trials(
        executor, python, root, f"code/{SIMULATE_NAME}", grid, runs_per_setting=runs, base_seed=base,
        deterministic=deterministic, timeout_s=max(1, int(timeout_s)), env=env, thresholds=thresholds, paired=paired,
        on_plan=seen.append, in_each_run=inside, at_once=max(1, int(at_once)), per_process=shared or 1, groups=groups,
        # in the order the delivered run queued them (``cells`` was filled in that order: the spread-out one of a cut)
        group_allowance_s=allowance, cell_list=[cells[k] for k in run_keys], subset=_metric_spec.subset_means(protocol)))
    if say is not None:
        run = await _say_while(task, lambda elapsed: _plan_progress(root, seen, elapsed, at_once), say, finding)
    else:
        run = await task
    secs = time.monotonic() - began
    loaded = sorted({c.load_error for c in run.cells if c.load_error})
    if loaded:
        return mode, None, f"the repaired simulation could not be loaded ({loaded[0][:300]})", secs, True
    late = [c.key for c in run.cells for r in c.rows if str(r.get("reason") or "").startswith(_tr.OUT_OF_TIME)
            and r.get("trial") not in ledger.cut.get(c.key, set())]
    if late:
        # A setting the delivered run ran and the rerun did not reach is no change and no failure: the rerun did not finish.
        info["timed_out"] = True
        return mode, None, (f"the repaired study did not finish within {int(timeout_s)} s ({len(set(late))} setting(s) the "
                            "delivered run ran were not reached)"), secs, False
    if run.cells and run.ok_trials == 0:
        reason = next((str(r.get("reason")) for c in run.cells for r in c.rows if r.get("reason")), "every trial failed")
        return mode, None, f"the repaired code did not run to the end (no trial ran: {reason[:300]})", secs, True
    # The record of the trials the analysis reads: every setting the delivered run planned, in its order, and every trial its
    # time limit cut off recorded as it was cut off there.
    ran = {c.key: c for c in run.cells}
    levels = _in_run.level_cells(inside or {})
    every: list[Any] = []
    for key, planned in ledger.planned.items():
        if sample and key not in set(run_keys):
            continue
        lost = ledger.cut.get(key, set())
        cell_run = ran.get(key) or _tr.CellRun(key=key, cell=dict(cells[key]), planned=planned, levels=levels)
        rows = {r.get("trial"): r for r in cell_run.rows}
        cell_run.rows = [{"trial": t, "seed": ledger.seeds.get((key, t)), "status": "failed", "reason": _tr.OUT_OF_TIME}
                         if t in lost or t not in rows else rows[t] for t in range(planned)]
        every.append(cell_run)
    trials = root / "raw" / "trials.json"
    summary = _tr.summary_of(every, thresholds)
    if sample:
        summary = spliced(_json(base_root / "raw" / "trials.json"), summary, set(run_keys))
    trials.write_text(json.dumps(summary, indent=1, allow_nan=True), encoding="utf-8")
    left = timeout_s - (time.monotonic() - began)
    if left < 1:
        info["timed_out"] = True
        return mode, None, f"the repaired study did not finish within {int(timeout_s)} s", time.monotonic() - began, False
    out = work / "ao"
    ran_analysis = await _analysis(executor, python, copy, trials, out, left, env, protocol=protocol)
    return _ended(ran_analysis, out, names, timeout_s, mode, time.monotonic() - began, info)


def _error_of(ran: Any) -> str:
    """The error a failed run printed: its last lines that name an error, else the end of what it printed."""
    text = (ran.stderr or "") + "\n" + (ran.stdout or "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    named = [ln for ln in lines if re.search(r"Error|Exception|Unknown|Traceback|not declared|undeclared", ln)]
    return " | ".join((named or lines)[-3:])[:400]


def _names(key: str, quantity: str) -> bool:
    """Whether the compared number ``key`` is of ``quantity``: its result in the record of the analysis, or its name inside the
    key of a number of another result file."""
    return metric_of(key)[0] == quantity or re.search(r"(?<![\w])" + re.escape(quantity) + r"(?![\w])", key) is not None


def affected_files(root: Path | str, names: set[str], mode: str) -> set[str]:
    """Which of the delivered result files ``names`` the rerun can affect, from FI's record of which step wrote each one
    (``core/step_writes.py``). A file is affected when the step that wrote it is a step the rerun reran, or reads the output
    of one: the analysis-only rerun reran the analysis; a whole-study rerun reran every step. The analysis reads what the
    simulation wrote, so a file the simulation wrote is not affected by a rerun of the analysis alone. A file FI recorded no
    writer for is not known to be safe: it counts as affected (the rerun then says it was not compared)."""
    from . import step_writes as _steps

    wrote = _steps.read(root)
    reran = {_steps.ANALYSIS} if mode == "analysis only" else {_steps.ANALYSIS, _steps.SIMULATION}
    return {n for n in names if wrote.get(n) is None or wrote[n] in reran}


async def _varying(executor: Any, python: Path | str, quest_root: Path | str, protocol: Any, timeout_s: float,
                   env: dict[str, str] | None, results_root: Path | str | None, derived: str,
                   at_once: int | None, report: dict[str, Any] | None = None) -> tuple[set[str], float]:
    """The results that move when the delivered code itself runs again (on :data:`VARYING_SETTINGS` of the settings a sample
    runs, the first of the same spread-out order): a timing the study measures, a draw from an unseeded source. No repair
    moves them or keeps them still, so they are not compared. A result counts only when it moves at every one of those
    settings (a timing does; a result that moved at one setting is not known to move at another), and only from a run of them
    that lost no number and no trial (a lost one is a failure, not a variation). ``(names, seconds)``; no names when the run
    could not be made."""
    from .split_run import SIMULATE_NAME

    work = Path(tempfile.mkdtemp(prefix="fi_varying_"))
    began = time.monotonic()
    names: set[str] = set()
    try:
        probe = await asyncio.to_thread(copy_code, quest_root, work / "p")
        info: dict[str, Any] = {}
        mode, out, _why, _secs, _crashed = await run_copy(
            executor, python, quest_root, probe, [SIMULATE_NAME], timeout_s, env, work / "w", results_root, derived=derived,
            protocol=protocol, at_once=at_once, sample=VARYING_SETTINGS, info=info)
        probed = set(info.get("sampled_keys") or [])
        if out is not None and mode == SAMPLE_MODE and probed:
            base_root = Path(results_root or quest_root)
            cut = await asyncio.to_thread(cut_settings, base_root)
            base = without_settings(await asyncio.to_thread(results_of, base_root, derived), cut)
            new = without_settings(await asyncio.to_thread(results_of, out, derived), cut)
            moved = compare(base, new, EXACT_TOL)
            lost = any(c["new"] is None or c["old"] is None or c["key"].endswith(("/ok", "/failed")) for c in moved)
            if not lost:
                at: dict[str, set[str]] = {}
                for c in moved:
                    metric, setting = metric_of(c["key"])
                    if metric and setting in probed:
                        at.setdefault(metric, set()).add(setting)
                names = {m for m, settings in at.items() if settings == probed}
            if report is not None:  # a move the probe does not set aside: the code does not give its numbers again
                report["unexplained"] = lost or any(metric_of(c["key"])[0] not in names for c in moved)
    except Exception as exc:  # noqa: BLE001 - without it every result is compared, as before
        _LOG.warning("the delivered code could not be run again to see which results vary (%r)", exc)
        names = set()
    finally:
        await asyncio.to_thread(shutil.rmtree, work, True)
    return names, time.monotonic() - began


def _sample_of(quest_root: Path | str, copy: Path, protocol: Any, at_once: int | None, results_root: Path | str | None) -> int:
    """How many settings a sample rerun of the repair in ``copy`` runs first (:func:`sample_size`), or 0 when the rerun is not
    one of the whole study through FI's trial runner (only the analysis changed, no record of the trials, a study run
    through its own entry), the study has too few settings for a sample to save time, or the delivered run shared processes
    between settings (FI's check before sharing compared a whole group with some of its settings alone, so a part of a group
    is not known to give the delivered numbers)."""
    from . import run_facts as _run_facts

    if not isinstance(protocol, dict):
        return 0
    if at_once is None and not searched_by_fi(Path(results_root or quest_root), protocol, copy):
        return 0
    if _run_facts.settings_shared(Path(results_root or quest_root)):
        return 0
    if analysis_only(sorted(changed_files(quest_root, copy))):
        return 0
    ledger = ledger_of(Path(results_root or quest_root))
    if ledger is None or not ledger.planned:
        return 0
    return sample_size(len([k for k in ledger.planned if k not in ledger.cut_settings()]))


async def judge(executor: Any, python: Path | str, quest_root: Path | str, copy: Path, protocol: Any, timeout_s: float | None,
                env: dict[str, str] | None, *, source: str = "", results_root: Path | str | None = None,
                derived: str = "data/results/derived.json", disputed: list[str] | None = None, finding: str = "",
                at_once: int | None = None, whole: bool = False) -> Verdict:
    """As :func:`_judge` (``at_once``: :func:`parallel`); the repaired files the gate judged (run or not), its verdict and the result record the rerun wrote,
    if any, are then kept in ``code/``'s own git history under ``refs/fi/rerun/<finding>``
    (:func:`core.code_project.keep_rerun`), so a later case can be replayed on the very repair the gate judged. Keeping it
    never changes the verdict. ``whole``: nothing but this rerun can say which results the fault changes, so a sample of
    the settings that shows a change is followed by the whole study when FI's record says it fits the time left; the
    sample's answer stands when it does not fit or gives none."""
    seen: dict[str, Any] = {}
    verdict = None
    size = await asyncio.to_thread(_sample_of, quest_root, copy, protocol, at_once, results_root)
    varying: set[str] = set()
    probe_s = unsampled_s = 0.0
    if size and timeout_s is not None:
        probed: dict[str, Any] = {}
        varying, probe_s = await _varying(executor, python, quest_root, protocol, timeout_s, env, results_root, derived,
                                          at_once, report=probed)
        if at_once is None and probed.get("unexplained", True):
            # a search's designs evaluated alone did not give the delivered numbers (or could not be evaluated): a sample of
            # them is no evidence, and the whole search runs as before
            size = 0
            timeout_s -= probe_s
            unsampled_s = probe_s
        if timeout_s - (0.0 if unsampled_s else probe_s) < 1:
            # the delivered code's run took the time: nothing more is started, and no rerun of the study ran out of its time
            return Verdict("could_not", "the delivered code's run before the sample left no time to run the repaired code",
                           mode=SAMPLE_MODE, seconds=probe_s, source=source)
    if size and timeout_s is not None:
        # A sample of the settings first: a change it shows is the answer, and the whole study is not run. A sample that shows
        # none says nothing of the settings it did not run, so the whole study is run then, in the time left.
        tried = await _judge(executor, python, quest_root, copy, protocol, max(1.0, timeout_s - probe_s), env, source=source,
                             results_root=results_root, derived=derived, disputed=disputed, finding=finding, seen=seen,
                             at_once=at_once, sample=size, varying=varying)
        tried.seconds += probe_s  # the time of the rerun's sample stage: the delivered code's run and the repaired one's
        if tried.status == "changed" or tried.crashed:
            verdict = tried  # a repaired code that does not run on the sample does not run on the whole study either
            left = timeout_s - tried.seconds
            if whole and tried.status == "changed" and left >= FLOOR_S and not await asyncio.to_thread(
                    too_long, results_root or quest_root, at_once, left):
                held = dict(seen)
                every = await _judge(executor, python, quest_root, copy, protocol, left, env, source=source,
                                     results_root=results_root, derived=derived, disputed=disputed, finding=finding,
                                     seen=seen, at_once=at_once, varying=varying)
                every.seconds += tried.seconds
                if every.status == "changed":
                    verdict = every
                else:
                    tried.seconds = every.seconds
                    seen.clear()
                    seen.update(held)
        else:
            timeout_s = timeout_s - tried.seconds
            seen.pop("derived", None)  # what is kept with the answer is the whole study's record, not the sample's
            if timeout_s < FLOOR_S:
                # the whole study was not started: no rerun of it ran out of its time
                said = ("showed no change" if tried.status == "unchanged"
                        else f"could not be compared ({tried.why[:200]})")
                verdict = Verdict("could_not", f"a sample of {size} settings {said} and no time is left to run the "
                                  "whole study", mode=SAMPLE_MODE, seconds=tried.seconds, source=source, files=tried.files)
    if verdict is None:
        verdict = await _judge(executor, python, quest_root, copy, protocol, timeout_s, env, source=source,
                               results_root=results_root, derived=derived, disputed=disputed, finding=finding, seen=seen,
                               at_once=at_once, varying=varying)
        if size and timeout_s is not None:
            verdict.seconds += tried.seconds  # the sample's time is part of the rerun's
        verdict.seconds += unsampled_s  # a search's designs evaluated alone before the whole search
    if seen.get("files"):
        from . import code_project as _project

        extras = {"verdict.json": json.dumps(verdict.record(), indent=1)}
        if isinstance(seen.get("derived"), str):
            extras["derived.json"] = seen["derived"]
        try:
            await asyncio.to_thread(_project.keep_rerun, Path(quest_root), finding, seen["files"],
                                    f"the code a rerun of {finding or 'a finding'} ran: {verdict.status}", extras=extras, log=_LOG)
        except Exception as exc:  # noqa: BLE001 - a record of the run, never part of the answer
            _LOG.warning("the code of a rerun could not be kept (%r)", exc)
    return verdict


#: A result record larger than this is not kept with the rerun's code (its numbers are in the verdict's keys already).
KEEP_DERIVED_BYTES = 4_000_000


async def _judge(executor: Any, python: Path | str, quest_root: Path | str, copy: Path, protocol: Any, timeout_s: float | None,
                 env: dict[str, str] | None, *, source: str = "", results_root: Path | str | None = None,
                 derived: str = "data/results/derived.json", disputed: list[str] | None = None, finding: str = "",
                 seen: dict[str, Any] | None = None, at_once: int | None = None, sample: int = 0,
                 varying: set[str] | None = None) -> Verdict:
    """Run the study of ``copy`` (the quest's code with a repair applied) and compare what it reports with what the quest
    delivered (``results_root``, the quest folder by default). ``finding``: the id of the finding the repair is for; while the whole study runs, the quest's run.log says
    every 30 s which finding is being rerun, how many settings are done and about how long is left. ``disputed``: the quantities a reader's claim is about; with it, a repair that leaves a delivered number
    unwritten, or whose rerun never compared a disputed quantity, is "could not rerun", never "unchanged"."""
    changed = await asyncio.to_thread(changed_files, quest_root, copy)
    if not changed:
        return Verdict("could_not", "the repair changed no file", source=source)
    files = sorted(changed)
    if seen is not None:
        seen["files"] = {rel: text for rel, (_old, text) in changed.items()}
    if timeout_s is None:
        return Verdict("could_not", "FI has no record of how long the study takes, so a rerun cannot be bounded", source=source, files=files)
    work = Path(tempfile.mkdtemp(prefix="fi_rerun_"))
    try:
        logger = logging.getLogger(f"frontier_insight.{Path(quest_root).name}")  # the quest's own log, when it has one
        if not logger.handlers:
            logger = _LOG
        info: dict[str, Any] = {}
        mode, out, why, secs, crashed = await run_copy(executor, python, quest_root, copy, files, timeout_s, env, work, results_root,
                                                       say=lambda line: logger.info("[evidence_gate] %s", line), finding=finding,
                                                       derived=derived, protocol=protocol, at_once=at_once, info=info,
                                                       sample=sample)
        if out is None:
            return Verdict("could_not", why, mode=mode, seconds=secs, source=source, files=files, crashed=crashed,
                           timed_out=bool(info.get("timed_out")))
        base_root = Path(results_root or quest_root)
        # A setting the delivered run's time limit cut off has no delivered number: whether the rerun ran it or not is neither a
        # change nor a failure, so it is not compared (FI's ledger says which; without one every setting is compared).
        cut = await asyncio.to_thread(cut_settings, base_root)
        base = without_settings(await asyncio.to_thread(results_of, base_root, derived), cut)
        delivered = dict(base)  # every delivered number, before a file the repaired run did not write leaves the comparison
        new = without_settings(await asyncio.to_thread(results_of, out), cut)
        # a result the repair gives at another grain of settings is compared at each delivered setting (FI's own record)
        new_doc = await asyncio.to_thread(_json, out / derived)
        grid = grid_of(await asyncio.to_thread(_json, base_root / "raw" / "trials.json"))
        for k, v in regrained(await asyncio.to_thread(_json, base_root / derived), new_doc, grid).items():
            new.setdefault(k, v)
        if seen is not None and new_doc is not None:
            text = json.dumps(new_doc, indent=1)
            if len(text) <= KEEP_DERIVED_BYTES:
                seen["derived"] = text
        # a result file the repaired run did not write is not compared (an analysis-only rerun writes only derived.json)
        unwritten = await asyncio.to_thread(result_files, base_root, derived)
        unwritten -= await asyncio.to_thread(result_files, out)
        base = {k: v for k, v in base.items() if not any(k.startswith(f"file:{n}") for n in unwritten)}
        # Only a file the changed code can affect is left uncompared; one that no changed code writes is carried as delivered.
        carried = unwritten - await asyncio.to_thread(affected_files, base_root, unwritten, mode)
        unwritten -= carried
        # a rerun that wrote no result at all is a rerun that could not be compared
        if not base or not new:
            return Verdict("could_not", "the delivered or the repaired results hold no numbers to compare", mode=mode,
                           seconds=secs, source=source, files=files)
        redrawn = draws_changed({r: o for r, (o, _n) in changed.items()}, {r: n for r, (_o, n) in changed.items()})
        keep, notes = counted(compare(base, new, REL_TOL if redrawn else EXACT_TOL), protocol,
                              _json(base_root / "raw" / "trials.json"), bool(redrawn))
        # a quantity a reader's claim is about is always compared: a move of it is never set aside as variation
        varying = {m for m in (varying or set()) if not any(_names(m, q) or _names(q, m) or m == q for q in disputed or [])}
        if varying:
            # a result that moves when the delivered code itself runs again is no evidence of the repair (:func:`_varying`):
            # only its move at a setting is set aside; a number of it the repair lost, or one not read at a setting, is compared
            def noisy(c: dict[str, Any]) -> bool:
                metric, setting = metric_of(c["key"])
                return bool(metric in varying and setting and c["new"] is not None and c["old"] is not None)

            noise = sorted({metric_of(c["key"])[0] for c in keep if noisy(c)})
            if noise:
                keep = [c for c in keep if not noisy(c)]
                notes = [*notes, ", ".join(noise[:4]) + " moves when the delivered code itself runs again (a timing or an "
                                 "unseeded draw), so it is not compared"]
        if cut:
            notes = [*notes, f"{len(cut)} setting(s) the delivered run did not run because the study's time ran out are not "
                             "compared: they have no delivered number"]
        keys = [c["key"] for c in keep]
        dropped = [c["key"] for c in keep if c["new"] is None]
        items = (new_doc.get("derived") if isinstance(new_doc, dict) else None) or {}

        def of_result(key: str) -> dict[str, Any]:
            rec = items.get(metric_of(key)[0] or "") if isinstance(items, dict) else None
            return rec if isinstance(rec, dict) else {}

        by_function = {str(r["by"]): r.get("status") for r in (items.values() if isinstance(items, dict) else ())
                       if isinstance(r, dict) and r.get("by")}

        def broke(rec: dict[str, Any]) -> bool:
            # a result worked out from another names the function that gave that one as its cause
            said = by_function.get(str(rec.get("cause") or "")) if rec.get("status") == "blocked" else rec.get("status")
            return said in _BROKE

        # A number the repaired code gives no longer because its result stopped with an error, or came back in a form FI's
        # analysis refuses (a pair where one number is read), is a fault of the repair: it is no evidence that the number
        # moves. One the repair says does not exist is an answer, and counts; a reader's claim needs the number itself.
        lost = dropped if disputed is not None else [k for k in dropped if broke(of_result(k))]
        if lost:
            said = [f"{metric_of(k)[0]}: {str(of_result(k).get('why') or of_result(k).get('status'))[:200]}"
                    for k in {metric_of(k)[0]: k for k in reversed(lost)}.values() if of_result(k).get("status") not in (None, "ok")][:4]
            return Verdict("could_not", "the repaired study gave no number for " + ", ".join(lost[:4])
                           + ("; its own record says " + "; ".join(said) if said else ""), keys=keys, notes=notes,
                           mode=mode, seconds=secs, source=source, files=files, crashed=True)
        if disputed is not None and not keep:
            # every delivered number of a disputed quantity must have been compared, key by key: one left out (a setting
            # of it in a result file the repaired run did not write, or one it no longer gives) leaves the answer open
            left = [k for q in disputed for k in delivered if _names(k, q) and not (k in base and k in new)]
            none = [q for q in disputed if not any(_names(k, q) for k in delivered)]
            if left or none or not disputed:
                return Verdict("could_not", "the rerun did not compare every delivered number of "
                               + (", ".join(disputed) or "the disputed quantity") + (": " + ", ".join(left[:4]) if left else
                                                                                       " (none holds it)"),
                               notes=notes, mode=mode, seconds=secs, source=source, files=files)
        if keep and unwritten:
            # a file the changed code writes and the repaired run did not: its delivered numbers are in the finding's reach
            gone = [{"key": k, "old": v, "new": None} for k, v in delivered.items() if any(k.startswith(f"file:{n}") for n in unwritten)]
            keep = [*keep, *gone]
            keys = [c["key"] for c in keep]
        loose = [k for k in keys if metric_of(k)[0] is None]
        metrics = sorted({m for m in (metric_of(k)[0] for k in keys) if m})
        if loose and not metrics:
            # only numbers FI cannot say which result they belong to: not shipped as "unchanged", and not left out as a
            # guess; the gate places the fault the way it does when no rerun could be made
            return Verdict("could_not", "the repair changes numbers FI cannot attribute to a result: " + ", ".join(loose[:4]),
                           keys=keys, notes=notes, mode=mode, seconds=secs, source=source, files=files)
        if loose:  # they add to what the attributed numbers say, never replace it (the gate places them as well)
            notes = [*notes, "numbers FI cannot attribute to a result also differ: " + ", ".join(loose[:4])]
        left_alone = sorted(n for n in unwritten if any(k.startswith(f"file:{n}") for k in delivered))
        if not keep and left_alone:
            # "nothing moved" says something only about the numbers that were compared: a delivered result file the repaired
            # run did not write was not, so it is never shipped as "unchanged" (a "changed" answer stays one: it already moved)
            return Verdict("could_not", "the rerun did not write " + ", ".join(left_alone[:4])
                           + ", so the numbers delivered in it were not compared", notes=notes, mode=mode, seconds=secs,
                           source=source, files=files, unwritten=sorted(unwritten), carried=sorted(carried))
        if sample:
            notes = [*notes, f"only {sample} of the settings were run again (a sample spread over the plan); the numbers of the "
                             "others are the delivered run's"]
        return Verdict("changed" if keep else "unchanged", "", metrics=metrics, keys=keys, notes=notes, mode=mode, seconds=secs,
                       source=source, files=files, unplaced=loose, unwritten=sorted(unwritten), carried=sorted(carried), redrawn=bool(redrawn),
                       sampled=sample if keep else 0)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if work.exists():
            _LOG.warning("the folder of a rerun could not be removed (%s)", work)
