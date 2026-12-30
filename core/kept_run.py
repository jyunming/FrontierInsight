"""A finished run stands until a later run of the same design gives results.

A run that finished can be sent back: its results did not match what ran, a value lay beyond its bound, a figure was
drawn over itself, the improve loop kept a changed version, the review asked for the experiment again. What follows can
end with nothing: the study's time runs out, the trials fail, the repair gives up. The finished run used to be gone by
then, its code, trials and figures written over.

So every run that finished with results is copied, as one consistent whole, to ``.fi/improve/kept_run/`` (beside the
improve loop's own copies, reached the same way: :func:`core.improve.own_dir`): the code, the trials and their ledger,
``data/results``, the figures, FI's records of that run (:data:`FILES`, :data:`FOLDERS`) and the state the run step ended
with. When what follows ends without results (:meth:`KeptRunMixin._stand_on_the_finished_run`, the one place that decides
it, at the end of the repair step), all of it is put back and the study goes on with it. What was found wrong with the run
was already left out of it and written down before it was copied (``needs/RESULT_CHECK.json``,
:meth:`core.result_checks.ResultChecksMixin._leave_out_results`), exactly as when the repairs run out.

"The same design" is the same protocol and the same words around it (and the same stage of a quest that explores, then
confirms): a redesign can keep the frozen protocol and still ask for another method, and a run of another design is never
put back. A run whose numbers may not be written up at all is never copied (all zero, or with a numeric warning that stops
a study). A repaired run with results always takes the place of the run it repairs, also when FI's time limit cut some of
its trials: something was wrong with the other one. Only the improve loop's changed version, cut short, does not take the
place of the whole run it started from, which nothing was wrong with.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import stat
import time
from pathlib import Path
from typing import Any

from . import improve as _improve
from . import run_facts as _run_facts

NAME = "kept_run"
STATE = "state.json"
#: The folders a run writes, or is made of; put back whole (a file the later run added goes).
FOLDERS = ("code", "raw", "figures", "data/results", "results", ".fi/figure_records", ".fi/trials", ".fi/checks",
           ".fi/second_impl", ".fi/optimisation")
#: FI's records of one version of the code and of its run. One that was not there when the run finished is removed when the
#: run is put back: it is the later version's.
FILES = (
    "results.json", ".fi/better_case_test.json",
    *(f"needs/{n}.json" for n in (
        "RUN_MANIFEST_CHECK", "ORACLE_CHECK", "PROTOCOL_CHECK", "ENVIRONMENT", "HIDDEN_CHECK", "REFINEMENT_CHECK",
        "RESULT_CHECK", "TYPED_RESULTS_CHECK", "NOT_A_NUMBER", "NO_DIFFERENCE_OBSERVED", "OPTIMUM_CHECK",
        "NUMERIC_WARNINGS", "FIGURE_DATA_CHECK")),
    *(f".fi/{n}" for n in (
        "last_run_stdout.txt", "run_facts.json", "trial_checks.json", "result_copies.json", "edge_everywhere.json",
        "analysis_answers.json", "worked_out.json", "declared_results.json", "typed_results.json",
        "code_review.json", "gate_receipt.json", "equation_tests.json", "function_steps.json", "second_impl.json",
        "static_checks.json", "small_run.json", "pilot_check.json", "finished_files.json", "code_built_from.json",
        "code_layout.json", "code_project.json", "pipeline_gate.json",
        # the records of a stop: none is there for a run that finished, so a later run's is taken away with it
        "cannot_repair.json", "run_manifest_stop.json", "numeric_stop.json")),
)
#: Never copied or put back: the history of ``code/`` goes on, and says that the version was put back.
_CODE_OWN = frozenset({".git", "CHANGELOG.md"})
#: The most a kept run may take on disk, and how many times that must be free.
MAX_BYTES = 1024 ** 3
_FREE_TIMES = 3


def _folder_files(root: Path, rel: str) -> list[Path]:
    """The files of a run's folder, never through a link; for ``code/`` without its history."""
    files, _links = _improve._walk(root / rel, skip=_CODE_OWN if rel == "code" else frozenset())
    return files


def _same_raw(root: Path) -> bool:
    """Whether ``data/results/raw`` is FI's copy of ``raw/`` (:meth:`_save_run_data`): then one copy is enough."""
    first, second = (root / "raw" / "trials.json", root / "data" / "results" / "raw" / "trials.json")
    try:
        return (first.stat().st_size == second.stat().st_size and first.read_bytes() == second.read_bytes()
                and {p.relative_to(root / "raw") for p in _folder_files(root, "raw")}
                == {p.relative_to(root / "data/results/raw") for p in _folder_files(root, "data/results/raw")})
    except OSError:
        return False


def save(quest_root: Path, state: dict[str, Any], *, fi_real: Path | None = None) -> str:
    """Copy the run as it is on disk, with ``state`` (what :func:`load` gives back). ``""``, or why it was not copied (the
    copy of an earlier run then stays). ``state.json`` is written last and the copy takes its place whole, so a copy cut
    short is never put back."""
    root = Path(quest_root)
    text = json.dumps(state, default=str)
    shared = _same_raw(root)
    files = [p for rel in FOLDERS for p in _folder_files(root, rel)
             if not (shared and rel == "data/results" and p.is_relative_to(root / "data" / "results" / "raw"))]
    files += [root / rel for rel in FILES if (root / rel).is_file() and not _improve._is_link(root / rel)]
    size = sum(p.stat().st_size for p in files)
    if size > MAX_BYTES:
        return f"its files take {size / 1024 ** 3:.1f} GB"
    if shutil.disk_usage(root).free < _FREE_TIMES * size:
        return "the disk has too little room"
    new = _improve.own_dir(root, NAME + ".new", fi_real=fi_real)
    old = _improve.own_dir(root, NAME, fi_real=fi_real)
    if new is None or old is None:
        return "its folder is reached through a link"
    (new / STATE).unlink(missing_ok=True)  # first: a copy half cleared is no whole copy
    _improve.clear_own_dir(root, NAME + ".new", fi_real=fi_real)
    for p in files:
        target = new / "files" / p.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    new.mkdir(parents=True, exist_ok=True)
    (new / "copy.json").write_text(json.dumps({"raw_twice": shared}), encoding="utf-8")
    (new / STATE).write_text(text, encoding="utf-8")
    _improve.clear_own_dir(root, NAME, fi_real=fi_real)
    new.rename(old)
    return ""


def _whole_copy(quest_root: Path, fi_real: Path | None) -> tuple[Path, dict[str, Any]] | None:
    """The copy's folder and what :func:`save` was given. A new copy that is whole but did not get its place (the process
    was stopped just then, or a file of the old one was open) is the later run's, so it is the one read."""
    for name in (NAME + ".new", NAME):
        folder = _improve.own_dir(Path(quest_root), name, clear_links=False, fi_real=fi_real)
        if folder is None:
            continue
        try:
            kept = json.loads((folder / STATE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(kept, dict) and isinstance(kept.get("patch"), dict):
            return folder, kept
    return None


def load(quest_root: Path, *, fi_real: Path | None = None) -> dict[str, Any] | None:
    """What :func:`save` was given, or ``None`` when no whole copy is there."""
    found = _whole_copy(quest_root, fi_real)
    return found[1] if found else None


def _writable(path: Path) -> None:
    """A file the run marked read-only can be written over (Windows refuses it otherwise)."""
    if path.exists():
        path.chmod(path.stat().st_mode | stat.S_IWRITE)


def _raw_elsewhere_back(root: Path, raw_root: Path) -> None:
    """The raw files of the run put back, where ``execution.raw_dir`` keeps them outside :data:`FOLDERS`: each seed's folder as
    ``data/results/raw`` holds it, FI's copy of them. Without that copy (they were too large for one) the folder is left: its
    own record names the simulation that wrote it, and FI never reads another version's (:func:`core.split_run.stale_reason`).
    Only the folders of the seeds are touched, those FI clears itself before a run."""
    if any(raw_root.resolve().is_relative_to((root / rel).resolve()) for rel in FOLDERS):
        return

    def of_seeds(folder: Path) -> dict[str, Path]:
        return {p.name: p for p in folder.glob("seed*") if p.name[4:].isdecimal() and p.is_dir()}

    seeds = of_seeds(root / "data" / "results" / "raw")
    if seeds:
        for later in of_seeds(raw_root).values():
            shutil.rmtree(later, ignore_errors=True)
    for name, copy in seeds.items():
        shutil.copytree(copy, raw_root / name, dirs_exist_ok=True)


def put_back(quest_root: Path, *, raw_root: Path | None = None, fi_real: Path | None = None) -> None:
    """The copy's files back in their places: every folder of a run as it was (a file added since is removed), every record
    of :data:`FILES` as it was (one that was not there is removed), and the raw files where the study keeps them (``raw_root``).
    The history of ``code/`` is left to go on."""
    root = Path(quest_root)
    found = _whole_copy(root, fi_real)
    if found is None:
        raise OSError("no whole copy of the kept run is there")
    folder = found[0]
    held = folder / "files"
    for rel in FOLDERS:
        base = root / rel
        if _improve._is_link(base):
            raise OSError(f"{rel} is a link")
        kept = {p.relative_to(held).as_posix() for p in _folder_files(held, rel)}
        for p in _folder_files(root, rel):
            if p.relative_to(root).as_posix() not in kept:
                _writable(p)
                p.unlink(missing_ok=True)
        for name in sorted(kept):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            _writable(root / name)
            shutil.copy2(held / name, root / name)
    for rel in FILES:
        if (held / rel).is_file():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(held / rel, root / rel)
        else:
            (root / rel).unlink(missing_ok=True)
    try:
        twice = json.loads((folder / "copy.json").read_text(encoding="utf-8")).get("raw_twice")
    except (OSError, ValueError, AttributeError):
        twice = False
    if twice:
        shutil.copytree(root / "raw", root / "data" / "results" / "raw", dirs_exist_ok=True)
    if raw_root is not None:
        _raw_elsewhere_back(root, Path(raw_root))
    _improve.forget_bytecode(root)


def cut_by_time(quest_root: Path) -> int:
    """How many trials of the run on disk the study's time limit cut off (its ledger, ``raw/ledger.jsonl``)."""
    from . import disclosure as _disclosure

    counted = _disclosure._setting_counts(Path(quest_root))
    return int(counted[3]) if counted else 0


class KeptRunMixin:
    """The engine's side of a kept run (see the module)."""

    def _run_identity(self, state: Any) -> str:
        """What makes two runs runs of the same design: the protocol they are held to (the frozen one once it is frozen, which
        a redesign does not change by itself), the rest of the design (its method, its words), and the stage of a quest that
        explores and then confirms."""
        from . import phased as _phased

        config = self.config  # type: ignore[attr-defined]
        stage = _phased.stage(self.quest_root) if _phased.enabled(config) else ""  # type: ignore[attr-defined]
        design = state.get("design")
        rest = {k: v for k, v in design.items() if k != "protocol"} if isinstance(design, dict) else {}
        held_to = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        return hashlib.sha256(json.dumps([stage, held_to, rest], sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def _kept_run(self, state: Any) -> dict[str, Any] | None:
        """The finished run of this design FI kept, if there is one."""
        kept = load(self.quest_root, fi_real=getattr(self, "_fi_real", None))  # type: ignore[attr-defined]
        try:
            return kept if kept and kept.get("identity") == self._run_identity(state) else None
        except Exception:  # noqa: BLE001 -- a protocol that cannot be read names no design
            return None

    def _may_not_stand(self, after: Any) -> str:
        """Why a run's results are not ones a study can stand on when another finished run is there, or ``""``: every number
        is 0, or its numerics warned in a way that stops a study (``engine.numeric_warnings: block``)."""
        from . import engine_base as _base
        from . import numeric_warnings as _numeric

        # A repair that gave up on a run that has results (a value beyond its bound) leaves it its results.
        if self._run_has_no_result({**after, "exec_give_up_reason": ""}):  # type: ignore[attr-defined]
            return "it gave no results"
        if self.config.engine.degenerate_run_guard and _base._is_degenerate_result(after["result_json"]):  # type: ignore[attr-defined]
            return "every number it gave is 0"
        if any(not _numeric.stands_after_repairs(w) for w in self._numeric_findings(after)):  # type: ignore[attr-defined]
            return "its numerics warned"
        return ""

    def _lost_against(self, kept: dict[str, Any] | None, after: Any) -> str:
        """Why the run in ``after`` does not take the place of the finished run ``kept``, or ``""``. A repaired run that gave
        results does, whatever the time limit cut from it: the run before it was sent back for a fault."""
        why = self._may_not_stand(after)
        if not why and kept is not None and after.get("improve_rerun"):
            cut = cut_by_time(self.quest_root)  # type: ignore[attr-defined]
            if cut > int(kept.get("cut_by_time") or 0):
                why = f"the study's time ran out before {cut} of its trials"
        return why

    async def _keep_finished_run(self, state: Any, patch: dict[str, Any]) -> None:
        """Called at the end of a run step whose run finished with results (``patch``: what the step returns for that run, with
        what a check found wrong already left out): the run is copied, to stand if what follows gives no results."""
        after = {**state, **patch, "exec_give_up_reason": ""}
        try:
            # Off the event loop: the ledger of a large study takes seconds to read.
            if await asyncio.to_thread(self._lost_against, self._kept_run(after), after):
                return
            from . import criteria as _criteria

            rows = [r for r in _criteria.history(self.quest_root) if not r.get("improve")]  # type: ignore[attr-defined]
            why = await asyncio.to_thread(save, self.quest_root, {  # type: ignore[attr-defined]
                "identity": self._run_identity(after), "at": time.time(), "patch": patch,
                "cut_by_time": await asyncio.to_thread(cut_by_time, self.quest_root), "criteria": rows[-1] if rows else None,  # type: ignore[attr-defined]
                "run_record_id": getattr(self, "_last_run_record_id", None),
            }, fi_real=getattr(self, "_fi_real", None))
        except Exception as exc:  # noqa: BLE001 -- the run itself finished; a copy that fails must not end the study
            why = repr(exc)
        if why:
            self._log.warning(  # type: ignore[attr-defined]
                "[execute] this finished run could not be kept aside (%s): if it is repaired and the repaired run gives no "
                "results, its results are lost", why)

    def _repairs_end_here(self, state: Any, why: str, history: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        """No repair of a run that was sent back is coming, and a finished run of this design is kept: the repairs end, and
        that run is put back at the end of the repair step (:meth:`_stand_on_the_finished_run`), with nothing run again.
        ``None`` when none is kept."""
        if self._kept_run(state) is None:
            return None
        out: dict[str, Any] = {"exec_give_up_reason": why}
        if history is not None:
            out["exec_reflect_history"] = history  # the repair's own reason for giving up, kept
        return out

    async def _stand_on_the_finished_run(self, state: Any, patch: dict[str, Any]) -> dict[str, Any]:
        """At the end of the repair step (``patch``: what it decided). When the study would go on from here without results and
        a finished run of the same design is kept, that run is put back, code and results of the same version, and the
        step returns its state: the study goes on with it (``run_put_back``), with what was found wrong with it left out
        and said. Otherwise ``patch`` as it is."""
        out = dict(patch)
        if state.get("run_put_back"):
            out["run_put_back"] = False  # said of an earlier run; this one is judged below
        after = {**state, **out}
        if self._route_after_execute_reflect(after) == "retry":  # type: ignore[attr-defined]  # something is still to run
            return out
        kept = self._kept_run(state)
        if kept is None or not (lost := await asyncio.to_thread(self._lost_against, kept, after)):
            return out
        root = self.quest_root  # type: ignore[attr-defined]
        try:
            await asyncio.to_thread(put_back, root, raw_root=self._raw_root(), fi_real=getattr(self, "_fi_real", None))  # type: ignore[attr-defined]
        except OSError as exc:
            # Some of its files may be back and some not: nothing is written up from a mix of two runs.
            why = f"the last finished run could not be put back ({exc})"
            self._log.warning("[execute_reflect] %s", why)  # type: ignore[attr-defined]
            return {**out, "exec_give_up_reason": why, "result_json": {}, "result_json_replicates": [], "figures": [],
                    "figure_records": {}, "exec_result": {**(after.get("exec_result") or {}), "results_produced": False}}
        said = await self._say_put_back(state, kept, lost, str(after.get("exec_give_up_reason") or ""))
        back = {**out, **kept["patch"], "run_put_back": True, "exec_give_up_reason": "", "exec_patch_pending": False}
        experiment = root / "code" / "experiment.py"
        if state.get("code") and experiment.is_file():
            back["code"] = experiment.read_text(encoding="utf-8")
        after = {**state, **back}
        room = self._time_room_s()  # type: ignore[attr-defined]
        if room is None or room > float((back.get("exec_result") or {}).get("duration_s") or 0.0):
            back.update(await self._figures_after_give_up(after))  # type: ignore[attr-defined]  # a figure that failed, as when a repair gives up
            after = {**state, **back}
        # Values still beyond a declared bound are left out or marked, as when the repairs run out.
        from . import engine_base as _base

        beyond = [v for v in _base._assertion_violations(self._in_force(after), self._walk_memo())  # type: ignore[attr-defined]
                  if not self._removed_by_fi(v)]  # type: ignore[attr-defined]
        back.update(self._bounds_after_repairs(after, beyond))  # type: ignore[attr-defined]
        self._progress(f"[execute] {said}")  # type: ignore[attr-defined]
        return back

    async def _say_put_back(self, state: Any, kept: dict[str, Any], lost: str, why: str) -> str:
        """Write down that the finished run stands again: run.log, the history of ``code/``, FI's list of runs, the checks of
        correctness (whose last row is the run the results are from) and the improve loop's record."""
        from . import attempt_records as _attempts
        from . import changelog as _changelog
        from . import code_project as _code_project
        from . import criteria as _criteria
        from . import phased as _phased

        root = self.quest_root  # type: ignore[attr-defined]
        found = str(_read_json(root / "needs" / "RESULT_CHECK.json").get("note") or "")
        said = f"the run after the last finished run does not stand ({lost}), so the study goes on with the finished one"
        self._log.warning(  # type: ignore[attr-defined]
            "[execute_reflect] %s%s: that run's code, trials, results and figures are back%s", said, f" ({why[:300]})" if why else "",
            f"; what was found wrong with it is left out of the results and said: {found}" if found else "")
        await asyncio.to_thread(
            _code_project.record_change, root, f"the version the last finished run used is back: the run after it does not "
            f"stand ({lost})", category="changed", results=_changelog.put_back("the version the last finished run used"),
            undo_pending="undone: this version's run does not stand, so the version of the last finished run was put back",
            log=self._log)  # type: ignore[attr-defined]
        run_id = kept.get("run_record_id")
        if run_id:
            self._last_run_record_id = run_id
            self._record(_attempts.ATTEMPTS, lambda: {"kind": "run_put_back", "run_record_id": run_id, "why": (why or lost)[:300]})  # type: ignore[attr-defined]
        row = kept.get("criteria")
        if isinstance(row, dict):
            _criteria.record(root, run=str(row.get("run") or ""), code_commit=row.get("code_commit"),
                             results=list(row.get("criteria") or []), protocol_version=row.get("protocol_version"),
                             protocol_sha256=row.get("protocol_sha256"), attempt=row.get("attempt"),
                             result_digest=row.get("result_digest"))
        if state.get("improve_rerun"):
            record = _improve.load(root)
            record.update(fell_back=record.get("fell_back") or record.get("kept_from") or f"round {record.get('best_round')}",
                          best_round=0)
            self._improve_save(record)  # type: ignore[attr-defined]
        hidden = root / "needs" / "HIDDEN_CHECK.json"
        if hidden.is_file() and (written := self._hidden_check_written()):  # type: ignore[attr-defined]
            # The trace names the record that is there (its last ``hidden_check`` event): this one was written before.
            sha = hashlib.sha256(hidden.read_bytes()).hexdigest()
            before = next((e for e in reversed(written) if e.get("sha256") == sha), None)
            if before is not None and written[-1].get("sha256") != sha:
                self._audit("hidden_check", sha256=sha, status=before.get("status"),  # type: ignore[attr-defined]
                            code_sha256=before.get("code_sha256"), checks_key=before.get("checks_key"))
        if _phased.enabled(self.config):  # type: ignore[attr-defined]
            _phased.note_confirm_result(root, kept["patch"].get("result_json"))
        self._primary_figure_record = None  # read again from the record that is back
        # What the later version typed into its code is not this version's: read again from the record that is back.
        self._typed_result_keys = None
        self._typed_checked_sha = None
        return said


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


# ---- how long what follows a repair takes in this study (``.fi/run_facts.json`` ``after_a_repair``) ------------------

REPAIR = "repair_s"          # the repair step, from its start to the changed code on disk
CODE_CALLS = "code_calls_s"  # the last calls of the model that writes code, until a repair was made
CHECKS = "checks_s"          # FI's checks of new code before it runs, another model's reading of it included
AFTER_RUN = "after_run_s"    # FI's checks after the run (the finer numerical settings, the hidden check)


def times(quest_root: Path) -> dict[str, Any]:
    known = _run_facts.read(quest_root).get("after_a_repair")
    return dict(known) if isinstance(known, dict) else {}


def note_time(quest_root: Path, what: str, seconds: float) -> None:
    """Keep the last measured time of one of the steps above."""
    known = times(quest_root)
    if what == CODE_CALLS:
        known[what] = [*(known.get(what) or []), round(float(seconds), 1)][-9:]
    else:
        known[what] = round(float(seconds), 1)
    _run_facts._write(quest_root, after_a_repair=known)


def _seconds(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0.0


def round_s(quest_root: Path, agent_cycle_s: float = 0.0) -> float:
    """What a repair takes before the code runs again, in this study's own times: the repair and FI's checks of the repaired
    code. ``agent_cycle_s``: a coding agent's own record of a repair round (:func:`core.agent_build.repair_cycle_s`), which
    then stands for the repair. Before the first repair, the middle one of the code-writing calls stands for it. What was
    never measured counts as nothing."""
    known = times(quest_root)
    repair = agent_cycle_s or _seconds(known.get(REPAIR))
    if not repair and (calls := sorted(_seconds(c) for c in known.get(CODE_CALLS) or [])):
        repair = calls[len(calls) // 2]
    return repair + _seconds(known.get(CHECKS))


def after_run_s(quest_root: Path) -> float:
    return _seconds(times(quest_root).get(AFTER_RUN))
