"""What FI measured about how the run went, kept in one record: ``.fi/run_facts.json``.

Two facts the paper states about the run were wrong when they were read from the wrong place:

* **How long the experiment ran.** ``state["exec_result"]["duration_s"]`` is the time of the LAST execution, and the last
  execution is often only the analysis run again on the trials FI already stored (2.3 s for an experiment that took 223 s).
  The time that counts is the wall time of the run that produced the stored trials. :func:`record_trials` keeps it
  where the trials are run (``core/trial_runner.py``), and an analysis run again on stored trials does not touch it.
  The sum of the per-trial times in the ledger is kept beside it as a cross-check; it is smaller than the wall time (every
  setting runs in its own process) and is not what the paper is checked against. In a quest run in two stages
  (``core/phased.py``) the record says which stage the run belongs to, and keeps the other stage's time beside it, so the
  paper can say which run its time is: the stored trials, whose results are reported, are the last run's.
* **Which seed the code used.** FI gives each trial a seed derived from the study's base seed, but a simulation that never
  passes the ``seed`` its ``run_trial`` is given to a random generator (it builds its generators from a number typed into
  the code, it only copies the seed into its result, it overwrites it, or it draws from a generator made without a seed or
  when the module is loaded) is not run with that seed. :func:`seed_verdict` reads the code (never runs it) and says
  ``reaches`` / ``does_not_reach`` / ``unknown``, with the seeds written into the code that drive the trials (not every
  seed in the code: a self-check's own seed is not the run's). It reuses FI's existing seed checks: a generator built
  without a seed (``engine.unseeded_rng_calls``, minus the ``rng or default_rng()`` fallback of
  ``code_layout.fallback_rng_lines``) and one made when a module is loaded (``code_layout.module_level_randomness``), each
  only where the trial's code can reach it. The paper's statement of the seed is held to it (``core/stat_claims.py``), and
  the seed sentence of FI's run paragraph in the paper is written from it (``core/paper_facts.py``).

Nothing here asks a model.
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PATH = Path(".fi") / "run_facts.json"

#: Calls that build or seed a random generator whatever they are called on; their first argument is a seed.
_SEEDERS = frozenset({"default_rng", "RandomState", "manual_seed", "manual_seed_all", "PRNGKey", "SeedSequence",
                      "PCG64", "PCG64DXSM", "Philox", "MT19937", "SFC64", "set_seed", "seed_everything"})
#: Names that seed a generator only when called on a random module or generator (``np.random.seed``, ``random.seed``,
#: ``random.Random``, ``jax.random.split``), not on anything else (``str.split``, ``re.split``).
_RANDOM_ONLY_SEEDERS = frozenset({"seed", "Random", "Generator", "split", "fold_in", "key"})
_RANDOM_RECEIVER = re.compile(r"(?:^|\.)(?:random|jrandom|jr|rng|torch|cuda|tf)$", re.I)


def _receiver(call: ast.Call) -> str:
    """The dotted name ``call`` is made on (``np.random`` for ``np.random.seed(...)``), ``""`` for a plain name."""
    f = call.func
    if not isinstance(f, ast.Attribute):
        return ""
    try:
        return ast.unparse(f.value)
    except Exception:  # noqa: BLE001
        return "?"


def _is_seeder(call: ast.Call) -> bool:
    """``call`` builds or seeds a random generator: a constructor of one, or a seed call on a random module."""
    name = _call_name(call)
    if name in _SEEDERS:
        return True
    if name in _RANDOM_ONLY_SEEDERS:
        receiver = _receiver(call)
        return bool(_RANDOM_RECEIVER.search(receiver)) if receiver else name in ("seed", "Random")
    return False


def _without_zeroed(expr: ast.AST) -> ast.AST:
    """``expr`` with every part multiplied by a literal 0 left out: ``seed * 0 + 5`` carries no seed."""

    class _Zero(ast.NodeTransformer):
        def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.op, ast.Mult) and any(isinstance(s, ast.Constant) and s.value == 0
                                                     for s in (node.left, node.right)):
                return ast.Constant(value=0)
            return node

    import copy

    return _Zero().visit(copy.deepcopy(expr))
_SKIP_PARTS = {"__pycache__", "site-packages", "tests", "test"}
#: A name that holds a seed (``seed``, ``BASE_SEED``, ``random_state``), not one that merely contains the word.
_SEED_NAME = re.compile(r"^(?:(?:base|random|rng|global|master|root)_)?seed$|^random_state$", re.I)
#: The parameter of ``run_trial`` that is the seed, by name; else the third positional one.
_SEED_PARAMS = ("seed", "rng_seed", "random_seed", "trial_seed")
#: Calls that only read or reshape a value: a seed given to them does not reach a generator, and does not leave FI unsure.
_NEUTRAL = frozenset({
    "int", "float", "str", "abs", "hash", "len", "print", "repr", "format", "dict", "list", "tuple", "set", "frozenset",
    "max", "min", "sum", "round", "isinstance", "bool", "range", "sorted", "enumerate", "zip", "divmod", "pow", "bin", "hex",
    "dumps", "info", "debug", "warning", "error", "log", "write", "append", "update", "get", "setdefault", "items", "join",
    "uint32", "uint64", "int64", "int32", "array", "asarray", "from_bytes", "to_bytes", "encode", "hexdigest", "sha256",
    "md5", "blake2b", "mod", "floor", "ceil", "exception", "isfinite", "isnan",
    # string methods (``str(cell).split(str(seed))`` reshapes text, it seeds nothing)
    "split", "rsplit", "strip", "lstrip", "rstrip", "replace", "lower", "upper", "startswith", "endswith", "find",
    "index", "count", "zfill", "partition"})

REACHES, DOES_NOT_REACH, UNKNOWN, NO_ENTRY = "reaches", "does_not_reach", "unknown", "no_entry"
#: FI's seed seeds a generator, and a number typed into the code seeds one the trial also draws from.
PARTLY = "partly"


def read(quest_root: Path | str) -> dict[str, Any]:
    """The record, or ``{}`` when there is none or it cannot be read."""
    try:
        data = json.loads((Path(quest_root) / PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(quest_root: Path | str, **changes: Any) -> None:
    path = Path(quest_root) / PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**read(quest_root), **changes}, indent=1, default=str) + "\n", encoding="utf-8")
    except OSError:
        pass  # a record FI cannot keep leaves the paper without the fact, never stops the quest


def record_source_labels(quest_root: Path | str, labels: dict[str, str]) -> None:
    """Keep, at the time the paper is written, the label the paper's own reference list gives each source file the
    commission supplied (``{commission source file: label}``, :func:`core.known_values.labels` with the paper's
    audience): the Run paragraph names a published value's source by it (``core/paper_facts.py``). A label the plan
    wrote is never taken for it: the plan numbered its sources before the paper's list existed."""
    _write(quest_root, source_labels={str(k): str(v) for k, v in (labels or {}).items()})


def source_labels(quest_root: Path | str) -> dict[str, str]:
    """The labels :func:`record_source_labels` kept, or ``{}`` (a quest written by an older FI: no label is printed)."""
    labels = read(quest_root).get("source_labels")
    return {str(k): str(v) for k, v in labels.items()} if isinstance(labels, dict) else {}


def record_plan_sources(quest_root: Path | str, numbers: dict[str, str]) -> None:
    """Keep, at the time the paper is written, the paper's label for each source the plan lists (``{plan label: the
    paper's label, or "" when the References do not list it}``, ``core.citation_support.plan_source_numbers``): the plan
    numbered its sources before the paper's list existed, so a text FI takes from the plan into the paper has its source
    numbers turned by this (``core.paper_facts.plan_text``)."""
    _write(quest_root, plan_sources={str(k): str(v) for k, v in (numbers or {}).items()})


def plan_sources(quest_root: Path | str) -> dict[str, str]:
    """What :func:`record_plan_sources` kept, or ``{}`` (a quest written by an older FI: its plan text is left as it is)."""
    numbers = read(quest_root).get("plan_sources")
    return {str(k): str(v) for k, v in numbers.items()} if isinstance(numbers, dict) else {}


def record_trials(quest_root: Path | str, *, key: str, wall_s: float | None, trials: int, cells: int,
                  trial_sum_s: float | None, stage: str | None = None, at_once: int | None = None,
                  settings_s: float | None = None, per_process: int | None = None) -> None:
    """Keep the wall time of a run of the trials (``wall_s``: seconds from before the first setting to after the last;
    ``None`` when it is not known, as for a cluster job), how many trials and settings it ran, the sum of the per-trial
    times in the ledger, and the stage of a quest run in two stages (``explore`` / ``confirm``; ``None`` otherwise).
    ``key`` is the run's own key (``trial_runner._run_key``). The run of each stage is kept under ``by_stage`` too, so the
    exploring run's time is not lost when the confirming run replaces it as the run whose trials are stored."""
    run = {"key": key, "wall_s": None if wall_s is None else round(float(wall_s), 2), "trials": int(trials),
           "cells": int(cells), "trial_sum_s": None if trial_sum_s is None else round(float(trial_sum_s), 2)}
    if stage:
        run["stage"] = str(stage)
    if at_once and int(at_once) >= 1:
        run["at_once"] = int(at_once)  # the most settings that ran at the same time (absent: FI did not count)
    if isinstance(settings_s, (int, float)) and not isinstance(settings_s, bool) and 0 <= settings_s < float("inf"):
        run["settings_s"] = round(float(settings_s), 2)  # every setting's process, start to end, added up
    if per_process and int(per_process) > 1:
        run["per_process"] = int(per_process)  # settings shared a process (checked to give the same numbers)
    changes: dict[str, Any] = {"trials_run": run}
    if stage:
        by_stage = read(quest_root).get("by_stage")
        changes["by_stage"] = {**(by_stage if isinstance(by_stage, dict) else {}), str(stage): run}
    _write(quest_root, **changes)


def record_evaluations(quest_root: Path | str, *, evaluations: int, evaluations_s: float | None,
                       keep_scan: bool = True) -> None:
    """Keep, in the run record of a search for the best design, how many designs the search evaluated (the coarse scan's
    settings are the record's ``cells`` and ``trials``) and their process times added up (``evaluations_s``; ``None`` when
    none is known). Each evaluation ran in a process of its own, as a setting of the scan does, so a run of the delivered
    ``code/run.py`` (which runs them one after another) needs this much as well (:func:`core.rerun_check.time_allowed`). A
    record that holds only this part (the scan was taken from an earlier search) is kept as it is, with this added.
    ``keep_scan=False``: the search had no coarse scan, so an earlier run's record (of trials that are not this search's) is
    not kept."""
    run = read(quest_root).get("trials_run")
    run = dict(run) if isinstance(run, dict) and keep_scan else {}
    run["evaluations"] = int(evaluations)
    seconds = _seconds(evaluations_s)
    if seconds is not None:
        run["evaluations_s"] = round(seconds, 2)
    else:
        run.pop("evaluations_s", None)
    _write(quest_root, trials_run=run)


def settings_shared(quest_root: Path | str) -> int | None:
    """How many settings shared a process in the run whose trials are stored (only after FI's check showed the same numbers
    both ways), or ``None`` when each had a process of its own."""
    run = read(quest_root).get("trials_run")
    n = run.get("per_process") if isinstance(run, dict) else None
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 1 else None


def record_shared_check(quest_root: Path | str, *, settings: int, alone: int) -> None:
    """Keep what FI checked before settings shared a process: every one of ``settings`` settings gave the same numbers in
    either order, and ``alone`` of them also matched a process of their own."""
    _write(quest_root, shared_check={"settings": int(settings), "alone": int(alone)})


def shared_check(quest_root: Path | str) -> dict[str, int] | None:
    check = read(quest_root).get("shared_check")
    if isinstance(check, dict) and all(isinstance(check.get(k), int) for k in ("settings", "alone")):
        return {"settings": check["settings"], "alone": check["alone"]}
    return None


def run_seconds(quest_root: Path | str, fallback: Any = None) -> float | None:
    """The measured wall time of the run that produced the stored trials, in seconds. With no record of one (a study
    that does not run FI's trials: one script, run once) ``fallback``, the time of the last execution, if it is a number."""
    run = read(quest_root).get("trials_run")
    wall = run.get("wall_s") if isinstance(run, dict) else None
    if isinstance(wall, (int, float)) and not isinstance(wall, bool) and 0 <= wall < float("inf"):
        # The record of a search for the best design holds the coarse scan's wall time; the study is the scan, the search
        # and FI's check of its best design (:func:`search_seconds` leaves the scan out, so it counts once).
        return float(wall) + (search_seconds(quest_root) if "evaluations" in run else 0.0)
    if isinstance(run, dict) and "evaluations" in run and "wall_s" not in run:
        return search_seconds(quest_root) or None  # a search without a coarse scan: the search and its check are the study
    if isinstance(run, dict):
        return None  # FI ran trials and does not know how long they took (a cluster job): the last execution is not it
    if isinstance(fallback, (int, float)) and not isinstance(fallback, bool) and 0 <= fallback < float("inf"):
        return float(fallback)
    return None


def _recorded_seconds(path: Path) -> float:
    """``time.seconds`` of one of FI's own records of the search, less its ``time.scan_seconds`` (0 when it holds none)."""
    try:
        t = (json.loads(path.read_text(encoding="utf-8")) or {}).get("time")
        v = t.get("seconds") if isinstance(t, dict) else None
        scan = t.get("scan_seconds") if isinstance(t, dict) else None
    except (OSError, ValueError, AttributeError):
        return 0.0
    if not (isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < float("inf")):
        return 0.0
    # The search's time includes its coarse scan; when the run record holds the scan (``scan_seconds``), it is not counted twice.
    return max(0.0, float(v) - float(scan)) if isinstance(scan, (int, float)) and not isinstance(scan, bool) and 0 <= scan < float("inf") else float(v)


def search_seconds(quest_root: Path | str) -> float:
    """How long FI's search for the best design and its check at finer settings took, from the two records FI wrote when
    each finished (``results/best_design.json``, ``needs/OPTIMUM_CHECK.json``): the wall time of the search, 0 when there
    was none."""
    root = Path(quest_root)
    return _recorded_seconds(root / "results" / "best_design.json") + _recorded_seconds(root / "needs" / "OPTIMUM_CHECK.json")


def settings_at_once(quest_root: Path | str) -> int | None:
    """The most settings that ran at the same time in the run whose trials are stored, as the runner counted them and kept
    it in the run record (``at_once``). ``None`` when FI did not count: it is then not known whether the settings ran at the
    same time. No other record holds it: the estimate's number is how many FI let run, not how many did."""
    run = read(quest_root).get("trials_run")
    n = run.get("at_once") if isinstance(run, dict) else None
    return n if isinstance(n, int) and not isinstance(n, bool) and n >= 1 else None


def _seconds(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < float("inf") else None


def reader_run(quest_root: Path | str) -> dict[str, Any] | None:
    """What a reader's run of the delivered code takes, when FI's wall time is not all of it: ``{"least", "most",
    "timed", "at_once", "overlap"}``, else ``None`` (the settings ran one at a time, as counted, and there was no search:
    FI's wall time is the run). The delivered ``code/run.py`` runs the settings one after another. ``timed``: how long it
    took when FI ran it once in a clean environment (core/code_project.py::delivered_seconds), ``None`` when FI did not;
    it is the one time that decides a limit. ``least``: the trials' own times added up, a lower bound. ``most``: for a run
    counted as one setting at a time, its wall time; else ``None``: the settings' process times added up while they ran at
    the same time are no upper bound (the run also starts, analyses and draws). The search FI ran counts in every bound.
    ``at_once``: the most settings that ran together, or ``None`` when FI did not count; ``overlap`` is then ``True`` only
    when the trials' own times add up to more than the wall time, which one-at-a-time trials cannot. This is the one place
    the time is worked out; the paper's facts and the run record both read it, and :func:`reader_verdict` judges it."""
    from . import code_project as _code_project

    timed = _code_project.delivered_seconds(Path(quest_root))
    run = read(quest_root).get("trials_run")
    if not isinstance(run, dict):
        # No record of the trials' times (no trials FI ran, or an older record): a timed run of the delivered code still decides
        return None if timed is None else {"least": None, "most": None, "timed": timed, "at_once": None, "overlap": False}
    n = settings_at_once(quest_root)
    least, wall = _seconds(run.get("trial_sum_s")), _seconds(run.get("wall_s"))
    search = search_seconds(quest_root)
    if n == 1:
        if timed is None and (wall is None or not search):
            return None
        one = None if wall is None else wall + search
        return {"least": one, "most": one, "timed": timed, "at_once": 1, "overlap": False}
    overlap = n is not None or (least is not None and wall is not None and least > wall)
    if least is None and timed is None and _seconds(run.get("settings_s")) is None and n is None:
        return None  # nothing of the settings' times is recorded and no count: FI's wall time is all FI knows
    return {"least": None if least is None else least + search, "most": None, "timed": timed, "at_once": n,
            "overlap": overlap}


def reader_verdict(reader: dict[str, Any], limit: float) -> str:
    """When FI timed the delivered code (``timed``), that time decides: ``"within"`` at or under ``limit``, else
    ``"over"``. Otherwise ``"over"`` only when the least a reader's run takes is over ``limit``, ``"within"`` only when
    the most it takes (a run counted as one setting at a time) is at or under it, and else ``"not shown to be within or
    over"``. FI's own wall time decides neither: the settings ran at the same time, or FI does not know that they did not."""
    timed = reader.get("timed")
    if timed is not None:
        return "within" if timed <= limit else "over"
    if reader["least"] is not None and reader["least"] > limit:
        return "over"
    return "within" if reader["most"] is not None and reader["most"] <= limit else "not shown to be within or over"


def reader_clause(reader: dict[str, Any]) -> str:
    """How the settings ran, in words, for the run-time sentence."""
    if reader["at_once"] == 1:
        return "with the settings run one at a time"
    if reader["at_once"] is not None:
        return f"with {reader['at_once']} settings run at the same time"
    if reader["overlap"]:
        return "with an uncounted number of settings run at the same time"
    return "FI did not record whether the settings ran at the same time"


def reader_words(reader: dict[str, Any], plain: Any) -> str:
    """The reader's run time in words (``plain`` writes a number of seconds): the time FI measured for the delivered code,
    else a single time or a least."""
    if reader.get("timed") is not None:
        return f"{plain(reader['timed'])} (FI ran the delivered code once in a clean environment and timed it)"
    if reader["most"] is not None:
        return plain(reader["most"])
    if reader["least"] is not None:
        return f"at least {plain(reader['least'])}"
    return "a time FI did not measure (the trials' own times were not recorded)"


def run_stage(quest_root: Path | str) -> tuple[str | None, dict[str, Any]]:
    """``(the stage of the run whose trials are stored, the other stages' runs)``: ``(None, {})`` outside a quest run in
    two stages."""
    data = read(quest_root)
    run = data.get("trials_run") if isinstance(data.get("trials_run"), dict) else {}
    stage = run.get("stage") if isinstance(run.get("stage"), str) else None
    by_stage = data.get("by_stage") if isinstance(data.get("by_stage"), dict) else {}
    return stage, {k: v for k, v in by_stage.items() if k != stage and isinstance(v, dict)}


# ---- the seed ------------------------------------------------------------------------------------------------------


def _code_files(code_dir: Path) -> list[Path]:
    if not code_dir.is_dir():
        return []
    out = []
    for path in sorted(code_dir.rglob("*.py")):
        parts = path.relative_to(code_dir).parts
        # code/skills/: FI's copy of the selected skills' files (Engine._skill_files_to_code), not the study's code.
        if any(p.startswith(".") or p in _SKIP_PARTS or p.startswith("test_") for p in parts) or parts[:1] == ("skills",):
            continue
        out.append(path)
    return out


def _call_name(node: ast.Call) -> str:
    f = node.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def _int_of(node: ast.AST) -> int | None:
    """``node`` as an int when it is one written as a number (``7``, ``-7``, ``seed * 0 + 5`` once the part multiplied by 0
    is left out), else ``None``."""
    value = _fold(node)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _fold(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _fold(node.operand)
        return None if inner is None else -inner
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mult) and any(isinstance(s, ast.Constant) and s.value == 0
                                                 for s in (node.left, node.right)):
            return 0
        left, right = _fold(node.left), _fold(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
    return None


def _literal_seeds(tree: ast.AST, rel: str) -> list[tuple[str, int]]:
    """``("code/x.py:107", 20261015)`` for each seed written as a number in ``tree``: the first argument of a call that
    seeds a generator (or the first item of a list given to ``SeedSequence``), a third argument of a call to
    ``run_trial`` and a name ``..._SEED = N``."""
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        where = f"{rel}:{line}"
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if _is_seeder(node) and node.args:
                first = node.args[0]
                if isinstance(first, (ast.List, ast.Tuple)) and first.elts:
                    first = first.elts[0]
                if (n := _int_of(first)) is not None:
                    found.append((where, n))
            elif name == "run_trial" and len(node.args) >= 3 and (n := _int_of(node.args[2])) is not None:
                found.append((where, n))
            for kw in node.keywords:
                if kw.arg and _SEED_NAME.match(kw.arg) and (n := _int_of(kw.value)) is not None:
                    found.append((where, n))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and _SEED_NAME.match(target.id) and (n := _int_of(node.value)) is not None:
                    found.append((where, n))
    return found


def _seeder_literals(fn: ast.AST, rel: str) -> list[tuple[str, int]]:
    """The seeds written as numbers in ``fn``'s own body (not in a function it calls): what seeds the generators it makes."""
    found: list[tuple[str, int]] = []
    for node in _own_nodes(fn):
        if isinstance(node, ast.Call):
            if _is_seeder(node) and node.args:
                first = node.args[0]
                if isinstance(first, (ast.List, ast.Tuple)) and first.elts:
                    first = first.elts[0]
                if (n := _int_of(first)) is not None:
                    found.append((f"{rel}:{node.lineno}", n))
            for kw in node.keywords:
                if kw.arg and _SEED_NAME.match(kw.arg) and (n := _int_of(kw.value)) is not None:
                    found.append((f"{rel}:{node.lineno}", n))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and _SEED_NAME.match(target.id) and (n := _int_of(node.value)) is not None:
                    found.append((f"{rel}:{node.lineno}", n))
    return found


def _own_nodes(fn: ast.AST) -> list[ast.AST]:
    """The nodes of ``fn``'s body, not those of a function or class defined inside it (a lambda's are kept)."""
    out: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        out.append(node)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))
    return out


def _reads(node: ast.AST, names: set[str]) -> bool:
    return any(isinstance(n, ast.Name) and n.id in names and isinstance(n.ctx, ast.Load) for n in ast.walk(node))


def _pos(node: ast.AST, end: bool = False) -> tuple[int, int]:
    if end:
        return (getattr(node, "end_lineno", None) or node.lineno, getattr(node, "end_col_offset", None) or 0)
    return (node.lineno, node.col_offset)


@dataclass
class _Module:
    rel: str           # code/x/y.py
    name: str          # x.y
    source: str
    tree: ast.Module
    defs: dict[str, ast.AST] = field(default_factory=dict)       # top-level functions and classes
    bound: dict[str, ast.AST] = field(default_factory=dict)      # top-level name = expression
    imported: dict[str, tuple[str, str]] = field(default_factory=dict)  # name -> (module, attribute or "")


@dataclass
class _Flow:
    """What following a seed through one function found."""

    reaches: bool = False        # the seed is given to a random generator
    unsure: list[str] = field(default_factory=list)  # where it went that FI cannot follow
    used: bool = False           # the seed is read at all
    overwritten: bool = False    # the seed's name was given another value before every use
    chain: list[tuple[str, ast.AST]] = field(default_factory=list)  # (module, function) the seed was passed into
    seeded: list[str] = field(default_factory=list)  # the seeding calls the seed reached (``np.random.seed``, ...)


class _Code:
    """The files of ``code/`` read once (never run)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.code_dir = root / "code"
        self.modules: dict[str, _Module] = {}
        for path in _code_files(self.code_dir):
            try:
                source = path.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(source)
            except (SyntaxError, ValueError, OSError):
                continue
            parts = list(path.relative_to(self.code_dir).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            if not parts:
                continue
            mod = _Module(path.relative_to(root).as_posix(), ".".join(parts), source, tree)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    mod.defs[node.name] = node
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    mod.bound[node.targets[0].id] = node.value
                elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
                    for a in node.names:
                        mod.imported[a.asname or a.name] = (node.module, a.name)
                elif isinstance(node, ast.ImportFrom) and node.level > 0:
                    base = ".".join(parts[:-node.level]) if len(parts) > node.level else ""
                    full = ".".join(p for p in (base, node.module or "") if p)
                    for a in node.names:
                        mod.imported[a.asname or a.name] = (full, a.name)
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        mod.imported[a.asname or a.name.split(".")[0]] = (a.name if a.asname else a.name.split(".")[0], "")
            self.modules[mod.name] = mod

    def module(self, name: str) -> _Module | None:
        """The module of ``code/`` called ``name`` (``pkg.model``, or ``model`` for a file of the package run from code/)."""
        if name in self.modules:
            return self.modules[name]
        tail = [m for key, m in self.modules.items() if key.endswith("." + name)]
        return tail[0] if len(tail) == 1 else None

    def resolve(self, mod: _Module, expr: ast.AST, depth: int = 0) -> tuple[str, Any]:
        """What ``expr`` in ``mod`` names: ``("def", (module, node))`` for a function or class of ``code/``,
        ``("module", module)``, ``("outside", dotted)`` for a name from outside ``code/``, ``("?", "")`` otherwise."""
        if depth > 8:
            return "?", ""
        if isinstance(expr, ast.Name):
            name = expr.id
            if name in mod.defs:
                return "def", (mod, mod.defs[name])
            if name in mod.bound:
                return self.resolve(mod, mod.bound[name], depth + 1)
            if name in mod.imported:
                target, attr = mod.imported[name]
                other = self.module(target)
                if attr:
                    sub = self.module(f"{target}.{attr}")
                    if sub is not None:
                        return "module", sub
                    if other is not None:
                        return self.resolve(other, ast.Name(id=attr, ctx=ast.Load()), depth + 1)
                    return "outside", f"{target}.{attr}"
                return ("module", other) if other is not None else ("outside", target)
            return "?", name
        if isinstance(expr, ast.Attribute):
            kind, value = self.resolve(mod, expr.value, depth + 1)
            if kind == "module":
                return self.resolve(value, ast.Name(id=expr.attr, ctx=ast.Load()), depth + 1)
            if kind == "outside":
                return "outside", f"{value}.{expr.attr}"
            return "?", expr.attr
        return "?", ""


def _params(fn: ast.AST) -> tuple[list[str], list[str]]:
    a = fn.args  # type: ignore[attr-defined]
    return [x.arg for x in [*a.posonlyargs, *a.args]], [x.arg for x in a.kwonlyargs]


def _seed_param(fn: ast.AST) -> str:
    positional, keyword = _params(fn)
    for name in _SEED_PARAMS:
        if name in positional or name in keyword:
            return name
    return positional[2] if len(positional) >= 3 else ""


def _argument_for(fn: ast.AST, call: ast.Call, tainted: set[str], *, skip_self: bool = False) -> list[str]:
    """The parameters of ``fn`` that ``call`` gives a tainted value to (positional, by keyword, or in ``**{...}``)."""
    positional, keyword = _params(fn)
    if skip_self and positional:
        positional = positional[1:]
    out: list[str] = []
    for i, arg in enumerate(call.args):
        if isinstance(arg, ast.Starred):
            if _reads(arg, tainted):
                out.append("*")
            continue
        if _reads(arg, tainted):
            if i < len(positional):
                out.append(positional[i])
            elif getattr(fn, "args", None) is not None and fn.args.vararg:
                out.append(fn.args.vararg.arg)  # ``def rng_of(*key)``: the seed is one of ``key``
    for kw in call.keywords:
        if kw.arg is None:
            if isinstance(kw.value, ast.Dict):
                for k, v in zip(kw.value.keys, kw.value.values):
                    if isinstance(k, ast.Constant) and isinstance(k.value, str) and _reads(v, tainted):
                        out.append(k.value)
            elif _reads(kw.value, tainted):
                out.append("*")
        elif _reads(kw.value, tainted) and (kw.arg in positional or kw.arg in keyword):
            out.append(kw.arg)
        elif _reads(kw.value, tainted):
            out.append("*")
    return out


class _Follower:
    """Follows the seed FI gives ``run_trial`` through the code, statement by statement in the order they are written
    (branches and loops are read as if every line ran once: a reading, not an execution)."""

    def __init__(self, code: _Code) -> None:
        self.code = code
        self.seen: dict[tuple[str, int, str], _Flow] = {}

    def follow(self, mod: _Module, fn: ast.AST, param: str, depth: int = 0) -> _Flow:
        key = (mod.name, getattr(fn, "lineno", 0), param)
        if key in self.seen:
            return self.seen[key]
        flow = _Flow(chain=[(mod.name, fn)])
        self.seen[key] = flow
        if depth > 6 or not param or param == "*":
            flow.unsure.append(f"{mod.rel}:{getattr(fn, 'lineno', 0)}")
            return flow
        tainted = {param}
        events: list[tuple[tuple[int, int], int, ast.AST]] = []
        for node in _own_nodes(fn):
            if isinstance(node, ast.Call):
                events.append((_pos(node), 0, node))
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
                events.append((_pos(node, end=True), 1, node))
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
                events.append((_pos(node), 1, node))
            elif isinstance(node, ast.Delete):
                events.append((_pos(node), 1, node))
        events.sort(key=lambda e: (e[0], e[1]))
        ever_read = any(isinstance(n, ast.Name) and n.id == param and isinstance(n.ctx, ast.Load) for n in _own_nodes(fn))
        flow.used = ever_read
        for _p, kind, node in events:
            if not tainted:
                break
            if kind == 0:
                assert isinstance(node, ast.Call)
                if any(_reads(a, tainted) for a in [*node.args, *(k.value for k in node.keywords)]):
                    self._call(mod, node, tainted, flow, depth, fn)
            else:
                self._assign(node, tainted, flow)
        if ever_read and not flow.reaches and not flow.unsure and param not in tainted:
            # The seed's name was given another value (or deleted) before anything that could use it read it.
            flow.overwritten = True
        return flow

    def _assign(self, node: ast.AST, tainted: set[str], flow: _Flow) -> None:
        if isinstance(node, ast.Delete):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    tainted.discard(t.id)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            if _reads(node.iter, tainted):
                tainted.update(n.id for n in ast.walk(node.target) if isinstance(n, ast.Name))
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            return
        value = getattr(node, "value", None)
        if isinstance(node, ast.AugAssign):
            return  # x += seed keeps x tainted if it was; a seed added to a tainted name is still the seed
        targets: list[ast.AST] = (node.targets if isinstance(node, ast.Assign)
                                  else [node.target])  # type: ignore[attr-defined]
        carries = value is not None and _reads(value, tainted)
        for target in targets:
            for n in ast.walk(target):
                if isinstance(n, ast.Name):
                    (tainted.add if carries else tainted.discard)(n.id)
                elif isinstance(n, ast.Attribute) and carries and isinstance(target, ast.Attribute):
                    # Kept on an object (``self.seed = seed``): FI does not follow attributes.
                    flow.unsure.append(f"{ast.unparse(target)} (line {node.lineno})")

    def _picked_from(self, mod: _Module, fn: ast.AST, func: ast.AST) -> list[ast.AST]:
        """The entries ``func`` picks one of: ``runs[kind]`` or ``runs.get(kind)`` where ``runs`` is a dict written out in
        ``fn`` or in the module (or on the spot). Empty when it is no such pick, or the dict is not written out once."""
        if isinstance(func, ast.Subscript):
            table: ast.AST | None = func.value
        elif isinstance(func, ast.Call) and isinstance(func.func, ast.Attribute) and func.func.attr == "get":
            table = func.func.value
        else:
            return []
        if isinstance(table, ast.Name):
            written = [n.value for n in _own_nodes(fn) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == table.id for t in n.targets)]
            table = written[0] if len(written) == 1 else None if written else mod.bound.get(table.id)
        return [v for v in table.values] if isinstance(table, ast.Dict) and None not in table.keys else []

    def _call(self, mod: _Module, call: ast.Call, tainted: set[str], flow: _Flow, depth: int, fn: ast.AST) -> None:
        name = _call_name(call)
        if _is_seeder(call):
            # The seed reaches the generator only through what is not multiplied away (``seed * 0 + 5`` seeds it with 5).
            if any(_reads(_without_zeroed(a), tainted) for a in [*call.args, *(k.value for k in call.keywords)]):
                flow.reaches = True
                flow.seeded.append(_receiver(call) + "." + name if _receiver(call) else name)
            return
        if name == "partial" and call.args:
            kind, target = self.code.resolve(mod, call.args[0])
            if kind == "def":
                rest = ast.Call(func=call.args[0], args=call.args[1:], keywords=call.keywords)
                self._into(target, rest, tainted, flow, depth)
                return
        kind, target = self.code.resolve(mod, call.func)
        if kind == "def":
            self._into(target, call, tainted, flow, depth)
            return
        picked = self._picked_from(mod, fn, call.func)
        for entry in picked:  # the trial's function is picked by a setting: the seed is followed into each of them
            kind, target = self.code.resolve(mod, entry)
            if kind == "def":
                self._into(target, call, tainted, flow, depth)
            else:
                flow.unsure.append(f"{ast.unparse(entry)} (line {call.lineno})")
        if picked or name in _NEUTRAL or (kind == "?" and name == "format"):
            return
        flow.unsure.append(f"{ast.unparse(call.func)} (line {call.lineno})")

    def _into(self, target: tuple[_Module, ast.AST], call: ast.Call, tainted: set[str], flow: _Flow, depth: int) -> None:
        tmod, tnode = target
        if isinstance(tnode, ast.ClassDef):
            init = next((n for n in tnode.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and n.name == "__init__"), None)
            if init is None:
                flow.unsure.append(f"{tmod.rel}:{tnode.lineno}")
                return
            params = _argument_for(init, call, tainted, skip_self=True)
            fn: ast.AST = init
        else:
            params = _argument_for(tnode, call, tainted)
            fn = tnode
        for p in params or ["*"]:
            inner = self.follow(tmod, fn, p, depth + 1)
            flow.reaches = flow.reaches or inner.reaches
            flow.unsure += inner.unsure
            flow.seeded += [s for s in inner.seeded if s not in flow.seeded]
            # The seed was handed on: the function it went to is where the trial's generators are made, whether it uses
            # the seed or not (a wrapper's run_trial that hands it to the model's, which ignores it).
            flow.chain += [c for c in inner.chain if c not in flow.chain]


def _reachable(code: _Code, mod: _Module, fn: ast.AST) -> list[tuple[_Module, ast.AST]]:
    """Every function and class of ``code/`` that ``fn`` calls or names, directly or through others (read, not run)."""
    out: list[tuple[_Module, ast.AST]] = []
    seen: set[tuple[str, int]] = set()
    todo = [(mod, fn)]
    while todo:
        m, f = todo.pop()
        key = (m.name, getattr(f, "lineno", 0))
        if key in seen:
            continue
        seen.add(key)
        out.append((m, f))
        for node in _own_nodes(f) if not isinstance(f, ast.ClassDef) else list(ast.walk(f)):
            if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(getattr(node, "ctx", None), ast.Load):
                kind, target = code.resolve(m, node)
                if kind == "def":
                    todo.append(target)
    return out


def _entry(code: _Code) -> tuple[_Module, ast.AST] | str:
    """``run_trial`` as FI calls it (``code/simulate.py``'s, followed through an import or a name bound to it), or why
    there is none to read: ``"no_entry"`` (no simulate.py, or no run_trial in it), ``"outside"`` (imported from outside
    ``code/``)."""
    simulate = code.modules.get("simulate")
    if simulate is None:
        return "no_entry"
    if "run_trial" not in simulate.defs and "run_trial" not in simulate.bound and "run_trial" not in simulate.imported:
        return "no_entry"
    kind, target = code.resolve(simulate, ast.Name(id="run_trial", ctx=ast.Load()))
    if kind == "def" and isinstance(target[1], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return target
    if isinstance(simulate.bound.get("run_trial"), ast.Lambda):
        return simulate, simulate.bound["run_trial"]
    return "outside"


def _unseeded_where(code: _Code, reach: list[tuple[_Module, ast.AST]]) -> list[str]:
    """``code/x.py:52 (np.random.default_rng())`` for each generator the trial's code builds without a seed, outside the
    ``rng or default_rng()`` fallback (FI's existing checks, ``engine.unseeded_rng_calls`` and
    ``code_layout.fallback_rng_lines``)."""
    from .code_layout import fallback_rng_lines
    from .engine import unseeded_rng_calls

    out: list[str] = []
    by_module: dict[str, list[ast.AST]] = {}
    mods: dict[str, _Module] = {}
    for m, f in reach:
        by_module.setdefault(m.name, []).append(f)
        mods[m.name] = m
    for name, fns in by_module.items():
        m = mods[name]
        fallback = fallback_rng_lines(m.source)
        spans = [range(f.lineno, (getattr(f, "end_lineno", None) or f.lineno) + 1) for f in fns]
        for line, expr in unseeded_rng_calls(m.source):
            if line not in fallback and any(line in s for s in spans):
                out.append(f"{m.rel}:{line} ({expr})")
    return out


#: Calls on a random module that seed it, build a generator, or read its state: not draws.
_NOT_DRAWS = frozenset({"seed", "default_rng", "RandomState", "SeedSequence", "Generator", "PCG64", "PCG64DXSM", "Philox",
                        "MT19937", "SFC64", "BitGenerator", "get_state", "set_state", "getstate", "setstate", "Random",
                        "SystemRandom", "get_bit_generator", "set_bit_generator"})


def _module_of(mod: _Module, expr: ast.AST) -> str:
    """The module outside ``code/`` that ``expr`` names (``numpy.random`` for ``np.random`` after ``import numpy as np``),
    ``""`` otherwise."""
    if isinstance(expr, ast.Name):
        target = mod.imported.get(expr.id)
        if not target:
            return ""
        return f"{target[0]}.{target[1]}" if target[1] else target[0]
    if isinstance(expr, ast.Attribute):
        head = _module_of(mod, expr.value)
        return f"{head}.{expr.attr}" if head else ""
    return ""


def _global_draws(reach: list[tuple[_Module, ast.AST]], seeded: list[str]) -> list[str]:
    """``code/x.py:7 (np.random.normal())`` for each draw the trial's code makes from numpy's global generator or from
    stdlib ``random`` that FI's seed does not seed (it reaches no ``np.random.seed`` / ``random.seed``), and each scipy
    ``.rvs(...)`` given no ``random_state``: random numbers drawn without the seed FI gives the trial."""
    numpy_seeded = any(re.search(r"(?:^|\.)(?:np|numpy)\.random\.seed$", s) for s in seeded)
    stdlib_seeded = any(s == "random.seed" for s in seeded)
    out: list[str] = []
    for m, f in reach:
        nodes = list(ast.walk(f)) if isinstance(f, ast.ClassDef) else _own_nodes(f)
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name == "rvs" and not any(k.arg == "random_state" for k in node.keywords):
                out.append(f"{m.rel}:{node.lineno} ({ast.unparse(node.func)}(...) with no random_state)")
                continue
            if name in _NOT_DRAWS:
                continue
            func = node.func
            where = (_module_of(m, func.value) if isinstance(func, ast.Attribute)
                     else ".".join(p for p in _imported_from(m, func)) if isinstance(func, ast.Name) else "")
            if (where == "numpy.random" and not numpy_seeded) or (where == "random" and not stdlib_seeded):
                out.append(f"{m.rel}:{node.lineno} ({ast.unparse(func)}())")
    return list(dict.fromkeys(out))


def _imported_from(mod: _Module, name: ast.Name) -> tuple[str, ...]:
    """The module a plain name was imported from (``("numpy.random",)`` after ``from numpy.random import normal``)."""
    target = mod.imported.get(name.id)
    return (target[0],) if target and target[1] else ()


def _module_generators(code: _Code, reach: list[tuple[_Module, ast.AST]]) -> list[tuple[str, str, int | None]]:
    """``(code/x.py:2, the name, its seed or None)`` for each generator made when a module is loaded
    (``code_layout.module_level_randomness``) that the trial's code reads by name."""
    from .code_layout import module_level_randomness

    out: list[tuple[str, str, int | None]] = []
    read_names: dict[str, set[str]] = {}
    for m, f in reach:
        names = read_names.setdefault(m.name, set())
        nodes = list(ast.walk(f)) if isinstance(f, ast.ClassDef) else _own_nodes(f)
        names.update(n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
    for name, used in read_names.items():
        m = code.modules[name]
        lines = set(module_level_randomness(m.source))
        if not lines:
            continue
        for stmt in m.tree.body:
            if not isinstance(stmt, ast.Assign) or stmt.lineno not in lines:
                continue
            for t in stmt.targets:
                if isinstance(t, ast.Name) and t.id in used:
                    seed = None
                    if isinstance(stmt.value, ast.Call) and stmt.value.args:
                        first = stmt.value.args[0]
                        if isinstance(first, (ast.List, ast.Tuple)) and first.elts:
                            first = first.elts[0]
                        seed = _int_of(first)
                    out.append((f"{m.rel}:{stmt.lineno}", t.id, seed))
    return out


def seed_verdict(quest_root: Path | str) -> dict[str, Any]:
    """What the code says about the seed, read and not run::

        {"verdict": "reaches" | "does_not_reach" | "unknown" | "no_entry",
         "fi_seed_reaches": True | False | None,     # the verdict as a yes / no / FI cannot tell
         "why": str,                                 # in plain words, when it does not reach or FI cannot tell
         "entry": "code/simulate.py:96",             # where run_trial is
         "driving_seeds": [{"where", "value"}],      # numbers written in the code that seed the trials' generators
         "unseeded": ["code/x.py:52 (...)"],         # generators the trial's code builds without a seed
         "code_seeds": [{"where", "value"}]}         # every seed written as a number anywhere in code/

    ``reaches``: the seed ``run_trial`` is given flows into a call that seeds a generator (directly or through functions of
    ``code/`` it is passed to), and the trial's code draws from no generator made without a seed or when a module is loaded.
    ``does_not_reach``: it is never read, only copied (into the result, a log), overwritten before use, or the trial's code
    also draws from a generator FI's seed does not reach. ``unknown``: it is handed to something FI cannot follow (a
    library, an object's attribute, ``**kwargs``), or ``run_trial`` comes from outside ``code/``. ``no_entry``: there is
    no ``run_trial`` (a study that is not run trial by trial)."""
    root = Path(quest_root)
    code = _Code(root)
    literals = [{"where": w, "value": v} for m in code.modules.values() for w, v in _literal_seeds(m.tree, m.rel)]
    out: dict[str, Any] = {"verdict": NO_ENTRY, "fi_seed_reaches": None, "why": "", "entry": "", "driving_seeds": [],
                           "unseeded": [], "code_seeds": literals}
    entry = _entry(code)
    if entry == "no_entry":
        return out
    if entry == "outside":
        out.update(verdict=UNKNOWN, why="run_trial comes from outside code/, so FI cannot read what it does with its seed")
        return out
    mod, fn = entry  # type: ignore[misc]
    out["entry"] = f"{mod.rel}:{getattr(fn, 'lineno', 0)}"
    param = _seed_param(fn)
    follower = _Follower(code)
    flow = follower.follow(mod, fn, param) if param else _Flow(unsure=["run_trial has no seed parameter FI can find"])
    reach = _reachable(code, mod, fn)
    unseeded = _unseeded_where(code, reach)
    module_rngs = _module_generators(code, reach)
    global_draws = _global_draws(reach, flow.seeded)
    out["unseeded"] = unseeded + global_draws
    driving: list[tuple[str, int]] = []
    for cmod, cfn in flow.chain:
        driving += _seeder_literals(cfn, code.modules[cmod].rel)
    driving += [(where, seed) for where, _name, seed in module_rngs if seed is not None]
    out["driving_seeds"] = [{"where": w, "value": v} for w, v in dict.fromkeys(driving)]
    why: list[str] = []
    handed = [f"`{n.name}` ({code.modules[m].rel}:{n.lineno})" for m, n in flow.chain[1:]
              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if param and not flow.used:
        why.append(f"run_trial takes `{param}` but never uses it")
    elif param and flow.overwritten:
        why.append(f"run_trial gives `{param}` another value before anything uses it")
    elif param and not flow.reaches and not flow.unsure and handed:
        why.append(f"run_trial passes `{param}` on to {', '.join(handed[:3])}, and from there it never reaches a random "
                   "generator")
    elif param and not flow.reaches and not flow.unsure:
        why.append(f"run_trial reads `{param}` but never gives it to a random generator (it only copies it, for example "
                   "into its result)")
    if module_rngs:
        why.append("the trial's code draws from " + ", ".join(f"`{name}` ({where})" for where, name, _s in module_rngs[:3])
                   + ", a generator made when the module is loaded")
    if unseeded:
        why.append("the trial's code builds a random generator without a seed (" + "; ".join(unseeded[:3]) + ")")
    if global_draws:
        why.append("the trial's code draws random numbers that the seed FI gives it does not seed ("
                   + "; ".join(global_draws[:3]) + ")")
    fixed = [f"{v}, at {w}" for w, v in dict.fromkeys(driving)]
    if why:
        out.update(verdict=DOES_NOT_REACH, fi_seed_reaches=False, why="; ".join(why))
    elif flow.reaches and fixed:
        # FI's seed seeds a generator, and a number typed into the code seeds another on the trial's own path (or the
        # same one on another branch): the trials are not driven by FI's seed alone, so FI's base seed is not "the" seed.
        out.update(verdict=PARTLY, fi_seed_reaches=False,
                   why="FI's seed seeds a generator, but the trial's code also seeds one with a number written in the "
                       f"code ({'; '.join(fixed[:3])})")
    elif flow.reaches:
        # What else the seed is handed to does not matter once it seeds a generator: the other generators the trial
        # could draw from are the two checks above.
        out.update(verdict=REACHES, fi_seed_reaches=True)
    elif (ledger_says := seed_reaches_by_ledger(root)) is True:
        # The code trace could not follow the seed, but FI's own record of the trials answers it: trials given different
        # seeds returned different outcomes, so the seed reaches the simulation. The trace's doubt is kept, not shown.
        out.update(verdict=REACHES, fi_seed_reaches=True, decided_by="ledger",
                   code_trace=("FI cannot follow the seed past " + "; ".join(dict.fromkeys(flow.unsure))) if flow.unsure
                   else "FI could not tell from the code what run_trial does with its seed")
    elif flow.unsure or not param:
        where = "; ".join(dict.fromkeys(flow.unsure)) if flow.unsure else "run_trial, which has no seed parameter FI can find"
        out.update(verdict=UNKNOWN, why=f"FI cannot follow the seed past {where}")
    else:
        out.update(verdict=UNKNOWN, why="FI could not tell from the code what run_trial does with its seed")
    return out


def _rows(path: Path):
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if '"seed"' not in line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("status") == "ok" and isinstance(row.get("seed"), int)                         and isinstance(row.get("values"), dict):
                    yield row
    except OSError:
        return


def seed_repeat_agrees(quest_root: Path | str) -> bool | None:
    """Whether the same seed gave the same outcome where FI already ran it twice: FI's small run (``.fi/small_run/``,
    which runs the first trials of some settings before the study) and the study's own trials (``.fi/trials/``) share
    seeds, because a trial's seed is fixed by the base seed, the setting and the trial number. ``True`` when every such
    pair returned the same values (and there is at least one), ``False`` when one pair differs (the outcome does not
    depend on the seed alone, as with a generator nothing seeds), ``None`` when no seed was run twice."""
    root = Path(quest_root)
    small: dict[int, str] = {}
    for path in sorted((root / ".fi" / "small_run").glob("*/*.jsonl")):
        for row in _rows(path):
            small[row["seed"]] = json.dumps(row["values"], sort_keys=True, default=str)
    if not small:
        return None
    pairs = 0
    for path in sorted((root / ".fi" / "trials").glob("*.jsonl")):
        for row in _rows(path):
            was = small.get(row["seed"])
            if was is None:
                continue
            pairs += 1
            if json.dumps(row["values"], sort_keys=True, default=str) != was:
                return False
    return True if pairs else None


def seed_reaches_by_ledger(quest_root: Path | str) -> bool | None:
    """Whether FI's own records answer that the seed FI gives each trial reaches the simulation. Both halves are needed:
    (1) in the trial ledger (``raw/ledger.jsonl``), in some setting, trials that ran with different seeds returned
    different outcomes (``values_sha256``); and (2) a seed FI ran twice (its small run and the study,
    :func:`seed_repeat_agrees`) gave the same outcome both times. Different outcomes alone are what a generator nothing
    seeds gives too. ``None`` when either half is missing, so the code decides; it never answers ``False``."""
    try:
        handle = (Path(quest_root) / "raw" / "ledger.jsonl").open(encoding="utf-8")
    except OSError:
        return None
    seeds: dict[str, set[int]] = {}
    outcomes: dict[str, set[str]] = {}
    with handle:
        for line in handle:
            if '"trial"' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if (not isinstance(row, dict) or row.get("event") != "trial" or row.get("status") != "ok"
                    or not isinstance(row.get("cell"), str) or isinstance(row.get("seed"), bool)
                    or not isinstance(row.get("seed"), int) or not row.get("values_sha256")):
                continue
            seeds.setdefault(row["cell"], set()).add(row["seed"])
            outcomes.setdefault(row["cell"], set()).add(str(row["values_sha256"]))
    if not any(len(seeds[c]) > 1 and len(outcomes[c]) > 1 for c in seeds):
        return None
    return True if seed_repeat_agrees(quest_root) is True else None


def record_seed(quest_root: Path | str) -> dict[str, Any]:
    """Read the code (:func:`seed_verdict`) and keep the verdict in the record; returns it."""
    verdict = seed_verdict(quest_root)
    _write(quest_root, seed=verdict)
    return verdict


#: Settings whose per-trial numbers move together this closely (Pearson r, over at least ``_MIN_TRIALS`` trials both
#: ran) were not given independent random numbers: two independent noisy series of that length are almost never this alike.
_SHARED_R = 0.9
_MIN_TRIALS = 20


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    syy = math.fsum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def shared_stream_notes(cells: Any) -> list[str]:
    """Which settings drew the same random numbers, MEASURED from FI's record of the trials (``raw/trials.json``): for each
    number a setting reports per trial, the settings whose per-trial values (matched by trial number) move together
    (:data:`_SHARED_R`). Reading the code for a generator built from something that does not depend on the setting cannot
    tell a stream built once and cached, or a reseed on purpose, from a real reuse; the numbers the trials returned can.
    Settings that share their random numbers on purpose (a plan that asks for common random numbers) are not a fault, so
    this only tells: one plain sentence per number, never a stop or a repair. ``cells`` is the file's list of records
    (or ``{"cells": [...]}``); a record without per-trial numbers is skipped."""
    if isinstance(cells, dict):
        cells = cells.get("cells")
    if not isinstance(cells, list):
        return []
    series: dict[str, dict[str, dict[Any, float]]] = {}  # metric -> setting key -> trial -> value
    for c in cells:
        if not isinstance(c, dict) or c.get("level") or not isinstance(c.get("metrics"), dict):
            continue
        key = json.dumps(c.get("cell"), sort_keys=True, default=str)
        for name, m in c["metrics"].items():
            if not isinstance(m, dict) or not isinstance(m.get("values"), list) or not isinstance(m.get("trials"), list):
                continue
            by_trial = {t: v for t, v in zip(m["trials"], m["values"])
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}
            series.setdefault(str(name), {})[key] = by_trial
    notes: list[str] = []
    for name, per_setting in sorted(series.items()):
        keys = sorted(per_setting)
        pairs = 0
        close = 0
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                shared = sorted(set(per_setting[a]) & set(per_setting[b]), key=str)
                if len(shared) < _MIN_TRIALS:
                    continue
                r = _pearson([per_setting[a][t] for t in shared], [per_setting[b][t] for t in shared])
                if r is None:
                    continue
                pairs += 1
                close += r >= _SHARED_R
        if pairs and close * 2 >= pairs:
            notes.append(
                f"In FI's record of the trials, `{name}` moves together between settings in {close} of {pairs} pairs "
                f"(trial by trial): the settings appear to have drawn the same random numbers. If the plan asks for that "
                f"(common random numbers) it is as planned; if not, differences between settings are smaller than "
                f"independent runs would show.")
    return notes


def shared_stream_notes_for(quest_root: Path | str) -> list[str]:
    """:func:`shared_stream_notes` over the quest's ``raw/trials.json``; empty when there is none or it cannot be read."""
    try:
        data = json.loads((Path(quest_root) / "raw" / "trials.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return shared_stream_notes(data)
