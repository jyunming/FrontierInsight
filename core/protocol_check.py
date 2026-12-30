"""Does the experiment use the protocol the plan froze?

The plan (``plan.md``) holds a ``protocol`` block in its design: the grid the experiment sweeps, how many runs each setting
gets, the thresholds it applies, how randomness is seeded, how uncertainty is estimated and what would count as support.
A quest whose topic named its numbers ("for load in {0.9, 1.5, 3.0} and N in {100, 1000, 5000}, 300 runs each") had
nothing that held the experiment to them: one run drew its grid at {0.8, 1.2, 2.0, 3.0} and was accepted with the top
score, because no step compared the code with the topic and the only later check (:mod:`core.goal_coverage`) reads the
topic's prose after the paper is written and is advice only.

This module holds the parts that need no model and no engine state:

* :func:`check` compares the numbers a protocol fixes with what an experiment script contains, and names each difference;
* :func:`plan_notes` compares the protocol with the numbers the topic sets, when the plan is written.

A difference is reported only on evidence that a person would accept, because a difference stops the quest:

* a **grid** axis is a list, a tuple, a numeric range or a ``for`` loop over literals that the script names after the axis
  (``T0_LIST`` or ``dose_values``, but not ``dose_response``), or, when no name says so, that shares at least half its
  values with the axis. It differs when
  none of the matching lists holds exactly the protocol's values. A list assigned under ``if os.environ.get("FI_PILOT")``
  is the engine's smoke test, which discards its numbers, and is not read; a ``for`` loop in the ANALYSIS script of a
  quest whose trials FI runs is not read either (see :func:`check`);
* **runs per setting** differs when the script names counts of runs (``NUM_RUNS``, ``n_samples``, ``TRIALS``...) and none of
  them is the protocol's;
* a **threshold** differs when its value appears nowhere in the script (as itself, or as a percentage of itself).

A protocol key the script gives no evidence about is not a difference: the check finds a script that contradicts the
plan, and does not claim to prove a script that agrees with it.
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from . import optimise_search as _search
from .goal_coverage import _generated, _literal, asked_numbers, code_numbers

from .stop_power import READ

#: What a fault found here rests on (core/stop_power.py): FI's reading of the script's text.
SOURCE = READ

_RUN_WORDS = {
    "runs", "run", "replicates", "replicate", "reps", "trials", "trial", "samples", "sample", "realizations",
    "realisations", "simulations", "simulation", "sims", "repeats",
}
# A count of re-draws from results the experiment already produced (a bootstrap, a permutation test, a posterior
# sample) is not a number of runs of the experiment: a GPT-6 quest was stopped as "the script differs from the plan"
# because BOOTSTRAP_REPLICATES = 2000 sat beside a protocol of 300 runs per setting.
# Only a SAMPLING word beside a re-draw word is skipped; a name that also says runs, trials or realizations
# (N_MCMC_RUNS, bootstrap_trials) is always read as runs. Words that only ever mean re-drawing from results
# (bootstrap, boot, resample, jackknife) skip with any sampling word; words that can also name the study itself (mcmc,
# posterior, and the joined forms burnin / warmup) skip only beside samples/sample (a chain's length), not beside
# reps/replicates/repeats (an MCMC simulation study's repetitions). Whole tokens, so boot-time, surrogate, shuffle and
# permutation studies are read. A permutation test's count (N_PERMUTATION_REPS) is therefore still read as runs: a
# deliberate trade-off, since skipping a name can only hide a real mismatch while reading one can stop a quest.
_SAMPLING_RUN_WORDS = {"samples", "sample", "replicates", "replicate", "reps", "repeats"}
_DRAW_ONLY = {"samples", "sample"}
_STRONG_RESAMPLE = re.compile(r"^n?(bootstraps?|boots?|resamples?|resampling|jackknife|jackknifes)\d*$")
_WEAK_RESAMPLE = re.compile(r"^n?(mcmc|hmc|posterior|burnin|warmup)\d*$")
_ALWAYS_RUNS = {"runs", "run", "trials", "trial", "realizations", "realisations", "simulations", "simulation", "sims"}
#: Words of a name that holds a floor on the runs (``MIN_RUNS``), not the runs themselves: only such a name may hold the
#: plan's own fewest runs (a ``N_RUNS = 10`` beside a plan of 200 is a different run count all the same).
_FEWEST_WORDS = {"min", "minimum", "least", "fewest", "floor"}


def _is_resample_count(name: str) -> bool:
    tokens = set(_tokens(name))
    if tokens & _ALWAYS_RUNS:
        return False
    if tokens & _SAMPLING_RUN_WORDS and any(_STRONG_RESAMPLE.match(t) for t in tokens):
        return True
    return bool(tokens & _DRAW_ONLY) and any(_WEAK_RESAMPLE.match(t) for t in tokens)
# Words that make a name a list of the axis's values (T0_LIST, dose_values) rather than something else about it
# (dose_response, temperature_history).
_LIST_WORDS = {
    "list", "values", "value", "vals", "grid", "range", "levels", "level", "set", "array", "arr", "points", "sweep",
    "options", "settings", "candidates", "choices", "space", "axis", "all", "full", "main", "default",
}
# Words that make a list a set of positions, not values of any axis: REPRESENTATIVE_RUN_INDICES = [0, 1, 2] shares its
# numbers with an axis of 1 and 2 open lanes, and was read as that axis (two forced repairs in a real run).
_INDEX_WORDS = {"indices", "index", "idx", "ids", "id", "seeds", "seed", "positions", "position", "rows", "cols", "columns"}
_PILOT = "FI_PILOT"
_NUMERIC_CALLS = ("linspace", "logspace", "geomspace", "arange", "range")


@dataclass(frozen=True)
class Mismatch:
    """One way the script differs from the protocol."""

    kind: str  # "grid", "runs" or "threshold"
    name: str  # the axis, or the threshold, as the protocol names it
    expected: list[float]
    found: list[float] = field(default_factory=list)  # what the script holds under a matching name
    where: str = ""  # "T0_LIST in experiment.py, line 166"; empty when the script holds no such list
    missing: list[float] = field(default_factory=list)  # protocol values the script does not contain at all
    part: str = "grid"  # where the protocol fixes the axis: "grid", or "in_each_run" (compared inside each run)
    from_loop: bool = False  # the list compared is a ``for`` loop's literal values, not a list the script assigns to a name

    def left_out(self) -> list[float]:
        """The protocol values of a grid axis that the list found does not hold."""
        return [v for v in self.expected if not _has(self.found, v)]

    def message(self) -> str:
        want = _fmt(self.expected)
        if self.kind == "grid":
            if not self.found:
                fixes = f"{self.name} at {want}" if self.part == "grid" else f"{self.name} at {want} inside each run"
                return f"the protocol fixes {fixes}, and the script contains no such list (missing {_fmt(self.missing)})"
            extra = [v for v in self.found if not _has(self.expected, v)]
            left_out = [v for v in self.expected if not _has(self.found, v)]
            parts = []
            if extra:
                parts.append(f"adds {_fmt(extra)}")
            if left_out:
                parts.append(f"leaves out {_fmt(left_out)}")
            fixes = (f"{self.name} at {want}" if self.part == "grid"
                     else f"{self.name} at {want} inside each run")
            return (
                f"the protocol fixes {fixes}; {self.where} is {_fmt(self.found)}"
                + (f": it {' and '.join(parts)}" if parts else "")
            )
        if self.kind == "runs":
            return (
                f"the protocol fixes the runs per setting at {want}; the script sets {_fmt(self.found)} "
                f"({self.where})"
            )
        return f"the protocol fixes {self.name} at {want}, and that number appears nowhere in the script"


def _fmt(values: list[float]) -> str:
    def one(v: float) -> str:
        return str(int(v)) if float(v).is_integer() and abs(v) < 1e15 else f"{v:g}"

    return "[" + ", ".join(one(v) for v in values) + "]" if len(values) != 1 else one(values[0])


def _has(values: list[float] | set[float], target: float) -> bool:
    return any(math.isclose(target, v, rel_tol=1e-9, abs_tol=1e-12) for v in values)


def _same_set(a: list[float], b: list[float]) -> bool:
    return all(_has(b, v) for v in a) and all(_has(a, v) for v in b)


def _tokens(name: str) -> list[str]:
    # T0_LIST, t0Values, N_values -> ["t0", "list"], ["t0", "values"] (camel case is split at a lower-to-upper step)
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name)
    return [t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t]


# --- reading a script ------------------------------------------------------------------------------------------------


@dataclass
class _Found:
    name: str
    values: list[float]
    line: int
    script: str
    positional: bool = False  # a loop variable the body never hands on as an argument: it picks positions or output names
    loop: bool = False  # found as ``for name in (literal, ...)``, not assigned to a name


def _numeric_sequence(node: ast.AST) -> list[float] | None:
    """The values of a literal list, tuple or set of numbers, of ``np.array([...])`` and the like, or of a numeric range
    call with literal arguments."""
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [_literal(e) for e in node.elts]
        return [v for v in values if v is not None] if values and all(v is not None for v in values) else None
    if isinstance(node, ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
        if name in _NUMERIC_CALLS:
            args = [_literal(a) for a in node.args]
            if args and all(a is not None for a in args):
                values = _generated(name, [a for a in args if a is not None])
                return values or None
        if name in ("array", "asarray", "list", "tuple", "sorted", "float64") and node.args:
            return _numeric_sequence(node.args[0])
    return None


def _mentions_pilot(test: ast.AST, flag: str = _PILOT) -> bool:
    return any(isinstance(n, ast.Constant) and n.value == flag for n in ast.walk(test)) or any(
        isinstance(n, ast.Name) and n.id == flag for n in ast.walk(test)
    )


#: The known-answer checks' own code: the script's ``oracle()`` and its ``FI_ORACLE`` branch. Their run counts are the
#: checks' (two live quests were stopped as "the script sets 20000 runs per setting" for ``ORACLE_RUNS = 20000`` used
#: only in ``oracle()``, and for ``n2_runs = 5000`` inside it), never the main experiment's runs per setting.
_ORACLE = "FI_ORACLE"
_ORACLE_FUNCTIONS = {"oracle"}


class _Reader(ast.NodeVisitor):
    """Collects the numeric lists and the scalar counts a script assigns, outside any ``FI_PILOT`` branch and outside the
    known-answer checks' own code (``oracle()``, the ``FI_ORACLE`` branch, a name that says it is the oracle's)."""

    def __init__(self, script: str, loops: bool = True) -> None:
        self.script = script
        self.loops = loops  # whether a ``for`` loop over literals names a grid axis (see :func:`check`)
        self.lists: list[_Found] = []
        self.scalars: list[_Found] = []

    def visit_If(self, node: ast.If) -> None:  # noqa: N802
        for flag in (_PILOT, _ORACLE):
            if _mentions_pilot(node.test, flag):
                # The branch taken when FI_PILOT (FI_ORACLE) is set is the smoke test (the checks); the other one is the
                # real run.
                # `not ...`, `!= "1"`, or `== "0"` (the flag off) select the real run as the body.
                negated = any(isinstance(n, (ast.Not, ast.NotEq)) for n in ast.walk(node.test)) or any(
                    isinstance(n, ast.Compare) and any(isinstance(op, ast.Eq) for op in n.ops)
                    and any(isinstance(c, ast.Constant) and c.value in ("0", "", "false", "False", 0, False)
                            for c in n.comparators)
                    for n in ast.walk(node.test))
                for child in node.body if negated else node.orelse:
                    self.visit(child)
                return
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        if node.name not in _ORACLE_FUNCTIONS:
            self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        if node.name not in _ORACLE_FUNCTIONS:
            self.generic_visit(node)

    def _record(self, name: str, value: ast.AST, line: int) -> None:
        if "oracle" in _tokens(name):
            return  # ORACLE_RUNS, oracle_cases: the checks' own numbers
        seq = _numeric_sequence(value)
        if seq is not None:
            self.lists.append(_Found(name, seq, line, self.script))
            return
        lit = _literal(value)
        if lit is not None:
            self.scalars.append(_Found(name, [lit], line, self.script))
        elif isinstance(value, ast.Dict):
            for key, val in zip(value.keys, value.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    self._record(key.value, val, line)

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        for target in node.targets:
            if isinstance(target, ast.Name):
                self._record(target.id, node.value, node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:  # noqa: N802
        if isinstance(node.target, ast.Name) and node.value is not None:
            self._record(node.target.id, node.value, node.lineno)
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:  # noqa: N802
        if self.loops and isinstance(node.target, ast.Name):
            seq = _numeric_sequence(node.iter)
            if seq is not None:
                var = node.target.id
                handed_on = any(
                    isinstance(call, ast.Call)
                    and any(isinstance(a, ast.Name) and a.id == var for a in [*call.args, *[k.value for k in call.keywords]])
                    for stmt in node.body for call in ast.walk(stmt)
                )
                self.lists.append(_Found(var, seq, node.lineno, self.script, positional=not handed_on, loop=True))
        self.generic_visit(node)


_RNG_BUILDERS = {"default_rng", "RandomState", "Random", "seed", "manual_seed", "SeedSequence", "Generator"}
_SHARED_STREAMS_RE = re.compile(
    # A word that says the opposite ("unpaired", "not paired", "No common random numbers") is not a declaration of shared streams.
    r"(?<!no )(?<!not )(?<!without )common random|(?<!not )(?<!n't )\bpaired\b|\bcrn\b|"
    r"shared (random )?(stream|seed)|same (random )?(stream|seed)|coupled", re.IGNORECASE
)


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def rng_reuse(source: str) -> list[tuple[str, int]]:
    """The functions of ``source`` that build a random generator from something that does not depend on their
    arguments, and are called from a loop or from more than one place: ``(name, line)`` of the call that builds it.

    Such a function restarts the same random stream on every call, so the settings it is called for draw the same random
    numbers, which correlates their results without saying so (one stored run built ``default_rng(FI_REPLICATE_SEED)``
    inside the function that simulates one setting, and called it for every setting). A generator built once, in a function
    with no arguments, and passed on is the ordinary case and is not reported."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    call_sites: dict[str, int] = {}
    in_loop: set[str] = set()

    def visit(node: ast.AST, looped: bool) -> None:
        for child in ast.iter_child_nodes(node):
            child_looped = looped or isinstance(child, (ast.For, ast.While, ast.AsyncFor, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                call_sites[child.func.id] = call_sites.get(child.func.id, 0) + 1
                if looped:
                    in_loop.add(child.func.id)
            visit(child, child_looped)

    visit(tree, False)
    out: list[tuple[str, int]] = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        params = {a.arg for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]} - {"self", "cls"}
        if not params or (call_sites.get(fn.name, 0) < 2 and fn.name not in in_loop):
            continue
        dependent = set(params)
        for stmt in ast.walk(fn):  # a local that is computed from an argument varies with the call
            if isinstance(stmt, ast.Assign) and _names(stmt.value) & dependent:
                dependent |= {t.id for t in stmt.targets if isinstance(t, ast.Name)}
        def builder(call: ast.AST) -> bool:
            if not isinstance(call, ast.Call):
                return False
            func = call.func
            return (func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else "") in _RNG_BUILDERS
        # A generator is built by the whole expression: ``default_rng(SeedSequence(seed).spawn(n)[start])`` depends on
        # ``start``, although its inner ``SeedSequence(seed)`` alone does not, so a builder inside another's arguments is
        # read as part of the outer one.
        inner = {id(sub) for call in ast.walk(fn) if builder(call)
                 for arg in [*call.args, *[k.value for k in call.keywords]] for sub in ast.walk(arg) if builder(sub)}
        for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
            if not builder(call) or id(call) in inner or not (call.args or call.keywords):
                continue
            used = set().union(*(_names(a) for a in [*call.args, *[k.value for k in call.keywords]]))
            if not used & dependent:
                out.append((fn.name, call.lineno))
                break
    return out


# ``run_trial`` is the entry FI's seed record reads (``run_facts.seed_verdict``); a ``run_cell`` study has no such judge.
_SEED_JUDGED = re.compile(r"^def\s+run_trial\s*\(", re.MULTILINE)


def rng_notes(protocol: dict[str, Any] | None, scripts: dict[str, str]) -> list[str]:
    """What :func:`rng_reuse` finds, as notes in plain words: never a difference, never a stop, never a repair.

    Reading free code cannot tell a stream that restarts for every setting from one that is built once and cached, from a
    bootstrap that is reseeded on purpose, or from a plan that wants the same random numbers in every setting; all of
    those look the same, and a wrong guess stopped a quest whose code was right. So the reading is kept as a note for the
    reader of the code and of the paper. Where FI hands every trial its own seed (``run_trial``) FI's seed record
    (:func:`core.run_facts.seed_verdict`) is the judge, and nothing is noted."""
    if not isinstance(protocol, dict) or _SEED_JUDGED.search(scripts.get("simulate.py", "")):
        return []
    if _SHARED_STREAMS_RE.search(str(protocol.get("seed_policy") or "")):
        return []
    return [
        f"FI could not tell from the code whether the settings of `{fn}` ({script}, line {line}) draw their own random "
        f"numbers or the same ones: it builds its random generator from something that does not depend on its "
        f"arguments. The seeds FI records for the run decide, not this reading."
        for script, source in scripts.items() for fn, line in rng_reuse(source)
    ]


def _oracle_only_names(tree: ast.AST) -> set[str]:
    """The names read inside ``oracle()`` and nowhere else in the script."""
    inside: set[str] = set()
    outside: set[str] = set()

    def walk(node: ast.AST, in_oracle: bool) -> None:
        for child in ast.iter_child_nodes(node):
            here = in_oracle or (isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                                 and child.name in _ORACLE_FUNCTIONS)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                (inside if here else outside).add(child.id)
            walk(child, here)

    walk(tree, False)
    return inside - outside


def _read(scripts: dict[str, str], loops_in: set[str] | None = None) -> tuple[list[_Found], list[_Found], set[float]]:
    lists: list[_Found] = []
    scalars: list[_Found] = []
    numbers: set[float] = set()
    for name, source in scripts.items():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            numbers |= code_numbers(source)
            continue
        reader = _Reader(name, loops=loops_in is None or name in loops_in)
        reader.visit(tree)
        # A module-level name only the checks' own code reads (``CHECK_RUNS = 20000`` used in ``oracle()`` alone) is
        # theirs too.
        only = _oracle_only_names(tree)
        lists += [f for f in reader.lists if f.name not in only]
        scalars += [f for f in reader.scalars if f.name not in only]
        numbers |= code_numbers(source)
    return lists, scalars, numbers


# --- the protocol --------------------------------------------------------------------------------------------------


def protocol_numbers(protocol: dict[str, Any] | None) -> list[tuple[float, str]]:
    """Every number a protocol fixes, with where it sits: ``(0.9, "grid load")``."""
    out: list[tuple[float, str]] = []
    if not isinstance(protocol, dict):
        return out
    for part, where in (("grid", "grid"), ("in_each_run", "compared in each run")):
        grid = protocol.get(part)
        for axis, values in (grid.items() if isinstance(grid, dict) else []):
            for v in values if isinstance(values, list) else []:
                for x in (v if isinstance(v, (list, tuple)) else [v]):   # a tuple setting fixes each of its numbers
                    if isinstance(x, (int, float)) and not isinstance(x, bool):
                        out.append((float(x), f"{where} {axis}"))
    runs = protocol.get("runs_per_setting")
    if isinstance(runs, (int, float)) and not isinstance(runs, bool):
        out.append((float(runs), "runs per setting"))
    thresholds = protocol.get("thresholds")
    if isinstance(thresholds, dict):
        for name, v in thresholds.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append((float(v), f"threshold {name}"))
    if isinstance(protocol.get("optimisation"), dict):
        # A search for the best design keeps the topic's numbers in its ranges, limits, baseline and budget.
        from . import optimisation_plan

        out.extend(optimisation_plan.numbers(protocol["optimisation"]))
    return out


def _is_named_for(f: _Found, axis: str) -> bool:
    axis_tokens = _tokens(str(axis))
    return bool(axis_tokens) and set(axis_tokens) <= set(_tokens(f.name)) and set(_tokens(f.name)) - set(axis_tokens) <= _LIST_WORDS


def _named_loosely(f: _Found, axis: str, want: list[float]) -> bool:
    """A list whose name carries the axis's name and a list word (PRIMARY_T0_VALUES for T0) and that shares at least half
    of the axis's values: named after the axis, with a qualifier the strict rule does not know."""
    axis_tokens = _tokens(str(axis))
    tokens = set(_tokens(f.name))
    return (
        bool(axis_tokens) and set(axis_tokens) <= tokens and bool(tokens & _LIST_WORDS) and not tokens & _INDEX_WORDS
        and len(f.values) >= 2 and sum(_has(f.values, v) for v in want) >= max(1, len(want) // 2)
    )


def _unnamed_matches(axis: str, want: list[float], grid: dict[str, Any], lists: list[_Found]) -> list[_Found]:
    """Lists that hold the axis's values under a name that does not say so, for a script outside the trial contract.

    Only a strong match counts, so a list that merely shares a number with the axis is not read as the axis: the axis
    has at least two values, the list shares at least two of them and all but at most one, it is not a set of positions
    (by name, or a loop variable the body never hands on), and it is not already the list of another axis of the grid
    (named after it, or the same set of values)."""
    if len(want) < 2:
        return []
    others = [
        (o, [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)])
        for o, vals in grid.items() if o != axis and isinstance(vals, list)
    ]
    out = []
    for f in lists:
        shared = sum(_has(f.values, v) for v in want)
        if shared < 2 or shared < len(want) - 1 or len(f.values) < 2:
            continue
        if set(_tokens(f.name)) & _INDEX_WORDS or f.positional:
            continue
        if any(_is_named_for(f, o) or (ov and _same_set(f.values, ov)) for o, ov in others):
            continue
        out.append(f)
    return out


_FI_RUNS_TRIALS = re.compile(r"^def\s+(run_trial|run_cell)\s*\(", re.MULTILINE)


def check(protocol: dict[str, Any] | None, scripts: dict[str, str], *, analysis_loops: bool = False) -> list[Mismatch]:
    """The ways ``scripts`` (file name -> source) contradict ``protocol``; empty when they do not.

    Under the trial contract (simulate.py defines ``run_trial`` or ``run_cell``) FI itself hands the simulation every
    setting of the grid, runs ``runs_per_setting`` trials of each and gives the analysis the protocol's thresholds, so
    none of those has to appear in the scripts: a script that names a different grid is still a
    contradiction, a script that names none is not (the run count is FI's own fact there: not read from the script).
    In the simulation "different" is a list that leaves out a value of the plan (a run handed that value would run another
    one). A list that holds every value of the plan and more is what a run goes through inside itself (a scan finer than the
    settings the plan names), and takes nothing away from the settings FI runs.

    Under that contract a ``for`` loop over literals in the ANALYSIS script is not read as the grid (``analysis_loops``
    reads it again): the analysis runs nothing of the grid, it only reads FI's record, and a loop there is a computation
    over settings (an acceptance check that is undefined at ``pi1 = 0``, a figure of two panels), not a definition of
    them. Whether the analysis leaves a setting out of what it reports is a fact FI counts from its own record after
    the run (:func:`analysis_suspects`, :func:`core.run_manifest.confirmed`), not a guess from the loop's literals. A
    loop in the simulation script, and a list the analysis assigns to the axis's name, are read as before."""
    if not isinstance(protocol, dict) or not scripts:
        return []
    fi_runs_trials = bool(_FI_RUNS_TRIALS.search(scripts.get("simulate.py", "")))
    lists, scalars, numbers = _read(scripts, {"simulate.py"} if fi_runs_trials and not analysis_loops else None)
    out: list[Mismatch] = []

    # What each run compares inside it is handed in by FI as well (the whole list in each run's cell): a script that
    # names other values for it contradicts the protocol the same way.
    grid = {**(protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}),
            **(protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else {})}
    for axis, values in grid.items():
        want = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)] if isinstance(values, list) else []
        if not want:
            continue
        part = "grid" if isinstance(protocol.get("grid"), dict) and axis in protocol["grid"] else "in_each_run"
        named = [f for f in lists if _is_named_for(f, str(axis))]
        candidates = (
            named
            or [f for f in lists if _named_loosely(f, str(axis), want)]
            or ([] if fi_runs_trials else _unnamed_matches(axis, want, grid, lists))
        )
        if candidates:
            if not any(_same_set(f.values, want) for f in candidates):
                best = max(candidates, key=lambda f: sum(_has(want, v) for v in f.values))
                if fi_runs_trials and all(f.script == "simulate.py" and all(_has(f.values, v) for v in want) for f in candidates):
                    continue
                out.append(Mismatch("grid", str(axis), want, best.values, f"{best.name} in {best.script}, line {best.line}",
                                    part=part, from_loop=best.loop))
        elif not fi_runs_trials:  # under the trial contract FI hands the grid in: absent is expected, a contradiction is not
            absent = [v for v in want if not _has(numbers, v)]
            if absent:
                out.append(Mismatch("grid", str(axis), want, [], "", absent, part=part))

    runs = protocol.get("runs_per_setting")
    # Under the trial contract FI runs the trials itself (core/trial_runner.py plans `runs_per_setting` per cell) and
    # counts, after the run, how many ran against how many were planned (core/run_manifest.py): a number the script
    # holds under a name that looks like a run count (a cross-check on the first trials only) is not the runs per
    # setting, so no name is read as one.
    if not fi_runs_trials and isinstance(runs, (int, float)) and not isinstance(runs, bool):
        # A count of zero runs is never a design: it is where a tally starts (a live quest's oracle check had
        # ``n_runs = 0`` ... ``n_runs += 2``, and was stopped as "the script sets 0 runs per setting"). Only zero is
        # skipped, not every name the script adds to (a real setting that is also incremented somewhere is still read),
        # and not a negative count either (that is a wrong setting, and is reported like any other).
        # The plan's own fewest runs (`min_runs_per_setting`, which FI may lower the runs toward) is a count the plan
        # gives too: an analysis that keeps a setting only with at least that many runs follows the plan (a live
        # quest's `MIN_RUNS = 10` beside 200 runs per setting was read as "the script sets 10 runs per setting").
        fewest = protocol.get("min_runs_per_setting")
        most = float(_search.runs_range(_search.study_grid(protocol), runs)[1])  # (every part may give fewer than the study)
        counts = [
            f for f in scalars
            if set(_tokens(f.name)) & _RUN_WORDS and not _is_resample_count(f.name)
            and float(f.values[0]).is_integer() and f.values[0] != 0
            and not (isinstance(fewest, (int, float)) and not isinstance(fewest, bool)
                     and set(_tokens(f.name)) & _FEWEST_WORDS and math.isclose(f.values[0], float(fewest)))
        ]
        if counts and not any(math.isclose(f.values[0], most) for f in counts):
            first = counts[0]
            out.append(Mismatch(
                "runs", "runs_per_setting", [most], sorted({f.values[0] for f in counts}),
                f"{first.name} in {first.script}, line {first.line}",
            ))

    thresholds = protocol.get("thresholds") if not fi_runs_trials else None  # FI hands them to the analysis
    for name, v in (thresholds.items() if isinstance(thresholds, dict) else []):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            forms = (float(v), float(v) * 100.0, float(v) / 100.0)
            if not any(_has(numbers, form) for form in forms):
                out.append(Mismatch("threshold", str(name), [float(v)]))
    return out


def check_repairable(protocol: dict[str, Any] | None, scripts: dict[str, str], *, analysis_loops: bool = False) -> list[Mismatch]:
    """The differences :func:`check` finds that may send a script back to be rewritten: all but the ones that rest only on
    a ``for`` loop's literal values (:func:`loop_hints`).

    A loop over literals is how a script walks the values of a computation as often as it is how it defines the grid: a
    live quest's acceptance function looped over ``(0.05, 0.2)`` to test a property that is undefined at 0, the plan's grid
    was run in full, and the script was read as "leaves out 0" and sent back twice. A reading of that kind (core/stop_power.py)
    is told to the reader, never fought; what the loop's values did to the grid is counted from FI's record after the run."""
    return [m for m in check(protocol, scripts, analysis_loops=analysis_loops) if not m.from_loop]


def loop_hints(protocol: dict[str, Any] | None, scripts: dict[str, str]) -> list[str]:
    """The differences that rest only on a ``for`` loop's literal values, as notes in plain words (never a repair, never a
    stop)."""
    return [
        "FI read a loop over fixed values in the script as a setting's values, and they differ from the plan: "
        + m.message() + ". This is only a reading of the code; what the run covered is counted from FI's record of its trials."
        for m in check(protocol, scripts) if m.from_loop
    ]


def analysis_suspects(protocol: dict[str, Any] | None, scripts: dict[str, str]) -> list[Mismatch]:
    """The grid differences that exist only because a ``for`` loop over literals in the analysis script is read as the axis
    (:func:`check` does not read it under the trial contract): the analysis MAY leave those values out of what it reports.
    Not a difference yet; :func:`core.run_manifest.confirmed` settles it from FI's record once the analysis has run."""
    if not isinstance(protocol, dict) or not _FI_RUNS_TRIALS.search(scripts.get("simulate.py", "")):
        return []
    settled = {(m.kind, m.name) for m in check(protocol, scripts)}
    return [m for m in check(protocol, scripts, analysis_loops=True) if m.kind == "grid" and m.found and (m.kind, m.name) not in settled]


_CLAIM_WORDS = re.compile(r"converg|scaling|scales|critical|threshold|transition|limit|asymptot|rate", re.IGNORECASE)


def precision_notes(protocol: dict[str, Any] | None, seeds: int) -> list[str]:
    """What the protocol's target precision needs, in trials, against the trials it plans: for the plan's
    *Checks already made*. The trials behind one setting are the runs per setting times the seeds the engine runs."""
    from .stats import trials_for_half_width, wilson_half_width

    if not isinstance(protocol, dict):
        return []
    runs = protocol.get("runs_per_setting")
    precision = protocol.get("precision")
    target = precision.get("target_half_width") if isinstance(precision, dict) else None
    if not isinstance(runs, (int, float)) or isinstance(runs, bool) or runs < 2:
        return []
    trials = int(runs) * max(1, int(seeds))
    reach = wilson_half_width(trials / 2.0, trials)
    if not isinstance(target, (int, float)) or isinstance(target, bool):
        return [
            f"The protocol fixes {int(runs)} runs per setting ({trials} trials over {max(1, int(seeds))} seed(s)) but no "
            f"target precision: for a probability near 0.5 that is at best a 95% interval of about "
            f"±{reach:.3f}. Say the width the claim needs in `precision.target_half_width`, and the runs follow from it."
        ]
    from .run_estimate import precision_metric
    from .stats import _Z95

    on, kind = precision_metric(protocol)
    if kind in ("largest", "smallest"):
        # The precision of a largest or smallest is the reported candidate's own error (core/extremes.py), not a count.
        return [
            f"The protocol targets a 95% half-width of ±{target:g} on the {kind} `{on}`: the target is met when the "
            f"reported candidate's `{on}_error` (pooled over its runs) times 1.96 (picked on a separate sample) or, for "
            f"\"at least\" / \"at most\", the one-sided quantile over all its candidates at once (1.64 for one "
            f"candidate, 1.96 for 2, 2.58 for 10) is within it, which no number of runs decides in advance; FI says so "
            f"after the run."
        ]
    if kind == "mean":
        # A mean's half-width follows from the spread of one trial's value, not from the count a probability near 0.5
        # needs: say the largest spread the planned trials reach the target with, for the plan to hold its own spread to.
        widest = float(target) * math.sqrt(trials) / _Z95
        return [
            f"The protocol targets a 95% half-width of ±{target:g} on the mean `{on}`: {int(runs)} runs over "
            f"{max(1, int(seeds))} seed(s) give {trials} trials per setting, which reach it only if one trial's `{on}` "
            f"varies with a standard deviation of at most {widest:.3g} (in `{on}`'s own units, as the target is). If the "
            f"spread you expect is larger, raise the trials per setting to (1.96 x spread / {target:g})^2"
            + (f", divided over the {int(seeds)} seeds" if int(seeds) > 1 else "") + ", or widen the target."
        ]
    need = trials_for_half_width(float(target))
    if need is not None and trials < need:
        return [
            f"The protocol targets a 95% half-width of ±{target:g}, which needs about {need} trials per setting for a "
            f"probability near 0.5; {int(runs)} runs over {max(1, int(seeds))} seed(s) give {trials} (about ±{reach:.3f}). "
            f"Raise the runs to about {-(-need // max(1, int(seeds)))} per seed, or widen the target."
        ]
    return []


def grid_notes(design: dict[str, Any] | None) -> list[str]:
    """An axis with too few values for the claim the design makes about it: for the plan's *Checks already made*."""
    protocol = design.get("protocol") if isinstance(design, dict) else None
    grid = protocol.get("grid") if isinstance(protocol, dict) else None
    if not isinstance(grid, dict):
        return []
    text = " ".join(str((design or {}).get(k) or "") for k in ("hypothesis", "expected_outcome", "method"))
    if not _CLAIM_WORDS.search(text):
        return []
    thin = [f"{axis} ({len(values)} values)" for axis, values in grid.items()
            if isinstance(values, list) and 1 < len(values) < 5 and all(isinstance(v, (int, float)) for v in values)]
    if not thin:
        return []
    return [
        "The design claims something about how a result changes with a parameter (convergence, scaling, a threshold), "
        "but " + ", ".join(thin) + " has fewer than five values: a rate, a fit or a critical point cannot be told from "
        "so few points. Add values, in particular near where the behaviour changes."
    ]


_RANDOM_WORDS = re.compile(
    # Words a deterministic ODE or PDE design uses too ("on the interval", "time evolution", "temperature
    # distribution", "sampling interval", "proportional") are matched only in their random sense.
    r"random|stochastic|monte[- ]?carlo|gillespie|mcmc|markov|metropolis|langevin|brownian|\bnois[ey]|"
    r"\bsampl(e|es|ed|ing)\b(?!\s+(interval|rate|time|step|point))|sampler|resampl|subsampl|gibbs|seed|bootstrap|"
    r"probabilit|likelihood|agent[- ]based|replicat|\bdraws?\b|shuffl|permut|jitter|poisson|gaussian|"
    r"distribution of (outcomes|results|runs)|fluctuat|uncertaint|ensemble|genetic (drift|algorithm)|evolutionary|"
    r"anneal|swarm|dropout|variance|confidence interval|error bar|standard error|\bproportions?\b",
    re.IGNORECASE,
)


def run_count_notes(design: dict[str, Any] | None, *, fi_runs: bool = True) -> list[str]:
    """A protocol that asks for repeated runs of a design whose description names nothing random: for the plan's
    *Checks already made*. Whether the simulation is random is only known once its code exists (FI runs a ``run_cell``
    with no sign of randomness once per setting), so this says what will happen then, in plain words, rather than
    changing the protocol now. Said only where FI runs the simulation (``fi_runs``) and only when nothing in the design,
    its metrics or a precision target suggests repeated random runs (any such word keeps it quiet)."""
    protocol = design.get("protocol") if isinstance(design, dict) else None
    runs = protocol.get("runs_per_setting") if isinstance(protocol, dict) else None
    if not fi_runs or not isinstance(runs, (int, float)) or isinstance(runs, bool) or runs <= 1:
        return []
    if protocol.get("precision") is not None:
        return []  # a target precision is a width over repeated random runs
    text = " ".join(str((design or {}).get(k) or "") for k in ("hypothesis", "method", "expected_outcome", "variables"))
    text += " " + " ".join(str(protocol.get(k) or "") for k in ("seed_policy", "ci_method", "failure_policy", "acceptance"))
    text += " " + json.dumps(protocol.get("metrics") or [], default=str)
    if _RANDOM_WORDS.search(text):
        return []
    return [
        f"The protocol asks for {int(runs)} runs per setting, but the design's description names nothing random. If the "
        "simulation is written as run_cell and FI finds no randomness in it (it checks the code, and calls a setting "
        "twice unless the run is a cluster job), FI runs each setting once: repeating the same calculation returns the "
        "same numbers, so the repeats are not counted as missing. If the study is meant to be random, say what varies "
        "from run to run."
    ]


def oracle_notes(protocol: dict[str, Any] | None) -> list[str]:
    """What the plan says about the oracles its protocol declares (:mod:`core.oracle_check`)."""
    oracles = protocol.get("oracles") if isinstance(protocol, dict) else None
    if isinstance(oracles, list) and oracles:
        from . import oracle_check

        return [
            f"{line[0].upper()}{line[1:]}; add them while the plan is a draft (after the freeze only an amendment can)."
            for line in oracle_check.unjudgeable(oracle_check.declared(protocol))
        ]
    return [
        "The protocol declares no oracle, so nothing independent of the script's own numbers will check that they are "
        "right; the run stops before its main sweep until one is declared (a closed form, a limiting case, an invariant "
        "that must hold, an exact small case, or a second implementation)."
    ]


def metric_notes(protocol: dict[str, Any] | None) -> list[str]:
    """What the plan says about the metrics the protocol declares (:mod:`core.metric_spec`)."""
    if not isinstance(protocol, dict):
        return []
    metrics = protocol.get("metrics")
    if isinstance(metrics, list) and metrics:
        from . import metric_spec

        notes = metric_spec.known_value_problems(protocol)
        if isinstance(protocol.get("runs_per_setting"), (int, float)) and not any(
                m.get("known_value") for m in metric_spec.declared(protocol)):
            notes.append("No metric declares a known true value (`known_value`), so FI will not measure the reported "
                         "intervals and standard errors against the truth, and the paper will say that their calibration "
                         "was not checked; declare one for each number the simulation estimates and knows the true "
                         "value of, while the plan is a draft.")
        open_multiplier = metric_spec.multiplier_unstated(protocol)
        if open_multiplier:
            notes.append("The plan gives no `degrees_of_freedom` for the interval of " + ", ".join(f"`{i}`" for i in open_multiplier)
                         + ", so FI counts how often it covers the truth but does not hold its multiplier (t or normal) to the "
                         "one the design chose; if the interval is the estimate plus and minus one multiplier times the "
                         "standard error, add it while the plan is a draft.")
        return notes
    if not isinstance(protocol.get("runs_per_setting"), (int, float)) and not isinstance(protocol.get("precision"), dict):
        return []
    return [
        "The protocol declares no metric spec (`metrics`), so which estimator each headline number gets (independent trials or "
        "clusters, paired or independent settings, a proportion or a mean) would be guessed from the names in RESULT_JSON; "
        "declare each headline metric while the plan is a draft. The evidence level does not call the statistics adequate "
        "while a metric is undeclared."
    ]


def failure_notes(protocol: dict[str, Any] | None) -> list[str]:
    """What the plan says about a trial that fails, when the protocol has runs to fail (:mod:`core.run_manifest`). Said before
    the freeze, where it can still be added: afterwards the only way to add it is an amendment."""
    if not isinstance(protocol, dict) or not isinstance(protocol.get("runs_per_setting"), (int, float)):
        return []
    if str(protocol.get("failure_policy") or "").strip():
        return []
    return [
        "The protocol does not say how a trial that fails (a solver that does not converge, an exception) is treated: counted "
        "as a failure, excluded and reported, or retried. Add `failure_policy` while the plan is a draft; the run lists every "
        "failed trial, and a failure the protocol has no policy for is a gap of the evidence level."
    ]


def plan_notes(topic: str, protocol: dict[str, Any] | None) -> list[str]:
    """What the plan leaves out of the numbers the topic sets: one sentence each, for the plan's *Checks already made*."""
    asked = asked_numbers(topic or "")
    if not asked:
        return []
    fixed = protocol_numbers(protocol)
    if not fixed:
        return [
            "The topic sets numbers (" + ", ".join(a.text for a in asked[:6])
            + "), but the plan has no protocol block, so nothing checks the experiment against them."
        ]
    values = [v for v, _where in fixed]
    notes = []
    for a in asked:
        held = _has(values, a.value) or (
            a.scaled and any(math.isclose(abs(a.value), abs(v) * 10 ** k, rel_tol=1e-6) for v in values for k in range(-9, 10))
        )
        if not held:
            notes.append(f"The topic sets {a.text} ({a.where}), and the protocol does not contain it.")
    return notes
