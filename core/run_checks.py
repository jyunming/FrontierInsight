"""Two checks made on the simulation before and while it runs, as methods the engine mixes in.

* **A reported result is computed** (``core/typed_results.py``): the simulation is read, never run, and a returned value that
  is a number typed into the code is sent back to be computed (or removed), at most twice; one that is still typed in
  afterwards is left out of the results the paper may use, and the paper says so.
* **The run fits the time it is allowed** (``core/run_estimate.py``): a few real trials are timed before the freeze and
  added up against the topic's own time limit when it states one (``execution.timeout_s`` stays FI's hard stop) or else
  ``execution.timeout_s``; a study that would not finish gets fewer runs per setting from FI itself (no model is asked;
  every setting is kept; the runs go down to the fewest the plan allows, and below it only for the topic's own limit,
  said in the paper with the precision those runs give); one that would not fit FI's own limit even so stops the quest
  plainly with no paper, and one that cannot meet the topic's limit runs at the plan's fewest and says it was over.
* **The simulation measures what the protocol names** (the same trials, ``RunChecksMixin._pilot_gate``): what the timed trials
  returned is read before the full run; a metric that is not a number in any pilot trial at any pilot setting (after the
  settings with few values were tried in every combination), one that never moves while others do, or an output that is the
  same everywhere goes to the existing repair of the simulation with the exact finding, and what the repairs leave ends in
  the honest stop in minutes instead of after the study.

They live here and not in ``engine.py`` so the node only calls them. Every method uses the engine's own attributes
(``quest_root``, ``fi_dir``, ``config``, ``_log``, ``_chat`` ...).
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import math
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace as _replace
from pathlib import Path
from typing import Any

from . import better_cases as _better
from . import cost_model as _cost_model
from . import cut_off as _cut_off
from . import value_steps as _value_steps
from . import execution as _execution
from . import frozen_protocol as _frozen
from . import mc_error as _mc_error
from . import numeric_warnings as _numeric
from . import in_run as _in_run
from . import optimise_search as _optimise_search
from . import oracle_forms as _forms
from . import plan as _plan
from . import refinement_check as _refine
from . import run_estimate as _estimate
from . import search_workers as _workers
from . import same_option as _same_option
from .result_checks import TYPED_RECORD
from . import skeleton as _skeleton
from . import split_run as _split_run
from .split_run import ANALYSIS_NAME as _ANALYSIS_FILE
from . import stop_power as _stop_power
from . import trial_runner as _trial_runner
from . import typed_results as _typed

#: How many times, in all, a simulation that returns typed-in numbers is sent back.
TYPED_RESULT_REPAIRS = 2
#: In ``.fi/``: the settings FI took out of the grid because the simulation never reads them.
NO_DIFFERENCE_RECORD = "NO_DIFFERENCE_OBSERVED.json"
_COUNTER = "typed_results.json"
#: How many times the gate sends a fault of the analysis on the recorded results back to be repaired in a script's life. The
#: repairs have a counter of their own (``gate_repairs``): crash repairs of the simulation never leave them with none, and
#: they spend none of the crash repairs.
GATE_REPAIRS = 2

# A number is written precisely enough to be recognised as a value (so that a note never repeats a left-out one): three
# significant digits, or two written to four decimals ("0.0068"). Below that a number is a round figure, a setting or a label.
_MIN_SIG_DIGITS = 3
_LOW_PRECISION_SIG_DIGITS = 2
_LOW_PRECISION_MIN_DECIMALS = 4


def _carries_enough_precision(token: str) -> bool:
    """Is this number written precisely enough to be recognised as a value?"""
    t = token.lstrip("-+").replace(",", "")
    decimals = len(t.split(".", 1)[1]) if "." in t else 0
    if "." in t:
        whole, frac = t.split(".", 1)
        whole = whole.lstrip("0")
        sig = len(whole) + len(frac) if whole else len(frac.lstrip("0")) or len(frac)
    else:
        sig = len(t.strip("0")) or 1
    return sig >= _MIN_SIG_DIGITS or (sig >= _LOW_PRECISION_SIG_DIGITS and decimals >= _LOW_PRECISION_MIN_DECIMALS)


def _one(text: str, limit: int = 400) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit - 3] + "..."


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def typed_result_exempt(protocol: dict[str, Any] | None, design: dict[str, Any] | None = None) -> set[str]:
    """Names the plan fixes (its fixed settings, the grid's settings, what each run compares, the thresholds): echoed back,
    not results. The one place that list is made (the engine's check and :mod:`core.code_checks` both read it)."""
    protocol = protocol if isinstance(protocol, dict) else {}
    design = design if isinstance(design, dict) else {}
    names = set(_forms.fixed_settings_of_design({**design, "protocol": protocol}))
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    names |= {str(k) for k in grid} | {str(k) for k in _in_run.of(protocol) or {}}
    thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else {}
    return names | {str(k) for k in thresholds}


#: The metric keys that hold a model's answer about the contract, not the plan's own statement of the study.
_CONTRACT_ANSWERS = ("role", "depends_on", "returned")


def settings_the_study_compares(fi_dir: Path, design: Any, protocol: dict[str, Any], axes: list[str]) -> dict[str, str]:
    """``{setting: why it is part of the study}`` for each of ``axes`` that the study compares, from FI's records: a
    factor the topic compares (:func:`core.topic_requirements.compared_axes`, read from ``fi_dir``), a key of a check's
    case, of ``in_each_run``, or a name a metric or the plan's comparisons use."""
    from . import in_run as _in_run
    from . import oracle_check as _oracle
    from . import topic_requirements as _tr

    design = design if isinstance(design, dict) else {}
    out: dict[str, str] = {}
    req = _read_json(Path(fi_dir) / _tr.FILE)
    if isinstance(req, dict) and isinstance(req.get("factors"), list):
        for axis, factor in _tr.compared_axes(req, design, protocol).items():
            out.setdefault(axis, f"the topic compares {factor}")
    for oracle in _oracle.declared(protocol):
        own = _oracle.case_of(oracle)
        for axis in (own[0] or {}) if own else {}:
            out.setdefault(str(axis), f"the check `{oracle.get('name')}` runs at a value of it")
    for axis in _in_run.of(protocol) or {}:
        out.setdefault(str(axis), "each run compares its values")

    def names(value: Any) -> set[str]:
        if isinstance(value, str):
            return {value}
        if isinstance(value, dict):
            return {n for v in value.values() for n in names(v)}
        if isinstance(value, list):
            return {n for v in value for n in names(v)}
        return set()

    for metric in protocol.get("metrics") or []:
        # `depends_on` and `role` are a model's answer to a question about the contract (core/contract_parts.py): what a
        # result "may change with" lists more than the study compares, so it never makes a setting one the study compares.
        for axis in names({k: v for k, v in metric.items() if k not in ("id", "description", "kind", *_CONTRACT_ANSWERS)}
                          if isinstance(metric, dict) else {}):
            out.setdefault(axis, f"the metric `{metric.get('id')}` is given per value of it")
    # A comparison marked `asked` is the model's answer to FI's question after the plan, read by no check.
    planned = [c for v in (protocol.get("comparisons"), design.get("comparisons"))
               for c in (v if isinstance(v, list) else [v]) if not (isinstance(c, dict) and c.get("asked"))]
    for axis in names(planned):
        out.setdefault(axis, "the plan compares its values")
    return {axis: why for axis, why in out.items() if axis in axes}


def _literal_keys(files: dict[str, str]) -> set[str]:
    """The names the code's text looks up by a literal key (``x["name"]``, ``x.get("name")``) anywhere. Used only to hold a
    repair back: a setting FI's small run saw no read of, whose name the code does look up somewhere, is read under a
    condition the small run did not reach, not ignored."""
    import ast

    out: set[str] = set()
    for text in files.values():
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                key = node.slice
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    out.add(key.value)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr in ("get", "pop", "setdefault") and node.args
                  and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                out.add(node.args[0].value)
    return out


def unread_findings(files: dict[str, str], protocol: dict[str, Any], design: Any, fi_dir: Path) -> tuple[
        list[Any], dict[str, str], list[str], str]:
    """FI's reading of which settings of ``protocol.grid`` the code never reads: ``(misread, compared, unread, why)``.
    ``misread``: reads of a name the plan does not give (a fault the static check owns: nothing else is said then).
    ``compared``: ``{setting: why}`` for a swept setting the code never reads that the study compares (a fault of the
    code; :func:`settings_the_study_compares`). ``unread``: the swept settings nothing reads (the compared ones among
    them), or ``[]`` with ``why`` when the reading is not certain. Nothing is run and no model is asked."""
    from . import grid_keys as _grid_keys
    from . import unread_settings as _unread

    misread = _grid_keys.problems(files, protocol, design)
    if misread:
        return misread, {}, [], ""
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    # A setting the study compares and the simulation itself never reads is the simulation's fault, even when the
    # analysis reads it (then it groups results that differ in nothing but their seeds).
    swept = [str(a) for a, v in grid.items() if isinstance(v, list) and len(v) >= 2]
    simulated, _why = _unread.setting_reads(files, analysis=False)
    if simulated is not None and any(a in simulated for a in swept):
        compared = settings_the_study_compares(fi_dir, design, protocol, [a for a in swept if a not in simulated])
        if compared:
            return [], compared, [], ""
    unread, why = _unread.unread_axes(files, protocol)
    return [], (settings_the_study_compares(fi_dir, design, protocol, unread) if unread else {}), unread, why


#: How many designs of a search's own space (besides its baseline) a speed-up is held to.
SEARCH_SAMPLE_DESIGNS = 3

#: The part of a commission's hours a study's run leaves for what follows it, the analysis and the paper (measured on five
#: commissioned studies in 2026-12: the analysis 1-2 min, the paper's own work 6-8 min, apart from its clean try of
#: code/, which is held to the time still left: ``Engine._check_code_project``).
WRITING_RESERVE_S = 600.0
#: How many times a commissioned study that does not fit is given back to the plan to be made smaller
#: (:meth:`RunChecksMixin._resize_commissioned`): once, and once more with FI's timing of the first answer (each may be asked again when its answer is refused).
MAX_RESIZES = 2
#: How many times a numerical setting is made finer before the run (:meth:`RunChecksMixin._finer_first`).
MAX_FINER_STEPS = 3
#: The most model calls all the re-sizes of one commissioned study make (each ask may be asked once more with FI's
#: reason while calls are left), counted in :data:`RESIZE_CALLS_FILE` so that a resume does not ask again.
MAX_RESIZE_CALLS = 3
#: The record of those calls, in the quest's ``.fi``: ``{"calls": n}``, written before each ask as if every call it may
#: make were made, then set to the calls made.
RESIZE_CALLS_FILE = "resize_asks.json"
#: The least time the rehearsal of a search's order of requests gets when the timing has spent its share: well under a
#: second for most searches; one stopped early is scaled from the part it reached (:func:`_search_rounds`).
REHEARSAL_AT_LEAST_S = 5.0
#: The part of it the paper's own work takes; the clean try of code/ gets only what is left beyond it.
PAPER_RESERVE_S = 480.0


def _named_evaluations(block: dict[str, Any], searches: int) -> int:
    """The evaluations of the designs the plan names over ``searches`` searches (each search evaluates each once, outside
    its budget but inside the time: :func:`core.optimise_search.named_count`)."""
    try:
        return _optimise_search.named_count(block) * max(0, int(searches))
    except (KeyError, TypeError, ValueError):
        return 0


def _planned_evaluations(block: dict[str, Any]) -> int | None:
    """The plan's search evaluations with each design it names counted once in each search (outside the search's budget,
    inside the time: :func:`core.optimise_search.search_share` takes them off again); ``None`` without a count."""
    from . import optimisation_plan as _optimisation_plan

    try:
        planned = int(_optimisation_plan.evaluations(block)[0] or 0) or None
    except (KeyError, TypeError, ValueError):
        return None
    return planned + _named_evaluations(block, _optimise_search.level_count(block)) if planned is not None else None


def _search_floor(block: dict[str, Any], fitted: int, searching: int,
                  commissioned: bool) -> tuple[int | None, int | None, int, int] | None:
    """The floor on the size of each search a study too long for its time makes, judged on ``fitted``: the evaluations
    the time fits, at FI's measured price, for the ``searching`` searches together. ``None`` when each search keeps at
    least the fewest a search of ``block`` needs. Otherwise ``(searches, each_of_those, least, each)``: ``each``, what
    each of the ``searching`` searches would have, is fewer than ``least``. A commission's question cannot be sent back
    to be asked again, so it searches as many alternatives as fit (``searches``), each with at least ``least``
    (``each_of_those``: the first alone, with what fits, when not even that fits) and says which were not; without a
    commission ``searches`` and ``each_of_those`` are ``None`` and the plan is sent back with these numbers. A search's own
    share is never fewer than none: a fit smaller than the designs the plan names leaves it 0, as the record of the search
    counts it (:func:`core.optimise_search._too_small`), never a negative count."""
    own, least = _optimise_search.search_share(block, int(fitted) // max(1, searching))
    if own >= least:
        return None
    each = max(0, own)
    if not commissioned:
        return None, None, least, each
    searches = max(1, int(fitted) // _optimise_search.least_with_references(block))
    return searches, max(0, _optimise_search.search_share(block, int(fitted) // searches)[0]), least, each


def _search_clock(sized: Any, model: Any, block: dict[str, Any], *, limit_s: float, check_s: float, scan_s: float,
                  design: str, searching: int, searched: bool, commissioned: bool) -> dict[str, Any]:
    """The clock a search FI cut to its time runs on, and the size its searches are judged by, from FI's size for it
    (``sized``, :func:`core.cost_model.search_plan` on the measured deadline; ``None`` when not sized) and FI's cost model
    (``model``). Two clocks:

    * the measured one (``measured``): the search stops at ``sized.deadline_s`` and the check keeps its measured reserve;
    * FI's usual cut (``usual_cut``), when the measured time leaves the search no deadline (the check, the analysis and the
      run after the search fill the limit) while the usual cut would give it some: no deadline, and the check keeps
      ``check_s`` with FI's margin (at most half the limit).

    The clock does not decide whether a commission's rule applies: on the usual cut its floor is judged on the
    evaluations that clock fits at FI's measured price (the limit less the check's reserve and the coarse scan; the usual
    cut keeps no time for the analysis or the run after the search). Without a commission the usual cut is not judged
    (``fitted`` is ``None``): a send-back judged on a scan priced with no measured slowdown could stop a study that fits.

    Returns ``usual_cut``, ``measured``, ``fitted`` (``None``: no floor is judged), ``floor`` (:func:`_search_floor`, when
    ``searched``: the study is too long), ``searches_that_fit`` and ``evaluations_per_search`` (a commission's floor that
    leaves some alternatives unsearched; else ``None``), ``reserve_s`` and ``deadline_s`` (the run's clock), and
    ``unsized``: why FI could not count what the usual cut fits for a commission (no cost model, or none of its numbers)
    when the run plans search evaluations (``searched``), else ``""``; such a study is then the unsized case :meth:`RunChecksMixin._size_the_search` says it is (the plan's number
    stands, no floor is judged), and the caller says so."""
    timed = sized is not None and sized.evaluations is not None  # FI's size was worked out from what was measured
    usual_cut = bool(timed and (sized.deadline_s or 0.0) < 1.0 <= limit_s - min(check_s * _estimate.SAFETY, limit_s / 2.0))
    measured = timed and not usual_cut
    fitted: int | None = int(sized.evaluations) if measured else None
    unsized = ""
    if usual_cut and commissioned:
        usual = (_cost_model.search_plan(model, limit_s, planned_evaluations=_planned_evaluations(block),
                                         check_runs=sized.check_runs, scan_s=scan_s, analysis_s=0.0, after_s=0.0,
                                         design=design, check_reserve_s=check_s * _estimate.SAFETY)
                 if model is not None else None)
        fitted = usual.evaluations if usual is not None else None
        if fitted is None and searched:
            unsized = (usual.why if usual is not None else "") or "FI's record of what was measured cannot be read"
    floor = _search_floor(block, fitted, searching, commissioned) if fitted is not None and searched else None
    searches = floor[0] if floor is not None else None
    return {"usual_cut": usual_cut, "measured": measured, "fitted": fitted, "floor": floor,
            "searches_that_fit": searches, "evaluations_per_search": int(fitted) // searches if searches else None,
            "reserve_s": (max(check_s * _estimate.SAFETY, sized.check_reserve_s) if measured
                          else check_s * _estimate.SAFETY),
            "deadline_s": sized.deadline_s if measured else None, "unsized": unsized}


def _search_rounds(block: dict[str, Any], search_n: int, at_once: int,
                   within_s: float | None = None) -> tuple[int, int, int]:
    """How the search's ``search_n`` evaluations wait, from the search itself rehearsed on a stand-in objective
    (:func:`core.optimise_search.rehearse`, with the run's own ``batch``): ``(alone, batches, together)``: the evaluations
    asked for one at a time, the rounds of ``at_once`` the designs asked for together run in, and how many designs those
    are. Evaluations the rehearsal did not spend (a start that converged early on the stand-in) are counted alone, and a
    search that cannot be rehearsed (a library method) is counted one at a time. A rehearsal stopped after ``within_s``
    seconds counts the evaluations it did not reach as waiting the way those it reached did."""
    widths = _optimise_search.rehearse(block, batch=at_once > 1, within_s=within_s) if at_once > 1 else None
    if not widths:
        return search_n, 0, 0
    alone = sum(w for w in widths if w == 1)
    together = sum(w for w in widths if w > 1)
    batches = sum(math.ceil(w / at_once) for w in widths if w > 1)
    rest = max(0, search_n - alone - together)
    if rest and (alone + together) and isinstance(widths, _optimise_search.PartRehearsed):
        # Whole evaluations: every one of the rest is counted, alone or together, at the mix reached.
        more_together = min(rest, round(rest * together / (alone + together)))
        more_batches = math.ceil(batches * more_together / together) if together else 0
        return alone + rest - more_together, batches + more_batches, together + more_together
    return alone + rest, batches, together


def _search_sample(protocol: Any, block: dict[str, Any]) -> list[dict[str, Any]]:
    """The settings a search's speed-up is held to besides its coarse scan's: the baseline and
    :data:`SEARCH_SAMPLE_DESIGNS` designs spread over the search's space (fixed points of it, so the sample is the same on
    every run), each as the search calls it: at the setting the plan holds for the search (its fixed conditions and
    numerical settings, the values every evaluation goes through together; ``optimise.complete_case``), never at the
    scan's base, which is another setting. A design is where a search spends its time, so a change is held to, and timed
    on, the designs the search runs (run as search calls, :data:`SEARCH_KIND`). Last, the first of them again with each
    of the search's numerical settings one step coarser in turn (:func:`_one_step_coarser`, one setting changed in each),
    run after the others: a value the code keeps across processes (in data/results/cache/) under a key that leaves out a
    numerical setting is read there and gives another number. Coarser, not finer: in most codes it costs no more than a
    design, so the sample keeps it."""
    try:
        space = _optimise_search.Space(block["design_variables"])
        baseline = dict((block.get("baseline") or {}).get("values") or {})
    except (KeyError, TypeError, ValueError):
        return []

    from . import optimise as _optimise

    def held(design: dict[str, Any]) -> dict[str, Any]:
        return _optimise.complete_case(protocol, dict(design), keep_inside=True)

    out = [held(baseline)] if baseline else []
    n = SEARCH_SAMPLE_DESIGNS
    for i in range(n):
        # points of the unit cube spread over it by the golden ratio (each coordinate its own offset), off its centre,
        # where a baseline often sits
        u = [(0.5 + 0.618034 * (i + 1) + 0.37 * k) % 1.0 for k in range(space.dims)]
        try:
            cell = held(space.design(u))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if cell not in out:
            out.append(cell)
    try:
        coarser = _one_step_coarser(block)
    except (KeyError, TypeError, ValueError, IndexError):
        coarser = {}
    for name, value in coarser.items():
        cell = held({name: value})  # the baseline design (complete_case), this one setting one step coarser
        if cell not in out:
            out.append(cell)
    # Each design the plan names (``known_designs``), at the alternative its stated value is given at: the search runs it,
    # and the corner of the space it often sits at is where a change that cuts a computation short can break.
    try:
        named = _optimise_search.reference_designs(block)[0] if "known_designs" in block else []
    except (KeyError, TypeError, ValueError):
        named = []
    for ref in named:
        cell = {**held(ref["design"]), **(ref["at"] or {})}
        if cell not in out:
            out.append(cell)
    return out


def _each_setting_alone(cells: list[dict[str, Any]], axes: list[str]) -> bool:
    """Whether, for every numerical setting in ``axes``, two of ``cells`` differ in that setting alone: then a value kept
    under a key that leaves out any one of them is read at the wrong setting by one of the cells."""
    points = {tuple(repr(c.get(a)) for a in axes) for c in cells}
    if not axes:
        return False
    for i in range(len(axes)):
        if not any(p[i] != q[i] and all(p[j] == q[j] for j in range(len(axes)) if j != i)
                   for p in points for q in points):
            return False
    return True


def _one_step_coarser(block: dict[str, Any]) -> dict[str, Any]:
    """Each of the search's numerical settings one step coarser: the mirror of the first finer level of FI's check
    (``optimum_check.levels_of``) about the search's own value (``search ** 2 / finer``; a whole number stays whole and at
    least 1). Only the settings that level changes; empty when it changes none or a value is not a positive number."""
    from . import optimum_check as _optimum_check

    levels = _optimum_check.levels_of(block)
    finer = next((level for level in levels.get("levels") or [] if level), None) or {}
    search = levels.get("search") or {}
    out: dict[str, Any] = {}
    for name, fine in finer.items():
        at = search.get(name)
        if isinstance(at, bool) or isinstance(fine, bool) or not isinstance(at, (int, float)) \
                or not isinstance(fine, (int, float)) or at <= 0 or fine <= 0 or fine == at:
            continue
        value = float(at) ** 2 / float(fine)
        out[name] = max(1, round(value)) if isinstance(at, int) else value
        if out[name] == at:
            del out[name]
    return out


def _search_share(study: Any, scan_s: float) -> float:
    """The share of a search study's estimate (``study``: its coarse scan with the search's evaluations and FI's check, or
    the scan alone) that is not its coarse scan (``scan_s``)."""
    total = float(getattr(study, "seconds", 0.0) or 0.0)
    return min(1.0, max(0.0, 1.0 - float(scan_s) / total)) if total > 0 else 0.0


#: What a search's design in the speed-up's sample is told it is (FI_CELL_KIND): a code that does more for a row of the
#: study than for one design is sampled at what the search asks of it.
SEARCH_KIND = "search"


def _whole_number(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0



# Rules of the single-script request that a frame written by FI makes untrue (see :meth:`_frame_template`).
_FRAME_DROP_BULLETS = ("- Single Python file.", "- **Honour `FI_PILOT`", "- **Honour `FI_REPLICATE_SEED`",
                       "- **Answer the design's oracles when asked.**")
#: Bullets of the single-script request that are the analysis's, when FI writes the analysis too (``bodies`` below): FI makes and
#: saves the figures and prints the results, so the model is not told how.
_ANALYSIS_DROP_BULLETS = ("- Save figures to", "- Save the tables and arrays", "- **A figure holds at most 3 panels",
                          "- Write a one-line JSON", "- **Report the trials behind a probability", "- **Stratify when",
                          "- The last line of stdout MUST", "- **Keep `RESULT_JSON`",
                          "- **Say what a reader of the numbers")


_ANALYSIS_SWAPS = (
    ("- **Figure styling is automatic",
     "- **Figure styling is automatic - don't fight it.** FI applies a house style to every figure. Do NOT call "
     "`plt.style.use(...)`, touch `rcParams`/`rcdefaults()`, call `seaborn.set_*`, or hard-code colors/colormaps, and never name a "
     "color in a label, title or note (the color you asked for is not the one drawn). Make a figure "
     "read well instead: label every axis in words with its unit (the plan's `label` for the quantity when `protocol.labels` or "
     "the metric gives one), never with a variable name from the code, give it a short descriptive title, prefer direct series "
     "labels over a boxed legend, and annotate the single number that matters. A figure with several panels draws one on each "
     "of `fig.axes`."),
    ("- **Draw every figure from the run's results",
     "- **Draw every figure from `table`, never from numbers typed into the plotting code.** A plotting call (`plot`, "
     "`scatter`, `bar`, `errorbar`, ...) is given values read from `table` (`table.mean`, `table.across`, ...), not a list written "
     "out in the function such as `ax.plot(xs, [4, 5, 6, 8])`. FI reads the function before it runs and sends such a figure back. "
     "Axis limits, ticks and reference lines (a limit, a target) may be written in the code."),
    ("- **Report what the method produced",
     "- **Report what the method produced, even when it is bad.** Never clamp, cap or clip a result into the range the design "
     "expects. A quantity that is undefined at a setting is `table.missing(\"<a few words why>\")` in a function of derive.py "
     "(in `trial`, return `None` and give the reason beside it as `out[\"why_missing\"]`); never a stand-in number (0, -1, a bound, a marker value) - a "
     "result pinned to a bound is rejected."),
)

#: The two figure bullets of the code template when the figure functions are given FI's drawing calls (a frame of version 5), by the
#: start of the bullet they stand for: FI writes every label, the title and the legend, and a drawing call is given what is read
#: from `table`.
_CALLS_SWAPS = {
    "- **Figure styling is automatic": (
        "- **Figure styling is automatic - don't fight it.** FI applies a house style to every figure and writes every axis label, "
        "the title and the legend itself. Do NOT call `plt.style.use(...)`, touch `rcParams`/`rcdefaults()`, call `seaborn.set_*`, "
        "or hard-code colors/colormaps. A figure with several panels draws each in its own panel (the `panel` of a drawing call)."),
    "- **Draw every figure from the run's results": (
        "- **Draw every figure from `table`, never from numbers typed into the plotting code.** A drawing call (`fig.line`, "
        "`fig.points`, `fig.bars`, ...) is given values read from `table` (`table.mean`, `table.across`, ...), not a list written "
        "out in the function such as `fig.line(0, series, [1, 2, 3, 4], [4, 5, 6, 8], what)`. FI reads the function before it runs "
        "and sends such a figure back. Reference lines (a limit, a target) are drawn with `fig.ref`."),
}

_OUTLINE_SWAPS = (
    ("- FI writes the frame of simulate.py", None),
    ("- Your scaffold MUST already include",
     "- Your scaffold holds the imports and a STUB for `trial` and for each function you list. It sets up no figures, prints no "
     "results and has no main: FI writes those. The body stage only fills in function bodies; it does NOT rewrite the contract."),
    ("- Plan every figure as at most 3 panels",
     "- A figure is a function `figure_<id>(fig, table)` that draws on the axes FI made for it, at most 3 panels side by side. A "
     "comparison that needs more panels (a grid over two factors, more than three strata) becomes SEVERAL figures of at most 3 "
     "panels each, one function per figure, because a figure is shown at a fixed width and every extra panel shrinks the text of "
     "all of them."),
    ("- Stratification:", ""),
    ('  "scaffold":',
     '  "scaffold": "<Python source: the imports and the function STUBS that raise NotImplementedError, with no figure setup and no '
     'printed results. ~10-40 lines.>",'),
    ('  "data_flow":',
     '  "data_flow": "<one-paragraph plan: input variables, function order, what each function returns. The body stage uses this to '
     'keep the code linear.>",'),
    ('  "result_json_template":', '  "result_json_template": "{}",'),
)


def _swap_lines(text: str, swaps: Sequence[tuple[str, str | None]]) -> str:
    """``text`` with each line that starts with a swap's first words replaced by its text (``""``: the line goes; a bullet's
    continuation lines go with it)."""
    out, skipping = [], False
    for line in text.split("\n"):
        hit = next((s for s in swaps if line.startswith(s[0]) and s[1] is not None), None)
        if hit is not None:
            skipping = line.startswith("- ")
            if hit[1]:
                out.append(hit[1])
            continue
        if skipping and line.startswith(("  ", "\t")):
            continue
        skipping = False
        out.append(line)
    return "\n".join(out)


def _cluster_bodies() -> str:
    """The cluster section of the request when FI writes the analysis (the engine's text, for the reply of that request)."""
    from . import engine as _e

    text = _e._CLUSTER_PROTOCOL
    for old, new in (
            ("Reply with a THIRD fenced block, starting with the line `# file: submit.py`, after the other two.",
             "Reply with one more fenced block, starting with the line `# file: submit.py`, after the other blocks."),
            ("FI then reads every task's results itself, writes the record and runs experiment.py.",
             "FI then reads every task's results itself, writes the record and runs the analysis."),
            ("submit.py never reads or writes the tasks' results, and experiment.py does not submit anything: it reads FI_TRIALS as\n"
             "above.", "submit.py never reads or writes the tasks' results.")):
        text = text.replace(old, new)
    return text


def panel_statement(panels: int, calls: bool = False) -> str:
    """What FI tells the model of the axes it makes for a figure: how many, and that the count is the plan's, not the number of
    values of a setting or of results the figure shows. ``calls``: the figure is drawn with FI's drawing calls, whose first
    argument is the panel."""
    if calls:
        if panels <= 1:
            return ("FI makes ONE panel for it, panel 0: give `panel=0` to every drawing call. Draw everything the figure shows on "
                    "it (several settings, series or results are lines in that one panel, not more panels).")
        return (f"FI makes exactly {panels} panels for it, numbered 0 to {panels - 1} (the `panel` of a drawing call), no more. "
                "The count is the plan's, not the number of values of a setting. When a panel shows one setting value, say so "
                "with `fig.panel(i, setting=value)`.")
    if panels <= 1:
        return ("FI makes ONE panel for it: `fig.axes` holds exactly one axes, `fig.axes[0]`. Draw everything the figure shows on "
                "it (several settings, series or results are lines on that one axes, not more panels).")
    return (f"FI makes exactly {panels} panels for it: `fig.axes[0]` to `fig.axes[{panels - 1}]`, no more. The count is the plan's, "
            "not the number of values of a setting: index `fig.axes` by panel, and when a panel shows one setting value, say so "
            "with `fig.panel(i, setting=value)`.")


def _bodies_reply(bodies: Sequence[str], cluster: bool, panels: dict[str, int] | None = None, calls: bool = False) -> str:
    """The reply format when FI writes the analysis as well (experiment.py is FI's): ``trial``, then the bodies of derive.py
    that the plan needs (none: no block), then the driver of a cluster, then the dependencies. ``panels``: the panels FI
    makes for each figure body (its name to the count), stated under that body's signature."""
    blocks = ["A fenced Python block starting with the line `# file: simulate.py`: the function `trial` and the imports and "
              "helper functions it needs (nothing of FI's frame)."]
    if bodies:
        listed = "\n".join(f"   - `{_skeleton.body_signature(b) or 'def ' + b + '(...)'}`"
                           + (f" {panel_statement(panels[b], calls)}" if panels and b in panels else "") for b in bodies)
        blocks.append("A fenced Python block starting with the line `# file: derive.py`: ONLY these functions, each given "
                      "whole with exactly the parameters shown, and the imports and helper functions they need (nothing of "
                      "FI's frame; FI writes experiment.py, you do not):\n" + listed)
    if cluster:
        blocks.append("A fenced Python block starting with the line `# file: submit.py`: the driver that submits the job array, "
                      "as the section on the cluster says.")
    blocks.append("A single line `DEPS:` followed by a comma-separated list of pip-installable package names. Use the outline's "
                  "`deps` as the baseline; add only if you genuinely needed something more.")
    return ("# Output format\nRespond with EXACTLY these, in this order, and nothing else:\n\n"
            + "\n".join(f"{i}. {b}" for i, b in enumerate(blocks, 1)) + "\n\n")


def _frame_reply(cluster: bool = False, bodies: Sequence[str] | None = None, panels: dict[str, int] | None = None,
                 calls: bool = False) -> str:
    """The reply format of a request where FI writes the frame of simulate.py; with ``cluster`` (the trials run as a job
    array) the driver `submit.py` the cluster section asks for is a block of the format too. With ``bodies`` (the functions
    of derive.py the plan needs, possibly none) FI writes experiment.py too and it is not asked for."""
    if bodies is not None:
        return _bodies_reply(bodies, cluster, panels, calls)
    return ("# Output format\nRespond with EXACTLY these, in this order, and nothing else:\n\n"
            "1. A fenced Python block starting with the line `# file: simulate.py`: the function `trial` and the imports and "
            "helper functions it needs (nothing of FI's frame).\n"
            "2. A fenced Python block starting with the line `# file: experiment.py`: the analysis.\n"
            + ("3. A fenced Python block starting with the line `# file: submit.py`: the driver that submits the job array, as "
               "the section on the cluster says.\n4." if cluster else "3.")
            + " A single line `DEPS:` followed by a comma-separated list of pip-installable package names. Use the outline's "
            "`deps` as the baseline; add only if you genuinely needed something more.\n\n")
_FRAME_BODY_INTRO_BODIES = (
    "You are the **Implementation Body** stage of an automated research pipeline.\n\n"
    "A prior stage produced a structural outline for the experiment. Your job: write the code the output format below asks for. "
    "You do NOT change the signatures of the outline's functions that you keep, and you write nothing of FI's frame or of "
    "FI's analysis. The outline locked those decisions.\n\n")
_FRAME_BODY_INTRO = (
    "You are the **Implementation Body** stage of an automated research pipeline.\n\n"
    "A prior stage produced a structural outline for the experiment. Your job: write the code the output format below asks for. "
    "You do NOT change the signatures of the outline's functions that you keep, you do NOT rewrite the RESULT_JSON contract, "
    "you do NOT alter the imports or the figures-dir setup of the scaffold. The outline locked those decisions.\n\n")


def frame_template_text(text: str, cluster: bool = False, bodies: Sequence[str] | None = None,
                        panels: dict[str, int] | None = None, calls: bool = False) -> str:
    """``text`` (a code-writing template) for a request where FI writes the frame of simulate.py: the bullets about a single
    script, the pilot, the seed and the oracle run are taken out, the reply format is the frame's, and the template does not
    say the whole scaffold is filled. ``bodies``: FI writes the analysis too (see :func:`_frame_reply`); the bullets about
    figures and ``RESULT_JSON`` are then taken out as well. ``calls``: the figure functions are given FI's drawing calls
    (a frame of version 5), so the texts about figures give the rule of :data:`core.skeleton._FIGURE_RULE`, not ``fig.axes``."""
    drop = _FRAME_DROP_BULLETS if bodies is None else _FRAME_DROP_BULLETS + _ANALYSIS_DROP_BULLETS
    out, skipping = [], False
    for line in text.split("\n"):
        swap = next((s for s in _ANALYSIS_SWAPS if line.startswith(s[0])), None) if bodies is not None else None
        if swap is not None:
            out.append(_CALLS_SWAPS.get(swap[0], swap[1]) if calls else swap[1])
            skipping = True
            continue
        if line.startswith("- "):
            skipping = line.startswith(drop)
        elif skipping and (not line.strip() or line.startswith("#")):
            skipping = False
        if not skipping:
            out.append(line)
    text = "\n".join(out)
    text = text.replace("; the single-file constraint still applies, since an import is not a second file you author",
                        "; an import is not a second file you author")
    a, b = text.find("# Output format"), text.find("# Inputs")
    if 0 <= a < b:
        text = text[:a] + _frame_reply(cluster, bodies, panels, calls) + text[b:]
    c = text.find("# The topic, as the person wrote it")
    if c > 0 and text.startswith("You are the **Implementation Body**"):
        text = (_FRAME_BODY_INTRO if bodies is None else _FRAME_BODY_INTRO_BODIES) + text[c:]
    return text


def frame_outline_text(text: str, bodies: Sequence[str] | None = None) -> str:
    """``text`` (the outline template) for a request where FI writes the frame of simulate.py. ``bodies``: FI writes the
    analysis (experiment.py) too, so the outline lists the functions of derive.py instead of the analysis."""
    text = text.replace(
        "- The next stage will write a single Python file constrained to:",
        "- FI writes the frame of simulate.py (its entry points, the loop over settings and trials, the seeds and the main). "
        "The outline lists the function `trial` (ONE trial: it takes the settings and returns the plan's results) and the "
        "helper functions it uses, which are the equation and step functions below, and, for experiment.py, the functions of "
        "the analysis (statistics, figures, `RESULT_JSON`). It lists no entry point, no loop over settings or trials and no "
        "main for the simulation. The next stage writes `trial` and its helpers, and experiment.py, constrained to:")
    text = text.replace("(those belong to the scenario, in the other functions)",
                        "(those belong to FI's frame, or to the analysis)")
    if bodies is not None:
        first = ("- FI writes the frame of simulate.py (its entry points, the loop over settings and trials, the seeds and the "
                 "main) and all of experiment.py (the statistics, the figure files and the printed results). The outline lists the "
                 "function `trial` (ONE trial: it takes the settings and returns the plan's results) and the helper functions it "
                 "uses, which are the equation and step functions below"
                 + (", and the functions of derive.py: " + ", ".join(f"`{b}`" for b in bodies)
                    + " (each reads only the table of FI's record)" if bodies else "; the plan needs no function of derive.py")
                 + ". It lists no entry point, no loop over settings or trials, no main and nothing of the analysis. The next "
                 "stage writes these functions, constrained to: standard library + dependencies you list, no network access, no "
                 "reads outside the working directory, wall-time under the limit given in the Inputs section.")
        text = _swap_lines(text, [(s[0], first if s[1] is None else s[1]) for s in _OUTLINE_SWAPS])
        text = text.replace("; the single-file constraint still applies, since an import is not a second file you author",
                            "; an import is not a second file you author")
    return text


# What the request says of the analysis when FI writes it (execution.code_skeleton, a plan in the contract form): the model writes
# only the functions of derive.py that FI cannot work out from its own record. The names are those of core/frame_table.py.
_ANALYSIS_BODIES_RULES = """\
**The analysis is FI's.** FI writes experiment.py and runs it once, after all the trials. It reads its own record of the trials,
works out each setting's count, mean, 95% interval and failed trials, computes every quantity the plan gives a formula for,
draws the figures, and prints the results. You write only the functions of derive.py that the output format lists. A function
runs on the table of FI's record and can change nothing in it:
- `derive_<id>(table)` works out the number `<id>` of the plan. It returns one number for the study, or a mapping of setting
  keys to numbers (a key is one of `table.keys()`), or `table.missing("why")` where the number does not exist (never a stand-in
  such as 0, -1 or a bound). It never returns a text, a list or True/False.
- `reference_<id>(setting)` returns the reference value of `<id>` at one setting (`{axis: value}`), or `None` where there is none;
  FI calls it once for each setting.
- `figure_<id>(fig, table)` draws what the plan says the figure shows on `fig.axes` (one axes for each panel of the plan), from
  `table`. FI makes the figure, saves it and closes it: never call `savefig`, `show`, `close`, `figure` or `subplots`.
  When `fig.x` is a result id (not a setting), draw one point for each trial of a setting: `table.values(fig.x, key)` against
  `table.values(<shown id>, key)`, paired by `table.trials(...)` (a trial with no finite value in one is left out of both).
  When panels show different settings, say which on each: `fig.panel(0, m=200)` (the panel's place in `fig.axes`, then the setting
  and its value). FI writes that panel's title from it (`m = 200`); do not type a title for such a panel.
- The table gives, for a result `id` at a setting `key`: `table.mean(id, key)`, `table.interval(id, key)`, `table.n(id, key)`,
  `table.values(id, key)` (one number for each trial that ran), `table.failed(key)`, and, for a result the plan gives a true
  value and an interval, `table.coverage(id, key)` (1.0 for each trial whose interval holds the true value, else 0.0; the
  interval's own ends are not results to read; for a factor compared inside each run, pass that factor's own name and value, e.g. `table.coverage(id, key, dose=2)`,
  only when `table.compared()` lists it; where the record holds nothing there the answer is empty, as for no trials, and FI writes what its record holds as the reason a result is missing: do not read the value another way)
  and `table.bias(id, key)` (the mean of its values minus the true value); `table.known()` lists the ids that have a true value. FI prints
  the coverage and the bias of every such result itself, one for each parameter, as `<id>_coverage` and `<id>_bias`. When a plan
  quantity is the coverage or the bias of ONE named result, work it out from that result: `table.coverage` gives 1.0 and 0.0 values, so
  take their mean for the one number a setting needs. When it spans several results, a function returns one number per setting and cannot
  say which result it is: do not pick one or pool them, leave the function as FI wrote it (`NotYet`), and FI's per-result
  values are the answer. Statistics across the trials of a setting are the table's too:
  `table.paired(a, b, key)` (the values of two results that the same trial gave, paired by the record's trial numbers, never by
  position), `table.correlation(a, b, key)` (their Pearson correlation), `table.sd(id, key)` and `table.quantile(id, key, q)`; a
  correlation, spread or quantile of the trials is one of these, never `NotYet`; and `table.keys()`, `table.setting(key)`,
  `table.at(**settings)` (a LIST of the keys of the settings that hold those values: pass one of them, `table.at(**settings)[0]`,
  to a read, never the list), `table.across(axis, **fixed)` (the values of one setting with their keys),
  `table.reference(id, key)` and, for a sub-study, `table.part(name)`. Name only ids the plan declares or values a trial returned: any other id raises an error
  that lists the ones FI holds. `table.mean` is `None` and `table.interval` is `(None, None)` at a setting where no trial gave
  the result a value (a result the run records only at some settings): test for `None` before any arithmetic, `float()` or
  drawing, and skip that setting (or return `table.missing("why")`).
- Take no number from your own head: a value a function returns comes from `table`, from the plan's thresholds or from a formula
  written out in the function. A function reads no file, prints nothing and keeps nothing between calls.
- If you cannot work a function out, leave it as FI wrote it (it raises `NotYet`): FI then says that number is not computed.

"""

#: The figure bullet of :data:`_ANALYSIS_BODIES_RULES` for a figure function given FI's drawing calls (a frame of version 5): the
#: rule is the one the repair gives (agents/figure_primitives.md), not a second copy of it.
_FIGURE_BULLET_CALLS = (
    "- `figure_<id>(fig, table)` draws what the plan says the figure shows (one panel for each panel of the plan), from `table`.\n"
    "  When `fig.x` is a result id (not a setting), draw one point for each trial of a setting: `table.values(fig.x, key)` against\n"
    "  `table.values(<shown id>, key)`, paired by `table.trials(...)` (a trial with no finite value in one is left out of both).\n"
    + "\n".join(("  " + line).rstrip() for line in _skeleton._FIGURE_RULE.split("\n")) + "\n")


def analysis_bodies_rules(calls: bool = False) -> str:
    """:data:`_ANALYSIS_BODIES_RULES`; with ``calls`` its figure bullet is the rule of FI's drawing calls."""
    if not calls:
        return _ANALYSIS_BODIES_RULES
    a = _ANALYSIS_BODIES_RULES.index("- `figure_<id>(fig, table)` draws")
    b = _ANALYSIS_BODIES_RULES.index("- The table gives, for a result `id`")
    return _ANALYSIS_BODIES_RULES[:a] + _FIGURE_BULLET_CALLS + _ANALYSIS_BODIES_RULES[b:]
_NO_ANALYSIS_BODIES = """\
**The analysis is FI's.** FI writes experiment.py and runs it once, after all the trials: it reads its own record of the trials,
works out every number and figure the plan declares and prints the results. There is nothing of it for you to write.

"""
_IN_EACH_RUN_BODIES = (
    "FI keeps each value's own results: `table.levels(id, factor, key)` gives the number of the value of the compared setting "
    "`factor`. " + _skeleton.DERIVE_LEVEL_RULE + " A number the run gives once is one number.")


def _not_naming(lines: list[str], names: list[str]) -> list[str]:
    """``lines`` without those that hold one of ``names`` as a whole name."""
    patterns = [re.compile(r"(?<![A-Za-z0-9_])" + re.escape(n) + r"(?![A-Za-z0-9_])") for n in names]
    return [line for line in lines if not any(p.search(line) for p in patterns)]


class RunChecksMixin:
    """Methods of :class:`core.engine.Engine`; see the module docstring."""

    # ---- a reported result is computed --------------------------------------------------------------------------------

    def _typed_result_exempt(self, state: Any) -> set[str]:
        """Names the plan fixes (its fixed settings, the grid's settings, what each run compares, the thresholds): echoed back,
        not results."""
        protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        design = state.get("design") if isinstance(state.get("design"), dict) else {}
        return typed_result_exempt(protocol, design)

    def _typed_results_in_simulation(self, state: Any) -> tuple[Path, list[_typed.TypedResult]]:
        path = self.quest_root / "code" / _split_run.SIMULATE_NAME  # type: ignore[attr-defined]
        if not path.is_file():
            return path, []
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return path, []
        return path, _typed.typed_results(text, path.name, exempt=self._typed_result_exempt(state))

    def _typed_counter(self, text: str) -> int:
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        record = _read_json(self.fi_dir / _COUNTER)  # type: ignore[attr-defined]
        return int(record.get("used") or 0) if record.get("sha") == sha else 0

    def _save_typed_counter(self, text: str, used: int) -> None:
        try:
            self.fi_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[attr-defined]
            (self.fi_dir / _COUNTER).write_text(  # type: ignore[attr-defined]
                json.dumps({"sha": hashlib.sha256(text.encode("utf-8")).hexdigest(), "used": used}), encoding="utf-8")
        except OSError:
            pass

    async def _results_from_computation(self, state: Any) -> bool:
        """Send a simulation that returns numbers typed into its code back to compute them, then leave out what is still
        typed in. ``True`` when the simulation was rewritten. The left-out quantities are this pass's alone: the record of
        an earlier pass goes first."""
        record_path = self.quest_root / "needs" / TYPED_RECORD  # type: ignore[attr-defined]
        simulate = self.quest_root / "code" / _split_run.SIMULATE_NAME  # type: ignore[attr-defined]
        try:
            sha = hashlib.sha256(simulate.read_bytes()).hexdigest() if simulate.is_file() else ""
        except OSError:
            sha = ""
        # Asked again for every later text of the script (a gate's repair, a repair of the run, a new round), never for
        # one that was read already: its answer (the left-out quantities and their record) stands.
        if sha and getattr(self, "_typed_checked_sha", None) == sha:
            return False
        record_path.unlink(missing_ok=True)
        self._typed_result_keys: set[str] = set()
        path, found = self._typed_results_in_simulation(state)
        if not found:
            self._typed_checked_sha = sha
            return False
        rewrote = False
        written: str | None = None  # the text a try of this pass wrote and no run has used yet
        text = path.read_text(encoding="utf-8")
        used = self._typed_counter(text)
        while found and used < TYPED_RESULT_REPAIRS:
            used += 1
            self._log.warning(  # type: ignore[attr-defined]
                "[execute] %s returns numbers typed into the code (%s); asking for them to be computed (%d of %d)",
                path.name, "; ".join(f.says() for f in found[:4]), used, TYPED_RESULT_REPAIRS)
            earlier = path.read_text(encoding="utf-8") if written is not None else ""
            wrote = await self._repair_typed_results(state, path, found)
            rewrote = wrote or rewrote
            text = path.read_text(encoding="utf-8")
            if written is not None and wrote and earlier and earlier != text:
                # the version the first try wrote was replaced by this one before any run of it
                await self._keep_overwritten_try(path, used - 1, earlier, "typed-results repair replaced before it ran: "
                                                 "a later try wrote over it")
            written = text if wrote else written
            self._save_typed_counter(text, used)
            path, found = self._typed_results_in_simulation(state)
        self._typed_checked_sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""
        if not found:
            return rewrote
        keys = sorted({f.key for f in found})
        self._typed_result_keys = set(keys)
        note = _typed.plain_note(keys, found)
        try:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(_typed.record(keys, found), indent=1), encoding="utf-8")
        except OSError as exc:
            self._log.warning("[execute] could not write needs/%s (%r)", TYPED_RECORD, exc)  # type: ignore[attr-defined]
        self._log.warning(  # type: ignore[attr-defined]
            "[execute] %s The paper does not use %s and says so.", note,
            "it" if len(keys) == 1 else "them")
        return rewrote

    async def _keep_overwritten_try(self, path: Path, number: int, text: str, message: str) -> None:
        """Keep a version written into ``code/`` and overwritten before any run, on a side reference of the folder's git
        history. Best effort: never changes what the check does."""
        try:
            from . import code_project as _project

            code_dir = self.quest_root / "code"  # type: ignore[attr-defined]
            rel = path.relative_to(code_dir).as_posix()
            await asyncio.to_thread(_project.keep_refused, self.quest_root, f"typed-{path.stem}-{number}",  # type: ignore[attr-defined]
                                    {rel: text}, message, log=self._log)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 -- the record is a convenience; the check goes on whatever happens to it
            pass

    async def _repair_typed_results(self, state: Any, path: Path, found: list[_typed.TypedResult]) -> bool:
        """ONE repair of the simulation: kept only if it parses, keeps what FI reads from it, and has fewer typed-in
        results than before."""
        import ast

        from . import engine as _e
        from .static_checks import reply_script

        code = path.read_text(encoding="utf-8")
        prompt = self._prompts["execute_reflect"].substitute(  # type: ignore[attr-defined]
            topic_block=self._topic_block(), own_failure_block="",
            previous_code=code, returncode="(not run yet)", stdout_tail=_typed.directive(found), stderr_tail="",
            duration_s="0.00", figures_count="0", result_json_present="no (not run yet)",
            reflect_history_block=_e._format_reflect_history([]),
            design_block=json.dumps(state.get("design") or {}, indent=2), clarify_block=_e._format_clarify(state),
        )
        try:
            text = await self._chat(prompt, node="execute_reflect")  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 -- a repair is best-effort
            self._log.warning(  # type: ignore[attr-defined]
                "[execute] the call to compute the typed-in results failed (%r); keeping %s as written", exc, path.name)
            return False
        new_code, parsed = reply_script(self, text, code, path.name)
        try:
            ast.parse(new_code)
            usable = bool(new_code.strip()) and all(mark in new_code for mark in _typed.KEEP_MARKS if mark in code)
        except (SyntaxError, ValueError):
            usable = False
        if not usable:
            self._log.warning(  # type: ignore[attr-defined]
                "[execute] the rewrite of %s is not the same simulation with its results computed; keeping it as written",
                path.name)
            return False
        left = _typed.typed_results(new_code, path.name, exempt=self._typed_result_exempt(state))
        if len(left) >= len(found):
            self._log.warning(  # type: ignore[attr-defined]
                "[execute] the rewritten %s still returns %d number(s) typed into the code; keeping it as written",
                path.name, len(left))
            return False
        package_was = self._package_snapshot()  # type: ignore[attr-defined]
        path.write_text(new_code, encoding="utf-8")
        if await self._simulation_kept_or_back(state, path, code, package_was, "execute"):  # type: ignore[attr-defined]
            return False
        self._log.info(  # type: ignore[attr-defined]
            "[execute] rewrote %s so its results are computed (%d typed-in left): %s", path.name, len(left),
            str(parsed.get("patch_summary") or "no summary")[:120])
        return True

    #: The most times the oracle gate and the typed-results check hand the simulation to each other in one pass.
    TYPED_GATE_ROUNDS = 3

    async def _typed_results_stable(self, state: Any, py: Any, env: Any, seed_path: Path,
                                    oracle_code: str | None) -> tuple[str | None, dict[str, Any] | None]:
        """After an oracle repair rewrote the simulation: read the text it left for typed-in results, and when that repair
        rewrote it again run the oracle gate on the result, and read what that left, until the text is one the check has
        read (each step is bounded by its own budget per text). ``(the repaired code for the state, None)``; a text still
        unread when the rounds are spent is not run: ``(code, the quest's stop)``."""
        for _ in range(self.TYPED_GATE_ROUNDS):
            if not await self._results_from_computation(state):
                return oracle_code, None  # the text is read: nothing to rewrite, or nothing it could rewrite
            again = await self._oracle_gate(state, py, env, seed_path)  # type: ignore[attr-defined]
            oracle_code = again if again is not None else seed_path.read_text(encoding="utf-8")
            if (back := self._returned_stop()) is not None:  # type: ignore[attr-defined]
                return oracle_code, back
            self._check_equation_labels(state)  # type: ignore[attr-defined]
            self._check_code_layout(state)  # type: ignore[attr-defined]
        if self._typed_text_unread(seed_path):
            text = ("the simulation kept being rewritten by the known-answer checks' repair and by the repair of its typed-in "
                    "results, and the text FI would run was not checked for typed-in results")
            return oracle_code, self._stop_before_run(text, "not_run")
        return oracle_code, None

    def _typed_text_unread(self, seed_path: Path) -> bool:
        try:
            sha = hashlib.sha256(seed_path.read_bytes()).hexdigest() if seed_path.is_file() else ""
        except OSError:
            return True
        return bool(sha) and getattr(self, "_typed_checked_sha", None) != sha

    def _left_out_quantities(self) -> set[str]:
        """The quantities this pass's analysis and results must not use (still typed into the code after the repairs)."""
        typed = getattr(self, "_typed_result_keys", None)
        if typed is None:
            # A fresh process (a resume at a later node): the pass that left them out wrote its record, which is what stands.
            from . import result_checks as _checks

            return set(_checks.left_out_by_record(self.quest_root))  # type: ignore[attr-defined]
        pilot = {str(d.get("metric")) for d in _estimate.read_pilot_record(self.quest_root).get("left_out") or []  # type: ignore[attr-defined]
                 if isinstance(d, dict) and d.get("metric")}
        from . import trial_checks as _trial_checks

        return set(typed) | self._result_check_keys() | pilot | set(_trial_checks.set_aside(self.quest_root))  # type: ignore[attr-defined]

    def _without_typed_results(self, result_json: Any) -> Any:
        """``result_json`` without the left-out quantities and the per-trial lists FI's frame writes beside each of them
        (core/typed_results.py ``with_trial_keys``), which hold the same values; a name that is a result of the frozen plan
        in its own right is kept."""
        keys = self._left_out_quantities()
        if not keys or not result_json:
            return result_json
        frozen = _frozen.load(self.quest_root) or {}  # type: ignore[attr-defined]
        # a record that no longer matches its own hash names no result of its own: every per-trial list goes
        protocol: dict[str, Any] = (frozen["protocol"] if isinstance(frozen.get("protocol"), dict)
                                    and not frozen.get("problem") else {})
        plan_ids = {str(m.get("id")) for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("id")}
        return _typed.strip_keys(result_json, _typed.with_trial_keys(keys, plan_ids))

    def _lines_without_left_out(self, lines: list[str]) -> tuple[list[str], int, list[str]]:
        """``lines`` without those that name a left-out quantity: the kept lines, how many were taken out, and the names."""
        keys = sorted(self._left_out_quantities())
        kept = _not_naming(lines, keys)
        return kept, len(lines) - len(kept), keys

    def _taken_out_note(self, dropped: int, keys: list[str], where: str) -> str:
        """The plain note that says how many lines of ``where`` were taken out, and why."""
        names = ", ".join(f"`{k}`" for k in keys)
        return (f"[FI NOTE] {dropped} line(s) of the run's {where} that name {names} were taken out: "
                f"{'that quantity was' if len(keys) == 1 else 'those quantities were'} left out of the results "
                "(typed into the code, or failed a check of what ran) and must not be used, derived from or renamed.")

    def _stdout_for_models(self, stdout: str) -> str:
        """What a model may read of a run's output: the output without its ``RESULT_JSON`` line (the verified results reach a
        model once, as FI's accepted projection of them, with the left-out quantities taken out) and without any line that
        names a left-out quantity, with a plain note saying what was taken out and why. A bare left-out value is replaced
        too. The raw output stays in the records (``.fi/last_run_stdout.txt``)."""
        text = stdout or ""
        lines = text.splitlines()
        body = [line for line in lines if not line.lstrip().startswith("RESULT_JSON:")]
        kept, dropped, keys = self._lines_without_left_out(body)
        notes: list[str] = []
        if len(body) != len(lines):
            notes.append("[FI NOTE] The run's RESULT_JSON line is not repeated here: the results block is FI's accepted "
                         "projection of the results, and the only place to read them.")
        if dropped:
            notes.append(self._taken_out_note(dropped, keys, "output"))
        # the results whose printed numbers the trials contradict (core/result_checks.py ``recorded_instead``)
        from .result_checks import replaced_names

        if (wrong := sorted(replaced_names(self.quest_root))) and len(right := _not_naming(kept, wrong)) < len(kept):  # type: ignore[attr-defined]
            notes.append(f"[FI NOTE] {len(kept) - len(right)} line(s) of the run's output that name "
                         + ", ".join(f"`{n}`" for n in wrong) + " were taken out: the script printed numbers there that the trials "
                         "contradict. The results block holds FI's own values.")
            kept = right
        out = "\n".join([*kept, *notes]) if notes else text
        return self._withhold_left_out_values(out)

    def _stderr_for_models(self, stderr: str) -> str:
        """What a model may read of a run's error output: every line except those that name a left-out quantity (the
        traceback and the rest stay readable), with a plain note saying how many were taken out. A bare left-out value is
        replaced too."""
        text = stderr or ""
        lines = text.splitlines()
        # FI's analysis (core/analysis_frame.py) says each step as it begins it: only the last one (what was running when it
        # stopped) is the model's to read.
        from .analysis_frame import RUN_MARK, STEP_MARK

        steps = [i for i, line in enumerate(lines) if line.startswith(STEP_MARK)]
        runs = {i for i, line in enumerate(lines) if line.startswith(RUN_MARK)}  # the run's id: FI's, never the model's
        if len(steps) > 1 or runs:
            lines = [line for i, line in enumerate(lines) if i not in set(steps[:-1]) | runs]
            text = "\n".join(lines)
        # FI's own messages in the error output (why a run was refused: "FI ran no trial successfully: ...", "FI's run gave
        # a result that is not usable: ...") name a quantity to say what to repair; they are FI's diagnosis, not a value the
        # script printed, so they stay. Only what the script itself printed is filtered (and any bare value, below).
        kept: list[str] = []
        dropped, keys = 0, []
        for line in lines:
            if line.lstrip().startswith(("FI ", "FI's ", "[FI")):
                kept.append(line)
                continue
            ok, gone, keys = self._lines_without_left_out([line])
            kept.extend(ok)
            dropped += gone
        if not dropped:
            return self._withhold_left_out_values(text)
        out = "\n".join([*kept, self._taken_out_note(dropped, keys, "error output")])
        return self._withhold_left_out_values(out)

    def _keep_raw_stdout(self, stdout: str) -> None:
        """The run's output exactly as it was, for the records (no model reads it)."""
        try:
            path = self.fi_dir / "last_run_stdout.txt"  # type: ignore[attr-defined]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text((stdout or "")[-200000:], encoding="utf-8")
        except OSError as exc:
            self._log.warning("[execute] could not keep the run's raw output (%r)", exc)  # type: ignore[attr-defined]

    def _note_typed_values(self, raw_result_json: Any) -> None:
        """The values of the quantities left out for being typed into the code, kept in this pass's record so the writer's
        text can be checked for quoting one (core/typed_numbers.py). Nothing is added when none was left out."""
        from . import result_checks as _checks

        keys = self._typed_result_keys if getattr(self, "_typed_result_keys", None) is not None else set()
        if not keys or not raw_result_json:
            return
        path = self.quest_root / "needs" / TYPED_RECORD  # type: ignore[attr-defined]
        record = _read_json(path)
        if not record:
            return
        record["removed_values"] = _checks._values_left_out(raw_result_json, set(keys))
        try:
            path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        except OSError as exc:
            self._log.warning("[execute] could not write needs/%s (%r)", TYPED_RECORD, exc)  # type: ignore[attr-defined]

    # ---- a result that did not change is recorded as observed ----------------------------------------------------------

    def _record_no_difference(self, note: str | None) -> None:
        """Every setting gave the same numbers and the code does read the settings (core/flat_output.py): the observation is
        kept in ``needs/NO_DIFFERENCE_OBSERVED.json`` (this run's alone) for the analysis and the writer. A run without one
        removes an earlier run's record."""
        path = self.quest_root / "needs" / NO_DIFFERENCE_RECORD  # type: ignore[attr-defined]
        if not note:
            path.unlink(missing_ok=True)
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"note": note}, indent=1), encoding="utf-8")
        except OSError as exc:
            self._log.warning("[execute] could not write needs/%s (%r)", NO_DIFFERENCE_RECORD, exc)  # type: ignore[attr-defined]

    def _no_difference_note(self) -> str:
        """For the analysis and the writer: a study whose numbers did not change with its settings, said as an observation
        (never as proof of no effect, and never as a broken simulation). Empty when there is none."""
        record = _read_json(self.quest_root / "needs" / NO_DIFFERENCE_RECORD)  # type: ignore[attr-defined]
        note = record.get("note") if isinstance(record, dict) else None
        if not isinstance(note, str) or not note.strip():
            return ""
        return (f"Observed: {note} Report it as stated here, not as an effect the study found; do not call the "
                "simulation broken, and do not claim that the setting can have no effect in general.")

    # ---- the note for the writer ---------------------------------------------------------------------------------------

    def _withhold_left_out_values(self, text: str) -> str:
        """``text`` (a note a model reads) with any number written precisely enough to be recognised that equals a value of a
        quantity left out of the results replaced by plain words: a note that says why a quantity is out never repeats it."""
        values: list[float] = []
        for name in (TYPED_RECORD, "RESULT_CHECK.json"):
            removed = _read_json(self.quest_root / "needs" / name).get("removed_values")  # type: ignore[attr-defined]
            if isinstance(removed, dict):
                values += [float(v) for vs in removed.values() if isinstance(vs, list) for v in vs
                           if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not values:
            return text

        def swap(m: re.Match[str]) -> str:
            token = m.group(0)
            if not _carries_enough_precision(token):
                return token
            number = float(token)
            return "(a value that is not given)" if any(abs(number - v) <= 1e-9 * max(1.0, abs(v)) for v in values) else token

        return re.sub(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w])", swap, text)

    def _run_checks_note(self) -> str:
        """For the writer: quantities left out because they were typed into the code, and a run FI made smaller to fit the
        time allowed, so the paper says so."""
        parts: list[str] = []
        record = _read_json(self.quest_root / "needs" / TYPED_RECORD)  # type: ignore[attr-defined]
        note = record.get("note")
        if isinstance(note, str) and note.strip():
            names = ", ".join(f"`{k}`" for k in record.get("removed_quantities") or [])
            parts.append(f"{self._withhold_left_out_values(note)} Do not report, describe or quote any value for {names or 'them'}: say plainly, in the "
                         "discussion, that this quantity was not computed by the simulation and is left out.")
        if checked := self._result_checks_note():  # type: ignore[attr-defined]  # core/result_checks.py
            parts.append(self._withhold_left_out_values(checked))
        if static := self._static_checks_note():  # type: ignore[attr-defined]  # core/static_checks.py
            parts.append(static)
        from . import code_review as _code_review

        now = _code_review.version(self.quest_root / "code")  # type: ignore[attr-defined]
        for p in self._cannot_repair_problems():  # type: ignore[attr-defined]  # core/engine.py
            if _stop_power.may_stop(p.get("source")):
                continue
            if p.get("code_version") and p["code_version"] != now:
                # The code was repaired again after this was found, and no check looked at it again.
                parts.append(f"FI's checks of an earlier version of the code found this: {p['text']}. The code was "
                             "repaired again after that and this was not checked again. Say it in the discussion as "
                             "not known to be fixed, not as a fact of the results.")
                continue
            if p.get("check") == "figure_fi_fault":
                # a figure FI itself could not draw: the results stand; say it plainly and as FI's fault, not as a finding about the code
                parts.append(f"{p['text']} Say this plainly in the discussion, in these words or very close to them: the figure is "
                             "missing because of a fault of FI's own, not because of the study, and the numbers it would have "
                             "shown are in the results table. Do not describe, cite or draw conclusions from that figure.")
                continue
            if p.get("check") == "figure_pass_fault":
                parts.append(f"{p['text']}. Say this once, plainly, in the discussion: the figures' sentences were not checked by FI.")
                continue
            parts.append(f"FI's checks of the code before the run found this, and the repairs did not remove it: {p['text']}. "
                         f"It is {_stop_power.source_words(p.get('source'))}, so the run went on. Say it in the "
                         "discussion as " + ("what FI saw on a small copy of the results" if p.get("source") == _stop_power.COPY
                                              else "FI's reading of the code") + ", not as a fact of the results.")
        if observed := self._no_difference_note():
            parts.append(observed)
        if one_case := _same_option.note(self.quest_root):
            parts.append(one_case)
        if at_cut_off := _cut_off.note(self.quest_root):  # type: ignore[attr-defined]
            parts.append(at_cut_off)
        if in_steps := _value_steps.note(self.quest_root):  # type: ignore[attr-defined]
            parts.append(in_steps)
        sized = _read_json(self.quest_root / _estimate.RECORD)  # type: ignore[attr-defined]
        reduced = sized.get("reduced")
        if isinstance(reduced, dict) and reduced.get("note"):
            parts.append(f"{reduced['note']} Say this in the paper with the numbers (it is among FI's facts about this run, "
                         "given below), and write no result for what was left out.")
        over = sized.get("over_topic_limit")
        if isinstance(over, dict) and over.get("note"):
            parts.append(f"{over['note']} Say this in the paper (it is among FI's facts about this run, given below).")
        return "\n\n".join(parts)

    # ---- the frame of simulate.py (core/skeleton.py) ----------------------------------------------------------------------

    def _skeleton_frame(self, state: Any) -> str:
        """FI's frame of ``simulate.py`` for this plan, or ``""`` when the frame is off (``execution.code_skeleton``) or does not
        fit the plan (the reason is said in run.log): the model then writes the whole script as before."""
        from . import contract as _contract
        from . import skeleton as _skeleton

        if not self._frame_on():
            return ""
        design = state.get("design")
        why = _skeleton.applies(design)
        if why:
            if getattr(self, "_frame_why_logged", None) != why:  # one line, not one for every request that asks
                self._frame_why_logged = why
                self._log.info("[implement] FI writes no frame of simulate.py: %s", why)  # type: ignore[attr-defined]
            return ""
        # A quest keeps the frame it was written with (a resume, an update of FI): the frame on disk is the one used while the
        # plan has not changed; a plan that changed gets a new one.
        try:
            existing = (self.quest_root / "code" / _split_run.SIMULATE_NAME).read_text(encoding="utf-8")  # type: ignore[attr-defined]
        except (OSError, UnicodeDecodeError):
            existing = ""
        return _skeleton.frame_for(design, stochastic=_mc_error.design_repeats_trials(design),
                                   strict=_contract.from_design(design).form == "contract", existing=existing)

    def _strict_frame(self, state: Any) -> bool:
        """Whether the frame refuses a name outside its list (a plan in the contract form)."""
        from . import contract as _contract

        return _contract.from_design(state.get("design")).form == "contract"

    def _frame_on(self) -> bool:
        """Whether FI writes the frame of simulate.py, and so the analysis of a plan in the contract form: the settings
        (``execution.code_skeleton`` with ``split_analysis``, and not the agent coder), read before any code exists."""
        ex = self.config.execution  # type: ignore[attr-defined]
        return bool(ex.code_skeleton and ex.split_analysis and not self._agent_mode())  # type: ignore[attr-defined]

    def _fis_analysis_planned(self, design: Any) -> bool:
        """Whether FI will work out this plan's analysis itself (core/analysis_frame.py) once the plan is in the contract
        form: its formulas are then held, when the plan is read, to what FI can work out. Read at the plan step, before
        any code exists; with the frame off the model's own analysis computes them, and nothing of this is asked."""
        from . import skeleton as _skeleton

        return self._frame_on() and not _skeleton.applies(design)

    def _frame_variant(self, state: Any) -> str:
        """``"prompt"`` when FI writes the frame of simulate.py (the code request shows the frame first and asks for ``trial``
        beside experiment.py), else ``""``."""
        return "prompt" if self._skeleton_frame(state) else ""

    def _analysis_bodies(self, state: Any) -> list[str] | None:
        """The functions of derive.py the model is asked for when FI writes the analysis too (core/analysis_frame.py), possibly
        none; ``None`` when it does not (no frame of simulate.py, or a plan that is not in the contract form): the model then
        writes experiment.py as before. The requests below take this as their ``bodies``."""
        if not self._skeleton_frame(state):
            return None
        try:
            _analysis = importlib.import_module(f"{__package__}.analysis_frame")
        except ModuleNotFoundError as exc:
            if exc.name != f"{__package__}.analysis_frame":
                raise  # an import that fails inside the module must show in the run's log, not give the old texts
            return None
        design = state.get("design")
        if _analysis.applies(design):
            return None
        # A quest whose frame an older FI wrote keeps the analysis the model writes (the frame is not rewritten under a run).
        # Read from the frame FI writes now, not the file on disk: a changed plan gets a new frame, of this version, before
        # the reply is put into it, so the request and what is written of the reply agree.
        if _analysis.frame_problem(self._skeleton_frame(state)):
            return None
        return _analysis.body_names(_analysis.plan_of(design))

    def _bodies_kept(self, state: Any, bodies: list[str] | None, outline: dict[str, Any]) -> Any:
        """The functions of the study that already ran and passed, kept when the code step is entered again
        (core/kept_bodies.py); ``None`` when FI does not write the analysis here, or nothing ran. They are put back as they ran,
        and the model is asked only for the rest. A function stays unless the reason for the pass names it: a function the last
        run failed in, a quantity or figure a measured finding names (a number no function of derive.py makes is the
        simulation's), or a part of the plan the function reads that the design changed."""
        from . import analysis_frame as _analysis
        from . import kept_bodies as _kept

        if bodies is None:
            return None
        design = state.get("design")
        try:
            trial_reads = _kept._sha(self._scripts_built_from(state, outline)) if outline else ""  # type: ignore[attr-defined]
            _kept.snapshot(self.quest_root, design)  # type: ignore[attr-defined]
            named = {str((state.get("exec_result") or {}).get("failed_body") or "")} - {""}
            from . import engine as _e

            sends = getattr(_e, "_review_sends_the_experiment_back", None)
            said = sends(state.get("review") or {}, state) if sends else ""
            if said:
                record = _analysis.read_record(self.quest_root)  # type: ignore[attr-defined]
                named.add(_analysis.made_by(record, quantity=said) or _analysis.made_by(record, figure=said) or _kept.TRIAL)
            kept = _kept.decide(self.quest_root, design, list(bodies), trial_reads, named)  # type: ignore[attr-defined]
            written = _kept.restore(self.quest_root, kept)  # type: ignore[attr-defined]
            _kept.mark_written(self.quest_root, design, trial_reads, [b for b in bodies if b not in kept.names],  # type: ignore[attr-defined]
                               not kept.trial)
        except Exception as exc:  # noqa: BLE001 -- a record FI cannot read keeps nothing: every function is asked for as before
            self._log.warning("[implement] could not tell which functions already ran and passed (%r); all are written again", exc)  # type: ignore[attr-defined]
            return None
        if kept.names or kept.trial or kept.again:
            self._log.info("[implement] %s", _kept.say(kept))  # type: ignore[attr-defined]
        if written:
            self._log.info("[implement] put back as they ran: %s", ", ".join(written))  # type: ignore[attr-defined]
        return kept if (kept.names or kept.trial) else None

    def _keep_note(self, kept: Any) -> str:
        """The start of the code request when functions are kept: what FI keeps, and what is still asked for."""
        names = [*(["the simulation (`trial`)"] if kept.trial else []), *(f"`{n}`" for n in kept.names)]
        return ("FI keeps " + ", ".join(names) + (" exactly as it ran and passed" if len(names) == 1 else " exactly as they ran and passed")
                + ": do not write " + ("it again" if len(names) == 1 else "them again") + ", and do not change anything they use."
                + (" Leave the `# file: simulate.py` block out." if kept.trial else "")
                + " Give only the functions this request asks for.\n\n")

    def _fis_analysis_packages(self, state: Any) -> list[str]:
        """The packages FI's own analysis needs whatever the reply lists: matplotlib, when the plan declares a figure or a
        search (FI draws those itself, in fi_figures.py; a clean venv or a container has no matplotlib of its own)."""
        from . import analysis_frame as _analysis

        design = state.get("design")
        if _analysis.applies(design):
            return []
        plan = _analysis.plan_of(design)
        return ["matplotlib"] if plan["figures"] or plan["search"] else []

    def _analysis_written(self, state: Any, derive_reply: str, simulate_text: str, keep: Any = ()) -> str:
        """Write the analysis FI writes for this plan into ``code/`` (core/analysis_frame.py): ``derive.py`` with the study's
        functions from ``derive_reply`` put into FI's frame, and ``experiment.py``, ``fi_table.py``, ``fi_figures.py`` and
        ``fi_core/`` beside it. Returns the text of ``experiment.py`` (FI's)."""
        from . import analysis_frame as _analysis

        code_dir = self.quest_root / "code"  # type: ignore[attr-defined]
        code_dir.mkdir(parents=True, exist_ok=True)
        try:
            existing = (code_dir / _analysis.DERIVE_FILE).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            existing = ""
        design = state.get("design")
        text, note = _analysis.compose(design, derive_reply, existing, keep, calls=self._figure_calls_on())
        if note:
            self._log.warning("[implement] derive.py: %s", note)  # type: ignore[attr-defined]
        if text != existing:
            (code_dir / _analysis.DERIVE_FILE).write_text(text, encoding="utf-8")
        _analysis.ensure_files(code_dir, design, simulate_text)
        names = ", ".join(f"`{b}`" for b in _analysis.body_names(_analysis.plan_of(design)))
        self._log.info("[implement] FI wrote the analysis (experiment.py, the frame of derive.py and the files they use); "  # type: ignore[attr-defined]
                       "the model's part of it is %s", names or "nothing (the plan needs no function of derive.py)")
        return _analysis.EXPERIMENT

    def _keep_fis_analysis(self, state: Any) -> None:
        """Before a run, when FI writes the analysis of this quest (core/analysis_frame.py) and derive.py has FI's frame: FI's
        own files are as FI wrote them. A step that wrote other text over experiment.py (or a carried file) is undone here,
        whatever path it came by, and the run says so; the study's functions in derive.py are kept."""
        from . import analysis_frame as _analysis

        code_dir = self.quest_root / "code"  # type: ignore[attr-defined]
        if not _analysis.analysis_file(code_dir, _analysis.DERIVE_FILE) or self._analysis_bodies(state) is None:
            return
        try:
            simulate = (code_dir / _split_run.SIMULATE_NAME).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            simulate = ""
        try:
            written = _analysis.ensure_files(code_dir, state.get("design"), simulate)
        except Exception as exc:  # noqa: BLE001 -- the run then shows what is wrong with the files
            self._log.warning("[execute] FI's analysis files could not be checked: %r", exc)  # type: ignore[attr-defined]
            return
        if written:
            self._log.warning("[execute] FI wrote its own analysis files again before the run (%s): they are FI's, and "  # type: ignore[attr-defined]
                              "they differed from what FI writes for this plan", ", ".join(written))

    def _fis_stub_sendback(self, state: Any) -> dict[str, Any] | None:
        """Before anything runs, when FI writes the analysis (core/analysis_frame.py): a function of derive.py that is still
        FI's stub, for a declared quantity of a counting role (a result, a reference, a physical bound), goes to the repair
        of that function while a repair is left. A stub gives no value on any number of trials, so the long run would only
        say so; read from the file FI wrote, not guessed. ``None`` to go on (the run then lists what it did not work out)."""
        from . import analysis_frame as _analysis

        code_dir = self.quest_root / "code"  # type: ignore[attr-defined]
        if not self._analysis_on() or self._analysis_bodies(state) is None:
            return None
        if int(state.get("exec_reflect_iter") or 0) >= self.config.engine.exec_reflect_max_iterations:  # type: ignore[attr-defined]
            return None
        try:
            left = set(_analysis.stubs((code_dir / _analysis.DERIVE_FILE).read_text(encoding="utf-8")))
        except (OSError, UnicodeDecodeError):
            return None
        plan = _analysis.plan_of(state.get("design"))
        from .numeric_warnings import COUNTING_ROLES

        items = {d["id"]: d for d in plan.get("derived") or []}
        # A quantity of a counting role worked out by a formula of the plan from a stub's quantity needs the stub as well.
        counting = {i for i, d in items.items() if (d.get("role") or "result") in COUNTING_ROLES}
        needed, todo = set(counting), list(counting)
        from . import oracle_forms as _forms

        while todo:
            d = items.get(todo.pop()) or {}
            uses = [*(d.get("inputs") or []), *_forms.names(d.get("formula") or "")] if d.get("by") == "formula" else []
            for n in uses:
                if n in items and n not in needed:
                    needed.add(n)
                    todo.append(n)
        wanted = [(i, d["by"]) for i, d in items.items() if d.get("by") in left and i in needed]
        if not wanted:
            return None
        said = "; ".join(f"`{i}` is computed by no trial and no function of the study's yet (`{b}` is still FI's stub)"
                         for i, b in wanted[:4])
        self._log.warning("[execute] %s: sending derive.py back for it before the run", said)  # type: ignore[attr-defined]
        failed = self._code_review_failed_run(  # type: ignore[attr-defined]
            f"FI read derive.py before the run: {said}. Write `{wanted[0][1]}`, so the run can give the value the plan "
            "asks for.", script=_analysis.DERIVE_FILE, check="fis_stub")
        failed["exec_result"]["failed_body"] = wanted[0][1]
        return failed

    def _analysis_on(self) -> bool:
        """Whether this quest's analysis is the one FI writes: ``code/experiment.py`` holds FI's text."""
        from . import analysis_frame as _analysis

        return _analysis.is_fis_file(self.quest_root / "code" / _analysis.EXPERIMENT_FILE)  # type: ignore[attr-defined]

    def _frame_rules(self, state: Any) -> str:
        """What the code request says about the function ``trial`` when FI writes the frame, else ``""``."""
        if not self._skeleton_frame(state):
            return ""
        protocol = (state.get("design") or {}).get("protocol")
        names = ", ".join(f"`{i}`" for i in _skeleton.declared_ids(protocol))
        more = ""
        if isinstance(protocol, dict) and isinstance(protocol.get("optimisation"), dict):
            more += ("- This study searches for the best design: `cell` is ONE design (every setting by name), and `ctx.kind` says "
                     "what FI asks for (`\"search\"`: a design the search tries; `\"scan\"`: a row of the coarse scan; "
                     "`\"check\"`: a case of a check). The objective and every constrained quantity are results: return them by "
                     "name. `trial` never searches, optimises or loops over designs: one call computes one design.\n")
        inside_map = _in_run.of_study(protocol) or {}
        inside = list(inside_map)
        if inside:
            more += (f"- `cell[\"{inside[0]}\"]`" + (" and the others of " + ", ".join(f"`{n}`" for n in inside[1:]) if inside[1:] else "")
                     + " compared inside each run are the LIST of their values, not one value: use every value of it. Give a "
                     "result per value with `out.each(\"name\", {value: number})` (or a list in the order of the values when one "
                     "thing is compared), a number for EVERY value (NaN or None where the result does not exist for one). A "
                     "number the run gives once (fitted across all the values) is returned as a number. "
                     + "Key a mapping " + _in_run.key_forms(_in_run.level_cells(inside_map)) + ". "
                     + _in_run.one_number_rule(protocol) + "\n")
        if getattr(_optimise_search.study_grid(protocol), "sub_studies", None):
            more += ("- The study has sub-studies: a `cell` holds every setting; those the sub-study does not vary are at the value "
                     "it holds.\n")
        from . import oracle_check as _oracle

        if any(_oracle.case_of(o) is not None for o in _oracle.declared(protocol)):
            more += ("- `ctx.kind` is `\"check\"` when FI calls `trial` on the case of one of the plan's checks. "
                     + _oracle.CHECK_READS_RULE + "\n")
        silent = _skeleton.case_less_checks(protocol)
        if silent:
            more += ("- The plan's check(s) " + ", ".join(f"`{n}`" for n in silent) + " name no case FI can run: also give the "
                     "function `oracle()` (no arguments) that returns the numbers those checks measure, by name, computed with the "
                     "same simulation code.\n")
        more += ("- Only when one call can compute every trial of a setting at once (vectorised code): give `trial_batch(cell, ctx)` "
                 "instead of `trial`. It returns a list with one result for each seed in `ctx.seeds`, in that order "
                 "(`ctx.results()` gives them ready, `ctx.rngs()` one generator per seed); FI checks the length and the order.\n")
        lead = ("FI writes the frame of simulate.py (the entry point, the seed, the thresholds). In the `# file: simulate.py` block "
                "give ONLY the function `trial(cell, ctx)` and the imports and helper functions it needs.\n")
        return (
            lead +
            "- The frame already imports `TrialResult` and `Ctx`: add no import of `fi_frame`.\n"
            "- `cell[\"name\"]`: the settings, read by name.\n"
            "- `ctx.rng`: the random generator FI seeded for this trial. Draw every random number from it. `ctx.seed` is the "
            "same seed as an integer for a library that wants one; `ctx.trial` is the trial's number; `ctx.thresholds` holds the "
            "plan's thresholds.\n"
            f"- Return the results the plan declares, by name ({names}; a proportion may be returned as `<name>_count` and "
            "`<name>_total`): `out = TrialResult()`, `out[\"name\"] = value`, `return out`. The frame lists in RESULTS every name "
            "`trial` may return (the plan's results, the names of a `known_value`, the names a check's `measure` uses, "
            "`why_missing`); " + ("a name outside that list fails EVERY trial with `UnknownResult`, so keep any other number in "
                                  "a local variable" if self._strict_frame(state) else "any other name is kept as a diagnostic, "
                                  "not as a result of the plan") + ".\n"
            "- A quantity the method cannot give at this setting (it diverged, there is no crossing in the range) is `None`, with "
            "the reason in `out[\"why_missing\"] = {\"name\": \"reason\"}`, never a stand-in number (0, -1, a bound). A trial whose "
            "code fails raises an exception with the reason instead of returning a made-up value. `trial` writes no files, "
            "prints no results and keeps no state between calls.\n"
            "- A cut-off that decides something (what counts as an overload, a success) is read from `ctx.thresholds`, never "
            "written into the code as a number of its own.\n"
            "- When a protocol metric is a mean over the trials a proportion counts (`\"given\": \"p_overload\"`), also set, under "
            "that proportion's own id, 1 (this trial is in the subset) or 0 for EVERY trial, and the value being averaged under "
            "the mean metric's own id: FI picks the subset trial by trial from its own record.\n"
            "- When a protocol metric has a `known_value`, set, under EXACTLY the names it gives (`estimate`, `standard_error`, "
            "the two ends of `interval`), the trial's own estimate and its own uncertainty, computed from that trial's data, on "
            "the scale of the true value; never whether the interval covered the truth (FI counts that itself). Where a trial has "
            "no estimate it raises with the reason, unless the metric's `undefined_when` names that setting.\n"
            "- A check of the plan that names a `case` and a `measure` is run by FI: it calls `trial` on that case and computes "
            "the `measure` (one returned name, or a formula of them) from the result, so `trial` must return every name a "
            "`measure` uses, computed by the real simulation (never a check's number already worked out in another form).\n"
            "- Each equation of the design's `model` whose `role` is `generates` carries its id in a comment (`# E1`) on or above "
            "the code that computes it (in simulate.py, or in the model's package when the code has one).\n" + more + "\n")

    def _frame_note(self, state: Any) -> str:
        """The start of the code request when FI writes the frame, else ``""``: what to give for simulate.py, and the frame FI
        writes around it."""
        if not self._frame_variant(state):
            return ""
        return (self._frame_rules(state)
                + "FI's frame of simulate.py, as FI writes it around your function (you write none of it and change none of it):\n\n"
                + "```python\n" + self._skeleton_frame(state).rstrip("\n") + "\n```\n\n")

    def _frame_protocols(self, state: Any, search: bool, inside: dict[str, Any], bodies: Sequence[str] | None = None) -> str:
        """The two-script contract of the code request when FI writes the frame, else ``""``: the experiment.py parts of the
        protocol texts, with nothing that asks simulate.py for an entry point, a seed or a loop (those are the frame's).
        ``bodies`` (see :meth:`_analysis_bodies`): FI writes experiment.py too; the request then has the rules of the
        functions of derive.py in place of the rules of the analysis."""
        if not self._frame_variant(state):
            return ""
        from . import engine as _e

        if bodies is not None:
            return self._frame_protocols_bodies(state, search, inside, bodies)
        split = _e._with_extremes_rule(_e._SPLIT_PROTOCOL, self._protocol_block(state))  # type: ignore[attr-defined]
        analysis = split[split.index("**experiment.py is the analysis.**"):split.index("If an outline is given")]
        head = ("## The experiment is two scripts, and FI runs the trials (execution.split_analysis is on)\n\n"
                "FI itself runs every trial and keeps their record, so the record of what ran is never the simulation's own "
                "statement. Reply with the fenced Python blocks the output format names: `# file: simulate.py` (the function "
                "`trial`, as the start of this request says), then `# file: experiment.py`, then the `DEPS:` line.\n\n")
        outline = ("If an outline is given, it describes the whole experiment as one program: put the code of one trial in "
                   "`trial` and the statistics, figure and `RESULT_JSON` code in experiment.py, keeping every name and "
                   "signature of the outline's functions that you keep. simulate.py holds no loop over settings or trials and no "
                   "main: the frame has them, so leave out whatever of the outline does that.\n")
        block = head + analysis + outline
        if self.config.execution.background_jobs:  # type: ignore[attr-defined]
            block += _e._CLUSTER_PROTOCOL
        if search:
            block += ("\n## This study is a search for the best design, and FI runs the search (the plan's `optimisation` block)\n\n"
                      "FI, not the scripts, searches for the design that makes the objective as low or as high as possible: it "
                      "decides which design to try next, runs one trial of the simulation for each, counts every call against the "
                      "plan's evaluation budget and keeps the record. The rules above still hold, with these differences:\n"
                      + _e._SEARCH_PROTOCOL[_e._SEARCH_PROTOCOL.index("- experiment.py does not read `FI_TRIALS` for the search."):])
        if inside:
            block += ("\n**What each run compares inside it** (`protocol.in_each_run`: "
                      + ", ".join(f"`{k}`" for k in inside) + "). These are not settings of their own: every run goes through ALL "
                      "their values together, on the same random numbers.\n"
                      + _e._IN_EACH_RUN_PROTOCOL[_e._IN_EACH_RUN_PROTOCOL.index("In FI_TRIALS each setting is followed"):])
            rule = _in_run.one_number_rule((state.get("design") or {}).get("protocol"))
            block += f"\n{rule}\n" if rule else ""
        return block

    def _figure_calls_on(self) -> bool:
        """Whether the quest's figure functions are given FI's drawing calls (a frame of version 5), as :func:`core.skeleton.
        reflect_derive` decides it for a repair: a quest whose runtime or frame an older FI wrote keeps drawing on ``fig.axes``;
        one with no runtime yet is written with this version's."""
        code_dir = self.quest_root / "code"  # type: ignore[attr-defined]
        have = _skeleton.quest_frame_version(code_dir)
        if have:
            return have >= _skeleton.VERSION
        try:
            framed = _skeleton.frame_version((code_dir / _split_run.SIMULATE_NAME).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            framed = None
        return framed is None or framed >= _skeleton.VERSION

    def _frame_protocols_bodies(self, state: Any, search: bool, inside: dict[str, Any], bodies: Sequence[str]) -> str:
        """:meth:`_frame_protocols` when FI writes the analysis: the functions of derive.py are the model's only other task."""
        from . import engine as _e

        names = ", ".join(f"`{b}`" for b in bodies)
        asked = (f"then `# file: derive.py` (only {names}), " if bodies else "")
        head = ("## The experiment is a simulation and an analysis, and FI writes both around your code (execution.split_analysis is on)\n\n"
                "FI itself runs every trial and keeps their record, so the record of what ran is never the simulation's own "
                "statement. Reply with the fenced Python blocks the output format names: `# file: simulate.py` (the function "
                f"`trial`, as the start of this request says), {asked}then the `DEPS:` line.\n\n")
        block = head + (analysis_bodies_rules(self._figure_calls_on()) if bodies else _NO_ANALYSIS_BODIES)
        block += ("If an outline is given, it describes the experiment as one program: put the code of one trial in `trial`"
                  + (" and the code of the quantities and figures in the functions of derive.py" if bodies else "")
                  + ", keeping every name and signature of the outline's functions that you keep. simulate.py holds no loop over "
                  "settings or trials and no main: the frame has them, so leave out whatever of the outline does that. FI "
                  "writes experiment.py, so leave out the statistics, the figures' files and the printed results too.\n")
        if self.config.execution.background_jobs:  # type: ignore[attr-defined]
            block += _cluster_bodies()
        if search:
            block += ("\n## This study is a search for the best design, and FI runs the search (the plan's `optimisation` block)\n\n"
                      "FI, not the scripts, searches for the design that makes the objective as low or as high as possible: it "
                      "decides which design to try next, runs one trial of the simulation for each, counts every call against the "
                      "plan's evaluation budget and keeps the record. FI also draws the search's own figures (the best objective "
                      "found so far against the evaluation number, the baseline against the best design, the coarse scan) and "
                      "reports the best design, the baseline, the improvement and FI's check of the best design at finer "
                      "settings from its own record, so you write none of that.\n")
        if inside:
            block += ("\n**What each run compares inside it** (`protocol.in_each_run`: "
                      + ", ".join(f"`{k}`" for k in inside) + "). These are not settings of their own: every run goes through ALL "
                      "their values together, on the same random numbers. " + _IN_EACH_RUN_BODIES + "\n")
            rule = _in_run.one_number_rule((state.get("design") or {}).get("protocol"))
            block += f"{rule}\n" if rule else ""
        return block

    def _frame_template(self, state: Any, tmpl: Any, bodies: Sequence[str] | None = None) -> Any:
        """The code-writing template with what contradicts the frame taken out (``tmpl`` itself when there is no frame): the
        rules of the single script about seeding, pilots, the oracle run and the one-block reply, and the reply format."""
        import string as _string

        if not self._frame_variant(state):
            return tmpl
        return _string.Template(frame_template_text(tmpl.template, bool(self.config.execution.background_jobs), bodies,
                                                    self._figure_panels(state, bodies), self._figure_calls_on()))  # type: ignore[attr-defined]

    def _figure_panels(self, state: Any, bodies: Sequence[str] | None) -> dict[str, int] | None:
        """The panels FI makes for each figure body the request asks for (``figure_<id>`` to the plan's count), else ``None``."""
        if not bodies:
            return None
        from . import analysis_frame as _analysis

        try:
            figures = _analysis.plan_of(state.get("design"))["figures"]
            return {f"figure_{i}": int(f["panels"]) for i, f in figures.items() if f"figure_{i}" in bodies} or None
        except Exception:  # noqa: BLE001 -- a plan FI cannot read gives the request as before, without the statement
            return None

    def _frame_outline_template(self, state: Any, tmpl: Any, bodies: Sequence[str] | None = None) -> Any:
        """The outline request with what contradicts the frame taken out (``tmpl`` itself when there is no frame): the outline
        lists `trial` and its helpers for simulate.py (and the analysis for experiment.py), never an entry point, a loop over
        settings or trials, or a main of the simulation, which are the frame's."""
        import string as _string

        if not self._frame_variant(state):
            return tmpl
        return _string.Template(frame_outline_text(tmpl.template, bodies))
    def _frame_outline(self, state: Any, outline: dict[str, Any]) -> dict[str, Any]:
        """The outline without the entry points of simulate.py (``run_trial``, ``run_cell``, ``oracle``): their signatures are
        the frame's, not the model's. ``outline`` itself when there is no frame."""
        import ast as _ast

        if not self._frame_variant(state) or not isinstance(outline, dict):
            return outline
        out = dict(outline)
        gone = {"run_trial", "run_cell", "oracle"}
        if isinstance(out.get("functions"), list):
            out["functions"] = [f for f in out["functions"] if not (isinstance(f, dict) and f.get("name") in gone)]
        scaffold = out.get("scaffold")
        if isinstance(scaffold, str):
            try:
                tree = _ast.parse(scaffold)
            except SyntaxError:
                return out
            lines = scaffold.splitlines(keepends=True)
            drop = [n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name in gone]
            for n in sorted(drop, key=lambda n: -n.lineno):
                del lines[n.lineno - 1:n.end_lineno]
            out["scaffold"] = "".join(lines)
        return out

    def _heal_frame(self, state: Any) -> bool:
        """Write the ``RESULTS`` line of the frame in the quest's simulate.py again when it is short of the names a trial may return
        now (:func:`core.skeleton.heal_results`): a quest resumed after its code was written keeps the frame it was written with,
        and a repair that puts functions into that file is compared with it. Only that line changes, and only for the same plan.
        Returns whether the file was written."""
        from . import skeleton as _skeleton

        design = state.get("design") if isinstance(state, dict) else None
        if not isinstance(design, dict) or not self._frame_on() or _skeleton.applies(design):
            return False
        path = self.quest_root / "code" / _split_run.SIMULATE_NAME  # type: ignore[attr-defined]
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False
        if not _skeleton.has_frame(text):
            return False
        healed = _skeleton.heal_results(text, design, stochastic=_mc_error.design_repeats_trials(design),
                                        strict=self._strict_frame(state))
        if healed == text:
            return False
        if self._study_results_recorded():  # type: ignore[attr-defined]
            # A trial is recorded: the file's text is part of what the run's keys and records were made from, so it is not changed.
            if not getattr(self, "_frame_older_said", False):
                self._frame_older_said = True
                self._log.info("[implement] simulate.py: its frame is older than the plan's list of names a trial may return; "  # type: ignore[attr-defined]
                               "left as it is, because trials of the study are already recorded")
            return False
        import os

        temp = path.with_name(path.name + ".fi-tmp")
        temp.write_text(healed, encoding="utf-8")
        os.replace(temp, path)
        self._log.info("[implement] simulate.py: the frame's list of names a trial may return was written again "  # type: ignore[attr-defined]
                       "(it now holds the names FI's checks read from a trial)")
        return True

    def _framed(self, state: Any, simulate_code: str) -> str:
        """The text of ``simulate.py`` once the model's reply is put into FI's frame (and ``fi_frame.py`` written beside it);
        the reply itself when there is no frame or the reply is a whole simulation of its own."""
        from . import skeleton as _skeleton

        frame = self._skeleton_frame(state)
        if not frame or not simulate_code.strip():
            return simulate_code
        code_dir = self.quest_root / "code"  # type: ignore[attr-defined]
        try:
            previous = (code_dir / _split_run.SIMULATE_NAME).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            previous = ""
        text, note = _skeleton.compose(frame, simulate_code, previous)
        if note:
            # what was left out of the reply is information; a refusal is a warning
            (self._log.info if note.startswith("left out") else self._log.warning)(  # type: ignore[attr-defined]
                "[implement] simulate.py: %s", note)
        if _skeleton.has_frame(text):
            # The runtime is written whenever the file imports it, so a changed frame is never met as a missing module; a quest
            # whose frame an older FI wrote keeps the runtime that frame was written with.
            code_dir.mkdir(parents=True, exist_ok=True)
            _skeleton.ensure_runtime(code_dir, text)
            problem = _skeleton.frame_intact(frame, text)
            if problem:
                # the run then says what changed and the simulation is repaired; the file keeps FI's frame, never the damaged one
                healed, lost = _skeleton.heal_ex(frame, text)
                if lost:  # the reply's own function could not be kept either: say that too
                    problem += f"; the reply's function `trial` could not be used either: {lost}"
                text = _skeleton.refuse(healed, problem)
            else:
                self._log.info("[implement] simulate.py is FI's frame with the model's trial function")  # type: ignore[attr-defined]
        return text

    def _level_rule(self, state: Any, simulate: Any) -> str:
        """FI's one rule for a result compared inside each run (:func:`core.skeleton.level_rule`) when simulate.py has FI's
        frame, else ``""``; a repair of a failed run says it only when a failure is of that kind."""
        from . import skeleton as _skeleton

        try:
            source = Path(simulate).read_text(encoding="utf-8")
        except (OSError, TypeError, ValueError, UnicodeDecodeError):
            return ""
        return _skeleton.level_rule(self._protocol_block(state), source)  # type: ignore[attr-defined]

    # ---- a setting of the grid the code never reads ----------------------------------------------------------------------

    def _check_unread_settings(self, state: Any, simulate: Path) -> dict[str, Any] | None:
        """After the checks of the code before the run (the static gate is clean) and before the run is timed and the
        protocol frozen: a setting of ``protocol.grid`` (two values or more) that FI's reading of the code
        (:func:`core.unread_settings.unread_axes`) finds no use of. FI never takes a setting out of the grid on its own
        reading: a reading of code can be wrong, and a setting taken out is a study that was not run.

        * The study compares the setting (a factor the topic compares, as the plan's own topic map or a name match places
          it; a key of a check's case, of ``in_each_run``, or named by a metric or a comparison) and the simulation never
          reads it: a fault of the code. The simulation goes back to be repaired (a failed run, at most
          ``engine.exec_reflect_max_iterations`` times), naming the setting; after that the grid is kept as written.
        * Otherwise: one plain line in plan.md and run.log says FI's reading finds no use of it, and every setting is kept
          and run.

        Nothing is said when the reading is not certain or the code reads a name the plan does not give (a misspelt read
        is a fault of the code: core/grid_keys.py sends it back), after the freeze, or for a redesign. No model is asked.
        Returns the failed run for the repair, or ``None`` to go on."""
        from . import grid_keys as _grid_keys

        if _frozen.load(self.quest_root) is not None or int(state.get("iteration", 0) or 0) > 0:  # type: ignore[attr-defined]
            return None
        protocol = self._draft_protocol(state) or {}  # type: ignore[attr-defined]
        grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
        if len(grid) < 1:
            return None
        files = {rel: text for rel, text in _grid_keys.code_files(simulate.parent).items()
                 if rel not in ("run.py", _trial_runner.SUBMIT_NAME)}
        misread, compared, unread, why = unread_findings(files, protocol, state.get("design"), self.fi_dir)  # type: ignore[attr-defined]
        if misread:
            self._log.info("[execute] the code reads a name the plan does not give (%s); left to the check of the code",  # type: ignore[attr-defined]
                           ", ".join(f"`{k}`" for r in misread for k in r.keys) or "a fixed number of runs")
            return None
        if compared:
            return self._unread_compared_setting(state, grid, compared, simulate)
        if not unread:
            if why:
                self._log.info("[execute] FI could not tell whether the code reads every setting of the grid (%s); "  # type: ignore[attr-defined]
                               "every setting is kept and run", why)
            return None
        self._note_unread_setting(f"FI's reading of the code finds no use of {', '.join(f'`{k}`' for k in unread)}; every "
                                  "setting is kept and run.")
        return None

    def _note_unread_setting(self, line: str, why: str = "FI found no use of a setting; every setting is kept") -> None:
        """One line about a setting the code does not use (or another fact of FI's small run: ``why`` names it in the
        plan's history), in run.log and in plan.md (once)."""
        from . import engine as _e

        self._log.warning("[execute] %s", line)  # type: ignore[attr-defined]
        path = _plan.plan_path(self.quest_root)  # type: ignore[attr-defined]
        try:
            text = path.read_text(encoding="utf-8")
            if line not in text:
                edited = _plan.add_to_section(text, _e._PART_HEADING, ["", f"- {line}"])
                _plan.note_edit(self.quest_root, text)  # type: ignore[attr-defined]
                path.write_text(edited, encoding="utf-8")
                _plan.record_version(self.quest_root, edited, by="engine",  # type: ignore[attr-defined]
                                     note=why)
        except OSError as e:
            self._log.warning("[execute] FI could not add that line to plan.md: %r", e)  # type: ignore[attr-defined]

    def _unread_in_small_run(self, state: Any, record: dict[str, Any], simulate: Path) -> dict[str, Any] | None:
        """FI's small run saw the code never ask for a setting of the grid (:meth:`core.small_run.SmallRun.reads`: a fact
        FI observed, not a reading of the text). The same consequence as the reading of the code above, which runs later and
        still runs: a setting the study compares sends the simulation back (a failed run, while a repair is left, before the
        freeze); any other is one line in plan.md and run.log. The grid is never changed. ``None`` to go on."""
        reads = record.get("reads") if isinstance(record.get("reads"), dict) else {}
        never = [str(a) for a in reads.get("never") or []]
        if not never or _frozen.load(self.quest_root) is not None or int(state.get("iteration", 0) or 0) > 0:  # type: ignore[attr-defined]
            return None
        protocol = self._draft_protocol(state) or {}  # type: ignore[attr-defined]
        grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
        never = [a for a in never if isinstance(grid.get(a), list) and len(grid[a]) >= 2]
        if not never:
            return None
        asked = [str(a) for a in reads.get("unknown") or []]
        compared = settings_the_study_compares(self.fi_dir, state.get("design"), protocol, never)  # type: ignore[attr-defined]
        # The small run covers the middle and the two corners of the grid, so a setting the code reads only under a condition
        # the small run did not reach (a source of one family, a method of one kind) looks unread. Where the text of the code
        # does read it, it is a note and nothing is sent back; the whole study reads it.
        from . import grid_keys as _grid_keys
        from . import unread_settings as _unread

        files = {rel: text for rel, text in _grid_keys.code_files(simulate.parent).items()
                 if rel not in ("run.py", _trial_runner.SUBMIT_NAME)}
        # (the analysis script reads FI's record of the trials, not the cell: its lookups say nothing about the simulation)
        seen = set(_unread.setting_reads(files, analysis=False)[0] or ()) | _literal_keys(
            {rel: text for rel, text in files.items() if rel != "experiment.py"})
        sent = {a: why for a, why in compared.items() if a not in seen}
        if sent:
            return self._unread_compared_setting(state, grid, sent, simulate, ran=True, asked=asked)
        conditional = [a for a in never if a in seen]
        self._note_unread_setting(
            f"FI's small run: the simulation never asked for {', '.join(f'`{k}`' for k in never)}"
            + (f" (the code does read {', '.join(f'`{k}`' for k in conditional)}, under a condition the small run did not reach)"
               if conditional else "") + "; every setting is kept and run.")
        return None

    def _unused_in_small_run(self, state: Any, simulate: Path) -> dict[str, Any] | None:
        """A setting the study compares whose every option gave the same numbers with the same random numbers
        (:func:`core.same_option.unused`): the code may read it, but it reaches no result. Sent back once in a quest,
        while a repair is left (as :meth:`core.trial_runner.TrialsRunner._unchanged_result` does after a study without
        random draws); after that, and for any other setting, one line in plan.md and run.log. ``None`` to go on."""
        from . import small_run as _small

        found = _small.read_record(self.quest_root).get("same_option")  # type: ignore[attr-defined]
        alike = {str(a["setting"]): a for a in found.get("alike") or []} if isinstance(found, dict) else {}
        if not alike or _frozen.load(self.quest_root) is not None or int(state.get("iteration", 0) or 0) > 0:  # type: ignore[attr-defined]
            return None
        protocol = self._draft_protocol(state) or {}  # type: ignore[attr-defined]
        compared = settings_the_study_compares(self.fi_dir, state.get("design"), protocol, list(alike))  # type: ignore[attr-defined]
        sent = self.quest_root / _trial_runner.UNCHANGED_SENT  # type: ignore[attr-defined]
        left = int(state.get("exec_reflect_iter") or 0) < self.config.engine.exec_reflect_max_iterations  # type: ignore[attr-defined]
        names = compared if compared and left and not sent.is_file() else alike
        said = ", ".join(f"`{a}`" for a in names)
        what = "; ".join(f"with `{a}` at {' and '.join(str(v) for v in alike[a]['values'])}, and everything else the same (random "
                         f"numbers too), every result was exactly the same, each of {alike[a]['times']} times at {alike[a]['at']} setting(s) of the study"
                         for a in names)
        if names is alike:
            self._note_unread_setting(f"FI called the study's function before the run: {what}.",
                                      why="FI called the study's function at the options of one setting")
            return None
        sent.parent.mkdir(parents=True, exist_ok=True)
        sent.write_text(json.dumps({"settings": list(names), "pairs": min(int(alike[a]["times"]) for a in names)}, indent=2) + "\n", encoding="utf-8")
        self._log.warning("[execute] %s, which the study compares: sending the simulation back to be repaired", what)  # type: ignore[attr-defined]
        print("[FI] a setting the study compares changes no result; sending the simulation back to be repaired")
        why = "; ".join(f"`{axis}` ({w})" for axis, w in compared.items())
        return self._code_review_failed_run(  # type: ignore[attr-defined]
            f"FI called the study's own function before the run: {what}. The study compares {why}, so it would compare one "
            "result repeated. The code may look the setting up, but nothing it computes depends on it. Repair the simulation "
            f"so that each value of {said} computes what the plan says that value stands for, in the function FI calls for "
            "every setting, and keep every setting of the plan's grid. If the simulation already lets the setting reach what "
            "it computes and the plan's own equations give it no effect there, leave that setting's code as it is; change "
            "nothing else.", script=simulate.name, check="unread_compared_setting")

    def _settings_the_study_compares(self, state: Any, protocol: dict[str, Any], axes: list[str]) -> dict[str, str]:
        """``{setting: why it is part of the study}`` for each of ``axes`` that the study compares, from FI's records
        (:func:`settings_the_study_compares`)."""
        return settings_the_study_compares(self.fi_dir, state.get("design"), protocol, axes)  # type: ignore[attr-defined]

    def _unread_compared_setting(self, state: Any, grid: dict[str, Any], compared: dict[str, str],
                                 simulate: Path, *, ran: bool = False, asked: list[str] | None = None) -> dict[str, Any] | None:
        """A setting the study compares and the code never reads: a fault of the code. Sent back to be repaired a bounded
        number of times; after that the grid is kept as written (the run then shows the setting changed nothing)."""
        said = "; ".join(f"`{axis}` ({why})" for axis, why in compared.items())
        if int(state.get("exec_reflect_iter") or 0) >= self.config.engine.exec_reflect_max_iterations:  # type: ignore[attr-defined]
            self._log.warning("[execute] the code still never reads %s; the repairs are used up, so FI keeps the grid as the "  # type: ignore[attr-defined]
                              "plan wrote it", said)
            return None
        self._log.warning("[execute] nothing in the code reads %s, a setting the study compares: sending the simulation back "  # type: ignore[attr-defined]
                          "to be repaired, not taking the setting out of the plan", said)
        print("[FI] the code never reads a setting the study compares; sending the simulation back to be repaired")
        values = "; ".join(f"`{axis}` takes {', '.join(str(v) for v in grid[axis][:6])}" for axis in compared)
        wrong = (f" It asked for {', '.join(f'`{k}`' for k in asked)}, which the plan's grid does not give." if asked else "")
        return self._code_review_failed_run(  # type: ignore[attr-defined]
            f"FI {'ran the simulation on a small case' if ran else 'read the code'} before the run: nothing in it reads "
            f"{said}.{wrong} The plan's grid gives each run its own value "
            f"({values}), and the study compares the results across those values, so the simulation must use the value it is "
            "given (`cell[\"<name>\"]`, the name exactly as the grid spells it) where the plan's model uses it. Do not fix "
            "the value inside the code.", script=simulate.name, check="unread_compared_setting")

    # ---- the run fits the time it is allowed ---------------------------------------------------------------------------

    def _grid_and_runs(self, state: Any) -> tuple[dict[str, list[Any]], int, dict[str, Any]]:
        protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        whole = _optimise_search.study_grid(protocol)
        grid = _optimise_search.with_axes(whole, {str(k): list(v) for k, v in whole.items() if isinstance(v, list) and v})
        thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else {}
        return grid, max(1, int(protocol.get("runs_per_setting") or 1)), thresholds

    def _sizing_key(self, runner: Any, grid: dict[str, list[Any]], runs: int, limit_s: float,
                    inside: dict[str, list[Any]] | None = None) -> str:
        what = {"grid": grid, **({"sub_studies": grid.sub_studies} if getattr(grid, "sub_studies", None) else {}),
                **({"in_each_run": inside} if inside else {})}
        # How many settings run at once changes how long the run takes: a different number is timed again.
        at_once = int(getattr(runner, "at_once", 1) or 1)
        from . import reuse_key as _reuse

        # The rule version: a timing made before the rule that sizes a run changed is timed again.
        return (_trial_runner._run_key(runner.simulate, what, runs, 0, runner.deterministic) + f"|{int(limit_s)}"
                + f"|rule{_reuse.RULES['sizing']}" + (f"|{at_once}" if at_once > 1 else ""))

    async def _size_the_run(self, state: Any, runner: Any, python: Any, env: Any) -> dict[str, Any] | None:
        """Before the protocol is frozen and the study starts: time a few real trials, add them up, and compare the total with
        ``execution.timeout_s``. Fits (or cannot be timed): go on, saying so in one line. Does not fit: FI lowers the runs per
        setting itself (no model is asked, every setting is kept, never below the fewest runs the plan states), times the
        shorter run again, and when it still would not fit returns the quest's stop (no paper). ``None`` to go on. A
        commissioned grid is not made smaller by FI: its plan is asked to make it smaller (:meth:`_resize_commissioned`,
        before the speed-up when fewer than one in ten settings fit) and the answer is timed again; one that still does not
        fit is handed back.

        Only the trial contract is timed, and only before the first freeze: a frozen protocol cannot be changed, a search for
        the best design or a cluster job has its own limits, and a resume of a run that already fits is not timed again."""
        self._sized_protocol: dict[str, Any] | None = None
        self._pilot_spent = 0.0  # seconds the pilot's extra trials took in this sizing: they count against the same budget
        # Every sizing starts with no cut: what an earlier sizing set (the settings planned, the run's id) is decided again below.
        if isinstance(runner, _trial_runner.TrialsRunner):
            runner.first_cells = None
            runner.order = _trial_runner.ORDER_PLAN
            runner.run_id = ""
            runner.per_process = 1
            runner.shared_groups = None
            runner.group_allowance_s = None
            if runner.group_reuse is not None:
                runner.group_reuse.discard()
            runner.group_reuse = None
        if isinstance(runner, _trial_runner.TrialsRunner) and int(state.get("iteration", 0) or 0) == 0                 and _frozen.load(self.quest_root) is None:  # type: ignore[attr-defined]
            self._raise_runs_to_the_minimum(state)
        # A run_trial that returns the mean of many trials (it calls run_cell) is a fault of the code, not of the plan's size:
        # it goes back to the code step, never to the plan to shrink the grid (which dropped settings the topic required).
        if isinstance(runner, _trial_runner.TrialsRunner):
            try:
                text = runner.simulate.read_text(encoding="utf-8")
                # FI's own record of a call of run_trial decides (settle_aggregate); the reading of the code decides nothing
                aggregate = _trial_runner.trial_aggregates(text, self.quest_root)  # type: ignore[attr-defined]
                block = self._protocol_block(state) or {}  # type: ignore[attr-defined]
                first = self._first_study_cell(block)  # type: ignore[attr-defined]
                more = self._probe_more_cells(block, first[0], first[2]) if first is not None else []  # type: ignore[attr-defined]
                wanted = first is not None and (bool(aggregate) or _trial_runner.trial_needs_call_record(
                    text, self.quest_root, _trial_runner.probe_key([first[0], *more], first[1])))  # type: ignore[attr-defined]
                if wanted and first is not None:
                    settled = await _trial_runner.settle_aggregate(
                        self.executor, python, self.quest_root, runner.simulate, cell=first[0], more=more, inside=first[1],  # type: ignore[attr-defined]
                        timeout_s=int(self.config.execution.timeout_s), env=env, log=self._log, kind=first[2],  # type: ignore[attr-defined]
                        thresholds=block.get("thresholds") if isinstance(block.get("thresholds"), dict) else None)
                    # False: run_cell was entered and drawn from. True, or None (not recorded, said in the log): not refused.
                    aggregate = _trial_runner.TRIAL_AGGREGATE_WHY if settled is False else ""
            except (OSError, ValueError):
                aggregate = ""
            if aggregate:
                self._log.warning("[execute] %s; sending simulate.py back to be repaired before the experiment is timed",  # type: ignore[attr-defined]
                                  aggregate)
                return self._sizing_failed(aggregate, text=f"FI read simulate.py before timing the experiment: {aggregate}. "
                                                           "Make run_trial compute one trial (one random draw of the setting) "
                                                           "on its own; keep any mean over trials in run_cell, which may "
                                                           "call run_trial, never the other way round.")
        from . import optimise as _optimise

        if isinstance(runner, _optimise.OptimisationRunner):
            return await self._size_the_scan(state, runner, python, env)
        if not isinstance(runner, _trial_runner.TrialsRunner) or self.config.execution.background_jobs:  # type: ignore[attr-defined]
            return None
        # A frozen protocol (or a redesign) cannot be cut, but its run is still timed and the estimate said before it starts:
        # a redesign's run took four hours with nothing said beforehand because only the first design was timed.
        if int(state.get("iteration", 0) or 0) > 0:  # type: ignore[attr-defined]
            await self._say_estimate_only(state, runner, python, env)
            return None
        if _frozen.load(self.quest_root) is not None:  # type: ignore[attr-defined]
            return None  # a resume of a run that was timed before it was frozen
        # The time the run is sized to: the topic's own limit when it states one (never more than FI's), else FI's
        # ``execution.timeout_s``, which stays the hard stop of a run in either case. In a commission's compute step that is
        # the time left of it (:meth:`_time_left_s`), read again after a speed-up; the record is keyed by the stated limit.
        stated_s = float(self.config.execution.timeout_s)  # type: ignore[attr-defined]
        topic_s = self._topic_limit_s(state)
        hard_s = self._time_left_s()
        self._say_time_left(hard_s)
        by_topic = topic_s is not None and topic_s < hard_s
        limit_s = float(topic_s) if by_topic else hard_s  # type: ignore[arg-type]
        keyed_s = float(topic_s) if topic_s is not None and topic_s < stated_s else stated_s  # type: ignore[arg-type]
        budget_s = max(stated_s * float(self.config.engine.pilot_timeout_frac), 30.0)  # type: ignore[attr-defined]
        cached: dict[str, _estimate.Probe] = {}
        timed_on: dict[str, Any] = {}  # what a timing holds for: read anew each round
        from .reuse_key import COMPARED as _compared

        def keep_timed(*probes: _estimate.Probe) -> None:
            for p in probes:
                cached[_estimate.probe_key(p.cell, runs, grid)] = p
            if len(probes) == 1 and (line := _estimate.timed_line(probes[0], len(cached))):
                self._progress(f"[execute] {line}")  # type: ignore[attr-defined]
            _estimate.keep_timed(self.quest_root, cached, **timed_on)  # type: ignore[attr-defined]

        prior = _estimate.read_record(self.quest_root)  # type: ignore[attr-defined]
        # The note of a cut made before a resume is kept, whether the sizing finished or not.
        reduced = prior.get("reduced") if prior.get("fits") is not None else None
        # FI lowers the runs once; the lowered run is timed again, and a resume after the cut does not cut a second time.
        cut_done = bool(reduced) and prior.get("fits") is False
        speed_done = False
        grouping_done = False
        at_once = int(getattr(runner, "at_once", 1) or 1)
        slowdown: float | None = None  # measured once, only when the settings one after another would not fit
        # The timing with the most paid once: a later timing runs on the cache the earlier one filled (run_estimate.with_once).
        once_seen: _estimate.Estimate | None = None
        later_seen: set[str] = set()  # the timings whose later runs were timed too (run_estimate.later_runs)
        if float(prior.get("once_s") or 0.0) > 0:  # a resume times on the cache the earlier session filled
            once_seen = _estimate.Estimate(seconds=0.0, at_least=False, complete=True, cells=0, trials=0,
                                           once_s=float(prior["once_s"]), once_axes=list(prior.get("once_axes") or []))
        # A commissioned grid is never cut by FI: when it does not fit, the plan is asked to make it smaller instead
        # (_resize_commissioned), and the answer is timed again in the next round, as a first design is.
        commissioned = (getattr(self.config, "commission", None) is not None  # type: ignore[attr-defined]
                        and isinstance(runner, _trial_runner.TrialsRunner))

        resize_refused = False  # an ask whose answer could not be used is not asked again: the study is handed back

        async def resized(est: _estimate.Estimate, limit_s: float, probes: list[Any], inside: Any) -> bool:
            nonlocal grouping_done, resize_refused
            if not commissioned or resize_refused:
                return False
            taken = await self._resize_commissioned(state, est, limit_s, probes)
            if not taken:
                resize_refused = taken is False
                return False
            # The new study is timed as a new one: what each run goes through may have changed (a cached timing of a
            # setting holds only for the same runs), and it gets the timing's own allowance again.
            if _in_run.of(self._protocol_block(state) or {}) != inside:  # type: ignore[attr-defined]
                cached.clear()
                later_seen.clear()
            self._pilot_spent = 0.0
            grouping_done = False
            return True

        # A study without a commission keeps its three rounds; each re-size of a commissioned one adds the round that times it.
        # A study made finer is timed again, and once more when it is put back.
        finer_before: dict[str, Any] | None = _refine.before_the_change(self.quest_root)  # type: ignore[attr-defined]
        if finer_before and _refine.being_put_back(self.quest_root) and self._put_back(finer_before):  # type: ignore[attr-defined]
            finer_before = None
        for _round in range(5 + (MAX_RESIZES if commissioned else 0)):
            if _round:
                hard_s = self._time_left_s()
                by_topic = topic_s is not None and topic_s < hard_s
                limit_s = float(topic_s) if by_topic else hard_s  # type: ignore[arg-type]
            grid, runs, thresholds = self._grid_and_runs(state)
            inside = _in_run.of(self._protocol_block(state) or {})  # type: ignore[attr-defined]
            key = self._sizing_key(runner, grid, runs, keyed_s, inside)
            record = _estimate.read_record(self.quest_root)  # type: ignore[attr-defined]
            # In a compute step the time left shrinks: a fit recorded earlier stands only while its estimate still fits.
            if record.get("key") == key and record.get("fits") and not (
                    limit_s < keyed_s and float(record.get("estimate_s") or 0.0) > limit_s):
                self._log.info("[execute] %s (timed before; nothing in the experiment has changed)",  # type: ignore[attr-defined]
                               record.get("says") or "the experiment fits")
                if int(record.get("per_process") or 1) > 1 and record.get("shared_groups"):
                    # the groups the check ran are kept: a resumed run shares processes the same way, with no new timing
                    runner.per_process = int(record["per_process"])  # type: ignore[attr-defined]
                    runner.shared_groups = [list(g) for g in record["shared_groups"]]  # type: ignore[attr-defined]
                    runner.group_allowance_s = record.get("group_allowance_s")  # type: ignore[attr-defined]
                return None
            if record.get("key") == key and record.get("truncated"):
                self._log.info("[execute] %s (timed before; nothing in the experiment has changed)",  # type: ignore[attr-defined]
                               record.get("says") or "the experiment is run up to the time limit")
                runner.cost = None  # type: ignore[attr-defined]  # the order the cut kept (an older record: the plan's)
                runner.run_id = str((record.get("truncated") or {}).get("run_id") or "")  # type: ignore[attr-defined]
                runner.first_cells = (record.get("truncated") or {}).get("planned_settings")  # type: ignore[attr-defined]
                runner.order = str((record.get("truncated") or {}).get("order") or _trial_runner.ORDER_PLAN)  # type: ignore[attr-defined]
                return None
            # A stop that asked the plan for a study that fits stands only while the plan may still be asked: once it was
            # asked, the same study is timed again and cut (a plan that came back with the same grid has the same key).
            if record.get("key") == key and record.get("stopped") and (
                    not record.get("fit_ask") or self._asks_plan_before_cut(state, self.quest_root, record.get("fit"))):  # type: ignore[attr-defined]
                return self._stop_too_long(str(record["stopped"]), fit=record.get("fit"))
            timed_on = {"deterministic": runner.deterministic, "thresholds": thresholds, "in_each_run": inside,
                        "where": [type(self.executor).__name__, str(python)]}  # type: ignore[attr-defined]
            if not _round and (before := _estimate.timed_before(self.quest_root, limit_s, **timed_on)):  # type: ignore[attr-defined]
                cached.update(before)
                self._log.info("[execute] %d setting(s) timed before are used again %s", len(before), _compared)  # type: ignore[attr-defined]
            left_s = max(0.0, budget_s - self._pilot_spent)
            self._progress("[execute] Trying a few settings first, to see how long the study will take "  # type: ignore[attr-defined]
                           f"(at most {_estimate.plain_duration(left_s)})")
            probes, why = await _estimate.measure(
                self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(), grid,  # type: ignore[attr-defined]
                runs=runs, deterministic=runner.deterministic, limit_s=limit_s,
                budget_s=left_s, env=env,
                thresholds=thresholds, cached=cached, in_each_run=inside, keep=keep_timed,
                at_once=at_once)
            if probes is None:
                # A setting that fails when timed is a setting the simulation fails at: the same repair as a failed run, naming
                # it (the error only; the repair is never given an expected value).
                self._log.warning("[execute] the simulation failed while FI timed the experiment %s", why)  # type: ignore[attr-defined]
                return self._sizing_failed(why)
            for p in probes:
                cached[_estimate.probe_key(p.cell, runs, grid)] = p
            # The checks of the pilot's trials get the time they always had (FI's own limit, not the topic's).
            if (broken := await self._pilot_gate(state, runner, python, env, grid, probes, thresholds, stated_s, budget_s)) is not None:
                return broken
            if finer_before and (lost := self._moved_lost_check(state, list(cached.values()), probes)) is not None:
                return lost
            if isinstance(runner, _trial_runner.TrialsRunner):
                runner.cost = _estimate.setting_cost(grid, probes)  # the run starts the costliest settings first
            est = _estimate.with_once(_estimate.estimate(grid, runs, runner.deterministic, probes), once_seen)
            if est is None:
                return None
            if not runner.deterministic and _estimate.known_too_long(est, limit_s):
                # Too long at the cost of a setting's first runs: are its later runs as dear? Each timing is asked once.
                t0 = time.monotonic()
                asked = [p for p in probes if _estimate.probe_key(p.cell, runs, grid) not in later_seen]
                if asked:
                    probes, dear = await _estimate.later_runs(
                        self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(),  # type: ignore[attr-defined]
                        probes, runs=runs, budget_s=max(budget_s / 4.0, budget_s - self._pilot_spent), env=env,
                        thresholds=thresholds, in_each_run=inside, grid=grid)
                    later_seen.update(_estimate.probe_key(p.cell, runs, grid) for p in probes)
                    keep_timed(*probes)
                    self._pilot_spent += time.monotonic() - t0
                    if dear is not None:
                        self._log.info("[execute] the first %d of a setting's %d runs take far longer than the rest; the "  # type: ignore[attr-defined]
                                       "estimate counts them apart", dear, runs)
                    runner.cost = _estimate.setting_cost(grid, probes)
                    est = _estimate.with_once(_estimate.estimate(grid, runs, runner.deterministic, probes), once_seen) or est
            if est.once_s > (once_seen.once_s if once_seen is not None else 0.0):
                once_seen = est
            if at_once > 1 and _estimate.known_too_long(est, limit_s):
                if slowdown is None:
                    slowdown = await self._slowdown_at_once(runner, python, env, probes, runs, thresholds, inside,
                                                            at_once, budget_s, at_least=est.at_least)
                if slowdown is not None or est.at_least:
                    # Not measured, and only a lower bound: the least the run can take is with no setting slowing another.
                    est = _estimate.with_once(_estimate.estimate(grid, runs, runner.deterministic, probes, at_once=at_once,
                                                                 slowdown=slowdown or 1.0), once_seen)
            # The timings are kept term by term (core/cost_model.py), not only their total; nothing reads them back yet.
            _cost_model.keep_measured(self.quest_root, probes=probes, est=est, slowdown=slowdown, limit_s=limit_s, key=key)  # type: ignore[attr-defined]
            if commissioned and _estimate.known_too_long(est, limit_s):
                # Fewer than one in ten settings fit: the plan has to make the study smaller whatever a speed-up or settings
                # sharing processes would save, so it is asked first (on the time left now, after the timing), and those
                # run on the smaller study if it needs them.
                now_s = self._time_left_s()
                now_s = min(float(topic_s), now_s) if topic_s is not None else now_s
                if _estimate.few_fit(self._what_fits(est, now_s)) and await resized(est, now_s, probes, inside):
                    continue
            if not speed_done and not cut_done and isinstance(runner, _trial_runner.TrialsRunner):
                # After the correctness checks and before the study is sized: a study that does not fit is sped up before it
                # is cut (not one whose time is counted that needs 1.5 times the time left or more), and one that fits only
                # when it is long (core/improve_speed.py); a kept speed-up is timed again.
                speed_done = True
                # a grid larger than FI lists does not fit either way: it is cut too
                too_large = _optimise_search.grid_size(grid) > _optimise_search.MAX_LISTED_SETTINGS
                if (sped := await self._speed_up_if_long(
                        state, runner, python, env, grid, runs, thresholds, inside, est, limit_s,
                        fits=None if not too_large else False, budget_s=max(0.0, budget_s - self._pilot_spent), probes=probes)) is not None \
                        and sped.get("kept"):
                    # The simulation is a different one now: what was measured on the slow one (the slowdown at once, whether
                    # settings may share processes, with the time that check was given) is measured again on the faster one.
                    cached.clear()
                    slowdown = None
                    grouping_done = False
                    # the slower of two timings of the faster simulation is the one the next decision is made on
                    for p in sped.get("probes") or []:
                        cached[_estimate.probe_key(p.cell, runs, grid)] = p
                    continue
            # The timing and a speed-up not kept spent the step's time too: the fit is decided on what is left now.
            hard_s = self._time_left_s()
            by_topic = topic_s is not None and topic_s < hard_s
            limit_s = float(topic_s) if by_topic else hard_s  # type: ignore[arg-type]
            line = _estimate.says(est, limit_s, topic=by_topic)
            base = {"key": key, "estimate_s": est.seconds * _estimate.SAFETY, "limit_s": limit_s, "says": line,
                    "reduced": reduced, "at": time.time(), "timed": est.timed, "cells": est.cells, "trials": est.trials,
                    "limit": "topic" if by_topic else "execution.timeout_s", "topic_limit_s": topic_s, "hard_limit_s": hard_s,
                    "once_s": est.once_s, "once_axes": list(est.once_axes),
                    "at_once": est.at_once, "at_least": est.at_least}
            # The smaller run FI chose is timed again: it goes on unless it is over the limit even without the margin
            # (the margin was spent choosing it; a second timing of the same run differs by about as much).
            # More settings than FI lists: the whole grid is never built. The settings the time allowed can reach are planned,
            # spread over the plan's values, and run up to the limit (a study that fits would still be cut at what FI lists).
            oversized = _optimise_search.grid_size(grid) > _optimise_search.MAX_LISTED_SETTINGS
            if finer_before and _estimate.known_too_long(est, limit_s, timed_again=True):
                # Timed at the finer values it does not fit after all: the plan's own values stand, nothing else is cut for it.
                self._log.warning("[execute] at the finer numerical settings the study would not fit its time; the plan's own values stay")  # type: ignore[attr-defined]
                back = self._put_back(finer_before)
                finer_before = None
                if back:
                    continue
            if not oversized and not _estimate.known_too_long(est, limit_s, timed_again=cut_done):
                if (before := await self._finer_first(state, runner, python, env, probes, est, limit_s, budget_s, inside, thresholds)):
                    finer_before = before
                    continue
                if _estimate.known_too_long(est, limit_s):
                    line += (" (timed again with the fewer runs; without FI's margin of one half it is "
                             f"{_estimate.plain_duration(est.seconds)}, within the limit)")
                    base["says"] = line
                self._log.info("[execute] %s", line)  # type: ignore[attr-defined]
                print(f"[FI] {line}")
                self._say_headroom(est, hard_s)
                _estimate.write_record(self.quest_root, {**base, "fits": True})  # type: ignore[attr-defined]
                return None
            if oversized and not cut_done and _estimate.known_too_long(est, limit_s):
                # Before the cut, fewer runs per setting (every setting kept, nothing listed: arithmetic on the estimate),
                # by the same rules as below; settings sharing processes cannot be checked on a grid FI cannot list.
                protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
                fit = _estimate.fit_runs(grid, runs, runner.deterministic, probes, protocol, limit_s=limit_s,
                                         topic_limit=by_topic, spreads=est.spreads, at_once=est.at_once,
                                         slowdown=est.slowdown)
                unconfirmed = False
                if fit is None and not by_topic:
                    fit = _estimate.fit_runs(grid, runs, runner.deterministic, probes, protocol, limit_s=limit_s,
                                             topic_limit=False, spreads=est.spreads, at_once=est.at_once,
                                             slowdown=est.slowdown, any_runs=True)
                    unconfirmed = fit is not None
                note = self._lower_the_runs(state, runs, fit, est, limit_s, grid, protocol, topic=by_topic,
                                            unconfirmed=unconfirmed) if fit is not None else None
                if fit is not None and note is not None:
                    cut_done = True
                    reduced = {**note, "marked_unconfirmed": True} if unconfirmed else note
                    self._sized_protocol = {**(self._sized_protocol or {}), "runs_per_setting": fit.runs}
                    _estimate.write_record(self.quest_root, {**base, "fits": False, "reduced": reduced})  # type: ignore[attr-defined]
                    await self._settle_plan_sources(state, protocol=self._draft_protocol(state))  # type: ignore[attr-defined]
                    continue  # the fewer runs are timed again, then the study is cut at what FI lists
            if oversized and await resized(est, limit_s, probes, inside):
                continue
            if oversized:
                fits_in = self._what_fits(est, hard_s)
                reach = int(fits_in["settings_that_fit"]) if fits_in else _optimise_search.MAX_LISTED_SETTINGS
                first = max(1, min(_optimise_search.MAX_LISTED_SETTINGS, reach))
                text = _optimise_search.grid_too_large(_optimise_search.study_grid(self._protocol_block(state) or {})) \
                    or self._too_long_text(est, hard_s)
                return self._cut_grid(state, runner, est, hard_s, probes, base=base, detail=self._too_long_text(est, hard_s),
                                      stop_text=text, first_cells=first)
            self._log.warning("[execute] %s, so it would not finish within it", line)  # type: ignore[attr-defined]
            if not grouping_done and isinstance(runner, _trial_runner.TrialsRunner):
                # Over the time allowed: before anything is cut, settings may share processes when a sample shows the
                # very same numbers (core/trial_runner.py ``measure_grouping``); below the limit nothing here runs.
                grouping_done = True
                shared = None
                if _estimate.runs_alone_too_long(grid, runs, runner.deterministic, probes, limit_s, at_once=est.at_once,
                                                 slowdown=est.slowdown):
                    self._log.info("[execute] Settings run one per process: the runs alone take far longer than the time left, so "  # type: ignore[attr-defined]
                                   "sharing processes, which saves only their starts, would not make the study fit")
                else:
                    shared = await self._group_settings(state, runner, python, env, grid, runs, thresholds, inside, est, limit_s,
                                                        budget_s=max(0.0, budget_s - self._pilot_spent))
                if shared is not None:
                    said, grouped_s, grouped_est = shared
                    line += f" {said}"
                    base.update(says=line, ungrouped_estimate_s=base["estimate_s"], estimate_s=grouped_s * _estimate.SAFETY)
                    print(f"[FI] {said}")
                    self._say_headroom(grouped_est, hard_s)
                    _estimate.write_record(self.quest_root, {  # type: ignore[attr-defined]
                        **base, "fits": True, "per_process": runner.per_process, "shared_groups": runner.shared_groups,
                        "group_allowance_s": runner.group_allowance_s})
                    return None
                # That check spent the step's time too: what follows is decided, asked and said with what is left now.
                hard_s = self._time_left_s()
                by_topic = topic_s is not None and topic_s < hard_s
                limit_s = float(topic_s) if by_topic else hard_s  # type: ignore[arg-type]
                base.update(limit_s=limit_s, limit="topic" if by_topic else "execution.timeout_s", hard_limit_s=hard_s)
            protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
            if cut_done:
                # The shorter run, timed again, is still over: over the topic's limit but within FI's own, it runs and the
                # paper says it was over; over FI's own, the quest stops (below).
                if by_topic and not _estimate.known_too_long(est, hard_s):
                    over = (f"Timed again with the fewer runs, the experiment is expected to take {self._padded(est)}, over the "
                            f"topic's limit of {_estimate.plain_duration(limit_s)}; FI runs it, and the paper reports the "
                            "measured run time against that limit.")
                    self._log.warning("[execute] %s", over)  # type: ignore[attr-defined]
                    if isinstance(reduced, dict):
                        reduced = {**reduced, "note": f"{reduced.get('note', '')} {over}".strip(),
                                   "over_topic_limit": "cut_still_over"}
                    self._say_headroom(est, hard_s)
                    _estimate.write_record(self.quest_root, {**base, "reduced": reduced, "fits": False})  # type: ignore[attr-defined]
                    return None
                fit = None
            else:
                # Fewer runs per setting is the only cut FI makes: every setting the study compares is kept. The runs go down
                # to the fewest the plan states, or, for the topic's own limit, below it (said in the paper). The shorter run
                # is timed again before it is used. No model is asked.
                fit = _estimate.fit_runs(grid, runs, runner.deterministic, probes, protocol, limit_s=limit_s,
                                         topic_limit=by_topic, spreads=est.spreads, at_once=est.at_once,
                                         slowdown=est.slowdown)
            over_topic = ""
            unconfirmed = False
            if fit is None and not by_topic and not cut_done:
                # The plan's own minimum does not fit the time allowed: FI does not stop. It runs the most runs per setting that
                # fit (at least two), says so as its own reduction, and what rests on those trials is marked unconfirmed.
                fit = _estimate.fit_runs(grid, runs, runner.deterministic, probes, protocol, limit_s=limit_s, topic_limit=False,
                                         spreads=est.spreads, at_once=est.at_once, slowdown=est.slowdown, any_runs=True)
                unconfirmed = fit is not None
            if fit is None and by_topic and not cut_done:
                # Not even the fewest runs meet the topic's limit: going below the plan's minimum would not meet it either,
                # so the plan's minimum stands and the run is nearest the limit there, over it (said in the paper). Only a
                # run over FI's own limit stops.
                floor = _estimate.runs_floor(protocol, runs, est.spreads) if _estimate.floor_is_stated(protocol) else runs
                floor = min(runs, max(floor, _estimate.runs_checks_need(protocol, grid)))  # what the plan's checks need
                least = _estimate.fewest_for_topic(protocol, grid, runs)
                fewest = _estimate.seconds_at(grid, least, runs, runner.deterministic, probes, at_once=est.at_once,
                                              slowdown=est.slowdown) or 0.0
                at_floor = _estimate.seconds_at(grid, floor, runs, runner.deterministic, probes, at_once=est.at_once,
                                                slowdown=est.slowdown) or est.seconds
                if at_floor * _estimate.SAFETY <= hard_s:
                    over_topic = (f"The topic's limit of {_estimate.plain_duration(limit_s)} cannot be met by fewer runs per "
                                  f"setting: even with {least} runs per setting the {est.cells:,} settings would take about "
                                  f"{_estimate.plain_duration(fewest * _estimate.SAFETY)} with FI's margin (each setting runs "
                                  "in a process of its own).")
                    if floor < runs:
                        fit = _estimate.Fit(runs=floor, seconds=at_floor, plan_floor=floor, below_plan=False)
                    else:
                        note = (f"{over_topic} FI ran the plan's {runs} runs per setting and all {est.cells:,} settings; the "
                                f"experiment is expected to take {self._padded(est)}, over the topic's limit.")
                        self._log.warning("[execute] %s", note)  # type: ignore[attr-defined]
                        print(f"[FI] {note}")
                        self._say_headroom(est, hard_s)
                        _estimate.write_record(self.quest_root, {**base, "fits": False, "over_topic_limit": {"note": note}})  # type: ignore[attr-defined]
                        return None
            if fit is None:
                if await resized(est, limit_s, probes, inside):
                    continue
                text = self._too_long_text(est, hard_s)
                return self._cut_grid(state, runner, est, hard_s, probes, base=base, detail=text, stop_text=text)
            note = self._lower_the_runs(state, runs, fit, est, limit_s, grid, protocol, topic=by_topic, over_topic=over_topic,
                                        unconfirmed=unconfirmed)
            if note is None:
                if await resized(est, limit_s, probes, inside):
                    continue
                text = self._too_long_text(est, hard_s)
                return self._cut_grid(state, runner, est, hard_s, probes, base=base, detail=text, stop_text=text)
            cut_done = True
            reduced = {**note, "marked_unconfirmed": True} if unconfirmed else note
            self._sized_protocol = {**(self._sized_protocol or {}), "runs_per_setting": fit.runs}
            _estimate.write_record(self.quest_root, {**base, "fits": False, "reduced": reduced})  # type: ignore[attr-defined]
            await self._settle_plan_sources(state, protocol=self._draft_protocol(state))  # type: ignore[attr-defined]
            if over_topic:
                return None  # sized to the plan's minimum, knowingly over the topic's limit: nothing to gain by timing again
        return None

    async def _say_estimate_only(self, state: Any, runner: Any, python: Any, env: Any) -> None:
        """The estimate of a run whose protocol cannot be changed (frozen, or a redesign): time the same settings as for a first
        design, say the one plain line, and go on. Nothing is cut, stopped or recorded as sized, and a timing that fails or finds
        nothing says nothing (a failed timing never prints an estimate)."""
        try:
            hard_s = float(self.config.execution.timeout_s)  # type: ignore[attr-defined]
            topic_s = self._topic_limit_s(state)
            by_topic = topic_s is not None and topic_s < hard_s
            limit_s = float(topic_s) if by_topic else hard_s  # type: ignore[arg-type]
            budget_s = max(hard_s * float(self.config.engine.pilot_timeout_frac), 30.0)  # type: ignore[attr-defined]
            grid, runs, thresholds = self._grid_and_runs(state)
            inside = _in_run.of(self._protocol_block(state) or {})  # type: ignore[attr-defined]
            probes, why = await _estimate.measure(
                self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(), grid,  # type: ignore[attr-defined]
                runs=runs, deterministic=runner.deterministic, limit_s=limit_s, budget_s=budget_s, env=env,
                thresholds=thresholds, in_each_run=inside, at_once=int(getattr(runner, "at_once", 1) or 1))
            if probes is None:
                self._log.info("[execute] the run was not timed before it started (%s)", why)  # type: ignore[attr-defined]
                return
            est = _estimate.estimate(grid, runs, runner.deterministic, probes)
            if est is None:
                return
            line = _estimate.says(est, limit_s, topic=by_topic)
            self._log.info("[execute] %s (this design is not cut: its plan is already fixed)", line)  # type: ignore[attr-defined]
            print(f"[FI] {line}")
            self._say_headroom(est, hard_s)
        except Exception as exc:  # noqa: BLE001 - a number said for information must never stop the run
            self._log.warning("[execute] the run could not be timed before it started (%r)", exc)  # type: ignore[attr-defined]

    async def _slowdown_at_once(self, runner: Any, python: Any, env: Any, probes: list[Any], runs: int,
                                thresholds: dict[str, Any], inside: Any, at_once: int, budget_s: float,
                                deterministic: bool | None = None, at_least: bool = False) -> float | None:
        """How many times slower a setting runs when ``at_once`` run at the same time on this machine
        (:func:`core.run_estimate.slowdown_at_once`), or ``None`` when it could not be measured in the time left for timing;
        then the estimate counts the settings one after another, or, when the estimate is only a lower bound (``at_least``: a
        timed setting did not finish, or a part was not timed), as if they did not slow each other: a lower bound may say a
        study is too long only when the least the run can take is over the limit. It is measured on the costliest timed
        setting that finished and can be timed again in the time left: the costly settings are most of the run, and running beside
        others slows them the most (a short setting is mostly its process start, which hardly slows)."""
        left = budget_s - self._pilot_spent

        def timing_of(p: Any) -> float:
            # What timing the setting took: its timed trials, not the whole setting.
            if p.per_trial_s is not None and p.timed_trials > 0:
                return min(p.seconds, (p.fixed_s or 0.0) + p.timed_trials * p.per_trial_s)
            return p.seconds

        counted = ("as if they did not slow each other, the least the run can take" if at_least
                   else "one after another")
        finished = [p for p in probes if not p.at_least and p.seconds > 0]
        # Alone once, then beside the others: at worst as slow as all of them one after another.
        fits = [p for p in finished if left >= timing_of(p) * (1 + at_once) + 10]
        base = max(fits, key=timing_of, default=None)
        if base is None:
            why = "no timed setting finished" if not finished else "no time was left for it"
            self._log.info("[execute] FI did not measure how much slower settings run at the same time (%s); the "  # type: ignore[attr-defined]
                           "estimate counts them %s", why, counted)
            return None
        timing = timing_of(base)
        started = time.monotonic()
        factor, why = await _estimate.slowdown_at_once(
            self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(),  # type: ignore[attr-defined]
            dict(base.cell), at_once=at_once, runs=runs,
            deterministic=runner.deterministic if deterministic is None else deterministic,
            timeout_s=int(max(30, 3 * timing + 10)), env=env, thresholds=thresholds, in_each_run=inside)
        self._pilot_spent += time.monotonic() - started
        if factor is None:
            self._log.info("[execute] FI could not measure how much slower settings run at the same time (%s); the "  # type: ignore[attr-defined]
                           "estimate counts them %s", why or "no reason given", counted)
            return None
        self._log.info("[execute] with %d settings running at the same time, each took %.1f times as long as alone (timed "  # type: ignore[attr-defined]
                       "on a setting that took %s alone)", at_once, factor, _estimate.plain_duration(timing))
        return factor

    def _study_left_s(self) -> float | None:
        """What is left of the commission's ``limits.hours`` for the whole study, or ``None`` (no commission, no hours, no
        start in the traces). The hours cover everything the study does, the analysis and the paper too. Used is the time
        each step of the chain ran: an earlier step from its first ``quest_started`` to its receipt (without one, to its
        trace's last event), this folder's from its first start to now, each less the time no process ran it
        (``stopped_s`` of its later starts). The wait between two steps, or between a stop and going on, is not the
        study's: a compute step run again hours after its design step, and one gone on with three hours after it was
        stopped, had one second left of twelve hours. With an earlier step whose
        trace cannot be read (its events are not given at all), all the time since the first start known counts, and the
        start in the name FI gives the folder this step runs after is one, so its hours are not taken as unused."""
        if not getattr(self.config, "commission", None):  # type: ignore[attr-defined]
            return None
        from datetime import datetime

        from . import commission as _commission
        from . import rerun_from as _rerun_from

        try:
            limits = self._commission_data().get("limits")  # type: ignore[attr-defined]
            hours = limits.get("hours") if isinstance(limits, dict) else None
            if not _commission.hours_ok(hours):
                return None
            starts: dict[str, float] = {}  # each step's trace ("": this folder's own) -> its first start
            ends: dict[str, float] = {}
            receipts: dict[str, float] = {}
            stopped: dict[str, float] = {}  # the time no process ran it, since its first start
            stopped_by_receipt: dict[str, float] = {}  # the same up to its receipt: a stop after it is not in its time
            for event in self._chain_events():  # type: ignore[attr-defined]
                try:
                    at = datetime.fromisoformat(str(event.get("ts") or "")).timestamp()
                except ValueError:
                    continue
                trace = str(event.get("_trace") or "")
                ends[trace] = max(at, ends.get(trace, at))
                if event.get("kind") == "step_receipt":  # a title changed later is an event of its trace too
                    receipts[trace] = at
                    stopped_by_receipt[trace] = stopped.get(trace, 0.0)
                if event.get("kind") == "quest_started":
                    if trace in starts:
                        stopped[trace] = stopped.get(trace, 0.0) + float(event.get("stopped_s") or 0.0)
                    starts[trace] = min(at, starts.get(trace, at))
            stopped.update({trace: s for trace, s in stopped_by_receipt.items() if trace})
            step = getattr(getattr(self.config, "step", None), "name", None)  # type: ignore[attr-defined]
            unread = bool(step) and bool(_rerun_from.unread_steps(self.quest_root, step))  # type: ignore[attr-defined]
            if unread:
                named = re.match(r"(\d{9,})-", Path(str(getattr(self.config.step, "after", None) or "")).name)  # type: ignore[attr-defined]
                if named:
                    starts["(the step before)"] = float(named.group(1))
        except Exception:  # noqa: BLE001 -- an unreadable record leaves the step's own limit, as before
            return None
        if not starts:
            return None
        now = time.time()
        used = (max(0.0, now - min(starts.values()) - sum(stopped.values())) if unread else
                sum(max(0.0, (receipts.get(trace, ends[trace]) if trace else now) - at - stopped.get(trace, 0.0))
                    for trace, at in starts.items()))
        return float(hours) * 3600.0 - used

    def _time_left_s(self) -> float:
        """The time the study's run may still take: ``execution.timeout_s``, less, in a commission's compute step, what this
        run has already spent (writing and checking the code, timing the study, speeding it up). A compute step is handed
        the time its commission leaves it, and that time covers the whole step, not the main run alone: the main run was
        sized against the whole of it after two hours of speed-up rounds. In a commissioned study (its compute step, or the
        whole study run at once) it is never more than what is left of the commission's hours less
        ``WRITING_RESERVE_S``, kept for the analysis and the paper. Otherwise: ``execution.timeout_s``."""
        full = float(self.config.execution.timeout_s)  # type: ignore[attr-defined]
        name = getattr(getattr(self.config, "step", None), "name", None)  # type: ignore[attr-defined]
        started = getattr(self, "_run_started_at", None)
        left = full
        if name == "compute" and isinstance(started, (int, float)):
            left = max(0.0, full - max(0.0, time.time() - float(started)))
        if name in (None, "compute"):
            study = RunChecksMixin._study_left_s(self)  # type: ignore[arg-type]
            if study is not None:
                left = min(left, max(0.0, study - WRITING_RESERVE_S))
        return left

    def _time_room_s(self) -> float | None:
        """The time the study has left for work now, before :meth:`_time_left_s` caps it at ``execution.timeout_s``: what is
        left of a compute step's time, and, in a commissioned study, of its hours less ``WRITING_RESERVE_S``; the smaller of
        the two. ``None`` when nothing sets a deadline (no commission clock, no compute step)."""
        full = float(self.config.execution.timeout_s)  # type: ignore[attr-defined]
        name = getattr(getattr(self.config, "step", None), "name", None)  # type: ignore[attr-defined]
        started = getattr(self, "_run_started_at", None)
        room: list[float] = []
        if name == "compute" and isinstance(started, (int, float)):
            room.append(max(0.0, full - max(0.0, time.time() - float(started))))
        if name in (None, "compute"):
            study = RunChecksMixin._study_left_s(self)  # type: ignore[arg-type]
            if study is not None:
                room.append(max(0.0, study - WRITING_RESERVE_S))
        return min(room) if room else None

    def _run_time_counted(self, spend_s: float = 0.0) -> bool:
        """Whether time spent now comes out of the study's run: the run may already take less than
        ``execution.timeout_s`` (:meth:`_time_left_s`: a commission's compute step, which is sized to what is left of it,
        or a commission's hours that bind), or spending ``spend_s`` (the most the caller can take) would make it so: what
        the study has left (:meth:`_time_room_s`, not capped) less ``spend_s`` is under ``execution.timeout_s``. Otherwise
        the run gets its full time whatever came before it. No deadline at all: not counted."""
        try:
            full = float(self.config.execution.timeout_s)  # type: ignore[attr-defined]
            if self._time_left_s() < full:
                return True
            room = RunChecksMixin._time_room_s(self) if spend_s > 0 else None  # type: ignore[arg-type]
            return room is not None and room - float(spend_s) < full
        except Exception:  # noqa: BLE001 -- an unreadable limit leaves the run its full time, as _time_left_s does
            return False

    def _say_time_left(self, left_s: float) -> None:
        """One line when the study is sized to less than ``execution.timeout_s`` because the step spent the rest or the
        commission's hours keep time for the analysis and the paper."""
        full = float(self.config.execution.timeout_s)  # type: ignore[attr-defined]
        if left_s >= full:
            return
        study = RunChecksMixin._study_left_s(self)  # type: ignore[arg-type]
        if study is not None and abs(left_s - max(0.0, study - WRITING_RESERVE_S)) <= 1.0:  # the commission's limit is the one that binds
            self._log.info(  # type: ignore[attr-defined]
                "[execute] the study is sized to the %s left of the commission's time, keeping about %s of it for the "
                "analysis and the paper", _estimate.plain_duration(left_s), _estimate.plain_duration(WRITING_RESERVE_S))
            return
        self._log.info(  # type: ignore[attr-defined]
            "[execute] %s of the %s allowed for this step is spent (the code, its checks, the timing); the study is "
            "sized to the %s left", _estimate.plain_duration(full - left_s), _estimate.plain_duration(full),
            _estimate.plain_duration(left_s))

    def _run_stop_s(self) -> int:
        """FI's hard stop of the main run: ``execution.timeout_s``, or in a commission's compute step the time left of it
        (at least a second), so the step ends within its time and keeps what it ran instead of being killed from outside."""
        full = int(self.config.execution.timeout_s)  # type: ignore[attr-defined]
        left = self._time_left_s()
        return full if left >= full else max(1, min(full, int(left)))

    def _topic_limit_s(self, state: Any) -> float | None:
        """The one run-time limit the topic states (in seconds), read as the paper's run record reads it, or ``None``."""
        from . import disclosure as _disclosure

        limit = _disclosure.topic_limit(self.quest_root, str(state.get("topic") or ""))  # type: ignore[attr-defined]
        return float(limit) if isinstance(limit, (int, float)) and limit > 0 else None

    @staticmethod
    def _padded(est: _estimate.Estimate) -> str:
        return ("at least " if est.at_least else "about ") + _estimate.plain_duration(est.seconds * _estimate.SAFETY)

    def _say_headroom(self, est: _estimate.Estimate, hard_s: float) -> None:
        """One line when FI's hard stop (``execution.timeout_s``) is close to what the run is expected to take: a run slower
        than estimated would be stopped before it ends."""
        if est.seconds * _estimate.SAFETY * 2 > hard_s:
            self._log.warning(  # type: ignore[attr-defined]
                "[execute] FI stops a run that takes longer than execution.timeout_s (%s); this one is expected to take %s, "
                "so a run much slower than the estimate would be stopped before it ends",
                _estimate.plain_duration(hard_s), self._padded(est))

    async def _size_the_scan(self, state: Any, runner: Any, python: Any, env: Any,
                             speed_done: bool = False) -> dict[str, Any] | None:
        """The coarse scan of a search for the best design runs every setting of the plan's grid, so its size is counted
        (the product of the axes' lengths, nothing listed) and its time added up BEFORE anything lists or runs the settings.
        More settings than FI lists: the quest's plain stop. Otherwise the scan's time is the larger of the plan's own estimate
        and FI's timing of the scan's settings as a measurement's are timed (a plan's claim alone is not trusted), and the
        search's evaluations, which share the scan's time, are added at what one new design (the search's baseline) costs;
        over ``execution.timeout_s``: the same stop, as for a measurement (FI does not run a smaller scan than the plan's),
        with what fits for the plan. ``None`` to go on. Before the study is sized, one that does not fit (unless its time
        is counted and it needs 1.5 times the time left or more), or fits and is long (:meth:`_speed_up_if_long`), has
        its simulation made faster with the same numbers as a measurement's is
        (:meth:`_speed_up`, once; ``speed_done``), on the scan's settings and a few designs of the search's own space, and
        is timed again.

        Not skipped for a frozen protocol or a background job: the search runs here either way and sizing never changes the
        protocol; the timing is bounded by ``engine.pilot_timeout_frac`` of the time allowed, and a resume repeats it."""
        from . import optimisation_plan as _optimisation_plan
        from . import optimise as _optimise
        from . import optimise_search as _optimise_search

        if self._search_already_run(runner, env):
            return None
        earlier = (_estimate.read_record(self.quest_root).get("truncated") or {})  # type: ignore[attr-defined]
        earlier_model = _cost_model.read(self.quest_root)  # type: ignore[attr-defined]
        self._clear_cut(runner)  # what an earlier sizing of this study decided is decided again below
        raw = _optimise.block_of(self._protocol_block(state))  # type: ignore[attr-defined]
        block, _why = _optimisation_plan.normalize(raw) if raw is not None else (None, "")
        if block is None:
            return None  # the run reports a block it cannot read
        scan = _optimisation_plan.evaluations(block)[1]
        if scan <= 1:
            return None
        try:
            _optimise_search.check_listable(_optimise_search.scan_grid(block))
        except _optimise_search.TooManySettings as exc:
            return self._stop_too_long(str(exc))
        except (KeyError, TypeError, ValueError):
            pass  # a block the scan cannot be built from is reported by the run
        deterministic = "run_trial" not in _trial_runner.entries(runner.simulate)
        # A search that stopped before its end (its journal, the key the run will search with) goes on as it was sized: it
        # is never made smaller (another budget is another key, and its evaluations would all run again). The check's runs of
        # its best design again keep their time too, unless FI's record of the earlier sizing shows an older FI sized it
        # without them: then they get no time of their own (they run in what is left of the check's time, and the record of
        # the cut says so).
        started_of = getattr(runner, "started_evaluations", None)
        started = int(started_of(env if isinstance(env, dict) else None) or 0) if callable(started_of) else 0
        runs_again = not deterministic
        uncounted = False
        if started and runs_again:
            counted_then = (earlier_model.plan if earlier_model is not None else {}).get("check_runs", earlier.get("check_runs"))
            try:
                uncounted = isinstance(counted_then, (int, float)) and not isinstance(counted_then, bool) and int(counted_then) < int(
                    _optimisation_plan.budget(block, random=True).get("check") or 0)
            except (KeyError, TypeError, ValueError):
                uncounted = False
            runs_again = not uncounted
        if started:
            self._log.info(  # type: ignore[attr-defined]
                "[execute] the search that stopped before its end goes on with the %d evaluation(s) it had done and the "
                "evaluations it was given; FI does not make it smaller%s", started,
                "; the runs of its best design again get no time of their own and run only if the check's time leaves "
                "room" if uncounted else "")
        runs = 1 if deterministic else max(1, int(block.get("runs_per_evaluation") or 1))
        limit_s = self._time_left_s()  # in a commission's compute step, what is left of its time
        self._say_time_left(limit_s)
        claimed = (block.get("evaluation_budget") or {}).get("seconds_per_evaluation")
        per_setting = float(claimed) * runs if isinstance(claimed, (int, float)) and not isinstance(claimed, bool)             and claimed > 0 else None
        thresholds = (self._protocol_block(state) or {}).get("thresholds")  # type: ignore[attr-defined]
        # The scan's settings are timed as a measurement's are (core/run_estimate.py::measure): the base twice, each setting
        # at its ends (and quarter points), every part of the scan, so a cost that depends on the settings, or is paid once
        # per new value and reused, is counted as the scan will pay it; one evaluation of the baseline alone was not.
        est: _estimate.Estimate | None = None
        first_s = 0.0  # what the scan's first timed setting took the first time it ran
        probes: list[Any] | None = None
        at_once = int(getattr(runner, "at_once", 1) or 1)
        slowdown: float | None = None  # how much slower a setting runs beside ``at_once - 1`` others, once measured
        timing_started = time.monotonic()
        budget_s = max(limit_s * float(self.config.engine.pilot_timeout_frac), 30.0)  # type: ignore[attr-defined]
        try:
            grid = _optimise_search.scan_grid(block)
            inside = _optimise_search.in_each_run(block)
        except (KeyError, TypeError, ValueError):
            grid, inside = None, {}
        if grid is not None:
            probes, why = await _estimate.measure(
                self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(),  # type: ignore[attr-defined]
                grid, runs=runs, deterministic=deterministic, limit_s=limit_s, budget_s=budget_s, env=env,
                thresholds=thresholds, in_each_run=inside or None, at_once=at_once)
            if probes is None:
                # A setting that fails when timed is a setting the simulation fails at, as for a measurement: the same repair
                # as a failed run, before the protocol is frozen. Going on, the scan was sized from the plan's claim alone.
                self._log.warning("[execute] the simulation failed while FI timed the search's coarse scan %s", why)  # type: ignore[attr-defined]
                return self._sizing_failed(why)
            else:
                est = _estimate.estimate(grid, runs, deterministic, probes)
                if probes:
                    first_s = float(probes[0].first_s or probes[0].seconds)
                # The scan runs ``execution.settings_at_once`` settings at the same time (core/optimise.py::run_search), so
                # it is counted that way, with how much slower a setting runs beside the others on this machine, as a
                # measurement is (_size_the_run); one after another it was counted many times too long.
                if at_once > 1 and probes and _estimate.known_too_long(est, limit_s):
                    spent = time.monotonic() - timing_started
                    slowdown = await self._slowdown_at_once(runner, python, env, probes, runs, thresholds or {},
                                                            inside or None, at_once, max(0.0, budget_s - spent),
                                                            deterministic=deterministic, at_least=est.at_least)
                    if slowdown is not None or est.at_least:  # not measured: the least the scan can take
                        est = _estimate.estimate(grid, runs, deterministic, probes, at_once=at_once,
                                                 slowdown=slowdown or 1.0)
        if probes:
            _cost_model.keep_measured(self.quest_root, probes=probes, est=est, slowdown=slowdown, at_once=at_once,  # type: ignore[attr-defined]
                                      limit_s=limit_s, plan={"scan": scan}, scan_s=est.seconds if est is not None else None,
                                      design=_cost_model.design_key(block, runner.simulate))
        limit_s = min(limit_s, self._time_left_s())  # the timing spent the step's time too
        if per_setting is not None and (est is None or per_setting * scan > (est.work_seconds or est.seconds)):
            # The plan claims more than FI timed: its claim counts, with as many settings at once as the timing was counted at.
            n, slower = (est.at_once, est.slowdown) if est is not None else (1, 1.0)
            claim_s = per_setting * scan
            est = _estimate.Estimate(seconds=max(claim_s * slower / n, per_setting * slower) if n > 1 else claim_s,
                                     at_least=est is not None and est.at_least and n > 1, complete=True, cells=scan,
                                     trials=scan * runs, at_once=n, slowdown=slower, work_seconds=claim_s)
        if est is None:
            return None
        scan_alone = est.seconds  # the coarse scan's own seconds, before the search and the check are added to it
        # After the search and its check, every setting of the scan runs again at the best design found (core/optimise.py
        # ``run_at_best``), with at least two runs each for a simulation with randomness: its time, as a share of the scan's.
        # A scan that maps the design itself is not run again (its rows are already at the designs it scanned).
        try:
            maps = any(len(v) > 1 for k, v in dict(_optimise_search.scan_grid(block)).items()
                       if k in {str(d.get("name")) for d in block.get("design_variables") or [] if isinstance(d, dict)})
        except (KeyError, TypeError, ValueError):
            maps = False
        again = 0.0 if maps else 1.0 if deterministic else max(2, int(runs)) / max(1, int(runs))
        passed_s = 0.0  # that run's seconds, once they are in the study's estimate (``whole_study``)
        searched = 0
        sized: Any = None  # FI's size for the search (core/cost_model.py::search_plan), once the study was found too long
        size_args: tuple[int, str, int] | None = None  # what it is sized from, once the search was priced
        core_est: Any = None  # the scan and the search without the check, once the check was added
        check_s = 0.0
        checked = 0  # the evaluations of FI's check at finer settings, counted when they make the study too long
        whole: Any = None  # the scan with the search's evaluations, when one evaluation was timed
        alternatives_note = ""  # how many alternatives the search's evaluations are for, when the plan compares several
        alternatives = 1
        searching = 1  # how many of them the run searches
        per_alternative = 0
        probe_n = 0
        per_eval: float | None = None  # what one new design costs, once timed
        own_process_s: float | None = None
        wall_per_eval: float | None = None  # the search's seconds for each design, when processes evaluate several
        start_s: float | None = None  # and what is paid once: the processes' start, and their last designs run again
        lower = False
        if not _estimate.known_too_long(est, limit_s):
            # The search shares the scan's time (one deadline for both, core/optimise.py): every evaluation is a design
            # at the setting the plan holds, so it is priced at designs there, timed here: the search's baseline and one
            # other design (the first of optimise_search.sizing_designs that is not the baseline: the baseline itself may
            # have been computed before, by the checks or the scan, and kept), the slower of the two, never less than the
            # plan's own claim. The scan's first setting is another setting (another size, another alternative) and only
            # floors the price when the baseline alone was timed. Each evaluation is a whole setting with its runs.
            search_n = int(_optimisation_plan.evaluations(block)[0] or 0)
            # A study that compares named alternatives searches each one with the whole budget (the alternatives are
            # counted from the plan's own scan, core/optimise_search.py::compared_levels), and asks a few designs of every
            # alternative after the first before it is searched (compare): evaluations outside the budget, counted here.
            alternatives = searching = _optimise_search.level_count(block)
            per_alternative = search_n // alternatives if search_n else 0
            probe_n = (alternatives - 1) * _optimise_search.PROBE_DESIGNS if search_n and alternatives > 1 else 0
            per_eval = per_setting or None
            timed: list[tuple[str, Any]] = []  # (which design, its probe) of the search's designs timed here
            left = budget_s - (time.monotonic() - timing_started)
            if search_n and left >= 5:
                protocol_block = self._protocol_block(state)  # type: ignore[attr-defined]
                baseline = _optimise.complete_case(protocol_block, {}, keep_inside=True)
                allowance = max(60.0, 3.0 * limit_s / max(1, (scan + search_n) * runs))
                probe, why = await _estimate._time_one(
                    self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(),  # type: ignore[attr-defined]
                    baseline, runs=runs, deterministic=deterministic, timeout_s=int(max(5, min(allowance, left))),
                    env=env, thresholds=thresholds, in_each_run=inside or None, kind="search")
                if probe is None:
                    # The baseline is the first design the search evaluates: one it fails at is the same repair.
                    self._log.warning("[execute] the simulation failed while FI timed the search's baseline %s", why)  # type: ignore[attr-defined]
                    return self._sizing_failed(why)
                timed.append(("the baseline", probe))
                try:
                    designs = _optimise_search.sizing_designs(block)
                    base_key = _optimise_search._design_key(designs[0])
                    other = next((d for d in designs[1:] if _optimise_search._design_key(d) != base_key), None)
                except (KeyError, TypeError, ValueError, IndexError):
                    other = None
                left = budget_s - (time.monotonic() - timing_started)
                if other is not None and left >= 5:
                    fresh = _optimise.complete_case(protocol_block, dict(other), keep_inside=True)
                    probe, why = await _estimate._time_one(
                        self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(),  # type: ignore[attr-defined]
                        fresh, runs=runs, deterministic=deterministic, timeout_s=int(max(5, min(allowance, left))),
                        env=env, thresholds=thresholds, in_each_run=inside or None, kind="search")
                    if probe is not None:
                        timed.append(("a new design", probe))
                    else:
                        self._log.info("[execute] a new design of the search could not be timed %s", why)  # type: ignore[attr-defined]
                limit_s = min(limit_s, self._time_left_s())  # the timing spent the step's time too
            if len(timed) > 1:
                slowest = max(timed, key=lambda t: t[1].seconds)[1]
                if per_eval is None or slowest.seconds > per_eval:
                    per_eval = slowest.seconds
                # A timing that ran out of its time says only "at least"; so does the price it is part of.
                lower = any(p.at_least for _, p in timed)
                self._log.info(  # type: ignore[attr-defined]
                    "[execute] FI timed the search's designs at the setting the plan holds: %s; each evaluation is counted "
                    "at %s", "; ".join(f"{name} took {_estimate.plain_duration(p.seconds)}" for name, p in timed),
                    _estimate.plain_duration(per_eval or 0.0))
            elif search_n:
                # No design but the baseline was timed (none other in the space, its timing failed, or the timing's share
                # of the time was spent). The baseline alone may answer at once from a result kept by the checks, so the
                # scan's first timed setting, the first time it ran, floors the price, as it did before the search's own
                # designs were timed.
                per_eval = max(per_setting or 0.0, first_s, *(p.seconds for _, p in timed)) or None
                if timed and timed[0][1].at_least:  # the baseline ran out of its time: its cost may be more than any of these
                    lower = True
            shared: dict[str, Any] = {}  # what a design costs in a process that stays open, when FI may use one
            left = budget_s - (time.monotonic() - timing_started)
            if search_n and per_eval and left >= 5 and _workers.can_share(self.executor, search_n):  # type: ignore[attr-defined]
                shared = await _workers.measure(
                    self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(),  # type: ignore[attr-defined]
                    _trial_runner.study_entry(_trial_runner.entries(runner.simulate)), _optimise.workers_sample(block),
                    key=_workers.key_of(block, runner.simulate, thresholds),
                    objective=str(block["objective"]["quantity"]), at_once=at_once, runs=runs, base_seed=0, env=env,
                    thresholds=thresholds, in_each_run=inside or None,
                    errors=_optimise_search.error_names(self._protocol_block(state)), budget_s=left, log=self._log)  # type: ignore[attr-defined]
                shared = shared if shared.get("ok") else {}
                limit_s = min(limit_s, self._time_left_s())
            own_process_s = per_eval  # what a design costs in a process of its own (FI's check of the best design runs so)
            if shared:
                per_eval, start_s, lower = float(shared["alone_s"]), 2.0 * float(shared["start_s"]), False
            if search_n and per_eval:
                # The search asks for designs one at a time or several together (its starting points side by side, a
                # population, a simplex's corners), as the search itself shows when it is rehearsed (_search_rounds);
                # several together run ``at_once`` at a time, each as much slower as FI measured. Counted one after
                # another, a search that runs 8 at a time was counted several times too long.
                # One search is rehearsed (all alternatives search alike); what is counted is its rounds once for each
                # alternative the run searches, and the probes of every alternative after the first, asked together.
                # The rehearsal is part of the timing and held to its share: a search of many evaluations of a large
                # design took over 3 minutes to rehearse, unbounded, with nothing in the log.
                rehearse_s = max(budget_s - (time.monotonic() - timing_started), REHEARSAL_AT_LEAST_S)
                if at_once > 1:
                    self._log.info(  # type: ignore[attr-defined]
                        "[execute] FI rehearses the search on a stand-in to count how many designs it asks for at a time "
                        "(at most %s)", _estimate.plain_duration(rehearse_s))
                alone1, batches1, together1 = await asyncio.to_thread(_search_rounds, block, per_alternative, at_once,
                                                                      rehearse_s)

                def priced(searched_n: int) -> tuple[int, int, int, int]:
                    # Each design the plan names is one evaluation of each search, asked for alone (the rehearsal leaves
                    # them out: optimise_search.rehearse).
                    named_n = _named_evaluations(block, searched_n)
                    a, b, t = alone1 * searched_n + named_n, batches1 * searched_n, together1 * searched_n
                    if probe_n and at_once > 1:
                        b += (alternatives - 1) * math.ceil(_optimise_search.PROBE_DESIGNS / at_once)
                        t += probe_n
                    elif probe_n:
                        a += probe_n
                    return a, b, t, per_alternative * searched_n + probe_n + named_n

                # Every alternative is searched, until the simulation itself shows otherwise (below).
                alone, batches, together_n, search_n = priced(searching)
                if batches and slowdown is None and probes and _estimate.known_too_long(
                        _replace(est, seconds=est.seconds + per_eval * search_n), limit_s):
                    spent = time.monotonic() - timing_started
                    slowdown = await self._slowdown_at_once(runner, python, env, probes, runs, thresholds or {},
                                                            inside or None, at_once, max(0.0, budget_s - spent),
                                                            deterministic=deterministic)
                    if slowdown is not None and grid is not None:
                        est = _estimate.estimate(grid, runs, deterministic, probes, at_once=at_once,
                                                 slowdown=slowdown) or est
                        scan_alone = est.seconds

                def whole_study(a: int, b: int, t: int, n: int) -> _estimate.Estimate:
                    search_s = per_eval * (a + (b * slowdown if slowdown is not None else t))
                    if shared:
                        search_s = _workers.search_seconds(shared, a, b)
                    return _estimate.Estimate(seconds=est.seconds + search_s + scan_alone * again,
                                              at_least=est.at_least or lower,
                                              complete=est.complete, cells=scan + n, trials=(scan + n) * runs,
                                              once_s=est.once_s, once_axes=list(est.once_axes))

                together = whole_study(alone, batches, together_n, search_n)
                if (alternatives > 1 and _estimate.known_too_long(together, limit_s)
                        and not _estimate.known_too_long(whole_study(*priced(1)), limit_s)):
                    # Too long when every alternative is searched: the run searches only those that give results
                    # different from the first one's (compare), so FI asks the simulation, as the run will, before it
                    # says the study does not fit. Only when searching the first alone (with the others' probes) would
                    # fit: asking costs a few designs at every alternative, and a comparison of thousands of
                    # alternatives spent the whole sizing asking, for an answer that could not make it fit.
                    left = budget_s - (time.monotonic() - timing_started)
                    searching = await self._alternatives_that_differ(
                        state, block, runner, python, env, deterministic=deterministic, at_once=at_once,
                        thresholds=thresholds, left_s=left) or alternatives
                    if searching < alternatives:
                        alone, batches, together_n, search_n = priced(searching)
                        together = whole_study(alone, batches, together_n, search_n)
                if alternatives > 1:
                    alternatives_note = (
                        f" ({_optimise_search.compared_says(alternatives, _optimise_search.axis_names(block))}"
                        + (f", {searching} of them searched (the others give the first one's results)"
                           if searching < alternatives else ", each searched")
                        + f" with {per_alternative:,} evaluations, and {probe_n:,} evaluations that tell whether an "
                        "alternative gives the same results as the first)")
                    if searching < alternatives:
                        self._log.info(  # type: ignore[attr-defined]
                            "[execute] FI asked the simulation for %d designs at each of the %d alternatives the plan "
                            "compares; the others give the first one's results, so the search is counted for %d of "
                            "them, not %d", _optimise_search.PROBE_DESIGNS, alternatives, searching, alternatives)
                whole = together
                if shared and search_n:  # the first start of its processes is paid whatever the number of designs
                    wall_per_eval = max(0.0, together.seconds - est.seconds - scan_alone * again - start_s) / search_n
                passed_s = scan_alone * again
                if _estimate.known_too_long(together, limit_s):
                    est, searched = together, search_n
            # FI's check of the best design at finer settings runs after the search and is held to the same time limit
            # (core/optimise.py): its evaluations are counted at what one design costs here, at the least (a finer setting
            # costs more, so this is a lower bound; a check of 72 runs at ~75 minutes each was not counted and ran far past
            # the limit).
            try:
                check_n = int(_optimisation_plan.budget(block, random=runs_again).get("check") or 0)
            except (KeyError, TypeError, ValueError):
                check_n = 0
            unit = own_process_s or first_s or None
            finer_s: float | None = None
            finer_basis, finer_low = _cost_model.MEASURED, False
            check_batches: list[int] = []
            check_trials, check_together = 1, at_once
            if check_n and unit:
                # Whenever a check is planned, one design of it at its finest settings is timed: a finer setting costs far
                # more than one design of the search (a check of 72 runs at ~30 minutes each was counted at ~4 minutes a run).
                finer_s, finer_basis, finer_low, finer_mb = await self._time_finer_check(
                    block, state, runner, python, env, deterministic=deterministic, thresholds=thresholds, inside=inside,
                    left_s=budget_s - (time.monotonic() - timing_started), limit_s=limit_s)
                core_est = whole if whole is not None else est
                check_trials = max(1, int(_optimisation_plan.budget(block).get("check_runs") or 1))
                check_batches = _optimisation_plan.check_batches(block, random=runs_again)
                # The check runs its designs together like the search (every level, then every nudge, are one request each),
                # as many at a time as the computer's memory lets run, in whole waves, and as much slower beside each
                # other as FI measured (none measured: one after another). See core/cost_model.py::check_wall_s.
                check_together = _execution.at_once_for_memory(at_once, finer_mb)
                if finer_s is None:
                    self._log.info("[execute] the check of the best design is counted at the cost of one search design, at "  # type: ignore[attr-defined]
                                   "the least: one design of it at its finest settings could not be timed")
                per_trial = finer_s if finer_s else unit / runs
                check_s = _cost_model.check_wall_s(per_trial * check_trials, check_batches, at_once=check_together,
                                                   slowdown=slowdown)
                with_check = _replace(core_est, seconds=core_est.seconds + check_s, at_least=True)
                whole = with_check
                if _estimate.known_too_long(with_check, limit_s):
                    est, checked = with_check, check_n
                    if not searched and search_n:
                        searched = search_n
                    elif not searched:
                        searched = 0
            design_key = _cost_model.design_key(block, runner.simulate)
            _cost_model.keep_measured(self.quest_root, wall_per_evaluation_s=wall_per_eval, search_start_s=start_s, per_evaluation_s=per_eval, per_evaluation_at_least=lower, slowdown=slowdown,  # type: ignore[attr-defined]
                                      check_unit_s=unit if check_n else None,
                                      check_unit_basis="search-design lower bound",
                                      finer_unit_s=finer_s, finer_unit_basis=finer_basis, finer_unit_at_least=finer_low,
                                      scan_s=scan_alone,
                                      plan={"evaluations": search_n, "check_runs": check_n, "scan": scan, "runs_per_evaluation": runs,
                                            "check_batches": check_batches, "check_trials": check_trials,
                                            "check_at_once": check_together},
                                      design=design_key)
            size_args = (check_n, design_key, searched or checked)
            if not searched and not checked:
                # The line a person reads is the whole study: the scan alone said "about 6 minutes" of a search that ran
                # for hours.
                if whole is not None:
                    self._log.info("[execute] the search's coarse scan and its %s evaluations: %s (the coarse scan alone: "  # type: ignore[attr-defined]
                                   "%s)", f"{search_n:,}", _estimate.says(whole, limit_s),
                                   _estimate.plain_duration(est.seconds * _estimate.SAFETY))
                else:
                    self._log.info("[execute] the search's coarse scan: %s", _estimate.says(est, limit_s))  # type: ignore[attr-defined]
                # It fits, and a long study is still sped up before it runs (core/improve_speed.py), on the whole study's
                # estimate (the scan, the search and FI's check at finer settings); a kept speed-up times it all again.
                if not speed_done and grid is not None:
                    sped = await self._speed_up_if_long(
                        state, runner, python, env, grid, runs, thresholds or {}, inside or {},
                        whole if whole is not None else est, limit_s,
                        budget_s=max(0.0, budget_s - (time.monotonic() - timing_started)), probes=probes,
                        deterministic=deterministic,
                        extra_cells=_search_sample(self._protocol_block(state), block),  # type: ignore[attr-defined]
                        search_share=_search_share(whole if whole is not None else est, scan_alone))
                    if sped is not None and sped.get("kept"):
                        return await self._size_the_scan(state, runner, python, env, speed_done=True)
                    left_s = self._time_left_s()
                    study = whole if whole is not None else est
                    # the time left is what the timing left when the speed-up was not tried or refused at its gate
                    after = "the timing" if sped is None or sped.get("tried") is False else "the timing and the speed-up"
                    if left_s < limit_s and _estimate.known_too_long(study, left_s):
                        # The rounds spent the step's time and the study no longer fits what is left of it. Only a
                        # compute step has less left than its limit; it stops and is handed back here, although a
                        # commissioned search that never fitted is cut to its time (_run_up_to_the_limit): backlog item.
                        return self._stop_too_long(
                            f"the search's coarse scan and its {search_n:,} evaluations would take "
                            f"{'at least ' if study.at_least else 'about '}"
                            f"{_estimate.plain_duration(study.seconds * _estimate.SAFETY)}, more than the "
                            f"{_estimate.plain_duration(left_s)} left of the time allowed after {after}; FI does not "
                            "run a smaller study than the plan's")
                return None
        if not speed_done and grid is not None:
            # What FI runs is the same simulation, whatever the study is called: the speed-up a measurement gets is tried
            # here too, on the scan's settings and a few designs the search itself would try, before the study is sized.
            sped = await self._speed_up_if_long(
                state, runner, python, env, grid, runs, thresholds or {}, inside or {}, est, limit_s,
                budget_s=max(0.0, budget_s - (time.monotonic() - timing_started)), probes=probes,
                deterministic=deterministic,
                extra_cells=_search_sample(self._protocol_block(state), block),  # type: ignore[attr-defined]
                search_share=_search_share(est, scan_alone))
            if sped is not None and sped.get("kept"):
                return await self._size_the_scan(state, runner, python, env, speed_done=True)
        # The rehearsal and the speed-up spent the step's time too: the search, its deadline, the check's reserve and the
        # record of the cut are sized to what is left now (a search sized to the 593 s left before them got a 279 s run).
        limit_s = min(limit_s, self._time_left_s())
        if size_args is not None:
            sized = self._size_the_search(block, limit_s, size_args[0], scan_alone, size_args[1], size_args[2],
                                          after_s=scan_alone * again)
        text = self._too_long_text(est, limit_s, cut=False)
        if searched or checked:
            text = (f"the coarse scan's {scan:,} settings and the search's {searched:,} evaluations{alternatives_note}"
                    + (f" and FI's check of the best design at finer settings ({checked:,} runs)" if checked else "")
                    + f" would take "
                    f"{'at least ' if est.at_least else 'about '}{_estimate.plain_duration(est.seconds * _estimate.SAFETY)}"
                    f", more than the {_estimate.plain_duration(limit_s)} allowed (one new design takes about "
                    f"{'at least ' if lower else ''}{_estimate.plain_duration(per_eval or 0.0)}); FI does not run a smaller "
                    "study than the plan's")
        # The check's time comes out of the room for settings first: it is not a cost of each setting.
        # So is the run of every setting again at the best design: what is kept after the settings, not a cost of each.
        def no_pass(e: Any, has: bool) -> Any:
            return _replace(e, seconds=e.seconds - passed_s) if has and passed_s and e.seconds > passed_s else e

        fits_in = (self._what_fits(no_pass(core_est, True), limit_s, kept_s=(check_s + passed_s) * _estimate.SAFETY,
                                   search=True)
                   if checked and core_est is not None else
                   self._what_fits(no_pass(est, bool(searched)), limit_s,
                                   kept_s=passed_s * _estimate.SAFETY if searched else 0.0, search=True))
        if fits_in is not None:
            # FI's own check of the best design at finer settings runs after the search and is not in its budget: the plan
            # is told what it costs, so the scan and the search are sized to the time left.
            try:
                fits_in["check"] = int(_optimisation_plan.budget(block, random=runs_again).get("check") or 0)
            except (KeyError, TypeError, ValueError):
                pass
            build = _optimise_search.start_build(block)
            if build is not None:
                fits_in["start_build"] = build
            if alternatives > 1:
                # Where the search's evaluations come from, in FI's own numbers: the plan lowers them by comparing fewer
                # alternatives or by giving each a smaller budget.
                fits_in["alternatives"] = alternatives
                fits_in["alternatives_searched"] = searching
                fits_in["alternative_conditions"] = [str(k) for k in _optimise_search.compared_axes(block)]
                fits_in["alternative_names"] = _optimise_search.axis_names(block)
                fits_in["per_alternative"] = per_alternative
                fits_in["probes"] = probe_n
        # Not stopped while at least one design fits: the scan runs in the plan's order, then the search, then FI's check (the
        # time the check needs is kept for it), up to the time limit, and the paper says what ran and what did not.
        try:
            planned_search = int(_optimisation_plan.evaluations(block)[0] or 0)
            planned_check = int(_optimisation_plan.budget(block, random=runs_again).get("check") or 0)
        except (KeyError, TypeError, ValueError):
            planned_search = planned_check = 0
        one_s = per_eval or first_s or _estimate.cheapest_setting_s(probes)
        clock = _search_clock(sized, _cost_model.read(self.quest_root) if sized is not None else None, block,  # type: ignore[attr-defined]
                              limit_s=limit_s, check_s=check_s, scan_s=scan_alone,
                              design=size_args[1] if size_args is not None else "", searching=searching,
                              searched=bool(searched),
                              commissioned=getattr(self.config, "commission", None) is not None)  # type: ignore[attr-defined]
        if clock["usual_cut"]:
            # The measured time leaves the search none (a tiny limit), where FI's usual cut would give it some: that clock
            # stands. A commission's floor is still judged, on what that clock fits (_search_clock).
            self._log.info("[execute] the time allowed is too short to keep the measured time for the check and the "  # type: ignore[attr-defined]
                           "analysis and still search; the search keeps FI's usual cut")
        if clock["unsized"]:
            # What that clock fits has no number: the unsized case, said as _size_the_search says it.
            line = (f"FI could not work out how many evaluations the search can use in FI's usual cut ({clock['unsized']}), "
                    "so the plan's number stands and the search is stopped at the time limit.")
            self._log.warning("[execute] %s", line)  # type: ignore[attr-defined]
            print(f"[FI] {line}")
        # A resume or a repair sizes the study again from the plan FI already lowered: what it asked for stays in the record.
        asked, kept_to = planned_search, 0
        if (_whole_number(earlier.get("evaluations_lowered_to")) and _whole_number(earlier.get("evaluations"))
                and planned_search == int(earlier["evaluations_lowered_to"])):
            asked, kept_to = int(earlier["evaluations"]), int(earlier["evaluations_lowered_to"])
        fit_searches = clock["searches_that_fit"]  # a commissioned study: the searches its time fits, when fewer than it compares
        if clock["floor"] is not None:
            # Cut to the time, each search the run makes (one for each alternative it compares) would be too small to find
            # a good design: the plan is sent back, with these numbers, to compare fewer conditions or make one evaluation
            # cheaper. FI does not run a search too small to find anything and call its starting design the best found.
            # A commission's question cannot be sent back to be asked again: it searches as many alternatives as fit,
            # each with at least that many evaluations (the first alone when not even that fits), and says which were not.
            # Each design the plan names is evaluated once in each search, outside its budget but inside the time: the
            # search's own share of what fits is held to the fewest it needs (optimise_search.search_share, the rule the
            # record of the search uses too), and a search's time is that many and the named designs.
            _searches, fit_each, least, each = clock["floor"]
            if fit_searches is not None:
                if not fit_each:
                    # Not one evaluation of the search's own fits FI's estimate beyond the coarse scan and the designs the
                    # plan names: the first alternative still runs (its start and what the clock allows), and the record
                    # says the search was too small.
                    self._log.warning(  # type: ignore[attr-defined]
                        "[execute] the search: cut to the %s allowed, no evaluation %s fits FI's estimate of the time; it "
                        "runs%s, and the paper says the best design found may be far from the best",
                        _estimate.plain_duration(limit_s), _optimise_search.beyond_the_scan(block),
                        f" for the first of the {searching:,} alternatives only" if searching > 1 else " with its start")
                elif fit_each < least:
                    # Not even one search of that size fits: the first runs with what fits, and the record says it is
                    # too small to be sure of its best design.
                    self._log.warning(  # type: ignore[attr-defined]
                        "[execute] the search: cut to the %s allowed, the commissioned study fits one search of about %s "
                        "evaluations, fewer than the %s a search of this design needs; it runs%s, and the paper says the "
                        "best design found may be far from the best", _estimate.plain_duration(limit_s), f"{fit_each:,}",
                        f"{least:,}", f" for the first of the {searching:,} alternatives only" if searching > 1 else "")
                elif searching > 1:
                    self._log.warning(  # type: ignore[attr-defined]
                        "[execute] the search: cut to the %s allowed, the commissioned study fits %s search(es) of at "
                        "least %s evaluations, not one for each of the %s it compares; the alternatives after it are not "
                        "searched and the paper says so", _estimate.plain_duration(limit_s), f"{fit_searches:,}",
                        f"{least:,}", f"{searching:,}")
                if fits_in is not None:
                    fits_in["least_evaluations_per_search"] = least
                    fits_in["searches_that_fit"] = fit_searches
                    fits_in["evaluations_per_search_that_fit"] = fit_each
            else:
                # None of a search's own fits beyond the scan and the designs the plan names: said as the record says it
                # (optimise_search._left_out), never "about 0 evaluations".
                would = (f"about {each:,} evaluations" if each
                         else f"no evaluation {_optimise_search.beyond_the_scan(block)}")
                text = (f"cut to the {_estimate.plain_duration(limit_s)} allowed, the search would have {would} "
                        f"for each of the {searching:,} searches it makes"
                        + (f" ({_optimise_search.compared_says(alternatives, _optimise_search.axis_names(block))})"
                           if alternatives > 1 else "")
                        + f", fewer than the {least:,} a search over a design of "
                        f"{_optimise_search.Space(block['design_variables']).dims} numbers needs to find a good one (one new "
                        f"design takes about {_estimate.plain_duration(per_eval or 0.0)}); compare fewer conditions, put a "
                        "condition every run goes through in `in_each_run`, or make one evaluation cheaper")
                if fits_in is not None:
                    fits_in["least_evaluations_per_search"] = least
                    fits_in["evaluations_per_search_that_fit"] = each
                self._log.warning("[execute] the search: %s", text)  # type: ignore[attr-defined]
                return self._stop_too_long(text, fit=fits_in)
        if self._run_up_to_the_limit(
                runner, est, limit_s, one_s, kind="search", reserve_s=clock["reserve_s"],
                planned={"scan": scan, "evaluations": asked, "check_runs": planned_check,
                         **({"resumed_search_evaluations": started,
                             **({"runs_again_reserved": False} if uncounted else {})} if started else {}),
                         **({"evaluations_lowered_to": kept_to} if kept_to else {}),
                         **({"searches_that_fit": fit_searches,
                             "evaluations_per_search": clock["evaluations_per_search"]} if fit_searches else {})},
                detail=text, fit=fits_in, deadline_s=clock["deadline_s"]):
            # Only a study that goes on is made smaller in plan.md: one that stops as too long leaves the plan as it was;
            # so does one on FI's usual cut (its size was not worked out from a measured deadline).
            lowered = (self._lower_the_evaluations(state, block, sized, planned_search, alternatives, limit_s,
                                                   searches=fit_searches) if clock["measured"] and not started else 0)
            if lowered:
                record = _estimate.read_record(self.quest_root)  # type: ignore[attr-defined]
                if isinstance(record.get("truncated"), dict):
                    record["truncated"]["evaluations_lowered_to"] = int(lowered)
                    _estimate.write_record(self.quest_root, record)  # type: ignore[attr-defined]
            return None
        self._log.warning("[execute] the search's coarse scan: %s", text)  # type: ignore[attr-defined]
        return self._stop_too_long(text, fit=fits_in)

    async def _alternatives_that_differ(self, state: Any, block: dict[str, Any], runner: Any, python: Any, env: Any, *,
                                         deterministic: bool, at_once: int, thresholds: Any, left_s: float) -> int | None:
        """How many of the alternatives a study compares the run would search, by asking the simulation what the run asks
        (:func:`core.optimise_search.compare`): the same few designs (:func:`core.optimise_search.sizing_designs`) at every
        alternative, one of them once more at the first to see which results change by themselves, and the same rule for
        "gives the first one's results". ``None`` when it could not be asked in the time left or something did not answer
        (every alternative is then counted as searched)."""
        from time import monotonic as _clock  # the clock core/optimise.py judges its deadline by

        from . import optimise as _optimise

        if left_s < 15:
            return None
        try:
            levels = _optimise_search.compared_levels(block)
        except _optimise_search.TooManyAlternatives:
            return None  # far too many to ask: every alternative is counted as searched, and the time check says so
        try:
            designs = _optimise_search.sizing_designs(block)
            names = _optimise_search.compared_names(block, _optimise.watched_results(self._protocol_block(state) or {}, state.get("design")))  # type: ignore[attr-defined]
            cells = [_optimise_search.cell_of(_optimise_search.level_block(block, lv), d) for lv in levels for d in designs]
        except (KeyError, TypeError, ValueError):
            return None
        cells.append(dict(cells[0]))  # the first alternative's first design again
        module = runner.simulate.relative_to(self.quest_root).as_posix()  # type: ignore[attr-defined]
        known = ((_workers.found(self.quest_root, _workers.key_of(block, runner.simulate, thresholds)) or {})  # type: ignore[attr-defined]
                 if _workers.can_share(self.executor, _workers.SHARE_FROM) else {})  # type: ignore[attr-defined]
        workers = _workers.SearchWorkers(
            self.executor, python, self.quest_root, module, "run_cell" if deterministic else "run_trial",  # type: ignore[attr-defined]
            at_once=max(1, at_once), runs=1, base_seed=0, env=env, thresholds=thresholds,
            in_each_run=_optimise_search.in_each_run(block) or None, unsteady=known.get("unsteady") or (),
            limit_s=left_s + 60, log=self._log) if known.get("ok") else None  # type: ignore[attr-defined]
        try:
            got = await _optimise.evaluate_many(
                self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(),  # type: ignore[attr-defined]
                "run_cell" if deterministic else "run_trial", cells, at_once=max(1, at_once), runs=1, base_seed=0,
                deadline=_clock() + left_s, env=env, thresholds=thresholds,
                in_each_run=_optimise_search.in_each_run(block) or None, workers=workers)
        except Exception as exc:  # noqa: BLE001 -- the count stays the plan's whole count
            self._log.warning("[execute] FI could not ask the simulation which alternatives give different results (%r); "  # type: ignore[attr-defined]
                              "every alternative is counted as searched", exc)
            return None
        finally:
            if workers is not None:
                await workers.close()
        if workers is not None and workers.wrong:
            return None
        values = [a.get("values") if isinstance(a, dict) and isinstance(a.get("values"), dict) else None
                  for a, _err, _loaded in got]
        n = len(designs)
        replies = [values[i * n:(i + 1) * n] for i in range(len(levels))]
        return _optimise_search.alternatives_searched(block, levels, replies, values[-1], names)

    async def _pilot_gate(self, state: Any, runner: Any, python: Any, env: Any, grid: dict[str, list[Any]],
                          probes: list[_estimate.Probe], thresholds: dict[str, Any], limit_s: float,
                          budget_s: float) -> dict[str, Any] | None:
        """Read what the timed trials returned (:func:`core.run_estimate.pilot`). Nothing wrong: one line in run.log and the
        record in ``.fi/pilot_check.json`` (which QUALITY.md shows). Something wrong: a failed run for the existing repair of the
        simulation, with the exact finding (at most ``engine.exec_reflect_max_iterations`` repairs, counted in the record
        BEFORE the run goes back); what the repairs leave ends in the honest stop. Nobody is asked to debug."""
        from . import degenerate_results as _degenerate
        from . import hidden_check as _hidden

        protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        kinds = {str(m.get("id")): str(m.get("kind") or "") for m in protocol.get("metrics") or []
                 if isinstance(m, dict) and str(m.get("id") or "").strip()}
        total = sum(len(p.trials) for p in probes)
        if not total:
            return None  # nothing came back to read (a timed trial ran past its allowance)
        _grid, runs, _t = self._grid_and_runs(state)
        total_trials = _estimate.trial_count(grid, runs, runner.deterministic)
        allowance = max(60.0, 3.0 * limit_s / max(1, total_trials))
        record = _estimate.read_pilot_record(self.quest_root)  # type: ignore[attr-defined]
        repairs = int(record.get("repairs") or 0)
        # Once per version of the code: resizing the run does not change what the simulation does, so a reading already made
        # of this code (and these metrics) is reused, and its extra trials are not run again.
        code_key = _hidden.code_sha(self.quest_root) + "|" + ",".join(f"{k}:{v}" for k, v in sorted(kinds.items()))  # type: ignore[attr-defined]
        # The code part of a kept key is read by the rule it was made with (main's, for a record an older FI wrote).
        sha_now, _, kinds_now = code_key.partition("|")
        sha_kept, _, kinds_kept = str(record.get("code_key") or "").partition("|")
        seen = record.get("schema") == _estimate.PILOT_SCHEMA and bool(sha_now) and kinds_kept == kinds_now and _hidden.CodeNow(self.quest_root, sha_now).same(sha_kept)  # type: ignore[attr-defined]
        if seen and record.get("outcome") == "passed":
            self._log.info("[execute] the pilot has read this version of the simulation already: nothing was wrong")  # type: ignore[attr-defined]
            return None
        if seen and record.get("problem_items"):
            result = _estimate.Pilot(
                trials=int(record.get("trials") or 0), settings=int(record.get("settings") or 0),
                checked=[str(x) for x in record.get("metrics_read") or []],
                problems=[_estimate.PilotProblem(str(d.get("metric")), str(d.get("kind")), str(d.get("says")))
                          for d in record["problem_items"] if isinstance(d, dict)],
                unsure=[str(x) for x in record.get("not_ruled_out") or []],
                with_values=[str(x) for x in record.get("metrics_with_values") or []])
        else:
            # The extra trials come out of the sizing's own budget (at most half of it in all, across the rounds).
            left = max(0.0, budget_s / 2.0 - self._pilot_spent)
            began = time.monotonic()
            result = await _estimate.pilot(
                self.executor, python, self.quest_root,  # type: ignore[attr-defined]
                runner.simulate.relative_to(self.quest_root).as_posix(),  # type: ignore[attr-defined]
                grid, probes, kinds, deterministic=runner.deterministic, budget_s=left,
                allowance_s=allowance, env=env, thresholds=thresholds, exempt=_degenerate.expected_constants(protocol, state.get("design")),
                in_each_run=_in_run.of_study(protocol), protocol=protocol)
            self._pilot_spent += time.monotonic() - began
        base = {"trials": result.trials, "settings": result.settings, "metrics_read": result.checked,
                "not_ruled_out": result.unsure, "metrics_with_values": result.with_values, "schema": _estimate.PILOT_SCHEMA, "at": time.time(), "trial_count_read": total, "code_key": code_key,
                "problem_items": [{"metric": p.metric, "kind": p.kind, "says": p.says} for p in result.problems]}
        if result.unsure:
            self._log.info("[execute] the pilot could not try every combination of the small settings, so it says nothing of "  # type: ignore[attr-defined]
                           "%s", ", ".join(f"`{n}`" for n in result.unsure))
        if not result.problems:
            self._log.info("[execute] the pilot read %d trial(s) at %d setting(s): %d metric(s) of the protocol checked, nothing "  # type: ignore[attr-defined]
                           "wrong%s", result.trials, result.settings, len(result.checked),
                           f" (after {repairs} repair(s))" if repairs else "")
            _estimate.write_pilot_record(self.quest_root, {**base, "outcome": "passed", "repairs": repairs, "problems": []})  # type: ignore[attr-defined]
            self._note_not_done([], kind="never_a_number")  # type: ignore[attr-defined]
            return None
        says = [p.says for p in result.problems]
        iters = int(state.get("exec_reflect_iter") or 0)
        for line in says:
            self._log.warning("[execute] the pilot found: %s", line)  # type: ignore[attr-defined]
        left = _estimate.left_out_metrics(result, _estimate.headline_metrics(protocol)) if iters >= self.config.engine.exec_reflect_max_iterations else []  # type: ignore[attr-defined]
        if left:
            # The repairs ended and these results are still never a number: they are left out, with their reason in the record
            # the paper and QUALITY.md read (``not_done``), and the study runs for the results that have a value.
            sentence = {n: _estimate.left_out_sentence(n, result.settings) for n in left}
            self._note_not_done(  # type: ignore[attr-defined]
                [{"name": n, "sentence": sentence[n], "kind": "never_a_number"} for n in left], kind="never_a_number")
            _estimate.write_pilot_record(  # type: ignore[attr-defined]
                self.quest_root, {**base, "outcome": "passed", "repairs": repairs, "problems": [],
                                  "left_out": [{"metric": n, "says": sentence[n]} for n in left]})
            self._log.warning("[execute] %s; the study runs for the other %d result(s) that have a value",  # type: ignore[attr-defined]
                              "; ".join(sentence.values()), len(result.with_values))
            print(f"[FI] {len(left)} planned result(s) were never a number in the small trial run and are left out ("
                  + ", ".join(f"`{n}`" for n in left) + "); the study runs for the rest")
            return None
        if iters < self.config.engine.exec_reflect_max_iterations:  # type: ignore[attr-defined]
            # Counted BEFORE the run goes back: a quest killed here never repairs more often than it may.
            _estimate.write_pilot_record(  # type: ignore[attr-defined]
                self.quest_root, {**base, "outcome": "repairing", "repairs": repairs + 1, "problems": says})
            print("[FI] a small trial run before the study shows the simulation does not measure what the protocol names; "
                  "sending it back to be repaired")
            return self._code_review_failed_run(  # type: ignore[attr-defined]
                _estimate.directive(result), script=_split_run.SIMULATE_NAME, check="pilot_run")
        _estimate.write_pilot_record(  # type: ignore[attr-defined]
            self.quest_root, {**base, "outcome": "stopped", "repairs": repairs, "problems": says})
        return self._stop_before_run(  # type: ignore[attr-defined]
            "a small trial run before the study (" + f"{result.trials} trial(s) at {result.settings} setting(s)) showed: "
            + "; ".join(says),
            "cannot_repair",
            tried=[f"ran {result.trials} trial(s) of the simulation at {result.settings} setting(s) before the full study "
                   "and read what they returned",
                   *[_one(s) for s in says[:3]],
                   f"sent the simulation back to be repaired {iters} time(s) with this named; it still showed it"])

    def _design_after_sizing(self, state: Any) -> dict[str, Any] | None:
        """The state's design with the runs per setting FI lowered and the settings FI added to what a result may change with
        (:meth:`_settings_the_plan_left_out`, read from the protocol in force, so a study resumed after it has them too), or
        ``None`` when there are none."""
        from . import contract_parts as _parts

        sized = getattr(self, "_sized_protocol", None) or {}
        design = dict(state.get("design") or {})
        protocol = {**(design.get("protocol") if isinstance(design.get("protocol"), dict) else {}), **sized}
        in_force = self._protocol_block(state)  # type: ignore[attr-defined]
        inside = _in_run.of_study(in_force) or {}
        has = {str(m.get("id")): [d for d in m["depends_on"] if d in inside] for m in (in_force or {}).get("metrics") or []
               if isinstance(m, dict) and isinstance(m.get("depends_on"), list)} if inside else {}
        metrics = _parts.with_settings(protocol.get("metrics"), has)
        if metrics != (protocol.get("metrics") or []):
            protocol["metrics"] = metrics
        elif not sized and not getattr(self, "_settings_filled", False):
            return None
        design["protocol"] = protocol
        return design

    def _raise_runs_to_the_minimum(self, state: Any) -> int | None:
        """A plan that states fewer runs per setting than its own fewest (``runs_per_setting: 1`` beside
        ``min_runs_per_setting: 200``) contradicts itself: the minimum is what the plan says it needs to answer its question,
        so before the protocol is frozen FI makes the runs per setting that minimum, in plan.md as a version of the engine (no
        request to the plan's model). The run is then timed and, when it does not fit, cut or run up to the limit the same
        way as any other, with the paper saying so. The runs now planned, or ``None`` when the plan has no such conflict or
        plan.md could not be changed."""
        if _estimate.read_record(self.quest_root).get("reduced"):  # type: ignore[attr-defined]
            return None  # FI lowered the runs itself (for the time allowed, disclosed in the paper): a resume never undoes that
        protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        fewest, runs = protocol.get("min_runs_per_setting"), protocol.get("runs_per_setting")
        if not isinstance(fewest, (int, float)) or isinstance(fewest, bool) or int(fewest) <= max(1, int(runs or 1)):
            return None
        raised = int(fewest)
        path = _plan.plan_path(self.quest_root)  # type: ignore[attr-defined]
        try:
            text = path.read_text(encoding="utf-8")
            edited = _plan.edit_design_block(
                text, lambda d: {**d, "protocol": {**(d.get("protocol") or {}), "runs_per_setting": raised}})
            if edited is None or _plan.parse(edited).design is None:
                return None
            edited = _plan.refresh_model_section(edited)
            _plan.note_edit(self.quest_root, text)  # type: ignore[attr-defined]
            path.write_text(edited, encoding="utf-8")
            _plan.record_version(self.quest_root, edited, by="engine",  # type: ignore[attr-defined]
                                 note="runs per setting raised to the plan's own minimum, set by FI")
        except OSError as e:
            self._log.warning("[execute] FI could not raise the runs per setting in plan.md: %r", e)  # type: ignore[attr-defined]
            return None
        self._sized_protocol = {**(self._sized_protocol or {}), "runs_per_setting": raised}
        self._log.warning(  # type: ignore[attr-defined]
            "[execute] the plan runs %s per setting and also says it needs at least %s; FI runs %s per setting (the plan's own "
            "minimum) and times that", int(runs or 1), raised, raised)
        return raised

    def _set_protocol(self, protocol: dict[str, Any], note: str) -> bool:
        """``protocol``'s parts written into plan.md as a version of the engine, for the run, its freeze and its record."""
        path = _plan.plan_path(self.quest_root)  # type: ignore[attr-defined]
        try:
            text = path.read_text(encoding="utf-8")
            edited = _plan.edit_design_block(text, lambda d: {**d, "protocol": {**(d.get("protocol") or {}), **protocol}})
            if edited is None or _plan.parse(edited).design is None:
                return False
            edited = _plan.refresh_model_section(edited)
            _plan.note_edit(self.quest_root, text)  # type: ignore[attr-defined]
            path.write_text(edited, encoding="utf-8")
            _plan.record_version(self.quest_root, edited, by="engine", note=note)  # type: ignore[attr-defined]
        except OSError as e:
            self._log.warning("[execute] FI could not change plan.md: %r", e)  # type: ignore[attr-defined]
            return False
        self._sized_protocol = {**(getattr(self, "_sized_protocol", None) or {}), **protocol}
        return True

    def _moved_lost_check(self, state: Any, known: list[_estimate.Probe], probes: list[_estimate.Probe]) -> Any:
        """After FI made a numerical setting finer (``.fi/finer_before_the_run.json``): results the code gave at the plan's
        value and gives none of at the finer one (:func:`core.refinement_check.lost_after_move`, on FI's own timings of the same
        settings at both values). The code is sent back once to take the setting from the setting it is called with; the
        names are in the record first, so a second look judges the repaired code on them. Still missing then, or the repairs
        used up: the study goes on at the finer value and the record names them (``lost_left``), which the paper's Run
        paragraph says (a simulation may leave a result out on purpose at a finer value, so the finer study is not undone).
        ``None``: go on; otherwise the failed run that sends the code back."""
        record_path = self.quest_root / _refine.FIRST_RECORD  # type: ignore[attr-defined]
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        moved = record.get("moved") or {}
        if not moved or not record.get("before"):
            return None
        asked = [str(n) for n in record.get("lost") or []]
        lost = _refine.still_lost(asked, probes) if asked else _refine.lost_after_move(
            known, probes, {n: m["to"] for n, m in moved.items()})
        if not lost:
            if record.get("lost_left"):
                record_path.write_text(json.dumps({k: v for k, v in record.items() if k != "lost_left"}, default=str), encoding="utf-8")
            return None
        said = ", ".join(f"`{n}` {m['from']:g} to {m['to']:g}" for n, m in moved.items())
        shown = ", ".join(f"`{n}`" for n in lost[:12]) + (f" and {len(lost) - 12} more" if len(lost) > 12 else "")
        iters = int(state.get("exec_reflect_iter") or 0)
        if asked or iters >= self.config.engine.exec_reflect_max_iterations:  # type: ignore[attr-defined]
            if record.get("lost_left") != lost:
                record_path.write_text(json.dumps({**record, "lost_left": lost}, default=str), encoding="utf-8")
                self._log.warning("[execute] after FI made %s finer the simulation gives no number of %d result(s) it gave at "  # type: ignore[attr-defined]
                                  "the plan's value: %s; the study goes on and the paper says so", said, len(lost), shown)
            return None
        record_path.write_text(json.dumps({**record, "lost": lost}, default=str), encoding="utf-8")  # counted BEFORE it goes back
        self._log.warning("[execute] after FI made %s finer the simulation gives no number of %d result(s) it gave at the plan's "  # type: ignore[attr-defined]
                          "value: %s; sending it back to be repaired", said, len(lost), shown)
        print(f"[FI] {len(lost)} result(s) the simulation gave at the plan's numerical settings it does not give at the finer ones "
              "FI chose; sending it back to be repaired")
        return self._code_review_failed_run(  # type: ignore[attr-defined]
            f"FI made the numerical setting(s) {said} finer after your code was written, to see whether the results still move. "
            f"At the plan's value your code gave a number for each of these {len(lost)} result(s); at the finer value it gives "
            f"none: {shown}.\n\nRead every numerical setting from `cell` by name and work out every other level of it "
            "(halved, finer, more terms) from that value; never write the plan's value into the script as a constant or compare "
            "a setting with one. Keep everything else as it is.", script=_split_run.SIMULATE_NAME, check="pilot_run")

    def _put_back(self, before: dict[str, Any]) -> bool:
        """The plan's own numerical settings back in the plan. The record first, so a stop in between never leaves the paper
        saying a change the plan no longer has; it keeps ``before`` until the plan is written, so a resume finishes this."""
        record_path = self.quest_root / _refine.FIRST_RECORD  # type: ignore[attr-defined]
        was = record_path.read_text(encoding="utf-8")
        record_path.write_text(json.dumps({"moved": {}, "before": before}, default=str), encoding="utf-8")
        if not self._set_protocol(before, "the plan's numerical settings put back: the finer ones did not fit the time"):
            record_path.write_text(was, encoding="utf-8")  # the plan could not be put back: the study is still the finer one
            return False
        record_path.write_text(json.dumps({"moved": {}}), encoding="utf-8")
        return True

    async def _finer_first(self, state: Any, runner: Any, python: Any, env: Any, probes: list[_estimate.Probe],
                           est: _estimate.Estimate, limit_s: float, budget_s: float, inside: Any,
                           thresholds: Any) -> dict[str, Any] | None:
        """Before a study that fits its time runs: the settings FI just timed are run again at the next finer value of each
        numerical setting (core/refinement_check.py). One whose results still move is set to that value, and looked at again
        from there, while the study at the finer value fits the time by the cost measured on those settings. The plan's
        parts as they were before the change, or ``None`` when nothing was changed. Looked at once for a study. A simulation
        with random numbers is left to the check after the run: from a few trials, noise reads as a result that moves (on a
        stored study it made one setting four times as long, which the check after the run did not bear out)."""
        record_path = self.quest_root / _refine.FIRST_RECORD  # type: ignore[attr-defined]
        plan = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        items = _refine.one_value(plan)
        if record_path.is_file() or not items or not runner.deterministic:
            return None
        measured = [{"cell": p.cell, "metrics": {n: {"values": [t.get(n) for t in p.trials]} for t0 in p.trials[:1] for n in t0}}
                    for p in probes if p.trials and not p.at_least]
        names = self._headline_result_names(state, plan)  # type: ignore[attr-defined]
        now, pending, cost, ran = {n: items[n]["search"] for n in items}, dict(items), 1.0, 0
        moved: dict[str, Any] = {}
        started = time.monotonic()
        spare_s = min(max(60.0, budget_s), max(0.0, limit_s - est.seconds * _estimate.SAFETY) / 2)
        try:
            for _step in range(MAX_FINER_STEPS):
                left_s = spare_s - (time.monotonic() - started)
                levels = {n: {**item, "search": now[n], "check": [finer]} for n, item in pending.items()
                          if (finer := _refine.next_finer(item, now[n])) is not None}
                if not levels or left_s < 30:
                    break
                found = await self._await_with_heartbeat(_refine.run(  # type: ignore[attr-defined]
                    self.executor, python, self.quest_root, {**plan, "numerical_settings": levels},  # type: ignore[attr-defined]
                    deterministic=runner.deterministic, timeout_s=int(left_s), env=env, thresholds=thresholds or {},
                    in_each_run=inside, names=names, at_once=self._settings_at_once(),  # type: ignore[attr-defined]
                    measured=[{**m, "cell": {**m["cell"], **now}} for m in measured]),
                    label="trying the study's numerical settings at finer values")
                pending = {}
                for n, got in found["settings"].items():
                    ran = max(ran, int(got.get("settings_run") or 0))
                    seconds = got.get("seconds") or []
                    if got.get("verdict") != "not_converged" or len(seconds) != 2 or got.get("not_run"):
                        continue
                    more = max(1.0, seconds[1] / seconds[0]) if seconds[0] > 0 else 1.0
                    if est.seconds * cost * more * _estimate.SAFETY > limit_s - (time.monotonic() - started):
                        self._log.info("[execute] results still move at a finer %s, but the study would not fit its time there", n)  # type: ignore[attr-defined]
                        continue
                    cost *= more
                    now[n] = levels[n]["check"][0]
                    moved[n] = {"from": items[n]["search"], "to": now[n], "worst": got.get("worst")}
                    pending[n] = items[n]
        except Exception as e:  # noqa: BLE001 -- the plan's own values stand; the check after the run still judges them
            self._log.warning("[execute] the study's numerical settings could not be tried at finer values: %r", e)  # type: ignore[attr-defined]
            return None
        finally:
            self._pilot_spent += time.monotonic() - started
        finer = _refine.with_values(plan, {n: m["to"] for n, m in moved.items()}) if moved else plan
        changed = {k: v for k, v in finer.items() if v != plan.get(k)}
        if changed and not self._set_protocol(changed, "finer numerical settings, set by FI: results still moved at the plan's"):
            return None
        before = {k: plan[k] for k in changed}
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps({"moved": moved, "settings_run": ran, "before": before}, default=str), encoding="utf-8")
        if not changed:
            self._log.info("[execute] the study's numerical settings are fine enough on the settings tried, or no finer one fits")  # type: ignore[attr-defined]
            return None
        said = ", ".join(f"{n} {m['from']:g} -> {m['to']:g}" for n, m in moved.items())
        self._log.warning("[execute] results still moved at the plan's numerical settings, so the study runs finer: %s", said)  # type: ignore[attr-defined]
        print(f"[FI] Results still moved at the plan's numerical settings, so the study runs finer: {said}")
        self._pilot_spent = 0.0  # the finer study is timed as a new one, with the timing's own allowance
        return before

    def _lower_the_runs(self, state: Any, runs: int, fit: _estimate.Fit, est: _estimate.Estimate, limit_s: float,
                        grid: dict[str, list[Any]], protocol: dict[str, Any], *, topic: bool = False,
                        over_topic: str = "", unconfirmed: bool = False) -> dict[str, Any] | None:
        """FI's own smaller run: the same settings with ``fit.runs`` runs each, written into plan.md as a version of the engine
        (no request to the plan's model). The record of it (the plain note the paper states, the precision those runs give,
        and whether they are fewer than the plan's minimum), or ``None`` when plan.md could not be changed. ``topic``: the
        limit is the one the topic states; ``over_topic``: why that limit cannot be met even so (the run then has the plan's
        minimum and is over it). ``None`` for a commissioned study, whose runs FI never lowers on its own: its plan is asked
        to make the study smaller instead (:meth:`_resize_commissioned`)."""
        if getattr(self.config, "commission", None) is not None:  # type: ignore[attr-defined]
            return None
        fewer = int(fit.runs)
        path = _plan.plan_path(self.quest_root)  # type: ignore[attr-defined]
        try:
            text = path.read_text(encoding="utf-8")
            edited = _plan.edit_design_block(
                text, lambda d: {**d, "protocol": {**(d.get("protocol") or {}), "runs_per_setting": int(fewer)}})
            if edited is None or _plan.parse(edited).design is None:
                return None
            edited = _plan.refresh_model_section(edited)
            _plan.note_edit(self.quest_root, text)  # type: ignore[attr-defined]
            path.write_text(edited, encoding="utf-8")
            _plan.record_version(self.quest_root, edited, by="engine",  # type: ignore[attr-defined]
                                 note="fewer runs per setting, so the experiment fits the time allowed, set by FI")
        except OSError as e:
            self._log.warning("[execute] FI could not lower the runs per setting in plan.md: %r", e)  # type: ignore[attr-defined]
            return None
        whose = "the topic's limit" if topic else "the time allowed"
        cells = _estimate.cell_count(grid)
        if over_topic:
            note = (f"{over_topic} FI lowered the runs per setting from {runs} to the plan's minimum of {fewer} and kept all "
                    f"{cells} setting(s); the experiment is expected to take about "
                    f"{_estimate.plain_duration(fit.seconds * _estimate.SAFETY)}, over the topic's limit; the checks, "
                    "thresholds and tolerances are unchanged.")
        else:
            note = (f"FI made the experiment smaller so that it fits {whose} ({_estimate.plain_duration(limit_s)}): it would "
                    f"have taken {self._padded(est)}. FI lowered the runs per setting from {runs} to {fewer} and kept all "
                    f"{cells} setting(s); the checks, thresholds and tolerances are unchanged.")
        if fit.below_plan:
            note += (f" That is fewer than the {fit.plan_floor} runs per setting the plan allows at the least ("
                     + ("its minimum and its precision target" if fit.precision_known else "its stated minimum")
                     + f"): {'the topic' + chr(39) + 's time limit' if topic else 'the time allowed'} asked for it, so the plan's "
                     "minimum number of runs is a part of the study not fully done"
                     + ("; the results that rest on these runs are listed in the quality report." if unconfirmed else "."))
        elif not _estimate.floor_is_stated(protocol) and topic and not over_topic:
            note += (" The plan states no fewest number of runs per setting; for the topic's own limit FI goes down to "
                     f"{_estimate.fewest_for_topic(protocol, grid, runs)} at the least.")
        precision = _estimate.expected_precision(protocol, fewer, est.spreads) if fit.precision_known else None
        if precision is not None:
            note += (f" With {fewer} runs per setting"
                     + (" (a part of the study with fewer runs of its own is not that precise)"
                        if any(r and r < fewer for r in _optimise_search.part_runs(grid)) else "")
                     + f", the 95% interval of `{precision['metric']}` is about "
                     f"±{precision['half_width']:g} ({precision['how']})"
                     + (f"; the plan's target is ±{precision['target']:g}" if precision.get("target") else "") + ".")
        elif not fit.precision_known:
            metric, _kind = _estimate.precision_metric(protocol)
            note += (f" The precision {fewer} runs per setting give for `{metric}` was not known before the run: the timed "
                     "trials did not show its spread, so the 95% interval is the one the run itself gives.")
        self._log.warning("[execute] %s", note)  # type: ignore[attr-defined]
        print(f"[FI] {note}")
        return {"note": note, "from": {"grid": grid, "runs_per_setting": runs},
                "to": {"grid": grid, "runs_per_setting": fewer}, "limit": "topic" if topic else "execution.timeout_s",
                "below_plan_minimum": bool(fit.below_plan), "plan_minimum": fit.plan_floor, "precision": precision,
                "precision_known": bool(fit.precision_known),
                # why the run is over the topic's limit: sized to the plan's minimum (no fewer runs meet it), or, set when the
                # cut is timed again, still over it after the cut (_size_the_run)
                "over_topic_limit": "at_plan_minimum" if over_topic else False}

    def _resizes_done(self) -> int:
        """How many times the plan of this commissioned study was made smaller by :meth:`_resize_commissioned`, from
        plan.md's own versions (so a resume counts what an earlier session asked)."""
        from .engine_base import RESIZE_NOTE

        return sum(1 for row in _plan.history(self.quest_root)  # type: ignore[attr-defined]
                   if str(row.get("by")) == "engine" and str(row.get("note") or "") == RESIZE_NOTE)

    def _resize_calls_used(self) -> int:
        """The model calls the re-sizes of this study have made so far, from its record (:data:`RESIZE_CALLS_FILE`); a
        record that cannot be read counts as every call made, so a re-size is never asked past the cap."""
        path = self.quest_root / ".fi" / RESIZE_CALLS_FILE  # type: ignore[attr-defined]
        if not path.is_file():
            return 0
        try:
            return int(json.loads(path.read_text(encoding="utf-8")).get("calls") or 0)
        except (OSError, ValueError, TypeError, AttributeError):
            return MAX_RESIZE_CALLS

    def _resize_calls_record(self, calls: int) -> None:
        path = self.quest_root / ".fi" / RESIZE_CALLS_FILE  # type: ignore[attr-defined]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"calls": int(calls)}), encoding="utf-8")

    async def _resize_commissioned(self, state: Any, est: _estimate.Estimate, limit_s: float,
                                   probes: list[Any]) -> bool | None:
        """A commissioned grid FI's timing says does not fit ``limit_s``: FI does not leave any of its settings out on its own
        (a commission's study is not FI's to cut), so the plan's model is asked to make it smaller, told what FI measured
        (:func:`core.engine_base._resize_request`: the time all settings together and the longest one may take, what each part
        takes and the fewest runs it may have, what a cut costs, the rules its answer is held to, the commission's block). The answer is merged into plan.md
        only when FI's own reading keeps every comparison and counts it smaller (:func:`core.engine_base._resize_answer_taken`;
        a refused answer is asked once more with FI's reason), and the caller times the new study again before anything runs.
        At most :data:`MAX_RESIZES` times (the second told FI's timing of the first answer), on the first design, before the
        freeze, and only when at least one setting fits. ``True`` when plan.md was rewritten, ``False`` when the plan was
        asked and no answer could be used (it is not asked again), ``None`` when it was not asked."""
        from .engine_base import (_RESIZE_PARTS, RESIZE_NOTE, _fit_count_sentence, _resize_answer_taken, _resize_request,
                                  _resize_scope)

        done = self._resizes_done()
        path = _plan.plan_path(self.quest_root)  # type: ignore[attr-defined]
        fit = self._what_fits(est, limit_s)
        if (getattr(self.config, "commission", None) is None or done >= MAX_RESIZES or not fit  # type: ignore[attr-defined]
                or int((state or {}).get("iteration", 0) or 0) > 0 or _frozen.load(self.quest_root) is not None  # type: ignore[attr-defined]
                or not path.is_file() or not _estimate.one_fits(_estimate.cheapest_setting_s(probes), limit_s)):
            return None
        try:
            before = (_plan.raw_design_block(path.read_text(encoding="utf-8")) or {}).get("protocol")
        except OSError:
            return None
        if not isinstance(before, dict):
            return None
        why = self._over_text(est, limit_s, fit)
        try:
            block = self._commission_block(state)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 -- the request goes without the commission's block
            block = ""
        again = (f"FI timed the smaller study you gave before: {why}. Make it smaller again, by the same rules."
                 if done else "")
        request = _resize_request(why, est, limit_s, before, probes, commission=block, again=again)
        fewest = _estimate.fewest_runs_by_part(before, probes)

        def finish(text: str) -> str:
            return _resize_answer_taken(before, text, getattr(self, "_answer_refused", None), fewest)

        # The calls of every re-size together stay within MAX_RESIZE_CALLS, counted in the quest's record: an ask whose
        # answer is refused is asked once more with FI's reason, the second one too when the first needed no retry (a
        # study was handed back over one such answer with a call left).
        used = self._resize_calls_used()
        allowed = min(2, MAX_RESIZE_CALLS - used)
        if allowed <= 0:
            return None
        self._log.warning("[execute] %s; FI asks the plan to make the commissioned study smaller to the time it measured "  # type: ignore[attr-defined]
                          "(%d of %d)", why, done + 1, MAX_RESIZES)
        print("[FI] The study does not fit the time it has; FI asks the plan to make it smaller to the time it measured, "
              "and times the smaller study before it runs.")
        self._resize_calls_record(used + allowed)  # as if every allowed call were made: a session cut short asks no more
        calls_before = int(getattr(self, "_plan_chat_calls", 0) or 0)
        text_before = path.read_text(encoding="utf-8")
        written: dict[str, Any] | None = None
        try:
            written = await self._revise_plan_parts(request, path, by="engine", scope=_resize_scope(before),  # type: ignore[attr-defined]
                                                    finish=finish, note=RESIZE_NOTE, max_calls=allowed)
        except ValueError as exc:  # no answer could be used: plan.md is as it was, and the study is handed back
            self._log.warning("[execute] the plan's answer to make the study smaller could not be used (%s)",  # type: ignore[attr-defined]
                              " ".join(str(exc).split())[:600])
            return False
        except Exception as exc:
            try:
                unchanged = path.read_text(encoding="utf-8") == text_before
            except OSError:
                unchanged = False
            if unchanged:
                raise  # nothing was written: the error is the sizing's, as any other
            self._log.warning("[execute] the ask to make the study smaller stopped with plan.md changed (%s); FI times "  # type: ignore[attr-defined]
                              "the plan as it is now", " ".join(str(exc).split())[:300])
        finally:
            self._resize_calls_record(used + min(allowed, int(getattr(self, "_plan_chat_calls", 0) or 0) - calls_before))
        # plan.md was written: the study is timed again whatever happens next. Its protocol is read from plan.md, or from
        # the version FI kept of it when plan.md cannot be read just now.
        after: Any = None
        for source in (path, self.quest_root / ".fi" / "plan_versions" / f"plan.v{(written or {}).get('version')}.md"):  # type: ignore[attr-defined]
            try:
                after = (_plan.raw_design_block(source.read_text(encoding="utf-8")) or {}).get("protocol")
                break
            except OSError:
                continue
        after = after if isinstance(after, dict) else {}
        # The smaller study is the design the run, its freeze and the step's record hold (_design_after_sizing).
        self._sized_protocol = {**(getattr(self, "_sized_protocol", None) or {}),
                                **{k: after[k] for k in (*_RESIZE_PARTS, "simplifications") if k in after}}
        self._log.warning("[execute] plan.md was made smaller (version %s): %s; FI times the smaller study again",  # type: ignore[attr-defined]
                          (written or {}).get("version"), _fit_count_sentence(before, after))
        return True

    async def _time_finer_check(self, block: dict[str, Any], state: Any, runner: Any, python: Any, env: Any, *,
                                deterministic: bool, thresholds: Any, inside: Any, left_s: float,
                                limit_s: float) -> tuple[float | None, str, bool, float | None]:
        """Seconds one RUN of FI's check takes at its finest numerical settings, or ``None`` when the plan names no finer
        setting or it could not be timed in the time left; where the number comes from; whether it is only a lower bound (the
        timing hit its allowance); and the most memory (MB) the timed process held, when known. One design of the check is
        timed as the check runs it (the process start and the loading once, then its ``check_runs`` runs of the simulation:
        :func:`core.run_estimate._time_one` with ``runs=check_runs``) and divided by its ``check_runs``: the check's run count
        (``optimisation_plan.budget(block)["check"]``) is designs times ``check_runs``, so the number of runs times this is
        the designs times one whole design, and the start-up is counted once per design, not once per run. A failure here is
        not the run's: the check is then counted at the search design's cost, as a lower bound, and the log says so."""
        from . import optimise as _optimise
        from . import optimisation_plan as _optimisation_plan
        from . import optimum_check as _optimum_check

        none: tuple[float | None, str, bool, float | None] = (None, _cost_model.MEASURED, False, None)
        if left_s < 5:
            return none
        try:
            level = (_optimum_check.levels_of(block).get("levels") or [{}])[-1]
            if not level:
                return none
            check_runs = max(1, int(_optimisation_plan.budget(block).get("check_runs") or 1))
            cell = _optimise.complete_case(self._protocol_block(state), dict(level), keep_inside=True)  # type: ignore[attr-defined]
            probe, why = await _estimate._time_one(
                self.executor, python, self.quest_root, runner.simulate.relative_to(self.quest_root).as_posix(),  # type: ignore[attr-defined]
                cell, runs=check_runs, deterministic=deterministic, timeout_s=int(max(5, min(limit_s / 4.0, left_s))), env=env,
                thresholds=thresholds, in_each_run=inside or None, name="pilot_finer", kind="search")
        except Exception as exc:  # noqa: BLE001 -- an optional timing must never stop a run
            self._log.info("[execute] FI could not time one run of its check at finer settings (%r)", exc)  # type: ignore[attr-defined]
            return none
        if probe is None:
            self._log.info("[execute] FI could not time one run of its check at finer settings (%s); the check is counted "  # type: ignore[attr-defined]
                           "at the cost of one search design, at least", str(why)[:200])
            return none
        # Only a design the timing ran whole is a measurement: one cut by its allowance, or stopped early and extrapolated,
        # is what the design costs at the least.
        whole = 1 if deterministic else check_runs
        low = bool(probe.at_least) or 0 < int(probe.timed_trials or 0) < whole  # (0: a probe made by hand)
        if low:
            self._log.info("[execute] one design of the check at finer settings was timed on %d of its %d run(s)%s: %s per "  # type: ignore[attr-defined]
                           "design is a lower bound, and the check is counted at least at that",
                           int(probe.timed_trials or 0), whole, " (the allowance for the timing ran out)" if probe.at_least else "",
                           _estimate.plain_duration(float(probe.seconds)))
        return (float(probe.seconds) / check_runs, "measured, includes the start of the process", low,
                getattr(probe, "peak_mb", None))

    def _size_the_search(self, block: dict[str, Any], limit_s: float, check_runs: int, scan_s: float, design: str,
                         cut: Any, after_s: float = 0.0) -> Any:
        """How many evaluations the search may use, from FI's own cost model (:func:`core.cost_model.search_plan`) and not from
        the plan's count: what the time allowed leaves after the coarse scan, FI's check of the best design (its runs times
        one measured run at the finest settings, at most half the limit) and the analysis, over what one evaluation was
        measured to cost. ``None`` when the study was not cut. When nothing per evaluation was measured the model gives no
        number and the plan's count and FI's usual reserve stand; that is said in the log and on the console."""
        if not cut:
            return None
        model = _cost_model.read(self.quest_root)
        if model is None:
            return None
        # What fits counts each design the plan names once in each search (outside the search's budget, inside the time);
        # the size check takes them off again (optimise_search.search_share).
        planned = _planned_evaluations(block)
        plan = _cost_model.search_plan(model, limit_s, planned_evaluations=planned, check_runs=check_runs, scan_s=scan_s,
                                         after_s=after_s, design=design,
                                         margin=_estimate.SAFETY)
        if plan.evaluations is None:
            line = (f"FI could not work out how many evaluations the search can use ({plan.why or 'nothing was measured'}), "
                    "so the plan's number stands and the search is stopped at the time limit.")
            self._log.warning("[execute] %s", line)  # type: ignore[attr-defined]
            print(f"[FI] {line}")
        elif plan.why:
            self._log.info("[execute] the search's size: %s", plan.why)  # type: ignore[attr-defined]
        return plan

    def _lower_the_evaluations(self, state: Any, block: dict[str, Any], plan: Any, planned: int, alternatives: int,
                               limit_s: float, searches: int | None = None) -> int:
        """The search's evaluations FI's cost model gives, written into plan.md as a version of the engine (only
        ``evaluation_budget``; no request to the plan's model), when that is fewer than the plan's. The evaluations
        now in plan.md when it was written; ``0`` when it was not (the plan's own count fits, or plan.md cannot be changed: a frozen
        protocol, a redesign, an unreadable plan): the search is then stopped by its deadline alone."""
        # (the designs the plan names are counted in what fits, never in the search's budget: taken off)
        count = int(plan.evaluations or 0) - _named_evaluations(block, searches or alternatives)
        # ``searches``: a commissioned study that searches only that many of its alternatives (the time fits no more);
        # the evaluations are shared among those, so the plan's are compared for those searches alone.
        base = planned * searches // max(1, alternatives) if searches else planned
        if not base or count <= 0 or count >= base:
            return 0
        if _frozen.load(self.quest_root) is not None or int(state.get("iteration", 0) or 0) > 0:  # type: ignore[attr-defined]
            self._log.info("[execute] the protocol is frozen: the search keeps its %s evaluations and stops at the time "  # type: ignore[attr-defined]
                           "FI worked out for it", f"{planned:,}")
            return 0
        budget = block.get("evaluation_budget") if isinstance(block.get("evaluation_budget"), dict) else None
        if budget is None:
            return 0
        starts, per_start = int(budget["starts"]), int(budget["per_start"])
        factor = count / base
        new_per = max(1, int(per_start * factor))
        new_starts = starts
        if per_start * factor < 1:
            new_starts = max(1, int(starts * per_start * factor))
        path = _plan.plan_path(self.quest_root)  # type: ignore[attr-defined]
        try:
            text = path.read_text(encoding="utf-8")

            def change(d: dict[str, Any]) -> dict[str, Any]:
                protocol = dict(d.get("protocol") or {})
                opt = dict(protocol.get("optimisation") or {})
                opt["evaluation_budget"] = {**(opt.get("evaluation_budget") or {}), "starts": new_starts, "per_start": new_per}
                return {**d, "protocol": {**protocol, "optimisation": opt}}

            edited = _plan.edit_design_block(text, change)
            if edited is None or _plan.parse(edited).design is None:
                return 0
            edited = _plan.refresh_model_section(edited)
            _plan.note_edit(self.quest_root, text)  # type: ignore[attr-defined]
            path.write_text(edited, encoding="utf-8")
            _plan.record_version(self.quest_root, edited, by="engine",  # type: ignore[attr-defined]
                                 note="fewer search evaluations, so the search, its check and the analysis fit the time allowed, set by FI")
        except OSError as e:
            self._log.warning("[execute] FI could not lower the search's evaluations in plan.md: %r", e)  # type: ignore[attr-defined]
            return 0
        new_total = new_starts * new_per * max(1, searches or alternatives)
        line = (f"FI made the search smaller so that it fits the time allowed ({_estimate.plain_duration(limit_s)}): the plan "
                f"asked for {planned:,} evaluations; one takes {'under a second' if (plan.wall_per_evaluation_s or 0.0) < 1.0 else 'about ' + _estimate.plain_duration(plan.wall_per_evaluation_s or 0.0)}, "
                f"and the coarse scan, FI's check of the best design and the analysis need the rest, so the search is given "
                f"{new_total:,} ({new_starts:,} starting points of {new_per:,}"
                + (f" for each of {searches:,} of the {alternatives:,} alternatives; the others are not searched"
                   if searches and searches < alternatives else "")
                + "). The checks, thresholds and tolerances are unchanged.")
        self._log.warning("[execute] %s", line)  # type: ignore[attr-defined]
        print(f"[FI] {line}")
        sized_block = {**block, "evaluation_budget": {**budget, "starts": new_starts, "per_start": new_per}}
        self._sized_protocol = {**(getattr(self, "_sized_protocol", None) or {}), "optimisation": sized_block}
        _cost_model.keep_measured(self.quest_root, plan={"evaluations_planned": planned, "evaluations_set": new_total})  # type: ignore[attr-defined]
        return new_total

    def _size_edit_after_read(self) -> bool:
        """Whether FI made the search smaller in plan.md from its cost model (the grid's lowered runs keep their own label):
        a person who read the plan before then did not read the protocol that runs (the record of who approved it says so)."""
        try:
            after = False  # an FI edit of the search's size counts only if no person approved the plan later
            for row in _plan.history(self.quest_root):  # type: ignore[attr-defined]
                if str(row.get("by")) == "user":
                    after = False
                elif str(row.get("by")) == "engine" and str(row.get("note") or "").startswith("fewer search evaluations"):
                    after = True
            return after
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _too_long_text(est: _estimate.Estimate, limit_s: float, cut: bool = True) -> str:
        at_once = f" with {est.at_once} running at the same time" if est.at_once > 1 else ""
        return (f"the experiment's {est.cells:,} settings would take {'at least ' if est.at_least else 'about '}"
                f"{_estimate.plain_duration(est.seconds * _estimate.SAFETY)}{at_once}, more than the "
                f"{_estimate.plain_duration(limit_s)} allowed; FI does not run a smaller study than the plan's settings"
                + (", and they cannot fit even with the fewest runs per setting the plan allows" if cut else ""))

    def _sizing_failed(self, why: str, text: str | None = None) -> dict[str, Any]:
        """A failed run for the existing repair of the simulation: it failed while the experiment was timed, at the setting
        named in ``why``."""
        text = text or f"FI ran a trial of the simulation to time the experiment before the study, and it failed {why}"
        return {
            "exec_result": {
                "returncode": 1, "duration_s": 0.0, "timed_out": False, "stdout_tail": "", "stderr_tail": text[-2000:],
                "packages_note": getattr(self, "_packages_note", ""), "failed_script": _split_run.SIMULATE_NAME,
                "flat_output": "", "numeric_warnings": [],
            },
            "figures": [], "figure_records": {}, "result_json": {}, "exec_patch_pending": False,
            "result_json_replicates": [], "result_json_deterministic": False, "result_json_trials": False,
            "result_json_replicate_seed_ignored": False, "result_json_no_random_source": False,
        }

    async def _small_run(self, state: Any, py: Any, exec_env: Any, *, baseline: bool = True) -> Any:
        """FI's small run of the simulation on the code as it is (core/small_run.py), or ``None`` when the simulation does
        not follow the trial contract (``run_trial`` / ``run_cell`` in simulate.py). A run of the same code and settings is
        not made again: its record (``.fi/small_run.json``) is read back."""
        from . import small_run as _small

        simulate = self.quest_root / "code" / _split_run.SIMULATE_NAME  # type: ignore[attr-defined]
        if not getattr(self, "_trial_mode", False) or not simulate.is_file():
            return None
        protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        from . import optimisation_plan as _optim
        from . import optimise as _optimise

        # A search for the best design runs on its coarse scan's settings, with the search's baseline design and every
        # value it compares inside each run, as the search calls the simulation: a fault there would otherwise be met
        # first by the known-answer checks, on their own few repairs.
        block = _optimise.block_of(protocol)
        search = block is not None or _optim.has_block(state.get("design"))
        if search and block is None:
            return None
        self._small_run_ctx = (state, py, exec_env)
        if search:
            try:
                grid = _optimise_search.scan_grid(block)
            except (KeyError, TypeError, ValueError):
                return None  # a block the scan cannot be built from is reported by the run
        else:
            grid = _optimise_search.study_grid(protocol) if isinstance(protocol.get("grid"), dict) else {}  # knows its sub-studies
        thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None
        deterministic = "run_trial" not in set(getattr(self, "_trial_entries", set()) or ())
        inside = (_optimise_search.in_each_run(block) or None if search
                  else protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else None)
        key = _small.key_of(simulate, grid, deterministic, thresholds, inside,
                            _optimise_search.cell_of(block, dict((block.get("baseline") or {}).get("values") or {}))
                            if search and isinstance(block.get("baseline"), dict) else None)
        record = _small.read_record(self.quest_root)  # type: ignore[attr-defined]
        module = simulate.relative_to(self.quest_root).as_posix()  # type: ignore[attr-defined]
        from . import review_pairs as _pairs

        hidden = _pairs.plan_values(protocol)  # hidden on the numbers FI recorded, before they are printed
        if record.get("key") == key:
            self._small_run_note = _small.reader_text(record, hidden=hidden)
            baseline_rows: list[dict[str, Any]] = []
            if search and baseline and not record.get("crashed") and "baseline" not in record:
                found = await _small.baseline_answer(
                    self.executor, py, self.quest_root, module, block,  # type: ignore[attr-defined]
                    timeout_s=_small.budget(self.config.execution.timeout_s), env=dict(exec_env or {}),  # type: ignore[attr-defined]
                    thresholds=thresholds, reads=baseline_rows)
                _small.update_record(self.quest_root, baseline=found)  # type: ignore[attr-defined]
                record = _small.read_record(self.quest_root)  # type: ignore[attr-defined]
            elif search and baseline and not record.get("crashed") and "design_reads" not in record:
                baseline_rows = _optimise.baseline_rows(self.quest_root, module)  # type: ignore[attr-defined]
            if search and baseline and not record.get("crashed") and "design_reads" not in record:
                # a run of this code made without the search's own calls (a repair's check of the small run): its rows are
                # on disk, judged as a new run's are
                design = await self._small_design_reads(
                    py, module, block, _small.SmallRun(_small.stored_settings(self.quest_root, grid, record)),  # type: ignore[attr-defined]
                    exec_env, thresholds, baseline_rows if record.get("baseline") is not None else None)
                if design is not None:
                    _small.update_record(self.quest_root, design_reads=design)  # type: ignore[attr-defined]
                    record = _small.read_record(self.quest_root)  # type: ignore[attr-defined]
            return record
        paired = any(isinstance(m, dict) and m.get("paired") for m in protocol.get("metrics") or [])
        got = await _small.run(
            self.executor, py, self.quest_root, module, grid,  # type: ignore[attr-defined]
            deterministic=deterministic, timeout_s=_small.budget(self.config.execution.timeout_s),  # type: ignore[attr-defined]
            env=dict(exec_env or {}), thresholds=thresholds, paired=paired, in_each_run=inside,
            # its settings at the same time, as the study's run starts them: each may use the whole time
            at_once=self._settings_at_once(), log=self._log)  # type: ignore[attr-defined]
        if search and baseline and not got.crashed:
            # the search's own evaluation of its baseline design, judged as the search judges it (_small_run_checks)
            baseline_rows: list[dict[str, Any]] = []
            got.baseline = await _small.baseline_answer(
                self.executor, py, self.quest_root, module, block,  # type: ignore[attr-defined]
                timeout_s=_small.budget(self.config.execution.timeout_s), env=dict(exec_env or {}),  # type: ignore[attr-defined]
                thresholds=thresholds, reads=baseline_rows)
            # which design variables each kind of call read at each alternative the small run ran (the scan rows' own
            # search is sent back, _small_run_checks)
            got.design = await self._small_design_reads(py, module, block, got, exec_env, thresholds,
                                                        baseline_rows if got.baseline is not None else None)
        _small.write_record(self.quest_root, key, got)  # type: ignore[attr-defined]
        self._small_run_note = _small.reader_text(got.record(), hidden=hidden)
        self._log.info("[execute] FI's small run before the code is read: %s", got.says())  # type: ignore[attr-defined]
        return _small.read_record(self.quest_root)  # type: ignore[attr-defined]

    async def _small_design_reads(self, py: Any, module: str, block: dict[str, Any], run_: Any, exec_env: Any,
                                  thresholds: Any, baseline_rows: Any) -> dict[str, Any] | None:
        """:func:`core.small_run.design_reads` within the small run's time; a check that could not be made is a warning
        and no claim (nothing here stops the quest)."""
        from . import small_run as _small

        try:
            return await _small.design_reads(
                self.executor, py, self.quest_root, module, block, run_,  # type: ignore[attr-defined]
                timeout_s=_small.budget(self.config.execution.timeout_s), env=dict(exec_env or {}),  # type: ignore[attr-defined]
                thresholds=thresholds, baseline_rows=baseline_rows)
        except Exception as exc:  # noqa: BLE001 -- a check that could not run is not a fault of the code
            self._log.warning("[execute] FI could not record which design variables the small run's calls read: %s", exc)  # type: ignore[attr-defined]
            return None

    async def _small_run_gate(self, state: Any, py: Any, exec_env: Any) -> dict[str, Any] | None:
        """Before the code is read: FI runs the simulation on a small case (core/small_run.py). A crash (it cannot be loaded,
        or most trials of a setting fail) goes to the repair of a failed run with the place and the traceback, while a
        repair is left; then the code is read with what the run gave. ``None`` to go on."""
        from . import small_run as _small

        record = await self._small_run(state, py, exec_env)
        from .design_moves import disclose as _disclose_moves  # each design variable moved once, said (core/design_moves.py)
        await _disclose_moves(self, state, py, exec_env, record)
        from .same_option import disclose as _disclose_same  # two options that are one, said (core/same_option.py)
        await _disclose_same(self, state, py, exec_env, record)
        if record and not record.get("crashed"):
            checked = await self._small_run_checks(state, record)
            if checked is not None:
                return checked
            simulate = self.quest_root / "code" / _split_run.SIMULATE_NAME  # type: ignore[attr-defined]
            return self._unread_in_small_run(state, record, simulate) or self._unused_in_small_run(state, simulate)
        if not record or not record.get("crashed"):
            return None
        if int(state.get("exec_reflect_iter") or 0) >= self.config.engine.exec_reflect_max_iterations:  # type: ignore[attr-defined]
            self._log.warning("[execute] FI's small run still fails (%s) and no repair is left; the study's own run "  # type: ignore[attr-defined]
                              "and its checks decide", record.get("says"))
            return None
        settings = [_small.Setting(str(s.get("key") or ""), int(s.get("planned") or 0), int(s.get("ok") or 0),
                                   int(s.get("failed") or 0), bool(s.get("timed_out")),
                                   [(str(r), int(n)) for r, n in s.get("reasons") or []])
                    for s in record.get("settings") or [] if isinstance(s, dict)]
        tb = ""
        try:
            for path in sorted((self.quest_root / _small.DIR).glob("s*/cell*.out.jsonl")):  # type: ignore[attr-defined]
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line) if line.strip().startswith("{") else {}
                    if isinstance(row, dict) and row.get("traceback"):
                        tb = str(row["traceback"])
                        break
                if tb:
                    break
        except (OSError, ValueError):
            tb = ""
        for s in settings:
            if s.fault and not s.traceback:
                s.traceback = tb
                break
        message = _small.SmallRun(settings, str(record.get("load_error") or "")).directive(self._level_rule(state, self.quest_root / "code" / _split_run.SIMULATE_NAME))  # type: ignore[attr-defined]
        self._log.warning("[execute] FI's small run of the simulation failed before the code is read (%s); sending it "  # type: ignore[attr-defined]
                          "to be repaired", record.get("says"))
        return self._code_review_failed_run(message, script=_split_run.SIMULATE_NAME,  # type: ignore[attr-defined]
                                            check="small_run_crash")

    async def _small_run_checks(self, state: Any, record: dict[str, Any]) -> dict[str, Any] | None:
        """The small run against the frozen plan (core/small_run.py): the shape of each number the plan declares one per
        run, for a search the search's own judgement of its baseline design (objective and each constraint), a result the
        plan declares and no trial returned, and FI's analysis on the small run's trials (whatever ``engine.pipeline_gate``
        says). A result the plan states is a curve or a map in each run is never sent back (FI keeps one number per run, so
        a trial that returned the curve would fail): a line only. An exact fault is sent back to the code once per quest
        (its kind and quantity; for the study's own analysis, what it stopped with), on a counter of its own in ``.fi/small_run.json`` capped by
        ``engine.exec_reflect_max_iterations``; it never spends a crash repair, and a spent crash counter never blocks it. After that, and for everything a small sample can explain, a line in plan.md and
        run.log and a fact for the code's reader. Nothing here stops the quest. ``None`` to go on."""
        from . import agent_coder as _agent_coder
        from . import optimise as _optimise
        from . import small_run as _small

        protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        if not isinstance(protocol, dict):
            return None
        protocol = await self._settings_the_plan_left_out(state, protocol, record)
        block = _optimise.block_of(protocol)
        # the scan rows' own search first: a repair of it changes what every row computes and returns
        faults = list(_small.design_faults(record)) if block is not None else []
        faults += list(_small.judge_baseline(block, record)) if block is not None else []
        named = {f.quantity for f in faults if f.send}
        faults += [f for f in _small.shape_faults(protocol, record) if f.quantity not in named]
        named |= {f.quantity for f in faults if f.send}
        faults += [f for f in _small.missing_outputs(protocol, record) if f.quantity not in named]
        # a result the plan states is a curve or a map, returned as one number: said, never sent (FI keeps numbers only)
        faults += [f for f in _small.unheld_shapes(protocol, record) if f.quantity not in named]
        faults += await self._small_run_analysis(state, protocol, record, search=block is not None)
        sent_for_design = (self.quest_root / _optimise.UNREAD_SENT).is_file()  # type: ignore[attr-defined]
        if block is not None and sent_for_design and not any(f.kind == _small.DESIGN for f in faults):
            # sent back once for the rows' own search and quiet now: the reader must not take the missing in-row search
            # for a fault to restore
            note = getattr(self, "_small_run_note", "") or ""
            if _small.REPLACED not in note:
                self._small_run_note = (note + "\n" if note else "") + _small.REPLACED
        if not faults:
            return None
        ledger = _small.sent(_small.read_record(self.quest_root))  # type: ignore[attr-defined]
        agents_round = (_agent_coder.last_round_ended(self.quest_root)  # type: ignore[attr-defined]
                        if getattr(self, "_repairs_go_to", "") == "agent" else None)
        if agents_round is not None:
            ledger = _small.taken_up(ledger, agents_round)
        if (self.quest_root / _optimise.UNREAD_SENT).is_file():  # type: ignore[attr-defined]
            # sent once already (here or by the search's coarse scan): once per quest, whichever found it
            ledger["faults"] = [*ledger["faults"], _small.design_fault_key()]
        cap = int(self.config.engine.exec_reflect_max_iterations)  # type: ignore[attr-defined]
        new = [f for f in faults if f.send and f.key not in ledger["faults"]]
        # the simulation first: an analysis that cannot read what the simulation does not return is not the analysis' fault
        analysis = {"derive.py", _ANALYSIS_FILE}
        to_send = [f for f in new if f.script not in analysis] or [f for f in new if f.script in analysis][:1]
        # the scan rows' own search goes alone, with its own words: the others are judged again on the repaired code
        to_send = [f for f in to_send if f.kind == _small.DESIGN] or to_send
        if to_send and ledger["count"] < cap:
            # what the trials returned when a result that can never get a value went to the simulation: its function is
            # sent next only when they return something new (small_run.never_value)
            then = {**(ledger.get("returned") or {}), **{f.key: sorted(str(n) for n in record.get("returned") or [])
                                                         for f in to_send if f.fact == _small.NEVER and f.script != "derive.py"}}
            _small.update_record(self.quest_root, **{_small.SENT: {  # type: ignore[attr-defined]
                "faults": ledger["faults"] + [f.key for f in to_send], "count": ledger["count"] + 1,
                **({"last": {"round": agents_round, "faults": [f.key for f in to_send]}} if agents_round is not None else {}),
                **{k: v for k, v in ledger.items() if k == "asked_again"}, **({"returned": then} if then else {})}})
            for f in faults:
                if f not in to_send and not (f.send and f.key not in ledger["faults"]):
                    self._small_run_fact(f, after="sent" if f.send else "")
            script = to_send[0].script
            self._log.warning("[execute] %s Sending %s back to be repaired (%d of at most %d send-back(s) of the small "  # type: ignore[attr-defined]
                              "run).", " ".join(f.why for f in to_send), script, ledger["count"] + 1, cap)
            if to_send[0].kind == _small.DESIGN:
                print(f"[FI] in the small run the scan's rows did not use the design FI gave them; sending {script} back to "
                      "be repaired")
            else:
                print(f"[FI] the small run gives something other than the plan declares; sending {script} back to be repaired")
            if to_send[0].kind == _small.DESIGN:
                # the rows run a search of their own: FI's search replaces it (never "repair the code to the plan")
                message = _small.design_message(record["design_reads"])
                check = "small_run_design_unread"
                try:
                    marker = self.quest_root / _optimise.UNREAD_SENT  # type: ignore[attr-defined]
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text(json.dumps({"found_by": "small_run", **record["design_reads"]}, indent=1,
                                                 default=str) + "\n", encoding="utf-8")
                except OSError as exc:  # the small run's own ledger still holds it; the coarse scan may send it again
                    self._log.warning("[execute] FI could not write down that it sent the simulation back for this: %r",  # type: ignore[attr-defined]
                                      exc)
            elif script == _ANALYSIS_FILE:
                # the study's own analysis stopped on the small run's trials (small_run.analysis_split)
                # (or read a result under a name no trial returned: small_run.names_not_returned)
                message = ("FI ran the simulation on a small case before the study, then ran the study's analysis "
                           f"({script}) on the trials it recorded, as the study's own run will:\n"
                           + "\n".join(f"- {f.why}" for f in to_send)
                           + f"\n\nRepair {script} so that it runs to the end on any record the study can give (a setting "
                           "or a result may have few values, or none). Do not change the simulation, the plan's "
                           "quantities or the values it gives each run. Keep everything else as it is.")
                check = "small_run_analysis"
            else:
                message = ("FI ran the simulation on a small case before the study and compared what it gave with the "
                           "frozen plan:\n" + "\n".join(f"- {f.why}" for f in to_send)
                           + "\n\nRepair the code so that it gives what the plan declares, in the form the plan declares. "
                           "Do not change the plan's quantities or the values it gives each run. Keep everything else as "
                           "it is.")
                check = "small_run_plan"
            failed = self._code_review_failed_run(message, script=script, check=check)  # type: ignore[attr-defined]
            if script == "derive.py":
                failed["exec_result"]["failed_body"] = to_send[0].body
            # its own counter (in .fi/small_run.json): ``execute_reflect`` spends no crash repair on it and needs none left
            failed["exec_result"]["gate_repair"] = True
            return failed
        for f in faults:
            self._small_run_fact(f, after="" if not f.send else "sent" if f.key in ledger["faults"] else "spent")
        return None

    async def _settings_the_plan_left_out(self, state: Any, protocol: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        """A number the small run returned per value of what each run compares inside it, where the plan says it changes with
        none of those settings: the plan or the code is wrong, and the plan's own list is a model's answer that leaves these
        settings out for every number at once now and then (a right program was sent back for it until the study stopped). So
        before the code is blamed the plan's model is asked that question afresh, once per number of a design
        (:func:`core.contract_parts.changes_inside_a_run`; it is not told what the code gave). The settings it now names are
        put into the plan (plan.md, and the frozen protocol as an amendment FI makes) and the study goes on; a number it still
        gives none for, or gives others for than the code's numbers are per value of (:func:`core.small_run.given_along`), is
        the code's fault, as before. Never for what a search judges a design by (one number per design, whatever the plan's
        answer), nor once the study has results. Returns the protocol to judge the small run by."""
        from . import contract_parts as _parts
        from . import small_run as _small
        from .engine_base import _LEFT_OUT_APPROVER, _LEFT_OUT_SOURCE, _parse_json_lenient

        inside = _in_run.of_study(protocol) or {}
        searched = {*_parts.searched_numbers(protocol), *_in_run.search_one_number_names(protocol)}
        names = [f.quantity for f in _small.shape_faults(protocol, record) if f.quantity not in searched]
        if not names or getattr(self, "_client", None) is None or self._study_results_recorded():  # type: ignore[attr-defined]
            return protocol
        ledger, frozen = _small.sent(record), _frozen.load(self.quest_root) is not None  # type: ignore[attr-defined]
        asked = ledger.get("asked_again") or {}
        about = {n: _parts.asked_about(protocol, n) for n in names}
        answered = {n for n in names if (asked.get(n) or {}).get("of") == about[n]}
        # A later design round before the freeze is read from the study's saved state, which plan.md does not change: what
        # was answered for this design is put back there. In plan.md, or a frozen protocol, a setting missing since then
        # was taken out by a person.
        said = {n: asked[n]["settings"] for n in answered
                if not frozen and int(state.get("iteration", 0) or 0) > 0}
        design = {**(state.get("design") or {}), "protocol": protocol}
        to_ask = [n for n in names if n not in answered]

        async def ask(prompt: str) -> str:
            return await self._chat(prompt, node="plan_contract")  # type: ignore[attr-defined]

        if to_ask:
            try:
                got = await _parts.changes_inside_a_run(design, to_ask, ask, lambda t: _parse_json_lenient(t, node="plan_contract"),
                                                        self._prompts)  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001 -- the small run's own judgement stands
                self._log.warning("[execute] FI could not ask the plan again what a result changes with", exc_info=True)  # type: ignore[attr-defined]
                got = None
            if got is not None:  # an answer FI could not use is no answer: asked again when the code is next judged
                said.update({n: got.get(n) or [] for n in to_ask})
        found = {n: s for n, s in said.items() if s and _small.given_along(record, n, inside, s)}
        now = {**protocol, "metrics": _parts.with_settings(protocol["metrics"], found)}
        if found:
            line = ("The plan had left out that " + "; ".join(f"`{n}` may change with " + ", ".join(f"`{s}`" for s in v)
                                                             for n, v in found.items())
                    + " (one run is given all of these values). FI's small run gave more than one number per run for "
                    + ("it" if len(found) == 1 else "each") + ", and the plan's model, asked again without being told so, named "
                    "the settings; FI added them to the plan before the study ran.")
            if frozen:
                self._amend_by_fi({**design, "protocol": now}, source=_LEFT_OUT_SOURCE,  # type: ignore[attr-defined]
                                  approver=_LEFT_OUT_APPROVER, why=line, results_seen=False)
            planned = (_plan.load_design(self.quest_root)[0] or {}).get("protocol") or {}  # type: ignore[attr-defined]
            metrics = _parts.with_settings(planned.get("metrics"), found)
            written = metrics == planned.get("metrics") or self._set_protocol(
                {"metrics": metrics}, "settings a result may change with, left out of the plan, added by FI")
            (getattr(self, "_sized_protocol", None) or {}).pop("metrics", None)  # not a size: :meth:`_design_after_sizing`
            if not written and not frozen and int(state.get("iteration", 0) or 0) == 0:
                return protocol  # plan.md is what this round reads, and it could not be changed
            self._note_unread_setting(line, why="FI's small run before the code is read")
            if isinstance(state.get("design"), dict):
                state["design"] = {**design, "protocol": now}  # what the rest of this step reads
                self._settings_filled = True  # and the study's saved state with it (:meth:`_design_after_sizing`)
        if to_ask and all(n in said for n in to_ask):
            # after the plan holds them: a study stopped in between asks again
            _small.update_record(self.quest_root, **{_small.SENT: {**ledger, "asked_again": {  # type: ignore[attr-defined]
                **asked, **{n: {"of": about[n], "settings": found.get(n, [])} for n in to_ask}}}})
        return now if found else protocol

    def _small_run_fact(self, fault: Any, *, after: str = "") -> None:
        """A fault of the small run that is not sent back (now): one line in plan.md and run.log, and a fact for the code's
        reader. ``after``: ``"sent"`` for an exact fault sent back once already, ``"spent"`` when no send-back is left."""
        line = fault.why + {"sent": " It was sent back to be repaired once and is still there; the study runs with it.",
                            "spent": " No send-back of the small run is left (engine.exec_reflect_max_iterations); the "
                                     "study runs with it."}.get(after, "")
        note = getattr(self, "_small_run_note", "") or ""
        if fault.why not in note:
            self._small_run_note = (note + "\n" if note else "") + line
        self._note_unread_setting(line, why="FI's small run before the code is read")

    async def _small_run_analysis(self, state: Any, protocol: dict[str, Any], record: dict[str, Any], *,
                                  search: bool) -> list[Any]:
        """FI's analysis (derive.py) run on the small run's trials (core/pipeline_gate.py ``analysis_gate`` on
        ``.fi/small_run/raw``), whatever ``engine.pipeline_gate`` says, and split by evidence (core/small_run.py
        ``analysis_split``, ``no_value``): the :class:`core.small_run.Fault` s it gives. Only when FI writes the analysis
        and the small run recorded its trials, or when the analysis is the study's own ``experiment.py`` (the coding agent
        wrote it): that script is run the same way, and a run of it that stopped is sent back to it (``analysis_split``).
        The result is kept in the small run's record for the same code."""
        import shutil

        from . import analysis_frame as _analysis
        from . import pipeline_gate as _gate
        from . import small_run as _small

        raw = self.quest_root / _small.TRIALS_PATH  # type: ignore[attr-defined]
        code = self.quest_root / "code"  # type: ignore[attr-defined]
        fis = self._analysis_on()
        # a search study's own analysis reads FI's record of the search (its best design, its evaluations), which the small
        # run does not make: run on the small run's trials it would stop on a script that is right
        own = not fis and not search and (code / _analysis.EXPERIMENT_FILE).is_file() \
            and (code / _split_run.SIMULATE_NAME).is_file()
        if state.get("no_simulation_resolved") or not raw.is_file() \
                or not ((fis and (code / "derive.py").is_file()) or own):
            return []
        docker = self.config.execution.sandbox == "docker"  # type: ignore[attr-defined]
        h = hashlib.sha256(str(record.get("key") or "").encode())
        for path in sorted(code.rglob("*.py")):
            if not ({".git", "__pycache__", "tests"} & set(path.relative_to(code).parts)):
                h.update(path.relative_to(code).as_posix().encode())
                h.update(path.read_bytes().replace(b"\r\n", b"\n"))
        key = h.hexdigest()[:20]
        kept = record.get("analysis") if isinstance(record.get("analysis"), dict) else {}
        if kept.get("key") == key and isinstance(kept.get("calls"), list):
            got = _gate.GateResult(**{k: v for k, v in kept.items() if k in _gate.GateResult.__dataclass_fields__})
            missing = [m for m in kept.get("no_value") or [] if isinstance(m, dict)]
            calls = [c for c in kept["calls"] if isinstance(c, dict)]
        else:
            work = self.quest_root / _small.DIR / "analysis"  # type: ignore[attr-defined]
            shutil.rmtree(work, ignore_errors=True)
            try:
                got = await _gate.analysis_gate(self.quest_root, code, protocol, search=search,  # type: ignore[attr-defined]
                                                sandbox=self.config.execution.sandbox,  # type: ignore[attr-defined]
                                                timeout_s=_small.budget(self.config.execution.timeout_s),  # type: ignore[attr-defined]
                                                raw_dir=raw.parent, work_dir=work)
                # the declared results FI's own record of that run holds no value of (core/analysis_frame.py)
                first = _analysis.read_record(work)
                missing = [m for m in _analysis.not_computed(first) if m["status"] == "missing"]
            except Exception as exc:  # noqa: BLE001 -- a check that could not run is not a fault of the code
                self._log.warning("[execute] FI's analysis could not be run on the small run's trials: %s", exc)  # type: ignore[attr-defined]
                return []
            finally:
                shutil.rmtree(work, ignore_errors=True)
            # The analysis again on every planned setting only where it can tell something: not after a first run that ran out
            # of time, was not checked, or left no record of its own, unless the small run returned no trial at all (the first
            # run then had nothing to analyse, and a function that reads nothing is still told apart on the planned settings).
            trusted = isinstance(first.get("derived"), dict) and not first.get("from_earlier_run")
            usable = got.kind != _gate.TIME and (_small.no_trial_values(raw) or (got.kind != _gate.NOT_CHECKED and trusted))
            # (FI's record of each call of a study's function is made by FI's analysis only)
            calls = await self._small_run_reach(protocol, code, raw, search=search) if usable and fis and not docker else []
            _small.update_record(self.quest_root, analysis={"key": key, **got.record(), "no_value": missing,  # type: ignore[attr-defined]
                                                            "calls": calls})
            self._log.info("[execute] %s on the small run's trials: %s",  # type: ignore[attr-defined]
                           "FI's analysis" if fis else f"the study's analysis ({_analysis.EXPERIMENT_FILE})", got.says())
        split = _small.analysis_split(got, docker=docker, script="derive.py" if fis else _analysis.EXPERIMENT_FILE)
        reach = _small.never_value(calls, record, _small.sent(_small.read_record(self.quest_root)))  # type: ignore[attr-defined]
        # a result whose function can never give it a value is said by that fault, not again as "no value at the small settings"
        unreachable = {f.quantity for f in reach}
        if own:
            reach = [*reach, *_small.names_not_returned(protocol, record, got.reads, _analysis.EXPERIMENT_FILE),
                     *_small.values_contradicted(got.contradicted, _analysis.EXPERIMENT_FILE)]
        return [*([split] if split is not None else []), *reach,
                *_small.no_value([m for m in missing if m.get("id") not in unreachable])]

    async def _small_run_reach(self, protocol: dict[str, Any], code: Path, raw: Path, *, search: bool) -> list[Any]:
        """FI's analysis run once more on the small run's trials, on a table that holds every setting of the plan (no trial
        where the small run ran none), for FI's record of each call of a study's function: what it asked the table for and
        whether it gave a value (core/small_run.py ``calls_of``). On the small run's own settings alone, a function that
        reads only at some settings would seem to ask for nothing. ``[]`` (no claim) for a search, a grid FI does not list,
        or a run that could not be made."""
        import shutil

        from . import analysis_frame as _analysis
        from . import pipeline_gate as _gate
        from . import small_run as _small

        grid = _optimise_search.study_grid(protocol) if isinstance(protocol.get("grid"), dict) else {}
        planned = None if search else _small.planned_settings(grid)
        if not planned:
            return []
        work = self.quest_root / _small.DIR / "reach"  # type: ignore[attr-defined]
        shutil.rmtree(work, ignore_errors=True)
        try:
            got = await _gate.analysis_gate(self.quest_root, code, protocol, search=False,  # type: ignore[attr-defined]
                                            sandbox=self.config.execution.sandbox,  # type: ignore[attr-defined]
                                            timeout_s=_small.budget(self.config.execution.timeout_s),  # type: ignore[attr-defined]
                                            raw_dir=raw.parent, work_dir=work, planned=planned)
            if got.kind == _gate.TIME:
                return []  # a run stopped from outside may leave the quest's own earlier record there, not marked as such
            return _small.calls_of(_analysis.read_record(work))
        except Exception as exc:  # noqa: BLE001 -- a check that could not run is not a fault of the code
            self._log.warning("[execute] FI's analysis could not be run on every setting of the plan: %s", exc)  # type: ignore[attr-defined]
            return []
        finally:
            shutil.rmtree(work, ignore_errors=True)

    # --- the analysis gate (core/pipeline_gate.py; ``engine.pipeline_gate``, off by default) -------------------------------
    # The baseline of a change is the gate's result for the code that is KEPT (``_gate_kept``: the key of that code and its
    # result), never for a change that is being judged: it is set where a change is kept (``_gate_commit``) and by
    # ``_gate_first``, and re-derived from the code on disk (``_gate_baseline``) where a repair loop starts and the key of
    # the code on disk is not the kept one (new code, a person's edit, a resume). Nothing is checkpointed.

    def _gate_key(self, code: Path, raw: Path, was: dict[str, str] | None = None, absent: tuple[str, ...] = ()) -> str:
        """What the gate's outcome depends on: the study's inputs and simulate.py (as :func:`trial_runner.code_inputs_sha`),
        every other file of the code folder (the analysis the gate runs) and the recorded raw it runs on. With ``was`` (file
        name -> text) and ``absent`` the key of the code as it was before a change: those files put back, those removed.
        Line endings do not count (a file written on Windows and the same text read back are one code)."""
        files: dict[str, bytes] = {}
        for path in code.rglob("*"):
            if path.is_file() and not ({".git", "__pycache__"} & set(path.relative_to(code).parts)):
                files[path.relative_to(code).as_posix()] = path.read_bytes().replace(b"\r\n", b"\n")
        for rel, text in (was or {}).items():
            files[rel] = text.encode("utf-8").replace(b"\r\n", b"\n")
        for rel in absent:
            files.pop(rel, None)
        h = hashlib.sha256()
        h.update(_trial_runner.code_inputs_sha(  # type: ignore[attr-defined]
            self.quest_root, files.get(_split_run.SIMULATE_NAME, b"").decode("utf-8", errors="replace")).encode())
        for rel in sorted(files):
            h.update(rel.encode())
            h.update(files[rel])
        stat = raw.stat()
        h.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
        return h.hexdigest()

    def _gate_applies(self, state: Any) -> bool:
        """The switch is on, the quest simulates, and a raw has been recorded for the gate to run on."""
        if not self.config.engine.pipeline_gate:  # type: ignore[attr-defined]
            return False
        if state.get("no_simulation_resolved"):
            return False
        return (self.quest_root / "raw" / "trials.json").is_file()  # type: ignore[attr-defined]

    async def _analysis_gate(self, state: Any, code_dir: Path | str | None = None) -> Any:
        """The analysis gate's result for the code as it is now (``None`` when the switch is off, the quest is a
        no-simulation quest, no raw has been recorded yet, or the gate could not run: it never turns into a fault). The
        result is kept for the same code and raw, written to ``.fi/pipeline_gate.json`` (with the runs and seconds spent
        in the quest so far) and logged in one line with its seconds."""
        if not self._gate_applies(state):
            return None
        raw = self.quest_root / "raw" / "trials.json"  # type: ignore[attr-defined]
        code = Path(code_dir) if code_dir else self.quest_root / "code"  # type: ignore[attr-defined]
        key = ""
        try:
            from . import pipeline_gate as _gate
            from .small_run import budget as _budget

            key = self._gate_key(code, raw)
            cache = self.__dict__.setdefault("_gate_cache", {})
            if key in cache:
                if cache[key] is not None:  # None: the gate could not run on this code, said once
                    self._gate_seen = (key, cache[key])
                return cache[key]
            protocol = self._protocol_block(state)  # type: ignore[attr-defined]
            began = time.monotonic()
            got = await _gate.analysis_gate(
                self.quest_root, code, protocol if isinstance(protocol, dict) else None,  # type: ignore[attr-defined]
                sandbox=self.config.execution.sandbox,  # type: ignore[attr-defined]
                timeout_s=_budget(self.config.execution.timeout_s))  # type: ignore[attr-defined]
            spent = round(time.monotonic() - began, 1)
        except Exception as exc:  # noqa: BLE001 -- a gate that could not run is not a fault
            self._log.warning("[gate] the analysis could not be checked: %s", exc)  # type: ignore[attr-defined]
            if key:  # said once, and not run again for this code and raw
                self.__dict__.setdefault("_gate_cache", {})[key] = None
                try:
                    (self.fi_dir / "pipeline_gate.json").write_text(  # type: ignore[attr-defined]
                        json.dumps({"error": str(exc)[:300]}, indent=2), encoding="utf-8")
                except OSError:
                    pass
            return None
        cache[key] = got
        self._gate_seen = (key, got)
        path = self.fi_dir / "pipeline_gate.json"  # type: ignore[attr-defined]
        try:
            if "_gate_totals" not in self.__dict__:
                before = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
                self._gate_totals = {"runs": int(before.get("runs") or 0), "seconds": float(before.get("seconds_total") or 0.0)}
            self._gate_totals["runs"] += 1
            self._gate_totals["seconds"] = round(self._gate_totals["seconds"] + spent, 1)
            path.write_text(json.dumps({**got.record(), "runs": self._gate_totals["runs"],
                                        "seconds_total": self._gate_totals["seconds"]}, indent=2), encoding="utf-8")
        except (OSError, ValueError):
            pass
        self._log.info("[gate] %s (%.1f s; %d run(s), %.1f s in this quest)", got.says(), spent,  # type: ignore[attr-defined]
                       self.__dict__.get("_gate_totals", {}).get("runs", 1), self.__dict__.get("_gate_totals", {}).get("seconds", spent))
        return got

    async def _gate_baseline(self, state: Any) -> None:
        """Where a repair loop starts (the code on disk is the kept code): the baseline is the gate's result for the code
        on disk, taken from the cache when it was seen, else from one gate run, whenever the kept key is not the disk's."""
        if not self._gate_applies(state):
            return
        try:
            key = self._gate_key(self.quest_root / "code", self.quest_root / "raw" / "trials.json")  # type: ignore[attr-defined]
        except OSError:
            return
        kept = self.__dict__.get("_gate_kept")
        if kept and kept[0] == key:
            return
        got = await self._analysis_gate(state)
        self._gate_kept = (key, got) if got is not None else None

    async def _gate_baseline_before(self, state: Any, path: Path, old_code: str, package_before: dict[str, str]) -> None:
        """For a caller that has written a change to ``path`` (and maybe the model's package) and not called
        :meth:`_gate_baseline` first: the baseline is the gate's result for the code as it was just before the write
        (``old_code`` and ``package_before`` put back), taken from the kept result when its key is that code's, else from the
        cache or one gate run of that code in a scratch copy; never a result kept for other code."""
        if not self._gate_applies(state):
            return
        code, raw = self.quest_root / "code", self.quest_root / "raw" / "trials.json"  # type: ignore[attr-defined]
        try:
            rel = path.relative_to(code).as_posix()
            from . import code_layout as _layout

            was = {rel: old_code, **package_before}
            absent = tuple(r for r in _layout.package_sources(code) if package_before and r not in package_before)
            key = self._gate_key(code, raw, was, absent)
        except (OSError, ValueError):
            return
        kept = self.__dict__.get("_gate_kept")
        if kept and kept[0] == key:
            return
        cache = self.__dict__.setdefault("_gate_cache", {})
        if key in cache:
            self._gate_kept = (key, cache[key]) if cache[key] is not None else None
            return
        import shutil
        import tempfile

        scratch = Path(tempfile.mkdtemp(prefix="gate_before_"))
        try:
            shutil.copytree(code, scratch / "code", ignore=shutil.ignore_patterns(".git", "__pycache__"))
            for name, text in was.items():
                (scratch / "code" / name).parent.mkdir(parents=True, exist_ok=True)
                (scratch / "code" / name).write_text(text, encoding="utf-8")
            for name in absent:
                (scratch / "code" / name).unlink(missing_ok=True)
            got = await self._analysis_gate(state, code_dir=scratch / "code")
        except OSError:
            got = None
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        self._gate_kept = (key, got) if got is not None else None

    def _gate_commit(self, state: Any) -> None:
        """A change was kept: the code on disk is the new baseline when the gate saw exactly this code (otherwise the next
        loop derives it), and what stands about it is recorded."""
        if not self._gate_applies(state):
            return
        seen = self.__dict__.get("_gate_seen")
        try:
            key = self._gate_key(self.quest_root / "code", self.quest_root / "raw" / "trials.json")  # type: ignore[attr-defined]
        except OSError:
            return
        if seen and seen[0] == key:
            self._gate_kept = seen
            self._gate_standing(seen[1])

    def _gate_standing(self, result: Any) -> None:
        """What the gate found in the code that stays: ok clears the record, anything else (a fault no repair is left for,
        too few trials to tell, the time, a Docker quest) goes to the problems FI could not repair as FI's reading, so
        QUALITY.md and the paper says it and the quest goes on (core/stop_power.py). A run of the code on the small
        copy that raised an error or drew nothing is FI's own observation (``COPY``); only a gate that could not check is a
        reading."""
        self._clear_cannot_repair("gate")  # type: ignore[attr-defined]
        if result.ok:
            return
        from . import pipeline_gate as _gate

        self._log.warning("[gate] %s", result.says())  # type: ignore[attr-defined]
        self._record_cannot_repair(  # type: ignore[attr-defined]
            result.says(), ["ran the analysis from start to end on a small copy of the recorded results"],
            source=_stop_power.COPY if result.kind in (_gate.FAULT, _gate.SMALL_DATA) else _stop_power.READ, check="gate")

    async def _gate_refusal(self, state: Any) -> str:
        """After a change to the code was written: why it cannot stay (the analysis, which ran before, no longer runs), or
        ``""``. Nothing at all happens with the switch off. The change is compared with the kept code's result."""
        if not self.config.engine.pipeline_gate:  # type: ignore[attr-defined]
            return ""
        from . import pipeline_gate as _gate

        after = await self._analysis_gate(state)
        if after is None:
            return ""
        kept = self.__dict__.get("_gate_kept")
        verdict = _gate.gate_verdict(kept[1] if kept else None, after)
        if verdict.reject:
            return "the analysis no longer runs from start to end on the recorded trials: " + verdict.why
        return ""

    async def _finding_gate(self, state: Any) -> str:
        """The gate for a repair of a reader's finding (``finding_repair.Env.gate``), after the small run."""
        return await self._gate_refusal(state)

    async def _gate_first(self, state: Any) -> dict[str, Any] | None:
        """Before the long run, once the small run has passed: the analysis is run on the recorded results and its result
        is the baseline. A fault goes to the repair of a failed run (while one of the gate's own repairs is left, :data:`GATE_REPAIRS`) with the gate's sentence; anything
        that stands is recorded. ``None`` to go on."""
        after = await self._analysis_gate(state)
        if after is None:
            return None
        self._gate_kept = self.__dict__.get("_gate_seen")
        made = int(state.get("gate_repairs") or 0)
        # ``engine.exec_reflect_max_iterations: 0`` (no repair at all) still allows none
        if after.kind == "fault" and made < min(GATE_REPAIRS, int(self.config.engine.exec_reflect_max_iterations)):  # type: ignore[attr-defined]
            self._log.warning("[gate] the analysis does not run on the recorded results; sending it to be repaired")  # type: ignore[attr-defined]
            if self._analysis_on():
                # FI's analysis: the function of derive.py its record names goes to the repair, never FI's experiment.py
                failed = self._code_review_failed_run(after.says(), script="derive.py",  # type: ignore[attr-defined]
                                                      check="analysis_gate")
                failed["exec_result"]["failed_body"] = getattr(after, "body", "")
            else:
                failed = self._code_review_failed_run(after.says(), script="experiment.py",  # type: ignore[attr-defined]
                                                      check="analysis_gate")
            # a repair of the analysis has its own counter and spends no crash repair (``execute_reflect`` reads the mark)
            failed["exec_result"]["gate_repair"] = True
            failed["gate_repairs"] = made + 1
            return failed
        self._gate_standing(after)
        return None

    async def _small_run_again(self) -> str:
        """For a repair of a reader's finding: ``""`` when FI's small run still runs on the code as it is now, else why not.
        ``""`` when there is no small run to make."""
        ctx = getattr(self, "_small_run_ctx", None)
        if not ctx:
            return ""
        record = await self._small_run(*ctx, baseline=False)
        if record and record.get("crashed"):
            return str(record.get("says") or "it failed")
        # The repaired code must also still give the study's results from the function FI calls for the study.
        simulate = self.quest_root / "code" / _split_run.SIMULATE_NAME  # type: ignore[attr-defined]
        try:
            fault = await self._simulation_entry_fault(ctx[0], simulate.read_text(encoding="utf-8")) if simulate.is_file() else ""  # type: ignore[attr-defined]
        except OSError:
            return ""
        return fault  # the analysis gate follows as ``Env.gate`` (one call for each change)

    async def _small_values_now(self) -> dict[str, dict[str, list[Any]]] | None:
        """What FI's small run gives for each result on the code as it is now (made again only when the code changed since
        its record), for the check of a repair that adds a missing result; ``None`` when there is no small run."""
        from . import small_run as _small

        ctx = getattr(self, "_small_run_ctx", None)
        if not ctx:
            return None
        record = await self._small_run(*ctx, baseline=False)
        return _small.values_of(record) if record and not record.get("crashed") else None

    async def _small_lost_now(self, before: dict[str, dict[str, list[Any]]]) -> list[str]:
        """The results of ``before`` (:meth:`_small_values_now`, read earlier) that FI's small run of the code as it is now
        has no number for and no reason why (:func:`core.small_run.lost_results`); none when it did not run."""
        from . import small_run as _small

        ctx = getattr(self, "_small_run_ctx", None)
        record = await self._small_run(*ctx, baseline=False) if ctx else None
        return _small.lost_results(before, record) if record and not record.get("crashed") else []

    async def _small_missing_now(self) -> list[str] | None:
        """The results the plan declares each run returns that no trial of FI's small run returned, on the code as it is
        now (:func:`core.small_run.missing_outputs`): what says, for the check of a repair, that a result is missing.
        ``None`` when there is no small run or it did not run."""
        from . import small_run as _small

        ctx = getattr(self, "_small_run_ctx", None)
        if not ctx:
            return None
        record = await self._small_run(*ctx, baseline=False)
        if not record or record.get("crashed"):
            return None
        protocol = self._protocol_block(ctx[0])  # type: ignore[attr-defined]
        return [f.quantity for f in _small.missing_outputs(protocol if isinstance(protocol, dict) else None, record)]

    async def _ask_finding_test_again(self, issue: dict[str, Any], error: Any, record: dict[str, Any],
                                      state: Any = None) -> Any:
        """At the evidence gate, a shown issue's test errors in its own code: the code model is asked once more for it,
        shown the error, as an assertion about values (:func:`core.finding_repair.ask_again`). Its ``TestRun``, or ``None``
        (asked before, no test came back, or the model could not be asked: an error here never stops anything)."""
        from . import code_review as _code_review
        from . import finding_repair as _finding_repair
        from . import review_pairs as _pairs

        if not isinstance(issue, dict) or issue.get("asked_again"):
            return None
        protocol = self._protocol_block(state) if state is not None else None  # type: ignore[attr-defined]
        protocol = protocol if isinstance(protocol, dict) else None
        values = _pairs.plan_values(protocol)

        async def ask(prompt: str, who: str, kind: str) -> str:
            # a failed call reaches ask_again, which gives its count back and leaves the test to be asked later (NotAsked);
            # an answer the model gave that cannot be used is still no test, as before
            from .provider import _ModelAnswerProblem

            try:
                return await self._chat(prompt, node="implement.finding_test")  # type: ignore[attr-defined]
            except _ModelAnswerProblem as exc:
                self._log.warning("[evidence_gate] the code model's answer for the test of %s could not be used: %s",  # type: ignore[attr-defined]
                                  issue.get("id"), _one(str(exc)))
                return ""

        async def run_tests(paths: list[str], capture: bool = False) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for path in paths:
                if (run := await self._rerun_finding_test(path, capture=capture)) is not None:  # type: ignore[attr-defined]
                    out[path] = run
            return out

        async def capture_tests(paths: list[str]) -> dict[str, Any]:
            return await run_tests(paths, True)

        async def snapshot() -> dict[str, str]:
            return {}

        code = self.quest_root / "code"  # type: ignore[attr-defined]
        env = _finding_repair.Env(
            root=self.quest_root, code=code, record=record,  # type: ignore[attr-defined]
            save=lambda: _code_review.save(self.quest_root, record),  # type: ignore[attr-defined]
            ask=ask, run_tests=run_tests, capture_tests=capture_tests, snapshot=snapshot, static=dict, keeps=lambda *a: "",
            prompts=self._prompts,  # type: ignore[attr-defined]
            topic=self._topic_block() or "(not stated)",  # type: ignore[attr-defined]
            equations=_code_review.equations_view(protocol, values), scrub=lambda text: _pairs.scrub(text, values),
            log=self._log, package=(self._package_in_use(state) or "") if state is not None else "")  # type: ignore[attr-defined]
        again = await _finding_repair.ask_again(env, issue, _finding_repair.target_file(issue, code), error)
        if again is not None:
            self._log.warning("[evidence_gate] the test of %s errored in its own code; FI asked once more for a test that "  # type: ignore[attr-defined]
                              "asserts on the values, and it %s", issue.get("id"),
                              {"fail": "fails on the code that ran", "pass": "passes on the code that ran"}.get(
                                  again.status, "errors too: it shows nothing"))
        return again

    def _trial_checks_stop(self, state: Any) -> dict[str, Any] | None:
        """When no repair of a fault FI's checks of the trials found is coming (they are spent, or the repair gave up): failed
        trials in some settings only run the study once more with the repairs counted as spent, so those settings are left
        out (FI's trials are reused, the simulation being unchanged); any other fault stops the quest with its plain record
        (``cannot_repair``, no paper). ``None`` when the run was not sent back by those checks (core/trial_checks.py)."""
        result = state.get("exec_result") or {}
        fault = result.get("trial_checks") if isinstance(result, dict) else None
        if not isinstance(fault, dict) or not fault.get("say") or result.get("returncode", 0) == 0:
            return None
        if fault.get("partial"):
            self._log.warning(  # type: ignore[attr-defined]
                "[execute_reflect] no repair of the settings where most trials failed is coming: the study is read once "
                "more and those settings are left out")
            return {"exec_patch_pending": True, "exec_give_up_reason": "",
                    "exec_reflect_iter": max(int(state.get("exec_reflect_iter") or 0),
                                             int(self.config.engine.exec_reflect_max_iterations))}  # type: ignore[attr-defined]
        repairs = _numeric.repairs_made(state)
        return self._stop_before_run(
            str(fault["say"]), "cannot_repair",
            tried=[*[str(t) for t in fault.get("tried") or []],
                   f"sent the simulation back to be repaired with these numbers ({repairs} repair"
                   f"{'s' if repairs != 1 else ''}); the fault stood"])

    async def _group_settings(self, state: Any, runner: Any, python: Any, env: Any, grid: dict[str, list[Any]], runs: int,
                              thresholds: dict[str, Any], inside: dict[str, list[Any]], est: Any, limit_s: float,
                              budget_s: float = 300.0) -> tuple[str, float, Any] | None:
        """The study is over the time allowed: can settings share processes? The settings are spread over the slots the run
        uses at once (``ceil(settings / at_once)`` to a process, so the parallelism stays) and the study is run that way,
        with the runs per setting it will have (at most 3), in the order the run would use and in the opposite order, and
        the numbers are compared on every setting (core/trial_runner.py ``measure_grouping``). The time is the measured
        time of the first run, scaled to the runs per setting and padded by the sizing's margin: no term of the estimate
        decides it. That run stops, and the check with it, when it passes the limit less FI's margin, for the share of the
        runs it makes (3 of 300 runs that take longer than a hundredth of it could not pass the test below; never under
        5 seconds, which starting the processes can take) or the study's own estimate without sharing (a grouped run that takes as long saves
        nothing; the check's trials are not reused, so its time is extra). Sets
        ``runner.per_process`` and the groups, and returns ``(the console sentence, the expected seconds, the estimate for
        the run)`` when the study then fits the time allowed; else says why not in the log, leaves one process per setting,
        and returns ``None`` (the cut and the disclosure go on as before)."""
        import dataclasses
        import math

        from . import mc_error as _mc_error
        from . import run_facts as _run_facts

        log = self._log  # type: ignore[attr-defined]
        settings = int(est.cells or 0)
        at_once = max(1, int(est.at_once or 1))
        n = math.ceil(settings / at_once) if settings else 0
        if n < 2:
            return None  # every setting already has a slot of its own: there is no start-up to share
        timeout_s = int(max(30.0, min(budget_s, float(self.config.execution.timeout_s))))  # type: ignore[attr-defined]
        module = runner.simulate.relative_to(self.quest_root).as_posix()  # type: ignore[attr-defined]
        try:
            protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            protocol = {}
        began = time.monotonic()
        wanted = 1 if runner.deterministic else max(1, int(runs))
        checked = min(3, wanted)  # the runs of each setting the check makes (``measure_grouping``)
        try:
            grouping = await _trial_runner.measure_grouping(
                self.executor, python, self.quest_root, module, grid,  # type: ignore[attr-defined]
                runs_per_setting=runs, base_seed=int((env or {}).get("FI_REPLICATE_SEED") or 0),
                deterministic=runner.deterministic, timeout_s=timeout_s, per_process=n, cost=getattr(runner, "cost", None),
                max_pass_s=min(limit_s / _estimate.SAFETY, max(5.0, limit_s / _estimate.SAFETY * checked / wanted),
                               float(est.seconds or limit_s)), env=env,
                thresholds=thresholds, paired=_mc_error.paired(protocol, self.quest_root),
                in_each_run=inside, log=log, at_once=at_once)
        except Exception as e:  # noqa: BLE001 -- a check that cannot run leaves the run as it is
            log.warning("[execute] Settings run one per process: the check of sharing processes could not be run (%r).", e)
            return None
        finally:
            self._pilot_spent += time.monotonic() - began  # type: ignore[attr-defined]  # the check's time counts however it ends
        if not grouping.same:
            log.warning("[execute] %s", grouping.says)
            if grouping.reuse is not None:
                grouping.reuse.discard()
            return None
        seconds = grouping.forward_s * wanted / max(1, grouping.runs_checked)
        padded = seconds * _estimate.SAFETY
        if padded > limit_s:
            log.warning("[execute] %s Even with %d settings to a process, timed that way, FI expects about %s, over the limit "
                        "of %s, so the usual cut applies.", grouping.says, n, _estimate.plain_duration(padded),
                        _estimate.plain_duration(limit_s))
            if grouping.reuse is not None:
                grouping.reuse.discard()
            return None
        runner.per_process = n
        runner.group_reuse = grouping.reuse
        runner.shared_groups = grouping.groups
        runner.group_allowance_s = padded
        _run_facts.record_shared_check(self.quest_root, settings=grouping.settings, alone=grouping.alone)  # type: ignore[attr-defined]
        # Whether the first run is kept as the study's own is said when the run starts (trial_runner.run_trials), once it is
        # known that nothing changed after this check.
        log.info("[execute] %s Settings run %d to a process (%d processes); timed that way, FI expects about %s, within the "
                 "limit.", grouping.says, n, len(grouping.groups), _estimate.plain_duration(padded))
        said = ("FI runs several settings together to save start-up time; their numbers matched when they were run in either "
                "order" + (f" (all but {', '.join(grouping.not_compared[:8])}, which changes every time a setting is run)"
                           if grouping.not_compared else "") +
                f". Timed that way, it expects about {_estimate.plain_duration(padded)}, within the limit.")
        return said, seconds, dataclasses.replace(est, seconds=seconds)

    async def _speed_up_if_long(self, state: Any, runner: Any, python: Any, env: Any, grid: dict[str, list[Any]], runs: int,
                                thresholds: dict[str, Any], inside: dict[str, list[Any]], est: Any, limit_s: float,
                                fits: bool | None = None, **kwargs: Any) -> dict[str, Any] | None:
        """The speed-up step for a study FI estimates at ``est`` (the whole study: a search's evaluations and FI's check at
        finer settings included; padded by ``run_estimate.SAFETY``): when it does not fit the time allowed (``fits``;
        default: ``run_estimate.known_too_long`` on ``est``), and when it fits only when it is long
        (``improve_speed.worth_speeding_up``). ``None`` when it is not tried: the study fits and is short (one line says
        so) or ``engine.improve_rounds`` is 0. A study whose time is counted (:meth:`_run_time_counted`) and that needs
        ``improve_speed.NO_ROUNDS_AT`` times the time left or more (:meth:`_time_left_s` now, not ``limit_s``: a topic's
        own shorter limit is not what the rounds spend) gets no rounds and none of the step's set-up: one line says so, and the record returned (and kept in
        ``.fi/improve_speed.json``) is not kept, with no rounds and ``tried`` False (none of the step's time spent)."""
        from . import improve_speed as _speed

        padded_s = float(est.seconds) * _estimate.SAFETY
        if fits is None:
            fits = not _estimate.known_too_long(est, limit_s)
        if not _speed.worth_speeding_up(padded_s, fits):
            self._log.info("[improve] %s", _speed.not_worth_it_line(padded_s))  # type: ignore[attr-defined]
            return None
        if int(self.config.engine.improve_rounds or 0) <= 0:  # type: ignore[attr-defined]
            return None
        # Decided once, here, before any of the step's timing, sample or profile is paid for: a study whose time is counted
        # and that needs half again the time left or more is cut or handed back either way, and the rounds would take
        # their time from its run (improve_speed.NO_ROUNDS_AT). Under that, the per-round test of the rounds governs.
        # The time left is the study's own now (what the rounds would spend), not ``limit_s``: a topic's shorter limit is
        # not spent by the rounds, and the sizing's read of the time left is older than the work done since.
        left_s = self._time_left_s()  # type: ignore[attr-defined]
        if _speed.no_rounds(padded_s, left_s) and self._run_time_counted():
            why = _speed.no_rounds_line(padded_s, left_s, at_least=bool(getattr(est, "at_least", False)))
            self._log.info("[improve] The simulation is not sped up: %s.", why)  # type: ignore[attr-defined]
            refused = {"goal": "speed", "limit_s": float(limit_s), "estimate_s": padded_s,
                       "needed": padded_s / max(float(limit_s), 1e-9), "left_s": left_s,
                       "needed_now": padded_s / max(left_s, 1e-9), "rounds": [], "kept": False, "calls": 0,
                       "probes": None, "tried": False, "stopped": why}
            self._save_speed_record(refused)
            return refused
        return await self._speed_up(state, runner, python, env, grid, runs, thresholds, inside, est, limit_s, fits=fits,
                                    **kwargs)

    async def _speed_up(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """:meth:`_speed_up_rounds`, which commits each version it keeps with its own words (code_project.CodeRuns)."""
        with self._hold_code_runs():  # type: ignore[attr-defined]
            return await self._speed_up_rounds(*args, **kwargs)

    async def _speed_up_rounds(self, state: Any, runner: Any, python: Any, env: Any, grid: dict[str, list[Any]], runs: int,
                               thresholds: dict[str, Any], inside: dict[str, list[Any]], est: Any, limit_s: float,
                               budget_s: float = 600.0, probes: list[Any] | None = None,
                               deterministic: bool | None = None,
                               extra_cells: list[dict[str, Any]] | None = None,
                               search_share: float | None = None, fits: bool = False) -> dict[str, Any]:
        """The study does not fit (and is not one whose time is counted that needs 1.5 times the time left or more:
        :meth:`_speed_up_if_long` refuses those), or it fits and is long (core/improve_speed.py ``worth_speeding_up``): rounds
        of one edit each that make the simulation itself faster without changing a number. FI runs a fixed sample of
        trials, the checks' own cases included, twice on the unchanged code and once after each edit; an edit is kept only
        when every number is the same, it passes every guard the correctness loop has, and the sample is faster by at least
        ``improve_speed.MIN_SAVING`` of its time and by more than the two samples of the unchanged code differ
        (``improve_speed.fast_enough``), measured against the faster of those two samples (then against the last kept
        version). A round that is not kept (the edit refused, the reply unreadable, a number changed, or the saving under
        a tenth or within the noise) does not end the step: the model is asked again with the reason. The rounds stop
        after ``engine.improve_rounds`` rounds, at a kept round whose wall time (the model's answer and the sample) is more
        than it saves on the study (its share saved times FI's estimate of the study before it), or before a round when
        the last one took longer than the least saving FI keeps would give back on the study. A setting of the sample the study's timing never ran is timed on its own first, so its time limit comes from
        its own cost. After a kept edit the study is timed twice and the slower timing stands (``probes``), so the noise of
        one timing cannot make it fit. ``{"kept": bool, "rounds": [...], "calls": n, "speedup": x, "probes": [...] | None,
        "stopped": why}``. ``deterministic``: whether a setting is one call with no randomness (default: the runner's own);
        ``extra_cells``: settings the sample holds the change to as well (a search's designs outside its coarse scan);
        ``search_share``: the share of the study's estimate that is the search's evaluations and FI's check, by which a
        change's saving on the sample's search designs is weighted against its saving on the scan's settings
        (``improve_speed.study_left``). ``fits``: the study fits the time allowed; it is then not sped up when its sample
        would cost more than a share of the study (``improve_speed.costs_too_much``), priced from FI's own timings before
        the sample is run."""
        import asyncio

        from . import changelog as _changelog
        from . import code_project as _code_project
        from . import criteria as _criteria
        from . import improve as _improve
        from . import improve_speed as _speed
        from . import oracle_check as _oracle

        root = self.quest_root  # type: ignore[attr-defined]
        log = self._log  # type: ignore[attr-defined]
        limit = int(self.config.engine.improve_rounds or 0)  # type: ignore[attr-defined]
        module = runner.simulate.relative_to(root).as_posix()
        protocol = self._protocol_block(state) or {}  # type: ignore[attr-defined]
        # The guards of the correctness loop, over every check of the plan (not only the ones a criterion names): a speed-up
        # may not write in a value a check expects, change how a check's number is worked out (so a second implementation
        # stays a second implementation), or recognise the setting a check runs on.
        oracles = [o for o in _oracle.declared(protocol)]
        countable = _criteria.countable(protocol)
        trial_names = {c["trials"] for c in countable if c.get("trials")}
        expected, measures, settings = _improve.guards(protocol, oracles, countable, trial_names)
        det = bool(runner.deterministic if deterministic is None else deterministic)
        cells = _speed.sample_cells(grid, oracles, protocol)
        # A search's designs are run and timed as the search calls them; every other setting of the sample as a row. A
        # design that is also a row of the sample stays a row: the row's numbers are the ones the change is held to.
        added = [dict(c) for c in extra_cells or [] if c not in cells]
        cells += added
        # The case of a known-answer check is called as the check calls it: a code that tells a check's case from a row of the
        # study refuses it as a row, and the check's number was then in no sample.
        rows = _speed.sample_cells(grid)
        kinds = {_trial_runner.cell_key(c): SEARCH_KIND if c in added else "check" for c in cells if c not in rows}

        def kind_of(cell: dict[str, Any]) -> str:
            return kinds.get(_trial_runner.cell_key(cell), "scan")
        for cell in cells:
            for key, value in cell.items():
                if isinstance(value, (int, float, str)) and not isinstance(value, bool):
                    settings.setdefault(str(key), []).append(value)
        timeout_s = max(60, int(self.config.execution.timeout_s))  # type: ignore[attr-defined]
        timeouts: dict[str, int] | None = None
        full_probes: list[Any] | None = None
        full_cells: list[dict[str, Any]] = []
        # The step's own time: the study's timing spends its whole share on a slow study, and what it left was about nothing.
        budget_s = _speed.own_budget_s(budget_s, est.seconds * _estimate.SAFETY, limit_s,
                                       float(self.config.engine.pilot_timeout_frac))  # type: ignore[attr-defined]
        own_s = budget_s
        coarser: dict[str, Any] | None = None
        if probes is not None:
            # A setting of the sample the study's timing never ran (a check's case, a search's design) is timed first, given
            # at most what one sample may take: a setting slower than that could not be sampled anyway. Its time limit in
            # the sample then comes from its own cost (one such setting, finer than the base, was given the base's).
            probes = list(probes)
            full_probes = probes
            full_cells = [dict(c) for c in cells]
            timing_started = time.monotonic()
            share = _speed.sample_share_s(budget_s, 2 + limit)
            numerical = _speed.numerical_settings(protocol)
            # When none of the settings the timing ran fits a sample, and the plan has numerical settings, the sample is
            # made of coarser copies: the settings it never ran are not timed at full size first (each would be given up
            # to a sample's whole share, one after another, for a cost no sample could hold).
            fits_now = bool(_speed.bounded_sample(cells, probes, runs=runs, deterministic=det, budget_s=budget_s,
                                                  samples=2 + limit)[0])
            for cell in _speed.untimed_cells(cells, probes) if fits_now or not numerical else []:
                left = budget_s - (time.monotonic() - timing_started)
                if left < 5:
                    break
                probe, why_timed = await _estimate._time_one(
                    self.executor, python, root, module, cell, runs=runs, deterministic=det,  # type: ignore[attr-defined]
                    timeout_s=int(max(5, min(share, left, timeout_s))), env=env, thresholds=thresholds,
                    in_each_run=inside, name="speed_timing", kind=kind_of(cell))
                if probe is not None:
                    probes.append(probe)  # one that ran out of its time is a lower bound, left out of the sample below
                else:
                    log.info("[improve] A setting of the sample could not be timed (%s); it is left out of the sample.",
                             why_timed)
            budget_s = max(0.0, budget_s - (time.monotonic() - timing_started))
            # The sample is held to what the timing measured: a setting it did not see finish is left out, each gets a
            # few times its own measured cost, and every sample of the step fits in the time left for timing.
            cells, timeouts, why = _speed.bounded_sample(cells, probes, runs=runs, deterministic=det,
                                                         budget_s=budget_s, samples=2 + limit)
            if not cells and numerical:
                # No setting of the sample finishes in the time for timing. The edit is then judged on copies of them made
                # coarser in the plan's own numerical settings: the same code, less work, each tried with a short limit,
                # the base first, coarser and coarser until one finishes with real numbers. Nothing needs to be known of
                # how long a setting of the plan takes.
                deadline = time.monotonic() + budget_s
                for factor in _speed.COARSER:
                    copies: list[dict[str, Any]] = []
                    for cell in full_cells:
                        copy = _speed.coarser_copy(cell, numerical, factor)
                        if copy is not None and copy not in copies:
                            copies.append(copy)
                            kinds[_trial_runner.cell_key(copy)] = kind_of(cell)  # a coarser copy is called as its setting
                    if not copies:
                        break
                    timed: list[Any] = []
                    for copy in copies:
                        left = deadline - time.monotonic()
                        if left < 5:
                            break
                        probe, _why = await _estimate._time_one(
                            self.executor, python, root, module, copy, runs=runs, deterministic=det,  # type: ignore[attr-defined]
                            timeout_s=int(max(5, min(share, left, timeout_s))), env=env, thresholds=thresholds,
                            in_each_run=inside, name="speed_timing", kind=kind_of(copy))
                        if _speed.real_values(probe):
                            timed.append(probe)
                        elif not timed:
                            break  # the base's copy did not finish with real numbers: the next, coarser copies
                    if timed:
                        budget_s = max(0.0, deadline - time.monotonic())
                        cells, timeouts, why = _speed.bounded_sample([p.cell for p in timed], timed, runs=runs,
                                                                     deterministic=det, budget_s=budget_s,
                                                                     samples=2 + limit)
                        if cells:
                            coarser = {"factor": factor, "settings": sorted(numerical)}
                            probes = timed
                            break
                if coarser is None:
                    why += (f"; copies of them up to {_speed.COARSER[-1]} times coarser in the plan's numerical settings ("
                            + ", ".join(sorted(numerical)) + ") did not finish with real numbers either")
                else:
                    for cell in cells:
                        for key, value in cell.items():
                            if isinstance(value, (int, float, str)) and not isinstance(value, bool):
                                settings.setdefault(str(key), []).append(value)
                    log.info("[improve] No setting of the sample finishes in the time for timing; the speed-up is judged on "
                             "copies of them %d times coarser in %s (the plan's numerical settings: the same code, less "
                             "work), and a kept change is checked once more on a setting of the plan itself.",
                             coarser["factor"], ", ".join(coarser["settings"]))
            if not cells:
                # Said in the record too, as every other way the step ends without trying a change.
                log.info("[improve] The simulation is not sped up: %s.", why)
                unsampled = {"goal": "speed", "limit_s": limit_s, "rounds": [], "kept": False, "calls": 0, "probes": None,
                             "stopped": why}
                self._save_speed_record(unsampled)
                return unsampled
            if fits and _speed.costs_too_much(
                    paid := _speed.sample_cost_s(cells, probes, runs=runs, deterministic=det), est.seconds * _estimate.SAFETY):
                # Priced on the sample the step would run (after its untimed settings are timed: the sample bounded before
                # that may keep a costly setting the final one leaves out), before any run of it is paid for.
                why = _speed.costs_too_much_line(paid, est.seconds * _estimate.SAFETY)
                log.info("[improve] The simulation is not sped up: %s.", why)
                priced = {"goal": "speed", "limit_s": limit_s, "estimate_s": est.seconds * _estimate.SAFETY, "rounds": [],
                          "kept": False, "calls": 0, "probes": None, "sample_price_s": paid, "stopped": why}
                self._save_speed_record(priced)
                return priced
            if why:
                log.info("[improve] %s; the sample is run without them, and a speed-up kept on it is run once more on "
                         "those FI's timing saw finish, old and new, which must give the same numbers.",
                         why[0].upper() + why[1:])
        # The settings the time bound left out that FI's timing saw finish: a kept change is run on them once, old and new,
        # and must give the same numbers. A sample that left out every one of the search's designs kept a change that
        # altered the search's numbers on a slow machine. One run of them fits a third of the step's own time (old, new,
        # and the old again when a number differs), cheapest first.
        left_cells: list[dict[str, Any]] = []
        left_trials: dict[str, int] = {}
        left_caps: dict[str, int] = {}
        left_unchecked = 0
        if coarser is None and full_probes is not None:
            left_cells, left_trials, left_caps, left_unchecked = _speed.left_out_settings(
                full_cells, cells, probes, runs=runs, deterministic=det, budget_s=own_s / 3)

        async def sample(repeats: int = _speed.REPEATS) -> Any:
            return await _speed.run_sample(self.executor, python, root, module, cells,  # type: ignore[attr-defined]
                                           deterministic=det, thresholds=thresholds, in_each_run=inside,
                                           env=env, timeout_s=timeout_s, log=log, timeouts=timeouts, repeats=repeats,
                                           kinds=kinds)

        async def time_study() -> list[Any] | None:
            probes, _why = await _estimate.measure(
                self.executor, python, root, module, grid, runs=runs, deterministic=det,  # type: ignore[attr-defined]
                limit_s=limit_s, budget_s=budget_s, env=env, thresholds=thresholds, cached=None, in_each_run=inside)
            return probes

        padded = est.seconds * _estimate.SAFETY
        record: dict[str, Any] = {"goal": "speed", "limit_s": limit_s, "estimate_s": padded, "rounds": [], "kept": False,
                                  "calls": 0, "probes": None}
        # The study's timing term by term as it stood before any change (core/cost_model.py): the sizing after a kept change
        # writes that record again, so without this copy what a change saved on each term could not be told afterwards.
        before = _cost_model.terms_now(root)
        if before:
            record["cost_before"] = before
        def stop(why: str) -> dict[str, Any]:
            # Every way the step ends without trying a change says why, in run.log and the record.
            record["stopped"] = why
            log.info("[improve] The simulation is not sped up: %s.", why)
            self._save_speed_record(record)
            return record

        first = await sample()
        if first.failed or first.seconds <= 0:
            return stop(f"the sample did not run ({first.failed or 'no time measured'})")
        # The unchanged code is run a second time: a number that is not the same in both runs is not fixed by the code (a
        # measure of its own run time, say), so it cannot show that an edit changed a result and is left out of every comparison.
        again = await sample()
        if again.failed:
            return stop(f"the sample did not run a second time ({again.failed})")
        noisy = _speed.varying(first, again)
        # and what differs between the runs of one sample of the unchanged code (a value kept between processes)
        for run in (*first.later, *again.later):
            noisy |= _speed.varying(first, _speed.Sample(values=run))
        if noisy:
            names = sorted(noisy)
            shown = [f"{k or 'its only setting'} trial {t} {n}" for k, t, n in names[:3]]
            record["varying"] = shown
            which = sorted({n.strip("/") for _k, _t, n in noisy})
            log.info("[improve] %d value(s) of the sample change from one run of the unchanged code to the next (%s); a "
                     "speed-up is judged on the other values.", len(noisy),
                     ", ".join(which[:3]) + (f" and {len(which) - 3} more" if len(which) > 3 else ""))
            if len(noisy) >= _speed.count_numbers(first):
                return stop("every value of the sample differs from one run of the unchanged code to the next, so an "
                            "edit cannot be judged")
        needed = padded / max(limit_s, 1e-9)
        # What two samples of the same, unchanged code differ by: an edit must save more than this to count as faster.
        noise_s = abs(first.seconds - again.seconds)
        record["noise_s"] = noise_s
        # The unchanged code's time is the faster of its two samples (noise is slower, never faster): an edit is judged
        # against that, so a slow first sample cannot make an edit that changes nothing look faster.
        unchanged_s = min(first.seconds, again.seconds) if again.seconds > 0 else first.seconds
        original = _improve.snapshot(root)
        faster = again if 0 < again.seconds < first.seconds else first  # each setting's time from that same sample
        best = {"files": original, "sample": _replace(first, seconds=unchanged_s, cell_seconds=dict(faster.cell_seconds))}
        unchanged = dict(best)
        pending: list[tuple[str, Any]] = []  # kept changes on coarser copies, recorded after the check at full size
        tried = {_improve.fingerprint(original)}
        # Where the time goes, measured where the study spends it: on one of the search's designs, run as the search runs
        # it (a process of its own), when the search is most of the study; else on the costliest setting the timing saw
        # (the base when none was timed). A scan row's profile sent both of a search's rounds to work its designs never do.
        # The folder is named only where the run shares it (not in a container) and where the sample can catch a value kept
        # there under a key that leaves out a numerical setting: it holds a search design at another numerical setting
        # (the design at the check's finer level, _search_sample, unless the sample left it out for its cost).
        searched = [c for c in cells if kind_of(c) == SEARCH_KIND]
        axes = sorted(a for a in _trial_runner.numerical_axes(protocol) if any(a in c for c in searched))
        search = _speed.search_line(search_share if added else None,
                                    cache_shared=_each_setting_alone(searched, axes)
                                    and not isinstance(self.executor, _execution.DockerExecutor))  # type: ignore[attr-defined]
        timed = {_trial_runner.cell_key(p.cell): float(p.seconds) for p in probes or [] if getattr(p, "cell", None)}
        costliest = max(cells, key=lambda c: timed.get(_trial_runner.cell_key(c), 0.0))
        what = "one setting of the sample"
        if search and searched:
            # a design the sample holds (a coarser copy when the sample is made of those), so its cost is known
            costliest, what = searched[0], "one design of the search, run as the search runs it (in a process of its own)"
        profile = await _speed.profile_text(self.executor, python, root, module, costliest,  # type: ignore[attr-defined]
                                            kind=kind_of(costliest), what=what,
                                            deterministic=det, thresholds=thresholds, in_each_run=inside, env=env,
                                            timeout_s=max(60, int(min(timeout_s, budget_s or timeout_s))), log=log)
        record["profiled"] = bool(profile)
        block = _speed.speed_block(padded, limit_s, first, cells, runs, profile=profile, search=search)
        over = padded > limit_s
        log.info("[improve] The study would take about %s, %s the %s allowed. Trying to make the simulation itself faster "
                 "without changing any result, one change at a time while each saves at least a tenth (up to %d).",
                 _estimate.plain_duration(padded), "more than" if over else "within", _estimate.plain_duration(limit_s),
                 limit)
        self._progress("[improve] " + ("The study is too slow for the time allowed" if over else "The study takes a while")  # type: ignore[attr-defined]
                       + "; trying to make the simulation faster without changing any result.")
        used = 0
        last_wall_s = 0.0
        start_sample = best["sample"]
        search_keys = frozenset(k for k, kind in kinds.items() if kind == SEARCH_KIND)

        def study_s(s: Any) -> float:
            """The study's estimate with the code that gave the sample ``s``."""
            return padded * _speed.study_left(start_sample, s, search_keys, search_share, noise_s)

        while used < limit:
            study_now = study_s(best["sample"])
            if last_wall_s and last_wall_s > _speed.MIN_SAVING * study_now:
                record["stopped"] = (f"the last round took {_estimate.plain_duration(last_wall_s)}, more than the least "
                                     "saving FI keeps would give back on the study")
                break
            # In a commission's compute step the rounds spend the study's own time: a study that fits what is left is not
            # pushed out of it by one more round (the last round's time, or at least the runs of the sample a kept round
            # makes). One that does not fit is cut to the time left; a round goes on only while it costs under a third of
            # that time (improve_speed.round_leaves_no_room). One that needed 1.5 times the time left or more when the
            # step started got no rounds at all (_speed_up_if_long).
            left_s = self._time_left_s()
            round_s = _speed.next_round_s(last_wall_s, best["sample"].seconds)
            if self._run_time_counted(round_s) and _speed.round_leaves_no_room(study_now, round_s, left_s):
                record["stopped"] = (
                    f"another round would take about {_estimate.plain_duration(round_s)}, and the study, which takes "
                    f"about {_estimate.plain_duration(study_now)}, would then not fit the "
                    f"{_estimate.plain_duration(left_s)} left of the time allowed") if study_now <= left_s else (
                    f"another round would take about {_estimate.plain_duration(round_s)}, more than a third of the "
                    f"{_estimate.plain_duration(left_s)} left; the study, which takes about "
                    f"{_estimate.plain_duration(study_now)}, is cut to the time left, and a round costing more than "
                    "that gives it less than it takes")
                break
            used += 1
            round_started = time.monotonic()
            before_s = best["sample"].seconds
            before_sample = best["sample"]
            files = _improve.snapshot(root)
            allowed = _improve.editable(root)
            prompt = self._prompts["improve_speed"].substitute(  # type: ignore[attr-defined]
                topic_block=self._topic_block(), speed_block=block,  # type: ignore[attr-defined]
                history_block=_improve.history_block(record["rounds"]), editable=_improve.editable_line(allowed),
                code_block=_improve.code_block(files, allowed), rounds_left=f"This is round {used} of {limit}.")
            from . import skeleton as _skeleton

            prompt = _skeleton.repair_note(files.get("simulate.py", "")) + prompt  # what may change, first
            entry: dict[str, Any] = {"round": used}
            record["rounds"].append(entry)
            try:
                reply = await self._chat(prompt, node="improve")  # type: ignore[attr-defined]
                record["calls"] += 1
            except Exception as e:  # noqa: BLE001 -- no answer is no change
                entry.update(outcome="not asked", reason=repr(e)[:200])
                record["stopped"] = "the model could not be asked"
                break
            from .engine import _parse_json_lenient

            edit, why = _improve.parse_edit(_parse_json_lenient(reply, node="improve", want=_improve.EDIT_KEYS))
            new_text = None
            if edit is not None:
                new_text, why = _improve.check_edit(files, edit, allowed, tried=tried, expected=expected,
                                                    measures=measures, settings=settings)
            if edit is None or new_text is None:
                # The edit is kept with its refusal, so whether a guard refused it rightly can be judged afterwards.
                entry.update(outcome="refused", reason=why, why=edit.why if edit else "",
                             **({"file": edit.file, "diff": _improve.diff_text(edit)} if edit is not None
                                else {"reply": str(reply or "")[:8000]}))
                log.info("[improve] Speed-up %d refused before it ran: %s", used, why)
                # Not kept is not the end: the model is asked again with the reason (the history block), up to the cap.
                last_wall_s = time.monotonic() - round_started
                entry["wall_s"] = round(last_wall_s, 3)
                continue
            name = _improve.edited_path(edit, allowed)
            candidate = {**files, name: new_text}
            tried.add(_improve.fingerprint(candidate))
            entry.update(why=edit.why, file=name, diff=_improve.diff_text(edit, name))
            _improve.restore(root, candidate)
            saved = _improve.guard_bytes(root)
            before_guard = _improve.guard_hashes(root)
            log.info("[improve] Speed-up %d: %s FI runs its sample with the change (it took %.0f s without it).", used,
                     " ".join(str(edit.why).split()).rstrip(" .")[:300] + ".", best["sample"].seconds)
            after = await sample()
            touched = _improve.changed(before_guard, _improve.guard_hashes(root))
            if touched:
                _improve.put_back(root, saved)
                _improve.restore(root, best["files"])
                entry.update(outcome="aborted", reason="its run changed " + ", ".join(touched[:4]))
                log.warning("[improve] Speed-up %d stopped: its test run changed %s, which FI judges the code by; the "
                            "earlier version is back.", used, ", ".join(touched[:4]))
                record["stopped"] = f"round {used}'s test run changed files FI judges the code by"
                break
            if after.failed:
                entry.update(outcome="not kept", reason=f"the sample did not run ({after.failed})")
            elif (same := _speed.compare_runs(first, after, ignore=noisy)).bad:
                entry.update(outcome="not kept",
                             reason=f"{len(same.bad)} value(s) of the sample changed, first: {same.bad[0]}")
            elif not _speed.fast_enough(best["sample"].seconds, after.seconds, noise_s):
                entry.update(outcome="not kept", reason=f"the sample took {after.seconds:.3f} s against "
                                                         f"{best['sample'].seconds:.3f} s: not faster by a tenth and by "
                                                         f"more than the {noise_s:.3f} s two runs of the same code differ")
            elif study_s(after) >= study_s(before_sample):
                entry.update(outcome="not kept", reason=(
                    f"the sample took {after.seconds:.3f} s against {best['sample'].seconds:.3f} s, but the study's time is "
                    "mostly where the change saves nothing (the search's designs), so it does not shorten the study"))
            elif not await _speed.confirm(root, best["files"], candidate, sample, entry, after,
                                          study_s(before_sample) - study_s(after), before_s=before_s,
                                          ignore=noisy, unchanged=first, seen=same,
                                          say=lambda line: log.info("[improve] Speed-up %d looks faster; %s", used, line),
                                          guards_touched=lambda: _improve.changed(before_guard, _improve.guard_hashes(root))):
                if entry.get("outcome") == "aborted":
                    _improve.put_back(root, saved)
                    _improve.restore(root, best["files"])
                    log.warning("[improve] Speed-up %d stopped: its repeated runs changed %s, which FI judges the code by; "
                                "the earlier version is back.", used, ", ".join(entry.get("touched", [])[:4]))
                    record["stopped"] = f"round {used}'s repeated runs changed files FI judges the code by"
                    break
            else:
                entry.update(outcome="kept", reason=f"the sample took {after.seconds:.3f} s against "
                                                    f"{best['sample'].seconds:.3f} s, with the same numbers"
                                                    + (f" ({same.note()})" if same.rounded else "")
                                                    + (f"; timed again, old and new alternating: old {entry['repeats_old']} "
                                                       f"s, new {entry['repeats_new']} s" if entry.get("repeats_old")
                                                       else "; not timed again (it would cost more than it saves)"))
                if same.rounded:
                    entry["rounding"] = {"numbers": same.rounded, "largest_share": same.largest}
                best = {"files": candidate, "sample": after}
                record["kept"] = True
                change = (f"speed-up {used}: {edit.why}", _changelog.results(
                    "no: every number of a fixed sample of trials (the checks' own cases included) is the same"
                    + (f" ({same.note()})" if same.rounded else "") + ", "
                    f"and the sample runs {unchanged_s / max(best['sample'].seconds, 1e-9):.1f} times faster."
                    + (f" The sample is copies of the plan's settings {coarser['factor']} times coarser in "
                       + ", ".join(coarser["settings"]) + ", and the change gave the same numbers on a setting of "
                       "the plan itself too." if coarser is not None else "")))
                if coarser is None and not (left_cells or left_unchecked):
                    await asyncio.to_thread(_code_project.record_change, root, change[0], category="changed",
                                            results=change[1], log=log)
                else:
                    # written once the check on a setting of the plan (or on the settings left out) has passed
                    pending.append(change)
            if entry["outcome"] != "kept":
                _improve.restore(root, best["files"])
            log.info("[improve] Speed-up %d %s: %s", used, "kept" if entry["outcome"] == "kept" else "not kept",
                     entry.get("reason"))
            last_wall_s = time.monotonic() - round_started
            entry["wall_s"] = round(last_wall_s, 3)
            if entry["outcome"] != "kept":
                continue  # asked again with the reason, up to the cap
            saved_s = study_s(before_sample) - study_s(best["sample"])
            entry["saves_on_study_s"] = round(saved_s, 1)
            if last_wall_s > saved_s:
                record["stopped"] = (f"round {used} took {_estimate.plain_duration(last_wall_s)}, more than the "
                                     f"{_estimate.plain_duration(saved_s)} it saves on the study")
                break
        else:
            record["stopped"] = f"all {limit} round(s) of engine.improve_rounds were used"
        if record.get("stopped"):
            log.info("[improve] The rounds of speed-up end: %s.", record["stopped"])
        _improve.restore(root, best["files"])
        if coarser is not None:
            record["coarser"] = coarser
        if (left_cells or left_unchecked) and record["kept"]:
            # The settings the sample left out for time are run once with the unchanged code and once with the kept change
            # (the first trials, the sample's seeds); when a number differs, the unchanged code runs them again and a number
            # that differs between its own two runs is left out. A setting that does not finish within a few times its
            # timed cost, or no setting that fits the time for this check, means the change is not kept.
            async def at_left() -> Any:
                return await _speed.run_sample(
                    self.executor, python, root, module, left_cells, deterministic=det,  # type: ignore[attr-defined]
                    thresholds=thresholds, in_each_run=inside, env=env, timeout_s=timeout_s, log=log,
                    timeouts=left_caps, repeats=1, kinds=kinds, trials=left_trials)

            why_left = ""
            found_left = _speed.Comparison()
            if not left_cells:
                why_left = (f"none of the {left_unchecked} setting(s) the sample left out fits the time left to check it on "
                            "them")
            else:
                _improve.restore(root, original)
                old_left = await at_left()
                _improve.restore(root, best["files"])
                new_left = await at_left() if not old_left.failed else old_left
                if old_left.failed or new_left.failed:
                    why_left = ("it could not be run on the settings the sample left out "
                                f"({old_left.failed or new_left.failed})")
                else:
                    found_left = _speed.compare(old_left, new_left, reference=(first,))
                    if found_left.bad:
                        _improve.restore(root, original)
                        again_left = await at_left()
                        _improve.restore(root, best["files"])
                        if not again_left.failed:
                            found_left = _speed.compare(old_left, new_left, reference=(first,),
                                                        ignore=_speed.varying(old_left, again_left))
                    if found_left.bad:
                        why_left = (f"on the settings the sample left out {len(found_left.bad)} value(s) changed, first: "
                                    f"{found_left.bad[0]}")
            record["left_out_check"] = {"settings": len(left_cells), "not_checked": left_unchecked,
                                        "passed": not why_left}
            if why_left:
                record["kept"] = False
                record["left_out_check"]["why"] = why_left
                for entry in record["rounds"]:
                    if entry.get("outcome") == "kept":
                        entry["outcome"] = "not kept"
                        entry["reason"] = f"{entry.get('reason', '')}; then undone: {why_left}"
                best = unchanged
                _improve.restore(root, original)
                log.warning("[improve] The speed-up is not kept: %s; the simulation is left as it was.", why_left)
            else:
                for what, results in pending:
                    await asyncio.to_thread(_code_project.record_change, root, what, category="changed",
                                            results=results, log=log)
                log.info("[improve] On %d setting(s) the sample left out, the sped-up simulation gives the same numbers as "
                         "the unchanged code%s%s.", len(left_cells),
                         f" ({left_unchecked} more not checked for time)" if left_unchecked else "",
                         f"; {found_left.note()}" if found_left.rounded else "")
        if coarser is not None and record["kept"]:
            # Judged on coarser copies, a kept change is run once more, old and new, on a setting of the plan itself (the
            # one the timing found cheapest): a change that is exact on a coarse copy and not at the plan's resolution
            # (a branch on the size of the problem, a tolerance) shows there. It is not kept unless both finish with the
            # same numbers.
            costs = {_trial_runner.cell_key(p.cell): float(p.seconds) for p in full_probes or []
                     if getattr(p, "cell", None) is not None}
            full = min(full_cells, key=lambda c: costs.get(_trial_runner.cell_key(c), math.inf))
            # Its own allowance (the rounds may have used the step's time): the step's own time shared by its two runs,
            # three when the numbers vary between runs. A setting that does not finish in it fails the check, and the
            # change is not kept: the step never runs past its own time for this check.
            cap = max(1, int(own_s / (3 if noisy else 2)))
            key = _trial_runner.cell_key(full)

            async def at_plan() -> Any:
                return await _speed.run_sample(self.executor, python, root, module, [full],  # type: ignore[attr-defined]
                                               deterministic=det, thresholds=thresholds, in_each_run=inside, env=env,
                                               timeout_s=cap, log=log, timeouts={key: cap}, repeats=1, kinds=kinds)

            _improve.restore(root, original)
            old_full = await at_plan()
            # A number that changed between runs of the unchanged code on the copies is left out here only when it also
            # changes between two runs of the unchanged code on this setting.
            ignore: set[Any] = set()
            if noisy and not old_full.failed:
                again_full = await at_plan()
                ignore = _speed.varying(old_full, again_full) if not again_full.failed else set()
            _improve.restore(root, best["files"])
            new_full = await at_plan() if not old_full.failed else old_full
            # how much a number varies is taken from the sample too: on one setting of a study with no randomness a number
            # does not vary, and a difference at rounding level would count as a change there
            found = _speed.compare(old_full, new_full, ignore=ignore, reference=(first,))
            bad = [] if new_full.failed else found.bad
            if new_full.failed or bad:
                why_full = (f"it could not be checked on a setting of the plan ({new_full.failed})" if new_full.failed
                            else f"on a setting of the plan {len(bad)} value(s) changed, first: {bad[0]}")
                record["kept"] = False
                record["full_check"] = {"cell": full, "passed": False, "why": why_full}
                best = unchanged
                _improve.restore(root, original)
                log.warning("[improve] The speed-up found on the coarser copies is not kept: %s; the simulation is left as "
                            "it was.", why_full)
            else:
                record["full_check"] = {"cell": full, "passed": True, "old_s": round(old_full.seconds, 3),
                                        "new_s": round(new_full.seconds, 3)}
                if found.rounded:
                    record["full_check"]["rounding"] = {"numbers": found.rounded, "largest_share": found.largest}
                for what, results in pending:
                    await asyncio.to_thread(_code_project.record_change, root, what, category="changed",
                                            results=results, log=log)
                log.info("[improve] On a setting of the plan itself the sped-up simulation gives the same numbers (%s "
                         "against %s)%s.", _estimate.plain_duration(new_full.seconds),
                         _estimate.plain_duration(old_full.seconds), f"; {found.note()}" if found.rounded else "")
        record["sample_s_before"] = unchanged_s
        record["sample_s_after"] = best["sample"].seconds
        record["speedup"] = unchanged_s / max(best["sample"].seconds, 1e-9)
        record["needed"] = needed
        if record["kept"]:
            # Timed twice; the slower timing stands (one timing of the same study differs by a quarter or more).
            runs_timed = []
            # Counted as the sizing counts it: settings asked for together run as many at a time, each as much slower,
            # as FI measured before the change (the cost record); counted one after another, a scan of 16 at a time
            # read as several hours where the sizing said half an hour.
            measured = _cost_model.read(root)
            together = (dict(at_once=int(measured.at_once), slowdown=measured.slowdown)
                        if measured is not None and int(measured.at_once or 1) > 1 and measured.slowdown else {})
            for _ in range(2):
                probes = await time_study()
                if probes is None:
                    break
                e = _estimate.estimate(grid, runs, det, probes, **together)
                if e is not None:
                    runs_timed.append((e.seconds, probes))
            if len(runs_timed) == 2:
                slower = max(runs_timed, key=lambda t: t[0])
                record["probes"] = slower[1]
                record["estimate_after_s"] = [round(t[0] * _estimate.SAFETY, 1) for t in runs_timed]
            # For a search this timing is of its coarse scan only: the whole study, with the search's evaluations, is
            # timed again right after (_size_the_scan), and says its own estimate.
            what = "the search's coarse scan" if extra_cells else "the study"
            log.info("[improve] The simulation is %.1f times faster with the same numbers on the sample%s.", record["speedup"],
                     f"; timed twice, {what} would now take about "
                     f"{_estimate.plain_duration(max(record['estimate_after_s']))}"
                     if record.get("estimate_after_s") else "")
        else:
            log.info("[improve] No change made the simulation clearly faster with the same numbers; it is left as it was.")
        self._save_speed_record(record)
        return record

    def _save_speed_record(self, record: dict[str, Any]) -> None:
        root = self.quest_root  # type: ignore[attr-defined]
        try:
            (root / ".fi").mkdir(parents=True, exist_ok=True)
            (root / ".fi" / "improve_speed.json").write_text(
                json.dumps({k: v for k, v in record.items() if k != "probes"}, indent=1, default=str), encoding="utf-8")
        except OSError:
            pass

    def _search_already_run(self, runner: Any, env: Any) -> bool:
        """Whether the search this run would start already ran, to its end or to the time it was given, on the simulation
        as it is now (FI's own record of it, :meth:`core.optimise.OptimisationRunner.kept_search`: the same simulation
        code and inputs, plan, seed and stops), under the same time limit. Then the run uses that record and only the
        analysis runs again (a repair of the analysis after an eight-hour search ran the whole search again): the scan is
        not timed and the simulation not sped up again (a kept speed-up changes the simulation, so the record would no
        longer be its search), and the time that search was given (the cut FI recorded for it) is given again. The cut on
        record stays the one the search ran under: the paper says the time allowed from it. ``False``,
        and the study is sized as before, on a first run (no record), after any change to the simulation, for a longer
        time limit, or when the cut on record is not that search's."""
        kept_search = getattr(runner, "kept_search", None)
        best = kept_search(env if isinstance(env, dict) else None) if callable(kept_search) else None
        if not isinstance(best, dict):
            return False
        # The limit the cut was recorded with is the time that was left then (:meth:`_time_left_s`): where a commission's
        # clock counts, less is left now, and the search still stands for what it was given. More left than it had is
        # another limit, and so is a lowered ``execution.timeout_s``.
        full_s = float(self.config.execution.timeout_s)  # type: ignore[attr-defined]
        limit_s = self._time_left_s()
        cut = _estimate.read_record(self.quest_root).get("truncated")  # type: ignore[attr-defined]
        cut = cut if isinstance(cut, dict) and cut.get("kind") == "search" else None
        if str((cut or {}).get("run_id") or "") != str(best.get("run_id") or ""):
            return False  # the cut on record is not the one that search ran under
        if cut is not None and not limit_s <= float(cut.get("limit_s") or 0.0) <= full_s:
            return False
        reserve = min(max(0.0, float((cut or {}).get("check_reserve_s") or 0.0)), limit_s / 2.0)
        deadline = (cut or {}).get("search_deadline_s")
        deadline = float(deadline) if isinstance(deadline, (int, float)) and not isinstance(deadline, bool) else None
        stopped = (best.get("evaluations") or {}).get("stopped_because")
        ran_for = (best.get("time") or {}).get("limit_seconds")
        if stopped == "time":
            # A search the clock stopped stands for the time it was given, not a longer one (a second more is the cut's
            # rounding to a tenth of a second); it is given that time again, never more.
            if not isinstance(ran_for, (int, float)) or isinstance(ran_for, bool):
                return False
            now_s = int(limit_s - reserve) if deadline is None else min(int(limit_s - reserve), int(deadline))
            now_s -= _better.held_s(self.quest_root)  # type: ignore[attr-defined]
            if now_s > ran_for + 1:
                return False
            deadline = float(ran_for) if deadline is None else min(deadline, float(ran_for))
        runner.check_reserve_s = reserve
        runner.search_deadline_s = deadline
        if hasattr(runner, "searches_that_fit"):
            runner.searches_that_fit = int(cut["searches_that_fit"]) if (cut or {}).get("searches_that_fit") else None
            runner.evaluations_each = (int(cut["evaluations_per_search"])
                                       if (cut or {}).get("searches_that_fit") and cut.get("evaluations_per_search") is not None
                                       else None)
        runner.run_id = str((cut or {}).get("run_id") or "")
        if hasattr(runner, "first_cells"):
            runner.first_cells = int(cut["planned_settings"]) if cut and cut.get("planned_settings") else None
        self._log.info("[execute] the search for the best design already ran on this simulation as it is now: FI uses "  # type: ignore[attr-defined]
                       "its record and runs only the analysis again (the run is not timed or sped up again)")
        return True

    def _clear_cut(self, runner: Any) -> None:
        """A search is sized again at every run: the cut an earlier sizing recorded (and the time it kept for FI's check) is
        taken away first, so a study that now fits is never described as cut."""
        runner.check_reserve_s = 0.0
        runner.search_deadline_s = None
        if hasattr(runner, "searches_that_fit"):
            runner.searches_that_fit = None
            runner.evaluations_each = None
        runner.run_id = ""
        if hasattr(runner, "first_cells"):
            runner.first_cells = None
        record = _estimate.read_record(self.quest_root)  # type: ignore[attr-defined]
        if record.pop("truncated", None) is not None:
            _estimate.write_record(self.quest_root, record)  # type: ignore[attr-defined]

    def _cut_grid(self, state: Any, runner: Any, est: _estimate.Estimate, limit_s: float, probes: list[Any], *,
                  base: dict[str, Any], detail: str, stop_text: str, first_cells: int | None = None) -> dict[str, Any] | None:
        """A grid study FI's timing says does not fit, after every speed-up: ``None`` to go on, cut at the time limit
        (:meth:`_run_up_to_the_limit`), else the quest's stop. When fewer than :data:`core.run_estimate.FEW_FIT_SHARE` of its
        settings fit and the plan has not been asked yet (:meth:`_asks_plan_before_cut`), FI stops with what it measured
        instead, so the evidence gate asks the plan once for a study that fits; after that ask the study is cut. A
        commissioned grid reaches this only after its plan was asked to make it smaller (:meth:`_resize_commissioned`) and
        it still does not fit: it is handed back, never cut. Not even one setting fitting stops as before."""
        fits_in = self._what_fits(est, limit_s)
        one_s = _estimate.cheapest_setting_s(probes)
        commissioned = getattr(self.config, "commission", None) is not None  # type: ignore[attr-defined]
        if _estimate.one_fits(one_s, limit_s) and (
                commissioned or self._asks_plan_before_cut(state, self.quest_root, fits_in)):  # type: ignore[attr-defined]
            text = self._few_fit_text(est, limit_s, fits_in or {}, asks=not commissioned)
            self._log.warning("[execute] %s", text)  # type: ignore[attr-defined]
            print(f"[FI] {text[:1].upper()}{text[1:]}.")
            # A commissioned study's stop stands on a resume (no ``fit_ask``): its plan was already asked here.
            _estimate.write_record(self.quest_root, {**base, "fits": False, "stopped": text, "fit": fits_in,  # type: ignore[attr-defined]
                                                     **({} if commissioned else {"fit_ask": True})})
            return self._stop_too_long(text, fit=fits_in)
        if self._run_up_to_the_limit(runner, est, limit_s, one_s, kind="grid", base=base, detail=detail, fit=fits_in,
                                     first_cells=first_cells):
            return None
        _estimate.write_record(self.quest_root, {**base, "fits": False, "stopped": stop_text, "fit": fits_in})  # type: ignore[attr-defined]
        return self._stop_too_long(stop_text, fit=fits_in)

    @staticmethod
    def _asks_plan_before_cut(state: Any, quest_root: Any, fit: dict[str, Any] | None) -> bool:
        """Whether a grid study that does not fit goes back to the plan once before it is cut: FI's own timing says fewer than
        :data:`core.run_estimate.FEW_FIT_SHARE` of its settings fit (:func:`core.run_estimate.few_fit`), and the plan has
        not yet been asked for a study that fits, on the conditions the evidence gate asks it on
        (``Engine._no_results_verdict``: no such ask yet, the first design, a plan.md)."""
        state = state if isinstance(state, dict) else {}
        return (_estimate.few_fit(fit) and int(state.get("evidence_fit_redesigns") or 0) < 1
                and int(state.get("iteration", 0) or 0) == 0 and _plan.plan_path(Path(quest_root)).is_file())

    @staticmethod
    def _few_fit_text(est: _estimate.Estimate, limit_s: float, fit: dict[str, Any], *, asks: bool = True) -> str:
        """The stop's sentence when fewer than one in ten of a study's settings fit (:meth:`_cut_grid`). ``asks=False``: a
        commissioned study whose plan was asked to make it smaller, which still does not fit and is handed back (a share of
        one in ten or more is then said as it is)."""
        tail = ("FI asks the plan once for a study that fits before it runs only a part of this one" if asks else
                "the plan was asked to make the commissioned study smaller and it still does not fit, so it is handed back")
        return f"{RunChecksMixin._over_text(est, limit_s, fit)}; {tail}"

    @staticmethod
    def _over_text(est: _estimate.Estimate, limit_s: float, fit: dict[str, Any]) -> str:
        """What FI's timing says of a study that does not fit: its settings, their time, the limit, and how many fit."""
        at_once = f" with {est.at_once} running at the same time" if est.at_once > 1 else ""
        n, total = int(fit.get("settings_that_fit") or 1), int(fit.get("settings") or est.cells)
        return (f"the experiment's {total:,} settings would take {'at least ' if est.at_least else 'about '}"
                f"{_estimate.plain_duration(est.seconds * _estimate.SAFETY)}{at_once}, more than the "
                f"{_estimate.plain_duration(limit_s)} allowed, "
                + ("because the longest of them takes that long, however many run at the same time"
                   if fit.get("one_setting_s") else f"and only {n:,} of them fit"
                   + (", fewer than one in ten" if not fit or _estimate.few_fit(fit) else "")))

    def _run_up_to_the_limit(self, runner: Any, est: _estimate.Estimate, limit_s: float, one_s: float | None, *, kind: str,
                             base: dict[str, Any] | None = None, planned: dict[str, Any] | None = None,
                             reserve_s: float = 0.0, detail: str = "", fit: dict[str, Any] | None = None,
                             first_cells: int | None = None, deadline_s: float | None = None) -> bool:
        """A study FI's own timing says does not fit the time allowed is run anyway, up to the limit, unless not even one
        setting (or one design) fits: ``True`` to go on. FI does not choose which settings matter, so a grid runs its
        settings spread over the plan's values (``order: spread``, :func:`core.optimise_search.iter_spread_cells`: every
        value of every setting is reached early, with no model and no randomness, instead of the plan's first few), and a
        search runs its baseline, its coarse scan, its search and then FI's check, as it always does; the check keeps the
        time it needs (``reserve_s``, never more than half the limit) so the scan and the search cannot take all of it. The
        cut is kept in ``.fi/run_estimate.json`` (``truncated``); the paper and the quality report say what ran from FI's
        records (:func:`core.disclosure.cut_short_text`). A commissioned grid is never cut: its plan is asked to make it
        smaller (:meth:`_resize_commissioned`), and one that still does not fit is handed back. A search's size (its starting points and evaluations) is never one of them: a commission has no key
        for it, so it is the plan's own choice and runs up to the limit, as it does without a commission."""
        if not _estimate.one_fits(one_s, limit_s):
            return False
        if kind != "search" and getattr(self.config, "commission", None) is not None:  # type: ignore[attr-defined]
            return False
        reserve = min(max(0.0, reserve_s), limit_s / 2.0)
        cut = {"kind": kind, "estimate_s": est.seconds * _estimate.SAFETY, "at_least": bool(est.at_least),
               "limit_s": float(limit_s), "settings": int(est.cells), "one_s": one_s,
               "order": _trial_runner.ORDER_SPREAD if kind == "grid" else _trial_runner.ORDER_PLAN,
               "run_id": uuid.uuid4().hex[:12], "check_reserve_s": round(reserve, 1), **(planned or {}), "detail": detail.split("; FI does not run")[0],
               **({"planned_settings": int(first_cells)} if first_cells else {}), **({"fit": fit} if fit else {})}
        what = "the search for the best design" if kind == "search" else "the experiment"
        line = (f"The plan has {int(est.cells):,} settings, more than the {_optimise_search.MAX_LISTED_SETTINGS:,} FI lists at most; FI estimates they "
                f"would take {'at least ' if est.at_least else 'about '}{_estimate.plain_duration(est.seconds * _estimate.SAFETY)}"
                f" (the limit is {_estimate.plain_duration(limit_s)}); it will plan {first_cells:,} of them, spread over the "
                "plan's values, and run them until the time limit, and the paper will say what was and was not done"
                ) if first_cells else (
                f"FI estimates {what} would take {'at least ' if est.at_least else 'about '}"
                f"{_estimate.plain_duration(est.seconds * _estimate.SAFETY)}, more than the "
                f"{_estimate.plain_duration(limit_s)} allowed; it will run the plan's settings "
                + ("spread over the plan's values" if kind == "grid" else "in the plan's order")
                + " until the time limit, and the paper will say what was and was not done")
        self._log.warning("[execute] %s", line)  # type: ignore[attr-defined]
        print(f"[FI] {line}")
        runner.run_id = cut["run_id"]
        if first_cells:
            runner.first_cells = int(first_cells)
        if kind == "grid":
            runner.cost = None
            if hasattr(runner, "order"):
                runner.order = cut["order"]
        else:
            runner.check_reserve_s = reserve
            # The search stops at the time FI's cost model gives it, so the check and the analysis keep theirs.
            runner.search_deadline_s = deadline_s
            if hasattr(runner, "searches_that_fit"):
                runner.searches_that_fit = int(cut["searches_that_fit"]) if cut.get("searches_that_fit") else None
                runner.evaluations_each = (int(cut["evaluations_per_search"])
                                           if cut.get("searches_that_fit") and cut.get("evaluations_per_search") is not None
                                           else None)
            if deadline_s is not None:
                cut["search_deadline_s"] = round(float(deadline_s), 1)
        record = {k: v for k, v in (base or {}).items() if k not in ("stopped", "fit")}
        record.setdefault("limit_s", float(limit_s))
        record.update(fits=False, truncated=cut, says=line)
        _estimate.write_record(self.quest_root, record)  # type: ignore[attr-defined]
        return True

    def _stop_too_long(self, text: str, fit: dict[str, Any] | None = None) -> dict[str, Any]:
        """The quest's plain stop: nothing was run for the study, it would not fit, and no paper is written. ``fit``
        (:meth:`_what_fits`): what FI measured, which lets the evidence gate ask the plan once for a study that fits."""
        out = self._stop_before_run(text, "too_long")
        if fit:
            out["exec_result"]["too_long_fit"] = dict(fit)
        return out

    @staticmethod
    def _what_fits(est: _estimate.Estimate, limit_s: float, *, kept_s: float = 0.0,
                   search: bool = False) -> dict[str, Any] | None:
        """What FI measured about a study too long to run: the seconds one setting takes (as the run would take them,
        with the settings that run at the same time), how many settings fit the time allowed with FI's margin, and the
        settings the plan has. ``limit_s`` is the whole time allowed, the one the stop's sentence names; ``kept_s`` is the
        part of it kept for what runs after the settings (FI's check of a best design at finer settings), margin included.
        ``None`` when nothing was measured."""
        if est.cells <= 0 or est.seconds <= 0:
            return None
        kept_s = max(0.0, float(kept_s))  # the real time kept, even past the time allowed: the record never shrinks it
        # What is paid once per new value is not a cost of every setting: it is named apart, so the plan can take fewer of
        # those values, and the settings that fit are counted from what is left of the time.
        once = min(float(est.once_s) * max(1.0, float(est.slowdown or 1.0)), est.seconds * 0.999)
        per = (est.seconds - once) / est.cells
        room = max(per, (max(1.0, limit_s - kept_s)) / _estimate.SAFETY - once)
        out = {"seconds_per_setting": round(per, 3), "at_least": bool(est.at_least), "settings": int(est.cells),
               "settings_that_fit": max(1, int(room / per)), "limit_s": float(limit_s), "margin": _estimate.SAFETY,
               "search": bool(search)}
        if _estimate.one_setting_decides(est):
            out["one_setting_s"] = round(float(est.seconds), 1)
        if kept_s > 0:
            out["kept_s"] = round(kept_s, 1)
        if once > 0:
            out.update(once_s=round(once, 1), once_axes=list(est.once_axes))
        return out

    def _stop_before_run(self, text: str, kind: str, tried: list[str] | None = None,
                         advice: str | None = None, ran: bool = False) -> dict[str, Any]:
        """The quest's plain stop before the study (``too_long``: it would not fit the time allowed; ``not_run``: a text of
        the simulation could not be checked), with no paper. ``ran``: the trials did run and the stop is in the analysis."""
        if ran:
            self._log.warning("[execute] %s; stopping, no paper is written", text)  # type: ignore[attr-defined]
        else:
            self._log.warning("[execute] %s; stopping, the study was not run", text)  # type: ignore[attr-defined]
        return {
            "exec_result": {
                "returncode": 1, "duration_s": 0.0, "timed_out": False, "stdout_tail": "", "stderr_tail": text[-2000:],
                "packages_note": getattr(self, "_packages_note", ""), "failed_script": "", "flat_output": "",
                "numeric_warnings": [], kind: text, **({f"{kind}_tried": tried} if tried else {}),
            **({f"{kind}_advice": advice} if advice else {}),
            },
            "exec_give_up_reason": text,
            "figures": [], "figure_records": {}, "result_json": {}, "exec_patch_pending": False,
            "result_json_replicates": [], "result_json_deterministic": False, "result_json_trials": False,
            "result_json_replicate_seed_ignored": False, "result_json_no_random_source": False,
        }
