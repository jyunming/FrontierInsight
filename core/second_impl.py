"""A second, independently written version of the key functions, and the engine's comparison of the two.

The model's package is written one function at a time (:mod:`core.function_steps`), each checked against a worked example
FI computes from the plan's own formula. A function with no example, or one whose example happens to agree with a
misreading, can still be wrong. Here a second writer, who sees only the description of the function (its card or
equation, the literature passages, the signatures of the functions it calls, the example INPUTS) and never the first
version or any expected output, writes the function again. FI then calls both on a small set of inputs it builds itself
and compares the answers:

* ``agree``: the two give the same results on every input both can take. Weaker evidence when both writers are the same
  model family (``same_family`` in the record says so).
* ``disagree``: first FI runs the plan's known-answer checks once with each version (:meth:`SecondImpl._known_value`);
  when the first version meets a known value the function decides and the second does not (and none favours the
  second), the first is kept, nothing is repaired and the judge is not asked (``unresolved`` with ``known_value``);
  when the time given to those runs ends part way, the checks compared by then decide the same way and the rest are
  said not compared. Otherwise a judge reads the description and both versions and says ``main_wrong`` (the main
  version is repaired, and the repair is kept only if the function still passes its own tests), ``reference_wrong``
  (the second version is rewritten once), ``done_by_caller`` (the part of the description the first version leaves out
  is done where the study's code calls it, at a line of that code the judge names: :func:`callers_text`; the
  second version is rewritten once without that part) or ``card_ambiguous``. At most :data:`MAX_ROUNDS` rounds; what is still open
  is ``unresolved``. With a coding agent, a ``main_wrong`` goes to the agent, except when FI's own records refute it
  (:func:`held_by_example`: FI's equation test holds the first version to the plan's worked example and it meets it,
  the second version misses it, no known-answer check favours the second): then the second version is written once
  more with FI's reason, and if it still misses the example the first is kept (``unresolved`` with
  ``worked_example``).
* ``unconfirmed``: the comparison could not be made (no inputs, a version that would not load, a request that was lost,
  the call limit). Never a repair, never a stop.

The inputs come from the plan's worked example when it has one; otherwise from FI's own record of what the function is
called with when the simulation runs once at a setting of the plan (:func:`capture_inputs`, through FI's trial harness),
so a function the plan gives no example for is still compared, on the very inputs the study gives it.

``unresolved`` and ``unconfirmed`` come with one plain sentence for QUALITY.md and the writer
(:func:`limitations`; the writer says it in the discussion, :func:`core.code_review.write_note`). Nothing here stops a quest and nothing asks a person.

The model is reached through injected callbacks, so the engine's per-step providers decide who writes and who judges:
``chat(node, messages)`` with the nodes ``second_impl`` and ``second_impl.adjudicate``; ``run(argv)`` runs
``python <argv>`` from the quest folder in the quest's environment (as :class:`core.function_steps.FunctionFiller` does);
``repair_main`` and ``still_passes`` belong to the main implementation. A model never supplies an expected number.

Bounds and resume. Every request is counted in ``.fi/second_impl.json`` BEFORE it is sent (``calls``, at most
:func:`max_calls_for`), and the judge's verdict is saved as soon as it is read, so a resume reuses finished functions,
repeats no request, and a request sent whose answer was not saved is not sent again (that function is ``unconfirmed``).

The second versions live in ``<quest>/.fi/second_impl/<function>.py``, never in ``code/`` (the gate receipt hashes
``code/``). Pure helpers (key function choice, inputs, comparison) are importable and tested on their own.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import logging
import math
import re
import string
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, NamedTuple

from . import equation_measure as _em
from . import equation_tests as _eqt
from . import function_steps as _fs
from . import oracle_forms as _forms
from .provider import CallOutOfTime
from .provider import within as _within

RECORD = Path(".fi") / "second_impl.json"
DIR = Path(".fi") / "second_impl"
#: What each key function was called with when FI ran the simulation once (:func:`capture_inputs`).
CAPTURED = DIR / "captured_inputs.json"
#: The calls kept per function, and the most numbers kept from one call.
CAPTURE_CALLS = 3
CAPTURE_ELEMENTS = 20000
#: Fixed limits (not settings).
MAX_KEY = 6
MAX_ROUNDS = 2
MAX_INPUTS = 8
MIN_INPUTS = 4
REL = 1e-6
#: Below this, a result that is exactly 0 on one side agrees with a round-off result on the other.
ZERO_FLOOR = 1e-12
MAX_REFERENCE_LINES = 120
#: The time after which no further run of the plan's known-answer checks is started for one function's two versions
#: (:meth:`SecondImpl._known_value`); a run already started is held to what is left of it. Running out is never a stop:
#: the checks compared before then decide as they would have, and with none that decides the judge is asked.
KNOWN_VALUE_BUDGET_S = 180.0

NODE_WRITE, NODE_ADJUDICATE = "second_impl", "second_impl.adjudicate"
AGREE, DISAGREE, UNCONFIRMED, UNRESOLVED, SKIPPED, WORKING = "agree", "disagree", "unconfirmed", "unresolved", "skipped", "working"
FINAL = (AGREE, UNRESOLVED, UNCONFIRMED, SKIPPED)
MAIN_WRONG, REFERENCE_WRONG, AMBIGUOUS = "main_wrong", "reference_wrong", "card_ambiguous"
#: The part of the description version 1 leaves out is done where the study's code calls it (the judge names the line
#: of the code it was shown): version 1 is not wrong, and version 2 is written again without that part.
DONE_BY_CALLER = "done_by_caller"
_RANDOM_PARAMS = {*_eqt.RNG_PARAMS, _eqt.SEED_PARAM}

Message = dict[str, str]
ChatFn = Callable[[str, list[Message]], Awaitable[str]]
#: What the engine's run appends to a command's stderr when the command ran out of time.
TIMED_OUT = "(timed out)"
#: The record's code fingerprint after a finding went to the code's own writer: never a file's, so the next pass treats
#: every function's earlier verdict as one about other code.
HANDED_TO_WRITER = "handed to the code's writer"
#: The comparison's time limit never starts below this (it was a fixed limit before it ran apart); the study's own
#: setup trial's measured duration is added to it. A limit, not a cost: whether a pass on a deadline has the time to
#: compare a function is decided by what FI measured (:meth:`SecondImpl._compare_cost_s`).
COMPARE_BASE_S = 180
RunFn = Callable[[list[str]], Awaitable[tuple[int, str, str]]]
#: ``repair_main(name, problem, cases)``: try once to repair the main function in ``code/``; ``True`` when a new version
#: was written there. ``problem`` is plain text for the repairing prompt; ``cases`` are the disagreeing inputs.
RepairFn = Callable[[str, str, list[dict[str, Any]]], Awaitable[bool]]
#: ``still_passes(name)``: the function's own example and relation tests, run again on what is now in ``code/``.
PassesFn = Callable[[str], Awaitable[bool]]
FamilyFn = Callable[[str], "str | None"]


def max_calls_for(cap: int = MAX_KEY) -> int:
    """The most requests the step may make in a quest: ``3 * cap + 6``."""
    return 3 * int(cap) + 6


def _text(value: Any, limit: int = 400) -> str:
    return " ".join(str(value if value is not None else "").split())[:limit]


# --- which functions ------------------------------------------------------------------------------------------------------


def _is_random(spec: _fs.Spec, protocol: dict[str, Any] | None) -> str:
    """Why a function is skipped for being random, or ``""``."""
    try:
        params = {p.lstrip("*") for p in spec.params()}
    except SyntaxError:
        params = set()
    if params & _RANDOM_PARAMS:
        return f"its result is a random draw (it takes {', '.join(sorted(params & _RANDOM_PARAMS))}); two draws cannot be compared exactly"
    unset = (None, False, "", 0, "false", "False")
    if spec.card and spec.card.get("random") not in unset:
        return "the step's card says its result is a random draw; two draws cannot be compared exactly"
    if spec.kind == _fs.EQUATION:
        eq = next((e for e in _eqt.eligible(protocol) if _eqt._text(e["id"]) == spec.equation), None)
        if eq is not None and _eqt.is_random(eq):
            return "the equation's result is a random draw; two draws cannot be compared exactly"
    return ""


def _metric_text(protocol: dict[str, Any] | None) -> tuple[str, str]:
    """``(headline metric text, text of all metrics)`` from the protocol: ``precision.metric`` is the headline, the
    ``metrics`` list holds the rest (every string in an entry counts)."""
    protocol = protocol if isinstance(protocol, dict) else {}
    precision = protocol.get("precision") if isinstance(protocol.get("precision"), dict) else {}
    headline = _text(precision.get("metric"), 200)
    parts: list[str] = []
    metrics = protocol.get("metrics")
    for m in metrics if isinstance(metrics, list) else []:
        parts.append(json.dumps(m, default=str) if isinstance(m, (dict, list)) else str(m))
    allm = " ".join(parts)
    if headline:
        # a metric entry whose id is the headline contributes its whole text to the headline
        head_parts = [p for p in parts if headline.lower() in p.lower()]
        return (headline + " " + " ".join(head_parts)).strip(), (allm + " " + headline).strip()
    return "", allm


def _mentions(text: str, spec: _fs.Spec) -> bool:
    low = text.lower()
    if not low.strip():
        return False
    keys = [spec.name]
    if spec.kind == _fs.EQUATION:
        keys.append(spec.equation)
    elif spec.card and spec.card.get("name"):
        keys.append(str(spec.card["name"]))
    for k in keys:
        k = str(k).strip().lower()
        if k and re.search(r"(?<![a-z0-9_])" + re.escape(k) + r"(?![a-z0-9_])", low):
            return True
    return False


def feeds(specs: list[_fs.Spec], protocol: dict[str, Any] | None) -> dict[str, int]:
    """``{function: 0 feeds the headline metric, 1 feeds another metric}``; absent = feeds none. A function feeds a metric
    when the metric's text names it (its name, its equation id or its step's name), or when a function that does depends
    on it (``depends_on``) or, for a step, uses its equation (``uses``)."""
    headline, everything = _metric_text(protocol)
    by_name = {s.name: s for s in specs}
    by_eq = {s.equation: s for s in specs if s.kind == _fs.EQUATION}
    out: dict[str, int] = {}
    for rank, text in ((1, everything), (0, headline)):  # the headline is written last so it wins
        todo = [s for s in specs if _mentions(text, s)]
        seen: set[str] = set()
        while todo:
            s = todo.pop()
            if s.name in seen:
                continue
            seen.add(s.name)
            out[s.name] = rank
            for d in s.depends_on:
                if d in by_name:
                    todo.append(by_name[d])
            for u in (s.card or {}).get("uses") or []:
                if _eqt._text(u) in by_eq:
                    todo.append(by_eq[_eqt._text(u)])
    return out


def key_functions(specs: list[_fs.Spec], protocol: dict[str, Any] | None, cap: int = MAX_KEY
                  ) -> tuple[list[_fs.Spec], dict[str, str]]:
    """``(the functions to write a second version of, {skipped name: why})``. Order: steps with no usable worked example,
    then functions that feed the headline metric, then those that feed another metric, then equations, then the other steps.
    A function whose result is random is skipped (and said). At most ``cap`` are returned."""
    skipped: dict[str, str] = {}
    live: list[_fs.Spec] = []
    for s in specs:
        why = _is_random(s, protocol)
        if why:
            skipped[s.name] = why
        else:
            live.append(s)
    feed = feeds(live, protocol)

    def tier(s: _fs.Spec) -> tuple[int, int]:
        if s.kind == _fs.STEP and (s.card or {}).get("example_state") != "ok":
            return 0, 0
        if s.name in feed:
            return 1, feed[s.name]
        if s.kind == _fs.EQUATION:
            return 2, 0
        return 3, 0

    ordered = sorted(range(len(live)), key=lambda i: (*tier(live[i]), i))
    return [live[i] for i in ordered][: max(0, int(cap))], skipped


# --- inputs (built by FI, deterministic) -----------------------------------------------------------------------------------


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _numbers_only(v: list[Any]) -> bool:
    return all(_is_num(x) or (isinstance(x, list) and _numbers_only(x)) for x in v)


def _is_array(v: Any) -> bool:
    """A list of numbers, nested to any depth. A list that holds anything else further down (a complex number as FI
    records it, a dict, text) is not one: it is handed to both versions as it was recorded, never rescaled."""
    return isinstance(v, list) and bool(v) and _numbers_only(v)


def _scale(v: Any, f: float) -> Any:
    if isinstance(v, list):
        return [_scale(x, f) for x in v]
    if isinstance(v, int):
        return v * 2 if f == 2.0 else v  # an integer stays an integer: only doubling keeps it one
    return float(v) * f if v != 0 else f / 2.0


def _flat(v: Any) -> list[float]:
    return [y for x in v for y in _flat(x)] if isinstance(v, list) else [float(v)]


def _shift(v: Any, d: float) -> Any:
    if isinstance(v, list):
        return [_shift(x, d) for x in v]
    return v + int(d) if isinstance(v, int) else float(v) + d


def domain_of(spec: _fs.Spec, protocol: dict[str, Any] | None, base: dict[str, Any] | None) -> Callable[[dict[str, Any]], bool] | None:
    """Whether the plan's own worked example still defines the function at an input: a predicate on a case, or ``None``
    when there is none to apply. The example's ``expected_formula`` is the plan's statement of the function's value in
    terms of its inputs, and FI's calculator computes it (:func:`core.oracle_forms.formula_value`); an input at which the
    formula has no real value (a square root of a negative number, a division by zero) is outside the function's domain,
    where both versions are free to answer anything, so a difference there says nothing about either. Only used when the
    formula is computable at the example's own inputs (so it is read, and its names are the inputs'), and only for
    inputs that are all plain numbers; every other case is taken as defined."""
    example: Any = None
    if spec.card:
        example = spec.card.get("example")
    else:
        eq = next((e for e in _eqt.eligible(protocol) if _eqt._text(e["id"]) == spec.equation), None)
        example = (eq or {}).get("example")
    formula = example.get("expected_formula") if isinstance(example, dict) else None
    formulas = list(formula.values()) if isinstance(formula, dict) else [formula]
    if (not formulas or any(f is None or not str(f).strip() for f in formulas) or not isinstance(base, dict)
            or not all(_is_num(v) for v in base.values())):
        return None

    def value(case: dict[str, Any], f: Any) -> float | None:
        return _forms.formula_value({"expected_formula": f, "case": case})[0]

    if any(value(base, f) is None for f in formulas):
        return None  # not readable from the example's inputs: nothing says where the function is defined

    def defined(case: dict[str, Any]) -> bool:
        if not all(_is_num(v) for v in case.values()):
            return True
        return all(value(case, f) is not None for f in formulas)

    return defined


def build_inputs(base: dict[str, Any], ranges: dict[str, Any] | None = None, limit: int = MAX_INPUTS,
                 defined: Callable[[dict[str, Any]], bool] | None = None) -> list[dict[str, Any]]:
    """The inputs both versions are called with: the example inputs; every scalar at x0.5, x2 and x0.9; arrays rescaled and
    shifted; the edges of a known range. Deterministic; duplicates dropped; at most ``limit``. Strings, booleans, dicts and
    complex values are kept as they are. A function with only such inputs is called on the example alone. ``defined`` (:func:`domain_of`):
    a case outside the function's domain is left out (the example itself always stays), so the scaled copies of the
    example never ask a function a question its own formula cannot answer."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(case: dict[str, Any], *, first: bool = False) -> None:
        key = json.dumps(case, sort_keys=True, default=str)
        if key not in seen and len(out) < limit and (first or defined is None or defined(case)):
            seen.add(key)
            out.append(case)

    add(dict(base), first=True)
    scalars = [k for k, v in base.items() if _is_num(v)]
    arrays = [k for k, v in base.items() if _is_array(v)]
    for f in (0.5, 2.0, 0.9):
        if scalars:
            add({k: (_scale(v, f) if k in scalars else v) for k, v in base.items()})
    if arrays:
        add({k: (_scale(v, 2.0) if k in arrays else v) for k, v in base.items()})
        # An array's size is its largest finite number; one with none (empty, or no finite value) counts as 1.
        sizes = [max((abs(x) for x in _flat(base[k]) if math.isfinite(x)), default=0.0) or 1.0 for k in arrays]
        d = 0.1 * max(sizes)
        add({k: (_shift(v, d) if k in arrays else v) for k, v in base.items()})
    edges = {k: r for k, r in (ranges or {}).items()
             if k in base and isinstance(r, (list, tuple)) and len(r) == 2 and all(_is_num(x) for x in r)}
    if edges:
        for side in (0, 1):
            add({k: (edges[k][side] if k in edges else v) for k, v in base.items()})
    if len(out) < MIN_INPUTS:  # too few distinct cases: one scalar at a time, doubled
        for k in scalars:
            add({kk: (_scale(v, 2.0) if kk == k else v) for kk, v in base.items()})
    return out


def _signature_defaults(signature: str) -> dict[str, Any] | None:
    """A case from the signature's own defaults, when every parameter has a plain one; else ``None``."""
    try:
        node = ast.parse(signature.rstrip().rstrip(":") + ":\n    pass").body[0]
    except SyntaxError:
        return None
    if not isinstance(node, ast.FunctionDef):
        return None
    a = node.args
    pos = [*a.posonlyargs, *a.args]
    defaults: dict[str, Any] = {}
    for arg, d in zip(pos[len(pos) - len(a.defaults):], a.defaults):
        defaults[arg.arg] = d
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        if d is not None:
            defaults[arg.arg] = d
    case: dict[str, Any] = {}
    for arg in [*pos, *a.kwonlyargs]:
        node_d = defaults.get(arg.arg)
        if node_d is None:
            return None
        try:
            case[arg.arg] = ast.literal_eval(node_d)
        except (ValueError, SyntaxError):
            return None
    return case or None


def example_inputs(spec: _fs.Spec, protocol: dict[str, Any] | None,
                   captured: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any] | None:
    """The inputs of the plan's worked example (the INPUTS only, never the expected value), else the first call FI
    recorded when the simulation ran (``captured``, :func:`capture_inputs`), else the signature's defaults when it has
    them for every parameter, else ``None``."""
    row: dict[str, Any] | None = None
    if spec.kind == _fs.STEP and spec.card and spec.card.get("example") is not None:
        pseudo = {"model": {"equations": [{"id": spec.equation, "formula": spec.card.get("does") or spec.card.get("name") or "step",
                                           "role": "analyses", "example": spec.card["example"],
                                           "random": spec.card.get("random")}]}}
        row = next((r for r in _eqt.example_rows(pseudo) if r["id"] == spec.equation), None)
    elif spec.kind == _fs.EQUATION:
        row = next((r for r in _eqt.example_rows(protocol) if r["id"] == spec.equation), None)
    if row is not None and row.get("state") == "ok" and row.get("inputs"):
        try:
            params = {p for p in spec.params() if not p.startswith("*")}
        except SyntaxError:
            params = set()
        case = {k: v for k, v in row["inputs"].items() if k in params}
        if case:
            return case
    calls = (captured or {}).get(spec.name) or []
    if calls and isinstance(calls[0], dict) and calls[0]:
        return dict(calls[0])
    return _signature_defaults(spec.signature)


async def capture_inputs(run: Callable[[list[str]], Awaitable[Any]], quest_root: Path | str, package: str,
                         names: list[str], cells: list[dict[str, Any]], *, deterministic: bool,
                         in_each_run: dict[str, list[Any]] | None = None,
                         thresholds: dict[str, Any] | None = None,
                         budget_s: float | None = None,
                         kinds: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """FI runs the simulation at each of ``cells`` in turn (settings of the plan; each part of a study takes other paths
    through the code) through its own trial harness, with each of ``names`` (functions of the package's model) recording
    the distinct calls it gets, each argument by its parameter's name, kept only when every argument is plain data
    (numbers, text, lists, dicts with text keys, real or complex arrays of at most :data:`CAPTURE_ELEMENTS` numbers; a
    function, an object or a dict with other keys is not); it stops once every function has
    :data:`CAPTURE_CALLS` calls. ``run(argv)`` runs ``python <argv>`` from the quest folder. Saved in :data:`CAPTURED`;
    ``{}`` when no run could be made. Never an expected value: only what each function is given. ``kinds``: what each cell
    is for (``"scan"`` unless it says ``"search"``: a search's baseline design), told to the code beside the cell."""
    from . import trial_runner as _trials

    root = Path(quest_root)
    folder = root / DIR / "capture"
    folder.mkdir(parents=True, exist_ok=True)
    (root / _trials.HARNESS_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / _trials.HARNESS_PATH).write_text(_trials.HARNESS_SOURCE, encoding="utf-8")
    (root / CAPTURED).unlink(missing_ok=True)
    out: dict[str, list[dict[str, Any]]] = {}
    called_at: dict[str, list[int]] = {}
    counted: dict[str, dict[str, int]] = {}
    observed: list[int] = []
    ran: list[int] = []
    took: dict[int, float] = {}
    seeds: dict[int, Any] = {}
    returned: dict[str, set[str]] = {}
    deadline = time.monotonic() + budget_s if budget_s else None
    for index, cell in enumerate(cells):
        if all(len(out.get(n, [])) >= CAPTURE_CALLS for n in names) and all(n in called_at for n in names):
            break
        if deadline is not None and index and time.monotonic() > deadline:
            break  # the time given is spent: the settings run so far are the record
        got = await _run_instrumented(run, root, package, names, cell, f"calls{index}", deterministic=deterministic,
                                      in_each_run=in_each_run, thresholds=thresholds,
                                      kind=(kinds or [])[index] if index < len(kinds or []) else "scan")
        if got is None:
            continue
        if (got.get("row") or {}).get("status") == "ok":
            ran.append(index)
            if isinstance(got["row"].get("duration_s"), (int, float)):
                took[index] = float(got["row"]["duration_s"])
            seeds[index] = got["row"].get("seed")
            # Observed: the setting ran to the end and the recording gave its counts. Only there does a function with no
            # call mean "not called"; anywhere else it is "not observed".
            if isinstance(got.get("counts"), dict):
                observed.append(index)
        for n, count in (got.get("counts") or {}).items():
            if str(n) in names and isinstance(count, int) and count > 0:
                called_at.setdefault(str(n), []).append(index)
                counted.setdefault(str(n), {})[str(index)] = count
        for n, keys in (got.get("returned") or {}).items():
            if str(n) in names and isinstance(keys, list):
                returned.setdefault(str(n), set()).update(str(k) for k in keys)
        for n, calls in (got.get("cases") or {}).items():
            if str(n) not in names or not isinstance(calls, list):
                continue
            kept = out.setdefault(str(n), [])
            for c in calls:
                if isinstance(c, dict) and c and c not in kept and len(kept) < CAPTURE_CALLS:
                    kept.append(c)
    out = {n: calls for n, calls in out.items() if calls}
    # The setting that ran to the end in the least time (the first that ran when no time was recorded): a comparison of two
    # versions of a function calls the study's entry on it once, so the study has set what a trial sets before the versions
    # are called. It is run as the study's trials are: the same kind, the same thresholds, the seed FI gave it.
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    at = min(took, key=lambda i: (took[i], i)) if took else (ran[0] if ran else None)
    setup = {}
    if at is not None:
        setup = {"entry": "run_cell" if deterministic else "run_trial", "cell": {**cells[at], **inside},
                 "kind": (kinds or [])[at] if at < len(kinds or []) else "scan",
                 "thresholds": dict(thresholds or {}), "seed": seeds.get(at), "duration_s": took.get(at)}
    (root / CAPTURED).write_text(json.dumps({"cases": out, "called_at": called_at, "calls": counted, "observed": observed, "ran": ran, "took": {str(i): s for i, s in took.items()}, "setup": setup,
                                             "returned": {n: sorted(k) for n, k in returned.items()},
                                             "cells": [dict(c) for c in cells],
                                             "kinds": [(kinds or [])[i] if i < len(kinds or []) else "scan"
                                                       for i in range(len(cells))]}, default=str), encoding="utf-8")
    return out


async def _run_instrumented(run: Callable[[list[str]], Awaitable[Any]], root: Path, package: str, names: list[str],
                            cell: dict[str, Any], tag: str, *, deterministic: bool,
                            in_each_run: dict[str, list[Any]] | None, thresholds: dict[str, Any] | None,
                            shift: dict[str, Any] | None = None, kind: str = "scan",
                            replace: dict[str, Any] | None = None,
                            also: list[str] | None = None, limit_s: float | None = None,
                            trial: int = 0) -> dict[str, Any] | None:
    """One run of the simulation at ``cell`` through FI's trial harness with ``names`` instrumented (and, with ``shift``
    ``{"name", "scale"}``, that function's result changed by that share; with ``replace`` ``{"name", "path", ...}``, that
    function of the model replaced by the one the file at ``path`` defines, see ``_fi_capture``; ``also``: files that
    run reads, named on the command line so a run kept apart from the quest is given them; ``limit_s``: the most the run
    may take, passed to a ``run`` that takes it; ``trial``: which trial of a random simulation, with that trial's seed):
    ``{"cases", "counts", "shifted", "row"}`` (the trial's row as the harness wrote it), ``None`` when the run could not
    be made."""
    from . import trial_runner as _trials

    folder = root / DIR / "capture"
    folder.mkdir(parents=True, exist_ok=True)
    plan = _trials._plan(root, "code/simulate.py", {k: [v] for k, v in cell.items()}, runs_per_setting=trial + 1, base_seed=0,
                         deterministic=deterministic, folder=folder, out_name=tag + "-{index}.out.jsonl",
                         thresholds=thresholds, in_each_run=in_each_run, kind=kind)
    if not plan:
        return None
    task = plan[0]
    spec_path = root / task["spec"]
    part = DIR / "capture" / f"{tag}.json"
    (root / part).unlink(missing_ok=True)
    try:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
        data["trials"] = data["trials"][-1:]
        data["capture"] = {"module": f"{package}.model", "names": list(names), "path": part.as_posix(),
                           "limit": CAPTURE_CALLS, "max_elements": CAPTURE_ELEMENTS, "shift": shift,
                           "replace": replace}
        spec_path.write_text(json.dumps(data, default=str), encoding="utf-8")
        # The record's path is named on the command line too, so a run made from a copy of the quest gives it back.
        argv = [_trials.HARNESS_PATH.as_posix(), task["spec"], task["out"], part.as_posix(), *(also or [])]
        if limit_s is not None and "limit_s" in inspect.signature(run).parameters:
            await run(argv, limit_s=limit_s)  # type: ignore[call-arg]
        else:
            await run(argv)
        got = json.loads((root / part).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 -- no record of the run
        return None
    if not isinstance(got, dict):
        return None
    row: dict[str, Any] = {}
    try:
        for line in (root / task["out"]).read_text(encoding="utf-8").splitlines():
            item = json.loads(line) if line.strip().startswith("{") else None
            if isinstance(item, dict) and item.get("nonce") == task["nonce"] and "trial" in item:
                row = item
    except (OSError, ValueError):
        pass
    return {**got, "row": row}


def read_captured(quest_root: Path | str) -> dict[str, Any]:
    """The record :func:`capture_inputs` saved: ``cases`` (calls by function), ``called_at`` (the indices of the cells
    each function was called at), ``calls`` (how many calls each function got at each such cell), ``observed`` (the cells
    that ran to the end with their calls recorded: only there is a function with no call "not called"), ``ran`` (the
    indices of the cells that ran to the end), ``returned`` (for a function that
    returned a dict, every key it returned) and ``cells``; ``{}`` when there is none."""
    try:
        data = json.loads((Path(quest_root) / CAPTURED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and "cases" in data else {}


#: Where FI keeps which checked functions the headline results depend on (:func:`dependence`).
DEPENDENCE = DIR / "dependence.json"
#: The verdicts of :func:`dependence`. ``no_change_seen``: no compared result moved when the function's result was changed
#: (a null change shows nothing: a threshold decision need not flip at one setting, a fit recovers what generated the
#: data), so it is never reported as the function being unused. ``discarded``: every call of it in the code throws its
#: result away (:func:`discarded_calls`), the one "unused" that FI can show. ``stops_when_changed``: the simulation stops when the function's result is changed
#: (it may compare its own number with it); neither shown to feed the headline results nor shown not to.
FEEDS, NO_CHANGE, NOT_CALLED, NOT_RUN, STOPS, DISCARDED = ("feeds", "no_change_seen", "not_called", "could_not_run",
                                                         "stops_when_changed", "discarded")
#: The shares by which a checked function's result is changed, in turn: the second only when the run stops at the first.
SHIFTS = (0.05, 0.005)
#: At most this many of the settings a function was called at are tried (the first, the last, one between).
DEPENDENCE_CELLS = 3


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    if _is_num(a) and _is_num(b):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return fa == fb or abs(fa - fb) <= 1e-12 * max(1.0, abs(fa), abs(fb))
    return a == b


def _has_finite(v: Any) -> bool:
    """Whether ``v`` holds at least one finite number (a number, or a dict or list of them)."""
    if isinstance(v, dict):
        return any(_has_finite(x) for x in v.values())
    if isinstance(v, list):
        return any(_has_finite(x) for x in v)
    return _is_num(v) and math.isfinite(float(v))


def _spread_cells(where: list[int]) -> list[int]:
    """The first, the last and one between of the settings a function was called at."""
    if len(where) <= DEPENDENCE_CELLS:
        return list(where)
    return sorted({where[0], where[len(where) // 2], where[-1]})


def discarded_calls(code_root: Path | str, names: list[str]) -> dict[str, int]:
    """``{name: calls}`` for each of ``names`` that the code calls and always throws the result of away: the call stands
    alone as a statement, or its result is put in a name that nothing in the same function (or module) reads. A function
    with one call whose result is used anywhere, or with no call found in the code at all, is left out. This is what FI
    can show mechanically about "unused": a change of the result that moves nothing shows no such thing (a decision need
    not flip, a fit recovers what generated the data). Code of ``tests``, ``fi_core`` and the environment is not read."""
    root = Path(code_root)
    wanted = set(names)
    seen: dict[str, list[bool]] = {}
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).parts
        if any(part in ("tests", "fi_core", "__pycache__", ".venv", "venv", "site-packages") or part.startswith("fi_")
               for part in rel[:-1]) or path.name.startswith(("fi_", "test_")):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, ValueError):
            continue
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for call in [n for n in ast.walk(tree) if isinstance(n, ast.Call)]:
            fn = call.func
            called = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if called not in wanted:
                continue
            parent = parents.get(call)
            if isinstance(parent, ast.Expr):
                seen.setdefault(called, []).append(True)
                continue
            targets = None
            if isinstance(parent, ast.Assign) and parent.value is call:
                targets = parent.targets
            elif isinstance(parent, ast.AnnAssign) and parent.value is call:
                targets = [parent.target]
            used = True
            if targets is not None:
                bound = [t.id for t in targets if isinstance(t, ast.Name)]
                if len(bound) == len(targets) and all(isinstance(t, ast.Name) for t in targets):
                    scope = parent
                    while scope in parents and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                        scope = parents[scope]
                    reads = {n.id for n in ast.walk(scope) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                    used = any(b != "_" and b in reads for b in bound)
            seen.setdefault(called, []).append(not used)
    return {n: len(v) for n, v in seen.items() if v and all(v)}


async def dependence(run: Callable[[list[str]], Awaitable[Any]], quest_root: Path | str, package: str,
                     names: list[str], headline: set[str], *, deterministic: bool,
                     in_each_run: dict[str, list[Any]] | None = None,
                     thresholds: dict[str, Any] | None = None, budget_s: float | None = None) -> dict[str, Any]:
    """Whether the headline results are computed with each checked function of ``names``. At up to
    :data:`DEPENDENCE_CELLS` settings where the function was called (:func:`read_captured`), FI runs the simulation once
    as it is and once with every real number the function returns changed by up to :data:`SHIFTS` (5%; 0.5% when the run
    stops at 5%). A headline result that changes depends on it (``feeds``), once a second run as it is gives the same
    numbers as the first (a result that differs between the two is left out of the comparison; when none repeats,
    ``could_not_run``). Results that come out the very same at every setting tried are recorded as ``no_change_seen``
    and claim nothing (see :data:`NO_CHANGE`). A function every call of which throws its result away
    (:func:`discarded_calls`) is ``discarded``, whatever the runs show. A run that
    stops whenever the result is changed is ``stops_when_changed`` (neither). A function never called at the settings
    that ran is ``not_called``. ``headline``: the names of the headline results, compared as the headline check compares
    them; only finite numbers of the run as it is are compared (every result it returns when a headline result is not
    among them, since that one is computed later from them; said so).
    Only references to the function through its module are reached (a copy kept before the run, in a table, is not).
    Saved in :data:`DEPENDENCE` with the hash of the code it was made on. Never a stop."""
    from . import criteria as _criteria
    from . import hidden_check as _hidden

    root = Path(quest_root)
    record = read_captured(root)
    cells = record.get("cells") or []
    kinds = record.get("kinds") or []
    called_at = record.get("called_at") or {}
    ran = [i for i in record.get("ran") or [] if isinstance(i, int)]
    # A record made before the observed settings were kept has every setting that ran as observed.
    seen = [i for i in (record.get("observed") if isinstance(record.get("observed"), list) else ran) if isinstance(i, int)]
    keys = {_criteria._key(h) for h in headline}
    plain_runs: dict[tuple[int, int], dict[str, Any]] = {}
    deadline = time.monotonic() + budget_s if budget_s else None

    def late() -> bool:
        return deadline is not None and time.monotonic() > deadline

    async def plain(i: int, again: int = 0) -> dict[str, Any]:
        if (i, again) not in plain_runs:
            got = await _run_instrumented(run, root, package, [], cells[i], f"plain{i}" + ("b" if again else ""),
                                          deterministic=deterministic, in_each_run=in_each_run, thresholds=thresholds,
                                          kind=kinds[i] if i < len(kinds) else "scan")
            plain_runs[(i, again)] = (got or {}).get("row") or {}
        return plain_runs[(i, again)]

    def _whole(value: Any) -> bool:
        items = value if isinstance(value, (list, tuple)) else [value]
        nums = [float(v) for v in items if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
        return bool(nums) and all(v == int(v) for v in nums)

    async def at_cell(name: str, i: int) -> dict[str, Any]:
        if late() and (i, 0) not in plain_runs:
            return {"status": NOT_RUN, "why": "the time given to this check was spent"}
        base = await plain(i)
        if base.get("status") != "ok":
            return {"status": NOT_RUN, "why": "the setting did not run as it is"}
        values = base.get("values") or {}
        finite = [k for k in values if _has_finite(values[k])]
        judged = [k for k in finite if _criteria._key(k) in keys]
        # A headline result the run does not return is computed later from what it returns (an average over runs, a
        # fit across settings): then every result the run returns may feed it, and all of them are compared.
        fallback = not keys or not keys <= {_criteria._key(k) for k in values}
        judged = finite if fallback else judged
        if not judged:
            return {"status": NOT_RUN, "why": "the setting gave no number to compare"}
        stopped = False
        for scale in SHIFTS:
            if late():
                return {"status": NOT_RUN, "why": "the time given to this check was spent"}
            got = await _run_instrumented(run, root, package, [name], cells[i], f"shift_{name}_{i}",
                                          deterministic=deterministic, in_each_run=in_each_run, thresholds=thresholds,
                                          shift={"name": name, "scale": scale},
                                          kind=kinds[i] if i < len(kinds) else "scan")
            row = (got or {}).get("row") or {}
            if not row:
                return {"status": NOT_RUN, "why": "the run with its result changed gave no result"}
            if not (got.get("counts") or {}).get(name):
                return {"status": NOT_RUN, "why": "it was not called when the setting was run again"}
            if not (got.get("shifted") or {}).get(name):
                return {"status": NOT_RUN, "why": "what it returns holds no number other than zero that FI can change"}
            if row.get("status") != "ok":
                stopped = True
                continue
            changed = [k for k in judged if not _same_value(values.get(k), (row.get("values") or {}).get(k))]
            if not changed and all(_whole(values.get(k)) for k in judged):
                return {"status": NOT_RUN, "why": "every result compared is a whole number (a count, a yes/no, a step "
                                                  "of a grid), which a change of a few percent need not move"}
            if not changed:
                return {"status": NO_CHANGE, "results": judged[:8], "scale": scale, "all_results": fallback}
            if late():
                return {"status": NOT_RUN, "why": "the time given to this check was spent"}
            # A result that differs between two runs of the setting as it is (a time it took, an unseeded draw) says
            # nothing either way: only the results that repeat are judged.
            again = await plain(i, 1)
            if again.get("status") != "ok":
                return {"status": NOT_RUN, "why": "the setting did not run as it is a second time"}
            noisy = {k for k in judged if not _same_value(values.get(k), (again.get("values") or {}).get(k))}
            steady = [k for k in judged if k not in noisy]
            real = [k for k in changed if k not in noisy]
            if real:
                # Which of them are headline results by name: with the fallback, a value that moved may be one the
                # analysis never uses, so the record keeps the two apart.
                return {"status": FEEDS, "scale": scale, "all_results": fallback,
                        "headline_moved": [k for k in real if _criteria._key(k) in keys][:5],
                        "how": "changed with its result changed: " + ", ".join(real[:5])}
            if not steady:
                return {"status": NOT_RUN, "why": "the results change between two runs of the same setting"}
            if all(_whole(values.get(k)) for k in steady):
                return {"status": NOT_RUN, "why": "every result compared is a whole number (a count, a yes/no, a step "
                                                  "of a grid), which a change of a few percent need not move"}
            return {"status": NO_CHANGE, "results": steady[:8], "scale": scale, "all_results": fallback,
                    "not_repeating": sorted(noisy)[:8]}
        return {"status": STOPS} if stopped else {"status": NOT_RUN, "why": "no run was made"}

    out: dict[str, Any] = {}
    thrown_away = discarded_calls(root / "code", names)
    for name in names:
        if not ran:
            out[name] = {"status": NOT_RUN, "why": "the simulation did not run to the end at the settings FI tried"}
            continue
        where = [i for i in called_at.get(name) or [] if isinstance(i, int) and 0 <= i < len(cells)]
        if not where:
            if not seen:
                out[name] = {"status": NOT_RUN, "why": "the calls were not observed at any setting FI ran"}
            else:
                out[name] = {"status": NOT_CALLED, "settings_run": len(seen)}
            continue
        if name in thrown_away:  # shown from the code itself; no run of FI's is needed to say it
            out[name] = {"status": DISCARDED, "calls": thrown_away[name]}
            continue
        tried: list[dict[str, Any]] = []
        for i in _spread_cells(where):
            if late() and tried:
                break
            entry = {**await at_cell(name, i), "cell": cells[i]}
            tried.append(entry)
            if entry["status"] == FEEDS:
                break
        states = [e["status"] for e in tried]
        if FEEDS in states:
            out[name] = next(e for e in tried if e["status"] == FEEDS)
        elif states and all(s == NO_CHANGE for s in states):
            out[name] = {**tried[0], "settings_tried": len(tried)}
        elif STOPS in states:
            out[name] = {"status": STOPS, "settings_tried": len(tried)}
        else:
            out[name] = next((e for e in tried if e["status"] == NOT_RUN), {"status": NOT_RUN, "why": "no run was made"})
    (root / DEPENDENCE).parent.mkdir(parents=True, exist_ok=True)
    (root / DEPENDENCE).write_text(json.dumps({"code_sha256": _hidden.code_sha(root), "names": list(names),
                                               "functions": out}, indent=1, default=str), encoding="utf-8")
    return out


def read_dependence(quest_root: Path | str) -> dict[str, Any]:
    """The verdicts :func:`dependence` saved, by function; ``{}`` when there is none or it was made on other code."""
    from . import hidden_check as _hidden

    try:
        data = json.loads((Path(quest_root) / DEPENDENCE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    # Read by the rule it was made with: main's, for a record an older FI wrote (core/hidden_check.py same_code).
    if not isinstance(data, dict) or not _hidden.same_code(data.get("code_sha256"), Path(quest_root)):
        return {}
    functions = data.get("functions")
    return functions if isinstance(functions, dict) else {}


def dependence_gaps(quest_root: Path | str) -> list[str]:
    """Evidence gaps: a checked function whose result the code throws away wherever it is called (its tests say nothing
    about the results). A change of its result that moved nothing is no gap, and neither is a function never called at the
    settings FI ran: a reference formula or a function of the analysis is not called by the simulation, and that is no
    fault."""
    return [line for name, e in read_dependence(quest_root).items() if (e or {}).get("status") == DISCARDED
            for line in dependence_sentences({name: e})]


def dependence_sentences(record: dict[str, Any]) -> list[str]:
    """One plain sentence per checked function the headline results were not shown to use. A change of its result that
    moved no compared result (``no_change_seen``) says nothing either way and has no sentence."""
    out = []
    for name, e in (record or {}).items():
        status = (e or {}).get("status")
        if status == DISCARDED:
            out.append(f"`{name}` is called in the code but its result is thrown away, so the tests of `{name}` say "
                       "nothing about the results")
        elif status == NOT_CALLED:
            out.append(f"`{name}`, a function FI tested, was not called at the {e.get('settings_run')} setting(s) FI "
                       "ran, so FI could not show that the headline results are computed with it")
    return out


def ranges_of(spec: _fs.Spec, protocol: dict[str, Any] | None) -> dict[str, Any]:
    """``{input: [low, high]}`` when the card or equation (or its example) states a range for it, else ``{}``."""
    sources: list[Any] = []
    if spec.card:
        sources += [spec.card.get("ranges"), (spec.card.get("example") or {}).get("ranges") if isinstance(spec.card.get("example"), dict) else None]
    else:
        eq = next((e for e in _eqt.eligible(protocol) if _eqt._text(e["id"]) == spec.equation), None)
        if eq:
            sources += [eq.get("ranges"), (eq.get("example") or {}).get("ranges") if isinstance(eq.get("example"), dict) else None]
    for s in sources:
        if isinstance(s, dict):
            return {str(k): v for k, v in s.items()}
    return {}


class Tolerance(NamedTuple):
    """How close two versions must be: ``rel`` relative to the smaller result, ``abs`` absolute (the larger of the two
    allows the pair); ``basis`` says in plain words where it comes from, for the record."""
    rel: float
    abs: float
    basis: str


def tolerance_for(spec: _fs.Spec, protocol: dict[str, Any] | None) -> Tolerance:
    """How close two versions of a function must be, read from the plan: the tolerance its worked example states, in the mode
    it states (relative or absolute), whether or not a numerical method is named. When the example states none (with or without a
    method), the two are held to round-off only (``equation_tests.RELATIVE``): no looseness is guessed and there is no floor
    of FI's own. A NaN or an infinity against a number is a disagreement at any tolerance."""
    example: Any = None
    if spec.card:
        example = spec.card.get("example")
    else:
        eq = next((e for e in _eqt.eligible(protocol) if _eqt._text(e["id"]) == spec.equation), None)
        example = _eqt.stated_example(eq) if eq else None  # a tolerance stated beside the example counts too
    if isinstance(example, dict):
        stated = _eqt._number(example.get("tolerance"))
        mode = _text(example.get("tolerance_mode")).lower() or "relative"
        if stated is not None and stated > 0 and mode in ("relative", "absolute"):
            if mode == "absolute":
                return Tolerance(0.0, float(stated), f"within {float(stated):g} (absolute), the tolerance the plan's example states")
            return Tolerance(float(stated), 0.0, f"within {float(stated):g} (relative), the tolerance the plan's example states")
    return Tolerance(_eqt.RELATIVE, 0.0, f"within {_eqt.RELATIVE:g} (relative), floating-point round-off: the plan's example states no tolerance")


# --- comparing two results -------------------------------------------------------------------------------------------------


def decode(x: Any) -> Any:
    """A result as the comparison script wrote it (tagged non-finite floats, complex numbers, dicts, other types) back to
    Python values."""
    if isinstance(x, dict):
        if set(x) == {"f"}:
            return float(x["f"])
        if set(x) == {"c"}:
            return complex(decode(x["c"][0]), decode(x["c"][1]))
        if set(x) == {"d"}:
            return {k: decode(v) for k, v in x["d"].items()}
        if set(x) == {"t"}:
            return _Tuple(decode(i) for i in x["t"])
        if set(x) == {"r"}:
            return _Other(str(x["r"]))
    if isinstance(x, list):
        return [decode(i) for i in x]
    return x


class _Tuple(list):
    """A result a function returned as a tuple: several separate items, not one series of values."""


class _Other(str):
    """A result of a type the script could not carry (an object, a function): its type name, never a value to compare."""


class _Uncompared(str):
    """In the list of what was not compared: a result that both versions return, one of them as a :class:`_Other`."""


def _close(a: float, b: float, rel: float, abs_tol: float = 0.0) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    if a == b:
        return True
    lo = min(abs(a), abs(b))
    if lo == 0.0:
        return max(abs(a), abs(b)) <= max(ZERO_FLOOR, abs_tol)
    return abs(a - b) <= max(rel * lo, abs_tol)


def same(a: Any, b: Any, rel: float = REL, abs_tol: float = 0.0) -> bool:
    """Whether two decoded results agree: numbers within ``rel`` (relative) or ``abs_tol`` (absolute; NaN with NaN; infinities by sign), integers,
    strings and booleans exactly, lists and dicts element by element with the same shape."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, _Other) or isinstance(b, _Other):
        return isinstance(a, _Other) and isinstance(b, _Other) and a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if _is_num(a) and _is_num(b):
        return _close(float(a), float(b), rel, abs_tol)
    if isinstance(a, complex) or isinstance(b, complex):
        try:
            ca, cb = complex(a), complex(b)
        except (TypeError, ValueError):
            return False
        return _close(ca.real, cb.real, rel, abs_tol) and _close(ca.imag, cb.imag, rel, abs_tol)
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, rel, abs_tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same(a[k], b[k], rel, abs_tol) for k in a)
    if a is None and b is None:
        return True
    return False


def compare_shared(a: Any, b: Any, rel: float = REL, path: str = "", abs_tol: float = 0.0) -> tuple[int, bool, list[str], list[str]]:
    """Compare what both versions return, matched by name (dict keys present in both, at every depth) or position (lists
    of the same length). ``(values compared, whether one of them differs, notes, missing)``. ``missing`` holds the path of
    every key the first version (``a``) returns that the second lacks: it was not compared, so the step cannot be agree.
    A key only the second version returns is a note. Everything that is not a dict or a list of the same length as the
    other is judged by :func:`same`, so a real difference is judged as before."""
    if isinstance(a, dict) and isinstance(b, dict):
        notes: list[str] = []
        missing = [f"{path}.{k}" if path else str(k) for k in a if k not in b]
        extra = sorted(str(k) for k in b if k not in a)
        if extra:
            notes.append(f"{path or 'the result'}: only the second version returns {', '.join(extra)}; those were not compared")
        n, differs = 0, False
        for k in a:
            if k in b:
                cn, cd, cnotes, cmiss = compare_shared(a[k], b[k], rel, f"{path}.{k}" if path else str(k), abs_tol)
                n, differs = n + cn, differs or cd
                notes += cnotes
                missing += cmiss
        return n, differs, notes, missing
    if isinstance(a, _Tuple) and isinstance(b, _Tuple) and len(a) != len(b):
        # What is compared is what both versions return: the items in the same positions. The items only one of them returns
        # are named, not compared, and are no disagreement.
        n, differs, notes, missing = 0, False, [], []
        for i, (x, y) in enumerate(zip(a, b)):
            cn, cd, cnotes, cmiss = compare_shared(x, y, rel, f"{path}[{i}]", abs_tol)
            n, differs = n + cn, differs or cd
            notes += cnotes
            missing += cmiss
        longer, which = (a, "first") if len(a) > len(b) else (b, "second")
        extra = [str(i + 1) for i in range(min(len(a), len(b)), len(longer))]
        notes.append(f"{path or 'the result'}: only the {which} version returns item{'s' if len(extra) > 1 else ''} "
                     f"{' and '.join(extra) if len(extra) < 3 else ', '.join(extra)}; not checked by the other version")
        return n, differs, notes, missing
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and any(isinstance(x, (dict, list)) for x in a + b):
        n, differs, notes, missing = 0, False, [], []
        for i, (x, y) in enumerate(zip(a, b)):
            cn, cd, cnotes, cmiss = compare_shared(x, y, rel, f"{path}[{i}]", abs_tol)
            n, differs = n + cn, differs or cd
            notes += cnotes
            missing += cmiss
        return n, differs, notes, missing
    if isinstance(a, _Other) or isinstance(b, _Other):
        # An object or a function says nothing of the numbers in it: neither its type's name against another's (an image
        # object against a function that gives the image was read as two results) nor the same name twice.
        kind = a if isinstance(a, _Other) else b
        return 0, False, [], [_Uncompared(f"{path or 'the result'} (an object of type {kind})")]
    return 1, not same(a, b, rel, abs_tol), [], []


def _recorded_complex(value: Any) -> complex | None:
    """The complex number a recorded input stands for (``{"__complex__": [re, im]}``, as the trial harness writes it)."""
    pair = value.get("__complex__") if isinstance(value, dict) and len(value) == 1 else None
    if isinstance(pair, list) and len(pair) == 2 and all(_is_num(x) for x in pair):
        return complex(pair[0], pair[1])
    return None


def short(value: Any, limit: int = 120) -> str:
    """A result in few characters for a sentence or a prompt. A complex number FI recorded is shown as the number."""
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list):
        shown = ", ".join(short(v, 30) for v in value[:6]) + (f", ... ({len(value)} values)" if len(value) > 6 else "")
        return "[" + shown + "]"
    if isinstance(value, dict):
        z = _recorded_complex(value)
        if z is not None:
            return f"{z:.6g}"
        return "{" + ", ".join(f"{k}: {short(v, 30)}" for k, v in list(value.items())[:4]) + "}"
    return str(value)[:limit]


#: The exceptions that mean a version was not given a name or module it needs to run (not what it computes). An
#: AttributeError or an UnboundLocalError can be the version's own fault and stays a reported disagreement.
NOT_RUN_ERRORS = ("NameError", "ImportError", "ModuleNotFoundError")
_SETUP_SAID = {"ran": "the study's setup trial ran to the end", "failed": "the study's setup trial did not run to the end",
               "none": "the study's setup trial was not run"}


def judge_rows(rows: list[dict[str, Any]], inputs: list[dict[str, Any]], rel: float, setup: str = "none",
               abs_tol: float = 0.0) -> dict[str, Any]:
    """The verdict on the rows the script returned (one per input: ``main`` / ``ref`` results, or ``main_err`` /
    ``ref_err``). Both raising excludes the input; one raising is a ``domain`` disagreement; otherwise the values are
    compared. ``{"status": agree|disagree|unconfirmed, "compared", "excluded", "disagreements": [{inputs, main, other, kind}]}``."""
    compared = excluded = unshared = 0
    # For each version: how many compared inputs it raised on, and how many of those raised a missing name or module.
    raised = {"main": 0, "ref": 0}
    not_run = {"main": 0, "ref": 0}
    first_error = {"main": "", "ref": ""}
    missing: list[str] = []
    bad: list[dict[str, Any]] = []
    notes: list[str] = []
    for case, row in zip(inputs, rows):
        m_err, r_err = row.get("main_err"), row.get("ref_err")
        if m_err and r_err:
            excluded += 1
            continue
        compared += 1
        for tag, err in (("main", m_err), ("ref", r_err)):
            if err:
                raised[tag] += 1
                kind = str(err).split(":")[0].strip()
                not_run[tag] += kind in NOT_RUN_ERRORS
                first_error[tag] = first_error[tag] or kind
        if m_err or r_err:
            bad.append({"inputs": case, "kind": "domain",
                        "main": f"raised {m_err}" if m_err else short(decode(row.get("main"))),
                        "other": f"raised {r_err}" if r_err else short(decode(row.get("ref")))})
        else:
            shared, differs, case_notes, case_missing = compare_shared(decode(row.get("main")), decode(row.get("ref")), rel, "", abs_tol)
            missing += [m for m in case_missing if m not in missing]
            notes += [n for n in case_notes if n not in notes]
            if differs:
                bad.append({"inputs": case, "kind": "value", "main": short(decode(row.get("main"))),
                            "other": short(decode(row.get("ref")))})
            elif shared == 0:
                unshared += 1
    # A version whose every error, on every input it was given, is a missing name or module was not given what it needs to
    # run: that is no disagreement about the step. Any other error stays a result of the function.
    for tag, name in (("main", "first"), ("ref", "second")):
        if compared and raised[tag] == compared and not_run[tag] == compared:
            said = _SETUP_SAID.get(setup, _SETUP_SAID["none"])
            return {"status": UNCONFIRMED, "compared": 0, "excluded": excluded, "disagreements": [],
                    "why": f"the {name} version could not be run in the comparison: {first_error[tag]} ({said})"}
    if bad:
        status = DISAGREE
    elif compared == 0 or unshared == compared or missing:
        status = UNCONFIRMED
    else:
        status = AGREE
    out: dict[str, Any] = {"status": status, "compared": compared - unshared, "excluded": excluded, "disagreements": bad}
    if notes:
        out["shape_notes"] = notes[:3]
    opaque = [m for m in missing if isinstance(m, _Uncompared)]
    if status == UNCONFIRMED and opaque and len(opaque) == len(missing):
        out["why"] = f"FI cannot compare {', '.join(opaque[:3])}: it holds no number or text to set side by side"
    elif status == UNCONFIRMED and missing:
        missing = [m for m in missing if not isinstance(m, _Uncompared)]
        out["why"] = f"the second version does not return {', '.join(missing[:3])}, so that was not compared"
    elif status == UNCONFIRMED and unshared:
        out["why"] = "the two versions return no value in common to compare"
    return out


_SCRIPT = r'''
import importlib, importlib.util, json, math, sys, time, traceback, warnings
sys.path.insert(0, @CODE@)
try:
    import numpy as np
except Exception:
    np = None


def enc(x):
    if np is not None:
        if isinstance(x, np.ndarray):
            x = x.tolist()
        elif isinstance(x, np.generic):
            x = x.item()
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else {"f": repr(x)}
    if isinstance(x, complex):
        return {"c": [enc(x.real), enc(x.imag)]}
    if isinstance(x, tuple):
        return {"t": [enc(i) for i in x]}
    if isinstance(x, list):
        return [enc(i) for i in x]
    if isinstance(x, dict):
        return {"d": {str(k): enc(v) for k, v in x.items()}}
    return {"r": type(x).__name__}


def dec_in(v):
    # A recorded input as the function was given it. A list that is an array of numbers or of text is an array, as it
    # always was; one that is not (rows of unequal length, a list of dicts) stays the list it was.
    v = plain_in(v)
    if isinstance(v, list) and np is not None:
        try:
            arr = np.array(v)
            if arr.dtype != object:
                return arr
        except Exception:
            pass
    return v


def plain_in(v):
    # A complex number back from {"__complex__": [re, im]}; a dict's values each read as an input; lists kept lists.
    if isinstance(v, dict):
        pair = v.get("__complex__") if len(v) == 1 else None
        if (isinstance(pair, list) and len(pair) == 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in pair)):
            return complex(pair[0], pair[1])
        return {k: dec_in(x) for k, x in v.items()}
    if isinstance(v, list):
        return [plain_in(x) for x in v]
    return v


def done(obj):
    print("SECOND_IMPL: " + json.dumps(obj))
    sys.exit(0)


SETUP_STATE = ["none"]


def _fi_setup(study, setup):
    # The study sets its own constants when a trial runs: one trial at a setting that already ran to the end puts this
    # process in the state a trial's own calls find, with the thresholds a trial gets (for this call only). What the
    # trial returns is not read; whether it ran to the end is said in the output.
    import os
    os.environ["FI_CELL_KIND"] = setup.get("kind") or "check"
    os.environ["FI_THRESHOLDS"] = json.dumps(setup.get("thresholds") or {})
    real = sys.stdout
    sys.stdout = sys.stderr
    SETUP_STATE[0] = "failed"
    try:
        fn = getattr(study, setup["entry"])
        cell = dict(setup["cell"])
        if setup["entry"] == "run_trial":
            fn(cell, 0, int(setup.get("seed") or 0))
        else:
            fn(cell)
        SETUP_STATE[0] = "ran"
    except (Exception, SystemExit):
        pass
    finally:
        sys.stdout = real
        os.environ["FI_CELL_KIND"] = "check"
        os.environ["FI_THRESHOLDS"] = "{}"


try:
    main_mod = importlib.import_module(@MODULE@)
    main_fn = getattr(main_mod, @NAME@)
except BaseException:
    done({"main_import_error": traceback.format_exc()[-600:]})
# The study's own file is loaded as the trial harness loads it, before anything is called: it sets the package's constants.
try:
    if @STUDY@:
        import os as _os
        # Set as the harness sets them for a check call, never inherited from the process that started this script.
        _os.environ["FI_THRESHOLDS"] = "{}"
        _os.environ["FI_CELL_KIND"] = "check"
        _study = _fi_load_study(@STUDY@)
        if @SETUP@:
            _fi_setup(_study, @SETUP@)
except BaseException:
    done({"study_load_error": traceback.format_exc()[-600:]})
try:
    sp = importlib.util.spec_from_file_location("second_impl_reference", @REF@)
    ref_mod = importlib.util.module_from_spec(sp)
    own = @OWN@
    for n in @USES@:
        if n in own:
            dsp = importlib.util.spec_from_file_location("second_impl_reference_" + n, own[n])
            dmod = importlib.util.module_from_spec(dsp)
            for m in @USES@:
                if m != n and hasattr(main_mod, m):
                    setattr(dmod, m, getattr(main_mod, m))
            dsp.loader.exec_module(dmod)
            setattr(ref_mod, n, getattr(dmod, n))
        elif hasattr(main_mod, n):
            setattr(ref_mod, n, getattr(main_mod, n))
    sp.loader.exec_module(ref_mod)
    ref_fn = getattr(ref_mod, @NAME@)
except BaseException:
    done({"ref_import_error": traceback.format_exc()[-600:]})
with open(@INPUTS@, encoding="utf-8") as fh:
    cases = json.load(fh)
rows = []
_fi_out = sys.stdout
_fi_t0 = time.monotonic()
for i, case in enumerate(cases):
    if i < @START@:
        continue  # compared by an earlier run that the time limit stopped
    row = {}
    sys.stdout = sys.stderr  # what the functions print is not read as a result
    try:
        for tag, fn in (("main", main_fn), ("ref", ref_fn)):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    row[tag] = enc(fn(**{k: dec_in(v) for k, v in case.items()}))
            except BaseException as e:
                row[tag + "_err"] = type(e).__name__ + ": " + str(e)[:160]
    finally:
        sys.stdout = _fi_out
    rows.append(row)
    print("\nSECOND_IMPL_ROW: " + json.dumps({"i": i, "row": row, "setup": SETUP_STATE[0],
                                               "t": round(time.monotonic() - _fi_t0, 3)}), flush=True)
done({"rows": rows, "setup": SETUP_STATE[0]})
'''


def compare_script(*, code_dir: str, module: str, name: str, reference: str, inputs: str, uses: list[str],
                   own: dict[str, str] | None = None, study: str = "", setup: dict[str, Any] | None = None,
                   start: int = 0) -> str:
    """The ``-c`` script that imports both versions and calls each on every input; it prints one ``SECOND_IMPL: {json}`` line.
    ``study``: the study's own file (``code/simulate.py``), loaded first the way the trial harness loads it. ``setup``:
    ``{"entry", "cell", "kind"}`` of a setting FI's own run of the study completed; the study's entry is called once on it
    (as a trial is) so the study has set its constants, the same way, before either version is called. ``start``: the
    first input to compare (those before it were compared by a run the time limit stopped)."""
    from .trial_runner import LOAD_STUDY_SOURCE

    text = LOAD_STUDY_SOURCE + _SCRIPT
    for token, value in (("@CODE@", code_dir), ("@MODULE@", module), ("@NAME@", name), ("@REF@", reference),
                         ("@STUDY@", study), ("@SETUP@", dict(setup or {})), ("@INPUTS@", inputs), ("@USES@", list(uses)),
                         ("@OWN@", dict(own or {})), ("@START@", int(start))):
        text = text.replace(token, repr(value))
    return text


def parse_rows(out: str, start: int = 0) -> dict[str, Any] | None:
    """The inputs a comparison stopped before its end had compared, from its ``SECOND_IMPL_ROW`` lines, in order:
    ``{"rows", "setup", "t"}`` (``t``: seconds from the first call to each row's end), or ``None`` when it had compared
    none. The rows start at input ``start`` and end at the first line that is not the next input's (cut short by the
    stop, out of order, or not the harness's own)."""
    rows: list[dict[str, Any]] = []
    times: list[float] = []
    setup = "none"
    for line in (out or "").splitlines():
        if not line.startswith("SECOND_IMPL_ROW: "):
            continue
        try:
            data = json.loads(line[len("SECOND_IMPL_ROW: "):])
        except ValueError:
            break
        if not isinstance(data, dict) or not isinstance(data.get("row"), dict) or data.get("i") != start + len(rows):
            break
        rows.append(data["row"])
        times.append(float(data["t"]) if isinstance(data.get("t"), (int, float)) else math.nan)
        setup = str(data.get("setup") or setup)
    return {"rows": rows, "setup": setup, "t": times} if rows else None


#: A comparison stopped at its time limit is run once more on the inputs left, with a limit from how long the slowest of
#: those it finished took, this many times over.
RETRY_MARGIN = 1.5
#: The time a study's comparisons may add for that, together: this share of the study's time allowed
#: (``execution.timeout_s``), never less than one comparison's base limit.
MORE_TIME_FRACTION = 0.25


def slowest_row_s(times: list[float]) -> float | None:
    """The longest any one input took, from the end time of each (``parse_rows``'s ``t``); ``None`` when not known."""
    if not times or any(not math.isfinite(t) for t in times):
        return None
    return max(b - a for a, b in zip([0.0, *times[:-1]], times))


def parse_output(out: str) -> dict[str, Any] | None:
    for line in reversed((out or "").splitlines()):
        if line.startswith("SECOND_IMPL: "):
            try:
                data = json.loads(line[len("SECOND_IMPL: "):])
            except ValueError:
                return None
            return data if isinstance(data, dict) else None
    return None


# --- the reference version ---------------------------------------------------------------------------------------------


def reference_problem(code: str, spec: _fs.Spec, package: str) -> str:
    """Why a reply cannot serve as the second version (``""`` when it can): it must parse, define the function with the same
    parameter names, and not import the study's own package."""
    if not code.strip():
        return "the reply held no Python"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"the reply is not valid Python ({e.msg})"
    node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == spec.name), None)
    if node is None:
        return f"the reply does not define {spec.name}"
    if _fs._param_names(node) != spec.params():
        return f"the reply's parameters ({', '.join(_fs._param_names(node))}) are not the signature's"
    if len(code.splitlines()) > MAX_REFERENCE_LINES:
        return "the reply is far longer than the function should be"
    for n in ast.walk(tree):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else ([n.module or ""] if isinstance(n, ast.ImportFrom) else [])
        if any(m.split(".")[0] == package for m in mods if package):
            return "the reply imports the study's own package"
    return ""


def label(spec: _fs.Spec) -> str:
    if spec.kind == _fs.STEP and spec.card:
        return f"step {spec.card['id']} ({spec.card.get('name') or spec.name})"
    return f"equation {spec.equation} ({spec.name})"


FIXED_VALUES_CHARS = 900


def _fixed_values(protocol: dict[str, Any] | None) -> str:
    """The values the plan fixes (its constants, thresholds and numerical settings, and the fixed values of the settings),
    for a reader who would otherwise have to guess them; ``""`` when the plan fixes none. Only these parts: never a metric's
    known value, an oracle's expected value, the acceptance rule or an equation's example, which hold results. An entry is
    shown whole or not at all; the ones left out are counted."""
    p = protocol if isinstance(protocol, dict) else {}
    parts = [(p.get("constants"), "constant"), (p.get("thresholds"), "threshold"),
             (p.get("numerical_settings"), "numerical setting")]
    optimisation = p.get("optimisation")
    parts.append((optimisation.get("fixed") if isinstance(optimisation, dict) else None, "fixed value of the settings"))
    entries = [f"{title} {key} = {json.dumps(v, default=str)}" for group, title in parts if isinstance(group, dict)
               for key, v in group.items()]
    shown, used = [], 0
    for entry in entries:
        if used + len(entry) > FIXED_VALUES_CHARS and shown:
            break
        shown.append(entry)
        used += len(entry) + 2
    if not shown:
        return ""
    more = f" ({len(entries) - len(shown)} more not shown)" if len(shown) < len(entries) else ""
    return "the plan fixes these values (inputs of the study, not results): " + "; ".join(shown) + more


def _spec_block(spec: _fs.Spec, protocol: dict[str, Any] | None) -> str:
    """What the function is, for the writer and the judge: the card or the equation, and the values the plan fixes (never
    an expected result)."""
    block = _spec_block_of(spec, protocol)
    fixed = _fixed_values(protocol)
    return f"{block}\n{fixed}" if fixed else block


def _spec_block_of(spec: _fs.Spec, protocol: dict[str, Any] | None) -> str:
    if spec.kind == _fs.STEP and spec.card:
        c = spec.card
        lines = [f"{c['id']} (a step of the method): {c.get('name') or ''}".rstrip(), f"what it does: {c.get('does') or '(not stated)'}"]
        if c.get("inputs"):
            lines.append("inputs: " + "; ".join(f"{k} ({v})" if v else k for k, v in c["inputs"].items()))
        if c.get("output"):
            lines.append(f"returns: {c['output']}")
        for u in c.get("uses") or []:
            e = next((e for e in _eqt.eligible(protocol) if _eqt._text(e["id"]) == _eqt._text(u)), None)
            if e:
                lines.append(f"uses equation {u}: {_eqt._text(e.get('formula'))}")
        if c.get("source"):
            lines.append(f"source: {c['source']}")
        if c.get("relations"):
            lines.append("properties its result must have: " + "; ".join(c["relations"]))
        return "\n".join(lines)
    e = next((e for e in _eqt.eligible(protocol) if _eqt._text(e["id"]) == spec.equation), {"id": spec.equation, "formula": ""})
    lines = [f"{spec.equation}: {_eqt._text(e.get('formula'))}"]
    for key in ("units", "unit", "variables", "symbols", "source", "derivation"):
        v = e.get(key)
        if v:
            lines.append(f"{key}: " + (json.dumps(v, default=str)[:400] if isinstance(v, (dict, list)) else _eqt._text(v)[:400]))
    lines.append(f"purpose: {spec.purpose}")
    return "\n".join(lines)


def _code_lines(source: str) -> list[str]:
    """The lines of a function that compute: its body without the docstring and the comment lines. The signature is not
    among them, however many lines it takes: the second writer is given it, and the call must match it."""
    try:
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef))
    except (SyntaxError, ValueError, StopIteration):
        return [ln.strip() for ln in source.splitlines()]
    body = node.body[1:] if ast.get_docstring(node, clean=False) is not None else node.body
    if not body:
        return []
    first = min([body[0], *getattr(body[0], "decorator_list", [])], key=lambda n: n.lineno)
    lines = source.split("\n")[first.lineno - 1:node.end_lineno]
    if first is body[0]:  # it may stand on the line of ``def``, whose signature is not code
        lines[0] = lines[0].encode("utf-8")[first.col_offset:].decode("utf-8")
    return [ln for ln in (x.strip() for x in lines) if not ln.startswith("#")]


def write_prompt(spec: _fs.Spec, *, template: string.Template, protocol: dict[str, Any] | None, specs: list[_fs.Spec],
                 passages: str, example: dict[str, Any] | None, topic_block: str = "", rewrite: str = "",
                 main_source: str = "", return_keys: list[str] | None = None, own_source: str = "") -> str:
    """The request that writes the second version. It holds the description, the signature, the passages, the signatures of
    the functions it calls and the example INPUTS. Raises ``ValueError`` if a line of the main implementation's code
    (:func:`_code_lines`) ended up in it.
    ``own_source``: the second writer's own earlier version, which a rewrite shows it; a line of it that the main
    implementation happens to share (two writers of one description both wrote ``n = int(round(T / dt))``) tells the
    writer nothing it did not write itself, so it is not counted."""
    by_name = {s.name: s for s in specs}
    related = "\n".join(f"- {by_name[d].signature.strip()}" for d in spec.depends_on if d in by_name) or "(none)"
    literature = ("# What the literature says (passages from the source the plan cites)\n\n" + passages.strip() + "\n") if passages.strip() else ""
    given = ", ".join(f"{k} = {short(v)}" for k, v in (example or {}).items())
    example_block = f"# Inputs it will be called with\n\nFI will call the function with, among others: {given}.\n" if given else ""
    rewrite_block = (f"# A first attempt was judged wrong\n\n{rewrite}\n") if rewrite else ""
    return_block = ("# What it must return\n\nWhen it returns a dict: across the inputs FI ran, the first version's dict results carried these keys: "
                    + ", ".join(return_keys) + ". A key may appear only for some inputs; for the same input return the same keys "
                    "under exactly these names.\n") if return_keys else ""
    prompt = template.substitute(topic_block=topic_block or "(the topic is not available)", step_block=_spec_block(spec, protocol),
                                 return_block=return_block,
                                 signature=spec.signature.strip(), related_block=related, literature_block=literature,
                                 example_block=example_block, rewrite_block=rewrite_block)
    own = {ln.strip() for ln in own_source.splitlines()} | set(_code_lines(own_source))
    for line in _code_lines(main_source):
        if len(line) >= 30 and line not in own and line in prompt:
            raise ValueError("a line of the main implementation is in the second writer's request")
    return prompt


def _parse_json(text: str) -> dict[str, Any] | None:
    """The first balanced ``{...}`` of a reply that parses as an object."""
    text = text or ""
    for start in [m.start() for m in re.finditer(r"\{", text)]:
        depth = 0
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                except ValueError:
                    break
                if isinstance(obj, dict):
                    return obj
                break
    return None


def parse_verdict(reply: str, callers: str = "") -> tuple[str, str]:
    """``(verdict, reason)``; anything unreadable is ``card_ambiguous``, and so is a ``done_by_caller`` that names
    no line of ``callers``, the calling code the judge was shown (:func:`callers_text`, :func:`numbered`)."""
    obj = _parse_json(reply) or {}
    verdict = _text(obj.get("verdict"), 40).lower().replace("-", "_").replace(" ", "_")
    if verdict == DONE_BY_CALLER and not _line_of(callers, obj.get("line")):
        return AMBIGUOUS, _text("the judge says the study's code does a part of it where it calls the function, but "
                                f"names no line of it: {_text(obj.get('reason'), 300)}", 400)
    if verdict == DONE_BY_CALLER and NOT_SHOWN in callers:
        return AMBIGUOUS, _text("the judge says the study's code does a part of it where it calls the function, but not every "
                                f"place that uses it was shown: {_text(obj.get('reason'), 300)}", 400)
    if verdict not in (MAIN_WRONG, REFERENCE_WRONG, AMBIGUOUS, DONE_BY_CALLER):
        return AMBIGUOUS, _text(obj.get("reason"), 300) or "the judge's reply could not be read"
    return verdict, _text(obj.get("reason"), 300)


#: How much of the calling code the judge is shown: lines before and after each call (within the calling function), values
#: from the top of its file, calls and characters in all.
CALLER_BEFORE, CALLER_AFTER, CALLER_VALUES, CALLERS_MAX, CALLERS_CHARS = 8, 15, 12, 8, 8000


NOT_SHOWN = "more place(s) that use it are not shown"


def callers_text(quest_root: Path | str, name: str) -> str:
    """The lines of the study's own code around each use of ``name``, outside the function itself: where a part of its
    description that the function leaves out may be done. A use is the name or the name it was imported under, called or
    passed on; each is shown with the lines around it inside the function that holds it and the values those take from the top of the file. Tests are left out. The places not
    shown for room are counted. ``""`` when there is none."""
    code = Path(quest_root) / "code"
    shown: list[str] = []
    used = left = 0
    for path in sorted(code.rglob("*.py")):
        rel = path.relative_to(code)
        if path.name.startswith("test_") or any(p in ("tests", "__pycache__") or p.startswith(".") for p in rel.parts[:-1]):
            continue
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
        except (OSError, SyntaxError, ValueError):
            continue
        names = {name} | {a.asname for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                          for a in n.names if a.name == name and a.asname}
        functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
        own = {i for f in functions if f.name == name for i in range(f.lineno, (f.end_lineno or f.lineno) + 1)}
        uses = sorted({n.lineno for n in ast.walk(tree)
                       if (isinstance(n, ast.Name) and n.id in names) or (isinstance(n, ast.Attribute) and n.attr == name)} - own)
        lines = text.split("\n")
        spans: list[list[int]] = []
        for at in uses:
            holds = [f for f in functions if f.lineno <= at <= (f.end_lineno or f.lineno)]
            inner = max(holds, key=lambda f: f.lineno) if holds else None
            first, last = (inner.lineno, inner.end_lineno or at) if inner else (1, len(lines))
            a, b = max(first, at - CALLER_BEFORE), min(last, at + CALLER_AFTER)
            if spans and a <= spans[-1][1] + 1:
                spans[-1][1] = max(b, spans[-1][1])
            else:
                spans.append([a, b])
        for a, b in spans:
            # the values the shown lines take from the top of the file (a limit written as a name says nothing by itself)
            read = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and a <= n.lineno <= b}
            tops = [n for n in tree.body if isinstance(n, ast.Assign) and n.lineno == n.end_lineno and not a <= n.lineno <= b
                    and any(isinstance(t, ast.Name) and t.id in read for t in n.targets) and len(lines[n.lineno - 1]) <= 200]
            block = "\n".join([f"# {rel.as_posix()}, lines {a} to {b}", *(lines[n.lineno - 1] for n in tops[:CALLER_VALUES]),
                               *lines[a - 1:b]])
            if len(shown) >= CALLERS_MAX or used + len(block) > CALLERS_CHARS:
                left += 1
                continue
            shown.append(block)
            used += len(block)
    if left:
        shown.append(f"# ({left} {NOT_SHOWN})")
    return "\n\n".join(shown)


def _callers_sha(callers: str) -> str:
    """The calling code the judge was shown, as one fingerprint; where it stands in its file does not count."""
    text = "\n".join(ln for ln in callers.split("\n") if not ln.startswith("# "))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def numbered(callers: str) -> str:
    """The calling code with a number before each line of code: what the judge names a line by (a line quoted in its JSON
    reply broke the reply on the quotation marks in it)."""
    return "\n".join(f"[{i}] {ln}" if ln.strip() and not ln.lstrip().startswith("#") else ln
                     for i, ln in enumerate(callers.split("\n"), 1))


def _line_of(callers: str, number: Any) -> str:
    """The line of code the judge's ``number`` names in :func:`numbered`; ``""`` when there is none."""
    text = _text(number, 20).strip("[] ")
    lines = callers.split("\n")
    if not text.isdigit() or not 1 <= int(text) <= len(lines):
        return ""
    line = lines[int(text) - 1].strip()
    return "" if line.startswith("#") else line


def cases_text(cases: list[dict[str, Any]]) -> str:
    return "\n".join("- given the inputs " + ", ".join(f"{k} = {short(v)}" for k, v in c["inputs"].items())
                     + f": version 1 returned {c['main']}; version 2 returned {c['other']}" for c in cases)


def repair_problem(reason: str, cases: list[dict[str, Any]]) -> str:
    """The problem text given to the repair of the main function. It says another, separately written version returned other
    values; it never calls those values expected or correct."""
    return ("A second version of this function, written separately from the same description, returned different results "
            "on these inputs (neither is known to be right):\n" + cases_text(cases)
            + (f"\nA reader of the description says: {reason}" if reason else "")
            + "\nRead the description again and find out from it which result is right; if this function is wrong, correct it, "
              "and do not write any of these numbers into it.")


def limitation_unresolved(spec: _fs.Spec, cases: list[dict[str, Any]]) -> str:
    seen = "; ".join(
        "given the inputs " + ", ".join(f"{k} = {short(v, 30)}" for k, v in c["inputs"].items())
        + f", version 1 returned {c.get('main')} and version 2 returned {c.get('other')}" for c in cases[:2])
    return (f"Two independently written versions of {label(spec)} gave different results"
            + (f" ({seen})" if seen else "") + "; the number depends on which is right.")


def limitation_found_wrong(spec: _fs.Spec, reason: str, cases: list[dict[str, Any]]) -> str:
    """The sentence for a function one model's reading found wrong and nobody was left to repair."""
    return (limitation_unresolved(spec, cases) + " A model that read the description with both versions says the study's own "
            "version is the wrong one" + (f": {reason.rstrip('.')}." if reason else ".")
            + " It was not corrected, and no test of FI's shows it.")


def limitation_unconfirmed(spec: _fs.Spec, why: str) -> str:
    return f"A second, independently written version of {label(spec)} could not be compared with the first ({why})."


def limitation_example_kept(spec: _fs.Spec, eid: str, confirmed: bool) -> str:
    """The sentence for a function kept because FI's equation test holds it to the plan's worked example and the second
    version misses that example, also when written again (:func:`held_by_example`)."""
    return (("" if confirmed else f"The plan's worked example for equation {eid} was not confirmed against the source. ")
            + f"A second version of equation {eid} (`{spec.name}`) written from the plan's description gives different "
            f"results. FI tested the study's version against the plan's worked example for {eid} and it reproduces it; the "
            "second version does not, also when written again, so the study's version is kept.")


def example_rewrite_note(eid: str) -> str:
    """FI's reason for writing the second version again when it misses the worked example the first version meets. It
    names no expected number: the writer already has the example's inputs."""
    return (f"FI tests this function against the plan's worked example for {eid} (the inputs above); the study's version "
            f"reproduces it and yours does not. The function returns {eid}'s output as the formula states, not a quantity "
            "derived from it. Write it again from the equation.")


def example_row(row: dict[str, Any]) -> dict[str, Any]:
    """What both versions returned for the first input (the worked example's), as the comparison wrote it; a value too
    large to keep (an array) is kept as ``{"r": "large"}``, which is no number."""
    out: dict[str, Any] = {}
    for key in ("main", "ref", "main_err", "ref_err"):
        if key in row:
            value = row[key]
            out[key] = value if len(json.dumps(value, default=str)) <= 200 else {"r": "large"}
    return out


def held_by_example(spec: _fs.Spec, entry: dict[str, Any], protocol: dict[str, Any] | None, equations: dict[str, Any],
                    package: str, captured: dict[str, list[dict[str, Any]]] | None = None) -> str:
    """The equation's id when FI's own records refute a finding that the first version is wrong, else ``""``. All must
    hold: (1) the last record of FI's equation test (``equations``, ``.fi/equation_tests.json``) shows the equation tested
    with this very function and passing (tested, not failed, not held unconfirmed); (2) the comparison's first input is exactly
    the worked example's inputs; (3) at that input both versions returned a finite real number, and FI's own judge of the
    equation test (:func:`core.equation_measure.judge`, the same expected value and tolerance) finds the first ``ok`` and
    the second a mismatch; (4) no known-answer check the two versions were run on favours the second
    (``known_value_checks``). A step, a result that is not one number, a second version that raised there, or a record
    that does not name this function: ``""``."""
    if spec.kind != _fs.EQUATION or not isinstance(equations, dict):
        return ""
    eid = spec.equation
    failed = {_eqt._text(f.get("id")) for f in equations.get("failed") or [] if isinstance(f, dict)}
    held = equations.get(_eqt.UNCONFIRMED_KEY) if isinstance(equations.get(_eqt.UNCONFIRMED_KEY), dict) else {}
    where = (equations.get("located") or {}).get(eid) if isinstance(equations.get("located"), dict) else None
    if (eid not in {_eqt._text(x) for x in equations.get("tested") or []} or eid in failed or eid in held
            or not isinstance(where, dict) or where.get("function") != spec.name
            or where.get("module") != f"{package}.model"):
        return ""
    row = next((r for r in _eqt.example_rows(protocol) if r["id"] == eid and r["state"] == "ok"), None)
    if row is None or row.get("random") or isinstance(row.get("expected"), dict):
        return ""
    if example_inputs(spec, protocol, captured) != row.get("inputs"):
        return ""
    at = entry.get("at_example")
    if not isinstance(at, dict) or "main_err" in at or "ref_err" in at or "main" not in at or "ref" not in at:
        return ""
    first, second = decode(at["main"]), decode(at["ref"])
    if not all(_is_num(v) and math.isfinite(float(v)) for v in (first, second)):
        return ""
    case = _eqt.cases([row], {eid: {"module": f"{package}.model", "function": spec.name}})[0]
    if (_em.judge(case, {"status": "measured", "value": float(first)})[0] != "ok"
            or _em.judge(case, {"status": "measured", "value": float(second)})[0] != "mismatch"):
        return ""
    checks = entry.get("known_value_checks") or []
    if any(isinstance(c, dict) and c.get("second_meets") and not c.get("first_meets") for c in checks):
        return ""
    return eid


# --- the record -----------------------------------------------------------------------------------------------------------


def load(quest_root: Path | str) -> dict[str, Any]:
    try:
        data = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save(quest_root: Path | str, record: dict[str, Any]) -> None:
    path = Path(quest_root) / RECORD
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def limitations(record: dict[str, Any]) -> list[str]:
    """The plain sentences for QUALITY.md and the paper's limitations: every ``unresolved`` or ``unconfirmed`` function's."""
    return [str(e["limitation"]) for e in (record.get("functions") or {}).values()
            if isinstance(e, dict) and e.get("status") in (UNRESOLVED, UNCONFIRMED) and e.get("limitation")]


def counts(record: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in (record.get("functions") or {}).values():
        if isinstance(e, dict):
            out[str(e.get("status"))] = out.get(str(e.get("status")), 0) + 1
    return out


def _sha(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def agree_now(quest_root: Path | str) -> list[str]:
    """The functions of the package's model module that agree with their second version on the module as it is now: the
    record says ``agree``, the agreement was reached on these bytes, and the function is still defined there. An
    agreement on code changed since (a pass cut short before it compared the function again), a record of an older FI
    that keeps no fingerprint, and a function since removed count for nothing."""
    record = load(quest_root)
    package = record.get("package")
    if not isinstance(package, str) or not package or "/" in package or "\\" in package or package.startswith("."):
        return []
    model = Path(quest_root) / "code" / package / "model.py"
    now = _sha(model)
    if not now:
        return []
    return sorted(str(name) for name, e in (record.get("functions") or {}).items()
                  if isinstance(e, dict) and e.get("status") == AGREE and e.get("code_sha") == now
                  and _function_source(model, str(name)))


def _function_source(model_path: Path, name: str) -> str:
    try:
        text = model_path.read_text(encoding="utf-8")
        tree = ast.parse(text)
    except (OSError, SyntaxError, ValueError):
        return ""
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return ast.get_source_segment(text, n) or ""
    return ""


# --- the step ---------------------------------------------------------------------------------------------------------------


class SecondImpl:
    """Runs the second-version check over the key functions. Nothing here knows about the engine."""

    def __init__(self, *, quest_root: Path | str, package: str, specs: list[_fs.Spec], protocol: dict[str, Any] | None,
                 prompts: dict[str, string.Template], chat: ChatFn, run: RunFn, repair_main: RepairFn, still_passes: PassesFn,
                 passages: dict[str, str] | None = None, family_of: FamilyFn | None = None, topic_block: str = "",
                 cap: int = MAX_KEY, log: Any = None,
                 verify_package: Callable[[], Awaitable[str]] | None = None,
                 captured: dict[str, list[dict[str, Any]]] | None = None, repair_by_writer: bool = False,
                 writer_can_repair: Callable[[str], bool] | None = None,
                 more_time_s: float = 0.0, time_budget_s: float | None = None) -> None:
        self.root, self.package, self.specs, self.protocol = Path(quest_root), package, list(specs), protocol
        #: The code's own writer (a coding agent) repairs a function the judge finds wrong: ``repair_main`` hands the
        #: finding over and does not return (it raises), FI writes nothing and sends no request of its own for it.
        self.repair_by_writer = bool(repair_by_writer)
        #: ``writer_can_repair(function)``: the writer still has a round in which to repair it. Without one the finding is
        #: written down, not handed over.
        self.writer_can_repair: Callable[[str], bool] = writer_can_repair or (lambda _name: True)
        # The time the study's comparisons may add, together, to compare the inputs a stopped comparison did not reach.
        self.more_time_s = max(0.0, float(more_time_s or 0.0))
        #: The time the whole pass may use when the study has a deadline (a quarter of what the study has left when the pass
        #: starts); ``None`` with no deadline, and then nothing here changes. Kept on the instance, never saved: its clock
        #: (monotonic) starts when :meth:`run_all` does.
        self.time_budget_s = None if time_budget_s is None else max(0.0, float(time_budget_s))
        self._budget_end: float | None = None
        self.prompts, self.chat, self.run = prompts, chat, run
        self.repair_main, self.still_passes = repair_main, still_passes
        #: ``verify_package()``: the model's other tests, run once on the package a repair left; ``""`` when none fails, else
        #: what fails (the repair is then undone).
        self.verify_package = verify_package
        self.passages = {str(k): str(v) for k, v in (passages or {}).items() if str(v).strip()}
        self.family_of, self.topic_block = family_of, topic_block
        self.cap, self.max_calls = int(cap), max_calls_for(cap)
        self.log = log or logging.getLogger(__name__)
        self.model_path = self.root / "code" / package / "model.py"
        self.record: dict[str, Any] = {}
        #: What each function was called with when FI ran the simulation once (:func:`capture_inputs`).
        self.captured = {str(k): list(v) for k, v in (captured or {}).items() if isinstance(v, list)}

    # -- bookkeeping --

    def _save(self) -> None:
        save(self.root, self.record)

    def _funcs(self) -> dict[str, Any]:
        return self.record.setdefault("functions", {})

    def _spend(self, entry: dict[str, Any], kind: str) -> bool:
        """Count one request BEFORE it is sent, and say which one is in flight. ``False`` when the limit is reached."""
        if int(self.record.get("calls") or 0) >= self.max_calls:
            return False
        self.record["calls"] = int(self.record.get("calls") or 0) + 1
        entry["pending"] = {"kind": kind, "round": int(entry.get("rounds") or 0)}
        self._save()
        return True

    def _done_call(self, entry: dict[str, Any]) -> None:
        entry.pop("pending", None)
        self._save()

    def _same_family(self) -> bool | None:
        if self.family_of is None:
            return None
        try:
            a, b = self.family_of(NODE_WRITE), self.family_of("implement")
        except Exception:  # noqa: BLE001 -- identity is a note, never a reason to stop
            return None
        return None if not a or not b else a == b

    def _finish(self, spec: _fs.Spec, entry: dict[str, Any], status: str, why: str = "", cases: list[dict[str, Any]] | None = None,
                recheck: bool = False, limitation: str = "", time_cut: bool = False, kept_by: str = "known_value") -> None:
        if status == UNCONFIRMED and entry.get("disagreements"):
            # A difference found in this code and not settled (no time to compare again, the judge not heard, the
            # second version not rewritten, the check stopped): it stays open and is said, never "not compared".
            status = UNRESOLVED
        entry["status"] = status
        if time_cut:  # it ended for the study's time: a later pass with the time takes it up again (:meth:`run_all`)
            entry["time_cut"] = True
        else:
            entry.pop("time_cut", None)
        # A function kept because the first version meets the source's known value (:meth:`_known_value`), or the plan's
        # worked example that FI's equation test holds it to while the second version misses it (:func:`held_by_example`),
        # says which.
        # One the judge found wrong with no round of its writer left to repair it says that (``found_wrong``).
        for flag in ("known_value", "worked_example", "found_wrong"):
            entry.pop(flag, None)
        if limitation and status == UNRESOLVED:
            entry[kept_by] = True
        entry.pop("pending", None)
        entry.pop("recheck", None)
        if status == AGREE:
            entry["code_sha"] = _sha(self.model_path)  # the module the agreement is about (:func:`agree_now`)
        else:
            entry.pop("code_sha", None)
        if status == UNRESOLVED:
            entry["limitation"] = limitation or limitation_unresolved(spec, cases or entry.get("disagreements") or [])
            entry["why"] = why
            if recheck:
                entry["recheck"] = True
        elif status == UNCONFIRMED:
            entry["limitation"] = limitation_unconfirmed(spec, why)
            entry["why"] = why
            if recheck:
                entry["recheck"] = True
        else:
            entry.pop("limitation", None)
            entry["why"] = why
        shared = entry.get("deps_from_first_version")
        if shared and status in (UNRESOLVED, UNCONFIRMED) and entry.get("limitation"):
            entry["limitation"] += (" The second version called " + ", ".join(shared) + " from the first version, so a fault "
                                    "in that function would not show.")
        self.log.info("[second_impl] %s: %s%s", label(spec), status, f" ({why})" if why else "")
        self._save()

    def _budget_left(self) -> float | None:
        """What is left of the pass's time budget (:attr:`time_budget_s`), in seconds; ``None`` when the study has no
        deadline."""
        if self.time_budget_s is None:
            return None
        if self._budget_end is None:
            self._budget_end = time.monotonic() + self.time_budget_s
        return max(0.0, self._budget_end - time.monotonic())

    async def _in_time(self, stage: str, fn: Callable[..., Awaitable[Any]], *args: Any) -> Any:
        """``await fn(*args)``, a model call (or a repair that makes one), given what is left of the pass's time budget:
        passed as ``deadline_s`` when ``fn`` takes it, else the call is cut at it. A cut raises
        :class:`core.provider.CallOutOfTime` with ``stage`` (``write``, ``judge`` or ``repair``), which :meth:`run_all`
        ends as a time cut. No budget: the call is made as before."""
        left = self._budget_left()
        if left is None:
            return await fn(*args)
        try:
            try:
                params = inspect.signature(fn).parameters
            except (TypeError, ValueError):
                params = {}
            if "deadline_s" in params:
                return await fn(*args, deadline_s=left)
            return await _within(left, lambda: fn(*args), f"the {stage} request")
        except CallOutOfTime as e:
            e.stage = stage
            raise

    def _time_cut(self, spec: _fs.Spec, entry: dict[str, Any], stage: str) -> None:
        """A request of the pass stopped at the end of its time budget: an unjudged repair is undone, and the function
        ends as :meth:`_out_of_time` ends one (``time_cut``, compared again by a later pass with the time), never agreeing.
        Whatever request was cut (the judge, a repair, a rewrite of the second version), a difference already found stays
        open (unresolved) and is said, never "not compared"."""
        self._restore_unverified_repair(spec, entry)
        entry.pop("adjudication", None)  # a verdict whose repair was cut is about code that is back as it was
        self.log.info("[second_impl] the %s request for %s was stopped: the study's time is kept for its run", stage,
                      label(spec))
        if entry.get("disagreements"):
            what = {"rewrite": "the second version's rewrite was stopped",
                    "repair": "the first version's repair was stopped",
                    "compare": "not compared again in time"}.get(stage, "not judged")
            self._finish(spec, entry, UNRESOLVED, f"the two versions differ; {what}: the study's time was kept for its run",
                         entry["disagreements"], time_cut=True)
            return
        self._finish(spec, entry, UNCONFIRMED, "not compared: the study's time was kept for its run", recheck=False,
                     time_cut=True)

    def _setup_s(self) -> float:
        """How long the study's setup trial took when FI ran it (:func:`capture_inputs`): every comparison of a study that
        has one runs it first. 0 when the comparison runs no study or the time was not recorded."""
        if not (self.root / "code" / "simulate.py").is_file():
            return 0.0
        setup = read_captured(self.root).get("setup")
        try:
            took = float(setup.get("duration_s") or 0.0) if isinstance(setup, dict) else 0.0
        except (TypeError, ValueError):
            return 0.0
        return took if math.isfinite(took) and took > 0 else 0.0

    def _compare_cost_s(self, spec: _fs.Spec, entry: dict[str, Any], *, known: bool = True) -> float:
        """What comparing ``spec`` once costs, from what FI measured: how long its own last comparison took (``compare_s``
        in its entry, kept from this pass or an earlier one; at least that long when a run was stopped at its limit), else
        the study's setup trial (:meth:`_setup_s`), which the comparison runs before the function. While the entry holds a
        difference found in this code, the known-answer runs it led to (``known_value_s``) are added: comparing the same
        two versions again finds it again and makes them again (``known=False`` leaves them out, for what follows a
        verdict). A function with no inputs to be called with runs nothing and costs nothing."""
        def took(key: str) -> float:
            v = entry.get(key)
            return float(v) if isinstance(v, (int, float)) and math.isfinite(v) and v > 0 else 0.0

        own = took("compare_s")
        if not own:
            if self._runs_nothing(spec):
                return 0.0
            own = self._setup_s()
        return own + (took("known_value_s") if known and entry.get("disagreements") else 0.0)

    def _measured(self, entry: dict[str, Any], key: str, began: float) -> None:
        """Keep under ``key`` how long the work begun at ``began`` took. Work stopped at the end of the pass's budget is
        only a lower bound of what it needs, so it never lowers what an earlier measurement kept: repeated cut passes
        cannot make a slow function look cheap."""
        took = round(time.monotonic() - began, 1)
        if self.time_budget_s is not None and self._budget_left() == 0.0:
            prior = entry.get(key)
            if isinstance(prior, (int, float)) and math.isfinite(prior) and prior > took:
                took = float(prior)
        entry[key] = took

    def _runs_nothing(self, spec: _fs.Spec) -> bool:
        """No inputs to call the function with: it ends unconfirmed for that reason with no run (:meth:`_one` asks for no
        second version, and :meth:`_compare` returns before running one already written)."""
        return bool(self._inputs_problem(spec))

    def _no_time_for(self, spec: _fs.Spec, entry: dict[str, Any], *, known: bool = True) -> bool:
        """With a time budget: nothing of it is left (for a function that would run something), or less than comparing
        ``spec`` costs (:meth:`_compare_cost_s`). ``False`` with no budget. Every request and run of the pass is held to
        what is left in any case; this keeps for the study's run the time a function could not finish in."""
        left = self._budget_left()
        if left is None:
            return False
        if left <= 0.0:
            return not self._runs_nothing(spec)
        return left < self._compare_cost_s(spec, entry, known=known)

    def _out_of_time(self, spec: _fs.Spec, entry: dict[str, Any]) -> bool:
        """The study's time is kept for its run: with less of the pass's budget left than comparing the function costs
        (:meth:`_no_time_for`), a function is not compared further. It ends unconfirmed (never agreeing) and says so, or,
        with a difference already found in this code (a second version rewritten and not compared again), unresolved with
        that difference; ``True`` when it was cut. A repair of the first version left unjudged by an earlier pass is undone
        first, as :meth:`_one` would, so a cut never leaves an untested repair in the code. The entry is marked
        ``time_cut``: a later pass with time compares it again."""
        if not self._no_time_for(spec, entry):
            return False
        self._restore_unverified_repair(spec, entry)
        self.log.info("[second_impl] %s is not compared: the study's time is kept for its run", label(spec))
        why = ("the two versions differ; not compared again: the study's time was kept for its run"
               if entry.get("disagreements") else "not compared: the study's time was kept for its run")
        self._finish(spec, entry, UNCONFIRMED, why, recheck=False, time_cut=True)
        return True

    def _orig_path(self, name: str) -> Path:
        return self.root / DIR / f"{name}.orig.py"

    def _restore_unverified_repair(self, spec: _fs.Spec, entry: dict[str, Any]) -> None:
        """A repair of the first version was begun and the run ended before it was judged: the module as it was before the
        repair is put back (the repair was never shown to pass its tests)."""
        if not entry.get("repair_pending"):
            return
        orig = self._orig_path(spec.name)
        try:
            if orig.is_file():
                self.model_path.write_text(orig.read_text(encoding="utf-8"), encoding="utf-8")
                self.log.info("[second_impl] an unfinished repair of %s was undone", spec.name)
                self.record["code_sha"] = _sha(self.model_path)
                orig.unlink()
        except OSError:
            pass
        entry.pop("repair_pending", None)
        self._save()

    # -- the reference version --

    def _ref_path(self, name: str) -> Path:
        return self.root / DIR / f"{name}.py"

    def _spec_passages(self, spec: _fs.Spec) -> str:
        return self.passages.get(spec.equation, "")

    async def _write_reference(self, spec: _fs.Spec, entry: dict[str, Any], *, rewrite: str = "", kind: str = "write",
                               own_source: str = "") -> str:
        """Ask for the second version and save it; ``""`` on success, else why not (nothing is saved)."""
        main_source = _function_source(self.model_path, spec.name)
        try:
            prompt = write_prompt(spec, template=self.prompts["write"], protocol=self.protocol, specs=self.specs,
                                  passages=self._spec_passages(spec), example=example_inputs(spec, self.protocol, self.captured),
                                  topic_block=self.topic_block, rewrite=rewrite, main_source=main_source,
                                  return_keys=self._return_keys(spec), own_source=own_source)
        except ValueError as e:
            return str(e)
        if not self._spend(entry, kind):
            return "the limit on requests for second versions was reached"
        try:
            reply = await self._in_time("rewrite" if kind == "rewrite" else "write", self.chat, NODE_WRITE,
                                        [{"role": "user", "content": prompt}])
        except CallOutOfTime:  # spent; ended for time by run_all
            self._done_call(entry)
            raise
        except Exception as e:  # noqa: BLE001 -- a request that failed is spent; the function is left unconfirmed
            self._done_call(entry)
            return f"the request failed ({type(e).__name__})"
        self._done_call(entry)
        code = _fs.reply_code(reply)
        bad = reference_problem(code, spec, self.package)
        if bad:
            return bad
        path = self._ref_path(spec.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code.rstrip() + "\n", encoding="utf-8")
        return ""

    # -- comparing --

    def _inputs_problem(self, spec: _fs.Spec) -> str:
        """Why the function cannot be called with inputs FI knows (``""`` when it can): checked before a second version is
        asked for, so no request is spent on a function that can only end unconfirmed."""
        base = example_inputs(spec, self.protocol, self.captured)
        if not base:
            record = read_captured(self.root)
            called = [i for i in (record.get("called_at") or {}).get(spec.name) or [] if isinstance(i, int)]
            if called:
                return f"called at {len(called)} settings; FI could not keep its inputs"
            seen = record.get("observed") if isinstance(record.get("observed"), list) else record.get("ran")
            if not seen:  # no record at all, or no setting whose calls were recorded
                return "the plan gives no example inputs to call it with, and FI could not observe the calls of its run of the simulation"
            return "the plan gives no example inputs to call it with, and FI's run of the simulation did not call it"
        if not all(p in base for p in _required(spec.signature)):
            return "the example inputs do not cover the function's parameters"
        return ""

    async def _run_script(self, script: str, named: list[str], setup_s: float) -> tuple[int, str, str]:
        """``python -c script`` through the injected ``run``; ``named`` (files the script reads) follow it on the command
        line, which a run kept apart from the quest copies in. A ``run`` that takes ``extra_s`` is told how long the study's
        setup trial took in FI's own run, which the limit then includes. With a time budget (:attr:`time_budget_s`) a ``run``
        that takes ``limit_s`` is told what is left of it, and holds the run to no more than that."""
        params = inspect.signature(self.run).parameters
        kwargs: dict[str, float] = {}
        if "extra_s" in params:
            kwargs["extra_s"] = setup_s
        left = self._budget_left()
        if left is not None and "limit_s" in params:
            kwargs["limit_s"] = left
        return await self.run(["-c", script, *named], **kwargs)

    async def _compare(self, spec: _fs.Spec, entry: dict[str, Any]) -> dict[str, Any]:
        """One subprocess runs both versions on every input. ``status`` unconfirmed with ``why`` when it cannot be judged."""
        why = self._inputs_problem(spec)
        if why:
            return {"status": UNCONFIRMED, "why": why, "disagreements": [], "retry": False}
        base = example_inputs(spec, self.protocol, self.captured)
        inputs = build_inputs(base, ranges_of(spec, self.protocol), defined=domain_of(spec, self.protocol, base))
        # Every other call FI recorded is an input too: the settings the study really gives the function.
        for call in self.captured.get(spec.name, [])[1:]:
            if len(inputs) < MAX_INPUTS + CAPTURE_CALLS and call not in inputs:
                inputs.append(dict(call))
        (self.root / DIR).mkdir(parents=True, exist_ok=True)
        inputs_path = DIR / f"{spec.name}.inputs.json"
        (self.root / inputs_path).write_text(json.dumps(inputs), encoding="utf-8")
        uses = [d for d in spec.depends_on if d != spec.name]
        # A dependency that has a second version of its own is called through it; the others are the first version's, which
        # makes the evidence weaker (a fault in such a dependency is shared) and is said in the record.
        own = {d: (DIR / f"{d}.py").as_posix() for d in uses if (self.root / DIR / f"{d}.py").is_file()}
        shared = [d for d in uses if d not in own]
        if shared:
            entry["deps_from_first_version"] = shared
        else:
            entry.pop("deps_from_first_version", None)
        study = "code/simulate.py" if (self.root / "code" / "simulate.py").is_file() else ""
        setup = read_captured(self.root).get("setup") if study else None
        setup = setup if isinstance(setup, dict) and setup else None
        # The paths the script reads, named on the command line so a run kept apart from the quest is given them.
        named = [inputs_path.as_posix(), (DIR / f"{spec.name}.py").as_posix(), *[p for p in own.values()]]
        script = compare_script(code_dir="code", module=f"{self.package}.model", name=spec.name,
                                reference=(DIR / f"{spec.name}.py").as_posix(), inputs=inputs_path.as_posix(), uses=uses,
                                own=own, study=study, setup=setup)
        out = None
        err = text = ""
        for _try in range(2):  # a harness that printed nothing is run once more: it says nothing about the function
            try:
                rc, text, err = await self._run_script(script, named, self._setup_s() if setup else 0.0)
            except Exception as e:  # noqa: BLE001
                rc, text, err = -1, "", repr(e)
            out = parse_output(text)
            if out is not None or err.rstrip().endswith(TIMED_OUT):
                break  # a run that ran out of time is not run again: the retry is for a harness that printed nothing
        planned = len(inputs)
        if out is None and err.rstrip().endswith(TIMED_OUT):
            # Stopped at its time limit: the inputs it compared before then are judged (a slow function is not left
            # without a verdict because all its inputs together did not fit), and the record says how many of how many.
            partial = parse_rows(text)
            if partial is not None and len(partial["rows"]) < planned:
                partial = await self._compare_the_rest(spec, entry, partial, planned, named, uses, own, study, setup,
                                                       inputs_path)
            out = partial
            inputs = inputs[:len(partial["rows"])] if partial is not None else []
        entry["inputs_tried"] = len(inputs)
        if len(inputs) < planned:
            entry["inputs_planned"] = planned
        else:
            entry.pop("inputs_planned", None)
        if out is None and setup and err.rstrip().endswith(TIMED_OUT):
            return {"status": UNCONFIRMED, "why": "the comparison did not finish in time, with the study's setup trial in it",
                    "disagreements": [], "retry": True}
        if out is None:
            return {"status": UNCONFIRMED, "why": f"the comparison could not be run here ({_text(err, 120) or 'no output'})",
                    "disagreements": [], "retry": True}
        if "main_import_error" in out:
            return {"status": UNCONFIRMED, "why": "the first version could not be imported", "disagreements": [], "retry": True}
        if "study_load_error" in out:
            return {"status": UNCONFIRMED, "why": "the study's own code could not be loaded for the comparison", "disagreements": [], "retry": False}
        if "ref_import_error" in out:
            return {"status": UNCONFIRMED, "why": "the second version could not be loaded", "disagreements": [], "retry": False}
        rows = out.get("rows") if isinstance(out.get("rows"), list) else []
        if len(rows) != len(inputs):
            return {"status": UNCONFIRMED, "why": "the comparison returned fewer results than inputs", "disagreements": [], "retry": True}
        state = str(out.get("setup") or "none") if setup else "none"
        tol = tolerance_for(spec, self.protocol)
        verdict = judge_rows(rows, inputs, tol.rel, setup=state, abs_tol=tol.abs)
        if rows:  # the first input is the example's (:func:`build_inputs`): its values as both versions returned them
            verdict["at_example"] = example_row(rows[0])
        own = [base, *self.captured.get(spec.name, [])]  # the plan's example and the calls the study made
        verdict["only_at_made_inputs"] = bool(verdict["disagreements"]) and not any(
            d["inputs"] in own for d in verdict["disagreements"]) and any(
            case in own and not r.get("main_err") and not r.get("ref_err") for case, r in zip(inputs, rows))
        verdict["setup"] = state
        verdict["tolerance"] = tol.basis
        if verdict["status"] == UNCONFIRMED:
            verdict.update(why=verdict.get("why") or "the comparison could not run: both versions raised on every input", retry=False)
        elif verdict["status"] == AGREE and len(inputs) < planned:
            verdict.update(status=UNCONFIRMED, retry=True,
                           why=f"the two versions agree on the {len(inputs)} of {planned} inputs compared before the time "
                               "ran out; the rest were not compared")
        return verdict

    async def _compare_the_rest(self, spec: _fs.Spec, entry: dict[str, Any], partial: dict[str, Any], planned: int,
                                named: list[str], uses: list[str], own: dict[str, str], study: str,
                                setup: dict[str, Any] | None, inputs_path: Path) -> dict[str, Any]:
        """A comparison stopped at its time limit after ``partial``'s rows: the inputs left are compared once more, with
        a limit from how long the slowest finished input took (:data:`RETRY_MARGIN` times over, for each input left, plus
        the setup trial), when that fits the time the study's comparisons may still add (:attr:`more_time_s`). The rows
        of both runs, in order; ``partial`` as it was when it does not fit or the speed is not known."""
        done = len(partial["rows"])
        slowest = slowest_row_s(partial.get("t") or [])
        setup_s = self._setup_s() if setup else 0.0  # read as the estimate and the first run read it
        if slowest is None:
            return partial
        need = setup_s + slowest * (planned - done) * RETRY_MARGIN
        need = max(1.0, need)
        # The run's real limit is the comparison's base limit plus ``need``: both must fit what is left, so the study's
        # comparisons never add more than they are given.
        left = self._budget_left()
        if need + COMPARE_BASE_S > (self.more_time_s if left is None else min(self.more_time_s, left)):
            entry["more_time_needed_s"] = round(need, 1)
            return partial
        script = compare_script(code_dir="code", module=f"{self.package}.model", name=spec.name,
                                reference=(DIR / f"{spec.name}.py").as_posix(), inputs=inputs_path.as_posix(), uses=uses,
                                own=own, study=study, setup=setup, start=done)
        began = time.monotonic()
        try:
            _rc, text, err = await self._run_script(script, named, need)
        except Exception as e:  # noqa: BLE001
            _rc, text, err = -1, "", repr(e)
        # What the run really took is what it costs the study (its limit also has the comparison's base time in it).
        took = time.monotonic() - began
        self.more_time_s = max(0.0, self.more_time_s - took)
        self.record["more_time_spent_s"] = float(self.record.get("more_time_spent_s") or 0.0) + took
        self._save()  # kept at once: a quest resumed after this does not get the time again
        entry["more_time_s"] = round(took, 1)
        # Only rows that continue the first run's, by their index, finished or stopped alike; and only from a run whose
        # study was set up as the first run's was (the rest are compared in a fresh process after the same setup trial).
        got = parse_rows(text, start=done)
        if got is None or str(got.get("setup")) != str(partial.get("setup")):
            return partial
        entry["inputs_in_a_second_run"] = len(got["rows"])
        return {"rows": [*partial["rows"], *got["rows"]][:planned], "setup": partial.get("setup"), "t": []}

    def _return_keys(self, spec: _fs.Spec) -> list[str] | None:
        """Every key of the first version's dict results in the calls FI recorded when it ran the simulation; ``None`` when
        FI has no record."""
        every = (read_captured(self.root).get("returned") or {}).get(spec.name)
        return [str(k) for k in every] if isinstance(every, list) and every else None

    # -- one function --

    async def _one(self, spec: _fs.Spec, entry: dict[str, Any]) -> None:
        entry["same_family"] = self._same_family()
        self._restore_unverified_repair(spec, entry)
        if entry.get("pending"):  # a request was sent and its answer was not saved: it is not sent again
            kind = entry["pending"].get("kind")
            self._finish(spec, entry, UNCONFIRMED, f"a request ({kind}) was sent but its answer was not saved; it is not asked again")
            return
        if not self._ref_path(spec.name).is_file():
            no_inputs = self._inputs_problem(spec)
            if no_inputs:
                self._finish(spec, entry, UNCONFIRMED, no_inputs)
                return
            why = await self._write_reference(spec, entry)
            if why:
                self._finish(spec, entry, UNCONFIRMED, f"the second version could not be written: {why}")
                return
        while True:
            adj = entry.get("adjudication")
            if isinstance(adj, dict) and not adj.get("acted"):
                outcome = await self._act(spec, entry, adj)
                adj["acted"] = True
                self._save()
                if outcome:
                    limitation = outcome[2] if len(outcome) > 2 else ""
                    self._finish(spec, entry, outcome[0], outcome[1], entry.get("disagreements"), limitation=limitation,
                                 kept_by=outcome[3] if len(outcome) > 3 else "worked_example" if limitation else "known_value")
                    return
                continue
            if self._out_of_time(spec, entry):
                return
            began = time.monotonic()
            res = await self._compare(spec, entry)
            if res.get("at_example") is not None:  # read by :func:`held_by_example`, only from this comparison
                entry["at_example"] = res["at_example"]
            else:
                entry.pop("at_example", None)
            # What comparing this function took, kept with its entry: what a later start of it is weighed against on a
            # deadline (:meth:`_compare_cost_s`); at least this long when a run was stopped at its limit.
            self._measured(entry, "compare_s", began)
            if res["status"] == AGREE and self.time_budget_s is not None and self._budget_left() == 0.0:
                # The comparison ended after the pass's time: it is never taken as an agreement; a later pass with the
                # time compares again (run_all ends it as a time cut). A difference it found is a difference still.
                raise CallOutOfTime("the comparison ended after the second versions' time", stage="compare")
            entry["disagreements"] = res["disagreements"][:3]
            entry["only_at_made_inputs"] = bool(res.get("only_at_made_inputs"))
            entry["compared"] = res.get("compared", 0)
            entry["excluded"] = res.get("excluded", 0)
            if res.get("setup"):  # whatever the verdict: what the versions were compared on
                entry["setup"] = res["setup"]
                if res["setup"] == "failed":
                    entry["setup_note"] = ("the study's setup trial did not run to the end, so the versions were compared on "
                                           "a study that had not been set up as a trial sets it up")
                else:
                    entry.pop("setup_note", None)
            if res.get("shape_notes"):
                entry["shape_note"] = "; ".join(res["shape_notes"])
            else:
                entry.pop("shape_note", None)
            if res["status"] == AGREE:
                self._finish(spec, entry, AGREE, f"{res.get('compared', 0)} input(s) compared"
                             + ("; without the part the study's code does where it calls the function (read there, not "
                                f"compared): {entry['done_by_caller']['part']}" if entry.get("done_by_caller") else "")
                             + (f"; {entry['shape_note']}" if entry.get("shape_note") else "")
                             + (f"; {entry['setup_note']}" if entry.get("setup_note") else ""))
                return
            if res["status"] == UNCONFIRMED:
                # A run stopped at its limit with the pass's time spent: a time cut, compared again by a later pass with
                # the time, whatever the reference file. A comparison that ran nothing (no inputs) ends for its reason.
                cut = bool(res.get("retry")) and self.time_budget_s is not None and self._budget_left() == 0.0
                self._finish(spec, entry, UNCONFIRMED, res.get("why", ""), recheck=bool(res.get("retry")) or cut,
                             time_cut=cut)
                return
            if int(entry.get("rounds") or 0) >= MAX_ROUNDS:
                self._finish(spec, entry, UNRESOLVED, "still different after the rounds allowed", entry["disagreements"])
                return
            began = time.monotonic()
            kept = await self._known_value(spec, entry)
            # The known-answer runs made because the versions differ: a later comparison of the same two versions
            # differs again and makes them again (:meth:`_compare_cost_s`).
            self._measured(entry, "known_value_s", began)
            if kept:  # cut by the study's own time: kept for now, compared again by a pass with the time (run_all)
                self._finish(spec, entry, UNRESOLVED, kept["why"], entry["disagreements"], limitation=kept["limitation"],
                             time_cut=bool(kept.get("time_cut")))
                return
            if self._no_time_for(spec, entry, known=False):
                # The two versions differ and no time is left to judge which is right and compare again what the verdict
                # changes (a repaired or rewritten version that is right agrees): the difference stays open and is said.
                self._finish(spec, entry, UNRESOLVED, "the two versions differ; not judged: the study's time was kept for its run",
                             entry["disagreements"], time_cut=True)
                return
            entry["rounds"] = int(entry.get("rounds") or 0) + 1
            verdict = await self._adjudicate(spec, entry)
            if verdict is None:
                self._finish(spec, entry, UNCONFIRMED, "the judge could not be asked")
                return
            self._save()

    def _known_checks(self) -> list[tuple[str, dict[str, Any], str, float, float]]:
        """The plan's known-answer checks that can be read on one run: ``(name, case, measure, expected, limit)`` of each
        oracle that names a run FI makes itself, has a numeric expected value and tolerance, is not itself a second
        implementation, and whose measure is not a mean or spread over trials. One for each setting of a check at several."""
        from . import oracle_check as _oc

        out: list[tuple[str, dict[str, Any], str, float, float]] = []
        for oracle in _oc.declared(self.protocol):
            if _oc.kind_of(oracle) == "second_implementation":
                continue
            own = _oc.case_of(oracle)
            expected, limit, _mode = _oc.limit_of(oracle)
            if (own is None or expected is None or limit is None or _forms.across_calls(own[1])
                    or _forms.unreadable_measure(oracle)):
                continue
            out += [(str(oracle["name"]).strip(), case, own[1], expected, limit) for case in _oc.settings_of(oracle, self.protocol)]
        return out

    async def _known_value(self, spec: _fs.Spec, entry: dict[str, Any]) -> dict[str, str] | None:
        """Before the judge is asked about a function whose versions differ: FI makes the fact itself. It runs the plan's
        known-answer checks once with the first version and once with the second swapped in for the function (the same trial
        with the same seed for both: the first trial that has a value of what the check reads), and a check
        whose number differs between the two covers the function. When a covering check is met by the first version and
        missed by the second, and none is met by the second and missed by the first, the disagreement does not count
        against the first version: ``{"why", "limitation"}`` (nothing is repaired, the judge is not asked). When the time
        given to these runs (:data:`KNOWN_VALUE_BUDGET_S`) runs out part way, the checks compared before then decide by
        the same rule, and the limitation says how many were not compared (``known_value_left_out``), and so does the
        paper (:func:`core.paper_facts.required_items`): a check left out could have gone the second version's way. When
        the study's own time (not this cap) ended them, ``time_cut`` is returned too: the first version is kept for now and
        a later pass with the time compares the rest. ``None`` in every other case (no covering check, both meet or both
        miss it, a run that could not be made while time was left, a second version that fails, the time spent before any
        check decided), and the judge is asked. Never a stop. The checks compared are kept in ``known_value_checks`` on
        every way out, so a later reader sees a check that went the second version's way; a run cut at the end of the time
        (``known_value_cut``: the check and whose version) and the checks the first version gave no number for
        (``known_value_first_none``) are kept too, and the limitation says them when they are the study's version's."""
        for key in ("known_value_checks", "known_value_cut", "known_value_first_none", "known_value_left_out"):
            entry.pop(key, None)  # what an earlier comparison found is about other versions
        try:
            return await self._known_value_runs(spec, entry)
        except Exception as e:  # noqa: BLE001 -- an aid to the judge; its failure leaves the judge to decide
            self.log.info("[second_impl] the known-answer checks of %s's two versions could not be made: %r", spec.name, e)
            return None

    async def _known_value_runs(self, spec: _fs.Spec, entry: dict[str, Any]) -> dict[str, str] | None:

        from . import in_run as _in_run
        from . import mc_error as _mc
        from . import trial_checks as _checks
        from . import trial_runner as _trials
        from .optimise import complete_case

        study, ref = self.root / "code" / "simulate.py", self._ref_path(spec.name)
        if not isinstance(self.protocol, dict) or not study.is_file() or not ref.is_file():
            return None
        checks = self._known_checks()
        if not checks:
            return None
        deterministic = "run_trial" not in _trials.entries(study)
        thresholds = self.protocol.get("thresholds") if isinstance(self.protocol.get("thresholds"), dict) else None
        inside = _in_run.of_study(self.protocol)
        uses = [d for d in spec.depends_on if d != spec.name]
        own = {d: (DIR / f"{d}.py").as_posix() for d in uses if (self.root / DIR / f"{d}.py").is_file()}
        replace = {"name": spec.name, "path": (DIR / f"{spec.name}.py").as_posix(), "uses": uses, "own": own}
        also = [replace["path"], *own.values()]
        (self.root / _trials.HARNESS_PATH).parent.mkdir(parents=True, exist_ok=True)
        (self.root / _trials.HARNESS_PATH).write_text(_trials.HARNESS_SOURCE, encoding="utf-8")
        left = self._budget_left()
        by_study = left is not None and left < KNOWN_VALUE_BUDGET_S  # the study's own time, not this cap, sets the end
        deadline = time.monotonic() + (KNOWN_VALUE_BUDGET_S if left is None else min(KNOWN_VALUE_BUDGET_S, left))
        runs: dict[tuple[str, bool, int], dict[str, Any] | None] = {}

        ended: dict[tuple[str, bool, int], str] = {}  # a run that gave no row: "cut" (the time ran out) or "abort"

        async def number(name: str, case: dict[str, Any], measure: str, second: bool, trial: int = 0) -> tuple[str, float]:
            """``("ok", the check's number)`` from one run; ``("none", 0.0)`` when the run was made but gave no number
            (the study failed on the case, or the measure cannot be read from what it returned); ``("no value", 0.0)`` when
            the trial ran to the end and has no value of a result the measure reads
            (:func:`core.trial_checks.kind_of`): another trial may have one; ``("cut", 0.0)`` when
            the time given to these runs ran out (none could start, or one ended with no row after the time, a run
            stopped at that limit included); ``("abort", 0.0)`` when a run gave no row while time was left."""
            left = deadline - time.monotonic()
            if left <= 1.0:
                return "cut", 0.0
            full = complete_case(self.protocol, case)
            key = (json.dumps(full, sort_keys=True, default=str), second, trial)
            if key not in runs:
                # Each run is held to the run's own limit by the executor, which ends it with everything it started in
                # both sandboxes (a cancelled wait would leave a container's run going); the budget is read before each.
                try:
                    runs[key] = await _run_instrumented(
                        self.run, self.root, self.package, [], full, f"known{int(second)}_{len(runs)}", trial=trial,
                        deterministic=deterministic, in_each_run=inside, thresholds=thresholds,
                        kind="check", replace=replace if second else None, also=also if second else None,
                        limit_s=left)  # never more than the time left for these runs
                except Exception:  # noqa: BLE001 -- no run
                    runs[key] = None
                if time.monotonic() > deadline:  # it ended after the time: what it gave is not used
                    runs[key] = None
                if not ((runs[key] or {}).get("row")):  # decided when the run ended, not when it is read again
                    ended[key] = "cut" if time.monotonic() >= deadline - 1.0 else "abort"
                    if ended[key] == "cut":  # a run made and cut (not one that could not start): whose it was
                        entry["known_value_cut"] = {"check": name, "version": "second" if second else "first"}
            row = (runs[key] or {}).get("row") or {}
            if not row:
                return ended.get(key, "abort"), 0.0
            if row.get("status") != "ok" or not isinstance(row.get("values"), dict):
                return "none", 0.0
            got, _problem = _trials._check_from(name, measure, dict(row["values"]), full)
            value = (got or {}).get("value")
            if _is_num(value) and math.isfinite(float(value)):
                return "ok", float(value)
            has = {**full, **row["values"]}
            read = [measure] if measure in has else _forms.names(measure)
            # (a number per value each run compares, a mapping, is no missing value)
            return ("no value" if any(not isinstance(has.get(n), (dict, list)) and _checks.kind_of(has.get(n)) == "none"
                                      for n in read) else "none"), 0.0

        async def first_number(name: str, case: dict[str, Any], measure: str) -> tuple[str, float, int]:
            """The first version's number, and the trial it is from: the first of a random simulation's trials (at most
            :data:`core.mc_error.MIN_TRIALS`) that has a value of what the check reads. Both versions are then compared on
            that one trial, with its seed. In none of them: ``"none"``, as for a run that gave no number."""
            for trial in range(1 if deterministic else _mc.MIN_TRIALS):
                state, got = await number(name, case, measure, False, trial)
                if state != "no value":
                    return state, got, trial
            return "none", 0.0, 0

        # (check, the first version meets it, the second version meets it), kept in the entry as each is found
        covering: list[tuple[str, bool, bool]] = []
        entry["known_value_checks"] = []

        def cover(name: str, first_meets: bool, second_meets: bool) -> None:
            covering.append((name, first_meets, second_meets))
            entry["known_value_checks"].append({"check": name, "first_meets": first_meets, "second_meets": second_meets})

        left_out = 0  # the checks not compared because the time given ran out
        for i, (name, case, measure, expected, limit) in enumerate(checks):
            state, first, trial = await first_number(name, case, measure)
            if state == "cut":
                left_out = len({c[0] for c in checks[i:]})
                break
            if state == "abort":
                return None
            if state == "none":
                # The first version gives no number there: when the second meets the check, the check goes the second's
                # way, and the judge decides; otherwise it says nothing either way (and a keep says it).
                if name not in entry.setdefault("known_value_first_none", []):
                    entry["known_value_first_none"].append(name)
                state, second = await number(name, case, measure, True, trial)
                if state == "cut":
                    left_out = len({c[0] for c in checks[i:]})
                    break
                if state == "ok" and abs(second - expected) <= limit:
                    cover(name, False, True)
                    return None
                if state == "abort":
                    return None
                continue
            state, second = await number(name, case, measure, True, trial)
            if state == "cut":
                left_out = len({c[0] for c in checks[i:]})
                break
            if state != "ok":  # the second version failed, or no run could be made: the judge decides
                return None
            if _same_value(first, second):
                continue
            cover(name, abs(first - expected) <= limit, abs(second - expected) <= limit)
        if left_out:
            entry["known_value_left_out"] = left_out
        kept = list(dict.fromkeys(n for n, a, b in covering if a and not b))
        if not kept or any(b and not a for _n, a, b in covering):
            return None
        plural = "s" if len(kept) > 1 else ""
        # What the comparison could not show, first (QUALITY.md's table cuts a long sentence): the checks not compared, a
        # check the study's own version did not finish or gave no number for.
        notes = [f"{left_out} of {len({c[0] for c in checks})} known-answer checks were not compared in the time given"] if left_out else []
        cut = entry.get("known_value_cut") or {}
        if cut.get("version") == "first":
            notes.append(f"the study's version did not finish `{cut.get('check')}` in the time given")
        if entry.get("known_value_first_none"):
            notes.append("the study's version gave no number for "
                         + ", ".join(f"`{n}`" for n in entry["known_value_first_none"]))
        said = "; ".join(notes)
        return {"why": (f"the first version meets the known value{plural} {', '.join(kept)} and the second does not"
                        + (f"; {said}" if said else "")),
                "limitation": ((f"{said[0].upper()}{said[1:]}. " if said else "")
                               + f"A second version of {label(spec)} written from the plan's description gives different "
                               f"results, but the study's version meets the source's known value{plural} "
                               f"{', '.join(f'`{n}`' for n in kept)} and the second version does not, so the description is "
                               "in doubt and the study's version is kept."),
                **({"time_cut": True} if left_out and by_study else {})}

    def _example_confirmed(self, eid: str) -> bool:
        """Whether the plan's worked example for equation ``eid`` is confirmed against the source: a model other than the
        one that wrote the plan read the equations (``.fi/oracle_review.json``, ``equations.read_by_other_model``, the rule
        :func:`core.oracle_review.equation_record` counts them by) and found ``eid`` to be the standard one (``standard``
        True), and FI computed the formula at the example's inputs and it agrees with the example's number
        (``equation_agrees``, :func:`core.equation_tests.example_rows`): ``standard`` judges the formula, not the
        example. Anything else (no review, the planner's own reading, no verdict, a formula FI cannot compute): ``False``."""
        try:
            review = json.loads((self.root / ".fi" / "oracle_review.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        equations = review.get("equations") if isinstance(review, dict) else None
        if not isinstance(equations, dict) or equations.get("read_by_other_model") is not True:
            return False
        verdicts = equations.get("verdicts")
        if not (isinstance(verdicts, list) and any(
                isinstance(v, dict) and _eqt._text(v.get("id")) == eid and v.get("standard") is True for v in verdicts)):
            return False
        return any(r.get("id") == eid and r.get("equation_agrees") is True for r in _eqt.example_rows(self.protocol))

    async def _adjudicate(self, spec: _fs.Spec, entry: dict[str, Any]) -> tuple[str, str] | None:
        if not self._spend(entry, "adjudicate"):
            return None
        callers = callers_text(self.root, spec.name)
        prompt = self.prompts["adjudicate"].substitute(
            callers_block=numbered(callers) or "(no other place in the study's code uses it)",
            step_block=_spec_block(spec, self.protocol), main_code=_function_source(self.model_path, spec.name) or spec.signature,
            reference_code=self._ref_path(spec.name).read_text(encoding="utf-8").strip(), cases_block=cases_text(entry["disagreements"]))
        try:
            reply = await self._in_time("judge", self.chat, NODE_ADJUDICATE, [{"role": "user", "content": prompt}])
        except CallOutOfTime:  # spent, and no verdict: ended for time by run_all (never read as ambiguous)
            self._done_call(entry)
            raise
        except Exception:  # noqa: BLE001 -- spent; read as ambiguous
            reply = ""
        verdict, reason = parse_verdict(reply, callers)
        entry["adjudication"] = {"round": entry["rounds"], "verdict": verdict, "reason": reason, "acted": False}
        if verdict == DONE_BY_CALLER:
            entry["adjudication"]["callers"] = _callers_sha(callers)
            entry["adjudication"]["line"] = _line_of(callers, (_parse_json(reply) or {}).get("line"))
        self._done_call(entry)
        return verdict, reason

    async def _act(self, spec: _fs.Spec, entry: dict[str, Any], adj: dict[str, Any]) -> tuple[str, ...] | None:
        """Do what the judge's verdict says. ``None`` = compare again; else ``(final status, why)`` or ``(final status,
        why, limitation)``."""
        verdict, reason = adj.get("verdict"), str(adj.get("reason") or "")
        eid = (held_by_example(spec, entry, self.protocol, _eqt.read_record(self.root), self.package, self.captured)
               if verdict == MAIN_WRONG and self.repair_by_writer else "")
        if eid:
            # FI's own record refutes the finding: FI's equation test holds the first version to the plan's worked example
            # and it meets it, the second version misses it, and no known-answer check favours the second. Nothing goes
            # to the code's writer (it would undo what that test asked of it): the second version is written once more
            # with FI's reason, and compared again; if it still misses the example, the first version is kept and said.
            if int(entry.get("rewrites") or 0) < 1:
                entry["rewrites"] = 1
                old = self._ref_path(spec.name).read_text(encoding="utf-8").strip() if self._ref_path(spec.name).is_file() else ""
                note = (f"Your earlier version:\n\n```python\n{old}\n```\n\n{example_rewrite_note(eid)}\n")
                why = await self._write_reference(spec, entry, rewrite=note, kind="rewrite", own_source=old)
                if why:
                    return UNCONFIRMED, f"the second version could not be rewritten: {why}"
                adj["outcome"] = "reference rewritten: the first version meets the plan's worked example"
                return None
            adj["outcome"] = "first version kept: it meets the plan's worked example"
            return (UNRESOLVED, f"the first version meets the plan's worked example for {eid} and the second does not, also "
                                "when written again", limitation_example_kept(spec, eid, self._example_confirmed(eid)))
        if verdict == MAIN_WRONG and self.repair_by_writer and not self.writer_can_repair(spec.name):
            # No one is left to repair it, and one model's reading of two versions does not end a study
            # (core/stop_power.py): what it found is written down and the paper says it.
            adj["outcome"] = "not repaired: no round of the code's writer is left"
            return (UNRESOLVED, "the judge found the first version wrong, and the code's writer has no round left to repair it",
                    limitation_found_wrong(spec, reason, entry.get("disagreements") or []), "found_wrong")
        if verdict == MAIN_WRONG and self.repair_by_writer:
            # The repair is the writer's: nothing is pending or to be undone, and the next pass compares the code the
            # writer leaves with the same second version, from the start. Every other function is compared again too
            # (the record's code fingerprint is cleared): the writer may change more than this one function, and the
            # functions this pass had not reached yet were judged on the code before.
            entry.pop("pending", None)
            entry.pop("adjudication", None)
            entry["status"], entry["rounds"], entry["rewrites"] = WORKING, 0, 0
            entry["sent_to_writer"] = int(entry.get("sent_to_writer") or 0) + 1
            self.record["code_sha"] = HANDED_TO_WRITER
            self._save()
            await self.repair_main(spec.name, repair_problem(reason, entry.get("disagreements") or []),
                                   list(entry.get("disagreements") or []))
            return UNRESOLVED, "the function's writer was told what the judge found"
        if verdict == MAIN_WRONG:
            before = self.model_path.read_text(encoding="utf-8") if self.model_path.is_file() else None
            if before is not None:  # saved before anything is written, so a run that ends in the middle can be undone
                self._orig_path(spec.name).parent.mkdir(parents=True, exist_ok=True)
                self._orig_path(spec.name).write_text(before, encoding="utf-8")
            entry["repair_pending"] = True
            if not self._spend(entry, "repair_main"):
                entry.pop("repair_pending", None)
                self._orig_path(spec.name).unlink(missing_ok=True)
                return UNRESOLVED, "no requests left to repair the first version"
            ok = False
            try:
                ok = bool(await self._in_time("repair", self.repair_main, spec.name,
                                              repair_problem(reason, entry.get("disagreements") or []),
                                              list(entry.get("disagreements") or [])))
            except CallOutOfTime:  # spent; the repair begun is undone by run_all (repair_pending, the saved module)
                self._done_call(entry)
                raise
            except Exception as e:  # noqa: BLE001
                self.log.info("[second_impl] repair of %s failed: %r", spec.name, e)
            self._done_call(entry)
            accepted, why_not = False, "the repair did not pass the function's own tests"
            if ok:
                try:
                    accepted = bool(await self._in_time("repair", self.still_passes, spec.name))
                except CallOutOfTime:  # the repair is undone by run_all (repair_pending, the saved module)
                    raise
                except Exception:  # noqa: BLE001
                    accepted = False
            if accepted and self.verify_package is not None:
                try:
                    broke = await self._in_time("repair", self.verify_package)
                except CallOutOfTime:  # the repair is undone by run_all (repair_pending, the saved module)
                    raise
                except Exception:  # noqa: BLE001 -- a check that cannot be made does not accept the repair
                    broke = "the model's other tests could not be run"
                if broke:
                    accepted, why_not = False, f"the repair broke another check of the model ({broke})"
            if not accepted:
                if before is not None and self.model_path.is_file() and self.model_path.read_text(encoding="utf-8") != before:
                    self.model_path.write_text(before, encoding="utf-8")  # the repair is not kept
                entry.pop("repair_pending", None)
                self._orig_path(spec.name).unlink(missing_ok=True)
                adj["outcome"] = "repair not accepted"
                return UNRESOLVED, f"the judge found the first version wrong, but {why_not}"
            entry.pop("repair_pending", None)
            self._orig_path(spec.name).unlink(missing_ok=True)
            adj["outcome"] = "repair accepted"
            # The difference was in the code before the repair: kept with the verdict, not as one of this code's.
            adj["cases"] = list(entry.get("disagreements") or [])
            entry["disagreements"] = []
            self.record["code_sha"] = _sha(self.model_path)
            return None
        if verdict in (REFERENCE_WRONG, DONE_BY_CALLER):
            if int(entry.get("rewrites") or 0) >= 1:
                return UNRESOLVED, "the second version was rewritten once and still differs"
            entry["rewrites"] = 1
            old = self._ref_path(spec.name).read_text(encoding="utf-8").strip() if self._ref_path(spec.name).is_file() else ""
            said = (f"A reader of the description judged it wrong: {reason}\nWrite the function again from the description."
                    if verdict == REFERENCE_WRONG else
                    f"The study does a part of the description outside this function: {reason}\nWrite the function again so "
                    "that it returns the value before that part, and everything else as the description says.")
            note = f"Your earlier version:\n\n```python\n{old}\n```\n\n{said}"
            why = await self._write_reference(spec, entry, rewrite=note, kind="rewrite", own_source=old)
            if why:
                return UNCONFIRMED, f"the second version could not be rewritten: {why}"
            adj["outcome"] = "reference rewritten"
            if verdict == DONE_BY_CALLER:
                # read by the judge in the calling code, not compared by FI; that code must stay as it was (:meth:`run_all`)
                entry["done_by_caller"] = {"part": reason, "line": str(adj.get("line") or ""), "callers": adj.get("callers")}
            return None
        if entry.get("only_at_made_inputs"):
            # Neither version is wrong, and they agree wherever the study calls the function: they part only at inputs FI
            # made up (a loading of 1.2, a third kind of test), where the description says nothing. No result rests on it.
            return AGREE, ("the two versions agree at the study's own inputs; they differ only at inputs FI made up, where the "
                           f"description does not say what to return ({reason or 'no reason given'})")
        return UNRESOLVED, f"the description allows both readings ({reason})" if reason else "the description allows both readings"

    # -- all --

    async def run_all(self) -> dict[str, Any]:
        """Check the key functions and return (and save) the record. With a time budget (:attr:`time_budget_s`) the whole
        pass stays inside it: a function whose comparison costs more than is left of it (:meth:`_no_time_for`, from what
        FI measured) is not started or compared again and ends unconfirmed, never agreeing."""
        self.record = load(self.root)
        self.record["package"] = self.package  # where the model module compared is (:func:`agree_now`)
        self.more_time_s = max(0.0, self.more_time_s - float(self.record.get("more_time_spent_s") or 0.0))
        sha = _sha(self.model_path)
        old = self.record.get("code_sha")
        stale = bool(old) and old != sha
        if not stale:
            self.record["code_sha"] = sha
        # else the earlier fingerprint stays until every function was compared again: a pass cut short leaves the
        # record stale, so the next one compares again the functions this one did not reach.
        self.record.setdefault("calls", 0)
        selected, skipped = key_functions(self.specs, self.protocol, self.cap)
        funcs = self._funcs()
        for name, why in skipped.items():
            funcs.setdefault(name, {"status": SKIPPED, "rounds": 0, "inputs_tried": 0, "disagreements": [], "same_family": None, "why": why})
        self._save()
        self._budget_end = None  # the pass's clock starts here
        self._budget_left()
        for spec in selected:
            entry = funcs.get(spec.name)
            kept = entry.get("done_by_caller") if isinstance(entry, dict) else None
            if kept and kept.get("callers") != _callers_sha(callers_text(self.root, spec.name)):
                # The code around a use of the function changed (the line, a limit's value, a new use): what the judge read
                # there is about other code, and the second version, written without that part, can no longer show it
                # missing. Both are compared again from the description.
                self._ref_path(spec.name).unlink(missing_ok=True)
                for key in ("done_by_caller", "adjudication", "pending"):
                    entry.pop(key, None)
                entry.update({"status": WORKING, "rounds": 0, "rewrites": 0, "disagreements": []})
            if entry is None:
                entry = funcs[spec.name] = {"status": WORKING, "rounds": 0, "inputs_tried": 0, "disagreements": [], "same_family": None}
            elif entry.get("status") in FINAL:
                self._restore_unverified_repair(spec, entry)  # a final entry never keeps an unjudged repair in the code
                cut = bool(entry.get("time_cut"))  # ended for time: compared when a pass has the time (written first if need be)
                again = entry.get("recheck") or cut or (stale and entry.get("status") in (AGREE, UNRESOLVED))
                if not again or not (cut or self._ref_path(spec.name).is_file()):
                    continue  # finished: a resume reuses it and asks nothing
                if (not stale and entry.get("status") == UNRESOLVED and entry.get("disagreements")
                        and self._no_time_for(spec, entry)):
                    continue  # no time to compare it again: the difference found in the same code stays open as it was
                entry["status"] = WORKING
                entry["rounds"] = 0
                entry["rewrites"] = 0
                entry.pop("adjudication", None)  # the first version changed: an earlier verdict is about other code
                if stale:  # a difference found in other code is not one of this code's
                    entry["disagreements"] = []
            try:
                if self._out_of_time(spec, entry):
                    continue
                await self._one(spec, entry)
            except CallOutOfTime as e:  # a request stopped at the end of the pass's time budget
                self._time_cut(spec, entry, e.stage)
            except Exception as e:  # noqa: BLE001 -- one function's trouble never stops the others
                self.log.info("[second_impl] %s: %r", label(spec), e)
                self._finish(spec, entry, UNCONFIRMED, f"the check failed to run ({type(e).__name__})")
        if stale and self.record.get("code_sha") == old:
            self.record["code_sha"] = sha
        self._save()
        return self.record


def _required(signature: str) -> list[str]:
    """Names of the parameters with no default."""
    try:
        node = ast.parse(signature.rstrip().rstrip(":") + ":\n    pass").body[0]
    except SyntaxError:
        return []
    if not isinstance(node, ast.FunctionDef):
        return []
    a = node.args
    pos = [*a.posonlyargs, *a.args]
    need = [x.arg for x in pos[: len(pos) - len(a.defaults)]]
    need += [x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
    return need


async def second_versions(**kwargs: Any) -> dict[str, Any]:
    """``SecondImpl(**kwargs).run_all()``: the record. See :class:`SecondImpl` for the arguments."""
    return await SecondImpl(**kwargs).run_all()

