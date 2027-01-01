"""What a simulation says it actually did, compared with the protocol that was frozen for it.

``core/protocol_check.py`` reads the scripts and looks for a grid, a run count and thresholds that contradict the protocol: a static
lint, which cannot see what the script does when it runs (a constant that is never used, a loop that runs 30 times under
``NUM_RUNS = 300``, a grid that a helper overrides, trials dropped after a failure). This module reads the other side: the
``run_manifest.json`` that ``simulate.py`` writes into its raw-data folder, listing the grid it really swept, the trials it
attempted and completed in every cell, the trials that failed and the thresholds it used, and compares it with the frozen
protocol. A disagreement is a difference the run itself reports, not one a search of the source may or may not find.

The manifest is the script's own statement: it shows that the run says it matched the protocol, and a script can write anything.
What it adds over the lint is that a run which contradicts the protocol can no longer pass by containing the right constants, and
that a mismatch is a difference between two records, which the engine can act on without reading code.

**The trial counts don't have to be self-reported.** ``simulate.py`` also appends one real line per trial, as it finishes,
to ``trial_ledger.jsonl`` (:func:`read_ledger`) in the same folder; :func:`manifest_from_ledger` derives the count fields
from those lines instead of trusting a summary. Two designs considered and rejected for this, so a future change doesn't
re-litigate them without new information:

* **One subprocess per trial**, so the engine itself drives every trial instead of the script looping internally. This is
  what a literal reading of "the engine assigns each trial" suggests, and it is the most rigorous option in principle —
  but measured against a realistic script (one that imports numpy, the floor for anything in this codebase), a single
  subprocess spawn costs roughly 130ms; at ``runs_per_setting: 300`` across even a small grid that is minutes of pure
  process-spawn overhead added to quests that complete in seconds today. Not viable for FI's actual workload shape.
* **An RNG "fingerprint"** — the engine assigns each trial a seed, and the script must report a hash of the RNG's first
  few draws from that seed, which the engine re-derives and checks. This looks like independent verification, but it
  is not: a fingerprint computed purely from a known seed requires no real trial computation to produce, so it is exactly
  as cheap to fabricate 300 of them as it is to verify them. It would not have caught the concrete bypass this exists
  for.

What ships instead trades a weaker guarantee for something actually enforceable: the engine counts real, appended lines,
so lying about a trial count now costs writing that many lines (and, per the ``result_json`` check below, that many real
per-trial values downstream) rather than one number. It does not prove any single trial's SCIENCE is correct — no
mechanism here re-executes the simulation — the same limit every other gate in this codebase already lives with (the
oracle check proves agreement with a closed form the plan declared, not that the simulator is right).
"""

from __future__ import annotations

import bisect
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import named_settings as _named
from . import optimise_search as _search

SCHEMA = "fi.run-manifest/v1"
NAME = "run_manifest.json"
LEDGER_NAME = "trial_ledger.jsonl"
_NO_MATCH = object()  # a cell key's value that names none of the protocol's own values for that axis

#: The two kinds of a run-record finding. ``fabricated``: the analysis reports numbers FI's trials never produced (a value
#: not in FI's record, more values or more undefined trials than a setting's record holds, a record changed on disk); no
#: honest analysis makes one, so it is sent back and stops the quest in every mode. ``unaccounted``: what the analysis
#: lists does not account for every trial, or the run differs from the protocol in what was counted; under
#: ``engine.run_manifest_check: warn`` it is recorded and the quest goes on.
FABRICATED = "fabricated"
UNACCOUNTED = "unaccounted"
#: ``unprinted``: the analysis prints no per-trial list at all for a mean that FI's own record holds trial by trial. Nothing
#: is left out of FI's record, so this is a rule about what the analysis prints (it is sent back under ``block``), never a
#: statement about the trials that ran: under ``warn`` it is logged and the paper says nothing of it.
UNPRINTED = "unprinted"


#: The end of the sentence of an :data:`UNPRINTED` finding made against FI's own record of the trials. Only
#: :func:`is_unprinted` reads it: for a record written before findings carried their kind into ``RUN_MANIFEST_CHECK.json``
#: (an exception for those records; a record written now keeps the unprinted findings under their own key).
UNPRINTED_TAIL = (" — the analysis must print the per-trial values it averaged, so the claimed trial count can be "
                  "checked against them")


def is_unprinted(sentence: Any) -> bool:
    """Whether ``sentence`` is FI's own :data:`UNPRINTED` finding against its record of the trials (a record written before
    the kind was kept; see :data:`UNPRINTED_TAIL`)."""
    text = str(sentence or "")
    return text.endswith(UNPRINTED_TAIL) and "of FI's record" in text


class Finding(str):
    """A finding's sentence, carrying its kind (:data:`FABRICATED` or :data:`UNACCOUNTED`) from where it is made. It is a
    ``str`` in every other way (joined, compared, written as JSON)."""

    kind: str

    def __new__(cls, text: str, kind: str = UNACCOUNTED) -> "Finding":
        obj = super().__new__(cls, text)
        obj.kind = kind
        return obj


def fabricated(text: str) -> Finding:
    """``text`` as a finding of numbers FI's trials never produced."""
    return Finding(text, FABRICATED)


def kind_of(finding: Any) -> str:
    """A finding's kind; a plain sentence is :data:`UNACCOUNTED`."""
    return getattr(finding, "kind", UNACCOUNTED)


def read_ledger(raw_dir: Path) -> tuple[list[dict[str, Any]] | None, str]:
    """The per-trial ledger a simulation appended to in ``raw_dir`` (one JSON object per line: ``{"cell": "<axis=value,...>",
    "trial": <id>, "status": "ok"|"failed", "reason": "<only for failed>"}``), or ``(None, why)``.

    Where this exists, :func:`manifest_from_ledger` derives the trial counts from it instead of trusting a self-reported
    summary: a script can still write anything into ``run_manifest.json`` (see the module docstring), but it cannot make
    the engine COUNT trials it never appended a line for."""
    path = raw_dir / LEDGER_NAME
    if not path.is_file():
        return None, f"{LEDGER_NAME} was not written into the folder FI_RAW_DIR names"
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        return None, f"{LEDGER_NAME} could not be read ({e})"
    for i, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            return None, f"{LEDGER_NAME} line {i} is not valid JSON"
        if not isinstance(row, dict):
            return None, f"{LEDGER_NAME} line {i} is not a JSON object"
        rows.append(row)
    return rows, ""


def _norm_trial(trial: Any) -> Any:
    """A trial id in one canonical form, so ``1`` (an int, the usual case) and ``"1"`` (a string) name the same trial
    for dedup — a script that replays a trial under the other JSON type must not slip past the duplicate check."""
    if isinstance(trial, bool):
        return trial
    if isinstance(trial, int):
        return trial
    if isinstance(trial, float):
        return int(trial) if trial.is_integer() else trial
    if isinstance(trial, str):
        try:
            return int(trial)
        except ValueError:
            pass
        try:
            f = float(trial)
            return int(f) if f.is_integer() else f
        except ValueError:
            pass
    return trial


def manifest_from_ledger(
    protocol: dict[str, Any], ledger: list[dict[str, Any]], thresholds_used: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """``(manifest, problems)`` — the manifest a ledger of real per-trial rows implies, standing in for the fields a
    script would otherwise self-report (``realized_grid``, ``attempted_per_cell``, ``successful_per_cell``,
    ``failed_trials``): each is counted from ledger rows the engine can see, not read from a summary the script wrote.
    ``thresholds_used`` still comes from the caller (a ledger row has no natural place for a run-wide setting).

    ``problems`` names what's wrong with the ledger ITSELF, before the derived manifest is even compared with the
    protocol (:func:`problems` does that part): a row naming no cell the protocol's grid has, one missing ``trial`` or
    ``status``, or two rows claiming the same (cell, trial) — the exact "duplicate id" / "replayed trial" and
    "out-of-protocol cell" shapes a script's self-report could otherwise hide."""
    grid = _search.study_grid(protocol)
    row_problems: list[str] = []
    attempted: dict[str, int] = {}
    successful: dict[str, int] = {}
    failed: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    realized: dict[str, set[Any]] = {axis: set() for axis in grid}
    for i, row in enumerate(ledger):
        cell_key = row.get("cell")
        canon, err = _canonicalize_cell(cell_key, grid) if grid else (None, None)
        if grid and err:
            row_problems.append(f"ledger row {i}: {err}")
            continue
        display = cell_key if isinstance(cell_key, str) else repr(cell_key)
        if "trial" not in row:
            row_problems.append(f"ledger row {i} (cell {display!r}) has no `trial` id")
            continue
        trial = row["trial"]
        dedup_key = (canon if canon is not None else display, _norm_trial(trial))
        if dedup_key in seen:
            row_problems.append(f"more than one ledger row claims cell {display!r}, trial {trial!r}")
            continue
        seen.add(dedup_key)
        status = str(row.get("status") or "").strip().lower()
        if status not in ("ok", "failed"):
            row_problems.append(f"ledger row {i} (cell {display!r}, trial {trial!r}) has no `status` of \"ok\" or \"failed\"")
            continue
        attempted[display] = attempted.get(display, 0) + 1
        if status == "ok":
            successful[display] = successful.get(display, 0) + 1
        else:
            failed.append({"cell": display, "trial": trial, "reason": str(row.get("reason") or "").strip() or "(no reason given)"})
        if canon is not None:
            for axis, value in canon:
                realized[axis].add(value)
    manifest = {
        "schema": SCHEMA,
        "realized_grid": {axis: [list(v) if isinstance(v, tuple) else v
                                 for v in sorted(values, key=lambda v: (isinstance(v, (str, tuple)), v))]
                          for axis, values in realized.items()},
        "attempted_per_cell": attempted,
        "successful_per_cell": successful,
        "failed_trials": failed,
        "thresholds_used": dict(thresholds_used or {}),
    }
    return manifest, row_problems


def read(raw_dir: Path) -> tuple[dict[str, Any] | None, str]:
    """The manifest a simulation wrote into ``raw_dir``, or ``(None, why)``."""
    path = raw_dir / NAME
    if not path.is_file():
        return None, f"{NAME} was not written into the folder FI_RAW_DIR names"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, f"{NAME} could not be read as JSON ({e})"
    if not isinstance(data, dict):
        return None, f"{NAME} is not a JSON object"
    if data.get("schema") != SCHEMA:
        return None, f"{NAME} does not say `\"schema\": \"{SCHEMA}\"` (it says {data.get('schema')!r})"
    return data, ""


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _whole(value: Any) -> tuple[float | None, str | None]:
    """A count as a whole number: ``(the count, None)``, ``(None, None)`` when there is none, and ``(None, why)`` for a
    value that is not one (a bool, NaN, an infinity, a negative number, a fraction). An exact whole float (``10.0``)
    is a count; ``10.9`` is not truncated to 10."""
    if value is None:
        return None, None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"is {value!r}, not a whole number"
    if not math.isfinite(value) or value < 0 or float(value) != int(value):
        return None, f"is {value!r}, not a whole number of trials"
    return float(value), None


def freeze(value: Any) -> Any:
    """A setting's value as something that can be a dict key or sit in a set: two values read from a JSON record are one
    value exactly when they are equal in Python (``[1]``, ``[1.0]`` and ``[True]`` are one value, as ``==`` says). A list
    or tuple becomes a tuple, a dict a tagged set of (key, frozen value) pairs, a set a frozenset, and every other value
    stays as it is. A list and a tuple of the same items freeze alike; a record read from JSON holds no tuples or sets. The one form used wherever
    FI groups or lists the values of a setting (core/analysis_figures.py keeps a copy: it stands alone in the quest)."""
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    if isinstance(value, dict):
        return ("dict", frozenset((freeze(k), freeze(v)) for k, v in value.items()))
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze(v) for v in value)
    return value


def distinct(values: Any) -> list[Any]:
    """The values of a setting without repeats (equal as :func:`freeze` says), each as it was recorded, in first-seen order."""
    seen: dict[Any, Any] = {}
    for v in values:
        seen.setdefault(freeze(v), v)
    return list(seen.values())


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(_same(x, y) for x, y in zip(a, b)))
    x, y = _num(a), _num(b)
    if x is not None and y is not None:
        return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def _fmt(values: list[Any]) -> str:
    return "[" + ", ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in values) + "]"


def checkable(protocol: dict[str, Any] | None) -> bool:
    """Whether the protocol fixes anything a manifest can be compared with."""
    if not isinstance(protocol, dict):
        return False
    grid = protocol.get("grid")
    runs = protocol.get("runs_per_setting")
    thresholds = protocol.get("thresholds")
    return bool(
        (isinstance(grid, dict) and grid)
        or (_num(runs) is not None)
        or (isinstance(thresholds, dict) and thresholds)
    )


def once_per_setting(protocol: dict[str, Any], *, random_source: str, checked: str = "",
                     without: str = "take the source of random numbers out") -> tuple[dict[str, Any], str, str]:
    """``(the protocol to check the run against, a note for the log, a problem)`` for a simulation that FI ran once per
    setting (``run_cell``: no seed, no trials). ``random_source`` is why it may draw random numbers after all (its code
    names a source of them, a second call returned other numbers, or that call could not be made), empty when FI found
    no sign of any; ``checked`` then says where FI looked, for the note. ``without`` is what a study with no randomness
    changes so that FI finds none, which depends on what FI found.

    A calculation with no randomness returns the same numbers every time it is repeated, so the protocol's
    ``runs_per_setting`` is not a count such a run can miss: it is left out of the comparison, which is then exactly the
    one a deterministic protocol written without it gets (including that no `kind: "mean"` metric is held to a count of
    per-trial values: one run per setting has none to average). When the protocol asked for more than one run, the note
    says so in plain words. A simulation with a sign of randomness that defines only ``run_cell`` is not excused: the
    protocol is kept as it is (the count differs), and the problem says why and what to change."""
    runs = _num(protocol.get("runs_per_setting"))
    if runs is None:
        return protocol, "", ""
    if random_source:
        if runs <= 1:
            return protocol, "", ""
        return protocol, "", (
            f"simulate.py defines run_cell, which FI calls once per setting with no seed, but {random_source}: for a "
            f"study with randomness, define run_trial(cell, trial_id, seed) instead, so FI runs the {runs:g} runs per "
            f"setting the protocol fixes; for one without, {without}"
        )
    note = "" if runs <= 1 else (
        f"the protocol asks for {runs:g} runs per setting, but FI found no randomness in the simulation"
        + (f" ({checked})" if checked else "")
        + ", so each setting ran once: a repeat would return the same numbers"
    )
    return {k: v for k, v in protocol.items() if k != "runs_per_setting"}, note, ""


def _coerce_number(raw: str) -> Any:
    """A cell key's value as the number it names, when it is one (``"0.9"`` -> ``0.9``); the string itself otherwise."""
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _match_grid_value(raw: str, allowed: list[Any]) -> Any:
    """The value in ``allowed`` that a cell key's ``raw`` text names (matched numerically, so ``"0.9"`` finds ``0.9`` and a
    ``0.9`` written back with float rounding still finds it), or :data:`_NO_MATCH`."""
    for v in allowed:
        if isinstance(v, str) and raw == v:
            return v
    if raw.startswith("[") and raw.endswith("]"):  # a tuple setting is written "[0.5;0.8]" (no comma: a key is split on them)
        parts = [_coerce_number(x.strip()) for x in raw[1:-1].replace(",", ";").split(";")]
        for v in allowed:
            if isinstance(v, (list, tuple)) and len(v) == len(parts) and all(_same(x, y) for x, y in zip(v, parts)):
                return freeze(v)
    number = _num(_coerce_number(raw))
    if number is not None:
        for v in allowed:
            vn = _num(v)
            if vn is not None and math.isclose(vn, number, rel_tol=1e-9, abs_tol=1e-12):
                return v
    return _NO_MATCH


def _parse_cell(key: Any) -> dict[str, str] | None:
    """``"load=0.9,N=100"`` -> ``{"load": "0.9", "N": "100"}``. ``None`` when ``key`` is not a string shaped that way, or
    names the same axis twice."""
    if not isinstance(key, str) or not key:
        return None
    parsed: dict[str, str] = {}
    for part in key.split(","):
        axis, equals, value = part.partition("=")
        if not equals:
            return None
        axis = axis.strip()
        if not axis or axis in parsed:
            return None
        parsed[axis] = value.strip()
    return parsed


#: The value of an axis a run compares inside it (``protocol.in_each_run``), at a setting where the run gives one number and
#: not one per value: added to that axis by :func:`metric_grid` for a metric FI's record holds both ways (a sweep gives it per
#: direction, a single run gives it once).
PER_RUN = "(one number per run)"


def _canonicalize_cell(key: Any, grid: dict[str, list[Any]], read: dict[tuple[str, str], Any] | None = None
                       ) -> tuple[frozenset[tuple[str, Any]] | None, str | None]:
    """The setting a manifest's cell key names, as a hashable set of ``(axis, the protocol's own value object)`` pairs so
    two keys for the same setting compare equal regardless of key order or number formatting — or ``(None, why)`` when the
    key cannot be placed in the protocol's grid at all (the identity check :func:`problems` needs before it trusts any
    count against it). ``read``: what each written value of each axis was read as, kept by a caller that places many keys."""
    parsed = _parse_cell(key)
    read = {} if read is None else read
    if parsed is None:
        return None, f"cell key {key!r} does not look like `axis=value[,axis=value...]`"
    per_run = [a for a in grid if a not in parsed and any(v is PER_RUN for v in grid[a])]
    grid_axes, key_axes = set(grid) - set(per_run), set(parsed)
    if key_axes != grid_axes:
        parts = []
        if missing := sorted(grid_axes - key_axes):
            parts.append(f"is missing {', '.join(missing)}")
        if extra := sorted(key_axes - grid_axes):
            parts.append(f"names {', '.join(extra)}, which the protocol's grid does not have")
        return None, f"cell key {key!r} {' and '.join(parts)}"
    canon: list[tuple[str, Any]] = []
    for axis, raw in parsed.items():
        if (axis, raw) not in read:
            read[axis, raw] = _match_grid_value(raw, grid[axis])
        matched = read[axis, raw]
        if matched is _NO_MATCH:
            return None, f"cell key {key!r} sets {axis}={raw!r}, and the protocol's grid for {axis} is {_fmt(grid[axis])}"
        canon.append((axis, matched))
    return frozenset(canon + [(a, PER_RUN) for a in per_run]), None


def _all_cells(grid: dict[str, list[Any]]) -> set[frozenset[tuple[str, Any]]]:
    """Every setting of the grid FI RUNS, listed, keyed as :func:`_canonicalize_cell` keys a manifest's cells: for the
    sentence that names them. What a place in a result names, and what is owed there, is never read from such a list
    (:func:`_settings_of`): over what each run compares inside it the list can be far longer than all that ran."""
    return {frozenset((a, freeze(v)) for a, v in cell.items()) for cell in _search.grid_cells(grid)}


def _runs_each(grid: dict[str, list[Any]], runs: float) -> dict[frozenset[tuple[str, Any]], float]:
    """The runs the study gives each of its settings (a part of it can give its settings fewer), keyed as :func:`_all_cells`.
    Of the grid FI runs."""
    return {frozenset((a, freeze(v)) for a, v in cell.items()): _search.runs_of(grid, cell, runs)
            for cell in _search.grid_cells(grid)}


def _settings_of(grid: dict[str, list[Any]]) -> _named.Settings:
    """The settings of a grid, keyed as :func:`_canonicalize_cell` keys one, none of them listed (core/named_settings.py)."""
    return _named.Settings(grid, freeze)


def _total_values_reported(result_json: Any, metric_id: str) -> int:
    """The total length of every list found anywhere in ``result_json`` under a key named ``f"{metric_id}_values"`` — the
    real per-trial numbers the analysis actually had to work with, regardless of which setting held them."""
    key = f"{metric_id}_values"
    total = 0

    def walk(node: Any) -> None:
        nonlocal total
        if isinstance(node, dict):
            for k, v in node.items():
                if k == key and isinstance(v, list):
                    total += sum(1 for x in v if isinstance(x, (int, float)) and not isinstance(x, bool))
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v)

    walk(result_json)
    return total


def _values_listed(result_json: Any, metric_id: str) -> bool:
    """Whether ``result_json`` holds a ``f"{metric_id}_values"`` list anywhere at all (an empty one counts)."""
    key = f"{metric_id}_values"

    def walk(node: Any) -> bool:
        if isinstance(node, dict):
            return any((k == key and isinstance(v, list)) or walk(v) for k, v in node.items())
        if isinstance(node, list):
            return any(walk(v) for v in node if isinstance(v, (dict, list)))
        return False

    return walk(result_json)


def _mapping_counts(mapping: dict[str, Any], metric_id: str) -> tuple[int, int]:
    """``(real values, undefined)`` one mapping holds for ``metric_id``: the finite numbers of its ``<id>_values`` list, and
    the trials with no value, given as ``null`` / non-finite entries of that list or as a number under ``<id>_undefined``.
    Given both ways (as FI's own trials.json gives them), they are the same trials told twice: the larger is taken, not the
    sum."""
    values_key, undefined_key = f"{metric_id}_values", f"{metric_id}_undefined"

    def number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    defined = undefined = 0
    listed = mapping.get(values_key)
    if isinstance(listed, list):
        defined = sum(1 for x in listed if number(x) and math.isfinite(float(x)))
        undefined = sum(1 for x in listed if x is None or (number(x) and not math.isfinite(float(x))))
    count = mapping.get(undefined_key)
    if number(count) and math.isfinite(float(count)) and count > 0:
        undefined = max(undefined, int(count))
    return defined, undefined


class _ReadGrid(_search.StudyGrid):
    """A grid that remembers what each key and each path of a result was read as over it: the checks of one result read the
    same tens of thousands of places several times over."""

    def __init__(self, grid: dict[str, list[Any]]) -> None:
        super().__init__(grid, getattr(grid, "sub_studies", None) or (), getattr(grid, "everywhere", ()))
        self.keys_read: dict[str, list[tuple[str, Any]] | None] = {}
        self.paths_read: dict[Any, Any] = {}


def _key_pairs(key: Any, grid: dict[str, list[Any]]) -> list[tuple[str, Any]] | None:
    """The ``(axis, the protocol's value)`` pairs a ``name=value[,...]`` key names over the grid's own axes and values;
    ``None`` when the key is not read that way."""
    known = grid.keys_read if isinstance(grid, _ReadGrid) and isinstance(key, str) else {}
    if key not in known:
        known[key] = _pairs_of_key(key, grid)
    return known[key]


def _pairs_of_key(key: Any, grid: dict[str, list[Any]]) -> list[tuple[str, Any]] | None:
    parsed = _parse_cell(key)
    if not parsed or not set(parsed) <= set(grid):
        return None
    out: list[tuple[str, Any]] = []
    for axis, raw in parsed.items():
        matched = _match_grid_value(raw, grid[axis])
        if matched is _NO_MATCH:
            return None
        out.append((axis, matched))
    return out


def _axis_named(segment: str, grid: dict[str, list[Any]]) -> str | None:
    """The grid axis a key names as a grouping of that setting: its exact name, or the name with a common grouping affix
    (``by_<name>``, ``per_<name>``, and their plurals; a bare ``<name>s`` is not one, since ``steps`` or ``trials`` are containers), compared without case. ``None`` when no axis, or more than one, fits."""
    low = segment.strip().lower()
    exact = [a for a in grid if a.lower() == low]
    if len(exact) == 1:
        return exact[0]
    fits = [a for a in grid
            if low in (f"by_{a.lower()}", f"per_{a.lower()}", f"by_{a.lower()}s", f"per_{a.lower()}s")]
    return fits[0] if len(fits) == 1 else None


def _path_cells(path: tuple[Any, ...], grid: dict[str, list[Any]], *, bare: bool = True) -> frozenset[tuple[str, Any]] | None:
    """The setting fragment a list belongs to, read from the WHOLE key path from the root: a segment ``axis=value`` names
    that fragment, and a segment that names a grid axis (:func:`_axis_named`) followed by a segment that is one of that
    axis's grid values names it too (``by_a`` / ``5`` / ``by_b`` / ``0.1`` is a=5, b=0.1). A segment that is, word for word,
    a name the grid gives as a value of exactly one axis not yet named on the path names that value too, whatever the key
    above it is called (``by_method`` / ``bonferroni`` is procedure=bonferroni when ``procedure`` takes the value
    ``bonferroni``); a number is never read this way, since it may be an index. Such a bare name is the weaker reading:
    an axis the path names explicitly anywhere wins over it, and ``bare=False`` leaves it out (the reading
    :func:`_listed_by_group` falls back to when the list does not fit that value's record). The fragments along the path
    combine. ``None`` when the path names no setting, names one axis with two different values, or names an axis or value
    the grid does not have."""
    return _read_path(path, grid, bare=bare)[0]


def _read_path(path: tuple[Any, ...], grid: dict[str, list[Any]], *, bare: bool = True
               ) -> tuple[frozenset[tuple[str, Any]] | None, tuple[str, ...]]:
    """:func:`_path_cells`, and the segments of the path that name no setting (what the numbers there are called)."""
    known = grid.paths_read if isinstance(grid, _ReadGrid) else {}
    if (path, bare) not in known:
        known[path, bare] = _settings_on_path(path, grid, bare)
    return known[path, bare]


def _settings_on_path(path: tuple[Any, ...], grid: dict[str, list[Any]], bare: bool
                      ) -> tuple[frozenset[tuple[str, Any]] | None, tuple[str, ...]]:
    found: dict[str, Any] = {}
    rest: list[str] = []
    soft: dict[str, Any] = {}

    def put(axis: str, value: Any) -> bool:
        if axis in found and found[axis] != value:
            return False
        found[axis] = value
        return True

    i = 0
    while i < len(path):
        seg = path[i]
        if isinstance(seg, tuple) and len(seg) == 3 and seg[0] == GROUPED:
            if not put(seg[1], seg[2]):
                return None, ()
            i += 1
            continue
        if not isinstance(seg, str):
            i += 1
            continue
        pairs = _key_pairs(seg, grid)
        if pairs:
            if not all(put(a, v) for a, v in pairs):
                return None, ()
            i += 1
            continue
        parsed = _parse_cell(seg)
        if parsed and set(parsed) <= set(grid):
            return None, ()  # names the grid's axes with a value the grid does not have: the path cannot be read
        axis = _axis_named(seg, grid)
        if axis:
            nxt = path[i + 1] if i + 1 < len(path) else None
            if isinstance(nxt, tuple) and len(nxt) == 3 and nxt[0] == GROUPED:
                value = nxt[2] if nxt[1] == axis else _NO_MATCH
            else:
                value = _match_grid_value(nxt, grid[axis]) if isinstance(nxt, str) else _NO_MATCH
            if value is _NO_MATCH:
                return None, ()  # a grouping by an axis whose next key is not one of its values: not a path to read
            if not put(axis, value):
                return None, ()
            i += 2
            continue
        named = _value_named(seg, grid, soft) if bare else None
        if named is not None:
            soft[named[0]] = named[1]
        else:
            rest.append(seg)
        i += 1
    found.update({axis: value for axis, value in soft.items() if axis not in found})
    return (frozenset(found.items()) if found else None), tuple(rest)


#: A path segment that is a key of a mapping grouping by one factor: every key of that mapping (two or more) is a value of
#: that one factor, as ``by_method: {uncorrected, bonferroni, benjamini_hochberg}``. It names that value as plainly as
#: an ``axis=value`` segment would (:func:`_grouped_segments`).
GROUPED = "grouped"


def _grouped_segments(mapping: dict[str, Any], grid: dict[str, list[Any]] | None, skip: tuple[str, ...] = ()) -> Any:
    """``segment(key)``: a key of ``mapping`` as a path segment, ``(GROUPED, axis, value)`` when every key of ``mapping`` but
    ``skip`` (two or more) is a name the grid gives as a value of one and the same factor, else the key itself. The keys are
    read together once, not once for each of them: a result can have tens of thousands of keys side by side."""
    hits: dict[Any, tuple[str, Any]] = {}
    axis = None
    if grid and len(mapping) - sum(k in mapping for k in skip) >= 2:
        for k in mapping:
            if k in skip:
                continue
            hit = _value_named(k, grid, {}) if isinstance(k, str) else None
            if hit is None or axis not in (None, hit[0]):
                hits = {}
                break
            axis, hits[k] = hit[0], hit

    def segment(key: Any) -> Any:
        hit = (hits.get(key) or _value_named(key, grid or {}, {})) if hits and isinstance(key, str) else None
        return (GROUPED, hit[0], hit[1]) if hit else key

    return segment


def _value_named(segment: str, grid: dict[str, list[Any]], found: dict[str, Any]) -> tuple[str, Any] | None:
    """``(axis, value)`` when ``segment`` is, word for word, a name (not a number) the grid gives as a value of exactly one
    axis, and that axis is not named yet on the path; ``None`` otherwise."""
    try:
        float(segment)
        return None
    except ValueError:
        pass
    hits = [(axis, v) for axis, values in grid.items() if isinstance(values, list)
            for v in values if isinstance(v, str) and v == segment]
    if len({axis for axis, _ in hits}) != 1 or hits[0][0] in found:
        return None
    return hits[0]


def _listed_by_group(result_json: Any, metric_id: str, grid: dict[str, list[Any]] | None = None,
                     fits: Any = None, derived: set[int] | frozenset[int] = frozenset(),
                     ) -> tuple[dict[Any, tuple[int, int]], dict[Any, dict[Any, tuple[int, int]]]]:
    """``(real values, undefined)`` the analysis lists for ``metric_id``, per key the lists sit under (``None`` for the top
    level), and the same counts per mapping that holds those keys side by side.

    Mappings of one list (rows of the same table) add up; the same key met again elsewhere is a copy, not more trials, so
    the largest is kept. A ``<id>_values`` (or ``<id>_undefined``) that is itself a mapping (one list or count per key)
    is read as one entry per key, the keys side by side in that mapping. The second result, per holding mapping, is
    what each key beside the others holds there: keys side by side in one mapping are parts of one report (a setting's
    own name the grid cannot read, an index), so :func:`_listed_counts` may add them up for the lower bound.

    With the protocol's ``grid``, the setting a list belongs to is read from the whole key path from the root
    (:func:`_path_cells`), not only the last key: a list under ``by_a`` / ``5`` / ``by_b`` / ``0.1`` is the setting
    a=5, b=0.1, so the same ``0.1`` under another ``a`` is another setting, not a copy. Such a list is listed under
    ``("cells", <the pairs>)``; a list whose path names no setting is listed under its last key, as before.

    ``fits(pairs, mapping)`` (when FI holds the record per setting): whether a mapping's list and count fit the record of
    the settings ``pairs`` names. A key read only as a bare value name (:func:`_path_cells`) is a guess, so the list is
    placed there only when it fits that setting's record; otherwise it is read without the guess (a summary over three
    estimators under ``summary/mean`` is the setting's block, not the estimator called mean).

    ``derived``: the ids of the lists drawn from the record rather than being it (:func:`_attribute`: a bootstrap
    resample, a subset given twice). They never count as trials."""
    values_key, undefined_key = f"{metric_id}_values", f"{metric_id}_undefined"
    found: dict[tuple[Any, Any], dict[Any, list[int]]] = {}

    def number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def read(under: Any, path: tuple[Any, ...], mapping: dict[str, Any] | None = None) -> Any:
        if not grid:
            return under
        pairs = _read_pairs(path, grid, fits, mapping)
        if not pairs:
            return under
        alone = _key_pairs(under, grid) if isinstance(under, str) else None
        if alone and frozenset(alone) == pairs:
            return under  # the last key alone already says it
        return ("cells", pairs)

    def add(under: Any, parent: Any, container: Any, counts: tuple[int, int]) -> None:
        total = found.setdefault((under, parent), {}).setdefault(container, [0, 0])
        total[0] += counts[0]
        total[1] += counts[1]

    def walk(node: Any, under: Any, container: Any, parent: Any, path: tuple[Any, ...] = ()) -> None:
        if isinstance(node, dict):
            listed, undefined = node.get(values_key), node.get(undefined_key)
            view = node
            if isinstance(listed, list) and id(listed) in derived:
                listed, view = None, {k: v for k, v in node.items() if k != values_key}
            if isinstance(listed, list) or number(undefined):
                add(read(under, path, view), parent, container if container is not None else id(node),
                    _mapping_counts(view, metric_id))
            inner = ("inner", id(node))
            # One entry per key, its list and its count read together: the same undefined trials given as ``null`` in the
            # key's list and as the key's count are one account (:func:`_mapping_counts`), not two.
            by_key = {**({k: None for k, v in listed.items() if isinstance(v, list) and id(v) not in derived}
                         if isinstance(listed, dict) else {}),
                      **({k: None for k in undefined} if isinstance(undefined, dict) else {})}
            for key in by_key:
                one = {}
                if isinstance(listed, dict) and isinstance(listed.get(key), list) and id(listed[key]) not in derived:
                    one[values_key] = listed[key]
                if isinstance(undefined, dict) and key in undefined:
                    one[undefined_key] = undefined[key]
                add(read(key, path + (key,), one), id(node), inner, _mapping_counts(one, metric_id))
            segment = _grouped_segments(node, grid, (values_key, undefined_key))
            for k, v in node.items():
                if k in (values_key, undefined_key) and isinstance(v, dict):
                    continue  # read above, one entry per key
                walk(v, k, None, id(node), path + (segment(k),))
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v, under, id(node), parent, path)

    walk(result_json, None, None, None)
    by_under: dict[Any, tuple[int, int]] = {}
    families: dict[Any, dict[Any, tuple[int, int]]] = {}
    for (under, parent), by in found.items():
        counts = (max(t[0] for t in by.values()), max(t[1] for t in by.values()))
        families.setdefault(parent, {})[under] = counts
        seen = by_under.get(under, (0, 0))
        by_under[under] = (max(seen[0], counts[0]), max(seen[1], counts[1]))
    return by_under, families


def _read_pairs(path: tuple[Any, ...], grid: dict[str, list[Any]], fits: Any,
                mapping: dict[str, Any] | None) -> frozenset[tuple[str, Any]] | None:
    """The setting a list at ``path`` belongs to (:func:`_path_cells`), its bare value names kept only when ``fits`` says
    the list fits that setting's record (or when there is no record to ask)."""
    pairs = _path_cells(path, grid)
    if pairs and fits is not None and mapping is not None:
        explicit = _path_cells(path, grid, bare=False)
        if explicit != pairs and not fits(pairs, mapping):
            return explicit
    return pairs


def _record_by_setting(recorded_by_cell: dict[str, Any] | None, metric_id: str,
                       grid: dict[str, list[Any]]) -> _named.BySetting:
    """FI's record of ``metric_id`` per setting of ``grid`` (the setting as :func:`_canonicalize_cell` keys it): each value
    with how many trials returned it."""
    from collections import Counter

    out, read = _named.BySetting(), {}
    for key, by_name in (recorded_by_cell or {}).items():
        counts = by_name.get(metric_id) if isinstance(by_name, dict) else None
        cell = _canonicalize_cell(key, grid, read)[0] if counts else None
        if cell is not None:
            # keyed as FI's record keys a value (12 significant digits), so a value is found by its key, not by a search
            mine = out.setdefault(cell, Counter())
            for value, n in counts.items():
                mine[value if isinstance(value, str) else (_tr_value_key(value) or value)] += n
    return out


def _tr_value_key(value: Any) -> str | None:
    from .trial_runner import _value_key

    return _value_key(value)


def _finite(values: list[Any]) -> list[float]:
    return [x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))]


def _union(counters: Any) -> Any:
    """Several settings' counts of one number added up; one setting's own counts as they are."""
    from collections import Counter

    found = list(counters)
    if len(found) == 1:
        return found[0]
    out: Counter = Counter()
    for counts in found:
        out.update(counts)
    return out


def _fits_record(metric_id: str, settings: _named.Settings, record: _named.BySetting) -> Any:
    """``fits(pairs, mapping)`` for :func:`_listed_by_group`: the mapping's values and undefined trials are no more than the
    record of the settings ``pairs`` names holds, and each value is one of theirs."""
    from .trial_runner import _not_among

    def fits(pairs: frozenset[tuple[str, Any]], mapping: dict[str, Any]) -> bool:
        union = _union(settings.named(pairs).among(record))
        have = recorded_counts({metric_id: union}, metric_id) or (0, 0)
        defined, undefined = _mapping_counts(mapping, metric_id)
        if defined > have[0] or undefined > have[1]:
            return False
        listed = mapping.get(f"{metric_id}_values")
        return not _not_among(_finite(listed) if isinstance(listed, list) else [], union)

    return fits


def _listed_counts(result_json: Any, metric_id: str, grid: dict[str, list[Any]], recorded: tuple[int, int],
                   recorded_by_cell: dict[str, Any] | None) -> tuple[int, int, list[str], int, int]:
    """:func:`_listed_counts_detailed` with each excess as the sentence the finding quotes."""
    defined, undefined, records, acc_defined, acc_undefined = _listed_counts_detailed(
        result_json, metric_id, grid, recorded, recorded_by_cell)
    excesses = [f"{r['listed'][0]} value(s) and {r['listed'][1]} undefined for `{r['setting']}` where FI's record has "
                f"{r['recorded'][0]} with a value and {r['recorded'][1]} with none" for r in records]
    return defined, undefined, excesses, acc_defined, acc_undefined


def _listed_counts_detailed(result_json: Any, metric_id: str, grid: dict[str, list[Any]], recorded: tuple[int, int],
                            recorded_by_cell: dict[str, Any] | None) -> tuple[int, int, list[dict[str, Any]], int, int]:
    """``(real values, undefined, excesses, accounted values, accounted undefined)`` of :func:`_account`."""
    a = _account(result_json, metric_id, grid, recorded, recorded_by_cell)
    return a["defined"], a["undefined"], a["excesses"], a["acc_defined"], a["acc_undefined"]


#: The names a printed summary of one setting's trials goes by: the statistic FI can compute itself from its record of
#: those trials (the plain statistical terms, as `core/metric_spec.py` uses them for a `mean` metric), not a name FI invented.
_SUMMARY_NAMES = {"mean": ("mean",), "se": ("se", "sem", "stderr"), "sd": ("sd", "std"), "n": ("n",)}


#: The relative round-off a printed statistic may carry from the arithmetic that produced it (well above a double's).
RECORD_PRECISION = 1e-11

#: How far FI's record of one trial value may be from the value itself, relative to it: the record keeps each value to 12
#: significant digits (:func:`_tr_value_key`, ``%.12g``), at most half a unit in the twelfth digit.
RECORD_ROUNDING = 5e-12


def _record_allowance(printed: float, from_record: float = 0.0) -> float:
    """How far a printed statistic may lie from FI's own and still be FI's number: the precision of FI's record, never
    the digits the analysis chose to print. A mean printed as ``0.05`` stands for 0.05, not for anything from 0.045 to
    0.055 (a nominal level printed beside a setting is not the mean of its trials); a whole number (a count) is exact.
    ``from_record``: how far the statistic computed from FI's record can be from the one computed from the trial values
    themselves (:func:`_record_error`), allowed once: it is already the most any values that FI's record keeps can be
    off, so a printed number beyond it (with the printed arithmetic's own round-off) is no set of those values' statistic.
    It matters when large values cancel (1e11 + 0.1 and -1e11 are kept as 1e11 and -1e11, so their mean 0.05 is
    recomputed as 0; any values kept so have a mean within 0.5 of 0)."""
    own = 0.0 if isinstance(printed, int) else RECORD_PRECISION * abs(float(printed))
    return own + from_record


def _record_error(values: list[tuple[float, int]]) -> dict[str, float]:
    """The most each statistic computed from FI's record of ``values`` (value, how many trials) can differ from the same
    statistic of the trial values themselves, each value being off by at most ``RECORD_ROUNDING`` of its size: the mean by
    the mean of those errors; a standard deviation by their root sum of squares over sqrt(n - 1) (it moves no more than
    the values do); a standard error by that over sqrt(n). A count is exact."""
    n = sum(k for _, k in values)
    if n < 1:
        return {"mean": 0.0, "sd": 0.0, "se": 0.0, "n": 0.0}
    mean = RECORD_ROUNDING * math.fsum(abs(v) * k for v, k in values) / n
    sd = RECORD_ROUNDING * math.sqrt(math.fsum(v * v * k for v, k in values) / (n - 1)) if n > 1 else 0.0
    return {"mean": mean, "sd": sd, "se": sd / math.sqrt(n), "n": 0.0}


def _printed_summaries(result_json: Any, metric_id: str, grid: dict[str, list[Any]]
                       ) -> list[tuple[frozenset[tuple[str, Any]], dict[str, Any], str]]:
    """The summary of ``metric_id`` the analysis prints for one setting, with the setting it names and where it is:
    ``(setting, {"mean": x, "se": y, "sd": z, "n": k}, where)``. A summary is the mapping under the metric's own name beside
    the setting's key (``by_setting`` / ``m=20,pi1=0.05`` / ``power_gain`` / ``{mean, se}``), a number under that name (its
    mean), or ``<metric>_se`` and the like beside it. The setting is read from the key path as a list's is
    (:func:`_path_cells`); a summary that names no setting, or only a part of the grid (the key may stand for one stratum of it),
    is not read here. The metric's name must stand in the very mapping whose key completes the setting, as FI's own
    RESULT_JSON puts it (``<setting>/<metric>``, :func:`core.analysis_frame.result_json`): a mapping under a further key
    inside the setting (``cells/m=20,pi1=0/reference/<metric>``, the reference value printed beside the setting) holds
    that key's quantity, not the summary of the setting's trials, so it is neither held to those trials nor taken as
    them; which key it is does not matter."""
    def number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

    def read(box: Any, siblings: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for stat, names in _SUMMARY_NAMES.items():
            for name in names:
                if isinstance(box, dict) and number(box.get(name)):
                    out[stat] = box[name]
                if number(siblings.get(f"{metric_id}_{name}")):
                    out.setdefault(stat, siblings[f"{metric_id}_{name}"])
        if number(box):
            out.setdefault("mean", box)
        return out

    found: list[tuple[frozenset[tuple[str, Any]], dict[str, Any], str]] = []
    settings = _settings_of(grid)
    once = {a for a in grid if any(v is PER_RUN for v in grid[a])}  # what a run can also give one number for

    def walk(node: Any, path: tuple[Any, ...]) -> None:
        if isinstance(node, dict):
            stats = read(node.get(metric_id), node)
            pairs = _path_cells(path, grid) if stats else None
            if pairs and _path_cells(path[:-1], grid) == pairs:
                pairs = None  # the last key adds nothing to the setting: a quantity of its own beside the setting's
            if pairs:
                one = settings.only(pairs)  # one whole setting: a part of the grid may be a stratum of it the key does not name
                rest = {(a, PER_RUN) for a in once - {a for a, _v in pairs}}
                if one is None and rest:  # a whole setting named by the settings alone, where a run gives one number: that number
                    one = frozenset(pairs | rest)
                    one = one if len(one) == len(grid) and settings.size(one) else None
                if one is not None:
                    found.append((one, stats, "/".join(_segment_text(x) for x in path + (metric_id,))))
            segment = _grouped_segments(node, grid, (f"{metric_id}_values", f"{metric_id}_undefined"))
            for k, v in node.items():
                walk(v, path + (segment(k),))
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v, path)

    walk(result_json, ())
    return found


@dataclass(frozen=True)
class Printed:
    """One number the analysis prints under a result's own name at a place that names a setting (:func:`printed_numbers`)."""

    value: float
    pairs: frozenset[tuple[str, Any]]  # the settings the place names, each with the record's own value
    called: tuple[str, ...]  # the names above it that are no setting: what the numbers of that part of the result are
    path: tuple[Any, ...]  # the keys that lead to it


def _numbered_segments(mapping: dict[str, Any], grid: dict[str, list[Any]], path: tuple[Any, ...], ran_at: Any) -> Any:
    """``segment(key)``: a key of ``mapping`` as a path segment, also when the mapping groups by the numbers of one setting
    without naming it: its keys are
    exactly the values of one setting, and of no other, that ran at all, or that ran at the settings ``path`` names
    (``ran_at``: the varied settings and their values there; ``0.5, 1.5, 3.0``). One key is enough only where the path names a setting and FI ran
    just that value there. Keys that count from 0 or 1 may be an index and are left as they are, and so are the keys under a
    name of a setting, which already says whose they are. The keys are read together once."""
    grouped = _grouped_segments(mapping, grid)

    def numbered_by() -> str | None:
        if path and isinstance(path[-1], str) and _axis_named(path[-1], grid):
            return None
        numbers = [_num(_coerce_number(k)) if isinstance(k, str) else None for k in mapping]
        if any(n is None for n in numbers) or sorted(numbers) in (list(range(len(numbers))), list(range(1, len(numbers) + 1))):
            return None
        pairs = _read_path(path, grid)[0]
        if len(mapping) < 2 and not pairs:
            return None
        axes = [a for a, there in ran_at(pairs or frozenset()).items()
                if any(len(values) == len(mapping) and all(_match_grid_value(k, values) is not _NO_MATCH for k in mapping)
                       for values in (there, grid[a]))]
        return axes[0] if len(axes) == 1 else None

    axis = numbered_by()

    def segment(key: Any) -> Any:
        seg = grouped(key)
        return (GROUPED, axis, _match_grid_value(seg, grid[axis])) if axis is not None and isinstance(seg, str) else seg

    return segment


def printed_numbers(result_json: Any, metric_id: str, grid: dict[str, list[Any]], ran: list[dict[str, Any]]) -> list[Printed]:
    """Every single number the analysis prints under the exact name ``metric_id`` at a place that names a setting of ``grid``
    (each setting's values as FI's record has them; ``ran``: the settings that ran, each a dict of them). The place is read as a list's or a summary's is (:func:`_read_path`),
    and from the row the number stands in (``{"dose": 0.5, "size": 10, "<metric>": 0.2}``, also as columns of one length).
    A number is the entry itself or its ``mean``. The key that holds the number's mapping must itself name a setting: a
    number under a further key (``dose=0.5`` / ``reference`` / ``<metric>``) is that key's quantity."""
    out: list[Printed] = []
    varied = {a: values for a, values in grid.items() if len(values) > 1}
    seen: dict[Any, dict[str, list[Any]]] = {frozenset(): varied}

    def ran_at(pairs: frozenset[tuple[str, Any]]) -> dict[str, list[Any]]:
        """The varied settings ``pairs`` does not name, each with the values that ran with ``pairs``."""
        key = frozenset((a, freeze(v)) for a, v in pairs)
        if key not in seen:
            there = [c for c in ran if all(a in c and _same(c[a], v) for a, v in pairs)]
            named = {a for a, _v in pairs}
            seen[key] = {a: distinct(c[a] for c in there if a in c) for a in varied if a not in named}
        return seen[key]

    def number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

    def row(node: dict[str, Any], i: int | None = None) -> tuple[Any, ...] | None:
        """The settings the row names itself, as segments; ``None`` when it gives one a value that never ran."""
        found: list[Any] = []
        for source in [node, *(v for v in node.values() if isinstance(v, dict) and v and set(v) <= set(grid))]:
            for axis in grid:
                v = source.get(axis)
                if i is not None and source is node and isinstance(v, list):
                    v = v[i] if i < len(v) else None
                if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                    value = _match_grid_value(str(v), grid[axis])
                    if value is _NO_MATCH:
                        return None
                    found.append((GROUPED, axis, value))
        return tuple(found)

    def take(value: Any, path: tuple[Any, ...], own: tuple[Any, ...], keys: tuple[Any, ...]) -> None:
        if isinstance(value, dict) and number(value.get("mean")):
            value, keys = value["mean"], (*keys, "mean")
        if not number(value):
            return
        pairs, called = _read_path(path + own, grid)
        if pairs and (own or _read_path(path[:-1], grid)[0] != pairs):
            out.append(Printed(value, pairs, called, keys))

    def by_setting(node: dict[str, Any], path: tuple[Any, ...], keys: tuple[Any, ...]) -> None:
        """The result's own mapping: its numbers by setting (``<metric>`` / ``dose=0.5`` / 0.2)."""
        segment = _numbered_segments(node, grid, path, ran_at)
        for k, v in node.items():
            seg = (*path, segment(k))
            take(v, seg, (), (*keys, k))
            if isinstance(v, dict):
                by_setting(v, seg, (*keys, k))

    known: dict[int, tuple[Any, ...] | None] = {id(result_json): ()}  # the place of each mapping already read
    inside: dict[int, tuple[tuple[Any, ...], Any] | None] = {}  # per mapping: its place with its own row, and its keys' reading

    def place(above: tuple[tuple[Any, Any], ...], node: Any) -> tuple[Any, ...] | None:
        """The path to ``node`` as segments; ``None`` under a row whose setting never ran. ``above``: the containers over it."""
        if id(node) not in known:
            parent, key = above[-1]
            path = place(above[:-1], parent)
            if path is not None and isinstance(parent, dict):
                if id(parent) not in inside:
                    own = row(parent)
                    at = None if own is None else (*path, *own)
                    inside[id(parent)] = None if at is None else (at, _numbered_segments(parent, grid, at, ran_at))
                read_at = inside[id(parent)]
                path = None if read_at is None else (*read_at[0], read_at[1](key))
            known[id(node)] = path
        return known[id(node)]

    def read(node: dict[str, Any], above: tuple[tuple[Any, Any], ...]) -> None:
        path, own, mine = place(above, node), row(node), node[metric_id]
        if path is None:
            return
        keys = (*(k for _node, k in above), metric_id)
        if isinstance(mine, list):
            if any(isinstance(node.get(a), list) and len(node[a]) == len(mine) for a in grid):
                for i, v in enumerate(mine):
                    if at := row(node, i):
                        take(v, path, at, (*keys, i))
        elif own is not None:
            take(mine, path, own, keys)
            if isinstance(mine, dict):
                by_setting(mine, (*path, *own), keys)

    def walk(node: Any, above: tuple[tuple[Any, Any], ...]) -> None:
        keyed = isinstance(node, dict)
        if keyed and metric_id in node:
            read(node, above)
        for k, v in node.items() if keyed else enumerate(node):
            if isinstance(v, (dict, list)) and not (keyed and k == metric_id):
                walk(v, (*above, (node, k)))

    if isinstance(result_json, (dict, list)):
        walk(result_json, ())
    return out


def _summary_verdict(printed: dict[str, Any], counts: Any) -> str | None:
    """Whether a printed summary of a setting is that setting's own trials: ``None`` when it prints nothing FI can compute
    from its record (no mean), ``""`` when every statistic it prints equals the one FI computes from the record of those
    trials, to the record's own precision (:func:`_record_allowance` with :func:`_record_error`, the precision of the
    recorded values themselves; a rounded print is not FI's number), else the plain
    sentence of the first that does not. ``counts``: value -> how many trials returned it (FI's record of the setting)."""
    values: list[tuple[float, int]] = []
    for key, n in (counts or {}).items():
        try:
            v = float(key)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            values.append((v, int(n)))
    n_trials = sum(n for _, n in values)
    if "mean" not in printed or n_trials < 1:
        return None
    mean = math.fsum(v * n for v, n in values) / n_trials
    mine: dict[str, tuple[float, ...]] = {"mean": (mean,), "n": (float(n_trials),)}
    if n_trials > 1:
        ss = math.fsum(n * (v - mean) ** 2 for v, n in values)
        sd = (math.sqrt(ss / (n_trials - 1)), math.sqrt(ss / n_trials))  # the sample and the population standard deviation
        mine["sd"] = sd
        mine["se"] = tuple(x / math.sqrt(n_trials) for x in sd)
    words = {"mean": "mean", "n": "number of trials", "sd": "standard deviation", "se": "standard error"}
    error = _record_error(values)
    for stat in ("mean", "n", "sd", "se"):
        if stat not in printed or stat not in mine:
            continue
        if not any(abs(float(printed[stat]) - c) <= _record_allowance(printed[stat], error[stat]) for c in mine[stat]):
            return (f"its printed {words[stat]} is {printed[stat]:g}, which is not the {words[stat]} of FI's "
                    f"{n_trials} trial(s) there ({mine[stat][0]:g})")
    return ""


def _summaries_match_record(result_json: Any, metric_id: str, grid: dict[str, list[Any]],
                            recorded_by_cell: dict[str, Any] | None, record: _named.BySetting | None = None) -> bool:
    """Whether the analysis, which prints no per-trial list of ``metric_id``, prints at EVERY setting where FI's record holds
    trials of it a mean that equals the mean of those trials (:func:`_summary_verdict`, to the precision
    of FI's record), and no setting owes undefined trials the summary cannot show. Such a mean is FI's own number (a summary the frame
    computes from the record, or one the analysis derives from it), checked against the trials themselves: the claim is
    backed without a list to count. A setting with no printed mean, a different one, or undefined trials owed, is not.
    ``record``: :func:`_record_by_setting`, where the caller has it."""
    if record is None:
        record = _record_by_setting(recorded_by_cell, metric_id, grid) if recorded_by_cell and grid else _named.BySetting()
    owing = {cell for cell, counts in record.items() if (recorded_counts({metric_id: counts}, metric_id) or (0, 0))[0]}
    if not owing:
        return False
    backed: set[frozenset[tuple[str, Any]]] = set()
    for cell, stats, _where in _printed_summaries(result_json, metric_id, grid):
        verdict = _summary_verdict(stats, record[cell]) if cell in owing else None
        if verdict:
            return False  # a printed mean that is not that setting's own trials
        if verdict == "":
            backed.add(cell)
    if backed != owing:
        return False
    return not any((recorded_counts({metric_id: record[c]}, metric_id) or (0, 0))[1] for c in owing)


def _account(result_json: Any, metric_id: str, grid: dict[str, list[Any]], recorded: tuple[int, int],
             recorded_by_cell: dict[str, Any] | None, lists: Any = None) -> dict[str, Any]:
    """What the analysis accounts for of ``metric_id``, counting ONE representation of the trials:

    * ``defined`` / ``undefined``: the values and undefined trials of the larger of the per-setting and pooled copies;
      ``acc_defined`` / ``acc_undefined`` the same, or the keys side by side in one mapping added up when that is more;
    * ``excesses``: each setting the analysis lists more under than FI's record of that setting holds
      (``{"setting", "listed": (values, undefined), "recorded": (values, undefined)}``), checked for every list placed at a
      setting, the copies too;
    * ``short``: each setting the per-setting copy lists fewer under than it owes, a setting with no list at all among
      them (``{"setting", "listed", "recorded", "owed"}``);
    * ``values_complete`` / ``undefined_complete``: whether every value, and every undefined trial owed, is accounted for
      by one representation at least: the per-setting copy with no setting short, the largest pooled list, or the keys
      side by side added up. The two are judged apart, since an analysis may give the values per setting and the undefined
      trials as one count;
    * ``record``: FI's record of the metric per setting (:func:`_record_by_setting`), read once.

    ``lists``: what :func:`_attribute` says of the result, where the caller has it.

    Lists sitting under a setting's key (``load=1.5,N=500``, a part of the setting such as ``load=1.5``, or a path that names
    it) are the per-setting copy: each setting is counted once, the most specific list for it first (one setting before a
    part of the grid), never the sum of two. When FI keeps its record per setting the account is exact: a setting owes
    every trial with a value, and every trial with none where some trial of it has a value; where not one trial has a
    value (power where there is no effect) its undefined trials are allowed, never owed, and never stand in for another
    setting's. With no per-setting record the totals are held to FI's pooled record. Lists sitting anywhere else are pooled
    copies: never added to the per-setting ones or to each other (the largest stands for them).

    Keys side by side in one mapping that the grid cannot read as settings (``"1"``, ``"2"``, a setting's own name) are
    parts of one report, like the rows of one table: they add up as a representation of their own. They are never held to
    the upper bound as a sum, since a pooled copy may sit beside them; each one alone still is."""
    settings = _settings_of(grid or {})
    record = _record_by_setting(recorded_by_cell, metric_id, grid) if recorded_by_cell and grid else _named.BySetting()
    counted = {cell: recorded_counts({metric_id: counts}, metric_id) or (0, 0) for cell, counts in record.items()}
    fits = _fits_record(metric_id, settings, record) if record else None
    derived = (lists or _attribute(result_json, metric_id, grid, recorded_by_cell))[2] if record else set()
    groups, families = _listed_by_group(result_json, metric_id, grid, fits, derived)

    def cells_of(under: Any) -> _named.Named | None:
        if isinstance(under, tuple) and len(under) == 2 and under[0] == "cells":
            return settings.named(under[1])
        return _fragment_cells(under, grid, settings) if grid and isinstance(under, str) else None

    def label(under: Any) -> str:
        if isinstance(under, tuple) and len(under) == 2 and under[0] == "cells":
            return ",".join(f"{a}={v}" for a, v in sorted(under[1], key=lambda p: list(grid).index(p[0])) if v is not PER_RUN)
        return str(under)

    def held(each: list[tuple[int, int]]) -> tuple[int, int]:
        """How many trials with a value, and with none, FI's record holds at settings with these counts."""
        return sum(d for d, _ in each), sum(u for _, u in each)

    def owed(each: list[tuple[int, int]]) -> tuple[int, int]:
        return sum(d for d, _ in each), sum(u for d, u in each if d > 0)

    strata: list[tuple[Any, _named.Named, tuple[int, int]]] = []
    pooled = [0, 0]
    excesses: list[dict[str, Any]] = []
    short: list[dict[str, Any]] = []
    for under, counts in groups.items():
        cells = cells_of(under)
        if cells:
            strata.append((under, cells, counts))
        else:
            pooled = [max(pooled[0], counts[0]), max(pooled[1], counts[1])]
    accepted = _named.Places(settings)
    per_setting = [0, 0]
    for under, cells, counts in sorted(strata, key=lambda t: (t[1].size, -(t[2][0] + t[2][1]))):
        there = [counted[c] for c in record.at(cells)]
        if recorded_by_cell:
            have_value, have_none = held(there)
            if counts[0] > have_value or counts[1] > have_none or counts[0] + counts[1] > have_value + have_none:
                excesses.append({"setting": label(under), "listed": (counts[0], counts[1]),
                                 "recorded": (have_value, have_none)})
        if accepted.shares(cells):
            continue  # the same trials already counted under another key
        accepted.add(cells)
        per_setting = [per_setting[0] + counts[0], per_setting[1] + counts[1]]
        if record:
            want = owed(there)
            if counts[0] < want[0] or counts[1] < want[1]:
                short.append({"setting": label(under), "listed": (counts[0], counts[1]),
                              "recorded": held(there), "owed": want, "one": cells.only()})
    for cell in sorted((c for c in record if c not in accepted), key=lambda c: label(("cells", c))):
        want = owed([counted[cell]])
        if want[0] or want[1]:
            short.append({"setting": label(("cells", cell)), "listed": (0, 0), "recorded": counted[cell], "owed": want,
                          "one": cell})
    # A setting whose per-trial list the analysis did not print but whose summary it did: that summary is held to the same
    # statistics computed from FI's own record of the setting's trials. Equal (to the record's own precision) and no
    # undefined trial owed: the analysis used these trials, so the setting is accounted for. Different: a real disagreement,
    # kept, and said. No summary: the setting stays short as before.
    summarised = 0
    if short and record:
        summaries: dict[Any, list[dict[str, Any]]] = {}
        for one, stats, _where in _printed_summaries(result_json, metric_id, grid):
            summaries.setdefault(one, []).append(stats)
        kept: list[dict[str, Any]] = []
        for entry in short:
            one = entry["one"]
            verdicts = [_summary_verdict(stats, record.get(one))
                        for stats in (summaries.get(one) or () if one is not None else ())]
            verdicts = [v for v in verdicts if v is not None]
            wrong = next((v for v in verdicts if v), None)
            if wrong:
                entry["differs"] = wrong
            elif verdicts and not entry["owed"][1]:
                summarised += 1
                continue
            kept.append(entry)
        short = kept
    for entry in short:
        entry.pop("one", None)
    defined, undefined = max(per_setting[0], pooled[0]), max(per_setting[1], pooled[1])
    side_by_side = (0, 0)
    for members in families.values():
        parts = [c for under, c in members.items() if not cells_of(under)]
        total = (sum(c[0] for c in parts), sum(c[1] for c in parts))
        if parts and (total[0] > recorded[0] or total[1] > recorded[1]):
            # Parts of one report are disjoint trials of FI's record, so they cannot add up to more than it holds: a sum
            # above the record means the keys repeat the same trials (a copy under two names), and the largest part
            # stands for them. Decided by FI's own count, never by comparing the values.
            total = max(parts, key=lambda c: c[0] + c[1])
        if total[0] + total[1] > side_by_side[0] + side_by_side[1]:
            side_by_side = total
    acc = (defined, undefined)
    if side_by_side[0] + side_by_side[1] > defined + undefined:
        acc = side_by_side
    owed_total = (recorded[0], owed(list(counted.values()))[1] if record else recorded[1])

    def complete(i: int) -> bool:
        if record and (strata or summarised) and not any(s["listed"][i] < s["owed"][i] for s in short):
            return True
        if not record and per_setting[i] >= owed_total[i]:
            return True
        return pooled[i] >= owed_total[i] or side_by_side[i] >= owed_total[i]

    return {"record": record, "defined": defined, "undefined": undefined, "excesses": excesses, "acc_defined": acc[0],
            "acc_undefined": acc[1], "short": short, "owed": owed_total,
            "values_complete": complete(0), "undefined_complete": complete(1)}


def _lists_with_paths(result_json: Any, metric_id: str, grid: dict[str, list[Any]]) -> list[tuple[str, tuple[Any, ...], list[Any]]]:
    """Each ``<metric_id>_values`` list with where it is and its key path (a key of a mapping grouping by one factor as
    :data:`GROUPED`): ``(where, path, values)``."""
    values_key = f"{metric_id}_values"
    out: list[tuple[str, tuple[Any, ...], list[Any]]] = []

    def walk(node: Any, path: tuple[Any, ...]) -> None:
        if isinstance(node, dict):
            listed = node.get(values_key)
            if isinstance(listed, list):
                out.append(("/".join(_segment_text(s) for s in path + (values_key,)), path, listed))
            elif isinstance(listed, dict):
                for key, value in listed.items():
                    if isinstance(value, list):
                        out.append(("/".join(_segment_text(s) for s in path + (values_key, key)), path + (key,), value))
            segment = _grouped_segments(node, grid, (values_key, f"{metric_id}_undefined"))
            for k, v in node.items():
                if k != values_key:
                    walk(v, path + (segment(k),))
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v, path)

    walk(result_json, ())
    return out


def _segment_text(segment: Any) -> str:
    return str(segment[2]) if isinstance(segment, tuple) and len(segment) == 3 and segment[0] == GROUPED else str(segment)


def _defined_count(counts: Any) -> int:
    return (recorded_counts({"x": counts}, "x") or (0, 0))[0]


def _attribute(result_json: Any, metric_id: str, grid: dict[str, list[Any]],
               recorded_by_cell: dict[str, Any] | None) -> tuple[list[Finding], list[str], set[int]]:
    """Each ``<metric_id>_values`` list held to the trials of the setting its key path names: ``(fabricated findings,
    notes for run.log, the ids of the lists derived from the record)``.

    * A list is that setting's trials when every value is one of them.
    * A key that is only a value's name (``stats/benjamini_hochberg``, or ``by_method/benjamini_hochberg`` beside a key
      such as ``notes``) names that value: the list must be its trials, never the coarser setting's, unless it is
      exactly the coarser setting's whole record (a summary over every procedure under ``summary/mean``).
    * A list whose values are, at its setting, every one of another recorded output's (the one a key on its path names,
      or the only one that holds them all) is that output's, printed under the wrong name: a note for run.log, not a
      finding (r13's probe printed ``x1_power``'s values as ``power_values``). The same output's values of another
      setting or procedure stay fabricated.
    * A list whose every value is one of that setting's recorded values, some given more often than the trials gave them
      (a bootstrap resample, a subset given twice), is derived from the record: never fabricated, and never counted as
      the trials (:func:`_listed_by_group`), so one standing in for a setting's list leaves that setting short. One that
      is exactly another setting's or procedure's whole record is that one's values, and stays fabricated. A list that
      names no setting is held the same way to the record of every setting.
    * Anything else is numbers that setting never produced: fabricated. Values no trial of ``metric_id`` produced at any
      setting are :func:`core.trial_runner.reported_values_not_run`'s to tell, and are not told twice."""
    from collections import Counter

    from .trial_runner import _FLOAT32, _FLOAT32_TINY, _as_float, _half_step, _not_among, drawn_from, held_as, pooled

    listed = _lists_with_paths(result_json, metric_id, grid) if recorded_by_cell and grid else []
    record = _record_by_setting(recorded_by_cell, metric_id, grid) if listed else _named.BySetting()
    if not record:
        return [], [], set()
    everywhere = pooled(recorded_by_cell or {})
    records: dict[str, _named.BySetting] = {metric_id: record}
    of_places: dict[tuple[str, frozenset[tuple[str, Any]]], Any] = {}
    same: list[tuple[Any, list[Any]]] = []
    by_value: list[tuple[float, int]] = []

    def at(name: str, pairs: frozenset[tuple[str, Any]] | None) -> Counter:
        if name not in records:
            records[name] = _record_by_setting(recorded_by_cell, name, grid)
        where = (name, pairs or frozenset())
        if where not in of_places:
            mine = records[name]
            of_places[where] = _union(mine[c] for c in mine.with_values(where[1]))
        return of_places[where]

    def setting(pairs: frozenset[tuple[str, Any]] | None) -> str:
        return ",".join(f"{a}={v}" for a, v in sorted(pairs or (), key=lambda p: list(grid).index(p[0]))) or "every setting"

    def another_whole_record(numbers: list[float], full: frozenset[tuple[str, Any]] | None) -> bool:
        """Whether ``numbers`` are exactly what one setting that ``full`` does not name recorded."""
        return full is not None and any(
            len(numbers) == _defined_count(counts) and not _not_among(numbers, counts) and any(not full <= cell for cell in cells)
            for counts, cells in whole_records(numbers))

    def whole_records(numbers: list[float]) -> Any:
        """The settings' records that can hold ``numbers`` (one of their values is near the most precise of them), each with
        the settings that recorded just that: found by the value, not by going through every setting."""
        if not by_value:
            alike: dict[Any, tuple[Any, list[Any]]] = {}
            for cell, counts in record.items():
                alike.setdefault(frozenset(counts.items()), (counts, []))[1].append(cell)
            same.extend(alike.values())
            by_value.extend(sorted((f, i) for i, (counts, _cells) in enumerate(same) for k in counts
                                   if math.isfinite(f := _as_float(k))))
        x = min(numbers, key=_half_step)
        reach = max(_half_step(x), 2 * _FLOAT32 * abs(x), _FLOAT32_TINY) * (1 + 1e-6)
        first, last = bisect.bisect_left(by_value, (x - reach, -1)), bisect.bisect_right(by_value, (x + reach, len(same)))
        return [same[i] for i in sorted({i for _f, i in by_value[first:last]})]

    findings: list[Finding] = []
    notes: list[str] = []
    derived: set[int] = set()
    for where, path, values in listed:
        numbers = _finite(values)
        if not numbers:
            continue
        keys = [s for s in path if isinstance(s, str)]
        named = next((k for k in reversed(keys) if k != metric_id and k in everywhere), None)
        full, firm = _path_cells(path, grid), _path_cells(path, grid, bare=False)
        if full is None and named is None:
            # a list that names no setting: pooled, judged over all settings by trial_runner; one drawn from them is derived
            mine = everywhere.get(metric_id) or Counter()
            if _not_among(numbers, mine) and drawn_from(numbers, mine):
                derived.add(id(values))
            continue
        own = at(metric_id, full)
        if not _not_among(numbers, own):
            continue
        if full != firm and named is None:
            coarse = at(metric_id, firm)
            if len(numbers) == _defined_count(coarse) and not _not_among(numbers, coarse):
                continue  # the coarser setting's whole record under a value's name: a summary over all of it
        # Another recorded output's values at this setting (the one a key on the path names, or the only one that holds
        # them all): that output, printed under the wrong name. Another setting's values of it are not.
        candidates = [named] if named else [o for o in everywhere if o != metric_id]
        holds = [o for o in candidates if not _not_among(numbers, at(o, full))]
        if len(holds) == 1:
            notes.append(f"`{where}` holds `{holds[0]}`'s values at `{setting(full)}`, not `{metric_id}`'s: FI counts it "
                         f"as `{holds[0]}`")
            continue
        if drawn_from(numbers, own) and not another_whole_record(numbers, full):
            derived.add(id(values))  # drawn from this setting's record (a resample): derived, not counted as its trials
            continue
        told = (len(_not_among(numbers, everywhere.get(metric_id) or Counter()))
                if held_as(metric_id, values, everywhere, keys) == metric_id else 0)
        here = len(_not_among(numbers, own))
        if here > told:
            findings.append(fabricated(
                f"the analysis reports `{where}` as `{metric_id}` at `{setting(full)}`, but {here - told} of its "
                f"{len(numbers)} value(s) are not that setting's trials (they are another setting's or another "
                "procedure's): the list under a setting must be that setting's own values from FI_TRIALS"))
    return findings, notes, derived


def _once(kept: dict[Any, Any], key: Any, work: Any) -> Any:
    """``work()``, done the first time and kept in ``kept`` under ``key``."""
    if key not in kept:
        kept[key] = work()
    return kept[key]


def relabelled(protocol: dict[str, Any] | None, result_json: Any, recorded_by_cell: dict[str, Any] | None,
               kept: dict[Any, Any] | None = None) -> list[str]:
    """The lists of the protocol's metrics that hold another recorded output's values at their setting, each in a
    sentence for run.log (:func:`_attribute`): counted as that output, not as numbers never produced. ``kept``: see
    :func:`problems`."""
    protocol = protocol if isinstance(protocol, dict) else {}
    kept = {} if kept is None else kept
    out: list[str] = []
    if result_json is None or not recorded_by_cell:
        return out
    for spec in protocol.get("metrics") or []:
        if isinstance(spec, dict) and spec.get("id") and not spec.get("given"):
            metric = str(spec["id"])
            mgrid = _once(kept, ("grid", metric), lambda: _ReadGrid(metric_grid(protocol, metric, recorded_by_cell)))
            out.extend(_once(kept, ("lists", metric), lambda: _attribute(result_json, metric, mgrid, recorded_by_cell))[1])
    return out


def recorded_counts(recorded: dict[str, Any] | None, metric_id: str) -> tuple[int, int] | None:
    """``(trials with a value, trials with none)`` for ``metric_id`` in FI's own record of the trials (``recorded``: each
    name run_trial returned, with a count per value, as :func:`core.trial_runner.pooled` gives it), or ``None`` when no
    trial returned that name. A trial whose measurement does not exist (NaN, infinite) returned the name too: it is in
    the second number, never left out."""
    counts = (recorded or {}).get(metric_id)
    if not counts:
        return None
    defined = undefined = 0
    for key, n in counts.items():
        try:
            finite = math.isfinite(float(key))
        except (TypeError, ValueError):
            finite = False
        if finite:
            defined += int(n)
        else:
            undefined += int(n)
    return defined, undefined


def derived_metrics(protocol: dict[str, Any] | None, recorded: dict[str, Any] | None) -> list[str]:
    """The ids of the protocol's `mean` metrics (not `given` a subset) that no trial returned under that name: the analysis
    derives them from the trials (a quantity per setting, a fit across settings, a time), so the trials hold no per-trial
    list of them for a count to be checked against. Empty when FI keeps no record of the trials."""
    if not isinstance(protocol, dict) or not recorded:
        return []
    return [str(m["id"]) for m in protocol.get("metrics") or []
            if isinstance(m, dict) and m.get("kind") == "mean" and m.get("id") and not m.get("given")
            and recorded_counts(recorded, str(m["id"])) is None]


#: What the values of a mean over a subset of the trials may be, said the same way by the check and the repair.
DERIVED = (
    "Each value in a `<metric>_values` list is one trial's own value as FI_TRIALS holds it for that stratum's settings, "
    "or that value divided by the trial's own size setting (an axis such as N: a queue length divided by N is a "
    "fraction), as computed, not rounded."
)

#: What fixes a mean over a subset of the trials reported for too few settings for FI to vouch for its count.
PARTIAL = (
    "Report every setting of the grid as its own stratum (keyed like `load=1.5,N=500`, with `{given}_count`, "
    "`{given}_total` and the values), or have run_trial return `{given}` as 1 or 0 for each trial so FI can count the "
    "subset itself; a headline setting can still be named in the summary."
)

#: How a stratified result is laid out, said the same way to the plan, the analysis and every repair.
NESTING = (
    "A result reported per setting or per group of settings (a stratum) puts each stratum's numbers in a mapping of its "
    "own, keyed like `load=1.5` (or `load=1.5,N=500`), with the metric's own names inside it (`p_overload_count`, "
    "`p_overload_total`, `<metric>_values`), never the stratum inside the name (`p_overload_load_1_5_count`)."
)


def _fragment_cells(key: Any, grid: dict[str, list[Any]], settings: _named.Settings | None = None) -> _named.Named | None:
    """The protocol's settings a stratum key names: ``"load=1.5"`` is every setting with load = 1.5, ``"load=1.5,N=500"``
    one setting. ``None`` when the key is not ``axis=value[,...]`` over the grid's own axes and values."""
    fixed = _key_pairs(key, grid)
    return (settings or _settings_of(grid)).named(fixed) if fixed else None


def _mappings_with(result_json: Any, key: str) -> list[tuple[Any, dict[str, Any]]]:
    """``(the key the mapping sits under, the mapping)`` for every mapping in ``result_json`` holding a list under
    ``key``; the top level sits under ``None``."""
    out: list[tuple[Any, dict[str, Any]]] = []

    def walk(node: Any, under: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get(key), list):
                out.append((under, node))
            for k, v in node.items():
                walk(v, k)
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v, under)

    walk(result_json, None)
    return out


def _suffixed_keys(result_json: Any, stem: str, tail: str) -> list[str]:
    """Keys like ``p_overload_load_1_5_count`` for ``stem="p_overload"``, ``tail="count"``: a stratum written into the
    name instead of a mapping of its own."""
    pattern = re.compile(rf"^{re.escape(stem)}_(.+)_{re.escape(tail)}$")
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str) and pattern.match(k) and (
                        isinstance(v, list) if tail == "values" else isinstance(v, (int, float))):
                    found.append(k)
                walk(v)
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v)

    walk(result_json)
    return found


def _suffixed_pairs(result_json: Any, metric: str) -> list[tuple[str, dict[str, Any]]]:
    """``(suffix, the mapping)`` for each ``<metric>_<suffix>_values`` list in ``result_json``."""
    pattern = re.compile(rf"^{re.escape(metric)}_(.+)_values$")
    out: list[tuple[str, dict[str, Any]]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                m = pattern.match(k) if isinstance(k, str) else None
                if m and isinstance(v, list):
                    out.append((m.group(1), node))
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v)

    walk(result_json)
    return out


def _ok_per_cell(manifest: dict[str, Any], grid: dict[str, list[Any]]) -> _named.BySetting:
    out = _named.BySetting()
    successful = manifest.get("successful_per_cell")
    for key, n in (successful.items() if isinstance(successful, dict) else []):
        cell, _why = _canonicalize_cell(key, grid)
        if cell is not None and _num(n) is not None:
            out[cell] = out.get(cell, 0.0) + float(_num(n))
    return out


def _stratum_cells(key: Any, grid: dict[str, list[Any]], settings: _named.Settings | None = None
                   ) -> tuple[_named.Named | None, str | None]:
    """``(the grid settings a stratum key names, why it names none)``. A key that is not ``axis=value`` at all is no
    stratum (``(None, None)``); one that is, but names an axis or a value the grid does not have, is a stratum that
    cannot be placed (``(None, why)``)."""
    parsed = _parse_cell(key)
    if not parsed:
        return None, None
    if not set(parsed) <= set(grid):
        extra = sorted(set(parsed) - set(grid))
        return None, f"the stratum `{key}` names {', '.join(extra)}, which the protocol's grid does not have"
    cells = _fragment_cells(key, grid, settings)
    if not cells:
        return None, ("the stratum `" + str(key) + "` names a value the protocol's grid does not have ("
                      + "; ".join(f"{axis}: {_fmt(list(vals))}" for axis, vals in grid.items()) + ")")
    return cells, None


def _values_of(mapping: dict[str, Any], metric: str) -> list[Any]:
    """The per-trial entries of ``<metric>_values``: numbers, and ``null`` for a trial whose value is undefined (a
    diverged run reports null, never a clamped number): each is one trial of the subset."""
    return [x for x in mapping.get(f"{metric}_values") or []
            if x is None or (isinstance(x, (int, float)) and not isinstance(x, bool))]


def _given_findings(
    metric: str, given: str, grid: dict[str, list[Any]], manifest: dict[str, Any], result_json: Any,
    expected_total: float, *, trial_mode: bool,
) -> list[tuple[str, bool]]:
    """Findings for a mean over the trials a proportion counts (``given``). Every mapping holding ``<metric>_values``
    must hold ``<given>_count`` too, and exactly that many entries (``null`` for a trial whose value is undefined
    counts: it is one of the subset). A mapping keyed by a stratum of the grid (``load=1.5``) also needs
    ``<given>_total``, equal to FI's own count of the trials that ran in those settings, and a count no larger than it.
    A key shaped like a stratum that the grid does not have is a problem. Mappings that name no stratum are read
    together as before: their totals must account for the trials the manifest reports."""
    out: list[tuple[str, bool]] = []
    ok = _ok_per_cell(manifest, grid)
    settings = _settings_of(grid)
    placed: list[tuple[Any, _named.Named, float]] = []
    loose = False
    for under, mapping in _mappings_with(result_json, f"{metric}_values"):
        where = f"`{under}`" if under is not None else "the top level"
        values = _values_of(mapping, metric)
        count, count_why = _whole(mapping.get(f"{given}_count"))
        total, total_why = _whole(mapping.get(f"{given}_total"))
        bad = [f"`{given}_{name}` {why}" for name, why in (("count", count_why), ("total", total_why)) if why]
        if bad:
            out.append((f"at {where}, " + "; ".join(bad) + ": a count of trials is a whole number, never rounded", True))
            continue
        if count is None:
            out.append((
                f"the metric `{metric}` is a mean over the trials `{given}` counts, and its values at {where} have no "
                f"`{given}_count` beside them, so the subset they average cannot be counted. {NESTING}",
                True,
            ))
            continue
        if len(values) != count:
            out.append((
                f"at {where}, `{metric}_values` lists {len(values)} trial(s) but `{given}_count` says {count:g}: a "
                f"mean over the trials `{given}` counts lists exactly those trials (a trial whose value is undefined "
                "as null)",
                trial_mode,
            ))
        if total is not None and count > total:
            out.append((f"at {where}, `{given}_count` ({count:g}) is larger than `{given}_total` ({total:g})", True))
        cells, why = _stratum_cells(under, grid, settings) if under is not None else (None, None)
        if why:
            out.append((f"{why}: key each stratum by the grid's own axes and values. {NESTING}", True))
            continue
        if not cells:
            loose = True
            continue
        if total is None:
            out.append((
                f"the stratum `{under}` gives `{given}_count` but no `{given}_total`, so how many trials it covers "
                f"cannot be checked. {NESTING}",
                True,
            ))
            continue
        ran = sum(cells.among(ok))
        if ok and total != ran:
            out.append((
                f"at `{under}`, `{given}_total` says {total:g} trial(s), but FI ran {ran:g} successful trial(s) in those "
                "settings: a stratum counts every trial FI_TRIALS holds for its own settings, and only those",
                trial_mode,
            ))
        placed.append((under, cells, count))
    # A stratum written into the name: its list is still held to the count written beside it the same way.
    for suffix, holder in _suffixed_pairs(result_json, metric):
        values = _values_of({f"{metric}_values": holder[f"{metric}_{suffix}_values"]}, metric)
        count, count_why = _whole(holder.get(f"{given}_{suffix}_count"))
        if count_why:
            out.append((f"`{given}_{suffix}_count` {count_why}: a count of trials is a whole number, never rounded", True))
        elif count is None:
            out.append((
                f"`{metric}_{suffix}_values` has no `{given}_{suffix}_count` beside it, so the subset it averages "
                f"cannot be counted. {NESTING}",
                True,
            ))
        elif len(values) != count:
            out.append((
                f"`{metric}_{suffix}_values` lists {len(values)} trial(s) but `{given}_{suffix}_count` says {count:g}: "
                f"a mean over the trials `{given}` counts lists exactly those trials",
                trial_mode,
            ))
    if placed and not trial_mode and not out:
        # FI ran no trials here: nothing but the totals backs the strata. Main's floor still applies to them.
        union = _named.Places(settings)
        for _key, cells, _count in placed:
            union.add(cells)
        covered = sum(n for c, n in ok.items() if c in union)
        if ok and covered < expected_total * 0.5:
            out.append((
                f"`{metric}` is reported for settings holding {covered:g} of the {expected_total:g} successful trials: "
                "the claimed trial count is not backed by the data the analysis actually used. "
                + PARTIAL.format(given=given),
                False,
            ))
    # A stratum that contains another cannot count fewer successes than it.
    places, at_place = _named.Places(settings), {}
    for i, (_key, cells, _count) in enumerate(placed):
        places.add(cells)
        at_place.setdefault(cells.pairs, []).append(i)
    for big_key, big_cells, big_count in placed:
        for i in sorted({i for pairs in places.agreeing(big_cells.pairs) for i in at_place[pairs]}):
            small_key, small_cells, small_count = placed[i]
            if small_count > big_count and small_cells.inside(big_cells):
                out.append((
                    f"the stratum `{big_key}` counts {big_count:g} `{given}` trial(s), fewer than `{small_key}` inside "
                    f"it ({small_count:g})",
                    True,
                ))
    if loose and not out:
        # What names no stratum is read as a whole, as before: it must account for the trials the manifest reports.
        given_total = _total_counts_reported(
            [m for u, m in _mappings_with(result_json, f"{metric}_values")
             if u is None or _stratum_cells(u, grid, settings)[0] is None],
            f"{given}_total", beside=f"{metric}_values")
        if given_total < expected_total * 0.5:
            out.append((
                f"the manifest reports {expected_total:g} successful trial(s) in total, but `{given}`, the proportion "
                f"`{metric}` is a mean over, counts only {given_total:g} trial(s) in its `{given}_total` where no stratum "
                "is named — the claimed trial count is not backed by the data the analysis actually used. If the "
                f"result is reported for some strata only, say which: {NESTING}",
                trial_mode,
            ))
    return out


def strata_coverage(protocol: dict[str, Any] | None, result_json: Any) -> list[str]:
    """For each mean over the trials a proportion counts that is reported per stratum, how many of the protocol's
    settings its strata cover when that is fewer than all: a result for some strata only is allowed, and said."""
    if not isinstance(protocol, dict) or result_json is None:
        return []
    grid = _search.study_grid(protocol)
    if not grid:
        return []
    settings = _settings_of(grid)
    everything = settings.named().size
    out: list[str] = []
    for spec in protocol.get("metrics") or []:
        if not isinstance(spec, dict) or spec.get("kind") != "mean" or not spec.get("given") or not spec.get("id"):
            continue
        named = [cells.pairs for under, _mapping in _mappings_with(result_json, f"{spec['id']}_values")
                 if under is not None and (cells := _fragment_cells(under, grid, settings))]
        covered = settings.size_together(named)
        if named and covered < everything:
            out.append(
                f"`{spec['id']}` is reported for {covered} of the protocol's {everything} settings, so it "
                "describes those settings only, not the whole design"
            )
    return out


def metric_grid(protocol: dict[str, Any] | None, metric: str,
                recorded_by_cell: dict[str, Any] | None) -> dict[str, list[Any]]:
    """The settings ``metric`` is recorded over: the protocol's grid, and, for a number each run gives per value of what it
    compares inside it (``protocol.in_each_run``; FI keeps it under the value's own key, core/in_run.py), those values too.
    A number per run is counted once per run, a number per value once per value: never one as the other. A metric that is
    given per value at some settings and once per run at others is owed both ways (:data:`PER_RUN`)."""
    protocol = protocol if isinstance(protocol, dict) else {}
    grid = _search.study_grid(protocol)
    inside = protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else {}
    if not inside:
        return grid
    # The values a run is compared over are not all recorded under every number: a fit per temperature is kept under
    # ``temperature_K=...`` alone, a number per estimator under ``estimator=...`` alone. The metric is owed over the
    # axes FI's own record keeps it under, read from the keys that hold it, never over every axis the study lists.
    held: set[tuple[str, ...]] = set()  # the axes of the settings of FI's record that hold the metric
    for key, by_name in (recorded_by_cell or {}).items():
        if (by_name or {}).get(metric) and (parsed := _parse_cell(key)):
            held.add(tuple(parsed))
    kept = [a for a in inside if any(a in axes for axes in held)]
    if kept:
        return _search.with_everywhere(grid, {a: [*inside[a], *([PER_RUN] if any(a not in axes for axes in held) else [])]
                                              for a in kept})
    return grid


def _metric_record(protocol: dict[str, Any] | None, metric: str, recorded: dict[str, Any] | None,
                   recorded_by_cell: dict[str, Any] | None, copied: dict[str, list[str]] | None
                   ) -> tuple[dict[str, list[Any]], dict[str, Any] | None, dict[str, Any] | None]:
    """``(settings, pooled record, record per setting)`` of ``metric`` as its values are owed: :func:`metric_grid` and FI's
    record, without each setting ``copied`` names for it. A setting is copied for a metric when FI's record holds the same
    value, trial by trial, at every value of the setting (core/trial_runner.py::copied_settings): the trials there are one
    measurement written down once per value, so one copy is owed, not one per value."""
    from collections import Counter

    grid = metric_grid(protocol, metric, recorded_by_cell)
    axes = [a for a in (copied or {}).get(metric) or [] if a in grid]
    if not axes or not recorded_by_cell:
        return grid, recorded, recorded_by_cell
    first = {a: str(grid[a][0]) for a in axes}
    kept: dict[str, Any] = {}
    for key, by_name in recorded_by_cell.items():
        parsed = _parse_cell(key)
        if parsed is None:
            kept[key] = by_name
            continue
        if metric not in by_name:
            continue
        if any(a in parsed and _cell_value_text(parsed[a]) != _cell_value_text(first[a]) for a in axes):
            continue
        rest = ",".join(f"{a}={v}" for a, v in parsed.items() if a not in axes)
        kept.setdefault(rest, {})[metric] = by_name[metric]
    pooled: dict[str, Any] = {}
    for by_name in kept.values():
        for name, counts in by_name.items():
            pooled.setdefault(name, Counter()).update(counts)
    return {a: v for a, v in grid.items() if a not in axes}, {**(recorded or {}), metric: pooled.get(metric, Counter())}, kept


def _without_settings(result_json: Any, axes: list[str]) -> Any:
    """``result_json`` with each copied setting taken out of the keys that name a setting in FI's own form
    (``m=10,procedure=one`` -> ``m=10``), so a list the analysis printed per value of the setting is placed at the setting
    it belongs to when one copy is owed. Two keys that become one keep the first (they hold the same copies; what is more
    than the record holds is judged on the whole record)."""
    if isinstance(result_json, list):
        return [_without_settings(v, axes) for v in result_json]
    if not isinstance(result_json, dict):
        return result_json
    out: dict[Any, Any] = {}
    for key, value in result_json.items():
        parsed = _parse_cell(key)
        if parsed and any(a in parsed for a in axes):
            key = ",".join(f"{a}={v}" for a, v in parsed.items() if a not in axes)
        if key not in out:
            out[key] = _without_settings(value, axes)
    return out


def _one_copy(protocol: dict[str, Any], metric: str, recorded: dict[str, Any] | None, recorded_by_cell: dict[str, Any] | None,
              copied: dict[str, list[str]], result_json: Any) -> tuple[Any, Any, Any, Any]:
    """:func:`_metric_record`, and the result without the copied settings (:func:`_without_settings`)."""
    grid, pooled, by_cell = _metric_record(protocol, metric, recorded, recorded_by_cell, copied)
    return _ReadGrid(grid), pooled, by_cell, _without_settings(result_json, copied[metric])


def _within_record(result_json: Any, metric: str, recorded: Any) -> bool:
    """Whether every ``<metric>_values`` list the analysis prints, added up, is no more than FI's whole record holds (every
    copy counted): one copy, or a copy per value, is within it; the record's values listed three times are not, and are
    then held to the whole record as before."""
    whole = recorded_counts(recorded, metric)
    return whole is None or _total_values_reported(result_json, metric) <= whole[0] + whole[1]


def _cell_value_text(value: Any) -> str:
    """A setting's value as a cell key writes it, compared as a number when it reads as one (``0.0`` and ``0``)."""
    try:
        return repr(float(value))
    except (TypeError, ValueError):
        return str(value).strip()


def _value_count_findings(
    protocol: dict[str, Any], manifest: dict[str, Any], result_json: Any, *, trial_mode: bool = False,
    recorded: dict[str, Any] | None = None, recorded_by_cell: dict[str, Any] | None = None,
    copied: dict[str, list[str]] | None = None, kept: dict[Any, Any] | None = None,
) -> list[tuple[str, bool]]:
    """:func:`_count_findings`, worked out once for the checks of one run that share ``kept`` (:func:`problems`)."""
    kept = {} if kept is None else kept
    if "findings" not in kept:
        kept["findings"] = _count_findings(protocol, manifest, result_json, trial_mode=trial_mode, recorded=recorded,
                                           recorded_by_cell=recorded_by_cell, copied=copied, kept=kept)
    return kept["findings"]


def _count_findings(
    protocol: dict[str, Any], manifest: dict[str, Any], result_json: Any, *, trial_mode: bool,
    recorded: dict[str, Any] | None, recorded_by_cell: dict[str, Any] | None,
    copied: dict[str, list[str]] | None, kept: dict[Any, Any],
) -> list[tuple[str, bool]]:
    """``(sentence, the analysis listed no values at all)`` for each `kind: "mean"` metric whose claimed trial count is
    not backed by the per-trial values the analysis printed.

    The two shapes point at different scripts. A `<id>_values` list that exists but is far shorter than the count claimed
    is the audit's own fabrication case (10 real trials, 300 claimed): the simulation is sent back. No such list at all
    is the analysis not printing what the contract asks of it, while the simulation's raw files may hold every trial
    (a live quest's did: 100 values per setting on disk, and the rewrite of simulate.py this used to ask for broke
    the oracle checks it had passed). That one is the analysis's to fix.

    ``recorded`` (FI's own record of what the trials returned, when FI ran them): a mean is counted against the trials that
    MEASURED it, not against every trial. A trial whose measurement does not exist (an edge that never formed) returned
    the name with no value: the analysis keeps it as ``null`` in the list, or gives its count as ``<id>_undefined``, and
    ``values + undefined`` must account for the trials that measured it. A mean no trial returned under its name is
    derived by the analysis (a quantity per setting, a fit, a time): the trials hold no per-trial list of it, so no trial
    count is claimed for it (:func:`derived_metrics` says which). ``recorded_by_cell`` is the same record per setting: each
    per-setting list the analysis prints is then held to its own setting's trials as well (:func:`_listed_counts`)."""
    grid = _search.study_grid(protocol)
    runs = _num(protocol.get("runs_per_setting"))
    inside = protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else {}
    # A study whose only factor is what each run compares inside it (one fit over five temperatures) has no grid: one setting.
    if result_json is None or not (grid or inside) or runs is None:
        return []
    # The baseline is trials the manifest itself says SUCCEEDED, not the protocol's raw runs_per_setting x cells: a
    # design with a genuine, declared failure rate (failed_trials, a failure_policy) legitimately has fewer real values
    # than the nominal total, and that is not fabrication. A low threshold (rather than requiring an exact match) leaves
    # room for a metric that, by the design's own nature, only applies to a subset of cells (e.g. a "time to overload"
    # that only exists where an overload happened) -- this check is aimed at the audit's own example (10 real trials,
    # 300 claimed), not at flagging every partial or conditional metric.
    successful = manifest.get("successful_per_cell")
    successful = successful if isinstance(successful, dict) else {}
    expected_total = sum(_num(n) or 0 for n in successful.values()) or (
        sum(_runs_each(grid, runs).values()) if _search.part_runs(grid) else _settings_of(grid).named().size * runs)
    out: list[tuple[str, bool]] = []

    def one_metric(spec: Any, recorded: dict[str, Any] | None, recorded_by_cell: dict[str, Any] | None,
                   mgrid: dict[str, list[Any]], result_json: Any = result_json, *copy: str) -> list[tuple[str, bool]]:
        out: list[tuple[str, bool]] = []
        lists = None
        if recorded and recorded_by_cell and isinstance(spec, dict) and spec.get("id") and not spec.get("given"):
            # Each list placed at a setting holds that setting's own values (a copy of another procedure's list under
            # this one's name has the right count, and every value is among the run's).
            lists = _once(kept, ("lists", str(spec["id"]), *copy),
                          lambda: _attribute(result_json, str(spec["id"]), mgrid, recorded_by_cell))
            out.extend((f, True) for f in lists[0])
        if not isinstance(spec, dict) or spec.get("kind") != "mean" or not spec.get("id"):
            return out
        metric = str(spec["id"])
        given = str(spec.get("given") or "").strip()
        # A mean over a subset of the trials (the longest queue of the runs that became overloaded) is backed by the
        # size of that subset, which the proportion it is `given` counts, not by every trial: a live quest's 1022
        # values of 2700 runs were its 1022 runs in the subset, and this check read them as 1678 trials gone missing.
        base, over = expected_total, f"{expected_total:g} successful trial(s)"
        if given:
            if not _counts_listed(result_json, f"{given}_count"):
                suffixed = _suffixed_keys(result_json, given, "count") + _suffixed_keys(result_json, metric, "values")
                out.append((
                    f"the metric `{metric}` is a mean over the trials `{given}` counts, but the analysis's RESULT_JSON "
                    f"prints no `{given}_count`, so the subset it averages over cannot be counted"
                    + (f" (it prints {', '.join(f'`{k}`' for k in suffixed[:4])}: the stratum is in the name)"
                       if suffixed else "")
                    + f". {NESTING}",
                    True,
                ))
                return out
            found = _given_findings(metric, given, grid, manifest, result_json, expected_total,
                                    trial_mode=trial_mode)
            if found:
                out.extend(found)
                return out
            if _values_listed(result_json, metric):
                return out  # every mapping's values are exactly the trials its `<given>_count` counts
        if recorded and not given:
            counts = recorded_counts(recorded, metric)
            if counts is None:
                return out  # derived by the analysis: no per-trial list of it exists to count against
            defined, undefined = counts
            measured = defined + undefined
            account = _once(kept, ("account", metric, *copy),
                            lambda: _account(result_json, metric, mgrid, counts, recorded_by_cell, lists))
            listed_defined, listed_undefined = account["defined"], account["undefined"]
            accounted_defined, accounted_undefined = account["acc_defined"], account["acc_undefined"]
            excesses = [f"{r['listed'][0]} value(s) and {r['listed'][1]} undefined for `{r['setting']}` where FI's record "
                        f"has {r['recorded'][0]} with a value and {r['recorded'][1]} with none" for r in account["excesses"]]
            made = (f"in {measured:g} trial(s) of FI's record: {defined:g} with a value and {undefined:g} with none "
                    "(the measurement does not exist there)")
            # Exact, setting by setting (_account): every value, and every undefined trial of a setting where some trial
            # has a value; a setting where none has one (power where there is no real effect) holds nothing to drop.
            owed_undefined = account["owed"][1]
            if not _values_listed(result_json, metric) and not accounted_defined and not accounted_undefined:
                if _summaries_match_record(result_json, metric, mgrid, recorded_by_cell, account["record"]):
                    return out  # the means it prints are those of FI's own trials, setting by setting: nothing to count
                out.append((Finding(
                    f"the metric `{metric}` is a mean over the trials that measured it, {made}, but the analysis's "
                    f"RESULT_JSON has no `{metric}_values` list at all{UNPRINTED_TAIL}",
                    UNPRINTED),
                    True,
                ))
                return out
            if not account["values_complete"] or not account["undefined_complete"]:
                short = [s for s in account["short"] if s["listed"][0] < s["owed"][0] or s["listed"][1] < s["owed"][1]]
                parts = []
                if short:
                    parts.append("; ".join(
                        f"at `{s['setting']}` it lists {s['listed'][0]} value(s) and {s['listed'][1]} undefined where FI's "
                        f"record of that setting has {s['recorded'][0]} with a value and {s['recorded'][1]} with none"
                        + (f" ({s['differs']})" if s.get("differs") else "")
                        for s in short[:4]) + (f"; and {len(short) - 4} more setting(s)" if len(short) > 4 else ""))
                if owed_undefined and not accounted_undefined:
                    parts.append("RESULT_JSON has no `" + metric + "_undefined` count and no null entries for them")
                gap = "; and ".join(parts) or "the rest are not accounted for"
                out.append((
                    f"the metric `{metric}` is measured {made}; the analysis accounts for {accounted_defined} value(s) + "
                    f"{accounted_undefined} undefined = {accounted_defined + accounted_undefined}, and {gap}: the "
                    "values and the "
                    "undefined ones together must be the trials that measured it, setting by setting, and the undefined "
                    "ones are reported, never dropped",
                    True,
                ))
            if (listed_defined > defined or listed_undefined > undefined
                  or listed_defined + listed_undefined > measured or excesses):
                # The record is exact: a count above it (a values list longer than the trials that returned a value, an
                # undefined count above the trials that returned none) is a number FI never recorded, whatever it is for.
                too_many = list(excesses)
                if listed_defined > defined:
                    too_many.append(f"{listed_defined} value(s) where FI's record has {defined:g} trial(s) with a value")
                if listed_undefined > undefined:
                    too_many.append(f"{listed_undefined} undefined where FI's record has {undefined:g} trial(s) with none")
                if listed_defined + listed_undefined > measured:
                    too_many.append(f"{listed_defined + listed_undefined} in all where {measured:g} trial(s) measured it")
                out.append((fabricated(
                    f"the metric `{metric}` is measured {made}; the analysis reports more than that: "
                    + "; ".join(too_many) + ". The values and the undefined ones must be what the trials returned, no "
                    "more: copy the lists FI_TRIALS holds, never add to them"),
                    True,
                ))
            return out
        if not _values_listed(result_json, metric):
            out.append((
                f"the metric `{metric}` is a mean over {over} ({base:g}), but the analysis's "
                f"RESULT_JSON has no `{metric}_values` list at all — the analysis must print the per-trial values it "
                "averaged, so the claimed trial count can be checked against them",
                True,
            ))
            return out
        got = _total_values_reported(result_json, metric)
        if got < base * 0.5:
            out.append((
                (
                    f"the metric `{metric}` is a mean over {over} ({base:g}), but it only has {got} real per-trial "
                    "value(s) in this run's own analysis output"
                    if given else
                    f"the manifest reports {expected_total:g} successful trial(s) in total, but the metric "
                    f"`{metric}` only has {got} real per-trial value(s) in this run's own analysis output"
                )
                + " — the claimed trial count is not backed by the data the analysis actually used"
                + ("" if given else (
                    ". If this mean is over a subset of the trials by design (the runs that became overloaded, "
                    "say), the protocol's metric spec says so with `given`: the id of the proportion that counts them"
                )),
                False,
            ))
        return out

    for spec in protocol.get("metrics") or []:
        metric_id = str(spec.get("id") or "") if isinstance(spec, dict) else ""
        found = one_metric(spec, recorded, recorded_by_cell, _once(
            kept, ("grid", metric_id), lambda: _ReadGrid(metric_grid(protocol, metric_id, recorded_by_cell))))
        if (copied and metric_id in copied and isinstance(spec, dict) and not str(spec.get("given") or "").strip()
                and any(kind_of(f) != FABRICATED for f, _ in found)):
            # A setting at whose every value FI's record holds the same values, trial by trial, owes one copy of them:
            # the analysis may list them once, or once per value. Numbers beyond FI's record are judged on the whole record.
            mgrid, one_recorded, one_by_cell, one_result = _once(kept, ("one copy", metric_id), lambda: _one_copy(
                protocol, metric_id, recorded, recorded_by_cell, copied, result_json))
            if _within_record(result_json, metric_id, recorded):
                # What is owed is said against one copy (the counts and the setting a person can find).
                found = ([(f, a) for f, a in found if kind_of(f) == FABRICATED]
                         + [(f, a) for f, a in one_metric(spec, one_recorded, one_by_cell, mgrid, one_result, "one copy")
                            if kind_of(f) != FABRICATED])
        out.extend(found)
    return out


def _total_counts_reported(result_json: Any, key: str, *, beside: str | None = None) -> float:
    """The sum of the numbers in ``result_json`` under ``key`` (a ``<id>_count`` or ``<id>_total``).

    With ``beside`` (a ``<metric>_values`` key), only the counts that sit in the same object as those values are summed:
    they are what the values are backed by. A copy of one setting's count elsewhere in the result (a headline repeated
    at the top level) was added to the per-setting ones: a live run's 933 + 96 was printed in its paper as 1,029 trials.
    When no count sits beside the values, every count found is summed, as before."""
    total, paired, found_paired = 0.0, 0.0, False

    def number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def walk(node: Any) -> None:
        nonlocal total, paired, found_paired
        if isinstance(node, dict):
            if beside and key in node and number(node[key]) and isinstance(node.get(beside), list):
                paired += float(node[key])
                found_paired = True
            for k, v in node.items():
                if k == key and number(v):
                    total += float(v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v)

    walk(result_json)
    return paired if found_paired else total


def _counts_listed(result_json: Any, key: str) -> bool:
    """Whether ``result_json`` holds a number under ``key`` anywhere."""
    if isinstance(result_json, dict):
        return any(
            (k == key and isinstance(v, (int, float)) and not isinstance(v, bool)) or _counts_listed(v, key)
            for k, v in result_json.items()
        )
    if isinstance(result_json, list):
        return any(_counts_listed(v, key) for v in result_json if isinstance(v, (dict, list)))
    return False


def differences(
    protocol: dict[str, Any], manifest: dict[str, Any] | None, result_json: Any, *, recorded: dict[str, Any] | None = None,
    recorded_by_cell: dict[str, Any] | None = None, copied: dict[str, list[str]] | None = None,
    kept: dict[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """The concrete difference behind a finding that the analysis lists MORE values than FI's record holds, or leaves trials
    of a setting out, one entry per `kind: "mean"` metric: ``{"metric", "measured": (values, undefined), "listed": (values,
    undefined), "settings": [...], "short": [...]}`` where each of ``settings`` is ``{"setting", "listed": (values,
    undefined), "recorded": (values, undefined)}`` for a setting the analysis lists more under than the trials of that
    setting returned, and each of ``short`` the same for a setting it lists fewer under (:func:`_account`). Computed from the counts :func:`problems` compares,
    never from its sentences. Empty when FI holds no record or the analysis lists no more than was measured. ``kept``: see
    :func:`problems`."""
    kept = {} if kept is None else kept
    grid = _search.study_grid(protocol)
    inside = protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else {}
    if not recorded or result_json is None or not (grid or inside) or not isinstance(manifest, dict):
        return []
    out: list[dict[str, Any]] = []
    for spec in protocol.get("metrics") or []:
        if not isinstance(spec, dict) or spec.get("kind") != "mean" or not spec.get("id") or str(spec.get("given") or "").strip():
            continue
        metric = str(spec["id"])

        def entry(m_recorded: Any, m_by_cell: Any, mgrid: dict[str, list[Any]],
                  result_json: Any = result_json, *copy: str) -> dict[str, Any] | None:
            counts = recorded_counts(m_recorded, metric)
            if counts is None:
                return None
            defined, undefined = counts
            account = _once(kept, ("account", metric, *copy), lambda: _account(result_json, metric, mgrid, counts, m_by_cell))
            listed_defined, listed_undefined, excesses = account["defined"], account["undefined"], account["excesses"]
            measured = defined + undefined
            if (not _values_listed(result_json, metric) and not account["acc_defined"] and not account["acc_undefined"]):
                return None  # it prints no list: nothing of FI's record is "left out" of one (the finding is UNPRINTED)
            short = ([s for s in account["short"] if s["listed"][0] < s["owed"][0] or s["listed"][1] < s["owed"][1]]
                     if not (account["values_complete"] and account["undefined_complete"]) else [])
            if (listed_defined > defined or listed_undefined > undefined or listed_defined + listed_undefined > measured
                    or excesses or short):
                return {"metric": metric, "measured": (defined, undefined), "listed": (listed_defined, listed_undefined),
                        "settings": excesses, "short": short}
            return None

        found = entry(recorded, recorded_by_cell, _once(
            kept, ("grid", metric), lambda: _ReadGrid(metric_grid(protocol, metric, recorded_by_cell))))
        if found is not None and not found["settings"] and copied and metric in copied:
            # Owed once where FI's record holds the same values at every value of a setting (as in problems): what
            # one copy accounts for is not left out; numbers beyond the whole record still are.
            one_grid, one_recorded, one_by_cell, one_result = _once(kept, ("one copy", metric), lambda: _one_copy(
                protocol, metric, recorded, recorded_by_cell, copied, result_json))
            if (found["listed"][0] <= found["measured"][0] and found["listed"][1] <= found["measured"][1]
                    and _within_record(result_json, metric, recorded)
                    and entry(one_recorded, one_by_cell, one_grid, one_result, "one copy") is None):
                found = None
        if found is not None:
            out.append(found)
    return out


def confirmed(suspects: list[Any], differences: list[dict[str, Any]]) -> list[str]:
    """Which of the grid values the analysis MAY leave out (``suspects``: :func:`core.protocol_check.analysis_suspects`) FI
    counted as left out of what the analysis reports (``differences``: :func:`differences`, the settings whose trials the
    analysis lists fewer of than FI's record holds). One sentence each; empty when FI's record shows every one of those
    settings reported. A value the analysis names a subset without is not a difference until FI's own count says so."""
    short = [str(s.get("setting")) for d in differences for s in d.get("short") or []]
    out: list[str] = []
    for suspect in suspects:
        axis, left_out = str(suspect.name), list(suspect.left_out())
        hit = [v for v in left_out if any(
            (cell := _parse_cell(key)) is not None and axis in cell
            and (n := _num(_coerce_number(cell[axis]))) is not None and math.isclose(n, float(v), rel_tol=1e-9, abs_tol=1e-12)
            for key in short)]
        if hit:
            out.append(f"the analysis names {axis} as {_fmt(suspect.found)} and FI's record shows it reports no trials "
                       f"for {axis} = {_fmt(hit)}")
    return out


def _settings_phrase(settings: list[dict[str, Any]], *, limit: int = 4) -> str:
    names = [f"`{s['setting']}`" for s in settings]
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def plain_difference(found: list[dict[str, Any]]) -> str:
    """The first sentence of a stop for :func:`differences`, in the words a scientist uses (the numbers follow it)."""
    if not found:
        return ""
    metrics = ", ".join(f"`{d['metric']}`" for d in found[:3]) + (f" and {len(found) - 3} more" if len(found) > 3 else "")
    settings = [s for d in found for s in d["settings"]]
    short = [s for d in found for s in d.get("short") or []]
    if short and not settings:
        many = "several settings" if len(short) > 1 else "one setting"
        return (f"The analysis leaves out trials of {many} (for {metrics}: their values, or how many had none, are "
                f"missing), so the paper could not be tied to everything that was measured (settings: "
                f"{_settings_phrase(short)}).")
    if settings:
        many = "under several settings" if len(settings) > 1 else "under one setting"
        return (f"The analysis lists more values {many} than the trials of those settings returned (for {metrics}: "
                "values appear under a setting they were not measured in, or more than once), so the paper could not be "
                f"tied to what was measured (settings: {_settings_phrase(settings)}).")
    listed = sum(sum(d["listed"]) for d in found)
    measured = sum(sum(d["measured"]) for d in found)
    return (f"The analysis lists more values for {metrics} than the trials returned ({listed:g} listed, {measured:g} "
            "measured), so the paper could not be tied to what was measured.")


def difference_request(found: list[dict[str, Any]], *, limit: int = 10) -> str:
    """What FI computed about the difference, for the repair request of the analysis: which metric, which settings, the
    counts FI recorded against the counts the analysis printed."""
    lines: list[str] = []
    for d in found[:4]:
        lines.append(f"- `{d['metric']}`: the trials returned {d['measured'][0]:g} value(s) and {d['measured'][1]:g} with "
                     f"no value; your analysis lists {d['listed'][0]:g} value(s) and {d['listed'][1]:g} undefined.")
        for s in d["settings"][:limit]:
            lines.append(f"    - under `{s['setting']}` it lists {s['listed'][0]:g} value(s) and {s['listed'][1]:g} "
                         f"undefined, but that setting's trials returned {s['recorded'][0]:g} and {s['recorded'][1]:g}")
        if len(d["settings"]) > limit:
            lines.append(f"    - ... and {len(d['settings']) - limit} more settings")
        for s in (d.get("short") or [])[:limit]:
            lines.append(f"    - under `{s['setting']}` it lists {s['listed'][0]:g} value(s) and {s['listed'][1]:g} "
                         f"undefined, but that setting's trials returned {s['recorded'][0]:g} with a value and "
                         f"{s['recorded'][1]:g} with none: list every one")
        if len(d.get("short") or []) > limit:
            lines.append(f"    - ... and {len(d['short']) - limit} more settings")
    return ("\n\nWhat FI found by counting (its own record of the trials against what your analysis prints):\n"
            + "\n".join(lines)
            + "\nThe values listed under a setting must be that setting's own trials, each once: read them from that "
            "setting's entry in the file `FI_TRIALS` names, never from another setting's list, never one list copied "
            "under several settings.") if lines else ""


def analysis_output_problems(
    protocol: dict[str, Any], manifest: dict[str, Any] | None, result_json: Any, *, trial_mode: bool = False,
    recorded: dict[str, Any] | None = None, recorded_by_cell: dict[str, Any] | None = None,
    copied: dict[str, list[str]] | None = None, kept: dict[Any, Any] | None = None,
) -> list[str]:
    """The differences :func:`problems` reports that are the analysis's to fix, not the simulation's: a mean metric the
    analysis printed no per-trial values for. The caller sends experiment.py back for these, simulate.py for the rest."""
    if not isinstance(manifest, dict):
        return []
    # ``trial_mode``: FI ran the trials and holds their record, so a count the analysis's values do not back is the
    # analysis's to fix; under the older contract the simulation's own record is what is in doubt.
    return [sentence for sentence, analysis in _value_count_findings(protocol, manifest, result_json,
                                                                     trial_mode=trial_mode, recorded=recorded,
                                                                     recorded_by_cell=recorded_by_cell, copied=copied, kept=kept)
            if analysis]


def problems(
    protocol: dict[str, Any], manifest: dict[str, Any] | None, why: str = "",
    result_json: dict[str, Any] | None = None, *, trial_mode: bool = False, recorded: dict[str, Any] | None = None,
    recorded_by_cell: dict[str, Any] | None = None, copied: dict[str, list[str]] | None = None,
    kept: dict[Any, Any] | None = None,
) -> list[str]:
    """How the run differs from the protocol, one sentence each; empty when the manifest matches it.

    A cell (a setting the grid names) is identified by parsing its key and snapping each axis's value to the protocol's own
    value object (:func:`_canonicalize_cell`), never by comparing key strings: a key naming an axis the protocol does not
    have, missing one it does, or naming a value outside the protocol's list for an axis is a difference on its own, and the
    run's cells must then match the protocol's full Cartesian product exactly — sweeping one axis or value beyond the
    protocol is not absorbed as "extra", it is the same kind of difference as leaving one out. Reaching a wider grid this
    way is always available: ask for it as a protocol amendment.

    ``result_json`` (the same seed's own analysis output, when the caller has it) backs the trial counts against data the
    analysis actually used: a manifest can claim any ``attempted_per_cell`` it likes (:mod:`core.run_manifest`'s own
    docstring says so), but a `kind: "mean"` metric's `<id>_values` array is real per-trial numbers the paper's statistics
    are computed from, so a manifest whose claimed trial count is not backed by anywhere near that many real values is
    caught here, independent of whatever the manifest's own summary says. This does not prove every individual trial is
    genuine (a script could still fabricate that many values) — it raises the bar from writing one number to fabricating
    that much of the data the paper stands on, which is the same kind of commitment the rest of the evidence ladder relies
    on rather than a cryptographic guarantee.

    ``kept``: an empty dict the caller makes for the checks of ONE result of one run and gives to each of them (this one,
    :func:`analysis_output_problems`, :func:`differences`, :func:`relabelled`), so the result is read once and not once per
    check.
    """
    if manifest is None:
        return [why or f"{NAME} is missing"]
    out: list[str] = []

    realized = manifest.get("realized_grid")
    realized = realized if isinstance(realized, dict) else {}
    grid = _search.study_grid(protocol)
    for axis, values in grid.items():
        want = values if isinstance(values, list) else []
        if not want:
            continue
        got = realized.get(axis)
        if not isinstance(got, list):
            out.append(f"the protocol fixes {axis} at {_fmt(want)}, and the run reports no realized values for it")
            continue
        left_out = [v for v in want if not any(_same(v, g) for g in got)]
        extra = [g for g in got if not any(_same(g, v) for v in want)]
        if left_out or extra:
            parts = ([f"leaves out {_fmt(left_out)}"] if left_out else []) + ([f"adds {_fmt(extra)}"] if extra else [])
            out.append(f"the protocol fixes {axis} at {_fmt(want)}; the run swept {_fmt(got)}: it {' and '.join(parts)}")
    if grid and (extra_axes := sorted(set(realized) - set(grid))):
        out.append(
            f"the run's realized_grid sweeps {', '.join(extra_axes)}, which the protocol's grid does not fix: "
            "an axis beyond the protocol needs a protocol amendment, not a wider run"
        )

    runs = _num(protocol.get("runs_per_setting"))
    attempted = manifest.get("attempted_per_cell")
    cells_trustworthy = False
    if grid and isinstance(attempted, dict) and attempted:
        canon_of: dict[str, frozenset[tuple[str, Any]]] = {}
        raw_of: dict[frozenset[tuple[str, Any]], list[str]] = {}
        cell_errors: list[str] = []
        for raw_key in attempted:
            canon, err = _canonicalize_cell(raw_key, grid)
            if err:
                cell_errors.append(err)
                continue
            canon_of[raw_key] = canon
            raw_of.setdefault(canon, []).append(raw_key)
        if cell_errors:
            out.extend(cell_errors[:4])
            if len(cell_errors) > 4:
                out.append(f"...and {len(cell_errors) - 4} more cell key(s) that do not fit the protocol's grid")
        if duplicates := {c: ks for c, ks in raw_of.items() if len(ks) > 1}:
            shown = "; ".join(f"{ks[0]!r} and {ks[1]!r} name the same setting" for ks in list(duplicates.values())[:3])
            out.append(f"more than one cell key names the same setting ({shown})")
        cells_trustworthy = not cell_errors and not duplicates
        if cells_trustworthy:
            settings, covered = _settings_of(grid), set(canon_of.values())
            if len(covered) != settings.named().size or not all(settings.has(c) for c in covered):
                all_cells = _all_cells(grid)  # the settings FI runs, named in the sentence
                out.append(
                    f"the protocol's grid has {len(all_cells)} setting(s) exactly ({_fmt_cells(all_cells)}); "
                    f"the run's cells are {_fmt_cells(covered)}"
                )
    if runs is not None:
        if not isinstance(attempted, dict) or not attempted:
            out.append(f"the protocol fixes {runs:g} runs per setting, and the run reports no attempted trials per cell (`attempted_per_cell`)")
        elif not grid or cells_trustworthy:
            own = _runs_each(grid, runs) if _search.part_runs(grid) else {}
            short = {c: n for c, n in attempted.items() if _num(n) is None
                     or not math.isclose(float(n), own.get(_canonicalize_cell(c, grid)[0], runs) if own else runs)}
            if short:
                shown = ", ".join(f"{c}: {n}" for c, n in list(short.items())[:4])
                out.append(f"the protocol fixes {_search.runs_words(protocol) or f'{runs:g}'} runs per setting; {len(short)} setting(s) ran another number ({shown})")
        out.extend(sentence for sentence, _ in _value_count_findings(protocol, manifest, result_json,
                                                                     trial_mode=trial_mode, recorded=recorded,
                                                                     recorded_by_cell=recorded_by_cell, copied=copied,
                                                                     kept=kept))

    listed = manifest.get("failed_trials")
    listed = listed if isinstance(listed, list) else []
    if isinstance(attempted, dict) and attempted:
        completed = manifest.get("successful_per_cell")
        completed = completed if isinstance(completed, dict) else {}
        lost = 0
        for cell, n in attempted.items():
            done = _num(completed.get(cell))
            total = _num(n)
            if total is not None and (done is None or done > total):
                out.append(f"setting {cell} attempted {n} trials and reports {completed.get(cell)!r} completed (`successful_per_cell`)")
                break
            if total is not None and done is not None:
                lost += int(total - done)
        if lost and len(listed) != lost:
            out.append(f"{lost} trial(s) did not complete, and the run lists {len(listed)} of them (`failed_trials`): a failure must be listed, not dropped")

    if listed and (not grid or cells_trustworthy):
        seen: set[tuple[Any, Any]] = set()
        bad: list[str] = []
        for i, entry in enumerate(listed):
            if not isinstance(entry, dict):
                bad.append(f"failed_trials[{i}] is not an object")
                continue
            cell = entry.get("cell")
            if not isinstance(cell, str) or (grid and _canonicalize_cell(cell, grid)[0] is None):
                bad.append(f"failed_trials[{i}] names no valid cell of the protocol's grid ({cell!r})")
            if "trial" not in entry:
                bad.append(f"failed_trials[{i}] has no `trial` id")
            elif (cell, entry["trial"]) in seen:
                bad.append(f"failed_trials names the same cell and trial id twice ({cell!r}, {entry['trial']!r})")
            else:
                seen.add((cell, entry["trial"]))
            if not str(entry.get("reason") or "").strip():
                bad.append(f"failed_trials[{i}] has no `reason`")
        if bad:
            out.extend(bad[:4])
            if len(bad) > 4:
                out.append(f"...and {len(bad) - 4} more problem(s) in `failed_trials`")

    thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else {}
    used = manifest.get("thresholds_used")
    used = used if isinstance(used, dict) else {}
    for name, value in thresholds.items():
        if name not in used:
            out.append(f"the protocol fixes the threshold {name} = {value}, and the run reports none (`thresholds_used`)")
        elif not _same(value, used[name]):
            out.append(f"the protocol fixes the threshold {name} = {value}; the run used {used[name]}")
    return out


def _fmt_cells(cells: set[frozenset[tuple[str, Any]]]) -> str:
    """A short, deterministic description of a set of canonical cells, for a difference message."""
    def render(cell: frozenset[tuple[str, Any]]) -> str:
        return ",".join(f"{a}={v:g}" if isinstance(v, float) else f"{a}={v}" for a, v in sorted(cell))

    shown = sorted(render(c) for c in cells)
    if len(shown) <= 6:
        return f"{{{', '.join(shown)}}} ({len(shown)})"
    return f"{{{', '.join(shown[:6])}, ...}} ({len(shown)})"


def failure_count(manifest: dict[str, Any] | None) -> int:
    """How many trials the run says did not complete (0 when it says nothing)."""
    if not isinstance(manifest, dict):
        return 0
    attempted = manifest.get("attempted_per_cell")
    completed = manifest.get("successful_per_cell")
    if not isinstance(attempted, dict) or not isinstance(completed, dict):
        return 0
    lost = 0
    for cell, n in attempted.items():
        total, done = _num(n), _num(completed.get(cell))
        if total is not None and done is not None and done <= total:
            lost += int(total - done)
    return lost


def contract() -> str:
    """The part of the two-script directive that asks ``simulate.py`` for the manifest and the per-trial ledger."""
    return (
        f"**{LEDGER_NAME}.** As EACH trial finishes (not at the end), append one line to `{LEDGER_NAME}` in the same "
        'folder: a single JSON object, `{"cell": "<parameter>=<value>,<parameter>=<value>", "trial": <number>, '
        '"status": "ok" | "failed", "reason": "<only when failed>"}`, then flush. This is the record FI actually counts '
        "trials from — one real line per trial, written as it happens, not a total computed afterwards. "
        "**run_manifest.json.** When it has finished, simulate.py also writes `run_manifest.json` into the same folder, "
        "as JSON, saying what it ACTUALLY ran (not what it meant to run): "
        '{"schema": "fi.run-manifest/v1", "realized_grid": {"<parameter>": [<every value it swept>]}, '
        '"attempted_per_cell": {"<parameter>=<value>,<parameter>=<value>": <trials it started in that setting>}, '
        '"successful_per_cell": {"<same keys>": <trials that completed>}, '
        '"failed_trials": [{"cell": "<same key>", "trial": <number>, "reason": "<short>"}], '
        '"thresholds_used": {"<name>": <value>}}. '
        "Build both from what the loops did (count in the loop, not from a constant declared above it), list EVERY "
        "trial that failed (a solver that did not converge, an exception) instead of dropping it, and read the grid, "
        "the run count and the thresholds it uses from ONE place in the script, so the two files and the simulation "
        "cannot disagree. "
    )


def directive(found: list[str], protocol: dict[str, Any], *, trial_mode: bool = False) -> str:
    """What stands where a traceback would in the repair request. ``trial_mode``: FI ran the trials itself (simulate.py
    defines ``run_trial`` / ``run_cell``), so the request is about that function, not about a loop and its own record."""
    head = (
        "This run finished, but what it actually did does not match the frozen protocol:\n"
        + "\n".join(f"- {line}" for line in found[:8])
        + "\n\nThe frozen protocol (it cannot change here):\n"
        + json.dumps({k: protocol.get(k) for k in ("grid", "runs_per_setting", "thresholds", "failure_policy") if protocol.get(k) is not None}, separators=(",", ":"))
    )
    if trial_mode:
        return head + (
            "\n\nFI runs the trials itself and keeps their record: every setting of that grid, `runs_per_setting` trials "
            "each for run_trial, once each for run_cell. Rewrite simulate.py so that what FI runs matches that design: "
            "run_trial(cell, trial_id, seed) for a study with randomness (drawing only from a generator made from "
            "`seed`), or run_cell(cell) for one with none (FI checks that it has none); "
            "the function returns a dict of numbers for one trial and raises on a failed one, with no loop over settings, "
            "no files and no RESULT_JSON. Keep everything else."
        )
    return head + (
        f"\n\nRewrite simulate.py so that it runs EXACTLY that design: appends one real line to `{LEDGER_NAME}` as EACH "
        "trial finishes (cell, trial, status, and reason when failed), and writes run_manifest.json from what its loops "
        "did (realized_grid, attempted_per_cell, successful_per_cell, failed_trials, thresholds_used, schema "
        "`fi.run-manifest/v1`). Do not edit either file to say what the protocol says: change what the simulation does "
        f"— FI counts trials from `{LEDGER_NAME}`'s own lines, not from a number written beside it. Keep everything else."
    )


_MISSING_KEY = re.compile(r"`([A-Za-z_][\w]*_(?:values|count|total|undefined))`")


def missing_keys(found: list[str]) -> list[str]:
    """The ``<metric>_values`` (or ``_count`` / ``_total``) keys the findings name as absent from the analysis's output,
    in order, each once."""
    keys: list[str] = []
    for line in found:
        if "no `" in line or "prints no" in line or "has no" in line:
            for key in _MISSING_KEY.findall(line):
                if key not in keys:
                    keys.append(key)
    return keys


def analysis_directive(found: list[str], difference: list[dict[str, Any]] | None = None) -> str:
    """The repair request for :func:`analysis_output_problems`: the simulation stands, the analysis must print its values.
    It names the exact keys that are missing and where the per-trial values are (FI's per-setting results, the file
    ``FI_TRIALS`` names), so the repair does not have to guess."""
    keys = missing_keys(found)
    named = (
        "\n\nThese keys are missing from RESULT_JSON and must be added: " + ", ".join(f"`{k}`" for k in keys[:12]) + ". "
        "The per-trial values are already on disk: `json.load(open(os.environ[\"FI_TRIALS\"]))[\"cells\"]` has one entry per "
        "setting, and `entry[\"metrics\"][<outcome name>][\"values\"]` lists the values of the trials that succeeded "
        "(`entry[\"metrics\"][<outcome name>][\"trials\"]` the trial each came from). Copy those lists, per setting when "
        "the metric is reported per setting; do not recompute them."
    ) if keys else ""
    return (
        "This run finished, and the simulation's raw files stand, but the analysis did not print what the contract asks:\n"
        + "\n".join(f"- {line}" for line in found[:8]) + named + difference_request(difference or [])
        + ("\n\nA trial whose measurement does not exist (FI_TRIALS holds it as NaN, and counts such trials under "
           "`non_finite`) is not dropped and not invented: keep it as `null` in `<metric>_values`, or give how many there "
           "are as `<metric>_undefined`. The numbers with a value plus the undefined ones must be the trials that measured "
           "it. A metric no trial returns under its own name (a quantity derived per setting, a fit, a time) has no "
           "per-trial list on disk and is not asked for one." if "measurement does not exist" in " ".join(found) else "")
        + "\n\nRewrite experiment.py (not simulate.py) so that, for each of those metrics, RESULT_JSON carries a "
        "`<metric>_values` list: the per-trial values, read from the raw files, that the metric's mean is computed from "
        "(per setting when the metric is reported per setting). " + NESTING + " " + DERIVED + " Do not invent values: "
        "every number must come from the raw "
        "files. A metric that is not a mean over trials at all (a closed-form or deterministic value) has no per-trial "
        "values to list; say so plainly in the analysis rather than printing a made-up list. Keep everything else."
    )


_IMPORTS_SIMULATE = re.compile(
    r"(^\s*(?:import|from)\s+simulate\b)|(runpy\.[\w_]+\(\s*['\"][^'\"]*simulate)|(subprocess\.[\w_]+\([^)]*simulate\.py)|(os\.system\([^)]*simulate\.py)|(exec\(\s*open\([^)]*simulate)",
    re.MULTILINE,
)


def split_lint(scripts: dict[str, str]) -> list[str]:
    """Where the two-script contract is broken in the source: the analysis must not import or run the simulation, and the
    simulation must not print the results a paper is written from (``RESULT_JSON``) or draw the figures."""
    out: list[str] = []
    analysis = scripts.get("experiment.py") or ""
    simulation = scripts.get("simulate.py") or ""
    if analysis and _IMPORTS_SIMULATE.search(analysis):
        out.append("experiment.py imports or runs simulate.py: the analysis must read only the files in FI_RAW_DIR")
    if simulation and re.search(r"\bRESULT_JSON\s*:", simulation):
        out.append("simulate.py prints or names RESULT_JSON: results and statistics belong to experiment.py")
    if simulation and re.search(r"savefig\s*\(", simulation):
        out.append("simulate.py draws figures: figures belong to experiment.py")
    return out
