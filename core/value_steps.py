"""How finely a result of the study is recorded: the step its values lie apart, read from the recorded runs.

A result counted from steps of a sweep (how long a range is, where something starts) takes only values a fixed step
apart. Papers named the step of the sweep as that step while the result moved by twice it, and read a difference of one
step, or a tie, as a finding. FI reads the step from the record (``raw/trials.json``): arithmetic, no model call, no run.
It tells the analysis and the writer (:func:`note`), never stops a study and never raises.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from . import frozen_protocol as _frozen

TRIALS = Path("raw") / "trials.json"
#: The fewest recorded values a step is read from, and how many of them there are for each different one.
LEAST = 12
REPEATS = 2
#: The most steps between the smallest and the largest value: past that the step is too fine to matter to a reader.
MOST = 200
#: How far a value may lie from its place, as a part of the step (rounding of the record).
OFF = 1e-3


def step(values: list[float]) -> float | None:
    """The step all ``values`` lie apart, ``None`` when they show none (too few, hardly any repeated, a yes/no result, a
    count, or a step too fine for :data:`MOST`)."""
    different = sorted(set(values))
    if len(values) < LEAST or len(different) < 3 or len(values) < REPEATS * len(different):
        return None
    gaps = [b - a for a, b in zip(different, different[1:])]
    least = (different[-1] - different[0]) / MOST
    if (gap := max(gaps)) < least or least <= 1e-9 * max(abs(v) for v in different):  # the last digits of one number
        return None
    for other in gaps:  # the largest step that goes into every gap a whole number of times
        while other > OFF * least:
            gap, other = other, math.fmod(gap, other)
            if gap - other < OFF * gap:  # a whole number of times, short of it by rounding
                other = 0.0
        if gap < least * (1 - OFF):
            return None
    if gap < 1e-12 and abs(gap / 2 ** -53 - round(gap / 2 ** -53)) < OFF:  # rounding of a difference of ordinary numbers
        return None
    gap = float(f"{gap:.6g}")
    if any(abs((v - different[0]) / gap - round((v - different[0]) / gap)) > OFF * MOST / 10 for v in different):
        return None
    return None if gap == 1 and all(v == int(v) for v in different) else gap


def find(protocol: Any, record: Any) -> dict[str, float]:
    """``{result: step}`` for the results the plan declares that have one value at each setting (a mean over several runs
    lies between the steps)."""
    if not isinstance(protocol, dict) or not isinstance(record, dict) or not isinstance(record.get("cells"), list):
        return {}
    declared = [str(m["id"]) for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("id")]
    values: dict[str, list[float]] = {}
    averaged: set[str] = set()
    for cell in record["cells"]:
        metrics = cell.get("metrics") if isinstance(cell, dict) else None
        for name in declared:
            m = metrics.get(name) if isinstance(metrics, dict) else None
            got = m.get("values") if isinstance(m, dict) else None
            numbers = [float(v) for v in (got if isinstance(got, list) else [])
                       if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
            values.setdefault(name, []).extend(numbers)
            if len(numbers) > 1:
                averaged.add(name)
    return {name: by for name, v in values.items() if name not in averaged and (by := step(v)) is not None}


def note(quest_root: Path | str) -> str:
    """For the analysis and the writer: the results whose values lie a fixed step apart. ``""`` when none does, or when
    nothing can be read."""
    try:
        root = Path(quest_root)
        protocol = _frozen.protocol_of(root)
        if not protocol or not (root / TRIALS).is_file():
            return ""
        found = find(protocol, json.loads((root / TRIALS).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, MemoryError, RecursionError):
        return ""
    if not found:
        return ""
    return ("Some results take only values a fixed step apart, read from the recorded runs: "
            + "; ".join(f"`{name}` moves by {by:.6g}" for name, by in found.items())
            + ". That is how finely each is known, whatever the step of a setting it is counted from: where the paper says how "
            "finely a result is resolved, it gives this number. Two settings one step apart are not shown to differ, and two "
            "equal ones are equal only to that step: call neither a ranking, a dip nor a tie.")
