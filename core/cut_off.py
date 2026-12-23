"""Whether a yes/no result of the study turns on where the plan put its cut-off, read from the recorded runs.

A plan often calls a run a success, a stable one or a failure by whether a number passes a cut-off of the plan (its
``thresholds``). Where the number lies close to the cut-off, the share of runs that pass says where the cut-off was put,
not what the system does: with another cut-off as easy to defend, "never" becomes "always". The paper then states a
finding that a reader's own cut-off would turn round.

FI does not guess from names or text which result was made from which number. It reads it off the record
(``raw/trials.json``): a declared result that is 0 or 1 in every run, and a recorded number for which "above the cut-off"
(or "below") gives exactly that 0 or 1 in EVERY run of the study, with at least :data:`LEAST` runs on each side.
A cut-off of 0 has no size to move it by and is left out. For such
a result FI counts the runs again at each setting with the cut-off a quarter lower and a quarter higher: arithmetic on the
runs there are, no new run and no model call. A setting where the share of runs moves by :data:`MOVES` or more is said to
the analysis and to the writer (:func:`note`), with the recorded number there. When more than one number or cut-off
explains the result equally well, the one that moves the fewest settings is said.

It never stops a study, changes no result and never raises. Nothing here knows a field of science.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Callable

from . import frozen_protocol as _frozen

TRIALS = Path("raw") / "trials.json"
#: How far the cut-off is moved to each side, as a part of its own size.
STEP = 0.25
#: The ways a number passes a cut-off, in the order they are tried.
SIDES: dict[str, Callable[[float, float], bool]] = {
    "above": lambda x, cut: x > cut, "below": lambda x, cut: x < cut,
    "at or above": lambda x, cut: x >= cut, "at or below": lambda x, cut: x <= cut}
#: A share of runs that moves by this much or more is said.
MOVES = 0.5
#: The fewest runs on each side of the cut-off, over the whole study, for the link to be believed.
LEAST = 20
#: A recorded number takes more values than this; one with fewer is a class or another yes/no result.
VALUES = 10
#: How many settings are listed for one result (the rest are counted).
LISTED = 12

Run = tuple[int, str]  # (the setting's place in the record, the run's number)


def _number(v: Any) -> bool:
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:
        return False


def _cut_offs(protocol: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    thresholds = protocol.get("thresholds")
    for name, v in (thresholds.items() if isinstance(thresholds, dict) else ()):
        v = v.get("value") if isinstance(v, dict) else v
        if _number(v) and v != 0:
            out[str(name)] = float(v)
    return out


def _by_run(cells: list[Any]) -> dict[str, dict[Run, float]]:
    """Every recorded number of every run: ``{name: {(setting, run): value}}``."""
    out: dict[str, dict[Run, float]] = {}
    for i, cell in enumerate(cells):
        metrics = cell.get("metrics") if isinstance(cell, dict) else None
        for name, m in (metrics.items() if isinstance(metrics, dict) else ()):
            values = m.get("values") if isinstance(m, dict) else None
            if not isinstance(values, list):
                continue
            trials = m.get("trials")
            if not isinstance(trials, list) or None in trials or len({str(t) for t in trials}) != len(values):
                continue  # which run a value came from is not known
            for t, v in zip(trials, values):
                if isinstance(v, bool) or _number(v):
                    out.setdefault(str(name), {})[(i, str(t))] = float(v)
    return out


def _moved(number: dict[Run, float], runs: list[Run], cut: float, side: str) -> list[dict[str, Any]]:
    """The settings whose share of runs moves by :data:`MOVES` or more, the most moved first."""
    at: dict[int, list[float]] = {}
    for run in runs:
        at.setdefault(run[0], []).append(number[run])
    out = []
    for place, xs in at.items():
        low, own, high = (sum(SIDES[side](x, c) for x in xs) / len(xs) for c in (cut - STEP * abs(cut), cut, cut + STEP * abs(cut)))
        by = max(abs(low - own), abs(high - own))
        if by >= MOVES:
            out.append({"setting": place, "lower": low, "own": own, "higher": high, "median": median(xs), "moved": by})
    return sorted(out, key=lambda s: -s["moved"])


def find(protocol: Any, record: Any) -> list[dict[str, Any]]:
    """For each declared yes/no result made from a recorded number and a cut-off of the plan: ``result``, ``number``,
    ``cut``, ``side``, ``settings`` (how many) and ``moved`` (:func:`_moved`)."""
    if not isinstance(protocol, dict) or not isinstance(record, dict) or not isinstance(record.get("cells"), list):
        return []
    cuts = _cut_offs(protocol)
    declared = [str(m.get("id")) for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("id")]
    if not cuts or not declared:
        return []
    values = _by_run(record["cells"])
    yes_no = {n for n, v in values.items() if set(v.values()) <= {0.0, 1.0}}
    numbers = {n for n, v in values.items() if len(set(v.values())) > VALUES}
    out = []
    for result in declared:
        flag = values.get(result) if result in yes_no else None
        if not flag or min(sum(flag.values()), len(flag) - sum(flag.values())) < LEAST:
            continue
        found: list[dict[str, Any]] = []
        for name in values:
            number = values[name]
            if name not in numbers or not flag.keys() <= number.keys():
                continue
            for cut in dict.fromkeys(cuts.values()):
                for side, passes in SIDES.items():
                    if all((v == 1.0) == passes(number[run], cut) for run, v in flag.items()):
                        found.append({"result": result, "number": name, "cut": cut, "side": side,
                                      "settings": len({run[0] for run in flag}), "moved": _moved(number, list(flag), cut, side)})
        if found:
            out.append(min(found, key=lambda f: len(f["moved"])))
    return out


def _setting_words(cells: list[Any]) -> list[str]:
    """Each setting by what differs between the settings of the study."""
    grid = [c.get("cell") if isinstance(c, dict) and isinstance(c.get("cell"), dict) else {} for c in cells]
    names = list(dict.fromkeys(k for g in grid for k in g))
    vary = [k for k in names if len({json.dumps(g.get(k), sort_keys=True, default=str) for g in grid}) > 1] or names
    return [", ".join(f"{k} = {g[k]}" for k in vary if k in g) for g in grid]


def note(quest_root: Path | str) -> str:
    """For the analysis and the writer: the settings where a yes/no result turns on the cut-off. ``""`` when none does, or
    when nothing can be read."""
    try:
        root = Path(quest_root)
        protocol = _frozen.protocol_of(root)
        if not protocol or not _cut_offs(protocol) or not (root / TRIALS).is_file():
            return ""
        record = json.loads((root / TRIALS).read_text(encoding="utf-8"))
        found = [f for f in find(protocol, record) if f["moved"]]
        if not found:
            return ""
        words = _setting_words(record["cells"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, MemoryError, RecursionError):
        return ""
    # Two results that are the two sides of one cut-off ("grew", "did not grow") are said once.
    first: dict[tuple[Any, ...], dict[str, Any]] = {}
    for f in found:
        first.setdefault((f["number"], f["cut"], tuple(sorted(s["setting"] for s in f["moved"]))), {**f, "others": []})["others"].append(f)
    parts = []
    for f in first.values():
        low, high = f["cut"] - STEP * abs(f["cut"]), f["cut"] + STEP * abs(f["cut"])
        lines = [f"- {words[s['setting']]}: {s['lower']:.2f} with the cut-off at {low:.4g}, {s['own']:.2f} at {f['cut']:.4g}, "
                 f"{s['higher']:.2f} at {high:.4g}; `{f['number']}` there has a median of {s['median']:.4g}"
                 for s in f["moved"][:LISTED]]
        if (more := len(f["moved"]) - LISTED) > 0:
            lines.append(f"- and {more} more settings, not listed here")
        parts.append(f"In every recorded run `{f['result']}` is 1 exactly when `{f['number']}` is {f['side']} the plan's cut-off "
                     f"{f['cut']:.4g}. FI counted the same runs again with the cut-off a quarter lower and a quarter higher: at "
                     f"{len(f['moved'])} of {f['settings']} settings the share of runs moves by half or more:\n" + "\n".join(lines)
                     + "".join(f"\nThe same settings hold for `{o['result']}` (1 when `{o['number']}` is {o['side']} that cut-off)."
                               for o in f["others"][1:]))
    return ("At some settings a yes/no result turns on where the plan put a cut-off.\n"
            + "\n\n".join(parts)
            + "\nAt these settings do not state that the thing happens or does not happen, and rest no conclusion, headline or "
            "sentence of the abstract on it: give the recorded number itself as the results have it, and say that the "
            "answer depends on the cut-off chosen. At the settings that are not among these the share moves by less than half.")
