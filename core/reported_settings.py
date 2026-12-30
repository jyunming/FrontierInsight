"""What the analysis reports for a setting must be what ran at that setting.

The analysis reads FI's per-cell record (``raw/trials.json``) and prints a row, a series or a list per setting. When it
reads a setting under a name the record does not have, every row carries the default (``rate_hz`` = 1 for fourteen
cells that ran at fourteen different rates), and the paper reports an axis nobody varied. This compares what the
analysis reported with the cells that ran, after the run, from FI's own record and never from the script's claims:

* every table of rows in what the analysis reported (the printed result and the summaries it wrote under
  ``data/results/``: a list of dictionaries, or a dictionary of equal-length lists) is read;
* a column whose name is a setting of the grid (the same words, or the same words with a short unit word) is a setting
  column;
* each row's other numbers that FI's cells also returned are matched to the cells that returned them, and the row's setting
  columns are compared with those cells' settings: a row that carries one cell's results under another cell's setting is a
  mismatch. A table in which most verifiable rows do this is flagged.
* when no row can be matched to a cell, a table with one row per cell whose setting column has a single value while the
  grid varies that setting is flagged as a collapsed axis.

Rows that cannot be matched to a cell (a mean over several cells, a derived number) are not judged.

The other way round, :func:`contradicted` reads the numbers printed under the exact name of a result the plan declares, at a
place that names a setting (:func:`core.run_manifest.printed_numbers`), and compares each with what the trials of that
setting returned. A script that read the record wrongly (an entry that does not hold the result written over the one that
does, a default where a list came back empty) prints a number no trial supports, and ran to its end like a good one. The
analysis is free to report another statistic than FI's mean, so what is judged is only what no statistic can give:

* an average, a median, a trimmed mean, a quantile of some trials lies between the smallest and the largest of them; a share
  of yes/no trials lies in the interval of their count. A place that names only some of the settings can be any of the
  settings it leaves open, or all of them pooled, so the bounds are those of all of them together;
* the numbers may be rounded, to the digits they are printed with, and may all be in another decimal unit (a share: a
  percentage, and no other). Any other factor is a fault: a real analysis printed half of what every trial had returned;
* where a trial gave no value, or failed, the analysis may have counted it in some way FI does not know: not judged;
* where the same result is printed twice and one of the two is right, the other is something else when it stands under a
  heading of the script's (a formula's value, a change between two runs) and stays as it is printed. That is said of a heading
  as a whole: every number of it the trials contradict is printed right elsewhere. A number under the result's name and its
  setting alone is the result, whatever is printed beside it.

FI's own value never goes under a heading of the script's: what the script calls ``theory`` would then hold the trials' mean
(:func:`replacements`).
"""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_left
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

SAME_TOLERANCE = 1e-9
#: A table is read only when it has this many rows.
MIN_ROWS = 2
#: A row is matched to a cell only on at least this many returned numbers, one of which tells the cells apart.
MIN_SHARED = 2
#: The most cells a row may match for the match to say anything.
MAX_CANDIDATES = 3


@dataclass
class Mismatch:
    """A table of the analysis's report whose setting column is not what ran."""

    path: str
    column: str
    axis: str
    reported: list[float]
    ran: list[float]
    rows: int
    wrong: int
    collapsed: bool = False
    top: str = ""

    def says(self, supplied: list[str] | None = None) -> str:
        shown = ", ".join(f"{v:g}" for v in self.reported[:3])
        ran = ", ".join(f"{v:g}" for v in self.ran[:6])
        if self.collapsed:
            return (f"`{self.path}` reports `{self.column}` as {shown} in all {self.rows} rows, but the study varied `{self.axis}` "
                    f"over {ran}")
        return (f"`{self.path}` reports `{self.column}` as {shown} in {self.wrong} of {self.rows} rows whose results ran at "
                f"`{self.axis}` = {ran}")


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def same(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= SAME_TOLERANCE * (1.0 + max(abs(float(a)), abs(float(b))))


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", str(name)).lower()) if t]


def names_setting(column: str, axis: str) -> bool:
    """Whether a column is named for a grid setting: the same words, or the same words with one short word added to either
    (a unit: ``rate`` and ``rate_hz``)."""
    c, a = _tokens(column), _tokens(axis)
    if not c or not a:
        return False
    if c == a:
        return True
    longer, shorter = (c, a) if len(c) > len(a) else (a, c)
    if len(longer) != len(shorter) + 1 or not all(t in longer for t in shorter):
        return False
    extra = [t for t in longer if t not in shorter]
    return len(extra) == 1 and len(extra[0]) <= 3


def cells_of(record: Any) -> list[dict[str, Any]]:
    """``[{"cell": {...}, "metrics": {name: [values]}}]`` from FI's per-cell record (``raw/trials.json``)."""
    out = []
    for entry in (record.get("cells") if isinstance(record, dict) else None) or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("cell"), dict):
            continue
        metrics = {}
        for name, m in (entry.get("metrics") or {}).items():
            values = [float(v) for v in (m.get("values") if isinstance(m, dict) else m or []) if _is_number(v)]
            if values:
                metrics[str(name)] = values
        out.append({"cell": entry["cell"], "metrics": metrics,
                    **({"level": entry["level"]} if isinstance(entry.get("level"), dict) and entry["level"] else {})})
    return out


def read_record(quest_root: Path) -> list[dict[str, Any]]:
    try:
        return cells_of(json.loads((Path(quest_root) / "raw" / "trials.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return []


def tables(value: Any, path: str = "") -> list[tuple[str, list[dict[str, Any]]]]:
    """Every table in ``value``: a list of dictionaries, or a dictionary of equal-length lists of numbers."""
    out: list[tuple[str, list[dict[str, Any]]]] = []
    if isinstance(value, list):
        rows = [r for r in value if isinstance(r, dict)]
        if len(rows) >= MIN_ROWS and len(rows) == len(value):
            out.append((path or "(result)", rows))
        for i, v in enumerate(value[:50]):
            out.extend(tables(v, f"{path}[{i}]" if len(value) > 1 else path))
    elif isinstance(value, dict):
        columns = {k: v for k, v in value.items() if isinstance(v, list) and v and all(_is_number(x) for x in v)}
        sizes = {len(v) for v in columns.values()}
        if len(columns) >= 2 and len(sizes) == 1 and next(iter(sizes)) >= MIN_ROWS:
            n = next(iter(sizes))
            out.append((path or "(result)", [{k: columns[k][i] for k in columns} for i in range(n)]))
        for k, v in value.items():
            if isinstance(v, (dict, list)):
                out.extend(tables(v, f"{path}.{k}" if path else str(k)))
    return out


def _varying(cells: list[dict[str, Any]]) -> dict[str, list[float]]:
    """The grid's numeric settings that take more than one value, with the values that ran."""
    axes: dict[str, set[float]] = {}
    for c in cells:
        for a, v in c["cell"].items():
            if _is_number(v):
                axes.setdefault(str(a), set()).add(float(v))
    return {a: sorted(vs) for a, vs in axes.items() if len(vs) > 1}


def _per_record_kind(cells: list[dict[str, Any]], axis: str) -> set[int]:
    """How many records carry ``axis``, counted per kind of record: one count for a study that compares nothing inside
    its runs, and with values compared inside each run (core/in_run.py), one for the settings and one for the records
    per value (whose cells name the value too), so a table of either is one row per record."""
    sizes: dict[int, int] = {}
    for c in cells:
        if axis in c["cell"]:
            sizes[len(c["cell"])] = sizes.get(len(c["cell"]), 0) + 1
    return set(sizes.values())


def _distinct(values: list[float]) -> list[float]:
    out: list[float] = []
    for v in values:
        if not any(same(v, o) for o in out):
            out.append(v)
    return out


class _CellIndex:
    """What :func:`_candidates` asks of the cells' trial values, answered without scanning them all for every printed row:
    each cell's values of a metric sorted once (a value equal to a printed number within :func:`same` is found by bisecting
    a window around it), the mean of those values, the metrics the cells carry, and whether a metric tells the cells apart
    (two values that are not :func:`same` as the first are enough; the full list of distinct values is never built)."""

    def __init__(self, cells: list[dict[str, Any]]) -> None:
        self.cells = cells
        self.names = {k for c in cells for k in c["metrics"]}
        self._sorted: dict[tuple[int, str], list[float]] = {}
        self._mean: dict[tuple[int, str], float] = {}
        self._tells_apart: dict[str, bool] = {}

    def holds(self, i: int, name: str, x: float) -> bool:
        """Whether ``same(x, v)`` for some value ``v`` of cell ``i``'s ``name``, or ``x`` is the mean of those values."""
        key = (i, name)
        values = self._sorted.get(key)
        if values is None:
            raw = self.cells[i]["metrics"][name]
            values = self._sorted[key] = sorted(raw)
            self._mean[key] = sum(raw) / len(raw)
        # ``same`` allows a gap of 1e-9 * (1 + max(|x|, |v|)); the window is a little wider and each value in it is judged
        # by ``same`` itself, so the answer is the one a scan of every value gives.
        w = 2e-9 * (1.0 + abs(x))
        j = bisect_left(values, x - w)
        n = len(values)
        while j < n and values[j] <= x + w:
            if same(x, values[j]):
                return True
            j += 1
        return same(x, self._mean[key])

    def tells_apart(self, name: str) -> bool:
        known = self._tells_apart.get(name)
        if known is None:
            first: float | None = None
            known = False
            for c in self.cells:
                for v in c["metrics"].get(name, ()):
                    if first is None:
                        first = v
                    elif not same(v, first):
                        known = True
                        break
                if known:
                    break
            self._tells_apart[name] = known
        return known


def _candidates(row: dict[str, Any], cells: list[dict[str, Any]], skip: set[str],
                index: _CellIndex | None = None) -> list[dict[str, Any]] | None:
    """The cells that returned the numbers this row carries, or ``None`` when the row cannot be matched to any."""
    index = index or _CellIndex(cells)
    shared = [k for k, v in row.items() if k not in skip and _is_number(v) and k in index.names]
    if len(shared) < MIN_SHARED:
        return None
    matched = [c for i, c in enumerate(cells) if all(
        k not in c["metrics"] or index.holds(i, k, row[k]) for k in shared)
        and any(k in c["metrics"] for k in shared)]
    if not matched or len(matched) > MAX_CANDIDATES or not any(index.tells_apart(k) for k in shared):
        return None
    return matched


def problems(cells: list[dict[str, Any]], reported: list[tuple[str, Any]]) -> list[Mismatch]:
    """The tables in ``reported`` (``[(where, value)]``: the printed result, the summaries) whose setting columns are not what
    ran, judged against ``cells`` (:func:`cells_of`)."""
    varying = _varying(cells)
    if len(cells) < 3 or not varying:
        return []
    out: list[Mismatch] = []
    index = _CellIndex(cells)
    for where, value in reported:
        for path, rows in tables(value, where if where else ""):
            # Only a table of the printed result can be taken out of it, by the key it sits under.
            root = "" if where else path.split(".")[0].split("[")[0]
            columns = {}
            for k in {k for r in rows for k in r}:
                axis = next((a for a in varying if names_setting(k, a)), None)
                if axis and all(_is_number(r.get(k)) for r in rows):
                    columns[k] = axis
            if not columns:
                continue
            skip = set(columns)
            nearest = [_candidates(row, cells, skip, index) for row in rows]  # the same for every column of the table
            for column, axis in sorted(columns.items()):
                verified = wrong = 0
                reported_values: list[float] = []
                ran_values: list[float] = []
                for row, near in zip(rows, nearest):
                    if near is None:
                        continue
                    verified += 1
                    actual = [float(c["cell"][axis]) for c in near if _is_number(c["cell"].get(axis))]
                    if actual and not any(same(row[column], a) for a in actual):
                        wrong += 1
                        reported_values.append(float(row[column]))
                        ran_values.extend(actual)
                if verified and wrong >= max(1, math.ceil(0.5 * verified)):
                    out.append(Mismatch(path, column, axis, _distinct(reported_values), _distinct(ran_values), len(rows), wrong,
                                        top=root))
                elif not verified and len(rows) in _per_record_kind(cells, axis):
                    values = _distinct([float(r[column]) for r in rows])
                    if len(values) == 1:
                        out.append(Mismatch(path, column, axis, values, varying[axis], len(rows), len(rows), collapsed=True,
                                            top=root))
    return out


def reported_of(quest_root: Path, result_json: Any) -> list[tuple[str, Any]]:
    """What the analysis reported: the printed result, and the small JSON summaries it wrote under ``data/results/``."""
    out: list[tuple[str, Any]] = []
    if result_json:
        out.append(("", result_json))
    folder = Path(quest_root) / "data" / "results"
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            if path.stat().st_size <= 2_000_000:
                out.append((path.stem, json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            continue
    return out


def directive(found: list[Mismatch], cells: list[dict[str, Any]]) -> str:
    """What to tell the repair of the analysis: plain, naming each table and the setting it reads wrongly. The instruction is
    the last thing in it."""
    lines = [f"- {m.says()}" for m in found[:5]]
    axes = ", ".join(f"`{a}`" for a in list(_varying(cells))[:6])
    return (
        "FI compared what the analysis reports for each setting with the settings that really ran, and they differ:\n"
        + "\n".join(lines)
        + f"\n\nThe study's settings are {axes}. Read each row's setting from the cell its results come from "
        "(`entry[\"cell\"][<setting>]`, by the name the study gives it), never from a default, so every row carries "
        "the setting it was run at. Change nothing else."
    )


def plain_note(found: list[Mismatch]) -> str:
    return ("what the analysis reports for a setting is not what ran at it ("
            + "; ".join(m.says() for m in found[:3]) + ")")


def writer_note(found: list[Mismatch]) -> str:
    names = ", ".join(f"`{m.path}`" for m in found[:4])
    return (f"{plain_note(found)}. The values reported in {names} are left out. Do not report, describe or quote a value for a "
            "setting from them: say plainly, in the discussion, that the per-setting results were reported under the wrong "
            "setting and are left out.")


def keys_to_leave_out(found: list[Mismatch]) -> list[str]:
    """The names to take out of the printed result: the top-level key of each table and the wrongly read column."""
    keys = []
    for m in found:
        for name in (m.top, m.column):
            if name and name not in keys:
                keys.append(name)
    return keys


# ---- the numbers printed under a result's own name ----------------------------------------------------------------------

#: A result can be printed in another decimal unit (a percentage, milli-units): one power of ten for all its numbers.
_UNITS = range(-12, 13)
#: A share is a number up to 1 or a percentage.
_SHARE_UNITS = (0, 2)
#: The digits a script rounds a result to at the most, when its numbers do not show it (every one of them is 0.0).
_ROUNDED_TO = 6
#: The significant digits two numbers are compared to: those the paper prints (core/paper_values.py ``sig``).
_COMPARED = 4


RIGHT, WRONG, OPEN, OTHER = "right", "wrong", "open", "other"


@dataclass
class Place:
    """A number the analysis prints for a declared result, with the trials of the settings its place can be."""

    result: str
    setting: str  # as the place names it
    printed: float
    path: tuple[Any, ...]  # the keys of the printed result that lead to the number
    at: frozenset[int]  # those settings, by their number in the result's record
    settings: tuple[tuple[str, Any], ...]  # the settings the place names
    values: list[float]  # what the trials there gave
    low: float = 0.0
    high: float = 0.0
    #: ``RIGHT`` (the trials can give it), ``WRONG`` (they contradict it), ``OPEN`` (a trial there gave no value: not judged) or
    #: ``OTHER`` (the result is printed right at another place, so this number, under a heading, is something else).
    verdict: str = OPEN
    called: tuple[str, ...] = ()  # the script's own names over the number that are no setting

    @property
    def mean(self) -> float | None:
        """FI's own value there."""
        return math.fsum(self.values) / len(self.values) if self.values else None

    def says(self) -> str:
        n, mean = len(self.values), f"{self.mean or 0.0:.4g}"
        held = f"FI's record of the {n} trials there gives {mean}" if n > 1 else f"the trial there gave {mean}"
        return f"`{self.result}` at {self.setting}: printed {self.printed:.4g}, {held}"


def _decimals(value: float) -> int:
    """How many decimals a printed number shows (a whole number shows none, however it is written)."""
    if float(value).is_integer():
        return 0
    return max(0, -int(Decimal(repr(value)).normalize().as_tuple().exponent))


def _shown_decimals(value: Any) -> int:
    """The most decimals any number of a printed result shows."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return max((_shown_decimals(v) for v in value), default=0)
    return _decimals(value) if _is_number(value) else 0


def _bounds(cells: list[dict[str, Any]], name: str, share: bool) -> tuple[float, float]:
    """The smallest and the largest number the trials of ``cells`` can give for ``name`` by any average, median or quantile
    of them; for a share of yes/no trials, the ends of the intervals of their counts."""
    from .stats import wilson_interval

    ends: list[float] = []
    for c in cells:
        values = c["metrics"][name]
        interval = wilson_interval(sum(values), len(values)) if share and set(values) <= {0.0, 1.0} else None
        ends += interval or (min(values), max(values))
    return min(ends), max(ends)


def _digits(value: float) -> int:
    """How many significant digits a printed number shows."""
    return len(Decimal(repr(value)).normalize().as_tuple().digits)


def _wrong(prints: list[tuple[float, float, float]], unit: float, rest: Any) -> set[int]:
    """Which of ``prints`` (``(printed, low, high)``) lie outside their bounds, the record's numbers taken in ``unit``. All
    are rounded alike: to the most decimals one of them shows, or to the most significant digits (two at the fewest, and
    :data:`_COMPARED` at the most: numbers that read the same in the paper do not contradict each other).
    Whole numbers are a rounding only of a result that goes beyond 1, and numbers that are all 0 show no digits (then the
    decimals of ``rest``, the whole printed result, are taken)."""
    decimals = max(_decimals(p) for p, _lo, _hi in prints)
    if not decimals and (not any(p for p, _lo, _hi in prints) or max(max(abs(lo), abs(hi)) for _p, lo, hi in prints) * unit <= 1):
        decimals = min(_shown_decimals(rest), _ROUNDED_TO) or 1
    digits = min(_COMPARED, max(2, *(_digits(p) for p, _lo, _hi in prints)))
    out: set[int] = set()
    for i, (p, lo, hi) in enumerate(prints):
        spare = 0.5 * max(10.0 ** -decimals, 10.0 ** (math.floor(math.log10(abs(p))) - digits + 1) if p else 0.0)
        spare += SAME_TOLERANCE * max(abs(lo * unit), abs(hi * unit))
        if not lo * unit - spare <= p <= hi * unit + spare:
            out.add(i)
    return out


class _Ran:
    """The settings that ran, found by the values a place names."""

    def __init__(self, cells: list[dict[str, Any]], grid: dict[str, list[Any]]) -> None:
        from .run_manifest import _same, freeze

        exact: dict[tuple[str, Any], set[int]] = {}
        for i, c in enumerate(cells):
            for axis, v in c["cell"].items():
                exact.setdefault((str(axis), freeze(v)), set()).add(i)
        self._freeze = freeze
        self._with = {(a, freeze(v)): set().union(*(exact[(a, freeze(u))] for u in vs if _same(u, v)))
                      for a, vs in grid.items() for v in vs}
        self._found: dict[Any, frozenset[int]] = {}

    def at(self, pairs: frozenset[tuple[str, Any]]) -> frozenset[int]:
        key = frozenset((a, self._freeze(v)) for a, v in pairs)
        if key not in self._found:
            self._found[key] = frozenset(set.intersection(*(self._with.get(k, set()) for k in key)))
        return self._found[key]


def printed_places(record: Any, protocol: dict[str, Any] | None, result_json: Any) -> list[Place]:
    """Every number of the printed result under the name of a declared result at a place FI can read, each judged against
    FI's record of the trials (``raw/trials.json``; see the module docstring). Nothing for a study that searches for a best
    design: its analysis reads the search's own evaluations, which this record does not hold."""
    from . import metric_spec as _spec

    protocol = protocol if isinstance(protocol, dict) else {}
    if protocol.get("optimisation") or not result_json:
        return []
    raw = [c for c in (record.get("cells") if isinstance(record, dict) else None) or [] if isinstance(c, dict)]
    shares = _spec.proportion_ids(protocol)
    out: list[Place] = []
    for spec in protocol.get("metrics") or []:
        name = str(spec.get("id") or "") if isinstance(spec, dict) else ""
        kind = str(spec.get("kind") or "mean").strip().lower() if name else ""
        if name and _spec.KIND_ALIASES.get(kind, kind) in _spec.KINDS:
            read = _places_of(raw, name, name in shares, result_json)
            _judge(read, result_json, _SHARE_UNITS if name in shares else _UNITS)
            out.extend(q for places in read.values() for q in places)
    return out


def contradicted(record: Any, protocol: dict[str, Any] | None, result_json: Any) -> list[Place]:
    """The numbers of :func:`printed_places` that FI's record contradicts."""
    return [q for q in printed_places(record, protocol, result_json) if q.verdict == WRONG]


def _places_of(raw: list[dict[str, Any]], name: str, share: bool, result_json: Any) -> dict[tuple[str, ...], list[Place]]:
    """The numbers printed for the result ``name``, by what the part of the printed result they stand in is called
    (``("by_setting",)``)."""
    from . import run_manifest as _manifest

    here = [c for c in raw if isinstance(c.get("cell"), dict) and isinstance(c.get("metrics"), dict) and name in c["metrics"]]
    cells = cells_of({"cells": here})
    if not cells:
        return {}
    lost = frozenset(i for i, c in enumerate(here) if name not in cells[i]["metrics"] or _without_value(c, name))
    grid: dict[str, list[Any]] = {}
    for c in cells:
        for axis, v in c["cell"].items():
            grid.setdefault(str(axis), []).append(v)
    grid = {a: _manifest.distinct(vs) for a, vs in grid.items()}
    ran = _Ran(cells, grid)
    of: dict[frozenset[int], tuple[list[float], float, float, str]] = {}
    out: dict[tuple[str, ...], list[Place]] = {}
    for p in _manifest.printed_numbers(result_json, name, grid, [c["cell"] for c in cells]):
        at = ran.at(p.pairs)
        if not at:
            continue
        if at not in of:
            values = [v for i in at for v in cells[i]["metrics"].get(name) or []]
            of[at] = ((values, 0.0, 0.0, OPEN) if at & lost else
                      (values, *_bounds([cells[i] for i in at], name, share), RIGHT))
        named = tuple(sorted(p.pairs, key=lambda x: x[0]))
        setting = ", ".join(f"{a}={_fmt(v)}" for a, v in named if len(grid[a]) > 1)
        out.setdefault(p.called, []).append(Place(name, setting or "the study's one setting", float(p.value), p.path, at, named, *of[at], p.called))
    return out


def _judge(read: dict[tuple[str, ...], list[Place]], result_json: Any, units: Any = _UNITS) -> None:
    """Mark the numbers of one result (:func:`_places_of`) that no statistic of their trials gives, in any of ``units``."""
    wrong: dict[tuple[str, ...], list[Place]] = {}
    for called, places in read.items():
        judged = [q for q in places if q.verdict != OPEN]
        prints = [(q.printed, q.low, q.high) for q in judged]
        found = _wrong(prints, 1.0, result_json) if prints else set()
        if found and any(q.printed for q in judged) and any(not _wrong(prints, 10.0 ** e, result_json) for e in units):
            found = set()
        wrong[called] = [judged[i] for i in found]
        for q in wrong[called]:
            q.verdict = WRONG
    for called, found_here in wrong.items():
        right = [o.at for other, places in read.items() if other != called for o in places if o.verdict == RIGHT]
        if called and all(any(q.at & at for at in right) for q in found_here):
            for q in found_here:
                q.verdict = OTHER


def value_note(found: list[Place], limit: int = 3) -> str:
    """What the comparison found, for a log line and a record: one number of each result first, then further ones."""
    return "; ".join(q.says() for q in shown_first(found)[:limit]) + _more(found, limit, "; ")


def shown_first(found: list[Place]) -> list[Place]:
    """``found`` with one number of each result first."""
    first = list({q.result: q for q in reversed(found)}.values())[::-1]
    return [*first, *(q for q in found if not any(q is f for f in first))]


def _more(found: Any, limit: int, sep: str) -> str:
    return f"{sep}and {len(found) - limit} more" if len(found) > limit else ""


def value_directive(found: list[Place]) -> str:
    """What to tell the repair of the analysis: each printed number beside FI's, then what to do."""
    return ("FI compared the numbers the analysis prints for each result with what the trials of that setting returned (the "
            f"record FI_TRIALS holds), and {_NO_STATISTIC}:\n" + "\n".join(f"- {q.says()}" for q in shown_first(found)[:12])
            + _more(found, 12, "\n- ") + "\n\n" + VALUE_REPAIR)


def small_run_directive(said: list[str], script: str) -> str:
    """The same for FI's small run (``said``: :meth:`Place.says` of each number), before the study runs."""
    return (f"FI's small run: the study's analysis ({script}) prints numbers for results of the plan that the trials it read "
            f"contradict ({_NO_STATISTIC}): " + "; ".join(said[:6]) + _more(said, 6, "; ") + ". " + VALUE_REPAIR)


_NO_STATISTIC = "no average, median or rounding of those trials gives these"
#: What the repair of an analysis that prints numbers the trials contradict is asked to do.
VALUE_REPAIR = ("Find out why the analysis does not get the numbers the record holds, and repair that: for example an entry of "
                "the record that does not hold the result is written over the one that does, or a default is used where a name, "
                "a setting or a list was not found. Never print a default for a result that was not found. A number that does "
                "not come from the trials (a formula's value, a reference) gets a name of its own. Do not type in the "
                "numbers above. Change nothing else.")


def value_writer_note(found: list[Place], figures: list[str]) -> str:
    """For the writer, when the repairs did not settle it: FI's values are the results, the script's are gone."""
    names = ", ".join(f"`{n}`" for n in dict.fromkeys(q.result for q in found))
    drawn = ", ".join(f"`{f}`" for f in figures)
    return (f"The study's analysis script printed numbers for {names} that the trials contradict. FI's record of the trials is "
            f"right, and the results hold FI's own values: report {names} from them and from FI's tables. The fault is in the "
            "script that summed up the trials, not in the simulation: do not say that the simulation or the model failed for it."
            + (f" FI took {drawn} out of the figures, because the script drew those numbers there: do not include, cite or "
               "describe any of them." if figures else ""))


def replacements(places: list[Place]) -> list[dict[str, Any]]:
    """For each result with a contradicted number, what stands at each place it is printed (``needs/RESULT_CHECK.json``):
    ``value`` is the printed number where the trials can give it or it is something else, else FI's own value there; ``None``
    where the place names several settings or no trial gave a value. Under a heading of the script's (``theory``, ``change``)
    FI cannot tell what the number was meant to be: it goes, and FI's value (``own``) stands under its setting alone.
    :func:`with_recorded` puts them in."""
    names = {q.result for q in places if q.verdict == WRONG}
    out = []
    for q in (q for q in places if q.result in names):
        stays, own = q.verdict in (RIGHT, OTHER), q.mean if len(q.at) == 1 else None
        out.append({"quantity": q.result, "setting": q.setting, "path": list(q.path), "printed": q.printed, "verdict": q.verdict,
                    "value": q.printed if stays else None if q.called else own, "trials": len(q.values),
                    **({"own": own} if q.called and not stays and own is not None else {})})
    return out


def with_recorded(result_json: Any, replaced: list[dict[str, Any]], plan_ids: Any = ()) -> Any:
    """``result_json`` with the numbers of ``replaced`` (:func:`replacements`) at their places. What else the script prints
    under the name of such a result goes: a number at no setting FI can read (one for the whole study), and its counts and
    lists of the trials (``plan_ids``: the results of the plan, never taken for such a list). FI's values for the numbers taken
    out under a heading of the script's (``own``) follow, each under its setting."""
    from . import typed_results as _typed

    values = {tuple(r["path"]): r.get("value") for r in replaced}
    wrong = {tuple(r["path"]) for r in replaced if r.get("value") != r.get("printed")}
    names = {str(r["quantity"]) for r in replaced}
    beside = _typed.with_trial_keys(names, {str(i) for i in plan_ids}) - names

    def settled(value: Any, path: tuple[Any, ...]) -> Any:
        """The value at ``path`` under a result's name; ``None`` when nothing of it stays."""
        under = [p for p in values if p[: len(path)] == path]
        if path in values:
            return values[path]
        if under and not any(p in wrong for p in under):
            return value  # with what stands beside its numbers (an interval)
        if under and isinstance(value, dict):
            return {k: v for k, x in value.items() if (v := settled(x, (*path, k))) is not None} or None
        return [settled(x, (*path, i)) for i, x in enumerate(value)] if under and isinstance(value, list) else None

    def walk(node: Any, path: tuple[Any, ...]) -> Any:
        if isinstance(node, list):
            return [walk(v, (*path, i)) for i, v in enumerate(node)]
        if not isinstance(node, dict):
            return node
        out = {}
        for k, v in node.items():
            if str(k) in names:
                v = settled(v, (*path, k))
                if v is None:
                    continue
            elif str(k) in beside:
                continue
            else:
                v = walk(v, (*path, k))
            out[k] = v
        return out

    if not replaced:
        return result_json
    out = walk(result_json, ())
    if isinstance(out, dict):
        for r in replaced:
            if "own" in r and isinstance(at := out.setdefault(str(r["setting"]), {}), dict):
                at.setdefault(str(r["quantity"]), r["own"])
    return out


def _fmt(value: Any) -> str:
    return f"{value:g}" if _is_number(value) else str(value)


def _without_value(entry: dict[str, Any], name: str) -> bool:
    """Whether a trial of this setting gave no number for ``name``: it returned none, left the name out, or failed."""
    metric = entry["metrics"][name]
    values = (metric.get("values") if isinstance(metric, dict) else metric) or []
    ended = entry.get("ok")
    return (bool(entry.get("failed")) or any(not _is_number(v) for v in values)
            or (_is_number(ended) and len(values) < ended))
