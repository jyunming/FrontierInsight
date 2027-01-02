"""The tables a study has to give, declared by its plan and built by FI from its own record.

A commission says how each result is checked, often as a table ("rows the four mixers, columns the eight speeds"). The plan
had no place to say so, the writer never saw it, and FI's own table pools the other settings into a range, so the tables a
study was asked for were missing from its paper although every number in them was in the record.

``protocol.tables`` names each one by settings and results only, never by a number::

    {"shows": ["yield"], "rows": ["mixer", "guard"], "columns": "speed", "at": {"load": 2, "mixer": ["M1", "M2"]},
     "empty": {"says": "not settled", "metric": "contrast", "below": 0.05}}

* ``shows``: the results, one table for each. ``columns`` null: the results themselves are the columns of one table.
* ``at``: the value every other setting of the study is held at (one value), or the values of a row or column setting the table
  is limited to (a list). A setting with several values that is neither is refused: the cell would have no single value.
* ``from``: the smallest (``"smallest"``) or largest value of ``columns`` from which a condition holds, there and at every value
  sampled beyond it. ``conditions`` lists the conditions, each a list of ``{"metric", "at_least" | "at_most" | "above" | "below"}`` that must hold
  together; ``shows`` is left out. FI finds the two sampled values the change lies between from its own record. ``"ranges"``
  gives instead every range of the sampled values at which a condition holds (a band that opens and closes again). ``"lowest"``
  or ``"highest"`` gives the lowest or highest value each result of ``shows`` takes along ``columns``, and every sampled value
  it is taken at: a flat minimum is a range, not the one point a script happened to pick.
* ``empty``: what a cell with no number means, as a rule FI checks in the record. A cell with no number the rule does not
  explain says "n/a", one the study did not run "n/r"; the caption says what each mark in the table means.

This module is pure: :func:`parse` reads and checks the declarations, :func:`tables` builds the markdown. The engine puts it in
the paper with the table of the results the topic asks for (core/asked_results.py).
"""

from __future__ import annotations

import json
import math
import operator
import re
from pathlib import Path
from typing import Any

from . import capped_values as _capped

#: What the tables show and which one is not made, as the last write left it.
RECORD = Path(".fi") / "asked_tables.json"

#: The most tables a paper takes, and the most numbers in one: more is a data file.
MAX_TABLES, MAX_ROWS, MAX_COLUMNS = 12, 20, 16
RESULTS = "results"  # the columns are the results
#: How a condition compares a result with its limit: the sign a table prints, and the comparison itself.
SIDES = {"at_least": ("≥", operator.ge), "at_most": ("≤", operator.le), "above": (">", operator.gt), "below": ("<", operator.lt)}
NO_VALUE, NOT_RUN, NO_ERROR, EMPTY = "n/a", "n/r", "n/e", "–"
_NOTES = {NO_VALUE: "the run gave no number", NOT_RUN: "not run",
          NO_ERROR: "no run recorded an error above 0 for its value, so which one is the largest or smallest is not known"}
#: How many characters a line of a table holds in the paper's smallest table size, and what each column adds to its text.
_LINE, _GAP = 130.0, 2.4

DIRECTIVE_TEXT = (
    "When the study is asked for a table of its results over its settings, declare it in `protocol.tables`, a list, and none "
    "nobody asked for (a result along many values of a setting is a figure); FI builds each one from its record, so write no "
    "number of a result: "
    '`{"shows": ["<metric id>", ...], "rows": ["<setting>", ...], "columns": "<setting, or null when the results are the columns>", '
    '"at": {"<every other setting of grid with several values, and of in_each_run when the result is kept for each>": <the one value the table is at>, "<a row or column setting>": '
    '[<only these of its values>]}, "empty": {"says": "<what a cell with no number means, in two or three words>", "metric": '
    '"<the metric that decides it>", "below": <number>}}` (`above` for the other side; leave `empty` out when no rule explains '
    "a missing number). Each result in `shows` gets its own table unless `columns` is null. When the study is asked from which "
    "value of a setting on a result meets a limit (a smallest size, a threshold crossed), declare the table as "
    '`{"from": "smallest", "columns": "<that setting>", "rows": [...], "at": {...}, "conditions": [[{"metric": "<metric id>", '
    '"at_least": <number>}, {"metric": "<metric id>", "at_most": <number>}]]}`: `smallest` when the limits must hold at the '
    "value and at every larger one sampled, `largest` for every smaller one; the entries of one inner list hold together, and "
    "each inner list is one column. Each limit is written as the study words it, for whether a result equal to it counts: "
    "`at_least` (≥) or `at_most` (≤) when it does, `above` (>) or `below` (<) when it does not (\"below 5\", \"< 5\" and "
    "\"fails at least 5\" are all `below`). FI finds the two sampled values the change lies between. When it is asked where along a "
    'setting a result meets a limit or misses it (bands, windows, gaps), write `"from": "ranges"` with the same `conditions`: FI '
    "gives every range of values at which they hold. When it is asked for the lowest or highest value along a setting and where "
    'it falls, write `"from": "lowest"` or `"highest"` with the results in `shows` and no `conditions`. When the study asks what a '
    "remedy or an alternative changes, these tables are given for the study with it and without it: make its setting a row, or, "
    "when it has its own result, declare a second table.")


def _study(protocol: Any) -> dict[str, Any]:
    """The protocol with its settings where a measurement has them: a search for the best design keeps its scan, the scan's
    parts and what every evaluation goes through inside its own block (``protocol.optimisation``), and they are the study's
    settings all the same."""
    protocol = protocol if isinstance(protocol, dict) else {}
    block = protocol.get("optimisation")
    if not isinstance(block, dict):
        return protocol
    return {**protocol, **{part: block.get(part) for part in ("grid", "sub_studies", "in_each_run")}}


def _settings(protocol: dict[str, Any]) -> dict[str, list[Any]]:
    protocol = _study(protocol)
    out: dict[str, list[Any]] = {}
    for part in ("grid", "in_each_run"):
        for name, values in (protocol.get(part) or {}).items() if isinstance(protocol.get(part), dict) else ():
            out[str(name)] = list(values) if isinstance(values, (list, tuple)) else [values]
    return out


def _has(values: list[Any], value: Any) -> bool:
    from . import paper_values as _values

    return any(_values._key_names(v, value) for v in values)


#: The kinds of table that look along ``columns``: from which value limits hold, where they hold, where a result is extreme.
FROM_WHICH, EXTREMES = ("smallest", "largest", "ranges"), ("lowest", "highest")


def _names(value: Any) -> list[str]:
    value = [value] if isinstance(value, str) else value
    return [str(v).strip() for v in value if str(v).strip()] if isinstance(value, (list, tuple)) else []


def results_named(tables: Any) -> set[str]:
    """Every result the declared ``tables`` show or decide by, as written."""
    out: set[str] = set()
    for entry in tables if isinstance(tables, list) else []:
        if not isinstance(entry, dict):
            continue
        out |= set(_names(entry.get("shows")))
        groups = entry.get("conditions") if isinstance(entry.get("conditions"), list) else []
        rules = [r for g in groups for r in (g if isinstance(g, list) else [g])] + [entry.get("empty")]
        out |= {str(r["metric"]).strip() for r in rules if isinstance(r, dict) and r.get("metric")}
    return out - {""}


def with_their_results(protocol: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    """``protocol`` with the ``metrics`` entries of ``answer`` that its tables name and the protocol lacks (one the plan
    worked out from another result, ``derived``, becomes one each run returns); ``protocol`` itself when there is none."""
    metrics = [m for m in protocol.get("metrics") or [] if isinstance(m, dict)]
    lacking = results_named(answer.get("tables")) - {str(m.get("id") or "").strip() for m in metrics}
    given = answer.get("metrics") if isinstance(answer.get("metrics"), list) else []
    new = [m for m in given if isinstance(m, dict) and str(m.get("id") or "").strip() in lacking]
    if not new:
        return protocol
    ids = {str(m["id"]).strip() for m in new}
    out = {**protocol, "metrics": [*metrics, *new]}
    if isinstance(protocol.get("derived"), list):
        out["derived"] = [d for d in protocol["derived"] if not (isinstance(d, dict) and str(d.get("id") or "").strip() in ids)]
        if not out["derived"]:
            del out["derived"]
    return out


def _conditions(entry: dict[str, Any], metrics: set[str]) -> tuple[list[list[tuple[str, str, float]]], list[str]]:
    """``(the conditions of a "from which value" table, what is wrong with them)``: each a list of ``(metric, side, limit)``."""
    out: list[list[tuple[str, str, float]]] = []
    raw = entry.get("conditions")
    for group in raw if isinstance(raw, list) else []:
        rules = []
        for rule in group if isinstance(group, list) else [group]:
            side = next((s for s in SIDES if isinstance(rule, dict) and isinstance(rule.get(s), (int, float))
                         and not isinstance(rule.get(s), bool)), None)
            name = str(rule.get("metric") or "").strip() if isinstance(rule, dict) else ""
            if side is None or name not in metrics:
                return [], ["each entry of `conditions` needs a `metric` of the plan and a number as `at_least`, `at_most`, "
                            "`above` or `below`"]
            rules.append((name, side, rule[side]))
        if rules:
            out.append(rules)
    if entry.get("from") not in FROM_WHICH:
        return [], ['`from` must be "smallest", "largest" or "ranges" with `conditions`, or "lowest" or "highest" with `shows`']
    return out, [] if out else ["`conditions` names no condition"]


def _one(entry: dict[str, Any], settings: dict[str, list[Any]], grid: set[str], metrics: set[str],
         protocol: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``(the declaration as FI reads it, what is wrong with it)``."""
    from . import optimise_search as _search

    why: list[str] = []
    shows, rows = _names(entry.get("shows")), _names(entry.get("rows"))
    columns = entry.get("columns")
    columns = str(columns).strip() if columns not in (None, "", RESULTS) else RESULTS
    held = {str(k).strip(): v for k, v in entry["at"].items()} if isinstance(entry.get("at"), dict) else {}
    conditions: list[list[tuple[str, str, float]]] = []
    along = bool(entry.get("from") or entry.get("conditions"))
    if entry.get("from") in EXTREMES and not entry.get("conditions"):
        why = ([] if shows else ["`shows` names no result"]) + (
            [] if columns != RESULTS else ["`columns` must name the setting along which the result is looked at"])
    elif along:
        shows = []
        conditions, why = _conditions(entry, metrics)
        if columns == RESULTS:
            why.append("`columns` must name the setting whose value is looked for")
    elif not shows:
        why.append("`shows` names no result")
    why += [f"{m} is not a result of `metrics`" for m in shows if m not in metrics]
    axes = rows + ([columns] if columns != RESULTS else [])
    if not rows:
        why.append("`rows` names no setting")
    why += [f"{a} is not a setting of `grid` or `in_each_run`" for a in [*axes, *held] if a not in settings]
    if len(set(axes)) != len(axes):
        why.append("a setting is named twice in `rows` and `columns`")
    not_set: dict[str, str] = {}
    if not why:
        # A setting with no value of its own in the part the table shows is at the value FI's record holds for it there.
        not_set = _search.not_set_words(protocol, [a for a in axes if a in grid and len(settings[a]) > 1],
                                        {a: v for a, v in held.items() if a in grid and not isinstance(v, (list, tuple))})
        held.update({a: settings[a][0] for a in not_set if a not in axes and a in settings})
        for name, value in held.items():
            many = isinstance(value, (list, tuple))
            if many and name not in axes:
                why.append(f"`at` gives {name} several values, and it is neither a row nor a column")
            why += [f"{name} does not take the value {v}" for v in (value if many else [value]) if not _has(settings[name], v)]
        why += [f"{a} takes several values and is neither a row, a column nor held in `at`"
                for a in settings if a in grid and len(settings[a]) > 1 and a not in axes and a not in held]
    empty = entry.get("empty")
    if empty not in (None, {}, ""):
        side = next((s for s in ("below", "above") if isinstance(empty, dict) and isinstance(empty.get(s), (int, float))
                     and not isinstance(empty.get(s), bool)), None)
        says = " ".join(str(empty.get("says") or "").split())[:60] if isinstance(empty, dict) else ""
        if side is None or not says or str(empty.get("metric") or "").strip() not in metrics:
            why.append("`empty` needs `says`, a `metric` of the plan and a number as `below` or `above`")
            empty = None
        else:
            empty = {"says": says, "metric": str(empty["metric"]).strip(), "side": side, "limit": empty[side]}
    else:
        empty = None

    def values_of(axis: str) -> list[Any]:
        want = held.get(axis)
        if want is None:
            return settings[axis]
        return [v for v in settings[axis] if _has(list(want) if isinstance(want, (list, tuple)) else [want], v)]

    if not why:
        n_rows = 1
        for a in rows:
            n_rows *= len(values_of(a))
        n_columns = len(conditions) or (len(shows) if along or columns == RESULTS else len(values_of(columns)))
        if n_rows > MAX_ROWS or n_columns > MAX_COLUMNS:
            why.append(f"it has {n_rows} rows and {n_columns} columns, more than the {MAX_ROWS} and {MAX_COLUMNS} a page takes: "
                       "limit a setting to some of its values in `at`, or leave the table out when a figure shows it")
        numbers = [v for v in values_of(columns) if isinstance(v, (int, float)) and not isinstance(v, bool)] if along else []
        if along and (len(numbers) < 2 or len(numbers) != len(values_of(columns))):
            why.append(f"{columns} does not take two or more numbers to look among")
    if why:
        return {}, why
    return {"from": entry["from"] if along else None, "conditions": conditions, "shows": shows, "columns": columns, "axes": {a: values_of(a) for a in axes}, "rows": rows,
            "at": {k: v for k, v in held.items() if k not in axes}, "not_set": not_set, "empty": empty}, []


#: The most limits one table shows side by side: a table joined from several stays readable on a line of the page.
MAX_LIMITS = 5


def _joined_limits(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``tables`` with those that ask where limits hold over the same rows, along the same setting, at the same other
    settings made one, a column for each limit: a plan that declared one table for each of three limits of one result gave three
    tables under one caption, and took the room of two others. The limits of one result stand in rising order, a set of several
    limits last."""
    out: list[dict[str, Any]] = []
    for t in tables:
        same = next((o for o in out if t["conditions"] and o["conditions"] and len(o["conditions"]) + len(t["conditions"]) <= MAX_LIMITS
                     and all(o[k] == t[k] for k in ("from", "columns", "rows", "at", "axes", "not_set"))), None)
        if same is None:
            out.append({**t})
            continue
        rules = [*same["conditions"], *(c for c in t["conditions"] if c not in same["conditions"])]
        order = list(dict.fromkeys(c[0][0] for c in rules))
        same["conditions"] = sorted(rules, key=lambda c: (False, order.index(c[0][0]), c[0][2]) if len(c) == 1 else (True, 0, 0))
    return out


def parse(protocol: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """``(the tables FI can build, the problems)`` of ``protocol.tables``: a declaration with a problem is no table."""
    protocol = _study(protocol)
    raw = protocol.get("tables")
    if raw in (None, "", []):
        return [], []
    if not isinstance(raw, list):
        return [], ["`tables` must be a list with one entry for each table"]
    settings = _settings(protocol)
    grid = set(protocol["grid"]) if isinstance(protocol.get("grid"), dict) else set()
    metrics = {str(m["id"]).strip() for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("id")}
    out: list[dict[str, Any]] = []
    problems: list[str] = []
    for n, entry in enumerate(raw, 1):
        got, why = _one(entry, settings, grid, metrics, protocol) if isinstance(entry, dict) else ({}, ["it must be a mapping"])
        problems += [f"table {n}: {w}" for w in why]
        if got:
            out.append(got)
    out = _joined_limits(out)
    count = sum(1 if t["columns"] == RESULTS or t["from"] else len(t["shows"]) for t in out)
    if count > MAX_TABLES:
        problems.append(f"{count} tables are declared, more than the {MAX_TABLES} a paper takes: put results side by side "
                        "(`columns` null) or leave out those nobody asked for")
    return out, problems


def asked_lines(commission: Any) -> list[str]:
    """What the commission asks for as a table: each success item whose check names one, in its words."""
    items = commission.get("success") if isinstance(commission, dict) else None
    out = []
    for item in items if isinstance(items, list) else []:
        said = " ".join(str(item.get("verify") or "").split()) if isinstance(item, dict) else ""
        if re.search(r"\btables?\b", said, re.I):
            out.append(f"{' '.join(str(item.get('condition') or '').split())[:400]} (checked by: {said[:400]})")
    return out


def problems(protocol: Any, commission: Any = None) -> list[str]:
    """What the plan is asked about its tables: the problems of those it declares, or, when it declares none and the
    commission asks for some, the commission's own words. An empty list is the plan's answer that none is of this kind."""
    declared, wrong = parse(protocol)
    if declared or wrong or (isinstance(protocol, dict) and protocol.get("tables") == []):
        return wrong
    asked = asked_lines(commission)
    return ["the study is asked for tables and the plan declares none. Declare each whose cells are results of the study at its "
            "settings, or where along a setting a limit is met or a result is lowest or highest (one that needs another value "
            "worked out over several settings is not one of these; write [] when none is). Asked: " + " | ".join(asked)
            ] if asked else []


# ---------------------------------------------------------------------------------------------------------------------
# the tables, from the record
# ---------------------------------------------------------------------------------------------------------------------

#: Said once in a table that has both cells with a ± and cells without one, since a reader sees only that the second kind has none.
NO_SPREAD = "a value with no ± has no spread to show: its trials gave one value, or there were too few of them to measure one"

#: Values of one table that agree to this many significant figures are one value as far as the decimals go, and a table
#: of values near one another is not given more figures than this.
_DISTINCT = 5
#: A table whose spread is fewer steps of its last place than this has its decimals grown when two values would print alike.
_STEPS = 10
#: The most significant figures a value takes on to show its error's last place (those of the column's largest value). A finer
#: error is said to be below the last place shown (``0.465991 ± <1e-6``): more figures than this say nothing to a reader.
_MOST_FIGURES = 6


def _written(values: list[float], halves: list[float] | tuple[()] = (), plain: list[float] | None = None) -> Any:
    """How the numbers of one result are written in its table: all with the same decimals, so that the largest has three
    figures; with three figures each when that would show many of them as zero (values over several powers of ten).
    ``halves`` are the half-widths written beside them: with one, whole numbers keep their decimals. ``plain`` are the values
    written with no half-width (default: all of them). When two of them that differ by more than rounding noise (they are not
    one value to :data:`_DISTINCT` figures) would print alike and the table's spread is fewer than :data:`_STEPS` steps of the
    last place, the decimals grow until the spread has two significant figures, up to :data:`_DISTINCT` significant figures
    of the largest, so that values near one another (0.9961, 1.0022) do not all print as 1.00. A table whose values already
    print apart keeps its decimals. The function has ``base`` (the decimals before that growth, ``None`` when it writes
    three figures each or whole numbers) and ``most`` (the decimals of :data:`_MOST_FIGURES` figures of the largest) for
    :func:`_cell_text`."""
    from . import paper_values as _values

    sizes = [abs(v) for v in values if v]
    top = max(sizes, default=1.0)
    places = min(max(0, 2 - math.floor(math.log10(top))), 6)
    if top >= 1e6 or sum(1 for v in sizes if v < 0.5 * 10 ** -places) > len(sizes) / 4:
        write = lambda x: _values.sig(x, 3).replace("-", "−")  # noqa: E731
        write.base = write.most = None  # type: ignore[attr-defined]
        return write
    whole = not halves and all(math.isclose(v, round(v), abs_tol=1e-9) for v in values)
    base = places
    if not whole:
        apart = [v for v in (values if plain is None else plain) if math.isfinite(v)]
        differ = len({_values.sig(v, _DISTINCT) for v in apart})
        if differ > 1 and len({f"{v:.{base}f}" for v in apart}) < differ:  # two values that differ print alike
            spread = max(apart) - min(apart)
            if spread * 10 ** base < _STEPS:
                cap = _DISTINCT - 1 - math.floor(math.log10(top))
                places = max(places, min(1 - math.floor(math.log10(spread)), cap))
    write = lambda x: f"{0.0 if abs(x) < 0.5 * 10 ** -places else x:.{0 if whole else places}f}".replace("-", "−")  # noqa: E731
    write.base = None if whole else base  # type: ignore[attr-defined]
    write.most = _MOST_FIGURES - 1 - math.floor(math.log10(top))  # type: ignore[attr-defined]
    return write


def _half(write: Any, half: float) -> str:
    """The half-width of an interval as the table writes it: never as zero when it is not."""
    from . import paper_values as _values

    text = write(half)
    return _values.sig(half, 1) if half > 0 and not float(text.replace("−", "-")) else text


def _cell_text(write: Any, value: float, half: float | None) -> str:
    """One cell: the value, and ``± half-width`` when it has one. A value with a half-width is written to the place the
    half-width has (one significant figure of it at least), so the value and its error agree in their last place, and never
    to fewer decimals than the table's (:func:`_written`). A half-width finer than the last place of
    :data:`_MOST_FIGURES` figures is said to be below that place, and the value stops there."""
    if half is None:
        return write(value)
    base, most = getattr(write, "base", None), getattr(write, "most", None)
    if not half > 0:
        return f"{write(value)} ± {_half(write, half)}"
    need = -math.floor(math.log10(half))
    if base is None:  # three figures each: the value keeps its three, and at least the decimals the error has
        if not 1e-4 <= abs(value) < 1e6:
            return f"{write(value)} ± {_half(write, half)}"
        base = max(0, 2 - math.floor(math.log10(abs(value))))
        most = _MOST_FIGURES - 1 - math.floor(math.log10(abs(value)))
    decimals = max(base, min(need, most))
    shown = f"{0.0 if abs(value) < 0.5 * 10 ** -decimals else value:.{decimals}f}".replace("-", "−")
    spread = f"{half:.{decimals}f}"
    return f"{shown} ± {spread if float(spread) else f'<1e-{decimals}' if decimals > 0 else '<1'}"


class _Several(Exception):
    """A cell with more than one value: the table is not one of the study's settings."""


def _cells_at(rec: Any, metric: str, where: dict[str, Any]) -> list[dict[str, Any]]:
    """The record's cells of ``metric`` at the setting, a value compared inside each run dropped where the result is one
    number for each run. :class:`_Several` when they are more than one setting."""
    once = set(rec.once_per_run(metric)) if metric in rec.metrics() else set()
    found = rec.at_all([(a, v) for a, v in where.items() if a not in once], metric)
    keys = {json.dumps({k: v for k, v in c["cell"].items() if k not in rec.unread}, sort_keys=True, default=str) for c in found}
    if len(keys) > 1:
        cells = [c["cell"] for c in found]
        differ = [a for a in cells[0] if len({json.dumps(c.get(a), default=str) for c in cells}) > 1]
        raise _Several(f"{metric} has several values there, one for each {', '.join(differ)}")
    return found[:1]


def _judged(rec: Any, metric: str, where: dict[str, Any]) -> dict[str, Any] | None:
    """FI's own value of a result the plan declares the largest or smallest of several candidates (core/extremes.py), at one
    setting; ``None`` for any other result. A mean over the runs of such a result is the value of no candidate, and the table
    then disagreed with FI's figure of the same result."""
    from . import paper_values as _values

    cells = _cells_at(rec, metric, where) if metric in rec.extremes() else []
    return _values.extreme_at(rec, metric, cells[0]["cell"]) if cells else None


def _past(entry: dict[str, Any] | None) -> float | None:
    """The best value confirmed for a candidate other than the picked one, past the picked one's interval."""
    return next((c["value"] for c in (entry or {}).get("beyond") or []), None)


def _beside(entry: dict[str, Any], shown: str, write: Any) -> str:
    """What stands in brackets after such a value (printed as ``shown``): in how many runs a counted result was so, and the
    higher (lower) value of another candidate, with the figures it takes to show that it is higher."""
    from . import paper_values as _values

    said = [f"{entry['n_at_value']} of {entry['n_runs']} runs"] if entry.get("how") == "count" else []
    if (better := _past(entry)) is not None:
        def number(text: str) -> float:
            return float(text.split(" ")[0].replace("−", "-"))

        texts = [write(better), *(_values.sig(better, d).replace("-", "−") for d in range(3, 16))]
        ahead = [t for t in texts if (number(t) > number(shown) if better > entry["value"] else number(t) < number(shown))]
        said.append((ahead or texts[-1:])[0])
    return f" ({'; '.join(said)})" if said else ""


def _after_the_sign(entries: list[tuple[str, dict[str, Any]]], shows: list[str], title: Any) -> str:
    """What a caption says stands after ±: an interval, or for a result without random numbers how far a value can be off.
    A table that shows results of both kinds (``shows``) names those of the second."""
    from . import paper_facts as _facts

    interval = f"the half-width of the {_facts.interval_level_percent()}% confidence interval"
    exact = [m for m in shows if any(e.get("numerical") for name, e in entries if name == m)]
    if not exact:
        return f"after ± is {interval}"
    if len(exact) == len(set(shows)):
        return "after ± is the numerical error, how far the value can be off"
    return f"after ± is {interval}, and for {' and '.join(title(m) for m in exact)} the numerical error, how far the value can be off"


def _no_error(entry: dict[str, Any] | None) -> bool:
    """Whether FI's own value of a largest or smallest at one setting has no recorded error: a value with no interval, or none
    at all because several candidates have no error to judge them by."""
    return entry is not None and (entry.get("how") == "no_interval" or entry.get("how") is None and bool(entry.get("unrecorded")))


def _why_missing(rec: Any, metrics: list[str]) -> str:
    """Why the record gives a table nothing for ``metrics``: FI left them out of the results, or there is no number."""
    gone = [m for m in metrics if m in rec.left_out]
    none = [m for m in metrics if m not in gone]
    said = ([f"FI left {', '.join(gone)} out of the results ({'; '.join(dict.fromkeys(rec.left_out[m].strip().rstrip('.') for m in gone))})"]
            if gone else [])
    return "; ".join([*said, *([f"the study's record holds no number for {', '.join(none)}"] if none else [])])


def _no_number(rec: Any, metrics: list[str]) -> str:
    """Why a table has no number to show: none is recorded, or the recorded ones have no error to pick the largest by."""
    if any(_no_error(g) for m in metrics for g in (rec.extremes().get(m) or {}).get("groups", {}).values()):
        return "no run recorded an error above 0 for its values, so which one is the largest or smallest is not known"
    return "the study's record holds no number for it"


def _judged_notes(rec: Any, entries: list[tuple[str, dict[str, Any]]], title: Any) -> list[str]:
    """What a caption says of the cells that hold such values: how each was picked, what a bound is, what stands in brackets,
    and why a value of a result (``title``: its name) has no interval."""
    from . import extremes as _rule
    from . import paper_values as _values

    alone = [(m, e) for m, e in entries if e.get("how") == "no_interval"]
    kinds = " or ".join(sorted({str(e.get("kind") or "largest") for _m, e in entries}))
    bounds = {b for _m, e in entries if (b := _values.bound_only(rec, e))}
    past = {str(e.get("kind") or "largest") for _m, e in entries if _past(e) is not None}
    return ([f"a value is that of the candidate picked as the {kinds} on a separate sample, not a mean over the runs"]
            if any(_rule.pick_words(e) for _m, e in entries) else []) + [
        f"{_capped.SIGN[b]} marks a one-sided {round(_rule.LEVEL * 100)}% bound on the {'largest' if b == _capped.AT_LEAST else 'smallest'} "
        "of several candidates" for b in sorted(bounds)] + [
        f"in brackets, a {'higher' if k == 'largest' else 'lower'} value measured for another candidate" for k in sorted(past)] + (
        [f"for {' and '.join(dict.fromkeys(title(m) for m, _e in alone))}, a value with no ± has "
         f"{_rule.no_interval_words(*(e for _m, e in alone))}"] if alone else [])


def _number(rec: Any, metric: str, where: dict[str, Any]) -> tuple[float | None, float | None, str]:
    """``(the value, the half-width of its interval when it varies between trials, why there is none)`` of a result at one
    setting."""
    from . import paper_values as _values

    cells = _cells_at(rec, metric, where)
    if not cells:
        ran = rec.at_all([(a, v) for a, v in where.items() if a in rec.axes() and a not in rec.in_run_axes()])
        return None, None, NO_VALUE if ran else NOT_RUN
    if (own := _judged(rec, metric, where)) is not None:
        if own.get("how") is None:
            return None, None, NO_ERROR if _no_error(own) else NO_VALUE
        if own["how"] == "no_interval":
            return own["value"], None, ""
        if own["how"] != "split":
            return own["bound"] if _values.bound_only(rec, own) else own["value"], None, ""
        half = max(own["high"] - own["value"], own["value"] - own["low"])
        return own["value"], half if half > 1e-12 * abs(own["value"]) else None, ""  # below it, rounding and no spread
    values = _values._trials(cells, metric)
    if not values:
        return None, None, NO_VALUE
    if len({_values.sig(v, 6) for v in values}) == 1:
        return values[0], None, ""
    try:
        mean, low, high = _values._interval(rec, cells, metric)[:3]
    except _values._Unfilled:  # one draw: a mean and no interval
        return sum(values) / len(values), None, ""
    return mean, (high - low) / 2 if low is not None and high is not None else None, ""


def _has_number(rec: Any, metric: str) -> bool:
    """Whether the paper may use a number of ``metric`` at some setting: the record holds one and FI did not leave it out."""
    from . import paper_values as _values

    return metric in rec.metrics() and metric not in rec.left_out and any(_values._trials([c], metric) for c in rec.at_all([], metric))


def _side(rec: Any, metric: str, where: dict[str, Any]) -> str:
    """``at_least`` / ``at_most`` when a trial of ``metric`` at the setting gave the limit the study's code returns for a value
    beyond it (core/capped_values.py), or FI's own value of a largest or smallest is a bound (:func:`_judged`): that cell is a
    bound and is written as one. ``""`` otherwise."""
    from . import capped_values as _capped
    from . import paper_values as _values

    try:
        cells = _cells_at(rec, metric, where)
    except _Several:
        return ""
    if (own := _judged(rec, metric, where)) is not None:  # the value shown is one candidate's: another at the limit says nothing of it
        return _values.bound_only(rec, own) or (_capped.of_values(rec.protocol, metric, [own["value"]]) if own.get("how") else "")
    return _capped.of_values(rec.protocol, metric, _values._trials(cells, metric)) if cells else ""


def _explained(rec: Any, empty: dict[str, Any] | None, where: dict[str, Any]) -> bool:
    if empty is None:
        return False
    value = _number(rec, empty["metric"], where)[0]
    return value is not None and (value < empty["limit"] if empty["side"] == "below" else value > empty["limit"])


def _held(rec: Any, table: dict[str, Any], protocol: dict[str, Any], shown: list[str]) -> tuple[str, list[str]]:
    """What the caption says of the settings the table is held at: ``("name = value, ...", notes)``, the settings ``shown``.

    A part of a study with no use for a setting still holds it at some value. Where the plan says so (``not_set`` of the
    part) the caption gives the plan's words for it. Where the code never took the value of it in a
    trial behind the table (``never_read`` of each record, FI's own record of what the code asked for) the results are not
    "at" it: it is left out when that is so for the whole table, and a note says where it applies when it is so for a part.
    Where the record cannot tell (no ``never_read``, or a result the analysis worked out, whose script may have used the
    setting) nothing is said of which results use it, only that some do not."""
    axes = table["axes"]
    metrics = [m for m in table["shows"] or [rule[0] for rules in table["conditions"] for rule in rules] if m in rec.metrics()]
    behind = [(c["cell"], None if c["metrics"][m].get("derived") else c.get("never_read")) for m in metrics
              for c in rec.at_all([(a, v) for a, v in table["at"].items() if a not in rec.once_per_run(m)], m)
              if all(c["cell"].get(a, values[0]) in values for a, values in axes.items() if values)]
    said, notes = [], []
    for name in shown:
        if name in table["not_set"]:  # the plan's own words for what the setting is in this part
            notes.append(f"{_title(protocol, rec, name)} is not set here: {_reader_words(rec, table['not_set'][name])}")
            continue
        text = f"{_title(protocol, rec, name)} = {table['at'][name]}"
        idle = [cell for cell, never in behind if name in (never or ())]
        used = [cell for cell, never in behind if name not in (never or ())]
        if not idle:
            said.append(text)
        elif any(never is None for _cell, never in behind):
            notes.append(f"the study was run at {text}, a setting some of these results do not use")
        elif used:
            # the values of one row or column setting at which it applies, when they alone tell the two apart
            apart = [(a, at) for a, values in axes.items() if (at := [v for v in values if any(c.get(a) == v for c in used)])
                     and not any(c.get(a) in at for c in idle)]
            notes.append(f"{text} applies only at {_title(protocol, rec, apart[0][0])} {', '.join(map(str, apart[0][1]))}; "
                         "the other results do not use this setting" if apart else
                         f"{text} applies to a part of the results only; the others do not use this setting")
    return ", ".join(said), notes


def _reader_words(rec: Any, words: str) -> str:
    """The plan's words on a setting as a caption prints them: a setting's name in the code by its label ("twice half_width_mm"
    is "twice half-width $w$"), a bracket that holds nothing but a name of the code left out, and the caption's own "not a
    setting here" not said again."""
    from . import asked_results as _asked

    def named(m: re.Match[str]) -> str:
        label = _asked._plain(rec.label(m[0]))
        if label == _asked._plain(m[0]):
            return m[0]
        label = re.sub(r"\s*\([^()]*\)$", "", label)
        return label[0].lower() + label[1:] if label[1:2].islower() else label

    words = re.sub(r"^not (?:a setting|set) here\s*[:;,]\s*(?=\S)", "", words, flags=re.IGNORECASE)
    words = re.sub(r"\s*\((?=[\w.]*_)[A-Za-z][\w.]*\)", "", words)
    return re.sub(r"(?<![\w.$\\])[A-Za-z]\w*_\w+(?![\w(])", named, words)


def _word(protocol: dict[str, Any], axis: str, value: Any) -> str:
    """A setting's value as a table prints it: an identifier of the code (``mix_a``, joined by underscores) by the words the plan
    gives for it (``value_meanings``: "steel paddle"), else the value itself. An identifier stands for nothing
    to a reader who has only the paper; a short term a paper uses itself (``A2``, ``north``) is left as it is."""
    from . import asked_results as _asked
    from . import plan_ledger as _ledger

    if not _asked._SNAKE.fullmatch(str(value)):
        return str(value)
    return (_ledger.parse_value_meanings(protocol)[0].get(axis) or {}).get(str(value)) or str(value)


def _title(protocol: dict[str, Any], rec: Any, name: str) -> str:
    from . import asked_results as _asked

    return _asked._title(protocol, name) if name in rec.metrics() else _asked._plain(rec.label(name))


_COLUMNS = "; the columns are "  # what follows the title of a table of one result


def _built(rec: Any, table: dict[str, Any], shows: list[str], protocol: dict[str, Any]) -> str:
    """One table's markdown, its number ``{n}``; ``""`` when the record holds no number for it."""
    from . import asked_results as _asked
    from . import paper_values as _values

    axes, rows, columns = table["axes"], table["rows"], table["columns"]
    combos: list[dict[str, Any]] = [{}]
    for a in rows:
        combos = [{**c, a: v} for c in combos for v in axes[a]]
    across = shows if columns == RESULTS else axes[columns]
    got: list[tuple[dict[str, Any], list[tuple[float | None, float | None, str, str]]]] = []
    limited: set[tuple[str, str]] = set()  # (result, side) of each cell held at the study's limit
    own: list[tuple[str, dict[str, Any]]] = []  # the cells of a declared largest or smallest
    bare = False  # whether a value has no ± and is not one with no recorded error, which the notes on those values explain
    judged: dict[tuple[int, int], dict[str, Any]] = {}  # (row, column) -> the same, for what stands beside the value
    for combo in combos:
        cells = []
        for column in across:
            where = {**table["at"], **combo, **({} if columns == RESULTS else {columns: column})}
            of = column if columns == RESULTS else shows[0]
            value, half, why = _number(rec, of, where)
            side = _side(rec, of, where) if value is not None else ""  # a value at the study's own limit is a bound
            entry = _judged(rec, of, where) if value is not None else None
            bare = bare or value is not None and half is None and not side and not _no_error(entry)
            if entry is not None:
                own.append((of, entry))
                judged[len(got), len(cells)] = entry
            if side and not _values.bound_only(rec, entry):
                limited.add((of, side))
            cells.append((value, None if side else half, EMPTY if why == NO_VALUE and _explained(rec, table["empty"], where) else why, side))
        if any(why != NOT_RUN for _v, _h, why, _s in cells):  # a row the plan's settings cross and the study never ran is none
            got.append((combo, cells))  # (a row not kept has no value, so none in `judged`)
    if not any(value is not None for _c, cells in got for value, _h, _w, _s in cells):
        return ""
    groups = [[k] for k in range(len(across))] if columns == RESULTS else [list(range(len(across)))]
    write = {k: w for g in groups for w in [_written([c[k][0] for _r, c in got for k in g if c[k][0] is not None],
                                                   [c[k][1] for _r, c in got for k in g if c[k][1]],
                                                   [c[k][0] for _r, c in got for k in g if c[k][0] is not None and not c[k][1]])]
             for k in g}
    lines = [[*(_asked._cell(_word(protocol, a, combo[a])) for a in rows),
              *(why if value is None else _capped.table_text(text := _cell_text(write[k], value, half), side)
                + (_beside(judged[r, k], text, write[k]) if (r, k) in judged else "")
                for k, (value, half, why, side) in enumerate(cells))] for r, (combo, cells) in enumerate(got)]
    used = {why for _r, cells in got for _v, _h, why, _s in cells if why}
    varied = set(rec.varied())
    held, where_used = _held(rec, table, protocol, [a for a in table["at"] if a in varied
                                                    and any(a not in rec.once_per_run(m) for m in shows)])
    if columns == RESULTS:
        said = "Results for each " + " and ".join(_title(protocol, rec, a) for a in rows)
        head = [_title(protocol, rec, m) for m in shows]
    else:
        said = f"{_title(protocol, rec, shows[0])}{_COLUMNS}{_title(protocol, rec, columns)}"
        head = [_word(protocol, columns, v) for v in axes[columns]]
    rule = table["empty"]
    notes = where_used + ([f"{EMPTY} is {rule['says']}: {_title(protocol, rec, rule['metric'])} {rule['side']} {rule['limit']}"]
                          if EMPTY in used else [])
    notes += [f"{mark}: {words}" for mark, words in _NOTES.items() if mark in used]
    if any(half is not None for _r, cells in got for _v, half, _w, _s in cells):
        notes.append(_after_the_sign(own, shows, lambda m: _title(protocol, rec, m)))
        if bare:
            notes.append(NO_SPREAD)
    limit_note = _capped.caption(protocol, limited, lambda m: _title(protocol, rec, m))
    if limit_note:
        notes.append(limit_note.rstrip("."))
    notes += _judged_notes(rec, own, lambda m: _title(protocol, rec, m))
    caption = (f"**Table {_asked.NUMBER}.** {_asked._cell(said)}{f', at {_asked._cell(held)}' if held else ''}."
               + "".join(f" {n[:1].upper()}{n[1:]}." for n in notes))
    left = [_asked._cell(_title(protocol, rec, a)) for a in rows]
    return "\n\n".join([caption, *("\n".join(["| " + " | ".join([*left, *(head[k] for k in part)]) + " |",
                                              "|" + "|".join([*["---"] * len(rows), *["---:"] * len(part)]) + "|",
                                              *("| " + " | ".join([*line[:len(rows)], *(line[len(rows) + k] for k in part)]) + " |"
                                                for line in lines)])
                                   for part in _parts([_asked._cell(h) for h in head], left, lines))])


def _rows_of(table: dict[str, Any]) -> list[dict[str, Any]]:
    """Each row of a table: the value of every row setting."""
    combos: list[dict[str, Any]] = [{}]
    for a in table["rows"]:
        combos = [{**c, a: v} for c in combos for v in table["axes"][a]]
    return combos


#: The most ranges a cell lists; more is said as their number.
_MAX_RANGES = 8


def _ranges(values: list[Any], sampled: list[Any]) -> str:
    """``values`` as ranges of the values ``sampled`` (both in order): neighbours of the sample are one range."""
    place = {v: k for k, v in enumerate(sampled)}
    groups: list[list[Any]] = []
    for v in values:
        if groups and place[v] == place[groups[-1][-1]] + 1:
            groups[-1].append(v)
        else:
            groups.append([v])
    if len(groups) > _MAX_RANGES:
        return f"{len(values)} of the {place[values[-1]] - place[values[0]] + 1} values sampled between {values[0]} and {values[-1]}"
    return ", ".join(str(g[0]) if len(g) == 1 else f"{g[0]} to {g[-1]}" for g in groups)


def _sampled(per_row: list[list[Any]], planned: int) -> list[str]:
    """The note on the values a table's rows were sampled at, of the ``planned`` ones the setting has in the study."""
    ran = [v for v in per_row if v]
    if not ran:
        return []
    if any(v != ran[0] for v in ran):
        return ["the rows were not all sampled at the same values, and a row speaks only of the values it was sampled at"]
    return [f"sampled at {len(ran[0])} {f'of the {planned} ' if len(ran[0]) < planned else ''}values from {ran[0][0]} to {ran[0][-1]}"]


def _extremes(rec: Any, table: dict[str, Any], protocol: dict[str, Any]) -> str:
    """The markdown of a table of the lowest or highest value of each result along a setting and every sampled value it is
    taken at, its number ``{n}``; ``""`` when the record holds no number for it."""
    from . import asked_results as _asked
    from . import paper_values as _values

    axis, rows, shows = table["columns"], table["rows"], table["shows"]
    pick = min if table["from"] == "lowest" else max
    got = []  # (the row, per result: (value, half-width, where) or None)
    ran_at: list[list[Any]] = []
    gaps = bare = False  # bare: as in :func:`_built`
    unjudged = 0  # the values left out because no error is recorded for them
    limited: set[tuple[str, str]] = set()  # (result, side) of each cell held at the study's limit
    own: list[tuple[str, dict[str, Any]]] = []  # the values shown of a declared largest or smallest
    for combo in _rows_of(table):
        cells = []
        for metric in shows:
            found = [(v, *_number(rec, metric, {**table["at"], **combo, axis: v})) for v in sorted(table["axes"][axis])]
            ran = [f for f in found if f[3] != NOT_RUN]
            ran_at.append([f[0] for f in ran])
            # which setting's value is the lowest is picked as FI picks among candidates (core/extremes.py): one with no
            # recorded error is not judged, and said to be left out, unless it is the only value there is
            valued = [f for f in ran if f[1] is not None or f[3] == NO_ERROR]
            gaps = gaps or len(valued) < len(ran)
            judged = [f for f in valued if not _no_error(_judged(rec, metric, {**table["at"], **combo, axis: f[0]}))]
            held = [f for f in (judged if len(valued) > 1 else valued) if f[1] is not None]
            if not held:
                cells.append(NO_ERROR if valued else NO_VALUE if ran else NOT_RUN)
                continue
            if len(valued) > 1:
                unjudged += len(valued) - len(judged)
            bare = bare or any(f[2] is None and f in judged for f in held)
            best = pick(f[1] for f in held)
            ties = [f for f in held if _values.sig(f[1], 6) == _values.sig(best, 6)]
            side = next((s for f in ties if (s := _side(rec, metric, {**table["at"], **combo, axis: f[0]}))), "")
            entries = [e for f in ties if (e := _judged(rec, metric, {**table["at"], **combo, axis: f[0]})) is not None]
            own += [(metric, {**e, "beyond": []}) for e in entries]
            if side and not any(_values.bound_only(rec, e) for e in entries):
                limited.add((metric, side))
            cells.append((best, None if side else max((f[2] for f in ties if f[2]), default=None),
                          _ranges([f[0] for f in ties], ran_at[-1]), side))
        if any(c != NOT_RUN for c in cells):
            got.append((combo, cells))
    if not any(isinstance(c, tuple) for _r, cells in got for c in cells):
        return ""
    write = [_written([c[k][0] for _r, c in got if isinstance(c[k], tuple)], [c[k][1] for _r, c in got if isinstance(c[k], tuple) and c[k][1]],
                      [c[k][0] for _r, c in got if isinstance(c[k], tuple) and not c[k][1]])
             for k in range(len(shows))]
    lines = [[*(_asked._cell(_word(protocol, a, combo[a])) for a in rows),
              *(c if isinstance(c, str) else _capped.table_text(_cell_text(write[k], c[0], c[1] or None), c[3]) + f" at {c[2]}"
                for k, c in enumerate(cells))] for combo, cells in got]
    varied = set(rec.varied())
    held_at, notes = _held(rec, table, protocol, [a for a in table["at"] if a in varied])
    notes += (['"p to q": every value sampled from p to q'] if any(isinstance(c, tuple) and " to " in c[2] for _r, cells in got for c in cells) else [])
    notes += _sampled(ran_at, len(table["axes"][axis])) + (["values with no number are left out"] if gaps else [])
    if unjudged:
        side = "lower" if table["from"] == "lowest" else "higher"
        notes.append(f"1 value has no recorded error above 0 and is not judged, so it may be {side}" if unjudged == 1 else
                     f"{unjudged} values have no recorded error above 0 and are not judged, so a {side} one may be among them")
    if any(isinstance(c, tuple) and c[1] for _r, cells in got for c in cells):
        notes.append(_after_the_sign(own, shows, lambda m: _title(protocol, rec, m)))
        if bare and any(isinstance(c, tuple) and not c[1] and not c[3] for _r, cells in got for c in cells):
            notes.append(NO_SPREAD)
    notes += [f"{mark}: {words}" for mark, words in _NOTES.items() if any(mark == c for _r, cells in got for c in cells)]
    limit_note = _capped.caption(protocol, limited, lambda m: _title(protocol, rec, m))
    if limit_note:
        notes.append(limit_note.rstrip("."))
    notes += _judged_notes(rec, own, lambda m: _title(protocol, rec, m))
    name = _asked._cell(_title(protocol, rec, axis))
    caption = (f"**Table {_asked.NUMBER}.** The {table['from']} value along {name}, and every sampled value it is taken at"
               f"{f', at {_asked._cell(held_at)}' if held_at else ''}." + "".join(f" {n[:1].upper()}{n[1:]}." for n in map(_asked._cell, notes)))
    left = [_asked._cell(_title(protocol, rec, a)) for a in rows]
    return "\n".join([caption, "", "| " + " | ".join([*left, *(_asked._cell(_title(protocol, rec, m)) for m in shows)]) + " |",
                      "|" + "---|" * (len(left) + len(shows)), *("| " + " | ".join(line) + " |" for line in lines)])


#: What an entry of a table of limits ends with when a result that decides it lies within its numerical error of its limit.
CLOSE = ", close"
#: What such an entry says of the values at the end the table starts from at which the run gave no number.
BEFORE = "; no number at "


def _from_which(rec: Any, table: dict[str, Any], protocol: dict[str, Any], worse: int = -1) -> str:
    """The markdown of a table of the values from which conditions hold (``ranges``: of every range at which they hold), its
    number ``{n}``; ``""`` when nothing was run. A table most of whose entries are "none" (the limits fail at the end it starts
    from) is read from the other end when that gives fewer of them (``worse``: the second reading, which gives ``""`` unless it has
    fewer "none" entries than ``worse``); its caption says the end it was read from.
    """
    from . import asked_results as _asked
    from . import paper_values as _values

    axis, rows, axes = table["columns"], table["rows"], table["axes"]
    values = sorted(axes[axis], reverse=table["from"] == "smallest")  # from the end where the condition has to hold
    combos = _rows_of(table)

    def said(rule: tuple[str, str, float]) -> str:
        return f"{_title(protocol, rec, rule[0])} {SIDES[rule[1]][0]} {rule[2]}"

    def fails(rules: list[tuple[str, str, float]], where: dict[str, Any]) -> list[str] | None:
        """The results that miss their limit at one setting (one with no number misses it); ``None`` when it was not run."""
        out, ran = [], False
        for metric, side, limit in rules:
            value, _half, why = _number(rec, metric, where)
            ran = ran or why != NOT_RUN
            if value is not None and _no_error(_judged(rec, metric, where)):
                alone.add(metric)
            if value is None or not SIDES[side][1](value, limit):
                out.append(metric)
            elif _side(rec, metric, where) == (_capped.AT_LEAST if side in ("at_most", "below") else _capped.AT_MOST):
                out.append(metric)  # a value held at the study's own limit only bounds the true value from the other side
                unsure.add(metric)
        return out if ran else None

    def near(rule: tuple[str, str, float], where: dict[str, Any]) -> bool:
        """Whether a result lies within its own numerical error of its limit: which side it is on is then not shown."""
        value = _number(rec, rule[0], where)[0]
        error = _values._numerical(_cells_at(rec, rule[0], where), rule[0]).get("numerical_error") if value is not None else None
        return bool(error) and abs(value - rule[2]) <= error

    alone: set[str] = set()  # the results with a value that has no recorded error, which then meets or misses a limit as it stands
    unsure: set[str] = set()  # the results a value held at the study's limit could not show to meet a limit
    blank: list[str] = []  # the results with no number at a value a cell names as failing
    names: dict[str, str] = {}  # the results a cell names, by the letter the caption explains

    ran_at: list[list[Any]] = []  # the values each row was sampled at, for a table of ranges

    def spans(rules: list[tuple[str, str, float]], combo: dict[str, Any]) -> str:
        missed = {v: fails(rules, {**table["at"], **combo, axis: v}) for v in values}
        ran = [v for v in values if missed[v] is not None]
        ran_at.append(ran)
        blank.extend(m for v in ran for m in missed[v] if _number(rec, m, {**table["at"], **combo, axis: v})[0] is None)
        holds = [v for v in ran if not missed[v]]
        if not ran:
            return NOT_RUN
        undecided = any(all(near(r, {**table["at"], **combo, axis: v}) for r in rules if r[0] in missed[v]) if missed[v]
                        else any(near(r, {**table["at"], **combo, axis: v}) for r in rules) for v in ran)
        return ("none" if not holds else "all" if len(holds) == len(ran) else _ranges(holds, ran)) + (CLOSE if undecided else "")

    def cell(rules: list[tuple[str, str, float]], combo: dict[str, Any]) -> str:
        if table["from"] == "ranges":
            return spans(rules, combo)
        last, open_ = None, False  # open_: a value at which the limits hold could miss one within its numerical error
        unknown: list[Any] = []  # the values before the first number: nothing was measured there, so no limit is said to fail
        for v in values:
            where = {**table["at"], **combo, axis: v}
            missed = fails(rules, where)
            if missed is None:
                continue  # not a value sampled here
            empty = [m for m in missed if _number(rec, m, where)[0] is None]
            if last is None and missed and len(empty) == len(missed):
                unknown.append(v)
                continue
            past = f"{BEFORE}{_ranges(sorted(unknown), sorted(axes[axis]))}" if unknown else ""
            if missed:
                blank.extend(empty)
                close = CLOSE if open_ or all(near(r, where) for r in rules if r[0] in missed) else ""
                if last is None:
                    return "none" + close + past
                why = "".join(names.setdefault(m, chr(ord("a") + len(names))) for m in missed) if len(rules) > 1 else ""
                low, high = sorted((v, last))
                return f"{low} to {high}" + (f" ({', '.join(why)})" if why else "") + close + past
            last, open_ = v, open_ or any(near(r, where) for r in rules)
        return (NO_VALUE if unknown else NOT_RUN) if last is None else "all" + (CLOSE if open_ else "") + past

    lines = [[_asked._cell(_word(protocol, a, c[a])) for a in rows] + [cell(rules, c) for rules in table["conditions"]] for c in combos]
    lines = [line for line in lines if any(t != NOT_RUN for t in line[len(rows):])]
    if not lines:
        return ""
    cells = [t for line in lines for t in line[len(rows):]]
    entries = [t.split(BEFORE)[0].removesuffix(CLOSE) for t in cells]
    if table["from"] != "ranges" and (worse < 0 and entries.count("none") * 2 > len(entries) or 0 <= worse <= entries.count("none")):
        # Most entries say "none": the limits fail at the end the table starts from, so it says little of where they begin to
        # hold. The data say which end that is: the table is read from the other end when that says "none" less often.
        if worse >= 0:
            return ""
        if text := _from_which(rec, {**table, "from": {"smallest": "largest", "largest": "smallest"}[table["from"]]}, protocol,
                               entries.count("none")):
            return text
    several = [k for k, rules in enumerate(table["conditions"]) if len(rules) > 1]
    head = [said(rules[0]) if len(rules) == 1 else "All limits" if len(several) == 1 else f"Limits {several.index(k) + 1}"
            for k, rules in enumerate(table["conditions"])]
    notes = [f"{head[k]}: {', '.join(said(r) for r in table['conditions'][k])}" for k in several]
    used = {t.split(" (")[0] for t in entries}
    other = "larger" if table["from"] == "smallest" else "smaller"
    past = any(BEFORE in t for t in cells)
    with_one = " that has a number" if past else ""
    if table["from"] == "ranges":
        notes += (["\"p to q\": they hold at every value sampled from p to q"] if any(" to " in t for t in used) else []) + _sampled(ran_at, len(values))
    elif any(" to " in t for t in used):
        notes.append("\"p to q\": " + (f"they fail at p, and hold at q and at every larger value sampled{with_one}" if other == "larger" else
                                       f"they hold at p and at every smaller value sampled{with_one}, and fail at q"))
    if blank:
        notes.append("where a result has no number its limit counts as not met")
    if unsure:
        notes.append("a value known only as a bound (" + ", ".join(_title(protocol, rec, m) for m in sorted(unsure))
                     + ") counts as not meeting a limit the true value could be beyond")
    if alone:
        notes.append(f"for {' and '.join(_title(protocol, rec, m) for m in sorted(alone))}, no error above 0 is recorded for some values, "
                     "so how sure an entry is cannot be said")
    if names:
        notes.append("in brackets, what fails there: " + ", ".join(f"({k}) {_title(protocol, rec, m)}" for m, k in names.items()))
    if past:
        notes.append(f"\"{BEFORE.strip('; ')}\": the run gave no number there, so the entry starts from the next value")
    if any(CLOSE in t for t in cells):
        notes.append(f"\"{CLOSE.strip(' ,')}\": a result that decides the entry lies within its numerical error of its limit, so finer "
                     "numerical settings could move the entry")
    notes += [f"\"{w}\": {t}" for w, t in (("all", f"they hold at every value sampled{with_one}"),
                                          ("none", "they hold at no value sampled" if table["from"] == "ranges" else
                                           f"they fail at the {'largest' if other == 'larger' else 'smallest'} value sampled{with_one}")) if w in used]
    notes += [f"{mark}: {words}" for mark, words in _NOTES.items() if mark in used]
    varied = set(rec.varied())
    held, where_used = _held(rec, table, protocol, [a for a in table["at"] if a in varied])
    notes = where_used + notes
    of = _asked._cell(_title(protocol, rec, axis))
    said_of = f"Where along {of} the limits hold" if table["from"] == "ranges" else f"The {table['from']} {of} from which the limits hold"
    caption = (f"**Table {_asked.NUMBER}.** {said_of}"
               f"{f', at {_asked._cell(held)}' if held else ''}." + "".join(f" {n[:1].upper()}{n[1:]}." for n in map(_asked._cell, notes)))
    left = [_asked._cell(_title(protocol, rec, a)) for a in rows]
    return "\n".join([caption, "", "| " + " | ".join([*left, *map(_asked._cell, head)]) + " |",
                      "|" + "---|" * (len(left) + len(head)), *("| " + " | ".join(line) + " |" for line in lines)])


def _parts(head: list[str], left: list[str], lines: list[list[str]]) -> list[list[int]]:
    """The columns of a table in groups that each fit a line of the page beside the row's own names (:data:`_LINE`): one
    group when all fit, else as few as do, of even size."""
    def width(column: list[str]) -> float:
        words = [len(re.sub(r"\\[A-Za-z]+|[${}\\]", "", w)) for text in column for w in text.split(" ")]
        return max(words, default=1) + _GAP

    n = len(left)
    names = sum(width([left[k], *(line[k] for line in lines)]) for k in range(n))
    each = [width([head[k], *(line[n + k].replace(" ± ", "±") for line in lines)]) for k in range(len(head))]
    for count in range(1, len(head) + 1):
        size = math.ceil(len(head) / count)
        groups = [list(range(k, min(k + size, len(head)))) for k in range(0, len(head), size)]
        if all(names + sum(each[k] for k in g) <= _LINE for g in groups):
            return groups
    return [[k] for k in range(len(head))]


def tables(rec: Any, protocol: Any) -> tuple[list[str], list[str], set[str]]:
    """``(each table's markdown, why a declared one is not made, the results the tables show)``."""
    made, wrong, seen = _made(rec, protocol)
    return [text for _table, text in made], wrong, seen


def _made(rec: Any, protocol: Any) -> tuple[list[tuple[dict[str, Any], str]], list[str], set[str]]:
    """:func:`tables` with the declaration beside each table's markdown."""
    declared, wrong = parse(protocol)
    if rec is None:
        return [], wrong, set()
    out: list[tuple[dict[str, Any], str]] = []
    seen: set[str] = set()
    for table in declared:
        # A set of limits is judged only on results the record holds numbers for. One FI left out, or one no trial ever gave,
        # is not a limit that fails: "none" would then be a verdict on nothing.
        for rules in table["conditions"]:
            if lost := [r[0] for r in rules if not _has_number(rec, r[0])]:
                wrong.append(f"where along {table['columns']} the limits on {', '.join(r[0] for r in rules)} hold: the study's record "
                             f"holds no number for {', '.join(dict.fromkeys(lost))}, so these limits are not judged")
        judged = [rules for rules in table["conditions"] if all(_has_number(rec, r[0]) for r in rules)]
        if table["conditions"] and not judged:
            continue
        table = {**table, "conditions": judged}
        if table["from"]:
            of = (f"the table of the {table['from']} {', '.join(table['shows'])} along {table['columns']}" if table["shows"] else
                  f"the table of where along {table['columns']} limits hold" if table["from"] == "ranges" else
                  f"the table of the {table['from']} {table['columns']} from which limits hold")
            if len(out) == MAX_TABLES:
                wrong.append(f"{of}: the paper has its {MAX_TABLES} tables already")
                continue
            try:
                text = (_extremes if table["shows"] else _from_which)(rec, table, protocol)
            except _Several as e:
                wrong.append(f"{of}: {e}")
                continue
            if text:
                out.append(({**table, "rank": 1}, text))
            else:
                wrong.append(f"{of}: {_no_number(rec, table['shows'])}")
            continue
        groups = [table["shows"]] if table["columns"] == RESULTS else [[m] for m in table["shows"]]
        for shows in groups:
            if len(out) == MAX_TABLES:
                wrong.append(f"the table of {', '.join(shows)}: the paper has its {MAX_TABLES} tables already")
                continue
            held = [m for m in shows if m in rec.metrics() and m not in rec.left_out]
            if held and held != shows:
                wrong.append(f"the table of {', '.join(shows)}: {_why_missing(rec, [m for m in shows if m not in held])}, "
                             "left out of it")
            try:
                text = _built(rec, table, held, protocol) if held else ""
            except _Several as e:
                wrong.append(f"the table of {', '.join(shows)}: {e}")
                continue
            if not text:
                wrong.append(f"the table of {', '.join(shows)}: {_no_number(rec, held) if held else _why_missing(rec, shows)}")
                continue
            seen.update(held)
            numbers = None if table["columns"] == RESULTS else _numbers_of(rec, table, held[0])
            same = next((k for k, (t, _text) in enumerate(out) if numbers and t.get("numbers") == numbers), None)
            this = {**table, "shows": held, "rank": _rank(protocol, held), "numbers": numbers, "copies": []}
            if same is None:
                out.append((this, text))
                continue
            # the same numbers are printed once, under the result that matters most (of equals, the one declared first)
            other = out[same][0]
            if this["rank"] < other["rank"]:
                out[same] = ({**this, "copies": [*other["shows"], *other["copies"]]}, text)
            else:
                other["copies"] += held
    return [(t, _with_copies(text, [_title(protocol, rec, m) for m in t.get("copies") or []])) for t, text in out], wrong, seen


def _numbers_of(rec: Any, table: dict[str, Any], metric: str) -> list[Any]:
    """What tells two tables of one result each apart: their settings and, cell by cell, the numbers of the record."""
    return [table["rows"], table["columns"], table["axes"], table["at"],
            [[f"{x:.9g}" if isinstance(x, (int, float)) else x for x in
              _number(rec, metric, {**table["at"], **row, table["columns"]: v})] for row in _rows_of(table)
             for v in table["axes"][table["columns"]]]]


def _with_copies(text: str, copies: list[str]) -> str:
    """A table's text whose title names the other results that have the same number in every cell, so whatever names the table
    by its title (the sentence under the paper's tables, the writer's list) names them too."""
    if not copies:
        return text
    from . import asked_results as _asked

    named = _asked._cell(copies[0] if len(copies) == 1 else ", ".join(copies[:-1]) + " and " + copies[-1])
    return text.replace(_COLUMNS, f" and, with the same number in every cell, {named}{_COLUMNS}", 1)


def _rank(protocol: Any, shows: list[str]) -> int:
    """The rank for the paper's body (:func:`core.asked_results.split`) of a table of these results at every setting, by what
    the plan says of them and never by their names: 3 for a result, ``ASIDE`` for a diagnostic or a timing, ``NEVER`` for what
    the plan ties to a result as its uncertainty (:func:`core.dependent_map.uncertainties`), which the result's own margin gives."""
    from . import asked_results as _asked
    from . import dependent_map as _dependents

    metrics = (protocol.get("metrics") if isinstance(protocol, dict) else None) or []
    role = {str(m["id"]): m.get("role") for m in metrics if isinstance(m, dict) and m.get("id")}
    if set(shows) <= _dependents.uncertainties(protocol):
        return _asked.NEVER
    return _asked.ASIDE if all(role.get(m) in ("diagnostic", "timing") for m in shows) else 3


def ranked(rec: Any, protocol: Any) -> list[tuple[int, str]]:
    """The tables (:func:`tables`), each with its rank for the paper's body: 1 for one that says where limits hold or where a
    result is lowest or highest, else :func:`_rank`."""
    return [(table["rank"], text) for table, text in _made(rec, protocol)[0]]


def writer_note(rec: Any, protocol: Any, moved: set[str] = frozenset()) -> str:
    """What the writer is told about these tables: that FI places them, and the title of each, those of ``moved`` (titles)
    marked as in the supplement; ``""`` when there are none."""
    from . import asked_results as _asked

    try:
        made = _made(rec, protocol)[0]
    except Exception:  # noqa: BLE001 -- the tables are said again when they are made; the writer goes on without the note
        return ""
    if not made:
        return ""
    said = [_asked.marked(text, moved) for _table, text in made]
    titles = [t.split("\n", 1)[0] for t in said]
    # A table that says where limits hold is the answer itself: the writer reads it whole, and tells no other story.
    whole = [t for (table, _text), t in zip(made, said) if table["from"]]
    where = (f" One marked{_asked.IN_SUPPLEMENT} is not in the paper itself: say \"in the supplement\" where you refer to it."
             if moved else "")
    return ("\nFI adds these tables, with every value, at the end of the results section. Do not write such a table yourself; "
            "refer to one by what it holds (\"the table of the yield at each speed\"), never by a number, and discuss the "
            f"values that matter.{where}\n" + "\n".join(f"- {t}" for t in titles) + "\n"
            + ("\nWhat the text says of where a result meets a limit, or is lowest or highest, is what these of them say, over all "
               "the values sampled and not only those looked at more closely:\n\n" + "\n\n".join(whole) + "\n" if whole else ""))


def keep(quest_root: Path | str, shown_: list[str], not_made: list[str]) -> None:
    """Record what the tables show and which declared one is not made (:data:`RECORD`); no file when neither."""
    path = Path(quest_root) / RECORD
    if shown_ or not_made:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"shows": shown_, "not_made": not_made}, indent=1) + "\n", encoding="utf-8")
    else:
        path.unlink(missing_ok=True)


def _record(quest_root: Path | str) -> dict[str, Any]:
    try:
        got = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def shown(quest_root: Path | str) -> set[str]:
    """The results the paper's tables give at each setting."""
    return {str(m) for m in _record(quest_root).get("shows") or []}


def not_made(quest_root: Path | str) -> list[str]:
    """Why each table the plan declares and the paper lacks is not made."""
    return [str(w) for w in _record(quest_root).get("not_made") or []]
