"""The tables a study is asked for whose rows its own code found or worked out, printed by FI from the files the code wrote.

A plan declares the tables whose cells are results at the study's settings (core/asked_tables.py) and FI builds them from its
record. A table with one row for each thing the run found (the gaps of a curve, the best design at each of them), or a value
worked out between settings (a shift, a ratio), is in no such record: the study's code writes it to ``data/results/``, and it
never reached the paper. After the run, one model call is shown what the commission asks for, the tables FI already makes
and a listing of those files, and answers with choices only: which file, which columns, which rows, and their names in words.
FI checks every choice against the file and prints the cells itself; what is asked and found in no file is said in QUALITY.md.

* A **sheet** is one table of one file: a CSV, or a dict of records or a list of records of a JSON (:func:`sheets`). Only files
  the finished run wrote are read (:data:`WRITTEN`): never those of a trial run.
* The rows of a printed table are told apart by the columns named ``row``: two rows with the same names mean that runs were
  mixed (a check run beside the main one), and the table is refused. So is a setting of the plan that still takes several
  values and is not printed.
* A unit is printed when the plan gives it for that name, or when the code wrote it into the column's own name.
* Where the file holds the same quantity from a second computation (a finer check), the caption counts the rows that differ.

Pure: the call is made by ``Engine._ask_file_tables`` (core/engine_write.py), and its answer is kept in :data:`RECORD`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from generation import _tables as _pdf_tables

from . import asked_results as _asked
from . import asked_tables as _tables
from . import file_figures as _figures

RECORD = Path(".fi") / "file_tables.json"
#: What the finished run left, file by file (``{"data/results/x.csv": [size, time]}``).
WRITTEN = Path(".fi") / "finished_files.json"
FOLDER = "data/results/"
MAX_TABLES, MAX_ROWS, MAX_COLUMNS = 12, _tables.MAX_ROWS, 9
#: How much of the listing a request holds, and of one sheet: the first rows, and the values of a column that takes few.
_LISTING, _FIRST, _FEW, _SHEET_COLUMNS = 60_000, 3, 12, 60
KINDS = ("number", "label", "flag")
_UNITS = {"pct": "%", "percent": "%", "deg": "°"}
_DIGITS = re.compile(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?")
#: A number inside a column's name; a letter before it makes it part of a name (``v2``, ``M1``).
_IN_NAME = re.compile(r"((?:(?<![^\s_(=])[-\u2212])?(?<![A-Za-z\d.])\d+(?:\.\d+)?)")
#: The columns a table leaves out are named up to this many.
_LEFT_NAMED = 12
_EMPTY = ("", "nan", "none", "null", "n/a", "na")


@dataclass
class Sheet:
    name: str
    columns: list[str]
    rows: list[dict[str, Any]]


def _scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _keyed(key: str) -> dict[str, Any]:
    """The columns a record's key holds: ``source=S1,blur=0`` is two settings; any other key is one name."""
    parts = [p.split("=", 1) for p in re.split(r"[,;|]\s*", key)]
    return {k.strip(): v.strip() for k, v in parts} if all(len(p) == 2 and p[0].strip() for p in parts) else {"name": key}


def _flat(record: dict[str, Any], before: str = "") -> dict[str, Any]:
    """The scalars of a record, those of a record inside it by a dotted name; a list of scalars is one text (:func:`_listed`)."""
    out: dict[str, Any] = {}
    for k, v in record.items():
        if _scalar(v):
            out[before + str(k)] = v
        elif isinstance(v, dict) and before.count(".") < 2:
            out.update(_flat(v, f"{before}{k}."))
        elif isinstance(v, list) and all(_scalar(x) for x in v) and (text := _listed(v)) is not None:
            out[before + str(k)] = text
    return out


#: The longest list of numbers one cell holds (a longer one is a curve, not a cell), and of names (the rest is counted).
_NUMBERS, _NAMES = 12, 40
#: What a cell says of a list with nothing in it: the study's record holds the list, and it holds no name.
NONE_LISTED = "none"


def _listed(values: list[Any]) -> str | None:
    """A list of scalars as one text: every name in full (a long list of names: its first ones and how many there are), "none"
    for an empty list, and ``None`` for a list of numbers too long to be a cell (a curve), which is no column."""
    if not values:
        return NONE_LISTED
    names = [("" if x is None else str(x)) for x in values]
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in values):
        return ", ".join(names) if len(values) <= _NUMBERS else None
    return ", ".join(names) if len(names) <= _NAMES else ", ".join(names[:_NAMES]) + f", and {len(names) - _NAMES} more"


def _by_setting(record: dict[str, Any]) -> bool:
    """Whether a dict holds one record for each setting (``{"speed=2": {...}, ...}``), so it is a sheet and no row."""
    return bool(record) and all("=" in str(k) and isinstance(v, dict) for k, v in record.items())


def _sheet(name: str, rows: list[dict[str, Any]]) -> Sheet:
    return Sheet(name, list(dict.fromkeys(c for r in rows for c in r)), rows)


def _of_json(name: str, data: Any) -> list[Sheet]:
    """The sheets of a JSON: each dict of records and each list of records in it, three levels down."""
    out: list[Sheet] = []

    def inner(where: str, rows: list[tuple[dict[str, Any], dict[str, Any]]]) -> None:
        """Lists of records inside records, each row with the names of the record it is in."""
        found: dict[str, list[dict[str, Any]]] = {}

        def look(of: dict[str, Any], record: dict[str, Any], path: str) -> None:
            for k, v in record.items():
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    found.setdefault(path + str(k), []).extend({**of, **_flat(x)} for x in v)
                elif isinstance(v, dict) and path.count(".") < 2:
                    look(of, v, f"{path}{k}.")

        for of, record in rows:
            look(of, record, "")
        out.extend(_sheet(f"{where} / {k}", v) for k, v in found.items())

    def walk(where: str, value: Any, depth: int) -> None:
        if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
            out.append(_sheet(where, [_flat(x) for x in value]))
            inner(where, [({}, x) for x in value])
        elif isinstance(value, dict) and value:
            records = [v for v in value.values() if isinstance(v, dict)]
            if len(value) > 1 and len(records) == len(value) and not all(_by_setting(r) for r in records) and (
                    all("=" in str(k) for k in value) or len({tuple(sorted(r)) for r in records}) == 1):
                out.append(_sheet(where, [{**_keyed(str(k)), **_flat(v)} for k, v in value.items()]))
                inner(where, [(_keyed(str(k)), v) for k, v in value.items()])
            elif len(value) > 1 and all("=" in str(k) and _scalar(v) for k, v in value.items()):
                out.append(_sheet(where, [{**_keyed(str(k)), "value": v} for k, v in value.items()]))
            elif depth < 3:
                for k, v in value.items():
                    walk(f"{where}: {k}" if depth == 0 else f"{where}.{k}", v, depth + 1)

    walk(name, data, 0)
    return out


def sheets(quest_root: Path | str) -> list[Sheet]:
    """The tables in the result files the finished run wrote (:data:`WRITTEN`); none when FI has no list of them. The
    columns of a result whose numbers the study's script got wrong (:func:`core.result_checks.replaced_names`), and a file
    named after it, are not among them: FI's own tables hold its values."""
    from .result_checks import replaced_names
    from .typed_results import with_trial_keys

    root = Path(quest_root)
    wrong = with_trial_keys(replaced_names(root))
    try:
        written = json.loads((root / WRITTEN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out: list[Sheet] = []
    for rel in sorted(written) if isinstance(written, dict) else []:
        name = str(rel).replace("\\", "/")
        path = root / name
        if not name.startswith(FOLDER) or "/raw/" in name or path.stem in wrong or not path.is_file() or path.stat().st_size > 5_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
            if name.endswith(".csv"):
                out.append(_sheet(name[len(FOLDER):], [{k: v for k, v in r.items() if k} for r in csv.DictReader(io.StringIO(text))]))
            elif name.endswith(".json"):
                out += _of_json(name[len(FOLDER):], json.loads(text))
        except (OSError, ValueError, csv.Error, RecursionError):
            continue
    if wrong:
        out = [Sheet(s.name, [c for c in s.columns if c not in wrong], [{k: v for k, v in r.items() if k not in wrong} for r in s.rows])
               for s in out]
    return [s for s in out if s.rows and len(s.columns) > 1]


def _text(value: Any) -> str:
    return "" if value is None else " ".join(str(value).split())


def _number(value: Any) -> float | None:
    try:
        got = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        return None
    return got if math.isfinite(got) else None


def _unrounded(text: str) -> bool:
    """Whether a cell is a number as a computer holds it (0.25149822478085104): it has a fraction, and more figures than FI
    gives any number of a table (three, and three more where two would read the same)."""
    figures = re.sub(r"[eE].*|\D", "", text).lstrip("0")
    return "." in text and len(figures) > 6 and _number(text) is not None


def _list_written(text: str) -> str:
    """A cell that is a list of numbers (the two ends of an interval), where one is as a computer holds it
    (:func:`_unrounded`): each such number with three figures, and with up to three more where two that differ would read
    the same. Any other number of the list, and any other cell, as it is."""
    from . import paper_values as _values

    held = re.fullmatch(r"([\[(]?)\s*(.*?)\s*([\])]?)", text)
    parts = re.split(r"\s*[,;]\s*", held[2]) if held else []
    numbers = [_number(p) for p in parts]
    if len(parts) < 2 or None in numbers or not any(map(_unrounded, parts)):
        return text
    differ = len(set(numbers))
    for digits in range(3, 7):
        shown = [_values.sig(v, digits) if _unrounded(p) else p for v, p in zip(numbers, parts)]
        if len(set(shown)) == differ:
            break
    return held[1] + ", ".join(shown).replace("-", "\u2212") + held[3]


def _settled(sheet: Sheet, column: str, rows: list[dict[str, Any]]) -> list[float | None]:
    """The numbers of ``column`` at ``rows``. Where the file itself shows the column to be one of its columns minus another
    (in every row it has a number in, two different numbers in one at least), a cell is that difference as
    :func:`core.paper_values.difference` works it out: 0 where the two are one number to the digits a float holds, and not
    the rounding the study's code was left with. Any other column is as written, however small its numbers."""
    from . import paper_values as _values

    own = [_number(r.get(column)) for r in rows]
    if not any(v and abs(v) <= 2 * _values.ROUNDING * max(abs(x) for c in sheet.columns if (x := _number(r.get(c))) is not None)
               for v, r in zip(own, rows)):
        return own  # no cell is as small as a rounding of a number beside it
    whole = [r for r in sheet.rows if _number(r.get(column)) is not None]
    held = {c: numbers for c in sheet.columns if c != column
            and None not in (numbers := [_number(r.get(c)) for r in whole])}

    def is_difference(a: str, b: str) -> bool:
        pairs = list(zip(held[a], held[b]))
        return any(_values.difference(x, y) for x, y in pairs) and all(
            abs(_number(r.get(column)) - (x - y)) <= _values.ROUNDING * max(abs(x), abs(y)) for r, (x, y) in zip(whole, pairs))

    pair = next(((a, b) for a in held for b in held if a != b and is_difference(a, b)), None)
    if pair is None:
        return own
    return [v if v is None or _values.difference(_number(r.get(pair[0])), _number(r.get(pair[1]))) else 0.0 for v, r in zip(own, rows)]


def _finer(texts: list[str], values: list[float | None], more: int) -> list[str]:
    """The cells of a column with ``more`` figures than ``texts``: further decimals, or further significant figures where
    a cell is written with a power of ten."""
    from . import paper_values as _values

    powers = any("e" in t for t in texts)
    places = max((len(t.partition(".")[2]) for t in texts if "e" not in t), default=0) + more
    return [_tables.NO_VALUE if v is None else (_values.sig(v, 3 + more) if powers else f"{v:.{places}f}").replace("-", "\u2212")
            for v in values]


def _told_apart(columns: list[tuple[str, list[float | None]]]) -> list[list[str]]:
    """The cells of the number columns ``(unit, values)``: each as a result's table writes it, and with up to three decimals
    more where two different values of one row, in one unit, would read the same (the two ends of a narrow interval)."""
    written = []
    for _unit_, values in columns:
        write = _tables._written([v for v in values if v is not None])
        cells = [_tables.NO_VALUE if v is None else write(v) for v in values]
        own = [v for v in values if v is not None]
        if all(abs(v) < 1e4 and round(v, 1) == v for v in own) and any(
                _number(c.replace("\u2212", "-")) != v for c, v in zip(cells, values) if v is not None):
            # the file gives one decimal at most and the cells round it away: 37.5 is a place on the study's grid, not 38
            cells = _finer(["0"] * len(cells), values, int(any(v % 1 for v in own)))
        written.append(cells)
    for i, (unit, values) in enumerate(columns):
        for j, (other, theirs) in enumerate(columns[:i]):
            if not unit or unit != other:
                continue
            first = {k: written[k] for k in (i, j)}
            for more in range(1, 4):
                if not any(a is not None and b is not None and not math.isclose(a, b, rel_tol=1e-6) and written[i][n] == written[j][n]
                           for n, (a, b) in enumerate(zip(values, theirs))):
                    break
                for k, own in ((i, values), (j, theirs)):
                    written[k] = _finer(first[k], own, more)
    return written


def _values(sheet: Sheet, column: str) -> list[str]:
    return list(dict.fromkeys(_text(r.get(column)) for r in sheet.rows))


def listing(found: list[Sheet]) -> str:
    """What the request shows of the files: each sheet's columns, the values of those that take few, its first rows."""
    out: list[str] = []
    for s in found:
        columns = s.columns[:_SHEET_COLUMNS]
        few = {c: v for c in columns if 1 < len(v := _values(s, c)) <= _FEW and all(len(x) <= 40 for x in v)}
        more = f" (and {len(s.columns) - len(columns)} more)" if len(s.columns) > len(columns) else ""
        out.append("\n".join([f'### "{s.name}" ({len(s.rows)} rows)', "columns: " + ", ".join(columns) + more,
                              *(f"  {c} takes: {' | '.join(x or '(empty)' for x in v)}" for c, v in few.items()), "first rows:",
                              *(json.dumps({c: r.get(c) for c in columns if _text(r.get(c))}, ensure_ascii=False)[:1500]
                                for r in s.rows[:_FIRST])]))
    text = "\n\n".join(out)
    return text if len(text) <= _LISTING else text[:_LISTING].rsplit("\n\n### ", 1)[0]


#: What the request says before a condition of the commission's ``failure``.
AGAINST = "(a table only when a file holds the rows of this check, never a `not_found`) whether this happened: "


def asked(commission: Any) -> list[str]:
    """Every success item of the commission with how it is checked, what its scope says the study reports, and every failure
    item: which of them ask for a table is the model's to say."""
    out = []
    for key, head in (("success", ""), ("failure", AGAINST)):
        items = commission.get(key) if isinstance(commission, dict) else None
        if key == "failure" and isinstance(commission, dict) and (scope := " ".join(str(commission.get("scope") or "").split())):
            out.append(SCOPE + scope)
        for item in items if isinstance(items, list) else []:
            said, how = (" ".join(str(item.get(k) or "").split()) for k in ("condition", "verify")) if isinstance(item, dict) else ("", "")
            if said or how:
                out.append(head + (f"{said} (checked by: {how})" if how else said))
    return out


#: What the listed line of the scope says before the scope's own words.
SCOPE = ("each number, comparison or check this description of the study says is reported, stated or shown, and no line above "
         "names (the rest of it is only what the study is): ")
_LABEL = re.compile(r"([TFNG])(\d+)")


def uncovered(answer: dict[str, Any], commission: Any, found: list[Sheet], have: int, drawn: int) -> tuple[list[str], list[str]]:
    """What the answer's own account of the asked lines (``lines``: each result a line names and where a reader finds it)
    leaves open: a line it does not go through, a place that is not there, a result shown nowhere though a sheet holds it or
    ``not_found`` does not say so. ``have`` and ``drawn``: how many tables FI makes and figures the study has.
    Returns what to put right, for the second request, and the results shown nowhere, for the quality report."""
    lines = sum(not a.startswith(AGAINST) for a in asked(commission))

    def line(x: dict[str, Any]) -> int:
        return int(n) if (n := str(x.get("line") or "").strip()).isascii() and n.isdigit() else 0

    said = [x for x in answer.get("lines") or [] if 1 <= line(x) <= lines and str(x.get("result") or "").strip()]
    out = [f"`lines` has no entry for line {n}" for n in range(1, lines + 1) if n not in {line(x) for x in said}]
    there = {"T": have, "F": drawn, "N": len(answer.get("tables") or []), "G": len(answer.get("figures") or [])}
    nowhere: list[str] = []
    lacking = Counter(line(x) for x in answer.get("not_found") or [])
    unseen = Counter(line(x) for x in said if str(x.get("where") or "").strip().lower() != "text"
                     and not _LABEL.search(str(x.get("where") or "")))
    lost = {n for n, k in unseen.items() if lacking[n] >= k}  # each result of the line shown nowhere has its own entry
    for x in said:
        what, where = " ".join(str(x.get("result") or "").split())[:120], str(x.get("where") or "").strip()
        labels = _LABEL.findall(where)
        if bad := [a + n for a, n in labels if not 1 <= int(n) <= there[a]]:
            out.append(f"line {x['line']}: {what} is said to be in {', '.join(bad)}, which is not there")
            nowhere.append(what)
        elif not labels and where.lower() != "text" and named(found, x.get("sheet")):
            out.append(f"line {x['line']}: {what} is shown nowhere and the sheet {x['sheet']!r} holds it: make a figure of it (or a "
                       "table, when its rows fit one), and take it out of `not_found`")
            if line(x) not in lost:
                nowhere.append(what)
        elif not labels and where.lower() != "text" and line(x) not in lost:
            out.append(f"line {x['line']}: {what} is shown nowhere: make a table or a figure of it from a sheet, or say in `not_found`, "
                       "with this line's number and an entry for each such result, what the files lack")
            nowhere.append(what)
    return out, list(dict.fromkeys(nowhere))


def parse_reply(data: Any) -> dict[str, Any]:
    """The model's choices as a dict with ``lines``, ``tables``, ``figures``, ``not_found`` and ``body``, whatever else it says; empty lists for no
    answer."""
    data = data if isinstance(data, dict) else {}
    return {k: [x for x in data.get(k) or [] if isinstance(x, kind)] if isinstance(data.get(k), list) else []
            for k, kind in (("lines", dict), ("tables", dict), ("figures", dict), ("not_found", dict), ("body", str))}


def _unit(column: str, said: str) -> str:
    """``said`` when the code wrote that unit into the column's own name (``width_nm`` is in nm), else ``""``."""
    said = said.strip().strip("()")
    tokens = [t.lower() for t in re.split(r"[_.\s]+", column)[1:]]
    return said if said and any(t == said.lower() or _UNITS.get(t) == said for t in tokens) else ""


def held_said(rows: list[dict[str, Any]], held: list[str], protocol: dict[str, Any]) -> str:
    """The rows a choice kept, in words: "speed (rpm) = 5; mixer = A or B", each setting by the plan's label where it has one."""
    labels = protocol.get("labels") if isinstance(protocol, dict) and isinstance(protocol.get("labels"), dict) else {}
    return "; ".join(f"{' '.join(str(labels.get(c) or c.replace('_', ' ')).split())} = "
                     + " or ".join(dict.fromkeys(_text(r.get(c)) for r in rows)) for c in held)


def heading(name: str, unit: str) -> str:
    """A column's or an axis's heading: its unit in brackets, unless the name ends with a bracket already."""
    return f"{name} ({unit})" if unit and not name.endswith(")") else name


def _titles(protocol: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """``{a result's id: (its label, its physical unit)}`` as the plan gives them; a plan's own ``unit`` of a result says what one
    observation of it is (a run, a cell), and is no unit of a value."""
    out = {}
    for m in protocol.get("metrics") or [] if isinstance(protocol, dict) else []:
        if isinstance(m, dict) and m.get("id"):
            out[str(m["id"])] = (" ".join(str(m.get("label") or "").split()), str(m.get("physical_unit") or "").strip())
    return out


def _settings(protocol: dict[str, Any]) -> set[str]:
    return set(_tables._settings(protocol)) | set((protocol or {}).get("numerical_settings") or {} if isinstance(
        (protocol or {}).get("numerical_settings"), dict) else {})


def kept_rows(sheet: Sheet, said: Any) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """``(the rows of a sheet a choice's ``where`` keeps, the ``where``, "")``, or what is wrong with it."""
    where = said if isinstance(said, dict) else {}
    rows = sheet.rows
    for column, want in where.items():
        if column not in sheet.columns:
            return [], where, f"`where` names {column}, which is no column of {sheet.name}"
        wanted = {_text(v) for v in (want if isinstance(want, list) else [want])}
        has = {v: next((w for w in wanted if v == w or (_number(v) is not None and _number(v) == _number(w))), None) for v in _values(sheet, column)}
        if unknown := wanted - {w for w in has.values() if w is not None}:
            return [], where, f"{column} of {sheet.name} never takes {', '.join(sorted(unknown))}"
        rows = [r for r in rows if has[_text(r.get(column))] is not None]
    return rows, where, "" if rows else "no row is left with `where`"


def named(found: list[Sheet], name: Any) -> Sheet | None:
    """The sheet of this name; a name without the file's ending is the one sheet it can be."""
    said = str(name or "").strip()
    if exact := next((s for s in found if s.name == said), None):
        return exact
    same = [s for s in found if s.name.rsplit(".", 1)[0] == said]
    return same[0] if len(same) == 1 else None


def build(choice: dict[str, Any], found: list[Sheet], protocol: dict[str, Any], words: str) -> tuple[str, str]:
    """``(the table's markdown, "")``, or ``("", what is wrong with the choice)``. ``words``: the commission's text, whose
    numbers a caption may repeat."""
    sheet = named(found, choice.get("sheet"))
    if sheet is None:
        return "", f"there is no sheet {choice.get('sheet')!r}"
    columns = [c for c in choice.get("columns") or [] if isinstance(c, dict)] if isinstance(choice.get("columns"), list) else []
    ids = [str(c.get("column") or "") for c in columns]
    if missing := [c for c in ids if c not in sheet.columns]:
        return "", f"{sheet.name} has no column {', '.join(missing)}"
    if len(ids) < 2 or len(set(ids)) != len(ids):
        return "", "`columns` must name two or more columns, each once"
    if len(ids) > MAX_COLUMNS:
        return "", f"it has {len(ids)} columns, more than the {MAX_COLUMNS} a page takes"
    rows, where, why = kept_rows(sheet, choice.get("where"))
    if why:
        return "", why
    held = [column for column in where if column not in ids]
    if len(rows) > MAX_ROWS:
        return "", f"it has {len(rows)} rows, more than the {MAX_ROWS} a page takes: keep some of them with `where`"
    key = [str(k) for k in choice.get("row") or []] if isinstance(choice.get("row"), list) else []
    if not key or [k for k in key if k not in ids]:
        return "", "`row` must name the printed columns that say which row it is"
    names = [tuple(_text(r.get(k)) for k in key) for r in rows]
    if len(set(names)) != len(names):
        return "", (f"two rows have the same {', '.join(key)}: they come from different runs or settings. Name the column that "
                    "tells them apart in `row`, or keep one kind with `where`")
    loose = [c for c in sheet.columns if c in _settings(protocol) and c not in ids and len({_text(r.get(c)) for r in rows}) > 1]
    if loose:
        return "", f"the rows are at several values of {', '.join(loose)}, which the table does not show: print it or keep one with `where`"
    caption = " ".join(str(choice.get("caption") or "").split()).rstrip(".")
    if not caption or len(caption) > 300 or "|" in caption:
        return "", "`caption` must say in one short sentence what the table holds"
    known = set(re.findall(r"\d+(?:\.\d+)?", " ".join([words, *(str(v) for v in where.values()), *ids])))
    if typed := [n for n in _DIGITS.findall(caption) if n not in known]:
        return "", f"the caption types a number ({', '.join(typed)}): say it without one"
    plan = _titles(protocol)
    heads, cells, numbers = [], [], []
    for c, column in zip(columns, ids):
        kind = c.get("kind")
        values = [_text(r.get(column)) for r in rows]
        given = [v for v in values if v.lower() not in _EMPTY]
        if kind not in KINDS:
            return "", f"`kind` of {column} must be one of {', '.join(KINDS)}"
        if kind == "number" and [v for v in given if _number(v) is None]:
            return "", f"{column} is no column of numbers"
        if kind == "flag" and [v for v in given if v.lower() not in ("true", "false", "0", "1", "0.0", "1.0", "yes", "no")]:
            return "", f"{column} is no yes-or-no column"
        label, unit = plan.get(column, ("", ""))
        name = label or " ".join(str(c.get("name") or "").split())
        if not name or len(name) > 90 or name in sheet.columns and "_" in name:
            return "", f"the `name` of {column} must say in words what it holds"
        if not label and (typed := [n for n in _DIGITS.findall(name) if n not in known]):
            return "", f"the `name` of {column} types a number ({', '.join(typed)}): say it without one"
        unit = unit or _unit(column, str(c.get("unit") or ""))
        heads.append(_asked._cell(heading(name, unit)))
        if kind == "number":
            numbers.append((len(cells), unit, _settled(sheet, column, rows)))
            cells.append([])
        elif kind == "flag":
            cells.append([_tables.NO_VALUE if v.lower() in _EMPTY else "yes" if v.lower() in ("true", "1", "1.0", "yes") else "no" for v in values])
        else:
            said = c.get("words") if isinstance(c.get("words"), dict) else {}
            said = {str(k): " ".join(str(v).split()) for k, v in said.items() if str(v).strip()}
            if len(set(said.values())) != len(said) or set(said.values()) & (set(values) - set(said)):
                return "", f"`words` of {column} gives two of its values the same name"
            if typed := [n for v in said.values() for n in _DIGITS.findall(v) if n not in known]:
                return "", f"`words` of {column} types a number ({', '.join(typed)}) the study does not name"
            values = [said.get(v, v if column in key else _list_written(v)) for v in values]  # what names a row stays whole
            if any(map(_unrounded, values)):  # numbers the study's code never rounded, beside words: "no estimate"
                numbers.append((len(cells), unit, _settled(sheet, column, rows)))
            cells.append([_asked._cell(v[:-2] if re.fullmatch(r"-?\d+\.0", v) else v) or _tables.NO_VALUE for v in values])
    for (at, _unit_, _own), text in zip(numbers, _told_apart([(unit, own) for _at, unit, own in numbers])):
        cells[at] = [new if _number(old) is not None else old for new, old in zip(text, cells[at])] if cells[at] else text
    notes = []
    for c, column, head in zip(columns, ids, heads):
        for other in c.get("also_as") or [] if isinstance(c.get("also_as"), list) else []:
            if other not in sheet.columns or other in ids:
                continue
            pairs = [(a, b) for r in rows if (a := _number(r.get(column))) is not None and (b := _number(r.get(other))) is not None]
            if apart := [1 for a, b in pairs if not math.isclose(a, b, rel_tol=0.01, abs_tol=1e-9)]:
                notes.append(f"A second computation of {head} differs by more than 1% in {len(apart)} of {len(pairs)} rows")
    if held:
        notes.append("Only the rows with " + _asked._cell(held_said(rows, held, protocol)))
    notes += not_printed(sheet, rows, ids, heads)
    if any(_tables.NO_VALUE in column for column in cells):
        notes.append(f"{_tables.NO_VALUE}: the study's files give no value")
    head = f"**Table {_asked.NUMBER}.** {_asked._cell(caption)}." + "".join(f" {n}." for n in notes)
    aligned = "".join("---:|" if c.get("kind") == "number" else "---|" for c in columns)
    return "\n".join([head, "", "| " + " | ".join(heads) + " |", "|" + aligned,
                      *("| " + " | ".join(line) + " |" for line in zip(*cells))]), ""


def _one_number_apart(column: str, other: str) -> tuple[str, str] | None:
    """The one number the names of two columns differ in (``loss_at_20_nm``, ``loss_at_25_nm``); None when they differ in
    anything else."""
    a, b = _IN_NAME.split(column), _IN_NAME.split(other)
    apart = [(x, y) for x, y in zip(a, b) if x != y]
    if len(a) != len(b) or len(apart) != 1 or not all(_IN_NAME.fullmatch(x) for x in apart[0]):
        return None
    return apart[0]


def not_printed(sheet: Sheet, rows: list[dict[str, Any]], ids: list[str], heads: list[str]) -> list[str]:
    """Said under a table that prints some of the columns of its file that are named alike but for one number (one quantity at
    several settings, mostly): the others and the numbers there, so the printed ones do not read as all of them. Only what
    the names and the cells show is said, never what the number stands for."""
    left: dict[tuple[int, str], list[tuple[str, str]]] = {}
    for other in sheet.columns:
        if other in ids:
            continue
        for n, column in enumerate(ids):
            if apart := _one_number_apart(column, other):
                left.setdefault((n, apart[0]), []).append((other, apart[1]))
                break
    out: list[str] = []
    for (n, printed), others in left.items():
        named = [at for _other, at in others]
        where = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
        if len(named) > _LEFT_NAMED:
            order = sorted(named, key=lambda at: float(at.replace("\u2212", "-")))
            where = f"{len(named)} other numbers, from {order[0]} to {order[-1]},"
        cells = [_number(r.get(other)) for other, _at in others for r in rows]
        values = [v for v in cells if v is not None]
        span = ""
        if values:
            low, high = min(values), max(values)
            ends = [f"{v:.4g}" for v in (low, high)]
            if low != high and ends[0] == ends[1]:
                ends = [repr(low), repr(high)]
            span = f"; the numbers there are {'all ' + ends[0] if low == high else f'from {ends[0]} to {ends[1]}'}"
            span += f" ({len(cells) - len(values)} of {len(cells)} cells hold none)" if len(values) < len(cells) else ""
        # A heading without the number says which one it stands for.
        head = heads[n] if printed in _IN_NAME.findall(heads[n]) else f"{heads[n]} ({printed} in the file)"
        out.append(f"The file also has the column {head} with {where} in place of {printed}, not printed here{span}")
    return out


def body(answer: dict[str, Any], have: list[str], found: list[Sheet], protocol: dict[str, Any], words: str) -> list[str]:
    """The titles (:func:`core.asked_results.title_of`) of the tables the answer names for the paper's body, the most important
    first: ``T3`` is the third of ``have`` (the tables FI made already), ``N1`` the first of its own. A label that names no
    table is left out."""
    out: list[str] = []
    own = answer.get("tables") or []
    for label in answer.get("body") or []:
        m = re.fullmatch(r"([TN])(\d+)", label.strip())
        n = int(m.group(2)) - 1 if m else -1
        if m is None or not 0 <= n < len(have if m.group(1) == "T" else own):
            continue
        text = have[n] if m.group(1) == "T" else build(own[n], found, protocol, words)[0]
        if text:
            out.append(_asked.title_of(text))
    return list(dict.fromkeys(out))


def made(answer: dict[str, Any], found: list[Sheet], protocol: dict[str, Any], words: str) -> tuple[list[str], list[str]]:
    """``(each table's markdown, what is wrong with the others)`` of an answer (:func:`parse_reply`)."""
    out: list[str] = []
    wrong: list[str] = []
    for n, choice in enumerate(answer.get("tables") or [], 1):
        text, why = build(choice, found, protocol, words) if len(out) < MAX_TABLES else ("", f"more than {MAX_TABLES} tables")
        if text:
            out.append(text)
        else:
            what = " ".join(str(choice.get("answers") or choice.get("caption") or "").split())[:200]
            wrong.append(f"table {n}{f' ({what})' if what else ''}: {why}")
    return out, wrong


def sha(found: list[Sheet], have: list[str], commission: Any = None) -> str:
    """What the choices were made on: what the commission asks for, the files' content and the titles of the tables FI made
    already."""
    of = ["tables and figures", MAX_TABLES, asked(commission), [[s.name, s.rows] for s in found], [_asked.title_of(t) for t in have]]
    return hashlib.sha256(json.dumps(of, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def missing(answer: dict[str, Any]) -> list[str]:
    """What the answer says is asked for and in no file, one sentence each."""
    said = [(" ".join(str(x.get(k) or "").split()) for k in ("asked", "why")) for x in answer.get("not_found") or []]
    return list(dict.fromkeys(f"{what} ({why.rstrip('.')})" if why else what for what, why in said if what))


def keep(quest_root: Path | str, of: str, texts: list[str], not_made_: list[str], body_: list[str] | None = None,
         figures: list[dict[str, Any]] | None = None) -> None:
    """Record the tables made from the files ``of`` (:func:`sha`), what is not made, the titles of the tables for the
    paper's body (:func:`body`) and what the figures draw (core/file_figures.py); no file when none."""
    path = Path(quest_root) / RECORD
    if not (of or texts or not_made_):
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"of": of, "tables": texts, "not_made": not_made_, "body": body_ or [],
                                "figures": figures or []}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def kept(quest_root: Path | str) -> dict[str, Any]:
    """The record of the last answer: ``of`` (what it was made from), ``tables`` (markdown), ``not_made`` (in words),
    ``body`` (titles) and ``figures`` (what each draws)."""
    try:
        got = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def tables(quest_root: Path | str) -> list[str]:
    return [str(t) for t in kept(quest_root).get("tables") or []]


def for_body(quest_root: Path | str) -> list[str]:
    return [str(t) for t in kept(quest_root).get("body") or []]


def not_made(quest_root: Path | str) -> list[str]:
    """What the commission asks to be listed and the paper lacks, each with why."""
    return [str(w) for w in kept(quest_root).get("not_made") or []]


def evidence(quest_root: Path | str, given: str = "") -> str:
    """The tables for the check of the paper's claims, each whole, but for those the check is ``given`` already (the
    supplement's); ``""`` when there is none."""
    whole = (t.replace(f"**Table {_asked.NUMBER}.** ", "").strip() for t in tables(quest_root))
    said = "\n\n".join(t for t in whole if t not in given)
    return f"The tables FI printed from the files the study's code wrote:\n\n{said}\n\n" if said else ""


def writer_note(quest_root: Path | str, moved: set[str] = frozenset()) -> str:
    """What the writer is told of these tables, each whole, those of ``moved`` (titles) marked as in the supplement; ``""``
    when there is none."""
    said = [_asked.marked(t, moved) for t in tables(quest_root) if t.count("**") >= 2]
    if not said:
        return ""
    return ("\nFI also adds these tables from the files the study's code wrote. Refer to one by what it holds and never write it "
            "yourself; say in words what it shows (which is largest, where a remedy helps and where it does not), and type none "
            "of its numbers. What the text says agrees with every row:\n\n" + "\n\n".join(said) + "\n")


def request(found: list[Sheet], commission: Any, protocol: dict[str, Any], made_: list[str], wrong: list[str] | None = None,
            before: str = "", drawn: list[str] | None = None) -> dict[str, str]:
    """The blocks of the prompt (``agents/file_tables.md``). ``made_``: the tables FI already makes, as markdown; ``wrong`` and
    ``before``: what FI could not use of the answer before, and that answer. ``drawn``: the captions of the
    figures the study has."""
    plan = protocol if isinstance(protocol, dict) else {}
    results = [f"- {i}: {label or i}{f' ({unit})' if unit else ''}" for i, (label, unit) in _titles(plan).items()]
    again = ("\n## Your answer before, and what FI could not use of it\n" + before + "\n\n" + "\n".join(f"- {w}" for w in wrong)
             + "\n\nGive the whole answer again with these put right; leave out a table or a figure that cannot be made.\n") if wrong else ""
    have = [f"({math.ceil(_pdf_tables.printed_lines(t))} lines) " + " / ".join(
        line for line in t.split("\n") if line.startswith(("**Table", "| ")))[:600] for t in made_]
    return {"max_rows": str(MAX_ROWS), "max_columns": str(MAX_COLUMNS), "max_tables": str(MAX_TABLES), "again_block": again,
            "max_body": str(_asked.MAX_BODY), "max_page": str(_asked.ROOM), "max_figures": str(_figures.MAX_FIGURES), "max_panels": str(_figures.MAX_PANELS), "max_lines": str(_figures.MAX_LINES),
            "drawn_block": "\n".join(f"- F{n}: {c}" for n, c in enumerate(drawn or [], 1)) or "(none)",
            "asked_block": "\n".join(f"{n}. {a}" for n, a in enumerate(asked(commission), 1)) or "(nothing)",
            "made_block": "\n".join(f"- T{n}: {h}" for n, h in enumerate(have, 1)) or "(none)",
            "plan_block": "Settings: " + (", ".join(sorted(_settings(plan))) or "(none)") + "\nResults:\n" + "\n".join(results),
            "files_block": listing(found)}
