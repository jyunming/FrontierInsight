"""The results a study's analysis works out for a setting from several of its runs (a count of distinct outcomes, a share of
runs that end one way, a crossing on a sweep), by setting, whoever wrote the analysis.

No trial returns such a result, so FI's trial record (``raw/trials.json``) does not hold it. Where FI writes the analysis it
keeps them itself (``data/results/derived.json``, core/analysis_frame.py). Where the model wrote it, they are in the run's
RESULT_JSON, in mappings whose keys are FI's own setting keys. Nothing read those: a paper said its main test "was not
reported" at the settings where the run held its value, and gave one setting's count as the study's. :func:`keep` takes them
from the run's result after each run (and again at the write step) and keeps them in :data:`RECORD`; :func:`by_setting` gives both records to FI's
tables of every setting (core/results_by_setting.py) and to the values the writer names (core/paper_values.py).

Only what FI can place is taken: a result the plan declares, that no trial gave a number for (one a trial names without a
value, because it takes all the runs of a setting, is such a result), as a finite number under a key that names one of the
settings that ran. A key can leave settings out (``load=1.5`` for ``load=1.5,N=500``) where only one setting that ran has the
values it gives, or only one of the sub-study that varies just the settings it names (:class:`_Settings`). A result given
one number for each value compared inside a run (``{"mean_gain": {"rule_a": 1.2, "rule_b": 0.4}}``) is taken at each of them,
when every name there is one of the values FI recorded for that setting. One setting given two different numbers for a result
keeps neither.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from . import in_run as _in_run, named_settings as _named_settings

#: Where the analysis FI writes keeps the quantities it worked out (core/analysis_frame.py).
DERIVED = Path("data") / "results" / "derived.json"
#: What :func:`keep` took from the result of an analysis the model wrote.
RECORD = Path(".fi") / "worked_out.json"


def _number(value: Any) -> float | None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    return float(value) if ok else None


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return "_" not in text


def _plain(value: Any) -> str:
    """A setting's value as a key says it, with a whole number said one way (``8`` and ``8.0`` are the same value)."""
    from .frame_table import _fmt

    text = value if isinstance(value, str) else _fmt(value)
    if not _is_number(text):
        return text.strip()
    number = float(text)
    return repr(int(number)) if math.isfinite(number) and number.is_integer() else repr(number)


#: Where one setting of a key ends and the next begins (a value can hold a comma of its own).
_NEXT = re.compile(r",\s*(?=[A-Za-z_]\w*\s*=)")


def _named(key: str) -> dict[str, str] | None:
    """``{setting: value}`` of a key like ``load=1.5,N=500``; ``None`` for a key that is anything else, or that names one
    setting twice."""
    pairs = [part.partition("=") for part in _NEXT.split(key.strip())]
    if any(not eq or not re.fullmatch(r"\s*[A-Za-z_]\w*\s*", name) for name, eq, _value in pairs):
        return None
    said = {name.strip(): _plain(value) for name, _eq, value in pairs}
    return said if len(said) == len(pairs) else None


def _value_name(name: str) -> str:
    """How a result names a value compared inside a run: the value itself, or with its setting (``way=drip``; several are
    compared together: ``dose=2,way=drip``, in any order)."""
    pairs = _named(name)
    return _plain(name) if pairs is None else ",".join(f"{k}={v}" for k, v in sorted(pairs.items()))


class _Index:
    """Settings by number, found by the values they have."""

    def __init__(self, cells: list[dict[str, str]]) -> None:
        self.cells = cells
        self._with: dict[tuple[str, str], set[int]] = {}
        for i, cell in enumerate(cells):
            for pair in cell.items():
                self._with.setdefault(pair, set()).add(i)
        #: The values that are words, not numbers.
        self.words = {v for _axis, v in self._with if not _is_number(v)}

    def fitting(self, said: dict[str, str]) -> set[int]:
        """The settings that have every value of ``said``."""
        sets = sorted((self._with.get(pair, set()) for pair in said.items()), key=len)
        return set.intersection(*sets) if sets else set(range(len(self.cells)))


class _Settings:
    """The settings that ran, and which of them a key of a result names."""

    def __init__(self, cells: list[dict[str, Any]], protocol: dict[str, Any], inside: list[dict[str, Any]] | None = None) -> None:
        self.raw = {str(c["key"]): c for c in cells if c.get("key")}
        #: The values compared inside each run of a setting, by :func:`_value_name`: ``{setting key: {value: the key of its own record}}``.
        self.inside: dict[str, dict[str, str]] = {}
        #: The record of each of those values, by its key.
        self.inside_raw: dict[str, dict[str, Any]] = {}
        for c in inside or []:
            key, level = str(c.get("key") or ""), c.get("level")
            if isinstance(level, dict) and level and key.endswith(end := "," + _in_run.level_key(level)):
                known = self.inside.setdefault(key[: -len(end)], {})
                known[_value_name(_in_run.level_key(level))] = key
                if len(level) == 1:
                    (value,) = level.values()
                    known[_plain(value)] = key
                self.inside_raw[key] = c
        placed = [(k, c["cell"]) for k, c in self.raw.items() if isinstance(c.get("cell"), dict)]
        self._names = [k for k, _cell in placed]
        self._ran = _Index([{str(a): _plain(v) for a, v in cell.items()} for _k, cell in placed])
        #: The names some trial gave a number for: FI's record of the trials holds those.
        self.recorded = {str(n) for c in (*cells, *(inside or [])) if isinstance(c.get("metrics"), dict)
                         for n, m in c["metrics"].items() if has_value(m)}
        subs = protocol.get("sub_studies")
        self.parts = [(frozenset(map(str, s["vary"])), {str(k): _plain(v) for k, v in (s.get("hold") or {}).items()})
                      for s in (subs if isinstance(subs, list) else [])
                      if isinstance(s, dict) and isinstance(s.get("vary"), list) and isinstance(s.get("hold") or {}, dict)]
        self._protocol = protocol
        self._planned: _named_settings.Settings | None = None
        self._ran_of_plan = _named_settings.BySetting()

    def _plan(self) -> _named_settings.Settings:
        """The plan's settings, their values as text, none listed; with them, those of them that ran."""
        if self._planned is None:
            from . import optimise_search as _search

            try:
                grid = _search.study_grid(self._protocol)
                self._planned = _named_settings.Settings(_search.with_axes(grid, {str(k): v for k, v in grid.items()}), _plain)
            except Exception:  # noqa: BLE001 -- a plan without a grid FI can read gives no setting
                self._planned = _named_settings.Settings({}, _plain)
            # a setting that ran can hold more than the plan's (the design a search found for it): then it is that setting
            axes = self._planned.values
            self._ran_of_plan = _named_settings.BySetting(
                (frozenset((a, c[a]) for a in axes), True) for c in self._ran.cells
                if axes and all(a in c and c[a] in vs for a, vs in axes.items()))
        return self._planned

    def _some_not_run(self, said: dict[str, str], holds: list[dict[str, str]]) -> bool:
        """Whether the plan has a setting with the values ``said``, and those one of ``holds`` keeps when there are any, that
        is none of those that ran: more settings there than ran there."""
        plan = self._plan()
        if not plan.values:
            return False
        places = [frozenset({*said.items(), *((a, v) for a, v in hold.items() if a in plan.values)}) for hold in holds or [{}]]
        ran = {c for pairs in places for c in self._ran_of_plan.at(plan.named(pairs))}
        return plan.size_together(places) > len(ran)

    def place(self, key: str, above: tuple[str, ...]) -> str | None:
        """The one setting ``key`` names, under the keys ``above`` it in the result; ``None`` when it names none, or could
        name another setting of the record or of the plan. A key above that gives settings is read with it."""
        if key in self.raw:
            return key
        said = _named(key)
        if said is None:
            return None
        words: list[str] = []
        for outer in above:
            more = _named(outer)
            if more is None:
                words.append(outer.strip())
            elif any(said.get(k, v) != v for k, v in more.items()):
                return None
            else:
                said = {**more, **said}
        fit = self._ran.fitting(said)
        parts = [hold for vary, hold in self.parts if vary == set(said)]

        def held(cell: dict[str, str]) -> bool:  # a key of just the settings one part of the study varies: that part's setting
            return not parts or any(all(cell.get(a, v) == v for a, v in hold.items()) for hold in parts)

        fit = {i for i in fit if held(self._ran.cells[i])}
        if len(fit) != 1 or self._some_not_run(said, parts):
            return None
        (one,) = fit
        # A word above it that is another setting's value contradicts it (a number there can be an index: it says nothing).
        here = set(self._ran.cells[one].values())
        return None if any(w in self._ran.words and w not in here for w in words) else self._names[one]


def _by_inside(entry: Any, known: dict[str, str]) -> dict[str, float]:
    """``{key of the record: number}`` of a result given for each value compared inside a run (``known``); empty when a name in
    it is none of those values, two names of one value disagree, or something there is neither a number nor empty."""
    if not isinstance(entry, dict) or not entry or not known:
        return {}
    out: dict[str, float] = {}
    for name, value in entry.items():
        key, number = known.get(_plain(str(name)), known.get(_value_name(str(name)))), _number(value)
        if key is None or (number is None and value is not None):
            return {}
        if number is not None and out.setdefault(key, number) != number:
            return {}
    return out


def has_value(metric: Any) -> bool:
    """Whether a trial record's ``metric`` holds a number of any trial."""
    raw = metric.get("values") if isinstance(metric, dict) else None
    return isinstance(raw, (list, tuple)) and any(_number(v) is not None for v in raw)


def _settings(quest_root: Path, protocol: dict[str, Any]) -> _Settings:
    """The settings that ran, from FI's trial record."""
    try:
        cells = json.loads((quest_root / "raw" / "trials.json").read_text(encoding="utf-8")).get("cells")
    except (OSError, ValueError, AttributeError):
        cells = None
    cells = [c for c in cells if isinstance(c, dict)] if isinstance(cells, list) else []
    return _Settings([c for c in cells if not c.get("level")], protocol, [c for c in cells if c.get("level")])


def from_result(result: Any, settings: _Settings, names: set[str]) -> dict[str, dict[str, float]]:
    """``{result: {setting key: value}}`` of ``names`` in every mapping of ``result`` whose keys name ``settings``."""
    found: dict[str, dict[str, float]] = {}
    clash: set[tuple[str, str]] = set()

    def walk(node: Any, above: tuple[str, ...]) -> None:
        if isinstance(node, list):
            for x in node:
                walk(x, above)
        if not isinstance(node, dict):
            return
        for key, entry in node.items():
            mine = {n: entry[n] for n in names if _number(entry.get(n)) is not None or isinstance(entry.get(n), dict)
                    } if isinstance(entry, dict) else {}
            where = settings.place(str(key), above) if mine else None
            for name, given in mine.items() if where is not None else ():
                one = _number(given)
                for at, value in ({where: one} if one is not None else _by_inside(given, settings.inside.get(where) or {})).items():
                    if found.setdefault(name, {}).setdefault(at, value) != value:
                        clash.add((name, at))
            walk(entry, (*above, str(key)))

    walk(result, ())
    for name, key in clash:
        found[name].pop(key, None)
    return {n: v for n, v in found.items() if v}


def _where_defined(found: dict[str, dict[str, float]], settings: _Settings, plan: dict[str, Any]) -> dict[str, dict[str, float]]:
    """``found`` without a result at a setting where the plan says it has no value (``undefined_when``)."""
    from . import trial_checks as _trial_checks

    none_at = dict(_trial_checks._metric_names(plan))
    kept = {n: {k: v for k, v in by.items() if not _trial_checks._undefined_here(
        none_at.get(n) or {}, settings.raw.get(k) or settings.inside_raw[k])}
            for n, by in found.items()}
    return {n: by for n, by in kept.items() if by}


def keep(quest_root: Path | str, result: Any, protocol: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    """Take the declared results no trial gave a number for from the run's ``result`` and keep them; returns them. With none (or
    where FI wrote the analysis and keeps its own record) an earlier record is removed."""
    root = Path(quest_root)
    found: dict[str, dict[str, float]] = {}
    if not (root / DERIVED).is_file():
        plan = protocol if isinstance(protocol, dict) else {}
        ran = _settings(root, plan)
        names = {str(m["id"]) for key in ("metrics", "derived") for m in (plan.get(key) if isinstance(plan.get(key), list) else [])
                 if isinstance(m, dict) and m.get("id")}
        found = _where_defined(from_result(result, ran, names - ran.recorded), ran, plan)
    path = root / RECORD
    if found:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"derived": {n: {"status": "ok", "by_setting": v} for n, v in found.items()}}, indent=1),
                        encoding="utf-8")
    else:
        path.unlink(missing_ok=True)
    return found


def by_setting(quest_root: Path | str) -> dict[str, dict[str, Any]]:
    """``{result: {"by_setting": {setting key: value}, "inputs": [...]}}`` of the record there is: FI's own analysis, else
    what :func:`keep` took. ``{}`` with neither, or with one that cannot be read. A quantity FI left out of the results
    (:func:`core.result_checks.left_out_by_record`) is not given: it would come back into the paper by this record."""
    from .result_checks import left_out_by_record

    gone = left_out_by_record(quest_root)
    for rel in (DERIVED, RECORD):
        try:
            data = json.loads((Path(quest_root) / rel).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        items = data.get("derived") if isinstance(data, dict) else None
        out = {}
        for ident, item in (items.items() if isinstance(items, dict) else []):
            values = item.get("by_setting") if isinstance(item, dict) and item.get("status") == "ok" else None
            values = {str(k): float(v) for k, v in values.items() if _number(v) is not None} if isinstance(values, dict) else {}
            if values and str(ident) not in gone:
                out[str(ident)] = {"by_setting": values, "inputs": [str(i) for i in item.get("inputs") or [] if str(i).strip()]}
        return out
    return {}
