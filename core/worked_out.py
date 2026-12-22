"""The results a study's analysis works out for a setting from several of its runs (a count of distinct outcomes, a share of
runs that end one way, a crossing on a sweep), by setting, whoever wrote the analysis.

No trial returns such a result, so FI's trial record (``raw/trials.json``) does not hold it. Where FI writes the analysis it
keeps them itself (``data/results/derived.json``, core/analysis_frame.py). Where the model wrote it, they are in the run's
RESULT_JSON, in mappings whose keys are FI's own setting keys. Nothing read those: a paper said its main test "was not
reported" at the settings where the run held its value, and gave one setting's count as the study's. :func:`keep` takes them
from the run's result after each run (and again at the write step) and keeps them in :data:`RECORD`; :func:`by_setting` gives both records to FI's
tables of every setting (core/results_by_setting.py) and to the values the writer names (core/paper_values.py).

Only what FI can place is taken: a result the plan declares, that no trial returns, as a finite number under a key that is
one of the settings that ran. One setting given two different numbers for a result keeps neither.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

#: Where the analysis FI writes keeps the quantities it worked out (core/analysis_frame.py).
DERIVED = Path("data") / "results" / "derived.json"
#: What :func:`keep` took from the result of an analysis the model wrote.
RECORD = Path(".fi") / "worked_out.json"


def _number(value: Any) -> float | None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    return float(value) if ok else None


def _settings(quest_root: Path) -> tuple[set[str], set[str]]:
    """``(the keys of the settings that ran, the names their trials returned)`` from FI's trial record."""
    try:
        cells = json.loads((quest_root / "raw" / "trials.json").read_text(encoding="utf-8")).get("cells")
    except (OSError, ValueError, AttributeError):
        return set(), set()
    cells = [c for c in cells or [] if isinstance(c, dict) and not c.get("level")] if isinstance(cells, list) else []
    return ({str(c["key"]) for c in cells if c.get("key")},
            {str(n) for c in cells if isinstance(c.get("metrics"), dict) for n in c["metrics"]})


def from_result(result: Any, keys: set[str], names: set[str]) -> dict[str, dict[str, float]]:
    """``{result: {setting key: value}}`` of ``names`` in every mapping of ``result`` whose keys are setting ``keys``."""
    found: dict[str, dict[str, float]] = {}
    clash: set[tuple[str, str]] = set()

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for x in node:
                walk(x)
        if not isinstance(node, dict):
            return
        for key, entry in node.items():
            if str(key) in keys and isinstance(entry, dict):
                for name in names & {str(n) for n in entry}:
                    value = _number(entry.get(name))
                    if value is None:
                        continue
                    had = found.setdefault(name, {}).setdefault(str(key), value)
                    if had != value:
                        clash.add((name, str(key)))
            walk(entry)

    walk(result)
    for name, key in clash:
        found[name].pop(key, None)
    return {n: v for n, v in found.items() if v}


def keep(quest_root: Path | str, result: Any, protocol: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    """Take the declared results no trial returns from the run's ``result`` and keep them; returns them. With none (or
    where FI wrote the analysis and keeps its own record) an earlier record is removed."""
    root = Path(quest_root)
    found: dict[str, dict[str, float]] = {}
    if not (root / DERIVED).is_file():
        keys, returned = _settings(root)
        plan = protocol if isinstance(protocol, dict) else {}
        names = {str(m["id"]) for key in ("metrics", "derived") for m in (plan.get(key) if isinstance(plan.get(key), list) else [])
                 if isinstance(m, dict) and m.get("id")}
        found = from_result(result, keys, names - returned)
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
