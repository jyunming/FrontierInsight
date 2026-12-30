"""Which results the study's own analysis asks FI's record of the trials for, seen while it runs on the small run's trials.

An analysis script the model wrote reads ``metrics`` of each setting by name. A name no trial returned gives nothing, and
``metrics.get("rate", {})`` then counts to 0 or to an empty figure without any error: the study's results are right in
FI's record and wrong in the paper. It happens when a repair gives a result of the simulation its planned name and the
analysis keeps the old one. The names are observed, never read from the code's text: while FI runs the script on its
scratch copy (core/pipeline_gate.py), :data:`WATCH` (a ``sitecustomize`` module of that run alone) makes the ``metrics``
of a loaded ``trials.json`` note each name they are asked for. An analysis that takes them as a whole (a loop over
``items()``, a table made of them) or reads the file another way leaves no claim.

:func:`judge` says a fault only when both sides show it: the script asks for a name no trial returned, and a result the
plan declares that the trials do return is neither asked for nor reported under its name. A name tried first and replaced
by the right one is no fault, nor is a result the script works out again from another one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: The folder of :data:`WATCH` in the scratch copy, and the file it writes.
FOLDER = "fi_watch"
OUT = Path(FOLDER) / "asked.json"
OUT_ENV = "FI_ASKED_NAMES"

WATCH = '''"""FI's own: notes which results the analysis asks the record of the trials for (one run on FI's scratch copy)."""
import atexit
import json
import os

_out = os.environ.pop("FI_ASKED_NAMES", "")
if _out:
    _asked, _whole, _seen = set(), [], []

    class _Metrics(dict):
        def __getitem__(self, name):
            _asked.add(str(name))
            return dict.__getitem__(self, name)

        def get(self, name, default=None):
            _asked.add(str(name))
            return dict.get(self, name, default)

        def __contains__(self, name):
            _asked.add(str(name))
            return dict.__contains__(self, name)

        def __iter__(self):
            _whole.append(1)
            return dict.__iter__(self)

        def keys(self):
            _whole.append(1)
            return dict.keys(self)

        def values(self):
            _whole.append(1)
            return dict.values(self)

        def items(self):
            _whole.append(1)
            return dict.items(self)

        def copy(self):
            _whole.append(1)
            return dict(dict.items(self))

        def __reduce__(self):  # sent to another process, or copied deeply: a plain dict there
            _whole.append(1)
            return dict, (dict(dict.items(self)),)

    _loads = json.loads

    def loads(*args, **kwargs):
        data = _loads(*args, **kwargs)
        cells = data.get("cells") if type(data) is dict else None
        for cell in cells if type(cells) is list else ():
            if type(cell) is dict and type(cell.get("metrics")) is dict:
                cell["metrics"] = _Metrics(cell["metrics"])
                _seen.append(1)
        return data

    json.loads = loads  # json.load calls it too

    def _write():
        with open(_out, "w", encoding="utf-8") as f:
            json.dump({"asked": sorted(_asked), "whole": bool(_whole), "loaded": bool(_seen)}, f)

    atexit.register(_write)
'''


def watch(scratch: Path, env: dict[str, str]) -> None:
    """Prepare the run of the analysis in ``scratch``: the module, and ``env`` (changed) so that Python loads it."""
    folder = Path(scratch) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sitecustomize.py").write_text(WATCH, encoding="utf-8")
    import os

    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(folder.resolve()), env.get("PYTHONPATH", "")) if p)
    env[OUT_ENV] = str((Path(scratch) / OUT).resolve())


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return {str(k) for k in value}.union(*(_keys(v) for v in value.values()))
    return set().union(*(_keys(v) for v in value)) if isinstance(value, list) else set()


def read(scratch: Path, stdout: str) -> dict[str, Any]:
    """What the run asked for: ``{"asked": [names], "returned": [names], "reported": [names]}`` (``returned``: every result a
    setting of its copy of the record holds; ``reported``: every key of the ``RESULT_JSON`` line of its ``stdout``), or ``{}``
    when nothing can be claimed."""
    line = next((ln for ln in reversed((stdout or "").splitlines()) if ln.startswith("RESULT_JSON:")), "")
    try:
        reported = _keys(json.loads(line.partition(":")[2]))
        got = json.loads((Path(scratch) / OUT).read_text(encoding="utf-8"))
        cells = json.loads((Path(scratch) / "raw" / "trials.json").read_text(encoding="utf-8")).get("cells") or []
    except (OSError, ValueError, AttributeError):
        return {}
    if not got.get("loaded") or got.get("whole"):
        return {}
    returned = {str(n) for c in cells if isinstance(c, dict) and isinstance(c.get("metrics"), dict) for n in c["metrics"]}
    return {"asked": [str(n) for n in got.get("asked") or []], "returned": sorted(returned),
            "reported": sorted(reported)}


def judge(reads: dict[str, Any] | None, declared: list[str]) -> tuple[list[str], list[str]]:
    """``(names asked for that no trial returned, results of the plan the trials return and the script neither asks for nor
    reports)``; two empty lists unless both are there. ``declared``: the ids of the plan's results."""
    asked, returned, reported = (set((reads or {}).get(k) or []) for k in ("asked", "returned", "reported"))
    absent = sorted(asked - returned)
    unread = [d for d in declared if d in returned and d not in asked and d not in reported]
    return (absent, unread) if absent and unread else ([], [])
