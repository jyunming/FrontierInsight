"""A comparison with a value that is not a number, seen where the study's analysis makes it.

A value that is not a number (a ``NaN``) is "no" to every ordering question: ``nan <= 6`` and ``nan > 6`` are both false. A
study's analysis that reads FI's record of the trials (where a setting whose quantity could not be evaluated holds a ``NaN``,
counted under ``non_finite``) and asks such a question prints the answer as if the value were an ordinary one: an expectation
"refuted" that holds in every row that has a number, a setting shown as not failing a limit it could not be tested against,
a "largest" that depends on the order of the values. Nothing in the printed numbers shows it, and a check that reads the
code's text for it needs a new rule for every way of writing the comparison.

Here FI observes it instead, from its own record and not from any reading of the code: the analysis is run once more on the
study's own stored trials, in a copy, with every ``NaN`` the record holds read as a float that notes each ordering
comparison made on it (the operator, the file and the line of the study's code that made it). The finding is the place, and
nothing else: the line and how often it asked. It goes to the repair of the analysis the numerical warnings go to, and when
the repair did not remove it the study goes on and the paper says so (:mod:`core.evidence`); it never ends a study.

What is seen, and what is not: a ``NaN`` the record holds that the analysis reads through ``json`` and compares as a Python
number (also through ``min``, ``max`` and ``sorted``, and arithmetic on it). Not seen: a comparison made inside a NumPy
array (the value has become an array element), a value turned into a plain ``float()`` first, and a ``NaN`` the analysis makes
itself. An equality test (``x != x``, ``math.isnan``) is the way to ask whether a value is missing and is not noted.

This file is also the observer: FI runs ``python this_file.py code/experiment.py`` in the copy, with only the standard library.
"""

from __future__ import annotations

import json
import os
import sys

#: The kind of numeric warning (:mod:`core.numeric_warnings`) a finding of this module is.
KIND = "compared_missing"
#: Where the observer writes what it saw, in the folder it ran in, and where FI keeps the last observation of the study.
SITES_NAME = "not_a_number_sites.json"
RECORD_NAME = "NOT_A_NUMBER.json"
#: The observation is given at most this long, and at most this many places are told.
MAX_SECONDS = 300
MAX_PLACES = 12


# --- the observer: runs in the copy of the study, never imported by the study ----------------------------------------------


def observe(script: str, code_dir: str, out_path: str) -> None:
    """Run ``script`` as ``__main__`` with each JSON ``NaN`` replaced by a float that notes ordering comparisons made on it
    from a line of the files under ``code_dir``, and write the places to ``out_path`` when the script ends."""
    import atexit
    import collections
    import json.decoder
    import runpy

    code_dir = os.path.abspath(code_dir)
    seen: collections.Counter = collections.Counter()

    def place() -> tuple[str, int] | None:
        frame = sys._getframe(2)
        while frame is not None:
            name = os.path.abspath(frame.f_code.co_filename)
            if name.startswith(code_dir + os.sep):
                return os.path.relpath(name, code_dir).replace(os.sep, "/"), frame.f_lineno
            frame = frame.f_back
        return None

    class Missing(float):
        """A value the record holds as not a number: every ordering question about it is noted and answered as float does."""

    def asked(op: str):
        def compare(self, other):
            found = place()
            if found is not None:
                seen[(found[0], found[1], op)] += 1
            return False
        return compare

    def stays_missing(name: str):
        base = getattr(float, name)

        def calc(self, *args):
            result = base(self, *args)
            return Missing("nan") if isinstance(result, float) and result != result else result
        return calc

    for op in ("lt", "le", "gt", "ge"):
        setattr(Missing, f"__{op}__", asked(op))
    for name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "radd", "rsub", "rmul", "rtruediv", "rfloordiv",
                 "rmod", "rpow", "neg", "pos", "abs"):
        if hasattr(float, f"__{name}__"):
            setattr(Missing, f"__{name}__", stays_missing(f"__{name}__"))
    json.decoder._CONSTANTS["NaN"] = Missing("nan")

    def write() -> None:
        places = []
        for (name, line, op), count in sorted(seen.items()):
            try:
                with open(os.path.join(code_dir, name), encoding="utf-8") as handle:
                    text = handle.read().splitlines()[line - 1].strip()
            except (OSError, UnicodeDecodeError, IndexError):
                text = ""
            places.append({"file": name, "line": line, "op": op, "count": count, "text": text[:160]})
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump({"places": places}, handle)

    atexit.register(write)
    sys.path.insert(0, code_dir)
    sys.argv = [script]
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        pass


# --- FI's side: what the observation says ----------------------------------------------------------------------------------

_OPS = {"lt": "<", "le": "<=", "gt": ">", "ge": ">="}


def helper_text() -> str:
    """The text of this file, as FI runs it beside the copy of the study."""
    from pathlib import Path

    return Path(__file__).read_text(encoding="utf-8")


def places_of(record: object, code_dir: object = None) -> list[dict]:
    """The places an observation names, the study's own lines only (a line of a file FI wrote, such as its helper of the
    declared extremes, is not the study's), by file and line."""
    from pathlib import Path

    from . import code_findings as _findings

    places = record.get("places") if isinstance(record, dict) else None
    out = []
    for p in places if isinstance(places, list) else []:
        if not (isinstance(p, dict) and isinstance(p.get("file"), str) and isinstance(p.get("line"), int)):
            continue
        if code_dir is not None and _findings.in_fi_lines(Path(str(code_dir)), p["file"], p["line"]):
            continue
        out.append(p)
    return sorted(out, key=lambda p: (str(p["file"]), p["line"]))


def describe(place: dict) -> str:
    """One place, in plain words: where it is, the line, and how often it asked."""
    times = int(place.get("count") or 1)
    text = str(place.get("text") or "")
    return (f"{place['file']} line {place['line']}" + (f" (`{text}`)" if text else "") +
            f" asked whether a value that is not a number is {'less' if str(place.get('op')) in ('lt', 'le') else 'more'}"
            f" than another, {times} time{'s' if times != 1 else ''}, and was told no")


def findings(places: list[dict]) -> list[tuple[str, str]]:
    """``(kind, text)`` of each of the first :data:`MAX_PLACES` places, for the numeric warnings."""
    return [(KIND, describe(p)) for p in places[:MAX_PLACES]]


def directive() -> str:
    """What the repair request says about a finding of this kind (it follows the findings)."""
    return (
        "A value that is not a number is a value the run could not evaluate (FI's record counts it under `non_finite`, with "
        "the reason under `why_missing`). Every ordering question about it, `<`, `<=`, `>` or `>=`, is answered no, so the "
        "line named above printed a verdict (met, refuted, passes, does not fail, the largest) that no value stands behind. "
        "At each line named, test for a missing value first (`math.isfinite(value)`, or a record that holds `None`) and give "
        "the case its own answer: the setting is left out of the comparison and counted as not evaluated, never as passing or "
        "as failing. Do not turn the value into a number (`0`, `inf`) to make the comparison run."
    )


def read(path: object) -> dict | None:
    try:
        from pathlib import Path

        data = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


if __name__ == "__main__":
    observe(sys.argv[1], os.path.dirname(os.path.abspath(sys.argv[1])), SITES_NAME)
