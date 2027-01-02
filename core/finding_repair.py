"""Repair of the code reader's findings: test first, one finding at a time, never a version that breaks something.

The reader finds real faults, and a whole-file rewrite for a batch of them fixed few and broke others. Here each issue
(:mod:`core.code_findings`: a finding by a stable id) is taken on its own, the ones that can change a reported number or
figure first:

1. **A failing test.** The code model is asked for a small test that fails, by an assertion, on the CURRENT code because
   of the finding (:data:`TEST_HEAD`). FI runs it twice. If it passes, the finding is *not demonstrated*: it is recorded
   as such and never repaired (a repair would chase the reader's wording). A test that fails for any other reason (it
   raised, did not import) shows nothing and is asked for again, within its bound. When the code model's tries end without
   showing the finding (its test passes, errors or is refused), the other model configured for review is asked ONCE for the
   test with the same request, and its test is judged by the same rules (:func:`_judge_reply`); the record says which model
   wrote the test that showed the finding.
2. **A repair of the function(s) involved**, not of the file (:data:`REPAIR_HEAD`): the reply's functions are spliced into
   the file (:func:`splice`), same names and same parameters; a finding that names no function is repaired in its file
   (the whole file, or the reply's functions when it holds nothing else), and the file must keep everything it had
   (:func:`core.code_review.repair_problem`). What a reply changes beyond the finding is put back as the file had it and
   named (:func:`put_back_outside`); the finding's test decides on the rest. A reply that cannot be placed at all is asked
   for once more inside the same request, and a failed call is given back and recorded as "not asked" (:class:`NotAsked`).
3. **Accepted only when nothing else broke.** The new test passes, every test that passed before still passes (the
   equation tests, every earlier accepted finding test), no static check has more faults than before, and the file
   keeps what FI reads from it. Otherwise the previous text is put back: a version that broke something is never kept.
4. **Bounded.** Each issue has a few tries of each kind (:data:`TEST_CALLS`, :data:`REPAIR_CALLS`) and the quest a
   total (:data:`core.code_review.MAX_FINDING_CALLS`, the other model's test request included); every model request is counted on disk BEFORE it is made, so a
   resume never asks again. A function that still fails after its tries may be rewritten ONCE by the other model
   configured for review (:data:`OTHER_CALLS`), and the record says which model fixed it.

Nothing here knows the engine: the model, the test runs and the regression snapshot are passed in (:class:`Env`).
"""

from __future__ import annotations

import ast
import asyncio
import copy
import difflib
import hashlib
import inspect
import json
import math
import re
import string
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Iterator

from . import code_findings as _issues
from . import extremes as _extremes
from . import function_steps as _steps
from . import optimise as _optimise
from . import skeleton as _skeleton
from . import small_run as _small
from . import trial_runner as _trials
from .provider import ProviderUnusable

#: Where a test written for an issue is kept (under the quest root).
TEST_DIR = Path(".fi") / "finding_tests"
#: Per issue, in all its rounds: requests for a test, requests for a repair by the code model, requests to the other model.
TEST_CALLS = 3
REPAIR_CALLS = 3
OTHER_CALLS = 1
#: Per issue: requests that ask which of two tests that disagree states the plan (:func:`_settle_dispute`), counted apart from the
#: others so that the other model's repair try is never spent by one.
DISPUTE_CALLS = 2
#: Per issue: the one request that asks whether a finding is a fault at all (:func:`_refuted`).
REFUTE_CALLS = 1
#: The most functions one reply may replace in a file.
MAX_FUNCTIONS = 3
#: Issues that change no reported result are repaired only while the quest has used fewer requests than this.
MINOR_LIMIT = 30
#: The openings of the two requests (``agents/code_finding_test.md``, ``agents/code_review_repair.md``).
TEST_HEAD = "# A Test That Shows One Finding"
REPAIR_HEAD = "# Code That Does Not Do What the Plan Requires"
DISPUTE_HEAD = "# Two Tests That Disagree"
MARK = "FINDING_TESTS:"
_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)

#: Run in the quest's environment: imports each test file with ``code/`` on the path and calls its ``test_*`` functions.
#: Only an ``AssertionError`` raised by the test's own check of values is a failure (``kind: assertion``, with the line of
#: the check). Anything else is an error that shows nothing, with the place it was raised (``place``: ``program`` when the
#: deepest frame in the quest's files is under ``code/``, ``test`` when it is the test file) and its ``file:line``: an
#: exception (``kind: exception``), a failed assertion after the test's own arithmetic gave NaN, which no assertion can
#: pass (``own_nan``), an exception the test caught and turned into an assertion (``wrapped``; it is judged by
#: the exception it caught), and an assertion the program's own code raised (``program_assert``).
HARNESS = '''
import ast, importlib.util, json, os, sys, traceback, warnings
code_dir = os.path.abspath({code!r})
sys.path.insert(0, code_dir)
sys.path.append(os.path.abspath({helpers!r}))  # after code/ and the packages: only for FI's helper when code/ has none

def where(e, path):
    place, at, line = "library", "", ""
    for f in traceback.extract_tb(e.__traceback__):
        fn = os.path.abspath(f.filename)
        if fn == path:
            place, at, line = "test", os.path.basename(fn) + ":" + str(f.lineno), f.line or ""
        elif fn.startswith(code_dir + os.sep):
            place, at, line = "program", "code/" + os.path.relpath(fn, code_dir).replace(os.sep, "/") + ":" + str(f.lineno), f.line or ""
    return place, at, line[:200]

def said(e):
    return (type(e).__name__ + ": " + str(e))[:300]

def judged(name, e, path):
    if isinstance(e, AssertionError):
        caught = e.__cause__ or e.__context__
        if caught is not None and not isinstance(caught, AssertionError):
            place, at, line = where(caught, path)
            return {{"test": name, "status": "error", "kind": "wrapped", "place": place, "at": at, "line": line,
                     "detail": said(caught) + " (the test turned it into an assertion)"}}
        place, at, line = where(e, path)
        if place != "program":
            return {{"test": name, "status": "fail", "kind": "assertion", "place": place, "at": at, "line": line,
                     "detail": str(e)[:300]}}
        return {{"test": name, "status": "error", "kind": "program_assert", "place": place, "at": at, "line": line,
                 "detail": said(e)}}
    place, at, line = where(e, path)
    return {{"test": name, "status": "error", "kind": "exception", "place": place, "at": at, "line": line,
             "detail": said(e)}}

# The lines of a test file where its own arithmetic gave NaN (0/0): no assertion on such a value can pass.
OWN_NAN = []
show = warnings.showwarning

def note(message, category, filename, lineno, file=None, line=None):
    if issubclass(category, RuntimeWarning) and "invalid value" in str(message) and os.path.basename(filename) in TESTS:
        OWN_NAN.append(lineno)
    else:
        show(message, category, filename, lineno, file, line)

TESTS = {{os.path.basename(p) for p in {paths!r}}}
warnings.showwarning = note
warnings.filterwarnings("always", message="invalid value", category=RuntimeWarning, module="finding_test_")

def is_nan(v):
    if isinstance(v, (list, tuple, dict)):
        return any(is_nan(x) for x in (v.values() if isinstance(v, dict) else v))
    try:
        return bool(getattr(v != v, "any", lambda: v != v)())
    except Exception:
        return False

def not_a_number(row, path, e):
    # Only when the statement that failed holds such a value: a NaN the test made and never compared changes nothing.
    if row.get("status") != "fail" or not OWN_NAN:
        return row
    frames = [(f, n) for f, n in traceback.walk_tb(e.__traceback__) if os.path.abspath(f.f_code.co_filename) == path]
    with open(path, encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source)
    held = [s for s in ast.walk(tree) if isinstance(s, ast.stmt) and frames
            and s.lineno <= frames[-1][1] <= (s.end_lineno or s.lineno)]
    if not held:
        return row
    failed, frame = max(held, key=lambda s: (s.lineno, -(s.end_lineno or s.lineno))), frames[-1][0]
    known = {{**frame.f_globals, **frame.f_locals}}
    names = {{x.id for x in ast.walk(failed) if isinstance(x, ast.Name)}}
    # the statement itself, and the test's own functions it calls
    parts = [failed, *(s for s in ast.walk(tree) if isinstance(s, ast.FunctionDef) and s.name in names)]
    if not (any(is_nan(known.get(x)) for x in names)
            or any(s.lineno <= n <= (s.end_lineno or s.lineno) for n in OWN_NAN for s in parts)):
        return row
    n = OWN_NAN[0]
    text = (source.splitlines()[n - 1:n] or [""])[0].strip()[:200]
    return {{**row, "status": "error", "kind": "own_nan", "place": "test", "at": os.path.basename(path) + ":" + str(n), "line": text,
             "detail": "the test's own line gives a value that is not a number (NaN), and no assertion on such a value can pass: "
                       + text[:120] + " (" + row["detail"][:120] + ")"}}

def given_value(fn, *args, **kwargs):
    # What the study's code gives for a case it may rightly refuse: its value, or None when it refuses the case with an error
    # of its own (a `raise` in the study's code). Any other error is a crash, and stays one.
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        frames = traceback.extract_tb(e.__traceback__)
        last = os.path.abspath(frames[-1].filename) if frames else ""
        if not last.startswith(code_dir + os.sep):
            raise
        with open(last, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for n in ast.walk(tree):
            if isinstance(n, ast.Raise) and n.lineno <= frames[-1].lineno <= (n.end_lineno or n.lineno):
                # an error met while the refusal was being written (a missing name in its message) is not that refusal
                raised = None
                if isinstance(n.exc, ast.Call):
                    here = [f for f, _ in traceback.walk_tb(e.__traceback__)][-1]
                    try:
                        raised = eval(ast.unparse(n.exc.func), here.f_globals, here.f_locals)
                    except Exception:
                        raise e
                if not isinstance(raised, type) or isinstance(e, raised):
                    return None
        raise

HELD = {{}}

def IMPORTING(on):
    pass

def RUN(fn, path):
    fn()
{capture}
out = {{}}
for given in {paths!r}:
    path = os.path.abspath(given)
    results = []
    del OWN_NAN[:]
    try:
        spec = importlib.util.spec_from_file_location("finding_test_" + str(len(out)), path)
        mod = importlib.util.module_from_spec(spec)
        mod.given = given_value
        IMPORTING(True)
        try:
            spec.loader.exec_module(mod)
        finally:
            IMPORTING(False)
    except BaseException as e:
        results.append(judged("(import)", e, path))
    else:
        names = sorted(n for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n)))
        if not names:
            results.append({{"test": "(none)", "status": "error", "kind": "exception", "place": "test",
                             "detail": "the file defines no test_* function"}})
        loaded = len(OWN_NAN)  # a value made while the file loads stands for every test in it
        for n in names:
            del OWN_NAN[loaded:]
            try:
                RUN(getattr(mod, n), path)
            except BaseException as e:
                row = judged(n, e, path)
                if row.get("status") == "fail" and HELD.get(id(e)) is not None:
                    row["held"] = HELD[id(e)]
                results.append(not_a_number(row, path, e))
            else:
                results.append({{"test": n, "status": "pass", "detail": ""}})
    out[given] = results
print({mark!r} + json.dumps(out))
'''


#: What a script reads from the environment FI gives a run: the variable, the file it names (the paths the run itself uses,
#: relative to the quest folder) and what a stand-in holds until the run has written the real one (FI's file of declared
#: extremes is made from the plan, :func:`_extremes_stand_in`).
_RUN_FILES = (("FI_TRIALS", Path(_trials.RAW_DIRNAME) / _trials.SUMMARY_NAME, '{"cells": []}'),
              ("FI_OPTIMISATION", _optimise.LEDGER_PATH, ""),
              ("FI_BEST_DESIGN", _optimise.BEST_PATH, "{}"),
              ("FI_EXTREMES", Path(_trials.RAW_DIRNAME) / _extremes.FILE_NAME, '{"metrics": {}}'))
STAND_IN_DIR = TEST_DIR / "_env"


def _plan_of(root: Path, protocol: Any) -> dict[str, Any] | None:
    """The protocol a finding test's stand-ins follow: the one given (the draft, before the freeze), else the frozen one."""
    if isinstance(protocol, dict) and protocol:
        return protocol
    from . import frozen_protocol as _frozen

    frozen = _frozen.protocol_of(root)
    return frozen if isinstance(frozen, dict) and frozen else None


def _extremes_stand_in(root: Path, protocol: dict[str, Any] | None) -> str | None:
    """FI's file of the declared extremes as a test gets it before the run has written it: FI's values of the run's record
    when that record is there, else every result the plan declares with no value yet (what a run that recorded none would
    give), so FI's helper draws nothing instead of raising for a declared result. ``None`` when the plan declares none."""
    if not _extremes.declared(protocol):
        return None
    summary: Any = {"cells": []}
    record = root / _RUN_FILES[0][1]
    if record.is_file():
        try:
            summary = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = {"cells": []}
    try:
        return json.dumps(_extremes.document(summary, protocol), indent=1, allow_nan=False, default=str)
    except (TypeError, ValueError, KeyError, AttributeError):
        return json.dumps(_extremes.document({"cells": []}, protocol), indent=1, default=str)


#: The ``FI_*`` file variables the study's last analysis ran with, as FI set them (:func:`note_files_given`).
FILES_GIVEN = Path(".fi") / "analysis_files.json"


def _file_variables() -> tuple[str, ...]:
    from .optimum_check import CHECK_ENV

    return (*(var for var, _, _ in _RUN_FILES), CHECK_ENV, "FI_RAW_DIR")


def note_files_given(root: Path, env: dict[str, str]) -> None:
    """Keep which files the analysis about to run is given (``env``), for a script that later draws its figures again."""
    try:
        (root / FILES_GIVEN).parent.mkdir(parents=True, exist_ok=True)
        (root / FILES_GIVEN).write_text(json.dumps({v: env[v] for v in _file_variables() if env.get(v)}), encoding="utf-8")
    except OSError:
        (root / FILES_GIVEN).unlink(missing_ok=True)


def recorded_files(root: Path) -> dict[str, str]:
    """The ``FI_*`` file variables the study's own analysis ran with (each only while its file is there): a script that draws
    the figures again with the analysis's functions reads the same files, the record without the settings and values FI kept
    from the analysis included. A study run before FI kept them gets the files by their usual names."""
    from .optimum_check import CHECK_ENV, CHECK_PATH

    try:
        given = json.loads((root / FILES_GIVEN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        given = None
    if not isinstance(given, dict):
        given = {**{var: rel.as_posix() for var, rel, _ in _RUN_FILES}, CHECK_ENV: CHECK_PATH.as_posix(),
                 "FI_RAW_DIR": _trials.RAW_DIRNAME}
        whole = root / given["FI_TRIALS"]
        without = whole.with_name("trials.analysis.json")
        if whole.is_file() and without.is_file() and without.stat().st_mtime >= whole.stat().st_mtime:
            given["FI_TRIALS"] = without.relative_to(root).as_posix()
    env = {v: str(given[v]) for v in _file_variables() if given.get(v) and (root / str(given[v])).exists()}
    if Path(env.get("FI_TRIALS", "")).name == "trials.analysis.json":
        env.pop("FI_RAW_DIR", None)  # the folder holds the whole record too, which the analysis was not given
    return env


def run_environment(root: Path, raw_dir: str = _trials.RAW_DIRNAME, *, stand_ins: bool = True,
                    protocol: dict[str, Any] | None = None) -> dict[str, str]:
    """The ``FI_*`` variables a finding test runs with, the ones the real run gives the code: the real file when the run
    has written it. Without it, a stand-in under ``.fi/finding_tests/_env/`` (never under ``raw/`` or ``results/``, never over
    a real file) when ``stand_ins`` is true, so a module that reads one while it is imported does not fail on a variable that
    is not set; a test run after the real run (``stand_ins=False``) gets only real files, and a missing one makes it error.
    FI's file of declared extremes follows ``protocol`` (else the frozen one, :func:`_plan_of`; :func:`_extremes_stand_in`),
    rewritten on every call so it never lags the record or the plan. Nothing is written into ``code/`` (FI's helper that
    reads the file is put there with the study's files, :func:`core.code_project.refresh`, and before every analysis FI
    runs, :func:`core.extremes.provide`; for a study that has neither yet, a copy beside the stand-ins is found after
    ``code/``, :data:`HARNESS`). FI's own helper is not a script of the study's."""
    env: dict[str, str] = {}
    try:  # the helper of an earlier call: this one writes it again when its plan and code call for it
        (root / STAND_IN_DIR / _extremes.HELPER_FILE).unlink(missing_ok=True)
    except OSError:
        pass
    if not all(runs_nothing_on_import(f) or _is_fis_helper(f) for f in sorted((root / "code").glob("*.py"))):
        # importing such a script would run the analysis again in the quest folder (and could rewrite its results):
        # it gets no FI_* variables, as before, so the import stops at the first one it reads
        return env
    plan = _plan_of(root, protocol)
    if stand_ins:
        try:
            _extremes.ensure_helper(root / STAND_IN_DIR, plan)
        except OSError:
            pass  # the test then runs without it, as before
    for var, rel, content in _RUN_FILES:
        if (root / rel).is_file():
            env[var] = rel.as_posix()
            continue
        stand = STAND_IN_DIR / rel.name
        try:
            if stand_ins:
                (root / stand).parent.mkdir(parents=True, exist_ok=True)
                if var == _extremes.ENV:  # follows the plan and the record: written again on every call
                    (root / stand).write_text(_extremes_stand_in(root, plan) or content, encoding="utf-8")
                elif not (root / stand).is_file():
                    (root / stand).write_text(content, encoding="utf-8")
                env[var] = stand.as_posix()
        except OSError:
            pass  # the test then runs as it did before: an import that needs the variable shows as an error
    if (root / raw_dir).is_dir():
        env["FI_RAW_DIR"] = raw_dir
    elif stand_ins:
        try:
            (root / STAND_IN_DIR / "raw").mkdir(parents=True, exist_ok=True)
            env["FI_RAW_DIR"] = (STAND_IN_DIR / "raw").as_posix()
        except OSError:
            pass
    return env


def _is_fis_helper(path: Path) -> bool:
    """Whether ``path`` is FI's helper for declared extremes (:data:`core.extremes.HELPER_FILE`) as FI writes it."""
    if path.name != _extremes.HELPER_FILE:
        return False
    from . import code_project as _project

    try:
        return (_extremes.is_helper(path.read_text(encoding="utf-8"))
                or _project.written_by_fi(path.parent.parent, path.name))  # an earlier version of FI wrote it
    except (OSError, UnicodeDecodeError):
        return False


def runs_nothing_on_import(path: Path) -> bool:
    """Whether importing the script runs nothing: at its top level only imports, definitions, assignments that call
    nothing, a docstring and an ``if __name__ == "__main__":`` block. A file that cannot be read or parsed does not."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return False
    from .code_layout import _is_main_guard

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if _is_main_guard(stmt) and not stmt.orelse:
            continue
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and not any(isinstance(n, ast.Call) for n in ast.walk(stmt)):
            continue
        return False
    return True


#: Added to :data:`HARNESS` when FI also records what a failing test was given (``harness_source(..., capture=True)``): every
#: value a function of the study's code returned to the test, and the records the test held when its assertion failed, as
#: the names they hold (keys of a mapping, columns of a table, fields of a structured array, and those of the records inside
#: them). Only built-in containers and NumPy arrays of exactly their type (compared by identity) are read, never by
#: calling a method of the value or reading an attribute of its class: any other object is not a record of names. ``record`` says whether a returned
#: value is a record of names at all (a bare number, a list or a plain array is not), and ``complete`` whether FI listed
#: everything: a value it cannot list, too many values or names, or nesting too deep make it false (``returned_complete``:
#: the same for the values the study returned alone, whatever the test's own locals hold; a dict subclass, such as FI's
#: trial record, is a record, a NumPy number is a bare number, and a return past the 200th that is a record of names already
#: listed keeps it true). ``calls`` / ``inits``: how many calls into the study's code returned to the test, and how many of
#: them were a constructor (not listed in ``returned``); ``call_lines``: the test's lines that made them.
#: ``failures``: per failing test function, the line its assertion failed on and the names of that frame that held nothing
#: (``None`` or an empty container) at that moment.
CAPTURE = '''
import collections as _coll, types as _types, abc as _abcmeta, threading, re as _re
try:  # FI's own import, made before any test runs: a NumPy array is read only when it is exactly this type
    import numpy as _np
    _NDARRAY = _np.ndarray
    _NPSCALAR = _np.generic
except Exception:
    _NDARRAY = None
    _NPSCALAR = None

# Only inert values of known types are read, by their type's own built-in methods (dict.items(value), never value.items()).
# A type is compared by identity only (`t is dict`): `t in (...)` could run a metaclass's __eq__, and reading an attribute of
# the class could run its __getattribute__. The recording runs inside the test, so it never calls a method, a property or a
# hook of the study's (or the test's) own objects or classes, which could change what the test then checks. Anything else
# (a pandas table too) is not a record of names.
_PLAIN = (type(None), bool, int, float, complex, str, bytes)
_KEYS = (str, int, float, bool)
_MAPS = (dict, _coll.OrderedDict, _coll.defaultdict)
_SEQS = (list, tuple, set, frozenset)
_SKIP = (_types.FunctionType, _types.BuiltinFunctionType, _types.MethodType, _types.ModuleType, type, _abcmeta.ABCMeta)

def _one_of(t, types):
    for x in types:
        if t is x:
            return True
    return False

def _is_dict(t):
    # a dict or a subclass of it (FI's own trial record is one): by identity in the type's own method resolution order,
    # never by isinstance, which can read __class__ of a foreign object, and never by ==, which can run a metaclass hook
    for base in type.__getattribute__(t, "__mro__"):
        if base is dict:
            return True
    return False

def _is_npscalar(t):
    # a NumPy number (np.float64, np.int64, np.bool_): an inert value, like a bare number
    if _NPSCALAR is None:
        return False
    for base in type.__getattribute__(t, "__mro__"):
        if base is _NPSCALAR:
            return True
    return False

def _skipped(value):
    t = type(value)
    return _one_of(t, _PLAIN) or _one_of(t, _SKIP) or _is_npscalar(t)

def _key(k, out, state):
    if _one_of(type(k), _KEYS):
        out.add(str(k))
    else:
        state["complete"] = False

def _array_names(value):
    names = value.dtype.names
    if type(names) is tuple and all(type(n) is str for n in names):
        return names
    return ()

def _names(value, out, state, depth=0):
    if state["seen"] > 20000 or depth > 5:
        state["complete"] = False
        return
    state["seen"] += 1
    t = type(value)
    if _skipped(value):
        return
    if _one_of(t, _MAPS) or _is_dict(t):
        pairs = list(dict.items(value))
        for k, v in pairs[:2000]:
            _key(k, out, state)
            _names(v, out, state, depth + 1)
        if len(pairs) > 2000:
            state["complete"] = False
        return
    if t is _types.SimpleNamespace:
        for k, v in list(dict.items(vars(value)))[:2000]:
            _key(k, out, state)
            _names(v, out, state, depth + 1)
        return
    if _one_of(t, _SEQS):
        items = list(value)
        for v in items[:1000]:
            _names(v, out, state, depth + 1)
        if len(items) > 1000:
            state["complete"] = False
        return
    if _NDARRAY is not None and t is _NDARRAY:
        names = _array_names(value)
        if names:
            out.update(names)
        elif value.dtype.kind == "O":
            for v in list(value.ravel()[:1000]):
                _names(v, out, state, depth + 1)
        return
    state["complete"] = False

def _is_record(value):
    t = type(value)
    if _one_of(t, _MAPS) or _is_dict(t) or t is _types.SimpleNamespace:
        return True
    return _NDARRAY is not None and t is _NDARRAY and bool(_array_names(value))

def _empty(value):
    t = type(value)
    if value is None:
        return True
    if _one_of(t, _MAPS) or _is_dict(t):
        return dict.__len__(value) == 0
    return _one_of(t, _SEQS) and len(value) == 0

STUDY = {"funcs": 0, "unclear": False, "on": False}
_IN_STUDY = {}
_ROOT = os.path.dirname(os.path.abspath(code_dir))
_RESULT_DIRS = ("results", "raw", "data", "output", "outputs")
_RESULT_EXT = (".json", ".csv", ".npy", ".npz", ".pkl", ".pickle", ".txt", ".parquet", ".h5", ".hdf5", ".dat")
_CHILD = ("subprocess.Popen", "_posixsubprocess.fork_exec", "os.system", "os.posix_spawn", "os.spawn", "os.exec", "_winapi.CreateProcess")
_FORKS = ("os.fork", "os.forkpty")
_PYTHON = _re.compile("^(python|pythonw|py|pypy)[0-9.]*([.]exe)?$", _re.I)

def _words(x, out, depth=0):
    # the strings of an argument (a program, a command line or an argument list), split into words
    if depth > 4:
        return
    if type(x) is bytes:
        x = os.fsdecode(x)
    if type(x) is str:
        out.append(x)
        out.extend(w.strip(chr(34) + chr(39)) for w in x.split())
    elif isinstance(x, (list, tuple)):
        for y in x:
            _words(y, out, depth + 1)
    elif hasattr(x, "__fspath__"):
        _words(os.fspath(x), out, depth + 1)

def _runs_python(args):
    # a child process counts only when its program or an argument names a Python interpreter (or this one)
    out = []
    for a in args:
        _words(a, out)
    for w in out:
        if w == sys.executable or _PYTHON.match(os.path.basename(w.replace(chr(92), "/"))):
            return True
    return any(sys.executable in w for w in out)

def _audit(event, args):
    # a hook cannot be removed, so it acts only while the test file is imported or a test runs. What it flags is something
    # the recording cannot watch: a child process, or a stored result file read from the quest folder.
    if not STUDY["on"]:
        return
    try:
        if event in _FORKS:
            STUDY["unclear"] = True
        elif event in _CHILD or event.startswith("os.exec") or event.startswith("os.spawn"):
            if _runs_python(args):
                STUDY["unclear"] = True
        elif event == "open" and args:
            path, mode = args[0], (args[1] if len(args) > 1 else None)
            if type(path) is bytes:
                path = os.fsdecode(path)
            if type(path) is not str:
                return
            if type(mode) is str and any(c in mode for c in "wax+"):
                return
            try:
                rel = os.path.relpath(os.path.abspath(path), _ROOT)
            except ValueError:
                return  # another drive, or a device such as nul: not under the quest folder
            if rel.startswith(".."):
                return
            parts = rel.replace(os.sep, "/").split("/")
            if parts[0] in (".venv", ".fi", "code", "paper", "figures") or "__pycache__" in parts or "site-packages" in parts:
                return
            if rel.lower().endswith(_RESULT_EXT) or parts[0] in _RESULT_DIRS:
                if not rel.lower().endswith((".py", ".pyc", ".pyd", ".so", ".dll")):
                    STUDY["unclear"] = True
    except Exception:
        STUDY["unclear"] = True

sys.addaudithook(_audit)

def _in_study(filename):
    # whether a code object's file is under the quest's code/ (cached by file name)
    hit = _IN_STUDY.get(filename)
    if hit is None:
        try:
            hit = os.path.abspath(filename).startswith(code_dir + os.sep)
        except Exception:
            hit = True
        _IN_STUDY[filename] = hit
    return hit

def _count_call(frame):
    # a function of the study's code (a def, a lambda or a comprehension; not a module or class body) started: study code ran
    code = frame.f_code
    if code.co_flags & 1 and _in_study(code.co_filename):
        STUDY["funcs"] += 1

def _import_watch(frame, event, arg):
    if event == "call":
        _count_call(frame)

def IMPORTING(on):
    # study code that runs while the test file is imported (a module that calls functions as it loads) counts too
    STUDY["on"] = bool(on)
    sys.setprofile(_import_watch if on else None)
    threading.setprofile(_import_watch if on else None)

def _defs_only(path):
    import ast as _ast
    try:
        with open(path, encoding="utf-8") as fh:
            tree = _ast.parse(fh.read())
    except Exception:
        return False
    for stmt in tree.body:
        if isinstance(stmt, (_ast.Import, _ast.ImportFrom, _ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
            continue
        if isinstance(stmt, _ast.Expr) and isinstance(stmt.value, _ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if (isinstance(stmt, _ast.If) and not stmt.orelse and isinstance(stmt.test, _ast.Compare)
                and isinstance(stmt.test.left, _ast.Name) and stmt.test.left.id == "__name__"):
            continue
        return False
    return True

def _compiled_origin(v):
    # a builtin or compiled function, or a class from a compiled module (not the interpreter's own builtins)
    t = type(v)
    if t is _types.BuiltinFunctionType:
        name = getattr(v, "__module__", None)
    elif t is type or _is_type_instance(t):
        name = type.__getattribute__(v, "__dict__").get("__module__")
        if type(name) is not str:
            return False
        mod = sys.modules.get(name)
        f = dict.get(mod.__dict__, "__file__") if type(mod) is _types.ModuleType else None
        return type(f) is str and f.lower().endswith((".pyd", ".so"))
    else:
        return False
    if type(name) is not str or name == "builtins":
        return False
    return True

def _is_type_instance(t):
    for base in type.__getattribute__(t, "__mro__"):
        if base is type:
            return True
    return False

def _reexports_compiled(m):
    # code/study.py that is only `from native_backend import trial`: the study's work runs in compiled code the profiler cannot see
    for v in list(dict.values(m.__dict__)):
        if _compiled_origin(v):
            return True
    return False

def _compiled_calls(m):
    # a function Numba compiled holds one compiled version per kind of argument it was called with (none before its first
    # call), and starts no Python frame when it is called, so the profiler cannot see it: a version there means it ran.
    # Looked for in the module and its classes, whoever defined it, but not among the names imported from Numba itself.
    found = list(dict.values(m.__dict__))
    for c in list(found):
        if _is_type_instance(type(c)) and getattr(c, "__module__", None) == m.__name__:
            found += [getattr(v, "__func__", v) for v in list(type.__getattribute__(c, "__dict__").values())]
    for v in found:
        name = getattr(type(v), "__module__", None)
        if type(name) is str and name.split(".")[0] == "numba" and not str(getattr(v, "__module__", "")).startswith("numba"):
            made = getattr(v, "overloads", None)
            if made is None or len(made) > 0:
                return True  # called, or compiled in a way that does not say (a given signature, a ufunc, a class)
    return False

def _study_ran():
    # False only when no function of the study's code started and every study module that was loaded holds nothing but
    # imports and definitions; anything unclear is True (the finding then stays shown)
    try:
        if STUDY["funcs"] > 0 or STUDY["unclear"]:
            return True
        for m in list(sys.modules.values()):
            if type(m) is not _types.ModuleType:
                continue
            f = dict.get(m.__dict__, "__file__")
            if type(f) is str and _in_study(f):
                if not _defs_only(f) or _reexports_compiled(m) or _compiled_calls(m):
                    return True
        return False
    except Exception:
        return True

def RUN(fn, path):
    # ``state`` is what FI listed of the values the study returned; ``held_state`` what it listed of the test's own locals
    # (a generator the test holds there must not decide whether the study's values were listed completely)
    returned, state = [], {"seen": 0, "complete": True}
    seen_names, call_lines, counts = set(), set(), {"calls": 0, "inits": 0, "indirect": 0}
    test_file = os.path.abspath(path)
    inside = code_dir + os.sep

    def watch(frame, event, arg):
        if event == "call":
            _count_call(frame)
            code, back = frame.f_code, frame.f_back
            if code.co_flags & 1 and _in_study(code.co_filename) and (
                    back is None or not (os.path.abspath(back.f_code.co_filename) == test_file or _in_study(back.f_code.co_filename))):
                counts["indirect"] += 1  # study code called by something that is neither the test nor the study (a wrapper)
            return
        if event != "return" or frame.f_back is None:
            return
        if os.path.abspath(frame.f_back.f_code.co_filename) != test_file:
            return
        if not os.path.abspath(frame.f_code.co_filename).startswith(inside):
            return
        counts["calls"] += 1
        call_lines.add(frame.f_back.f_lineno)
        if frame.f_code.co_name == "__init__" and arg is None:
            counts["inits"] += 1
            return
        names = set()
        if len(returned) >= 200:
            # past the 200 listed returns: one that is a record holding only names already listed changes nothing; any
            # other value makes the listing incomplete
            extra = {"seen": 0, "complete": True}
            _names(arg, names, extra)
            if not (extra["complete"] and _is_record(arg) and names <= seen_names):
                state["complete"] = False
            return
        _names(arg, names, state)
        seen_names.update(names)
        returned.append({"function": frame.f_code.co_name, "record": _is_record(arg), "names": sorted(names),
                         "line": frame.f_back.f_lineno})

    sys.setprofile(watch)
    threading.setprofile(watch)
    STUDY["on"] = True
    try:
        fn()
    except AssertionError as e:
        if sys.getprofile() is not watch:
            STUDY["unclear"] = True
        sys.setprofile(None)
        threading.setprofile(None)
        held, held_state = set(), {"seen": 0, "complete": True}
        for r in returned:
            held.update(r["names"])
        tb, line, empty = e.__traceback__, 0, []
        while tb is not None:
            frame = tb.tb_frame
            if os.path.abspath(frame.f_code.co_filename) == test_file:
                local = dict(frame.f_locals)
                for v in list(local.values()):
                    _names(v, held, held_state)
                # the frame the assertion failed in (the innermost of the test file): its line, and its names that hold
                # nothing (None or an empty container)
                line = tb.tb_lineno
                empty = sorted(k for k, v in local.items() if _empty(v))
            tb = tb.tb_next
        if len(held) > 5000 or len(seen_names) > 5000:
            state["complete"] = False
        HELD[id(e)] = {"returned": returned, "names": sorted(held)[:5000],
                       "complete": state["complete"] and held_state["complete"], "returned_complete": state["complete"],
                       "study_ran": _study_ran(), "calls": counts["calls"], "inits": counts["inits"], "indirect": counts["indirect"], "call_lines": sorted(call_lines)[:500],
                       "failures": [{"line": line, "empty": empty}]}
        raise
    finally:
        STUDY["on"] = False
        sys.setprofile(None)
        threading.setprofile(None)
'''


def harness_source(code_dir: str, paths: list[str], capture: bool = False) -> str:
    """The harness that runs ``paths`` with ``code_dir`` on the path. ``capture``: also record, for a test that fails by its
    assertion, what the study's code gave it (:data:`CAPTURE`, in ``TestRun.held``)."""
    return HARNESS.format(code=str(code_dir), paths=[str(p) for p in paths], mark=MARK, helpers=STAND_IN_DIR.as_posix(),
                          capture=CAPTURE if capture else "")


@dataclass
class TestRun:
    """What running one test file gave: ``pass`` (every test passed), ``fail`` (a test's own check of values failed by an
    assertion, nothing else went wrong) or ``error`` (it could not be run: it did not import, raised something else, turned
    an exception into an assertion, or printed nothing). ``kind`` is the harness's (``assertion``, ``exception``,
    ``wrapped``, ``program_assert``), ``place`` where it was raised (``program``: the quest's code; ``test``: the test file),
    ``at`` its ``file:line`` and ``line`` that line's text (for a failure: the assertion that failed)."""

    status: str
    detail: str = ""
    kind: str = ""
    place: str = ""
    at: str = ""
    line: str = ""
    #: For a failure run with ``capture``: what the study's code returned to the test and the names of the records it held
    #: when its assertion failed (:data:`CAPTURE`); ``None`` otherwise.
    held: dict[str, Any] | None = None


def parse_runs(stdout: str, paths: list[str]) -> dict[str, TestRun]:
    """``{path: TestRun}`` from the harness's output; every path asked for is there, an error when nothing was read."""
    data: dict[str, Any] = {}
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(MARK):
            try:
                loaded = json.loads(line[len(MARK):])
            except ValueError:
                break
            data = loaded if isinstance(loaded, dict) else {}
            break
    out: dict[str, TestRun] = {}
    for path in paths:
        rows = data.get(str(path))
        if not isinstance(rows, list) or not rows:
            out[path] = TestRun("error", "the test could not be run here")
            continue
        errors = [r for r in rows if isinstance(r, dict) and r.get("status") == "error"]
        fails = [r for r in rows if isinstance(r, dict) and r.get("status") == "fail"]
        # Each test function is judged on its own: one that fails by its own assertion shows the fault, whatever another
        # test function of the file did (an error in one shows nothing, and hides nothing).
        first = fails[0] if fails else errors[0] if errors else None
        if first is None:
            out[path] = TestRun("pass")
            continue
        at = str(first.get("at") or "")
        detail = (f"{first.get('test')}: {first.get('detail') or 'the assertion failed'}"
                  + (f" (at {at})" if at and not fails else ""))
        held = _held_of(fails)
        out[path] = TestRun("fail" if fails else "error", detail, str(first.get("kind") or ""),
                            str(first.get("place") or ""), at, str(first.get("line") or ""), held)
    return out


def _held_of(fails: list[dict[str, Any]]) -> dict[str, Any] | None:
    """What every failing test function of a file was given (:data:`CAPTURE`), together: ``None`` unless each one has it."""
    helds = [r.get("held") for r in fails]
    if not helds or not all(isinstance(h, dict) for h in helds):
        return None
    return {"returned": [x for h in helds for x in (h.get("returned") or [])],
            "names": sorted({str(n) for h in helds for n in (h.get("names") or [])}),
            "complete": all(h.get("complete") is True for h in helds),
            "returned_complete": all(h.get("returned_complete") is True for h in helds),
            "study_ran": any(h["study_ran"] for h in helds) if all(isinstance(h.get("study_ran"), bool) for h in helds) else None,
            "calls": sum(int(h.get("calls") or 0) for h in helds), "inits": sum(int(h.get("inits") or 0) for h in helds), "indirect": sum(int(h.get("indirect") or 0) for h in helds),
            "call_lines": sorted({int(n) for h in helds for n in (h.get("call_lines") or []) if isinstance(n, int)}),
            "failures": [x for h in helds for x in (h.get("failures") or [])]}


def regressions(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """The checks that passed before and do not now."""
    return sorted(k for k, v in before.items() if v == "pass" and after.get(k) != "pass")


def worse_static(before: dict[str, int], after: dict[str, int]) -> list[str]:
    """The static checks that have more faults than before."""
    return sorted(k for k, n in after.items() if n > before.get(k, 0))


# --- what the code model returns -----------------------------------------------------------------------------------------


def reply_test(reply: str) -> str:
    """The test file in a reply: the first fenced block that parses and defines a ``test_*`` function, else ``""``."""
    blocks = [m.group(1) for m in _FENCE.finditer(reply or "")] or [reply or ""]
    for text in blocks:
        text = text.strip("\n") + "\n"
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        if any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in tree.body):
            return text
    return ""


def swallowed_call(text: str) -> str:
    """Why a test is no proof, read from its text before it runs (``""`` when it may be): it calls code inside a ``try``
    whose ``except`` swallows the error (the handler ends without raising). A crash caught there leaves a value behind that
    a later assertion then fails on, and the assertion's own traceback no longer holds the crash: it would pass for a shown
    fault. A handler that raises or asserts again is kept (the harness reads the exception it caught), and so is a guarded
    import."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return ""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try) or not node.handlers:
            continue
        if all(isinstance(b, (ast.Import, ast.ImportFrom)) for b in node.body):
            continue
        if not any(isinstance(n, ast.Call) for b in node.body for n in ast.walk(b)):
            continue
        if any(not h.body or not isinstance(h.body[-1], (ast.Raise, ast.Assert)) for h in node.handlers):
            return (f"the test calls the code inside try/except and goes on after an error (line {node.lineno}): a crash "
                    "caught there turns into a failed assertion and shows nothing about the values; call the code "
                    "directly (or raise again in the except) and assert on the values it returns")
    return ""


#: What :func:`failure_from_study` says: the test failed before any call into the study returned and reads nothing of it
#: (``NO_STUDY_CALL``), or it looks for an output name that no record the study returned holds (``NAME_NOT_GIVEN``).
NO_STUDY_CALL = "no_study_call"
NAME_NOT_GIVEN = "name_not_given"
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class StudyFailure:
    """What :func:`failure_from_study` found: ``kind`` is ``""`` (the failure may come from a value the study returned),
    :data:`NO_STUDY_CALL` or :data:`NAME_NOT_GIVEN`; ``names``: for the latter, the names the test looks for and the study
    never returned; ``why``: one plain sentence."""

    kind: str = ""
    names: list[str] = field(default_factory=list)
    why: str = ""

    def __bool__(self) -> bool:
        return bool(self.kind)


def study_modules(code: Path) -> set[str]:
    """The names a test imports the study's code by: its scripts by file name and its packages by folder name."""
    names: set[str] = set()
    try:
        for p in code.iterdir():
            if p.suffix == ".py":
                names.add(p.stem)
            elif p.is_dir() and not p.name.startswith((".", "__")):
                names.add(p.name)
    except OSError:
        pass
    return names


def _in_span(node: ast.AST, lines: set[int]) -> bool:
    a, b = getattr(node, "lineno", 0), getattr(node, "end_lineno", 0)
    return any(a <= n <= b for n in lines)


def _name_ids(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _string_probes(node: ast.AST) -> set[str]:
    return {c.value for c in ast.walk(node)
            if isinstance(c, ast.Constant) and isinstance(c.value, str) and _NAME.match(c.value) and len(c.value) >= 3}


def _assertion_reads_study(tree: ast.Module, modules: set[str], call_lines: set[int]) -> dict[int, bool]:
    """For each ``assert`` statement of the test (by its first line): whether what it tests comes from the study, by data
    flow in the test's own text: it reads an attribute of a study module or a name imported from one, or a value (a name,
    a call of a function of the test that reaches one) worked out from such, or from a call that returned a value to the
    test on one of ``call_lines``."""
    aliases: set[str] = set()
    from_names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            aliases.update((a.asname or a.name.split(".")[0]) for a in n.names if a.name.split(".")[0] in modules)
        elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in modules:
            for a in n.names:
                from_names.add(a.asname or a.name)
                aliases.add(a.asname or a.name)  # ``from pkg import submodule`` binds a module
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    tainted: set[str] = set()
    touch: set[str] = set()

    def reads_study(expr: ast.AST) -> bool:
        for n in ast.walk(expr):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in aliases:
                return True
            if isinstance(n, ast.Name) and n.id in from_names:
                return True
        return False

    def from_study(expr: ast.AST | None) -> bool:
        if expr is None:
            return False
        if reads_study(expr):
            return True
        if any(isinstance(c, ast.Call) for c in ast.walk(expr)) and _in_span(expr, call_lines):
            return True
        if _name_ids(expr) & tainted:
            return True
        return any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in touch for c in ast.walk(expr))

    def base(t: ast.AST) -> str | None:
        while isinstance(t, (ast.Subscript, ast.Attribute, ast.Starred)):
            t = t.value
        return t.id if isinstance(t, ast.Name) else None

    for _ in range(6):
        before = (len(tainted), len(touch))
        for name, f in funcs.items():
            if _in_span(f, call_lines) or reads_study(f):
                touch.add(name)
        for n in ast.walk(tree):
            targets: list[ast.AST] = []
            value: ast.AST | None = None
            if isinstance(n, ast.Assign):
                targets, value = list(n.targets), n.value
            elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
                targets, value = [n.target], n.value
            elif isinstance(n, (ast.For, ast.comprehension)):
                targets, value = [n.target], n.iter
            elif isinstance(n, ast.NamedExpr):
                targets, value = [n.target], n.value
            elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                targets, value = [n.optional_vars], n.context_expr
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute):
                if any(from_study(a) for a in n.value.args) and base(n.value.func.value):
                    tainted.add(str(base(n.value.func.value)))
            if value is not None and from_study(value):
                for t in targets:
                    tainted.update(x.id for x in ast.walk(t) if isinstance(x, ast.Name))
                    if base(t):
                        tainted.add(str(base(t)))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in funcs:
                if any(from_study(a) for a in [*n.args, *[k.value for k in n.keywords]]):
                    args = funcs[n.func.id].args
                    tainted.update(p.arg for p in [*args.posonlyargs, *args.args, *args.kwonlyargs])
        if (len(tainted), len(touch)) == before:
            break
    return {n.lineno: from_study(n.test) for n in ast.walk(tree) if isinstance(n, ast.Assert)}


def _failing_assert(tree: ast.Module, line: int) -> ast.Assert | None:
    found = [n for n in ast.walk(tree) if isinstance(n, ast.Assert) and n.lineno <= line <= (n.end_lineno or n.lineno)]
    return min(found, key=lambda n: (n.end_lineno or n.lineno) - n.lineno) if found else None


def _absent_probes(tree: ast.Module, node: ast.Assert, line: int, empty: set[str], have: set[str]) -> list[str]:
    """The names the failing assertion looks for (a string in it, in the statements that define the names it reads, or one a
    caller passes for a parameter of the function it sits in) that no name in ``have`` holds, when the assertion is a
    membership test, a ``.get`` lookup or a check on a value that held nothing; else ``[]``."""
    want = _name_ids(node.test) | empty
    scope = [node.test]
    for n in ast.walk(tree):
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(isinstance(x, ast.Name) and x.id in want for t in targets for x in ast.walk(t)):
                scope.append(n.value)
    probes: set[str] = set()
    for part in scope:
        probes |= _string_probes(part)
    chain = set(want)
    for part in scope:
        chain |= _name_ids(part)
    host: ast.AST | None = None
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.lineno <= line <= (fn.end_lineno or fn.lineno):
            if host is None or fn.lineno >= host.lineno:  # type: ignore[attr-defined]
                host = fn
    if isinstance(host, (ast.FunctionDef, ast.AsyncFunctionDef)):
        params = [p.arg for p in [*host.args.posonlyargs, *host.args.args]]
        for c in ast.walk(tree):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == host.name:
                passed = {params[i]: x for i, x in enumerate(c.args) if i < len(params)}
                passed.update({k.arg: k.value for k in c.keywords if k.arg})
                for pname, x in passed.items():
                    if pname in chain:
                        probes |= _string_probes(x)
    missing = sorted(p for p in probes if not any(p in h for h in have))
    looks = (bool(_name_ids(node.test) & empty)
             or any(isinstance(c, ast.Compare) and any(isinstance(o, (ast.In, ast.NotIn)) for o in c.ops)
                    for c in ast.walk(node.test))
             or any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "get"
                    for c in ast.walk(node.test)))
    return missing if looks else []


def returned_only(held: Any) -> Any:
    """``held`` with the names and the completeness of what the study returned alone: the test's own locals (its input, a
    name it guessed) are no part of what the study gave, so they are not compared with. A record that does not say it is
    returned as it is."""
    if not isinstance(held, dict) or not isinstance(held.get("returned_complete"), bool):
        return held
    names = sorted({str(n) for r in held.get("returned") or [] if isinstance(r, dict) for n in r.get("names") or []})
    return {**held, "names": names[:5000], "complete": held["returned_complete"]}


def failure_from_study(src: str, held: Any, modules: Iterable[str]) -> StudyFailure:
    """Whether a finding test's failing assertion comes from a value the study returned, read from the test's text and from
    what FI recorded when it ran it (``held``: :data:`CAPTURE`; ``modules``: :func:`study_modules`). A failure that does
    not is no proof of a fault in the study:

    * ``NO_STUDY_CALL``: no code of the study ran before the assertion failed. FI saw it while the test ran (the
      capture, :data:`CAPTURE`): no function under ``code/`` started anywhere in the call tree (through the test's own
      helpers, a wrapper module or a fixture too, in any thread), at import time or later, and every study module the test
      loaded holds only imports and definitions. The test's own input or a literal failed. Anything unclear (no record of
      it, a module whose top level does more than define, a child process, a stored result file read from the quest
      folder, a compiled function the study re-exports, one of its own that Numba compiled and that was called, a
      replaced profiler) is ``StudyFailure()``.
    * ``NAME_NOT_GIVEN``: the assertion depends on the study (read from the test's text), FI listed everything the study returned (every value a record
      of names), the assertion is a membership test, a ``.get`` lookup or a check on a value that held nothing, and a name
      it looks for is held by no name the study returned. Only the names the study returned are compared, never the test's
      own locals. The test reads an output the study does not give, which is a part of the plan not done, not a wrong value.

    Anything that cannot be read (no record, a test that does not parse, a failing line that is not an assertion, a record
    FI did not list in full) is ``StudyFailure()``: the failure counts as before."""
    try:
        if not isinstance(held, dict) or not isinstance(held.get("calls"), int):
            return StudyFailure()
        failures = [f for f in held.get("failures") or [] if isinstance(f, dict) and isinstance(f.get("line"), int)]
        if not failures:
            return StudyFailure()
        tree = ast.parse(src)
        mods = set(modules)
        lines = {int(n) for n in held.get("call_lines") or [] if isinstance(n, int)}
        nodes = [_failing_assert(tree, int(f["line"])) for f in failures]
        if any(n is None for n in nodes):
            return StudyFailure()
        asserts: list[ast.Assert] = [n for n in nodes if n is not None]
        if held.get("study_ran") is False:
            return StudyFailure(NO_STUDY_CALL, [], "no code of the study ran before its assertion failed: the test's own "
                                                   "input failed")
        reads = _assertion_reads_study(tree, mods, lines)
        returned = [r for r in held.get("returned") or [] if isinstance(r, dict)]
        if (held.get("returned_complete") is not True or held.get("inits") != 0 or held.get("indirect") != 0 or not returned
                or not all(r.get("record") is True for r in returned)):
            return StudyFailure()
        have = {str(n) for r in returned for n in r.get("names") or []}
        missing: set[str] = set()
        for f, node in zip(failures, asserts):
            if not reads.get(node.lineno):
                return StudyFailure()
            found = _absent_probes(tree, node, int(f["line"]), {str(x) for x in f.get("empty") or []}, have)
            if not found:
                return StudyFailure()
            missing.update(found)
        names = sorted(missing)
        return StudyFailure(NAME_NOT_GIVEN, names, "its test looks for " + ", ".join(names[:4])
                            + ", which nothing the study returned holds: an output the study does not give")
    except Exception:  # noqa: BLE001 - what cannot be read is judged as before
        return StudyFailure()


def _top_functions(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


REACH_CHARS = 20000  # the most source text of reached functions a repair request shows, and so may change

_OUTPUT_METHODS = {"append", "extend", "update", "write", "writelines", "dump", "add", "setdefault", "insert"}


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _shallow(nodes: list[ast.AST]):
    """Every node of ``nodes`` and below, not entering the body of a nested function, class or lambda (the nested scope
    itself is yielded)."""
    stack = list(reversed(nodes))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, _SCOPES):
            stack.extend(reversed(list(ast.iter_child_nodes(n))))


def _params(node: ast.AST) -> set[str]:
    args = getattr(node, "args", None)
    if not isinstance(args, ast.arguments):
        return set()
    names = [a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]]
    names += [a.arg for a in (args.vararg, args.kwarg) if a is not None]
    return set(names)


def _walk_scope(nodes: list[ast.AST]):
    """Like ``_shallow`` and also not entering a comprehension (its own scope, as in Python 3)."""
    stack = list(reversed(nodes))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, (*_SCOPES, *_COMPS)):
            stack.extend(reversed(list(ast.iter_child_nodes(n))))


def _scope_names(body: list[ast.AST], params: set[str]) -> set[str]:
    """The names one scope binds itself (parameters, assignments, nested defs and classes, imports, loop and ``with`` names)."""
    out = set(params)
    for n in _walk_scope(body):
        if isinstance(n, ast.MatchAs) and n.name:
            out.add(n.name)
        elif isinstance(n, ast.MatchStar) and n.name:
            out.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            out.add(n.rest)
        elif isinstance(n, _SCOPES):
            if not isinstance(n, ast.Lambda):
                out.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out.update((a.asname or a.name.split(".")[0]) for a in n.names)
    return out


def _resolved_calls(fn: ast.AST, top: set[str]) -> dict[int, str]:
    """``{id(call): name}`` for the calls inside ``fn`` that go to a top-level function of the module: a name that a scope
    between the call and the module binds (a parameter, a local, a nested def) is that scope's own, not the module's."""
    out: dict[int, str] = {}

    def scope(body: list[ast.AST], params: set[str], shadow: set[str]) -> None:
        shadow = shadow | _scope_names(body, params)
        for n in _walk_scope(body):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in top and n.func.id not in shadow:
                out[id(n)] = n.func.id
            if isinstance(n, _SCOPES):
                scope([n.body] if isinstance(n, ast.Lambda) else list(n.body), _params(n), shadow)
            elif isinstance(n, _COMPS):
                targets = {x.id for g in n.generators for x in ast.walk(g.target) if isinstance(x, ast.Name)}
                inner: list[ast.AST] = [n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt]
                for g in n.generators:
                    inner += [g.iter, *g.ifs]
                scope(inner, targets, shadow)

    scope(list(fn.body), _params(fn), set())  # type: ignore[attr-defined]
    return out


def _live_callees(fn: ast.FunctionDef | ast.AsyncFunctionDef, top: set[str]) -> list[str]:
    """The top-level functions ``fn`` calls whose return value flows into what ``fn`` produces: its return and yield values,
    the values it stores into an object or file (``out[k] = v``, ``print``, ``.write``, ``.append`` ...), followed back
    through assignments. A call used only as a statement (a check, a plot) or whose result reaches no output is not listed.
    In the order they are called."""
    resolved = _resolved_calls(fn, top)
    outputs: list[ast.AST] = []
    edges: list[tuple[set[str], ast.AST, bool]] = []  # (names set, expression, goes to an output regardless)

    def names_of(target: ast.AST) -> set[str]:
        return {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}

    params = _params(fn)
    outside = params | {g for x in ast.walk(fn) if isinstance(x, ast.Global) for g in x.names}
    # (a name the function does not bind at all is the module's own)
    # ``outside`` is completed below with the names the function never binds, once its locals are known
    local = _scope_names(list(fn.body), set()) - outside
    outside |= {x.id for x in ast.walk(fn) if isinstance(x, ast.Name) and x.id not in local and x.id not in params}
    for n in _shallow(list(fn.body)):
        if isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom)) and n.value is not None:
            outputs.append(n.value)
    for n in ast.walk(fn):
        if n is not fn and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for r in _shallow(list(n.body)):
                if isinstance(r, ast.Return) and r.value is not None:
                    edges.append(({n.name}, r.value, False))
        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and n.value is not None:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            plain: set[str] = set()
            stored = False
            for t in targets:
                if isinstance(t, (ast.Subscript, ast.Attribute)):
                    base = t
                    while isinstance(base, (ast.Subscript, ast.Attribute)):
                        base = base.value
                    # a store is an output only when the object stored into reaches one: a parameter, a global, a name
                    # the function does not bind, or a local that is itself returned or written
                    if not isinstance(base, ast.Name) or base.id in outside:
                        stored = True
                    else:
                        plain.add(base.id)
                else:
                    plain |= names_of(t)
            edges.append((plain, n.value, stored))
        elif isinstance(n, ast.NamedExpr):
            edges.append((names_of(n.target), n.value, False))
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            edges.append((names_of(n.target), n.iter, False))
        elif isinstance(n, ast.withitem) and n.optional_vars is not None:
            edges.append((names_of(n.optional_vars), n.context_expr, False))
        elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
            f = n.value.func
            if (isinstance(f, ast.Name) and f.id == "print") or (isinstance(f, ast.Attribute) and f.attr in _OUTPUT_METHODS):
                outputs.extend([*n.value.args, *(k.value for k in n.value.keywords)])
    need: set[str] = set()

    def take(expr: ast.AST) -> None:
        need.update(x.id for x in ast.walk(expr) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load))

    live = list(outputs)
    for o in outputs:
        take(o)
    taken: set[int] = set()
    changed = True
    while changed:
        changed = False
        for i, (names, expr, always) in enumerate(edges):
            if i not in taken and (always or names & need):
                taken.add(i)
                live.append(expr)
                take(expr)
                changed = True
    calls = {id(c): c for e in live for c in ast.walk(e) if isinstance(c, ast.Call) and id(c) in resolved}
    out: list[str] = []
    for c in sorted(calls.values(), key=lambda c: (c.lineno, c.col_offset)):
        if resolved[id(c)] not in out:
            out.append(resolved[id(c)])
    return out


def reached_functions(source: str, name: str) -> list[str]:
    """The top-level functions of ``source`` whose return value flows into what ``name`` produces, through other such
    functions as well (nearest first, in the order they are called; until their text reaches :data:`REACH_CHARS`; ``name``
    itself is not listed). A repair of ``name`` may need to change what computes a value ``name`` only passes on; a
    function ``name`` only calls for its effect or whose result goes nowhere (a check, a plot) is not among them. This one
    list is both what the request shows and what the reply may replace."""
    try:
        funcs = _top_functions(ast.parse(source))
    except SyntaxError:
        return []
    if name not in funcs:
        return []
    top = set(funcs)
    seen, order, queue, used = {name}, [], [name], 0
    while queue:
        for callee in _live_callees(funcs[queue.pop(0)], top):
            if callee in seen:
                continue
            seen.add(callee)
            size = len(function_source(source, callee))
            if used + size > REACH_CHARS:
                continue
            used += size
            order.append(callee)
            queue.append(callee)
    return order


def params_kept(old: ast.FunctionDef | ast.AsyncFunctionDef, new: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Why a repaired function's parameters are not allowed (``""`` when they are): every parameter it had stays, by the
    same name, kind and place, so every call that worked still works; a parameter may be added only after them and only
    with a default value (a positional one at the end, or a keyword-only one), and ``*args`` / ``**kwargs`` may be added."""
    a, b = old.args, new.args
    want = _steps._param_names(old)

    def says() -> str:
        return (f"must keep its parameters ({', '.join(want)}), adding only parameters with a default value after them; "
                f"the reply has ({', '.join(_steps._param_names(new))})")

    old_pos, new_pos = [x.arg for x in [*a.posonlyargs, *a.args]], [x.arg for x in [*b.posonlyargs, *b.args]]
    if new_pos[:len(old_pos)] != old_pos or len(b.posonlyargs) != len(a.posonlyargs):
        return says()
    added = len(new_pos) - len(old_pos)
    # defaults belong to the last positional parameters: each added one needs one, and the old ones keep theirs
    if added and len(b.defaults) < added + len(a.defaults):
        return says()
    if (a.vararg and (not b.vararg or b.vararg.arg != a.vararg.arg)) or (a.kwarg and (not b.kwarg or b.kwarg.arg != a.kwarg.arg)):
        return says()
    old_kw = {x.arg for x in a.kwonlyargs}
    for x, default in zip(b.kwonlyargs, b.kw_defaults):
        if x.arg not in old_kw and default is None:
            return says()
    if not old_kw <= {x.arg for x in b.kwonlyargs}:
        return says()
    return ""


def _signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> inspect.Signature:
    """The parameters of ``fn`` as Python binds a call to them (each default a stand-in: only whether a call binds is
    asked)."""
    a, P = fn.args, inspect.Parameter
    positional = [*a.posonlyargs, *a.args]
    first_default = len(positional) - len(a.defaults)
    params = [P(x.arg, P.POSITIONAL_ONLY if i < len(a.posonlyargs) else P.POSITIONAL_OR_KEYWORD,
                **({"default": None} if i >= first_default else {})) for i, x in enumerate(positional)]
    if a.vararg:
        params.append(P(a.vararg.arg, P.VAR_POSITIONAL))
    params += [P(x.arg, P.KEYWORD_ONLY, **({"default": None} if d is not None else {}))
               for x, d in zip(a.kwonlyargs, a.kw_defaults)]
    if a.kwarg:
        params.append(P(a.kwarg.arg, P.VAR_KEYWORD))
    return inspect.Signature(params)


def _binds(call: ast.Call, sig: inspect.Signature) -> bool | None:
    """Whether ``call`` binds to ``sig`` (``None``: it passes ``*x`` or ``**x``, so the code does not tell)."""
    if any(isinstance(x, ast.Starred) for x in call.args) or any(k.arg is None for k in call.keywords):
        return None
    try:
        sig.bind(*[None] * len(call.args), **{k.arg: None for k in call.keywords})
    except TypeError:
        return False
    return True


def _called_by_fi(name: str) -> bool:
    """Whether FI itself calls the study's function ``name`` (the simulation's entries, the analysis' bodies): that call
    is not in the code, and it binds only to the parameters FI calls the function with."""
    from . import analysis_frame as _analysis

    return name in ("run_trial", "run_cell", "oracle") or _analysis._is_body(name)


def _text_pair(item: "str | tuple[str, str]") -> tuple[str, str]:
    return ("", item) if isinstance(item, str) else (item[0], item[1])


def _unproven_use(name: str, tree: ast.AST, sig: inspect.Signature, module: str,
                  any_star: bool = False) -> tuple[int, int | None, str]:
    """``(calls found, line, what)`` for one file: ``line`` is the first use of ``name`` that FI cannot show binds to ``sig``
    (``what`` says how it is used), ``None`` when every use is a call that binds or an import that is followed to its calls.
    A name imported under another name (``from m import f as g``) is followed under that name. ``any_star``: a star import
    of any module counts (a file of the study other than the one that defines ``name``: the module it star-imports may
    re-export ``name``, which the code does not show)."""
    names = {name}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and any(x.name == "*" for x in n.names):
            if any_star or not module or (n.module or "").rsplit(".", 1)[-1] == module:
                return 0, n.lineno, (f"a star import of a module that may bring in `{name}`" if any_star
                                     else f"a star import of the module that defines `{name}`")
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for x in n.names:
                if x.name.rsplit(".", 1)[-1] == name and x.asname and isinstance(n, ast.ImportFrom):
                    names.add(x.asname)
    exported = {id(c) for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign))
                and any(isinstance(t, ast.Name) and t.id == "__all__" for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))
                for c in ast.walk(n)}
    called: set[int] = set()
    calls = 0
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if (isinstance(f, ast.Name) and f.id in names) or (isinstance(f, ast.Attribute) and f.attr == name):
            called.add(id(f))
            calls += 1
            if _binds(n, sig) is not True:
                return calls, n.lineno, "a call that does not bind to the new parameters"
    for n in ast.walk(tree):
        if id(n) in called:
            continue
        if isinstance(n, ast.Name) and n.id in names:
            return calls, n.lineno, "a use other than a call (handed on, stored or rebound)"
        if isinstance(n, ast.Attribute) and n.attr == name:
            return calls, n.lineno, "a use other than a call (handed on, stored or rebound)"
        if isinstance(n, ast.Constant) and n.value == name and isinstance(n.value, str) and id(n) not in exported:
            return calls, n.lineno, "its name written as text (looked up by name)"
    return calls, None, ""


def _module_of(label: str) -> str:
    """The module name a project file is imported by (``pkg/sim.py`` -> ``sim``; ``pkg/__init__.py`` -> ``pkg``)."""
    path = Path(label)
    return path.parent.name if path.stem == "__init__" else path.stem


def _imported_parts(tree: ast.AST) -> set[str]:
    """Every name a file imports a module by, in any form: each part of a dotted module (``import a.b``, ``from a.b import x``)
    and each name taken from a package (``from . import sim``, ``from pkg import sim``)."""
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for x in n.names:
                out.update(x.name.split("."))
        elif isinstance(n, ast.ImportFrom):
            out.update((n.module or "").split("."))
            out.update(x.name for x in n.names)
    out.discard("")
    return out


def _dynamic_import(node: ast.AST) -> bool:
    """Whether ``node`` is a call that imports a module by a name worked out at run time (``importlib.import_module``,
    ``__import__``), with any argument: the code does not show which module it brings in."""
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return (isinstance(f, ast.Name) and f.id in ("import_module", "__import__")) or \
        (isinstance(f, ast.Attribute) and f.attr in ("import_module", "__import__"))


def _ends_chain(index: int, parsed: "list[tuple[str, ast.AST]]") -> bool:
    """Whether no other file of ``parsed`` imports the module of file ``index`` (so a name it imports is not re-exported
    to another file). Not shown (False) for a file with no known name."""
    mod = _module_of(parsed[index][0])
    return bool(mod) and not any(mod in _imported_parts(t) or any(_dynamic_import(c) for c in ast.walk(t))
                                 for j, (_l, t) in enumerate(parsed) if j != index)


def _analysis_file() -> str:
    from .analysis_frame import EXPERIMENT_FILE

    return EXPERIMENT_FILE


def _declared_in_frame(name: str, tree: ast.AST) -> bool:
    """Whether ``name`` is written as text in a module-level statement of the file (the plan's declarations, kept there as
    constants), outside any function or class: FI's analysis frame may look the function up by that name."""
    return any(isinstance(c, ast.Constant) and c.value == name for n in getattr(tree, "body", [])
               if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for c in ast.walk(n))


def _unproven_module_use(name: str, tree: ast.AST, chain: set[str], ended: bool,
                         frame: bool = False) -> tuple[int | None, str]:
    """``(line, what)`` of the first thing in a file that uses ``name`` in a way the code does not show (``None`` when
    none): a module imported by a name worked out at run time, a module object of the chain that is handed on or read by an
    attribute whose name is not written as text, and ``name`` imported but not only called here (it may be re-exported
    to a file that renames it) unless no other file imports this one (``ended``)."""
    parents = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    modules: set[str] = set()
    bound: dict[str, str] = {}  # the function's names in this file: the name used -> as imported
    for n in ast.walk(tree):
        if _dynamic_import(n):
            return n.lineno, "a module imported by a name worked out at run time (it may be the one that defines the function)"
        if isinstance(n, ast.Import):
            for x in n.names:
                if chain & set(x.name.split(".")):
                    modules.add(x.asname or x.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for x in n.names:
                if x.name in chain:
                    modules.add(x.asname or x.name)
                if x.name == name:
                    bound[x.asname or x.name] = x.name
    for n in ast.walk(tree):
        if frame:
            break
        if isinstance(n, ast.Name) and n.id in modules and isinstance(n.ctx, ast.Load):
            up = parents.get(id(n))
            if isinstance(up, ast.Attribute) and up.value is n and up.attr != "__dict__":
                continue
            if isinstance(up, ast.Call) and up.args and up.args[0] is n and isinstance(up.func, ast.Name) \
                    and up.func.id in ("getattr", "hasattr") and len(up.args) > 1 \
                    and isinstance(up.args[1], ast.Constant) and isinstance(up.args[1].value, str):
                continue  # a name written as text: if it is the function's name the text rule above refuses it
            return n.lineno, f"the module `{n.id}` handed on or read by a name that is not written out"
    if bound and not ended:
        uses = [m for m in ast.walk(tree) if isinstance(m, ast.Name) and m.id in bound]
        only_called = all(isinstance(parents.get(id(m)), ast.Call) and parents[id(m)].func is m for m in uses)
        if not (uses and only_called and all(a == name for a in bound)):
            line = next(n.lineno for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and any(x.name == name for x in n.names))
            return line, f"`{name}` imported where it may be passed on to a file that renames it"
    return None, ""


def signature_change_problem(name: str, old: ast.FunctionDef | ast.AsyncFunctionDef,
                             new: ast.FunctionDef | ast.AsyncFunctionDef, texts: "Iterable[str | tuple[str, str]]",
                             module: str = "") -> str:
    """Why a repair's new parameters of ``name`` are not allowed (``""`` when they are). The rule of :func:`params_kept` is
    that every call that worked still works; its own test (same parameters, defaults added after them) is enough but
    not needed: parameters it refuses are allowed when FI can account for every use of ``name`` in ``texts`` (the code as
    the repair leaves it: the repaired file first, then every other file of the study that mentions ``name`` or star-imports; each
    a text or ``(file, text)``) and every use is a call that binds to them (an import under another name is followed to
    its calls), since then no call that worked is broken. Refused, with :func:`params_kept`'s reason and the file and line
    of the use, when a call does not bind to the new parameters, and when that cannot be told: ``name`` is never called, a
    call passes ``*x`` / ``**x``, ``name`` is used other than by a call (handed on, stored, looked up by its name as
    text), a star import brings it in, or FI calls it itself (its call is not in the code). ``module`` is the defining
    file's module name (empty: any star import counts)."""
    why = params_kept(old, new)
    if not why or _called_by_fi(name):
        return why
    sig = _signature(new)
    calls = 0
    parsed: list[tuple[str, ast.AST]] = []
    for item in texts:
        label, text = _text_pair(item)
        if not isinstance(text, str):
            return f"{why}; {label or 'a file of the study'} could not be read, so its use of `{name}` is not known"
        try:
            parsed.append((label, ast.parse(text)))
        except (SyntaxError, ValueError):
            return why
    chain = {module, *[_module_of(label) for label, _t in parsed[1:]]} - {""}
    for i, (label, tree) in enumerate(parsed):
        n, line, what = _unproven_use(name, tree, sig, module, any_star=i > 0)
        calls += n
        if line is None and i > 0:
            # FI's own analysis frame reads the study's functions by the names the plan declares (written, in the frame, as
            # text in the study's file), so it is a use of `name` only when the repaired file declares `name` that way
            frame = label == _analysis_file() and not _declared_in_frame(name, parsed[0][1])
            line, what = _unproven_module_use(name, tree, chain, _ends_chain(i, parsed), frame)
        if line is not None:
            return f"{why}; {label or 'the repaired file'} line {line} has {what}"
    return "" if calls else why


def direct_callers(code: Path, rel: str, name: str, staged: dict[str, str] | None = None) -> dict[str, set[str]]:
    """``{file under code/: the top-level functions in it that call `name` directly}`` (``name(...)`` or ``module.name(...)``),
    in every Python file of ``code/`` but its tests; ``name`` itself is not its own caller. ``staged`` (``{file: text}``) is
    read in place of the file on disk: the code as a repair would leave it."""
    out: dict[str, set[str]] = {}
    for path in sorted(code.rglob("*.py")):
        other = path.relative_to(code).as_posix()
        if any(part in ("tests", "__pycache__") for part in path.relative_to(code).parts[:-1]) \
                or path.relative_to(code).parts[0] == "skills":  # FI's copy of the skills' files (not the study's code)
            continue
        try:
            tree = ast.parse(staged[other] if staged and other in staged else path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, ValueError):
            continue
        for fname, fn in _top_functions(tree).items():
            if other == rel and fname == name:
                continue
            for node in ast.walk(fn):
                func = node.func if isinstance(node, ast.Call) else None
                if (isinstance(func, ast.Name) and func.id == name) or (isinstance(func, ast.Attribute) and func.attr == name):
                    out.setdefault(other, set()).add(fname)
                    break
    return out


def _read_or_none(path: Path) -> str | None:
    """The text of ``path``; ``None`` when it cannot be read as text (a file FI cannot read is not shown to be no use)."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None


def project_files_using(code: Path, rel: str, names: Iterable[str]) -> list[str]:
    """The Python files of ``code/`` (but its tests, and not ``rel`` itself) that can use any of ``names``: the name is
    written in them (a call, an import, a value, text), they star-import, or they import the module that defines ``names``
    (``rel``) in any form (found by parsing: ``import m``, ``import m as x``, ``from m import ...``, ``from . import m``,
    ``importlib.import_module(...)``, ``__import__(...)``), or they import a file that is chosen this way (a re-export), whatever
    the way they use it. A file that cannot be read or parsed counts."""
    module = Path(rel).stem
    files: dict[str, tuple[str | None, ast.AST | None]] = {}
    for path in sorted(code.rglob("*.py")):
        parts = path.relative_to(code).parts
        other = path.relative_to(code).as_posix()
        if other == rel or "tests" in parts[:-1] or "__pycache__" in parts[:-1] or parts[0] == "skills":
            continue
        text = _read_or_none(path)
        tree = None
        if text is not None:
            try:
                tree = ast.parse(text)
            except (SyntaxError, ValueError):
                tree = None
        files[other] = (text, tree)
    chosen: set[str] = set()
    for other, (text, tree) in files.items():
        if text is None or tree is None or any(n in text for n in names) \
                or _star_imports_project(code, code / other, text) or module in _imported_parts(tree) \
                or any(_dynamic_import(c) for c in ast.walk(tree)):
            chosen.add(other)
    while True:  # a file that imports a chosen file may get the function through it
        reached = {_module_of(c) for c in chosen} - {""}
        more = {o for o, (_t, tree) in files.items() if o not in chosen and tree is not None and reached & _imported_parts(tree)}
        if not more:
            break
        chosen |= more
    return [o for o in files if o in chosen]


def other_files_for(code: Path | None, rel: str, reply: str) -> dict[str, Any]:
    """The keyword arguments for :func:`splice` that tell it what FI holds of the rest of the study: ``elsewhere`` (every
    file of ``code/`` that can use a function the reply defines, with its text) and ``module`` (the stem of ``rel``).
    Empty (the strict default: the other files are not known) when no code folder or file is given."""
    if code is None or not rel:
        return {}
    block = next((m.group(1) for m in _FENCE.finditer(reply or "") if "def " in m.group(1)), reply or "")
    try:
        names = set(_top_functions(ast.parse(block)))
    except (SyntaxError, ValueError):
        return {}
    return {"elsewhere": [(c, _read_or_none(code / c)) for c in project_files_using(code, rel, names)], "module": Path(rel).stem}


def _star_imports_project(code: Path, path: Path, text: str) -> bool:
    """Whether ``text`` (the file ``path``) star-imports a module of the study (``code/``) or a relative one, found by
    parsing, so any spelling of the import counts. A star import of a library cannot bring in a study's function. A file that
    does not parse counts (it cannot be shown not to)."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return True
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and any(x.name == "*" for x in n.names):
            if n.level or not n.module:
                return True
            for root in (code, path.parent):  # a module is found from the study's folder or from the importing file's own
                base = root.joinpath(*n.module.split("."))
                if base.with_suffix(".py").is_file() or base.is_dir():
                    return True
    return False


def unpassed_params(old_fn: str, new_fn: str, name: str, callers: dict[str, str], caller_names: dict[str, set[str]]) -> str:
    """Why a repair that added parameters to ``name`` leaves the study on their defaults (``""`` when it does not): every
    call of ``name`` in a function that calls it directly (``callers``: ``{file: its text after the repair}``;
    ``caller_names``: the calling functions of each file) must pass each added parameter, by name or by place (or forward
    ``**kwargs``). A parameter added with the old value as its default and passed only by the finding's own test changes
    nothing the study runs."""
    try:
        old = _top_functions(ast.parse(old_fn)).get(name)
        new = _top_functions(ast.parse(new_fn)).get(name)
    except SyntaxError:
        return ""
    if old is None or new is None:
        return ""
    before = set(_steps._param_names(old))
    positional = [x.arg for x in [*new.args.posonlyargs, *new.args.args]]
    added = [p for p in _steps._param_names(new) if p not in before and p not in (
        new.args.vararg.arg if new.args.vararg else None, new.args.kwarg.arg if new.args.kwarg else None)]
    if not added:
        return ""
    for other, text in sorted(callers.items()):
        try:
            funcs = _top_functions(ast.parse(text))
        except SyntaxError:
            continue
        for fname in sorted(caller_names.get(other) or ()):
            fn = funcs.get(fname)
            for node in ast.walk(fn) if fn is not None else ():
                if not isinstance(node, ast.Call):
                    continue
                f = node.func
                if not ((isinstance(f, ast.Name) and f.id == name) or (isinstance(f, ast.Attribute) and f.attr == name)):
                    continue
                if any(k.arg is None for k in node.keywords):
                    continue  # **kwargs passed on
                given = {k.arg for k in node.keywords}
                places = len(node.args) if not any(isinstance(a, ast.Starred) for a in node.args) else len(positional)
                missing = [p for p in added if p not in given and not (p in positional and positional.index(p) < places)]
                if missing:
                    return (f"the study's call still uses the default: `{fname}` in {other} calls `{name}` without "
                            + ", ".join(f"`{p}`" for p in missing)
                            + ", so the repair changes nothing the study runs; pass it on from the caller")
    return ""


def _calls_to(node: ast.AST, name: str) -> list[ast.Call]:
    return [c for c in ast.walk(node) if isinstance(c, ast.Call) and (
        (isinstance(c.func, ast.Name) and c.func.id == name) or (isinstance(c.func, ast.Attribute) and c.func.attr == name))]


def _typed_number(node: ast.AST) -> bool:
    """Whether an argument is only a number written into the code (``0.01``, ``-1e-3``, ``(2)``)."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _typed_number(node.operand)
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)) and not isinstance(
        node.value, bool)


def caller_edit_problem(before: str, after: str, caller_names: set[str] | Iterable[str], callee: str) -> str:
    """Why a repair's change to a function that calls the repaired one directly is not allowed (``""`` when it is). Only the
    arguments of its calls of ``callee`` may change: everything else in the caller stays as it was (compared as code, with
    those calls' arguments set aside), so a repair cannot change another reported number on its way. And an argument the
    repair adds or changes may not be a number typed into the call: the old typed-in value passed by name is the same
    typed-in value, and the study would run unchanged."""
    try:
        old_funcs, new_funcs = _top_functions(ast.parse(before)), _top_functions(ast.parse(after))
    except SyntaxError:
        return ""

    def masked(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        fn = copy.deepcopy(fn)
        for call in _calls_to(fn, callee):
            call.args, call.keywords = [], []
        return ast.dump(fn)

    for name in sorted(caller_names):
        old, new = old_funcs.get(name), new_funcs.get(name)
        if old is None or new is None or ast.dump(old) == ast.dump(new):
            continue
        if masked(old) != masked(new):
            return (f"it changed `{name}` beyond its call of `{callee}`: only the arguments of its call of `{callee}` may "
                    "change in a function that calls it")
        old_calls, new_calls = _calls_to(old, callee), _calls_to(new, callee)
        for i, call in enumerate(new_calls):
            was = old_calls[i] if i < len(old_calls) else None
            was_args = [ast.dump(a) for a in was.args] if was is not None else []
            was_kw = {k.arg: ast.dump(k.value) for k in was.keywords} if was is not None else {}
            given = [(f"argument {j + 1}", a) for j, a in enumerate(call.args)
                     if j >= len(was_args) or ast.dump(a) != was_args[j]]
            given += [(f"`{k.arg}`", k.value) for k in call.keywords if was_kw.get(k.arg) != ast.dump(k.value)]
            for what, value in given:
                if _typed_number(value):
                    return (f"`{name}` passes the number `{ast.unparse(value)}` for {what} of `{callee}`: a number typed "
                            "into the call is the same typed-in value, and the study runs unchanged; pass it from what "
                            f"`{name}` is given (its parameters, the setting or the thresholds)")
    return ""


def file_blocks(reply: str) -> tuple[str, dict[str, str]]:
    """The reply's first fenced block that holds a ``def`` and is not marked for another file (``""`` when none), and
    ``{file named by its first line # file: <path>: the rest of that block}`` for the blocks so marked."""
    from .code_review import _FILE_LINE

    main, marked = "", {}
    for m in _FENCE.finditer(reply or ""):
        lines = m.group(1).strip("\n").splitlines()
        first = next((i for i, line in enumerate(lines) if line.strip()), None)
        marker = _FILE_LINE.match(lines[first]) if first is not None else None
        if marker:
            name = marker.group(1).replace("\\", "/").strip("/")
            name = name[len("code/"):] if name.startswith("code/") else name
            marked[name] = (marked[name] + "\n\n" if name in marked else "") + "\n".join(lines[first + 1:])
        elif not main and "def " in m.group(1):
            main = m.group(1)
    return main, marked


_DEF_LINE = re.compile(r"(?:async[ \t]+)?def[ \t]+(\w+)")


def _lines_of(text: str) -> list[str]:
    """The lines of ``text``, ends kept, as Python counts them (``str.splitlines`` also cuts at a form feed and at other
    characters that end no line of code)."""
    return re.findall(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+", text)


def unread_functions(source: str) -> dict[str, tuple[int, int]]:
    """``{name: (first line, last line)}`` (from 0, the last one not in it) of the top-level functions of ``source`` that
    Python cannot read on their own: from the ``def`` line to the next line that starts at the margin with anything but a
    comment or a closing bracket."""
    lines = _lines_of(source)
    out: dict[str, tuple[int, int]] = {}
    for first, line in enumerate(lines):
        found = _DEF_LINE.match(line)
        if not found:
            continue
        last = first + 1
        while last < len(lines) and (not lines[last].strip() or lines[last][0] in " \t#)]}"):
            last += 1
        while not lines[last - 1].strip() or lines[last - 1].startswith("#"):
            last -= 1
        try:
            ast.parse("".join(lines[first:last]))
        except SyntaxError:
            out[found.group(1)] = (first, last)
    return out


def mended(source: str, reply: str) -> tuple[str, str]:
    """``(source, why it still cannot be read)``. A file Python cannot read has no function to replace and nothing to
    compare a repair with, so every repair of it used to be refused, the ones that mend it included. Here each function of
    ``source`` that cannot be read is the one ``reply`` (Python text) defines under that name, with the parameters it had;
    the rest stays byte for byte. A file that can be read is returned as it is, and so is one the reply does not mend."""
    try:
        ast.parse(source)
        return source, ""
    except SyntaxError as e:
        why = f"the file does not parse ({e.msg}, line {e.lineno})"
    unread = unread_functions(source)
    if not unread:
        return source, why + ": give the whole file"
    why += ": give " + ", ".join(f"`{n}`" for n in unread) + " whole as well"
    try:
        given = _top_functions(ast.parse(reply))
    except SyntaxError:
        return source, why
    if not set(unread) <= set(given):
        return source, why
    lines, reply_lines = _lines_of(source), _lines_of(reply)
    if reply_lines and not reply_lines[-1].endswith("\n"):
        reply_lines[-1] += "\n"
    for name, (first, last) in sorted(unread.items(), key=lambda kv: kv[1], reverse=True):
        had = _head("".join(lines[first:last]))
        if had is None:
            return source, f"the parameters of `{name}` cannot be read: give the whole file"
        moved = params_kept(had, given[name])
        if moved:
            return source, f"`{name}` {moved}"
        node = given[name]
        lines[first:last] = reply_lines[node.lineno - 1:node.end_lineno]
    out = "".join(lines)
    try:
        ast.parse(out)
    except SyntaxError:
        return source, why
    return out, ""


def _head(text: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """The function whose text (from its ``def``) is ``text``, without its body: up to the first closing bracket that ends
    its parameters. ``None`` when they cannot be read."""
    for end in re.finditer(r"\)", text):
        try:
            node = ast.parse(text[:end.end()] + ": pass\n").body[0]
        except SyntaxError:
            continue
        return node if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
    return None


def splice(source: str, reply: str, scope: set[str] | None = None,
           ignored: list[str] | None = None, *, limit: int | None = MAX_FUNCTIONS,
           elsewhere: Iterable[str | tuple[str, str]] | None = None, module: str = "",
           unspliced: list[str] | None = None, form: list[str] | None = None) -> tuple[str | None, list[str], str]:
    """``(the file with the reply's functions put in, the names it replaced, why not)``. The first fenced block of the
    reply that holds a ``def`` is read: each function it defines that the file has AND that is in ``scope`` (the
    function(s) the finding is about) replaces it (the parameter names must be the same, in the same order, or every call
    of it in the spliced file and in ``elsewhere`` (the texts of the other files that call it) must bind to the new
    ones, :func:`signature_change_problem`; at most
    :data:`MAX_FUNCTIONS`). ``elsewhere`` is what FI knows of the rest of the study: ``None`` (the default) means the other
    files are not known, so a function keeps its parameters (:func:`params_kept`: new ones only after them, with a default);
    a list means "these are ALL the other files that can use the function" (empty: no other file does) and only then may
    the parameters change; a definition of any other function the file already has is not spliced (its name is appended to
    ``ignored``); a function the file has not is added as a helper (above the script's ``if __name__`` block, else at the end); imports it brings are added; anything else
    in the block is ignored. A function of the file that Python cannot read is replaced whatever ``scope`` says
    (:func:`mended`). ``(None, [], why)`` when nothing can be used. With no ``scope`` every function the file has
    may be replaced. ``limit`` is the most functions one reply may replace (``None``: no limit, for a repair of a script
    that is asked for functions, :mod:`core.script_reply`). ``unspliced`` gets each top-level statement of the block that
    is not put in and is not already in the file as it is (a module-level value, a class, an import that rebinds a name),
    one line each: what the reply would change that the splice leaves out, so a caller can judge it instead of losing it.
    ``form`` gets the reason when the reply cannot be placed at all (no function in it, or not Python): a fault of the
    reply's form, not of its code."""
    block = next((m.group(1) for m in _FENCE.finditer(reply or "") if "def " in m.group(1)), "")
    if not block and "def " in (reply or ""):
        block = reply
    def unplaced(why: str) -> tuple[None, list[str], str]:
        if form is not None:
            form.append(why)
        return None, [], why

    if not block.strip():
        return unplaced("the reply held no function")
    try:
        new_tree = ast.parse(block)
    except SyntaxError as e:
        return unplaced(f"the reply is not valid Python ({e.msg}, line {e.lineno})")
    source, unread = mended(source, block)
    if unread:
        return None, [], unread
    old_tree = ast.parse(source)
    old_funcs, new_funcs = _top_functions(old_tree), _top_functions(new_tree)
    if not new_funcs:
        return unplaced("the reply held no function")
    existing = [n for n in new_funcs if n in old_funcs]
    replaced = [n for n in existing if scope is None or n in scope]
    if ignored is not None:
        ignored.extend(n for n in existing if n not in replaced)
    if scope is not None and not replaced:
        return None, [], f"the reply does not define the function the finding is about ({', '.join(sorted(scope))})"
    # a function sent back as the file has it changes nothing, so it does not count toward the limit
    altered = [n for n in replaced if ast.dump(old_funcs[n]) != ast.dump(new_funcs[n])]
    if limit is not None and len(altered) > limit:
        return None, [], f"the reply replaces {len(altered)} functions; change only the ones the finding is about"
    lines = _lines_of(source)
    block_lines = _lines_of(block)
    if block_lines and not block_lines[-1].endswith("\n"):
        block_lines[-1] += "\n"
    edits: list[tuple[int, int, str]] = []
    for name in replaced:
        old = old_funcs[name]
        start = min([old.lineno, *[d.lineno for d in old.decorator_list]])
        edits.append((start, old.end_lineno or old.lineno, _steps._segment(block_lines, new_funcs[name])))
    for first, last, text in sorted(edits, reverse=True):
        lines[first - 1:last] = [text]
    out = "".join(lines)
    added = [n for n in new_funcs if n not in old_funcs]
    if added:
        from .code_layout import insert_before_main_guard

        out = insert_before_main_guard(out, "\n\n".join(_steps._segment(block_lines, new_funcs[n]).rstrip("\n") + "\n" for n in added))
    have = {ast.dump(n) for n in old_tree.body if isinstance(n, (ast.Import, ast.ImportFrom))}
    taken: set[str] = set()
    for n in old_tree.body:
        taken |= _bound_names(n)
    imports = [_steps._segment(block_lines, n).rstrip("\n") for n in new_tree.body
               if ast.dump(n) not in have and _plain_new_import(n, taken)]
    if unspliced is not None:
        unspliced.extend(_left_out(old_tree, new_tree, taken))
    if imports:
        out = _steps._with_imports(out, imports)
    try:
        ast.parse(out)
    except SyntaxError as e:
        return None, [], f"the file would not be valid Python ({e.msg}, line {e.lineno})"
    texts = [out, *elsewhere] if elsewhere is not None else None
    for name in replaced:
        why = (signature_change_problem(name, old_funcs[name], new_funcs[name], texts, module) if texts is not None
               else params_kept(old_funcs[name], new_funcs[name]))
        if why:
            return None, [], f"`{name}` {why}"
    return out, [*replaced, *added], ""


def _left_out(old_tree: ast.Module, new_tree: ast.Module, taken: set[str]) -> list[str]:
    """The top-level statements of a reply's block that :func:`splice` does not put in and that the file does not already
    have as they are, one short line each. Functions are spliced, added or reported by name (``ignored``); an import that
    brings a module in is added; a bare string runs nothing."""
    have = {ast.dump(n) for n in old_tree.body}
    out: list[str] = []
    for node in new_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or ast.dump(node) in have:
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)) and _plain_new_import(node, taken):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        first = (ast.unparse(node).splitlines() or [""])[0]
        out.append(f"line {node.lineno}: `{first[:70]}`")
    return out


# --- one issue's scope ---------------------------------------------------------------------------------------------------


def _def_sources(source: str) -> dict[str, str]:
    """``{qualified name: the text of that def}`` for every function and method of ``source``, nested ones included; the text
    of a def leaves out the defs inside it (they have their own entry, which :func:`other_functions_changed` counts as the
    function it sits in)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    lines = source.splitlines()
    out: dict[str, str] = {}

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}"
                first = min([child.lineno, *[d.lineno for d in child.decorator_list]])
                inner = [(min([c.lineno, *[d.lineno for d in c.decorator_list]]), c.end_lineno or c.lineno)
                         for c in ast.walk(child) if c is not child and isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]
                kept = [text for n, text in enumerate(lines[first - 1:(child.end_lineno or child.lineno)], first)
                        if not any(a <= n <= b for a, b in inner)]
                out[name] = "\n".join(kept)
                walk(child, name + ".")
            elif isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}{child.name}.")
            else:
                walk(child, prefix)

    walk(tree, "")
    return out


def _bound_names(node: ast.stmt) -> set[str]:
    """The names a top-level statement binds."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split(".")[0] for a in node.names}
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    names: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.add(n.id)
    return names


def _plain_new_import(node: ast.stmt, taken: set[str]) -> bool:
    """Whether a top-level import is one a repair may add: it binds only names the file did not bind before, and it is
    not a star import (which would make the names the script uses unknowable to FI's own name checks)."""
    return (isinstance(node, (ast.Import, ast.ImportFrom)) and not (_bound_names(node) & taken)
            and not any(a.name == "*" for a in node.names))


def _frame(tree: ast.Module) -> list[tuple[str, str]]:
    """Every statement that is not a function, as ``(where, ast.dump)``: the module's own statements (constants, imports,
    guards) and those in the body of a class (its header and its class-level assignments); the methods and functions are
    compared apart (:func:`other_functions_changed`). A bare string (a docstring) runs nothing and is not listed
    (:func:`_frame_nodes`)."""
    return [(where, dump) for where, dump, _node in _frame_nodes(tree)]


def without_main_guard(old: str, new: str) -> tuple[str, str]:
    """When ``new`` moves module-level statements of ``old`` under an ``if __name__ == "__main__":`` block ``old`` did not
    have (so importing the file no longer runs them; a module that ran its study when a test imported it), the two texts
    to compare without that move: ``old`` without the moved statements, ``new`` without the block. A statement counts as
    moved when it is in the block, or in a function ``new`` adds, as it was. Otherwise both are given back as they are."""
    from .code_layout import _is_main_guard

    try:
        before, after = ast.parse(old), ast.parse(new)
    except SyntaxError:
        return old, new
    guards = [n for n in after.body if _is_main_guard(n)]
    if any(_is_main_guard(n) for n in before.body) or len(guards) != 1:
        return old, new
    had = set(_top_functions(before))
    inside = {ast.dump(s) for s in ast.walk(guards[0]) if isinstance(s, ast.stmt)}
    for fn in after.body:
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name not in had:
            inside |= {ast.dump(s) for s in ast.walk(fn) if isinstance(s, ast.stmt) and s is not fn}
    stays = {ast.dump(n) for n in after.body if n is not guards[0]}
    moved = [n for n in before.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
             and ast.dump(n) not in stays and ast.dump(n) in inside]
    if not moved:
        return old, new
    before.body = [n for n in before.body if n not in moved]
    after.body = [n for n in after.body if n is not guards[0]]
    return ast.unparse(before), ast.unparse(after)


def frame_changes(old: str, new: str) -> list[str]:
    """What a repair changed outside the functions: a module-level or class-level statement of ``old`` that is not in ``new``
    as it was, or one that ``new`` adds. Allowed additions, which are not listed: a new top-level function or class (a
    helper), and a new import that binds only names the file did not bind before (it brings a module in, and changes no
    name that exists). Everything else, a constant given another value included, is a change."""
    try:
        before, after = ast.parse(old), ast.parse(new)
    except SyntaxError:
        return ["the file does not parse"]
    taken: set[str] = set()
    for node in before.body:
        taken |= _bound_names(node)
    skip: set[str] = set()  # new classes (with their class-level statements) and new imports that change no name
    new_classes: set[str] = set()
    for node in after.body:
        if isinstance(node, ast.ClassDef) and node.name not in taken:
            new_classes.add(node.name)
        elif _plain_new_import(node, taken):
            skip.add(ast.dump(node))
    new_frame = [(w, d) for w, d in _frame(after) if d not in skip and w.split(".")[0] not in new_classes
                 and not any(f"ClassDef(name='{c}'" in d for c in new_classes)]
    changed = []
    for item in _frame(before):
        if item in new_frame:
            new_frame.remove(item)
        else:
            changed.append(item)
    return [f"{where or 'the module'}: {text[:60]}" for where, text in changed + new_frame]


def frame_altered(old: str, new: str) -> list[tuple[str, set[str], str]]:
    """The module- and class-level statements of ``old`` that ``new`` changed or removed (additions are not listed), each
    as ``(description, the names it binds, its ast.dump)``."""
    try:
        before, after = ast.parse(old), ast.parse(new)
    except SyntaxError:
        return [("the file does not parse", set(), "")]
    kept = [d for _w, d in _frame(after)]
    names = {ast.dump(n): _bound_names(n) for tree in (before,) for n in ast.walk(tree)
             if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Import, ast.ImportFrom))}
    out: list[tuple[str, set[str], str]] = []
    for where, dump in _frame(before):
        if dump in kept:
            kept.remove(dump)
        else:
            out.append((f"{where or 'the module'}: {dump[:60]}", names.get(dump, set()), dump))
    return out


def _quantity_keys(issue: dict[str, Any]) -> set[str]:
    """The finding's quantities, normalised as the findings themselves are (:func:`core.code_findings.norm`)."""
    raw = [issue.get("quantity"), *(issue.get("quantities") or [])]
    return {k for k in (_issues.norm(q) for q in raw) if k}


def _frame_assigns(source: str) -> list[tuple[str, str, ast.stmt]]:
    """The assignments at module or class level of ``source`` (where the statements of :func:`_frame` are), as
    ``(where, ast.dump, node)``; those inside a function or a nested block are not."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: list[tuple[str, str, ast.stmt]] = []

    def walk(body: list[ast.stmt], where: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                walk(node.body, f"{where}{node.name}.")
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                out.append((where, ast.dump(node), node))

    walk(tree.body, "")
    return out


def _targets(node: ast.stmt) -> list[ast.expr]:
    return list(node.targets) if isinstance(node, ast.Assign) else [node.target]  # type: ignore[attr-defined]


def _dict_value(node: ast.stmt | None) -> ast.Dict | None:
    value = getattr(node, "value", None)
    return value if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(value, ast.Dict) else None


def _quantity_name(key: ast.expr | None, quantities: set[str]) -> bool:
    return isinstance(key, ast.Constant) and isinstance(key.value, str) and _issues.norm(key.value) in quantities


def changes_only_quantity_entries(old: ast.stmt, new: ast.stmt | None, quantities: set[str]) -> bool:
    """Whether a changed statement changes only the entries of the finding's own quantity: a dict literal assigned to the
    same targets in which every existing entry that changed or went is keyed by a quantity of the finding (entries of the
    quantity may be added; a ``**`` entry may not be added, taken out or changed), or
    an assignment (``=``, ``+=``, annotated) to the one subscript ``name["quantity"]``, the same on both sides. Anything
    else, and a statement that is gone, is not."""
    if not quantities or new is None or type(old) is not type(new):
        return False
    old_targets, new_targets = _targets(old), _targets(new)
    if [ast.dump(t) for t in old_targets] != [ast.dump(t) for t in new_targets]:
        return False
    if any(isinstance(t, (ast.Tuple, ast.List, ast.Starred)) for t in old_targets):
        return False
    before, after = _dict_value(old), _dict_value(new)
    if before is not None or after is not None:
        if before is None or after is None:
            return False
        old_keys = [ast.dump(k) if k is not None else None for k in before.keys]
        new_keys = [ast.dump(k) if k is not None else None for k in after.keys]
        named = [k for k in new_keys if k is not None]
        if len(named) != len(set(named)):
            return False
        # The entries the dict had keep their order (a ``**`` among them, whose place decides what it overwrites), apart
        # from entries of the quantity, which may go, come or stand where one went; a ``**`` is never added or changed,
        # and no other key is added.
        if any(isinstance(n, ast.NamedExpr) for n in ast.walk(after)):
            return False
        old_ids = [("key", k) if k is not None else ("**", ast.dump(v)) for k, v in zip(old_keys, before.values)]
        new_ids = [(("key", key) if key is not None else ("**", ast.dump(v)), k)
                   for key, k, v in zip(new_keys, after.keys, after.values)]
        kept = [i for i, k in zip(old_ids, before.keys) if i in [n for n, _k in new_ids] or not _quantity_name(k, quantities)]
        rest = [n for n, k in new_ids if n in old_ids or not _quantity_name(k, quantities)]
        if rest != kept:  # a key that is new and not the quantity's, a new or moved ``**``, an entry out of order
            return False
        now = {k: ast.dump(v) for k, v in zip(new_keys, after.values) if k is not None}
        for k, v, key in zip(before.keys, before.values, old_keys):
            if key is not None and now.get(key) != ast.dump(v) and not _quantity_name(k, quantities):
                return False
        return any(_quantity_name(k, quantities) for k in before.keys + after.keys)
    return len(old_targets) == 1 and isinstance(old_targets[0], ast.Subscript) and _quantity_name(old_targets[0].slice, quantities)


def _containers(source: str, quantities: set[str]) -> set[str]:
    """The names under which ``source`` already keeps an entry of the finding's quantity at module or class level: a
    name assigned a dict literal with a key of the quantity, or one whose ``name["quantity"]`` is assigned."""
    found: set[str] = set()
    for _w, _d, node in _frame_assigns(source):
        targets = _targets(node)
        if len(targets) != 1:
            continue
        value = _dict_value(node)
        if isinstance(targets[0], ast.Name) and value is not None and any(_quantity_name(k, quantities) for k in value.keys):
            found.add(targets[0].id)
        elif isinstance(targets[0], ast.Subscript) and isinstance(targets[0].value, ast.Name)                 and _quantity_name(targets[0].slice, quantities):
            found.add(targets[0].value.id)
    return found


def _registries(source: str) -> set[str]:
    """The module-level names ``source`` binds to a non-empty dict literal whose keys are all plain strings (a table of
    named entries: the roles, kinds or derived results a frame lists). A result the code lacks has no entry anywhere yet,
    so :func:`_containers` finds no home for it; these are the tables it may be listed in."""
    found: set[str] = set()
    for where, _d, node in _frame_assigns(source):
        targets, value = _targets(node), _dict_value(node)
        if (where == "" and len(targets) == 1 and isinstance(targets[0], ast.Name) and value is not None and value.keys
                and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in value.keys)):
            found.add(targets[0].id)
    return found


def _adds_quantity_entry(node: ast.stmt, quantities: set[str], bound: set[str]) -> bool:
    """Whether an added statement is a set of the finding's quantity entry (``name["quantity"] = ...``, ``+=``,
    annotated) of a name that already holds an entry of that quantity (``bound``: :func:`_containers`). The value
    written is not looked at, apart from a walrus (it binds a name unseen): the finding's own test and the regression
    checks run it."""
    if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) or any(isinstance(n, ast.NamedExpr) for n in ast.walk(node)):
        return False
    targets = _targets(node)
    return (len(targets) == 1 and isinstance(targets[0], ast.Subscript) and isinstance(targets[0].value, ast.Name)
            and targets[0].value.id in bound and _quantity_name(targets[0].slice, quantities))


def _added(old: str, new: str) -> list[tuple[str, str, ast.stmt]]:
    """The module- and class-level statements ``new`` has that ``old`` does not, as ``(where, ast.dump, node)``, apart
    from what :func:`frame_changes` allows (a new function or class, a new import that binds only names not bound
    before)."""
    before, after = ast.parse(old), ast.parse(new)
    taken: set[str] = set()
    for node in before.body:
        taken |= _bound_names(node)
    new_classes = {n.name for n in after.body if isinstance(n, ast.ClassDef) and n.name not in taken}
    kept = _frame_nodes(before)
    out = []
    for where, dump, node in _frame_nodes(after):
        if where == "" and _plain_new_import(node, taken):
            continue
        if where.split(".")[0] in new_classes or (isinstance(node, ast.ClassDef) and where == "" and node.name in new_classes):
            if _plain_class_statement(node):
                continue
            out.append((where, dump, node))
            continue
        match = next((k for k in kept if k[:2] == (where, dump)), None)
        if match:
            kept.remove(match)
        else:
            out.append((where, dump, node))
    return out


def _plain_class_statement(node: ast.stmt) -> bool:
    """A statement a new class may have: a nested class, a docstring, ``pass``, or an assignment to plain names (class
    attributes) with no walrus in it. (Its methods are functions, which :func:`_frame_nodes` leaves out.)"""
    if isinstance(node, (ast.ClassDef, ast.Pass)):
        return True
    if isinstance(node, ast.Expr):
        return isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    return (isinstance(node, (ast.Assign, ast.AnnAssign)) and all(isinstance(t, ast.Name) for t in _targets(node))
            and not any(isinstance(n, ast.NamedExpr) for n in ast.walk(node)))


def _frame_nodes(tree: ast.Module) -> list[tuple[str, str, ast.stmt]]:
    """The statements of :func:`_frame`, each with its node: every statement that is not a function, at module level and
    in the body of a class; a bare string (a docstring) is not one."""
    out: list[tuple[str, str, ast.stmt]] = []

    def walk(body: list[ast.stmt], where: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue  # a bare string (a docstring) runs nothing, so changing it does not change what the file does
            if isinstance(node, ast.ClassDef):
                bare = copy.copy(node)
                bare.body = []
                out.append((where, ast.dump(bare), node))
                walk(node.body, f"{where}{node.name}.")
            else:
                out.append((where, ast.dump(node), node))

    walk(tree.body, "")
    return out


def unspoken_frame_changes(old: str, new: str, issue: dict[str, Any]) -> list[str]:
    """What a repair changed at module or class level that the finding does not speak of: a statement that binds no name
    the finding names and is not a change of the entries of the finding's own quantity
    (:func:`changes_only_quantity_entries`)."""
    spoken, quantities = issue_names(issue), _quantity_keys(issue)
    everything = frame_altered(old, new)
    if everything and not everything[0][2]:  # the file does not parse
        return [t for t, _n, _d in everything]
    olds, news = _frame_assigns(old), _added(old, new)
    out = []
    for text, names, dump in everything:
        found = next((o for o in olds if o[1] == dump), None)
        if found is not None:
            olds.remove(found)
        value = _dict_value(found[2]) if found is not None else None
        if names & spoken and not (value is not None and any(_quantity_name(k, quantities) for k in value.keys)):
            # it binds a name the finding speaks of (a dict that holds the finding's quantity is held to the entries
            # of that quantity whatever it is called): its replacement is taken out of the additions
            twin = next((n for n in news if _bound_names(n[2]) & names), None)
            if twin:
                news.remove(twin)
            continue
        twin = None
        if found is not None:
            twin = next((n for n in news if n[0] == found[0] and isinstance(n[2], (ast.Assign, ast.AnnAssign, ast.AugAssign))
                         and [ast.dump(t) for t in _targets(n[2])] == [ast.dump(t) for t in _targets(found[2])]), None)
        if twin:
            news.remove(twin)
        if found is None or not changes_only_quantity_entries(found[2], twin[2] if twin else None, quantities):
            out.append(text)
    bound = _containers(old, quantities)
    if issue.get("kind") == "quantity":
        # A finding that a result is missing: the one change that lists it is its own entry in a table of named entries
        # the code has (nothing else of the table changes: every other statement is held to the rules above).
        bound |= _registries(old)
    for where, dump, node in news:  # what is added and is no replacement of a statement that went
        if not _adds_quantity_entry(node, quantities, bound):
            out.append(f"{where or 'the module'}: added {dump[:60]}")
    return out


def issue_names(issue: dict[str, Any]) -> set[str]:
    """The code names a finding speaks of: its quantity and function, the parts of a dotted name, and in its wording only
    what reads as a name in code (quoted in backticks, or with an underscore or a digit in it), never a plain word such
    as "data" or "value" that the prose happens to use."""
    names: set[str] = set()
    for key in ("quantity", "function"):
        names |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(issue.get(key) or "")))
    texts = [str(issue.get(k) or "") for k in ("headline", "summary", "detail", "claim")]
    texts += [str(w) for w in issue.get("wordings") or []]
    for text in texts:
        for quoted in re.findall(r"`([^`]+)`", text):
            names |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", quoted))
        names |= {w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text) if "_" in w.strip("_") or re.search(r"\d", w)}
    return names


def outer_function(name: str, defs: Any) -> str:
    """The outermost function or method ``name`` (a qualified name) sits in, ``defs`` being the qualified names of a file's
    functions (:func:`_def_sources`): ``f`` for ``f.g``, ``C.m`` for the method ``C.m`` and for ``C.m.g`` (a class is not a
    function). ``name`` itself when no shorter prefix of it is a function."""
    parts = name.split(".")
    return next((p for p in (".".join(parts[:n]) for n in range(1, len(parts))) if p in defs), name)


def other_functions_changed(old: str, new: str, allowed: str) -> list[str]:
    """The functions and methods other than ``allowed`` (a qualified name) whose own text is not byte for byte what it was,
    or that are gone. A nested function counts as the function it sits in (:func:`outer_function`): a change to it, or to it
    and its outer function, is one change of that outer function, and a finding that names a nested function covers the
    function it sits in."""
    before, after = _def_sources(old), _def_sources(new)
    defs = set(before) | set(after)
    own = outer_function(allowed, defs) if allowed else ""
    return sorted({outer_function(name, defs) for name, text in before.items() if after.get(name) != text} - {own, ""})


def on_one_line(old: str, new: str, changed: list[str]) -> bool:
    """Whether one of the functions ``changed`` takes the values of all the others (:func:`reached_functions`, as for a
    finding that names a function): then they are one change of what that function gives. Before the repair and after it: a
    call the reply adds or takes out makes no line."""
    return any(set(changed) - {top} <= set(reached_functions(old, top)) & set(reached_functions(new, top)) for top in changed)


def outside_scope(old: str, new: str, issue: dict[str, Any]) -> str:
    """Why ``new``, as a whole, changes more of the file than a repair of ``issue`` may (``""``: it does not). A finding
    that names a function may change that function only (new helpers and imports aside: :func:`frame_changes`); one that
    names none may change one existing function, with the functions whose values flow into it (:func:`on_one_line`), and the
    module statements it speaks of (:func:`unspoken_frame_changes`).
    Moving what runs on import under a main guard is not a change (:func:`without_main_guard`)."""
    dotted = str(issue.get("function") or "")
    was, now = without_main_guard(old, new)
    if dotted and not dotted.startswith("<"):
        changed = other_functions_changed(old, new, dotted)
        if changed:
            return ("it changed " + ", ".join(f"`{n}`" for n in changed[:4])
                    + f", which the finding is not about (only `{dotted}` may change)")
        outside = frame_changes(was, now)
        if outside:
            return "it changed " + "; ".join(outside[:3]) + f", which the finding is not about (only `{dotted}` may change)"
        return ""
    # A finding that names no function (a quantity the results lack, a module-level value): the repair may add helpers and
    # change ONE existing function (and what computes the values it passes on: a result a run lacks is computed in one
    # function and returned by another), and may change an existing module- or class-level statement only when a name it binds
    # is one the finding speaks of, or when it is an entry of the finding's own quantity (a result dict built in one
    # module-level statement). Anything wider is not this finding's.
    changed = other_functions_changed(old, new, "")
    if len(changed) > 1 and not on_one_line(old, new, changed):
        return ("it changed " + ", ".join(f"`{n}`" for n in changed[:4])
                + "; a repair of a finding that names no function may change one existing function and the functions whose "
                "values flow into it")
    altered = unspoken_frame_changes(was, now, issue)
    if altered:
        return "it changed " + "; ".join(altered[:3]) + ", which the finding does not speak of"
    return ""


def _chunks(source: str) -> tuple[list[tuple[tuple[str, ...], str, str]], str] | None:
    """The top-level statements of ``source`` as ``(key, ast.dump, text)``, each text with the comment and blank lines
    before it, and the text after the last one; ``None`` when it does not parse or two statements share a line. The key
    pairs a statement with its changed version: a function or class by its name, an assignment by its targets."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    lines = source.splitlines(keepends=True)
    out: list[tuple[tuple[str, ...], str, str]] = []
    done = 0  # the lines already taken
    for node in tree.body:
        first = min([node.lineno, *[d.lineno for d in getattr(node, "decorator_list", [])]])
        last = node.end_lineno or node.lineno
        if first <= done:
            return None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            key: tuple[str, ...] = ("def", node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            key = ("set", *(ast.dump(t) for t in _targets(node)))
        else:
            key = ("statement", ast.dump(node))
        text = "".join(lines[done:last])
        if text and not text.endswith("\n"):
            text += "\n"
        out.append((key, ast.dump(node), text))
        done = last
    return out, "".join(lines[done:])


def put_back_outside(old: str, new: str, issue: dict[str, Any]) -> tuple[str | None, str]:
    """``(the file to try, what was put back)``: ``new`` with every change a repair of ``issue`` may not make put back as
    ``old`` has it, so the finding's own test decides on the rest (``""`` put back: ``new`` is within the finding as it
    is). Each change of a top-level statement (a function, a class, an assignment, any other statement; one added; one
    taken out) is judged alone by :func:`outside_scope`; the ones it allows are kept together, and the result is judged
    again as a whole. When anything is put back, a statement the reply took out is put back too (a reply within the
    rules as a whole, a removal they allow included, is kept as it is, as before). ``(None, why)`` when nothing within the finding is left,
    or when the changes cannot be told apart (the result as a whole is still outside, or the file cannot be cut into
    statements): the reply is refused as a whole, with today's reason."""
    why = outside_scope(old, new, issue)
    if not why:
        return new, ""
    a, b = _chunks(old), _chunks(new)
    if a is None or b is None:
        return None, why
    (olds, _), (news, new_tail) = a, b
    import difflib

    ops = difflib.SequenceMatcher(None, [d for _k, d, _t in olds], [d for _k, d, _t in news], autojunk=False).get_opcodes()
    # one unit per change: (index in old or None, index in new or None)
    units: list[tuple[int | None, int | None]] = []
    regions: list[tuple[str, range, range, dict[int, int]]] = []
    for tag, i1, i2, j1, j2 in ops:
        pairs: dict[int, int] = {}  # new index -> old index
        if tag != "equal":
            free = list(range(i1, i2))
            for j in range(j1, j2):
                if news[j][0][0] == "statement":
                    continue
                i = next((i for i in free if olds[i][0] == news[j][0]), None)
                if i is not None:
                    free.remove(i)
                    pairs[j] = i
            units += [(pairs.get(j), j) for j in range(j1, j2)] + [(i, None) for i in free]
        regions.append((tag, range(i1, i2), range(j1, j2), pairs))

    def build(kept: set[tuple[int | None, int | None]]) -> str:
        parts: list[str] = []
        for tag, old_range, new_range, pairs in regions:
            if tag == "equal":
                parts += [olds[i][2] for i in old_range]
                continue
            gone = set(pairs.values())
            parts += [olds[i][2] for i in old_range if i not in gone]  # taken out: always put back
            for j in new_range:
                i = pairs.get(j)
                if (i, j) in kept:
                    parts.append(news[j][2])
                elif i is not None:
                    parts.append(olds[i][2])
        return "".join(parts) + new_tail

    kept = {u for u in units if u[1] is not None and not outside_scope(old, build({u}), issue)}
    result = build(kept)
    if not kept or result == old or outside_scope(old, result, issue):
        return None, why
    try:
        ast.parse(result)
    except SyntaxError:
        return None, why
    return result, why


def target_file(issue: dict[str, Any], code_dir: Path) -> str:
    """The file an issue is repaired in: the one it names, else by what it is about (the simulation or the analysis, as
    :func:`core.code_review.files_for` decides). When FI writes the analysis (core/analysis_frame.py), an issue of the
    analysis is repaired in the study's ``derive.py``: ``experiment.py`` is FI's own and no repair edits it."""
    from . import analysis_frame as _analysis
    from . import code_review as _review

    if issue.get("file"):
        got = str(issue["file"])
    else:
        probe = {"kind": "logic" if issue.get("kind") == "logic" else str(issue.get("kinds", ["requirement"])[0]),
                 "file": "", "severity": issue.get("severity", "medium"), "headline": issue.get("headline", False)}
        got = next(iter(_review.files_for([probe], code_dir)), "")
    if got.replace("\\", "/").rsplit("/", 1)[-1] == _analysis.EXPERIMENT_FILE and _analysis.is_fis_file(Path(code_dir) / got) \
            and (Path(code_dir) / _analysis.DERIVE_FILE).is_file():
        return _analysis.DERIVE_FILE
    return got


def scope_function(issue: dict[str, Any], source: str) -> str:
    """The top-level function a repair is limited to, or ``""`` when the issue names none the file has."""
    name = str(issue.get("function") or "")
    if not name or name.startswith("<") or "." in name:
        return ""
    try:
        return name if name in _top_functions(ast.parse(source)) else ""
    except SyntaxError:
        return ""


def signatures(source: str, skip: str = "", also_skip: Iterable[str] = ()) -> str:
    """One line per top-level function of ``source`` (its ``def`` line): what the rest of the file offers."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "(the file does not parse)"
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name != skip and n.name not in also_skip:
            out.append(f"def {n.name}({', '.join(_steps._param_names(n))})")
    return "\n".join(out) or "(none)"


def function_source(source: str, name: str) -> str:
    try:
        node = _top_functions(ast.parse(source)).get(name)
    except SyntaxError:
        return ""
    return (ast.get_source_segment(source, node) or "") if node is not None else ""


def finding_block(issue: dict[str, Any], scrub: Callable[[str], str]) -> str:
    """The issue as the requests show them: each problem of it in full (where, what, why, how to fix), with the plan's values
    taken out."""
    body = scrub(str(issue.get("statement") or "")).strip()
    if not body:
        where = issue.get("where") or issue.get("file") or "not stated"
        body = "\n".join([f"Where: {where}", f"What is wrong: {scrub(str(issue.get('text') or ''))}",
                          f"Why it is wrong against the plan: {scrub(str(issue.get('why') or '')) or 'not stated'}",
                          f"How to fix it: {scrub(str(issue.get('fix') or '')) or 'not stated'}"])
    if issue.get("quantity"):
        body += f"\nThe quantity it concerns: {issue['quantity']}"
    return body


# --- the loop ----------------------------------------------------------------------------------------------------------


@dataclass
class Env:
    """What the loop needs from the engine. ``ask(prompt, who, kind)``: one request (``who`` is ``code`` for the model
    that writes the code, ``other`` for the other model; ``kind`` is ``test`` or ``repair``). ``run_tests(paths)`` runs test
    files on the code as it is. ``snapshot()`` gives ``{check: pass/fail/error}`` for the checks that must keep passing
    (the equation tests, every accepted finding test) and ``static()`` the fault count of each static check. ``keeps(old,
    new, rel)`` is the reason a changed file may not replace the old one (``""``: it may)."""

    root: Path
    code: Path
    record: dict[str, Any]
    save: Callable[[], None]
    ask: Callable[[str, str, str], Awaitable[str]]
    run_tests: Callable[[list[str]], Awaitable[dict[str, TestRun]]]
    snapshot: Callable[[], Awaitable[dict[str, str]]]
    static: Callable[[], dict[str, int]]
    keeps: Callable[[str, str, str], str]
    prompts: dict[str, string.Template]
    topic: str
    equations: str
    scrub: Callable[[str], str]
    log: Any
    #: Like ``run_tests``, a failing test also records what the study's code did (``TestRun.held``, :data:`CAPTURE`). Run once,
    #: after plain runs confirmed the failure, and used only to classify it; never to decide pass, fail or flakiness. ``None``
    #: when the caller cannot: the test is then judged by its failure alone.
    capture_tests: Callable[[list[str]], Awaitable[dict[str, TestRun]]] | None = None
    package: str = ""
    other: str = ""  # the name of the other model; empty when there is none
    code_model: str = ""
    on_accept: Callable[[str, str, str, dict[str, Any]], None] | None = None
    #: FI's small run of the simulation on the code as it is: ``""`` when it ran, else why not (a repair that breaks it is
    #: not kept); ``None`` when there is none to make.
    small_run: Callable[[], Awaitable[str]] | None = None
    #: What FI's small run gives for each result on the code as it is, ``{setting: {result: [value of each trial]}}`` (the
    #: run is made when the code changed since its record); ``None`` when there is no small run. A repair of a finding that a
    #: result is missing may not change the values of the results the small run gave before it (:func:`core.small_run.changed_results`).
    small_values: Callable[[], Awaitable[dict[str, dict[str, list[Any]]] | None]] | None = None
    #: The results the plan declares each run returns that no trial of FI's small run returned, on the code as it is
    #: (:func:`core.small_run.missing_outputs`); ``None`` when there is no small run or it did not run. This record, never a
    #: finding's words, says that a result is missing.
    small_missing: Callable[[], Awaitable[list[str] | None]] | None = None
    #: The results of ``small_values`` read earlier that have no number any more on the code as it is, with no reason given
    #: for it (:func:`core.small_run.lost_results`). A repair that leaves one is not kept.
    small_lost: Callable[[dict[str, dict[str, list[Any]]]], Awaitable[list[str]]] | None = None
    #: The analysis gate on the code as it is (core/pipeline_gate.py): ``""`` when the analysis still runs from start to end on
    #: the recorded results, else why not (the repair is not kept); ``None`` when there is no gate.
    gate: Callable[[], Awaitable[str]] | None = None
    #: FI's own run of the plan's known-answer checks on the code as it is: ``{check: {"passed": True/False/None, "value":
    #: number or None}}``; ``None`` when they cannot be run here (see :func:`answers_lost`).
    known_answers: Callable[[], Awaitable[dict[str, dict[str, Any]] | None]] | None = None
    #: For a search for the best design: the objective the study's entry gives on two designs FI picks, ``{"quantity": name,
    #: "values": [first, second]}``; ``None`` for a study without a search or when it could not be measured (see
    #: :func:`design_blind`).
    design_response: Callable[[], Awaitable[dict[str, Any] | None]] | None = None
    #: The code is a coding agent's: every finding a test showed in this pass is given to it at once, in place of a repair
    #: here (``Engine._findings_to_agent``, which ends the pass by raising while the agent has a round left). ``None``: the
    #: repairs are asked for here, one finding at a time.
    hand_over: Callable[[list[dict[str, Any]]], None] | None = None
    last_spend: Any = None  # (issue, kind) of the request :func:`spend` counted last, for :func:`refund`
    changed: list[str] = field(default_factory=list)
    baseline: dict[str, str] = field(default_factory=dict)
    baseline_static: dict[str, int] = field(default_factory=dict)
    #: What :attr:`known_answers` and :attr:`design_response` gave on the code immediately before the repair being tried:
    #: measured when a repair is about to be written and the value is ``None``, and replaced by what the last accepted
    #: repair was measured to give. When that measure was not available the value becomes ``None``, so the next repair is
    #: compared with a fresh measure of the code as it is, never with the code before the one accepted.
    baseline_answers: dict[str, dict[str, Any]] | None = None
    baseline_response: dict[str, Any] | None = None
    #: What the last :func:`_attempt` measured, for the record of the try (seconds, and the values compared).
    measured: dict[str, Any] = field(default_factory=dict)
    #: What went wrong while measuring (a measure that could not be made, a copy that could not be made or deleted): filled by
    #: the measures (the engine passes the same list to both), cleared at the start of each try, kept in ``measured``.
    notes: list[str] = field(default_factory=list)
    #: The known-answer checks the last :func:`_attempt` broke: met on the code as it is, and missed with a number after a
    #: repair that passes the finding's own test (:func:`_refuted`): ``{check: [value before, value after]}``.
    broken_answers: dict[str, list[Any]] = field(default_factory=dict)
    #: The files of that repair as FI measured it (path -> text), without what FI had put back of the model's reply.
    broken_edits: dict[str, str] = field(default_factory=dict)
    #: The files the last :func:`_attempt` took from the model's reply (path -> text; empty: it gave none), for
    #: :func:`keep_try`.
    tried: dict[str, str] = field(default_factory=dict)
    #: The model's last reply to a repair request as it came, kept with a refused try (:func:`keep_try`).
    last_reply: str = ""
    #: Why the first reply of the last :func:`_attempt` could not be placed at all (``""``: it could); it was asked once more.
    form: str = ""
    #: What the last :func:`_attempt` put back as the file had it, because the finding does not cover it (``outside_scope``).
    outside: list[str] = field(default_factory=list)
    #: The earlier tests the last :func:`_attempt` stopped keeping as guards because the model said the new test, not they,
    #: states the plan (:func:`_settle_dispute`); each with the reason and the model.
    dropped: list[dict[str, Any]] = field(default_factory=list)


def keep_try(env: "Env", issue: dict[str, Any], rel: str, number: int, accepted: bool, why: str) -> None:
    """Keep one repair try in ``code/``'s git history so a later change to the checks can be replayed on it: an accepted
    one is a commit on the branch (:func:`core.code_project.record_change`); a refused one is a commit of the model's file
    on the side reference ``refs/fi/refused/<finding id>-<try>`` (:func:`core.code_project.keep_refused`), the branch not
    moved. Never stops or changes the repair: a git failure is dropped."""
    try:
        from . import code_project as _project

        who = f"{issue.get('id')} ({issue.get('function') or 'no function'}; {issue.get('quantity') or 'no quantity'})"
        if accepted:
            _project.record_change(env.root, env.scrub(f"finding repair accepted: {who}"), category="fixed", log=env.log)
        elif env.tried or env.last_reply:
            extras = {"result.json": env.scrub(json.dumps({"path": "finding_repair", "finding": issue.get("id"),
                                                           "try": number, "reason": why, "form": env.form,
                                                           "outside_scope": list(env.outside)}))}
            if env.last_reply:
                extras["reply.txt"] = env.scrub(env.last_reply)
            _project.keep_refused(env.root, f"{issue.get('id')}-{number}", dict(env.tried),
                                  env.scrub(f"finding repair refused: {who}: {why[:300]}"), extras=extras, log=env.log)
    except Exception:  # noqa: BLE001 -- the record is a convenience; the repair goes on whatever happens to it
        pass


def _accepted(record: dict[str, Any]) -> list[str]:
    value = record.setdefault("accepted_tests", [])
    return value if isinstance(value, list) else []


def test_path(issue: dict[str, Any]) -> str:
    n = int(issue.get("tests") or 0)
    return (TEST_DIR / f"{issue['id']}_{n}.py").as_posix()


def spend(env: Env, issue: dict[str, Any], kind: str) -> bool:
    """Count one request on disk before it is made. ``False`` when the issue's bound for ``kind`` or the quest's is spent."""
    from . import code_review as _review

    caps = {"test": TEST_CALLS, "repair": REPAIR_CALLS, "other": OTHER_CALLS, "other_test": OTHER_CALLS,
            "dispute": DISPUTE_CALLS, "refute": REFUTE_CALLS}
    calls = issue.setdefault("calls", {"test": 0, "repair": 0, "other": 0})
    if int(env.record.get("finding_calls") or 0) >= _review.MAX_FINDING_CALLS or int(calls.get(kind) or 0) >= caps[kind]:
        return False
    calls[kind] = int(calls.get(kind) or 0) + 1
    env.record["finding_calls"] = int(env.record.get("finding_calls") or 0) + 1
    key = "test_calls" if kind in ("test", "other_test") else "repair_calls"
    env.record[key] = int(env.record.get(key) or 0) + 1
    env.save()
    env.last_spend = (issue, kind)
    return True


def refund(env: Env) -> None:
    """Give back the request :func:`spend` counted last: it was never answered (the model cannot be used), so a resumed
    quest must not start with one try fewer."""
    spent, env.last_spend = env.last_spend, None
    if not spent:
        return
    issue, kind = spent
    calls = issue.get("calls")
    if isinstance(calls, dict) and int(calls.get(kind) or 0) > 0:
        calls[kind] = int(calls[kind]) - 1
    key = "test_calls" if kind in ("test", "other_test") else "repair_calls"
    for name in ("finding_calls", key):
        env.record[name] = max(0, int(env.record.get(name) or 0) - 1)
    env.save()


class NotAsked(Exception):
    """A model call that failed (the provider gave an error, not an answer). It is no answer, so nothing is judged on it:
    the request counted for it is given back, the try is recorded as "not asked" and the finding stays open."""


def never_answered(record: dict[str, Any]) -> list[str]:
    """The ids of the findings still open only because the last request for them failed (``not_asked``): no model answered
    it, so nothing was shown about them either way and a later pass has to ask again."""
    return [str(i.get("id")) for i in _issues.open_issues(record)
            if i.get("not_asked") and i.get("outcome") in (_issues.OPEN, _issues.REOPENED) and not i.get("plan_conflict")]


async def _ask(env: Env, prompt: str, who: str, kind: str) -> str:
    try:
        reply = await env.ask(prompt, who, kind)
        env.last_spend = None  # answered: nothing to give back
        return reply
    except ProviderUnusable:
        refund(env)  # the request was counted before it was made and never answered: the quest stops, and a resume has it back
        raise
    except Exception as e:  # noqa: BLE001 -- _ModelAnswerProblem is the engine's to raise: it re-raises through ``ask``
        if type(e).__name__ == "_ModelAnswerProblem":
            raise
        env.log.warning("[code_review] a request for %s could not be made: %r; it is given back, not counted", kind, e)
        refund(env)  # never answered: the request is not spent
        raise NotAsked(f"the request could not be made ({type(e).__name__}: {str(e)[:200]})") from e


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _trial_metric_names(root: Path) -> set[str]:
    """Every name a trial returned, from FI's own record of the trials (``raw/trials.json``); empty before the first run."""
    try:
        data = json.loads((root / "raw" / "trials.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    cells = data.get("cells") if isinstance(data, dict) else None
    return {str(k) for cell in (cells if isinstance(cells, list) else []) if isinstance(cell, dict)
            for k in (cell.get("metrics") if isinstance(cell.get("metrics"), dict) else {})}


def declared_block(root: Path) -> str:
    """The names the plan declares, for the test writer: every result id with its role, the quantities derived from them, the
    values a run compares inside it, and, for a result that carries a true value and an interval, the coverage and bias FI counts
    from its own record of the trials. Read from the frozen plan under ``root``; ``(none stated)`` when it cannot be read."""
    from . import contract as _contract
    from . import frozen_protocol as _frozen

    try:
        protocol = _frozen.protocol_of(Path(root))
        if protocol is None:
            return "(none stated)"
        c = _contract.from_design({"protocol": protocol})
    except Exception:  # noqa: BLE001 -- a plan that cannot be read tells the writer nothing; the request is still made
        return "(none stated)"
    from . import analysis_frame as _frame

    # What a trial returns is read from FI's own record of the trials when there is one: the plan's ``returned`` flag is the
    # plan writer's word and is often "afterwards" for every result, estimates included. A result with a true value is the
    # estimate a trial gives, so it is returned whatever the flag says.
    recorded = _trial_metric_names(Path(root))
    afterwards = {r.id for r in c.results if r.returned == "afterwards" and r.id not in recorded
                  and not isinstance(r.known_value, dict)} | {d.id for d in c.derived if d.id not in recorded}
    returned = [f"`{r.id}` ({r.role})" for r in c.results if r.id not in afterwards]
    returned += [f"`{d.id}`" for d in c.derived if d.id in recorded]
    worked_out = [f"`{i}`" for i in sorted(afterwards)]
    inside = [str(k) for k in (protocol.get("in_each_run") or {})] if isinstance(protocol.get("in_each_run"), dict) else []
    ends = [str(n) for r in c.results if isinstance(r.known_value, dict) for n in
            [r.known_value.get("standard_error") or r.known_value.get("variance"), *(r.known_value.get("interval") or ())] if n]
    counted = list(_frame._known_values(protocol, c))  # an interval and a plain true value: the ones FI can count
    lines = ["Names the code's trial returns: " + (", ".join(returned) or "(none)")]
    if ends:
        lines.append("Also returned, for a result with a true value (its error and interval ends): "
                     + ", ".join(f"`{n}`" for n in dict.fromkeys(ends)))
    if worked_out:
        lines.append("Worked out after the trials by derive.py, not returned by the trial: " + ", ".join(worked_out))
    if inside:
        lines.append("Settings of the run, not returned values: " + ", ".join(f"`{i}`" for i in inside))
    if counted:
        lines.append("FI counts these itself from its record of the trials; the code does not return them, and a test reads them "
                     "through FI's table, not from a trial: " + ", ".join(f"`{i}_coverage`, `{i}_bias`" for i in counted) + ".")
    return "\n".join(lines)


def _test_prompt(env: Env, issue: dict[str, Any], rel: str, problem: str) -> str:
    source = _read(env.code / rel)
    scope = scope_function(issue, source)
    return env.prompts["code_finding_test"].substitute(
        topic=env.topic or "(not stated)", equations=env.equations, finding=finding_block(issue, env.scrub),
        file=rel, code=(f"### {rel} (the function `{scope}`)\n```python\n{function_source(source, scope)}\n```\n\n"
                        f"The rest of {rel} offers:\n{signatures(source, scope)}" if scope else
                        f"### {rel}\n```python\n{source.rstrip()}\n```"),
        modules=module_names(env.code, env.package), declared=declared_block(env.root),
        problem=problem or "(none: this is the first try)")


def _error_problem(detail: str) -> str:
    return (f"the test could not show anything: {detail}. It must FAIL BY AN ASSERTION about the values the code "
            "computes, on the current code; an exception in the test itself shows nothing.")


async def _study_failure(env: Env, issue: dict[str, Any], path: str, text: str) -> StudyFailure:
    """What a failing test is, once its failure is confirmed by plain runs (the only runs that decide pass, fail and
    flakiness): one more run that records what the study did (:attr:`Env.capture_tests`), used only for
    :func:`failure_from_study`. A recording that cannot be had (no way to record, it ran past its time, it errored or it did
    not fail) leaves the plain verdict as it is, is noted as ``capture_unavailable`` in the issue, and B1/B3 do not fire."""
    run = None
    if env.capture_tests is not None:
        try:
            run = (await env.capture_tests([path])).get(path)
        except Exception:  # noqa: BLE001 - a recording that cannot be made decides nothing
            run = None
    if run is None or run.status != "fail" or not isinstance(run.held, dict):
        if env.capture_tests is not None:
            issue["capture_unavailable"] = True
        return StudyFailure()
    issue.pop("capture_unavailable", None)
    return failure_from_study(text, run.held, study_modules(env.code))


async def ask_again(env: Env, issue: dict[str, Any], rel: str, error: TestRun) -> TestRun | None:
    """A shown issue's test now errors (in its own code or inside the program it called on made-up data): the code model is asked ONCE more, shown
    the error, for a test written as an assertion about the values the code computes, and it is run twice. Its
    ``TestRun``: ``fail`` (a failing assertion in both runs; the new test becomes the issue's test), ``pass``, or ``error``;
    ``None`` when it was asked before for this issue, or no test came back. What happened is kept in ``issue["asked_again"]``.
    Counted in the record's requests like every other; an error never stops anything."""
    if issue.get("asked_again"):
        return None
    issue["asked_again"] = {"error": error.detail[:300], "at": error.at, "outcome": "no test came back"}
    env.record["finding_calls"] = int(env.record.get("finding_calls") or 0) + 1
    env.record["test_calls"] = int(env.record.get("test_calls") or 0) + 1
    env.save()
    env.last_spend = None  # this request is counted above, not by spend(): only its own handler gives it back
    try:
        reply = await _ask(env, _test_prompt(env, issue, rel, _error_problem(error.detail)), "code", "test")
    except (ProviderUnusable, NotAsked) as e:
        issue.pop("asked_again", None)  # counted above, never answered: a resume (or the next pass) asks again
        for name in ("finding_calls", "test_calls"):
            env.record[name] = max(0, int(env.record.get(name) or 0) - 1)
        env.save()
        if isinstance(e, NotAsked):
            return None
        raise
    text = reply_test(reply)
    if not text:
        env.save()
        return None
    swallowed = swallowed_call(text)
    if swallowed:
        issue["asked_again"]["outcome"] = f"refused: {swallowed}"[:300]
        env.save()
        return None
    issue["tests"] = int(issue.get("tests") or 0) + 1
    while (env.root / test_path(issue)).exists():  # the test that errored is kept as it is
        issue["tests"] += 1
    path = test_path(issue)
    try:
        (env.root / path).parent.mkdir(parents=True, exist_ok=True)
        (env.root / path).write_text(text, encoding="utf-8")
    except OSError as e:
        issue["asked_again"]["outcome"] = f"the test could not be written: {e!r}"[:200]
        env.save()
        return None
    first = (await env.run_tests([path])).get(path) or TestRun("error", "not run")
    run = first
    if first.status == "fail":
        second = (await env.run_tests([path])).get(path) or TestRun("error", "not run")
        run = second if second.status != "fail" else first
        if second.status == "fail":
            run = second
            if (why := await _study_failure(env, issue["asked_again"], path, text)).kind == NO_STUDY_CALL:
                # its assertion failed on the test's own input: it shows nothing about the study
                issue["asked_again"].update(test=path, outcome="refused: " + why.why, detail=run.detail[:300], at=run.at or error.at)
                env.save()
                return None
    issue["asked_again"].update(test=path, outcome=run.status, detail=run.detail[:300], at=run.at or error.at)
    if run.status == "fail":
        issue.update(test=path, failure=run.detail[:300], failure_kind=_issues.ASSERTION, assertion=run.line[:200],
                     assertion_at=run.at)
    env.save()
    return run


@dataclass
class _Tries:
    """What the tries of one model's tests for an issue amounted to (:func:`_judge_reply`)."""

    detail: str = ""  # what the next request says went wrong with the last test
    last: str = "no usable test could be made"
    errored: int = 0  # tests that ran and errored
    ran: bool = False  # a test that ran to a pass or a failing assertion
    passed: bool = False  # a test ran and passed on the current code


async def _judge_reply(env: Env, issue: dict[str, Any], rel: str, reply: str, tries: _Tries, who: str) -> str:
    """The one place a reply to a test request is judged, whichever model wrote it (``who``: ``code`` or ``other``). Returns
    ``shown`` (the test fails by an assertion on two runs, and the study's code was called: the issue is demonstrated and the
    test kept, with the model that wrote it), ``passes`` (it passes on the current code), ``again`` (nothing was shown; another
    request may follow, with ``tries.detail``) or ``stop`` (nothing was shown and no more are made)."""
    text = reply_test(reply)
    if not text:
        tries.detail = "the reply held no Python test: answer with one fenced block that defines a function `test_...`"
        tries.last = "the reply held no test"
        return "again"
    swallowed = swallowed_call(text)
    if swallowed:
        # not run: asked for once more with the reason, and a second such test ends the tries
        tries.last = swallowed
        if issue.get("swallowed"):
            return "stop"
        issue["swallowed"] = True
        tries.detail = swallowed
        return "again"
    issue["tests"] = int(issue.get("tests") or 0) + 1
    path = test_path(issue)
    full = env.root / path
    try:
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(text, encoding="utf-8")
    except OSError as e:
        env.log.warning("[code_review] could not write the test for %s: %r", issue["id"], e)
        return "stop"
    first = (await env.run_tests([path])).get(path) or TestRun("error", "not run")
    if first.status == "pass":
        tries.passed = tries.ran = True
        return "passes"
    if first.status == "fail":
        tries.ran = True
        second = (await env.run_tests([path])).get(path) or TestRun("error", "not run")
        if second.status == "fail":
            why = await _study_failure(env, issue, path, text)
            if why.kind == NO_STUDY_CALL:
                # the assertion failed on the test's own input, before the study returned anything: no proof. Asked for
                # once more with the reason, and a second such test ends the tries
                tries.last = why.why
                if issue.get("no_study_call"):
                    return "stop"
                issue["no_study_call"] = True
                tries.detail = (why.why + ". Call the study's code and assert on the values it returns (what you assert on "
                                "must come from a call into the code)")
                return "again"
            # Only a test's own assertion about values shows a fault; what failed is kept, for the gate after the run.
            issue.update(demonstrated=True, test=path, failure=first.detail[:300], failure_kind=_issues.ASSERTION,
                         assertion=first.line[:200], assertion_at=first.at,
                         shown_by=(env.other if who == "other" else env.code_model) or who, shown_by_role=who)
            if why.kind == NAME_NOT_GIVEN:
                # it looks for an output the study does not give: the gate places it as a part not done (core/shown_reach.py)
                issue["absent_output"] = why.names[:8]
            else:
                issue.pop("absent_output", None)
            env.save()
            return "shown"
        tries.detail = "the test did not fail on a second run, so it is not deterministic: fix the seeds and make it assert one thing"
        tries.last = tries.detail
        return "again"
    # An error shows nothing, wherever it was raised: a test that calls the code on made-up data (a stub, a fixture)
    # and crashes inside it is a fact about the test, never about the study's run. Where it was raised is kept in
    # ``errors``; the test is not kept and another is asked for, within the bound.
    tries.errored += 1
    issue["errors"] = [*(issue.get("errors") or [])[-2:],
                       {"test": path, "kind": first.kind, "place": first.place, "at": first.at,
                        "detail": first.detail[:300]}]
    tries.detail = _error_problem(first.detail)
    tries.last = first.detail
    return "again"


async def _ask_test(env: Env, issue: dict[str, Any], prompt: str, who: str, kind: str) -> str:
    try:
        return await _ask(env, prompt, who, "test")
    except NotAsked as e:
        # no answer: nothing is shown either way, the request is given back and the finding stays as it was
        # (raised again: a caller must not read it as "not demonstrated")
        issue["not_asked"] = {"kind": kind, "why": str(e)[:300]}
        env.save()
        raise


async def demonstrate(env: Env, issue: dict[str, Any], rel: str) -> bool:
    """Ask for a test that fails on the current code because of the finding, and run it. ``True`` when it fails by an
    assertion on two runs (the issue is demonstrated and the test kept, with the model that wrote it); otherwise the issue is
    ``not demonstrated``. When the code model's tries end without showing it, the other model configured for review is asked
    ONCE, with the same request and the same rules (none when there is no other model: ``env.other`` is empty when it is the
    code model); a small model's test that passes, errors or is refused is not proof that the finding is false."""
    from . import code_review as _review

    if issue.get("refuted_by"):  # judged not to be a fault (:func:`_refuted`)
        return False
    tries = _Tries()
    version = _review.version(env.code)
    # a resume goes on with the other model when the code model's tries on this version of the code are over: asked again
    # it could show the finding after a test of its own that passed
    while issue.get("code_tries_over") != version and spend(env, issue, "test"):
        reply = await _ask_test(env, issue, _test_prompt(env, issue, rel, tries.detail), "code", "test")
        verdict = await _judge_reply(env, issue, rel, reply, tries, "code")
        if verdict == "shown":
            return True
        if verdict in ("passes", "stop"):
            break
    issue["code_tries_over"] = version
    env.save()
    if env.other and spend(env, issue, "other_test"):
        reply = await _ask_test(env, issue, _test_prompt(env, issue, rel, ""), "other", "other_test")
        second = _Tries()
        verdict = await _judge_reply(env, issue, rel, reply, second, "other")
        if verdict == "shown":
            return True
        issue["other_test"] = {"model": env.other, "outcome": "passes on the current code" if second.passed else second.last[:200]}
        # what both models' tests amounted to is what the record says (a test of the other model that ran is a test that ran)
        tries.errored += second.errored
        tries.ran = tries.ran or second.ran
        tries.passed = tries.passed or second.passed
    # ``errored_only``: every test that ran errored (none passed, none failed by an assertion): nothing was shown either way.
    issue.update(demonstrated=False, outcome=_issues.NOT_DEMONSTRATED, errored_only=bool(tries.errored) and not tries.ran,
                 reason=("the test written for this finding passes on the current code" if tries.passed
                         else f"no test showed it ({tries.last[:160]})"))
    env.save()
    return False


def module_names(code: Path, package: str) -> str:
    """How a test imports the code: the scripts by file name, the package's model by its dotted name."""
    names = [f"`import {n[:-3]}`" for n in ("simulate.py", "experiment.py") if (code / n).is_file()]
    if package:
        names.append(f"`from {package} import model`")
    return ", ".join(names) or "(none)"


def _callers_block(env: Env, callers: dict[str, set[str]]) -> str:
    """The functions that call the one being repaired, shown so a repair that adds a parameter can pass it on."""
    parts = []
    for other, names in sorted(callers.items()):
        source = _read(env.code / other)
        for name in sorted(names):
            parts.append(f"### {other} (the function `{name}`, which calls it)\n```python\n{function_source(source, name)}\n```")
    return "\n\n".join(parts[:4])


def _shown(value: Any) -> str:
    return "no number" if not isinstance(value, (int, float)) or isinstance(value, bool) else f"{value:.6g}"


def answers_lost(before: dict[str, dict[str, Any]] | None, after: dict[str, dict[str, Any]] | None) -> list[str]:
    """The known-answer checks a repair broke: the ones that passed on the code before it and do not on the code after it,
    each as one sentence naming the check and the value it now measures. A check that did not pass before (it failed, or could not be
    decided) is never held against the repair, and neither is one the run did not report at all."""
    if not before or not after:
        return []
    out: list[str] = []
    for name, was in before.items():
        now = after.get(name)
        if was.get("passed") is not True or now is None:
            continue
        if now.get("passed") is False or (now.get("passed") is None and not now.get("undecided")):
            # What the check measured before is its expected value to within the tolerance: kept out of this sentence, which
            # the next try of the code model is shown (both values are in the record of the try, ``measured``)
            out.append(f"the known-answer check `{name}` passed before the repair and "
                       + (f"fails after it (measured {_shown(now.get('value'))})" if now.get("value") is not None
                          else "could not be measured after it"))
    return out


def _same_number(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= 1e-9 * max(abs(float(a)), abs(float(b)))


def _compared(numbers: Any) -> dict[str, bool]:
    """For each path (``m[1].left``) the entry returned a number at on both designs, finite on both: whether the two designs
    gave different numbers there. A path only one design has (a list of another length, another key) and a path with a number
    that is not finite (NaN, an infinity) are not here: they are not evidence either way (two designs that both give NaN have
    not been shown to give one answer, and a longer list is not a different answer by itself)."""
    if not isinstance(numbers, list) or len(numbers) != 2 or not all(isinstance(n, dict) for n in numbers):
        return {}
    first, second = numbers
    out: dict[str, bool] = {}
    for path in sorted(set(first) & set(second)):
        a, b = first[path], second[path]
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b)):
            continue
        out[path] = not _same_number(a, b)
    return out


def _differ(numbers: Any) -> list[str]:
    """The names (see :func:`_compared`) whose numbers differ between the two designs."""
    return [n for n, differs in _compared(numbers).items() if differs]


def _count(numbers: Any) -> str:
    done = _compared(numbers)
    return f"{sum(done.values())} of {len(done)} compared"


def design_blind(before: dict[str, Any] | None, after: dict[str, Any] | None) -> str:
    """Why a repair is refused for what it did to a search for the best design, else ``""``: a number the study's entry
    returned finite on both designs differed between them before the repair, and after it the entry returns at least one such
    number and none of them differs (the code no longer depends on the design, so a search over it finds nothing). The test
    is on every such number, not on the objective alone: an objective that is flat on most designs
    (zero outside a small region) says nothing of a design it does not reach. A number that is not finite is not evidence
    either way. The same on both before is a property of the code, not of the repair: never a reason to refuse."""
    if not before or not after:
        return ""
    was, now = _compared(before.get("numbers")), _compared(after.get("numbers"))
    shown = [n for n, differs in was.items() if differs]
    if not shown or not now or any(now.values()):  # no difference before, nothing finite to compare after, or still different
        return ""
    a, b = before.get("values") or [], after.get("values") or []
    return (f"after it the study's entry returns the same numbers on two different designs ({len(shown)} of its values "
            f"differed between them before; the objective `{after.get('quantity')}` was {_shown(a[0] if a else None)} and "
            f"{_shown(a[1] if len(a) > 1 else None)}, and is {_shown(b[0] if b else None)} on both now): the repair made "
            "the study blind to the design")


async def _measure_behaviour(env: Env, which: str) -> Any:
    """One of FI's own measures of the code as it is (``known_answers`` or ``design_response``); ``None`` when there is none
    or it could not be made (a measure that cannot be made judges nothing, and never stops a repair)."""
    hook = getattr(env, which)
    if hook is None:
        return None
    try:
        return await hook()
    except Exception as e:  # noqa: BLE001
        env.log.warning("[code_review] %s could not be measured on the code (%r); not judged", which, e)
        env.notes.append(f"{which} could not be measured: {e!r}"[:300])
        return None


def _form_of_whole(reply: str, rel: str) -> str:
    """Why a reply asked for the whole file gives none FI can place: there is no block whose first line is ``# file: <rel>``
    that parses."""
    from .code_review import _FILE_LINE

    if not (reply or "").strip():
        return "the reply was empty"
    if not _FENCE.search(reply):
        return f"the reply held no fenced block whose first line is `# file: {rel}`"
    for m in _FENCE.finditer(reply):
        lines = [line for line in m.group(1).splitlines() if line.strip()]
        if lines and _FILE_LINE.match(lines[0]):
            try:
                ast.parse(m.group(1))
            except SyntaxError as e:
                return f"its block for the file is not valid Python ({e.msg}, line {e.lineno})"
    return "the reply held no whole file"


def _place(env: Env, issue: dict[str, Any], rel: str, old: str, scope: str, reply: str, callers: dict[str, set[str]],
           reach: list[str]) -> tuple[str | None, list[str], str, dict[str, tuple[str, str]], str]:
    """Where the reply's code goes: ``(the new text of rel or None, the names it changed, why not, the edits of the other
    files, the fault of the reply's form)``. ``form`` is not empty only when nothing of the reply can be placed at all
    (:func:`_attempt` then asks once more). What the reply changes beyond the finding is put back as the file had it and
    named in ``env.outside``; the finding's own test then decides on the rest.

    - A finding about one function: the reply's functions are spliced (:func:`splice`) within the function, the ones it
      reaches and its callers. Anything else in the reply (another function of the file, a module-level statement) is
      outside a function's repair, so it is not put in, and is named.
    - A finding that names no function: a whole file (a block whose first line is ``# file: <rel>``) is taken; else the
      reply's functions are spliced in, unless the reply also holds statements outside functions: those can be judged
      only in the whole file, so such a reply without one is a fault of its form, never a silent loss. The scope rules
      (:func:`outside_scope`) then run on the result; a change outside them is put back (:func:`put_back_outside`)."""
    from . import code_review as _review

    edits: dict[str, tuple[str, str]] = {}
    form: list[str] = []
    left: list[str] = []
    if scope:
        main, marked = file_blocks(reply)
        mine_too = callers.get(rel, set())
        skipped: list[str] = []
        # a changed signature must bind every use of the function in the other files too, as they are now: every file
        # that can use it (an import under another name, a use as a value, a star import), not only those that call it by name
        others = project_files_using(env.code, rel, {scope, *reach, *mine_too})
        block = main or marked.get(rel, "")
        old = mended(old, block)[0]
        new, names, why = splice(old, f"```python\n{block}\n```", {scope, *reach, *mine_too}, skipped,
                                 elsewhere=[(c, _read_or_none(env.code / c)) for c in others], module=Path(rel).stem,
                                 unspliced=left, form=form)
        if form and not (reply or "").strip():
            form = ["the reply was empty"]
        env.tried = {rel: new} if new is not None else {}  # the model's files as they came, kept even when refused
        changed_too = _changed_definitions(old, block, skipped)
        if changed_too:
            env.log.warning("[code_review] %s: the reply also defined %s, which `%s` does not reach; not used",
                            issue.get("id"), ", ".join(f"`{n}`" for n in changed_too), scope)
        if new is not None:
            env.outside += [f"`{n}`" for n in changed_too] + left
        for other, text in marked.items():
            if new is None or other == rel:
                continue
            target = next((c for c in callers if c == other or Path(c).name == Path(other).name), None)
            if target is None:
                env.log.warning("[code_review] %s: the reply also changed %s, which does not call `%s`; not used",
                                issue.get("id"), other, scope)
                continue
            # no `elsewhere`: FI does not hold the uses of this caller, so it keeps its parameters
            before = _read(env.code / target)
            changed, done, why_not = splice(before, f"```python\n{text}\n```", set(callers[target]), [])
            if changed is None:
                new, why = None, f"its change to {target}: {why_not}"
            elif changed != before:
                edits[target] = (before, changed)
                env.tried[target] = changed
                names = [*names, *(f"{target}:{n}" for n in done)]
        return new, names, why, edits, (form[0] if form and new is None else "")
    new = _review.parse_files(reply, [rel]).get(rel)
    names, why = [rel], ""
    if not new:
        main, marked = file_blocks(reply)
        spliced, _done, why = splice(old, f"```python\n{main or marked.get(rel, '')}\n```", None, None,
                                     unspliced=left, form=form)
        if spliced is not None and left:
            # what is outside the functions can be judged only in the whole file: never spliced without it
            return None, [], "", edits, ("it held statements outside functions (" + "; ".join(left[:3])
                                          + f") but no whole file: FI places only whole functions, or the whole file whose "
                                          f"first line is `# file: {rel}`")
        if spliced is None:
            if form:
                return None, [], why, edits, (_form_of_whole(reply, rel) + f", and {form[0]}")
            return None, [], why, edits, ""
        new = spliced
    old = mended(old, new)[0]
    env.tried = {rel: new}  # the model's file as it came (or with its functions put in), kept even when a check refuses it
    kept, outside = put_back_outside(old, new, issue)
    if kept is None:
        return None, names, outside, edits, ""
    if outside:
        env.outside.append(outside)
        env.log.info("[code_review] %s: FI put back what the reply changed outside the finding (%s); its test decides "
                     "on the rest", issue.get("id"), outside[:200])
    new = kept
    return new, names, why, edits, ""


def _changed_definitions(old: str, block: str, names: list[str]) -> list[str]:
    """Of ``names`` (functions a reply defined that the splice did not take), the ones whose text differs from the file's:
    a function sent back as it was is no change."""
    try:
        mine, theirs = _top_functions(ast.parse(old)), _top_functions(ast.parse(block))
    except SyntaxError:
        return list(names)
    return [n for n in names if n not in mine or n not in theirs or ast.dump(mine[n]) != ast.dump(theirs[n])]


async def _attempt(env: Env, issue: dict[str, Any], rel: str, who: str, detail: str) -> tuple[bool, str]:
    """One repair request and its checks. ``(accepted, why not)``; a rejected change is undone, in every file it touched.

    A repair of one function may add parameters after its own (each with a default value) and change the functions that
    call it directly, in any file of the code, to pass them on (:func:`params_kept`, :func:`direct_callers`); a repair of a
    whole file may move statements that run when the file is imported under an ``if __name__ == "__main__":`` block
    (:func:`without_main_guard`). It is accepted only when the finding's own test passes, every check that passed before
    still passes, no static check finds more faults, and FI's small run of the simulation still runs when it ran before the repair (``env.small_run``).

    One earlier finding's test that fails on a repair that passes every other check is not a refusal by itself: it is held
    back, and only when the repair has passed everything else is the model asked which of the two tests states the plan
    (:func:`_settle_dispute`)."""
    path = env.code / rel
    old = _read(path)
    scope = scope_function(issue, old)
    test = issue.get("test") or ""
    failure = issue.get("failure") or ""
    callers = direct_callers(env.code, rel, scope) if scope else {}
    shown = _callers_block(env, callers)
    reach = reached_functions(old, scope) if scope else []
    reach_block = "".join(f"\n\n### {rel} (the function `{n}`, which `{scope}` reaches by calls)\n```python\n"
                          f"{function_source(old, n)}\n```" for n in reach)
    may = (f"You may change `{scope}`" + (" and, where the fix is there, " + ", ".join(f"`{n}`" for n in reach)
                                          + " (each with the same parameters or more with defaults)" if reach else "") + ". ")
    code_block = (f"### {rel} (the function `{scope}`)\n```python\n{function_source(old, scope)}\n```{reach_block}\n\n{may}"
                  f"The rest of {rel} offers (do not change these):\n{signatures(old, scope, reach)}"
                  + (f"\n\nIt is called by:\n\n{shown}" if shown else "")
                  if scope else f"### {rel}\n```python\n{old.rstrip()}\n```")
    how = ("Reply with ONE fenced Python block holding the corrected function(s) (only ones named above as yours to change), each whole, with the same names and "
           "parameters (you may add small helper functions and import lines). If the fix needs a value the function is not "
           "given, add it as a parameter AFTER the existing ones, with a default value, and change each function that "
           "calls it (shown above) to pass it: that function whole, in its own fenced block whose first line is "
           "`# file: <its path>`." if scope else
           f"Reply with ONE fenced Python block whose first line is `# file: {rel}` and that holds the whole corrected file. "
           "If importing the file runs the study, you may put what runs it under `if __name__ == \"__main__\":`.")
    framed = _skeleton.has_frame(old)

    def request(problem: str) -> str:
        prompt = env.prompts["code_review_repair"].substitute(
            topic=env.topic or "(not stated)", equations=env.equations, finding=finding_block(issue, env.scrub),
            test=_read(env.root / test) if test else "(none)", failure=failure or "(none)", code=code_block,
            package=env.package or "(none)", how=how, problem=problem,
            declared=declared_block(env.root))
        if framed:  # the handling of the pilot and the seed is in FI's frame, which a repair keeps as it is
            prompt = prompt.replace(", the handling of `FI_PILOT` and `FI_REPLICATE_SEED`, and the final `RESULT_JSON: {...}` line.",
                                    " and the frame.")
        return _skeleton.repair_note(old, whole=not scope) + prompt

    slot = env.last_spend  # the request this try was counted as (None: the caller counts it)
    env.form, env.outside, env.last_reply = "", [], ""
    reply = await _ask(env, request(detail or "(none: this is the first try)"), who, "repair")
    env.last_reply = reply
    new, names, why, edits, form = _place(env, issue, rel, old, scope, reply, callers, reach)
    if form:
        # A reply that cannot be placed at all is a fault of its form, not a judged repair: asked once more inside the same
        # request (no request is counted for it), told what was wrong and how to answer. A second such reply is the answer.
        env.form = form
        env.log.info("[code_review] %s: the reply could not be placed (%s); asked once more in the same request",
                     issue.get("id"), form[:160])
        env.last_spend = slot  # a failed call here gives the request back, as for the first call
        again = (f"FI could not use your last reply: {form}. " + how
                 + (f" (Before that: {detail})" if detail else ""))
        reply = await _ask(env, request(again), who, "repair")
        env.last_reply = reply
        new, names, why, edits, form = _place(env, issue, rel, old, scope, reply, callers, reach)
        if form:
            why = f"twice the reply could not be placed: {form}"
    if new is None or not new.strip():
        return False, why or "the reply held no usable code"
    new = _skeleton.without_raise(new)
    if new != old:
        edits[rel] = (old, new)
    if not edits:
        return False, "the reply changed nothing"
    if scope:
        # a function that calls the repaired one may change only the arguments of that call
        for target, (before, after_text) in edits.items():
            problem = caller_edit_problem(before, after_text, set(callers.get(target) or ()) - {scope}, scope)
            if problem:
                return False, problem if target == rel else f"its change to {target}: {problem}"
    if scope and rel in edits:
        final = {c: (edits[c][1] if c in edits else _read(env.code / c)) for c in callers}
        unpassed = unpassed_params(function_source(old, scope), function_source(edits[rel][1], scope), scope, final,
                                   callers)
        if unpassed:
            return False, unpassed
    if scope and rel in edits:
        # a changed function the scope function reaches: every function that calls it, in any file, as the repair leaves the
        # code (the reply's own new callers included), must pass on a parameter the repair added
        staged = {t: after_text for t, (_b, after_text) in edits.items()}
        for changed in [n for n in names if n in reach]:
            its = direct_callers(env.code, rel, changed, staged)
            final = {c: (staged[c] if c in staged else _read(env.code / c)) for c in its}
            unpassed = unpassed_params(function_source(old, changed), function_source(edits[rel][1], changed), changed,
                                       final, its)
            if unpassed:
                return False, unpassed
    for target, (before, after_text) in edits.items():
        problem = (_skeleton.repair_problem(before, after_text, target)
                   or env.keeps(mended(before, after_text)[0], after_text, target))
        if problem:
            return False, problem if target == rel else f"its change to {target}: {problem}"

    def put_back() -> None:
        for target, (before, _a) in edits.items():
            (env.code / target).write_text(before, encoding="utf-8")

    # on the code as it is, before this repair is written
    env.notes.clear()
    if env.baseline_answers is None:
        env.baseline_answers = await _measure_behaviour(env, "known_answers")
    if env.baseline_response is None:
        env.baseline_response = await _measure_behaviour(env, "design_response")
    env.measured = {}
    # A finding that a result is missing, by FI's own record: its small run of the code as it is got no value of a result
    # the plan declares each run returns, and the finding names that result. Only then are the other results held to the
    # values they had. A finding about a result the code already returns is about that result's value, which its repair
    # must change, and with it every result computed from it.
    own = _quantity_keys(issue)
    absent: list[str] = []
    if env.small_values is not None and env.small_missing is not None and issue.get("kind") == "quantity" and own:
        absent = [n for n in (await env.small_missing()) or [] if _issues.norm(n) in own]
    held = bool(absent)
    values_before = (await env.small_values()) if env.small_values is not None else None
    # The small run on the code as it is: a repair answers for the run only when the run was good before it. A run that
    # already failed stays the small run's own finding, whatever this repair does.
    ran_before = env.small_run is None or not await env.small_run()
    answers: dict[str, dict[str, Any]] | None = None
    response: dict[str, Any] | None = None
    held_back = ""  # the one earlier finding's test the repair broke, while every other check is still to be passed
    env.dropped = []

    # A static check finds nothing in a file Python cannot read: what the mended file shows was there before the repair.
    static_before = env.baseline_static
    was = {target: mended(before, after_text)[0] for target, (before, after_text) in edits.items()}
    if any(was[target] != before for target, (before, _a) in edits.items()):
        try:
            for target, text in was.items():
                (env.code / target).write_text(text, encoding="utf-8")
            static_before = env.static()
        finally:
            put_back()

    try:
        for target, (_b, after_text) in edits.items():
            (env.code / target).write_text(after_text, encoding="utf-8")
        mine = (await env.run_tests([test])).get(test) or TestRun("error", "not run")
        if mine.status != "pass":
            raise _Rejected("the finding's own test still fails: " + (mine.detail or mine.status))
        after = await env.snapshot()
        broke = regressions(env.baseline, after)
        if broke:
            if not (len(broke) == 1 and broke[0].startswith("finding:") and "code_finding_dispute" in env.prompts):
                raise _Rejected("it broke checks that passed before: " + ", ".join(broke[:4]))
            held_back = broke[0]
        more = worse_static(static_before, env.static())
        if more:
            raise _Rejected("it added faults to the static checks: " + ", ".join(more))
        if env.small_run is not None and ran_before:
            stopped = await env.small_run()
            if stopped:
                raise _Rejected("FI's small run of the simulation no longer runs: " + stopped)
            # A repair may move any result, and may find that one does not exist; a result that is simply gone is lost to
            # the study.
            gone = await env.small_lost(values_before) if values_before and env.small_lost is not None else []
            if gone:
                raise _Rejected("after it FI's small run gives no number for " + ", ".join(f"`{n}`" for n in gone[:4])
                                + ", which had one in the same setting before, and the code does not say why")
        kept = {key for key, names in (values_before or {}).items() if names}  # the settings that hold a value to keep
        if held and kept:
            values_after = (await env.small_values()) or {}  # type: ignore[misc]
            if not kept & set(values_after):  # nothing to compare with is not "unchanged"
                raise _Rejected("FI's small run gave values before this repair and gives none in the same settings on the "
                                "repaired code, so it cannot show that the results the finding is not about kept theirs")
            moved = _small.changed_results(values_before, values_after)
            if moved:
                raise _Rejected("it changed " + ", ".join(f"`{n}`" for n in moved[:4]) + " in FI's small run, which the "
                                "finding is not about (the finding is that " + ", ".join(f"`{n}`" for n in absent[:4])
                                + " is missing)")
        if env.gate is not None:
            if refused := await env.gate():
                raise _Rejected(refused)
        began = time.monotonic()
        answers = await _measure_behaviour(env, "known_answers")
        response = await _measure_behaviour(env, "design_response")
        lost = answers_lost(env.baseline_answers, answers)
        blind = design_blind(env.baseline_response, response)
        if answers or response or env.notes:
            env.measured = {"seconds": round(time.monotonic() - began, 1)}
            if env.notes:  # a measure that was unavailable is undecided, and said
                env.measured["not_measured"] = list(env.notes)
            if answers:
                env.measured["known_answers"] = {n: [(env.baseline_answers or {}).get(n, {}).get("value"), a.get("value")]
                                                 for n, a in answers.items()}
                undecided = sorted(n for n, a in answers.items() if a.get("undecided") and a.get("passed") is None
                                   and (env.baseline_answers or {}).get(n, {}).get("passed") is True)
                if undecided:  # not measured after the repair (cut off by the clock): neither held against it nor counted for it
                    env.measured["not_decided"] = {n: str(answers[n].get("not_run") or "the trials could not decide it")[:160]
                                                   for n in undecided}
                    env.log.warning("[code_review] %s: known-answer check(s) %s could not be decided after this repair "
                                    "(%s); they are not held against it", issue.get("id"), ", ".join(undecided),
                                    "; ".join(env.measured["not_decided"].values()))
            if response:
                env.measured["design_response"] = {
                    "objective_before": (env.baseline_response or {}).get("values"), "objective_after": response.get("values"),
                    "values_that_differ_before": _count((env.baseline_response or {}).get("numbers")),
                    "values_that_differ_after": _count(response.get("numbers"))}
            env.log.info("[code_review] %s: the known-answer and design checks of this repair took %.0f s",
                         issue.get("id"), env.measured["seconds"])
            if env.notes:
                env.log.warning("[code_review] %s: not measured or not cleaned up: %s", issue.get("id"), "; ".join(env.notes))
        if env.baseline_response and _compared(env.baseline_response.get("numbers")) and not _differ(
                env.baseline_response.get("numbers")):
            env.log.info("[code_review] the study's entry returns the same numbers on two different designs in the code as it "
                         "is (a property of the code, not of this repair): a search over the design finds nothing")
        if lost:
            # A check with no number after the repair, or cut off by the clock, says nothing about the finding.
            env.broken_answers = {n: [was.get("value"), answers[n]["value"]] for n, was in (env.baseline_answers or {}).items()
                                  if was.get("passed") is True and (answers or {}).get(n, {}).get("passed") is False
                                  and answers[n].get("value") is not None}
            env.broken_edits = {target: after_text for target, (_b, after_text) in edits.items()}
            raise _Rejected("it broke known-answer checks that passed before: " + "; ".join(lost[:3]))
        if blind:
            raise _Rejected(blind)
        if held_back:
            after = await _settle_dispute(env, issue, held_back, rel, edits, after)
    except _Rejected as e:
        put_back()
        if env.outside:  # the next ask is told what FI left out, in case the repair needed it
            return False, f"{e}; FI put back what the finding does not cover: " + "; ".join(env.outside)[:300]
        return False, str(e)
    except BaseException:
        put_back()
        raise
    if env.on_accept is not None:
        for target, (before, after_text) in edits.items():
            env.on_accept(target, before, after_text, issue)
    env.baseline = {**after, f"finding:{test}": "pass"}
    env.baseline_static = env.static()
    env.baseline_answers, env.baseline_response = answers, response  # None: measured fresh before the next repair
    if test not in _accepted(env.record):
        _accepted(env.record).append(test)
    for target in edits:
        if target not in env.changed:
            env.changed.append(target)
    issue["touched"] = names
    return True, ""


class _Rejected(Exception):
    pass


#: The most characters of the plan a dispute question shows. The plan is shown whole or the question is not asked: nothing
#: is cut, so the line that decides the case can never be dropped without a trace. Past the bound the repair stays refused.
DISPUTE_PLAN_LIMIT = 80000
#: The same rule for each of the two tests and for what the repair changed: an edit left out of the question cannot be judged.
DISPUTE_PART_LIMIT = 24000


def _plain(value: Any, indent: str = "") -> list[str]:
    """``value`` (nested mappings and lists of text) as plain lines, each text as written (no quoting, no folding)."""
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if item in (None, "", [], {}):
                continue
            if isinstance(item, (dict, list)):
                lines += [f"{indent}{key}:", *_plain(item, indent + "  ")]
            else:
                lines.append(f"{indent}{key}: {item}")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                lines += [f"{indent}-", *_plain(item, indent + "  ")]
            elif item not in (None, ""):
                lines.append(f"{indent}- {item}")
    return lines


def _plan_record(env: Env) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(the design block of plan.md, the protocol)``: the frozen protocol, else the design's; each ``{}`` when there is none."""
    from . import frozen_protocol as _frozen
    from . import plan as _plan

    try:
        design, _why = _plan.load_design(env.root)
    except Exception:  # noqa: BLE001 -- a plan that cannot be read is no plan record
        design = None
    design = design if isinstance(design, dict) else {}
    own = design.get("protocol")
    return design, _frozen.protocol_of(env.root) or (own if isinstance(own, dict) else {})


def _plan_text(env: Env) -> str | None:
    """The plan the question is about, from FI's own records and nothing else: the design block of ``plan.md`` (the design as
    approved and run: hypothesis, method, expected outcome ...) and the whole protocol (the frozen one, else the design's:
    model and equations, definitions, simplifications, grid, settings, checks), of which the reader and the writer of the tests
    were given the equations. The prose around the design block of ``plan.md`` (the review log, notes on earlier versions, the checks
    made) is never read. A study with no plan record gets the equations the reader was given. An equation's worked
    ``example`` is left out. The numbers stay: the question goes to the model that read the plan whole, and its reason is
    scrubbed before the writer of the code sees it (:func:`_settle_dispute`).

    ``None`` when the text is longer than :data:`DISPUTE_PLAN_LIMIT`: it is never cut."""
    design, protocol = _plan_record(env)
    protocol = copy.deepcopy(protocol)
    model = protocol.get("model")
    for equation in (model.get("equations") if isinstance(model, dict) and isinstance(model.get("equations"), list) else []):
        if isinstance(equation, dict):
            equation.pop("example", None)
    parts = {k: v for k, v in design.items() if k != "protocol"}
    parts["protocol"] = protocol
    text = "\n".join(_plain(parts))
    if not text.strip():
        text = env.equations
    return text if len(text) <= DISPUTE_PLAN_LIMIT else None


def _objects(reply: str) -> Iterator[dict[str, Any]]:
    """Each JSON object of a reply, in order; one inside another is part of it and does not come by itself."""
    decoder, at = json.JSONDecoder(), 0
    while (at := (reply or "").find("{", at)) >= 0:
        try:
            value, at = decoder.raw_decode(reply, at)
        except ValueError:
            at += 1
            continue
        if isinstance(value, dict):
            yield value


def _dispute_verdict(reply: str) -> tuple[str, str, str | None]:
    """``(states_the_plan, reason, breaks)`` from the last JSON object of a reply that has ``states_the_plan``; ``("", "", None)``
    when there is none. ``breaks`` is the plan line the answer says the repair rules out (``""`` when it names none); ``None``
    when the answer has no such field or it is not text: that is no answer to the second question."""
    found: tuple[str, str, str | None] = ("", "", None)
    for value in _objects(reply):
        if isinstance(value.get("states_the_plan"), str):
            line = value.get("repair_breaks_plan", 0)  # 0: the field is absent
            breaks = line.strip() if isinstance(line, str) else ("" if line is None or line is False else None)
            found = (value["states_the_plan"].strip().lower(), str(value.get("reason") or "").strip(), breaks)
    return found


def _in_plan(line: str, plan: str) -> bool:
    """Whether ``line`` is in ``plan`` word for word (whitespace aside)."""
    words = " ".join(line.split())
    return bool(words) and words in " ".join(plan.split())


async def _settle_dispute(env: Env, issue: dict[str, Any], key: str, rel: str, edits: dict[str, tuple[str, str]],
                          after: dict[str, str]) -> dict[str, str]:
    """A repair that passed every check except one earlier finding's test: ask which of the two tests states the plan.

    The question goes to the reading model (the one that found the faults; ``env.other``), not to the model that wrote the
    repair; a study with one model asks that one. An answer that cannot be read is no answer: the repair is refused.

    The same one question also asks whether the repair itself does something the plan rules out, with the plan's line quoted.
    Only an answer that the NEW test states the plan AND names no such line lets the repair through (a quoted line is looked
    up in the plan shown, :func:`_in_plan`; one that is not there is not accepted either; an answer with no such field is no
    answer). The plan shown is :func:`_plan_text`; a plan too long to show whole is never cut: the question is not asked.
    The earlier test is then no longer kept as a guard (it is
    taken out of ``accepted_tests`` and the baseline; its file stays on disk), with the reason and the model recorded.
    Everything else (another answer, no budget, a question that could not be asked, a test that is not a kept guard)
    refuses the repair with the same reason as before. The request is counted on disk BEFORE it is made (:func:`spend`, the
    kind ``dispute``, within the issue's and the quest's bounds) and the answer is kept under ``issue["disputes"]`` for that
    test AND that repair (:func:`_dispute_key`: the question is about what the repair changed, so another repair is asked
    about on its own, within the issue's bound). A resumed quest never asks twice about the same repair: an entry without an
    answer (the request was made and not answered, also after a cancel) is a question already asked, and counts as "earlier".
    Returns ``after`` without the dropped test; raises :class:`_Rejected` otherwise."""
    test = key[len("finding:"):]
    refused = _Rejected("it broke checks that passed before: " + key)
    if test not in _accepted(env.record):
        raise refused
    plan = _plan_text(env)
    question = _dispute_prompt(env, issue, test, edits, plan)
    if plan is None or question is None:  # never cut: a part too long to show whole is a question that is not asked
        env.log.info("[code_review] %s: %s too long to show whole; the question about two tests that disagree is not asked",
                     issue.get("id"), "the plan is" if plan is None else "a test or the change is")
        raise refused
    memo = issue.setdefault("disputes", {})
    memo_key = _dispute_key(test, edits)
    entry = memo.get(memo_key)
    # the reading model decides, not the one that wrote the repair and may favour it; a study with one model asks that one
    who = "other" if env.other else "code"
    if entry is None:
        entry = memo[memo_key] = {"asked": True, "model": (env.other if who == "other" else env.code_model) or who}  # saved by ``spend``, before the request
        if not spend(env, issue, "dispute"):
            memo.pop(memo_key, None)
            raise refused
        try:
            reply = await _ask(env, question, who, "dispute")
        except NotAsked as e:  # given back by ``_ask``: never made, so not a question asked
            memo.pop(memo_key, None)
            env.save()
            raise _Rejected(f"it broke checks that passed before: {key} (which test states the plan could not be asked: {str(e)[:120]})") from e
        verdict, reason, breaks = _dispute_verdict(reply)
        if breaks is None:  # no answer to the second question is no answer
            verdict = ""
        reason = env.scrub(reason)  # it may quote a check's value, and the refusal goes back to the writer of the code
        entry.update(verdict=verdict or "none", reason=reason[:300])
        if breaks:
            entry.update(breaks=env.scrub(breaks)[:300], breaks_found=_in_plan(breaks, plan))
        entry["let_through"] = verdict == "new" and breaks == ""
        if entry["let_through"]:
            record = {"test": test, "finding": issue.get("id"), "by": entry["model"], "reason": reason[:300],
                      "try": len(issue.get("repairs") or []) + 1}
            env.record.setdefault("dropped_tests", []).append(record)
            env.dropped.append(record)
            _accepted(env.record).remove(test)  # one save: the answer, the drop and its reason
        env.save()
        env.log.info("[code_review] %s: a repair breaks the earlier test %s; asked which of the two states the plan: %s%s",
                     issue.get("id"), test, entry["verdict"], " (and it does something the plan rules out)" if breaks else "")
    if not entry.get("let_through"):
        if entry.get("verdict") == "new" and entry.get("breaks"):
            said = (f"the repair does something the plan rules out: {entry['breaks'][:200]}" if entry.get("breaks_found")
                    else "the answer named a line that is not in the plan")
        else:
            said = "the earlier one" if entry.get("verdict") in ("earlier", "both") else "not the new one"
        raise _Rejected(f"it broke checks that passed before: {key} (asked which test states the plan: {said})")
    env.baseline.pop(key, None)
    return {k: v for k, v in after.items() if k != key}


def _dispute_key(test: str, edits: dict[str, tuple[str, str]]) -> str:
    """What one question is about: the earlier test and the files as this repair leaves them."""
    digest = hashlib.sha1("\0".join(f"{t}\0{after}" for t, (_b, after) in sorted(edits.items())).encode("utf-8")).hexdigest()[:12]
    return f"{test}#{digest}"


def _dispute_prompt(env: Env, issue: dict[str, Any], test: str, edits: dict[str, tuple[str, str]],
                    plan: str | None = None) -> str | None:
    """The question; ``None`` when a test or the change is longer than :data:`DISPUTE_PART_LIMIT` (nothing is cut)."""
    earlier_id = Path(test).name.rsplit("_", 1)[0]
    earlier = _issues.issues_of(env.record).get(earlier_id) or {}
    earlier_text = finding_block(earlier, str) if earlier else "(its finding is not in the record)"
    plan = plan or _plan_text(env) or "(the plan is too long to show)"
    change = "\n".join("".join(difflib.unified_diff(before.splitlines(True), after_text.splitlines(True), f"{t} before",
                                                    f"{t} after", n=6)) for t, (before, after_text) in edits.items())
    earlier_test, new_test = _read(env.root / test), _read(env.root / (issue.get("test") or ""))
    if max(len(earlier_test), len(new_test), len(change)) > DISPUTE_PART_LIMIT:
        return None
    return env.prompts["code_finding_dispute"].substitute(
        plan=plan, earlier_finding=earlier_text, earlier_test=earlier_test,
        new_finding=finding_block(issue, str), new_test=new_test, change=change)


def _refute_prompt(env: Env, issue: dict[str, Any], rel: str) -> str | None:
    """The question of :func:`_refuted`; ``None`` when a part is too long to show whole (nothing is cut) or the plan does
    not hold the check."""
    from . import oracle_check as _oracle

    plan, code, test = _plan_text(env), _read(env.code / rel), _read(env.root / (issue.get("test") or ""))
    change = "\n".join("".join(difflib.unified_diff(_read(env.code / t).splitlines(True), text.splitlines(True), f"{t} before",
                                                    f"{t} after", n=6)) for t, text in env.broken_edits.items())
    checks = []
    for check in _oracle.declared(_plan_record(env)[1]):
        if check.get("name") in env.broken_answers:
            before, after = env.broken_answers[check["name"]]
            checks.append("\n".join([*_plain({k: v for k, v in check.items() if k != "example"}),
                                     f"measured on the code as it is: {before}", f"measured after the repair: {after}"]))
    if not checks or not plan or max(len(test), len(change)) > DISPUTE_PART_LIMIT or len(code) > DISPUTE_PLAN_LIMIT:
        return None
    return env.prompts["code_finding_refuted"].substitute(
        plan=plan, finding=finding_block(issue, str), test=test, checks="\n\n".join(checks), change=change, code=code)


def _judged_code(code: Path, issue: dict[str, Any], rel: str) -> str:
    """What the answer of :func:`_refuted` is about, as a hash: the function the finding names (without one, its whole
    file), every function and class of the study's code its text names, through others and in any file, and what the files
    of those hold outside functions. A name is followed wherever the study defines it, so one that stands for something
    else only adds code. A file that cannot be parsed counts whole."""
    from . import code_reach as _reach

    trees: dict[str, ast.Module] = {}
    whole: dict[str, str] = {}
    for path in {code / rel, *_reach._python_files(code)}:
        name = path.relative_to(code).as_posix()
        try:
            source = path.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            source = ""
        try:
            trees[name] = ast.parse(source)
        except (SyntaxError, ValueError):
            whole[name] = source
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    defined: dict[str, list[tuple[str, ast.AST | None]]] = {}
    for name, tree in trees.items():
        for node in tree.body:
            if isinstance(node, kinds):
                defined.setdefault(node.name, []).append((name, node))
            elif not _reach._is_main_guard(node):
                for n in ast.walk(node):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        defined.setdefault(n.id, []).append((name, None))
    # what a file calls a name it imports under another one (``from model import compute as run``)
    renamed = {name: {a.asname: a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names if a.asname}
               for name, tree in trees.items()}
    here = (code / rel).relative_to(code).as_posix()
    names = [n.name for n in trees[here].body if isinstance(n, kinds)] if here in trees else []
    scope = next((n for n in names if n == str(issue.get("function") or "")), "")
    held: dict[str, list[ast.AST]] = {}  # the functions and classes reached, by file
    queue: list[tuple[str, ast.AST]] = []

    def take(name: str, node: ast.AST | None) -> None:
        if name not in held:  # what the file holds outside functions, read once; a script's own start is not followed
            outside = [n for n in trees[name].body if not isinstance(n, kinds)]
            held[name] = list(outside)
            every = name == here and not scope
            queue.extend((name, n) for n in outside if every or isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)))
        if node is not None and not any(node is n for n in held[name]):
            held[name].append(node)
            queue.append((name, node))

    if here in trees:
        take(here, None)
        for node in trees[here].body:
            if isinstance(node, kinds) and (not scope or node.name == scope):
                take(here, node)
    while queue:
        at, inside = queue.pop()
        for n in ast.walk(inside):
            # (a text too: ``getattr(model, "compute")`` names the function only so)
            word = (n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute)
                    else n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else "")
            for name, node in defined.get(renamed[at].get(word, word), ()):
                take(name, node)
    parts = [f"{name}\n{text}" for name, text in whole.items()] + [
        f"{name}\n" + "\n".join(ast.unparse(n) for n in trees[name].body if any(n is x for x in nodes)) for name, nodes in held.items()]
    return hashlib.sha1("\0".join(sorted(parts)).encode("utf-8")).hexdigest()[:12]


def reopen_changed(record: dict[str, Any], code: Path) -> None:
    """A finding a known answer refuted is a new question once the code it is about was changed and a reading still flags
    it. Called for each reading (:func:`core.code_review.note_reading`)."""
    for issue in _issues.open_issues(record):
        rel = target_file(issue, code) if issue.get("refuted_by") else ""
        if rel and issue.get("refute", {}).get("of") != _judged_code(code, issue, rel):
            for key in ("refuted_by", "refute", "reason"):
                issue.pop(key, None)
            issue.setdefault("calls", {})["refute"] = 0
            issue.update(outcome=_issues.REOPENED, demonstrated=None)


async def _refuted(env: Env, issue: dict[str, Any], rel: str) -> bool:
    """Whether the reading model judges a finding to be no fault, asked because of a known-answer check. A repair that does what the finding's test wants makes a
    check miss its value which the code as it is meets: either the repair is poor, or the finding takes for a fault what is
    not one (another convention, an inner step undone elsewhere). The reading model is asked once per finding which it is,
    with the plan, the code and the numbers. Only the answer that the finding is
    wrong ends it: it is then not shown, with the reason and the checks kept (``refuted_by``), its test is no guard, and it
    takes no result out of the paper and stops nothing. Every other answer, and none, leaves the repairs to go on."""
    if not env.broken_answers or "code_finding_refuted" not in env.prompts or "refute" in issue:
        return False
    question = _refute_prompt(env, issue, rel)
    if question is None:
        return False
    who = "other" if env.other else "code"  # the model that read the code, not the one that writes the repairs
    model = (env.other if env.other else env.code_model) or who
    issue["refute"] = {"asked": True, "model": model}  # saved by ``spend``, before the request
    if not spend(env, issue, "refute"):
        issue.pop("refute")
        return False
    try:
        reply = await _ask(env, question, who, "dispute")
    except (NotAsked, ProviderUnusable) as e:  # given back by ``_ask``: never answered, so not a question asked
        issue.pop("refute")
        env.save()
        if isinstance(e, ProviderUnusable):
            raise
        return False
    wrong, reason = _last_answer(reply, "wrong")
    reason = env.scrub(reason)[:300]  # it may quote a check's value
    issue["refute"].update(wrong=wrong or "none", reason=reason, checks=env.broken_answers, of=_judged_code(env.code, issue, rel))
    if wrong == "finding":
        names = ", ".join(f"`{n}`" for n in env.broken_answers)
        issue.update(demonstrated=False, outcome=_issues.NOT_DEMONSTRATED, refuted_by=sorted(env.broken_answers),
                     reason=f"judged not to be a fault by the model that reads the code: the code meets the known-answer check {names}, "
                            f"and a repair that did what the finding asks broke it. {reason}")
    env.save()
    env.log.info("[code_review] %s: a repair that does what it asks breaks a known answer the code meets; asked what is wrong: %s",
                 issue.get("id"), issue["refute"]["wrong"])
    return wrong == "finding"


def _last_answer(reply: str, key: str) -> tuple[str, str]:
    """``(value of key, reason)`` from the last JSON object of a reply that holds ``key`` as text; ``("", "")`` when none does."""
    found = ("", "")
    for value in _objects(reply):
        if isinstance(value.get(key), str):
            found = (value[key].strip().lower(), str(value.get("reason") or "").strip())
    return found


async def repair_issue(env: Env, issue: dict[str, Any], rel: str) -> bool:
    """Repairs of a demonstrated issue: the code model, up to its bound; then, once, the other model. ``True`` when one
    was accepted. They end when a repair broke a known answer and the reading model judges the finding wrong (:func:`_refuted`)."""
    detail = ""
    plan: list[str] = ["code"] * REPAIR_CALLS + (["other"] if env.other else [])
    for who in plan:
        kind = "repair" if who == "code" else "other"
        if not spend(env, issue, kind):
            continue
        number = len(issue.setdefault("repairs", [])) + 1
        env.tried, env.last_reply, env.form, env.outside, env.broken_answers = {}, "", "", [], {}
        by = env.other if who == "other" else env.code_model
        try:
            accepted, why = await _attempt(env, issue, rel, who, detail)
        except NotAsked as e:
            # a failed call is no answer: the request was given back (:func:`_ask`), nothing is judged, the finding stays
            # open for the next pass, and no more of its requests go to a model that does not answer now
            issue["repairs"].append({"try": number, "by": who, "model": by or who, "outcome": "not asked", "why": str(e)[:300]})
            issue["not_asked"] = {"kind": kind, "why": str(e)[:300]}
            env.log.warning("[code_review] %s: %s repair not asked (%s); the finding stays open", issue["id"], who, str(e)[:140])
            env.save()
            return False
        issue.pop("not_asked", None)
        await asyncio.to_thread(keep_try, env, issue, rel, number, accepted, why)
        issue["repairs"].append({"try": number, "by": who, "model": by or who, "outcome": "accepted" if accepted else "rejected",
                                 **({} if accepted else {"why": why[:300]}),
                                 **({"form": env.form[:300]} if env.form else {}),
                                 **({"outside_scope": [o[:300] for o in env.outside[:4]]} if env.outside else {}),
                                 **({"measured": dict(env.measured)} if env.measured else {}),
                                 **({"dropped_tests": [d["test"] for d in env.dropped]} if env.dropped else {})})
        env.log.info("[code_review] %s: %s repair %s%s", issue["id"], who, "accepted" if accepted else "rejected",
                     "" if accepted else f" ({why[:140]})")
        if accepted:
            issue.update(outcome=_issues.FIXED, fixed_by=by or who, fixed_by_role=who)
            env.save()
            return True
        detail = why
        env.save()
        if await _refuted(env, issue, rel):
            return False
    issue["outcome"] = _issues.GAVE_UP
    issue["reason"] = f"no repair passed its test and kept the earlier checks passing ({detail[:160]})" if detail else "no repair was made"
    env.save()
    return False


async def repair_for_rerun(env: Env, issue: dict[str, Any], rel: str, detail: str = "") -> dict[str, str]:
    """One repair of an issue, asked for with FI's own repair prompt, for the rerun of the study with it
    (:mod:`core.rerun_check`): the files the model gave, ``{path: whole text}``, whether FI's own rules for keeping a repair
    would have accepted it or not (a rule that keeps a result out of the delivered paper is not a reason to leave the number
    unchecked). ``env.code`` is a COPY of the code: nothing of the quest is changed. Empty when the reply held no usable
    code. Not counted as a try of the finding: the caller counts the request."""
    env.tried = {}
    await _attempt(env, issue, rel, "code", detail)  # the scratch record keeps no earlier test as a guard: nothing to ask about
    return dict(env.tried)


def request_node(review_node: str, who: str, kind: str) -> str:
    """The name a request of this module is made under: the step's model is found by it, and in agent mode a request that
    repairs the code is refused by it (:func:`core.agent_build.writes_code`). A test the other model is asked for changes no
    code, so it is never named a repair: named so, it was refused in a real study, the agent was told only that "a check"
    had failed, twice, and the study ended with its rounds used and the finding not even tested."""
    if kind == "test":
        return f"{review_node}.finding_test" if who == "other" else "implement.finding_test"
    return f"{review_node}.repair" if who == "other" else "implement.finding_repair"


async def repair_issues(env: Env) -> list[str]:
    """One pass over the open issues of the latest reading, result-changing ones first. Returns the files changed. With
    ``env.hand_over`` every issue is tested first and the shown ones are handed over together: nothing is repaired here."""
    from . import code_review as _review

    order = _issues.ranked(env.record)
    todo = [i for i in order if i.get("outcome") in (_issues.OPEN, _issues.REOPENED) and not i.get("plan_conflict")]
    if not todo:
        return []
    env.baseline = await env.snapshot()
    env.baseline_static = env.static()
    shown: list[dict[str, Any]] = []
    for issue in todo:
        issue.pop("not_asked", None)  # of an earlier pass: what this one cannot ask is marked again
        if env.hand_over is not None and _issues.shown_by_assertion(issue):
            shown.append(issue)  # shown in an earlier pass: no request is needed, so none of the limits below leaves it out
            continue
        if not issue.get("changes_result") and int(env.record.get("finding_calls") or 0) >= MINOR_LIMIT:
            issue["note"] = "changes nothing the study reports: recorded, not repaired"
            continue
        if int(env.record.get("finding_calls") or 0) >= _review.MAX_FINDING_CALLS:
            issue["note"] = "the requests allowed for repairing findings were spent before this one"
            continue
        rel = target_file(issue, env.code)
        if not rel or not (env.code / rel).is_file():
            issue.update(demonstrated=False, outcome=_issues.NOT_DEMONSTRATED, reason="the file it concerns is not in the code")
            continue
        if not _issues.shown_by_assertion(issue):
            try:
                if not await demonstrate(env, issue, rel):
                    continue
            except NotAsked:
                continue  # no answer: the finding stays open for the next pass
        if env.hand_over is not None:
            shown.append(issue)
            continue
        await repair_issue(env, issue, rel)
        env.save()
    if env.hand_over is not None and shown:
        try:
            env.hand_over(shown)
        finally:  # what it marks is kept also when it ends the pass
            env.save()
    return list(env.changed)
