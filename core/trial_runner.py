"""FI runs the experiment's trials and keeps their record; the experiment's code only says what one trial does.

The re-audit's P0-2: the script that ran the experiment also wrote the trial ledger that was the evidence it ran, so a
wrong or dishonest script could write both. Now the generated simulation exposes one function,

    run_trial(cell: dict, trial_id: int, seed: int) -> dict[str, float]      (a stochastic study)
    run_cell(cell: dict) -> dict[str, float]                                  (a deterministic one)

and, when the protocol has oracles, ``oracle() -> dict[str, float]`` (the values it computes where the answer is known).
FI owns everything around them:

- the cells: every combination of the frozen protocol's grid (:func:`cells`), in a fixed order;
- the trials: ``runs_per_setting`` per cell in all (one for ``run_cell``), each with its own seed that FI derives from
  the quest's base seed, the cell and the trial number (:func:`trial_seed`), so a trial is reproducible on its own;
- the processes: one child process per cell runs that cell's trials (a crash or a hang costs that cell, and cells do
  not share state), through the quest's own executor, with a small harness FI writes fresh for every run;
- the record: the child returns each trial's values, status, time and warnings in a results file; FI, and only FI,
  writes the ledger (``raw/ledger.jsonl``: a ``planned`` line before a cell starts, then one line per trial) and the
  per-cell summary the analysis script reads (``raw/trials.json``: each metric's values, count and total per cell).

A trial the child never reported (the cell's process crashed or ran out of time) is recorded as failed, with why. The
ledger rows use the run-manifest schema (``cell``, ``trial``, ``status``, ``reason``), so the existing checker
(:mod:`core.run_manifest`) reads them; the counts it checks are now FI's own.

On a cluster (``execution.background_jobs``), the settings run as one job-array task each instead of one local process
each: FI writes the harness, one spec per setting and the task list into ``job/fi/`` (:func:`prepare_cluster`), the
experiment's ``code/submit.py`` submits the array the way the cluster's skill says and reports it pending or done
(:mod:`core.job_watch`), and when it is done FI reads each task's results and writes the ledger and the summary itself
(:func:`collect_cluster`), with the same checks as a local run.
"""

from __future__ import annotations

import ast
import asyncio
import collections
import contextlib
import hashlib
import itertools
import json
from collections import Counter
from collections.abc import Callable, Collection
from contextvars import ContextVar
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import execution as _execution
from . import extremes as _extremes
from . import in_run as _in_run
from . import mc_error as _mc
from . import metric_spec as _metric_spec
from . import named_settings as _named_settings
from . import step_writes as _step_writes
from . import optimise_search as _search
from . import oracle_check as _oracle
from . import oracle_forms as _forms
from . import outside_run as _outside

RAW_DIRNAME = "raw"
LEDGER_NAME = "ledger.jsonl"
SUMMARY_NAME = "trials.json"
HARNESS_PATH = Path(".fi") / "trial_harness.py"
#: A line the harness writes to stderr before each setting of a shared process, so FI can hand each setting its own lines.
STDERR_MARK = "[fi-setting] "
#: The environment variable that tells the analysis script where FI's per-cell summary is.
RESULTS_ENV = "FI_TRIALS"
#: On a cluster: the folder FI writes the job array's tasks into, the task list, and the variable naming it.
CLUSTER_DIR = Path("job") / "fi"
TASKS_NAME = "tasks.json"
TASKS_ENV = "FI_TASKS"
CLUSTER_RECORD = Path(".fi") / "trials" / "cluster.json"
SUBMIT_NAME = "submit.py"

# The harness runs in the quest's own Python (venv, shared interpreter or container), which may not have FI installed:
# it is self-contained, standard library only. It loads the simulation from its file, calls the entry function for
# each trial it is given, and writes one JSON line per trial to the results file the parent named. The simulation's own
# prints go to stderr, so nothing it prints can pass for a result line. It carries the text of core/in_run.py, so what a
# run returned is read the same way here, in code/run.py and in FI.
#: How the study's own file is loaded before any of its functions is called: executed as a module of its own, which is
#: where it sets the constants of the package it imports. The trial harness and the second-version comparison
#: (core/second_impl.py) both carry this text, so a function is called in the same context in both.
LOAD_STUDY_SOURCE = r'''
def _fi_load_study(path):
    import importlib.util
    loader = importlib.util.spec_from_file_location("fi_experiment", path)
    mod = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(mod)
    return mod
'''

HARNESS_BODY = r'''
import importlib.util, json, math, re, sys, time, traceback, warnings

def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)

def _fi_capture(cfg):
    # What each named function of the model's package is called with when the simulation runs (core/second_impl.py):
    # the first few distinct calls, each argument by its parameter's name, kept only when every argument is plain data
    # (numbers, text, lists, dicts with text keys, real or complex arrays up to a size). The functions themselves are
    # called as they are.
    import functools, importlib, inspect
    try:
        import numpy as np
    except Exception:
        np = None
    mod = importlib.import_module(cfg["module"])
    limit, most = int(cfg.get("limit") or 3), int(cfg.get("max_elements") or 20000)
    # ``shift``: ``{"name", "scale"}``, the one function whose result is changed by that share before the caller gets it
    # (does a result depend on it?); ``counts``: how often each named function was called; ``shifted``: how many of the
    # shifted function's results held a number that could be changed.
    shift = cfg.get("shift") or {}
    shifted_name, scale = shift.get("name"), float(shift.get("scale") or 0.0)
    seen, counts, shifted = {}, {}, {}
    # ``returned``: for each function that returned a dict, every key it returned.
    returned = {}

    def cplx(v):
        return [cplx(i) for i in v] if isinstance(v, list) else {"__complex__": [v.real, v.imag]}

    def conv(x, left):
        # Plain data as JSON: numbers, text, flags, lists, dicts with text keys, real or complex arrays (a complex number is
        # {"__complex__": [re, im]}, which the comparison script turns back into a complex number; a study's own dict with
        # only that key could not be told from one, so a call that holds it is not kept).
        if np is not None and isinstance(x, np.ndarray):
            numbers = x.size * (2 if x.dtype.kind == "c" else 1)  # a complex number is kept as two
            if x.dtype.kind not in "biufc" or numbers > left[0]:
                raise TypeError("not plain data")
            left[0] -= numbers
            # An array is kept whole, whatever its values (a NaN marks "no value here" in many studies); only a complex
            # one is rewritten, number by number.
            return cplx(x.tolist()) if x.dtype.kind == "c" else x.tolist()
        if np is not None and isinstance(x, np.generic):
            x = x.item()
        if x is None or isinstance(x, (bool, str)):
            return x
        if isinstance(x, int):
            return x
        if isinstance(x, float):
            if not math.isfinite(x):
                raise TypeError("not finite")
            return x
        if isinstance(x, complex):
            if not (math.isfinite(x.real) and math.isfinite(x.imag)):
                raise TypeError("not finite")
            return {"__complex__": [x.real, x.imag]}
        if isinstance(x, (list, tuple)):
            left[0] -= len(x)
            if left[0] < 0:
                raise TypeError("too large")
            return [conv(i, left) for i in x]
        if isinstance(x, dict):
            left[0] -= len(x)
            if left[0] < 0 or not all(isinstance(k, str) for k in x) or set(x) == {"__complex__"}:
                raise TypeError("too large, not text keys, or FI's own spelling of a complex number")
            return {k: conv(v, left) for k, v in x.items()}
        raise TypeError("not plain data")

    # Each number is changed by its own share (scale times the next of these, in turn): a share common to all of them
    # would vanish in a result that only uses their ratios (weights of a fit, a normalised distribution).
    pattern, turn = (1.0, -0.7, 0.4, -0.9, 0.6, -0.3, 0.8, -0.5), [0]

    def factors(n):
        out = [1.0 + scale * pattern[(turn[0] + i) % len(pattern)] for i in range(n)]
        turn[0] += n
        return out

    def changed(x, hit):
        # Every real or complex number in what the function returned is changed; whole numbers and flags stay as they
        # are (a count or an index), and so does anything that is not a number, a list, a tuple or a dict of them.
        if np is not None and isinstance(x, np.ndarray):
            if x.dtype.kind in "fc" and x.size:
                hit[0] = hit[0] or bool(np.any(x != 0))
                return x * np.asarray(factors(x.size)).reshape(x.shape)
            return x
        if np is not None and isinstance(x, np.generic):
            if x.dtype.kind in "fc":
                hit[0] = hit[0] or bool(x != 0)
                return x * factors(1)[0]
            return x
        if isinstance(x, bool) or isinstance(x, int):
            return x
        if isinstance(x, (float, complex)):
            hit[0] = hit[0] or x != 0  # a zero stays zero: changing it by a share changes nothing
            return x * factors(1)[0]
        if isinstance(x, dict):
            return {k: changed(v, hit) for k, v in x.items()}
        if isinstance(x, tuple):
            items = [changed(v, hit) for v in x]
            return type(x)(*items) if hasattr(x, "_fields") else tuple(items)
        if isinstance(x, list):
            return [changed(v, hit) for v in x]
        return x

    def wrap(name, fn):
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return fn
        plain = not any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in sig.parameters.values())

        @functools.wraps(fn)
        def recorded(*a, **k):
            counts[name] = counts.get(name, 0) + 1
            cases = seen.setdefault(name, [])
            if plain and len(cases) < limit:
                try:
                    bound = sig.bind(*a, **k)
                    left = [most]
                    case = {p: conv(v, left) for p, v in bound.arguments.items()}
                    if case not in cases:
                        cases.append(case)
                except Exception:
                    pass
            got = fn(*a, **k)
            if name == shifted_name:
                hit = [False]
                got = changed(got, hit)
                shifted[name] = shifted.get(name, 0) + (1 if hit[0] else 0)
            if isinstance(got, dict):
                returned.setdefault(name, set()).update(str(k) for k in got)
            return got
        return recorded

    # ``replace``: ``{"name", "path"}`` (and, for a second version that calls other functions of the model, ``"uses"``: their
    # names, and ``"own"``: the files of those that have a second version of their own), the one function of the model
    # that is replaced, before the simulation is loaded, by the function of that name defined in the file at ``path``
    # (the second version a comparison made, core/second_impl.py). The functions it calls are the model's own, as in
    # the comparison.
    replace = cfg.get("replace") or {}
    if replace.get("name"):
        old_fn = getattr(mod, replace["name"])
        own = replace.get("own") or {}
        ref_spec = importlib.util.spec_from_file_location("second_impl_reference", replace["path"])
        ref_mod = importlib.util.module_from_spec(ref_spec)
        for used in replace.get("uses") or []:
            if used in own:
                dep_spec = importlib.util.spec_from_file_location("second_impl_reference_" + used, own[used])
                dep_mod = importlib.util.module_from_spec(dep_spec)
                for other in replace.get("uses") or []:
                    if other != used and hasattr(mod, other):
                        setattr(dep_mod, other, getattr(mod, other))
                dep_spec.loader.exec_module(dep_mod)
                setattr(ref_mod, used, getattr(dep_mod, used))
            elif hasattr(mod, used):
                setattr(ref_mod, used, getattr(mod, used))
        ref_spec.loader.exec_module(ref_mod)
        new_fn = getattr(ref_mod, replace["name"])
        setattr(mod, replace["name"], new_fn)
        for mname, m in list(sys.modules.items()):  # a module of the package that imported the function by name
            if m is not None and m is not mod and getattr(m, replace["name"], None) is old_fn:
                setattr(m, replace["name"], new_fn)
    originals = {}
    for name in cfg.get("names") or []:
        fn = getattr(mod, name, None)
        if callable(fn):
            originals[name] = fn
            setattr(mod, name, wrap(name, fn))
    prefix = str(cfg["module"]).split(".")[0]
    for mname, m in list(sys.modules.items()):  # a module of the package that imported a function by name
        if m is None or not (mname == prefix or mname.startswith(prefix + ".")):
            continue
        for name, fn in originals.items():
            if getattr(m, name, None) is fn:
                setattr(m, name, getattr(mod, name))
    return {"cases": seen, "counts": counts, "shifted": shifted, "returned": returned}

def main():
    import os
    clock0 = time.perf_counter()
    #<audit-begin>
    # Which files under this folder the study opens to read: Python's audit event for opening, nothing else is traced. FI
    # compares what the study read with the files its reuse check compares (core/reuse_key.py); a record whose run read
    # another file is not reused. The folders a run writes into are told apart afterwards, in FI.
    _fi_opened = set()
    try:
        _fi_root = os.path.realpath(os.getcwd())
        _fi_root_n = os.path.normcase(_fi_root) + os.sep

        def _fi_audit(event, args):
            if event != "open":
                return
            p = args[0]
            mode = args[1] if len(args) > 1 else None
            if not isinstance(p, str) or (mode is not None and not isinstance(mode, str)):
                return
            if mode and any(c in mode for c in "wax+"):
                return
            try:
                rp = os.path.realpath(p)
                if os.path.normcase(rp).startswith(_fi_root_n) and os.path.isfile(rp):
                    _fi_opened.add(os.path.relpath(rp, _fi_root).replace(os.sep, "/"))
            except Exception:
                return

        sys.addaudithook(_fi_audit)
    except Exception:
        pass
    #<audit-end>
    spec_path = sys.argv[1]
    with open(spec_path, encoding="utf-8") as f:  # closed before it is deleted: Windows refuses to delete an open file
        spec = json.load(f)
    out = open(sys.argv[2], "w", encoding="utf-8")
    #<audit-begin>
    opened_to = sys.argv[3] if len(sys.argv) > 3 else None  # (the study is given no arguments below)
    #<audit-end>
    nonce = spec.pop("nonce")
    # The frozen protocol's thresholds (what counts as an outbreak, a success): run_trial reads them from here, never
    # from a number of its own.
    os.environ["FI_THRESHOLDS"] = json.dumps(spec.pop("thresholds", None) or {})
    # What this call is for (a search design, a scan row, a check case): the code reads it from here, so the cell stays
    # exactly the study's settings.
    # Always set from this spec, never inherited from whoever started the harness: no kind, or one FI does not know, is a check.
    kind = spec.pop("kind", None)
    os.environ[KIND_ENV] = kind if kind in CELL_KINDS else "check"
    # What names the results file and the nonce goes before the simulation is loaded: the spec file is deleted and argv
    # cleared, so code that looks for them has to dig through this process's memory rather than read a path.
    if not spec.pop("keep_spec", False):  # a cluster's scheduler may run a task again: its spec stays there
        try:
            os.remove(spec_path)
        except OSError:
            pass
    del sys.argv[1:]
    # The simulation's own folder is where its imports are (a helper module beside simulate.py).
    sys.path.insert(0, os.path.dirname(os.path.abspath(spec["module"])))
    capture, captured = spec.pop("capture", None), None
    if capture:
        try:
            captured = _fi_capture(capture)
        except Exception:
            captured = None
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        mod = _fi_load_study(spec["module"])
        fn = getattr(mod, spec["entry"], None)
        if not callable(fn):
            raise AttributeError(f"{spec['module']} has no function {spec['entry']}()")
        # A run_cell measured for a check must really run the study's trials: run_trial is wrapped to count its calls.
        trial_calls, trial_sums = [0], {}
        if spec.get("spy_trial") and spec["entry"] == "run_cell" and callable(getattr(mod, "run_trial", None)):
            _real_trial = mod.run_trial
            def _counted(*a, **k):
                trial_calls[0] += 1
                got = _real_trial(*a, **k)
                if isinstance(got, dict):
                    for key, v in got.items():
                        if _number(v):
                            total, n = trial_sums.get(str(key), (0.0, 0))
                            trial_sums[str(key)] = (total + float(v), n + 1)
                return got
            mod.run_trial = _counted
    except BaseException as e:
        # The place in the quest's own code that raised, as a failed trial names it (last_frame): without it a script that
        # raises while it is loaded (at import, or in the module-level code it runs) is reported with no line to open.
        place = ""
        for frame in traceback.extract_tb(e.__traceback__):
            path = (frame.filename or "").replace("\\", "/")
            if "/code/" in path:
                rel = path[path.rfind("/code/") + 1:]
                if "site-packages" not in rel and "/.venv/" not in "/" + rel:
                    place = f" (at {rel} line {frame.lineno})"
        out.write(json.dumps({"nonce": nonce, "load_error": f"{type(e).__name__}: {e}"[:max(0, 500 - len(place))] + place}) + "\n")
        out.close()
        sys.exit(3)
    # A check's trials stop when the next one would not fit in the time it is given (``budget_s``): the first always runs.
    # Trials past the first ``at_least`` are run only while all of them together have taken less time than loading the
    # simulation did (and the process is within ``budget_s``): starting a process again for them would cost that much.
    # A timing run (core/run_estimate.py) stops once the trials after the first have taken ``stop_after_s``: enough of
    # them to measure what one costs, however short a trial is.
    budget, started = spec.get("budget_s"), time.perf_counter()
    at_least, loaded = spec.get("at_least"), started - clock0
    stop_after = spec.get("stop_after_s")
    # Where the trials spend their time (core/improve_speed.py): Python's profiler runs during the calls only, never
    # while the simulation is loaded.
    profile_to, profiler = spec.get("profile"), None
    if profile_to:
        import cProfile
        profiler = cProfile.Profile()
    later = 0.0
    for index, trial in enumerate(spec["trials"]):
        spent = time.perf_counter() - started
        if budget is not None and index and spent + spent / index > budget:
            break
        if at_least is not None and index >= at_least and (spent >= loaded or budget is not None and loaded + spent >= budget):
            break
        # perf_counter, not monotonic: on Windows monotonic moves in steps of about 16 ms, so a trial of a few
        # milliseconds was recorded as 0 or 0.016 s, and a run timed from one such trial was off by a factor of ten.
        t0 = time.perf_counter()
        # When the trial started (seconds into this process): from one start to the next is what a trial costs with the
        # harness's own writing, which a timing run counts.
        row = {"nonce": nonce, "trial": trial["trial"], "seed": trial.get("seed"), "at_s": round(t0 - clock0, 6)}
        # The cell remembers which settings the code asks for (``Cell``); the row says (core/trial_runner.py ``read_facts``).
        cell = Cell(spec["cell"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if profiler is not None:
                    profiler.enable()
                if spec["entry"] == "run_trial":
                    value = fn(cell, trial["trial"], trial["seed"])
                elif spec["entry"] == "run_cell":
                    value = fn(cell)
                else:
                    value = fn()
                if profiler is not None:
                    profiler.disable()
                # A number per run, or (for what each run compares inside it) one per value it was given.
                kept, why = read_returned(value, levels_of(spec.get("levels")), spec["entry"])
                if kept is None:
                    raise refusal_error(why)
                row.update(status="ok", values=kept)
                reasons = missing_reasons(value, kept)
                if reasons:
                    row[WHY_MISSING] = reasons
            except BaseException as e:
                if isinstance(e, KeyboardInterrupt):
                    raise
                row.update(status="failed", reason=f"{type(e).__name__}: {e}"[:300],
                           traceback=traceback.format_exc()[-1500:])
        if profiler is not None:
            profiler.disable()
        row["duration_s"] = round(time.perf_counter() - t0, 6)
        if spec["entry"] != "oracle":
            row.update(cell_reads(cell))
        if spec.get("spy_trial"):
            row["trial_calls"] = trial_calls[0]
            row["trial_means"] = {k: t / n for k, (t, n) in trial_sums.items() if n}
            trial_calls[0] = 0
            trial_sums.clear()
        row["warnings"] = [f"{w.category.__name__}: {w.message}"[:300] for w in caught][:20]
        for w in caught:  # printed as Python prints them, so the numeric-warning check reads them from stderr
            sys.stderr.write(f"{w.filename}:{w.lineno}: {w.category.__name__}: {w.message}\n")
        out.write(json.dumps(row, allow_nan=True) + "\n")
        out.flush()
        if stop_after and index > 0:
            later += row["duration_s"]
            if later >= float(stop_after):
                break
    out.close()
    if profiler is not None:
        profiler.dump_stats(profile_to)
    #<audit-begin>
    try:  # a file of its own (the third argument, when FI names one), never a row: what reads the rows is not told of another kind
        if opened_to:
            with open(opened_to, "w", encoding="utf-8") as seen:
                seen.write(json.dumps({"opened": sorted(_fi_opened)}))
    except Exception:
        pass
    #<audit-end>
    if captured is not None:
        try:
            with open(capture["path"], "w", encoding="utf-8") as fh:
                json.dump(captured, fh, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
        except Exception:
            pass
    sys.stdout = real_stdout

main()
'''
HARNESS_SOURCE = Path(_in_run.__file__).read_text(encoding="utf-8") + "\n" + LOAD_STUDY_SOURCE + "\n" + HARNESS_BODY

#: What FI's own checking call of ``run_trial`` adds to the harness (:func:`settle_aggregate`). It is a file of its own, used for
#: that call only, so the harness the study's trials run under (whose text is part of every key of a stored record) is not
#: changed, and it changes nothing of the study: no function of it is replaced. After the study is loaded, Python's profiler
#: counts the calls of a function named ``run_cell`` whose code is in the quest's own ``code/`` files (a call through an alias,
#: an import, ``getattr``, a table, a decorator's wrapper, ``functools.partial`` or a method all enter the same code), and the
#: audit hook notes a child process started that can hold a copy of the trial (a fork, or a program that is a Python interpreter:
#: ``multiprocessing``, ``subprocess``, ``spawn``, ``exec``, ``system``), which FI cannot follow; a helper program that is not
#: Python holds none, so it counts for nothing. A ``run_cell`` that is a library's, or defined outside ``code/``, is not counted. Each row of the call says the
#: totals so far.
AGGREGATE_SPY_SOURCE = r'''
import os as _fi_os
import re as _fi_re
import threading as _fi_threading
_fi_rec = {"entered": 0, "spawned": 0}
# Where each start of a process names its program and arguments (the positions of the audit event's arguments); a fork is a
# copy of this interpreter whatever it names.
_FI_COPIES = ("os.fork", "os.forkpty")
_FI_STARTS = {"subprocess.Popen": (0, 1), "_posixsubprocess.fork_exec": (0, 1), "os.system": (0,), "os.posix_spawn": (0, 1),
              "os.spawn": (1, 2), "os.exec": (0, 1), "_winapi.CreateProcess": (0, 1)}
_FI_INTERPRETER = _fi_re.compile(r"(python|pythonw|py|pypy)[0-9.]*")

def _fi_words(value, out):
    if isinstance(value, (list, tuple)):
        for each in value:
            _fi_words(each, out)
        return
    try:
        text = _fi_os.fsdecode(value) if isinstance(value, (str, bytes, _fi_os.PathLike)) else ""
    except Exception:
        text = ""
    if text and any(me and me in text for me in (sys.executable, getattr(sys, "_base_executable", ""))):
        out.append("python")  # this interpreter, named whatever its file is called
    out.extend(w for w in _fi_re.split(r"[\s\"';&|()=,]+", text) if w)

def _fi_is_cell(code):
    if code.co_name != "run_cell":
        return False
    where = "/" + (code.co_filename or "").replace("\\", "/")
    return "/code/" in where and "site-packages" not in where and "/.venv/" not in where

def _fi_prof(frame, event, arg):
    if event == "call" and _fi_is_cell(frame.f_code):
        _fi_rec["entered"] += 1

def _fi_runs_python(event, args):
    """Whether a process start can hold a copy of the trial: a fork, or a program that is a Python interpreter (named in the
    program or the command line). A helper program that is not Python holds none, so it is not counted."""
    if event in _FI_COPIES:
        return True
    words = []
    for at in _FI_STARTS.get(event, ()):
        if at < len(args):
            _fi_words(args[at], words)
    for word in words:
        name = word.replace("\\", "/").rsplit("/", 1)[-1].lower()
        if name.endswith(".exe"):
            name = name[:-4]
        if _FI_INTERPRETER.fullmatch(name):
            return True
    return False

def _fi_spawn_hook(event, args):
    if event in _FI_COPIES or event in _FI_STARTS:
        try:
            python = _fi_runs_python(event, args)
        except Exception:  # an audit hook that raises would stop the study's own call: FI cannot tell, so it counts
            python = True
        if python:
            _fi_rec["spawned"] += 1

_fi_load_plain = _fi_load_study

def _fi_load_study(path):
    mod = _fi_load_plain(path)
    sys.addaudithook(_fi_spawn_hook)  # from here: what the trial calls do, never what loading the study does
    _fi_threading.setprofile(_fi_prof)
    sys.setprofile(_fi_prof)
    return mod

_fi_cell_reads_plain = cell_reads

def cell_reads(cell):
    got = _fi_cell_reads_plain(cell)
    got["call_record"] = dict(_fi_rec)
    return got
'''


def _without_audit(text: str) -> str:
    """``text`` without the blocks between the ``#<audit-begin>`` and ``#<audit-end>`` lines."""
    import re

    return re.sub(r"    #<audit-begin>\n.*?    #<audit-end>\n", "", text, flags=re.S)


#: The harness text of the FI a frozen study's search record was made by (the text its key hashed), kept whole in the repository:
#: the old rule's key holds that text, not today's, so it can only be matched by the text it was made from (core/optimise.py
#: ``_legacy_study_key``). The confirm stage may not search again, so a record that was a match must stay one. Written once
#: from the harness of main before the recording of opened files; never changed when the harness is (``-text`` in
#: ``.gitattributes``: the bytes are the same on every machine).
LEGACY_HARNESS_SOURCE = (Path(__file__).parent / "legacy_keys" / "main_harness.txt").read_bytes().decode("utf-8")


def _grouped_harness(body: str) -> str:
    """The worker for a process that runs several settings (``per_process`` above 1): the one-setting harness, with the loop
    over a setting's trials run for each ``member`` of the spec. The one-setting text above is not changed by it (it is
    part of the keys of FI's search records, so a quest begun before the grouped worker existed keeps its records)."""

    def swap(text: str, old: str, new: str) -> str:
        if text.count(old) != 1:
            raise ValueError("the harness text changed: the grouped worker cannot be derived from it")
        return text.replace(old, new)

    body = swap(body, '    nonce = spec.pop("nonce")\n',
                '    nonce = spec.pop("nonce")\n'
                '    # Several settings in one process: each member has its own cell, trials and nonce; its rows go to the one\n'
                '    # results file under its own nonce.\n'
                '    members = spec.pop("members", None) or []\n')
    body = swap(body, '        out.write(json.dumps({"nonce": nonce, "load_error": f"{type(e).__name__}: {e}"[:max(0, 500 - len(place))] + place}) + "\\n")\n',
                '        for each in [nonce] + [m["nonce"] for m in members]:\n'
                '            out.write(json.dumps({"nonce": each, "load_error": f"{type(e).__name__}: {e}"[:max(0, 500 - len(place))] + place}) + "\\n")\n')
    start = body.index('    later = 0.0\n    for index, trial in enumerate(spec["trials"]):\n')
    end = body.index("    out.close()\n    if profiler is not None:\n        profiler.dump_stats(profile_to)")
    inner = "".join(("    " + ln if ln.strip() else ln) for ln in body[start:end].splitlines(True))
    head = ('    for member in (members or [None]):\n'
            '        if member is not None:\n'
            '            nonce, spec["cell"], spec["levels"], spec["trials"] = (\n'
            '                member["nonce"], member["cell"], member.get("levels"), member["trials"])\n'
            '            # a line of its own, so that what the setting prints without a final newline is not joined to it\n'
            '            sys.stderr.write("\\n[fi-setting] " + nonce + "\\n")\n')
    return body[:start] + head + inner + body[end:]


GROUP_HARNESS_SOURCE = (Path(_in_run.__file__).read_text(encoding="utf-8") + "\n" + LOAD_STUDY_SOURCE + "\n"
                        + _grouped_harness(HARNESS_BODY))
#: The harness of FI's checking call of ``run_trial`` (:func:`settle_aggregate`): the shared-process worker, so that several
#: settings are called in one process, with :data:`AGGREGATE_SPY_SOURCE` before it. Written to its own file.
AGGREGATE_HARNESS_SOURCE = (Path(_in_run.__file__).read_text(encoding="utf-8") + "\n" + LOAD_STUDY_SOURCE + "\n"
                            + AGGREGATE_SPY_SOURCE + "\n" + _grouped_harness(HARNESS_BODY))
AGGREGATE_HARNESS_PATH = Path(".fi") / "trial_aggregate_harness.py"
#: Where FI writes it (only for a run that shares processes).
GROUP_HARNESS_PATH = Path(".fi") / "trial_group_harness.py"
#: Beside a results file, the files the process opened to read (written when the harness is given it as its third argument).
OPENED_SUFFIX = ".opened"


#: Written when the simulation was sent back once because settings of the study changed none of the plan's declared
#: results: after it the fact is only recorded (once per quest). The same file the search's coarse scan writes
#: (core/optimise.py ``UNCHANGED_SENT``).
UNCHANGED_SENT = Path(".fi") / "optimisation" / "scan_unchanged_sent.json"


def numerical_axes(protocol: Any) -> set[str]:
    """The names of the numerical settings of a protocol (a measurement's ``numerical_settings``, or a search's under
    ``optimisation``): resolutions FI's check at finer settings judges, never a setting the study compares."""
    out: set[str] = set()
    if not isinstance(protocol, dict):
        return out
    for block in (protocol, protocol.get("optimisation")):
        settings = block.get("numerical_settings") if isinstance(block, dict) else None
        if isinstance(settings, dict):
            out.update(str(k) for k in settings)
    return out


def cells(grid: dict[str, list[Any]], first: int | None = None) -> list[dict[str, Any]]:
    """Every combination of the grid's values, axes in the grid's order, values in theirs (for a grid with sub-studies, the
    settings of each in turn, none twice: :func:`core.optimise_search.grid_cells`). An empty grid is one cell with no axes
    (a study that runs one setting). ``first``: only the first settings in that order, listed lazily (a study of more
    settings than FI lists is run up to its time limit: the settings it could reach are planned, never the whole grid)."""
    if first is not None:
        return _search.first_grid_cells(grid, first)
    return _search.grid_cells(grid)


def read_facts(rows: Any, axes: Any) -> dict[str, Any]:
    """Which settings the code asked for, from the rows of trials that ran (the ``Cell`` record of FI's harness,
    :class:`core.in_run.Cell`): ``{"measurable", "read", "unknown", "never", "why"}``. ``never``: the ``axes`` no trial asked
    for. That is a fact only on positive evidence: at least one trial succeeded and asked for some setting, and none took
    the cell as a whole (``dict(cell)``, ``**cell``, iterating it) or was cut short. A name the cell does not hold
    (``unknown``: a misspelt setting with a default) is asked for by name like any other. A trial that asked for nothing at all
    may have read the cell where the record cannot see (a C extension): the record then makes no claim, ``never`` is empty
    and ``why`` says so. Rows without the record (an older run) make no claim either."""
    ok = [r for r in rows if isinstance(r, dict) and r.get("status") == "ok"]
    seen = [r for r in ok if "read" in r]
    read = sorted({str(k) for r in seen for k in r.get("read") or []})
    unknown = sorted({str(k) for r in seen for k in r.get("unknown_reads") or []})
    why = ""
    if not ok or len(seen) < len(ok):
        why = "no trial ran, or the trials carry no record of the settings they asked for"
    elif any(r.get("read_all") for r in seen):
        why = "the code takes the settings as a whole (a copy, a loop over them, `**cell`), so which one it uses cannot be told"
    elif not read and not unknown:
        why = "no trial asked for any setting by name, so the code may read them where FI cannot see"
    never = [] if why else [str(a) for a in axes if str(a) not in read]
    return {"measurable": not why, "read": read, "unknown": unknown, "never": never, "why": why}


def design_read_facts(rows: Any, names: Any, *, finished: bool = False) -> dict[str, Any]:
    """Which of the design variables ``names`` the code took the value of, from the rows of trials (the ``Cell`` record of
    FI's harness): ``{"measurable", "read", "never", "why"}``. A key the code only tested with ``in`` (a row's ``tested``)
    is not a value it used; a row with no ``tested`` (an older one) is read as it is. Unlike :func:`unread_axes` no
    variable needs to vary: a design given at one value is judged too. ``read`` holds every variable some row took the
    value of; ``never`` is a fact only on positive evidence, as :func:`read_facts` rules it, and only when no trial
    failed or was cut short (what it would have read cannot be told): otherwise it is empty and ``why`` says why.

    ``finished``: judged on the trials that ran to the end instead (what each of them read is known), a trial cut short
    or failed adding only the reads it recorded: a setting cut by the time limit still tells, from its finished trials,
    what the code does in a call. At least one trial must have finished."""
    rows = [r for r in rows if isinstance(r, dict)]
    ok = [r for r in rows if r.get("status") == "ok"]
    seen = [r for r in ok if "read" in r]
    names = [str(n) for n in names]
    valued = {str(k) for r in rows for k in r.get("read") or [] if str(k) not in {str(t) for t in r.get("tested") or []}}
    why = ""
    if not ok or len(seen) < len(ok):
        why = "no trial ran, or the trials carry no record of the settings they asked for"
    elif len(ok) < len(rows) and not finished:
        why = "a trial failed or was cut short, so what it would have read cannot be told"
    elif any(r.get("read_all") for r in (rows if finished else seen)):
        why = "the code takes the settings as a whole (a copy, a loop over them, `**cell`), so which one it uses cannot be told"
    elif not any(r.get("read") for r in seen):
        why = "no trial asked for any setting by name, so the code may read them where FI cannot see"
    return {"measurable": not why, "read": [n for n in names if n in valued],
            "never": [] if why else [n for n in names if n not in valued], "why": why}


def cell_rows(cells: Any) -> list[dict[str, Any]]:
    """The rows of the settings' runs (:class:`CellRun`), with a row marked ``cut`` for each trial a setting planned and did
    not record (its process timed out or stopped), so :func:`design_read_facts` makes no claim over them."""
    out: list[dict[str, Any]] = []
    for c in cells:
        rows = [r for r in getattr(c, "rows", None) or [] if isinstance(r, dict)]
        out.extend(rows)
        missing = max(0, int(getattr(c, "planned", 0) or 0) - len(rows))
        if getattr(c, "timed_out", False) and not missing:
            missing = 1
        out.extend({"status": "cut"} for _ in range(missing))
    return out


def unread_axes(cells: Any, skip: Any = ()) -> list[str]:
    """The settings the study varied that no trial of the whole run asked for: FI's own record of what the code read
    (:func:`read_facts`), not a reading of its text. Judged over the trials that finished, plus the reads a failed trial
    recorded before it stopped (still reads). A setting is listed only when every one of its values has a finished trial
    and no trial read it; a value with no finished trial makes no claim for that setting alone. Nothing is listed where
    the code took the cell as a whole (in any trial) or no finished trial asked for any setting by name. ``skip``: axes
    left out."""
    cells = [c for c in cells if isinstance(getattr(c, "cell", None), dict)]
    rows = [r for c in cells for r in c.rows if isinstance(r, dict)]
    skipped = {str(a) for a in skip}
    values: dict[str, dict[str, bool]] = {}  # axis -> value -> has a finished trial
    for c in cells:
        done = any(r.get("status") == "ok" for r in c.rows if isinstance(r, dict))
        for a, v in c.cell.items():
            seen = values.setdefault(str(a), {})
            key = json.dumps(v, sort_keys=True, default=str)
            seen[key] = seen.get(key, False) or done
    varied = [a for a, v in values.items() if len(v) > 1 and a not in skipped]
    facts = read_facts(rows, varied)
    if any(r.get("read_all") for r in rows):
        return []
    failed_reads = {str(k) for r in rows if r.get("status") != "ok" for k in r.get("read") or []}
    return [a for a in facts["never"] if a not in failed_reads and all(values[a].values())]


def _fmt(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return repr(value)
    if isinstance(value, list):  # an array setting (a design variable that is an array): no comma, a key is split on them
        return "[" + ";".join(_fmt(x) for x in value) + "]"
    return str(value)


def cell_key(cell: dict[str, Any]) -> str:
    """``"load=0.9,N=100"``: the run-manifest checker's way of naming a cell."""
    return ",".join(f"{axis}={_fmt(value)}" for axis, value in cell.items() )


def trial_seed(base: int, key: str, trial: int) -> int:
    """A 32-bit seed for one trial, fixed by the quest's base seed, the cell and the trial number: the same trial gets
    the same seed on a rerun, and no two trials of a study share one by construction of their inputs. A paired design
    passes ``key=""``: trial ``t`` of every setting then gets the same seed (common random numbers), which is what makes
    joining the settings' trials by their number a pairing."""
    digest = hashlib.sha256(f"{int(base)}|{key}|{int(trial)}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


@dataclass
class CellRun:
    """What one cell's process did."""

    key: str
    cell: dict[str, Any]
    planned: int
    rows: list[dict[str, Any]] = field(default_factory=list)
    returncode: int = 0
    timed_out: bool = False
    stderr: str = ""
    load_error: str = ""
    #: The values each run compared inside it (``protocol.in_each_run``), one dict per combination; empty when none.
    levels: list[dict[str, Any]] = field(default_factory=list)
    #: Seconds from this setting's process start to its end, as FI's runner measured it (``None`` when it was not run).
    wall_s: float | None = None
    #: The files under the folder the cell's process ran in that it opened to read (``code/simulate.py``, ``data/x.csv``).
    opened: list[str] = field(default_factory=list)


@dataclass
class TrialRun:
    """What a whole study's trials did, as FI recorded them."""

    cells: list[CellRun]
    ledger_path: Path
    summary_path: Path
    #: The most settings that were running at the same time, counted by the runner as they started and ended (0: not counted,
    #: as for a cluster job or trials read back from an earlier run).
    most_at_once: int = 0
    #: How many settings shared a process in this run (1: each had its own).
    per_process: int = 1
    #: Seconds the processes of this run took, when they ran earlier than this call (the shared-process check's first run
    #: used as the run: :class:`GroupedRun`); ``None``: the caller's own clock measured it.
    wall_s: float | None = None

    def opened(self) -> list[str]:
        """Every file any cell's process opened to read."""
        return sorted({f for c in self.cells for f in c.opened})

    @property
    def failed_trials(self) -> int:
        return sum(1 for c in self.cells for r in c.rows if r.get("status") != "ok")

    @property
    def ok_trials(self) -> int:
        return sum(1 for c in self.cells for r in c.rows if r.get("status") == "ok")

    def stderr(self) -> str:
        """Every cell's stderr (its warnings and prints), for the numeric-warning scan."""
        return "\n".join(c.stderr for c in self.cells if c.stderr)

    def record_cells(self) -> list[CellRun]:
        """The settings as FI records them (:func:`record_cells`): each run setting with its numbers per run, then a
        record of its own for each value the runs compared inside them, with the numbers per value. Every row holds
        plain numbers only."""
        return record_cells(self.cells)


def record_cells(runs: list[CellRun]) -> list[CellRun]:
    """Each run setting as :class:`CellRun` with its numbers per run, and for each value its runs compared inside them
    (``levels``) a :class:`CellRun` keyed by that value too (``m=20,procedure=bh``) with its numbers per value; the same
    trials, seeds and statuses (a failed run fails for every value). A study that compares nothing inside its runs gives
    back its settings as they are."""
    out: list[CellRun] = []
    for run in runs:
        if not run.levels:
            out.append(run)
            continue
        run = replace(run, rows=_in_run.settle_missing(run.rows, run.levels))
        out.append(CellRun(key=run.key, cell=dict(run.cell), planned=run.planned, returncode=run.returncode,
                           timed_out=run.timed_out, stderr=run.stderr, load_error=run.load_error,
                           rows=[{**r, "values": _in_run.split(r.get("values"))[0]} if r.get("status") == "ok" else dict(r)
                                 for r in run.rows]))
        per_value = [_in_run.split(r.get("values"))[1] if r.get("status") == "ok" else {} for r in run.rows]  # once per run
        if not any(per_value):
            continue  # the run returned no number per value: no value has a record (core/in_run.py summary_cells)
        for level in _in_run.record_levels(run.levels, run.rows):
            lk = _in_run.level_key(level)
            out.append(CellRun(key=_in_run.record_key(run.key, lk), cell={**run.cell, **level}, planned=run.planned,
                               returncode=run.returncode, timed_out=run.timed_out, load_error=run.load_error,
                               rows=[{**r, "values": mine.get(lk, {})} if r.get("status") == "ok" else dict(r)
                                     for r, mine in zip(run.rows, per_value)]))
    return out


def _append(fh: Any, row: dict[str, Any]) -> None:
    # One open file for the whole ledger: opening it again for each of 110,592 trials cost about 26 s on Windows (r13).
    fh.write(json.dumps(row, allow_nan=True, default=str) + "\n")


#: Why a trial the study's time limit cut off has no result: FI's limit, not a fault of the code (core/trial_checks.py
#: counts these apart from the failed trials).
OUT_OF_TIME = "the study's time (execution.timeout_s) ran out before this setting's trial"


def _summary(runs: list[CellRun], thresholds: dict[str, Any] | None = None) -> dict[str, Any]:
    """Per cell, each metric's values over the trials that succeeded, with their count and total: what the analysis
    script reads (``FI_TRIALS``) and what FI's statistics are computed from. Each metric's ``trials`` is the trial each
    value came from (FI's own number): what a paired design joins on. A setting whose runs compared values inside them
    is followed by a record per value (:func:`core.in_run.summary_cells`)."""
    out: list[dict[str, Any]] = []
    for run in runs:
        records = _in_run.summary_cells(run.cell, run.key, run.planned, run.rows, run.levels)
        # The settings the code never took the value of in this setting's own trials (a part of the study with no use for
        # one still holds it at some value): no table says its results are "at" it (core/asked_tables.py). An empty list says
        # every setting was read; without the field the record cannot tell (a failed trial, the cell taken as a whole).
        if (reads := design_read_facts(cell_rows([run]), run.cell))["measurable"]:
            records = [{**r, "never_read": reads["never"]} for r in records]
        # Trials given no seed, or seen to draw none, are the same each time: an error such a trial returns is numerical
        # (core/extremes.py).
        if run.rows and all(("seed" in row and row["seed"] is None) or row.get("drew") is False for row in run.rows):
            records = [{**r, _extremes.NO_RANDOM: True} for r in records]
        out.extend(records)
    summary: dict[str, Any] = {"schema": "fi.trials/v1", "thresholds": dict(thresholds or {}), "cells": out}
    # The settings of the study no trial of the run read (FI's own record of what the code asked for): the analysis does not
    # keep a result it worked out along one (core/analysis_frame.py ``_could_not_move``). Left out when there is none.
    if never := unread_axes([r for r in runs if getattr(r, "rows", None) is not None]):
        summary["never_read"] = never
    return summary


def summary_of(runs: list[CellRun], thresholds: dict[str, Any] | None = None) -> dict[str, Any]:
    """The per-setting summary (``raw/trials.json``) of ``runs``, as :func:`run_trials` writes it."""
    return _summary(runs, thresholds)


def _plan(quest_root: Path, module: Path | str, grid: dict[str, list[Any]], *, runs_per_setting: int, base_seed: int,
          deterministic: bool, folder: Path, out_name: str, keep_spec: bool = False,
          paired: bool = False, thresholds: dict[str, Any] | None = None,
          in_each_run: dict[str, list[Any]] | None = None, first: int | None = None,
          cell_list: list[dict[str, Any]] | None = None, offset: int = 0, kind: str = "scan") -> list[dict[str, Any]]:
    """Write one spec per cell (the simulation file, the entry, the cell, its trials with their seeds, a nonce) into
    ``folder`` and return the plan: per cell its key, cell, trials, nonce, and the spec and results paths relative to
    ``quest_root``. ``in_each_run``: the values every run goes through together; the cell a run is given holds each such
    list whole, and the run may return a number per value (:func:`core.in_run.read_returned`). A part of the study that gives
    its settings fewer runs than ``runs_per_setting`` gets those (:func:`core.optimise_search.runs_of`)."""
    quest_root = Path(quest_root)
    entry = "run_cell" if deterministic else "run_trial"
    most = 1 if deterministic else max(1, int(runs_per_setting))
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    levels = _in_run.level_cells(inside)
    plan = []
    # ``cell_list`` (with ``offset``, the plan's index of its first cell): a batch of a study planned a batch at a time.
    for index, cell in enumerate(cell_list if cell_list is not None else cells(grid, first), start=offset):
        key = cell_key(cell)
        trials = [{"trial": t, "seed": None if deterministic else trial_seed(base_seed, "" if paired else key, t)}
                  for t in range(_search.runs_of(grid, cell, most))]
        spec_path = folder / f"cell{index}.json"
        out_path = folder / out_name.format(index=index)
        out_path.unlink(missing_ok=True)
        Path(str(out_path) + OPENED_SUFFIX).unlink(missing_ok=True)
        nonce = hashlib.sha256(f"{time.time_ns()}|{index}|{id(trials)}".encode()).hexdigest()[:24]
        spec = {"module": str(module).replace("\\", "/"), "entry": entry,
                "cell": {**cell, **inside}, "kind": kind,
                "levels": _in_run.levels_json(levels),
                "trials": trials, "nonce": nonce, "keep_spec": keep_spec,
                "thresholds": dict(thresholds or {})}
        spec_path.write_text(json.dumps(spec, default=str), encoding="utf-8")
        plan.append({"index": index, "key": key, "cell": cell, "levels": levels, "trials": trials, "nonce": nonce,
                     "entry": entry, "spec_data": spec,  # kept in memory: reading a file just written is the slow part of grouping
                     "spec": spec_path.relative_to(quest_root).as_posix(),
                     "out": out_path.relative_to(quest_root).as_posix()})
    return plan


def _collect(quest_root: Path, plan: list[dict[str, Any]], results: dict[int, Any], *, run_id: str,
             thresholds: dict[str, Any] | None, not_reported: str, walls: dict[int, float] | None = None,
             most_at_once: int = 0, subset: dict[str, str] | None = None) -> TrialRun:
    """Read each cell's results file, keep the rows the harness FI started wrote (the cell's nonce, a trial it was
    given, reported once, with the seed it was given), and write the ledger and the summary. ``results`` holds each
    cell's process result by index (a cluster task has none: ``not_reported`` says why a trial is missing then).
    ``subset``: the means a run has no value of when a proportion does not count it (:func:`core.metric_spec.only_counted`)."""
    quest_root = Path(quest_root)
    raw = quest_root / RAW_DIRNAME
    raw.mkdir(parents=True, exist_ok=True)
    ledger = raw / LEDGER_NAME
    with open(ledger, "w", encoding="utf-8") as fh:
        runs = _collect_cells(quest_root, plan, results, fh, run_id=run_id, not_reported=not_reported, walls=walls,
                              subset=subset)
    summary = raw / SUMMARY_NAME
    summary.write_text(json.dumps(_summary(runs, thresholds), indent=1, allow_nan=True), encoding="utf-8")
    return TrialRun(cells=runs, ledger_path=ledger, summary_path=summary, most_at_once=most_at_once)


_NONCE_IN_LINE = re.compile(rb'"nonce":\s*"([^"]*)"')
_DURATION_IN_LINE = re.compile(rb'"duration_s":\s*([0-9.eE+-]+)')


class RowLines:
    """The lines of results files by the setting that wrote them (its nonce). A file that many settings share is read once
    for all of them, and read on from where it stopped while it grows: read again for each setting, the results of a study
    of hundreds of thousands of settings in shared processes, computed in minutes, took days to take in."""

    #: How many of a setting's latest trials say what its next ones take: a setting that ran beside many others goes faster
    #: once they are done, and the mean over all its trials would not follow.
    LATEST = 5

    def __init__(self, root: Path | str, *, running: bool = False) -> None:
        """``running``: the settings are being run now, each in its own copy of the quest, and its file is read there."""
        self._root = Path(root)
        self._quest = str(self._root.resolve()) if running else ""
        self._read_at: dict[str, Path] = {}  # where each file was read last
        self._files: dict[str, tuple[int, bytes, dict[str, list[tuple[int, int, bool]]]]] = {}
        self._seconds: dict[str, dict[str, collections.deque[float]]] = {}  # per file and setting: its latest trials' seconds
        self._now: set[str] = set()  # the files brought up to date since the last sweep()

    def sweep(self) -> "RowLines":
        """What the files hold now: each file asked for from here on is looked at again (once)."""
        self._now.clear()
        return self

    def _of(self, out: str) -> dict[str, list[tuple[int, int, bool]]]:
        """``{nonce: [(start, end, whether the line has a status)]}`` of one results file."""
        if not self._quest or out in self._now:
            return self._read(out, self._root / out)
        with _outside.running_file(self._quest, out) as path:
            if path is None:  # on its way from the copy to the quest: what was read last
                return self._files.get(out, (0, b"", {}))[2]
            if self._read_at.get(out) != path:
                self._read_at[out] = path
                self._files.pop(out, None)
                self._seconds.pop(out, None)
            return self._read(out, path)

    def _read(self, out: str, path: Path) -> dict[str, list[tuple[int, int, bool]]]:
        upto, head, index = self._files.get(out, (0, b"", {}))
        seconds = self._seconds.setdefault(out, {})
        if out in self._now:
            return index
        self._now.add(out)
        try:
            with open(path, "rb") as fh:
                if fh.read(len(head)) != head:  # another file under the same name: read from its start
                    upto, head, index = 0, b"", {}
                    seconds.clear()
                fh.seek(0, 2)
                if fh.tell() < upto:
                    upto, head, index = 0, b"", {}
                    seconds.clear()
                fh.seek(upto)
                at = upto
                for line in fh:
                    end = at + len(line)
                    found = _NONCE_IN_LINE.search(line)
                    if not line.endswith(b"\n"):
                        try:
                            json.loads(line)
                        except ValueError:
                            break  # still being written: read again from its start next time
                    if found:
                        nonce, status = found.group(1).decode("utf-8", "replace"), b'"status"' in line
                        index.setdefault(nonce, []).append((at, end, status))
                        took = _DURATION_IN_LINE.findall(line) if status else []
                        if took:  # the last one: FI writes its own after the values the simulation returned
                            with contextlib.suppress(ValueError):
                                seconds.setdefault(nonce, collections.deque(maxlen=self.LATEST)).append(float(took[-1]))
                    head = head or line[:200]
                    at = end
        except OSError:  # not there yet, or held by another program: the next setting asks again
            self._files.pop(out, None)
            self._seconds.pop(out, None)
            self._now.discard(out)
            return {}
        self._files[out] = (at, head, index)
        return index

    def trials(self, task: dict[str, Any]) -> int:
        """How many trials of a setting its results file holds."""
        return sum(1 for _start, _end, status in self._of(task["out"]).get(task["nonce"], ()) if status)

    def trial_seconds(self, task: dict[str, Any]) -> float | None:
        """What a trial of a setting takes now: the mean of its :data:`LATEST` latest; ``None`` when none was timed."""
        self._of(task["out"])
        took = self._seconds.get(task["out"], {}).get(task["nonce"])
        return sum(took) / len(took) if took else None

    def lines(self, task: dict[str, Any]) -> list[str]:
        """A setting's own lines of its results file, in the order written."""
        places = self._of(task["out"]).get(task["nonce"])
        if not places:
            return []
        try:
            with open(self._root / task["out"], "rb") as fh:
                out = []
                for start, end, _status in places:
                    fh.seek(start)
                    out.append(fh.read(end - start).decode("utf-8"))
                return out
        except (OSError, UnicodeDecodeError):
            return []


def _collect_cells(quest_root: Path, plan: list[dict[str, Any]], results: dict[int, Any], fh: Any, *, run_id: str,
                   not_reported: str, walls: dict[int, float] | None = None,
                   subset: dict[str, str] | None = None) -> list["CellRun"]:
    """Each cell's rows (see :func:`_collect`), with the ledger written to ``fh`` as they are read."""
    runs: list[CellRun] = []
    files = RowLines(quest_root)
    for task in plan:
        key, trials, nonce = task["key"], task["trials"], task["nonce"]
        per_cell = len(trials)
        _append(fh, {"event": "planned", "run_id": run_id, "cell": key, "trials": per_cell,
                         "entry": task["entry"], "at": time.time()})
        result = results.get(task["index"])
        run = CellRun(key=key, cell=task["cell"], planned=per_cell, levels=task.get("levels") or [],
                      returncode=getattr(result, "returncode", None) if result is not None else None,
                      timed_out=bool(getattr(result, "timed_out", False)),
                      stderr=(getattr(result, "stderr", "") or "") if result is not None else "",
                      wall_s=(walls or {}).get(task["index"]))
        reported: dict[int, dict[str, Any]] = {}
        twice: set[int] = set()
        out_path = quest_root / task["out"]
        try:
            seen = json.loads(Path(str(out_path) + OPENED_SUFFIX).read_text(encoding="utf-8"))
            if isinstance(seen, dict) and isinstance(seen.get("opened"), list):
                run.opened = sorted({str(x) for x in seen["opened"]})
        except (OSError, ValueError):
            pass
        for line in files.lines(task):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or row.get("nonce") != nonce:
                continue  # not written by the harness FI started for this cell
            if row.get("load_error"):
                run.load_error = str(row["load_error"])
            elif isinstance(row.get("trial"), int) and row["trial"] in range(per_cell):
                if row["trial"] in reported:
                    twice.add(row["trial"])
                reported.setdefault(row["trial"], row)
        if run.load_error:
            why_missing = f"the simulation could not be loaded ({run.load_error})"
        elif result is None:
            why_missing = not_reported
        elif run.timed_out:
            why_missing = OUT_OF_TIME
        elif result.returncode == 0:
            why_missing = "the cell's process ended normally but never reported this trial"
        else:
            why_missing = f"the cell's process stopped (exit code {result.returncode}) before this trial"
        for t in trials:
            row = reported.get(t["trial"]) or {"trial": t["trial"], "seed": t["seed"], "status": "failed",
                                              "reason": why_missing}
            if row.get("seed") != t["seed"]:
                row = {**row, "status": "failed", "reason": "the reported seed is not the one FI gave this trial"}
            if t["trial"] in twice:
                row = {**row, "status": "failed", "reason": "this trial was reported more than once"}
            if subset and isinstance(row.get("values"), dict):
                row = {**row, "values": _metric_spec.only_counted(row["values"], subset)}
            run.rows.append(row)
            _append(fh, {
                "event": "trial", "run_id": run_id, "cell": key, "trial": t["trial"], "seed": t["seed"],
                "status": "ok" if row.get("status") == "ok" else "failed",
                **({"reason": row["reason"]} if row.get("reason") else {}),
                "duration_s": row.get("duration_s"),
                "values_sha256": hashlib.sha256(
                    json.dumps(row.get("values") or {}, sort_keys=True, allow_nan=True).encode("utf-8")
                ).hexdigest(),
                "warnings": len(row.get("warnings") or []),
            })
        runs.append(run)
    return runs


async def run_trials(
    executor: Any, python: Path | str, quest_root: Path, module: Path | str, grid: dict[str, list[Any]], *,
    runs_per_setting: int, base_seed: int, deterministic: bool, timeout_s: int, env: dict[str, str] | None = None,
    run_id: str = "", thresholds: dict[str, Any] | None = None, paired: bool = False, on_plan: Any = None,
    in_each_run: dict[str, list[Any]] | None = None, log: Any = None, at_once: int = 1, cost: Any = None,
    first_cells: int | None = None, per_process: int = 1, groups: list[list[str]] | None = None,
    group_allowance_s: float | None = None, reuse: "GroupedRun | None" = None,
    cell_list: list[dict[str, Any]] | None = None, order: str = "plan", kind: str = "scan",
    subset: dict[str, str] | None = None,
) -> TrialRun:
    """Run every cell of ``grid`` in its own process and record every trial (see the module docstring). ``module`` is
    the simulation file relative to ``quest_root``; ``timeout_s`` bounds the whole study. ``on_plan(plan)`` is told the
    plan before the first cell runs (for a progress line while it does). ``at_once``: how many cells run at the same
    time (:func:`settings_at_once`); ``cost(cell)``: what a cell is expected to cost, when known, so the costliest start
    first and none is left to run alone at the end. ``per_process``: how many settings share one
    process (default 1, one process per setting; more only after :func:`measure_grouping` showed the same numbers).
    The ledger and the summary are the same whatever the settings per process are. ``reuse``: the first run of
    :func:`measure_grouping` (:class:`GroupedRun`); when it is this very study (:meth:`GroupedRun.problem` finds nothing
    against it) its processes are not started again and their results are the run's, else the study runs as usual and the
    log says why. ``cell_list``: run only these settings of ``grid``, in this order (a rerun of the settings an earlier run
    of the study delivered numbers for, :mod:`core.rerun_check`); not with ``first_cells`` or ``reuse``. ``order``:
    :data:`ORDER_PLAN` (the plan's order, as always) or :data:`ORDER_SPREAD` for a study cut at the time limit: the
    settings start in an order that reaches every value of every setting early (:func:`core.optimise_search.iter_spread_cells`;
    with ``first_cells`` the first of that order are planned, lazily). The ledger and the summary keep the plan's order.
    ``kind``: what each trial is told it is (``"scan"``; ``"search"`` for the designs of a search evaluated again).
    ``subset``: as in :func:`_collect`."""
    quest_root = Path(quest_root)
    work = quest_root / ".fi" / "trials"
    work.mkdir(parents=True, exist_ok=True)
    harness = quest_root / HARNESS_PATH
    harness.write_text(HARNESS_SOURCE, encoding="utf-8")  # fresh every run: nothing the experiment wrote is run
    if int(per_process or 1) > 1 or groups:
        (quest_root / GROUP_HARNESS_PATH).write_text(GROUP_HARNESS_SOURCE, encoding="utf-8")
    (quest_root / RUN_RECORD).unlink(missing_ok=True)  # an earlier run's record never stands beside this run's ledger
    if cell_list is not None and (first_cells is not None or reuse is not None):
        raise ValueError("run_trials: cell_list runs the settings it names, so it takes no first_cells or reuse")
    lazy = first_cells is not None
    spread = order == ORDER_SPREAD and cell_list is None
    ranks: dict[str, Any] = {}  # a lazily planned spread-out study: each planned setting's place in the plan's order
    plan: list[dict[str, Any]] = []
    reused: dict[int, tuple[Any, float]] = {}
    units_now: list[dict[str, Any]] | None = None
    if reuse is not None:
        why_not = reuse.problem(quest_root, module, grid, runs_per_setting=runs_per_setting, base_seed=base_seed,
                                deterministic=deterministic, paired=paired, thresholds=thresholds,
                                in_each_run=in_each_run, env=env, at_once=at_once, first_cells=first_cells, groups=groups)
        if why_not:
            reuse.discard()
            if log is not None:
                log.warning("[execute] The first run of the shared-process check is not used as the run (%s); the study "
                            "runs as usual.", why_not)
        else:
            plan, units_now, reused = reuse.plan, reuse.units, dict(reuse.results)
            if log is not None:
                log.info("[execute] The first run of the shared-process check (%d settings, %d processes, %.0f seconds) "
                         "was this very study with the same seeds: its results are the run's, so the study is not run "
                         "again.", len(plan), len(units_now), reuse.wall_s)
            if on_plan is not None:
                on_plan(plan)
    if not lazy and not reused:
        plan = _plan(quest_root, module, grid, runs_per_setting=runs_per_setting, base_seed=base_seed,
                     deterministic=deterministic, folder=work, out_name="cell{index}.out.jsonl", paired=paired,
                     thresholds=thresholds, in_each_run=in_each_run, cell_list=cell_list, kind=kind)
        if on_plan is not None:
            on_plan(plan)
    results: dict[int, Any] = {}
    running = [0, reuse.most_at_once if reused and reuse is not None else 0]  # settings running now, and the most at once
    walls: dict[int, float] = {}  # each setting's process, start to end (what code/run.py spends on it, one at a time)
    # Each cell runs from a copy of code/ outside the quest folder (core/outside_run.py): FI's records (needs/, .fi/)
    # are not next to the code; FI's harness, the cell's spec and its results file come and go by FI's own list.
    executor = _outside.OutsideExecutor(executor, quest_root, log=log)
    started = time.monotonic()  # timeout_s bounds the whole study, as it bounded one simulation script before
    gate = _execution.SettingsGate(int(at_once or 1), log=log)  # fewer at once when the memory would not hold them
    executor.meter = gate.note
    # Each process its share of the cores: of the quest's share in a fleet.
    env = _execution.threads_beside(env, int(at_once or 1), _execution.quest_cores(executor))

    async def start(task: dict[str, Any], fresh: bool = False) -> tuple[Any, float]:
        """One process for ``task`` (a setting, or a group of settings): its result and its time. A group may take the sum of
        its settings' allowances (at most what is left of the study's time)."""
        if not fresh and task["index"] in reused:
            return reused[task["index"]]  # run by the shared-process check, as this run would have run it
        left = int(timeout_s - (time.monotonic() - started))
        if left <= 0:
            return type("NotRun", (), {"returncode": -1, "timed_out": True, "stderr": ""})(), 0.0
        began = time.monotonic()
        running[0] += 1
        running[1] = max(running[1], running[0])
        try:
            result = await executor.execute(
                [str(python), (GROUP_HARNESS_PATH if task.get("members") else HARNESS_PATH).as_posix(), task["spec"], task["out"],
                 task["out"] + OPENED_SUFFIX],
                cwd=quest_root, timeout_s=max(1, min(left, math.ceil(task["allowance_s"])) if task.get("allowance_s") else left),
                env=env,
            )
        finally:
            running[0] -= 1
        return result, time.monotonic() - began

    async def alone(member: dict[str, Any]) -> None:
        """A setting of a group that did not finish, run again in a process of its own (in a slot of its own)."""
        async with gate.slot():
            _alone(quest_root, member)
            again, took = await start(member, fresh=True)
            results[member["index"]] = again
            if took:
                walls[member["index"]] = took

    async def one(task: dict[str, Any]) -> None:
        members = task.get("members")
        unfinished: list[dict[str, Any]] = []
        async with gate.slot():
            result, took = await start(task)
            if not members:
                results[task["index"]] = result
                if took:
                    walls[task["index"]] = took
                return
            # A group: each setting has the process's end and its own lines of stderr, and an equal share of its time.
            parts = _stderr_parts(result, members)
            timed_out = bool(getattr(result, "timed_out", False))
            bad = timed_out or getattr(result, "returncode", 0) not in (0, None)
            hung: dict[str, Any] | None = None
            rows = RowLines(quest_root)
            for number, member in enumerate(members):
                if took:
                    walls[member["index"]] = took / len(members)
                if not bad or _reported_trials(rows, member) >= len(member["trials"]):
                    # a setting that reported everything ends as a process of its own would end
                    results[member["index"]] = _ProcessEnd(result, clean=True, stderr=parts[number])
                elif timed_out and not took:
                    results[member["index"]] = _ProcessEnd(result, stderr=parts[number])  # nothing was started
                elif timed_out and hung is None:
                    hung = member  # the setting running when the group's time ran out
                else:
                    unfinished.append(member)
            if hung is not None:
                # A setting is out of time only by its own run: the one that was running when the group was cut goes first,
                # alone, with the time one process per setting would give it, then the rest.
                unfinished.insert(0, hung)
        # The settings that had not finished when the process died or the time ran out run again, one to a process, as they
        # would have without sharing: a setting that kills or hangs its process costs only itself.
        if unfinished:
            await asyncio.gather(*(alone(member) for member in unfinished))

    try:
        if units_now is not None:
            await asyncio.gather(*(one(unit) for unit in units_now))
        elif not lazy:
            # A study cut at the time limit starts its settings spread over the plan's values; the plan itself (the ledger's
            # order) stays the plan's.
            started_in = _spread_ranked(plan, grid) if spread else plan
            await asyncio.gather(*(one(unit) for unit in _units(quest_root, started_in, per_process, cost, work, groups=groups, allowance_s=group_allowance_s)))
        else:
            # More settings than FI lists: the first of them are planned and run a batch at a time, so the time before the
            # first trial is one batch's, and the study's time limit decides how many batches there are. A setting never
            # planned is not in the ledger (the paper says how many were: core/disclosure.py).
            batch = max(64, 4 * int(at_once or 1))
            source = itertools.islice(_spread_source(grid, ranks) if spread else _search.iter_grid_cells(grid),
                                      max(1, int(first_cells)))
            # A setting starts only with a whole second left (start() above); a batch planned with less would not run one
            # setting and would only fill the folder with specs until the clock ran out.
            while timeout_s - (time.monotonic() - started) >= 1:
                cells_now = list(itertools.islice(source, batch))
                if not cells_now:
                    break
                part = _plan(quest_root, module, grid, runs_per_setting=runs_per_setting, base_seed=base_seed,
                             deterministic=deterministic, folder=work, out_name="cell{index}.out.jsonl", paired=paired,
                             thresholds=thresholds, in_each_run=in_each_run, cell_list=cells_now, offset=len(plan))
                plan.extend(part)
                if on_plan is not None:
                    on_plan(plan)
                await asyncio.gather(*(one(unit) for unit in _units(quest_root, part, per_process, cost, work, groups=groups, allowance_s=group_allowance_s)))
    finally:
        await executor.settle()
        if reused:
            (work / "at_once.json").unlink(missing_ok=True)  # the memory of the processes was not metered by this call
        elif gate.at_once > 1:
            with contextlib.suppress(OSError):
                (work / "at_once.json").write_text(json.dumps(gate.record()), encoding="utf-8")
    if lazy and spread:
        plan.sort(key=lambda task: ranks[task["key"]])  # the ledger lists what ran in the plan's order
    run = _collect(quest_root, plan, results, run_id=run_id, thresholds=thresholds, not_reported="", walls=walls,
                   most_at_once=running[1], subset=subset)
    run.per_process = max([1, *(len(g) for g in groups or [])]) if groups else max(1, int(per_process or 1))
    if reused and reuse is not None:
        run.wall_s = reuse.wall_s
    return run


#: The order a study's settings start in: the plan's own (every study that fits), or spread over the plan's values (a study
#: cut at the time limit, so the part that runs reaches every value of every setting early; core/run_checks.py sets it).
ORDER_PLAN = "plan"
ORDER_SPREAD = "spread"


def _spread_source(grid: dict[str, list[Any]], ranks: dict[str, Any]) -> Any:
    """The settings of ``grid`` in the spread-out order (:func:`core.optimise_search.iter_spread_indexes`), lazily, each
    one's place in the plan's order put into ``ranks`` (by its key) as it is taken."""
    axes = list(grid.items())
    position = _search.plan_position(grid)
    for picked in _search.iter_spread_indexes(grid):
        cell = {a: v[i] for (a, v), i in zip(axes, picked)}
        ranks[cell_key(cell)] = position(picked)
        yield cell


def _spread_ranked(plan: list[dict[str, Any]], grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """The tasks of a plan listed whole, in the spread-out order of ``grid``'s settings (a task the order does not name
    keeps its place after them)."""
    rank = {cell_key(c): i for i, c in enumerate(_search.iter_spread_cells(grid))}
    return sorted(plan, key=lambda task: (rank.get(task["key"], len(rank)), task["index"]))


class _ProcessEnd:
    """The end of a process shared by several settings, as every setting but the first sees it (its warnings are the first's).
    ``clean``: the setting reported everything before the process died, so it ends as a process of its own would."""

    def __init__(self, result: Any, clean: bool = False, stderr: str = "") -> None:
        self.returncode = 0 if clean else getattr(result, "returncode", None)
        self.timed_out = False if clean else bool(getattr(result, "timed_out", False))
        self.stderr = stderr


def _units(quest_root: Path, part: list[dict[str, Any]], per_process: int, cost: Any, folder: Path,
           reverse: bool = False, groups: list[list[str]] | None = None, allowance_s: float | None = None) -> list[dict[str, Any]]:
    """What starts a process: each setting of ``part`` (the costliest first when ``cost`` can tell), or groups of settings
    that share one process: the ``groups`` given (lists of setting keys, as the check of the numbers ran them), else
    ``per_process`` settings to a group, dealt out round the groups in that order so every group holds some of the costly
    ones. A group has one spec (the members' own cells, trials and nonces) and one results file; each member's ``out`` is
    that file, and its rows are told apart by its nonce. A group may take ``allowance_s`` (the measured time of a group,
    padded) or, without it, the sum of its members' allowances (the sizing's margin times the setting's expected cost) when
    ``cost`` can tell; each member's share is its own part of that. ``reverse``: each group runs its settings in the opposite
    order (the check of the numbers runs the groups both ways). A setting no group names runs in a process of its own."""
    from .run_estimate import SAFETY

    ordered = _costliest_first(part, cost)
    if groups:
        by_key = {t["key"]: t for t in ordered}
        used: set[str] = set()
        chunks: list[list[dict[str, Any]]] = []
        for names in groups:
            chunk = [by_key[k] for k in names if k in by_key and k not in used]
            used.update(t["key"] for t in chunk)
            if chunk:
                chunks.append(chunk)
        chunks += [[t] for t in ordered if t["key"] not in used]
    elif int(per_process or 1) <= 1 or len(ordered) < 2:
        return ordered
    else:
        count = math.ceil(len(ordered) / int(per_process))
        chunks = [ordered[g::count] for g in range(count)]
    units: list[dict[str, Any]] = []
    for members in chunks:
        if reverse:
            members = members[::-1]
        if len(members) == 1:
            units.append(members[0])
            continue
        specs = []
        for m in members:
            path = quest_root / m["spec"]
            specs.append(m.get("spec_data") or json.loads(path.read_text(encoding="utf-8")))
            path.unlink(missing_ok=True)
            m["alone"] = (m["spec"], m["out"], specs[-1])
            m["allowance"] = _allowance(cost, m["cell"], SAFETY)
        first, gid = specs[0], members[0]["index"]
        spec_path, out_path = folder / f"group{gid}.json", folder / f"group{gid}.out.jsonl"
        out_path.unlink(missing_ok=True)
        Path(str(out_path) + OPENED_SUFFIX).unlink(missing_ok=True)
        spec_path.write_text(json.dumps({
            "module": first["module"], "entry": first["entry"], "kind": first.get("kind"),
            "thresholds": first.get("thresholds") or {}, "keep_spec": first.get("keep_spec", False), "nonce": "",
            "members": [{"cell": s["cell"], "levels": s.get("levels"), "trials": s["trials"], "nonce": s["nonce"]}
                        for s in specs]}, default=str), encoding="utf-8")
        rel_out = out_path.relative_to(quest_root).as_posix()
        for m in members:
            m["out"] = rel_out
        allowed = [m["allowance"] for m in members]
        units.append({"index": gid, "spec": spec_path.relative_to(quest_root).as_posix(), "out": rel_out, "members": members,
                      "allowance_s": allowance_s if allowance_s else (sum(allowed) if all(a is not None for a in allowed) else None)})
    return units


def _allowance(cost: Any, cell: dict[str, Any], margin: float) -> float | None:
    """The seconds a setting is allowed in a shared process: the sizing's margin times what FI timed it to cost; ``None``
    when FI has no cost for it."""
    if cost is None:
        return None
    try:
        value = float(cost(cell)) * margin
    except Exception:  # noqa: BLE001 -- a cost that cannot be worked out leaves the setting without an allowance
        return None
    return value if math.isfinite(value) and value > 0 else None


def _stderr_parts(result: Any, members: list[dict[str, Any]]) -> list[str]:
    """A shared process's stderr cut into each setting's own lines. The harness writes a line holding a marker and the
    setting's nonce before each setting, after a newline of its own, so what a setting printed without a final newline is not
    joined to it; the markers do not reach the text. What comes before the first marker is the first setting's."""
    text = getattr(result, "stderr", "") or ""
    index = {m["nonce"]: i for i, m in enumerate(members)}
    parts: list[str] = ["" for _ in members]
    current, at = 0, 0
    for found in re.finditer(r"(?:\r?\n)?" + re.escape(STDERR_MARK) + r"([0-9a-f]+)\r?\n", text):
        parts[current] += text[at:found.start()]
        current, at = index.get(found.group(1), current), found.end()
    parts[current] += text[at:]
    return [p if not p or p.endswith("\n") else p + "\n" for p in parts]


def _reported_trials(rows: RowLines, task: dict[str, Any]) -> int:
    """How many of the setting's trials its (group's) results file holds, by the setting's own nonce."""
    seen: set[Any] = set()
    for line in rows.lines(task):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("nonce") == task["nonce"] and "trial" in row and not row.get("load_error"):
            seen.add(row["trial"])
    return len(seen)


def _alone(quest_root: Path, task: dict[str, Any]) -> None:
    """Give a setting of a group that died its own spec and results file again (the same trials, seeds and nonce)."""
    spec_rel, out_rel, spec = task["alone"]
    (quest_root / spec_rel).write_text(json.dumps(spec, default=str), encoding="utf-8")
    (quest_root / out_rel).unlink(missing_ok=True)
    task["spec"], task["out"] = spec_rel, out_rel


@dataclass
class Grouping:
    """What :func:`measure_grouping` found: whether settings may share a process."""

    #: Every number of every setting was the same in the two shared runs (and the sample run alone).
    same: bool = False
    settings: int = 0
    #: How many settings were also run in a process of their own.
    alone: int = 0
    #: Seconds the longest shared run took, and the whole check.
    pass_s: float = 0.0
    elapsed_s: float = 0.0
    #: The numbers not compared: they change each time a setting is run again on its own (a timing).
    not_compared: list[str] = field(default_factory=list)
    #: Where the numbers differed, as ``(setting, trial, name)`` text.
    differences: list[str] = field(default_factory=list)
    #: One plain sentence for the run log.
    says: str = ""
    #: The groups that were run (lists of setting keys), the seconds all of them took together (one trial count: the
    #: runs per setting checked), and whether a group went past the time it was allowed.
    groups: list[list[str]] = field(default_factory=list)
    forward_s: float = 0.0
    runs_checked: int = 1
    too_long: bool = False
    #: The first run, kept as the study's own when it can stand for it (``same``, and it ran every setting to the end);
    #: ``None`` when it cannot, and then nothing of it is left in the quest.
    reuse: "GroupedRun | None" = None


@dataclass
class GroupedRun:
    """The first run of :func:`measure_grouping` (every setting of the study, in groups, planned and recorded exactly as
    :func:`run_trials` plans and records them, in ``.fi/trials/``), kept so that the real run does not run those settings
    again. It stands for the real run only while the real run would be the same: the same settings, trials and seeds, the
    same code, environment and parallelism (:meth:`problem`)."""

    quest_root: Path
    plan: list[dict[str, Any]]
    units: list[dict[str, Any]]
    #: Each process's result and seconds, by the unit's index.
    results: dict[int, tuple[Any, float]]
    groups: list[list[str]]
    #: What the run was given, to compare with what the real run is given.
    params: dict[str, Any]
    code: dict[str, str]
    wall_s: float = 0.0
    most_at_once: int = 0

    def problem(self, quest_root: Path, module: Path | str, grid: dict[str, list[Any]], *, runs_per_setting: int,
                base_seed: int, deterministic: bool, paired: bool, thresholds: dict[str, Any] | None,
                in_each_run: dict[str, list[Any]] | None, env: dict[str, str] | None, at_once: int,
                first_cells: int | None, groups: list[list[str]] | None) -> str:
        """Why this run is not the real run's, as one plain clause; ``""`` when it is."""
        if first_cells is not None:
            return "the study has more settings than FI lists and is run a batch at a time"
        if Path(quest_root) != self.quest_root:
            return "it was run in another folder"
        wanted = dict(
            module=str(module).replace("\\", "/"), deterministic=bool(deterministic), paired=bool(paired),
            base_seed=int(base_seed), thresholds=dict(thresholds or {}),
            inside={str(k): list(v) for k, v in (in_each_run or {}).items()},
            env=dict(env or {}), at_once=max(1, int(at_once or 1)))
        for name, value in wanted.items():
            if self.params.get(name) != value:
                return f"its {name.replace('_', ' ')} is not the real run's"
        per_cell = 1 if deterministic else max(1, int(runs_per_setting))
        if per_cell != self.params.get("trials_per_setting"):
            return (f"it ran {self.params.get('trials_per_setting')} trial(s) of each setting and the real run runs "
                    f"{per_cell}")
        every = cells(grid)
        if len(every) != len(self.plan):
            return "the settings are not the same"
        for task, cell in zip(self.plan, every):
            if task["cell"] != cell or task["key"] != cell_key(cell):
                return "the settings are not the same"
            seeds = [None if deterministic else trial_seed(base_seed, "" if paired else task["key"], t)
                     for t in range(_search.runs_of(grid, cell, per_cell))]
            if [t["seed"] for t in task["trials"]] != seeds:
                return "the seeds are not the ones FI gives the real run"
        if groups is not None and [list(g) for g in groups] != self.groups:
            return "the groups are not the same"
        if not all(u["index"] in self.results for u in self.units):
            return "a process of it has no result"
        for task in self.plan:
            if not (self.quest_root / task["out"]).is_file():
                return "its results were removed"
        from .attempt_records import script_hashes

        if script_hashes(self.quest_root) != self.code:
            return "the code changed since it ran"
        return ""

    def discard(self) -> None:
        """Remove the files this run left in ``.fi/trials/`` (it stands for nothing)."""
        _discard_files(self.quest_root, self.plan, self.units)


def _discard_files(quest_root: Path, plan: list[dict[str, Any]], units: list[dict[str, Any]]) -> None:
    for task in plan:
        for name in ("spec", "out"):
            (quest_root / task[name]).unlink(missing_ok=True)
    for unit in units:
        for name in ("spec", "out"):
            (quest_root / unit[name]).unlink(missing_ok=True)


_ROW_TIMING = ("nonce", "at_s", "duration_s", "warnings", "traceback")


def _exactly(a: Any, b: Any) -> bool:
    """Two values are the very same: numbers equal with ``==`` (two NaNs are the same), containers equal item by item."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_exactly(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_exactly(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def _rows_by_nonce(quest_root: Path, out: str) -> dict[str, dict[Any, dict[str, Any]]]:
    """Each setting's rows (by trial) in a results file, read once."""
    rows: dict[str, dict[Any, dict[str, Any]]] = {}
    try:
        lines = (quest_root / out).read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("nonce"), str) and "trial" in row:
            rows.setdefault(row["nonce"], {}).setdefault(row["trial"], row)
    return rows


def _rows_of_plan(quest_root: Path, plan: list[dict[str, Any]]) -> dict[str, dict[Any, dict[str, Any]]]:
    """``{setting: {trial: row}}`` for a planned run, each results file read once."""
    files: dict[str, dict[str, dict[Any, dict[str, Any]]]] = {}
    out: dict[str, dict[Any, dict[str, Any]]] = {}
    for task in plan:
        if task["out"] not in files:
            files[task["out"]] = _rows_by_nonce(quest_root, task["out"])
        out[task["key"]] = files[task["out"]].get(task["nonce"], {})
    return out


def _row_differences(key: str, trial: Any, a: dict[str, Any] | None, b: dict[str, Any] | None) -> list[str]:
    """Where two rows of the same trial differ (the numbers and what was read from the cell; timings and warnings aside). A
    trial that failed for the same reason both times is the same."""
    if a is None or b is None or a.get("status") != b.get("status"):
        return [f"{key} trial {trial}: no result in one of the two runs"]
    found: list[str] = []
    for name in sorted((a.keys() | b.keys()) - set(_ROW_TIMING)):
        if _exactly(a.get(name), b.get(name)):
            continue
        if name == "values" and isinstance(a.get(name), dict) and isinstance(b.get(name), dict):
            names = [k for k in sorted(a[name].keys() | b[name].keys()) if not _exactly(a[name].get(k), b[name].get(k))]
        else:
            names = [name]
        found.extend(f"{key} trial {trial}: {k}" for k in names)
    return found


def _ended_badly(results: list[Any]) -> str:
    """The first process of the check that did not end normally, with the last line it wrote as its error."""
    bad = next(r for r in results if getattr(r, "returncode", 1) != 0)
    lines = [x.strip() for x in str(getattr(bad, "stderr", "") or "").splitlines() if x.strip()]
    return (f"a process of the check did not end normally: exit code {getattr(bad, 'returncode', None)}"
            + (" (the simulation could not be loaded)" if getattr(bad, "returncode", None) == 3 else "")
            + (f", {lines[-1][:200]}" if lines else ""))


async def measure_grouping(
    executor: Any, python: Path | str, quest_root: Path, module: Path | str, grid: dict[str, list[Any]], *,
    runs_per_setting: int, base_seed: int, deterministic: bool, timeout_s: int, per_process: int, cost: Any,
    max_pass_s: float | None = None, env: dict[str, str] | None = None, thresholds: dict[str, Any] | None = None,
    paired: bool = False, in_each_run: dict[str, list[Any]] | None = None, log: Any = None, at_once: int = 1,
    sample: int = 6,
) -> Grouping:
    """Whether settings may share a process, and how long the run would take that way, by running it. Three runs, on EVERY
    setting of the study:

    1. the groups of ``per_process`` settings that :func:`run_trials` would make (the same order, ``cost`` deciding it),
       ``at_once`` of them at a time, as the run would run them, with the study's own runs per setting when they are at most
       3 (else 3): the seconds it takes (``forward_s``) are the measured time of the grouped run. A group that goes past
       ``max_pass_s`` stops the check (``too_long``);
    2. the same groups with their settings in the opposite order;
    3. ``sample`` settings (the first, the last and settings between) each in a process of their own.

    Settings may share a process only when every number of every setting is the same in 1 and 2 and the sample's numbers
    are the same as in its own processes (``==``, two NaNs the same). State kept between settings (a counter, a memo keyed on
    part of a setting, a flag one branch sets) changes a number in one order or the other. A number that also changes when the
    sample is run alone a second time (a timing) says nothing of sharing and is not compared. Nothing the check writes stays
    in the quest."""
    began = time.monotonic()
    quest_root = Path(quest_root)
    every = cells(grid)
    total = len(every)
    if total < 2 or int(per_process) < 2:
        return Grouping(settings=total, says="a single setting has no process to share")
    runs = 1 if deterministic else min(3, max(1, int(runs_per_setting)))
    trials_dir = quest_root / ".fi" / "trials"
    work = trials_dir / "group_check"
    shutil.rmtree(work, ignore_errors=True)
    for name in ("alone", "again", "reverse"):
        (work / name).mkdir(parents=True)
    trials_dir.mkdir(parents=True, exist_ok=True)
    for path, source in ((HARNESS_PATH, HARNESS_SOURCE), (GROUP_HARNESS_PATH, GROUP_HARNESS_SOURCE)):
        (quest_root / path).parent.mkdir(parents=True, exist_ok=True)
        (quest_root / path).write_text(source, encoding="utf-8")
    box = _outside.OutsideExecutor(executor, quest_root, log=log)
    env_given = dict(env or {})
    env = _execution.threads_beside(env, int(at_once or 1), _execution.quest_cores(executor))
    kw: dict[str, Any] = dict(runs_per_setting=runs, base_seed=base_seed, deterministic=deterministic, paired=paired,
                              thresholds=thresholds, in_each_run=in_each_run)
    count = max(2, min(int(sample), total))
    picks = sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})
    singles = _plan(quest_root, module, grid, folder=work / "alone", out_name="cell{index}.out.jsonl",
                    cell_list=[every[i] for i in picks], **kw)
    # The forward pass is timed over what the run itself does: the plan and the groups it builds, the processes, and reading
    # the rows back (``setup_s`` here, ``collect_s`` below), so its price is the run's, not only the processes'.
    singles_again = _plan(quest_root, module, grid, folder=work / "again", out_name="cell{index}.out.jsonl",
                          cell_list=[every[i] for i in picks], **kw)
    began_forward = time.monotonic()
    # The first run is planned where the real run plans its own (``.fi/trials/``), so it can stand for it (:class:`GroupedRun`).
    from .attempt_records import script_hashes

    code_before = script_hashes(quest_root)
    forward = _plan(quest_root, module, grid, folder=trials_dir, out_name="cell{index}.out.jsonl", cell_list=every, **kw)
    units_f = _units(quest_root, forward, per_process, cost, trials_dir)
    setup_s = time.monotonic() - began_forward
    reverse = _plan(quest_root, module, grid, folder=work / "reverse", out_name="cell{index}.out.jsonl", cell_list=every, **kw)
    units_r = _units(quest_root, reverse, per_process, cost, work / "reverse", reverse=True)
    groups = [[m["key"] for m in u["members"]] if u.get("members") else [u["key"]] for u in units_f]
    limit = max(30, int(timeout_s))
    ended: dict[str, list[Any]] = {"forward": [], "rest": []}
    finished: dict[int, tuple[Any, float]] = {}
    busy = [0, 0]

    async def run_all(tasks: list[tuple[dict[str, Any], bool]], label: str, timeout: float) -> float:
        gate = asyncio.Semaphore(max(1, int(at_once or 1)))
        t0 = time.monotonic()

        async def run(task: dict[str, Any], shared: bool) -> None:
            async with gate:
                harness = GROUP_HARNESS_PATH if shared and task.get("members") else HARNESS_PATH
                left = timeout - (time.monotonic() - t0)  # the whole pass has this time, not each process
                began_one = time.monotonic()
                busy[0] += 1
                busy[1] = max(busy[1], busy[0])
                try:
                    done = await box.execute([str(python), harness.as_posix(), task["spec"], task["out"]],
                                             cwd=quest_root, timeout_s=max(1, int(left)), env=env)
                finally:
                    busy[0] -= 1
                ended[label].append(done)
                if label == "forward":
                    finished[task["index"]] = (done, time.monotonic() - began_one)

        await asyncio.gather(*(run(t, s) for t, s in tasks))
        return time.monotonic() - t0

    differences: list[str] = []
    own: set[str] = set()  # numbers that change when a setting is run again on its own: no grouping can keep them
    forward_s = 0.0
    too_long = False
    slow_rest = False
    try:
        deadline = (min(limit, max_pass_s) if max_pass_s else limit) - setup_s
        forward_s = setup_s
        if deadline <= 1:
            too_long = True
        else:
            forward_s += await run_all([(u, True) for u in units_f], "forward", deadline)
        if too_long or any(getattr(r, "timed_out", False) for r in ended["forward"]):
            too_long = True
        elif any(getattr(r, "returncode", 1) != 0 for r in ended["forward"]):
            differences.append(_ended_badly(ended["forward"]))
        else:
            began_collect = time.monotonic()
            rows_f = _rows_of_plan(quest_root, forward)
            forward_s += time.monotonic() - began_collect
            # the other two runs are bounded by twice the forward pass: an order that costs far more is not a study to share
            await run_all([(u, True) for u in units_r] + [(t, False) for t in singles], "rest", min(limit, max(5.0, 2 * forward_s)))
            if any(getattr(r, "timed_out", False) for r in ended["rest"]):
                slow_rest = True
            elif any(getattr(r, "returncode", 1) != 0 for r in ended["rest"]):
                differences.append(_ended_badly(ended["rest"]))
            else:
                rows_r = _rows_of_plan(quest_root, reverse)
                rows_s = _rows_of_plan(quest_root, singles)
                for task in forward:
                    for t in task["trials"]:
                        differences += _row_differences(task["key"], t["trial"], rows_f[task["key"]].get(t["trial"]),
                                                        rows_r.get(task["key"], {}).get(t["trial"]))
                for task in singles:
                    for t in task["trials"]:
                        differences += _row_differences(task["key"], t["trial"], rows_s[task["key"]].get(t["trial"]),
                                                        rows_f.get(task["key"], {}).get(t["trial"]))
                if differences:
                    # A timing, or a draw from an unseeded source, differs from any run to the next: told by the same
                    # settings alone in a process of their own once more, never by its name.
                    ended["again"] = []
                    await run_all([(t, False) for t in singles_again], "again", min(limit, max(5.0, 2 * forward_s)))
                    if all(getattr(r, "returncode", 1) == 0 and not getattr(r, "timed_out", False) for r in ended["again"]):
                        rows_a = _rows_of_plan(quest_root, singles_again)
                        for task in singles:
                            for t in task["trials"]:
                                x, y = (r[task["key"]].get(t["trial"]) or {} for r in (rows_s, rows_a))
                                if x.get("status") == y.get("status") == "ok":
                                    a, b = x.get("values") or {}, y.get("values") or {}
                                    own |= {str(k) for k in a.keys() & b.keys() if not _exactly(a[k], b[k])}
                        differences = [d for d in differences if d.rpartition(": ")[2] not in own]
    except BaseException:
        _discard_files(quest_root, forward, units_f)
        raise
    finally:
        await box.settle()
        shutil.rmtree(work, ignore_errors=True)
    kept = None
    if not (slow_rest or too_long or differences) and len(finished) == len(units_f):
        kept = GroupedRun(
            quest_root=quest_root, plan=forward, units=units_f, results=finished, groups=groups, code=code_before,
            wall_s=forward_s, most_at_once=busy[1],
            params=dict(module=str(module).replace("\\", "/"), deterministic=bool(deterministic), paired=bool(paired),
                        base_seed=int(base_seed), thresholds=dict(thresholds or {}),
                        inside={str(k): list(v) for k, v in (in_each_run or {}).items()},
                        env=env_given, at_once=max(1, int(at_once or 1)), trials_per_setting=runs if not deterministic else 1))
    if kept is None:
        _discard_files(quest_root, forward, units_f)  # the first run stands for nothing: nothing of it stays in the quest
    elapsed = time.monotonic() - began
    common = dict(settings=total, alone=len(singles), pass_s=forward_s, elapsed_s=elapsed, groups=groups, forward_s=forward_s,
                  runs_checked=runs)
    if slow_rest:
        return Grouping(too_long=True, says=(
            f"Settings run one per process: the settings in the opposite order, or each on its own, took more than twice as "
            f"long as the first run ({forward_s:.0f} seconds), so the processes are not shared."), **common)
    if too_long:
        return Grouping(too_long=True, says=(
            f"Settings run one per process: the settings sharing processes had not finished after "
            f"{forward_s:.0f} seconds, longer than the check allows."), **common)
    if differences:
        return Grouping(differences=differences[:20], says=(
            f"Settings run one per process: with the settings sharing processes the numbers differed "
            f"({differences[0]}), so the processes are not shared."), **common)
    return Grouping(True, reuse=kept, differences=[], not_compared=sorted(own), says=(
        f"All {total} settings gave the same numbers in groups of {per_process} sharing a process, in the plan's order and in "
        f"the reverse order, and {len(singles)} of them gave the same numbers in a process of their own."
        + (f" Not compared: {', '.join(sorted(own)[:8])}, which changes each time a setting is run again on its own."
           if own else "")), **common)


def settings_at_once(value: Any, *, cores: int | None = None, fleet: int = 1) -> int:
    """How many settings of the study run at the same time: ``execution.settings_at_once`` as a number (at least 1), or
    for ``"auto"`` every core, shared among the ``fleet`` quests running at once. Measured on a real simulation (32
    evaluations on a 16-core machine with performance and efficiency cores): 8 at once finished 10.1 times faster than one
    at a time, 12 at once 10.9 times, 16 at once 12.0 times, so no core is held back."""
    if isinstance(value, int) and not isinstance(value, bool):
        return max(1, value)
    cores = int(cores or os.cpu_count() or 1)
    return max(1, cores // max(1, int(fleet or 1)))


def _cost_of(task: dict[str, Any], cost: Any) -> float:
    """What ``cost(cell)`` expects of a setting, in seconds; 0 when it cannot tell."""
    if cost is None:
        return 0.0
    try:
        value = float(cost(task["cell"]))
    except Exception:  # noqa: BLE001 -- a cost that cannot be worked out puts the cell where the plan has it
        return 0.0
    return value if math.isfinite(value) else 0.0


def _costliest_first(plan: list[dict[str, Any]], cost: Any) -> list[dict[str, Any]]:
    """The plan's cells in the order they start: the costliest first when ``cost(cell)`` can tell (a tie keeps the plan's
    order), else the plan's order."""
    return list(plan) if cost is None else sorted(plan, key=lambda t: (-_cost_of(t, cost), t["index"]))


def prepare_cluster(quest_root: Path, module: Path | str, grid: dict[str, list[Any]], *, runs_per_setting: int,
                    base_seed: int, deterministic: bool, key: str, paired: bool = False,
                    thresholds: dict[str, Any] | None = None,
                    in_each_run: dict[str, list[Any]] | None = None) -> dict[str, Any]:
    """The job array for a cluster: FI's harness, one spec per setting and the task list in ``job/fi/``, and FI's own
    record of the plan (``.fi/trials/cluster.json``). Kept as it is while ``key`` (:func:`_job_key`: what the job runs)
    is the same, so every check of a submitted job sees the tasks that were submitted. Returns the record."""
    quest_root = Path(quest_root)
    record_path = quest_root / CLUSTER_RECORD
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    if isinstance(record, dict) and record.get("key") == key:
        return record
    folder = quest_root / CLUSTER_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*"):
        if old.is_file():
            old.unlink()
    # A job submitted for an earlier plan is not this plan's: submit.py submits again (its state goes), and the new
    # tasks write to files named for this plan, so a task of the old job still running cannot write into them.
    state = quest_root / "job" / "state.json"
    if state.is_file():
        state.replace(state.with_name("state.previous.json"))  # kept, not deleted: it may name a job still running
    (folder / "harness.py").write_text(HARNESS_SOURCE, encoding="utf-8")
    plan = _plan(quest_root, module, grid, runs_per_setting=runs_per_setting, base_seed=base_seed,
                 deterministic=deterministic, folder=folder, out_name="out{index}-" + key[:10] + ".jsonl", keep_spec=True,
                 paired=paired, thresholds=thresholds, in_each_run=in_each_run)
    harness = (CLUSTER_DIR / "harness.py").as_posix()
    tasks = {
        "count": len(plan),
        "how": "Run task i as: <the cluster's python> " + harness + " <spec> <out> <out>" + OPENED_SUFFIX + ", from the quest folder; one task per "
               "setting, all of them independent. Each writes its results to <out>; FI reads them.",
        "tasks": [{"index": t["index"], "setting": t["key"], "trials": len(t["trials"]),
                   "argv": [harness, t["spec"], t["out"], t["out"] + OPENED_SUFFIX]} for t in plan],
    }
    (folder / TASKS_NAME).write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    from core.attempt_records import script_hashes

    # The code the tasks will import, as it was when they were submitted: compared when their results are collected.
    record = {"key": key, "plan": plan, "code_at_submit": script_hashes(quest_root)}
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, default=str), encoding="utf-8")
    return record


def code_changed_while_queued(quest_root: Path, record: dict[str, Any], *, local: tuple[str, ...] = ()) -> list[str]:
    """The files in ``code/`` (paths relative to it) that differ from when the job was submitted, but for ``local``
    ones (the analysis and the submit script, which run here, not in the tasks); records them in
    ``.fi/trials/cluster.json`` so the attempt's context says its code is not known. A record from before the
    submission was hashed has nothing to compare: it is named as unknown."""
    from core.attempt_records import script_hashes

    quest_root = Path(quest_root)
    before = record.get("code_at_submit")
    if not isinstance(before, dict):
        changed = ["(the code at submission was not recorded)"]
    else:
        now = script_hashes(quest_root)
        # A file the submit script or a task wrote next to the code after submission is not code that changed.
        changed = sorted(f for f in before if f not in local and before.get(f) != now.get(f))
    record["code_changed_while_queued"] = changed
    try:
        (quest_root / CLUSTER_RECORD).write_text(json.dumps(record, default=str), encoding="utf-8")
    except OSError:
        pass
    return changed


def _forget_queued_changes(quest_root: Path) -> None:
    path = Path(quest_root) / CLUSTER_RECORD
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(record, dict) and record.pop("code_changed_while_queued", None) is not None:
        try:
            path.write_text(json.dumps(record, default=str), encoding="utf-8")
        except OSError:
            pass


def collect_cluster(quest_root: Path, record: dict[str, Any], *, run_id: str = "",
                    thresholds: dict[str, Any] | None = None, subset: dict[str, str] | None = None) -> TrialRun:
    """The ledger and the summary from the job array's results, checked as a local run's are."""
    return _collect(Path(quest_root), record.get("plan") or [], {}, run_id=run_id, thresholds=thresholds, subset=subset,
                    not_reported="the cluster task for this setting reported no result for this trial (its own log "
                                 "on the cluster says why)")


def repair_breaks_contract(old: str, new: str, name: str, *, oracles: list[dict[str, Any]] | None = None,
                           trial: bool = False, oracle_bound: bool | None = None, import_why: str = "") -> str:
    """Why a repaired script ``new`` cannot replace ``old`` (``name`` is the file), or ``""`` when it can. Read, not run.

    The contract comes from FI's own records of the file it replaces, not from a list of names: the new text must parse,
    must still bind (define or import) each entry point FI calls that the old one defines (:data:`_ENTRY_RE`: ``run_trial`` / ``run_cell`` of
    simulate.py), and an analysis that printed ``RESULT_JSON`` must still print it. A reply that is a stand-in for the
    script (a bare word such as a placeholder parses as Python and defines nothing) is refused here.

    ``oracles`` is given by a repair made for the oracle checks and adds what those need: in a trial-mode quest
    (``trial``) the module must bind a callable ``oracle`` at its top level (FI takes it from the module when it calls it)
    or every check must have a case FI runs; otherwise the script must carry the ``FI_ORACLE`` marker. Whether it binds one
    is what the module said when FI imported it (``oracle_bound``, from :func:`binds_callable`); only when that import
    failed (``import_why``) or was not made is it read from the code's top level, and the reason says it was read. This is
    the one place that rule is written; every repair path asks it.
    """
    try:
        tree = ast.parse(new or "")
    except (SyntaxError, ValueError) as exc:
        return f"it is not Python that parses ({type(exc).__name__})"
    if not any(not (isinstance(n, ast.Expr) and isinstance(n.value, (ast.Name, ast.Constant))) for n in tree.body):
        return "it holds no code (only a name or a value), so it is not the whole of the script"
    # FI's frame (core/skeleton.py) and the analysis FI writes (derive.py, experiment.py), when the file has FI's text; else
    # nothing here
    if name in ("simulate.py", "fi_frame.py", "derive.py", "experiment.py"):
        from . import skeleton as _skeleton

        framed = _skeleton.repair_problem(old, new, name)
        if framed:
            return framed
    if oracles is not None:
        # what the module binds, as FI imported it; read from the code only when that import failed or was not made
        if trial and not all(_oracle.case_of(o) for o in oracles):
            bound = oracle_bound if oracle_bound is not None else "oracle" in _top_level_names(tree)
            if not bound:
                return NO_ORACLE_WHY + ("" if oracle_bound is not None else
                                        " (read from the code: " + (f"FI's import of it failed, {import_why}"
                                                                    if import_why else "it was not imported") + ")")
        if not trial and "FI_ORACLE" not in new:
            return "it does not honour FI_ORACLE"
    undefined = _called_but_dropped(old, new)
    if undefined:
        return f"it calls {', '.join(undefined)}, which the script had and the reply no longer defines"
    if name == "simulate.py" and (oracles is None or trial):
        lost = sorted((set(_ENTRY_RE.findall(old or "")) & {"run_trial", "run_cell"}) - _top_level_names(tree))
        if lost:
            return f"it does not define {', '.join(lost)}, which FI calls and the script has now"
    elif "RESULT_JSON" in (old or "") and "RESULT_JSON" not in new:
        return "it no longer prints the RESULT_JSON line the script printed"
    return ""


NO_ORACLE_WHY = "it defines no oracle() and some check has no case FI can run"


def needs_oracle(oracles: list[dict[str, Any]] | None, trial: bool) -> bool:
    """Whether a repair for the oracle checks must leave the module with its own ``oracle()``: a trial-mode quest with a
    check that has no case FI runs."""
    return bool(trial and oracles is not None and not all(_oracle.case_of(o) for o in oracles))


async def binds_callable(executor: Any, python: Path | str, quest_root: Path, module: Path | str, name: str, *,
                         timeout_s: int, env: dict[str, str] | None = None, log: Any = None) -> tuple[bool | None, str]:
    """Whether ``module``, imported as FI imports a study when it calls it (its trial harness, in the quest's environment,
    from a copy of code/ outside the quest), binds a callable ``name`` at its top level. Nothing of it is called: the
    harness is given no trial. ``(True | False, "")``, or ``(None, why)`` when the import itself failed or did not end."""
    rows, result = await _run_batch(executor, python, Path(quest_root), module, entry=name, cell={}, trials=[],
                                    timeout_s=timeout_s, env=env, thresholds=None, log=log)
    errors = [str(r["load_error"]) for r in rows if r.get("load_error")]
    # FI's harness says this in its own words when the module has no such function (HARNESS_BODY)
    missing = f"AttributeError: {str(module).replace(chr(92), '/')} has no function {name}()"
    if errors:
        return (False, "") if errors[0].startswith(missing) else (None, errors[0][:300])
    if getattr(result, "timed_out", False) or getattr(result, "returncode", 0) not in (0, None):
        return None, f"the import did not end (exit code {getattr(result, 'returncode', None)})"
    return True, ""


def _parses(text: str) -> bool:
    try:
        ast.parse(text)
    except (SyntaxError, ValueError):
        return False
    return True


def _called_but_dropped(old: str, new: str) -> list[str]:
    """The functions the old script defined at its top level that the new text uses where nothing binds the name: not at the
    module's top level, and not in a scope the use sits in. The scopes are Python's own (``symtable``: nested functions,
    classes, comprehensions, imports and ``global`` as the interpreter resolves them), not a reading of the text. A helper
    left out of a reply that was meant to be the whole script."""
    import symtable

    from .finding_repair import mended

    old = mended(old or "", new or "")[0]

    try:
        # an old script Python cannot read names its functions by their ``def`` lines
        before = ({n.name for n in ast.parse(old).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
                  if _parses(old) else set(re.findall(r"^(?:async[ \t]+)?def[ \t]+(\w+)", old, re.M)))
        module = symtable.symtable(new or "", "<reply>", "exec")
    except (SyntaxError, ValueError):
        return []
    bound = {s.get_name() for s in module.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    dropped = before - bound
    if not dropped:
        return []
    found: set[str] = set()

    def walk(table: "symtable.SymbolTable") -> None:
        for sym in table.get_symbols():
            name = sym.get_name()
            if (name in dropped and sym.is_referenced() and not sym.is_free()
                    and not (sym.is_assigned() or sym.is_imported() or sym.is_namespace() or sym.is_parameter())):
                found.add(name)
        for child in table.get_children():
            walk(child)

    walk(module)
    return sorted(found)


_READS_CELL = re.compile(r"\bcell\s*\[")
def _top_level_names(tree: ast.Module) -> set[str]:
    """The names a module binds at its top level: a ``def``, an assignment with a value, or ``from pkg import run_cell``."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom):  # ``import m as run_cell`` binds a module, which FI cannot call
            names.update(a.asname or a.name for a in node.names)
        elif isinstance(node, ast.Assign) or (isinstance(node, ast.AnnAssign) and node.value is not None):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
    return names


_ENTRY_RE = re.compile(r"^def\s+(run_trial|run_cell|oracle)\s*\(", re.MULTILINE)


def entries(simulate: Path) -> set[str]:
    """Which of ``run_trial`` / ``run_cell`` / ``oracle`` the simulation defines at its top level (read, not run)."""
    try:
        return set(_ENTRY_RE.findall(Path(simulate).read_text(encoding="utf-8")))
    except OSError:
        return set()


TRIAL_AGGREGATE_WHY = ("run_trial must run ONE trial of the setting, and it currently returns the result of run_cell, "
                       "which is the setting's number computed over many trials")

_OWN_MODULE = "simulate"


class _Module:
    """What one reading of simulate.py (never run) says about which function reaches which. A module-level ``def``, a
    module-level name bound to an expression (``_run = run_cell``, ``run_trial = lambda c, t, s: run_cell(c)``,
    ``TABLE = {"a": run_cell}``) and an import (``from x import run_cell as y``) are all followed by name. An attribute
    call counts only when its object is this very module (``import simulate``, ``import x as simulate``); ``obj.run_cell()``
    on any other object is that object's own method and is not this file's ``run_cell``."""

    def __init__(self, source: str) -> None:
        self.ok = True
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            self.ok = False
            return
        self.nodes: dict[str, list[ast.AST]] = {}
        self.alias: dict[str, str] = {}      # an imported name -> the name it stands for in this module
        self.modules: set[str] = {_OWN_MODULE}
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.nodes.setdefault(n.name, []).append(n)
            elif isinstance(n, (ast.Assign, ast.AnnAssign)) and getattr(n, "value", None) is not None:
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        self.nodes.setdefault(t.id, []).append(n.value)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[-1] == _OWN_MODULE:
                        self.modules.add(a.asname or a.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    if a.name in ("run_cell", "run_trial"):
                        self.alias[a.asname or a.name] = a.name
                    elif a.name == _OWN_MODULE:
                        self.modules.add(a.asname or a.name)

    def _names(self, node: ast.AST, *, calls_only: bool) -> set[str]:
        """The module-level names ``node`` refers to. ``calls_only``: only a call, or a function handed to a call as an
        argument (``map(run_trial, ...)``); otherwise any mention (a table of functions, a returned function)."""
        found: set[str] = set()

        # A name the code binds itself (a parameter, an assignment, a loop variable) is that variable, not the module's
        # function of the same name.
        local: set[str] = set()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            local |= {x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, *filter(None, (a.vararg, a.kwarg)))}
        local |= {x.id for x in ast.walk(node) if isinstance(x, ast.Name) and not isinstance(x.ctx, ast.Load)}

        def resolve(x: ast.AST) -> str | None:
            if isinstance(x, ast.Name):
                return None if x.id in local else self.alias.get(x.id, x.id)
            if (isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id in self.modules
                    and x.value.id not in local):
                return x.attr
            return None

        for sub in ast.walk(node):
            if calls_only:
                if isinstance(sub, ast.Call):
                    for x in (sub.func, *sub.args, *(k.value for k in sub.keywords)):
                        name = resolve(x)
                        if name:
                            found.add(name)
            elif isinstance(sub, (ast.Name, ast.Attribute)):
                name = resolve(sub)
                if name:
                    found.add(name)
        return found

    def reaches(self, start: str, goal: str, *, calls_only: bool) -> bool:
        """Whether ``goal`` is reached from what ``start`` is, through any number of module-level functions and names."""
        seen: set[str] = set()
        todo = [start]
        while todo:
            current = todo.pop()
            if current in seen:
                continue
            seen.add(current)
            for node in self.nodes.get(current, []):
                names = self._names(node, calls_only=calls_only)
                if goal in names and current != goal:
                    return True
                todo.extend(n for n in names if n in self.nodes and n not in seen)
        return False


ONE_TRIAL_RECORD = Path(".fi") / "trials" / "one_trial.json"
#: The version of the record's kind: a record of another version is not one.
RECORD_SCHEMA = 2


def probe_cells(first: dict[str, Any], grid: Any) -> list[dict[str, Any]]:
    """The settings FI calls ``run_trial`` on to see whether it runs ``run_cell``: ``first`` (the plan's first setting) and
    as many more as it takes for every value of every axis of ``grid`` to be in at least one of them. Each is a setting the
    real study runs, from the same list as the real run's (:func:`core.optimise_search.iter_grid_indexes`, the order and the
    sub-studies' own combinations included): for a plain grid the i-th setting takes the i-th value of each axis, going round
    (a combination the grid has); for a grid with sub-studies the real settings are taken in turn while one reaches a value
    not yet in. All are called in one process. ``first`` alone when there is no grid."""
    axes = {str(k): list(v) for k, v in (grid or {}).items() if isinstance(v, (list, tuple)) and len(v)}
    out = [dict(first)]

    def add(cell: dict[str, Any]) -> None:
        if cell not in out:
            out.append(cell)

    if getattr(grid, "sub_studies", None) and axes:
        names = list(grid.keys())
        reached = {n: set() for n in names}
        for n in names:
            if n in first and first[n] in grid[n]:
                reached[n].add(grid[n].index(first[n]))
        try:
            for picked in itertools.islice(_search.iter_grid_indexes(grid), _search.MAX_LISTED_SETTINGS):
                if all(i in reached[n] for n, i in zip(names, picked)):
                    continue
                for n, i in zip(names, picked):
                    reached[n].add(i)
                add({**first, **{n: grid[n][i] for n, i in zip(names, picked)}})
                if all(len(reached[n]) == len(grid[n]) for n in names):
                    break
        except (ValueError, TypeError):
            pass
        return out
    for i in range(max((len(v) for v in axes.values()), default=0)):
        add({**first, **{k: v[i % len(v)] for k, v in axes.items()}})
    return out


def probe_key(cells: list[dict[str, Any]], inside: dict[str, list[Any]] | None) -> str:
    """What a record was made on: the settings called and the values compared inside each run."""
    return hashlib.sha256(json.dumps([cells, inside or {}], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _harness_sha() -> str:
    return hashlib.sha256(AGGREGATE_HARNESS_SOURCE.encode("utf-8")).hexdigest()


def names_run_cell(source: str, quest_root: Path | str) -> bool:
    """Whether the name ``run_cell`` stands anywhere in the simulation's own files: ``source`` (simulate.py's text) and every
    file it may read (:func:`core.code_layout.simulation_inputs`), but the ones FI writes at the top of ``code/`` (run.py
    names it for every study). What the call record counts is a function of that name in the quest's code
    (:data:`AGGREGATE_SPY_SOURCE`), so with the name in no file there is nothing it could count (a trial that starts a
    Python child process is then not refused either: the child has no ``run_cell`` to run). A file that cannot be read
    counts as naming it."""
    if "run_cell" in source:
        return True
    from .agent_coder import FI_OWNED_FILES
    from .code_layout import simulation_inputs

    code = Path(quest_root) / "code"
    for path in simulation_inputs(quest_root):
        if path.parent == code and path.name in FI_OWNED_FILES:
            continue
        try:
            with path.open("rb") as handle:  # a piece at a time: a person's data file may be larger than the memory
                tail = b""
                while piece := handle.read(1 << 20):
                    if b"run_cell" in tail + piece:
                        return True
                    tail = piece[-7:]
        except OSError:
            return True
    return False


def trial_needs_call_record(source: str, quest_root: Path | str, probe: str | None = None) -> bool:
    """Whether FI has yet to call ``run_trial`` of this text of the file to see whether it runs ``run_cell``: the file
    defines or imports ``run_trial``, the simulation's files name ``run_cell`` at all (:func:`names_run_cell`: the call runs
    one whole trial of every setting it takes to cover the plan, half an hour of a study with long trials, and with no
    such name there is nothing to see), and there is no usable record for this text of the code, this harness and (when
    ``probe`` is given) these settings. Where ``run_cell`` is reached from is not read from the code: the call sees it."""
    mod = _Module(source)
    if not mod.ok or ("run_trial" not in mod.nodes and "run_trial" not in mod.alias.values()):
        return False
    if not names_run_cell(source, quest_root):
        return False
    return _call_record(quest_root, source, probe) is None


def code_inputs_sha(quest_root: Path | str, source: str = "") -> str:
    """The code a measurement was made on: ``source`` (simulate.py's text) and the files under the quest that the simulation
    may read (:func:`core.code_layout.simulation_inputs`: the model's package, a helper module, a parameter file, the quest's
    ``inputs/``), the same set the trials' own key hashes. A file reached by an absolute path outside the quest is not in it."""
    from . import reuse_key as _reuse

    return _reuse.simulation_sha(quest_root, source)


def _call_record(quest_root: Path | str, source: str, probe: str | None = None) -> dict[str, Any] | None:
    """FI's record of the call of ``run_trial`` for this text of simulate.py, or ``None`` when there is no usable one: none,
    one made for other code, another harness, another version of the record or (given) other settings, one that
    is only a call that could not be finished, or the older kind."""
    try:
        record = json.loads((Path(quest_root) / ONE_TRIAL_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(record, dict) or record.get("schema") != RECORD_SCHEMA or record.get("harness") != _harness_sha()
            or record.get("status") != "recorded" or isinstance(record.get("aggregates"), bool) is False
            or record.get("sha256") != code_inputs_sha(quest_root, source)):
        return None
    if probe is not None and record.get("probe") != probe:
        return None
    return record


def trial_aggregates(source: str, quest_root: Path | str | None = None) -> str:
    """A plain sentence when ``run_trial`` in ``source`` is not one trial because it runs ``run_cell``, the setting's own
    number (the mean over many trials for a random study, whatever random source it draws from), and ``""`` otherwise. FI's
    harness calls ``run_trial`` once per trial and keeps each result, so a ``run_trial`` that returns ``run_cell``'s number
    makes every trial as long as a whole cell (the study would not fit its time) and every kept "trial" a mean of many
    (understated standard errors). The converse, a ``run_cell`` that calls ``run_trial``, is how a cell is built and is not
    flagged.

    With ``quest_root`` what decides is FI's own record of a call of ``run_trial`` (:func:`settle_aggregate`): a usable record
    for this text of the code that says ``run_cell`` was entered, or that FI cannot tell (a Python child process was started). With no
    usable record it names nothing, and :func:`trial_needs_call_record` says the call is still to be made. Without
    ``quest_root`` only the reading of the code, which is not run, answers (a disclosure, and what a test of the reading uses):
    ``run_trial`` reaches ``run_cell`` by a call or a name, directly or through the file's own functions, an alias such as
    ``_run = run_cell``, a table of functions, or an imported ``run_cell``. That reading does not follow a function looked up
    by a computed string (``globals()[name]``), ``getattr``, or code in other files."""
    mod = _Module(source)
    if not mod.ok or "run_trial" not in mod.nodes:
        return ""
    if quest_root is not None:
        record = _call_record(quest_root, source)
        return TRIAL_AGGREGATE_WHY if record is not None and record.get("aggregates") is True else ""
    if not mod.reaches("run_trial", "run_cell", calls_only=False):
        return ""
    return TRIAL_AGGREGATE_WHY


async def settle_aggregate(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *, cell: dict[str, Any],
                           more: list[dict[str, Any]] | None = None,
                           inside: dict[str, list[Any]] | None = None, timeout_s: int, env: dict[str, str] | None = None,
                           thresholds: dict[str, Any] | None = None, log: Any = None,
                           kind: str = "scan") -> bool | None:
    """Whether ``run_trial`` runs one trial. FI calls it once on ``cell`` and on each of ``more`` (:func:`probe_cells`), all in
    one new process, under a harness that records what the calls reach (:data:`AGGREGATE_SPY_SOURCE`): how often a ``run_cell``
    of the quest's own code was entered and whether a Python child process was started. ``False`` (it aggregates) when ``run_cell``
    was entered in any of the settings, whatever random source it uses or none, or when a Python child process was started (FI cannot
    follow it, so it cannot tell, and that is treated as aggregating). ``True`` when no setting entered ``run_cell`` and none
    started a Python child process. ``None`` when a call could not be finished and none showed ``run_cell`` entered: nothing is
    refused, the log says so, and the record is kept as unfinished (it is not used, so the call is made again next time). The
    answer is kept in :data:`ONE_TRIAL_RECORD` for this text of the code, this harness and these settings."""
    path = Path(module) if Path(module).is_absolute() else Path(quest_root) / module
    module = _relative_module(quest_root, path)
    try:
        source = path.read_text(encoding="utf-8")
    except OSError:
        return None
    cells = [dict(cell)] + [dict(c) for c in (more or [])]
    inside = {str(k): list(v) for k, v in (inside or {}).items()}
    probe = probe_key(cells, inside)
    kept = _call_record(quest_root, source, probe)
    if kept is not None:
        return not kept["aggregates"]
    base = int((env or {}).get("FI_REPLICATE_SEED") or 0)
    quest_root = Path(quest_root)
    work = quest_root / ".fi" / "trials"
    work.mkdir(parents=True, exist_ok=True)
    (quest_root / AGGREGATE_HARNESS_PATH).write_text(AGGREGATE_HARNESS_SOURCE, encoding="utf-8")
    # The members are built by the function that builds the real run's cells (:func:`_plan`: the setting with what each run
    # compares inside it, its levels, its trial's seed), so each carries what the real run's cell carries.
    (work / "probe_plan").mkdir(parents=True, exist_ok=True)
    planned = _plan(quest_root, module, {}, runs_per_setting=1, base_seed=base, deterministic=False,
                    folder=work / "probe_plan", out_name="probe{index}.out.jsonl", thresholds=thresholds, in_each_run=inside,
                    cell_list=cells, kind=kind)
    members = [{"cell": e["spec_data"]["cell"], "levels": e["spec_data"]["levels"], "trials": [e["trials"][0]],
                "nonce": e["nonce"]} for e in planned]
    spec, out = work / "probe.json", work / "probe.out.jsonl"
    out.unlink(missing_ok=True)
    spec.write_text(json.dumps({"module": module.replace(chr(92), "/"), "entry": "run_trial", "kind": kind, "nonce": "",
                                "thresholds": dict(thresholds or {}), "members": members}, default=str), encoding="utf-8")
    result = await _outside_executor(executor, quest_root, log).execute(
        [str(python), AGGREGATE_HARNESS_PATH.as_posix(), spec.relative_to(quest_root).as_posix(),
         out.relative_to(quest_root).as_posix()], cwd=quest_root, timeout_s=max(1, int(timeout_s)), env=env)
    try:
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        rows = []
    by_nonce = {r.get("nonce"): r for r in rows if isinstance(r, dict) and not r.get("load_error")}
    ordered = [by_nonce.get(m["nonce"]) for m in members]
    seen = [r.get("call_record") for r in ordered if r is not None and isinstance(r.get("call_record"), dict)]
    entered = [max(0, int(seen[i].get("entered") or 0) - (int(seen[i - 1].get("entered") or 0) if i else 0))
               for i in range(len(seen))]
    spawned = int(seen[-1].get("spawned") or 0) if seen else 0
    finished = len(seen) == len(members) and all(r is not None and r.get("status") == "ok" for r in ordered)
    if any(entered) or spawned:
        aggregates, why = True, ("run_cell was entered" if any(entered) else "a Python child process was started, which FI cannot follow")
    elif finished:
        aggregates, why = False, ""
    else:
        aggregates, why = None, "a call did not finish, raised an error or did not report"
        if log is not None:
            log.warning("[execute] FI could not record whether run_trial runs one trial (calling it on %d settings of the plan "
                        "gave no usable record within %s s: it did not finish, raised an error, or did not report); nothing is "
                        "refused on the reading of the code, and the call is made again next time", len(cells), timeout_s)
    _write_one_trial(quest_root, source, probe, aggregates, entered, spawned, why, int(getattr(result, "returncode", 0) or 0))
    return None if aggregates is None else not aggregates


def _write_one_trial(quest_root: Path | str, source: str, probe: str, aggregates: bool | None, entered: list[int], spawned: int,
                     why: str, returncode: int) -> None:
    try:
        record = Path(quest_root) / ONE_TRIAL_RECORD
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({
            "schema": RECORD_SCHEMA, "harness": _harness_sha(), "sha256": code_inputs_sha(quest_root, source), "probe": probe,
            "status": "recorded" if aggregates is not None else "unfinished", "aggregates": aggregates,
            "run_cell_entered": entered, "child_processes": spawned, "why": why, "returncode": returncode}), encoding="utf-8")
    except OSError:
        pass


def _relative_module(quest_root: Path | str, path: Path) -> str:
    """The module as the harness is given it: relative to the quest folder when it lies in it."""
    try:
        return path.resolve().relative_to(Path(quest_root).resolve()).as_posix()
    except ValueError:
        return str(path).replace(chr(92), "/")


def study_entry(have: Collection[str]) -> str:
    """The function FI calls for the study (and a search): ``run_trial`` when the simulation defines it, else
    ``run_cell``, else ``""``. One rule for every caller."""
    return "run_trial" if "run_trial" in have else "run_cell" if "run_cell" in have else ""


def cell_runs_trials(source: str) -> bool:
    """Whether ``run_cell`` in ``source`` really calls ``run_trial`` (directly or through the file's own functions, also
    handed to ``map`` and the like): the mean it returns then comes from the trials the study itself runs."""
    mod = _Module(source)
    return mod.ok and mod.reaches("run_cell", "run_trial", calls_only=True)


class TrialsRunner:
    """Stands in for the executor when the simulation follows the trial contract, as ``split_run.SplitRunner`` does for
    the older two-script one: running ``experiment.py`` first runs every trial of the protocol (:func:`run_trials`,
    one process per cell, FI's ledger), then the analysis with ``FI_TRIALS`` naming FI's per-cell summary. What it
    returns is the analysis's run, its stderr led by every cell's (so the simulation's warnings reach the numeric
    check). ``failed_script`` says which script to repair; ``last`` keeps the trial run for the checks after it."""

    def __init__(self, executor: Any, *, quest_root: Path, protocol: Any, deterministic: bool,
                 simulate: Path, analysis: Path, log: Any = None, submit: Path | None = None,
                 leave_out: Any = None, repairs_left: Any = None, at_once: int = 1, design: Any = None) -> None:
        self.executor = executor
        #: How many settings of the study run at the same time (:func:`settings_at_once`), and what each is expected to cost
        #: (``cost(cell)`` from FI's timing, set by the sizing step; ``None`` until then): the costliest start first.
        self.at_once = max(1, int(at_once or 1))
        self.cost: Any = None
        #: The id of a cut study (set by the run's sizing), written into the ledger's rows.
        self.run_id = ""
        #: How many of the plan's settings are planned when the grid is more than FI lists (set by the run's sizing);
        #: ``None``: all of them.
        self.first_cells: int | None = None
        #: The order the settings start in (:data:`ORDER_PLAN`, or :data:`ORDER_SPREAD` for a study the sizing cut at the time
        #: limit).
        self.order = ORDER_PLAN
        #: How many settings share one process (set by the run's sizing after :func:`measure_grouping` showed the same
        #: numbers); 1: one process per setting, as always.
        self.per_process = 1
        #: The groups the check of the numbers ran (lists of setting keys) and the time a group is allowed, kept in
        #: ``.fi/run_estimate.json`` so that a resumed run shares processes the same way.
        self.shared_groups: list[list[str]] | None = None
        self.group_allowance_s: float | None = None
        #: The check's first run, kept as the study's own while it can stand for it (set by the run's sizing; used by the
        #: next run of the trials and then dropped).
        self.group_reuse: GroupedRun | None = None
        self.quest_root = Path(quest_root)
        self._protocol = protocol
        #: The design (or a function giving it): its ``result_assertions`` say which results may honestly sit on a bound.
        self._design = design
        self.deterministic = deterministic
        self.simulate = Path(simulate)
        self.analysis = Path(analysis)
        self.log = log
        self.failed_script: str | None = None
        #: The seconds the analysis alone took in the last run (``None``: it did not run): what running it again takes.
        self.analysis_s: float | None = None
        #: Why the last run was sent back as a simulation that does not use its inputs (core/flat_output.py), or ``None``.
        self.flat: str | None = None
        #: Every setting gave the same numbers but nothing in the code ignores the settings (core/flat_output.py): the plain
        #: record of what was observed, or ``None``.
        self.no_difference: str | None = None
        self.last: TrialRun | None = None
        # On a cluster: the experiment's script that submits the job array FI prepared and reports it pending or done.
        self.submit = Path(submit) if submit is not None else None
        #: Quantities the analysis must not be given (the simulation typed their value into its code, core/typed_results.py):
        #: a function returning their names, or ``None``. The ledger keeps every value the simulation returned.
        self._leave_out = leave_out
        #: Whether the quest has a repair of the simulation left (a function, or a bool): FI's checks of the trials
        #: (core/trial_checks.py) send a fault back while one is left, and leave out or stop once they are spent.
        self._repairs_left = repairs_left
        #: What FI's checks of the trials found when they sent the run back or stop it (``{"action", "say", "tried"}``),
        #: else ``None``; the engine keeps it in ``exec_result['trial_checks']``.
        self.trial_fault: dict[str, Any] | None = None
        #: The settings whose numbers the analysis is not given (most of their trials failed, the repairs were spent).
        self.left_out_settings: list[str] = []
        self._plan_seen: list[dict[str, Any]] | None = None
        self._rows = RowLines(quest_root, running=True)  # the results files as far as they were read
        self._plan_started = 0.0
        self._baseline: dict[str, int] = {}  # per setting: trials already in its results when it was planned (reused, not run now)
        self._outs: dict[str, str] = {}  # per setting: its results file as planned (a setting run again alone gets another)
        self._alarm_off = False  # a study partly done before this run, or a setting run again alone: no range sentence
        self._left_s: float | None = None  # the seconds the study still needs, as progress_text last worked them out
        self._counts: tuple[int, int] | None = None  # (trials done in this run, trials of the study) as progress_text last read
        self._alarm_ref: tuple[Any, Any, bool] | None = None  # the range kept at the start, the estimate said, and whether told

    def _note_plan(self, plan: list[dict[str, Any]]) -> None:
        """Told the plan so far (again with every batch of a lazily planned study). The clock and the reference for the
        time-range sentence are those of the first call; a setting whose trials are already in its results is not this run's work."""
        if self._plan_seen is None:
            from . import run_estimate as _estimate

            self._plan_started, self._baseline, self._counts = time.monotonic(), {}, None
            self._outs, self._alarm_off = {}, False
            record = _estimate.read_record(self.quest_root)
            self._alarm_ref = (record.get("range_s"), record.get("estimate_s"), bool(record.get("range_said")))
        self._plan_seen = plan
        self._rows.sweep()
        for task in plan:
            if task["nonce"] not in self._baseline:
                self._baseline[task["nonce"]] = self._trials_in(task)
                self._outs[task["nonce"]] = task["out"]
                if self._baseline[task["nonce"]] > 0:
                    self._alarm_off = True  # the range is for the whole study, and part of it was not run now

    def _trials_in(self, task: dict[str, Any]) -> int:
        return self._rows.trials(task)

    def progress_text(self) -> str:
        """For the "still running" line: how many settings are done and how long is left, in plain words; empty when the
        settings are not being run (nothing to say yet, or the trials were already run)."""
        plan = self._plan_seen
        if not plan:
            return ""
        from . import run_estimate as _estimate

        done_trials = done_cells = new_trials = 0
        settings: list[tuple[int, float | None, float | None]] = []
        self._rows.sweep()
        for task in plan:
            if self._outs.get(task["nonce"], task["out"]) != task["out"]:
                self._alarm_off = True  # run again alone after a shared process died: what was done is not counted whole
            seen = self._trials_in(task)
            base = min(self._baseline.get(task["nonce"], 0), seen)
            done_trials += seen - base
            new_trials += len(task["trials"]) - base
            done_cells += seen >= len(task["trials"])
            settings.append((max(0, len(task["trials"]) - seen), self._rows.trial_seconds(task),
                             (_cost_of(task, self.cost) or 0.0) / max(1, len(task["trials"])) or None))
        self._counts = (done_trials, new_trials)
        self._left_s = _estimate.time_left(settings, self.at_once)
        return _estimate.progress_line(done_cells, len(plan), done_trials, new_trials, time.monotonic() - self._plan_started,
                                       self._left_s)

    def progress_alarm(self) -> str:
        """The sentence saying the study left the time range FI kept at the start, once (kept in the estimate record, so a
        resumed quest does not say it again); empty before that and after. It uses the counts :meth:`progress_text` just read,
        and none for a study planned a batch at a time (its total is not known)."""
        if self._plan_seen is None or self._counts is None or self._alarm_ref is None or self._alarm_off or self.first_cells is not None:
            return ""
        range_s, said_s, told = self._alarm_ref
        if told or not range_s:
            return ""
        from . import run_estimate as _estimate

        text = _estimate.left_the_range(self._counts[0], self._counts[1], time.monotonic() - self._plan_started, range_s, said_s,
                                        self._left_s)
        if text:
            record = _estimate.read_record(self.quest_root)
            if record.get("estimate_s") != said_s or not _estimate.write_record(self.quest_root, {**record, "range_said": True}):
                return ""  # the mark was not kept: not said now, or a resumed quest would say it again
            self._alarm_ref = (range_s, said_s, True)
        return text

    def _without_left_out(self, summary: Path) -> Path:
        """The per-cell summary the analysis reads: FI's own, or (when quantities are left out) a copy of it without them,
        beside it. FI's summary and the ledger are not changed."""
        names = {str(n) for n in (self._leave_out() if callable(self._leave_out) else self._leave_out or ())}
        settings = set(self.left_out_settings)
        from . import trial_checks as _checks

        withheld = _checks.withheld_values(self.quest_root)  # the error / interval of a disclosed setting (the estimate stays)
        if not names and not settings and not withheld:
            return summary

        try:
            data = json.loads(summary.read_text(encoding="utf-8"))
            data["cells"] = [c for c in data.get("cells") or [] if not _checks.of_settings(c, settings)]
            data["cells"] = _checks.without_withheld(data["cells"], withheld)
            for cell in data["cells"]:
                cell["metrics"] = {k: v for k, v in (cell.get("metrics") or {}).items() if k not in names}
            copy = summary.with_name("trials.analysis.json")
            copy.write_text(json.dumps(data, indent=1, allow_nan=True), encoding="utf-8")
            return copy
        except (OSError, ValueError, AttributeError):
            return summary

    def cut_key(self) -> dict[str, Any] | None:
        """Which cut the trials are of, for the reuse key (:func:`_run_inputs`): the cut's run id (a new sizing makes a new
        one), the order the settings run in and how many were planned; ``None`` for a study that is not cut."""
        if not self.run_id and self.order == ORDER_PLAN and self.first_cells is None:
            return None
        return {"run_id": self.run_id, "order": self.order, "first_cells": self.first_cells}

    async def execute(self, cmd: list[str], *, cwd: Path, timeout_s: int, env: dict[str, str] | None = None) -> Any:
        with _step_writes.watching(self.quest_root) as self._steps:  # which step wrote which result file (core/step_writes.py)
            return await self._execute(cmd, cwd=cwd, timeout_s=timeout_s, env=env)

    async def _execute(self, cmd: list[str], *, cwd: Path, timeout_s: int, env: dict[str, str] | None = None) -> Any:
        from core.execution import ExecutionResult

        if len(cmd) != 2 or Path(cmd[1]).name != self.analysis.name:
            return await self.executor.execute(cmd, cwd=cwd, timeout_s=timeout_s, env=env)
        started = time.monotonic()
        self.flat = None
        self.trial_fault, self.left_out_settings = None, []
        base = int((env or {}).get("FI_REPLICATE_SEED") or 0)
        protocol = (self._protocol() if callable(self._protocol) else self._protocol) or {}
        grid = _search.study_grid(protocol)
        runs = int(protocol.get("runs_per_setting") or 1)
        inputs = _run_inputs(self.simulate, protocol, runs, base, self.deterministic, cut=self.cut_key())
        key = inputs.key
        # Each trial number gets one seed across the settings only when the plan asks for common random numbers.
        paired = _mc.paired(protocol, self.quest_root)
        inside = protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else None
        run = _load_run(self.quest_root, key, inputs)
        if run is None and self.log is not None:
            said = _why_not_reused(self.quest_root, inputs)
            if said:
                self.log.info("[execute] the trials run again: %s", said)
        if run is not None:
            if self.log is not None:
                self.log.info("[execute] simulate.py and the protocol are unchanged: the trials FI already ran are used "
                              "(FI compared the code, inputs/ and data/ files this run reads)")
        elif self.submit is not None:
            # A cluster: the tasks are FI's, the submission is the experiment's; a pending job returns as it is and
            # the quest waits for it (core/job_watch.py).
            from core import job_watch

            # The job is kept by what it runs (:func:`_job_key`), not by the reuse key above: a file a task wrote under
            # data/, a file that cannot be read or another FI harness is no other job, and resubmitting for one would
            # resubmit at every poll.
            record = prepare_cluster(
                self.quest_root, self.simulate.relative_to(self.quest_root).as_posix(), grid,
                runs_per_setting=runs, base_seed=base, deterministic=self.deterministic,
                key=_job_key(self.simulate, protocol, runs, base, self.deterministic), paired=paired,
                thresholds=protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None,
                in_each_run=inside,
            )
            submitted = await self.executor.execute(
                [cmd[0], str(self.submit)], cwd=cwd, timeout_s=timeout_s,
                env={**(env or {}), TASKS_ENV: (CLUSTER_DIR / TASKS_NAME).as_posix()},
            )
            job = job_watch.job_of(_last_result_json(submitted.stdout or ""))
            if submitted.returncode != 0 or job is None or job.get("status") == job_watch.FAILED:
                self.failed_script = self.submit.name
                why = ("" if submitted.returncode != 0 else
                       "\nsubmit.py must end with a RESULT_JSON line holding fi_job (pending or done)" if job is None
                       else f"\nthe job failed: {job.get('note') or ''}")
                return ExecutionResult(returncode=submitted.returncode or 1, stdout=submitted.stdout or "",
                                       duration_s=time.monotonic() - started,
                                       stderr=((submitted.stderr or "") + why).strip(), timed_out=submitted.timed_out)
            if job.get("status") == job_watch.PENDING:
                self.failed_script = None
                _note_job(self.quest_root, record, job)
                return submitted
            code_dir = self.quest_root / "code"
            local = tuple(p.resolve().relative_to(code_dir.resolve()).as_posix()
                          for p in (self.analysis, self.submit) if p.resolve().is_relative_to(code_dir.resolve()))
            changed = code_changed_while_queued(self.quest_root, record, local=local)
            if changed and self.log is not None:
                self.log.warning("[execute] the code changed while the cluster job was queued (%s): the tasks may have "
                                 "run other code than FI has now; the attempt's record says so", ", ".join(changed[:10]))
            run = collect_cluster(
                self.quest_root, record,
                thresholds=protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None,
                subset=_metric_spec.subset_means(protocol),
            )
            _save_run(self.quest_root, key, run, inputs)
            _keep_run_time(self.quest_root, key, run, None)  # the queue's waiting time is not a run time FI measured
            if self.log is not None:
                self.log.info("[execute] the cluster job is done: FI read every setting's results and wrote the ledger")
        else:
            # Run here, not on a cluster: what an earlier cluster job's code did while queued is not this run's.
            _forget_queued_changes(self.quest_root)
            if not grid and _READS_CELL.search(self.simulate.read_text(encoding="utf-8", errors="replace")):
                self.failed_script = self.simulate.name
                return ExecutionResult(
                    returncode=1, stdout="", duration_s=time.monotonic() - started,
                    stderr=("simulate.py reads the setting it is given (`cell[...]`), but the plan's protocol has no `grid`, so "
                            "FI would give it an empty setting and every trial would fail. Put the settings in the plan's "
                            "protocol as `grid` (one list per parameter: numbers, or names such as [euler, rk4]); no change "
                            "to simulate.py is needed."),
                )
            ran_from = time.monotonic()
            if self.at_once > 1:
                said = f"{self.at_once} settings of the study run at the same time (execution.settings_at_once)"
                print(f"[FI] {said}")
                if self.log is not None:
                    self.log.info("[execute] %s", said)
            run = await run_trials(
                self.executor, cmd[0], self.quest_root, self.simulate.relative_to(self.quest_root).as_posix(), grid,
                runs_per_setting=runs, base_seed=base, deterministic=self.deterministic, timeout_s=timeout_s, env=env,
                thresholds=protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None,
                paired=paired, on_plan=self._note_plan, in_each_run=inside, log=self.log, at_once=self.at_once,
                cost=self.cost, run_id=self.run_id, first_cells=self.first_cells, per_process=self.per_process,
                groups=self.shared_groups, group_allowance_s=self.group_allowance_s, reuse=self.group_reuse,
                order=self.order, subset=_metric_spec.subset_means(protocol),
            )
            self.group_reuse = None  # used once: a later run of the trials runs them
            self._plan_seen = None
            _save_run(self.quest_root, key, run, inputs)
            # How long the experiment took is the time of THIS run of the trials; the analysis run again on stored trials
            # (the branch above) is not the experiment and leaves the record as it is (core/run_facts.py).
            _keep_run_time(self.quest_root, key, run, run.wall_s if run.wall_s is not None else time.monotonic() - ran_from)
        self.last = run
        if self.log is not None:
            self.log.info("[execute] FI ran %d trial(s) in %d cell(s): %d ok, %d failed (ledger: %s)",
                          run.ok_trials + run.failed_trials, len(run.cells), run.ok_trials, run.failed_trials,
                          run.ledger_path.relative_to(self.quest_root).as_posix())
        load_errors = sorted({c.load_error for c in run.cells if c.load_error})
        if run.ok_trials == 0:
            self.failed_script = self.simulate.name
            reason = load_errors[0] if load_errors else next(
                (r.get("reason") for c in run.cells for r in c.rows if r.get("reason")), "every trial failed")
            return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                                   stderr=f"{run.stderr()}\nFI ran no trial successfully: {reason}".strip())
        # Every setting gave the very same numbers. That alone is an observation (a conserved quantity, a plateau and a true
        # absence of effect look the same); it is a fault only when the simulation's own code never lets the varied setting
        # reach what it returns. The fault is sent back to be repaired like a simulation that does not run
        # (core/flat_output.py); the observation is kept as a result and recorded as observed (`self.no_difference`).
        from . import degenerate_results as _degenerate
        from . import flat_output as _flat

        self.no_difference = None
        _flat.write_copies(self.quest_root, {})  # an earlier run's copies are not this run's
        # A number that differs when the same setting is called again (a timing) is no result of any setting: left out
        # of both judgements, so it cannot hide a setting that changed nothing else.
        unsteady = await unsteady_names(
            self.executor, cmd[0], self.quest_root, self.simulate.relative_to(self.quest_root).as_posix(), run.cells,
            timeout_s=timeout_s, env=env,
            thresholds=protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None,
            in_each_run=_in_run.of_study(protocol), log=self.log) if self.deterministic and self.submit is None else set()
        seen = _flat.observed_flat_sweep(run.cells, ignore=unsteady)
        design = self._design() if callable(self._design) else self._design
        flat = _flat.flat_sweep(
            run.cells, source=self.simulate.read_text(encoding="utf-8", errors="replace"),
            expected=_degenerate.expected_constants(protocol, design), ignore=unsteady) if seen is not None else None
        if seen is not None and flat is None:
            self.no_difference = seen.note()
            if self.log is not None:
                self.log.info("[execute] every setting gave the same numbers, and the simulation's code does read the settings: "
                              "kept as an observed absence of difference, not a fault. %s", self.no_difference)
        elif seen is None:
            # Some results moved, but one setting may still have moved none of the plan's declared results
            # (core/flat_output.py). FI measured that: the same record that shows it is what sends the simulation back.
            declared = [str(s["id"]) for s in _metric_spec.declared(protocol) if s.get("id")]
            unchanged = _flat.unchanged_axes(run.cells, skip=numerical_axes(protocol), ignore=unsteady,
                                             declared=declared)
            # The settings no trial read: seed noise hides them from the comparison above, so FI's own record of what the code
            # read says it (core/in_run.py ``Cell``). Disclosed in the same words; the run is not stopped for it.
            unread_seen = [a for a in unread_axes(run.cells) if a not in dict(unchanged)]
            notes = [_flat.unchanged_axes_note(unchanged, unread=unread_seen)] if (unchanged or unread_seen) else []
            twins = _flat.identical_results(run.cells, declared=declared, ignore=unsteady)
            if twins:
                notes.append(_flat.identical_results_note(twins))
                # A declared result that is the same number as an earlier declared one in every trial is reported once, under
                # the first (core/result_checks.py): the copy is no second quantity, whatever the plan says it is.
                _flat.write_copies(self.quest_root, _flat.copied_results(_flat.identical_results(
                    run.cells, declared=declared, ignore=unsteady, whole_only=True)))
            if notes:
                self.no_difference = " ".join(notes)
                if self.log is not None:
                    self.log.warning("[execute] %s", self.no_difference)
            # Equal results alone show that no difference was observed, not that the setting is unread: a treatment that
            # truly changes nothing in this range looks the same, and asking for a repair would press the model to invent
            # an effect. The simulation is sent back only for the settings its own code never lets reach what it
            # returns (the text read, as for a flat sweep); the others stay an observation, reported as no difference.
            unread = _flat.unread_settings(self.simulate.read_text(encoding="utf-8", errors="replace"),
                                           [a for a, _ in unchanged]) if unchanged else None
            proven = [(a, p) for a, p in unchanged if a in (unread or [])]
            if proven and self._unchanged_repair_left():
                return self._unchanged_result(proven, run, started)
        if flat is not None:
            self.flat = flat
            self.failed_script = self.simulate.name
            if self.log is not None:
                self.log.warning("[execute] the simulation does not use the settings it is given: %s", flat)
            return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                                   stderr=f"{run.stderr()}\nFI's run gave a result that is not usable: {flat}".strip())
        sent = self._check_trials(run, protocol, started)
        if sent is not None:
            return sent
        # Relative to the quest folder the analysis runs in: the same path inside a container (/work) as on the host.
        summary_path = self._without_left_out(run.summary_path)
        analysis_env = {**(env or {}), RESULTS_ENV: summary_path.relative_to(self.quest_root).as_posix(),
                        "FI_RAW_DIR": run.summary_path.parent.relative_to(self.quest_root).as_posix()}
        from . import extremes as _extremes

        # FI's own value of each result the plan declares largest or smallest, from the record the analysis reads, beside it;
        # the analysis draws it from there (code/fi_extremes.py). Written on every run, so it is never older than the record.
        _extremes.provide(analysis_env, self.quest_root, summary_path, protocol)
        from .finding_repair import note_files_given

        note_files_given(self.quest_root, analysis_env)
        # The analysis runs from a copy outside the quest folder too; what it writes under raw/, figures/, results/,
        # data/ (and FI's figure records) comes back, anything else is said in run.log and dropped.
        # The copy's raw trial record is the filtered one FI_TRIALS gives (the quest's own is not touched), so the folder
        # FI_RAW_DIR names holds no column FI keeps back either.
        own = run.summary_path.relative_to(self.quest_root).as_posix()
        swap = {own: summary_path} if summary_path != run.summary_path else None
        self._steps.mark(_step_writes.SIMULATION)
        from . import kept_bodies as _kept_bodies

        # What the analysis starts with, hashed here whether it runs in a copy or (a container) in the quest itself: the
        # receipt (core/kept_bodies.py) is written only if the same files are there when it returns.
        started_with = _kept_bodies.receipt_inputs(self.quest_root, summary_path.relative_to(self.quest_root).as_posix())
        analysis_box = _outside.OutsideExecutor(self.executor, self.quest_root, inputs=_outside.ANALYSIS_INPUTS, skip=(),
                                                log=self.log, replace=swap)
        result = await analysis_box.execute(cmd, cwd=cwd, timeout_s=timeout_s, env=analysis_env)
        self.analysis_s = result.duration_s
        self._steps.mark(_step_writes.ANALYSIS)
        if result.returncode == 0:
            dropped = list(getattr(getattr(analysis_box, "last", None), "left_out", None) or [])
            why = _kept_bodies.record_run(self.quest_root, started_with, dropped)
            if why and self.log is not None:
                self.log.info("[execute] FI does not keep the analysis's functions as run: %s", why)
        else:
            (self.quest_root / _kept_bodies.RECEIPT).unlink(missing_ok=True)
        from . import analysis_frame as _analysis

        # the analysis FI writes: a function of the study's derive.py is what is repaired, never FI's experiment.py
        self.failed_script = None if result.returncode == 0 else _analysis.failed_script(self.analysis, result.returncode)
        if result.returncode != 0 and self.left_out_settings and not self.trial_fault:
            # Settings are left out only once the repairs are spent, so no repair of the analysis is coming: an analysis
            # that cannot run without them (it checks the planned grid) ends the quest with that said plainly.
            last = next((ln.strip() for ln in reversed((result.stderr or "").splitlines()) if ln.strip()), "")
            many = len(self.left_out_settings)
            self.trial_fault = {
                "action": "stop", "partial": False,
                "say": (f"{many} setting(s) were left out because most of their trials failed "
                        f"({', '.join(self.left_out_settings[:4])}), and the analysis could not run without them"
                        + (f" ({last[:300]})" if last else "")),
                "tried": ["ran every trial of the study, sent the settings where most trials failed back to be repaired, "
                          "and left them out once the repairs were spent",
                          "ran the analysis on the remaining settings; it failed"]}
        return ExecutionResult(
            returncode=result.returncode, stdout=result.stdout, duration_s=time.monotonic() - started,
            stderr=(run.stderr() + "\n" + (result.stderr or "")).strip(), timed_out=result.timed_out,
        )


    def _unchanged_repair_left(self) -> bool:
        """Whether settings that changed no declared result send the simulation back: once per quest, while a repair is
        left (afterwards the fact is only recorded and given to the writer, as before)."""
        left = self._repairs_left() if callable(self._repairs_left) else self._repairs_left
        return (left is None or bool(left)) and not (self.quest_root / UNCHANGED_SENT).is_file()

    def _unchanged_result(self, unchanged: list[tuple[str, int]], run: TrialRun, started: float) -> Any:
        """The run, sent back to be repaired once: settings of the study changed none of the results the plan declares
        (core/flat_output.py ``unchanged_axes``, numbers that differ on a second call left out). The same words as the
        coarse scan of a search uses (core/optimise.py), so a setting is judged the same way in both kinds of study."""
        from core.execution import ExecutionResult

        names = ", ".join(a for a, _ in unchanged)
        pairs = min(p for _, p in unchanged)
        try:
            (self.quest_root / UNCHANGED_SENT).parent.mkdir(parents=True, exist_ok=True)
            (self.quest_root / UNCHANGED_SENT).write_text(
                json.dumps({"settings": [a for a, _ in unchanged], "pairs": pairs}, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        self.flat = self.no_difference
        self.failed_script = self.simulate.name
        say = (f"FI's run found that changing {names} changed none of the results the plan declares: in each of at least "
               f"{pairs} pairs of settings that differ in one of them alone, every one of those results was the same "
               "(numbers that differ when the same setting is run again, such as a timing, were left out). The "
               "simulation does not let these settings reach its results, so the study would compare one result "
               f"repeated. Repair simulate.py so that each of {names} changes what the simulation computes as the plan "
               "says it should, and keep every setting the plan compares (do not remove one from the plan or from the "
               "grid). If simulate.py already lets a setting reach what it computes and the plan's own equations give it "
               "no effect there, leave that setting's code as it is; change nothing else.")
        if self.log is not None:
            self.log.warning("[execute] %s", say)
        return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                               stderr=f"{run.stderr()}\n{say}".strip())

    def _check_trials(self, run: TrialRun, protocol: dict[str, Any], started: float) -> Any:
        """FI's two checks of what the trials gave (core/trial_checks.py): the failed trials of each setting, and the reported
        intervals and standard errors against the true values. A fault is sent back like a failed run of the simulation (the
        directive at the end of its stderr) while a repair is left; once they are spent, a fault in some settings leaves
        them out of what the analysis reads, a reported standard error or interval still measured not to match the trials goes on
        and is disclosed (``DISCLOSE``), and any other fault is a failed run the engine stops on. An estimate that only serves to check the code is left out at
        once, with no repair (``SET_ASIDE``). ``None`` to go on."""
        from core.execution import ExecutionResult

        from . import trial_checks as _checks

        try:
            data = json.loads(run.summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        cells = [c for c in data.get("cells") or [] if isinstance(c, dict)]
        thresholds = data.get("thresholds") if isinstance(data.get("thresholds"), dict) else {}
        reasons = _checks.reasons_of_run(run.cells, self.quest_root) or _checks.ledger_reasons(self.quest_root)
        left = self._repairs_left() if callable(self._repairs_left) else bool(self._repairs_left)
        from . import skeleton as _skeleton

        try:
            level_rule = _skeleton.level_rule(protocol, self.simulate.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            level_rule = ""
        verdict = _checks.judge(cells, protocol, thresholds or None, reasons, repairs_left=bool(left),
                                quest_root=self.quest_root, level_rule=level_rule)
        kept = _checks.write_record(self.quest_root, verdict.record())
        if (verdict.action == _checks.DISCLOSE and not (kept and _checks.withheld_values(self.quest_root))) or (
                verdict.action == _checks.SET_ASIDE and not (kept and _checks.set_aside(self.quest_root))):
            # The columns FI keeps back are read from this record: without it nothing would be kept back, so it is a stop.
            verdict.action = _checks.STOP
            verdict.say = ("FI measured a reported standard error or interval that does not match the trials and could not "
                           "keep its record of which settings it is (.fi/trial_checks.json could not be written or read back), "
                           "so it could not keep that error and interval from the analysis")
            verdict.tried = [*verdict.tried, "tried to write and read back the record of the disclosure; it failed"]
        if (verdict.calibration.counted_as_misses and verdict.action in (_checks.OK, _checks.DISCLOSE, _checks.LEAVE_OUT,
                                                                                 _checks.SET_ASIDE)
                and not (kept and ((_checks.read_record(self.quest_root).get("calibration") or {}).get("counted_as_misses")))):
            # The paper and QUALITY.md state the coverage counted with each trial that gave no interval as a miss from this
            # record only: without it the study would go on and the statement would be gone, so it is a stop.
            verdict.action = _checks.STOP
            verdict.say = ("FI counted the coverage of a reported interval with each trial that gave no interval as a miss and "
                           "found it grossly low, which the paper must state, and could not keep its record of it "
                           "(.fi/trial_checks.json could not be written or read back), so the paper could not state it")
            verdict.tried = [*verdict.tried, *[q.says() for q in verdict.calibration.counted_as_misses[:2]],
                             "tried to write and read back the record of the trial checks; it failed"]
            verdict.directive = "\n\n".join(x for x in (verdict.directive, verdict.say) if x)
        stated =[f for f in verdict.fails if f.stated and not f.fault]
        if self.log is not None:
            for f in stated:
                self.log.info("[execute] %s (recorded; the paper states it)", f.says())
            for q in verdict.calibration.quantities:
                if q.on_log:
                    self.log.info("[execute] the intervals of %s are symmetric on the log scale; FI judged their multiplier there",
                                  q.label)
                if not q.fault and q.below:
                    self.log.info("[execute] %s; below the level in %d setting(s): reported, not a fault", q.says(), q.below)
            for q in verdict.calibration.counted_as_misses:
                self.log.info("[execute] %s", q.says())
            if not verdict.calibration.checked:
                self.log.info("[execute] calibration not checked: %s", "; ".join(verdict.calibration.not_checked)[:400])
            for u in verdict.undefined[:8]:
                self.log.info("[execute] %s (not a failed trial)", u.says())
        if verdict.action == _checks.LEAVE_OUT:
            self.left_out_settings = list(verdict.left_out)
            if self.log is not None:
                self.log.warning("[execute] in %d setting(s) more than half of the trials failed and the repairs are spent: "
                                 "their numbers are left out of the results and the paper says so (%s)",
                                 len(verdict.left_out), ", ".join(verdict.left_out[:6]))
            return None
        if verdict.action == _checks.DISCLOSE:
            if self.log is not None:
                self.log.warning("[execute] the repairs are spent and a reported uncertainty still does not match the "
                                 "trials: the study goes on and the paper says at which settings (%s)", verdict.say[:600])
            return None
        if verdict.action == _checks.SET_ASIDE:
            if self.log is not None:
                self.log.warning("[execute] %s, which only serves to check the code and passes its own "
                                 "known-answer checks, does not match its true value over the study: the study goes on "
                                 "without it and the paper says so (%s)", verdict.set_aside[0], verdict.say[:600])
            return None
        if verdict.action == _checks.OK:
            return None
        self.failed_script = self.simulate.name
        self.trial_fault = {"action": verdict.action, "say": verdict.say, "tried": list(verdict.tried),
                            "partial": verdict.partial}
        if self.log is not None:
            self.log.warning("[execute] FI's checks of the trials found a fault; %s:\n%s",
                             "sending the simulation back to be repaired" if verdict.action == _checks.REPAIR
                             else "the repairs are spent, the quest stops", verdict.directive[:1500])
        directive = verdict.directive if len(verdict.directive) <= 1800 else verdict.directive[:1797] + "..."
        return ExecutionResult(returncode=1, stdout="", duration_s=time.monotonic() - started,
                               stderr=f"{run.stderr()[-4000:]}\n{directive}".strip())


def _keep_run_time(quest_root: Path, key: str, run: TrialRun, wall_s: float | None) -> None:
    """Keep the wall time of a run of the trials, how many it ran, the sum of the per-trial times and, in a quest run in
    two stages, which stage the run belongs to (exploring or confirming) in ``.fi/run_facts.json``."""
    keep_runs_time(quest_root, key, [run], wall_s)


def keep_runs_time(quest_root: Path, key: str, runs: list[TrialRun], wall_s: float | None) -> None:
    """:func:`_keep_run_time` for the runs of one study that ran in turn (the coarse scans of a search for the best design):
    ``wall_s`` is their wall times added up, the counts and times are the runs' together. For one run it is exactly
    :func:`_keep_run_time`."""
    from . import phased, run_facts

    rows = [r for run in runs for c in run.cells for r in c.rows]
    times = [r["duration_s"] for r in rows if isinstance(r.get("duration_s"), (int, float)) and not isinstance(r["duration_s"], bool)]
    try:
        stage = phased.stage(quest_root)
    except Exception:  # noqa: BLE001 -- a record that cannot be read leaves the stage unsaid
        stage = None
    cells = [c for run in runs for c in run.cells]
    walls = [c.wall_s for c in cells]
    settings_s = (sum(walls) if walls and all(isinstance(w, (int, float)) and not isinstance(w, bool) for w in walls)
                  else None)  # every setting's own wall time added up; None when a setting has none
    shared = {run.per_process for run in runs}
    run_facts.record_trials(quest_root, key=key, wall_s=wall_s, trials=len(rows), cells=len(cells),
                            settings_s=settings_s,
                            trial_sum_s=sum(times) if times else None,
                            stage=stage if stage in (phased.EXPLORE, phased.CONFIRM) else None,
                            at_once=max(run.most_at_once for run in runs) or None,
                            per_process=shared.pop() if len(shared) == 1 else None)


def _note_job(quest_root: Path, record: dict[str, Any], job: dict[str, Any]) -> None:
    """A job id FI has not seen for this plan is a new submission (the last one failed or was cancelled): the results
    an earlier job left are removed, so only this job's are read when it is done."""
    job_id = str(job.get("id") or "")
    if not job_id or record.get("job_id") == job_id:
        return
    if record.get("job_id"):
        # Another job than the one FI saw for this plan. The first id FI sees is this plan's first job: its tasks may
        # already be writing, and there is nothing earlier to clear.
        for task in record.get("plan") or []:
            (Path(quest_root) / task["out"]).unlink(missing_ok=True)
    record["job_id"] = job_id
    try:
        (Path(quest_root) / CLUSTER_RECORD).write_text(json.dumps(record, default=str), encoding="utf-8")
    except OSError:
        pass


def _last_result_json(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            try:
                value = json.loads(line[len("RESULT_JSON:"):].strip())
            except ValueError:
                return None
            return value if isinstance(value, dict) else None
    return None


RUN_RECORD = Path(".fi") / "trials" / "run.json"


def _run_inputs(simulate: Path, grid: Any, runs: int, base: int, deterministic: bool,
                cut: dict[str, Any] | None = None) -> Any:
    """What decides a set of trials, as :class:`core.reuse_key.Inputs`: every file the simulation may read (the model's
    package, a helper module, a parameter file, the quest's ``inputs/`` and ``data/``), FI's own harness, the protocol
    (the whole of it is passed), the count, the base seed and whether each setting runs once (``run_cell``). The quest's
    folder is the one that holds ``code/`` (the simulation's parent folder). ``cut``: for a study cut at the time limit,
    which cut it is (its run id, the order its settings run in and how many it planned, :meth:`TrialsRunner.cut_key`):
    the trials of a run in another order, or of another cut, are not this cut's. A study that is not cut has none, so its
    key is what it always was."""
    from . import reuse_key as _reuse

    return _reuse.computed("trials", Path(simulate).parent.parent, grid, seed=base,
                           config={"runs": runs, "deterministic": deterministic, **({"cut": dict(cut)} if cut else {})})


def _run_key(simulate: Path, grid: Any, runs: int, base: int, deterministic: bool) -> str:
    """The key of :func:`_run_inputs` (what the sizing, the small run and the trials themselves compare)."""
    return _run_inputs(simulate, grid, runs, base, deterministic).key


def _job_key(simulate: Path, protocol: Any, runs: int, base: int, deterministic: bool) -> str:
    """What identifies a submitted cluster job (the ``key`` of ``.fi/trials/cluster.json``): what its tasks run. The
    bytes of every file :func:`core.code_layout.simulation_inputs` lists (the simulation, its helpers and package,
    parameter files, the person's ``inputs/``), the protocol (the whole of it is passed), the count, the base seed and
    whether each setting runs once. A repaired simulation, a changed input or another plan is another job, submitted
    again. Not in it, unlike the trials' reuse key (:func:`_run_inputs`): ``data/``, which the tasks may write into while
    queued; FI's harness, of which the job runs the copy it was given; and an unreadable file, which counts as absent, so
    one unreadable at every poll names the same job each time (unreadable at submission and readable now, or the other
    way, is another job: one resubmission, never one per poll). This is the key FI wrote for a job before the reuse key
    existed, so a job an older FI submitted is the same job here."""
    from . import code_layout as _code_layout

    code = Path(simulate).parent
    root = code.parent
    try:
        text = Path(simulate).read_bytes()
    except OSError:
        text = b""
    package = "".join(f"\n{rel}\n{body}" for rel, body in sorted(_code_layout.package_sources(code).items()))
    text += package.encode("utf-8")
    for path in _code_layout.simulation_inputs(root, code):
        try:
            text += f"\n{_code_layout.input_label(path, root)}\n".encode("utf-8") + path.read_bytes()
        except OSError:
            continue
    return hashlib.sha256(text + json.dumps([protocol, runs, base, deterministic], sort_keys=True, default=str).encode()).hexdigest()


def _why_not_reused(quest_root: Path, inputs: Any) -> str:
    """One plain line saying why the trials of an earlier record are run again (empty: there is no earlier record)."""
    from . import reuse_key as _reuse

    try:
        record = json.loads((Path(quest_root) / RUN_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return _reuse.why_not(record, inputs)


def _file_hashes(quest_root: Path) -> dict[str, str]:
    out = {}
    for name in (LEDGER_NAME, SUMMARY_NAME):
        try:
            out[name] = hashlib.sha256((Path(quest_root) / RAW_DIRNAME / name).read_bytes()).hexdigest()
        except OSError:
            out[name] = ""
    return out


def _save_run(quest_root: Path, key: str, run: TrialRun, inputs: Any = None) -> None:
    from . import reuse_key as _reuse

    record = {"key": key, "files": _file_hashes(quest_root),
              **({"reuse": {**_reuse.stamp(inputs, outputs=_file_hashes(quest_root)),
                            "opened_left_out": _reuse.left_out(run.opened(), inputs.files)}} if inputs is not None else {}),
              "cells": [
        {"key": c.key, "cell": c.cell, "planned": c.planned, "rows": c.rows, "returncode": c.returncode,
         "timed_out": c.timed_out, "stderr": c.stderr[-20000:], "load_error": c.load_error, "levels": _in_run.levels_json(c.levels)}
        for c in run.cells]}
    try:
        (Path(quest_root) / RUN_RECORD).write_text(json.dumps(record, allow_nan=True, default=str), encoding="utf-8")
    except OSError:
        pass


def _load_run(quest_root: Path, key: str, inputs: Any = None) -> TrialRun | None:
    """The trials already run for ``key``, when their record, FI's ledger and the summary are all still there: a rerun
    of the analysis alone (a review's revision, a repaired experiment.py) does not run the simulation again. With
    ``inputs`` (:func:`_run_inputs`), the record must have been written under :mod:`core.reuse_key`'s rule and made from
    exactly those inputs: a record of an older FI is not used, and one whose inputs cannot all be read is not either."""
    root = Path(quest_root)
    ledger, summary = root / RAW_DIRNAME / LEDGER_NAME, root / RAW_DIRNAME / SUMMARY_NAME
    try:
        record = json.loads((root / RUN_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if record.get("key") != key or not ledger.is_file() or not summary.is_file():
        return None
    if inputs is not None:
        from . import reuse_key as _reuse

        if not _reuse.matches(record, inputs, "trials"):
            return None
    if record.get("files") != _file_hashes(root):
        return None  # the ledger or the summary was changed since FI wrote them: the trials are run again
    return TrialRun(cells=[CellRun(**{**c, "levels": _in_run.levels_of(c.get("levels"))}) for c in record.get("cells") or []],
                    ledger_path=ledger, summary_path=summary)


def _outside_executor(executor: Any, quest_root: Path | str, log: Any = None) -> Any:
    """``executor`` running from a copy of code/ outside the quest folder (core/outside_run.py), wrapped once: a run of
    the checks wraps its executor at the start, and every batch it starts uses that one."""
    return executor if isinstance(executor, _outside.OutsideExecutor) else _outside.OutsideExecutor(executor, quest_root,
                                                                                                    log=log)


def _put_harness(path: Path, source: str) -> None:
    """FI's harness at ``path``, as FI wrote it: left as it is when it already reads ``source``, else written whole under
    another name and moved into place. Batches run side by side each copy the quest's code when they start: a harness
    rewritten in place while another batch copied it was copied half written, and that batch ran nothing and reported
    nothing. Anything else at ``path`` (an edit of the experiment's) is replaced, so nothing the experiment wrote is run."""
    try:
        if path.read_text(encoding="utf-8") == source:
            return
    except (OSError, UnicodeDecodeError):
        pass
    temp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        temp.write_text(source, encoding="utf-8")
        os.replace(temp, path)
    except OSError:
        # Another batch has the file open: written whole by the one that got there first, or it says so. A spare copy
        # that cannot be removed either (also held open) is left behind rather than hiding which of the two it was.
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        if path.read_text(encoding="utf-8") != source:
            raise


#: While FI measures the known-answer checks it may keep: the files their runs opened to read (:func:`opened_by_the_checks`).
_OPENED: ContextVar[set[str] | None] = ContextVar("fi_checks_opened", default=None)


#: While a case of the known-answer checks is measured: where each run's record of what the code asked of its settings is
#: kept (:func:`unused_settings`).
_CASE_READS: ContextVar[list[dict[str, Any]] | None] = ContextVar("fi_case_reads", default=None)


#: While one check is measured: the names its runs gave a number per value of, whether the run was made for this check or its
#: trials were read from those another check ran.
_PER_VALUE: ContextVar[set[str] | None] = ContextVar("fi_per_value", default=None)


def _note_per_value(values: dict[str, Any]) -> None:
    seen = _PER_VALUE.get()
    if seen is not None:
        seen.update(n for n, v in values.items() if isinstance(v, dict))


def unused_settings(rows: Any, case: Any, protocol: Any = None) -> tuple[list[str], list[str]]:
    """``(unread, defaults)`` of a check's case, from FI's own record of what each run asked for (:func:`read_facts`).
    ``unread``: the settings the case names that the code never asked for (not even to test with ``in``). ``defaults``: the
    settings the study varies that the case leaves out and the code asked for anyway, so took its own value. Both are empty
    where the record makes no claim (a run failed or was cut short, or the code takes the settings whole). Only the
    settings the case itself names count: one the study holds at the same value in every run (what
    :func:`core.optimise.complete_case` adds) is no part of what the check says."""
    from .optimise import block_of, complete_case  # a late import: core.optimise imports this module

    rows = [r for r in rows if isinstance(r, dict)]
    held = complete_case(protocol, {}) if protocol is not None else {}
    # what a search varies is no setting the study holds, at its baseline value either
    designs = {str(v.get("name")) for v in (block_of(protocol) or {}).get("design_variables") or [] if isinstance(v, dict)}
    named = [str(k) for k, v in dict(case or {}).items() if str(k) in designs or str(k) not in held or held[str(k)] != v]
    if not rows or any(r.get("status") != "ok" for r in rows) or not named:
        return [], []
    facts = read_facts(rows, named)
    if not facts["measurable"] or not facts["never"]:
        return [], []
    grid = _search.study_grid(protocol) if protocol is not None else {}
    varied = {str(a) for a, v in grid.items() if isinstance(v, (list, tuple)) and len(v) > 1}
    asked = {str(k) for r in rows for k in r.get("unknown_reads") or []}
    return list(facts["never"]), sorted((asked & varied) - {str(k) for k in dict(case or {})})


@contextlib.contextmanager
def opened_by_the_checks() -> Any:
    """Collect the files the check runs inside this block opened to read (what the reuse check has to compare)."""
    seen: set[str] = set()
    token = _OPENED.set(seen)
    try:
        yield seen
    finally:
        _OPENED.reset(token)


async def _run_batch(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *, entry: str,
                     cell: dict[str, Any], trials: list[dict[str, Any]], timeout_s: int, env: dict[str, str] | None,
                     thresholds: dict[str, Any] | None, spy_trial: bool = False,
                     levels: list[dict[str, Any]] | None = None,
                     budget_s: float | None = None, log: Any = None,
                     kind: str = "check", at_least: int | None = None) -> tuple[list[dict[str, Any]], Any]:
    """Call one entry function for each of ``trials`` (``trial``, ``seed``) in ONE process: ``(the rows FI's harness
    wrote, in order, the process result)``. ``budget_s``: no trial is started that would not end within it (the first
    always runs); ``at_least``: the trials after the first so many run only until the trials have taken as long as loading
    the simulation took; ``timeout_s`` stops the process. A row is a ``load_error``, or a trial with ``status`` ``ok`` (its
    ``values``) or ``failed``."""
    quest_root = Path(quest_root)
    work = quest_root / ".fi" / "trials"
    work.mkdir(parents=True, exist_ok=True)
    _put_harness(quest_root / HARNESS_PATH, HARNESS_SOURCE)
    # Each batch its own files, named by its nonce: batches run side by side must not overwrite each other's spec or rows.
    nonce = hashlib.sha256(f"oracle|{time.time_ns()}|{id(trials)}".encode()).hexdigest()[:24]
    spec = work / f"oracle.{nonce}.json"
    out = work / f"oracle.{nonce}.out.jsonl"
    opened, noted = _OPENED.get(), work / f"oracle.{nonce}.out.jsonl{OPENED_SUFFIX}"
    try:
        spec.write_text(json.dumps({"module": str(module).replace(chr(92), "/"), "entry": entry,
                                    "cell": cell, "kind": kind,
                                    "levels": _in_run.levels_json(levels), "trials": list(trials), "nonce": nonce,
                                    "thresholds": dict(thresholds or {}), "spy_trial": bool(spy_trial),
                                    **({"budget_s": float(budget_s)} if budget_s is not None else {}),
                                    **({"at_least": int(at_least)} if at_least is not None else {})}, default=str),
                        encoding="utf-8")
        # From a copy of code/ outside the quest folder (core/outside_run.py), as every cell of the study runs.
        result = await _outside_executor(executor, quest_root, log).execute(
            [str(python), HARNESS_PATH.as_posix(), spec.relative_to(quest_root).as_posix(), out.relative_to(quest_root).as_posix(),
             *([noted.relative_to(quest_root).as_posix()] if opened is not None else [])],
            cwd=quest_root, timeout_s=timeout_s, env=env,
        )
        if opened is not None:
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):  # (a stopped run wrote none, and is not kept)
                opened.update(map(str, json.loads(noted.read_text(encoding="utf-8"))["opened"]))
        try:
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError):
            rows = []
    finally:
        # Gone once read (or the run stopped): no later code reads the case a check ran, and no batch's files pile up.
        for done in (spec, out, noted):
            try:
                done.unlink(missing_ok=True)
            except OSError:
                pass
    # Only what the harness FI started wrote (its nonce), each trial it was given once.
    given = {int(t["trial"]): t.get("seed") for t in trials}
    kept: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("nonce") != nonce:
            continue
        if row.get("load_error"):
            kept.append(row)
            continue
        number = row.get("trial")
        if not isinstance(number, int) or number not in given or number in seen or row.get("seed") != given[number]:
            continue
        seen.add(number)
        kept.append(row)
    sink = _CASE_READS.get()
    if sink is not None:
        sink.extend({k: row[k] for k in ("status", "read", "tested", "read_all", "unknown_reads") if k in row}
                    for row in kept if not row.get("load_error"))
    return kept, result


class TimeLimit(str):
    """The reason of a run FI itself stopped at its time limit (``result.timed_out`` of the executor). A reason is a plain
    string everywhere else, so what a program prints or raises can never be mistaken for it: only FI makes this class."""


async def _run_one(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *, entry: str, cell: dict[str, Any],
                   seed: int | None, timeout_s: int, env: dict[str, str] | None, thresholds: dict[str, Any] | None,
                   label: str, trial: int = 0, spy_trial: bool = False,
                   spy_out: dict[str, Any] | None = None,
                   levels: list[dict[str, Any]] | None = None, log: Any = None,
                   kind: str = "check") -> tuple[dict[str, Any] | None, str]:
    """Call one entry function once in its own process: ``(values, "")``, or ``(None, why)`` when it could not.
    ``spy_trial``: count the calls ``run_cell`` makes to ``run_trial`` and the mean of what they returned, per
    name, in ``spy_out`` (``calls``, ``means``)."""
    quest_root = Path(quest_root)
    rows, result = await _run_batch(executor, python, quest_root, module, entry=entry, cell=cell,
                                    trials=[{"trial": int(trial), "seed": seed}], timeout_s=timeout_s, env=env,
                                    thresholds=thresholds, spy_trial=spy_trial, levels=levels, log=log, kind=kind)
    for row in rows:
        if row.get("load_error"):
            return None, str(row["load_error"])
        if row.get("status") == "ok":
            if spy_out is not None:
                spy_out.update(calls=int(row.get("trial_calls") or 0), means=dict(row.get("trial_means") or {}))
            return dict(row.get("values") or {}), ""
        if row.get("status") == "failed":
            where = last_frame(str(row.get("traceback") or ""), quest_root)
            return None, str(row.get("reason") or f"{label} failed") + (f" (at {where})" if where else "")
    return None, (TimeLimit(f"{label} ran out of time") if getattr(result, "timed_out", False)
                  else f"{label} did not report (exit code {result.returncode})")


_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+)')


def last_frame(traceback_text: str, quest_root: Path | str | None = None) -> str:
    """``<file> line <n>`` of the last frame of a Python traceback that is in the quest's own code (``code/...``), the
    place a person opens to fix it; ``""`` when the traceback names none (the error was raised inside a library and
    no frame of the quest's code is in what was kept)."""
    root = str(Path(quest_root)).replace("\\", "/").rstrip("/") + "/" if quest_root else ""
    found = ""
    for match in _FRAME_RE.finditer(traceback_text or ""):
        path = match.group(1).replace("\\", "/")
        if root and path.casefold().startswith(root.casefold()):
            rel = path[len(root):]  # the quest's own folder: what is under it, never the folders above it
        elif "/code/" in path:
            rel = path[path.rfind("/code/") + 1:]
        else:
            rel = path
        # A library's frame (the quest's venv, site-packages) is not the place a person fixes.
        if not rel.startswith("code/") or "site-packages" in rel or "/.venv/" in f"/{rel}":
            continue
        found = f"{rel} line {match.group(2)}"
    return found


def clip_keeping_place(text: str, most: int) -> str:
    """``text`` cut to ``most`` characters, keeping a trailing ``(at <file> line <n>)``: the place is what a person
    opens, so it is the last thing to lose."""
    tail = re.search(r" \(at [^()]+ line \d+\)$", text or "")
    if not tail or len(text) <= most:
        return (text or "")[:most]
    return text[: max(0, most - len(tail.group(0)))] + tail.group(0)


async def run_oracle(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *, timeout_s: int,
                     env: dict[str, str] | None = None, thresholds: dict[str, Any] | None = None,
                     log: Any = None) -> tuple[dict[str, float] | None, str]:
    """Call the simulation's ``oracle()`` in its own process: ``(values, "")``, or ``(None, why)`` when it could not."""
    return await _run_one(executor, python, quest_root, module, entry="oracle", cell={}, seed=None, timeout_s=timeout_s,
                          env=env, thresholds=thresholds, label="oracle()", log=log)


def is_per_trial(oracle: dict[str, Any] | None) -> bool:
    """A check that holds in every single trial: what its ``per_trial`` says (:func:`core.mc_error.per_trial_flag`), and
    only when the plan says nothing, its kind's default (``invariant`` holds in every trial)."""
    if oracle is None:
        return False
    flag = _mc.per_trial_flag(oracle)
    if flag is not None:
        return flag
    return _oracle.kind_of(oracle) == "invariant"


def oracle_entry(have: set[str] | frozenset[str], oracle: dict[str, Any] | None = None, *, per_trial: bool = False,
                 cell_runs_trials: bool = False) -> str:
    """Which simulation function FI calls to measure an oracle: ``"run_trial"`` or ``"run_cell"``.

    The two mean different things. ``run_trial`` is ONE trial of one setting (FI's trial harness calls it once per trial
    and keeps each result); ``run_cell`` is the setting's own number, the one a deterministic study computes or the mean
    over many trials of a random one. A simulation that defines only one of them is called through it. When it defines
    both, the study runs ONLY ``run_trial``, so a check must test that code: a check that holds in every single trial
    (:func:`is_per_trial`) is measured on ``run_trial``; any other check is measured on ``run_cell`` only when
    ``cell_runs_trials`` (``run_cell`` really calls ``run_trial``, so its mean comes from the study's own trials), and
    otherwise on ``run_trial`` as before. A ``run_cell`` with a formula of its own would let a bug in ``run_trial`` pass."""
    if "run_trial" not in have:
        return "run_cell"
    if "run_cell" not in have:
        return "run_trial"
    if per_trial or is_per_trial(oracle) or not cell_runs_trials:
        return "run_trial"
    return "run_cell"


def oracle_entry_for(simulate: Path | str, oracle: dict[str, Any] | None = None, *, per_trial: bool = False) -> str:
    """:func:`oracle_entry` for the simulation file at ``simulate`` (read, not run)."""
    path = Path(simulate)
    have = entries(path)
    reaches = False
    if {"run_trial", "run_cell"} <= have:
        try:
            reaches = cell_runs_trials(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            reaches = False
    return oracle_entry(have, oracle, per_trial=per_trial, cell_runs_trials=reaches)


def _built_from_trials(values: dict[str, float], spy: dict[str, Any], oracle: dict[str, Any] | None) -> bool:
    """Whether what ``run_cell`` returned really comes from the trials it ran: it called ``run_trial`` at least once, and
    for every name both return, ``run_cell``'s number agrees (within the check's own limit) with the mean of what the
    trials returned. A ``run_cell`` that runs a trial and drops it for a formula of its own does not agree."""
    if int(spy.get("calls") or 0) <= 0:
        return False
    limit = _oracle.limit_of(oracle)[1] if oracle is not None else None
    means = spy.get("means") or {}
    for key, v in values.items():
        if key in means and isinstance(v, (int, float)):
            allowed = limit if limit is not None else 1e-6 * max(1.0, abs(v))
            if abs(float(v) - float(means[key])) > allowed:
                return False
    return True


def _bind_case(measure: str, case: dict[str, Any] | None, returned: dict[str, Any]) -> str:
    """``measure`` with each name of a setting the case gives (``h`` of the case ``h=0.1``) that the run did NOT return
    written as the case's number: a check's formula may name its case's own settings. A name the run returned keeps the
    run's number. A formula left with no name the run returned takes nothing from the simulation and is refused as such
    (:func:`_check_from`), in a mean over trials as in one run."""
    own = {str(k): float(v) for k, v in (case or {}).items()
           if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
           and str(k) not in (returned or {})}
    read = set(_forms.names(measure)) | set(_forms.names(measure, across=True))
    own = {k: v for k, v in own.items() if k in read}
    if not own:
        return measure
    return re.sub(r"(?<![\w.])([A-Za-z_]\w*)(?!\w)(?!\s*\()",
                  lambda m: f"({own[m.group(1)]!r})" if m.group(1) in own else m.group(0), str(measure))


def _rows_with_case(rows: list[dict[str, Any]], case: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Each trial's numbers with the case's own settings beside them, for a name THAT trial did not return (a trial that
    returned the name keeps its own number)."""
    own = {str(k): float(v) for k, v in (case or {}).items()
           if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))}
    if not own:
        return rows
    return [{**{k: v for k, v in own.items() if k not in row}, **row} for row in rows]


def _reads_only_case(measure: str, case: dict[str, Any] | None, returned: set[str]) -> bool:
    """Whether ``measure`` reads no name any trial returned (``returned``: every name the trials gave), only settings of
    its case: then it is not a measurement of the simulation."""
    read = set(_forms.names(measure)) | set(_forms.names(measure, across=True))
    return bool(read) and not (read & returned) and read <= {str(k) for k in (case or {})}


async def _case_trials(seen: set[str], *args: Any, **kw: Any) -> tuple[list[dict[str, Any]], Any, list[str], int]:
    """:func:`run_case_trials`, each trial's numbers with its case's settings beside them (:func:`_rows_with_case`);
    ``seen`` collects every name a trial returned itself."""
    rows, why, failed, ran = await run_case_trials(*args, **kw)
    for row in rows:
        seen.update(row)
    return _rows_with_case(rows, {**(kw.get("cell") or {}), **(kw.get("at") or {})}), why, failed, ran


async def run_case(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *, cell: dict[str, Any],
                   timeout_s: int, env: dict[str, str] | None = None, thresholds: dict[str, Any] | None = None,
                   trial: int = 0, oracle: dict[str, Any] | None = None,
                   per_trial: bool = False,
                   in_each_run: dict[str, list[Any]] | None = None,
                   paired: bool = False, log: Any = None, kind: str = "check",
                   per_value: Collection[str] = (), narrow: bool = True, at: dict[str, Any] | None = None,
                   once: dict[bool, Any] | None = None) -> tuple[dict[str, Any] | None, str]:
    """The ENGINE calls the simulation function itself on one case (``run_trial`` at trial ``trial``, 0 unless asked,
    with the seed FI gives that trial of that cell, or ``run_cell``; :func:`oracle_entry` says which): ``(the metrics it
    returned, "")``, or ``(None, why)``. This is how an oracle is measured without asking the script for the number.

    With values compared inside each run (``in_each_run``), the run is given them as in the study, except that a factor the
    case names is given only the value the case names, or the values it lists (:func:`narrowed_to_case`), with the
    study's seed for the case's setting (and a number the case names that the study does not compare, :func:`case_inside`);
    a number per value is then read at the value the case names, or kept as the list of the number at every value
    the case allows when it names only some of the factors compared inside each run (or none): a factor it leaves out is
    not picked for it (:func:`core.in_run.for_case`). ``at``: of the values the case lists, the one the numbers per value
    are read at (:func:`readings`); the run is the same whichever it is, and ``once`` keeps it between the calls that read
    the same run at another of them.

    ``paired``: the study runs trial ``t`` of every setting on one seed (common random numbers), so the case's trial
    gets that seed too (:func:`trial_seed` with ``key=""``), the one the reported trial had."""
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    if not inside:
        return await _run_case(executor, python, quest_root, module, cell=dict(cell), timeout_s=timeout_s, env=env,
                               thresholds=thresholds, trial=trial, oracle=oracle, per_trial=per_trial,
                               seed_key="" if paired else None, log=log, kind=kind)
    run = _case_run(inside, cell, narrow=narrow, at=at)
    if not run.given_all:
        shown = ", ".join(f"{k}={_fmt(v)}" for k, v in cell.items() if k in inside)
        return None, (f"the case sets {shown}; each run compares {', '.join(inside)} inside it, and no value each run is "
                      f"given has that ({', '.join(_in_run.level_key(lv) for lv in run.levels[:6])})")
    if once is not None and narrow in once:
        got, why = once[narrow]
    else:
        got, why = await _run_case(executor, python, quest_root, module, cell={**run.setting, **run.inside}, timeout_s=timeout_s,
                                   env=env, thresholds=thresholds, trial=trial, oracle=oracle, per_trial=per_trial,
                                   levels=run.levels, seed_key="" if paired else cell_key(run.setting), log=log, kind=kind)
        if once is not None:
            once[narrow] = (got, why)
    if got is None:
        if narrow and run.narrowed and _levels_unreadable(why):
            # the code names the values itself rather than reading the list it is given: ask it as the study does
            return await run_case(executor, python, quest_root, module, cell=cell, timeout_s=timeout_s, env=env,
                                  thresholds=thresholds, trial=trial, oracle=oracle, per_trial=per_trial,
                                  in_each_run=in_each_run, paired=paired, log=log, kind=kind, per_value=per_value,
                                  narrow=False, at=at, once=once)
        return None, why
    _note_per_value(got)
    wrong = _in_run.unplaced(got, run.levels, run.more_given, per_value)
    if wrong:
        return None, wrong
    return _in_run.for_case(got, run.read, run.picked), why


async def _run_case(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *, cell: dict[str, Any],
                    timeout_s: int, env: dict[str, str] | None, thresholds: dict[str, Any] | None, trial: int,
                    oracle: dict[str, Any] | None, per_trial: bool, levels: list[dict[str, Any]] | None = None,
                    seed_key: str | None = None, log: Any = None,
                    kind: str = "check") -> tuple[dict[str, Any] | None, str]:
    """:func:`run_case` on the cell the run is given (``seed_key``: the setting the seed is FI's for, the cell's own key
    when not given)."""
    path = Path(module) if Path(module).is_absolute() else Path(quest_root) / module
    entry = oracle_entry_for(path, oracle, per_trial=per_trial)
    base = int((env or {}).get("FI_REPLICATE_SEED") or 0)
    if entry == "run_cell" and "run_trial" in entries(path):
        # The study runs only run_trial: a run_cell measurement counts only if run_cell really called it (a mention the
        # code never reaches, or a call whose result is dropped for a formula of its own, proves nothing). The AST read
        # is the first filter; this is the decision.
        spy: dict[str, Any] = {}
        values, why = await _run_one(executor, python, quest_root, module, entry="run_cell", cell=dict(cell), seed=None,
                                     timeout_s=timeout_s, env=env, thresholds=thresholds, label="run_cell()",
                                     trial=int(trial), spy_trial=True, spy_out=spy, levels=levels, log=log, kind=kind)
        if values is None or _built_from_trials(values, spy, oracle):
            return values, why
        entry = "run_trial"  # run_cell never ran a trial: the check is measured on the code the study runs
    key = cell_key(cell) if seed_key is None else seed_key
    seed = trial_seed(base, key, int(trial)) if entry == "run_trial" else None
    return await _run_one(executor, python, quest_root, module, entry=entry, cell=dict(cell), seed=seed, timeout_s=timeout_s,
                          env=env, thresholds=thresholds, label=f"{entry}()", trial=int(trial), levels=levels, log=log,
                          kind=kind)


def _levels_unreadable(why: Any) -> bool:
    """Whether a run's failure is FI's own refusal of its numbers per value (:class:`core.in_run.LevelsRefused`): the failure
    row's reason starts with the type's name, as every failure's reason starts with its exception type. The wording after it
    is not read."""
    return str(why).startswith(f"{_in_run.LevelsRefused.__name__}:")


def _wanted(given: Any) -> list[Any]:
    """The values a case names of one factor: those of a list, or the one value."""
    return list(given) if isinstance(given, (list, tuple)) else [given]


def narrowed_to_case(inside, named):
    """What a run on a check's case is given to compare inside it: ``inside`` (factor -> its values) with each factor the
    case names cut down to the value the case names, or to the values it lists (the run's own spelling and order of them),
    the factors it leaves out whole. A run
    that is given only the value the case names cannot return a number that belongs to another, so FI does not ask the
    simulation to pick the value out of a list. A value the run is not given leaves the factor as it is (the case is refused
    later, :func:`_case_run`). A case that names none of the factors changes nothing."""
    out = {k: list(v) for k, v in (inside or {}).items()}
    for name, given in (named or {}).items():
        same = [next((x for x in out.get(name, []) if _in_run._same_level_value(w, x)), None) for w in _wanted(given)]
        if same and None not in same:
            out[name] = [x for x in out[name] if any(x is s for s in same)]
    return out


def case_inside(inside: dict[str, list[Any]], cell: dict[str, Any]) -> dict[str, list[Any]]:
    """The values a run on a check's case compares inside it: the study's, with each number the case names (alone or in a
    list) that the study does not compare added at the end. A factor whose values are numbers can be run at any number, so a
    check of a limiting case (a value near zero, say) runs on the simulation itself; a choice the study does not have is not
    added (the simulation has no such alternative), so it is refused as before."""
    out = {k: list(v) for k, v in inside.items()}
    for k, given in cell.items():
        for v in _wanted(given) if out.get(k) else []:
            if (_in_run._number(v) and all(_in_run._number(x) for x in out[k])
                    and not any(_in_run._same_level_value(v, x) for x in out[k])):
                out[k].append(v)
    return out


def listed_values(in_each_run: Any, case: Any) -> dict[str, list[Any]]:
    """The factors compared inside each run for which a check's case gives a list of values: ``{factor: those values}``, as the
    run is given them. Exactly these are compared in the check's run. ``{}`` when the case lists none, or lists one the run
    cannot be given (the case is then refused where it is run)."""
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    listed = {k: v for k, v in (case or {}).items() if k in inside and isinstance(v, (list, tuple))}
    run = _case_run(inside, listed) if listed else None
    return {k: run.inside[k] for k in listed} if run is not None and run.given_all else {}


def readings(in_each_run: Any, case: Any, measure: Any) -> list[dict[str, Any]]:
    """The values a check with this case and ``measure`` is read at: every combination of the values its case lists for what
    each run compares (:func:`listed_values`). They are one run, and the check holds only when it holds at each of them.
    ``[{}]`` when the case lists none, and when the measure takes a number per value as a whole (``max(share)``, ``sum(share)``):
    that is one number of the run."""
    listed = listed_values(in_each_run, case)
    return list(_in_run.level_cells(listed)) if listed and not _forms.takes_whole_lists(measure) else [{}]


@dataclass(frozen=True)
class _CaseRun:
    """A run on a check's case, with values compared inside it (:func:`_case_run`)."""

    setting: dict[str, Any]        # the settings of the case that no run compares inside it (what its seed is of)
    inside: dict[str, list[Any]]   # what the run is given to compare
    levels: Any                    # the same, every combination
    read: Any                      # of those, the ones the case names
    picked: dict[str, Any]         # the one value a number per value is read at, for each factor that has one
    more_given: dict[str, Any]     # the case's value of each factor the run is given more values of than the case names
    narrowed: bool                 # the run is given fewer values than the study compares
    given_all: bool                # every value the case names can be given


def _case_run(in_each_run: dict[str, list[Any]], cell: dict[str, Any], *, narrow: bool = True,
              at: dict[str, Any] | None = None) -> _CaseRun:
    """What a run on a check's case is given and how its numbers per value are read. A factor the case names is given only the
    value or the values it names (``narrow`` off: every value, for a code that names the values itself). A number per value is
    read at the case's value; where the case lists several, at the one ``at`` picks, or, without it, at all of them."""
    whole = case_inside(in_each_run, cell)
    named = {k: v for k, v in cell.items() if k in whole}
    given_all = all(_wanted(v) and all(any(_in_run._same_level_value(w, x) for x in whole[k]) for w in _wanted(v))
                    for k, v in named.items())
    cut = narrowed_to_case(whole, named)
    inside = cut if narrow else whole
    picked = {k: (at or {}).get(k, cut[k][0]) for k in named if given_all and (len(cut[k]) == 1 or k in (at or {}))}
    return _CaseRun(
        setting={k: v for k, v in cell.items() if k not in whole}, inside=inside, levels=_in_run.level_cells(inside),
        read=_in_run.level_cells(cut), picked=picked,
        more_given={k: picked.get(k, cut[k][0]) for k in named if inside[k] != cut[k]},
        narrowed=inside != whole, given_all=given_all)


async def run_case_trials(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *,
                          cell: dict[str, Any], trials: list[int], timeout_s: int, env: dict[str, str] | None = None,
                          thresholds: dict[str, Any] | None = None, in_each_run: dict[str, list[Any]] | None = None,
                          budget_s: float | None = None, paired: bool = False,
                          store: dict[str, dict[str, dict[str, Any]]] | None = None,
                          per_value: Collection[str] = (), narrow: bool = True, parts: int = 1, up_to: int | None = None,
                          at: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], str, list[str], int]:
    """The trials ``trials`` of ``run_trial`` on one case, in ONE process (or up to ``parts`` processes side by side, at
    least two trials to each, each given every k-th trial: a trial's numbers come from its own seed, so they are the same
    in any process), each with the
    seed FI gives that trial of
    that setting (trial 0 gets the seed :func:`run_case` gives it; ``paired``: the seed the paired study gives trial
    ``t`` of every setting, ``key=""``): ``(the values of each trial that finished, in order; why the first trial gave
    none ("" when it did); why each later trial failed; how many trials were started)``. ``budget_s``: no trial is
    started that would not end within it (:func:`_run_batch`); with 0 none is started, and only those in ``store`` are read.
    With values compared inside each run (``in_each_run``) each trial's values are read as :func:`run_case` reads them
    (``at``: at which of the values the case lists).

    ``up_to``: the processes that run ``trials`` go on with the trials after them, up to this number, while their trials
    have taken less time than loading the simulation did, and those are given back too. Without it a check of trials that
    take a millisecond each bought them twenty or sixty to a start of several seconds, and ran out of time on a few hundred
    trials with under a second spent on them (33 of the 54 checks with a recorded trial time that FI's stored studies left
    undecided for lack of time).

    ``store``: the trials already run in this one run of the checks (:func:`measure_oracles` makes it), by case, seed
    and settings: a trial in it is read from it instead of being run again, so two checks on the same case share their
    trials. It lives only as long as that one run of the checks: no trial is ever kept from one run of the checks to
    the next, since no key can name everything a trial reads (a data file, an environment variable, a package).

    Only the trials asked for up to the first one not started are given back and counted: the callers ask next for the
    trials after those they were given. One process stops at its time limit after a run of trials, but processes side by
    side can stop at different places; a trial started past the first gap stays in ``store``, and is read from it when it
    is asked for."""
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    run = _case_run(inside, cell, narrow=narrow, at=at) if inside else None
    levels = run.levels if run is not None else None
    given, key = dict(cell), cell_key(cell)
    if run is not None:
        if not run.given_all:
            return [], "the case names a value each run compares that the run is not given", [], 0
        given, key = {**run.setting, **run.inside}, cell_key(run.setting)
    if paired:
        key = ""
    base = int((env or {}).get("FI_REPLICATE_SEED") or 0)
    if not trials:
        return [], "no trial was asked for", [], 0
    asked = {int(t) for t in trials}
    plan = [{"trial": int(t), "seed": trial_seed(base, key, int(t))}
            for t in [*trials, *range(max(asked) + 1, int(up_to or 0))]]
    store_key = json.dumps({"module": str(module), "cell": given, "levels": _in_run.levels_json(levels), "key": key, "base": base,
                            "thresholds": thresholds or {}, "env": dict(sorted((env or {}).items()))},
                           sort_keys=True, default=str) if store is not None else ""
    stored = dict(store.get(store_key) or {}) if store is not None else {}
    todo = [p for p in plan if str(p["trial"]) not in stored]
    # (the first of ``todo``; the rest are the trials after them)
    wanted = sum(1 for p in todo if p["trial"] in asked) if budget_s is None or budget_s > 0 else 0
    result: Any = None
    if wanted:
        # At least two trials to a process: a process costs its start (and its copy of code/). Each process starts its
        # first trial whatever is left of ``budget_s``, after its start-up, as one process does: they start and run
        # side by side, so the time past the limit is still about one process's start-up and one trial.
        count = max(1, min(int(parts or 1), wanted // 2))
        batches = await asyncio.gather(*(
            _run_batch(executor, python, quest_root, module, entry="run_trial", cell=given, trials=todo[g::count],
                       timeout_s=timeout_s, env=env, thresholds=thresholds, levels=levels, budget_s=budget_s,
                       at_least=len(range(g, wanted, count)) if len(todo) > wanted else None)
            for g in range(count)))
        rows = [row for got, _ in batches for row in got]
        result = batches[0][1]
        fresh: dict[str, dict[str, Any]] = {}
        for row in rows:
            if row.get("load_error"):
                return [], str(row["load_error"]), [], 0
            if row.get("status") == "ok":
                fresh[str(row["trial"])] = {"status": "ok", "values": dict(row.get("values") or {})}
            else:
                where = last_frame(str(row.get("traceback") or ""), quest_root)
                fresh[str(row["trial"])] = {"status": "failed", "reason": str(row.get("reason") or "run_trial() failed")
                                            + (f" (at {where})" if where else "")}
        stored = {**stored, **fresh}
        if fresh and store is not None:
            store[store_key] = stored
    values: list[dict[str, Any]] = []
    failed: list[str] = []
    started = 0
    for p in plan:
        row = stored.get(str(p["trial"]))
        if row is None:
            break  # not started (the time ran out first): the trials after it are not given back either
        started += 1
        if row.get("status") == "ok":
            got = dict(row.get("values") or {})
            _note_per_value(got)
            wrong = _in_run.unplaced(got, levels, run.more_given, per_value) if run is not None else ""
            if wrong:
                return [], wrong, [], started  # no trial is read at a value it may not be of
            values.append(_in_run.for_case(got, run.read, run.picked) if run is not None else got)
            continue
        if p["trial"] == plan[0]["trial"]:
            # The first trial of a check is the one a single-trial check judges: said as before. One that fails first in a
            # later batch is a failed trial like any other, with the trials after it kept.
            why = str(row.get("reason") or "run_trial() failed")
            if run is not None and narrow and run.narrowed and _levels_unreadable(why):
                # the code names the values itself rather than reading the list it is given: ask it as the study does
                return await run_case_trials(executor, python, quest_root, module, cell=cell, trials=trials,
                                             timeout_s=timeout_s, env=env, thresholds=thresholds, in_each_run=in_each_run,
                                             budget_s=budget_s, paired=paired, store=store, per_value=per_value, narrow=False,
                                             parts=parts, up_to=up_to, at=at)
            if p["trial"] == 0:
                return [], why, [], started
        failed.append(str(row.get("reason") or "run_trial() failed"))
    if not values:
        return [], (TimeLimit("run_trial() ran out of time") if getattr(result, "timed_out", False)
                    else f"run_trial() did not report (exit code {getattr(result, 'returncode', None)})"), failed, started
    return values, "", failed, started


def _same_value(a: Any, b: Any) -> bool:
    """Two values a trial returned are the same: numbers to within rounding (two NaNs are the same), anything else equal."""
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
    if not numbers:
        return a == b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


async def unsteady_names(executor: Any, python: Path | str, quest_root: Path, module: Path | str, cells: list[Any], *,
                         timeout_s: int, env: dict[str, str] | None = None,
                         thresholds: dict[str, Any] | None = None, in_each_run: dict[str, list[Any]] | None = None,
                         log: Any = None) -> set[str]:
    """The names of the numbers ``run_cell`` returns that differ when FI calls the fastest setting of a study again, in a
    new process (a timing, a draw from an unseeded source): they are no result of the setting, so they are left out when
    FI judges whether a setting changed anything (:func:`core.flat_output.unchanged_axes`, ``observed_flat_sweep``).
    Only for a study run once per setting with no seed (``cells`` are :class:`CellRun` objects whose trials carry none);
    a setting whose runs compare values inside them (``in_each_run``, the study's) is called again with the same values.
    Empty otherwise, or when the
    setting could not be called again (then every number is compared, as before)."""
    done: list[tuple[float, CellRun, dict[str, Any]]] = []
    for c in cells:
        if getattr(c, "level", None):
            continue  # a value's own record of the per-setting summary, not a run
        for r in getattr(c, "rows", []) or []:
            if r.get("seed") is not None:
                return set()
        row = next((r for r in getattr(c, "rows", []) or [] if r.get("status") == "ok"), None)
        if row is not None:
            seconds = row.get("duration_s")
            done.append((float(seconds) if _scalar(seconds) else float("inf"), c, row))
    if len(done) < 2:
        return set()
    done.sort(key=lambda item: item[0])
    _seconds, cell, row = done[0]
    try:
        if getattr(cell, "levels", None):
            # The run as the study made it: the setting with every value it compares inside, in the same order.
            inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
            again, why = await _run_case(executor, python, quest_root, module, cell={**cell.cell, **inside},
                                         timeout_s=timeout_s,
                                         env=env, thresholds=thresholds, trial=0, oracle=None, per_trial=False,
                                         levels=cell.levels, log=log, kind="scan")
        else:
            again, why = await run_case(executor, python, quest_root, module, cell=dict(cell.cell), timeout_s=timeout_s,
                                        env=env, thresholds=thresholds, trial=0, log=log, kind="scan")
    except Exception as e:  # noqa: BLE001 -- a check of the numbers; the study itself ran
        again, why = None, f"{type(e).__name__}: {e}"
    if again is None:
        if log is not None:
            log.info("[execute] FI could not call a setting again to see which numbers repeat (%s): every number is "
                     "compared", str(why)[:200])
        return set()
    first = {str(n): v for _k, n, v in _in_run.flat("", row.get("values") or {})}
    second = {str(n): v for _k, n, v in _in_run.flat("", again)}
    changed = {n for n in first if n in second and _scalar(first[n]) and not _same_value(first[n], second[n])}
    if changed and log is not None:
        log.info("[execute] called again with the same setting, the simulation returned other values of %s: not a "
                 "result of the setting, left out when FI judges whether a setting changed anything",
                 ", ".join(sorted(changed)[:8]))
    return changed


async def run_cell_again(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *, timeout_s: int,
                         env: dict[str, str] | None = None, thresholds: dict[str, Any] | None = None,
                         most: int = 3, in_each_run: dict[str, list[Any]] | None = None,
                         log: Any = None) -> tuple[bool | None, str]:
    """Whether ``run_cell`` returns the same numbers when FI calls it again, each call in a new process, on up to
    ``most`` settings that ran to the end (the fastest first, and only while their first runs together took under a
    tenth of ``timeout_s``; always at least one): ``(True, "")``, ``(False, what differed)``, or ``(None, why it could not
    be checked)``.

    This is what lets one run per setting stand for a protocol that asked for several: a simulation whose code shows no
    source of random numbers can still draw some (a library that samples by default, the order of a set), and a second
    call that returns other numbers says so where reading the code cannot. Settings that are not called again are not
    checked: randomness that only one of them has can be missed."""
    try:
        record = json.loads((Path(quest_root) / RUN_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "FI's run record could not be read"
    done: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for cell in record.get("cells") or []:
        row = next((r for r in cell.get("rows") or [] if isinstance(r, dict) and r.get("status") == "ok"), None)
        if row is not None and isinstance(cell.get("cell"), dict):
            seconds = row.get("duration_s")
            done.append((float(seconds) if isinstance(seconds, (int, float)) else float("inf"), cell, row))
    if not done:
        return None, "no setting ran to the end"
    done.sort(key=lambda item: item[0])
    spent = 0.0
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    levels = _in_run.level_cells(inside)
    for index, (seconds, cell, row) in enumerate(done[:max(1, most)]):
        spent += seconds
        if index and spent > timeout_s / 10:
            break
        # The setting as the study gave it (with every value each run compares), so the numbers compare one for one.
        again, why = None, ""
        for _attempt in range(2):  # a new venv's first start can fail before it reaches the code (see the execute step)
            if not inside:
                again, why = await run_case(executor, python, quest_root, module, cell=dict(cell["cell"]),
                                            timeout_s=timeout_s, env=env, thresholds=thresholds, trial=0, log=log, kind="scan")
            else:
                again, why = await _run_case(executor, python, quest_root, module, cell={**cell["cell"], **inside},
                                             timeout_s=timeout_s, env=env, thresholds=thresholds, trial=0, oracle=None,
                                             per_trial=False, levels=levels, seed_key=cell_key(cell["cell"]), log=log,
                                             kind="scan")
            if again is not None or "did not report" not in why:
                break
        if again is None:
            return None, why
        first = {_in_run.record_key(k, n) if k else n: v for k, n, v in _in_run.flat("", row.get("values") or {})}
        second = {_in_run.record_key(k, n) if k else n: v for k, n, v in _in_run.flat("", again)}
        changed = sorted(k for k in set(first) | set(second)
                         if k not in first or k not in second or not _same_value(first[k], second[k]))
        if changed:
            shown = ", ".join(f"{k}: {first.get(k)!r} then {second.get(k)!r}" for k in changed[:3])
            return False, f"the setting {cell.get('key')} returned other numbers ({shown})"
    return True, ""


def _check_from(name: str, measure: str, values: dict[str, Any],
                case: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, str]:
    """The check an oracle's measure gives on what one run returned: ``(check or None, the problem or "")``. ``case``: the
    check's case; a setting of it the formula names and the run did not return is read from it (:func:`_bind_case`)."""
    measure = _bind_case(measure, case, values)
    if measure in values:  # one returned name, as every oracle was before formulas: read as it is
        return {"name": name, "value": values[measure], "measured_by": "engine", "returned": dict(values)}, ""
    # How the number is computed is the protocol's formula of what the simulation returned, applied here by the
    # engine (core/oracle_forms.py): the script never decides the representation.
    got = _forms.evaluate(measure, values)
    returned = ", ".join(sorted(values)) or "nothing"
    if not got.unreadable and not _forms.names(measure):
        # A number that takes nothing from the simulation (`0`, `pi - pi`) is not a measurement of it.
        return None, (f"the oracle {name!r}: its number is computed as `{measure}`, which takes nothing the "
                      "simulation returns, so it is not a measurement of the simulation")
    if got.unreadable and _forms.across_calls(measure) and (lacking := [n for n in _forms.names(measure, across=True) if n not in values]):
        # mean() / sd() over the trials: it is the names inside them that the simulation must return.
        return None, (f"the oracle {name!r}: its number is computed as `{measure}`, from "
                      f"{', '.join(repr(n) for n in lacking)}, which the simulation did not return (it returned "
                      f"{returned}; the simulation function must return every name the formula uses)")
    if got.unreadable and _forms.across_calls(measure):
        return None, (f"the oracle {name!r}: its measure `{measure}` takes mean() or sd() over trials, which needs the "
                      "simulation to define run_trial (one trial of a random simulation) and the check to run on trials")
    if got.unreadable or (got.missing and _forms.is_name(measure)):
        return None, (
            f"the oracle {name!r}: the simulation returned {returned} but the oracle measures {measure!r} (the "
            "simulation function must return it" + (f"; as a formula it cannot be read: {got.unreadable}" if
                                                     got.unreadable and not _forms.is_name(measure) else "") + ")"
        )
    if got.missing:
        return None, (
            f"the oracle {name!r}: its number is computed as `{measure}`, from "
            f"{', '.join(repr(n) for n in got.missing)}, which the simulation did not return (it returned "
            f"{returned}; the simulation function must return every name the formula uses)"
        )
    if got.value is None:
        return ({"name": name, "value": None, "measured_by": "engine", "computed_as": measure,
                 "formula_problem": got.problem, "returned": dict(values)},
                f"the oracle {name!r}: its number is computed as `{measure}`, and on its case {got.problem}")
    return {"name": name, "value": got.value, "measured_by": "engine", "computed_as": measure,
            "returned": dict(values)}, ""


def _scalar(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _no_value(name: str, measure: str, rows: list[dict[str, Any]], failed: list[str], bad: list[str], ran: int,
              read_as: str) -> tuple[dict[str, Any], str, bool]:
    """A check none of whose trials has a value of what it measures: a failure sent to repair. One trial without a value
    can be the result's definition; a result that is never there was not measured, as a fault in the code leaves it.
    ``bad``: why the trials of ``rows`` that gave numbers FI cannot use did not count (:func:`core.mc_error.unusable`)."""
    lost, none = [*failed, *bad], len(rows) - len(bad)
    said = (f"the oracle {name!r}: none of the {none} trials on its case that ran to the end gave a value of `{measure}`"
            + (f" ({len(lost)} more trials failed, the first: {clip_keeping_place(lost[0], 200)})" if lost else "") if none else
            f"the oracle {name!r}: none of the {ran} trials on its case gave a number for `{measure}`"
            + (f" (the first: {clip_keeping_place(lost[0], 200)})" if lost else ""))
    verdict, why = _mc.failed_share_verdict(len(lost), ran, "fail")
    record = _mc.record({"dropped": none}, read_as=read_as, verdict=verdict, why=why or "no_value", failed=len(lost),
                        started=ran, failed_example=clip_keeping_place(lost[0], 200) if lost else "")
    return ({"name": name, "value": None, "measured_by": "engine", "computed_as": measure, "formula_problem": said,
             "returned": {}, "mc": record}, said, False)


async def _measure_mean(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *,
                        oracle: dict[str, Any], case: dict[str, Any], measure: str, timeout_s: int,
                        budget_s: float, env: dict[str, str] | None, thresholds: dict[str, Any] | None,
                        in_each_run: dict[str, list[Any]] | None, means: Collection[str], paired: bool,
                        most_trials: int, store: dict[str, Any] | None = None, proportions: Collection[str] = (),
                        repeated: bool | None = None, per_value: Collection[str] = (), parts: int = 1,
                        at: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, str, bool] | None:
    """An oracle whose number is a mean over trials (:func:`core.mc_error.reads_a_mean`), decided on trials of
    ``run_trial`` (core/mc_error.py): a first batch, then more trials, sized from their spread, until three standard
    errors put the mean inside or outside the tolerance, ``budget_s`` is spent or ``most_trials`` are run (then it is not
    decided). A trial that ran to the end without a value of the result is no failed trial: the check is decided on the
    trials that have one, more are started for it, and with none in any trial it fails (:func:`_no_value`). A trial whose
    numbers the check cannot stand on (:func:`core.mc_error.unusable`) counts as failed.
    ``(check or None, problem or "", whether the case could not be run at all)``, or ``None`` when its measure is not a
    number per trial of the names ``run_trial`` returns (then it is measured as any other check, which says what is
    wrong). A number that is the same in every trial of a first batch of at least ``MIN_TRIALS`` is judged at once on
    trial 0's number. ``at``: at which of the values the case lists its numbers per value are read (:func:`readings`)."""
    name = str(oracle["name"]).strip()
    expected, limit, _mode = _oracle.limit_of(oracle)
    most = max(1, int(most_trials))
    seen: set[str] = set()  # every name a trial returned itself
    started = time.monotonic()
    # (No trials past the first batch for a tolerance of 0: such a claim is settled there as a constant; no mean shows it.)
    rows, why, failed, ran = await _case_trials(seen, 
        executor, python, quest_root, module, cell=case, trials=list(range(min(_mc.PILOT_TRIALS, most))),
        timeout_s=timeout_s, env=env, thresholds=thresholds, in_each_run=in_each_run,
        budget_s=budget_s, paired=paired, store=store, per_value=per_value, parts=parts, at=at,
        up_to=most if _oracle._num(oracle.get("tolerance")) else None)
    if not rows:
        return None, why, True
    bound = {**case, **(at or {})}
    if _reads_only_case(measure, bound, seen):
        return None  # measured as one run, which says it takes nothing from the simulation
    used = _mc.measure_names(measure, _mc.returned_names(rows))
    if not used or not all(any(_scalar(r.get(n)) for r in rows) for n in used):
        return None

    def measured() -> dict[str, Any] | None:
        return _mc.statistic(rows, measure, means, expected, limit, proportions, repeated=repeated)

    while (stat := measured()) is None and not _mc.unusable(rows, measure) and len(rows) < most and (
            _mc.failed_share_verdict(len(failed), ran, None)[0] != "fail"):
        # No trial has a value yet: more of them, as for a check not decided yet, before it is said that none has.
        left = budget_s - (time.monotonic() - started)
        if left < 0.5:
            break
        more, _why, more_failed, more_ran = await _case_trials(seen,
            executor, python, quest_root, module, cell=case,
            trials=list(range(ran, ran + min((_mc.GROWTH - 1) * len(rows), most - len(rows)))),
            timeout_s=max(1, int(math.ceil(left)) + 1), env=env, thresholds=thresholds, in_each_run=in_each_run,
            budget_s=left, paired=paired, store=store, per_value=per_value, parts=parts, at=at, up_to=ran + most - len(rows))
        rows, failed, ran = rows + more, failed + more_failed, ran + more_ran
        if not more:
            break
    if stat is None:
        bad = _mc.unusable(rows, measure)
        if _forms.across_calls(measure) or len(bad) < len(rows):
            return _no_value(name, measure, rows, failed, bad, ran, "mean")
        return None  # every trial gave numbers, and none the check can use: said on one run, as any other check
    first = _mc.returned_names(rows)
    # A number is taken for a constant only when at least MIN_TRIALS trials agree: two or three equal draws of a random
    # number are not a constant (a starved first batch of a 0/1/2 count agreed so, and was judged on trial 0 alone). A
    # 0/1 outcome of a random simulation never is: it is judged on its binomial interval (mc_error.statistic).
    # Nor is a run of nothing but 0 or nothing but 1 that misses the tolerance and does not show it yet (``unmoved``).
    if (int(stat["trials"]) >= _mc.MIN_TRIALS and not stat["varies"] and not stat.get("binary") and not stat.get("across")
            and not (stat.get("unmoved") and expected is not None and _mc.mean_verdict(stat, expected, limit) is None)):
        # The check's own number did not move: judged at once on trial 0's number, as a deterministic check is (the first
        # trial with a value, when trial 0 has none).
        check, problem = _check_from(name, measure, first, bound)
        bad = _mc.unusable(rows, measure, stat["on"])
        lost = [*failed, *bad]
        verdict, why_failed = _mc.failed_share_verdict(len(lost), ran, None)
        if not why_failed and stat.get("dropped"):
            verdict = _mc.mean_verdict(stat, expected, limit)  # recorded for its words: some trials have no value
        if check is not None and verdict:
            check["mc"] = _mc.record({**stat, "dropped": len(rows) - len(bad) - int(stat["trials"])}, read_as="once",
                                     verdict=verdict, why=why_failed, failed=len(lost), started=ran,
                                     failed_example=clip_keeping_place(lost[0], 200) if lost else "")
        return check, problem, False
    verdict, why_open = None, ""
    confirm: dict[str, Any] | None = None
    while True:
        verdict = _mc.mean_verdict(stat, expected, limit)
        if verdict == "fail" and confirm is None and len(rows) < most:
            # A fail must show again on trials it was not decided on: the trials' seeds are fixed, so a rare draw of
            # the first ones would otherwise fail correct code at every run of the checks, whatever its repair. As
            # many fresh trials as the fail was decided on, judged alone; a real fault fails there too.
            left = budget_s - (time.monotonic() - started)
            n = min(len(rows), most - len(rows))
            fresh: list[dict[str, Any]] = []
            if left >= 0.5 and n > 0:
                fresh, _why, more_failed, more_ran = await _case_trials(seen, 
                    executor, python, quest_root, module, cell=case, trials=list(range(ran, ran + n)),
                    timeout_s=max(1, int(math.ceil(left)) + 1), env=env, thresholds=thresholds,
                    in_each_run=in_each_run, budget_s=left, paired=paired, store=store, per_value=per_value, parts=parts, at=at,
                    up_to=ran + most - len(rows))
                failed, ran = failed + more_failed, ran + more_ran
            alone = _mc.statistic(fresh, measure, means, expected, limit, proportions, repeated=repeated) if fresh else None
            again = _mc.mean_verdict(alone, expected, limit) if alone is not None else None
            confirm = {"trials": len(fresh), "value": (alone or {}).get("value"), "verdict": again}
            if fresh:
                rows = rows + fresh
                stat = measured() or stat
            if again == "fail" or not fresh:
                verdict = "fail"  # shown again (or no time to look again: the fail stands as decided)
                break
            continue  # not shown again: decided on all the trials, as any other check
        if verdict is not None or (stat.get("value") is None and not stat.get("sd_small")):
            break  # (an sd() of the one trial that has a value so far: more trials, as for a check not decided yet)
        if len(rows) >= most:
            why_open = "most_trials"
            break
        left = budget_s - (time.monotonic() - started)
        if left < 0.5:
            why_open = "time"
            break
        wanted = _mc.trials_wanted(stat, float(expected), float(limit), most=most)  # type: ignore[arg-type]
        extra = min(_mc.trials_to_start(wanted, int(stat["trials"]), len(rows)), most - len(rows))
        more, _why, more_failed, more_ran = await _case_trials(seen, 
            executor, python, quest_root, module, cell=case, trials=list(range(ran, ran + extra)),
            timeout_s=max(1, int(math.ceil(left)) + 1), env=env, thresholds=thresholds, in_each_run=in_each_run,
            budget_s=left, paired=paired, store=store, per_value=per_value, parts=parts, at=at, up_to=ran + most - len(rows))
        rows, failed, ran = rows + more, failed + more_failed, ran + more_ran
        if not more:
            why_open = "time"
            break
        stat = measured() or stat
    bad = _mc.unusable(rows, measure, stat["on"])
    lost = [*failed, *bad]
    if (verdict is None and why_open and not lost
            and _mc.missed_on_few(stat, expected, limit)):
        # No more trials could be run, none failed, and the few there are lie outside the tolerance by more than their
        # wide band.
        verdict, why_open = "fail", ""
    verdict, why_failed = _mc.failed_share_verdict(len(lost), ran, verdict)
    record = _mc.record({**stat, "dropped": len(rows) - len(bad) - int(stat["trials"])}, read_as="mean", verdict=verdict,
                        why=why_failed or why_open, failed=len(lost), started=ran,
                        failed_example=clip_keeping_place(lost[0], 200) if lost else "")
    if confirm is not None:
        record["confirm"] = confirm
    returned: dict[str, float] = {}
    for k in (k for k, v in first.items() if _scalar(v)):
        # A number the check reads is averaged over the trials that have it; any other only when every trial has it.
        has = [float(r[k]) for r in rows if _scalar(r.get(k)) and math.isfinite(r[k])]
        if has and (k in used or len(has) == len(rows)):
            returned[k] = math.fsum(has) / len(has)
    returned["n_trials"] = float(stat["trials"])
    check: dict[str, Any] = {"name": name, "value": stat.get("value"), "measured_by": "engine",
                             **({} if measure in first else {"computed_as": measure}), "returned": returned,
                             "mc": record}
    if stat.get("value") is None:
        problem = stat.get("problem") or "the formula gives no number"
        check["formula_problem"] = problem
        return check, f"the oracle {name!r}: its number is computed as `{measure}`, and on its case {problem}", False
    return check, "", False


async def _measure_every(executor: Any, python: Path | str, quest_root: Path, module: Path | str, *,
                         oracle: dict[str, Any], case: dict[str, Any], measure: str, timeout_s: int,
                         budget_s: float, env: dict[str, str] | None, thresholds: dict[str, Any] | None,
                         in_each_run: dict[str, list[Any]] | None, paired: bool,
                         most_trials: int, store: dict[str, Any] | None = None, per_value: Collection[str] = (),
                         parts: int = 1, at: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, str, bool] | None:
    """A rule every trial keeps (core/mc_error.py), judged on a first batch of ``run_trial`` trials (trial 0 among them,
    with the seed :func:`run_case` gives it, so it is never weaker than trial 0 alone): the trial furthest from the
    expected value decides. Same return as :func:`_measure_mean`. Trials that all give the same number are judged as
    before, on trial 0's (and carry no ``mc``)."""
    name = str(oracle["name"]).strip()
    expected, limit, _mode = _oracle.limit_of(oracle)
    most = max(1, int(most_trials))
    seen: set[str] = set()  # every name a trial returned itself
    pilot = min(_mc.PILOT_TRIALS, most)
    started = time.monotonic()
    # A rule of every trial is judged on all ``most`` trials, not on the first batch alone: a disagreement that shows only
    # in trial 25 must not pass. The first batch is an early stop (a fault seen there stops at once); only when it holds
    # are the rest run, in what is left of the time.
    rows, why, failed, ran = await _case_trials(seen, 
        executor, python, quest_root, module, cell=case, trials=list(range(pilot)),
        timeout_s=timeout_s, env=env, thresholds=thresholds, in_each_run=in_each_run,
        budget_s=budget_s, paired=paired, store=store, per_value=per_value, parts=parts, at=at)
    if not rows:
        return None, why, True
    bound = {**case, **(at or {})}
    if _reads_only_case(measure, bound, seen):
        return None  # measured as one run, which says it takes nothing from the simulation
    used = _mc.measure_names(measure, _mc.returned_names(rows))
    if not used or not all(any(_scalar(r.get(n)) for r in rows) for n in used):
        return None
    if expected is None or limit is None or len(_mc.unusable(rows, measure)) == len(rows):
        # nothing to judge by, or numbers in every trial and none the check can use: said on one trial, as before
        one = next((r for r, v in zip(rows, _mc.per_trial_values(rows, measure)) if v is not None), rows[0])
        return (*_check_from(name, measure, one, bound), False)

    def judge() -> tuple[dict[str, Any] | None, str, str | None, str, list[float | None], bool]:
        values = _mc.per_trial_values(rows, measure)
        finite = [v for v in values if v is not None]
        if not finite:  # no trial has a value (yet)
            return None, "", None, "", values, False
        varies = any(abs(v - finite[0]) > 1e-15 + 1e-12 * abs(finite[0]) for v in finite[1:])
        worst = _mc.worst(values, float(expected)) if varies else next(i for i, v in enumerate(values) if v is not None)
        got, said = _check_from(name, measure, rows[worst], bound)  # type: ignore[index]
        if got is None or got.get("value") is None:
            return got, said, None, "", values, varies
        verdict = "pass" if abs(float(got["value"]) - float(expected)) <= float(limit) else "fail"
        verdict, why_failed = _mc.failed_share_verdict(len(failed) + len(_mc.unusable(rows, measure)), ran, verdict)
        return got, said, verdict, why_failed, values, varies

    check, problem, verdict, why_failed, values, varies = judge()
    why_open = ""
    if verdict != "fail" and ran < most:
        # The extra trials may use at most the first batch's share of the check's time, and never more than is left of
        # it, so the checks after this one keep the time they had.
        left = min(budget_s * _mc.PILOT_SHARE, budget_s - (time.monotonic() - started))
        more: list[dict[str, Any]] = []
        if left >= 0.5 or at:  # (the trials run to read another of the case's values are read whatever the time)
            left = left if left >= 0.5 else 0.0
            more, _why, more_failed, more_ran = await _case_trials(seen, 
                executor, python, quest_root, module, cell=case, trials=list(range(ran, most)),
                timeout_s=max(1, int(math.ceil(left)) + 1), env=env, thresholds=thresholds, in_each_run=in_each_run,
                budget_s=left, paired=paired, store=store, per_value=per_value, parts=parts, at=at)
            rows, failed, ran = rows + more, failed + more_failed, ran + more_ran
        check, problem, verdict, why_failed, values, varies = judge()
        if check is not None and ran < most:
            # Not every trial was judged: the pass of the trials that were is kept for stop and repair (an honest run
            # never loses a pass for lack of time) but it is its own verdict, "partial", with the counts, so every
            # record that says what was checked says it was not all of it.
            why_open = "time"
            if verdict == "pass":
                verdict = "partial"
    finite, bad = [v for v in values if v is not None], _mc.unusable(rows, measure)
    lost = [*failed, *bad]
    if not finite:
        return _no_value(name, measure, rows, failed, bad, ran, "every_trial")
    if check is None or check.get("value") is None:
        return check, problem, False
    none = len(rows) - len(bad) - len(finite)
    if varies or why_failed or why_open or none:
        check["mc"] = _mc.record({"trials": len(finite), "dropped": none, "varies": varies,
                                  "on": "trials"}, read_as="every_trial", verdict=verdict,
                                 why=why_failed or why_open, failed=len(lost), started=ran, trials_asked=most,
                                 failed_example=clip_keeping_place(lost[0], 200) if lost else "",
                                 **({"judged": ran, "planned": most} if verdict == "partial" else {}))
    return check, problem, False


#: How often ``measure_oracles`` says in the log that the known-answer checks are still running (seconds).
ORACLE_BEAT_S = 60.0


def _case_key(case: Any) -> str:
    """One case's identity among the checks of one run of them: the checks with the same case share its trials."""
    return json.dumps(case, sort_keys=True, default=str)


def case_reads(oracles: list[dict[str, Any]]) -> dict[str, list[str]]:
    """For each case of ``oracles`` (by :func:`_case_key`), the names the checks on it read from what a call returns: every
    name each check's ``measure`` may be read from (:func:`core.oracle_forms.read_names`), in the checks' order. FI's own
    record of what a check takes from a call, told to every call of that case
    (:data:`core.oracle_check.CHECK_READS_ENV`), so the code computes those numbers and may skip the rest of the study: the
    check of one real study took 47 s a trial, of which its own numbers took 0.9 s."""
    out: dict[str, list[str]] = {}
    for oracle in oracles:
        own = _oracle.case_of(oracle)
        if own is None:
            continue
        key = _case_key(own[0])
        out[key] = list(dict.fromkeys([*out.get(key, []), *_forms.read_names(own[1])]))
    return out


#: One measurement of the known-answer checks per version of the simulation, the latest last (:func:`keep_known_answers`).
KNOWN_ANSWERS_RECORD = Path(".fi") / "known_answers_measured.json"
#: How many versions are kept: a version of the code tried and given up leaves the one before it to go on with.
_KNOWN_ANSWERS_KEPT = 4


def _answers_that_stand(checks: list[dict[str, Any]], problems: list[str]) -> list[dict[str, Any]]:
    """The checks that measuring again on the same code, in the same time (it is in the key), would tell nothing more about: each
    has a number, and is not open, or failed, for lack of time or because a trial failed (which can be the machine's: no memory,
    a full disk). None when something went wrong while they ran. The trials' seeds are fixed: a check that passed on the trials
    there was time for (``partial``, said as such) stands."""
    def may_change(check: dict[str, Any]) -> bool:
        mc = check.get("mc") if isinstance(check.get("mc"), dict) else {}
        confirm = mc.get("confirm") if isinstance(mc.get("confirm"), dict) else None
        return ((mc.get("why") in ("time", "failed_trials") and mc.get("verdict") not in ("pass", "partial"))
                or (confirm is not None and not confirm.get("trials")))

    return [] if problems else [
        c for c in checks if c.get("measured_by") == "engine" and c.get("value") is not None and not may_change(c)]


def kept_known_answers(quest_root: Path, inputs: Any) -> list[dict[str, Any]] | None:
    """The checks measured before from exactly ``inputs`` (:func:`core.reuse_key.computed`, ``known_answers``) that stand, else
    ``None``. A check of the plan that is not among them is still to be measured (:func:`still_to_measure`)."""
    from . import reuse_key as _reuse

    try:
        kept = json.loads((Path(quest_root) / KNOWN_ANSWERS_RECORD).read_text(encoding="utf-8"))["measured"]
        for entry in reversed(kept):
            if _reuse.matches(entry, inputs, "known_answers") and isinstance(entry.get("checks"), list):
                return entry["checks"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def keep_known_answers(quest_root: Path, inputs: Any, checks: list[dict[str, Any]], problems: list[str],
                       opened: Collection[str] = ()) -> bool:
    """Keep the known-answer checks just measured for the next pass over the same simulation: those that would come out the same
    again (:func:`_answers_that_stand`), when the runs read no file the key does not compare (``opened``). Whether any was kept; a
    record that cannot be written only means they are run again."""
    from . import reuse_key as _reuse

    stand = _answers_that_stand(checks, problems)
    if not inputs.complete or not stand or _reuse.left_out(sorted(opened), inputs.files):
        return False
    path = Path(quest_root) / KNOWN_ANSWERS_RECORD
    try:
        kept = [e for e in json.loads(path.read_text(encoding="utf-8"))["measured"] if (e.get("reuse") or {}).get("key") != inputs.key]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        kept = []
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"measured": [*kept, {"reuse": _reuse.stamp(inputs), "checks": stand}][-_KNOWN_ANSWERS_KEPT:]}, allow_nan=True)
        path.write_text(text, encoding="utf-8")
    except (OSError, TypeError, ValueError):
        return False
    return True


def still_to_measure(oracles: list[dict[str, Any]], kept: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The checks of the plan that ``kept`` does not answer (all of them when two have one name: a number could not be placed)."""
    names = [str(o.get("name") or "").strip() for o in oracles]
    known = {str(c.get("name") or "").strip() for c in kept or []}
    return [o for o, name in zip(oracles, names) if name not in known] if len(set(names)) == len(names) else list(oracles)


def in_plan_order(oracles: list[dict[str, Any]], kept: list[dict[str, Any]], measured: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The kept checks and the ones measured now, one of each name (the kept one), as one run of them all gives them."""
    place = {str(o.get("name") or "").strip(): i for i, o in enumerate(oracles)}
    known = {str(c.get("name") or "").strip() for c in kept}
    both = [*kept, *(c for c in measured if str(c.get("name") or "").strip() not in known)]
    return sorted(both, key=lambda c: place.get(str(c.get("name") or "").strip(), len(place)))


async def measure_oracles(executor: Any, python: Path | str, quest_root: Path, module: Path | str,
                          oracles: list[dict[str, Any]], **kw: Any) -> tuple[list[dict[str, Any]], list[str], bool]:
    """:func:`_measure_oracles`, with a line in ``log`` every :data:`ORACLE_BEAT_S` seconds while it runs: a run of the
    checks at the plan's own precision can take most of an hour with nothing else written (53 minutes on a real study),
    which a person or a watcher cannot tell from a hang. Every caller runs the checks through here."""
    log = kw.get("log")
    if not hasattr(log, "info"):
        return await _measure_oracles(executor, python, quest_root, module, oracles, **kw)
    done = asyncio.Event()
    start = time.monotonic()

    async def beat() -> None:
        while not done.is_set():
            try:
                await asyncio.wait_for(done.wait(), timeout=ORACLE_BEAT_S)
            except asyncio.TimeoutError:
                try:
                    from .run_estimate import plain_duration

                    log.info("[oracle] checking the code against %d known answer(s) — still running, %s elapsed",
                             len(oracles), plain_duration(time.monotonic() - start))
                except Exception:  # noqa: BLE001 -- a line that cannot be written never stops the checks
                    pass

    task = asyncio.ensure_future(beat())
    try:
        return await _measure_oracles(executor, python, quest_root, module, oracles, **kw)
    finally:
        # Stopped, not awaited: waiting here could swallow a cancellation of the caller that arrives during the wait.
        done.set()
        task.cancel()


def _one_of_settings(oracle: dict[str, Any], names: list[str],
                     runs: list[tuple[dict[str, Any], list[dict[str, Any]], list[str], list[bool]]],
                     ) -> tuple[list[dict[str, Any]], list[str], list[bool]]:
    """One check from the settings it is measured at (``runs``: each setting's case, its checks, its problems, whether time
    ran out), in the form one setting gives. ``names``: the settings its case gives several values.

    The check is the setting that says most against it: one outside the tolerance, else one that gave no number (then the
    check has none, whatever the others gave), else one the trials did not decide, else one judged on part of its trials;
    among equals the one farthest from the expected value. So it is met only when every setting was measured and met. When
    the settings without a number are only those there was no time for, the others are met or not decided and the check is
    not decided for lack of time (``mc``), as one on trials is: that says nothing against the code. When FI's record says the
    code never asked for some of ``names`` in any of these runs (``settings.unread``), or that it asked for nothing at all and
    returned the same numbers at every setting, the settings that differ in nothing else
    were one and the same run, so the check has no number either, unless one of them is outside the tolerance.
    ``settings`` on the check: how many there are (``count``), how many gave a number (``measured``), how many are
    inside the tolerance (``met``), and which one the number is of (``at``). A problem several settings share is said once."""
    expected = _oracle.limit_of(oracle)[0]
    name = str(oracle["name"]).strip()
    given = [checks[0] if checks else None for _case, checks, _p, _t in runs]
    judged = [_oracle.judged([oracle], {"checks": [c], "engine_measured": True})[0] if c is not None else {} for c in given]
    have = [c for c in given if c is not None]
    never = [n for n in names if have and all(n in (c.get("unread") or []) for c in have)]
    silent = [c.pop("asked_nothing", False) for c in have]
    if len(have) > 1 and all(silent) and all((c.get("value"), c.get("returned")) == (have[0].get("value"), have[0].get("returned"))
                                             for c in have):
        never = list(names)
    told_apart = [n for n in names if n not in never]
    late = [j.get("value") is None and t[0] for j, (*_x, t) in zip(judged, runs)]
    open_on_time = any(late) and not never and any(j.get("value") is not None for j in judged) and all(
        l or j.get("value") is not None for l, j in zip(late, judged))

    def against(j: dict[str, Any]) -> tuple[int, float]:
        value = j.get("value")
        if value is None:
            return -1 if open_on_time else 3, 0.0
        rank = (4 if j.get("passed_by_engine") is False else 3 if never else 2 if j.get("passed_by_engine") is None
                else 1 if j.get("partial") else 0)
        return rank, abs(value - expected) if expected is not None else 0.0

    ranked = [against(j) for j in judged]
    at = ranked.index(max(ranked))  # the first of equals, in the study's order
    check = dict(given[at] or {"name": name, "value": None, "measured_by": "engine"})
    if ranked[at][0] == 3 and check.get("value") is not None:  # numbers of fewer settings than there are (``never``)
        check["value"] = None
        check.pop("mc", None)
    for key in ("unread", "defaults"):
        if found := list(dict.fromkeys(n for c in have for n in c.get(key) or [])):
            check[key] = found

    def told(kept: list[bool]) -> int:
        """How many of the settings ``kept`` marks were different runs of the code."""
        return len({_case_key({n: case[n] for n in told_apart}) for keep, (case, *_x) in zip(kept, runs) if keep})

    measured = told([j.get("value") is not None for j in judged])
    check["settings"] = {
        "count": len(runs), "measured": measured, "met": told([j.get("passed_by_engine") is True for j in judged]),
        # (with the value inside the run it is of, when the check was read at several there)
        "at": {**{k: runs[at][0][k] for k in names}, **((given[at] or {}).get("settings") or {}).get("at", {})},
        **({"unread": never} if never else {})}
    if open_on_time and ranked[at][0] < 4:
        check["mc"] = _mc.record({}, read_as="settings", verdict="undecided", why="time", failed=0, started=0,
                                 settings=len(runs), measured=measured)
    where: dict[str, list[str]] = {}
    for (case, _checks, problems, _t), too_late in zip(runs, late):
        for p in problems:
            if too_late and "mc" in check and check["mc"].get("read_as") == "settings":
                # Said as a check that is not decided, so no repair is asked for it (oracle_check.undisputed).
                p = f"the oracle {name!r} was not decided: the checks ran out of time before it was measured everywhere"
            where.setdefault(p, []).append(_oracle.case_words({k: case[k] for k in names}))
    said = [f"{p} (at {len(places)} of its {len(runs)} settings: {'; '.join(places[:3])}{'; ...' if len(places) > 3 else ''})"
            for p, places in where.items()]
    if never:
        said.append(f"the oracle {name!r} was measured at {measured} of its {len(runs)} settings only: "
                    f"{_oracle.unread_words(never)}")
    return [check], said, [any(t[0] for *_x, t in runs)]


async def _measure_oracles(executor: Any, python: Path | str, quest_root: Path, module: Path | str,
                           oracles: list[dict[str, Any]], *, timeout_s: int, env: dict[str, str] | None = None,
                          thresholds: dict[str, Any] | None = None, case_env: dict[str, str] | None = None,
                          in_each_run: dict[str, list[Any]] | None = None, log: Any = None,
                          mean_names: Collection[str] | None = None, most_trials: int | None = None,
                          paired: bool = False, proportion_names: Collection[str] | None = None,
                          repeated: bool | None = None, unrun: dict[str, str] | None = None,
                          protocol: dict[str, Any] | None = None, at_once: int = 1,
                          among: list[dict[str, Any]] | None = None,
                          ) -> tuple[list[dict[str, Any]], list[str], bool]:
    """``(checks, problems, timed_out)`` for the declared oracles. An oracle with a case is measured by the ENGINE: it calls
    the simulation function on that case and reads the measure from what comes back (``measured_by: "engine"``). The rest
    are read from the script's ``oracle()`` (``measured_by: "script"``), called once and only when one needs it.

    On a simulation with ``run_trial`` (core/mc_error.py), a check whose number is a mean over trials is decided on as
    many trials as its tolerance needs, at most ``most_trials``, and a rule every trial keeps is judged on the worst of a
    first batch of trials; such a check carries ``mc``: how it was read, its trials, their error and the verdict they
    gave (``pass``, ``fail`` or ``undecided``). All of these checks share ``timeout_s``: each is given an equal part of it
    (``timeout_s`` over the number of such checks, never more than is left of it, at least 1 s), whatever runs beside it.
    ``mean_names``: the protocol's metrics that are means over runs (a mean check whose names are all among them is the
    formula on their means). ``paired``: the study gives trial ``t`` of every setting one seed, and so do the checks.
    ``unrun``: when given, it is filled with ``{check name: why}`` for each case the simulation could not be run on (the
    run's own reason: a trial that did not report, a load error; a :class:`TimeLimit` when FI stopped it at its limit).
    ``protocol``: when given, each case is made a full setting the way the study's own cells are (the case's named values
    over the settings every cell holds, :func:`core.optimise.complete_case`), so a check is not called without a setting the
    simulation reads in every cell of the study; a numerical setting FI made finer for the study has the plan's own value
    here (:func:`core.refinement_check.as_planned`).
    ``at_once``: how many cases are checked at the same time (the engine passes the settings it runs at once). The checks
    on one case run one after another, so they share its trials; the cases run side by side, each check on trials given
    ``timeout_s`` over the number of such checks (never more than is left of it, at least 1 s), the same share at any
    ``at_once``. With 1 every check runs in turn, as before; the checks and problems are given in the oracles' order
    either way (a check decided within its share gives the same value, trials and verdict; one stopped by time may run
    fewer extra trials side by side, as trials there are slower).
    ``among``: all the plan's checks in its order, when ``oracles`` are only those of them still to be measured: each has the
    share of the time, and a case's calls are told the names, they have when all the checks run (the processes the others
    leave free may give an open check more trials in that time).

    A check whose case lists values of what each run compares is one run on exactly those, read at each of them
    (:func:`readings`). A check whose case gives settings several values (:func:`core.oracle_check.settings_of`, read with ``protocol``) is
    measured at each of its settings and gives one check: the setting farthest from the expected value
    (:func:`_one_of_settings`). Its settings share the time the check has: on trials each has an equal part of the check's
    part; called once each, they have ``timeout_s`` of time in which any of them runs (side by side where ``at_once``
    allows; the time other checks hold the processes is not theirs), and one there is no time left for is said to have run
    out of time (the check is then not decided, unless another setting failed). When every number is inside the tolerance but the
    code never asked for one of the settings, the settings are measured once more in whole runs, in which the code is not told
    what the check reads: a code that skips what the check does not need asks for the setting there, and the check is
    judged on those runs; one that does not ask for it there either never uses it."""
    checks: list[dict[str, Any]] = []
    problems: list[str] = []
    timed_out = False
    declared = list(oracles)
    of_check: list[int] = list(range(len(declared)))  # which declared check each run below belongs to
    if protocol is not None:
        from .optimise import complete_case  # a late import: core.optimise imports this module
        from .refinement_check import as_planned

        protocol = as_planned(quest_root, protocol)

        def at_settings(items: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
            return [(i, one) for i, o in enumerate(items) for one in (
                [{**o, "case": complete_case(protocol, case)} for case in _oracle.settings_of(o, protocol)]
                or [{**o, "case": complete_case(protocol, o["case"])} if isinstance(o.get("case"), dict) else o])]

        placed = at_settings(declared)
        of_check, oracles = [i for i, _ in placed], [o for _, o in placed]
        checks_on_trials = among or declared
        among = [o for _, o in at_settings(among)] if among else None
    else:
        checks_on_trials = among or declared
    settings_n = Counter(of_check)  # how many settings each declared check is measured at
    clocks: dict[int, list[float]] = {}  # of a check called once at each setting: [seconds used, runs now, since when]
    # Every case, every batch of trials and the script's oracle() run from a copy of code/ outside the quest folder
    # (core/outside_run.py), as the study's cells do.
    executor = _outside_executor(executor, quest_root, log)
    # A case runs with the environment a trial of the main run has (``case_env``; the engine gives it exactly that), never
    # with the oracle-mode variable ``FI_ORACLE`` set for the script's own oracle(); what FI adds is said by FI's own records
    # (the call's kind, and below what its checks read), never a mode the code may answer with other numbers.
    cenv = case_env if case_env is not None else {k: v for k, v in (env or {}).items() if k != "FI_ORACLE"}
    # What the checks on each case read from its calls, told to every call of that case (:func:`case_reads`): a call of a
    # check computes what the check needs, not the whole study. One list per case, so the checks on one case still share
    # its trials (the environment is part of what names a stored trial).
    reads = case_reads(among or oracles)
    path = Path(module) if Path(module).is_absolute() else Path(quest_root) / module
    try:
        has_trial = "run_trial" in entries(path)
    except (OSError, ValueError):
        has_trial = False
    means = frozenset(mean_names or ())
    proportions = frozenset(proportion_names or ())  # judged on their binomial interval (mc_error.statistic)
    most = int(most_trials or _mc.MAX_TRIALS)

    def on_trials(oracle: dict[str, Any]) -> str:
        """``"mean"``, ``"every"`` or ``""`` (measured as before, on one run)."""
        if not has_trial or _oracle.case_of(oracle) is None:
            return ""
        if _mc.reads_a_mean(oracle):
            return "mean"
        try:
            return "every" if oracle_entry_for(path, oracle) == "run_trial" else ""
        except (OSError, ValueError):
            return ""

    total = sum(1 for o in checks_on_trials if on_trials(o))  # the checks on trials, which share the limit equally
    began = time.monotonic()
    store: dict[str, Any] = {}  # the trials run in this one run of the checks, shared by the checks on one case
    per_run = _in_run.per_run_names(protocol) if protocol is not None else set()
    results: dict[int, tuple[list[dict[str, Any]], list[str], list[bool]]] = {}
    read_rows: dict[str, list[dict[str, Any]]] = {}  # what each case's runs asked of their settings (shared by its checks)
    # The processes the cases do not fill (``at_once`` over the cases run side by side) go to each case's trials.
    cases = len({json.dumps(c[0], sort_keys=True, default=str) for c in map(_oracle.case_of, oracles) if c is not None})
    parts = max(1, int(at_once or 1) // max(1, min(int(at_once or 1), cases)))

    async def measure_one(index: int, oracle: dict[str, Any], whole: bool = False) -> None:
        """:func:`measure_inner`, and what FI's record says the code did not take from the check's case: kept on the
        check, and said beside each of its problems."""
        own = _oracle.case_of(oracle)
        if own is None:
            return
        rows = read_rows.setdefault(_case_key(own[0]) + ("|whole" if whole else ""), [])
        token = _CASE_READS.set(rows)
        try:
            await measure_inner(index, oracle, whole)
        finally:
            _CASE_READS.reset(token)
        unread, defaults = unused_settings(rows, own[0], protocol)
        if settings_n[of_check[index]] > 1 and results[index][0] and rows and all(
                r.get("status") == "ok" and r.get("read") == [] and not r.get("unknown_reads") and not r.get("read_all") for r in rows):
            results[index][0][0]["asked_nothing"] = True  # (read and taken off by _one_of_settings)
        if unread:
            got_checks, got_problems, _ = results[index]
            for check in got_checks:
                check["unread"] = list(unread)
                if defaults:
                    check["defaults"] = list(defaults)
            if not got_checks:  # (a check that was measured says it itself, beside its verdict: oracle_check.problems)
                got_problems[:] = [f"{p} ({_oracle.unread_words(unread)})" for p in got_problems]

    async def measure_inner(index: int, oracle: dict[str, Any], whole: bool) -> None:
        """:func:`measure_at` at each of the values the check's case lists for what each run compares (:func:`readings`;
        almost every check has one reading). They are one run, read at each value, and make one check, the value farthest from
        the expected one (:func:`_one_of_settings`); the first reading has the check's time, the next what is left of it. A
        check that reads only numbers the run gives once is read once."""
        own = _oracle.case_of(oracle)
        if own is None:
            results[index] = ([], [], [False])
            return
        case, measure = own
        values = readings(in_each_run, case, measure)
        names = [str(measure), *_forms.names(measure, across=True)]
        once: dict[bool, Any] = {}
        began_at = time.monotonic()
        read: list[tuple[dict[str, Any], tuple[list[dict[str, Any]], list[str], list[bool]]]] = []
        seen: set[str] = set()
        token = _PER_VALUE.set(seen)
        try:
            for at in values:
                await measure_at(index, oracle, whole, at, once, time.monotonic() - began_at if read else None)
                read.append((at, results[index]))
                if not results[index][0] or not seen.intersection(names):
                    return  # it could not be run or read there, or is one number of the run: the same at every value
        finally:
            _PER_VALUE.reset(token)
        if len(values) > 1:
            results[index] = _one_of_settings(oracle, list(values[0]), [({**case, **at}, *got) for at, got in read])

    async def measure_at(index: int, oracle: dict[str, Any], whole: bool, at: dict[str, Any], once: dict[bool, Any],
                         used_s: float | None) -> None:
        out: tuple[list[dict[str, Any]], list[str], list[bool]] = ([], [], [False])
        results[index] = out
        case, measure = _oracle.case_of(oracle)  # type: ignore[misc]
        name = str(oracle["name"]).strip()
        how = on_trials(oracle)
        told = dict(cenv) if whole else {**cenv, _oracle.CHECK_READS_ENV: json.dumps(reads[_case_key(case)])}
        # The numbers this check reads that may differ between the values compared inside each run: a plain number for
        # one of them is not read as the value the case names (core/in_run.py ``unplaced``).
        per_value = [n for n in dict.fromkeys(re.findall(r"[A-Za-z_]\w*", str(measure))) if n not in per_run]
        if how:
            # Each check gets an equal part of the limit, whatever runs beside it and in whatever order the checks start
            # (never more than is left of the limit, at least 1 s): a rule every trial keeps spends a set part of its share on more
            # trials, so a share that grew with the time saved side by side (what is left over the checks still to
            # start) gave the last check to start nearly all of the limit, and a real study's checks took longer side by
            # side than one at a time. The time saved is the cases' overlap.
            # (``used_s``: what the check's earlier readings of the same run took of its part)
            part, left_s = timeout_s / max(total, 1) / settings_n[of_check[index]], timeout_s - (time.monotonic() - began)
            share = max(1.0, min(part, left_s)) if used_s is None else max(0.0, min(part - used_s, left_s))
            kw = dict(oracle=oracle, case=case, measure=measure, timeout_s=timeout_s, budget_s=share, env=told,
                      thresholds=thresholds, in_each_run=in_each_run, paired=paired, most_trials=most,
                      store=store, per_value=per_value, parts=parts, at=at)
            got = (await _measure_mean(executor, python, quest_root, module, means=means, proportions=proportions,
                                       repeated=repeated, **kw)
                   if how == "mean"
                   else await _measure_every(executor, python, quest_root, module,
                                             **{**kw, "most_trials": int(most_trials) if most_trials else _mc.EVERY_TRIALS}))
            if got is not None:
                check, problem, not_run = got
                if not_run:
                    out[1].append(f"the oracle {name!r}: the simulation could not be run on its case "
                                  f"({clip_keeping_place(problem, 300)})")
                    if unrun is not None:
                        unrun[name] = problem
                    out[2][0] = out[2][0] or isinstance(problem, TimeLimit)
                else:
                    if check is not None:
                        out[0].append(check)
                    if problem:
                        out[1].append(problem)
                return
        # The clock of a check called once at each of several settings goes on only while one of them runs.
        clock = clocks.setdefault(of_check[index], [0.0, 0, 0.0]) if settings_n[of_check[index]] > 1 else [0.0, 0, 0.0]
        now = time.monotonic()
        left = timeout_s - clock[0] - (now - clock[2] if clock[1] else 0.0)
        if left < timeout_s and left <= 1 and not once:
            values, why = None, TimeLimit("this check ran out of time before this setting")
        else:
            if not clock[1]:
                clock[2] = now
            clock[1] += 1
            try:
                values, why = await run_case(executor, python, quest_root, module, cell=case, timeout_s=max(1, int(left)),
                                             env=told, thresholds=thresholds, oracle=oracle, in_each_run=in_each_run,
                                             paired=paired, log=log, per_value=per_value, at=at, once=once)
            finally:
                clock[1] -= 1
                if not clock[1]:
                    clock[0] += time.monotonic() - clock[2]
        if values is None:
            out[1].append(f"the oracle {name!r}: the simulation could not be run on its case "
                          f"({clip_keeping_place(why, 300)})")
            if unrun is not None:
                unrun[name] = why
            out[2][0] = out[2][0] or isinstance(why, TimeLimit)
            return
        check, problem = _check_from(name, measure, values, {**case, **at})
        if check is not None:
            out[0].append(check)
        if problem:
            out[1].append(problem)

    # One group per case, in the oracles' order: the checks on one case run in turn (they share its trials in ``store``),
    # the cases side by side, at most ``at_once`` at a time.
    slots = max(1, min(int(at_once or 1), cases))
    if slots > 1 or parts > 1:
        # Each case beside the others gets its share of the cores, and fewer cases run at once when the memory would
        # not hold them, as the study's settings run side by side do (a case's checks run in one process at a time).
        # The same share as each of the study's own settings gets (``at_once`` of them side by side), whatever the number
        # of cases.
        # A case's trials run in ``parts`` processes: never more processes than ``at_once``, each with the share of the
        # cores one of the study's settings gets, and a case counted in memory as all of them.
        cenv = _execution.threads_beside(cenv, int(at_once), _execution.quest_cores(executor))

    async def measure_all(todo: list[tuple[int, dict[str, Any]]], whole: bool = False) -> None:
        groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for index, oracle in todo:
            own = _oracle.case_of(oracle)
            if own is not None:
                groups.setdefault(_case_key(own[0]), []).append((index, oracle))
        if slots == 1 and parts == 1:
            # One at a time: in the oracles' own order, as before.
            for index, oracle in todo:
                await measure_one(index, oracle, whole)
            return
        gate = _execution.SettingsGate(slots, log=log)
        metered = executor.meter

        def meter(peak_mb: float | None) -> None:
            gate.note(peak_mb * parts if peak_mb is not None else None)
            if metered is not None:
                metered(peak_mb)

        async def measure_group(members: list[tuple[int, dict[str, Any]]]) -> None:
            async with gate.slot():
                for index, oracle in members:
                    await measure_one(index, oracle, whole)

        tasks: list[asyncio.Future[None]] = []
        try:
            executor.meter = meter
            tasks = [asyncio.ensure_future(measure_group(members)) for members in groups.values()]
            await asyncio.gather(*tasks)
        except BaseException:
            # One case could not be measured: the others are stopped and waited for, so none goes on writing after
            # the checks have returned.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            executor.meter = metered

    def of_settings(mine: int, runs: list[int]) -> tuple[list[dict[str, Any]], list[str], list[bool]]:
        names = list(_oracle.several_values(declared[mine], protocol)) if protocol is not None else []
        return _one_of_settings(declared[mine], names, [(oracles[i]["case"], *results[i]) for i in runs]) if names else results[runs[0]]

    await measure_all(list(enumerate(oracles)))
    by_check: dict[int, list[int]] = {}
    for index in sorted(results):
        by_check.setdefault(of_check[index], []).append(index)
    # A code told what a check reads may skip a setting that number does not need, which looks the same as ignoring it: when
    # that alone leaves a check without a number, its settings are measured in whole runs, as the study's own.
    whole_runs = [i for mine, runs in by_check.items()
                  if (first := of_settings(mine, runs)[0]) and (first[0].get("settings") or {}).get("unread")
                  and first[0].get("value") is None
                  and all(results[i][0] and results[i][0][0].get("value") is not None for i in runs) for i in runs]
    if whole_runs:
        await measure_all([(i, oracles[i]) for i in whole_runs], whole=True)
    for mine, runs in by_check.items():
        got_checks, got_problems, got_timed_out = of_settings(mine, runs)
        if unrun is not None and got_checks and got_checks[0].get("settings") and got_checks[0].get("value") is not None:
            # It has a number: a setting outside the tolerance, or it is open for lack of time.
            unrun.pop(str(declared[mine]["name"]).strip(), None)
        checks += got_checks
        problems += got_problems
        timed_out = timed_out or got_timed_out[0]
    if any(_oracle.case_of(o) is None for o in oracles):
        values, why = await run_oracle(executor, python, quest_root, module, timeout_s=timeout_s, env=env, thresholds=thresholds,
                                       log=log)
        if values is None:
            problems.append(f"simulate.py's oracle() did not give its values: "
                            f"{clip_keeping_place(why.strip(), 300) or 'no reason given'}")
            timed_out = timed_out or isinstance(why, TimeLimit)
        else:
            checks += [{"name": k, "value": v, "measured_by": "script"} for k, v in values.items()
                       if not any(str(o["name"]).strip().lower() == str(k).strip().lower() for o in oracles if _oracle.case_of(o))]
    return checks, problems, timed_out


def read_ledger(quest_root: Path) -> list[dict[str, Any]] | None:
    """The trial rows of FI's own ledger (run-manifest schema), or ``None`` when FI wrote none for this quest."""
    path = Path(quest_root) / RAW_DIRNAME / LEDGER_NAME
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("event") == "trial":
            rows.append({"cell": row.get("cell"), "trial": row.get("trial"), "status": row.get("status"),
                         **({"reason": row["reason"]} if row.get("reason") else {})})
    return rows


def _value_key(v: Any) -> str | None:
    """A number as the ledger and a JSON round trip both keep it (12 significant digits), or ``None`` if not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return f"{float(v):.12g}"


class _Whole(Counter):
    """Counts that are complete when they are made and refuse a change, so that what was read from them once
    (:func:`_prepared`) stays true: a check reads tens of thousands of lists against a record of a million values, and
    comparing the record with itself for every list was all of its time."""

    def _refuse(self, *_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("a pooled record of the trials is not changed: add up a Counter of your own")

    __setitem__ = __delitem__ = pop = popitem = clear = setdefault = __ior__ = __iadd__ = __isub__ = __iand__ = _refuse


def pooled(per_cell: dict[str, dict[str, Counter]]) -> dict[str, Counter]:
    """The per-setting values of :func:`recorded_values_by_cell`, added together per name."""
    out: dict[str, Counter] = {}
    for by_name in per_cell.values():
        for name, counts in by_name.items():
            out.setdefault(name, Counter()).update(counts)
    return {name: _Whole(counts) for name, counts in out.items()}


def _trial_id(row: dict[str, Any]) -> int | None:
    """A row's trial number, or ``None`` when it has none (never read as trial 0)."""
    t = row.get("trial")
    return t if isinstance(t, int) and not isinstance(t, bool) and t >= 0 else None


def recorded_rows_by_cell(quest_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Each trial FI ran to the end, as a row: its setting (cell key), trial number, seed and the whole dict
    ``run_trial`` returned for it, checked against the hash FI's ledger holds for that trial (a row whose values no
    longer match is left out; :func:`recorded_values_by_cell` says so). What a mean over a subset of the trials is
    joined on: the same trial's membership and value, never two separate pools."""
    root = Path(quest_root)
    try:
        record = json.loads((root / RUN_RECORD).read_text(encoding="utf-8"))
        lines = (root / RAW_DIRNAME / LEDGER_NAME).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return {}
    hashes: dict[tuple[str, int], str] = {}
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if (isinstance(row, dict) and row.get("event") == "trial" and row.get("status") == "ok"
                and _trial_id(row) is not None):
            hashes[(str(row.get("cell")), _trial_id(row))] = str(row.get("values_sha256") or "")
    out: dict[str, list[dict[str, Any]]] = {}
    for cell in record.get("cells") or []:
        key = str(cell.get("key"))
        for row in cell.get("rows") or []:
            if not isinstance(row, dict) or row.get("status") != "ok":
                continue
            values = row.get("values") if isinstance(row.get("values"), dict) else {}
            digest = hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=True).encode("utf-8")).hexdigest()
            if _trial_id(row) is None or hashes.get((key, _trial_id(row))) != digest:
                continue
            # A run that compared values inside it is a row of its setting (its numbers per run) and one per value.
            per_run, per_level = _in_run.split(values)
            for where, named in [(key, per_run), *((_in_run.record_key(key, lk), v) for lk, v in per_level.items())]:
                if named or where == key:
                    out.setdefault(where, []).append({"cell": where, "trial": row.get("trial"), "seed": row.get("seed"),
                                                      "values": named})
    return out


#: What a mean over a subset of the trials needs from the simulation under research, said the same way by the check,
#: the repair and the implement prompt.
RETURN_MEMBERSHIP = (
    "Under research, a mean over the trials a proportion counts is recomputed by FI from its own trial record, trial "
    "by trial: run_trial must return, under the proportion's own id `{given}`, 1 (the trial is in the subset) or 0 "
    "(it is not) for every trial, and the quantity the mean averages under the mean's own id `{metric}`; a cut-off "
    "that decides it is read from FI_THRESHOLDS, never written into the script."
)


def given_rows_problems(protocol: dict[str, Any] | None, rows_by_cell: dict[str, list[dict[str, Any]]],
                        result_json: Any, *, ok_trials: int = 0) -> tuple[list[str], list[str]]:
    """Under research, a mean over the trials a proportion counts (a metric with ``given``), checked trial by trial:
    FI takes, from its own record, the trials of each reported stratum (or of the run) whose ``given`` is 1, and the
    analysis's count must be how many there are and its values must be those same trials' values of one quantity
    (or that value divided by the trial's own size setting), as a multiset. ``(analysis's to fix, simulation's to
    fix)``: values or a count that are not those trials' are the analysis's; a record with no 0/1 ``given`` is the
    simulation's (:data:`RETURN_MEMBERSHIP`), and so is a record that cannot be read while the ledger says trials ran
    (``ok_trials``): the trials are run again. Every mapping holding the mean's values is checked, under a stratum
    key or not (a ``summary`` or ``results`` wrapper is the whole run); the values are one quantity the trials
    returned, the same one in every stratum, never a quantity that is only 0 and 1."""
    from core import run_manifest as _rm

    if not isinstance(protocol, dict) or result_json is None:
        return [], []
    grid = _search.study_grid(protocol)
    given_of = {str(m["id"]): str(m["given"]) for m in protocol.get("metrics") or []
                if isinstance(m, dict) and m.get("kind") == "mean" and m.get("given") and m.get("id")}
    if not given_of:
        return [], []
    if not rows_by_cell:
        if ok_trials > 0:
            return [], [
                f"FI's record of the trials' own values (.fi/trials/run.json) is missing or unreadable, though its ledger "
                f"says {ok_trials} trial(s) ran to the end: a mean over a subset of the trials cannot be checked trial "
                "by trial without it, so the trials are run again"
            ]
        return [], []
    keyed = _named_settings.BySetting()  # the key FI's record gives each setting
    for key in rows_by_cell:
        canon, _why = _rm._canonicalize_cell(key, grid)
        if canon is not None:
            keyed[canon] = key
    settings = _rm._settings_of(grid)
    all_cells = sorted(rows_by_cell)
    sizes = _count_axes(grid)
    analysis: list[str] = []
    simulation: list[str] = []

    def membership(row: dict[str, Any], given: str) -> int | None:
        v = row["values"].get(given)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v not in (0, 1):
            return None
        return int(v)

    for metric, given in sorted(given_of.items()):
        rows = [r for key in all_cells for r in rows_by_cell[key]]
        if any(membership(r, given) is None for r in rows):
            simulation.append(
                f"`{metric}` is a mean over the trials `{given}` counts, but FI's trial record does not hold `{given}` "
                f"as 1 or 0 for every trial, so FI cannot tell which trials the mean is over. "
                + RETURN_MEMBERSHIP.format(given=given, metric=metric)
            )
            continue

        if any(not isinstance(r["values"].get(metric), (int, float)) or isinstance(r["values"].get(metric), bool)
               for r in rows if membership(r, given) == 1):
            simulation.append(
                f"`{metric}` is a mean over the trials `{given}` counts, but FI's trial record does not hold the "
                f"quantity it averages, under `{metric}`, as a number for every trial in the subset. "
                + RETURN_MEMBERSHIP.format(given=given, metric=metric)
            )
            continue

        def forms(subset: list[dict[str, Any]]) -> dict[str, list[float | None]]:
            """The subset's values of ``metric`` as the trials returned them, and each divided by a size setting, as
            the list of per-trial values (``None`` where a trial's value is not a finite number)."""
            plain: list[float | None] = []
            divided: dict[str, list[float | None]] = {axis: [] for axis in sizes}
            for r in subset:
                v = r["values"].get(metric)
                x = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
                plain.append(x)
                parsed = _rm._parse_cell(r["cell"]) or {}
                for axis in sizes:
                    try:
                        a = float(parsed.get(axis, "nan"))
                    except ValueError:
                        a = float("nan")
                    divided[axis].append(x / a if x is not None and a and math.isfinite(a) else None)
            return {metric: plain, **{f"{metric}/{axis}": vals for axis, vals in divided.items()}}

        def same_multiset(reported: list[Any], expected: list[float | None]) -> bool:
            if len(reported) != len(expected):
                return False
            got_nulls = sum(1 for x in reported if x is None)
            if got_nulls != sum(1 for x in expected if x is None):
                return False
            counts = Counter(_exact_key(x) for x in expected if x is not None)
            numbers = [x for x in reported if x is not None]
            return _missing_exact(numbers, counts) == 0

        common: set[str] | None = None
        first_at = ""
        for under, mapping in _rm._mappings_with(result_json, f"{metric}_values"):
            where = f"`{under}`" if under is not None else "the top level"
            cells, why = _rm._stratum_cells(under, grid, settings) if under is not None else (None, None)
            if why:
                continue  # shaped like a stratum the grid does not have: the manifest check reports it
            if not cells and any(axis in mapping for axis in grid):  # a record that names its setting as fields
                analysis.append(
                    f"{where} holds a stratum's values with its setting as fields, not as a key: each setting is its own "
                    "stratum, keyed like `load=1.5,N=100` (its settings, as `name=value`), so its mean is checked "
                    "against that setting's trials and not against the whole run"
                )
                continue
            # A key that is no setting at all (`summary`, `results`, a list of records) holds the whole run's mean.
            own = cells.among(keyed) if cells else all_cells
            subset = [r for key in own for r in rows_by_cell.get(key, []) if membership(r, given) == 1]
            reported = _rm._values_of(mapping, metric)
            if not subset and not reported:
                continue
            count, count_why = _rm._whole(mapping.get(f"{given}_count"))
            if count_why is None and count is not None and count != len(subset):
                analysis.append(
                    f"at {where}, `{given}_count` says {count:g}, but FI's trials of those settings returned "
                    f"`{given}` = 1 for {len(subset)} of them: the mean is over every trial in the subset, not a "
                    "selection"
                )
            matched = {name for name, vals in forms(subset).items() if same_multiset(reported, vals)}
            if not matched:
                analysis.append(
                    f"at {where}, `{metric}_values` are not the values of `{metric}` for the trials whose `{given}` is "
                    f"1 (FI took those {len(subset)} trial(s) from its own record, trial by trial): a mean over a "
                    "subset lists each of its trials' own value once, and no trial outside it. " + _rm.DERIVED
                )
            elif common is None:
                common, first_at = matched, where
            elif not (common & matched):
                analysis.append(
                    f"at {where}, `{metric}_values` are the subset's values as `{sorted(matched)[0]}`, but at {first_at} "
                    f"as `{sorted(common)[0]}`: one mean averages one quantity, in the same form, in every stratum"
                )
            else:
                common &= matched
    return analysis, simulation


def recorded_values_by_cell(quest_root: Path) -> tuple[dict[str, dict[str, Counter]], list[str]]:
    """Every value FI's trials returned, per setting (its cell key) and per name (the keys of ``run_trial``'s dict),
    counted, and what stood in the way.

    The values are in FI's run record (``.fi/trials/run.json``, each trial's dict as the harness reported it); each
    trial's dict is checked against the hash FI's ledger holds for it, so a record edited after the trials ran is found
    rather than believed. Only trials that ran to the end count."""
    root = Path(quest_root)
    try:
        record = json.loads((root / RUN_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, []
    hashes: dict[tuple[str, int], str] = {}
    try:
        for line in (root / RAW_DIRNAME / LEDGER_NAME).read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if (isinstance(row, dict) and row.get("event") == "trial" and row.get("status") == "ok"
                    and _trial_id(row) is not None):
                hashes[(str(row.get("cell")), _trial_id(row))] = str(row.get("values_sha256") or "")
    except OSError:
        return {}, []
    out: dict[str, dict[str, Counter]] = {}
    altered = 0
    for cell in record.get("cells") or []:
        for row in cell.get("rows") or []:
            if not isinstance(row, dict) or row.get("status") != "ok":
                continue
            values = row.get("values") or {}
            digest = hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=True).encode("utf-8")).hexdigest()
            if _trial_id(row) is None or hashes.get((str(cell.get("key")), _trial_id(row))) != digest:
                altered += 1
                continue
            # Each value's numbers are its own setting's (core/in_run.py): a number per run is counted once per run.
            for where, name, value in _in_run.flat(str(cell.get("key")), values):
                key = _value_key(value)
                if key is not None:
                    out.setdefault(where, {}).setdefault(str(name), Counter())[key] += 1
    problems = []
    if altered:
        from core import run_manifest as _rm

        problems = [_rm.fabricated(
            f"{altered} trial(s) in FI's run record (.fi/trials/run.json) no longer match the ledger's hash of their "
            f"values: the record was changed after the trials ran, so FI runs the trials again")]
        (root / RUN_RECORD).unlink(missing_ok=True)  # the next run cannot reuse it: the trials are run afresh
    return out, problems


def recorded_series(quest_root: Path, names: set[str] | list[str]) -> dict[str, dict[str, list[float]]]:
    """For each of ``names`` (keys of ``run_trial``'s dict), its values per setting (cell key) in trial order, from FI's run
    record, counting only trials that ran to the end and whose values still match the ledger's hash (as
    :func:`recorded_values_by_cell` checks them; a changed record is left to that function to report). Empty when FI kept
    no record."""
    root = Path(quest_root)
    wanted = {str(n) for n in names}
    try:
        record = json.loads((root / RUN_RECORD).read_text(encoding="utf-8"))
        lines = (root / RAW_DIRNAME / LEDGER_NAME).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return {}
    hashes: dict[tuple[str, int], str] = {}
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if (isinstance(row, dict) and row.get("event") == "trial" and row.get("status") == "ok"
                and _trial_id(row) is not None):
            hashes[(str(row.get("cell")), _trial_id(row))] = str(row.get("values_sha256") or "")
    out: dict[str, dict[str, list[tuple[int, float]]]] = {}
    for cell in record.get("cells") or [] if isinstance(record, dict) else []:
        for row in cell.get("rows") or []:
            if not isinstance(row, dict) or row.get("status") != "ok" or _trial_id(row) is None:
                continue
            values = row.get("values") or {}
            digest = hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=True).encode("utf-8")).hexdigest()
            if hashes.get((str(cell.get("key")), _trial_id(row))) != digest:
                continue
            for where, name, v in _in_run.flat(str(cell.get("key")), values):
                if (name in wanted and isinstance(v, (int, float)) and not isinstance(v, bool)
                        and math.isfinite(v)):
                    out.setdefault(name, {}).setdefault(where, []).append((_trial_id(row), float(v)))
    return {name: {key: [v for _, v in sorted(rows)] for key, rows in cells.items()} for name, cells in out.items()}


def _level_text(value: Any) -> str:
    """A setting's value as text, a number read as a number (``0`` and ``0.0`` are one value). A structured value (an array
    setting) is read member by member, from the grid's list or from the ``[0.5;0.8]`` text :func:`cell_key` wrote for it, so
    the two spellings of one array are one value."""
    if isinstance(value, (list, tuple)):
        return "[" + ";".join(_level_text(x) for x in value) + "]"
    text = str(value).strip()
    if len(text) >= 2 and text[0] == "[" and text[-1] == "]":
        inner = text[1:-1].strip()
        return "[" + ";".join(_level_text(x) for x in re.split(r"[;,]", inner) if x.strip()) + "]"
    try:
        return repr(float(str(value).strip()))
    except ValueError:
        return str(value).strip()


def copied_settings(quest_root: Path, grid: dict[str, list[Any]], names: set[str] | list[str]) -> dict[str, list[str]]:
    """For each of ``names``, the settings of ``grid`` at whose every value FI's run record holds the same value for it,
    trial by trial (the same trial ids, and equal values, an undefined one equal to an undefined one), wherever the other
    settings are held: a measurement the trials make once and return under each value of the setting (two procedures run
    on the same random numbers, and a difference between them returned by both). Measured from FI's own record, never from
    a name; a setting is copied only when every value of it holds the name and at least one trial has a number there.
    Trials whose values no longer match the ledger's hash are left out (as :func:`recorded_values_by_cell` does)."""
    root = Path(quest_root)
    wanted = {str(n) for n in names}
    axes = [a for a, v in (grid or {}).items() if isinstance(v, list) and len(v) > 1]
    if not wanted or not axes:
        return {}
    try:
        record = json.loads((root / RUN_RECORD).read_text(encoding="utf-8"))
        lines = (root / RAW_DIRNAME / LEDGER_NAME).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return {}
    hashes: dict[tuple[str, int], str] = {}
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if (isinstance(row, dict) and row.get("event") == "trial" and row.get("status") == "ok"
                and _trial_id(row) is not None):
            hashes[(str(row.get("cell")), _trial_id(row))] = str(row.get("values_sha256") or "")
    series: dict[str, dict[str, dict[int, Any]]] = {}
    for cell in record.get("cells") or [] if isinstance(record, dict) else []:
        for row in cell.get("rows") or []:
            if not isinstance(row, dict) or row.get("status") != "ok" or _trial_id(row) is None:
                continue
            values = row.get("values") or {}
            digest = hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=True).encode("utf-8")).hexdigest()
            if hashes.get((str(cell.get("key")), _trial_id(row))) != digest:
                continue
            for where, name, v in _in_run.flat(str(cell.get("key")), values):
                if name in wanted:
                    number = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                    series.setdefault(name, {}).setdefault(where, {})[_trial_id(row)] = (
                        number if number is not None and math.isfinite(number) else None)
    out: dict[str, list[str]] = {}
    for name, by_key in series.items():
        parsed = {key: dict(p.split("=", 1) for p in key.split(",") if "=" in p) for key in by_key}
        for axis in axes:
            levels = {_level_text(v) for v in grid[axis]}
            groups: dict[tuple, dict[str, dict[int, Any]]] = {}
            spelled_twice = False
            for key, cell in parsed.items():
                if axis in cell:
                    rest = tuple(sorted((a, v) for a, v in cell.items() if a != axis))
                    level = _level_text(cell[axis])
                    spelled_twice = spelled_twice or level in groups.get(rest, {})
                    groups.setdefault(rest, {})[level] = by_key[key]
            # Every value of the setting, each once, and nothing else; and the same trials and values at each.
            same = bool(groups) and not spelled_twice and all(
                set(g) == levels and all(s == next(iter(g.values())) for s in g.values()) for g in groups.values())
            if same and any(v is not None for g in groups.values() for s in g.values() for v in s.values()):
                out.setdefault(name, []).append(axis)
    return out


#: Grid axis names that are a size (a population, a number of agents): the only axes a trial's value may be divided by.
_SIZE_AXIS = re.compile(
    r"^(n|n_\w+|\w+_n|size|\w+_size|size_\w+|population|pop\w*|agents|n_?agents|particles|n_?particles|"
    r"individuals|nodes|n_?nodes|households)$",
    re.IGNORECASE,
)


def _count_axes(grid: dict[str, list[Any]]) -> list[str]:
    """The grid axes that are sizes: named like one (N, population, agents, ...: never a seed, a replicate or a rate
    such as a load) and every value a whole number above 1. The only axes a trial's value may be divided by to make it a
    fraction."""
    out = []
    for axis, values in grid.items():
        nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if (_SIZE_AXIS.match(str(axis).strip()) and nums and len(nums) == len(values)
                and all(float(v).is_integer() and v > 1 for v in nums)):
            out.append(axis)
    return out


def _exact_key(v: Any) -> str | None:
    """A number to ten significant digits: equal up to floating-point noise, never up to a rounding a script chose."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return f"{float(v):.10g}"


def _derived_counts(per_cell: dict[str, dict[str, Counter]], cells: list[str], name: str,
                    grid: dict[str, list[Any]]) -> list[Counter]:
    """The values of ``name`` in ``cells`` as they are, and each divided by one of the cell's own size axes
    (:func:`_count_axes`): every form a list of that quantity may take (a queue length, or a queue length divided by N).
    Keyed by :func:`_exact_key`."""
    from core import run_manifest as _rm

    sizes = _count_axes(grid)
    forms: dict[str | None, Counter] = {None: Counter()}
    for key in cells:
        counts = (per_cell.get(key) or {}).get(name)
        if not counts:
            continue
        parsed = _rm._parse_cell(key) or {}
        for value, n in counts.items():
            try:
                x = float(value)
            except (TypeError, ValueError):
                continue
            k = _exact_key(x)
            if k is not None:
                forms[None][k] += n
            for axis in sizes:
                try:
                    a = float(parsed.get(axis, "nan"))
                except ValueError:
                    continue
                if a and math.isfinite(a):
                    k = _exact_key(x / a)
                    if k is not None:
                        forms.setdefault(axis, Counter())[k] += n
    return list(forms.values())


#: How close a printed value must be to a trial's: a float32 or a float printed in full passes, a rounding does not.
_VALUE_REL_TOL = 1e-6


def _missing_exact(values: list[Any], counts: Counter) -> int:
    """How many of ``values`` are not among ``counts`` (each counted value used once): equal within a relative
    :data:`_VALUE_REL_TOL` (the noise of storing a number in fewer bits), never within a rounding the script chose."""
    return _missing_in(values, _sorted_values(counts))


def _sorted_values(counts: Counter) -> list[float]:
    """Every counted value as often as it was counted, in order."""
    return sorted(float(k) for k, n in counts.items() for _ in range(max(int(n), 0)))


def _first_left(at: int, step: int, size: int, used_up: Callable[[int], bool], past: dict[int, int]) -> int:
    """The first position from ``at`` on, going by ``step``, that is not used up (outside ``0..size`` when none is).
    ``past`` keeps, for one list and one direction, where to go on from a used-up position, so that equal or close values,
    of which a record of counts or 0/1 outcomes is full, are not passed one by one again for every value of the list."""
    while 0 <= at < size:
        if at in past:
            past[at] = past.get(past[at], past[at])
            at = past[at]
        elif used_up(at):
            past[at] = at + step
            at += step
        else:
            break
    return at


def _missing_in(values: list[Any], pool: list[float]) -> int:
    """:func:`_missing_exact` against the :func:`_sorted_values` of the counts, which it leaves as they are."""
    import bisect

    used: set[int] = set()
    past: dict[int, int] = {}
    missing = 0
    for x in values:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            continue
        v = float(x)
        tol = max(abs(v) * _VALUE_REL_TOL, 1e-12)
        i = _first_left(bisect.bisect_left(pool, v - tol), 1, len(pool), used.__contains__, past)
        if i < len(pool) and pool[i] <= v + tol:
            used.add(i)
        else:
            missing += 1
    return missing


#: Fewest reported values a selection of the trials is looked for in: a single value is the extreme of any list.
_SELECTION_MIN_VALUES = 3

#: Fewest ways to choose the reported values out of a setting's trials for "they are exactly the largest" to be worth
#: saying: an honest subset of 3 of 20 trials is the top 3 once in 570 draws, so a small setting is not judged.
_SELECTION_MIN_CHOICES = 20000


def _extreme_selection(values: list[Any], per_cell: dict[str, dict[str, Counter]], cells: list[str], name: str,
                       grid: dict[str, list[Any]], thresholds: list[float]) -> str | None:
    """``"largest"`` or ``"smallest"`` when ``values`` are exactly the largest (or the smallest) values of ``name`` among the trials of ``cells``, as they are or divided by a size setting, while the trials returned more values than
    that: the signature of the best results picked out of every setting. Not when a threshold the protocol fixes
    separates them from the rest of the trials: that is what a mean over the trials beyond a cut-off looks like."""
    numbers = [float(x) for x in values if isinstance(x, (int, float)) and not isinstance(x, bool)
               and math.isfinite(float(x))]
    k = len(numbers)
    if k < _SELECTION_MIN_VALUES:
        return None
    for form in _derived_counts(per_cell, cells, name, grid):
        pool = sorted(float(v) for v, n in form.items() for _ in range(max(int(n), 0)))
        if len(pool) <= k or math.comb(len(pool), k) < _SELECTION_MIN_CHOICES:
            continue
        for label, part, edge in (("largest", pool[-k:], (pool[-k - 1], pool[-k])),
                                  ("smallest", pool[:k], (pool[k - 1], pool[k]))):
            if _missing_exact(numbers, Counter(_exact_key(v) for v in part)):
                continue
            if any(min(edge) <= t <= max(edge) for t in thresholds):
                continue
            return label
    return None


def given_values_not_run(protocol: dict[str, Any] | None, per_cell: dict[str, dict[str, Counter]],
                         result_json: Any) -> list[str]:
    """The values of each mean over a subset of the trials (a metric with ``given``) that FI's trials never produced in
    the settings they are reported for, one sentence each. Each list under a stratum key (``load=1.5``) is held to the
    trials of exactly those settings; one that names no stratum, and one with the stratum in its name
    (``<metric>_load_1_5_values``), to every setting. A value is a trial's own value of one quantity, or that value divided
    by the trial's own size setting (:data:`core.run_manifest.DERIVED`), compared exactly; where the trials return the proportion as 0/1, each stratum's count is held to FI's own count."""
    from core import run_manifest as _rm

    if not isinstance(protocol, dict) or not per_cell or result_json is None:
        return []
    grid = _search.study_grid(protocol)
    means = [str(m["id"]) for m in protocol.get("metrics") or []
             if isinstance(m, dict) and m.get("kind") == "mean" and m.get("given") and m.get("id")]
    names = sorted({n for by_name in per_cell.values() for n in by_name})
    all_cells = sorted(per_cell)
    keyed = _named_settings.BySetting()  # the key FI's record gives each setting
    for key in per_cell:
        canon, _why = _rm._canonicalize_cell(key, grid)
        if canon is not None:
            keyed[canon] = key
    settings = _rm._settings_of(grid)
    in_all: dict[str, list[list[float]]] = {}
    out: list[str] = []

    def check(metric: str, where: str, values: list[Any], cells: list[str]) -> None:
        numbers = [x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if not numbers:
            return
        for name in names:
            if cells is all_cells:  # read once: every list that names no setting is held to all of them
                if name not in in_all:
                    in_all[name] = [_sorted_values(form) for form in _derived_counts(per_cell, all_cells, name, grid)]
                forms = in_all[name]
            else:
                forms = [_sorted_values(form) for form in _derived_counts(per_cell, cells, name, grid)]
            if any(not _missing_in(numbers, pool) for pool in forms):
                return
        out.append(_rm.fabricated(
            f"the analysis reports `{where}` for `{metric}`, a mean over a subset of the trials, with values FI's trials "
            f"never produced in {'those settings' if len(cells) < len(all_cells) else 'the run'}: "
            + _rm.DERIVED
        ))

    given_of = {str(m["id"]): str(m["given"]) for m in protocol.get("metrics") or []
                if isinstance(m, dict) and m.get("kind") == "mean" and m.get("given") and m.get("id")}

    def members(proportion: str, cells: list[str]) -> float | None:
        """How many trials of ``cells`` are in the proportion's subset, when the trials returned it as 0/1; ``None``
        when FI cannot tell (the analysis decides membership itself, from a threshold)."""
        total = 0.0
        seen = False
        for key in cells:
            counts = (per_cell.get(key) or {}).get(proportion)
            if not counts:
                continue
            for value, n in counts.items():
                if float(value) not in (0.0, 1.0):
                    return None
                total += float(value) * n
                seen = True
        return total if seen else None

    cutoffs = [float(v) for v in (protocol.get("thresholds") or {}).values()
               if isinstance(v, (int, float)) and not isinstance(v, bool)] if isinstance(protocol.get("thresholds"), dict) else []
    ok_trials = {key: max((sum(c.values()) for c in by_name.values()), default=0) for key, by_name in per_cell.items()}
    everything = sum(ok_trials.values())
    for metric in means:
        # The strata the mean is reported for: when FI cannot count their subset itself and they hold under half
        # the run's trials, a selection of the trials cannot be told from the whole (see run_manifest.PARTIAL).
        given = given_of.get(metric, "")
        covered: set[str] = set()
        unverifiable = False
        for under, _mapping in _rm._mappings_with(result_json, f"{metric}_values"):
            cells, _why = _rm._stratum_cells(under, grid, settings) if under is not None else (None, None)
            if cells is None:
                continue
            own = cells.among(keyed)
            covered.update(own)
            if members(given, own) is None:
                unverifiable = True
        reported = sum(ok_trials.get(k, 0) for k in covered)
        if covered and unverifiable and everything and reported < 0.5 * everything:
            out.append(
                f"`{metric}` is reported for settings holding {reported:g} of the run's {everything:g} trials, and FI "
                f"cannot count its subset (`{given}`) itself, so a selection of the trials cannot be told from all of "
                "them. " + _rm.PARTIAL.format(given=given)
            )
        stem = re.compile(rf"^{re.escape(metric)}_.+_values$")

        def walk(node: Any, under: Any, path: str) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    here = f"{path}.{k}" if path else str(k)
                    if k == f"{metric}_values" and isinstance(v, list):
                        cells, _why = _rm._stratum_cells(under, grid, settings) if under is not None else (None, None)
                        own = cells.among(keyed) if cells else all_cells
                        check(metric, here, v, own or all_cells)
                        given = given_of.get(metric, "")
                        count = node.get(f"{given}_count")
                        exact = members(given, own or all_cells) if cells else None
                        side = (_extreme_selection(v, per_cell, own or all_cells, metric, grid, cutoffs)
                                if cells and exact is None else None)
                        n_given = sum(1 for x in v if isinstance(x, (int, float)) and not isinstance(x, bool)
                                      and math.isfinite(float(x)))
                        if side:
                            out.append(
                                f"at `{path or 'the top level'}`, your {n_given} values of `{metric}` are exactly the "
                                f"{n_given} {side} values of the trials of those settings. That is what the trials beyond "
                                f"a cut-off look like, and also what the best {n_given} picked by hand look like, and FI "
                                f"can tell them apart only if each trial records whether it is in the subset: have "
                                f"run_trial return `{given}` as 1 or 0 for each trial. A cut-off the protocol fixes "
                                "(`thresholds`) that falls between them and the other trials is accepted as it is."
                            )
                        if exact is not None and isinstance(count, (int, float)) and not isinstance(count, bool) \
                                and float(count) != exact:
                            out.append(_rm.fabricated(
                                f"at `{path or 'the top level'}`, `{given}_count` says {count:g}, but FI's trials of "
                                f"those settings returned `{given}` = 1 for {exact:g} of them: the mean averages "
                                "every trial in the subset, not a selection"
                            ))
                    elif isinstance(k, str) and stem.match(k) and isinstance(v, list):
                        check(metric, here, v, all_cells)
                    else:
                        walk(v, k, here)
            elif isinstance(node, list):
                for v in node[:200]:
                    walk(v, under, path)

        walk(result_json, None, "")
    return out


def _half_step(x: Any) -> float:
    """Half the last printed place of ``x``: what rounding to it could have moved a value by. ``1.2346`` -> 0.00005,
    ``0.0`` -> 0.05, ``1e-05`` -> 0.000005, an int -> 0.5."""
    if isinstance(x, int) and not isinstance(x, bool):
        return 0.5
    text = repr(float(x))
    mantissa, _, exponent = text.partition("e")
    places = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10 ** (-(places - int(exponent or 0)))


#: A value read through float32 (``np.float32(v).tolist()``) moves by at most this much of itself: it is still the
#: trial's value. A 0 read that way matches a recorded value below float32's smallest normal number.
_FLOAT32 = 2.0 ** -24
_FLOAT32_TINY = 1.1754943508222875e-38


def _not_among(values: list[Any], recorded: Counter) -> list[float]:
    """The numbers of ``values`` that are not trial values, each trial's value used once. A number printed to fewer
    places than the trial returned (``1.2346`` for ``1.23456789``, ``0.0`` for ``1e-05``, ``3`` for ``2.8``) is that
    value: it matches a recorded value within half its last printed place. The most precise numbers are matched first,
    each to the nearest value left, so a coarse one cannot take the value a precise one needed. A value within a relative
    :data:`_FLOAT32` of a recorded one is that value read through float32."""
    import bisect

    base, floats, keys = _prepared(recorded)
    used: dict[str, int] = {}  # how often each recorded value was matched: the record itself is not copied for every list
    pending: list[Any] = []
    for x in values:
        key = _value_key(x)
        if key is None:
            continue
        if base.get(key, 0) > used.get(key, 0):
            used[key] = used.get(key, 0) + 1
        else:
            pending.append(x)
    if not pending:
        return []
    extra = []
    past: dict[int, dict[int, int]] = {-1: {}, 1: {}}

    def used_up(j: int) -> bool:
        return base[keys[j]] <= used.get(keys[j], 0)

    for x in sorted(pending, key=_half_step):
        value, half = float(x), _half_step(x)
        if not math.isfinite(value):
            extra.append(value)
            continue
        # The nearest value left on each side: the recorded values in order, those used up passed over. When it is too far,
        # every one past it is too (the distance grows faster than the float32 margin).
        i = bisect.bisect_left(floats, value)
        best: tuple[float, int] | None = None
        for step, start in ((-1, i - 1), (1, i)):
            j = _first_left(start, step, len(floats), used_up, past[step])
            if 0 <= j < len(floats) and _near(floats[j], value, half) and (best is None or abs(floats[j] - value) < best[0]):
                best = (abs(floats[j] - value), j)
        if best is not None:
            used[keys[best[1]]] = used.get(keys[best[1]], 0) + 1  # the nearest value left: the same choice as a search of every value
        else:
            extra.append(value)
    return extra


def _prepared(recorded: Counter) -> tuple[dict[str, int], list[float], list[str]]:
    """``recorded`` read once for :func:`_not_among`: its counts by value key, and its finite values in order with their
    keys. Kept on the Counter while it is unchanged: one check matches many lists against the same record (each list
    against each recorded name), and reading a record of 25,000 values again for every list was nearly all of its time."""
    kept = getattr(recorded, "_fi_prepared", None)
    if kept is not None and (isinstance(recorded, _Whole) or dict.__eq__(kept[0], recorded)):
        return kept[1]
    base: dict[str, int] = {}
    for k, n in recorded.items():
        key = k if isinstance(k, str) else _value_key(k)
        if key is not None:
            base[key] = base.get(key, 0) + n
    finite = sorted((f, key) for key in base if base[key] > 0 and math.isfinite(f := _as_float(key)))
    prepared = (base, [f for f, _key in finite], [key for _f, key in finite])
    try:
        recorded._fi_prepared = (None if isinstance(recorded, _Whole) else dict(recorded), prepared)  # type: ignore[attr-defined]
    except AttributeError:  # a plain dict, not a Counter: read each time
        pass
    return prepared


def _near(recorded: float, value: float, half: float) -> bool:
    """Whether ``value``, printed to within ``half`` of its last place, is the ``recorded`` value (:func:`_not_among`)."""
    return abs(recorded - value) <= max(half * (1 + 1e-9), _FLOAT32 * max(abs(recorded), abs(value)),
                                        _FLOAT32_TINY if value == 0 else 0.0)


def drawn_from(values: list[Any], recorded: Counter) -> bool:
    """Whether every number of ``values`` is one of the recorded values, matched as :func:`_not_among` matches one but
    with the copies not counted: a list drawn from the trials (a bootstrap resample, a subset given twice), not the
    trials themselves. Such a list is derived from FI's record: it is not numbers no trial produced, and it never counts
    as the trials (``core.run_manifest._attribute``)."""
    import bisect

    base, pool, _keys = _prepared(recorded)
    for x in values:
        key = _value_key(x)
        if key is None or base.get(key, 0) > 0:
            continue
        value = float(x)
        if not math.isfinite(value):
            return False
        i = bisect.bisect_left(pool, value)
        if not any(_near(pool[j], value, _half_step(x)) for j in (i - 1, i) if 0 <= j < len(pool)):
            return False
    return True


def _as_float(key: Any) -> float:
    try:
        return float(key)
    except (TypeError, ValueError):
        return math.nan


def held_as(name: str, values: list[Any], recorded: dict[str, Counter], keys: list[Any] | tuple[Any, ...] = ()) -> str:
    """The name of FI's record a ``<name>_values`` list is held to over all settings: ``name`` when every value is one of
    its trials'; else a recorded name a key on the list's path gives (``x1_power/power_values``) when every value is one of
    that name's; else the one other recorded name whose trials hold every value (a list printed under a name of its own);
    else ``name``. A list held to another name is judged setting by setting in :mod:`core.run_manifest`
    (``_attribute``), which says it in run.log or calls it fabricated."""
    if name not in recorded or not _not_among(values, recorded[name]):
        return name
    named = [k for k in keys if isinstance(k, str) and k != name and k in recorded]
    if named and not _not_among(values, recorded[named[-1]]):
        return named[-1]
    others = [o for o in recorded if o != name and not _not_among(values, recorded[o])]
    return others[0] if len(others) == 1 else name


def mean_beside(mapping: dict[str, Any], name: str, values: list[Any]) -> str | None:
    """A sentence when a number printed beside ``<name>_values`` as what they give (``<name>``, ``<name>_mean`` or
    ``<name>: {"mean": ...}``) is neither the mean of that list's finite values nor their standard deviation (a metric
    may be the spread of the per-trial values, as ``SD(Ea_hat)/Ea_true`` beside each trial's ``Ea_hat/Ea_true``); ``None``
    when it is one of them, within what rounding the printed numbers could have moved it (the number's last printed place,
    each value's, and float32), or when there is none."""
    import statistics

    finite = [float(x) for x in values if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
    if not finite:
        return None
    mean = math.fsum(finite) / len(finite)
    spreads = [statistics.pstdev(finite)] + ([statistics.stdev(finite)] if len(finite) > 1 else [])
    slack = max(_half_step(x) for x in finite) + 2 ** -24 * max(abs(x) for x in finite)
    given = []
    for key in (name, f"{name}_mean"):
        v = mapping.get(key)
        if isinstance(v, dict):
            v = v.get("mean")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            given.append((key, v))
    for key, v in given:
        tol = (_half_step(v) + slack) * (1 + 1e-9) + 1e-9 * max(1.0, abs(mean))
        if all(abs(v - s) > tol for s in [mean, *spreads]):
            return (f"`{key}` is printed as {v:g} beside `{name}_values`, whose {len(finite)} value(s) have a mean of "
                    f"{mean:.6g} (and a standard deviation of {spreads[-1]:.6g})")
    return None


def reported_values_not_run(recorded: dict[str, Counter], result_json: Any) -> list[str]:
    """Each ``<name>_values`` list the analysis printed, for a ``<name>`` FI's trials returned, that holds values those
    trials never produced: one sentence each. A list that holds more copies of some trials' values than the trials gave,
    every value one of theirs (:func:`drawn_from`: a bootstrap resample), is derived from them, not made up; it never
    counts as the trials (``core.run_manifest``), so one standing in for them leaves them short.

    The run-manifest check counts a metric's values against the trials; a script could still print that many numbers
    of its own. Under the trial contract FI holds every trial's value, so a list the analysis says it computed from is
    checked value by value. A list named for something the analysis derived itself (no trial returned that name) is not
    FI's to check here; a mean over a subset of the trials is checked by :func:`given_values_not_run`."""
    from core import run_manifest as _rm

    out: list[str] = []

    def walk(node: Any, path: str, keys: tuple[Any, ...] = ()) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                here = f"{path}.{k}" if path else str(k)
                if isinstance(k, str) and k.endswith("_values") and isinstance(v, list) and k[:-7] in recorded:
                    # the mean printed beside a list is that list's mean (a made-up mean beside honest values is not)
                    off = mean_beside(node, k[:-7], v)
                    if off:
                        out.append(_rm.fabricated(
                            f"the analysis reports at `{path or 'the top level'}` a mean FI's trials do not give: {off}; "
                            "a number printed beside its values must be computed from them"))
                    # a list of another recorded name's values (by its path, or the only one that holds them all) is
                    # judged setting by setting in core/run_manifest.py
                    if held_as(k[:-7], v, recorded, keys) != k[:-7]:
                        continue
                    extra = _not_among(v, recorded[k[:-7]])
                    if extra and not drawn_from(v, recorded[k[:-7]]):
                        out.append(_rm.fabricated(
                            f"the analysis reports `{here}` with {len(extra)} value(s) FI's trials of `{k[:-7]}` never "
                            f"produced (e.g. {extra[0]:g}): experiment.py must print the values FI_TRIALS holds, as they "
                            f"are; a list of something derived from them needs a name of its own"
                        ))
                else:
                    walk(v, here, keys + (k,))
        elif isinstance(node, list):
            for i, v in enumerate(node[:200]):
                walk(v, f"{path}[{i}]", keys)

    walk(result_json, "")
    return out
