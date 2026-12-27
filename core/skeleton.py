"""The frame of ``simulate.py``, written by FI from the study contract; the model writes only ``trial(cell, ctx)``.

Today the model writes the whole simulation program and FI then reads its text to guess whether the program did what the plan
said. With the frame, FI writes what the plan already decides: the entry points the trial harness calls (``run_trial`` for a
study with randomness, ``run_cell`` for one without), the seed (the model gets ``ctx.rng``), the thresholds, and the list of
results the plan declares. The model fills one named function, ``trial``, through the same path that fills the functions of
its package one at a time (:func:`core.function_steps.replace_function`). A result is checked against the declared list when
the trial assigns it (``fi_frame.TrialResult``), at run time, so a result under another name is seen at the first trial and an
empty slot in FI's small run, not after the study.

The frame fits every form of study: a sweep, sub-studies (a cell holds every setting, the ones a part does not vary at the value
it holds), values compared inside each run (``cell[factor]`` is the list of levels; ``out.each``), a search for the best design
(``ctx.kind``; the objective and the constrained quantities are the results), checks against a known answer (``oracle()`` beside
``trial`` for a check with no case), a trial answered for all its seeds at once (``trial_batch``), a cluster job and a standalone
``run.py``. A quest keeps the frame it was written with (:func:`frame_for`); a changed plan writes it again.

What the frame is NOT: it does not shorten the model's science or check that it is right (about 15 percent of the lines of
recorded simulation and analysis scripts are frame), and the analysis script is the model's still.

Older plans (``form: older``) get the same frame with a soft result check: a name outside the plan's list, or a declared result
no trial set, is recorded and said, never a failed trial. The stdlib-only runtime text (:data:`RUNTIME`) is written to
``code/fi_frame.py`` beside ``simulate.py``. Nothing here knows a field of science."""

from __future__ import annotations

import ast
import importlib
import itertools
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

from . import frame_figure as _frame_figure
from . import frame_table as _frame_table
from . import function_steps as _steps
from . import metric_spec as _metric_spec
from . import oracle_check as _oracle_check
from . import oracle_forms as _oracle_forms
from . import trial_checks as _trial_checks

#: Written into the frame; a quest keeps the frame it was written with (a resume reads the files, never writes them again).
VERSION = 5
RUNTIME_FILE = "fi_frame.py"
TOP_BEGIN = f"# >>> FI frame, version {VERSION}: written by FI from the plan; a repair does not change it"
TOP_END = "# <<< FI frame"
BOTTOM_BEGIN = f"# >>> FI frame, version {VERSION}: the functions FI's trial harness calls"
BOTTOM_END = "# <<< FI frame"
#: The same markers whatever version wrote them: a quest resumed with a newer FI still has the frame it was written with.
_BEGINS = (re.compile(r"# >>> FI frame, version (\d+): written by FI from the plan; a repair does not change it"),
           re.compile(r"# >>> FI frame, version (\d+): the functions FI's trial harness calls"))
SLOT = "trial"
#: Ends the one line :func:`refuse` puts into a file whose frame was changed; a repair result that still holds it is refused.
RAISE_MARK = "# FI: the frame was changed"
#: The first words of :data:`RUNTIME`; a file called fi_frame.py is FI's only when it starts so.
RUNTIME_HEAD = '"""FI\'s frame of simulate.py'
SLOT_SIGNATURE = "def trial(cell, ctx)"
#: The record-reading half of the analysis frame (``Table`` in :data:`RUNTIME` imports it): the text of ``core/frame_table.py``,
#: written to ``code/fi_table.py`` beside the runtime. Standard library only, so it needs nothing of FI's on the path.
TABLE_FILE = "fi_table.py"
TABLE_SOURCE = Path(_frame_table.__file__).read_text(encoding="utf-8")
#: The drawing calls of a figure (``Figure`` in :data:`RUNTIME` mixes them in): the text of ``core/frame_figure.py``, written to
#: ``code/fi_figure_calls.py`` beside the runtime. Standard library only, like the table reader.
FIGURE_CALLS_FILE = "fi_figure_calls.py"
FRAME_FIGURE_SOURCE = Path(_frame_figure.__file__).read_text(encoding="utf-8")

#: The runtime the frame imports. Standard library only (the study's own interpreter may have nothing else).
RUNTIME = '''"""FI's frame of simulate.py: the trial's context and its result record. Written by FI, never edited."""

import json
import os
import random
import sys

FRAME_RUNTIME_VERSION = @VERSION@


def _generator(seed):
    try:
        import numpy

        return numpy.random.default_rng(seed)
    except ImportError:
        return random.Random(seed)


def _note_draws(drew):
    """Say, in the row FI's harness is about to write for the trial it is running, whether the trial drew random numbers
    (``drew``): FI measures it here, where the generator is handed out, instead of reading it from the code. Does nothing
    outside FI's harness. The harness is found by its ``main()``, as :func:`_harness_trials` does."""
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == "main":
            row = frame.f_locals.get("row")
            if isinstance(row, dict) and "trial" in row and "nonce" in row:
                row["drew"] = bool(drew) or bool(row.get("drew"))
                return
        frame = frame.f_back


class Ctx:
    """What a trial is given besides its settings. ``rng``: a random generator seeded by FI for this trial (numpy's when it is
    installed, else ``random.Random``); ``seed``: the same seed as a plain integer for a library that wants one; ``trial``:
    the trial's number; ``kind``: ``"scan"``, ``"search"`` or ``"check"`` (what FI is asking for); ``thresholds``: the plan's
    frozen thresholds. A batch (``trial_batch``) is given ``seeds`` and ``trials``, one of each for every trial of the
    setting, in the order its results are returned in; ``rngs()`` is one generator for each of those seeds and ``results()``
    one empty result record for each."""

    def __init__(self, seed=None, trial=0, seeds=None, trials=None):
        self._seed = seed
        self._drew = False
        _note_draws(False)
        self.trial = trial
        self.seeds = list(seeds) if seeds is not None else [seed]
        self.trials = list(trials) if trials is not None else [trial]
        self.kind = os.environ.get("FI_CELL_KIND") or "check"
        try:
            self.thresholds = dict(json.loads(os.environ.get("FI_THRESHOLDS") or "{}"))
        except (ValueError, TypeError):
            self.thresholds = {}
        self._rng = None

    @property
    def seed(self):
        self._drew = True
        _note_draws(True)
        return self._seed

    @property
    def rng(self):
        if self._rng is None:
            self._rng = _generator(self._seed)
        self._drew = True
        _note_draws(True)
        return self._rng

    def rngs(self):
        """One random generator for each seed of ``seeds``, in that order."""
        self._drew = True
        _note_draws(True)
        return [_generator(s) for s in self.seeds]

    def results(self):
        """One empty result record for each trial of ``trials``, in that order: a batch fills them and returns the list."""
        out = []
        for trial in self.trials:
            record = TrialResult()
            record._trial = trial
            out.append(record)
        return out


class UnknownResult(KeyError):
    """A result assigned under a name the plan does not declare."""


class TrialResult(dict):
    """What one trial returns: a ``dict`` filled by assignment (``out["name"] = value``). A name the plan declares is a
    result; so is a name FI itself reads from a trial (a known value's estimate, error and interval ends, what a check
    measures: :func:`core.skeleton.returnable_names`, the one list ``declare`` is given), which is a diagnostic. Any other
    name is kept as a diagnostic (FI lists such names from what the trials returned); ``strict`` plans refuse it at once,
    naming the names allowed.
    ``declare`` is called by the frame, once, before any trial."""

    declared = frozenset()
    strict = False

    @classmethod
    def declare(cls, names, strict=False):
        cls.declared = frozenset(names)
        cls.strict = bool(strict)

    def _check(self, name):
        if name in self.declared:
            return
        if self.strict:
            raise UnknownResult("`%s` is not a result the plan declares; the names a trial may return are: %s"
                                % (name, ", ".join(sorted(self.declared)) or "(none)"))

    def __setitem__(self, name, value):
        self._check(name)
        dict.__setitem__(self, name, value)

    def update(self, *args, **kwargs):
        for name, value in dict(*args, **kwargs).items():
            self[name] = value

    def each(self, name, values):
        """A result the trial gives for every value of what each run compares inside it: a mapping ``{level: number}`` or,
        with one factor compared, a list of numbers in the order of the levels (``cell[factor]``). FI reads it by the same
        rule whichever way it is written."""
        if isinstance(values, dict):
            self[name] = dict(values)
        else:
            self[name] = list(values.tolist() if hasattr(values, "tolist") else values)

    @classmethod
    def finish(cls, value):
        """The plain ``dict`` the harness reads. A model that returned a plain ``dict`` is checked the same way."""
        if isinstance(value, dict):
            for name in list(value):
                if name not in cls.declared:
                    cls._check(cls(), name)
            return dict(value)
        return value


class BatchError(Exception):
    """A batch function that did not give one result for each seed it was given, in order."""


_batches = {}


def _cell_text(cell):
    return json.dumps([[str(k), repr(v)] for k, v in sorted(dict.items(cell), key=lambda kv: str(kv[0]))])


def _harness_trials():
    """The ``[[trial, seed]]`` of the setting the harness (``.fi/trial_harness.py``) is running: read from its ``main()``, where
    its spec is. The harness has no line for this (its text, and every key made from it, is the same with or without the
    frame), so the frame looks at the spec it was given."""
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == "main":
            spec = frame.f_locals.get("spec")
            trials = spec.get("trials") if isinstance(spec, dict) else None
            if isinstance(trials, list) and "module" in spec and "entry" in spec:
                return [[t["trial"], t.get("seed")] for t in trials if isinstance(t, dict) and "trial" in t]
        frame = frame.f_back
    return None


def _trials_of(ctx):
    """``[(trial, seed)]`` of the setting this trial belongs to (the harness's spec, or a ``run.py`` that says them in a
    file named by FI_TRIAL_SEEDS_FILE), else this trial."""
    mine = (ctx.trial, ctx._seed)
    try:
        given = _harness_trials()
        if given is None:
            path = os.environ.get("FI_TRIAL_SEEDS_FILE")
            given = json.load(open(path, encoding="utf-8")) if path else []
        rows = [(int(t), s) for t, s in given]
    except (ValueError, TypeError, KeyError):
        rows = []
    return rows if mine in rows else [mine]


def _one_per_seed(label, out, ctx):
    if not isinstance(out, (list, tuple)) or len(out) != len(ctx.seeds):
        raise BatchError("`%s` must return a list with one result for each of the %d seed(s) in ctx.seeds, in that order; it "
                         "returned %s" % (label, len(ctx.seeds), ("%d result(s)" % len(out)) if isinstance(out, (list, tuple))
                                                          else type(out).__name__))
    for i, (record, trial) in enumerate(zip(out, ctx.trials)):
        if not isinstance(record, dict):
            raise BatchError("result %d of `%s` is a %s, not a result record" % (i, label, type(record).__name__))
        belongs = getattr(record, "_trial", None)
        if belongs is None and len(out) > 1:
            raise BatchError("result %d of `%s` is not one of ctx.results(): with more than one seed, FI can tell that the "
                             "results are in the order of ctx.seeds only from the records ctx.results() gives; fill those "
                             "and return them" % (i, label))
        if belongs is not None and belongs != trial:
            raise BatchError("result %d of `%s` is the record of trial %s but the seed at that place is trial %s's: keep the "
                             "results in the order of ctx.seeds" % (i, label, belongs, trial))
    return list(out)


def batch_of_trials(fn, cell, ctx):
    """What the entry point gives for one trial when the study writes ``trial_batch(cell, ctx)``: the batch runs once for the
    setting, with every seed of it, and each trial is given its own result."""
    plan = _trials_of(ctx)
    key = (_cell_text(cell), tuple(plan))
    if key not in _batches:
        _batches.clear()  # a process is one setting's
        batch_ctx = Ctx(seed=plan[0][1], trial=plan[0][0], seeds=[s for _t, s in plan], trials=[t for t, _s in plan])
        try:
            _batches[key] = (True, _one_per_seed("trial_batch", fn(cell, batch_ctx), batch_ctx), batch_ctx._drew)
        except Exception as e:  # noqa: BLE001 -- the same failure is every trial's of the setting
            _batches[key] = (False, e, batch_ctx._drew)
    ok, got, drew = _batches[key]
    _note_draws(drew)  # the batch ran once for the setting: each of its trials is told whether it drew
    if not ok:
        raise got
    return got[plan.index((ctx.trial, ctx._seed))]


def batch_of_cells(fn, cell, ctx):
    """What the entry point gives for one trial when the study writes ``cells_batch(cells, ctx)``: FI runs one setting in a
    process of its own, so the batch it is given is that setting alone."""
    out = fn([cell], ctx)
    if not isinstance(out, (list, tuple)) or len(out) != 1:
        raise BatchError("`cells_batch` must return a list with one result for each cell it is given (1); it returned %s"
                         % (("%d result(s)" % len(out)) if isinstance(out, (list, tuple)) else type(out).__name__))
    return out[0]


# ---- the analysis: the record of the trials, read-only (version 3) ----------------------------------------------------------
class NotYet(Exception):
    """A body FI wrote as a stub: the study has not written it yet."""


class Missing:
    """What a body returns for "this does not exist here" (``Table.missing(why)``): the reason goes with it."""

    def __init__(self, why):
        self.why = str(why)

    def __repr__(self):
        return "Missing(%r)" % self.why


try:
    from fi_figure_calls import FigureCalls  # core/frame_figure.py, written beside this file (version 5)
except ImportError as _err:
    if getattr(_err, "name", None) != "fi_figure_calls":
        raise  # the file is there and failed on an import of its own: say so, never hide it

    class FigureCalls:
        """``fi_figure_calls.py`` is not beside this file: the figure keeps its axes, and a drawing call says what is missing."""

        def __getattr__(self, name):
            if name.startswith("_"):
                raise AttributeError(name)
            raise RuntimeError("FI's fi_figure_calls.py is missing from the code folder, so `fig.%s` does not exist; this is a "
                               "fault of FI's files, not of the figure function" % name)


class Figure(FigureCalls):
    """What a ``figure_<id>`` body is given: ``axes`` (one per panel of the declared figure), and what the plan says it draws,
    ``x``, ``series`` and ``shows``. Version 5 adds the drawing calls (``fig.line``, ``fig.points``, ``fig.bars``, ``fig.band``,
    ``fig.ref``, ``fig.note``, ``fig.image``; ``fig.raw`` for the real axes) and what they check against: the
    ``table``, the plan's ``settings``, ``series_ids``, ``references`` and ``labels``. FI creates it, saves it as ``file`` and
    closes it."""

    def __init__(self, axes, x=None, series=None, shows=None, file=None, table=None, settings=None, series_ids=None,
                 references=None, labels=None, fallback=False, derived_ids=None, reference_kinds=None):
        self.axes = list(axes)
        self.reference_kinds = dict(reference_kinds or {})  # the plan's kind of each reference: names FI's line for it
        self.x = x
        self.series = series
        self.shows = shows
        self.file = file
        self.table = table
        self.settings = list(settings or [])
        self.series_ids = list(series_ids or [])
        self.references = dict(references or {})
        self.labels = dict(labels or {})
        self.fallback = bool(fallback)
        self.derived_ids = list(derived_ids or [])


def _noting(method):
    """Keep the last exception a read of a result raised (the first argument is the result's id), then raise it again."""
    def wrapper(self, name, *args, **kwargs):
        try:
            return method(self, name, *args, **kwargs)
        except Exception as err:
            if isinstance(name, str):
                self.last_error.pop(name, None)  # the dict keeps the order of the raises: the last item is the latest
                self.last_error[name] = "%s: %s" % (type(err).__name__, err)
            raise
    wrapper.__name__, wrapper.__doc__ = method.__name__, method.__doc__
    return wrapper


def _asking(check):
    """Keep every name a read asks the table for (``asked``), in order, also a name the read then refuses: FI's record of what
    one call of a function asked for (the frame clears it before each call)."""
    def wrapper(self, name):
        self.asked.append(name)
        return check(self, name)
    wrapper.__name__, wrapper.__doc__ = check.__name__, check.__doc__
    return wrapper


class _Reading(dict):
    """One setting of the record (``{axis: value}``) that notes which axes a function reads from it: FI's record of the axes a
    result is worked out along (``Table.axes``: a value taken from a setting, or the axis ``across`` names; filtering settings by ``at`` takes none). A read of the whole mapping (a loop, ``items()``, a copy) cannot be followed
    and is noted as such (``Table.axes_all``), and then no axis is held against the function."""

    def __init__(self, table, cell):
        super().__init__(cell)
        self._table = table

    def __getitem__(self, name):
        self._table.axes.append(name)
        return super().__getitem__(name)

    def get(self, name, *default):
        self._table.axes.append(name)
        return super().get(name, *default)

    def _whole(self):
        self._table.axes_all = True

    def __iter__(self):
        self._whole()
        return super().__iter__()

    def keys(self):
        self._whole()
        return super().keys()

    def items(self):
        self._whole()
        return super().items()

    def values(self):
        self._whole()
        return super().values()

    def copy(self):
        self._whole()
        return dict.copy(self)

    def __reduce__(self):
        return (dict, (dict.copy(self),))  # a copy or a pickle is the plain mapping, never the table it notes into


class Table:
    """FI's own record of the trials (``raw/trials.json``), read-only, held to the results the plan declares. Reading an id the
    plan does not declare raises ``UnknownResult`` naming the declared ones; ``served`` lists the ids that were read. A setting
    is named by ``keys()`` (FI's names, ``a=1,b=2``). The numbers come from ``fi_table`` (``core/frame_table.py``, carried
    beside this file)."""

    def __init__(self, cells, declared, references=None, parts=None, known=None, kinds=None, inputs=None, own=None):
        # ``inputs``: other values the trials returned, which a function may read as an input of what it works out; they are
        # never a result of the study (``declared`` stays the results alone: what a figure draws as a result, what FI serves).
        # ``own``: quantities the plan works out afterwards that the trials also returned under the same name. A function may
        # read the trials' values; once FI holds its own value of the quantity (``set_derived``), ``mean`` gives FI's value and
        # every other read of the trials' values of it is refused, and a figure that draws one draws a result of the study.
        self.inputs = [str(n) for n in (inputs or ()) if n not in set(declared)]
        self.own = [str(n) for n in (own or ()) if n not in set(declared) and str(n) not in self.inputs]
        self._kinds = dict(kinds or {})  # id -> "proportion" or "mean": a result gets a binomial interval when the plan says proportion or it is in ``_yes_no``
        self._known = dict(known or {})  # id -> {"interval": [low id, high id], "truth": number or "axis": name, "when": where it holds}: a result with a known true value
        self.gave_values = set()  # the ids a read returned data for (at least one finite value), since the last ``reset_reads``
        self.last_error = {}  # id -> "Type: message" of the last exception a read of that id raised, even if the caller caught it
        self.unheld = []  # FI's sentences of what its record holds where a read asked for a value it does not hold (``_not_held``)
        self.unheld_at = {}  # the same sentences by the setting each is about
        self._cells = [c for c in cells if isinstance(c, dict) and isinstance(c.get("metrics"), dict)]
        import fi_table

        self._yes_no = fi_table.yes_no_results(self._cells) - set(self._kinds)  # a yes/no outcome of each trial by the whole record, where the plan gives no kind
        self.declared = list(declared)
        self._references = dict(references or {})
        self._parts = dict(parts or {})
        self._derived = {}  # id -> {setting key: value}: the quantities FI derives for each setting (``set_derived``)
        self.served = []
        self.asked = []  # every name a read asked for since the frame last cleared it, refused or not (``_asking``)
        self.looked = []  # each read of the record's shape (its settings, parts, compared factors) since the frame last cleared it
        self.axes = []  # each setting (axis) a read took the value of (``setting(key)[axis]``, ``across(axis)``), since the frame last cleared it
        self.axes_all = False  # a function took a whole setting (a loop over it, a copy): which axes it uses cannot be told
        self._settings = {}
        self._by_setting = {}
        for c in self._cells:
            if c.get("level"):
                level = c["level"]
                base = {a: v for a, v in (c.get("cell") or {}).items() if a not in level}
                import fi_table

                self._by_setting.setdefault(fi_table.cell_key(base), []).append(c)
            else:
                self._settings.setdefault(self._key_of(c), c)

    @classmethod
    def read(cls, path, declared, references=None, parts=None):
        """The table of the record file at ``path``."""
        import fi_table

        return cls(fi_table.load(path), declared, references, parts)

    @classmethod
    def from_run(cls, quest_root, declared, references=None, parts=None):
        """The table of the record this run names (``FI_TRIALS``, else ``raw/trials.json``) in the quest folder."""
        import fi_table

        return cls(fi_table.load(fi_table.record_path(quest_root)), declared, references, parts)

    @staticmethod
    def _key_of(cell):
        import fi_table

        return str(cell.get("key") or fi_table.cell_key(cell.get("cell") or {}))

    def set_derived(self, records):
        """Serve the quantities FI derived for each setting (FI's record of the analysis, ``derived.json``'s ``derived``) through
        ``mean(id, key)``, as a declared result's mean is served. A quantity worked out once for the whole study, or not worked
        out, is not served. A declared result a trial returned is never replaced; one no trial returned (a result the plan works
        out afterwards from the trials) has FI's record as its only value, so it is served from there too."""
        returned = {str(n) for c in self._cells for n in c["metrics"]}
        self._derived = {}
        for ident, record in (records or {}).items():
            if (isinstance(record, dict) and record.get("status") == "ok" and isinstance(record.get("by_setting"), dict)
                    and (ident not in self.declared or str(ident) not in returned)):
                self._derived[str(ident)] = dict(record["by_setting"])

    def reset_reads(self):
        """Forget what the reads gave and raised so far (FI does this before it calls each figure body)."""
        self.gave_values.clear()
        self.last_error.clear()
        self.unheld.clear()
        self.unheld_at.clear()

    def _gave(self, name, got):
        if got and name not in self.inputs:  # an input is not a result a figure drew: a figure of inputs alone drew none
            self.gave_values.add(name)
        return got

    @_asking
    def _check(self, name):
        if name not in self.declared and name not in self.inputs and name not in self.own:
            returned = sorted(set(self.inputs) | set(self.own))
            other = (" or a value a trial returned (those are: %s)" % ", ".join(returned)) if returned else ""
            raise UnknownResult("`%s` is not a result the plan declares%s; the declared results are: %s"
                                % (name, other, ", ".join(sorted(self.declared)) or "(none)"))
        if name in self.own and name in self._derived:
            # FI holds its own value of it now: the trials' values under the same name are not read beside FI's (``mean``
            # serves FI's value without coming here)
            raise UnknownResult("`%s` is a quantity FI works out once for each setting; read its value with `table.mean(%r, key)`"
                                % (name, name))
        if name not in self.served:
            self.served.append(name)

    @staticmethod
    def _one_key(key):
        if isinstance(key, (list, tuple)):
            raise TypeError("`%s` is a list of settings, not one setting: `table.at(...)` gives every key that holds those values; "
                            "take one of them (for example `table.at(...)[0]`) or loop over them" % (list(key),))

    def _cell(self, key):
        self.looked.append("setting")
        self._one_key(key)
        if key not in self._settings:
            raise KeyError("`%s` is not a setting of the study; the settings are: %s" % (key, ", ".join(self.keys())))
        return self._settings[key]

    def keys(self):
        """The settings of the study, FI's names, in the record's order."""
        self.looked.append("keys")
        return [k for k, c in self._settings.items() if c["metrics"] or c.get("planned")]

    def setting(self, key):
        """The setting named ``key``: ``{axis: value}``."""
        return _Reading(self, self._cell(key).get("cell") or {})

    def per_level(self, name, key):
        """The values (or combinations) the runs of setting ``key`` compared inside them that ``name`` is recorded under, as
        ``level_means`` names them; ``[]`` for a result recorded once for the setting (or not at all)."""
        self.asked.append(name)
        self._cell(key)
        return [text for text, _c in self._level_cells(name, key)]

    def compared(self):
        """The names of the factors FI recorded as compared inside the runs (any setting), sorted; ``[]`` when none."""
        self.looked.append("compared")
        return sorted({a for cs in self._by_setting.values() for c in cs for a in (c.get("level") or {})})

    def _metric(self, name, key):
        got = self._cell(key)["metrics"].get(name)
        if got is None:
            texts = self.per_level(name, key)
            if texts:  # recorded for each compared value, none for the setting as a whole: an empty answer would say nothing happened
                factors = ", ".join("`%s`" % a for a in sorted({a for _t, c in self._level_cells(name, key) for a in c["level"]}))
                raise UnknownResult("`%s` is recorded for each value of %s (%s), not once for setting %s: read it with "
                                    "`table.level_rows(%r, key)` (the record key, the value and the trials' values of each) or "
                                    "`table.level_means(%r, key)`" % (name, factors, ", ".join(texts), key, name, name))
        return got

    @_noting
    def values(self, name, key):
        """Every finite value the trials of setting ``key`` gave for result ``name``, in the order the trials gave them."""
        import fi_table

        self._check(name)
        return self._gave(name, fi_table.values_of(self._metric(name, key)))

    @_noting
    def trials(self, name, key):
        """The trial number of each value ``values`` gives (``[]`` when the record does not say them)."""
        import fi_table

        self._check(name)
        return fi_table.trials_of(self._metric(name, key))  # trial numbers are not a result's values: not a read that gave data

    @_noting
    def paired(self, name_a, name_b, key):
        """``(xs, ys)``: the values of two results that the same trial of setting ``key`` gave, paired by the record's trial numbers
        (never by position); a trial with no finite value in either is left out of both. Empty where the record does not say its trial numbers."""
        import fi_table

        self._check(name_a)
        self._check(name_b)
        xs, ys = fi_table.paired(self._metric(name_a, key), self._metric(name_b, key))
        self._gave(name_a, xs)
        self._gave(name_b, ys)
        return xs, ys

    @_noting
    def correlation(self, name_a, name_b, key):
        """The Pearson correlation, across the trials of setting ``key``, of two results, paired by trial number (:meth:`paired`); ``None``
        for fewer than three pairs or when either has no spread."""
        import fi_table

        return fi_table.pearson(*self.paired(name_a, name_b, key))

    @_noting
    def sd(self, name, key):
        """The sample standard deviation across the trials of setting ``key`` of ``name``; ``None`` for fewer than two values."""
        s = self._summary(name, key)
        self._gave(name, s["n"])
        return s["sd"] if s["n"] >= 2 else None

    @_noting
    def quantile(self, name, key, q):
        """The ``q`` quantile (0 to 1) across the trials of setting ``key`` of ``name``; ``None`` where no trial gave a value."""
        import fi_table

        self._check(name)
        vals = fi_table.values_of(self._metric(name, key))
        self._gave(name, vals)
        return fi_table.quantile(vals, q)

    def _summary(self, name, key):
        import fi_table

        self._check(name)
        return fi_table.summary(fi_table.values_of(self._metric(name, key)), self._kinds.get(name) == "proportion" or name in self._yes_no)

    @_noting
    def n(self, name, key):
        """How many trials of setting ``key`` gave a finite value for ``name``."""
        return self._gave(name, self._summary(name, key)["n"])

    @_noting
    def mean(self, name, key):
        """The mean of those values; ``None`` when no trial gave one. For a quantity FI derives for each setting (``set_derived``):
        its value at setting ``key`` (``set_derived`` holds only what no trial's value may stand for)."""
        if isinstance(name, str) and name in self._derived:
            import fi_table

            self._cell(key)
            got = self._derived[name].get(key)
            got = float(got) if fi_table.finite(got) else None
            self._gave(name, got is not None)
            return got
        s = self._summary(name, key)
        self._gave(name, s["n"])
        return s["mean"] if s["n"] else None

    @_noting
    def interval(self, name, key):
        """``(lower, upper)`` of the 95% interval of the mean (Wilson for a share of the trials, else a t interval);
        ``(None, None)`` when the trials give none."""
        import fi_table

        s = self._summary(name, key)
        self._gave(name, s["n"])
        return fi_table.interval(s)[:2]

    @_noting
    def coverage(self, name, key, **level):
        """For a result the plan gives a true value and an interval (``known_value``): one 1.0 or 0.0 for each trial of setting
        ``key`` that ran, 1.0 where the interval the trial reported holds the true value (a trial with no interval counts 0.0).
        FI counts it from its own record; the mean is the coverage. When a run compares a factor inside it, give its value
        (``table.coverage("id", key, **{factor: value})`` with the compared factor's own name, as ``table.compared()`` lists it). ``[]``
        where the record holds no trials at that value, or no interval there; FI then keeps its sentence of what the record holds
        (``unheld``) and writes it as the reason of a result left without a value."""
        import fi_table

        self._check(name)
        spec = self._known.get(name)
        if not isinstance(spec, dict) or len(spec.get("interval") or ()) != 2:
            raise UnknownResult("`%s` is declared, but the plan gives it no true value and interval, so it has no coverage; the results "
                                "with one are: %s" % (name, ", ".join(sorted(self._known)) or "(none)"))
        self._one_key(key)
        cells = self._cells_at(name, key, level) if level else [self._cell(key)]
        out = []
        held = False
        for c in cells:
            held = held or any(n in (c.get("metrics") or {}) for n in spec["interval"])  # the interval is recorded here
            truth = spec.get("truth", (c.get("cell") or {}).get(spec.get("axis")))
            if not fi_table.finite(truth) or not fi_table.holds(spec.get("when"), c.get("cell")):
                continue
            got = fi_table.hits(c.get("metrics") or {}, spec["interval"], truth,
                                estimate=(c.get("metrics") or {}).get(spec.get("estimate")))  # None: this record does not hold the interval
            held = held or got is not None
            out += got or []
        if level and cells and not held:
            self._not_held(key, "the trials of setting %s at %s recorded no interval (%s) for `%s`, so FI has no coverage of it there; "
                                "they recorded: %s" % (key, ", ".join("%s=%s" % (a, fi_table._fmt(v)) for a, v in level.items()),
                                                       ", ".join(spec["interval"]), name,
                                                       ", ".join(sorted({m for c in cells for m in (c.get("metrics") or {})})) or "nothing"))
        return self._gave(name, out)

    def known(self):
        """The ids of the results the plan gives a true value and an interval (``known_value``): the ones ``coverage`` and ``bias`` serve."""
        self.looked.append("known")
        return sorted(n for n, spec in self._known.items() if n in self.declared and isinstance(spec, dict) and len(spec.get("interval") or ()) == 2)

    @_noting
    def bias(self, name, key, **level):
        """For a result the plan gives a true value (``known_value``): the mean of the finite values the trials of setting ``key`` gave,
        minus the true value, counted by FI from its own record (0 when the estimate is centred on it). When a run compares a factor
        inside it, give its value (``table.bias("id", key, **{factor: value})``, the factor's own name). A trial with no finite value is left out of the mean
        (``coverage`` counts it as a miss); ``bias_dropped`` says how many. ``None`` where no trial gave a finite value or the record
        holds no such trials; in the second case FI keeps its sentence of what the record holds (``unheld``, as ``coverage``)."""
        import fi_table

        self._check(name)
        spec = self._known.get(name)
        if not isinstance(spec, dict):
            raise UnknownResult("`%s` is declared, but the plan gives it no true value, so it has no bias; the results with one are: %s"
                                % (name, ", ".join(sorted(self._known)) or "(none)"))
        self._one_key(key)
        cells = self._cells_at(name, key, level) if level else [self._cell(key)]
        total, count = 0.0, 0
        for c in cells:
            truth = spec.get("truth", (c.get("cell") or {}).get(spec.get("axis")))
            if not fi_table.finite(truth) or not fi_table.holds(spec.get("when"), c.get("cell")):
                continue
            for v in fi_table.values_of((c.get("metrics") or {}).get(name)):
                total += v - truth
                count += 1
        if level and cells and not any(name in (c.get("metrics") or {}) for c in cells):
            self._not_held(key, "the trials of setting %s at %s recorded no value of `%s`, so FI has no bias of it there; they recorded: %s"
                                % (key, ", ".join("%s=%s" % (a, fi_table._fmt(v)) for a, v in level.items()), name,
                                   ", ".join(sorted({m for c in cells for m in (c.get("metrics") or {})})) or "nothing"))
        self._gave(name, count)
        return total / count if count else None

    def bias_dropped(self, name, key, **level):
        """How many trials of setting ``key`` have no finite value for ``name`` and so are left out of ``bias``."""
        import fi_table

        self._check(name)
        self._one_key(key)
        cells = self._cells_at(name, key, level) if level else [self._cell(key)]
        dropped = 0
        for c in cells:
            m = (c.get("metrics") or {}).get(name)
            raw = m.get("values") if isinstance(m, dict) else None
            if isinstance(raw, (list, tuple)):
                dropped += sum(1 for v in raw if not fi_table.finite(v))
        if level and cells and not any(name in (c.get("metrics") or {}) for c in cells):
            self._not_held(key, "the trials of setting %s at %s recorded no value of `%s`, so FI has no bias of it there; they "
                                "recorded: %s" % (key, ", ".join("%s=%s" % (a, fi_table._fmt(v)) for a, v in level.items()), name,
                                                  ", ".join(sorted({m for c in cells for m in (c.get("metrics") or {})})) or "nothing"))
        return dropped

    def failed(self, key):
        """How many planned trials of setting ``key`` did not end well, as the record says; ``None`` if it does not."""
        got = self._cell(key).get("failed")
        return got if isinstance(got, int) and not isinstance(got, bool) else None

    def at(self, **settings):
        """A LIST of the keys of the settings that hold every value given (``table.at(N=100)`` -> ``[key, ...]``), in the record's order; pass one key of it (``table.at(N=100)[0]``) to a read, never the list."""
        return [k for k in self.keys()
                if all(a in self._settings[k].get("cell", {}) and self._settings[k]["cell"][a] == v for a, v in settings.items())]

    def across(self, axis, **fixed):
        """``(value, key)`` for every setting that has ``axis`` and holds the values in ``fixed``, ordered by the value when
        they are all numbers, else in the record's order."""
        self.axes.append(axis)
        pairs = [(self._settings[k]["cell"][axis], k) for k in self.at(**fixed) if axis in self._settings[k].get("cell", {})]
        if pairs and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v, _k in pairs):
            pairs.sort(key=lambda p: p[0])
        return pairs

    @_noting
    def levels(self, name, factor, key, **fixed):
        """The mean of ``name`` for each value of ``factor`` that each run of setting ``key`` compared inside it:
        ``{value: mean or None}``, in the record's order. When a run compares more than one factor and ``name`` is given for
        every combination, say the values of the other factors (``table.levels("x", "a", key, b=2)``); without them there is
        no one number for a value of ``factor`` and this says so."""
        import fi_table

        self._check(name)
        base = dict(self._cell(key).get("cell") or {})
        wanted = set(fixed) | {factor}
        out, seen = {}, set()
        for c in self._cells:
            level = c.get("level")
            if not isinstance(level, dict) or factor not in level:
                continue
            if {a: v for a, v in (c.get("cell") or {}).items() if a not in level} != base:
                continue
            seen.add(tuple(sorted(level)))
            if set(level) != wanted or any(level[a] != v for a, v in fixed.items()):
                continue
            s = fi_table.summary(fi_table.values_of(c["metrics"].get(name)))
            out[level[factor]] = s["mean"] if s["n"] else None
            self._gave(name, s["n"])
        if not out and seen:
            have = sorted({a for axes in seen for a in axes} - {factor})
            if not have:
                raise ValueError("`%s` has no recorded value for each value of `%s` at %s with %s" % (name, factor, key, ", ".join(
                    "%s=%r" % kv for kv in sorted(fixed.items())) or "those settings"))
            raise ValueError("`%s` is not recorded for each value of `%s` alone at %s; the run also compares %s: give their values "
                             "(levels(%r, %r, %r, %s=...))" % (name, factor, key, ", ".join(have), name, factor, key, have[0]))
        return out

    @_noting
    def level_means(self, name, key):
        """The mean of ``name`` for every value (or combination of values) the runs of setting ``key`` compared inside them that
        FI holds a record for: ``{text: mean or None}``. The text is the value alone when the run compares one factor, else
        the combination written as a setting is (``mode=a,size=2``). Never raises for the shape of the record."""
        import fi_table

        self._check(name)
        self._one_key(key)
        out = {}
        for text, c in self._level_cells(name, key):
            s = fi_table.summary(fi_table.values_of(c["metrics"].get(name)))
            out[text] = s["mean"] if s["n"] else None
            self._gave(name, s["n"])
        return out

    def _level_cells(self, name, key):
        """``(text, cell)`` for each value (or combination) the runs of setting ``key`` compared inside them that holds ``name``;
        the text is the value alone when the run compares one factor, else the combination written as a setting is."""
        import fi_table

        out = []
        for c in self._by_setting.get(key, []):
            if name in c["metrics"]:
                level = c["level"]
                out.append((fi_table._fmt(next(iter(level.values()))) if len(level) == 1 else fi_table.cell_key(level), c))
        return out

    def _cells_at(self, name, key, level):
        """The cells of setting ``key`` the runs recorded at the compared value ``level`` (``{factor: value}``). When the record
        holds none, the answer is no cells, as before, and FI keeps its sentence of what the record holds instead (``unheld``): a
        result recorded once for the setting, the factors the runs did compare, the values of the factor they recorded. FI writes
        it as the reason of a result the study's function then gives no value for."""
        import fi_table

        cells = [c for c in self._by_setting.get(key, []) if c.get("level") == level]
        if cells:
            return cells
        asked = ", ".join("%s=%s" % (a, fi_table._fmt(v)) for a, v in level.items())
        held = self._by_setting.get(key, [])
        factors = sorted({a for c in held for a in (c.get("level") or {})})
        if not factors:
            pooled = (self._settings.get(key) or {}).get("metrics") or {}
            if name in pooled:
                return self._not_held(key, "`%s` is recorded once for setting %s, not for each value of %s: the runs of this setting recorded "
                                    "no value compared inside them, so FI's record holds no `%s` at %s (a read without `%s` is the "
                                    "setting's one recorded value, not the one at %s); a result the plan asks for at each value is "
                                    "missing until the trials return it for each value"
                                    % (name, key, ", ".join(level), name, asked, asked, asked))
            return self._not_held(key, "the runs of setting %s recorded no value compared inside them, and no `%s`; they recorded: %s"
                                % (key, name, ", ".join(sorted(pooled)) or "nothing"))
        missing = [a for a in level if a not in factors]
        if missing:
            return self._not_held(key, "the runs of setting %s did not compare %s inside them; the factors they compared are: %s"
                                % (key, ", ".join("`%s`" % a for a in missing), ", ".join("`%s`" % a for a in factors)))
        values = sorted({fi_table.cell_key(c.get("level") or {}) for c in held})
        wider = [c.get("level") for c in held if isinstance(c.get("level"), dict) and len(c["level"]) > len(level)
                 and all(a in c["level"] and c["level"][a] == v for a, v in level.items())]
        if wider:
            return self._not_held(key, "the runs of setting %s compare %s together: give a value of each (%s); the values they recorded "
                                "are: %s" % (key, ", ".join("`%s`" % a for a in factors), asked, ", ".join(values)))
        if fi_table.cell_key(level) in values:
            def kind(v):
                return "text" if isinstance(v, str) else "a number"
            given = next(c.get("level") for c in held if fi_table.cell_key(c.get("level") or {}) == fi_table.cell_key(level))
            return self._not_held(key, "the runs of setting %s recorded %s as %s, and it was given as %s: pass it as the record holds it (%s)"
                                % (key, asked, ", ".join(kind(v) for v in given.values()), ", ".join(kind(v) for v in level.values()),
                                   ", ".join("%s=%r" % (a, v) for a, v in given.items())))
        return self._not_held(key, "the runs of setting %s recorded no trials at %s; the values they recorded are: %s"
                            % (key, asked, ", ".join(values)))

    def _not_held(self, key, said):
        """Keep FI's sentence ``said`` of what its record holds at setting ``key`` where a read asked for what it does not
        (``unheld``, in order, once each; ``unheld_at``, by setting), and give the read's plain answer there: no trials."""
        if said not in self.unheld:
            self.unheld.append(said)
        at = self.unheld_at.setdefault(str(key), [])
        if said not in at:
            at.append(said)
        return []

    @_noting
    def level_rows(self, name, key):
        """``[(record key, text, values)]`` for each value (or combination) compared inside the runs of setting ``key``: the key
        FI's record holds that value's trials under (the setting's key with the value added), the text ``level_means`` names it
        by, and the finite values the trials gave for ``name`` there. Never raises for the shape of the record."""
        import fi_table

        self._check(name)
        self._one_key(key)
        out = [(self._key_of(c), text, fi_table.values_of(c["metrics"].get(name))) for text, c in self._level_cells(name, key)]
        self._gave(name, any(values for _k, _t, values in out))
        return out

    @_noting
    def undefined(self, name, key):
        """How many trials of setting ``key`` returned ``name`` with no value (a NaN or an infinity): FI's record says it."""
        import fi_table

        self._check(name)
        metric = self._metric(name, key)
        if not isinstance(metric, dict):
            return 0
        got = metric.get("non_finite")
        if isinstance(got, int) and not isinstance(got, bool):
            return max(got, 0)
        raw = metric.get("values")  # the record does not count them: count the values that are not numbers
        return sum(1 for v in raw if not fi_table.finite(v)) if isinstance(raw, (list, tuple)) else 0

    def part(self, name):
        """The keys of the settings of the part ``name`` of a study made of parts."""
        self.looked.append("part")
        if name not in self._parts:
            raise UnknownResult("`%s` is not a part of the study; the parts are: %s" % (name, ", ".join(sorted(self._parts)) or "(none)"))
        return list(self._parts[name])

    @_noting
    def reference(self, name, key):
        """The reference value of ``name`` at setting ``key`` that FI worked out from the plan; ``None`` when it has none."""
        self._check(name)
        self._one_key(key)
        got = (self._references.get(name) or {}).get(key)
        self._gave(name, got is not None)
        return got

    def missing(self, why):
        """What to return where the value does not exist; ``why`` says so in plain words."""
        return Missing(why)
'''.replace("@VERSION@", str(VERSION))

# What a made-up trial body looks like, shown to the model with the frame.
BODY_EXAMPLE = '''def trial(cell, ctx):
    """One trial at the setting ``cell``. Use ``ctx.rng`` for every random draw and ``ctx.thresholds`` for the plan's
    thresholds; return what the plan declares, by name."""
    out = TrialResult()
    out["name_of_a_declared_result"] = 0.0
    return out
'''


#: The reads of the table that tell what the trial record holds, in the order a reader needs them.
TABLE_READS = ("values", "trials", "mean", "interval", "n", "failed", "paired", "correlation", "sd", "quantile")


def table_reads(compared: dict[str, Any] | None = None, per_level: dict[str, list[str]] | None = None,
                coverage: list[str] | None = None) -> list[str]:
    """What the analysis can read from FI's record of the trials, one line per read: its signature and the first sentence of its
    docstring, taken from the ``Table`` class of the frame's runtime (:data:`RUNTIME`), so the lines cannot differ from what
    the frame serves. The model that decides which figures can be drawn is told these lines.

    The plan's own facts add two lines, each only when the plan has the fact: ``compared`` (what each run compares inside it,
    ``{setting: values}``) with ``per_level`` (each result that changes with some of it, and which) says those results are recorded for each value
    and how to read them; ``coverage`` (the results the plan gives a true value and an interval) says ``table.coverage`` serves
    them."""
    tree = ast.parse(RUNTIME)
    table = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Table")
    methods = {n.name: n for n in table.body if isinstance(n, ast.FunctionDef)}
    lines = []
    for name in TABLE_READS:
        fn = methods.get(name)
        doc = " ".join((ast.get_docstring(fn) or "").split()) if fn else ""
        if not fn or not doc:
            continue
        args = ", ".join(a.arg for a in fn.args.args[1:])
        first = re.split(r"(?<=[.;]) ", doc, maxsplit=1)[0].rstrip(".;").replace("``", "`")
        lines.append(f"- `table.{name}({args})`: {first}")
    levels = {str(k): [str(x) for x in v] for k, v in (compared or {}).items()}
    groups: dict[tuple[str, ...], list[str]] = {}
    for rid, factors in (per_level or {}).items():
        if factors:
            groups.setdefault(tuple(factors), []).append(rid)
    for factors, ids in groups.items():
        what = ", ".join(f"`{k}` ({', '.join(levels.get(k, []))})" for k in factors)
        lines.append(f"- {', '.join('`%s`' % r for r in ids)}: compared inside each run, so recorded for each value of {what}, not once "
                     "for the setting (`table.values` does not read it): `table.level_rows(name, key)` gives every trial's values "
                     "for each value, `table.level_means(name, key)` their means.")
    if coverage:
        used = sorted({f for r in coverage for f in (per_level or {}).get(r, ())})
        lines.append("- `table.coverage(name, key%s)`: 1.0 or 0.0 for each trial whose reported interval holds the true value, for %s; "
                     "the mean is the coverage. `table.bias(name, key%s)` is the mean of its values minus the true value. FI prints both for each of them, "
                     "at every setting, as `<id>_coverage` and `<id>_bias`." % ("".join(f", {f}=value" for f in used), ", ".join("`%s`" % r for r in coverage),
                                                                              "".join(f", {f}=value" for f in used)))
    return lines


#: Names FI itself asks every trial for besides the plan's results (the request to the model says so): the reason a value
#: does not exist (``out["why_missing"] = {"name": "diverged"}``).
FI_ASKED_NAMES = ("why_missing",)


def required_names(protocol: dict[str, Any] | None) -> list[str]:
    """The names, besides the declared results, that other parts of FI read from what a trial returns, so a trial must be
    free to return them: the error, design record and selection value of a declared largest or smallest (core/extremes.py),
    the objective's own error a search keeps (:func:`core.optimise_search.error_names`),
    the estimate, standard error (or variance) and interval ends of a metric's ``known_value`` (the
    calibration check, :func:`core.trial_checks.truth_names`), every name the ``measure`` of a check that names a case uses
    (the oracle check calls the simulation on the case and reads them, :func:`core.oracle_check.case_of`), and the list of
    clusters a clustered metric names. They are diagnostics: read by the checks, never reported as results of the plan. A
    formula measure is worked out from what the simulation returned alone, so every name it uses is listed, a setting or a
    constant of the plan too."""
    out: list[str] = list(_trial_checks.truth_names(protocol))
    for oracle in _oracle_check.declared(protocol):
        got = _oracle_check.case_of(oracle)
        if got is not None:
            out += _oracle_forms.read_names(got[1])
    for spec in _metric_spec.declared(protocol):
        key = _metric_spec._cluster_key(spec)
        if key:
            out.append(key)
    from . import extremes as _extremes

    # What FI's value of a declared largest or smallest reads beside it (core/extremes.py): its error, its design record and
    # the value it was picked on.
    for spec in _extremes.declared(protocol):
        out += [spec["id"] + _extremes.ERROR_SUFFIX, spec["id"] + _extremes.DESIGN_SUFFIX]
        if spec["select_by"]:
            out.append(spec["select_by"])
    from . import optimise_search as _optimise_search

    # The objective's own error a search call returns (FI asks for it unless the plan declares the objective exact), kept in
    # FI's record of the search beside each design.
    out += _optimise_search.error_names(protocol)
    declared = set(declared_names(protocol))
    return [n for n in dict.fromkeys(out) if n not in declared]


def diagnostic_names(protocol: dict[str, Any] | None) -> list[str]:
    """The names a trial of a plan in the contract form may return that are not results of the plan: what
    :func:`required_names` lists and :data:`FI_ASKED_NAMES`. They stay in the record of the trials but are not quantities of
    the study, so the results table and the writer's list of quantities leave them out. A metric the plan declares, in any role
    (a timing, a diagnostic), is a quantity of the study and is never listed here. ``[]`` for a plan in the older form, whose
    tables list every name a trial returned, as they always did."""
    from . import contract as _contract

    if not isinstance(protocol, dict) or _contract.from_design({"protocol": protocol}).form != "contract":
        return []
    metrics = {str(i) for i in _contract.raw_roles(protocol)} | {str(s["id"]) for s in _metric_spec.declared(protocol)}
    kept = {form for ident in metrics for form in _metric_spec.result_forms(ident)}
    return [n for n in dict.fromkeys([*required_names(protocol), *FI_ASKED_NAMES]) if n not in kept]


def each_run_names(protocol: dict[str, Any] | None) -> list[str]:
    """The names (every form) of the metrics the plan itself says each run returns (``returned: each_run``) in a role that
    :func:`declared_ids` does not count, a diagnostic above all. The plan asked the trial for them, so the frame must let it
    return them; they are not results a trial is expected to set, so nothing is missing when a trial leaves one out. In the
    plan's order, read without validating the entries like :func:`core.contract.raw_roles`."""
    metrics = protocol.get("metrics") if isinstance(protocol, dict) else None
    counted = set(declared_ids(protocol))
    out: list[str] = []
    for m in metrics if isinstance(metrics, list) else []:
        if not isinstance(m, dict) or not m.get("id") or m.get("returned") != "each_run" or str(m["id"]) in counted:
            continue
        out += [n for n in _metric_spec.result_forms(str(m["id"])) if n not in out]
    return out


def returnable_names(protocol: dict[str, Any] | None) -> list[str]:
    """Every name a trial may return, the one list the frame's ``RESULTS`` holds: the declared results under their forms
    (:func:`declared_names`), the metrics the plan says each run returns whatever their role (:func:`each_run_names`), the
    names other parts of FI read from a trial (:func:`required_names`) and the names FI asks for itself
    (:data:`FI_ASKED_NAMES`). A name outside it is refused at once by a plan in the contract form."""
    return list(dict.fromkeys([*declared_names(protocol), *each_run_names(protocol), *required_names(protocol), *FI_ASKED_NAMES]))


def declared_names(protocol: dict[str, Any] | None) -> list[str]:
    """The names a trial may return as results: every id the plan declares as a counting result (result, reference or physical
    bound) and the forms it may be returned under (``id``, ``id_count``, ``id_total``, ``id_values``), in the plan's order."""
    from . import contract as _contract

    ids = declared_ids(protocol)
    out: list[str] = []
    for ident in ids:
        for name in _metric_spec.result_forms(ident):
            if name not in out:
                out.append(name)
    return out


def _search_quantities(protocol: dict[str, Any] | None) -> list[str]:
    """The names a search for the best design reads from each evaluation: the objective's quantity and the quantity of every
    constraint (a search plan does not list them among its ``metrics``)."""
    block = protocol.get("optimisation") if isinstance(protocol, dict) else None
    if not isinstance(block, dict):
        return []
    found = [(block.get("objective") or {}).get("quantity") if isinstance(block.get("objective"), dict) else None]
    constraints = block.get("constraints")
    for c in [constraints] if isinstance(constraints, dict) else constraints if isinstance(constraints, list) else []:
        found.append(c.get("quantity") if isinstance(c, dict) else None)
    return [q.strip() for q in found if isinstance(q, str) and q.strip()]


def declared_ids(protocol: dict[str, Any] | None) -> list[str]:
    """The ids (without the forms) of the results a trial is expected to set: the plan's results, and, for a search for the
    best design, the objective and each constrained quantity."""
    from . import contract as _contract

    ids = [i for i, role in _contract.raw_roles(protocol).items() if role in ("result", "reference", "physical_bound")]
    return ids + [q for q in dict.fromkeys(_search_quantities(protocol)) if q not in ids]


def settings_of(protocol: dict[str, Any] | None) -> list[str]:
    """The names a cell holds: the grid's settings and what each run compares inside it (``in_each_run``: ``cell[name]`` is the
    list of its levels); for a search, the conditions held fixed, the numerical settings, the design variables and what each
    evaluation compares inside it. A sub-study's cell holds every setting too (the ones it does not vary at the value it
    holds), so the union is every cell's list."""
    protocol = protocol if isinstance(protocol, dict) else {}
    names = [str(k) for k in protocol["grid"]] if isinstance(protocol.get("grid"), dict) else []
    block = protocol.get("optimisation")
    if isinstance(block, dict):
        from . import optimise_search as _search

        try:
            names += [*_search.cell_of(block, {}), *_search.check_settings(block)]
        except (KeyError, TypeError, ValueError):
            pass  # a block that cannot be read is the plan check's to name
        names += [str(v["name"]) for v in block.get("design_variables") or [] if isinstance(v, dict) and v.get("name")]
    elif isinstance(protocol.get("in_each_run"), dict):
        names += [str(k) for k in protocol["in_each_run"]]
    return list(dict.fromkeys(names))


def applies(design: Any) -> str:
    """``""`` when the frame can be written for this plan, else why not (said in run.log; the model then writes the whole
    script as before). Every form of study has one: a sweep over settings, sub-studies, values compared inside each run, a
    search for the best design (its objective and constrained quantities are the results), checks against a known answer
    (one that names no case is answered by an ``oracle()`` the model writes beside ``trial``) and a cluster job. What the
    frame needs is a result to declare."""
    if not isinstance(design, dict) or not isinstance(design.get("protocol"), dict):
        return "the plan has no protocol"
    if not declared_ids(design["protocol"]):
        return "the plan declares no result"
    return ""


def case_less_checks(protocol: dict[str, Any] | None) -> list[str]:
    """The names of the plan's checks that name no case FI can run: the model answers them with ``oracle()`` in simulate.py."""
    from . import oracle_check as _oracle

    return [str(o.get("name")) for o in (protocol.get("oracles") if isinstance(protocol, dict) else None) or []
            if isinstance(o, dict) and _oracle.case_of(o) is None]


def _not_set_lines(protocol: dict[str, Any]) -> str:
    """The comment lines that name each setting a part of the study gives no value of its own (``not_set``), ``""`` without one."""
    out = []
    for sub in protocol.get("sub_studies") or [] if isinstance(protocol.get("sub_studies"), list) else []:
        for name, words in (sub["not_set"].items() if isinstance(sub, dict) and isinstance(sub.get("not_set"), dict) else ()):
            text = " ".join(f"{sub.get('name') or ''}: `{name}` is not set in this part of the study ({words}); "
                            f"the value cell[{name!r}] has there means nothing, never compute with it".split())
            out.append(f"# {text}\n")
    return "".join(out)


def frame_source(design: dict[str, Any], *, stochastic: bool, strict: bool = False) -> str:
    """The text of ``simulate.py`` with the frame and an empty ``trial``. ``stochastic``: ``run_trial`` (one call per seed), else
    ``run_cell``. ``strict``: a name outside the plan's list is refused (a plan in the contract form), else recorded."""
    protocol = design["protocol"]
    names = returnable_names(protocol)
    settings = settings_of(protocol)
    entry = (
        "def run_trial(cell, trial_id, seed):\n"
        "    return TrialResult.finish(trial(cell, Ctx(seed=seed, trial=trial_id)))\n"
        if stochastic else
        "def run_cell(cell):\n"
        "    return TrialResult.finish(trial(cell, Ctx(seed=None, trial=0)))\n")
    top = (
        f"{TOP_BEGIN}\n"
        f"FRAME_VERSION = {VERSION}  # the first statement: the model's imports go before the frame, never inside it\n"
        "import os as _os  # noqa: E402\nimport sys as _sys  # noqa: E402\n\n"
        "_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))\n"
        "from fi_frame import Ctx, TrialResult  # noqa: E402\n\n"
        f"SETTINGS = {tuple(settings)!r}  # the settings a cell holds\n"
        f"{_not_set_lines(protocol)}"
        f"RESULTS = {tuple(names)!r}  # the names a trial may return: the plan's results and the names FI reads from a trial\n"
        f"TrialResult.declare(RESULTS, strict={bool(strict)!r})\n"
        f"{TOP_END}\n")
    return _assemble(top, f"{BOTTOM_BEGIN}\n{entry}{BOTTOM_END}\n")


def _assemble(top: str, bottom: str) -> str:
    """The frame's text from its two marked parts (each whole, with its closing marker line)."""
    return (
        '"""The simulation. FI wrote the parts between the markers (the entry point, the list of results the plan declares);\n'
        'the study\'s own code is the function `trial` and any helper below it."""\n\n'
        f"{top}\n\n"
        f"{SLOT_SIGNATURE}:\n"
        '    """One trial at the setting `cell`: draw with `ctx.rng`, read the thresholds from `ctx.thresholds`, return the\n'
        '    results by name (`out = TrialResult(); out["name"] = value; return out`). Return only the names in RESULTS: in a\n'
        '    plan of the contract form any other name fails every trial, so keep other numbers in local variables."""\n'
        f'    raise NotImplementedError("{_steps._STUB_MARK}")\n\n\n'
        f"{bottom}")


# ---- the model's reply ------------------------------------------------------------------------------------------------

def fill(frame: str, reply: str) -> tuple[str | None, str]:
    """``(simulate.py, "")`` with the model's ``trial`` (its helpers and imports too) put into ``frame``, or ``(None, why)``.
    The model's function must take exactly ``(cell, ctx)``. Goes through :func:`core.function_steps.replace_function_ex`, the
    path that fills the functions of the model's package. The result is checked with :func:`frame_intact`."""
    text, why, _left = _fill(frame, reply)
    return text, why


#: The batch forms a study may give instead of ``trial``: ``(function, the runtime function that calls it, its parameters)``.
BATCH_FORMS = (("trial_batch", "batch_of_trials", ["cell", "ctx"]), ("cells_batch", "batch_of_cells", ["cells", "ctx"]))


def batch_form(reply: str) -> str:
    """The name of the batch function a reply gives (``trial_batch`` or ``cells_batch``) when it gives no ``trial``, else ``""``."""
    try:
        names = {n.name for n in ast.parse(reply).body if isinstance(n, ast.FunctionDef)}
    except SyntaxError:
        return ""
    return "" if SLOT in names else next((f for f, _h, _p in BATCH_FORMS if f in names), "")


def gives_batch(path: Any) -> bool:
    """Whether the simulation in the file ``path`` answers all the trials of a setting in one call (``trial_batch``)."""
    try:
        return any(isinstance(n, ast.FunctionDef) and n.name == "trial_batch"
                   for n in ast.parse(Path(path).read_text(encoding="utf-8")).body)
    except (OSError, SyntaxError, ValueError):
        return False


def _adapted(reply: str) -> tuple[str, str]:
    """``(reply, "")`` with a ``trial`` written by FI that calls the batch function the reply gives (``trial_batch(cell, ctx)``
    answering all the seeds of a setting at once, ``cells_batch(cells, ctx)``), or ``(reply, why)`` when its parameters are not
    the ones FI calls it with. A reply with ``trial`` is left as it is."""
    form = batch_form(reply)
    if not form:
        return reply, ""
    helper, want = next((h, p) for f, h, p in BATCH_FORMS if f == form)
    node = next(n for n in ast.parse(reply).body if isinstance(n, ast.FunctionDef) and n.name == form)
    if _steps._param_names(node) != want:
        return reply, (f"`{form}` must take exactly ({', '.join(want)}), as FI calls it; the reply has "
                       f"({', '.join(_steps._param_names(node))})")
    return (reply.rstrip("\n") + "\n\n\ndef trial(cell, ctx):\n"
            f"    # FI: this study gives `{form}`; FI calls it for each trial\n"
            f"    from fi_frame import {helper}\n\n"
            f"    return {helper}({form}, cell, ctx)\n"), ""


def _fill(frame: str, reply: str) -> tuple[str | None, str, list[str]]:
    """:func:`fill` and, as the third value, what of the reply could not be carried into the file (plain phrases)."""
    reply, why = _adapted(reply)
    if why:
        return None, why, []
    text, why, left = _steps.replace_function_ex(frame, SLOT, reply, signature=SLOT_SIGNATURE, equation="trial", wide=True)
    if text is None:
        return None, why, []
    problem = frame_intact(frame, text)
    return (None, problem, []) if problem else (text, "", left)


def _spans(source: str) -> list[tuple[int, int, int]] | None:
    """``[(start, end of the marked text, end of its closing line)]`` of the frame's two parts, whatever version wrote them."""
    out = []
    for begin in _BEGINS:
        m = begin.search(source)
        if m is None:
            return None
        j = source.find(TOP_END, m.start())
        if j < 0:
            return None
        k = source.find("\n", j)
        out.append((m.start(), j, k + 1 if k >= 0 else len(source)))
    return out


def _regions(source: str) -> list[str] | None:
    spans = _spans(source)
    if spans is None:
        return None
    out = [source[i:j] for i, j, _k in spans]
    return out


#: Names the frame binds once. A second binding outside the marked parts (a reply that defines its own ``run_trial``, or
#: ``TrialResult``) or a change to their attributes (``TrialResult.strict = False``) changes what the harness runs.
_PROTECTED = frozenset({"run_trial", "run_cell", "Ctx", "TrialResult", "UnknownResult", "fi_frame"})


def _targets(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [n for e in node.elts for n in _targets(e)]
    if isinstance(node, ast.Starred):
        return _targets(node.value)
    return []


def _module_level(body: list[ast.stmt]) -> list[ast.stmt]:
    """The statements that run when the module is loaded, through its ``if`` / ``try`` / ``with`` / loops (not into a
    function or a class)."""
    out: list[ast.stmt] = []
    for n in body:
        out.append(n)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for field in ("body", "orelse", "finalbody"):
            inner = getattr(n, field, None)
            if isinstance(inner, list):
                out.extend(_module_level(inner))
        for h in getattr(n, "handlers", []) or []:
            out.extend(_module_level(h.body))
    return out


def _base(node: ast.AST) -> str:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def _pinned(tree: ast.Module) -> Counter:
    """What binds or changes the frame's own names, read as syntax: ``{what: how many}``. The frame's text has each once."""
    out: Counter = Counter()
    for n in _module_level(tree.body):
        names: list[str] = []
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [n.name]
        elif isinstance(n, ast.Assign):
            names = [x for t in n.targets for x in _targets(t)]
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
            names = _targets(n.target)
        elif isinstance(n, ast.Delete):
            names = [x for t in n.targets for x in _targets(t)]
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            if (isinstance(n, ast.ImportFrom) and n.module == "fi_frame") or any(a.name == "fi_frame" for a in n.names):
                out["an import of fi_frame"] += 1
        for name in names:
            if name in _PROTECTED:
                out[f"a binding of `{name}`"] += 1
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del)) and _base(n) in _PROTECTED:
            out[f"a change to `{_base(n)}.{n.attr}`"] += 1
        elif isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute) and f.attr == "declare" and _base(f) in _PROTECTED:
                out["a call of `TrialResult.declare`"] += 1
            elif isinstance(f, ast.Name) and f.id in ("setattr", "delattr") and n.args and _base(n.args[0]) in _PROTECTED:
                out[f"a change to `{_base(n.args[0])}`"] += 1
    return out


def _short(node: ast.AST | None, other: ast.AST | None = None) -> str:
    """The first line of ``node``; when ``other`` starts with the same line (a function whose body changed), the first line
    where they differ."""
    if node is None:
        return "nothing"
    lines = ast.unparse(node).splitlines()
    text = lines[0]
    if other is not None:
        theirs = ast.unparse(other).splitlines()
        if theirs and theirs[0] == text:
            text = next((a.strip() for a, b in itertools.zip_longest(lines, theirs, fillvalue="") if a != b and a.strip()),
                        text)
    return text if len(text) <= 70 else text[:67] + "..."


def _param_shape(args: ast.arguments) -> tuple:
    """The names (and how many have defaults) of a parameter list; an annotation is not a different parameter."""
    return ([a.arg for a in args.posonlyargs], [a.arg for a in args.args], args.vararg.arg if args.vararg else None,
            [a.arg for a in args.kwonlyargs], args.kwarg.arg if args.kwarg else None, len(args.defaults),
            len(args.kw_defaults))


def frame_intact(old: str, new: str) -> str:
    """``""`` when ``new`` has exactly the frame ``old`` has (both regions, compared as syntax, so a change of spacing does not
    count), the slot ``trial`` with the same parameters, and nothing outside the regions that binds or changes the frame's
    own names (a ``run_trial`` or ``TrialResult`` of the reply's own, ``TrialResult.strict = False``); else a plain sentence
    saying what changed. All of it is read as syntax."""
    old, new = old.lstrip("\ufeff"), new.lstrip("\ufeff")
    before, after = _regions(old), _regions(new)
    if before is None:
        return ""
    if after is None:
        return "the frame FI wrote was changed: the marked parts of simulate.py are missing"
    try:
        for label, a, b in zip(("first", "second"), before, after):
            for x, y in itertools.zip_longest(ast.parse(a).body, ast.parse(b).body):
                if x is None or y is None or ast.dump(x) != ast.dump(y):
                    return (f"the frame FI wrote was changed: in the {label} marked part of simulate.py, `{_short(x, y)}` "
                            f"is now `{_short(y, x)}`")
    except SyntaxError as e:
        return f"the frame is not valid Python ({e.msg}, line {e.lineno})"
    slot_old, slot_new = _steps._find(old, SLOT), _steps._find(new, SLOT)
    if slot_new is None:
        return f"the function `{SLOT}` is missing"
    if slot_old is not None and _param_shape(slot_old.args) != _param_shape(slot_new.args):
        return f"the parameters of `{SLOT}` were changed; they must be (cell, ctx)"
    try:
        was, now = _pinned(ast.parse(old)), _pinned(ast.parse(new))
    except SyntaxError as e:
        return f"the file is not valid Python ({e.msg}, line {e.lineno})"
    if was != now:
        more, less = sorted((now - was).keys()), sorted((was - now).keys())
        return ("the frame FI wrote was changed: the reply adds " + ", ".join(more) if more
                else "the frame FI wrote was changed: the reply removes " + ", ".join(less)) + " outside the marked parts of simulate.py"
    return ""


# ---- a repair of a framed simulate.py ---------------------------------------------------------------------------------

#: Put first in every request to change the code of a study whose ``simulate.py`` has FI's frame.
REPAIR_NOTE = (
    "FIRST, what you may change: FI wrote the frame of simulate.py, the parts between its `# >>> FI frame` and "
    "`# <<< FI frame` lines (the `fi_frame` import, SETTINGS, RESULTS and the function `run_trial` or `run_cell`), and the file "
    "fi_frame.py. Only the function `trial(cell, ctx)` and the helper functions and imports it uses may change. Give each "
    "function you change whole, with its own parameters (in `functions` when the reply has that key); do not give the whole "
    "file, and do not seed, redefine `run_trial`/`run_cell`/`TrialResult` or touch fi_frame.py. A change to the frame is "
    "refused before anything runs and the repair counts as not made.\n\n")


#: The first sentences of agents/execute_reflect.md and what they say when FI wrote the frame (the frame owns the entry, the
#: seeds, the pilot and what the script prints).
REFLECT_INTRO = ("Produce a corrected script that runs to completion on the available CPU venv and emits `RESULT_JSON: {...}` as "
                 "the final line of stdout. The fix must address the actual bug shown in the traceback.")
REFLECT_INTRO_FRAME = ("Produce a corrected `trial` (and the helper functions it uses) that runs to completion on the available "
                       "CPU venv and returns the plan's results through FI's frame. The fix must address the actual bug shown in "
                       "the traceback.")


def framed_prompt(source: str, prompt: str) -> str:
    """The repair request ``prompt`` (made from agents/execute_reflect.md) for a simulate.py with text ``source``: the repair
    note first and the intro that speaks of the frame's own business replaced, when ``source`` has FI's frame; ``prompt``
    unchanged otherwise."""
    if not has_frame(source or ""):
        return prompt
    return repair_note(source) + prompt.replace(REFLECT_INTRO, REFLECT_INTRO_FRAME)


REPAIR_NOTE_WHOLE = (
    "FIRST, what you may change: FI wrote the frame of simulate.py, the parts between its `# >>> FI frame` and "
    "`# <<< FI frame` lines (the `fi_frame` import, SETTINGS, RESULTS and the function `run_trial` or `run_cell`), and the file "
    "fi_frame.py. Only the function `trial(cell, ctx)` and the helper functions and imports it uses may change. Give the whole "
    "file with the frame's lines exactly as they are: do not seed, redefine `run_trial`/`run_cell`/`TrialResult` or touch "
    "fi_frame.py. A change to the frame is refused before anything runs and the repair counts as not made.\n\n")


def repair_note(source: str, whole: bool = False) -> str:
    """:data:`REPAIR_NOTE` when ``source`` (the text of simulate.py) has FI's frame, :data:`DERIVE_FINDING_NOTE` when it is a
    derive.py of the analysis FI writes, else ``""`` (a study without a frame is asked exactly as before). ``whole``: the reply
    is the whole file (:data:`REPAIR_NOTE_WHOLE`), not functions."""
    if has_analysis_frame(source or ""):
        return DERIVE_FINDING_NOTE
    return (REPAIR_NOTE_WHOLE if whole else REPAIR_NOTE) if has_frame(source or "") else ""


def repair_problem(old: str, new: str, name: str) -> str:
    """Why ``new`` cannot replace the file ``name`` whose text is ``old``, as far as FI's frame is concerned, else ``""``.
    ``simulate.py`` with a frame: :func:`frame_intact`. ``fi_frame.py``: FI's runtime, which a repair never changes.
    ``experiment.py`` and ``derive.py`` when FI wrote them (the analysis, core/analysis_frame.py): :func:`analysis_problem`.
    Any other file, and a ``simulate.py`` without a frame, is not this check's (so nothing changes when the frame is off)."""
    name = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    old, new = (old or "").lstrip("\ufeff"), (new or "").lstrip("\ufeff")
    old = _mended(old, new)
    if name in ANALYSIS_FILES:
        return _analysis_problem(old, new, name)
    if name == RUNTIME_FILE:  # only FI's own runtime; a module of the quest's that happens to share the name is not
        return "" if new == old or not old.startswith(RUNTIME_HEAD) else (
            "the frame FI wrote was changed: fi_frame.py is FI's own file and a repair does not edit it")
    if name != "simulate.py" or not has_frame(old):
        return ""
    if RAISE_MARK in new:
        return ("the frame FI wrote was changed: the line that stops the run because of that is still in simulate.py "
                "(remove it; the frame itself is FI's)")
    return frame_intact(old, new)


def _mended(old: str, new: str) -> str:
    from .finding_repair import mended

    return mended(old, new)[0]


def without_raise(text: str) -> str:
    """``text`` without the line :func:`refuse` put in: it is FI's own line, so a repair of the file never has to remove it and
    never keeps it."""
    if not text or RAISE_MARK not in text:
        return text
    return "".join(ln for ln in text.splitlines(keepends=True) if RAISE_MARK not in ln)


def heal(frame: str, text: str) -> str:
    """The canonical frame with what :func:`heal_ex` could keep of ``text``."""
    return heal_ex(frame, text)[0]


def heal_ex(frame: str, text: str) -> tuple[str, str]:
    """``(the canonical frame with the function trial, the helpers and the imports of text put into it, "")``, or ``(the bare
    frame, why they could not be)``. The damaged frame is never kept: a repair is compared with the frame FI wrote, whatever
    the model's reply did to it."""
    kept = text.lstrip("\ufeff")
    for _ in _BEGINS:
        spans = _spans(kept)
        if spans is None:
            break
        i, _j, k = spans[0]
        kept = kept[:i] + kept[k:]
    kept = without_raise(kept)
    made, why, _left = _fill(frame, kept)
    return (made, "") if made is not None else (frame, why)


def refuse(text: str, problem: str) -> str:
    """``text`` with a first statement that stops the load with ``problem`` (after the docstring and ``__future__`` imports),
    so a file whose frame was changed is never run as it stands: the small run says so, in the words of ``problem``, and the
    simulation goes back to be repaired."""
    line = f"raise RuntimeError({problem!r})  {RAISE_MARK}\n"
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return line + text
    after = 0
    for n in tree.body:
        doc = isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant) and isinstance(n.value.value, str)
        if doc or (isinstance(n, ast.ImportFrom) and n.module == "__future__"):
            after = n.end_lineno or after
        else:
            break
    lines = text.splitlines(keepends=True)
    return "".join(lines[:after]) + line + "".join(lines[after:])


def has_frame(source: str) -> bool:
    return _regions(source) is not None


def run_function_rule(inside: dict[str, Any]) -> str:
    """The contract of values compared inside each run, for a simulation function the model wrote whole (``run_trial`` /
    ``run_cell``): what the function is given and the one form FI reads back, with a full example from the plan's own
    values. A repair that is not told it guesses a form (one number, one value taken out of the list)."""
    from . import in_run as _in_run

    levels = _in_run.level_cells(inside)
    keys = [_in_run.level_key(lv) for lv in list(levels)[:4]]
    first = next(iter(inside))
    example = ", ".join(f'"{k}": <number>' for k in keys)
    return ("VALUES COMPARED INSIDE EACH RUN: each run is given EVERY value of " + ", ".join(f"`{k}`" for k in inside)
            + f" at once (`cell[\"{first}\"]` is the list {list(inside[first])[:6]!r}, not one value). The function goes "
            "through every value in that list and returns each result that differs between them as a mapping keyed by "
            "the value, every value present (NaN where it does not exist): `{\"<result name>\": {" + example + "}}`. "
            "A number that is one for the whole run (it does not change with these values) stays a plain number. Never "
            "take one value out of the list, and never key the results by the value first.")


def level_rule(protocol: Any, source: str) -> str:
    """FI's one rule for a result compared inside each run, for a repair of a simulate.py that has FI's frame (``""``
    otherwise, and when the plan compares nothing inside each run). It is the one exception to "never return NaN in place of a
    failed trial": the request that writes the code (`core.run_checks`) and every repair say it in these words."""
    from . import in_run as _in_run

    inside = _in_run.of_study(protocol) or {}
    if not inside:
        return ""
    one = _in_run.one_number_rule(protocol)
    if not has_frame(source or ""):
        return run_function_rule(inside) + (" " + one if one else "")
    names = ", ".join(f"`{k}`" for k in inside)
    return (f"The one exception: for a result the plan compares inside each run (over the values of {names}), a value where "
            "the result does not exist is NaN (or None) under that value's key, and EVERY compared value is present as a key "
            "(`out.each(\"name\", {value: number})`, keyed " + _in_run.key_forms(_in_run.level_cells(inside)) + "); a value left "
            "out makes the trial fail." + (" " + one if one else ""))


# The repairs of a simulate.py that has FI's frame: the function the model gives is `trial` and its helpers, whole; the
# frame is FI's. Each replaces the text of the same repair for a simulate.py the model wrote whole.
REFLECT_SIMULATE = (
    "SPLIT EXPERIMENT: this script is simulate.py, the simulation half of a two-script experiment. FI wrote its frame and calls "
    "the function `trial(cell, ctx)` once per trial, keeping the record itself; the trials failed, or what FI ran does not "
    "match the frozen protocol (the reason is below). Repair `trial` and the helper functions it uses, each function you "
    "change given whole. `trial` returns the plan's results (`out = TrialResult()`, `out[\"name\"] = value`) and raises on a "
    "failed trial, with no loop over settings, no files and no RESULT_JSON. Keep every comment that marks where an equation "
    "of the plan's model is computed (`# E1`).\n")

REFLECT_SEARCH = (
    "THIS STUDY IS A SEARCH FOR THE BEST DESIGN: FI calls `trial(cell, ctx)` once for each design it tries; `cell` holds the "
    "design variables, the conditions the plan holds fixed and the search's numerical settings, by name. `trial` returns the "
    "objective and every constrained quantity under the plan's own names, and never searches or loops over designs itself.\n")

ORACLE_NOTE = (
    "\n\nTHE TRIAL CONTRACT: an oracle that names a `case` and a `measure` is NOT measured by anything you write for the "
    "check: FI calls `trial` itself on that case and computes the `measure` (one returned name, or a formula of them) from "
    "what it returns, so `trial` must return every name the `measure` uses, computed by the real simulation. `trial` is ONE "
    "trial: never average many trials inside it. Only an oracle without a `case` is measured by `def oracle() -> dict` in "
    "simulate.py, which computes each such check with the same simulation code and returns them as a dict keyed by the "
    "check's name. Keep every comment that marks where an equation of "
    "the plan's model is computed (`# E1`). When you fix the simulation, give each function you change whole (`trial` and "
    "its helpers; the frame is FI's); when the only thing wrong is a check itself, return its `oracle_change` and leave "
    "`code` and `functions` empty, as said above.\n")

RERUN_NOTE = (
    "\nThe experiment is two scripts. In the `# file: simulate.py` block give `trial` and its helpers back exactly as they are "
    "unless the problem the review found is IN the simulation: the trials FI already ran are then used as they are, and only "
    "experiment.py runs again. Change `trial` only when the simulation itself has to change.\n")

EXTEND_REPLY = ("Return what the reply format above asks for: in the `# file: simulate.py` block only `trial` and the helpers "
                "it uses (FI keeps the frame), and experiment.py whole.")


# ---- a repair of the analysis FI wrote (derive.py: the model's bodies in FI's frame; experiment.py is all FI's) -------------

#: The files of the analysis, when FI writes it (core/analysis_frame.py): a repair of either goes through that module's check.
ANALYSIS_FILES = ("derive.py", "experiment.py")
#: The first line of the part of derive.py that is FI's.
ANALYSIS_MARK = "# >>> FI analysis frame"
#: The parameters of each kind of body (the same as core/analysis_frame.py: SIGNATURES).
BODY_PARAMS = {"derive": "table", "reference": "setting", "figure": "fig, table"}


def _analysis_problem(old: str, new: str, name: str) -> str:
    try:
        _analysis = importlib.import_module(f"{__package__}.analysis_frame")
    except ModuleNotFoundError as exc:  # a checkout without the analysis frame has nothing to check
        if exc.name != f"{__package__}.analysis_frame":
            raise  # an import that fails inside the module is a fault to see, not a reason to check nothing
        return ""
    return _analysis.analysis_problem(old, new, name)


def body_signature(body: str) -> str:
    """``def derive_x(table)`` for the body ``derive_x`` (``reference_x(setting)``, ``figure_x(fig, table)``), else ``""``."""
    kind = str(body).split("_", 1)[0]
    return f"def {body}({BODY_PARAMS[kind]})" if kind in BODY_PARAMS and "_" in str(body) else ""


def has_analysis_frame(source: str) -> bool:
    """Whether ``source`` (the text of derive.py) has FI's frame."""
    return ANALYSIS_MARK in (source or "")


DERIVE_REPAIR_NOTE = (
    "FIRST, what you may change: FI wrote experiment.py, which runs the analysis, and the frame of derive.py (the lines "
    "between its `# >>> FI analysis frame` and `# <<< FI analysis frame` lines). Only the functions named `derive_...`, "
    "`reference_...` and `figure_...` of derive.py, the helper functions and the imports they use may change. Give each "
    "function you change whole, with its own parameters (in `functions`); do not give the whole file, and do not give "
    "experiment.py or touch fi_frame.py. A change to FI's lines is refused before anything runs and the repair counts as "
    "not made.\n\n")

#: What a repair of a finding in derive.py may change (core/finding_repair.py): its reply is fenced Python, functions or the
#: whole file, so the note says what of the file is FI's rather than which JSON key to use.
DERIVE_FINDING_NOTE = (
    "FIRST, what you may change: FI wrote experiment.py, which runs the analysis, and the frame of derive.py (the lines "
    "between its `# >>> FI analysis frame` and `# <<< FI analysis frame` lines), and both stay as they are. Only the functions "
    "named `derive_...`, `reference_...` and `figure_...` of derive.py, the helper functions and the imports they use may "
    "change; a whole derive.py keeps FI's frame exactly as it is. A change to FI's lines is refused before anything runs and "
    "the repair counts as not made.\n\n")

REFLECT_INTRO_DERIVE = ("Produce a corrected function of derive.py (and the helper functions it uses) that runs to completion on "
                        "the available CPU venv and returns what the plan declares through FI's analysis. The fix must address "
                        "the actual bug shown in the traceback.")

#: The one rule for a function that gives a number for each value the plan compares inside each run.
DERIVE_LEVEL_RULE = (
    "When the plan compares values inside each run, a function that gives one number for each value of one compared setting "
    "returns a mapping whose keys are those values written as text (`\"bh\"`, `0.5`: the value alone, not `method=bh`), with "
    "EVERY value of that setting as a key; where the result does not exist for a value its number is `None` (a left-out key is "
    "refused).")

#: The rule for a figure function (agents/figure_primitives.md): what it draws with, and what FI writes itself.
_FIGURE_RULE = string.Template(
    (Path(__file__).resolve().parent.parent / "agents" / "figure_primitives.md").read_text(encoding="utf-8")).safe_substitute().strip()

#: The sentence for a figure function of a frame before version 5, whose runtime has no drawing calls.
_FIGURE_RULE_AXES = ("It draws on `fig.axes` from `table` and returns nothing: FI makes the figure, saves it and closes it, so it never "
                     "calls `savefig`, `show`, `close`, `figure` or `subplots`. It draws only values read from `table`.")

_BODY_RETURNS = {
    "derive": ("It returns one number for the study, a mapping of setting keys to numbers, or `table.missing(\"why\")` where "
               "the number does not exist (never a stand-in such as 0, -1 or a bound, and never a bare `None`). It reads the "
               "results only through `table`."),
    "reference": ("It takes one setting (`{axis: value}`), is called once for each setting, and returns the reference value "
                  "there, or `None` where there is none."),
    "figure": _FIGURE_RULE,
}


def quest_frame_version(code_dir: Path | str) -> int:
    """The version of the runtime a quest's ``fi_frame.py`` has (0 when it has none)."""
    try:
        return runtime_version((Path(code_dir) / RUNTIME_FILE).read_text(encoding="utf-8"))
    except OSError:
        return 0


def reflect_derive(body: str = "", compared: bool = False, frame_version: int = 0) -> str:
    """The text of a repair when the function ``body`` of derive.py failed (the analysis is FI's: it calls the bodies, keeps
    their record and prints the results itself). It replaces the text of the repair of an experiment.py the model wrote.
    ``compared``: the plan compares values inside each run (:data:`DERIVE_LEVEL_RULE` is then added). ``frame_version``: the
    quest's runtime version; a figure function is given the drawing calls (:data:`_FIGURE_RULE`) only from version 5 on."""
    sig = body_signature(body)
    kind = str(body).split("_", 1)[0]
    which = (f"The function `{body}` failed, or FI refused what it returned (the reason is below). Repair `{body}` (and the "
             f"helpers it uses) and give it whole with exactly its parameters, `{sig}`. " if sig else
             "A function of derive.py failed, or FI refused what it returned (the reason is below). Repair that function (and "
             "the helpers it uses), each given whole with its own parameters. ")
    return ("THE ANALYSIS IS FI'S: FI wrote experiment.py, which reads its own record of the trials, calls the functions of "
            "derive.py, keeps what they return and prints the results. " + which
            + (_FIGURE_RULE_AXES if kind == "figure" and frame_version < 5 else _BODY_RETURNS.get(kind, "")) + (" " + DERIVE_LEVEL_RULE if compared and kind == "derive" else "")
            + " Leave every other function and every line of FI's as they are, and give no experiment.py.\n")


#: The sentences of agents/execute_reflect.md that are about a script that prints its results, and what they say for a repair
#: of a function of derive.py (where FI prints the results and a value that does not exist is `table.missing`).
_REFLECT_SWAPS = (
    ("produce a patched script that fixes it.", "produce a patched function of derive.py that fixes it."),
    (REFLECT_INTRO, REFLECT_INTRO_DERIVE),
    ("If the method genuinely diverges or a value is undefined, that is a finding: emit `null` for that value and say why under "
     "`\"why_missing\"` (`\"why_missing\": {\"<name>\": \"<a few words>\"}`); never a stand-in number.",
     "If the method genuinely diverges or a value is undefined, that is a finding: return `table.missing(\"<a few words why>\")` "
     "for it; never a stand-in number."),
    ("Setting a finite value the method genuinely gives to `null`, or leaving it out,",
     "Returning `table.missing(...)` for a finite value the method genuinely gives, or leaving it out,"),
    ("REQUIRED (or `# code`) unless", "REQUIRED unless"),
    ("- `# code`: leave this block out. Only if the fix changes a module-level statement (an import, a constant) that no function "
     "can carry, give the whole corrected script here, with every function it has now.\n", ""),
    ("Where this prompt speaks of `functions` or `code`, it means these blocks; \"leave it empty\" means no such block.",
     "Where this prompt speaks of `functions`, it means this block; \"leave it empty\" means no such block."),
    ("- RESULT_JSON parsed: $result_json_present\n", ""),
    ("- figures produced: $figures_count\n", ""),
)


def derive_prompt(source: str, prompt: str, body: str = "") -> str:
    """The repair request ``prompt`` (made from agents/execute_reflect.md) for a function of a derive.py with text ``source``:
    the note on what may change first, then the text with every sentence about a whole script that prints its results (the
    intro, the rule for a value that does not exist, the whole-script ``code`` key, the lines about ``RESULT_JSON``) replaced
    by what is true for a function of derive.py; ``prompt`` unchanged when ``source`` has no FI frame. ``body``: the function
    that failed, named in the opening."""
    if not has_analysis_frame(source):
        return prompt
    for old, new in _REFLECT_SWAPS:
        prompt = prompt.replace(old, new)
    failed = f"The function `{body}` of derive.py" if body else "A function of derive.py"
    prompt = prompt.replace("The agent-generated experiment script just failed", f"{failed} just failed")
    return DERIVE_REPAIR_NOTE + prompt


RERUN_NOTE_ANALYSIS = (
    "\nThe experiment is a simulation and an analysis. In the `# file: simulate.py` block give `trial` and its helpers back "
    "exactly as they are unless the problem the review found is IN the simulation: the trials FI already ran are then used as "
    "they are, and only the analysis runs again. FI writes experiment.py; if the problem is in a number or a figure the "
    "analysis gives, give the function of derive.py that works it out, whole, in the `# file: derive.py` block.\n")

EXTEND_REPLY_ANALYSIS = ("Return what the reply format above asks for: in the `# file: simulate.py` block only `trial` and the "
                         "helpers it uses (FI keeps the frame), and in the `# file: derive.py` block only the functions that "
                         "work out the new numbers or figures (FI writes experiment.py).")


def compose(frame: str, simulate_reply: str, previous: str = "") -> tuple[str, str]:
    """What becomes ``simulate.py`` when the model was asked for ``trial`` only: ``(source, note)``. A reply that already holds
    the whole frame is accepted when :func:`frame_intact` says so; a reply that is a whole simulation of its own
    (``run_trial`` / ``run_cell`` and no ``trial``) is kept as it is, with a note: the plan then runs as before, without the frame.
    A reply that holds a ``trial`` that does not fit is returned unchanged with the reason (the checks of the code, and the
    harness, say what is wrong with it). ``previous``: the ``simulate.py`` the quest has now; a reply that keeps exactly the
    frame in it while the plan asks for another (a result was added, a setting renamed) is put into the frame for the new
    plan: a change of the plan writes the frame again, and a change the model made to it is still refused."""
    if has_frame(simulate_reply):
        problem = frame_intact(frame, simulate_reply)
        if problem and has_frame(previous) and RAISE_MARK not in previous and not frame_intact(previous, simulate_reply):
            made = heal(frame, simulate_reply)
            if has_frame(made) and not frame_intact(frame, made):
                return made, "the plan changed, so FI wrote the frame again; the model's `trial` and its helpers are kept in it"
        return (without_raise(simulate_reply) if not problem else simulate_reply), problem
    try:
        tree = ast.parse(simulate_reply)
    except SyntaxError:
        return simulate_reply, "the reply is not valid Python"
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if SLOT not in names and not batch_form(simulate_reply):
        if names & {"run_trial", "run_cell"}:
            return simulate_reply, "the reply is a whole simulation without the function `trial`: kept as written, without the frame"
        return simulate_reply, "the reply holds no function `trial`"
    text, why, left = _fill(frame, simulate_reply)
    if text is None:
        # The file keeps FI's frame (a later repair is checked against it); the run then stops with the reason.
        return refuse(heal(frame, simulate_reply), why), why
    return text, (("left out of the model's reply, which the file cannot carry: " + "; ".join(left)) if left else "")


# ---- a frame is written once ---------------------------------------------------------------------------------------------

def frame_version(source: str) -> int | None:
    """The version of FI's frame that wrote the frame of ``source`` (a simulate.py), or ``None`` when it has none."""
    m = _BEGINS[0].search(source or "")
    return int(m.group(1)) if m else None


def runtime_version(text: str) -> int:
    """The version a ``fi_frame.py`` says it is (the first runtime had no line and is version 1)."""
    m = re.search(r"^FRAME_RUNTIME_VERSION = (\d+)", text or "", re.MULTILINE)
    return int(m.group(1)) if m else 1


def _plan_of(source: str) -> tuple | None:
    """What the plan decided in a frame: its settings, its results, whether a name outside them is refused, and which entry
    point it has. The rest of the frame is FI's, and another version of FI may word it otherwise."""
    regions = _regions(source)
    if regions is None:
        return None
    found: dict[str, Any] = {}
    try:
        for node in ast.parse(regions[0]).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                    and node.targets[0].id in ("SETTINGS", "RESULTS"):
                found[node.targets[0].id] = ast.literal_eval(node.value)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and getattr(node.value.func, "attr", "") == "declare":
                found["strict"] = next((ast.literal_eval(k.value) for k in node.value.keywords if k.arg == "strict"), False)
        entries = tuple(sorted(n.name for n in ast.parse(regions[1]).body if isinstance(n, ast.FunctionDef)))
    except (SyntaxError, ValueError):
        return None
    return found.get("SETTINGS"), found.get("RESULTS"), found.get("strict"), entries


def heal_results(existing: str, design: dict[str, Any], *, stochastic: bool, strict: bool = False) -> str:
    """``existing`` (the quest's simulate.py) with the ``RESULTS`` line of its frame written again as the plan's list of names a
    trial may return now is (:func:`returnable_names`), when it is short of it. Only that line changes, and only when the frame
    is for the same plan (the same settings, the same entry point, the same refusal) and its old list is part of the new one;
    anything else is returned as it is. A frame an older FI wrote, or a resume after the code was written, so keeps the frame it
    was written with and is still FI's own frame: a repair that puts functions into the file is compared with the healed one."""
    if frame_version(existing) is None:
        return existing
    fresh = frame_source(design, stochastic=stochastic, strict=strict)
    was, now = _plan_of(existing), _plan_of(fresh)
    if was is None or now is None or was[0] != now[0] or was[2] != now[2] or was[3] != now[3]:
        return existing
    if was[1] == now[1] or not isinstance(was[1], tuple) or not set(was[1]) <= set(now[1]):
        return existing
    protocol = design.get("protocol")
    if not set(declared_names(protocol)) <= set(was[1]) or not set(now[1]) - set(was[1]) <= {*each_run_names(protocol), *required_names(protocol), *FI_ASKED_NAMES}:
        return existing  # a result was added or taken out: the plan changed, and the frame is written again, not healed
    spans, new_spans = _spans(existing), _spans(fresh)
    if spans is None or new_spans is None:
        return existing
    top, new_top = existing[spans[0][0]:spans[0][1]], fresh[new_spans[0][0]:new_spans[0][1]]
    line = re.search(r"^RESULTS = .*$", top, re.MULTILINE)
    new_line = re.search(r"^RESULTS = .*$", new_top, re.MULTILINE)
    if line is None or new_line is None:
        return existing
    return existing[:spans[0][0] + line.start()] + new_line.group(0) + existing[spans[0][0] + line.end():]


def frame_for(design: dict[str, Any], *, stochastic: bool, strict: bool = False, existing: str = "") -> str:
    """The frame the model's ``trial`` is put into. A quest keeps the frame it was written with: when ``existing`` (the quest's
    simulate.py) has a frame that another version of FI wrote for the same plan, that frame is returned, so a resume or an
    update of FI never changes it. When the plan changed (a result was added, a setting renamed), or there is no frame yet,
    the frame is written new."""
    fresh = frame_source(design, stochastic=stochastic, strict=strict)
    old = frame_version(existing)
    if old is None or old == VERSION:
        return fresh
    existing = heal_results(existing, design, stochastic=stochastic, strict=strict)  # a short list of names is made whole
    kept = _plan_of(existing)
    if kept is None or kept != _plan_of(fresh):
        return fresh
    spans = _spans(existing)
    assert spans is not None
    return _assemble(existing[spans[0][0]:spans[0][2]], existing[spans[1][0]:spans[1][2]])


def ensure_runtime(code_dir: Path | str, simulate_source: str) -> bool:
    """Write ``fi_frame.py`` beside simulate.py when the frame needs it: it is missing, it is not FI's runtime, or it is an older
    runtime and simulate.py has the frame of this version. A quest whose frame was written by an older version keeps the runtime
    it was written with. Returns whether the file was written."""
    path = Path(code_dir) / RUNTIME_FILE
    try:
        have = path.read_text(encoding="utf-8")
    except OSError:
        have = None
    if have is not None:
        if have.lstrip("\ufeff") == RUNTIME:
            return False
        ours = have.lstrip("\ufeff").startswith(RUNTIME_HEAD)
        framed = frame_version(simulate_source)
        if ours and runtime_version(have) != VERSION and framed is not None and framed != VERSION:
            return False  # the runtime of an older frame stays with it
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(RUNTIME, encoding="utf-8")
    return True


def ensure_figure_calls(code_dir: Path | str, simulate_source: str) -> bool:
    """Write ``fi_figure_calls.py`` beside ``fi_frame.py`` when the frame is of this version (or there is no frame yet). A quest
    whose frame an older FI wrote keeps the files it was written with: its figure bodies draw on ``fig.axes``. Returns whether
    it was written."""
    path = Path(code_dir) / FIGURE_CALLS_FILE
    framed = frame_version(simulate_source)
    if framed is not None and framed != VERSION:
        return False
    try:
        if path.read_text(encoding="utf-8").lstrip("﻿") == FRAME_FIGURE_SOURCE:
            return False
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(FRAME_FIGURE_SOURCE, encoding="utf-8")
    return True


def ensure_table(code_dir: Path | str, simulate_source: str) -> bool:
    """Write ``fi_table.py`` beside ``fi_frame.py`` when the frame is of this version (or there is no frame yet). A quest whose
    frame an older FI wrote keeps the files it was written with: its runtime has no ``Table``. Returns whether it was written."""
    path = Path(code_dir) / TABLE_FILE
    framed = frame_version(simulate_source)
    if framed is not None and framed != VERSION:
        return False
    try:
        if path.read_text(encoding="utf-8").lstrip("\ufeff") == TABLE_SOURCE:
            return False
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TABLE_SOURCE, encoding="utf-8")
    return True


# ---- what the small run shows ----------------------------------------------------------------------------------------

def empty_slots(protocol: dict[str, Any] | None, returned: Any) -> list[str]:
    """The declared results no trial of the run returned, under any of their forms (``returned``: the names the entry gave)."""
    got = {str(n) for n in returned or []}
    return [i for i in declared_ids(protocol) if not any(f in got for f in _metric_spec.result_forms(i))]


def unknown_names(protocol: dict[str, Any] | None, returned: Any) -> list[str]:
    """The names the entry returned that the plan does not declare under any form (diagnostics: kept, never reported)."""
    known = set(declared_names(protocol))
    return sorted({str(n) for n in returned or []} - known)
