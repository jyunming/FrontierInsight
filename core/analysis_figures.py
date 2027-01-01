"""The figures of the analysis FI writes: FI creates each figure, the model's body only draws on the axes it is given, and FI
saves it (through the figure recorder the house style installs) and closes it. A search's own figures are FI's, drawn from
FI's record of the search, never from a model's script.

What the writer of ``experiment.py`` (``core/analysis_frame.py``) calls, all of it here, in this file's own words:

* ``run_figures(figures, namespace, table, out_dir) -> list[dict]`` draws every declared figure. ``figures`` is the plan's
  ``contract.Figure`` list as dicts (``id``, ``file``, ``panels``, ``x``, ``series``, ``shows``); ``namespace`` is the module
  of ``derive.py`` (a body is its attribute ``figure_<id>``); ``table`` is the ``Table`` of the run. One figure's failure never
  stops the others. Each outcome is ``{"id", "file", "status": ok | not_written | failed | refused | fi_fault, "why", "said"}``; ``dropped`` is set after the run, by ``result_checks`` (an empty figure FI took out of the results), and is never ok. While a
  body runs FI's own figure is the only one it may draw on: saving or showing a figure, or making one, raises a plain error
  at that moment (``refused``), whatever way the body reaches it, and a file the body wrote in the figure folder is removed and refused. A fault of FI's own lines is ``fi_fault``, never the model's. The file of an earlier run is removed before a figure is
  drawn, so a figure that fails is never the old one.
* ``search_figures(root, out_dir) -> list[dict]`` draws FI's own figures of a search from ``results/best_design.json`` and
  ``raw/optimisation_ledger.jsonl`` (the files ``FI_BEST_DESIGN`` and ``FI_OPTIMISATION`` name): the best objective so far
  against the evaluation number (one line for each compared alternative, drawn by the rule FI's own search picks its best by,
  so a line ends at the best FI recorded for that alternative), the baseline against the best design (a table), and the scan
  map when the search began with a coarse scan. No best design, or a check that did not run, is said in a plain sentence and
  never a crash. Outcomes are the same shape; ``status`` may also be ``skipped``, or ``fi_fault`` when FI's own record and
  its own figure disagree or a drawing of FI's own stopped: that is FI's bug, never the model's.
* ``said(outcomes) -> str`` is the plain sentence for the run's log; ``exit_code(outcomes) -> int`` is 1 when a figure body
  failed or was refused, 0 otherwise (a stub not written yet, and a search with no best design, are said and are not failures);
  ``fi_faults(outcomes) -> list[str]`` lists FI's own faults, which the run reports plainly and never sends to the model.

Standard library only, with matplotlib read when a figure is drawn and nothing of FI's imported, so this file's text can be
carried into the quest's code folder the way ``core/frame_table.py`` is; the house style (``core/plot_style.py``) is already
on matplotlib in the quest's interpreter, so every figure here is drawn in it without naming a colour or a font. The four small
rules copied from ``core/optimise_search.py`` (``level_key``, ``level_says``, ``design_says``, ``reported_design``),
and ``_short`` from ``core/frame_figure.py``, are held equal to them by the tests."""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import numbers
import os
import re
import sys
import traceback
from typing import Any

BEST_FILE = os.path.join("results", "best_design.json")
LEDGER_FILE = os.path.join("raw", "optimisation_ledger.jsonl")
PROGRESS_FILE = "search_progress.png"
BEST_VS_BASELINE_FILE = "search_best_vs_baseline.png"
SCAN_FILE = "search_scan_map.png"


#: FI's own figure of a result the plan declares largest or smallest: ``fi_extreme_<id>.png`` (:func:`extreme_figures`).
EXTREME_PREFIX = "fi_extreme_"
EXTREMES_FILE = os.path.join("raw", "extremes.json")
#: The tag FI's drawing of such a value gives its line (core/extremes.py ``GID_PREFIX``); the figure record keeps it.
EXTREME_GID = "fi_extreme:"
#: Said once, beside FI's own figure of a declared largest or smallest.
OTHER_LINES_NOTE = ("Lines in other figures that are not marked as FI's are the analysis code's own reductions of the per-run "
                    "values.")
#: The legend label of the marks at the designs found with a confirmed value past a split pick (core/extremes.py
#: ``HIGHER_LABEL``).
EXTREME_HIGHER_LABEL = "higher, among the designs found"
#: Said beside FI's figure when it marks designs found with a confirmed value past the one picked on the selection sample.
HIGHER_NOTE = ("Open circles mark designs found whose confirmed value is %s than the design picked on the selection sample, "
               "each at its own value.")


def is_extreme_figure(name: str) -> bool:
    """Whether the figure file ``name`` is FI's own figure of a declared largest or smallest (:func:`extreme_figures`)."""
    return os.path.splitext(os.path.basename(str(name)))[0].startswith(EXTREME_PREFIX)


def is_search_figure(name: str) -> bool:
    """Whether the figure file ``name`` is one of FI's own figures of a search (:func:`search_figures`), the scan map's
    further figures (``search_scan_map_2.png``, ...) included."""
    stem = os.path.splitext(os.path.basename(str(name)))[0]
    return stem in (PROGRESS_FILE[:-4], BEST_VS_BASELINE_FILE[:-4]) or stem.startswith(SCAN_FILE[:-4])


# ---- the runtime guard ------------------------------------------------------------------------------------------------------
class FigureMisuse(Exception):
    """A figure body saved, showed or made a figure itself (FI does that)."""


def _misuse_text(name: str, what: str) -> str:
    return ("`%s` tried to %s itself; FI creates the figure, saves it and closes it. Draw only on the axes the function is given "
            "(`fig.axes`)." % (name, what))


@contextlib.contextmanager
def _guard(name: str, plt: Any):
    """While a body runs, saving, showing and making figures raise ``FigureMisuse`` naming what the body did; what it made
    anyway (a figure made through a name bound before the guard) is closed afterwards and counted. Yields the list of what the
    body did. Patches are made on matplotlib's classes and ``pyplot`` and put back as they were (the recorder's ``savefig``
    of the house style included) when the body ends."""
    from matplotlib.backend_bases import FigureCanvasBase
    from matplotlib.figure import Figure

    did: list[str] = []

    def refuse(what: str, original=None):
        def blocked(*args, **kwargs):
            if original is not None:  # pyplot.sca and the like name a figure that is already open: that is not making one
                num = args[0] if args else kwargs.get("num")
                if (isinstance(num, Figure) and num.number in plt.get_fignums()) or (isinstance(num, int) and num in plt.get_fignums()):
                    return original(*args, **kwargs)
            if what not in did:
                did.append(what)
            raise FigureMisuse(_misuse_text(name, what))
        return blocked

    targets = [(Figure, "savefig", "save a figure"), (Figure, "show", "show a figure"),
               (FigureCanvasBase, "print_figure", "save a figure"),
               (plt, "savefig", "save a figure"), (plt, "show", "show a figure"), (plt, "figure", "make a figure"),
               (plt, "subplots", "make a figure"), (plt, "close", "close a figure")]
    saved = [(owner, attr, getattr(owner, attr)) for owner, attr, _ in targets]
    before = set(plt.get_fignums())
    for owner, attr, what in targets:
        setattr(owner, attr, refuse(what, getattr(owner, attr) if (owner, attr) == (plt, "figure") else None))
    try:
        yield did
    finally:
        for owner, attr, original in saved:
            setattr(owner, attr, original)
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
            if "make a figure" not in did:
                did.append("make a figure")


# ---- a declared figure ------------------------------------------------------------------------------------------------------
def _pyplot():
    import matplotlib
    try:
        matplotlib.use("Agg", force=True)
    except Exception:
        pass
    import matplotlib.pyplot as plt
    return plt


def _new_figure(panels: int):
    """A figure of ``panels`` axes at the house style's size (one row up to two panels, then two columns)."""
    plt = _pyplot()
    panels = max(1, int(panels or 1))
    columns = panels if panels <= 2 else 2
    rows = int(math.ceil(panels / columns))
    width, height = plt.rcParams["figure.figsize"]
    fig, axes = plt.subplots(rows, columns, figsize=(width * (1 if columns == 1 else 1.5), height * rows), squeeze=False,
                             layout="constrained")  # the layout makes room for each panel's labels, titles and the legend
    flat = list(axes.flat)
    for extra in flat[panels:]:
        extra.set_visible(False)
    return plt, fig, flat[:panels]


def _last_frame(text: str) -> str:
    """``derive.py line N`` of the last frame of a traceback that is in the model's body, else the last frame there is."""
    frames = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("File ")]
    mine = [f for f in frames if "derive.py" in f]
    pick = (mine or frames or [""])[-1]
    try:
        path = pick.split('"')[1]
        line = pick.split("line ")[1].split(",")[0]
        return "%s line %s" % (os.path.basename(path), line)
    except IndexError:
        return pick


def _library_note(err: BaseException) -> str:
    """``; raised in a library (<file> line <n>)`` when the innermost frame of the error is in a library (site-packages or the
    standard library), not in the study's own code: what it raised is then not the figure's own statement (the gate reads this
    sentence, core/pipeline_gate.py ``LIBRARY_MARK``); empty otherwise."""
    tb = traceback.extract_tb(err.__traceback__)
    path = os.path.normcase(os.path.abspath(tb[-1].filename)).replace("\\", "/") if tb else ""
    stdlib = os.path.normcase(os.path.dirname(os.path.abspath(os.__file__))).replace("\\", "/")
    if path and ("/site-packages/" in path or "/dist-packages/" in path or path.startswith(stdlib + "/")):
        return "; raised in a library (%s line %d)" % (os.path.basename(path), tb[-1].lineno)
    return ""


def _outcome(fid: str, file: str, status: str, why: str = "") -> dict[str, Any]:
    said = {"ok": "Figure `%s` was drawn (%s)." % (fid, file),
            "not_written": "Figure `%s` was not drawn: its `figure_%s` is not written yet." % (fid, fid),
            "failed": "Figure `%s` was not drawn: %s" % (fid, why),
            "refused": "Figure `%s` was not drawn: %s" % (fid, why)}.get(status, why)
    return {"id": fid, "file": file, "status": status, "why": why, "said": said}


def _remove(out_dir: str, file: str) -> None:
    """The file of an earlier run goes first: a figure that is not drawn now must not leave the old one for the paper."""
    try:
        os.remove(os.path.join(out_dir, file))
    except OSError:
        pass


def _empty_panels(axes: list[Any]) -> list[int]:
    return [i + 1 for i, a in enumerate(axes) if a.get_visible() and not (a.has_data() or a.texts)]


def _folder(out_dir: str) -> dict[str, tuple[int, int]]:
    """Every file in the figure folder with its time and size: what a body must leave as it found it."""
    seen = {}
    try:
        for entry in os.scandir(out_dir):
            if entry.is_file():
                info = entry.stat()
                seen[entry.name] = (info.st_mtime_ns, info.st_size)
    except OSError:
        pass
    return seen


def _last_read_error(table: Any, shows: Any = None) -> tuple[str, str]:
    """The most recent exception a read of the table raised: ``(what, which results can be read)``. An ``UnknownResult`` keeps the
    id that was read (``g_lo`` is not a result the plan declares) and, apart from it, the ids the plan declares, so a repair
    knows which name to change. A ``ValueError`` or ``KeyError`` of a read names a result in its text: only the type is kept. The head of
    an ``UnknownResult`` echoes the id the body typed, so it stays capped; FI's own text (the list of results, any other error) is
    never cut: a note shortened mid-sentence left a repair without the form it needed."""
    errors = getattr(table, "last_error", None)
    last = list(errors.values())[-1] if isinstance(errors, dict) and errors else ""
    if last.startswith("UnknownResult"):
        kind, _colon, said = last.partition(": ")
        said = said[1:-1] if len(said) > 1 and said[0] == said[-1] and said[0] in "'\"" else said  # a KeyError shows its text quoted
        head, tail = (re.split(r"; the (?:declared results|results with one) are: ", said, maxsplit=1) + [""])[:2]  # FI's own message
        if isinstance(shows, (list, tuple)):  # the model is handed the ids of the figure's own ``shows`` only
            tail = ", ".join(i.strip() for i in tail.split(",") if i.strip() in {str(r) for r in shows})
        return f"{kind}: {head.strip()[:600]}", ("The results that can be read: %s." % tail.strip()) if tail.strip() else ""
    if last.startswith(("ValueError", "KeyError")):
        return last.split(":", 1)[0], ""
    return last, ""  # FI's own message is never cut: a repair is written from it


def _read_forms(spec: dict[str, Any], table: Any) -> str:
    """How each result the figure ``shows`` is read from the table, one line each, from the table's own record of the results
    (``Table.keys`` and ``Table.per_level``, which every frame's table has); empty when the figure shows nothing or the table does
    not say. These lines are FI's own words and are never shortened: they are what a repair needs when a body read a result the
    wrong way."""
    shows = spec.get("shows")
    if not isinstance(shows, (list, tuple)) or not callable(getattr(table, "per_level", None)) or not callable(getattr(table, "keys", None)):
        return ""
    try:
        keys = list(table.keys())
    except Exception:  # noqa: BLE001 -- a table that cannot say is not a reason to lose the original error
        return ""
    lines = []
    # Probing the table for a form must not change what it records of the body's own reads.
    saved = (list(getattr(table, "served", []) or []), set(getattr(table, "gave_values", set()) or ()),
             dict(getattr(table, "last_error", {}) or {}))
    try:
        for rid in shows:
            name, levels = str(rid), []
            for key in keys[:200]:
                try:
                    levels = [str(t) for t in table.per_level(name, key)]
                except Exception:  # noqa: BLE001
                    levels = []
                if levels:
                    break
            if levels:
                lines.append("- `%s` is recorded for each value compared inside the runs (%s), not once for a setting: read it with "
                             "`table.level_rows(%r, key)` (the record key, the value and the trials' values of each) or "
                             "`table.level_means(%r, key)`; `table.values` does not read it." % (name, ", ".join(levels), name, name))
            elif _has(table, keys, "n", name):
                lines.append("- `%s` is recorded once for each setting: read it with `table.values(%r, key)`, `table.mean(%r, key)` or "
                             "`table.trials(%r, key)`, with `key` one of `table.keys()`." % (name, name, name, name))
            elif _has(table, keys, "reference", name):
                lines.append("- `%s` is a reference value FI works out from the plan, not a recorded result: read it with "
                             "`table.reference(%r, key)`, with `key` one of `table.keys()`." % (name, name))
    finally:
        if hasattr(table, "served"):
            table.served[:] = saved[0]
        if isinstance(getattr(table, "gave_values", None), set):
            table.gave_values.clear()
            table.gave_values.update(saved[1])
        if isinstance(getattr(table, "last_error", None), dict):
            table.last_error.clear()
            table.last_error.update(saved[2])
    return ("How the results this figure shows are read:\n" + "\n".join(lines)) if lines else ""


def _has(table: Any, keys: list[Any], read: str, name: str) -> bool:
    """Whether read ``read`` (``n`` or ``reference``) of ``name`` returns something for some setting."""
    fn = getattr(table, read, None)
    if not callable(fn):
        return False
    for key in keys[:200]:
        try:
            got = fn(name, key)
        except Exception:  # noqa: BLE001
            continue
        if got:
            return True
    return False


def _with_forms(why: str, spec: dict[str, Any], table: Any) -> str:
    forms = _read_forms(spec, table)
    return why + ("\n" + forms if forms and forms not in why else "")


def _drew_nothing(spec: dict[str, Any], table: Any) -> str:
    """Why a figure drew nothing from the trial record (``""`` when some read of a result gave data, or when the table does not
    record its reads). FI's table notes each read that returned data, so this reads no text of the body. When the last read
    was of an id the plan does not declare, the id and the declared ones are said, on a line of their own (a line that names a
    quantity a run left out is taken out of what a model reads, and the first line must survive that)."""
    gave = getattr(table, "gave_values", None)
    shows = spec.get("shows")
    if not isinstance(gave, (set, frozenset)) or gave or not shows or not isinstance(shows, (list, tuple)):
        return ""  # a figure that declares no result draws what it says it draws (a layout, a reference curve): not checked
    text = "`figure_%s` drew nothing from the trial record: no read of a result returned a value." % spec.get("id")
    err, readable = _last_read_error(table, shows)
    return _with_forms(text + (" The last read raised %s." % err.rstrip(".") if err else "") + ("\n" + readable if readable else ""), spec, table)


def _declared_record(spec: dict[str, Any], table: Any, out_dir: str, file: str, summary: dict[str, Any] | None = None,
                     derived: Any = None) -> dict[str, Any]:
    """What the figure was declared to show next to what its body drew, from the table's own tracking of the reads that gave
    values (``Table.gave_values``): ``{"shows", "drawn", "not_drawn", "labels"}``, the labels being the plan's own for each
    declared result. It is added to the figure's record (``FI_FIGURE_RECORDS/<stem>.json``, written when the figure was saved)
    so the caption is written from it and not from the words the body typed on an axis. A figure drawn through FI's calls adds
    ``calls`` (how many series, bands, reference lines and notes were drawn) and ``raw_panels`` (the panels drawn outside the
    calls); ``summary`` is that. Empty when the figure declares no result and was not drawn through the calls, or the table does
    not track its reads."""
    shows, gave = spec.get("shows"), getattr(table, "gave_values", None)
    got: dict[str, Any] = {}
    if isinstance(shows, (list, tuple)) and shows and isinstance(gave, (set, frozenset)):
        ids = [str(r) for r in shows]
        labels = spec.get("result_labels") if isinstance(spec.get("result_labels"), dict) else {}
        got = {"shows": ids, "drawn": [r for r in ids if r in gave], "not_drawn": [r for r in ids if r not in gave],
               "labels": {r: str(labels[r]) for r in ids if labels.get(r)}}
        none = _no_value(table, got["not_drawn"], derived)
        if none:  # in the record the paper side reads too, not only in the outcome
            got["no_value"] = none
    if summary:
        got = dict(got, calls=summary["calls"], raw_panels=summary["raw_panels"])
    if not got:
        return {}
    folder = os.environ.get("FI_FIGURE_RECORDS")
    if folder:
        path = os.path.join(folder, os.path.splitext(file)[0] + ".json")
        try:
            with open(path, encoding="utf-8") as handle:
                record = json.load(handle)
            if isinstance(record, dict):
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(dict(record, declared=got), handle)
        except (OSError, ValueError):
            pass  # a figure saved without the recorder has no record to add to; the outcome still carries it
    return got


class _BodyReads:
    """The table as a figure is given it (the body's argument and ``fig.table``): every attribute and call is the table's
    own, and each read of a result at a setting by the body is kept (``_fi_read_at``: result id -> the setting keys it
    read it at), so FI words the figure from the rows its body read, not from every row of the study, nor from the rows
    FI's own check of the drawn values looked at (a read from the drawing calls' file, :data:`_FRAME_FILES`, is not kept)."""

    #: The reads of one result at one setting (``name, key``), of two results at one setting (``name_a, name_b, key``) and
    #: of the levels of a factor of one result at one setting (``name, factor, key``).
    ONE = frozenset({"values", "trials", "sd", "quantile", "n", "mean", "interval", "coverage", "bias", "bias_dropped",
                     "level_means", "level_rows", "per_level", "undefined", "levels"})
    TWO = frozenset({"paired", "correlation"})
    _NAMES = ("name", "name_a", "name_b")

    def __init__(self, table: Any) -> None:
        object.__setattr__(self, "_fi_table", table)
        object.__setattr__(self, "_fi_read_at", {})

    def __getattr__(self, name: str) -> Any:
        got = getattr(self._fi_table, name)
        if not callable(got) or name not in self.ONE | self.TWO:
            return got
        at = self._fi_read_at
        two = name in self.TWO
        params = ("name_a", "name_b", "key") if two else ("name", "factor", "key") if name == "levels" else ("name", "key")

        def read(*args: Any, **kwargs: Any) -> Any:
            caller = os.path.basename(sys._getframe(1).f_code.co_filename)
            # A read by keyword is a read like a positional one. The table's reads are wrapped (``*args``), so the signature
            # cannot name the arguments: they are named here, in the order the table's reads take them.
            bound = dict(zip(params, args))
            bound.update(kwargs)
            names, key = [bound[n] for n in self._NAMES if n in bound], bound.get("key")
            if key is not None and caller not in _FRAME_FILES:
                for one in names:
                    at.setdefault(str(one), set()).add(str(key))
            return got(*args, **kwargs)

        return read

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._fi_table, name, value)


#: The files of FI's drawing calls (``core/frame_figure.py``, carried as ``code/fi_figure_calls.py``): their reads of the
#: table check the drawn values, and are no read of the figure's.
_FRAME_FILES = frozenset({"frame_figure.py", "fi_figure_calls.py"})


def _draw_one(spec: dict[str, Any], body: Any, table: Any, out_dir: str, plan: dict[str, Any] | None = None,
              derived: Any = None) -> dict[str, Any]:
    """Draw one declared figure. A fault of the model's body is ``failed`` / ``refused`` (its repair); a fault of FI's own lines
    (making the figure, handing it over, the folder) is ``fi_fault`` and is never sent to the model."""
    fid, file = str(spec.get("id")), str(spec.get("file") or "%s.png" % spec.get("id"))
    plt = fig = None
    reads = _BodyReads(table) if table is not None else None  # the rows the body reads: the words of which design they are at
    try:
        _remove(out_dir, file)
        _remove_calls(file)  # the call record of an earlier run goes with its figure
        if body is None:
            return _outcome(fid, file, "not_written")
        name = getattr(body, "__name__", "figure_%s" % fid)
        plt, fig, axes = _new_figure(spec.get("panels") or 1)
        handle = _figure_handle(axes, spec, file, plan, reads if reads is not None else table)
        if _has_calls(handle):
            handle.fig = fig  # the drawing calls clear a title the body put over the figure
        reset = getattr(table, "reset_reads", None)
        if callable(reset):
            reset()  # what the reads of this one body give is recorded from here
        plt.sca(axes[0])  # a body that draws with the bare pyplot calls still draws on its first axes
        os.makedirs(out_dir, exist_ok=True)
        folder = _folder(out_dir)
    except Exception as err:
        if plt is not None and fig is not None:
            plt.close(fig)
        return _outcome(fid, file, "fi_fault", "FI could not make the figure `%s` (%s: %s)." % (fid, type(err).__name__, err))
    did: list[str] = []
    try:
        try:
            with _guard(name, plt) as did:
                body(handle, reads if reads is not None else table)
        except FigureMisuse as err:
            return _outcome(fid, file, "refused", str(err))
        except Exception as err:
            if type(err).__name__ == "NotYet":
                return _outcome(fid, file, "not_written")
            if did:
                return _outcome(fid, file, "refused", _misuse_text(name, did[0]))
            where = _last_frame(traceback.format_exc()) + _library_note(err)
            return _outcome(fid, file, "failed", _with_forms(
                "`figure_%s` stopped with %s: %s (%s)." % (fid, type(err).__name__, err, where), spec, table))
        if did:
            return _outcome(fid, file, "refused", _misuse_text(name, did[0]))
        after = _folder(out_dir)
        wrote = sorted(n for n, v in after.items() if folder.get(n) != v)
        if wrote:  # a body that reached a way of saving the guard does not know: whatever it wrote is removed
            for n in wrote:
                _remove(out_dir, n)
            return _outcome(fid, file, "refused", "`%s` wrote %s itself; FI creates the figure, saves it and closes it. Draw only on "
                            "the axes the function is given (`fig.axes`)." % (name, ", ".join(wrote)))
        calls = _has_calls(handle)
        left_out = list((handle.record().get("removed") or []) if calls else [])  # lines left out in the last run
        emptied = {r.get("panel") for r in left_out if isinstance(r, dict)}
        empty = _empty_panels(axes)
        if empty and (len(empty) == len(axes) or not set(empty) <= emptied):
            # a series FI compared with its record and found to be something else is not drawn: the repair is told which
            why = [str(e.get("reason")) for p in ((handle.record().get("panels") or []) if calls else [])
                   if isinstance(p, dict) and p.get("panel") in empty
                   for e in p.get("left_out") or [] if isinstance(e, dict) and e.get("reason")]
            text = "`figure_%s` drew nothing on panel %s." % (fid, " and ".join(map(str, empty)))
            if why:
                text += " FI left out what it drew there: %s." % "; ".join(dict.fromkeys(why))
            return dict(_outcome(fid, file, "failed", _with_forms(text, spec, table)),
                        **({"removed": left_out} if left_out else {}))
        none_drawn = _drew_nothing(spec, table)
        if none_drawn:
            return _outcome(fid, file, "failed", none_drawn)
        if calls:  # a quest on the frame with the drawing calls: what was drawn outside them is marked, FI writes the words
            fault = _audit(handle, fig, axes)
            if fault:
                return _outcome(fid, file, "fi_fault", "FI's record of the calls of figure `%s` and the calls it kept disagree: %s." % (fid, fault))
            add_references = getattr(handle, "add_plan_references", None)  # the plan's reference lines the body left out
            if callable(add_references):
                add_references()
            labels = _design_labels(plan or {}, reads._fi_read_at if reads is not None else None)
            handle.finish(labels, (plan or {}).get("result_info") or {},
                          {k: (plan or {}).get(k + "_scale") for k in ("x", "y")})
        panel_record = _set_panel_titles(handle, axes, spec.get("labels") or {})
        try:
            fig.savefig(os.path.join(out_dir, file))  # the recorder of the house style notes what the figure draws
        except Exception as err:
            return _outcome(fid, file, "failed", "`figure_%s` drew something that cannot be saved (%s: %s)." % (fid, type(err).__name__, err))
        summary: dict[str, Any] = {}
        removed: list[Any] = []
        if calls:
            _write_calls(handle, file)
            drawn = handle.record()
            summary = _calls_summary(drawn)
            removed = list(drawn.get("removed") or [])  # lines left out in the last run: FI could not say what they are
        declared = _declared_record(spec, table, out_dir, file, summary, derived)
        done = dict(_outcome(fid, file, "ok"), panels=panel_record, **({"declared": declared} if declared else {}),
                    **({"removed": removed} if removed else {}))
        if declared.get("no_value"):
            done["said"] = _partly_said(fid, file, declared["no_value"])
        if summary:
            done["note"] = _checked_line(fid, summary)
        return done
    except Exception as err:
        return _outcome(fid, file, "fi_fault", "FI stopped while drawing the figure `%s` (%s: %s)." % (fid, type(err).__name__, err))
    finally:
        plt.close(fig)


def _figure_handle(axes: list[Any], spec: dict[str, Any], file: str, plan: dict[str, Any] | None = None, table: Any = None) -> Any:
    """What the body is given: the frame's ``Figure`` when it is carried beside this file, else a plain holder. A frame with the
    drawing calls (version 5) is also given what the calls check against, all of it from FI's own records (``plan``, see
    ``_plan_for``, and the ``table`` of the run); an older frame's ``Figure`` takes none of it and is built as before."""
    try:
        from fi_frame import Figure  # the frame's runtime, written beside this file in the quest's code folder
    except ImportError:
        class Figure:  # type: ignore[no-redef]
            def __init__(self, axes, x=None, series=None, shows=None, file=None):
                self.axes, self.x, self.series, self.shows, self.file = list(axes), x, series, shows, file
    given: dict[str, Any] = {}
    try:
        takes = set(inspect.signature(Figure).parameters)
    except (TypeError, ValueError):
        takes = set()
    if "series_ids" in takes:
        plan = plan or {}
        given = {"table": table, "settings": plan.get("settings"), "series_ids": plan.get("series_ids"),
                 "references": plan.get("references"), "labels": plan.get("labels"), "fallback": plan.get("fallback", False),
                 "derived_ids": plan.get("derived_ids")}
        if "reference_kinds" in takes:
            given["reference_kinds"] = plan.get("reference_kinds")
    handle = Figure(axes, x=spec.get("x"), series=spec.get("series"), shows=spec.get("shows"), file=file, **given)
    handle.axes = _Panels(handle.axes, str(spec.get("id")))
    handle.declared = {}
    handle.panel = _panel_declarer(handle, spec.get("settings") or {})
    return handle


class _Panels(list):
    """``fig.axes``: the axes FI made, one for each panel of the declared figure. A place past the last panel raises an
    ``IndexError`` that says how many panels FI made, so the body is repaired from the count and not from a bare index."""

    def __init__(self, axes: Any, figure: str):
        super().__init__(axes)
        self.figure = figure

    def __getitem__(self, index: Any) -> Any:
        try:
            return super().__getitem__(index)
        except IndexError:
            if not isinstance(index, int):
                raise
            advice = (", and put several settings, series or results on one axes as lines" if len(self) == 1 else "")
            raise IndexError("`fig.axes[%d]`: FI made %d panel(s) for `figure_%s` (the plan's count), so `fig.axes` holds the axes "
                             "0 to %d; draw on those%s" % (index, len(self), self.figure, len(self) - 1, advice)) from None


class UnknownSetting(KeyError):
    """A panel declared for a setting the study does not vary, or a value it does not take."""


def _panel_declarer(handle: Any, allowed: dict[str, Any]):
    """``fig.panel(which, **settings)``: say which setting a panel shows (``which`` is the panel's place in ``fig.axes``, or the
    axes). FI then writes the panel's title. A setting the plan does not vary, or a value outside its declared values, raises
    ``UnknownSetting`` naming what may be used (``allowed`` is empty for a plan that did not record its settings: not checked)."""
    def panel(which: Any, **settings: Any) -> None:
        index = which if isinstance(which, int) else handle.axes.index(which)
        if not 0 <= index < len(handle.axes):
            raise IndexError("panel %r: this figure has %d panel(s)" % (which, len(handle.axes)))
        calls = _has_calls(handle)  # on the drawing calls' frame the check is closed: the plan's settings and values only
        if not calls:  # an older frame: as it always was
            for name, value in settings.items():
                if allowed and (name not in allowed or value not in allowed[name]):
                    raise UnknownSetting(_not_a_setting(index, name, value, allowed))
            handle.declared[index] = dict(settings)
            return
        held: dict[str, Any] = {}
        for name, value in settings.items():
            found = _in_grid(value, allowed.get(name)) if name in allowed else _NOT_IN
            if found is _NOT_IN:
                raise UnknownSetting(_not_a_setting(index, name, value, allowed))
            held[name] = found  # the plan's own value, not the body's object
        record = handle._panel(index)[1]  # the call record keeps which setting the panel holds; `finish` writes the title from it
        if record.get("hold") not in (None, held):  # also a bare fig.panel(i) after a hold
            raise ValueError("panel %d was already declared to show %s; one panel shows one setting, so declare it once" %
                             (index, ", ".join("%s = %s" % kv for kv in record["hold"].items())))
        if held:
            record["hold"] = held
        handle.declared[index] = dict(held)
    return panel


def _not_a_setting(index: int, name: str, value: Any, allowed: dict[str, Any]) -> str:
    return ("panel %d: `%s = %s` is not a setting this study varies; the settings and values a panel may use are: %s"
            % (index, name, value, "; ".join("%s = %s" % (k, ", ".join(map(str, v))) for k, v in allowed.items()) or "none"))


_NOT_IN = object()


def _in_grid(value: Any, grid: Any) -> Any:
    """The plan's own value in ``grid`` that ``value`` equals, else ``_NOT_IN``. Numbers match by value (``1`` and ``1.0``
    match), a bool matches only a bool, and a string only a string."""
    value = _plain(value)

    def kind(v: Any) -> str:
        return "b" if isinstance(v, bool) else "n" if isinstance(v, numbers.Real) else "s" if isinstance(v, str) else "?"

    for item in grid or []:
        if kind(item) == kind(value) != "?" and item == value:
            return item
    return _NOT_IN


def _plain(value: Any) -> Any:
    """A setting's value as a plain number or text (a numpy scalar is unwrapped), so the call record can be written."""
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def _panel_title(settings: dict[str, Any], labels: dict[str, Any]) -> str:
    """The title FI writes for a panel from the settings the body declared for it: ``label = value``, the label the plan
    gives the setting, else its name."""
    return ", ".join("%s = %s" % (labels.get(k) or k, "%.4g" % v if isinstance(v, float) else v) for k, v in settings.items())


def _set_panel_titles(handle: Any, axes: list[Any], labels: dict[str, Any]) -> list[dict[str, Any]]:
    """Give each panel the body declared its settings for FI's title in place of whatever the body typed there (the body's
    title can name a line the panel does not draw); a panel it declared nothing for keeps the body's own. Returns the record."""
    record = []
    for index, settings in sorted((getattr(handle, "declared", None) or {}).items()):
        if not isinstance(index, int) or not 0 <= index < len(axes) or not isinstance(settings, dict) or not settings:
            continue
        rec = handle._panel(index)[1] if _has_calls(handle) else None
        if rec is not None and not rec["raw"]:
            record.append({"panel": index + 1, "settings": settings, "title": " ".join(axes[index].get_title().split())})  # `finish` wrote it
            continue
        title = handle._hold_title(rec) if rec is not None and rec.get("hold") else _panel_title(settings, labels)
        for loc in ("left", "center", "right"):
            axes[index].set_title("", loc=loc)
        axes[index].set_title(title)
        record.append({"panel": index + 1, "settings": settings, "title": title})
    return record


# ---- the drawing calls: the plan they check against, the custom-drawing mark, the call record ---------------------------------
def _number_text(number: Any) -> str:
    """A plan number as a person writes it: 200, 0.05, 6.283."""
    value = float(number)
    return str(int(value)) if value.is_integer() and abs(value) < 1e15 else "%.4g" % value


def _from(namespace: Any, name: str, default: Any) -> Any:
    got = namespace.get(name) if isinstance(namespace, dict) else getattr(namespace, name, None)
    return default if got is None else got


def _plan_for(spec: dict[str, Any], namespace: Any, table: Any) -> dict[str, Any]:
    """What the drawing calls of one figure check against, read from FI's own records and never from the body: the study's
    settings (the names its trial cells carry, what each run compares, what a sub-study holds), the ids a series may name (the
    figure's own series and the values the study compares), the plan's references that hold one number at every setting, the
    plan's words for ids, whether FI drew the figure itself, and the quantities the study derives. Whatever a record does not
    hold is left out: a call then checks against less and says what is missing."""
    compared = _from(namespace, "COMPARED", {})
    compared = compared if isinstance(compared, dict) else {}
    parts = _from(namespace, "PARTS", {})
    settings: list[str] = []

    def add(name: Any) -> None:
        if isinstance(name, str) and name and name not in settings:
            settings.append(name)

    keys: list[Any] = []
    try:
        keys = list(table.keys()) if table is not None else []
    except Exception:  # noqa: BLE001 -- a table that cannot list its settings has none to offer
        pass
    for key in keys:
        try:
            for name in (table.setting(key) or {}):
                add(name)
        except Exception:  # noqa: BLE001
            continue
    held_by_parts = [n for hold in (parts.values() if isinstance(parts, dict) else []) if isinstance(hold, dict) for n in hold]
    for name in list(compared) + held_by_parts + list(spec.get("settings") or {}):
        add(name)
    series_ids: list[str] = []
    own = spec.get("series")
    for item in ([own] if isinstance(own, str) else list(own) if isinstance(own, (list, tuple)) else []):
        if isinstance(item, str) and item not in series_ids:
            series_ids.append(item)
    for values in compared.values():
        for value in (values if isinstance(values, (list, tuple)) else []):
            if str(value) not in series_ids:
                series_ids.append(str(value))
    results = spec.get("result_labels") if isinstance(spec.get("result_labels"), dict) else {}
    info = spec.get("result_info") if isinstance(spec.get("result_info"), dict) else {}
    named = {str(k): v["label"] for k, v in info.items() if isinstance(v, dict) and v.get("label")}
    labels: dict[str, Any] = {str(k): str(v) for k, v in {**named, **(spec.get("labels") or {}), **results}.items() if v}
    references: dict[str, Any] = {}
    held = getattr(table, "_references", None)  # read only: Table.reference() would also count the result as read
    for ident, per_setting in (held.items() if isinstance(held, dict) else []):
        numbers = {float(v) for v in (per_setting.values() if isinstance(per_setting, dict) else []) if _number(v)}
        if len(numbers) == 1:  # a reference that differs by setting is not one line
            references[str(ident)] = {"value": next(iter(numbers)), "label": labels.get(str(ident), str(ident))}
    limits = getattr(table, "_thresholds", None)  # the run's record of the plan's thresholds (nominal levels, pass/fail limits)
    for ident, number in (limits.items() if isinstance(limits, dict) else []):
        # a threshold of the plan (a significance level, a coverage target) is a line a figure may draw, named by the plan's key
        if str(ident) not in references and _number(number) and not isinstance(number, bool):
            references[str(ident)] = {"value": float(number), "label": "%s = %s" % (ident, _number_text(number)), "fixed": True}
    nominal = spec.get("nominal") if isinstance(spec.get("nominal"), dict) else {}
    held_numbers = [float(r["value"]) for r in references.values() if _number(r.get("value"))]
    for ident, level in nominal.items():
        # the level the plan declares for a result's interval (``known_value.level``) is a line a figure may draw too, one for each result
        # the figure draws and named by it; it is offered only while no reference or threshold of the plan already holds that number
        if not _number(level) or isinstance(level, bool) or any(abs(v - float(level)) <= 1e-12 for v in held_numbers):
            continue
        references["%s_nominal" % ident] = {"value": float(level), "fixed": True,
                                            "label": "Nominal level of %s = %s" % (labels.get(str(ident), str(ident)), _number_text(level))}
    # Which design the rows ran at (FI's record of the trials, ``design_from``), for each result the search watches: the
    # words go after its axis and legend label when the figure is finished (:func:`_design_labels`), from the rows the
    # figure read, so they are never worked out from rows it did not draw.
    key_of = getattr(table, "_key_of", None)
    design: dict[str, list[Any]] = {}
    for c in (getattr(table, "_cells", None) or []):
        entry = c.get("design_from") if isinstance(c, dict) and c.get("level") is None else None
        if isinstance(entry, dict):
            key = key_of(c) if callable(key_of) else c.get("key")
            for name in entry.get("results") or ():
                design.setdefault(str(name), []).append((str(key), entry))
    derived = _from(namespace, "DERIVED", {})
    declared_refs = _from(namespace, "REFERENCES", {})
    kinds = {str(k): str(v["kind"]) for k, v in (declared_refs.items() if isinstance(declared_refs, dict) else [])
             if isinstance(v, dict) and v.get("kind")}  # the plan's kind of each reference: names FI's line for it
    return {"settings": settings, "series_ids": series_ids, "references": references, "labels": labels,
            "result_info": info, "reference_kinds": kinds, "design": design,
            **{k: spec[k] for k in ("x_scale", "y_scale") if spec.get(k) in ("linear", "log")},
            "fallback": bool(spec.get("fallback")), "derived_ids": [str(k) for k in derived] if isinstance(derived, dict) else []}


def _design_labels(plan: dict[str, Any], read: dict[str, Any] | None = None) -> dict[str, Any]:
    """The plan's labels with FI's words of which design the rows ran at after the label of each result the search watches
    (``plan["design"]``, :func:`design_says`): from the rows the figure's body read of it (``read``: result id -> setting
    keys, :class:`_BodyReads`), else, when it read none of them, every row of the study. The label is the plan's, else the
    short form of its description, else "value", with its unit, as the frame names an axis; the id is never a label."""
    labels = dict(plan.get("labels") or {})
    info = plan.get("result_info") or {}
    for ident, rows in (plan.get("design") or {}).items():
        seen = (read or {}).get(ident)
        drawn = [entry for key, entry in rows if key in seen] if seen else []
        drawn = drawn or [entry for _key, entry in rows]  # read at no row of the record: every row of the study
        said = design_says(drawn)
        if not said:
            continue
        about = info.get(ident) if isinstance(info.get(ident), dict) else {}
        plain = str(labels.get(ident) or _short(about.get("description")) or "value")
        unit = about.get("unit")
        if unit and str(unit) not in plain:
            plain = "%s (%s)" % (plain, unit)
        labels[ident] = "%s, %s" % (plain, said)
    return labels


def _short(description: Any) -> str:
    """A short form of a plan description, as the frame names an axis (``core/frame_figure.py`` ``_short``, held equal to it
    by the tests): up to its first stop, colon, semicolon or bracket, at most 48 characters."""
    text = str(description or "").strip()
    for stop in (".", ";", ":", "(", "\n"):
        text = text.split(stop)[0]
    text = text.strip(" ,")
    if len(text) > 48:
        text = text[:48].rsplit(" ", 1)[0].rstrip(" ,")
    return text[:1].upper() + text[1:]


def _has_calls(handle: Any) -> bool:
    """True for the frame's ``Figure`` with the drawing calls (version 5). An older frame's, and the plain holder, have none, and
    a quest on them gets no call record (the legacy path)."""
    try:
        return all(callable(getattr(handle, name)) for name in ("finish", "record", "write", "_panel"))
    except Exception:  # noqa: BLE001 -- the frame says a missing file by raising on any call name
        return False


def _records_folder() -> str:
    return os.environ.get("FI_FIGURE_RECORDS") or ""


def _remove_calls(file: str) -> None:
    folder = _records_folder()
    if folder:
        try:
            os.remove(os.path.join(folder, os.path.splitext(file)[0] + ".calls.json"))
        except OSError:
            pass


#: The tick-label formatters matplotlib picks itself (and the one a category axis gets); a tick label under any other formatter
#: (a fixed list of words, a function) is text the body typed.
_AUTO_FORMATTERS = frozenset({"ScalarFormatter", "LogFormatter", "LogFormatterExponent", "LogFormatterMathtext",
                              "LogFormatterSciNotation", "LogitFormatter", "NullFormatter", "StrCategoryFormatter", "FiSlotFormatter"})


def _all_axes(fig: Any) -> tuple[list[Any], dict[int, Any]]:
    """Every axes of the figure, insets included, and the parent of each inset."""
    out: list[Any] = []
    parent: dict[int, Any] = {}
    stack = list(fig.get_axes())
    while stack:
        ax = stack.pop(0)
        if any(ax is seen for seen in out):
            continue
        out.append(ax)
        for child in getattr(ax, "child_axes", None) or []:
            parent[id(child)] = ax
            stack.append(child)
    return out, parent


def _panel_of(ax: Any, axes: list[Any], parent: dict[int, Any]) -> int | None:
    """The panel an axes belongs to: itself, the panel it is an inset of, or the panel it shares an axis with (a twin)."""
    while ax is not None:
        for i, panel in enumerate(axes):
            if ax is panel:
                return i
        for i, panel in enumerate(axes):
            if any(ax is other for group in (panel.get_shared_x_axes(), panel.get_shared_y_axes())
                                  for other in group.get_siblings(panel)):
                return i
        ax = parent.get(id(ax))
    return None


def _scaffolding(fig: Any, all_axes: list[Any], axes: list[Any], owner: dict[int, Any]) -> set[int]:
    """The ids of what matplotlib draws by itself and FI rewrites: the figure and axes backgrounds, spines, ticks and the tick
    labels of a default formatter, and, on a panel, the title, axis labels and legend (``Figure.finish`` writes those)."""
    ok = {id(fig), id(fig.patch)}
    for ax in all_axes:
        ok.update((id(ax), id(ax.patch)))
        ok.update(id(sp) for sp in ax.spines.values())
        is_panel = any(ax is p for p in axes)
        for axis in (ax.xaxis, ax.yaxis):
            ok.update((id(axis), id(axis.offsetText)))
            if is_panel:
                ok.add(id(axis.label))
            manual = {type(axis.get_major_formatter()).__name__, type(axis.get_minor_formatter()).__name__} - _AUTO_FORMATTERS
            for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
                ok.update((id(tick), id(tick.tick1line), id(tick.tick2line), id(tick.gridline)))
                owner.update({id(tick.label1): ax, id(tick.label2): ax})  # a tick label does not know its axes
                if not manual:
                    ok.update((id(tick.label1), id(tick.label2)))
        if is_panel:
            ok.update(id(t) for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)) if t is not None)
            legend = ax.get_legend()
            if legend is not None:
                ok.update(id(o) for o in [legend] + list(legend.findobj()))
    return ok


def _audit(handle: Any, fig: Any, axes: list[Any]) -> str:
    """After the body returned, before FI writes labels, legend and limits. Every visible artist of the figure that the drawing
    calls did not create (FI keeps their identities; a tag the body could set itself proves nothing) and that is not
    matplotlib's own scaffolding is the body's: the panel it sits on is a custom drawing, and one that sits on no panel (a
    ``fig.text``, ``fig.legend``, a suptitle, a colorbar) makes every panel one. A drawing call's own artist the body changed in
    any way (its data, transform, visibility, alpha, clip, path effects, z-order, or took it out) makes its panel one too.
    Returns a text only for FI's own inconsistency (the record and the calls it keeps disagree)."""

    owned = getattr(handle, "_fc_owned", None) or {}
    all_axes, parent = _all_axes(fig)
    where_is: dict[int, Any] = {}
    for ax in all_axes:  # a part of a table, a legend or a tick label may not know its axes: the axes it hangs from do
        for child in ax.get_children():
            for obj in child.findobj():
                where_is.setdefault(id(obj), ax)
    ok = _scaffolding(fig, all_axes, axes, where_is) | set(owned)
    seen: dict[int, Any] = {}
    for root in [fig] + all_axes:
        for obj in root.findobj():
            seen[id(obj)] = obj
    why: dict[Any, str] = {}
    for obj in seen.values():
        if id(obj) in ok or not obj.get_visible():
            continue
        text = hasattr(obj, "get_text")
        if text and not str(obj.get_text()).strip():
            continue
        home = where_is.get(id(obj)) or getattr(obj, "axes", None)
        where = _panel_of(home, axes, parent) if home is not None else None
        why.setdefault(where, "text placed outside FI's calls" if text else "drawn outside FI's calls")
    for i, ax in enumerate(axes):
        _ax, rec = handle._panel(i)
        extra = getattr(handle, "_fc_extra", {}).get(i) or {"series": [], "refs": []}
        if len(extra["series"]) != len(rec["series"]) or len(extra["refs"]) != len(rec["refs"]):
            return "panel %d: FI's record holds %d series and %d reference lines but the calls kept %d and %d" % (
                i + 1, len(rec["series"]), len(rec["refs"]), len(extra["series"]), len(extra["refs"]))
        if (getattr(handle, "_fc_latched", None) or {}).get(i):
            why.setdefault(i, handle._fc_latched[i])
    changed = getattr(handle, "changed_artists", None)
    if callable(changed):
        # every artist a call drew, compared with the whole state FI left it in (``FigureCalls._drawn_state``): any change the
        # body made, to any property, makes its panel a custom drawing
        for home, _art in changed():
            where = _panel_of(home, axes, parent) if home is not None else None
            why.setdefault(where, "drawing changed after FI's call")
    else:  # calls that keep no state of what they drew: FI cannot say the drawing is its own (fail closed)
        why.setdefault(None, "FI could not compare the drawing with its calls")
    for i in range(len(axes)):
        _ax, rec = handle._panel(i)
        reason = why.get(i) or why.get(None)
        if reason and not rec["raw"]:
            rec["raw"], rec["raw_reason"] = True, reason
    return ""


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _digit_texts(index: int, ax: Any, written: Any) -> list[str]:
    """The words a custom drawing prints that hold a digit, from the figure recorder (its title, labels, texts and legend
    entries), else read from the axes."""
    panel = written[index] if isinstance(written, list) and index < len(written) and isinstance(written[index], dict) else None
    if panel is not None:
        found = [panel.get("title"), panel.get("xlabel"), panel.get("ylabel")] + list(panel.get("texts") or [])
    else:
        found = [ax.get_title(), ax.get_xlabel(), ax.get_ylabel()] + [t.get_text() for t in ax.texts]
    out: list[str] = []
    for text in found:
        text = " ".join(str(text or "").split())
        if text and any(ch.isdigit() for ch in text) and text not in out:
            out.append(text)
    return out


def _write_calls(handle: Any, file: str) -> None:
    """Write ``<FI_FIGURE_RECORDS>/<stem>.calls.json`` after the figure was saved: what the calls drew, and for a custom drawing
    the digit-bearing words the recorder saw. Without a records folder there is nowhere to write."""
    folder = _records_folder()
    if not folder:
        return
    written = (_read_json(os.path.join(folder, os.path.splitext(file)[0] + ".json")) or {}).get("axes")
    for i, ax in enumerate(handle.axes):
        _ax, rec = handle._panel(i)
        if rec["raw"]:
            rec["texts_raw"] = _digit_texts(i, ax, written)
    handle.write(os.path.join(folder, file))


def _calls_summary(record: dict[str, Any]) -> dict[str, Any]:
    panels = record.get("panels") or []
    return {"calls": {"series": sum(len(p["series"]) for p in panels), "bands": sum(len(p["bands"]) for p in panels),
                      "refs": sum(len(p["refs"]) for p in panels), "notes": sum(len(p["notes"]) for p in panels)},
            "raw_panels": [p["panel"] for p in panels if p["raw"]], "panels": len(panels)}


def _checked_line(fid: str, summary: dict[str, Any]) -> str:
    """The line of the run log for one figure: how many panels FI checked and which are a custom drawing."""
    total, raw = summary["panels"], summary["raw_panels"]
    line = "figure %s: %d of %d panels checked by FI" % (fid, total - len(raw), total)
    if raw:
        line += ", panel%s %s %s a custom drawing" % ("s" if len(raw) > 1 else "", " and ".join(map(str, raw)), "are" if len(raw) > 1 else "is")
    return line


def run_figures(figures: list[dict[str, Any]], namespace: Any, table: Any, out_dir: str, records: Any = None) -> list[dict[str, Any]]:
    """Draw every declared figure from the body ``figure_<id>`` of ``namespace`` (a module, or a dict); a figure's failure is its
    own and the others are still drawn. ``records`` is FI's record of the quantities it derived (``derived.json``'s ``derived``):
    the table then serves each one derived for every setting by ``table.mean`` and the drawing calls compare a drawn derived
    quantity with it; without it (an older frame) a derived quantity is not compared, as before."""
    if records is not None and callable(getattr(table, "set_derived", None)):
        table.set_derived(records)
    out = []
    for spec in figures or []:
        name = "figure_%s" % spec.get("id")
        body = namespace.get(name) if isinstance(namespace, dict) else getattr(namespace, name, None)
        out.append(_draw_one(spec, body, table, out_dir, _plan_for(spec, namespace, table), records))
    return out


# ---- FI's own figures of a search ---------------------------------------------------------------------------------------------
def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fmt(value: Any) -> str:
    return "%.4g" % value if _number(value) else "none"


def level_key(level: Any) -> str:
    """A short text naming an alternative (the rule of ``optimise_search.level_key``)."""
    return json.dumps(level, sort_keys=True) if level else ""


def level_says(level: Any) -> str:
    """The alternative in words (the rule of ``optimise_search.level_says``): empty for no alternative."""
    return ", ".join("%s = %s" % (k, v) for k, v in level.items()) if isinstance(level, dict) else ""


def design_says(entries):
    """The words FI puts after the label of a result whose rows ran at the designs ``entries`` say (``design_from`` of
    each row): ``""`` when no row is at the starting design or at a best design found (a scan that maps the design, or
    code that read none of the design variables: the plan's label stands)."""
    got = [e for e in entries if isinstance(e, dict) and e.get("at") in ("start", "best")]
    start = [e for e in got if e["at"] == "start"]
    best = [e for e in got if e["at"] == "best"]
    # A row at the design FI's check reported (one the plan names, or another of the search's best designs) and a row at
    # its alternative's own best design found are named for what each is, so no label says one of them for both.
    reported = [e for e in best if e.get("named") or e.get("check_kept")]
    if start and best:
        what = ("best design found" if not reported else "design reported" if len(reported) == len(best) else
                "design reported or best design found")
        return f"{what} at {len(best)} setting{'' if len(best) == 1 else 's'}, starting design at {len(start)}"
    if best:
        named = {json.dumps(e.get("alternative") or {}, sort_keys=True) for e in best}
        if reported and len(reported) < len(best):
            mine = {json.dumps(e.get("alternative") or {}, sort_keys=True) for e in reported}
            own = {json.dumps(e.get("alternative") or {}, sort_keys=True) for e in best if e not in reported}
            alone = reported[0].get("alternative")
            name = level_says(alone) if len(mine) == 1 and not mine & own and isinstance(alone, dict) else ""
            return (f"at the design reported for {name} and at the best design found for the others" if name else
                    "at the design reported or the best design found, by alternative")
        what = ("the design reported (one the plan names)" if all(e.get("named") for e in best) else
                "the design reported" if reported else "the best design found")
        if len(named) > 1:
            return f"at {what} for each setting's alternative"
        name = level_says(best[0].get("alternative") or {}) if isinstance(best[0].get("alternative"), dict) else ""
        return f"at {what} for {name}" if name else f"at {what}"
    if start:
        whys = {str(e.get("why") or "") for e in start}
        if len(whys) > 1:
            return "at the starting design"
        return f"at the starting design ({whys.pop() or 'as the coarse scan ran it'})"
    return ""


def reported_design(check):
    """``(design, how)``: the design FI's check at finer settings reported when it is not the search's own pick, read
    from the check's record (``check``: the full record, ``needs/OPTIMUM_CHECK.json``, or its summary in
    ``results/best_design.json``, ``check``). ``how`` is ``"named"`` for a design the plan names (tested first: one that
    replaced the pick carries both flags) and ``"check"`` for another of the search's best designs the check kept; it is
    ``(None, None)`` when the check kept the search's pick, gave no design, or there is no check. The check's own flags
    decide it, never a comparison of designs here."""
    if not isinstance(check, dict):
        return None, None
    best = check.get("best") if isinstance(check.get("best"), dict) else check
    design = best.get("design")
    if not isinstance(design, dict):
        return None, None
    if best.get("reference"):
        return dict(design), "named"
    if best.get("replaces_search_best"):
        return dict(design), "check"
    return None, None


def _read_record(root: str) -> dict[str, Any]:
    """FI's record of the search: the best-design file (``{}`` when missing), the ledger's head line (the objective, with its
    direction) and the evaluations that gave an objective, kept light (the design of a row is kept for the scan only; a real
    ledger is large). ``search_settings``: the numerical settings a search call runs at (the head's). ``evaluated``: of each alternative, how many evaluations it had, failed ones too, and the number of the
    last; ``k``: which of its alternative's evaluations a row is."""
    best_path = os.path.join(root, os.environ.get("FI_BEST_DESIGN") or BEST_FILE)
    ledger_path = os.path.join(root, os.environ.get("FI_OPTIMISATION") or LEDGER_FILE)
    try:
        with open(best_path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        record = {}
    head: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    scan: list[dict[str, Any]] = []
    evaluated: dict[str, dict[str, Any]] = {}
    try:
        with open(ledger_path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                if row.get("event") == "search":
                    head = row
                    continue
                if row.get("event", "evaluation") != "evaluation" or row.get("stage") == "reference":
                    continue  # (reference: a design the plan names, evaluated beside the search, not part of its progress)
                key = level_key(row.get("level"))
                count = evaluated.get(key, {}).get("count", 0) + 1
                evaluated[key] = {"count": count, "last": row.get("n")}
                if row.get("status", "ok") != "ok" or not _number(row.get("objective")):
                    continue
                light = {"n": row.get("n"), "k": count, "objective": row["objective"], "start": row.get("start"), "stage": row.get("stage"),
                         "feasible": bool(row.get("feasible", True)), "level": row.get("level")}
                rows.append(light)
                if row.get("stage") == "scan":
                    scan.append(dict(light, design=row.get("design")))
    except OSError:
        pass
    record = record if isinstance(record, dict) else {}
    objective = record.get("objective") if isinstance(record.get("objective"), dict) else {}
    if not objective.get("direction") and isinstance(head.get("objective"), dict):
        objective = head["objective"]
    settings = head.get("search_settings") if isinstance(head.get("search_settings"), dict) else {}
    return {"record": record, "rows": rows, "scan": scan, "objective": objective, "evaluated": evaluated, "search_settings": settings}


def _best_so_far(rows: list[dict[str, Any]], sign: float, end: Any = None) -> list[tuple[float, float]]:
    """The best objective so far over ``rows`` by the rule FI's own search picks its best by (``optimise_search``: a row that
    succeeded and is feasible, the better objective, the earlier row on a tie): the points where it changed, and the last row
    so the line runs to the end (``end``: the number of the last evaluation when that one gave no objective). ``sign`` is 1 to
    minimise, -1 to maximise."""
    pts: list[tuple[float, float]] = []
    last = None
    for i, row in enumerate(sorted(rows, key=lambda r: (r["n"] if _number(r.get("n")) else math.inf))):
        x = float(row["n"]) if _number(row.get("n")) else float(i + 1)
        last = x
        if row["feasible"] and (not pts or sign * row["objective"] < sign * pts[-1][1]):
            pts.append((x, float(row["objective"])))
    if last is not None and _number(end):
        last = max(last, float(end))
    if pts and last is not None and last != pts[-1][0]:
        pts.append((last, pts[-1][1]))
    return pts


def _alternatives(data: dict[str, Any], sign: float) -> list[dict[str, Any]]:
    """Each compared alternative (one when the plan compares none): its label, the best-so-far line over its rows, one thinner line
    for each of its starts, and the best FI recorded for it (``compared.levels`` of the best-design file; ``best`` for a search of
    one alternative)."""
    order: dict[str, list[dict[str, Any]]] = {}
    levels: dict[str, Any] = {}
    for row in data["rows"]:
        key = level_key(row.get("level"))
        order.setdefault(key, []).append(row)
        levels.setdefault(key, row.get("level"))
    record = data["record"]
    recorded: dict[str, Any] = {}
    compared = record.get("compared") if isinstance(record.get("compared"), dict) else {}
    same: dict[str, str] = {}
    for entry in compared.get("levels") or []:
        if isinstance(entry, dict) and isinstance(entry.get("same_as"), dict):
            same[level_key(entry.get("level"))] = level_says(entry["same_as"])  # only probes: it has no best design of its own
        elif isinstance(entry, dict):
            best = entry.get("best") if isinstance(entry.get("best"), dict) else {}
            recorded[level_key(entry.get("level"))] = best.get("objective") if _number(best.get("objective")) else None
    if not recorded and "" in order and "best" in record:
        best = record["best"] if isinstance(record.get("best"), dict) else {}
        recorded[""] = best.get("objective") if _number(best.get("objective")) else None
    out = []
    evaluated = data.get("evaluated") or {}
    for key, rows in order.items():
        end = (evaluated.get(key) or {}).get("last")
        if len(evaluated) > 1:  # each alternative is a search of its own: its evaluations are counted from its first
            rows, end = [dict(row, n=row["k"]) for row in rows], evaluated[key]["count"]
        starts: dict[Any, list[dict[str, Any]]] = {}
        for row in rows:
            if row.get("start") is not None and row.get("stage") not in ("baseline", "scan"):
                starts.setdefault(row["start"], []).append(row)
        out.append({"key": key, "level": levels[key], "label": level_says(levels[key]) or "search", "line": _best_so_far(rows, sign, end),
                    "starts": [_best_so_far(v, sign) for _, v in sorted(starts.items(), key=lambda kv: str(kv[0]))],
                    "recorded": recorded.get(key, "unknown"), "same_as": same.get(key)})
    return out


def _disagrees(alternative: dict[str, Any]) -> bool:
    """Whether the line drawn for an alternative does not end at the best FI recorded for it (nothing recorded: no line)."""
    recorded, line = alternative["recorded"], alternative["line"]
    if recorded == "unknown":
        return False
    if recorded is None:
        return bool(line)
    return not line or not math.isclose(line[-1][1], recorded, rel_tol=1e-9, abs_tol=1e-12)


#: The most lines one panel of the progress figure holds, and the most panels.
PROGRESS_LINES, PROGRESS_PANELS = 8, 12


def _setting_of(level: Any, name: str) -> str:
    return "%s = %s" % (name, level[name]) if isinstance(level, dict) and name in level else ""


def _progress_split(levels: list[Any]) -> tuple[list[str], list[str], list[str]] | None:
    """``(the settings each panel stands at, the settings its lines are told apart by, the settings all alternatives share)``
    for the compared alternatives ``levels``: the fewest panels with at most ``PROGRESS_LINES`` lines each. ``None`` when no
    choice of settings gives at most ``PROGRESS_PANELS`` panels."""
    import itertools

    names = _distinct(k for level in levels for k in (level or {}))
    differ = [k for k in names if len({_setting_of(level, k) for level in levels}) > 1]
    best = None
    for size in range(min(len(differ), 5) + 1):
        for panels in itertools.combinations(differ, size):
            count: dict[tuple[str, ...], int] = {}
            for level in levels:
                at = tuple(_setting_of(level, k) for k in panels)
                count[at] = count.get(at, 0) + 1
            if max(count.values()) <= PROGRESS_LINES and len(count) <= PROGRESS_PANELS and (best is None or len(count) < best[0]):
                best = (len(count), panels)
    if best is None:
        return None
    return list(best[1]), [k for k in differ if k not in best[1]], [k for k in names if k not in differ]


def _settings_unlike_check(data: dict[str, Any]) -> dict[str, Any]:
    """The numerical settings a search call runs at (the ledger head's) that are not those the best design was checked at
    (``check_settings`` of the best-design file: a list of values for each setting). ``{}`` when either is not recorded."""
    search = data.get("search_settings") if isinstance(data.get("search_settings"), dict) else {}
    check = (data.get("record") or {}).get("check_settings")
    check = check if isinstance(check, dict) else {}
    return {name: value for name, value in search.items()
            if name in check and (check[name] if isinstance(check[name], list) else [check[name]]) != [value]}


def _one_or_count(names: list[str]) -> str:
    """The one alternative by its settings, several by their number: a caption with the settings of each was half a page long, and
    the record of the search in the paper's supplement names every one."""
    return names[0] if len(names) == 1 else "%d of the alternatives" % len(names)


def progress_spec(data: dict[str, Any], words: tuple[str, str] | None = None) -> tuple[dict[str, Any], str, str]:
    """``(what to draw of the search's progress, "ok", "")``, or ``({}, status, why)``: the best objective so far of each
    compared alternative against the evaluations of its own search, never one line over several alternatives (its steps would be
    a change of the alternative, not progress). ``words``: the objective's label and unit in the plan's words."""
    objective = data["objective"]
    direction = objective.get("direction")
    if not data["rows"]:
        return {}, "skipped", ("%s, so the search's progress is not drawn." % (
            "No evaluation of the search gave a result" if data["evaluated"] else "The search's record holds no evaluation"))
    if direction not in ("minimise", "maximise"):
        return {}, "skipped", ("The search's record does not say whether the objective is made higher or lower, so "
                               "the best design so far is not drawn.")
    alternatives = _alternatives(data, 1.0 if direction == "minimise" else -1.0)
    for a in alternatives:
        if a["same_as"]:
            a["line"], a["starts"] = [], []  # an alternative that was not searched has probe rows only: not drawn
    drawn = [a for a in alternatives if a["line"]]
    wrong = [a["label"] for a in alternatives if not a["same_as"] and _disagrees(a)]
    if wrong:
        return {}, "fi_fault", "FI's drawing of the search does not end at the best FI recorded for: %s." % "; ".join(wrong)
    if not drawn:
        return {}, "skipped", "No design met every limit, so there is no best design so far to draw."
    if all(data["evaluated"][a["key"]]["count"] == 1 for a in drawn):
        return {}, "skipped", "Each search evaluated one design only, so there is no progress to draw."
    split = _progress_split([a["level"] for a in drawn])
    if split is None:
        return {}, "skipped", ("The search compared %d alternatives, more than one figure can show, so its progress is not drawn." % len(drawn))
    by_panel, by_line, shared = split
    panels: dict[str, list[dict[str, Any]]] = {}
    for a in drawn:
        title = ", ".join(s for s in (_setting_of(a["level"], k) for k in by_panel) if s)
        label = ", ".join(s for s in (_setting_of(a["level"], k) for k in by_line) if s)
        starts = [s for s in a["starts"] if s] if len(drawn) == 1 else []
        panels.setdefault(title, []).append({"label": label or ("best so far" if len(drawn) == 1 else a["label"] if by_line else ""),
                                             "line": a["line"], "starts": starts if len(starts) > 1 else []})
    label, unit = words or ("", "")
    label = label or str(objective.get("quantity") or "objective")
    unit = unit or ("" if words else str(objective.get("unit") or ""))
    notes = []
    if len(data["evaluated"]) > 1:
        notes.append("Each alternative was searched on its own, so its evaluations are counted from its first.")
    if len(drawn) > 1 and shared:
        notes.append("All are at %s." % ", ".join(_setting_of(drawn[0]["level"], k) for k in shared))
    if any(line["starts"] for lines in panels.values() for line in lines):
        notes.append("A thin line is the best so far of one starting point.")
    none = [a["label"] for a in alternatives if not a["line"] and not a["same_as"]]
    if none:
        notes.append("No design met every limit for %s." % _one_or_count(none))
    failed = [level_says(json.loads(key)) for key in data["evaluated"] if key and key not in {a["key"] for a in alternatives}]
    if failed:  # every evaluation failed: whether a design meets the limits is not known
        notes.append("No evaluation gave a result for %s." % _one_or_count(failed))
    same = [a for a in alternatives if a["same_as"]]
    if len(same) == 1:
        notes.append("%s is not drawn: it gave the same as %s at the designs tried at both, so it was not searched on its own."
                     % (same[0]["label"], same[0]["same_as"]))
    elif same:
        notes.append("%d alternatives that gave the same as another at the designs tried at both were not searched on their own and are "
                     "not drawn." % len(same))
    ylabel = "%s, best so far%s" % (label, " (%s)" % unit if unit and not label.endswith(")") else "")
    if _settings_unlike_check(data):  # the plan's label may name another sample or accuracy than a search call uses: the axis says whose values these are
        ylabel += ", at the search's settings"
        notes.append("The values are the search's own, not those measured again at finer numerical settings.")
    return {"xlabel": "evaluation number" if len(data["evaluated"]) == 1 else "evaluation number of the alternative's search",
            "ylabel": ylabel,
            "panels": [{"title": title, "lines": lines} for title, lines in panels.items()], "note": " ".join(notes)}, "ok", ""


def draw_progress(spec: dict[str, Any], path: str) -> None:
    """Draw and save the figure of :func:`progress_spec`. A label has the same look in every panel."""
    import textwrap

    from matplotlib.ticker import MaxNLocator

    plt = _pyplot()
    panels = spec["panels"]
    wide = 2 if len(panels) == 4 else min(len(panels), 3)
    high = -(-len(panels) // wide)
    size = None if len(panels) == 1 else (1.5 + 3.2 * wide, 2.9 * high + 1.6)
    fig, axes = plt.subplots(high, wide, figsize=size, squeeze=False, layout="constrained")
    try:
        looks = list(plt.rcParams["axes.prop_cycle"])
        labels = _distinct(line["label"] for panel in panels for line in panel["lines"])
        shared = len(labels) <= PROGRESS_LINES  # one legend for the figure, outside the axes: inside them it covers lines
        handles = {}
        flat = list(axes.flat)
        for ax, panel in zip(flat, panels):
            for k, one in enumerate(panel["lines"]):
                look = looks[(labels.index(one["label"]) if shared else k) % len(looks)]
                xs, ys = [p[0] for p in one["line"]], [p[1] for p in one["line"]]
                handles[one["label"]], = ax.step(xs, ys, where="post", label=textwrap.fill(one["label"], 36) or None,
                                                 marker="o" if len(xs) == 1 else None, **look)  # one evaluation is a point
                for start in one["starts"]:
                    ax.step([p[0] for p in start], [p[1] for p in start], where="post", alpha=0.45, linewidth=0.9, **look)
            if panel["title"]:
                ax.set_title(textwrap.fill(panel["title"], 30), fontsize=plt.rcParams["axes.labelsize"])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            low, top = ax.get_ylim()
            if top - low <= 1e-6 * max(abs(low), abs(top)):  # a best that never moved: its rounding is not a change
                room = 0.05 * max(abs(low), abs(top)) or 1.0
                ax.set_ylim((low + top) / 2.0 - room, (low + top) / 2.0 + room)
            if not shared and any(one["label"] for one in panel["lines"]):
                ax.legend()
        for ax in flat[len(panels):]:
            ax.set_visible(False)
        if len(panels) == 1:
            flat[0].set_xlabel(spec["xlabel"])
            flat[0].set_ylabel(textwrap.fill(spec["ylabel"], 32))
        else:
            fig.supxlabel(spec["xlabel"], fontsize=plt.rcParams["axes.labelsize"])
            fig.supylabel(textwrap.fill(spec["ylabel"], 26 * high), fontsize=plt.rcParams["axes.labelsize"])
        if shared and any(labels):
            # (one panel: below it, where the axis label, which is taller than the panel, does not meet the legend)
            fig.legend([handles[x] for x in labels], [textwrap.fill(x, 36) for x in labels],
                       loc="outside upper center" if len(panels) > 1 else "outside lower center",
                       ncols=min(len(labels), 2 if wide == 2 else 3), frameon=False)
        fig.savefig(path)
    finally:
        plt.close(fig)


def _progress_figure(data: dict[str, Any], out_dir: str) -> dict[str, Any]:
    fid, file = "search_progress", PROGRESS_FILE
    _remove(out_dir, file)
    spec, status, why = progress_spec(data)
    if not spec:
        return _outcome(fid, file, status, why)
    os.makedirs(out_dir, exist_ok=True)
    draw_progress(spec, os.path.join(out_dir, file))
    out = _outcome(fid, file, "ok")
    if spec["note"]:
        out["note"] = spec["note"]
    return out


def best_sentence(record: dict[str, Any]) -> str:
    """One plain sentence on whether the search found a best design and whether it was checked at finer settings."""
    best = record.get("best") if isinstance(record.get("best"), dict) else {}
    parts = []
    if not best or best.get("design") is None or not _number(best.get("objective")):
        parts.append("FI found no design that meets every limit, so there is no best design to show.")
    check = record.get("check") if isinstance(record.get("check"), dict) else {}
    checked = record.get("checked_at_finer_settings") is True
    if not checked:
        parts.append(str(check.get("says") or "The best design was not checked at finer numerical settings."))
    # The check's own sentence, given above when the design was not checked at finer settings, already names the design
    # reported; only a design checked there needs this one (and only then are there finer settings to name).
    if _best_vs_baseline_cells(record)["column"] == REPORTED_COLUMN and (checked or not check.get("says")):
        who = "FI's check of the best design at finer settings" if checked else "FI's check"
        parts.append(f"{who} reported a design the plan names." if reported_design(check)[1] == "named"
                     else f"{who} reported another of the search's best designs.")
    return " ".join(parts)


#: The best-vs-baseline table's column when FI's check reported another design than the search's pick.
REPORTED_COLUMN = "design reported"


def _best_vs_baseline_cells(record: dict[str, Any]) -> dict[str, Any]:
    """The values of the best-vs-baseline table: ``column`` (its header), ``baseline``, ``best`` (``None`` for no best
    design) and ``improvement``. When FI's check reported another design than the search's pick (:func:`reported_design`)
    and gave its value at the search's settings, the column is that design's (its value and improvement at the search's
    settings, as the check recorded them); otherwise the search's own best."""
    base = record.get("baseline") if isinstance(record.get("baseline"), dict) else {}
    best = record.get("best") if isinstance(record.get("best"), dict) else {}
    best_value = best.get("objective") if _number(best.get("objective")) and best.get("design") is not None else None
    improvement = (record.get("improvement") or {}).get("value") if isinstance(record.get("improvement"), dict) else None
    check = record.get("check") if isinstance(record.get("check"), dict) else {}
    if reported_design(check)[0] is not None and _number(check.get("objective_search")):
        return {"column": REPORTED_COLUMN, "baseline": base.get("objective"), "best": check["objective_search"],
                "improvement": check.get("improvement_search")}
    return {"column": "best design", "baseline": base.get("objective"), "best": best_value, "improvement": improvement}


def _best_vs_baseline_figure(data: dict[str, Any], out_dir: str) -> dict[str, Any]:
    fid, file = "search_best_vs_baseline", BEST_VS_BASELINE_FILE
    _remove(out_dir, file)
    record = data["record"]
    objective = data["objective"]
    base = record.get("baseline") if isinstance(record.get("baseline"), dict) else {}
    shown = _best_vs_baseline_cells(record)
    baseline, best_value, improvement = shown["baseline"], shown["best"], shown["improvement"]
    if not _number(baseline) and best_value is None:
        return _outcome(fid, file, "skipped", "The search's record holds neither a baseline nor a best design, so the comparison is not drawn.")
    unit = objective.get("unit") or ""
    plt, fig, (ax,) = _new_figure(1)
    try:
        ax.axis("off")
        name = "%s%s" % (objective.get("quantity") or "objective", " (%s)" % unit if unit else "")
        breaks = base.get("feasible") is False
        cells = [[name, _fmt(baseline) + (" (breaks a limit)" if breaks else ""),
                  _fmt(best_value) if best_value is not None else "no best design", _fmt(improvement) if best_value is not None else "none"]]
        table = ax.table(cellText=cells, colLabels=["", "baseline", shown["column"], "improvement"], loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.scale(1, 1.8)
        note = best_sentence(record)
        if note:
            ax.text(0.5, 0.12, note, ha="center", va="top", wrap=True, transform=ax.transAxes)
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, file))
        out = _outcome(fid, file, "ok")
        out["note"] = note
        return out
    finally:
        plt.close(fig)


def _scalar_levels(design: Any) -> dict[str, float]:
    return {str(k): float(v) for k, v in (design or {}).items() if _number(v)} if isinstance(design, dict) else {}


SCAN_PANELS = 12  # the most panels one figure of the scan map holds; more combinations are drawn as further figures


def _value_text(value: Any) -> str:
    """A setting's value written so it reads back as the same number: the shortest of 4 to 17 significant figures that does."""
    if not _number(value):
        return "none" if value is None else str(value)
    for digits in range(4, 18):
        text = "%.*g" % (digits, value)
        if float(text) == float(value):
            return text
    return repr(float(value))


def _scan_part_file(k: int) -> str:
    stem, ext = os.path.splitext(SCAN_FILE)
    return SCAN_FILE if k == 1 else "%s_%d%s" % (stem, k, ext)


def _scan_groups(points: list[tuple[dict[str, float], float, str]], names: list[str]) -> list[dict[str, Any]]:
    """The scanned points by position (their values of ``names``), in the order first scanned: ``{"at", "levels", "values",
    "designs"}``; a position that holds several runs holds repeats of one design, or designs that differ only in a part that is
    not a number (``designs`` counts the distinct designs)."""
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for levels, value, design in points:
        at = tuple(levels.get(k) for k in names)
        group = out.setdefault(at, {"at": at, "levels": levels, "values": [], "designs": []})
        group["values"].append(value)
        if design not in group["designs"]:
            group["designs"].append(design)
    return list(out.values())


def _scan_note_of_groups(groups: list[dict[str, Any]], names: list[str]) -> str:
    """What the note says of positions that hold more than one run: repeats of one design, and designs the map cannot tell apart."""
    said = []
    repeats = [g for g in groups if len(g["values"]) > 1 and len(g["designs"]) == 1]
    if repeats:
        said.append("%d design%s %s run more than once; each is one marker at its setting, coloured by the mean of its runs (%s)." % (
            len(repeats), "" if len(repeats) == 1 else "s", "was" if len(repeats) == 1 else "were", "; ".join(
                "%s: %d runs, %s to %s" % (", ".join("%s = %s" % (k, _value_text(v)) for k, v in zip(names, g["at"])),
                                           len(g["values"]), _fmt(min(g["values"])), _fmt(max(g["values"]))) for g in repeats)))
    hidden = [g for g in groups if len(g["designs"]) > 1]
    if hidden:
        said.append("At %d setting%s the scan tried designs that differ only in a part that is not a number, which the map cannot "
                    "show; each such setting is one marker coloured by their mean (%s)." % (
                        len(hidden), "" if len(hidden) == 1 else "s", "; ".join(
                            "%s: %d designs" % (", ".join("%s = %s" % (k, _value_text(v)) for k, v in zip(names, g["at"])),
                                                len(g["designs"])) for g in hidden)))
    return " ".join(said)


def _scan_figure(data: dict[str, Any], out_dir: str) -> list[dict[str, Any]]:
    """The coarse scan's map: the objective at each scanned design, over the two settings that vary most (one setting: a line).
    Every combination of the further settings that vary is its own panel (named above it), so no point hides another; more than
    ``SCAN_PANELS`` panels are drawn as several figures (``search_scan_map.png``, ``search_scan_map_2.png``, ...), one colour scale
    for all. Repeat runs of one design are one marker at its setting, coloured by their mean. Returns one outcome per figure."""
    fid = "search_scan_map"
    _remove(out_dir, SCAN_FILE)
    stem, ext = os.path.splitext(SCAN_FILE)
    try:
        for name in os.listdir(out_dir):  # the further parts of an earlier run's map go too
            if name.startswith(stem + "_") and name.endswith(ext) and name[len(stem) + 1:-len(ext)].isdigit():
                _remove(out_dir, name)
    except OSError:
        pass
    points = [(_scalar_levels(r["design"]), r["objective"], json.dumps(r.get("design"), sort_keys=True, default=str))
              for r in data["scan"]]
    points = [p for p in points if p[0]]
    count = {k: len({p[k] for p, _, _ in points if k in p}) for k in {k for p, _, _ in points for k in p}}
    names = sorted((k for k, c in count.items() if c > 1), key=lambda k: (-count[k], k))
    if not points or not names:
        return [_outcome(fid, SCAN_FILE, "skipped", "The coarse scan has no setting that changed, so its map is not drawn.")]
    groups = _scan_groups(points, names)
    note = _scan_note_of_groups(groups, names)
    if len(names) == 1:
        plt, fig, (ax,) = _new_figure(1)
        try:
            pts = sorted((g["at"][0], sum(g["values"]) / len(g["values"])) for g in groups)
            ax.plot([a for a, _ in pts], [b for _, b in pts], marker="o")
            ax.set_xlabel(names[0])
            ax.set_ylabel("objective")
            os.makedirs(out_dir, exist_ok=True)
            fig.savefig(os.path.join(out_dir, SCAN_FILE))
            out = _outcome(fid, SCAN_FILE, "ok")
            if note:
                out["note"] = note
            return [out]
        finally:
            plt.close(fig)
    x, y = names[0], names[1]
    more = names[2:]
    shown = [g for g in groups if x in g["levels"] and y in g["levels"]]
    means = [sum(g["values"]) / len(g["values"]) for g in shown]
    lows, highs = min(means), max(means)
    combos = _distinct(tuple(g["levels"].get(k) for k in more) for g in shown)
    if all(_number(c) for combo in combos for c in combo):
        combos = sorted(combos)
    parts = [combos[i:i + SCAN_PANELS] for i in range(0, len(combos), SCAN_PANELS)]
    outcomes = []
    for k, part in enumerate(parts, 1):
        file = _scan_part_file(k)
        plt, fig, axes = _new_figure(len(part))
        try:
            sc = None
            for ax, combo in zip(axes, part):
                mine = [(g, m) for g, m in zip(shown, means) if tuple(g["levels"].get(n) for n in more) == combo]
                sc = ax.scatter([g["levels"][x] for g, _ in mine], [g["levels"][y] for g, _ in mine], c=[m for _, m in mine], s=60,
                                vmin=lows, vmax=highs, marker="o")
                if more:
                    ax.set_title(", ".join("%s = %s" % (n, _value_text(c)) for n, c in zip(more, combo)))
                ax.set_xlabel(x)
                ax.set_ylabel(y)
            fig.colorbar(sc, ax=axes[0] if len(axes) == 1 else list(axes), label="objective")
            os.makedirs(out_dir, exist_ok=True)
            fig.savefig(os.path.join(out_dir, file))
            out = _outcome(fid if k == 1 else "%s_%d" % (fid, k), file, "ok")
            said = []
            if more:
                said.append("The map is drawn over %s and %s, with one panel for each combination of %s (named above each panel), so "
                            "every scanned point has its own position." % (x, y, ", ".join(more)))
            if len(parts) > 1:
                said.append("This is part %d of %d of the map (%d combinations, at most %d panels a figure)." % (
                    k, len(parts), len(combos), SCAN_PANELS))
            if note:
                said.append(note)
            if said:
                out["note"] = " ".join(said)
            outcomes.append(out)
        finally:
            plt.close(fig)
    return outcomes


def search_figures(root: str, out_dir: str) -> list[dict[str, Any]]:
    """FI's own figures of a search, from FI's files under ``root``; each one's failure is its own, and is FI's (``fi_fault``)."""
    data = _read_record(str(root))
    out = []
    for fid, file, draw in (("search_progress", PROGRESS_FILE, lambda: _progress_figure(data, out_dir)),
                            ("search_best_vs_baseline", BEST_VS_BASELINE_FILE, lambda: _best_vs_baseline_figure(data, out_dir)),
                            ("search_scan_map", SCAN_FILE, lambda: _scan_figure(data, out_dir) if data["scan"] else None)):
        try:
            result = draw()
        except Exception as err:
            result = _outcome(fid, file, "fi_fault", "FI's drawing of `%s` stopped with %s: %s." % (file, type(err).__name__, err))
        if isinstance(result, list):  # the scan map: one outcome for each figure it is drawn as
            out += result
        elif result:
            out.append(result)
    return out


def _tagged(records_dir: str) -> set[str]:
    """The ids of the declared extremes some recorded figure line already draws through FI's helper (its ``gid``)."""
    found: set[str] = set()
    if not records_dir or not os.path.isdir(records_dir):
        return found
    for name in sorted(os.listdir(records_dir)):
        record = _read_json(os.path.join(records_dir, name)) if name.endswith(".json") else None
        for ax in (record or {}).get("axes") or [] if isinstance(record, dict) else []:
            for line in ax.get("lines") or [] if isinstance(ax, dict) else []:
                gid = str(line.get("gid") or "") if isinstance(line, dict) else ""
                if gid.startswith(EXTREME_GID):
                    found.add(gid[len(EXTREME_GID):])
    return found


def _drawable(text: Any) -> str:
    """``text`` as matplotlib can set it: a plan's label with a formula it cannot set loses its marks (as core/extremes.py)."""
    try:
        from matplotlib import mathtext

        mathtext.MathTextParser("path").parse(str(text))
    except Exception:  # noqa: BLE001 -- not matplotlib's TeX
        return str(text).replace("$", "").replace("\\", "")
    return str(text)


def _extreme_figure(ident: str, entry: dict[str, Any], out_dir: str) -> dict[str, Any]:
    fid, file = EXTREME_PREFIX + ident, EXTREME_PREFIX + re.sub(r"[^A-Za-z0-9_.-]+", "_", ident) + ".png"
    _remove(out_dir, file)
    groups = [g for g in (entry.get("groups") or {}).values() if isinstance(g, dict) and g.get("how")]
    if not groups:
        return _outcome(fid, file, "skipped", "FI has no value of `%s` to draw: no candidate has a recorded error, so none can be picked." % ident)
    by = [a for a in entry.get("by") or [] if isinstance(a, str)]
    x = next((a for a in by if all(_plain_number((g.get("where") or {}).get(a)) for g in groups)), by[0] if by else None)
    series: dict[str, list[tuple[Any, dict[str, Any]]]] = {}
    words = {k: _drawable(v) for k, v in (entry.get("labels") if isinstance(entry.get("labels"), dict) else {}).items()}
    for g in groups:
        where = g.get("where") or {}
        rest = ", ".join("%s = %s" % (words.get(a, a), where[a]) for a in by if a != x and a in where)
        series.setdefault(rest, []).append((where.get(x, "") if x else "", g))
    kind = entry.get("kind") or "largest"
    numeric = bool(x) and all(_plain_number(p[0]) for points in series.values() for p in points)
    # Words on x: one set of categories for every series, so each point stays at its own category and the axis keeps them all
    cats = [] if numeric else _distinct(p[0] for points in series.values() for p in points)
    plt, fig, (ax,) = _new_figure(1)
    marks: list[tuple[Any, float]] = []
    named_beside = False  # some points stand beside a line of bounds under a name of their own
    try:
        for label, points in series.items():
            if numeric:
                points.sort(key=lambda p: float(p[0]))
            else:  # in the axis' own order of its categories, so a line never runs back and forth across the axis
                points.sort(key=lambda p: cats.index(p[0]))
            beside = []  # among bounds, a value with no interval is a point of its own: the line would call it a bound
            if any(g["how"] in ("at_least", "at_most") for _x, g in points):
                beside = [p for p in points if p[1]["how"] == "no_interval"]
                points = [p for p in points if p[1]["how"] != "no_interval"]
            xs = [p[0] if numeric else cats.index(p[0]) for p in points]
            marks += [(at, c["value"]) for at, (_x, g) in zip(xs, points) for c in g.get("beyond") or []
                      if isinstance(c, dict) and _plain_number(c.get("value"))]
            name = label or words.get(ident, ident)
            if all(g["how"] in ("count", "no_interval") for _x, g in points):  # its values, with no bound and no interval
                line, = ax.plot(xs, [g["value"] for _x, g in points], marker="o", label=name)
                line.set_gid(EXTREME_GID + ident)
            elif all(g["how"] in ("split", "no_interval") for _x, g in points):
                ends = [(g["low"], g["high"]) if g["how"] == "split" else (math.nan, math.nan) for _x, g in points]  # nan: no bar
                made = ax.errorbar(xs, [g["value"] for _x, g in points],
                                   yerr=[[g["value"] - low for (_x, g), (low, _h) in zip(points, ends)],
                                         [high - g["value"] for (_x, g), (_l, high) in zip(points, ends)]],
                                   marker="o", capsize=3, label=name)
                made.lines[0].set_gid(EXTREME_GID + ident)
            else:
                ys = [g["value"] if g["how"] == "split" else g["bound"] for _x, g in points]
                line, = ax.plot(xs, ys, marker="^" if kind == "largest" else "v",
                                label=name + (" (at least)" if kind == "largest" else " (at most)"))
                line.set_gid(EXTREME_GID + ident)
            if beside:
                named_beside = True
                alone, = ax.plot([p[0] if numeric else cats.index(p[0]) for p in beside], [g["value"] for _x, g in beside],
                                 marker="o", linestyle="none", color=line.get_color(), label=name + " (no interval)")
                alone.set_gid(EXTREME_GID + ident)
        if marks:  # a design found with a confirmed value past the pick: marked, so the pick never reads as the best found
            word = EXTREME_HIGHER_LABEL if kind == "largest" else EXTREME_HIGHER_LABEL.replace("higher", "lower", 1)
            mark, = ax.plot([m[0] for m in marks], [m[1] for m in marks], marker="o", linestyle="none",
                            markerfacecolor="none", label=word)
            mark.set_gid(EXTREME_GID + ident)
        if not numeric:
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels([str(c) for c in cats])
        ax.set_xlabel(words.get(x, x) if x else "setting")
        ax.set_ylabel("%s (%s found)" % (words.get(ident, ident), kind))
        if 1 < len(series) <= 6 or ((marks or named_beside) and len(series) <= 6):
            ax.legend()
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, file))
        out = _outcome(fid, file, "ok")
        out["note"] = OTHER_LINES_NOTE + (" " + HIGHER_NOTE % ("higher" if kind == "largest" else "lower") if marks else "")
        return out
    finally:
        plt.close(fig)


def extreme_figures(root: str, out_dir: str) -> list[dict[str, Any]]:
    """FI's own figure of each result the plan declares largest or smallest, from FI's file (``FI_EXTREMES``, else
    ``raw/extremes.json`` under ``root``), when no recorded figure line already draws it through FI's helper. A figure the
    analysis drew itself is never changed. Each one's failure is FI's (``fi_fault``)."""
    path = os.path.join(str(root), os.environ.get("FI_EXTREMES") or EXTREMES_FILE)
    data = _read_json(path)
    metrics = data.get("metrics") if isinstance(data, dict) and isinstance(data.get("metrics"), dict) else {}
    drawn = _tagged(_records_folder())
    out = []
    for ident, entry in metrics.items():
        if ident in drawn or not isinstance(entry, dict):
            continue
        try:
            out.append(_extreme_figure(str(ident), entry, out_dir))
        except Exception as err:
            out.append(_outcome(EXTREME_PREFIX + str(ident), EXTREME_PREFIX + str(ident) + ".png", "fi_fault",
                                "FI's drawing of `%s` stopped with %s: %s." % (ident, type(err).__name__, err)))
    return out


def _plain_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _derived_points(record: Any, key: str) -> dict[str, float]:
    """The number FI holds for a derived quantity at setting ``key``: ``{"": number}`` from a record of a value for each setting
    (``by_setting``), ``{}`` for anything else (one number for the whole study, a value for each compared value, a quantity that
    was not worked out, a setting it gives none for): no line is made of a number that is not along the setting."""
    if not isinstance(record, dict) or record.get("status") != "ok" or not isinstance(record.get("by_setting"), dict):
        return {}
    got = record["by_setting"].get(key)
    return {"": float(got)} if _plain_number(got) else {}


def _is_extreme(table: Any, rid: str) -> bool:
    """Whether the plan declares result ``rid`` the largest or the smallest of several candidates (the table's kinds)."""
    kinds = getattr(table, "_kinds", None)
    return isinstance(kinds, dict) and kinds.get(rid) in ("largest", "smallest")


def _default_points(table: Any, rid: str, key: str, derived: Any = None) -> dict[str, float]:
    """The numbers the table holds for result ``rid`` at setting ``key``: ``{"": mean}`` for a result recorded once for the setting,
    ``{level: mean}`` for one recorded for each value compared inside the runs (``level_means``); ``{}`` when it holds none. A
    derived quantity (``derived``: FI's record of the derived values, ``{id: record}``) is read from that record."""
    if isinstance(derived, dict) and rid in derived:
        return _derived_points(derived[rid], key)
    if _is_extreme(table, rid):
        return {}  # its runs may have run different designs: FI's own figure draws FI's value of it (extreme_figures)
    try:
        got = table.mean(rid, key)
    except Exception:  # noqa: BLE001 -- a result recorded per compared value is read by level below
        got = None
        try:
            if table.per_level(rid, key):
                return {str(t): float(m) for t, m in table.level_means(rid, key).items() if _plain_number(m)}
        except Exception:  # noqa: BLE001
            pass
    return {"": float(got)} if _plain_number(got) else {}


def _freeze(value: Any) -> Any:
    """A setting's value as something that can be a dict key or sit in a set: two values read from a JSON record are one
    value exactly when they are equal in Python (``[1]``, ``[1.0]`` and ``[True]`` are one value, as ``==`` says). A list
    or tuple becomes a tuple, a dict the tagged ``("dict", frozenset of (key, frozen value) pairs)``, a set a frozenset,
    and every other value stays as it is. The one form used wherever
    FI groups or lists the values of a setting (a copy of core/run_manifest.py's: this file stands alone in the quest)."""
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, dict):
        return ("dict", frozenset((_freeze(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(v) for v in value)
    return value


def _distinct(values: Any) -> list[Any]:
    """The values of a setting without repeats (equal as :func:`_freeze` says), each as it was recorded, in first-seen order."""
    seen: dict[Any, Any] = {}
    for v in values:
        seen.setdefault(_freeze(v), v)
    return list(seen.values())


def _default_lines(spec: dict[str, Any], table: Any, fixed: dict[str, Any], derived: Any = None
                   ) -> list[tuple[str, list[Any], list[float], str, str, Any, str]]:
    """The lines of the default figure with the settings in ``fixed`` held: ``(label, x values, y values, result id, series id, value of
    the series setting or None, level compared inside the runs or "")``,
    one per result in ``shows``, per value of the ``series`` setting and, for a result recorded per compared value, per value
    compared. No line holds points of two settings. The series id is made by FI from the plan's ids and the recorded values
    (``gain, rate = 0.1``); the label is the plan's words and is apart from it."""
    x_name, s_name = str(spec.get("x")), spec.get("series")
    names = spec.get("result_labels") if isinstance(spec.get("result_labels"), dict) else {}
    cells = {k: dict(table.setting(k)) for k in table.keys()}
    values = _distinct(c[str(s_name)] for c in cells.values() if str(s_name) in c) if s_name else [None]
    by_compared = False  # the series is a factor compared inside the runs: only a result recorded for each of its values is drawn
    if s_name and not values:  # no setting of that name: a factor FI recorded as compared inside the runs is drawn as one line per level
        compared = getattr(table, "compared", None)  # an older table has none: the series stays unknown and the figure is dropped
        if callable(compared) and s_name in compared():
            s_name, values, by_compared = None, [None], True
    lines = []
    for rid in (str(r) for r in spec["shows"]):
        for value in values:
            by_level: dict[str, list[tuple[Any, float]]] = {}
            for k, cell in cells.items():
                if x_name not in cell or any(cell.get(a) != v for a, v in fixed.items()) or (s_name and cell.get(str(s_name)) != value):
                    continue
                for level, mean in _default_points(table, rid, k, derived).items():
                    by_level.setdefault(level, []).append((cell[x_name], mean))
            for level, points in by_level.items():
                if by_compared and not level:  # recorded once for the setting: a line of it would not be split by the series
                    continue
                if all(_plain_number(p[0]) for p in points):
                    points.sort(key=lambda p: p[0])
                tail = (["%s = %s" % (s_name, value)] if s_name else []) + ([level] if level else [])
                lines.append((", ".join([str(names.get(rid) or rid)] + tail), [p[0] for p in points], [p[1] for p in points], rid,
                              ", ".join([rid] + tail), value if s_name else None, level))
    return lines


def _x_is_result(spec: dict[str, Any], table: Any, derived: Any = None) -> bool:
    """Whether the figure's ``x`` is a result of the plan (one the table serves, or a quantity the plan derives) and not a setting
    of the study: the plan then draws one result against another, and the default figure pairs them (``_paired_lines``)."""
    x_name = str(spec.get("x"))
    try:
        if any(x_name in dict(table.setting(k)) for k in table.keys()):
            return False
    except Exception:  # noqa: BLE001 -- a table that cannot list its settings: the setting path says what it holds
        return False
    declared = [str(d) for d in (getattr(table, "declared", None) or [])]
    return x_name in declared or (isinstance(derived, dict) and x_name in derived)


def _x_points(table: Any, x_name: str, key: str, derived: Any = None) -> dict[str, Any]:
    """The value of the result on ``x`` at setting ``key``, as ``_default_points`` gives a shown result's, except that a derived
    quantity whose value for the setting is text (a name, a category) is kept: it is drawn as a category."""
    if isinstance(derived, dict) and x_name in derived:
        record = derived[x_name]
        if isinstance(record, dict) and record.get("status") == "ok" and isinstance(record.get("by_setting"), dict):
            got = record["by_setting"].get(key)
            if isinstance(got, str) and got.strip():
                return {"": got}
        return _derived_points(record, key)
    return _default_points(table, x_name, key, derived)


def _pairs(table: Any, x_name: str, rid: str, key: str, derived: Any = None) -> list[tuple[Any, float, str]]:
    """``(x, y, level compared inside the runs or "")`` of the points of result ``rid`` against the result ``x_name`` at setting
    ``key``. Where the record says the trial each value came from, one point for each trial that gave both, paired by the
    record's trial numbers (``table.paired``), never by position. Where it does not (a result recorded for each value compared
    inside the runs, a derived quantity, a record without trial numbers), one point of the two values FI holds for the setting
    (for each compared value): the same setting, and the same compared value, never two of them."""
    from_trials = not (isinstance(derived, dict) and (x_name in derived or rid in derived))
    if from_trials:
        try:
            from_trials = bool(table.trials(x_name, key)) and bool(table.trials(rid, key))
        except Exception:  # noqa: BLE001 -- recorded for each compared value, or a table without trial numbers
            from_trials = False
    if from_trials:
        try:
            xs, ys = table.paired(x_name, rid, key)
        except Exception:  # noqa: BLE001
            xs, ys = [], []
        return [(a, float(b), "") for a, b in zip(xs, ys) if _plain_number(a) and _plain_number(b)]
    xp = _x_points(table, x_name, key, derived)
    if not xp:  # no value on x here: the shown result is not read, so a read that gives no point is not counted as drawn
        return []
    yp = _default_points(table, rid, key, derived)
    return [(xp[level], yp[level], level) for level in xp if level in yp]


def _paired_lines(spec: dict[str, Any], table: Any, fixed: dict[str, Any], derived: Any = None
                  ) -> list[tuple[str, list[Any], list[float], str, str, Any, str]]:
    """The point clouds of a default figure whose ``x`` is a result: for each result in ``shows`` (and each value of the
    ``series`` setting, and each value compared inside the runs that a result is recorded for), the points ``_pairs`` gives at
    every setting that holds ``fixed`` (the panel's setting), in the shape ``_default_lines`` gives. No other setting is held:
    each point is one trial (or one setting), so the cloud is every trial the study ran there."""
    x_name, s_name = str(spec.get("x")), spec.get("series")
    names = spec.get("result_labels") if isinstance(spec.get("result_labels"), dict) else {}
    cells = {k: dict(table.setting(k)) for k in table.keys()}
    values = _distinct(c[str(s_name)] for c in cells.values() if str(s_name) in c) if s_name else [None]
    by_compared = False  # the series is a factor compared inside the runs: only a result recorded for each of its values is drawn
    if s_name and not values:
        compared = getattr(table, "compared", None)
        if callable(compared) and s_name in compared():
            s_name, values, by_compared = None, [None], True
    # the settings of each series value, in one pass over the settings (never one pass for each value)
    of_value: dict[Any, list[str]] = {_freeze(v): [] for v in values}
    for k, cell in cells.items():
        if any(cell.get(a) != v for a, v in fixed.items()) or (s_name and str(s_name) not in cell):
            continue
        group = of_value.get(_freeze(cell.get(str(s_name)) if s_name else None))
        if group is not None:
            group.append(k)
    lines = []
    for rid in (str(r) for r in spec["shows"]):
        for value in values:
            by_level: dict[str, list[tuple[Any, float]]] = {}
            for k in of_value[_freeze(value)]:
                for x, y, level in _pairs(table, x_name, rid, k, derived):
                    by_level.setdefault(level, []).append((x, y))
            for level, points in by_level.items():
                if by_compared and not level:
                    continue
                tail = (["%s = %s" % (s_name, value)] if s_name else []) + ([level] if level else [])
                lines.append((", ".join([str(names.get(rid) or rid)] + tail), [p[0] for p in points], [p[1] for p in points], rid,
                              ", ".join([rid] + tail), value if s_name else None, level))
    return lines


def _only_drawn(table: Any, spec: dict[str, Any], drawn: set[str]) -> None:
    """A shown result counts as drawn exactly when FI drew points of it (``drawn``): a read of it that gave a value but no point
    against the result on x (a value at a setting where x has none) is not a drawing of it, and a quantity FI drew from its
    derived record (which no read of the table counts) is."""
    gave = getattr(table, "gave_values", None)
    if isinstance(gave, set):
        shows = [str(r) for r in spec.get("shows") or []]
        gave.difference_update(r for r in shows if r not in drawn)
        gave.update(r for r in shows if r in drawn)


def _holds_any(table: Any, name: str, derived: Any = None) -> bool:
    """Whether FI holds any value of ``name`` at any setting (a trial's value, a value for a compared value, or a derived one)."""
    for key in table.keys():
        if _x_points(table, name, key, derived):
            return True
        try:
            if table.values(name, key):
                return True
        except Exception:  # noqa: BLE001 -- recorded for each compared value (read above), or not at all
            continue
    return False


def _lines(spec: dict[str, Any], table: Any, fixed: dict[str, Any], derived: Any = None, x_result: bool = False
           ) -> list[tuple[str, list[Any], list[float], str, str, Any, str]]:
    """The lines of the default figure: along a setting (``_default_lines``), or the point clouds against a result (``_paired_lines``)."""
    return (_paired_lines if x_result else _default_lines)(spec, table, fixed, derived)


def _grid_order(name: str, values: list[Any], spec: dict[str, Any], compared: Any) -> list[Any]:
    """The values of setting ``name`` in the plan's order: as the plan lists them for what a run compares or for the figure's own
    settings; any other (the plan's grid is not carried) ascending, numbers first. Never in the order of the table's rows."""
    plan: list[Any] = []
    for source in (compared.get(name) if isinstance(compared, dict) else None,
                   spec["settings"].get(name) if isinstance(spec.get("settings"), dict) else None):
        if isinstance(source, (list, tuple)):
            plan = list(source)
            break

    def rank(v: Any) -> tuple[Any, ...]:
        if v in plan:
            return (0, plan.index(v), 0, "")
        return (1, 0, v, "") if _plain_number(v) else (2, 0, 0, str(v))

    return sorted(values, key=rank)


def _default_hold(spec: dict[str, Any], table: Any, held: list[dict[str, Any]], skip: set[str], namespace: Any,
                  derived: Any = None) -> dict[str, Any]:
    """Where the default figure holds every other setting the study varies (not ``x``, the series or the panel setting). Not at the
    first value the table records (that can be a combination nothing was run at: a blank panel). Each setting is held at the value
    that leaves the most points with a value to draw (a line's points, over the panels); of two equal ones, the first in the plan's
    order (``_grid_order``). The settings are settled in the figure's own order of them, else by name, never in the order the
    table names them. No sub-study's hold is used: the plan does not say which sub-study a figure belongs to."""
    cells = [dict(table.setting(k)) for k in table.keys()]
    others: dict[str, list[Any]] = {}
    for cell in cells:
        for a, v in cell.items():
            if a not in skip and v not in others.setdefault(a, []):
                others[a].append(v)
    varied = {a: vs for a, vs in others.items() if len(vs) > 1}
    if not varied:
        return {}
    compared = _from(namespace, "COMPARED", {})

    def points(hold: dict[str, Any]) -> int:
        return sum(len(line[1]) for one in held for line in _default_lines(spec, table, {**one, **hold}, derived))

    chosen: dict[str, Any] = {}
    own = [str(k) for k in (spec.get("settings") if isinstance(spec.get("settings"), dict) else {})]
    for a in sorted(varied, key=lambda n: (own.index(n) if n in own else len(own), n)):
        vs = varied[a]
        top, pick = -1, vs[0]
        for v in _grid_order(a, vs, spec, compared):
            got = points({**chosen, a: v})
            if got > top:
                top, pick = got, v
        chosen[a] = pick
    return chosen


def _frame_has_calls() -> bool:
    """True when the frame carried beside this file has the drawing calls (version 5)."""
    try:
        from fi_frame import Figure
        return all(callable(getattr(Figure, name, None)) for name in ("line", "finish", "record", "write"))
    except Exception:  # noqa: BLE001 -- no frame, or an older one: the default is drawn without the calls
        return False


def default_figure(spec: dict[str, Any], table: Any, out_dir: str, namespace: Any = None, derived: Any = None) -> dict[str, Any]:
    """The plan's own figure, drawn by FI from the table when a figure body cannot be repaired: one line for each result the figure
    ``shows`` over its ``x`` setting, one line for each value of its ``series`` setting (and of a factor a result is recorded per) and
    one panel for each of its ``panels`` (the panel setting is the first setting the plan lets a panel show that is neither ``x`` nor
    ``series``; the panels hold its values in turn; without one, or with fewer values than panels, there are fewer panels and the
    outcome says so). Any other setting the study varies is held (``_default_hold``: at the sub-study's hold, else where most points
    are), and the title says which. It is drawn with the calls a figure body uses (``fig.line``) when the frame has them, so its
    call record is marked ``fallback`` and holds no custom drawing; ``namespace`` is the carried plan (``COMPARED``, ``PARTS``,
    ``DERIVED``). A result the plan derives is drawn from ``derived``, FI's record of the derived values (this run's, or in the
    run that only draws the figures that failed, the earlier run's); a line FI holds no value for is left out and said on stderr,
    never made up. The drawing is lines only: no bars and no error bars. A plan whose ``x`` is a result and not a setting (one result
    against another) gets each trial's paired points instead (``_paired_lines``, drawn with ``fig.points``): no setting is held, a
    text value of a derived ``x`` is a category, and the outcome is marked ``paired``. A plan that declares no ``shows`` or no ``x``,
    or a table that holds no value to draw, gives no default: the outcome is ``dropped`` and says why, and no file is kept."""
    fid, file = str(spec.get("id")), str(spec.get("file") or "%s.png" % spec.get("id"))
    if isinstance(derived, dict) and callable(getattr(table, "set_derived", None)):
        table.set_derived(derived)  # as run_figures does: the drawing calls then compare a derived line with FI's own value of it
    _remove(out_dir, file)
    _remove_calls(file)
    shows = spec.get("shows")
    if not isinstance(shows, (list, tuple)) or not shows or not spec.get("x"):
        return dict(_outcome(fid, file, "dropped", "Figure `%s` is not drawn: the plan does not say which results it shows over which "
                             "setting, so there is nothing to draw in its place." % fid), fallback=True)
    plt = fig = None
    try:
        x_name, s_name = str(spec["x"]), (str(spec["series"]) if spec.get("series") else None)
        settings = spec.get("settings") if isinstance(spec.get("settings"), dict) else {}
        panel_by = next((str(k) for k in settings if str(k) not in (x_name, s_name)), None)
        wanted = int(spec.get("panels") or 1)
        held, note = [{}], ""
        if wanted > 1 and panel_by:
            held = [{panel_by: v} for v in list(settings[panel_by])[:wanted]]
        by_panel = panel_by if len(held) > 1 else None
        x_result = _x_is_result(spec, table, derived)  # one result against another: each trial's pair, no setting held
        hold = {} if x_result else _default_hold(spec, table, held, {a for a in (x_name, s_name, by_panel) if a}, namespace, derived)
        labels = spec.get("labels") if isinstance(spec.get("labels"), dict) else {}
        reset = getattr(table, "reset_reads", None)
        if callable(reset):
            reset()
        drawn = [_lines(spec, table, {**one, **hold}, derived, x_result) for one in held]
        for rid in (str(r) for r in shows):
            if isinstance(derived, dict) and rid in derived and not any(line[3] == rid for lines in drawn for line in lines):
                sys.stderr.write("fi: the default figure `%s` leaves out `%s`: FI holds no value of it for each setting %s `%s`\n" % (
                    fid, rid, "beside" if x_result else "along", x_name))
        if not any(drawn) and x_result:
            none = [r for r in [x_name] + [str(r) for r in shows] if not _holds_any(table, r, derived)]
            why = ("no trial gave a value of %s" % ", ".join("`%s`" % r for r in none) if none else
                   "no trial (or setting) of the table gives both `%s` and %s" % (x_name, ", ".join("`%s`" % r for r in shows)))
            return dict(_outcome(fid, file, "dropped", "Figure `%s` is not drawn: %s." % (fid, why)), fallback=True)
        if not any(drawn) and all(_is_extreme(table, str(r)) for r in shows):
            return dict(_outcome(fid, file, "dropped", "Figure `%s` is not drawn by FI: %s %s declared the largest or smallest of several "
                                 "candidates, and a line of each setting's mean over its runs would be the value of no design; FI "
                                 "draws its own value of %s in its own figure (%s)." % (
                                     fid, ", ".join("`%s`" % r for r in shows), "is" if len(shows) == 1 else "are",
                                     "it" if len(shows) == 1 else "them",
                                     ", ".join(EXTREME_PREFIX + str(r) + ".png" for r in shows))), fallback=True)
        if not any(drawn):
            return dict(_outcome(fid, file, "dropped", "Figure `%s` is not drawn: the table holds no value of %s along `%s`." % (
                fid, ", ".join("`%s`" % r for r in shows), spec["x"])), fallback=True)
        if len(held) > 1:  # a panel the table holds nothing for is left out, and said
            held, drawn = [h for h, d in zip(held, drawn) if d], [d for d in drawn if d]
        if len(held) < wanted:
            note = "Figure `%s` has %d panel(s) instead of the %d the plan asks for: the table gives no more settings to show one on each." % (
                fid, len(held), wanted)
        if _frame_has_calls():
            out = _default_with_calls(dict(spec, panels=len(held)), table, out_dir, namespace, held, hold, drawn, note, derived, x_result)
            return dict(out, paired=True) if x_result and out.get("status") == "ok" else out
        plt, fig, axes = _new_figure(len(held))
        record = []
        for index, (one, lines) in enumerate(zip(held, drawn)):
            ax = axes[index]
            cats = _distinct(v for _l, xs, _y, _r, _i, _v, _c in lines for v in xs if not _plain_number(v))
            for label, xs, ys, _rid, _sid, _value, _lvl in lines:
                ax.plot([cats.index(v) if v in cats else v for v in xs], ys, marker="o", label=label,
                        **({"linestyle": "none"} if x_result else {}))  # against a result: the trials' points, not a line
            if cats:
                ax.set_xticks(range(len(cats)), [str(v) for v in cats])
            ax.set_xlabel(str(labels.get(x_name) or x_name))
            if len(shows) == 1:
                ax.set_ylabel(str((spec.get("result_labels") or {}).get(str(shows[0])) or shows[0]))
            if lines:
                ax.legend()
            title = ", ".join(t for t in (_panel_title(one, labels) if one else "", _panel_title(hold, labels) if hold else "") if t)
            if title:
                ax.set_title(title)
            if one:
                record.append({"panel": index + 1, "settings": one, "title": title})
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, file))  # the recorder of the house style notes what the figure draws
        if x_result:
            _only_drawn(table, spec, {line[3] for lines in drawn for line in lines})
        declared = _declared_record(spec, table, out_dir, file, None, derived)
        out = dict(_outcome(fid, file, "ok", note), fallback=True, **({"panels": record} if record else {}),
                   **({"declared": declared} if declared else {}), **({"held": hold} if hold else {}),
                   **({"paired": True} if x_result else {}))
        if note:
            out["note"] = note
        if declared.get("no_value"):
            out["said"] = _partly_said(fid, file, declared["no_value"])
        return out
    except Exception as err:
        _remove(out_dir, file)
        _remove_calls(file)
        return dict(_outcome(fid, file, "fi_fault", "FI's drawing of the default figure `%s` stopped with %s: %s." % (fid, type(err).__name__, err)),
                    fallback=True)
    finally:
        if isinstance(getattr(table, "last_error", None), dict):
            table.last_error.clear()  # the reads FI made here are not the body's: a later repair note must not quote them
        if plt is not None and fig is not None:
            plt.close(fig)


def _default_with_calls(spec: dict[str, Any], table: Any, out_dir: str, namespace: Any, held: list[dict[str, Any]],
                        hold: dict[str, Any], drawn: list[list[tuple[str, list[Any], list[float], str, str, Any, str]]], note: str,
                        derived: Any = None, x_result: bool = False) -> dict[str, Any]:
    """Draw the default figure through ``fig.line`` as a figure body would, with the plan marked ``fallback`` so the call record is.
    A figure whose plan draws one curve per value of a setting passes that value as each line's series, exactly as a body does, so
    every curve is a level of the setting: the legend condenses and the colours run along the setting's values like a body's. A line
    of a result recorded per value compared inside the runs is named by an id FI makes of the plan's ids and the recorded values
    (``gain, rate = 0.1``; added to the ids the calls accept, with the plan's words as its label), and so is every line of a figure
    that has both (a setting's value and a compared value name no single curve). The held settings of a panel are declared for FI's
    title. The outcome is the one of ``_draw_one``, marked ``fallback``; a fault of these calls is FI's (``fi_fault``), never the model's."""
    fid, file = str(spec.get("id")), str(spec.get("file") or "%s.png" % spec.get("id"))
    plan = _plan_for(dict(spec, fallback=True), namespace, table)
    all_lines = [line for lines in drawn for line in lines]
    by_setting = isinstance(spec.get("series"), str) and spec["series"] in plan["settings"]
    as_levels = by_setting and all(line[5] is not None and not line[6] for line in all_lines)
    mixed = by_setting and not as_levels  # a setting and a compared value together: each curve is one value of each, named by FI's id
    for lines in drawn:
        for label, _x, _y, rid, sid, _value, level in lines:
            if not as_levels and (level or mixed) and sid not in plan["series_ids"]:
                plan["series_ids"].append(sid)
                plan["labels"][sid] = label

    def body(fig: Any, tbl: Any) -> None:
        points_of: set[str] = set()
        for index, one in enumerate(held):
            lines = _lines(spec, tbl, {**one, **hold}, derived, x_result)  # read again: the reads are recorded from the start of the body
            points_of.update(line[3] for line in lines)
            if {**one, **hold}:  # before the lines: the name check of each line reads the settings its panel holds
                fig._panel(index)[1]["hold"] = {**one, **hold}
            for _label, xs, ys, rid, sid, value, level in lines:
                name = value if as_levels else sid if (level or mixed) else rid
                if isinstance(derived, dict) and rid in derived and isinstance(getattr(tbl, "gave_values", None), set):
                    tbl.gave_values.add(rid)  # FI read this value from its derived record, not from the table
                if x_result:  # against a result: the points of each trial, the x named as the result it is
                    fig.points(index, name, (str(spec["x"]), xs), ys, rid)
                    continue
                for art in fig.line(index, name, xs, ys, rid):
                    art.set_marker("o")
                snap = getattr(fig, "_snap_again", None)
                if callable(snap):
                    snap(fig.axes[index])  # the marker is FI's own styling of its line, not a change of a body's
            if {**one, **hold}:
                fig._panel(index)[1]["hold"] = {**one, **hold}  # FI's values from its table: `finish` titles the panel from them
                fig.declared[index] = {**one, **hold}
        if x_result:
            _only_drawn(tbl, spec, points_of)

    out = _draw_one(dict(spec, series=None) if mixed else spec, body, table, out_dir, plan, derived)  # the lines above are read with the plan's own series
    if out.get("status") != "ok":
        _remove(out_dir, file)
        _remove_calls(file)
        return dict(_outcome(fid, file, "fi_fault", "FI's drawing of the default figure `%s` stopped: %s" % (
            fid, out.get("why") or out.get("said"))), fallback=True)
    out = dict(out, fallback=True, why=note, **({"held": hold} if hold else {}))
    if note:
        out["note"] = note
    return out


# ---- what is said and the exit code ---------------------------------------------------------------------------------------------
def partly_drawn(outcome: dict[str, Any]) -> list[str]:
    """The results a drawn figure was declared to show, whose values FI holds nowhere (``declared.no_value``, set where the
    figure is drawn and kept in its stored record): empty for a figure that drew them all, one that was not drawn, or one with no such record. A result
    FI holds a value of that the figure's reads did not return (``declared.not_drawn``) is not in it: the body may draw it
    another way (a reference line, a series of its own), and only the saved axes say what is drawn."""
    declared = outcome.get("declared") if isinstance(outcome, dict) and outcome.get("status") == "ok" else None
    left = declared.get("no_value") if isinstance(declared, dict) else None
    return [str(r) for r in left] if isinstance(left, list) else []


def _no_value(table: Any, ids: list[str], derived: Any = None) -> list[str]:
    """The declared results among ``ids`` that FI holds no value of at any setting (a trial's, a compared value's or a derived
    one, :func:`_holds_any`): a figure cannot show them. A table that cannot be asked claims nothing."""
    try:
        return [str(r) for r in ids if not _holds_any(table, str(r), derived)]
    except Exception:  # noqa: BLE001 -- no claim
        return []


def _partly_said(fid: str, file: str, left: list[str]) -> str:
    return "Figure `%s` was partly drawn (%s): FI holds no value of %s." % (fid, file, ", ".join("`%s`" % r for r in left))


def said(outcomes: list[dict[str, Any]]) -> str:
    """The figure step in plain words: how many were drawn and, one sentence each, every one that was not (and why) or was
    drawn in part."""
    if not outcomes:
        return ""
    drawn = [o for o in outcomes if o.get("status") == "ok"]
    lines = ["%d of %d figure(s) drawn." % (len(drawn), len(outcomes))]
    lines += [o["said"] for o in outcomes if (o.get("status") != "ok" or partly_drawn(o)) and o.get("said")]
    lines += [o["note"] for o in outcomes if o.get("note")]
    return " ".join(lines)


def exit_code(outcomes: list[dict[str, Any]]) -> int:
    """1 when a model's figure body failed or was refused (its repair); FI's own faults are not counted (``fi_faults``)."""
    return 1 if any(o.get("status") in ("failed", "refused") for o in outcomes) else 0


def fi_faults(outcomes: list[dict[str, Any]]) -> list[str]:
    """What FI's own figures could not do because of FI's own record or code: said plainly, never sent to the model . The default figure that
    failed in place of a body that failed (``fallback_fault`` on the outcome) is not one: a figure never stops the run."""
    return [o["said"] for o in outcomes if o.get("status") == "fi_fault"]
