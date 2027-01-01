"""FI's results table: every setting the study computed, each quantity as value +/- uncertainty beside its reference.

The writer chose which settings to report, and a 125-cell study printed 9 of them with dashes for the rest: its trial
table had 2,001 rows, more than the writer is given (core/trial_table.py ``WRITER_MAX_ROWS``), so the writer saw only
the analysis. This module builds, from FI's own records and with no model in between:

* **The distinct settings.** A grid cell is not always a distinct setting: a grid axis the simulation never reads
  (a quest's ``temperature_K``: each run fits all five temperatures, so the axis only copied every setting five times)
  gives cells that differ in nothing the simulation sees. :func:`unread_axes` asks FI's one reader of the settings the
  code reads, :func:`core.unread_settings.setting_reads` (the simulation and the analysis, read with ``ast``; FI's own
  runner, ``code/run.py``, is not the study's code), and returns the grid axes it found no read of. Only when the
  reading is sure: when the code uses a setting in a way that cannot be followed (passes it whole to code it cannot
  place, spreads it with ``**``, reads it with a computed key) or a file does not parse, every axis counts as read. :func:`distinct` pools the cells
  that differ only in unread axes -- only when their means, their spread and their shares of failed runs also agree
  within the pooled uncertainty (a read the reading missed shows up there), and counting cells that gave the very same
  trials (the same seeds) once.
* **One table per quantity** (:func:`tables`): a row per distinct setting, its settings, ``n``, the mean +/- the half-width
  of its 95% interval (Wilson for a 0/1 value, else t, as core/trial_table.py), the SD, the reference FI computed from
  the frozen plan (core/reference_values.py) and the comparison (:func:`comparison`): ``agrees`` (the reference is
  inside the interval) or ``differs``; for a limit, ``within bound``, ``within bound, within uncertainty`` (the
  interval reaches the limit), ``above bound`` or ``above bound, within uncertainty`` -- a bound is never said to
  agree; and ``too few trials to judge`` instead of an agreement when the interval is too wide to tell. A quantity is
  a value of a declared metric the trials return (its reference names the value); a metric computed from several
  values (an SD, a correlation) is not a value of the trials and is named in a note.
* **Renderings** (pure functions): :func:`markdown` for the checks and the writer, :func:`latex` (booktabs) for the
  PDF, :func:`csv_text` for every row, :func:`reference_section` / :func:`reference_section_latex` for the paragraph
  of reference values in Methods, :func:`paper_block` for the tables FI puts into the paper (``{{results_table}}``,
  core/paper_facts.py).
* **What the writer and the claim check get** (:func:`writer_note`): the full trial table while it fits; otherwise these
  tables while they fit; otherwise every setting on one line with all its results (:func:`one_line_each`) while that
  fits; otherwise a slice (the first, middle and last value of each axis) with the file named; otherwise only the file.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import capped_values as _capped
from . import extremes as _extremes
from . import grid_keys as _grid_keys
from . import optimise_search as _optimise_search
from . import metric_spec as _metric_spec
from . import oracle_forms as _forms
from . import reference_values as _refs
from . import result_checks as _result_checks
from . import trial_table as _trial_table
from . import unread_settings as _unread

#: A cell whose mean is further than this many standard errors from the pooled mean is not pooled with the others: the
#: reading of the code said the axis is not read, the numbers say it matters.
POOL_Z = 5.0
#: FI's own scripts at the top of code/: they run the study, they are not the study's code (a file of the same name in a
#: package of the study is).
_FI_SCRIPTS = frozenset({"run.py", "fi_search.py", "fi_extremes.py"})
#: The most table rows FI puts into the paper itself (:func:`paper_block`); a longer table goes in as its slice.
PAPER_MAX_ROWS = 60
#: The tables as they go into the paper, written beside FI's other records for core/paper_facts.py to fill in.
PAPER_BLOCK = Path(".fi") / "results_table.md"
#: What the writer was given of FI's tables (:func:`writer_note`), kept so the claim check reads the same text.
WRITER_NOTE = Path(".fi") / "writer_tables.md"
#: A worked-out quantity with at most this many different values has each one counted in its caption (:func:`_tally`).
TALLY_MAX = 6
#: The most of that note the claim check is given. ``writer_note`` caps its rows, not their width; the largest of 35
#: delivered papers' notes was about 26,000 characters, and the tables made from a study's files, given before it, take about
#: 1,000 each.
CLAIM_NOTE_MAX_CHARS = 50_000
#: The most characters every setting on one line may take in that note (:func:`one_line_each`): it leaves room for the
#: note's own sentences under :data:`CLAIM_NOTE_MAX_CHARS`.
ONE_LINE_MAX_CHARS = 32_000


# --- which grid axes the simulation reads ----------------------------------------------------------------------------


def unread_axes(protocol: dict[str, Any] | None, files: dict[str, str],
                also_read: set[str] | None = None) -> tuple[list[str], str]:
    """``(the grid axes FI found no read of, why every axis counts as read when it is empty)``. ``files``: the study's
    code (:func:`core.grid_keys.code_files`); FI's own scripts at the top of code/ are skipped. ``also_read``: names that
    count as read anyway (an axis a reference formula uses). The reading is FI's one reader of the settings the code
    reads, :func:`core.unread_settings.setting_reads` (the simulation and the analysis): when it cannot be sure, every
    axis counts as read."""
    axes = list(_refs.grid_axes(protocol))
    if not axes:
        return [], "the plan has no grid"
    study = {k: v for k, v in files.items() if Path(k).as_posix() not in _FI_SCRIPTS}
    if not study:
        return [], "there is no code to read"
    read, why = _unread.setting_reads(study)
    if read is None:
        return [], why
    read = set(read) | set(also_read or ())
    return [a for a in axes if a not in read], ""


# --- pooling cells into distinct settings ----------------------------------------------------------------------------


def pooled(items: list[dict[str, Any]]) -> dict[str, Any]:
    """One summary (core/trial_table.py :func:`~core.trial_table.summary`) of independent sets of trials: the counts
    added, the mean weighted by them, the SD of all the trials together."""
    items = [s for s in items if s and s.get("n")]
    if not items:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "binary": False, "successes": None, "index": False, "constant": True,
                "digest": ""}
    if len(items) == 1:
        return dict(items[0])
    n = sum(int(s["n"]) for s in items)
    mean = sum(s["n"] * s["mean"] for s in items) / n
    ss = sum((s["n"] - 1) * s["sd"] ** 2 + s["n"] * (s["mean"] - mean) ** 2 for s in items)
    binary = all(s.get("binary") for s in items)
    return {"n": n, "mean": mean, "sd": math.sqrt(ss / (n - 1)) if n > 1 else 0.0, "binary": binary,
            "successes": sum(s["successes"] for s in items) if binary else None, "index": False,
            "constant": all(s.get("constant") for s in items) and len({s["mean"] for s in items}) == 1,
            "low": min(s["low"] for s in items) if all(s.get("low") is not None for s in items) else None,
            "high": max(s["high"] for s in items) if all(s.get("high") is not None for s in items) else None,
            "digest": "+".join(sorted(s["digest"] for s in items))}


def _summary_of(c: dict[str, Any], name: str) -> dict[str, Any] | None:
    """The summary of one value in one record; for a record of a setting that never ran, which names no value, the
    summary of "not run" (core/trial_table.py :func:`~core.trial_table.not_run_summary`)."""
    s = c["metrics"].get(name)
    if s is None and c.get("not_run"):
        return _trial_table.not_run_summary()
    return s


def _status_of(whole: dict[str, Any], members: list[dict[str, Any] | None]) -> dict[str, Any]:
    """``{"status": ...}`` for a setting none of whose pooled records gave a number: "no finite value" when any record
    ran and gave only non-finite ones, "not run" when none ran; ``{}`` when the setting has a number."""
    if whole.get("n"):
        return {}
    got = [s for s in members if s]
    if any(s.get("status") == _trial_table.NO_FINITE or s.get("missing") for s in got):
        return {"status": _trial_table.NO_FINITE}
    if got and all(s.get("status") == _trial_table.NOT_RUN for s in got):
        return {"status": _trial_table.NOT_RUN}
    return {}


def _differs(items: list[dict[str, Any]], whole: dict[str, Any]) -> bool:
    """Whether cells' summaries of one value differ by more than chance: a mean further than :data:`POOL_Z` standard
    errors from the pooled mean, or (for a value that is not 0/1, whose spread its mean fixes) an SD further than
    :data:`POOL_Z` standard errors of an SD from the cells' pooled SD (an axis such as a noise level changes the spread
    and not the mean)."""
    for s in items:
        se = whole["sd"] / math.sqrt(s["n"])
        if se == 0:
            if s["mean"] != whole["mean"]:
                return True
        elif abs(s["mean"] - whole["mean"]) / se > POOL_Z:
            return True
    spread = [s for s in items if s["n"] > 1 and not s.get("binary")]
    dof = sum(s["n"] - 1 for s in spread)
    if len(spread) > 1 and dof > 0:
        within = math.sqrt(sum((s["n"] - 1) * s["sd"] ** 2 for s in spread) / dof)
        for s in spread:
            if within == 0:
                if s["sd"] != 0:
                    return True
            elif abs(s["sd"] - within) / (within / math.sqrt(2 * (s["n"] - 1))) > POOL_Z:
                return True
    return False


def _failures_differ(members: list[dict[str, Any]]) -> bool:
    """Whether the cells' shares of failed runs differ by more than :data:`POOL_Z` standard errors of the pooled share
    (cells whose records give no counts are not compared)."""
    counted = [(int(c["failed"]), int(c["planned"])) for c in members
               if isinstance(c.get("failed"), int) and isinstance(c.get("planned"), int) and c["planned"] > 0]
    if len(counted) < 2:
        return False
    share = sum(f for f, _ in counted) / sum(p for _, p in counted)
    if share in (0.0, 1.0):
        return False
    return any(abs(f / p - share) / math.sqrt(share * (1 - share) / p) > POOL_Z for f, p in counted)


def _label(setting: dict[str, Any]) -> str:
    from .trial_runner import _fmt

    return ",".join(f"{k}={_fmt(v)}" for k, v in setting.items()) or "the one setting"


@dataclass
class Setting:
    """One distinct setting: its settings (the read axes, and a value compared inside each run), the grid cells it
    pools, and a pooled summary per value."""

    setting: dict[str, Any]
    label: str
    cells: list[str]
    metrics: dict[str, dict[str, Any]]
    copies: int = 0  # cells left out of the counts because they gave the very same trials as another
    level: dict[str, Any] = field(default_factory=dict)  # a value compared inside each run: not a setting of the plan
    #: In a search study, which design each record it pools ran at (``design_from`` of each, FI's record).
    design: list[dict[str, Any]] = field(default_factory=list)


def _design_of(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(c[_optimise_search.DESIGN_FROM]) for c in records
            if isinstance(c.get(_optimise_search.DESIGN_FROM), dict)]


def design_words(design: list[dict[str, Any]], name: str) -> str:
    """The words FI puts after the label of the result ``name`` whose rows ran at the designs ``design`` say
    (:func:`core.optimise_search.design_says`): only for a result the search watches (the record's ``results``), and
    ``""`` for any other, or for rows whose design says nothing (a scan of the design, code that read none of it)."""
    watched = [d for d in design if name in (d.get("results") or ())]
    return _optimise_search.design_says(watched) if watched else ""


def _run_setting(s: "Setting") -> str:
    """The setting of the plan a record belongs to: its settings without a value compared inside each run."""
    return json.dumps({k: v for k, v in s.setting.items() if k not in s.level}, default=str)


@dataclass
class Distinct:
    settings: list[Setting]
    unread: list[str]
    notes: list[str] = field(default_factory=list)
    values: list[str] = field(default_factory=list)

    @property
    def n_settings(self) -> int:
        """How many settings the plan's grid fixes: the settings that differ in more than a value compared inside each
        run. (A record per such value is a row of a table, not another setting.)"""
        return len({_run_setting(s) for s in self.settings})


def _diagnostics(protocol: dict[str, Any] | None) -> list[str]:
    """The names a trial of a plan in the contract form returns that are not its results (they stay in the record, and are not
    rows of the table): :func:`core.skeleton.diagnostic_names`."""
    from . import skeleton as _skeleton

    return _skeleton.diagnostic_names(protocol)


def distinct(summarised: list[dict[str, Any]], protocol: dict[str, Any] | None, unread: list[str]) -> Distinct:
    """The distinct settings of a trial record (:func:`core.trial_table.summaries`), pooling the cells that differ only
    in ``unread`` axes (see the module docstring)."""
    # A record of a setting that never ran (core/trial_table.py ``not_run``) holds no value, but the setting is still one
    # the plan fixed: it stays, to be said as "not run" in each table, never dropped and never described as a failure.
    records = [c for c in summarised if c.get("metrics") or c.get("not_run")]
    values = _trial_table.kept_values(records, _diagnostics(protocol))
    unread_set = set(unread)
    groups: dict[str, list[dict[str, Any]]] = {}
    for c in records:
        setting = {k: v for k, v in (c.get("cell") or {}).items() if k not in unread_set}
        groups.setdefault(json.dumps(setting, sort_keys=False, default=str), []).append(c)
    notes: list[str] = []
    out: list[Setting] = []
    kept_apart: list[str] = []
    unpooled: list[str] = []
    copied = joined = 0
    for members in groups.values():
        setting = {k: v for k, v in (members[0].get("cell") or {}).items() if k not in unread_set}
        merged: dict[str, dict[str, Any]] = {}
        apart = len(members) > 1 and _failures_differ(members)
        dropped = 0
        for name in values if not apart else ():
            worked = [s for s in (_summary_of(c, name) for c in members) if s and s.get("derived")]
            if worked:  # worked out from each record's own runs: one value for the pooled setting only when they all give it
                if len({s["mean"] for s in worked}) == 1:
                    merged[name] = dict(worked[0])
                else:
                    unpooled.append(name)
                continue
            seen: dict[str, dict[str, Any]] = {}
            for c in members:
                s = _summary_of(c, name)
                if s and s.get("n") and s.get("digest") not in seen:
                    seen[s["digest"]] = s
            items = list(seen.values())
            dropped = max(dropped, sum(1 for c in members if c["metrics"].get(name, {}).get("n")) - len(items))
            whole = pooled(items)
            if len(items) > 1 and _differs(items, whole):
                apart = True
                break
            if any(_summary_of(c, name) is not None for c in members):  # a record that never returned a value has no row
                merged[name] = {**whole, **_missing_of(_each_set_once(_summary_of(c, name) for c in members)),
                                **_status_of(whole, [_summary_of(c, name) for c in members])}
        if apart and len(members) > 1:
            kept_apart.append(_label(setting))
            for c in members:
                own = dict(c.get("cell") or {})
                out.append(Setting(own, _label(own), [c["key"]], {n: dict(_summary_of(c, n)) for n in values
                                                                  if _summary_of(c, n)},
                                   level=dict(c.get("level") or {}), design=_design_of([c])))
            continue
        copied += dropped
        joined += len(members) > 1
        out.append(Setting(setting, _label(setting), [c["key"] for c in members], merged, dropped,
                           dict(members[0].get("level") or {}), _design_of(members)))
    axes = " and ".join(f"`{a}`" for a in unread)
    if joined:
        notes.append(f"FI found no read of {axes} in the simulation's code, so grid cells that differ only there are one "
                     "setting here: their trials are pooled and n counts them all.")
    if copied:
        notes.append("Some pooled cells gave exactly the same trials as another cell (the same random seeds); each such "
                     "set of trials is counted once.")
    if unpooled:
        notes.append(f"{', '.join(f'`{n}`' for n in dict.fromkeys(unpooled))} was worked out for each grid cell by itself and "
                     f"differs between some cells pooled here, so those settings have no value of it.")
    if kept_apart:
        lead = (f"The cells of {len(kept_apart)} setting(s) were not pooled" if joined else
                f"FI found no read of {axes} in the simulation's code, but its cells were not pooled")
        notes.append(f"{lead}, because their means, spread or failed runs differ by more than {POOL_Z:g} standard "
                     f"errors: {', '.join(kept_apart[:3])}.")
    return Distinct(out, list(unread), notes, values)


# --- the tables --------------------------------------------------------------------------------------------------------


def _label_of(protocol: dict[str, Any], name: str) -> str:
    labels = protocol.get("labels")
    text = labels.get(name) if isinstance(labels, dict) else None
    if not (isinstance(text, str) and text.strip()):
        text = next((m.get("label") for m in protocol.get("metrics") or []
                     if isinstance(m, dict) and m.get("id") == name and isinstance(m.get("label"), str)), None)
    if text is None:  # a result FI declared from the plan's answers: its ``label`` says what it is, ``title`` names it
        text = next((d.get("title") for d in protocol.get("derived") or []
                     if isinstance(d, dict) and d.get("id") == name and isinstance(d.get("title"), str)), None)
    return " ".join(text.split()) if isinstance(text, str) and text.strip() else ""


def plain_label(protocol: dict[str, Any] | None, name: str, default: str | None = None) -> str:
    """What a reader is shown for a result or a setting: the plan's own label of it (``labels``, else the metric's
    ``label``, else a derived result's ``title``), else ``default`` (the name itself when none is given). A label that
    another result or setting of the plan also has names none of them (two tables or two axes would read alike), so those
    keep their ids; a title that repeats a label or another title is not used, and the label stays. Every key, record and
    message to the writer keeps the id; only text a person reads goes through this."""
    fallback = name if default is None else default
    if not isinstance(protocol, dict):
        return fallback
    text = _label_of(protocol, name)
    if not text:
        return fallback
    names = set(protocol["labels"]) if isinstance(protocol.get("labels"), dict) else set()
    names |= {str(m["id"]) for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("id")}
    if name not in names:  # a derived result's title: it gives way to a label of the plan's own, never the other way round
        names |= {str(d["id"]) for d in protocol.get("derived") or [] if isinstance(d, dict) and d.get("id")}
    if any(other != name and _label_of(protocol, other).casefold() == text.casefold() for other in names):
        return fallback
    return text


_TOKEN = re.compile(r"(?<![\w.\\])[A-Za-z_]\w*(?![\w(])")


def plain_formula(protocol: dict[str, Any] | None, formula: Any) -> tuple[str, bool]:
    """``(formula, changed)``: ``formula`` with each whole name of the plan that has a label written as that label, in
    brackets when the label is more than one plain word. A name inside a number (``1e-3``, ``2x``), after a backslash (a LaTeX
    command), part of a longer name or called as a function is left as it is. ``changed`` is False when no name had a label."""
    text = str(formula)
    changed = False

    def swap(m: re.Match[str]) -> str:
        nonlocal changed
        label = plain_label(protocol, m.group(0), "")
        if not label:
            return m.group(0)
        changed = True
        return label if re.fullmatch(r"\w+", label) else f"({label})"
    out = _TOKEN.sub(swap, text)
    return (out, True) if changed else (text, False)


@dataclass
class Table:
    """A table as data, rendered by :func:`markdown` and :func:`latex`."""

    label: str
    caption: str
    columns: list[str]
    align: list[str]
    rows: list[list[str]]
    value: str = ""
    #: The same table as the paper shows it: the plan's label of the quantity in place of its id (``name``, ``""`` when the plan
    #: gives none) and the caption worded with it. The files keep ``value`` and ``caption``.
    name: str = ""
    paper_caption: str = ""
    #: The study's analysis worked these values out from a setting's runs together (core/worked_out.py): one value a setting.
    worked_out: bool = False


def _sig(x: float, digits: int = 4) -> str:
    if x == 0:
        return "0"
    exp = math.floor(math.log10(abs(x)))
    if exp >= 6 or exp < -4:
        return f"{x:.{digits - 1}e}"
    decimals = max(0, digits - 1 - exp)
    text = f"{x:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def format_pm(mean: float, lower: float | None, upper: float | None) -> str:
    """``mean +/- half-width``: the half-width (the larger side of an uneven interval) to two significant figures, the
    mean to the same place."""
    if lower is None or upper is None:
        return _sig(mean)
    half = max(mean - lower, upper - mean, 0.0)
    if half == 0:
        return f"{_sig(mean, 6)} ± 0"
    place = math.floor(math.log10(half)) - 1  # two significant figures of the half-width
    half_r = round(half, -place)
    if half_r and math.floor(math.log10(half_r)) - 1 > place:  # 0.0996 rounds up to 0.10
        place += 1
        half_r = round(half, -place)
    decimals = max(0, -place)
    return f"{round(mean, -place):.{decimals}f} ± {half_r:.{decimals}f}"


#: A mean is not said to agree with its reference, or to be within a bound, from fewer trials than this ...
MIN_TRIALS_TO_JUDGE = 10
#: ... or when its 95% interval reaches further than this share of the reference either side of the mean (a reference
#: of 0 has no scale: there only the count of trials applies).
MAX_HALF_WIDTH_SHARE = 0.25
TOO_FEW = "too few trials to judge"


def comparison(kind: str, ref: float | None, mean: float, lower: float | None, upper: float | None,
               n: int | None = None) -> str:
    """The plain verdict of a mean and its 95% interval (Wilson for a 0/1 value) from ``n`` trials against a reference.

    ``agrees`` / ``differs`` for a value; for a limit (``bound``: at most, ``lower_bound``: at least) ``within bound``
    when the whole interval is on the right side of it, ``within bound, within uncertainty`` when the mean is and the
    interval reaches past it, and ``above bound`` / ``below bound`` (with ``, within uncertainty`` when the interval
    reaches back). An agreement, or a mean within a bound, from too few trials or with too wide an interval is
    :data:`TOO_FEW` instead: the interval cannot tell it from a disagreement."""
    if ref is None:
        return "no reference"
    if lower is None or upper is None:
        return "not judged (no interval)"
    too_wide = (n is not None and n < MIN_TRIALS_TO_JUDGE) or (
        ref != 0 and max(mean - lower, upper - mean) > MAX_HALF_WIDTH_SHARE * abs(ref))
    # Rounding: a Wilson interval of 4000 successes in 4000 ends a hair under 1, and 1 - 0.95**2000 is 1 in floats.
    slack = 1e-12 * max(1.0, abs(ref))
    lower, upper = lower - slack, upper + slack
    if kind == "bound":
        if mean > ref:
            return "above bound" if lower > ref else "above bound, within uncertainty"
        return TOO_FEW if too_wide else ("within bound" if upper - 2 * slack <= ref else
                                         "within bound, within uncertainty")
    if kind == "lower_bound":
        if mean < ref:
            return "below bound" if upper < ref else "below bound, within uncertainty"
        return TOO_FEW if too_wide else ("within bound" if lower + 2 * slack >= ref else
                                         "within bound, within uncertainty")
    if lower <= ref <= upper:
        return TOO_FEW if too_wide else "agrees"
    return "differs"


def _ref_text(kind: str, ref: float | None) -> str:
    if ref is None:
        return "no reference"
    return {"bound": "≤ ", "lower_bound": "≥ "}.get(kind, "") + _sig(ref)


def _each_set_once(summaries: Any) -> list[dict[str, Any]]:
    """The summaries of the pooled records with a set of trials counted once, as ``n`` counts it (same ``digest``): a copy
    that gave the very same trials gave the very same runs with no value. A record with no number at all has no digest to
    tell by, so it is told by its runs with no value and their reasons (the two kinds of key cannot meet: a digest is hex)."""
    seen: set[str] = set()
    out = []
    for s in summaries:
        if not s:
            continue
        key = s["digest"] if s.get("n") else json.dumps([int(s.get("missing") or 0),
                                                         sorted((s.get("why_missing") or {}).items())], default=str)
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _missing_of(summaries: Any) -> dict[str, Any]:
    """The runs with no value of the records pooled into one setting, and their reasons, added up."""
    count, why = 0, {}
    for s in summaries:
        count += int((s or {}).get("missing") or 0)
        for reason, n in ((s or {}).get("why_missing") or {}).items():
            why[reason] = why.get(reason, 0) + int(n)
    return {"missing": count, **({"why_missing": why} if why else {})} if count else {}


def _missing_text(summary: dict[str, Any] | None, *, every: bool = False) -> str:
    """`` (2 runs with no value: no crossing in the focus range)``: the runs of a setting that gave no number for a result,
    and why, as the runs said (core/in_run.py ``why_missing``); ``""`` when every run gave one."""
    count = int((summary or {}).get("missing") or 0)
    if not count:
        return ""
    why = (summary or {}).get("why_missing") or {}
    reasons = "; ".join(f"{r}" + (f" ({n})" if len(why) > 1 else "") for r, n in sorted(why.items(), key=lambda kv: -kv[1]))
    if every:
        return f": {reasons}" if reasons else ""
    return f" ({count} run{'s' if count != 1 else ''} with no value" + (f": {reasons}" if reasons else "") + ")"


def _axis_text(v: Any) -> str:
    from .trial_runner import _fmt

    if isinstance(v, float) and not v.is_integer():
        return _sig(v, 6)
    return _fmt(v)


@dataclass
class Built:
    """Everything this module builds for one quest."""

    distinct: Distinct
    references: dict[str, Any]
    tables: list[Table]
    notes: list[str]
    rows: list[dict[str, Any]]  # one per quantity and distinct setting, every number (for the CSV and the checks)
    # What FI noticed about its own reading of the code. Never reader text: the caller logs it (run.log), the paper and
    # the writer's note do not carry it.
    diagnostics: list[str] = field(default_factory=list)
    #: ``notes`` as the paper shows them (a quantity by the plan's label); the files keep ``notes``.
    paper_notes: list[str] = field(default_factory=list)
    #: The plan's sub-studies (name, vary, hold) when it runs the study as parts rather than as one full cross; the slice
    #: of a long table is then cut part by part (:func:`_slice`).
    sub_studies: list[dict[str, Any]] = field(default_factory=list)
    #: In a search study: which design the rows are at (:func:`core.optimise_search.at_best_says`); also first in
    #: ``notes`` (and ``paper_notes``), so every table that carries the notes says it.
    design_note: str = ""
    #: ``design_note`` in its count form (the settings at the starting design counted, pointing to the files' note): what
    #: the writer is given and what a table cut to fit the paper opens with, so the one list stands once.
    design_count: str = ""
    #: The settings behind each row's ``setting`` label. A row's own fields (``n``, ``mean``, ...) take the place of a setting
    #: of the same name, so a setting is read from here, never from the row.
    where: dict[str, dict[str, Any]] = field(default_factory=dict)


def _quantities(protocol: dict[str, Any] | None, values: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """``([(value name, metric id)], metric ids that are no value of the trials)``. Without declared metrics, or when
    none is a value of the trials, every value the trial table keeps."""
    from . import metric_spec

    out: list[tuple[str, str]] = []
    left: list[str] = []
    for m in metric_spec.declared(protocol):
        name = _refs.value_name(m)
        if name in values and all(name != v for v, _ in out):
            out.append((name, m["id"]))
        elif name not in values:
            left.append(m["id"])
    if not out:
        return [(v, "") for v in values], left
    # a quantity the plan names as worked out from the results, where the analysis gave it by setting
    named = protocol.get("derived") if isinstance(protocol, dict) else None
    for d in named if isinstance(named, list) else []:
        name = str(d.get("id") or "") if isinstance(d, dict) else ""
        if name in values and all(name != v for v, _ in out):
            out.append((name, ""))
    return out, left


def _tally(values: list[float]) -> str:
    """What the values of a worked-out quantity are over all the settings, in one sentence: each value with the number of
    settings that have it while there are few, else the smallest, the median and the largest."""
    shown = [_sig(v) for v in sorted(values)]
    count = {v: shown.count(v) for v in dict.fromkeys(shown)}

    def at(v: str) -> str:
        return f"{v} at {count[v]} setting{'s' if count[v] != 1 else ''}"

    if len(count) <= TALLY_MAX:
        parts = [at(v) for v in count]
        return "It is " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + "."
    return f"It runs from {at(shown[0])} to {at(shown[-1])}; its median over the settings is {_sig(statistics.median(values))}."


def _worked_out_alone(entry: dict[str, Any]) -> bool:
    """Whether every value of a declared largest or smallest is one the study's analysis worked out for a setting (no trial
    returned one): FI picked nothing there, and it has the table of any other worked-out result."""
    found = [c for g in (entry.get("groups") or {}).values() for c in g.get("candidates") or []]
    return bool(found) and all(c.get("worked_out") for c in found)


def _extreme_table(value: str, entry: dict[str, Any], protocol: dict[str, Any] | None) -> tuple[Table, list[dict[str, Any]]]:
    """The table of a result the plan declares largest or smallest: one row per group, FI's own value over its candidates
    (core/extremes.py), and the rows of the CSV. Never a mean over the runs, which for runs at different designs is the
    value of no design."""
    by = list(entry.get("by") or [])
    cols = [*by, "runs", value, "how found"]
    body: list[list[str]] = []
    rows: list[dict[str, Any]] = []
    for key, g in (entry.get("groups") or {}).items():
        where = dict(g.get("where") or {})
        worked = g.get("how") == "no_interval" and all(c.get("worked_out") for c in g["candidates"])  # of no one run
        runs = None if worked else sum(len(c.get("runs") or []) for c in g.get("candidates") or [])
        count = g.get("how") == "count"
        if g.get("how") == "split":
            shown = format_pm(g["value"], g["low"], g["high"])
        elif count:  # 0 or 1 in every run: its value, and how many runs gave it in "how found"
            shown = _extremes.zero_one_text(g["value"])
        elif g.get("how") in ("at_least", "at_most"):
            shown = f"{_extremes.bound_text(g['how'], g['bound'], _sig)} (point {_sig(g['value'])})"
        elif g.get("how") == "no_interval":
            shown = _sig(g["value"])
        else:
            shown = "no value"
        body.append([*(_axis_text(where.get(a, "")) for a in by), "–" if worked else str(runs), shown,
                     _trial_table.how_words(g) or str(g.get("why") or "")])
        rows.append({"value": value, "metric": value, "setting": key, **where, "n": runs, "mean": g.get("value"),
                     "sd": None, "ci_lower": None if count else g.get("low"), "ci_upper": None if count else g.get("high"),
                     "interval": _trial_table.how_words(g), "status": "" if g.get("how") else "no value",
                     "reference": None, "reference_kind": "", "comparison": "no reference"})
    name = plain_label(protocol, value, "")
    over = ", ".join(f"`{o}`" for o in entry.get("over") or []) or "its runs"
    caption = (f"@NAME@: the {entry.get('kind') or 'largest'} over {over}, computed by FI from every run's value and its "
               "recorded error (`<id>_error`), never a mean over runs. With a separate selection sample it is the picked "
               "candidate's own value and 95% interval; otherwise \"at least\" (\"at most\") is a one-sided bound that "
               "holds over all the candidates of a row together, and the point beside it was picked on the same data.")
    if entry.get("counted"):  # 0 or 1 in every run and every candidate: a count, no error read
        caption = (f"@NAME@: the {entry.get('kind') or 'largest'} over {over}, computed by FI from every run's value, never "
                   "a mean over runs. It is 0 or 1 in every run, so each row gives its value and how many runs gave it"
                   + (" (a row with – under runs: one value the study's analysis worked out)" if any(r[len(by)] == "–" for r in body) else "")
                   + (" (with a separate selection sample, the picked candidate's value and its group's count)"
                      if entry.get("select_by") else "") + ".")
    if any(g.get("how") == "no_interval" for g in (entry.get("groups") or {}).values()):
        caption += (" A row said to have no interval has one candidate and no error above 0 recorded for it: its value is that "
                    "candidate's own.")
    notes = " ".join(entry.get("notes") or [])
    caption += (" " + notes) if notes else ""
    spec = next((m for m in (protocol or {}).get("metrics") or [] if isinstance(m, dict) and m.get("id") == value), {})
    ref = spec.get("reference") if isinstance(spec, dict) else None
    if isinstance(ref, dict) and ref.get("formula") is not None:
        # Said, never dropped in silence: FI has no comparison of a largest (smallest) over candidates with a reference yet.
        caption += (f" The plan gives it a reference (`{ref['formula']}`); FI's value here is not compared with it, because "
                    "FI does not yet judge a largest or smallest over candidates against a reference.")
    table = Table(label=f"fi-results-{re.sub(r'[^A-Za-z0-9]+', '-', value).strip('-').lower()}",
                  caption=caption.replace("@NAME@", f"`{value}`", 1), columns=cols, align=["r"] * (len(by) + 1) + ["r", "l"],
                  rows=body, value=value, name=name if name != value else "",
                  paper_caption=caption.replace("@NAME@", name or f"`{value}`", 1))
    return table, rows


def build(summarised: list[dict[str, Any]], protocol: dict[str, Any] | None, files: dict[str, str],
          judged: list[dict[str, Any]] | None = None, labels: set[str] | None = None,
          extremes: dict[str, Any] | None = None) -> Built:
    """The distinct settings, the references at each and one table per quantity, from the trial record's summaries,
    the frozen protocol, the study's code and the engine's verdicts on the known-answer checks. A result the plan declares
    largest or smallest (``extremes``: :func:`core.trial_table.extremes_of`) gets FI's own value per group
    (:func:`_extreme_table`)."""
    metrics = (protocol or {}).get("metrics") if isinstance(protocol, dict) else None
    formula_names: set[str] = set()
    for m in metrics if isinstance(metrics, list) else []:
        ref = m.get("reference") if isinstance(m, dict) else None
        if isinstance(ref, dict) and ref.get("formula") is not None:
            formula_names.update(_forms.names(str(ref["formula"]), {**_forms.FUNCTIONS, **_forms.SPECIAL_FUNCTIONS}))
    unread, why = unread_axes(protocol, files, formula_names)
    found = distinct(summarised, protocol, unread)
    notes = list(found.notes)
    diagnostics: list[str] = []
    if why and _refs.grid_axes(protocol):
        diagnostics.append(f"Every grid axis is treated as read: {why}.")
    quantities, left = _quantities(protocol, found.values)
    computed = _refs.compute(protocol, [s.setting for s in found.settings], set(found.values), judged, labels)
    by_metric = {q["metric"]: q for q in computed["quantities"]}
    at: dict[tuple[str, str], dict[str, Any]] = {}
    for r in computed["by_setting"]:
        at[(r["metric"], json.dumps(r["setting"], default=str))] = r
    paper_notes: dict[str, str] = {}
    if left:
        what = ("These quantities have no table of their own, because no single trial returns them (each is worked out "
                "from several values of a setting): ")
        notes.append(what + ", ".join(f"`{m}`" for m in left) + ".")
        paper_notes[notes[-1]] = what + ", ".join(plain_label(protocol, m) for m in left) + "."
    axes = [a for a in _refs.grid_axes(protocol) if a not in set(found.unread)]
    levels = list(dict.fromkeys(k for s in found.settings for k in s.setting if k not in axes))
    all_levels = levels
    tables: list[Table] = []
    rows: list[dict[str, Any]] = []
    where = {s.label: dict(s.setting) for s in found.settings}
    for value, metric in quantities:
        if extremes and value in extremes and not _worked_out_alone(extremes[value]):
            table, extra = _extreme_table(value, extremes[value], protocol)
            tables.append(table)
            rows.extend(extra)
            for key, g in (extremes[value].get("groups") or {}).items():
                where.setdefault(str(key), dict(g.get("where") or {}))
            continue
        if extremes and _trial_table._reserved(extremes, value):
            continue  # its error, design record or selection value: read by FI's computation, no result of its own
        q = by_metric.get(metric) if metric else None
        kind = str((q or {}).get("kind") or "value")
        stats = []
        for s in found.settings:
            summary = s.metrics.get(value)
            if summary is None:  # this record never returned the value: no row for it, not a row of zeros
                continue
            if summary and summary.get("n"):
                lower, upper, method = _trial_table.interval(summary)
            else:
                lower = upper = None
                method = ""
            stats.append((s, summary, lower, upper, method))
        status = (q or {}).get("status", "no reference")
        why_none = (q or {}).get("why") or ""
        if q and status == "computed":
            raw: Any = next((m.get("reference") for m in metrics or [] if isinstance(m, dict) and m.get("id") == metric),
                            {})
            covered = []
            for s, summary, lower, upper, _ in stats:
                r = at.get((metric, json.dumps(s.setting, default=str)))
                if r and r.get("reference") is not None and summary and summary.get("n") and lower is not None:
                    covered.append((summary["mean"], max(summary["mean"] - lower, upper - summary["mean"]),
                                    float(r["reference"])))
            if _refs.copies_measured(raw if isinstance(raw, dict) else {}, covered, _refs.inputs(protocol)):
                status = "no reference"
                why_none = ("its reference gives the measured means more closely than they are known, so it was read "
                            "off the run, not worked out")
                q.update(status=status, why=why_none)
                computed["by_setting"] = [r for r in computed["by_setting"] if r["metric"] != metric]
        numbers = [summary for _, summary, *_ in stats if summary and summary.get("n")]
        # every number of it worked out from a setting's runs together; where trials returned some, those keep their n and SD
        worked = [s["mean"] for s in numbers] if all(s.get("derived") for s in numbers) else []
        some = not worked and any(s.get("derived") for s in numbers)
        binary = bool(worked) or all((summary or {}).get("binary", True) for _, summary, *_ in stats if summary and summary.get("n"))
        has_ref = status == "computed"
        columns_axes = axes + [k for k in all_levels if any(k in s.setting for s, *_ in stats)]  # only the levels this table has
        # Which design the rows ran at (FI's record, ``design_from``): said after the quantity's label, and in a column
        # of its own when the rows differ.
        watched = metric or value
        design_all = design_words([d for s, *_ in stats for d in s.design], watched)
        design_rows = [design_words(s.design, watched) for s, *_ in stats]
        by_row = bool(design_all) and len(set(design_rows)) > 1
        cols = [*columns_axes, "n", f"{value}", *([] if binary else ["SD"]), *(["Design"] if by_row else []),
                *(["reference", "comparison"] if has_ref else [])]
        align = (["r"] * len(columns_axes) + ["r", "r"] + ([] if binary else ["r"]) + (["l"] if by_row else [])
                 + (["r", "l"] if has_ref else []))
        body: list[list[str]] = []
        methods: set[str] = set()
        spread_held = False  # a cell at the limit had several trials, so its SD is left out
        at_limit: set[tuple[str, str]] = set()  # (result, side) of each cell that is a bound: the value is the limit the study's code returns
        for s, summary, lower, upper, method in stats:
            cells = [_axis_text(s.setting.get(a, "")) if a in s.setting else "" for a in columns_axes]
            ref_entry = at.get((metric, json.dumps(s.setting, default=str))) if metric else None
            ref = ref_entry.get("reference") if (ref_entry and has_ref) else None
            if summary and summary.get("n"):
                methods.add(method)
                mean = summary["mean"]
                held_of = value if _capped.of_summary(protocol, value, summary) or not metric else metric
                held = _capped.of_summary(protocol, held_of, summary)
                if held:
                    at_limit.add((held_of, held))
                shown = _capped.table_text(_sig(mean), held) if held else format_pm(mean, lower, upper)
                cells += ["–" if summary.get("derived") else str(summary["n"]), shown + _missing_text(summary)]
                if not binary:
                    # one trial has no spread; the spread of values some of which are held at a limit is not the spread of the true ones
                    spread_held = spread_held or bool(held) and int(summary["n"]) > 1
                    cells.append("" if int(summary["n"]) <= 1 else "–" if held else _sig(summary["sd"]))
                verdict = comparison(kind, ref, mean, lower, upper, int(summary["n"]))
                if held and not _capped.decides(held, kind, ref, mean):
                    verdict = "not judged (value at the study's limit)" if ref is not None else verdict
            else:
                if summary and summary.get("status") == _trial_table.NOT_RUN:
                    # No trial ran at this setting: said so, and never as a failure with a reason it does not have.
                    cells += ["0", _trial_table.NOT_RUN]
                else:
                    cells += ["0", "no value" + _missing_text(summary, every=True)]
                if not binary:
                    cells.append("")
                mean = held = None
                verdict = ("not run" if summary and summary.get("status") == _trial_table.NOT_RUN else "no value")                     if ref is not None else "no reference"
            if by_row:
                cells.append(design_words(s.design, watched))
            if has_ref:
                cells += [_ref_text(kind, ref), verdict]
            body.append(cells)
            ats = list(dict.fromkeys(str(d.get("at") or "") for d in s.design))
            rows.append({"value": value, "metric": metric, "setting": s.label, **s.setting,
                         "n": None if (summary or {}).get("derived") else (summary or {}).get("n", 0), "mean": mean,
                         "sd": None if (summary or {}).get("derived") or held else (summary or {}).get("sd"),
                         "ci_lower": lower, "ci_upper": upper, "interval": method, "status": (summary or {}).get("status", ""), "reference": ref,
                         **({"at_limit": held} if held else {}),
                         "reference_kind": kind if ref is not None else "", "comparison": verdict,
                         **({_optimise_search.DESIGN_FROM: ats[0] if len(ats) == 1 else "mixed"} if ats else {})})
        how = " and ".join(sorted(m for m in methods if m)) or "no interval"
        name = plain_label(protocol, metric or value, plain_label(protocol, value, ""))

        def caption_of(shown: str, formula_of: Any) -> str:
            text = f"{shown} at each of the {len({_run_setting(s) for s, *_ in stats})} settings: "
            text += (f"one value per setting, worked out by the study's analysis from that setting's runs together, so it "
                     f"has no n and no interval. {_tally(worked)}" if worked else
                     f"mean ± half-width of its 95% interval ({how}) over the n trials that returned it.")
            if some:
                text += " Where n is a dash, the value is one the study's analysis worked out from the setting's runs together."
            if has_ref:
                ref_q = q or {}
                text += (f" Reference: {formula_of(ref_q.get('formula'))}"
                         f"{' (' + ref_q['note'] + ')' if ref_q.get('note') else ''}, computed by FI from the plan frozen "
                         f"before the run; {ref_q.get('checked', {}).get('why') or 'not cross-checked'}.")
            return text

        def plain_ref(formula: Any) -> str:
            text, changed = plain_formula(protocol, formula)
            return text if changed else f"`{formula}`"
        said = f", {design_all}" if design_all else ""
        caption = caption_of(f"`{value}`{said}", lambda f: f"`{f}`")
        paper_caption = caption_of((name if name else f"`{value}`") + said, plain_ref)
        if has_ref:
            tail = (" `agrees`: the reference lies inside the interval (about 1 setting in 20 differs by chance "
                    "alone)." if kind == "value" else
                    " A bound is a limit, not a value: `within bound` means the whole interval stays on its side, "
                    "`within bound, within uncertainty` that the mean does and the interval reaches past it.")
            tail += "" if worked else (f" `{TOO_FEW}`: fewer than {MIN_TRIALS_TO_JUDGE} trials, or an interval wider than "
                     f"{MAX_HALF_WIDTH_SHARE:.0%} of the reference either side.")
        else:
            tail = " It has no reference value to compare with" + (f": {why_none}." if why_none else ".")
        if at_limit:
            tail += " " + _capped.caption(protocol, at_limit) + (" No SD is given for such a value." if spread_held else "")
        tables.append(Table(label=f"fi-results-{re.sub(r'[^A-Za-z0-9]+', '-', value).strip('-').lower()}",
                            caption=caption + tail, columns=cols, align=align, rows=body, value=value,
                            name=name if name != value else "", paper_caption=paper_caption + tail, worked_out=bool(worked)))
    if not quantities:
        notes.append("The trials returned no value that varies, so there is nothing to tabulate.")
    parts = (protocol or {}).get("sub_studies") if isinstance(protocol, dict) else None
    return Built(found, computed, tables, notes, rows, diagnostics, [paper_notes.get(n, n) for n in notes],
                 [p for p in parts if isinstance(p, dict)] if isinstance(parts, list) else [], where=where)


# --- renderings (pure) -------------------------------------------------------------------------------------------------


def _md_cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def markdown(table: Table, plain: bool = False) -> str:
    """One table in Markdown: its caption line, then the table. ``plain`` words the title and caption with the plan's label
    of the quantity (the paper); the files of the supplement keep its id."""
    title, caption = (table.name or table.value, table.paper_caption or table.caption) if plain else (table.value, table.caption)
    lines = [f"**Table ({title}).** {caption}", "",
             "| " + " | ".join(_md_cell(c) for c in table.columns) + " |",
             "|" + "|".join("---:" if a == "r" else "---" for a in table.align) + "|"]
    lines += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in table.rows]
    return "\n".join(lines) + "\n"


_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
                "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "±": r"$\pm$", "≤": r"$\le$",
                "≥": r"$\ge$", "×": r"$\times$", "π": r"$\pi$", "–": "--"}


def tex_escape(text: str) -> str:
    """``text`` as LaTeX prints it literally (a backticked name becomes ``\\texttt``)."""
    out = []
    parts = re.split(r"(`[^`]*`)", str(text))
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) >= 2:
            out.append(r"\texttt{" + "".join(_TEX_SPECIAL.get(ch, ch) for ch in part[1:-1]) + "}")
        else:
            out.append("".join(_TEX_SPECIAL.get(ch, ch) for ch in part))
    return "".join(out)


def latex(table: Table) -> str:
    """One table as a LaTeX ``table`` float with booktabs rules (needs ``\\usepackage{booktabs}``)."""
    spec = "".join(table.align)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{" + tex_escape(table.caption) + "}", r"\label{tab:" + table.label + "}",
             r"\begin{tabular}{" + spec + "}", r"\toprule",
             " & ".join(tex_escape(c) for c in table.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(tex_escape(c) for c in row) + r" \\" for row in table.rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def csv_text(built: Built) -> str:
    """Every row of every table, every number at full precision."""
    keys: list[str] = []
    for r in built.rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for r in built.rows:
        writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})
    return buf.getvalue()


def _reference_sentences(built: Built) -> list[str]:
    out: list[str] = []
    for q in built.references.get("quantities") or []:
        name = q.get("value") or q.get("metric")
        if q.get("status") == "computed":
            kind = {"bound": "an upper limit", "lower_bound": "a lower limit"}.get(q.get("kind"), "the value it should take")
            note = f", {q['note']}" if q.get("note") else ""
            out.append(f"`{name}`: `{q.get('formula')}` ({kind}{note}); {q.get('checked', {}).get('why')}.")
        else:
            out.append(f"`{name}`: no reference ({q.get('why')}).")
    return out


def reference_section(built: Built) -> str:
    """The paragraph of reference values for Methods, in Markdown; ``""`` when the plan declares no metrics."""
    sentences = _reference_sentences(built)
    if not sentences:
        return ""
    return ("**Reference values.** FI computed the value each quantity should take at each setting from formulas fixed "
            "in the plan before the run, from the settings, fixed settings and thresholds alone (never from the "
            "results). " + " ".join(sentences) + "\n")


def reference_section_latex(built: Built) -> str:
    """:func:`reference_section` as a LaTeX paragraph."""
    text = reference_section(built)
    if not text:
        return ""
    body = text.replace("**Reference values.** ", "", 1).strip()
    return r"\paragraph{Reference values.} " + tex_escape(body) + "\n"


def _first_middle_last(vals: list[Any], ends_only: bool = False) -> list[Any]:
    """The values of one axis a slice keeps: all of them when there are at most three, else the first, middle and last
    (``ends_only``: all of them when there are at most two, else the first and last)."""
    try:
        ordered = sorted(vals)
    except TypeError:
        ordered = list(vals)
    if ends_only:
        return ordered if len(ordered) <= 2 else [ordered[0], ordered[-1]]
    return ordered if len(ordered) <= 3 else [ordered[0], ordered[len(ordered) // 2], ordered[-1]]


def _same_value(a: Any, b: Any) -> bool:
    return json.dumps(a, default=str) == json.dumps(b, default=str) or (
        isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool)
        and a == b)


def _picked_by_part(built: Built, ends_only: bool = False) -> list[bool] | None:
    """For a study run as sub-studies, whether some part keeps each distinct setting, or ``None`` when the settings are not
    all covered by the parts (then the slice is cut as for a full cross). A part keeps the settings that hold its ``hold`` values and take, on each
    axis it varies, the first, middle or last of that part's values; an axis it holds is not picked."""
    settings = built.distinct.settings
    parts = [p for p in built.sub_studies if isinstance(p.get("vary"), list) and isinstance(p.get("hold") or {}, dict)]
    if not parts or not settings:
        return None
    kept = [False] * len(settings)
    member_of_any = [False] * len(settings)
    for part in parts:
        hold = part.get("hold") or {}
        members = [i for i, s in enumerate(settings)
                   if all(_same_value(s.setting[a], v) for a, v in hold.items() if a in s.setting)]
        vary = [a for a in part["vary"] if any(a in settings[i].setting for i in members)]
        picked: dict[str, list[Any]] = {}
        for a in vary:
            values: list[Any] = []
            for i in members:
                v = settings[i].setting.get(a)
                if a in settings[i].setting and not any(_same_value(v, w) for w in values):
                    values.append(v)
            picked[a] = _first_middle_last(values, ends_only)
        for i in members:
            member_of_any[i] = True
            if all(any(_same_value(settings[i].setting[a], w) for w in picked[a]) for a in vary if a in settings[i].setting):
                kept[i] = True
    if not all(member_of_any):
        return None
    return kept


def _slice(built: Built, cap: int | None = None) -> list[Table]:
    """The tables cut to the settings at the first, middle and last value of each axis that takes more than three. A study
    run as sub-studies is cut part by part (each part's own axes), not as a full cross, in which a whole part could be cut away; when that is more than ``cap`` rows, only the first and last value of
    each axis a part varies are kept."""
    more = " Only the first, middle and last value of each setting are shown here."
    by_part = _picked_by_part(built) if built.sub_studies else None
    if by_part is not None:
        cut = [_slice_by_part(t, built, by_part, more) for t in built.tables]
        if cap is not None and sum(len(t.rows) for t in cut) > cap:
            ends = _picked_by_part(built, ends_only=True)
            if ends is not None:
                cut = [_slice_by_part(t, built, ends, more.replace("first, middle and last", "first and last"))
                       for t in built.tables]
        return cut
    keep_values: dict[str, set[str]] = {}
    axes: dict[str, list[Any]] = {}
    for s in built.distinct.settings:
        for k, v in s.setting.items():
            axes.setdefault(k, [])
            if v not in axes[k]:
                axes[k].append(v)
    for k, vals in axes.items():
        keep_values[k] = {json.dumps(v, default=str) for v in _first_middle_last(vals)}
    keep = [all(json.dumps(v, default=str) in keep_values[k] for k, v in s.setting.items()) for s in built.distinct.settings]
    return [_slice_by_part(t, built, keep, more) for t in built.tables]


def _slice_by_part(t: Table, built: Built, kept: list[bool], more: str) -> Table:
    """``t`` cut to the settings of ``kept`` (a grid's picks, or those some sub-study keeps), in plan order. Every row shows all its settings, those its part holds
    fixed too: written as a dash, rows of two parts that hold a setting at two values read as one setting with two results."""
    settings = built.distinct.settings
    n_axes = next((i - 1 for i in range(len(t.columns) - 1, 0, -1) if t.columns[i] == t.value and t.columns[i - 1] == "n"), 0)
    axis_cols = t.columns[:n_axes]
    # A table may leave out a setting the quantity has no value at, so a row is matched to its setting by what it shows.
    by_text: dict[tuple[str, ...], int] = {}
    for i, s in enumerate(settings):
        by_text.setdefault(tuple(_axis_text(s.setting.get(a, "")) if a in s.setting else "" for a in axis_cols), i)
    rows = [row for row in t.rows if (i := by_text.get(tuple(row[:n_axes]))) is not None and kept[i]]
    return Table(t.label, t.caption + more, t.columns, t.align, rows, t.value, t.name,
                 t.paper_caption + more if t.paper_caption else "", t.worked_out)


def one_line_each(built: Built, max_chars: int | None = None) -> str:
    """Every setting on one line with all its results side by side (mean and half-width of the 95% interval, rounded; the
    reference beside it when there is one; a one-sided bound as the bound with its point): a table for each group of
    settings that return the same results. Named once above it: its settings that do not vary, how many trials stand behind
    each number, and each result none of them has a number for. Without the half-widths when it is longer than ``max_chars``
    (default :data:`ONE_LINE_MAX_CHARS`) with them, and ``""`` when it is longer still. A slice of long tables left out most
    settings, and a sentence about one of those was judged as not backed: the check wrote "not shown at that setting" of
    a setting the study ran."""
    limit = ONE_LINE_MAX_CHARS if max_chars is None else max_chars
    by_setting: dict[str, dict[str, dict[str, Any]]] = {}
    for r in built.rows:
        by_setting.setdefault(str(r.get("setting") or ""), {})[str(r.get("value") or "")] = r
    where = {key: built.where.get(key, {}) for key in by_setting}
    axes = list(dict.fromkeys(k for s in built.distinct.settings for k in s.setting))
    axes += [k for k in dict.fromkeys(k for w in where.values() for k in w) if k not in axes]
    groups: dict[tuple[str, ...], list[str]] = {}
    for key, values in by_setting.items():
        groups.setdefault(tuple(values), []).append(key)

    def number(v: Any) -> bool:
        return isinstance(v, (int, float)) and math.isfinite(v)

    def cell(r: dict[str, Any], width: bool) -> str:
        mean, lower, upper = r.get("mean"), r.get("ci_lower"), r.get("ci_upper")
        if not number(mean) or r.get("status"):
            return str(r.get("status") or "no value")
        text = _sig(mean, 3)
        if number(lower) != number(upper):  # largest or smallest over candidates: one side holds, the point was picked
            return f"≥{_sig(lower, 3)} (point {text})" if number(lower) else f"≤{_sig(upper, 3)} (point {text})"
        if width and number(lower):
            text += f"±{_sig(max(mean - lower, upper - mean, 0.0), 1)}"
        reference, said = r.get("reference"), str(r.get("comparison") or "")
        if not number(reference):
            return text
        # what is as expected goes without saying; a value apart from its reference, or one nothing can be said of, does not
        said = "" if said in ("agrees", "within bound") else f", {said}"
        side = {"bound": "≤", "lower_bound": "≥"}.get(str(r.get("reference_kind") or ""), "")
        return f"{text} (ref {side}{_sig(reference, 3)}{said})"

    def at(key: str, axis: str) -> str:
        return _axis_text(where[key][axis]) if axis in where[key] else "–"

    def text(width: bool) -> str:
        parts = []
        for given, keys in groups.items():
            with_number = [v for v in given if any(number(by_setting[k][v].get("mean")) for k in keys)]
            values = with_number or list(given)
            vary = [a for a in axes if len({at(k, a) for k in keys}) > 1]
            held = [f"{a}={at(keys[0], a)}" for a in axes if a not in vary and a in where[keys[0]]]
            runs = sorted({int(r["n"]) for k in keys for v in with_number for r in (by_setting[k][v],)
                           if number(r.get("n")) and number(r.get("mean"))})
            head = f"{len(keys)} setting{'s' if len(keys) != 1 else ''}" + (f" at {', '.join(held)}" if held else "")
            if runs:
                head += (f"; {runs[0]}" + (f" to {runs[-1]}" if len(runs) > 1 else "") +
                         f" trial{'s' if runs[-1] != 1 else ''} behind each number")
            if none := [v for v in given if v not in values]:
                head += f"; no value at any of them: {', '.join(none)}"
            design = {k: " / ".join(dict.fromkeys(str(r[_optimise_search.DESIGN_FROM]) for r in by_setting[k].values()
                                                  if r.get(_optimise_search.DESIGN_FROM))) for k in keys}
            extra = ["design"] if len(set(design.values())) > 1 else []
            lines = [head + ":", "|".join(_md_cell(c) for c in (*vary, *extra, *values))]
            lines += ["|".join(_md_cell(c) for c in (*(at(k, a) for a in vary), *([design[k] or "–"] if extra else []),
                                                     *(cell(by_setting[k][v], width) for v in values))) for k in keys]
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    for width in (True, False):
        whole = text(width)
        if whole and len(whole) <= limit:
            return whole
    return ""


def writer_note(trial_rows: list[dict[str, Any]], built: Built | None, cap: int | None = None) -> str:
    """What the writer is given of FI's tables: the full trial table while it has at most ``cap`` rows (default
    :data:`core.trial_table.WRITER_MAX_ROWS`); otherwise the per-setting tables while they fit; otherwise every
    setting on one line (:func:`one_line_each`) while that fits; otherwise the tables' slice at the first, middle and last
    value of each setting, naming the file with every row; otherwise only the file."""
    cap = _trial_table.WRITER_MAX_ROWS if cap is None else cap
    if trial_rows and len(trial_rows) <= cap:
        lead = _counted(built, [built.design_note])[0] + "\n\n" if built is not None and built.design_note else ""
        worked = [t for t in (built.tables if built is not None else []) if t.worked_out]
        if worked and len(trial_rows) + sum(len(t.rows) for t in worked) > cap:
            worked = [t for t in _slice(built, cap) if t.worked_out]
        return lead + _trial_table.write_note(trial_rows) + "".join("\n\n" + markdown(t) for t in worked)
    if built is None or not built.tables:
        return ""
    first = (f"FI's tables of every setting the study computed ({built.distinct.n_settings} distinct settings; "
             "also in paper/results_by_setting.md, every number in paper/results_by_setting.csv). ")
    last = ("the reference is computed by FI from the frozen plan. Take a number about these values from here rather than "
            "working it out again.")
    head = f"{first}Each value is the mean ± the half-width of its 95% interval; {last}"
    extra = "\n".join(_counted(built, built.notes))
    total = sum(len(t.rows) for t in built.tables)
    if total <= cap:
        return head + ("\n\n" + extra if extra else "") + "\n\n" + "\n".join(markdown(t) for t in built.tables)
    # the claim check is given this note cut at its own limit: the settings must fit under it with the sentences before them
    if every := one_line_each(built, min(ONE_LINE_MAX_CHARS, CLAIM_NOTE_MAX_CHARS - len(head) - len(extra) - 500)):
        each = ("Each value is the mean ± the larger side of its 95% interval" if "±" in every else
                "Each value is the mean, without its interval (that is in the file)")
        return (f"{first}Here every setting is on one line with all its results, rounded. {each}; {last} A value agrees with "
                "its reference, or is within its limit (ref ≤ or ref ≥), unless it says otherwise." +
                ("\n\n" + extra if extra else "") + "\n\n" + every)
    cut = _slice(built, cap)
    if 0 < sum(len(t.rows) for t in cut) <= cap:
        return (head + f" They have {total} rows, too many for this note, so here is a slice." +
                ("\n\n" + extra if extra else "") + "\n\n" + "\n".join(markdown(t) for t in cut))
    return (head + f" They have {total} rows, too many for this note even as a slice: quote a setting's numbers only "
            "from those files." + ("\n\n" + extra if extra else ""))


def _counted(built: Built | None, notes: list[str]) -> list[str]:
    """``notes`` with the note of which design the rows are at in its count form (``design_count``), for a reader that is
    not the one list (the writer, a table cut to fit the paper)."""
    if built is None or not built.design_note or not built.design_count:
        return list(notes)
    return [built.design_count if n == built.design_note else n for n in notes]


def keep_writer_note(quest_root: Path, note: str) -> None:
    """Keep what the writer was given (:data:`WRITER_NOTE`); with nothing given, an earlier run's note is removed."""
    path = Path(quest_root) / WRITER_NOTE
    if note.strip():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(note, encoding="utf-8")
    else:
        path.unlink(missing_ok=True)


def claim_note(quest_root: Path, protocol: dict[str, Any] | None, judged: list[dict[str, Any]] | None = None) -> str:
    """FI's tables of every setting for the claim check: what the writer was given (:data:`WRITER_NOTE`), or, for a
    paper written before FI kept it, the same note built again from the trial record. A sentence about one setting's
    value cites a row of these tables, and a check that saw only the run's own summary called it unsupported (in a
    sample of 60 sentences delivered papers kept as unsupported, 26 were backed by FI's records, about half of them by
    a setting's row)."""
    path = Path(quest_root) / WRITER_NOTE
    try:
        note = path.read_text(encoding="utf-8")
    except (OSError, ValueError):  # not kept, or not readable as text: built again
        rows, built = from_quest(Path(quest_root), protocol, judged)
        note = writer_note(rows, built)
    from . import file_tables as _file_tables

    from . import supplement as _supplement

    more = _supplement.more_tables(quest_root)  # the paper's text points to them: a sentence about one is read against it
    more = f"The tables of the paper's supplement:\n\n{more}\n\n" if more else ""
    note = f"{more}{_file_tables.evidence(quest_root, more)}{note}"
    if len(note) <= CLAIM_NOTE_MAX_CHARS:
        return note
    cut = note[:CLAIM_NOTE_MAX_CHARS].rsplit("\n", 1)[0]
    return cut + "\n(the tables continue; every row is in paper/results_by_setting.csv)"


def paper_block(built: Built | None, cap: int | None = None) -> str:
    """The tables as they go into the paper, in Markdown: every row while they have at most ``cap`` rows (default
    :data:`PAPER_MAX_ROWS`); otherwise their slice at the first, middle and last value of each setting, naming the files
    with every row; otherwise the whole tables that fit, in order, naming the files of the others; otherwise one
    sentence naming those files. ``""`` when there is nothing to tabulate. FI puts it
    where the paper has ``{{results_table}}`` (core/paper_facts.py), so no number of it is typed by the writer."""
    if built is None or not built.tables:
        return ""
    cap = PAPER_MAX_ROWS if cap is None else cap
    files = "`paper/results_by_setting.md`, every number in `paper/results_by_setting.csv`"
    total = sum(len(t.rows) for t in built.tables)
    notes = [n for n in (built.paper_notes or built.notes) if n.strip()]
    if total <= cap:
        tables, lead = built.tables, []
    else:
        # The tables do not stand whole here: their note's list of the settings at the starting design is counted, and
        # the files, which hold the whole note, name each one.
        notes = _counted(built, notes)
        cut = _slice(built, cap)
        if 0 < sum(len(t.rows) for t in cut) <= cap:
            tables = cut
            lead = [f"The tables of every setting have more rows than fit here; the full tables are in {files}."]
        else:
            # Whole tables, in the plan's order, while they fit: a number is never given here without its interval,
            # and a quantity that does not fit is named with the files that hold it.
            tables, used = [], 0
            for t in built.tables:
                if used + len(t.rows) <= cap:
                    tables.append(t)
                    used += len(t.rows)
            if not tables:
                return (f"Results for all {built.distinct.n_settings} settings are in the supplementary table "
                        "`paper/results_by_setting.csv`.\n")
            left = [t.name or f"`{t.value}`" for t in built.tables if t not in tables]
            lead = [f"The tables of every setting have more rows than fit here; the tables of "
                    f"{', '.join(left)} are in {files}."]
    return "\n\n".join([*lead, *notes, *(markdown(t, plain=True).rstrip("\n") for t in tables)]) + "\n"


# --- the files ------------------------------------------------------------------------------------------------------


def _without_left_out(protocol: dict[str, Any] | None, quest_root: Path) -> dict[str, Any] | None:
    """The protocol as this table reads it: a metric of a quantity FI left out of the results (core/result_checks.py
    :func:`~core.result_checks.left_out_by_record`) is not listed, so no line names it. The frozen protocol itself is unchanged."""
    gone = set(_result_checks.left_out_by_record(quest_root))
    metrics = protocol.get("metrics") if isinstance(protocol, dict) else None
    if not gone or not isinstance(protocol, dict):
        return protocol
    if isinstance(protocol.get("derived"), list):
        protocol = {**protocol, "derived": [d for d in protocol["derived"]
                                            if not (isinstance(d, dict) and str(d.get("id") or "").strip() in gone)]}
    if not isinstance(metrics, list):
        return protocol
    kept = [m for m in metrics
            if not (isinstance(m, dict) and ({str(m.get("id") or "").strip(), _refs.value_name(m)} & gone))]
    return {**protocol, "metrics": kept} if len(kept) != len(metrics) else protocol


def from_quest(quest_root: Path, protocol: dict[str, Any] | None,
               judged: list[dict[str, Any]] | None = None,
               labels: set[str] | None = None) -> tuple[list[dict[str, Any]], Built | None]:
    """``(FI's trial table rows, what this module builds)`` from the quest's trial record, read once; ``([], None)``
    without one."""
    cells = _trial_table._record(Path(quest_root))
    if not cells:
        return [], None
    from . import paper_values as _paper_values

    # with what the analysis worked out for a setting from several of its runs, which no trial returns
    kinds = _metric_spec.proportion_ids(protocol), _trial_table.declared_results(protocol)
    with_worked_out = _paper_values.with_derived(cells, quest_root)
    summarised = _trial_table.summaries(with_worked_out, *kinds)
    returned = _trial_table.summaries(cells, *kinds)
    protocol = _without_left_out(protocol, Path(quest_root))
    extremes = _trial_table.extremes_of(cells, protocol)
    # the tables read the same record as the paper's values, so what the analysis worked out of a declared extreme is in them
    shown = extremes if with_worked_out is cells else _trial_table.extremes_of(with_worked_out, protocol)
    built = build(summarised, protocol, _grid_keys.code_files(Path(quest_root) / "code"), judged, labels, shown)
    if built is not None:
        note = design_note(Path(quest_root))
        if note:
            built.design_note = note
            built.design_count = design_note(Path(quest_root), counted=True, pointer=_optimise_search.LIST_IN_FILE)
            built.notes.insert(0, note)
            if built.paper_notes:
                built.paper_notes.insert(0, note)
    return _trial_table.rows_of(returned, _diagnostics(protocol), extremes), built


def design_note(quest_root: Path, *, counted: bool = False, pointer: str = "") -> str:
    """In a search study (FI's ``results/best_design.json`` is there), which design every setting's row is at: the best
    design found for its alternative, or the starting design and why (FI's record, ``AT_BEST_RECORD``); ``""`` for any
    other study. A design variable no run of the settings read (``never_read`` of FI's record of the trials, when that
    record is the one the pass at the best design wrote, or every one when FI's record of what the code read shows the runs
    ignored the design: :func:`core.optimise_search.design_never_read`) is said so. With no record of the pass, FI's
    record of what the code read is the search's (``design_reads`` of its ``run.json``), as the rows' stamp reads it
    (core/optimise.py ``stamp_stored``). ``counted`` and ``pointer``: the count form
    (:func:`core.optimise_search.at_best_says`)."""
    if not (Path(quest_root) / "results" / "best_design.json").is_file():
        return ""
    try:
        rec = json.loads((Path(quest_root) / _optimise_search.AT_BEST_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec = None
    if not isinstance(rec, dict):
        from . import optimise as _optimise

        try:
            reads = json.loads((Path(quest_root) / _optimise.RECORD).read_text(encoding="utf-8")).get("design_reads")
        except (OSError, ValueError, AttributeError):
            reads = None
        if _optimise_search.design_ignored(reads):  # the rows ignored the design: said so, as their stamp is ``code``
            rec = {"done": False, "design_reads": reads}
    try:
        trials = (Path(quest_root) / "raw" / "trials.json").read_bytes()
    except OSError:
        trials = b""
    return _optimise_search.at_best_says(rec, _optimise_search.design_never_read(rec, trials), counted=counted,
                                         pointer=pointer)


def list_pointer(quest_root: Path) -> str:
    """Where the paper names each setting at the starting design: the note to FI's tables of every setting when FI's block
    of them (:data:`PAPER_BLOCK`, written before the paper's sections are) holds that note whole, else the file that always
    holds it (:data:`core.optimise_search.LIST_IN_FILE`). FI's own note is compared with FI's own block, no prose read."""
    try:
        block = (Path(quest_root) / PAPER_BLOCK).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return _optimise_search.LIST_IN_FILE
    note = design_note(Path(quest_root))
    return _optimise_search.LIST_IN_TABLES if note and note in block else _optimise_search.LIST_IN_FILE


def _extreme_line_groups(entry: dict[str, Any], ident: str, label: str) -> list[dict[str, Any]] | None:
    """The groups of FI's file of the extremes (``entry``, one declared extreme) that the line labelled ``label`` drew, as
    FI's own two drawers label a line: ``fi_extremes.draw`` (core/extremes.py ``line_name``; ``<id> (<the other settings>)``
    in a study drawn before it) and FI's figure of the extreme (core/analysis_figures.py ``_extreme_figure``: ``<the other
    settings>``, or ``<id>`` alone), each with " (at least)" or " (at most)" after it when the value is a bound, or " (no interval)" for the points beside such a line. The setting along x is not in the record, so each setting
    of the groups is tried as x, as both drawers group them (core/extremes.py ``series``). FI's own label compared with
    FI's own labels; ``None`` when none matches (a label the study's script gave the helper itself)."""
    from . import extremes as _extremes

    own = label
    beside = own.endswith(_extremes.NO_INTERVAL_SIDE)  # the points drawn beside a line of bounds
    for end in (" (at least)", " (at most)", _extremes.NO_INTERVAL_SIDE):
        if own.endswith(end):
            own = own[: -len(end)]
            break
    groups = [g for g in (entry.get("groups") or {}).values() if isinstance(g, dict) and g.get("how") is not None]
    axes = list(dict.fromkeys(a for g in groups for a in (g.get("where") or {})))
    words = entry.get("labels") if isinstance(entry.get("labels"), dict) else {}
    for x in axes or [None]:
        drawn: dict[str, list[dict[str, Any]]] = {}
        for g in groups:
            where = g.get("where") or {}
            if x is not None and x not in where:
                continue  # not drawn along x by either drawer
            rest = {a: v for a, v in where.items() if a != x}
            names = {" ".join(_extremes.line_name(entry, ident, rest).split()), ident + (f" ({_extremes._label(rest)})" if rest else ""),
                     ", ".join(f"{a}={v}" for a, v in rest.items()) or ident,
                     ", ".join(f"{words.get(a, a)} = {v}" for a, v in rest.items()) or words.get(ident, ident)}
            for name in names | {_extremes.plain_text(n) for n in names}:  # a formula matplotlib cannot set is drawn in plain words
                drawn.setdefault(name, []).append(g)
        if own in drawn:
            return [g for _x, g in _extremes.on_one_line([(None, g) for g in drawn[own]])[1 if beside else 0]]
    return None


def _groups_at_points(entry: dict[str, Any], records: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """The groups of FI's file of the extremes (``entry``, one declared extreme) that the points of a line drew, read from the
    line's own record (its ``x`` and ``y``, one record for each panel it stands in): a group is a point of the line when its
    value is the point's ``y`` and one of its settings is the point's ``x``. ``None`` unless every point of every record is
    matched by a group (a value the script changed before it drew it matches none), so a line is never worded from a part of
    what it drew."""
    groups = [g for g in (entry.get("groups") or {}).values() if isinstance(g, dict) and g.get("how") is not None]
    found: list[dict[str, Any]] = []

    def number(v: Any) -> float | None:
        try:
            out = float(v)
        except (TypeError, ValueError):
            return None
        return out if math.isfinite(out) else None

    for record in records:
        xs, ys = record.get("x"), record.get("y")
        if record.get("kind") != "data" or not isinstance(xs, list) or not isinstance(ys, list) or len(xs) != len(ys) or not xs:
            return None
        for x, y in zip(xs, ys):
            nx, ny = number(x), number(y)
            if nx is None or ny is None:
                return None
            hit = [g for g in groups if (gv := number(g.get("value"))) is not None and math.isclose(gv, ny, rel_tol=1e-9, abs_tol=0.0)
                   and any(number(v) == nx for v in (g.get("where") or {}).values())]
            if not hit:
                return None
            found += [g for g in hit if not any(g is f for f in found)]
    return found


def _drawn_extremes(quest_root: Path, stem: str) -> list[tuple[list[str], dict[str, list[dict[str, Any]] | None], dict[str, Any]]]:
    """What the lines FI's helper drew on figure ``stem`` say they drew: ``[(the labels of the lines of one declared extreme,
    {label: the groups of FI's file of the extremes that line drew, or None for a label the script gave itself}, the
    extreme's entry)]``. Empty when no line of the figure is tagged (``fi_extremes.draw`` tags each line
    ``fi_extreme:<id>``, and the figure's line record keeps the tag) or FI's file holds no such record."""
    from . import extremes as _extremes
    from . import figure_facts as _figure_facts

    try:
        lines = json.loads((Path(quest_root) / _figure_facts.RECORDS_DIR / f"{stem}.seed0.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    marks = (_extremes.HIGHER_LABEL, _extremes.HIGHER_LABEL.replace("higher", "lower", 1))
    named: dict[str, list[str]] = {}
    drawn: dict[tuple[str, str], list[dict[str, Any]]] = {}  # (id, label) -> the line records, one for each panel it is in
    for ax in (lines.get("axes") or []) if isinstance(lines, dict) else []:
        for line in (ax.get("lines") or []) if isinstance(ax, dict) else []:
            gid = str(line.get("gid") or "") if isinstance(line, dict) else ""
            if not gid.startswith(_extremes.GID_PREFIX):
                continue
            label = " ".join(str(line.get("label") or "").split())
            if label and not label.startswith("_") and not label.startswith(marks):
                named.setdefault(gid[len(_extremes.GID_PREFIX):], []).append(label)
                drawn.setdefault((gid[len(_extremes.GID_PREFIX):], label), []).append(line)
    if not named:
        return []
    try:
        metrics = json.loads((Path(quest_root) / "raw" / _extremes.FILE_NAME).read_text(encoding="utf-8")).get("metrics")
    except (OSError, ValueError, AttributeError):
        return []
    found = []
    for ident, labels in named.items():
        entry = metrics.get(ident) if isinstance(metrics, dict) else None
        if not isinstance(entry, dict) or not isinstance(entry.get("groups"), dict):
            continue
        shown = list(dict.fromkeys(labels))
        found.append((shown, {label: _groups_at_points(entry, drawn.get((ident, label), []))
                              or _extreme_line_groups(entry, ident, label) for label in shown}, entry))
    return found


def _winners(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [g["winner"]["design_from"] for g in groups if isinstance(g.get("winner"), dict)
            and isinstance(g["winner"].get("design_from"), dict)]


def _every_group(entry: dict[str, Any]) -> list[dict[str, Any]]:
    return [g for g in entry["groups"].values() if isinstance(g, dict) and g.get("how") is not None]


def draws_the_starting_design(quest_root: Path, stem: str) -> bool:
    """Whether FI's record says figure ``stem`` draws a setting whose result is at the starting design: some line FI's helper
    drew (:func:`_drawn_extremes`) drew a group whose winner ran there. The rows a line of the study's own script drew are not in
    FI's record, so a figure with no such line, or one drawn from a separate sub-study, is not said to draw it."""
    for _labels, own, entry in _drawn_extremes(quest_root, stem):
        groups = _every_group(entry) if any(g is None for g in own.values()) else [g for gs in own.values() for g in gs or []]
        if any(w.get("at") == "start" for w in _winners(groups)):
            return True
    return False


def extreme_line_design(quest_root: Path, stem: str) -> str:
    """FI's words of which design the lines its helper drew on a figure come from (``fi_extremes.draw`` tags each line
    ``fi_extreme:<id>``, and the figure's line record keeps the tag): each tagged line is matched by its legend label to
    the groups of FI's file of the extremes (``raw/extremes.json``) it drew (:func:`_extreme_line_groups`), and worded with
    :func:`core.optimise_search.design_says` of the ``design_from`` of those groups' winners; lines with the same words are
    said together. A tagged line whose label matches no group (one the script labelled itself) is not worded alone: the
    words of every group of its id are said once, for all the lines of that id together. ``""`` when no line of the
    figure is tagged, or FI's file holds no such record; no untagged line gets any words (which rows the study's own lines
    drew is not in FI's record)."""

    def say(labels: list[str], words: str, together: bool = False) -> str:
        who = " and ".join(f'"{x}"' for x in labels[:3]) + (f" and {len(labels) - 3} more" if len(labels) > 3 else "")
        lead = "Together, " if together else ""
        if words.startswith("at "):
            return f"{lead}{who} {'are' if len(labels) > 1 else 'is'} {words}."
        return f"{lead}{who}: {words}."

    said = []
    for shown, own, entry in _drawn_extremes(quest_root, stem):
        if any(groups is None for groups in own.values()):
            words = _optimise_search.design_says(_winners(_every_group(entry)))
            if words:
                said.append(say(shown, words, together=len(shown) > 1))
            continue
        by_words: dict[str, list[str]] = {}
        for label, groups in own.items():
            words = _optimise_search.design_says(_winners(groups or []))
            if words:
                by_words.setdefault(words, []).append(label)
        said += [say(labels_, words) for words, labels_ in by_words.items()]
    return " ".join(said)


def study_start_count(quest_root: Path) -> str:
    """One sentence about the study, not about a figure: how many of its settings' results are at the starting design,
    counted from FI's stamp of the trial record (``design_from`` of each distinct setting), with where the paper says which
    (:func:`list_pointer`): each is named there when the pass at the best design ran (its note lists the settings at the
    start), else the note there says it in one sentence. ``""`` when none is."""
    try:
        data = json.loads((Path(quest_root) / "raw" / "trials.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    cells = data.get("cells") if isinstance(data, dict) else None
    at: dict[str, str] = {}
    for c in cells if isinstance(cells, list) else []:
        stamp = c.get(_optimise_search.DESIGN_FROM) if isinstance(c, dict) and c.get("level") is None else None
        if isinstance(stamp, dict):
            at.setdefault(str(c.get("key") or json.dumps(c.get("cell"), sort_keys=True, default=str)), str(stamp.get("at")))
    starts = sum(1 for a in at.values() if a == "start")
    if not starts:
        return ""
    try:
        rec = json.loads((Path(quest_root) / _optimise_search.AT_BEST_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec = None
    # The note lists the settings at the start only when the pass ran at the best design (not as the coarse scan ran them)
    listed = isinstance(rec, dict) and bool(rec.get("done")) and not rec.get("as_scanned")
    place = list_pointer(Path(quest_root))
    head = "every setting's results are" if starts == len(at) else f"{starts} of the {len(at)} settings' results are"
    # With no pass, the note is one sentence that may give no reason: it is pointed to as saying the same, never as
    # saying why.
    return (f"In this study, {head} at the starting design (the baseline); each is named in {place}." if listed else
            f"In this study, {head} at the starting design (the baseline), as {place} says.")


def write(quest_root: Path, protocol: dict[str, Any] | None, judged: list[dict[str, Any]] | None = None,
          labels: set[str] | None = None) -> Built | None:
    """Build from the quest's records and write ``paper/results_by_setting.md`` / ``.tex`` / ``.csv`` and
    ``paper/reference_values.json``; ``None`` without a trial record."""
    _rows, built = from_quest(quest_root, protocol, judged, labels)
    block_path = Path(quest_root) / PAPER_BLOCK
    block = paper_block(built)
    if block:
        block_path.parent.mkdir(parents=True, exist_ok=True)
        block_path.write_text(block, encoding="utf-8")
    else:  # no table this time: an earlier run's must not reach the paper
        block_path.unlink(missing_ok=True)
    if built is None:
        return None
    paper = Path(quest_root) / "paper"
    paper.mkdir(parents=True, exist_ok=True)
    notes = "\n".join(built.notes)
    (paper / "results_by_setting.md").write_text(
        "# Every setting the study computed\n\n" + (reference_section(built) + "\n" if reference_section(built) else "")
        + (notes + "\n\n" if notes else "") + "\n".join(markdown(t) for t in built.tables), encoding="utf-8")
    (paper / "results_by_setting.tex").write_text(
        reference_section_latex(built) + "\n".join(latex(t) for t in built.tables), encoding="utf-8")
    (paper / "results_by_setting.csv").write_text(csv_text(built), encoding="utf-8")
    (paper / "reference_values.json").write_text(json.dumps(built.references, indent=2, default=str) + "\n",
                                                 encoding="utf-8")
    return built
