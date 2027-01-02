"""FI's set-up figure: how the study is set up, drawn by FI from its own records, with no model call.

The paper, the poster and the slides show the study's set-up next to its results: one figure that reads left to right,
from the study's inputs (the settings it varies, with their values or ranges, and the values it holds fixed) through the
steps of its computation to the results it reports. Every word and number on it is taken from FI's records:

- ``needs/FROZEN_PROTOCOL.json`` (the frozen plan): ``grid``, ``sub_studies`` or the design search (``optimisation``),
  ``runs_per_setting``, ``constants``, ``labels``, ``metrics``, ``derived`` and ``model`` (its step cards and equations);
- ``.fi/function_steps.json``: which of the plan's equations and steps passed their own check before the run;
- ``.fi/code_layout.json``: whether the code was written whole instead (then no step has a check of its own to show);
- ``raw/ledger.jsonl`` (FI's trial ledger): the runs each setting got, shown beside the plan's ``runs_per_setting`` when
  they differ (a search study runs its settings again at the best design found with as many runs as the time left fits),
  and the caption then says so (:data:`RUNS_RAN_SAYS`).

A quantity is named by the plan's own name for a reader (``protocol.labels``, else a metric's ``label``), with its unit;
one the plan gives no such name is never printed by its code name, only counted in its box's "and N more". A value or a
name the plan wrote as text is shown in its own words, an underscore read as a space. An equation is shown only by a name
the plan gives it (ids such as E1 say nothing to a reader), and a step by its card's name. The computation starts with the
plan's own sentence about its model (``model.summary``): a step card is a part with a worked example, so the cards need not
name the simulation itself. What every run goes through (``in_each_run``) is an input beside the settings. The results are
what the study reports (:func:`_reported`), its main ones first. Long lists are cut with "and N more", which the caption FI
writes says; a list of steps or results is cut only where it would make the figure taller (:func:`_with_what_fits`), and
the main results and the steps that make them are kept. No number is typed by a model.

The figure is the paper's Figure 1, unless a picture of the thing studied takes its place (``core/setup_schematic.py``,
made beside the study's work when the config asks for it): there is one set-up figure at any time (:func:`figures`), so no
figure number depends on whether that picture is ready in time. It must exist before FI gives any figure a number: the
analysis is the first step that is shown the numbered figure list (``core.engine._figure_list_for_prompt``) and writes
prose that names figures by number, which the writer then reads. So it is drawn at the start of every analysis (:func:`draw_quietly`, called by
``Engine._node_analyze``), when the frozen plan and the final code's function steps exist, into ``.fi/setup_flow.png``
(each run empties ``figures/``), and the write stage copies it into ``figures/`` (:func:`place_quietly`). FI's record
of what it drew is ``.fi/setup_flow.json``: the boxes and their text, the caption, and the digests of the drawing and of
the frozen plan it was drawn from (or why nothing was drawn). That record, not the file name, is what tells the rest of
FI that this figure is not a result: it is not in ``state["figures"]`` (the run's own figures), the checks that judge
result figures never read it (:func:`without`), and ``core.engine._figure_numbers`` numbers it first (:func:`shown`) in
the analysis, the paper, the poster and the slides alike, with FI's caption. Records too thin to show a flow (no frozen
plan, nothing varied, no result named) give no figure and one line in ``QUALITY.md`` (:func:`quality_line`); a fault
here never stops a study and never raises.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from pathlib import Path
from typing import Any

from . import contract as _contract
from . import optimise_search as _search
from . import results_by_setting as _rbs
from .latex_text import for_mathtext

FILE = "setup_flow.png"
RECORD = "setup_flow.json"
SCHEMA = 1

#: The width the figure is drawn at: the text width of a one-column paper (``core.plot_style.PAPER_FULL_WIDTH_IN``), so
#: its text prints at the size it was drawn.
WIDTH_IN = 6.3
DPI = 200
BODY_PT = 8.0
TITLE_PT = 8.5
HEADER_PT = 9.5
#: At most this many boxes in a column and lines of entries in a box; what is left is said as "and N more".
MAX_BOXES = 4
MAX_LINES = 5
#: The most lines one entry may wrap to.
MAX_WRAP = 3
#: The same for a setting: its values stand at the end of its entry, where a cut takes them away.
SETTING_WRAP = 5
#: The most lines and characters of the plan's sentence about its model (as many characters as fit in those lines).
MODEL_WRAP = 12
MODEL_CHARS = 330
#: The most characters of one entry or title kept before it is measured (a few lines' worth; the rest ends "...").
MAX_CHARS = 160

_COLOURS = {"inputs": ("#e8f0fb", "#3b5b8c"), "computation": ("#f1f1f1", "#555555"), "results": ("#e9f5ec", "#3c7a4f")}
_HEADERS = {"inputs": "Inputs", "computation": "Computation", "results": "Results reported"}


@dataclass
class Box:
    title: str
    lines: list[str] = field(default_factory=list)
    dashed: bool = False
    source: str = ""
    wrap: int = MAX_WRAP  # the most lines and characters one entry may take
    chars: int = MAX_CHARS
    #: every entry of a list that is cut (``lines`` is then its shortest form), each with its rank of importance, the
    #: plural word for them, and how many more the plan gives no reader's name
    ranked: list[tuple[int, str]] = field(default_factory=list)
    what: str = ""
    hidden: int = 0
    short: bool = False  # the list leaves entries out


@dataclass
class Flow:
    columns: dict[str, list[Box]]
    shape: str  # "sub_studies" | "grid" | "search"
    dashed: bool = False
    cut: bool = False  # a list leaves entries out (a box's own ``short`` says so for a list the drawing may lengthen)
    runs_ran: bool = False  # the runs per setting shown are those FI's ledger holds, beside the plan's count
    main_first: bool = False  # the plan names its main results: they head the lists of results
    unsaid: bool = False  # what varies within each run has no reader's name in the plan, so it is not drawn


# --------------------------------------------------------------------------------------------------- reading the records


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _protocol_file(root: Path) -> Path:
    return root / "needs" / "FROZEN_PROTOCOL.json"


def _record(root: Any, name: str = RECORD) -> dict[str, Any] | None:
    """FI's record of a set-up figure (``.fi/<name>``: this chart's by default, the picture's by its name)."""
    if not root:
        return None
    record = _json(Path(str(root)) / ".fi" / name)
    return record if isinstance(record, dict) else None


def _drawing(root: Any, file: str = FILE) -> Path:
    """Where FI keeps its drawing until the write stage copies it into ``figures/`` (a run empties ``figures/``)."""
    return Path(str(root)) / ".fi" / file


def _ours(root: Any, record: dict[str, Any] | None, name: str) -> bool:
    """Whether ``figures/<name>`` is the set-up figure FI drew, by its record: the record names the file, says it was
    drawn, and the file there has the digest FI recorded (a run's own figure saved under that name is not FI's)."""
    if not record or not record.get("drawn") or record.get("file") != name:
        return False
    digest = str(record.get("png_sha256") or "")
    return bool(digest) and _digest(Path(str(root)) / "figures" / name) == digest


def _drawn_now(root: Any, record: dict[str, Any] | None) -> bool:
    """Whether FI's record says it drew the set-up figure from the frozen plan as it now stands and its drawing in ``.fi/``
    is the one recorded."""
    if not record or not record.get("drawn") or not record.get("file"):
        return False
    if _digest(_drawing(root, str(record["file"]))) != str(record.get("png_sha256") or "-"):
        return False
    return str(record.get("protocol_sha256") or "") == _digest(_protocol_file(Path(str(root))))


def shown(root: Any, record_name: str = RECORD) -> str | None:
    """The file name of FI's set-up figure when the study shows it, ``None`` otherwise: the one fact every figure number,
    the paper, the poster and the slides go by. Before the write stage puts it in ``figures/`` (at the analysis), it is
    shown when FI drew it from the frozen plan as it now stands (:func:`_drawn_now`). Once the write stage has tried
    (``placed`` in the record), it is shown only when that copy worked and ``figures/`` holds the file FI drew: a copy
    that failed, or a file gone since, gives no set-up figure for every reader alike. ``record_name``: another set-up
    figure's record (the picture of the thing studied, ``core.setup_schematic``), held to the same rule. Never raises."""
    try:
        record = _record(root, record_name)
        if not _drawn_now(root, record):
            return None
        if "placed" in record and not (record["placed"] is True and _ours(root, record, str(record["file"]))):
            return None
        return str(record["file"])
    except Exception:  # noqa: BLE001 -- a record that cannot be read gives no figure, never a failure
        return None


def caption(root: Any, record_name: str = RECORD) -> str:
    """The caption FI wrote for its set-up figure (``""`` when there is none)."""
    record = _record(root, record_name) or {}
    return str(record.get("caption") or "") if record.get("drawn") else ""


def _records(root: Any) -> list[dict[str, Any] | None]:
    """FI's records of its set-up figures: the picture of the thing studied, then this chart."""
    from . import setup_schematic as _schematic

    return [_record(root, _schematic.RECORD), _record(root, RECORD)]


def figures(root: Any) -> list[str]:
    """The file name of the one set-up figure the study shows, in a list (empty: none): the picture of the thing studied when
    there is one, else this chart. The one list every figure number, the paper, the poster and the slides go by. Each is
    held to :func:`shown`. Never raises."""
    from . import setup_schematic as _schematic

    try:
        return [name for name in (shown(root, _schematic.RECORD), shown(root, RECORD)) if name][:1]
    except Exception:  # noqa: BLE001
        return []


def caption_for(root: Any, name: str) -> str:
    """FI's caption of the set-up figure saved as ``name`` (``""`` when ``name`` is none of them)."""
    from . import setup_schematic as _schematic

    for record_name in (_schematic.RECORD, RECORD):
        record = _record(root, record_name) or {}
        if record.get("drawn") and record.get("file") == name:
            return caption(root, record_name)
    return ""


def without(root: Any, names: list[str]) -> list[str]:
    """``names`` (files of ``figures/``) without FI's set-up figures, for the checks and lists that are about the run's own
    figures. Only a file FI's record says it drew is left out. Never raises."""
    try:
        records = [r for r in _records(root) if r and r.get("drawn")]
    except Exception:  # noqa: BLE001
        return list(names)
    if not records:
        return list(names)
    return [n for n in names if not any(_ours(root, r, Path(str(n)).name) for r in records)]


def quality_line(root: Any) -> str | None:
    """The one line ``QUALITY.md`` gives when FI drew no set-up figure for the paper, saying why; ``None`` when it drew one
    or never tried (no paper was written)."""
    record = _record(root)
    if not record:
        return None
    if record.get("drawn"):
        if record.get("placed") is False:
            return f"No set-up figure in the paper: {record.get('why') or 'FI could not put it in figures/'}."
        return None
    return f"No set-up figure in the paper: {record.get('why') or 'FI could not draw it'}."


# --------------------------------------------------------------------------------------------------- what the figure says


def _num(value: Any) -> str:
    """A number of the plan as the figure shows it: as the plan wrote it, a large round integer in powers of ten."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        if abs(value) >= 100000 and value % 10000 == 0:
            mant, exp = f"{value:e}".split("e")
            return f"{mant.rstrip('0').rstrip('.')}e{int(exp)}"
        return str(value)
    if isinstance(value, float):
        text = repr(value)
        if "e" in text:
            mant, exp = text.split("e")
            return f"{mant}e{int(exp)}"
        return text[:-2] if text.endswith(".0") else text
    return " ".join(str(value).split())


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _words(text: Any) -> str:
    """A value the plan wrote as text, as a reader reads it: its own words, an underscore read as a space
    (``stress_free`` is "stress free"); nothing else in it is changed. Names the plan wrote are shown by ``_text``."""
    return " ".join(str(text).replace("_", " ").split())


def _text(text: Any) -> str:
    """A name the plan wrote (a sub-study's, a result group's, an equation's), exactly in the plan's words."""
    return " ".join(str(text).split())


def _value(value: Any) -> str:
    return _num(value) if _is_num(value) or isinstance(value, bool) else _words(value)


def _values(values: Any) -> str:
    """What a setting takes: its values when there are at most four, else its range and how many."""
    if not isinstance(values, list):
        return _value(values)
    if len(values) <= 4:
        return ", ".join(_value(v) for v in values)
    if all(_is_num(v) for v in values):
        return f"{_num(min(values))} to {_num(max(values))} ({len(values)} values)"
    return ", ".join(_value(v) for v in values[:3]) + f", and {len(values) - 3} more"


def _label(protocol: dict[str, Any], name: str) -> str:
    """The plan's own name of a quantity for a reader (``protocol.labels``, else a metric's ``label``), its unit included;
    ``""`` when the plan gives it none. A quantity with no such name is never printed by its code name: it is counted in
    its box's "and N more"."""
    labels = protocol.get("labels")
    text = labels.get(str(name)) if isinstance(labels, dict) else None
    if not (isinstance(text, str) and text.strip()):
        text = next((m.get("label") for m in protocol.get("metrics") or []
                     if isinstance(m, dict) and str(m.get("id")) == str(name) and isinstance(m.get("label"), str)), None)
    return " ".join(text.split()) if isinstance(text, str) and text.strip() else ""


def _has_unit(label: str) -> bool:
    return "(" in label


def _cut(lines: list[str], what: str, limit: int = MAX_LINES, hidden: int = 0) -> tuple[list[str], bool]:
    """At most ``limit`` lines; what is left, with the ``hidden`` entries the plan gives no reader's name, is counted in a
    last line "and N more <what>" (``what`` is a plural; one is said in the singular)."""
    extra = hidden
    if len(lines) + (1 if extra else 0) > limit:
        keep = limit - 1
        extra += len(lines) - keep
        lines = lines[:keep]
    if not extra:
        return lines, False
    noun = what[:-1] if extra == 1 and what.endswith("s") and not what.endswith("ss") else what
    return lines + [f"and {extra} more {noun}".rstrip() if lines else f"{extra} {noun}".rstrip()], True


def _cap_boxes(boxes: list[Box], what: str, limit: int) -> tuple[list[Box], bool]:
    """At most ``limit`` boxes: the last one kept names the rest."""
    if len(boxes) <= limit:
        return boxes, False
    rest = boxes[limit - 1:]
    names = [b.title for b in rest]
    lines, _ = _cut(names, "", 3)
    lines = [ln.rstrip() for ln in lines]
    return boxes[: limit - 1] + [Box(f"and {len(rest)} more {what}", lines, source="+")], True


def _runs_line(protocol: dict[str, Any], runs_ran: tuple[int, int] | None) -> tuple[str, bool]:
    """``("Runs per setting: ...", whether it shows the runs that ran)``: the plan's count, as the plan states it, when FI's
    ledger holds that many at every setting or holds none (``runs_ran``: the fewest and the most runs of a setting in the
    ledger); otherwise the ledger's runs, with the plan's count beside them. ``""`` when the plan states no count."""
    runs = protocol.get("runs_per_setting")
    if not (_is_num(runs) and runs):
        return "", False
    fewest, most = _search.runs_range(_search.study_grid(protocol), runs)
    if runs_ran is None or (runs_ran[0], runs_ran[1]) == (fewest, most):
        return "Runs per setting: " + (_num(fewest) if fewest == most else f"{_num(fewest)} to {_num(most)}"), False
    low, high = int(runs_ran[0]), int(runs_ran[1])
    ran = f"{low}" if low == high else f"{low} to {high}"
    return f"Runs per setting: {ran} (plan: {_num(runs)})", True


def _settings_held(protocol: dict[str, Any], runs_ran: tuple[int, int] | None = None) -> tuple[list[str], int]:
    """The values the study holds fixed that the plan names for a reader, and how many others it holds (counted only).
    ``runs_ran``: the fewest and the most runs of a setting in FI's ledger (:func:`_runs_line`)."""
    out: list[str] = []
    hidden = 0
    line, _ran = _runs_line(protocol, runs_ran)
    if line:
        out.append(line)
    held: list[tuple[str, Any]] = []
    grid = protocol.get("grid")
    if isinstance(grid, dict):
        varied = _varied_ids(protocol)
        for key, vals in grid.items():
            if key in varied:
                continue
            held.append((key, vals[0] if isinstance(vals, list) and len(vals) == 1 else
                         vals if not isinstance(vals, list) else None))
    search = protocol.get("optimisation")
    fixed = search.get("fixed") if isinstance(search, dict) else None
    if isinstance(fixed, dict):
        # a value the search holds for its own design search, which the study's scan or each run varies, is not held
        varied = _varied_ids(protocol)
        held += [(k, v) for k, v in fixed.items() if str(k) not in varied]
    constants = protocol.get("constants")
    if isinstance(constants, dict):
        held += [(k, v) for k, v in constants.items() if _is_num(v)]
    for key, val in held:
        label = _label(protocol, key)
        if label and (_is_num(val) or isinstance(val, str) and len(val) <= 24):
            out.append(f"{label}: {_value(val)}")
        elif val is not None:
            hidden += 1
    return out, hidden


def _varied_ids(protocol: dict[str, Any]) -> set[str]:
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    varied = {str(k) for k, v in grid.items() if isinstance(v, list) and len(v) > 1}
    for sub in protocol.get("sub_studies") or []:
        if isinstance(sub, dict):
            varied |= {str(v) for v in sub.get("vary") or [] if str(v) in grid}
    return varied | set(_search_varied(protocol))


def _search_varied(protocol: dict[str, Any]) -> dict[str, Any]:
    """``{setting: values}`` a search study varies besides its design variables: its coarse scan's settings of more than
    one value (``optimisation.grid``) and what each run computes over (``optimisation.in_each_run``)."""
    search = protocol.get("optimisation") if isinstance(protocol.get("optimisation"), dict) else {}
    out: dict[str, Any] = {}
    for part in ("grid", "in_each_run"):
        block = search.get(part)
        if isinstance(block, dict):
            out.update({str(k): v for k, v in block.items() if isinstance(v, list) and len(v) > 1})
    return out


WITHIN_RUN = "Varied within each run"


def _within_run(protocol: dict[str, Any]) -> dict[str, list[Any]]:
    """``{setting: values}`` every run of the study goes through itself (``protocol.in_each_run``: two models of the same
    system, a sweep), those of more than one value."""
    inside = protocol.get("in_each_run")
    return {str(k): v for k, v in inside.items() if isinstance(v, list) and len(v) > 1} if isinstance(inside, dict) else {}


def _inputs(protocol: dict[str, Any], runs_ran: tuple[int, int] | None = None) -> tuple[list[Box], str, bool]:
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    search = protocol.get("optimisation") if isinstance(protocol.get("optimisation"), dict) else None
    subs = [s for s in protocol.get("sub_studies") or [] if isinstance(s, dict) and s.get("vary")]
    boxes: list[Box] = []
    cut = False
    shape = ""
    variables = [v for v in (search or {}).get("design_variables") or [] if isinstance(v, dict) and v.get("name")]
    if variables:
        shape = "search"
        lines = []
        for v in variables:
            label = _label(protocol, v["name"])
            if not label:
                continue
            span = f"{_num(v.get('low'))} to {_num(v.get('high'))}" if v.get("low") is not None and v.get("high") is not None \
                else "searched"
            unit = str(v.get("unit") or "").strip()
            if unit and unit.lower() not in ("dimensionless", "-", "none") and not _has_unit(label):
                span += f" {unit}"
            lines.append(f"{label}: {span}")
        lines, cut = _cut(lines, "design variables", hidden=len(variables) - len(lines))
        boxes.append(Box("Design search over", lines, source="optimisation.design_variables"))
        scanned = _search_varied(protocol)
        named = [f"{_label(protocol, k)}: {_values(v)}" for k, v in scanned.items() if _label(protocol, k)]
        if scanned:
            more, c = _cut(named, "settings", hidden=len(scanned) - len(named))
            cut = cut or c
            boxes.append(Box("Settings varied", more, source="optimisation.grid, optimisation.in_each_run"))
    elif subs:
        shape = "sub_studies"
        for i, sub in enumerate(subs):
            keys = [str(x) for x in sub.get("vary") or []]
            lines = [f"{_label(protocol, k)}: {_values(grid[k])}" if k in grid else _label(protocol, k)
                     for k in keys if _label(protocol, k)]
            lines, c = _cut(lines, "settings", hidden=len(keys) - len(lines))
            cut = cut or c
            boxes.append(Box(_text(sub.get("name") or f"sub-study {i + 1}"), lines, source=f"sub_studies[{i}]"))
        boxes, c = _cap_boxes(boxes, "sub-studies", MAX_BOXES - 1)
        cut = cut or c
    else:
        varied = [k for k, v in grid.items() if isinstance(v, list) and len(v) > 1]
        if varied:
            shape = "grid"
            named = [f"{_label(protocol, k)}: {_values(grid[k])}" for k in varied if _label(protocol, k)]
            lines, cut = _cut(named, "settings", hidden=len(varied) - len(named))
            boxes.append(Box("Settings varied", lines, source="grid"))
    if not boxes:
        return [], "", False
    if shape != "search":  # a search's own are among its settings varied, above
        inside = _within_run(protocol)
        named = [f"{_label(protocol, k)}: {_values(v)}" for k, v in inside.items() if _label(protocol, k)]
        if named:
            lines, c = _cut(named, "settings", hidden=len(inside) - len(named))
            cut = cut or c
            boxes.append(Box(WITHIN_RUN, lines, source="in_each_run"))
    held, hidden = _settings_held(protocol, runs_ran)
    if held or hidden:
        lines, c = _cut(held, "held fixed", hidden=hidden)
        cut = cut or c
        ran = _runs_line(protocol, runs_ran)[1]
        boxes.append(Box("Held fixed", lines, source="runs_per_setting" + (" and FI's trial ledger" if ran else "")
                         + ", grid, optimisation.fixed, constants"))
    return boxes, shape, cut


def _statuses(steps_record: Any, layout_record: Any) -> dict[str, str]:
    """``{equation or step id: status}`` from FI's record of the function steps; empty when the code was written whole."""
    if isinstance(layout_record, dict) and layout_record.get("fell_back"):
        return {}
    if not isinstance(steps_record, dict) or steps_record.get("status") == "fell_back":
        return {}
    out: dict[str, str] = {}
    for entry in (steps_record.get("functions") or {}).values():
        if isinstance(entry, dict) and entry.get("equation"):
            out[str(entry["equation"])] = str(entry.get("status") or "")
    return out


def _step_ranks(protocol: dict[str, Any], steps: list[dict[str, Any]]) -> list[int]:
    """The order in which a list of steps keeps its entries when it is cut: by turns a step whose card gives a result the
    study reports as its ``output`` (the main results first) and a step that computes the model's data (its card ``uses``
    an equation of role ``generates``), then the others as the plan lists them."""
    reported = list(_reported(protocol)[0])
    model = protocol.get("model") if isinstance(protocol.get("model"), dict) else {}
    generates = {str(e["id"]) for e in model.get("equations") or []
                 if isinstance(e, dict) and e.get("id") and e.get("role") == "generates"}
    gives: list[tuple[int, int]] = []
    simulates: list[int] = []
    for i, step in enumerate(steps):
        words = set(re.findall(r"\w+", str(step.get("output") or "")))
        first = next((n for n, name in enumerate(reported) if name in words), None)
        if first is not None:
            gives.append((first, i))
        elif generates & {str(u) for u in step.get("uses") or []}:
            simulates.append(i)
    order: list[int] = []
    for pair in zip_longest([i for _, i in sorted(gives)], simulates):
        order += [i for i in pair if i is not None]
    order += [i for i in range(len(steps)) if i not in order]
    return [order.index(i) for i in range(len(steps))]


def _cut_ranked(box: Box, limit: int) -> Box:
    """``box`` with at most ``limit`` lines of its ranked entries, in the order they have there: those of the best ranks,
    and how many are left out."""
    keep = len(box.ranked)
    if keep + (1 if box.hidden else 0) > limit:
        keep = limit - 1
    kept = set(sorted(rank for rank, _ in box.ranked)[:keep])
    out = [text for rank, text in box.ranked if rank in kept]
    lines, short = _cut(out, box.what, limit, hidden=box.hidden + len(box.ranked) - len(out))
    return replace(box, lines=lines, short=short)


def _computation(protocol: dict[str, Any], steps_record: Any, layout_record: Any) -> tuple[list[Box], bool, bool]:
    model = protocol.get("model") if isinstance(protocol.get("model"), dict) else {}
    status = _statuses(steps_record, layout_record)
    steps = [s for s in model.get("steps") or [] if isinstance(s, dict) and str(s.get("name") or "").strip()]
    equations = [e for e in model.get("equations") or [] if isinstance(e, dict) and e.get("id")]
    boxes: list[Box] = []
    dashed = cut = False
    if isinstance(model.get("summary"), str) and model["summary"].strip():
        boxes.append(Box("Model", [_text(model["summary"])], source="model.summary", wrap=MODEL_WRAP,
                         chars=MODEL_CHARS))
    # An equation is shown by the name the plan gives it; the plan's ids (E1, E2, ...) say nothing to a reader, so a plan
    # that records only ids and formulas gives no equations box.
    named = [_text(e.get("name") or e.get("title")) for e in equations
             if str(e.get("name") or e.get("title") or "").strip()]
    if len(steps) > MAX_BOXES - (1 if named else 0):  # too many steps for a box each: one box lists them
        rows = [_text(s["name"]) + (" (its check did not pass)" if status.get(str(s.get("id") or "")) == "failed" else "")
                for s in steps]
        ranked = list(zip(_step_ranks(protocol, steps), rows))
        boxes.append(_cut_ranked(Box("Steps of the method", source="model.steps", ranked=ranked, what="steps"), MAX_LINES))
    else:
        for s in steps:
            ident = str(s.get("id") or "")
            failed = status.get(ident) == "failed"
            dashed = dashed or failed
            boxes.append(Box(_text(s["name"]), ["its check did not pass"] if failed else [], dashed=failed,
                             source=f"model.steps.{ident}"))
    if named:
        lines, c = _cut(named, "equations", 4, hidden=len(equations) - len(named))
        cut = cut or c
        boxes.append(Box("Model equations", lines, source="model.equations"))
    return boxes, dashed, cut


def _main_results(protocol: dict[str, Any]) -> list[str]:
    """The ids of the study's main results, as the plan records them: those the tables it was asked for show, the results
    that answer its dependent variables (``dependent_map``) and the one its precision target is for, in that order."""
    out: list[str] = []
    for table in protocol.get("tables") or [] if isinstance(protocol.get("tables"), list) else []:
        shows = table.get("shows") if isinstance(table, dict) else None
        out += [str(x) for x in ([shows] if isinstance(shows, str) else shows if isinstance(shows, list) else [])]
    answers = protocol.get("dependent_map")
    for row in answers.values() if isinstance(answers, dict) else []:
        by = row.get("by") if isinstance(row, dict) else None
        out += [str(x) for x in ([by] if isinstance(by, str) else by if isinstance(by, list) else [])]
    precision = protocol.get("precision")
    out += [str(precision.get("metric") or "").strip()] if isinstance(precision, dict) else []
    return [i for i in dict.fromkeys(out) if i]


def _reported(protocol: dict[str, Any]) -> tuple[dict[str, int], set[str]]:
    """``({id: rank}, main)``: what the study reports, the most important first, and the main results among them
    (:func:`_main_results`).

    A declared result is reported whatever its role, except a diagnostic (a number kept to check the code) that is not
    among the main ones: a probability is often a ``physical_bound``. A theory value (role ``reference``, never a result the
    plan compares with a formula: :func:`core.contract.settled_role`) comes after the measured results; among the main ones
    a measured time or a diagnostic (a standard error a table shows) comes last. A derived quantity is reported when it is a
    result or a main one."""
    roles = _contract.raw_roles(protocol)
    main = _main_results(protocol)
    entries = {str(m["id"]): m for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("id")}
    derived = {str(d["id"]): str(d.get("role") or "result") for d in protocol.get("derived") or []
               if isinstance(d, dict) and d.get("id")}
    later = {"timing": 1, "reference": 2}
    keyed: list[tuple[tuple[int, int, int], str]] = []
    for ident in entries:
        role = roles.get(ident, "result")
        if ident in main:
            keyed.append(((0, 1 if role in ("timing", "diagnostic") else 0, main.index(ident)), ident))
        elif role != "diagnostic":
            keyed.append(((1, later.get(role, 0), 0), ident))
    for ident, role in derived.items():
        if ident not in entries and (ident in main or role == "result"):
            keyed.append(((0, 0, main.index(ident)) if ident in main else (1, 0, 0), ident))
    ranked = [ident for _, ident in sorted(keyed, key=lambda k: k[0])]  # stable: the plan's order within a rank
    return {ident: n for n, ident in enumerate(ranked)}, set(main) & set(ranked)


def _results(protocol: dict[str, Any]) -> tuple[list[Box], bool]:
    boxes: list[Box] = []
    cut = False
    search = protocol.get("optimisation") if isinstance(protocol.get("optimisation"), dict) else None
    objective = (search or {}).get("objective")
    if isinstance(objective, dict) and objective.get("quantity"):
        label = _label(protocol, objective["quantity"])
        unit = str(objective.get("unit") or "").strip()
        if label and unit and not _has_unit(label):
            label += f" ({unit})"
        lines = [f"{str(objective.get('direction') or 'optimise').strip()} {label or 'the objective the plan names'}"]
        constraints = [c for c in (search or {}).get("constraints") or []
                       if isinstance(c, dict) and c.get("quantity") and c.get("limit") is not None]
        shown = [f"with {_label(protocol, c['quantity'])} {c['limit']}" for c in constraints
                 if _label(protocol, c["quantity"])]
        lines, c = _cut(lines + shown, "conditions", hidden=len(constraints) - len(shown))
        cut = cut or c
        boxes.append(Box("Objective", lines, source="optimisation.objective"))
    ranks, main = _reported(protocol)
    groups: dict[str, list[tuple[int, str]]] = {}  # each box's results as (rank, label), "" for one with no reader's name
    titles: dict[str, tuple[str, str]] = {}
    for m in protocol.get("metrics") or []:
        if not isinstance(m, dict) or str(m.get("id")) not in ranks:
            continue
        family = _text(m.get("family") or "")
        label = _label(protocol, m["id"])
        unit = str(m.get("physical_unit") or "").strip()
        if label and unit and not _has_unit(label):
            label += f" ({unit})"
        titles[f"metrics:{family}"] = (family[:1].upper() + family[1:] if family else "Results", f"metrics:{family}")
        groups.setdefault(f"metrics:{family}", []).append((ranks[str(m["id"])], label))
    declared = {str(m.get("id")) for m in protocol.get("metrics") or [] if isinstance(m, dict)}
    for d in protocol.get("derived") or []:
        if not isinstance(d, dict) or str(d.get("id")) not in ranks or str(d.get("id")) in declared:
            continue
        # its short title, as the paper's tables name it; its ``label`` is a sentence that defines it and was cut in the box
        label = _rbs.plain_label(protocol, str(d["id"]), "") or (_text(d["label"]) if isinstance(d.get("label"), str) else "")
        titles["derived"] = ("Worked out from the runs", "derived")
        groups.setdefault("derived", []).append((ranks[str(d["id"])], label))
    # a group with a main result comes before one with none; what is worked out from the runs comes after what they give
    best = {key: min(rank for rank, _ in rows) for key, rows in groups.items()}
    for key in sorted(groups, key=lambda k: (best[k] >= len(main), k == "derived", best[k])):
        labels = [label for _, label in sorted(groups[key], key=lambda r: r[0])]
        named = [label for label in labels if label]
        # five results are shown whole: cut to three and "and 2 more" they would take one line less
        boxes.append(_cut_ranked(Box(titles[key][0], source=titles[key][1], ranked=list(enumerate(named)), what="results",
                                     hidden=len(labels) - len(named)), 5 if len(labels) == 5 else 4))
    boxes, c = _cap_boxes(boxes, "result groups", MAX_BOXES)
    return boxes, cut or c


def build(protocol: Any, steps_record: Any = None, layout_record: Any = None,
          runs_ran: tuple[int, int] | None = None) -> tuple[Flow | None, str]:
    """The flow the figure draws, from the records (pure: no file is read or written), or ``(None, why)`` when the records
    are too thin for a flow: no frozen plan, nothing the study varies or searches over, or no result it reports.
    ``runs_ran``: the fewest and the most runs of a setting in FI's trial ledger (``None``: no ledger); when they are not
    the plan's count, the figure shows them with the plan's count beside them."""
    if not isinstance(protocol, dict) or not protocol:
        return None, "the study has no frozen plan to draw its set-up from"
    inputs, shape, cut_in = _inputs(protocol, runs_ran)
    if not inputs:
        return None, "the plan names no setting the study varies and no design it searches over"
    results, cut_out = _results(protocol)
    if not results:
        return None, "the plan names no result the study reports"
    steps, dashed, cut_steps = _computation(protocol, steps_record, layout_record)
    columns = {"inputs": inputs, **({"computation": steps} if steps else {}), "results": results}
    # a title or entry is kept to a few lines' worth before anything measures it (a plan's label can be any length)
    columns = {col: [replace(b, title=_short(b.title), lines=[_short(ln, b.chars) for ln in b.lines],
                             ranked=[(rank, _short(ln)) for rank, ln in b.ranked],
                             wrap=SETTING_WRAP if col == "inputs" else b.wrap) for b in boxes]
               for col, boxes in columns.items()}
    return Flow(columns, shape, dashed=dashed, cut=cut_in or cut_out or cut_steps,
                runs_ran=_runs_line(protocol, runs_ran)[1] and any(b.title == "Held fixed" for b in inputs),
                main_first=bool(_reported(protocol)[1]),
                unsaid=(shape != "search" and bool(_within_run(protocol))
                        and not any(b.title == WITHIN_RUN for b in inputs))), ""


def _short(text: str, most: int = MAX_CHARS) -> str:
    """``text`` cut to ``most`` characters after a whole word, ending "..." when cut."""
    text = str(text)
    if len(text) <= most:
        return text
    head = text[:most]
    return (head.rsplit(" ", 1)[0] if " " in head else head).rstrip() + " ..."


#: What the caption adds when the figure shows the runs per setting that ran rather than the plan's count.
RUNS_RAN_SAYS = "The runs per setting are those the run recorded, with the planned count beside them."


def caption_of(flow: Flow) -> str:
    """FI's caption for the flow, from what the figure shows (no number is in it: the figure itself holds the plan's)."""
    scans = any(b.title == "Settings varied" for b in flow.columns.get("inputs", []))
    inside = any(b.title == WITHIN_RUN for b in flow.columns.get("inputs", []))
    left = {"search": "the design variables it searches over" + (", the settings it varies" if scans else "")
                      + " and the values it holds fixed",
            "sub_studies": "its sub-studies with the settings each one varies, " + ("what varies within each run " if inside else "")
                           + "and the values it holds fixed",
            "grid": "the settings it varies" + (", also within each run," if inside else "")
                    + " and the values it holds fixed"}.get(flow.shape, "its inputs")
    parts = [f"Set-up of the study as planned (not a result of the run): {left} (left)"]
    if "computation" in flow.columns:
        sources = [b.source for b in flow.columns["computation"]]
        steps = any(x.startswith("model.steps") for x in sources)
        equations = "model.equations" in sources
        what = " and ".join([w for w, there in (("steps", steps), ("equations", equations)) if there])
        said = [w for w in ("its model" if "model.summary" in sources else "",
                            f"the {what} of its computation that the plan describes one by one" if what else "") if w]
        parts.append(" and ".join(said) + " (middle)")
    parts.append("and the results it reports (right)")
    text = ", ".join(parts[:-1]) + (", " if len(parts) > 2 else " ") + parts[-1] + "."
    if flow.dashed:
        text += " A dashed box is a step whose own check did not pass before the run."
    if flow.cut or any(b.short for boxes in flow.columns.values() for b in boxes):
        text += ' A list that ends with "more" leaves entries out; the plan lists them all.'
        if flow.main_first and any(b.short or b.source == "+" for b in flow.columns["results"]):
            text += " The main results come first."
    if flow.unsaid:
        text += " What also varies within each run is not drawn."
    if flow.runs_ran:
        text += " " + RUNS_RAN_SAYS
    return text


# --------------------------------------------------------------------------------------------------- drawing


#: A word of a label: a ``$...$`` span (spaces inside it included) with the characters joined to it, or any other run
#: of non-space characters.
_TOKEN = re.compile(r"[^\s$]*(?:\$[^$]*\$[^\s$]*)+|\S+")


def _plain(text: str) -> str:
    return text.replace("$", "").replace("\\", "")


class _Painter:
    """Text measured and drawn on one matplotlib ``Figure`` (no pyplot: nothing process-wide is touched)."""

    def __init__(self, height_in: float) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(WIDTH_IN, height_in), dpi=DPI, facecolor="white")
        self.canvas = FigureCanvasAgg(self.fig)
        self.renderer = self.canvas.get_renderer()

    def text(self, x: float, y: float, s: str, *, size: float, bold: bool = False, **kw: Any) -> Any:
        s = for_mathtext(s)
        t = self.fig.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal",
                          transform=self.fig.dpi_scale_trans, **kw)
        try:
            t.get_window_extent(self.renderer)
        except Exception:  # noqa: BLE001 -- mathtext the plan's label cannot be drawn in: its words, without the marks
            t.set_text(_plain(s))
            t.set_parse_math(False)
        return t

    def size(self, s: str, *, size: float, bold: bool = False, linespacing: float = 1.25) -> tuple[float, float]:
        t = self.text(0, 0, s, size=size, bold=bold, linespacing=linespacing)
        box = t.get_window_extent(self.renderer)
        t.remove()
        return box.width / DPI, box.height / DPI

    def wrap(self, entry: str, width: float, *, size: float, bold: bool = False, most: int = MAX_WRAP) -> list[str]:
        """``entry`` broken into lines at most ``width`` inches wide (a ``$...$`` span is never broken), at most
        ``most`` lines, the last cut with "..." when it does not fit."""
        lines: list[str] = []
        current = ""
        for word in _TOKEN.findall(entry):
            if len(lines) > most:
                break  # more lines than are kept: the rest is never measured
            trial = f"{current} {word}" if current else word
            if current and self.size(trial, size=size, bold=bold)[0] > width:
                lines.append(current)
                current = word
            else:
                current = trial
            while self.size(current, size=size, bold=bold)[0] > width and len(current) > 4:
                # a single word wider than the box: broken where it fits (a formula in it is then read as its words)
                current = _plain(current) if "$" in current else current
                cut = max(1, int(len(current) * width / max(self.size(current, size=size, bold=bold)[0], 1e-6)) - 1)
                under = current.rfind("_", 0, cut)  # a name in parts is broken after one of its parts
                cut = under + 1 if under > 0 else cut
                head, current = current[:cut], current[cut:]
                lines.append(head)
                if len(lines) > most:
                    current = ""
                    break
        if current:
            lines.append(current)
        if len(lines) > most:
            last = lines[most - 1]
            while last and self.size(last + " ...", size=size, bold=bold)[0] > width:
                last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]  # a word is left out whole
            lines = lines[: most - 1] + [last.rstrip() + " ..."]
        return lines


_PAD = 0.06
_GAP_Y = 0.09
_GAP_X = 0.40
_MARGIN = 0.05
_HEADER_H = 0.24


def _inside(extent: Any, x: float, y: float, w: float, h: float) -> bool:
    """Whether a text's drawn extent (pixels) lies inside the box at ``(x, y)`` of ``w`` by ``h`` inches."""
    tol = 0.5 / DPI
    return (extent.x0 / DPI >= x - tol and extent.x1 / DPI <= x + w + tol
            and extent.y0 / DPI >= y - tol and extent.y1 / DPI <= y + h + tol)


# One drawing at a time in the process: parallel quests (``--fleet``) draw from worker threads, and matplotlib's shared font
# and text caches are not documented as safe across threads. Holding it costs a fraction of a second per study.
_RENDER_LOCK = threading.Lock()


def render(flow: Flow, png: Path) -> list[dict[str, Any]]:
    """Draw ``flow`` to ``png`` (one drawing at a time in the process; see ``_RENDER_LOCK``)."""
    with _RENDER_LOCK:
        return _render(flow, png)


#: A box as laid out: the box, its title's and entries' lines, the title's height and the box's height (inches).
_Laid = tuple[Box, list[str], list[str], float, float]


def _column_width(columns: int) -> float:
    return (WIDTH_IN - 2 * _MARGIN - _GAP_X * (columns - 1)) / columns


def _lay(measure: _Painter, boxes: list[Box], inner: float) -> tuple[list[_Laid], float]:
    """The boxes of a column laid out at ``inner`` inches of text width, and the column's height."""
    rows: list[_Laid] = []
    for box in boxes:
        title = measure.wrap(box.title, inner, size=TITLE_PT, bold=True)
        single = len(box.lines) == 1 and box.source == "model.summary"  # one sentence, not a list
        body = [("" if single else "• " if k == 0 else "   ") + ln for entry in box.lines
                for k, ln in enumerate(measure.wrap(entry, inner - 0.16, size=BODY_PT, most=box.wrap))]
        th = measure.size("\n".join(title), size=TITLE_PT, bold=True)[1] if title else 0.0
        bh = measure.size("\n".join(body), size=BODY_PT)[1] if body else 0.0
        rows.append((box, title, body, th, _PAD * 2 + th + (0.04 + bh if body else 0.0)))
    return rows, sum(r[4] for r in rows) + _GAP_Y * (len(rows) - 1)


def _with_what_fits(flow: Flow) -> Flow:
    """``flow`` with as many entries of each cut list of steps or results as the figure has room for: a list grows only
    while its column is no taller than the tallest one, so showing more entries never makes the figure taller."""
    if not any(b.short and b.ranked for boxes in flow.columns.values() for b in boxes):
        return flow
    inner = _column_width(len(flow.columns)) - 2 * _PAD
    measure = _Painter(4.0)
    room = max(_lay(measure, boxes, inner)[1] for boxes in flow.columns.values())
    columns = {col: list(boxes) for col, boxes in flow.columns.items()}
    for boxes in columns.values():
        for i, box in enumerate(boxes):
            if not (box.short and box.ranked):
                continue
            for limit in range(len(box.ranked) + 1, len(box.lines), -1):
                boxes[i] = _cut_ranked(box, limit)
                if _lay(measure, boxes, inner)[1] <= room + 1e-6:
                    break
            else:
                boxes[i] = box
    return replace(flow, columns=columns)


def _render(flow: Flow, png: Path) -> list[dict[str, Any]]:
    """Draw ``flow`` into ``png``; returns each box as drawn (its column, title and lines after wrapping, dashed)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    names = list(flow.columns)
    col_w = _column_width(len(names))
    measure = _Painter(4.0)
    laid: dict[str, list[_Laid]] = {}
    heights: dict[str, float] = {}
    for col in names:
        laid[col], heights[col] = _lay(measure, flow.columns[col], col_w - 2 * _PAD)
    content = max(heights.values())
    height = _MARGIN * 2 + _HEADER_H + content
    paint = _Painter(height)
    fig = paint.fig
    top = height - _MARGIN - _HEADER_H
    drawn: list[dict[str, Any]] = []
    for i, col in enumerate(names):
        x0 = _MARGIN + i * (col_w + _GAP_X)
        fill, edge = _COLOURS[col]
        paint.text(x0 + col_w / 2, height - _MARGIN - 0.02, _HEADERS[col], size=HEADER_PT, bold=True,
                   ha="center", va="top", color="#222222")
        y = top - (content - heights[col]) / 2
        for box, title, body, th, h in laid[col]:
            fig.add_artist(FancyBboxPatch(
                (x0, y - h), col_w, h, boxstyle="round,pad=0,rounding_size=0.05", transform=fig.dpi_scale_trans,
                facecolor=fill, edgecolor=edge, linewidth=1.3 if box.dashed else 0.9,
                linestyle=(0, (4, 2.5)) if box.dashed else "solid"))
            texts = []
            if title:
                texts.append(paint.text(x0 + _PAD, y - _PAD, "\n".join(title), size=TITLE_PT, bold=True, va="top",
                                        ha="left", color="#111111", linespacing=1.25))
            if body:
                texts.append(paint.text(x0 + _PAD + 0.02, y - _PAD - th - 0.04, "\n".join(body), size=BODY_PT,
                                        va="top", ha="left", color="#222222", linespacing=1.25))
            # FI's own check of the drawing: every text inside its box (the box's padding aside)
            inside = all(_inside(t.get_window_extent(paint.renderer), x0, y - h, col_w, h) for t in texts)
            drawn.append({"column": col, "name": box.title, "entries": list(box.lines), "title": title, "lines": body,
                          "dashed": box.dashed, "from": box.source, "fits": inside})
            y -= h + _GAP_Y
        if i:
            mid = top - content / 2
            fig.add_artist(FancyArrowPatch(
                (x0 - _GAP_X + 0.05, mid), (x0 - 0.05, mid), transform=fig.dpi_scale_trans, arrowstyle="-|>",
                mutation_scale=14, linewidth=1.4, color="#444444"))
    png.parent.mkdir(parents=True, exist_ok=True)
    paint.canvas.print_png(str(png), metadata={"Software": None})
    return drawn


# --------------------------------------------------------------------------------------------------- the write stage's call


def _forget_copy(root: Path, old: dict[str, Any] | None) -> None:
    """Take FI's earlier copy out of ``figures/`` (only the file its record says it drew there)."""
    name = str((old or {}).get("file") or FILE)
    if old and _ours(root, old, name):
        (Path(root) / "figures" / name).unlink(missing_ok=True)


def draw(root: Path, run_figures: list[str] | None = None) -> dict[str, Any]:
    """Draw FI's set-up figure for the quest at ``root`` into ``.fi/`` and write its record; returns the record. Raises on
    a fault (:func:`draw_quietly` is the analysis stage's call)."""
    root = Path(root)
    record_path = root / ".fi" / RECORD
    record_path.parent.mkdir(parents=True, exist_ok=True)
    old = _record(root)
    png = _drawing(root)
    record: dict[str, Any] = {"schema": SCHEMA, "file": FILE, "drawn": False,
                              "protocol_sha256": _digest(_protocol_file(root)),
                              "ledger_sha256": _digest(root / "raw" / "ledger.jsonl")}
    flow, why = None, f"the run drew a figure of its own named {FILE}"
    if FILE not in {Path(str(f)).name for f in run_figures or []}:
        from . import disclosure as _disclosure
        from . import frozen_protocol as _frozen

        each = list(_disclosure.runs_each_setting(root).values())
        flow, why = build(_frozen.protocol_of(root), _json(root / ".fi" / "function_steps.json"),
                          _json(root / ".fi" / "code_layout.json"),
                          runs_ran=(min(each), max(each)) if each else None)
    if flow is None:
        # an earlier drawing of FI's is not shown for a plan that no longer gives one
        _forget_copy(root, old)
        png.unlink(missing_ok=True)
        record["why"] = why
        record_path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        return record
    with _RENDER_LOCK:  # measured with matplotlib's text caches, as the drawing is
        flow = _with_what_fits(flow)
    boxes = render(flow, png)
    record.update(drawn=True, png_sha256=_digest(png), caption=caption_of(flow), shape=flow.shape, boxes=boxes)
    if old and old.get("png_sha256") != record["png_sha256"]:
        _forget_copy(root, old)  # the write stage copies the new drawing
    record_path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return record


def draw_quietly(root: Path, run_figures: list[str] | None, log: Any = None) -> None:
    """:func:`draw` for the analysis stage: a fault is recorded (one ``QUALITY.md`` line) and logged, never raised."""
    old = None
    try:
        old = _record(root)
        record = draw(Path(root), run_figures)
        if log is not None:
            if record.get("drawn"):
                log.info("[analyze] FI drew the study's set-up figure from its records (numbered before the run's figures)")
            else:
                log.info("[analyze] no set-up figure: %s", record.get("why"))
    except Exception as exc:  # noqa: BLE001 -- the figure is extra: a paper without it is today's paper
        try:
            _forget_copy(Path(root), old)
            _drawing(root).unlink(missing_ok=True)
            path = Path(root) / ".fi" / RECORD
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"schema": SCHEMA, "file": FILE, "drawn": False,
                                        "why": f"FI could not draw it ({type(exc).__name__})"}), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        if log is not None:
            log.warning("[analyze] the set-up figure could not be drawn (%r); the study goes on without it", exc)


def place_quietly(root: Path, log: Any = None, record_name: str = RECORD) -> None:
    """The write stage's call: FI's drawing, when the study shows it (:func:`shown`), copied into ``figures/`` where the
    paper, the poster and the slides embed it. Nothing is drawn here, so the numbers the analysis was given stand. Never
    raises. ``record_name``: another set-up figure's record (the picture of the thing studied), placed before this chart,
    which goes into ``figures/`` only when that picture is not shown."""
    record: dict[str, Any] | None = None
    try:
        root = Path(root)
        record = _record(root, record_name)
        from . import setup_schematic as _schematic

        if not _drawn_now(root, record):
            _forget_copy(root, record)
            return
        if record_name == RECORD and shown(root, _schematic.RECORD):
            _forget_copy(root, record)
            if record.pop("placed", None) is not None:  # not a copy that failed: it may be placed at a later write
                _write_record(root, record, record_name)
            return
        target = root / "figures" / str(record["file"])
        if _digest(target) != str(record["png_sha256"]):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_drawing(root, str(record["file"])), target)
        placed = _ours(root, record, str(record["file"]))
        if placed:
            record.pop("why", None)
        else:
            record["why"] = "FI could not put it in figures/"
        record["placed"] = placed
        _write_record(root, record, record_name)
    except Exception as exc:  # noqa: BLE001
        # the copy failed: the record says so, so no figure number, paper, poster or slide counts a set-up figure
        try:
            if record is not None and record.get("drawn"):
                record.update(placed=False, why=f"FI could not put it in figures/ ({type(exc).__name__})")
                _write_record(Path(root), record, record_name)
        except Exception:  # noqa: BLE001
            pass
        if log is not None:
            log.warning("[write] the set-up figure could not be put in figures/ (%r); the paper goes without it", exc)


def _write_record(root: Path, record: dict[str, Any], name: str = RECORD) -> None:
    (Path(root) / ".fi" / name).write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")


__all__ = ["FILE", "RECORD", "RUNS_RAN_SAYS", "Box", "Flow", "build", "caption", "caption_for", "caption_of", "draw", "draw_quietly",
           "figures", "place_quietly", "quality_line", "render", "shown", "without"]
