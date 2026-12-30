"""What a saved figure draws -- its panel layout and its line styles -- stated by FI from its own records.

A writer who describes a figure in words gets the layout wrong ("the upper panel" for two panels side by side, "dotted
baseline curves" in a figure that draws none) because it has not seen the picture. A check that reads the caption's words
afterwards needs a new exception for every new wording. The root fix is the one ``{{run_time}}`` uses: the
fact comes from FI's records, not from the writer.

The records are the ones the plot-style recorder (``core/plot_style.py::_fi_recording_savefig``) leaves next to each
figure in ``.fi/figure_records/``: ``<stem>.json`` (each panel's place on the figure and its axis labels) and
``<stem>.seed0.json`` (each panel's lines with their line style, marker and label). This module turns them into two plain
sentences per figure, which the paper gets through placeholders (:mod:`core.paper_facts`):

* ``{{figure:<stem>:layout}}`` -- "two panels side by side (left: "A"; right: "B")".
* ``{{figure:<stem>:lines}}`` -- "solid lines and markers are drawn; no dotted or dashed line is drawn".

There is no check of a caption's own words against these records: a live run showed it misreading a negated sentence
("no dotted line is drawn") as naming a dotted line, and a position word can be negated the same way ("not in the upper
panel"). The fix is that the writer need not type these facts at all.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from . import math_safe_cut as _math_safe
from . import plot_style as _ps

#: A figure of the run in a paper, its caption and any attribute block pandoc reads after it (``{width=...}``). FI places
#: these and writes their captions from its records (``core/engine.py:_place_figures``), so a check of the writer's own
#: words leaves them out. The caption may hold any bracket; it never holds ``](``, which ends it.
RUN_FIGURE_RE = re.compile(r"!\[(?:(?!\]\()[^\n])*\]\((?:\./)?figures/[^)\s]+\)(?:\{[^}\n]*\})?")

#: Where the recorder leaves its files, under the quest's ``.fi`` folder (= ``core.plot_style.RECORDS_DIRNAME``).
RECORDS_DIR = Path(".fi") / "figure_records"
KINDS = ("layout", "lines")

#: matplotlib's line styles as a reader names them.
_STYLE_WORDS = {"-": "solid", "solid": "solid", "--": "dashed", "dashed": "dashed", ":": "dotted", "dotted": "dotted",
                "-.": "dash-dotted", "dashdot": "dash-dotted"}
_NO_LINE = ("none", "", " ")
_NO_MARKER = ("none", "", " ")
#: Two panel boxes (figure coordinates) closer than this are one panel drawn twice (twin axes).
_SAME = 1e-3
_NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _one(text: Any, limit: int = 50) -> str:
    out = " ".join(str(text or "").split())
    if len(out) <= limit:
        return out
    return _math_safe.head_before_math(out, limit - 3).rstrip() + "..."


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    """The part of the shorter of two intervals that the other covers, 0 to 1."""
    shorter = min(a1 - a0, b1 - b0)
    if shorter <= 0:
        return 0.0
    return max(0.0, min(a1, b1) - max(a0, b0)) / shorter


def blank_panels(record: Any, lines_data: Any) -> set[int]:
    """The positions of the panels of ``record`` that hold nothing: no line, no shape, no legend and no text on them in
    the line file (``lines_data``). Such a panel is a place the figure was made with and left unused (a 2 by 2 grid with
    three plots), so it is not counted as a panel the figure shows. Empty when the line file is missing or does not match."""
    shown = record.get("axes") if isinstance(record, dict) else None
    drawn = lines_data.get("axes") if isinstance(lines_data, dict) else None
    if not isinstance(shown, list) or not isinstance(drawn, list) or len(shown) != len(drawn):
        return set()
    return {i for i, (a, b) in enumerate(zip(shown, drawn))
            if isinstance(a, dict) and isinstance(b, dict) and not b.get("lines") and not b.get("draws_other")
            and not b.get("legend") and not b.get("has_text") and not a.get("series")}


def panel_draws_nothing(ax: Any) -> bool:
    """Whether FI's record of one panel says it shows no data: blank (no line, shape, legend or text on it), hidden, a
    colorbar's axes, or every line it was given has no point on it. A panel whose record lists no series (an image, a
    histogram) is not known to be empty, so it is not. The one rule for both the caption's description and its layout
    sentence, so they cannot disagree on which panels exist."""
    if not isinstance(ax, dict):
        return False
    if ax.get("blank") or ax.get("hidden") or ax.get("colorbar"):
        return True
    series = [s for s in ax.get("series") or [] if isinstance(s, dict)]
    return bool(series) and not ax.get("unlabelled_lines") and all(s.get("shows") == "no points" for s in series)


def _panel_words(ax: Any) -> str:
    """How a caption names one panel, from the saved axes: its title, in quotes, when it has one; otherwise what its axes
    say, worded as axis labels (``y axis "..." , x axis "..."``). An axis label is never presented as a title."""
    title = _one(ax.get("title")) if isinstance(ax, dict) else ""
    if title:
        return f'"{title}"'
    parts = [f'{side} axis "{text}"' for side, text in (("y", _one(ax.get("ylabel"))), ("x", _one(ax.get("xlabel")))) if text]
    return ", ".join(parts)


def _boxes(record: Any, skip: set[int] | None = None) -> list[dict[str, Any]]:
    """The distinct panels of a figure record: ``place`` (x, y, width, height in figure coordinates, y up), a name and
    ``axes``, the positions in the record of the axes drawn there. A twin axis shares its panel's box and is one panel; a small box inside another (an inset) is not a panel."""
    panels: list[dict[str, Any]] = []
    for k, ax in enumerate((record.get("axes") if isinstance(record, dict) else None) or []):
        if skip and k in skip:
            continue
        place = ax.get("place") if isinstance(ax, dict) else None
        if not (isinstance(place, list) and len(place) == 4 and all(_num(v) for v in place)):
            continue
        twin = next((p for p in panels if all(abs(a - b) < _SAME for a, b in zip(place, p["place"]))), None)
        if twin is not None:
            twin["axes"].append(k)
            continue
        panels.append({"place": [float(v) for v in place], "name": _panel_words(ax), "axes": [k]})
    insets = []
    for p in panels:
        x, y, w, h = p["place"]
        for q in panels:
            if q is p:
                continue
            qx, qy, qw, qh = q["place"]
            if qw * qh > w * h and qx - _SAME <= x and qy - _SAME <= y and x + w <= qx + qw + _SAME \
                    and y + h <= qy + qh + _SAME:
                insets.append(p)
                break
    return [p for p in panels if p not in insets]


def _skipped_panels(record: Any, lines_data: Any) -> set[int]:
    """The positions of the panels the layout does not count: those of :func:`blank_panels` and those
    :func:`panel_draws_nothing` says show no data."""
    axes = record.get("axes") if isinstance(record, dict) else None
    empty = {i for i, ax in enumerate(axes) if panel_draws_nothing(ax)} if isinstance(axes, list) else set()
    return blank_panels(record, lines_data) | empty


def layout(record: Any, lines_data: Any = None) -> dict[str, Any] | None:
    """``{"panels", "arrangement", "rows", "cols", "names", "axes"}`` of a figure record, the panels in reading order (top
    row first, left to right), ``axes`` the positions in the record of the axes of each; ``arrangement`` is ``single``, ``side_by_side`` (one row), ``stacked`` (one column) or
    ``grid``. ``None`` when the record holds no panel boxes (an old record), so nothing is said."""
    panels = _boxes(record, _skipped_panels(record, lines_data))
    if not panels:
        return None
    for p in panels:
        x, y, w, h = p["place"]
        p["x0"], p["x1"], p["y0"], p["y1"] = x, x + w, y, y + h

    def groups(lo: str, hi: str) -> list[list[dict[str, Any]]]:
        out: list[list[dict[str, Any]]] = []
        for p in sorted(panels, key=lambda p: (p[lo] + p[hi])):
            for g in out:
                if _overlap(p[lo], p[hi], g[0][lo], g[0][hi]) > 0.5:
                    g.append(p)
                    break
            else:
                out.append([p])
        return out

    rows, cols = groups("y0", "y1"), groups("x0", "x1")
    n = len(panels)
    arrangement = ("single" if n == 1 else "side_by_side" if len(rows) == 1 else "stacked" if len(cols) == 1
                   else "grid")
    order = sorted(panels, key=lambda p: (-round((p["y0"] + p["y1"]) / 2 * 20), p["x0"]))
    if arrangement == "grid":
        top_first = sorted(rows, key=lambda g: -sum(p["y0"] + p["y1"] for p in g) / len(g))
        order = [p for g in top_first for p in sorted(g, key=lambda p: p["x0"])]
    elif arrangement == "side_by_side":
        order = sorted(panels, key=lambda p: p["x0"])
    elif arrangement == "stacked":
        order = sorted(panels, key=lambda p: -(p["y0"] + p["y1"]))
    return {"panels": n, "arrangement": arrangement, "rows": len(rows), "cols": len(cols),
            "names": [p["name"] for p in order], "axes": [p["axes"] for p in order]}


_ROW_WORDS = {2: ("top", "bottom"), 3: ("top", "middle", "bottom")}
_COL_WORDS = {2: ("left", "right"), 3: ("left", "centre", "right")}


def _place_words(got: dict[str, Any]) -> list[str]:
    """The words for each panel's place, in reading order ("left"; "top right"), for a full layout of up to three rows and
    three columns; [] for any other, whose panels are counted."""
    rows, cols = got["rows"], got["cols"]
    if got["panels"] < 2 or got["panels"] != rows * cols or max(rows, cols) > 3:
        return []
    return [" ".join(w for w in (_ROW_WORDS[rows][r] if rows > 1 else "", _COL_WORDS[cols][c] if cols > 1 else "") if w)
            for r in range(rows) for c in range(cols)]


def panel_places(record: Any, lines_data: Any = None) -> dict[int, str]:
    """``{position in the record: "the left panel" / "panel 4"}``: the axes of each panel by the name the layout sentence
    gives it, so a caption's sentences and its layout sentence name one panel one way. Axes the layout does not count (an
    inset, one with no box) are not in it."""
    got = layout(record, lines_data)
    if got is None:
        return {}
    words = _place_words(got)
    return {k: f"the {words[i]} panel" if words else f"panel {i + 1}" for i, axes in enumerate(got["axes"]) for k in axes}


def layout_sentence(record: Any, lines_data: Any = None) -> str:
    """A plain sentence for the figure's layout, or ``""`` when the record holds none. A blank panel is left out of the
    count and said once ("... (one more place on the figure is left blank)")."""
    got = layout(record, lines_data)
    if got is None:
        return ""
    n, names = got["panels"], got["names"]
    count = _NUMBER_WORDS.get(n, str(n))
    blank = len(blank_panels(record, lines_data))
    note = (f"; {_NUMBER_WORDS.get(blank, str(blank))} more {'place' if blank == 1 else 'places'} on the figure "
            f"{'is' if blank == 1 else 'are'} left blank") if blank else ""
    if got["arrangement"] == "single":
        return "a single panel" + (f" ({names[0]})" if names[0] else "") + note
    positions = _place_words(got)
    if got["arrangement"] == "grid":
        head = f"{count} panels in a grid of {got['rows']} rows by {got['cols']} columns"
        tail = "read left to right, top row first"
    elif got["arrangement"] == "side_by_side":
        head = f"{count} panels side by side in one row"
        tail = "left to right"
    else:
        head = f"{count} panels stacked in one column"
        tail = "top to bottom"
    shown = []
    for i, name in enumerate(names):
        if not name:
            continue
        label = positions[i] if i < len(positions) else f"panel {i + 1}"
        shown.append(f"{label}: {name}")
    sentence = f"{head} ({'; '.join(shown)})" if shown else f"{head} ({tail})"
    return sentence + note


def _finite(values: Any) -> list[float]:
    return [float(v) for v in values if _num(v) and v == v and abs(v) != float("inf")] if isinstance(values, list) else []


def _legend_box(ax: Any) -> list[float] | None:
    box = ax.get("legend_box") if isinstance(ax, dict) else None
    if not isinstance(box, dict) or not all(_num(box.get(k)) for k in ("x0", "y0", "x1", "y1")):
        return None
    return [float(box[k]) for k in ("x0", "y0", "x1", "y1")]


def _panel_label(ax: Any, k: int) -> str:
    return _panel_words(ax) or f"panel {k + 1}"


def geometry_findings(record: Any) -> list[str]:
    """Plain sentences for geometry problems the figure record shows: a legend box over another panel, error bars reaching
    past the panel's data limits, and a title or axis label that stops at an equals sign. A legend beyond the canvas is not
    one of them: the recorder reports it (``legend_off_canvas``) when the file was saved without the crop that keeps it, which
    the box alone does not tell. A record without the keys gives ``[]``."""
    axes = record.get("axes") if isinstance(record, dict) else None
    if not isinstance(axes, list):
        return []
    out: list[str] = []
    own_box = _legend_box(record)  # the figure's own legend (one for all its panels), when it has one
    if own_box is not None:
        x0, y0, x1, y1 = own_box
        for j, other in enumerate(axes):
            op = other.get("place") if isinstance(other, dict) else None
            if not (isinstance(op, list) and len(op) == 4 and all(_num(v) for v in op)):
                continue
            ox, oy, ow, oh = (float(v) for v in op)
            if min(x1, ox + ow) - max(x0, ox) > _SAME and min(y1, oy + oh) - max(y0, oy) > _SAME:
                out.append(f"The legend of the figure covers part of {_panel_label(other, j)}.")
    for k, ax in enumerate(axes):
        if not isinstance(ax, dict):
            continue
        name = _panel_label(ax, k)
        for key, what in (("title", "title"), ("xlabel", "x-axis label"), ("ylabel", "y-axis label")):
            text = " ".join(str(ax.get(key) or "").split())
            if text.rstrip("$ ").endswith("="):  # "K =" with nothing after it: the script had no value to write
                out.append(f'The {what} of {name} stops at "{text[-40:]}": the value after the equals sign is missing.')
        box = _legend_box(ax)
        if box is not None:
            x0, y0, x1, y1 = box
            place = ax.get("place")
            own = None
            if isinstance(place, list) and len(place) == 4 and all(_num(v) for v in place):
                own = [float(v) for v in place]
            for j, other in enumerate(axes):
                op = other.get("place") if isinstance(other, dict) else None
                if j == k or not (isinstance(op, list) and len(op) == 4 and all(_num(v) for v in op)):
                    continue
                ox, oy, ow, oh = (float(v) for v in op)
                if own is not None and (all(abs(a - b) < _SAME for a, b in zip(own, (ox, oy, ow, oh)))
                                        or (own[0] - _SAME <= ox and own[1] - _SAME <= oy
                                            and ox + ow <= own[0] + own[2] + _SAME
                                            and oy + oh <= own[1] + own[3] + _SAME)):
                    continue  # a twin axis, or an inset inside this panel
                if min(x1, ox + ow) - max(x0, ox) > _SAME and min(y1, oy + oh) - max(y0, oy) > _SAME:
                    out.append(f"The legend of {name} covers part of {_panel_label(other, j)}.")
        limits = ax.get("data_limits")
        lim = limits.get("y") if isinstance(limits, dict) else None
        bars = ax.get("errorbars")
        limit_values = _finite(lim)
        if len(limit_values) == 2 and isinstance(bars, list):
            lo_lim, hi_lim = sorted(limit_values)
            tol = _SAME * (hi_lim - lo_lim)
            for bar in bars:
                if not isinstance(bar, dict):
                    continue
                lows, highs = _finite(bar.get("lo")), _finite(bar.get("hi"))
                if (lows and min(lows) < lo_lim - tol) or (highs and max(highs) > hi_lim + tol):
                    line = bar.get("line")
                    who = f'"{_one(line)}"' if line else "a line"
                    out.append(f"The error bars of {who} in {name} reach past the plotted range and are cut off.")
    return out


def _line_style(line: dict[str, Any]) -> str:
    """The recorded style of a line; a dash pattern of its own (``[offset, [on, off, ...]]``) is a dashed line."""
    style = line.get("linestyle")
    return "--" if isinstance(style, (list, tuple)) else str(style or "").lower()


def look(line: dict[str, Any]) -> tuple[Any, ...] | None:
    """How a line is drawn, as a reader tells lines apart: colour, style, marker, width and transparency. A dash the house
    cycle gave (a pattern in the record) is no choice of the script's, so it does not tell two runs of one loop apart. ``None``
    for a record without the colour."""
    if not line.get("color"):
        return None
    style = "-" if isinstance(line.get("linestyle"), (list, tuple)) else str(line.get("linestyle"))
    return line["color"], style, str(line.get("marker")), line.get("linewidth"), line.get("alpha")


def drawn_under(panel: Any) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """``({name in the legend: the lines drawn under it}, the lines under no name)`` of a panel's data lines that hold a point.
    A loop over runs names its first line only: a line without a name in exactly the look (:func:`look`) of the lines of one
    name is another of them. A thin pale line beside a bold one of its colour is not."""
    lines = [ln for ln in (panel.get("lines") if isinstance(panel, dict) else None) or []
             if isinstance(ln, dict) and ln.get("kind") == "data" and _points(ln)]
    named: dict[str, list[dict[str, Any]]] = {}
    other = []
    for line in lines:
        label = " ".join(str(line.get("label") or "").split())
        if label and not label.startswith("_"):
            named.setdefault(label, []).append(line)
        else:
            other.append(line)
    of_look: dict[Any, set[str]] = {}
    for label, own in named.items():
        for line in own:
            of_look.setdefault(look(line), set()).add(label)
    loose = []
    for line in other:
        names = of_look.get(look(line), set()) if look(line) else set()
        named[next(iter(names))].append(line) if len(names) == 1 else loose.append(line)
    return named, loose


def _points(line: dict[str, Any]) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in zip(line.get("x") or [], line.get("y") or [])
            if _num(x) and _num(y) and math.isfinite(x) and math.isfinite(y)]


def _is_line(line: dict[str, Any]) -> bool:
    return _line_style(line) not in _NO_LINE and len(line.get("x") or []) > 1


def _pieces(lines: list[dict[str, Any]]) -> bool:
    """Whether no two points of ``lines`` share an x: one curve, drawn in one call or a mark per call."""
    points = [p for ln in lines for p in _points(ln)]
    return len(dict(points)) == len(points)


def _how_many(lines: list[dict[str, Any]]) -> int:
    """How many curves a reader sees in the lines drawn under one name; marks beside lines are not counted."""
    return 1 if _pieces(lines) else sum(map(_is_line, lines)) or len(lines)


def _curves_of(lines: list[dict[str, Any]]) -> list[dict[float, float]] | None:
    """The lines drawn under one name, each as ``{x: y}``, the pieces of one curve joined; ``None`` when a line comes back
    over an x (its places cannot be compared)."""
    if _pieces(lines):
        return [dict(p for ln in lines for p in _points(ln))]
    each = [_points(ln) for ln in lines]
    return [dict(p) for p in each] if all(len(dict(p)) == len(p) for p in each) else None


def styles_drawn(lines_data: Any) -> dict[str, int]:
    """How many lines of each style (``solid``, ``dashed``, ``dotted``, ``dash-dotted``) a figure's line file holds, and
    ``markers`` for the lines that draw a marker. A line with no style and no marker draws nothing and is not counted; a
    single-point line draws as a marker."""
    out: dict[str, int] = {}
    for ax in (lines_data.get("axes") if isinstance(lines_data, dict) else None) or []:
        for line in (ax.get("lines") if isinstance(ax, dict) else None) or []:
            if not isinstance(line, dict) or line.get("kind") == "other":
                continue
            style = _line_style(line)
            marked = str(line.get("marker") or "None").lower() not in _NO_MARKER
            if style not in _NO_LINE and style != "none" and len(line.get("x") or [0, 0]) > 1:
                word = _STYLE_WORDS.get(style)
                if word:
                    out[word] = out.get(word, 0) + 1
            if marked:
                out["markers"] = out.get("markers", 0) + 1
    return out


def lines_sentence(lines_data: Any) -> str:
    """A plain sentence for the line styles a figure draws, naming the dashed and dotted styles it does NOT draw (the
    ones a caption most often invents). ``""`` when the line file holds no line."""
    drawn = styles_drawn(lines_data)
    if not drawn:
        return ""
    parts = [f"{w} lines" for w in ("solid", "dashed", "dotted", "dash-dotted") if w in drawn]
    if "markers" in drawn:
        parts.append("markers")
    absent = [w for w in ("dashed", "dotted") if w not in drawn]
    text = " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts) + " are drawn"
    if absent:
        text += f"; no {' or '.join(absent)} line is drawn"
    return text


#: Series told per figure before "and N more".
_MAX_SERIES = 12
#: The part of a series' error-bar phrase that relates the largest bar to the axis span: it follows the axis limits, so
#: what a figure draws (``drawn``) leaves it out, as it leaves out the limits themselves.
_SHARE_WORDS = "% of the axis span"
_SHARE_RE = re.compile(r", [^,()]*" + re.escape(_SHARE_WORDS))


def _bars_phrase(bar: Any, span: Any) -> str:
    """The error bars of one series as the recorder measured them: drawn (with their largest length against the axis span)
    or none visible."""
    n, longest = (bar.get("n"), bar.get("max")) if isinstance(bar, dict) else (None, None)
    if not _num(longest) or not _num(n):
        return ""
    if n == 0:
        return "no error bar is drawn"
    if longest <= 0:
        return "error bars are all zero (none visible)"
    share = f", {longest / span * 100:.2g}{_SHARE_WORDS}" if _num(span) and span > 0 else ""
    return f"error bars are drawn (largest {longest:.3g}{share})"


def series_drawn(record_panel: Any, lines_panel: Any, budget: int = _MAX_SERIES) -> tuple[list[str], int, str]:
    """How each named series of one panel is drawn, from the recorder's own line list (``lines_panel``, a panel of the
    ``<stem>.seed0.json`` file) and the panel's series list (``record_panel``, a panel of ``<stem>.json``): markers only, a
    line, a line with markers, a straight line of two points, a legend entry with no data, and its error bars. The texts
    (at most ``budget``) come with the number left unsaid and a closing line on the panel's error bars. Lines without a legend name are not named here; a horizontal or
    vertical reference line is told with the panel's series."""
    texts: list[str] = []
    ylim = record_panel.get("ylim") if isinstance(record_panel, dict) else None
    span = abs(ylim[1] - ylim[0]) if isinstance(ylim, list) and len(ylim) == 2 and all(map(_num, ylim)) else None
    recorded = bool(isinstance(lines_panel, dict) and lines_panel.get("bars_recorded"))
    seen: set[str] = set()
    several = {label: n for label, own in drawn_under(lines_panel)[0].items() if (n := _how_many(own)) > 1}
    #: the entries whose marks FI found under no name of their own (a legend key; core/plot_style.py ``_fi_axes``)
    keys = {_one(s.get("label"), 60) for s in (record_panel.get("series") if isinstance(record_panel, dict) else None) or []
            if isinstance(s, dict) and s.get("shows") != "no points"}
    lines = (lines_panel.get("lines") if isinstance(lines_panel, dict) else None) or []
    keys -= {_one(x.get("label"), 60) for x in lines if isinstance(x, dict) and x.get("x")}  # drawn under its own name
    for line in lines:
        if not isinstance(line, dict) or line.get("kind") != "data" or not isinstance(line.get("x"), list):
            continue
        label = _one(line.get("label"), 60)
        if not label or label.startswith("_"):
            continue
        n = len(line["x"])
        style = _line_style(line)
        has_line = style not in _NO_LINE and style != "none" and n > 1
        marked = str(line.get("marker") or "None").lower() not in _NO_MARKER
        word = _STYLE_WORDS.get(style, "")
        if n == 0:
            how = "drawn as separate marks" if label in keys else "a legend entry with no data"
        elif has_line and n == 2 and not marked:
            how = f"a straight {word + ' ' if word else ''}line of two points, no markers"
        elif has_line and marked:
            how = f"a {word + ' ' if word else ''}line with markers ({n} points)"
        elif has_line:
            how = f"a {word + ' ' if word else ''}line, no markers ({n} points)"
        elif marked:
            how = f"markers only, no line joins them ({n} point{'s' if n != 1 else ''})"
        else:
            how = "nothing drawn (no line, no marker)"
        if n and recorded and "yerr" in line:
            bars = _bars_phrase(line.get("yerr"), span)
            how += f"; {bars}" if bars else ""
        whole = " ".join(str(line["label"]).split())
        if whole in several:  # said once for all of them
            how = f"{several[whole]} {'curves' if has_line else 'sets of marks'} under this name, the first {how}"
        text = f"{label}: {how}"
        if text not in seen and (whole not in several or whole not in seen):
            seen |= {text, whole}
            texts.append(text)
    named = {t.split(":", 1)[0] for t in texts}
    for s in (record_panel.get("series") if isinstance(record_panel, dict) else None) or []:
        label = _one(s.get("label"), 60) if isinstance(s, dict) else ""
        if label and not label.startswith("_") and label not in named and s.get("shows") == "no points":
            named.add(label)
            texts.append(f"{label}: a legend entry with no data")
    tail = ""
    if texts:
        if not recorded:
            tail = "error bars: not recorded for this figure"
        else:
            measured = sum(1 for ln in lines_panel.get("lines") or [] if isinstance(ln, dict) and "yerr" in ln)
            sets = lines_panel.get("error_bar_sets")
            if not _num(sets):
                tail = "error bars: not recorded for this figure"
            elif sets > measured:
                tail = ("error bars are drawn (length not recorded)" if not measured
                        else "some more error bars are drawn (length not recorded)")
            elif not measured:
                tail = "no error bars are drawn"
    return texts[:budget], max(0, len(texts) - budget), tail


def attach_series_drawn(record: Any, lines_path: Path) -> None:
    """Add to each panel of ``record`` its ``series_drawn`` list (and ``series_drawn_more``, the number not listed), from the
    line file ``lines_path``, for the note the writer is given about the figure. Nothing is added when the line file is
    missing or does not match the panels, and a figure's budget of series is shared by its panels."""
    full = _read(lines_path)
    panels, drawn = (record.get("axes") if isinstance(record, dict) else None),         (full.get("axes") if isinstance(full, dict) else None)
    if not isinstance(panels, list) or not isinstance(drawn, list) or len(panels) != len(drawn):
        return
    left = _MAX_SERIES
    for panel, got in zip(panels, drawn):
        if not isinstance(panel, dict) or not isinstance(got, dict):
            continue
        texts, more, tail = series_drawn(panel, got, left)
        left -= len(texts)
        if texts:
            panel["series_drawn"] = texts
            if tail:
                panel["series_drawn_tail"] = tail
        if more:
            panel["series_drawn_more"] = more


#: The most curves of a panel whose lowest and highest places are told, and the most places of one before they are counted.
_MAX_CURVES = 12
_MAX_PLACES = 4


def _places(xs: list[float], order: dict[float, int]) -> str:
    """``xs`` as ranges of neighbouring drawn points (``order``: each x and its place along the axis)."""
    groups: list[list[float]] = []
    for x in xs:
        if groups and order[x] == order[groups[-1][-1]] + 1:
            groups[-1].append(x)
        else:
            groups.append([x])
    if len(groups) > _MAX_PLACES:
        return f"{len(xs)} of the {order[xs[-1]] - order[xs[0]] + 1} points between {xs[0]:.10g} and {xs[-1]:.10g}"
    return ", ".join(f"{g[0]:.10g}" if len(g) == 1 else f"{g[0]:.10g} to {g[-1]:.10g}" for g in groups)


def curve_facts(lines_data: Any) -> list[str]:
    """What the curves of a saved figure (``<stem>.seed0.json``) show, one text per panel, worked out from every drawn point:
    where each curve is lowest and highest (a flat minimum is a range, not one point), and at how many of the points the curves
    share each is the lowest and the highest one. A sentence about a whole sweep written from the ends or the largest value of a
    curve is wrong as soon as two curves cross; the drawn points say which it is. Several curves under one name (runs drawn in
    a loop, :func:`drawn_under`) are each counted and said to be several: read as one curve, the first run stood for all of
    them. The order is said only when every curve drawn, one without a name too, can be compared."""
    out = []
    for k, panel in enumerate((lines_data or {}).get("axes") or [] if isinstance(lines_data, dict) else []):
        named, loose = drawn_under(panel)
        read = {label: _curves_of(lines) for label, lines in named.items()}
        curves = {label: got for label, got in read.items() if got and max(map(len, got)) >= 3}
        if not curves or len(curves) > _MAX_CURVES:
            continue
        many = {label: n for label, lines in named.items() if (n := _how_many(lines)) > 1}
        every = sorted({x for lines in curves.values() for points in lines for x in points})
        if every == list(range(len(every))):
            continue  # 0, 1, 2, ...: the places of named values on the axis, whose names the lines do not hold
        cut = [_one(label) for label in named]
        name = {label: _one(label) if cut.count(_one(label)) == 1 else label for label in named}  # two names cut to the same words are whole
        said = []
        for label, lines in curves.items():
            order = {x: i for i, x in enumerate(sorted({x for points in lines for x in points}))}
            values = [y for points in lines for y in points.values()]
            ends = []
            for word, best in (("lowest", min(values)), ("highest", max(values))):
                at = [x for x in order if any(x in points and f"{points[x]:.6g}" == f"{best:.6g}" for points in lines)]
                ends.append(f"{word} {'of any ' if label in many else ''}{best:.3g} at {_places(at, order)}")
            said.append((f"the {many[label]} curves named {name[label]}: " if label in many else f"{name[label]}: ")
                        + ("flat" if min(values) == max(values) else ", ".join(ends)))
        # Every curve a reader sees is compared, the ones the legend does not name too.
        unnamed = [ln for ln in loose if _is_line(ln)]
        compared = {**read, **({"": [p for ln in unnamed for p in _curves_of([ln]) or [{}]]} if unnamed else {})}
        who = {label: f"one or another of the {many[label]} curves named {name[label]}" if label in many else name[label] for label in named}
        who[""] = "a curve the legend does not name" if len(unnamed) == 1 else f"one or another of the {len(unnamed)} curves the legend does not name"
        shared = sorted(set.intersection(*(set(p) for lines in compared.values() for p in lines or [{}])))
        order_said: list[str] = []
        if len(compared) > 1 and len(shared) >= 3:
            for word, pick in (("lowest", min), ("highest", max)):
                best_at = {x: f"{pick(points[x] for lines in compared.values() for points in lines):.6g}" for x in shared}
                count = {label: sum(any(f"{points[x]:.6g}" == best_at[x] for points in lines) for x in shared)
                         for label, lines in compared.items()}
                ranked = sorted(count.items(), key=lambda c: -c[1])
                if ranked[0][1] == len(shared) and ranked[1][1] < len(shared):
                    order_said.append(f"{who[ranked[0][0]]} is the {word} curve at every one of the {len(shared)} points they share")
                else:
                    order_said.append(f"no curve alone is the {word} one throughout: "
                                      + ", ".join(f"{who[label]} at {n}" for label, n in ranked if n)
                                      + f" of the {len(shared)} points they share (ties counted for each)")
        title = _panel_words(panel) or _panel_label(panel, k)
        # The order of the curves first: a check that read only each curve's own ends took the curve with the deepest dip for
        # the lowest one, though another lay below it at most points.
        out.append(f"{title}: " + "; ".join(order_said + said))
    return out


def _content(lines_data: Any) -> tuple[list[list[tuple[float, float]]], int | None, int]:
    """What the panels of a figure's line file draw, places, words and styles aside: the points of every line (in
    the order they are joined; of marks alone, sorted), how many
    panels draw something besides lines (bars, an image, a histogram; ``None`` in a file that does not say), and how many
    sets of error bars there are."""
    panels = [p for p in (lines_data.get("axes") or []) if isinstance(p, dict)]
    lines = [_points(line) if _is_line(line) else sorted(_points(line))
             for p in panels for line in p.get("lines") or [] if isinstance(line, dict)]
    return ([pts for pts in lines if pts],
            sum(bool(p["draws_other"]) for p in panels) if all("draws_other" in p for p in panels) else None,
            sum(int(p.get("error_bar_sets") or 0) for p in panels))


def same_content(old: Any, new: Any) -> bool:
    """Whether two line files (``<stem>.seed0.json``) of one figure draw the same things: each line of the one is a line of
    the other, to the precision a saved table keeps, in whatever panel, and nothing besides the lines is gone or new. A
    redraw that was only to move a legend or change a word is held to it: the numbers it can read are the ones the run saved,
    and they need not be all the figure drew."""
    if not isinstance(old, dict):
        return True  # nothing recorded to compare with
    if not isinstance(new, dict):
        return False
    (a, other_a, bars_a), (b, other_b, bars_b) = _content(old), _content(new)
    if len(a) != len(b) or bars_a != bars_b or None not in (other_a, other_b) and other_a != other_b:
        return False

    def same(p: list[tuple[float, float]], q: list[tuple[float, float]]) -> bool:
        return len(p) == len(q) and all(math.isclose(u, v, rel_tol=1e-3, abs_tol=1e-9)
                                        for s, t in zip(p, q) for u, v in zip(s, t))

    left = list(b)
    for pts in a:
        found = next((i for i, other in enumerate(left) if same(pts, other) or same(pts, other[::-1])), None)
        if found is None:
            return False
        left.pop(found)
    return True


def _stem(name: str) -> str:
    return Path(str(name)).stem


def records_of(quest_root: Path | str) -> dict[str, tuple[dict[str, Any], Any]]:
    """``{stem: (record, line file)}`` for each figure with a record under ``<quest_root>/.fi/figure_records``; the line
    file is ``None`` when the recorder did not leave one."""
    folder = Path(quest_root) / RECORDS_DIR
    out: dict[str, tuple[dict[str, Any], Any]] = {}
    try:
        files = sorted(folder.glob("*.json"))
    except OSError:
        return out
    for path in files:
        if re.search(r"\.(?:seed\d+|redrawn)$", path.stem):
            continue
        data = _read(path)
        if isinstance(data, dict) and isinstance(data.get("axes"), list):
            out[path.stem] = (data, _read(folder / f"{path.stem}.seed0.json"))
    return out


def facts(quest_root: Path | str) -> dict[str, str]:
    """The figure facts FI holds, by ``"<stem>:<kind>"`` (``kind`` is ``layout`` or ``lines``): the text that goes where
    ``{{figure:<stem>:<kind>}}`` is. A fact the records do not hold is not in it."""
    out: dict[str, str] = {}
    for stem, (record, lines_data) in records_of(quest_root).items():
        for kind, text in (("layout", layout_sentence(record, lines_data)), ("lines", lines_sentence(lines_data))):
            if text:
                out[f"{stem}:{kind}"] = text
    return out


def drawn(records: Any) -> dict[str, Any]:
    """What each figure draws, by name: ``figure_records`` without the fields that hold only words, places or provenance
    (the ``*_NOT_DRAWN`` groups of :mod:`core.plot_style`): titles, labels, texts, legend boxes, panel places, axis limits,
    the paper copy's sizes, and ``fallback``. Every other field is kept, one the groups do not name included, so a field
    added later can only make a change seen, never hide one; how each series is drawn (``series_drawn``) is kept without
    its label and without its error bars' share of the axis span, which follows the axis limits. The numbers a title or
    a text prints are left out with it. The axis limits are left out, but a series that reads flat or outside the axis
    under one y range and shown under another (its ``shows``) makes a change of the axis limits alone a change: an edit
    round refused, never a stale draft."""
    def without(d: Any, names: tuple[str, ...]) -> Any:
        return {k: v for k, v in d.items() if k not in names} if isinstance(d, dict) else d

    out: dict[str, Any] = {}
    for name, record in sorted((records or {}).items()):
        if not isinstance(record, dict):
            out[name] = record
            continue
        figure = without(record, _ps.FIGURE_NOT_DRAWN + ("axes",))
        if isinstance(figure.get("declared"), dict):
            figure["declared"] = without(figure["declared"], _ps.DECLARED_NOT_DRAWN)
        panels = []
        for ax in record.get("axes") or []:
            if not isinstance(ax, dict):
                panels.append(ax)
                continue
            panel = without(ax, _ps.PANEL_NOT_DRAWN)
            if "series" in panel:
                panel["series"] = [without(s, _ps.SERIES_NOT_DRAWN) for s in ax.get("series") or []]
            if "errorbars" in panel:
                panel["errorbars"] = [without(e, _ps.ERRORBAR_NOT_DRAWN) for e in ax.get("errorbars") or []]
            if isinstance(panel.get("series_drawn"), list):
                panel["series_drawn"] = [_SHARE_RE.sub("", str(t).rsplit(": ", 1)[-1]) for t in panel["series_drawn"]]
            panels.append(panel)
        figure["axes"] = panels
        out[name] = figure
    return out
