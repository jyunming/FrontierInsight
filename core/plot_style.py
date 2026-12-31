"""FrontierInsight matplotlib house style.

Experiments are LLM-authored single-file scripts that run in an isolated
venv and call matplotlib with whatever defaults the model picks — so every
figure came out looking like raw matplotlib (DejaVu font, the blue/orange
cycle, boxed axes). This module gives the engine a *model-independent* way
to brand every figure: it emits a guarded ``sitecustomize.py`` bootstrap
that the execute node drops on the experiment subprocess's ``PYTHONPATH``.
Python imports ``sitecustomize`` at interpreter startup — before the script
imports matplotlib — so the house rcParams + a branded teal colormap are in
place no matter what the generated code does, with zero edits to that code.

The figure backdrop tracks the chosen ``output.paper_style`` so figures
blend into the paper they land in: warm cream for the briefing style, white
for the LaTeX style.
"""
from __future__ import annotations

from pathlib import Path

# Brand palette (mirrors templates/paper/_html/briefing.css).
INK = "#16222b"
PAPER_CREAM = "#f8f7f3"
MUTED = "#65727c"
HAIR = "#e4e2da"
ACCENT = "#0e6e6b"

# Desaturated, brand-anchored qualitative cycle (teal → terracotta → slate →
# olive → plum → gold → …). Reads as "designed", not the default tab10.
FI_COLOR_CYCLE = [
    "#0e6e6b", "#c2693c", "#36618e", "#8a8d3a",
    "#9b4d6b", "#c79a3e", "#5f8f8b", "#a85440",
]

# Past the colours, lines are told apart by a second channel, set in the same cycle so a script that never sets a look
# gets it: the line style (the colours again with another dash pattern). The first ``len(FI_COLOR_CYCLE)`` lines are
# solid, as before; the cycle holds 8 x 6 = 48 distinct looks, so no figure of up to 48 lines repeats one. The patterns
# are written out (not the names "--", ":") so that the figure recorder can tell a look the cycle gave from one a script
# chose: it reads a cycle dash as an ordinary line, never as a reference line drawn dashed on purpose.
FI_LINE_STYLES = [
    "-", (0, (7, 2.5)), (0, (7, 2, 1.5, 2)), (0, (1.5, 2)), (0, (7, 2, 1.5, 2, 1.5, 2)), (0, (3, 2)),
]

# Light→dark teal sequential ramp for heatmaps/imshow. Monotonic in
# lightness so it stays readable; anchored on the brand teal.
FI_TEAL_STOPS = [
    "#f6f4ee", "#bcd9d5", "#6fb3ae", "#2e8b87",
    "#0e6e6b", "#0a4f4d", "#063634",
]
FI_TEAL_CMAP_NAME = "fi_teal"

# Name of the dir the engine drops the bootstrap into, under <quest>/.fi/.
BOOT_DIRNAME = "plotstyle"

# The size (pt) the house style first set its text at, and the factor it is
# enlarged by now. A figure is shown at a fraction of the width it was drawn
# at: the experiments draw 8-13 in wide (the house canvas is 7 in), a slide's
# side pane is 5.6 in, so ticks that were 10 pt came out at 2.9-6.9 pt (median
# 4.6) on the slides of six stored quests, and 3.3-7.3 pt in their papers.
# Larger text in the same canvas fixes both without touching the canvas or the
# dpi. Measured on those quests at 1.5x: the papers keep their page counts, the
# recorder's layout check stays silent, and clipping only starts at about 1.8x
# (a y label). An explicit ``fontsize=`` in a script (a legend's) is not scaled.
FONT_SCALE = 1.5
_TEXT_PT = {
    "font.size": 11.5,
    "axes.titlesize": 13.5,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "legend.fontsize": 10.0,
}
# The tick label size of a figure drawn in the house style, in pt. The slide
# check falls back to it for a figure whose record holds no tick size.
HOUSE_TICK_PT = round(_TEXT_PT["xtick.labelsize"] * FONT_SCALE, 2)


def _text_pt(key: str) -> float:
    return round(_TEXT_PT[key] * FONT_SCALE, 2)


# The paper figure profile. The slide profile above draws text large on the
# canvas the script picks, and a figure 14 in wide shrunk into a 6.3 in column
# printed its text at about twice the body size, under a caption that looked
# tiny beside it. A paper figure is drawn at the width it prints at, so a point
# on the canvas is a point on the page: the bootstrap saves a second copy of
# every figure under figures/paper/ (a vector PDF and a PNG), with the canvas
# set to one of two widths of a one-column page, text at the body's size, no
# title inside the plot (the caption carries it) and a constrained layout in
# place of a tight crop (a tight crop changes the size after the fact).
PAPER_DIRNAME = "paper"
#: Width of the text block of a one-column article page, in inches.
PAPER_FULL_WIDTH_IN = 6.3
#: Half of it, less a gap: a single panel prints at this width.
PAPER_HALF_WIDTH_IN = 3.1
#: Text sizes of a paper figure, in points as printed.
PAPER_TICK_PT = 8.0
PAPER_LEGEND_PT = 8.0
PAPER_LABEL_PT = 9.0
PAPER_TITLE_PT = 9.0
#: Height of a row of panels, in inches: at least this much, so 8 pt ticks and
#: a 9 pt label leave room for the data, and at most this much for one row, so
#: a figure with its caption shares a page with text (the paper template caps a
#: figure at a third of the text height).
PAPER_ROW_MIN_IN = 2.0
PAPER_ROW_MAX_IN = 2.9
#: The whole figure, a legend under it included, is at most this tall (or a row
#: of panels at their least, when that is taller): the copy is placed at its own
#: width, which bypasses the template's own cap of a third of the text height.
PAPER_MAX_HEIGHT_IN = 3.2
#: The most for the plain copy, made when no other could be: every legend stands under the plots, so a long one needs more
#: room. The paper sets a copy this tall at three quarters of its size or more (generation/_paper_figures.py).
PAPER_PLAIN_MAX_HEIGHT_IN = 6.0
#: Each panel of a paper copy keeps at least this share of the size it had in the figure as drawn, the whole figure
#: taken at the copy's width (a panel half as wide or half as tall as that is squeezed). A layout that leaves less is
#: not kept.
PAPER_PANEL_MIN_SHARE = 0.5
#: A single panel at least this many times as wide as it is tall (a time series)
#: prints at the full width.
PAPER_WIDE_ASPECT = 2.0
#: The least a plotting area is, in inches, width then height, for a reader to follow the data in a printed figure.
#: Chosen on 4680 stored paper copies (1708 at half width): looked at 20 of them, plotting areas under about 1 in tall
#: or 1.4 in wide were thumbnails (axes without their data), 1.5 x 0.9 in and above were readable, 1.9 x 1.0 in clearly.
#: A half-width copy under it is made again at the full width.
PAPER_READABLE_IN = (1.4, 1.0)
PAPER_DPI = 300
#: A scatter (or mesh) of more points than this is set as an image inside the paper copy's vector PDF.
PAPER_RASTER_OVER = 5000


def paper_profile() -> dict[str, object]:
    """The paper figure profile as plain values, for the bootstrap to embed."""
    return {
        "dirname": PAPER_DIRNAME,
        "full_in": PAPER_FULL_WIDTH_IN, "half_in": PAPER_HALF_WIDTH_IN,
        "tick_pt": PAPER_TICK_PT, "legend_pt": PAPER_LEGEND_PT,
        "label_pt": PAPER_LABEL_PT, "title_pt": PAPER_TITLE_PT,
        # Any other text (an annotation, a colorbar's tick text set by hand) is
        # scaled as the ticks are and kept between these sizes.
        "other_scale": round(PAPER_TICK_PT / HOUSE_TICK_PT, 4), "other_min_pt": 7.0, "other_max_pt": 9.0,
        "plain_max_height_in": PAPER_PLAIN_MAX_HEIGHT_IN, "row_min_in": PAPER_ROW_MIN_IN, "row_max_in": PAPER_ROW_MAX_IN, "max_height_in": PAPER_MAX_HEIGHT_IN,
        "wide_aspect": PAPER_WIDE_ASPECT, "readable_in": list(PAPER_READABLE_IN), "dpi": PAPER_DPI, "panel_min_share": PAPER_PANEL_MIN_SHARE,
        # A collection of more points or cells than this is an image inside the vector PDF.
        "raster_over": PAPER_RASTER_OVER,
        # A copy whose first layout failed tries another only within this many seconds of starting.
        "budget_s": 20.0,
    }


def paper_figure_size(drawn_in, rows=1, cols=1, profile=None, full=False):
    """``(width, height, "full" | "half")`` in inches of the paper copy of a figure the script drew at ``drawn_in``
    with ``rows`` x ``cols`` panels: two or more panels side by side, or one wide panel, take the full width, one panel
    half of it; the height keeps the drawn aspect within the profile's row heights. The bootstrap embeds this very
    function (its source), so the rule is written once; it therefore uses nothing but its arguments. ``full`` asks for
    the full width whatever the shape (a half-width copy whose plotting area came out too small)."""
    p = profile or paper_profile()
    w0, h0 = (float(v) for v in drawn_in)
    full = full or cols >= 2 or (w0 > 0 and h0 > 0 and w0 / h0 >= p["wide_aspect"])
    width = p["full_in"] if full else p["half_in"]
    height = width * h0 / w0 if w0 > 0 and h0 > 0 else width * 0.62
    rows = max(1, int(rows))
    height = min(max(height, rows * p["row_min_in"]), rows * p["row_max_in"])
    height = min(height, max(p["max_height_in"], rows * p["row_min_in"]))
    return width, round(height, 4), "full" if full else "half"


def remove_paper_copies(figures_dir: Path, name: str) -> None:
    """Remove the paper copy of figure ``name`` (``figures/paper/<stem>.pdf`` and ``.png``): a figure FI takes out of
    ``figures/`` must not reach ``paper.pdf`` through its copy. Never raises."""
    for suffix in (".pdf", ".png"):
        try:
            (Path(figures_dir) / PAPER_DIRNAME / f"{Path(name).stem}{suffix}").unlink(missing_ok=True)
        except OSError:
            pass


def figure_facecolor(paper_style: str) -> str:
    """Backdrop for figures, keyed to the paper they'll be embedded in."""
    return PAPER_CREAM if str(paper_style).lower() == "briefing" else "white"


def fi_rcparams(paper_style: str, target: str = "slide") -> dict[str, object]:
    """The house rcParams. ``paper_style`` only changes the face colors.

    ``target="slide"`` (the default) is the profile every experiment draws in: large text, for slides and posters.
    ``target="paper"`` is the paper figure profile: the canvas at the page's text width, text at the body's size,
    a constrained layout and no tight crop, text kept as text in a PDF."""
    rc = _slide_rcparams(paper_style)
    if target == "paper":
        rc.update({
            "figure.figsize": [PAPER_FULL_WIDTH_IN, round(PAPER_FULL_WIDTH_IN * 0.4, 2)],
            "figure.constrained_layout.use": True,
            "savefig.bbox": "standard",
            "savefig.dpi": PAPER_DPI,
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "font.size": PAPER_LABEL_PT,
            "axes.titlesize": PAPER_TITLE_PT,
            "axes.titlepad": 4,
            "axes.labelsize": PAPER_LABEL_PT,
            "axes.labelpad": 3,
            "xtick.labelsize": PAPER_TICK_PT,
            "ytick.labelsize": PAPER_TICK_PT,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "legend.fontsize": PAPER_LEGEND_PT,
            "axes.linewidth": 0.6,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.2,
            "lines.markersize": 4,
        })
    return rc


def _slide_rcparams(paper_style: str) -> dict[str, object]:
    face = figure_facecolor(paper_style)
    return {
        # figure / output
        "figure.figsize": [7.0, 4.3],
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "figure.facecolor": face,
        "savefig.facecolor": face,
        "axes.facecolor": face,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.10,
        # typography
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Segoe UI", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans",
        ],
        "font.size": _text_pt("font.size"),
        "axes.titlesize": _text_pt("axes.titlesize"),
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 11,
        "axes.labelsize": _text_pt("axes.labelsize"),
        "axes.labelpad": 6,
        "xtick.labelsize": _text_pt("xtick.labelsize"),
        "ytick.labelsize": _text_pt("ytick.labelsize"),
        "legend.fontsize": _text_pt("legend.fontsize"),
        # ink
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#c7c4ba",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        # despined, hairline y-grid
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": HAIR,
        "grid.linewidth": 0.9,
        # ticks: labels only, no marks
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        # lines / markers
        "lines.linewidth": 2.2,
        "lines.markersize": 6,
        "lines.solid_capstyle": "round",
        # frameless legend
        "legend.frameon": False,
        "legend.borderaxespad": 0.5,
        "legend.handlelength": 1.6,
        # branded heatmap default
        "image.cmap": FI_TEAL_CMAP_NAME,
    }


def _boot_source(paper_style: str) -> str:
    """Render the self-contained ``sitecustomize.py`` text. Everything is
    inlined (the venv can't import this package) and fully guarded — any
    failure is swallowed so it can never break the experiment or pip."""
    # repr(), NOT json.dumps — the output is embedded in a .py file, so the
    # dict needs Python literals (True/False/None), not JSON (true/false/null)
    # which would NameError at runtime and get swallowed by the guard.
    rc = repr(fi_rcparams(paper_style))
    stops = repr(FI_TEAL_STOPS)
    cycle = repr(FI_COLOR_CYCLE)
    styles = repr(FI_LINE_STYLES)
    return f'''\
# Auto-generated by FrontierInsight (core/plot_style.py). Applies the house
# matplotlib style to this experiment's figures. Safe no-op if anything is
# missing — never raises into the experiment or pip.
try:
    import matplotlib
    from cycler import cycler
    from matplotlib.colors import LinearSegmentedColormap

    _cmap = LinearSegmentedColormap.from_list({FI_TEAL_CMAP_NAME!r}, {stops})
    try:
        matplotlib.colormaps.register(_cmap, force=True)
    except (AttributeError, ValueError):
        try:
            matplotlib.cm.register_cmap(name={FI_TEAL_CMAP_NAME!r}, cmap=_cmap)
        except Exception:
            pass
    matplotlib.rcParams.update({rc})
    # line style (slowest), then colour: the first colours-many lines look as the colour cycle alone made them
    matplotlib.rcParams["axes.prop_cycle"] = cycler(linestyle={styles}) * cycler(color={cycle})
except Exception:
    pass
try:
    # A line whose colour the script chose takes nothing of that cycle and does not move it on, as with a cycle of colours
    # alone: the ninth of ten runs drawn in one colour came out dashed, and its reader looked for what the dash meant.
    # Only that cycle: one the script set itself keeps its styles.
    from matplotlib.axes import _base as _fi_base

    # matplotlib 3.11 moved the cycle into a class of its own
    _fi_plot_args = getattr(_fi_base, "_PropCycle", None) or _fi_base._process_plot_var_args
    _fi_name = "getdefaults" if hasattr(_fi_plot_args, "getdefaults") else "_getdefaults"
    if not hasattr(_fi_plot_args, "_fi_getdefaults"):
        _fi_plot_args._fi_getdefaults = getattr(_fi_plot_args, _fi_name)
        _fi_house_looks = list(matplotlib.rcParams["axes.prop_cycle"])

        def _fi_defaults(self, *args, **kwargs):
            given = next((a for a in (*args, *kwargs.values()) if isinstance(a, dict)), {{}})
            if given.get("color") is not None and getattr(self, "_cycler_items", None) == _fi_house_looks:
                return {{}}
            return self._fi_getdefaults(*args, **kwargs)

        setattr(_fi_plot_args, _fi_name, _fi_defaults)
except Exception:
    pass
''' + _RECORDER_SOURCE.replace("@@PAPER_SOURCE@@", _boot_paper_source()).replace("@@DASHES@@", styles)


# Name of the dir, under <quest>/.fi/, where the bootstrap records what each
# saved figure draws; the engine passes it in FI_FIGURE_RECORDS.
RECORDS_DIRNAME = "figure_records"

# What a figure record holds, as FI's fingerprint of the study a paper draft is written from reads it
# (core/figure_facts.py:drawn, core/engine_base.py:_paper_basis). Every field the record holds, at every level, is in
# exactly one group: what the figure draws (kept), or only its words, places or provenance (left out). FI's own label and
# layout redraw changes only the second kind, so a draft written before it can still be edited; a figure that draws other
# values is a changed study. The record as the engine stores it also holds fields the engine adds outside this recorder
# (``declared``, ``fallback``, ``replicate_mean``, ``single_seed``, the panel fields of ``_read_figure_records``). A test
# reads real figures through this recorder and ``_read_figure_records`` and fails on a field of theirs in neither group;
# the fields the engine adds itself, and the keys inside ``declared``, are listed in that test by hand, so a new one is
# not caught there. A field in neither group stays in the fingerprint, so an unclassified field can refuse an edit round
# but never hide a change.
#: The numbers a series draws: its lowest and highest value, or a reference line's y or x. The redraw's rename check
#: (core/engine_base.py:_record_numbers) reads exactly these.
SERIES_VALUES = ("min", "max", "y", "x")
SERIES_DRAWN = SERIES_VALUES + ("shows",)
SERIES_NOT_DRAWN = ("label",)
ERRORBAR_DRAWN = ("lo", "hi")
ERRORBAR_NOT_DRAWN = ("line",)  # the label of the line a bar belongs to
#: ``series_drawn`` is how each named series is drawn (its points, line or markers, error bars), as the writer is told
#: it: kept without the series' label, the part before the last ``": "`` (core/figure_facts.py:series_drawn writes no
#: ``": "`` after the label), and without the error bars' share of the axis span, which follows ``ylim``.
#: ``series_drawn_more`` and ``series_drawn_tail`` hold no label.
PANEL_DRAWN = ("series", "errorbars", "unlabelled_lines", "unlabelled_curves", "yscale", "hidden", "blank", "colorbar",
               "series_drawn", "series_drawn_more", "series_drawn_tail")
PANEL_NOT_DRAWN = ("title", "xlabel", "ylabel", "texts", "legend_box", "place", "grid", "ylim", "data_limits")
DECLARED_DRAWN = ("shows", "drawn", "not_drawn", "calls", "raw_panels", "no_value")
DECLARED_NOT_DRAWN = ("labels",)
FIGURE_DRAWN = ("axes", "declared", "replicate_mean", "single_seed")
#: ``fallback`` says FI drew the figure from the plan's description: how it was drawn, not what it draws (the redraw does
#: not carry it). ``note``: from which rows of the study's files FI drew it (core/file_figures.py).
FIGURE_NOT_DRAWN = ("file", "texts", "tick_pt", "layout", "paper", "paper_dropped", "legend_box", "fallback", "note")

# Appended to the bootstrap. A figure of the validation quest was captioned
# "energy drift rates for RK4 and Velocity-Verlet" while both lines lay flat at
# 0 under forward Euler's 0.44 J spike: the writer knew only the file name.
# On each savefig this writes <stem>.json with every Axes' title, labels, y
# scale and limits, and each labelled series' range and whether it shows on
# that axis ("yes", "flat" under 1% of the axis span, or "outside the axis").
# Its "layout" lists what the saved canvas draws over what a reader needs: a
# suptitle over a panel title (a real quest's three-panel figure), or a legend
# over its data (a real quest's legend sat on the line it named). Both are
# measured on the canvas after the figure is saved, since only the drawn
# positions can say so; a record without "layout" was not measured, and one
# with an empty list was measured and is clean. Its "tick_pt" is the smallest
# tick label size in points (null: no tick labels), which the slide check
# multiplies by how much smaller a slide draws the figure than it was drawn.
# Beside it, <stem>.seed<k>.json keeps the run's lines themselves (points and
# style, per panel, and whether the panel holds anything but lines and error
# bars), which the engine uses to redraw a figure as the mean over the seeds.
_RECORDER_SOURCE = '''\
try:
    import os as _fi_os

    _fi_records = _fi_os.environ.get("FI_FIGURE_RECORDS")
    # The paper copy of each figure is made with or without the records;
    # FI_PAPER_FIGURES=0 turns it off.
    if _fi_records or _fi_os.environ.get("FI_PAPER_FIGURES", "1") != "0":
        import json as _fi_json
        import math as _fi_math
        import time as _fi_time
        import warnings as _fi_warnings
        import numpy as _fi_np
        from matplotlib.collections import LineCollection as _FiLineCollection
        from matplotlib.collections import PathCollection as _FiPathCollection
        from matplotlib.patches import Patch as _FiPatch
        from matplotlib.text import Text as _FiText
        from matplotlib.collections import PolyCollection as _FiPolyCollection
        from matplotlib.figure import Figure as _FiFigure

        def _fi_values(values):
            out = []
            for value in values:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if _fi_math.isfinite(value):
                    out.append(value)
            return out

        def _fi_drawn_ys(artist):
            # The finite y values of a line that are drawn: a point whose x is a number that is not finite is not
            # drawn, so a line given only such points holds no data. A non-numeric x (a category) stays.
            raw_x, raw_y = list(artist.get_xdata()), list(artist.get_ydata())
            if len(raw_x) != len(raw_y):
                return _fi_values(raw_y)
            kept = []
            for x, y in zip(raw_x, raw_y):
                try:
                    if not _fi_math.isfinite(float(x)):
                        continue
                except (TypeError, ValueError):
                    pass
                kept.append(y)
            return _fi_values(kept)

        def _fi_series(label, ys, lo, hi, log):
            if log:
                ys = [y for y in ys if y > 0]
            if not ys:
                return {"label": label, "shows": "no points"}
            low, high = min(ys), max(ys)
            bottom, top = min(lo, hi), max(lo, hi)
            if high < bottom or low > top:
                return {"label": label, "min": low, "max": high, "shows": "outside the axis"}
            if log and bottom <= 0:
                return {"label": label, "min": low, "max": high, "shows": "yes"}
            pos = _fi_math.log10 if log else float
            span = abs(pos(top) - pos(bottom))
            own = abs(pos(min(high, top)) - pos(max(low, bottom)))
            # One point is a marker, not a line lying flat.
            flat = len(ys) > 1 and span > 0 and own < 0.01 * span
            return {"label": label, "min": low, "max": high, "shows": "flat" if flat else "yes"}

        _fi_cycle_dashes = {tuple(s[1]) for s in @@DASHES@@ if not isinstance(s, str)}

        def _fi_cycle_dash(artist):
            # The dash pattern the house cycle gave a line (matplotlib reads every such pattern back as "--"), else None.
            try:
                pattern = artist._unscaled_dash_pattern[1]
                return list(pattern) if pattern is not None and tuple(pattern) in _fi_cycle_dashes else None
            except Exception:
                return None

        def _fi_look(artist):
            # The line style a script chose: a dash the cycle gave is not a choice, so lines of a family of runs
            # (and a flat series) are not told apart by it.
            return "-" if _fi_cycle_dash(artist) else str(artist.get_linestyle())

        def _fi_style(artist):
            try:
                if hasattr(artist, "get_marker"):
                    return ("line", str(artist.get_color()), _fi_look(artist), str(artist.get_marker()))
                return ("points", str([round(float(v), 3) for v in artist.get_facecolor()[0]]))
            except Exception:
                return None

        def _fi_ink(artist):
            # The colour an artist is drawn in, whatever its marker is filled with; None when it cannot be read.
            try:
                from matplotlib.colors import to_hex

                if hasattr(artist, "get_marker"):
                    return to_hex(artist.get_color())
                colours = artist.get_facecolor()
                return to_hex(colours[0] if len(colours) else artist.get_edgecolor()[0])
            except Exception:
                return None

        def _fi_weight(artist):
            return (artist.get_linewidth(), artist.get_alpha()) if hasattr(artist, "get_marker") else ()

        def _fi_marker(artist):
            try:
                if hasattr(artist, "get_marker"):
                    return ("line", str(artist.get_marker()))
                path = artist.get_paths()[0]
                return ("points", tuple(round(float(v), 2) for v in path.vertices.flatten()))
            except Exception:
                return None

        def _fi_legend_names(ax, artists):
            # A series named only in ax.legend(["a", "b"]) keeps its "_child" label.
            # The legend draws each entry in its series' style, which pairs the two.
            legend = ax.get_legend()
            if legend is None:
                return {}
            handles = getattr(legend, "legend_handles", None) or getattr(legend, "legendHandles", None) or []
            labelled = {" ".join(str(a.get_label() or "").split()) for a in artists}
            names = {}
            for handle, text in zip(handles, legend.get_texts()):
                style, name = _fi_style(handle), " ".join(text.get_text().split())  # an entry FI set on two lines is one name
                if style is None or not name or name in labelled:
                    continue
                for artist in artists:
                    if (id(artist) not in names and str(artist.get_label() or "").startswith("_")
                            and _fi_style(artist) == style):
                        names[id(artist)] = name
                        break
            return names

        def _fi_error_bars(ax):
            # ax.errorbar draws a data line, its bars (line collections) and its
            # caps (lines), all labelled "_nolegend_"; the label sits on their
            # container. The data line is the series; the bars and caps are one
            # run's error, which a redraw over the seeds replaces with their
            # interval. Bars with no data line are more than that.
            names, pieces = {}, set()
            try:
                from matplotlib.container import ErrorbarContainer

                for container in ax.containers:
                    if not isinstance(container, ErrorbarContainer):
                        continue
                    data_line, caps, bars = container.lines
                    if data_line is None:
                        continue
                    label = container.get_label()
                    if label and not str(label).startswith("_"):
                        names[id(data_line)] = str(label)
                    # Bars across x are more than an interval of y: they stay as drawn. Their caps are no curves either way.
                    pieces.update(id(artist) for artist in (caps if container.has_xerr else (*caps, *bars)))
            except Exception:
                return {}, set()
            return names, pieces

        def _fi_bar_extents(ax):
            # The length of each y error bar of an errorbar series, by its data line, kept so the writer is told whether
            # the bars are drawn (and how large) or are all zero. A bar that is not a finite number is not counted.
            # Also how many sets of error bars the panel holds (an errorbar call, or bars drawn with yerr / xerr), whether
            # or not their length could be read; None when the panel could not be read at all.
            out, sets = {}, 0
            try:
                from matplotlib.container import BarContainer, ErrorbarContainer

                for container in ax.containers:
                    if isinstance(container, BarContainer):
                        sets += 1 if getattr(container, "errorbar", None) is not None else 0
                        continue
                    if not isinstance(container, ErrorbarContainer):
                        continue
                    sets += 1
                    data_line, caps, bars = container.lines
                    if data_line is None or container.has_xerr:
                        continue
                    lengths = []
                    for bar in bars:
                        for segment in bar.get_segments():
                            ys = [float(p[1]) for p in segment]
                            if ys and all(_fi_math.isfinite(v) for v in ys):
                                lengths.append(max(ys) - min(ys))
                    out[id(data_line)] = {"n": len(lengths), "max": max(lengths) if lengths else 0.0}
            except Exception:
                return {}, None
            return out, sets

        def _fi_collection_ys(ax, artist):
            # The y values a collection draws, in data units: a scatter's points, the
            # ends of the segments of hlines / vlines, the corners of a fill_between
            # band. Only a scatter has offsets that say where it is: every other
            # collection reports [0, 0], which recorded an hlines drawn at 0.94 as a
            # series at 0. None for a collection read no such way (a mesh, a contour,
            # one drawn in axes coordinates), which is left out rather than recorded.
            if isinstance(artist, _FiPathCollection):
                return _fi_values(point[1] for point in artist.get_offsets())
            if artist.get_transform() != ax.transData:
                return None
            if isinstance(artist, _FiLineCollection):
                return _fi_values(point[1] for segment in artist.get_segments() for point in segment)
            if isinstance(artist, _FiPolyCollection):
                return _fi_values(point[1] for path in artist.get_paths() for point in path.vertices)
            return None

        def _fi_texts(artists):
            # The visible strings of text artists, whitespace folded, in drawing order, without repeats.
            out = []
            for artist in artists:
                try:
                    if not artist.get_visible():
                        continue
                    words = " ".join(str(artist.get_text()).split())
                except Exception:
                    continue
                if words and words not in out:
                    out.append(words[:300])
            return out[:12]

        def _fi_bar_ends(ax):
            # The ends of every y error bar, per errorbar call, in data units: what the bars reach, kept so a check can
            # tell whether the axis holds them. lo / hi hold one entry per point, in the order of the points; a bar
            # that is not a finite number is None there, so an entry stays aligned with its point. [] when the panel
            # draws no y bars (x bars alone are not recorded) or they could not be read.
            out = []
            try:
                from matplotlib.container import ErrorbarContainer

                for container in ax.containers:
                    if not isinstance(container, ErrorbarContainer) or not container.has_yerr:
                        continue
                    # lines[2] holds the x bars first (when drawn), then the y bars.
                    bars = container.lines[2][1 if container.has_xerr else 0]
                    lo, hi = [], []
                    for segment in bars.get_segments():
                        ys = [float(p[1]) for p in segment]
                        ok = bool(ys) and all(_fi_math.isfinite(v) for v in ys)
                        lo.append(min(ys) if ok else None)
                        hi.append(max(ys) if ok else None)
                    label = container.get_label()
                    out.append({"line": str(label) if label and not str(label).startswith("_") else None,
                                "lo": lo, "hi": hi})
            except Exception:
                return []
            return out

        def _fi_text_words(ax):
            # The strings of ax.texts in drawing order, each cut at 200 characters.
            try:
                return [t.get_text()[:200] for t in ax.texts if t.get_visible() and t.get_text().strip()]
            except Exception:
                return []

        def _fi_in_figure_legend(ax):
            # Whether a legend of the figure (not of the panel) names a line of this panel.
            try:
                legends = list(getattr(ax.figure, "legends", []) or [])
                if not legends:
                    return False
                names = {t.get_text() for leg in legends for t in leg.get_texts()}
                return any(str(line.get_label() or "") in names for line in ax.get_lines())
            except Exception:
                return False

        def _fi_figure_legend_box(fig):
            # The box of the figure's own legend in figure fractions (x0, y0, x1, y1), or None when it has none.
            try:
                for leg in getattr(fig, "legends", []) or []:
                    if not leg.get_visible():
                        continue
                    box = leg.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
                    values = [float(box.x0), float(box.y0), float(box.x1), float(box.y1)]
                    if all(_fi_math.isfinite(v) for v in values):
                        return dict(zip(("x0", "y0", "x1", "y1"), values))
            except Exception:
                pass
            return None

        def _fi_legend_frac(ax):
            # The legend's box in figure fractions (x0, y0, x1, y1), or None when the panel has no legend.
            try:
                leg = ax.get_legend()
                if leg is None:
                    return None
                fig = ax.figure
                box = leg.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
                values = [float(box.x0), float(box.y0), float(box.x1), float(box.y1)]
                if not all(_fi_math.isfinite(v) for v in values):
                    return None
                return dict(zip(("x0", "y0", "x1", "y1"), values))
            except Exception:
                return None

        def _fi_data_limits(ax):
            # The axis limits as they stand when the figure is saved, after FI and the script have set them.
            try:
                return {"x": [float(v) for v in ax.get_xlim()], "y": [float(v) for v in ax.get_ylim()]}
            except Exception:
                return None

        def _fi_axes(ax):
            lo, hi = ax.get_ylim()
            log = ax.get_yscale() == "log"
            bar_names, bar_pieces = _fi_error_bars(ax)
            hidden = not ax.get_visible()
            # A line or collection hidden with set_visible(False) draws nothing, and neither does a hidden panel.
            artists = [] if hidden else [a for a in list(ax.get_lines()) + list(ax.collections)
                                         if id(a) not in bar_pieces and a.get_visible()]
            try:
                names = _fi_legend_names(ax, artists)
            except Exception:
                names = {}
            names.update(bar_names)
            # A series can be drawn by several calls: a scatter per point, with
            # the label on the first call only. Unlabelled markers join the
            # labelled series drawn in the same style, as the legend pairs them;
            # failing that, the one labelled series with the same marker shape,
            # since an uncoloured call takes the next colour in the cycle.
            # Otherwise that series' first point alone reads as "flat".
            # An entry drawn with no point of its own (ax.plot([], [], "o", color=c, label=name)) is a key of the
            # legend. When two keys or more share one marker shape, colour is what tells them apart: every unlabelled
            # marker in a key's colour is that key's, whatever its own shape (which another key may name). Such an entry
            # read as "no points" in a panel full of its marks. A key alone with its shape names the shape, not a colour.
            groups, unlabelled, verticals = [], [], []
            for artist in artists:
                label = names.get(id(artist)) or str(artist.get_label() or "")
                try:
                    if hasattr(artist, "get_ydata"):
                        kind = _fi_kind(ax, artist)
                        if kind == "vline":
                            # An axvline's y is [0, 1] in axes coordinates, not data: read as data
                            # it was a series from 0 to 1, "flat" on any axis reaching past 100, and
                            # a caption was then told to call a vertical line horizontal.
                            xs = _fi_values(artist.get_xdata())
                            if xs and label and not label.startswith("_"):
                                # Marks put at several places along the axis (ax.plot(places, [0.03] * n, "x")) are each
                                # recorded: the first alone read as the only one. Many of them are said to be many.
                                places = list(dict.fromkeys(xs)) if artist.get_linestyle() in ("None", "", " ") else xs[:1]
                                mark = {"mark": True} if len(places) > 1 else {}
                                if len(places) > 6:
                                    verticals.append({"label": label, "marks": len(places), "shows": "vertical line"})
                                else:
                                    verticals.extend({"label": label, "x": x, "shows": "vertical line", **mark} for x in places)
                            continue
                        if kind == "hline":
                            # An axhline is a reference drawn flat on purpose (a threshold, a known
                            # value): a series lying flat is a finding, this is not one.
                            ys = _fi_values(artist.get_ydata())
                            if ys and label and not label.startswith("_"):
                                verticals.append({"label": label, "y": ys[0], "shows": "reference line"})
                            continue
                        if kind == "other":
                            continue  # drawn in coordinates that are not the data's: nothing to read
                        ys = _fi_drawn_ys(artist)
                    else:
                        ys = _fi_collection_ys(ax, artist)
                except Exception:
                    continue
                if ys is None:
                    continue
                style, marker = _fi_style(artist), _fi_marker(artist)
                if label and not label.startswith("_"):
                    groups.append((label, style, marker, ys, None if ys else _fi_ink(artist),
                                   (style or ()) + _fi_weight(artist)))
                elif style is not None and (style[0] == "points" or style[3] not in ("None", "", " ")):
                    # Only markers join a series drawn by several calls: a band or a
                    # segment collection is not one of its points.
                    if hasattr(artist, "get_ydata") or isinstance(artist, _FiPathCollection):
                        unlabelled.append((style, marker, ys, _fi_ink(artist)))
                elif style is not None and style[0] == "line":
                    # A family of runs drawn in a loop, the label on the first only: the
                    # others join it when drawn in exactly its style, so the family's range
                    # is recorded, not the first run's (a real figure's labelled run lay
                    # flat at 1.0 while the others rose and fell). A thin pale line is no
                    # member of the bold one of its colour (the starts behind "best so far").
                    unlabelled.append((style + _fi_weight(artist), None, ys, None))
            shapes = [g[2] for g in groups if g[4] is not None]
            by_colour = [g for g in groups if g[4] is not None and g[2] is not None and shapes.count(g[2]) > 1]
            for style, marker, ys, ink in unlabelled:
                same_style = [g for g in groups if style in (g[1], g[5])]
                same_marker = [g for g in groups if marker is not None and g[2] == marker]
                if marker is None and not same_style:
                    continue  # a plain line joins only a series in exactly its style
                same_ink = [g for g in by_colour if g[4] == ink]
                targets = same_style[:1] or (same_marker if len(same_marker) == 1 else [])
                if len(same_ink) == 1 and not any(g is same_ink[0] for g in targets):
                    targets = targets + same_ink
                for target in targets:
                    target[3].extend(ys)
            series = [
                {"label": label, "y": ys[0], "shows": "reference line"}
                if style and style[0] == "line" and style[2] in ("--", ":", "-.", "dashed", "dotted", "dashdot")
                and len(ys) > 1 and max(ys) == min(ys)
                else _fi_series(label, ys, lo, hi, log)
                for label, style, _marker, ys, *_ in groups
            ] + verticals  # a dashed line at one value is a reference drawn flat on purpose, not a flat series
            # The house style puts titles on the left, where get_title() alone misses them.
            title = " ".join(t for t in (ax.get_title("left"), ax.get_title(), ax.get_title("right")) if t)
            return {
                # A colorbar's axes and a hidden panel are not panels the figure shows.
                **({"colorbar": True} if getattr(ax, "_colorbar", None) is not None else {}),
                **({"hidden": True} if hidden else {}),
                "title": title, "xlabel": ax.get_xlabel(), "ylabel": " ".join(ax.get_ylabel().split()),
                "yscale": ax.get_yscale(), "ylim": [float(lo), float(hi)], "series": series,
                # The words the panel itself prints besides its title: ax.text / annotate strings and the legend's
                # entries. What the figure says is then a fact FI holds, not only what the code drew.
                # In <stem>.json `texts` also holds the legend entries and is read for the numbers the figure prints; the
                # plain ax.texts words of a panel are `texts` in <stem>.seed0.json.
                "texts": _fi_texts(list(ax.texts) + (list(ax.get_legend().get_texts()) if ax.get_legend() else [])),
                "errorbars": _fi_bar_ends(ax), "legend_box": _fi_legend_frac(ax), "data_limits": _fi_data_limits(ax),
            }

        # Tick labels a redraw gets back by setting the same scale.
        _FI_DEFAULT_FORMATTERS = {
            "ScalarFormatter", "LogFormatter", "LogFormatterSciNotation", "LogFormatterMathtext",
        }

        def _fi_kind(ax, line):
            transform = line.get_transform()
            if transform == ax.transData:
                return "data"
            if transform == ax.get_yaxis_transform():
                return "hline"
            if transform == ax.get_xaxis_transform():
                return "vline"
            return "other"

        def _fi_points(line):
            # Paired, so x and y stay aligned; None when an x is not a number.
            xs, ys = list(line.get_xdata()), list(line.get_ydata())
            if len(xs) != len(ys) or len(xs) > 20000:
                return None, None
            px, py = [], []
            for x, y in zip(xs, ys):
                try:
                    x, y = float(x), float(y)
                except (TypeError, ValueError):
                    return None, None
                if _fi_math.isfinite(x) and _fi_math.isfinite(y):
                    px.append(x)
                    py.append(y)
            return px, py

        def _fi_colour(value):
            from matplotlib.colors import to_hex

            return "none" if str(value).lower() == "none" else to_hex(value)

        def _fi_missing(line):
            # The x values at which the line has no y value (None or NaN): matplotlib
            # draws nothing there, and _fi_points drops them, so without this the
            # record could not tell a setting never plotted from one with no value.
            try:
                import warnings

                xs, ys = list(line.get_xdata()), list(line.get_ydata())
                if len(xs) != len(ys) or len(xs) > 20000:
                    return []
                out = []
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for x, y in zip(xs, ys):
                        try:
                            fx = float(x)
                        except (TypeError, ValueError):
                            continue
                        try:
                            fy = float(y)
                        except (TypeError, ValueError):
                            fy = float("nan")
                        if _fi_math.isfinite(fx) and not _fi_math.isfinite(fy):
                            out.append(fx)
                return out[:50]
            except Exception:
                return []

        def _fi_line(ax, line, names, bars=None):
            x, y = _fi_points(line)
            bar = (bars or {}).get(id(line))
            return {
                **({"yerr": bar} if bar is not None else {}),
                "missing_x": _fi_missing(line),
                "label": names.get(id(line)) or str(line.get_label() or ""),
                "kind": _fi_kind(ax, line), "x": x, "y": y,
                "color": _fi_colour(line.get_color()),
                "linestyle": [0, _fi_cycle_dash(line)] if _fi_cycle_dash(line) else line.get_linestyle(),
                "marker": str(line.get_marker()), "markersize": float(line.get_markersize()),
                "markerfacecolor": _fi_colour(line.get_markerfacecolor()),
                "linewidth": float(line.get_linewidth()), "alpha": line.get_alpha(),
                "drawstyle": line.get_drawstyle(),
                **({"gid": str(line.get_gid())} if line.get_gid() else {}),
            }

        def _fi_draws(artist):
            # A collection with no paths draws nothing: seaborn leaves an empty
            # confidence band per line when each x holds one observation.
            try:
                return not hasattr(artist, "get_paths") or bool(len(artist.get_paths()))
            except Exception:
                return True

        def _fi_where(ax):
            # Where the panel sits on the figure: its cell of the subplot grid, and its box in figure coordinates (twin
            # axes share it, also when made with add_axes, which has no grid).
            spec = ax.get_subplotspec()
            grid = None
            if spec is not None:
                rows, cols = spec.get_gridspec().get_geometry()
                grid = [rows, cols, spec.rowspan.start, spec.rowspan.stop, spec.colspan.start, spec.colspan.stop]
            try:
                place = [round(float(v), 4) for v in ax.get_position().bounds]
            except Exception:
                place = None
            return {"grid": grid, "place": place}

        def _fi_panel(ax):
            bar_names, bar_pieces = _fi_error_bars(ax)
            try:
                names = _fi_legend_names(ax, list(ax.get_lines()) + list(ax.collections))
            except Exception:
                names = {}
            names.update(bar_names)
            bars, bar_sets = _fi_bar_extents(ax)
            lines = [_fi_line(ax, line, names, bars) for line in ax.get_lines() if id(line) not in bar_pieces]
            formatters = {type(axis.get_major_formatter()).__name__ for axis in (ax.xaxis, ax.yaxis)
                          if not getattr(axis, "_fi_ticked", False)}
            others = (ax.patches, ax.collections, ax.images, ax.texts, ax.tables, ax.artists, ax.child_axes)
            return {
                **_fi_where(ax),
                "title": " ".join(" ".join(t for t in (ax.get_title("left"), ax.get_title(), ax.get_title("right")) if t).split()),
                "xlabel": ax.get_xlabel(), "ylabel": " ".join(ax.get_ylabel().split()),  # a wrapped label is one line of words
                "xscale": ax.get_xscale(), "yscale": ax.get_yscale(),
                # Set only when the error-bar lengths above are kept: an older record has no key, and says "not recorded".
                **({"bars_recorded": True, "error_bar_sets": bar_sets} if bar_sets is not None else {}),
                "legend": ax.get_legend() is not None or _fi_in_figure_legend(ax),
                # Words written on the panel (a note, an annotation): a panel with text is not blank.
                "has_text": bool(ax.texts),
                # The words themselves, un-truncated up to 200 characters, in drawing order; the error-bar ends, the legend
                # box (figure fractions) and the axis limits as saved.
                # This `texts` (ax.texts only, 200 characters) is not the `texts` of <stem>.json, which also holds the
                # legend entries; the words of a raw panel quoted in a caption are read from this one (<stem>.seed0.json).
                "texts": _fi_text_words(ax),
                "errorbars": _fi_bar_ends(ax), "legend_box": _fi_legend_frac(ax), "data_limits": _fi_data_limits(ax),
                # Whether the panel draws anything but lines (bars, an image, a patch, a collection that has paths): a panel
                # with no lines and nothing else is empty.
                "draws_other": any(_fi_draws(artist) for group in (ax.patches, ax.collections, ax.images, ax.tables,
                                                                   ax.artists, ax.child_axes)
                                   for artist in group if id(artist) not in bar_pieces),
                # Only lines (error bars included), on default ticks: what a redraw can reproduce.
                "line_only": bool(lines) and not any(
                    _fi_draws(artist) for group in others for artist in group if id(artist) not in bar_pieces
                )
                and formatters <= _FI_DEFAULT_FORMATTERS
                and all(line["kind"] != "other" and line["x"] is not None for line in lines),
                "lines": lines,
            }

        def _fi_tick_pt(fig):
            # The smallest size (pt) of a tick label the saved figure draws, or None
            # when it draws none. Read from the labels themselves, so a script's own
            # tick_params(labelsize=...) counts, not only the house style's size.
            sizes = []
            for ax in fig.get_axes():
                for axis in (ax.xaxis, ax.yaxis):
                    for label in axis.get_ticklabels():
                        if label.get_visible() and label.get_text().strip():
                            sizes.append(float(label.get_fontsize()))
            return min(sizes) if sizes else None

        def _fi_plot_data(fig, name):
            suptitle = getattr(fig, "_suptitle", None)
            return {
                "file": name, "size": [float(v) for v in fig.get_size_inches()],
                "suptitle": suptitle.get_text() if suptitle is not None else "",
                "axes": [_fi_panel(ax) for ax in fig.get_axes()],
            }

        # A suptitle covering at least this share of a panel title is drawn over it.
        _FI_TITLE_SHARE = 0.2
        # A legend's box is measured this many pixels in from its frame, so a line
        # that only grazes the frame is not "under" it.
        _FI_LEGEND_INSET = 3
        # The most overlaps of text between panels that one figure reports.
        _FI_CROSS_MAX = 8

        def _fi_share(a, b):
            # The part of the smaller of two boxes that the other one covers, 0 to 1.
            x0, y0, x1, y1 = max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1)
            smaller = min(a.width * a.height, b.width * b.height)
            if x1 <= x0 or y1 <= y0 or smaller <= 0:
                return 0.0
            return (x1 - x0) * (y1 - y0) / smaller

        def _fi_titles(ax):
            # The house style puts titles on the left, so all three are read.
            texts = (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None))
            return [t for t in texts if t is not None and t.get_visible() and t.get_text().strip()]

        def _fi_length_inside(a, b, box):
            # Total length of the segments a[i] -> b[i] that lie inside box (pixels):
            # Liang-Barsky, over every segment at once. NaN ends draw nothing.
            np = _fi_np
            x0, y0, x1, y1 = box
            d = b - a
            t0, t1 = np.zeros(len(a)), np.ones(len(a))
            with np.errstate(divide="ignore", invalid="ignore"):
                for p, q in ((-d[:, 0], a[:, 0] - x0), (d[:, 0], x1 - a[:, 0]),
                             (-d[:, 1], a[:, 1] - y0), (d[:, 1], y1 - a[:, 1])):
                    r = q / p
                    t0 = np.where(p < 0, np.maximum(t0, r), t0)
                    t1 = np.where(p > 0, np.minimum(t1, r), t1)
                    t1 = np.where((p == 0) & (q < 0), -1.0, t1)
                inside = np.clip(t1 - t0, 0.0, None) * np.hypot(d[:, 0], d[:, 1])
            return float(np.nansum(np.where(np.isfinite(inside), inside, 0.0)))

        def _fi_under(ax, artist, box, axes_box):
            # What a data line or a scatter has inside box, on the canvas:
            # (the length of its line in pixels, the number of its markers or points).
            np = _fi_np
            if not artist.get_visible():
                return 0.0, 0
            if artist.get_clip_on():
                # Outside the axes a line is clipped, so nothing of it is drawn there.
                box = (max(box[0], axes_box.x0), max(box[1], axes_box.y0),
                       min(box[2], axes_box.x1), min(box[3], axes_box.y1))
                if box[2] <= box[0] or box[3] <= box[1]:
                    return 0.0, 0
            if hasattr(artist, "get_xydata"):
                # A line at one value of an axis (axhline, axvline) is placed on the data in that direction only.
                place = artist.get_transform()
                if not any(place.contains_branch_seperately(ax.transData)):
                    return 0.0, 0
                xy = np.asarray(artist.get_xydata(), dtype=float)
                if len(xy) > 20000:
                    xy = xy[:: -(-len(xy) // 20000)]
                if len(xy) == 0:
                    return 0.0, 0
                pts = place.transform(xy)
                joined = str(artist.get_linestyle()) not in ("None", "none", "", " ")
                marked = str(artist.get_marker()) not in ("None", "none", "", " ")
                length = _fi_length_inside(pts[:-1], pts[1:], box) if joined and len(pts) > 1 else 0.0
                hit = (pts[:, 0] >= box[0]) & (pts[:, 0] <= box[2]) & (pts[:, 1] >= box[1]) & (pts[:, 1] <= box[3])
                return length, int(hit.sum()) if (marked or len(pts) == 1) else 0
            if isinstance(artist, _FiPatch):
                # A shape drawn at places of the data (a circle, a wedge, a bar): its outline. A band or a panel's
                # background is placed on the axes in one direction at least, and is no data.
                place = artist.get_transform()
                if not all(place.contains_branch_seperately(ax.transData)):
                    return 0.0, 0
                length = 0.0
                for ring in artist.get_path().to_polygons(place, closed_only=False):
                    if len(ring) > 1:
                        length += _fi_length_inside(ring[:-1], ring[1:], box)
                return length, 0
            if isinstance(artist, _FiPathCollection):
                offsets = np.ma.filled(np.ma.asarray(artist.get_offsets(), dtype=float), np.nan)
                if len(offsets) == 0:
                    return 0.0, 0
                pts = artist.get_offset_transform().transform(offsets)
                hit = (pts[:, 0] >= box[0]) & (pts[:, 0] <= box[2]) & (pts[:, 1] >= box[1]) & (pts[:, 1] <= box[3])
                return 0.0, int(hit.sum())
            return 0.0, 0

        def _fi_legend_hits(ax, legend, renderer):
            # (the length in pixels of the lines, the number of the points) of ax drawn
            # under its legend, measured on the drawn canvas.
            lb = legend.get_window_extent(renderer)
            inset = _FI_LEGEND_INSET
            if lb.width <= 2 * inset or lb.height <= 2 * inset:
                return 0.0, 0
            inner = (lb.x0 + inset, lb.y0 + inset, lb.x1 - inset, lb.y1 - inset)
            axes_box = ax.get_window_extent(renderer)
            line_px, points = 0.0, 0
            for artist in list(ax.get_lines()) + list(ax.collections) + list(ax.patches):
                try:
                    length, count = _fi_under(ax, artist, inner, axes_box)
                except Exception:
                    continue
                line_px += length
                points += count
            return line_px, points

        def _fi_axis_texts(ax, axis):
            # The tick labels of one axis that are drawn: only the ticks inside the
            # visible range (matplotlib keeps spare tick objects beyond it), and only
            # the labels that show text.
            lo, hi = sorted(axis.get_view_interval())
            texts = []
            for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):  # a log axis labels both
                if lo <= tick.get_loc() <= hi:
                    for label in (tick.label1, tick.label2):
                        if label.get_visible() and label.get_text().strip():
                            texts.append(label)
            return texts

        def _fi_label_findings(fig, renderer, cropped):
            # Tick labels run into each other, an axis label is drawn over the tick
            # labels, or a label runs past the edge of the figure. Measured on the drawn
            # canvas, with the same share as a title: a little touching is not a clash.
            # A label past the canvas edge only counts when the saved picture is that
            # canvas: a tight crop widens to keep every label (see _fi_overflow_box).
            found = []
            figure_box = fig.bbox
            for ax in fig.get_axes():
                for axis_name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
                    ticks = _fi_axis_texts(ax, axis)
                    boxes = [(t, t.get_window_extent(renderer)) for t in ticks]
                    for i, (first, a) in enumerate(boxes):
                        for second, b in boxes[i + 1:]:
                            share = _fi_share(a, b)
                            if share >= _FI_TITLE_SHARE:
                                found.append({"check": "label_overlap", "where": axis_name + "-axis tick labels",
                                              "text": first.get_text(), "over": second.get_text(),
                                              "share": round(share, 2)})
                    label = axis.label
                    if not label.get_visible() or not label.get_text().strip():
                        continue
                    label_box = label.get_window_extent(renderer)
                    all_ticks = _fi_axis_texts(ax, ax.xaxis) + _fi_axis_texts(ax, ax.yaxis)
                    for tick in all_ticks:
                        share = _fi_share(label_box, tick.get_window_extent(renderer))
                        if share >= _FI_TITLE_SHARE:
                            found.append({"check": "axis_label_overlap", "axis": axis_name,
                                          "text": label.get_text(), "over": tick.get_text(),
                                          "share": round(share, 2)})
            # Text the script wrote inside a panel (a curve's name, a note) drawn over another, measured as the tick
            # labels are. An annotation is measured by its words, not by its arrow.
            for ax in fig.get_axes():
                notes = [(t, _FiText.get_window_extent(t, renderer)) for t in ax.texts
                         if t.get_visible() and t.get_text().strip()]
                for i, (first, a) in enumerate(notes):
                    for second, b in notes[i + 1:]:
                        share = _fi_share(a, b)
                        if share >= _FI_TITLE_SHARE:
                            found.append({"check": "label_overlap", "where": "labels written in the panel",
                                          "text": first.get_text(), "over": second.get_text(),
                                          "share": round(share, 2)})
            # A label past the canvas edge, a pixel of rounding allowed.
            edge = 1.0
            for ax in ([] if cropped else fig.get_axes()):
                texts = [ax.xaxis.label, ax.yaxis.label] + _fi_axis_texts(ax, ax.xaxis) + _fi_axis_texts(ax, ax.yaxis)
                for text in texts:
                    if not text.get_visible() or not text.get_text().strip():
                        continue
                    box = text.get_window_extent(renderer)
                    if box.width <= 0 and box.height <= 0:
                        continue
                    if (box.x0 < figure_box.x0 - edge or box.x1 > figure_box.x1 + edge
                            or box.y0 < figure_box.y0 - edge or box.y1 > figure_box.y1 + edge):
                        found.append({"check": "label_clipped", "text": text.get_text()})
            return found

        def _fi_cross_findings(fig, renderer, cropped):
            # What _fi_label_findings does not see, because it reads one axes at a time: a text of
            # one panel drawn over a text of another (an x label over the title below it), and a
            # legend that lies over another panel or past the edge of the canvas. Measured on the
            # drawn canvas with the same share as the checks above.
            # (an axes that is not drawn - hidden, or the blank cell of a grid - has no text and covers nothing)
            axes_list = [a for a in fig.get_axes() if a.get_visible()]
            boxes = {id(ax): ax.get_window_extent(renderer) for ax in axes_list}

            def _fi_same_place(a, b):
                # A twin axis or an inset sits on the panel it belongs to; that is not a neighbour.
                return _fi_share(boxes[id(a)], boxes[id(b)]) > 0.5

            def _fi_empty(ax):
                return (not ax.axison and not ax.get_lines() and not ax.collections
                        and not ax.images and not ax.patches)

            items = []  # (owner axes or None, text, box)
            for ax in axes_list:
                texts = list(_fi_titles(ax))
                if ax.axison:
                    texts += [ax.xaxis.label, ax.yaxis.label]
                    texts += _fi_axis_texts(ax, ax.xaxis) + _fi_axis_texts(ax, ax.yaxis)
                texts += [t for t in ax.texts if t.get_visible()]
                for text in texts:
                    if not text.get_visible() or not text.get_text().strip():
                        continue
                    box = _FiText.get_window_extent(text, renderer)
                    if box.width > 0 and box.height > 0:
                        items.append((ax, text.get_text(), box))
            # (the figure title against the panel titles is the title_overlap check above)
            for text in [t for t in fig.texts if t is not getattr(fig, "_suptitle", None)]:
                if text.get_visible() and text.get_text().strip():
                    box = _FiText.get_window_extent(text, renderer)
                    if box.width > 0 and box.height > 0:
                        items.append((None, text.get_text(), box))
            legends = []  # (owner axes or None, legend)
            for ax in axes_list:
                leg = ax.get_legend()
                if leg is not None and leg.get_visible():
                    legends.append((ax, leg))
            for leg in fig.legends:
                if leg.get_visible():
                    legends.append((None, leg))
            found, texts_found = [], []
            for i, (oa, ta, a) in enumerate(items):
                for ob, tb, b in items[i + 1:]:
                    if oa is ob or (oa is not None and ob is not None and _fi_same_place(oa, ob)):
                        continue
                    if oa is None and ob is None:
                        continue
                    share = _fi_share(a, b)
                    if share >= _FI_TITLE_SHARE:
                        texts_found.append({"check": "label_overlap", "where": "labels of different panels",
                                            "text": ta, "over": tb, "share": round(share, 2)})
            # the worst few: a crowded grid would otherwise list every tick label
            found.extend(sorted(texts_found, key=lambda f: -f["share"])[:_FI_CROSS_MAX])
            figure_box = fig.bbox
            edge = 1.0
            for owner, leg in legends:
                try:
                    lb = leg.get_window_extent(renderer)
                except Exception:
                    continue
                if lb.width <= 0 or lb.height <= 0:
                    continue
                names = [t.get_text() for t in leg.get_texts()]
                title = " ".join(t.get_text() for t in _fi_titles(owner)) if owner is not None else ""
                for ax in axes_list:
                    if ax is owner or (owner is not None and _fi_same_place(owner, ax)) or _fi_empty(ax):
                        continue
                    # the share of the legend that lies over the other panel
                    x0, y0 = max(lb.x0, boxes[id(ax)].x0), max(lb.y0, boxes[id(ax)].y0)
                    x1, y1 = min(lb.x1, boxes[id(ax)].x1), min(lb.y1, boxes[id(ax)].y1)
                    covered = (max(0.0, x1 - x0) * max(0.0, y1 - y0)) / (lb.width * lb.height)
                    if covered >= _FI_TITLE_SHARE:
                        found.append({"check": "legend_over_panel", "axes_title": title, "legend": names,
                                      "over": " ".join(t.get_text() for t in _fi_titles(ax)),
                                      "share": round(covered, 2)})
                for ob, tb, b in items:
                    if ob is owner and owner is not None:
                        continue
                    if owner is not None and ob is not None and _fi_same_place(owner, ob):
                        continue
                    share = _fi_share(lb, b)
                    if share >= _FI_TITLE_SHARE:
                        found.append({"check": "legend_over_panel", "axes_title": title, "legend": names,
                                      "over": tb, "share": round(share, 2)})
                if not cropped and (lb.x0 < figure_box.x0 - edge or lb.x1 > figure_box.x1 + edge
                                    or lb.y0 < figure_box.y0 - edge or lb.y1 > figure_box.y1 + edge):
                    found.append({"check": "legend_off_canvas", "axes_title": title, "legend": names})
            # The legends of two different panels drawn over each other (each is placed against its own panel, so a long one
            # under each of two neighbours meets the other's).
            for i, (oa, la) in enumerate(legends):
                for ob, lb_ in legends[i + 1:]:
                    if oa is ob or (oa is not None and ob is not None and _fi_same_place(oa, ob)):
                        continue
                    try:
                        a, b = la.get_window_extent(renderer), lb_.get_window_extent(renderer)
                    except Exception:
                        continue
                    share = _fi_share(a, b) if min(a.width, a.height, b.width, b.height) > 0 else 0.0
                    if share >= _FI_TITLE_SHARE:
                        found.append({"check": "legend_overlap", "legend": [t.get_text() for t in la.get_texts()],
                                      "over": [t.get_text() for t in lb_.get_texts()], "share": round(share, 2)})
            # A panel squeezed to a sliver: it keeps less of the room its grid cell gives it than a copy for the paper may
            # lose (the same floor), because text around it (a long legend, labels) took the rest. A panel whose shape is
            # fixed (a map, an image), a colorbar and a panel placed by hand are not measured: their size is not the cell's.
            figure_px = fig.bbox
            for ax in axes_list:
                if _fi_empty(ax) or ax.name != "rectilinear" or ax.get_aspect() != "auto" or ax.get_label() == "<colorbar>":
                    continue
                spec = ax.get_subplotspec()
                if spec is None:
                    continue
                cell = spec.get_position(fig)
                if cell.width <= 0 or cell.height <= 0:
                    continue
                share = min(boxes[id(ax)].width / (cell.width * figure_px.width),
                            boxes[id(ax)].height / (cell.height * figure_px.height))
                if share < _FI_PAPER["panel_min_share"]:
                    found.append({"check": "panel_too_small", "axes_title": " ".join(t.get_text() for t in _fi_titles(ax)),
                                  "share": round(share, 2)})
            return found

        def _fi_layout(fig, cropped=False):
            # Text drawn over text, and a legend drawn over the data, measured on the
            # canvas the figure was saved from. None when it could not be measured.
            found = []
            try:
                try:
                    fig.canvas.draw()
                    renderer = fig.canvas.get_renderer()
                except Exception:
                    renderer = fig._get_renderer()
                suptitle = getattr(fig, "_suptitle", None)
                if suptitle is not None and suptitle.get_visible() and suptitle.get_text().strip():
                    box = suptitle.get_window_extent(renderer)
                    for ax in fig.get_axes():
                        for text in _fi_titles(ax):
                            share = _fi_share(box, text.get_window_extent(renderer))
                            if share >= _FI_TITLE_SHARE:
                                found.append({"check": "title_overlap", "text": suptitle.get_text(),
                                              "over": text.get_text(), "share": round(share, 2)})
                for ax in fig.get_axes():
                    legend = ax.get_legend()
                    if legend is None or not legend.get_visible():
                        continue
                    line_px, points = _fi_legend_hits(ax, legend, renderer)
                    if line_px > 0 or points > 0:
                        found.append({"check": "legend_over_data",
                                      "axes_title": " ".join(t.get_text() for t in _fi_titles(ax)),
                                      "legend": [t.get_text() for t in legend.get_texts()],
                                      "line_px": round(line_px, 1), "points": points})
                for legend in getattr(fig, "legends", []) or []:  # the figure's own legend over any panel's data
                    if not legend.get_visible():
                        continue
                    for ax in fig.get_axes():
                        line_px, points = _fi_legend_hits(ax, legend, renderer)
                        if line_px > 0 or points > 0:
                            found.append({"check": "legend_over_data",
                                          "axes_title": " ".join(t.get_text() for t in _fi_titles(ax)),
                                          "legend": [t.get_text() for t in legend.get_texts()],
                                          "line_px": round(line_px, 1), "points": points})
            except Exception:
                return None
            # The label checks have their own guard: a defect in them must not drop the
            # title and legend findings above.
            try:
                found.extend(_fi_label_findings(fig, renderer, cropped))
            except Exception:
                pass
            try:
                found.extend(_fi_cross_findings(fig, renderer, cropped))
            except Exception:
                pass
            return found

        _fi_savefig = _FiFigure.savefig

@@PAPER_SOURCE@@

        def _fi_label_log_axes(fig, renderer=None):
            # A log or symlog axis inside one decade labels one tick or none, so a reader cannot take a value off it; on a
            # narrow panel its labels can run into each other. Such an axis (fewer than three labels, or labels that
            # collide, none set by the script) gets ticks at 1, 5 and 2 times the powers of ten it covers, as many as stay
            # apart at the size they are drawn. Returns whether an axis was given new ticks.
            changed = False
            for ax in fig.get_axes():
                for name, axis, limits in (("x", ax.xaxis, ax.get_xlim()), ("y", ax.yaxis, ax.get_ylim())):
                    if axis.get_scale() not in ("log", "symlog") or not axis.get_visible():
                        continue
                    ticked = getattr(axis, "_fi_ticked", False)
                    if not ticked and (type(axis.get_major_formatter()).__name__ not in _FI_DEFAULT_FORMATTERS
                                       or type(axis.get_minor_formatter()).__name__ not in
                                       _FI_DEFAULT_FORMATTERS | {"NullFormatter"}
                                       or type(axis.get_major_locator()).__name__ == "FixedLocator"):
                        continue
                    lo, hi = sorted(float(v) for v in limits)
                    ticks = list(axis.get_major_ticks()) + list(axis.get_minor_ticks())
                    axis.get_ticklabels(which="both")
                    if not any(tick.label1.get_visible() for tick in ticks):
                        continue
                    if renderer is None:
                        renderer = _fi_draw(fig)
                    boxes = [text.get_window_extent(renderer) for text in _fi_axis_texts(ax, axis)]
                    if len(boxes) >= (2 if ticked else 3) and not any(
                            _fi_share(one, other) > 0.02 for i, one in enumerate(boxes) for other in boxes[i + 1:]):
                        continue
                    top = max(abs(lo), abs(hi))
                    low = lo if axis.get_scale() == "log" else top * 1e-6
                    powers = range(int(_fi_math.floor(_fi_math.log10(low))), int(_fi_math.ceil(_fi_math.log10(top))) + 1)
                    places = [0.0] + [sign * step * 10.0 ** k for step in (1, 5, 2) for k in reversed(powers)
                                      for sign in (1, -1)]
                    scale = axis.get_transform().transform
                    ends = [float(v) for v in scale([lo, hi])]
                    # Panels that share the axis share its ticks: they must stay apart on the smallest of them.
                    shared = getattr(ax, "get_shared_%s_axes" % name)().get_siblings(ax)
                    side = "width" if name == "x" else "height"
                    length = min(getattr(one.get_window_extent(renderer), side) for one in shared) or 1.0
                    label = ticks[0].label1
                    font, turn = label.get_fontproperties(), _fi_math.radians(label.get_rotation())
                    along, across = abs(_fi_math.cos(turn)), abs(_fi_math.sin(turn))
                    if name == "y":
                        along, across = across, along
                    gap = 0.4 * renderer.points_to_pixels(font.get_size_in_points())
                    kept = []
                    for value in places:
                        if not lo <= value <= hi or (value <= 0 and axis.get_scale() == "log"):
                            continue
                        at = (float(scale([value])[0]) - ends[0]) / ((ends[1] - ends[0]) or 1.0)
                        wide, high = renderer.get_text_width_height_descent(f"{value:g}", font, False)[:2]
                        half = (wide * along + high * across) / 2 / length
                        if all(abs(at - other) >= max(0.12, half + room + gap / length) for _v, other, room in kept):
                            kept.append((value, at, half))
                    if len(kept) < 2:
                        continue
                    values = sorted(one[0] for one in kept)
                    axis.set_ticks(values, labels=[f"{v:g}" for v in values])
                    axis.set_minor_formatter(_fi_mpl.ticker.NullFormatter())
                    axis._fi_ticked = changed = True  # FI's own ticks: a redraw gets them back the same way
                    (ax.set_xlim if axis is ax.xaxis else ax.set_ylim)(limits)
            return changed

        def _fi_wrap_titles(panels, renderer):
            # A panel's title wider than the panel, set on as many lines as its width needs.
            for ax in panels:
                room = ax.get_window_extent(renderer).width
                for title in _fi_all_titles(ax):
                    if not title.get_text().strip() or title.get_window_extent(renderer).width <= room:
                        continue
                    lines = []
                    for word in _fi_words(" ".join(title.get_text().split())):
                        title.set_text(lines[-1] + " " + word if lines else word)
                        if lines and title.get_window_extent(renderer).width <= room:
                            lines[-1] = title.get_text()
                        else:
                            lines.append(word)
                    title.set_text(chr(10).join(lines))

        def _fi_wrap_ylabels(fig, renderer, every=False):
            # A y label longer than its panel is set on several lines, unless that makes a panel lower or much narrower: a layout
            # engine makes room for the lines from the panels, and a figure it can no longer set out is drawn as strips. Returns the
            # labels changed, each with its text as the script wrote it.
            panels = _fi_panels(fig)
            # `every`: the x labels and the panels' titles too, for a figure whose panels' texts run into each other.
            texts = [ax.yaxis.label for ax in panels]
            if every:
                texts += [one for ax in panels for one in (ax.xaxis.label, *_fi_all_titles(ax))]
            written = [(label, label.get_text()) for label in texts]
            before = [ax.get_window_extent(renderer).frozen() for ax in panels]  # an axes gives its live box
            try:
                _fi_wrap_labels(fig, panels, renderer, x=every, over=1.0 if every else 1.1)
                if every:
                    _fi_wrap_titles(panels, renderer)
                changed = [(label, text) for label, text in written if label.get_text() != text]
                if not changed:
                    return []
                renderer = _fi_draw(fig)
                now = [ax.get_window_extent(renderer) for ax in panels]
                if every or all(a.height >= 0.95 * b.height and a.width >= 0.75 * b.width for a, b in zip(now, before)):
                    return changed
            except Exception:
                pass
            for label, text in written:
                label.set_text(text)
            _fi_draw(fig)
            return []

        def _fi_overhanging_legends(fig, renderer):
            # The legends set inside a panel (at a place of the panel itself, not beside it) that are larger than it.
            if fig.get_layout_engine() is None:
                return []
            out = []
            for ax in _fi_panels(fig):
                leg = ax.get_legend()
                if leg is None or not leg.get_visible() or not leg.get_in_layout() or leg._bbox_to_anchor is not None:
                    continue
                box, room = leg.get_window_extent(renderer), ax.get_window_extent(renderer)
                if box.height > room.height or box.width > room.width:
                    out.append(leg)
            return out

        _FI_LEGEND_FAULTS = ("legend_over_data", "legend_overlap", "panel_too_small")

        def _fi_save_set_out(fig, fname, cropped, started, args, kwargs, every=False, under=()):
            # Sets the panels out, saves the figure and measures the picture: what savefig returned, the seconds it took, and
            # the layout findings (None when not measured). The figure's layout and labels are then as they were.
            wrapped, large, engine = [], [], None
            try:
                if cropped or fig.get_layout_engine() is not None:
                    renderer = _fi_draw(fig)
                    # A layout engine makes room for a legend that is larger than its panel by making the panel smaller, and
                    # the legend stands out by more the next time the figure is drawn: every drawing, FI's own too, left lower
                    # panels, down to strips. The panels are set out without such a legend.
                    large = _fi_overhanging_legends(fig, renderer)
                    if large:
                        for leg in large:
                            leg.set_in_layout(False)
                        renderer = _fi_draw(fig)
                    # A y label longer than its panel runs over the figure's title and its legend. It is set on several lines
                    # where the room for them is made: by the layout, or by the crop.
                    wrapped = _fi_wrap_ylabels(fig, renderer, every)
                    for _ in range(2 if under else 0):  # each below its panel's labels as they are now
                        for leg in under:
                            _fi_hang(fig, leg.axes, leg, fig.canvas.get_renderer())
                        _fi_draw(fig)
                    # The panels stay where they are now while the figure is cropped, saved and measured.
                    engine = fig.get_layout_engine()
                    if engine is not None:
                        fig.set_layout_engine("none")
            except Exception:
                pass
            for leg in large:
                leg.set_in_layout(True)
            # A tight crop keeps an axis label that runs past the canvas edge: the crop is the widened box
            # (see _fi_overflow_box), since savefig's own tight box leaves that label out.
            if cropped:
                try:
                    pad = float(kwargs.get("pad_inches", _fi_mpl.rcParams["savefig.pad_inches"]))
                    box = _fi_overflow_box(fig, _fi_draw(fig))
                    kwargs["bbox_inches"] = _fi_mpl.transforms.Bbox.from_extents(
                        box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad)
                    kwargs["pad_inches"] = 0
                except Exception:
                    pass
            try:
                result = _fi_savefig(fig, fname, *args, **kwargs)
                saved_in = _fi_time.perf_counter() - started
                # Measuring draws the figure once more, so a figure that was slow to save is not measured.
                layout = _fi_layout(fig, cropped) if _fi_records and saved_in < 10 else None
                return result, saved_in, layout
            finally:
                # The layout and the labels go back: the record and the paper copy are made from the figure as the script wrote
                # it (a label set on the lines a low panel needed lost all but its first in the paper copy).
                if engine is not None:
                    fig.set_layout_engine(engine)
                for label, text in wrapped:
                    label.set_text(text)

        def _fi_faults(found, kinds):
            return [f for f in found or [] if f.get("check") in kinds or "different panels" in str(f.get("where"))]

        def _fi_save_mended(fig, fname, cropped, args, kwargs, faults):
            # The figure saved again, over the same file, with its legends below the panels and a canvas taller by what they take
            # (when a legend is at fault), and with each label and title no wider than its panel (when those of two panels run into
            # each other): from a copy, so the script's figure is not changed. Returns the copy and its layout
            # findings; raises when there is none, and the caller puts the first picture back.
            sizes = [t.get_fontsize() for leg in _fi_legends(fig) if leg.get_visible() for t in leg.get_texts()]
            every = any(f.get("check") not in _FI_LEGEND_FAULTS for f in faults)
            copy = _fi_copy_maker(fig)()
            # A legend the script set at a place of its own may be under the labels that get more lines: it is set below them.
            placed = any(leg.get_visible() and leg._bbox_to_anchor is not None for leg in _fi_legends(fig))
            if not sizes or not placed and all(f.get("check") not in _FI_LEGEND_FAULTS for f in faults):
                if not every:
                    raise ValueError("no legend")
                copy.set_layout_engine("constrained")
                return copy, _fi_save_set_out(copy, fname, cropped, _fi_time.perf_counter(), args, kwargs, True)[2]
            copy.set_layout_engine("constrained")
            width, height = (float(v) for v in copy.get_size_inches())
            paper_pt = _FI_PAPER["legend_pt"]
            # A script makes a long legend small to fit it over the plot; below the panels it has the room to be read.
            _FI_PAPER["legend_pt"] = max(max(sizes), 0.6 * float(_fi_mpl.rcParams["font.size"]))
            try:
                _moved, under, tall = _fi_legends_out(copy, _fi_panels(copy), width)
                if under:  # each under its own axes: the tallest is what a row of panels gives up
                    renderer = copy.canvas.get_renderer()
                    rows = _fi_grid(_fi_panels(copy))[0]
                    tall = rows * (max(leg.get_window_extent(renderer).height for leg in under) / copy.dpi + 0.05)
                copy.set_size_inches(width, min(height + tall, 2 * height))
                for ax in _fi_all_axes(copy):  # one the figure's legend replaced is no legend of the panel's any more
                    if ax.get_legend() is not None and not ax.get_legend().get_visible():
                        ax.legend_ = None
            finally:
                _FI_PAPER["legend_pt"] = paper_pt
            # What still takes the panels' height (a title of four lines, a legend that was below already) gets it from the canvas.
            renderer, rows, short = _fi_draw(copy), _fi_grid(_fi_panels(copy))[0], 0.0
            for ax in _fi_panels(copy):
                if ax.get_subplotspec() is not None:
                    least = 1.1 * _FI_PAPER["panel_min_share"] * ax.get_subplotspec().get_position(copy).height * height
                    short = max(short, least - ax.get_window_extent(renderer).height / copy.dpi)
            if short > 0:
                copy.set_size_inches(width, min(float(copy.get_size_inches()[1]) + rows * short, 2 * height))
            found = _fi_save_set_out(copy, fname, cropped, _fi_time.perf_counter(), args, kwargs, every, under)[2]

            def squeezed(ax):
                # Held to the room its place had on the script's canvas: what the canvas grew by is the legends'.
                spec = ax.get_subplotspec()
                if spec is not None:
                    cell = spec.get_position(copy)
                    box = ax.get_window_extent()
                    least = _FI_PAPER["panel_min_share"] * copy.dpi
                    return box.height < least * cell.height * height or box.width < least * cell.width * width
                return False
            if found and not any(squeezed(ax) for ax in _fi_panels(copy)):
                found = [f for f in found if f.get("check") != "panel_too_small"]
            return copy, found

        def _fi_recording_savefig(self, fname, *args, **kwargs):
            started = _fi_time.perf_counter()
            try:
                _fi_wrap_legends(self)
            except Exception:
                pass
            try:
                _fi_label_log_axes(self)
            except Exception:
                pass
            # Read before the crop below rewrites bbox_inches: a tight crop keeps every label.
            cropped = kwargs.get("bbox_inches", _fi_mpl.rcParams["savefig.bbox"]) == "tight"
            result, saved_in, layout = _fi_save_set_out(self, fname, cropped, started, args, dict(kwargs))
            # A legend over the data, panels that lost their room to one, or labels of two panels over each other: the picture is
            # saved again, mended, and stays only when nothing of that is left. `shown` is the figure the file holds.
            shown, as_drawn = self, None
            faults = _fi_faults(layout, _FI_LEGEND_FAULTS)
            if saved_in < 5 and faults:
                was = path = None
                try:
                    path = _fi_os.fspath(fname)
                    if not kwargs.get("format") and not _fi_os.path.splitext(path)[1]:  # matplotlib gives it an ending
                        path += "." + str(_fi_mpl.rcParams["savefig.format"])
                    with open(path, "rb") as handle:
                        was = handle.read()
                    copy, again = _fi_save_mended(self, fname, cropped, args, dict(kwargs), faults)
                    if again is not None and len(again) < len(layout) and not _fi_faults(again, _FI_LEGEND_FAULTS):
                        shown, as_drawn, layout, was = copy, layout, again, None
                except Exception:
                    pass
                if was is not None:
                    with open(path, "wb") as handle:
                        handle.write(was)
            record = plot = name = None
            if _fi_records:
                try:
                    name = _fi_os.path.basename(_fi_os.fspath(fname))
                    record = {"file": name, "axes": [{**_fi_axes(ax), **_fi_where(ax)} for ax in shown.get_axes()]}
                    # The words printed on the figure outside any panel (its title, a note), as the panels' are.
                    try:
                        record["texts"] = _fi_texts([getattr(shown, "_suptitle", None)] + list(shown.texts))[:12]
                        # the axis labels the whole figure shares (fig.supxlabel, fig.supylabel), for panels that write none
                        for key, side in (("shared_xlabel", "_supxlabel"), ("shared_ylabel", "_supylabel")):
                            for words in _fi_texts([getattr(shown, side, None)])[:1]:
                                record[key] = words
                        # every entry of the figure's own legend (never cut: each is read for the numbers it prints)
                        for words in _fi_texts([t for leg in getattr(shown, "legends", []) for t in leg.get_texts()]):
                            if words not in record["texts"]:
                                record["texts"].append(words)
                        box = _fi_figure_legend_box(shown)
                        if box is not None:
                            record["legend_box"] = box
                    except Exception:
                        pass
                    # A failure here leaves the key out: a record without "tick_pt" was
                    # not measured, one with null draws no tick labels.
                    try:
                        record["tick_pt"] = _fi_tick_pt(shown)
                    except Exception:
                        pass
                    if layout is not None:
                        record["layout"] = layout
                    if as_drawn is not None:  # what FI mended by setting the legends below the panels
                        record["layout_as_drawn"] = as_drawn
                    # Each seed's lines, for the engine to redraw a figure as the
                    # mean over the seeds. A redrawn figure is no seed's: FI's own redraw
                    # leaves none, and the model's leaves its lines under a name of their
                    # own (<stem>.redrawn.json), which the engine holds against the
                    # figure's before it keeps the redraw. Read before the paper copy,
                    # from the figure as the script drew it.
                    if _fi_os.environ.get("FI_REPLOT", "") in ("", "lines"):
                        plot = _fi_plot_data(self, name)
                except Exception:
                    record = None
            # The paper copy (figures/paper/<stem>.pdf and .png): drawn from a copy of
            # the figure, which stays as the script left it. This file name's earlier
            # copy goes first, whatever happens next: a copy that is not made again
            # (the save was slow, the copy failed) must not show an older figure.
            paper_dir = _fi_paper_dir(fname)
            if paper_dir is not None:
                try:
                    _fi_paper_clear(_fi_paper_outputs(fname, paper_dir)[1])
                    info = _fi_paper_copy(self, fname, paper_dir) if saved_in < 10 else {"skipped": "slow to save"}
                except Exception as exc:
                    info = {"error": repr(exc)[:300]}
                if record is not None:
                    record["paper"] = info
                    # Titles the paper copy does not show: the writer is told, so the caption can say it.
                    gone = ([info["suptitle_dropped"]] if info.get("suptitle_dropped") else []) + list(
                        info.get("titles_dropped") or []) + list(info.get("label_lines_dropped") or [])
                    if "error" not in info and "skipped" not in info and gone:
                        record["paper_dropped"] = gone
            if record is None:
                return result
            try:
                _fi_os.makedirs(_fi_records, exist_ok=True)
                stem = _fi_os.path.join(_fi_records, _fi_os.path.splitext(name)[0])
                with open(stem + ".json", "w", encoding="utf-8") as handle:
                    _fi_json.dump(record, handle)
                if plot is not None:
                    # Keyed on WHICH replicate this is, not on what it seeds
                    # with. The two used to be the same small integer; the
                    # seeds now stride far apart to keep the replicates' random
                    # streams disjoint, while the engine still looks these
                    # files up by ordinal (0, 1, 2 ...).
                    seed = "".join(c for c in _fi_os.environ.get("FI_REPLICATE_INDEX", "") if c.isdigit()) or "0"
                    of = ".redrawn.json" if _fi_os.environ.get("FI_REPLOT") else ".seed" + seed + ".json"
                    with open(stem + of, "w", encoding="utf-8") as handle:
                        _fi_json.dump(plot, handle)
            except Exception:
                pass
            return result

        _FiFigure.savefig = _fi_recording_savefig
except Exception:
    pass
try:
    # An error bar worked out as value minus lower end is -3e-17, not 0, where the
    # two are the same number (a share of 0 of 11 runs), and matplotlib then
    # refuses the whole figure. Such a length is 0; one that is really negative
    # still fails. A bar chart's error bars come through here too.
    import functools as _fi_functools

    import numpy as _fi_np
    from matplotlib.axes import Axes as _FiAxes

    _fi_errorbar = _FiAxes.errorbar

    def _fi_length(err, at):
        if err is None:
            return None
        try:
            size = _fi_np.asarray(err, dtype=float)
            top = _fi_np.nanmax(_fi_np.abs(_fi_np.concatenate([size.ravel(), _fi_np.asarray(at, dtype=float).ravel()])))
            small = (size < 0) & (size >= -1e-14 * top)
            return _fi_np.where(small, 0.0, size) if small.any() else err
        except Exception:
            return err

    @_fi_functools.wraps(_fi_errorbar)
    def _fi_errorbar_of_lengths(self, x, y, yerr=None, xerr=None, *args, **kwargs):
        return _fi_errorbar(self, x, y, _fi_length(yerr, y), _fi_length(xerr, x), *args, **kwargs)

    _FiAxes.errorbar = _fi_errorbar_of_lengths
except Exception:
    pass
try:
    # The house style draws grid lines behind the data, and matplotlib draws them over an image or a map: white lines
    # across a matrix read as part of it. Axes given a map lose the style's grid (y lines only); a script that asks for a
    # grid, before or after, has it.
    def _fi_map_without_grid(draw):
        @_fi_functools.wraps(draw)
        def drawn(self, *args, **kwargs):
            out = draw(self, *args, **kwargs)
            if not any(line.get_visible() for line in self.get_xgridlines()):
                self.grid(False)
            return out
        return drawn

    for _fi_name in ("imshow", "pcolormesh", "pcolor"):
        setattr(_FiAxes, _fi_name, _fi_map_without_grid(getattr(_FiAxes, _fi_name)))
except Exception:
    pass
'''


# The paper copy, inserted into the recorder above (at @@PAPER_SOURCE@@, inside
# its guarded block). A paper figure is the script's own figure drawn again under
# the paper profile, never a redraw from numbers: what it plots is what the
# script plotted. It is drawn from an independent copy of the figure (a pickle
# round trip), so the script's figure is never changed: a script that saves the
# same figure again (a PNG, then a PDF) saves it as it drew it, and nothing has
# to be undone. Only text changes size on the copy; lines, markers and a
# scatter's points are as the script drew them (a bubble's size is data).
_PAPER_SOURCE = '''\
        import copyreg as _fi_copyreg
        import functools as _fi_functools
        import io as _fi_io
        import pickle as _fi_pickle
        import types as _fi_types
        import matplotlib as _fi_mpl
        from matplotlib.legend import Legend as _FiLegend

        try:
            from matplotlib.backend_bases import _get_renderer as _fi_get_renderer
        except Exception:
            _fi_get_renderer = None

        _FI_PAPER = @@PAPER_PROFILE@@

@@PAPER_SIZE@@

        # The house style draws a legend without its box. A script that gives the box a colour did so for the names to be
        # read (white on a dark map): that legend keeps its box, unless the script says it has none.
        try:
            _fi_legend_init = _FiLegend.__init__

            @_fi_functools.wraps(_fi_legend_init)
            def _fi_legend_with_its_box(self, *args, **kwargs):
                if kwargs.get("frameon") is None and (kwargs.get("facecolor") is not None
                                                      or kwargs.get("edgecolor") is not None):
                    kwargs["frameon"] = True
                _fi_legend_init(self, *args, **kwargs)
                self._fi_box = {k: kwargs[k] for k in ("facecolor", "edgecolor", "labelcolor", "framealpha")
                                if kwargs.get(k) is not None} if kwargs.get("frameon") else {}

            _FiLegend.__init__ = _fi_legend_with_its_box
        except Exception:
            pass

        # Each legend keeps the artists it was made from, beside the texts it shows: the paper copy sets a legend
        # elsewhere with the same entries, each drawn as the legend drew it (its own drawn keys are only the first
        # piece of an error bar's).
        try:
            _fi_init_legend_box = _FiLegend._init_legend_box

            def _fi_legend_box(self, handles, labels, *args, **kwargs):
                handles, labels = list(handles), list(labels)
                result = _fi_init_legend_box(self, handles, labels, *args, **kwargs)
                try:
                    keys = list(self.legend_handles)
                    self._fi_entries = [(label, handle) for handle, label, key in zip(handles, labels, keys)
                                        if key is not None]
                except Exception:
                    pass
                return result

            _FiLegend._init_legend_box = _fi_legend_box
        except Exception:
            pass

        def _fi_paper_dir(fname):
            # The paper copy goes beside the figure, in figures/paper/, only for a
            # figure saved into a folder called "figures": FI's figure folder.
            if _fi_os.environ.get("FI_PAPER_FIGURES", "1") == "0":
                return None
            try:
                path = _fi_os.fspath(fname)
            except TypeError:
                return None
            if isinstance(path, bytes):
                path = _fi_os.fsdecode(path)
            parent = _fi_os.path.dirname(_fi_os.path.abspath(path))
            if _fi_os.path.basename(parent).lower() != "figures":
                return None
            return _fi_os.path.join(parent, _FI_PAPER["dirname"])

        def _fi_paper_outputs(fname, paper_dir):
            stem = _fi_os.path.splitext(_fi_os.path.basename(_fi_os.fsdecode(_fi_os.fspath(fname))))[0]
            return stem, [_fi_os.path.join(paper_dir, stem + ext) for ext in (".pdf", ".png")]

        def _fi_paper_clear(paths):
            for path in paths:
                try:
                    _fi_os.remove(path)
                except OSError:
                    pass

        class _FiCopier(_fi_pickle.Pickler):
            # Pickles the figure as one pyplot does not manage, so the copy is never made pyplot's current figure
            # (a later plt.savefig() of the script saves its own figure), and a plain function (a tick formatter's
            # lambda, which cannot be pickled) by reference: the copy shares it.
            def __init__(self, handle, fig, shared):
                _fi_pickle.Pickler.__init__(self, handle, protocol=_fi_pickle.HIGHEST_PROTOCOL)
                self._fi_fig = fig
                self._fi_shared = shared

            def reducer_override(self, obj):
                if obj is self._fi_fig:
                    state = obj.__getstate__()
                    state.pop("_restore_to_pylab", None)
                    return (_fi_copyreg._reconstructor, (type(obj), object, None), state)
                return NotImplemented

            def persistent_id(self, obj):
                if isinstance(obj, _fi_types.FunctionType):
                    self._fi_shared.append(obj)
                    return len(self._fi_shared) - 1
                return None

        class _FiCopyLoader(_fi_pickle.Unpickler):
            def __init__(self, handle, shared):
                _fi_pickle.Unpickler.__init__(self, handle)
                self._fi_shared = shared

            def persistent_load(self, pid):
                return self._fi_shared[pid]

        def _fi_copy_maker(fig):
            # A function that returns a new independent copy of fig at each call, with a canvas of its own. Raises
            # when the figure cannot be copied.
            shared = []
            handle = _fi_io.BytesIO()
            _FiCopier(handle, fig, shared).dump(fig)
            data = handle.getvalue()

            def make():
                from matplotlib.backends.backend_agg import FigureCanvasAgg

                copy = _FiCopyLoader(_fi_io.BytesIO(data), shared).load()
                FigureCanvasAgg(copy)
                return copy
            return make

        def _fi_spec(ax):
            # The place of an Axes in the figure's own grid: a colorbar made beside a panel puts the panel in a grid
            # of its own inside that place.
            try:
                spec = ax.get_subplotspec()
            except Exception:
                return None
            if spec is None:
                return None
            try:
                return spec.get_topmost_subplotspec()
            except Exception:
                return spec

        def _fi_panels(fig):
            # What a reader sees as panels: every visible Axes but a colorbar's.
            return [ax for ax in fig.get_axes() if ax.get_visible() and getattr(ax, "_colorbar", None) is None]

        def _fi_grid(panels):
            rows = cols = 1
            for ax in panels:
                spec = _fi_spec(ax)
                if spec is None:
                    continue
                r, c = spec.get_gridspec().get_geometry()
                rows, cols = max(rows, int(r)), max(cols, int(c))
            return rows, cols

        def _fi_place(ax):
            spec = _fi_spec(ax)
            try:
                if spec is not None:
                    return (spec.rowspan.start, spec.rowspan.stop, spec.colspan.start, spec.colspan.stop)
            except Exception:
                pass
            return tuple(round(float(v), 3) for v in ax.get_position().bounds)

        def _fi_cap(rows):
            # The tallest a paper copy is saved: the profile's height, or its rows at their least when that is more.
            p = _FI_PAPER
            return max(p["max_height_in"], max(1, int(rows)) * p["row_min_in"])

        def _fi_draw(fig):
            # Lays the figure out and places its text without painting it (a scatter of many points costs nothing
            # here); the renderer returned measures what is drawn where.
            try:
                renderer = _fi_get_renderer(fig)
                with renderer._draw_disabled():
                    fig.draw(renderer)
                return renderer
            except (AttributeError, TypeError):
                fig.canvas.draw()
                return fig.canvas.get_renderer()

        def _fi_overflow_box(fig, renderer):
            # The box a saved copy must keep, in inches. get_tightbbox leaves out an axis label that runs past
            # the canvas edge (a long x label on the right panel), so the crop would cut it; the box is widened
            # to every visible text's own extent, so a label that fits changes nothing.
            box = fig.get_tightbbox(renderer)
            x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
            dpi = float(fig.dpi)
            texts = list(fig.texts)
            for ax in _fi_all_axes(fig):
                texts += [ax.xaxis.label, ax.yaxis.label] + _fi_all_titles(ax) + list(ax.texts)
                for axis in (ax.xaxis, ax.yaxis):
                    # Only the ticks inside the axis range are drawn; matplotlib keeps spare tick objects beyond it.
                    lo, hi = sorted(axis.get_view_interval())
                    for tick in axis.get_major_ticks():
                        if lo <= tick.get_loc() <= hi:
                            texts += [tick.label1, tick.label2]
            for text in texts:
                if not text.get_visible() or not text.get_text().strip():
                    continue
                ext = text.get_window_extent(renderer)
                if ext.width <= 0 and ext.height <= 0:
                    continue
                x0 = min(x0, ext.x0 / dpi)
                y0 = min(y0, ext.y0 / dpi)
                x1 = max(x1, ext.x1 / dpi)
                y1 = max(y1, ext.y1 / dpi)
            return _fi_mpl.transforms.Bbox.from_extents(x0, y0, x1, y1)

        def _fi_all_axes(fig):
            # Every Axes, an inset's (a child of its Axes) included.
            out, seen, todo = [], set(), list(fig.get_axes())
            while todo:
                ax = todo.pop(0)
                if id(ax) in seen:
                    continue
                seen.add(id(ax))
                out.append(ax)
                todo.extend(getattr(ax, "child_axes", None) or [])
            return out

        def _fi_all_titles(ax):
            return [t for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None))
                    if t is not None]

        def _fi_legends(fig):
            out = [ax.get_legend() for ax in _fi_all_axes(fig)]
            return [leg for leg in out + list(getattr(fig, "legends", [])) if leg is not None]

        def _fi_other_pt(text):
            p = _FI_PAPER
            return min(max(float(text.get_fontsize()) * p["other_scale"], p["other_min_pt"]), p["other_max_pt"])

        def _fi_paper_text(fig):
            # Text at the body's sizes. Nothing else changes size.
            p = _FI_PAPER
            insets = {id(child) for ax in fig.get_axes() for child in (getattr(ax, "child_axes", None) or [])}
            for ax in _fi_all_axes(fig):
                inset = id(ax) in insets
                try:
                    ax.tick_params(axis="both", which="both", labelsize=p["tick_pt"])
                except Exception:
                    pass
                for axis in (ax.xaxis, ax.yaxis):
                    axis.label.set_fontsize(p["tick_pt"] if inset else p["label_pt"])
                    axis.get_offset_text().set_fontsize(p["tick_pt"])
                if inset:
                    for title in _fi_all_titles(ax):
                        title.set_fontsize(p["tick_pt"])
                for text in ax.texts:
                    text.set_fontsize(_fi_other_pt(text))
            for leg in _fi_legends(fig):
                for text in leg.get_texts():
                    text.set_fontsize(p["legend_pt"])
                leg.get_title().set_fontsize(p["legend_pt"])
            for key in ("_supxlabel", "_supylabel"):
                text = getattr(fig, key, None)
                if text is not None:
                    text.set_fontsize(p["label_pt"])
            skip = {id(getattr(fig, k, None)) for k in ("_suptitle", "_supxlabel", "_supylabel")}
            for text in fig.texts:
                if id(text) not in skip:
                    text.set_fontsize(_fi_other_pt(text))

        def _fi_rasterize_big(fig):
            # A collection of many points or cells is set as an image inside the vector PDF: drawn as vectors, a
            # scatter of 200,000 points made a 9 MB file that took a minute to save.
            out = 0
            for ax in _fi_all_axes(fig):
                for coll in ax.collections:
                    try:
                        if hasattr(coll, "get_coordinates"):
                            shape = coll.get_coordinates().shape
                            n = int(shape[0]) * int(shape[1])
                        else:
                            n = max(len(coll.get_offsets()), len(getattr(coll, "_paths", None) or []))
                    except Exception:
                        continue
                    if n > _FI_PAPER["raster_over"]:
                        coll.set_rasterized(True)
                        out += 1
            return out

        def _fi_set_loc(leg, loc):
            try:
                leg.set_loc(loc)
            except AttributeError:
                leg._loc = {"best": 0, "upper center": 9}[loc]

        def _fi_hang(fig, ax, leg, renderer):
            # Sets the legend under the axes: under its x tick labels and x label, 3 pt down. The distance is kept in
            # inches, not as a share of the axes' height: the labels keep their size when the canvas is made shorter
            # or taller after this, and a legend held by a share of the height was then drawn over them.
            box = ax.get_window_extent(renderer)
            bottom = box.y0
            try:
                bottom = min(bottom, ax.xaxis.get_tightbbox(renderer).y0)
            except Exception:
                pass
            down = _fi_mpl.transforms.ScaledTranslation(0, (bottom - box.y0) / fig.dpi - 3 / 72, fig.dpi_scale_trans)
            leg.set_bbox_to_anchor((0.5, 0), transform=ax.transAxes + down)

        def _fi_legend_entries(leg):
            # (label, artist) of each entry the legend shows, in its order, a label shown twice twice: the artists
            # it was made from, else its own drawn keys.
            texts = [t.get_text() for t in leg.get_texts()]
            kept = getattr(leg, "_fi_entries", None)
            if kept is not None and len(kept) == len(texts):
                return [(text, handle) for text, (_label, handle) in zip(texts, kept)]
            keys = [k for k in (getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", None) or [])
                    if k is not None]
            return [(text, keys[i]) for i, text in enumerate(texts) if i < len(keys)]

        def _fi_key_colour(value):
            from matplotlib.colors import to_hex

            try:
                arr = _fi_np.asarray(value, dtype=float)
                if arr.ndim == 2:
                    if not len(arr):
                        return None
                    arr = arr[0]
                return to_hex(arr, keep_alpha=True)
            except Exception:
                try:
                    return to_hex(value, keep_alpha=True)
                except Exception:
                    return str(value)

        def _fi_dash_drawn(artist):
            # The dashes of a line, or of the first of a set of lines (hlines), before they are scaled by its width.
            sets = getattr(artist, "_us_linestyles", None)
            pattern = sets[0] if sets else artist._unscaled_dash_pattern
            return "-" if pattern[1] is None else str([round(float(v), 2) for v in pattern[1]])

        def _fi_key_style(handle):
            # How a legend key draws its series: colour, line style and width, marker and its size, and alpha (fill,
            # edge, hatch, marker shape and size for a patch or a scatter). A container (error bars, bars) is drawn as
            # its first piece. A line without markers and a set of lines (hlines) look alike, whatever drew them.
            artist, depth = handle, 0
            while isinstance(artist, (tuple, list)) and depth < 4:
                artist = next((a for a in artist if a is not None), None)
                depth += 1
            if artist is None:
                return None
            try:
                alpha = artist.get_alpha()
                alpha = None if alpha is None else round(float(_fi_np.ravel(alpha)[0]), 3)
                bare = str(artist.get_marker()) in ("None", "none", "", " ") if hasattr(artist, "get_marker") else (
                    hasattr(artist, "_us_linestyles") and hasattr(artist, "get_segments"))
                if bare and str(artist.get_linestyle()) not in ("None", "none", "", " "):
                    return ("line", _fi_key_colour(artist.get_color()), _fi_dash_drawn(artist),
                            round(float(_fi_np.ravel(artist.get_linewidth())[0]), 3), alpha)
                if hasattr(artist, "get_marker"):
                    return ("line", _fi_key_colour(artist.get_color()), str(artist.get_linestyle()),
                            round(float(artist.get_linewidth()), 3), str(artist.get_marker()),
                            round(float(artist.get_markersize()), 3), _fi_key_colour(artist.get_markerfacecolor()),
                            alpha)
                if hasattr(artist, "get_facecolor"):
                    hatch = artist.get_hatch() if hasattr(artist, "get_hatch") else None
                    shape = sizes = None
                    if hasattr(artist, "get_paths") and hasattr(artist, "get_sizes"):
                        paths = artist.get_paths()
                        shape = (tuple(round(float(v), 3) for v in paths[0].vertices.flatten()) if len(paths)
                                 else None)
                        drawn = _fi_np.asarray(artist.get_sizes(), dtype=float)
                        sizes = (round(float(drawn.min()), 3), round(float(drawn.max()), 3)) if drawn.size else None
                    return (type(artist).__name__, _fi_key_colour(artist.get_facecolor()),
                            _fi_key_colour(artist.get_edgecolor()), str(hatch), shape, sizes, alpha)
            except Exception:
                pass
            return (type(artist).__name__, id(artist))

        def _fi_mergeable(groups):
            # One legend for several panels says a name is drawn alike in every panel, and a look has one name in all
            # of them: only when that is so, and no legend names two series alike.
            styles, looks = {}, {}
            for entries in groups:
                names = [label for label, _ in entries]
                if len(set(names)) != len(names):
                    return False
                for label, handle in entries:
                    style = _fi_key_style(handle)
                    if styles.setdefault(label, style) != style:
                        return False
                for look in {styles[label] for label in names}:
                    if looks.setdefault(look, {n for n in names if styles[n] == look}) != {n for n in names if styles[n] == look}:
                        return False
            return True

        def _fi_legend_kwargs(leg):
            box = getattr(leg, "_fi_box", None) or {}
            kw = {"frameon": True, **box} if box else {"frameon": False}
            for key in ("numpoints", "scatterpoints", "markerscale"):
                value = getattr(leg, key, None)
                if value is not None:
                    kw[key] = value
            handler_map = getattr(leg, "_custom_handler_map", None)
            if handler_map:
                kw["handler_map"] = handler_map
            return kw

        def _fi_fitted_legend(make, n, room, renderer, columns):
            # The legend make(ncol) with the most columns (up to `columns`) whose width fits
            # `room` pixels; one column when none fits. Earlier tries are removed.
            new = None
            for ncol in range(max(1, min(n, columns)), 0, -1):
                if new is not None:
                    new.remove()
                new = make(ncol)
                if new.get_window_extent(renderer).width <= room:
                    break
            return new

        def _fi_titled(new, title):
            if title:
                new.get_title().set_fontsize(_FI_PAPER["legend_pt"])
            return new

        def _fi_put_away(fig, leg):
            # A legend another one replaces. The constrained layout keeps room for every legend in the figure's list, a
            # hidden one too, so it leaves the list.
            leg.set_visible(False)
            fig.legends[:] = [one for one in fig.legends if one is not leg]

        def _fi_side(leg):
            # Where the figure's one legend went, in words.
            return ("above" if getattr(leg, "_outside_loc", None) == "upper" else "below") + " the panels"

        def _fi_one_below(fig):
            # Whether a figure legend the script made stands below the panels: another one set there is printed over it.
            return any(leg.get_visible() and getattr(leg, "_outside_loc", None) == "lower" for leg in fig.legends)

        def _fi_figure_legend(fig, legends, loc, renderer, merge):
            # One legend for the figure at `loc` ("outside lower center", ...), in place of `legends`; a constrained
            # layout makes room for it. Merged, a name the legends share is listed once (they draw it alike).
            # The layout sets an x label of the whole figure at the same edge as a legend below the panels and keeps room for
            # the larger of the two, not for both: the legend then goes above the panels (the copy has no title there).
            shared = getattr(fig, "_supxlabel", None)
            if loc == "outside lower center" and shared is not None and shared.get_visible() and shared.get_text().strip():
                loc = "outside upper center"
            entries, seen = [], set()
            for leg in legends:
                for label, handle in _fi_legend_entries(leg):
                    if merge and label in seen:
                        continue
                    seen.add(label)
                    entries.append((label, handle))
            if not entries:
                return None
            labels, handles = [label for label, _ in entries], [handle for _, handle in entries]
            title = next((leg.get_title().get_text() for leg in legends if leg.get_title().get_text()), "")
            columns = 6 if loc.endswith("center") else 1
            kw = _fi_legend_kwargs(legends[0])

            def make(ncol):
                return _fi_titled(fig.legend(handles, labels, loc=loc, ncol=ncol,
                                             fontsize=_FI_PAPER["legend_pt"], title=title or None, **kw), title)
            new = _fi_fitted_legend(make, len(labels), fig.bbox.width * 0.98, renderer, columns)
            for leg in legends:
                _fi_put_away(fig, leg)
            return new

        def _fi_flatten_figure_legends(fig, renderer):
            # A figure legend set "outside" the panels needs the constrained layout to make room for it. Under any other
            # layout it is set at the same side of the canvas, just beyond its edge, where the tight crop keeps it.
            anchors = {"lower": ("upper center", (0.5, 0.0)), "upper": ("lower center", (0.5, 1.0)),
                       "right": ("upper left", (1.0, 1.0)), "left": ("upper right", (0.0, 1.0))}
            for leg in list(getattr(fig, "legends", [])):
                side = getattr(leg, "_outside_loc", None)
                if not leg.get_visible() or side not in anchors:
                    continue
                entries = _fi_legend_entries(leg)
                if not entries:
                    continue
                labels, handles = [label for label, _ in entries], [handle for _, handle in entries]
                loc, anchor = anchors[side]
                kw = _fi_legend_kwargs(leg)
                columns = 6 if side in ("lower", "upper") else 1

                def make(ncol):
                    return fig.legend(handles, labels, loc=loc, bbox_to_anchor=anchor, ncol=ncol,
                                      fontsize=_FI_PAPER["legend_pt"], **kw)
                _fi_fitted_legend(make, len(labels), fig.bbox.width * 0.98, renderer, columns)
                _fi_put_away(fig, leg)

        def _fi_outside_figure_legends(fig, renderer):
            # A figure legend placed off the canvas (bbox_to_anchor below it, kept by a
            # tight crop) is set "outside" the panels instead.
            moved, below = [], []
            fb = fig.bbox
            for leg in list(getattr(fig, "legends", [])):
                if not leg.get_visible():
                    continue
                box = leg.get_window_extent(renderer)
                # A legend FI placed under its panels (the figure's one legend), inside the canvas: set again in as many columns
                # as the paper copy's width holds, and counted among the legends that take room of their own under the plot.
                drawn = [a.get_window_extent(renderer) for a in fig.get_axes() if a.get_visible()]
                if drawn and box.y0 >= fb.y0 - 1 and box.y1 <= min(b.y0 for b in drawn) + 1:
                    new = _fi_figure_legend(fig, [leg], "outside lower center", renderer, False)
                    if new is not None:
                        below.append(new)
                    continue
                if box.y0 < fb.y0 - 1:
                    loc = "outside lower center"
                elif box.y1 > fb.y1 + 1:
                    loc = "outside upper center"
                elif box.x1 > fb.x1 + 1:
                    loc = "outside right upper"
                elif box.x0 < fb.x0 - 1:
                    loc = "outside left upper"
                else:
                    continue
                new = _fi_figure_legend(fig, [leg], loc, renderer, False)
                if new is None:
                    continue
                moved.append({"panel": "figure", "to": loc})
                if loc == "outside lower center":
                    below.append(new)
            return moved, below

        def _fi_move_legends(fig, panels, renderer, several, constrained):
            # A legend over the data: first where matplotlib finds the emptiest corner; then, if that is over the
            # data too, under the plot: one legend for the figure under its panels when there are several and every
            # panel's legend draws each name alike, else under its own axes.
            moved, below, still, over = [], [], [], []
            for index, ax in enumerate(panels):
                leg = ax.get_legend()
                if leg is None or not leg.get_visible() or sum(_fi_legend_hits(ax, leg, renderer)) <= 0:
                    continue
                _fi_set_loc(leg, "best")
                leg.set_bbox_to_anchor(None)
                over.append((index, ax, leg))
            if over:
                # One draw places them all: each legend's place depends on its own axes only.
                renderer = _fi_draw(fig)
            for index, ax, leg in over:
                if sum(_fi_legend_hits(ax, leg, renderer)) <= 0:
                    moved.append({"panel": index, "to": "best"})
                else:
                    still.append((index, ax, leg))
            if still and several and constrained:
                shown = [ax.get_legend() for ax in panels]
                groups = [_fi_legend_entries(leg) for leg in shown if leg is not None and leg.get_visible()]
                if _fi_mergeable(groups) and not _fi_one_below(fig):
                    new = _fi_figure_legend(fig, [leg for _, _, leg in still], "outside lower center", renderer, True)
                    if new is not None:
                        # a panel whose own legend names the same series needs it no more (over empty axes it reads as data)
                        named = {label for label, _ in _fi_legend_entries(new)}
                        for leg in shown:
                            if leg is not None and {label for label, _ in _fi_legend_entries(leg)} <= named:
                                leg.set_visible(False)
                        moved += [{"panel": index, "to": _fi_side(new)} for index, _, _ in still]
                        below.append(new)
                        return moved, below, renderer
            for index, ax, leg in still:
                entries = _fi_legend_entries(leg)
                if not entries:
                    continue
                labels, handles = [label for label, _ in entries], [handle for _, handle in entries]
                title = leg.get_title().get_text()
                kw = _fi_legend_kwargs(leg)

                def make(ncol, ax=ax, labels=labels, handles=handles, title=title, kw=kw):
                    return _fi_titled(ax.legend(handles, labels, loc="upper center", ncol=ncol,
                                                fontsize=_FI_PAPER["legend_pt"], title=title or None, **kw), title)
                new = _fi_fitted_legend(make, len(labels), ax.get_window_extent(renderer).width, renderer, 6)
                _fi_hang(fig, ax, new, renderer)
                moved.append({"panel": index, "to": "below the axes"})
                below.append(new)
            return moved, below, renderer

        def _fi_legends_under_panels(panels, renderer):
            # The legends the script set under its panels, each under its own, as the figure is drawn: [(index, axes, legend)].
            under = []
            for index, ax in enumerate(panels):
                leg = ax.get_legend()
                if (leg is not None and leg.get_visible() and _fi_legend_entries(leg)
                        and leg.get_window_extent(renderer).y1 <= ax.get_window_extent(renderer).y0 + 1):
                    under.append((index, ax, leg))
            return under

        def _fi_join_legends_under(fig, panels, under, width, constrained):
            # The copy is narrower than the figure was drawn, and the legends under panels side by side run into each other
            # there. One legend for the figure when they draw each name alike (and the layout makes room for it); else each
            # in as many columns as its panel's share of the copy holds. The canvas has the copy's size (`width` inches)
            # and its text already.
            if len({round(float(ax.get_position().x0), 2) for _, ax, _ in under}) < 2:
                return [], []
            columns = len({round(float(ax.get_position().x0), 2) for ax in panels})
            renderer = fig.canvas.get_renderer()
            shown = [leg for leg in (ax.get_legend() for ax in panels) if leg is not None and leg.get_visible()]
            if constrained and not _fi_one_below(fig) and _fi_mergeable([_fi_legend_entries(leg) for leg in shown]):
                new = _fi_figure_legend(fig, [leg for _, _, leg in under], "outside lower center", renderer, True)
                if new is not None:  # its columns and its room are settled with the figure's other legends
                    return [{"panel": index, "to": _fi_side(new)} for index, _, _ in under], []
            made = []
            for _, ax, leg in under:
                entries, title, kw = _fi_legend_entries(leg), leg.get_title().get_text(), _fi_legend_kwargs(leg)
                labels, handles = [label for label, _ in entries], [handle for _, handle in entries]

                def make(ncol, ax=ax, labels=labels, handles=handles, title=title, kw=kw):
                    return _fi_titled(ax.legend(handles, labels, loc="upper center", ncol=ncol,
                                                fontsize=_FI_PAPER["legend_pt"], title=title or None, **kw), title)
                new = _fi_fitted_legend(make, len(labels), 0.95 * width * fig.dpi / columns, renderer, 6)
                _fi_hang(fig, ax, new, renderer)
                made.append(new)
            return [{"panel": index, "to": "below the axes"} for index, _, _ in under], made

        def _fi_words(text):
            # The words of a label: broken at spaces outside $...$ math.
            words, word, math = [], "", False
            for ch in text:
                if ch == "$":
                    math = not math
                if ch == " " and not math:
                    if word:
                        words.append(word)
                    word = ""
                else:
                    word += ch
            if word:
                words.append(word)
            return words

        def _fi_wrap(text, lines):
            # The label on `lines` lines of about equal length; unchanged when it is one word.
            words = _fi_words(text)
            if len(words) < 2:
                return text
            target = len(text) / lines
            out, line = [], ""
            for word in words:
                if line and len(line) + 1 + len(word) > target and len(out) < lines - 1:
                    out.append(line)
                    line = word
                else:
                    line = line + " " + word if line else word
            out.append(line)
            return "\\n".join(out)

        def _fi_wrap_legends(fig):
            # A legend set inside its panel and wider than the panel's share of the figure takes that width from every panel:
            # the layout makes room for it until the panels are strips. Its entries are set on as many lines as fit. A
            # legend the script placed beside or under the panel itself is left as it is.
            inside = []
            for ax in _fi_panels(fig):
                leg, spec = ax.get_legend(), ax.get_subplotspec()
                if leg is None or spec is None or not leg.get_visible() or getattr(leg, "_bbox_to_anchor", None) is not None:
                    continue
                grid = spec.get_gridspec()
                shares = grid.get_width_ratios() or [1] * grid.ncols
                inside.append((ax, leg, fig.bbox.width * sum(shares[c] for c in spec.colspan) / (sum(shares) or 1)))
            renderer = fig.canvas.get_renderer()
            drawn = {}
            if any(leg.get_window_extent(renderer).width > 0.5 * share for _ax, leg, share in inside):
                # What a colour bar or a label beside the panel takes is known only once the layout has run, here without
                # the legends, so that they do not make their own room.
                held = [(leg, leg.get_in_layout()) for _ax, leg, _share in inside]
                try:
                    for leg, _was in held:
                        leg.set_in_layout(False)
                    fig.draw_without_rendering()
                    drawn = {id(ax): ax.get_window_extent(renderer).width for ax, _leg, _share in inside}
                except Exception:
                    pass
                finally:
                    for leg, was in held:
                        leg.set_in_layout(was)
            for ax, leg, share in inside:
                room = 0.8 * share
                if drawn.get(id(ax), 0) > 0.3 * share:  # a panel the layout left next to nothing says nothing of the room
                    room = min(room, 0.98 * drawn[id(ax)])
                texts = leg.get_texts()
                wide = max((t.get_window_extent(renderer).width for t in texts), default=0.0)
                over = leg.get_window_extent(renderer).width - wide  # the keys and the padding
                if not wide or wide + over <= room or room - over <= 0.2 * room:
                    continue
                for t in texts:
                    # Filled line by line as wide as measured, on eight lines at most. An entry of the figure already on several
                    # is set again from its words for the narrower paper copy.
                    out = []
                    for word in _fi_words(" ".join(t.get_text().split())):
                        t.set_text(out[-1] + " " + word if out else word)
                        if out and (len(out) == 8 or t.get_window_extent(renderer).width <= 0.9 * (room - over)):
                            out[-1] = t.get_text()
                        else:
                            out.append(word)
                    t.set_text(chr(10).join(out))

        def _fi_wrap_labels(fig, panels, renderer, x=True, over=1.1):
            # An axis label longer than its axis (`over` times), cut by the canvas edge or running into the label of
            # the panel beside it is set on two (or three) lines, and so is the same label under the other panels.
            # With `x` off, the y labels alone.
            wrapped = []
            fb = fig.bbox
            for along_x in ((True, False) if x else (False,)):
                drawn = []
                for ax in panels:
                    label = ax.xaxis.label if along_x else ax.yaxis.label
                    if label.get_visible() and label.get_text().strip():
                        ext, box = label.get_window_extent(renderer), ax.get_window_extent(renderer)
                        # (where it starts and ends along its own length, the same across it, its axis' length)
                        drawn.append((label, *((ext.x0, ext.x1, ext.y0, ext.y1, box.width) if along_x
                                               else (ext.y0, ext.y1, ext.x0, ext.x1, box.height))))
                # Cut along its own length only: more lines make a label shorter and take more room the other way.
                first, last = (fb.x0, fb.x1) if along_x else (fb.y0, fb.y1)
                long = set()
                for label, start, end, low, high, room in drawn:
                    apart = 0.5 * label.get_fontsize() * fig.dpi / 72.0
                    if (end - start > over * room or start < first - 0.5 or end > last + 0.5
                            or any(other is not label and start < e + apart and s < end + apart and low < h and lo < high
                                   for other, s, e, lo, h, _room in drawn)):
                        long.add(label.get_text())
                for label, start, end, _low, _high, room in drawn:
                    text, length = label.get_text(), end - start
                    if text not in long or "\\n" in text:
                        continue
                    new = _fi_wrap(text, 2 if length <= 2 * room else 3)
                    if new == text:
                        continue
                    label.set_text(new)
                    ext = label.get_window_extent(renderer)
                    if (ext.width if along_x else ext.height) > over * room:
                        # Lines of about equal length by their letters are not equal as drawn (a formula is written longer than
                        # it is), and the longest ran into the next panel's label: filled word by word as measured instead.
                        lines = []
                        for word in _fi_words(text):
                            label.set_text(lines[-1] + " " + word if lines else word)
                            ext = label.get_window_extent(renderer)
                            if lines and (ext.width if along_x else ext.height) <= room:
                                lines[-1] = label.get_text()
                            else:
                                lines.append(word)
                        label.set_text(chr(10).join(lines))
                    wrapped.append(text)
            return wrapped

        def _fi_reflow_ylabels(fig, panels, renderer, rooms):
            # A y label (FI wrote it on the lines that suited the panel as drawn) set again from its words, on as many lines as
            # the paper copy's panel height needs: nothing is cut. `rooms` is {axes: height in pixels}.
            changed, touched = [], False  # the text of each label that was on one line and is now on several; any label reset
            for ax in panels:
                label = ax.yaxis.label
                words = " ".join(label.get_text().split())
                room = rooms.get(ax)
                if not label.get_visible() or not words or not room or room <= 0:
                    continue
                probe = _fi_mpl.text.Text(0, 0, "", fontproperties=label.get_fontproperties(), rotation=90)
                probe.set_figure(fig)
                lines, current = [], []
                for word in words.split(" "):
                    probe.set_text(" ".join(current + [word]))
                    if current and probe.get_window_extent(renderer).height > room:
                        lines.append(" ".join(current))
                        current = [word]
                    else:
                        current.append(word)
                lines.append(" ".join(current))
                new = chr(10).join(lines)
                if new != label.get_text():
                    if chr(10) not in label.get_text() and chr(10) in new:
                        changed.append(label.get_text())
                    label.set_text(new)
                    touched = True
            return changed, touched

        def _fi_one_y_label(panels):
            # A y label repeated by the panels beside each other is kept on the first of each row alone: the others
            # carry it only to say the same again, and it stands where their neighbour's data are.
            rows, shared_labels = {}, 0
            for ax in panels:
                place = _fi_place(ax)
                rows.setdefault(place[:2] if isinstance(place[0], int) else round(float(place[1]), 2), []).append(ax)
            for row in rows.values():
                row.sort(key=lambda ax: float(ax.get_position().x0))
                said = " ".join(row[0].yaxis.label.get_text().split())
                for ax in row[1:]:
                    if said and " ".join(ax.yaxis.label.get_text().split()) == said:
                        ax.set_ylabel("")
                        shared_labels += 1
            return shared_labels

        def _fi_legends_out(fig, panels, width):
            # Every legend of the figure is taken off the plots: one legend for the figure under its panels when they draw
            # each name alike, its entries on as many lines as half the figure's width needs; else each under its own axes.
            # Returns what moved, the legends set under their own axes, and the height in inches the figure's one takes.
            renderer = fig.canvas.get_renderer()
            shown = [leg for leg in _fi_legends(fig) if leg.get_visible() and _fi_legend_entries(leg)]
            if not shown:
                return [], [], 0.0
            probe = _fi_mpl.text.Text(0, 0, "", fontproperties=shown[0].get_texts()[0].get_fontproperties())
            probe.set_figure(fig)

            def fitted(text, room):
                out = []
                for word in _fi_words(" ".join(text.split())):
                    probe.set_text(out[-1] + " " + word if out else word)
                    if out and probe.get_window_extent(renderer).width <= room:
                        out[-1] = probe.get_text()
                    else:
                        out.append(word)
                return chr(10).join(out)
            where = [index for index, ax in enumerate(panels) if any(leg is ax.get_legend() for leg in shown)]
            titles = {" ".join(leg.get_title().get_text().split()) for leg in shown}
            if len(titles) == 1 and _fi_mergeable([_fi_legend_entries(leg) for leg in shown]):
                for leg in shown:
                    for text in leg.get_texts():
                        text.set_text(fitted(text.get_text(), 0.4 * width * fig.dpi))
                new = _fi_figure_legend(fig, shown, "outside lower center", renderer, True)
                if new is not None:
                    tall = new.get_window_extent(renderer).height / fig.dpi + 0.05
                    return [{"panel": index, "to": _fi_side(new)} for index in where], [], tall
            made = []
            columns = len({round(float(ax.get_position().x0), 2) for ax in panels}) or 1
            for ax in panels:
                leg = ax.get_legend()
                if leg is None or not any(leg is one for one in shown):
                    continue
                for text in leg.get_texts():
                    text.set_text(fitted(text.get_text(), 0.75 * width * fig.dpi / columns))
                entries, title, kw = _fi_legend_entries(leg), leg.get_title().get_text(), _fi_legend_kwargs(leg)
                labels, handles = [label for label, _ in entries], [handle for _, handle in entries]

                def make(ncol, ax=ax, labels=labels, handles=handles, title=title, kw=kw):
                    return _fi_titled(ax.legend(handles, labels, loc="upper center", ncol=ncol,
                                                fontsize=_FI_PAPER["legend_pt"], title=title or None, **kw), title)
                new = _fi_fitted_legend(make, len(labels), 0.95 * width * fig.dpi / columns, renderer, 6)
                _fi_hang(fig, ax, new, renderer)
                made.append(new)
            return [{"panel": index, "to": "below the axes"} for index in where], made, 0.0

        def _fi_paper_attempt(fig, mode, stem, outputs, warned, full=False, plain=False):
            # Draws `fig` (a copy) as the paper copy under one layout, "constrained", or "tight" or "none" when that
            # fails, and saves it to `outputs`. Raises when it cannot. `plain`: every legend goes under the plots and the
            # panels keep their height, whatever the figure's own arrangement was.
            p = _FI_PAPER
            panels = _fi_panels(fig)
            rows, cols = _fi_grid(panels)
            cap = p["plain_max_height_in"] if plain else _fi_cap(rows)
            drawn = [float(v) for v in fig.get_size_inches()]
            width, height, rule = _fi_paper_figure_size(drawn, rows, cols, p, full)
            info = {"file": p["dirname"] + "/" + stem + ".pdf", "png": p["dirname"] + "/" + stem + ".png",
                    "drawn_in": [round(v, 3) for v in drawn], "width": rule}
            # The size of each panel's plotting area as the figure was drawn, in inches: what the copy is held to.
            measure_failed = False
            try:
                first = _fi_draw(fig)
                under_panels = _fi_legends_under_panels(panels, first)
                # Every visible Axes, a twin, an inset and a colorbar's included: the copy is made from this very
                # figure, so each is the same object before and after.
                measured_axes = [ax for ax in _fi_all_axes(fig) if ax.get_visible()]
                drawn_panels = {id(ax): (ax.get_window_extent(first).width / fig.dpi,
                                         ax.get_window_extent(first).height / fig.dpi) for ax in measured_axes}
            except Exception:
                drawn_panels = None
                under_panels = []
                measured_axes = []
                measure_failed = True
            fig.set_layout_engine(mode)
            constrained = mode == "constrained"
            fig.set_size_inches(width, height)
            # No title inside the plot: the caption carries it. A one-panel figure
            # loses its title. In a figure of several panels the panels' titles name
            # them and stay, all of them, when each fits over its panel; else all go.
            dropped, kept = [], []
            sup = getattr(fig, "_suptitle", None)
            if sup is not None and sup.get_visible() and sup.get_text().strip():
                info["suptitle_dropped"] = sup.get_text()
                sup.set_visible(False)
            several = len({_fi_place(ax) for ax in panels}) > 1
            titles = [t for ax in panels for t in _fi_all_titles(ax) if t.get_visible() and t.get_text().strip()]

            def drop(texts):
                for text in texts:
                    dropped.append(text.get_text())
                    text.set_text("")
            if several:
                for text in titles:
                    text.set_fontsize(p["title_pt"])
            else:
                drop(titles)
            _fi_paper_text(fig)
            try:
                _fi_wrap_legends(fig)  # at the paper's width, before the layout makes room for them
            except Exception:
                pass
            info["y_labels_shared"] = _fi_one_y_label(panels)
            if plain:
                # An axis label of more than four lines is a list set under the axis' name: the name stays, and the record says
                # what the copy leaves out. A shorter one takes its height from the canvas too, not from the panel.
                for label in [one for ax in panels for one in (ax.xaxis.label, ax.yaxis.label)]:
                    lines = label.get_text().split(chr(10))
                    if len(lines) > 4:
                        label.set_text(lines[0])
                        info.setdefault("label_lines_dropped", []).append(" ".join(" ".join(lines[1:]).split()))
                most = max((ax.xaxis.label.get_text().count(chr(10)) for ax in panels), default=0)
                joined, own_under, tall = _fi_legends_out(fig, panels, width)
                height = min(cap, height + most * p["label_pt"] * 1.2 / 72 + tall)
                fig.set_size_inches(width, height)
            else:
                joined, own_under = _fi_join_legends_under(fig, panels, under_panels, width, constrained)
            rasterized = _fi_rasterize_big(fig)
            pre_wrapped = []
            try:
                # Before the layout: a panel is expected to keep about 60% of the height of its row of the canvas.
                guess = {ax: 0.6 * height * fig.dpi / max(1, rows) for ax in panels}
                pre_wrapped += _fi_reflow_ylabels(fig, panels, fig.canvas.get_renderer(), guess)[0]
            except Exception:
                guess = {}
            renderer = _fi_draw(fig)
            try:
                # The layout has sized the panels: the labels are set again to the heights they got, unless one was left
                # next to nothing.
                rooms = {}
                for ax in panels:
                    got = ax.get_window_extent(renderer).height
                    rooms[ax] = got if got >= 0.4 * guess.get(ax, 0) else guess.get(ax)
                more, touched = _fi_reflow_ylabels(fig, panels, renderer, rooms)
                pre_wrapped += more
                if touched:
                    renderer = _fi_draw(fig)
            except Exception:
                pass
            if several and titles:
                room = {id(t): ax.get_window_extent(renderer).width for ax in panels for t in _fi_all_titles(ax)}
                if all(t.get_window_extent(renderer).width <= room.get(id(t), 0) for t in titles):
                    kept = [t.get_text() for t in titles]
                else:
                    drop(titles)
                    renderer = _fi_draw(fig)
            wrapped = pre_wrapped + _fi_wrap_labels(fig, panels, renderer)
            if wrapped:
                renderer = _fi_draw(fig)
            if not constrained:
                _fi_flatten_figure_legends(fig, renderer)
                renderer = _fi_draw(fig)
            # In a plain copy the figure's one legend has its place and its room already.
            moved, below = _fi_outside_figure_legends(fig, renderer) if constrained and not plain else ([], [])
            below += own_under
            if moved:
                renderer = _fi_draw(fig)
            more, under, renderer = _fi_move_legends(fig, panels, renderer, several, constrained)
            moved += joined + more
            below += under
            if below:
                # A legend set under the plot takes room of its own: the canvas grows by
                # it, up to the height cap, so the panels keep their height.
                renderer = _fi_draw(fig)
                extra = max(leg.get_window_extent(renderer).height for leg in below) / fig.dpi + 0.05
                height = min(height + extra, cap)
                fig.set_size_inches(width, height)
                renderer = _fi_draw(fig)

            def under_the_labels(renderer):
                # Each legend set under its own axes, below the labels as they are drawn now.
                for _ in range(2 if below else 0):
                    for leg in below:
                        if leg.axes is not None:
                            _fi_hang(fig, leg.axes, leg, renderer)
                    renderer = _fi_draw(fig)
                return renderer
            renderer = under_the_labels(renderer)
            if below:
                # The y labels were set to the height the panels had before the canvas made room for the legends.
                try:
                    rooms = {ax: ax.get_window_extent(renderer).height for ax in panels}
                    if _fi_reflow_ylabels(fig, panels, renderer, rooms)[1]:
                        renderer = under_the_labels(_fi_draw(fig))
                except Exception:
                    pass
            more_wrapped = _fi_wrap_labels(fig, panels, renderer)
            if more_wrapped:
                wrapped += more_wrapped
                renderer = under_the_labels(_fi_draw(fig))
            try:
                # The panels have their final width: the labels of a log axis are thinned to what fits it.
                if _fi_label_log_axes(fig, renderer):
                    renderer = under_the_labels(_fi_draw(fig))
            except Exception:
                pass
            # Anything still off the canvas (text placed outside the axes by hand) is kept by a tight crop, as is
            # everything when the layout is not a constrained one; the canvas is then narrowed (and shortened) by
            # what the crop adds, so the saved copy is no wider than the paper width and no taller than the cap.
            pad = 0.02
            tight = not constrained
            box = _fi_overflow_box(fig, renderer)
            if tight or box.x0 < -0.02 or box.x1 > width + 0.02 or box.y0 < -0.02 or box.y1 > height + 0.02:
                tight = True
                for _ in range(4):
                    wide = box.width + 2 * pad - width
                    tall = box.height + 2 * pad - cap
                    if wide <= 0.02 and tall <= 0.02:
                        break
                    w_now, h_now = (float(v) for v in fig.get_size_inches())
                    fig.set_size_inches(max(w_now - max(wide, 0.0), width * 0.5), max(h_now - max(tall, 0.0), cap * 0.3))
                    renderer = _fi_draw(fig)
                    box = _fi_overflow_box(fig, renderer)
                if box.height + 2 * pad > cap + 0.05:
                    # Taller than a page allows even after shortening: no copy rather than one the page cannot hold.
                    raise ValueError("the copy is %.2f in tall, more than the %.2f in a paper figure may be"
                                     % (box.height + 2 * pad, cap))
            saved = ([box.width + 2 * pad, box.height + 2 * pad] if tight
                     else [float(v) for v in fig.get_size_inches()])
            layout = []
            for index, ax in enumerate(panels):
                leg = ax.get_legend()
                if leg is not None and leg.get_visible():
                    line_px, points = _fi_legend_hits(ax, leg, renderer)
                    if line_px > 0 or points > 0:
                        layout.append({"check": "legend_over_data", "panel": index,
                                       "legend": [t.get_text() for t in leg.get_texts()],
                                       "line_px": round(line_px, 1), "points": points})
            try:
                # A title over the tick labels of the panel above it, a legend over a label of the whole figure.
                layout += [f for f in _fi_cross_findings(fig, renderer, True) if f["check"] != "panel_too_small"]
            except Exception:
                pass
            # How much of its drawn size each panel kept in the copy (both sizes taken from the drawn panels).
            panels_in, panel_share = [], None
            scale = width / drawn[0] if drawn[0] > 0 else 1.0
            try:
                for ax in (measured_axes if drawn_panels else []):
                    box_now = ax.get_window_extent(renderer)
                    now = (box_now.width / fig.dpi, box_now.height / fig.dpi)
                    panels_in.append([round(now[0], 3), round(now[1], 3)])
                    before = drawn_panels[id(ax)]
                    if before[0] > 0 and before[1] > 0:
                        share = min(now[0] / (before[0] * scale), now[1] / (before[1] * scale))
                        panel_share = share if panel_share is None else min(panel_share, share)
            except Exception:
                measure_failed = True
            plot_in = None
            try:
                boxes = [ax.get_window_extent(renderer) for ax in panels]
                plot_in = [round(min(b.width for b in boxes) / fig.dpi, 3), round(min(b.height for b in boxes) / fig.dpi, 3)]
            except Exception:
                pass
            # A copy tried at the full text width because the half-width one could not be read is kept when its own plotting
            # area can be: turning it down leaves the unreadable one in the paper.
            # So is a plain one, the last there is: without it the figure as drawn goes into the paper.
            rescued = full and plot_in is not None and _fi_readable({"plot_in": plot_in}) >= 1.0
            if panel_share is not None and panel_share < p["panel_min_share"] and not rescued:
                raise ValueError("a panel is left %.0f%% of its drawn size, under the %.0f%% a copy keeps"
                                 % (100 * panel_share, 100 * p["panel_min_share"]))
            if panel_share is not None and panel_share < p["panel_min_share"]:
                info["readable_at_full_width"] = True  # small against its drawn size, and large enough to read
            # Texts of the copy that run into each other: the words written in the cells of a map, the ticks of an axis.
            try:
                crowded = sum(1 for f in _fi_label_findings(fig, renderer, True) if f["check"] == "label_overlap")
            except Exception:
                crowded = 0
            ticks = _fi_tick_pt(fig)
            labels = [float(t.get_fontsize()) for ax in panels for t in (ax.xaxis.label, ax.yaxis.label)
                      if t.get_visible() and t.get_text().strip()]
            _fi_os.makedirs(_fi_os.path.dirname(outputs[0]), exist_ok=True)
            # The crop is passed as the box itself: savefig's own "tight" would leave out the same label.
            crop = _fi_mpl.transforms.Bbox.from_extents(box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad)
            kw = {"bbox_inches": crop if tight else None, "pad_inches": 0 if tight else pad, "dpi": p["dpi"]}
            # Only the layout the copy is saved with counts: a long legend just set under its panel leaves the panels no height
            # until the canvas has grown by it.
            del warned[:]
            with _fi_mpl.rc_context({"pdf.fonttype": 42, "savefig.bbox": "standard"}):
                _fi_savefig(fig, outputs[0], format="pdf", **kw)
                _fi_savefig(fig, outputs[1], format="png", **kw)
            info.update({
                "width_in": round(saved[0], 3), "height_in": round(saved[1], 3),
                "fit": mode + (", cropped" if tight else ""),
                "tick_pt": ticks, "label_pt": min(labels) if labels else None,
                "titles_dropped": dropped, "titles_kept": kept, "labels_wrapped": wrapped,
                "legend_moved": moved, "layout": layout, "panels_in": panels_in, "plot_in": plot_in, "crowded": crowded,
                "panel_share": None if panel_share is None else round(panel_share, 3),
                # "ok" when every axes was measured; "failed" when a measurement was tried and not completed: the
                # paper then does not use this copy.
                "panel_measure": "failed" if measure_failed else "ok",
            })
            if rasterized:
                info["rasterized"] = rasterized
            return info

        def _fi_readable(info):
            # How a copy's smallest plotting area stands against the least a reader can follow: 1.0 or more is
            # readable. A copy whose areas were not measured is taken as readable (nothing to go on).
            plot = info.get("plot_in")
            if not plot or "error" in info:
                return 1.0
            least = _FI_PAPER["readable_in"]
            return min(plot[0] / least[0], plot[1] / least[1])

        def _fi_paper_copy(fig, fname, paper_dir):
            # The paper copy of fig, drawn from an independent copy of it: fig itself is never changed. The caller
            # has removed this file name's earlier copy; when no copy can be made, none is left. Never raises.
            stem, outputs = _fi_paper_outputs(fname, paper_dir)
            try:
                _fi_os.makedirs(paper_dir, exist_ok=True)
            except OSError as exc:
                return {"error": "no folder for the paper copy: " + repr(exc)[:240]}
            try:
                make = _fi_copy_maker(fig)
            except Exception as exc:
                return {"error": "the figure could not be copied: " + repr(exc)[:240]}
            info = _fi_paper_fitted(make, stem, outputs)
            if "error" in info or info.get("plain") or not info.get("layout") and _fi_readable(info) >= 1.0:
                return info
            # A legend still over the data, texts and legends of two panels over each other, or panels too low to read (a long
            # legend took their height): the plain copy, which grows by its legend, replaces this one when it has none of them.
            kept = []
            for path in outputs:
                with open(path, "rb") as handle:
                    kept.append(handle.read())
            plain = _fi_paper_layouts(make, stem, outputs, True, True)
            if ("error" not in plain and not plain.get("layout") and _fi_readable(plain) >= min(1.0, _fi_readable(info))
                    and (info.get("layout") or _fi_readable(plain) > _fi_readable(info))):
                plain["plain"] = True
                return plain
            for path, data in zip(outputs, kept):
                with open(path, "wb") as handle:
                    handle.write(data)
            return info

        def _fi_paper_fitted(make, stem, outputs):
            # The paper copy at the width its shape asks for, else at the full one, else the plain copy; its record.
            info = _fi_paper_layouts(make, stem, outputs, False)
            if "error" in info:
                # The figure as drawn would go into the paper, whatever lies over its data: the copy is tried at the full text
                # width, then with every legend set under the plots and room made for it.
                for plain in (False, True):
                    other = _fi_paper_layouts(make, stem, outputs, True, plain)
                    if "error" not in other:
                        other["layouts_failed"] = [info["error"]] + other.get("layouts_failed", [])
                        if plain:
                            other["plain"] = True
                        return other
                    info["error"] = (info["error"] + ("; plain " if plain else "; at the full width ") + other["error"])[:1200]
                return info
            if info.get("width") == "half" and (_fi_readable(info) < 1.0 or info.get("crowded")):
                # A half-width copy whose plotting area is too small to read, or whose texts run into each other, is made
                # at the full text width first, before anything else is given up; it stays only when that helps.
                wide = _fi_paper_layouts(make, stem, outputs, True)
                if "error" not in wide and (_fi_readable(wide) > _fi_readable(info) if _fi_readable(info) < 1.0
                                            else wide.get("crowded", 0) < info["crowded"]):
                    wide["widened"] = True
                    return wide
                _fi_paper_clear(outputs)
                info = _fi_paper_layouts(make, stem, outputs, False)
            return info

        def _fi_paper_layouts(make, stem, outputs, full, plain=False):
            # The first of the layouts "constrained", "tight", "none" that gives a copy, as its record; the record
            # {"error": ...} when none does.
            started = _fi_time.perf_counter()
            failed = []
            for mode in ("constrained",) if plain else ("constrained", "tight", "none"):
                if failed and _fi_time.perf_counter() - started > _FI_PAPER["budget_s"]:
                    failed.append("no time left for another layout")
                    break
                try:
                    # matplotlib itself says when a constrained layout gave up ("axes sizes collapsed to zero") and
                    # drew the panels as slivers: a copy drawn that way is not kept; the next layout is tried, and
                    # with none left the figure is placed from its PNG.
                    with _fi_warnings.catch_warnings(record=True) as caught:
                        _fi_warnings.simplefilter("always")
                        info = _fi_paper_attempt(make(), mode, stem, outputs, caught, full, plain)
                    if any("collapsed" in str(w.message) for w in caught):
                        raise ValueError("the layout collapsed the panels")
                except Exception as exc:
                    _fi_paper_clear(outputs)
                    failed.append(mode + ": " + repr(exc)[:200])
                    continue
                if failed:
                    info["layouts_failed"] = failed
                return info
            return {"error": "; ".join(failed)[:600]}
'''


def _boot_paper_source() -> str:
    """The paper copy's part of the bootstrap: the profile's values and the size rule, written once in this module."""
    import inspect
    import textwrap

    size_rule = inspect.getsource(paper_figure_size).replace("def paper_figure_size(", "def _fi_paper_figure_size(", 1)
    size_rule = size_rule.replace("p = profile or paper_profile()", "p = profile", 1)
    return (_PAPER_SOURCE
            .replace("@@PAPER_PROFILE@@", repr(paper_profile()))
            .replace("@@PAPER_SIZE@@", textwrap.indent(size_rule, " " * 8)))


def write_boot(fi_dir: Path, paper_style: str = "briefing") -> Path:
    """Write the ``sitecustomize.py`` bootstrap under ``<fi_dir>/plotstyle/``
    and return that directory. The engine prepends it to the experiment
    subprocess's ``PYTHONPATH`` so Python auto-imports it at startup."""
    boot_dir = Path(fi_dir) / BOOT_DIRNAME
    boot_dir.mkdir(parents=True, exist_ok=True)
    (boot_dir / "sitecustomize.py").write_text(
        _boot_source(paper_style), encoding="utf-8",
    )
    return boot_dir
