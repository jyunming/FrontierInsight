"""Results and figures that show nothing are sent back, and left out when they stay (core/degenerate_results.py, made after the
run through core/result_checks.py). Neutral toy records; the recorder test runs a real plot."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from core import degenerate_results as dr
from core import reported_settings as rs
from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
from core.engine import Engine
from core.execution import ExecutionResult
from core.plot_style import write_boot

RATES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]


def _cells(**metrics: Any) -> list[dict[str, Any]]:
    """Eight settings of one setting; each keyword is a quantity, as a function of the setting or a fixed number."""
    cells = []
    for r in RATES:
        cells.append({"cell": {"rate": r}, "metrics": {
            name: [fn(r) if callable(fn) else fn] for name, fn in metrics.items()}})
    return cells


REPORTED = {"gain", "loss", "level", "capped", "counted", "rate"}


def _flags(cells: list[dict[str, Any]], reported: set[str] = REPORTED, exempt: set[str] = frozenset()) -> list[tuple[str, str]]:
    return [(p.name, p.kind) for p in dr.quantity_problems(cells, reported, exempt)]


# ---- quantities -----------------------------------------------------------------------------------------------------------


def test_a_quantity_that_is_the_same_at_every_setting_while_others_change_is_caught() -> None:
    found = dr.quantity_problems(_cells(gain=lambda r: 3 * r, level=2.5), REPORTED, set())
    assert [(p.name, p.kind, p.value, p.cells) for p in found] == [("level", "constant", 2.5, 8)]
    assert "`level` is 2.5 at every one of the 8 settings although other results change with them" in found[0].says()


def test_a_quantity_at_its_own_floor_for_most_settings_is_not_a_fault() -> None:
    """A real study's error, reported at the floor the plan declares for it, was sent back twice and left out of the paper."""
    assert _flags(_cells(gain=lambda r: r, level=lambda r: max(1e-6, 1e-3 * (3 - r)))) == []


@pytest.mark.parametrize("name,fn", [
    ("loss", lambda r: 100.0 / r),                   # moves
    ("counted", lambda r: float(r > 3)),             # an indicator sits at 0 or 1 for most settings: allowed
    ("capped", lambda r: min(r, 7.0)),               # reaches its largest value at only two settings of eight
    ("level", lambda r: 0.0 if r > 2 else 1.5),      # mostly zero: allowed
])
def test_quantities_that_may_be_where_they_are_pass(name: str, fn: Any) -> None:
    assert _flags(_cells(gain=lambda r: 3 * r, **{name: fn})) == []


def test_only_what_the_analysis_reports_and_is_not_a_setting_is_judged() -> None:
    cells = _cells(gain=lambda r: 3 * r, diagnostic=1e-16, level=2.5)
    assert _flags(cells, {"gain", "level"}) == [("level", "constant")], "a diagnostic nobody reports is not a result"
    assert _flags(cells, {"gain", "level"}, {"level"}) == [], "a fixed setting echoed back is not a result"
    echo = _cells(gain=lambda r: 3 * r, rate_hz=lambda r: r)
    assert _flags(echo, {"gain", "rate_hz"}) == []
    # a quantity reported under its name with a unit word added is reported
    assert _flags(_cells(gain=lambda r: 3 * r, level_kg=2.5), {"gain", "level"}) == [("level_kg", "constant")]


def test_everything_the_same_is_flat_outputs_and_a_single_setting_has_nothing_to_compare() -> None:
    assert _flags(_cells(gain=1.0, level=2.5)) == [], "when nothing changes, core.flat_output says so"
    assert _flags(_cells(gain=lambda r: r, level=2.5)[:2]) == []
    one = [{"cell": {"rate": 1.0}, "metrics": {"gain": [1.0], "level": [2.0]}}] * 8
    assert _flags(one) == []


# ---- figures --------------------------------------------------------------------------------------------------------------


def _record(directory: Path, stem: str, panels: list[dict[str, Any]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}.json").write_text(json.dumps({"file": f"{stem}.png", "axes": [
        {"title": p.get("title", ""), "xlabel": p.get("xlabel", ""), "series": p.get("series", [])} for p in panels]}), encoding="utf-8")
    (directory / f"{stem}.seed0.json").write_text(json.dumps({"file": f"{stem}.png", "axes": [
        {"title": p.get("title", ""), "xlabel": p.get("xlabel", ""), "lines": p.get("lines", []),
         **({"draws_other": p["draws_other"]} if "draws_other" in p else {})} for p in panels]}), encoding="utf-8")


def _line(x: list[float], y: list[float], kind: str = "data") -> dict[str, Any]:
    return {"label": "a", "kind": kind, "x": x, "y": y}


def test_a_panel_that_draws_nothing_and_a_series_at_one_x_are_caught(tmp_path: Path) -> None:
    _record(tmp_path, "empty_one", [{"title": "First", "xlabel": "x"}, {"title": "Second", "xlabel": "x"}])
    _record(tmp_path, "one_x", [{"title": "Trend", "lines": [_line([5.0] * 6, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]}])
    got = dr.figure_problems(tmp_path, ["empty_one.png", "one_x.png"])
    assert [(p.figure, p.panel, p.kind) for p in got] == [
        ("empty_one.png", "First", "empty"), ("empty_one.png", "Second", "empty"), ("one_x.png", "Trend", "one_x")]
    assert "`empty_one.png`, panel \"First\" draws no data" in got[0].says()
    assert "plots 6 points all at x = 5 (a), so it shows no trend" in got[2].says()


def test_panels_that_draw_something_pass(tmp_path: Path) -> None:
    _record(tmp_path, "fine", [
        {"title": "Line", "lines": [_line([1.0, 2.0, 3.0], [1.0, 4.0, 9.0])], "series": [{"label": "a"}]},
        {"title": "Bars", "draws_other": True},
        {"title": "One marker", "lines": [_line([5.0], [1.0])]},
        {"title": "A vertical reference", "lines": [_line([5.0, 5.0], [0.0, 1.0])]},
        {"title": "A horizontal level with data", "lines": [_line([1.0, 9.0, 4.0], [2.0, 2.0, 2.0], kind="hline"),
                                                           _line([1.0, 2.0, 3.0], [1.0, 4.0, 9.0])]},
        {"title": "Constant y at a few x", "lines": [_line([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])]},
    ])
    _record(tmp_path, "boundary", [
        {"title": "A boundary that stays, on a map", "draws_other": True, "lines": [_line([3.5] * 4, [0.0, 1.0, 2.0, 3.0])]},
        {"title": "Repeats at each setting", "lines": [_line([x] * 3, [1.0, 1.1, 1.2]) for x in (12.0, 20.0)]},
        {"title": "Beside a trend", "lines": [_line([5.0] * 3, [1.0, 2.0, 3.0]), _line([1.0, 2.0, 3.0], [1.0, 4.0, 9.0])]}])
    assert dr.figure_problems(tmp_path, ["fine.png", "boundary.png"]) == []
    assert dr.figure_problems(tmp_path, ["nothing_recorded.png"]) == []
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    assert dr.figure_problems(tmp_path, ["broken.png"]) == []


def test_the_recorder_says_whether_a_panel_draws_anything_but_lines(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    script = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, axes = plt.subplots(1, 4)\n"
        "axes[0].set_title('empty'); axes[0].set_xlabel('x')\n"
        "axes[1].bar([1, 2, 3], [2, 3, 1]); axes[1].set_title('bars')\n"
        "axes[2].imshow([[0, 1], [1, 0]]); axes[2].set_title('image')\n"
        "axes[3].plot([1, 2, 3], [1, 2, 3], label='line'); axes[3].set_title('line')\n"
        "fig.savefig('fig.png')\n"
    )
    records = tmp_path / "records"
    env = {**{k: v for k, v in os.environ.items()}, "FI_FIGURE_RECORDS": str(records),
           "PYTHONPATH": os.pathsep.join(p for p in (str(write_boot(tmp_path / ".boot", "latex")), os.environ.get("PYTHONPATH", "")) if p)}
    out = subprocess.run([sys.executable, "-c", script], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    panels = json.loads((records / "fig.seed0.json").read_text(encoding="utf-8"))["axes"]
    assert [p["draws_other"] for p in panels] == [False, True, True, False]
    assert [(p.panel, p.kind) for p in dr.figure_problems(records, ["fig.png"])] == [("empty", "empty")]


def _draw(tmp_path: Path, script: str) -> Path:
    """Run ``script`` (matplotlib code) under the plot recorder; the records folder."""
    pytest.importorskip("matplotlib")
    records = tmp_path / "records"
    env = {**os.environ, "FI_FIGURE_RECORDS": str(records),
           "PYTHONPATH": os.pathsep.join(p for p in (str(write_boot(tmp_path / ".boot", "latex")), os.environ.get("PYTHONPATH", "")) if p)}
    out = subprocess.run([sys.executable, "-c", "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n" + script],
                         env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return records


THREE_FIGURES = (
    "m = [20, 200, 2000]\n"
    # one panel holds only a reference line (a stray axis), the others hold data
    "fig, axes = plt.subplots(1, 3)\n"
    "axes[0].plot(m, [0.6, 0.7, 0.8], label='a'); axes[0].set_title('with data')\n"
    "axes[1].axhline(0.05, linestyle='--', label='reference'); axes[1].set_title('only the reference'); axes[1].set_xlabel('m')\n"
    "axes[2].plot(m, [0.1, 0.2, 0.3], label='b'); axes[2].axhline(0.05, color='k'); axes[2].set_title('data and reference')\n"
    "fig.savefig('reference_only.png')\n"
    # a value of None at two settings: matplotlib drops the points
    "fig, ax = plt.subplots()\n"
    "ax.plot(m, [0.6, None, None], 'o', label='uncorrected'); ax.plot(m, [0.6, 0.9, 1.0], label='theory'); ax.set_title('Chance')\n"
    "fig.savefig('none_values.png')\n"
    # a series filtered before it was plotted: only the first setting is drawn
    "fig, ax = plt.subplots()\n"
    "kept = [(x, y) for x, y in zip(m, [0.6, None, None]) if y is not None]\n"
    "ax.plot([k[0] for k in kept], [k[1] for k in kept], 'o', label='uncorrected'); ax.plot(m, [0.6, 0.9, 1.0], label='theory')\n"
    "ax.set_title('Chance'); fig.savefig('dropped_before.png')\n"
    # a normal figure: every series at every setting, a data line on a dense axis, a reference line
    "import numpy as np\n"
    "fig, ax = plt.subplots()\n"
    "ax.plot(m, [0.1, 0.2, 0.3], 'o', label='measured'); ax.plot(np.linspace(20, 2000, 100), np.linspace(0.1, 0.3, 100), label='curve')\n"
    "ax.plot(m, [0.2, 0.3, 0.4], label='other'); ax.axhline(0.05, linestyle='--', label='reference'); ax.set_title('Normal')\n"
    "fig.savefig('normal.png')\n"
)


def test_a_figure_whose_every_line_has_no_value_at_any_x_is_empty(tmp_path: Path) -> None:
    """A script that reads a result under a wrong name draws lines of missing values only: the axes, the legend and the
    threshold are there, no point is. One such panel beside a panel with data can be a result with no value there."""
    none = {**_line([], []), "missing_x": [1.0, 2.0, 3.0]}
    ref = _line([0.0, 1.0], [1.5, 1.5], "hline")
    _record(tmp_path, "nothing", [{"title": "Left", "xlabel": "x", "lines": [none, none, ref]},
                                  {"title": "Right", "xlabel": "x", "lines": [none, ref]}])
    _record(tmp_path, "one_of_two", [{"title": "Left", "xlabel": "x", "lines": [none, ref]},
                                     {"title": "Right", "xlabel": "x", "lines": [_line([1.0, 2.0], [3.0, 4.0]), ref]}])
    _record(tmp_path, "other_marks", [{"title": "Map", "xlabel": "x", "lines": [none], "draws_other": True}])
    problems = dr.figure_problems(tmp_path, ["nothing.png", "one_of_two.png", "other_marks.png"])
    assert [(p.figure, p.panel, p.kind) for p in problems] == [
        ("nothing.png", "Left", "empty"), ("nothing.png", "Right", "empty")]


def test_a_panel_with_only_a_reference_line_is_empty_and_a_normal_figure_raises_nothing(tmp_path: Path) -> None:
    records = _draw(tmp_path, THREE_FIGURES)
    names = ["reference_only.png", "none_values.png", "dropped_before.png", "normal.png"]
    assert [(p.figure, p.panel, p.kind) for p in dr.figure_problems(records, names)] == [
        ("reference_only.png", "only the reference", "empty")]
    # a reference line beside data, or a twin axis that carries the data, is not an empty panel
    (tmp_path / "twin").mkdir()
    twin = _draw(tmp_path / "twin", "fig, ax = plt.subplots(); ax.axhline(1.0); ax.set_title('left'); ax.set_ylabel('r')\n"
                                    "ax2 = ax.twinx(); ax2.plot([1, 2, 3], [3, 2, 1]); fig.savefig('twin.png')\n")
    assert dr.figure_problems(twin, ["twin.png"]) == []


def test_a_constant_series_with_markers_a_twin_made_with_add_axes_and_a_legend_panel_are_not_empty(tmp_path: Path) -> None:
    # a measured series that happens to be constant, drawn dashed with markers, is data (each marker a setting)
    (tmp_path / "marked").mkdir()
    marked = _draw(tmp_path / "marked", "fig, ax = plt.subplots(); ax.plot([1, 2, 3], [0.0, 0.0, 0.0], 'o--', label='error')\n"
                                        "ax.set_title('Error'); fig.savefig('marked.png')\n")
    assert dr.figure_problems(marked, ["marked.png"]) == []
    # twin axes on axes made without a grid (add_axes) share the place
    (tmp_path / "boxes").mkdir()
    boxes = _draw(tmp_path / "boxes", "fig = plt.figure(); ax = fig.add_axes([0.1, 0.1, 0.8, 0.8]); ax.axhline(1.0)\n"
                                      "ax.set_title('left'); ax2 = ax.twinx(); ax2.plot([1, 2, 3], [3, 2, 1])\n"
                                      "fig.savefig('boxes.png')\n")
    assert dr.figure_problems(boxes, ["boxes.png"]) == []
    # a panel that only holds the legend the other panels share
    (tmp_path / "legend").mkdir()
    legend = _draw(tmp_path / "legend", "fig, (a, b) = plt.subplots(1, 2); h, = a.plot([1, 2, 3], [1, 2, 3], label='x')\n"
                                        "a.set_title('Data'); b.axis('off'); b.legend(handles=[h]); b.set_title('Legend')\n"
                                        "fig.savefig('legend.png')\n")
    assert dr.figure_problems(legend, ["legend.png"]) == []
    # the same reference line alone, with no data anywhere, is still empty
    (tmp_path / "alone").mkdir()
    alone = _draw(tmp_path / "alone", "fig, ax = plt.subplots(); ax.plot([1, 2, 3], [0.5, 0.5, 0.5], '--')\n"
                                      "ax.set_title('Only the line'); fig.savefig('alone.png')\n")
    assert [p.kind for p in dr.figure_problems(alone, ["alone.png"])] == ["empty"]


def test_a_series_that_misses_settings_the_figure_otherwise_shows_is_counted_from_the_plotted_data(tmp_path: Path) -> None:
    records = _draw(tmp_path, THREE_FIGURES)
    lines = json.loads((records / "none_values.seed0.json").read_text(encoding="utf-8"))["axes"][0]["lines"]
    assert [ln["missing_x"] for ln in lines] == [[200.0, 2000.0], []]
    got = {g.figure: g for g in dr.figure_gaps(records, ["reference_only.png", "none_values.png", "dropped_before.png", "normal.png"])}
    assert set(got) == {"none_values.png", "dropped_before.png"}, "the normal figure, with a dense curve and a reference, raises nothing"
    assert (got["none_values.png"].why, got["none_values.png"].absent) == ("no value", [200.0, 2000.0])
    assert (got["dropped_before.png"].why, got["dropped_before.png"].absent) == ("not plotted", [200.0, 2000.0])
    assert "the series \"uncorrected\" has no value at x = 200, 2000" in got["none_values.png"].says()
    note = dr.gap_note(list(got.values()))
    assert "as shown in Figure N" in note and "caption" in note and "uncorrected" in note


def _one_panel(tmp_path: Path, lines: list[dict[str, Any]]) -> Path:
    records = tmp_path / "records"
    records.mkdir(exist_ok=True)
    (records / "fig.seed0.json").write_text(json.dumps({"axes": [{"title": "T", "lines": lines}]}), encoding="utf-8")
    return records


def _ln(label: str, x: list[float], marker: str = "o", linestyle: str = "-", **extra: Any) -> dict[str, Any]:
    return {"kind": "data", "label": label, "x": x, "y": [float(i + 1) for i in range(len(x))], "marker": marker,
            "linestyle": linestyle, "missing_x": [], **extra}


STEPS = [0.05, 0.025, 0.0125, 0.00625, 0.003125, 0.0015625, 0.00078125]


def test_a_line_without_markers_has_no_gap_between_its_ends(tmp_path: Path) -> None:
    # a sloped dashed 2-point line over the 7 step sizes of a marker series: it passes through all of them
    records = _one_panel(tmp_path, [_ln("data", STEPS), _ln("slope 4", [0.00078125, 0.05], marker="None", linestyle="--")])
    assert dr.figure_gaps(records, ["fig.png"]) == []


def test_a_line_that_ends_before_the_other_series_or_a_marker_series_or_a_missing_x_still_gives_a_gap(tmp_path: Path) -> None:
    # the line's span ends before the last x of the marker series: the x outside it has no point
    short = _one_panel(tmp_path, [_ln("data", STEPS), _ln("fit", [0.003125, 0.05], marker="None")])
    (gap,) = dr.figure_gaps(short, ["fig.png"])
    assert (gap.series, gap.absent) == ("fit", [0.00078125, 0.0015625])
    # a series drawn with markers keeps the point-by-point comparison
    (tmp_path / "m").mkdir()
    marked = _one_panel(tmp_path / "m", [_ln("data", STEPS), _ln("some", [0.05, 0.0125, 0.00078125])])
    (gap,) = dr.figure_gaps(marked, ["fig.png"])
    assert (gap.series, gap.why, len(gap.absent)) == ("some", "not plotted", 4)
    # a recorded missing value is a gap whatever the drawing
    (tmp_path / "n").mkdir()
    none = _one_panel(tmp_path / "n", [_ln("line", STEPS, marker="None", missing_x=[0.0125])])
    (gap,) = dr.figure_gaps(none, ["fig.png"])
    assert (gap.why, gap.absent) == ("no value", [0.0125])


# ---- the words ------------------------------------------------------------------------------------------------------------


def test_the_request_names_each_thing_and_ends_with_the_instruction() -> None:
    q = dr.quantity_problems(_cells(gain=lambda r: 3 * r, level=2.5), REPORTED, set())
    f = [dr.FigureProblem("a.png", "Trend", "empty")]
    text = dr.directive(f, q)
    assert text.startswith("FI looked at what the run produced, and some of it shows nothing:")
    assert "`level` is 2.5" in text and "`a.png`, panel \"Trend\" draws no data" in text
    assert "estimated from the trials' data: compute it from this trial's data" in text
    assert text.rstrip().endswith("Change nothing else.")
    note = dr.writer_note(f, q)
    assert "`level`" in note and "`a.png`" in note and "in the discussion" in note and "left out" in note


# ---- panels that draw the same lines of FI's values -------------------------------------------------------------------------


def _fi(label: str, y: list[float], metric: str = "peak_yield", x: list[float] | None = None) -> dict[str, Any]:
    """A line fi_extremes.draw drew, as the plot recorder keeps it (its tag, label and points)."""
    return {"label": f"{metric} ({label})", "kind": "data", "x": x or [300.0, 350.0, 400.0], "y": y, "marker": "o",
            "linestyle": "-", "gid": f"fi_extreme:{metric}"}


PLAIN, TUNED = _fi("method=plain", [1.0, 1.5, 1.7]), _fi("method=tuned", [2.0, 2.5, 2.9])
BARS = [{"line": "peak_yield (method=plain)", "lo": [0.8, 1.4, 1.6], "hi": [1.2, 1.6, 1.8]},
        {"line": "peak_yield (method=tuned)", "lo": [1.9, 2.4, 2.8], "hi": [2.1, 2.6, 3.0]}]


def _panels(tmp_path: Path, stem: str, panels: list[dict[str, Any]]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    full = [{"title": "", "xlabel": "temperature", "xscale": "linear", "yscale": "linear", "lines": [],
             "data_limits": {"x": [290.0, 410.0], "y": [0.5, 7.0]}, "grid": [1, len(panels), 0, 1, i, i + 1], **p} for i, p in enumerate(panels)]
    (tmp_path / f"{stem}.seed0.json").write_text(json.dumps({"file": f"{stem}.png", "axes": full}), encoding="utf-8")
    return tmp_path


def test_panels_titled_for_different_settings_that_draw_the_same_lines_of_fis_values_are_caught(tmp_path: Path) -> None:
    """One panel per method, each drawing every method's line (fi_extremes.draw without where): each panel shows lines that
    are not its own, under a title that says they are."""
    ref = {"label": "_nolegend_", "kind": "hline", "x": [0.0, 1.0], "y": [1.0, 1.0]}
    records = _panels(tmp_path, "fig", [{"title": "plain", "lines": [PLAIN, TUNED, ref],
                                         "data_limits": {"x": [290.0, 410.0], "y": [0.5, 3.0]}},
                                        {"title": "tuned", "lines": [TUNED, PLAIN],
                                         "data_limits": {"x": [290.0, 410.0], "y": [0.9, 3.0]}}])
    got = dr.figure_problems(records, ["fig.png"])
    assert [(p.figure, p.kind) for p in got] == [("fig.png", "same_lines")]
    # a panel's own wider data stretches its x limits without hiding any of the shared lines: still the same lines
    wide = _panels(tmp_path / "wide", "wide", [
        {"title": "plain", "lines": [PLAIN, TUNED, _line([200.0, 300.0, 500.0], [1.0, 2.0, 3.0])],
         "data_limits": {"x": [190.0, 510.0], "y": [0.9, 3.1]}},
        {"title": "tuned", "lines": [PLAIN, TUNED], "data_limits": {"x": [295.0, 405.0], "y": [0.9, 3.0]}}])
    assert [p.kind for p in dr.figure_problems(wide, ["wide.png"])] == ["same_lines"]
    # the same limits on both panels leave the same point outside both: still the same view of the same lines
    both = {"x": [290.0, 410.0], "y": [0.9, 2.7]}
    clipped = _panels(tmp_path / "clipped", "clipped", [{"title": "plain", "lines": [PLAIN, TUNED], "data_limits": both},
                                                         {"title": "tuned", "lines": [PLAIN, TUNED], "data_limits": both}])
    assert [p.kind for p in dr.figure_problems(clipped, ["clipped.png"])] == ["same_lines"]
    # each panel's own data has error bars too, as many as a line of FI's has and around its points: not that line's bars
    own_bars = _panels(tmp_path / "own_bars", "own_bars", [
        {"title": "plain", "lines": [PLAIN, TUNED], "errorbars": [{"line": None, "lo": [0.9, 1.4, 1.6], "hi": [1.1, 1.6, 1.8]}, *BARS]},
        {"title": "tuned", "lines": [PLAIN, TUNED], "errorbars": [{"line": "runs", "lo": [1.9, 2.4, 2.8], "hi": [2.1, 2.6, 3.0]}, *BARS]}])
    assert [p.kind for p in dr.figure_problems(own_bars, ["own_bars.png"])] == ["same_lines"]
    said = got[0].says()
    assert '"plain"' in said and '"tuned"' in said and "the same 2 lines of FI's values of `peak_yield`" in said
    text = dr.directive(got, [])
    assert "where={" in text and text.rstrip().endswith("Change nothing else.")
    assert "shows nothing" not in text
    note = dr.writer_note(got, [])
    assert "left out" in note and "in the discussion" in note and "showed nothing" not in note and "same lines" in note
    assert "show nothing" not in dr.plain_note(got, [])
    # the note names the figure file as it is (a capital in it kept) and agrees with how many are left out
    upper = [dr.FigureProblem("Fig_A.png", "plain", "same_lines", "x")]
    assert "The figure `Fig_A.png` is left out" in dr.writer_note(upper, [])
    two = [*upper, dr.FigureProblem("Fig_B.png", "", "empty")]
    assert "The figures `Fig_A.png`, `Fig_B.png` are left out" in dr.writer_note(two, [])


def test_panels_with_their_own_lines_other_metrics_one_line_or_one_panel_are_not_caught(tmp_path: Path) -> None:
    """Each panel drawing its own lines (draw with where), panels of different metrics, a single line of FI's values
    (a where could not split it), one panel holding every line, another scale of the same lines, the same title, and a
    twin axis are not identical panels titled for different settings."""
    other = _fi("method=plain", [1.0, 1.5, 1.7], metric="loss")
    cases = {
        "own": [{"title": "plain", "lines": [PLAIN]}, {"title": "tuned", "lines": [TUNED]}],
        "metrics": [{"title": "yield", "lines": [PLAIN, TUNED]},
                    {"title": "loss", "lines": [other, _fi("method=tuned", [2.0, 2.5, 2.9], metric="loss")]}],
        "single": [{"title": "plain", "lines": [PLAIN]}, {"title": "with runs", "lines": [PLAIN, _line([1, 2, 3], [4, 5, 6])]}],
        "one_panel": [{"title": "all methods", "lines": [PLAIN, TUNED]}],
        "scale": [{"title": "linear", "lines": [PLAIN, TUNED]}, {"title": "log", "yscale": "log", "lines": [PLAIN, TUNED]}],
        "same_title": [{"title": "yield", "lines": [PLAIN, TUNED]}, {"title": "yield", "lines": [PLAIN, TUNED]}],
        "twin": [{"title": "left", "lines": [PLAIN, TUNED], "grid": [1, 1, 0, 1, 0, 1]},
                 {"title": "right", "lines": [PLAIN, TUNED], "grid": [1, 1, 0, 1, 0, 1]}],
        # a zoom on part of the x range of the overview (its x limits differ)
        "zoom": [{"title": "overview", "lines": [PLAIN, TUNED], "data_limits": {"x": [290.0, 410.0], "y": [0.9, 3.0]}},
                 {"title": "near 300", "lines": [PLAIN, TUNED], "data_limits": {"x": [295.0, 320.0], "y": [0.9, 3.0]}}],
        # a zoom along y that leaves points of the lines outside the panel
        "y_zoom": [{"title": "all", "lines": [PLAIN, TUNED], "data_limits": {"x": [290.0, 410.0], "y": [0.9, 3.0]}},
                   {"title": "low values", "lines": [PLAIN, TUNED], "data_limits": {"x": [290.0, 410.0], "y": [0.9, 1.8]}}],
        # a zoom that holds every point and leaves the end of an error bar outside
        "bar_zoom": [{"title": "all", "lines": [PLAIN, TUNED], "errorbars": BARS,
                      "data_limits": {"x": [290.0, 410.0], "y": [0.5, 3.5]}},
                     {"title": "near the points", "lines": [PLAIN, TUNED], "errorbars": BARS,
                      "data_limits": {"x": [290.0, 410.0], "y": [0.9, 3.0]}}],
        # a record whose bars are no list says nothing about them; the panels' limits still tell the two views apart
        "bars_no_list": [{"title": "all", "lines": [PLAIN, TUNED], "errorbars": 0},
                         {"title": "near 300", "lines": [PLAIN, TUNED], "errorbars": True,
                          "data_limits": {"x": [295.0, 320.0], "y": [0.9, 3.0]}}],
        # what the panels show of the lines was not recorded
        "no_limits": [{"title": "all", "lines": [PLAIN, TUNED], "data_limits": None},
                      {"title": "part", "lines": [PLAIN, TUNED], "data_limits": None}],
        "bad_limits": [{"title": "all", "lines": [PLAIN, TUNED], "data_limits": {"x": [290.0, 410.0]}},
                       {"title": "part", "lines": [PLAIN, TUNED], "data_limits": {"x": [290.0, 410.0], "y": [None, 3.0]}}],
        # where the panels sit was not recorded: not shown to be two places
        "no_place": [{"title": "plain", "lines": [PLAIN, TUNED], "grid": None},
                     {"title": "tuned", "lines": [PLAIN, TUNED], "grid": None}],
    }
    for stem, panels in cases.items():
        assert dr.figure_problems(_panels(tmp_path / stem, stem, panels), [f"{stem}.png"]) == [], stem


EXTREMES_FIGURE = (
    "import sys; sys.path.insert(0, 'code'); import fi_extremes\n"
    "fig, axes = plt.subplots(1, 2, sharey=True)\n"
    "for ax, method in zip(axes, ['plain', 'tuned']):\n"
    "    fi_extremes.draw(ax, 'peak_yield', x='temperature'@@WHERE@@)\n"
    "    ax.set_title(method); ax.set_xlabel('temperature')\n"
    "fig.savefig('per_method.png')\n"
)


def _extremes_quest(tmp_path: Path) -> None:
    """FI's file of a declared largest for a 3 x 2 grid (temperature x method) and its helper beside the code."""
    from core import extremes

    cells = [{"cell": {"temperature": t, "method": m}, "key": f"temperature={t},method={m}",
              "metrics": {"peak_yield": {"values": [1.0 + s + t / 1000, 1.4 + s + t / 1000], "trials": [0, 1]},
                          "peak_yield_error": {"values": [0.01, 0.01], "trials": [0, 1]}}}
             for m, s in (("plain", 0.0), ("tuned", 1.0)) for t in (300, 350, 400)]
    protocol = {"metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}],
                "grid": {"temperature": [300, 350, 400], "method": ["plain", "tuned"]}}
    (tmp_path / "raw").mkdir(parents=True)
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    assert extremes.provide({}, tmp_path, tmp_path / "raw" / "trials.json", protocol) == {"FI_EXTREMES": "raw/extremes.json"}


@pytest.mark.parametrize("where, caught", [("", True), (", where={'method': method}", False)])
def test_a_figure_drawn_with_fis_helper_is_read_from_its_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str,
                                                                caught: bool) -> None:
    """Through the real helper and the real plot recorder: one panel per method drawn without where is caught; with where
    each panel draws its own line and nothing is flagged."""
    _extremes_quest(tmp_path)
    monkeypatch.setenv("FI_EXTREMES", "raw/extremes.json")
    records = _draw(tmp_path, EXTREMES_FIGURE.replace("@@WHERE@@", where))
    got = dr.figure_problems(records, ["per_method.png"])
    assert [p.kind for p in got] == (["same_lines"] if caught else [])


# ---- through the engine ---------------------------------------------------------------------------------------------------


def _engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Engine:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    eng = Engine(Config(
        topic="a neutral topic", title="degenerate", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, oracle_check="off"),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60, split_analysis=True),
        knowledge=KnowledgeConfig(enabled=False), output=OutputConfig(output_dir=tmp_path / "outputs"),
    ))
    eng._trial_mode = True
    named = ["gain", "level", "capped"]   # the plan names these as estimated from the data (a flat one is questioned)
    eng._protocol_block = lambda state: {"metrics": [{"id": n} for n in named]}  # type: ignore[method-assign]
    root = eng.quest_root
    (root / "raw").mkdir(parents=True, exist_ok=True)
    record = {"cells": [{"cell": c["cell"], "metrics": {n: {"values": v} for n, v in c["metrics"].items()}}
                        for c in _cells(gain=lambda r: 3 * r, level=2.5)]}
    (root / "raw" / "trials.json").write_text(json.dumps(record), encoding="utf-8")
    (root / "figures").mkdir(exist_ok=True)
    (root / "figures" / "empty_one.png").write_bytes(b"png")
    (root / "figures" / "fine.png").write_bytes(b"png")
    _record(eng.fi_dir / "figure_records", "empty_one", [{"title": "First", "xlabel": "x"}])
    _record(eng.fi_dir / "figure_records", "fine", [{"title": "Line", "lines": [_line([1.0, 2.0, 3.0], [1.0, 4.0, 9.0])]}])
    return eng


def _run() -> ExecutionResult:
    return ExecutionResult(0, "RESULT_JSON: " + json.dumps({"gain": 3.0, "level": 2.5, "rows": [{"level": 2.5}]}), "", 1.0, False)


@pytest.mark.asyncio
async def test_empty_figures_and_constant_quantities_are_sent_back_to_the_simulation_then_left_out_and_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _engine(tmp_path, monkeypatch)
    state: dict[str, Any] = {"iteration": 0}
    for n in (1, 2):
        result, script = await eng._results_match_run(state, _run(), None, True)
        assert result.returncode == 1 and script == "simulate.py", "a quantity the simulation does not compute: the simulation"
        assert "FI looked at what the run produced" in result.stderr and "`level` is 2.5" in result.stderr
        assert result.stderr.rstrip().endswith("Change nothing else.")
    # (each send-back cleared the figures; the repaired run draws them again)
    (eng.quest_root / "figures" / "empty_one.png").write_bytes(b"png")
    (eng.quest_root / "figures" / "fine.png").write_bytes(b"png")
    result, script = await eng._results_match_run(state, _run(), None, True)
    assert result.returncode == 0
    record = json.loads((eng.quest_root / "needs" / "RESULT_CHECK.json").read_text(encoding="utf-8"))
    assert record["removed_quantities"] == ["level"] and record["removed_figures"] == ["empty_one.png"]
    assert not (eng.quest_root / "figures" / "empty_one.png").exists() and (eng.quest_root / "figures" / "fine.png").exists()
    assert not (eng.fi_dir / "figure_records" / "empty_one.json").exists() and (eng.fi_dir / "figure_records" / "fine.json").exists()
    assert eng._without_typed_results(json.loads(_run().stdout[len("RESULT_JSON: "):])) == {"gain": 3.0, "rows": [{}]}
    assert "`level`" in eng._run_checks_note() and "in the discussion" in eng._run_checks_note()


@pytest.mark.asyncio
async def test_a_figure_alone_goes_back_to_the_analysis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(tmp_path, monkeypatch)
    record = {"cells": [{"cell": c["cell"], "metrics": {n: {"values": v} for n, v in c["metrics"].items()}}
                        for c in _cells(gain=lambda r: 3 * r, level=lambda r: r * r)]}
    (eng.quest_root / "raw" / "trials.json").write_text(json.dumps(record), encoding="utf-8")
    result, script = await eng._results_match_run({"iteration": 0}, _run(), None, True)
    assert result.returncode == 1 and script == "experiment.py" and "draws no data" in result.stderr
    # once, the figures of the failed run are cleared like any failed run's
    assert not (eng.quest_root / "figures" / "fine.png").exists()


@pytest.mark.asyncio
async def test_a_run_that_saved_no_figure_though_the_plan_has_some_keeps_its_results_and_says_so_plainly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _engine(tmp_path, monkeypatch)
    for p in (eng.quest_root / "figures").iterdir():
        p.unlink()
    record = {"cells": [{"cell": c["cell"], "metrics": {n: {"values": v} for n, v in c["metrics"].items()}}
                        for c in _cells(gain=lambda r: 3 * r, level=lambda r: r * r)]}
    (eng.quest_root / "raw" / "trials.json").write_text(json.dumps(record), encoding="utf-8")
    state: dict[str, Any] = {"iteration": 0, "design": {"figures_planned": ["figures/power.png", "figures/fdr.png"]}}
    # Not sent back: a repair that gave up would throw the results away and stop the quest with nothing to write up.
    result, _ = await eng._results_match_run(state, _run(), None, True)
    assert result.returncode == 0
    note = eng._run_checks_note()
    assert "the paper has no figure" in note and "as shown in Figure N" in note and "no figure was drawn" in note
    # a plan without figures asks for none
    (eng.quest_root / "needs" / "RESULT_CHECK.json").unlink()
    result, _ = await eng._results_match_run({"iteration": 5, "design": {"figures_planned": []}}, _run(), None, True)
    assert result.returncode == 0 and not (eng.quest_root / "needs" / "RESULT_CHECK.json").exists()


@pytest.mark.asyncio
async def test_a_planned_figure_the_run_did_not_save_is_sent_back_and_then_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(tmp_path, monkeypatch)
    (eng.quest_root / "figures" / "empty_one.png").unlink()
    record = {"cells": [{"cell": c["cell"], "metrics": {n: {"values": v} for n, v in c["metrics"].items()}}
                        for c in _cells(gain=lambda r: 3 * r, level=lambda r: r * r)]}
    (eng.quest_root / "raw" / "trials.json").write_text(json.dumps(record), encoding="utf-8")
    plan = ["figures/fine.pdf (one panel)", "shares.png: a share against the rate", "Figure 3"]
    ran = _run()
    ran = ExecutionResult(0, "figure shares failed: ValueError('x')\n" + ran.stdout, "", 1.0, False)
    for n in (1, 2):
        (eng.quest_root / "figures" / "fine.png").write_bytes(b"png")
        result, script = await eng._results_match_run({"iteration": 0, "design": {"figures_planned": plan}}, ran, None, True)
        assert result.returncode == 1 and script == "experiment.py", n
        assert "`shares.png`" in result.stderr and "fine" not in result.stderr and "Figure 3" not in result.stderr
        assert "figure shares failed" in result.stdout
    (eng.quest_root / "figures" / "fine.png").write_bytes(b"png")
    result, _ = await eng._results_match_run({"iteration": 0, "design": {"figures_planned": plan}}, ran, None, True)
    assert result.returncode == 0 and (eng.quest_root / "figures" / "fine.png").exists()
    assert "this figure was not drawn" in eng._run_checks_note()
    # one the plan's model said cannot be drawn, the same name in other letters, a figure under another name: nothing to say
    drop = {"figure_declarations": {"shares.png": {"drop": True, "why": "no numbers for it"}}}
    seen = lambda design: [f.note for f in eng._undrawn_figure_findings({"design": design})]  # noqa: E731
    assert seen({"figures_planned": plan, "protocol": drop}) == [] and seen({"figures_planned": ["Fine.png"]}) == []
    assert seen({"figures_planned": plan, "protocol": {"figures": ["fine.png"]}}) == [] and len(seen({"figures_planned": plan})) == 1
    (eng.quest_root / "figures" / "share_of_all.png").write_bytes(b"png")
    assert seen({"figures_planned": plan}) == [] and len(seen({"figures_planned": [*plan, "third.png"]})) == 1
    (eng.quest_root / "figures" / "share_of_all.png").unlink()
    # every planned figure saved: nothing to say
    (eng.quest_root / "needs" / "RESULT_CHECK.json").unlink()
    (eng.quest_root / "figures" / "shares.png").write_bytes(b"png")
    result, _ = await eng._results_match_run({"iteration": 0, "design": {"figures_planned": plan}}, ran, None, True)
    assert result.returncode == 0 and not (eng.quest_root / "needs" / "RESULT_CHECK.json").exists()


@pytest.mark.asyncio
async def test_a_figure_that_stays_but_has_no_point_at_some_settings_is_not_dropped_and_the_writer_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _engine(tmp_path, monkeypatch)
    (eng.quest_root / "figures" / "empty_one.png").unlink()
    (eng.fi_dir / "figure_records" / "empty_one.json").unlink()
    (eng.fi_dir / "figure_records" / "empty_one.seed0.json").unlink()
    record = {"cells": [{"cell": c["cell"], "metrics": {n: {"values": v} for n, v in c["metrics"].items()}}
                        for c in _cells(gain=lambda r: 3 * r, level=lambda r: r * r)]}
    (eng.quest_root / "raw" / "trials.json").write_text(json.dumps(record), encoding="utf-8")
    gappy = [{"label": "uncorrected", "kind": "data", "x": [20.0], "y": [0.6]},
             {"label": "theory", "kind": "data", "x": [20.0, 200.0, 2000.0], "y": [0.6, 0.9, 1.0]}]
    _record(eng.fi_dir / "figure_records", "fine", [{"title": "Chance", "xlabel": "m", "lines": gappy}])
    result, _ = await eng._results_match_run({"iteration": 0}, _run(), None, True)
    assert result.returncode == 0, "nothing is sent back for a gap"
    assert (eng.quest_root / "figures" / "fine.png").exists()
    saved = json.loads((eng.quest_root / "needs" / "RESULT_CHECK.json").read_text(encoding="utf-8"))
    assert saved["removed_figures"] == [] and saved["removed_quantities"] == []
    note = eng._run_checks_note()
    assert "the series \"uncorrected\" has no point at x = 200, 2000" in note and "as shown in Figure N" in note


# ---- a constant that is expected -----------------------------------------------------------------------------------------


def test_the_directive_asks_for_the_quantity_to_be_computed_and_offers_no_mark() -> None:
    q = dr.quantity_problems(_cells(gain=lambda r: 3 * r, level=2.5), REPORTED, set())
    text = dr.directive([], q)
    assert "estimated from the trials' data: compute it from this trial's data as the plan defines it" in text
    assert "constant by design" not in text and "mark the line" not in text and "or do not return it" not in text


def test_what_the_plan_expects_to_stay_put_is_exempt_when_a_check_measures_that_one_name() -> None:
    protocol = {"oracles": [
        {"name": "c", "kind": "invariant", "measure": "total_drift", "expected": 0, "case": {"rate": 1}},
        {"name": "e", "kind": "invariant", "measure": "abs(total_out - total_in) / total_in", "expected": 0, "case": {"rate": 1}},
        {"name": "l", "kind": "special_case", "measure": "gain", "expected": 1, "case": {"rate": 1}}], "limits": {"ceiling": 5}}
    names = dr.expected_constants(protocol)
    assert names == {"total_drift", "ceiling"}, "an operand of an expression is the plan's own quantity, not a constant"
    assert _flags(_cells(gain=lambda r: 3 * r, total_drift=0.0), REPORTED | {"total_drift"}, names) == []
    assert "gain" in dr.plan_estimates(protocol), "a check with no grid case measures an estimate: unchanged"


FDR_PLAN = {"grid": {"m": [20, 200, 2000], "pi1": [0.0, 0.05, 0.2]}, "in_each_run": {"method": ["uncorrected", "bh"]},
            "metrics": [{"id": "fdr_bh", "kind": "mean"}],
            "oracles": [{"name": "bh_fdr_reference", "kind": "special_case", "measure": "fdr_bh", "expected": 0.04,
                         "case": {"m": 200, "pi1": 0.2}},
                        {"name": "bh_pvector", "kind": "special_case", "measure": "bh_fixed_rejections", "expected": 3,
                         "case": {"m": 4, "pi1": 0.0}}]}


def test_a_check_on_fixed_inputs_is_flat_by_construction_and_a_data_estimate_still_is_not() -> None:
    """The real fdr plan: ``bh_fixed_rejections`` (a special case at ``m = 4``, which the study does not run; fixed p-values,
    expected 3) is 3 at every setting; ``fdr_bh`` (a metric, checked at a setting the study runs) is an estimate."""
    plan = FDR_PLAN
    reported = {"fdr_bh", "bh_fixed_rejections"}
    exempt = dr.expected_constants(plan)
    assert exempt == {"bh_fixed_rejections"} and dr.plan_estimates(plan) == {"fdr_bh"}
    varying = _cells(fdr_bh=lambda r: 0.01 * r, bh_fixed_rejections=3)
    assert dr.split_flat(dr.quantity_problems(varying, reported, exempt), plan) == ([], [])
    assert [q.name for q in dr.quantity_problems(varying, reported, set())] == ["bh_fixed_rejections"]
    planted = _cells(fdr_bh=0.04, bh_fixed_rejections=3, pany_bh=lambda r: r)
    judged, kept = dr.split_flat(dr.quantity_problems(planted, reported | {"pany_bh"}, exempt), plan)
    assert [q.name for q in judged] == ["fdr_bh"] and kept == []


def test_a_check_s_measure_is_a_data_estimate_when_its_case_is_one_of_the_study_s_settings() -> None:
    on_grid = {"grid": {"nsr": [0.01, 0.02, 0.1], "n_pts": [5, 10]}, "in_each_run": {"method": ["a", "b"]},
               "oracles": [{"name": "r", "kind": "special_case", "measure": "ea_est", "case": {"nsr": 0.1 + 1e-12, "n_pts": 10}},
                           {"name": "s", "kind": "published_value", "measure": "other_est", "case": {"method": "A", "alpha": 0.05}}]}
    assert dr.plan_estimates(on_grid) == {"ea_est", "other_est"} and dr.expected_constants(on_grid) == set()
    off = {"grid": {"m": [20, 200]}, "oracles": [{"name": "r", "kind": "published_value", "measure": "x", "case": {"m": 4}}]}
    assert dr.expected_constants(off) == {"x"} and dr.plan_estimates(off) == set()
    listed = off | {"metrics": [{"id": "x"}]}
    assert dr.expected_constants(listed) == set(), "a quantity the plan lists as its own estimate is never exempt"
    for case in (None, {}, {"alpha": 0.05}):
        none = {"grid": {"m": [20, 200]}, "oracles": [{"name": "r", "kind": "special_case", "measure": "x", "case": case}]}
        assert dr.plan_estimates(none) == {"x"} and dr.expected_constants(none) == set(), case


def test_a_check_at_another_value_of_a_constant_of_the_plan_runs_on_its_own_inputs() -> None:
    """A printed value is checked at its source's temperature, in a study at one other temperature: the simulation returned the
    check's numbers (one per variant) at every setting, all the same, and the finished run was sent back for them."""
    plan = {"grid": {"rate": [1, 2, 3], "kind": ["wet", "dry"]}, "constants": {"temp": 300, "size": 4}, "metrics": [{"id": "gain"}],
            "oracles": [{"name": "p", "kind": "published_value", "measure": "printed_gain", "expected": 0.3,
                         "case": {"kind": "wet", "temp": 350, "steps": 200}}]}
    assert dr.expected_constants(plan) == {"printed_gain"} and dr.plan_estimates(plan) == {"gain"}
    cells = _cells(gain=lambda r: r, printed_gain=0.3, printed_gain_dry=0.4)
    names = {"gain", "printed_gain", "printed_gain_dry"}
    assert dr.split_flat(dr.quantity_problems(cells, names, dr.expected_constants(plan), plan), plan)[0] == []
    # planted: the study's own result stuck at one value is still sent back
    stuck = _cells(gain=0.3, printed_gain=0.3, other=lambda r: r)
    judged = dr.split_flat(dr.quantity_problems(stuck, names | {"other"}, dr.expected_constants(plan), plan), plan)[0]
    assert [q.name for q in judged] == ["gain"]
    for case in ({"temp": 300.0}, {"temp": 0}, {"kind": "wet", "steps": 200}):
        same = {**plan, "oracles": [{**plan["oracles"][0], "case": case}]}
        assert "printed_gain" in dr.plan_estimates(same), case


def test_a_planted_constant_on_a_noise_free_check_s_estimate_is_still_sent_back() -> None:
    """The r5k plan: ``ea_est`` is checked at ``nsr = 0`` (the study's noise-free end, beside 0.01 to 0.2): a data estimate."""
    plan = {"grid": {"nsr": [0.01, 0.05, 0.2], "n_pts": [5, 10]}, "metrics": [{"id": "ea_cov"}],
            "oracles": [{"name": "n", "kind": "special_case", "measure": "ea_est", "expected": 50000, "case": {"nsr": 0, "n_pts": 10}}]}
    assert dr.expected_constants(plan) == set() and "ea_est" in dr.plan_estimates(plan)
    planted = _cells(ea_est=50000.0, ea_cov=lambda r: r)
    judged, _kept = dr.split_flat(dr.quantity_problems(planted, {"ea_est", "ea_cov"}, dr.expected_constants(plan)), plan)
    assert [q.name for q in judged] == ["ea_est"]
    fixed = plan | {"grid": {"nsr": [0.01, 0.05, 0.2], "n_pts": [5, 10]}, "oracles": [
        {"name": "n", "kind": "special_case", "measure": "ea_est", "case": {"nsr": 0.5, "n_pts": 10}}]}
    assert dr.expected_constants(fixed) == {"ea_est"}, "a non-zero value the axis does not run is a fixed input"


def test_the_quantities_the_plan_says_are_estimated_from_the_data_are_read_from_fields_it_already_has() -> None:
    names = dr.plan_estimates(KINETICS_PLAN | {"metrics": KINETICS_PLAN["metrics"] + [{"id": "theory_corr_ref", "kind": "mean"}]})
    assert names == {"Ea_hat", "Ea_se", "Ea_lo", "Ea_hi", "coverage_Ea", "theory_corr_ref"}
    assert "Ea_polyfit" not in names, "an operand of a check's expression is not named by the plan as an estimate"
    assert dr.plan_estimates(None) == set() and dr.plan_estimates({}) == set()
    flat = dr.quantity_problems(_cells(Ea_hat=lambda r: r, Ea_hat_known=0.5, theory_corr=0.99, coverage_Ea=0.95),
                                {"Ea_hat", "Ea_hat_known", "theory_corr", "coverage_Ea"}, set())
    judged, kept = dr.split_flat(flat, KINETICS_PLAN)
    assert [q.name for q in judged] == ["coverage_Ea"] and sorted(q.name for q in kept) == ["Ea_hat_known", "theory_corr"]
    assert "`theory_corr` was identical (0.99) at all 8 settings" in dr.kept_note(kept) and "Say plainly, beside those results" in dr.kept_note(kept)


# ---- only what the plan says is estimated from the data is questioned -------------------------------------------------------

#: A kinetics-shaped plan: the estimate and its coverage are named, the theory value is not.
KINETICS_PLAN = {
    "metrics": [{"id": "Ea_hat", "known_value": {"estimate": "Ea_hat", "standard_error": "Ea_se", "interval": ["Ea_lo", "Ea_hi"]}},
                {"id": "coverage_Ea"}],
    "precision": {"metric": "coverage_Ea"},
    "oracles": [
        {"name": "coverage_Ea_benign", "kind": "special_case", "measure": "coverage_Ea", "expected": 0.95},
        {"name": "polyfit_agrees", "kind": "second_implementation", "measure": "abs(Ea_hat - Ea_polyfit)", "expected": 0}],
}


def _kinetics_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **flat: float) -> Engine:
    """An engine whose last run varied ``Ea_hat`` and ``Ea_bias`` with the setting and held every quantity in ``flat`` at one number."""
    eng = _engine(tmp_path, monkeypatch)
    eng._protocol_block = lambda state: KINETICS_PLAN  # type: ignore[method-assign]
    (eng.quest_root / "figures" / "empty_one.png").unlink()
    cells = _cells(Ea_hat=lambda r: 50.0 + r, Ea_bias=lambda r: 0.1 * r, **flat)
    (eng.quest_root / "raw" / "trials.json").write_text(json.dumps({"cells": [
        {"cell": c["cell"], "metrics": {n: {"values": v} for n, v in c["metrics"].items()}} for c in cells]}), encoding="utf-8")
    return eng


def _kinetics_run(*names: str) -> ExecutionResult:
    return ExecutionResult(0, "RESULT_JSON: " + json.dumps({"Ea_hat": 51.0, "Ea_bias": 0.1, **{n: 0.9 for n in names}}), "", 1.0, False)


@pytest.mark.asyncio
async def test_a_flat_quantity_the_plan_does_not_name_is_kept_and_stated_never_sent_back_or_stripped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live s4 case: the theory correlation depends on the fixed design only, so it is the same at every setting."""
    eng = _kinetics_engine(tmp_path, monkeypatch, theory_corr=0.999074)
    result, _ = await eng._results_match_run({"iteration": 0}, _kinetics_run("theory_corr"), None, True)
    assert result.returncode == 0, "nothing is sent back for a number the plan does not say is estimated"
    assert eng._left_out_quantities() == set() and "theory_corr" in result.stdout
    assert eng._without_typed_results({"Ea_hat": 51.0, "theory_corr": 0.999074}) == {"Ea_hat": 51.0, "theory_corr": 0.999074}
    note = eng._run_checks_note()
    assert "`theory_corr`" in note and "identical (0.999074) at all 8 settings" in note and "Say plainly, beside those results" in note


@pytest.mark.asyncio
async def test_a_flat_estimate_the_plan_names_is_still_sent_back_then_left_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _kinetics_engine(tmp_path, monkeypatch, coverage_Ea=0.95)
    for _ in (1, 2):
        result, script = await eng._results_match_run({"iteration": 0}, _kinetics_run("coverage_Ea"), None, True)
        assert result.returncode == 1 and script == "simulate.py" and "`coverage_Ea` is 0.95" in result.stderr
    result, _ = await eng._results_match_run({"iteration": 0}, _kinetics_run("coverage_Ea"), None, True)
    assert result.returncode == 0 and eng._left_out_quantities() == {"coverage_Ea"}


@pytest.mark.asyncio
async def test_a_check_measuring_an_expression_does_not_hide_the_plans_own_estimate_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A planted ``fdr_bh = 0.05`` (the nominal level typed in) passed because ``abs(fdr_bh - 0.05)`` is a check's measure."""
    plan = {"metrics": [{"id": "fdr_bh"}],
            "oracles": [{"name": "fdr_at_level", "kind": "invariant", "measure": "abs(fdr_bh - 0.05)", "expected": 0},
                        {"name": "second_bh", "kind": "second_implementation", "measure": "bh_scipy_disagree", "expected": 0}]}
    assert "fdr_bh" not in dr.expected_constants(plan) and "bh_scipy_disagree" in dr.expected_constants(plan)
    eng = _kinetics_engine(tmp_path, monkeypatch, fdr_bh=0.05, bh_scipy_disagree=0.0)
    eng._protocol_block = lambda state: plan  # type: ignore[method-assign]
    result, script = await eng._results_match_run({"iteration": 0}, _kinetics_run("fdr_bh", "bh_scipy_disagree"), None, True)
    assert result.returncode == 1 and "`fdr_bh` is 0.05" in result.stderr and "bh_scipy_disagree" not in result.stderr


@pytest.mark.asyncio
@pytest.mark.asyncio
@pytest.mark.asyncio
@pytest.mark.asyncio
@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_dropping_a_figure_removes_exactly_that_file_and_keeps_its_sibling_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _engine(tmp_path, monkeypatch)
    folder = eng.quest_root / "figures"
    (folder / "empty_one.svg").write_bytes(b"svg")
    (folder / "empty_one_other.png").write_bytes(b"png")
    eng._drop_figures(["empty_one.png"])
    assert not (folder / "empty_one.png").exists()
    assert (folder / "empty_one.svg").exists() and (folder / "empty_one_other.png").exists() and (folder / "fine.png").exists()
    assert (eng.fi_dir / "figure_records" / "empty_one.json").exists(), "the record stays while another format needs it"
    eng._drop_figures(["empty_one.svg"])
    assert not (eng.fi_dir / "figure_records" / "empty_one.json").exists() and (folder / "empty_one_other.png").exists()


def test_a_dropped_figure_is_marked_dropped_with_its_reason_in_the_run_record_and_a_drawn_one_stays_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _engine(tmp_path, monkeypatch)
    folder = eng.quest_root / "figures"
    (folder / "empty_two.png").write_bytes(b"png")
    (folder / "fine_two.png").write_bytes(b"png")
    record_path = eng.quest_root / "data" / "results" / "derived.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps({"schema": 1, "derived": {}, "figures_said": "2 of 2 figure(s) drawn.", "figures": [
        {"id": "empty_two", "file": "empty_two.png", "status": "ok", "why": "", "said": "Figure `empty_two` was drawn (empty_two.png)."},
        {"id": "fine_two", "file": "fine_two.png", "status": "ok", "why": "", "said": "Figure `fine_two` was drawn (fine_two.png)."},
    ]}), encoding="utf-8")
    eng._drop_figures(["empty_two.png"], {"empty_two.png": "the panel draws no data"})
    record = json.loads(record_path.read_text(encoding="utf-8"))
    entries = {e["id"]: e for e in record["figures"]}
    assert entries["empty_two"]["status"] == "dropped" and entries["empty_two"]["why"] == "the panel draws no data"
    assert "left out" in entries["empty_two"]["said"]
    assert entries["fine_two"]["status"] == "ok" and not (folder / "empty_two.png").exists()
    # figures_said is the run's own builder over the updated entries: one drawn, one dropped (counted as not drawn).
    from core import analysis_figures

    assert record["figures_said"] == analysis_figures.said(record["figures"])
    assert record["figures_said"].startswith("1 of 2 figure(s) drawn.") and "left out" in record["figures_said"]


@pytest.mark.asyncio
async def test_a_repair_that_gives_up_on_a_sent_back_run_keeps_its_results_and_leaves_out_what_is_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _engine(tmp_path, monkeypatch)
    state: dict[str, Any] = {"iteration": 0}
    result, _ = await eng._results_match_run(state, _run(), None, True)
    assert result.returncode == 1, "the run is sent back first"
    give_up = json.dumps({"code": "", "deps": [], "patch_summary": "", "give_up_reason": "cannot see what to change"})

    eng._client = type("Stub", (), {"chat": AsyncMock(return_value=give_up)})()
    eng.quest_root.mkdir(parents=True, exist_ok=True)
    reflect_state = {
        "iteration": 0, "exec_result": {"returncode": 1, "stdout_tail": "", "stderr_tail": result.stderr,
                        "result_check_sent_back": True},
        "result_json": None, "code": "print(1)", "design": {},
    }
    patch = await eng._node_execute_reflect(reflect_state)
    assert not patch.get("exec_give_up_reason"), "the results are not given up with the repair"
    assert patch["exec_patch_pending"] is True
    assert eng._route_after_execute_reflect({**reflect_state, **patch}) == "retry"
    # the same code runs once more: its results stand, what is still wrong is left out and said
    (eng.quest_root / "figures" / "empty_one.png").write_bytes(b"png")
    (eng.quest_root / "figures" / "fine.png").write_bytes(b"png")
    result, _ = await eng._results_match_run(state, _run(), None, True)
    assert result.returncode == 0
    record = json.loads((eng.quest_root / "needs" / "RESULT_CHECK.json").read_text(encoding="utf-8"))
    assert record["removed_quantities"] == ["level"] and record["removed_figures"] == ["empty_one.png"]


@pytest.mark.asyncio
async def test_a_repair_that_gives_up_on_a_crash_still_gives_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(tmp_path, monkeypatch)

    reply = json.dumps({"code": "", "deps": [], "patch_summary": "", "give_up_reason": "needs a device this machine lacks"})
    eng._client = type("Stub", (), {"chat": AsyncMock(return_value=reply)})()
    patch = await eng._node_execute_reflect({
        "iteration": 0, "exec_result": {"returncode": 1, "stdout_tail": "", "stderr_tail": "Traceback: boom"},
        "result_json": None, "code": "print(1)", "design": {},
    })
    assert patch["exec_give_up_reason"].startswith("needs a device")
    assert not patch.get("exec_patch_pending")


def test_a_declared_reference_value_is_the_same_everywhere_by_design_and_a_declared_result_is_still_caught() -> None:
    """A derived value with the role ``reference`` and a constant formula is not a result that shows nothing, and neither is a
    declared result that FI's record shows to be the value of the plan's formula for it; a declared result that stays put
    while another changes still is, also one the plan only compares with a formula."""
    plan = {"metrics": [{"id": "gain", "role": "result"}, {"id": "level", "role": "result"},
                        {"id": "bound_ref", "reference": {"formula": "7"}}],
            "derived": [{"id": "ratio_ref", "inputs": [], "role": "reference", "formula": "10"},
                        {"id": "mean_gain", "inputs": ["gain"], "role": "result"}],
            "oracles": [{"name": "r", "kind": "special_case", "measure": "ratio_ref", "expected": 10, "case": {"rate": 1}}]}
    names = dr.expected_constants(plan)
    assert "ratio_ref" in names and not ({"gain", "level", "mean_gain", "bound_ref"} & names)
    reported = REPORTED | {"ratio_ref", "bound_ref"}
    cells = _cells(gain=lambda r: 3 * r, ratio_ref=10.0, bound_ref=7.0, level=2.5)
    assert [q.name for q in dr.quantity_problems(cells, reported, names, plan)] == ["level"], "only the declared result is flagged"
    off = _cells(gain=lambda r: 3 * r, ratio_ref=10.0, bound_ref=6.0, level=2.5)
    assert {q.name for q in dr.quantity_problems(off, reported, names, plan)} == {"bound_ref", "level"}, "6 is not the formula's 7"
    assert ("ratio_ref", "constant") in _flags(cells, reported), "without the declared role it is flagged (the old behaviour)"


# ---- a constant the plan's own record accounts for -------------------------------------------------------------------------

def _search_cells(**metrics: Any) -> list[dict[str, Any]]:
    """Eight settings with no grid declared: two settings vary in the data, one stays fixed."""
    return [{"cell": {"rate": r, "mode": "ab"[i % 2], "fixed": 5}, "metrics": {n: [fn(r) if callable(fn) else fn] for n, fn in metrics.items()}}
            for i, r in enumerate(RATES)]


SEARCH_PLAN = {"metrics": [{"id": "gain", "depends_on": ["rate"]}, {"id": "at_origin", "depends_on": ["rate", "mode"]},
                           {"id": "from_fixed", "depends_on": ["fixed"]}, {"id": "undeclared"}],
               "oracles": [{"name": "origin_is_one", "kind": "special_case", "measure": "at_origin", "expected": 1,
                            "tolerance": 1e-9, "case": {"rate": 1.0, "mode": "a"}}]}


def _after_record(cells: list[dict[str, Any]], plan: dict[str, Any], reported: set[str]) -> list[tuple[str, str]]:
    found = dr.quantity_problems(cells, reported, dr.expected_constants(plan), plan)
    return [(q.name, q.kind) for q in dr.split_flat(found, plan)[0]]


def test_a_constant_equal_to_the_known_answer_of_its_check_is_that_answer() -> None:
    cells = _search_cells(gain=lambda r: 3 * r, at_origin=1.0)
    names = REPORTED | {"at_origin"}
    assert _flags(cells, names) == [("at_origin", "constant")], "judged without the plan: the old behaviour"
    assert _after_record(cells, SEARCH_PLAN, names) == []


def test_a_known_answer_measure_constant_at_another_value_is_still_flagged() -> None:
    cells = _search_cells(gain=lambda r: 3 * r, at_origin=1.0001)
    assert _after_record(cells, SEARCH_PLAN, REPORTED | {"at_origin"}) == [("at_origin", "constant")]
    off_in_one = _search_cells(gain=lambda r: 3 * r, at_origin=lambda r: 1.0 if r < 8 else 1.5)
    assert "at_origin" not in dr.expected_by_record(off_in_one, SEARCH_PLAN)


def test_in_a_search_with_no_grid_a_constant_that_depends_on_a_setting_that_varies_is_still_flagged() -> None:
    plan = {**SEARCH_PLAN, "oracles": []}
    cells = _search_cells(gain=lambda r: 3 * r, at_origin=2.0)
    assert _after_record(cells, plan, REPORTED | {"at_origin"}) == [("at_origin", "constant")]


def test_a_constant_that_depends_only_on_settings_that_never_vary_is_not_flagged() -> None:
    plan = {**SEARCH_PLAN, "oracles": []}
    cells = _search_cells(gain=lambda r: 3 * r, from_fixed=2.0, undeclared=2.0)
    names = REPORTED | {"from_fixed", "undeclared"}
    assert _after_record(cells, plan, names) == [("undeclared", "constant")], "no depends_on: judged as before"


def _with_values(grid: list[dict[str, Any]], **per_value: Any) -> list[dict[str, Any]]:
    """The grid's records and, for each, two records of values compared inside the run (``level``) holding ``per_value``."""
    out = list(grid)
    for c in grid:
        for k in (1, 2):
            out.append({"cell": dict(c["cell"]), "level": {"K": k},
                        "metrics": {n: [fn(c["cell"]["rate"]) * k if callable(fn) else fn] for n, fn in per_value.items()}})
    return out


def test_a_known_answer_measure_returned_only_by_the_grids_settings_is_judged_where_it_is_returned() -> None:
    """A real study's check number came back from its grid settings only, constant at the check's answer; the records of
    each compared value had none of it, and the study was sent back as if it showed nothing."""
    cells = _with_values(_search_cells(gain=lambda r: 3 * r, at_origin=1.0), loss=lambda r: r + 1)
    assert "at_origin" in dr.expected_by_record(cells, SEARCH_PLAN)
    assert _after_record(cells, SEARCH_PLAN, REPORTED | {"at_origin"}) == []
    off = _with_values(_search_cells(gain=lambda r: 3 * r, at_origin=1.5), loss=lambda r: r + 1)
    assert _after_record(off, SEARCH_PLAN, REPORTED | {"at_origin"}) == [("at_origin", "constant")], "known positive"


IMPL_PLAN = {"metrics": [{"id": "gain", "depends_on": ["rate"]}, {"id": "impl_diff", "depends_on": []}],
             "oracles": [{"name": "loop vs vectorised", "kind": "second_implementation", "measure": "impl_diff",
                          "expected": 0, "tolerance": 0}]}


def test_variants_of_a_difference_the_plan_expects_to_stay_zero_are_kept_not_sent_back() -> None:
    """A real study's code reported two variants of its second-implementation difference (0 everywhere); the exact name was
    exempt, the variants were matched to it and sent back."""
    cells = _search_cells(gain=lambda r: 3 * r, impl_diff_n=0.0, impl_diff_fdp=0.0)
    judged, kept = dr.split_flat(dr.quantity_problems(cells, REPORTED | {"impl_diff_n", "impl_diff_fdp"},
                                                      dr.expected_constants(IMPL_PLAN), IMPL_PLAN), IMPL_PLAN)
    assert judged == [] and sorted(q.name for q in kept) == ["impl_diff_fdp", "impl_diff_n"]
    flat_estimate = _search_cells(gain=2.0, loss=lambda r: r + 1)
    assert [q.name for q in dr.split_flat(dr.quantity_problems(flat_estimate, REPORTED, dr.expected_constants(IMPL_PLAN),
                                                                IMPL_PLAN), IMPL_PLAN)[0]] == ["gain"], "known positive"


def test_a_known_answer_measure_missing_from_some_records_of_a_group_is_not_exempt() -> None:
    grid = _search_cells(gain=lambda r: 3 * r)
    for c in grid[:5]:
        c["metrics"]["at_origin"] = [1.0]
    assert "at_origin" not in dr.expected_by_record(grid, SEARCH_PLAN)


def test_a_variant_of_a_name_the_plan_says_depends_on_a_setting_is_still_sent_back() -> None:
    """A plan that gives one name both to a result depending on a setting and to a check's measure: the result's variants
    are still the plan's estimate."""
    plan = {"metrics": [{"id": "score", "depends_on": ["rate"]}],
            "oracles": [{"name": "two versions agree", "kind": "second_implementation", "measure": "score",
                         "expected": 0, "tolerance": 0}]}
    cells = _search_cells(gain=lambda r: 3 * r, score_n=2.0)
    judged, _kept = dr.split_flat(dr.quantity_problems(cells, REPORTED | {"score_n"}, dr.expected_constants(plan), plan), plan)
    assert [q.name for q in judged] == ["score_n"]


def test_a_group_missing_a_checks_number_does_not_take_the_exemption_from_a_whole_group() -> None:
    grid = _search_cells(gain=lambda r: 3 * r, at_origin=1.0)
    cells = _with_values(grid, loss=lambda r: r + 1)
    next(c for c in cells if c.get("level"))["metrics"]["at_origin"] = [1.0]
    assert _after_record(cells, SEARCH_PLAN, REPORTED | {"at_origin"}) == []


def test_a_setting_varied_only_in_another_group_still_makes_a_result_depending_on_it_judged() -> None:
    """The settings that vary are read over all the run's records: the records of each compared value hold one value of
    the setting a result depends on, and that result, flat there, is still judged."""
    plan = {"metrics": [{"id": "score", "depends_on": ["rate"]}]}
    grid = [{"cell": {"rate": r}, "metrics": {"gain": [float(r)]}} for r in (1, 2, 3)]
    per_value = [{"cell": {"rate": 1}, "level": {"method": m}, "metrics": {"score": [2.0], "loss": [float(i)]}}
                 for i, m in enumerate(("a", "b", "c"), 1)]
    found = dr.quantity_problems(grid + per_value, {"score", "loss", "gain"}, set(), plan)
    assert [(q.name, q.kind) for q in found] == [("score", "constant")]


def test_something_that_never_happens_is_a_result_and_not_a_quantity_that_shows_nothing() -> None:
    """A share of runs of 0 at every setting (the plant never died) was called broken: the simulation was sent back, and
    the finding was left out of the paper. A mean at 0, a mean stuck at the top of a scale from 0 to 1, a share stuck
    between 0 and 1 and a metric of its own that is only named like the share are still questioned."""
    plan = {"grid": {"rate": [1, 2, 3]}, "metrics": [
        {"id": "died", "kind": "proportion"}, {"id": "flowered", "kind": "proportion"},
        {"id": "died_day", "kind": "mean"}, {"id": "vigour", "kind": "mean", "range": {"min": 0, "max": 1}},
        {"id": "height", "kind": "mean"}, {"id": "wilted", "kind": "proportion"}, {"id": "drift", "kind": "mean"}]}
    names = {"died", "died_hi", "died_lo", "flowered", "height", "wilted", "drift", "died_day", "vigour"}
    cells = _cells(died=0.0, died_hi=0.02, died_lo=0.0, died_day=0.0, vigour=1.0, flowered=1.0, height=lambda r: 3 * r, wilted=0.25, drift=0.0)
    judged, kept = dr.split_flat(dr.quantity_problems(cells, names, set(), plan), plan)
    assert sorted(q.name for q in judged) == ["died_day", "drift", "vigour", "wilted"]
    assert sorted(q.name for q in kept) == ["died", "flowered"]
    end_only = [q for q in dr.quantity_problems(cells, names, set(), plan) if q.name == "died_lo"]  # the share itself varies
    judged, ends = dr.split_flat(end_only, plan)
    assert not judged and [q.kind for q in ends] == ["constant"] and "happened" not in dr.kept_note(ends)
    note = dr.kept_note(kept)
    assert "`died` was 0 at all 8 settings: what it counts happened in no run" in note
    assert "`flowered` was 1 at all 8 settings: what it counts happened in every run" in note
    assert "with the number of runs it rests on" in note and "The plan does not say" not in note


# ---- a result the plan keeps only to check the study --------------------------------------------------------------------


def _checked_plan(**more: Any) -> dict[str, Any]:
    return {"metrics": [{"id": "gain", "kind": "mean", "role": "result"},
                        {"id": "level", "kind": "mean", "role": "diagnostic"}], **more}


@pytest.mark.asyncio
async def test_a_constant_result_kept_only_for_checking_does_not_send_the_run_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    eng = _engine(tmp_path, monkeypatch)
    for name in ("empty_one.png", "fine.png"):
        _record(eng.fi_dir / "figure_records", Path(name).stem, [{"title": "Line", "lines": [_line([1.0, 2.0, 3.0], [1.0, 4.0, 9.0])]}])
    eng._protocol_block = lambda state: _checked_plan()  # type: ignore[method-assign]
    result, script = await eng._results_match_run({"iteration": 0}, _run(), None, True)
    assert result.returncode == 0 and script is None
    note = eng._run_checks_note()  # said, and not to be used as evidence
    assert "`level` was identical (2.5) at all" in note and "Do not give it as evidence that the results are right" in note
    assert eng._result_check_keys() == set(), "nothing is taken out"
    # the same result reported by the plan is sent back, as before
    plan = _checked_plan()
    plan["metrics"][1]["role"] = "result"
    eng._protocol_block = lambda state: plan  # type: ignore[method-assign]
    result, script = await eng._results_match_run({"iteration": 0}, _run(), None, True)
    assert result.returncode == 1 and script == "simulate.py"


def test_a_constant_check_still_counts_when_a_reported_number_would_be_wrong() -> None:
    level, gain = dr.QuantityProblem("level", "constant", 2.5, 4), dr.QuantityProblem("gain", "constant", 1.5, 4)
    # a reported result is flat too: the simulation ignores its settings, and both are judged
    assert dr.split_flat([level, gain], _checked_plan())[0] == [level, gain]
    # a reported number is worked out from the check
    used = _checked_plan(derived=[{"id": "ratio", "inputs": ["gain", "level"], "role": "result"}])
    assert dr.split_flat([level], used)[0] == [level]
    # the plan gives it no role and says it depends on a setting: FI only infers that it is a check
    plan = {"metrics": [{"id": "gain", "role": "result"}, {"id": "level", "depends_on": ["rate"]}],
            "oracles": [{"name": "two versions", "kind": "second_implementation", "measure": "level", "expected": 0, "tolerance": 0}]}
    assert dr.split_flat([level], plan)[0] == [level]
    # the plan calls it a check and reports it all the same: in a table, as an answer to the topic, or as what the size is set for
    for reports in ({"tables": [{"shows": ["gain", "level"], "rows": ["load"]}]},
                    {"dependent_map": {"the level": {"answer": "result", "by": ["level"]}}},
                    {"precision": {"metric": "level", "half_width": 0.1}}):
        assert dr.split_flat([level], _checked_plan(**reports))[0] == [level], reports
    unreported = _checked_plan(derived=[{"id": "ratio", "inputs": ["gain", "level"], "role": "diagnostic"}])
    judged, kept = dr.split_flat([level], unreported)
    assert judged == [] and [q.kind for q in kept] == ["checking"]
