"""What each experiment figure draws reaches the writer (``core/engine.py`` figure records, recorded by
``core/plot_style.py``); the captions themselves are FI's (``tests/test_fi_places_figures.py``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.engine import _figure_list_for_prompt, _read_figure_records

# The validation quest's figure 3, as the bootstrap records it.
DRIFT = {
    "file": "long_term_energy_drift.png",
    "axes": [{
        "title": "Long-term Energy Drift (h=0.01)", "xlabel": "Time (s)", "ylabel": "Energy Difference ΔE (J)",
        "yscale": "linear", "ylim": [-0.022, 0.462],
        "series": [
            {"label": "forward_euler", "min": 0.0, "max": 0.44, "shows": "yes"},
            {"label": "rk4", "min": -1.1e-08, "max": 1.2e-08, "shows": "flat"},
            {"label": "velocity_verlet", "min": 0.0, "max": 3.9e-05, "shows": "flat"},
        ],
    }],
}
PAPER = (
    "# P\n\n## Results\n\n"
    "![**Figure 1.** Error of Forward Euler and RK4.](figures/error.png)\n\n"
    "![**Figure 3.** Long-term energy drift rates for RK4 and Velocity-Verlet.](figures/long_term_energy_drift.png)\n"
)


def test_records_are_read_by_figure_file_name(tmp_path: Path) -> None:
    (tmp_path / "long_term_energy_drift.json").write_text(json.dumps(DRIFT), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    records = _read_figure_records(tmp_path, ["long_term_energy_drift.png", "broken.png", "missing.png"])
    assert list(records) == ["long_term_energy_drift.png"]


def test_the_writer_sees_what_each_figure_draws() -> None:
    listing = _figure_list_for_prompt({
        "figures": ["error.png", "long_term_energy_drift.png"],
        "figure_records": {"long_term_energy_drift.png": DRIFT},
    })
    lines = listing.splitlines()
    assert lines[0] == "- Figure 1: figures/error.png"
    assert lines[1].startswith('- Figure 2: figures/long_term_energy_drift.png — "Long-term Energy Drift (h=0.01)", '
                               'y axis "Energy Difference ΔE (J)" (linear, -0.022 to 0.462), series: ')
    assert "forward_euler 0 to 0.44;" in lines[1]
    assert "rk4 -1.1e-08 to 1.2e-08, FLAT on this axis" in lines[1]
    assert "velocity_verlet 0 to 3.9e-05, FLAT on this axis" in lines[1]
    assert "does not describe how such a series changes" in lines[2]
    # No record, no note.
    assert _figure_list_for_prompt({"figures": ["a.png"]}) == "- Figure 1: figures/a.png"


# --- a figure that draws unlabelled dashed lines: they are in its record, and the writer is told -------------------

def _line(label, style, marker, ys, kind="data"):
    return {"label": label, "kind": kind, "x": [0.005, 0.01, 0.02, 0.05, 0.1][:len(ys)], "y": ys, "linestyle": style,
            "marker": marker}


SPREAD = {
    "file": "spread.png",
    "axes": [
        {"title": "Spread of $E_a$ vs noise", "ylabel": "Relative SD", "yscale": "log", "ylim": [0.001, 0.15],
         "series": [{"label": "n=5", "min": 0.0065, "max": 0.1186, "shows": "yes"},
                    {"label": "n=8", "min": 0.005, "max": 0.095, "shows": "yes"}]},
        {"title": "Bias relative to spread", "ylabel": "Bias / SD", "ylim": [-0.5, 0.6],
         "series": [{"label": "n=5", "min": -0.09, "max": 0.40, "shows": "yes"}]},
    ],
}
SPREAD_LINES = {
    "file": "spread.png",
    "axes": [
        {"title": "Spread of $E_a$ vs noise", "lines": [
            _line("n=5", "-", "o", [0.0065, 0.0125, 0.0231, 0.062, 0.1186]),
            _line("_child1", "--", "None", [0.0054, 0.0108, 0.0216, 0.0541, 0.1083]),
            _line("n=8", "-", "o", [0.005, 0.0097, 0.0166, 0.0464, 0.095]),
            _line("_child3", "--", "None", [0.0043, 0.0086, 0.0171, 0.0428, 0.0856])]},
        {"title": "Bias relative to spread", "lines": [
            _line("n=5", "-", "o", [-0.09, 0.1, 0.4, 0.0, 0.2]),
            _line("_child20", "--", "None", [0.0, 0.0], kind="hline")]},
    ],
}


def _spread_records(tmp_path: Path, lines: dict | None = None) -> dict:
    (tmp_path / "spread.json").write_text(json.dumps(SPREAD), encoding="utf-8")
    (tmp_path / "spread.seed0.json").write_text(json.dumps(lines or SPREAD_LINES), encoding="utf-8")
    return _read_figure_records(tmp_path, ["spread.png"])


def test_the_dashed_lines_a_figure_draws_without_a_label_are_in_its_record(tmp_path: Path) -> None:
    record = _spread_records(tmp_path)["spread.png"]
    first, second = record["axes"]
    assert first["unlabelled_lines"] == [{"style": "dashed", "count": 2, "min": 0.0043, "max": 0.1083}]
    assert second["unlabelled_lines"] == [{"style": "dashed", "count": 1, "min": 0.0, "max": 0.0}]


def test_a_record_without_the_line_list_has_no_unlabelled_lines(tmp_path: Path) -> None:
    (tmp_path / "spread.json").write_text(json.dumps(SPREAD), encoding="utf-8")
    (record,) = _read_figure_records(tmp_path, ["spread.png"]).values()
    assert all("unlabelled_lines" not in ax for ax in record["axes"])
    # Solid unlabelled lines (a family of runs) and markers or error-bar caps are not reference lines.
    solid = {"file": "spread.png", "axes": [{"title": "a", "lines": [
        _line("_child1", "-", "None", [1.0, 2.0, 3.0]), _line("_child2", "None", "_", [1.0, 1.0]),
        _line("_child3", "--", "o", [1.0, 2.0])]}, {"title": "b", "lines": []}]}
    record = _spread_records(tmp_path, solid)["spread.png"]
    assert all("unlabelled_lines" not in ax for ax in record["axes"])


def test_the_writer_is_told_about_the_lines_the_legend_does_not_name(tmp_path: Path) -> None:
    records = _spread_records(tmp_path)
    note = _figure_list_for_prompt({"figures": ["spread.png"], "figure_records": records})
    assert "also draws 2 dashed lines with no legend label (0.0043 to 0.108)" in note
    assert "also draws 1 dashed line with no legend label (0 to 0)" in note


def _curve_records(tmp_path: Path, n_loose: int, *, blank_panel: bool = False, marks: int = 0) -> dict:
    """A panel whose legend names 2 series while the loop behind them drew ``n_loose`` more solid curves."""
    names = [_line("a", "-", "o", [1.0, 2.0, 3.0]), _line("b", "-", "o", [1.0, 2.0, 4.0])]
    loose = [_line(f"_child{i}", "-", "o", [1.0, 2.0, 5.0 + i]) for i in range(n_loose)]
    loose += [_line(f"_mark{i}", "None", "o", [1.0, 2.0]) for i in range(marks)]
    main = {"file": "sweep.png", "axes": [{"title": "t", "xlabel": "x", "ylabel": "y", "place": [0.1, 0.1, 0.4, 0.8],
                                           "series": [{"label": "a", "min": 1, "max": 3, "shows": "yes"},
                                                      {"label": "b", "min": 1, "max": 4, "shows": "yes"}]}]}
    full = {"file": "sweep.png", "axes": [{"title": "t", "lines": names + loose}]}
    if blank_panel:
        main["axes"].append({"title": "", "xlabel": "", "ylabel": "", "place": [0.55, 0.1, 0.4, 0.8], "series": []})
        full["axes"].append({"title": "", "lines": [], "draws_other": False, "legend": False, "has_text": False})
    (tmp_path / "sweep.json").write_text(json.dumps(main), encoding="utf-8")
    (tmp_path / "sweep.seed0.json").write_text(json.dumps(full), encoding="utf-8")
    return _read_figure_records(tmp_path, ["sweep.png"])


def test_marks_set_on_some_points_of_a_curve_are_not_counted_as_curves(tmp_path: Path) -> None:
    """A figure marked the points that had not settled with open circles and no line: its caption said it drew that many
    more curves with no legend label."""
    record = _curve_records(tmp_path, 0, marks=6)["sweep.png"]
    assert "unlabelled_curves" not in record["axes"][0]
    both = _curve_records(tmp_path, 2, marks=6)["sweep.png"]
    assert both["axes"][0]["unlabelled_curves"] == {"count": 2, "drawn": 4}


def test_a_stroke_that_ties_two_named_marks_is_no_curve(tmp_path: Path) -> None:
    """Rows of "before" and "after" marks, each pair tied by a grey stroke: the caption said the legend names no curve."""
    from core.engine import _figure_caption_text
    before, after = _line("before", "None", "o", [1.0, 2.0, 3.0]), _line("after", "None", "D", [1.0, 2.0, 3.0])
    before["x"], after["x"] = [10.0, 20.0, 30.0], [15.0, 25.0, 35.0]
    ties = [{**_line(f"_child{i}", "-", "None", [y, y]), "x": [x, x + 5.0]} for i, (y, x) in enumerate(zip([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]))]
    stray = {**_line("_child9", "-", "None", [1.0, 3.0]), "x": [10.0, 99.0]}
    series = [{"label": n, "min": 1, "max": 3, "shows": "yes"} for n in ("before", "after")]
    for more, count in ((ties, None), ([*ties, stray], {"count": 1, "drawn": 1})):
        (tmp_path / "pairs.json").write_text(json.dumps({"file": "pairs.png", "axes": [
            {"title": "", "xlabel": "x", "ylabel": "y", "place": [0.1, 0.1, 0.8, 0.8], "series": series}]}), encoding="utf-8")
        (tmp_path / "pairs.seed0.json").write_text(json.dumps({"file": "pairs.png", "axes": [
            {"title": "", "legend": True, "lines": [before, after, *more]}]}), encoding="utf-8")
        record = _read_figure_records(tmp_path, ["pairs.png"])["pairs.png"]
        assert record["axes"][0].get("unlabelled_curves") == count
    assert "legend" not in _figure_caption_text("pairs.png", record, n_seeds=None)


def test_points_that_are_bounds_are_said_when_no_legend_says_it(tmp_path: Path) -> None:
    """A table gave the largest value found and the figure beside it its lower bound; nothing told the two apart."""
    from core.engine import _figure_caption_text
    panel = {"title": "", "xlabel": "mixer", "ylabel": "yield", "place": [0.1, 0.1, 0.8, 0.8], "legend_box": None,
             "series": [{"label": "yield (at least)", "min": 1, "max": 3, "shows": "yes"}]}
    said = _figure_caption_text("best.png", {"axes": [panel]}, n_seeds=None)
    assert 'Each point drawn is a bound ("at least"): the largest value found, less its margin of error.' in said
    named = {**panel, "legend_box": {"x0": 0.1, "y0": 0.1, "x1": 0.3, "y1": 0.2}}
    assert "bound" not in _figure_caption_text("best.png", {"axes": [named]}, n_seeds=None)


def test_curves_the_legend_does_not_name_are_counted_and_the_caption_says_so(tmp_path: Path) -> None:
    from core.engine import _figure_caption_text
    record = _curve_records(tmp_path, 5)["sweep.png"]
    assert record["axes"][0]["unlabelled_curves"] == {"count": 5, "drawn": 7}
    caption = _figure_caption_text("sweep.png", record, n_seeds=None)
    assert "The legend does not name 5 of the 7 curves." in caption
    note = _figure_list_for_prompt({"figures": ["sweep.png"], "figure_records": {"sweep.png": record}})
    assert "draws 7 curves in all, of which 5 carry no legend label" in note
    assert "never the number of names in the legend" in note


def _looks(tmp_path: Path, keys: list[dict[str, Any]], *, second_legend: bool = False, marker: str = "o",
           what: str = "unlabelled_curves") -> list[Any]:
    """Two sources, each solid under its name and dashed without one, and the legend's further ``keys``; the second panel
    draws the same without names and holds no legend of its own, unless ``second_legend``."""
    def line(label: str, colour: str, style: str, x: Any = (1, 2, 3)) -> dict[str, Any]:
        return {"label": label, "kind": "data", "x": list(x), "y": list(x), "color": colour, "linestyle": style, "marker": marker}

    curves = [line("a", "#0072b2", "-"), line("b", "#d55e00", "-"), line("_child2", "#0072b2", "--"), line("_child3", "#d55e00", "--")]
    bare = [{**c, "label": f"_child{n}"} for n, c in enumerate(curves)]
    keyed = [line(k["label"], "#666666", k["style"], ()) for k in keys]
    main = {"file": "two.png", "axes": [{"title": t, "xlabel": "x", "ylabel": "y", "series": []} for t in ("p", "q")]}
    full = {"file": "two.png", "axes": [{"title": "p", "lines": curves + keyed, "legend": True, "legend_box": {"x0": 0}},
                                        {"title": "q", "lines": bare, "legend": second_legend,
                                         "legend_box": {"x0": 0} if second_legend else None}]}
    (tmp_path / "two.json").write_text(json.dumps(main), encoding="utf-8")
    (tmp_path / "two.seed0.json").write_text(json.dumps(full), encoding="utf-8")
    return [ax.get(what) for ax in _read_figure_records(tmp_path, ["two.png"])["two.png"]["axes"]]


def test_a_legend_that_names_colours_and_line_styles_names_every_curve(tmp_path: Path) -> None:
    """A legend of two colours and "no noise" / "with noise" as line styles was said not to name half of the curves."""
    assert _looks(tmp_path, [{"label": "no noise", "style": "-"}, {"label": "with noise", "style": "--"}]) == [None, None]


def test_a_line_style_no_legend_entry_stands_for_is_still_unnamed(tmp_path: Path) -> None:
    # The second panel holds no legend: its solid curves have the look of the two the first panel's legend names.
    assert _looks(tmp_path, []) == [{"count": 2, "drawn": 4}, {"count": 2, "drawn": 4}]
    assert _looks(tmp_path, [{"label": "with noise", "style": ":"}])[0] == {"count": 2, "drawn": 4}


def test_a_panel_with_its_own_legend_is_not_read_by_the_one_beside_it(tmp_path: Path) -> None:
    keys = [{"label": "no noise", "style": "-"}, {"label": "with noise", "style": "--"}]
    assert _looks(tmp_path, keys, second_legend=True) == [None, {"count": 4, "drawn": 4}]


def test_a_dashed_line_the_legend_names_by_its_look_is_no_line_without_a_label(tmp_path: Path) -> None:
    keys = [{"label": "no noise", "style": "-"}, {"label": "with noise", "style": "--"}]
    assert _looks(tmp_path, keys, marker="None", what="unlabelled_lines") == [None, None]
    assert _looks(tmp_path, [], marker="None", what="unlabelled_lines")[0][0]["count"] == 2


def test_a_figure_whose_curves_are_all_labelled_is_unchanged(tmp_path: Path) -> None:
    """Known positive for the other side: drawn equals named, so no sentence and no key is added."""
    from core.engine import _figure_caption_text
    record = _curve_records(tmp_path, 0)["sweep.png"]
    assert "unlabelled_curves" not in record["axes"][0]
    caption = _figure_caption_text("sweep.png", record, n_seeds=None)
    assert "further curve" not in caption and "curves in all" not in caption


def test_a_blank_panel_is_not_counted_as_a_panel_drawn(tmp_path: Path) -> None:
    from core import figure_facts
    from core.engine import _figure_caption_text
    records = _curve_records(tmp_path, 0, blank_panel=True)
    record = records["sweep.png"]
    assert record["axes"][1].get("blank") is True and "blank" not in record["axes"][0]
    assert "2 panels" not in _figure_caption_text("sweep.png", record, n_seeds=None)
    lines = json.loads((tmp_path / "sweep.seed0.json").read_text(encoding="utf-8"))
    raw = json.loads((tmp_path / "sweep.json").read_text(encoding="utf-8"))
    assert figure_facts.blank_panels(raw, lines) == {1}
    assert figure_facts.layout_sentence(raw, lines) == 'a single panel ("t"); one more place on the figure is left blank'
    # The same record with a text on the extra panel (a note) is not blank.
    lines["axes"][1]["has_text"] = True
    assert figure_facts.blank_panels(raw, lines) == set()


def test_old_record_without_new_keys_still_reads(tmp_path: Path) -> None:
    """A record written before the error-bar ends, legend box and data limits were kept is read as it was."""
    from core.figure_facts import layout

    record = {"file": "old.png", "axes": [{"title": "t", "place": [0.1, 0.1, 0.8, 0.8], "series": []}]}
    (tmp_path / "old.json").write_text(json.dumps(record), encoding="utf-8")
    got = _read_figure_records(tmp_path, ["old.png"])["old.png"]
    assert not {"errorbars", "legend_box", "data_limits"} & set(got["axes"][0])
    assert layout(got)["panels"] == 1


# --- what a figure draws, apart from its words and places: the study a paper draft is written from ----------------------


def _drawn_record() -> dict:
    """A neutral made-up figure: yield ratio per batch at two temperatures, as the engine stores its record."""
    return {
        "file": "yield.png", "texts": ["n = 3"], "tick_pt": 8.0, "layout": {"kind": "single"},
        "paper_dropped": ["title"], "legend_box": {"x0": 0.7, "y0": 0.7, "x1": 0.9, "y1": 0.9}, "fallback": True,
        "declared": {"shows": ["yield_ratio"], "drawn": ["yield_ratio"], "not_drawn": [],
                     "labels": {"yield_ratio": "yield_ratio"}, "calls": 2, "raw_panels": []},
        "replicate_mean": {"n": 3},
        "axes": [{
            "title": "yield_ratio at temperature 300", "xlabel": "batch", "ylabel": "yield_ratio", "texts": ["T = 300"],
            "legend_box": {"x0": 0.6, "y0": 0.6, "x1": 0.9, "y1": 0.9}, "place": [0.1, 0.1, 0.8, 0.8], "grid": [1, 1],
            "ylim": [0.0, 2.0], "data_limits": {"x": [0.0, 1.0], "y": [0.0, 2.0]},
            "series_drawn": ["batch a: a solid line, no markers (3 points); error bars are drawn (largest 0.1, 5% of "
                             "the axis span)",
                             "control: run 2: markers only, no line joins them (3 points)"],
            "series_drawn_more": 0, "series_drawn_tail": "",
            "yscale": "linear",
            "series": [{"label": "batch a", "min": 1.0, "max": 1.4, "shows": "yes"},
                       {"label": "target", "y": 1.2, "shows": "reference line"}],
            "errorbars": [{"line": "batch a", "lo": [0.9], "hi": [1.1]}],
            "unlabelled_lines": [{"style": "dashed", "count": 1, "min": 1.2, "max": 1.2}],
            "unlabelled_curves": {"count": 2, "drawn": 3},
        }],
    }


def test_what_a_figure_draws_keeps_its_values_and_leaves_out_its_words_places_and_provenance() -> None:
    from core.figure_facts import drawn

    base = _drawn_record()
    words = _drawn_record()  # FI's label and layout redraw: words, places and printed numbers change, no value does
    ax = words["axes"][0]
    ax.update(title="Yield ratio at a temperature of 350", xlabel="Batch", ylabel="Yield ratio", texts=["T = 350"],
              place=[0.0, 0.0, 1.0, 1.0], ylim=[0.5, 1.5], data_limits={"x": [0, 1], "y": [0.5, 1.5]},
              legend_box=None, grid=[2, 1],
              series_drawn=["Batch a: a solid line, no markers (3 points); error bars are drawn (largest 0.1, 10% "
                            "of the axis span)",
                            "Control, second run: markers only, no line joins them (3 points)"])
    ax["series"][0]["label"] = "Batch a"
    ax["errorbars"][0]["line"] = "Batch a"
    words.update(texts=["three trials"], tick_pt=9.0, layout={"kind": "side by side"}, paper_dropped=[],
                 legend_box=None, file="yield_ratio.png")
    words["declared"]["labels"] = {"yield_ratio": "Yield ratio"}
    del words["fallback"]  # the redraw does not carry it: which way FI drew a figure is not what it draws
    assert drawn({"yield.png": base}) == drawn({"yield.png": words})

    def changed(edit) -> dict:
        record = _drawn_record()
        edit(record, record["axes"][0])
        return {"yield.png": record}

    for edit in (
        lambda r, a: a["series"][0].__setitem__("max", 1.4 + 1e-9),
        lambda r, a: a["series"][1].__setitem__("y", 1.25),
        lambda r, a: a["errorbars"][0]["hi"].__setitem__(0, 1.2),
        lambda r, a: a["series"].pop(),
        lambda r, a: a.__setitem__("yscale", "log"),
        lambda r, a: a["unlabelled_curves"].__setitem__("count", 3),
        lambda r, a: a.__setitem__("blank", True),
        lambda r, a: a.__setitem__("hidden", True),
        lambda r, a: r["declared"].update(drawn=[], not_drawn=["yield_ratio"]),
        lambda r, a: r.__setitem__("replicate_mean", {"n": 5}),
        lambda r, a: r.__setitem__("single_seed", 0),
        # how a series is drawn, as the writer is told it (core/engine_base.py:_figure_record_note): its points, line or
        # markers, error bars, the series not listed, and the panel's line on error bars
        lambda r, a: a["series_drawn"].__setitem__(0, "batch a: a solid line, no markers (2 points); error bars are "
                                                      "drawn (largest 0.1, 5% of the axis span)"),
        lambda r, a: a["series_drawn"].__setitem__(0, "batch a: markers only, no line joins them (3 points); error "
                                                      "bars are drawn (largest 0.1, 5% of the axis span)"),
        lambda r, a: a["series_drawn"].__setitem__(0, "batch a: a solid line, no markers (3 points); error bars are "
                                                      "drawn (largest 0.2, 10% of the axis span)"),
        lambda r, a: a["series_drawn"].__setitem__(1, "control: run 2: a dashed line, no markers (3 points)"),
        lambda r, a: a["series_drawn"].pop(),
        lambda r, a: a.__setitem__("series_drawn_more", 2),
        lambda r, a: a.__setitem__("series_drawn_tail", "no error bars are drawn"),
    ):
        assert drawn(changed(edit)) != drawn({"yield.png": base})


def test_how_a_series_is_drawn_is_kept_without_its_label_even_a_label_holding_a_colon() -> None:
    """``series_drawn`` as FI writes it: the label, then ``": "``, then how the series is drawn, which holds no ``": "``.
    A relabel leaves what the figure draws equal; a change of points or error bars does not."""
    from core.figure_facts import drawn, series_drawn

    def record(label: str, n: int, bar: float, ylim: tuple[float, float] = (0.0, 2.0)) -> dict:
        lines = {"bars_recorded": True, "error_bar_sets": 1, "lines": [
            {"kind": "data", "label": label, "x": list(range(n)), "linestyle": "-", "marker": "o",
             "yerr": {"n": n, "max": bar}}]}
        panel = {"ylim": list(ylim), "series": [{"label": label, "min": 1.0, "max": 1.4, "shows": "yes"}]}
        texts, more, tail = series_drawn(panel, lines)
        assert texts and all(": " not in t.split(f"{label}: ", 1)[1] for t in texts), texts
        panel.update(series_drawn=texts, series_drawn_more=more, series_drawn_tail=tail)
        return {"yield.png": {"axes": [panel]}}

    base = drawn(record("batch a: run 2", 3, 0.1))
    assert drawn(record("Batch a, second run", 3, 0.1)) == base
    assert drawn(record("batch a: run 2", 4, 0.1)) != base
    assert drawn(record("batch a: run 2", 3, 0.2)) != base
    # the error bars' share of the axis span follows the axis limits alone, which are left out: FI's own redraw of a
    # panel's y range is not a change of what it draws
    assert "5% of the axis span" in str(record("batch a: run 2", 3, 0.1)) and \
        "2.5% of the axis span" in str(record("batch a: run 2", 3, 0.1, (0.0, 4.0)))
    assert drawn(record("batch a: run 2", 3, 0.1, (0.0, 4.0))) == base


def test_a_legend_key_whose_marks_were_found_is_not_called_empty() -> None:
    from core.figure_facts import series_drawn

    def empty(label: str) -> dict:
        return {"kind": "data", "label": label, "x": [], "linestyle": "None", "marker": "o"}

    panel = {"ylim": [0.0, 1.0], "series": [{"label": "recipe A", "min": 0.2, "max": 0.9, "shows": "yes"},
                                            {"label": "recipe B", "shows": "no points"},
                                            {"label": "recipe C", "min": 0.1, "max": 0.3, "shows": "yes"}]}
    own = {"kind": "data", "label": "recipe C", "x": [1, 2, 3], "linestyle": "-", "marker": "None"}
    texts = series_drawn(panel, {"lines": [empty("recipe A"), empty("recipe B"), empty("recipe C"), own]})[0]
    assert texts[:3] == ["recipe A: drawn as separate marks", "recipe B: a legend entry with no data",
                         "recipe C: a legend entry with no data"]
    assert texts[3].startswith("recipe C: a solid line")


def test_a_field_no_group_names_stays_in_what_a_figure_draws() -> None:
    """A field added later is in the fingerprint until it is classified: at worst one edit round is refused."""
    from core.figure_facts import drawn

    base = {"yield.png": _drawn_record()}
    panel = {"yield.png": _drawn_record()}
    panel["yield.png"]["axes"][0]["new_values"] = [1.0, 2.0]
    figure = {"yield.png": _drawn_record()}
    figure["yield.png"]["new_values"] = [1.0]
    assert drawn(panel) != drawn(base) and drawn(figure) != drawn(base)
    assert drawn(None) == {} and drawn({}) == {}


def test_every_field_of_a_record_as_the_engine_stores_it_is_classified(tmp_path: Path) -> None:
    """Real figures through the house-style recorder and ``_read_figure_records``, with the keys the engine adds itself:
    every field at every level is in exactly one group of ``core/plot_style.py``."""
    import os
    import subprocess
    import sys

    import pytest

    pytest.importorskip("matplotlib")
    from core import plot_style as ps

    boot = ps.write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    repo = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(boot), repo]), "FI_FIGURE_RECORDS": str(records)}
    script = tmp_path / "plot.py"
    script.write_text(
        "import os\nimport matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n"
        "fig, (a, b) = plt.subplots(1, 2)\n"
        "a.plot([0, 1, 2], [1.0, 1.2, 1.4], label='batch_a'); a.plot([0, 1, 2], [1e-8, 2e-8, 1e-8], label='batch_b')\n"
        "a.axhline(0.0); a.set_title('yield_ratio'); a.set_ylabel('yield')\n"
        "b.set_yscale('log'); b.scatter([0.1, 0.2, 0.3], [5e-9, 3e-6, 5e-5], label='batch_a')\n"
        "b.errorbar([0.1, 0.2, 0.3], [1e-6, 1e-4, 1e-2], yerr=[1e-7, 1e-5, 1e-3], label='batch_c')\n"
        "plt.savefig('one.png')\n"
        "fig, axs = plt.subplots(2, 2)\n"
        "a, b, c, d = axs.ravel()\n"
        "for k in range(5): a.plot([0, 1, 2], [k, k + 1, k + 3])\n"
        "a.plot([0, 2], [1, 1], '--'); a.plot([0, 1, 2], [0, 2, 4], label='mean')\n"
        "a.legend(); a.text(0.5, 0.5, 'n = 5')\n"
        "im = b.imshow([[1, 2], [3, 4]]); fig.colorbar(im, ax=b)\n"
        "c.axis('off')\n"
        "fig.text(0.5, 0.01, 'figure text'); fig.legend(['x'], loc='upper right')\n"
        "plt.savefig('two.png')\n"
        "os.makedirs('figures', exist_ok=True)\n"
        "fig, (a, b) = plt.subplots(1, 2)\n"
        "for k in range(20): a.plot([0, 1, 2], [k, k + 1, k + 2], label='batch_%d' % k)\n"
        "a.axhline(0.5, linestyle='--', label='target_level'); a.axvline(1.5, label='onset')\n"
        "a.set_title('a long title for the paper copy to leave out'); fig.suptitle('a figure title')\n"
        "b.set_visible(False)\n"
        "plt.savefig('figures/three.png')\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], env=env, cwd=tmp_path, capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr
    got = _read_figure_records(records, ["one.png", "two.png", "three.png"])
    assert set(got) == {"one.png", "two.png", "three.png"}
    for record in got.values():  # what the engine adds to a record itself (core/engine_run.py, core/engine_code.py)
        record.update(fallback=True, replicate_mean={"n": 3}, single_seed=0,
                      declared={"shows": [], "drawn": [], "not_drawn": [], "labels": {}, "calls": 0, "raw_panels": [],
                                "no_value": []})
    groups = {
        "figure": (ps.FIGURE_DRAWN, ps.FIGURE_NOT_DRAWN), "panel": (ps.PANEL_DRAWN, ps.PANEL_NOT_DRAWN),
        "series": (ps.SERIES_DRAWN, ps.SERIES_NOT_DRAWN), "errorbar": (ps.ERRORBAR_DRAWN, ps.ERRORBAR_NOT_DRAWN),
        "declared": (ps.DECLARED_DRAWN, ps.DECLARED_NOT_DRAWN),
    }
    seen: dict[str, set[str]] = {level: set() for level in groups}
    for record in got.values():
        seen["figure"] |= set(record)
        seen["declared"] |= set(record["declared"])
        for ax in record["axes"]:
            seen["panel"] |= set(ax)
            for s in ax.get("series") or []:
                seen["series"] |= set(s)
            for e in ax.get("errorbars") or []:
                seen["errorbar"] |= set(e)
    for level, (kept, left_out) in groups.items():
        assert not set(kept) & set(left_out), level
        assert seen[level] <= set(kept) | set(left_out), (level, seen[level] - set(kept) - set(left_out))
    # the figures above do reach the fields a record holds only sometimes, so the check is not empty
    assert {"blank", "colorbar", "hidden", "unlabelled_lines", "unlabelled_curves", "errorbars", "series_drawn",
            "place"} <= seen["panel"], seen["panel"]
    assert {"paper_dropped", "legend_box"} <= seen["figure"] and {"x", "y", "min", "max"} <= seen["series"]
