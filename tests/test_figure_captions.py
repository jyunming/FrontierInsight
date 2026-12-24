"""The writer's "Figure N." comes off a caption before a renderer that numbers
figures prints it (``generation/_figure_captions.py``)."""

from __future__ import annotations

import pytest

from generation._figure_captions import blank_lines_around_figures, numbers_off_figure_captions, without_number


@pytest.mark.parametrize("caption", [
    "**Figure 1.** Log-log plot of trajectory error versus time step $h$.",
    "**Figure 1:** Log-log plot of trajectory error versus time step $h$.",
    "*Fig. 1.* Log-log plot of trajectory error versus time step $h$.",
    "**Figure 1** — Log-log plot of trajectory error versus time step $h$.",
    "Figure 1. Log-log plot of trajectory error versus time step $h$.",
    "Fig 1: Log-log plot of trajectory error versus time step $h$.",
])
def test_the_writers_number_comes_off_the_caption(caption: str) -> None:
    assert without_number(caption) == "Log-log plot of trajectory error versus time step $h$."


@pytest.mark.parametrize("caption", [
    "Figure 2 shows the drift of each integrator.",   # a sentence, not a number
    "Energy decay against the analytical reference.",
    "**Figure 3.**",                                   # nothing else to print
])
def test_a_caption_without_a_leading_number_stays_as_written(caption: str) -> None:
    assert without_number(caption) == caption


def test_only_figure_lines_outside_code_change() -> None:
    md = "\n".join([
        "## Results",
        "",
        "![**Figure 1.** Error versus step, as in [3].](figures/error.png)",
        "",
        "![**Figure 2.** Energy decay.](figures/energy.png){width=80%}",
        "",
        "Figure 1 shows the error; an inline ![**Figure 9.** icon](figures/i.png) stays.",
        "",
        "```markdown",
        "![**Figure 4.** An example in a code block.](figures/x.png)",
        "```",
    ])
    assert numbers_off_figure_captions(md).split("\n") == [
        "## Results",
        "",
        "![Error versus step, as in [3].](figures/error.png)",
        "",
        "![Energy decay.](figures/energy.png){width=80%}",
        "",
        "Figure 1 shows the error; an inline ![**Figure 9.** icon](figures/i.png) stays.",
        "",
        "```markdown",
        "![**Figure 4.** An example in a code block.](figures/x.png)",
        "```",
    ]


# --- a figure is a paragraph of its own ----------------------------------------------------

def test_figures_written_one_under_the_other_are_paragraphs_of_their_own() -> None:
    """Three in a row, as a stored quest wrote them, printed with no caption at all: pandoc read them
    as one paragraph of three inline images."""
    md = (
        "Text.\n![**Figure 1.** One.](figures/a.png)\n![**Figure 2.** Two.](figures/b.png)\n"
        "![Three.](figures/c.png)\nMore text.\n"
    )
    assert blank_lines_around_figures(md) == (
        "Text.\n\n![**Figure 1.** One.](figures/a.png)\n\n![**Figure 2.** Two.](figures/b.png)\n\n"
        "![Three.](figures/c.png)\n\nMore text.\n"
    )


def test_a_figure_that_is_already_a_paragraph_and_a_code_block_are_left_alone() -> None:
    spaced = "Text.\n\n![A.](figures/a.png)\n\nMore.\n"
    assert blank_lines_around_figures(spaced) == spaced
    once = blank_lines_around_figures("a\n![A.](x.png)\nb")
    assert once == "a\n\n![A.](x.png)\n\nb" and blank_lines_around_figures(once) == once
    fenced = "```\n![A.](x.png)\n![B.](y.png)\n```\n"
    assert blank_lines_around_figures(fenced) == fenced
    # An image inside a sentence is not a figure line.
    inline = "See ![icon](i.png) here.\nNext line.\n"
    assert blank_lines_around_figures(inline) == inline
    assert blank_lines_around_figures("") == "" and blank_lines_around_figures("![A.](x.png)") == "![A.](x.png)"


def test_figures_out_of_number_order_have_their_references_renumbered_to_where_they_stand() -> None:
    """A paper placed Figure 1, 3, 2; the renderer numbers by place, so the PDF printed the text's "Figure 3" over the
    plot captioned Figure 2. Every reference is renumbered to its figure's place; code is left alone."""
    from generation._figure_captions import numbers_off_figure_captions

    md = ("See Figure 3 and Figures 2 and 3.\n\n![**Figure 1.** A](a.png)\n\n![**Figure 3.** C, beside Figure 2](c.png)"
          "\n\n![**Figure 2.** B](b.png)\n\n```\nFigure 3 in code\n```")
    out = numbers_off_figure_captions(md)
    assert out.startswith("See Figure 2 and Figures 3 and 2.")
    assert "![C, beside Figure 3](c.png)" in out and "Figure 3 in code" in out
    in_order = "See Figure 2.\n\n![**Figure 1.** A](a.png)\n\n![**Figure 2.** B](b.png)"
    assert numbers_off_figure_captions(in_order).startswith("See Figure 2."), "figures in order: references untouched"


def test_renumbering_leaves_file_names_alone_and_keeps_a_range_in_order() -> None:
    from generation._figure_captions import numbers_off_figure_captions
    md = (
        "![**Figure 1.** a](figures/a.png)\n\n![**Figure 3.** c](figures/figure3.png)\n\n![**Figure 2.** b](figures/b.png)\n\n"
        "See Figure 3 and Figs. 2-3; inline ![x](figures/figure3.png) and figure3.png stay.\n"
    )
    out = numbers_off_figure_captions(md)
    assert "See Figure 2 and Figs. 2-3;" in out
    assert out.count("figures/figure3.png") == 2 and "and figure3.png stay" in out


def test_a_range_whose_figures_are_no_longer_consecutive_is_listed() -> None:
    from generation._figure_captions import _renumbered
    assert _renumbered("Figs. 2-3 show it.", {1: 2, 2: 1, 3: 3}) == "Figs. 1 and 3 show it."
    assert _renumbered("Figs. 2-3 show it.", {2: 3, 3: 2}) == "Figs. 2-3 show it."
    assert _renumbered("Figs. 2-3 show it.", {2: 4, 3: 1, 4: 2, 1: 3}) == "Figs. 1 and 4 show it."
    assert _renumbered("Figures 2 to 3.", {2: 3, 3: 2}) == "Figures 2 to 3."


# ---- A figure's caption from FI's record of the drawing calls ----------------------------------------------------------

import json  # noqa: E402
from pathlib import Path  # noqa: E402

from core.engine import _figure_caption_text, _figure_record_note  # noqa: E402
from core.figure_claims import load_calls  # noqa: E402


def _series(ident, label, kind="line", ys=(1.0, 2.0, 3.0), yerr=None, meaning=None):
    return {"id": ident, "label": label, "kind": kind, "step": False, "x": [1.0, 2.0, 3.0], "y": list(ys),
            "yerr": yerr, "yerr_meaning": meaning, "merged_with": [], "x_checked": True}


def _panel(n=1, series=(), bands=(), refs=(), raw=False, texts=(), y_what="error", y_label="Error of the estimate"):
    return {"panel": n, "raw": raw, "raw_reason": "an artist FI did not draw" if raw else None,
            "x": {"id": "size", "kind": "setting", "label": "Problem size", "scale": "linear"},
            "y": {"what": y_what, "label": y_label, "scale": "linear"},
            "series": list(series), "bands": list(bands), "refs": list(refs), "notes": [], "texts_raw": list(texts)}


def _calls(*panels, fallback=False):
    return {"version": 2, "fallback": fallback, "panels": list(panels)}


# What the old code says about a recorded panel with a body-typed series label and a stale "not drawn" list.
_RECORD = {"axes": [{"title": "load 3", "xlabel": "Step size", "ylabel": "Error of the estimate",
                     "series": [{"label": "Method A", "shows": "yes", "min": 0.1, "max": 0.9},
                                {"label": "Method B", "shows": "flat", "min": 0.2, "max": 0.2}]}],
           "replicate_mean": {"n": 4}}


def test_caption_names_computed_quantity_as_drawn() -> None:
    # Fault 3: the body worked out a quantity no table column holds; the call says so (what == "other"), so the caption
    # names it neutrally and does not call it a result of the plan.
    calls = _calls(_panel(series=[_series("other", "value")], y_what="other", y_label="value"))
    caption = _figure_caption_text("a.png", _RECORD, n_seeds=None, calls=calls)
    assert caption.startswith("value against Problem size.")
    assert "Error of the estimate" not in caption


def test_caption_never_quotes_body_typed_label() -> None:
    # Fault 9: a curve carries a label the body typed; the caption states a curve, never its words.
    curve = _series("curve1", "Exact solution (computed in the figure)", kind="curve")
    curve["source"] = "computed in the figure"
    calls = _calls(_panel(series=[_series("error", "Method A"), curve]))
    record = {"axes": [{"xlabel": "Step size", "ylabel": "Typed axis words",
                        "series": [{"label": "Exact solution (computed in the figure)", "shows": "yes", "min": 0, "max": 1}]}]}
    caption = _figure_caption_text("a.png", record, n_seeds=None, calls=calls)
    assert "Method A" in caption and "a curve" in caption
    assert "Exact solution" not in caption and "Typed axis words" not in caption


def test_caption_lists_only_drawn_series() -> None:
    # Fault 2: the plan declared three results; the calls drew two. The record's "declared" list never adds a third.
    calls = _calls(_panel(series=[_series("error", "Method A"), _series("cost", "Method B")]))
    calls["declared"] = {"not_drawn": ["cost_c"], "labels": {"cost_c": "Method C"}}
    record = dict(_RECORD, declared=calls["declared"])
    caption = _figure_caption_text("a.png", record, n_seeds=None, calls=calls)
    assert "It draws Method A, Method B." in caption
    assert "Method C" not in caption


def test_caption_states_bands_error_bars_and_references() -> None:
    calls = _calls(_panel(
        series=[_series("error", "Method A", yerr=[0.1, 0.1, 0.1], meaning="sd")],
        bands=[{"series": "error", "x": [1.0, 2.0, 3.0], "lo": [0, 1, 2], "hi": [2, 3, 4], "meaning": "ci95"}],
        refs=[{"id": "limit", "axis": "y", "value": 1.5, "label": "Target"}]))
    caption = _figure_caption_text("a.png", None, n_seeds=None, calls=calls)
    assert "Method A has a band: a 95% confidence interval." in caption
    assert "Error bars show one standard deviation." in caption
    assert "Marked: Target at 1.5." in caption


def test_raw_panel_caption_is_custom_drawing_and_quotes_digit_text() -> None:
    # Fault 4: a raw panel says only that it is a custom drawing, plus the digit-bearing words it prints, verbatim.
    calls = _calls(_panel(1, series=[_series("error", "Method A")]),
                   _panel(2, raw=True, texts=["fit slope 2.04", "label without digits"]))
    caption = _figure_caption_text("a.png", _RECORD, n_seeds=None, calls=calls)
    assert "panel 2: custom drawing" in caption
    assert "text in the panel, not checked by FI: 'fit slope 2.04'" in caption
    assert "label without digits" not in caption


def test_fallback_caption_has_no_apology() -> None:
    calls = _calls(_panel(series=[_series("error", "Method A")]), fallback=True)
    caption = _figure_caption_text("a.png", None, n_seeds=None, calls=calls)
    assert caption == "Error of the estimate against Problem size. It draws Method A."
    assert "fallback" not in caption.lower() and "could not" not in caption.lower()


def test_caption_without_call_record_is_unchanged() -> None:
    golden = ("Error of the estimate against Step size. "
              "Each line is the mean of 4 seeds, shaded with its 95% confidence interval.")
    assert _figure_caption_text("err_by_step.png", _RECORD, n_seeds=4) == golden
    assert _figure_caption_text("err_by_step.png", _RECORD, n_seeds=4, calls=None) == golden


def test_record_note_without_calls_is_unchanged_and_with_calls_names_the_drawn() -> None:
    plain = _figure_record_note(_RECORD, n_seeds=4)
    assert _figure_record_note(_RECORD, n_seeds=4, calls=None) == plain
    calls = _calls(_panel(series=[_series("error", "Method A")]), _panel(2, raw=True, texts=["slope 2.0"]))
    note = _figure_record_note(_RECORD, n_seeds=4, calls=calls)
    assert "Method A" in note and "custom drawing" in note and "slope 2.0" in note
    assert "Method B" not in note


def test_load_calls_reads_the_record_beside_the_recorders_files(tmp_path: Path) -> None:
    folder = tmp_path / ".fi" / "figure_records"
    folder.mkdir(parents=True)
    assert load_calls(tmp_path, "a") is None
    (folder / "a.calls.json").write_text(json.dumps(_calls(_panel())), encoding="utf-8")
    assert load_calls(tmp_path, "a")["version"] == 2
    (folder / "b.calls.json").write_text("not json", encoding="utf-8")
    assert load_calls(tmp_path, "b") is None
    from core import engine
    assert not hasattr(engine, "_calls_of"), "the private wrapper is gone; the engine calls load_calls itself"


def test_layout_fact_with_a_typed_title_never_reaches_a_call_caption() -> None:
    calls = _calls(_panel(1, series=[_series("error", "Method A")]), _panel(2, series=[_series("cost", "Method B")]))
    facts = {"a:layout": 'two panels, the left "Typed title words", the right y axis "Typed axis words"'}
    caption = _figure_caption_text("a.png", _RECORD, n_seeds=None, facts=facts, calls=calls)
    assert "Typed" not in caption and "Panel 1 draws Method A." in caption and "Panel 2 draws Method B." in caption


def test_merged_series_is_named_once_as_the_legend_does_and_same_label_series_stay_two() -> None:
    first, second = _series("a", "Method A"), _series("b", "Method B")
    first["merged_with"] = ["b"]
    caption = _figure_caption_text("a.png", None, n_seeds=None, calls=_calls(_panel(series=[first, second])))
    assert "It draws Method A = Method B." in caption
    note = _figure_record_note(None, calls=_calls(_panel(series=[first, second])))
    assert "Method A = Method B (line)" in note and note.count("(line)") == 1
    twins = _calls(_panel(series=[_series("a", "Same"), _series("b", "Same", ys=(5.0, 6.0, 7.0))]))
    assert "It draws Same, Same." in _figure_caption_text("a.png", None, n_seeds=None, calls=twins)


def test_a_merged_curve_is_never_quoted_and_an_empty_primary_label_keeps_the_rest() -> None:
    first = _series("a", "Method A")
    curve = _series("curve1", "Body typed curve (Some source)", kind="curve")
    first["merged_with"] = ["curve1"]
    calls = _calls(_panel(series=[first, curve]))
    caption = _figure_caption_text("a.png", None, n_seeds=None, calls=calls)
    assert "Body typed" not in caption and "Some source" not in caption
    assert "Method A = a curve" in caption
    assert "Body typed" not in _figure_record_note(None, calls=calls)
    blank, other = _series("a", ""), _series("b", "Method B")
    blank["merged_with"] = ["b"]
    assert "It draws Method B." in _figure_caption_text("a.png", None, n_seeds=None, calls=_calls(_panel(series=[blank, other])))


def test_caption_and_note_name_a_panel_by_the_setting_it_holds() -> None:
    from core.engine import _note_from_calls
    calls = _calls(_panel(1, series=[_series("a", "signal")]), _panel(2, series=[_series("a", "signal")]))
    plain = json.loads(json.dumps(calls))
    assert "Panel 2 draws" in _figure_caption_text("a.png", None, n_seeds=None, calls=plain)
    calls["panels"][0]["hold"], calls["panels"][1]["hold"] = {"m": 100}, {"m": 200}
    caption = _figure_caption_text("a.png", None, n_seeds=None, calls=calls)
    assert "The panel at m = 100 draws" in caption and "The panel at m = 200 draws" in caption and "Panel 2" not in caption
    note = _note_from_calls(calls)
    assert note[0].startswith("the panel at m = 100 (") and note[1].startswith("the panel at m = 200 (")


def test_a_single_panel_with_a_hold_and_its_band_and_bars_name_the_hold() -> None:
    panel = _panel(1, series=[_series("error", "Method A", yerr=[0.1, 0.1, 0.1], meaning="sd")],
                   bands=[{"series": "error", "x": [1.0, 2.0, 3.0], "lo": [0, 1, 2], "hi": [2, 3, 4], "meaning": "ci95"}])
    panel["hold"], panel["hold_label"] = {"m": 2.5}, {"m": "Mass"}
    caption = _figure_caption_text("a.png", None, n_seeds=None, calls=_calls(panel))
    assert "The panel at Mass = 2.5 draws Method A." in caption
    assert "In the panel at Mass = 2.5, Method A has a band" in caption
    assert "In the panel at Mass = 2.5, error bars show" in caption
    del panel["hold"], panel["hold_label"]
    caption = _figure_caption_text("a.png", None, n_seeds=None, calls=_calls(panel))
    assert "It draws Method A." in caption and "Error bars show one standard deviation." in caption


# ---- a figure of a cited work is not one of the paper's figures ------------------------------------------------------

@pytest.mark.parametrize("sentence", [
    "The shape matches Fig. 3 of [4].",
    "The shape matches Figure 3 in [4].",
    "The shape matches Fig. 3 of Smith et al. [4].",
    "The shape matches Fig. 3 in Smith and Lee [12].",
    "The shape matches the curve [4, Fig. 3].",
    "The shape matches the page [W2, Figure 3].",
    "THE SHAPE MATCHES FIG. 3 OF [4].",
    "The shape matches Fig. 3 In Smith ET AL. [4].",
])
def test_a_figure_of_a_cited_work_is_neither_read_nor_renumbered(sentence: str) -> None:
    from generation._figure_captions import numbers_named, renumber_references

    assert numbers_named(sentence) == set()
    assert renumber_references(sentence, {3: 1, 1: 3}) == sentence
    assert numbers_off_figure_captions(f"![**Figure 3.** a](figures/a.png)\n\n![**Figure 1.** b](figures/b.png)\n\n{sentence}"
                                       ).endswith(sentence), "the PDF keeps the cited work's number too"


def test_the_papers_own_figure_beside_a_citation_is_still_renumbered() -> None:
    from generation._figure_captions import numbers_named, renumber_references

    sentence = "Figure 3 agrees with [4], unlike Fig. 2 of [5]."
    assert numbers_named(sentence) == {3}
    assert renumber_references(sentence, {3: 1, 1: 3, 2: 2}) == "Figure 1 agrees with [4], unlike Fig. 2 of [5]."


# ---- the first sentence of a figure whose panels carry titles and no axis label (core/engine_base.py) -------------------

from core import figure_facts  # noqa: E402
from core.engine_base import _figure_caption_text  # noqa: E402


def _titled(*titles: str, labels: bool = False) -> dict:
    axes = []
    for k, title in enumerate(titles):
        ax = {"title": title, "series": [{"label": "a", "shows": "yes"}], "place": [0.05 + 0.32 * k, 0.1, 0.25, 0.8]}
        if labels:
            ax.update(xlabel="Batch", ylabel="Yield")
        axes.append(ax)
    return {"axes": axes}


def _cap(stem: str, record: dict) -> str:
    return _figure_caption_text(f"{stem}.png", record, n_seeds=None,
                                facts={f"{stem}:layout": figure_facts.layout_sentence(record)})


def test_titled_panels_with_no_axis_label_are_named_by_their_titles() -> None:
    caption = _cap("fig9_widget_bars", _titled("best found", "starting"))
    assert caption.startswith('"best found", left; "starting", right.'), caption
    assert "side by side" not in caption and "fig9 widget bars" not in caption


def test_a_grid_of_four_titled_panels_keeps_the_file_name_and_its_count() -> None:
    """Known negative of the stop-gap: more than three panels keep the file's name with their count."""
    caption = _cap("fig9_widget_bars", _titled("w", "x", "y", "z"))
    assert caption.startswith("fig9 widget bars (4 panels)."), caption


def test_one_titled_panel_keeps_the_file_name() -> None:
    assert _cap("fig9_widget_bars", _titled("best found")).startswith("fig9 widget bars."), "known negative"


def test_untitled_unlabelled_panels_keep_the_file_name() -> None:
    caption = _cap("fig9_widget_bars", _titled("", ""))
    assert caption.startswith("fig9 widget bars."), caption


def test_panels_with_axis_labels_keep_their_first_sentence() -> None:
    caption = _cap("fig9_widget_bars", _titled("best found", "starting", labels=True))
    assert caption.startswith("Yield against Batch ("), caption


@pytest.mark.parametrize("sentence, renumbered, named", [
    ("Rates are in Figures 2 (no load) and 3 (5 kg load).", "Rates are in Figures 2 (no load) and 7 (5 kg load).", {2, 3}),
    ("Figures 2, 3, and 5 agree.", "Figures 2, 7, and 4 agree.", {2, 3, 5}),
    ("Figures 3 (as in Figure 4) and 5 agree.", "Figures 7 (as in Figure 3) and 4 agree.", {3, 4, 5}),
    ("Figure 3 (with 5 runs) and 4 more agree.", "Figure 7 (with 5 runs) and 4 more agree.", {3}),
    ("In Figure 2, 3 of the runs stop.", "In Figure 2, 3 of the runs stop.", {2}),
    ("Figure 2, 3, and 5 agree.", "Figure 2, 7, and 4 agree.", {2, 3, 5}),
    ("See Figs. 2-4 and 5.", "See Figs. 2, 3 and 7 and 4.", {2, 3, 4, 5}),
])
def test_every_figure_of_a_list_is_read_and_a_count_beside_one_figure_is_not(sentence: str, renumbered: str, named: set[int]) -> None:
    """A delivered paper sent its reader to Figure 3 for curves that stood in Figure 10: "Figures 2 (no load) and 3 (5 kg
    load)" was read as naming Figure 2 alone, so the 3 kept the number it had before the figures were numbered by place."""
    from generation._figure_captions import numbers_named, renumber_references

    assert renumber_references(sentence, {2: 2, 3: 7, 4: 3, 5: 4}) == renumbered
    assert numbers_named(sentence) == named
