"""What the curves of a figure show, counted by FI from every drawn point: where each is lowest and highest, and which of them
is the lowest at how many points. A paper called one curve "the lowest through the sweep" that is so at a sixth of the points."""
from __future__ import annotations

import json
from pathlib import Path

from core import engine_base, figure_facts


def _line(label, y, x=(1, 2, 3, 4, 5), kind="data"):
    return {"label": label, "kind": kind, "x": list(x), "y": list(y)}


def _data(*lines, title="Yield"):
    return {"axes": [{"title": title, "ylabel": "Yield (%)", "xlabel": "Speed", "lines": list(lines)}]}


def test_a_flat_minimum_is_a_range_and_crossing_curves_are_counted() -> None:
    said = figure_facts.curve_facts(_data(_line("M1", [9, 2, 2, 2, 8]), _line("M2", [1, 5, 5, 5, 5])))
    # The order comes first: read after each curve's own ends, M2 with the deepest dip was taken for the lowest curve.
    assert said == ['"Yield": no curve alone is the lowest one throughout: M1 at 3, M2 at 2 of the 5 points they share (ties '
                    "counted for each); no curve alone is the highest one throughout: M2 at 3, M1 at 2 of the 5 points they share "
                    "(ties counted for each); M1: lowest 2 at 2 to 4, highest 9 at 1; M2: lowest 1 at 1, highest 5 at 2 to 5"]


def test_a_curve_below_every_other_is_said_to_be_the_lowest_throughout() -> None:
    said = figure_facts.curve_facts(_data(_line("M1", [1, 2, 3, 4, 5]), _line("M2", [1, 3, 4, 5, 6]), _line("M3", [7, 7, 7, 7, 7])))[0]
    assert "M1 is the lowest curve at every one of the 5 points they share" in said
    assert "M3 is the highest curve at every one of the 5 points they share" in said
    same = figure_facts.curve_facts(_data(_line("M1", [1, 2, 3], x=(1, 2, 3)), _line("M2", [1, 2, 3], x=(1, 2, 3))))[0]
    assert "no curve alone is the lowest one throughout: M1 at 3, M2 at 3 of the 3" in same


def test_only_labelled_data_curves_of_three_points_or_more_are_read() -> None:
    lines = [_line("limit", [3] * 5, kind="reference"), _line("_child0", [1, 2, 3, 4, 5]), _line("two", [1, 2], x=(1, 2)),
             _line("gap", [1, None, 3, 4, 5]), _line("folded", [1, 2, 3, 4, 5], x=(1, 1, 2, 3, 4))]
    said = figure_facts.curve_facts(_data(*lines))
    assert said == ['"Yield": gap: lowest 1 at 1, highest 5 at 5']
    assert figure_facts.curve_facts(None) == [] == figure_facts.curve_facts(_data())
    assert figure_facts.curve_facts(_data(_line("M1", [1, 2, 3], x=(0, 1, 2)))) == []  # places of names, not values
    odd = figure_facts.curve_facts(_data(_line("M1", [float("nan"), 1, 2, 3], x=(1, 2, 3, 4.0000001))))
    assert "lowest 1 at 2, highest 3 at 4.0000001" in odd[0]
    assert "M1: flat" in figure_facts.curve_facts(_data(_line("M1", [4] * 5)))[0]


def _drawn(label, y, x=(1, 2, 3, 4, 5), color="#111111", style="-", width=1.0, alpha=None, marker="None"):
    return {**_line(label, y, x), "color": color, "linestyle": style, "linewidth": width, "alpha": alpha, "marker": marker}


def _single_runs(*more):
    """Four runs of a loop that names its first line only (the last one in a dash the house cycle gave), and a mean curve."""
    return [_drawn("single runs", [1, 0, 0, 0, 0]), _drawn("_child1", [1, 3, 6, 2, 1]), _drawn("_child2", [1, 1, 2, 7, 3]),
            _drawn("_child3", [1, 0, 0, 0, 0], style=[0, [7, 2.5]]),
            _drawn("mean model", [1, 2, 4, 5, 4], color="#cc0000", style="--"), *more]


def test_runs_drawn_in_a_loop_under_one_name_are_each_counted() -> None:
    """A paper said the smooth curve lay above every single run: only the first run, which died out at once, had been read."""
    said = figure_facts.curve_facts(_data(*_single_runs()))[0]
    who = "one or another of the 4 curves named single runs"
    assert f"{who} is the lowest curve at every one of the 5 points they share" in said
    assert (f"no curve alone is the highest one throughout: {who} at 4, mean model at 2 of the 5 points they share") in said
    assert "the 4 curves named single runs: lowest of any 0 at 2 to 5, highest of any 7 at 4" in said
    assert "mean model is the highest curve" not in said
    each_named = [{**ln, "label": "single runs"} if ln["label"].startswith("_") else ln for ln in _single_runs()]
    assert figure_facts.curve_facts(_data(*each_named)) == [said]


def test_a_line_in_another_look_is_no_run_of_the_named_curve() -> None:
    """The thin pale starts behind a bold "best so far" are not its runs, though their colour is the same; a reader sees
    them, so the order of the curves counts them, or is not said where they cannot be compared."""
    best = _drawn("best so far", [9, 8, 7, 6, 5], width=2.2)
    starts = [_drawn(f"_child{i}", [9 + i, 7, 9, 9, 9], width=0.9, alpha=0.4) for i in range(1, 3)]
    other = _drawn("target", [8] * 5, color="#cc0000")
    said = figure_facts.curve_facts(_data(best, *starts, other))[0]
    assert "best so far: lowest 5 at 5, highest 9 at 1" in said and "curves named" not in said
    assert ("no curve alone is the lowest one throughout: best so far at 3, target at 1, "
            "one or another of the 2 curves the legend does not name at 1") in said
    assert "best so far is the lowest curve at every one" in figure_facts.curve_facts(_data(
        best, _drawn("target", [9] * 5, color="#cc0000")))[0]
    elsewhere = figure_facts.curve_facts(_data(best, _drawn("_child9", [1, 1], x=(1, 5), width=0.5), other))[0]
    assert "they share" not in elsewhere and "best so far: lowest 5 at 5" in elsewhere


def test_several_curves_without_a_name_are_not_told_as_one() -> None:
    """Runs drawn with no name around a named mean: "a curve the legend does not name is the lowest" and the same words for the
    highest read as one curve that is both."""
    pale = [_drawn(f"_child{i}", y, width=0.6, alpha=0.4) for i, y in ((1, [1, 1, 1, 1, 1]), (2, [9, 9, 9, 9, 9]))]
    mean = _drawn("mean of runs", [5, 5, 6, 5, 5], width=2.5)
    said = figure_facts.curve_facts(_data(*pale, mean))[0]
    for word in ("lowest", "highest"):
        assert f"one or another of the 2 curves the legend does not name is the {word} curve at every one of the 5 points" in said
    assert "a curve the legend does not name is the lowest curve" in figure_facts.curve_facts(_data(pale[0], mean))[0]


def test_marks_drawn_one_by_one_under_one_name_are_one_curve() -> None:
    marks = [_drawn("batch" if i == 1 else f"_child{i}", [i * i], x=(i,), style="None", marker="o") for i in (1, 2, 4)]
    assert figure_facts.curve_facts(_data(*marks)) == ['"Yield": batch: lowest 1 at 1, highest 16 at 4']


def test_names_cut_to_the_same_words_are_given_whole() -> None:
    long = "Yield of the first mixer at the highest speed tested, batch "
    said = figure_facts.curve_facts(_data(_drawn(long + "A", [1, 2, 3, 4, 5]), _drawn(long + "B", [2, 3, 4, 5, 6], color="#cc0000")))[0]
    assert f"{long}A is the lowest curve" in said and f"{long}B is the highest curve" in said


def test_how_several_runs_under_one_name_are_drawn_says_how_many() -> None:
    texts = figure_facts.series_drawn({}, {"lines": _single_runs()})[0]
    assert texts == ["single runs: 4 curves under this name, the first a solid line, no markers (5 points)",
                     "mean model: a dashed line, no markers (5 points)"]


def test_a_run_of_a_named_loop_is_no_curve_the_legend_leaves_out(tmp_path: Path) -> None:
    pale = _drawn("_child8", [2] * 5, width=0.5, alpha=0.3)
    for more, count in (((), None), ((pale,), {"count": 1, "drawn": 6})):
        (tmp_path / "f.json").write_text(json.dumps({"axes": [{"series": [{"label": "single runs"}]}]}), encoding="utf-8")
        (tmp_path / "f.seed0.json").write_text(json.dumps({"axes": [{"legend": True, "legend_box": {"x0": 0}, "lines": _single_runs(*more)}]}),
                                               encoding="utf-8")
        assert engine_base._read_figure_records(tmp_path, ["f.png"])["f.png"]["axes"][0].get("unlabelled_curves") == count


def test_scattered_places_are_counted() -> None:
    xs = list(range(1, 21))
    assert "lowest 0 at 10 of the 19 points between 1 and 19" in figure_facts.curve_facts(
        _data(_line("M1", [0 if x % 2 else 1 for x in xs], x=xs)))[0]


def test_the_writer_and_the_claim_check_read_it_and_a_figure_of_one_seed_has_none(tmp_path: Path) -> None:
    folder = tmp_path / figure_facts.RECORDS_DIR
    folder.mkdir(parents=True)
    (folder / "curve.seed0.json").write_text(json.dumps(_data(_line("M1", [9, 2, 2, 2, 8]))), encoding="utf-8")
    state = {"quest_root": str(tmp_path), "figures": ["curve.png"], "figure_records": {"curve.png": {"axes": []}}}
    text = engine_base._figure_list_for_prompt(state)
    assert "M1: lowest 2 at 2 to 4" in text and "counted by FI from every point" in text
    for several in ({"replicate_mean": {"n": 3}}, {"single_seed": 0}):
        assert engine_base._figure_curves_note(state, "curve.png", several) == ""
    assert "counted by FI" not in engine_base._figure_list_for_prompt({**state, "figure_records": {"curve.png": {"single_seed": 0}}})
