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
             _line("gap", [1, None, 3, 4, 5]), _line("same", [1, 2, 3, 4, 5]), _line("same", [2, 3, 4, 5, 6]),
             _line("folded", [1, 2, 3, 4, 5], x=(1, 1, 2, 3, 4))]
    said = figure_facts.curve_facts(_data(*lines))
    assert said == ['"Yield": gap: lowest 1 at 1, highest 5 at 5']
    assert figure_facts.curve_facts(None) == [] == figure_facts.curve_facts(_data())
    assert figure_facts.curve_facts(_data(_line("M1", [1, 2, 3], x=(0, 1, 2)))) == []  # places of names, not values
    odd = figure_facts.curve_facts(_data(_line("M1", [float("nan"), 1, 2, 3], x=(1, 2, 3, 4.0000001))))
    assert "lowest 1 at 2, highest 3 at 4.0000001" in odd[0]
    assert "M1: flat" in figure_facts.curve_facts(_data(_line("M1", [4] * 5)))[0]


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
