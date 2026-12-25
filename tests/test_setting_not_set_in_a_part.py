"""A part of a study can say that a setting has no value of its own there (``not_set``: it follows from what the part varies,
or plays no role), instead of holding it at a value that is not true. The runs stay the same; what reads the plan says so."""
from __future__ import annotations

import copy

import pytest

from core import asked_tables, engine_base, optimisation_plan, optimise_search, plan, skeleton
from core import topic_requirements as topic

GRID = {"layout": ["even", "fixed width"], "width": [10, 12, 14], "period": [20, 30, 40, 50], "cover": ["none", "thin"]}
WIDTHS = {"name": "widths", "vary": ["width"], "hold": {"layout": "even", "cover": "none"}, "not_set": {"period": "twice the width"}}
PERIODS = {"name": "periods", "vary": ["period", "cover"], "hold": {"layout": "fixed width", "width": 12}}


def _read(*subs, grid=GRID):
    return plan._sub_studies(copy.deepcopy(list(subs)), copy.deepcopy(grid), {})


def test_a_setting_named_in_not_set_needs_no_value_and_the_runs_are_those_of_its_first_value():
    subs, why = _read(WIDTHS, PERIODS)
    assert why is None
    assert subs[0] == {**WIDTHS, "hold": {**WIDTHS["hold"], "period": 20}} and "not_set" not in subs[1]
    again, why = _read(*subs)  # the plan FI wrote reads as itself
    assert why is None and again == subs
    held = [{k: v for k, v in s.items() if k != "not_set"} for s in subs]
    cells = [optimise_search.grid_cells(optimise_search.study_grid({"grid": GRID, "sub_studies": s})) for s in (subs, held)]
    assert cells[0] == cells[1] and len(cells[0]) == 3 + 8


def test_a_value_written_beside_not_set_is_not_read():
    subs, why = _read({**WIDTHS, "hold": {**WIDTHS["hold"], "period": 999}}, PERIODS)
    assert why is None and subs[0]["hold"]["period"] == 20


@pytest.mark.parametrize("not_set, says", [
    ({"height": "none here"}, "not a setting"), ({"width": "none here"}, "both varies"),
    ({"period": ""}, "a few words"), (["period"], "a few words"), ({"period": 40}, "a few words")])
def test_a_not_set_that_does_not_read_is_refused(not_set, says):
    subs, why = _read({**WIDTHS, "hold": {**WIDTHS["hold"], "period": 20}, "not_set": not_set}, PERIODS)
    assert subs is None and says in why


def test_the_refusal_of_a_part_that_says_nothing_of_a_setting_names_the_way_out():
    _subs, why = _read({k: v for k, v in WIDTHS.items() if k != "not_set"}, PERIODS)
    assert "`period`" in why and "`not_set`" in why


def test_a_setting_without_a_value_does_not_count_as_running_that_value():
    alone, why = _read({**WIDTHS}, {**PERIODS, "vary": ["cover"], "hold": {**PERIODS["hold"], "period": 30}})
    assert alone is None and "period" in why


def _protocol(**more):
    subs, why = _read(WIDTHS, PERIODS)
    assert why is None
    return {"grid": copy.deepcopy(GRID), "sub_studies": subs, "metrics": [{"id": "gain"}], **more}


@pytest.mark.parametrize("words,said", [
    ("twice half_width_mm (1:1)", "twice half-width $w$ (1:1)"),
    ("not a setting here: the width is fixed at 38 mm (constants.width_part2) and set", "the width is fixed at 38 mm and set"),
    ("the width is fixed (width_part2)", "the width is fixed"),
    ("the other_name of it, twice (at 5 mm)", "the other_name of it, twice (at 5 mm)"),
])
def test_the_plans_words_on_a_setting_hold_no_name_of_the_code(words, said):
    rec = type("R", (), {"label": lambda self, name: {"half_width_mm": "Half-width $w$ (mm)"}.get(name, name)})()
    assert asked_tables._reader_words(rec, words) == said


def test_a_table_of_the_part_needs_no_value_and_its_caption_says_what_the_setting_is():
    tables, problems = asked_tables.parse(_protocol(tables=[
        {"shows": ["gain"], "rows": ["width"], "at": {"layout": "even", "cover": "none"}},
        {"shows": ["gain"], "rows": ["period"], "at": {"layout": "fixed width", "cover": "none", "width": 12}}]))
    assert problems == [] and [t["not_set"] for t in tables] == [{"period": "twice the width"}, {}]
    assert tables[0]["at"] == {"layout": "even", "cover": "none", "period": 20}
    said, notes = asked_tables._held(type("R", (), {"cells": [], "labels": {}, "metrics": lambda self: {}, "label": lambda self, name: name})(), tables[0], _protocol(), ["cover", "period"])
    assert "= 20" not in said + " ".join(notes) and any("is not set here: twice the width" in n for n in notes)


def test_the_words_of_a_setting_are_never_cut_inside_a_word():
    """A table's note ended "the finer search runs inside a r": the words were cut at a count of characters."""
    said = ("not a setting here: the width is held at 12 (constants.width_of_the_strip) and the finer search for the edge of the "
            "covered range runs inside a run")
    def words(text):
        subs, why = _read({**WIDTHS, "not_set": {"period": text}}, PERIODS)
        assert why is None
        return subs[0]["not_set"]["period"]
    assert words(said) == said
    long = said + ", which " + "goes over every period of the plan " * 6
    assert words(long) == said
    assert words(words(long)) == said
    early = "this part keeps the width: it is not held here" + " and it follows the period of the outer part" * 8
    assert words(early).startswith("this part keeps the width: it is not held here and it follows") and len(words(early)) > 200
    assert words("period " * 60) == ("period " * 34).strip()


def test_a_part_that_gives_the_setting_a_value_and_fits_the_table_leaves_no_words():
    p = {"grid": GRID, "sub_studies": [WIDTHS, {**WIDTHS, "not_set": {}, "hold": {**WIDTHS["hold"], "period": 30}}]}
    assert optimise_search.not_set_words(p, ["width"], {"layout": "even"}) == {}
    assert optimise_search.not_set_words({**p, "sub_studies": [WIDTHS]}, ["width"], {"layout": "even"}) == WIDTHS["not_set"]


def test_two_parts_whose_runs_cannot_be_told_apart_are_refused():
    grid = {k: v for k, v in GRID.items() if k != "layout"}
    bare = [{**s, "hold": {k: v for k, v in s["hold"].items() if k != "layout"}} for s in (WIDTHS, PERIODS)]
    subs, why = _read(*bare, grid=grid)  # width 12 with the period's first value would be a run of both
    assert subs is None and "`widths`" in why and "`periods`" in why and "tells a run" in why
    both = [bare[0], {**bare[0], "name": "again"}, {"name": "covers", "vary": ["cover", "period"], "hold": {"width": 14}}]
    assert "tells a run" in _read(*both, grid=grid)[1]
    alone = [bare[0], {**bare[1], "vary": ["period"], "hold": {"width": 12, "cover": "thin"}}]
    assert _read(*alone, grid=grid)[1] is None  # the cover tells them apart


def test_the_words_leave_with_the_setting():
    subs, _why = _read(WIDTHS, PERIODS)
    assert plan.sub_studies_without(subs, ["period"])[0]["not_set"] == {}
    grid = {k: v for k, v in GRID.items() if k != "period"}
    assert plan._sub_studies(plan.sub_studies_without(subs, ["period"]), grid, {})[1] is None


def test_settings_added_for_the_topic_keep_the_words():
    p = _protocol()
    grid = {**GRID, "load": [1, 2]}
    out = topic.joined_sub_studies(p, grid, [{"name": "loads", "vary": ["load"], "hold": {"layout": "even", "width": 12, "cover": "none"},
                                              "not_set": {"period": "no part", "load": "x", "gone": "y"}}])
    assert out[0]["not_set"] == {"period": "twice the width"} and out[-1]["not_set"] == {"period": "no part"}
    assert plan._sub_studies(out, grid, {})[1] is None


def test_the_code_is_told_never_to_compute_with_the_value():
    design = {"protocol": _protocol()}
    text = skeleton.frame_source(design, stochastic=False)
    assert "# widths: `period` is not set in this part of the study (twice the width)" in text
    compile(text, "simulate.py", "exec")
    bare = copy.deepcopy(design)
    del bare["protocol"]["sub_studies"][0]["not_set"]
    assert "not set in this part" not in skeleton.frame_source(bare, stochastic=False)
