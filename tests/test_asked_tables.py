"""The tables the plan declares (core/asked_tables.py): read and checked against the plan's settings, and built by FI from its
own record. No model is called; the study is a made-up mixer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core import asked_results as ar
from core import asked_tables as at
from core import dependent_map
from core import paper_values as pv

PROTOCOL = {
    "grid": {"mixer": ["M1", "M2"], "speed": [1, 2, 4], "step": [0.1, 0.05]},
    "metrics": [{"id": "yield", "label": "Yield (%)"}, {"id": "clarity", "label": "Clarity"}],
    "labels": {"mixer": "Mixer", "speed": "Speed (rev/s)", "step": "Time step (s)"},
}
TABLE = {"shows": ["yield"], "rows": ["mixer"], "columns": "speed", "at": {"step": 0.05},
         "empty": {"says": "too cloudy to read", "metric": "clarity", "below": 0.1}}


def _cell(mixer: str, speed: int, step: float, value: float | None, clarity: float = 0.9) -> dict:
    metrics = {"yield": {"values": [] if value is None else [value]}, "clarity": {"values": [clarity]}}
    return {"cell": {"mixer": mixer, "speed": speed, "step": step}, "metrics": metrics}


def _records(**over) -> pv.Records:
    cells = [_cell("M1", s, h, 10.0 * s + (h == 0.1)) for s in (1, 2, 4) for h in (0.1, 0.05)]
    cells += [_cell("M2", 1, 0.05, None, 0.02), _cell("M2", 2, 0.05, None, 0.8), _cell("M2", 2, 0.1, 7.0)]
    return pv.from_cells(cells, {**PROTOCOL, **over})


def test_a_declared_table_is_built_from_the_record() -> None:
    made, wrong, shown = at.tables(_records(), {**PROTOCOL, "tables": [TABLE]})
    assert not wrong and shown == {"yield"} and len(made) == 1
    lines = made[0].split("\n")
    assert lines[0].startswith("**Table {n}.** Yield (%); the columns are Speed (rev/s), at Time step (s) = 0.05.")
    assert "– is too cloudy to read: Clarity below 0.1." in lines[0]
    assert "N/a: the run gave no number." in lines[0] and "N/r: not run." in lines[0]
    assert lines[2] == "| Mixer | 1 | 2 | 4 |"
    assert lines[4:] == ["| M1 | 10 | 20 | 40 |", "| M2 | – | n/a | n/r |"]


@pytest.mark.parametrize("change, said", [
    ({"at": {}}, "step takes several values"),
    ({"at": {"step": 0.2}}, "does not take the value 0.2"),
    ({"at": {"step": [0.1, 0.05]}}, "neither a row nor a column"),
    ({"shows": ["speeed"]}, "speeed is not a result"),
    ({"rows": ["stirrer"]}, "stirrer is not a setting"),
    ({"rows": []}, "`rows` names no setting"),
    ({"rows": ["speed"]}, "named twice"),
    ({"empty": {"says": "x", "metric": "nothing", "below": 1}}, "`empty` needs"),
])
def test_a_table_whose_cells_would_not_be_one_setting_is_sent_back(change: dict, said: str) -> None:
    got, wrong = at.parse({**PROTOCOL, "tables": [{**TABLE, **change}]})
    assert not got and any(said in w for w in wrong), wrong


def test_a_cell_that_holds_several_settings_is_never_printed() -> None:
    """The plan's settings changed after the table was declared: the record has a setting the declaration does not hold."""
    rec = pv.from_cells([{**c, "cell": {**c["cell"], "load": load}} for load in (1, 2)
                         for c in [_cell("M1", s, 0.05, 1.0 * s) for s in (1, 2, 4)]], PROTOCOL)
    made, wrong, _shown = at.tables(rec, {**PROTOCOL, "tables": [TABLE]})
    assert not made and "one for each load" in wrong[0]


def test_the_plan_is_asked_for_the_tables_the_commission_names() -> None:
    commission = {"success": [{"condition": "the yield", "verify": "a table, rows the mixers, columns the speeds"},
                              {"condition": "the trend", "verify": "a figure"}, {"condition": "stable", "verify": "every run"}]}
    asked = at.problems(PROTOCOL, commission)
    assert len(asked) == 1 and "rows the mixers" in asked[0] and "a figure" not in asked[0]
    assert at.problems({**PROTOCOL, "tables": [TABLE]}, commission) == []
    assert at.problems({**PROTOCOL, "tables": []}, commission) == [], "the plan's answer that none is of this kind"
    assert at.problems(PROTOCOL) == [], "nobody asked for one"
    assert at.problems({**PROTOCOL, "tables": [{**TABLE, "at": {}}]}, commission)


def test_the_results_side_by_side_and_a_table_too_wide_for_a_line() -> None:
    made, wrong, shown = at.tables(_records(), {**PROTOCOL, "tables": [
        {"shows": ["yield", "clarity"], "rows": ["mixer", "speed"], "columns": None, "at": {"step": 0.05}}]})
    assert not wrong and shown == {"yield", "clarity"} and "| Mixer | Speed (rev/s) | Yield (%) | Clarity |" in made[0]
    names = [f"a_rather_long_name_{k}" for k in range(8)]
    wide = {**PROTOCOL, "grid": {"mixer": ["M1"], "vessel": names}}
    rec = pv.from_cells([{"cell": {"mixer": "M1", "vessel": v}, "metrics": {"yield": {"values": [k + 1.0]}}}
                         for k, v in enumerate(names)], wide)
    made, _w, _s = at.tables(rec, {**wide, "tables": [{"shows": ["yield"], "rows": ["mixer"], "columns": "vessel"}]})
    parts = made[0].split("\n\n")[1:]
    assert len(parts) == 2 and all(p.startswith("| Mixer | a_rather_long") for p in parts)
    assert sum(p.split("\n")[0].count("a_rather") for p in parts) == 8


def test_numbers_of_one_table_have_the_same_decimals() -> None:
    write = at._written([0.939, 0.0089, -0.0192])
    assert [write(v) for v in (0.939, 0.0089, -0.0192, 0.0, -0.0001)] == ["0.939", "0.009", "−0.019", "0.000", "0.000"]
    assert at._written([800.0, 0.0, 20.0])(20.0) == "20"
    many = at._written([1.0, 1e-4, 1e-6, 1e-8])
    assert many(1e-6) != "0.00", "values over several powers of ten keep their figures"


def test_the_tables_are_numbered_on_and_recorded(tmp_path: Path) -> None:
    text = ar.joined(["**Table {n}.** A", "**Table {n}.** B", "**Table {n}.** C\n**Table {n+1}.** D", ""])
    out = ar.numbered(text, "**Table 1.** Settings.\n\nx\n", 30)
    assert [f"Table {k}." in out for k in (2, 3, 4, 5)] == [True] * 4 and "{n" not in out
    at.keep(tmp_path, ["yield"], ["why"])
    assert at.shown(tmp_path) == {"yield"} and at.not_made(tmp_path) == ["why"]
    at.keep(tmp_path, [], [])
    assert not (tmp_path / at.RECORD).exists() and at.shown(tmp_path) == set()


def test_the_writer_is_told_which_tables_come() -> None:
    note = at.writer_note(_records(), {**PROTOCOL, "tables": [TABLE]})
    assert "- Yield (%); the columns are Speed" in note and "{n}" not in note
    assert at.writer_note(_records(), PROTOCOL) == "" and json.dumps(note)


def test_a_caption_asks_for_room_with_its_table_and_nothing_else_does() -> None:
    from generation._tables import caption_with_its_table

    table = "| a | b |\n|---|---|\n| 1 | 2 |"
    out = caption_with_its_table(f"Text.\n\n**Table 1.** What.\n\n{table}\n\n**Table 2.** No table here.\n\nText.\n")
    assert out.count("pagegoal") == 1 and out.index("pagegoal") < out.index("**Table 1.**")
    assert "\\par\\penalty0" in out  # the lines before it go to the page they belong on before the room is measured
    fenced = f"```\n**Table 1.** What.\n\n{table}\n```"
    assert caption_with_its_table(fenced) == fenced


FROM = {"from": "smallest", "rows": ["mixer"], "columns": "speed", "at": {"step": 0.05},
        "conditions": [[{"metric": "yield", "at_least": 15}],
                       [{"metric": "yield", "at_least": 30}, {"metric": "clarity", "at_least": 0.5}]]}


def _swept(values: dict[str, list[tuple[float | None, float]]]) -> pv.Records:
    return pv.from_cells([_cell(m, s, 0.05, y, c) for m, row in values.items() for s, (y, c) in zip((1, 2, 4), row)], PROTOCOL)


def test_the_value_from_which_limits_hold_lies_between_two_sampled_ones() -> None:
    rec = _swept({"M1": [(10, 0.9), (20, 0.9), (40, 0.9)], "M2": [(50, 0.9), (None, 0.1), (60, 0.9)]})
    made, wrong, shown = at.tables(rec, {**PROTOCOL, "tables": [FROM]})
    assert not wrong and not shown and len(made) == 1
    lines = made[0].split("\n")
    assert "The smallest Speed (rev/s) from which the limits hold, at" not in lines[0], "one time step was run: nothing to say"
    assert lines[0].startswith("**Table {n}.** The smallest Speed (rev/s) from which the limits hold.")
    assert "All limits: Yield (%) ≥ 30, Clarity ≥ 0.5." in lines[0] and "(a) Yield (%), (b) Clarity" in lines[0]
    assert lines[2] == "| Mixer | Yield (%) ≥ 15 | All limits |"
    # M2 meets the limits at 1 as well, but not at 2: from 4 on is where they hold at every larger value
    assert lines[4:] == ["| M1 | 1 to 2 | 2 to 4 (a) |", "| M2 | 2 to 4 | 2 to 4 (a, b) |"]


def test_tables_that_differ_only_in_their_limit_are_one_table() -> None:
    """A plan declared one table for each of three limits of one result: three tables under one caption."""
    rec = _swept({"M1": [(10, 0.9), (20, 0.9), (40, 0.9)]})
    one = lambda limit, **other: {**FROM, "conditions": [[{"metric": "yield", "at_least": limit}]], **other}  # noqa: E731
    both = {**FROM, "conditions": [FROM["conditions"][1]]}
    made, wrong, _shown = at.tables(rec, {**PROTOCOL, "tables": [one(15), both, one(5), one(30), one(15)]})
    assert not wrong and len(made) == 1
    assert made[0].split("\n")[2] == "| Mixer | Yield (%) ≥ 5 | Yield (%) ≥ 15 | Yield (%) ≥ 30 | All limits |"
    # another end to start from, other values or more limits than a line takes stay tables of their own
    assert len(at.tables(rec, {**PROTOCOL, "tables": [one(15), one(5, **{"from": "largest"})]})[0]) == 2
    assert len(at.parse({**PROTOCOL, "tables": [one(k) for k in range(1, at.MAX_LIMITS + 2)]})[0]) == 2


@pytest.mark.parametrize("at_1,at_2,error,close", [
    (14.9, 20, 0.2, True),    # misses 15 by less than its error: 1 may hold too
    (10, 15.1, 0.2, True),    # meets 15 by less than its error: 2 may fail
    (10, 20, 0.2, False),
    (14.9, 20, None, False),  # no error known
])
def test_an_edge_decided_within_the_numerical_error_says_so(at_1, at_2, error, close) -> None:
    """A study's edge rested on 1.4998 against a limit of 1.5, with a numerical error of 0.0005; a referee found it."""
    cells = [_cell("M1", s, 0.05, y) for s, y in ((1, at_1), (2, at_2), (4, 40))]
    for c in cells if error else []:
        c["metrics"]["yield"]["numerical_error"] = error
    made = at.tables(pv.from_cells(cells, PROTOCOL), {**PROTOCOL, "tables": [FROM]})[0][0]
    assert ("| M1 | 1 to 2, close |" in made) is close and ("| M1 | 1 to 2 |" in made) is not close
    assert ("within its numerical error of its limit" in made) is close
    every = at.tables(pv.from_cells(cells, PROTOCOL), {**PROTOCOL, "tables": [{**FROM, "from": "ranges"}]})[0][0]
    assert ("| M1 | 2 to 4, close |" in every) is close and ("| M1 | 2 to 4 |" in every) is not close
    assert ("within its numerical error of its limit" in every) is close


def test_a_value_with_no_number_is_said_to_count_as_a_limit_not_met() -> None:
    """Without the words a reader takes "2 to 4" for a limit measured to fail at 2, where nothing was measured."""
    note = "Where a result has no number its limit counts as not met."
    blank, full = ({"M1": [(10, 0.9), (y, 0.9), (40, 0.9)], "M2": [(50, 0.9)] * 3} for y in (None, 20))
    assert note in at.tables(_swept(blank), {**PROTOCOL, "tables": [FROM]})[0][0]
    assert note not in at.tables(_swept(full), {**PROTOCOL, "tables": [FROM]})[0][0]


def test_values_with_no_number_at_the_start_of_a_limit_table_are_not_said_to_fail() -> None:
    """A study asked for the largest setting at which a result is still above a limit; the first settings gave no number, and
    the table said "none: they fail at the smallest value sampled" for rows whose result crossed the limit further along."""
    entry = {"from": "largest", "conditions": [[{"metric": "yield", "above": 60}]], "rows": ["mixer"], "columns": "speed"}
    rec, protocol = _band({"M1": [None, None, 70, 50, 40], "M2": [None, 50, 70, 50, 40], "M3": [70, 70, None, 50, 40],
                           "M4": [None] * 5, "M5": [None, 70, 70, 70, 70]})
    lines = at.tables(rec, {**protocol, "tables": [entry]})[0][0].split("\n")
    assert lines[4:] == ["| M1 | 3 to 4; no number at 1 to 2 |", "| M2 | none; no number at 1 |", "| M3 | 2 to 3 |",
                         "| M4 | n/a |", "| M5 | all; no number at 1 |"]
    assert "the run gave no number there, so the entry starts from the next value" in lines[0]
    assert "they hold at p and at every smaller value sampled that has a number, and fail at q" in lines[0]
    assert '"none": they fail at the smallest value sampled that has a number' in lines[0] and "N/a: the run gave no number" in lines[0]


def test_a_setting_the_code_never_read_there_is_not_said_to_be_the_tables() -> None:
    """A part of a study with no use for a setting still holds it at some value; a caption that names it states a condition
    the results do not have."""
    cells = [_cell("M1", s, h, 10.0 * s) for s in (1, 2, 4) for h in (0.1, 0.05)]
    at_005 = [c for c in cells if c["cell"]["step"] == 0.05]

    def captions() -> list[str]:
        return [at.tables(pv.from_cells(cells, PROTOCOL), {**PROTOCOL, "tables": [t]})[0][0].split("\n")[0] for t in (TABLE, FROM)]

    assert all("at Time step (s) = 0.05." in s for s in captions()), "the record says nothing of what was read"
    for c in at_005:
        c["never_read"] = ["step"]
    assert all("Time step" not in s for s in captions())
    # one of the settings behind the tables read it
    note = " Time step (s) = 0.05 applies only at Speed (rev/s) 2; the other results do not use this setting."
    at_005[1]["never_read"] = []
    assert all(note in s and "at Time step" not in s.replace(note, "") for s in captions())
    # the record cannot tell: no field (a failed trial), or a value the analysis worked out, whose script may have used it
    some = " The study was run at Time step (s) = 0.05, a setting some of these results do not use."
    del at_005[1]["never_read"]
    assert all(some in s and "applies only" not in s for s in captions())
    at_005[1]["never_read"] = ["step"]
    at_005[1]["metrics"]["yield"]["derived"] = True
    assert some in captions()[0]


def test_an_interval_is_never_written_as_zero() -> None:
    whole = at._written([10.0, 12.0, 11.0], [0.4])
    assert whole(10.0) == "10.0" and at._half(whole, 0.4) == "0.4"
    large = at._written([1200.0, 1100.0], [0.4])
    assert large(1200.0) == "1200" and at._half(large, 0.4) == "0.4" and at._half(large, 0.0) == "0"
    assert at._written([10.0, 12.0], [])(10.0) == "10"


RATIO = {"grid": {"mixer": ["M1", "M2"], "speed": [1, 2, 4]}, "metrics": [{"id": "ratio", "label": "Ratio"}],
         "labels": {"mixer": "Mixer", "speed": "Speed"}}


def _ratio_table(rows: dict[str, list[list[float]]]) -> tuple[list[list[str]], str]:
    """The cells of the one table of ``ratio`` by mixer and speed, each row of ``rows`` holding the trials at 1, 2 and 4."""
    cells = [{"cell": {"mixer": m, "speed": s}, "metrics": {"ratio": {"values": v}}}
             for m, per in rows.items() for s, v in zip((1, 2, 4), per)]
    rec = pv.from_cells(cells, RATIO)
    made, wrong, _shown = at.tables(rec, {**RATIO, "tables": [{"shows": ["ratio"], "rows": ["mixer"], "columns": "speed", "at": {}}]})
    assert not wrong and len(made) == 1
    return [[c.strip() for c in line.strip("|").split("|")] for line in made[0].split("\n") if line.startswith(("| M1", "| M2"))], made[0]


def test_a_value_with_an_error_is_written_to_the_place_of_its_error() -> None:
    """Values near 1 with errors near 1e-4: the old table printed every cell as 1.00, with its error to a finer place."""
    rows, text = _ratio_table({"M1": [[0.9996, 1.0000, 1.0004], [1.0022] * 3, [0.9961] * 3],
                               "M2": [[1.0001, 1.0003, 1.0002], [1.0010] * 3, [1.0000] * 3]})
    assert rows[0][1] == "1.0000 ± 0.0010" and rows[1][1] == "1.0002 ± 0.0002", rows
    for line in rows:
        for cell in line[1:]:
            if "±" in cell:
                value, error = (x.strip() for x in cell.split("±"))
                assert len(value.split(".")[1]) == len(error.split(".")[1]), cell  # the last place is the same


def test_values_of_a_table_that_differ_are_not_printed_alike() -> None:
    rows, text = _ratio_table({"M1": [[0.9996, 1.0000, 1.0004], [1.0022] * 3, [0.9961] * 3],
                               "M2": [[1.0001, 1.0003, 1.0002], [1.0010] * 3, [1.0000] * 3]})
    plain = [c for line in rows for c in line[1:] if "±" not in c]
    assert plain == ["1.0022", "0.9961", "1.0010", "1.0000"], plain
    # two values equal to rounding noise are one value: no digits are added for them
    rows, _ = _ratio_table({"M1": [[1.0] * 3, [1.0 + 1e-9] * 3, [1.0 - 1e-9] * 3], "M2": [[1.0] * 3] * 3})
    assert {c for line in rows for c in line[1:]} == {"1.00"}, rows


def test_a_table_of_clearly_different_values_keeps_its_digits() -> None:
    """Known negative: every value already prints apart, and an error finer than the table's decimals does not change them."""
    rows, _ = _ratio_table({"M1": [[10.0, 10.5, 9.5], [20.0] * 3, [40.0] * 3], "M2": [[12.34] * 3, [15.2] * 3, [30.0] * 3]})
    assert rows[0][1] == "10.0 ± 1.2", rows
    assert [rows[0][2], rows[0][3], rows[1][1], rows[1][2]] == ["20.0", "40.0", "12.3", "15.2"], rows
    write = at._written([12.34, 15.2], [0.5])
    assert at._cell_text(write, 12.34, 0.5) == "12.3 ± 0.5"
    assert at._cell_text(write, 12.34, None) == "12.3"


def test_a_value_is_written_to_the_place_of_an_error_finer_than_the_tables_decimals() -> None:
    write = at._written([1.0, 0.5], [1e-9])
    assert at._cell_text(write, 0.5, 2e-4) == "0.5000 ± 0.0002"
    assert at._cell_text(write, 1.00012, 2e-5) == "1.00012 ± 0.00002"
    many = at._written([1.0, 1e-4, 1e-6, 1e-8], [2e-4])  # three figures each: the error's place still holds
    assert at._cell_text(many, 0.5, 2e-4) == "0.5000 ± 0.0002"
    assert at._cell_text(many, 1e-8, 2e-4) == many(1e-8) + " ± " + at._half(many, 2e-4), "a value outside the plain range keeps its own form"


@pytest.mark.parametrize("value, half, cell", [
    (1.0000001, 1e-9, "1.00000 ± <1e-5"), (0.4659906018, 3e-11, "0.46599 ± <1e-5"), (0.5, 9.4e-6, "0.50000 ± 0.00001"),
    (0.0, 1e-12, "0.00000 ± <1e-5")])
def test_an_error_far_below_what_a_reader_needs_is_said_to_be_below_the_last_place(value: float, half: float, cell: str) -> None:
    """A table printed ``1.0000000000 ± 1e-11`` in every row of its column."""
    assert at._cell_text(at._written([1.0, 0.5], [1e-9]), value, half) == cell


def test_an_error_far_below_a_value_written_with_three_figures_is_said_the_same_way() -> None:
    many = at._written([1.0, 1e-4, 1e-6, 1e-8], [2e-4])
    assert at._cell_text(many, 0.0123456789, 4e-13) == "0.0123457 ± <1e-7"


def test_values_that_already_print_apart_keep_their_decimals() -> None:
    """Known negative: no two values print alike, and a table whose spread has many steps of its last place is not widened
    because two of its many values lie within one step."""
    write = at._written([10.1, 10.3, 10.9])
    assert [write(v) for v in (10.1, 10.3, 10.9)] == ["10.1", "10.3", "10.9"]
    dense = [round(0.001 * k, 4) for k in range(0, 900, 7)] + [0.3685, 0.368]
    assert at._written(dense)(0.3685) in ("0.368", "0.369"), "a dense table keeps three decimals"
    close = at._written([10.11, 10.13, 10.15])
    assert [close(v) for v in (10.11, 10.13, 10.15)] == ["10.110", "10.130", "10.150"], "a real collision widens it"


def test_the_caption_says_once_why_a_value_has_no_error_only_when_the_table_has_both_kinds() -> None:
    _rows, mixed = _ratio_table({"M1": [[0.9996, 1.0000, 1.0004], [1.0022] * 3, [0.9961] * 3], "M2": [[1.0] * 3] * 3})
    assert mixed.split("\n")[0].count(at.NO_SPREAD[:1].upper() + at.NO_SPREAD[1:]) == 1, mixed
    _rows, none = _ratio_table({"M1": [[1.0] * 3, [2.0] * 3, [3.0] * 3], "M2": [[4.0] * 3] * 3})
    assert "no spread" not in none and "±" not in none
    _rows, every = _ratio_table({"M1": [[0.9996, 1.0000, 1.0004]] * 3, "M2": [[0.9, 1.0, 1.1]] * 3})
    assert "half-width" in every and "no spread" not in every, every


def test_limits_that_hold_everywhere_nowhere_and_from_the_other_side() -> None:
    rec = _swept({"M1": [(20, 0.9), (20, 0.9), (20, 0.9)], "M2": [(50, 0.9), (40, 0.9), (1, 0.9)]})
    one = {**FROM, "conditions": [[{"metric": "yield", "at_least": 15}]]}
    cells = [line.split(" | ")[-1].strip(" |") for line in at.tables(rec, {**PROTOCOL, "tables": [one]})[0][0].split("\n")[4:]]
    assert cells == ["all", "none"]
    text = at.tables(rec, {**PROTOCOL, "tables": [{**one, "from": "largest"}]})[0][0]
    assert "| M2 | 2 to 4 |" in text and "they hold at p and at every smaller value sampled, and fail at q" in text.replace("They", "they")


def test_a_table_read_from_the_end_where_the_limits_fail_is_read_from_the_other_end() -> None:
    # the limits fail at the smallest speed and hold from 2 up: "the largest value from which they hold" would say "none" in
    # every row, so the table is read from the end where they hold, and its caption says which
    rec = _swept({"M1": [(1, 0.9), (20, 0.9), (30, 0.9)], "M2": [(1, 0.9), (1, 0.9), (30, 0.9)]})
    one = {**FROM, "from": "largest", "conditions": [[{"metric": "yield", "at_least": 15}]]}
    text = at.tables(rec, {**PROTOCOL, "tables": [one]})[0][0]
    assert text.split("\n")[0].startswith("**Table {n}.** The smallest Speed (rev/s) from which the limits hold")
    assert text.split("\n")[4:] == ["| M1 | 1 to 2 |", "| M2 | 2 to 4 |"]
    # asked from the end where they hold, it is the same table
    assert at.tables(rec, {**PROTOCOL, "tables": [{**one, "from": "smallest"}]})[0][0] == text


def test_a_table_stays_as_declared_when_the_other_end_says_none_no_less_often() -> None:
    rec = _swept({"M1": [(1, 0.9), (30, 0.9), (1, 0.9)], "M2": [(1, 0.9), (30, 0.9), (1, 0.9)]})
    one = {**FROM, "from": "largest", "conditions": [[{"metric": "yield", "at_least": 15}]]}
    text = at.tables(rec, {**PROTOCOL, "tables": [one]})[0][0]
    assert text.split("\n")[0].startswith("**Table {n}.** The largest Speed (rev/s) from which the limits hold")
    assert text.split("\n")[4:] == ["| M1 | none |", "| M2 | none |"]


def test_a_table_that_says_none_in_a_few_rows_only_is_never_turned_round() -> None:
    rec = _swept({"M1": [(20, 0.9), (20, 0.9), (20, 0.9)], "M2": [(50, 0.9), (40, 0.9), (1, 0.9)]})
    one = {**FROM, "conditions": [[{"metric": "yield", "at_least": 15}]]}
    text = at.tables(rec, {**PROTOCOL, "tables": [one]})[0][0]
    assert "The smallest Speed" in text.split("\n")[0] and text.split("\n")[4:] == ["| M1 | all |", "| M2 | none |"]


@pytest.mark.parametrize("change, said", [
    ({"from": "middle"}, "`from` must be"),
    ({"conditions": []}, "names no condition"),
    ({"conditions": [[{"metric": "yield"}]]}, "`at_least`, `at_most`, `above` or `below`"),
    ({"conditions": [[{"metric": "colour", "at_least": 1}]]}, "a `metric` of the plan"),
    ({"columns": None}, "must name the setting"),
    ({"columns": "mixer", "rows": ["speed"]}, "two or more numbers"),
])
def test_a_from_which_value_table_that_cannot_be_read_is_sent_back(change: dict, said: str) -> None:
    got, wrong = at.parse({**PROTOCOL, "tables": [{**FROM, **change}]})
    assert not got and any(said in w for w in wrong), wrong


SPEEDS = [1, 2, 3, 4, 5]


def _band(values: dict[str, list[float | None]], *, grid: list[int] = SPEEDS) -> tuple[pv.Records, dict]:
    """The yield of each mixer at each speed; a value left out (a shorter list) was not run."""
    protocol = {**PROTOCOL, "grid": {"mixer": list(values), "speed": grid, "step": [0.05]}}
    cells = [_cell(m, s, 0.05, v) for m, vs in values.items() for s, v in zip(grid, vs)]
    return pv.from_cells(cells, protocol), protocol


RANGES = {"from": "ranges", "rows": ["mixer"], "columns": "speed",
          "conditions": [[{"metric": "yield", "at_least": 60}], [{"metric": "yield", "at_least": 10}]]}


def test_every_range_at_which_a_limit_holds_is_given() -> None:
    """A paper said a result was recovered at a few values only; its record held a whole second range it never named."""
    rec, protocol = _band({"M1": [70, 30, 60, 65, 20], "M2": [5, 5, 5, 5, 60]})
    made, wrong, _seen = at.tables(rec, {**protocol, "tables": [RANGES]})
    lines = made[0].split("\n")
    assert not wrong and lines[0].startswith("**Table {n}.** Where along Speed (rev/s) the limits hold.")
    assert "at every value sampled from p to q" in lines[0] and "Sampled at 5 values from 1 to 5." in lines[0]
    assert lines[2] == "| Mixer | Yield (%) ≥ 60 | Yield (%) ≥ 10 |"
    assert lines[4:] == ["| M1 | 1, 3 to 4 | all |", "| M2 | 5 | 5 |"]


def test_a_limit_the_study_gives_as_below_leaves_out_a_result_equal_to_it() -> None:
    """A study asked where a result falls below a limit; its table could only say "at most", and gave wider ranges."""
    rec, protocol = _band({"M1": [70, 60, 40, 60, 70], "M2": [60, 61, 60, 60, 60]})
    entry = {**RANGES, "conditions": [[{"metric": "yield", side: 60}] for side in ("at_most", "below", "above")]}
    made, wrong, _seen = at.tables(rec, {**protocol, "tables": [entry]})
    lines = made[0].split("\n")
    assert not wrong and lines[2] == "| Mixer | Yield (%) ≤ 60 | Yield (%) < 60 | Yield (%) > 60 |"
    assert lines[4:] == ["| M1 | 2 to 4 | 3 | 1, 5 |", "| M2 | 1, 3 to 5 | none | 2 |"]


def test_a_range_is_one_of_the_values_the_row_was_run_at() -> None:
    rec, protocol = _band({"M1": [70, 70, None, 70, 70], "M2": [70, 30]})
    line = at.tables(rec, {**protocol, "tables": [RANGES]})[0][0].split("\n")
    assert line[4:] == ["| M1 | 1 to 2, 4 to 5 | 1 to 2, 4 to 5 |", "| M2 | 1 | all |"]
    assert "a result has no number its limit counts as not met" in line[0] and "not all sampled at the same values" in line[0]


def test_a_flat_minimum_is_a_range_and_not_the_one_value_a_script_picked() -> None:
    rec, protocol = _band({"M1": [90, 20, 20, 20, 50], "M2": [0, 40, None, 40, 40]})
    entry = {"from": "lowest", "shows": ["yield"], "rows": ["mixer"], "columns": "speed"}
    made, wrong, seen = at.tables(rec, {**protocol, "tables": [entry]})
    lines = made[0].split("\n")
    assert not wrong and not seen
    assert lines[0].startswith("**Table {n}.** The lowest value along Speed (rev/s), and every sampled value it is taken at.")
    assert lines[4:] == ["| M1 | 20 at 2 to 4 |", "| M2 | 0 at 1 |"] and "no number are left out" in lines[0]
    assert "| M1 | 90 at 1 |" in at.tables(rec, {**protocol, "tables": [{**entry, "from": "highest"}]})[0][0]


def test_a_value_the_study_has_and_a_row_was_not_run_at_is_said() -> None:
    rec, protocol = _band({"M1": [70, 70, 70, 70]}, grid=[1, 2, 4, 5])
    protocol["grid"]["speed"] = [1, 2, 3, 4, 5]
    made = at.tables(rec, {**protocol, "tables": [RANGES, {"from": "lowest", "shows": ["yield"], "rows": ["mixer"], "columns": "speed"}]})[0]
    assert all("Sampled at 4 of the 5 values from 1 to 5." in t for t in made)
    assert "| M1 | 70 at 1 to 5 |" in made[1] and "every value sampled from p to q" in made[1]


def test_a_tie_of_uncertain_values_keeps_its_interval() -> None:
    rec, protocol = _band({"M1": [90, 20, 20, 50, 60]})
    number = at._number
    at._number = lambda r, m, w: (lambda v: (v[0], {2: 1.0, 3: 3.0}.get(w["speed"]), v[2]))(number(r, m, w))
    try:
        table = at.tables(rec, {**protocol, "tables": [{"from": "lowest", "shows": ["yield"], "rows": ["mixer"], "columns": "speed"}]})[0][0]
    finally:
        at._number = number
    assert "± 3" in table and "confidence interval" in table


def test_many_scattered_values_are_counted() -> None:
    grid = list(range(1, 21))
    rec, protocol = _band({"M1": [70 if s % 2 else 10 for s in grid]}, grid=grid)
    assert "| M1 | 10 of the 19 values sampled between 1 and 19 | all |" in at.tables(rec, {**protocol, "tables": [RANGES]})[0][0]


@pytest.mark.parametrize("entry, said", [
    ({"from": "lowest", "rows": ["mixer"], "columns": "speed"}, "`shows` names no result"),
    ({"from": "lowest", "shows": ["yield"], "rows": ["mixer"], "at": {"speed": 1}}, "`columns` must name"),
    ({"from": "ranges", "rows": ["mixer"], "columns": "speed"}, "names no condition"),
    ({"from": "highest", "shows": ["yield"], "rows": ["speed"], "columns": "mixer"}, "two or more numbers"),
])
def test_a_table_of_ranges_or_extremes_that_cannot_be_read_is_sent_back(entry: dict, said: str) -> None:
    _rec, protocol = _band({})
    got, wrong = at.parse({**protocol, "tables": [entry]})
    assert not got and any(said in w for w in wrong), wrong


def test_the_writer_reads_the_tables_that_are_an_answer_whole() -> None:
    rec, protocol = _band({"M1": [70, 30, 60, 65, 20], "M2": [5, 5, 5, 5, 60]})
    grid = {"shows": ["yield"], "rows": ["mixer"], "columns": "speed"}
    note = at.writer_note(rec, {**protocol, "tables": [grid, RANGES]})
    assert "| M1 | 1, 3 to 4 | all |" in note and "| M1 | 70 |" not in note and "Table {n}" not in note
    assert "whole" not in at.writer_note(rec, {**protocol, "tables": [grid]}) and "is lowest or highest" not in at.writer_note(
        rec, {**protocol, "tables": [grid]})


def test_a_result_a_table_needs_comes_with_the_table() -> None:
    """A plan measured one result and its table showed two: the request took only the table, so no answer could complete it."""
    from core import asked_tables as A

    plan_now = {"metrics": [{"id": "yield", "kind": "mean"}], "derived": [{"id": "loss", "inputs": ["yield"]}, {"id": "gain", "inputs": ["yield"]}]}
    loss = {"id": "loss", "kind": "mean", "estimand": "mass lost", "unit": "g"}
    answer = {"tables": [{"shows": ["yield", "loss"], "rows": ["speed"], "empty": {"says": "none", "metric": "yield", "below": 0}}],
              "metrics": [loss, {"id": "colour", "kind": "mean"}, {"id": "yield", "kind": "largest"}]}
    got = A.with_their_results(plan_now, answer)
    assert got["metrics"] == [{"id": "yield", "kind": "mean"}, loss]  # only what a table names, never a change of the plan's own
    assert [d["id"] for d in got["derived"]] == ["gain"]
    assert A.with_their_results(got, answer) is got
    blank = {"tables": [{"shows": ["loss"], "empty": {"says": "none", "metric": " "}}], "metrics": [{"kind": "mean"}]}
    assert A.with_their_results(plan_now, blank) is plan_now and A.with_their_results(plan_now, {**blank, "metrics": 2}) is plan_now
    assert A.results_named([{"conditions": [[{"metric": "a"}], {"metric": "b"}]}, "x"]) == {"a", "b"}


def test_a_table_of_a_search_reads_the_settings_the_search_keeps_in_its_own_block() -> None:
    """A search has no top-level `grid`: a recorded plan was asked for its table three times in vain, each time told that its
    settings are none."""
    search = {k: v for k, v in PROTOCOL.items() if k != "grid"} | {"tables": [TABLE], "optimisation": {
        "grid": PROTOCOL["grid"], "design_variables": [{"name": "blade", "low": 1, "high": 9}]}}
    assert at.parse(search) == at.parse({**PROTOCOL, "tables": [TABLE]}) and at.parse(search)[0]
    made, wrong, _shown = at.tables(_records(), search)
    assert not wrong and "| M1 | 10 | 20 | 40 |" in made[0]
    assert any("stirrer is not a setting" in w for w in at.parse({**search, "tables": [{**TABLE, "rows": ["stirrer"]}]})[1])


def _sure(roles: dict[str, str], **values: list[float]) -> tuple[pv.Records, dict]:
    """A study of three results at every mixer and speed, two trials each, and a table of each."""
    protocol = {**PROTOCOL, "grid": {"mixer": ["M1", "M2"], "speed": [1, 2]},
                "metrics": [{"id": m, "label": m.title(), "role": roles.get(m, "result")} for m in values]}
    cells = [{"cell": {"mixer": m, "speed": s}, "metrics": {k: {"values": [v * s + d for d in (0.0, 0.1 * v)]} for k, v in values.items()}}
             for m in ("M1", "M2") for s in (1, 2)]
    tables = [{"shows": [m], "rows": ["mixer"], "columns": "speed"} for m in values]
    return pv.from_cells(cells, protocol), {**protocol, "tables": tables}


def test_a_result_with_the_same_numbers_as_another_has_no_table_of_its_own() -> None:
    """One paper printed the smallest value over the repeats beside the best one: the same numbers, in two tables."""
    rec, protocol = _sure({}, best=3.0, lowest=3.0, cost=5.0)
    made, wrong, shown = at.tables(rec, protocol)
    assert not wrong and shown == {"best", "lowest", "cost"}
    assert [t.split(";")[0] for t in made] == ["**Table {n}.** Best and, with the same number in every cell, Lowest", "**Table {n}.** Cost"]
    rec, protocol = _sure({}, best=3.0, lowest=3.0001)
    assert len(at.tables(rec, protocol)[0]) == 2, "a number that differs in one place is another result"


def test_of_tables_with_the_same_numbers_the_result_stands_and_not_the_check_declared_before_it() -> None:
    """The check declared first kept its table and its rank, and the paper's body lost its main result."""
    rec, protocol = _sure({"check": "diagnostic"}, check=3.0, best=3.0, cost=5.0, lowest=3.0)
    tables = at.ranked(rec, protocol)
    assert [(rank, ar.title_of(t).split(";")[0]) for rank, t in tables] == [
        (3, "Best and, with the same number in every cell, Check and Lowest"), (3, "Cost")]
    # Moved to the supplement, it is named in the paper with every result it gives.
    assert "holds Best and, with the same number in every cell, Check and Lowest (Table S1)." in ar.pointer(ar.for_supplement([tables[0][1]]))


def test_only_what_the_plan_ties_to_a_result_as_its_uncertainty_never_stands_in_the_body() -> None:
    """Every diagnostic at the settings of a result with margins was taken for its error: a drift or a disagreement too."""
    rec, protocol = _sure({"drift": "diagnostic", "seconds": "timing"}, best=3.0, drift=0.2, seconds=9.0, error=0.3)
    row = {"answer": "derived", "id": "error", "inputs": ["best"], "what": "its standard error"}
    linked = {**protocol, "dependent_map": dependent_map.apply({}, {}, {}, {"best": row})["dependent_map"]}
    assert [rank for rank, _t in at.ranked(rec, linked)] == [3, ar.ASIDE, ar.ASIDE, ar.NEVER]
    named = [ar.title_of(t) for _r, t in at.ranked(rec, linked)]
    assert [ar.title_of(t).split(";")[0] for t in ar.split(at.ranked(rec, linked), named[1:])[0]] == ["Best", "Drift"]
    # By the plan's word alone: the same name, tied to nothing and declared as a result, is a result.
    assert [rank for rank, _t in at.ranked(rec, protocol)] == [3, ar.ASIDE, ar.ASIDE, 3]


def _picked(values: list[tuple], over: dict | None = None) -> str:
    """A table of a result declared the largest over runs; ``values``: (value, its error, the value it was picked on) of each run."""
    declared = {"id": "yield", "label": "Yield (%)", "kind": "largest", "over": ["run", "design"], "select_by": "trial_yield", **(over or {})}
    cells = [{"key": f"M{k}", "cell": {"mixer": f"M{k}", "speed": 1, "step": 0.05}, "metrics": {
        "yield": {"values": [v[0] for v in values]},
        "yield_error": {"values": [v[1] for v in values]},
        "trial_yield": {"values": [v[2] for v in values]}}} for k in (1, 2)]
    protocol = {**PROTOCOL, "metrics": [declared, {"id": "trial_yield"}]}
    table = {"shows": ["yield"], "rows": ["mixer"], "columns": "speed", "at": {"step": 0.05}}
    made, wrong, _shown = at.tables(pv.from_cells(cells, protocol), {**protocol, "tables": [table]})
    assert not wrong
    return made[0]


def test_a_largest_over_runs_is_the_picked_candidate_and_not_the_mean_of_the_runs() -> None:
    text = _picked([(50.0, 0.5, 51.0), (40.0, 0.5, 60.0), (45.0, 0.5, 52.0)])  # the run picked on its trial gave 40 when measured again
    assert "| M1 | 40.0 ± 1.0 (50.0) |" in text, text  # the mean of the three, 45, is no run's
    assert "not a mean over the runs" in text and "In brackets, a higher value measured for another candidate." in text


def test_a_largest_picked_on_its_own_data_is_a_bound_in_its_table() -> None:
    text = _picked([(50.0, 0.5, 51.0), (40.0, 0.5, 60.0)], {"select_by": None})
    assert "| M1 | ≥ 49.0 |" in text or "| M1 | ≥ 49 |" in text, text
    assert "≥ marks a one-sided 95% bound on the largest of several candidates." in text and "held at its limit" not in text


def test_a_largest_with_no_recorded_error_has_no_value_in_its_table() -> None:
    text = _picked([(50.0, 0.5, 51.0), (40.0, 0.5, 60.0)])
    assert "n/e" not in text
    cell = {"cell": {"mixer": "M1", "speed": 1, "step": 0.05}, "metrics": {"yield": {"values": [50.0, 40.0]}}}
    rec = pv.from_cells([cell], {**PROTOCOL, "metrics": [{"id": "yield", "kind": "largest", "over": ["run"]}]})
    assert at._number(rec, "yield", cell["cell"]) == (None, None, at.NO_ERROR)


def test_what_stands_beside_a_picked_value() -> None:
    capped = {"capped_at": {"max": 100}}
    text = _picked([(100.0, 0.5, 51.0), (40.0, 0.5, 60.0)], capped)
    assert "| M1 | 40.0 ± 1.0 (100.0) |" in text, text  # another candidate at the limit makes no bound of this one
    text = _picked([(1.001, 0.00001, 0.5), (1.0, 0.00001, 0.9)])
    assert "(1.001)" in text, text  # not (1.00): the caption says it is higher
    counted = {"range": {"min": 0, "max": 1, "physical": True}}
    text = _picked([(0, 0.1, 0.2), (0, 0.1, 0.3), (1, 0.1, 0.9), (0, 0.1, 0.1)], counted)
    assert "(1 of 4 runs)" in text, text
    entry = {"value": 1.0, "beyond": [{"value": 1.000000001}], "how": "split"}
    assert at._beside(entry, "1.0000000000", lambda x: f"{x:.2f}") == " (1.000000001)"  # nine digits show it is higher


def test_a_table_of_both_kinds_of_error_names_the_results_with_a_numerical_one() -> None:
    both = [("best", {"numerical": True}), ("yield", {})]
    said = at._after_the_sign(both, ["yield", "best"], str.capitalize)
    assert "95% confidence interval, and for Best the numerical error" in said, said
    assert "confidence" not in at._after_the_sign(both[:1], ["best"], str)
    assert "numerical" not in at._after_the_sign(both[1:], ["yield"], str)


def test_a_largest_of_one_run_with_no_recorded_error_is_given_and_no_best_setting_is_picked() -> None:
    cells = [{"cell": {"mixer": m, "speed": s, "step": 0.05}, "metrics": {"yield": {"values": [v]}}}
             for m, s, v in (("M1", 1, 50.0), ("M1", 2, 51.0), ("M2", 1, 40.0), ("M2", 2, 43.0))]
    protocol = {**PROTOCOL, "metrics": [{"id": "yield", "label": "Yield (%)", "kind": "largest", "over": ["run"]}]}
    table = {"shows": ["yield"], "rows": ["mixer"], "columns": "speed", "at": {"step": 0.05}}

    def made(**more: object) -> str:
        given = {**protocol, "tables": [{**table, **more}]}
        return at.tables(pv.from_cells(cells, protocol), given)[0][0]

    text = made()
    assert "| M1 | 50 | 51 |" in text or "| M1 | 50.0 | 51.0 |" in text, text
    assert "For Yield (%), a value with no ± has no interval: no error above 0 is recorded for it." in text
    made_, why, _seen = at.tables(pv.from_cells(cells, protocol), {**protocol, "tables": [{**table, "from": "highest"}]})
    # which speed gives the largest is a difference no error supports, and the record does hold numbers
    assert not made_ and "which one is the largest or smallest is not known" in why[0] and "holds no number" not in why[0], why


def _largest_along_speed(runs: dict[int, list[float]], errors: dict[int, float] | None = None, **more: object) -> tuple[list[str], list[str]]:
    """The table of the highest yield along the speed, or with ``more`` another one; ``runs``: speed -> the value of each run."""
    cells = [{"cell": {"mixer": "M1", "speed": s}, "metrics": {
        "yield": {"values": vs}, **({"yield_error": {"values": [errors[s]] * len(vs)}} if s in (errors or {}) else {})}} for s, vs in runs.items()]
    plan = {"grid": {"mixer": ["M1"], "speed": [1, 2, 3]},
            "metrics": [{"id": "yield", "label": "Yield (%)", "kind": "largest", "over": ["run"]}],
            "tables": [{"shows": ["yield"], "rows": ["mixer"], "columns": "speed", "at": {}, "from": "highest", **more}]}
    return at.tables(pv.from_cells(cells, plan), plan)[:2]


def test_no_highest_is_named_where_other_settings_have_values_that_cannot_be_judged() -> None:
    """Two runs with no error give a setting no value of its own; the one left was then printed as the highest, below both of them."""
    made, why = _largest_along_speed({1: [50.0], 2: [60.0, 61.0], 3: [70.0, 71.0]})
    assert not made and "no error" not in why[0] and "recorded an error above 0" in why[0], (made, why)
    made, _why = _largest_along_speed({1: [50.0]})  # the only value there is: nothing to pick
    assert "50 at 1" in made[0], made


def test_a_highest_is_picked_among_the_settings_with_an_error_and_the_others_are_said_to_be_left_out() -> None:
    """One value with no error took the whole table away, while the key of the same pick was filled and counted what it left out."""
    made, _why = _largest_along_speed({1: [50.0], 2: [60.0], 3: [70.0]}, {2: 0.2, 3: 0.2})
    assert "| M1 | 70.0 ± 0.4 at 3 |" in made[0], made
    assert "1 value has no recorded error above 0 and is not judged, so it may be higher." in made[0]
    made, _why = _largest_along_speed({1: [50.0], 2: [60.0, 61.0], 3: [70.0]}, {3: 0.2})
    assert "70.0 ± 0.4 at 3" in made[0] and "2 values have no recorded error above 0 and are not judged, so a higher one may be" in made[0]
    made, _why = _largest_along_speed({1: [50.0], 2: [60.0], 3: [70.0]}, {1: 0.2, 2: 0.2, 3: 0.2})
    assert "70.0 ± 0.4 at 3" in made[0] and "not judged" not in made[0]


def test_a_value_with_no_recorded_error_is_explained_once_and_not_as_a_result_that_did_not_vary() -> None:
    plain = {"from": "", "columns": "speed"}
    made, _why = _largest_along_speed({1: [50.0], 2: [60.0]}, {2: 0.2}, **plain)
    assert at.NO_SPREAD not in made[0] and made[0].count("has no interval: no error above 0 is recorded for it.") == 1, made
    limits = {"shows": [], "from": "smallest", "conditions": [[{"metric": "yield", "at_least": 55}]]}
    made, _why = _largest_along_speed({1: [50.0], 2: [60.0]}, **limits)
    assert "no error above 0 is recorded for some values, so how sure an entry is cannot be said" in made[0], made
    made, _why = _largest_along_speed({1: [50.0], 2: [60.0]}, {1: 0.2, 2: 0.2}, **limits)
    assert "how sure an entry is" not in made[0]
