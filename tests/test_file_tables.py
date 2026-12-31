"""The tables a study is asked for whose rows its own code wrote to its files (core/file_tables.py): the model picks the file,
the rows and the columns; FI checks the choice against the file and prints the cells."""
import asyncio
import json
import logging
import re
from types import SimpleNamespace

import pytest

from core import file_tables as F
from core.engine import Engine

PROTOCOL = {"grid": {"speed": [1, 2, 4], "mixer": ["paddle", "anchor"]},
            "metrics": [{"id": "yield_pct", "label": "Yield", "physical_unit": "%", "unit": "one run"}]}
COMMISSION = {"question": "Which mixer?", "success": [
    {"condition": "every gap of the yield curve is listed with its best remedy", "verify": "one row for each gap"}]}
CSV = ("mixer,speed,kind,yield_pct,remedy_width_mm,remedy_fine_mm,works,mesh\n"
       "paddle,1,gap,40.25,2.5,2.5,True,1.0\npaddle,2,edge,55.5,3.0,4.0,False,1.0\nanchor,1,gap,38.0,,,,1.0\n"
       "paddle,1,gap,40.75,2.5,2.5,True,0.5\n")


def _quest(tmp_path, files=None, listed=None):
    files = {"gaps.csv": CSV} if files is None else files
    (tmp_path / "data/results").mkdir(parents=True)
    (tmp_path / ".fi").mkdir()
    for name, text in files.items():
        (tmp_path / "data/results" / name).write_text(text if isinstance(text, str) else json.dumps(text), encoding="utf-8")
    (tmp_path / F.WRITTEN).write_text(json.dumps({f"data/results/{n}": [1, 1] for n in (files if listed is None else listed)}))
    return tmp_path


def _choice(**over):
    return {"sheet": "gaps.csv", "where": {"mesh": ["1.0"]}, "row": ["mixer", "speed"], "caption": "The gaps of the yield curve",
            "columns": [{"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "speed", "name": "Speed", "kind": "number"},
                        {"column": "yield_pct", "name": "anything", "kind": "number"},
                        {"column": "remedy_width_mm", "name": "Width of the remedy", "unit": "mm", "kind": "number"}], **over}


def _build(tmp_path, choice, **files):
    return F.build(choice, F.sheets(_quest(tmp_path, **files)), PROTOCOL, "at speed 4 and mesh 1.0")


def test_the_cells_are_the_file_s_and_the_plan_s_own_names_are_used(tmp_path):
    text, why = _build(tmp_path, _choice())
    assert why == ""
    lines = text.split("\n")
    assert lines[0].startswith("**Table {n}.** The gaps of the yield curve.")
    assert "Only the rows with mesh = 1.0." in lines[0] and "n/a: the study's files give no value." in lines[0]
    assert lines[2] == "| Mixer | Speed | Yield (%) | Width of the remedy (mm) |"
    assert lines[4:] == ["| paddle | 1 | 40.2 | 2.50 |", "| paddle | 2 | 55.5 | 3.00 |", "| anchor | 1 | 38.0 | n/a |"]


@pytest.mark.parametrize("over, said", [
    ({"where": {}}, "two rows have the same mixer, speed"),
    ({"where": {"mesh": ["0.7"]}}, "never takes 0.7"),
    ({"sheet": "other.csv"}, "there is no sheet"),
    ({"row": ["kind"]}, "`row` must name the printed columns"),
    ({"caption": "The 17 gaps"}, "types a number (17)"),
    ({"columns": [{"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "yeild", "name": "Yield", "kind": "number"}]}, "no column yeild"),
    ({"columns": [{"column": "mixer", "name": "Mixer", "kind": "number"}, {"column": "speed", "name": "Speed", "kind": "number"}]},
     "mixer is no column of numbers"),
    ({"columns": [{"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "speed", "name": "Speed", "kind": "flag"}]},
     "speed is no yes-or-no column"),
    ({"row": ["kind", "mixer"], "columns": [{"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "kind", "name": "Where", "kind": "label"}]},
     "the rows are at several values of speed"),
    ({"columns": [{"column": "mixer", "name": "Mixer", "kind": "label", "words": {"paddle": "paddle of 9 cm"}},
                  {"column": "speed", "name": "Speed", "kind": "number"}]}, "types a number (9)"),
    ({"columns": [{"column": "mixer", "name": "Mixer", "kind": "label", "words": {"paddle": "anchor"}},
                  {"column": "speed", "name": "Speed", "kind": "number"}]}, "the same name"),
])
def test_a_choice_that_does_not_fit_the_file_is_refused_with_what_is_wrong(tmp_path, over, said):
    text, why = _build(tmp_path, _choice(**over))
    assert text == "" and said in why


def test_a_unit_stands_only_where_the_code_wrote_it_and_flags_and_names_read_as_words(tmp_path):
    text, why = _build(tmp_path, _choice(columns=[
        {"column": "mixer", "name": "Mixer", "kind": "label", "words": {"paddle": "Paddle mixer"}},
        {"column": "speed", "name": "Speed", "unit": "rpm", "kind": "number"},
        {"column": "works", "name": "The remedy works", "kind": "flag"}]))
    assert why == "" and "| Mixer | Speed | The remedy works |" in text  # "rpm" is in no name of the file
    assert "| Paddle mixer | 1 | yes |" in text and "| Paddle mixer | 2 | no |" in text and "| anchor | 1 | n/a |" in text


def test_a_second_computation_of_the_same_result_is_counted_in_the_caption(tmp_path):
    choice = _choice()
    choice["columns"][3]["also_as"] = ["remedy_fine_mm"]
    text, _why = _build(tmp_path, choice)
    assert "A second computation of Width of the remedy (mm) differs by more than 1% in 1 of 2 rows." in text


def test_a_place_on_the_study_s_grid_is_not_rounded_away():
    """A delivered table printed the half step 37.5 as 38, and the text then named the wrong setting."""
    told = F._told_apart([("mm", [42, 37.5, None, 204]), ("", [-5, 3, 0]), ("%", [40.25, 38, 55.5, 1])])
    assert told[0] == ["42.0", "37.5", "n/a", "204.0"] and told[1] == ["\u22125", "3", "0"] and told[2][0] == "40.2"


def test_unrounded_numbers_beside_words_get_the_figures_of_any_other_column(tmp_path):
    """A column that says "no estimate" in some rows is named a text, and its numbers were printed with 17 digits."""
    csv = ("mixer,speed,gap,by_hand,code\npaddle,1,0.25149822478085104,18.10*,2.0\npaddle,2,no estimate: one run,24.17,2.1234567.8\n"
           "anchor,1,-0.002336860225738424,not run,20261229\nanchor,2,,6.08,3\n")
    text, why = _build(tmp_path, _choice(where={}, sheet="g.csv", columns=[
        {"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "speed", "name": "Speed", "kind": "number"},
        *({"column": c, "name": c.replace("_", " ").capitalize(), "kind": "label"} for c in ("gap", "by_hand", "code"))]), files={"g.csv": csv})
    assert why == "" and text.split("\n")[4:] == [
        "| paddle | 1 | 0.251 | 18.10* | 2 |", "| paddle | 2 | no estimate: one run | 24.17 | 2.1234567.8 |",
        "| anchor | 1 | \u22120.002 | not run | 20261229 |", "| anchor | 2 | n/a | 6.08 | 3 |"]


@pytest.mark.parametrize("held, cell", [
    ("0.19674350162017046, 0.27306999054639064", "0.197, 0.273"), ("[-0.0344437037; -0.01598089930484]", "[\u22120.0344, \u22120.0160]"),
    ("0.99012345678, 0.99023456789", "0.9901, 0.9902"), ("0.12345678912, 0.12345678912", "0.123, 0.123"),
    ("0, 0.15635997697", "0, 0.156"), ("1.2345678901, 123456789", "1.23, 123456789"), ("0.25, 0.5", "0.25, 0.5"), ("20261229, 3", "20261229, 3"),
    ("10.1117/1.3263702, 2.12345678", "10.1117/1.3263702, 2.12345678"), ("ran 0.19674350162017046 s, then stopped",) * 2])
def test_a_list_of_numbers_in_one_cell_gets_the_figures_of_any_other_cell(held, cell):
    """The two ends of an interval stood in one cell as the study's code held them, with 17 digits each."""
    assert F._list_written(held) == cell


def test_an_interval_the_file_keeps_as_a_list_is_a_readable_cell(tmp_path):
    text, why = _build(tmp_path, {"sheet": "g.json", "row": ["mixer"], "caption": "The gap", "columns": [
        {"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "ci", "name": "Interval", "kind": "label"}]},
        files={"g.json": '[{"mixer": "paddle", "ci": [0.19674350162017046, 0.27306999054639064]}, {"mixer": "anchor", "ci": null}]'})
    assert why == "" and text.split("\n")[4:] == ["| paddle | 0.197, 0.273 |", "| anchor | n/a |"]
    named, why = _build(tmp_path / "named", {"sheet": "k.json", "row": ["at"], "caption": "The gap", "columns": [
        {"column": "at", "name": "Place", "kind": "label"}, {"column": "gap", "name": "Gap", "kind": "number"}]},
        files={"k.json": '[{"at": [0.12345678912, 5], "gap": 1}, {"at": [0.12345678913, 5], "gap": 2}]'})
    assert why == "" and "| 0.12345678912, 5 | 1 |" in named and "| 0.12345678913, 5 | 2 |" in named, "what names a row stays whole"


def test_the_two_ends_of_a_narrow_interval_do_not_read_the_same(tmp_path):
    text, why = _build(tmp_path, {
        "sheet": "e.csv", "row": ["mixer"], "caption": "The edges", "columns": [
            {"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "low_mm", "name": "From", "unit": "mm", "kind": "number"},
            {"column": "high_mm", "name": "To", "unit": "mm", "kind": "number"}]},
        files={"e.csv": "mixer,low_mm,high_mm\npaddle,102.832,102.844\nanchor,110.5,112.0\n"})
    assert why == "" and "| paddle | 102.83 | 102.84 |" in text and "| anchor | 110.50 | 112.00 |" in text


def test_the_ends_of_a_very_small_interval_are_never_written_as_zero(tmp_path):
    text, _why = _build(tmp_path, {
        "sheet": "e.csv", "row": ["mixer"], "caption": "The edges", "columns": [
            {"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "low_mm", "name": "From", "unit": "mm", "kind": "number"},
            {"column": "high_mm", "name": "To", "unit": "mm", "kind": "number"}]},
        files={"e.csv": "mixer,low_mm,high_mm\npaddle,1.2311e-10,1.2342e-10\n"})
    assert "| 1.231e\u221210 | 1.234e\u221210 |" in text


def test_a_quoted_line_break_in_a_file_does_not_shift_its_rows(tmp_path):
    q = _quest(tmp_path, {"g.csv": 'gap,note,width\n1,"closes\nby cooling",0.4\n2,open,1.1\n'})
    assert [r["width"] for r in F.sheets(q)[0].rows] == ["0.4", "1.1"]


def test_only_files_the_finished_run_wrote_are_read(tmp_path):
    q = _quest(tmp_path, {"gaps.csv": CSV, "trial_run.csv": CSV}, listed=["gaps.csv"])
    assert [s.name for s in F.sheets(q)] == ["gaps.csv"]
    (q / F.WRITTEN).unlink()
    assert F.sheets(q) == []


def test_records_in_a_json_are_sheets_with_their_settings_as_columns(tmp_path):
    q = _quest(tmp_path, {"s.json": {
        "by_mixer": {"mixer=paddle,speed=1": {"gaps": [{"at": 3, "width": 1}, {"at": 5, "width": 2}], "lowest": 4},
                     "mixer=anchor,speed=1": {"gaps": [], "lowest": 6}},
        "limits": {"strict": {"mixer=paddle": {"low": 1, "high": 2}, "mixer=anchor": {"low": 3, "high": 4}},
                   "loose": {"mixer=paddle": {"low": 1, "high": 2}, "mixer=anchor": {"low": 3, "high": 4}}}}})
    got = {s.name: s.rows for s in F.sheets(q)}
    assert got["s.json: by_mixer"][0] == {"mixer": "paddle", "speed": "1", "lowest": 4}
    assert got["s.json: by_mixer / gaps"] == [{"mixer": "paddle", "speed": "1", "at": 3, "width": 1}, {"mixer": "paddle", "speed": "1", "at": 5, "width": 2}]
    assert got["s.json: limits.strict"] == [{"mixer": "paddle", "low": 1, "high": 2}, {"mixer": "anchor", "low": 3, "high": 4}]


def test_a_list_of_names_is_kept_in_full_an_empty_one_says_none_and_a_curve_is_no_cell(tmp_path):
    names = ["P%d" % i for i in range(5)]
    q = _quest(tmp_path, {"s.json": {"by_mixer": {
        "mixer=paddle": {"holds": ["A", "B"], "fails": names, "curve": [0.5 * i for i in range(60)]},
        "mixer=anchor": {"holds": ["A"], "fails": [], "curve": [0.5 * i for i in range(60)]}}}})
    (sheet,) = F.sheets(q)
    assert [r["fails"] for r in sheet.rows] == ["P0, P1, P2, P3, P4", F.NONE_LISTED]
    assert "curve" not in sheet.columns and "curve" not in F.listing([sheet])
    choice = {"sheet": "s.json: by_mixer", "row": ["mixer"], "caption": "The patterns that fail",
              "columns": [{"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "fails", "name": "Fails at", "kind": "label"}]}
    text, why = F.build(choice, [sheet], PROTOCOL, "")
    assert why == "" and text.split("\n")[4:] == ["| paddle | P0, P1, P2, P3, P4 |", "| anchor | none |"]
    assert "n/a" not in text


def test_a_long_list_of_names_is_counted_and_never_becomes_a_missing_value():
    many = ["N%d" % i for i in range(F._NAMES + 7)]
    cell = F._flat({"names": many})["names"]
    assert cell.startswith("N0, N1") and cell.endswith("N39, and 7 more")
    assert F._flat({"curve": [1.5] * (F._NUMBERS + 1), "short": [1.5, 2]}) == {"short": "1.5, 2"}


def test_every_asked_result_is_somewhere_or_is_said_not_to_be():
    """A real answer said of three results that "the files give these only as curves" and left them out of the paper."""
    asks = {"success": [{"condition": "depth and slope against speed"}, {"condition": "the gaps are listed"}], "failure": [{"condition": "it drifts"}]}

    def left(lines, **more):
        return F.uncovered(F.parse_reply({"lines": lines, **more}), asks, [F.Sheet("curves.csv", ["speed", "slope"], [])], 1, 1)

    listed = {"line": 2, "result": "the gaps", "where": "T1"}
    assert left([{"line": 1, "result": "depth", "where": "F1"}, {"line": "1", "result": "slope", "where": "text"}, listed]) == ([], [])
    assert left([listed]) == (["`lines` has no entry for line 1"], [])  # the failure line needs none
    asked, nowhere = left([{"line": 1, "result": "slope", "where": "G1"}, listed])
    assert "said to be in G1, which is not there" in asked[0] and nowhere == ["slope"]
    assert left([{"line": 1, "result": " ", "where": "none"}, listed])[0] == ["`lines` has no entry for line 1"]
    drift = {"line": 3, "result": "it drifts", "where": "none"}
    assert left([{"line": 1, "result": "slope", "where": "text"}, listed, drift]) == ([], [])
    lacking = {"line": 1, "result": "Slope", "where": "none", "sheet": ""}
    assert left([lacking, listed])[1] == ["Slope"]
    said = {"not_found": [{"line": 1, "asked": "how steep it is", "why": "no file holds it"}]}
    assert left([lacking, listed], **said) == ([], [])
    held, nowhere = left([{**lacking, "sheet": "curves.csv"}, listed], **said)
    assert "the sheet 'curves.csv' holds it: make a figure" in held[0] and nowhere == []
    assert left([{**lacking, "sheet": "curves"}, listed], **said)[0]  # a name without the file's ending is that sheet


def _engine(q, replies):
    calls = []

    async def chat(prompt, node, **_kw):
        calls.append((node, prompt))
        return replies[len(calls) - 1]

    from core.engine_base import _load_prompts

    me = SimpleNamespace(quest_root=q, fi_dir=q / ".fi", _log=logging.getLogger("t"), _chat=chat, _prompts=_load_prompts(),
                         _commissioned=lambda: True, _commission_data=lambda: COMMISSION, _protocol_block=lambda st: PROTOCOL,
                         _paper_records=lambda st: None)
    return me, calls


def test_a_choice_that_fails_is_put_right_once_and_the_answer_is_kept(tmp_path):
    q = _quest(tmp_path)
    lines = [{"line": 1, "result": "the gaps", "where": "N1"}]
    lacking = {"asked": "the cost of each remedy", "why": "no file holds a cost."}
    me, calls = _engine(q, [json.dumps({"lines": lines, "tables": [_choice(where={})], "not_found": [lacking]}),
                            json.dumps({"lines": lines, "tables": [_choice()], "not_found": [lacking]})])
    asyncio.run(Engine._ask_file_tables(me, {}))
    assert [n for n, _p in calls] == ["write.tables"] * 2
    assert "every gap of the yield curve is listed" in calls[0][1] and '### "gaps.csv" (4 rows)' in calls[0][1]
    assert "two rows have the same mixer, speed" in calls[1][1]
    assert len(F.tables(q)) == 1 and F.not_made(q) == ["the cost of each remedy (no file holds a cost)"]
    assert "| paddle | 1 | 40.2 | 2.50 |" in F.writer_note(q) and "| paddle | 1 |" in F.evidence(q)
    asyncio.run(Engine._ask_file_tables(me, {}))
    assert len(calls) == 2  # the files are the same: nothing is asked again
    (q / "data/results/gaps.csv").write_text(CSV.replace("40.25", "41.25"), encoding="utf-8")
    calls.clear()
    asyncio.run(Engine._ask_file_tables(me, {}))
    assert len(calls) == 2 and "| paddle | 1 | 41.2 |" in F.tables(q)[0]


def test_a_second_answer_with_nothing_made_never_takes_the_place_of_the_first(tmp_path):
    q = _quest(tmp_path)
    open_ = [{"line": 1, "result": r, "where": "none"} for r in ("the cost", "the wear")]
    for second in ("not json", json.dumps({"lines": [], "tables": [], "not_found": [{"line": 1, "asked": "the gaps", "why": "none"}]})):
        me, calls = _engine(q, [json.dumps({"lines": open_, "tables": [_choice()]}), second])
        asyncio.run(Engine._ask_file_tables(me, {}))
        assert len(calls) == 2 and len(F.tables(q)) == 1 and F.not_made(q) == ["the cost", "the wear"]
        (q / F.RECORD).unlink()


def test_an_answer_that_cannot_be_read_leaves_no_table_and_says_so(tmp_path):
    q = _quest(tmp_path)
    me, calls = _engine(q, ["no json here", "nor here"])
    asyncio.run(Engine._ask_file_tables(me, {}))
    assert len(calls) == 2 and F.tables(q) == [] and F.not_made(q)


def test_a_study_with_no_result_table_asks_nothing_and_says_so(tmp_path):
    q = _quest(tmp_path, {"one_column.csv": "a\n1\n"})
    me, calls = _engine(q, [])
    asyncio.run(Engine._ask_file_tables(me, {}))
    assert calls == [] and "left no result table" in F.not_made(q)[0]
    me._commissioned = lambda: False
    asyncio.run(Engine._ask_file_tables(me, {}))
    assert calls == [] and not (q / F.RECORD).exists()


def test_the_answer_names_the_tables_of_the_paper_s_body(tmp_path):
    q = _quest(tmp_path)
    have = ["**Table {n}.** Yield at every speed.\n\n| a |", "**Table {n}.** Where the yield falls below its limit.\n\n| a |"]
    answer = F.parse_reply({"tables": [_choice()], "body": ["T2", "N1", "T9", "N4", "x", 3]})
    got = F.body(answer, have, F.sheets(q), PROTOCOL, "at speed 4 and mesh 1.0")
    assert got[0] == "Where the yield falls below its limit." and got[1].startswith("The gaps of the yield curve") and len(got) == 2
    F.keep(q, "x", [], [], got)
    assert F.for_body(q) == got
    r = F.request(F.sheets(q), COMMISSION, PROTOCOL, have)
    against = {**COMMISSION, "failure": [{"condition": "a finer mesh moves a gap", "verify": "the mesh check"}]}
    assert F.asked(against)[-1] == F.AGAINST + "a finer mesh moves a gap (checked by: the mesh check)"
    assert re.search(r"- T1: \(\d+ lines\) \*\*Table \{n\}\.\*\* Yield at every speed\.", r["made_block"]) and r["max_body"] == "2"


def test_what_the_scope_says_is_reported_is_asked_for_too(tmp_path):
    # A paper left out four results its commission's scope asked for, though the study had written each to a file.
    scope = {**COMMISSION, "scope": "One pump at five speeds.\n The leak rate of the empty pump is reported.",
             "failure": [{"condition": "a finer mesh moves a gap", "verify": "the mesh check"}]}
    lines = F.asked(scope)
    assert lines[-2] == F.SCOPE + "One pump at five speeds. The leak rate of the empty pump is reported."
    assert lines[-1].startswith(F.AGAINST) and F.asked({**scope, "scope": " "}) == [x for x in lines if not x.startswith(F.SCOPE)]
    # The answer has to go through that line like the others.
    n = len(lines) - 1
    said = [{"line": i, "result": "r", "where": "text"} for i in range(1, n)]
    out, _ = F.uncovered({"lines": said}, scope, F.sheets(_quest(tmp_path)), 0, 0)
    assert out == [f"`lines` has no entry for line {n}"]


def test_ten_small_results_each_get_their_table_and_what_is_past_the_limit_is_named(tmp_path):
    n = F.MAX_TABLES + 1
    q = _quest(tmp_path, {f"check{i}.csv": f"mixer,leak\npaddle,{i}.5\nanchor,{i}.25\n" for i in range(n)})
    choices = [{"sheet": f"check{i}.csv", "row": ["mixer"], "caption": f"Leak of the empty pump, check {'abcdefghijklmnopq'[i]}",
                "columns": [{"column": "mixer", "name": "Mixer", "kind": "label"}, {"column": "leak", "name": "Leak", "kind": "number"}]}
               for i in range(n)]
    out, wrong = F.made(F.parse_reply({"tables": choices[:10]}), F.sheets(q), PROTOCOL, "")
    assert len(out) == 10 and wrong == []
    out, wrong = F.made(F.parse_reply({"tables": choices}), F.sheets(q), PROTOCOL, "")
    assert len(out) == F.MAX_TABLES and len(wrong) == 1 and f"more than {F.MAX_TABLES} tables" in wrong[0]


def test_one_entry_of_not_found_does_not_stand_for_every_result_of_its_line(tmp_path):
    found = F.sheets(_quest(tmp_path))
    said = [{"line": 1, "result": r, "where": "none"} for r in ("the energy", "the cost")]
    one = {"lines": said, "not_found": [{"line": 1, "asked": "the energy", "why": "no file"}]}
    out, nowhere = F.uncovered(one, COMMISSION, found, 0, 0)
    assert "the cost" in nowhere and out
    both = {**one, "not_found": [*one["not_found"], {"line": 1, "asked": "the cost", "why": "no file"}]}
    assert F.uncovered(both, COMMISSION, found, 0, 0) == ([], [])


def test_the_tables_are_chosen_again_when_the_commission_asks_for_something_else(tmp_path):
    found = F.sheets(_quest(tmp_path))
    assert F.sha(found, [], COMMISSION) == F.sha(found, [], dict(COMMISSION))
    assert F.sha(found, [], COMMISSION) != F.sha(found, [], {**COMMISSION, "scope": "The leak rate is reported."})


def test_a_table_of_the_supplement_is_given_to_the_claim_check_once(tmp_path):
    from core import asked_results, results_by_setting

    q = _quest(tmp_path)
    a, b = (_t.replace("The gaps", name) for _t, name in ((F.build(_choice(), F.sheets(q), PROTOCOL, "")[0], n) for n in ("First gaps", "Second gaps")))
    F.keep(q, "x", [a, b], [])
    (q / asked_results.MORE_FILE).write_text(asked_results.for_supplement([b]), encoding="utf-8")
    note = results_by_setting.claim_note(q, None)
    assert note.count("First gaps of the yield curve") == 1 and note.count("Second gaps of the yield curve") == 1


def test_a_table_at_some_of_the_settings_its_file_has_columns_for_says_which_it_leaves_out(tmp_path):
    row = {"mixer": "M1", "loss_change_at_20_rpm": "0", "loss_change_at_25_rpm": "10", "loss_change_at_30_rpm": "20",
           "loss_change_at_35_rpm": "not mixed", "speed_rpm": "7", "loss_at_v1": "3", "loss_at_v2": "4"}
    sheet = F.Sheet("c.csv", list(row), [row, {**row, "mixer": "M2", "loss_change_at_30_rpm": "5"}])
    column = lambda c, name: {"column": c, "name": name, "kind": "number"}  # noqa: E731
    choice = {"sheet": "c.csv", "row": ["mixer"], "caption": "The change of the loss",
              "columns": [{"column": "mixer", "name": "Mixer", "kind": "label"}, column("loss_change_at_20_rpm", "Loss change at 20 rpm"),
                          column("loss_at_v1", "Loss at the first place")]}
    text, why = F.build(choice, [sheet], {}, "")
    assert not why
    head = text.splitlines()[0]
    assert ("The file also has the column Loss change at 20 rpm with 25, 30 and 35 in place of 20, not printed here; "
            "the numbers there are from 5 to 20 (2 of 6 cells hold none).") in head
    assert head.count("not printed") == 1  # v1 and v2 are names
    choice["columns"] += [column(f"loss_change_at_{n}_rpm", f"Loss change at {n} rpm") for n in (25, 30)]
    choice["columns"].append({"column": "loss_change_at_35_rpm", "name": "Loss change at 35 rpm", "kind": "label"})
    assert "not printed" not in F.build(choice, [sheet], {}, "")[0]


@pytest.mark.parametrize("columns,ids,rows,said", [
    (["loss_at_-10_C", "loss_at_-20_C"], ["loss_at_-10_C"], [{"loss_at_-20_C": 3}], ["the column A (-10 in the file) with -20 in place of -10", "are all 3"]),
    (["at_\u221210_C", "at_\u221220_C"], ["at_\u221210_C"], [{}], ["with \u221220 in place of \u221210"]),
    (["a_1", "a_2", "a_3"], ["a_1"], [{"a_2": 10, "a_3": "missing"}], ["with 2 and 3 in", "are all 10 (1 of 2 cells hold none)"]),
    (["day 5-10", "day 5-20"], ["day 5-10"], [{}], ["with 20 in place of 10, not printed here"]),
    (["a_1", "a_2"], ["a_1"], [{"a_2": 1.00001}, {"a_2": 1.00002}], ["from 1.00001 to 1.00002"]),
    (["a_1", "a_2"], ["a_1"], [{"a_2": 10 ** 400}], ["with 2 in place of 1, not printed here"]),
    (["at_10_t_20", "at_20_t_20", "at_20_t_30"], ["at_10_t_20", "at_20_t_20"], [{}], ["the column B (20 in the file) with 30 in place of 20"]),
])
def test_only_what_the_names_and_the_cells_show_is_said_of_a_column_left_out(columns, ids, rows, said):
    notes = F.not_printed(F.Sheet("c.csv", columns, rows), rows, ids, ["A", "B"][:len(ids)])
    assert len(notes) == 1 and all(x in notes[0] for x in said)
    many = [f"a_{n}" for n in range(1, 30)]
    assert "28 other numbers, from 2 to 29, in place of 1" in F.not_printed(F.Sheet("c.csv", many, [{}]), [{}], ["a_1"], ["A"])[0]


def test_a_difference_of_two_columns_is_zero_where_the_two_are_one_number(tmp_path):
    """Before: 1/3 minus (1 - 1/1.5), worked out by the study's code, was printed as -5.55e-17."""
    model, seen = [0.0, 1 - 1 / 1.5, 1 - 1 / 3.0], [0.05, 1 / 3, 0.7]
    rows = "".join(f"{i},{a!r},{b!r},{a - b!r},{e!r}\n" for i, (a, b, e) in enumerate(zip(seen, model, (2e-17, 5.55e-17, 1e-3)), 1))
    assert "e-17" in rows.split("\n")[1].split(",")[3]
    columns = [{"column": c, "name": n, "kind": "number"} for c, n in (
        ("run", "Run"), ("seen", "Measured share"), ("gap", "Measured minus model"), ("leak", "Mass lost"))]
    text, why = _build(tmp_path, _choice(where={}, row=["run"], columns=columns), files={"gaps.csv": "run,seen,model,gap,leak\n" + rows})
    assert why == ""
    cells = [line.strip("| ").split(" | ") for line in text.split("\n")[4:]]
    assert [c[2] for c in cells] == ["0.0500", "0.0000", "0.0333"]
    # a small number that is no difference of two columns is printed as the file holds it
    assert [c[3] for c in cells] == ["2.00e\u221217", "5.55e\u221217", "0.00100"]


def test_a_small_difference_of_small_numbers_stays():
    from core.paper_values import difference

    assert difference(1 / 3, 1 - 1 / 1.5) == 0.0 and difference(3e-17, 1e-17) == 3e-17 - 1e-17
    assert difference(1.0, 1.0 - 1e-12) == 1.0 - (1.0 - 1e-12)
    sheet = F.Sheet("s", ["a", "b", "d"], [{"a": 3e-17, "b": 1e-17, "d": 2e-17}, {"a": 1.0, "b": 0.5, "d": 0.5}])
    assert F._settled(sheet, "d", sheet.rows) == [2e-17, 0.5]
