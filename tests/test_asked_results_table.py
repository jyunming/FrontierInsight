"""The one table of the results the topic asks for (core/asked_results.py): FI writes it from its own records and puts it in
the paper's results after every write round, so a rewrite of the whole paper can never drop a result the topic asked for.
Neutral made-up study: a decay rate measured per trial at three doses, and a settling limit the analysis works out."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

from core import asked_results
from core import goal_coverage as gc
from core import paper_facts as pf
from core import paper_values as pv
from tests.test_analysis_answers import PROTOCOL, REQ, _cells

FORBIDDEN = ["FI", "record", "records", "recorded", "unconfirmed", "not computed", "QUALITY.md", "check", "checked", "obtained",
             "number removed", "computed value", "frozen", "ledger"]

DRAFT = (
    "# A study of decay\n\n## Abstract\n\nWe measured decay.\n\n## Methods\n\nThree doses were run.\n\n"
    "## Results\n\nThe decay rate at dose 2 was {{v:decay_rate @ dose=2}}.\n\nIt did not change much.\n\n"
    "## Discussion\n\nThe decay is small.\n\n## References\n\n1. A source.\n"
)
REWRITTEN = (
    "# A study of decay\n\n## Abstract\n\nWe measured decay.\n\n## Methods\n\nThree doses were run.\n\n"
    "## Results\n\nThe decay was small at every dose.\n\n## Discussion\n\nThe decay is small.\n\n## References\n\n1. A source.\n"
)


def _quest(tmp_path: Path, answers: dict | None = None, req: dict | None = REQ) -> Path:
    (tmp_path / "raw").mkdir(parents=True, exist_ok=True)
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": _cells()}), encoding="utf-8")
    (tmp_path / ".fi").mkdir(exist_ok=True)
    if req is not None:
        (tmp_path / ".fi" / "topic_requirements.json").write_text(json.dumps(req), encoding="utf-8")
    if answers is not None:
        pv.write_answers(tmp_path, answers, PROTOCOL)
    return tmp_path


def _engine(root: Path):
    from core import engine as E

    me = SimpleNamespace(quest_root=root, fi_dir=root / ".fi", _log=logging.getLogger("t"),
                         config=SimpleNamespace(topic=""))
    me._protocol_block = lambda st: PROTOCOL
    me._paper_records = lambda st: pv.records_of(root, PROTOCOL)
    me._section_tables = lambda st: []  # no search for a best design
    for name in ("_place_blocks", "_write_asked_results", "_write_quality_pointer", "_render_paper_facts", "_with_fi_blocks"):
        if hasattr(E.Engine, name):  # an older tree has no table: the tests then fail on what the paper lacks
            setattr(me, name, getattr(E.Engine, name).__get__(me))
    if not hasattr(me, "_write_asked_results"):
        me._write_asked_results = lambda st: None
    if not hasattr(me, "_write_quality_pointer"):
        me._write_quality_pointer = lambda paper_md=None: None
    return me


def _table(marked: str) -> str:
    return "".join(re.findall(r"<!-- fi:fact-asked_results -->(.*?)<!-- /fi:fact-asked_results -->", marked, re.S))


def _unplaced(root: Path, marked: str) -> list[dict]:
    rec = pv.records_of(root, PROTOCOL)
    return gc.unplaced_answers(REQ, PROTOCOL, rec.fillable(), pv.placed_metrics(marked), sources=rec.mean_sources())


def test_the_table_is_in_the_results_once_with_a_row_for_each_asked_quantity_FI_holds(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    marked = _engine(root)._with_fi_blocks(REWRITTEN, {})
    assert marked.count("<!-- fi:fact-asked_results -->") == 1
    text = pf.without_marks(marked)
    rows = [ln for ln in text.splitlines() if ln.startswith("| ") and "Quantity" not in ln]
    assert len(rows) == 2 and "Decay rate" in rows[0] and "Limit of the settling time (hours)" in rows[1]
    assert "12.35" in rows[1]  # the value FI's key fills, not a typed one
    assert "**Table 1.** The quantities the study set out to determine." in text
    # at the end of the Results, before the Discussion
    assert text.index("The decay was small at every dose.") < text.index("Table 1.") < text.index("## Discussion")


def test_the_table_is_filled_through_the_papers_value_keys_so_the_goal_check_counts_it_placed(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    marked = _engine(root)._with_fi_blocks(REWRITTEN, {})  # the writer placed neither result
    assert pv.placed_metrics(marked) == {"decay_rate", "settling_limit"}
    assert _unplaced(root, marked) == []
    assert _unplaced(root, REWRITTEN) != []  # without the table both are missing


def test_a_rewrite_that_drops_the_table_gets_it_back_and_a_second_round_does_not_repeat_it(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    eng = _engine(root)
    first = eng._with_fi_blocks(DRAFT, {})
    assert first.count("<!-- fi:fact-asked_results -->") == 1
    again = eng._with_fi_blocks(first, {})
    assert again.count("<!-- fi:fact-asked_results -->") == 1 and again == first
    rewritten = eng._with_fi_blocks(REWRITTEN, {})  # a whole rewrite wrote none of it
    assert rewritten.count("<!-- fi:fact-asked_results -->") == 1
    assert _table(rewritten) == _table(first)
    third = eng._with_fi_blocks(pf.to_placeholders(first), {})  # the writer is given the placeholder back and keeps it
    assert third.count("<!-- fi:fact-asked_results -->") == 1 and "{{asked_results}}" not in third


def test_a_quantity_FI_holds_no_value_for_is_no_row_and_no_value_at_all_is_no_table(tmp_path):
    root = _quest(tmp_path)  # the analysis recorded no settling limit
    eng = _engine(root)
    text = pf.without_marks(eng._with_fi_blocks(REWRITTEN, {}))
    assert "Decay rate" in text and "settling" not in text.lower()
    root2 = _quest(tmp_path / "other", req={"quantities": []})
    out = _engine(root2)._with_fi_blocks(REWRITTEN, {})
    assert "asked_results" not in out and not (root2 / '.fi' / 'asked_results.md').exists()
    stale = tmp_path / ".fi" / "asked_results.md"
    assert stale.is_file()
    eng._write_asked_results({})
    assert stale.is_file()  # still asked and held
    (tmp_path / ".fi" / "topic_requirements.json").write_text(json.dumps({"quantities": []}), encoding="utf-8")
    eng._write_asked_results({})
    assert not stale.exists()  # nothing asked any more: the table goes, and with it any copy a draft still carries
    assert "Table 1" not in pf.without_marks(eng._with_fi_blocks(pf.to_placeholders(
        "# T\n\n## Results\n\nx\n\n{{asked_results}}\n\n## Discussion\n\ny\n"), {}))


def test_the_table_says_nothing_about_how_FI_got_the_values(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    text = _table(_engine(root)._with_fi_blocks(REWRITTEN, {}))
    plain = pf.without_marks(text)
    for word in FORBIDDEN:
        flags = 0 if word == "FI" else re.I
        assert not re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", plain, flags), (word, plain)
    assert not re.search(r"\b[a-z]+(?:_[a-z0-9]+)+\b", plain)  # no identifier of the code
    assert "decay_rate" not in plain and "settling_limit" not in plain


def test_the_table_goes_at_the_end_of_the_section_with_most_of_the_results(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    draft = ("# T\n\n## Abstract\n\nDecay {{v:decay_rate @ dose=1}}.\n\n## Results\n\nA {{v:decay_rate @ dose=2}} and "
             "{{v:decay_rate @ dose=3}}.\n\n### Detail\n\nMore.\n\n## Discussion\n\nD.\n")
    text = pf.without_marks(_engine(root)._with_fi_blocks(draft, {}))
    assert text.index("More.") < text.index("**Table 1.**") < text.index("## Discussion")
    # a draft with no key anywhere: before the discussion; with none of those, at the end
    bare = pf.without_marks(_engine(root)._with_fi_blocks("# T\n\n## Intro\n\nx\n\n## Discussion\n\nD.\n", {}))
    assert bare.index("**Table 1.**") < bare.index("## Discussion")
    assert pf.without_marks(_engine(root)._with_fi_blocks("# T\n\nx\n", {})).rstrip().endswith("|")


def test_the_table_number_fits_the_numbered_tables_the_paper_has(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    draft = ("# T\n\n## Methods\n\n**Table 1.** Doses.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n## Results\n\n"
             "{{v:decay_rate @ dose=2}}\n\n**Table 3.** Later.\n\n## Discussion\n\nD.\n")
    text = pf.without_marks(_engine(root)._with_fi_blocks(draft, {}))
    assert "**Table 4.** The quantities the study set out to determine." in text  # 2 is before Table 3: take the next free
    clear = ("# T\n\n## Methods\n\n**Table 1.** Doses.\n\n## Results\n\n{{v:decay_rate @ dose=2}}\n\n## Discussion\n\nD.\n")
    assert "**Table 2.** The quantities" in pf.without_marks(_engine(root)._with_fi_blocks(clear, {}))


def test_the_writer_is_told_the_table_is_added_and_the_list_of_asked_results_stays(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    rec = pv.records_of(root, PROTOCOL)
    asked = gc.asked_answers(REQ, PROTOCOL, rec.fillable())
    block = pv.asked_lines(rec, asked)
    assert "FI adds a table of these quantities to the results section" in block
    assert "need not repeat each number" in block
    assert "`decay_rate`" in block and "`settling_limit`" in block  # the list itself is unchanged


def test_a_value_with_an_interval_shows_it_in_the_table(tmp_path):
    cells = [{"cell": {"dose": d}, "key": f"dose={d}", "planned": 5, "ok": 5, "failed": 0,
              "metrics": {"decay_rate": {"values": [0.1 * d + e for e in (0.01, -0.01, 0.02, -0.02, 0.0)],
                                         "trials": [0, 1, 2, 3, 4], "count": 5, "total": 0.5 * d, "non_finite": 0}}}
             for d in (1, 2, 3)]
    root = _quest(tmp_path)
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    marked = _engine(root)._with_fi_blocks(REWRITTEN, {})
    rows = [ln for ln in pf.without_marks(marked).splitlines() if ln.startswith("| Decay rate")]
    assert len(rows) == 3  # asked at no setting, and it changes along one: a row at each dose, not the first dose alone
    for row in rows:
        assert re.search(r"\(95% CI [\d.]+ to [\d.]+; 5 trials\)", row), row  # plain, no word about the plan or the estimator
    assert pv.placed_metrics(marked) == {"decay_rate"} and _unplaced(root, marked) == []


def _keep_break(root: Path, quantity: str = "decay_rate") -> None:
    from core import result_checks as rc

    (root / "needs").mkdir(exist_ok=True)
    (root / "needs" / rc.RECORD).write_text(json.dumps({rc.KEPT_BREAKS: [{"quantity": quantity, "note": "n"}]}), encoding="utf-8")


CLOSING = "This paper includes values that fell outside the range the study expected (decay rate)."


def test_a_value_beyond_a_bound_the_plan_expected_is_printed_as_it_is_and_the_paper_says_so_once(tmp_path):
    """No mark follows a value in the reader's text, so the table is as plain as for any other quantity, and the check that
    puts a changed value back agrees with it; the paper ends its body with one sentence that names the result."""
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    _keep_break(root)
    eng = _engine(root)
    marked = eng._with_fi_blocks(REWRITTEN, {})
    plain = pf.without_marks(marked)
    assert "unconfirmed" not in plain
    assert plain.count(CLOSING) == 1
    assert "statements" not in plain.lower().split("## references")[0].split("## discussion")[1]
    assert plain.index(CLOSING) < plain.index("## References")
    assert pv.verify_marks(marked, pv.records_of(root, PROTOCOL)).repaired == []
    # a later round (the whole paper written again) has it once, never twice
    again = eng._with_fi_blocks(marked, {})
    assert pf.without_marks(again).count(CLOSING) == 1
    # and the last case gone: no sentence left
    (root / "needs" / "RESULT_CHECK.json").unlink()
    assert "This paper includes" not in pf.without_marks(eng._with_fi_blocks(again, {}))


def test_without_a_value_outside_its_range_the_paper_has_no_closing_sentence(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    assert "This paper includes" not in pf.without_marks(_engine(root)._with_fi_blocks(REWRITTEN, {}))




def test_the_table_is_never_put_in_the_abstract(tmp_path):
    """A draft with one key in its abstract and none in its Results: the table goes to the body, at the end of the results."""
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    draft = ("# T\n\n## Abstract\n\nA {{v:decay_rate @ dose=1}}.\n\n## Methods\n\nM.\n\n## Results\n\nNo number here.\n\n"
             "## Discussion\n\nD.\n")
    text = pf.without_marks(_engine(root)._with_fi_blocks(draft, {}))
    assert text.index("## Results") < text.index("**Table 1.**") < text.index("## Discussion")
    assert "**Table 1.**" not in text.split("## Methods")[0]


def test_a_section_headed_as_the_results_is_preferred_to_one_with_more_keys(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    draft = ("# T\n\n## Methods\n\n{{v:decay_rate @ dose=1}} {{v:decay_rate @ dose=2}} {{v:decay_rate @ dose=3}}.\n\n"
             "## Results\n\n{{v:decay_rate @ dose=2}}.\n\n## Discussion\n\nD.\n")
    text = pf.without_marks(_engine(root)._with_fi_blocks(draft, {}))
    assert text.index("## Results") < text.index("**Table 1.**") < text.index("## Discussion")


ASKED_CASES = {
    "table cell": "# T\n\n## Methods\n\nM.\n\n## Results\n\n| a | b |\n|---|---|\n| x | {{asked_results}} |\n\nR.\n\n## Discussion\n\nD.\n\n## References\n\n1. A.\n",
    "reference list": "# T\n\n## Methods\n\nM.\n\n## Results\n\nR.\n\n## Discussion\n\nD.\n\n## References\n\n1. A. {{asked_results}}\n",
    "twice": "# T\n\n## Methods\n\nM.\n\n## Results\n\nR.\n\n{{asked_results}}\n\n## Discussion\n\nD.\n\n{{asked_results}}\n\n## References\n\n1. A.\n",
}


def test_a_placeholder_of_the_table_anywhere_in_the_draft_gives_one_table_at_the_end_of_the_results(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    for case, draft in ASKED_CASES.items():
        text = pf.without_marks(_engine(root)._with_fi_blocks(draft, {}))
        assert text.count("**Table 1.**") == 1 and "{{asked_results}}" not in text, case
        assert text.index("R.") < text.index("**Table 1.**") < text.index("## Discussion"), case
        assert "A. |" not in text.split("## References")[1], case


def test_the_table_goes_to_the_results_heading_even_when_methods_holds_the_key(tmp_path):
    """The reviewer's input: a key in Methods, none in Results. The table closes the Results, never the Methods."""
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    draft = "# T\n\n## Methods\n\nM {{v:decay_rate @ dose=1}}.\n\n## Results\n\nNo number here.\n\n## Discussion\n\nD.\n"
    text = pf.without_marks(_engine(root)._with_fi_blocks(draft, {}))
    assert text.index("No number here.") < text.index("**Table 1.**") < text.index("## Discussion")
    for heading in ("Introduction", "Background", "Experimental set-up", "Discussion", "Conclusions"):
        other = f"# T\n\n## {heading}\n\nX {{{{v:decay_rate @ dose=1}}}}.\n\n## Findings\n\nF.\n\n## References\n\n1. A.\n"
        got = pf.without_marks(_engine(root)._with_fi_blocks(other, {}))
        assert got.index("F.") < got.index("**Table 1.**") < got.index("## References"), heading


def test_without_a_results_heading_the_section_with_most_keys_among_the_eligible_ones_is_chosen(tmp_path):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    draft = ("# T\n\n## Methods\n\n{{v:decay_rate @ dose=1}} {{v:decay_rate @ dose=2}}.\n\n## Analysis\n\nA {{v:decay_rate @ dose=3}}.\n\n"
             "## Discussion\n\nD.\n")
    text = pf.without_marks(_engine(root)._with_fi_blocks(draft, {}))
    assert text.index("## Analysis") < text.index("**Table 1.**") < text.index("## Discussion")


_MANY = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
         "fourteen")


def test_a_study_of_many_settings_has_its_table_filled_never_printed_as_raw_keys(tmp_path):
    """A key names every axis of the trials (``=all`` for one it pools), so FI's own key for a study of many settings is
    longer than any fixed bound: the table once printed it as raw template text, unfilled and never said to be missing."""
    root = _quest(tmp_path)
    cells = _cells()
    for c in cells:
        c["cell"].update({f"numerical_setting_{w}": 1 for w in _MANY})
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    marked = _engine(root)._with_fi_blocks(REWRITTEN, {})
    keys = re.findall(r"\{\{v:([^{}]*)\}\}", (root / ".fi" / "asked_results.md").read_text(encoding="utf-8"))
    assert keys and all(len(k) > 300 for k in keys)  # the case: FI's own key is long
    text = pf.without_marks(marked)
    assert "{{" not in text and "not recorded" not in text
    row = next(ln for ln in text.splitlines() if ln.startswith("| Decay rate"))
    assert pv.resolve(keys[0], pv.records_of(root, PROTOCOL)).text in row  # the value the record gives, as for any key


# --- a quantity the topic asks at one setting is given at that setting --------------------------------------------------

def _two_settings_protocol(high: object = 3) -> dict:
    return {"metrics": PROTOCOL["metrics"],
            "topic_map": [{"item": "Q1", "by": "metric:decay_rate", "at": {"dose": 1}},
                          {"item": "Q2", "by": "metric:decay_rate", "at": {"dose": high}}]}


_TWO_SETTINGS_REQ = {"quantities": [
    {"name": "decay rate at the low dose", "stated": "the decay rate at the low dose", "main": True},
    {"name": "decay rate at the high dose", "stated": "the decay rate at the high dose", "main": True},
]}


def _rendered(rec, text: str) -> str:
    return re.sub(r"\{\{v:(.*?)\}\}", lambda m: pv.resolve("{{v:" + m.group(1) + "}}", rec).text, text)


def test_an_asked_setting_reaches_the_table(tmp_path):
    from core import asked_results as ar

    root = _quest(tmp_path, req=_TWO_SETTINGS_REQ)
    protocol = _two_settings_protocol()
    rec = pv.records_of(root, protocol)
    asked = gc.asked_answers(_TWO_SETTINGS_REQ, protocol, rec.fillable())
    assert [a["at"] for a in asked] == [{"dose": 1}, {"dose": 3}]
    rows = [ln for ln in _rendered(rec, ar.table(rec, asked, protocol)).splitlines()
            if ln.startswith("| ") and "Quantity" not in ln]
    # one row per setting asked, each that setting's own value; never the mean over the three doses (0.2000)
    assert len(rows) == 2, rows
    assert "| 0.1000 | dose = 1 |" in rows[0] and "| 0.3000 | dose = 3 |" in rows[1], rows
    assert not any("mean over" in r for r in rows)
    # the writer's list gives the same keys
    lines = pv.asked_lines(rec, asked)
    assert "{{v:decay_rate @ dose=1}} -> 0.1000" in lines and "{{v:decay_rate @ dose=3}} -> 0.3000" in lines


def test_an_asked_setting_the_record_does_not_have_is_no_row_never_the_mean(tmp_path):
    from core import asked_results as ar

    root = _quest(tmp_path, req=_TWO_SETTINGS_REQ)
    protocol = _two_settings_protocol(high=7)
    rec = pv.records_of(root, protocol)
    asked = gc.asked_answers(_TWO_SETTINGS_REQ, protocol, rec.fillable())
    table = _rendered(rec, ar.table(rec, asked, protocol))
    rows = [ln for ln in table.splitlines() if ln.startswith("| ") and "Quantity" not in ln]
    assert len(rows) == 1 and "dose = 1" in rows[0] and "0.2000" not in table, table
    assert "dose=7" not in pv.asked_lines(rec, asked) and "dose=all" not in pv.asked_lines(rec, asked)


def test_an_asked_mean_keeps_its_row(tmp_path):
    """No setting asked: the row is what it was (the default key), with or without an explicit empty ``at``."""
    from core import asked_results as ar

    root = _quest(tmp_path, {"settling_limit": 12.3456})
    rec = pv.records_of(root, PROTOCOL)
    before = ar.table(rec, gc.asked_answers(REQ, PROTOCOL, rec.fillable()), PROTOCOL)
    with_empty = {**PROTOCOL, "topic_map": [{**m, "at": {}} for m in PROTOCOL["topic_map"]]}
    assert ar.table(rec, gc.asked_answers(REQ, with_empty, rec.fillable()), with_empty) == before
    assert "{{v:decay_rate:mean_ci @ dose=all}}" in before


def test_a_setting_asked_of_a_value_the_analysis_gives_once_is_no_row(tmp_path):
    """A result the analysis records once for the whole study has no setting, so an `at` on it gives no key and no row
    (never its one value presented as the value at that setting). Step B makes this a "not covered" row with its reason."""
    from core import asked_results as ar

    protocol = {"metrics": PROTOCOL["metrics"],
                "topic_map": [{"item": "Q1", "by": "metric:decay_rate"},
                              {"item": "Q2", "by": "metric:settling_limit", "at": {"dose": 1}}]}
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    rec = pv.records_of(root, protocol)
    asked = gc.asked_answers(REQ, protocol, rec.fillable())
    assert rec.filling_key("settling_limit") is not None and rec.filling_key("settling_limit", {"dose": 1}) is None
    table = ar.table(rec, asked, protocol)
    assert "settling_limit" not in table and "Decay rate" in table
    assert "settling_limit" not in pv.asked_lines(rec, asked)


def test_a_setting_asked_when_the_result_changes_along_another_axis_is_no_row_and_says_why(tmp_path):
    """The rate changes with the temperature the map does not name: FI does not pool over it, so the quantity has no row
    and no line in the writer's list, never the first setting's value, and the key's own reason names the temperature."""
    from core import asked_results as ar

    spec = {(1, 10): [1.0, 1.01, 0.99, 1.0], (1, 20): [5.0, 5.01, 4.99, 5.0],
            (2, 10): [1.1, 1.11, 1.09, 1.1], (2, 20): [5.1, 5.11, 5.09, 5.1]}
    cells = [{"cell": {"dose": d, "temp": t}, "key": f"dose={d},temp={t}", "planned": 4, "ok": 4, "failed": 0,
              "metrics": {"decay_rate": {"values": v, "trials": list(range(4)), "count": 4, "total": sum(v),
                                         "non_finite": 0}}} for (d, t), v in spec.items()]
    root = _quest(tmp_path, req=_TWO_SETTINGS_REQ)
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    protocol = {"metrics": PROTOCOL["metrics"],
                "topic_map": [{"item": "Q2", "by": "metric:decay_rate", "at": {"dose": 2}}]}
    rec = pv.records_of(root, protocol)
    asked = gc.asked_answers(_TWO_SETTINGS_REQ, protocol, rec.fillable())
    assert asked and asked[0]["at"] == {"dose": 2}
    assert ar.table(rec, asked, protocol) == "" and "decay_rate" not in pv.asked_lines(rec, asked)
    assert "changes with temp" in rec.asked_value("decay_rate", {"dose": 2}).hit.reason


def test_two_quantities_asked_at_settings_within_the_tolerance_are_two_rows_at_the_settings_asked(tmp_path):
    """Settings 3e-16, 7e-16 and 9e-16 lie within the absolute tolerance a key's value is matched with: quantities asked
    at 7e-16 and at 9e-16 are two rows, each labelled with the setting asked, never one row at 3e-16."""
    from core import asked_results as ar

    cells = [{"cell": {"spacing": s}, "key": f"spacing={s}", "planned": 2, "ok": 2, "failed": 0,
              "metrics": {"decay_rate": {"values": [i * 10 + 1.0, i * 10 + 1.2]}}}
             for i, s in enumerate((3e-16, 7e-16, 9e-16))]
    rec = pv.from_cells(cells)
    asked = [{"metric": "decay_rate", "at": {"spacing": s}, "name": f"decay rate {n}"} for n, s in (("a", 7e-16), ("b", 9e-16))]
    table = ar.table(rec, asked, {"metrics": PROTOCOL["metrics"]})
    rows = [ln for ln in table.splitlines() if ln.startswith("| ") and "Quantity" not in ln]
    assert len(rows) == 2, table
    assert "spacing = 7e-16" in rows[0] and "spacing = 9e-16" in rows[1], rows
    assert "3e-16" not in table


def test_a_row_of_a_declared_largest_names_the_point_of_its_at_least_value_where_it_is_and_its_own_design():
    from core import asked_results as ar

    # the point (temperature 300, material B) ran at the best design found; the other settings at the starting design
    start = {"at": "start", "why": "the pass did not run", "results": ["peak_yield"]}
    best = {"at": "best", "alternative": {"material": "B"}, "results": ["peak_yield"]}
    values = {(300, "A"): 0.50, (300, "B"): 0.60, (350, "A"): 0.55, (350, "B"): 0.585}
    cells = [{"cell": {"temperature": t, "material": m}, "key": f"temperature={t},material={m}",
              "metrics": {"peak_yield": {"values": [v], "trials": [0]}, "peak_yield_error": {"values": [0.004], "trials": [0]}},
              "design_from": best if (t, m) == (300, "B") else start}
             for (t, m), v in values.items()]
    plan = {"grid": {"temperature": [300, 350], "material": ["A", "B"]},
            "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run", "material"], "estimand": "e", "unit": "u"}]}
    rec = pv.from_cells(cells, plan)
    block = ar.table(rec, [{"metric": "peak_yield", "name": "peak yield"}], plan)
    key = re.search(r"\{\{v:[^}]*\}\}", block).group(0)
    row = next(line for line in block.splitlines() if key in line).replace(key, pv.resolve(key, rec).text)
    # the row as the paper shows it: the label says the rows' designs, the value its point's own design, and the words
    # after the value speak of the other candidates, never of the point
    assert row == ("| peak yield, best design found at 1 setting, starting design at 3 | at least 0.5910 (the largest of 4 "
                   "candidates judged together over the settings; from the candidate at temperature = 300, material = B (the "
                   "best design found), which gives 0.6000; 2 of the 4 candidates are not shown to fall below 0.5910), some "
                   "candidates at the starting design |"), row


# ---- a topic that compares the values of a setting: they are set side by side ------------------------------------------

COMPARING = {**REQ, "factors": [{"name": "kind of coating", "main": True, "compared": True}]}
COATED = {
    "grid": {"coating": ["wax", "resin"], "depth": [1, 2]},
    "metrics": [{"id": "decay_rate", "label": "Decay rate", "role": "result"},
                {"id": "peak_load", "label": "Peak load (N)", "role": "result"},
                {"id": "always_same", "label": "Colour number", "role": "result"},
                {"id": "drift", "label": "Drift of the integrator", "role": "diagnostic"}],
    "topic_map": [{"item": "Q1", "by": "metric:decay_rate"}, {"item": "F1", "by": "setting:coating"}],
}


def _coated(rate=lambda c, d: {"wax": 1.0, "resin": 4.0}[c] + d, wide: bool = True) -> list[dict]:
    def one(coating: str, depth: int) -> dict:
        of = {"decay_rate": rate(coating, depth), "peak_load": {"wax": 20.0, "resin": 35.0}[coating], "always_same": 7.0,
              "drift": 0.001 * depth}
        return {"cell": {"coating": coating, "depth": depth}, "key": f"coating={coating},depth={depth}", "planned": 1, "ok": 1,
                "failed": 0, "metrics": {k: {"values": [v], "trials": [0], "count": 1, "total": v, "non_finite": 0} for k, v in of.items()}}
    return [one(c, d) for c in ("wax", "resin") for d in (1, 2)]


def _compared(cells: list[dict], protocol: dict = COATED) -> str:
    from core import asked_results as ar
    from core import topic_requirements as tr

    rec = pv.from_cells(cells, protocol)
    asked = gc.asked_answers(COMPARING, protocol, rec.fillable())
    return re.sub(r"<!--.*?-->", "", pv.fill(ar.table(rec, asked, protocol, list(tr.compared_axes(COMPARING, {}, protocol))), rec)[0])


def test_the_values_the_topic_compares_stand_side_by_side(tmp_path):
    text = _compared(_coated())
    head, wax, resin = [ln for ln in text.splitlines() if ln.startswith("| ")]
    assert "Decay rate" in head and "Peak load (N)" in head
    assert wax.startswith("| wax | 2 to 3 | 20.00 |") and resin.startswith("| resin | 5 to 6 | 35.00 |")
    assert "Colour number" not in text and "Drift" not in text  # the same at both, and a diagnostic
    assert text.startswith("**Table {n}.** The results for each coating. A range is the smallest to the largest value")
    assert "set out to determine" not in text  # the asked quantity is in the comparison, so it has no second row


def test_a_quantity_the_comparison_does_not_give_keeps_its_row_in_a_second_table(tmp_path):
    from core import asked_results as ar

    rec = pv.from_cells(_coated(), COATED)
    rec.answers["settling_limit"] = 12.3456
    asked = [{"name": "decay rate", "metric": "decay_rate", "at": {}}, {"name": "settling limit", "metric": "settling_limit", "at": {}}]
    block = ar.table(rec, asked, COATED, ["coating"])
    text = ar.numbered(block, "**Table 1.** Settings.\n\nx\n", 30)
    assert text.index("**Table 2.** The results for each coating.") < text.index("**Table 3.** The quantities the study set out")
    assert "settling_limit" in text.split("**Table 3.**")[1] and "{n" not in text
    # a number a later caption holds is not used twice
    later = ar.numbered(block, "x\n**Table 2.** Later.\n", 0)
    assert "**Table 3.**" in later and "**Table 4.**" in later


def test_a_margin_is_said_in_the_caption(tmp_path):
    cells = _coated(rate=lambda c, d: 1.0)
    for c in cells:
        c["metrics"]["decay_rate"].update(values=[1.0, 1.2, 0.9, 1.1], trials=[0, 1, 2, 3], count=4, total=4.2)
        c.update(planned=4, ok=4)
    text = _compared(cells)
    assert "\u00b1" in next(ln for ln in text.splitlines() if ln.startswith("| wax"))
    assert "is the half-width of the 95% confidence interval." in text.splitlines()[0]


def _one(coating: str, depth: int, *rates: float) -> dict:
    return {"cell": {"coating": coating, "depth": depth}, "key": f"coating={coating},depth={depth}", "planned": len(rates),
            "ok": len(rates), "failed": 0, "metrics": {"decay_rate": {
                "values": list(rates), "trials": list(range(len(rates))), "count": len(rates), "total": sum(rates), "non_finite": 0}}}


def test_a_value_run_at_fewer_other_settings_gets_its_range_never_a_mean_of_them(tmp_path):
    cells = [_one("wax", 1, 1.0, 1.1), _one("wax", 2, 3.0, 3.1), *(_one("resin", d, 4.0 * d, 4.0 * d + 0.1) for d in (1, 2, 3))]
    text = _compared(cells)
    assert "| wax | 1.050 to 3.050 |" in text and "| resin | 4.050 to 12.05 |" in text


def test_a_value_a_key_cannot_name_leaves_the_table_of_one_row_per_quantity(tmp_path):
    cells = [_one(c, 1, r, r) for c, r in (("alloy, 6061", 1.0), ("copper", 2.0), ("iron", 3.0))]
    text = _compared(cells)
    assert "for each coating" not in text and "copper" not in text  # never "each" with one of them missing


def test_a_quantity_that_changes_along_another_setting_alone_keeps_a_row_for_each_of_its_values(tmp_path):
    from core import asked_results as ar

    cells = _coated(rate=lambda c, d: 10.0 * d)  # the same for both coatings; the peak load differs between them
    for c in cells:
        c["metrics"]["decay_rate"].update(values=[c["cell"]["depth"] * 10.0, c["cell"]["depth"] * 10.0 + 0.1], trials=[0, 1], count=2)
    rec = pv.from_cells(cells, COATED)
    asked = [{"name": "decay rate", "metric": "decay_rate", "at": {}}]
    text = ar.table(rec, asked, COATED, ["coating"])
    assert "for each coating" in text and "| depth = 1 |" in text and "| depth = 2 |" in text


def test_rounding_noise_is_no_range(tmp_path):
    cells = [_one("wax", 1, 0.3), _one("wax", 2, 0.1 + 0.2), _one("resin", 1, 0.5), _one("resin", 2, 0.5)]
    assert " to " not in _compared(cells).split("|---")[1]


def test_no_comparison_when_nothing_differs_or_the_study_searches_for_a_best_design(tmp_path):
    from core import asked_results as ar

    same = _coated(rate=lambda c, d: float(d))
    for c in same:
        c["metrics"]["peak_load"]["values"] = [1.0]
        c["metrics"]["peak_load"]["total"] = 1.0
    assert "for each coating" not in _compared(same)
    rec = pv.from_cells(_coated(), COATED)
    asked = [{"name": "decay rate", "metric": "decay_rate", "at": {}}]
    assert "for each" not in ar.table(rec, asked, {**COATED, "optimisation": {"variables": {}}}, ["coating"])
    assert "for each" not in ar.table(rec, asked, COATED, [])  # the topic compares nothing


def test_a_quantity_asked_at_one_of_the_values_is_in_the_comparison_and_at_another_setting_is_not(tmp_path):
    from core import asked_results as ar

    rec = pv.from_cells(_coated(), COATED)
    here = [{"name": "decay rate", "metric": "decay_rate", "at": {}}, {"name": "load of wax", "metric": "peak_load", "at": {"coating": "wax"}}]
    assert "set out to determine" not in ar.table(rec, here, COATED, ["coating"])
    deep = [here[0], {"name": "decay rate, deep", "metric": "decay_rate", "at": {"coating": "wax", "depth": 2}}]
    assert "set out to determine" in ar.table(rec, deep, COATED, ["coating"])


def test_values_that_print_as_one_number_are_that_number_in_a_study_without_random_draws(tmp_path):
    """1.0 and 1.0000001 differ, so no mean over them is given; they are one number as the paper writes them, not a gap."""
    from core import asked_results as ar

    cells = [_one("wax", 1, 1.0), _one("wax", 2, 1.0000001), _one("resin", 1, 5.0), _one("resin", 2, 6.0)]
    rec = pv.from_cells(cells, COATED)
    rec.drew = False
    text = _rendered(rec, ar.table(rec, [{"name": "decay rate", "metric": "decay_rate", "at": {}}], COATED, ["coating"]))
    assert "| wax | 1.000 |" in text and "| resin | 5.000 to 6.000 |" in text


def test_a_setting_run_without_one_of_the_axes_is_one_of_the_settings_of_the_range(tmp_path):
    cells = [_one("wax", 1, 1.0, 1.1), _one("wax", 2, 3.0, 3.1), _one("resin", 1, 4.0, 4.1), _one("resin", 2, 8.0, 8.1)]
    for c in cells[1:]:
        c["cell"]["speed"], c["key"] = 5, c["key"] + ",speed=5"  # the first ran without a speed
    text = _compared(cells)
    assert "| wax | 1.050 to 3.050 |" in text and "| resin | 4.050 to 8.050 |" in text


def test_a_result_without_a_label_is_titled_by_its_own_name_never_by_the_question_it_was_listed_under(tmp_path):
    """Before: a column of plain numbers stood under "whether the coating cracks", as if they answered it."""
    from core import asked_results as ar

    metrics = [{k: v for k, v in m.items() if k != "label" or m["id"] != "peak_load"} for m in COATED["metrics"]]
    protocol = {**COATED, "metrics": metrics}
    asked = [{"name": "whether the coating cracks", "metric": "peak_load"}]
    rec = pv.from_cells(_coated(), protocol)
    side_by_side = ar.table(rec, asked, protocol, ["coating"])
    assert "| peak load |" in side_by_side and "cracks" not in side_by_side
    alone = ar.table(rec, asked, protocol)
    assert "peak load" in alone and "cracks" not in alone


def test_the_settings_are_counted_not_the_values_compared_inside_each_run(tmp_path):
    """Before: a study of 4 settings whose sweep has 3 steps said "11 of 12 settings"."""
    cells = []
    for c in _coated():
        for step in (0, 1, 2):
            one = {**c, "cell": {**c["cell"], "step": step}, "key": c["key"] + f",step={step}",
                   "metrics": {k: {**m, "values": list(m["values"]), "trials": [0]} for k, m in c["metrics"].items()}}
            if step == 2 and c["cell"] == {"coating": "wax", "depth": 1}:
                one["metrics"]["decay_rate"].update(values=[], trials=[], count=0, total=0.0, non_finite=1)
            cells.append(one)
    protocol = {**COATED, "in_each_run": {"step": [0, 1, 2]}}
    assert "| wax | 2 to 3 |" in _compared(cells, protocol)
    for c in cells[:3]:
        c["metrics"]["decay_rate"].update(values=[], trials=[], count=0, total=0.0, non_finite=1)
    assert "| wax | 3 (1 of 2 settings) |" in _compared(cells, protocol)


def test_the_one_setting_that_gave_a_number_says_so(tmp_path):
    cells = [_one("wax", 1, 1.0, 1.1), _one("wax", 2, float("nan"), float("nan")), _one("resin", 1, 4.0, 4.1), _one("resin", 2, 8.0, 8.1)]
    cells[1]["metrics"]["decay_rate"].update(values=[], trials=[], count=0, total=0.0, non_finite=2)
    assert "| wax | 1.050 (1 of 2 settings) |" in _compared(cells)


def test_a_setting_without_an_axis_is_said_to_have_none_of_it(tmp_path):
    cells = [_one("wax", 1, 5.0, 5.1), _one("wax", 2, 3.0, 3.1), _one("resin", 1, 1.0, 1.1), _one("resin", 2, 2.0, 2.1)]
    for c in cells[1:]:
        c["cell"]["speed"], c["key"] = 5, c["key"] + ",speed=5"
    rec = pv.from_cells(cells, COATED)
    key = "{{v:decay_rate @ coating=each, depth=each, speed=each | %s}}"
    assert pv.resolve(key % "argmax", rec).text == "at coating = wax, depth = 1, no speed"
    cells[0]["metrics"]["decay_rate"].update(values=[], trials=[], count=0, total=0.0, non_finite=2)
    text = pv.resolve(key % "range", pv.from_cells(cells, COATED)).text
    assert text.endswith("(no number at coating = wax, depth = 1, no speed)"), text


def _t(name, rows="| a | 1 |"):
    return f"**Table {{n}}.** {name}\n\n| s | v |\n|---|---|\n{rows}"


def test_the_body_keeps_the_tables_the_model_named_and_the_supplement_takes_the_others():
    tables = [(3, _t(f"grid {k}")) for k in "abcd"] + [(1, _t("limits")), (0, _t("asked for")), (2, _t("remedies")), (asked_results.ASIDE, _t("checks"))]
    body, more = asked_results.split(tables, ["remedies", "limits", "no such table"])
    assert [asked_results.title_of(t) for t in body] == ["asked for", "remedies"]
    assert [asked_results.title_of(t) for t in more] == ["grid a", "grid b", "grid c", "grid d", "limits", "checks"]
    text = asked_results.for_supplement(more)
    assert "**Table S1.** grid a" in text and "**Table S6.** checks" in text and "{n" not in text
    assert asked_results.pointer(text).endswith("holds grid a (Table S1); grid b (Table S2); "
                                                "grid c (Table S3); grid d (Table S4); limits (Table S5); checks (Table S6).")
    assert asked_results.pointer("") == ""


def test_the_sentence_that_points_to_the_supplement_names_each_table_without_how_to_read_it():
    more = asked_results.for_supplement([
        _t("Drift, step $\\pm$0.5 mm; the columns are Load $a_1$. - is not resolved."),
        _t("Gain, at Part = main, Load = 1.0. n/a: no value."),
        _t("Gain, at Part = side."),
        _t("Shift needed at each load (mm), as the study's own analysis worked it out."),
        _t("Checks of the code before the study ran, against known answers: the number beside the one expected.")])
    assert asked_results.pointer(more).split(") holds ")[1] == (
        "Drift, step $\\pm$0.5 mm (Table S1); Gain (Tables S2, S3); Shift needed at each load (mm) (Table S4); "
        "Checks of the code before the study ran, against known answers (Table S5).")


def _long(name, rows, cell="1"):
    return _t(name, "\n".join(f"| {k} | {cell} |" for k in range(rows)))


def test_the_body_holds_about_a_page_of_tables_and_not_a_number_of_them():
    """Five tables, each a page or half a page long, took four and a half pages of a paper of 17."""
    half = int(asked_results.ROOM * 0.6)
    tables = [(3, _long(f"grid {k}", half)) for k in "abcde"]
    body, more = asked_results.split(tables, [])
    assert [asked_results.title_of(t) for t in body] == ["grid a"] and len(more) == 4
    # The wrapped lines of a cell count: few rows, and still more than a page.
    wrapped = (1, _long("limits", 12, " ".join(["word"] * 120)))
    body, more = asked_results.split([wrapped, *tables], ["limits", "grid c"])
    assert [asked_results.title_of(t) for t in body] == ["grid c"], "one longer than the page goes whole to the supplement"
    assert asked_results.split([wrapped], [])[0] == [] and wrapped[1] in more
    body, _more = asked_results.split([wrapped, *tables], ["limits"])
    assert [asked_results.title_of(t) for t in body] == ["grid a"], "none that was named fits: the next in rank stands"


def _names(tables, chosen=()):
    return [asked_results.title_of(t) for t in asked_results.split(tables, list(chosen))[0]]


def test_the_tables_of_a_search_share_the_one_page_in_one_order_of_importance():
    """The section of a search had a room of its own beside the first table of results, so a paper could hold 1.7 pages of
    tables; and the design variables filled it, so the best value of each alternative, the study's answer, was sent away."""
    A = asked_results
    unit = A.ROOM // 10
    section = [(A.VARIABLES, _long("variables", 3 * unit)), (A.BASELINE, _long("baseline", unit)), (A.ALTERNATIVES, _long("alternatives", 7 * unit))]
    assert _names(section) == ["baseline", "alternatives"], "the answers stand, the design variables give way"
    grids = [(3, _long("grid a", 4 * unit)), (3, _long("grid b", 3 * unit))]
    assert _names([*grids, *section]) == ["grid a", "grid b", "baseline"], "the list does not fit beside the result, a shorter one does"
    small = (A.ALTERNATIVES, _long("alternatives", 3 * unit))
    assert _names([*grids, *section[:2], small]) == ["grid a", "baseline", "alternatives"], "the list comes before a second result"
    assert _names([(0, _t("asked for")), grids[0], *section]) == ["asked for", "grid a", "variables", "baseline"], (
        "a short list of what the topic asks for does not cost the plan's own table its place")
    keyed = [(3, _long("grid a", unit, "{{v}}")), (3, _long("grid b", 6 * unit))]
    body, _more = A.split(keyed, [], lambda t: t.replace("{{v}}", " ".join(["word"] * 120)))
    assert [A.title_of(t) for t in body] == ["grid a"] and "{{v}}" in body[0], "a table is measured as it is printed"
    for high in range(unit, A.ROOM - 3):
        tables = [(3, _long("result", high)), *section]
        body, _more = A.split(tables, [])
        assert {"result", "baseline"} <= {A.title_of(t) for t in body}
        room = 1 + sum(A._pdf_tables.printed_lines(t.partition("\n")[2]) for t in body)  # only the result has its caption there
        assert room <= A.ROOM or len(body) == 2, "past the page only when the two a reader needs are, and then nothing beside them"
    # One longer than the page by itself is in the supplement, named there, and the next in the order stands.
    assert _names([(1, _long("too long", 2 * A.ROOM)), (3, _t("grid a")), section[1]]) == ["grid a", "baseline"]
    assert _names([(3, _t("grid a")), (A.BASELINE, _long("baseline", 2 * A.ROOM))]) == ["grid a"]


def test_a_diagnostic_comes_last_and_stands_when_it_is_named_and_there_is_room():
    A = asked_results
    tables = [(A.ASIDE, _t("drift")), (3, _long("grid a", 20))]
    assert _names(tables) == ["grid a"] and _names(tables, ["drift"]) == ["drift", "grid a"]
    assert _names([tables[0], (3, _long("grid a", A.ROOM))], ["drift"]) == ["grid a"]
    assert _names([*tables, (3, _t("grid b"))], ["drift"]) == ["grid a", "grid b"], "a result comes before it, named or not"


def test_a_table_that_is_no_result_never_takes_the_room_of_one():
    tables = [(asked_results.NEVER, _t("errors")), (asked_results.ASIDE, _t("seconds")), (3, _t("grid a")), (asked_results.ASIDE, _t("checks"))]
    assert [asked_results.title_of(t) for t in asked_results.split(tables, ["errors"])[0]] == ["grid a"]
    assert [asked_results.title_of(t) for t in asked_results.split(tables[:2], ["errors"])[0]] == ["seconds"]


def test_the_table_of_the_asked_results_is_filled_in_the_supplement_when_the_page_has_no_room_for_it(tmp_path, monkeypatch):
    root = _quest(tmp_path, {"settling_limit": 12.3456})
    monkeypatch.setattr(asked_results, "ROOM", 1)
    marked = _engine(root)._with_fi_blocks(REWRITTEN, {})
    more = (root / asked_results.MORE_FILE).read_text(encoding="utf-8")
    assert "| Decay rate" in more and "12.35" in more and "{{" not in more and "<!--" not in more
    assert "holds The quantities the study set out to determine (Table S1)." in _table(marked) and "| Decay rate" not in marked


def _search(tmp_path: Path, count: int):
    """An engine with the plan's result tables and a search over ``count`` alternatives."""
    from core import best_design_report as report
    from core import engine as E
    from tests.test_search_account import _all_searched

    root = _quest(_all_searched(tmp_path, count), {"settling_limit": 12.3456})
    eng = _engine(root)
    eng._search_block = lambda st: {}
    for name in ("_section_tables", "_best_design_section", "_mark_best_design"):
        setattr(eng, name, getattr(E.Engine, name).__get__(eng))
    return root, eng, report


def test_the_section_of_a_search_gives_the_number_of_its_table_in_the_supplement_and_the_writer_is_told(tmp_path):
    root, eng, report = _search(tmp_path, 60)
    paper = eng._with_fi_blocks(eng._mark_best_design({}, REWRITTEN), {})
    more = (root / asked_results.MORE_FILE).read_text(encoding="utf-8")
    assert "**Table S1.** The best value found for each alternative that was searched. " in more
    assert "The table of the best value found for each alternative that was searched is Table S1 of the supplement (`paper/supplement.md`)." in paper
    assert "| widget yield (kg) | Baseline |" in paper and "| Design variable |" in paper and "| L0 |" not in paper
    assert "| Decay rate" in _table(paper) and "Design variable" not in _table(paper)
    note = report.write_note(root)
    assert "in its supplement: the best value found for each alternative that was searched." in note and "design variables, with" not in note
    fits, eng, _report = _search(tmp_path / "small", 8)
    assert "| L0 |" in eng._with_fi_blocks(eng._mark_best_design({}, REWRITTEN), {})
    assert "supplement" not in report.write_note(fits)


def test_the_results_tables_stand_before_the_section_of_a_search_and_not_inside_its_markers(tmp_path):
    """They landed between the section's opening marker and its heading, so the claim check no longer knew the section as
    FI's own text and read all of it as the paper's claims."""
    _root, eng, report = _search(tmp_path, 60)
    paper = eng._with_fi_blocks(eng._mark_best_design({}, REWRITTEN), {})
    assert paper.index("fi:fact-asked_results") < paper.index(report.BEGIN) < paper.index("## Best design found")
    left = report.strip_for_checks(paper, eng._best_design_section({}, paper))
    assert report.BEGIN not in left and "Best design found" not in left and "| Decay rate" in left
    assert eng._with_fi_blocks(paper, {}) == paper


def test_the_pointer_tells_a_moved_table_from_one_of_the_body_by_its_settings():
    more = asked_results.for_supplement([_t("Yield; the columns are Speed, at Guard = off, Load = 0.5. N/a: no value."), _t("Cost, at Guard = off.")])
    body = [_t("Yield; the columns are Speed, at Guard = on, Load = 0.5.")]
    assert asked_results.pointer(more, body).split(") holds ")[1] == "Yield at Guard = off, Load = 0.5 (Table S1); Cost (Table S2)."


def test_the_pointer_keeps_a_title_that_has_a_colon_of_its_own():
    """"Per part: smallest gap, as the study's own analysis ..." was named "Per part", and a merged title lost the other results."""
    more = asked_results.for_supplement([
        _t("Per part: smallest gap, as the study's own analysis worked it out."), _t("Per part: largest load. n/a: no value."),
        _t("Loss: worst case and, with the same number in every cell, Second code; the columns are Speed."),
        _t("Checks of the code, against known answers: the number measured beside the one expected.")])
    assert asked_results.pointer(more).endswith(
        "holds Per part: smallest gap (Table S1); Per part: largest load (Table S2); Loss: worst case and, with the same number in "
        "every cell, Second code (Table S3); Checks of the code, against known answers (Table S4).")


def test_without_a_choice_the_tables_that_answer_stay_and_two_tables_both_stay():
    tables = [(3, _t("grid a")), (3, _t("grid b")), (1, _t("limits")), (0, ""), (2, _t("remedies")), (2, _t("gaps")), (asked_results.ASIDE, _t("checks"))]
    body, more = asked_results.split(tables, [])
    assert [asked_results.title_of(t) for t in body] == ["limits", "remedies"]
    assert [asked_results.title_of(t) for t in more] == ["grid a", "grid b", "gaps", "checks"]
    assert asked_results.split(tables[1:4], ["limits"]) == ([t for _r, t in tables[1:4] if t], [])


def test_the_supplement_opens_with_the_tables_the_body_has_no_room_for(tmp_path):
    from core import supplement

    assert not supplement.anything(tmp_path)
    (tmp_path / ".fi").mkdir()
    (tmp_path / asked_results.MORE_FILE).write_text(asked_results.for_supplement([_t("grid a")]), encoding="utf-8")
    assert supplement.anything(tmp_path)
    said = supplement.text(None, {supplement.MORE: supplement.more_tables(tmp_path)})
    assert "## More tables of the results\n\n**Table S1.** grid a" in said and "page limit" not in said


def test_the_writer_is_told_which_tables_are_in_the_supplement():
    assert asked_results.marked(_t("grid a"), {"grid a"}).startswith("grid a (in the supplement)\n")
    assert asked_results.marked(_t("grid a"), set()).startswith("grid a\n")


def test_a_supplement_with_nothing_left_in_it_goes_and_the_claim_check_reads_its_tables(tmp_path):
    from core import results_by_setting, supplement
    from tests.test_page_limit import _engine, _quiet_log

    eng = _engine(tmp_path)
    _quiet_log(eng)
    more = tmp_path / asked_results.MORE_FILE
    more.parent.mkdir(parents=True, exist_ok=True)
    more.write_text(asked_results.for_supplement([_t("grid a")]), encoding="utf-8")
    paper = tmp_path / "paper" / "paper.md"
    paper.parent.mkdir(exist_ok=True)
    paper.write_text("# A\n\n## Results\n\nText.\n", encoding="utf-8")
    eng._supplement_always({}, paper, None)
    assert "Table S1.** grid a" in (tmp_path / supplement.FILE).read_text(encoding="utf-8")
    assert "Table S1.** grid a" in results_by_setting.claim_note(tmp_path, None)
    more.unlink()
    eng._supplement_always({}, paper, None)
    assert not (tmp_path / supplement.FILE).exists()
