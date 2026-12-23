"""A result key FI cannot fill: the plan's reference is found, the writer is told a form that works, and what is still
unfilled when no rewrite round is left is taken out of the paper, listed in QUALITY.md, and never stops the quest."""
from __future__ import annotations

import json
import re
from pathlib import Path

from core import paper_facts as pf
from core import paper_values as pv
from core import quality_report as qr
from core import reference_values as rv

M0 = "(m - floor(pi1*m + 0.5))"


def _protocol(reference_value: str | None = "fdr_bh_ref") -> dict:
    ref = {"formula": f"{M0}/m*alpha", "kind": "value", "note": "pi0 x alpha"}
    if reference_value:
        ref["value"] = reference_value
    return {"grid": {"m": [20, 200], "pi1": [0.05, 0.2]}, "thresholds": {"alpha": 0.05},
            "metrics": [{"id": "fdr_bh", "reference": ref}]}


def _cells(extra: dict | None = None) -> list[dict]:
    out = []
    for m in (20, 200):
        for pi1 in (0.05, 0.2):
            ref = (m - int(pi1 * m + 0.5)) / m * 0.05
            values = [ref * f for f in (0.97, 1.0, 1.03, 0.99, 1.01, 1.0, 0.98, 1.02)]
            metrics = {"fdr_bh": {"values": values}}
            metrics.update(extra or {})
            out.append({"cell": {"m": m, "pi1": pi1}, "key": f"m={m},pi1={pi1}", "planned": 8, "ok": 8, "failed": 0,
                        "metrics": metrics})
    return out


# --- the root cause: a plan names its reference value by a name the trials never return -------------------------------


def test_a_reference_named_by_a_value_the_trials_do_not_return_is_for_the_metric_they_do() -> None:
    computed = rv.compute(_protocol(), [{"m": 20, "pi1": 0.05}], {"fdr_bh"})
    q = computed["quantities"][0]
    assert q["status"] == "computed" and q["value"] == "fdr_bh"
    assert computed["by_setting"][0]["reference"] == 0.95 * 0.05


def test_a_reference_for_a_value_that_is_not_returned_at_all_still_reads_no_reference() -> None:
    computed = rv.compute(_protocol(), [{"m": 20, "pi1": 0.05}], {"something_else"})
    assert computed["quantities"][0]["status"] == "no reference" and computed["by_setting"] == []


def test_a_reference_value_the_trials_do_return_is_unchanged() -> None:
    computed = rv.compute(_protocol(), [{"m": 20, "pi1": 0.05}], {"fdr_bh", "fdr_bh_ref"})
    assert computed["quantities"][0]["value"] == "fdr_bh_ref"


def test_the_key_the_writer_placed_is_filled_from_the_plan_reference() -> None:
    rec = pv.from_cells(_cells(), _protocol())
    got = pv.resolve("fdr_bh:mean @ m=each, pi1=0.2 | vs ref", rec)
    assert got.filled, got.hit and got.hit.reason
    assert got.text.startswith("consistent with the plan's reference")
    assert pv.resolve("fdr_bh:ref @ m=20, pi1=0.05", rec).text == "0.04750"


# --- the reason the writer is sent names a form that works ---------------------------------------------------------------


def test_the_reason_for_a_reference_the_plan_does_not_give_says_what_to_do_instead() -> None:
    cells = _cells()
    for c in cells:  # a value each setting sets is in the record, but it is not offered: whether it is the right one is not FI's guess
        c["metrics"]["m1"] = {"values": [c["cell"]["pi1"] * c["cell"]["m"]] * 4}
    rec = pv.from_cells(cells, {"grid": {"m": [20, 200], "pi1": [0.05, 0.2]}, "metrics": [{"id": "fdr_bh"}]})
    got = pv.resolve("fdr_bh:mean @ m=each, pi1=0.2 | vs ref", rec)
    assert not got.filled
    assert "the plan gives no reference for fdr_bh" in got.hit.reason
    assert "no key can make this comparison" in got.hit.reason and "with no number" in got.hit.reason
    assert "vs m1" not in got.hit.reason


# --- what is still unfilled when no rewrite round is left ------------------------------------------------------------------


def _mark(key: str) -> str:
    return f"<!-- fi:v {{{{v:{key}}}}} -->not recorded<!-- /fi:v -->"


def _filled(key: str, text: str) -> str:
    return f"<!-- fi:v {{{{v:{key}}}}} -->{text}<!-- /fi:v -->"


PAPER = (
    "# Results\n\n"
    "**False discovery rate.** BH sits near its reference line. For pi1=0.2, BH against pi0x0.05 across m: "
    + _mark("fdr_bh:mean @ m=each, pi1=0.2 | vs ref") + ". The headline setting is within tolerance.\n\n"
    "**Unresolved discrepancy at pi1 = 0.** Under the global null, the Bonferroni estimates against their analytic value were "
    + _mark("anyfd_bonf:mean @ m=each, pi1=0 | vs ref") + ". At m=2000 the BH estimate was "
    + _filled("anyfd_bh:mean @ m=2000, pi1=0", "0.0582") + ".\n\n"
    "Both together: " + _filled("a:mean @ m=20", "0.1") + " and " + _mark("b:mean @ m=20") + " in one sentence.\n\n"
    "| setting | value |\n|---|---|\n| m=20 | " + _mark("c:mean @ m=20") + " |\n"
)


def test_a_sentence_that_only_carries_unfilled_keys_is_dropped_and_the_rest_kept() -> None:
    text, taken = pf.take_out_unfilled(PAPER)
    assert "not recorded" not in text and "<!-- fi:v {{v:fdr_bh" not in text and "<!-- fi:v {{v:anyfd_bonf" not in text
    assert "For pi1=0.2, BH against" not in text and "Under the global null" not in text
    # the paragraph's other sentences and its bold run-in heading stay
    assert "BH sits near its reference line. The headline setting is within tolerance." in text
    assert "**Unresolved discrepancy at pi1 = 0.** At m=2000 the BH estimate was" in text
    assert "0.0582" in text


def test_a_key_among_filled_ones_takes_its_whole_sentence_and_a_table_left_with_no_row_goes_whole() -> None:
    """Before: the number was replaced by "[number removed]" and the sentence or the table row stayed around it."""
    text, taken = pf.take_out_unfilled(PAPER)
    assert "Both together" not in text and "in one sentence" not in text and "[number removed]" not in text
    assert "| setting | value |" not in text and "|---|" not in text and "| m=20 |" not in text
    assert "**Unresolved discrepancy at pi1 = 0.** At m=2000 the BH estimate was" in text, "the rest is kept"


def test_a_key_in_a_table_row_takes_that_row_and_the_other_rows_stay() -> None:
    table = ("Intro.\n\n| setting | value |\n|---|---|\n| m=20 | " + _mark("c:mean @ m=20") + " |\n"
             "| m=200 | " + _filled("c:mean @ m=200", "0.4") + " |\n\nAfter.\n")
    text, taken = pf.take_out_unfilled(table)
    assert "| m=20 |" not in text and "| m=200 | " in text and "0.4" in text
    assert "| setting | value |" in text and "|---|---|" in text and "Intro." in text and "After." in text
    assert [t["how"] for t in taken] == ["table row removed"]


def test_a_key_in_a_tables_header_takes_the_whole_table() -> None:
    table = ("Intro.\n\n| setting | " + _mark("c:mean @ m=20") + " |\n|---|---|\n| m=200 | 0.4 |\n\nAfter.\n")
    text, taken = pf.take_out_unfilled(table)
    assert "|" not in text and "Intro." in text and "After." in text
    assert [t["how"] for t in taken] == ["table removed"]


def test_a_key_in_a_list_item_or_a_heading_takes_that_line_only() -> None:
    listed = ("## Results\n\n- first point.\n- the value is " + _mark("c:mean @ m=20") + " here\n- third point.\n\n"
              "### At " + _mark("d:mean @ m=20") + "\n\nText.\n")
    text, taken = pf.take_out_unfilled(listed)
    assert "- first point." in text and "- third point." in text and "the value is" not in text
    assert "### At" not in text and "Text." in text and "## Results" in text
    assert [t["how"] for t in taken] == ["line removed", "line removed"]


def test_what_was_taken_out_is_listed_with_how() -> None:
    _text, taken = pf.take_out_unfilled(PAPER)
    by_key = {t["key"]: t for t in taken}
    assert set(by_key) == {"fdr_bh:mean @ m=each, pi1=0.2 | vs ref", "anyfd_bonf:mean @ m=each, pi1=0 | vs ref",
                           "b:mean @ m=20", "c:mean @ m=20"}
    assert by_key["fdr_bh:mean @ m=each, pi1=0.2 | vs ref"]["how"] == "sentence removed"
    assert by_key["b:mean @ m=20"]["how"] == "sentence removed"
    assert by_key["c:mean @ m=20"]["how"] == "table removed"
    assert "BH against pi0x0.05" in by_key["fdr_bh:mean @ m=each, pi1=0.2 | vs ref"]["sentence"]


def test_a_paper_with_every_key_filled_is_untouched() -> None:
    paper = "A sentence. " + _filled("x:mean @ m=20", "0.3") + " and more.\n"
    text, taken = pf.take_out_unfilled(paper)
    assert text == paper and taken == []


def test_nothing_is_invented_what_remains_has_no_number_that_was_not_there() -> None:
    import re
    text, _ = pf.take_out_unfilled(PAPER)
    digits = lambda s: re.findall(r"\d+(?:\.\d+)?", pv.without_marks(s))  # noqa: E731
    assert set(digits(text)) <= set(digits(PAPER))


def test_the_quality_report_lists_what_was_taken_out(tmp_path: Path) -> None:
    _text, taken = pf.take_out_unfilled(PAPER)
    pf.keep_check(tmp_path, [], pv.without_marks(PAPER), dropped=taken)
    kept = json.loads((tmp_path / pf.RECORD).read_text(encoding="utf-8"))
    assert len(kept["taken_out_values"]) == 4
    lines = qr._paper_record_lines({"paper_check": {"taken_out": kept["taken_out_values"]}})
    joined = "\n".join(lines)
    assert "Values taken out of the paper" in joined and "sentence removed" in joined
    assert "BH against pi0x0.05" in joined


def test_a_figure_statement_FI_could_not_check_goes_the_same_way_as_an_unfilled_value(tmp_path: Path) -> None:
    figure = "<!-- fi:fact-figure-trend-fig1-args73 -->not recorded<!-- /fi:fact-figure-trend-fig1-args73 -->"
    paper = ("![Caption](figures/fig1.png)\n\nThe estimate was " + _mark("a:mean @ m=20") + ". " + figure
             + " Other words stay.\n")
    text, taken = pf.take_out_unfilled(paper)
    assert "not recorded" not in text and "fi:fact-figure" not in text and "Other words stay." in text
    assert [t["how"] for t in taken] == ["sentence removed", "sentence removed"]
    pf.keep_check(tmp_path, [], pv.without_marks(text), dropped=taken)
    kept = json.loads((tmp_path / pf.RECORD).read_text(encoding="utf-8"))
    assert len(kept["taken_out_values"]) == 2 and kept["taken_out_values"][1]["figure"] == "1"


def test_a_key_FI_cannot_read_reads_not_recorded_is_sent_back_and_taken_out_never_printed_raw(tmp_path: Path) -> None:
    from tests.test_analysis_answers import PROTOCOL as NEUTRAL
    from tests.test_analysis_answers import _cells as neutral_cells

    rec = pv.from_cells(neutral_cells(), NEUTRAL)
    paper = ("## Results\n\nThe decay rate at dose 2 was {{v:decay_rate @ dose={2}}}.\n\n"
             "At dose 3 it was {{v:decay_rate @ dose=3}}.\n")
    out = pf.render(paper, tmp_path, records=rec)
    assert "{{" not in pf.without_marks(out.text)
    hits = [v.hit for v in out.values if v.hit]
    assert len(hits) == 1 and "cannot read this key" in hits[0].reason and "dose=(2)" in hits[0].key
    assert pv.resolve("{{v:decay_rate @ dose=3}}", rec).text in out.text  # the key FI can read is still filled
    # a later round reads the marker back as the same key, and it is still not filled with a guess
    again = pf.render(pf.to_placeholders(out.text), tmp_path, records=rec)
    assert [v.hit.key for v in again.values if v.hit] == [hits[0].key] and "{{" not in pf.without_marks(again.text)
    text, taken = pf.take_out_unfilled(again.text)
    assert [t["how"] for t in taken] == ["sentence removed"] and "dose 2" not in text and "At dose 3" in text
    # a key left open ends before the next value FI filled on its line, which stays whole, and stays unfilled a round later
    row = "| a | {{v:decay_rate @ dose=2 | {{v:decay_rate @ dose=3}} |\n"
    out = pf.render(row, tmp_path, records=rec)
    filled = pv.resolve("{{v:decay_rate @ dose=3}}", rec).marked
    assert filled in out.text and pf.without_marks(out.text) == "| a | not recorded " + pv.without_marks(filled) + " |\n"
    again = pf.render(pf.to_placeholders(out.text), tmp_path, records=rec)
    assert [v.filled for v in again.values] == [False, True] and filled in again.text
    # a key in code, which no reader sees as text, is left as written
    hidden = "Inline `{{v:decay_rate @ dose={2}}}` stays.\n"
    assert pf.render(hidden, tmp_path, records=rec).text == hidden


def _in_math(original: str) -> str:
    return "<!-- fi:v-span " + original + " -->" + re.sub(r"\{\{v:[^{}]+\}\}", "not recorded", original) + "<!-- /fi:v-span -->"


def test_an_equation_that_only_ends_in_an_unfilled_number_stays_without_it() -> None:
    """The failing input: "$K=3+2\\sqrt2=not recorded$" was printed in a delivered paper (the key sits inside the equation)."""
    paper = "Text before.\n\n- The root is at " + _in_math(r"$c=3+2\sqrt2={{v:calc:3+2*sqrt(2)}}$") + ".\n- The next item.\n"
    assert pf.unfilled_in(paper) == ["v:calc:3+2*sqrt(2)"]
    text, taken = pf.take_out_unfilled(paper)
    assert text == "Text before.\n\n- The root is at $c=3+2\\sqrt2$.\n- The next item.\n"
    assert [(t["key"], t["how"]) for t in taken] == [("calc:3+2*sqrt(2)", "number left out of its equation")]


def test_an_equation_whose_only_value_is_unfilled_goes_with_its_sentence() -> None:
    paper = "First sentence. The gain is " + _in_math(r"$g={{v:g:mean @ m=20}}$") + " there. Last sentence.\n"
    text, taken = pf.take_out_unfilled(paper)
    assert text == "First sentence. Last sentence.\n"
    assert [(t["key"], t["how"]) for t in taken] == [("g:mean @ m=20", "sentence removed")]


def test_an_equation_fi_filled_is_not_touched() -> None:
    paper = "The gain is <!-- fi:v-span $g=a={{v:g:mean @ m=20}}$ -->$g=a=0.4$<!-- /fi:v-span --> there.\n"
    assert pf.unfilled_in(paper) == [] and pf.take_out_unfilled(paper) == (paper, [])


def test_every_unfilled_key_of_an_equation_is_listed_and_none_prints_raw() -> None:
    paper = "First sentence. The gain is " + _in_math(r"$x={{v:a:mean @ m=20}}={{v:b:mean @ m=20}}$") + " there. Last sentence.\n"
    text, taken = pf.take_out_unfilled(paper)
    assert text == "First sentence. Last sentence.\n"
    assert [t["key"] for t in taken] == ["a:mean @ m=20", "b:mean @ m=20"]


def test_an_equation_with_a_subscript_in_braces_keeps_all_but_its_last_step() -> None:
    text, _taken = pf.take_out_unfilled("The root is " + _in_math(r"$c_{1}=3+2\sqrt{2}={{v:calc:3+2*sqrt(2)}}$") + ".\n")
    assert text == "The root is $c_{1}=3+2\\sqrt{2}$.\n"


def test_an_equation_with_one_value_filled_and_one_not_goes_with_its_sentence() -> None:
    paper = ("First sentence. The gain is <!-- fi:v-span $g={{v:a:mean @ m=20}}+{{v:b:mean @ m=20}}$ -->$g=0.4+not recorded$"
             "<!-- /fi:v-span --> there. Last sentence.\n")
    assert pf.unfilled_in(paper) == ["v:b:mean @ m=20"]
    text, taken = pf.take_out_unfilled(paper)
    assert text == "First sentence. Last sentence.\n" and [t["key"] for t in taken] == ["b:mean @ m=20"]
