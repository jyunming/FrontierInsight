"""What ends the paper's body (core/quality_pointer.py): one sentence that names only the kinds of case that occur, and the
statements the last claim check found unsupported, listed with their reasons. It stands once, before the reference list, and is
gone when the last case is gone. Neutral made-up draft."""
from __future__ import annotations

import json
import re
from pathlib import Path

from core import paper_facts as pf
from core import quality_pointer as qp
from core import result_checks as rc

RANGE = "This paper includes values that fell outside the range the study expected."
RANGE_Q = RANGE[:-1] + " (q)."  # the result it is about
HEAD_ONE = "One statement of this paper is not supported by the study's results or the cited sources:"
HEAD = "These statements of this paper are not supported by the study's results or the cited sources:"
ONE = HEAD_ONE + '\n\n- "A sentence." No table shows it.'
FORBIDDEN = ["FI", "check", "record", "recorded", "unconfirmed", "QUALITY.md", "quality.md", "ledger"]


def test_the_sentence_names_only_the_kinds_that_occur() -> None:
    assert qp.sentence(True) == RANGE
    assert qp.sentence(False) == ""
    assert not re.search(r"\d", RANGE)  # no count, no identifier
    for said in (RANGE, HEAD_ONE, HEAD):
        for word in FORBIDDEN:
            assert not re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", said, 0 if word == "FI" else re.I), (word, said)


def _root(tmp_path: Path, *, outside: bool = False, unsupported: bool = False) -> Path:
    (tmp_path / ".fi").mkdir(parents=True, exist_ok=True)
    if outside:
        (tmp_path / "needs").mkdir(exist_ok=True)
        (tmp_path / "needs" / rc.RECORD).write_text(json.dumps({rc.KEPT_BREAKS: [{"quantity": "q", "note": "n"}]}), encoding="utf-8")
    if unsupported:
        pf.write_unsupported_record(tmp_path, [{"claim": "A claim.", "sentences": ["A sentence."], "evidence": "no table (a note)", "said": "no table shows it"}])
    return tmp_path


def test_the_text_follows_the_records(tmp_path: Path) -> None:
    assert qp.text(_root(tmp_path / "a")) == ""
    assert qp.text(_root(tmp_path / "b", outside=True)) == RANGE_Q
    assert qp.text(_root(tmp_path / "c", unsupported=True)) == ONE
    assert qp.text(_root(tmp_path / "d", outside=True, unsupported=True)) == RANGE_Q + "\n\n" + ONE
    # an emptied record of claims names none
    pf.write_unsupported_record(tmp_path / "d", [])
    assert qp.text(tmp_path / "d") == RANGE_Q


def test_the_paper_lists_each_unsupported_statement_with_its_reason(tmp_path: Path) -> None:
    (tmp_path / ".fi").mkdir()
    pf.write_unsupported_record(tmp_path, [
        {"claim": "quietest pump", "sentences": ["The pump is the quietest [3]."], "evidence": "x", "said": "Source [3] and Table 2 hold no noise_level *"},
        {"claim": "rises", "sentences": ["Flow $q[1]$ rises with $p^2$"], "said": "the range is $a_1 < p < a_2$, not \\(p_3\\)."},
        {"claim": "rises everywhere", "sentences": ["Flow $q[1]$ rises with $p^2$"], "said": "It falls at 7."},
        {"claim": "silent", "sentences": ["All pumps are silent.", "The rate \\(x[2]\\) is silent."], "said": "it costs $5 for \\(a_1\\)"},
        {"claim": "Nothing else was built", "evidence": "a note only the quality report prints"}])
    head, _, rows = qp.text(tmp_path).partition("\n\n")
    assert head == HEAD
    assert rows.split("\n") == [
        # the paper's own words, no reference number (another source may have it later), and no markup but the formulas'
        '- "The pump is the quietest." The cited source and Table 2 hold no noise\\_level \\*.',
        '- "Flow $q[1]$ rises with $p^2$." The range is $a_1 < p < a_2$, not \\(p_3\\). It falls at 7.',
        '- "All pumps are silent." "The rate \\(x[2]\\) is silent." It costs \\$5 for \\(a_1\\).',
        "- Nothing else was built."]  # the check's words, found in no sentence: not quoted, and FI's note is not printed


def test_a_long_reason_is_cut_after_a_sentence_and_every_statement_is_listed(tmp_path: Path) -> None:
    (tmp_path / ".fi").mkdir()
    long = "Table 2 shows it at one speed. " * 5 + "word " * 60
    pf.write_unsupported_record(tmp_path, [{"claim": f"Claim {n}", "sentences": [f"Claim {n}"], "said": long} for n in range(11)])
    rows = qp.text(tmp_path).split("\n\n")[1].split("\n")
    assert len(rows) == 11, "a reader who has only the paper sees them all"
    assert rows[0] == '- "Claim 0." ' + ("Table 2 shows it at one speed. " * 5).strip()
    assert qp._reason("word " * 100).endswith("word ...") and len(qp._reason("word " * 100)) <= qp._WHY_CHARS + 4
    assert qp._reason("w" * 280 + " $a + b + c + d + e + f + g + h$ is it").count("$") == 0, "never half a formula"
    assert qp._reason("it costs $5 a_b") == "it costs \\$5 a\\_b"


def test_the_placeholder_goes_before_the_reference_list_or_at_the_end_of_the_body() -> None:
    plain = "# T\n\n## Results\n\nR.\n\n## Limitations\n\nL.\n\n## References\n\n1. A.\n"
    out = qp.with_block(plain)
    assert out.index("{{quality_pointer}}") > out.index("L.") and out.index("{{quality_pointer}}") < out.index("## References")
    ruled = "# T\n\n## Discussion\n\nD.\n\n---\n\n## References\n\n1. A.\n"
    out = qp.with_block(ruled)
    assert out.index("D.") < out.index("{{quality_pointer}}") < out.index("---")
    assert qp.with_block("# T\n\n## Results\n\nR.\n").rstrip().endswith("{{quality_pointer}}")  # no reference list: the end
    assert qp.with_block(out) == out  # already there: not put in twice


EQUATION = "results that rest on an equation not confirmed before the run"
FEWER = "results from fewer runs than planned"
RANGE_PART = "values that fell outside the range the study expected"


def _equation(root: Path) -> None:
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    (root / ".fi" / "equation_tests.json").write_text(json.dumps({
        "unconfirmed": {"E1": {"function": "f", "marked": True, "results": ["q_mean"]}}}), encoding="utf-8")


def _fewer(root: Path) -> None:
    from core import frozen_protocol, run_estimate

    frozen_protocol.freeze(root, {"metrics": [{"id": "y", "kind": "mean"}], "runs_per_setting": 12}, approved_by="auto: test",
                           source="test")
    run_estimate.write_record(root, {"reduced": {"note": "n", "to": {"runs_per_setting": 12}, "marked_unconfirmed": True}})


def test_each_new_kind_is_named_alone(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _root(a)
    _equation(a)
    assert qp.text(a) == "This paper includes results that rest on an equation not confirmed before the run (q mean)."
    _root(b)
    _fewer(b)
    assert qp.text(b) == "This paper includes results from fewer runs than planned."


def test_a_result_is_named_by_the_plans_label_and_no_report_is_pointed_to(tmp_path: Path) -> None:
    """A reader of the paper has no quality report: the sentence says itself which results it is about, in the plan's words."""
    from core import frozen_protocol

    root = _root(tmp_path, outside=True)
    frozen_protocol.freeze(root, {"metrics": [{"id": "q", "kind": "mean"}], "labels": {"q": "Mean waiting time (min)"}},
                           approved_by="auto: test", source="test")
    assert qp.text(root) == RANGE[:-1] + " (Mean waiting time)." and "report" not in qp.text(root)
    many = [{"quantity": f"q_{n}", "note": "n"} for n in range(qp._MOST_NAMED + 1)]
    (root / "needs" / rc.RECORD).write_text(json.dumps({rc.KEPT_BREAKS: many}), encoding="utf-8")
    assert qp.text(root) == RANGE, "more than a sentence can name: none is"


def test_two_and_three_kinds_read_as_one_short_list() -> None:
    assert qp.sentence(False, True, True) == (
        "This paper includes results that rest on an equation not confirmed before the run and results from fewer runs than "
        "planned.")
    three = qp.sentence(True, True, True)
    assert three == f"This paper includes values that fell outside the range the study expected, {EQUATION}, and {FEWER}."
    assert three.count(".") == 1 and not re.search(r"\d", three)
    for word in FORBIDDEN:
        assert not re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", three, 0 if word == "FI" else re.I), word


def test_all_four_kinds_from_the_records_stand_in_the_paper_once_and_go_with_their_cases(tmp_path: Path) -> None:
    root = _root(tmp_path, outside=True, unsupported=True)
    _equation(root)
    _fewer(root)
    full = qp.text(root)
    assert full == qp.sentence(True, True, True, named={"range": " (q)", "equation": " (q mean)"}) + "\n\n" + ONE
    draft = "# T\n\n## Results\n\nR.\n\n## References\n\n1. A.\n"
    marked = "<!-- fi:fact-quality_pointer -->" + full + "<!-- /fi:fact-quality_pointer -->"
    assert qp.in_paper(draft.replace("R.", marked)) == " ".join(full.split())
    # one case after another goes: the sentence follows the records
    pf.write_unsupported_record(root, [])
    (root / ".fi" / "equation_tests.json").unlink()
    assert qp.text(root) == qp.sentence(True, False, True, named={"range": " (q)"})
    (root / "needs" / rc.RECORD).unlink()
    assert qp.text(root) == f"This paper includes {FEWER}."
    (root / ".fi" / "run_estimate.json").unlink()
    assert qp.text(root) == ""


# --- FI places the two blocks itself: a copy the draft carries anywhere else is taken out ------------------------------------

DRAFT_CASES = {
    "table cell": "# T\n\n## Results\n\n| a | b |\n|---|---|\n| x | {{quality_pointer}} |\n\nR.\n\n## Discussion\n\nD.\n\n## References\n\n1. A.\n",
    "reference list": "# T\n\n## Results\n\nR.\n\n## Discussion\n\nD.\n\n## References\n\n1. A. {{quality_pointer}}\n",
    "twice": "# T\n\n## Results\n\nR.\n\n{{quality_pointer}}\n\n## Discussion\n\nD.\n\n{{quality_pointer}}\n\n## References\n\n1. A.\n",
}


def test_a_placeholder_the_draft_carries_anywhere_is_replaced_by_one_at_the_closing_position(tmp_path: Path) -> None:
    root = _root(tmp_path, outside=True)
    (root / qp.FILE).write_text(qp.text(root) + "\n", encoding="utf-8")
    for case, draft in DRAFT_CASES.items():
        placed = pf.place_blocks(draft, root)
        assert placed.count("{{quality_pointer}}") == 1, case
        assert placed.index("D.") < placed.index("{{quality_pointer}}") < placed.index("## References"), case
        assert "| x | |" in placed or "| x |  |" in placed or case != "table cell", placed
        assert "A. {{" not in placed
        # filled in as well: the sentence stands once, at that place, and a second pass changes nothing
        again = pf.place_blocks(placed.replace("{{quality_pointer}}", "<!-- fi:fact-quality_pointer -->S<!-- /fi:fact-quality_pointer -->")
                                + "\n{{quality_pointer}}\n", root)
        assert again.count("{{quality_pointer}}") == 1 and "<!-- fi:fact-quality_pointer" not in again, case


def test_with_no_case_left_every_copy_goes_and_none_is_put_in(tmp_path: Path) -> None:
    root = _root(tmp_path)
    for draft in DRAFT_CASES.values():
        assert "quality_pointer" not in pf.place_blocks(draft, root)


FAILED = "results whose check against a known answer did not pass"


def _failed_check(root: Path, status: str = "went_on_failing", entries: list | None = None) -> None:
    (root / "needs").mkdir(parents=True, exist_ok=True)
    rows = [{"name": "decay_at_zero", "measured": 0.5, "expected": 1.0}] if entries is None else entries
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": status, "went_on": rows}), encoding="utf-8")


def test_a_known_answer_check_that_did_not_pass_and_was_gone_on_with_is_named_alone_and_in_order(tmp_path: Path) -> None:
    root = _root(tmp_path)
    _failed_check(root)
    assert qp.text(root) == "This paper includes results whose check against a known answer did not pass."
    assert qp.sentence(True, True, True, True) == (
        f"This paper includes values that fell outside the range the study expected, {FAILED}, {EQUATION}, and {FEWER}.")
    assert qp.sentence(True, failed_check=True) == (
        f"This paper includes values that fell outside the range the study expected and {FAILED}.")


def test_a_check_that_passed_or_was_not_gone_on_with_names_nothing(tmp_path: Path) -> None:
    root = _root(tmp_path)
    _failed_check(root, status="passed")
    assert qp.text(root) == ""
    _failed_check(root, entries=[])
    assert qp.text(root) == ""
    _failed_check(root, entries=[{"unmeasured": ["a check no trial measured"]}])
    assert qp.text(root) == "This paper includes results whose check against a known answer did not pass."
    (root / "needs" / "ORACLE_CHECK.json").unlink()
    assert qp.text(root) == ""


def test_a_check_the_trials_could_not_decide_is_not_said_to_have_failed(tmp_path: Path) -> None:
    """The paragraph on the run says "not decided"; the closing sentence said of the same checks that they did not pass."""
    root = _root(tmp_path)
    undecided = {"name": "first_event_time", "measured": 0.24, "expected": 0.25, "undecided": True}
    _failed_check(root, entries=[undecided])
    assert qp.text(root) == "This paper includes results whose check against a known answer could not be decided."
    _failed_check(root, entries=[undecided, {"name": "decay_at_zero", "measured": 0.5, "expected": 1.0}])
    assert qp.text(root) == "This paper includes results whose check against a known answer did not pass or could not be decided."


# --- a curve or map FI left out of a figure the paper places ----------------------------------------------------------------

LEFT_OUT = "Curves were left out of a figure because their values did not match the study's results."


def _figure(root: Path, draw, *, placed: bool = True) -> Path:
    """A quest whose figure ``g.png`` is drawn by ``draw(host)`` (FI's frame on a made-up table) and placed in the paper."""
    from tests.test_frame_figure_labels_plan import _Host

    h = _Host()
    draw(h)
    _root(root)
    (root / "paper").mkdir(exist_ok=True)
    h.write(root / ".fi" / "figure_records" / "g.png")
    import matplotlib.pyplot as plt

    plt.close(h.fig)
    (root / "paper" / "paper.md").write_text("# T\n\n" + ("![A figure.](figures/g.png)\n" if placed else "No figure.\n"),
                                             encoding="utf-8")
    return root


def test_a_curve_left_out_of_a_placed_figure_is_named_once(tmp_path: Path) -> None:
    def wrong(h):  # FI's record of growth is 3, 5, 7: neither curve is it
        h.line(0, "growth", [1, 2, 3], [9.0, 9.5, 9.9], "growth")
        h.line(0, "uptake", [1, 2, 3], [9.0, 9.5, 9.9], "uptake")
    root = _figure(tmp_path / "a", wrong)
    assert qp.has_left_out_figure(root) == "curves"
    said = qp.text(root)
    assert said == LEFT_OUT and said.count("left out") == 1
    for word in FORBIDDEN:
        assert not re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", said, 0 if word == "FI" else re.I), (word, said)
    assert qp.sentence(True, left_out="curves") == (
        "This paper includes values that fell outside the range the study expected. Curves were left out of a figure because "
        "their values did not match the study's results.")


def test_no_curve_left_out_or_none_in_a_placed_figure_names_nothing(tmp_path: Path) -> None:
    root = _figure(tmp_path / "a", lambda h: h.line(0, "growth", [1, 2, 3], [3.0, 5.0, 7.0], "growth"))  # FI's record
    assert qp.has_left_out_figure(root) == "" and qp.text(root) == ""
    hidden = _figure(tmp_path / "b", lambda h: h.line(0, "growth", [1, 2, 3], [9.0, 9.5, 9.9], "growth"), placed=False)
    assert qp.has_left_out_figure(hidden) == "" and qp.text(hidden) == ""


def test_the_draft_being_written_decides_which_figures_count(tmp_path: Path) -> None:
    # A write round places the sentence before the draft is saved: the draft's figures count, not the saved paper's.
    import logging
    from types import SimpleNamespace

    from core import engine as E

    root = _figure(tmp_path, lambda h: h.line(0, "growth", [1, 2, 3], [9.0, 9.5, 9.9], "growth"), placed=False)
    draft = "# T\n\n![A figure.](figures/g.png)\n"
    assert qp.text(root, draft) == LEFT_OUT and qp.text(root, "# T\n\nNo figure.\n") == ""
    me = SimpleNamespace(quest_root=root, _log=logging.getLogger("t"))
    E.Engine._write_quality_pointer(me, draft)
    assert (root / qp.FILE).read_text(encoding="utf-8").strip() == LEFT_OUT
    E.Engine._write_quality_pointer(me, "# T\n\nNo figure.\n")
    assert not (root / qp.FILE).exists()


def test_a_map_left_out_is_named_as_a_map(tmp_path: Path) -> None:
    root = _figure(tmp_path, lambda h: h.image(0, [[1.0, 2.0], [3.0, 4.0]], ("dose", [1, 2]), ("feed", [1, 2]), "uptake"))
    assert qp.has_left_out_figure(root) == "maps"
    assert qp.text(root) == "Maps were left out of a figure because their values could not be confirmed as the study's results."


def test_a_curve_and_a_map_of_one_result_and_two_results_of_one_label_each_get_a_row(tmp_path: Path) -> None:
    # One panel loses a curve of growth, a map of growth and a curve of uptake, which the plan labels like growth: three
    # omissions, three rows, and the closing sentence names both curves and maps.
    from core import quality_report

    def draw(h):
        h.labels["uptake"] = h.labels["growth"]
        h.line(0, "growth", [1, 2, 3], [9.0, 9.5, 9.9], "growth")  # FI's record of growth is 3, 5, 7
        h.image(0, [[1.0, 2.0], [3.0, 4.0]], [1, 2], [1, 2], "growth")  # plain coordinates: FI cannot confirm the map
        h.line(0, "uptake", [1, 2, 3], [9.0, 9.5, 9.9], "uptake")  # FI's record of uptake is 1, 2, 3
    root = _figure(tmp_path, draw)
    rows = [p["text"] for p in quality_report._paper_problems(quality_report._Quest(root)) if "declared as" in p["text"]]
    assert rows == ["Figure 1: a series declared as Growth (1/h) does not match FI's record of that result; it is left out of the figure.",
                    "Figure 1: a map declared as Growth (1/h) could not be confirmed as FI's record of that result; it is left out "
                    "of the figure.",
                    "Figure 1: a series declared as Growth (1/h) does not match FI's record of that result; it is left out of the figure."]
    assert qp.has_left_out_figure(root) == "curves and maps"


def test_the_braces_of_a_formula_stay_in_a_quoted_sentence_and_those_of_a_placeholder_go() -> None:
    from core import disclosure, math_safe_cut, paper_facts

    sentence = r"The mean $z_{\text{load}}$ was {{v:mean_load @ size=100}} at {{ run_time }}, and $\hat{x}_{{a}}$ stays."
    for shown in (paper_facts._quoted_claim(sentence), qp._reason(sentence), disclosure._quoted_point(sentence, None)):
        shown = shown.replace(r"\_", "_")
        assert r"$z_{\text{load}}$" in shown and r"$\hat{x}_{{a}}$" in shown and "v:mean_load @ size=100" in shown and "{{v:" not in shown, shown
        assert "{{ run_time" not in shown and "run_time" in shown, shown
    assert math_safe_cut.no_placeholder(r"$\text{{load}}$") == r"$\text{{load}}$"
