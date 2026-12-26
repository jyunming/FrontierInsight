"""The paper's fixed text is in the words of a paper's Methods, not of the machine that made it (the Run paragraph, the
set-up figure, the preliminary line, the pointer to the quality report, the names of a table's rows).

No model is called; the studies are made up (a cup of tea cooling, a stirred mixer)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from core import asked_tables as at
from core import paper_facts as pf
from core import quality_pointer as qp
from core import quality_report as qr
from core import refinement_check as rc
from core.engine import PRELIMINARY_NOTE, _mark_preliminary, _without_preliminary
from core import paper_values as pv
from tests.test_asked_tables import PROTOCOL, TABLE, _cell, _records
from tests.test_ordered_checks import ROOM, SLOPE, commission_with, judged, quest

#: Words of the machine and of the commission's own vocabulary: a reader of the paper has met none of them.
MACHINE = re.compile(r"\bFI\b|FI's|commission|\bquest\b|frozen plan|result_use|`", re.I)


def test_the_known_answers_and_the_ordered_checks_are_said_in_the_words_of_a_methods_section(tmp_path: Path) -> None:
    rows = [judged(SLOPE["name"], -0.05, -0.05, 1e-6), judged("the cup at the start", 90.0, 90.0, 0.01),
            judged("cooling is monotone", 20.0, 20.0, 0.5)]
    out = pf.checks_sentences(quest(tmp_path / "q", commission_with(SLOPE, ROOM), rows))
    said = " ".join(out)
    assert said.startswith("The study required 2 checks of the code, set before the study ran, to pass before any result")
    assert "the code was checked against" in said and "given in the study's plan" in said
    assert not MACHINE.search(said), MACHINE.search(said)


def test_the_check_set_aside_is_told_without_naming_the_machine(tmp_path: Path) -> None:
    root = quest(tmp_path / "q", commission_with(), [judged("a check of the plan", 0.0, 0.0, 1e-9)],
                 no_numbers={"level after one hour": "the plan gives it no expected value"})
    said = " ".join(pf.checks_sentences(root))
    assert 'declared in the plan, "level after one hour", was set aside' in said
    assert not MACHINE.search(said), MACHINE.search(said)


def test_the_run_again_at_finer_values_is_said_in_the_passive_with_the_count_in_the_middle() -> None:
    one = rc._opening({"dt": {"settings_run": 8, "trials": 3}})
    assert one.startswith("Of the study's settings, 8 were run again with finer values of the numerical setting `dt`")
    assert rc._opening({"dt": {"settings_run": 1}}).startswith("Of the study's settings, 1 was run again")
    assert rc._opening({"dt": {"settings_run": 5}, "tol": {"settings_run": 8}}).startswith("The study's settings were run again")
    assert not re.search(r"\bFI\b", one)


def test_the_preliminary_line_names_neither_the_quest_nor_a_configuration_key() -> None:
    assert not re.search(r"quest|result_use|`", PRELIMINARY_NOTE) and "first look" in PRELIMINARY_NOTE


def test_a_paper_written_with_the_old_preliminary_line_gets_the_new_one_once() -> None:
    old = ("> **Preliminary result.** This quest was set up to explore, or did not say what its result is for, so what it "
           "found is a first look, not a publication-ready result. Run it again for research (`result_use: research`) to "
           "check it.")
    stored = f"# Title\n\n{old}\n\nBody.\n"
    marked = _mark_preliminary(stored)
    assert marked.count("**Preliminary result.**") == 1 and PRELIMINARY_NOTE in marked and "quest" not in marked
    assert _mark_preliminary(marked) == marked, "marked once, not again"
    assert "Preliminary result" not in _without_preliminary(stored), "an exploration run again for research loses it"
    assert "Preliminary result" not in _without_preliminary(marked)


def test_the_key_that_the_line_no_longer_names_is_told_in_the_quality_report(tmp_path: Path) -> None:
    root = tmp_path / "q"
    (root / "paper").mkdir(parents=True)
    (root / "paper" / "paper.md").write_text(f"# T\n\n{PRELIMINARY_NOTE}\n\nBody.\n", encoding="utf-8")
    said = " ".join(s["text"] for s in qr.build(root)["suggestions"])
    assert "result_use: research" in said
    (root / "paper" / "paper.md").write_text("# T\n\nBody.\n", encoding="utf-8")
    assert "result_use" not in " ".join(s["text"] for s in qr.build(root)["suggestions"])


def test_the_pointer_to_the_quality_report_says_how_many_statements_it_points_to(tmp_path: Path) -> None:
    (tmp_path / ".fi").mkdir()
    pf.write_unsupported_record(tmp_path, [{"claim": "A claim.", "evidence": "x"}, {"claim": "Another claim.", "evidence": "y"}])
    assert qp.unsupported_count(tmp_path) == 2
    assert qp.text(tmp_path).startswith("Two statements of this paper that the study's results and the cited sources do not support")
    pf.write_unsupported_record(tmp_path, [])
    assert qp.text(tmp_path) == "" and qp.unsupported_count(tmp_path) == 0, "no such statement: no such sentence"


def _mixers(**over: object) -> tuple[dict, object]:
    """The mixer study of test_asked_tables with its two mixers named as the code names them (``mix_a``, ``mix_b``)."""
    protocol = {**PROTOCOL, "grid": {**PROTOCOL["grid"], "mixer": ["mix_a", "mix_b"]}, "tables": [TABLE], **over}
    cells = [_cell("mix_a", s, h, 10.0 * s) for s in (1, 2, 4) for h in (0.1, 0.05)] + [_cell("mix_b", 2, 0.05, 7.0)]
    return protocol, pv.from_cells(cells, protocol)


def test_a_table_names_a_code_identifier_by_the_plan_s_words_where_it_has_them() -> None:
    protocol, rec = _mixers()
    plain = at.tables(rec, protocol)[0][0].split("\n")
    assert plain[2] == "| Mixer | 1 | 2 | 4 |" and plain[4].startswith("| mix_a |")
    said, rec = _mixers(value_meanings={"mixer": {"mix_a": "steel paddle", "mix_b": "plastic paddle"}})
    words = at.tables(rec, said)[0][0].split("\n")
    assert words[4].startswith("| steel paddle |") and words[5].startswith("| plastic paddle |")
    assert "mix_a" not in "\n".join(words) and words[4].split("|")[2:] == plain[4].split("|")[2:], "only the name changes"
    across = {**said, "tables": [{**TABLE, "rows": ["speed"], "columns": "mixer"}]}
    assert at.tables(rec, across)[0][0].split("\n")[2] == "| Speed (rev/s) | steel paddle | plastic paddle |"
    # a value the plan has no words for stays as it is: nothing is made up
    part, rec = _mixers(value_meanings={"mixer": {"mix_a": "steel paddle"}})
    assert "mix_b" in "\n".join(at.tables(rec, part)[0][0].split("\n"))


def test_a_short_term_a_paper_uses_itself_is_not_replaced_by_its_definition() -> None:
    protocol = {**PROTOCOL, "tables": [TABLE], "value_meanings": {"mixer": {"M1": "steel paddle", "M2": "plastic paddle"}}}
    assert at.tables(_records(), protocol)[0][0].split("\n")[4].startswith("| M1 |")


def test_the_closing_pointer_is_found_by_its_block_not_by_its_words() -> None:
    draft = "# T\n\n## Results\n\nR.\n\n## References\n\n1. A.\n"
    line = qp.sentence(False, 3)
    marked = draft.replace("R.", "<!-- fi:fact-quality_pointer -->" + line + "<!-- /fi:fact-quality_pointer -->")
    assert qp.in_paper(marked) == line and line.startswith("Three statements of this paper")
    assert json.dumps(line)
