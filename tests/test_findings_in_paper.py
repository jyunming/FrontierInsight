"""What an open finding about the study's code means for the paper (``core/findings_in_paper.py``,
``Engine._read_findings_in_paper``, ``agents/findings_in_paper.md``).

A second model's findings that nobody tested or repaired were only listed at the end, while the paper stated as sure what the
code cannot show. One reader now names the statements; those in the writer's sentences go to the correction the claim check's
own go to, those in FI's tables put one sentence in the table's caption. The model is a fake here."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from core import findings_in_paper as F
from core import paper_scope
from core import refuted_sentences as R
from tests.test_refuted_sentences import _grounding, _reply, _second_reading, _setup, _state

SURE = "The heat loss of the coated pipe was 5.1 W at both flow rates, so the coating is reliable [2]."
LIMIT = "The wall temperature was read one node off, which limits every loss given here [1]."
PAPER = ("# Pipes\n\n## Results\nWe ran two flow rates. " + SURE + "\n\n<!-- fi:fact-asked_results -->\n"
         "**Table 1.** Heat loss; the columns are flow. N/a: the run gave no number.\n\n| pipe | 1 | 2 |\n|---|---:|---:|\n"
         "| coated | 5.10 | 5.10 |\n| bare | 7.20 | 8.10 |\n<!-- /fi:fact-asked_results -->\n\n## Discussion\n" + LIMIT +
         "\n\n## References\n1. A. Author. A paper. 2020.\n2. B. Author. Another. 2021.\n")
TITLE = "Heat loss; the columns are flow. N/a: the run gave no number."


def _issue(ident: str, **more: Any) -> dict[str, Any]:
    return {"id": ident, "text": f"the loss is typed in ({ident})", "why": "no flow enters it", "file": "simulate.py",
            "function": "loss", "readings": [{"n": 1, "status": "open"}], "outcome": "open", **more}


def _ids(needle: str) -> list[str]:
    _marked, table = paper_scope.mark(PAPER[:PAPER.index("## References")])
    return [k for k, p in table.items() if needle in p.passage]


def _answer(**more: Any) -> dict[str, Any]:
    return {"statements": [
        {"ids": [*_ids("so the coating is reliable"), *_ids("| coated")], "finding": "F-1", "says": "the coated loss does not change",
         "why": "loss() returns the constant 5.1 for the coated pipe", "should_say": "The coated loss was not computed", "sure": True}],
        "false_limits": [], "cannot_tell": [], **more}


def _engine_with(tmp_path: Path, issues: list[dict[str, Any]], replies: list[Any], claims: list[dict[str, Any]] | None = None):
    eng, path, g1, calls = _setup(tmp_path, claims or [], [json.dumps(r) if isinstance(r, dict) else r for r in replies], paper=PAPER)
    (eng.quest_root / "code").mkdir(exist_ok=True)
    (eng.quest_root / "code" / "simulate.py").write_text("def loss(flow):\n    return 5.1\n\n\nprint(loss(1))\n", encoding="utf-8")
    (eng.fi_dir / "code_review.json").write_text(json.dumps({"issues": {i["id"]: i for i in issues}}), encoding="utf-8")
    return eng, path, g1, calls


def test_which_findings_are_open(tmp_path: Path) -> None:
    """One a later reading did not name again is still open; one repaired, refuted by the results or about FI's lines is not."""
    issues = [_issue("F-1"), _issue("F-2", outcome="gone", readings=[{"n": 1, "status": "open"}, {"n": 2, "status": "not flagged"}]),
              _issue("F-3", outcome="fixed"), _issue("F-4", refuted_by="a known answer"), _issue("F-5", fi_own=True)]
    eng, *_ = _engine_with(tmp_path, issues, [])
    kept = F.open_ones(eng.quest_root)
    assert [i["id"] for i in kept] == ["F-1", "F-2"]
    assert "[a later reading did not repeat it]" in F.findings_block(kept).splitlines()[1]


def test_a_statement_goes_to_the_correction_and_its_table_says_so(tmp_path: Path) -> None:
    eng, path, g1, calls = _engine_with(tmp_path, [_issue("F-1")], [_answer()])
    rewritten: list[Any] = []
    eng._rewrite_fi_blocks = lambda state, why, path=None: rewritten.append(why)  # type: ignore[method-assign]
    out = asyncio.run(eng._read_findings_in_paper(_state(path, g1)))
    assert calls == ["claim_check.findings"] and rewritten
    (claim,) = out["claim_grounding"]["claims"]
    assert R.is_candidate(claim) and [p["passage"] for p in claim["where"]] == [SURE]
    assert "The coated loss was not computed" in claim["evidence"]
    ledger = json.loads((eng.quest_root / "paper" / "claims.json").read_text(encoding="utf-8"))
    assert len(ledger["claims"]) == 1
    notes = F.load(eng.quest_root, {})["notes"]
    assert notes == {TITLE: ["The coated loss was not computed"]}
    two = "**Table {n}.** Other.\n\n| a |\n\n**Table {n+1}.** " + TITLE + "\n\n| pipe |"  # the second of two tables in one text
    assert F.with_notes(two, notes) == two.replace(TITLE, TITLE + " The coated loss was not computed.")
    # the same paper again: the kept answer, no call
    again = asyncio.run(eng._read_findings_in_paper(_state(path, g1)))
    assert again["claim_grounding"]["claims"] == out["claim_grounding"]["claims"] and len(calls) == 1
    twice = asyncio.run(eng._read_findings_in_paper(_state(path, out["claim_grounding"])))
    assert len(twice["claim_grounding"]["claims"]) == 1
    other = {**out["claim_grounding"]["claims"][0], "finding": "F-0", "evidence": "an earlier finding, still in the paper"}
    both = asyncio.run(eng._read_findings_in_paper(_state(path, _grounding([other]))))
    assert [c["finding"] for c in both["claim_grounding"]["claims"]] == ["F-0", "F-1"]
    # the finding is settled afterwards: the answer about it is an old one
    (eng.fi_dir / "code_review.json").write_text(json.dumps({"issues": {"F-1": _issue("F-1", refuted_by="a known answer")}}), encoding="utf-8")
    assert F.load(eng.quest_root, {}) == {}
    before = len(rewritten)
    assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {}
    assert len(rewritten) == before + 1 and not (eng.fi_dir / F.RECORD).exists() and len(calls) == 1  # its notes go too


def test_the_corrected_sentence_keeps_its_citation(tmp_path: Path) -> None:
    fixed = "The heat loss of the coated pipe was not computed, so this study does not show how reliable the coating is [2]."
    eng, path, g1, calls = _engine_with(tmp_path, [_issue("F-1")], [_answer(), _reply((1, fixed))])
    eng._rewrite_fi_blocks = lambda *a, **k: False  # type: ignore[method-assign]
    state = _state(path, g1)
    state.update(asyncio.run(eng._read_findings_in_paper(state)))
    _second_reading(eng, path, [])
    asyncio.run(eng._correct_refuted_sentences(state))
    text = path.read_text(encoding="utf-8")
    assert calls == ["claim_check.findings", "write.correct"] and fixed in text and SURE not in text
    none = lambda _t: set()  # noqa: E731
    assert R.replacement_problem(SURE, fixed, none) == ""
    assert "drops" in R.replacement_problem(SURE, "It was not computed.", none)
    assert "adds" in R.replacement_problem(SURE, "It was not computed [2, 3].", none)
    assert "moves" in R.replacement_problem("They found A [1] and we found B [2].", "They found A [2] and we found C [1].", none)


def test_a_limit_that_is_none_is_corrected_too(tmp_path: Path) -> None:
    limit = {"ids": _ids("one node off"), "finding": "F-1", "why": "the node read is the wall's own", "sure": True}
    eng, path, g1, _calls = _engine_with(tmp_path, [_issue("F-1")], [_answer(statements=[], false_limits=[limit])])
    (claim,) = asyncio.run(eng._read_findings_in_paper(_state(path, g1)))["claim_grounding"]["claims"]
    assert claim["claim"] == LIMIT.replace(" [1]", "") and "is not true" in claim["evidence"] and R.is_candidate(claim)


@pytest.mark.parametrize("change", [{"sure": False}, {"finding": "F-9"}, {"ids": ["9.9"]}, {"why": ""}])
def test_what_the_reader_is_not_sure_of_changes_nothing(tmp_path: Path, change: dict[str, Any]) -> None:
    answer = _answer()
    answer["statements"][0].update(change)
    eng, path, g1, _calls = _engine_with(tmp_path, [_issue("F-1")], [answer])
    assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {}
    assert path.read_text(encoding="utf-8") == PAPER
    assert F.evidence_part(F.load(eng.quest_root, {})) == ""


def test_no_open_finding_no_call_and_a_failed_call_changes_nothing(tmp_path: Path) -> None:
    eng, path, g1, calls = _engine_with(tmp_path / "a", [_issue("F-1", outcome="fixed")], [])
    assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {} and calls == []
    eng, path, g1, calls = _engine_with(tmp_path / "b", [_issue("F-1")], [RuntimeError("down")] * 3)
    assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {}
    assert path.read_text(encoding="utf-8") == PAPER and not (eng.fi_dir / F.RECORD).exists()


def test_the_answer_is_only_about_the_results_it_was_given(tmp_path: Path) -> None:
    eng, path, g1, _calls = _engine_with(tmp_path, [_issue("F-1")], [_answer()])
    eng._rewrite_fi_blocks = lambda *a, **k: False  # type: ignore[method-assign]
    asyncio.run(eng._read_findings_in_paper(_state(path, g1)))
    from core.engine_base import _claim_method_block

    assert "WHAT THE CODE MAKES OF SOME RESULTS" in _claim_method_block(eng.quest_root, {})
    assert "WHAT THE CODE MAKES OF SOME RESULTS" not in _claim_method_block(eng.quest_root, {"result_json": {"loss": 4.0}})


def test_a_note_types_no_number_the_paper_does_not_hold() -> None:
    notes = {"T": ["Read 5.10 as not computed", "It is 9.7", "x | y"]}
    untraced = lambda t: {n for n in ("5.10", "9.7") if n in t}  # noqa: E731
    assert F.usable_notes(notes, untraced, PAPER) == {"T": ["Read 5.10 as not computed"]}


def test_a_caption_with_its_notes_is_still_that_table() -> None:
    noted = {TITLE: ["The coated loss was not computed"]}
    marked, _t = paper_scope.mark(F.with_notes(PAPER, noted))
    assert set(F.table_titles(marked, noted).values()) >= {TITLE}
    assert not any("not computed" in t for t in F.table_titles(marked, noted).values())


def test_a_table_whose_rows_show_nothing_says_so_and_a_caption_not_written_is_tried_again(tmp_path: Path) -> None:
    answer = _answer()
    answer["statements"][0].update(should_say="nothing", ids=_ids("| coated"))
    eng, path, g1, calls = _engine_with(tmp_path, [_issue("F-1")], [answer])
    tries: list[int] = []
    eng._rewrite_fi_blocks = lambda *a, **k: bool(tries.append(1)) or len(tries) > 1  # type: ignore[method-assign]
    for _ in range(3):
        assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {}
    assert F.load(eng.quest_root, {})["notes"] == {TITLE: ["Not shown by the results: the coated loss does not change"]}
    assert len(calls) == 1 and len(tries) == 2


def test_grounding_of_the_claim_check_is_kept(tmp_path: Path) -> None:
    own = {"claim": "We ran two flow rates.", "basis": "experiment", "fault": None, "where": [], "evidence": "", "about": None}
    eng, path, _g, _calls = _engine_with(tmp_path, [_issue("F-1")], [_answer()], claims=[own])
    eng._rewrite_fi_blocks = lambda *a, **k: False  # type: ignore[method-assign]
    out = asyncio.run(eng._read_findings_in_paper(_state(path, _grounding([own]))))["claim_grounding"]
    assert (out["total"], out["grounded"], len(out["unsupported"])) == (2, 1, 1)


# ---- what the commission orders to be said with a result (agents/orders_in_paper.md) ----

ORDER = "a loss that moves by more than a tenth when the mesh is halved is marked mesh-sensitive"
COMMISSION = {"question": "Does the coating cut the loss?", "scope": f"Two pipes. In every table and sentence {ORDER}."}


def _commissioned(eng: Any) -> None:
    eng._commissioned = lambda: True
    eng.__dict__["_commission_read"] = COMMISSION


def _orders(words: str = ORDER, **change: Any) -> dict[str, Any]:
    return {"orders": [{"id": "O1", "words": words}], "statements": [
        {"ids": [*_ids("so the coating is reliable"), *_ids("| coated")], "finding": "O1", "says": "the coated loss is 5.1 W",
         "why": "Table S1 marks the coated pipe", "should_say": "The coated loss is mesh-sensitive", "sure": True, **change}]}


def test_a_result_given_without_what_was_ordered_to_be_said_with_it(tmp_path: Path) -> None:
    """The study had worked the mark out and one table of the supplement held it; the abstract gave the result as sure."""
    eng, path, g1, calls = _engine_with(tmp_path, [], [_orders()])
    _commissioned(eng)
    asked: list[str] = []
    chat = eng._chat

    async def seen(prompt: str, **kw: Any) -> str:
        asked.append(prompt)
        return await chat(prompt, **kw)

    eng._chat = seen  # type: ignore[method-assign]
    (eng.quest_root / "paper" / "supplement.md").write_text(
        "# Supplement\n\n## More tables\n\n**Table S1.** Mesh-sensitive losses.\n\n| pipe | mark |\n|---|---|\n| coated | yes |\n", encoding="utf-8")
    eng._rewrite_fi_blocks = lambda *a, **k: False  # type: ignore[method-assign]
    (claim,) = asyncio.run(eng._read_findings_in_paper(_state(path, g1)))["claim_grounding"]["claims"]
    assert calls == ["claim_check.orders"] and ORDER in asked[0] and "| coated | yes |" in asked[0]
    assert R.is_candidate(claim) and [p["passage"] for p in claim["where"]] == [SURE]
    assert ORDER in claim["evidence"] and "The coated loss is mesh-sensitive" in claim["evidence"]
    record = F.load(eng.quest_root, {})
    assert record["notes"] == {TITLE: ["The coated loss is mesh-sensitive"]}
    assert "WHAT WAS ORDERED TO BE SAID" in F.evidence_part(record) and "WHAT THE CODE MAKES" not in F.evidence_part(record)
    # the same paper again: the kept answer, no call
    asyncio.run(eng._read_findings_in_paper(_state(path, g1)))
    assert len(calls) == 1


@pytest.mark.parametrize("answer", [_orders(words="every value is given in kelvin"), _orders(words="In every table ... marked mesh-sensitive"), _orders(sure=False), _orders(should_say=""),
                                    _orders(finding="O2"), {"orders": [], "statements": []}])
def test_an_order_the_commission_does_not_hold_changes_nothing(tmp_path: Path, answer: dict[str, Any]) -> None:
    eng, path, g1, _calls = _engine_with(tmp_path, [], [answer])
    _commissioned(eng)
    assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {}
    assert path.read_text(encoding="utf-8") == PAPER and not F.load(eng.quest_root, {})["notes"]


def test_both_readings_count_and_one_that_fails_does_not_lose_the_other(tmp_path: Path) -> None:
    eng, path, g1, calls = _engine_with(tmp_path / "a", [_issue("F-1")], [_answer(), _orders()])
    _commissioned(eng)
    eng._rewrite_fi_blocks = lambda *a, **k: False  # type: ignore[method-assign]
    claims = asyncio.run(eng._read_findings_in_paper(_state(path, g1)))["claim_grounding"]["claims"]
    assert [c["finding"] for c in claims] == ["F-1", "O1"] and calls == ["claim_check.findings", "claim_check.orders"]
    assert F.load(eng.quest_root, {})["notes"] == {TITLE: ["The coated loss was not computed", "The coated loss is mesh-sensitive"]}

    eng, path, g1, calls = _engine_with(tmp_path / "b", [_issue("F-1")], [_answer(), *[RuntimeError("down")] * 3])
    _commissioned(eng)
    eng._rewrite_fi_blocks = lambda *a, **k: False  # type: ignore[method-assign]
    claims = asyncio.run(eng._read_findings_in_paper(_state(path, g1)))["claim_grounding"]["claims"]
    assert [c["finding"] for c in claims] == ["F-1"]
    # the paper again: only the reading that failed is made
    calls.clear()
    assert F.readings_made(F.load(eng.quest_root, {})).keys() == {"findings"}

    async def chat(prompt: str, *, node: str | None = None, **_kw: Any) -> str:
        calls.append(node or "")
        return json.dumps(_orders())

    eng._chat = chat  # type: ignore[method-assign]
    claims = asyncio.run(eng._read_findings_in_paper(_state(path, g1)))["claim_grounding"]["claims"]
    assert calls == ["claim_check.orders"] and [c["finding"] for c in claims] == ["F-1", "O1"]
    asyncio.run(eng._read_findings_in_paper(_state(path, g1)))
    assert len(calls) == 1


# ---- how the study's program says it was run (agents/notes_in_paper.md) ----

RUN_AS = {"loss": 5.1, "notes": ["Where the flow never settled, the loss was read from a second start at rest."]}


def _notes(**change: Any) -> dict[str, Any]:
    return {"notes": [{"id": "N1", "kind": "done", "told": "no", "where": ""}], "statements": [
        {"ids": _ids("We ran two flow rates"), "finding": "N1", "says": "two flow rates were run", "why": "some losses are of another start",
         "should_say": "Where the flow never settled, the loss is that of a second start at rest", "sure": True, **change}]}


def test_how_the_program_says_the_study_was_run_and_the_paper_does_not_tell(tmp_path: Path) -> None:
    """The writer was given the program's sentence and left it out: the paper read as if every run had started one way."""
    eng, path, g1, calls = _engine_with(tmp_path, [], [_notes()])
    asked: list[str] = []
    chat = eng._chat

    async def seen(prompt: str, **kw: Any) -> str:
        asked.append(prompt)
        return await chat(prompt, **kw)

    eng._chat = seen  # type: ignore[method-assign]
    state = {**_state(path, g1), "result_json": RUN_AS}
    (claim,) = asyncio.run(eng._read_findings_in_paper(state))["claim_grounding"]["claims"]
    assert calls == ["claim_check.notes"] and f"- N1: {RUN_AS['notes'][0]}" in asked[0]
    assert R.is_candidate(claim) and [p["passage"] for p in claim["where"]] == ["We ran two flow rates."]
    assert RUN_AS["notes"][0] in claim["evidence"] and "second start at rest" in claim["said"]
    assert "ordered the study" not in claim["evidence"]
    record = F.load(eng.quest_root, RUN_AS)
    assert record["run_as"] and not record["ordered"] and "HOW THE STUDY WAS RUN" in F.evidence_part(record)
    asyncio.run(eng._read_findings_in_paper(state))
    assert len(calls) == 1


def test_what_the_paper_does_not_tell_is_said_once_when_the_reader_is_sure_of_no_place(tmp_path: Path) -> None:
    """The reader answered that the paper nowhere said it, was unsure of each place it named, and nothing was added."""
    answer = _notes(sure=False)
    answer["statements"] *= 2
    eng, path, g1, _calls = _engine_with(tmp_path, [], [answer])
    (claim,) = asyncio.run(eng._read_findings_in_paper({**_state(path, g1), "result_json": RUN_AS}))["claim_grounding"]["claims"]
    assert [p["passage"] for p in claim["where"]] == ["We ran two flow rates."]


def _told(answer: dict[str, Any], **change: Any) -> dict[str, Any]:
    return {**answer, "notes": [{**answer["notes"][0], **change}]}


@pytest.mark.parametrize("answer", [_told(_notes(sure=False), told="yes"), _told(_notes(sure=False), told="no matter"),
                                    _told(_notes(sure=False), kind="reading"), _notes(should_say=""), _notes(finding="N2"), _notes(ids=["N1"]), {"notes": [], "statements": []}])
def test_a_paper_that_tells_how_it_was_run_is_left_as_it_is(tmp_path: Path, answer: dict[str, Any]) -> None:
    eng, path, g1, _calls = _engine_with(tmp_path, [], [answer])
    assert asyncio.run(eng._read_findings_in_paper({**_state(path, g1), "result_json": RUN_AS})) == {}
    assert path.read_text(encoding="utf-8") == PAPER


def test_a_record_of_an_older_fi_holds_the_first_reading_only() -> None:
    assert F.readings_made({"answer": _answer()}) == {"findings": _answer()}
    assert F.readings_made({"answer": {"findings": _answer(), "orders": _orders()}}).keys() == {"findings", "orders"}
    assert F.readings_made({}) == {}


def test_a_reply_of_another_shape_is_no_answer(tmp_path: Path) -> None:
    eng, path, g1, calls = _engine_with(tmp_path, [], [{"statements": [], "orders": 7}] * 2)
    _commissioned(eng)
    assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {}
    assert len(calls) == 2 and not (eng.fi_dir / F.RECORD).exists()  # asked once more, and not kept as read
    assert F.read({"statements": 7, "false_limits": {}}, {}, {}, {"F-1"}) == ([], {}, [])


def test_a_sentence_of_the_supplement_is_about_none_of_its_tables(tmp_path: Path) -> None:
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "supplement.md").write_text(
        "# Supplement\n\n## More tables\n\n**Table S1.** Losses.\n\n| pipe | loss |\n|---|---|\n| bare | 7.2 |\n\n"
        "## Moved for space\n\nThe bare pipe is reliable.\n", encoding="utf-8")
    marked, table = paper_scope.mark(F.with_supplement("# P\n\n## R\nText.\n", tmp_path))
    titles = F.table_titles(marked, {})
    of = lambda words: titles.get(next(k for k, p in table.items() if words in p.passage))  # noqa: E731
    assert of("| bare") == "Losses." and of("reliable") == "The bare pipe is reliable." and of("Text.") is None


def test_the_list_of_how_the_bounds_were_judged_does_not_make_the_supplement_another_one(tmp_path: Path) -> None:
    from core import supplement

    (tmp_path / "paper").mkdir()
    keys = []
    for line in ("- The yield: at least 1.98.", "- The loss: at most 0.2."):
        (tmp_path / supplement.FILE).write_text(supplement.text(None, {"results_table": "| a |", "bounds": line}), encoding="utf-8")
        keys.append(F.supplement_key(tmp_path))
    (tmp_path / supplement.FILE).write_text(supplement.text(None, {"results_table": "| b |", "bounds": line}), encoding="utf-8")
    assert keys[0] == keys[1] != F.supplement_key(tmp_path)


def test_a_value_of_fis_inside_a_sentence_makes_the_sentences_after_it_no_block() -> None:
    paper = ("# P\n\n## R\nThe run took <!-- fi:fact-run_time -->223.2 s<!-- /fi:fact-run_time --> in all. It is fast.\n\n"
             "The pipe is sure.\n\n<!-- fi:fact-run_facts -->\nThe run used 2 cores.\n<!-- /fi:fact-run_facts -->\n\nThe end.\n")
    marked, table = paper_scope.mark(paper)
    own = F.table_titles(marked, {})
    assert [("cores" in p.passage) for k, p in table.items() if k in own] == [True] and len(table) > 4, own


def _trimmed(eng: Any, text: str) -> None:
    from core import supplement

    supplement.save_sentences(eng.quest_root, [{"text": text, "left": "", "right": "", "step": 0,
                                                "sentences": [{"section": "Discussion", "text": text}]}])


def test_a_moved_sentence_that_cannot_stand_is_corrected_where_it_stands(tmp_path: Path) -> None:
    """The page trim moved it to the supplement: no correction of the paper's text reaches it."""
    eng, path, g1, _calls = _engine_with(tmp_path, [_issue("F-1")], [])
    _trimmed(eng, "The coated pipe is better at every flow.")
    eng._write_supplement(_state(path, g1), 4)
    text = path.read_text(encoding="utf-8")
    _marked, table = paper_scope.mark(F.with_supplement(text[:text.index("## References")], eng.quest_root))
    ident = next(k for k, p in table.items() if "better at every flow" in p.passage)
    said = {"statements": [{"ids": [ident], "finding": "F-1", "says": "coated is better", "why": "the loss is typed in",
                            "should_say": "The coated loss was not computed", "sure": True}], "false_limits": [], "cannot_tell": []}
    calls: list[str] = []

    async def chat(_prompt: str, *, node: str = "", **_k: Any) -> str:
        calls.append(node)
        return json.dumps(said)

    eng._chat = chat  # type: ignore[method-assign]
    asyncio.run(eng._read_findings_in_paper(_state(path, g1)))
    line = "- The coated pipe is better at every flow. [Corrected: The coated loss was not computed.]"
    supplement = eng.quest_root / "paper" / "supplement.md"
    assert line in supplement.read_text(encoding="utf-8")
    eng._write_supplement(_state(path, g1), 4)
    assert supplement.read_text(encoding="utf-8").count("[Corrected:") == 1
    asyncio.run(eng._read_findings_in_paper(_state(path, g1)))
    assert calls == ["claim_check.findings"], "the supplement with FI's own note in it was read"
    # another supplement beside the same paper was not
    _trimmed(eng, "The bare pipe never leaks.")
    eng._write_supplement(_state(path, g1), 4)
    asyncio.run(eng._read_findings_in_paper(_state(path, g1)))
    assert calls == ["claim_check.findings"] * 2


# ---- the points of the last review, which no draft follows (agents/review_in_paper.md) ----


def _reviewed(root: Path, verdict: str = "revise",
              point: str = "The coating is called reliable although both losses are one typed number.") -> None:
    from core import disclosure

    review = {"verdict": verdict, "weaknesses": [point], "blocking": ""}
    disclosure.write_last_review(root, review)
    disclosure.mark_last_review_final(root, review)


def _point(**change: Any) -> dict[str, Any]:
    return {"statements": [{"ids": [*_ids("so the coating is reliable"), *_ids("| coated")], "finding": "R1", "says": "the coating is reliable",
                            "why": "the record holds one loss for both flow rates", "should_say": "The coated loss was the same at both flow rates",
                            "sure": True, **change}]}


def test_a_true_point_of_the_last_review_corrects_its_sentence(tmp_path: Path) -> None:
    """Nearly every paper went out with points of its last review that no draft followed, some of them true."""
    from core import disclosure

    eng, path, g1, calls = _engine_with(tmp_path, [], [_point()])
    _reviewed(eng.quest_root)
    asked: list[str] = []
    chat = eng._chat

    async def seen(prompt: str, **kw: Any) -> str:
        asked.append(prompt)
        return await chat(prompt, **kw)

    eng._chat = seen  # type: ignore[method-assign]
    state = {**_state(path, g1), "result_json": {"coated_loss": 5.1}}
    (claim,) = asyncio.run(eng._read_findings_in_paper(state))["claim_grounding"]["claims"]
    assert calls == ["claim_check.review"] and "- R1: The coating is called reliable" in asked[0] and "coated_loss" in asked[0]
    assert R.is_candidate(claim) and [p["passage"] for p in claim["where"]] == [SURE]
    record = F.load(eng.quest_root, state["result_json"])
    assert record["notes"] == {}, "FI's own table is FI's record: a reviewer's point adds nothing to it"
    assert "A REVIEWER DOUBTED" in F.evidence_part(record) and "WHAT THE CODE MAKES" not in F.evidence_part(record)
    assert "1 statement did not hold as written" in disclosure.review_reading_sentence(eng.quest_root)
    asyncio.run(eng._read_findings_in_paper(state))
    assert len(calls) == 1
    # another review of the same paper raises another point: it is read, and the first one's claim is not kept
    _reviewed(eng.quest_root, point="The two flow rates are not named.")
    eng._chat = lambda *a, **k: asyncio.sleep(0, json.dumps({"statements": []}))  # type: ignore[method-assign]
    assert asyncio.run(eng._read_findings_in_paper(state)) == {}
    assert disclosure.review_reading_sentence(eng.quest_root).endswith("no statement had to change.")


def test_a_review_of_an_earlier_draft_says_nothing_of_a_later_one(tmp_path: Path) -> None:
    from core import disclosure

    eng, path, g1, _calls = _engine_with(tmp_path, [], [_point(), *[RuntimeError("down")] * 3])
    _reviewed(eng.quest_root)
    asyncio.run(eng._read_findings_in_paper(_state(path, g1)))
    assert "1 statement did" in disclosure.review_reading_sentence(eng.quest_root)
    path.write_text(PAPER.replace("We ran two flow rates.", "Two flow rates were run."), encoding="utf-8")
    assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {}  # the reading of the new draft fails
    assert disclosure.review_reading_sentence(eng.quest_root) == "" and F.load(eng.quest_root, {})["reviewed"] == []
    assert "A REVIEWER DOUBTED" not in F.evidence_part(F.load(eng.quest_root, {}))


@pytest.mark.parametrize("answer", [_point(sure=False), _point(finding="R2"), {"statements": []}, _point(ids=_ids("| coated"))])
def test_a_point_the_record_does_not_bear_out_changes_nothing(tmp_path: Path, answer: dict[str, Any]) -> None:
    from core import disclosure

    eng, path, g1, calls = _engine_with(tmp_path, [], [answer])
    _reviewed(eng.quest_root)
    assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {}
    assert calls == ["claim_check.review"] and path.read_text(encoding="utf-8") == PAPER
    assert disclosure.review_reading_sentence(eng.quest_root).endswith("no statement had to change.")


def test_an_accepted_paper_is_not_read_against_its_review(tmp_path: Path) -> None:
    eng, path, g1, calls = _engine_with(tmp_path, [], [])
    _reviewed(eng.quest_root, "accept")
    assert asyncio.run(eng._read_findings_in_paper(_state(path, g1))) == {} and not calls
