"""A sentence the last review names as unreadable is written again once, with the same numbers and citations
(``Engine._repair_named_wording``, ``core/wording_repair.py``, ``agents/write_wording.md``).

The reviewer cites such a sentence by FI's own id in ``wording_places``; before, its words about a garbled sentence sat in
the free-text weaknesses and went to the quality report only, because only a must-fix hit reaches a rewrite or the sentence
editor. The model is a fake here."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from core import disclosure as _disclosure
from core import paper_scope as _paper_scope
from core import receipts as _receipts
from core import wording_repair as W
from core.engine_base import _read_hit_places

GARBLED = ("The tea cools below 40 degrees between 5 and 6 minutes for the small cup and the glass (small cup) "
           "or 5 and 6 minutes (glass) [2].")
FIXED = "The tea cools below 40 degrees between 5 and 6 minutes for the small cup and the glass [2]."
OTHER = "The large cup stays above 40 degrees for 9 minutes."
PAPER = (
    "# Cooling tea\n\n## Methods\nWe poured tea into three vessels and read its temperature every minute.\n\n"
    "## Results\n" + OTHER + " " + GARBLED + " The lid slowed the cooling.\n\n"
    "## Conclusion\nA lid helps.\n\n## References\n1. A. Author. A paper. 2020.\n"
)


_TABLE = _paper_scope.mark(PAPER)[1]
IDENT = next(k for k, p in _TABLE.items() if p.passage.strip() == GARBLED)


def test_the_reviewer_cites_a_sentence_by_the_id_fi_printed_and_fi_reads_it_from_its_own_table() -> None:
    _marked, table = _paper_scope.mark(PAPER)
    ident = next(k for k, p in table.items() if p.passage.strip() == GARBLED)
    got = W.read_places([{"ids": [ident, ident, "9.99", "section 1"], "fault": "words doubled"}], table)
    assert [(p["id"], p["passage"].strip(), p["fault"]) for p in got] == [(ident, GARBLED, "words doubled")]
    assert W.read_places("not a list", table) == [] and W.read_places([{"ids": []}], table) == []
    assert W.merge([got, got]) == got  # a sentence two reviewers name is kept once


def test_a_wording_place_is_not_a_must_fix_hit() -> None:
    """It must not cost a round of the review budget: it has no entry among the hit places."""
    _marked, table = _paper_scope.mark(PAPER)
    assert _read_hit_places([{"hit": "wording", "ids": ["1.1"]}], table) != {}
    assert W.read_places([{"ids": ["1.1"], "fault": "x"}], table)[0]["id"] == "1.1"


@pytest.mark.parametrize("new, why", [
    (FIXED, ""),
    (GARBLED, "it is the sentence as it was"),
    ("", "it is empty"),
    (FIXED.replace("40", "45"), "it does not keep the numbers the sentence had"),
    (FIXED.replace(" 5 and 6", " 5 and 7"), "it does not keep the numbers the sentence had"),
    (FIXED.replace(" [2]", ""), "it does not keep the citations the sentence had"),
    (FIXED.replace("[2]", "[2, 3]"), "it does not keep the citations the sentence had"),
    (FIXED + "\n\n- a list", "it is more than a passage of text"),
    (FIXED + " " + "Tea is a drink. " * 20, "it is much longer than the sentence"),
])
def test_a_repaired_sentence_keeps_the_numbers_and_the_citations_it_had(new: str, why: str) -> None:
    assert W.problem(GARBLED, new) == why


def test_a_repaired_sentence_keeps_its_value_keys() -> None:
    old = "The tea cools to {{v:final @ cup=small}} degrees in in 6 minutes."
    assert W.problem(old, "The tea cools to {{v:final @ cup=small}} degrees in 6 minutes.") == ""
    assert W.problem(old, "The tea cools to 30 degrees in 6 minutes.") == "it does not keep the value keys the sentence had"


def test_the_reply_is_a_list_of_ids_and_sentences() -> None:
    assert W.parse_reply(json.dumps([{"id": "1.2", "replace": "A b."}])) == {"1.2": "A b."}
    assert W.parse_reply('{"edits": [{"id": 3, "replace": "C d."}]}') == {"3": "C d."}
    for bad in ("", "# A whole paper", "prose", json.dumps([{"replace": "x"}])):
        with pytest.raises(Exception):  # noqa: B017 -- paper_patch.PatchError
            W.parse_reply(bad)


def _setup(tmp_path: Path, replies: list[Any], paper: str = PAPER, crlf: bool = False, places: list[dict] | None = None):
    from tests.test_plan_optimisation import _engine

    eng = _engine(tmp_path, [])
    root = eng.quest_root
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    (root / "paper").mkdir(parents=True, exist_ok=True)
    path = root / "paper" / "paper.md"
    path.write_bytes((paper.replace("\n", "\r\n") if crlf else paper).encode("utf-8"))
    for check in ("claim_check", "citation_check"):
        eng._write_receipt(check, "pass", started_at=_receipts.now(), inputs={"paper": path.read_bytes()}, output={})
    _marked, table = _paper_scope.mark(paper)
    ident = next(k for k, p in table.items() if p.passage.strip() == GARBLED)
    named = places if places is not None else W.read_places([{"ids": [ident], "fault": "words doubled"}], table)
    calls: list[tuple[str, str]] = []
    queue = list(replies)

    async def chat(prompt: str, *, node: str | None = None, **_kw: Any) -> str:
        calls.append((node or "", prompt))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    eng._chat = chat  # type: ignore[method-assign]
    state = {"paper_md": str(path), "topic": "cooling tea", "review": {"verdict": "revise", "wording_places": named}}
    return eng, path, ident, state, calls


def _run(eng, state) -> None:
    asyncio.run(eng._repair_named_wording(state))


def _reply(ident: str, text: str) -> str:
    return json.dumps([{"id": ident, "replace": text}])


def test_a_named_sentence_is_written_again_and_nothing_else_changes(tmp_path: Path) -> None:
    eng, path, ident, state, calls = _setup(tmp_path, [_reply(IDENT, FIXED)])
    before = path.read_text(encoding="utf-8")
    _run(eng, state)
    after = path.read_text(encoding="utf-8")
    assert [n for n, _p in calls] == ["write.wording"]
    assert after == before.replace(GARBLED, FIXED)
    assert GARBLED in calls[0][1] and "words doubled" in calls[0][1]
    for check in ("claim_check", "citation_check"):  # the receipts move with the paper: no claim was added
        assert (_receipts.read(eng.quest_root, check)[1] or {})["input_hashes"]["paper"] == _receipts.sha256(path.read_bytes())


def test_a_repair_that_changes_a_number_is_refused_and_the_paper_is_as_it_was(tmp_path: Path) -> None:
    eng, path, ident, state, _calls = _setup(tmp_path, [_reply(IDENT, FIXED.replace("40", "45"))])
    before = path.read_bytes()
    _run(eng, state)
    assert path.read_bytes() == before
    assert (_receipts.read(eng.quest_root, "claim_check")[1] or {})["input_hashes"]["paper"] == _receipts.sha256(before)


def test_nothing_is_asked_when_the_review_named_no_sentence(tmp_path: Path) -> None:
    eng, path, _ident, state, calls = _setup(tmp_path, [], places=[])
    before = path.read_bytes()
    _run(eng, state)
    assert calls == [] and path.read_bytes() == before


def test_a_sentence_the_paper_no_longer_holds_once_is_left_alone(tmp_path: Path) -> None:
    twice = PAPER.replace("A lid helps.", GARBLED)
    eng, path, _ident, state, calls = _setup(tmp_path, [], paper=twice)
    _run(eng, state)
    assert calls == []  # it stands twice: FI does not guess which


def test_a_failed_call_or_an_unusable_reply_leaves_the_paper_as_it_was(tmp_path: Path) -> None:
    for reply in (RuntimeError("down"), "not json at all", "[]"):
        eng, path, _ident, state, _calls = _setup(tmp_path, [reply])
        before = path.read_bytes()
        _run(eng, state)
        assert path.read_bytes() == before


def test_a_paper_with_windows_line_ends_keeps_them(tmp_path: Path) -> None:
    eng, path, ident, state, _calls = _setup(tmp_path, [_reply(IDENT, FIXED)], crlf=True)
    _run(eng, state)
    raw = path.read_bytes()
    assert FIXED.encode() in raw and b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")


def test_an_edit_outside_the_named_sentence_is_not_possible(tmp_path: Path) -> None:
    """The reply names an id; a sentence FI did not give has no id, so it cannot be edited."""
    eng, path, ident, state, _calls = _setup(tmp_path, [json.dumps([{"id": "1.1", "replace": "Changed."}])])
    before = path.read_bytes()
    _run(eng, state)
    assert path.read_bytes() == before


def test_the_citation_node_repairs_only_when_the_paper_is_delivered(tmp_path: Path) -> None:
    eng, path, ident, state, calls = _setup(tmp_path, [_reply(IDENT, FIXED)])

    async def citations(_state: dict[str, Any]) -> dict[str, Any]:
        return {"citation_next": "write"}

    eng._check_citations = citations  # type: ignore[method-assign]
    eng._node_claim_check = None  # type: ignore[assignment,method-assign]
    before = path.read_bytes()
    try:
        asyncio.run(eng._node_citation_check(state))  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001 -- what comes after the repair is not under test
        pass
    assert calls == [] and path.read_bytes() == before


def test_the_quality_report_says_what_was_repaired(tmp_path: Path) -> None:
    root = tmp_path
    (root / ".fi").mkdir()
    review = {"verdict": "revise", "weaknesses": ["Sentence 5.3 is garbled."], "blocking": ""}
    _disclosure.write_last_review(root, review)
    assert _disclosure.mark_last_review_final(root, review)
    assert _disclosure.wording_repair_sentence(root) == ""
    _disclosure.note_wording_repair(root, named=2, repaired=1)
    note = _disclosure.wording_repair_sentence(root)
    assert "1 of the 2 sentences" in note and "same numbers and citations" in note
    said = _disclosure.last_review_sentence(_disclosure.last_review_points(root), note)
    assert "Sentence 5.3 is garbled" in said and said.endswith(note)
    _disclosure.note_wording_repair(root, named=1, repaired=0)
    assert _disclosure.wording_repair_sentence(root) == ""


def test_the_citation_node_runs_the_repair_when_the_paper_is_delivered(tmp_path: Path) -> None:
    eng, path, _ident, state, calls = _setup(tmp_path, [_reply(IDENT, FIXED)])
    assert eng.config.engine.review_loop is False and eng.config.engine.max_iterations == 1  # outside the review budget

    async def citations(_state: dict[str, Any]) -> dict[str, Any]:
        return {"citation_next": "done"}

    eng._check_citations = citations  # type: ignore[method-assign]
    asyncio.run(eng._node_citation_check(state))  # type: ignore[arg-type]
    assert [n for n, _p in calls] == ["write.wording"] and FIXED in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("old, new, why", [
    ("The cooling time is at least 60 for the thick cup.", "The cooling time is 60 for the thick cup.", True),
    ("The cooling time is at least 60 for the thick cup.", "The cooling time is at most 60 for the thick cup.", True),
    ("The tea is more than 60 degrees.", "The tea is less than 60 degrees.", True),
    ("The tea is hotter than 60 degrees.", "The tea is not hotter than 60 degrees.", True),
    ("Between 5 and 7 minutes the tea cools, and 5 and 7 minutes the cup warms.", "Between 7 and 5 minutes the tea cools.", True),
    ("The cooling time, which was garbled, is at least 60 for the thick cup.", "The cooling time is at least 60 for the thick cup.", False),
    ("Between 5 and 7 minutes the tea cools (cup) or 5 and 7 (glass).", "Between 5 and 7 minutes the tea cools.", False),
])
def test_a_repair_keeps_the_words_that_say_what_a_number_is(old: str, new: str, why: bool) -> None:
    assert bool(W.problem(old, new)) is why
