"""A sentence the last claim check found contradicted by the study's results is corrected once, not delivered as written
(``Engine._correct_refuted_sentences``, ``core/refuted_sentences.py``, ``agents/write_correct.md``).

The claim check names such a sentence with the right evidence and gives it the fault ``wording``, and FI used to deliver it
unchanged and only list it in QUALITY.md. Now one model call corrects it (in every place the paper states it), the claim check
reads the changed paper once more, and a corrected sentence stays unless that reading finds a worse fault in it (it then goes
back as it was). A claim whose only problem is a source is left alone. The model and the second reading are fakes here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import receipts as _receipts
from core import refuted_sentences as R
from core.engine_base import _same_statement

STRONG = "The two-material fin conducts better at settings where neither single-material fin does."
FIXED = "The two-material fin conducts better at the settings tested where one single-material fin does not."
STRONG2 = "The sink stays stable for every airflow value."
FIXED2 = "The sink stays stable for the airflow values tested."
OTHER = "The error fell as the mesh was refined."
CONCL_FIXED = "We find that the two-material fin conducts better at the settings tested where one single-material fin does not, and little else."
FILLER = ("The sink has one hundred fins and each fin is joined to its two neighbours by a clip that is set "
          "for the whole run. Every setting was run twenty times from random starts, and each run was followed for a fixed "
          "time after a settling period that is the same for all settings. ") * 4
PAPER = (
    "# Fin conduction\n\n## Methods\n" + FILLER + "\n\n## Abstract\nWe study a sink. " + STRONG + " Done.\n\n"
    "## Results\nThe fraction of runs that converged was high. " + STRONG2 + " " + OTHER + "\n\n"
    "## Conclusion\nWe find that the two-material fin conducts better at settings where neither single-material fin does, "
    "and little else.\n\n## References\n1. A. Author. A paper. 2020.\n"
)


def _claim(text: str, passage: str | None, *, fault: str | None = "wording", evidence: str = "one single-material fin does at that setting",
           cite: Any = None, about: str | None = "study") -> dict[str, Any]:
    where = [{"id": "1.1", "section": "S", "passage": passage}] if passage else []
    return {"claim": text, "basis": "unsupported", "fault": fault, "about": about, "citation_index": cite, "quote": "",
            "evidence": evidence, "where": where}


def _grounding(claims: list[dict[str, Any]]) -> dict[str, Any]:
    unsupported = [c["claim"] for c in claims if c["basis"] == "unsupported"]
    return {"claims": claims, "summary": "s", "total": len(claims), "grounded": len(claims) - len(unsupported),
            "unsupported": unsupported, "status": "ok"}


def _setup(tmp_path: Path, claims: list[dict[str, Any]], replies: list[Any], paper: str = PAPER, crlf: bool = False):
    from tests.test_plan_optimisation import _engine

    eng = _engine(tmp_path, [])
    root = eng.quest_root
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    (root / "paper").mkdir(parents=True, exist_ok=True)
    path = root / "paper" / "paper.md"
    path.write_bytes((paper.replace("\n", "\r\n") if crlf else paper).encode("utf-8"))
    g1 = _grounding(claims)
    eng._write_claims_ledger(g1)
    for check in ("claim_check", "citation_check"):
        eng._write_receipt(check, "pass", started_at=_receipts.now(), inputs={"paper": path.read_bytes()}, output={})
    calls: list[str] = []
    queue = list(replies)

    async def chat(prompt: str, *, node: str | None = None, **_kw: Any) -> str:
        calls.append(node or "")
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    eng._chat = chat  # type: ignore[method-assign]
    return eng, path, g1, calls


def _second_reading(eng, path: Path, claims: list[dict[str, Any]], seen: list[Any] | None = None, **extra: Any):
    g2 = _grounding(claims)

    async def check(state: dict[str, Any], only: Any = None) -> dict[str, Any]:
        if seen is not None:
            seen.append(path.read_bytes())
        eng._write_claims_ledger(g2)
        eng._write_receipt("claim_check", "fail" if g2["unsupported"] else "pass", started_at=_receipts.now(),
                           inputs={"paper": path.read_bytes()}, output=g2)
        return {"claim_grounding": g2, "claim_check_failed": "", **extra}

    eng._node_claim_check = check  # type: ignore[method-assign]
    return g2


def _state(path: Path, grounding: dict[str, Any]) -> dict[str, Any]:
    return {"paper_md": str(path), "claim_grounding": grounding, "topic": "fin conduction"}


def _receipt_paper(eng, check: str) -> str:
    return (_receipts.read(eng.quest_root, check)[1] or {}).get("input_hashes", {}).get("paper")


def _reply(*pairs: tuple[int, str]) -> str:
    return json.dumps([{"id": i, "replace": t} for i, t in pairs])


STRONG_CLAIM = lambda: _claim("The two-material fin conducts better where neither single-material fin does", STRONG)  # noqa: E731


def test_a_refuted_sentence_is_corrected_in_every_place_and_the_records_follow(tmp_path: Path) -> None:
    """The check stored only the Abstract's passage; the Conclusion says the same thing and is found as the same statement."""
    claims = [STRONG_CLAIM()]
    eng, path, g1, calls = _setup(tmp_path, claims, [_reply((1, FIXED), (2, CONCL_FIXED))])
    g2 = _second_reading(eng, path, [])
    out = _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert calls == ["write.correct"]
    assert FIXED in text and "where neither single-material fin does" not in text
    assert "conducts better at the settings tested where one single-material fin does not, and little else." in text
    assert OTHER in text and "We study a sink." in text and "## References\n1. A. Author." in text  # the rest is as it was
    assert out["claim_grounding"] is g2
    assert _receipt_paper(eng, "claim_check") == _receipts.sha256(path.read_bytes())
    assert _receipt_paper(eng, "citation_check") == _receipts.sha256(path.read_bytes())
    ledger = json.loads((eng.quest_root / "paper" / "claims.json").read_text(encoding="utf-8"))
    assert ledger["claims"] == []
    assert json.loads((eng.fi_dir / "refuted_sentences.json").read_text(encoding="utf-8"))["corrected"] == 2


def _run(eng, path: Path, grounding: dict[str, Any]) -> dict[str, Any]:
    import asyncio

    return asyncio.run(eng._correct_refuted_sentences(_state(path, grounding)))  # type: ignore[arg-type]


def test_a_correction_the_second_reading_finds_worse_goes_back_as_it_was(tmp_path: Path) -> None:
    """Known positive for the keep rule: the same call, but the second reading finds the corrected sentence unsupported again, with a scope fault."""
    claims = [STRONG_CLAIM()]
    eng, path, g1, calls = _setup(tmp_path, claims, [_reply((1, FIXED), (2, "We find a weaker thing, and little else."))])
    before = path.read_bytes()
    ledger_before = (eng.quest_root / "paper" / "claims.json").read_bytes()
    receipt_before = _receipts.path(eng.quest_root, "claim_check").read_bytes()
    _second_reading(eng, path, [_claim(FIXED, FIXED, fault="scope")])
    out = _run(eng, path, g1)
    assert path.read_bytes() == before
    assert (eng.quest_root / "paper" / "claims.json").read_bytes() == ledger_before
    assert _receipts.path(eng.quest_root, "claim_check").read_bytes() == receipt_before
    assert _receipt_paper(eng, "claim_check") == _receipts.sha256(before)
    assert out["claim_grounding"] is g1 and calls == ["write.correct"]  # no second round: one call, then done
    assert json.loads((eng.fi_dir / "refuted_sentences.json").read_text(encoding="utf-8"))["put_back"] == 2


def test_a_correction_the_second_reading_flags_as_wording_again_goes_back_too(tmp_path: Path) -> None:
    """Measured on a stored paper: corrections written from evidence the check itself later doubts were flagged again as
    ``wording``; a sentence the check still cannot accept is not delivered."""
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED))])
    before = path.read_bytes()
    _second_reading(eng, path, [_claim(FIXED, FIXED, fault="wording")])
    out = _run(eng, path, g1)
    assert path.read_bytes() == before and out["claim_grounding"] is g1


def test_one_correction_stays_and_another_goes_back(tmp_path: Path) -> None:
    claims = [STRONG_CLAIM(), _claim("The sink stays stable for every airflow value", STRONG2)]
    eng, path, g1, _calls = _setup(tmp_path, claims, [])
    # the places in paper order: 1 the Abstract, 2 the Results sentence, 3 the Conclusion (the first claim's second place)
    eng._chat = _fixed_chat([_reply((1, FIXED), (2, FIXED2), (3, CONCL_FIXED))])  # type: ignore[method-assign]
    _second_reading(eng, path, [_claim(FIXED2, FIXED2, fault="number")])
    out = _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert STRONG2 in text and FIXED2 not in text  # went back
    assert FIXED in text and "where neither single-material fin does" not in text      # stayed, in both places
    g = out["claim_grounding"]
    assert [c["claim"] for c in g["claims"]] == ["The sink stays stable for every airflow value"]  # still listed: it is as written
    assert _receipt_paper(eng, "claim_check") == _receipts.sha256(path.read_bytes())
    assert _receipt_paper(eng, "citation_check") == _receipts.sha256(path.read_bytes())
    ledger = json.loads((eng.quest_root / "paper" / "claims.json").read_text(encoding="utf-8"))
    assert ledger["unsupported"] == ["The sink stays stable for every airflow value"]


def _fixed_chat(replies: list[str]):
    queue = list(replies)

    async def chat(prompt: str, *, node: str | None = None, **_kw: Any) -> str:
        return queue.pop(0)

    return chat


def test_a_claim_whose_only_problem_is_a_source_is_left_alone_and_nothing_is_asked(tmp_path: Path) -> None:
    claims = [
        _claim("Smith et al. [3] studied fins", "Smith et al. [3] studied fins.", cite=3),
        _claim("Jones studied fins", "Jones studied fins.", evidence="Sentence with citation marker [4]. (no quote from [4] given)", about=None),
        _claim("Lee found it in [5]", "Lee found it in [5]."),
        _claim("Quote problem", "Quote problem.", evidence="(the quote is not in the text of [2])", about=None),
        _claim("Such fins matter most in winter", "Such fins matter most in winter.", evidence="Nothing here tests it.", about="other"),
    ]
    paper = PAPER.replace("We study a sink.", "We study a sink. Smith et al. [3] studied fins. Jones studied fins. "
                                               "Lee found it in [5]. Quote problem. Such fins matter most in winter.")
    eng, path, g1, calls = _setup(tmp_path, claims, [], paper=paper)
    before = path.read_bytes()
    assert not any(R.is_candidate(c) for c in claims)
    assert _run(eng, path, g1) == {}
    assert calls == [] and path.read_bytes() == before and not (eng.fi_dir / "refuted_sentences.json").exists()


def test_other_faults_and_supported_claims_are_not_candidates() -> None:
    assert R.is_candidate(_claim("a", "a."))
    for fault in ("number", "no_source", "unread", None):
        assert not R.is_candidate(_claim("a", "a.", fault=fault))
    assert not R.is_candidate({**_claim("a", "a."), "basis": "experiment"})
    assert not R.is_candidate({k: v for k, v in _claim("a", "a.").items() if k != "about"})  # a ledger of an older FI


def test_a_value_under_a_wrong_name_is_corrected_when_the_evidence_says_what_it_is() -> None:
    assert R.is_candidate(_claim("a", "a.", fault="scope", about=None, evidence="70 is the depth with fins, not the gain"))
    assert not R.is_candidate(_claim("a", "a.", fault="scope", about=None, evidence=" "))


def test_what_only_the_second_reading_finds_is_corrected_too_and_nothing_is_tried_twice(tmp_path: Path) -> None:
    """The first reading passed over STRONG2; the reading of the corrected paper finds it, and finds it only then."""
    import asyncio

    eng, path, g1, calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED)), _reply((1, FIXED2))])
    late = _claim("The sink stays stable for every airflow value", STRONG2, fault="scope", about=None)
    readings = [_grounding([late, _claim(OTHER, OTHER, about="other")]), _grounding([_claim(OTHER, OTHER, about="other")])]

    async def check(state: dict[str, Any], only: Any = None) -> dict[str, Any]:
        g = readings.pop(0)
        eng._write_claims_ledger(g)
        eng._write_receipt("claim_check", "fail", started_at=_receipts.now(), inputs={"paper": path.read_bytes()}, output=g)
        return {"claim_grounding": g, "claim_check_failed": ""}

    eng._node_claim_check = check  # type: ignore[method-assign]

    async def citations(state: dict[str, Any]) -> dict[str, Any]:
        return {}

    eng._check_citations = citations  # type: ignore[method-assign]
    asyncio.run(eng._node_citation_check(_state(path, g1)))  # type: ignore[arg-type]
    text = path.read_text(encoding="utf-8")
    assert calls == ["write.correct"] * 2 and not readings
    assert FIXED in text and FIXED2 in text and STRONG2 not in text and OTHER in text
    rec = json.loads((eng.fi_dir / "refuted_sentences.json").read_text(encoding="utf-8"))
    assert rec["corrected"] == 3 and len(rec["places"]) == 3
    # A passage of the first round is not given to a second one.
    claims = [_claim(STRONG, STRONG), _claim(STRONG2, STRONG2)]
    assert [(p.id, p.text) for p in R.plan(PAPER, len(PAPER), claims, _same_statement, {STRONG})] == [(1, STRONG2)]
    asyncio.run(eng._node_citation_check(_state(path, g1)))  # type: ignore[arg-type]
    assert calls == ["write.correct"] * 2, "a resume asks nothing again"


def test_a_correction_that_could_not_stand_is_written_once_more_with_what_was_wrong_with_it(tmp_path: Path) -> None:
    """A refused or put-back correction left the wrong sentence in the paper for good."""
    import asyncio

    prompts: list[str] = []
    typed = _reply((1, FIXED + " It gave 0.97."), (2, CONCL_FIXED))
    for name, first, second, reading in (("refused", typed, _reply((1, FIXED), (2, CONCL_FIXED)), None),
                                         ("put back", _reply((1, FIXED2), (2, CONCL_FIXED)), _reply((1, FIXED), (2, CONCL_FIXED)),
                                          _claim(FIXED2, FIXED2, evidence="It fails at the thinnest fin."))):
        eng, path, g1, _calls = _setup(tmp_path / name, [STRONG_CLAIM()], [])
        answers = _fixed_chat([first, second])

        async def chat(prompt: str, *, node: str | None = None, answers=answers, **_kw: Any) -> str:
            prompts.append(prompt)
            return await answers(prompt, node=node)

        async def citations(state: dict[str, Any]) -> dict[str, Any]:
            return {}

        eng._chat, eng._check_citations = chat, citations  # type: ignore[method-assign]
        readings = [_grounding([reading])] if reading else []

        async def check(state: dict[str, Any], only: Any = None, readings=readings, eng=eng, path=path) -> dict[str, Any]:
            g = readings.pop(0) if readings else _grounding([])
            eng._write_claims_ledger(g)
            eng._write_receipt("claim_check", "pass", started_at=_receipts.now(), inputs={"paper": path.read_bytes()}, output=g)
            return {"claim_grounding": g, "claim_check_failed": ""}

        eng._node_claim_check = check  # type: ignore[method-assign]
        asyncio.run(eng._node_citation_check(_state(path, g1)))  # type: ignore[arg-type]
        text = path.read_text(encoding="utf-8")
        assert FIXED in text and STRONG not in text, name
    assert len(prompts) == 4 and not any("A first correction of passage" in prompts[i] for i in (0, 2))
    assert "A first correction of passage 1 could not stand" in prompts[1] and "types a number FI cannot trace" in prompts[1]
    assert "(0.97)" in prompts[1]
    assert "Why: It fails at the thinnest fin." in prompts[3]


def test_a_study_stopped_between_the_two_rounds_has_its_second_when_it_goes_on(tmp_path: Path) -> None:
    import asyncio

    eng, path, g1, calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED)), _reply((1, FIXED2))])
    _second_reading(eng, path, [_claim("The sink stays stable for every airflow value", STRONG2)])
    _run(eng, path, g1)
    assert calls == ["write.correct"]
    _second_reading(eng, path, [])

    async def citations(state: dict[str, Any]) -> dict[str, Any]:
        return {}

    eng._check_citations = citations  # type: ignore[method-assign]
    asyncio.run(eng._node_citation_check(_state(path, g1)))  # type: ignore[arg-type]
    assert calls == ["write.correct"] * 2 and FIXED2 in path.read_text(encoding="utf-8")


def test_a_failed_call_leaves_the_paper_and_its_records_as_they_were(tmp_path: Path) -> None:
    eng, path, g1, calls = _setup(tmp_path, [STRONG_CLAIM()], [RuntimeError("provider down")])
    before, ledger = path.read_bytes(), (eng.quest_root / "paper" / "claims.json").read_bytes()
    assert _run(eng, path, g1) == {}
    assert path.read_bytes() == before and (eng.quest_root / "paper" / "claims.json").read_bytes() == ledger
    assert _receipt_paper(eng, "claim_check") == _receipts.sha256(before)
    assert _receipt_paper(eng, "citation_check") == _receipts.sha256(before)
    assert not (eng.fi_dir / "refuted_sentences.json").exists()  # nothing was done, so a resume may try again


def test_a_second_reading_that_fails_puts_every_file_back(tmp_path: Path) -> None:
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED))])
    before = path.read_bytes()
    ledger = (eng.quest_root / "paper" / "claims.json").read_bytes()
    receipt = _receipts.path(eng.quest_root, "claim_check").read_bytes()
    cite = _receipts.path(eng.quest_root, "citation_check").read_bytes()

    async def broken(state: dict[str, Any], only: Any = None) -> dict[str, Any]:
        path.write_bytes(path.read_bytes() + b"")  # the node had already written its ledger when it failed
        eng._write_claims_ledger(_grounding([]))
        return {"claim_grounding": {}, "claim_check_failed": "provider down"}

    eng._node_claim_check = broken  # type: ignore[method-assign]
    assert _run(eng, path, g1) == {}
    assert path.read_bytes() == before and (eng.quest_root / "paper" / "claims.json").read_bytes() == ledger
    assert _receipts.path(eng.quest_root, "claim_check").read_bytes() == receipt
    assert _receipts.path(eng.quest_root, "citation_check").read_bytes() == cite
    assert eng._check_stop_off is False


def test_a_run_stopped_during_the_second_reading_leaves_the_paper_as_it_was(tmp_path: Path) -> None:
    import asyncio

    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED))])
    before = path.read_bytes()

    async def stopped(state: dict[str, Any], only: Any = None) -> dict[str, Any]:
        assert path.read_bytes() != before
        raise asyncio.CancelledError

    eng._node_claim_check = stopped  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        _run(eng, path, g1)
    assert path.read_bytes() == before and not (eng.fi_dir / "refuted_sentences.json").exists()


def test_latex_written_with_one_backslash_is_put_back() -> None:
    reply = '[{"id": 1, "replace": "It is $a \\times \\nu$ and $\\rho \\beta$\\nat most.\"}]'.replace("\\\\", "\\").replace('\\"', '"')
    assert R.parse_reply(reply) == {1: "It is $a \\times \\nu$ and $\\rho \\beta$\nat most."}
    assert R.parse_reply(json.dumps([{"id": 1, "replace": "It is $a \\times \\nu$."}])) == {1: "It is $a \\times \\nu$."}


def test_a_list_or_two_paragraphs_do_not_stand_for_a_passage() -> None:
    for new in ("One.\n\nTwo.", "These hold:\n- one\n- two", "These:\n1. one"):
        assert R.replacement_problem("One sentence of the paper.", new, lambda _t: set()) == "it is more than a passage of text"
    assert R.replacement_problem("One sentence of the paper.", "One sentence\nof it.", lambda _t: set()) == ""


def test_an_unusable_reply_leaves_the_paper_as_it_was(tmp_path: Path) -> None:
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], ["Sorry, I cannot do that."])
    before = path.read_bytes()
    assert _run(eng, path, g1) == {} and path.read_bytes() == before


def test_a_resumed_quest_does_not_pay_for_the_step_twice(tmp_path: Path) -> None:
    eng, path, g1, calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED))])
    _second_reading(eng, path, [])
    _run(eng, path, g1)
    assert calls == ["write.correct"]
    # the same paper again (a resume re-enters the node with the state the quest had before it): nothing is asked, and the
    # grounding handed on is the ledger of the paper as it is (the state held the one from before the step)
    again = _run(eng, path, g1)
    assert calls == ["write.correct"] and again["claim_grounding"]["claims"] == []
    # FI's later moves (a sentence taken out) change the paper; the record follows it, so a resume still asks nothing
    now = path.read_text(encoding="utf-8")
    moved = now.replace(" Done.", "")
    path.write_text(moved, encoding="utf-8")
    eng._refuted_record_follows(now, moved)
    _run(eng, path, g1)
    assert calls == ["write.correct"]


def test_a_correction_that_adds_a_number_a_citation_or_a_key_is_not_used(tmp_path: Path) -> None:
    def untraced(text: str) -> set[str]:
        import re
        return set(re.findall(r"\d+(?:\.\d+)?", text))

    old = "The rate was {{v:rate @ n=all}} at n = 3."
    assert R.replacement_problem(old, "The rate was {{v:rate @ n=all}} at n = 3 only.", untraced) == ""
    assert "number" in R.replacement_problem(old, "The rate was {{v:rate @ n=all}} at n = 7.", untraced)
    assert "citation" in R.replacement_problem(old, "The rate was {{v:rate @ n=all}} [2].", untraced)
    assert R.replacement_problem(old, "The rate was {{v:rate @ n=all}} for blocks of [3, 1, 1].", lambda text: set()) == ""
    assert "key" in R.replacement_problem(old, "The rate was {{v:other @ n=all}} at n = 3.", untraced)
    assert R.replacement_problem(old, "", untraced)
    eng, path, g1, calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, STRONG.replace("neither single-material fin", "neither single-material fin (0.97)")))])
    before = path.read_bytes()
    assert _run(eng, path, g1) == {} and path.read_bytes() == before
    assert json.loads((eng.fi_dir / "refuted_sentences.json").read_text(encoding="utf-8"))["corrected"] == 0


def test_a_paper_with_windows_line_ends_keeps_them(tmp_path: Path) -> None:
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED))], crlf=True)
    _second_reading(eng, path, [])
    _run(eng, path, g1)
    raw = path.read_bytes()
    assert FIXED.encode() in raw and b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    assert _receipt_paper(eng, "claim_check") == _receipts.sha256(raw)


def test_the_places_of_one_statement_are_found_once_each() -> None:
    claims = [STRONG_CLAIM()]
    keyed = PAPER
    places = R.plan(keyed, keyed.index("## References"), claims, _same_statement)
    assert [p.text for p in places][0] == STRONG and len(places) == 2 and "Conclusion" not in places[0].text
    # a passage that stands twice is not guessed at; a heading or a cited sentence is not a place
    twice = PAPER.replace(OTHER, STRONG)
    assert [p.text for p in R.plan(twice, twice.index("## References"), [_claim("x y z w v", STRONG)], _same_statement)] == []
    cited = PAPER.replace(STRONG, STRONG[:-1] + " [2].")
    assert all("[2]" not in p.text for p in R.plan(cited, cited.index("## References"), claims, _same_statement))


def test_the_citation_node_runs_the_step_before_the_claims_are_recorded(tmp_path: Path) -> None:
    """The step runs in every configuration the last claim check does, review loop off included."""
    import asyncio

    eng, path, g1, calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED))])
    assert eng.config.engine.review_loop is False and eng.config.engine.max_iterations == 1
    _second_reading(eng, path, [])

    async def citations(state: dict[str, Any]) -> dict[str, Any]:
        return {"citation_next": "done"}

    eng._check_citations = citations  # type: ignore[method-assign]
    asyncio.run(eng._node_citation_check(_state(path, g1)))  # type: ignore[arg-type]
    assert calls == ["write.correct"] and FIXED in path.read_text(encoding="utf-8")
    record = json.loads((eng.quest_root / ".fi" / "unsupported_claims.json").read_text(encoding="utf-8"))
    assert record["claims"] == []  # QUALITY.md lists what the paper as delivered holds: the corrected sentence is not in it


def test_a_claim_the_check_placed_elsewhere_does_not_put_a_correction_back() -> None:
    """The second reading's claim about another passage shares words with the corrected one: it is not about it."""
    corrected = "At the settings tested the fin conducts better where one single-material fin does not."
    elsewhere = _claim("The fin conducts better where neither single-material fin does", "A different passage of the paper.",
                       fault="scope")
    assert R.flagged_in([elsewhere], corrected, _same_statement) == ""
    here = _claim("anything", corrected, fault="wording")
    assert R.flagged_in([here], corrected, _same_statement) == "wording"
    unplaced = {**_claim("The fin conducts better where one single-material fin does not at the settings tested", None)}
    assert R.flagged_in([unplaced], corrected, _same_statement) == "wording"  # a claim with no placement is matched by its words


def test_the_record_names_what_became_of_every_place(tmp_path: Path) -> None:
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED))])
    _second_reading(eng, path, [_claim(CONCL_FIXED, CONCL_FIXED, fault="scope")])
    _run(eng, path, g1)
    record = json.loads((eng.fi_dir / "refuted_sentences.json").read_text(encoding="utf-8"))
    assert [p["outcome"][:8] for p in record["places"]] == ["put back", "put back"]  # one statement: every place goes back
    assert record["places"][0]["before"] == STRONG and record["places"][0]["proposed"] == FIXED
    assert record["places"][1]["second_reading"] == "scope"


HEADED = PAPER.replace("## Results\n", "## Results\n### The two-material fin is always the better one\n").replace(
    "## Conclusion\n", "### Mesh and error\nThe mesh was fine.\n\n## Conclusion\n")


def test_a_heading_that_says_what_the_claim_says_is_corrected_with_the_sentences(tmp_path: Path) -> None:
    """The sentences were corrected ("not established") and the heading over them still stated the finding."""
    better = "The two-material fin is better at some settings"
    prompts: list[str] = []
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [], paper=HEADED)

    async def chat(prompt: str, *, node: str | None = None, **_kw: Any) -> str:
        prompts.append(prompt)
        return _reply((1, FIXED), (2, CONCL_FIXED), (3, "### " + better), (4, "Mesh and error"))

    eng._chat = chat  # type: ignore[method-assign]
    _second_reading(eng, path, [])
    _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert '3. (a heading) "The two-material fin is always the better one"' in prompts[0] and '4. (a heading) "Mesh and error"' in prompts[0]
    assert f"\n### {better}\n" in text and "always the better" not in text and "\n### Mesh and error\n" in text and FIXED in text
    places = json.loads((eng.fi_dir / "refuted_sentences.json").read_text(encoding="utf-8"))["places"]
    assert any(p["proposed"] == better and p["outcome"] == "corrected (a heading)" for p in places)


@pytest.mark.parametrize("new", ["The fin is better by 37.5 percent", "Two lines\n\nof text", "It is so [3]", "word " * 60])
def test_a_heading_that_is_not_one_plain_line_is_not_used(tmp_path: Path, new: str) -> None:
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED), (3, new))], paper=HEADED)
    _second_reading(eng, path, [])
    _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert FIXED in text and "### The two-material fin is always the better one\n" in text


def test_headings_go_back_when_every_sentence_does(tmp_path: Path) -> None:
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED), (3, "Better at some settings"))],
                                   paper=HEADED)
    _second_reading(eng, path, [_claim(FIXED, FIXED)])
    _run(eng, path, g1)
    assert path.read_text(encoding="utf-8") == HEADED


def test_a_line_of_code_is_no_heading() -> None:
    text = "## A\n### One\n```\n### not one\n```\n### Two [4]\n### Twice\n### Twice\n"
    assert [p.text for p in R.headings(text, len(text), 5)] == ["One"] and R.headings(text, len(text), 5)[0].id == 6


def test_only_the_heading_it_was_asked_about_is_changed() -> None:
    """Another heading with the same words, and the same line in a code block, stay."""
    text = "## A\n### Summary\nOne.\n#### Summary\n```\n### Summary\n```\n"
    first = R.headings(text, len(text), 0)[0]
    assert R.with_headings(text, {R.heading_line(text, first): "Some"}) == text.replace("### Summary\nOne", "### Some\nOne")


def test_a_heading_over_a_sentence_that_goes_back_goes_back_with_it(tmp_path: Path) -> None:
    """Two statements are corrected, each under a heading; the second reading puts one back: only the other heading changes."""
    paper = PAPER.replace("## Abstract\n", "### Which fin is always better\n").replace("## Results\n", "## Results\n### Stable for every airflow\n")
    two = _claim("The sink stays stable for every airflow", STRONG2)
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM(), two], [
        _reply((1, FIXED), (2, FIXED2), (3, CONCL_FIXED), (4, "Which fin is better"), (5, "Stable for the airflows tested"))], paper=paper)
    _second_reading(eng, path, [_claim(FIXED2, FIXED2)])
    _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert FIXED in text and "### Which fin is better\n" in text
    assert STRONG2 in text and "### Stable for every airflow\n" in text
    places = json.loads((eng.fi_dir / "refuted_sentences.json").read_text(encoding="utf-8"))["places"]
    assert any("a sentence under it" in p["outcome"] for p in places)


def test_a_heading_stands_over_its_part_past_a_line_of_code() -> None:
    text = "### One\n```\n### plot\n```\nA.\n### Two\nB.\n### Twice\nC.\n### Twice \nD.\n"
    one, two = R.headings(text, len(text), 0)  # the two that differ by a space at the end stand twice
    at = lambda words: R.Place(9, text.index(words), text.index(words) + 2, words, [])  # noqa: E731
    assert R.stands_over(text, one, at("A.")) and not R.stands_over(text, one, at("B.")) and R.stands_over(text, two, at("B."))


PARA_BEFORE = "The ribbed fin refutes the hypothesis that it would lose heat."
PARA_STRONG = "Instead, the heat rose, so the ribbed fin keeps its full output."
PARA_FIXED = "Instead, the heat fell at the settings tested, so the ribbed fin does not keep its full output."
PARA_BEFORE_FIXED = "The ribbed fin does not refute the hypothesis that it would lose heat."
PARA_UNRELATED = "The mesh had one hundred cells."
PARA_PAPER = (
    "# Fin conduction\n\n## Methods\n" + FILLER + "\n\n## Discussion\n" + PARA_UNRELATED + " " + PARA_BEFORE + " " + PARA_STRONG
    + "\n\nThe next paragraph is on its own.\n\n## References\n1. A. Author. A paper. 2020.\n")


def _para_claim() -> dict[str, Any]:
    return _claim("The ribbed fin keeps its full output", PARA_STRONG)


def test_a_sentence_beside_a_corrected_one_that_rests_on_the_same_statement_is_corrected_with_it(tmp_path: Path) -> None:
    """The corrected sentence said the heat fell, the sentence before it still said the fin refutes the loss of heat."""
    prompts: list[str] = []
    eng, path, g1, _calls = _setup(tmp_path, [_para_claim()], [], paper=PARA_PAPER)

    async def chat(prompt: str, *, node: str | None = None, **_kw: Any) -> str:
        prompts.append(prompt)
        return _reply((1, PARA_FIXED), (3, PARA_BEFORE_FIXED))

    eng._chat = chat  # type: ignore[method-assign]
    _second_reading(eng, path, [])
    _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert "a sentence of the same paragraph, beside passage 1" in prompts[0]
    assert PARA_UNRELATED + " " + PARA_BEFORE_FIXED + " " + PARA_FIXED in text and PARA_BEFORE + " " not in text
    assert "The next paragraph is on its own." in text and "## References\n1. A. Author." in text
    places = json.loads((eng.fi_dir / "refuted_sentences.json").read_text(encoding="utf-8"))["places"]
    assert [p["outcome"] for p in places] == ["corrected", "corrected"]  # a neighbour the model left is no entry


def test_neighbours_the_model_leaves_alone_stay_word_for_word(tmp_path: Path) -> None:
    eng, path, g1, _calls = _setup(tmp_path, [_para_claim()], [_reply((1, PARA_FIXED))], paper=PARA_PAPER)
    _second_reading(eng, path, [])
    _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert PARA_UNRELATED + " " + PARA_BEFORE + " " + PARA_FIXED in text


def test_a_neighbour_goes_back_with_the_sentence_it_follows_and_the_other_way_round(tmp_path: Path) -> None:
    """One flagged by the second reading puts both back (known positive for the keep rule, both directions)."""
    for flagged in (PARA_FIXED, PARA_BEFORE_FIXED):
        eng, path, g1, _calls = _setup(tmp_path / ("a" if flagged == PARA_FIXED else "b"), [_para_claim()],
                                       [_reply((1, PARA_FIXED), (3, PARA_BEFORE_FIXED))], paper=PARA_PAPER)
        before = path.read_bytes()
        _second_reading(eng, path, [_claim(flagged, flagged, fault="scope")])
        _run(eng, path, g1)
        assert path.read_bytes() == before


def test_a_neighbour_that_cannot_be_used_leaves_the_corrected_sentence_standing(tmp_path: Path) -> None:
    eng, path, g1, _calls = _setup(tmp_path, [_para_claim()],
                                   [_reply((1, PARA_FIXED), (3, PARA_BEFORE_FIXED + " It rose by 37.5 percent."))], paper=PARA_PAPER)
    _second_reading(eng, path, [])
    _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert PARA_BEFORE + " " + PARA_FIXED in text and "37.5" not in text


def test_neighbours_are_only_the_prose_of_the_same_paragraph() -> None:
    keyed = PARA_PAPER
    end = keyed.index("## References")
    s = keyed.index(PARA_STRONG)
    place = R.Place(1, s, s + len(PARA_STRONG), PARA_STRONG, [0])
    near = R.neighbours(keyed, end, [place], 2)
    assert [n.text for n in near] == [PARA_UNRELATED, PARA_BEFORE] and [n.id for n in near] == [2, 3]
    assert all(n.beside == [1] and n.claims == [0] for n in near)


def test_a_formula_escaped_twice_in_the_reply_is_the_same_formula() -> None:
    once = r"The rate $\log(K)$ grows over $\Delta t$ at 90 deg."
    was = {1: "The rate $\\log(K)$ falls."}
    read = lambda text, originals=was: R.parse_reply(json.dumps([{"id": 1, "replace": text}]), originals)[1]  # noqa: E731
    assert read(once.replace("\\", "\\\\")) == once and read(once) == once
    # two backslashes the passage itself has (a line break of a formula, a folder on a server) are its own
    for own in (r"The value is $a\\b$ now.", r"The files are in \\server\data now."):
        assert read(own, {1: own.replace(" now", "")}) == own
    assert read(r"The value is $a\\b$.", None) == r"The value is $a\\b$."  # the passage is not known: left as it came


def _readings(eng, path: Path, whole: Any, part: dict[str, Any]) -> list[Any]:
    """The claim check as a fake: ``whole`` is its answer on the whole paper (``None``: the call failed), ``part`` on the
    corrected passages alone. Returns what it was asked for, in order."""
    asked: list[Any] = []

    async def check(state: dict[str, Any], only: Any = None) -> dict[str, Any]:
        asked.append(only)
        g = whole if only is None else _grounding(part["claims"])
        if g is None:
            return {"claim_grounding": {}, "claim_check_failed": "killed while still writing"}
        eng._write_claims_ledger(g)
        eng._write_receipt("claim_check", "pass", started_at=_receipts.now(), inputs={"paper": path.read_bytes()}, output=g)
        return {"claim_grounding": g, "claim_check_failed": "", **({} if only is None else {"read_now": part["claims"]})}

    eng._node_claim_check = check  # type: ignore[method-assign]
    return asked


def _backed(text: str) -> dict[str, Any]:
    return {"claim": text, "basis": "experiment", "fault": None, "evidence": "the run shows it",
            "where": [{"id": "1.1", "section": "S", "passage": text}]}


def test_corrections_are_read_alone_when_the_reading_of_the_whole_paper_did_not_come(tmp_path: Path) -> None:
    """Every correction was thrown away, and the sentences known to be wrong went out, because the long reading of the
    whole corrected paper was cut off. A passage the short reading does not judge still goes back: nothing unread gets in."""
    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED))])
    asked = _readings(eng, path, None, {"claims": [_backed(FIXED), _backed(CONCL_FIXED)]})
    out = _run(eng, path, g1)
    assert asked == [None, [FIXED, CONCL_FIXED]] and out["claim_check_failed"] == ""
    assert FIXED in path.read_text(encoding="utf-8") and STRONG not in path.read_text(encoding="utf-8")

    claims = [STRONG_CLAIM(), _claim("The sink stays stable for every airflow value", STRONG2)]
    eng, path, g1, _calls = _setup(tmp_path / "b", claims, [_reply((1, FIXED), (2, FIXED2), (3, CONCL_FIXED))])
    _readings(eng, path, None, {"claims": [_backed(FIXED), _backed(CONCL_FIXED)]})
    _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert FIXED in text and STRONG2 in text and FIXED2 not in text
    rec = json.loads((eng.fi_dir / "refuted_sentences.json").read_text(encoding="utf-8"))
    assert [p["second_reading"] for p in rec["places"] if p["proposed"] == FIXED2] == ["not read"]


def test_the_last_round_reads_only_the_passages_it_corrected(tmp_path: Path) -> None:
    """What the reading after the first round finds besides is corrected in the second; nothing follows the second."""
    import asyncio

    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED)), _reply((1, FIXED2))])
    late = _grounding([_claim("The sink stays stable for every airflow value", STRONG2)])
    asked = _readings(eng, path, late, {"claims": [_backed(FIXED2)]})

    async def citations(state: dict[str, Any]) -> dict[str, Any]:
        return {}

    eng._check_citations = citations  # type: ignore[method-assign]
    asyncio.run(eng._node_citation_check(_state(path, g1)))  # type: ignore[arg-type]
    assert asked == [None, [FIXED2]] and FIXED2 in path.read_text(encoding="utf-8")


def test_a_table_row_of_the_corrected_statement_is_read_again_with_it(tmp_path: Path) -> None:
    """A correction that says what the columns of a table are also settles what was wrong with its rows."""
    import asyncio

    row = "| thin fin | 0.4 |"
    claim = _claim("The sink stays stable for every airflow value", STRONG2)
    claim["where"].append({"id": "3.1", "section": "S", "passage": row})
    paper = PAPER.replace(OTHER, f"{OTHER}\n\n| fin | value |\n|---|---|\n{row}")
    eng, path, g1, _calls = _setup(tmp_path, [claim], [_reply((1, FIXED2))], paper=paper)
    asked = _readings(eng, path, None, {"claims": [_backed(FIXED2), _backed(row)]})
    asyncio.run(eng._correct_refuted_sentences(_state(path, g1)))  # type: ignore[arg-type]
    assert asked == [None, [FIXED2, row]] and FIXED2 in path.read_text(encoding="utf-8")


def test_a_whole_reading_cut_off_at_the_model_s_output_limit_is_followed_by_the_short_one(tmp_path: Path) -> None:
    """The longest reply is the one the model's output limit cuts off; that error is not a failed call, and it went past
    the short reading straight to putting every correction back."""
    from core.provider import ModelAnswerTruncated

    eng, path, g1, _calls = _setup(tmp_path, [STRONG_CLAIM()], [_reply((1, FIXED), (2, CONCL_FIXED))])
    asked = _readings(eng, path, None, {"claims": [_backed(FIXED), _backed(CONCL_FIXED)]})
    short = eng._node_claim_check

    async def check(state: dict[str, Any], only: Any = None) -> dict[str, Any]:
        if only is None:
            raise ModelAnswerTruncated("the model's answer was cut off at its output limit")
        return await short(state, only)

    eng._node_claim_check = check  # type: ignore[method-assign]
    out = _run(eng, path, g1)
    assert asked == [[FIXED, CONCL_FIXED]] and out["claim_check_failed"] == ""
    assert FIXED in path.read_text(encoding="utf-8")


def test_a_passage_put_back_keeps_everything_the_last_check_found_in_it(tmp_path: Path) -> None:
    """The corrected passage's reading holds nothing of the old one: a number in it found in no result was no longer listed
    once the passage was back, so it was neither taken out nor named in the quality report."""
    other = _claim("The sink is stable up to 7 m/s", STRONG2, fault="number", about=None)
    claims = [STRONG_CLAIM(), _claim("The sink stays stable for every airflow value", STRONG2), other]
    eng, path, g1, _calls = _setup(tmp_path, claims, [_reply((1, FIXED), (2, FIXED2), (3, CONCL_FIXED))])
    _readings(eng, path, None, {"claims": [_backed(FIXED), _backed(CONCL_FIXED), _claim(FIXED2, FIXED2)]})
    out = _run(eng, path, g1)
    text = path.read_text(encoding="utf-8")
    assert FIXED in text and STRONG2 in text and FIXED2 not in text
    assert sorted(out["claim_grounding"]["unsupported"]) == sorted([claims[1]["claim"], other["claim"]])
