"""A claim the claim check found nothing for is read once more against the sources before anything is listed, corrected or
taken out (``Engine._read_doubted_again``, ``citation_support.second_reading``): the check sees a few passages of each
source, picked for the sentences that cite it, and a missing quote says nothing about the source. A claim is backed only
by a passage FI finds in the source; everything else stays as the check found it. No model is called."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest

from core import citation_support as cs
from core.engine_base import _listed_once, _unsupported_still_in

CITED = "Marsh counts the cars that pass a toll booth in one year [1]."
OPEN = "Her longest queue holds forty cars on a summer evening."
FALSE = "Her booth closes whenever snow falls."
RUN = "The simulated booth serves one car at a time."
PAPER = f"# Toll booths\n\n## Introduction\n\n{CITED} {OPEN} {FALSE}\n\n## Methods\n\n{RUN}\n"
SHOWN = "the longest queue of the year held forty cars on an evening in July"
FILLER = " ".join(f"On day {n} the cars that pass the toll booth were counted again over the year." for n in range(400))
TEXT = f"{FILLER}\n\nLater in the record, {SHOWN}, and it cleared by midnight.\n\n{FILLER}"


def _run(tmp_path: Path, claims: list[dict[str, Any]], verdicts: Any, paper: str = PAPER,
         retraction: str = "", **state: Any):
    """The claim check with ``claims`` as its answer; ``verdicts(line id, line)`` answers the second reading."""
    from tests.test_claim_check import _engine

    eng = _engine(tmp_path)
    second: list[str] = []

    async def chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        if "may rest on [" not in prompt:
            ids = {" ".join(said.split()): i for i, said in re.findall(r"<<(\d+\.\d+)>>\s*([^<\n]+)", prompt)}
            return json.dumps({"claims": [{**c, "where": [ids[w] for w in c["where"]]} for c in claims], "summary": "s"})
        second.append(prompt)
        lines = re.findall(r"^(c\d+\.\d) \| (may rest on .*)$", prompt, re.M)
        return json.dumps({"verdicts": [{"id": i, **verdicts(line)} for i, line in lines]})

    eng._chat = chat  # type: ignore[assignment,method-assign]
    path = tmp_path / "paper" / "paper.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(paper, encoding="utf-8")
    literature = [{"content": TEXT, "metadata": {"title": "A year at a toll booth", "authors": ["Ann Marsh"], "doi": "10.1/t",
                                                 "source": "crossref", "content_quality": "full_text", "retraction": retraction}}]
    out = asyncio.run(eng._node_claim_check({"topic": "toll booths", "paper_md": str(path), "literature": literature,
                                             "result_json": {"wait": 0.2}, **state}))  # type: ignore[arg-type]
    return out["claim_grounding"]["claims"], second


def _no(_line: str) -> dict[str, Any]:
    return {"supported": False, "quote": "", "why": "the text does not say it"}


def _shown(line: str) -> dict[str, Any]:
    return {"supported": True, "quote": SHOWN, "why": ""} if "forty cars" in line.split(" | ")[1] else _no(line)


def _claim(text: str, basis: str = "unsupported", **more: Any) -> dict[str, Any]:
    fault = {"fault": "wording"} if basis == "unsupported" else {"fault": None}
    return {"claim": text.rstrip("."), "basis": basis, **fault, "evidence": "no source shown says it",
            "where": [text], **more}


def test_a_true_sentence_outside_the_passages_shown_is_backed_and_a_false_one_stays(tmp_path: Path) -> None:
    """Old code: both were listed as not supported."""
    claims, second = _run(tmp_path, [_claim(OPEN), _claim(FALSE)], _shown)
    assert len(second) == 1 and SHOWN in second[0]  # the passage nearest to the sentence is what the reader gets
    assert [(c["basis"], c["fault"]) for c in claims] == [("citation", None), ("unsupported", "wording")]
    assert claims[0]["quote"] == SHOWN and str(claims[0]["citation_index"]) == "1"
    assert claims[1]["read_again"] is True


def test_the_reader_is_told_what_was_doubted(tmp_path: Path) -> None:
    _claims, second = _run(tmp_path, [_claim(FALSE)], _no)
    line = next(ln for ln in second[0].splitlines() if ln.startswith("c1.1 |"))
    assert "doubted: Her booth closes whenever snow falls -- no source shown says it" in line
    assert f"the sentence before it: {OPEN}" in line


def test_a_quote_that_is_not_in_the_source_backs_nothing(tmp_path: Path) -> None:
    claims, _second = _run(tmp_path, [_claim(FALSE)],
                           lambda _line: {"supported": True, "quote": "the booth closes whenever snow falls on the road"})
    assert (claims[0]["basis"], claims[0]["fault"]) == ("unsupported", "wording")


def test_a_backed_claim_without_a_quote_is_looked_up_not_listed(tmp_path: Path) -> None:
    """The check calls the claim backed and gives no quote, as it is told to for a sentence with a citation; one of the
    claim's sentences has none. Old code: listed, 'no passage of its source was given that shows it'."""
    both = _claim("Marsh counts the cars for a year and her longest queue holds forty", "citation", citation_index=1,
                  quote="", where=[CITED, OPEN])
    claims, second = _run(tmp_path, [both], _shown)
    assert claims[0]["basis"] == "citation" and claims[0]["quote"] == SHOWN
    line = next(ln for ln in second[0].splitlines() if ln.startswith("c1.1 |"))
    assert line.count(OPEN) == 1 and "doubted:" not in line  # nothing was doubted: only its quote was missing


def test_what_the_study_did_clears_only_a_claim_that_lacked_its_quote(tmp_path: Path) -> None:
    def own(_line: str) -> dict[str, Any]:
        return {"supported": False, "quote": "", "why": "own study"}

    claims, _ = _run(tmp_path, [_claim(RUN, "citation", citation_index=1, quote="")], own)
    assert claims[0]["basis"] == "citation" and claims[0]["fault"] is None
    claims, _ = _run(tmp_path, [_claim(RUN)], own)
    assert claims[0]["basis"] == "unsupported"


def test_a_finding_about_the_study_is_not_asked_again(tmp_path: Path) -> None:
    claims, second = _run(tmp_path, [_claim(RUN, about="study")], _shown)
    assert not second and claims[0]["basis"] == "unsupported"


def test_a_number_no_result_holds_is_not_backed_by_a_source_with_the_same_number(tmp_path: Path) -> None:
    """The study's own value is another one: a source that gives forty for its own booth does not make it this study's."""
    claims, second = _run(tmp_path, [_claim(OPEN, fault="number")], _shown)
    assert not second and [(c["basis"], c["fault"]) for c in claims] == [("unsupported", "number")]


def test_a_claim_on_a_retracted_source_is_not_asked_again(tmp_path: Path) -> None:
    claims, second = _run(tmp_path, [_claim(OPEN, "citation", citation_index=1, quote=SHOWN)], _shown, retraction="retracted")
    assert not second and {(c["basis"], c["fault"]) for c in claims} == {("unsupported", "no_source")}


def test_a_failed_second_reading_leaves_the_claims_as_they_were(tmp_path: Path) -> None:
    def fails(_line: str) -> dict[str, Any]:
        raise TimeoutError("the provider did not answer")

    claims, second = _run(tmp_path, [_claim(OPEN)], fails)
    assert len(second) == 1
    assert claims[0]["basis"] == "unsupported" and "read_again" not in claims[0]


def test_a_claim_read_again_is_not_asked_about_in_the_next_round(tmp_path: Path) -> None:
    first, _ = _run(tmp_path, [_claim(FALSE)], _no)
    claims, second = _run(tmp_path, [_claim(RUN, "experiment")], _shown, claim_grounding={"claims": first})
    assert not second
    assert [c["basis"] for c in claims] == ["experiment", "unsupported"]


# --- one sentence, one finding ------------------------------------------------------------------------------------------

def _found(claim: str, fault: str = "wording", passage: str = FALSE) -> dict[str, Any]:
    return {"claim": claim, "basis": "unsupported", "fault": fault, "about": None, "evidence": "e", "read_again": True,
            "where": [{"id": "1.3", "section": "Introduction", "passage": passage}]}


def test_the_same_finding_in_other_words_is_listed_once(tmp_path: Path) -> None:
    """Old code: matched by the claim's words alone, so one sentence stood in the list twice."""
    now = {**_claim("The booth is closed on every snowy day"), "where": [FALSE]}
    claims, _second = _run(tmp_path, [now], _no, claim_grounding={"claims": [_found("Snow shuts Marsh's booth")]})
    assert [c["claim"] for c in claims] == ["The booth is closed on every snowy day"]


def test_an_earlier_finding_stands_when_another_part_of_its_sentence_is_backed(tmp_path: Path) -> None:
    """One sentence says two things. The earlier check doubted the second; this one doubts the first, and the source shows it."""
    both = "Her longest queue holds forty cars on a summer evening, and it never clears by midnight."
    now = {**_claim("Her longest queue holds forty cars"), "where": [both]}
    earlier = _found("The queue never clears by midnight", passage=both)
    claims, _second = _run(tmp_path, [now], _shown, paper=PAPER.replace(OPEN, both), claim_grounding={"claims": [earlier]})
    assert [(c["claim"], c["basis"]) for c in claims] == [
        ("Her longest queue holds forty cars", "citation"), ("The queue never clears by midnight", "unsupported")]


def test_another_fault_or_another_sentence_is_still_carried() -> None:
    earlier = [_found("Snow shuts Marsh's booth")]
    for now in (_found("The booth is closed on every snowy day", "scope"), _found("Forty cars wait", passage=OPEN),
                {**_found("The booth is closed on every snowy day"), "basis": "experiment", "fault": None}):
        assert len(_listed_once([now, *earlier], 1)) == 2


def test_a_claim_that_only_lacked_its_quote_is_not_carried_over_a_later_check_that_backs_its_sentence() -> None:
    """The check had found the claim right and gave no quote; the next one backed its sentence with the study's own results,
    under other words, and the paper still listed the sentence as not supported."""
    lacked = {**_found("The bridge law holds, and forty cars wait", passage=OPEN), "looked_up": True}
    now = {**_found("The longest queue is forty cars", passage=OPEN), "basis": "experiment", "fault": None}
    assert _unsupported_still_in(PAPER, [lacked], [now]) == []
    # still carried: nothing said about its sentence, a sentence found wrong, one the check found unsupported itself, and
    # one with another sentence that this check left out
    assert len(_unsupported_still_in(PAPER, [lacked], [])) == 1
    assert len(_unsupported_still_in(PAPER, [lacked], [{**now, "basis": "unsupported", "fault": "wording"}])) == 1
    assert len(_unsupported_still_in(PAPER, [{**lacked, "looked_up": None}], [now])) == 1
    assert len(_unsupported_still_in(PAPER, [{**lacked, "where": [*lacked["where"], {"passage": CITED}]}], [now])) == 1


# --- which sources a sentence may rest on -------------------------------------------------------------------------------

def _source(label: str, author: str, text: str = "Cars pass the booth and are counted. " * 40, **more: Any) -> cs.Source:
    return cs.Source(label=label, title=f"Work {label}", text=text, full=True, authors=[author], **more)


def test_the_source_given_named_or_cited_before_comes_first_and_the_nearest_second() -> None:
    near = _source("3", "Cole", "Her longest queue holds forty cars on a summer evening, the record says. " * 20)
    sources = {"1": _source("1", "Marsh"), "2": _source("2", "Dole"), "3": near}
    text, before, labels = cs.second_reading(PAPER, [OPEN], "", sources)
    assert (text, before) == (OPEN, CITED) and labels == ["1", "3"]
    assert cs.second_reading(PAPER, [OPEN], "2", sources)[2] == ["2", "3"]


def test_a_retracted_or_unread_source_is_never_offered() -> None:
    sources = {"1": _source("1", "Marsh", retracted=True), "2": _source("2", "Dole", ""),
               "3": cs.Source(label="3", title="Work 3", text=f"FI holds only the record of this work: Rowe. {OPEN}", record_only=True)}
    assert cs.second_reading(PAPER, [OPEN], "1", sources)[2] == []


def test_a_sentence_the_citation_check_left_bare_is_taken_out_when_this_reading_finds_nothing_for_it_either(tmp_path: Path) -> None:
    """A cited sentence is left to the check of the citations. When that found no source for it, its citation went and the
    sentence stayed; old code then listed it in the paper as not supported. A bare sentence the second reading finds in a
    source stays."""
    fi = tmp_path / ".fi"
    fi.mkdir()
    (fi / "citation_check.json").write_text(json.dumps({"unsourced": [OPEN, FALSE]}), encoding="utf-8")
    claims, _second = _run(tmp_path, [_claim(OPEN), _claim(FALSE)], _shown)
    by = {c["claim"]: c for c in claims}
    assert by[OPEN.rstrip(".")]["basis"] == "citation" and by[OPEN.rstrip(".")]["fault"] is None
    assert by[FALSE.rstrip(".")]["fault"] == "no_source"
    from tests.test_claim_check import _engine

    eng = _engine(tmp_path)
    path = tmp_path / "paper" / "paper.md"
    eng._state_unsupported_claims({"paper_md": str(path), "claim_grounding": {"claims": claims, "status": "ok"}})  # type: ignore[arg-type]
    left = path.read_text(encoding="utf-8")
    assert OPEN in left and FALSE not in left
    record = json.loads((fi / "unsupported_claims.json").read_text(encoding="utf-8"))
    assert record["claims"] == [] and FALSE in json.dumps(record), "QUALITY.md lists what was taken out"


def _down(_line: str) -> dict[str, Any]:
    raise RuntimeError("provider down")


@pytest.mark.parametrize("answer", [
    _down, lambda _line: {"supported": None},  # no reading: the call failed, or its reply left the sentence out
    lambda _line: {"supported": True, "quote": "the longest queue held 40 cars in all", "why": ""},  # a passage FI cannot find
    lambda _line: {"supported": False, "quote": "", "why": "own study"},
], ids=["call failed", "left out", "passage not found", "own study"])
def test_a_bare_sentence_stays_when_the_second_reading_did_not_say_that_no_source_says_it(tmp_path: Path, answer: Any) -> None:
    (tmp_path / ".fi").mkdir()
    (tmp_path / ".fi" / "citation_check.json").write_text(json.dumps({"unsourced": [OPEN]}), encoding="utf-8")
    claims, second = _run(tmp_path, [_claim(OPEN)], answer)
    assert len(second) == 1 and claims[0]["basis"] == "unsupported" and claims[0]["fault"] == "wording"
    assert not claims[0].get("not_said")
