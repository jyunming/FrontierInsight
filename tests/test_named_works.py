"""The works a commission names that its sources cite (core/named_works.py), on a made-up tank study: Crossref's answers
are given here, nothing is asked of the network."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from core import commission, named_works
from core.engine_ideas import IdeasStageMixin

BODY = """Tanks drain slowly. Hill et al. [2011] prove useful upper bounds on the drain time of two outlets. The rule of thumb
(Moore and Reed, 1987) is older.
References
Ann Hill, Bo Moore, and Cy Reed. Two outlets drain in step. Journal of Tanks, 3(1):1-9, 2011. doi: 10.1000/two.outlets.
Bo Moore and Cy Reed. A rule of thumb for outlets. Tank Letters, 1987. doi:10.1000/rule.
Dee Poe. Unrelated tanks, 2001. doi: 10.1000/poe.
"""


def _work(doi: str, title: str, year: int, *families: str) -> dict[str, Any]:
    return {"DOI": doi, "title": [title], "issued": {"date-parts": [[year]]}, "container-title": ["Journal of Tanks"],
            "author": [{"given": "A.", "family": f} for f in families]}


WORKS = [_work("10.1000/two.outlets", "Two outlets drain in step", 2011, "Hill", "Moore", "Reed"),
         _work("10.1000/rule", "A rule of thumb for outlets", 1987, "Moore", "Reed"),
         _work("10.1000/poe", "Unrelated tanks", 2001, "Poe")]


def _crossref(works: list[dict[str, Any]] | int, asked: list[str] | None = None) -> httpx.MockTransport:
    def answer(request: httpx.Request) -> httpx.Response:
        if asked is not None:
            asked.append(request.url.params["filter"])
        if isinstance(works, int):
            return httpx.Response(works)
        return httpx.Response(200, json={"message": {"items": works}})
    return httpx.MockTransport(answer)


@pytest.mark.parametrize("said, families, year, named", [
    ("control at two outlets is credited to Hill, Moore and Reed", ["Hill", "Moore", "Reed"], "2011", True),
    ("the Moore-Reed rule", ["Moore", "Reed"], "1987", True),
    ("the rule of Bo Moore and Cy Reed (1987)", ["Moore", "Reed"], "1987", True),
    ("the rule of Moore and Reed (1990)", ["Moore", "Reed"], "1987", False),  # another of their works
    ("the rule of Hill, Moore and Reed", ["Moore", "Reed"], "1987", False),
    ("the rule of Moore, Reed and Hill", ["Moore", "Reed"], "1987", False),
    ("Moore measured what Hill and later Reed did not", ["Moore", "Reed"], "1987", False),
    ("a review (Hill et al., Tank Reviews 8, 2011)", ["Hill", "Moore", "Reed", "Poe"], "2011", True),
    ("a review (Hill et al., Tank Reviews 8, 2012)", ["Hill", "Moore", "Reed", "Poe"], "2011", False),
    ("a poe of tanks in 2001", ["Poe"], "2001", False), ("as Poe (2001) says", ["Poe"], "2001", True),
    ("as Poe says", ["Poe"], "2001", False), ("Müller and Ibáñez", ["Muller", "Ibanez"], "1999", True)])
def test_a_text_names_a_work_by_its_authors_together(said: str, families: list[str], year: str, named: bool) -> None:
    assert named_works.names_it(said, families, year) is named


@pytest.mark.asyncio
async def test_a_work_the_commission_names_and_a_source_lists_can_be_cited_through_that_source() -> None:
    asked: list[str] = []
    got, why = await named_works.entries_for("Control at two outlets is credited to Hill, Moore and Reed.",
                                             [("A made-up tank note", BODY)], transport=_crossref(WORKS, asked))
    assert why == "" and len(asked) == 1 and asked[0].count("doi:") == 3, "one lookup of the listed DOIs"
    # "Moore and Reed" stands in those words too, but as two of the three authors: their own work is not named
    assert [e["metadata"]["title"] for e in got] == ["Two outlets drain in step"]
    entry = got[0]
    assert entry["metadata"]["authors"] == ["A. Hill", "A. Moore", "A. Reed"] and entry["metadata"]["year"] == "2011"
    assert entry["metadata"]["doi"] == "10.1000/two.outlets"
    assert 'FI has not read this work' in entry["content"] and '"A made-up tank note"' in entry["content"]
    assert "Hill et al. [2011] prove useful upper bounds on the drain time of two outlets." in entry["content"]
    assert "Tanks drain slowly" not in entry["content"]


@pytest.mark.asyncio
async def test_what_cannot_be_told_is_left_out() -> None:
    text = "credited to Moore and Reed"
    twice = [*WORKS, _work("10.1000/poe", "The rule again", 1990, "Moore", "Reed")]
    assert (await named_works.entries_for(text, [("Note", BODY)], transport=_crossref(twice)))[0] == []
    got, why = await named_works.entries_for(text, [("Note", BODY)], transport=_crossref(500))
    assert got == [] and "500" in why
    assert await named_works.entries_for(text, [("Note", "no list of works here, doi: 10.1000/rule")]) == ([], "")
    known = await named_works.entries_for(text, [("Note", BODY)], {"A Rule of Thumb for Outlets"}, transport=_crossref(WORKS))
    assert known == ([], "")


def test_the_commissions_own_words_leave_out_its_sources() -> None:
    data = {"question": "How fast?", "doubts": ["credited to Hill and Moore"], "known_values": [
        {"name": "drain constant", "value": 0.25, "passage": "Poe and Reed say so", "source": {"title": "T", "file": "f.md"}}]}
    said = commission.words_of(data)
    assert "How fast?" in said and "Hill and Moore" in said and "drain constant" in said
    assert "Poe" not in said and "f.md" not in said


class _Study(IdeasStageMixin):
    def __init__(self, **knowledge: Any) -> None:
        self.config = SimpleNamespace(knowledge=SimpleNamespace(**{"enabled": True, "offline": False, **knowledge}))
        self._log = logging.getLogger("test")

    def _commission_data(self) -> dict[str, Any]:
        return {"question": "Is control at two outlets, credited to Hill, Moore and Reed, kept?", "known_values": []}


@pytest.mark.asyncio
async def test_the_literature_step_adds_them_once_and_never_without_a_network(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    real = named_works.entries_for

    async def entries_for(*args: Any, **kw: Any) -> Any:
        return await real(*args, **kw, transport=_crossref(WORKS))

    monkeypatch.setattr(named_works, "entries_for", entries_for)
    given = [{"content": BODY, "metadata": {"title": "A made-up tank note", "source": "user_supplied"}}]
    once = await _Study()._works_the_commission_names(given)
    assert [e["metadata"]["title"] for e in once] == ["A made-up tank note", "Two outlets drain in step"]
    assert await _Study()._works_the_commission_names(once) == once
    # a long source: its entry holds the first part only, the whole text is in the study's folder
    (tmp_path / "whole.txt").write_text(BODY, encoding="utf-8")
    cut = [{"content": BODY[:30], "metadata": {**given[0]["metadata"], "full_text_path": str(tmp_path / "whole.txt")}}]
    assert len(await _Study()._works_the_commission_names(cut)) == 2
    assert await _Study(offline=True)._works_the_commission_names(given) == given
    assert await _Study(enabled=False)._works_the_commission_names(given) == once, "no store is needed to ask what a DOI is"


def _listing(*lines: str) -> str:
    return "References\n" + "\n".join(lines) + "\n"


@pytest.mark.asyncio
async def test_words_that_fit_two_listed_works_add_neither() -> None:
    body = "Hill et al. (2011) show it.\n" + _listing("Hill, Moore, Reed. A. doi: 10.1000/a.", "Hill, Poe, Kay. B. doi: 10.1000/b.")
    works = [_work("10.1000/a", "A", 2011, "Hill", "Moore", "Reed"), _work("10.1000/b", "B", 2011, "Hill", "Poe", "Kay")]
    got, _why = await named_works.entries_for("The bound is due to Hill et al. (2011).", [("Note", body)], transport=_crossref(works))
    assert got == []
    assert named_works.name_stretches("due to Hill et al. (2011)", ["Hill", "Moore", "Reed"], "2011")


def test_words_between_two_names_must_look_like_given_names() -> None:
    assert not named_works.names_it("Hill worked with Moore in 2011.", ["Hill", "Moore"], "2011")
    assert named_works.names_it("Hill, Moore (2011) showed it.", ["Hill", "Moore"], "2011")
    assert named_works.names_it("Ann Hill and Bo Moore (2011).", ["Hill", "Moore"], "2011")
    assert named_works.names_it("Hill and Bo Moore (2011).", ["Hill", "Moore"], "2011")


def test_a_sentence_is_about_this_work_only() -> None:
    body = ("Hill and Moore (2011a) established the bound. Hill and Poe (2011b) contradicted it. Hill et al. (2011) is a "
            "review.\nReferences\nx")
    assert named_works.sentences_about(body, ["Hill", "Moore"], "2011") == ["Hill and Moore (2011a) established the bound."]
    assert named_works.sentences_about(body, ["Hill", "Poe"], "2011") == ["Hill and Poe (2011b) contradicted it."]
    assert named_works.sentences_about(body, ["Hill", "Moore", "Reed"], "2011") == ["Hill et al. (2011) is a review."]
    assert named_works.sentences_about("Poe (2001) says so. Poe's 2001 value.\nReferences", ["Poe"], "2001") == [
        "Poe (2001) says so.", "Poe's 2001 value."]
    assert named_works.sentences_about("Hill, Moore and Reed (2011) say so.\nReferences", ["Hill", "Moore"], "2011") == []
    # another work of the same first author, year and shape: the sentences cannot be told apart
    other = [{"families": ["Hill", "Moore"], "year": "2011"}]
    assert named_works.sentences_about(body, ["Hill", "Moore"], "2011", other) == []
    other3 = [{"families": ["Hill", "Poe", "Kay"], "year": "2011"}]
    assert named_works.sentences_about(body, ["Hill", "Moore", "Reed"], "2011", other3) == []
    assert named_works.sentences_about(body, ["Hill", "Moore"], "2011", other3) != []


@pytest.mark.asyncio
async def test_the_other_works_crossref_returned_tell_two_citations_apart() -> None:
    body = "Hill and Moore (2011a) say so. Hill and Moore (2011b) not.\n" + _listing("Hill. A. doi: 10.1000/a.", "Hill. B. doi: 10.1000/b.")
    works = [_work("10.1000/a", "A", 2011, "Hill", "Moore"), _work("10.1000/b", "B", 2011, "Hill", "Moore")]
    assert (await named_works.entries_for("by Hill and Moore (2011)", [("Note", body)], transport=_crossref(works)))[0] == []


@pytest.mark.asyncio
async def test_a_work_with_no_sentence_to_show_is_left_out() -> None:
    body = "The bound remains stable [12].\n" + _listing("[12] Hill, Moore. A. doi: 10.1000/a.")
    works = [_work("10.1000/a", "A", 2011, "Hill", "Moore")]
    assert (await named_works.entries_for("by Hill and Moore (2011)", [("Note", body)], transport=_crossref(works)))[0] == []


@pytest.mark.parametrize("heading", ["## References", "**References**", "### 7. References", "# Bibliography", "References"])
def test_a_markdown_reference_heading_is_recognised(heading: str) -> None:
    assert named_works.listed_dois(f"Text.\n\n{heading}\n\n1. A. doi: 10.1000/a.\n") == ["10.1000/a"]
    assert named_works.listed_dois("The references of 10.1000/z are many.\nNo heading.\n") == []


@pytest.mark.asyncio
async def test_the_lookup_is_bounded_in_number_and_in_time(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    dois = [f"10.1000/d{i}" for i in range(named_works.MAX_DOIS + 5)]
    body = "Text.\n" + _listing(*(f"x doi: {d}." for d in dois))
    asked: list[str] = []
    got, why = await named_works.entries_for("by Hill", [("Note", body)], transport=_crossref([], asked))
    assert got == [] and "5 DOI" in why and "200" in why
    assert sum(a.count("doi:") for a in asked) == named_works.MAX_DOIS

    async def slow(*_a: Any, **_k: Any) -> Any:
        await asyncio.sleep(5)

    monkeypatch.setattr(named_works._retractions, "records_of", slow)
    monkeypatch.setattr(named_works, "LOOKUP_SECONDS", 0.05)
    assert await named_works.entries_for("by Hill", [("Note", body)]) == ([], "the lookup took longer than 0.05 s")


def _named_entry(title: str = "Two outlets drain in step") -> dict[str, Any]:
    return {"content": f"{title}\n\nFI has not read this work. - Hill et al. [2011] prove it. (\"A made-up tank note\")",
            "metadata": {"title": title, "authors": ["A. Hill", "A. Moore"], "year": "2011", "venue": "Journal of Tanks",
                         "doi": "10.1000/two.outlets", "source": named_works.SOURCE, "listed_in": ["A made-up tank note"]}}


def test_the_paper_the_slides_and_the_poster_say_how_such_a_work_is_known() -> None:
    from core import engine_base as eb
    from generation import poster
    note = ' (known here only through "A made-up tank note"; not read for this study)'
    lit = [{"content": "Tank note full text. " * 20, "metadata": {"title": "A made-up tank note", "source": "user_supplied"}},
           _named_entry()]
    body, ordered, _dropped, _map = eb._finalize_paper_sources_numbered("# T\n\nIt is stated [2].\n", lit, "external")
    line = next(x for x in body.splitlines() if x.startswith("1. "))
    assert line.endswith("DOI: 10.1000/two.outlets" + note) and "Two outlets drain in step" in line
    # the citation check's later renumbering writes the lines again from the literature: the note stays
    again, _o = eb._finalize_after_citation_edits(body, ordered, "external")
    assert note in again and again.count(note) == 1
    slide = eb.render_references_marp_slide(eb.build_references(ordered), paper_md=body)
    assert note in slide
    assert note in poster._band_entry(eb.build_references(ordered)[0], "1")
    plain = eb.build_references([lit[0]])
    assert "known here only" not in eb._ref_citation_text(plain[0])


def test_the_claim_check_is_shown_that_the_work_was_not_read() -> None:
    from core import engine_base as eb
    # and the writer: told of a work's place in the field, it wrote how the work's model behaves, which no text at hand says
    assert "Two outlets drain in step [not read]" in eb._format_lit_from_state(
        {"literature": [_named_entry()]}, mark_thin=True)  # type: ignore[typeddict-item]
    meta = _named_entry()["metadata"]
    assert eb._claim_source_block("2", meta, "t", []).startswith("[2] Two outlets drain in step [not read: what another source says of it]")
    assert "not read" not in eb._claim_source_block("2", {"title": "Other"}, "t", [])


@pytest.mark.asyncio
async def test_a_sentence_of_a_source_that_does_not_list_the_work_is_not_shown_for_it() -> None:
    lists = "References\nHill, Moore, Reed. Two outlets drain in step. doi: 10.1000/two.outlets.\n"
    other = "Hill et al. (2011) measured rain on roofs.\nReferences\nHill, Kay, Poe. Rain on roofs. 2011.\n"
    named = "The bound is due to Hill, Moore and Reed."
    got, _why = await named_works.entries_for(named, [("Lists it", lists), ("Speaks of another", other)],
                                              transport=_crossref(WORKS))
    assert got == []  # the listing source says nothing of it, and the other one's sentence is about another work
    got, _why = await named_works.entries_for(named, [("Lists it", "Hill et al. (2011) prove it.\n" + lists),
                                                      ("Speaks of another", other)], transport=_crossref(WORKS))
    assert got[0]["metadata"]["listed_in"] == ["Lists it"] and "roofs" not in got[0]["content"]


@pytest.mark.asyncio
async def test_a_work_looked_up_with_the_store_off_is_asked_for_its_retraction_too(monkeypatch: pytest.MonkeyPatch) -> None:
    from core import retractions

    asked: list[list[Any]] = []

    async def check(entries: list[Any], **_kw: Any) -> Any:
        asked.append(entries)
        return [{**e, "metadata": {**e["metadata"], "retraction": retractions.RETRACTED}} for e in entries], []

    monkeypatch.setattr(retractions, "check_literature", check)
    given = {"content": BODY, "metadata": {"title": "A made-up tank note", "source": "user_supplied"}}
    work = {"content": "x", "metadata": {"title": "Two outlets drain in step", "source": named_works.SOURCE}}
    out = await _Study(enabled=False)._check_retractions([given, work], 1)
    assert asked == [[work]] and out[0] == given and out[1]["metadata"]["retraction"] == retractions.RETRACTED
    assert await _Study(enabled=False)._check_retractions([given], 1) == [given]
    assert await _Study(offline=True)._check_retractions([given, work], 1) == [given, work] and len(asked) == 1


def _registry(records: dict[str, Any], asked: list[str] | None = None) -> httpx.MockTransport:
    """doi.org's answers: a CSL record per DOI, a status, or no answer at all; Crossref holds none of them."""
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"items": []}})
        doi = request.url.path.lstrip("/").lower()
        if asked is not None:
            asked.append(doi)
        found = records.get(doi, 404)
        if found is None:
            raise httpx.ConnectError("no network", request=request)
        return httpx.Response(found) if isinstance(found, int) else httpx.Response(200, json=found)
    return httpx.MockTransport(answer)


def _csl(title: str, year: int, venue: str | None, *families: str) -> dict[str, Any]:
    return {"title": title, "issued": {"date-parts": [[year]]}, "container-title": venue,
            "author": [{"given": "Ann", "family": f} for f in families]}


def _supplied(title: str, **meta: Any) -> dict[str, Any]:
    return {"content": "text", "metadata": {"source": "user_supplied", "title": title, **meta}}


@pytest.mark.asyncio
async def test_a_supplied_source_with_only_an_identifier_gets_its_authors_year_and_journal(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine_base import _format_lit_header

    monkeypatch.undo()  # the real lookup, answered below
    records = {"10.48550/arxiv.2601.00001": _csl("Two outlets drain in step", 2026, "ArXiv", "Hill", "Moore"),
               "10.1000/rule": _csl("A rule of <i>thumb</i> for outlets", 1987, "Tank Letters", "Moore", "Reed")}
    sources = [_supplied("Two Outlets Drain in Step", arxiv_id="2601.00001v2"),
               _supplied("A rule of thumb for outlets", doi="10.1000/rule", year="1988")]
    out, why = await named_works.fill_in(sources, transport=_registry(records))
    assert not why
    assert _format_lit_header(out[0]["metadata"], 1) == (
        "[1] Ann Hill & Ann Moore (2026). Two Outlets Drain in Step\n    arXiv:2601.00001v2.")
    assert out[1]["metadata"]["authors"] == ["Ann Moore", "Ann Reed"] and out[1]["metadata"]["venue"] == "Tank Letters"
    assert out[1]["metadata"]["year"] == "1988"  # what the source came with stays
    assert "authors" not in sources[0]["metadata"]

@pytest.mark.parametrize("given, registered, same", [
    ("How much can two outlets speed up the tank's drain?", "How much can two outlets speed up the tank's slow drain?", True),
    ("Two outlets drain in step", "Two outlets drain in step: a study of tanks and their many valves", True),
    ("Does pressure increase outlet flow?", "Does outlet flow increase pressure?", False),
    ("Two outlets drain in step", "Two outlets of a tank never drain", False), ("", "Unrelated tanks", False)])
def test_a_title_changed_a_little_is_still_the_same_work(given: str, registered: str, same: bool) -> None:
    assert named_works._same_title(given, registered) is same


@pytest.mark.asyncio
async def test_nothing_is_taken_from_another_work_or_asked_without_need(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    asked: list[str] = []
    records = {"10.1000/other": _csl("Unrelated tanks", 2001, "Tank Letters", "Poe"), "10.1000/down": None, "10.1000/odd": 500}
    sources = [_supplied("Two outlets drain in step", doi="10.1000/other"), _supplied("A second source of ours", doi="10.1000/down"),
               _supplied("A third source of ours", doi="10.1000/odd"), _supplied("A fourth one", doi="10.1000/none"),
               _supplied("No identifier"), _supplied("Complete", doi="10.1000/full", authors=["A. Hill"], year="2001", venue="J"),
               {"content": "found", "metadata": {"source": "openalex", "title": "Found", "doi": "10.1000/found"}}]
    out, why = await named_works.fill_in(sources, transport=_registry(records, asked))
    assert out == sources and sorted(asked) == ["10.1000/down", "10.1000/none", "10.1000/odd", "10.1000/other"]
    assert len(why) == 5 and "another title: Unrelated tanks" in why[0] and "no connection" in why[1]
    assert why[4] == "No identifier: it does not read as a paper"


@pytest.mark.asyncio
@pytest.mark.parametrize("offline", [False, True])
async def test_the_literature_step_fills_the_references_unless_offline(monkeypatch: pytest.MonkeyPatch, offline: bool) -> None:
    from core import retractions

    async def answer(doi: str, *, transport: Any = None) -> tuple[dict[str, Any], str]:
        return _csl("A rule of thumb for outlets", 1987, "Tank Letters", "Moore"), ""

    async def none_held(*_a: Any, **_k: Any) -> Any:
        return {}, ""

    monkeypatch.setattr(retractions, "records_of", none_held)
    monkeypatch.setattr(retractions, "reference_of", answer)
    engine = SimpleNamespace(config=SimpleNamespace(knowledge=SimpleNamespace(offline=offline)), _log=logging.getLogger("t"))
    out = await IdeasStageMixin._fill_in_the_references(engine, [_supplied("A rule of thumb for outlets", doi="10.1000/rule")])
    assert out[0]["metadata"].get("authors") == (None if offline else ["Ann Moore"])


@pytest.mark.parametrize("issued, year", [({"date-parts": [[2020, 5]]}, "2020"), ("2020", "2020"), ([2020], "2020"), ("n.d.", ""),
                                          ({"date-parts": [[None]]}, ""), ({"date-parts": []}, ""), (None, ""), (7, "")])
def test_a_record_of_any_shape_is_read(issued: Any, year: str) -> None:
    got = named_works._cited_from({"title": ["Two outlets"], "issued": issued, "container-title": [],
                                   "author": [{"literal": "The Tank Society"}, {"given": "Ann", "family": "Hill"}]})
    assert got == {"title": "Two outlets", "authors": ["The Tank Society", "Ann Hill"], "year": year, "venue": ""}


def test_a_list_with_an_author_it_does_not_name_gives_no_authors() -> None:
    assert named_works._cited_from({"title": "T", "author": [{"family": "Hill"}, {"given": "Bo"}]})["authors"] == []
    assert named_works._cited_from({"title": "T", "author": "Hill"})["authors"] == []


def _record(title: str = "A rule of thumb for outlets", doi: str = "10.1000/rule", **changes: Any) -> dict[str, Any]:
    return {"title": title, "authors": ["B. Moore", "C. Reed"], "year": "1987", "doi": doi, **changes}


@pytest.mark.asyncio
async def test_a_work_given_by_its_record_alone_is_held_with_what_the_registry_says(monkeypatch: pytest.MonkeyPatch) -> None:
    from core import engine_base as eb

    monkeypatch.undo()
    records = {"10.1000/rule": _csl("A rule of <i>thumb</i> for outlets", 1986, "Tank Letters", "MOORE", "REED")}
    out, why = await named_works.record_entries([_record()], [("A note", "Nothing on it.")], transport=_registry(records))
    assert not why and len(out) == 1
    others, _why = await named_works.record_entries([_record(authors=["D. Poe"])], [], transport=_registry(records))
    assert others[0]["metadata"]["authors"] == ["Ann MOORE", "Ann REED"], "other people: the record decides"
    meta, text = out[0]["metadata"], out[0]["content"]
    assert meta["source"] == named_works.RECORD and meta["authors"] == ["B. Moore", "C. Reed"]
    assert meta["year"] == "1986" and meta["venue"] == "Tank Letters"  # the record's, not what was typed
    assert "FI has not read this work" in text and "B. Moore, C. Reed. A rule of thumb for outlets. Tank Letters, 1986." in text
    assert "10.1000" not in text, "a digit of the identifier would count as a number the work states"
    # what the writer, the claim check and the References say of it
    assert "[not read]" in eb._format_lit_from_state({"literature": out}, mark_thin=True)  # type: ignore[typeddict-item]
    assert "[not read: its library record only]" in eb._claim_source_block("1", meta, text, [])
    line = eb._ref_citation_text(eb.build_references(out)[0])
    assert line.endswith("DOI: 10.1000/rule (not read for this study)")
    credit = "# T\n\nThe rule of thumb for outlets goes back to work that two later authors extended to many tanks [1].\n"
    assert eb._title_only_sentences(credit, {"1": (meta, text)}) == [], "the citation check judges it, not a count of words"


@pytest.mark.asyncio
async def test_the_records_crossref_holds_are_asked_in_one_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.host)
        if request.url.host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"items": WORKS}})
        return httpx.Response(200, json=_csl("A tank on arXiv", 2024, "ArXiv", "Kay"))

    works = [_record("Two outlets drain in step", "10.1000/two.outlets"), _record(), _record("Unrelated tanks", "10.1000/poe"),
             _record("A tank on arXiv", "", arxiv_id="2401.00001")]
    out, why = await named_works.record_entries(works, [], transport=httpx.MockTransport(answer))
    assert why == [] and asked == ["api.crossref.org", "doi.org"], "one by one, some are refused for too many requests"
    assert [e["metadata"]["year"] for e in out] == ["2011", "1987", "2001", "2024"]
    assert out[0]["metadata"]["authors"] == ["A. Hill", "A. Moore", "A. Reed"] and out[0]["metadata"]["venue"] == "Journal of Tanks"


@pytest.mark.asyncio
async def test_a_record_of_another_work_and_a_work_without_a_record_are_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    records = {"10.1000/other": _csl("Unrelated tanks", 2001, "Tank Letters", "Poe"), "10.1000/down": None}
    works = [_record("Two outlets drain in step", "10.1000/other"), _record("A second rule of ours", "10.1000/down"), _record()]
    out, why = await named_works.record_entries(works, [], {"A Rule of Thumb for Outlets"}, transport=_registry(records))
    assert out == [], "nothing confirms the second; the third is in the literature already"
    assert len(why) == 2 and "left out" in why[0] and "Unrelated tanks" in why[0]
    assert "no library record of 'A second rule of ours'" in why[1] and "left out" in why[1]
    asked: list[str] = []
    out, why = await named_works.record_entries(works[:1], [], offline=True, transport=_registry(records, asked))
    assert out == [] and asked == [] and "offline" in why[0]
    # a text at hand that lists the work and speaks of it shows that it exists, but not that this identifier is its own
    lists = "Moore and Reed (1987) introduced the law.\nReferences\nMoore, Reed. A second rule of ours. 1987.\n"
    out, why = await named_works.record_entries(works[1:2], [("Lists it", lists)], transport=_registry(records))
    assert out[0]["metadata"]["source"] == named_works.SOURCE and not out[0]["metadata"]["doi"] and "only through" in why[0]


@pytest.mark.asyncio
async def test_an_answer_that_came_too_late_is_asked_for_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.host)
        if asked.count("doi.org") == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json=_csl("A tank on arXiv", 2024, "ArXiv", "Kay"))

    work = _record("A tank on arXiv", "", arxiv_id="2401.00001")
    out, why = await named_works.record_entries([work], [], transport=httpx.MockTransport(answer))
    assert why == [] and len(out) == 1 and asked == ["doi.org", "doi.org"]


@pytest.mark.asyncio
async def test_a_book_without_an_identifier_is_looked_up_by_title_author_and_year(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    held = [{"title": "The tank book", "author_name": ["B. Moore"], "publish_year": [1987]},
            {"title": "The Tank Book", "subtitle": "A primer", "author_name": ["Bo Moore", "Cy Reed"], "publish_year": [1987, 1999]}]

    async def ask(status: int = 200, **changes: Any) -> tuple[Any, Any]:
        def answer(request: httpx.Request) -> httpx.Response:
            assert request.url.host == "openlibrary.org" and request.url.params["title"] == "The tank book"
            return httpx.Response(status, json={"docs": held})
        return await named_works.record_entries([_record("The tank book: A primer", "", **changes)], [], transport=httpx.MockTransport(answer))

    out, why = await ask()
    assert why == [] and out[0]["metadata"]["source"] == named_works.RECORD
    assert out[0]["metadata"]["authors"] == ["B. Moore", "C. Reed"] and out[0]["metadata"]["year"] == "1987"
    out, _why = await ask(authors=["B. Moore", "D. Poe"])
    assert "Poe" not in " ".join(out[0]["metadata"]["authors"]), "the record decides who wrote it"
    for changes in ({"authors": ["D. Poe"]}, {"year": "1990"}, {"status": 503}):
        out, why = await ask(**changes)
        assert out == [] and "no library record" in why[0], changes
    works = [_record("The tank book", "", authors=[a, b]) for a, b in (("B. Moore", "C. Reed"), ("D. Poe", "E. Hill"))]
    out, _why = await named_works.record_entries(works, [], transport=httpx.MockTransport(
        lambda _r: httpx.Response(200, json={"docs": held})))
    assert [e["metadata"]["authors"][0] for e in out] == ["B. Moore"], "another work of the same title is not taken for it"


@pytest.mark.asyncio
async def test_a_source_that_lists_such_a_work_and_speaks_of_it_is_what_it_is_known_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    records = {"10.1000/rule": _csl("A rule of thumb for outlets", 1987, "Tank Letters", "Moore", "Reed")}
    lists = "Moore and Reed (1987) introduced the half-width law.\nReferences\nMoore, Reed. A rule of thumb for outlets. 1987.\n"
    other = "Moore and Reed (1987) measured rain on roofs.\nReferences\nMoore, Reed. Rain on roofs. 1987.\n"
    letter = "Moore and Reed (1987a) say more.\nReferences\nMoore, Reed. A rule of thumb for outlets. 1987a.\n"
    sources = [("Lists it", lists), ("Speaks of another", other), ("Several of the year", letter)]
    out, _why = await named_works.record_entries([_record()], sources, transport=_registry(records))
    assert out[0]["metadata"]["source"] == named_works.SOURCE and out[0]["metadata"]["listed_in"] == ["Lists it"]
    assert "introduced the half-width law" in out[0]["content"]
    assert "roofs" not in out[0]["content"] and "say more" not in out[0]["content"]


@pytest.mark.asyncio
async def test_the_retraction_of_a_work_held_by_its_record_is_asked_with_the_store_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from core import retractions

    asked: list[Any] = []

    async def check(entries: list[Any], **_kw: Any) -> Any:
        asked.extend(entries)
        return entries, []

    monkeypatch.setattr(retractions, "check_literature", check)
    work = {"content": "x", "metadata": {"title": "A rule of thumb for outlets", "source": named_works.RECORD}}
    await _Study(enabled=False)._check_retractions([work], 1)
    assert asked == [work]
