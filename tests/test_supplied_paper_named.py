"""What a supplied paper is, from what its text prints at its start (core/named_works.py ``fill_in``), on made-up papers
about tanks: a file's name stands for no paper whose own record can be shown. No request reaches a network."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from core import commission, named_works, retractions
from core.engine_base import _ingest_user_dropped_papers, _labelled_sources, _literature_entry, _ref_citation_text, build_references
from core.engine_ideas import IdeasStageMixin

BODY = "\nAbstract\nTanks drain slowly. " + "The level falls in each of the trials. " * 20 + "\nReferences\n[1] D. Poe, Unrelated tanks.\n"
TITLE = "Two outlets drain in step: effects on the flow"
PAPER = "J. Tanks 3 (2011) 1-9\nTwo outlets drain in step:\ne\ufb00ects on the \ufb02ow\nAnn M. Hilla,b, Bo Moorea\naTank Institute" + BODY


def _work(doi: str, title: str, *families: str, **more: Any) -> dict[str, Any]:
    return {"DOI": doi, "title": [title], "issued": {"date-parts": [[2011]]}, "container-title": ["Journal of Tanks"],
            "author": [{"given": "Ann", "family": f} for f in families], "type": "journal-article", **more}


OWN = _work("10.1000/two.outlets", TITLE, "Hill", "Moore")


def _library(works: list[dict[str, Any]], asked: list[httpx.Request] | None = None) -> httpx.MockTransport:
    """Crossref by DOI and by title (every work is near every title), and doi.org for the identifiers arXiv registers."""
    def answer(request: httpx.Request) -> httpx.Response:
        if asked is not None:
            asked.append(request)
        here = {w["DOI"].lower(): w for w in works}
        if request.url.host == "doi.org":
            found = here.get(request.url.path.lstrip("/").lower())
            return httpx.Response(200, json={**found, "title": found["title"][0]}) if found else httpx.Response(404)
        q = request.url.params
        dois = [d.removeprefix("doi:") for d in q.get("filter", "").split(",")]
        items = [w for w in works if not w["DOI"].startswith("10.48550")] if "query.bibliographic" in q else [here[d] for d in dois if d in here]
        return httpx.Response(200, json={"message": {"items": items}})
    return httpx.MockTransport(answer)


@pytest.fixture(autouse=True)
def _the_real_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    async def quick(_s: float) -> None:
        return None

    monkeypatch.undo()  # tests/conftest.py turns the lookups off; here a transport answers them
    monkeypatch.setattr(retractions, "_sleep", quick)


def _file(text: str, name: str = "hill_2011.txt", **meta: Any) -> dict[str, Any]:
    return {"content": text, "metadata": {"source": "user_supplied", "title": name, "title_from_file": True, **meta}}


async def _meta(text: str, works: list[dict[str, Any]], asked: list[httpx.Request] | None = None) -> tuple[dict[str, Any], str]:
    out, why = await named_works.fill_in([_file(text)], transport=_library(works, asked))
    return out[0]["metadata"], "; ".join(why)


@pytest.mark.asyncio
@pytest.mark.parametrize("line", ["", "https://doi.org/10.1000/two.outlets\n"])  # by its title, by the DOI it prints
async def test_a_dropped_paper_is_cited_as_the_work_it_is_and_checked_for_retraction(tmp_path: Path, line: str) -> None:
    """The References printed the file's name for each supplied paper, and none could be checked for a retraction."""
    (tmp_path / "inputs" / "papers").mkdir(parents=True)
    (tmp_path / "inputs" / "papers" / "hill_2011.txt").write_text(line + PAPER, encoding="utf-8")
    lit, _n = _ingest_user_dropped_papers(tmp_path, [], set(), logging.getLogger("t"))
    asked: list[httpx.Request] = []
    library = _library([{**OWN, "updated-by": [{"type": "retraction", "DOI": "10.1000/notice"}]}], asked)
    out, why = await named_works.fill_in(lit, transport=library)
    assert not why and _ref_citation_text(build_references(out)[0]) == (
        f"Ann Hill, Ann Moore (2011). {TITLE}. Journal of Tanks. DOI: 10.1000/two.outlets")
    checked, _rows = await retractions.check_literature(out, transport=library)
    assert checked[0]["metadata"]["retraction"] == "retracted"
    assert not any("hill_2011" in str(r.url) or str(tmp_path.name) in str(r.url) for r in asked)


@pytest.mark.asyncio
@pytest.mark.parametrize("text, work", [
    (f"Repository of tanks\n{TITLE}\nCitation for published version (APA):\nHill, A., & Moore, B. (2011). {TITLE}. 10.1000/two.outlets" + BODY, OWN),
    (f"Ann Hill and Bo Moore\n{TITLE}\nDOI 10.1000/two.outlets\nReceived in May" + BODY, OWN),  # the authors above the title
    (f"{TITLE}\nGarc\u00b4\u0131a, B" + BODY, _work("10.1000/two.outlets", TITLE, "Garc\u00eda")),
    (f"# {TITLE.upper()}\u2217\nANN \u00d8RSTED" + BODY, _work("10.1000/two.outlets", TITLE, "\u00d8rsted")),
    (f"{TITLE}\nMaarten van der Meer1" + BODY, _work("10.1000/two.outlets", TITLE, "van der Meer", given="Maarten")),
    (f"{TITLE}\nAnn Hill" + BODY, {**OWN, "title": ["Two outlets drain in <i>step</i>"], "subtitle": ["Effects on the flow"]}),
    (f"{TITLE}\nAnn Hill" + BODY, {**OWN, "title": ["&lt;title&gt;" + TITLE + "&lt;/title&gt;"]}),
    (f"{TITLE}\nAnn Hill" + BODY, {**OWN, "title": ["RETRACTED: " + TITLE]}),
    (f"Contents lists available at ScienceDirect\nTank Letters\njournal homepage: www.tanks.example\n{TITLE}\nAnn Hill" + BODY,
     {**OWN, "container-title": ["Tank Letters"]}),
    (f"Tank Flows, 18, 1\u20139, 2011\n\u00a9 Author(s) 2011. This work is distributed under\nthe Creative Commons Attribution 4.0 License.\n"
     f"{TITLE}\nAnn Hill" + BODY, {**OWN, "container-title": ["Tank Flows"]}),
    (f"Published as a conference paper at TANKCONF 2011\n{TITLE}\nAnn Hill" + BODY, OWN),
    (f"---\nsource: a library\ntitle: {TITLE}\nauthors: Ann Hill\n---\n10.1000/two.outlets" + BODY, OWN),
    # a page whose side column comes first, with its own "how to cite"
    (f"EDITED BY\nDee Poe, Tank College\nCITATION\nHill A and Moore B (2011)\n{TITLE}. J. Tanks\n10.1000/two.outlets\n{TITLE}\nAnn Hill" + BODY, OWN),
    (f"{TITLE}\nAnn Hill\n*S Supporting Information\nSupporting information for this article is\navailable online." + BODY, OWN)])
async def test_the_title_and_first_author_are_recognised_however_a_text_prints_them(text: str, work: dict[str, Any]) -> None:
    if work["author"][0]["family"] == "van der Meer":
        work = {**work, "author": [{"given": "Maarten", "family": "van der Meer"}]}
    meta, why = await _meta(text, [work])
    assert (meta.get("doi"), meta["title"].lower()) == ("10.1000/two.outlets", TITLE.lower()) and not why


OTHER = _work("10.1000/other", "A rule of thumb for outlets", "Hill", "Reed")


@pytest.mark.asyncio
@pytest.mark.parametrize("text, works", [
    (f"{TITLE}\nAnn Hill\ndoi:10.1000/other" + BODY, [OTHER]),  # the DOI of a work it cites
    (f"{TITLE}\nAnn Hill\n10.1000/fix" + BODY, [_work("10.1000/fix", "Correction: " + TITLE, "Hill")]),  # its publisher's notice
    (f"{TITLE}\nAnn Hill\nCorrection\n10.1000/fix" + BODY, [_work("10.1000/fix", "Correction", "Hill")]),
    (f"Correction to:\n{TITLE}\nAnn Hill" + BODY, [OWN]),
    (f"Comment on \u201c{TITLE}\u201d by Ann Hill\nDee Poe\n10.1000/two.outlets" + BODY, [OWN]),
    (f"Comment on\n{TITLE}\nDee Poe" + BODY, [OWN]),
    (f"A reply by Dee Poe to the paper\n\u201c{TITLE}\u201d by Ann Hill" + BODY, [OWN]),
    (f"Supporting information for\n{TITLE}\nAnn Hill\n10.1000/two.outlets" + BODY, [OWN]),
    (f"{TITLE}\nPart 2: narrow tanks\nAnn Hill" + BODY, [OWN]),
    (f"{TITLE}, part 2\nAnn Hill\n10.1000/two.outlets" + BODY, [OWN]),
    (f"{TITLE}\nDee Poe" + BODY, [OWN]),  # another author's work of the same title
    (f"{TITLE}" + BODY, [OWN]),  # no author is printed
    (f"Tank notes of May\nWe read 'Two outlets drain in step: effects on the flow' by Ann Hill." + BODY, [OWN]),
    (f"Reading list\n{TITLE}\nAnn Hill\n10.1000/two.outlets\n\nA rule of thumb for outlets\nAnn Hill\n10.1000/other" + BODY, [OWN, OTHER]),
    (f"{TITLE}\nAnn Hill" + BODY, [OWN, {**OWN, "DOI": "10.1000/talk"}]),  # a talk and an article of one title
    *((f"{head}\n{TITLE}\nAnn Hill, Bo Moore{line}" + BODY, [OWN]) for head in (
        "ERRATUM\nJ. Tanks 4 (2012) 10", "CORRECTION\nOpen Access", "RETRACTION NOTE\nJ. Tanks 4, 10", "Addendum", "Discussion of",
        "Closure to", "Expression of concern", "Referee report", "Paper review", "Online Appendix", "Reading list", "References\n",
        "Electronic Supplementary Material (ESI) for Journal of Tanks.\nThis journal is \u00a9 The Tank Society 2011",
        "Supplementary Information\nhttps://doi.org/10.1000/two.outlets", "Pumps that fill from below without a valve\nRelated article")
      for line in ("", "\n10.1000/two.outlets")),
    *((f"Letters\n{TITLE}\nAnn Hill, Bo Moore\n{line}\n10.1000/two.outlets" + BODY, [OWN]) for line in (
        "SUPPLEMENTARY INFORMATION", "In the format provided by the\nauthors and unedited", "Supplementary Figure 1", "Erratum",
        "A thesis submitted for the degree of Doctor")),
    *((f"{TITLE}{part}\nAnn Hill{line}" + BODY, [{**OWN, "author": [{"given": "Ivan Ann", "family": "Hill"}]}]) for part in (
        " 2", ". V", " II", "\n2.", "\nII. Narrow tanks") for line in ("", "\n10.1000/two.outlets")),
    (f"{TITLE}\nAnn Hill\n10.1000/two.outlets" + BODY, [{**OWN, "subtitle": ["Part one: wide outlets"]}]),
    (f"{TITLE}\nAnn Hill\nData: 10.1000/two.outlets" + BODY, [{**OWN, "type": "dataset"}]),
    ("Ann Hill" + BODY, [OWN]), ("Outlet flow\nAnn Hill" + BODY, [_work("10.1000/short", "Outlet flow", "Hill")])])
async def test_a_record_not_shown_to_be_this_paper_is_never_taken(text: str, works: list[dict[str, Any]]) -> None:
    meta, why = await _meta(text, works)
    assert meta == _file(text)["metadata"] and why.startswith("hill_2011.txt: ")


@pytest.mark.asyncio
async def test_an_identifier_that_is_another_works_does_not_hide_the_paper_and_the_published_one_is_taken() -> None:
    preprint = {**OWN, "DOI": "10.1000/preprint", "type": "posted-content"}
    meta, why = await _meta(f"{TITLE}\nAnn Hill\ndoi:10.1000/other" + BODY, [OTHER, preprint, OWN])
    assert meta["doi"] == "10.1000/two.outlets" and not why


@pytest.mark.asyncio
@pytest.mark.parametrize("printed, arxiv", [("arXiv:tank-ph/9710044v1  [tank-ph]  3 Oct 1997", "tank-ph/9710044"),
                                            ("arXiv:2601.00001v2 [tank.PH]", "2601.00001")])
async def test_an_arxiv_paper_is_named_by_its_arxiv_id_and_its_article_is_looked_up_for_a_retraction(printed: str, arxiv: str) -> None:
    library = _library([{**OWN, "DOI": "10.48550/arXiv." + arxiv, "container-title": "arXiv"}, OWN])
    out, why = await named_works.fill_in([_file(f"{printed}\n{TITLE}\nAnn Hill" + BODY)], transport=library)
    meta = out[0]["metadata"]
    assert not why and (meta["arxiv_id"], meta["title"], meta.get("doi"), meta.get("venue")) == (arxiv, TITLE, None, None)
    checked, _rows = await retractions.check_literature(out, transport=library)
    assert checked[0]["metadata"]["retraction_doi"] == "10.1000/two.outlets" and checked[0]["metadata"]["retraction"] == "not_retracted"


@pytest.mark.asyncio
async def test_nothing_of_a_text_that_is_no_paper_is_sent_and_of_a_paper_only_its_title() -> None:
    asked: list[httpx.Request] = []
    meta, why = await _meta("Call the workshop about the tank in May\nAnn Hill, ann@tanks.example\n" + "Order the valves. " * 20, [OWN], asked)
    assert not asked and "does not read as a paper" in why and meta["title"] == "hill_2011.txt"
    for text in ("---\ntitle: Budget of the tank project\n---\n" + "Call Bo. " * 20, "Title: Talk with ann@tanks.example about pumps" + BODY,
                 "Notes with Bo Moore on the merger\nIntroduction of the plan: " + "buy. " * 20):
        await _meta(text, [OWN], asked)
    assert not asked
    for line in ("ann@tanks.example", "C:\\Users\\ann\\Tank plan\\draft v3.docx", "file:///C:/Users/ann/plan.html", "/home/ann/plan",
                 "Printed by: ann on TANKPC"):
        await _meta(f"{line}\n{TITLE}\nann@tanks.example\nTank Institute" + BODY, [], asked)
    assert [r.url.params["query.bibliographic"] for r in asked] == [TITLE] * 5


@pytest.mark.asyncio
@pytest.mark.parametrize("mark", ["CONFIDENTIAL", "For internal\nuse only", "INTERNAL ONLY", "Please do not share", "Not for external distribution", "機密文件"])
async def test_of_a_file_that_says_it_is_not_to_be_passed_on_nothing_is_sent(mark: str) -> None:
    asked: list[httpx.Request] = []
    text = f"{TITLE}\nAnn M. Hill\n{mark}\nhttps://doi.org/10.1000/two.outlets" + BODY
    meta, why = await _meta(text, [OWN], asked)
    assert not asked and "confidential" in why and meta["title"] == "hill_2011.txt"
    named = {"content": text, "metadata": {"source": "local_paper", "title": TITLE}}
    _out, rows = await retractions.check_literature([named, _file(PAPER, "plan for the tank merger_CONFIDENTIAL.txt")], transport=_library([OWN], asked))
    assert not asked and all("confidential" in r["why"] for r in rows) and len(rows) == 2
    path_says = {"content": PAPER, "metadata": {"source": "user_supplied", "title": TITLE, "path": "inputs/papers/tank_Confidential.txt"}}
    await named_works.fill_in([path_says], transport=_library([OWN], asked))
    assert not asked and IdeasStageMixin._supplied_and_known([path_says, {**named, "metadata": {**named["metadata"], "source": "user_supplied"}}])[0] == []


@pytest.mark.asyncio
async def test_a_source_the_commission_titled_gets_its_identifier_only_when_it_is_that_title() -> None:
    titled = [{"content": PAPER, "metadata": {"source": "user_supplied", "title": t}} for t in (TITLE.upper(), "A rule of thumb for outlets")]
    for entry, doi in zip(titled, ("10.1000/two.outlets", None)):
        out, why = await named_works.fill_in([entry], transport=_library([OWN]))
        assert out[0]["metadata"].get("doi") == doi and out[0]["metadata"]["title"] == entry["metadata"]["title"] and bool(why) is not bool(doi)


@pytest.mark.asyncio
@pytest.mark.parametrize("given", [{}, {"doi": "10.1000/two.outlets"}])
@pytest.mark.parametrize("name, file", [("hill_2011.txt", "s1.txt"), ("hill_2011", "s1.txt"), ("hill 2011", "s1.txt"), ("hill_2011.docx", "s1.txt"),
                                        ("my tank paper", "my-tank-paper.txt")])
async def test_a_file_s_name_given_as_the_title_by_the_commission_is_still_only_a_file_s_name(name: str, file: str, given: dict[str, str]) -> None:
    """A commission gave each source the name of its file as the title: the References printed those names as titles."""
    data = {"sources": [{"title": name, "file": f"sources/{file}", **given}]}
    lit = commission.given_sources([_file(PAPER, file, path=f"inputs/papers/{file}")], data)
    assert lit[0]["metadata"]["title_from_file"] is True and lit[0]["metadata"]["title"] == name
    out, why = await named_works.fill_in(lit, transport=_library([OWN]))
    meta = commission.given_sources(out, data)[0]["metadata"]  # a later pass keeps what was found
    assert not why and (meta["title"], meta["doi"], "title_from_file" in meta) == (TITLE, "10.1000/two.outlets", False)
    stored = {**lit[0], "metadata": {k: v for k, v in lit[0]["metadata"].items() if k != "title_from_file"}}
    assert commission.given_sources([stored], data)[0]["metadata"]["title_from_file"] is True  # a study stored before


def test_a_source_held_without_a_title_takes_the_commission_s() -> None:
    lit = [{"content": PAPER, "metadata": {"source": "user_supplied", "path": "inputs/papers/hill_2011.txt"}}]
    got = commission.given_sources(lit, {"sources": [{"title": "hill_2011.txt", "file": "sources/hill_2011.txt"}]})
    assert got[0]["metadata"]["title"] == "hill_2011.txt" and got[0]["metadata"]["title_from_file"] is True


def test_a_file_named_after_its_paper_keeps_the_title_the_commission_gives() -> None:
    data = {"sources": [{"title": TITLE, "file": f"sources/{TITLE.replace(':', '')}.txt"}]}
    lit = commission.given_sources([_file(PAPER, "s1.txt", path=f"inputs/papers/{TITLE.replace(':', '')}.txt")], data)
    assert lit[0]["metadata"]["title"] == TITLE and "title_from_file" not in lit[0]["metadata"]


@pytest.mark.asyncio
async def test_two_files_of_one_work_stay_two_sources_and_the_numbers_stay() -> None:
    """One work is one entry of the References: the second file would vanish from what the writer reads."""
    files = [_file(PAPER, "a.txt"), _file("Notes of ours. " * 20, "notes.txt"), _file("\n" + PAPER, "b.txt")]
    out, why = await named_works.fill_in(files, transport=_library([OWN]))
    assert [m["title"] for _n, m, _e in _labelled_sources(out)] == [TITLE, "notes.txt", "b.txt"]
    assert [n for n, _m, _e in _labelled_sources(out)] == [n for n, _m, _e in _labelled_sources(files)]
    assert any("b.txt" in w and "another source of the study already is" in w for w in why)


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [{}, {"doi": "10.1000/two.outlets"}])
async def test_a_preprint_given_by_its_id_and_the_article_stay_two_sources(second: dict[str, str]) -> None:
    """The first was named by the identifier it came with, and the second, the same work, then vanished from the list."""
    preprint = {**OWN, "DOI": "10.48550/arXiv.2601.00001"}
    files = [_file(PAPER, "a.txt", arxiv_id="2601.00001"), _file("Notes of ours. " * 20, "n.txt"), _file("10.1000/two.outlets\n" + PAPER, "b.txt", **second)]
    out, why = await named_works.fill_in(files, transport=_library([OWN, preprint]))
    assert [m["title"] for _n, m, _e in _labelled_sources(out)] == [TITLE, "n.txt", "b.txt"]
    assert any("b.txt" in w and "another source of the study already is" in w for w in why)


@pytest.mark.asyncio
async def test_a_supplement_given_with_the_paper_leaves_the_paper_its_name() -> None:
    files = [_file("Supplementary Information\n" + PAPER, "s.txt"), _file(PAPER, "p.txt")]
    out, _why = await named_works.fill_in(files, transport=_library([OWN]))
    assert [m["title"] for _n, m, _e in _labelled_sources(out)] == ["s.txt", TITLE]


@pytest.mark.asyncio
@pytest.mark.parametrize("setting, value", [("SSL_CERT_FILE", "C:/none/ca.pem"), ("HTTPS_PROXY", "foo://proxy:1"), ("HTTPS_PROXY", "proxy:8080:x")])
async def test_a_client_that_cannot_be_made_stops_nothing(monkeypatch: pytest.MonkeyPatch, setting: str, value: str) -> None:
    monkeypatch.setenv(setting, value)
    out, why = await named_works.fill_in([_file(PAPER)])  # no transport: the client reads the machine's settings, and fails
    assert out == [_file(PAPER)] and "could not be reached" in why[0]


@pytest.mark.parametrize("again", ["\n", ".", "1 \n", "citation 2011 "])
def test_an_odd_text_is_read_in_no_time(again: str) -> None:
    text = again * (65536 // len(again))
    began = time.perf_counter()
    assert named_works.shown_in(text, OWN, printed=True) == "" and named_works._title_to_ask(text) == ""
    assert time.perf_counter() - began < 5


@pytest.mark.asyncio
@pytest.mark.parametrize("title", ["Flow in A/B/A tanks with two outlets", "Waves created by a falling tank lid"])
async def test_a_title_that_looks_a_little_like_a_path_or_a_machine_s_line_is_still_asked_for(title: str) -> None:
    assert (await _meta(f"{title}\nAnn Hill" + BODY, [{**OWN, "title": [title]}]))[0]["title"] == title


@pytest.mark.asyncio
async def test_a_file_that_is_a_paper_the_commission_titled_stays_a_source_of_its_own() -> None:
    titled = {"content": "Another copy. " * 20, "metadata": {"source": "user_supplied", "title": TITLE}}
    out, _why = await named_works.fill_in([_file(PAPER), titled], transport=_library([OWN]))
    assert [m["title"] for _n, m, _e in _labelled_sources(out)] == ["hill_2011.txt", TITLE]


@pytest.mark.asyncio
async def test_no_answer_leaves_the_files_as_they_are_and_asks_no_more() -> None:
    asked: list[httpx.Request] = []

    def down(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        raise httpx.ConnectError("no network", request=request)

    files = [_file(PAPER, "a.txt"), _file(PAPER + " ", "b.txt")]
    out, why = await named_works.fill_in(files, transport=httpx.MockTransport(down))
    assert out == files and len(asked) == 1 and all("no connection" in w for w in why) and len(why) == 2


@pytest.mark.asyncio
async def test_a_paper_named_on_an_earlier_pass_is_not_added_again(tmp_path: Path) -> None:
    """A later pass reads the files again, under their names: the one FI has named since is the same paper."""
    pinned = {"source": "local_paper", "title": "hill 2011", "title_from_file": True}
    lit, _why = await named_works.fill_in([_literature_entry(tmp_path, PAPER, pinned)], transport=_library([OWN]))
    assert lit[0]["metadata"]["doi"]
    engine = SimpleNamespace(knowledge=SimpleNamespace(_local_papers=[SimpleNamespace(content=PAPER, metadata=pinned)]), quest_root=tmp_path)
    assert IdeasStageMixin._pin_local_papers(engine, lit) == (lit, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("offline", [False, True])
async def test_the_literature_step_says_what_each_file_is(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, offline: bool) -> None:
    real = named_works.fill_in
    monkeypatch.setattr(named_works, "fill_in", lambda entries: real(entries, transport=_library([OWN])))
    engine = SimpleNamespace(config=SimpleNamespace(knowledge=SimpleNamespace(offline=offline)), _log=logging.getLogger("t"))
    with caplog.at_level(logging.INFO, "t"):
        out = await IdeasStageMixin._fill_in_the_references(engine, [_file(PAPER), _file("Notes of ours. " * 20, "notes.txt")])
    assert (f"hill_2011.txt is {TITLE!r} (10.1000/two.outlets)" in caplog.text) is not offline
    assert ("(a file by its name): notes.txt: it does not read as a paper" in caplog.text) is not offline
    assert ("title_from_file" in out[0]["metadata"]) is offline
