"""A paper the person supplied reaches the prompts whatever metadata it came with.

A commission source with a title and no DOI, and every paper dropped in inputs/papers/ with no commission, were left
out of every literature block, because the block kept only entries with a title and an identifier (authors, year, DOI).
A paper the person supplied is identified by its file. The topic of these tests is a made-up stirred tank.
"""

from __future__ import annotations

import logging
from pathlib import Path

from core import commission
from core.engine_base import _format_lit_from_state, _ingest_user_dropped_papers, _is_citable

TEXT = ("A made-up note on a stirred tank: the dye spreads through the vessel at a measured rate in each trial. " * 30
        + "The dead pocket holds 4% of the dye after 60 s.")


def _dropped(tmp_path: Path) -> list:
    papers = tmp_path / "inputs" / "papers"
    papers.mkdir(parents=True)
    (papers / "tank_note.txt").write_text(TEXT, encoding="utf-8")
    lit, added = _ingest_user_dropped_papers(tmp_path, [], set(), logging.getLogger("test"))
    assert added == 1
    return lit


def test_a_paper_dropped_with_no_commission_reaches_the_block_titled_by_its_file(tmp_path: Path) -> None:
    lit = _dropped(tmp_path)
    block = _format_lit_from_state({"literature": lit}, query="dead pocket", budget=4000)
    assert "The dead pocket holds 4%" in block
    assert "tank_note.txt [title not known: the name of the file the person supplied]" in block


def test_a_commission_source_with_a_title_and_no_doi_reaches_the_block(tmp_path: Path) -> None:
    lit = _dropped(tmp_path)
    data = {"known_values": [{"name": "dead share", "source": {"title": "A made-up tank note", "file": "tank_note.txt"}}]}
    lit = commission.given_sources(lit, data)
    assert lit[0]["metadata"]["title"] == "A made-up tank note" and "title_from_file" not in lit[0]["metadata"]
    block = _format_lit_from_state({"literature": lit}, query="dead pocket", budget=4000)
    assert "A made-up tank note" in block and "The dead pocket holds 4%" in block and "title not known" not in block


def test_a_found_source_with_only_a_title_is_still_left_out() -> None:
    assert not _is_citable({"source": "openalex", "title": "A made-up tank note"})
    assert _is_citable({"source": "user_supplied", "title": "A made-up tank note"})
    assert not _is_citable({"source": "user_supplied"})


def test_two_files_of_one_name_in_two_folders_stay_two_sources(tmp_path: Path) -> None:
    from core.engine_base import _labelled_sources

    for folder, extra in (("a", "The inlet cell holds 20%."), ("b", "The outlet cell holds 30%.")):
        (tmp_path / "inputs" / "papers" / folder).mkdir(parents=True)
        (tmp_path / "inputs" / "papers" / folder / "report.txt").write_text(extra + " " + TEXT, encoding="utf-8")
    lit, added = _ingest_user_dropped_papers(tmp_path, [], set(), logging.getLogger("test"))
    assert added == 2 and len(_labelled_sources(lit)) == 2
    assert {e["metadata"]["title"] for e in lit} == {"a/report.txt", "b/report.txt"}


def test_a_file_name_is_never_given_as_a_papers_title_in_the_references(tmp_path: Path) -> None:
    from core.engine_base import _reference_entry

    meta = _dropped(tmp_path)[0]["metadata"]
    assert _reference_entry("1", meta)["title"] == "tank_note.txt (a file the person supplied; its title is not known)"
    assert _reference_entry("1", {**meta, "title": "A made-up tank note", "title_from_file": False})["title"] == (
        "A made-up tank note")


def test_a_pinned_paper_with_no_title_is_marked_so(tmp_path: Path) -> None:
    from core.knowledge import _load_local_paper

    (tmp_path / "draft_v2.txt").write_text(TEXT, encoding="utf-8")
    doc = _load_local_paper(tmp_path / "draft_v2.txt")
    assert doc is not None and doc.metadata["title_from_file"] is True and _is_citable(doc.metadata)


def test_a_commission_source_with_authors_and_a_year_is_cited_with_them_and_an_arxiv_id_as_arxiv(tmp_path: Path) -> None:
    """A commission's source was printed in the References as its title only, its arXiv id labelled 'DOI'. The
    commission's authors and year are carried to the reference, and an id written ``arXiv:<id>`` is printed as one."""
    from core.engine_base import _ref_citation_text, build_references

    lit = _dropped(tmp_path)
    src = {"title": "A made-up tank note", "file": "tank_note.txt", "doi": "arXiv:2601.00001",
           "authors": ["A. Writer", "B. Reader"], "year": 2026}
    lit = commission.given_sources(lit, {"known_values": [{"name": "dead share", "source": src}]})
    ref = build_references(lit)[0]
    assert ref["authors"] == ["A. Writer", "B. Reader"] and ref["year"] == "2026"
    assert ref["arxiv_id"] == "2601.00001" and ref["doi"] == ""
    line = _ref_citation_text(ref)
    assert line.startswith("A. Writer, B. Reader (2026). A made-up tank note") and "arXiv:2601.00001" in line
    assert "DOI" not in line
    asked = _ref_citation_text({**ref, "title": "Does a tank drain?"})
    assert "Does a tank drain? arXiv:2601.00001" in asked
    plain = commission.given_sources(_dropped(tmp_path / "plain"),
                                     {"known_values": [{"name": "d", "source": {"title": "T", "file": "tank_note.txt",
                                                                                 "doi": "10.1000/xyz"}}]})
    assert build_references(plain)[0]["doi"] == "10.1000/xyz"


def test_the_commissions_arxiv_id_replaces_a_doi_the_supplied_files_own_reading_found(tmp_path: Path) -> None:
    """The supplied file's own reading had found a DOI; the commission gave an arXiv id. Both were kept and the
    References printed the stale DOI over the arXiv id the commission gives."""
    from core.engine_base import _ref_citation_text, build_references

    lit = _dropped(tmp_path)
    lit[0]["metadata"]["doi"] = "10.9999/stale"
    src = {"title": "A made-up tank note", "file": "tank_note.txt", "doi": "arXiv:2601.00001"}
    lit = commission.given_sources(lit, {"known_values": [{"name": "dead share", "source": src}]})
    ref = build_references(lit)[0]
    assert ref["arxiv_id"] == "2601.00001" and ref["doi"] == ""
    line = _ref_citation_text(ref)
    assert "arXiv:2601.00001" in line and "10.9999/stale" not in line


def test_a_commission_s_authors_or_year_of_the_wrong_kind_is_refused() -> None:
    data = {"known_values": [{"name": "d", "value": 1, "tolerance": 0.1, "case": "c", "passage": "p",
                              "source": {"title": "T", "file": "f.txt", "authors": "A. Writer", "year": "recent"}}]}
    found = " ".join(commission.form_problems(data))
    assert "`authors` of the source" in found and "`year` of the source" in found
