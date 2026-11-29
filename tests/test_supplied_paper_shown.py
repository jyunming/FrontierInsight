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
