"""A paper the person supplied reaches the models whole, not as the few passages picked for the question.

A live study's plan read a 4,000-character excerpt of each commission source; the construction the commission's known
value rests on sat at character 71,582 of a 153,957-character paper, so the plan rebuilt the model from the excerpt and
built one that could not reach the known value. A source FI found keeps its excerpt.
"""

from __future__ import annotations

from pathlib import Path

from core.engine import _format_lit, _format_lit_from_state, _literature_entry
from core.engine_base import _SUPPLIED_TEXT_CHARS
from core.knowledge import RetrievedDoc

QUERY = "how fast does a stirred tank reach a uniform dye concentration"
PASSAGE = "The three-zone arrangement: an inlet cell of volume 0.2 V, a bulk cell, and a dead pocket fed at rate 0.05 Q."


def _paper(before: int = 70_000, after: int = 80_000) -> str:
    filler = "A stirred tank holds a dye that spreads through the vessel at a measured rate in each trial. "
    head = (filler * (before // len(filler) + 1))[:before]
    tail = (filler * (after // len(filler) + 1))[:after]
    return f"{head}\n\n{PASSAGE}\n\n{tail}"


def _state(tmp_path: Path, source: str, content: str) -> dict:
    meta = {"source": source, "title": "A made-up mixing note", "year": 2020, "filename": "note.txt",
            "path": str(tmp_path / "note.txt")}
    return {"literature": [_literature_entry(tmp_path, content, meta)]}


def test_a_supplied_paper_reaches_the_prompt_whole(tmp_path: Path) -> None:
    block = _format_lit_from_state(_state(tmp_path, "user_supplied", _paper()), query=QUERY, budget=4000)
    assert PASSAGE in block
    assert len(block) > 150_000


def test_a_pinned_paper_reaches_the_prompt_whole_too() -> None:
    doc = RetrievedDoc(content=_paper(before=30_000, after=15_000),
                       metadata={"source": "local_paper", "title": "A made-up mixing note", "year": 2020})
    block = _format_lit([doc], query=QUERY, budget=4000)
    assert PASSAGE in block
    assert len(block) > 45_000


def test_a_source_fi_found_keeps_its_excerpt(tmp_path: Path) -> None:
    block = _format_lit_from_state(_state(tmp_path, "openalex", _paper()), query=QUERY, budget=4000)
    assert len(block) < 6000


def test_a_supplied_paper_longer_than_the_limit_is_cut_to_the_limit(tmp_path: Path) -> None:
    content = _paper(before=250_000, after=50_000)
    block = _format_lit_from_state(_state(tmp_path, "user_supplied", content), query=QUERY, budget=4000)
    assert _SUPPLIED_TEXT_CHARS - 1000 < len(block) < _SUPPLIED_TEXT_CHARS + 3000


def test_several_supplied_papers_share_one_limit(tmp_path: Path) -> None:
    from core.engine_base import _SUPPLIED_TOTAL_CHARS

    entries = []
    for i in range(3):
        meta = {"source": "user_supplied", "title": f"A made-up mixing note {i}", "year": 2020, "filename": f"n{i}.txt",
                "path": str(tmp_path / f"n{i}.txt")}
        entries.append(_literature_entry(tmp_path, _paper(before=100_000, after=80_000) + f" end{i}", meta))
    block = _format_lit_from_state({"literature": entries}, query=QUERY, budget=4000)
    assert _SUPPLIED_TOTAL_CHARS - 5000 < len(block) < _SUPPLIED_TOTAL_CHARS + 10_000


def test_the_figure_readings_do_not_take_the_papers_own_text(tmp_path: Path) -> None:
    from core.engine_base import _FIGURE_READINGS_MARK

    readings = "Figure 2: the dead pocket holds 4% of the dye after 60 s. " * 350
    text = _paper(before=20_000, after=170_000)
    block = _format_lit_from_state(_state(tmp_path, "user_supplied", f"{text}\n\n{_FIGURE_READINGS_MARK}\n\n{readings}"),
                                   query=QUERY, budget=4000)
    assert PASSAGE in block
    assert text[-500:] in block
    assert "dead pocket holds 4%" in block


def test_a_long_paper_with_long_figure_readings_stays_within_the_limit(tmp_path: Path) -> None:
    from core.engine_base import _FIGURE_READINGS_MARK

    readings = "Figure 2: the dead pocket holds 4% of the dye after 60 s. " * 3500
    content = f"{_paper(before=250_000, after=50_000)}\n\n{_FIGURE_READINGS_MARK}\n\n{readings}"
    block = _format_lit_from_state(_state(tmp_path, "user_supplied", content), query=QUERY, budget=4000)
    text, _, shown = block.partition(_FIGURE_READINGS_MARK)
    assert len(text) <= _SUPPLIED_TEXT_CHARS + 1000
    assert len(shown) > 0
    assert len(text) + len(shown) <= _SUPPLIED_TEXT_CHARS * 5 // 4 + 2000


def test_only_the_papers_shown_share_the_limit() -> None:
    from core.engine_base import _SUPPLIED_TOTAL_CHARS

    shown = RetrievedDoc(content=_paper(before=200_000, after=50_000),
                         metadata={"source": "user_supplied", "title": "A made-up mixing note", "year": 2020})
    untitled = [RetrievedDoc(content=_paper(), metadata={"source": "user_supplied"}) for _ in range(3)]
    block = _format_lit([shown, *untitled], query=QUERY, budget=4000)
    assert len(block) > _SUPPLIED_TOTAL_CHARS // 2 - 1000


def test_shorter_papers_leave_their_room_to_the_longer_ones(tmp_path: Path) -> None:
    sizes = [20_000, 37_000, 51_000, 37_000, 85_000]
    entries = []
    for i, n in enumerate(sizes):
        meta = {"source": "user_supplied", "title": f"A made-up mixing note {i}", "year": 2020, "filename": f"m{i}.txt",
                "path": str(tmp_path / f"m{i}.txt")}
        entries.append(_literature_entry(tmp_path, _paper(before=n - 10_000, after=10_000) + f" last{i}", meta))
    block = _format_lit_from_state({"literature": entries}, query=QUERY, budget=4000)
    assert all(f" last{i}" in block for i in range(len(sizes)))
    assert block.count(PASSAGE) == len(sizes)


def test_the_caps_give_the_short_papers_whole_and_share_the_rest() -> None:
    from core.engine_base import _SUPPLIED_TOTAL_CHARS, _supplied_caps

    assert _supplied_caps([10, 20]) == [10, 20]
    caps = _supplied_caps([50_000, 300_000, 300_000])
    assert caps[0] == 50_000 and caps[1] == caps[2] == (_SUPPLIED_TOTAL_CHARS - 50_000) // 2
    assert _supplied_caps([]) == []


def test_a_short_paper_keeps_its_text_and_its_figure_readings_whole(tmp_path: Path) -> None:
    from core.engine_base import _FIGURE_READINGS_MARK

    text = _paper(before=10_000, after=10_000) + " TEXT_END"
    readings = "Figure 2: the dead pocket holds 4% of the dye after 60 s. " * 140 + " READ_END"
    block = _format_lit_from_state(_state(tmp_path, "user_supplied", f"{text}\n\n{_FIGURE_READINGS_MARK}\n\n{readings}"),
                                   query=QUERY, budget=4000)
    assert "TEXT_END" in block and "READ_END" in block


def test_a_paper_with_only_figure_readings_keeps_them(tmp_path: Path) -> None:
    from core.engine_base import _FIGURE_READINGS_MARK

    block = _format_lit_from_state(
        _state(tmp_path, "user_supplied", f"\n\n{_FIGURE_READINGS_MARK}\n\nFigure 1: the pocket holds 4% READ_END"),
        query=QUERY, budget=4000)
    assert "READ_END" in block


def test_the_figure_readings_of_all_papers_share_a_quarter_of_the_limit(tmp_path: Path) -> None:
    from core.engine_base import _FIGURE_READINGS_MARK, _SUPPLIED_TOTAL_CHARS

    entries = []
    for i in range(6):
        meta = {"source": "user_supplied", "title": f"A made-up mixing note {i}", "year": 2020, "filename": f"r{i}.txt",
                "path": str(tmp_path / f"r{i}.txt")}
        readings = "Figure 2: the dead pocket holds 4% of the dye after 60 s. " * 700
        entries.append(_literature_entry(tmp_path, f"{_paper(before=5_000, after=5_000)}\n\n{_FIGURE_READINGS_MARK}\n\n"
                                                   f"{readings}", meta))
    block = _format_lit_from_state({"literature": entries}, query=QUERY, budget=4000)
    assert block.count(PASSAGE) == 6  # every paper's own text whole
    readings_shown = len(block) - 6 * len(_paper(before=5_000, after=5_000))
    assert _SUPPLIED_TOTAL_CHARS // 4 * 9 // 10 < readings_shown <= _SUPPLIED_TOTAL_CHARS // 4 + 5000
