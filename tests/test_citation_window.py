"""The window of a cited source the citation judge is shown (core/engine_write.py, ``Engine._node_citation_check``). A paper
the person supplied, whose whole text FI holds, is shown whole, as far as the caps that give the plan and the writer a
supplied paper whole allow (core/engine_base.py, ``_supplied_caps``), to the judge, the verify pass and the repair; a
commission's verified passage for it opens it. A source FI found, a supplied paper over its cap, a pinned paper (its
loader keeps only the first part) and a supplied paper whose whole text on disk is gone keep the excerpt of the passages
most related to the sentences that cite it."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Callable

from core.engine import _CITATION_SOURCE_CHARS, _format_lit_excerpt
from core.engine_base import _STATE_TEXT_CHARS, _SUPPLIED_TEXT_CHARS, _SUPPLIED_TOTAL_CHARS, cited_numbers
from core.retractions import RETRACTED
from core.source_text import FLAG_TAG, FLAGS_KEY
from tests.test_citation_check_node import _engine

TITLE = "A made-up tank note"
PASSAGE = "| 0.30 | 0.25 | 0.21 | 0.17 |"
FILLER = "Tanks drain with a constant that depends on the outlet and the fill level, as the note explains. " * 90
TEXT = FILLER + "\n\n" + PASSAGE + ".\n\n" + FILLER
SENTENCE = "Tanks drain with a constant that depends on the outlet and the fill level [1]."
# A passage that shares no word with the sentence citing it, deep inside a long supplied paper: a lexical excerpt of the
# passages most like the sentence does not hold it, while it is what backs the sentence.
SUPPORT = "Widening the opening shortens every emptying run by half, whatever volume was poured in first."
# How a supplied paper shown whole is headed, whatever quality its record names: the whole text, not an abstract.
WHOLE_HEAD = f"[1] {TITLE} (full text) (whole text)\nText:\n"
POND = "Ponds fill from rain and empty through a weir, as the survey recorded over many seasons. "


def _long(n: int, support_at: int | None = None) -> str:
    """``n`` characters of filler; with ``support_at``, the support passage there."""
    if support_at is None:
        return (FILLER * (n // len(FILLER) + 1))[:n]
    before = (FILLER * (support_at // len(FILLER) + 1))[:support_at]
    rest = n - support_at - len(SUPPORT) - 4
    return before + "\n\n" + SUPPORT + "\n\n" + (FILLER * (rest // len(FILLER) + 1))[:rest]


def _commission_file(folder: Path, passage: str = PASSAGE) -> Path:
    path = folder / "commission.json"
    path.write_text(json.dumps({
        "question": "How fast does a tank drain?", "scope": "one outlet", "limits": {"hours": 1, "model_calls": 10},
        "known_values": [{"name": "drain constant", "value": 0.25, "tolerance": 0.01, "case": "one outlet", "passage": passage,
                          "source": {"title": TITLE, "doi": "10.0000/tank.1", "file": "tank_note.md"}}],
        "success": [], "failure": [], "doubts": []}), encoding="utf-8")
    return path


def _source(tmp_path: Path, text: str, *, supplied: bool = True, title: str = TITLE, doi: str = "10.0000/tank.1",
            name: str = "tank_note.md") -> dict[str, Any]:
    meta: dict[str, Any] = {"title": title, "doi": doi, "authors": ["Anon"], "year": 2020}
    if supplied:  # as core/engine_base.py _literature_entry records a paper of inputs/papers/
        meta.update(source="user_supplied", path=str(tmp_path / "inputs" / "papers" / name), content_quality="full_text")
    else:
        meta.update(source="openalex", content_quality="full_text")
    return {"content": text, "metadata": meta}


def _check(tmp_path: Path, *, sentences: list[str] | None = None, literature: list[dict[str, Any]] | None = None,
           commissioned: bool = False, chat: Callable[[str], str] | None = None,
           passage: str = PASSAGE) -> tuple[list[str], dict[str, Any]]:
    """Run the citation check on a one-section paper; the prompts it sent and its summary."""
    eng = _engine(tmp_path)
    if commissioned:
        eng.config.commission = _commission_file(tmp_path, passage)  # type: ignore[assignment]
    literature = literature if literature is not None else [_source(tmp_path, TEXT)]
    refs = "\n".join(f"{i}. Anon. {item['metadata']['title']}. 2020." for i, item in enumerate(literature, 1))
    paper = tmp_path / "paper" / "paper.md"
    paper.parent.mkdir(parents=True)
    body = "\n\n".join(sentences or [SENTENCE])
    paper.write_text(f"# A tank\n\n## Introduction\n\n{body}\n\n## References\n\n{refs}\n", encoding="utf-8")
    prompts: list[str] = []

    async def _chat(prompt: str, *, node: str = "") -> str:
        prompts.append(prompt)
        if chat is not None:
            return chat(prompt)
        return json.dumps({"verdicts": [], "claims": []})

    eng._chat = _chat  # type: ignore[assignment,method-assign]
    state = {"topic": "t", "paper_md": str(paper), "literature": literature,
             "review": {"verdict": "accept", "must_flag_hits": []}, "iteration": 2}
    out = asyncio.run(eng._node_citation_check(state))  # type: ignore[arg-type]
    return prompts, out.get("citation_check") or {}


def _judged(prompts: list[str]) -> list[str]:
    judged = [p for p in prompts if "**Citation Reader**" in p]
    assert judged, prompts
    return judged


def _window(tmp_path: Path, *, commissioned: bool) -> str:
    return _judged(_check(tmp_path, commissioned=commissioned)[0])[0]


def test_a_commissions_passage_opens_the_excerpt_of_a_supplied_paper_over_its_cap(tmp_path: Path) -> None:
    # Over its cap the paper keeps main's excerpt, and the commission's passage takes its room from that excerpt.
    passage = " ".join(f"| {k}.{k} | {k}.{k + 1} |" for k in range(10, 99))
    long_text = _long(_SUPPLIED_TEXT_CHARS + 5_000) + "\n\n" + passage + "."
    prompt = _judged(_check(tmp_path, commissioned=True, literature=[_source(tmp_path, long_text)], passage=passage)[0])[0]
    rest = _format_lit_excerpt(long_text, TITLE, query=SENTENCE, budget=_CITATION_SOURCE_CHARS - len(passage),
                               numbers=cited_numbers([SENTENCE])).strip()
    assert len(passage) > 1_000 and len(rest) < _CITATION_SOURCE_CHARS - 1_000
    assert f"[1] {TITLE} (full text)\nText:\n" + passage + "\n\n" + rest + "\n" in prompt
    assert "(whole text)" not in _sources_part(prompt)


def test_without_a_commission_a_supplied_paper_is_shown_whole(tmp_path: Path) -> None:
    prompt = _window(tmp_path, commissioned=False)
    assert WHOLE_HEAD + TEXT.strip() in prompt


def test_the_commission_passage_opens_a_whole_supplied_paper_and_the_whole_text_follows_it_uncut(tmp_path: Path) -> None:
    prompt = _window(tmp_path, commissioned=True)
    assert WHOLE_HEAD + PASSAGE + "\n\n" + TEXT.strip() in prompt


def test_a_found_source_keeps_the_excerpt_and_its_header(tmp_path: Path) -> None:
    from core.engine import _format_lit_excerpt

    prompt = _judged(_check(tmp_path, literature=[_source(tmp_path, TEXT, supplied=False)])[0])[0]
    old = _format_lit_excerpt(TEXT, TITLE, query=SENTENCE, budget=_CITATION_SOURCE_CHARS).strip()
    assert ("Text:\n" + old) in prompt
    assert "(whole text)" not in prompt.split("# The sources", 1)[1].split("\n", 1)[1]


def test_a_supplied_paper_over_its_cap_keeps_the_excerpt_and_its_header(tmp_path: Path) -> None:
    from core.engine import _format_lit_excerpt

    long_text = (FILLER * (_SUPPLIED_TEXT_CHARS // len(FILLER) + 2))
    assert len(long_text) > _SUPPLIED_TEXT_CHARS
    prompt = _judged(_check(tmp_path, literature=[_source(tmp_path, long_text)])[0])[0]
    old = _format_lit_excerpt(long_text, TITLE, query=SENTENCE, budget=_CITATION_SOURCE_CHARS).strip()
    assert ("Text:\n" + old) in prompt
    assert "(whole text)" not in prompt.split("# The sources", 1)[1].split("\n", 1)[1]
    assert len(prompt) < len(long_text)


def _support_judge(prompt: str) -> str:
    """A reader that finds the sentence backed only when the passage that backs it is in what it was shown."""
    if "**Citation Reader**" in prompt:
        seen = SUPPORT in prompt
        return json.dumps({"verdicts": [
            {"id": pid, "supported": seen, "quote": SUPPORT if seen else "", "why": "" if seen else "not in the text"}
            for pid, _label in re.findall(r"^(\S+) \| cites \[(\w+)\] \|", prompt, re.M)]})
    return json.dumps({"fixes": [], "claims": []})


def test_support_deep_inside_a_long_supplied_paper_is_found(tmp_path: Path) -> None:
    # 150,000 characters, the support at character 80,000: the old 2,500-character excerpt left it out, the citation was
    # judged unsupported and edited.
    long_text = _long(150_000, support_at=80_000)
    assert 145_000 < len(long_text) <= 150_000 and long_text.index(SUPPORT) >= 80_000
    prompts, summary = _check(tmp_path, literature=[_source(tmp_path, long_text)], chat=_support_judge)
    assert summary["supported"] == 1 and summary["found_unsupported"] == 0, summary
    assert not [p for p in prompts if "**Citation Fixer**" in p]


def test_the_repair_shows_a_supplied_paper_once_and_no_nearest_passage_for_it(tmp_path: Path) -> None:
    marker = "The outlet note closes with this one sentence about a valve."
    text = TEXT + "\n\n" + marker
    sentences = ["Tanks always drain within one minute [1].", "Every tank in the note has two outlets [1]."]
    prompts, _summary = _check(tmp_path, sentences=sentences, literature=[_source(tmp_path, text)],
                               chat=_support_judge)
    fixer = [p for p in prompts if "**Citation Fixer**" in p]
    assert len(fixer) == 1, prompts
    assert len(re.findall(r"^Item \S+ \(", fixer[0], re.M)) == 2  # both sentences are repaired, from one copy of [1]
    assert fixer[0].count(marker) == 1
    assert "nearest passage" not in fixer[0]
    assert WHOLE_HEAD in fixer[0]


def test_the_sources_of_a_full_judge_call_fit_under_the_smallest_declared_cli_cap(tmp_path: Path) -> None:
    from core.citation_support import BATCH_PAIRS
    from core.provider import _CLI_SPECS

    smallest = min(s.max_input_chars for s in _CLI_SPECS.values() if s.max_input_chars is not None)
    each = _SUPPLIED_TEXT_CHARS
    assert 2 * each == _SUPPLIED_TOTAL_CHARS
    word = "Ponds fill from rain and empty through a weir, as the survey recorded over many seasons. "
    literature = [
        _source(tmp_path, (FILLER * (each // len(FILLER) + 1))[:each]),
        _source(tmp_path, (word * (each // len(word) + 1))[:each], title="A made-up pond survey",
                doi="10.0000/pond.2", name="pond_survey.md"),
    ]
    sentences = [f"Setting {chr(97 + i // 26)}{chr(97 + i % 26)} of the made-up study drains a tank through an outlet of a given width while the pond "
                 f"keeps its level steady over the whole season of the survey [{1 + i % 2}]." for i in range(BATCH_PAIRS)]
    prompts, _summary = _check(tmp_path, sentences=sentences, literature=literature)
    first = _judged(prompts)[0]
    assert len(re.findall(r"^\S+ \| cites \[\d\] \|", first, re.M)) == BATCH_PAIRS
    assert _sources_part(first).count("(whole text)") == 2
    assert len(first) > _SUPPLIED_TOTAL_CHARS  # both papers were shown whole
    assert len(first) < smallest, (len(first), smallest)


def _sources_part(prompt: str) -> str:
    return prompt.split("# The sources", 1)[1].split("\n", 1)[1]


def test_a_whole_supplied_paper_is_headed_full_text_whatever_quality_its_record_names(tmp_path: Path) -> None:
    # A supplied paper whose record names no quality (a pinned or older entry) read as an abstract, and the reader's
    # rule for an abstract held the whole paper to what an abstract says.
    item = _source(tmp_path, TEXT)
    del item["metadata"]["content_quality"]
    prompt = _window_of(tmp_path, [item])
    assert WHOLE_HEAD + TEXT.strip() in prompt
    assert "(abstract)" not in _sources_part(prompt)


def _window_of(tmp_path: Path, literature: list[dict[str, Any]], **kw: Any) -> str:
    return _judged(_check(tmp_path, literature=literature, **kw)[0])[0]


def test_a_pinned_local_paper_is_not_claimed_whole(tmp_path: Path) -> None:
    # Its loader keeps only the first part of the file (core/knowledge.py), so what FI holds is not known to be the paper.
    item = {"content": TEXT, "metadata": {"title": TITLE, "authors": ["Anon"], "year": 2020, "source": "local_paper",
                                          "filename": "tank_note.md", "content_quality": "full_text"}}
    prompt = _window_of(tmp_path, [item])
    assert "(whole text)" not in _sources_part(prompt)
    assert "Text:\n" + _format_lit_excerpt(TEXT, TITLE, query=SENTENCE, budget=_CITATION_SOURCE_CHARS).strip() in prompt


def test_a_supplied_paper_whose_whole_text_on_disk_is_gone_is_not_claimed_whole(tmp_path: Path) -> None:
    # The state holds only the first part; with the file gone (a moved quest folder) that part is all FI has.
    long_text = _long(150_000, support_at=80_000)
    item = _source(tmp_path, long_text[:_STATE_TEXT_CHARS])
    item["metadata"]["full_text_path"] = str(tmp_path / "data" / "literature" / ".full_text" / "gone.txt")
    prompt = _window_of(tmp_path, [item])
    assert "(whole text)" not in _sources_part(prompt)
    assert len(prompt) < 20_000


def test_a_long_supplied_paper_whose_whole_text_was_never_written_is_not_claimed_whole(tmp_path: Path) -> None:
    # Writing the whole text to disk failed (core.engine_base._literature_entry keeps the state's first part and sets
    # no full_text_path), so the state's first part is all FI holds and must not be headed as the whole paper.
    long_text = _long(150_000, support_at=80_000)
    item = _source(tmp_path, long_text[:_STATE_TEXT_CHARS])
    item["metadata"].pop("full_text_path", None)
    prompt = _window_of(tmp_path, [item])
    assert "(whole text)" not in _sources_part(prompt)


def test_a_supplied_paper_whose_whole_text_is_on_disk_is_shown_whole_from_it(tmp_path: Path) -> None:
    long_text = _long(150_000, support_at=80_000)
    on_disk = tmp_path / "data" / "literature" / ".full_text" / "kept.txt"
    on_disk.parent.mkdir(parents=True)
    on_disk.write_text(long_text, encoding="utf-8")
    item = _source(tmp_path, long_text[:_STATE_TEXT_CHARS])
    item["metadata"]["full_text_path"] = str(on_disk)
    prompts, summary = _check(tmp_path, literature=[item], chat=_support_judge)
    assert WHOLE_HEAD + long_text.strip() in _judged(prompts)[0]
    assert summary["supported"] == 1, summary


def test_three_long_supplied_papers_share_the_limit_and_none_is_shown_whole(tmp_path: Path) -> None:
    # 3 x 150,000 characters is over the 400,000 all supplied papers share, so each gets an equal share under its
    # length and none is whole, as for the plan and the writer: even a paper cited alone keeps the excerpt.
    literature = [_source(tmp_path, _long(150_000), title=f"A made-up tank note {k}", doi=f"10.0000/tank.{k}",
                          name=f"tank_note_{k}.md") for k in (1, 2, 3)]
    prompt = _window_of(tmp_path, literature)
    assert "(whole text)" not in _sources_part(prompt)
    assert len(prompt) < 20_000


def test_a_repair_with_no_supplied_paper_has_no_sources_section(tmp_path: Path) -> None:
    # A paper with found sources only gets the repair prompt it got before: no empty section about whole texts.
    prompts, _summary = _check(tmp_path, literature=[_source(tmp_path, TEXT, supplied=False)], chat=_support_judge)
    fixer = [p for p in prompts if "**Citation Fixer**" in p]
    assert len(fixer) == 1, prompts
    assert "# The sources" not in fixer[0] and "whole text" not in fixer[0]
    assert "nearest passage of the retrieved text of [1]" in fixer[0]
    end = fixer[0].rstrip("\n").rsplit("\n", 1)[1]
    assert end.endswith(">>>") and fixer[0].endswith(end + "\n")  # the prompt ends where the items' block ends


def test_a_repair_shows_a_supplied_paper_whole_and_a_found_source_by_its_nearest_passage(tmp_path: Path) -> None:
    literature = [_source(tmp_path, TEXT),
                  _source(tmp_path, POND * 20, supplied=False, title="A made-up pond survey", doi="10.0000/pond.2")]
    sentences = ["Tanks always drain within one minute [1].", "Ponds always overflow within one minute [2]."]
    prompts, _summary = _check(tmp_path, sentences=sentences, literature=literature, chat=_support_judge)
    fixer = [p for p in prompts if "**Citation Fixer**" in p]
    assert len(fixer) == 1, prompts
    assert fixer[0].count("(whole text)") == 1 and WHOLE_HEAD in fixer[0]
    assert "the whole text of [1] is under The sources" in fixer[0]
    assert "nearest passage of the retrieved text of [2]" in fixer[0]
    assert "nearest passage of the retrieved text of [1]" not in fixer[0]


def test_the_look_at_a_fix_is_shown_the_whole_supplied_paper(tmp_path: Path) -> None:
    long_text = _long(150_000, support_at=80_000)
    new = "Widening the opening shortens every emptying run by half [1]."
    readers: list[str] = []

    def chat(prompt: str) -> str:
        if "**Citation Fixer**" in prompt:
            sid = re.search(r"^Item (\S+) \(", prompt, re.M).group(1)  # type: ignore[union-attr]
            return json.dumps({"fixes": [{"id": sid, "action": "reword", "source": "1", "quote": SUPPORT, "text": new}]})
        if "**Citation Reader**" in prompt:
            readers.append(prompt)
            ok = len(readers) > 1 and SUPPORT in prompt  # the first reading finds nothing; the look at the fix may
            return json.dumps({"verdicts": [
                {"id": pid, "supported": ok, "quote": SUPPORT if ok else "", "why": "" if ok else "not in the text"}
                for pid in re.findall(r"^(\S+) \| cites \[\w+\] \|", prompt, re.M)]})
        return json.dumps({"claims": []})

    _prompts, summary = _check(tmp_path, literature=[_source(tmp_path, long_text)], chat=chat)
    assert len(readers) == 2, summary
    assert WHOLE_HEAD + long_text.strip() in readers[1]
    assert summary["reworded"] == 1, summary


def test_a_full_repair_call_fits_under_the_smallest_declared_cli_cap(tmp_path: Path) -> None:
    from core.citation_support import BATCH_PAIRS
    from core.provider import _CLI_SPECS

    smallest = min(s.max_input_chars for s in _CLI_SPECS.values() if s.max_input_chars is not None)
    each = _SUPPLIED_TEXT_CHARS
    literature = [_source(tmp_path, _long(each)),
                  _source(tmp_path, (POND * (each // len(POND) + 1))[:each], title="A made-up pond survey",
                          doi="10.0000/pond.2", name="pond_survey.md")]
    sentences = [f"Setting {chr(97 + i // 26)}{chr(97 + i % 26)} of the made-up study drains a tank through an outlet "
                 f"of a given width while the pond keeps its level over the season [{1 + i % 2}]." for i in range(BATCH_PAIRS)]
    prompts, _summary = _check(tmp_path, sentences=sentences, literature=literature, chat=_support_judge)
    fixer = [p for p in prompts if "**Citation Fixer**" in p]
    assert len(fixer) == 1, prompts
    assert len(re.findall(r"^Item \S+ \(", fixer[0], re.M)) == BATCH_PAIRS
    assert fixer[0].count("(whole text)") == 2  # each paper once, however many items cite it
    assert len(fixer[0]) < smallest, (len(fixer[0]), smallest)


def test_a_retracted_supplied_paper_is_not_shown_whole_to_the_repair(tmp_path: Path) -> None:
    # It may not be cited, so the repair is not handed its whole text: the nearest passage, as for any source.
    item = _source(tmp_path, TEXT)
    item["metadata"]["retraction"] = RETRACTED
    prompts, _summary = _check(tmp_path, literature=[item], chat=_support_judge)
    fixer = [p for p in prompts if "**Citation Fixer**" in p]
    assert len(fixer) == 1, prompts
    assert "(whole text)" not in fixer[0]
    assert "nearest passage of the retrieved text of [1]" in fixer[0]


def test_a_flagged_supplied_paper_carries_the_flag_in_its_header(tmp_path: Path) -> None:
    item = _source(tmp_path, TEXT)
    item["metadata"][FLAGS_KEY] = ["text hidden from a reader"]
    prompt = _window_of(tmp_path, [item])
    assert f"[1] {TITLE} (full text) (whole text) {FLAG_TAG}\nText:\n" in prompt
