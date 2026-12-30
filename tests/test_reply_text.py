"""A deck or talk holds the model's text, not the end tags of the envelope the reply came in, and the slides prompt names
no part of a slide with a word that a model can print as a label."""

from __future__ import annotations

from pathlib import Path

import pytest

from generation._reply_text import without_unopened_end_tags
from generation.slides import SlideGenerator, _reply_deck
from generation.speech import SpeechGenerator
from tests.test_part_redo import DECK, _feedback
from tests.test_slides_speech import _PLAIN_TALK, _make_artifacts, _make_config

_DECK = "---\nmarp: true\n---\n\n# The queue empties by noon\n\n---\n\n## Two servers are enough\n\n- 4 minutes"


@pytest.mark.parametrize("tail", [
    "\n</parameter>\n</invoke>", "</parameter>", "\n</parameter>\n</invoke>\n</function_calls>\n", "\n\n</br>", "\n</some:other>",
])
def test_end_tags_that_close_nothing_are_not_text(tail: str) -> None:
    assert without_unopened_end_tags(_DECK + tail) == _DECK


@pytest.mark.parametrize("text", [
    _DECK, _DECK + "\n", "<div>\n\nTwo columns\n\n</div>\n", "Use <b>two</b> servers, not <b>one</b>",
    "A mean of 4 </b> then more text", "The wait is <5 minutes", "<!-- _class: lead -->\n# T\n<!-- end -->", "",
])
def test_the_texts_own_markup_and_everything_else_stays(text: str) -> None:
    assert without_unopened_end_tags(text) == text


def test_only_the_unopened_tag_goes_after_an_opened_one() -> None:
    assert without_unopened_end_tags("<div>\ntext\n</div>\n</invoke>") == "<div>\ntext\n</div>"


@pytest.mark.parametrize("reply", [
    f"```markdown\n{_DECK}\n```\n</parameter>\n</invoke>", f"```markdown\n{_DECK}\n</parameter>\n```",
])
def test_a_fenced_deck_loses_its_fence_and_the_tags(reply: str) -> None:
    assert _reply_deck(reply) == _DECK


def _answer(monkeypatch, reply: str) -> None:
    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        return reply

    monkeypatch.setattr("core.provider.LLMClient.chat", fake_chat)
    monkeypatch.setattr("generation.slides.shutil.which", lambda _n: None)


@pytest.mark.asyncio
async def test_the_written_deck_and_talk_hold_no_end_tag(tmp_path: Path, monkeypatch) -> None:
    art = _make_artifacts(tmp_path, with_figure=False)
    _answer(monkeypatch, _DECK + "\n</parameter>\n</invoke>")
    await SlideGenerator(_make_config(tmp_path, ["slides"])).generate(art, art.quest_root)
    deck = (art.quest_root / "slides.md").read_text(encoding="utf-8")
    assert "4 minutes" in deck and "</" not in deck
    _answer(monkeypatch, _PLAIN_TALK + "</parameter>\n</invoke>\n")
    await SpeechGenerator(_make_config(tmp_path, ["speech"])).generate(art, art.quest_root)
    assert (art.quest_root / "talk.md").read_text(encoding="utf-8") == _PLAIN_TALK.strip() + "\n"


@pytest.mark.asyncio
async def test_a_redone_slide_holds_no_end_tag(tmp_path: Path, monkeypatch) -> None:
    art = _make_artifacts(tmp_path, with_figure=False)
    (art.quest_root / "slides.md").write_text(DECK, encoding="utf-8")
    _answer(monkeypatch, "## Two\n\n- fixed bullet\n</parameter>\n</invoke>")
    await SlideGenerator(_make_config(tmp_path, ["slides"])).generate(art, art.quest_root, feedback=_feedback(2))
    deck = (art.quest_root / "slides.md").read_text(encoding="utf-8")
    assert "fixed bullet" in deck and "</" not in deck


def test_the_slides_prompt_describes_the_bold_line_and_gives_it_no_name() -> None:
    text = (Path(__file__).resolve().parent.parent / "agents" / "slides.md").read_text(encoding="utf-8").lower()
    for name in ("lead-in", "takeaway", "kicker"):  # printed on stored slides as "Lead-in: ..." and "Takeaway: ..."
        assert name not in text
