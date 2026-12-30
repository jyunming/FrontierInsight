"""The paper's sentences about its own figures, read beside the pictures (core/figure_sentences.py), and whether two drawings
of a figure hold the same things (core/figure_facts.py)."""
import asyncio
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import figure_sentences as S
from core import written_captions as W
from core.engine import Engine
from core.engine_base import _load_prompts
from core.figure_facts import records_of, same_content

PAPER = """## Results
The error falls with the step [1]. Figure 1 shows the error of the three schemes. It is {{v:err}} at the smallest step.

Figure 2 draws the phase for 4 masses. A line marks the period. The phase was not fitted.

![**Figure 1.** Error of the three schemes.](figures/error.png)

The cost is in Table 1.

## References
1. A paper whose Figure 1 shows the error of the three schemes.
"""
FALSE = "Figure 1 shows the error of the three schemes."
TRUE = "Figure 1 shows the error of the explicit and the implicit scheme."


def _wrong(sentence, instead, file="error.png"):
    return {"file": file, "sentence": sentence, "shows": "Two curves are drawn.", "instead": instead}


def _untraced(text):
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\{\{.*?\}\}", " ", text)))


def _correct(*items, text=PAPER.split("## References")[0]):
    return S.corrected(text, S.passages(text, {1, 2}), {"wrong": list(items)}, _untraced)


def test_only_the_paragraphs_that_name_a_figure_are_read():
    shown = S.passages(PAPER.split("## References")[0], {1, 2})
    assert [p.split()[0] for p in shown] == ["The", "Figure"]
    assert S.passages(PAPER, {2}) == [shown[1]] and S.passages(PAPER, set()) == []


def test_a_false_sentence_is_corrected_and_every_other_character_stays():
    text, (found,) = _correct(_wrong(FALSE, TRUE))
    assert text == PAPER.split("## References")[0].replace(FALSE, TRUE) and found["left"] == ""


def test_a_sentence_with_nothing_true_left_is_taken_out():
    text, (found,) = _correct(_wrong("A line marks the period.", "", "phase.png"))
    assert "A line marks" not in text and "for 4 masses. " in text and "The phase was not fitted." in text and not found["left"]


@pytest.mark.parametrize("sentence, instead", [
    ("Figure 1 shows the error of all schemes.", TRUE),  # not the paper's words
    ("Error of the three schemes.", ""),  # the caption, not the text
    (FALSE, "Figure 1 shows the error of the 2 schemes."),  # a number no record holds
    (FALSE, "Figure 2 shows the error of the three schemes."),  # another figure
    ("The error falls with the step [1].", ""),  # the source it cites would go with it
    ("draws the phase for 4 masses.", ""),  # half a sentence
])
def test_a_correction_that_breaks_a_rule_leaves_the_sentence_and_says_why(sentence, instead):
    text, (found,) = _correct(_wrong(sentence, instead))
    assert text == PAPER.split("## References")[0] and found["left"]


def _quest(tmp_path, reply, *, captions=True):
    (tmp_path / "figures").mkdir()
    for name in ("error.png", "phase.png"):
        (tmp_path / "figures" / name).write_bytes(b"\x89PNG" + name.encode())
    if captions:
        W.keep(tmp_path, {"captions": [{"file": n, "caption": "Error."} for n in ("error.png", "phase.png")]},
               ["error.png", "phase.png"], PAPER)
    seen = []

    async def chat(messages, *, node=None, temperature=0.2):
        seen.append((node, messages[0]["content"]))
        if isinstance(reply, Exception):
            raise reply
        return reply
    me = SimpleNamespace(quest_root=tmp_path, _log=logging.getLogger("t"), _chat_messages=chat, _prompts=_load_prompts(),
                         _untraced_numbers=lambda state: _untraced)
    state = {"quest_root": str(tmp_path), "figures": ["error.png", "phase.png"], "figure_records": {}}
    return seen, lambda text: asyncio.run(Engine._check_figure_sentences(me, text, state))


def test_the_pictures_are_read_once_beside_the_passages_and_the_list_of_sources_is_left_alone(tmp_path):
    seen, check = _quest(tmp_path, json.dumps({"wrong": [_wrong(FALSE, TRUE)]}))
    paper = check(PAPER)
    assert paper == PAPER.replace(FALSE, TRUE, 1) and "shows the error of the three schemes.\n" in paper.split("## References")[1]
    (node, content), = seen
    assert node == "write.figure_text" and "for 4 masses" in content[0]["text"] and "The cost is in" not in content[0]["text"]
    assert [c["text"] for c in content[1:] if c["type"] == "text"] == ["[error.png] (Figure 1)", "[phase.png] (Figure 2)"]
    assert check(paper) == paper and len(seen) == 1  # the same words and pictures are not read twice
    (tmp_path / "figures" / "phase.png").write_bytes(b"\x89PNG drawn again")
    check(paper)
    assert len(seen) == 2 and len(seen[1][1]) == 3  # read again, without the figure that has no caption for its picture


def test_a_model_that_wrote_no_caption_or_gives_no_answer_leaves_the_paper(tmp_path):
    for n, reply in enumerate(("never asked", RuntimeError("no images"), "not json", "{}")):
        root = tmp_path / str(n)
        root.mkdir()
        seen, check = _quest(root, reply, captions=n > 0)
        assert check(PAPER) == PAPER and len(seen) == min(n, 1) and not (root / S.FILE).exists()


def test_the_paper_the_write_step_leaves_holds_the_corrected_sentence(tmp_path):
    from tests.test_figure_labels import STATE, _engine

    eng = _engine(tmp_path)
    name, = STATE["figure_records"]
    W.keep(eng.quest_root, {"captions": [{"file": name, "caption": "Rate of false findings."}]}, [name], "")
    asked = []

    async def chat(prompt, **kw):
        return ("# P\n\n## Abstract\n\nA rate is counted.\n\n## Methods\n\n" + "The rate is counted over all trials. " * 9
                + "\n\n## Results\n\nFigure 1 shows the rate with its limit drawn as a line.\n")

    async def chat_messages(messages, *, node="", **kw):
        asked.append(node)
        return json.dumps({"wrong": [_wrong("Figure 1 shows the rate with its limit drawn as a line.", "Figure 1 shows the rate.", name)]})

    eng._chat, eng._chat_messages = chat, chat_messages
    out = asyncio.run(eng._node_write(dict(STATE)))
    paper = Path(out["paper_md"]).read_text(encoding="utf-8")
    assert asked == ["write.figure_text"]
    assert "Figure 1 shows the rate." in paper and "drawn as a line" not in paper and f"(figures/{name})" in paper


def _drawn(*lines, other=False, bars=0):
    return {"axes": [{"draws_other": other, "error_bar_sets": bars, "lines": [{"x": [1.0, 2.0], "y": list(y)} for y in lines]}]}


def test_two_drawings_are_the_same_when_every_line_of_the_one_is_in_the_other():
    old = _drawn([1.0, 2.0], [3.0, 4.0])
    assert same_content(old, _drawn([3.0, 4.0004], [1.0, 2.0]))  # another order, to the precision a table keeps
    assert not same_content(old, _drawn([1.0, 2.0])) and not same_content(old, _drawn([1.0, 2.0], [3.0, 4.1]))
    assert not same_content(old, _drawn([1.0, 2.0], [3.0, 4.0], [5.0, 6.0]))
    assert not same_content(old, _drawn([1.0, 2.0], [3.0, 4.0], other=True)) and not same_content(old, _drawn([1.0, 2.0], [3.0, 4.0], bars=1))
    assert same_content(None, old) and not same_content(old, None)


def test_a_loop_drawn_from_low_to_high_x_is_another_drawing():
    """A sweep up and back is one line over the same x twice: its points sorted join up and down at every x."""
    def drawn(points, style="-"):
        return {"axes": [{"lines": [{"x": [x for x, _y in points], "y": [y for _x, y in points], "linestyle": style}]}]}

    loop = [(0.0, 0.0), (1.0, 0.1), (2.0, 0.9), (1.0, 0.8), (0.0, 0.05)]
    assert same_content(drawn(loop), drawn(loop[::-1])) and not same_content(drawn(loop), drawn(sorted(loop)))
    assert same_content(drawn(loop, "None"), drawn(sorted(loop), "None"))  # marks alone are joined by nothing


def test_the_lines_of_a_redraw_are_no_figure_of_their_own(tmp_path):
    folder = tmp_path / ".fi" / "figure_records"
    folder.mkdir(parents=True)
    for name in ("error.json", "error.seed0.json", "error.redrawn.json"):
        (folder / name).write_text(json.dumps(_drawn([1.0, 2.0])), encoding="utf-8")
    assert list(records_of(tmp_path)) == ["error"]
