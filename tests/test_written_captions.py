"""Figure captions written from the pictures (core/written_captions.py), kept with the picture they were written for."""
import asyncio
import json
import logging
from types import SimpleNamespace

from core import written_captions as W
from core.engine import Engine, _figure_caption_text, _place_figures

PAPER = "## Methods\nA mass of 2 kg is followed with steps of 0.1 and 0.05 s.\n\n## Results\nFigure 1 shows the error. It is 0.3."
RECORD = {"axes": [{"xlabel": "Step (s)", "ylabel": "", "series": [{"label": "explicit"}, {"label": "implicit"}]}]}


def _quest(tmp_path, *names):
    (tmp_path / "figures").mkdir()
    for n in names:
        (tmp_path / "figures" / n).write_bytes(b"\x89PNG" + n.encode())
    return tmp_path


def test_a_caption_keeps_the_sentences_the_paper_and_record_support():
    text = "Figure 3. Error against step size for a mass of 2 kg. The dotted line marks 0.07. Open squares: implicit"
    assert W.held_to(text, PAPER) == "Error against step size for a mass of 2 kg. Open squares: implicit."
    assert W.held_to("Error for a mass of 9 kg. Open squares: implicit.", PAPER) == ""  # what is shown is itself wrong
    assert W.held_to("Error of $x$ and of $y. Open squares: implicit.", PAPER) == ""  # a formula left open
    long = "Error against step size. " + "Every open square stands for the implicit scheme here. " * 20
    assert len(W.held_to(long, PAPER).split()) <= W.MOST_WORDS


def test_a_caption_goes_with_the_picture_it_was_written_for(tmp_path):
    root = _quest(tmp_path, "error.png")
    answer = {"captions": [{"file": "error.png", "caption": "Error against step size."}, {"file": "other.png", "caption": "x."}]}
    assert W.wanting(root, ["error.png"]) == ["error.png"]
    assert W.keep(root, answer, ["error.png"], PAPER) == ["error.png"]
    assert W.caption(root, "error.png") == "Error against step size." and W.wanting(root, ["error.png"]) == []
    (root / "figures" / "error.png").write_bytes(b"\x89PNG drawn again")
    assert W.caption(root, "error.png") == "" and W.wanting(root, ["error.png"]) == ["error.png"]


def test_what_only_the_record_knows_follows_the_written_caption():
    record = {**RECORD, "replicate_mean": {"n": 5}, "note": "Rows at 2 kg."}
    assert _figure_caption_text("error.png", record, n_seeds=5, written="Error [log scale].") == (
        "Error (log scale). Each line is the mean of 5 seeds, shaded with its 95% confidence interval. Rows at 2 kg.")
    assert _figure_caption_text("error.png", RECORD, n_seeds=None) == "Step (s)."  # none written: FI's own, as before


def test_a_line_the_reader_cannot_find_is_said_after_the_written_caption():
    ax = {"xlabel": "Step (s)", "ylabel": "Error", "series": [{"label": "B", "shows": "outside the axis"},
                                                              {"label": "A", "shows": "a line"}]}
    assert _figure_caption_text("error.png", {"axes": [ax]}, n_seeds=None, written="Error against step size.") == (
        "Error against step size. B is not visible: it lies outside the plotted range.")


def test_a_number_is_held_to_its_own_figure_and_to_the_paper_as_it_reads_now(tmp_path):
    assert W.held_to("Error against step size. The mass is 9kg. The step is 1e-3 s.", PAPER) == "Error against step size."
    assert W.held_to("A 3D view of the error.", PAPER) == "A 3D view of the error."
    root = _quest(tmp_path, "error.png", "phase.png")
    records = {"phase.png": {"axes": [{"xlabel": "Step (s)", "texts": ["limit 0.07"]}]}}
    said = "Error for a mass of 2 kg. The line marks 0.07."
    W.keep(root, {"captions": [{"file": n, "caption": said} for n in ("error.png", "phase.png")]}, ["error.png", "phase.png"], PAPER, records)
    assert W.caption(root, "error.png") == "Error for a mass of 2 kg." and W.caption(root, "phase.png") == said
    assert W.let_go(root, ["error.png", "phase.png"], PAPER, records) == []
    assert W.let_go(root, ["error.png"], PAPER.replace("2 kg", "5 kg"), records) == ["error.png"] and W.caption(root, "error.png") == ""


def test_a_picture_that_cannot_be_read_never_stops_the_paper(tmp_path, monkeypatch):
    root = _quest(tmp_path, "error.png")
    W.keep(root, {"captions": [{"file": "error.png", "caption": "Error against step size."}]}, ["error.png"], PAPER)

    def broken(_path):
        raise PermissionError("in use")
    monkeypatch.setattr(W, "_sha", broken)
    assert W.caption(root, "error.png") == ""


def _engine(root, reply):
    seen = []

    async def chat(messages, *, node=None, temperature=0.2):
        seen.append(messages[0]["content"])
        if isinstance(reply, Exception):
            raise reply
        return reply
    me = SimpleNamespace(quest_root=root, _log=logging.getLogger("t"), _chat_messages=chat,
                         _prompts=Engine._load_prompts() if hasattr(Engine, "_load_prompts") else None)
    if me._prompts is None:
        from pathlib import Path
        from string import Template
        me._prompts = {"figure_captions": Template((Path(W.__file__).parents[1] / "agents/figure_captions.md").read_text(encoding="utf-8"))}
    return me, seen


def _state(root):
    return {"quest_root": str(root), "figures": ["error.png"], "figure_records": {"error.png": RECORD}}


def test_the_model_sees_picture_paper_and_record_and_its_caption_is_printed(tmp_path):
    root = _quest(tmp_path, "error.png")
    me, seen = _engine(root, json.dumps({"captions": [{"file": "error.png", "caption": "Error for a mass of 2 kg. Open squares: implicit."}]}))
    asyncio.run(Engine._ask_captions(me, PAPER, _state(root)))
    asyncio.run(Engine._ask_captions(me, PAPER, _state(root)))
    assert len(seen) == 1  # kept: a rewrite asks nothing
    text = seen[0][0]["text"]
    assert "A mass of 2 kg" in text and "implicit" in text and seen[0][2]["type"] == "image_url"
    paper, _placed, _n = _place_figures(PAPER, _state(root))
    assert "![**Figure 1.** Error for a mass of 2 kg. Open squares: implicit.](figures/error.png)" in paper


def test_without_an_answer_the_composed_caption_stands(tmp_path):
    root = _quest(tmp_path, "error.png")
    for reply in (RuntimeError("no images"), "not json"):
        me, _seen = _engine(root, reply)
        asyncio.run(Engine._ask_captions(me, PAPER, _state(root)))
        assert "![**Figure 1.** Step (s).](figures/error.png)" in _place_figures(PAPER, _state(root))[0]
