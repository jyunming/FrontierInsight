"""The figures of a paper are FI's (``core/engine.py``: ``_figure_numbers``, ``_place_figures``, ``_figure_caption_text``,
called by the write node): every figure the run drew goes in under the number the writer was given, with a caption FI
writes from its own record of what the figure draws, and every image the draft wrote itself is taken out."""

from __future__ import annotations

import re
import asyncio
from pathlib import Path

import pytest

from core.config import (
    Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig,
)
from core import paper_scope
from core.engine import (
    Engine,
    _figure_caption_text,
    _figure_list_for_prompt,
    _figure_numbers,
    _place_figures,
    _without_figure_embeds,
)

PLAN = {"figures_planned": ["error_vs_step.png", "cost_by_size.png", "spread_map.png"]}
FIGURES = ["spread_map.png", "cost_by_size.png", "error_vs_step.png"]
RECORDS = {
    "error_vs_step.png": {"axes": [{"ylabel": "error", "series": [
        {"label": "scheme A", "min": 0.001, "max": 0.2, "shows": "yes"}]}]},
    "cost_by_size.png": {"axes": [{"ylabel": "seconds", "series": []}]},
    "spread_map.png": {"axes": [{"ylabel": "Spread over the grid", "series": []}]},
}
STATE = {"design": PLAN, "figures": FIGURES, "figure_records": RECORDS}
# A draft that discusses every figure by number and embeds none.
DRAFT = (
    "# T\n\n## Results\n\n"
    "**Accuracy.** Figure 1 shows the error falling as the step shrinks,\n"
    "for each scheme.\n\n"
    "**Cost.** Figure 2 shows the time each size took.\n\n"
    "Figure 3 maps the spread across the grid.\n\n"
    "## References\n\n1. A cited paper.\n"
)


def _embed_line(markdown: str, name: str) -> int:
    lines = markdown.split("\n")
    return next(i for i, line in enumerate(lines) if f"](figures/{name})" in line)


def _paragraph_above(lines: list[str], at: int) -> str:
    end = at - 1
    while end >= 0 and not lines[end].strip():
        end -= 1
    start = end
    while start >= 0 and lines[start].strip():
        start -= 1
    return " ".join(lines[start + 1:end + 1])


# ---- the numbers, fixed before the paper is written ---------------------------------------------------------------------

def test_the_planned_figures_come_first_in_the_planned_order_then_the_others_as_drawn() -> None:
    state = {**STATE, "design": {"figures_planned": ["cost_by_size.png", "never_drawn.png"]}}
    assert _figure_numbers(state) == {"cost_by_size.png": 1, "spread_map.png": 2, "error_vs_step.png": 3}


def test_a_figure_whose_record_says_it_draws_nothing_has_no_number() -> None:
    records = {**RECORDS, "cost_by_size.png": {"axes": [{"title": "Cost", "series": [{"label": "a", "shows": "no points"}]}]}}
    numbers = _figure_numbers({**STATE, "figure_records": records})
    assert "cost_by_size.png" not in numbers
    assert numbers == {"error_vs_step.png": 1, "spread_map.png": 2}


def test_the_writer_is_given_the_numbers() -> None:
    listing = _figure_list_for_prompt(STATE)  # type: ignore[arg-type]
    assert "- Figure 1: figures/error_vs_step.png" in listing
    assert "- Figure 2: figures/cost_by_size.png" in listing
    assert "- Figure 3: figures/spread_map.png" in listing


# ---- placing ------------------------------------------------------------------------------------------------------------

def test_each_figure_goes_after_the_paragraph_that_first_names_its_number() -> None:
    out, placed, written = _place_figures(DRAFT, STATE)  # type: ignore[arg-type]

    assert placed == ["error_vs_step.png", "cost_by_size.png", "spread_map.png"] and written == 0
    lines = out.split("\n")
    for number, name in enumerate(placed, start=1):
        at = _embed_line(out, name)
        assert lines[at].startswith(f"![**Figure {number}.** {RECORDS[name]['axes'][0]['ylabel'].capitalize()}.")
        assert f"Figure {number}" in _paragraph_above(lines, at)
    assert _embed_line(out, "spread_map.png") < lines.index("## References")


def test_the_drafts_own_images_and_captions_are_replaced_by_fis() -> None:
    draft = DRAFT.replace(
        "for each scheme.\n",
        "for each scheme.\n\n![**Figure 1.** The error is flat for every scheme.](figures/error_vs_step.png){width=80%}\n")
    out, placed, written = _place_figures(draft, STATE)  # type: ignore[arg-type]

    assert written == 1
    assert "flat for every scheme" not in out, "no caption in the paper is the writer's"
    assert out.count("](figures/error_vs_step.png)") == 1
    assert len(placed) == 3


OUT_OF_ORDER = ("## Results\n\nFigure 2 shows the cost.\n\nFigure 1 shows the error.\n\n"
                "{{figure:fig2_extra:drawn @ series=a, panel=1}}\n\n## Discussion\n\nAs Figures 1 and 2 show, it holds.\n\n"
                "## References\n\n1. A.\n")


def test_a_figure_the_prose_names_out_of_order_goes_beside_its_own_paragraph() -> None:
    # Beside the text that names it wins over number order; the write node then numbers the figures by place.
    out, _, _ = _place_figures(OUT_OF_ORDER, STATE)  # type: ignore[arg-type]
    lines = out.split("\n")
    cost, error = _embed_line(out, "cost_by_size.png"), _embed_line(out, "error_vs_step.png")
    assert lines.index("Figure 2 shows the cost.") < cost < lines.index("Figure 1 shows the error.") < error
    assert error < _embed_line(out, "spread_map.png") < lines.index("## Discussion")


def test_the_figures_are_numbered_in_the_order_they_stand_and_every_reference_with_them(tmp_path: Path) -> None:
    from core.engine import _keep_figure_numbers, _number_figures_by_place

    state = {**STATE, "quest_root": str(tmp_path)}
    placed, _, _ = _place_figures(OUT_OF_ORDER, state)  # type: ignore[arg-type]
    out, by_place = _number_figures_by_place(placed, state)  # type: ignore[arg-type]
    assert by_place == {"cost_by_size.png": 1, "error_vs_step.png": 2, "spread_map.png": 3}
    lines = out.split("\n")
    assert lines[_embed_line(out, "cost_by_size.png")].startswith("![**Figure 1.** Seconds.")
    assert lines[_embed_line(out, "error_vs_step.png")].startswith("![**Figure 2.** Error.")
    assert "Figure 1 shows the cost." in lines and "Figure 2 shows the error." in lines
    assert "As Figures 2 and 1 show, it holds." in lines  # a list names the same two figures
    assert "{{figure:fig2_extra:drawn @ series=a, panel=1}}" in lines, "FI's marks name a file, never a number"
    # the PDF's own renumbering by place now has nothing left to do
    from generation._figure_captions import _figure_order
    assert _figure_order(lines) is None
    # with the numbers kept, placing and numbering the figures again gives the same paper
    _keep_figure_numbers(tmp_path, by_place)
    again, _, _ = _place_figures(out, state)  # type: ignore[arg-type]
    assert again == out and _number_figures_by_place(again, state) == (out, by_place)  # type: ignore[arg-type]


def test_a_paper_in_number_order_is_left_as_it_is() -> None:
    from core.engine import _keep_figure_numbers, _number_figures_by_place

    placed, _, _ = _place_figures(DRAFT, STATE)  # type: ignore[arg-type]
    assert _number_figures_by_place(placed, STATE) == (placed, _figure_numbers(STATE))  # type: ignore[arg-type]


def test_every_reader_uses_the_numbers_the_placed_paper_gave_while_the_figures_are_the_same(tmp_path: Path) -> None:
    from core.engine import _keep_figure_numbers, _number_figures_by_place

    state = {**STATE, "quest_root": str(tmp_path)}
    _keep_figure_numbers(tmp_path, {"cost_by_size.png": 1, "error_vs_step.png": 2, "spread_map.png": 3})
    assert _figure_numbers(state) == {"cost_by_size.png": 1, "error_vs_step.png": 2, "spread_map.png": 3}
    assert "- Figure 1: figures/cost_by_size.png" in _figure_list_for_prompt(state)  # type: ignore[arg-type]
    # another set of figures is numbered from the plan again
    other = {**state, "figures": ["error_vs_step.png", "cost_by_size.png"]}
    assert _figure_numbers(other) == {"error_vs_step.png": 1, "cost_by_size.png": 2}
    assert _figure_numbers(STATE) == {"error_vs_step.png": 1, "cost_by_size.png": 2, "spread_map.png": 3}


def test_placement_and_the_renderer_read_the_same_figure_numbers_from_a_reference() -> None:
    from core.engine import _figure_numbers_named
    from generation._figure_captions import numbers_named

    for line, named in (("Figures 8 to 11 show it.", {8, 9, 10, 11}), ("Figs. 2–4 and Figure 6.", {2, 3, 4, 6}),
                        ("Figures 1, 2 and 3.", {1, 2, 3}), ("(Figure 5).", {5}), ("See figures/figure3.png.", set())):
        assert _figure_numbers_named(line) == numbers_named(line) == named, line


def test_a_figure_the_prose_never_names_goes_before_the_source_lists() -> None:
    out, placed, _ = _place_figures("## Results\n\nText.\n\n## References\n\n1. A.\n", STATE)  # type: ignore[arg-type]
    lines = out.split("\n")
    assert len(placed) == 3
    assert all(_embed_line(out, name) < lines.index("## References") for name in placed)


def test_an_unplanned_figure_the_run_drew_is_placed_too() -> None:
    state = {**STATE, "design": {"figures_planned": ["error_vs_step.png"]}}
    _, placed, _ = _place_figures(DRAFT, state)  # type: ignore[arg-type]
    assert sorted(placed) == sorted(FIGURES)


def test_placing_the_figures_again_gives_the_same_paper() -> None:
    once, _, _ = _place_figures(DRAFT, STATE)  # type: ignore[arg-type]
    twice, placed, written = _place_figures(once, STATE)  # type: ignore[arg-type]
    assert twice == once and written == 3 and len(placed) == 3


def test_taking_the_figures_out_gives_back_the_text_they_were_placed_in() -> None:
    once, _, _ = _place_figures(DRAFT, STATE)  # type: ignore[arg-type]
    assert _without_figure_embeds(once) == (DRAFT, 3)


def test_an_image_inside_a_code_fence_is_left_as_it_is() -> None:
    fenced = "```\n![x](figures/error_vs_step.png)\n```\n"
    assert _without_figure_embeds(fenced) == (fenced, 0)


def test_an_image_of_no_file_the_draft_wrote_is_taken_out() -> None:
    # printed, its caption would be a figure of its own and every figure after it would get another number
    draft = "## Methods\n\nThe cut-off was fixed.\n\n![Figure 1 is put here by the system](none)\n\n**Run.** Text.\n"
    assert _without_figure_embeds(draft) == ("## Methods\n\nThe cut-off was fixed.\n\n**Run.** Text.\n", 1)
    assert _without_figure_embeds("See ![a](b.png){width=50%} and [a link](c.html).") == ("See  and [a link](c.html).", 1)


def test_with_no_figure_nothing_is_placed() -> None:
    assert _place_figures(DRAFT, {"figures": []}) == (DRAFT, [], 0)  # type: ignore[arg-type]


# A draft that refers to two figures only through FI's marks (one written by the writer, one as FI rendered it), in
# another order than their numbers, and never to the third.
MARKED = (
    "# T\n\n## Results\n\n### Spread\n\n"
    "{{figure:spread_map:drawn @ series=spread, panel=1}}\n\n"
    "<!-- fi:fact-figure-range-spread_map-args00 -->The spread spans 1 to 2<!-- /fi:fact-figure-range-spread_map-args00 -->"
    "\n\n### Accuracy\n\nThe error falls as the step shrinks.\n\n"
    "{{figure:error_vs_step:trend @ series=error, panel=1}}\n\n"
    "## Discussion\n\nIt holds.\n\n## Limitations\n\nOne seed only.\n\n## References\n\n1. A cited paper.\n"
)


def test_a_figure_referred_to_only_by_fis_marks_goes_beside_them_not_after_the_limitations() -> None:
    out, placed, _ = _place_figures(MARKED, STATE)  # type: ignore[arg-type]
    lines = out.split("\n")
    spread, error = _embed_line(out, "spread_map.png"), _embed_line(out, "error_vs_step.png")
    rendered = next(i for i, ln in enumerate(lines) if "fi:fact-figure-range-spread_map" in ln)
    # after the last of the paragraphs that hold its marks, still in its own section
    assert rendered < spread < lines.index("### Accuracy")
    assert lines.index("### Accuracy") < error < lines.index("## Discussion")
    assert "{{figure:error_vs_step" in _paragraph_above(lines, error)
    assert len(placed) == 3


def test_a_figure_the_prose_never_refers_to_goes_at_the_end_of_the_results() -> None:
    out, _, _ = _place_figures(MARKED, STATE)  # type: ignore[arg-type]
    lines = out.split("\n")
    cost = _embed_line(out, "cost_by_size.png")
    assert _embed_line(out, "error_vs_step.png") < cost < lines.index("## Discussion")


def test_every_figure_a_range_or_a_list_of_numbers_names_goes_after_it() -> None:
    for words in ("Figures 1 to 3 show the error, the cost and the spread.",
                  "Figures 1, 2 and 3 show the error, the cost and the spread.",
                  "Figs. 1–3 show the error, the cost and the spread."):
        draft = f"## Results\n\n{words}\n\nThe end of the results.\n\n## Discussion\n\nIt holds.\n\n## References\n\n1. A.\n"
        out, _, _ = _place_figures(draft, STATE)  # type: ignore[arg-type]
        lines = out.split("\n")
        named = lines.index(words)
        at = [_embed_line(out, name) for name in ("error_vs_step.png", "cost_by_size.png", "spread_map.png")]
        assert named < at[0] < at[1] < at[2] < lines.index("The end of the results."), words


def test_a_figure_of_a_cited_work_is_no_place_for_the_papers_figure() -> None:
    draft = ("## Introduction\n\nThe classic result is Fig. 1 of [4].\n\n## Results\n\nFigure 1 shows the error.\n\n"
             "## Discussion\n\nIt holds.\n\n## References\n\n1. A.\n")
    out, _, _ = _place_figures(draft, STATE)  # type: ignore[arg-type]
    lines = out.split("\n")
    assert lines.index("Figure 1 shows the error.") < _embed_line(out, "error_vs_step.png") < lines.index("## Discussion")


def test_placing_the_figures_of_a_marked_draft_again_gives_the_same_paper() -> None:
    once, _, _ = _place_figures(MARKED, STATE)  # type: ignore[arg-type]
    assert _place_figures(once, STATE)[0] == once  # type: ignore[arg-type]
    assert _without_figure_embeds(once) == (MARKED, 3)


# ---- the caption, from the records only --------------------------------------------------------------------------------

def test_a_caption_says_what_is_plotted_and_the_reference_lines_not_an_inventory_of_the_drawing() -> None:
    record = {"axes": [{"ylabel": "Energy drift", "series": [
        {"label": "scheme A", "shows": "yes"}, {"label": "scheme B", "shows": "flat"},
        {"label": "limit", "y": 0.5, "shows": "reference line"}]}]}
    caption = _figure_caption_text("drift.png", record, n_seeds=None)
    assert caption == "Energy drift. Marked: limit at 0.5."


def test_a_panel_with_no_title_is_described_by_its_axes() -> None:
    record = {"axes": [{"ylabel": "error", "xlabel": "step size", "series": []}]}
    assert _figure_caption_text("e.png", record, n_seeds=None) == "Error against step size."


def test_a_figure_with_no_record_is_described_by_its_file_name_and_never_left_empty() -> None:
    assert _figure_caption_text("cost_by_size.png", None, n_seeds=None) == "Cost by size."


def test_a_grid_of_panels_is_described_by_name_and_panel_count() -> None:
    record = {"axes": [{"title": f"a={a}, b={b}", "series": []} for a in (1, 2, 3) for b in (4, 5, 6)]}
    assert _figure_caption_text("spread_grid.png", record, n_seeds=None).startswith("Spread grid (9 panels).")


def test_a_grid_of_several_results_against_one_axis_is_not_described_by_its_file_name() -> None:
    """A paper printed "Fig yields by speed (6 panels)." under five results against one setting and a key."""
    drawn = [{"label": "A", "min": 0.1, "max": 0.9, "shows": "yes"}]
    results = ["Yield", "Loss", "Drift", "Rate"]
    axes = [{"title": "", "xlabel": "Width (cm)", "ylabel": y, "series": drawn} for y in results]
    key = {"title": "", "xlabel": "", "ylabel": "", "series": [], "texts": ["Dashed: the limit"]}
    assert _figure_caption_text("fig_part1_measures.png", {"axes": [*axes, key]}, n_seeds=None).startswith(
        "Yield, Loss, Drift and Rate against Width (cm) (4 panels).")
    # another axis in one panel: nothing they share, so the file's name
    other = [*axes[:3], {**axes[3], "xlabel": "Depth (cm)"}]
    assert _figure_caption_text("fig_part1_measures.png", {"axes": other}, n_seeds=None).startswith(
        "Fig part1 measures (4 panels).")


def test_a_grid_with_the_figures_own_axis_labels_is_described_by_them() -> None:
    axes = [{"title": f"kiln {i}", "xlabel": "", "ylabel": "", "series": []} for i in range(4)]
    record = {"axes": axes, "shared_xlabel": "Hour", "shared_ylabel": "Heat (kW)"}
    assert _figure_caption_text("fig_heat_kilns.png", record, n_seeds=None) == "Heat (kW) against Hour (4 panels)."


def test_a_grid_whose_titles_the_papers_copy_leaves_out_is_told_apart_in_the_caption() -> None:
    """Before: "Depth against Width (4 panels)." under four maps with no title on them: nothing said which was which."""
    titles = ["Wax: first pass", "Wax: second pass", "Resin: first pass", "Resin: second pass"]
    record = {"axes": [{"title": t, "xlabel": "Width", "ylabel": "Depth", "series": [], "grid": [2, 2, i // 2, i // 2 + 1, i % 2, i % 2 + 1],
                        "place": [0.1 + 0.5 * (i % 2), 0.6 - 0.5 * (i // 2), 0.35, 0.3]} for i, t in enumerate(titles)]}
    assert _figure_caption_text("maps.png", record, n_seeds=None) == "Depth against Width (4 panels)."  # the titles stand on it
    caption = _figure_caption_text("maps.png", {**record, "paper_dropped": titles}, n_seeds=None)
    assert caption == ('Depth against Width ("Wax: first pass", top left; "Wax: second pass", top right; "Resin: first pass", '
                       'bottom left; "Resin: second pass", bottom right).')


def test_a_panel_that_draws_nothing_is_left_out_of_the_caption() -> None:
    record = {"axes": [{"ylabel": "Rate", "series": [{"label": "a", "shows": "yes"}]},
                       {"ylabel": "Odds", "series": [{"label": "b", "shows": "no points"}]}]}
    caption = _figure_caption_text("r.png", record, n_seeds=None)
    assert "Rate" in caption and "Odds" not in caption


def test_the_layout_and_the_line_styles_are_the_writer_s_facts_not_the_caption_s() -> None:
    """The original failure: "Two panels side by side in one row (left: ...). Solid lines, dashed lines and markers are
    drawn; no dotted line is drawn." under a paper's figure."""
    record = {"axes": [{"title": "Left", "series": []}, {"title": "Right", "series": []}]}
    facts = {"two:layout": "two panels side by side", "two:lines": "the dashed line is the reference"}
    caption = _figure_caption_text("two.png", record, n_seeds=None, facts=facts)
    assert caption == '"Left"; "Right".'


def test_a_mean_over_seeds_is_said_in_the_caption() -> None:
    record = {"axes": [{"title": "Rate", "series": []}], "replicate_mean": {"n": 5}}
    assert "mean of 5 seeds" in _figure_caption_text("r.png", record, n_seeds=5)


def test_a_sourced_figure_says_where_it_is_from_and_that_it_is_not_the_studys_data() -> None:
    credit = {"file": "diagram.png", "caption": "A schematic of the apparatus", "source_url": "https://example.org/x",
              "license": "CC BY 4.0"}
    caption = _figure_caption_text("diagram.png", None, n_seeds=None, credit=credit)
    assert caption == ("A schematic of the apparatus. Source: https://example.org/x, CC BY 4.0; an illustration from "
                       "that source, not this study's data.")


# ---- the write node -----------------------------------------------------------------------------------------------------

def _engine(tmp_path: Path) -> Engine:
    eng = Engine(Config(
        topic="t", title="t", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=2, review_loop=False),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
    ))
    eng.quest_root = tmp_path  # type: ignore[attr-defined]
    eng.fi_dir = tmp_path / ".fi"  # type: ignore[attr-defined]
    return eng


@pytest.mark.parametrize("draft", [
    DRAFT,
    # A draft that wrote its own image with a caption the record contradicts.
    DRAFT.replace("Figure 3 maps", "![**Figure 1.** Nothing changes.](figures/error_vs_step.png)\n\nFigure 3 maps"),
])
def test_the_write_node_delivers_every_figure_with_fis_captions_without_spending_an_iteration(
    tmp_path: Path, draft: str,
) -> None:
    eng = _engine(tmp_path)
    (tmp_path / "paper").mkdir(parents=True, exist_ok=True)

    async def fake_chat(prompt, *, node=None, temperature=None):  # noqa: ANN001
        return draft

    eng._chat = fake_chat  # type: ignore[assignment]
    eng._writing_skills_block = lambda state: ""  # type: ignore[assignment]
    eng._resolve_write_persona = lambda state: ""  # type: ignore[assignment]
    patch = asyncio.run(eng._node_write({  # type: ignore[arg-type]
        "topic": "t", "title": "t", "iteration": 0, **STATE,
    }))

    written = Path(patch["paper_md"]).read_text(encoding="utf-8")
    for number, name in enumerate(["error_vs_step.png", "cost_by_size.png", "spread_map.png"], start=1):
        assert written.count(f"](figures/{name})") == 1, name
        assert f"![**Figure {number}.** {RECORDS[name]['axes'][0]['ylabel'].capitalize()}." in written
    assert "Nothing changes" not in written
    assert "iteration" not in patch, "placing the figures costs no iteration"


def test_the_write_node_puts_a_figure_its_draft_refers_to_only_by_fis_mark_beside_that_mark(tmp_path: Path) -> None:
    # The writer may say nothing of its own about a figure with a call record: its only reference is FI's mark, which
    # names no number. The delivered paper had every such figure after its last section.
    eng = _engine(tmp_path)
    state = _quest(tmp_path, _record(_panel()))
    (tmp_path / "paper").mkdir(parents=True, exist_ok=True)
    draft = ("# T\n\n## Abstract\n\nA study.\n\n## Results\n\n### Accuracy\n\nThe error was measured.\n\n"
             "{{figure:error_vs_step:drawn @ series=error, panel=1}}\n\n### Cost\n\nThe cost was measured.\n\n"
             "## Discussion\n\nIt holds.\n\n## Limitations\n\nOne seed only.\n")

    async def fake_chat(prompt, *, node=None, temperature=None):  # noqa: ANN001
        return draft

    eng._chat = fake_chat  # type: ignore[assignment]
    eng._writing_skills_block = lambda state: ""  # type: ignore[assignment]
    eng._resolve_write_persona = lambda state: ""  # type: ignore[assignment]
    patch = asyncio.run(eng._node_write({"topic": "t", "title": "t", "iteration": 0, **state}))  # type: ignore[arg-type]

    lines = Path(patch["paper_md"]).read_text(encoding="utf-8").split("\n")
    at = next(i for i, ln in enumerate(lines) if "](figures/error_vs_step.png)" in ln)
    mark = next(i for i, ln in enumerate(lines) if "fi:fact-figure-drawn-error_vs_step" in ln)
    assert lines.index("### Accuracy") < mark < at < lines.index("### Cost")
    # the figures the draft never refers to close the results, before the discussion
    for name in ("cost_by_size.png", "spread_map.png"):
        assert next(i for i, ln in enumerate(lines) if f"](figures/{name})" in ln) < lines.index("## Discussion")


def test_the_paper_the_slides_and_the_poster_give_each_figure_the_number_of_its_place(tmp_path: Path) -> None:
    from generation._paper_figures import paper_figure_set

    eng = _engine(tmp_path)
    state = _quest(tmp_path, _record(_panel()))
    (tmp_path / "paper").mkdir(parents=True, exist_ok=True)
    (tmp_path / "figures").mkdir(exist_ok=True)
    for name in FIGURES:
        (tmp_path / "figures" / name).write_bytes(b"png")
    draft = ("# T\n\n## Abstract\n\nA study.\n\n## Results\n\n### Cost\n\nFigure 2 shows the time each size took.\n\n"
             "### Accuracy\n\n{{figure:error_vs_step:drawn @ series=error, panel=1}}\n\n## Discussion\n\nIt holds.\n")

    async def fake_chat(prompt, *, node=None, temperature=None):  # noqa: ANN001
        return draft

    eng._chat = fake_chat  # type: ignore[assignment]
    eng._writing_skills_block = lambda state: ""  # type: ignore[assignment]
    eng._resolve_write_persona = lambda state: ""  # type: ignore[assignment]
    patch = asyncio.run(eng._node_write({"topic": "t", "title": "t", "iteration": 0, **state}))  # type: ignore[arg-type]

    paper = Path(patch["paper_md"]).read_text(encoding="utf-8")
    import re as _re
    captions = [(int(n), name) for n, name in _re.findall(r"!\[\*\*Figure (\d+)\.\*\*[^\n]*?\]\(figures/([^)\s]+)\)", paper)]
    assert captions == [(1, "cost_by_size.png"), (2, "error_vs_step.png"), (3, "spread_map.png")]
    assert "Figure 1 shows the time each size took." in paper
    numbers = json.loads((tmp_path / ".fi" / "figure_numbers.json").read_text(encoding="utf-8"))
    assert numbers == {name: n for n, name in captions}
    _shown, slide_numbers = paper_figure_set(paper, FIGURES, {**state, "quest_root": str(tmp_path)}, tmp_path)
    assert slide_numbers == {"error_vs_step.png": 2}, "the slides and the poster print the paper's number"


# ---- after the first review -----------------------------------------------------------------------------------------

def test_a_series_outside_the_range_of_one_of_two_untitled_panels_is_said_so_there_only() -> None:
    record = {"axes": [{"series": [{"label": "A", "shows": "outside the axis"}]}, {"series": [{"label": "A", "shows": "yes"}]}]}
    caption = _figure_caption_text("a.png", record, n_seeds=None)
    assert "A lies outside the plotted range in panel 1." in caption
    assert "not visible" not in caption


def test_a_series_outside_the_range_in_every_panel_is_not_listed_as_drawn() -> None:
    record = {"axes": [{"title": "Rate", "series": [{"label": "A", "shows": "yes"}, {"label": "B", "shows": "outside the axis"}]}]}
    caption = _figure_caption_text("a.png", record, n_seeds=None)
    assert "It draws" not in caption and "B is not visible: it lies outside the plotted range." in caption


def test_one_drawing_saved_in_two_formats_is_one_figure_shown_as_its_png() -> None:
    state = {"design": {"figures_planned": ["fit.pdf"]}, "figures": ["fit.png", "fit.pdf", "other.png"]}
    assert _figure_numbers(state) == {"fit.png": 1, "other.png": 2}  # type: ignore[arg-type]
    out, placed, _ = _place_figures("## Results\n\nFigure 1 shows the fit.\n", state)  # type: ignore[arg-type]
    assert placed == ["fit.png", "other.png"] and "fit.pdf" not in out
    assert "the same drawing as Figure 1 (figures/fit.png)" in _figure_list_for_prompt(state)  # type: ignore[arg-type]


def test_a_caption_holds_no_square_bracket() -> None:
    record = {"axes": [{"ylabel": "r = 0.99 [0.98, 1.00]", "series": []}, {"ylabel": "rate in [2%, 30%)", "series": []}]}
    caption = _figure_caption_text("a.png", record, n_seeds=None)
    assert "[" not in caption and "]" not in caption and "(0.98, 1.00)" in caption


def test_a_figure_named_only_in_the_source_lists_goes_before_them() -> None:
    draft = "## Results\n\nText.\n\n## References\n\n1. A. Author, Fig. 1 of the original.\n"
    out, _, _ = _place_figures(draft, {"figures": ["a.png"]})  # type: ignore[arg-type]
    lines = out.split("\n")
    assert _embed_line(out, "a.png") < lines.index("## References")


def test_a_paper_without_a_final_line_break_is_placed_the_same_way_twice() -> None:
    once, _, _ = _place_figures("## Results\n\nFigure 1 shows it.", {"figures": ["a.png"]})  # type: ignore[arg-type]
    assert _place_figures(once, {"figures": ["a.png"]})[0] == once  # type: ignore[arg-type]


def test_a_drafts_dot_slash_image_is_taken_out_too() -> None:
    out, _, written = _place_figures("## R\n\n![mine](./figures/a.png)\n\nFigure 1.\n", {"figures": ["a.png"]})  # type: ignore[arg-type]
    assert written == 1 and out.count("figures/a.png") == 1 and "mine" not in out


def test_fis_figures_are_not_units_a_checker_can_name() -> None:
    marked, table = paper_scope.mark("## Results\nThe rate fell.\n\n![**Figure 1.** It draws A.](figures/a.png)\n")
    passages = [p.passage for p in table.values() if p.passage]
    assert len(passages) == 1 and "The rate fell" in passages[0], passages
    assert "<<" not in marked.split("![", 1)[1]


def test_an_untitled_panel_is_named_by_its_place_in_the_saved_figure_when_an_empty_panel_is_left_out() -> None:
    record = {"axes": [{"series": [{"label": "B", "shows": "no points"}]}, {"series": [{"label": "A", "shows": "outside the axis"}]}, {"series": [{"label": "A", "shows": "yes"}]}]}
    caption = _figure_caption_text("a.png", record, n_seeds=None)
    assert "A lies outside the plotted range in panel 2." in caption, caption


def _row(*panels: tuple[str, list[float], float], shows: str = "flat") -> dict:
    return {"axes": [{"xlabel": "Dose", "ylabel": y, "ylim": lim, "place": [0.3 * k, bottom, 0.25, 0.3],
                      "grid": [1, len(panels), 0, 1, k, k + 1], "series": [{"label": "A", "shows": shows if k else "yes"}] * 2}
                     for k, (y, lim, bottom) in enumerate(panels)]}


def test_panels_that_share_a_y_axis_are_described_once_by_its_label_and_named_by_their_place() -> None:
    caption = _figure_caption_text("a.png", _row(("Rate", [0, 1], 0.1), ("", [0, 1], 0.1), ("", [0, 1], 0.1)), n_seeds=None)
    assert caption == "Rate against Dose (3 panels).", caption
    # two panels beside it that say different things: neither label is taken for the third
    unsure = _figure_caption_text("a.png", _row(("Rate", [0, 1], 0.1), ("Share", [0, 1], 0.1), ("", [0, 1], 0.1)), n_seeds=None)
    assert unsure == "Rate against Dose (left); Share against Dose (centre); Dose (right).", unsure


def test_the_caption_names_a_panel_as_its_layout_sentence_does() -> None:
    """The cell of the subplot grid is not the panel's place: a colour bar takes a share of its panel, so two panels were
    both "the left panel", and a panel after a blank one was counted with it."""
    from core.figure_facts import layout_sentence, panel_places
    def panel(k: int, shows: str, **more: object) -> dict:
        return {"title": f"T{k}", "place": [0.2 * k, 0.1, 0.15, 0.8], "grid": [3, 2, 0, 3, 0, 1],
                "series": [{"label": "A", "shows": shows}], **more}
    bars = {"axes": [panel(0, "outside the axis"), panel(1, "outside the axis"), panel(2, "yes"),
                     {"colorbar": True, "place": [0.16, 0.1, 0.01, 0.8], "grid": [3, 2, 1, 2, 1, 2], "series": []}]}
    assert "A lies outside the plotted range in the left panel and the centre panel." in _figure_caption_text("a.png", bars, n_seeds=None)
    after_blank = {"axes": [panel(0, "yes"), panel(1, "no points"), panel(2, "outside the axis"), panel(3, "outside the axis")]}
    caption = _figure_caption_text("a.png", after_blank, n_seeds=None, facts={"a:layout": layout_sentence(after_blank)})
    assert "A lies outside the plotted range in the centre panel and the right panel." in caption and '"T3", right' in caption, caption
    assert 'right: "T3"' in layout_sentence(after_blank)
    four = {"axes": [panel(k, "outside the axis" if k else "yes") for k in range(4)]}
    assert "in panel 2, panel 3 and panel 4." in _figure_caption_text("a.png", four, n_seeds=None)
    assert panel_places({"axes": [{"series": []}]}) == {} == panel_places(None)


@pytest.mark.parametrize("other", [("", [0, 5], 0.1), ("", [0, 1], 0.6)])
def test_an_unlabelled_panel_on_its_own_scale_or_in_another_row_gets_no_label_of_another(other: tuple) -> None:
    caption = _figure_caption_text("a.png", _row(("Rate", [0, 1], 0.1), other), n_seeds=None)
    assert re.fullmatch(r"Rate against Dose( \(\w+\))?; Dose( \(\w+\))?\.", caption), caption


# ---- a caption never copies the script's own title -----------------------------------------------------------------

def test_a_caption_does_not_copy_a_title_that_names_a_line_the_figure_does_not_draw() -> None:
    record = {"axes": [{"title": "Drift (dashed: the model)", "ylabel": "Drift", "xlabel": "noise",
                        "series": [{"label": "n = 6", "shows": "yes"}]}]}
    facts = {"s:lines": "solid lines and markers are drawn; no dashed or dotted line is drawn"}
    caption = _figure_caption_text("s.png", record, n_seeds=None, facts=facts)
    assert "the model" not in caption
    assert caption == "Drift against noise."


def test_a_figure_title_the_paper_copy_drops_is_not_copied_into_the_caption() -> None:
    record = {"axes": [{"ylabel": "Rate", "series": []}], "paper_dropped": ["Rate, dotted: the model"]}
    assert _figure_caption_text("r.png", record, n_seeds=None) == "Rate."


def test_the_title_over_a_figure_opens_its_caption_when_the_paper_s_copy_leaves_it_out() -> None:
    """Two figures of a delivered paper had one caption: only the titles left out said which case each drew, and another
    title held the key of its colours."""
    axes = [{"title": "", "ylabel": "Rate", "xlabel": "Hour", "series": [{"label": "a", "shows": "yes"}]}]
    record = {"axes": axes, "texts": ["Wax, 5 mm coating"], "paper_dropped": ["Wax, 5 mm coating"]}
    assert _figure_caption_text("r.png", record, n_seeds=None) == "Wax, 5 mm coating. Rate against Hour."
    assert _figure_caption_text("r.png", {**record, "paper_dropped": []}, n_seeds=None) == "Rate against Hour."  # it stands on it
    grid = {**record, "axes": [{"title": f"kiln {i}", "series": [], "xlabel": "", "ylabel": ""} for i in range(4)]}
    assert _figure_caption_text("fig_kilns.png", grid, n_seeds=None) == "Wax, 5 mm coating (4 panels)."
    dotted = {**record, "texts": ["Rate, dotted: the model"], "paper_dropped": ["Rate, dotted: the model"]}
    for absent in ("no dotted line is drawn", "no dashed or dotted line is drawn"):
        assert _figure_caption_text("r.png", dotted, n_seeds=None, facts={"s:lines": f"solid lines are drawn; {absent}"}) == "Rate against Hour."
    assert _figure_caption_text("r.png", dotted, n_seeds=None, facts={"s:lines": "solid and dotted lines are drawn"}).startswith("Rate, dotted: the model. ")


# ---- a caption states what the saved axes and legends say, never what FI guesses from which results the body read -------

_UNREAD = {"shows": ["first", "second"], "drawn": ["first"], "not_drawn": ["second"], "labels": {"first": "First error", "second": "Second error"}}


def test_a_quantity_the_body_worked_out_from_other_reads_is_not_said_missing() -> None:
    # The body drew "Second error" from the first result and an exact formula, so no read returned it under its own id.
    record = {"axes": [{"ylabel": "First error", "xlabel": "step", "series": [{"label": "RK4", "shows": "yes"}]},
                       {"ylabel": "Second error", "xlabel": "step", "series": [{"label": "exact", "shows": "yes"}]}],
              "declared": _UNREAD}
    caption = _figure_caption_text("e.png", record, n_seeds=None)
    assert "not drawn" not in caption and "no value" not in caption
    assert caption.startswith("First error against step; Second error against step.")


def test_a_caption_names_what_the_axis_says_not_the_declared_result_the_body_read() -> None:
    # The body read the estimate and plotted its spread; the y axis says so, and the declared label of the read is not used.
    record = {"axes": [{"ylabel": "Standard deviation of the estimate", "xlabel": "noise",
                        "series": [{"label": "n=5", "shows": "yes"}]}],
              "declared": {"shows": ["estimate"], "drawn": ["estimate"], "not_drawn": [], "labels": {"estimate": "Estimate"}}}
    caption = _figure_caption_text("e.png", record, n_seeds=None)
    assert caption.startswith("Standard deviation of the estimate against noise.")
    assert "Estimate against" not in caption


def test_the_label_of_an_empty_panel_is_not_named() -> None:
    record = {"axes": [{"ylabel": "Error", "xlabel": "step", "series": [{"label": "RK4", "shows": "yes"}]},
                       {"ylabel": "Energy drift", "xlabel": "step", "series": [{"label": "RK4", "shows": "no points"}]}]}
    caption = _figure_caption_text("e.png", record, n_seeds=None)
    assert "drift" not in caption and caption.startswith("Error against step.")


def test_a_declared_result_no_read_returned_is_a_line_for_run_log_not_a_caption_claim() -> None:
    from core.engine import _unread_results

    lines = _unread_results({"e.png": {"declared": _UNREAD}, "f.png": {"declared": dict(_UNREAD, not_drawn=[])}, "g.png": {}})
    assert lines == ["e.png: no read of the figure's body returned a value of Second error"]


def test_a_series_with_no_data_point_is_not_named_in_a_caption() -> None:
    record = {"axes": [{"ylabel": "Error", "xlabel": "t",
                        "series": [{"label": "A", "shows": "yes"}, {"label": "Ghost", "shows": "no points"}]}]}
    assert "Ghost" not in _figure_caption_text("e.png", record, n_seeds=None)


def test_a_colorbar_or_hidden_axes_is_not_a_panel_of_the_caption() -> None:
    from core import figure_facts

    record = {"axes": [{"ylabel": "y", "xlabel": "x", "series": [], "place": [0.1, 0.1, 0.6, 0.8]},
                       {"ylabel": "Density", "series": [], "colorbar": True, "place": [0.8, 0.1, 0.05, 0.8]}]}
    caption = _figure_caption_text("e.png", record, n_seeds=None, facts={"e:layout": figure_facts.layout_sentence(record)})
    assert "Density" not in caption and "Two panels" not in caption
    assert figure_facts.layout(record)["panels"] == 1


def test_the_layout_and_the_description_leave_out_the_same_panels() -> None:
    from core import figure_facts

    full = {"ylabel": "Error", "series": [{"label": "A", "shows": "yes"}]}
    empty = {"ylabel": "Drift", "series": [{"label": "B", "shows": "no points"}]}
    record = {"axes": [dict(full, title="one", place=[0.05, 0.1, 0.25, 0.8]), dict(full, title="two", place=[0.37, 0.1, 0.25, 0.8]),
                       dict(empty, title="Drift", place=[0.7, 0.1, 0.25, 0.8])]}
    sentence = figure_facts.layout_sentence(record)
    assert "Drift" not in sentence and "two panels" in sentence.lower()
    assert "Drift" not in _figure_caption_text("e.png", record, n_seeds=None, facts={"e:layout": sentence})


def test_an_unread_results_record_with_a_non_list_is_read_as_empty() -> None:
    from core.engine import _unread_results

    assert _unread_results({"e.png": {"declared": dict(_UNREAD, not_drawn=5)}}) == []


# ---- the writer chooses among statements FI has checked -----------------------------------------------------------------

import json  # noqa: E402

from core import figure_claims as _claims  # noqa: E402

LEGACY_LIST = ('- Figure 3: figures/spread_map.png\n- Figure 2: figures/cost_by_size.png\n'
               '- Figure 1: figures/error_vs_step.png \u2014 series: scheme A 0.001 to 0.2')


def _series(ident: str, label: str, ys=(3.0, 2.0, 1.0)) -> dict:
    return {"id": ident, "label": label, "kind": "line", "step": False, "x": [1.0, 2.0, 3.0], "y": list(ys),
            "yerr": None, "merged_with": [], "x_checked": True, "what": "error"}


def _panel(k: int = 1, *, raw: bool = False, series=None) -> dict:
    return {"panel": k, "raw": raw, "raw_reason": "fig.raw" if raw else None,
            "x": {"id": "size", "kind": "setting", "label": "size", "scale": "linear"},
            "y": {"what": "error", "label": "error", "scale": "linear"},
            "series": [] if raw else (series if series is not None else [_series("error", "scheme A")]),
            "bands": [], "refs": [], "notes": [], "texts_raw": ["slope 2.0"] if raw else []}


def _quest(tmp_path: Path, calls: dict | None, stem: str = "error_vs_step") -> dict:
    folder = tmp_path / ".fi" / "figure_records"
    folder.mkdir(parents=True)
    if calls is not None:
        (folder / f"{stem}.calls.json").write_text(json.dumps(calls), encoding="utf-8")
    return dict(STATE)  # no quest_root: the live quest state has none, the engine knows its own root


def _record(*panels: dict, fallback: bool = False) -> dict:
    return {"version": 2, "fallback": fallback, "panels": list(panels)}


def test_prompt_lists_true_claims_as_marks_for_verified_figure(tmp_path: Path) -> None:
    state = _quest(tmp_path, _record(_panel()))
    listing = _figure_list_for_prompt(state, root=tmp_path)  # type: ignore[arg-type]
    assert "{{figure:error_vs_step:drawn @ series=error, panel=1}}" in listing
    assert "scheme A is drawn" in listing, "the writer sees the sentence FI will write"
    assert "{{figure:error_vs_step:trend @ series=error, panel=1}}" in listing
    # a claim that is not true of the drawing is not offered
    assert "{{figure:error_vs_step:crossing" not in listing and "increases" not in listing
    # a figure with no call record keeps its old line
    assert "- Figure 2: figures/cost_by_size.png\n" in listing + "\n"


def test_prompt_says_raw_panel_has_none(tmp_path: Path) -> None:
    state = _quest(tmp_path, _record(_panel(1), _panel(2, raw=True)))
    listing = _figure_list_for_prompt(state, root=tmp_path)  # type: ignore[arg-type]
    assert "no statements can be made about panel 2 (custom drawing)" in listing
    assert "panel=2" not in listing


def test_prompt_says_a_fallback_figure_is_drawn_from_the_plans_description(tmp_path: Path) -> None:
    state = _quest(tmp_path, _record(_panel(), fallback=True))
    assert "drawn by FI from the plan's description" in _figure_list_for_prompt(state, root=tmp_path)  # type: ignore[arg-type]


def test_legacy_figure_prompt_is_unchanged(tmp_path: Path) -> None:
    # RF1: golden text of the list before the menu existed (no call record), with or without a quest folder.
    assert _figure_list_for_prompt(STATE) == LEGACY_LIST  # type: ignore[arg-type]
    state = _quest(tmp_path, None)
    assert _figure_list_for_prompt(state, root=tmp_path) == LEGACY_LIST  # type: ignore[arg-type]


def test_no_selected_claim_gets_one_composed_sentence_inline(tmp_path: Path) -> None:
    state = _quest(tmp_path, _record(_panel()))
    out, placed, _ = _place_figures(DRAFT, state, root=tmp_path)  # type: ignore[arg-type]
    assert "error_vs_step.png" in placed
    sentence = "{{figure:error_vs_step:drawn @ series=error, panel=1}} (Figure 1)."
    assert out.count("{{figure:error_vs_step") == 1 and sentence in out
    lines = out.split("\n")
    # at the figure's first reference: the paragraph that names it, before the figure
    assert sentence in _paragraph_above(lines, _embed_line(out, "error_vs_step.png"))
    # the figures with no call record get nothing
    assert "{{figure:cost_by_size" not in out and "{{figure:spread_map" not in out
    # placing again adds nothing
    again, _, _ = _place_figures(out, state, root=tmp_path)  # type: ignore[arg-type]
    assert again == out


def test_selected_claims_are_not_duplicated_by_minimum_sentence(tmp_path: Path) -> None:
    state = _quest(tmp_path, _record(_panel()))
    chosen = DRAFT.replace("for each scheme.", "and {{figure:error_vs_step:trend @ series=error, panel=1}}.")
    out, _, _ = _place_figures(chosen, state, root=tmp_path)  # type: ignore[arg-type]
    assert out.count("{{figure:error_vs_step") == 1 and ":drawn" not in out
    rendered = chosen.replace("{{figure:error_vs_step:trend @ series=error, panel=1}}",
                              "<!-- fi:fact-figure-trend-error_vs_step-args00 -->x<!-- /fi:fact-figure-trend-error_vs_step-args00 -->")
    out, _, _ = _place_figures(rendered, state, root=tmp_path)  # type: ignore[arg-type]
    assert "{{figure:" not in out


def test_a_raw_only_or_fallback_figure_gets_no_minimum_sentence(tmp_path: Path) -> None:
    for calls in (_record(_panel(1, raw=True)), _record(_panel(), fallback=True)):
        root = tmp_path / str(len(calls["panels"])) / str(calls["fallback"])
        state = _quest(root, calls)
        out, _, _ = _place_figures(DRAFT, state, root=root)  # type: ignore[arg-type]
        assert "{{figure:" not in out


def test_plan_of_reads_metrics_and_a_single_numeric_grid() -> None:
    plan = _claims.plan_of({"metrics": [{"id": "error"}, {"id": "cost"}], "grid": {"size": [1, 2, 4]}})
    assert plan == {"series": [{"id": "error", "label": ""}, {"id": "cost", "label": ""}],
                    "grid": [1.0, 2.0, 4.0], "grid_id": "size"}
    assert "grid" not in _claims.plan_of({"metrics": [{"id": "e"}], "grid": {"a": [1], "b": [2]}})
    assert _claims.plan_of(None) is None
    calls = _record(_panel(series=[{**_series("error", "scheme A"), "kind": "points"}]))
    gap = {"series": [], "grid": [1.0, 2.0, 3.0, 4.0], "grid_id": "size"}
    assert "has no point at size 4" in _claims.evaluate(calls, "missing_x", {"series": "error", "panel": "1"}, plan=gap)[0]
    other = {**gap, "grid_id": "step"}
    assert _claims.evaluate(calls, "missing_x", {"series": "error", "panel": "1"}, plan=other) is None


def test_pointer_rule_runs_in_write_post_processing(tmp_path: Path) -> None:
    from tests.test_paper_line_endings import _quest as quest_with_engine

    text = ("# T\n\n## Results\n\nFigure 1 shows the paired gain. Figure 1 is a placeholder.\n\n"
            "Figure 2 shows the time each size took.\n\n## Limitations\n\nFew.\n")
    eng, paper = quest_with_engine(tmp_path, text)
    state = _quest(eng.quest_root, _record(_panel()))
    state = {**state, "paper_md": str(paper), "paper_keys": True, "iteration": 1}
    eng.config.engine.max_iterations = 2
    hits = eng._paper_record_hits(paper.read_text(encoding="utf-8"), state)  # type: ignore[arg-type]
    after = paper.read_bytes().decode("utf-8")
    # Figure 1 has a call record: a sentence that points at it and is not FI's is gone; Figure 2 is legacy: untouched
    assert "paired gain" not in after and "placeholder" not in after
    assert "Figure 2 shows the time each size took." in after
    from core import paper_facts
    kept = paper_facts.kept_check(eng.quest_root)
    left_out = [d for d in kept["taken_out_values"] if str(d.get("key", "")).startswith("figure:")]
    assert {d["key"].split(":")[1] for d in left_out} == {"error_vs_step"} and {d["figure"] for d in left_out} == {"1"}
    # one item for the figure in the record QUALITY.md lists, none in the paper
    assert "some statements about this figure could not be checked" not in after
    assert _listed(eng.quest_root, "some statements about this figure could not be checked") == 1
    assert not hits or all("figure" not in h.lower() for h in hits)


def test_pointer_rule_leaves_a_paper_of_legacy_figures_alone(tmp_path: Path) -> None:
    from tests.test_paper_line_endings import _quest as quest_with_engine

    text = "# T\n\n## Results\n\nFigure 1 shows the paired gain. Figure 9 is odd.\n\n## Limitations\n\nFew.\n"
    eng, paper = quest_with_engine(tmp_path, text)
    state = {**STATE, "paper_md": str(paper), "paper_keys": True, "iteration": 1}
    eng.config.engine.max_iterations = 2
    before = paper.read_bytes()
    eng._paper_record_hits(paper.read_text(encoding="utf-8"), state)  # type: ignore[arg-type]
    assert paper.read_bytes() == before


# ---- the pointer rule and the take-out of figure statements run on every write ---------------------------------------------

FREE = "Figure 1 shows that the error falls steeply, a drop of about three orders of magnitude over the whole range."
WRITER_DRAFT = (
    "# T\n\n## Abstract\nWe compare schemes.\n\n## Results\n\n"
    f"**Accuracy.** {FREE}\n\n"
    "**Cost.** Figure 2 shows the time each size took.\n\n"
    "## Discussion\nIt is small.\n"
)
DISCLOSURE = "some statements about this figure could not be checked"


def _listed(root, said: str) -> int:
    """How many of the things the study did not do (QUALITY.md's list, from FI's records) say ``said``."""
    from core import paper_facts

    return sum(said in item.sentence for item in paper_facts.required_items(root))


def _write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drafts: list[str], calls: dict | None, *,
           iteration: int = 0, max_iterations: int = 3, state_extra: dict | None = None):
    """A write node run on a quest with a call record for Figure 1 (error_vs_step) only; ``drafts`` are the writer's
    replies in turn. Returns ``(engine, state, [state after each write])``."""
    import json as _json
    from tests.test_disclosure import _engine as make_engine

    replies = list(drafts)

    prompts: list[str] = []

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompts.append(" ".join(str(m.get("content") if isinstance(m, dict) else m) for m in messages))
        return replies.pop(0) if len(replies) > 1 else replies[0]

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    eng = make_engine(tmp_path)
    eng.prompts = prompts  # type: ignore[attr-defined]  # what the writer was sent
    eng.config.engine.max_iterations = max_iterations
    import logging

    eng.said = []  # type: ignore[attr-defined]  # what the engine put in its run log

    class _Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            eng.said.append(record.getMessage())  # type: ignore[attr-defined]

    eng._log.addHandler(_Keep())
    state = {**_quest(tmp_path, calls), "topic": "t", "title": "t", "iteration": iteration, **(state_extra or {})}
    outs = []
    for _ in drafts:
        out = asyncio.run(eng._node_write(state))  # type: ignore[arg-type]
        state = {**state, **out}
        outs.append(dict(state))
    return eng, state, outs


def _paper(state: dict) -> str:
    return Path(state["paper_md"]).read_text(encoding="utf-8")


def test_an_unkept_figure_sentence_is_gone_after_the_first_write_with_rounds_left(tmp_path, monkeypatch) -> None:
    eng, state, _ = _write(tmp_path, monkeypatch, [WRITER_DRAFT], _record(_panel()))
    paper = _paper(state)
    assert "falls steeply" not in paper and "three orders" not in paper
    assert "scheme A is drawn" in paper and "(Figure 1)." in paper, "FI's own sentence is there"
    assert "Figure 2 shows the time each size took." in paper, "a figure with no call record is left as it was"
    assert DISCLOSURE not in paper and _listed(tmp_path, DISCLOSURE) == 1, "QUALITY.md's list says so, the paper does not"
    # one line per figure: the count and the first 80 characters of each removed sentence
    lines = [ln for ln in eng.said if "statements about Figure 1" in ln]
    assert len(lines) == 1 and "left out (1)" in lines[0]
    assert '"' + FREE[:80] + '"' in lines[0], "the first 80 characters of the sentence, as it read (a bold heading before it is not part of it)"
    assert FREE[:81] not in lines[0]


def test_the_disclosure_survives_the_review_that_follows_and_a_clean_rewrite_clears_it(tmp_path, monkeypatch) -> None:
    from core import paper_facts

    eng, state, _ = _write(tmp_path, monkeypatch, [WRITER_DRAFT], _record(_panel()), max_iterations=3)
    eng._paper_record_hits(_paper(state), state)  # type: ignore[arg-type]  # the review's record check, rounds left
    assert _listed(tmp_path, DISCLOSURE) == 1 and DISCLOSURE not in _paper(state)
    assert any(str(d.get("key")).startswith("figure:") for d in paper_facts.kept_check(tmp_path)["taken_out_values"])
    # the paper written again with nothing to take out says nothing older
    clean = WRITER_DRAFT.replace(FREE, "The error is compared across the schemes.")

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        return clean

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    asyncio.run(eng._node_write({**state, "iteration": 1}))  # type: ignore[arg-type]
    assert _listed(tmp_path, DISCLOSURE) == 0
    assert not any(str(d.get("key")).startswith("figure:")
                   for d in (paper_facts.kept_check(tmp_path).get("taken_out_values") or []))


def test_a_rewrite_after_a_first_write_is_taken_out_too(tmp_path, monkeypatch) -> None:
    again = WRITER_DRAFT.replace("**Cost.**", "**Cost.** Figure 1 also shows a clear bend.")
    eng, state, outs = _write(tmp_path, monkeypatch, [WRITER_DRAFT, again], _record(_panel()), max_iterations=5)
    assert "bend" not in _paper(outs[1]) and _listed(tmp_path, DISCLOSURE) == 1
    # the last round, or not, paper_keys or not: the record check finds nothing left to take out
    assert eng._paper_record_hits(_paper(outs[1]), outs[1]) is not None  # type: ignore[arg-type]
    assert "bend" not in _paper(outs[1])


def test_fis_sentence_stays_when_the_writer_puts_other_words_in_it(tmp_path, monkeypatch) -> None:
    mixed = WRITER_DRAFT.replace(
        FREE, "Beyond doubt, {{figure:error_vs_step:trend @ series=error, panel=1}} and so the scheme wins (Figure 1).")
    _eng, state, _ = _write(tmp_path, monkeypatch, [mixed], _record(_panel()))
    paper = _paper(state)
    assert "scheme wins" not in paper and "Beyond doubt" not in paper
    assert "(Figure 1)." in paper and "scheme A" in paper, "FI's sentence is kept, with its pointer"


def test_a_figure_with_no_call_record_keeps_its_free_sentence_through_every_write(tmp_path, monkeypatch) -> None:
    legacy = "# T\n\n## Results\n\nFigure 1 shows the paired gain. Figure 2 and Figure 9 differ.\n\n## Discussion\nOk.\n"
    _eng, state, _ = _write(tmp_path, monkeypatch, [legacy], None)
    paper = _paper(state)
    assert "Figure 1 shows the paired gain. Figure 2 and Figure 9 differ." in paper and DISCLOSURE not in paper


def test_a_sentence_naming_only_legacy_figures_stays_when_another_figure_has_a_record(tmp_path, monkeypatch) -> None:
    draft = ("# T\n\n## Results\n\nThe error is compared. Figure 2 shows the time each size took, "
             "and Figure 9 is odd.\n\n## Discussion\nOk.\n")
    _eng, state, _ = _write(tmp_path, monkeypatch, [draft], _record(_panel()))
    assert "Figure 2 shows the time each size took, and Figure 9 is odd." in _paper(state)
    assert DISCLOSURE not in _paper(state)


def test_a_sentence_naming_a_legacy_and_a_checked_figure_is_a_left_out_statement_of_the_checked_one(tmp_path, monkeypatch) -> None:
    draft = ("# T\n\n## Results\n\n**Accuracy.** Figure 2 and Figure 1 show the error falls.\n\n"
             "**Cost.** Figure 2 shows the time each size took.\n\n## Discussion\nOk.\n")
    eng, state, _ = _write(tmp_path, monkeypatch, [draft], _record(_panel()))
    paper = _paper(state)
    assert "the error falls" not in paper and "Figure 2 shows the time each size took." in paper
    assert _listed(tmp_path, DISCLOSURE) == 1
    assert any("statements about Figure 1 (error_vs_step)" in m for m in eng.said)  # type: ignore[attr-defined]


def test_a_sentence_with_fis_statement_and_unsupported_words_keeps_only_fis_statement(tmp_path, monkeypatch) -> None:
    draft = WRITER_DRAFT.replace(
        FREE, "{{figure:error_vs_step:trend @ series=error, panel=1}} and this proves the method is best.")
    _eng, state, _ = _write(tmp_path, monkeypatch, [draft], _record(_panel()))
    paper = _paper(state)
    assert "proves the method" not in paper and "scheme A decreases over the drawn points" in paper
    assert _listed(tmp_path, DISCLOSURE) == 1


def test_a_result_key_removed_with_a_figure_sentence_at_write_is_kept_for_the_quality_report(tmp_path) -> None:
    from core import paper_facts

    gone = ("<!-- fi:v {{v:gain @ size=1}} -->not recorded<!-- /fi:v -->")
    fig = "<!-- fi:fact-figure-trend-s-args00 -->not recorded<!-- /fi:fact-figure-trend-s-args00 -->"
    text, taken = paper_facts.take_out_unfilled(f"Intro. The gain was {gone} and {fig}.\n", figures_only=True)
    assert "not recorded" not in text, "the sentence went"
    keys = [t["key"] for t in taken]
    assert any(k.startswith("figure:") for k in keys) and "gain @ size=1" in keys
    paper_facts.keep_figure_left_out(tmp_path, taken)
    kept = paper_facts.kept_check(tmp_path)["taken_out_values"]
    assert [d for d in kept if d.get("at_write")], "the number removed with the sentence is on record"
    paper_facts.keep_check(tmp_path, [], "p")  # the review's own record check does not erase it
    assert [d for d in paper_facts.kept_check(tmp_path)["taken_out_values"] if d.get("at_write")]
    paper_facts.keep_figure_left_out(tmp_path, [])  # the next write replaces it
    assert not paper_facts.kept_check(tmp_path).get("taken_out_values")


# ---- the quest root is the engine's own fact: a state that holds none still takes the paper path -------------------------------

def test_the_write_node_takes_the_figure_path_from_a_state_that_holds_no_quest_root(tmp_path, monkeypatch) -> None:
    eng, state, _ = _write(tmp_path, monkeypatch, [WRITER_DRAFT], _record(_panel()))
    assert "quest_root" not in state, "the node is called with a state that holds none"
    sent = " ".join(eng.prompts)  # type: ignore[attr-defined]
    assert "Marks FI has checked about this figure" in sent and "{{figure:error_vs_step:drawn" in sent, "the writer's menu"
    paper = _paper(state)
    assert "falls steeply" not in paper and "three orders" not in paper, "the pointer rule removed the free sentence"
    assert "scheme A is drawn" in paper, "FI's own sentence for the checked figure"
    expected = _figure_caption_text("error_vs_step.png", RECORDS["error_vs_step.png"], n_seeds=None, calls=_record(_panel()))
    legacy = _figure_caption_text("error_vs_step.png", RECORDS["error_vs_step.png"], n_seeds=None)
    assert expected != legacy and f"**Figure 1.** {expected}](figures/error_vs_step.png)" in paper, "the caption is from the call record"


def test_the_helpers_of_the_paper_path_need_no_key_in_the_state_when_given_the_root(tmp_path) -> None:
    from core.engine import _figures_drawn, _take_out_unpointed

    state = _quest(tmp_path, _record(_panel()))
    assert _figures_drawn(state) == {}, "a state that holds no root and is given none is the older path (slides and poster set it)"
    assert _figures_drawn(state, root=tmp_path) == {1: {"error"}}
    text = "Figure 1 shows that the error falls steeply and saturates.\n"
    assert _take_out_unpointed(text, state, root=tmp_path)[0] != text and _take_out_unpointed(text, state)[0] == text


# ---- I2: the pointer rule reads what FI checked, not series ids or labels --------------------------------------------------------

def _drawn_with(tmp_path: Path, series: list[dict]) -> dict:
    from core.engine import _figures_drawn

    panel = {**_panel(), "series": series}
    return _figures_drawn(_quest(tmp_path, _record(panel)), root=tmp_path)


def test_a_series_named_for_a_result_but_not_checked_as_it_does_not_license_the_sentence(tmp_path) -> None:
    named = {**_series("gain", "gain"), "what": "other"}
    assert _drawn_with(tmp_path, [named]) == {1: set()}
    assert _drawn_with(tmp_path / "b", [{**_series("gain", "gain"), "what": "gain"}]) == {1: {"gain"}}


def test_two_results_on_one_axis_each_license_a_sentence_about_it(tmp_path) -> None:
    from core.engine import _take_out_unpointed

    panel = {**_panel(), "y": {"what": "gain / loss", "label": "value", "scale": "linear"},
             "series": [{**_series("a", "a"), "what": "gain"}, {**_series("b", "b"), "what": "loss"}]}
    state = _quest(tmp_path, _record(panel))
    text = "The gain reached <!-- fi:v {{v:gain @ n=10}} -->1.1<!-- /fi:v --> (Figure 1).\n"
    out, taken = _take_out_unpointed(text, state, root=tmp_path)
    assert out == text and taken == [], "a true sentence about the first result is kept"
    assert _drawn_with(tmp_path / "c", panel["series"]) == {1: {"gain", "loss"}}


# ---- M7: the figure pass never fails the write node ----------------------------------------------------------------------------

def test_a_failing_pointer_rule_keeps_the_paper_and_says_so_once(tmp_path, monkeypatch) -> None:
    def broken(*a, **k):
        raise RuntimeError("planted")

    monkeypatch.setattr("core.figure_claims.apply_pointer_rule", broken)
    eng, state, _ = _write(tmp_path, monkeypatch, [WRITER_DRAFT], _record(_panel()), max_iterations=1)
    assert "falls steeply" in _paper(state), "the paper stays as it was written"
    assert any("sentences about the figures stopped" in m and "planted" in m for m in eng.said)  # type: ignore[attr-defined]
    problems = [p for p in eng._cannot_repair_problems() if p.get("check") == "figure_pass_fault"]
    assert len(problems) == 1 and problems[0]["text"].startswith("FI could not check the sentences about the figures")
    assert eng._cannot_repair_stop() is None


# ---- fix round 1 --------------------------------------------------------------------------------------------------------------

FIGURE_PASS_SAID = "FI could not check the sentences about the figures"


def _break_rule(monkeypatch) -> None:
    def broken(*a, **k):
        raise RuntimeError("planted")

    monkeypatch.setattr("core.figure_claims.apply_pointer_rule", broken)


def test_a_first_round_paper_whose_figure_pass_raised_is_listed_in_quality_not_in_the_paper(tmp_path, monkeypatch) -> None:
    _break_rule(monkeypatch)
    _eng, state, _ = _write(tmp_path, monkeypatch, [WRITER_DRAFT], _record(_panel()), max_iterations=3)
    assert _listed(tmp_path, FIGURE_PASS_SAID) == 1, "no model call and no later round needed"
    assert FIGURE_PASS_SAID not in _paper(state)


def test_a_later_clean_write_clears_the_figure_pass_fault(tmp_path, monkeypatch) -> None:
    from core import paper_facts

    _break_rule(monkeypatch)
    eng, state, _ = _write(tmp_path, monkeypatch, [WRITER_DRAFT], _record(_panel()), max_iterations=3)
    assert _listed(tmp_path, FIGURE_PASS_SAID) == 1 and (tmp_path / paper_facts.FIGURE_PASS_RECORD).is_file()
    monkeypatch.undo()  # the rule works again (the fake model is put back below)

    async def same(self, messages, **kw):  # noqa: ANN001
        return WRITER_DRAFT

    monkeypatch.setattr("core.engine.LLMClient.chat", same)
    asyncio.run(eng._node_write({**state, "iteration": 1}))  # type: ignore[arg-type]
    assert _listed(tmp_path, FIGURE_PASS_SAID) == 0
    assert not (tmp_path / paper_facts.FIGURE_PASS_RECORD).exists()
    assert not [p for p in eng._cannot_repair_problems() if p.get("check") == "figure_pass_fault"]


def test_a_node_wrapped_by_audited_sees_the_quest_root_without_the_caller_setting_it(tmp_path) -> None:
    from tests.test_disclosure import _engine as make_engine

    eng = make_engine(tmp_path)
    seen: dict = {}

    async def node(state):  # noqa: ANN001
        seen.update(state)
        return {}

    asyncio.run(eng._audited("probe", node)({"topic": "t"}))  # type: ignore[arg-type]
    assert seen.get("quest_root") == str(eng.quest_root)


def test_the_run_checks_note_says_the_figure_sentences_were_not_checked(tmp_path) -> None:
    from tests.test_disclosure import _engine as make_engine
    from core import stop_power

    eng = make_engine(tmp_path)
    eng._record_cannot_repair("FI could not check the sentences about the figures; the paper keeps them as written",
                              ["x"], source=stop_power.READ, check="figure_pass_fault")
    note = eng._run_checks_note()
    assert "not checked by FI" in note and "repairs did not remove it" not in note


def test_the_writer_is_told_which_results_a_figure_draws_from_the_same_set_the_rule_uses(tmp_path) -> None:
    from core.engine import _figures_drawn

    panel = {**_panel(), "y": {"what": "gain / loss", "label": "value", "scale": "linear"},
             "series": [{**_series("a", "a"), "what": "gain"}, {**_series("b", "b"), "what": "loss"},
                        {**_series("gain", "gain"), "what": "other"}]}
    state = _quest(tmp_path, _record(panel))
    drawn = _figures_drawn(state, root=tmp_path)[1]
    assert drawn == {"gain", "loss"}
    listing = _figure_list_for_prompt(state, root=tmp_path)  # type: ignore[arg-type]
    line = next(ln for ln in listing.splitlines() if "Results this figure draws" in ln)
    assert line.strip() == "Results this figure draws: " + ", ".join(sorted(drawn)) + "."
    plain = _quest(tmp_path / "p", _record({**_panel(), "series": [{**_series("g", "g"), "what": "other"}]}))
    assert "Results this figure draws" not in _figure_list_for_prompt(plain, root=tmp_path / "p")  # type: ignore[arg-type]


# ---- a figure is cited for the values it draws: the setting a value is pinned to must be one the record holds ---------------------

def _held_panel(held: float) -> dict:
    return {**_panel(), "hold": {"load": held}, "hold_label": {"load": "load"}}


def test_a_value_at_a_setting_the_panel_does_not_hold_is_not_licensed_by_the_figure(tmp_path) -> None:
    from core.engine import _take_out_unpointed

    state = _quest(tmp_path, _record(_held_panel(0.0)))
    text = ("The error at load 0.5 was <!-- fi:v {{v:error @ size=1, load=0.5}} -->1.1<!-- /fi:v --> (Figure 1).\n")
    out, taken = _take_out_unpointed(text, state, root=tmp_path)
    assert out != text and taken and taken[0]["key"] == "figure:error_vs_step:claim", "the figure holds load 0 only"


def test_a_value_at_the_held_setting_and_a_drawn_x_is_still_licensed(tmp_path) -> None:
    from core.engine import _take_out_unpointed

    state = _quest(tmp_path, _record(_held_panel(0.0)))
    text = ("The error at load 0 was <!-- fi:v {{v:error @ size=2, load=0}} -->1.1<!-- /fi:v --> (Figure 1).\n")
    assert _take_out_unpointed(text, state, root=tmp_path) == (text, [])


def test_an_x_value_the_curve_does_not_draw_is_not_licensed(tmp_path) -> None:
    from core.engine import _take_out_unpointed

    state = _quest(tmp_path, _record(_held_panel(0.0)))  # drawn at size 1, 2, 3
    text = ("The error at size 50 was <!-- fi:v {{v:error @ size=50, load=0}} -->1.1<!-- /fi:v --> (Figure 1).\n")
    assert _take_out_unpointed(text, state, root=tmp_path)[0] != text


def test_a_curve_level_is_a_place_too(tmp_path) -> None:
    from core.engine import _take_out_unpointed

    level = {"setting": "load", "value": 0.2, "text": "0.2", "result": "error"}
    panel = {**_panel(), "series": [{**_series("error@load:0.2", "load = 0.2"), "level": level}]}
    state = _quest(tmp_path, _record(panel))
    ok = "It was <!-- fi:v {{v:error @ size=1, load=0.2}} -->1.1<!-- /fi:v --> (Figure 1).\n"
    bad = "It was <!-- fi:v {{v:error @ size=1, load=0.9}} -->1.1<!-- /fi:v --> (Figure 1).\n"
    assert _take_out_unpointed(ok, state, root=tmp_path) == (ok, [])
    assert _take_out_unpointed(bad, state, root=tmp_path)[0] != bad


def test_drawn_places_reads_hold_level_and_x_from_the_record_only() -> None:
    from core.figure_claims import drawn_at, drawn_places

    places = drawn_places(_record(_held_panel(0.0), _panel(2, raw=True)))
    assert list(places) == ["error"] and len(places["error"]) == 1, "a raw panel has no place"
    assert drawn_at(places["error"], {"load": 0.0, "size": 3.0}) and not drawn_at(places["error"], {"load": 1.0})
    assert drawn_at(places["error"], {"other_setting": 7}), "a setting the record does not speak of is not judged"


def test_a_categorical_x_keeps_its_text_values_and_ignores_case(tmp_path) -> None:
    from core.engine import _take_out_unpointed

    panel = {**_panel(), "x": {"id": "method", "kind": "setting", "label": "method", "scale": "linear"},
             "series": [{**_series("error", "e"), "x": ["alpha", "beta"]}]}
    state = _quest(tmp_path, _record(panel))
    ok = "It was <!-- fi:v {{v:error @ method=Beta}} -->1.1<!-- /fi:v --> (Figure 1).\n"
    bad = "It was <!-- fi:v {{v:error @ method=gamma}} -->1.1<!-- /fi:v --> (Figure 1).\n"
    assert _take_out_unpointed(ok, state, root=tmp_path) == (ok, [])
    assert _take_out_unpointed(bad, state, root=tmp_path)[0] != bad


def test_an_axis_with_no_readable_x_is_not_judged_and_a_rounded_setting_matches(tmp_path) -> None:
    from core.figure_claims import drawn_at

    assert drawn_at([{"fixed": {}, "x": ("size", [])}], {"size": 7})
    assert drawn_at([{"fixed": {"load": 0.3333333}, "x": ("", [])}], {"load": 0.33333333})
    assert not drawn_at([{"fixed": {"load": 0.3}, "x": ("", [])}], {"load": 0.31})


# ---- which design a free figure shows: said only from FI's own record of what the figure drew ---------------------------

def _widget_search(root: Path, at: str = "start") -> Path:
    """A widget-yield search study's records: four settings stamped ``at`` (``design_from``), the search's record, and a
    pass at the best design that did not run. Neutral made-up records."""
    import json

    from core import optimise_search as osearch

    (root / "results").mkdir(parents=True)
    (root / "results" / "best_design.json").write_text("{}", encoding="utf-8")
    (root / "raw").mkdir()
    cells = []
    for n in range(1, 5):
        entry = {"at": at, **({"why": "no time was left"} if at == "start" else {"alternative": {}}), "results": ["yield"]}
        cells.append({"cell": {"batch": n, "alpha": 0.0, "beta": 0.0}, "key": f"batch={n}", "planned": 1, "ok": 1,
                      "failed": 0, "metrics": {"yield": {"values": [0.5 * n]}}, osearch.DESIGN_FROM: entry})
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (root / ".fi" / "optimisation").mkdir(parents=True)
    (root / osearch.AT_BEST_RECORD).write_text(json.dumps({"done": False, "why": "no time was left"}), encoding="utf-8")
    return root


#: A free figure (no record of its drawing calls) of two bar panels titled by the script, with no axis label.
BARS = "fig9_widget_bars.png"
BARS_RECORD = {"axes": [{"title": "best found", "series": [{"label": "alpha", "shows": "yes"}]},
                        {"title": "starting", "series": [{"label": "alpha", "shows": "yes"}]}]}
BARS_FACTS = {"fig9_widget_bars:layout": 'two panels side by side in one row (left: "best found"; right: "starting")'}
#: A free figure with axis labels: its first sentence is unchanged.
CURVE = "widget_yield_vs_batch.png"
CURVE_RECORD = {"axes": [{"xlabel": "Batch", "ylabel": "Widget yield",
                          "series": [{"label": "line A", "shows": "yes"}]}]}


def _placed(root: Path, names: list[str], records: dict, facts: dict | None = None) -> str:
    state = {"design": {"figures_planned": names}, "figures": names, "figure_records": records,
             "quest_root": str(root)}
    text = "# T\n\n## Results\n\n" + "\n\n".join(f"Figure {k} shows it." for k in range(1, len(names) + 1)) + "\n"
    return _place_figures(text, state, facts=facts)[0]  # type: ignore[arg-type]


def _caption(paper: str, name: str) -> str:
    line = next(x for x in paper.split("\n") if f"](figures/{name})" in x)
    return line.split(".** ", 1)[1].rsplit("](figures/", 1)[0]


def test_a_free_figure_gets_no_sentence_of_which_design_its_own_rows_are_at(tmp_path: Path) -> None:
    """FI's record does not say which rows the study's own script drew on a figure, so nothing is said of them: not their
    design, and not the count of the study's settings at the starting design either, which would be a sentence about rows the
    figure may not draw."""
    root = _widget_search(tmp_path)
    caption = _caption(_placed(root, [BARS], {BARS: BARS_RECORD}, BARS_FACTS), BARS)
    assert "design" not in caption and "In this study" not in caption, caption
    assert not caption.startswith("fig9 widget bars"), caption
    assert caption.startswith('"best found"'), caption
    assert "side by side" not in caption, "how the panels stand is seen on the figure"


def test_a_figure_that_draws_a_setting_at_the_start_gets_one_study_count_sentence_with_where_the_list_is(tmp_path: Path) -> None:
    from core import optimise_search as osearch

    root = _widget_search(tmp_path)
    name = "fig8_widget_peak.png"
    _extreme_figure_records(root, name, ["peak_yield (at least)"], {f"batch={n}": _group({"batch": n}, START) for n in (1, 2)})
    record = {name: {"axes": [{"xlabel": "Batch", "ylabel": "Peak yield", "series": [{"label": "peak_yield (at least)", "shows": "yes"}]}]}}
    caption = _caption(_placed(root, [name], record), name)
    assert caption.count("In this study") == 1, caption
    assert caption.endswith("In this study, every setting's results are at the starting design (the baseline), as "
                            f"{osearch.LIST_IN_FILE} says."), "the pass did not run: the note names none, and may give no why"
    import json

    (root / osearch.AT_BEST_RECORD).write_text(json.dumps({"done": True, "runs": 1, "rows": []}), encoding="utf-8")
    caption = _caption(_placed(root, [name], record), name)
    assert caption.endswith("In this study, every setting's results are at the starting design (the baseline); each "
                            f"is named in {osearch.LIST_IN_FILE}."), "the pass ran: its note names each one"


def test_a_figure_that_draws_no_setting_at_the_start_gets_no_study_count_sentence(tmp_path: Path) -> None:
    """The study has settings at the starting design, but the lines FI drew on this figure are all at the best design (a
    figure of one value of a setting, or of a separate sub-study, draws none of them): the caption says nothing of the count.
    A figure with a line of the study's own script and none of FI's helper says nothing of it either."""
    root = _widget_search(tmp_path)
    name = "fig8_widget_peak.png"
    _extreme_figure_records(root, name, ["peak_yield (at least)"], {f"batch={n}": _group({"batch": n}, BEST) for n in (1, 2)})
    record = {name: {"axes": [{"xlabel": "Batch", "ylabel": "Peak yield", "series": [{"label": "peak_yield (at least)", "shows": "yes"}]}]}}
    caption = _caption(_placed(root, [name], record), name)
    assert "In this study" not in caption and "starting design" not in caption, caption
    assert "best design found" in caption, "what FI's record says of its own line stays"


def test_a_free_figure_of_a_study_at_the_best_design_says_nothing_of_a_design(tmp_path: Path) -> None:
    """Known negative: every row at the best design found, and a figure with axis labels: what it plots, no more."""
    root = _widget_search(tmp_path, at="best")
    caption = _caption(_placed(root, [CURVE], {CURVE: CURVE_RECORD}), CURVE)
    assert caption == "Widget yield against Batch.", caption


def _extreme_figure_records(root: Path, name: str, labels: list[str], groups: dict) -> None:
    """A free figure's records: one line per label tagged ``fi_extreme:peak_yield`` plus an untagged "mean yield" line,
    and FI's file of the extremes with ``groups`` for ``peak_yield``."""
    import json

    from core import figure_facts

    record = {"axes": [{"xlabel": "Batch", "ylabel": "Peak yield", "series": [
        *({"label": label, "shows": "yes"} for label in labels), {"label": "mean yield", "shows": "yes"}]}]}
    lines = {"axes": [{"lines": [*({"label": label, "kind": "data", "gid": "fi_extreme:peak_yield"} for label in labels),
                                 {"label": "mean yield", "kind": "data"}]}]}
    folder = root / figure_facts.RECORDS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{Path(name).stem}.json").write_text(json.dumps(record), encoding="utf-8")
    (folder / f"{Path(name).stem}.seed0.json").write_text(json.dumps(lines), encoding="utf-8")
    (root / "raw" / "extremes.json").write_text(json.dumps({"metrics": {"peak_yield": {"kind": "largest",
                                                                                       "groups": groups}}}),
                                                encoding="utf-8")


START = {"at": "start", "why": "no time was left", "results": ["peak_yield"]}
BEST = {"at": "best", "alternative": {}, "results": ["peak_yield"]}


def _group(where: dict, design_from: dict) -> dict:
    return {"where": where, "how": "at_least", "value": 1.0, "winner": {"value": 1.0, "design_from": design_from}}


def test_a_line_fi_drew_of_a_declared_extreme_says_which_design_its_rows_are_at(tmp_path: Path) -> None:
    """A free figure whose record holds one line FI's helper drew (tagged ``fi_extreme:<id>``, labelled as the helper
    labels it): that line gets FI's words of which design its values come from, from FI's own file of the extremes; the
    untagged line gets none."""
    root = _widget_search(tmp_path)
    name = "fig8_widget_peak.png"
    _extreme_figure_records(root, name, ["peak_yield (at least)"],
                            {f"batch={n}": _group({"batch": n}, START) for n in (1, 2)})
    caption = _caption(_placed(root, [name], {name: {"axes": [{"xlabel": "Batch", "ylabel": "Peak yield", "series": [
        {"label": "peak_yield (at least)", "shows": "yes"}, {"label": "mean yield", "shows": "yes"}]}]}}), name)
    assert '"peak_yield (at least)" is at the starting design (no time was left).' in caption, caption
    assert "mean yield is" not in caption and "Each setting is at the starting design" not in caption, caption


def test_each_line_fi_drew_of_one_extreme_says_its_own_design(tmp_path: Path) -> None:
    """Two lines of one declared extreme, one per value of the other setting: each is worded from its own groups (matched
    by the helper's own label), not from a count over both; a group the line does not draw (no batch) is not counted."""
    from core import results_by_setting

    root = _widget_search(tmp_path)
    groups = {f"{line},{n}": _group({"batch": n, "line": line}, BEST if line == "a" else START)
              for line in ("a", "b") for n in (1, 2)}
    groups["undrawn"] = _group({"line": "a"}, START)
    _extreme_figure_records(root, "fig8_widget_peak.png",
                            ["peak_yield (line=a) (at least)", "peak_yield (line=b) (at least)"], groups)
    said = results_by_setting.extreme_line_design(root, "fig8_widget_peak")
    assert said == ('"peak_yield (line=a) (at least)" is at the best design found. "peak_yield (line=b) (at least)" is '
                    "at the starting design (no time was left)."), said
    # FI's own figure of the extreme labels each line by the other settings alone: matched the same way
    _extreme_figure_records(root, "extreme_peak_yield.png", ["line=a (at least)", "line=b (at least)"], groups)
    said = results_by_setting.extreme_line_design(root, "extreme_peak_yield")
    assert said.startswith('"line=a (at least)" is at the best design found.'), said


def test_lines_of_an_extreme_the_script_labelled_itself_are_worded_together(tmp_path: Path) -> None:
    """Known limit: a label the script gave the helper matches none of FI's groups, so the words of every group of the id
    are said once, for those lines together, never as if each line's."""
    from core import results_by_setting

    root = _widget_search(tmp_path)
    groups = {f"{line},{n}": _group({"batch": n, "line": line}, BEST if line == "a" else START)
              for line in ("a", "b") for n in (1, 2)}
    _extreme_figure_records(root, "fig8_widget_peak.png", ["first line", "second line"], groups)
    said = results_by_setting.extreme_line_design(root, "fig8_widget_peak")
    assert said == ('Together, "first line" and "second line": best design found at 2 settings, starting design at '
                    "2."), said


# ---- a caption reads as a published one --------------------------------------------------------------------------------

def _two_and_three(titles: list[str], ylabel: str = "Yield") -> dict:
    n = len(titles)
    return {"axes": [{"title": t, "ylabel": ylabel, "xlabel": "Dose $d$", "ylim": [0, 1], "series": [],
                      "grid": [1, n, 0, 1, k, k + 1], "place": [0.05 + k / n, 0.1, 0.8 / n, 0.8]} for k, t in enumerate(titles)]}


def test_panels_that_plot_the_same_thing_are_said_once_with_what_each_is_for() -> None:
    caption = _figure_caption_text("a.png", _two_and_three(["$k$ = 0, N = 10", "$k$ = 1.5, N = 10", "$k$ = 3, N = 10"]), n_seeds=None)
    assert caption == "Yield against Dose $d$ for $k$ = 0, N = 10 (left), $k$ = 1.5, N = 10 (centre) and $k$ = 3, N = 10 (right)."


@pytest.mark.parametrize("title", ["warm start", "N = 10, $k$ ="])
def test_a_title_that_does_not_give_a_setting_s_value_is_quoted_as_the_figure_shows_it(title: str) -> None:
    caption = _figure_caption_text("a.png", _two_and_three([title, "$k$ = 1"]), n_seeds=None)
    assert caption == f'Yield against Dose $d$ ("{title}", left; "$k$ = 1", right).'


def test_one_reference_line_at_another_place_in_each_panel_is_named_once() -> None:
    record = _two_and_three(["$k$ = 0", "$k$ = 1"])
    for ax, y in zip(record["axes"], (1.36, 1.21)):
        ax["series"] = [{"label": "bound", "y": y, "shows": "reference line"}, {"label": "floor", "y": 0.5, "shows": "reference line"}]
    caption = _figure_caption_text("a.png", record, n_seeds=None)
    assert caption.endswith("Marked: bound at 1.36 (left) and 1.21 (right); floor at 0.5."), caption
    del record["axes"][1]["series"][1]  # the floor stands in the left panel alone, and the caption says so
    caption = _figure_caption_text("a.png", record, n_seeds=None)
    assert caption.endswith("floor at 0.5 (left)."), caption
