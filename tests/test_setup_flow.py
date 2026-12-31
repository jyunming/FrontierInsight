"""FI's set-up figure (``core/setup_flow.py``): drawn by FI from its own records at the start of the analysis, with no
model call, numbered Figure 1 everywhere with FI's caption, copied into figures/ by the write stage, and never read as a
result figure."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from core import frozen_protocol, quality_report, setup_flow
from core.engine import _figure_list_for_prompt, _figure_numbers, _place_figures, _take_out_unpointed

# A made-up study: how a catalyst's yield depends on temperature and pressure.
GRID_PLAN = {
    "grid": {"temperature_C": [20, 40, 60, 80, 100], "pressure_bar": [1, 5], "stir_rpm": [300], "mixer": ["paddle_wheel"],
             "solver_tol": [1e-9]},
    "runs_per_setting": 3,
    "constants": {"volume_L": 2.5, "note": "a long free-text note that is not a number"},
    "labels": {"temperature_C": "Temperature $T$ (C)", "pressure_bar": "Pressure $p$ (bar)",
               "stir_rpm": "Stirring rate (rpm)", "mixer": "Mixer", "yield_pct": "Yield $Y$ (%)"},
    "metrics": [{"id": "yield_pct", "label": "Yield", "role": "result", "family": "output"},
                {"id": "runtime_s", "label": "Run time", "role": "diagnostic"}],
    "model": {"steps": [{"id": "S1", "name": "rate law", "uses": ["E1"]}, {"id": "S2", "name": "mass balance"}],
              "equations": [{"id": "E1", "formula": "r = k * c"}]},
}
SEARCH_PLAN = {
    "grid": None, "sub_studies": None,
    "optimisation": {
        "objective": {"quantity": "cost_eur", "direction": "minimise", "unit": "EUR"},
        "design_variables": [{"name": "wall_mm", "low": 1, "high": 8, "unit": "mm"},
                             {"name": "fin_count", "low": 2, "high": 20, "unit": "dimensionless"}],
        "fixed": {"ambient_C": 25, "air_speed": 2},
        "constraints": [{"quantity": "peak_C", "limit": "<= 90"}],
    },
    "labels": {"wall_mm": "Wall thickness (mm)", "fin_count": "Number of fins", "peak_C": "Peak temperature (C)",
               "ambient_C": "Ambient temperature (C)", "cost_eur": "Material cost"},
    "metrics": [{"id": "cost_eur", "label": "Material cost", "role": "result"}],
}
RESULT = "yield_curve.png"
STATE = {"figures": [RESULT], "figure_records": {RESULT: {"axes": [{"ylabel": "Yield", "series": [
    {"label": "p = 1", "min": 1.0, "max": 9.0, "shows": "yes"}]}]}}}


def _quest(tmp_path: Path, protocol: dict | None, steps: dict | None = None) -> Path:
    root = tmp_path / "quest"
    (root / "figures").mkdir(parents=True)
    (root / ".fi").mkdir()
    (root / "figures" / RESULT).write_bytes(b"\x89PNG run figure")
    if protocol is not None:
        frozen_protocol.freeze(root, protocol, approved_by="test", source="test")
    if steps is not None:
        (root / ".fi" / "function_steps.json").write_text(json.dumps(steps), encoding="utf-8")
    return root


def _texts(record: dict) -> str:
    return "\n".join(" | ".join([b["name"], *b["entries"]]) for b in record["boxes"])


def _box(record: dict, name: str) -> dict:
    return next(b for b in record["boxes"] if b["name"] == name)


# ---- the figure: what it says, from the records ----------------------------------------------------------------------

def test_a_grid_plan_draws_inputs_steps_and_results_in_the_plans_words(tmp_path: Path) -> None:
    root = _quest(tmp_path, GRID_PLAN)
    record = setup_flow.draw(root, [RESULT])
    assert record["drawn"] and (root / ".fi" / setup_flow.FILE).is_file()
    assert not (root / "figures" / setup_flow.FILE).exists(), "the write stage puts it in figures/"
    assert [b["column"] for b in record["boxes"]] == ["inputs", "inputs", "computation", "computation", "results"]
    text = _texts(record)
    assert "Temperature $T$ (C): 20 to 100 (5 values)" in text and "Pressure $p$ (bar): 1, 5" in text
    assert "Stirring rate (rpm): 300" in text and "Runs per setting: 3" in text
    assert "Mixer: paddle wheel" in text, "a value the plan wrote as text, an underscore read as a space"
    # held values the plan gives no reader's name are counted, never printed by their code names
    assert "volume_L" not in text and "solver_tol" not in text and "and 2 more held fixed" in text
    assert "rate law" in text and "mass balance" in text
    assert "E1" not in text and "S1" not in text, "ids say nothing to a reader: no equations box, no step ids"
    assert "Yield" in text and "Run time" not in text, "a diagnostic is not a result the study reports"
    assert "free-text note" not in text
    assert all(b["fits"] for b in record["boxes"]), "every text lies inside its box"
    assert setup_flow.BODY_PT >= 8 and setup_flow.TITLE_PT >= 8 and setup_flow.WIDTH_IN <= 6.3


def test_equations_are_shown_by_the_names_the_plan_gives_them(tmp_path: Path) -> None:
    model = {**GRID_PLAN["model"], "equations": [{"id": "E1", "formula": "r = k * c", "name": "first-order rate law"},
                                                 {"id": "E2", "formula": "k = A * exp(-E / R T)"}]}
    record = setup_flow.draw(_quest(tmp_path, {**GRID_PLAN, "model": model}), [])
    eq = [b for b in record["boxes"] if b["name"] == "Model equations"]
    assert eq and eq[0]["entries"] == ["first-order rate law", "and 1 more equation"]
    assert "steps and equations of its computation" in record["caption"]


def test_only_a_text_value_has_its_underscores_read_as_spaces_names_are_the_plans_own(tmp_path: Path) -> None:
    plan = {**GRID_PLAN, "metrics": [{"id": "yield_pct", "role": "result", "family": "yield over batch_size"}]}
    text = _texts(setup_flow.draw(_quest(tmp_path, plan), []))
    assert "Yield over batch_size" in text, "a result group is named as the plan wrote it (first letter capitalised)"
    assert "Mixer: paddle wheel" in text, "a value the plan wrote as text, an underscore read as a space"


def test_an_unnamed_setting_is_counted_not_printed(tmp_path: Path) -> None:
    plan = {**GRID_PLAN, "grid": {**GRID_PLAN["grid"], "mesh_n": [16, 32]}}
    text = _texts(setup_flow.draw(_quest(tmp_path, plan), []))
    assert "mesh_n" not in text and "and 1 more setting" in text


def test_a_design_search_with_no_grid_draws_its_variables_and_objective(tmp_path: Path) -> None:
    root = _quest(tmp_path, SEARCH_PLAN)
    record = setup_flow.draw(root, [])
    assert record["drawn"] and record["shape"] == "search"
    text = _texts(record)
    assert "Wall thickness (mm): 1 to 8" in text and "Number of fins: 2 to 20" in text
    assert "Ambient temperature (C): 25" in text and "air_speed" not in text and "and 1 more held fixed" in text
    assert "minimise Material cost (EUR)" in text and "Peak temperature (C) <= 90" in text
    assert "computation" not in {b["column"] for b in record["boxes"]}, "no step card: no middle column"
    assert "design variables it searches over" in record["caption"]


def test_without_function_steps_the_plans_steps_are_drawn_and_a_failed_check_is_dashed(tmp_path: Path) -> None:
    plain = setup_flow.draw(_quest(tmp_path / "a", GRID_PLAN), [])
    assert plain["drawn"] and not any(b["dashed"] for b in plain["boxes"])
    steps = {"status": "partial", "functions": {"rate_law": {"equation": "S1", "status": "failed"},
                                                 "eq_e1": {"equation": "E1", "status": "done"}}}
    marked = setup_flow.draw(_quest(tmp_path / "b", GRID_PLAN, steps), [])
    dashed = [b for b in marked["boxes"] if b["dashed"]]
    assert [(b["name"], b["entries"]) for b in dashed] == [("rate law", ["its check did not pass"])]
    assert "dashed box is a step whose own check did not pass" in marked["caption"]


def test_a_formula_command_the_drawing_does_not_know_is_drawn_as_the_one_it_knows_and_a_long_entry_ends_at_a_word() -> None:
    p = setup_flow._Painter(1.0)
    assert p.text(0, 0, r"Orders kept, $|m|\le$ n: 5", size=8).get_text() == r"Orders kept, $|m|\leq $ n: 5"
    assert p.text(0, 0, r"Load $\bm x$, $\bm{y}$", size=8).get_text() == r"Load $\mathbf{x}$, $\mathbf{y}$"
    assert setup_flow.for_mathtext(r"$a \bmod n$") == r"$a \bmod n$"
    assert p.text(0, 0, r"$\left(a\right) \lesssim b$", size=8).get_text() == r"$\left(a\right) \lesssim b$"  # other names stay
    lines = p.wrap("For every bed the smallest sampled depth reported as an interval of the sampled depths", 1.0, size=8)
    assert len(lines) == setup_flow.MAX_WRAP and lines[-1].endswith(" ...")
    assert "For every bed the smallest sampled depth reported as an interval".startswith(" ".join(lines)[:-4])
    assert " ".join(lines)[:-4].split()[-1] in "For every bed the smallest sampled depth reported as an interval".split()


def test_a_long_list_is_cut_with_and_more_and_the_caption_says_so(tmp_path: Path) -> None:
    plan = {**GRID_PLAN, "metrics": [{"id": f"m{i}", "label": f"Measure {i}", "role": "result"} for i in range(30)]}
    record = setup_flow.draw(_quest(tmp_path, plan), [])
    shown = _box(record, "Results")["entries"]
    assert len(shown) < 30 and shown[-1] == f"and {30 - (len(shown) - 1)} more results"
    assert 'ends with "more"' in record["caption"]
    assert not any(ch.isdigit() for ch in record["caption"]), "the caption types no number"


def test_a_label_matplotlib_cannot_draw_as_math_is_drawn_as_words(tmp_path: Path) -> None:
    plan = {**GRID_PLAN, "labels": {**GRID_PLAN["labels"], "temperature_C": r"Temperature $\notacommand{T$ (C)"}}
    record = setup_flow.draw(_quest(tmp_path, plan), [])
    assert record["drawn"] and all(b["fits"] for b in record["boxes"])


# ---- too thin, or a fault: nothing drawn, one QUALITY.md line, never raised -------------------------------------------

@pytest.mark.parametrize("protocol, why", [
    (None, "no frozen plan"),
    ({"metrics": [{"id": "y", "label": "Y", "role": "result"}]}, "no setting the study varies"),
    ({"grid": {"a": [1, 2]}, "metrics": [{"id": "y", "role": "diagnostic"}]}, "no result the study reports"),
])
def test_records_too_thin_draw_nothing_and_quality_says_why(tmp_path: Path, protocol: dict | None, why: str) -> None:
    root = _quest(tmp_path, protocol)
    setup_flow.draw_quietly(root, [RESULT])
    setup_flow.place_quietly(root)
    assert not (root / "figures" / setup_flow.FILE).exists() and not (root / ".fi" / setup_flow.FILE).exists()
    assert setup_flow.shown(root) is None
    assert why in (setup_flow.quality_line(root) or "")
    rows = quality_report._paper_problems(quality_report._Quest(root))
    assert [r["status"] for r in rows if "set-up figure" in r["text"] and why in r["text"]] == ["disclosed"], rows
    assert "set-up figure" in quality_report.render(quality_report.build(root, running=False))
    numbers = _figure_numbers({**STATE, "quest_root": str(root)})
    assert numbers == {RESULT: 1}


def test_a_fault_while_drawing_never_raises_and_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw_quietly(root, [])
    setup_flow.place_quietly(root)
    assert setup_flow.shown(root) == setup_flow.FILE and (root / "figures" / setup_flow.FILE).is_file()

    def broken(flow, png):  # noqa: ANN001
        raise RuntimeError("no font")

    monkeypatch.setattr(setup_flow, "render", broken)
    setup_flow.draw_quietly(root, [])
    assert setup_flow.shown(root) is None and not (root / "figures" / setup_flow.FILE).exists()
    assert "could not draw it (RuntimeError)" in (setup_flow.quality_line(root) or "")


def test_a_drawing_for_an_earlier_plan_or_a_run_figure_of_that_name_is_not_fis(tmp_path: Path) -> None:
    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [])
    setup_flow.place_quietly(root)
    assert setup_flow.without(root, [RESULT, setup_flow.FILE]) == [RESULT]
    # the run drew a file of the same name: not FI's drawing (its record's digest), so it is a result like any other
    (root / "figures" / setup_flow.FILE).write_bytes(b"\x89PNG a run's own drawing")
    assert setup_flow.without(root, [RESULT, setup_flow.FILE]) == [RESULT, setup_flow.FILE]
    record = setup_flow.draw(root, [setup_flow.FILE])
    assert not record["drawn"] and "the run drew a figure of its own" in record["why"]
    assert setup_flow.shown(root) is None and (root / "figures" / setup_flow.FILE).is_file(), "the run's file is kept"
    # the plan changed after FI drew it: the drawing is not shown for the new plan
    other = _quest(tmp_path / "b", GRID_PLAN)
    setup_flow.draw(other, [])
    (other / "needs" / "FROZEN_PROTOCOL.json").write_text(
        (other / "needs" / "FROZEN_PROTOCOL.json").read_text(encoding="utf-8").replace("rate law", "rate rule"),
        encoding="utf-8")
    assert setup_flow.shown(other) is None


# ---- Figure 1: the analysis, the paper, the poster and the slides --------------------------------------------------------

DRAFT = ("# T\n\n## Introduction\n\nWhy it matters.\n\n## Method\n\nFigure 1 shows how the study is set up.\n\n"
         "## Results\n\nFigure 2 shows the yield rising with temperature.\n\n## References\n\n1. A cited paper.\n")


def test_the_analysis_is_given_it_as_figure_1_before_any_number_is_used(tmp_path: Path) -> None:
    from tests.test_fi_places_figures import _engine

    root = _quest(tmp_path, GRID_PLAN)
    eng = _engine(root)
    prompts: list[str] = []

    async def fake_chat(prompt, *, node=None, temperature=None):  # noqa: ANN001
        prompts.append(str(prompt))
        return json.dumps({"summary": "s", "key_findings": [], "next_step": "publish"})

    eng._chat = fake_chat  # type: ignore[assignment]
    asyncio.run(eng._node_analyze({"result_json": {"yield": 0.4}, "exec_result": {"returncode": 0},  # type: ignore[arg-type]
                                   "design": {}, **STATE}))
    asked = "\n".join(prompts)
    assert f"- Figure 1: figures/{setup_flow.FILE}" in asked and f"- Figure 2: figures/{RESULT}" in asked
    assert (root / ".fi" / setup_flow.FILE).is_file()


def test_numbered_first_placed_in_the_method_with_fis_caption_and_listed_for_the_writer(tmp_path: Path) -> None:
    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [RESULT])
    numbers = _figure_numbers({**STATE, "quest_root": str(root)})
    assert numbers == {setup_flow.FILE: 1, RESULT: 2}
    assert _figure_numbers(STATE) == {RESULT: 1}, "without the quest's root nothing changes"
    setup_flow.place_quietly(root)
    paper, placed, _ = _place_figures(DRAFT, STATE, root=root)
    assert placed == [setup_flow.FILE, RESULT]
    lines = paper.split("\n")
    at = next(i for i, ln in enumerate(lines) if f"figures/{setup_flow.FILE}" in ln)
    assert lines.index("## Method") < at < lines.index("## Results")
    assert lines[at].startswith("![**Figure 1.** Set-up of the study as planned (not a result of the run): ")
    listing = _figure_list_for_prompt(STATE, root=root)
    assert listing.startswith(f"- Figure 1: figures/{setup_flow.FILE}") and "not a result" in listing


def test_a_setup_figure_the_prose_never_names_goes_before_the_next_figure_not_after_the_results(tmp_path: Path) -> None:
    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [RESULT])
    draft = DRAFT.replace("Figure 1 shows how the study is set up.", "We vary the temperature.")
    paper, _, _ = _place_figures(draft, STATE, root=root)
    lines = paper.split("\n")
    at = next(i for i, ln in enumerate(lines) if f"figures/{setup_flow.FILE}" in ln)
    result_at = next(i for i, ln in enumerate(lines) if f"figures/{RESULT}" in ln)
    assert lines.index("## Results") < at < result_at < lines.index("## References")


def test_the_write_node_copies_it_and_places_it_without_a_model_call_for_it(tmp_path: Path) -> None:
    from tests.test_fi_places_figures import _engine

    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [RESULT])  # the analysis drew it
    eng = _engine(root)
    (root / "paper").mkdir()
    calls = []

    async def fake_chat(prompt, *, node=None, temperature=None):  # noqa: ANN001
        calls.append(node)
        return DRAFT

    eng._chat = fake_chat  # type: ignore[assignment]
    eng._writing_skills_block = lambda state: ""  # type: ignore[assignment]
    eng._resolve_write_persona = lambda state: ""  # type: ignore[assignment]
    patch = asyncio.run(eng._node_write({"topic": "t", "title": "t", "iteration": 0, **STATE}))  # type: ignore[arg-type]
    written = Path(patch["paper_md"]).read_text(encoding="utf-8")
    assert (root / "figures" / setup_flow.FILE).read_bytes() == (root / ".fi" / setup_flow.FILE).read_bytes()
    assert "![**Figure 1.** Set-up of the study as planned" in written and "![**Figure 2.** Yield." in written
    assert "figures" not in patch, "the run's own figure list is left as the run drew it"
    assert all(n not in ("setup_flow", "figures") for n in calls)


def test_the_write_stage_draws_nothing_itself(tmp_path: Path) -> None:
    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.place_quietly(root)  # no drawing from the analysis (a study resumed from before it): numbers stand
    assert not (root / "figures" / setup_flow.FILE).exists()
    assert _figure_numbers({**STATE, "quest_root": str(root)}) == {RESULT: 1}


def test_poster_and_slides_take_it_with_the_papers_number(tmp_path: Path) -> None:
    from generation._paper_figures import paper_figure_set

    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [RESULT])
    setup_flow.place_quietly(root)
    paper, _, _ = _place_figures(DRAFT, STATE, root=root)
    files = sorted(p.name for p in (root / "figures").iterdir())
    shown, numbers = paper_figure_set(paper, files, dict(STATE), root)
    assert setup_flow.FILE in shown and numbers[setup_flow.FILE] == 1
    # a study none of whose figures has FI's record (a quest with no simulation figures) still numbers it
    shown, numbers = paper_figure_set(paper, files, {"figures": [RESULT]}, root)
    assert numbers.get(setup_flow.FILE) == 1


def test_a_sentence_naming_only_the_setup_figure_is_kept_by_the_pointer_rule(tmp_path: Path) -> None:
    from tests.test_fi_places_figures import _panel, _record

    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [RESULT])
    (root / ".fi" / "figure_records").mkdir()
    (root / ".fi" / "figure_records" / "yield_curve.calls.json").write_text(json.dumps(_record(_panel())),
                                                                            encoding="utf-8")
    text = "Figure 1 shows how the study is set up. Figure 2 shows a yield of nine percent.\n"
    out, taken = _take_out_unpointed(text, STATE, root=root)
    assert "Figure 1 shows how the study is set up." in out
    assert "nine percent" not in out and taken, "the rule still takes out a sentence about a checked result figure"


# ---- the checks that judge result figures ---------------------------------------------------------------------------------

def test_the_checks_of_the_runs_figures_never_count_it(tmp_path: Path) -> None:
    from core.result_checks import ResultChecksMixin

    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [RESULT])
    setup_flow.place_quietly(root)

    class _Checks(ResultChecksMixin):
        quest_root = root
        fi_dir = root / ".fi"

    assert _Checks()._saved_figures() == [RESULT], "a planned figure the run did not draw is not hidden by FI's figure"
    assert setup_flow.without(root, [RESULT, setup_flow.FILE]) == [RESULT]


def test_a_redraw_never_takes_the_placed_setup_figure_for_a_file_its_script_added(tmp_path: Path) -> None:
    """The redraw leaves FI's set-up figure out of the run's figures; the figure the write stage placed was then taken
    for one the redraw's script added and deleted, so the paper shipped with Figure 1's caption and no image."""
    from tests.test_fi_places_figures import _engine

    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [RESULT])
    setup_flow.place_quietly(root)
    fig_dir = root / "figures"
    figures = setup_flow.without(root, sorted(p.name for p in fig_dir.iterdir()))
    assert figures == [RESULT]
    eng = _engine(root)
    assert eng._files_added_since(figures, [], fig_dir) == []
    (fig_dir / "extra.png").write_bytes(b"\x89PNG new")  # a file the script did add is still found
    assert eng._files_added_since(figures, [], fig_dir) == ["figures/extra.png"]


# ---- a copy that fails, a label of any length, the drawing off the event loop ---------------------------------------

def test_a_copy_into_figures_that_fails_leaves_no_figure_1_anywhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from generation._paper_figures import paper_figure_set

    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [RESULT])
    assert setup_flow.shown(root) == setup_flow.FILE, "at the analysis the drawing in .fi/ is Figure 1"

    def refuse(*_a, **_k):  # noqa: ANN002, ANN003
        raise PermissionError("figures/ is read only")

    monkeypatch.setattr(setup_flow.shutil, "copyfile", refuse)
    setup_flow.place_quietly(root)  # never raises
    assert not (root / "figures" / setup_flow.FILE).exists()
    assert setup_flow.shown(root) is None, "the copy failed: one fact says so to every reader"
    st = {**STATE, "quest_root": str(root)}
    assert _figure_numbers(st) == {RESULT: 1}, "the run's figures are numbered from 1"
    paper, _, _ = _place_figures(DRAFT, st, root=root)
    assert f"figures/{setup_flow.FILE}" not in paper
    files = sorted(p.name for p in (root / "figures").iterdir())
    shown, numbers = paper_figure_set(paper, files, dict(STATE), root)
    assert setup_flow.FILE not in shown and setup_flow.FILE not in numbers
    assert "could not put it in figures/" in (setup_flow.quality_line(root) or "")
    # the next write tries again; a copy that works shows it once more
    monkeypatch.undo()
    setup_flow.place_quietly(root)
    assert setup_flow.shown(root) == setup_flow.FILE and setup_flow.quality_line(root) is None


def test_a_file_gone_from_figures_after_the_copy_is_not_figure_1(tmp_path: Path) -> None:
    root = _quest(tmp_path, GRID_PLAN)
    setup_flow.draw(root, [RESULT])
    setup_flow.place_quietly(root)
    assert setup_flow.shown(root) == setup_flow.FILE
    (root / "figures" / setup_flow.FILE).unlink()
    assert setup_flow.shown(root) is None and _figure_numbers({**STATE, "quest_root": str(root)}) == {RESULT: 1}


def test_a_label_of_a_million_characters_is_drawn_in_bounded_time(tmp_path: Path) -> None:
    import time

    plan = {**GRID_PLAN, "labels": {**GRID_PLAN["labels"], "temperature_C": "T" * 1_000_000}}
    root = _quest(tmp_path, plan)
    setup_flow.draw(_quest(tmp_path / "warm", GRID_PLAN), [])  # matplotlib loaded before the clock starts
    start = time.monotonic()
    record = setup_flow.draw(root, [])
    took = time.monotonic() - start
    assert took < 10, f"drawing took {took:.1f} s"
    assert record["drawn"] and all(b["fits"] for b in record["boxes"])
    longest = max(len(e) for b in record["boxes"] for e in [b["name"], *b["entries"]])
    assert longest <= setup_flow.MAX_CHARS + 4, "what the record keeps is bounded too"
    assert all(len(b["lines"]) <= setup_flow.MAX_WRAP * (setup_flow.MAX_LINES + 1) for b in record["boxes"])


def test_the_analysis_draws_it_in_a_worker_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from tests.test_fi_places_figures import _engine

    root = _quest(tmp_path, GRID_PLAN)
    eng = _engine(root)
    where: list[bool] = []
    real = setup_flow.draw_quietly

    def spy(*a, **k):  # noqa: ANN002, ANN003
        where.append(threading.current_thread() is threading.main_thread())
        return real(*a, **k)

    monkeypatch.setattr(setup_flow, "draw_quietly", spy)

    async def fake_chat(prompt, *, node=None, temperature=None):  # noqa: ANN001
        return json.dumps({"summary": "s", "key_findings": [], "next_step": "publish"})

    eng._chat = fake_chat  # type: ignore[assignment]
    asyncio.run(eng._node_analyze({"result_json": {"yield": 0.4}, "exec_result": {"returncode": 0},  # type: ignore[arg-type]
                                   "design": {}, **STATE}))
    assert where == [False], "the event loop's thread is never the one drawing"


def test_parallel_quests_draw_one_at_a_time_and_both_get_their_figure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    roots = [_quest(tmp_path / f"q{i}", GRID_PLAN) for i in range(4)]
    inside = {"now": 0, "most": 0}
    guard = threading.Lock()
    real = setup_flow._render

    def counted(*a, **k):  # noqa: ANN002, ANN003
        with guard:
            inside["now"] += 1
            inside["most"] = max(inside["most"], inside["now"])
        try:
            return real(*a, **k)
        finally:
            with guard:
                inside["now"] -= 1

    monkeypatch.setattr(setup_flow, "_render", counted)
    threads = [threading.Thread(target=setup_flow.draw_quietly, args=(r, [RESULT])) for r in roots]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert inside["most"] == 1, "two drawings ran at the same time"
    assert all(setup_flow.shown(r) for r in roots), "every quest has its set-up figure"


def test_a_search_that_also_scans_settings_draws_them_and_does_not_call_them_held_fixed(tmp_path: Path) -> None:
    """A search whose plan also scans settings (``optimisation.grid``) and computes over others in each run
    (``optimisation.in_each_run``): the figure drew only the design variables and listed the scanned setting's one value
    from ``optimisation.fixed`` as held fixed. The scanned settings are drawn as varied, and a value held fixed only for
    the design search is not called the study's."""
    search = {**SEARCH_PLAN["optimisation"], "fixed": {"ambient_C": 25},
              "grid": {"ambient_C": [15, 25, 35], "air_speed": [2]}, "in_each_run": {"fin_shape": ["pin", "plate"]}}
    plan = {**SEARCH_PLAN, "optimisation": search,
            "labels": {**SEARCH_PLAN["labels"], "fin_shape": "Fin shape"}}
    record = setup_flow.draw(_quest(tmp_path, plan), [])
    text = _texts(record)
    assert "Ambient temperature (C): 15, 25, 35" in text and "Fin shape: pin, plate" in text
    assert "Ambient temperature (C): 25" not in text.replace("Ambient temperature (C): 15, 25, 35", "")
    assert "the settings it varies" in record["caption"]
    plain = setup_flow.draw(_quest(tmp_path / "plain", SEARCH_PLAN), [])
    assert "Ambient temperature (C): 25" in _texts(plain) and "the settings it varies" not in plain["caption"]


# ---- what a reader must see first: the main results, and the computation that makes them ------------------------------

#: A made-up study of a queue: the share of long waits is measured and compared with a formula; an older FI wrote the role
#: "reference" on it for that.
QUEUE_PLAN = {
    "grid": {"load": [0.5, 0.8, 0.95], "servers": [1, 4]}, "in_each_run": {"method": ["fluid", "event_by_event"]},
    "runs_per_setting": 20,
    "labels": {"load": "Load", "servers": "Servers", "method": "Method"},
    "tables": [{"shows": ["p_long"], "rows": ["load"], "columns": "servers"}],
    "metrics": [
        {"id": "wait_low", "label": "Share of waits over 1 min", "role": "result", "family": "cut-offs"},
        {"id": "wait_mean", "label": "Mean wait (min)", "role": "result", "family": "waits"},
        {"id": "wait_formula", "label": "Mean wait by the formula (min)", "role": "reference", "family": "waits"},
        {"id": "p_long", "label": "Share of long waits", "role": "reference", "family": "waits",
         "reference": {"formula": "load ** servers", "kind": "value"}},
        {"id": "full", "label": "Share of time full", "role": "physical_bound", "family": "waits"},
        {"id": "drift", "label": "Count error", "role": "diagnostic", "family": "waits"}],
    "model": {"summary": "One queue, solved as a fluid equation and simulated event by event.",
              "steps": [{"id": "S1", "name": "Rate set-up"}, {"id": "S2", "name": "Long-wait flag"}]},
}


def test_a_measured_result_compared_with_a_formula_is_a_reported_result_and_the_asked_one_comes_first(tmp_path: Path) -> None:
    """An older FI gave a measured result the role ``reference`` when the plan states the value it is compared with; the
    results box kept only the role ``result`` and so left out the study's main result."""
    record = setup_flow.draw(_quest(tmp_path, QUEUE_PLAN), [])
    results = [b for b in record["boxes"] if b["column"] == "results"]
    assert [b["name"] for b in results] == ["Waits", "Cut-offs"], "the group of the main result comes first"
    assert results[0]["entries"] == ["Share of long waits", "Mean wait (min)", "Share of time full",
                                     "Mean wait by the formula (min)"], "the pure theory value comes last"
    assert "Count error" not in _texts(record), "a diagnostic nobody asked for is not a result"
    asked = {**QUEUE_PLAN, "tables": [{"shows": ["drift"]}]}
    assert "Count error" in _texts(setup_flow.draw(_quest(tmp_path / "asked", asked), []))


def test_the_main_results_stay_when_a_list_of_results_is_cut(tmp_path: Path) -> None:
    many = [{"id": f"m{i}", "label": f"Measure {i}", "role": "result"} for i in range(30)]
    plan = {**GRID_PLAN, "metrics": many, "tables": [{"shows": ["m7"]}], "dependent_map": {"the fifth": {"by": ["m5"]}},
            "precision": {"metric": "m8"}}
    record = setup_flow.draw(_quest(tmp_path, plan), [])
    entries = _box(record, "Results")["entries"]
    assert entries[:4] == ["Measure 7", "Measure 5", "Measure 8", "Measure 0"] and entries[-1].endswith("more results")
    assert "leaves entries out" in record["caption"] and "The main results come first." in record["caption"]
    unnamed = setup_flow.draw(_quest(tmp_path / "b", {**GRID_PLAN, "metrics": many}), [])
    assert "The main results" not in unnamed["caption"], "the plan names no main result, so the caption claims none"


def test_what_is_worked_out_from_the_runs_is_counted_when_there_is_no_box_left_for_it(tmp_path: Path) -> None:
    plan = {**GRID_PLAN, "metrics": [{"id": f"m{i}", "label": f"Measure {i}", "family": f"group {i}"} for i in range(4)],
            "derived": [{"id": "slope", "label": "Slope", "inputs": ["m1"]}]}
    record = setup_flow.draw(_quest(tmp_path, plan), [])
    assert _box(record, "and 2 more result groups")["entries"] == ["Group 3", "Worked out from the runs"]


def test_no_entry_of_the_figure_is_cut_when_the_plan_has_a_short_name_for_it(tmp_path: Path) -> None:
    """27 of 40 figures ended an entry in "...": a derived result stood with the sentence that defines it, not its title."""
    long = "Width of the range in which the pump holds its flow, found by bisection on the recorded runs of every setting it was run at"
    plan = {**GRID_PLAN, "labels": {**(GRID_PLAN.get("labels") or {}), "mode": "Way the two pumps are joined and switched"},
            "grid": {**GRID_PLAN["grid"], "mode": ["one after another", "side by side", "one alone", "switched by load"]},
            "derived": [{"id": "w", "label": long, "title": "Width of the steady range", "inputs": ["m1"]}]}
    record = setup_flow.draw(_quest(tmp_path, plan), [])
    assert _box(record, "Worked out from the runs")["entries"] == ["Width of the steady range"]
    assert not [ln for b in record["boxes"] for ln in b["lines"] if ln.endswith("...")]
    untitled = {**plan, "derived": [{"id": "w", "label": "Width of the range", "inputs": ["m1"]}]}
    assert _box(setup_flow.draw(_quest(tmp_path / "b", untitled), []), "Worked out from the runs")["entries"] == ["Width of the range"]


def test_the_model_is_said_in_the_plans_sentence_beside_step_cards_that_do_not_name_the_simulation(tmp_path: Path) -> None:
    """Step cards are parts with a worked example: a plan's may be two helpers, and the figure then named no simulation."""
    record = setup_flow.draw(_quest(tmp_path, QUEUE_PLAN), [])
    middle = [b for b in record["boxes"] if b["column"] == "computation"]
    assert [b["name"] for b in middle] == ["Model", "Rate set-up", "Long-wait flag"]
    assert middle[0]["entries"] == [QUEUE_PLAN["model"]["summary"]] and not middle[0]["lines"][0].startswith("•")
    assert "its model and the steps of its computation that the plan describes one by one (middle)" in record["caption"]
    alone = {**QUEUE_PLAN, "model": {"summary": "One queue. " + "It is long and told in many plain words. " * 20}}
    record = setup_flow.draw(_quest(tmp_path / "alone", alone), [])
    model = _box(record, "Model")
    assert model["fits"] and model["lines"][-1].endswith(" ...") and len(model["lines"]) <= setup_flow.MODEL_WRAP
    assert "its model (middle)" in record["caption"] and "steps" not in record["caption"]


def test_what_varies_within_each_run_is_an_input_or_the_caption_says_it_is_not_drawn(tmp_path: Path) -> None:
    record = setup_flow.draw(_quest(tmp_path, QUEUE_PLAN), [])
    assert _box(record, "Varied within each run")["entries"] == ["Method: fluid, event by event"]
    assert "also within each run" in record["caption"] and "not drawn" not in record["caption"]
    labels = {k: v for k, v in QUEUE_PLAN["labels"].items() if k != "method"}
    record = setup_flow.draw(_quest(tmp_path / "b", {**QUEUE_PLAN, "labels": labels}), [])
    assert "Varied within each run" not in _texts(record)
    # what is missing, and no word of why the plan could not name it: a reader has no plan
    assert record["caption"].endswith("What also varies within each run is not drawn.")


STEPS = [{"id": f"S{i}", "name": f"part {i}", "output": "a number", "uses": []} for i in range(1, 9)]
STEPS[2] = {**STEPS[2], "name": "run the sensor", "uses": ["E1"]}
STEPS[7] = {**STEPS[7], "name": "read the drift", "output": "drift_rate, a flag"}
SENSOR_PLAN = {
    "grid": {"gain": [1, 2]}, "labels": {"gain": "Gain"}, "metrics": [{"id": "drift_rate", "label": "Drift rate"}],
    "model": {"equations": [{"id": "E1", "formula": "y = g * x", "role": "generates"}], "steps": STEPS}}


def test_a_cut_list_of_steps_keeps_the_simulation_and_the_step_that_gives_the_main_result(tmp_path: Path) -> None:
    record = setup_flow.draw(_quest(tmp_path, SENSOR_PLAN), [])
    assert _box(record, "Steps of the method")["entries"] == ["part 1", "part 2", "run the sensor", "read the drift",
                                                              "and 4 more steps"], "in the plan's order"
    assert 'ends with "more"' in record["caption"]


def test_a_measured_time_never_displaces_a_result_and_five_results_are_shown_whole(tmp_path: Path) -> None:
    metrics = [{"id": f"m{i}", "label": f"Measure {i}", "family": f"group {i}"} for i in range(4)]
    timed = {"id": "seconds", "label": "Seconds per setting", "role": "timing", "family": "cost"}
    plan = {**GRID_PLAN, "metrics": [timed, *metrics], "tables": [{"shows": ["seconds"]}],
            "dependent_map": {f"d{i}": {"by": [f"m{i}"]} for i in range(4)}}
    record = setup_flow.draw(_quest(tmp_path, plan), [])
    assert [b["name"] for b in record["boxes"] if b["column"] == "results"][:3] == ["Group 0", "Group 1", "Group 2"]
    assert _box(record, "and 2 more result groups")["entries"] == ["Group 3", "Cost"]
    five = {"grid": {"gain": [1, 2]}, "labels": {"gain": "Gain"},
            "metrics": [{"id": f"m{i}", "label": f"Measure {i}"} for i in range(5)]}
    record = setup_flow.draw(_quest(tmp_path / "five", five), [])
    assert _box(record, "Results")["entries"] == [f"Measure {i}" for i in range(5)] and '"more"' not in record["caption"]


def test_a_list_of_steps_is_whole_when_the_figure_is_no_taller_for_it(tmp_path: Path) -> None:
    from PIL import Image

    tall = {**SENSOR_PLAN, "grid": {f"s{i}": [1, 2] for i in range(5)}, "constants": {f"c{i}": i for i in range(4)},
            "labels": {**{f"s{i}": f"Setting number {i} of the sensor in use" for i in range(5)},
                       **{f"c{i}": f"Constant number {i} of the sensor in use" for i in range(4)}}}
    root = _quest(tmp_path, tall)
    record = setup_flow.draw(root, [])
    assert _box(record, "Steps of the method")["entries"] == [s["name"] for s in STEPS]
    assert 'ends with "more"' not in record["caption"] and all(b["fits"] for b in record["boxes"])
    short = _quest(tmp_path / "short", {**tall, "model": {**tall["model"], "steps": STEPS[:1]}})
    setup_flow.draw(short, [])
    height = [Image.open(r / ".fi" / setup_flow.FILE).size[1] for r in (root, short)]
    assert height[0] == height[1], "the list only fills the room beside the taller column"
