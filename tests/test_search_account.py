"""FI states its own search for the best design, from its own records (``core/best_design_report.py``
``search_account``): the conditions it held, what it used of each run, the design each setting ran at, and which design
variables the runs of the settings never read. The same sentences end the paper section's "How the search ran" paragraph
and go to the analysis, the writer, the claim check and the review, with a line that the plan's prose about a search is
not FI's record of what ran when FI adopted the search's block. A study with no search is unchanged. Neutral made-up
records: a heat-sink fin search. No model is called."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from core import best_design_report as report
from core import frozen_protocol
from core import optimise_search as search
from core import paper_facts
from core import results_by_setting

NAMES = ("fin_pitch", "fin_height")


def _block(*, inside: bool = True) -> dict[str, Any]:
    block: dict[str, Any] = {
        "objective": {"quantity": "peak_temp", "direction": "minimise", "unit": "K"},
        "design_variables": [{"name": "fin_pitch", "low": 1.0, "high": 5.0, "unit": "mm"},
                             {"name": "fin_height", "low": 10.0, "high": 40.0, "unit": "mm"}],
        "baseline": {"values": {"fin_pitch": 2.0, "fin_height": 20.0}},
        "constraints": [],
        "budget": 40,
        "grid": {"airflow": [1.0, 2.0, 3.0], "coating": ["bare", "black"]},
        "fixed": {"airflow": 2.0, "coating": "bare"},
    }
    if inside:
        block["in_each_run"] = {"load": [10, 20]}
    return block


def _best(conditions: list[str]) -> dict[str, Any]:
    return {
        "objective": {"quantity": "peak_temp", "unit": "K", "direction": "minimise"},
        "baseline": {"design": {"fin_pitch": 2.0, "fin_height": 20.0}, "objective": 350.0},
        "best": {"design": {"fin_pitch": 3.0, "fin_height": 30.0}, "objective": 340.0},
        "improvement": {"value": 10.0},
        "evaluations": {"search": 40, "budget": 40, "stopped_because": "budget"},
        "method": {"requested": "bounded_local", "used": "bounded_local"},
        "fixed": {"airflow": 2.0, "coating": "bare"},
        "compared": {"conditions": conditions, "levels": []},
    }


def _at_best(done: bool = True) -> dict[str, Any]:
    if not done:
        return {"done": False, "why": "no time was left after the search and its check"}
    rows = [{"cell": {"airflow": a, "coating": "bare", "fin_pitch": 3.0, "fin_height": 30.0}, "alternative": {},
             "design": {"fin_pitch": 3.0, "fin_height": 30.0}, "at": "best"} for a in (1.0, 2.0, 3.0)]
    return {"done": True, "runs": 1, "rows": rows}


def _study(root: Path, *, conditions: tuple[str, ...] = ("coating",), inside: bool = True, at_best: str = "done",
           never_read: list[str] | None = None, outcome: str | None = "kept") -> Path:
    """A finished search study's records in ``root``."""
    frozen_protocol.freeze(root, {"optimisation": _block(inside=inside)}, approved_by="test", source="test")
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "results" / "best_design.json").write_text(json.dumps(_best(list(conditions))), encoding="utf-8")
    if at_best != "none":
        path = root / search.AT_BEST_RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_at_best(at_best == "done")), encoding="utf-8")
    trials: dict[str, Any] = {"schema": "fi.trials/v1", "cells": []}
    if never_read is not None:
        trials["never_read"] = never_read
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "raw" / "trials.json").write_text(json.dumps(trials), encoding="utf-8")
    if outcome is not None:
        (root / ".fi").mkdir(parents=True, exist_ok=True)
        (root / ".fi" / "search_block_asked.json").write_text(json.dumps({"outcome": outcome}), encoding="utf-8")
    return root


def _account(root: Path) -> str:
    return " ".join(report.search_account(root, report.search_block(root)))


def _how_the_search_ran(root: Path) -> str:
    text = report.section(root, report.search_block(root))
    return next(line for line in text.split("\n") if line.startswith("**How the search ran.**"))


# ---- the conditions held: from the record of what the search compared ---------------------------------------------


def test_a_condition_the_search_compared_is_not_said_to_be_held(tmp_path: Path) -> None:
    root = _study(tmp_path, conditions=("coating", "airflow"))
    assert "FI's search ran with" not in _account(root)
    assert "did not search at" not in _how_the_search_ran(root)


def test_a_condition_the_search_did_not_compare_is_said_to_be_held(tmp_path: Path) -> None:
    root = _study(tmp_path, conditions=("coating",))
    line = _how_the_search_ran(root)
    assert "FI's search ran with airflow = 2 only; it did not search at airflow = 1 or 3." in line
    assert "coating = bare only" not in line, "coating was compared"


def test_two_held_conditions_are_both_named(tmp_path: Path) -> None:
    root = _study(tmp_path, conditions=())
    assert ("FI's search ran with airflow = 2 and coating = bare only; it did not search at airflow = 1 or 3, nor at "
            "coating = black.") in _account(root)


def test_the_settings_at_a_held_conditions_other_values_were_given_its_design(tmp_path: Path) -> None:
    root = _study(tmp_path, conditions=("coating",))
    assert "The settings at airflow = 1 and 3 were therefore given the design found at airflow = 2." in _account(root)


# ---- what the search used of each run ----------------------------------------------------------------------------


def test_the_values_each_run_returns_itself_are_not_said_to_be_searched(tmp_path: Path) -> None:
    root = _study(tmp_path)
    assert ("Each run was given one design and returned its results for each load (10, 20) itself; FI's search used only "
            "peak_temp from those runs, and every other result is what the runs returned, not a value FI searched "
            "for.") in _account(root)


def test_without_values_inside_each_run_the_search_used_only_its_objective(tmp_path: Path) -> None:
    root = _study(tmp_path, inside=False)
    account = _account(root)
    assert ("FI's search used only peak_temp; every other result is what the runs returned, not a value FI searched "
            "for.") in account
    assert "Each run was given one design" not in account


# ---- the design each setting ran at ------------------------------------------------------------------------------


def test_the_pass_at_the_best_design_is_said(tmp_path: Path) -> None:
    root = _study(tmp_path)
    assert ("Each setting was run again at the best design the search found for its alternative (1 run each, on seeds "
            "the search did not use).") in _account(root)


def test_a_pass_that_did_not_run_leaves_the_settings_at_the_start(tmp_path: Path) -> None:
    root = _study(tmp_path, at_best="not_done")
    account = _account(root)
    assert ("Each setting is at the starting design (the baseline), as the coarse scan ran it, not at the best design the "
            "search found: no time was left after the search and its check.") in account
    assert "were therefore given" not in account


def test_no_record_of_the_pass_says_nothing_about_it(tmp_path: Path) -> None:
    root = _study(tmp_path, at_best="none")
    account = _account(root)
    assert "Each setting" not in account and "were therefore given" not in account


def test_without_never_read_the_tables_sentence_is_as_before() -> None:
    assert search.at_best_says(_at_best()) == (
        "Each setting was run again at the best design the search found for its alternative (1 run each, on seeds the "
        "search did not use).")
    assert search.at_best_says(_at_best(), ["airflow"]) == search.at_best_says(_at_best()), (
        "a setting that is not a design variable changes nothing")


# ---- which design variables the runs of the settings read ---------------------------------------------------------


def test_runs_that_read_none_of_the_design_did_not_use_it(tmp_path: Path) -> None:
    root = _study(tmp_path, never_read=list(NAMES))
    account = _account(root)
    assert ("Each setting was run again with the best design the search found for its alternative as its input (1 run "
            "each, on seeds the search did not use). " + search.AT_BEST_NONE_READ) in account
    assert ("FI's record of what the code read covers the runs of the study's settings, not the search's own "
            "evaluations; it lists all 2 design variables FI's search set as never read in those runs (fin_pitch, "
            "fin_height).") in account
    assert account.count("did not use the design") == 1, "said once"
    assert "were therefore given the design" not in account, "a design not read was not given to the settings"


def test_the_record_of_reads_is_not_said_of_the_searchs_own_evaluations(tmp_path: Path) -> None:
    """``never_read`` is written from the runs of the study's settings (the trial record), never from the search's own
    evaluations: FI's account says what it covers, so a writer is not handed a claim about the search's evaluations."""
    for never, at_best in ((list(NAMES), "done"), (list(NAMES), "none"), (["fin_height"], "done")):
        root = _study(tmp_path / f"{len(never)}_{at_best}", never_read=never, at_best=at_best)
        account = _account(root)
        assert "covers the runs of the study's settings, not the search's own evaluations" in account
        assert "its runs read" not in account and "the search's evaluations did not" not in account


def test_without_the_pass_runs_that_read_none_say_so_themselves(tmp_path: Path) -> None:
    root = _study(tmp_path, never_read=list(NAMES), at_best="none")
    account = _account(root)
    assert ("FI's record of what the code read covers the runs of the study's settings, not the search's own "
            "evaluations: those runs read none of the 2 design variables FI's search set (fin_pitch, fin_height), so "
            "they did not use the design FI gave them.") in account
    assert account.count("did not use the design") == 1


def test_runs_that_read_part_of_the_design_name_only_what_they_never_read(tmp_path: Path) -> None:
    root = _study(tmp_path, never_read=["fin_height", "airflow"])
    account = _account(root)
    assert ("FI's record of what the code read covers the runs of the study's settings, not the search's own "
            "evaluations: those runs never read 1 of the 2 design variables FI's search set (fin_height).") in account
    assert "with the best design the search found for its alternative as its input" in account
    assert search.AT_BEST_NONE_READ not in account and "did not use the design" not in account
    assert "runs read 1 of" not in account and "were never read" not in account, (
        "a variable missing from the record is not shown to be read")


def test_no_record_of_reads_says_nothing_about_them(tmp_path: Path) -> None:
    root = _study(tmp_path, never_read=None)
    account = _account(root)
    assert "never read" not in account and "as its input" not in account and "record of what the code read" not in account


def test_the_tables_of_every_setting_say_the_same(tmp_path: Path) -> None:
    root = _study(tmp_path, never_read=list(NAMES))
    note = results_by_setting.design_note(root)
    assert "as its input" in note and note.endswith(search.AT_BEST_NONE_READ)
    assert results_by_setting.design_note(_study(tmp_path / "all_read")) == search.at_best_says(_at_best())


# ---- one account, everywhere it goes -----------------------------------------------------------------------------


def test_the_prompts_get_the_sentences_the_section_carries(tmp_path: Path) -> None:
    root = _study(tmp_path, never_read=["fin_height"])
    account = _account(root)
    assert account and account in _how_the_search_ran(root)
    note = report.account_note(root)
    assert note.startswith(account) and note.endswith(report.PLAN_TEXT_NOTE)
    assert report.write_note(root).endswith("\n\n" + note)


@pytest.mark.parametrize("outcome", ["asked_again", None])
def test_the_plan_text_line_only_when_fi_adopted_the_search_block(tmp_path: Path, outcome: str | None) -> None:
    root = _study(tmp_path, outcome=outcome)
    note = report.account_note(root)
    assert note == _account(root), "the account, with no line about the plan's text"
    assert report.PLAN_TEXT_NOTE not in report.write_note(root)


def test_the_run_paragraph_points_to_the_section_once(tmp_path: Path) -> None:
    root = _study(tmp_path)
    (root / ".fi").mkdir(exist_ok=True)
    (root / ".fi" / "run_facts.json").write_text(json.dumps({"wall_s": 125.0}), encoding="utf-8")
    text = paper_facts.run_facts_text(root, fallback_s=125.0)
    assert text.count(report.RUN_POINTER) == 1 and text.endswith(report.RUN_POINTER)
    assert "airflow = 2 only" not in text, "the account itself is in the section, not written twice"


# ---- a study with no search is unchanged --------------------------------------------------------------------------


def test_a_study_with_no_search_gets_nothing(tmp_path: Path) -> None:
    frozen_protocol.freeze(tmp_path, {"grid": {"airflow": [1.0, 2.0]}}, approved_by="test", source="test")
    (tmp_path / ".fi").mkdir(exist_ok=True)
    (tmp_path / ".fi" / "search_block_asked.json").write_text(json.dumps({"outcome": "kept"}), encoding="utf-8")
    (tmp_path / ".fi" / "run_facts.json").write_text(json.dumps({"wall_s": 125.0}), encoding="utf-8")
    assert report.account_note(tmp_path) == "" and report.write_note(tmp_path) == ""
    assert report.section(tmp_path, None) == ""
    assert report.RUN_POINTER not in paper_facts.run_facts_text(tmp_path, fallback_s=125.0)
    from core.engine import _search_account_part

    assert _search_account_part(tmp_path) == ""


def test_a_search_record_without_its_block_gets_no_account(tmp_path: Path) -> None:
    root = _study(tmp_path)
    assert report.search_account(root, None) == []
    text = report.section(root, None)
    assert "FI's search used only" not in text and "Each setting was run again" not in text


def test_a_record_fi_cannot_read_loses_only_the_account(tmp_path: Path) -> None:
    root = _study(tmp_path)
    (root / search.AT_BEST_RECORD).write_text(json.dumps({"done": True, "runs": "many", "rows": []}), encoding="utf-8")
    text = report.section(root, report.search_block(root))
    assert "**How the search ran.**" in text and "Each setting was run again" not in text
    assert report.account_note(root) == ""


# ---- the prompts of the analysis, the claim check and the review --------------------------------------------------


def _engine(tmp_path: Path):  # noqa: ANN202
    from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
    from core.engine import Engine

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


def test_the_claim_check_and_the_review_are_given_the_account(tmp_path: Path) -> None:
    root = _study(tmp_path, never_read=list(NAMES))
    eng = _engine(root)
    paper = root / "paper.md"
    paper.write_text("# Fins\n\n## Methods\n\nA search over the fin pitch ran.\n", encoding="utf-8")
    prompts: dict[str, str] = {}

    async def capture(prompt, *, node=None):  # noqa: ANN001
        prompts[node or ""] = prompt
        if node == "claim_check":
            return json.dumps({"claims": []})
        return json.dumps({"verdict": "accept", "score": 4, "suggestions": [], "must_flag_hits": []})

    eng._chat = capture  # type: ignore[assignment]
    asyncio.run(eng._node_claim_check({"topic": "t", "paper_md": str(paper), "literature": []}))  # type: ignore[arg-type]
    asyncio.run(eng._node_review({"topic": "t", "iteration": 0, "review": {}, "paper_md": str(paper)}))  # type: ignore[arg-type]
    note = report.account_note(root)
    for node in ("claim_check", "review"):
        assert "WHAT FI RECORDED ABOUT ITS SEARCH" in prompts[node], node
        assert note in prompts[node], node
        assert report.PLAN_TEXT_NOTE in prompts[node], node


def test_the_analysis_is_given_the_account(tmp_path: Path) -> None:
    root = _study(tmp_path)
    eng = _engine(root)
    prompts: dict[str, str] = {}

    async def capture(prompt, *, node=None, **kw):  # noqa: ANN001, ARG001
        prompts.setdefault(node or "", prompt)
        return json.dumps({"summary": "ok", "key_findings": []})

    eng._chat = capture  # type: ignore[assignment]
    asyncio.run(eng._node_analyze({"topic": "t", "iteration": 0, "result_json": {"peak_temp": 340.0}}))  # type: ignore[arg-type]
    assert "[FI NOTE] " + report.account_note(root) in prompts["analyze"]


def test_the_writer_is_given_the_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _study(tmp_path)
    (root / "paper").mkdir(parents=True, exist_ok=True)
    prompts: list[str] = []

    async def fake_chat(self: Any, messages: Any, **kw: Any) -> str:  # noqa: ARG001
        prompts.append(json.dumps(messages, default=str))
        return "# Fins\n\n## Abstract\nA search.\n\n## Methods\nA search ran.\n\n## Discussion\nIt is small.\n"

    async def nothing() -> None:
        return None

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    eng = _engine(root)
    eng.config.output.kinds = ["paper_md"]
    eng._writing_skills_block = lambda state: ""  # type: ignore[assignment]
    eng._resolve_write_persona = lambda state: ""  # type: ignore[assignment]
    eng._check_code_project = nothing  # type: ignore[assignment]
    asyncio.run(eng._connect_llm())
    asyncio.run(eng._node_write({"topic": "t", "title": "t", "iteration": 0}))  # type: ignore[arg-type]
    note = json.dumps(report.account_note(root))[1:-1]
    assert prompts and any(note in p for p in prompts)
