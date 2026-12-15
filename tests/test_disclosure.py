"""The paper says how its result was reached (core/disclosure.py): how often the design changed after the experiment
had run and how many complete runs were made, in one paragraph the engine writes into the methods from
``needs/DESIGN_HISTORY.json`` and ``.fi/attempts.jsonl``; and a design changed that way with no confirm run after it is a
``publication_ready`` gap.

No real model is called: ``core.engine.LLMClient.chat`` is patched."""

from __future__ import annotations

import asyncio
import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from core import disclosure, evidence, paper_facts, phased, stat_claims, typed_numbers
from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
from core.engine import Engine


def _history(root: Path, *reasons: str) -> None:
    """A design history: the first design, then one post-hoc revision per reason."""
    entries = [{"revision": 0, "iteration": 0, "post_hoc": False, "reason": "initial design, before any result existed",
                "hypothesis": "H", "recorded_at": "2026-10-01T10:00:00"}]
    entries += [{"revision": i + 1, "iteration": i + 1, "post_hoc": True, "reason": r, "hypothesis": f"H{i + 1}",
                 "recorded_at": "2026-10-01T11:00:00"} for i, r in enumerate(reasons)]
    (root / "needs").mkdir(parents=True, exist_ok=True)
    (root / "needs" / "DESIGN_HISTORY.json").write_text(json.dumps(entries), encoding="utf-8")


def _runs(root: Path, *outcomes: str) -> None:
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"schema": 5, "record_id": f"r{i}", "quest_id": "q", "kind": "run", "outcome": o})
             for i, o in enumerate(outcomes)]
    # Records that are not runs of the experiment are not counted.
    lines.append(json.dumps({"kind": "stop", "outcome": "oracle_failure"}))
    lines.append(json.dumps({"kind": "quest", "execution_status": "completed"}))
    (root / ".fi" / "attempts.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---- the paragraph --------------------------------------------------------------------------------------------------


def test_no_change_of_the_design_is_said_in_one_short_sentence(tmp_path: Path) -> None:
    _history(tmp_path)
    _runs(tmp_path, "inconclusive")
    assert disclosure.paragraph(tmp_path) == (
        "**How this result was reached.** The design was not revised after the experiment had first been run. "
        "The complete experiment was run once (a run includes all its seeds)."
    )


def test_one_change_names_its_reason_and_marks_earlier_numbers_exploratory(tmp_path: Path) -> None:
    _history(tmp_path, "analyze.next_step=re_experiment (results were seen)")
    _runs(tmp_path, "inconclusive", "inconclusive")
    assert disclosure.paragraph(tmp_path) == (
        "**How this result was reached.** The design was revised 1 time after the experiment had first been run "
        "(reasons: the analysis asked for another experiment). The complete experiment was run 2 times (a run "
        "includes all its seeds); 1 of these runs was discarded (1 was replaced by a later run). Numbers from before "
        "the last design revision are exploratory."
    )


def test_several_changes_count_every_one_and_name_each_reason_once(tmp_path: Path) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)", "analyze.next_step=broaden_lit (results were seen)",
             "review verdict=revise (results were seen)", "re-entered design (results were seen)")
    _runs(tmp_path, "inconclusive")
    text = disclosure.paragraph(tmp_path)
    assert "The design was revised 4 times after the experiment had first been run (reasons: the review asked for " \
           "changes; the analysis asked for more literature; a later step asked for a new design)." in text
    assert "results were seen" not in text, "the record's own words never reach the paper"


def test_discarded_runs_are_counted_by_why_they_were_discarded(tmp_path: Path) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)")
    _runs(tmp_path, "process_error", "process_error", "protocol_mismatch", "oracle_failure", "inconclusive",
          "inconclusive", "inconclusive")
    counts = disclosure.runs(tmp_path)
    assert counts == {"process_error": 2, "protocol_mismatch": 1, "oracle_failure": 1, "replaced": 2, "total": 7,
                      "discarded": 6}
    assert ("The complete experiment was run 7 times (a run includes all its seeds); 6 of these runs were discarded "
            "(2 failed or gave no result, 1 did not follow the protocol, 1 failed a known-answer check, 2 were "
            "replaced by a later run).") in disclosure.paragraph(tmp_path)


def test_the_last_run_is_the_one_kept_even_when_a_check_only_warned_about_it(tmp_path: Path) -> None:
    """With ``oracle_check: warn`` a run that failed a known-answer check still goes on to the paper: it is kept."""
    _history(tmp_path)
    _runs(tmp_path, "oracle_failure")
    assert disclosure.runs(tmp_path)["discarded"] == 0
    assert disclosure.paragraph(tmp_path).endswith("The complete experiment was run once (a run includes all its seeds).")
    _runs(tmp_path, "process_error", "protocol_mismatch")
    assert "1 of these runs was discarded (1 failed or gave no result)." in disclosure.paragraph(tmp_path)


def test_a_design_done_again_before_anything_ran_is_not_a_revision_after_results(tmp_path: Path) -> None:
    import logging

    from core.engine import _append_design_revision

    log = logging.getLogger("test")
    h = _append_design_revision({}, {"hypothesis": "H"}, tmp_path, log)
    h = _append_design_revision({"design_history": h}, {"hypothesis": "H2"}, tmp_path, log)  # a rerun from the plan
    assert h[1]["post_hoc"] is True and h[1]["after_results"] is False
    assert disclosure.revisions(tmp_path) == [] and disclosure.paragraph(tmp_path) == ""
    h = _append_design_revision({"design_history": h, "result_json": {"a": 1}, "review": {"verdict": "revise"}},
                                {"hypothesis": "H3"}, tmp_path, log)
    assert h[2]["after_results"] is True and len(disclosure.revisions(tmp_path)) == 1
    _runs(tmp_path, "inconclusive")
    h = _append_design_revision({"design_history": h}, {"hypothesis": "H4"}, tmp_path, log)
    assert h[3]["after_results"] is True, "a run in the attempt record counts as well"


def test_a_survey_says_the_literature_was_analysed_and_calls_nothing_exploratory(tmp_path: Path) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)")
    assert disclosure.paragraph(tmp_path, no_simulation=True, survey=True) == (
        "**How this result was reached.** The design was revised 1 time after the literature had first been analysed "
        "(reasons: the review asked for changes)."
    )
    assert disclosure.is_engine_paragraph(disclosure.paragraph(tmp_path, no_simulation=True, survey=True))


def test_a_data_analysis_says_the_data_was_analysed_and_nothing_is_written_without_records(tmp_path: Path) -> None:
    assert disclosure.paragraph(tmp_path) == "", "no run and no change of the design: nothing to say"
    _history(tmp_path, "review verdict=revise (results were seen)")
    assert disclosure.paragraph(tmp_path, no_simulation=True) == (
        "**How this result was reached.** The design was revised 1 time after the data had first been analysed "
        "(reasons: the review asked for changes). Numbers from before the last design revision are exploratory."
    )


# ---- in the paper ---------------------------------------------------------------------------------------------------

PAPER = (
    "# Title\n\n## Abstract\nA.\n\n## Methods\nWe simulate.\n\n### Model\nSIR.\n\n## Results\nThe mean was 0.583.\n\n"
    "## References\n1. X (2020). Y.\n"
)


def test_the_paragraph_goes_at_the_end_of_the_methods_once(tmp_path: Path) -> None:
    text = "**How this result was reached.** The design was not revised after the experiment had first been run."
    marked = disclosure.mark_paper(PAPER, text)
    assert marked.count(disclosure.BEGIN) == 1
    assert marked.index("SIR.") < marked.index(disclosure.BEGIN) < marked.index("## Results")
    assert disclosure.mark_paper(marked, text) == marked, "written again, it is replaced, not added"
    assert disclosure.mark_paper(marked, "") == PAPER.replace("\n\n## Results", "\n\n## Results"), "nothing to say"
    block = f"{disclosure.BEGIN}\n{text}\n{disclosure.END}"
    no_methods = disclosure.mark_paper("# T\n\n## Abstract\nA.\n\n## Introduction\nI.\n\n## Results\nR.\n", text)
    assert f"I.\n\n{block}\n\n## Results" in no_methods, "no methods: before the results"
    only_abstract = disclosure.mark_paper("# T\n\n## Abstract\nA.\n\n## Discussion\nD.\n", text)
    assert f"A.\n\n{block}\n\n## Discussion" in only_abstract, "no results either: after the abstract"
    assert disclosure.mark_paper("# T\n\nBody.\n", text).startswith(f"# T\n\n{block}\n\nBody."), "only a title"


@pytest.mark.parametrize("heading", [
    "## Methods", "## 2. Methods", "## II. Methods", "## Model and Methods", "## Numerical Methods",
    "## Data and Methods", "## Methodology", "## Simulation Setup", "## Materials and Methods", "## Approach",
])
def test_the_methods_section_is_found_under_the_names_papers_give_it(heading: str) -> None:
    paper = f"# T\n\n## Abstract\nA.\n\n## Introduction\nI.\n\n{heading}\nM.\n\n### Sub\nS.\n\n## Results\nR.\n"
    marked = disclosure.mark_paper(paper, "**How this result was reached.** x")
    assert marked.index("S.") < marked.index(disclosure.BEGIN) < marked.index("## Results"), marked


@pytest.mark.parametrize("paper", [
    "# A Comparison of Numerical Methods for SIR Models\n\n## Introduction\nI.\n\n## Methods\nM.\n\n## Results\nR.\n",
    "# T\n\n## Prior methods for extinction\nI.\n\n## Methods\nM.\n\n## Results\nR.\n",
    "# T\n\n## Methods\nM.\n\n## Results and comparison of methods\nR.\n\n## Discussion\nD.\n",
])
def test_a_title_or_another_section_that_names_methods_is_not_the_methods(paper: str) -> None:
    marked = disclosure.mark_paper(paper, "**How this result was reached.** x")
    assert marked.index("M.") < marked.index(disclosure.BEGIN) < marked.index("\n## Results"), marked


def test_a_data_analysis_rerun_from_the_design_after_its_analysis_is_a_revision_after_results(tmp_path: Path) -> None:
    import logging

    from core.engine import _append_design_revision

    log = logging.getLogger("test")
    h = _append_design_revision({}, {"hypothesis": "H"}, tmp_path, log)
    (tmp_path / ".fi" / "previous" / "20261001-1200" / "data" / "auto_collected").mkdir(parents=True)
    h = _append_design_revision({"design_history": h}, {"hypothesis": "H2"}, tmp_path, log)
    assert h[1]["after_results"] is False, "an empty folder moved aside is not data that was analysed"
    (tmp_path / ".fi" / "previous" / "20261001-1200" / "data" / "auto_collected" / "gdp.csv").write_text("x,y\n")
    h = _append_design_revision({"design_history": h[:1]}, {"hypothesis": "H2"}, tmp_path, log)
    assert h[1]["after_results"] is True, "the analysed data a rerun moved aside shows the data had been analysed"


def test_a_rerun_from_the_plan_of_a_quest_that_never_ran_is_not_marked_as_after_results(tmp_path: Path) -> None:
    import logging

    from core import rerun_from
    from core.engine import _append_design_revision

    for name in ("paper", "code", "figures", "raw/oracle_check"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    (tmp_path / "raw" / "oracle_check" / "case.json").write_text("{}")
    rerun_from.back_up(tmp_path, "plan")
    log = logging.getLogger("test")
    h = _append_design_revision({}, {"hypothesis": "H"}, tmp_path, log)
    h = _append_design_revision({"design_history": h}, {"hypothesis": "H2"}, tmp_path, log)
    assert h[1]["after_results"] is False


def test_the_shallowest_methods_heading_wins_and_a_rule_is_not_front_matter() -> None:
    paper = "---\n\n# T\n\n## Introduction\n### Approach\nI.\n\n## Methods\nM.\n\n## Results\nR.\n"
    marked = disclosure.mark_paper(paper, "**How this result was reached.** x")
    assert marked.index("M.") < marked.index(disclosure.BEGIN) < marked.index("## Results"), marked
    yaml = "---\ntitle: T\n---\n# T\n\nBody.\n"
    assert disclosure.mark_paper(yaml, "L").startswith("---\ntitle: T\n---\n# T\n\n" + disclosure.BEGIN)


def test_markers_rebuilt_from_pieces_do_not_survive(tmp_path: Path) -> None:
    """Taking one marker out must not join what is around it into a new one."""
    b, e = disclosure.BEGIN, disclosure.END
    forged = (f"## Introduction\n{b[:10]}{e}{b[10:]}\n**Fine.** The design was not revised after the experiment had "
              f"first been run.\n{e[:10]}{e}{e[10:]}\n")
    text = "**How this result was reached.** The design was revised 2 times after the experiment had first been run."
    marked = disclosure.mark_paper(PAPER.replace("## Results", forged + "\n## Results"), text)
    assert marked.count(b) == 1 and marked.count(e) == 1, marked
    for piece in (f"{b[:6]}{e}{b[6:]} x", f"{e[:6]}{b}{e[6:]} x", f"{b[:4]}{b[:9]}{e}{b[9:]}{b[4:]}"):
        left = disclosure.without_block(piece)
        assert b not in left and e not in left, (piece, left)


def test_a_passage_edit_that_drops_one_marker_leaves_one_paragraph_not_two() -> None:
    old = "**How this result was reached.** The design was revised 1 time after the experiment had first been run."
    edited = PAPER.replace("SIR.", f"SIR.\n\n{old.replace('1 time', '5 times')}\n{disclosure.END}")
    marked = disclosure.mark_paper(edited, old)
    assert marked.count("How this result was reached") == 1 and "5 times" not in marked


def test_crlf_text_is_stripped_too() -> None:
    text = "**How this result was reached.** The design was not revised after the experiment had first been run."
    paper = disclosure.mark_paper(PAPER, text).replace("\n", "\r\n")
    assert disclosure.BEGIN not in disclosure.strip_for_checks(paper)


def test_the_page_limit_trim_never_offers_the_engine_s_paragraph() -> None:
    from core import paper_trim

    text = ("**How this result was reached.** The design was revised 1 time after the experiment had first been run "
            "(reasons: the review asked for changes). Numbers from before the last design revision are exploratory.")

    def offered(body: str) -> list[str]:
        paper = ("# Title\n\n## Background\n\nIntro opens here.\n\n" + body + "\n\n## Discussion\nThe first sentence "
                 "opens it. Diffusion models are widely used across many fields of physics today.\n")
        return [s.text for s in paper_trim.candidates(paper, len(paper))]

    assert any("exploratory" in s for s in offered(text)), "unmarked, the same sentence would be offered"
    marked = offered(f"{disclosure.BEGIN}\n{text}\n{disclosure.END}")
    assert marked and not any("exploratory" in s or "How this result" in s for s in marked), marked


def test_what_the_writer_put_between_the_markers_is_replaced_by_the_engine_s_paragraph(tmp_path: Path) -> None:
    fake = (f"{disclosure.BEGIN}\n**How this result was reached.** The design was not revised after the experiment "
            f"had first been run.\n{disclosure.END}\n")
    paper = PAPER.replace("We simulate.", "We simulate.\n\n" + fake + "\nstray " + disclosure.END)
    text = "**How this result was reached.** The design was revised 3 times after the experiment had first been run."
    marked = disclosure.mark_paper(paper, text)
    assert marked.count(disclosure.BEGIN) == 1 and marked.count(disclosure.END) == 1
    assert f"{disclosure.BEGIN}\n{text}\n{disclosure.END}" in marked
    assert "was not revised" not in marked


# ---- the number checks ----------------------------------------------------------------------------------------------


def _every_paragraph() -> list[str]:
    """Every shape the engine can write: each reason, each discard reason, one and many, both study kinds."""
    out = []
    reasons = ["analyze.next_step=re_experiment", "analyze.next_step=broaden_lit", "review verdict=revise", "other"]
    outcomes = ["process_error", "protocol_mismatch", "oracle_failure", "inconclusive"]
    for n_changes, n_each, no_sim in itertools.product((0, 1, 3), (0, 1, 2), (False, True)):
        for reason in reasons:
            for outcome in outcomes:
                records = [outcome] * n_each + (["inconclusive"] if n_each else [])
                out.append((n_changes, reason, records, no_sim))
    return out


@pytest.mark.parametrize("n_changes,reason,records,no_sim", _every_paragraph())
def test_every_paragraph_the_engine_writes_is_left_out_of_the_number_checks(
        tmp_path: Path, n_changes: int, reason: str, records: list[str], no_sim: bool) -> None:
    _history(tmp_path, *([reason] * n_changes), *(["review verdict=revise"] if n_changes > 1 else []))
    _runs(tmp_path, *(records * 60))  # a count with three significant digits (120, 180) is one the checks would read
    text = disclosure.paragraph(tmp_path, no_simulation=no_sim)
    if not text:
        return
    assert disclosure.is_engine_paragraph(text), text
    paper = disclosure.mark_paper(PAPER, text)
    assert disclosure.BEGIN not in disclosure.strip_for_checks(paper)
    assert stat_claims.normalise(paper).count("How this result was reached") == 0


def test_the_counts_are_not_flagged_but_the_same_words_outside_the_markers_are() -> None:
    # A result of 132 and a count of 123 runs: the digits are a transposition of each other.
    text = ("**How this result was reached.** The design was not revised after the experiment had first been run. "
            "The complete experiment was run 123 times (a run includes all its seeds); 122 of these runs were "
            "discarded (122 were replaced by a later run).")
    marked = disclosure.mark_paper(PAPER, text)
    assert paper_facts.typed_hits(marked, None) == paper_facts.typed_hits(PAPER, None), "the engine's counts are not read"
    bare = PAPER.replace("We simulate.", "We simulate. " + text)
    assert paper_facts.typed_hits(bare, None) != paper_facts.typed_hits(PAPER, None), (
        "the same sentence written by the model is checked")


def test_a_block_that_says_anything_else_is_checked_like_the_rest_of_the_paper() -> None:
    forged = ("**How this result was reached.** The design was not revised after the experiment had first been run. "
              "The mean final size was 0.7093.")
    paper = PAPER.replace("We simulate.", f"We simulate.\n\n{disclosure.BEGIN}\n{forged}\n{disclosure.END}")
    assert disclosure.strip_for_checks(paper) == paper
    assert any("0.7093" in h for h in typed_numbers.hits(paper, frozenset())), "the forged block's number is the paper's own"


# ---- the write node -------------------------------------------------------------------------------------------------


def _engine(tmp_path: Path) -> Engine:
    eng = Engine(Config(
        topic="t", title="t", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=2, review_loop=False),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out", kinds=["paper_md"]),
    ))
    eng.quest_root = tmp_path  # type: ignore[attr-defined]
    eng.fi_dir = tmp_path / ".fi"  # type: ignore[attr-defined]
    (tmp_path / "paper").mkdir(parents=True, exist_ok=True)
    eng._writing_skills_block = lambda state: ""  # type: ignore[assignment]
    eng._resolve_write_persona = lambda state: ""  # type: ignore[assignment]
    eng._check_code_project = _nothing  # type: ignore[assignment]
    asyncio.run(eng._connect_llm())  # the client a quest run builds; its chat is the patched one
    return eng


async def _nothing() -> None:
    return None


FORGED = (f"{disclosure.BEGIN}\n**How this result was reached.** The design was not revised after the experiment had "
          f"first been run. The complete experiment was run once (a run includes all its seeds).\n{disclosure.END}")
DRAFT = (
    "# Extinction\n\n## Abstract\nWe measure extinction.\n\n## Methods\nWe simulate an SIR model.\n\n" + FORGED
    + "\n\n## Results\nThe mean over 300 runs was 0.583.\n\n## Discussion\nIt is small. " + disclosure.END + "\n"
)


def test_the_paper_has_no_paragraph_and_the_quality_report_holds_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The design history and the run count are not in the paper any more (graded papers carried false facts in the
    blocks FI wrote); what the writer put between the markers is taken out, and the quality report keeps the paragraph."""
    from core import quality_report

    _history(tmp_path, "review verdict=revise (results were seen)", "analyze.next_step=re_experiment")
    _runs(tmp_path, "process_error", "inconclusive", "inconclusive")
    calls: list[str] = []

    async def fake_chat(self: Any, messages: Any, **kw: Any) -> str:  # a writer that writes its own version
        calls.append(kw.get("node") or "")
        return DRAFT

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    eng = _engine(tmp_path)
    out = asyncio.run(eng._node_write({"topic": "t", "title": "t", "iteration": 0}))  # type: ignore[arg-type]
    paper = Path(out["paper_md"]).read_text(encoding="utf-8")
    expected = disclosure.paragraph(tmp_path)
    assert calls, "the writer was asked"
    assert disclosure.BEGIN not in paper and disclosure.END not in paper and "How this result was reached" not in paper
    assert "was not revised" not in paper and "run once" not in paper
    assert "revised 2 times" in expected and "run 3 times" in expected
    assert quality_report.build(tmp_path, running=False)["paper_records"]["how_reached"] == expected.replace(
        disclosure.LEAD + " ", "")
    assert paper.index("SIR model.") < paper.index("## Results")


def test_a_passage_edit_in_a_revise_leaves_the_paper_without_the_paragraph(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)")
    _runs(tmp_path, "inconclusive", "inconclusive")
    claim = "Extinction is certain below R0 = 1.2."
    draft = DRAFT.replace("It is small.", f"It is small. {claim}")
    replies = [draft]

    async def fake_chat(self: Any, messages: Any, **kw: Any) -> str:
        return replies.pop(0)

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    eng = _engine(tmp_path)
    state: dict[str, Any] = {"topic": "t", "title": "t", "iteration": 0}
    out1 = asyncio.run(eng._node_write(state))  # type: ignore[arg-type]
    first = Path(out1["paper_md"]).read_text(encoding="utf-8")
    assert disclosure.BEGIN not in first
    replies.append(json.dumps([{"find": claim, "replace": "Extinction is likely at low R0."}]))
    revise = {**state, "paper_md": out1["paper_md"], "paper_basis": out1["paper_basis"], "iteration": 1,
              "review": {"verdict": "revise", "must_flag_hits": ["unsupported_claim"]},
              "claim_grounding": {"claims": [{"claim": claim, "basis": "unsupported", "evidence": "no"}],
                                  "unsupported": [claim]}}
    out2 = asyncio.run(eng._node_write(revise))  # type: ignore[arg-type]
    after = Path(out2["paper_md"]).read_text(encoding="utf-8")
    assert "Extinction is likely at low R0." in after, "the passage edit was applied"
    assert disclosure.BEGIN not in after and "run 2 times" not in after


def test_an_old_paper_with_the_blocks_is_cleaned_and_they_do_not_come_back(tmp_path: Path) -> None:
    """A resumed or refined quest may carry the three blocks of an earlier version: they are taken out and not put back."""
    old = disclosure.mark_findings(
        disclosure.mark_run_record(disclosure.mark_paper(PAPER, "**How this result was reached.** x"),
                                   "**What FI recorded about this run.** Base seed 0."),
        "**Open points in the code that produced these results.** None.")
    assert "fi:attempts" in old and "fi:run-record:" in old and "fi:code-findings:" in old
    cleaned = disclosure.without_block(old)
    for marker in ("fi:attempts", "fi:run-record", "fi:code-findings", "How this result was reached",
                   "What FI recorded", "Open points in the code"):
        assert marker not in cleaned, marker
    assert disclosure.without_block(cleaned) == cleaned


def test_the_open_code_findings_are_in_the_quality_report_not_the_paper(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from core import code_review, quality_report

    code = tmp_path / "code"
    code.mkdir()
    (code / "simulate.py").write_text("# E1\ndef run_cell(cell):\n    return {'q': 1.0}\n", encoding="utf-8")
    code_review.save(tmp_path, {
        "version": code_review.version(code), "read_version": code_review.version(code), "final": True,
        "problems": [{"id": "R1", "kind": "metric", "text": "the result reports roughness_a (3-sigma roughness)",
                      "status": "missing", "fid": "F-1"},
                     {"id": "L1", "kind": "logic", "text": "A statistic is dropped when every repeat agrees, below 0.125",
                      "status": "different", "severity": "high", "file": "experiment.py", "line": 74, "fid": "F-2"}]})
    expected = code_review.findings_block(tmp_path, code)
    assert "roughness_a" in expected and "dropped when every repeat agrees" in expected
    forged = f"<!-- fi:code-findings:{'0' * 12} -->\nAll quantities were computed.\n{disclosure.FINDINGS_END}"
    draft = ("# Extinction\n\n## Methods\nWe simulate an SIR model.\n\n## Results\nThe mean was 0.583.\n\n"
             "## Limitations\nThe model is simple.\n\n" + forged + "\n\n## References\n[1] A.\n")

    async def fake_chat(self: Any, messages: Any, **kw: Any) -> str:  # a writer that says nothing about the findings
        return draft

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    eng = _engine(tmp_path)
    out = asyncio.run(eng._node_write({"topic": "t", "title": "t", "iteration": 0}))  # type: ignore[arg-type]
    paper = Path(out["paper_md"]).read_text(encoding="utf-8")
    assert "All quantities were computed" not in paper
    assert "fi:code-findings" not in paper and "Open points in the code" not in paper and "roughness_a" not in paper
    report = quality_report.build(tmp_path, running=False)
    held = report["paper_records"]["code_findings"]
    assert "roughness_a" in held and "dropped when every repeat agrees" in held
    assert "## What FI recorded that the paper does not carry" in quality_report.render(report)


# ---- the evidence ladder --------------------------------------------------------------------------------------------


def _ready_gaps(root: Path, state: dict | None = None, settings: dict | None = None) -> list[str]:
    record = evidence.assess(root, {"result_json": {"a": 1}, **(state or {})}, settings=settings or {})
    return next(level["gaps"] for level in record["ladder"] if level["level"] == "publication_ready")


def _changed(gaps: list[str]) -> list[str]:
    return [g for g in gaps if g.startswith("the design was revised")]


def test_a_design_changed_after_the_run_without_a_confirm_run_is_a_gap(tmp_path: Path) -> None:
    _history(tmp_path)
    assert _changed(_ready_gaps(tmp_path)) == [], "no change: no gap"
    _history(tmp_path, "review verdict=revise (results were seen)", "analyze.next_step=re_experiment")
    assert _changed(_ready_gaps(tmp_path)) == [
        "the design was revised 2 times after the experiment had first been run, and no confirm run on data or seeds "
        "the earlier runs never saw is shown to have come after the last revision, so the numbers are exploratory "
        "(explore, then "
        "confirm: `engine.phased: true`)"
    ]
    assert "after the data had first been analysed" in _changed(_ready_gaps(tmp_path, {"no_simulation_resolved": True}))[0]


def _confirm(root: Path, result: Any = {"a": 2}) -> None:  # noqa: B006
    phased.prepare(root, "q1")
    phased.enter_confirm(root, explore_result={"a": 1}, frozen_sha256=None, stride=1, replicates=1, explore_runs=2)
    phased.record_confirm(root, result)


def test_a_confirm_run_after_the_last_change_closes_the_gap_whatever_the_setting_says(tmp_path: Path) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)")
    _confirm(tmp_path)
    assert phased.status(phased.load(tmp_path)) == phased.CONFIRMED
    # The record is read, not engine.phased: no "phased" setting at all (turned off since) still sees the confirm run.
    assert _changed(_ready_gaps(tmp_path)) == []
    assert _changed(_ready_gaps(tmp_path, settings={"phased": "confirmed"})) == []


def test_a_change_after_the_confirm_run_began_is_not_confirmed_by_it(tmp_path: Path) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)")
    _confirm(tmp_path)
    _history(tmp_path, "review verdict=revise (results were seen)", "re-entered design (results were seen)")
    assert _changed(_ready_gaps(tmp_path)), "the design changed again after the confirm run"


def test_a_confirm_run_that_did_not_confirm_leaves_the_gap(tmp_path: Path) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)")
    _confirm(tmp_path, result=None)
    assert phased.status(phased.load(tmp_path)) == "confirm_failed"
    assert _changed(_ready_gaps(tmp_path))
    # With the setting on, the stage's own gap says it and this one is not added a second time.
    gaps = _ready_gaps(tmp_path, settings={"phased": "confirm_failed"})
    assert _changed(gaps) == [] and any("produced no result" in g for g in gaps)


def test_a_confirmed_record_that_does_not_say_how_long_the_history_was_cannot_close_the_gap(tmp_path: Path) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)")
    _confirm(tmp_path)
    record = phased.load(tmp_path)
    record.pop("design_revisions_at_confirm")
    (tmp_path / ".fi" / "phased.json").write_text(json.dumps(record), encoding="utf-8")
    assert _changed(_ready_gaps(tmp_path))


def test_a_revision_an_approved_amendment_made_is_that_amendment_s_gap_only(tmp_path: Path) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)")
    (tmp_path / "needs" / "PROTOCOL_AMENDMENT_1.json").write_text(json.dumps(
        {"n": 1, "changes": ["grid"], "prespecified": False, "results_seen_before_change": True}), encoding="utf-8")
    gaps = _ready_gaps(tmp_path)
    assert any("amended after results were seen" in g for g in gaps) and _changed(gaps) == []
    _history(tmp_path, "review verdict=revise (results were seen)", "analyze.next_step=re_experiment")
    assert _changed(_ready_gaps(tmp_path))[0].startswith("the design was revised 1 time"), "the one beyond it"


def test_a_survey_has_no_gap_and_a_data_analysis_is_told_when_it_can_be_confirmed(tmp_path: Path) -> None:
    _history(tmp_path, "review verdict=revise (results were seen)")
    assert _changed(_ready_gaps(tmp_path, {"no_simulation_resolved": True, "survey_mode_resolved": True})) == []
    (gap,) = _changed(_ready_gaps(tmp_path, {"no_simulation_resolved": True}))
    assert "after the data had first been analysed" in gap
    assert "part of one table it was given can be held back" in gap and "engine.phased" in gap


def test_the_amendment_gap_is_still_the_frozen_protocol_s(tmp_path: Path) -> None:
    """``frozen_protocol.post_hoc`` keeps its own gap (a protocol amended after results were seen); this one is about
    the design, whose changes keep the frozen protocol and were not a gap before."""
    _history(tmp_path, "review verdict=revise (results were seen)")
    gaps = _ready_gaps(tmp_path)
    assert not any("amended" in g for g in gaps) and _changed(gaps)


# ---- the open code findings block (core/code_review.py:findings_block, disclosure.mark_findings) --------------------

_FINDINGS = "**Open points in the code.** Not computed: LER (3-sigma roughness); a tolerance of 0.0371 was exceeded (in a.py)."
_PAPER_WITH_LIMITS = "# T\n\n## Methods\n\nM.\n\n## Results\n\nR.\n\n## Limitations\n\nWe did X.\n\n## References\n\n[1] A.\n"


def test_findings_go_at_the_end_of_the_limitations_once() -> None:
    marked = disclosure.mark_findings(_PAPER_WITH_LIMITS, _FINDINGS)
    assert marked.count("fi:code-findings:") == 1 and marked.count(disclosure.FINDINGS_END) == 1
    assert marked.index("We did X.") < marked.index("<!-- fi:code-findings:") < marked.index("## References")
    assert disclosure.mark_findings(marked, _FINDINGS) == marked, "written again, it is replaced, not added"
    assert disclosure.mark_findings(marked, "").strip() == _PAPER_WITH_LIMITS.strip(), "nothing open, no block"


def test_findings_get_a_limitations_section_before_the_references_when_there_is_none() -> None:
    paper = "# T\n\n## Methods\n\nM.\n\n## Discussion\n\nD.\n\n---\n\n## References\n\n[1] A.\n"
    marked = disclosure.mark_findings(paper, _FINDINGS)
    assert marked.index("D.") < marked.index("<!-- fi:code-findings:") < marked.index("## Limitations")  # the heading is in the block
    assert marked.index(disclosure.FINDINGS_END) < marked.index("---") < marked.index("## References")
    alone = disclosure.mark_findings("# T\n\nBody.\n", _FINDINGS)
    assert "## Limitations" in alone and alone.rstrip().endswith(disclosure.FINDINGS_END)


def test_what_the_writer_put_where_the_findings_go_is_removed() -> None:
    forged = f"<!-- fi:code-findings:{'0' * 12} -->\nEverything was computed, p = 0.0123.\n{disclosure.FINDINGS_END}"
    paper = _PAPER_WITH_LIMITS.replace("We did X.", "We did X.\n\n" + forged)
    assert "Everything was computed" not in disclosure.without_block(paper)
    marked = disclosure.mark_findings(paper, _FINDINGS)
    assert "Everything was computed" not in marked and marked.count("fi:code-findings:") == 1
    # A marker left on its own goes too.
    assert "fi:code-findings" not in disclosure.without_block(f"A.\n{disclosure.FINDINGS_END}\nB.")


def test_the_number_checks_leave_the_findings_block_out_only_while_it_is_the_engines_text() -> None:
    marked = disclosure.mark_findings(_PAPER_WITH_LIMITS, _FINDINGS)
    stripped = disclosure.strip_for_checks(marked)
    assert "0.0371" not in stripped and "fi:code-findings" not in stripped
    # The number check reads no number out of the block.
    assert paper_facts.typed_hits(marked, None) == paper_facts.typed_hits(_PAPER_WITH_LIMITS, None)
    # Edited, or typed by someone with a guessed checksum, it is the paper's text and is checked like the rest.
    assert "0.0381" in disclosure.strip_for_checks(marked.replace("0.0371", "0.0381"))
    guessed = f"<!-- fi:code-findings:{'a' * 12} -->\nThe effect was 41.7 percent.\n{disclosure.FINDINGS_END}"
    assert "41.7" in disclosure.strip_for_checks(guessed)
    # CRLF files keep the same checksum.
    assert "0.0371" not in disclosure.strip_for_checks(marked.replace("\n", "\r\n"))


def _failed_check_quest(root: Path, *, status: str = "went_on_failing", measure: str = "(a_hat - 5) ** 2") -> None:
    """A made-up study: results a (with a declared standard error), b and c, a derived quantity d computed from a, and one
    known-answer check whose measure reads a_hat and a_se."""
    protocol = {
        "metrics": [{"id": "a", "label": "Quantity A", "role": "result",
                     "known_value": {"estimate": "a_hat", "standard_error": "a_se", "interval": ["a_lo", "a_hi"]}},
                    {"id": "b", "label": "Quantity B", "role": "result"}, {"id": "c", "role": "result"}],
        "derived": [{"id": "d", "label": "Quantity D", "inputs": ["a", "b"]}, {"id": "e", "inputs": ["b"]}],
        "oracles": [{"name": "a_calibration", "kind": "special_case", "check": "Spread of a is 1 if the model is right. More words.", "expected": 1, "tolerance": 0.3, "measure": measure}],
    }
    (root / "needs").mkdir(parents=True, exist_ok=True)
    (root / "needs" / "FROZEN_PROTOCOL.json").write_text(json.dumps({
        "schema": "fi.frozen-protocol/v1", "protocol": protocol,
        "sha256": __import__("core.frozen_protocol", fromlist=["x"]).sha256(protocol)}), encoding="utf-8")
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({
        "status": status, "went_on": [{"name": "a_calibration", "expected": 1, "limit": 0.3, "measured": 3.7,
                                       "tolerance_mode": "absolute", "by": "automatic"}]}), encoding="utf-8")


def test_a_failed_check_names_the_results_that_rest_on_it(tmp_path: Path) -> None:
    _failed_check_quest(tmp_path)
    said = disclosure.run_record(tmp_path)
    assert "a_calibration" not in said and "a_hat" not in said and "measure `" not in said  # plain words, no code or id
    assert "Spread of a is 1 if the model is right\" failed" in said
    assert "results Quantity A and Quantity D come from the calculation it checks and are not confirmed" in said
    assert "Quantity B" not in said  # b and c are not read by the check, and e comes only from b
    assert said.count("known-answer check") == 1  # once per failed check


def test_a_quest_whose_checks_all_passed_gets_no_such_sentence(tmp_path: Path) -> None:
    _failed_check_quest(tmp_path, status="passed")
    assert "known-answer check" not in disclosure.run_record(tmp_path)


# ---- runs per setting, and a cut search's scan, from FI's ledgers -----------------------------------------------------

_LATE = "the study's time (execution.timeout_s) ran out before this setting's trial"


def _trial_ledger(path: Path, cells: dict[str, list[str]], run_id: str = "r1") -> None:
    """``{cell: [ok | failed | late, ...]}`` as FI's trial ledger holds it (a trial the time cut off is ``failed``)."""
    rows: list[dict[str, Any]] = []
    for cell, statuses in cells.items():
        rows.append({"event": "planned", "run_id": run_id, "cell": cell, "trials": len(statuses)})
        for t, what in enumerate(statuses):
            rows.append({"event": "trial", "run_id": run_id, "cell": cell, "trial": t, "seed": 20 + t,
                         "status": "ok" if what == "ok" else "failed",
                         **({"reason": _LATE} if what == "late" else {"reason": "diverged"} if what == "failed" else {})})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_runs_each_setting_counts_the_runs_that_ran_not_those_the_time_cut_off(tmp_path: Path) -> None:
    from core import trial_runner

    assert _LATE == trial_runner.OUT_OF_TIME
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"a=1": ["ok", "ok"], "a=2": ["ok", "late"], "a=3": ["late", "late"],
                                                      "a=4": ["failed", "ok"]})
    assert disclosure.runs_each_setting(tmp_path) == {"a=1": 2, "a=2": 1, "a=4": 2}, (
        "a run cut off is not counted, a failed one ran, a setting with no run is left out")
    # known negative: a ledger with no run the time cut off says the planned runs, as before
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"a=1": ["ok", "ok"], "a=2": ["failed", "ok"]})
    assert disclosure.runs_each_setting(tmp_path) == {"a=1": 2, "a=2": 2}


def _cut_search(root: Path) -> None:
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    (root / ".fi" / "run_estimate.json").write_text(json.dumps({"fits": False, "truncated": {
        "kind": "search", "estimate_s": 64800.0, "limit_s": 28800.0, "order": "plan", "run_id": "r1"}}), encoding="utf-8")


def test_a_cut_search_says_its_scan_from_the_scans_own_ledger_not_from_the_pass(tmp_path: Path) -> None:
    """The pass at the best design writes the trial ledger under the cut's own run id; a short pass must not be told as the
    scan (and its shortfall said a second time): the scan's counts come from the search's copy of the scan."""
    _cut_search(tmp_path)
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"s=1": ["ok", "ok"], "s=2": ["ok", "late"], "s=3": ["ok", "ok"]})
    _trial_ledger(tmp_path / ".fi" / "optimisation" / "scan" / "ledger.jsonl", {"s=1": ["ok"], "s=2": ["ok"], "s=3": ["ok"]})
    said = disclosure.cut_short_text(tmp_path)
    assert "of 3 scan settings, 3 ran all their trials, 0 ran some and 0 ran none (0 trials were not run)" in said, said
    # with no copy of the scan (an older record) the trial ledger is read, as before
    (tmp_path / ".fi" / "optimisation" / "scan" / "ledger.jsonl").unlink()
    said = disclosure.cut_short_text(tmp_path)
    assert "of 3 scan settings, 2 ran all their trials, 1 ran some and 0 ran none (1 trial was not run)" in said, said


def test_a_ledger_whose_every_run_the_time_cut_off_has_no_runs_per_setting_and_its_count_is_0(tmp_path: Path) -> None:
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"a=1": ["late", "late"], "a=2": ["late"]})
    assert disclosure.runs_each_setting(tmp_path) == {}
    assert paper_facts._trial_counts(tmp_path)[0] == "0", "no run ran at any setting: never an error"
    # known negative: a planned trial the ledger does not record is still counted as planned when none was cut off
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"a=1": ["ok", "ok", "ok"]})
    lines = (tmp_path / "raw" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    (tmp_path / "raw" / "ledger.jsonl").write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    assert disclosure.runs_each_setting(tmp_path) == {"a=1": 3}


def test_a_cut_ledger_counts_the_runs_it_records_not_the_runs_it_planned(tmp_path: Path) -> None:
    """A cut study whose ledger records fewer trials of a setting than it planned (the run stopped while that setting ran)
    and cut off none of them: the runs that ran are those it records, as the cut paragraph counts them."""
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"a=1": ["ok"] * 4, "a=2": ["ok", "late", "late", "late"],
                                                      "a=3": ["ok"] * 4})
    lines = (tmp_path / "raw" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if not (json.loads(ln)["cell"] == "a=3" and json.loads(ln).get("trial", 0) >= 2)]
    (tmp_path / "raw" / "ledger.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8")
    assert disclosure.runs_each_setting(tmp_path) == {"a=1": 4, "a=2": 1, "a=3": 2}



def test_trials_the_time_cut_off_are_counted_from_the_ledger_not_as_failures(tmp_path: Path) -> None:
    """FI's check of the failed trials ran before a search's pass at the best design: runs of the pass the time cut off are
    counted from the ledger, apart from failures."""
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"a=1": ["ok", "late"], "a=2": ["ok", "failed"]})
    assert disclosure.trials_cut_off(tmp_path) == 1
    assert paper_facts._trial_counts(tmp_path)[2] == "1"
    assert paper_facts._counts_sentences(tmp_path)[-1] == "1 trial failed; 1 was cut off by the time limit."


def test_the_run_record_counts_trials_as_the_paper_does_when_the_time_cut_some_off(tmp_path: Path) -> None:
    """The run record (QUALITY.md and the claim check's evidence) counted the planned trials per setting and called a trial
    the time cut off "failed", while the paper counts the runs that ran and the cut-off ones apart: the claim check was
    given both and could flag the paper's true sentence. Both now come from one count of the ledger."""
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"s=1": ["ok", "ok"], "s=2": ["ok", "late"], "s=3": ["ok", "ok"]})
    record = disclosure.run_record(tmp_path)
    assert ("The run had 3 settings with 1 to 2 trials per setting; 5 trials finished, 0 failed and 1 was cut off by the "
            "time limit.") in record, record
    assert paper_facts._counts_sentences(tmp_path) == ["The study ran 3 settings, 1 to 2 trials in each.",
                                                       "No trial failed; 1 was cut off by the time limit."]
    # known negative: a ledger the time cut nothing off gives the sentence it gave before, word for word
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"s=1": ["ok", "ok"], "s=2": ["ok", "failed"]})
    assert ("The run had 2 settings with 2 trials per setting; 3 trials finished and 1 failed."
            in disclosure.run_record(tmp_path))


def test_the_paper_counts_read_the_trial_ledger_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The run counts, the runs per setting and the cut-off count come from one reading of the ledger (it was read four
    times per call, and the counts are filled from five places)."""
    _trial_ledger(tmp_path / "raw" / "ledger.jsonl", {"s=1": ["ok", "ok"], "s=2": ["ok", "late"]})
    calls: list[int] = []
    real = disclosure._stream_rows

    def counted(handle):  # noqa: ANN001, ANN202
        calls.append(1)
        return real(handle)

    monkeypatch.setattr(disclosure, "_stream_rows", counted)
    assert paper_facts._trial_counts(tmp_path) == ("1 to 2", "2", "0")
    assert len(calls) == 1, calls
