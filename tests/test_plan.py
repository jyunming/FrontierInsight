"""plan.md: the plan step, the design adopting it, the pause, and the rewrite on request."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import yaml

from core import plan
from core.config import (
    Config, EngineConfig, ExecutionConfig, KnowledgeConfig,
    OutputConfig, PausesConfig, ProviderConfig,
)
from core.engine import Engine

DESIGN: dict[str, Any] = {
    "hypothesis": "model-based OPC reduces EPE more than rule-based",
    "variables": {
        "independent": ["correction_strategy"],
        "dependent": ["epe", "cd_error"],
        "controls": ["seed"],
    },
    "method": "compare three strategies on synthetic clips",
    "expected_outcome": "model-based wins on EPE",
    "figures_planned": ["comparison.png"],
    "dependencies": ["numpy", "matplotlib"],
    "result_assertions": [
        {"path": "cd_nm", "min": 0.5, "max": 500, "unit": "nm", "reason": "a CD is positive"},
    ],
}

EXTRA = {
    "in_short": "We compare model-based and rule-based OPC on synthetic clips.",
    "literature": [
        {"source": "Mack 2011", "says": "EPE is the standard OPC figure of merit"},
        {"source": "Cobb 1998", "says": "model-based OPC tunes to a calibrated simulator"},
    ],
    "gap": "No source compares them at low k1 with an independent evaluator.",
    "success_criteria": ["model-based EPE is lower with a 95% CI that excludes zero"],
    "risks": ["the synthetic clips may be easier than real layouts"],
    "out_of_scope": ["real mask data"],
}


def _cfg(tmp_path: Path, **pauses: Any) -> Config:
    return Config(
        topic="OPC under low k1",
        title="opc",
        provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
        pauses=PausesConfig(**pauses),
    )


def _engine(tmp_path: Path, replies: list[str], **pauses: Any) -> Engine:
    eng = Engine(_cfg(tmp_path, **pauses))
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=replies)})()
    return eng


class Paused(Exception):
    """Stands in for LangGraph's GraphInterrupt."""


def _stop_at_pause(eng: Engine) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def fake(**kwargs: Any) -> None:
        seen.append(kwargs)
        raise Paused(kwargs["kind"])

    eng._pause_for_human = fake  # type: ignore[method-assign]
    return seen


def _plan_reply(design: dict[str, Any] = DESIGN, extra: dict[str, Any] | None = EXTRA) -> str:
    body = dict(design)
    if extra is not None:
        body["plan"] = extra
    return json.dumps(body)


def _prompt(call: Any) -> str:
    """The text the model was sent (the client is given a list of chat messages)."""
    return call.args[0][0]["content"]


def _audit_reply() -> str:
    return json.dumps({"objections_addressed": [
        {"check": "circular_evaluation", "fix": "an independent evaluator"},
    ]})


# --- the file --------------------------------------------------------------------


def test_render_then_parse_gives_back_the_design() -> None:
    text = plan.render("OPC under low k1", EXTRA, DESIGN, ["an independent evaluator"])
    parsed = plan.parse(text)
    assert parsed.error is None
    assert parsed.design == DESIGN
    for heading in ("In short", "What the literature says", "The gap this experiment addresses",
                    "Success criteria", "Risks", "What this quest will not do", "Checks already made"):
        assert f"## {heading}" in text
    assert "**Mack 2011**: EPE is the standard OPC figure of merit" in text


def test_a_design_with_unusual_characters_survives_the_round_trip() -> None:
    design = {**DESIGN, "hypothesis": "θ: a \"quoted\" value, 50% of 1e-3 — with: colons # and hashes",
              "method": "line one\nline two: still text"}
    assert plan.parse(plan.render("t", EXTRA, design)).design == design


def test_the_reader_can_edit_the_block_and_the_edit_is_what_parses() -> None:
    text = plan.render("t", EXTRA, DESIGN)
    edited = text.replace("model-based OPC reduces EPE more than rule-based",
                          "model-based OPC reduces CD error more than rule-based")
    assert plan.parse(edited).design["hypothesis"].endswith("CD error more than rule-based")


@pytest.mark.parametrize("bad, why", [
    ({"method": "x"}, "hypothesis"),
    ({"hypothesis": "h", "variables": ["a"]}, "variables"),
    ({"hypothesis": "h", "result_assertions": [{"min": 1}]}, "path"),
    ({"hypothesis": "h", "result_assertions": [{"path": "a", "min": 5, "max": 1}]}, "above"),
    ({"hypothesis": "h", "result_assertions": [{"path": "a", "min": "low"}]}, "number"),
    ({"hypothesis": "h", "method": ["a"]}, "method"),
])
def test_a_design_that_would_send_the_experiment_elsewhere_is_refused(bad: dict[str, Any], why: str) -> None:
    design, error = plan.normalize_design(bad)
    assert design is None
    assert why in (error or "")


def test_a_dependency_written_as_a_comma_string_is_accepted() -> None:
    design, error = plan.normalize_design({"hypothesis": "h", "dependencies": "numpy; scipy"})
    assert error is None
    assert design["dependencies"] == ["numpy", "scipy"]


def test_unreadable_blocks_say_what_is_wrong() -> None:
    assert "no `## The design" in plan.parse("# Plan\n\nnothing here\n").error
    no_fence = "## The design (used as written)\n\nhypothesis: x\n"
    assert "no fenced" in plan.parse(no_fence).error
    bad_yaml = "## The design (used as written)\n\n```yaml\nhypothesis: [unclosed\n```\n"
    assert "not valid YAML" in plan.parse(bad_yaml).error


def test_a_reply_wrapped_in_a_fence_is_unwrapped() -> None:
    inner = plan.render("t", EXTRA, DESIGN)
    assert plan.strip_outer_fence("```markdown\n" + inner + "```") == inner
    assert plan.strip_outer_fence(inner) == inner


def test_versions_are_kept_and_a_hand_edit_is_its_own_version(tmp_path: Path) -> None:
    root = tmp_path / "quest"
    text = plan.render("t", EXTRA, DESIGN)
    plan.record_version(root, text, by="model")
    assert plan.note_edit(root, text) is None
    edited = text.replace("a CD is positive", "a CD is positive and finite")
    assert plan.note_edit(root, edited)["by"] == "user"
    rows = plan.history(root)
    assert [r["by"] for r in rows] == ["model", "user"]
    assert (root / ".fi" / "plan_versions" / "plan.v2.md").read_text(encoding="utf-8") == edited
    assert plan.note_edit(root, edited) is None


# --- config ------------------------------------------------------------------------


def test_the_plan_pause_is_off_by_default_and_reads_an_unquoted_off() -> None:
    assert PausesConfig().plan == "off"
    assert PausesConfig.model_validate(yaml.safe_load("plan: off")).plan == "off"
    assert PausesConfig(plan="ask").plan == "ask"
    with pytest.raises(Exception):
        PausesConfig(plan="sometimes")  # type: ignore[arg-type]


# --- the plan step -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_plan_step_writes_plan_md_from_one_call_and_one_audit(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [_plan_reply(), _audit_reply()])
    patch = await eng._node_plan({"topic": "OPC", "iteration": 0})

    path = plan.plan_path(eng.quest_root)
    text = path.read_text(encoding="utf-8")
    assert plan.parse(text).design == DESIGN
    assert "We compare model-based and rule-based OPC" in text
    assert "an independent evaluator" in text  # the audit shows under Checks already made
    assert eng._client.chat.await_count == 2  # the design-and-plan call, then the audit: no extra call
    prompt = _prompt(eng._client.chat.await_args_list[0])
    assert "Also write the plan" in prompt
    # The mistakes four live kimi-k3 rounds kept making in their plans, said before the plan is written.
    for needle in ("A value used only to classify or summarise the same runs afterwards", "`[0, 99]` means two settings",
                   "a method of order p has an error of order h^p", "asymptotic regime", "compares the same quantity",
                   "must finish in seconds", "takes an absolute `tolerance`"):
        assert needle in prompt, needle
    assert patch["design_objections"][0]["check"] == "circular_evaluation"
    rows = plan.history(eng.quest_root)
    assert [r["by"] for r in rows] == ["model"]


@pytest.mark.asyncio
async def test_the_plan_steps_own_rationale_reaches_the_audit_trace_and_never_the_file(tmp_path: Path) -> None:
    """``plan`` asks the same design prompt as ``design`` (``_design_prompt`` + ``_PLAN_DIRECTIVE``) and can get the
    same ``rationale`` block back. Unlike ``design``, it writes straight to ``plan.md`` and never returns the design
    in its state patch, so ``_audit_claims`` (which strips ``design``'s rationale post-hoc) never sees it here —
    ``_node_plan`` calls the shared ``_pop_rationale_into_claims`` helper inline instead, before the block ever
    reaches ``plan.md`` or a person reading it under ``pauses.plan: ask``.

    Calling ``_node_plan`` directly (not through the ``_audited`` graph wrapper, as every test in this file does)
    means ``self._audit_node`` is never set, so the design_self_critique audit's own ``model_claim`` (a pre-existing,
    unrelated event — see ``core/engine.py`` around ``design_self_critique/``) carries no ``node`` field in this
    context; filtering on ``node == "plan"`` excludes it rather than tripping over a missing key."""
    from core import audit_log as al

    design_with_rationale = {
        **DESIGN,
        "rationale": {
            "assumptions": ["EPE is comparable across the three strategies"],
            "alternatives_considered": [{"option": "IoU metric", "decision": "rejected", "reason": "less standard in this literature"}],
        },
    }
    eng = _engine(tmp_path, [_plan_reply(design_with_rationale), _audit_reply()])
    await eng._node_plan({"topic": "OPC", "iteration": 0})

    text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    assert plan.parse(text).design == DESIGN, "rationale never reaches the persisted design block"
    claims = {
        (e["topic"]): e for e in al.read(eng.audit.path)
        if e["kind"] == "model_claim" and e.get("node") == "plan"
    }
    assert claims["assumption"]["claim"] == "EPE is comparable across the three strategies"
    assert claims["alternative"]["reason"] == "less standard in this literature"


@pytest.mark.asyncio
async def test_the_plan_step_does_not_stop_unless_asked(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [_plan_reply(), _audit_reply()])
    seen = _stop_at_pause(eng)
    await eng._node_plan({"topic": "OPC", "iteration": 0})
    assert seen == []


@pytest.mark.asyncio
async def test_with_the_pause_on_the_quest_stops_once_the_plan_is_written(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [_plan_reply(), _audit_reply()], plan="ask")
    seen = _stop_at_pause(eng)
    with pytest.raises(Paused):
        await eng._node_plan({"topic": "OPC", "iteration": 0})
    assert plan.plan_path(eng.quest_root).is_file()
    assert seen[0]["kind"] == "plan"
    assert seen[0]["interaction"] == "supply"
    assert "plan.md" in " ".join(seen[0]["steps"])
    assert "--revise-plan" in " ".join(seen[0]["steps"])


@pytest.mark.asyncio
async def test_a_resume_reads_the_edited_file_and_does_not_stop_again(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [_plan_reply(), _audit_reply()], plan="ask")
    _stop_at_pause(eng)
    with pytest.raises(Paused):
        await eng._node_plan({"topic": "OPC", "iteration": 0})
    path = plan.plan_path(eng.quest_root)
    path.write_text(path.read_text(encoding="utf-8").replace("compare three strategies", "compare four strategies"),
                    encoding="utf-8")
    eng._client.chat.reset_mock()
    seen = _stop_at_pause(eng)
    await eng._node_plan({"topic": "OPC", "iteration": 0})  # the resume runs the node again
    assert seen == []
    assert eng._client.chat.await_count == 0  # nothing is written over
    assert "four strategies" in path.read_text(encoding="utf-8")
    assert [r["by"] for r in plan.history(eng.quest_root)] == ["model", "user"]


@pytest.mark.asyncio
async def test_an_unreadable_plan_stops_the_quest_each_time_with_the_reason(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("## The design (used as written)\n\n```yaml\nhypothesis: [unclosed\n```\n", encoding="utf-8")
    for _ in range(2):  # a marker from the first stop must not let the second resume through
        seen = _stop_at_pause(eng)
        with pytest.raises(Paused):
            await eng._node_plan({"topic": "OPC", "iteration": 0})
        assert "not valid YAML" in " ".join(seen[0]["steps"])


@pytest.mark.asyncio
async def test_an_unusable_first_draft_leaves_no_plan_and_lets_design_draft_again(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [json.dumps({"method": "no hypothesis at all", "plan": EXTRA}), _audit_reply()])
    patch = await eng._node_plan({"topic": "OPC", "iteration": 0})
    assert patch == {}
    assert not plan.plan_path(eng.quest_root).exists()


@pytest.mark.asyncio
async def test_later_passes_and_analyze_mode_do_not_write_a_plan(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    assert await eng._node_plan({"topic": "OPC", "iteration": 1}) == {}
    assert not plan.plan_path(eng.quest_root).exists()
    eng.config.engine.analyze_local_first = True
    assert await eng._node_plan({"topic": "OPC", "iteration": 0}) == {}
    assert eng._client.chat.await_count == 0


@pytest.mark.asyncio
async def test_a_reply_with_no_plan_prose_still_gives_a_usable_file(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [_plan_reply(extra=None), _audit_reply()])
    await eng._node_plan({"topic": "OPC", "iteration": 0})
    text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    assert "(not written)" in text
    assert plan.parse(text).design == DESIGN


# --- the design adopts the plan --------------------------------------------------------


@pytest.mark.asyncio
async def test_design_uses_the_design_block_as_written_and_only_audits_it(tmp_path: Path) -> None:
    """The person's design runs as written. The model is asked one thing, the methodology audit of that design (no
    audit has seen it), and nothing it proposes is taken: its objections make the audit's receipt a fail instead."""
    proposal = {"objections_addressed": [{"objection": "too few runs"}],
                "amended_design": {**DESIGN, "method": "the audit's own method"}}
    eng = _engine(tmp_path, [json.dumps(proposal)])
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    edited = {**DESIGN, "hypothesis": "the person's own hypothesis", "method": "the person's own method"}
    path.write_text(plan.render("OPC", EXTRA, edited), encoding="utf-8")

    patch = await eng._node_design({"topic": "OPC", "iteration": 0})

    assert patch["design"] == edited
    assert eng._client.chat.await_count == 1 and "Design Self-Critique" in _prompt(eng._client.chat.await_args_list[0])
    receipt = json.loads((eng.quest_root / "needs" / "receipts" / "design_audit.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "fail" and "too few runs" in receipt["detail"]
    first = patch["design_history"][0]
    assert first["plan_sha256"] == plan.sha256(path.read_text(encoding="utf-8"))
    assert "plan.md" in first["reason"]


@pytest.mark.asyncio
async def test_design_without_a_plan_drafts_as_before_and_names_no_plan(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [json.dumps(DESIGN), json.dumps({})])
    patch = await eng._node_design({"topic": "OPC", "iteration": 0})
    assert patch["design"]["hypothesis"] == DESIGN["hypothesis"]
    assert "plan_sha256" not in patch["design_history"][0]
    assert "Also write the plan" not in _prompt(eng._client.chat.await_args_list[0])


@pytest.mark.asyncio
async def test_a_later_pass_redesigns_from_the_review_not_from_the_plan(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [json.dumps({**DESIGN, "hypothesis": "revised after the results"}), json.dumps({})])
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.render("OPC", EXTRA, DESIGN), encoding="utf-8")
    patch = await eng._node_design({"topic": "OPC", "iteration": 1, "review": {"verdict": "revise"}})
    assert patch["design"]["hypothesis"] == "revised after the results"
    assert "plan_sha256" not in patch["design_history"][-1]


@pytest.mark.asyncio
async def test_a_plan_rewritten_to_fit_the_time_is_the_next_design(tmp_path: Path) -> None:
    """A study too long to run had plan.md rewritten by the plan's model to fit the time FI measured: the design node
    reads that plan again instead of drafting a new design, and the next pass is drafted as before."""
    eng = _engine(tmp_path, [json.dumps({})] * 4)
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    smaller = {**DESIGN, "method": "the same study with fewer settings"}
    path.write_text(plan.render("a test topic", EXTRA, smaller), encoding="utf-8")
    state = {"topic": "a test topic", "iteration": 0, "design": DESIGN, "design_from_plan": True}
    patch = await eng._node_design(state)
    assert patch["design"] == smaller and patch["design_from_plan"] is False
    assert patch["design_history"][-1]["plan_sha256"] == plan.sha256(path.read_text(encoding="utf-8"))
    # The plan's design is read and audited, as at the first pass; no design is drafted.
    assert not any("**Experiment Design** stage" in _prompt(c) for c in eng._client.chat.await_args_list)
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=[json.dumps({**DESIGN, "hypothesis": "drafted"}),
                                                                    json.dumps({})])})()
    later = await eng._node_design({**state, **patch, "iteration": 1})
    assert later["design"]["hypothesis"] == "drafted"


@pytest.mark.asyncio
async def test_an_unreadable_plan_at_design_falls_back_to_drafting(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [json.dumps(DESIGN), json.dumps({})])
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not a plan", encoding="utf-8")
    patch = await eng._node_design({"topic": "OPC", "iteration": 0})
    assert patch["design"]["hypothesis"] == DESIGN["hypothesis"]


# --- asking for a change --------------------------------------------------------------


def _existing_plan(eng: Engine) -> Path:
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = plan.render("OPC", EXTRA, DESIGN)
    path.write_text(text, encoding="utf-8")
    plan.record_version(eng.quest_root, text, by="model")
    return path


@pytest.mark.asyncio
async def test_a_request_rewrites_the_file_and_keeps_the_old_version(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    revised = plan.render("OPC", EXTRA, {**DESIGN, "hypothesis": "model-based OPC reduces CD error"})
    eng._client = type("Stub", (), {"chat": AsyncMock(return_value="```markdown\n" + revised + "```")})()

    out = await eng.revise_plan("use CD error, not EPE")

    assert out["version"] == 2
    assert plan.parse(path.read_text(encoding="utf-8")).design["hypothesis"] == "model-based OPC reduces CD error"
    rows = plan.history(eng.quest_root)
    assert [r["by"] for r in rows] == ["model", "request"]
    assert rows[1]["note"] == "use CD error, not EPE"
    assert "EPE more than rule-based" in (eng.quest_root / ".fi" / "plan_versions" / "plan.v1.md").read_text(encoding="utf-8")
    prompt = _prompt(eng._client.chat.await_args_list[0])
    assert "use CD error, not EPE" in prompt and "In short" in prompt


@pytest.mark.asyncio
async def test_a_request_that_breaks_the_design_block_is_retried_then_refused_and_changes_nothing(
    tmp_path: Path,
) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    before = path.read_text(encoding="utf-8")
    eng._client = type("Stub", (), {"chat": AsyncMock(return_value="# Plan\n\nI could not do that.\n")})()
    with pytest.raises(ValueError, match="unchanged"):
        await eng.revise_plan("make it better")
    assert eng._client.chat.await_count == 2
    assert "could not be used" in _prompt(eng._client.chat.await_args_list[1])
    assert path.read_text(encoding="utf-8") == before
    assert len(plan.history(eng.quest_root)) == 1


@pytest.mark.asyncio
async def test_a_second_try_that_works_is_used(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    good = plan.render("OPC", EXTRA, {**DESIGN, "method": "a better method"})
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=["oops", good])})()
    await eng.revise_plan("better method")
    assert plan.parse(path.read_text(encoding="utf-8")).design["method"] == "a better method"


# A real rewrite (claude haiku, 2026-10-03) whose design block was not valid YAML: a value running over several lines
# had `: ` on one of them. Twice; each whole-file answer cost ~30k characters and the plan was left unchanged.
_BROKEN_METHOD = ("method: compare three strategies\n  on synthetic clips. Plot with\n"
                  "  Matplotlib: one panel per strategy")
_METHOD_AS_MEANT = "compare three strategies on synthetic clips. Plot with Matplotlib: one panel per strategy"


def _with_broken_method(text: str) -> str:
    out = text.replace("method: compare three strategies on synthetic clips", _BROKEN_METHOD)
    assert out != text
    return out


def test_a_value_with_a_colon_on_a_line_it_runs_on_to_is_repaired_as_the_same_text() -> None:
    block = plan.design_block(_with_broken_method(plan.render("OPC", EXTRA, DESIGN)))[2]
    problem = plan.yaml_problem(block)
    assert problem is not None and problem["line"] is not None and problem["column"] is not None
    assert "mapping values are not allowed" in problem["problem"]
    assert any(line.startswith(">") and "Matplotlib:" in line for line in problem["lines"])
    fixed, notes = plan.repair_block(block)
    assert fixed is not None and notes and "`method`" in notes[0]
    assert yaml.safe_load(fixed)["method"] == _METHOD_AS_MEANT
    # Everything else is read as it was written.
    assert {k: v for k, v in yaml.safe_load(fixed).items() if k != "method"} == {
        k: v for k, v in yaml.safe_load(plan.design_block(plan.render("OPC", EXTRA, DESIGN))[2]).items() if k != "method"}


def test_a_colon_at_the_end_of_a_list_items_value_is_repaired_and_a_comment_is_not_guessed_at() -> None:
    block = ("oracles:\n  - name: two_steps\n    check: Two steps by hand. Step 1:\n      x1 = 1. Step 2: x2 = 0.75.\n"
             "    expected: 0.75\n")
    fixed, _notes = plan.repair_block(block)
    assert fixed is not None
    assert yaml.safe_load(fixed)["oracles"][0] == {"name": "two_steps", "check": "Two steps by hand. Step 1: x1 = 1. "
                                                   "Step 2: x2 = 0.75.", "expected": 0.75}
    # A ` #` would be a comment in the value as written and text in a folded block: not repaired.
    assert plan.repair_block("a: one\n  two: three # note\n") == (None, [])
    # Indentation made only of tabs is written with spaces; a mix is not guessed at.
    assert yaml.safe_load(plan.repair_block("a:\n\tb: 1\n\tc: 2\n")[0]) == {"a": {"b": 1, "c": 2}}
    assert plan.repair_block("a:\n\tb: 1\n  c: 2\n") == (None, [])


@pytest.mark.parametrize("block", [
    # A key indented one level too far is not text the value above runs on to.
    "oracles:\n  - name: norm\n    check: sum of S\n    expected: 1.0\n      tolerance: 1.0e-08\n",
    "expected: 0.75\n  tolerance: 1e-6\n",
    "method: foo\n  sub:\n    a: 1\n",
    # Two keys run onto one line.
    "oracles:\n  - name: norm\n    check: sum of S expected: 2.0\n    tolerance: 1.0e-08\n",
    # Keys not written in snake_case (a grid axis), holding a number or nothing.
    "variables:\n  N: 100\n    T: 5\n",
    "expected: 1.0\n      relTol: 1e-8\n",
    "method: m\n  max-iter: 5\n",
    "grid:\n  N: 100 T: 5\n",
])
def test_a_key_is_never_folded_into_the_value_before_it(block: str) -> None:
    assert plan.repair_block(block) == (None, [])


def test_an_unfenced_corrected_block_is_used_only_when_it_starts_with_a_key() -> None:
    assert plan.block_from_reply("hypothesis: h\nmethod: m") == "hypothesis: h\nmethod: m"
    assert plan.block_from_reply("Here is the corrected block:\n\nhypothesis: h") is None
    assert plan.block_from_reply("Sure.\n```yaml\nhypothesis: h\n```") == "hypothesis: h"


@pytest.mark.asyncio
async def test_a_broken_design_block_that_can_be_repaired_costs_no_second_call(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    eng._client = type("Stub", (), {"chat": AsyncMock(return_value=_with_broken_method(path.read_text(encoding="utf-8")))})()
    await eng.revise_plan("say how the results are plotted")
    assert eng._client.chat.await_count == 1
    assert plan.parse(path.read_text(encoding="utf-8")).design["method"] == _METHOD_AS_MEANT


@pytest.mark.asyncio
async def test_a_broken_design_block_is_asked_for_once_alone_with_where_it_breaks(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    revised = plan.render("OPC", EXTRA, {**DESIGN, "method": "a better method"}).replace(
        "# Plan", "# Plan\n\nA sentence the rewrite added.", 1)
    good_block = plan.design_block(revised)[2]
    # An unclosed quote: no repair can say where it was meant to end.
    broken = revised.replace("method: a better method", "method: 'a better method")
    assert plan.parse(broken).design is None and plan.repair_design(broken) == (None, [])
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=[broken, "```yaml\n" + good_block + "\n```"])})()

    await eng.revise_plan("better method")

    assert eng._client.chat.await_count == 2
    ask = _prompt(eng._client.chat.await_args_list[1])
    assert "Where: line" in ask and "column" in ask and "The YAML parser says:" in ask
    assert "Return ONLY the corrected block" in ask and "method: 'a better method" in ask
    assert "In short" not in ask and "What the person asked for" not in ask, "only the block is sent, not the plan"
    text = path.read_text(encoding="utf-8")
    assert plan.parse(text).design["method"] == "a better method"
    assert "A sentence the rewrite added." in text, "the rest of the rewrite is kept"


@pytest.mark.asyncio
async def test_a_valid_yaml_block_that_is_not_a_usable_design_gets_the_whole_file_retry(tmp_path: Path) -> None:
    # A missing hypothesis is fixed from the plan and the request, which the block alone does not carry.
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    no_hypothesis = path.read_text(encoding="utf-8").replace(f"hypothesis: {DESIGN['hypothesis']}\n", "")
    assert plan.parse(no_hypothesis).design is None and plan.yaml_problem(plan.design_block(no_hypothesis)[2]) is None
    good = plan.render("OPC", EXTRA, {**DESIGN, "method": "a better method"})
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=[no_hypothesis, good])})()
    await eng.revise_plan("better method")
    assert eng._client.chat.await_count == 2
    second = _prompt(eng._client.chat.await_args_list[1])
    assert "could not be used" in second and "Return the whole file again" in second
    assert plan.parse(path.read_text(encoding="utf-8")).design["method"] == "a better method"


@pytest.mark.asyncio
async def test_a_broken_block_that_once_repaired_is_still_not_a_design_gets_the_whole_file_retry(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    broken = _with_broken_method(path.read_text(encoding="utf-8")).replace(f"hypothesis: {DESIGN['hypothesis']}\n", "")
    good = plan.render("OPC", EXTRA, {**DESIGN, "method": "a better method"})
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=[broken, good])})()
    await eng.revise_plan("better method")
    assert eng._client.chat.await_count == 2
    assert "Return the whole file again" in _prompt(eng._client.chat.await_args_list[1])
    assert plan.parse(path.read_text(encoding="utf-8")).design["method"] == "a better method"


@pytest.mark.asyncio
async def test_a_block_still_broken_when_asked_alone_stops_with_the_reason_and_no_more_calls(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    before = path.read_text(encoding="utf-8")
    broken = before.replace("method: compare three strategies on synthetic clips", "method: 'compare")
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=[broken, "```yaml\nmethod: 'still open\n```"])})()
    with pytest.raises(ValueError, match="not valid YAML.*asked once for the corrected block alone.*unchanged"):
        await eng.revise_plan("make it better")
    assert eng._client.chat.await_count == 2
    assert path.read_text(encoding="utf-8") == before
    assert len(plan.history(eng.quest_root)) == 1


@pytest.mark.asyncio
async def test_a_request_needs_words_and_a_plan(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    with pytest.raises(ValueError):
        await eng.revise_plan("   ")
    with pytest.raises(FileNotFoundError):
        await eng.revise_plan("change it")


@pytest.mark.asyncio
async def test_a_hand_edit_before_a_request_is_kept_as_its_own_version(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    path.write_text(path.read_text(encoding="utf-8").replace("a CD is positive", "a CD is finite"), encoding="utf-8")
    good = plan.render("OPC", EXTRA, {**DESIGN, "method": "changed"})
    eng._client = type("Stub", (), {"chat": AsyncMock(return_value=good)})()
    await eng.revise_plan("change the method")
    assert [r["by"] for r in plan.history(eng.quest_root)] == ["model", "user", "request"]


@pytest.mark.asyncio
async def test_a_design_already_in_state_is_never_replaced_by_the_plan(tmp_path: Path) -> None:
    """Even at iteration 0: a re-entry after results (the analysis asked for a new experiment) must draft
    from the diagnosis, not re-adopt the plan and run the same design again."""
    eng = _engine(tmp_path, [json.dumps({**DESIGN, "hypothesis": "redesigned after the diagnosis"}),
                             json.dumps({"objections_addressed": []})])
    path = plan.plan_path(eng.quest_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.render("OPC", EXTRA, DESIGN), encoding="utf-8")
    state = {
        "topic": "OPC", "iteration": 0, "design": DESIGN,
        "analysis": {"next_step": "re_experiment", "summary": "units were wrong", "key_findings": []},
    }
    patch = await eng._node_design(state)
    assert patch["design"]["hypothesis"] == "redesigned after the diagnosis"
    assert eng._client.chat.await_count == 2



@pytest.mark.asyncio
async def test_the_one_shot_rewrite_builds_no_knowledge_layer_and_says_what_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """``--revise-plan`` is one model call on a markdown file: it must not load the knowledge layer (the embedding
    model and indexes) for it, and it reports the new version and the way on."""
    import launch
    from core.provider import ProxySupervisor

    built: list[bool] = []

    class _Knowledge:
        def __init__(self, cfg: Any) -> None:
            built.append(bool(cfg.enabled))

    monkeypatch.setattr("core.engine.Knowledge", _Knowledge)
    cfg = _cfg(tmp_path)
    cfg.knowledge = cfg.knowledge.model_copy(update={"enabled": True})
    quest_id = "1700000000-opc-abcdef"
    quest = cfg.output.output_dir / quest_id
    quest.mkdir(parents=True)
    text = plan.render("OPC", EXTRA, DESIGN)
    plan.plan_path(quest).write_text(text, encoding="utf-8")
    plan.record_version(quest, text, by="model")
    revised = plan.render("OPC", EXTRA, {**DESIGN, "method": "a changed method"})

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        return revised

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)

    rc = await launch._revise_plan_once(cfg, quest_id, "change the method", supervisor=ProxySupervisor())

    assert rc == 0
    assert built == [False], "the knowledge layer was built for a one-line rewrite"
    assert plan.parse(plan.plan_path(quest).read_text(encoding="utf-8")).design["method"] == "a changed method"
    out = capsys.readouterr().out
    assert "plan revised (version 2)" in out and f"--resume {quest_id}" in out


@pytest.mark.asyncio
async def test_the_one_shot_rewrite_says_why_it_could_not(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    import launch
    from core.provider import ProxySupervisor

    cfg = _cfg(tmp_path)
    (cfg.output.output_dir / "1700000000-opc-abcdef").mkdir(parents=True)
    rc = await launch._revise_plan_once(cfg, "1700000000-opc-abcdef", "anything", supervisor=ProxySupervisor())
    assert rc == 1
    assert "has no plan.md yet" in capsys.readouterr().err


# --- a real model's protocol is repaired key by key, not refused whole ----------------------------------------------------


def test_a_protocol_key_that_cannot_be_checked_is_left_out_with_a_note_and_the_rest_is_kept() -> None:
    fixed, notes = plan.repair_protocol({
        "grid": {"R0": [1.5, 3.0]}, "runs_per_setting": 300,
        "thresholds": {"major outbreak": "more than 20% of the population"}, "ci_method": "Wilson",
    })
    assert fixed == {"grid": {"R0": [1.5, 3.0]}, "runs_per_setting": 300, "ci_method": "Wilson"}
    assert len(notes) == 1 and "`protocol.thresholds` was left out" in notes[0] and "must map each name to a number" in notes[0]


def test_a_threshold_written_as_a_product_with_a_setting_is_told_how_to_write_it() -> None:
    read = plan.read_protocol({"grid": {"capacity": [100, 1000]}, "runs_per_setting": 300,
                               "thresholds": {"overload": "0.05 * capacity", "peak": 0.1}})
    said = str(read.faults)
    assert "is not one number" in said and "the number it multiplies the setting by" in said


def test_several_bad_keys_are_each_left_out_and_a_good_protocol_is_untouched() -> None:
    fixed, notes = plan.repair_protocol({"grid": {"R0": []}, "runs_per_setting": 2.5, "seed_policy": "independent"})
    assert fixed == {"seed_policy": "independent"} and len(notes) == 2
    good = {"grid": {"R0": [1.5]}, "runs_per_setting": 10}
    assert plan.repair_protocol(good) == (good, [])
    assert plan.repair_protocol("nope")[0] is None


@pytest.mark.asyncio
async def test_a_plan_whose_protocol_has_one_unusable_key_is_still_written_and_says_which(tmp_path: Path) -> None:
    bad = {**DESIGN, "protocol": {"runs_per_setting": 300, "thresholds": ["a", "b"]}}
    eng = _engine(tmp_path, [_plan_reply(bad), _audit_reply()])
    await eng._node_plan({"topic": "OPC", "iteration": 0})
    text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    written = plan.parse(text).design
    assert written["protocol"] == {"runs_per_setting": 300}
    assert "`protocol.thresholds` was left out of the plan" in text
    # The design, the audit, and one more question for the checks of correctness the draft did not name; the design itself
    # was not drafted again.
    prompts = [c.args[0][-1]["content"] for c in eng._client.chat.await_args_list]
    assert len(prompts) == 3 and prompts[2].lstrip().startswith("# Correctness Criteria"), "the design was not drafted again"


def test_a_grid_axis_may_be_names_but_not_a_mix_or_a_bool() -> None:
    ok, why = plan.normalize_protocol({"grid": {"method": ["euler", " rk4 "], "dt": [0.1, 0.01]}})
    assert why is None and ok["grid"] == {"method": ["euler", "rk4"], "dt": [0.1, 0.01]}
    single, why = plan.normalize_protocol({"grid": {"method": "euler"}})
    assert why is None and single["grid"] == {"method": ["euler"]}
    for bad in (["euler", [1, 2]], [True, False], [], [""]):
        got, why = plan.normalize_protocol({"grid": {"method": bad}})
        assert got is None and "protocol.grid.method" in why
    mixed, why = plan.normalize_protocol({"grid": {"method": ["euler", 2]}})  # names and a number: refused, with how to write it
    assert mixed is None and "mixes names and numbers" in why


def test_a_grid_that_cannot_be_read_is_reported_in_plain_words() -> None:
    out, notes = plan.repair_protocol({"grid": {"method": ["euler", [1, 2]]}, "runs_per_setting": 3})
    assert "grid" not in out and len(notes) == 1
    assert "no settings to vary yet" in notes[0] and "FI asks the plan's model to write them" in notes[0]
    assert "[euler, rk4]" not in notes[0] and "in the protocol of this plan" not in notes[0], "a person is not asked to write it"


# A block that two colons on one line break: no repair can tell where the value was meant to end.
_TWO_COLONS = "method: compare three strategies: on synthetic clips: then plot"


def _with_two_colons(text: str, method: str = "compare three strategies on synthetic clips") -> str:
    out = text.replace(f"method: {method}", _TWO_COLONS)
    assert out != text
    return out


@pytest.mark.asyncio
async def test_a_block_that_is_not_valid_yaml_on_the_second_answer_is_sent_back_once_alone(tmp_path: Path) -> None:
    """A live rewrite of a long plan: the first answer had no usable design (nothing was said why), the second was not
    valid YAML, and FI stopped because the block alone was only ever asked for after the first answer."""
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    before = path.read_text(encoding="utf-8")
    no_hypothesis = before.replace(f"hypothesis: {DESIGN['hypothesis']}\n", "")
    revised = plan.render("Fins", EXTRA, {**DESIGN, "method": "a better method"})
    good_block = plan.design_block(revised)[2]
    broken = _with_two_colons(revised, "a better method")
    assert plan.parse(broken).design is None and plan.repair_design(broken) == (None, [])
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=[no_hypothesis, broken, "```yaml\n" + good_block + "\n```"])})()

    await eng.revise_plan("better method")

    assert eng._client.chat.await_count == 3
    ask = _prompt(eng._client.chat.await_args_list[2])
    assert "Where: line" in ask and "The YAML parser says: mapping values are not allowed here" in ask
    assert "Return ONLY the corrected block" in ask and "In short" not in ask, "the block alone, not the plan"
    assert plan.parse(path.read_text(encoding="utf-8")).design["method"] == "a better method"


@pytest.mark.asyncio
async def test_the_block_is_asked_for_alone_at_most_once_in_all(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    before = path.read_text(encoding="utf-8")
    broken = _with_two_colons(before)
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=[broken, "```yaml\nmethod: 'still open\n```"])})()
    with pytest.raises(ValueError, match="asked once for the corrected block alone"):
        await eng.revise_plan("make it better")
    assert eng._client.chat.await_count == 2
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.asyncio
async def test_a_known_good_rewrite_costs_one_call_and_every_answer_is_kept(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    path = _existing_plan(eng)
    good = plan.render("Fins", EXTRA, {**DESIGN, "method": "a better method"})
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=[good])})()
    await eng.revise_plan("better method")
    assert eng._client.chat.await_count == 1
    assert plan.parse(path.read_text(encoding="utf-8")).design["method"] == "a better method"
    kept = sorted((eng.fi_dir / "plan_answers").glob("*.txt"))
    assert [f.read_text(encoding="utf-8") for f in kept] == [good], "the whole answer is kept, not its first 60,000 characters"


@pytest.mark.asyncio
async def test_each_raw_answer_of_a_rewrite_is_kept_and_the_reason_for_a_retry_is_logged(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    _existing_plan(eng)
    no_hypothesis = plan.render("Fins", EXTRA, DESIGN).replace(f"hypothesis: {DESIGN['hypothesis']}\n", "")
    good = plan.render("Fins", EXTRA, {**DESIGN, "method": "a better method"})
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=[no_hypothesis, good])})()
    await eng.revise_plan("better method")
    kept = [f.read_text(encoding="utf-8") for f in sorted((eng.fi_dir / "plan_answers").glob("*.txt"))]
    assert kept == [no_hypothesis, good]
    said = (eng.fi_dir / "run.log").read_text(encoding="utf-8")
    assert "it is valid YAML but not a usable design, so the block alone is not asked for" in said


@pytest.mark.asyncio
async def test_a_largest_the_plan_declares_reaches_plan_md_as_written(tmp_path: Path) -> None:
    """A metric of kind `largest` with `over` passes the plan step (the draft, its audit, the reading of the protocol)
    and is in the plan file as the model wrote it, with no part left out."""
    peak = {"id": "peak_load", "kind": "largest", "over": ["design"], "select_by": "peak_load_screen",
            "estimand": "the largest load any tried beam carries", "unit": "a beam"}
    share = {"id": "share_failed", "kind": "proportion", "estimand": "P(a beam fails)", "unit": "a beam"}
    design = {"hypothesis": "a deeper beam carries a larger load", "method": "try several beam shapes per span",
              "expected_outcome": "the peak load grows with depth",
              "protocol": {"grid": {"span_m": [2, 4]}, "runs_per_setting": 20, "metrics": [peak, share]}}
    eng = _engine(tmp_path, [_plan_reply(design), _audit_reply()])
    await eng._node_plan({"topic": "beam loads", "iteration": 0})
    written = plan.parse(plan.plan_path(eng.quest_root).read_text(encoding="utf-8")).design
    assert written is not None and written["protocol"]["metrics"] == [peak, share]


def test_a_rounded_fraction_of_the_plan_is_the_fraction_itself():
    from core import plan as plan_mod

    protocol = {"thresholds": {"share": 0.6667, "level": 0.05, "seventh": 0.1429}, "constants": {"n": 3, "part": 0.33333, "c": 0.667, "steps": [0.3333]}}
    got, notes = plan_mod.with_exact_fractions(protocol)
    assert got["thresholds"] == {"share": 2 / 3, "level": 0.05, "seventh": 1 / 7}
    assert got["constants"] == {"n": 3, "part": 1 / 3, "c": 0.667, "steps": [0.3333]}
    assert not 20 < 30 * got["thresholds"]["share"] and 20 < 30 * protocol["thresholds"]["share"]
    assert len(notes) == 3 and plan_mod.with_exact_fractions(got) == (got, [])
