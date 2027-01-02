"""Rerunning a quest from a chosen step (core/rerun_from.py, ``--resume <id> --from <step>``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import rerun_from
from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
from core.engine import Engine
from tests.test_engine_smoke import _FAKE_EXPERIMENT_CODE, _classify, _fake_response_for


def test_step_names_are_plain_and_the_node_names_work_too() -> None:
    assert rerun_from.resolve("writing") == "writing" and rerun_from.resolve("write") == "writing"
    assert rerun_from.resolve("Code") == "code" and rerun_from.resolve("execute") == "run"
    assert rerun_from.resolve("design") == "design" and rerun_from.resolve("") is None
    assert rerun_from.resolve("clarify") is None and rerun_from.resolve("human_feedback") is None
    assert rerun_from.choices() == "literature, plan, design, skills, code, run, figures, analysis, crosscheck, evidence, writing, claims, review"


def test_the_backup_takes_what_the_step_and_later_ones_made_and_leaves_its_inputs(tmp_path: Path) -> None:
    for rel in ("paper/paper.md", "paper.pdf", "slides.pdf", "figures/a.png", "code/experiment.py", "plan.md"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x", encoding="utf-8")
    where, moved = rerun_from.back_up(tmp_path, "writing")
    assert set(moved) == {"paper", "paper.pdf", "slides.pdf"}
    assert where is not None and (where / "paper" / "paper.md").is_file() and (where / "paper.pdf").is_file()
    # The writing's inputs stay: the figures, the code and the plan.
    assert (tmp_path / "figures" / "a.png").is_file() and (tmp_path / "code" / "experiment.py").is_file()
    assert (tmp_path / "plan.md").is_file() and (tmp_path / "paper").is_dir()
    assert rerun_from.back_up(tmp_path, "review") == (None, [])


def test_a_new_plan_and_a_new_design_are_asked_again() -> None:
    """Every record of what FI asked the model about the plan or a drafted design goes with what it was asked about: some
    are counted by the model's name or the design round, not by the plan, so a record kept from the old plan stopped the
    new plan's asks (the grid's second ask, the checks' sources, a drafted design's parts). Listed from the engine's own
    file names, so a new ask record that is not moved is caught here."""
    from core import engine as _engine
    asks = {name: getattr(_engine, name) for name in dir(_engine)
            if (name.endswith("_ASKED") or "_ASKED_" in name or name == "_FILL_MARKER")
            and isinstance(getattr(_engine, name), str) and getattr(_engine, name).endswith(".json")}
    assert len(asks) >= 12, sorted(asks)  # the sweep finds the records it is meant to
    for name, file in asks.items():
        assert f".fi/{file}" in rerun_from.OUTPUTS["plan"], name
        if name.startswith("_DRAFTED_") or name == "_TOPIC_DESIGN_ASKED":
            assert f".fi/{file}" in rerun_from.OUTPUTS["design"], name


def _cfg(tmp_path: Path) -> Config:
    return Config(
        topic="smoke-test topic for rerunning from a step",
        title="rerun-from",
        provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, auto_accept_on_pass=True, oracle_check="off"),
        execution=ExecutionConfig(sandbox="venv", timeout_s=120, split_analysis=False),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "outputs"),
    )


@pytest.mark.asyncio
async def test_a_finished_quest_is_written_again_from_the_writing_without_running_the_code_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        calls.append(_classify(prompt))
        return _fake_response_for(prompt)

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    cfg = _cfg(tmp_path)
    first = Engine(cfg)
    artifacts = await first.run()
    assert artifacts.paper_md is not None and artifacts.paper_md.exists()
    first_paper = artifacts.paper_md.read_text(encoding="utf-8")
    code_before = (first.quest_root / "code" / "experiment.py").read_text(encoding="utf-8")
    implements = calls.count("Implementation")
    writes_before = len([c for c in calls if c == "Writing"])

    second = Engine(cfg, resume_quest_id=first.quest_id)
    again = await second.run(from_step="writing")

    assert calls.count("Implementation") == implements, "the code was written again"
    assert len([c for c in calls if c == "Writing"]) > writes_before, "the paper was not written again"
    assert again.paper_md is not None and again.paper_md.exists()
    assert (second.quest_root / "code" / "experiment.py").read_text(encoding="utf-8") == code_before
    previous = list((second.fi_dir / "previous").iterdir())
    assert len(previous) == 1 and (previous[0] / "paper" / "paper.md").read_text(encoding="utf-8") == first_paper
    assert "rerunning from the writing step" in (second.fi_dir / "run.log").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_step_the_quest_never_reached_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        return _fake_response_for(messages[-1]["content"])

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    cfg = _cfg(tmp_path)
    first = Engine(cfg)
    await first.run()
    # Pretend the no-simulation path's first step is asked for on a quest that simulated: "run" looks for execute
    # first, so use a step whose nodes this quest never ran by removing them from the table for this test.
    monkeypatch.setitem(rerun_from.STEPS, "run", ("data_load",))
    second = Engine(cfg, resume_quest_id=first.quest_id)
    # The list of steps to run again from, in the CLI and the web, is the quest's own history: no data_load in it.
    offered = await second.rerun_steps()
    reached = [s["name"] for s in offered if s["reached"]]
    assert "run" not in reached and {"code", "analysis", "writing"} <= set(reached)
    assert [s["name"] for s in offered] == list(rerun_from.STEPS) and not {s["name"]: s for s in offered}["run"]["reached"]
    import yaml
    from fastapi.testclient import TestClient

    from web.server import make_app

    (second.quest_root / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    body = TestClient(make_app(cfg.output.output_dir)).get(f"/api/quests/{first.quest_id}/rerun-steps").json()
    assert [s["step"] for s in body["steps"]] == reached and all(s["redoes"] for s in body["steps"])
    await second.run(from_step="run")
    assert "never reached the run step" in capsys.readouterr().out
    assert not (second.fi_dir / "previous").exists()


_ = (_FAKE_EXPERIMENT_CODE, Any)


class _Snap:
    def __init__(self, nxt: tuple[str, ...], n: int) -> None:
        self.next, self.config = nxt, {"configurable": {"checkpoint_id": str(n)}}
        self.parent_config = {"configurable": {"checkpoint_id": str(n - 1)}} if n else None


class _Graph:
    def __init__(self, nexts: list[tuple[str, ...]]) -> None:
        self.nexts = nexts  # oldest first, as the quest ran

    async def aget_state_history(self, _config):  # newest first, as LangGraph gives it
        for n, nxt in reversed(list(enumerate(self.nexts))):
            yield _Snap(nxt, n)


@pytest.mark.asyncio
async def test_a_step_of_several_nodes_is_done_again_from_its_first_node_of_the_latest_pass() -> None:
    # Two passes of a no-simulation quest; the second is paused at wait_for_data.
    graph = _Graph([("design",), ("wait_for_data",), ("data_load",), ("analyze",),
                    ("review",), ("design",), ("wait_for_data",)])
    found = await rerun_from.checkpoint_before(graph, {}, "run")
    assert found == {"configurable": {"checkpoint_id": "6"}}, "the second pass's wait for data, not the first pass's"
    graph = _Graph([("design",), ("implement_outline",), ("implement",), ("execute",), ("analyze",)])
    assert (await rerun_from.checkpoint_before(graph, {}, "code"))["configurable"]["checkpoint_id"] == "1"
    assert await rerun_from.checkpoint_before(graph, {}, "review") is None
    # A crashed script repaired and run again is still the one run step: it restarts at the first execute.
    graph = _Graph([("implement",), ("execute",), ("execute_reflect",), ("execute",), ("analyze",)])
    assert (await rerun_from.checkpoint_before(graph, {}, "run"))["configurable"]["checkpoint_id"] == "1"


@pytest.mark.asyncio
async def test_a_paper_written_again_starts_before_its_first_draft_with_its_rounds_of_revision() -> None:
    drafts = [("write",), ("claim_check",), ("write",), ("claim_check",), ("review",), ("write",), ("claim_check",), ("review",)]
    graph = _Graph([("analyze",), ("evidence_gate",), *drafts, ("citation_check",)])
    assert (await rerun_from.checkpoint_before(graph, {}, "writing"))["configurable"]["checkpoint_id"] == "2"
    # A new experiment between two papers: the second paper's first draft. A person's notes start a pass of their own.
    graph = _Graph([("evidence_gate",), *drafts, ("design",), ("execute",), ("evidence_gate",), *drafts])
    assert (await rerun_from.checkpoint_before(graph, {}, "writing"))["configurable"]["checkpoint_id"] == "12"
    graph = _Graph([("evidence_gate",), *drafts, ("human_feedback",), ("write",), ("claim_check",)])
    assert (await rerun_from.checkpoint_before(graph, {}, "writing"))["configurable"]["checkpoint_id"] == "10"


@pytest.mark.asyncio
async def test_a_quest_waiting_at_the_review_is_written_again_from_the_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The web offers Redo at an answer pause: the review's pending question is left behind, the paper is written
    again, and the quest comes back to the review."""
    from core.config import PausesConfig

    calls: list[str] = []

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        calls.append(_classify(prompt))
        return _fake_response_for(prompt)

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    cfg = _cfg(tmp_path)
    cfg.pauses = PausesConfig(review="ask")
    cfg.engine.auto_accept_on_pass = False
    first = Engine(cfg)
    await first.run()
    assert json.loads((first.fi_dir / "pause.json").read_text(encoding="utf-8"))["kind"] == "review"
    writes = calls.count("Writing")
    second = Engine(cfg, resume_quest_id=first.quest_id)
    await second.run(from_step="writing")
    assert calls.count("Writing") > writes, "the paper was written again"
    assert json.loads((second.fi_dir / "pause.json").read_text(encoding="utf-8"))["kind"] == "review", "back at the review"
    assert list((second.fi_dir / "previous").iterdir()), "the first paper is kept"


@pytest.mark.asyncio
async def test_the_steps_offered_are_the_ones_the_quest_reached() -> None:
    graph = _Graph([("design",), ("implement_outline",), ("implement",), ("execute",), ("execute_reflect",),
                    ("execute",), ("analyze",)])
    steps = await rerun_from.reached(graph, {})
    assert steps == ["design", "skills", "code", "run", "analysis"]
    text = rerun_from.listing("q-1", steps)
    assert "q-1 can be run again from:" in text and "--resume q-1 --from <step>" in text
    assert all(rerun_from.REDOES[step] in text for step in steps) and "writing" not in text
    assert "--approve-as <you>" in text and "not reached a step" in rerun_from.listing("q-1", [])


def test_from_with_no_step_asks_for_the_list() -> None:
    import launch

    cfg = ["--config", "examples/integrator_bakeoff/config.yaml", "--resume", "q-1"]
    assert launch.parse_args([*cfg, "--from"]).teach_from == launch._LIST_STEPS
    assert launch.parse_args([*cfg, "--from", "writing"]).teach_from == "writing"


def test_help_is_not_preceded_by_a_dependency_warning() -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    done = subprocess.run([sys.executable, "-B", "launch.py", "--help"], cwd=root, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0 and "allowed_objects" not in done.stderr, done.stderr[:500]
