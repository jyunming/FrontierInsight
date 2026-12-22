"""The four steps of a commissioned study run one after another (``design`` -> ``compute`` -> ``analysis`` -> ``paper``,
each in its own folder) against the same study run whole, with the same fake model: the chain's last step must give
what the whole study gives (its evidence, its quality report's problems, the paper's facts), and nothing the whole
study discloses may be dropped. Fake model only; the topic is a made-up cooling cup.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import audit_log, rerun_from
from tests.test_callable_steps import _commission, _config, _fake, _receipt, _sha, _started

pytestmark = pytest.mark.timeout(1800)  # the compute step builds a real venv


async def _chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: Path) -> dict[str, Any]:
    from core.engine import Engine

    monkeypatch.setattr("core.engine.LLMClient.chat", _fake())
    steps: dict[str, Any] = {}
    after = None
    for name in rerun_from.ALONE:
        eng = Engine(_config(tmp_path, order, {"name": name, **({"after": after} if after else {})}, name))
        await eng.run()
        assert _receipt(eng.quest_root)["ended"] == "done", (name, _receipt(eng.quest_root))
        steps[name], after = eng, eng.quest_root
    return steps


async def _whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: Path) -> Any:
    from core.engine import Engine

    monkeypatch.setattr("core.engine.LLMClient.chat", _fake())
    eng = Engine(_config(tmp_path, order, None, "whole"))
    await eng.run()
    return eng


def _evidence(root: Path) -> dict[str, Any]:
    return json.loads((root / "needs" / "EVIDENCE.json").read_text(encoding="utf-8"))


def _problems(root: Path) -> list[tuple[str, str, str]]:
    from core import quality_report

    report = quality_report.build(root, running=False)
    return sorted((str(p.get("stage")), str(p.get("text")), str(p.get("status"))) for s in report["stages"]
                  for p in s["problems"]["items"])


@pytest.mark.asyncio
async def test_the_four_steps_give_what_the_whole_study_gives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    order = _commission(tmp_path / "order")
    steps = await _chain(tmp_path, monkeypatch, order)
    whole = await _whole(tmp_path, monkeypatch, order)
    paper = steps["paper"].quest_root
    # Each step ran only its own nodes, and the paper step starts at the writing.
    assert _started(steps["analysis"].quest_root)[0] == "analyze" and "execute" not in _started(steps["analysis"].quest_root)
    assert _started(paper)[0] == "write" and "analyze" not in _started(paper)
    assert (paper / "paper" / "paper.md").is_file()
    # A step's own title wins over the one the step before was started with.
    graph, conn = await steps["paper"]._open_readonly_graph(paper / ".fi")
    try:
        values = (await graph.aget_state({"configurable": {"thread_id": steps["paper"].quest_id}})).values
    finally:
        await conn.close()
    assert (values["title"], values["title_confirmed"]) == ("paper", True)
    # The chain of receipts: each names the one before it, and the last gives the evidence level of the whole study.
    for name, before in rerun_from.PREVIOUS.items():
        assert _receipt(steps[name].quest_root)["previous_receipt_sha256"] == _sha(steps[before].quest_root / rerun_from.RECEIPT)
    receipt = _receipt(paper)
    assert receipt["evidence"]["chain_gaps"] == [] and "earlier_not_read" not in receipt, receipt
    assert receipt["evidence"]["status"] == _evidence(whole.quest_root)["status"]
    chain_ev, whole_ev = _evidence(paper), _evidence(whole.quest_root)
    assert chain_ev.get("all_gaps") == whole_ev.get("all_gaps"), (chain_ev.get("all_gaps"), whole_ev.get("all_gaps"))
    assert _problems(paper) == _problems(whole.quest_root)
    assert audit_log.verify(paper / ".fi" / "audit.jsonl").ok


def _with_model(cfg: Any, model: str, plan_pause: bool) -> Any:
    from core.config import PausesConfig

    cfg.provider = cfg.provider.model_copy(update={"model": model})
    if plan_pause:
        cfg.pauses = PausesConfig(**{**cfg.pauses.model_dump(), "plan": "ask"})
    return cfg


@pytest.mark.asyncio
async def test_what_an_earlier_step_recorded_reaches_the_paper_of_the_last(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Planted in each earlier step, as FI itself records them: the design step's model is changed at its plan (the paper
    must say that more than one model produced the study), and the compute step's first script crashes and is repaired
    (the quality report lists the crash). The chain's last step says both, as the whole study does."""
    from core.engine import Engine

    order = _commission(tmp_path / "order")
    prompts: dict[str, list[str]] = {"chain": [], "whole": []}

    def recording(where: str) -> Any:
        inner = _fake(bad_first=True)

        async def chat(self: Any, messages: list[dict[str, str]], **kw: Any) -> str:
            prompts[where].append(messages[-1]["content"])
            return await inner(self, messages, **kw)

        return chat

    async def run_with_change(name: str, step: dict[str, Any] | None) -> Any:
        first = Engine(_with_model(_config(tmp_path, order, step, name), "model-one", plan_pause=True))
        await first.run()  # held at its plan, made on the first model
        eng = Engine(_with_model(_config(tmp_path, order, step, name), "model-two", plan_pause=True),
                     resume_quest_id=first.quest_id)
        await eng.run()
        return eng

    monkeypatch.setattr("core.engine.LLMClient.chat", recording("chain"))
    after: Any = await run_with_change("design", {"name": "design"})
    for name in ("compute", "analysis", "paper"):
        eng = Engine(_with_model(_config(tmp_path, order, {"name": name, "after": after.quest_root}, name), "model-two",
                                 plan_pause=False))
        await eng.run()
        assert _receipt(eng.quest_root)["ended"] == "done", (name, _receipt(eng.quest_root))
        after = eng
    monkeypatch.setattr("core.engine.LLMClient.chat", recording("whole"))
    whole = await run_with_change("whole", None)
    said = "More than one model produced this study"
    assert any(said in p for p in prompts["whole"]), "the whole study discloses the change (the planted fault is live)"
    assert any(said in p for p in prompts["chain"]), "the chain's paper is told of the design step's model change"
    crashed = [p for p in _problems(whole.quest_root) if "stopped with an error" in p[1]]
    assert crashed, "the whole study's report lists the repaired crash (the planted fault is live)"
    assert _problems(after.quest_root) == _problems(whole.quest_root)


async def _until(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, last: str) -> dict[str, Any]:
    """The steps of the chain up to ``last``, each run after the one before."""
    from core.engine import Engine

    order = _commission(tmp_path / "order")
    monkeypatch.setattr("core.engine.LLMClient.chat", _fake())
    steps: dict[str, Any] = {}
    after = None
    for name in list(rerun_from.ALONE)[:list(rerun_from.ALONE).index(last) + 1]:
        eng = Engine(_config(tmp_path, order, {"name": name, **({"after": after} if after else {})}, name))
        await eng.run()
        steps[name], after = eng, eng.quest_root
    return steps


@pytest.mark.asyncio
async def test_an_analysis_step_is_refused_after_the_wrong_step_or_a_changed_or_untraced_receipt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine import Engine

    steps = await _until(tmp_path, monkeypatch, "compute")
    order = steps["design"].config.commission

    async def no_call(*_a: Any, **_k: Any) -> str:
        raise AssertionError("no model call is made")

    monkeypatch.setattr("core.engine.LLMClient.chat", no_call)

    def analysis(after: Path, name: str) -> Any:
        return Engine(_config(tmp_path, order, {"name": "analysis", "after": after}, name))

    wrong = analysis(steps["design"].quest_root, "after_design")
    with pytest.raises(ValueError, match="has no readable receipt of a compute step"):
        await wrong.run()
    assert not _started(wrong.quest_root)
    compute = steps["compute"].quest_root
    receipt_path = compute / rerun_from.RECEIPT
    original = receipt_path.read_bytes()
    receipt_path.write_bytes(original.replace(b'"ended": "done"', b'"ended": "done" '))  # the receipt is changed
    with pytest.raises(ValueError, match="its receipt is not the one its trace names"):
        await analysis(compute, "untraced").run()
    receipt_path.write_bytes(original)
    (compute / "code" / "experiment.py").write_text("print('changed after the step')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="code/experiment.py changed since its receipt"):
        await analysis(compute, "changed").run()


@pytest.mark.asyncio
async def test_a_chain_whose_design_records_were_not_handed_on_says_so_and_its_evidence_has_the_gap(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A compute step that kept no record of the design step (as one run before the records were kept): the paper step
    says the design step's trace was not read, and its evidence names the chain it cannot check, never a whole chain."""
    import shutil

    from core.engine import Engine

    steps = await _until(tmp_path, monkeypatch, "compute")
    shutil.rmtree(steps["compute"].quest_root / rerun_from.EARLIER)
    order = steps["design"].config.commission
    after: Any = steps["compute"]
    for name in ("analysis", "paper"):
        eng = Engine(_config(tmp_path, order, {"name": name, "after": after.quest_root}, name))
        await eng.run()
        after = eng
    receipt = _receipt(after.quest_root)
    assert receipt["ended"] == "done" and receipt["earlier_not_read"] == ["design"]
    assert receipt["evidence"]["chain_gaps"] == [
        "the records the compute step was given of the steps before it are not the ones kept here",
        "the design step's receipt was not handed on, so the chain of receipts cannot be checked back to it"]
    ready = _evidence(after.quest_root)["all_gaps"]["publication_ready"]
    assert any("the design step's receipt was not handed on" in g for g in ready), ready
    # A record of an earlier step changed after the paper step started is a gap too.
    kept = after.quest_root / rerun_from.EARLIER / "compute" / "model_calls.jsonl"
    kept.write_text(kept.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    started = next(e for e in reversed(audit_log.read(after.quest_root / ".fi" / "audit.jsonl")) if e["kind"] == "step_started")
    assert any("changed since this step started" in g for g in rerun_from.chain_gaps(after.quest_root, started))


@pytest.mark.asyncio
async def test_a_route_back_out_of_the_analysis_or_the_paper_hands_the_study_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine import Engine

    steps = await _until(tmp_path, monkeypatch, "compute")
    order = steps["design"].config.commission
    monkeypatch.setattr(Engine, "_route_after_cross_check", lambda self, state: "redesign")  # planted
    eng = Engine(_config(tmp_path, order, {"name": "analysis", "after": steps["compute"].quest_root}, "analysis"))
    await eng.run()
    stuck = json.loads((eng.quest_root / "needs" / "STUCK.json").read_text(encoding="utf-8"))
    assert stuck["return_reason"] == "needs_earlier_step" and stuck["step"] == "design"
    assert _receipt(eng.quest_root)["ended"] == "returned" and "design" not in _started(eng.quest_root)
    with pytest.raises(ValueError, match="has no readable|ended 'returned', not done"):
        await Engine(_config(tmp_path, order, {"name": "paper", "after": eng.quest_root}, "paper")).run()


def test_every_route_out_of_the_analysis_and_the_paper_is_back_or_forward() -> None:
    back = {("analysis", "design"): "design", ("analysis", "execute"): "compute", ("analysis", "implement"): "compute",
            ("analysis", "data_load"): "compute", ("analysis", "write"): "",
            ("paper", "design"): "design", ("paper", "implement"): "compute", ("paper", "wait_for_data"): "compute",
            ("paper", "execute"): "compute", ("paper", "human_feedback"): ""}
    assert {k: rerun_from.step_back_to(*k) for k in back} == back
    assert set(rerun_from.ALONE["analysis"]) | set(rerun_from.ALONE["paper"]) <= set(rerun_from.NODES)


def test_each_way_out_of_the_graph_of_the_analysis_and_the_paper_is_back_or_forward(tmp_path: Path) -> None:
    from core.engine import Engine

    order = list(rerun_from.NODES)
    for name in ("analysis", "paper"):
        eng = Engine(_config(tmp_path, _commission(tmp_path / "order"), {"name": name, "after": tmp_path}, name))
        eng._build_graph()
        assert eng._step_exits, name
        for (source, route), target in eng._step_exits.items():
            back = rerun_from.step_back_to(name, target)
            if target == "__end__":  # the graph's own end: the step ends
                continue
            if order.index(target) < order.index(rerun_from.ALONE[name][0]):
                assert back in rerun_from.earlier_steps(name), (name, source, route, target, back)
            else:
                assert back == "" and target not in rerun_from.ALONE[name], (name, source, route, target)


def test_a_step_counts_only_the_coding_agent_rounds_it_ran(tmp_path: Path) -> None:
    from core import agent_coder

    (tmp_path / ".fi").mkdir()
    rounds = [{"status": "done", "duration_s": 10, "usage": {"output_tokens": 5}},
              {"status": "done", "duration_s": 3, "usage": {"output_tokens": 2}}]
    (tmp_path / ".fi" / "agent_coder.json").write_text(json.dumps({"rounds": rounds}), encoding="utf-8")
    assert agent_coder.rounds_held(tmp_path) == 2
    assert agent_coder.rounds_summary(tmp_path)["rounds"] == 2
    assert agent_coder.rounds_summary(tmp_path, since=1) == {"rounds": 1, "seconds": 3.0, "usage": {"output_tokens": 2},
                                                             "usage_reported_by": 1}
    assert agent_coder.rounds_summary(tmp_path, since=2) is None, "a step that ran no round of its own has none"


@pytest.mark.asyncio
async def test_an_analysis_step_refuses_a_checkpoint_or_model_calls_changed_since_the_compute_receipt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from core.engine import Engine

    steps = await _until(tmp_path, monkeypatch, "compute")
    compute, order = steps["compute"], steps["design"].config.commission
    calls = compute.quest_root / ".fi" / "model_calls.jsonl"
    kept = calls.read_bytes()
    calls.write_bytes(b"")  # the step's own calls, emptied after its receipt
    with pytest.raises(ValueError, match="model_calls.jsonl changed since its receipt"):
        await Engine(_config(tmp_path, order, {"name": "analysis", "after": compute.quest_root}, "calls")).run()
    calls.write_bytes(kept)
    # The result in the checkpoint, changed after the receipt (the receipt and every file left as they were).
    async with AsyncSqliteSaver.from_conn_string(str(compute.quest_root / ".fi" / "state.sqlite")) as saver:
        graph = compute._build_graph().compile(checkpointer=saver)
        cfg = {"configurable": {"thread_id": compute.quest_id}}
        await graph.aupdate_state(cfg, {"result_json": {"score": 99.0}}, as_node="improve")

    async def no_call(*_a: Any, **_k: Any) -> str:
        raise AssertionError("no model call is made")

    monkeypatch.setattr("core.engine.LLMClient.chat", no_call)
    eng = Engine(_config(tmp_path, order, {"name": "analysis", "after": compute.quest_root}, "state"))
    with pytest.raises(ValueError, match="is not the one its receipt names"):
        await eng.run()
    assert "analyze" not in _started(eng.quest_root)


def test_the_work_carried_on_never_follows_a_link_out_of_the_folder(tmp_path: Path) -> None:
    import os

    outside, folder = tmp_path / "outside", tmp_path / "step"
    outside.mkdir()
    (outside / "private.txt").write_text("not the study's\n", encoding="utf-8")
    (folder / "results").mkdir(parents=True)
    (folder / "results" / "a.json").write_text("{}", encoding="utf-8")
    made = 0
    try:
        os.symlink(outside / "private.txt", folder / "results" / "link.txt")
        made += 1
    except OSError:
        pass
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(outside), str(folder / "joined"))
        made += 1
    else:
        os.symlink(outside, folder / "joined", target_is_directory=True)
        made += 1
    assert made, "no link could be made here"
    names = [p.relative_to(folder).as_posix() for p in rerun_from._own_files(folder)]
    assert names == ["results/a.json"], names


def test_no_link_is_followed_from_the_kept_records_or_a_record_s_folder(tmp_path: Path) -> None:
    import os

    outside, after, new = tmp_path / "outside", tmp_path / "after", tmp_path / "new"
    (outside / "design").mkdir(parents=True)
    (outside / "design" / "audit.jsonl").write_text("{}\n", encoding="utf-8")
    (outside / "audit.jsonl").write_text("{}\n", encoding="utf-8")
    (after / ".fi").mkdir(parents=True)
    new.mkdir()

    def link(target: Path, at: Path) -> None:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(at))
        else:
            os.symlink(target, at, target_is_directory=True)

    link(outside, after / ".fi" / "earlier")  # the kept records' folder itself leads outside
    rerun_from.keep_records(after, new, "compute")
    assert not (new / rerun_from.EARLIER).exists() or not any((new / rerun_from.EARLIER).rglob("*.jsonl"))
    os.rmdir(after / ".fi" / "earlier") if os.name == "nt" else (after / ".fi" / "earlier").unlink()
    (after / ".fi").rmdir()
    link(outside, after / ".fi")  # a record's parent folder leads outside
    rerun_from.keep_records(after, new, "compute")
    assert not (new / rerun_from.EARLIER / "compute" / "audit.jsonl").exists()


def test_the_state_bound_by_a_receipt_counts_an_empty_value_and_the_folder() -> None:
    base = {"design": {"x": 1}, "quest_root": "C:/a/q1"}
    assert rerun_from.state_sha(base) != rerun_from.state_sha({**base, "iteration": None})
    assert rerun_from.state_sha(base) != rerun_from.state_sha({**base, "quest_root": "C:/b/q1"})
