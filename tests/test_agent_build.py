"""Agent mode (``engine.code_writer: agent``, core/agent_build.py): the coding agent writes the code, FI's checks judge it.

A stand-in agent (no model, no command-line tool) writes files in the copy of ``code/`` it is given; FI's checks before the
run are stood in for by a function that asks for a repair the way a real check does (``Engine._chat`` with a code-writing
node), so the report mode itself is what is tested. No model is called.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import pytest

from core import agent_build as ab
from core import agent_coder as ac
from core import code_checks
from core import evidence
from core.agent_build import RepairForAgent
from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
from core.engine import Engine


@pytest.fixture(autouse=True)
def _copies_in_the_test_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent's copy of ``code/`` lives in the computer's temporary folder (:func:`core.agent_coder.default_workdir`):
    here, the test's own."""
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))


def _cfg(tmp_path: Path, writer: str) -> Config:
    return Config(
        topic="a neutral topic about a cooling curve", title="agent-build", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, oracle_check="off",
                            code_writer=writer),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60, split_analysis=False),
        knowledge=KnowledgeConfig(enabled=False), output=OutputConfig(output_dir=tmp_path / "out"),
    )


class _Agent:
    """A stand-in coding agent: round ``k`` runs ``steps[k]`` on the folder it is given and says ``says[k]``."""

    def __init__(self, steps: list[Callable[[Path], None]], says: list[str] | None = None) -> None:
        self.steps, self.says = steps, says or []
        self.prompts: list[str] = []

    async def run(self, prompt: str, *, cwd: Path, session_id: str | None, timeout_s: float) -> ac.RunnerOutput:
        k = len(self.prompts)
        self.prompts.append(prompt)
        if k < len(self.steps):
            self.steps[k](Path(cwd))
        message = self.says[k] if k < len(self.says) else "done: every check passes"
        return ac.RunnerOutput(exit_code=0, message=message, session_id="s1", duration_s=1.0)


def _write(value: int) -> Callable[[Path], None]:
    def step(code: Path) -> None:
        code.mkdir(parents=True, exist_ok=True)
        (code / "experiment.py").write_text(f"value = {value}\nprint('RESULT_JSON: {{}}')\n", encoding="utf-8")
    return step


def _engine(tmp_path: Path, writer: str = "agent", agent: _Agent | None = None) -> Engine:
    eng = Engine(_cfg(tmp_path, writer))
    (eng.quest_root / "code").mkdir(parents=True, exist_ok=True)
    if agent is not None:
        eng._agent_runner = agent  # type: ignore[attr-defined]
    return eng


def _no_code_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    async def none(*_a: Any, **_k: Any) -> list[Any]:
        return []
    monkeypatch.setattr("core.code_checks.check_code", none)


def _gate_wanting(eng: Engine, value_needed: int | Callable[[int], str | None]) -> Callable[..., Any]:
    """A stand-in for the checks before the run: a known-answer check that fails unless ``value = <value_needed>`` (or, for
    a callable, the node the check for the current value asks to repair). It logs what a real check logs (an expected
    value included) and then asks for a repair as a real one does."""
    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        text = (eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8")
        value = int(text.split("value = ")[1].split()[0])
        node = (value_needed(value) if callable(value_needed)
                else (None if value == value_needed else "implement_oracle"))
        if node is None:
            return None, None, False
        eng._log.warning("[oracle] the check 'c1' measured %s, expected 0.62 within 0.01", value)
        await eng._chat("repair the script so the check passes; expected 0.62", node=node)
        raise AssertionError("the chat model was asked to repair the agent's code")
    return gate


# --- report mode ----------------------------------------------------------------------------------------------------------


class _Client:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def chat(self, messages: list[dict[str, str]], **_k: Any) -> str:
        self.calls.append(messages[-1]["content"])
        return "ok"


def _with_client(eng: Engine, monkeypatch: pytest.MonkeyPatch) -> _Client:
    client = _Client()
    eng._client = client  # type: ignore[assignment]

    async def client_for(_node: Any) -> tuple[Any, Any]:
        return client, None

    async def recorded(_node: str, _messages: Any, call: Callable[[], Any]) -> tuple[str, dict[str, Any]]:
        return await call(), {}

    monkeypatch.setattr(eng, "_client_for", client_for)
    monkeypatch.setattr(eng, "_recorded_call", recorded)
    monkeypatch.setattr(eng, "_log_chat_cost", lambda **_k: None)
    return client


def test_in_agent_mode_a_request_to_repair_code_is_a_report_and_asks_no_model(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    eng = _engine(tmp_path)
    client = _with_client(eng, monkeypatch)
    for node in ("implement_oracle", "implement_protocol", "implement_seed", "implement_figures", "execute_reflect",
                 "implement", "implement.finding_repair", "code_review.repair"):
        with pytest.raises(RepairForAgent) as asked:
            asyncio.run(eng._chat("repair it", node=node))
        assert asked.value.node == node and asked.value.what
    assert client.calls == [], "no model was asked to repair the agent's code"
    # A request that writes no code (a reader, the plan, the outline, a speed-up) still goes to the model.
    for node in ("code_review", "design", "implement_outline", "implement.finding_test", "code_review.finding_test",
                 "improve"):
        assert asyncio.run(eng._chat("read it", node=node)) == "ok"
    assert len(client.calls) == 6


def test_in_chat_mode_every_request_goes_to_the_model_as_before(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    eng = _engine(tmp_path, writer="chat")
    client = _with_client(eng, monkeypatch)
    assert asyncio.run(eng._chat("repair it", node="implement_oracle")) == "ok"
    assert client.calls == ["repair it"]
    assert "coding agent" not in str(eng._improve_skip({}))


def test_a_repair_is_not_taken_for_a_failed_model_call() -> None:
    """The checks keep ``except Exception`` for a model call that failed; the report passes through it."""
    async def site() -> str:
        try:
            raise RepairForAgent("implement_oracle")
        except Exception:  # noqa: BLE001 -- what a repair site does with a failed call
            return "swallowed"
    with pytest.raises(RepairForAgent):
        asyncio.run(site())


def test_numbers_are_taken_out_of_what_the_agent_is_shown_and_names_are_kept() -> None:
    line = "[oracle] the check 'c1' at size80 (E1) measured 0.61, expected 6.2e-1 within 0.01 after 3 runs"
    shown = ab.without_numbers(line)
    assert "0.61" not in shown and "6.2e-1" not in shown and "0.01" not in shown and " 3 " not in shown
    assert "size80" in shown and "E1" in shown and "c1" in shown


# --- the loop before the run --------------------------------------------------------------------------------------------


def _first_write(eng: Engine, agent: _Agent) -> None:
    coder = asyncio.run(eng._code_agent())
    assert asyncio.run(coder.write("write the study")).ok
    assert agent.prompts == ["write the study"]


def test_the_agent_fixes_what_a_check_found_and_the_checks_then_pass(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(2)], says=["done: every check passes", "fixed it"])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "the code passed FI's checks after one fix"
    assert len(agent.prompts) == 2
    sent = agent.prompts[1]
    assert "known-answer check" in sent and "the check 'c1' measured …, expected … within …" in sent
    assert "0.62" not in sent, "a value a check compares with never reaches the agent"
    record = ac.AgentCoder(eng.quest_root, agent).load()
    first, second = record["rounds"]
    assert first["claimed"] == "done: every check passes" and first["fi_passed"] is False and first["found"]
    assert second["fi_passed"] is True and second["found"] == []


def test_fi_overrules_an_agent_that_says_it_is_done_and_stops_when_a_round_changes_nothing(tmp_path: Path,
                                                                                         monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), lambda _code: None], says=["done: every check passes", "done: every check passes"])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    _first_write(eng, agent)
    # the gate at its own end still asks for a repair here, so the no-progress stop this test is about decides
    _gate_end_stub(eng, "repair")
    stop, code, repaired = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert code is None and repaired is False
    said = stop["exec_result"]["cannot_repair"]
    assert "made no check of FI's pass that failed before" in said and "known-answer check" in said
    assert stop["exec_give_up_reason"] == said
    assert len(agent.prompts) == 2, "one fix round, then the stop: the agent's 'done' counted for nothing"


def test_the_fix_rounds_before_the_run_are_bounded(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    # Each round fixes one check and breaks another, so every round makes progress and only the budget ends the loop.
    nodes = {1: "implement_oracle", 2: "implement_protocol", 3: "implement_seed", 4: "implement_figures",
             5: "implement_oracle"}
    agent = _Agent([_write(1), _write(2), _write(3), _write(4), _write(5)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, lambda v: nodes.get(v)))
    _first_write(eng, agent)
    stop, _code, _repaired = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert f"its {ab.FIX_ROUNDS} round(s) of fixes before the run are used" in stop["exec_result"]["cannot_repair"]
    assert len(agent.prompts) == 1 + ab.FIX_ROUNDS
    assert asyncio.run(eng._code_agent()).fixes_left() == ab.AFTER_FREEZE_ROUNDS, "one round is kept for after the freeze"


def test_a_stop_that_is_not_the_codes_is_returned_as_it_is(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1)])
    eng = _engine(tmp_path, agent=agent)
    plan_stop = eng._stop_before_run("the plan gives no value for the check", "cannot_repair")

    async def gate(*_a: Any) -> tuple[Any, Any, bool]:
        return plan_stop, None, False

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    assert asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py")) == (
        plan_stop, None, False)
    assert len(agent.prompts) == 1, "the agent is not asked to fix what is the plan's"


def test_a_failed_run_of_the_checks_goes_to_the_agent_with_its_traceback(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(2)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)

    async def gate(*_a: Any) -> tuple[Any, Any, bool]:
        text = (eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8")
        if "value = 2" in text:
            return None, None, False
        return eng._code_review_failed_run("Traceback: NameError: name 'rate' is not defined"), None, False

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    assert asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py")) == (None, None, False)
    assert "NameError: name 'rate' is not defined" in agent.prompts[1]


# --- the implement step, the run step and the repair step ---------------------------------------------------------------


def test_the_agents_task_holds_no_expected_value_nor_the_quest_folder_and_keeps_the_outlines_names(
        tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1)], says=["wrote experiment.py\nDEPS: scipy"])
    eng = _engine(tmp_path, agent=agent)

    async def no_project(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(eng, "_refresh_code_project", no_project)
    design = {"hypothesis": "h", "protocol": {
        "grid": {"n": [1, 2]},
        "oracles": [{"name": "c1", "expected": 0.731259, "tolerance": 0.001, "case": {"n": 1}}]}}
    outline = {"functions": [{"name": "cooling_rate", "params": ["k", "t"]}]}
    out = asyncio.run(eng._implement_by_agent({"design": design}, outline, []))
    task = agent.prompts[0]
    assert "0.731259" not in task, "a check's expected value is not in the agent's task"
    assert str(eng.quest_root) not in task and eng.quest_root.name not in task
    assert "cooling_rate" in task and "The functions FI tests by name" in task
    assert out["code"].startswith("value = 1") and "scipy" in out["deps"]


def test_a_check_after_the_checks_before_the_run_sends_a_failed_run_to_the_repair_step(tmp_path: Path,
                                                                                    monkeypatch) -> None:  # noqa: ANN001
    eng = _engine(tmp_path)

    async def steps(_state: Any) -> Any:
        eng._log.warning("[figures] figure 2 draws numbers typed into the code (0.5, 0.25)")
        raise RepairForAgent("implement_figures")

    monkeypatch.setattr(eng, "_node_execute_steps", steps)
    out = asyncio.run(eng._node_execute({}))
    result = out["exec_result"]
    assert result["returncode"] == 1 and result["directive"] is True
    assert "each figure is drawn from computed numbers" in result["stderr_tail"]
    assert "0.25" not in result["stderr_tail"] and "figure 2 draws numbers typed into the code" not in result["stderr_tail"]
    assert "figure … draws numbers typed into the code (…, …)" in result["stderr_tail"]


def test_an_agent_round_for_the_runs_numeric_warnings_says_so_in_the_history(tmp_path: Path) -> None:
    """The warnings' own repair budget counts the agent's rounds for them too; the round is numbered in the one sequence."""
    agent = _Agent([_write(1), _write(2)])
    eng = _engine(tmp_path, agent=agent)
    _first_write(eng, agent)
    warned = {"returncode": 0, "stderr_tail": "RuntimeWarning: overflow encountered in exp", "stdout_tail": ""}
    patch = asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 0, "0", "", warned, {},
                                              tag="numeric_warnings", attempt=3))
    assert patch["exec_reflect_history"][-1]["for"] == "numeric_warnings"
    assert patch["exec_reflect_history"][-1]["iter"] == 3 and patch["exec_reflect_iter"] == 0


def test_after_the_freeze_the_agent_gets_one_round_then_the_failure_stands(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(2), _write(3)])
    eng = _engine(tmp_path, agent=agent)
    _first_write(eng, agent)
    monkeypatch.setattr(ab._frozen, "load", lambda _root: {"frozen": True})
    failed = {"returncode": 1, "stderr_tail": "ZeroDivisionError", "stdout_tail": ""}
    patch = asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 1, "1", "", failed, {}))
    assert patch["exec_patch_pending"] is True and patch["exec_reflect_iter"] == 1 and patch["code"].startswith("value = 2")
    assert "ZeroDivisionError" in agent.prompts[1]
    again = asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 1, 1, "1", "", failed, {}))
    assert "round after the freeze is used" in again["exec_give_up_reason"]
    assert len(agent.prompts) == 2

    # a run the results check sent back keeps its results: the same code runs once more, nothing is given up
    sent_back = {**failed, "result_check_sent_back": True}
    kept = asyncio.run(eng._reflect_by_agent({"exec_reflect_history": [], "exec_result": sent_back}, 1, 1, "1", "",
                                             sent_back, {}))
    assert "exec_give_up_reason" not in kept and kept["exec_patch_pending"] is True
    assert len(agent.prompts) == 2


def _beyond_state(**more: Any) -> dict[str, Any]:
    """A run that gave its results, with one value outside the range the plan expected (its estimate, no physical bound)."""
    return {"design": {"result_assertions": [{"path": "rate", "min": 2.0, "max": 3.0, "unit": "", "reason": "an estimate"},
                                             {"path": "share", "min": 0, "max": 1, "unit": "", "reason": "an estimate"}]},
            "result_json": {"rate": 1.9996, "share": 0.5}, "exec_reflect_history": [],
            "exec_result": {"returncode": 0, "stdout_tail": "x" * 1200 + " RESULT_JSON: {}", "stderr_tail": ""}, **more}


def _after_the_freeze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: _Agent) -> Engine:
    eng = _engine(tmp_path, agent=agent)
    eng.config.engine.execute_replicates = 1
    _first_write(eng, agent)
    monkeypatch.setattr(ab._frozen, "load", lambda _root: {"frozen": True})
    return eng


def _kept_marked(eng: Engine) -> str:
    return json.dumps(json.loads((eng.quest_root / "needs" / "RESULT_CHECK.json").read_text(encoding="utf-8")).get("kept_bound_breaks"))


def test_a_value_outside_the_plans_estimate_reaches_the_agent_by_name_and_stands_when_it_says_so(tmp_path: Path,
                                                                                               monkeypatch) -> None:  # noqa: ANN001
    """A live study's agent was sent the end of the message only, without the value's name or range; it changed nothing and
    the whole study ran again on the same code."""
    agent = _Agent([_write(1), lambda _code: None],
                   says=["done", "I checked it.\n\n- `VALUE_STANDS: rate - the longer pipe loses more heat on the way`"])
    eng = _after_the_freeze(tmp_path, monkeypatch, agent)
    state = _beyond_state()
    patch = asyncio.run(eng._node_execute_reflect(state))
    assert "rate = 1.9996 violates" in agent.prompts[1] and "[2, 3]" in agent.prompts[1]
    assert "VALUE_STANDS:" in agent.prompts[1] and "values_stand" not in agent.prompts[1]
    assert patch["bounds_stand"]["rate"]["why"] == "the longer pipe loses more heat on the way"
    assert not patch.get("exec_patch_pending") and not patch.get("exec_give_up_reason")
    assert eng._route_after_execute_reflect({**state, **patch}) == "proceed", "the study is not run again"
    assert "rate" in _kept_marked(eng)


def test_an_agent_that_changes_nothing_and_says_nothing_does_not_make_the_study_run_again(tmp_path: Path,
                                                                                         monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), lambda _code: None], says=["done", "Nothing to change."])
    eng = _after_the_freeze(tmp_path, monkeypatch, agent)
    state = _beyond_state()
    patch = asyncio.run(eng._node_execute_reflect(state))
    assert not patch.get("exec_patch_pending") and not patch.get("exec_give_up_reason") and "bounds_stand" not in patch
    after = {**state, **patch}
    assert eng._route_after_execute_reflect(after) == "proceed" and not eng._run_has_no_result(after)
    assert "rate" in _kept_marked(eng), "the value is marked as outside the range the plan expected"


def test_a_value_still_outside_the_range_after_the_agents_repair_is_kept_and_marked(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(2)], says=["done", "VALUE_STANDS: rate - right\nI also corrected a unit."])
    eng = _after_the_freeze(tmp_path, monkeypatch, agent)
    state = _beyond_state()
    patch = asyncio.run(eng._node_execute_reflect(state))
    assert patch["exec_patch_pending"] is True and "bounds_stand" not in patch, "changed code runs, and is checked again"
    later = {**state, **patch, "exec_patch_pending": False}
    last = asyncio.run(eng._node_execute_reflect(later))
    assert len(agent.prompts) == 2 and not last.get("exec_give_up_reason") and not last.get("exec_patch_pending")
    after = {**later, **last}
    assert eng._route_after_execute_reflect(after) == "proceed" and not eng._run_has_no_result(after)
    assert "rate" in _kept_marked(eng)


def test_a_value_beyond_its_physical_bound_does_not_stand_on_the_agents_word(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), lambda _code: None], says=["done", "VALUE_STANDS: share - it is right"])
    eng = _after_the_freeze(tmp_path, monkeypatch, agent)
    state = _beyond_state(result_json={"rate": 2.7, "share": 1.5})
    state["design"]["protocol"] = {"metrics": [{"id": "share", "range": {"min": 0, "max": 1, "physical": True}}]}
    patch = asyncio.run(eng._node_execute_reflect(state))
    assert "bounds_stand" not in patch and "share" not in patch["result_json"], "it is left out of the results"
    assert patch["result_json"]["rate"] == 2.7 and not patch.get("exec_patch_pending")


def test_one_value_said_to_be_right_does_not_let_another_beyond_its_physical_bound_through(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), lambda _code: None], says=["done", "VALUE_STANDS: rate - right\nVALUE_STANDS: share - right"])
    eng = _after_the_freeze(tmp_path, monkeypatch, agent)
    state = _beyond_state(result_json={"rate": 1.9996, "share": 1.5})
    state["design"]["protocol"] = {"metrics": [{"id": "share", "range": {"min": 0, "max": 1, "physical": True}}]}
    patch = asyncio.run(eng._node_execute_reflect(state))
    assert "share" not in patch["result_json"] and patch["result_json"]["rate"] == 1.9996
    assert list(patch["bounds_stand"]) == ["rate"] and "rate" in _kept_marked(eng)
    assert eng._route_after_execute_reflect({**state, **patch}) == "proceed", "the same code is not run again"


def test_seeds_that_waited_for_the_agents_repair_are_run_once_when_none_comes(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), lambda _code: None], says=["done", "Nothing to change."])
    eng = _after_the_freeze(tmp_path, monkeypatch, agent)
    eng.config.engine.execute_replicates = 3
    state = _beyond_state(result_json_replicates=[])
    patch = asyncio.run(eng._node_execute_reflect(state))
    after = {**state, **patch}
    assert patch["exec_patch_pending"] is True and not eng._repair_budget_left(after), "the run that follows is the last: its seeds run"
    last = asyncio.run(eng._node_execute_reflect({**after, "exec_patch_pending": False}))
    assert not last.get("exec_patch_pending") and not last.get("exec_give_up_reason") and len(agent.prompts) == 2


def test_a_value_beyond_its_physical_bound_is_left_out_of_the_run_that_brings_the_other_seeds(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), lambda _code: None], says=["done", "Nothing to change."])
    eng = _after_the_freeze(tmp_path, monkeypatch, agent)
    eng.config.engine.execute_replicates = 3
    results = {"rate": 2.7, "share": 1.5}
    state = _beyond_state(result_json=dict(results), result_json_replicates=[])
    state["design"]["protocol"] = {"metrics": [{"id": "share", "range": {"min": 0, "max": 1, "physical": True}}]}
    patch = asyncio.run(eng._node_execute_reflect(state))
    assert patch["exec_patch_pending"] is True
    again = {**state, **patch, "exec_patch_pending": False, "result_json": dict(results),  # the same code gives it again
             "result_json_replicates": [dict(results) for _ in range(3)]}
    last = asyncio.run(eng._node_execute_reflect(again))
    assert "share" not in last["result_json"] and last["result_json"]["rate"] == 2.7
    assert all("share" not in r for r in last["result_json_replicates"])


def test_a_numeric_warning_beside_a_value_outside_the_range_is_not_passed_over(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), lambda _code: None], says=["done", "Nothing to change."])
    eng = _after_the_freeze(tmp_path, monkeypatch, agent)
    eng.config.engine.numeric_warnings = "block"
    state = _beyond_state()
    state["exec_result"]["numeric_warnings"] = [{"kind": "runtime", "text": "overflow encountered in exp"}]
    patch = asyncio.run(eng._node_execute_reflect(state))
    assert patch.get("exec_patch_pending") is True, "the warning keeps the repair it had before"
    assert "overflow encountered in exp" in agent.prompts[-1], "the one round is told of the warning too"


def test_the_values_an_agent_says_are_right_are_read_from_its_last_message() -> None:
    assert ab._agent_stands("Done.\n* VALUE_STANDS: `a` - b is long\nvalue_stands: c: small\nVALUE_STANDS: d\n") == {
        "a": "b is long", "c": "small"}


def test_the_improve_loop_does_not_run_on_the_agents_code(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    assert eng._improve_skip({}) == "the coding agent wrote this code: only the agent changes what it computes (FI's speed-up, kept only when a sample of the study's runs gives the results the old code gave, is the one change FI makes)"


def test_the_evidence_says_the_code_writer_ran_without_isolation(tmp_path: Path) -> None:
    eng = _engine(tmp_path, agent=_Agent([_write(1)]))
    _first_write(eng, eng._agent_runner)  # type: ignore[attr-defined]
    settings = ac.evidence_settings(eng.quest_root)
    assert settings["code_writer_isolation"] == ac.ISOLATION_UNVERIFIED
    record = evidence.assess(eng.quest_root, {}, settings=settings)
    assert record["code_writer"]["isolation"] == ac.ISOLATION_UNVERIFIED
    assert "plan.md" in record["code_writer"]["why"]
    assert any("the code writer ran without isolation" in g for g in record["all_gaps"]["publication_ready"])


def test_a_chat_mode_quest_has_no_code_writer_in_its_evidence(tmp_path: Path) -> None:
    eng = _engine(tmp_path, writer="chat")
    assert "code_writer" not in evidence.assess(eng.quest_root, {}, settings=ac.evidence_settings(eng.quest_root))


# --- a round is judged check by check against the best earlier round ----------------------------------------------------


def _verdicts_by_value(table: dict[int, dict[str, bool]]) -> Callable[..., Any]:
    """A stand-in for FI's list of the code's faults: the verdicts for the ``value = <n>`` the code holds now."""
    async def check(root: Path, *_a: Any, **_k: Any) -> list[code_checks.Verdict]:
        text = (Path(root) / "code" / "experiment.py").read_text(encoding="utf-8")
        value = int(text.split("value = ")[1].split()[0])
        return [code_checks.Verdict(name, ok, f"{name} {'passed' if ok else 'found a fault'}")
                for name, ok in table[value].items()]
    return check


def _gate_always_asks(eng: Engine) -> Callable[..., Any]:
    async def gate(*_a: Any) -> tuple[Any, Any, bool]:
        await eng._chat("repair the script so the check passes", node="implement_oracle")
        raise AssertionError("the chat model was asked to repair the agent's code")
    return gate


def _run_rounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: dict[int, dict[str, bool]],
                values: list[int]) -> tuple[Engine, _Agent, Any]:
    agent = _Agent([_write(v) for v in values])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _verdicts_by_value(table))
    monkeypatch.setattr(eng, "_gate_pass", _gate_always_asks(eng))
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    return eng, agent, out


# The e2 replay's shape: round 1 has the equations right and every trial failing; round 2 fixes the trials and breaks
# an equation.
FIRST = {"equation_tests": True, "trial_checks": False, "known_answers": False}
BROKE_AN_EQUATION = {"equation_tests": False, "trial_checks": True, "known_answers": False}


def test_a_round_that_breaks_a_check_that_passed_is_not_progress_and_the_break_is_named(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, agent, (stop, code, _r) = _run_rounds(tmp_path, monkeypatch, {1: FIRST, 2: BROKE_AN_EQUATION, 3: BROKE_AN_EQUATION},
                                              [1, 2, 3])
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    first, second, third = rounds
    assert "equation_tests" in first["passed"] and first["newly_passed"] == [] and first["newly_failed"] == []
    assert second["compared_with"] == 1
    assert second["newly_passed"] == ["trial_checks"] and second["newly_failed"] == ["equation_tests"]
    assert "trial_checks" in second["passed"] and "equation_tests" not in second["passed"]
    assert third["newly_passed"] == [] and third["newly_failed"] == []
    broke = "the test of each equation against the plan's worked example"
    log = (eng.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")
    assert any("[WARNING]" in line and "broke what passed before" in line and broke in line
               for line in log.splitlines()), "the run log names the check that broke"
    told = agent.prompts[2]
    assert told.index("Your last round broke what passed before (" + broke + ")") < told.index("known_answers")
    assert "broke what passed before" not in agent.prompts[1], "round 1 broke nothing"
    said = stop["exec_result"]["cannot_repair"]
    assert "made no check of FI's pass that failed before" in said
    assert "(passed in an earlier round and fails now: " + broke + ")" in said
    assert code is None and len(agent.prompts) == 3


def test_a_round_that_puts_back_what_it_broke_is_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    put_back = {"equation_tests": True, "trial_checks": True, "known_answers": False}
    every = {"equation_tests": True, "trial_checks": True, "known_answers": True}
    eng, agent, (stop, _code, _r) = _run_rounds(tmp_path, monkeypatch, {1: FIRST, 2: BROKE_AN_EQUATION, 3: put_back, 4: every},
                                               [1, 2, 3, 4])
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert rounds[2]["newly_passed"] == ["equation_tests"] and rounds[2]["newly_failed"] == []
    assert rounds[3]["newly_passed"] == ["known_answers"]
    assert f"its {ab.FIX_ROUNDS} round(s) of fixes before the run are used" in stop["exec_result"]["cannot_repair"]


def test_a_break_followed_by_another_round_that_is_not_progress_stops(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    broke_the_trials = {"equation_tests": True, "trial_checks": False, "known_answers": True}
    eng, agent, (stop, _code, _r) = _run_rounds(tmp_path, monkeypatch, {1: FIRST, 2: BROKE_AN_EQUATION, 3: broke_the_trials},
                                               [1, 2, 3, 3])
    said = stop["exec_result"]["cannot_repair"]
    assert "its round to put back what it broke was not progress either" in said
    assert len(agent.prompts) == 3



# --- a check that judges several equations or known values (backlog -647) ------------------------------------------------


def _equations(failed: list[str], tested: tuple[str, ...] = ("E3", "E5", "E7")) -> code_checks.Verdict:
    """The equation tests' verdict as FI's check gives it: ``tested`` every equation run, ``failed`` those that did not
    agree with the plan's worked example."""
    return code_checks.Verdict("equation_tests", not failed, "equation " + ", ".join(failed) if failed else "agree",
                               {"failed": [{"id": i, "function": f"f_{i}", "status": "mismatch"} for i in failed],
                                "tested": list(tested), "not_tested": []})


def _equation_rounds(table: dict[int, list[code_checks.Verdict]]) -> Any:
    async def check(root: Path, *_a: Any, **_k: Any) -> list[code_checks.Verdict]:
        text = (Path(root) / "code" / "experiment.py").read_text(encoding="utf-8")
        return table[int(text.split("value = ")[1].split()[0])]
    return check


def test_a_round_that_fixes_two_of_three_equations_is_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real study: round 1 had three equations wrong, round 2 fixed two and left one, and the study was stopped as
    "its last round made no check of FI's pass that failed before" (the check of the equations failed both times)."""
    agent = _Agent([_write(v) for v in (1, 2, 3)])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _equation_rounds({
        1: [_equations(["E3", "E5", "E7"])], 2: [_equations(["E7"])], 3: [_equations(["E7"])]}))
    monkeypatch.setattr(eng, "_gate_pass", _gate_always_asks(eng))
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert rounds[1]["newly_passed"] == ["equation_tests:E3", "equation_tests:E5"]
    assert len(agent.prompts) == 3, "round 2 was progress, so the agent got round 3"
    said = stop["exec_result"]["cannot_repair"]
    assert "made no check of FI's pass that failed before" in said, "round 3 fixed nothing, and that still stops"


def test_a_round_that_fixes_one_equation_and_breaks_another_is_not_progress(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _Agent([_write(v) for v in (1, 2, 3)])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _equation_rounds({
        1: [_equations(["E3", "E7"])], 2: [_equations(["E5", "E7"])], 3: [_equations(["E5", "E7"])]}))
    monkeypatch.setattr(eng, "_gate_pass", _gate_always_asks(eng))
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert rounds[1]["newly_failed"] == ["equation_tests:E5"]
    assert "the test of each equation against the plan's worked example (E5)" in stop["exec_result"]["cannot_repair"]


def test_an_equation_no_longer_found_in_the_code_is_not_seen_to_pass() -> None:
    hidden = _equations(["E7"], tested=("E3", "E7"))  # E5 was renamed away: the check no longer runs it
    assert ab.item_results(hidden) == {"equation_tests:E3": True, "equation_tests:E7": False}
    known = code_checks.Verdict("known_answers", False, "x", {"checks": [
        {"name": "a", "passed": True}, {"name": "b", "passed": None}, {"name": "c", "passed": None, "undecided": True}]})
    assert ab.item_results(known) == {"known_answers:a": True, "known_answers:b": False, "known_answers:c": None}
    assert ab.item_results(code_checks.Verdict("equation_tests", None, "none tested", {"not_tested": ["E1"]})) == {}
    # an equation that passed before and is renamed away from FI's test while another is fixed: a break, not progress
    before = {"equation_tests": False, **ab.item_results(_equations(["E3"], tested=("E3", "E5")))}
    after = ab.with_missing_items([(1, before)], {"equation_tests": True,
                                                  **ab.item_results(_equations([], tested=("E3",)))})
    compared = ab.compare_rounds([(1, before)], after)
    assert compared["newly_passed"] == ["equation_tests", "equation_tests:E3"]
    assert compared["newly_failed"] == ["equation_tests:E5"]
    # every equation renamed away: the check finds none to test, and each one that had been tested fails
    none_found = ab.with_missing_items([(1, before)], {"equation_tests": None})
    assert none_found == {"equation_tests": None, "equation_tests:E3": False, "equation_tests:E5": False}
    # a round stopped before the equations were tested leaves them out
    assert ab.with_missing_items([(1, before)], {"run": False}) == {"run": False}


def test_an_equation_renamed_away_is_recorded_as_failed_so_a_later_round_is_compared_with_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 1: E3 wrong, E5 right. Round 2 fixes E3 and renames E5 away from FI's test. Round 3 puts E5 back: that is
    progress against round 2, whose record must hold E5 as failed (or round 2, with no failure recorded, is the best
    round and round 3 shows nothing newly passing)."""
    agent = _Agent([_write(v) for v in (1, 2, 3, 4)])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _equation_rounds({
        1: [_equations(["E3"], tested=("E3", "E5"))], 2: [_equations([], tested=("E3",))],
        3: [_equations([], tested=("E3", "E5"))], 4: [_equations([], tested=("E3", "E5"))]}))
    monkeypatch.setattr(eng, "_gate_pass", _gate_always_asks(eng))
    _first_write(eng, agent)
    asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert rounds[1]["checks"]["equation_tests:E5"] is False and rounds[1]["newly_failed"] == ["equation_tests:E5"]
    assert rounds[2]["newly_passed"] == ["equation_tests:E5"], "round 3 put E5 back"


def test_known_values_judged_on_their_own_when_the_rest_are_undecided_and_two_of_one_name_both_count() -> None:
    undecided = code_checks.Verdict("known_answers", None, "x", {"checks": [
        {"name": "a", "passed": True}, {"name": "b", "passed": None, "undecided": True}]})
    assert ab.item_results(undecided) == {"known_answers:a": True, "known_answers:b": None}, \
        "a passed check counts though the verdict is open; the undecided one is not judged"
    passed_before = {"known_answers": True, "known_answers:a": True, "known_answers:b": True}
    now = ab.with_missing_items([(1, passed_before)], {"known_answers": None, **ab.item_results(undecided)})
    assert ab.compare_rounds([(1, passed_before)], now)["newly_failed"] == [], "undecided is not a break"
    twice = code_checks.Verdict("known_answers", False, "x", {"checks": [
        {"name": "a", "passed": False, "value": 1.0}, {"name": "a", "passed": True}]})
    assert ab.item_results(twice) == {"known_answers:a": False}


def _second_versions(root: Path, statuses: dict[str, str], *, defined: tuple[str, ...] | None = None,
                     changed_since: bool = False) -> dict[str, bool]:
    """FI's record of the second versions with ``statuses``, each agreement reached on the package's model module as it
    is (as :meth:`core.second_impl.SecondImpl._finish` records it), the module defining ``defined`` (every function of
    ``statuses`` by default); ``changed_since``: the module was changed after the agreements."""
    from core import second_impl

    model = root / "code" / "pkg" / "model.py"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text("".join(f"def {n}(x):\n    return x\n\n\n" for n in (statuses if defined is None else defined)),
                     encoding="utf-8")
    sha = second_impl._sha(model)
    second_impl.save(root, {"package": "pkg", "calls": 0, "functions": {
        n: {"status": st, **({"code_sha": sha} if st == second_impl.AGREE else {})} for n, st in statuses.items()}})
    if changed_since:
        model.write_text(model.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
    return ab.second_versions_agreed(root)


def test_a_round_that_fixes_the_function_a_second_version_showed_wrong_and_meets_another_has_made_progress(
        tmp_path: Path) -> None:
    """A real study stopped at round 3 of 5 as 'no progress': round 2's second version showed one function wrong, round 3
    fixed it (FI's record: it agrees now) and the second version then showed another one wrong, and both were judged as
    the one check."""
    first = ab.RepairForAgent(ab.SECOND_VERSION_REPAIR, about="count_dist")
    second = ab.RepairForAgent(ab.SECOND_VERSION_REPAIR, about="integrate_rate")
    assert first.check != second.check and first.node == second.node == ab.SECOND_VERSION_REPAIR
    earlier = [(2, {first.check: False, "implement_seed": True})]
    now = {**_second_versions(tmp_path, {"count_dist": "agree", "integrate_rate": "working"}),
           second.check: False, "implement_seed": True}
    assert ab.compare_rounds(earlier, now)["newly_passed"] == [first.check]
    again = {**_second_versions(tmp_path, {"count_dist": "working"}), first.check: False, "implement_seed": True}
    assert ab.compare_rounds(earlier, again)["newly_passed"] == [], "the same function shown wrong again is no progress"
    assert "integrate_rate" in ab.check_words(second.check) and "second, independently written" in ab.check_words(second.check)
    assert ab.RepairForAgent("implement").check == "implement"


@pytest.mark.parametrize("statuses", [{"count_dist": "working"}, {}],
                         ids=["stopped at an earlier check before it was compared again", "the function was removed"])
def test_a_function_a_second_version_showed_wrong_is_fixed_only_when_it_agrees_again(
        tmp_path: Path, statuses: dict[str, str]) -> None:
    """Not compared again (a round stopped at another check first) or no longer there: its mismatch is not got past."""
    first = ab.RepairForAgent(ab.SECOND_VERSION_REPAIR, about="count_dist")
    now = {**_second_versions(tmp_path, statuses), "implement_protocol": False}
    assert first.check not in ab.compare_rounds([(1, {first.check: False})], now)["newly_passed"]


@pytest.mark.parametrize("kw", [{"changed_since": True}, {"defined": ()}],
                         ids=["the agreement is about code changed since", "the function was removed after it agreed"])
def test_an_agreement_on_other_code_is_not_taken_as_the_fix(tmp_path: Path, kw: dict[str, Any]) -> None:
    """A pass cut short before it compared the function again leaves the agreement of an earlier pass in the record, and a
    removed function keeps its last entry: neither shows the function the second version showed wrong is now right."""
    first = ab.RepairForAgent(ab.SECOND_VERSION_REPAIR, about="count_dist")
    now = {**_second_versions(tmp_path, {"count_dist": "agree"}, **kw), "implement_protocol": False}
    assert first.check not in ab.compare_rounds([(1, {first.check: False})], now)["newly_passed"]


def test_a_second_version_mismatch_saved_by_an_older_fi_is_not_taken_as_fixed_by_its_absence(tmp_path: Path) -> None:
    """An older record names every mismatch alike: a later mismatch of any function is not progress over it; every
    function agreeing on the code as it is now, with none waiting for a repair, is (a resumed quest goes on)."""
    older = [(1, {ab.SECOND_VERSION_REPAIR: False})]
    later = {ab.RepairForAgent(ab.SECOND_VERSION_REPAIR, about="count_dist").check: False}
    assert ab.compare_rounds(older, later)["newly_passed"] == []
    waiting = {**_second_versions(tmp_path, {"count_dist": "agree", "integrate_rate": "working"}),
               ab.RepairForAgent(ab.SECOND_VERSION_REPAIR, about="integrate_rate").check: False}
    assert ab.compare_rounds(older, waiting)["newly_passed"] == [], "a function still waits for its repair"
    agreed = _second_versions(tmp_path, {"count_dist": "agree", "integrate_rate": "agree"})
    assert ab.compare_rounds(older, agreed)["newly_passed"] == [ab.SECOND_VERSION_REPAIR]


def test_the_best_earlier_round_has_the_fewest_failing_checks_and_the_gate_is_passed_by_getting_past_it() -> None:
    earlier = [(1, {"a": True, "b": False, "c": False}), (2, {"a": False, "b": True, "c": True}),
               (3, {"implement_oracle": False, "a": False, "b": False, "c": False})]
    got = ab.compare_rounds(earlier, {"implement_seed": False, "a": True, "b": True, "c": False})
    assert got["best"] == 2 and got["newly_passed"] == ["a"] and got["newly_failed"] == ["c"]
    assert got["still_broken"] == ["c"]
    gate = ab.compare_rounds([(1, {"implement_oracle": False, "a": None})], {"implement_seed": False, "a": None})
    assert gate["newly_passed"] == ["implement_oracle"] and gate["newly_failed"] == []
    assert ab.compare_rounds([], {"a": False}) == {"best": None, "newly_passed": [], "newly_failed": [], "still_broken": []}


# --- what the agent can see -------------------------------------------------------------------------------------------------


PLANTED = "aligns the noiseless-rate recovery check | noiseless_rate_accuracy: 3.747e-15 (not met, not compared)"


def _git(code: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout


def test_the_agents_folder_holds_no_history_of_fis_commits_and_fi_keeps_its_own(tmp_path: Path,
                                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    def looks_then_writes(value: int) -> Callable[[Path], None]:
        def step(folder: Path) -> None:
            text = " ".join(p.read_text(encoding="utf-8", errors="replace") for p in folder.rglob("*") if p.is_file())
            seen.append({"folder": folder, "git": [p for p in folder.rglob("*") if p.name == ".git"],
                         "named": [w for w in ("noiseless_rate_accuracy", "3.747e-15")
                                   if w in text]})
            _write(value)(folder)
        return step

    agent = _Agent([looks_then_writes(1), looks_then_writes(2)])
    eng = _engine(tmp_path, agent=agent)
    code = eng.quest_root / "code"
    (code / "notes.txt").write_text("FI's earlier version\n", encoding="utf-8")
    _git(code, "init", "-q")
    _git(code, "add", "-A")
    _git(code, "commit", "-q", "-m", PLANTED)
    design = {"hypothesis": "h", "protocol": {"grid": {"n": [1, 2]}}}
    asyncio.run(eng._implement_by_agent({"design": design}, {}, []))
    assert "code written by the coding agent" in _git(code, "log", "--format=%s"), "FI's own commit after the write"
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    assert asyncio.run(eng._agent_build({}, "python", {}, code / "experiment.py")) == (None, None, False)
    assert len(seen) == 2
    for round_ in seen:
        assert round_["git"] == [] and round_["named"] == [], round_
        assert eng.quest_root.resolve() not in round_["folder"].resolve().parents and round_["folder"] != code
    assert PLANTED in _git(code, "log", "--format=%B"), "FI's history of code/ is kept"
    assert (code / "experiment.py").read_text(encoding="utf-8").startswith("value = 2")


# A tiny quest whose plan holds values the agent must never see: the worked examples' outputs (5.0 and 12.0, which FI
# computes from the formulas), a known-answer check's expected value (8.0) and two tolerances.
HIDDEN = ("5.0", "12.0", "8.0", "0.000731", "0.000617")
SPRING = {
    "grid": {"c": [0.5, 1.0], "extra": [1, 2]},
    "model": {"summary": "a mass on a damped spring", "equations": [
        {"id": "E1", "formula": "w = sqrt(k / m)", "role": "generates", "source": "derivation", "derivation": "Newton's law",
         "example": {"inputs": {"k": 50.0, "m": 2.0}, "expected_formula": "sqrt(k / m)", "tolerance": 0.000617}},
        {"id": "E2", "formula": "Q = m * w / c", "role": "generates", "source": "derivation", "derivation": "energy ratio",
         "example": {"inputs": {"m": 2.0, "w": 3.0, "c": 0.5}, "expected_formula": "m * w / c"}},
    ]},
    "oracles": [{"name": "quality at one damping", "kind": "closed_form", "check": "Q = m * w / c at c = 0.75",
                 "expected": 8.0, "tolerance": 0.000731, "case": {"c": 0.75, "extra": 1}, "measure": "q"}],
}
WRONG = {
    "spring/__init__.py": "from . import model\n",
    "spring/model.py": "import math\n\n\n# E1\ndef frequency(k, m):\n    return math.sqrt(k * m)\n\n\n"
                       "# E2\ndef quality(m, w, c):\n    return m * w / c\n",
    "simulate.py": "from spring import model\n\n\ndef run_cell(cell):\n"
                   "    return {\"q\": model.quality(2.0, 3.0, cell[\"c\"] * 2) * cell[\"extra\"]}\n",
}


def test_no_expected_value_or_tolerance_of_the_plan_reaches_the_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.execution import SharedInterpreterExecutor

    def writes_the_wrong_code(folder: Path) -> None:
        for rel, text in WRONG.items():
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / rel).write_text(text, encoding="utf-8")
        _write(1)(folder)

    agent = _Agent([writes_the_wrong_code, writes_the_wrong_code, writes_the_wrong_code])
    eng = _engine(tmp_path, agent=agent)
    eng.executor = SharedInterpreterExecutor(python_version="3.11")

    async def no_project(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(eng, "_refresh_code_project", no_project)
    state = {"design": {"hypothesis": "h", "protocol": SPRING}}

    async def gate(*_a: Any) -> tuple[Any, Any, bool]:
        # What the real known-answer check logs before it asks for a repair, its expected value and tolerance included.
        eng._log.warning("[oracle] the check 'quality at one damping' measured 4.0, expected 8.0 within 0.000731")
        eng._log.warning("[equations] E1 (frequency) gave 10.0 where the example gives 5.0 within 0.000617")
        await eng._chat("repair the script; expected 8.0 within 0.000731", node="implement_oracle")
        raise AssertionError("the chat model was asked to repair the agent's code")

    monkeypatch.setattr(eng, "_gate_pass", gate)
    asyncio.run(eng._implement_by_agent(state, {}, []))
    stop, _code, _r = asyncio.run(eng._agent_build(state, sys.executable, None, eng.quest_root / "code" / "experiment.py"))
    assert stop is not None and len(agent.prompts) >= 2, "the checks found the faults and the agent was told"
    feedback = "\n".join(agent.prompts[1:])
    assert "equation E1" in feedback and "quality at one damping" in feedback, "the real verdicts reached the agent"
    for k, prompt in enumerate(agent.prompts):
        for value in HIDDEN:
            assert not re.search(rf"(?<![\d.]){re.escape(value)}(?!\d)", prompt), (k, value, prompt[-1500:])
        assert not re.search(r"7\.31e-0?4|6\.17e-0?4", prompt), (k, prompt[-1500:])


def test_a_round_that_wrote_no_script_is_sent_back_not_a_crash(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A real first round ran out of its 20 minutes before writing any script, and FI's checks then read the missing
    file and stopped the quest on an error."""
    agent = _Agent([lambda code: code.mkdir(parents=True, exist_ok=True), _write(2)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    assert not (eng.quest_root / "code" / "experiment.py").exists()
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "the next round wrote the script and the checks passed"
    assert "There is no `experiment.py`" in agent.prompts[1]


def test_a_study_with_its_simulation_apart_sends_back_one_script_until_simulate_py_defines_the_function(
        tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A real round wrote one script for a study that keeps its simulation apart from the analysis; FI accepted it and
    ran it as it was, so no check that needs FI to call the simulation itself could run."""

    def two_scripts(code: Path) -> None:
        _write(2)(code)
        (code / "simulate.py").write_text("def run_cell(cell):\n    return {'y': 1.0}\n", encoding="utf-8")

    agent = _Agent([_write(2), two_scripts])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr(eng, "_split_on", lambda _state: True)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "the next round moved the simulation into simulate.py and the checks passed"
    assert "`simulate.py` is missing" in agent.prompts[1] and "run_cell(cell)" in agent.prompts[1]
    assert ab.check_words("two_scripts") != "two_scripts"


def _write_grid(values: str) -> Callable[[Path], None]:
    def step(code: Path) -> None:
        _write(2)(code)
        text = (code / "experiment.py").read_text(encoding="utf-8")
        (code / "experiment.py").write_text(f"C_VALUES = {values}\n" + text, encoding="utf-8")
    return step


def test_the_agents_code_is_held_to_the_plans_protocol_and_sent_back_when_it_differs(tmp_path: Path,
                                                                                     monkeypatch) -> None:  # noqa: ANN001
    """The agent's code was never compared with the plan's protocol, so every agent quest showed the protocol check as
    not run and none could show that its script follows the plan."""
    agent = _Agent([_write_grid("[1.0, 3.0]"), _write_grid("[1.0, 2.0]")])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr(eng, "_protocol_of", lambda _state: {"grid": {"c": [1.0, 2.0]}})
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "the next round used the plan's settings and the checks passed"
    assert len(agent.prompts) == 2 and "differs from the plan's protocol" in agent.prompts[1]
    record = json.loads((eng.quest_root / "needs" / "PROTOCOL_CHECK.json").read_text(encoding="utf-8"))
    assert record["status"] == "ok" and record["differences"] == []
    assert ab.check_words("protocol") != "protocol"


def test_with_the_protocol_check_set_to_warn_a_difference_is_recorded_and_the_checks_go_on(tmp_path: Path,
                                                                                           monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write_grid("[1.0, 3.0]")])
    eng = _engine(tmp_path, agent=agent)
    eng.config.engine.protocol_check = "warn"
    monkeypatch.setattr(eng, "_protocol_of", lambda _state: {"grid": {"c": [1.0, 2.0]}})
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False) and len(agent.prompts) == 1
    record = json.loads((eng.quest_root / "needs" / "PROTOCOL_CHECK.json").read_text(encoding="utf-8"))
    assert record["status"] == "warned" and record["differences"]


def test_a_round_fi_did_not_keep_for_reaching_outside_its_folder_is_told_why(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A live round called a script in the home folder; FI kept nothing of it and told the agent only that no script was
    there, so the next round wrote the same code and the quest stopped."""

    def outside(code: Path) -> None:
        _write(2)(code)
        text = (code / "experiment.py").read_text(encoding="utf-8")
        (code / "experiment.py").write_text("import os\nTOOL = os.path.expanduser('~')\n" + text, encoding="utf-8")

    agent = _Agent([outside, _write(2)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    assert coder.last_cheats() and "expanduser" in coder.last_cheats()[0]
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False)
    assert "FI did not keep your last round, because its code reaches outside its folder" in agent.prompts[1]
    assert "expanduser" in agent.prompts[1]


def test_a_round_fi_did_not_keep_for_changing_a_file_it_cannot_read_is_told_why(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A round that changed a file in code/ FI cannot read is not kept; the next round is told that, and not that its
    code reached outside its folder."""

    def changes_native(code: Path) -> None:
        _write(2)(code)
        (code / "native.pyd").write_bytes(b"new payload")

    agent = _Agent([changes_native, _write(2)])
    eng = _engine(tmp_path, agent=agent)
    (eng.quest_root / "code").mkdir(parents=True, exist_ok=True)
    (eng.quest_root / "code" / "native.pyd").write_bytes(b"old payload")
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    assert coder.last_not_kept() and not coder.last_cheats()
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False)
    assert "FI did not keep your last round: code/native.pyd" in agent.prompts[1]
    assert "reaches outside its folder" not in agent.prompts[1]
    assert (eng.quest_root / "code" / "native.pyd").read_bytes() == b"old payload"


def test_what_a_readers_extension_added_beyond_the_protocol_is_not_sent_back_to_the_agent(tmp_path: Path,
                                                                                          monkeypatch) -> None:  # noqa: ANN001
    """A reader asked for one more setting; the agent added it, and the checks before the run told the agent the code
    differed from the plan, so it was asked to take out what the person asked for."""
    agent = _Agent([_write_grid("[1.0, 2.0, 3.0]")])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr(eng, "_protocol_of", lambda _state: {"grid": {"c": [1.0, 2.0]}})
    monkeypatch.setattr(eng, "_skill_files_to_code", lambda _state: [])

    async def no_refresh(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        return None

    monkeypatch.setattr(eng, "_refresh_code_project", no_refresh)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    asyncio.run(eng._implement_by_agent({}, {}, ["the result at c = 3"]))
    record = json.loads((eng.quest_root / "needs" / "PROTOCOL_CHECK.json").read_text(encoding="utf-8"))
    assert record["status"] == "extended_by_person" and record["differences"]
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False) and len(agent.prompts) == 1, "nothing was sent back for the person's setting"
    record = json.loads((eng.quest_root / "needs" / "PROTOCOL_CHECK.json").read_text(encoding="utf-8"))
    assert record["status"] == "extended_by_person"


def test_code_written_again_without_an_extension_is_held_to_the_whole_protocol_again(tmp_path: Path,
                                                                                    monkeypatch) -> None:  # noqa: ANN001
    """An earlier extension's record kept excusing its setting after the code was written again without one (a rewrite
    after the evidence gate): the chat writer's code is held to the frozen protocol then, and so is the agent's."""
    agent = _Agent([_write_grid("[1.0, 2.0, 3.0]"), _write_grid("[1.0, 2.0, 3.0]"), _write_grid("[1.0, 2.0]")])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr(eng, "_protocol_of", lambda _state: {"grid": {"c": [1.0, 2.0]}})
    monkeypatch.setattr(eng, "_skill_files_to_code", lambda _state: [])

    async def no_refresh(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        return None

    monkeypatch.setattr(eng, "_refresh_code_project", no_refresh)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    asyncio.run(eng._implement_by_agent({}, {}, ["the result at c = 3"]))
    asyncio.run(eng._implement_by_agent({}, {}, []))
    assert eng._goes_beyond_protocol_by_request() == []
    asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert len(agent.prompts) == 3 and "differs from the plan's protocol" in agent.prompts[2]


# --- faults another model found, one check each ------------------------------------------------------------------------
#
# A live agent quest: round 1 fixed the fault another model had found and FI's test had shown; the reading of round 2's
# code found and showed another one. The gate reports both the same way ("a fault another model found in the code and
# FI's test showed did not pass"), so round 2 looked like no progress and the quest stopped with four rounds left,
# and the agent was never told which fault, nor shown the test.


def _issue(fid: str, flagged: bool, outcome: str) -> dict[str, Any]:
    return {"id": fid, "demonstrated": True, "outcome": outcome, "readings": [{"n": 1, "status":
            "open" if flagged else "gone"}], "changes_result": True, "severity": "medium", "file": "experiment.py",
            "statement": f"[medium] Where: experiment.py:3\n   What is wrong: the interval of {fid} is the wrong one",
            "test": f".fi/finding_tests/{fid}_1.py", "failure": f"test_{fid}: the interval is not the plan's"}


def test_a_round_that_fixes_one_shown_fault_while_another_is_shown_is_progress_and_the_fault_is_sent(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _Agent([_write(1), _write(2), _write(3)], says=["done", "fixed A", "fixed B"])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    tests = eng.quest_root / ".fi" / "finding_tests"
    tests.mkdir(parents=True, exist_ok=True)
    for fid in ("F-a", "F-b"):
        (tests / f"{fid}_1.py").write_text(f"def test_{fid.replace('-', '_')}():\n    assert False\n", encoding="utf-8")
    records = {1: [_issue("F-a", True, "open")],
               2: [_issue("F-a", False, "no longer flagged"), _issue("F-b", True, "open")],
               3: [_issue("F-a", False, "no longer flagged"), _issue("F-b", False, "fixed")]}
    inner = _gate_wanting(eng, lambda v: None if v == 3 else "implement.finding_repair")

    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> Any:
        value = int((eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8").split("value = ")[1].split()[0])
        (eng.quest_root / ".fi" / "code_review.json").write_text(
            json.dumps({"issues": {i["id"]: i for i in records[value]}}), encoding="utf-8")
        return await inner(state, py, exec_env, seed_path)

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "fixing one shown fault is progress: the agent got its round for the next one"
    assert len(agent.prompts) == 3
    told = agent.prompts[2]
    assert "the interval of F-b is the wrong one" in told and "def test_F_b" in told and "F-a" not in told
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert rounds[1]["newly_passed"] == ["finding F-a"]


def _with_finding_gate(eng: Engine, records: dict[int, list[dict[str, Any]]], ends: list[bool]) -> Callable[..., Any]:
    """The reading's part of the checks as the engine makes it: what is shown and not repaired is handed over."""
    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> Any:
        value = int((eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8").split("value = ")[1].split()[0])
        record = {"issues": {i["id"]: i for i in records[value]}}
        eng._log.warning("[plan] a line about the plan alone")
        ends.append(bool(getattr(eng, "_no_agent_round_after", False)))
        (eng.quest_root / ".fi" / "code_review.json").write_text(json.dumps(record), encoding="utf-8")
        eng._findings_to_agent([i for i in record["issues"].values() if i["outcome"] == "open"])
        (eng.quest_root / ".fi" / "code_review.json").write_text(json.dumps(record), encoding="utf-8")
        return None, None, False
    return gate


def test_shown_faults_go_to_the_agent_in_one_round_and_one_it_does_not_repair_stops_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _Agent([_write(1), _write(2)], says=["done", "I do not see the fault"])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    both = [_issue("F-a", True, "open"), _issue("F-b", True, "open")]
    ends: list[bool] = []
    monkeypatch.setattr(eng, "_gate_pass", _with_finding_gate(eng, {1: both, 2: both}, ends))
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "a fault only another model sees is written down, and the study goes on"
    assert len(agent.prompts) == 2 and ends == [False, False, True]
    told = agent.prompts[1]
    assert "the interval of F-a is the wrong one" in told and "the interval of F-b is the wrong one" in told
    assert "a line about the plan alone" not in told
    left = json.loads((eng.quest_root / ".fi" / "code_review.json").read_text(encoding="utf-8"))["issues"]
    assert {i["outcome"] for i in left.values()} == {"not repaired"}


def test_a_for_loop_over_literals_in_the_agents_code_is_a_note_not_a_difference_sent_back(tmp_path: Path,
                                                                                         monkeypatch) -> None:  # noqa: ANN001
    """A loop over fixed values is read as the grid only by guessing from code; the chat writer's repair already leaves it
    out (check_repairable), and the agent's code is held to the same reading: it is noted, never sent back."""
    def loop_only(code: Path) -> None:
        _write(2)(code)
        text = (code / "experiment.py").read_text(encoding="utf-8")
        (code / "experiment.py").write_text("for c in (1.0, 3.0):\n    pass\n" + text, encoding="utf-8")

    agent = _Agent([loop_only])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr(eng, "_protocol_of", lambda _state: {"grid": {"c": [1.0, 2.0]}})
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False) and len(agent.prompts) == 1, "the loop's values sent the code back"
    record = json.loads((eng.quest_root / "needs" / "PROTOCOL_CHECK.json").read_text(encoding="utf-8"))
    assert record["status"] == "ok" and record["differences"] == [] and record["notes"]


# --- a round that changes the layout, the stop's words and the round counts (backlog -610) -------------------------------


def _two_scripts_with_trials(code: Path) -> None:
    _write(2)(code)
    (code / "simulate.py").write_text("def run_trial(cell, trial_id, seed):\n    return {'y': 1.0}\n", encoding="utf-8")


def test_a_round_that_changes_how_the_code_is_laid_out_is_not_judged_on_the_old_setup(tmp_path: Path,
                                                                                    monkeypatch) -> None:  # noqa: ANN001
    """A live first round was not kept, so the run step set up for one script; the next rounds wrote simulate.py with
    ``run_trial`` and were judged, and run, as one script: the analysis ran alone and failed on FI's own setup."""
    agent = _Agent([lambda code: code.mkdir(parents=True, exist_ok=True), _two_scripts_with_trials])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr(eng, "_split_on", lambda _state: True)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    layout = eng._script_layout({})
    assert layout == (False, frozenset())
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py", layout=layout))
    assert out[0] is ab.LAYOUT_CHANGED, "the new layout goes back to the run step's setup, not to the old checks"
    assert len(agent.prompts) == 2
    assert eng._script_layout({}) == (True, frozenset({"run_trial"}))
    assert "run_trial" in ab.layout_words(eng._script_layout({})) and ab.layout_words(layout) == "one script"


def test_the_run_step_sets_up_again_when_a_round_changed_the_layout(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    from unittest.mock import AsyncMock

    from core.execution import ExecutionResult

    eng = _engine(tmp_path)
    (eng.quest_root / "code" / "experiment.py").write_text("print('RESULT_JSON: {}')\n", encoding="utf-8")
    (eng.quest_root / "figures").mkdir(exist_ok=True)
    monkeypatch.setattr(eng, "_split_on", lambda _state: True)
    ok = ExecutionResult(returncode=0, stdout="", stderr="", duration_s=0.05)
    eng.executor.install = AsyncMock(return_value=ok)  # type: ignore[method-assign]
    eng.executor.execute = AsyncMock(return_value=ok)  # type: ignore[method-assign]
    calls: list[tuple[Any, Path]] = []
    stop = eng._stop_before_run("stopped here for the test", "cannot_repair")

    async def build(_state: Any, _py: Any, _env: Any, seed_path: Path, *, layout: Any = None) -> tuple[Any, Any, bool]:
        calls.append((layout, seed_path))
        if len(calls) == 1:  # the agent's round wrote simulate.py with the function FI calls
            _two_scripts_with_trials(eng.quest_root / "code")
            return ab.LAYOUT_CHANGED, None, False
        return stop, None, False

    monkeypatch.setattr(eng, "_agent_build", build)
    out = asyncio.run(eng._node_execute({"deps": []}))
    assert out is stop
    assert [c[0] for c in calls] == [(False, frozenset()), (True, frozenset({"run_trial"}))]
    assert calls[1][1].name == "simulate.py", "the checks of the new code read the simulation"
    assert eng._trial_mode is True
    log = (eng.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")
    assert "changed how the code is laid out" in log


def test_a_check_that_sent_the_code_back_before_the_run_is_named_with_its_own_words(tmp_path: Path,
                                                                                   monkeypatch) -> None:  # noqa: ANN001
    """A live stop read "Running the code failed:" and nothing after it: the code had not run; FI's small run had sent it
    back, and only the first line of that finding, a heading, was kept."""
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    sent = ("FI ran the simulation on a small case before the study and compared what it gave with the frozen plan:\n"
            "- FI's small run: `y` came back as one number per value of `h`, but the plan declares it one number per run.")

    async def gate(*_a: Any) -> tuple[Any, Any, bool]:
        return eng._code_review_failed_run(sent, script="simulate.py"), None, False

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    said = stop["exec_result"]["cannot_repair"]
    assert "came back as one number per value of `h`" in said
    assert "Running the code failed" not in said, "the code did not run; a check sent it back"
    assert any("came back as one number" in t for t in stop["exec_result"]["cannot_repair_tried"])
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert rounds[0]["checks"] == {ab.CODE_WRITTEN: True, "before_run": False} and "came back as one number" in agent.prompts[1]


def test_a_failed_run_with_no_error_text_still_says_what_failed(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    failed = eng._stop_before_run("unused", "cannot_repair")
    failed["exec_result"] = {"returncode": 3, "stderr_tail": "", "stdout_tail": ""}
    failed.pop("exec_give_up_reason", None)

    async def gate(*_a: Any) -> tuple[Any, Any, bool]:
        return failed, None, False

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    said = stop["exec_result"]["cannot_repair"]
    assert "Running the code failed (exit code 3): it printed no error message." in said


def test_repairs_before_the_freeze_do_not_take_the_round_of_the_studys_own_run(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Two live studies: a failure before the freeze took round 5 of 5, and the study's own run, an hour or four later,
    failed with no round left."""
    agent = _Agent([_write(v) for v in range(1, 9)])
    eng = _engine(tmp_path, agent=agent)
    _first_write(eng, agent)
    failed = {"returncode": 1, "stderr_tail": "ZeroDivisionError", "stdout_tail": ""}
    reflect = lambda: asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 1, "1", "", failed, {}))  # noqa: E731
    before = ab.FIX_ROUNDS + ab.AFTER_FREEZE_ROUNDS
    assert all(reflect().get("exec_patch_pending") for _ in range(before))
    assert "rounds are used" in reflect()["exec_give_up_reason"], "before the freeze the count stands"
    monkeypatch.setattr(ab._frozen, "load", lambda _root: {"frozen": True})
    assert reflect().get("exec_patch_pending") is True
    assert "round after the freeze is used" in reflect()["exec_give_up_reason"]
    assert len(agent.prompts) == 1 + before + 1 and ab.after_freeze_rounds(eng.quest_root) == 1


def test_a_round_given_to_the_runs_failure_does_not_use_up_a_round_of_fixes_before_the_run(tmp_path: Path,
                                                                                          monkeypatch) -> None:  # noqa: ANN001
    """A live quest stopped saying its 3 rounds of fixes before the run were used, at round 4 of 5: two had been fixes
    before the run and one was the round after the freeze."""
    agent = _Agent([_write(v) for v in (1, 2, 3, 4, 5)])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _verdicts_by_value(
        {1: {"x": False, "y": False}, 2: {"x": True, "y": False}, 4: {"x": True, "y": True}}))

    async def gate(*_a: Any) -> tuple[Any, Any, bool]:
        text = (eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8")
        if int(text.split("value = ")[1].split()[0]) in (3, 5):
            return None, None, False
        await eng._chat("repair the script so the check passes", node="implement_oracle")
        raise AssertionError("the chat model was asked to repair the agent's code")

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    seed = eng.quest_root / "code" / "experiment.py"
    assert asyncio.run(eng._agent_build({}, "python", {}, seed)) == (None, None, False), "round 3 passed"
    monkeypatch.setattr(ab._frozen, "load", lambda _root: {"frozen": True})
    failed = {"returncode": 1, "stderr_tail": "ZeroDivisionError", "stdout_tail": ""}
    patch = asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 1, "1", "", failed, {}))
    assert patch["exec_patch_pending"] is True
    out = asyncio.run(eng._agent_build({}, "python", {}, seed))
    assert out == (None, None, False), "round 5 of 5 was the agent's to use, and its code passed"
    assert len(agent.prompts) == 5
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert [r.get("after_freeze", False) for r in rounds] == [False, False, False, True, False]
    assert ab.fixes_before_the_run(eng.quest_root) == 3 and ab.after_freeze_rounds(eng.quest_root) == 1


def test_the_stop_for_the_rounds_before_the_run_names_the_round_as_the_run_log_does(tmp_path: Path,
                                                                                  monkeypatch) -> None:  # noqa: ANN001
    nodes = {1: "implement_oracle", 2: "implement_protocol", 3: "implement_seed", 4: "implement_figures"}
    agent = _Agent([_write(1), _write(2), _write(3), _write(4)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, lambda v: nodes.get(v)))
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    coder = asyncio.run(eng._code_agent())
    said = stop["exec_result"]["cannot_repair"]
    assert f"its {ab.FIX_ROUNDS} round(s) of fixes before the run are used (round {coder.rounds_made()} of " \
           f"{coder.total_rounds};" in said
    log = (eng.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")
    assert f"(round {coder.rounds_made()} of {coder.total_rounds})" in log, "the run log counts the same rounds"


def test_a_finding_on_one_line_keeps_the_words_after_its_heading() -> None:
    assert ab.one_line("FI compared it with the plan:\n- `y` is one number per value") == (
        "FI compared it with the plan: - `y` is one number per value")
    assert ab.one_line("x" * 400).endswith("…") and len(ab.one_line("x" * 400)) == 300


def _sent_back_by(eng: Engine, by_value: dict[int, tuple[str, str]]) -> Callable[..., Any]:
    """A stand-in for the checks before the run: for ``value = <n>``, the check ``by_value[n][0]`` sends the code back with
    the text ``by_value[n][1]`` (as ``Engine._code_review_failed_run`` with ``check``); a value not listed passes."""
    async def gate(*_a: Any) -> tuple[Any, Any, bool]:
        text = (eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8")
        value = int(text.split("value = ")[1].split()[0])
        if value not in by_value:
            return None, None, False
        check, said = by_value[value]
        failed = eng._code_review_failed_run(said, script="simulate.py")
        failed["exec_result"]["check"] = check  # what each check's own send-back carries
        return failed, None, False
    return gate


def test_a_round_that_fixes_one_check_before_the_run_and_meets_another_is_progress(tmp_path: Path,
                                                                                  monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(2), _write(3)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _sent_back_by(eng, {
        1: ("fis_stub", "FI read derive.py before the run: `y` is computed by no function yet."),
        2: ("small_run_plan", "FI ran the simulation on a small case:\n- `y` came back as one number per value of `h`.")}))
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "round 2 fixed the stub and met FI's small run; round 3 fixed that"
    assert len(agent.prompts) == 3 and "came back as one number per value of `h`" in agent.prompts[2]
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert len(rounds[1]["newly_passed"]) == 1 and rounds[1]["newly_passed"][0].startswith("before_run:fis_stub:")
    assert ab.check_words("before_run:small_run_plan") == "FI's small run of the simulation compared with the plan"


def test_the_same_check_before_the_run_sending_the_code_back_again_is_not_progress(tmp_path: Path,
                                                                                  monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(2), _write(3)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    said = "FI ran the simulation on a small case:\n- `y` came back as one number per value of `h`."
    monkeypatch.setattr(eng, "_gate_pass", _sent_back_by(eng, {1: ("small_run_plan", said), 2: ("small_run_plan", said)}))
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert "made no check of FI's pass that failed before" in stop["exec_result"]["cannot_repair"]
    assert len(agent.prompts) == 2


def test_a_long_finding_reaches_the_agent_with_its_opening_and_the_stop_record_keeps_it_whole(tmp_path: Path,
                                                                                             monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    long = ("FI ran the simulation on a small case and compared it with the plan:\n"
            + "".join(f"- setting {i}: every trial returned the same value.\n" for i in range(300))
            + "- `y` came back as one number per value of `h`.")
    assert len(long) > 8000
    monkeypatch.setattr(eng, "_gate_pass", _sent_back_by(eng, {1: ("small_run_plan", long)}))
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    sent = agent.prompts[1]
    assert "FI ran the simulation on a small case and compared it with the plan:" in sent, "the opening is kept"
    assert "came back as one number per value of `h`" in sent and "characters left out" in sent
    findings = stop["exec_result"]["cannot_repair_findings"]
    assert findings[0].startswith("FI ran the simulation") and "per value of `h`" in findings[0]
    out = asyncio.run(eng._node_stuck_no_findings({"evidence_assessment": {"stuck_reason": "cannot_repair"},
                                                   "exec_result": stop["exec_result"], "exec_reflect_iter": 1}))
    record = json.loads((eng.quest_root / "needs" / "STUCK.json").read_text(encoding="utf-8"))
    assert record["findings"] == findings and out["stuck"]["findings"] == findings
    assert len(record["problem"]) < 1000, "the plain line stays short"


def test_the_round_after_the_freeze_is_marked_before_the_agent_starts(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A quest stopped while the round after the freeze ran: on resume that round counted against the rounds of fixes
    before the run, because its mark was written only after the agent returned."""
    seen: list[Any] = []

    def during(code: Path) -> None:  # the agent's round: what the record says while it runs
        seen.append(ac.AgentCoder(eng.quest_root, agent).load()["rounds"][-1].get("after_freeze"))
        _write(2)(code)

    agent = _Agent([_write(1), during])
    eng = _engine(tmp_path, agent=agent)
    _first_write(eng, agent)
    monkeypatch.setattr(ab._frozen, "load", lambda _root: {"frozen": True})
    failed = {"returncode": 1, "stderr_tail": "ZeroDivisionError", "stdout_tail": ""}
    asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 1, "1", "", failed, {}))
    assert seen == [True], "the record says the round is the one after the freeze while it runs"
    assert ab.fixes_before_the_run(eng.quest_root) == 0


def test_a_round_that_fixes_one_of_several_faults_one_check_finds_is_progress(tmp_path: Path,
                                                                             monkeypatch) -> None:  # noqa: ANN001
    """FI's stub check asks for the first of several functions still its stub: a round that writes it and meets the
    next is progress, not "no check newly passes"."""
    agent = _Agent([_write(1), _write(2), _write(3)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _sent_back_by(eng, {
        1: ("fis_stub", "FI read derive.py before the run: `y` is computed by no function yet (`f_y` is FI's stub). "
                        "Write `f_y`."),
        2: ("fis_stub", "FI read derive.py before the run: `z` is computed by no function yet (`f_z` is FI's stub). "
                        "Write `f_z`.")}))
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "round 2 wrote `f_y` and met `f_z`; round 3 wrote that"
    assert len(agent.prompts) == 3 and "Write `f_z`" in agent.prompts[2]
    # numbers and spacing are not a new finding
    assert ab.before_run_check("small_run_plan", "`y` has 3  values") == ab.before_run_check("small_run_plan",
                                                                                            "`y` has 9 values")


def test_a_stop_record_keeps_its_findings_within_a_bound(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    huge = ["A fault another model found, which FI's test shows: " + f"fixture {i} " * 4000 + "how it failed: the end."
            for i in range(8)]

    def shown(_state: Any, found: list[str], checks: dict[str, Any]) -> None:
        found.extend(huge)
        checks["finding F-1"] = False

    monkeypatch.setattr(eng, "_shown_findings", shown)
    monkeypatch.setattr(eng, "_gate_pass", _sent_back_by(eng, {1: ("small_run_plan", "FI ran the simulation: `y` is off.")}))
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    kept = stop["exec_result"]["cannot_repair_findings"]
    assert kept[0] == "FI ran the simulation: `y` is off.", "the earliest finding is kept whole"
    assert all(len(f) <= ab.FINDING_CHARS for f in kept)
    assert kept[1].startswith("A fault another model found") and kept[1].endswith("how it failed: the end.")
    assert sum(len(f) for f in kept) <= ab.RECORD_CHARS + 200 and "more finding(s) left out" in kept[-1]


# --- a round stopped at its time limit (backlog -615) ---------------------------------------------------------------------


class _CappedAgent(_Agent):
    """A stand-in agent whose rounds in ``capped`` (0 = the first write) are stopped at the time limit, as the runner says
    of a real one (``timed_out``, the limit's seconds); what the round's step wrote is kept, as FI keeps it."""

    def __init__(self, steps: list[Callable[[Path], None]], capped: set[int]) -> None:
        super().__init__(steps)
        self.capped = capped
        self.limits: list[float] = []

    async def run(self, prompt: str, *, cwd: Path, session_id: str | None, timeout_s: float) -> ac.RunnerOutput:
        k = len(self.prompts)
        self.limits.append(timeout_s)
        out = await super().run(prompt, cwd=cwd, session_id=session_id, timeout_s=timeout_s)
        if k in self.capped:
            return ac.RunnerOutput(exit_code=-1, timed_out=True, duration_s=timeout_s,
                                   stderr_tail=f"(stopped after {timeout_s:g} s)")
        return out


def _no_script(code: Path) -> None:
    code.mkdir(parents=True, exist_ok=True)
    (code / "_trial.py").write_text("print('a trial run of my own')\n", encoding="utf-8")


def test_two_rounds_stopped_at_the_time_limit_before_the_code_was_written_get_the_next_round(
        tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A real study: the first two rounds were stopped at 20 minutes before experiment.py was written, and FI stopped the
    study at round 2 of 5 as "its last round made no check of FI's pass that failed before"."""
    agent = _CappedAgent([_no_script, _no_script, _write(2)], capped={0, 1})
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "round 3 wrote the script and FI's checks passed it"
    assert len(agent.prompts) == 3
    assert agent.limits == [ab.ROUND_S] * 3
    assert "FI stopped your last round at its limit of 20 minutes" in agent.prompts[2]
    assert "There is no `experiment.py`" in agent.prompts[2]


def test_a_round_that_ended_by_itself_and_again_wrote_no_code_still_stops(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_no_script, _no_script, _write(2)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    said = stop["exec_result"]["cannot_repair"]
    assert "made no check of FI's pass that failed before" in said and "stopped at its limit" not in said
    assert len(agent.prompts) == 2


def test_a_round_stopped_at_the_limit_after_rounds_that_did_the_same_ends_on_the_time_for_the_code(
        tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    # Three rounds of 20 minutes pass the 45 minutes for the code: the stop says so, and that the last round was stopped.
    agent = _CappedAgent([_no_script, _no_script, _no_script, _write(2)], capped={0, 1, 2})
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    said = stop["exec_result"]["cannot_repair"]
    assert f"its {ab.TOTAL_S // 60} minutes for the code are used" in said
    assert "its last round was stopped at its limit of 20 minutes" in said
    assert len(agent.prompts) == 3


def test_the_round_that_first_writes_the_code_is_progress_even_when_its_run_fails(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A real study: round 1 left no script, round 2 wrote the whole code and its first run failed; both were judged as
    the failing check ``run``, so FI stopped at round 2 as no progress."""
    agent = _Agent([_no_script, _write(1), _write(2)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)

    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        text = (eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8")
        if "value = 2" in text:
            return None, None, False
        # the run itself failed (no check sent the code back before it): the check ``run``
        return {"exec_result": {"returncode": 1, "stderr_tail": "Traceback (most recent call last):\n"
                                "ValueError: bad shape"}}, None, False

    monkeypatch.setattr(eng, "_gate_pass", gate)
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "round 3 fixed the run"
    assert len(agent.prompts) == 3
    rounds = json.loads((eng.quest_root / ac.RECORD).read_text(encoding="utf-8"))["rounds"]
    assert rounds[1]["newly_passed"] == [ab.CODE_WRITTEN]


def test_writing_the_script_is_its_own_check_and_a_failed_run_after_it_is_not_the_same_check() -> None:
    no_code = {ab.CODE_WRITTEN: False}
    code = {ab.CODE_WRITTEN: True, "run": False}
    assert ab.compare_rounds([(1, no_code)], dict(code))["newly_passed"] == [ab.CODE_WRITTEN]
    assert ab.compare_rounds([(1, no_code)], dict(no_code))["newly_passed"] == []
    assert ab.check_words(ab.CODE_WRITTEN) != ab.check_words("run")


def test_the_agents_task_states_the_time_limit_of_its_rounds(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1)])
    eng = _engine(tmp_path, agent=agent)

    async def no_project(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(eng, "_refresh_code_project", no_project)
    asyncio.run(eng._implement_by_agent({"design": {"hypothesis": "h"}}, {}, []))
    task = agent.prompts[0]
    assert "is stopped after 20 minutes" in task and "$round_limit" not in task
    assert ab.round_limit_words(ab.ROUND_S) == "20 minutes"


def test_writing_the_code_is_progress_once_and_a_round_that_then_changes_nothing_stops(tmp_path: Path,
                                                                                      monkeypatch) -> None:  # noqa: ANN001
    # Round 1 left no script; round 2 wrote it and failed two checks; round 3 changed nothing. Against round 1 (one
    # failing check) round 3 would "newly pass" the script again: the best earlier round is one that left code.
    agent = _Agent([_no_script, _write(2), _write(2), _write(2)])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _verdicts_by_value({2: {"equation_tests": True,
                                                                              "known_answers": False}}))
    monkeypatch.setattr(eng, "_gate_pass", _gate_always_asks(eng))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    # the gate at its own end still asks for a repair here, so the no-progress stop this test is about decides
    _gate_end_stub(eng, "repair")
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert "made no check of FI's pass that failed before" in stop["exec_result"]["cannot_repair"]
    assert len(agent.prompts) == 3
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert rounds[1]["newly_passed"] == [ab.CODE_WRITTEN] and rounds[2]["compared_with"] == 2
    got = ab.compare_rounds([(1, {ab.CODE_WRITTEN: False}), (2, {ab.CODE_WRITTEN: True, "run": False, "k": False})],
                            {ab.CODE_WRITTEN: True, "run": False, "k": False})
    assert got["best"] == 2 and got["newly_passed"] == []


def test_a_no_script_round_saved_by_an_older_fi_is_read_as_one_and_an_unreadable_one_is_not_compared(
        tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A quest resumed across the change: its round 1 was saved as ``{"run": False}`` (the missing script); round 2 wrote
    the code and its run failed. Read as it was saved, round 2 made "no progress", the failure this change fixes."""
    agent = _Agent([_no_script, _write(1), _write(2)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)

    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        if "value = 2" in (eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8"):
            return None, None, False
        return {"exec_result": {"returncode": 1, "stderr_tail": "ValueError: bad shape"}}, None, False

    monkeypatch.setattr(eng, "_gate_pass", gate)
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    record = coder.load()
    record["rounds"][0].update({"checks": {"run": False}, "found": [
        "There is no `experiment.py` in the folder: the code was not written. Write `experiment.py` first."]})
    coder._save(record)
    asyncio.run(coder.continue_("There is no `experiment.py` in the folder"))
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False) and len(agent.prompts) == 3, "round 2 was progress; round 3 fixed the run"

    record = coder.load()
    record["rounds"][0].pop("found")
    coder._save(record)
    assert [n for n, _c in ab.judged_rounds(eng.quest_root)] == [2], "a saved {run: False} with no finding: unknown"
    record["rounds"][0]["found"] = ["Running the code failed (exit code 1): ValueError"]
    coder._save(record)
    assert ab.judged_rounds(eng.quest_root)[0] == (1, {"run": False, ab.CODE_WRITTEN: True})


def test_a_round_stopped_at_its_limit_does_not_take_the_place_of_the_round_that_must_put_back_a_break(
        tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    # Round 2 broke the equations; round 3 was stopped at its limit; round 4 passes the known answers and breaks the trials
    # instead of putting the equations back: it is the round after the break, and it is not progress.
    other = {"equation_tests": False, "trial_checks": False, "known_answers": True}
    agent = _CappedAgent([_write(v) for v in (1, 2, 3, 4, 5)], capped={2})
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _verdicts_by_value(
        {1: FIRST, 2: BROKE_AN_EQUATION, 3: BROKE_AN_EQUATION, 4: other, 5: other}))
    monkeypatch.setattr(eng, "_gate_pass", _gate_always_asks(eng))
    coder = asyncio.run(eng._code_agent())
    asyncio.run(coder.write("write the study"))
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert "its round to put back what it broke was not progress either" in stop["exec_result"]["cannot_repair"]
    assert len(agent.prompts) == 4


def test_a_repair_after_the_freeze_stopped_at_its_limit_gets_the_next_round(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _CappedAgent([_write(1), lambda _code: None, _write(2)], capped={1})
    eng = _engine(tmp_path, agent=agent)
    _first_write(eng, agent)
    monkeypatch.setattr(ab._frozen, "load", lambda _root: {"frozen": True})
    failed = {"returncode": 1, "stderr_tail": "ZeroDivisionError", "stdout_tail": ""}
    patch = asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 1, "1", "", failed, {}))
    assert "exec_give_up_reason" not in patch and patch["exec_patch_pending"] is True
    assert patch["code"].startswith("value = 2") and len(agent.prompts) == 3
    assert "FI stopped your last round at its limit of 20 minutes" in agent.prompts[2]
    assert "ZeroDivisionError" in agent.prompts[2]


def test_the_repair_of_an_analysis_alone_ends_while_there_is_time_to_run_it_again(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    seen: list[float] = []

    class Timed(_Agent):
        async def run(self, prompt: str, *, timeout_s: float, **kw: Any) -> Any:
            seen.append(timeout_s)
            return await super().run(prompt, timeout_s=timeout_s, **kw)

    agent = Timed([_write(1), _write(2), _write(3)])
    eng = _engine(tmp_path, agent=agent)
    _first_write(eng, agent)
    monkeypatch.setattr(eng, "_time_room_s", lambda: 540.0)
    failed = {"returncode": 1, "stderr_tail": "AttributeError", "stdout_tail": "", "failed_script": "experiment.py",
              "analysis_s": 17.0, "duration_s": 7000.0}
    patch = asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 1, "1", "", failed, {}))
    assert patch["exec_patch_pending"] is True and seen[-1] == 523.0
    assert "stopped after 8 minutes" in agent.prompts[-1]
    # the simulation failed: the round is the usual one
    asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 1, "1", "", {**failed, "failed_script": "simulate.py"}, {}))
    assert seen[-1] == ab.ROUND_S and "little time left" not in agent.prompts[-1]


def test_a_quest_saved_before_the_round_limit_was_stated_keeps_its_agent_record_on_resume(tmp_path: Path,
                                                                                           monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(9)])
    eng = _engine(tmp_path, agent=agent)

    async def no_project(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(eng, "_refresh_code_project", no_project)
    state: dict[str, Any] = {"design": {"hypothesis": "h"}}
    asyncio.run(eng._code_agent())
    full = eng._agent_task(state, {})
    older = eng._agent_task(state, {}, round_limit=False)
    line = next(x for x in full.splitlines(keepends=True) if "is stopped after 20 minutes" in x)
    assert full.replace(line, "", 1) == older, "the older task is the task without that one line"
    _write(1)(eng.quest_root / "code")
    saved = {"task": older, "task_sha": ac._sha(older.encode("utf-8")), "session_id": "s1", "fixes": 1,
             "write_done": True, "rounds": [{"n": 1, "kind": "write", "status": "done", "duration_s": 300.0},
                                            {"n": 2, "kind": "fix", "status": "done", "duration_s": 60.0}]}
    (eng.quest_root / ac.RECORD).parent.mkdir(parents=True, exist_ok=True)
    (eng.quest_root / ac.RECORD).write_text(json.dumps(saved), encoding="utf-8")
    asyncio.run(eng._implement_by_agent(state, {}, []))
    assert agent.prompts == [], "the saved write is this task: nothing is written again"
    kept = json.loads((eng.quest_root / ac.RECORD).read_text(encoding="utf-8"))
    assert kept["session_id"] == "s1" and kept["fixes"] == 1 and len(kept["rounds"]) == 2


def test_a_repair_after_the_freeze_stopped_at_its_limit_starts_no_round_once_the_time_for_the_code_is_used(
        tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    # 44 minutes used before the run; the repair after the freeze is stopped at 20 minutes: no further round starts.
    agent = _CappedAgent([_write(1), lambda _code: None, _write(2)], capped={1})
    eng = _engine(tmp_path, agent=agent)
    _first_write(eng, agent)
    record = json.loads((eng.quest_root / ac.RECORD).read_text(encoding="utf-8"))
    record["rounds"][0]["duration_s"] = 44 * 60.0
    (eng.quest_root / ac.RECORD).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(ab._frozen, "load", lambda _root: {"frozen": True})
    failed = {"returncode": 1, "stderr_tail": "ZeroDivisionError", "stdout_tail": ""}
    patch = asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 1, "1", "", failed, {}))
    assert len(agent.prompts) == 2, "the stopped repair round, and no round after it"
    said = patch["exec_give_up_reason"]
    assert f"its {ab.TOTAL_S // 60} minutes for the code are used" in said and "stopped at its limit" in said


# --- the known-answer gate in agent mode -----------------------------------------------------------------------------------


def _gate_failing(eng: Engine, failing: dict[int, tuple[str, ...]],
                  passing: dict[int, tuple[str, ...]] | None = None) -> Callable[..., Any]:
    """A stand-in for the known-answer gate: for ``value = v`` the checks ``failing[v]`` fail (none: the code passes) and
    ``passing[v]`` were measured passing; the gate names both before it asks for a repair, as the real one does
    (``Engine._oracle_failing``, ``Engine._oracle_passing``)."""
    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        text = (eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8")
        value = int(text.split("value = ")[1].split()[0])
        names = failing.get(value, ())
        if not names:
            return None, None, False
        eng._oracle_failing = names  # type: ignore[attr-defined]
        eng._oracle_passing = (passing or {}).get(value, ())  # type: ignore[attr-defined]
        await eng._chat("repair the script so the checks pass", node="implement_oracle")
        raise AssertionError("the chat model was asked to repair the agent's code")
    return gate


def test_a_round_that_fixes_one_of_two_failing_known_answers_is_progress(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A real study stopped as "no progress" after a round that fixed one of its two failing known-answer checks: the gate
    was one check for the agent, failing in both rounds."""
    agent = _Agent([_write(1), _write(2), _write(3)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_failing(eng, {1: ("lit", "limit"), 2: ("limit",)}, {2: ("lit",)}))
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "the round that fixed one check was progress, and the next one passed"
    rounds = ac.AgentCoder(eng.quest_root, agent).load()["rounds"]
    assert rounds[0]["checks"]["implement_oracle:lit"] is False and rounds[0]["checks"]["implement_oracle:limit"] is False
    assert rounds[1]["newly_passed"] == ["implement_oracle:lit"]
    assert ab.check_words("implement_oracle:lit") != "implement_oracle:lit"


def test_a_known_answer_not_measured_passing_is_not_taken_for_fixed(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A check that drops out of the gate's request without being measured passing (set aside, or the gate not reached)
    is not progress."""
    agent = _Agent([_write(1), _write(2)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_failing(eng, {1: ("lit", "limit"), 2: ("limit",)}))
    _first_write(eng, agent)
    # the gate at its own end still asks for a repair here, so the no-progress stop this test is about decides
    _gate_end_stub(eng, "repair")
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert "made no check of FI's pass that failed before" in stop["exec_result"]["cannot_repair"]


def test_a_round_that_fixes_no_failing_known_answer_still_stops(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(2)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_failing(eng, {1: ("lit", "limit"), 2: ("lit", "limit")}))
    _first_write(eng, agent)
    # the gate at its own end still asks for a repair here, so the no-progress stop this test is about decides
    _gate_end_stub(eng, "repair")
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert "made no check of FI's pass that failed before" in stop["exec_result"]["cannot_repair"]


def _gate_end_stub(eng: Engine, outcome: str) -> list[tuple[int | None, bool]]:
    """A stand-in for the known-answer gate run alone at its end: ``outcome`` "on" (the checks go on unconfirmed),
    "repair" (it still asks for a repair) or "back" (a commissioned study handed back). Records (repairs used, no round
    after) for each call."""
    calls: list[tuple[int | None, bool]] = []

    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> str | None:
        calls.append((getattr(eng, "_oracle_repairs_used", None), bool(getattr(eng, "_no_agent_round_after", False))))
        if outcome == "repair":
            raise ab.RepairForAgent("implement_oracle")
        if outcome == "back":
            eng._pending_return = {"problem": "handed back: three numbers disagree", "tried": [], "reason": "r",  # type: ignore[attr-defined]
                                   "evidence": []}
        return None

    eng._oracle_gate = gate  # type: ignore[method-assign]
    return calls


def test_a_round_that_leaves_only_known_answers_failing_hands_them_to_the_gates_own_end(tmp_path: Path,
                                                                                       monkeypatch) -> None:  # noqa: ANN001
    """A real study stopped as "no progress" while its only failing check was a known answer the gate still had a repair
    for: the agent said twice the plan's tolerance was wrong and left the code as it was. The gate alone runs once more
    with no round after it and takes its own end (here: on with the check unconfirmed) instead of the study stopping."""
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    judged: list[int] = []
    failing = _gate_failing(eng, {1: ("limit",)})

    async def gate_pass(*a: Any) -> Any:
        judged.append(1)
        return await failing(*a)

    monkeypatch.setattr(eng, "_gate_pass", gate_pass)
    calls = _gate_end_stub(eng, "on")
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "the gate's own end decided, not the no-progress stop"
    assert len(judged) == 2, "the other checks are not run again on the same code"
    assert calls == [(1, True)], "the gate ran once, with no round after it and the repairs the rounds used"
    assert len(agent.prompts) == 2, "no third round was asked of the agent"
    last = ac.AgentCoder(eng.quest_root, agent).load()["rounds"][-1]
    assert last["fi_passed"] is False and last["checks"]["implement_oracle:limit"] is False, "the round's judgement stays"
    assert last["gate_end"] == "went on"
    assert eng._no_agent_round_after is False and eng._oracle_repairs_used is None


@pytest.mark.parametrize("outcome, stops_as", [("repair", "made no check of FI's pass that failed before"),
                                              ("back", "handed back")])
def test_a_gate_end_that_still_asks_for_a_repair_or_hands_back_stops(tmp_path: Path, monkeypatch, outcome: str,
                                                                     stops_as: str) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_failing(eng, {1: ("limit",)}))
    calls = _gate_end_stub(eng, outcome)
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert stops_as in str(stop.get("exec_give_up_reason"))
    assert len(calls) == 1 and len(agent.prompts) == 2


def test_code_changed_while_the_gate_ended_is_read_again_before_it_runs(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_failing(eng, {1: ("limit",)}))
    seed = eng.quest_root / "code" / "experiment.py"

    async def gate(state: Any, py: Any, exec_env: Any, path: Path) -> str | None:
        path.write_text(path.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
        return None

    eng._oracle_gate = gate  # type: ignore[method-assign]
    read_again: list[bool] = []

    async def stable(state: Any, py: Any, env: Any, path: Path, code: Any) -> tuple[Any, Any]:
        read_again.append(True)
        return code, {"exec_give_up_reason": "a typed-in result in the changed code", "exec_result": {}}

    monkeypatch.setattr(eng, "_typed_results_stable", stable)
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, seed))
    assert read_again == [True] and stop["exec_give_up_reason"] == "a typed-in result in the changed code"
    assert ac.AgentCoder(eng.quest_root, agent).load()["rounds"][-1]["gate_end"] == "stopped on the changed code"


def test_a_check_besides_the_known_answers_failing_still_stops_without_the_gate_end(tmp_path: Path,
                                                                                    monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)

    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        return {"exec_result": {"directive": True, "check": "small_run", "stderr_tail": "the small run crashed"}}, None, False

    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", gate)
    calls = _gate_end_stub(eng, "on")
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert "made no check of FI's pass that failed before" in stop["exec_result"]["cannot_repair"]
    assert calls == []


def test_the_known_answer_repairs_are_counted_over_the_agents_rounds() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / ".fi").mkdir()
        rounds = [{"n": 1, "checks": {"implement_oracle:a": False, "implement_oracle:b": False}},
                  {"n": 2, "checks": {"implement_oracle": False}},
                  {"n": 3, "checks": {"implement_seed": False}},
                  {"n": 4, "checks": {"implement_oracle:a": None}}]
        (root / ".fi" / "agent_coder.json").write_text(json.dumps({"rounds": rounds}), encoding="utf-8")
        assert ab.oracle_rounds(root) == 2
        assert ab.oracle_rounds(root, before=2) == 1, "a round judged again on a resume is not counted"


_FAILING_CELL = "def run_cell(cell):\n    return {\"y\": 0.5}\n"
_LIT = {"name": "lit", "kind": "special_case", "check": "y at the reference case", "expected": 1.0, "tolerance": 0.01,
        "case": {"dt": 0.1}, "measure": "y", "reference": "a published table of y for this case"}


def _agent_gate_engine(tmp_path: Path, earlier: list[dict[str, Any]]) -> Engine:
    from tests.test_known_answer_self_checks import _Model, _config

    eng = Engine(_config(tmp_path, code_writer="agent"))
    eng._client = _Model()  # type: ignore[assignment]
    assert eng._repairs_go_to == "agent"
    (eng.quest_root / ".fi").mkdir(parents=True, exist_ok=True)
    (eng.quest_root / ".fi" / "agent_coder.json").write_text(json.dumps({"rounds": earlier}), encoding="utf-8")
    return eng


def test_in_agent_mode_a_known_answer_still_failing_after_its_repairs_goes_on_marked_unconfirmed(tmp_path: Path) -> None:
    """Each of the agent's rounds ran the gate afresh with both its repairs left: a real study was told "repair 1 of 2"
    twice and never reached the gate's own end (FI's referee, then going on with the check marked unconfirmed)."""
    from tests.test_known_answer_self_checks import _gate, _record

    eng = _agent_gate_engine(tmp_path, [{"n": 1, "checks": {"implement_oracle:lit": False}},
                                        {"n": 2, "checks": {"implement_oracle:lit": False}}])
    asyncio.run(_gate(eng, [_LIT], _FAILING_CELL))
    record = _record(eng)
    assert record["status"] == "went_on_failing" and record["went_on"][0]["by"] == "automatic"
    assert record["attempts"][-1]["judged"][0]["passed_by_engine"] is False, "the check stays failed"


def test_in_agent_mode_a_known_answer_goes_on_marked_unconfirmed_when_the_agent_has_no_round_left(tmp_path: Path) -> None:
    """A real study's last fix round was spent while the gate still had a repair to ask for: the repair could only end the
    study, so the gate takes its own end instead."""
    from tests.test_known_answer_self_checks import _gate, _record

    eng = _agent_gate_engine(tmp_path, [{"n": 1, "checks": {"implement_oracle:lit": False}}])
    eng._no_agent_round_after = True  # type: ignore[attr-defined]
    asyncio.run(_gate(eng, [_LIT], _FAILING_CELL))
    assert _record(eng)["status"] == "went_on_failing"


def test_the_gate_is_told_when_no_round_of_the_agents_can_follow(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(2), _write(3), _write(4), _write(5)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    seen: list[tuple[int, bool]] = []
    stand_in = _gate_failing(eng, {v: (f"check{v}",) for v in range(1, 6)},
                             {v: (f"check{v - 1}",) for v in range(2, 6)})

    async def gate(*a: Any) -> tuple[Any, Any, bool]:
        seen.append((eng._oracle_repairs_used, eng._no_agent_round_after))  # type: ignore[attr-defined]
        return await stand_in(*a)

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert f"its {ab.FIX_ROUNDS} round(s) of fixes before the run are used" in stop["exec_result"]["cannot_repair"]
    assert seen == [(k, k == ab.FIX_ROUNDS) for k in range(ab.FIX_ROUNDS + 1)], seen


def test_a_known_answer_that_measured_nothing_is_named_with_the_failing_ones(tmp_path: Path) -> None:
    """A check that stops being measured is not taken for fixed: the gate names it among the checks it sends back."""
    from tests.test_known_answer_self_checks import _gate

    eng = _agent_gate_engine(tmp_path, [])
    unmeasured = {**_LIT, "name": "gone", "measure": "z"}
    with pytest.raises(RepairForAgent):
        asyncio.run(_gate(eng, [_LIT, unmeasured], _FAILING_CELL))
    assert eng._oracle_failing == ("gone", "lit")  # type: ignore[attr-defined]


def test_the_rounds_count_is_not_left_for_a_gate_run_after_the_loop(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1)])
    eng = _engine(tmp_path, agent=agent)
    _no_code_checks(monkeypatch)
    monkeypatch.setattr(eng, "_gate_pass", _gate_failing(eng, {}))
    _first_write(eng, agent)
    assert asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py")) == (None, None, False)
    assert eng._oracle_repairs_used is None and eng._no_agent_round_after is False  # type: ignore[attr-defined]


def test_in_agent_mode_a_failing_known_answer_with_a_repair_left_is_sent_to_the_agent(tmp_path: Path) -> None:
    """The known positive: one repair used, one left, so the failing check goes back to the agent, by name."""
    from tests.test_known_answer_self_checks import _gate

    eng = _agent_gate_engine(tmp_path, [{"n": 1, "checks": {"implement_oracle:lit": False}}])
    with pytest.raises(RepairForAgent) as asked:
        asyncio.run(_gate(eng, [_LIT], _FAILING_CELL))
    assert asked.value.node == "implement_oracle" and eng._oracle_failing == ("lit",)  # type: ignore[attr-defined]
    assert "asking for a repair (2 of 2)" in (eng.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")


# --- the known-answer checks are judged once: the list of the code's faults follows the gate --------------------------------

_DRIFT_AND_Y_CELL = '''
def run_cell(cell):
    if "t_end" not in cell:
        return {"y": 0.5}
    dt, t_end = float(cell["dt"]), float(cell["t_end"])
    x, v = 1.0, 0.0
    e0 = 0.5 * (x * x + v * v)
    worst = 0.0
    for _ in range(int(round(t_end / dt))):
        a = -x
        x += v * dt + 0.5 * a * dt * dt
        v += 0.5 * (a - x) * dt
        worst = max(worst, abs(0.5 * (x * x + v * v) - e0))
    return {"energy_drift": worst}
'''


def _set_aside_and_failing(tmp_path: Path) -> tuple[Engine, Path, dict[str, Any]]:
    """The real gate in agent mode on two failing checks: one whose tolerance is tighter than its method's own error at its
    step (set aside: not the code's to fix) and one the code gets wrong (sent back). It asks the agent for a repair."""
    from tests.test_known_answer_self_checks import VERLET, _gate

    class _ByCheck:
        """Works each check's expected value out again as its plan does (no dispute), by the check's own words."""

        async def chat(self, messages, **kw):  # noqa: ANN001
            from tests.test_known_answer_self_checks import _Model

            prompt = messages[-1]["content"]
            if "Work Out a Known Answer Again" in prompt[:200]:
                return json.dumps({"expected": 0 if "Verlet" in prompt else 1.0, "how": "as the plan works it out"})
            return await _Model().chat(messages, **kw)

        async def aclose(self) -> None:
            return None

    eng = _agent_gate_engine(tmp_path, [])
    eng._client = _ByCheck()  # type: ignore[assignment]
    oracles = [VERLET, _LIT]
    with pytest.raises(RepairForAgent):
        asyncio.run(_gate(eng, oracles, _DRIFT_AND_Y_CELL))
    from core import plan as _plan

    return eng, eng.quest_root / "code" / "simulate.py", _plan.load_design(eng.quest_root)[0]["protocol"]


def test_a_known_answer_the_gate_set_aside_is_not_sent_back_by_the_list_of_the_codes_faults(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real study: the gate settled a check as not the code's to fix, and the list of the code's faults ran the check
    again on its own and sent it back to the coding agent as a fault, so a round was spent on it. The list now takes the
    gate's word (and its measurement of this very code), and a check the gate sends back is still sent back."""
    eng, seed, protocol = _set_aside_and_failing(tmp_path)
    assert eng._oracle_failing == ("lit",), "the gate sends back only the check the code gets wrong"  # type: ignore[attr-defined]
    runs: list[Any] = []

    async def no_second_run(*a: Any, **k: Any) -> Any:
        runs.append(a)
        raise AssertionError("the known-answer checks were run a second time")

    monkeypatch.setattr("core.trial_runner.measure_oracles", no_second_run)
    got = asyncio.run(code_checks._oracle_verdict(eng.quest_root, protocol, executor=None, python=sys.executable, env={},
                                                  log=None, timeout_s=10, gate=eng._known_answers_from_gate(seed)))
    items = ab.item_results(got)
    assert items["known_answers:verlet_energy_conservation_undamped"] is None, "settled by the gate: not the code's"
    assert items["known_answers:lit"] is False, "the known positive: the check the gate sends back still fails"
    assert got.passed is False and "'lit'" in got.says and runs == []
    assert "1.25e-05" not in got.says and "1e-12" not in got.says, "a settled check's numbers are not shown"


def test_a_check_the_gate_settled_on_earlier_code_stays_settled_until_the_check_changes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A round stopped before the gate (an equation test, say): the list runs the checks itself, and the gate's last word on
    whose fault each is still holds while the check is the one it judged."""
    eng, seed, protocol = _set_aside_and_failing(tmp_path)
    seed.write_text(seed.read_text(encoding="utf-8") + "\n# the next round\n", encoding="utf-8")
    gate = eng._known_answers_from_gate(seed)
    assert "judged" not in gate, "the gate did not measure this code"

    async def measured(*a: Any, **k: Any) -> Any:
        return [{"name": "verlet_energy_conservation_undamped", "value": 1.25e-05, "measured_by": "engine"},
                {"name": "lit", "value": 0.5, "measured_by": "engine"}], [], False

    monkeypatch.setattr("core.trial_runner.measure_oracles", measured)

    async def verdict(p: dict[str, Any]) -> Any:
        return await code_checks._oracle_verdict(eng.quest_root, p, executor=None, python=sys.executable, env={}, log=None,
                                                 timeout_s=10, gate=gate)

    items = ab.item_results(asyncio.run(verdict(protocol)))
    assert items["known_answers:verlet_energy_conservation_undamped"] is None and items["known_answers:lit"] is False
    changed = {**protocol, "oracles": [{**o, "tolerance": 2e-12} if o["name"] != "lit" else o for o in protocol["oracles"]]}
    items = ab.item_results(asyncio.run(verdict(changed)))
    assert items["known_answers:verlet_energy_conservation_undamped"] is False, "a changed check is judged afresh"


def test_a_settled_check_that_gives_no_number_on_changed_code_is_a_fault_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A settlement covers the failing number the gate judged, not a crash of a later version of the code: the known
    positive (a failing number on the changed code) stays settled, a check with no number there is the code's fault."""
    eng, seed, protocol = _set_aside_and_failing(tmp_path)
    seed.write_text(seed.read_text(encoding="utf-8") + "\n# the next round\n", encoding="utf-8")
    gate = eng._known_answers_from_gate(seed)
    assert "judged" not in gate, "the gate did not measure this code"

    def measuring(verlet_value: Any) -> Any:
        async def measured(*a: Any, **k: Any) -> Any:
            return [{"name": "verlet_energy_conservation_undamped", "value": verlet_value, "measured_by": "engine"},
                    {"name": "lit", "value": 1.0, "measured_by": "engine"}], [], False
        return measured

    async def verdict() -> Any:
        return await code_checks._oracle_verdict(eng.quest_root, protocol, executor=None, python=sys.executable, env={},
                                                 log=None, timeout_s=10, gate=gate)

    monkeypatch.setattr("core.trial_runner.measure_oracles", measuring(1.25e-05))
    items = ab.item_results(asyncio.run(verdict()))
    assert items["known_answers:verlet_energy_conservation_undamped"] is None, "a failing number: still settled"
    monkeypatch.setattr("core.trial_runner.measure_oracles", measuring(None))
    got = asyncio.run(verdict())
    assert got.passed is not True and "'verlet_energy_conservation_undamped': no number could be measured" in got.says


def test_the_coding_agent_is_not_sent_a_known_answer_the_gate_set_aside(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole judgement of one round: the real gate sets one failing check aside and asks for a repair of the other;
    the agent is sent the other one only, and the set-aside check is not counted as a fault it failed to fix."""
    from tests.test_known_answer_self_checks import VERLET, _gate

    eng, seed, protocol = _set_aside_and_failing(tmp_path)
    (eng.quest_root / "code" / "experiment.py").write_text("print('RESULT_JSON: {}')\n", encoding="utf-8")
    design = {"hypothesis": "the method is right", "protocol": protocol}

    async def gate_pass(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        try:
            await _gate(eng, [VERLET, _LIT], _DRIFT_AND_Y_CELL)  # the gate again, on the same code: it asks for the repair
        finally:
            # from here on, a second run of the checks (the list of the code's faults) measures what the gate did
            monkeypatch.setattr("core.trial_runner.measure_oracles", measured)
        raise AssertionError("the gate did not ask for a repair")

    async def measured(*a: Any, **k: Any) -> Any:  # what running the checks again would measure on this code
        return [{"name": "verlet_energy_conservation_undamped", "value": 1.25e-05, "measured_by": "engine"},
                {"name": "lit", "value": 0.5, "measured_by": "engine"}], [], False

    async def known_answers_only(root: Path, protocol: Any, **kw: Any) -> list[code_checks.Verdict]:
        return [await code_checks._oracle_verdict(Path(root), protocol, executor=None, python=sys.executable, env={},
                                                  log=None, timeout_s=10,
                                                  **({"gate": kw["gate"]} if "gate" in kw else {}))]

    monkeypatch.setattr(eng, "_gate_pass", gate_pass)
    monkeypatch.setattr("core.code_checks.check_code", known_answers_only)
    monkeypatch.setattr(eng, "_agent_protocol", lambda *a, **k: False)
    passed, found, checks = asyncio.run(eng._agent_judge({"design": design}, sys.executable, None, seed))
    assert passed is None
    assert checks["implement_oracle:lit"] is False and checks["known_answers:lit"] is False, "sent back: the code's"
    assert checks.get("known_answers:verlet_energy_conservation_undamped") is None, "set aside: not the code's to fix"
    assert not any("check 'verlet_energy_conservation_undamped': measured" in f for f in found), found
    assert any("check 'lit': measured 0.5, outside what the plan allows" in f for f in found), found


def test_at_the_gates_end_a_check_its_referee_found_the_codes_stays_the_codes(tmp_path: Path) -> None:
    """The gate's end: a check FI's referee sided with neither working on is settled; one the referee found the code's,
    and one nothing disputed, are still the code's to fix."""
    eng = _agent_gate_engine(tmp_path, [])
    eng._trial_mode = True  # type: ignore[attr-defined]
    seed = eng.quest_root / "code" / "simulate.py"
    seed.parent.mkdir(parents=True, exist_ok=True)
    seed.write_text(_FAILING_CELL, encoding="utf-8")
    oracles = [{**_LIT, "name": n} for n in ("neither", "code", "plain", "aside", "ok")]
    judged = [{"name": n, "value": 0.5, "passed_by_engine": n == "ok"} for n in ("neither", "code", "plain", "aside", "ok")]
    attempts = [{"judged": judged, "triage": [{"kind": "referee", "check": "neither", "outcome": "unsettled"},
                                              {"kind": "referee", "check": "code", "outcome": "code"}]}]
    eng._oracle_hand_over(seed, oracles, attempts, settled=["aside"])  # type: ignore[attr-defined]
    gate = eng._known_answers_from_gate(seed)  # type: ignore[attr-defined]
    assert sorted(gate["settled"]) == ["aside", "neither"] and len(gate["judged"]) == 5


def test_the_list_of_faults_tests_the_functions_the_outline_names(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The list of the code's faults sent to the agent calls the function the outline names for each equation, as the
    engine's own equation test does; without it a `# E1` comment above a helper made the helper the tested function."""
    agent = _Agent([_write(1)])
    eng = _engine(tmp_path, agent=agent)
    seen: dict[str, Any] = {}

    async def check(*_a: Any, **k: Any) -> list[Any]:
        seen.update(k)
        return []

    monkeypatch.setattr("core.code_checks.check_code", check)
    monkeypatch.setattr(eng, "_gate_pass", _gate_wanting(eng, 2))
    monkeypatch.setattr(eng, "_outline_equation_names", lambda _state: {"E1": "frequency"})
    _first_write(eng, agent)
    asyncio.run(eng._agent_judge({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert seen.get("equation_names") == {"E1": "frequency"}


# --- what rests only on FI's reading of the code never ends the study (core/stop_power.py) --------------------------------


@pytest.mark.parametrize("name, reading", [
    ("grid_keys", True), ("execute_reflect:grid_keys", True), ("before_run:grid_keys:ab12", True), ("typed_constants", True),
    ("undefined_names", True), ("independent_check", True), ("protocol", True),
    ("second_impl.repair", True), ("second_impl.repair:rate", True),
    ("run", False), ("known_answers", False), ("known_answers:x", False), ("equation_tests:E1", False),
    ("execute_reflect", False), ("before_run", False), ("before_run:small_run_crash:ab12", False), ("small_run", False),
    ("implement_oracle:limit", False), ("typed_results", False), ("something_new", False)])
def test_a_check_is_a_reading_only_when_its_own_module_says_so(name: str, reading: bool) -> None:
    assert ab.is_reading(name) is reading


def _reading_gate(eng: Engine, seen: list[bool]) -> Callable[..., Any]:
    """A stand-in for the gate pass: its static check finds a fault the agent has not repaired; asked for a repair it
    reports to the agent, and with no round after it, it records the reading as the real one does and goes on."""
    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        no_round_after = bool(getattr(eng, "_no_agent_round_after", False))
        seen.append(no_round_after)
        if no_round_after:
            eng._record_cannot_repair("the code reads a setting the study does not have", ["read the code"],
                                      source="read", check="grid_keys")
            return None, None, False
        try:
            await eng._chat("repair the setting names", node="execute_reflect")
        except RepairForAgent as asked:  # as Engine._static_gate names the check that asked
            asked.about = "grid_keys"
            raise
        raise AssertionError("the chat model was asked to repair the agent's code")
    return gate


def test_a_study_whose_only_failing_check_is_a_reading_goes_on_and_says_it(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The stored study that stopped without a paper: every known answer, the equation tests and the small run passed, and
    the one check still failing was the static check of the settings' names (a reading). The rounds made no progress; the
    study now goes on, the reading written down with what it rests on."""
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _verdicts_by_value(
        {1: {"grid_keys": False, "known_answers": True, "equation_tests": True, "small_run": True}}))
    seen: list[bool] = []
    monkeypatch.setattr(eng, "_gate_pass", _reading_gate(eng, seen))
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False), "the study goes on"
    assert seen == [False, False, True], "two judgements as before, then the checks once more with no round after"
    assert len(agent.prompts) == 2, "no round was asked of the agent for it"
    problems = eng._cannot_repair_problems()
    assert [(p["check"], p["source"]) for p in problems] == [("grid_keys", "read")]
    assert eng._cannot_repair_stop() is None, "nothing later stops for the same reading"
    last = ac.AgentCoder(eng.quest_root, agent).load()["rounds"][-1]
    assert last["gate_end"] == "went on" and last["checks"]["grid_keys"] is False


def test_a_measured_failure_beside_a_reading_still_stops(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _verdicts_by_value(
        {1: {"grid_keys": False, "equation_tests": False, "small_run": True}}))
    seen: list[bool] = []
    monkeypatch.setattr(eng, "_gate_pass", _reading_gate(eng, seen))
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert "made no check of FI's pass that failed before" in stop["exec_result"]["cannot_repair"]
    assert seen == [False, False] and eng._cannot_repair_problems() == []


def test_a_reading_and_a_known_answer_left_together_end_together(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Both kinds left: the whole pass is made once more with no round after it, which also gives the known-answer gate its
    own end (here the stand-in gate pass passes it)."""
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _verdicts_by_value(
        {1: {"grid_keys": False, "known_answers": False}}))
    seen: list[bool] = []

    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        seen.append(bool(getattr(eng, "_no_agent_round_after", False)))
        if seen[-1]:
            return None, None, False
        eng._oracle_failing = ("limit",)  # type: ignore[attr-defined]
        await eng._chat("repair the script so the check passes", node="implement_oracle")
        raise AssertionError("the chat model was asked to repair the agent's code")

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    out = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert out == (None, None, False) and seen == [False, False, True]


def test_a_measured_fault_found_after_a_reading_gets_its_round_then_stops(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The agent had not been given the measured fault, so it is sent once; a round that leaves it ends the study."""
    agent = _Agent([_write(1), _write(1)])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr("core.code_checks.check_code", _verdicts_by_value({1: {"grid_keys": False}}))

    async def gate(state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        if getattr(eng, "_no_agent_round_after", False) or "grid_keys" in eng._settled_readings:
            await eng._chat("repair the script so the check passes", node="implement_seed")  # a measured one asks again
        raise RepairForAgent("execute_reflect", "grid_keys")  # as Engine._static_gate names the check that asked

    monkeypatch.setattr(eng, "_gate_pass", gate)
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert "made no check of FI's pass that failed before" in stop["exec_result"]["cannot_repair"]
    assert len(agent.prompts) == 3 and "uses the seed FI gives it" in agent.prompts[2]


@pytest.mark.parametrize("seconds, status_is_warned", [(0, True), (ab.TOTAL_S + 5, True)])
def test_a_protocol_reading_goes_on_whether_rounds_or_time_ran_out(tmp_path: Path, monkeypatch, seconds: int, status_is_warned: bool) -> None:  # noqa: ANN001
    """The plan's grid is c = [1, 2] and the agent writes c = [1, 3]: that is FI's reading of the code, so the study goes on
    and says it, with no round left (the time used) as with rounds left; the record says warned, as the chat mode's does."""
    agent = _Agent([_write_grid("[1.0, 3.0]"), _write_grid("[1.0, 3.0]"), _write_grid("[1.0, 3.0]")])
    eng = _engine(tmp_path, agent=agent)
    monkeypatch.setattr(eng, "_protocol_of", lambda _s: {"grid": {"c": [1.0, 2.0]}})
    _no_code_checks(monkeypatch)

    async def gate(*a):  # noqa: ANN002, ANN202
        return None, None, False
    monkeypatch.setattr(eng, "_gate_pass", gate)
    monkeypatch.setattr(ab, "seconds_used", lambda root: seconds)
    _first_write(eng, agent)
    stop, _code, _r = asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))
    assert stop is None
    assert [(p["check"], p["source"]) for p in eng._cannot_repair_problems()] == [("protocol", "read")]
    record = json.loads((eng.quest_root / "needs" / "PROTOCOL_CHECK.json").read_text(encoding="utf-8"))
    assert (record["status"] == "warned") is status_is_warned
