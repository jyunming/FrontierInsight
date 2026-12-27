"""Execute-repair loop tests.

Validates the `_node_execute_reflect` node's three branches:
  - script succeeded → pass-through, no LLM call
  - script failed + budget left → patch code, route back to execute
  - script failed + LLM gives up → record reason, route to analyze
  - script failed + budget exhausted → route to analyze with broken state

Plus the routing function `_route_after_execute_reflect`.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from core.config import (
    Config, EngineConfig, ExecutionConfig, KnowledgeConfig,
    OutputConfig, ProviderConfig,
)
from core.engine import Engine, _format_reflect_history


def _mk_cfg(tmp_path: Path, *, max_iter: int = 3) -> Config:
    return Config(
        topic="execute-reflect tests",
        title="exec-reflect",
        provider=ProviderConfig(name="openai"),
        engine=EngineConfig(
            max_iterations=1, review_loop=False,
            exec_reflect_max_iterations=max_iter,
        ),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
    )


# --- _format_reflect_history helper ----------------------------------------


def test_format_reflect_history_empty() -> None:
    assert "no prior repair" in _format_reflect_history([])


def test_format_reflect_history_renders_each_iter() -> None:
    out = _format_reflect_history([
        {"iter": 1, "returncode": 2, "stderr_tail": "ImportError: matplotlib",
         "patch_summary": "added matplotlib to deps"},
        {"iter": 2, "returncode": 0, "stderr_tail": "",
         "patch_summary": "(success)"},
    ])
    assert "iter 1" in out and "ImportError" in out
    assert "iter 2" in out
    assert "added matplotlib" in out


# --- _node_execute_reflect ---------------------------------------------------


@pytest.mark.asyncio
async def test_reflect_passes_through_on_success(tmp_path: Path) -> None:
    """rc=0 AND RESULT_JSON parsed → reflect is a no-op. No LLM call."""
    eng = Engine(_mk_cfg(tmp_path))
    chat_mock = AsyncMock(return_value='{}')
    eng._client = type("Stub", (), {"chat": chat_mock})()

    state = {
        "exec_result": {"returncode": 0, "stdout_tail": "ok", "stderr_tail": ""},
        "result_json": {"score": 1},
        "code": "print('ok')",
        "design": {"hypothesis": "h"},
    }
    patch = await eng._node_execute_reflect(state)

    assert patch == {}
    chat_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_reflect_patches_code_and_advances_iter(tmp_path: Path) -> None:
    """Script failed → LLM returns a patched `code` field → write it to
    disk and bump `exec_reflect_iter`. Routing function (tested
    separately) will then send the graph back to execute."""
    eng = Engine(_mk_cfg(tmp_path))
    eng.quest_root.mkdir(parents=True, exist_ok=True)
    (eng.quest_root / "code").mkdir(parents=True, exist_ok=True)

    patched_code = "import matplotlib\nprint('RESULT_JSON: {}')\n"
    chat_mock = AsyncMock(return_value=json.dumps({
        "code": patched_code,
        "deps": ["matplotlib"],
        "patch_summary": "added matplotlib import + RESULT_JSON line",
        "give_up_reason": "",
    }))
    eng._client = type("Stub", (), {"chat": chat_mock})()

    state = {
        "exec_result": {
            "returncode": 1,
            "stdout_tail": "",
            "stderr_tail": "NameError: name 'matplotlib' is not defined",
        },
        "result_json": None,
        "code": "matplotlib.figure()",
        "design": {"hypothesis": "h"},
        "deps": ["numpy"],
    }
    patch = await eng._node_execute_reflect(state)

    assert "code" in patch
    assert patch["exec_reflect_iter"] == 1
    assert patch["exec_reflect_history"][0]["patch_summary"].startswith("added matplotlib")
    # deps merged, no duplicate
    assert patch["deps"] == ["numpy", "matplotlib"]
    # Code was written to disk so the next `execute` picks it up.
    on_disk = (eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8")
    assert on_disk == patched_code


@pytest.mark.asyncio
async def test_a_repair_is_shown_the_whole_script_not_its_first_8000_characters(tmp_path: Path) -> None:
    """The reply is the full corrected script, so the model must see all of it. A live kimi-k3 quest's 15,706-character
    analysis was repaired from its first 8000 characters, three times; one reply came back with a helper cut off."""
    eng = Engine(_mk_cfg(tmp_path))
    eng.quest_root.mkdir(parents=True, exist_ok=True)
    (eng.quest_root / "code").mkdir(parents=True, exist_ok=True)
    long_code = "x = 1\n" + "# padding\n" * 1500 + "def the_tail_the_crash_is_in():\n    return 1 / 0\n"
    assert len(long_code) > 15000
    chat_mock = AsyncMock(return_value=json.dumps({"code": "print('RESULT_JSON: {}')\n", "deps": [], "patch_summary": "fixed"}))
    eng._client = type("Stub", (), {"chat": chat_mock})()
    state = {
        "exec_result": {"returncode": 1, "stdout_tail": "", "stderr_tail": "ZeroDivisionError in the_tail_the_crash_is_in"},
        "result_json": None,
        "code": long_code,
        "design": {"hypothesis": "h"},
        "deps": [],
    }
    await eng._node_execute_reflect(state)

    prompt = chat_mock.await_args.args[0][-1]["content"]
    assert "def the_tail_the_crash_is_in():" in prompt


@pytest.mark.asyncio
async def test_reflect_records_give_up_reason(tmp_path: Path) -> None:
    """LLM emits `give_up_reason` → record it; the routing function
    will then send the graph to analyze with the broken state."""
    eng = Engine(_mk_cfg(tmp_path))
    eng.quest_root.mkdir(parents=True, exist_ok=True)
    chat_mock = AsyncMock(return_value=json.dumps({
        "code": "",
        "deps": [],
        "patch_summary": "",
        "give_up_reason": "design requires a GPU; cannot run on CPU venv",
    }))
    eng._client = type("Stub", (), {"chat": chat_mock})()

    state = {
        "exec_result": {"returncode": 1, "stdout_tail": "", "stderr_tail": "CUDA missing"},
        "result_json": None,
        "code": "import torch\ntorch.cuda.is_available()",
        "design": {"hypothesis": "h"},
    }
    patch = await eng._node_execute_reflect(state)

    assert patch["exec_give_up_reason"].startswith("design requires a GPU")
    assert patch["exec_reflect_iter"] == 1
    assert "code" not in patch  # no patched code when giving up


@pytest.mark.asyncio
async def test_reflect_stops_when_iterations_exhausted(tmp_path: Path) -> None:
    """When the budget is already at the cap, the node passes through
    without calling the LLM — bounded so we don't burn calls forever."""
    eng = Engine(_mk_cfg(tmp_path, max_iter=2))
    chat_mock = AsyncMock(return_value="{}")
    eng._client = type("Stub", (), {"chat": chat_mock})()

    state = {
        "exec_result": {"returncode": 1, "stdout_tail": "", "stderr_tail": "boom"},
        "result_json": None,
        "code": "boom",
        "design": {},
        "exec_reflect_iter": 2,  # already at max
    }
    patch = await eng._node_execute_reflect(state)

    assert patch == {}
    chat_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_reflect_handles_unparseable_llm_output(tmp_path: Path) -> None:
    """LLM returns garbage → we record a give-up reason and advance the
    iteration counter so we don't loop forever on a broken provider."""
    eng = Engine(_mk_cfg(tmp_path))
    eng.quest_root.mkdir(parents=True, exist_ok=True)
    chat_mock = AsyncMock(return_value="no json at all, sorry")
    eng._client = type("Stub", (), {"chat": chat_mock})()

    state = {
        "exec_result": {"returncode": 1, "stdout_tail": "", "stderr_tail": "boom"},
        "result_json": None,
        "code": "boom",
        "design": {},
    }
    patch = await eng._node_execute_reflect(state)

    assert "no patched code" in patch["exec_give_up_reason"]
    assert patch["exec_reflect_iter"] == 1
    assert chat_mock.await_count == 2  # asked once more, and no further
    assert len(list((eng.fi_dir / "repair_answers").glob("execute_*.txt"))) == 2  # what the model wrote is kept


@pytest.mark.asyncio
async def test_one_answer_that_cannot_be_read_does_not_end_the_repairs(tmp_path: Path) -> None:
    """A model gave its fix in a form FI cannot read; the study was stopped with two repairs left."""
    eng = Engine(_mk_cfg(tmp_path))
    eng.quest_root.mkdir(parents=True, exist_ok=True)
    fix = "def f():\n    return 2\n"
    chat_mock = AsyncMock(side_effect=[json.dumps({"functions": {"f": 2}, "patch_summary": "f gives 2"}),
                                       json.dumps({"functions": fix, "patch_summary": "f gives 2"})])
    eng._client = type("Stub", (), {"chat": chat_mock})()
    state = {"exec_result": {"returncode": 1, "stdout_tail": "", "stderr_tail": "boom"}, "result_json": None,
             "code": "def f():\n    return 1\n\n\nprint(f())\n", "design": {}}
    patch = await eng._node_execute_reflect(state)
    assert "exec_give_up_reason" not in patch and "return 2" in patch["code"]
    assert "COULD NOT BE USED" in chat_mock.await_args_list[1].args[0] or "COULD NOT BE USED" in str(chat_mock.await_args_list[1])


@pytest.mark.asyncio
async def test_an_answer_with_a_change_fi_cannot_use_is_a_spent_repair_not_the_end(tmp_path: Path) -> None:
    eng = Engine(_mk_cfg(tmp_path))
    eng.quest_root.mkdir(parents=True, exist_ok=True)
    reply = json.dumps({"package_files": {"spring/model.py": "def f(:"}, "patch_summary": "f gives 2"})
    eng._client = type("Stub", (), {"chat": AsyncMock(return_value=reply)})()
    state = {"exec_result": {"returncode": 1, "stdout_tail": "", "stderr_tail": "boom"}, "result_json": None,
             "code": "def f():\n    return 1\n\n\nprint(f())\n", "design": {}}
    patch = await eng._node_execute_reflect(state)
    assert "exec_give_up_reason" not in patch and "code" not in patch and patch["exec_reflect_iter"] == 1
    assert "holds no change to the code that can be used" in patch["exec_reflect_history"][-1]["patch_summary"]
    assert eng._route_after_execute_reflect({**state, **patch}) == "retry"
    assert len(list((eng.fi_dir / "repair_answers").glob("execute_*.txt"))) == 1  # what the model wrote is kept


# --- routing function -------------------------------------------------------


def test_route_after_execute_reflect_proceeds_on_success(tmp_path: Path) -> None:
    eng = Engine(_mk_cfg(tmp_path))
    assert eng._route_after_execute_reflect({
        "exec_result": {"returncode": 0},
        "result_json": {"score": 1},
    }) == "proceed"


def test_route_after_execute_reflect_retries_on_failure_with_budget(tmp_path: Path) -> None:
    eng = Engine(_mk_cfg(tmp_path, max_iter=3))
    # rc!=0, iter 1 of 3, no give-up reason → retry.
    assert eng._route_after_execute_reflect({
        "exec_result": {"returncode": 1},
        "result_json": None,
        "exec_reflect_iter": 1,
    }) == "retry"


def test_route_after_execute_reflect_proceeds_on_give_up(tmp_path: Path) -> None:
    eng = Engine(_mk_cfg(tmp_path))
    assert eng._route_after_execute_reflect({
        "exec_result": {"returncode": 1},
        "result_json": None,
        "exec_give_up_reason": "unfixable",
        "exec_reflect_iter": 1,
    }) == "proceed"


def test_route_after_execute_reflect_proceeds_on_budget_exhaustion(tmp_path: Path) -> None:
    eng = Engine(_mk_cfg(tmp_path, max_iter=2))
    assert eng._route_after_execute_reflect({
        "exec_result": {"returncode": 1},
        "result_json": None,
        "exec_reflect_iter": 2,
    }) == "proceed"


def test_route_runs_the_patch_written_with_the_last_attempt(tmp_path: Path) -> None:
    """The reflect node spends attempt 3 of 3 on a patch; that patch still
    runs. The router used to see the counter at the cap and go to analyze, so
    the paper was written from the previous run next to code that never ran
    (3 of 16 real SIR quests)."""
    eng = Engine(_mk_cfg(tmp_path, max_iter=3))
    assert eng._route_after_execute_reflect({
        "exec_result": {"returncode": 1},
        "result_json": None,
        "exec_reflect_iter": 3,
        "exec_patch_pending": True,
    }) == "retry"
    assert eng._route_after_execute_reflect({
        "exec_result": {"returncode": 1},
        "result_json": None,
        "exec_reflect_iter": 3,
        "exec_patch_pending": False,
    }) == "proceed"


@pytest.mark.asyncio
async def test_every_patch_runs_and_the_repair_loop_ends(tmp_path: Path) -> None:
    """Drive the reflect node and the router together against a script that
    keeps failing: each of the three patches is run once, and the loop stops
    when the attempts are spent."""
    max_iter = 3
    eng = Engine(_mk_cfg(tmp_path, max_iter=max_iter))
    eng.quest_root.mkdir(parents=True, exist_ok=True)
    chat_mock = AsyncMock(return_value=json.dumps({
        "code": "raise SystemExit(1)\n", "deps": [],
        "patch_summary": "another attempt", "give_up_reason": "",
    }))
    eng._client = type("Stub", (), {"chat": chat_mock})()
    failed = {"returncode": 1, "stdout_tail": "", "stderr_tail": "boom"}
    state = {"exec_result": failed, "result_json": {}, "code": "boom", "design": {}}

    runs = 1  # the implemented script has already run once and failed
    for _ in range(20):
        state.update(await eng._node_execute_reflect(state))
        if eng._route_after_execute_reflect(state) == "proceed":
            break
        # What ``execute`` leaves behind after running the patched script.
        state.update({"exec_result": failed, "result_json": {}, "exec_patch_pending": False})
        runs += 1
    else:
        pytest.fail("the repair loop never ended")

    assert chat_mock.await_count == max_iter
    assert runs == 1 + max_iter, "a patch was written but never run"
