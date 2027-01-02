"""Agent mode (core/agent_build.py): which round of the coding agent counts as one without progress.

A stored study was stopped while the agent's second round ran. Resumed, FI judged the code the first round had left as the
second round's, found the same fault and ended the study with three rounds unused, and the last pass over its checks had just
found a second, measured fault the agent was never given. Here the agent is a stand-in (no model, no command-line tool) and
FI's checks before the run are stood in for by a function that finds the same two kinds of fault in the order the real ones
are made: first a fault FI only reads in the code, then, once that is written down, a measured one.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any, Callable

import pytest

from core.engine import Engine  # first: the other modules of core import each other through it
from core import agent_build as ab
from core import agent_coder as ac
from core import code_checks, small_run
from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig

READING = "the code reads a setting the study does not have (line 7: reads the setting `cooling_rate_2`)"
CRASH = "FI ran the study's analysis on the trials of its small run and it stopped: IndexError: list index out of range"


@pytest.fixture(autouse=True)
def _copies_in_the_test_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))


class _Stopped(BaseException):
    """FI itself is stopped (a kill) while the agent's round runs."""


class _Agent:
    """Round ``k`` of this stand-in runs ``steps[k]`` on its copy; a step that is :class:`_Stopped` stops FI in the round."""

    def __init__(self, steps: list[Any]) -> None:
        self.steps = steps
        self.prompts: list[str] = []

    async def run(self, prompt: str, *, cwd: Path, session_id: str | None, timeout_s: float) -> ac.RunnerOutput:
        k = len(self.prompts)
        self.prompts.append(prompt)
        step = self.steps[k] if k < len(self.steps) else (lambda _code: None)
        if step is _Stopped:
            (Path(cwd) / "experiment.py").write_text("half = 'written'\n", encoding="utf-8")
            raise _Stopped
        step(Path(cwd))
        return ac.RunnerOutput(exit_code=0, message="done: every check passes", session_id="s1", duration_s=1.0)


def _code(*faults: str) -> Callable[[Path], None]:
    """The agent's script with these faults in it (``reading``: FI reads it; ``crash`` and ``other``: FI measures it)."""
    def step(code: Path) -> None:
        code.mkdir(parents=True, exist_ok=True)
        (code / "experiment.py").write_text(f"faults = {sorted(faults)}\n", encoding="utf-8")
    return step


def _engine(root: Path, agent: _Agent, stopped: Engine | None = None) -> Engine:
    """A study's engine, or the one of the resume of a ``stopped`` one."""
    eng = Engine(Config(
        topic="a neutral topic about a cooling curve", title="round-rule", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, oracle_check="off", code_writer="agent"),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60, split_analysis=False),
        knowledge=KnowledgeConfig(enabled=False), output=OutputConfig(output_dir=root / "out")),
        resume_quest_id=stopped.quest_id if stopped is not None else None)
    (eng.quest_root / "code").mkdir(parents=True, exist_ok=True)
    eng._agent_runner = agent  # type: ignore[attr-defined]
    return eng


class _Checks:
    """FI's checks before the run, in the order they are made, each ending at the first fault: what FI reads in the code
    (asked to be repaired, or written down when there is nobody to ask or it is written down already), then what the small run
    measured (``once``: sent once in a quest, as the small run's faults are)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, eng: Engine, *, once: bool = False) -> None:
        self.eng, self.passes, self.once = eng, 0, once

        async def check_code(*_a: Any, **_k: Any) -> list[code_checks.Verdict]:
            return [code_checks.Verdict("grid_keys", "reading" not in self.faults(), READING, {})]

        monkeypatch.setattr("core.code_checks.check_code", check_code)
        monkeypatch.setattr(eng, "_gate_pass", self.gate_pass)

    def faults(self) -> list[str]:
        text = (self.eng.quest_root / "code" / "experiment.py").read_text(encoding="utf-8")
        return [f for f in ("reading", "crash", "other") if f in text]

    async def gate_pass(self, state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[Any, Any, bool]:
        self.passes += 1
        eng, faults = self.eng, self.faults()
        if "reading" in faults:
            if not (getattr(eng, "_no_agent_round_after", False) or "grid_keys" in getattr(eng, "_settled_readings", ())):
                raise ab.RepairForAgent("execute_reflect", "grid_keys")
            eng._record_cannot_repair(READING, ["read the code"], source="read", check="grid_keys")
        sent = eng.quest_root / ".fi" / "sent_once"
        for fault, said in (("crash", CRASH), ("other", "FI's small run gave a number per step where the plan declares one")):
            if fault in faults and not (self.once and sent.is_file()):
                sent.parent.mkdir(exist_ok=True)
                sent.write_text("sent", encoding="utf-8")
                return eng._code_review_failed_run(said, script="experiment.py", check=f"small_run_{fault}"), None, False
        return None, None, False


def _write(eng: Engine) -> None:
    asyncio.run(asyncio.run(eng._code_agent()).write("write the study"))


def _build(eng: Engine) -> tuple[Any, Any, bool]:
    return asyncio.run(eng._agent_build({}, "python", {}, eng.quest_root / "code" / "experiment.py"))


def _rounds(eng: Engine) -> list[dict[str, Any]]:
    return json.loads((eng.quest_root / ac.RECORD).read_text(encoding="utf-8"))["rounds"]


def _stopped_in_round_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *later: Any, first: tuple[str, ...] = ("crash",),
                        once: bool = False) -> tuple[_Agent, Engine, _Checks]:
    """A study whose first round left ``first``, stopped while round 2 ran, and the engine of its resume."""
    agent = _Agent([_code(*first), _Stopped, *later])
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng, once=once)
    _write(eng)
    with pytest.raises(_Stopped):
        _build(eng)
    assert [r["status"] for r in _rounds(eng)] == ["done", "started"]
    again = _engine(tmp_path, agent, eng)
    return agent, again, _Checks(monkeypatch, again, once=once)


# --- a round that was cut off ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("once", [False, True])
def test_a_study_stopped_in_a_round_gives_the_agent_the_same_findings_again(tmp_path: Path, monkeypatch, once: bool) -> None:  # noqa: ANN001
    """``once``: a fault FI sends one time in a quest is given again too; judged again, FI would not have found it."""
    agent, eng, checks = _stopped_in_round_2(tmp_path, monkeypatch, _code(), once=once)
    assert _build(eng) == (None, None, False), "round 3 repaired it and the study goes on"
    assert len(agent.prompts) == 3 and checks.passes == 1, "the code had not changed: the checks are made once, on round 3"
    assert CRASH in agent.prompts[1] and CRASH in agent.prompts[2]
    assert ac.CUT_OFF_NOTE in agent.prompts[2] and ac.CUT_OFF_NOTE not in agent.prompts[1]
    rounds = _rounds(eng)
    assert [r["status"] for r in rounds] == ["done", "started", "done"]
    assert "checks" not in rounds[1] and "fi_passed" not in rounds[1], "the round that was cut off is not judged"
    assert "is not judged" in (eng.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")


def _as_an_older_fi_left_it(eng: Engine, *, judged: bool) -> None:
    """The stored study's record: round 2 holds only the head of what it was given, and, once resumed, a judgement made on
    the code round 1 had left."""
    path = eng.quest_root / ac.RECORD
    record = json.loads(path.read_text(encoding="utf-8"))
    record["rounds"][1].pop("sent")
    if judged:
        first = record["rounds"][0]
        record["rounds"][1].update({"claimed": "", "found": first["found"], "fi_passed": False, "checks": first["checks"],
                                    "passed": [], "compared_with": 1, "newly_passed": [], "newly_failed": [],
                                    "gate_end": "stopped"})
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("judged", [False, True])
@pytest.mark.parametrize("first", [("crash",), ("reading",), ("crash", "reading")])
def test_a_study_an_older_fi_left_in_a_round_goes_on_to_ask_the_agent(tmp_path: Path, monkeypatch, first: tuple[str, ...],
                                                                     judged: bool) -> None:  # noqa: ANN001
    """The stored study. Old: "its last round made no check of FI's pass that failed before", nothing asked of the agent."""
    agent, eng, _checks = _stopped_in_round_2(tmp_path, monkeypatch, _code(), first=first)
    _as_an_older_fi_left_it(eng, judged=judged)
    assert _build(eng) == (None, None, False)
    assert len(agent.prompts) == 3, "round 1's code is judged again, as round 1, and its fault goes to the agent"
    assert ac.CUT_OFF_NOTE in agent.prompts[2] and (READING if "reading" in first else CRASH) in agent.prompts[2]
    assert [n for n, _checks_ in ab.judged_rounds(eng.quest_root)] == [1], "what an older FI said of round 2 is not read"


def test_code_a_person_changed_while_the_study_was_stopped_is_judged_first(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent, eng, checks = _stopped_in_round_2(tmp_path, monkeypatch, _code())
    _code()(eng.quest_root / "code")  # the person repaired it
    assert _build(eng) == (None, None, False)
    assert len(agent.prompts) == 2 and checks.passes == 1, "nothing is left to ask the agent"


def test_a_study_stopped_in_every_round_ends_when_the_rounds_are_used(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent, eng, _checks = _stopped_in_round_2(tmp_path, monkeypatch, _Stopped, _Stopped, _code())
    for k in range(3, 2 + ab.FIX_ROUNDS):  # stopped again in rounds 3 and 4
        with pytest.raises(_Stopped):
            _build(eng)
        assert len(agent.prompts) == k and CRASH in agent.prompts[-1]
        eng = _engine(tmp_path, agent, eng)
        _Checks(monkeypatch, eng)
    stop, _code_, _r = _build(eng)
    said = stop["exec_result"]["cannot_repair"]
    assert f"its {ab.FIX_ROUNDS} round(s) of fixes before the run are used (round 4 of 5" in said
    assert "FI was stopped while its last round ran" in said and "IndexError" in said
    assert "made no check of FI's pass" not in said, "no round ended, so none failed to make progress"
    assert len(agent.prompts) == 1 + ab.FIX_ROUNDS


def test_a_study_stopped_in_every_round_over_a_reading_alone_goes_on_with_it_written_down(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent, eng, _checks = _stopped_in_round_2(tmp_path, monkeypatch, _Stopped, _Stopped, first=("reading",))
    for _ in range(ab.FIX_ROUNDS - 1):
        with pytest.raises(_Stopped):
            _build(eng)
        eng = _engine(tmp_path, agent, eng)
        _Checks(monkeypatch, eng)
    assert _build(eng) == (None, None, False) and len(agent.prompts) == 1 + ab.FIX_ROUNDS
    assert [p["check"] for p in eng._cannot_repair_problems()] == ["grid_keys"]


def test_a_round_before_the_cut_off_one_keeps_its_own_judgement(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Round 2 repaired one fault and met another; round 3, given that one, was cut off. Round 4 is given it again."""
    agent = _Agent([_code("crash"), _code("other"), _Stopped, _code()])
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng)
    _write(eng)
    with pytest.raises(_Stopped):
        _build(eng)
    eng = _engine(tmp_path, agent, eng)
    _Checks(monkeypatch, eng)
    assert _build(eng) == (None, None, False)
    assert len(agent.prompts) == 4 and "a number per step" in agent.prompts[3]


def test_a_study_stopped_while_a_rounds_files_were_taken_over_judges_what_is_there(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Stopped after some of the round's files reached ``code/`` and before the round was recorded as ended: the code is not
    the one the findings were made on, so it is judged first, and what it still has goes to the agent."""
    agent, eng, checks = _stopped_in_round_2(tmp_path, monkeypatch, _code())
    _code("other")(eng.quest_root / "code")
    assert _build(eng) == (None, None, False)
    assert len(agent.prompts) == 3 and checks.passes == 2
    assert "a number per step" in agent.prompts[2] and CRASH not in agent.prompts[2]


def test_a_study_stopped_while_fi_judged_a_finished_round_judges_it_again(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_code("crash"), _code("other"), _code()])
    eng = _engine(tmp_path, agent)
    checks = _Checks(monkeypatch, eng)
    _write(eng)

    async def stopped_in_the_second_pass(*args: Any) -> Any:
        if checks.passes:
            raise _Stopped
        return await checks.gate_pass(*args)

    monkeypatch.setattr(eng, "_gate_pass", stopped_in_the_second_pass)
    with pytest.raises(_Stopped):
        _build(eng)
    assert [r["status"] for r in _rounds(eng)] == ["done", "done"] and len(agent.prompts) == 2
    eng = _engine(tmp_path, agent, eng)
    _Checks(monkeypatch, eng)
    assert _build(eng) == (None, None, False) and len(agent.prompts) == 3
    assert "a number per step" in agent.prompts[2] and ac.CUT_OFF_NOTE not in agent.prompts[2]
    assert [n for n, _c in ab.judged_rounds(eng.quest_root)][:2] == [1, 2]


def test_a_plan_a_person_changed_while_the_study_was_stopped_is_judged_against_first(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent, eng, checks = _stopped_in_round_2(tmp_path, monkeypatch, _code())
    (eng.quest_root / "plan.md").write_text("another plan\n", encoding="utf-8")
    assert _build(eng) == (None, None, False)
    assert checks.passes == 2 and CRASH in agent.prompts[2]


def test_a_new_fault_in_every_round_still_ends_when_the_rounds_are_used(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_code("crash")] * 9)
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng)
    passes: list[int] = []

    async def another_each_time(*_a: Any) -> Any:
        passes.append(1)
        words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india"]
        return eng._code_review_failed_run(f"the run stopped at {words[len(passes)]}", script="experiment.py", check="small_run_crash"), None, False

    monkeypatch.setattr(eng, "_gate_pass", another_each_time)
    _write(eng)
    stop, _c, _r = _build(eng)
    assert "rounds" in stop["exec_result"]["cannot_repair"] or "round(s)" in stop["exec_result"]["cannot_repair"]
    assert len(agent.prompts) == 1 + ab.FIX_ROUNDS


# --- the repair of the study's own run ------------------------------------------------------------------------------------


def _own_run_repair(eng: Engine) -> dict[str, Any]:
    failed = {"returncode": 1, "stderr_tail": "ZeroDivisionError", "stdout_tail": ""}
    return asyncio.run(eng._reflect_by_agent({"exec_reflect_history": []}, 0, 1, "1", "", failed, {}))


@pytest.mark.parametrize("rounds_before, given_again", [(0, True), (ab.FIX_ROUNDS, False)])
def test_the_repair_of_the_studys_own_run_cut_off_is_given_again_while_a_round_is_left(
        tmp_path: Path, monkeypatch, rounds_before: int, given_again: bool) -> None:  # noqa: ANN001
    agent = _Agent([_code("crash"), _Stopped, _code()])
    eng = _engine(tmp_path, agent)
    _write(eng)
    record = json.loads((eng.quest_root / ac.RECORD).read_text(encoding="utf-8"))
    (eng.quest_root / ac.RECORD).write_text(json.dumps({**record, "fixes": rounds_before}), encoding="utf-8")
    monkeypatch.setattr(ab._frozen, "load", lambda _root: {"frozen": True})
    with pytest.raises(_Stopped):
        _own_run_repair(eng)
    patch = _own_run_repair(_engine(tmp_path, agent, eng))
    if given_again:
        assert patch["exec_patch_pending"] is True and len(agent.prompts) == 3
        assert "ZeroDivisionError" in agent.prompts[2] and ac.CUT_OFF_NOTE in agent.prompts[2]
    else:
        assert "round after the freeze is used" in patch["exec_give_up_reason"] and len(agent.prompts) == 2
    # and it is one round for a failure of the run, as before: a second failure after it stands
    assert "exec_give_up_reason" in _own_run_repair(_engine(tmp_path, agent, eng))


# --- a round that ended ---------------------------------------------------------------------------------------------------


def test_a_finished_round_that_fixes_nothing_still_ends_the_study(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_code("crash"), _code("crash"), _code()])
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng)
    _write(eng)
    stop, _c, _r = _build(eng)
    assert "its last round made no check of FI's pass that failed before" in stop["exec_result"]["cannot_repair"]
    assert len(agent.prompts) == 2


def test_a_fault_only_in_fis_reading_goes_on_written_down(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_code("reading"), _code("reading")])
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng)
    _write(eng)
    assert _build(eng) == (None, None, False) and len(agent.prompts) == 2
    assert [p["check"] for p in eng._cannot_repair_problems()] == ["grid_keys"]
    assert _rounds(eng)[-1]["gate_end"] == "went on"


def test_a_fault_first_found_after_the_last_round_is_sent_while_a_round_is_left(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The stored study's other half: the pass made with the reading written down found that the analysis stops, and the study
    ended with the agent never given it."""
    agent = _Agent([_code("reading", "crash"), _code("reading", "crash"), _code("reading")])
    eng = _engine(tmp_path, agent)
    checks = _Checks(monkeypatch, eng)
    _write(eng)
    assert _build(eng) == (None, None, False), "round 3 repaired it; the reading is written down"
    assert len(agent.prompts) == 3 and checks.passes == 4
    assert CRASH in agent.prompts[2] and READING not in agent.prompts[2], "the new fault alone"
    rounds = _rounds(eng)
    assert rounds[1]["gate_end"] == "found a fault the agent was not given before" and rounds[1]["settled"] == ["grid_keys"]
    assert any(CRASH in f for f in rounds[1]["found"])
    assert [p["check"] for p in eng._cannot_repair_problems()] == ["grid_keys"]


def test_a_new_fault_the_agent_then_does_not_repair_ends_the_study_and_is_named(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_code("reading", "crash")] * 3)
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng)
    _write(eng)
    stop, _c, _r = _build(eng)
    said = stop["exec_result"]["cannot_repair"]
    assert "its last round made no check of FI's pass that failed before" in said and "IndexError" in said
    assert len(agent.prompts) == 3


def test_a_new_fault_behind_a_repaired_one_is_sent_too(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_code("reading", "crash", "other"), _code("reading", "crash", "other"), _code("reading", "other"),
                    _code("reading")])
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng)
    _write(eng)
    assert _build(eng) == (None, None, False) and len(agent.prompts) == 4
    assert "a number per step" in agent.prompts[3]


def test_a_new_fault_with_no_round_left_ends_the_study_and_is_named(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_code("reading", "crash"), _code("reading", "crash"), _code()])
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng)
    monkeypatch.setattr(ab, "FIX_ROUNDS", 1)
    _write(eng)
    stop, _c, _r = _build(eng)
    said = stop["exec_result"]["cannot_repair"]
    assert "its 1 round(s) of fixes before the run are used" in said and "IndexError" in said
    assert len(agent.prompts) == 2


def test_a_study_stopped_in_the_round_given_the_new_fault_gives_it_again(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    agent = _Agent([_code("reading", "crash"), _code("reading", "crash"), _Stopped, _code("reading")])
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng, once=True)
    _write(eng)
    with pytest.raises(_Stopped):
        _build(eng)
    eng = _engine(tmp_path, agent, eng)
    _Checks(monkeypatch, eng, once=True)
    assert _build(eng) == (None, None, False)
    assert len(agent.prompts) == 4 and CRASH in agent.prompts[3] and ac.CUT_OFF_NOTE in agent.prompts[3]


def test_which_faults_the_agent_was_not_given() -> None:
    earlier = [(1, {"equation_tests": True, "known_answers:limit": False, "known_answers:decay": None, "grid_keys": False})]
    now = {"equation_tests": False, "implement_oracle:limit": False, "known_answers:decay": False,
           "execute_reflect:grid_keys": False, "before_run:small_run_crash:ab": False, "figure_data": True}
    assert ab.first_seen(earlier, now) == ["before_run:small_run_crash:ab", "known_answers:decay"], (
        "not one the agent broke, nor one it was given under the check's other name")
    assert ab.first_seen([], {"run": False}) == ["run"]


# --- the small run's own list of what it sent back ------------------------------------------------------------------------


def test_a_fault_the_small_run_sent_back_is_sent_again_until_a_round_ended_with_it() -> None:
    """FI stopped between finding the fault and the end of the round given it: on resume it was "sent back once already" and
    the study ran with a fault nobody had been asked to repair."""
    record = {small_run.SENT: {"faults": ["a", "b"], "count": 2, "last": {"round": 1, "faults": ["b"]}}}
    ledger = small_run.sent(record)
    assert small_run.taken_up(ledger, 1) == {"faults": ["a"], "count": 1}
    assert small_run.taken_up(ledger, 2) == ledger, "a round ended since: it was given and not repaired"
    chat = small_run.sent({small_run.SENT: {"faults": ["a"], "count": 1}})
    assert small_run.taken_up(chat, 0) == chat == {"faults": ["a"], "count": 1}


def test_the_last_round_that_ended(tmp_path: Path) -> None:
    assert ac.last_round_ended(tmp_path) == 0
    (tmp_path / ".fi").mkdir()
    (tmp_path / ac.RECORD).write_text(json.dumps({"rounds": [{"n": 1, "status": "done"}, {"n": 2, "status": "timed_out"},
                                                             {"n": 3, "status": "started"}]}), encoding="utf-8")
    assert ac.last_round_ended(tmp_path) == 2


# --- a second version's finding in the last round ---------------------------------------------------------------------------


@pytest.mark.parametrize("rounds, first_at, sent", [(1, 1, 0), (1, 0, 1), (3, 0, 2)])
def test_a_function_a_second_version_shows_wrong_never_ends_the_study(
        tmp_path: Path, monkeypatch, rounds: int, first_at: int, sent: int) -> None:  # noqa: ANN001
    """A stored study ended on a function first called wrong in the judgement after its last round of fixes, which the
    agent had never been told. That the study's version is the wrong one is a model's reading: it is sent while a round is
    left, and written down after that."""
    agent = _Agent([_code("crash" if first_at else "reading")] + [_code()] * 9)
    eng = _engine(tmp_path, agent)
    _Checks(monkeypatch, eng)
    monkeypatch.setattr(ab, "FIX_ROUNDS", rounds)
    asked: list[bool] = []

    async def gate_pass(*_a: Any) -> Any:
        if len(agent.prompts) - 1 < first_at:
            return eng._code_review_failed_run(CRASH, script="experiment.py", check="small_run_crash"), None, False
        asked.append(eng._agent_may_repair_second_version("rate"))
        if asked[-1]:
            raise ab.RepairForAgent(ab.SECOND_VERSION_REPAIR, about="rate")
        return None, None, False

    monkeypatch.setattr(eng, "_gate_pass", gate_pass)
    _write(eng)
    assert _build(eng) == (None, None, False)
    assert asked[-1] is False and sum("second, independently written version" in p for p in agent.prompts) == sent
