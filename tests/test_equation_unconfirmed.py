"""An equation whose test still fails after the code was repaired and the plan was asked about its worked example does not
stop the study: it goes on with that equation not confirmed, and every quantity it may reach is listed in the quality report.

Neutral model: a mass on a damped spring. The equation's text is one FI cannot read (a condition after the formula), so it
cannot tell a wrong example from a wrong function; the plan is asked once and keeps the example."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.plan_parts_helpers import checks_reply, is_scoped_ask

from core import equation_tests as eqt, paper_values, plan
from tests.test_equation_gate import _engine

FORMULA = "Q = m * w / c for c > 0"
RIGHT_EXAMPLE = {"inputs": {"m": 2.0, "w": 3.0, "c": 0.5}, "expected_formula": "m * w / c"}
SLIP_EXAMPLE = {"inputs": {"m": 2.0, "w": 3.0, "c": 0.5}, "expected_formula": "m * w * c"}  # a slip in the example
RIGHT_CODE = "# E1\ndef quality(m, w, c):\n    return m * w / c\n"
WRONG_CODE = "# E1\ndef quality(m, w, c):\n    return w / c\n"  # the normalisation m dropped
SIMULATE = "from spring import model\n\n\ndef run_cell(cell):\n    return {'q': model.quality(2.0, 3.0, cell['c'])}\n"
METRICS = [{"id": "q_mean", "kind": "mean", "estimand": "the mean quality", "unit": "a trial"},
           {"id": "q_sd", "kind": "mean", "estimand": "the spread of the quality", "unit": "a trial"}]


def _protocol(example: dict[str, Any]) -> dict[str, Any]:
    return {"grid": {"c": [0.5, 1.0]}, "metrics": METRICS, "model": {"summary": "a damped spring", "equations": [
        {"id": "E1", "formula": FORMULA, "role": "generates", "source": "derivation", "derivation": "energy ratio",
         "example": example}]}}


class _Plan:
    """The plan keeps its example when asked; a request to repair the function gets the function as it is."""

    def __init__(self, code: str) -> None:
        self.code, self.asked, self.repairs = code, 0, 0

    async def chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        if is_scoped_ask(prompt):
            self.asked += 1
            from tests.plan_parts_helpers import plan_shown

            return checks_reply(plan_shown(prompt), prompt)
        self.repairs += 1
        return "```python\n" + self.code + "```"

    async def aclose(self) -> None:
        return None


def _setup(tmp_path: Path, example: dict[str, Any], code: str, *, rounds: int = 1):
    engine = _engine(tmp_path)
    engine.config.engine.exec_reflect_max_iterations = rounds
    protocol = _protocol(example)
    text = plan.render(engine.config.topic, {}, {"hypothesis": "h", "protocol": protocol})
    plan.plan_path(engine.quest_root).write_text(text, encoding="utf-8")
    plan.record_version(engine.quest_root, text, by="model")
    root = engine.quest_root / "code"
    (root / "spring").mkdir(parents=True, exist_ok=True)
    (root / "spring" / "__init__.py").write_text("from . import model\n", encoding="utf-8")
    (root / "spring" / "model.py").write_text(code, encoding="utf-8")
    (root / "simulate.py").write_text(SIMULATE, encoding="utf-8")
    model = _Plan(code)
    engine._client = model
    return engine, model, {"design": {"protocol": protocol}}


def _record(engine) -> dict[str, Any]:  # noqa: ANN001
    return json.loads((engine.fi_dir / "equation_tests.json").read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_a_wrong_example_the_plan_keeps_stops_the_study_only_until_the_repairs_are_spent(tmp_path: Path) -> None:
    engine, model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=2)
    for _ in range(2):  # the whole script is repaired between the runs, as before
        patch = await engine._equation_gate(state, None, None)
        assert patch is not None and patch["exec_result"]["returncode"] == 1
    assert await engine._equation_gate(state, None, None) is None, "the repairs are spent: the study goes on"
    record = _record(engine)
    held = record["unconfirmed"]["E1"]
    assert held["marked"] is True and held["results"] == ["q_mean", "q_sd"]
    assert any("equation E1 is not confirmed before the run" in n for n in record["not_tested"])
    assert "E1" not in record["tested"]
    asked = json.loads((engine.fi_dir / "examples_rederived.json").read_text(encoding="utf-8"))["asked"]
    assert len(asked) == 1 and model.asked >= 1, "the plan was asked about the example (once per equation)"
    marks = eqt.unconfirmed_marks(engine.quest_root)
    assert set(marks) == {"q_mean", "q_sd"} and marks["q_mean"]["unconfirmed_by"] == ["E1"]
    assert set(paper_values.bound_break_names(_protocol(SLIP_EXAMPLE), marks)) >= {"q_mean", "q_sd"}


@pytest.mark.asyncio
async def test_a_wrong_function_with_a_right_example_never_reaches_the_paper_unmarked(tmp_path: Path) -> None:
    """The known positive: the check still fires, and what the wrong function may reach is marked."""
    engine, _model, state = _setup(tmp_path, RIGHT_EXAMPLE, WRONG_CODE, rounds=1)
    assert await engine._equation_gate(state, None, None) is not None  # stops, as before, while repairs remain
    assert await engine._equation_gate(state, None, None) is None
    record = _record(engine)
    assert record["failed"][0]["id"] == "E1" and record["failed"][0]["status"] == "mismatch", "the failure is recorded"
    assert set(eqt.unconfirmed_marks(engine.quest_root)) == {"q_mean", "q_sd"}


@pytest.mark.asyncio
async def test_an_example_the_equation_as_written_gives_too_still_stops_the_study(tmp_path: Path) -> None:
    """FI computed both and they agree: the code is wrong, whatever the repairs (the readable-equation case)."""
    readable = {"id": "E1", "formula": "Q = m * w / c", "role": "generates", "source": "derivation", "derivation": "d",
                "example": RIGHT_EXAMPLE}
    engine, _model, state = _setup(tmp_path, RIGHT_EXAMPLE, WRONG_CODE, rounds=1)
    protocol = _protocol(RIGHT_EXAMPLE)
    protocol["model"]["equations"] = [readable]
    state = {"design": {"protocol": protocol}}
    text = plan.render(engine.config.topic, {}, {"hypothesis": "h", "protocol": protocol})
    plan.plan_path(engine.quest_root).write_text(text, encoding="utf-8")
    for _ in range(4):
        assert await engine._equation_gate(state, None, None) is not None
    assert not _record(engine).get("unconfirmed")


@pytest.mark.asyncio
async def test_a_function_that_cannot_be_called_never_goes_on(tmp_path: Path) -> None:
    broken = "# E1\ndef quality(m, w):\n    return m * w\n"  # the parameter c is missing: the test cannot call it
    engine, _model, state = _setup(tmp_path, RIGHT_EXAMPLE, broken, rounds=1)
    for _ in range(4):
        assert await engine._equation_gate(state, None, None) is not None
    assert not _record(engine).get("unconfirmed")


@pytest.mark.asyncio
async def test_a_held_equation_is_not_repaired_or_asked_again_and_a_pass_clears_the_mark(tmp_path: Path) -> None:
    engine, model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=1)
    assert await engine._equation_gate(state, None, None) is not None
    assert await engine._equation_gate(state, None, None) is None
    calls = (model.asked, model.repairs)
    assert await engine._equation_gate(state, None, None) is None, "a later run (the rewrite, the second version) goes on too"
    assert (model.asked, model.repairs) == calls, "nothing is repaired or asked about it again"
    assert set(eqt.unconfirmed_marks(engine.quest_root)) == {"q_mean", "q_sd"}
    # the example is put right (the plan, or a person, changed it): the test passes and the mark is gone
    protocol = _protocol(RIGHT_EXAMPLE)
    text = plan.render(engine.config.topic, {}, {"hypothesis": "h", "protocol": protocol})
    plan.plan_path(engine.quest_root).write_text(text, encoding="utf-8")
    assert await engine._equation_gate({"design": {"protocol": protocol}}, None, None) is None
    assert eqt.unconfirmed_marks(engine.quest_root) == {} and not _record(engine).get("unconfirmed")


@pytest.mark.asyncio
async def test_a_function_that_is_never_run_marks_no_result(tmp_path: Path) -> None:
    engine, _model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=1)
    (engine.quest_root / "code" / "simulate.py").write_text(
        "from spring import model\n\n\ndef run_cell(cell):\n    return {'q': 1.0}\n", encoding="utf-8")
    assert await engine._equation_gate(state, None, None) is not None
    assert await engine._equation_gate(state, None, None) is None
    held = _record(engine)["unconfirmed"]["E1"]
    assert held["marked"] is False and held["results"] == []
    assert eqt.unconfirmed_marks(engine.quest_root) == {}


# --- what QUALITY.md says, and that no figure caption carries a mark ----------------------------------------



def _as_agent(engine) -> None:  # noqa: ANN001
    """The coding agent writes the code: a request to repair a function is refused and goes to the agent."""
    engine._agent_mode = lambda: True
    engine._repairs_go_to = "agent"


@pytest.mark.asyncio
async def test_with_the_coding_agent_the_plan_is_asked_about_the_example_after_one_round(tmp_path: Path) -> None:
    """A real study: the agent's function computed its equation exactly, the plan's example was typed from a table, and
    FI sent the agent the same failure round after round until it stopped as no progress; the plan was never asked about
    its example, as it is when FI repairs the code itself."""
    from core.agent_build import RepairForAgent

    engine, model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=3)
    _as_agent(engine)
    with pytest.raises(RepairForAgent):
        await engine._equation_gate(state, None, None)  # round 1: the failure goes to the agent
    assert _record(engine)["repairs"] == {"E1": 1} and model.asked == 0
    assert await engine._equation_gate(state, None, None) is None, "round 2: asked about the example, then goes on"
    assert model.asked >= 1 and model.repairs == 0, "the plan was asked; no function repair was made by chat"
    record = _record(engine)
    assert record["unconfirmed"]["E1"]["marked"] is True
    assert any("equation E1 is not confirmed before the run" in n for n in record["not_tested"])


@pytest.mark.asyncio
async def test_with_the_coding_agent_a_wrong_function_against_the_equation_as_written_still_stops(tmp_path: Path) -> None:
    """The known positive: when FI computes the equation as written and it gives the example's number, the code is wrong,
    and the agent's study does not go on."""
    from core.agent_build import RepairForAgent

    global FORMULA
    readable, FORMULA = FORMULA, "Q = m * w / c"
    try:
        engine, _model, state = _setup(tmp_path, RIGHT_EXAMPLE, WRONG_CODE, rounds=3)
    finally:
        FORMULA = readable
    _as_agent(engine)
    with pytest.raises(RepairForAgent):
        await engine._equation_gate(state, None, None)
    patch = await engine._equation_gate(state, None, None)
    assert patch is not None and patch["exec_result"]["returncode"] == 1
    assert "unconfirmed" not in _record(engine) or not _record(engine)["unconfirmed"]


@pytest.mark.asyncio
async def test_with_the_coding_agent_a_round_on_an_earlier_example_is_not_counted_for_this_one(tmp_path: Path) -> None:
    """The agent's rounds are counted for one equation as the plan states it: a count left by another formula or example
    (a redesign, a reworked example) does not send this one to the plan before the agent saw it."""
    from core.agent_build import RepairForAgent

    engine, model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=3)
    _as_agent(engine)
    with pytest.raises(RepairForAgent):
        await engine._equation_gate(state, None, None)
    record = _record(engine)
    record["repairs_of"] = {"E1": "an earlier example"}
    (engine.fi_dir / "equation_tests.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RepairForAgent):
        await engine._equation_gate(state, None, None)
    assert model.asked == 0, "the agent gets this example first; the plan is not asked yet"


@pytest.mark.asyncio
async def test_with_the_coding_agent_an_example_the_plan_was_not_asked_about_is_not_let_through_at_once(
        tmp_path: Path) -> None:
    """When the plan cannot be asked (a frozen protocol, say), the study does not go on with the equation not confirmed
    after one agent round: the whole script is repaired first, as without the agent."""
    from core.agent_build import RepairForAgent

    engine, _model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=1)
    _as_agent(engine)

    async def not_asked(*_a: Any, **_k: Any) -> list[str]:
        return []

    engine._rederive_failed_examples = not_asked
    with pytest.raises(RepairForAgent):
        await engine._equation_gate(state, None, None)
    patch = await engine._equation_gate(state, None, None)
    assert patch is not None and patch["exec_result"]["returncode"] == 1
    assert not _record(engine).get("unconfirmed")
    assert await engine._equation_gate(state, None, None) is None, "after the whole-script repairs, as without the agent"
    assert _record(engine)["unconfirmed"]["E1"]["marked"] is True


@pytest.mark.asyncio
async def test_with_the_coding_agent_an_equation_that_passes_leaves_the_count(tmp_path: Path) -> None:
    from core.agent_build import RepairForAgent

    engine, _model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=3)
    _as_agent(engine)
    with pytest.raises(RepairForAgent):
        await engine._equation_gate(state, None, None)
    (engine.quest_root / "code" / "spring" / "model.py").write_text(
        "# E1\ndef quality(m, w, c):\n    return m * w * c\n", encoding="utf-8")  # the agent met the example
    assert await engine._equation_gate(state, None, None) is None
    assert _record(engine)["repairs"] == {} and _record(engine)["repairs_of"] == {}


@pytest.mark.asyncio
async def test_with_the_coding_agent_a_count_stays_with_the_example_it_was_made_on(tmp_path: Path) -> None:
    """A count made on the example as first written is not carried over to the example the plan reworks."""
    from core.agent_build import RepairForAgent

    engine, _model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=3)
    _as_agent(engine)
    with pytest.raises(RepairForAgent):
        await engine._equation_gate(state, None, None)
    first = _record(engine)["repairs_of"]["E1"]
    reworked = {"inputs": {"m": 2.0, "w": 3.0, "c": 0.5}, "expected_formula": "m * w * c + 1"}  # still not the code's

    async def rework(_state: Any, protocol: Any, failures: list[dict[str, Any]]) -> list[str]:
        protocol["model"]["equations"][0]["example"] = reworked
        return ["E1"]

    engine._rederive_failed_examples = rework
    engine._protocol_block = lambda _s: state["design"]["protocol"]
    patch = await engine._equation_gate(state, None, None)
    assert patch is not None
    assert _record(engine)["repairs_of"].get("E1") in (None, first), "never bound to the reworked example"


def _put_to_plan(engine, example: dict[str, Any], *, answered: bool) -> None:  # noqa: ANN001
    """FI's record that the plan was sent E1's example (under the key of this code and of the code before it), and,
    when ``answered``, that its reply was read."""
    from core.engine_code import _rederive_key

    keys = {f"E1:tests:{' '.join(FORMULA.split())}": True}  # the key as FI wrote it before the example was in it
    try:
        keys[_rederive_key("E1", "tests", FORMULA, example)] = True
    except TypeError:  # FI before the example was part of the key
        pass
    record = {"asked": keys, **({"answered": keys} if answered else {})}
    (engine.fi_dir / "examples_rederived.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.asyncio
async def test_with_the_coding_agent_a_request_that_was_sent_but_never_answered_does_not_let_the_equation_through(
        tmp_path: Path) -> None:
    """A run killed while the plan was being asked (or a rewrite that failed) left the request recorded: the plan never
    gave its second look, so after one agent round the whole script is repaired first, as without the agent."""
    from core.agent_build import RepairForAgent

    engine, model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=1)
    _as_agent(engine)
    with pytest.raises(RepairForAgent):
        await engine._equation_gate(state, None, None)
    _put_to_plan(engine, SLIP_EXAMPLE, answered=False)
    patch = await engine._equation_gate(state, None, None)
    assert patch is not None and patch["exec_result"]["returncode"] == 1, "let through on a request never answered"
    assert not _record(engine).get("unconfirmed") and model.asked == 0


@pytest.mark.asyncio
async def test_with_the_coding_agent_a_request_about_an_earlier_example_does_not_count_for_this_one(tmp_path: Path) -> None:
    """A redesign kept the formula and gave another example: the plan answered about the old one, so it is asked about
    this one before the equation goes on not confirmed."""
    from core.agent_build import RepairForAgent

    engine, model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=3)
    _as_agent(engine)
    with pytest.raises(RepairForAgent):
        await engine._equation_gate(state, None, None)
    _put_to_plan(engine, {"inputs": {"m": 1.0, "w": 1.0, "c": 1.0}, "expected_formula": "m + w"}, answered=True)
    assert await engine._equation_gate(state, None, None) is None
    assert model.asked >= 1, "the equation went on without the plan seeing this example"
    from core.engine_code import _rederive_key

    answered = json.loads((engine.fi_dir / "examples_rederived.json").read_text(encoding="utf-8"))["answered"]
    assert _rederive_key("E1", "tests", FORMULA, SLIP_EXAMPLE) in answered


@pytest.mark.asyncio
async def test_an_equation_held_on_one_example_is_tested_again_on_another(tmp_path: Path) -> None:
    engine, _model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=1)
    assert await engine._equation_gate(state, None, None) is not None
    assert await engine._equation_gate(state, None, None) is None
    held = _record(engine)["unconfirmed"]["E1"]
    other = {"inputs": {"m": 2.0, "w": 3.0, "c": 0.5}, "expected_formula": "m * w * c * 2"}  # another wrong example
    protocol = _protocol(other)
    text = plan.render(engine.config.topic, {}, {"hypothesis": "h", "protocol": protocol})
    plan.plan_path(engine.quest_root).write_text(text, encoding="utf-8")
    patch = await engine._equation_gate({"design": {"protocol": protocol}}, None, None)
    assert patch is not None, "the equation went on, held on an example the plan no longer gives"
    assert held.get("example") == SLIP_EXAMPLE, "the record keeps the example the equation was held on"


def test_an_unconfirmed_record_from_before_the_example_was_kept_matches_on_its_formula() -> None:
    protocol = _protocol(SLIP_EXAMPLE)
    assert eqt.settled_on({"formula": FORMULA}, protocol, "E1")
    assert eqt.settled_on({"formula": FORMULA, "example": SLIP_EXAMPLE}, protocol, "E1")
    assert not eqt.settled_on({"formula": FORMULA, "example": RIGHT_EXAMPLE}, protocol, "E1")


def _held_record(root: Path, results: list[str]) -> None:
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    (root / ".fi" / "equation_tests.json").write_text(json.dumps({
        "equations": {"E1": {"state": "ok", "why": ""}},
        "failed": [{"id": "E1", "function": "quality", "status": "mismatch", "reason": "got 3, expected 12"}],
        "repairs": {"E1": 2}, "tested": [],
        "not_tested": ["equation E1 is not confirmed before the run: its test still failed (got 3, expected 12)"],
        "unconfirmed": {"E1": {"formula": FORMULA, "function": "quality", "marked": True, "results": results}}}), encoding="utf-8")


def test_a_quantity_kept_out_of_range_is_among_the_quantities_the_quality_report_lists(tmp_path: Path) -> None:
    """The same hole the existing out-of-range mark had: one place now says which quantities and figures carry the mark."""
    from core import result_checks as rc

    (tmp_path / "needs").mkdir()
    (tmp_path / "needs" / rc.RECORD).write_text(json.dumps({rc.KEPT_BREAKS: [{"quantity": "q_mean", "note": "n"}]}), encoding="utf-8")
    assert set(rc.marked_quantities(tmp_path)) == {"q_mean"}


def test_quality_says_the_study_went_on_with_the_equation_not_confirmed(tmp_path: Path) -> None:
    from core import quality_report as qr

    _held_record(tmp_path, ["q_mean"])
    rows = qr._checks_problems(qr._Quest(tmp_path))
    text = " | ".join(r["text"] for r in rows)
    assert "equation E1 could not be confirmed before the run" in text and "went on" in text
    assert "has no test" not in text and "equation equation" not in text
    assert [r["status"] for r in rows] == ["went on, not confirmed"], "one row, not 'not fixed' and not a second sentence"


def test_no_figure_caption_carries_a_mark_for_a_quantity_an_equation_could_not_confirm(tmp_path: Path) -> None:
    from core import engine_base as eb

    _held_record(tmp_path, ["q_mean"])
    (tmp_path / "figures").mkdir()
    (tmp_path / ".fi" / "figure_records").mkdir()
    for stem, what in (("fig_q", "q_mean"), ("fig_load", "load")):
        (tmp_path / "figures" / f"{stem}.png").write_bytes(b"png")
        (tmp_path / ".fi" / "figure_records" / f"{stem}.calls.json").write_text(json.dumps({"panels": [{
            "panel": 1, "x": {"id": "c", "kind": "setting"}, "y": {"what": what}, "series": [{"id": what, "what": what}]}]}),
            encoding="utf-8")
    state = {"quest_root": str(tmp_path), "figures": ["fig_q.png", "fig_load.png"], "figure_records": {}}
    text, placed, _n = eb._place_figures("# T\n\n## Results\nSee Figure 1 and Figure 2.\n", state, root=tmp_path)
    assert set(placed) == {"fig_q.png", "fig_load.png"}
    assert "(unconfirmed)" not in text and "FI could not confirm" not in text


@pytest.mark.asyncio
async def test_when_the_runs_repairs_are_spent_the_study_goes_on_without_waiting_for_this_gates_own_count(tmp_path: Path) -> None:
    """The run step's repairs went on crashes earlier: no repair can follow, so this gate's count could never grow."""
    engine, _model, state = _setup(tmp_path, SLIP_EXAMPLE, RIGHT_CODE, rounds=3)
    state["exec_reflect_iter"] = 3
    assert await engine._equation_gate(state, None, None) is None
    assert "E1" in _record(engine)["unconfirmed"]


@pytest.mark.asyncio
async def test_with_the_runs_repairs_spent_a_wrong_function_against_an_example_fi_computed_still_stops(tmp_path: Path) -> None:
    readable = {"id": "E1", "formula": "Q = m * w / c", "role": "generates", "source": "derivation", "derivation": "d",
                "example": RIGHT_EXAMPLE}
    engine, _model, state = _setup(tmp_path, RIGHT_EXAMPLE, WRONG_CODE, rounds=3)
    protocol = _protocol(RIGHT_EXAMPLE)
    protocol["model"]["equations"] = [readable]
    state = {"design": {"protocol": protocol}, "exec_reflect_iter": 3}
    text = plan.render(engine.config.topic, {}, {"hypothesis": "h", "protocol": protocol})
    plan.plan_path(engine.quest_root).write_text(text, encoding="utf-8")
    assert await engine._equation_gate(state, None, None) is not None
    assert not _record(engine).get("unconfirmed")
