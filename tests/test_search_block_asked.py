"""A search for the best design whose plan lacks what a search needs: FI asks the plan's model to write it (twice at most)
before it stops, and the stop never asks a person to write FI's own block. Fake model only."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from core import optimisation_plan as op
from core import plan
from tests.plan_parts_helpers import as_parts
from tests.test_plan_optimisation import BLOCK, EXTRA, HEAT_SINK, Paused, _engine, _NO_OBJECTIONS

TOPIC = "Find the fin spacing and thickness that minimise the base temperature of a heat sink"
MARK = "the plan has no `protocol.optimisation` block FI can search with yet"
# The request about a block the model wrote that could not be read names only the faulted paths (the block is kept whole
# beside them), and is answered with `{"protocol": {"fixes": {<path>: <part>}}}`; a request with no block at all is
# answered with a whole block.
PATH_MARK = "only these parts of it could not be read"
OBJECTIVE = {"protocol.optimisation.objective.quantity": "max_base_temperature",
             "protocol.optimisation.objective.direction": "minimise"}


def _broken_draft() -> dict[str, Any]:
    """The real quest's draft: the objective names neither a quantity nor a direction, so the block is left out."""
    draft = copy.deepcopy(HEAT_SINK)
    draft["protocol"]["optimisation"]["objective"] = {"meaning": "the quantity to improve"}
    return draft


def _with_block(text: str, block: dict[str, Any]) -> str:
    def change(design: dict[str, Any]) -> dict[str, Any]:
        protocol = {**(design.get("protocol") or {}), "optimisation": block}
        return {**design, "study_type": "find_best_design", "protocol": protocol}

    out = plan.edit_design_block(text, change)
    assert out is not None
    return out


class Model:
    """A fake model: the plan draft first, an answer to each request for the search block, no objections otherwise. An
    answer is a function of the plan text (a whole block), or a dict of fixes by path (the answer to a path-only request)."""

    def __init__(self, eng: Any, answers: list[Any], draft: dict[str, Any]) -> None:
        self.eng, self.answers, self.draft = eng, list(answers), draft
        self.asked: list[str] = []
        self.drafted = False
        eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=self.chat)})()

    async def chat(self, messages: list[dict[str, str]], **kw: Any) -> str:
        prompt = messages[-1]["content"]
        if MARK in prompt or PATH_MARK in prompt:
            self.asked.append(prompt)
            answer = self.answers.pop(0) if self.answers else None
            if answer is None:
                raise RuntimeError("no answer")
            if isinstance(answer, dict):
                return json.dumps({"protocol": {"fixes": answer}})
            text = plan.plan_path(self.eng.quest_root).read_text(encoding="utf-8")
            return as_parts(answer(text) if callable(answer) else answer)
        if not self.drafted:
            self.drafted = True
            return json.dumps({**self.draft, "plan": EXTRA})
        return _NO_OBJECTIONS

    @property
    def requests(self) -> int:
        """Requests, not tries: a reply that cannot be used is asked once more with the reason, inside one request."""
        return len([p for p in self.asked if "Your previous reply could not be used" not in p])


def _complete(text: str) -> str:
    return _with_block(text, copy.deepcopy(BLOCK))


# An answer to the path-only request that still cannot be read: the direction is neither minimise nor maximise.
NO_DIRECTION = {**OBJECTIVE, "protocol.optimisation.objective.direction": "sideways"}


def _record(eng: Any) -> dict[str, Any]:
    return json.loads((eng.fi_dir / "search_block_asked.json").read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_a_block_that_could_not_be_read_is_written_by_the_plans_model_and_the_search_goes_on(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    model = Model(eng, [OBJECTIVE], _broken_draft())
    await eng._node_plan({"topic": TOPIC, "iteration": 0})  # the plan a person reads is already complete
    seen: list[dict[str, Any]] = []
    eng._pause_for_human = lambda **kw: seen.append(kw) or (_ for _ in ()).throw(Paused("plan"))  # type: ignore[method-assign]
    patch = await eng._node_design({"topic": TOPIC, "iteration": 0})
    assert seen == [], "no stop: the search can start"
    assert patch["design"]["protocol"]["optimisation"]["objective"]["quantity"] == "max_base_temperature"
    assert model.requests == 1 and _record(eng)["count"] == 1
    # The request names only the two parts that could not be read (each with FI's reason and the entry as written); the
    # rest of the block the model wrote is kept, so it is not asked for again.
    request = model.asked[0]
    assert PATH_MARK in request and "`protocol.optimisation.objective.quantity`" in request
    assert "`protocol.optimisation.objective.direction`" in request and "As written" in request
    assert "evaluation_budget" not in request.split("# What is asked")[1].split("# How to answer")[0]
    # plan.md shows the block it now has (not the old "no block" note), and the change is a recorded version by the engine.
    text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    assert "max_base_temperature" in text and "does not yet say" not in text
    assert plan.history(eng.quest_root)[-1]["by"] == "engine"


@pytest.mark.asyncio
async def test_a_plan_with_no_block_at_all_is_asked_for_the_whole_block(tmp_path: Path) -> None:
    """No block was written (nothing was kept beside faults): the request describes every part and takes the goal from the topic."""
    eng = _engine(tmp_path, [])
    draft = copy.deepcopy(HEAT_SINK)
    del draft["protocol"]["optimisation"]
    model = Model(eng, [_complete], draft)
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    design = plan.parse(plan.plan_path(eng.quest_root).read_text(encoding="utf-8")).design
    assert model.requests == 1 and design["protocol"]["optimisation"]["objective"]["direction"] == "minimise"
    request = model.asked[0]
    assert MARK in request and PATH_MARK not in request
    assert "`direction`" in request and "`evaluation_budget`" in request and TOPIC in request


@pytest.mark.asyncio
async def test_a_block_still_incomplete_after_two_requests_stops_with_plain_choices_and_a_resume_asks_no_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _engine(tmp_path, [])
    model = Model(eng, [NO_DIRECTION, NO_DIRECTION, NO_DIRECTION], _broken_draft())
    await eng._node_plan({"topic": TOPIC, "iteration": 0})

    def interrupted(payload: Any) -> Any:
        raise Paused("plan")

    monkeypatch.setattr("core.engine.interrupt", interrupted)
    state = {"topic": TOPIC, "iteration": 0}
    patch = await eng._node_design(state)  # nobody is asked: no pause, no "try another model"
    assert model.requests == 2 and _record(eng)["count"] == 2
    assert not (eng.quest_root / "NEXT_STEP.md").is_file()
    stop = eng._search_cannot_start_stop(state, patch["design"])
    assert stop is not None
    shown = stop["exec_result"]["no_search"] + " " + " ".join(stop["exec_result"]["no_search_tried"])
    for word in ("optimisation block", "plan.md", "YAML", "`optimisation`"):
        assert word not in stop["exec_result"]["no_search"], word
    assert "asked the plan's model 2 time(s)" in shown and "how many designs the search may try" in shown
    assert "`protocol.optimisation.objective.direction`" in shown and "you wrote 'sideways'" in shown, "the stop names the part"
    assert "another model" not in shown.lower()
    # A resume checks again and ends the same way, and does not ask a third time.
    patch = await eng._node_design(state)
    assert model.requests == 2 and eng._search_cannot_start_stop(state, patch["design"]) is not None
    # Another model for the plan step is asked afresh.
    eng.config.provider.node_models = {"plan_revise": "another-model"}
    model.answers = [_complete]
    patch = await eng._node_design({"topic": TOPIC, "iteration": 0})
    assert model.requests == 3 and patch["design"]["protocol"]["optimisation"]["evaluation_budget"]["per_start"] == 60
    assert eng._search_cannot_start_stop(state, patch["design"]) is None


@pytest.mark.asyncio
async def test_a_reply_that_cannot_be_used_counts_as_a_request_and_leaves_the_plan_as_it_was(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])

    # An answer that writes nothing that was asked for (the path it fixes was not named): it cannot be placed.
    unusable = {"protocol.optimisation.evaluation_budget": {"starts": 1, "per_start": 1}}
    model = Model(eng, [unusable] * 6, _broken_draft())
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    before = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    seen = []
    eng._pause_for_human = lambda **kw: seen.append(kw) or (_ for _ in ()).throw(Paused("plan"))  # type: ignore[method-assign]
    state = {"topic": TOPIC, "iteration": 0}
    patch = await eng._node_design(state)
    assert seen == []
    assert model.requests == 2 and _record(eng)["count"] == 2  # a form the reader refused is asked again; the same refusal twice ends the asking
    assert plan.plan_path(eng.quest_root).read_text(encoding="utf-8") == before
    stop = eng._search_cannot_start_stop(state, patch["design"])["exec_result"]
    steps = stop["no_search"] + " " + " ".join(stop["no_search_tried"])
    assert "what the search should make as low or as high as possible" in steps and "asked the plan's model 2 time(s)" in steps
    # the second request names the same parts again, with FI's reason for each: the first answer wrote none of them
    for request in model.asked:
        asked = request.split("# What is asked")[1].split("# How to answer")[0]
        assert "`protocol.optimisation.objective.quantity`" in asked and "`protocol.optimisation.objective.direction`" in asked
        assert "evaluation_budget" not in asked
    assert "none of the asked paths was written" in _record(eng)["problem"]


@pytest.mark.asyncio
async def test_a_model_that_gives_no_answer_counts_once_and_a_resume_asks_again(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    model = Model(eng, [], _broken_draft())  # every request fails
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    seen: list[dict[str, Any]] = []
    eng._pause_for_human = lambda **kw: seen.append(kw) or (_ for _ in ()).throw(Paused("plan"))  # type: ignore[method-assign]
    state = {"topic": TOPIC, "iteration": 0}
    patch = await eng._node_design(state)
    assert seen == []
    assert _record(eng)["count"] == 2  # a failed call counts too (the plan step asked once, the design step once)
    assert "asked the plan's model 2 time(s)" in " ".join(eng._search_cannot_start_stop(state, patch["design"])["exec_result"]["no_search_tried"])
    await eng._node_design(state)  # a resume does not ask a broken model again
    assert _record(eng)["count"] == 2
    eng.config.provider.node_models = {"plan_revise": "another-model"}  # another model is asked afresh
    model.answers = [_complete]
    patch = await eng._node_design({"topic": TOPIC, "iteration": 0})
    assert patch["design"]["protocol"]["optimisation"]["objective"]["direction"] == "minimise"


@pytest.mark.asyncio
async def test_only_the_search_part_of_a_rewrite_is_kept(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])

    def moves_a_check(text: str) -> str:
        done = _complete(text).replace("tolerance: 0.01", "tolerance: 0.5")
        return done.replace("method: search the fin geometry", "method: something else entirely")

    model = Model(eng, [moves_a_check], _broken_draft())
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    design = plan.parse(text).design
    assert model.requests == 1 and _record(eng)["outcome"] == "kept"
    assert design["protocol"]["optimisation"]["objective"]["quantity"] == "max_base_temperature"
    assert "tolerance: 0.01" in text and "tolerance: 0.5" not in text and "something else" not in text


@pytest.mark.asyncio
async def test_a_usable_block_and_a_measurement_are_not_asked_about(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    model = Model(eng, [_complete], copy.deepcopy(HEAT_SINK))
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    patch = await eng._node_design({"topic": TOPIC, "iteration": 0})
    assert model.asked == [] and patch["design"]["protocol"]["optimisation"]["evaluation_budget"]["per_start"] == 60

    measure = {**{k: v for k, v in HEAT_SINK.items() if k not in ("protocol", "study_type")},
               "study_type": "measure", "protocol": {"grid": {"fin_spacing": [2.0, 3.0]}}}
    other = _engine(tmp_path / "m", [])
    again = Model(other, [_complete], measure)
    await other._node_plan({"topic": "How does fin spacing change the base temperature?", "iteration": 0})
    patch = await other._node_design({"topic": "How does fin spacing change the base temperature?", "iteration": 0})
    assert again.asked == [] and patch["design"]["study_type"] == "measure"


@pytest.mark.asyncio
async def test_the_plain_choice_to_measure_instead_needs_the_values_in_the_plan(tmp_path: Path) -> None:
    """The sentence the stop offers is a plain ``--revise-plan`` request: the plan's model turns the plan into a
    measurement over the settings it lists, and the quest then runs it (it is not stopped for a search)  once the plan states the values."""
    eng = _engine(tmp_path, [])
    model = Model(eng, [None, None], _broken_draft())
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    seen: list[dict[str, Any]] = []
    eng._pause_for_human = lambda **kw: seen.append(kw) or (_ for _ in ()).throw(Paused("plan"))  # type: ignore[method-assign]
    state = {"topic": TOPIC, "iteration": 0}
    patch = await eng._node_design(state)
    # Nobody is asked: no pause, and no "try another model" or choice to make.
    assert seen == [] and eng._search_cannot_start_stop(state, patch["design"]) is not None

    async def measure_reply(messages: list[dict[str, str]], **kw: Any) -> str:
        assert op.MEASURE_INSTEAD in messages[-1]["content"]
        text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
        out = plan.edit_design_block(text, lambda d: {
            **{k: v for k, v in d.items() if k != "study_type"}, "study_type": "measure",
            "protocol": {**{k: v for k, v in d["protocol"].items() if k != "optimisation"},
                         "grid": {"fin_spacing": [2.0, 3.0, 4.0]}}})
        assert out is not None
        return out

    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=measure_reply)})()
    # The plan lists the setting but not the values it may take (its search block could not be read): the values to
    # measure cannot be checked against anything, so the request is refused until the plan states them.
    before = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="FI did not change the plan"):
        await eng.revise_plan(op.MEASURE_INSTEAD)
    assert plan.plan_path(eng.quest_root).read_text(encoding="utf-8") == before and model.requests == 2


@pytest.mark.asyncio
async def test_it_is_not_specific_to_one_field(tmp_path: Path) -> None:
    """A second, unrelated search problem (a storage tank's radius): the same request completes the plan."""
    tank = {
        "objective": {"quantity": "heat_loss_W", "direction": "minimise", "unit": "W"},
        "design_variables": [{"name": "radius_m", "low": 0.5, "high": 3.0, "unit": "m", "kind": "continuous"}],
        "baseline": {"values": {"radius_m": 1.0}, "source": "the current tank"},
        "evaluation_budget": {"starts": 3, "per_start": 40},
    }
    topic = "Find the tank radius that minimises heat loss for a fixed volume"
    eng = _engine(tmp_path, [])
    model = Model(eng, [lambda text: _with_block(text, tank)], {**_broken_draft(), "study_type": "find_best_design"})
    await eng._node_plan({"topic": topic, "iteration": 0})
    design = plan.parse(plan.plan_path(eng.quest_root).read_text(encoding="utf-8")).design
    assert model.requests == 1 and design["protocol"]["optimisation"]["objective"]["quantity"] == "heat_loss_W"
    assert topic in model.asked[0]


@pytest.mark.asyncio
async def test_a_stop_without_an_ask_does_not_say_the_model_was_asked(tmp_path: Path) -> None:
    eng = _engine(tmp_path, [])
    Model(eng, [_complete], _broken_draft())
    await eng._node_plan({"topic": TOPIC, "iteration": 0})
    (eng.fi_dir / "search_block_asked.json").unlink(missing_ok=True)
    plan_text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    plan.plan_path(eng.quest_root).write_text(plan_text.replace("find_best_design", "measure"), encoding="utf-8")
    # A plan that no longer holds the block, with no model to ask (a one-shot resume without a connection).
    text = plan_text.replace("optimisation:", "ignored_optimisation:") if "optimisation:" in plan_text else plan_text
    plan.plan_path(eng.quest_root).write_text(text, encoding="utf-8")
    eng._client = None
    seen: list[dict[str, Any]] = []
    eng._pause_for_human = lambda **kw: seen.append(kw) or (_ for _ in ()).throw(Paused("plan"))  # type: ignore[method-assign]
    state = {"topic": TOPIC, "iteration": 0, "clarify_answers": {"study_type": "2"}}
    patch = await eng._node_design(state)
    assert seen == []
    stop = eng._search_cannot_start_stop(state, patch["design"])["exec_result"]
    steps = " ".join(stop["no_search_tried"])
    assert "had no model to ask" in steps and "asked the plan's model" not in steps
    assert "another model" not in steps.lower() and op.MEASURE_INSTEAD not in steps


def test_a_block_kept_in_part_stays_adopted_when_a_later_request_gets_no_answer(tmp_path: Path) -> None:
    """FI's record says whether a block the plan's model wrote is in the plan (``adopted``), not only how the last request
    ended: a block kept in part stays in the plan when the next request gets no usable answer."""
    eng = _engine(tmp_path, [])
    eng._record_search_asked(1, 3, "a", "asking")
    eng._record_search_asked(1, 3, "a", "no answer")
    assert not _record(eng).get("adopted"), "nothing taken yet"
    eng._record_search_asked(2, 6, "a", "kept in part")
    for outcome in ("asking", "no answer", "same refusal again"):
        eng._record_search_asked(3, 9, "b", outcome)
        assert _record(eng)["adopted"] is True and _record(eng)["outcome"] == outcome
    other = "settings_asked.json"  # another part of the plan: no record of a search block taken
    eng._record_search_asked(1, 3, "a", "kept", other)
    assert "adopted" not in json.loads((eng.fi_dir / other).read_text(encoding="utf-8"))
