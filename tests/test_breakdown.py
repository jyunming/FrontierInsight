"""A commissioned study is split into parts before its plan is written (core/breakdown.py).

The commission's own ``breakdown`` is used as given, after a lenient reading; without one, ONE model call (node
``breakdown``) writes it. It is kept in ``.fi/breakdown.json``, shown to the plan's model as a block, and listed in
plan.md. A call that fails leaves the plan as it was. A reference input's passage is looked for in the text it names
with the quote check a commission's known value passes.

The model is a fake. The topic of these tests is a made-up draining tank.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from core import breakdown

FIRST = "# Break the Study Into Parts"
SOURCE_WORDS = "The drain constant of the reference tank is 0.25 per hour under the stated inlet conditions"


def _part(**changes: Any) -> dict[str, Any]:
    part: dict[str, Any] = {"id": "s1", "does": "takes the drain constant from the note", "kind": "reference",
                            "inputs": [{"what": "drain constant", "from": "tank_note.md", "passage": SOURCE_WORDS}],
                            "output": "the drain constant", "check": "equals the note's printed value",
                            "share": 0.1, "priority": 1, "drop": None}
    part.update(changes)
    return part


SEARCH = {"id": "s2", "does": "finds the outlet that drains the tank fastest", "kind": "search",
          "inputs": [{"what": "outlet sizes", "from": "commission.scope"}], "output": "the best outlet",
          "check": "the best outlet beats the others by more than the run-to-run spread", "share": 0.5,
          "priority": 2, "drop": 1, "objective": "the drain time in seconds",
          "varies_check": "three outlets run before the search give three different drain times"}


# ---- reading the shape ---------------------------------------------------------------------------------------------------

def test_a_good_part_is_kept_as_given() -> None:
    items, notes = breakdown.read([_part(), SEARCH])
    assert notes == []
    assert [it["id"] for it in items] == ["s1", "s2"]
    assert items[0]["inputs"][0]["passage"] == SOURCE_WORDS and items[0]["share"] == 0.1 and items[0]["drop"] is None
    assert items[1]["objective"] == "the drain time in seconds" and items[1]["drop"] == 1


def test_a_part_of_an_unknown_kind_is_left_out_with_a_note() -> None:
    items, notes = breakdown.read([_part(), _part(id="s9", kind="guess")])
    assert [it["id"] for it in items] == ["s1"]
    assert any("'s9'" in n and "'guess'" in n for n in notes)


def test_shares_adding_up_to_more_than_one_are_scaled_down_with_a_note() -> None:
    items, notes = breakdown.read([_part(share=0.6), {**SEARCH, "share": 0.8}])
    assert abs(sum(it["share"] for it in items) - 1.0) < 1e-9
    assert items[0]["share"] == pytest.approx(0.6 / 1.4)
    assert any("added up to 1.4" in n for n in notes)


def test_starts_and_baseline_are_not_part_of_the_shape() -> None:
    items, notes = breakdown.read([{**SEARCH, "starts": ["the smallest outlet"], "baseline": "the middle outlet"}])
    assert "starts" not in items[0] and "baseline" not in items[0] and notes == []


def test_a_search_without_how_its_objective_varies_is_kept_with_a_note() -> None:
    items, notes = breakdown.read([{k: v for k, v in SEARCH.items() if k != "varies_check"}])
    assert [it["id"] for it in items] == ["s2"] and items[0]["varies_check"] == ""
    assert any("varies_check" in n for n in notes)


def test_never_dropped_may_be_written_as_a_word() -> None:
    items, notes = breakdown.read([_part(drop="never")])
    assert items[0]["drop"] is None and notes == []


# ---- the plan step -------------------------------------------------------------------------------------------------------

class Model:
    """The plan's model: the breakdown request (unless ``split`` is None, then it fails the test), the known value's
    program (none), the plan's draft, then no objections."""

    def __init__(self, eng: Any, split: str | Exception | None) -> None:
        from tests.test_plan_optimisation import EXTRA, _NO_OBJECTIONS
        from tests.test_run_checks import _draft

        self.split, self.asked, self.plan = split, [], []
        self.draft = json.dumps({**_draft({"n": [1, 2, 4]}, 4), "plan": EXTRA})
        self.no_objections = _NO_OBJECTIONS
        eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=self.chat), "aclose": AsyncMock()})()

    async def chat(self, messages: list[dict[str, str]], **kw: Any) -> str:
        prompt = messages[-1]["content"]
        if prompt.startswith(FIRST):
            self.asked.append((prompt, kw.get("node")))
            if self.split is None:
                raise AssertionError("the breakdown is asked of no model")
            if isinstance(self.split, Exception):
                raise self.split
            return self.split
        if prompt.startswith("# Compute a Known Value"):
            return "(no program)"
        self.plan.append(prompt)
        return self.draft if len(self.plan) == 1 else self.no_objections


async def _plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: str | Exception | None,
                given: list[dict[str, Any]] | None = None, kept: dict[str, Any] | None = None) -> tuple[Any, Model]:
    from core import commission
    from core.engine import Engine
    from tests.test_commission import _commission, _engine

    async def off(self: Any, state: Any) -> None:
        return None

    monkeypatch.setattr(Engine, "_read_topic_before_the_prompt", off)
    path = _commission(tmp_path / "order", **({"breakdown": given} if given is not None else {}))
    eng = _engine(tmp_path, path)
    commission.stage(path, eng.quest_root)
    if kept is not None:
        (eng.quest_root / ".fi").mkdir(parents=True, exist_ok=True)
        kept = {"commission_key": breakdown.commission_key(eng._commission_data()), **kept}  # made for this commission
        (eng.quest_root / ".fi" / breakdown.FILE).write_text(json.dumps(kept), encoding="utf-8")
    lit = await eng._node_literature({"topic": eng.config.topic})
    model = Model(eng, split)
    await eng._node_plan({"topic": eng.config.topic, "iteration": 0, **lit})
    return eng, model


def _kept(eng: Any) -> dict[str, Any]:
    return json.loads((eng.quest_root / ".fi" / breakdown.FILE).read_text(encoding="utf-8"))


def _plan_md(eng: Any) -> str:
    return (eng.quest_root / "plan.md").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_commission_s_breakdown_is_used_as_given_and_no_model_is_asked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model = await _plan(tmp_path, monkeypatch, None, given=[_part(), SEARCH])
    assert model.asked == []
    record = _kept(eng)
    assert record["source"] == "commission" and [it["id"] for it in record["items"]] == ["s1", "s2"]
    assert record["items"][0]["inputs"][0]["passage_found"] is True
    assert "HOW THE STUDY IS SPLIT (written by the commission" in model.plan[0]
    assert "s2 [search] finds the outlet that drains the tank fastest" in model.plan[0]
    assert "fixed in the plan exactly as the source gives it, never fitted" in model.plan[0]
    assert "objective: the drain time in seconds" in model.plan[0]
    text = _plan_md(eng)
    assert f"## {breakdown.HEADING}" in text and "Written by the commission before the plan" in text
    assert "**s1** [reference] takes the drain constant from the note" in text


@pytest.mark.asyncio
async def test_without_one_the_model_writes_it_in_one_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reply = "```json\n" + json.dumps({"breakdown": [_part(), SEARCH]}) + "\n```"
    eng, model = await _plan(tmp_path, monkeypatch, reply)
    assert len(model.asked) == 1 and model.asked[0][1] == "breakdown"
    assert "WHAT THE COMMISSION FIXES" in model.asked[0][0], "the model is shown what the commission fixes"
    record = _kept(eng)
    assert record["source"] == "model" and [it["id"] for it in record["items"]] == ["s1", "s2"]
    assert "HOW THE STUDY IS SPLIT (written by FI, before this plan" in model.plan[0]
    assert "Written by FI (one model call) before the plan" in _plan_md(eng)


@pytest.mark.asyncio
async def test_a_failing_call_leaves_the_plan_as_it_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model = await _plan(tmp_path, monkeypatch, RuntimeError("the provider is down"))
    assert len(model.asked) == 1
    assert (eng.quest_root / "plan.md").is_file(), "the plan goes on"
    assert "HOW THE STUDY IS SPLIT" not in model.plan[0]
    log = (eng.fi_dir / "run.log").read_text(encoding="utf-8").splitlines()
    said = [line for line in log if "could not be split into parts" in line]
    assert len(said) == 1 and "WARNING" in said[0] and "the provider is down" in said[0]
    assert "the provider is down" in _kept(eng)["error"], "kept, so a resume does not ask again"


@pytest.mark.asyncio
async def test_a_reference_passage_not_in_its_source_is_marked_and_named_in_plan_md(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unsaid = "The drain constant of the reference tank is 0.40 per hour when the outlet is half closed"
    given = [_part(inputs=[{"what": "drain constant", "from": "tank_note.md", "passage": SOURCE_WORDS},
                           {"what": "half-closed drain constant", "from": "tank_note.md", "passage": unsaid}])]
    eng, model = await _plan(tmp_path, monkeypatch, None, given=given)
    found, missed = _kept(eng)["items"][0]["inputs"]
    assert found["passage_found"] is True and missed["passage_found"] is False
    assert "not confirmed: s1: half-closed drain constant (from tank_note.md)" in model.plan[0]
    assert "half-closed drain constant" not in model.plan[0].split("never fitted or tuned")[1].split("\n")[0]
    assert f"input 'half-closed drain constant' was not found in tank_note.md, so it is not confirmed: \"{unsaid}\"" in (
        _plan_md(eng))


@pytest.mark.asyncio
async def test_a_kept_breakdown_is_used_again_on_a_resume_without_a_call(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kept = {"source": "model", "items": breakdown.read([SEARCH])[0], "notes": []}
    eng, model = await _plan(tmp_path, monkeypatch, None, kept=kept)
    assert model.asked == []
    assert "s2 [search] finds the outlet that drains the tank fastest" in model.plan[0]


def test_a_passage_from_a_commission_field_is_looked_for_in_that_field(tmp_path: Path) -> None:
    data = {"scope": "three outlet diameters of 1, 2 and 4 cm, one fill level", "known_values": []}
    items, _ = breakdown.read([_part(inputs=[{"what": "outlets", "from": "commission.scope",
                                              "passage": "three outlet diameters of 1, 2 and 4 cm"}]),
                               _part(id="s3", inputs=[{"what": "outlets", "from": "task brief",
                                                       "passage": "the brief says five outlets of any size"}])])
    checked = breakdown.check_passages(items, breakdown.text_finder(tmp_path, data, {"s1", "s3"}))
    assert checked[0]["inputs"][0]["passage_found"] is True
    assert checked[1]["inputs"][0].get("passage_found") is None and "task brief" in checked[1]["inputs"][0]["passage_unchecked"]


@pytest.mark.asyncio
async def test_a_reply_that_names_the_source_as_the_request_shows_it_is_checked_there(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    by_label = _part(inputs=[{"what": "drain constant", "from": "[1]", "passage": SOURCE_WORDS}])
    by_title = _part(id="s3", inputs=[{"what": "drain constant", "from": "A made-up tank note", "passage": SOURCE_WORDS}])
    reply = json.dumps({"breakdown": [by_label, by_title]})
    eng, model = await _plan(tmp_path, monkeypatch, reply)
    assert "stated in [1]" in model.asked[0][0], "the request shows the source by its label"
    assert [it["inputs"][0]["passage_found"] for it in _kept(eng)["items"]] == [True, True]
    assert "among them (FI found each passage in its source): s1: drain constant" in model.plan[0]


def test_a_source_with_no_known_value_is_found_by_its_title(tmp_path: Path) -> None:
    said = "Outlets of many sizes were surveyed in twelve tanks."
    (tmp_path / "inputs" / "papers").mkdir(parents=True)
    (tmp_path / "inputs" / "papers" / "survey.md").write_text(f"{said} " * 10, encoding="utf-8")
    data = {"known_values": [], "sources": [{"title": "A made-up outlet survey", "file": "survey.md"}]}
    items, _ = breakdown.read([_part(inputs=[{"what": "tanks", "from": "A made-up outlet survey", "passage": said}])])
    checked = breakdown.check_passages(items, breakdown.text_finder(tmp_path, data, {"s1"}))
    assert checked[0]["inputs"][0]["passage_found"] is True


def test_a_passage_said_to_be_in_the_commission_is_not_found_in_the_breakdown_itself(tmp_path: Path) -> None:
    only_here = "the outlet is closed for the first ten minutes of every run"
    given = [_part(inputs=[{"what": "closing time", "from": "commission", "passage": only_here}])]
    data = {"scope": "three outlet diameters, one fill level", "known_values": [], "breakdown": given}
    items, _ = breakdown.from_commission(data)
    checked = breakdown.check_passages(items, breakdown.text_finder(tmp_path, data, {"s1"}))
    assert checked[0]["inputs"][0]["passage_found"] is False
    shown = breakdown.plan_block({"source": "commission", "items": checked})
    assert "never fitted or tuned." in shown and "not confirmed: s1: closing time (from commission)" in shown


@pytest.mark.asyncio
async def test_a_kept_breakdown_made_for_another_commission_is_not_used(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A quest folder holding the breakdown of another commission (copied with the folder, or a commission changed since):
    the commission's own breakdown is used, not the kept one."""
    other = {"source": "model", "items": breakdown.read([SEARCH])[0], "notes": [], "commission_key": "another"}
    eng, model = await _plan(tmp_path, monkeypatch, None, given=[_part()], kept=other)
    assert model.asked == []
    assert [it["id"] for it in _kept(eng)["items"]] == ["s1"] and _kept(eng)["source"] == "commission"
    assert "s2 [search]" not in model.plan[0]


@pytest.mark.asyncio
async def test_a_kept_part_not_in_the_shape_is_left_out_and_the_plan_goes_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A kept record with a part that lacks its fields ({}) once made the plan step fail when plan.md was written."""
    good = breakdown.read([SEARCH])[0]
    bent = {**good[0], "id": "s3", "inputs": [{}], "share": "bad"}  # an input with no fields, a share that is no number
    kept = {"source": "model", "items": [{}, *good, bent], "notes": []}
    eng, model = await _plan(tmp_path, monkeypatch, None, kept=kept)
    assert model.asked == []
    assert "**s2** [search]" in _plan_md(eng) and "**s3** [search]" in _plan_md(eng)


def test_a_kept_input_keeps_its_passage_mark_when_read_again(tmp_path: Path) -> None:
    items = breakdown.read([_part()])[0]
    items[0]["inputs"][0]["passage_found"] = False
    breakdown.write(tmp_path, items, "model", key="k")
    assert breakdown.load(tmp_path, "k")["items"][0]["inputs"][0]["passage_found"] is False
    assert breakdown.load(tmp_path, "other") is None

