"""A commissioned study's known values are computed from their sources before the plan (core/known_values.py).

The model is a fake: it returns small programs; FI runs them itself, apart from the quest, and judges what they printed.
A value both programs reproduce goes on to the plan, which is told so; anything FI cannot confirm goes on, said to the
plan, and a value two independent programs agree is other than the commission says is said in the quality report too,
never a stop: FI's own programs do not overrule the source. The value is never in a request for a program.

The topic of these tests is a made-up draining tank.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from core import commission, known_values

CASE = "the reference tank, half full, outlet open"
TITLE = "A made-up tank note"
FIRST = "# Compute a Known Value From Its Source"


def _commission(folder: Path, value: float, tolerance: float) -> Path:
    """A valid commission whose one known value is ``value``, stated in its passage and its full text."""
    folder.mkdir(parents=True, exist_ok=True)
    passage = f"The drain constant of the reference tank is {value} per hour under the stated inlet conditions"
    (folder / "tank_note.md").write_text(("A made-up note on a draining tank, used only to test FI. " * 6) + passage
                                         + ". The level falls as the exponential of minus the drain constant times the time.",
                                         encoding="utf-8")
    data = {"question": "How fast does a tank drain through outlets of three sizes?", "scope": "three outlets",
            "limits": {"hours": 2, "model_calls": 60},
            "known_values": [{"name": "drain constant", "value": value, "tolerance": tolerance, "case": CASE,
                              "passage": passage, "source": {"title": TITLE, "doi": "10.0000/tank.1", "file": "tank_note.md"}}],
            "success": [{"condition": "the drain time falls with the outlet", "verify": "compare the runs"}],
            "failure": [{"condition": "the drain time does not depend on the outlet", "verify": "compare the runs"}],
            "doubts": []}
    path = folder / "commission.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert commission.problems(path) == [], "a commission FI's door lets in"
    return path


def _program(*routes: tuple[str, str, str], cannot: str = "") -> str:
    """A reply holding a program that prints one ``KNOWN_JSON`` line per (route, value expression, error expression)."""
    body = ["import json", "", "CASE = {\"outlet\": \"open\", \"fill\": \"half\"}", ""]
    for route, value, error in routes:
        body.append(f"print('KNOWN_JSON: ' + json.dumps({{'route': '{route}', 'value': {value}, 'error': {error}, "
                    "'how': 'made up for a test'}))")
    if cannot:
        body.append(f"print('KNOWN_JSON: ' + json.dumps({{'cannot': '{cannot}'}}))")
    return "```python\n" + "\n".join(body) + "\n```"


RIGHT = _program(("formula", "1 / 4", "0"), ("definition", "2501 / 10000", "2 / 10000"))  # 0.25 both ways


class Model:
    """The plan's model: each request for a program gets the next reply of ``programs``; the plan gets a draft."""

    def __init__(self, eng: Any, programs: list[str]) -> None:
        from tests.test_plan_optimisation import EXTRA, _NO_OBJECTIONS
        from tests.test_run_checks import _draft

        self.programs, self.asked, self.other = list(programs), [], []
        own = {"name": "drain constant", "kind": "special_case", "check": "the drain constant of the tank",
               "expected": 0.3, "tolerance": 0.5, "reference": "derivation: a guess", "case": {"n": 1}, "measure": "k"}
        draft = _draft({"n": [1, 2, 4]}, 4)
        draft["protocol"]["oracles"].append(own)
        self.draft = json.dumps({**draft, "plan": EXTRA})
        self.no_objections = _NO_OBJECTIONS
        eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=self.chat), "aclose": AsyncMock()})()

    async def chat(self, messages: list[dict[str, str]], **_kw: Any) -> str:
        prompt = messages[-1]["content"]
        if prompt.startswith(FIRST):
            self.asked.append(prompt)
            return self.programs.pop(0)
        if prompt.startswith("# Break the Study Into Parts"):
            return '{"breakdown": []}'  # the study split into parts before the plan (tests/test_breakdown.py)
        self.other.append(prompt)
        return self.draft if len(self.other) == 1 else self.no_objections


async def _plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: float, tolerance: float,
                programs: list[str]) -> tuple[Any, Model, dict[str, Any]]:
    from core.engine import Engine
    from tests.test_commission import _engine

    async def off(self: Any, state: Any) -> None:
        return None

    monkeypatch.setattr(Engine, "_read_topic_before_the_prompt", off)
    path = _commission(tmp_path / "order", value, tolerance)
    eng = _engine(tmp_path, path)
    commission.stage(path, eng.quest_root)
    lit = await eng._node_literature({"topic": eng.config.topic})
    model = Model(eng, programs)
    out = await eng._node_plan({"topic": eng.config.topic, "iteration": 0, **lit})
    return eng, model, out


def _record(eng: Any) -> dict[str, Any]:
    return json.loads((eng.quest_root / ".fi" / known_values.RECORD).read_text(encoding="utf-8"))


def _hidden(model: Model, value: float) -> None:
    for prompt in model.asked:
        assert not commission.number_in_text(value, prompt), "the value is never in a request for a program"


@pytest.mark.asyncio
async def test_a_value_both_routes_reproduce_goes_on_and_the_plan_is_told_and_fi_writes_its_check(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [RIGHT])
    assert "stuck" not in out and len(model.asked) == 1, "one program, then the plan"
    assert (eng.quest_root / "plan.md").is_file() and not (eng.quest_root / "needs" / "STUCK.json").exists()
    value = _record(eng)["values"][0]
    assert value["verdict"] == "match" and [r["value"] for r in value["programs"][0]["routes"]] == [0.25, 0.2501]
    assert "WHAT FI COMPUTED OF THE KNOWN VALUES" in model.other[0] and "'drain constant' (0.25): confirmed" in model.other[0]
    _hidden(model, 0.25)
    assert TITLE in model.asked[0] and CASE in model.asked[0] and known_values.WITHHELD in model.asked[0]
    from core import plan

    check = next(o for o in plan.load_design(eng.quest_root)[0]["protocol"]["oracles"] if o["name"] == "drain constant")
    assert check["kind"] == "published_value" and check["expected"] == 0.25 and check["tolerance"] == 0.01, (
        "FI writes the commission's number over the one the plan's model typed")
    assert check["reference"].startswith("[1]") and check["case"] == {"n": 1} and check["measure"] == "k"
    assert "has no check in this plan" not in (eng.quest_root / "plan.md").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_two_programs_that_agree_against_the_commission_go_on_unconfirmed_and_say_so(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Each route is within the commission's tolerance (0.05) of its value; only the two routes, held to their own errors
    # (0 and 0.003), tell that one of them is wrong: 0.6125 and 0.653 are 0.04 apart.
    apart = _program(("formula", "49 / 80", "0"), ("definition", "653 / 1000", "3 / 1000"))
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.6125, 0.05, [apart, apart])
    assert len(model.asked) == 2 and model.other, "a second program, and then the plan goes on"
    assert "Another program" not in model.asked[0] and "Another program computed this value" in model.asked[1]
    assert "653" not in model.asked[1], "the second program is not shown the first one's numbers"
    _hidden(model, 0.6125)
    assert "stuck" not in out and not (eng.quest_root / "needs" / "STUCK.json").exists()
    assert eng._route_after_plan(out) == "design" and (eng.quest_root / "plan.md").exists()
    value = _record(eng)["values"][0]
    assert value["verdict"] == "cannot_judge" and value["computed_other"] is True
    assert "further apart than their errors" in value["why"] and "do not overrule the source" in value["why"]
    assert [[r["value"] for r in p["routes"]] for p in value["programs"]] == [[0.6125, 0.653], [0.6125, 0.653]]
    assert all(p["sha256"] and p["program"] for p in value["programs"])
    assert "'drain constant' (0.6125): not confirmed by FI's own computation" in model.other[0]
    _said_in_the_quality_report(eng, "did not confirm the known value 'drain constant' (the commission's 0.6125 within 0.05), in the same way")


def test_an_older_record_of_a_stop_reads_as_unconfirmed_and_a_row_without_its_number_is_left_out() -> None:
    old = {"name": "drain constant", "value": 0.75, "tolerance": 0.01, "verdict": "no_match", "why": "both gave 0.25"}
    said = known_values.computed_other({"values": [old, {"computed_other": True}, {"name": "k", "computed_other": True},
                                                  "not a value"]})
    assert said == ["FI's two programs did not confirm the known value 'drain constant' (the commission's 0.75 within "
                    "0.01), in the same way, so it is used unconfirmed: both gave 0.25"]
    assert known_values.computed_other({"values": [{"name": "k", "value": 1.5, "computed_other": True}]}) == [],         "no tolerance recorded: no row, rather than a tolerance of 0"
    assert known_values._current(old)["verdict"] == "cannot_judge" and known_values._current({"verdict": "match"}) == {
        "verdict": "match"}


@pytest.mark.asyncio
async def test_a_resume_reads_an_older_stop_back_as_unconfirmed_and_asks_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model, _out = await _plan(tmp_path, monkeypatch, 0.75, 0.01, [RIGHT, RIGHT])
    path = eng.quest_root / ".fi" / known_values.RECORD
    record = json.loads(path.read_text(encoding="utf-8"))
    record["values"][0] = {k: v for k, v in record["values"][0].items() if k != "computed_other"} | {"verdict": "no_match"}
    path.write_text(json.dumps(record), encoding="utf-8")
    model.programs, asked = [], len(model.asked)
    again = await eng._known_values_first({"topic": eng.config.topic})
    assert len(model.asked) == asked and again["values"][0]["verdict"] == "cannot_judge"
    _said_in_the_quality_report(eng, "did not confirm the known value 'drain constant' (the commission's 0.75 within 0.01), in the same way")


def _said_in_the_quality_report(eng: Any, words: str) -> None:
    from core import quality_report

    rows = quality_report._plan_problems(quality_report._Quest(eng.quest_root))
    said = [r for r in rows if words in r["text"]]
    assert said and said[0]["status"] == "disclosed", rows


@pytest.mark.asyncio
async def test_a_changed_known_value_is_said_in_the_quality_report_and_the_study_goes_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The planted fault: the commission says 0.75 where its source's law gives 0.25, and both programs compute 0.25. It
    # is no longer a stop (two programs of one model can share one mistake); it is said, with both programs' numbers.
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.75, 0.01, [RIGHT, RIGHT])
    assert "stuck" not in out and not (eng.quest_root / "needs" / "STUCK.json").exists()
    value = _record(eng)["values"][0]
    assert value["verdict"] == "cannot_judge" and value["computed_other"] is True and "not 0.75 within 0.01" in value["why"]
    assert "'drain constant' (0.75): not confirmed by FI's own computation" in model.other[0]
    _said_in_the_quality_report(eng, "did not confirm the known value 'drain constant' (the commission's 0.75 within 0.01), in the same way")
    assert known_values.computed_other({"values": [{**value, "computed_other": False}]}) == []


@pytest.mark.asyncio
async def test_a_second_program_that_lacks_the_route_the_first_is_off_on_does_not_confirm_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The first program's exact route is off (0.2); its noisy one (0.23, error 0.02) is inside the tolerance. The second
    # gives only the noisy route's name, with an exact 0.18: near the noisy number, 0.02 from the exact one, which it
    # never computed. Before, the noisy pair alone read as "the same numbers" and the study was handed back.
    first = _program(("formula", "1 / 5", "0"), ("definition", "23 / 100", "2 / 100"))
    second = _program(("definition", "18 / 100", "0"))
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [first, second])
    assert "stuck" not in out and not (eng.quest_root / "needs" / "STUCK.json").exists()
    value = _record(eng)["values"][0]
    assert value["verdict"] == "cannot_judge" and "did not compute it by the formula route" in value["why"], value["why"]
    assert "not confirmed by FI's own computation" in model.other[0]


def _r(route: str, value: float, error: float) -> dict[str, Any]:
    return {"route": route, "value": value, "error": error, "how": ""}


def test_two_programs_agree_only_on_every_route_either_ones_verdict_rests_on() -> None:
    exact_off, noisy = _r("formula", 0.2, 0.0), _r("definition", 0.23, 0.02)
    same, said = known_values.agree([exact_off, noisy], [_r("definition", 0.18, 0.0)], 0.25, 0.01)
    assert not same and said == "did not compute it by the formula route"
    same, said = known_values.agree([_r("definition", 0.18, 0.0)], [exact_off, noisy], 0.25, 0.01)
    assert not same and said == "computed it by the formula route, which the first did not"
    # Known positives: the same two routes from both programs, even ones that disagree with each other, agree, and so
    # does a lone noisy route both programs give, further short of a floor than its errors.
    both = [_r("formula", 0.6125, 0.0), _r("definition", 0.653, 0.003)]
    assert known_values.agree(both, both, 0.6125, 0.01) == (True, "the same numbers by the formula and definition route")
    floor = known_values.agree([_r("definition", 0.0090, 2e-4)], [_r("definition", 0.0091, 2e-4)], 0.0104, 5e-5, "at_least")
    assert floor[0]
    # A route the second gives besides, inside the limit, is compared but not needed.
    assert known_values.agree([exact_off], [_r("formula", 0.2001, 1e-4), _r("definition", 0.23, 0.01)], 0.25, 0.01)[0]
    assert known_values.agree([exact_off], [_r("formula", 0.24, 0.0)], 0.25, 0.01) == (False, "gave other numbers")


@pytest.mark.asyncio
async def test_a_first_program_off_and_a_second_that_reproduces_the_value_go_on_unconfirmed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = _program(("formula", "2 / 5", "0"), ("definition", "4001 / 10000", "1 / 10000"))
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [wrong, RIGHT])
    assert "stuck" not in out and not (eng.quest_root / "needs" / "STUCK.json").exists()
    value = _record(eng)["values"][0]
    assert value["verdict"] == "cannot_judge" and "a second, independent one reproduced it" in value["why"]
    assert "'drain constant' (0.25): not confirmed by FI's own computation" in model.other[0]


@pytest.mark.asyncio
async def test_a_program_that_types_the_value_in_is_asked_again_and_then_the_value_is_unconfirmed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    typed = _program(("formula", "0.25", "0"))
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [typed, typed])
    assert "stuck" not in out and len(model.asked) == 2
    assert "types in a number close to the value withheld" in model.asked[1]
    _hidden(model, 0.25)
    value = _record(eng)["values"][0]
    assert value["verdict"] == "cannot_judge" and "no usable program after two requests" in value["why"]


@pytest.mark.asyncio
async def test_a_program_that_says_the_text_cannot_give_the_value_goes_on_unconfirmed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [_program(cannot="the text gives no outlet area")])
    assert "stuck" not in out and len(model.asked) == 1
    value = _record(eng)["values"][0]
    assert value["verdict"] == "cannot_judge" and "the text gives no outlet area" in value["why"]
    assert "not confirmed by FI's own computation" in model.other[0]


@pytest.mark.asyncio
async def test_a_resume_reads_the_record_back_and_asks_for_no_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model, _out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [RIGHT])
    (eng.quest_root / "plan.md").unlink()
    again = Model(eng, [])
    await eng._node_plan({"topic": eng.config.topic, "iteration": 0,
                          **await eng._node_literature({"topic": eng.config.topic})})
    assert again.asked == [] and "confirmed" in again.other[0]


@pytest.mark.asyncio
async def test_without_a_commission_nothing_runs(tmp_path: Path) -> None:
    from core.config import Config, KnowledgeConfig, OutputConfig, ProviderConfig
    from core.engine import Engine

    eng = Engine(Config(topic="How fast does a made-up tank drain?", provider=ProviderConfig(name="openai"),
                        knowledge=KnowledgeConfig(enabled=False), output=OutputConfig(output_dir=tmp_path / "out")))
    assert await eng._known_values_first({"topic": "t"}) is None
    assert known_values.plan_block(None) == ""
    assert not (eng.quest_root / ".fi" / known_values.RECORD).exists()


F, D = "formula", "definition"


@pytest.mark.parametrize("routes,value,tolerance,verdict", [
    ([(F, 2.38462, 0.0)], 2.3846, 1e-4, "match"),  # one route is enough for a value no program types by chance
    ([(D, 0.5, 0.0)], 0.5, 0.05, "cannot_judge"),  # ... and is not for a round one
    ([(F, 0.5, 0.0), (D, 0.40, 0.04)], 0.5, 0.05, "match"),  # three of a route's own errors only widen the tolerance
    ([(F, 0.5, 0.0), (D, 0.40, 0.01)], 0.5, 0.05, "no_match"),
    ([(F, 0.5125, 0.0), (D, 0.5425, 0.005)], 0.5125, 0.05, "no_match"),  # each within the tolerance, apart beyond their errors
])
def test_a_route_is_held_to_the_larger_of_the_tolerance_and_three_of_its_errors(
        routes: list[tuple[str, float, float]], value: float, tolerance: float, verdict: str) -> None:
    given = [{"route": r, "value": v, "error": e} for r, v, e in routes]
    assert known_values.judge(given, value, tolerance)[0] == verdict


def test_the_value_is_masked_however_it_is_written_and_a_round_value_is_left() -> None:
    text = "it is 2.3846 here, 2.385 there, 2.38 in the abstract, -2.3846 below, 23846 never, and 0.5 as a level"
    withheld_text = known_values.withhold(text, 2.3846)
    assert withheld_text.count(known_values.WITHHELD) == 4 and "23846" in withheld_text and "0.5" in withheld_text
    assert known_values.withhold("a level of 0.5", 0.5) == "a level of 0.5"


def test_a_page_header_is_not_read_as_a_huge_number_when_the_value_is_withheld() -> None:
    assert known_values.withhold("2023\n\ne20230014", 1.01741) == "2023\n\ne20230014"
    assert known_values.withhold("a drain of 2e400 or 1.0174 per hour", 1.01741) == f"a drain of 2e400 or {known_values.WITHHELD} per hour"


def test_a_value_written_with_trailing_zeros_is_withheld_in_every_form() -> None:
    kv = {"value": 0.4, "passage": "Table 2 gives a drain constant of 0.400 for the open tank."}
    value = known_values.written(kv)
    assert known_values.decisive(value) and known_values._half_unit(value) == 0.0005
    shown = known_values.withhold("drains of 0.4, 0.40, 0.400, .4 and -0.4; not 0.41, 0.39 or 4.0", value)
    assert shown.count(known_values.WITHHELD) == 5 and "0.41" in shown and "0.39" in shown and "4.0" in shown
    assert known_values.written({"value": 0.5, "passage": "a level of 0.5 here"}) == known_values._decimal(0.5)
    assert known_values.withhold("a level of 0.5", known_values.written({"value": 0.5, "passage": "0.5"})) == "a level of 0.5"
    request = known_values.prompt(__import__("string").Template("$case | $passage | $excerpt"),
                                  {**kv, "name": "drain", "case": "the open tank", "source": {}}, "the text: 0.400 and 0.4")
    assert "0.4" not in request.replace(known_values.WITHHELD, ""), "the request never shows the value"


@pytest.mark.asyncio
async def test_a_program_that_could_not_be_asked_for_is_not_kept_so_the_next_pass_asks_again(tmp_path: Path) -> None:
    path = _commission(tmp_path / "order", 0.25, 0.01)
    quest = tmp_path / "quest"
    commission.stage(path, quest)

    async def refused(prompt: str, second: bool) -> str:
        raise RuntimeError("the provider refused the call")

    async def never(program: Path) -> tuple[int, str, str]:
        raise AssertionError("nothing is run")

    from core.engine_base import _load_prompts

    record = await known_values.check(commission.read(path), quest, template=_load_prompts()["known_value_program"],
                                      ask=refused, execute=never)
    assert record["values"][0]["verdict"] == "cannot_judge" and "could not be asked for" in record["values"][0]["why"]
    assert not (quest / ".fi" / known_values.RECORD).exists(), "a resume asks again instead of reading this back"


def test_a_passage_early_in_a_long_text_is_shown_with_what_follows_it() -> None:
    # A table near the start whose definitions come after the first 12,000 characters (a real text did this).
    text = ("Opening words of a made-up note. " * 150) + "Table 1 states the drain constant." + (
        " Filler of the text. " * 360) + "DEFINITION: the drain constant is the outflow over the level." + " More." * 2000
    shown = known_values.excerpt(text, "Table 1 states the drain constant.")
    assert "Table 1 states the drain constant." in shown and "DEFINITION: the drain constant" in shown
    assert len(shown) <= known_values.EXCERPT_CHARS + 10
    assert text.index("DEFINITION") > known_values.EXCERPT_CHARS, "the definition is past the first 12,000 characters"


@pytest.mark.asyncio
async def test_a_program_that_crashes_is_followed_by_a_second_one_that_decides(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    crash = "```python\nimport json\n\nCASE = {\"outlet\": \"open\"}\n\nraise RuntimeError(\"a made-up crash 7741\")\n```"
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [crash, crash, RIGHT])
    assert "stuck" not in out and len(model.asked) == 3, "written once more with its own error, then a second one"
    assert "a made-up crash <number>" in model.asked[1], "a program that stopped is told its own error, no number"
    assert "Another program computed this value" in model.asked[2] and "7741" not in model.asked[2]
    value = _record(eng)["values"][0]
    assert value["verdict"] == "match" and "a first program gave no value" in value["why"]


@pytest.mark.asyncio
async def test_a_value_too_common_to_hide_is_not_computed_and_no_model_is_asked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.5, 0.01, [])
    assert model.asked == [], "no program is asked for: its writer could not be kept from the value"
    value = _record(eng)["values"][0]
    assert value["verdict"] == "cannot_judge" and "too common a number to hide" in value["why"] and "stuck" not in out


def test_a_value_typed_in_as_text_counts_as_typed_in() -> None:
    for expression in ('float("0.25")', 'float("2.5e-1")'):
        script, why = known_values.program(_program(("formula", expression, "0")), 0.25, 0.01, given="")
        assert script == "" and "types in a number close to the value withheld" in why
    assert known_values.program(_program(("formula", 'float("1") / 4', "0")), 0.25, 0.01, given="")[0]


def test_a_value_assembled_from_pieces_of_text_counts_as_typed_in() -> None:
    for expression in ('float("0." + "25")', 'float("0" + "." + "25")', 'float(f"0.25")', 'float("0.2" "5")',
                       'float(("0." + "25") * 1)'):
        script, why = known_values.program(_program(("formula", expression, "0")), 0.25, 0.01, given="")
        assert script == "" and "types in a number close to the value withheld" in why, expression
    assert known_values.program(_program(("formula", 'float("1" + "0") / 40', "0")), 0.25, 0.01, given="")[0]


def test_a_negative_value_keeps_its_sign_when_its_passage_writes_more_digits() -> None:
    from decimal import Decimal

    value = known_values.written({"value": -0.4, "passage": "a drain of -0.400 per hour"})
    assert value == Decimal("-0.400") and str(value) == "-0.400"
    assert known_values.judge([{"route": "formula", "value": -0.4, "error": 0.0}], value, 0.0005)[0] == "match"


@pytest.mark.asyncio
async def test_a_program_that_stops_with_an_error_after_a_value_line_is_a_crash(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stops = _program(("formula", "1 / 4", "0")).replace("\n```", "\nraise SystemExit(3)\n```")
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [stops, stops, RIGHT])
    assert len(model.asked) == 3, "written once more after it stopped, then a second program is asked for"
    value = _record(eng)["values"][0]
    first = value["programs"][0]
    assert first["routes"] == [] and first["printed_before_it_stopped"][0]["value"] == 0.25
    assert "stopped with an error" in first["why"] and value["verdict"] == "match" and "stuck" not in out


def _stops_with(error: str) -> str:
    return _program(("formula", "1 / 4", "0")).replace("```python\n", f"```python\nraise {error}\n", 1)


@pytest.mark.asyncio
async def test_a_program_that_stops_with_an_error_is_written_once_more_with_that_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A program calling a function the installed library no longer has stopped, and the value went unjudged though
    its method was sound (a live commission run; old code asked a second program and never repaired the first)."""
    gone = _stops_with('AttributeError("module \'numpy\' has no attribute \'trapz\'")')
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [gone, RIGHT])
    assert len(model.asked) == 2 and "Another program" not in model.asked[1]
    assert "stopped with an error before it finished" in model.asked[1] and "trapz" in model.asked[1]
    value = _record(eng)["values"][0]
    assert value["verdict"] == "match" and len(value["programs"]) == 1, "the repaired program decides; no second one"
    first = value["programs"][0]
    assert first["program"].endswith("_again.py") and first["stopped_first"]["returncode"] != 0
    assert "trapz" in first["stopped_first"]["why"] and (eng.quest_root / ".fi" / "known_values").is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize("said", ['"not " + str(1 / 4)', '"share " + str(100 // 4) + "%"', '"ratio 1/4"',
                                  '"x" + str(1 / 4)', '"share " + chr(188)'])
async def test_the_error_a_program_stopped_with_is_told_with_no_number_in_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str) -> None:
    """A number in the error is one the program computed; written another way (25%, 1/4) the value would get past
    the withholding (external review of the repair), so no number of the error is told."""
    eng, model, _ = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [_stops_with(f"ValueError({said})"), RIGHT])
    note = model.asked[1].split("stopped with an error before it finished:", 1)[1].split("Write the program", 1)[0]
    assert "ValueError" in note and not any(ch.isdigit() or ch == chr(188) for ch in note), note
    _hidden(model, 0.25)


@pytest.mark.asyncio
async def test_a_program_written_again_after_it_stopped_is_asked_for_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unusable reply to the repair request is not asked for again: one more call at most per program that stops."""
    typed = _program(("formula", "0.25", "0"))
    eng, model, _ = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [_stops_with('OverflowError("range")'), typed, RIGHT])
    assert len(model.asked) == 3 and "Another program computed this value" in model.asked[2]
    first = _record(eng)["values"][0]["programs"][0]
    assert first["returncode"] != 0 and "the reply could not be used" in first["why"]


@pytest.mark.asyncio
async def test_the_record_of_a_program_that_stopped_is_kept_whole(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stops = _program(("formula", "1 / 4", "0")).replace("\n```", "\nraise SystemExit(3)\n```")
    eng, model, _ = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [stops, RIGHT])
    first = _record(eng)["values"][0]["programs"][0]
    kept = first["stopped_first"]
    assert kept["printed_before_it_stopped"][0]["value"] == 0.25 and "KNOWN_JSON" in kept["stdout_tail"]
    assert first["verdict"] == "match" and first["program"].endswith("_again.py")


@pytest.mark.asyncio
async def test_a_second_program_that_stops_is_repaired_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = _program(("formula", "3 / 10", "0"))
    gone = _stops_with('OverflowError("math range error")')
    eng, model, out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [wrong, gone, RIGHT])
    assert len(model.asked) == 3 and "Another program computed this value" in model.asked[2]
    assert "stopped with an error before it finished" in model.asked[2]
    value = _record(eng)["values"][0]
    assert [p["verdict"] for p in value["programs"]] == ["no_match", "match"]
    assert value["programs"][1]["stopped_first"]["returncode"] != 0


def test_a_route_counts_once_and_only_under_its_own_name() -> None:
    line = 'KNOWN_JSON: {"route": "%s", "value": 1, "error": 0}'
    routes, _ = known_values.printed("\n".join([line % "formula", line % "formula", line % "check", line % "Definition"]))
    assert [r["route"] for r in routes] == ["formula", "definition"]
    one, _ = known_values.printed("\n".join([line % "formula", line % "formula"]))
    assert len(one) == 1 and known_values.judge(one, 1.0, 0.1)[0] == "cannot_judge"


@pytest.mark.asyncio
async def test_each_known_value_is_kept_as_it_is_done_so_a_stop_asks_again_only_for_the_rest(tmp_path: Path) -> None:
    import asyncio
    import sys

    path = _commission(tmp_path / "order", 0.25, 0.01)
    quest = tmp_path / "quest"
    commission.stage(path, quest)
    data = commission.read(path)
    data["known_values"].append({**data["known_values"][0], "name": "outlet constant"})
    asked: list[str] = []

    async def ask(prompt: str, second: bool) -> str:
        asked.append(prompt)
        if len(asked) > 1:
            raise asyncio.CancelledError  # the quest stops while the second value's program is asked for
        return RIGHT

    async def execute(program: Path) -> tuple[int, str, str]:
        run = await asyncio.create_subprocess_exec(sys.executable, str(program), stdout=asyncio.subprocess.PIPE,
                                                   stderr=asyncio.subprocess.PIPE)
        out, err = await run.communicate()
        return run.returncode or 0, out.decode(), err.decode()

    from core.engine_base import _load_prompts

    with pytest.raises(asyncio.CancelledError):
        await known_values.check(data, quest, template=_load_prompts()["known_value_program"], ask=ask, execute=execute)
    kept = json.loads((quest / ".fi" / known_values.RECORD).read_text(encoding="utf-8"))
    assert [v["name"] for v in kept["values"]] == ["drain constant"] and kept["values"][0]["verdict"] == "match"
    asked.clear()

    async def again(prompt: str, second: bool) -> str:
        asked.append(prompt)
        return RIGHT

    record = await known_values.check(data, quest, template=_load_prompts()["known_value_program"], ask=again,
                                      execute=execute)
    assert len(asked) == 1 and [v["verdict"] for v in record["values"]] == ["match", "match"]


def test_a_known_value_the_plan_has_no_check_for_gets_one_from_fi() -> None:
    data = {"known_values": [{"name": "drain constant", "value": 0.25, "tolerance": 0.01, "case": CASE,
                              "passage": "The drain constant is 0.25 per hour", "source": {"file": "tank_note.md"}}]}
    for oracles in ([], ["Drain constant"]):
        design = known_values.fill_checks({"protocol": {"oracles": oracles}}, data, {"tank_note.md": "2"})
        (check,) = design["protocol"]["oracles"]
        assert check["kind"] == "published_value" and check["expected"] == 0.25 and check["tolerance"] == 0.01
        assert check["reference"].startswith("[2]") and check["name"].lower() == "drain constant"
    added = known_values.fill_checks({"protocol": {}}, data, {})["protocol"]["oracles"][0]
    assert added["name"] == "drain constant" and CASE in added["check"]
    note = commission.oracle_gaps(data, {"oracles": []})
    assert len(note) == 1 and "FI added one from the commission" in note[0]


def test_a_value_the_source_gives_as_a_floor_is_matched_by_any_number_not_below_it() -> None:
    """A source that states only a floor ("the constant exceeds 0.25") is met by a correct 0.31: it was 'not reproduced'
    when every known value was a number to equal (old code), and a number below the floor still is not met."""
    above = [{"route": "definition", "value": 0.31, "error": 1e-6, "how": ""}]
    assert known_values.judge(above, 0.25, 0.01, "at_least")[0] == "match"
    assert known_values.judge(above, 0.25, 0.01)[0] == "no_match", "a value to equal is still held to its tolerance"
    below = [{"route": "definition", "value": 0.23, "error": 1e-6, "how": ""}]
    verdict, why = known_values.judge(below, 0.25, 0.01, "at_least")
    assert verdict == "no_match" and "at least 0.25" in why
    assert known_values.judge(above, 0.25, 0.01, "at_most")[0] == "no_match"
    assert known_values.judge(below, 0.25, 0.01, "at_most")[0] == "match"


def test_the_studys_check_of_a_floor_is_its_shortfall_and_is_filled_once_however_often_the_plan_is_written() -> None:
    """The check FI writes for a floor measures how far the quantity falls short of it, expecting 0, so every check of
    a number judges it on one side; a plan written again with FI's form is not wrapped twice, and a check with nothing
    to measure by has no expected value to be failed against."""
    from core import oracle_check, trial_runner

    data = {"known_values": [{"name": "drain constant", "value": 0.25, "tolerance": 0.01, "case": CASE, "bound": "at_least",
                              "passage": "The drain constant exceeds 0.25 per hour", "source": {"file": "tank_note.md"}}]}
    design = {"protocol": {"oracles": [{"name": "drain constant", "expected": 0.3, "tolerance": 0.2, "bound": "at_most",
                                        "case": {"outlet": "open"}, "measure": "k"}]}}
    once = known_values.fill_checks(design, data, {"tank_note.md": "2"})
    (check,) = once["protocol"]["oracles"]
    assert (check["measure"], check["expected"], check["tolerance"], check["bound"]) == ("max(0, 0.25 - (k))", 0.0, 0.01,
                                                                                         "at_least")
    assert "at least 0.25" in check["reference"]
    again = known_values.fill_checks(once, data, {"tank_note.md": "2"})
    assert again["protocol"]["oracles"][0]["measure"] == check["measure"]
    verdicts = []
    for k in (0.31, 0.245, 0.2):
        measured, _why = trial_runner._check_from(check["name"], check["measure"], {"k": k}, {"outlet": "open"})
        verdicts.append(oracle_check.judged([check], {"checks": [measured]})[0]["passed_by_engine"])
    assert verdicts == [True, True, False]
    added = known_values.fill_checks({"protocol": {}}, data, {})["protocol"]["oracles"][0]
    assert "expected" not in added and oracle_check.limit_of(added)[1] is None
    assert "at least 0.25" in commission.oracle_gaps(data, {"oracles": []})[0]


def test_a_commission_names_a_floor_or_a_ceiling_only_in_the_words_fi_reads(tmp_path: Path) -> None:
    path = _commission(tmp_path / "bound", 0.25, 0.01)
    data = json.loads(path.read_text(encoding="utf-8"))
    for word, ok in (("at_least", True), ("at most", True), ("above", False)):
        data["known_values"][0]["bound"] = word
        path.write_text(json.dumps(data), encoding="utf-8")
        found = [p for p in commission.problems(path) if "`bound`" in p]
        assert (found == []) is ok, (word, found)
    block = commission.prompt_block({**data, "known_values": [{**data["known_values"][0], "bound": "at_least"}]}, {})
    assert "at least 0.25" in block and "the quantity itself" in block


def test_a_limits_check_keeps_one_form_for_a_negative_limit_and_a_quantity_the_plan_already_clipped() -> None:
    """Review of the limit checks: a negative limit was wrapped twice when the plan was written again (a ceiling of
    -0.25 then failed a correct -1), and a quantity the plan clipped at the limit (``min(k, 0.25)``) hid a crossing."""
    for value, bound in ((-0.25, "at_least"), (-0.25, "at_most"), (0.25, "at_least")):
        once = known_values.wrap("k", value, bound)
        assert known_values.unwrap(once, value, bound) == "k", (value, bound)
    assert known_values.unwrap("min(k, 0.25)", 0.25, "at_most") == "k"
    assert known_values.unwrap("max(0.25, k)", 0.25, "at_least") == "k"
    assert known_values.unwrap("min(k, 0.3)", 0.25, "at_most") == "min(k, 0.3)", "another number is the plan's own"


def test_a_limits_check_with_nothing_to_measure_keeps_no_number_of_the_models_and_a_criterion_on_it_reads_the_shortfall(
) -> None:
    from core import oracle_check

    data = {"known_values": [{"name": "drain constant", "value": 0.25, "tolerance": 0.01, "case": CASE, "bound": "at_least",
                              "passage": "The drain constant exceeds 0.25 per hour", "source": {"file": "tank_note.md"}}]}
    design = {"protocol": {"oracles": [{"name": "drain constant", "expected": 42}],
                           "criteria": [{"name": "fast", "oracle": "drain constant", "use": "value", "direction": "higher",
                                         "target": 0.25, "tolerance": 0.01},
                                        {"name": "other", "oracle": "outlet", "use": "value", "direction": "higher",
                                         "target": 1, "tolerance": 0.1}]}}
    out = known_values.fill_checks(design, data, {})["protocol"]
    assert "expected" not in out["oracles"][0] and oracle_check.limit_of(out["oracles"][0])[1] is None
    assert {k: out["criteria"][0][k] for k in ("use", "direction", "target")} == {"use": "error", "direction": "lower",
                                                                                   "target": 0}
    assert out["criteria"][1] == design["protocol"]["criteria"][1]


def test_two_ways_of_computing_a_floor_that_differ_but_both_clear_it_hand_nothing_back() -> None:
    routes = [{"route": "formula", "value": 0.31, "error": 0.0, "how": ""},
              {"route": "definition", "value": 0.40, "error": 0.0, "how": ""}]
    assert known_values.judge(routes, 0.25, 0.01, "at_least")[0] == "cannot_judge"
    assert known_values.judge(routes, 0.25, 0.01)[0] == "no_match", "a value to equal is still not reproduced"


def test_a_proportions_shortfall_of_a_floor_is_judged_on_its_binomial_interval() -> None:
    """Ten successes in ten trials fall 0 short of a floor of 0.9 every time, a spread of 0 that passed the check; the
    proportion's interval says ten trials cannot show the rate is 0.9 or more."""
    from core import mc_error

    measure = known_values.wrap("hit", 0.9, "at_least")
    verdicts = []
    for n, hits in ((10, 10), (400, 400), (400, 300)):
        rows = [{"hit": 1.0}] * hits + [{"hit": 0.0}] * (n - hits)
        stat = mc_error.statistic(rows, measure, (), 0.0, 0.01, ["hit"], repeated=True)
        verdicts.append(mc_error.mean_verdict(stat, 0.0, 0.01))
    assert verdicts == [None, "pass", "fail"]


def test_a_floor_on_a_random_quantity_is_judged_on_the_shortfall_of_its_mean() -> None:
    """Trials of 0 and 0.06 have a mean of 0.03, above a floor of 0.02; the mean of each trial's shortfall (0.01) is
    not how far the mean falls short, and failed the check (second review of the limit checks)."""
    from core import mc_error

    rows = [{"share": 0.0}, {"share": 0.06}] * 200
    measure = known_values.wrap("share", 0.02, "at_least")
    stat = mc_error.statistic(rows, measure, (), 0.0, 0.0005, [], repeated=True)
    assert stat["on"] == "means" and abs(stat["inner_mean"] - (0.02 - 0.03)) < 1e-12
    assert mc_error.mean_verdict(stat, 0.0, 0.0005) == "pass"
    low = mc_error.statistic([{"share": 0.0}, {"share": 0.024}] * 200, measure, (), 0.0, 0.0005, [], repeated=True)
    assert mc_error.mean_verdict(low, 0.0, 0.0005) == "fail"
    plan = mc_error.statistic([{"hit": 1.0}, {"hit": 0.0}] * 200, "max(0, 0.9 - hit)", (), 0.45, 0.01, ["hit"], repeated=True)
    assert plan["on"] == "trials", "a formula the plan wrote expecting another number is still read trial by trial"


def test_a_criterion_with_another_bar_on_a_limits_value_is_left_out_and_said() -> None:
    data = {"known_values": [{"name": "drain constant", "value": 0.25, "tolerance": 0.01, "case": CASE, "bound": "at_least",
                              "passage": "The drain constant exceeds 0.25 per hour", "source": {"file": "tank_note.md"}}]}
    criteria = [{"name": "not too fast", "oracle": "drain constant", "use": "value", "direction": "lower", "target": 0.3,
                 "tolerance": 0.01},
                {"name": "well above", "oracle": "drain constant", "use": "value", "direction": "higher", "target": 0.4,
                 "tolerance": 0.01}]
    design = {"protocol": {"oracles": [{"name": "drain constant", "case": {"outlet": "open"}, "measure": "k"}],
                           "criteria": criteria}}
    assert known_values.fill_checks(design, data, {})["protocol"]["criteria"] == []
    notes = commission.oracle_gaps(data, design["protocol"])
    assert len(notes) == 2 and all("FI left it out" in n for n in notes)


@pytest.mark.asyncio
async def test_a_value_done_on_a_resume_is_kept_beside_the_values_already_on_disk(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A's program cannot be asked for and B is done; on the resume A is done: every write keeps B.
    import asyncio
    import sys

    path = _commission(tmp_path / "order", 0.25, 0.01)
    quest = tmp_path / "quest"
    commission.stage(path, quest)
    data = commission.read(path)
    data["known_values"] = [{**data["known_values"][0], "name": "outlet constant"}, data["known_values"][0]]

    async def first(prompt: str, second: bool) -> str:
        if "outlet constant" in prompt:
            raise RuntimeError("the provider refused the call")
        return RIGHT

    async def execute(program: Path) -> tuple[int, str, str]:
        run = await asyncio.create_subprocess_exec(sys.executable, str(program), stdout=asyncio.subprocess.PIPE,
                                                   stderr=asyncio.subprocess.PIPE)
        out, err = await run.communicate()
        return run.returncode or 0, out.decode(), err.decode()

    from core.engine_base import _load_prompts

    template = _load_prompts()["known_value_program"]
    await known_values.check(data, quest, template=template, ask=first, execute=execute)
    record = quest / ".fi" / known_values.RECORD
    assert [v["name"] for v in json.loads(record.read_text(encoding="utf-8"))["values"]] == ["drain constant"]
    written: list[list[str]] = []
    real = Path.write_text

    def spy(self: Path, text: str, *a: Any, **kw: Any) -> int:
        if self == record:
            written.append([v["name"] for v in json.loads(text)["values"]])
        return real(self, text, *a, **kw)

    monkeypatch.setattr(Path, "write_text", spy)

    async def again(prompt: str, second: bool) -> str:
        assert "outlet constant" in prompt, "the value already done is not asked again"
        return RIGHT

    await known_values.check(data, quest, template=template, ask=again, execute=execute)
    assert written and all("drain constant" in names for names in written), written
    assert written[-1] == ["outlet constant", "drain constant"]


@pytest.mark.asyncio
async def test_the_repair_of_a_checks_numbers_still_names_a_published_value_and_a_new_check_does_not(
        tmp_path: Path) -> None:
    from tests.test_plan_parts_only import ORACLE, Scripted, _design, _planned

    eng, _path, _before = _planned(tmp_path)
    model = Scripted(eng, [{"protocol": {"oracles": [{"name": "no_gain", "expected": 0, "tolerance": 0.03}]}}])
    assert await eng._declare_oracles(["The check 'no_gain' has no numeric expected value."]) is True
    assert "convergence_rate, published_value)" in model.prompts[0], "a check a quest has keeps its kind"
    design = _design()
    design["protocol"].pop("oracles")
    eng, _path, _before = _planned(tmp_path / "new", design)
    model = Scripted(eng, [{"protocol": {"oracles": [ORACLE]}}])
    assert await eng._declare_oracles() is True
    assert "published_value" not in model.prompts[0], "a new check is never a published value the model types"


def test_the_note_on_a_plan_with_no_check_still_names_a_published_benchmark() -> None:
    from core import oracle_check

    assert "a published benchmark value" in oracle_check.problems([], None, 0)[0]


def test_only_the_whole_text_expression_is_read_and_constant_f_strings_and_deep_chains_are_handled() -> None:
    def program(expression: str) -> tuple[str, str]:
        return known_values.program(_program(("formula", expression, "0")), 0.25, 0.00001, given="")

    assert program('float("0." + "25" + "7")')[0], "0.257 is not the value withheld: its inner piece is not read alone"
    for typed in ('float(f"{0.2}{5}")', "float(f\"{'0.'!s}{'25'!s}\")"):
        assert program(typed)[0] == "", typed
    long = " + ".join(['"a"'] * 1500)  # past the depth cap: not folded, and nothing is raised
    assert program(f"len({long})")[0]
    assert program('len((("ab" * 20) * 20) * 20 * 20)')[0]  # text past the length cap is not folded either


async def _run_through_fi(tmp_path: Path, script: str) -> dict[str, Any]:
    import subprocess
    import sys

    async def execute(path: Path) -> tuple[int, str, str]:
        done = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, cwd=str(path.parent))
        return done.returncode, done.stdout, done.stderr

    return await known_values._ran(tmp_path / "kv" / "k_1.py", script, execute)


@pytest.mark.asyncio
async def test_the_plan_is_shown_the_case_a_confirmed_value_was_computed_at(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A plan told only "confirmed" built a model that could not take the source's construction, and the study's check of
    # the value could never pass; FI hands on the case its own program ran with.
    eng, model, _out = await _plan(tmp_path, monkeypatch, 0.25, 0.01, [RIGHT])
    program = _record(eng)["values"][0]["programs"][0]
    assert program["case_used"] == {"outlet": "open", "fill": "half"} and program["routes"][0]["value"] == 0.25
    assert '"outlet": "open"' in model.other[0] and "must be able to take this case" in model.other[0]
    assert "made up for a test" in model.other[0]


@pytest.mark.asyncio
async def test_the_case_shown_is_the_one_the_program_ran_with(tmp_path: Path) -> None:
    script = ("import json, math\nCASE = {'n': 3, 'w': (1, 2)}\nCASE['n'] = 30\nCASE['s'] = math.sqrt(4.0)\n"
              "print('KNOWN_JSON: ' + json.dumps({'route': 'definition', 'value': CASE['n'] / 120, 'error': 0}))\n")
    ran = await _run_through_fi(tmp_path, script)
    assert ran["returncode"] == 0 and ran["case_used"] == {"n": 30, "w": [1, 2], "s": 2.0}
    assert ran["routes"][0]["value"] == 0.25 and known_values._CASE_LINE not in ran["stdout_tail"]


@pytest.mark.asyncio
async def test_a_program_that_stops_with_an_error_records_no_case(tmp_path: Path) -> None:
    ran = await _run_through_fi(tmp_path, "CASE = {'n': 3}\nraise ValueError('the root finder gave up')\n")
    assert ran["returncode"] != 0 and "case_used" not in ran and "ValueError" in ran["_failed"]
    ran = await _run_through_fi(tmp_path, "import sys\nCASE = {'n': 3}\nsys.exit(2)\n")
    assert ran["returncode"] == 2 and "case_used" not in ran
    ran = await _run_through_fi(tmp_path, "import sys\nCASE = {'n': 3}\nsys.exit(0)\n")
    assert ran["returncode"] == 0 and ran["case_used"] == {"n": 3}


def test_no_case_is_shown_for_a_value_not_confirmed_an_older_record_or_a_case_too_long() -> None:
    off = {"name": "k", "value": 0.25, "verdict": "no_match", "why": "off",
           "programs": [{"verdict": "no_match", "case_used": {"n": 3}, "routes": []}]}
    older = {"name": "k", "value": 0.25, "verdict": "match", "why": "reproduced",
             "programs": [{"verdict": "match", "routes": [{"route": "formula", "value": 0.25, "how": "h"}]}]}
    long = {**older, "programs": [{**older["programs"][0], "case_used": {"v": [0.123456] * 1000}}]}
    for value in (off, older, long):
        assert "must be able to take this case" not in known_values.plan_block({"values": [value]})


@pytest.mark.asyncio
async def test_fis_wrapper_changes_nothing_of_how_the_program_runs_or_what_it_printed(tmp_path: Path) -> None:
    line = "print('KNOWN_JSON: ' + json.dumps({'route': 'definition', 'value': 0.25, 'error': 0}), end='')\n"
    ran = await _run_through_fi(tmp_path, "import json\nCASE = {'n': 3}\n" + line)
    assert ran["routes"][0]["value"] == 0.25 and ran["case_used"] == {"n": 3}, "a last line with no newline is kept"
    forged = "import json\nprint('KNOWN_CASE: {\"n\": 9}')\nCASE = {'n': 3}\n" + line
    assert (await _run_through_fi(tmp_path, forged))["case_used"] == {"n": 3}, "a program cannot print FI's line"
    odd = ("import json, sys\nclass Odd:\n    def tolist(self):\n        raise RuntimeError('no')\n"
           "CASE = {'n': Odd()}\nassert __name__ == '__main__' and sys.modules['__main__'].CASE is CASE\n" + line)
    ran = await _run_through_fi(tmp_path, odd)
    assert ran["returncode"] == 0 and ran["routes"][0]["value"] == 0.25 and "case_used" not in ran


@pytest.mark.asyncio
async def test_the_programs_notes_on_its_case_come_with_the_values(tmp_path: Path) -> None:
    script = ("import json\nCASE = {\n    # cells: (volume share, inflow rate)\n    'cells': [(0.2, 1.0), (0.8, 0.05)],  # eq (4)\n}\n"
              "x = 1  # not a note on the case\n"
              "print('KNOWN_JSON: ' + json.dumps({'route': 'definition', 'value': 0.25, 'error': 0}))\n")
    ran = await _run_through_fi(tmp_path, script)
    assert ran["case_notes"] == ["cells: (volume share, inflow rate)", "eq (4)"]
    value = {"name": "k", "value": 0.25, "verdict": "match", "why": "reproduced", "programs": [{**ran, "verdict": "match"}]}
    block = known_values.plan_block({"values": [value]})
    assert '"cells": [[0.2, 1.0], [0.8, 0.05]]' in block and "(the program's note: cells: (volume share, inflow rate))" in block
    assert "not a note" not in block


# ---- a commission's hours bound the check (a model call stopped at the time left) ------------------------------------


class _Timed:
    """A model client whose replies come after a delay: ``(seconds, reply)`` per request, in order."""

    def __init__(self, replies: list[tuple[float, str]]) -> None:
        self.replies, self.asked = list(replies), 0

    async def chat(self, messages: list[dict[str, str]], **_kw: Any) -> str:
        import asyncio

        self.asked += 1
        delay, reply = self.replies.pop(0)
        await asyncio.sleep(delay)
        return reply

    async def aclose(self) -> None:
        return None


def _timed_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replies: list[tuple[float, str]],
                  budget_s: float | None) -> tuple[Any, _Timed]:
    """An engine on a commission whose known-value check may take ``budget_s`` (``None``: the commission's clock
    cannot be read), the floor set low so a budget of seconds is not refused at once."""
    from core.engine import Engine
    from core.run_checks import WRITING_RESERVE_S
    from tests.test_commission import _engine

    monkeypatch.setattr(known_values, "FLOOR_S", 0.5, raising=False)
    left = None if budget_s is None else WRITING_RESERVE_S + budget_s / getattr(known_values, "SHARE", 0.2)
    monkeypatch.setattr(Engine, "_study_left_s", lambda self: left)
    path = _commission(tmp_path / "order", 0.25, 0.01)
    eng = _engine(tmp_path, path)
    commission.stage(path, eng.quest_root)
    client = _Timed(replies)
    eng._client = client
    return eng, client


def _call_outcomes(eng: Any) -> list[str]:
    path = eng.quest_root / ".fi" / "model_calls.jsonl"
    return [json.loads(line).get("outcome") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.asyncio
async def test_a_request_for_a_program_still_running_when_the_checks_time_is_spent_is_stopped_and_the_value_goes_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A model thought for ten minutes over one known value's program in a 1 h commission, and nothing bounded it by the
    study's time. Now the request is stopped at the check's budget, recorded as cut, and the value goes on unconfirmed:
    said in the quality report, never a match, and computed again by a later pass."""
    import time

    eng, client = _timed_engine(tmp_path, monkeypatch, [(30.0, RIGHT)], budget_s=2.0)
    began = time.monotonic()
    record = await eng._known_values_first({"topic": eng.config.topic})
    assert time.monotonic() - began < 15.0, "the request was stopped at the budget, not answered after 30 s"
    value = record["values"][0]
    assert value["verdict"] == "cannot_judge" and value.get("time_cut") and value["why"].startswith(known_values.TIME_CUT)
    assert _call_outcomes(eng)[-1] == "cut_for_time", "the stopped call has its line in the record of calls"
    kept = _record(eng)["values"][0]
    assert kept.get("time_cut"), "kept on disk for the quality report"
    said = known_values.not_computed_for_time(_record(eng))
    assert len(said) == 1 and "'drain constant'" in said[0] and "the study's time was kept for its run" in said[0]
    from core import quality_report

    rows = quality_report._plan_problems(quality_report._Quest(eng.quest_root))
    assert any("did not finish computing the known value 'drain constant'" in r["text"] for r in rows)
    # a later pass with the time computes it again: never read back as done
    eng._client = _Timed([(0.0, RIGHT)])
    monkeypatch.setattr(type(eng), "_study_left_s", lambda self: None)
    again = await eng._known_values_first({"topic": eng.config.topic})
    assert again["values"][0]["verdict"] == "match" and not again["values"][0].get("time_cut")
    assert not _record(eng)["values"][0].get("time_cut")


@pytest.mark.asyncio
async def test_a_request_answered_within_the_checks_time_still_confirms_the_value(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, client = _timed_engine(tmp_path, monkeypatch, [(0.2, RIGHT)], budget_s=60.0)
    record = await eng._known_values_first({"topic": eng.config.topic})
    assert record["values"][0]["verdict"] == "match" and not record["values"][0].get("time_cut")
    assert "cut_for_time" not in _call_outcomes(eng) and client.asked == 1


@pytest.mark.asyncio
async def test_without_a_commission_clock_no_request_is_given_a_deadline(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine import Engine

    seen: list[Any] = []
    real = Engine._chat

    async def spy(self: Any, prompt: str, **kw: Any) -> str:
        seen.append(kw.get("deadline_s"))
        return await real(self, prompt, **kw)

    monkeypatch.setattr(Engine, "_chat", spy)
    eng, _client = _timed_engine(tmp_path, monkeypatch, [(0.0, RIGHT)], budget_s=None)
    record = await eng._known_values_first({"topic": eng.config.topic})
    assert record["values"][0]["verdict"] == "match" and seen == [None]


async def _run_program(program: Path, limit_s: float | None = None) -> tuple[int, str, str]:
    import asyncio
    import sys

    run = await asyncio.create_subprocess_exec(sys.executable, str(program), stdout=asyncio.subprocess.PIPE,
                                               stderr=asyncio.subprocess.PIPE)
    out, err = await run.communicate()
    return run.returncode or 0, out.decode(), err.decode()


@pytest.mark.asyncio
async def test_no_program_is_asked_for_with_under_the_floor_of_the_checks_time_left(tmp_path: Path) -> None:
    path = _commission(tmp_path / "order", 0.25, 0.01)
    quest = tmp_path / "quest"
    commission.stage(path, quest)
    asked: list[str] = []

    async def ask(prompt: str, second: bool, deadline_s: float | None = None) -> str:
        asked.append(prompt)
        return RIGHT

    from core.engine_base import _load_prompts

    template = _load_prompts()["known_value_program"]
    record = await known_values.check(commission.read(path), quest, template=template, ask=ask, execute=_run_program,
                                      budget_s=getattr(known_values, "FLOOR_S", 60.0) - 1)
    assert asked == [] and record["values"][0].get("time_cut") and record["values"][0]["verdict"] == "cannot_judge"
    record = await known_values.check(commission.read(path), quest, template=template, ask=ask, execute=_run_program)
    assert len(asked) == 1 and record["values"][0]["verdict"] == "match", "a later pass with the time computes it"


def _runs_late(eng: Any, late_s: float) -> list[float]:
    """The engine's own runs of a program, through its ``execute`` adapter: each limit it is given is kept, and the run
    ends ``late_s`` later having printed what the program prints (it ran to the end, after the check's time)."""
    import asyncio
    import subprocess
    import sys

    limits: list[float] = []

    async def run_in_env(argv: list[str], *, timeout_s: float = 180, **_kw: Any) -> tuple[int, str, str]:
        limits.append(timeout_s)
        await asyncio.sleep(late_s)
        ran = subprocess.run([sys.executable, str(eng.quest_root / argv[0])], capture_output=True, text=True,
                             cwd=eng.quest_root, timeout=60)
        return ran.returncode, ran.stdout, ran.stderr

    eng._run_in_env = run_in_env
    return limits


@pytest.mark.asyncio
async def test_a_programs_run_through_the_engine_gets_no_more_than_the_time_left_and_a_late_end_is_no_match(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With under a second of the check left, the engine once gave the run a whole second, and a program that then
    ended after the check's time with the right number was judged a match. Now its run is held to the time left and a
    run that ends after it is a time cut, never a match; with under the floor left no program is run at all."""
    eng, _client = _timed_engine(tmp_path / "a", monkeypatch, [(0.0, RIGHT)], budget_s=0.9)
    monkeypatch.setattr(known_values, "FLOOR_S", 0.05)  # the setup before the run may take most of the 0.9 s
    limits = _runs_late(eng, 1.2)
    value = (await eng._known_values_first({"topic": eng.config.topic}))["values"][0]
    assert len(limits) == 1 and 0.0 < limits[0] <= 0.9 + 1e-6, f"held to the check's time left, not a whole second: {limits}"
    assert value["verdict"] == "cannot_judge" and value.get("time_cut") and "ended after the check's time" in value["why"]
    # under the floor left when the program is ready: it is not run
    ran: list[float | None] = []

    async def execute(program: Path, limit_s: float | None = None) -> tuple[int, str, str]:
        ran.append(limit_s)
        return 0, "", ""

    kept = await known_values._ran(tmp_path / "b" / "p.py", "print(1)", execute, lambda: known_values.FLOOR_S / 2)
    said = known_values._settled(kept, 1.0, 0.1, "")
    assert ran == [] and said["verdict"] == "cannot_judge" and said.get("time_cut") and "not run" in said["why"]


@pytest.mark.asyncio
async def test_a_calls_time_counts_from_when_it_is_asked_the_clients_start_included(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The limit covers everything the call waits for: a client (or the proxy behind it) slow to start uses the same
    time as the answer, and one that never starts is stopped at the limit and recorded as cut."""
    import asyncio
    import time

    from core.provider import CallOutOfTime

    eng, _client = _timed_engine(tmp_path, monkeypatch, [(0.7, "a late answer")], budget_s=None)
    real = eng._client_for
    stall = {"s": 0.7}

    async def slow_start(node: str | None) -> Any:
        await asyncio.sleep(stall["s"])
        return await real(node)

    eng._client_for = slow_start
    with pytest.raises(CallOutOfTime):  # 0.7 s to start and 0.7 s to answer: past the 1 s it was given
        await eng._chat("a request", node="implement", deadline_s=1.0)
    assert _call_outcomes(eng)[-1] == "cut_for_time"
    stall["s"] = 30.0  # a start that never ends, under a limit set for the task
    began = time.monotonic()
    with pytest.raises(CallOutOfTime):
        with eng._calls_end_by(1.0):
            await eng._chat("another request", node="implement")
    assert time.monotonic() - began < 10.0 and _call_outcomes(eng)[-1] == "cut_for_time"
    assert len(_call_outcomes(eng)) == 2, "each stopped call has its own line in the record of calls"


@pytest.mark.asyncio
async def test_a_call_made_inside_a_time_limit_set_for_the_task_is_stopped_there_and_recorded(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Code that makes its own model call (a function's repair) is held to the limit its caller set for the task."""
    import time

    from core.provider import CallOutOfTime

    eng, _client = _timed_engine(tmp_path, monkeypatch, [(30.0, "never used"), (0.0, "an answer")], budget_s=None)
    began = time.monotonic()
    with pytest.raises(CallOutOfTime):
        with eng._calls_end_by(1.0):
            await eng._chat("repair this function", node="implement")
    assert time.monotonic() - began < 15.0 and _call_outcomes(eng)[-1] == "cut_for_time"
    assert await eng._chat("and now", node="implement") == "an answer", "outside the block nothing is cut"


def test_a_revision_that_wrote_a_limit_as_a_value_is_read_with_the_commissions_direction_again(tmp_path: Path) -> None:
    """A revision of the plan rewrote the check of a commission's floor as a value to equal (measure the quantity,
    expected the floor, no wrap), and a correct result above the floor was judged failed. Every read of the plan
    (core/plan.py ``load_design``) writes the commission's part again: a result above the floor passes, one below it
    fails (the known positive), and the label FI wrote for the source is kept."""
    from core import oracle_check, plan

    path = _commission(tmp_path / "c", 0.25, 0.01)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["known_values"][0]["bound"] = "at_least"
    root = tmp_path / "quest"
    (root / "inputs").mkdir(parents=True)
    commission.staged_path(root).write_text(json.dumps(data), encoding="utf-8")
    revised = {"hypothesis": "The tank drains faster with a wider outlet.", "method": "Integrate the level equation.",
               "expected_outcome": "the drain time falls", "protocol": {"oracles": [{"name": "drain constant", "kind": "published_value", "check": "the floor",
                                         "case": {"outlet": "open"}, "measure": "k", "expected": 0.25, "tolerance": 0.01,
                                         "reference": "[1], where it states: \"the floor\""}]}}
    (root / "plan.md").write_text(plan.render("A made-up tank", {}, revised), encoding="utf-8")
    design, why = plan.load_design(root)
    assert why is None
    check = design["protocol"]["oracles"][0]
    assert check["measure"] == known_values.wrap("k", 0.25, "at_least") and check["expected"] == 0.0
    assert check["reference"].startswith("[1], where it states")
    expected, limit, _ = oracle_check.limit_of(check)
    for k, ok in ((0.31, True), (0.20, False)):
        value = eval(check["measure"], {"max": max}, {"k": k})  # noqa: S307 -- FI's own form of a number
        assert (abs(value - expected) <= limit) is ok, k
    assert known_values.kept(design, root) == design, "applying it again changes nothing"
    assert known_values.kept(revised, tmp_path / "no_commission") == revised


def test_a_plan_that_wrote_the_shortfall_itself_is_not_wrapped_a_second_time() -> None:
    """The plan's model wrote a floor's check as the shortfall itself (``max(0.25 - k, 0)``,
    ``(abs(0.25 - k) + (0.25 - k)) / 2``) though it is asked for the quantity; FI wrapped it again and a correct result
    could never pass. FI evaluates the measure on both sides of the limit: a shortfall is kept as it is, the quantity
    itself is wrapped (the known positive), and a measure of two names is wrapped as before."""
    for written in ("max(0.25 - k, 0)", "(abs(0.25 - k) + (0.25 - k)) / 2", "max(0, 0.25 - k)"):
        assert known_values.already_beyond(written, 0.25, "at_least"), written
        assert not known_values.already_beyond(written, 0.25, "at_most"), written
    assert known_values.already_beyond("max(k - 0.25, 0)", 0.25, "at_most")
    for quantity in ("k", "2 * k", "k + j", "__import__('os')", "k.real"):
        assert not known_values.already_beyond(quantity, 0.25, "at_least"), quantity
    kv = {"name": "drain constant", "value": 0.25, "tolerance": 0.01, "bound": "at_least", "case": CASE,
          "passage": "p", "source": {"title": TITLE, "file": "tank_note.md"}}
    # 0.2537 is the limit with more digits than the commission rounds it to; 0.29 is another number, not this limit.
    assert known_values.already_beyond("max(0, 0.2537 - k)", 0.25, "at_least", 0.01)
    assert not known_values.already_beyond("max(0, 0.29 - k)", 0.25, "at_least", 0.01)
    fis = known_values.wrap("k", 0.25, "at_least")
    for written, expect in (("max(0.25 - k, 0)", fis), ("max(0, 0.2537 - k)", fis), ("max(0, 1 - k / 0.25)", fis), ("k", fis)):
        design = {"protocol": {"oracles": [{"name": "drain constant", "measure": written, "case": {"outlet": "open"}}]}}
        filled = known_values.fill_checks(design, {"known_values": [kv]}, {})["protocol"]["oracles"][0]
        assert filled["measure"] == expect and filled["expected"] == 0.0
        assert known_values.fill_checks({"protocol": {"oracles": [filled]}}, {"known_values": [kv]}, {})[
            "protocol"]["oracles"][0]["measure"] == expect, "applying it again changes nothing"


# --- a plan's change may not hold a limit against its direction (against_direction) --------------------------------
# The commission states a made-up drain rate as "at least 0.5" (or "at most") at a case of ten cells. A rewrite of the
# plan's checks that adds a cap, a point or a band on that quantity at that case would fail an honest value the
# commission does not rule out; FI does not take it. The link from a check to the commission value is FI's own (the
# commission-named check's case and quantity as FI fills it), never a number or a name that looks alike.

TEN = {"n_cells": 10}


def _limit(name: str = "drain rate floor", value: float = 0.5, bound: str = "at_least", tolerance: float = 0.005) -> dict[str, Any]:
    return {"name": name, "value": value, "tolerance": tolerance, "bound": bound, "case": "ten cells",
            "passage": f"the drain rate is {bound.replace('_', ' ')} {value}", "source": {"title": TITLE, "file": "tank_note.md"}}


def _named(name: str, case: Any = None, measure: str = "drain_rate") -> dict[str, Any]:
    """The plan's check named for a commission value: only its case and measure are the plan's."""
    return {"name": name, "check": "the drain rate", "case": dict(case if case is not None else TEN), "measure": measure}


def _own(name: str, measure: str, expected: float, tolerance: float, case: Any = None) -> dict[str, Any]:
    return {"name": name, "kind": "special_case", "check": "the drain rate", "case": dict(case if case is not None else TEN),
            "measure": measure, "expected": expected, "tolerance": tolerance, "reference": "derivation: a made-up bound"}


def _refused(before: list[Any], after: list[Any], values: list[dict[str, Any]], record: Any = None) -> dict[str, Any]:
    data = {"known_values": values}
    loaded = [known_values.fill_checks({"protocol": {"oracles": checks}}, data, {}, record) for checks in (before, after)]
    return known_values.against_direction(loaded[0], loaded[1], data, record)


CAP = _own("rate not overestimated", "max(0, drain_rate - 0.51)", 0, 1e-6)


@pytest.mark.parametrize("added", [
    CAP,  # a cap 2% above the value
    _own("rate equals the quoted figure", "drain_rate", 0.5, 1e-3),  # a point at the value
    _own("rate in its band", "abs(drain_rate - 0.5)", 0, 0.02),  # a two-sided band
    _own("rate ratio", "drain_rate / 0.5 - 1.02", 0, 0.01),  # a ratio form
])
def test_a_new_cap_point_or_band_on_an_at_least_value_at_its_case_is_not_taken(added: dict[str, Any]) -> None:
    floor = _named("drain rate floor")
    out = _refused([floor], [floor, added], [_limit()])
    assert list(out) == [known_values._fold(added["name"])], out
    entry = out[known_values._fold(added["name"])]
    assert entry["known_value"] == "drain rate floor" and entry["quantity"] == "drain_rate" and entry["bound"] == "at_least"
    assert entry["probe"] > 0.5 and entry["earlier"] is None


def test_the_mirror_a_new_floor_just_under_an_at_most_value_is_not_taken() -> None:
    ceiling = _named("drain rate ceiling")
    floor = _own("rate not underestimated", "max(0, 0.49 - drain_rate)", 0, 1e-6)
    out = _refused([ceiling], [ceiling, floor], [_limit("drain rate ceiling", bound="at_most")])
    assert list(out) == ["rate not underestimated"] and out["rate not underestimated"]["probe"] < 0.5


def test_a_cap_at_the_case_the_rewrite_moved_the_commission_check_to_is_not_taken() -> None:
    moved = {"n_cells": 20}
    before, after = [_named("drain rate floor")], [_named("drain rate floor", moved), _own("cap", "max(0, drain_rate - 0.51)", 0, 1e-6, moved)]
    assert list(_refused(before, after, [_limit()])) == ["cap"]
    # without the move the same cap at another case holds nothing the commission states there
    assert _refused(before, [before[0], after[1]], [_limit()]) == {}


@pytest.mark.parametrize("added", [
    _own("tighter floor", "max(0, 0.505 - drain_rate)", 0, 1e-6),  # on the commission's side: never against it
    _own("rate gap", "max(0, drain_rate - other_rate)", 0, 1e-6),  # a measure of two names
    _own("far cap", "max(0, drain_rate - 0.65)", 0, 1e-6),  # 1.3 times the value: beyond the probes
    _own("farther cap", "max(0, drain_rate - 0.8)", 0, 1e-6),  # 1.6 times the value
    _own("no numbers", "max(0, drain_rate - 0.51)", None, None),  # nothing to judge by
])
def test_a_check_on_the_commissions_side_beyond_the_probes_or_not_on_the_quantity_alone_is_taken(added: dict[str, Any]) -> None:
    floor = _named("drain rate floor")
    if added["expected"] is None:
        added = {k: v for k, v in added.items() if k not in ("expected", "tolerance")}
    assert _refused([floor], [floor, added], [_limit()]) == {}


def test_without_a_link_from_fis_own_records_the_rule_is_silent() -> None:
    # a bare commission entry (no case or measure), an equal-type value, and no commission value at all
    assert _refused(["drain rate floor"], ["drain rate floor", CAP], [_limit()]) == {}
    floor = _named("drain rate floor")
    equal = {k: v for k, v in _limit().items() if k != "bound"}
    assert _refused([floor], [floor, CAP], [equal]) == {}
    assert _refused([floor], [floor, CAP], []) == {}
    # the known positive on the same plan
    assert list(_refused([floor], [floor, CAP], [_limit()])) == ["rate not overestimated"]


def test_a_check_that_holds_the_commissions_own_range_is_taken() -> None:
    """Every commission value on the same quantity and case decides what an honest value is: a ceiling or a band the
    commission states itself is never refused through the floor."""
    floor, ceiling = _named("drain rate floor"), _named("drain rate ceiling")
    wide = [_limit(), _limit("drain rate ceiling", 0.7, "at_most")]
    for added in (_own("under the ceiling", "max(0, drain_rate - 0.7)", 0, 1e-9),
                  _own("inside the range", "abs(drain_rate - 0.6)", 0, 0.1)):
        assert _refused([floor, ceiling], [floor, ceiling, added], wide) == {}, added["name"]
        assert _refused([floor, ceiling], [floor, ceiling, {**added, "measure": "max(0, 0.5 - drain_rate)"}], wide) == {}
    narrow = [_limit(), _limit("drain rate ceiling", 0.52, "at_most")]
    restated = _own("under the ceiling", "max(0, drain_rate - 0.52)", 0, 1e-9)
    assert _refused([floor, ceiling], [floor, ceiling, restated], narrow) == {}
    # the known positive: the same cap with no stated ceiling fails an honest 0.525
    assert list(_refused([floor], [floor, restated], [_limit()])) == ["under the ceiling"]


def test_a_changed_check_is_refused_only_when_it_is_more_against_the_direction_than_before() -> None:
    floor = _named("drain rate floor")
    point = _own("rate equals the quoted figure", "drain_rate", 0.5002, 1e-4)
    band = {**point, "measure": "abs(drain_rate - 0.5)", "expected": 0, "tolerance": 0.03}
    wide = {**band, "tolerance": 0.2}
    assert _refused([floor, point], [floor, band], [_limit()]) == {}, "a wrong point loosened into a band is taken"
    assert _refused([floor, point], [floor, wide], [_limit()]) == {}
    tighter = {**band, "tolerance": 0.003}
    out = _refused([floor, band], [floor, tighter], [_limit()])
    assert list(out) == ["rate equals the quoted figure"] and out["rate equals the quoted figure"]["earlier"] is not None
    right = _own("rate above the floor", "max(0, 0.5 - drain_rate)", 0, 1e-6)
    assert list(_refused([floor, right], [floor, {**right, "measure": "max(0, drain_rate - 0.51)"}], [_limit()])) == [
        "rate above the floor"], "a correct floor turned into a cap"


def _construction_record(value: float) -> dict[str, Any]:
    """FI's own computation of the floor's source construction gave ``value``."""
    program = {"verdict": "match", "case_used": {"cells": 10},
               "routes": [{"route": "formula", "value": value, "error": 0.0}, {"route": "definition", "value": value, "error": 0.0}]}
    return {"values": [{"name": "drain rate floor", "value": 0.5, "tolerance": 0.005, "bound": "at_least",
                        "verdict": "match", "programs": [program]}]}


def test_a_point_fis_own_construction_value_passes_is_taken_and_one_it_fails_is_not() -> None:
    floor = _named("drain rate floor")
    record = _construction_record(0.53)
    assert known_values.construction_value(record["values"][0])["value"] == 0.53
    at_own = _own("rate equals the construction", "drain_rate", 0.53, 1e-3)
    assert _refused([floor], [floor, at_own], [_limit()], record) == {}
    at_floor = _own("rate equals the quoted figure", "drain_rate", 0.5, 1e-3)
    assert list(_refused([floor], [floor, at_floor], [_limit()], record)) == ["rate equals the quoted figure"]


def test_a_cap_at_a_natural_maximum_close_above_the_value_is_refused_a_known_cost() -> None:
    """A fraction stated as at least 0.95 and capped at 1 (its natural maximum, 5% above) is refused: the probes reach
    1.045. No ladder top separates this honest cap from a wrong one 2% to 10% above; it is a known false refusal."""
    share = _named("kept share floor", measure="kept_share")
    cap = _own("share at most one", "max(0, kept_share - 1)", 0, 1e-9)
    assert list(_refused([share], [share, cap], [_limit("kept share floor", 0.95)])) == ["share at most one"]


# --- the commission-named checks come through a rewrite of the checks by name (keep_by_name) ---------------------------


def test_a_commission_named_check_the_rewrite_dropped_comes_back_whole() -> None:
    data = {"known_values": [_limit()]}
    floor, other = _named("drain rate floor"), _own("rate gap", "max(0, drain_rate - other_rate)", 0, 1e-6)
    out, back = known_values.keep_by_name([floor, other], [other], data)
    assert out == [other, floor] and back == ["drain rate floor"]


def test_the_rewrite_may_change_a_commission_checks_case_and_measure_alone() -> None:
    data = {"known_values": [_limit(), {k: v for k, v in _limit("drain rate at rest", 0.1).items() if k != "bound"}]}
    floor, rest = _named("drain rate floor"), _named("drain rate at rest", measure="rest_rate")
    moved = {**floor, "case": {"n_cells": 20}, "measure": "max(0.5 - drain_rate, 0)", "expected": 0.5002,
             "tolerance": 2e-5, "check": "a point now", "bound": "at_most"}
    point = {**floor, "measure": "abs(drain_rate - 0.5002)"}
    rest_now = {**rest, "measure": "rest_rate * 2", "expected": 9}
    out, back = known_values.keep_by_name([floor, rest], [moved, rest_now], data)
    assert back == []
    assert out[0] == {**floor, "case": {"n_cells": 20}, "measure": "max(0.5 - drain_rate, 0)"}, "a shortfall form is its quantity"
    assert out[1] == {**rest, "measure": "rest_rate * 2"}, "a value to equal takes any measure"
    out, _back = known_values.keep_by_name([floor], [point], data)
    assert out == [floor], "a limit's measure that holds a number of its own keeps the earlier measure"
    assert known_values.keep_by_name([floor], [floor], {"known_values": []}) == ([floor], [])


def test_a_zero_or_negative_limit_and_a_relative_tolerance_are_probed_the_same_way() -> None:
    # a floor at 0: the probes step by ten of the commission's tolerances (0.001 -> up to 0.002 past the floor)
    zero = _named("drain rate floor")
    assert list(_refused([zero], [zero, _own("cap", "max(0, drain_rate - 0.0003)", 0, 1e-9)],
                         [_limit(value=0.0, tolerance=0.001)])) == ["cap"]
    assert _refused([zero], [zero, _own("far cap", "max(0, drain_rate - 0.01)", 0, 1e-9)],
                    [_limit(value=0.0, tolerance=0.001)]) == {}
    # a negative floor: an honest value lies above it, toward zero
    negative = [_limit(value=-0.5)]
    assert list(_refused([zero], [zero, _own("cap", "max(0, drain_rate + 0.49)", 0, 1e-9)], negative)) == ["cap"]
    assert _refused([zero], [zero, _own("floor", "max(0, -0.51 - drain_rate)", 0, 1e-9)], negative) == {}
    # a relative tolerance is read as FI reads it: 0.4% of 0.5 fails 0.505; 20% of 0.55 holds every probe
    assert list(_refused([zero], [zero, {**_own("point", "drain_rate", 0.5, 0.002), "tolerance_mode": "relative"}],
                         [_limit()])) == ["point"]
    assert _refused([zero], [zero, {**_own("band", "drain_rate", 0.55, 0.2), "tolerance_mode": "relative"}],
                    [_limit()]) == {}


def test_a_cap_given_only_by_its_formula_or_whose_formula_disagrees_is_judged_by_the_formulas_number() -> None:
    """FI writes the number a check's own ``expected_formula`` gives over a typed one that disagrees, before anything runs,
    and puts it back over one a rewrite moved off it; the rule judges what FI will judge, not only the typed number."""
    floor = _named("drain rate floor")
    by_formula = {k: v for k, v in _own("cap by formula", "max(0, drain_rate - 0.51)", 0, 1e-6).items() if k != "expected"}
    by_formula["expected_formula"] = "0"
    assert list(_refused([floor], [floor, by_formula], [_limit()])) == ["cap by formula"]
    # a band every honest value passes, whose own formula gives a point that fails 0.55 (the earlier version is wide)
    wide = {**_own("rate near usual", "drain_rate", 0.5, 0.2), "expected_formula": "0.5"}
    moved = {**wide, "expected": 0.5525, "tolerance": 0.0476}
    assert list(_refused([floor, wide], [floor, moved], [_limit()])) == ["rate near usual"]
    # the known negative: the same band with a formula that agrees with it is taken
    assert _refused([floor, wide], [floor, {**moved, "expected_formula": "0.5525"}], [_limit()]) == {}


def test_a_cap_on_the_quantity_the_rewrite_renamed_the_commission_check_to_is_not_taken() -> None:
    """The rewrite measures the commission check by another name at the same case and caps that name: the link of the
    renamed quantity counts as well as the earlier one (one link per known value, case and quantity)."""
    before = [_named("drain rate floor")]
    after = [_named("drain rate floor", measure="outflow_rate"), _own("outflow cap", "max(0, outflow_rate - 0.51)", 0, 1e-6)]
    out = _refused(before, after, [_limit()])
    assert list(out) == ["outflow cap"] and out["outflow cap"]["quantity"] == "outflow_rate"
    # the known negative: a floor on the renamed quantity is on the commission's side
    assert _refused(before, [after[0], _own("outflow floor", "max(0, 0.5 - outflow_rate)", 0, 1e-6)], [_limit()]) == {}


def test_a_case_typed_with_a_float_is_the_same_case() -> None:
    """``{n_cells: 10.0}`` names the same setting as the commission check's ``{n_cells: 10}`` (as FI's judging reads a
    case); a flag typed ``True`` is not the number 1."""
    floor = _named("drain rate floor")
    cap = _own("cap", "max(0, drain_rate - 0.51)", 0, 1e-6, case={"n_cells": 10.0})
    assert list(_refused([floor], [floor, cap], [_limit()])) == ["cap"]
    flagged = _named("drain rate floor", case={"n_cells": 10, "closed": 1})
    other = _own("cap", "max(0, drain_rate - 0.51)", 0, 1e-6, case={"n_cells": 10, "closed": True})
    assert _refused([flagged], [flagged, other], [_limit()]) == {}


@pytest.mark.parametrize("measure", ["drain_rate", "mean(drain_rate)"])
def test_a_cap_over_the_trials_is_probed_with_every_trial_at_the_honest_value(measure: str) -> None:
    """FI judges ``mean()`` over the trials of a run; an honest value in every trial makes the mean that value. A cap
    taken over the trials is refused like a cap on one run, and a commission check that itself measures ``mean(q)``
    links its quantity ``q``."""
    floor = _named("drain rate floor", measure=measure)
    for cap in (_own("mean cap", "max(0, mean(drain_rate) - 0.51)", 0, 1e-6), CAP):
        assert list(_refused([floor], [floor, cap], [_limit()])) == [known_values._fold(cap["name"])], (measure, cap)
    # the known negative: a floor over the trials is on the commission's side
    assert _refused([floor], [floor, _own("mean floor", "max(0, 0.5 - mean(drain_rate))", 0, 1e-6)], [_limit()]) == {}


def test_a_commission_check_of_a_value_to_equal_that_fails_at_that_value_is_not_kept_by_its_name() -> None:
    """A value to equal (no bound) whose check the plan wrote as a shortfall, ``max(0, 0.5 - mean(drain_rate))``, gives 0
    at the value while FI holds it to 0.5: it fails every value, an honest one too. A rewrite that drops it or names it
    bare is taken as it came (FI then writes the commission's check bare); a check FI can pass at its value comes back."""
    equal = {k: v for k, v in _limit("drain rate value").items() if k != "bound"}
    data = {"known_values": [equal]}
    broken = _named("drain rate value", measure="max(0, 0.5 - mean(drain_rate))")
    assert known_values.keep_by_name([broken], [], data) == ([], [])
    assert known_values.keep_by_name([broken], ["drain rate value"], data) == (["drain rate value"], [])
    # the known positives: a measure of the quantity itself, and a one-sided measure of a value 0 it passes at 0
    plain = _named("drain rate value", measure="mean(drain_rate)")
    assert known_values.keep_by_name([plain], [], data) == ([plain], ["drain rate value"])
    zero = {**equal, "value": 0.0, "tolerance": 0.001}
    leak = _named("drain rate value", measure="max(0, drain_rate)")
    assert known_values.keep_by_name([leak], [], {"known_values": [zero]}) == ([leak], ["drain rate value"])


def test_a_formula_that_names_a_fixed_setting_of_the_plan_is_read_with_that_setting() -> None:
    """FI computes an ``expected_formula`` with the plan's fixed settings (its constants, a grid value given once) for a
    name the check's case does not set; the rule reads the formula the same way."""
    data = {"known_values": [_limit()]}

    def design(checks: list[Any]) -> dict[str, Any]:
        return known_values.fill_checks({"protocol": {"oracles": checks, "constants": {"usual_rate": 0.5}}}, data, {})

    floor = _named("drain rate floor")
    wide = {**_own("rate near usual", "drain_rate", 0.5, 0.2), "expected_formula": "usual_rate"}
    moved = {**wide, "expected": 0.5525, "tolerance": 0.0476}
    assert list(known_values.against_direction(design([floor, wide]), design([floor, moved]), data)) == ["rate near usual"]
    agrees = {**moved, "expected_formula": "usual_rate + 0.0525"}
    assert known_values.against_direction(design([floor, wide]), design([floor, agrees]), data) == {}


@pytest.mark.parametrize("measure", ["max(0, drain_rate - 0.51)", "abs(drain_rate - 0.5)", "max(0, 0.51 - drain_rate)"])
def test_a_commission_check_the_change_measures_against_its_direction_is_not_taken(measure: str) -> None:
    """A change may give the commission-named check itself a measure that FI's fill then holds to the limit against its
    direction (a cap just above the floor, a band around it, a floor of its own above it): an honest value fails it, so it
    is refused like any other check, and its earlier version is what stays."""
    floor = _named("drain rate floor")
    out = _refused([floor], [{**floor, "measure": measure}], [_limit()])
    assert list(out) == ["drain rate floor"], out
    assert out["drain rate floor"]["earlier"] is not None and out["drain rate floor"]["probe"] > 0.5


@pytest.mark.parametrize("change", [{"case": {"n_cells": 20}}, {"measure": "outflow_rate"}, {"measure": "mean(drain_rate)"},
                                    {"measure": "max(0, 0.5 - drain_rate)"}, {"case": {"n_cells": 20}, "measure": "outflow_rate"}])
def test_a_commission_check_moved_or_measured_by_its_quantity_alone_is_taken(change: dict[str, Any]) -> None:
    floor = _named("drain rate floor")
    assert _refused([floor], [{**floor, **change}], [_limit()]) == {}
    ceiling = _named("drain rate ceiling")
    assert _refused([ceiling], [{**ceiling, **change}], [_limit("drain rate ceiling", bound="at_most")]) == {}


def test_a_commission_check_is_judged_only_by_its_own_value() -> None:
    """A value to equal on the same quantity at the same case is a point the commission states itself: its check is never
    refused through the floor's link. The floor's own check moved to another case is taken with FI's record too."""
    floor, usual = _named("drain rate floor"), _named("drain rate usual", measure="mean(drain_rate)")
    equal = {k: v for k, v in _limit("drain rate usual", 0.52).items() if k != "bound"}
    assert _refused([floor, usual], [floor, {**usual, "measure": "drain_rate"}], [_limit(), equal]) == {}
    # the known positive on the same plan: the floor's own check turned into a cap
    assert list(_refused([floor, usual], [{**floor, "measure": "max(0, drain_rate - 0.51)"}, usual], [_limit(), equal])) == [
        "drain rate floor"]
    record = _construction_record(0.53)
    moved = _named("drain rate floor", {"n_cells": 20})
    assert _refused([floor], [moved], [_limit()], record) == {}
