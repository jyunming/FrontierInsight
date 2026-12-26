"""The code writer sees the topic: every request that writes or repairs code is shown the topic text (minus a result it
states) and the formulas it states, alongside the plan's equations, and none of a check's expected values. Fake models only,
a neutral topic (a cup of coffee cooling under different lids)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core import topic_requirements as tr
from tests.test_topic_requirements import EXTRACTION, TOPIC


def test_the_topic_a_code_request_sees_has_no_result_in_it_and_keeps_the_formulas() -> None:
    shown = tr.code_block(TOPIC, EXTRACTION)
    assert "dT/dt = -k*(T - Tr)" in shown and "three lid materials" in shown
    assert "0.05" not in shown, "the topic's stated result is not shown to a request that writes code"
    assert "expected value" not in shown
    assert "Formulas the topic states" in shown and "Newton's law of cooling" in shown
    assert tr.code_block("", None) == "(the topic is not available)"
    # Without the reader's list, a sentence that says what a result should be is still left out.
    plain = tr.topic_for_code("Fit the curve. The reference value is 3.7. The result should equal 12.")
    assert plain == "Fit the curve."


def test_the_function_steps_prompts_carry_the_topic(tmp_path: Path) -> None:
    import string

    from core.engine import Engine  # noqa: F401

    agents = Path(__file__).resolve().parent.parent / "agents"
    for name, kwargs in {
        "implement_function": dict(model_block="m", equation_block="E1: y", function_block="def f(a):", related_block="(none)",
                                  constants_block="(none)", package="p", literature_block="(none)", example_block="(none)"),
        "implement_function_repair": dict(equation_block="E1: y", function_block="def f(a): pass", problem="p",
                                          related_block="(none)", package="p", literature_block="(none)", example_block="(none)"),
        "implement_module_repair": dict(passing_block="(none)", failing_block="f", module="x = 1", package="p"),
        "execute_reflect": None, "implement": None, "implement_outline": None, "implement_body": None, "improve": None,
    }.items():
        template = string.Template((agents / f"{name}.md").read_text(encoding="utf-8"))
        assert "$topic_block" in template.template, f"{name}.md does not show the topic"
        if kwargs is not None:
            assert "MARKER-TOPIC" in template.substitute(topic_block="MARKER-TOPIC", **kwargs)


@pytest.mark.asyncio
async def test_a_whole_fake_quests_code_prompts_all_show_the_topic_and_none_a_check_s_expected_value(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine import Engine
    from tests.test_engine_smoke import _FAKE_EXPERIMENT_CODE, _FAKE_RESPONSES, _classify, _fake_response_for
    from tests.test_run_manifest import _cfg

    secret_check, secret_example = "0.31416", "2.71828"
    protocol = {
        "grid": {"room_temperature_C": [10, 20, 30], "lid_material": ["paper", "foam", "steel"]}, "runs_per_setting": 1,
        "oracles": [{"name": "cooling_limit", "kind": "special_case", "check": "the cup ends at the room temperature",
                     "expected": float(secret_check), "tolerance": 0.01, "reference": "derivation: the long-time limit"}],
        "model": {"summary": "a cup cooling", "equations": [
            {"id": "E1", "formula": "T(t) = Tr + (T0 - Tr)*exp(-k*t)", "role": "generates",
             "source": "derivation: the solution of the cooling law",
             "example": {"inputs": {"Tr": 20, "T0": 90, "k": 0.05, "t": 10},
                         "expected_formula": f"{secret_example} + 0*exp(0)"}}]},
    }
    grid = "GRID = {'room_temperature_C': [10, 20, 30], 'lid_material': ['paper', 'foam', 'steel']}\n"
    crash_first = grid + "raise RuntimeError('the first draft is wrong')\n" + _FAKE_EXPERIMENT_CODE
    seen: list[tuple[str, str]] = []

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        prompt = prompt[0]["text"] if isinstance(prompt, list) else prompt  # a request with pictures: its text comes first
        kind = _classify(prompt)
        seen.append((kind, prompt))
        if prompt.lstrip().startswith("# What a Research Topic Asks For"):
            return json.dumps(EXTRACTION)
        if kind == "Experiment Design":
            body = json.loads(_FAKE_RESPONSES["design"])
            body["protocol"] = protocol
            return json.dumps(body)
        if kind == "Implementation":
            return json.dumps({"code": crash_first, "deps": ["matplotlib"]})
        if kind == "ExecuteReflect":
            return json.dumps({"code": grid + _FAKE_EXPERIMENT_CODE, "deps": ["matplotlib"], "patch_summary": "fixed"})
        return _fake_response_for(prompt)

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    cfg = _cfg(tmp_path, split=False)
    cfg.topic = TOPIC
    engine = Engine(cfg)
    artifacts = await engine.run()
    assert artifacts.paper_md is not None and artifacts.paper_md.exists(), "the fake quest should reach its paper"
    code_prompts = [(k, p) for k, p in seen if k in ("Implementation", "ExecuteReflect")
                    or p.lstrip().startswith(("You are the **Function Body**", "You are repairing", "# Code That Does Not Do"))]
    kinds = {k for k, _p in code_prompts}
    assert "Implementation" in kinds and "ExecuteReflect" in kinds, f"the quest should have written and repaired code: {kinds}"
    for kind, prompt in code_prompts:
        assert "three lid materials" in prompt, f"a {kind} request did not show the topic"
        assert "dT/dt = -k*(T - Tr)" in prompt, f"a {kind} request did not show the topic's formula"
        assert secret_check not in prompt and secret_example not in prompt, f"a {kind} request showed a check's expected value"
        assert "0.05 per minute" not in prompt, f"a {kind} request showed the topic's stated result"


def test_every_place_that_renders_a_code_prompt_passes_the_topic() -> None:
    """A request that writes or repairs code is rendered in several modules (the engine, the run checks, the static
    checks); a new one that leaves the topic out would fail at run time with a KeyError, so each is held to it here."""
    import re

    core = Path(__file__).resolve().parent.parent / "core"
    names = "execute_reflect|implement|implement_outline|improve"
    missing = []
    for path in core.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r'_prompts\["(?:%s)"\]\.substitute\(' % names, text):
            depth, i = 1, m.end()
            while depth and i < len(text):
                depth += (text[i] == "(") - (text[i] == ")")
                i += 1
            if "topic_block" not in text[m.end():i]:
                missing.append(f"{path.name}:{text.count(chr(10), 0, m.start()) + 1}")
    assert not missing, f"these requests to write or repair code do not pass the topic: {missing}"


def test_a_number_of_the_topic_that_a_check_holds_is_taken_out_even_when_the_topic_did_not_mark_it(tmp_path: Path) -> None:
    from core.config import Config, KnowledgeConfig, OutputConfig
    from core.engine import Engine

    topic = ("At 10 mM the response is 42%. The rate follows y = 0.61*x + c with c a fitted offset. "
             "Vary the dose from 2 to 8 units.")
    cfg = Config(topic=topic, title="dose", knowledge=KnowledgeConfig(enabled=False),
                 output=OutputConfig(output_dir=tmp_path / "out"))
    eng = Engine(cfg)
    (eng.fi_dir).mkdir(parents=True, exist_ok=True)
    (eng.fi_dir / "topic_requirements.json").write_text(json.dumps(
        {"factors": [], "quantities": [], "formulas": [{"name": "rate", "text": "y = 0.61*x + c", "main": False}],
         "comparisons": [], "constraints": [], "stated_results": []}), encoding="utf-8")
    from core import plan

    design = {"hypothesis": "h", "study_type": "measure", "variables": {"independent": ["x"], "dependent": ["y"], "controls": []},
              "method": "m", "expected_outcome": "e", "figures_planned": [], "dependencies": [],
              "protocol": {"oracles": [{"name": "response_at_10", "kind": "published_value", "check": "the response", "expected": 0.42,
                                        "tolerance": 0.005, "reference": "derivation: stated"}]}}
    plan.plan_path(eng.quest_root).write_text(plan.render(topic, {"in_short": "s", "literature": [], "gap": "g"},
                                                         plan.normalize_design(design)[0]), encoding="utf-8")
    shown = eng._topic_block()
    assert "42" not in shown and "[a value from the plan's checks]" in shown
    assert "0.61*x" in shown and "from 2 to 8 units" in shown, "a formula constant and a setting that no check holds stay"


def test_the_size_cap_is_for_the_whole_block_formulas_included() -> None:
    req = {"formulas": [{"name": f"f{i}", "text": "y = " + "x + " * 60} for i in range(10)]}
    shown = tr.code_block("a long topic. " * 2000, req, limit=3000)
    assert len(shown) <= 3000
    assert "Formulas the topic states" in shown and "f0" in shown, "the formulas are kept first"
    assert "the rest of the topic is not shown" in shown


def test_code_of_a_commissioned_study_is_written_from_its_scope_and_not_from_its_question_alone(tmp_path: Path) -> None:
    from core import plan
    from tests.test_commission import _commission, _engine

    scope = ("three outlet diameters (12, 18 and 25 mm), one fill level of 40 cm; the lid is a ring of inner radius 0.88 m. "
             "The drain time at the smallest outlet, 71.8 s in our own estimate, is a check.")
    eng = _engine(tmp_path, _commission(tmp_path / "in", scope=scope))
    eng.fi_dir.mkdir(parents=True, exist_ok=True)
    design = {"hypothesis": "h", "study_type": "measure", "variables": {"independent": ["outlet"], "dependent": ["t"], "controls": []},
              "method": "m", "expected_outcome": "e", "figures_planned": [], "dependencies": [],
              "protocol": {"grid": {"outlet_mm": [12, 18, 25]},
                           "oracles": [{"name": "smallest outlet", "kind": "special_case", "check": "the drain time", "expected": 71.8,
                                        "tolerance": 0.1, "reference": "derivation: stated"}],
                           "model": {"summary": "a draining tank", "equations": [
                               {"id": "E1", "formula": "t = k*h", "role": "generates",
                                "example": {"inputs": {"h": 40, "k": 2.35}, "expected": 94.0}}]}}}
    plan.plan_path(eng.quest_root).parent.mkdir(parents=True, exist_ok=True)
    plan.plan_path(eng.quest_root).write_text(plan.render(eng.config.topic, {"in_short": "s", "literature": [], "gap": "g"},
                                                         plan.normalize_design(design)[0]), encoding="utf-8")
    shown = eng._topic_block()
    assert "How fast does a tank drain" in shown
    assert "inner radius 0.88 m" in shown and "12, 18 and 25 mm" in shown, "a value the plan left out reaches the code"
    assert "fill level of 40 cm" in shown, "a number a worked example is computed at is a setting, not an answer"
    assert "the reference tank, half full, outlet open" in shown, "the setting a known value holds at"
    assert "71.8" not in shown and "0.25" not in shown, "an answer of a check is not shown"


def test_the_reader_of_a_commissioned_study_s_code_is_given_the_scope(tmp_path: Path) -> None:
    from tests.test_commission import _commission, _engine

    eng = _engine(tmp_path, _commission(tmp_path / "in", scope="a ring of inner radius 0.88 m"))
    assert "inner radius 0.88 m" in eng._study_text() and "0.25" not in eng._study_text()
    text = (Path(__file__).resolve().parent.parent / "agents" / "code_review.md").read_text(encoding="utf-8")
    assert "also where the plan leaves it out" in text and "context only" not in text


def test_the_code_is_told_what_the_study_must_show_without_the_values_it_is_checked_against(tmp_path: Path) -> None:
    from tests.test_commission import _commission, _engine

    eng = _engine(tmp_path, _commission(tmp_path / "in", scope="outlets of 12, 18 and 25 mm; the lid costs 0.25 of the head", success=[
        {"condition": "each outlet's drain time beside its cost in every part", "verify": "one trade-off table over the 3 outlets"},
        {"condition": "the drain constant is 0.25", "verify": "0.25 at 12 mm, 71.8 s at 18 mm, 40.1 s and 33.2 s at 25 mm"},
        {"condition": "the drain time falls from 71.8 s", "verify": "at 12 mm"}]))
    shown = eng._study_text()
    assert "one trade-off table over the 3 outlets" in shown, "a table only a success item asks for reaches the code"
    asked = shown.split("What the study must show in the end")[1]
    assert "the drain constant is (number left out)" in asked, "a known value is left out also where the scope has that number"
    assert "falls from (number left out) s; shown as: at 12 mm" in asked, "a setting of the scope stays"
    assert "0.25" not in asked and "71.8" not in asked and "33.2" not in asked


def test_a_known_value_is_left_out_however_a_success_item_writes_it() -> None:
    from core import commission

    def shown(value, said):
        return commission.shown_at_the_end({"question": "q", "scope": "one vessel, 5 runs", "success": [{"condition": said}],
                                            "known_values": [{"name": "k", "case": "c", "value": value}]})[0]

    assert "5" not in shown(5, "the steady count is 5")
    assert "3.14" not in shown(3.14, "the gap is 3.14mm")
    assert ".5" not in shown(0.5, "the fraction is .5") and "50" not in shown(0.5, "the fraction is 50%")
    assert shown(3.14, "the 5 runs agree") == "the 5 runs agree"


def test_a_commission_s_scope_is_shown_when_nothing_of_the_question_may_be() -> None:
    shown = tr.code_block("The expected value is 0.3.", None, given="a grid of 64 cells")
    assert shown == "a grid of 64 cells"
