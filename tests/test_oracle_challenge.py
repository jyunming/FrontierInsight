"""The code questions the plan's own working of a known answer, the plan's model answers, a third model judges
(core/oracle_challenge.py), and FI computes every formula itself."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import accepted_checks, oracle_challenge as ch
from core.engine import Engine
from tests.test_oracle_gate import ORACLE, _BENT, _HEAD, _PROTOCOL, _TAIL, _cfg, _fake, _record

# The plan's working gives 1.0 (FI computes it from the plan's formula); the simulation measures 0.5.
_CHECK = {**ORACLE, "expected_formula": "0.6 + 0.4", "case": {"n": 4}}
_MEASURES_HALF = _HEAD + """\
if os.environ.get("FI_ORACLE") == "1":
    print("ORACLE_JSON: " + json.dumps({"checks": [{"name": "final size closed form", "value": 0.5}]}))
    raise SystemExit(0)
""" + _TAIL
# The repair says the plan added a term twice and gives the value as a formula FI can compute.
_QUESTION = [{"name": ORACLE["name"], "expected": 0.5, "tolerance": 0.01, "reason": "the second term is counted twice",
              "disputed_step": "the plan adds the second term twice", "expected_formula": "n / 8"}]


# --- the exchange itself ------------------------------------------------------------------------------------------------


def test_a_question_needs_the_step_and_a_formula_fi_computes_to_the_value_claimed() -> None:
    taken, why = ch.challenge_of(_CHECK, _QUESTION[0])
    assert taken is not None and taken["value"] == 0.5 and not why
    bare = {k: v for k, v in _QUESTION[0].items() if k not in ("disputed_step", "expected_formula")}
    assert ch.challenge_of(_CHECK, bare)[0] is None, "a number alone cannot be told apart from the measurement"
    assert ch.challenge_of(_CHECK, {**_QUESTION[0], "expected_formula": "0.5"})[0] is None, "a number restated"
    off, why = ch.challenge_of(_CHECK, {**_QUESTION[0], "expected_formula": "0.3 + 0.3"})
    assert off is None and "not the 0.5 it claims" in why


def test_the_plan_conceding_with_a_formula_that_gives_the_code_s_value_corrects_the_check() -> None:
    question = ch.challenge_of(_CHECK, _QUESTION[0])[0]
    assert question is not None
    conceded = ch.parse_plan({"answer": "concede", "expected_formula": "1 - 0.5", "why": "counted twice"})
    assert ch.settle(_CHECK, question, conceded, None)["outcome"] == "corrected"
    # A concession whose own formula FI computes to another value settles nothing by itself.
    wrong = ch.parse_plan({"answer": "concede", "expected_formula": "0.2 + 0.2"})
    assert ch.settle(_CHECK, question, wrong, None)["outcome"] == "unsettled"


def test_the_judge_decides_only_with_a_formula_fi_computes() -> None:
    question = ch.challenge_of(_CHECK, _QUESTION[0])[0]
    assert question is not None
    stands = ch.parse_plan({"answer": "stand", "code_fault": "the code halves the result", "why": "1.0 is right"})
    for_code = ch.parse_judge({"side": "code", "expected_formula": "0.25 * 2", "why": "counted twice"})
    assert ch.settle(_CHECK, question, stands, for_code)["outcome"] == "corrected"
    word_only = ch.parse_judge({"side": "code", "why": "the code is right"})
    assert ch.settle(_CHECK, question, stands, word_only)["outcome"] == "unsettled"
    for_plan = ch.parse_judge({"side": "plan", "expected_formula": "0.6 + 0.4", "why": "the code halves it"})
    assert ch.settle(_CHECK, question, stands, for_plan)["outcome"] == "code"
    assert ch.settle(_CHECK, question, ch.parse_plan("not json"), ch.parse_judge(None))["outcome"] == "unsettled"
    # Both may be wrong: the judge's own working gives a third value, so nothing is corrected and the code is not
    # sent back on the plan's word.
    third = ch.parse_judge({"side": "plan", "expected_formula": "0.3 + 0.4", "why": "both are off"})
    settled = ch.settle(_CHECK, question, stands, third)
    assert settled["outcome"] == "unsettled" and "may both be wrong" in settled["text"]


def test_a_disagreement_is_said_as_one_and_never_as_a_failure_of_the_code() -> None:
    entry = {"name": ORACLE["name"], "expected": 1.0, "limit": 0.05, "measured": 0.5, "by": accepted_checks.AUTOMATIC,
             "disagreement": "the simulation and the plan's own working disagree on the check 'x' and neither is "
                             "confirmed: the code: counted twice; the plan: it is right"}
    said = accepted_checks.failing_disclosure({"status": accepted_checks.WENT_ON, "went_on": [entry]})
    assert "disagree, and neither is confirmed" in said and "FAILED" not in said
    assert "not a failure of the code" in said


# --- through the real gate ----------------------------------------------------------------------------------------------


def _keep(prompts: dict[str, list[str]] | None) -> dict[str, list[str]]:
    return prompts if prompts is not None else {}


def _exchange_fake(calls: list[str], *, plan: dict[str, Any], judge: dict[str, Any] | None = None,
                   second_repair: str | None = None, prompts: dict[str, list[str]] | None = None):
    base = _fake(calls, implement=_MEASURES_HALF, protocol={**_PROTOCOL, "oracles": [_CHECK]})

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        if prompt.startswith("# Answer an Objection to Your Known Answer"):
            calls.append("PlanAnswers")
            _keep(prompts).setdefault("plan", []).append(prompt)
            return json.dumps(plan)
        if prompt.startswith("# Judge Between Two Workings of a Known Answer"):
            calls.append("Judge")
            _keep(prompts).setdefault("judge", []).append(prompt)
            return json.dumps(judge or {"side": "undecided"})
        if "FI_ORACLE=1 to check its oracles" in prompt:
            calls.append("OracleRepair")
            _keep(prompts).setdefault("repair", []).append(prompt)
            if calls.count("OracleRepair") == 1:
                return json.dumps({"code": "", "deps": [], "patch_summary": "the check is wrong",
                                   "oracle_change": _QUESTION})
            return json.dumps({"code": second_repair or "", "deps": [], "patch_summary": "fixed the halving"})
        return await base(self, messages, **kw)

    return fake_chat


@pytest.mark.asyncio
async def test_the_plan_that_concedes_corrects_its_check_and_no_second_repair_is_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    prompts: dict[str, list[str]] = {}
    monkeypatch.setattr("core.engine.LLMClient.chat", _exchange_fake(
        calls, plan={"answer": "concede", "expected_formula": "1 - 0.5", "why": "the term was counted twice"},
        prompts=prompts))
    engine = Engine(_cfg(tmp_path, oracle_repair_attempts=2))
    await engine.run()
    record = _record(engine)
    assert record["status"] == "ok", record.get("status")
    assert calls.count("OracleRepair") == 1 and calls.count("PlanAnswers") == 1 and "Judge" not in calls
    assert "0.5" not in prompts["plan"][0].split("# The objection", 1)[0], "the plan is never shown the measurement"
    assert (engine.quest_root / "code" / "experiment.py").read_text(encoding="utf-8") == _MEASURES_HALF


@pytest.mark.asyncio
async def test_the_plan_and_a_judge_that_name_a_fault_in_the_code_send_it_back_to_be_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    prompts: dict[str, list[str]] = {}
    monkeypatch.setattr("core.engine.LLMClient.chat", _exchange_fake(
        calls, plan={"answer": "stand", "code_fault": "the code halves the result", "why": "the plan's 1.0 is right"},
        judge={"side": "plan", "expected_formula": "0.6 + 0.4", "why": "the code halves it"},
        second_repair=_BENT, prompts=prompts))
    engine = Engine(_cfg(tmp_path, oracle_repair_attempts=2))
    await engine.run()
    record = _record(engine)
    assert record["status"] == "ok", record.get("status")
    assert calls.count("OracleRepair") == 2 and calls.count("Judge") == 1
    assert "the code halves the result" in prompts["repair"][1], "the second repair is told why"


@pytest.mark.asyncio
async def test_an_exchange_nobody_settles_goes_on_unconfirmed_and_is_said_as_a_disagreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr("core.engine.LLMClient.chat", _exchange_fake(
        calls, plan={"answer": "stand", "why": "the plan's 1.0 is right"},
        judge={"side": "undecided", "why": "cannot tell"}))
    engine = Engine(_cfg(tmp_path, oracle_repair_attempts=2, oracle_check="warn"))
    await engine.run()
    record = _record(engine)
    assert calls.count("OracleRepair") == 1, "no second repair once the exchange is set aside"
    assert record.get("set_aside", {}).get(ORACLE["name"], "").startswith("the simulation and the plan's own working disagree")
    assert (engine.quest_root / "code" / "experiment.py").read_text(encoding="utf-8") == _MEASURES_HALF


# --- the numerical referee ----------------------------------------------------------------------------------------------


def test_the_numerical_script_must_compute_from_the_definitions_alone() -> None:
    script, why = ch.numeric_script("```python\nimport numpy as np\nprint('NUMERIC_JSON: {\"value\": 1}')\n```")
    assert script and not why
    for bad in ("import simulate", "from code.model import f", "import sys; sys.path.insert(0, 'code')"):
        assert ch.numeric_script(f"```python\n{bad}\n```")[0] == "", bad
    assert ch.numeric_value('noise\nNUMERIC_JSON: {"value": 0.75, "how": "a sum of 10^6 terms"}') == (0.75, "a sum of 10^6 terms", None)
    assert ch.numeric_value("nothing")[0] is None


def test_the_referee_gives_its_own_error_as_a_number_or_none() -> None:
    line = 'NUMERIC_JSON: {"value": 0.75, "how": "h", "error": %s}'
    assert ch.numeric_value(line % "2.5e-3") == (0.75, "h", 0.0025)
    assert ch.numeric_value(line % "0") == (0.75, "h", 0.0)
    for bad in ("-1e-3", "NaN", "Infinity", '"small"', "true", "null", "[1]"):
        assert ch.numeric_value(line % bad) == (0.75, "h", None), bad
    # the error is never read out of the free text
    assert ch.numeric_value('NUMERIC_JSON: {"value": 1, "how": "error = 1e-6"}')[2] is None


def test_the_referee_record_keeps_the_error_and_an_old_one_without_it_still_loads(tmp_path) -> None:
    from core import oracle_triage as tr
    rec = {"referee": {"fp": {"name": "c", "value": 0.75, "error": 0.0025, "how": "h"}, "old": {"name": "c", "value": 0.5, "how": "h"}}}
    tr.write(tmp_path, rec)
    got = tr.read(tmp_path)["referee"]
    assert got["fp"]["error"] == 0.0025 and "error" not in got["old"] and got["old"]["value"] == 0.5


def test_the_number_computed_numerically_decides_and_can_find_both_wrong() -> None:
    question = ch.challenge_of(_CHECK, _QUESTION[0])[0]
    assert question is not None
    judge = ch.parse_judge({"side": "undecided", "expected_formula": "0.5 + 0.25"})
    before = {"outcome": "unsettled", "by": "", "text": "nobody settled it"}
    assert ch.settle_numeric(_CHECK, question, judge, 0.5, "grid", before)["outcome"] == "corrected"
    assert ch.settle_numeric(_CHECK, question, judge, 1.0, "grid", before)["outcome"] == "code"
    both = ch.settle_numeric(_CHECK, question, judge, 0.75, "grid", before)
    assert both["outcome"] == "both" and both["expected"] == 0.75 and "both wrong" in both["text"]
    assert ch.settle_numeric(_CHECK, question, judge, 0.9, "grid", before)["outcome"] == "unsettled"
    assert ch.settle_numeric(_CHECK, question, judge, None, "it failed", before)["outcome"] == "unsettled"


_MEASURES_THREE_QUARTERS = _MEASURES_HALF.replace('"value": 0.5', '"value": 0.75')


@pytest.mark.asyncio
async def test_when_the_plan_and_the_code_are_both_wrong_the_number_computed_numerically_corrects_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    prompts: dict[str, list[str]] = {}
    base = _exchange_fake(calls, plan={"answer": "stand", "why": "the plan's 1.0 is right"},
                          judge={"side": "undecided", "expected_formula": "0.5 + 0.25", "why": "I get 0.75"},
                          second_repair=_MEASURES_THREE_QUARTERS, prompts=prompts)

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        if prompt.startswith("# Compute a Known Answer Numerically"):
            calls.append("Numeric")
            prompts.setdefault("numeric", []).append(prompt)
            return "```python\ns = sum(0.75 / 1000 for _ in range(1000))\nprint('NUMERIC_JSON: {\"value\": %r, \"how\": \"a sum\"}' % s)\n```"
        return await base(self, messages, **kw)

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    engine = Engine(_cfg(tmp_path, oracle_repair_attempts=2))
    await engine.run()
    record = _record(engine)
    assert calls.count("Numeric") == 1 and calls.count("OracleRepair") == 2
    assert record["status"] == "ok", record.get("status")
    shown = prompts["numeric"][0]
    assert "0.6 + 0.4" not in shown and "n / 8" not in shown, "the numerical script sees neither working"
    assert "the plan's working and the code were both wrong" in prompts["repair"][1]


def test_a_formula_that_writes_the_measurement_down_is_no_working_and_the_step_never_shows_it() -> None:
    restated = {**_QUESTION[0], "expected_formula": "0.5 * 1"}
    assert ch.challenge_of(_CHECK, restated, measured=0.5)[0] is None, "numbers alone, the measured one among them"
    assert ch.challenge_of(_CHECK, {**_QUESTION[0], "expected_formula": "n * 0.125"}, measured=0.5)[0] is not None
    assert ch.challenge_of(_CHECK, {**_QUESTION[0], "expected_formula": "n * 0 + 0.5"}, measured=0.5)[0] is None
    taken, _ = ch.challenge_of(_CHECK, {**_QUESTION[0], "disputed_step": "the simulation gives 0.500, the plan 1.0"},
                               measured=0.5)
    assert taken is not None and "0.500" not in taken["step"] and "1.0" not in taken["step"]


def test_the_step_a_blind_model_reads_carries_no_number_however_the_measurement_is_rounded() -> None:
    """A repair wrote the measured 0.10355 as "about 0.10": three matching digits were needed to take it out, so the
    rounding reached the judge. No number the repair typed reaches it now, with or without a measured value."""
    said = "the simulation's mean is about 0.10 (1.0e-1), near 10% of the 4 runs, so the plan's second term is wrong"
    for measured in (0.10355, None):
        taken, _ = ch.challenge_of(_CHECK, {**_QUESTION[0], "disputed_step": said}, measured=measured)
        assert taken is not None
        assert not any(c.isdigit() for c in taken["step"]), taken["step"]   # read from the text, not by the rule under test
        assert "the plan's second term is wrong" in taken["step"]
    # every way a value is written goes; a digit that is part of a name is the name's and stays
    assert ch.without_numbers("rk4 at N80 gives 0.5s and x_0=1e-3, about 10% of 1/8 (-0.25)") == (
        "rk4 at N80 gives (a value not shown)s and x_0=(a value not shown), about (a value not shown)% of "
        "(a value not shown)/(a value not shown) ((a value not shown))")
    assert ch.without_measured("the check expects 0.10 at 4 runs", 0.10355) == "the check expects 0.10 at 4 runs"


def test_a_concession_or_a_verdict_that_copies_the_codes_formula_settles_nothing_by_itself() -> None:
    question, _ = ch.challenge_of(_CHECK, _QUESTION[0])
    copied = ch.parse_plan({"answer": "concede", "expected_formula": "n/8", "why": "yes"})
    assert ch.settle(_CHECK, question, copied, None)["outcome"] == "unsettled"
    stand = ch.parse_plan({"answer": "stand", "code_fault": "", "why": "mine is right"})
    judge = ch.parse_judge({"side": "code", "expected_formula": " n / 8 ", "why": "the code is right"})
    result = ch.settle(_CHECK, question, stand, judge)
    assert result["outcome"] == "unsettled" and "copied" in result["text"]


def test_a_restated_number_is_found_by_whether_it_moves_with_the_case_not_by_its_digits() -> None:
    for restated in ("n*0 + 1/2", "pi*0 + 0.5", "n/n*0.5"):
        assert ch.computes(_CHECK, restated, measured=0.5) is None, restated
    # a working whose numbers happen to be near the measured value is still a working
    assert ch.computes(_CHECK, "1 - exp(-n*2)", measured=0.9997) is not None
    assert ch.numeric_script("```python\nglobal_x = 1\nprint(global_x)\n```")[0], "a name that holds a forbidden word"


# --- the referee FI asks itself when a check the plan worked out still fails and nothing objected ------------------------


# The plan's working that uses its case (FI computes 1.0 from it); the simulation measures 0.5.
_WORKED = {**_CHECK, "expected_formula": "n / 4"}


def _referee_cfg(tmp_path: Path, *, referee: str = "model-b", **engine: Any):
    cfg = _cfg(tmp_path, **engine)
    cfg.provider.model = "model-a"
    cfg.provider.node_models = {"oracle_review": referee}
    return cfg


def test_the_referee_corrects_only_towards_its_own_number_and_only_when_it_sides_with_one_working() -> None:
    corrected = ch.settle_referee(_CHECK, 0.5, 1.0, 0.501, "a sum")
    assert corrected["outcome"] == "corrected" and corrected["expected"] == 0.501, "its own number, not the measured one"
    assert ch.settle_referee(_CHECK, 0.5, 1.0, 1.0, "a sum")["outcome"] == "code"
    assert ch.settle_referee(_CHECK, 0.5, 1.0, 0.75, "a sum")["outcome"] == "unsettled"
    assert ch.settle_referee(_CHECK, 0.5, 1.0, None, "it failed")["outcome"] == "unsettled"
    wide = {**_CHECK, "tolerance": 0.4}
    assert ch.settle_referee(wide, 0.5, 0.95, 0.72, "a sum")["outcome"] == "unsettled", "near both decides nothing"


def _referee_fake(calls: list[str], value: float, prompts: dict[str, list[str]] | None = None,
                  oracle: dict[str, Any] | None = None):
    base = _fake(calls, implement=_MEASURES_HALF, protocol={**_PROTOCOL, "oracles": [oracle or _WORKED]})

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        if prompt.startswith("# Compute a Known Answer Numerically"):
            calls.append("Numeric")
            _keep(prompts).setdefault("numeric", []).append(prompt)
            return ("```python\ns = sum(%r / 1000 for _ in range(1000))\n"
                    "print('NUMERIC_JSON: {\"value\": %%r, \"how\": \"a sum\"}' %% s)\n```" % value)
        return await base(self, messages, **kw)

    return fake_chat


@pytest.mark.asyncio
async def test_a_check_the_plan_worked_out_wrongly_is_corrected_by_the_number_computed_from_the_definitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    prompts: dict[str, list[str]] = {}
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 0.5, prompts))
    engine = Engine(_referee_cfg(tmp_path, oracle_repair_attempts=1))
    await engine.run()
    record = _record(engine)
    assert calls.count("Numeric") == 1
    assert record["status"] == "ok", record.get("status")
    assert "n / 4" not in prompts["numeric"][0], "the referee never sees the plan's working"
    plan_text = (engine.quest_root / "plan.md").read_text(encoding="utf-8")
    assert "n / 4" not in plan_text.split("FI corrected", 1)[0], "the wrong working is taken out of the plan"
    triage = [t for a in record["attempts"] for t in a.get("triage") or [] if t.get("kind") == "referee"]
    assert triage and triage[0]["outcome"] == "corrected"


def test_a_rule_s_worst_violation_is_never_corrected_to_the_size_the_simulation_measured() -> None:
    """An invariant's expected 0 is 0 by its form: a referee that reproduces the simulation's drift with its own
    integrator does not relax the rule to that drift (it may still find the code wrong)."""
    rule = {"name": "drift", "kind": "invariant", "expected": 0.0, "tolerance": 1e-6, "tolerance_mode": "absolute",
            "measure": "max_drift"}
    kept = ch.settle_referee(rule, 3.0e-6, 0.0, 3.1e-6, "an integrator")
    assert kept["outcome"] == "unsettled" and "expected" not in kept
    assert ch.settle_referee(rule, 3.0e-6, 0.0, 0.0, "exact")["outcome"] == "code"
    stated = {**rule, "expected": 0.0136, "tolerance": 1e-12}
    assert ch.settle_referee(stated, 0.0, 0.0136, 0.0, "exact")["outcome"] == "corrected", \
        "an invariant whose plan typed a nonzero value is not 0 by its form"


def test_a_repair_cannot_dispute_a_rule_s_zero_by_the_challenge_either() -> None:
    """The exchange (challenge, concession, judge, numerical computation) never relaxes a rule's 0 to the measured drift."""
    rule = {"name": "drift", "kind": "invariant", "expected": 0.0, "tolerance": 1e-6, "tolerance_mode": "absolute",
            "expected_formula": "0", "case": {"n": 4}, "measure": "max_drift"}
    proposal = {"name": "drift", "disputed_step": "the drift of the scheme is not zero at this step",
                "expected_formula": "n * 0.75e-6", "expected": 3e-6}
    refused, why = ch.challenge_of(rule, proposal, measured=3e-6)
    assert refused is None and "0 by its form" in why
    assert ch.challenge_of({**rule, "kind": "special_case"}, proposal, measured=3e-6)[0] is not None


def test_a_second_implementation_s_zero_is_the_plan_s_claim_and_the_referee_may_find_it_wrong() -> None:
    """A second implementation expecting 0 says two computations give the same number; when they compute different
    quantities (a limit against a finite run) correct code cannot meet it. A number computed from the definitions that
    agrees with the simulation and not with 0 corrects it, as for any value the plan writes; one that agrees with 0 still
    finds the code wrong; an invariant's or a symmetry's 0 stays 0 by its form."""
    pair = {"name": "series vs finite sum", "kind": "second_implementation", "expected": 0.0, "tolerance": 0.05,
            "tolerance_mode": "absolute", "measure": "abs(finite_sum - series_limit)"}
    assert not ch.zero_by_form(pair)
    corrected = ch.settle_referee(pair, 0.65, 0.0, 0.62, "a finite sum at the case's size")
    assert corrected["outcome"] == "corrected" and corrected["expected"] == 0.62
    assert ch.settle_referee(pair, 0.65, 0.0, 1e-9, "the same sum twice")["outcome"] == "code"
    proposal = {"name": pair["name"], "disputed_step": "the finite sum is compared with its limit",
                "expected_formula": "0.62", "expected": 0.62}
    assert ch.challenge_of({**pair, "case": {"n": 4}}, proposal, measured=0.65)[1] != (
        "the check measures how far a rule is broken, which is 0 by its form: its expected value is not disputed, the "
        "code is what a repair changes")
    # A referee that sides with neither does not hand the study back on it (no new stop).
    judged = {"passed_by_engine": False, "value": 0.65, "mc": {"se": 0.001}}
    neither = {"outcome": "unsettled", "numeric": {"value": 0.84, "error": 0.04}}
    assert ch.settle_referee(pair, 0.65, 0.0, 0.84, "x")["outcome"] == "unsettled"
    assert ch.three_disagree(pair, judged, neither) is None
    assert ch.three_disagree({**pair, "kind": "special_case"}, judged, neither) is not None
    for kind in ("invariant", "symmetry"):
        assert ch.zero_by_form({**pair, "kind": kind})
        assert ch.settle_referee({**pair, "kind": kind}, 0.65, 0.0, 0.62, "x")["outcome"] == "unsettled"


@pytest.mark.asyncio
async def test_a_second_implementation_whose_zero_the_referee_finds_wrong_is_corrected_and_then_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the gate: the simulation measures 0.5 where the plan expects its two computations to agree (0), another
    model's number from the definitions gives 0.5 too, so the check is corrected to it and measured again passing; it
    never counts as validated (core/evidence.py: a corrected check never does)."""
    pair = {k: v for k, v in _CHECK.items() if k != "expected_formula"}
    pair.update(kind="second_implementation", expected=0.0, tolerance=0.05, tolerance_mode="absolute")
    calls: list[str] = []
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 0.5, oracle=pair))
    engine = Engine(_referee_cfg(tmp_path, oracle_repair_attempts=1))
    await engine.run()
    record = _record(engine)
    assert calls.count("Numeric") == 1
    assert record["status"] == "ok", record.get("status")
    triage = [t for a in record["attempts"] for t in a.get("triage") or [] if t.get("kind") == "referee"]
    assert triage and triage[0]["outcome"] == "corrected"
    last = {j["name"]: j for j in record["attempts"][-1]["judged"]}
    assert last[pair["name"]]["passed_by_engine"] is True
    log = (engine.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")
    assert "must be the worst violation" not in log, "the corrected check is not sent back to the plan for its form"


def test_equal_values_agree_under_a_relative_tolerance_even_at_zero() -> None:
    rel = {**ORACLE, "expected": 1.0, "tolerance": 0.01, "tolerance_mode": "relative", "case": {"n": 4}}
    assert ch._within(rel, 0.0, 0.0)
    assert ch.settle_referee(rel, 0.0, 1.0, 0.0, "a sum")["outcome"] == "corrected"


def test_two_numbers_far_from_the_plan_s_value_are_compared_at_their_own_size() -> None:
    """A relative tolerance taken at the plan's (wrong) 1e4 would let 1 and 100 agree; at their own size they do not."""
    far = {**ORACLE, "expected": 1.0e4, "tolerance": 0.01, "tolerance_mode": "relative", "case": {"n": 4}}
    assert not ch._within(far, 1.0, 100.0) and not ch._within(far, 100.0, 1.0)
    assert ch._within(far, 100.0, 100.5) and ch._within(far, 100.5, 100.0)


@pytest.mark.asyncio
async def test_a_known_answer_the_plan_typed_is_put_to_the_referee_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    typed = {k: v for k, v in _WORKED.items() if k != "expected_formula"}
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 0.5, oracle=typed))
    engine = Engine(_referee_cfg(tmp_path, oracle_repair_attempts=1))
    await engine.run()
    record = _record(engine)
    assert calls.count("Numeric") == 1
    triage = [t for a in record["attempts"] for t in a.get("triage") or [] if t.get("kind") == "referee"]
    assert triage and triage[0]["outcome"] == "corrected"
    assert record["status"] == "ok", record.get("status")


@pytest.mark.asyncio
async def test_a_number_from_the_definitions_that_agrees_with_the_plan_corrects_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 1.0))
    engine = Engine(_referee_cfg(tmp_path, oracle_repair_attempts=1, oracle_check="warn"))
    await engine.run()
    record = _record(engine)
    assert calls.count("Numeric") == 1 and record["status"] != "ok"
    assert "n / 4" in (engine.quest_root / "plan.md").read_text(encoding="utf-8")
    triage = [t for a in record["attempts"] for t in a.get("triage") or [] if t.get("kind") == "referee"]
    assert triage[0]["outcome"] == "code" and triage[0]["points_to"] == "script"


@pytest.mark.asyncio
async def test_the_referee_s_number_is_kept_so_a_resume_never_asks_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 0.75))
    engine = Engine(_referee_cfg(tmp_path, oracle_repair_attempts=1, oracle_check="warn"))
    await engine.run()
    assert calls.count("Numeric") == 1
    assert "n / 4" in (engine.quest_root / "plan.md").read_text(encoding="utf-8"), "neither side: nothing changes"
    engine._oracle_refereed.clear()
    attempt: dict[str, Any] = {}
    judged = [{"name": _WORKED["name"], "value": 0.5, "passed_by_engine": False}]
    await engine._referee_failing_checks({}, [_WORKED], judged, {**_PROTOCOL, "oracles": [_WORKED]}, attempt)
    assert calls.count("Numeric") == 1 and attempt["triage"][0]["outcome"] == "unsettled"


def test_the_referee_judges_against_the_plan_s_value_whether_worked_out_or_typed_and_never_a_published_one() -> None:
    """A number the plan typed is as much the plan model's claim as one it worked out (a typed known answer once failed
    correct code and was never put to the referee, L615)."""
    working = {**ORACLE, "expected": 1.0, "tolerance": 0.01, "expected_formula": "n / 4", "case": {"n": 4}}
    typed = {k: v for k, v in working.items() if k != "expected_formula"}
    assert ch.referee_expected(working) == pytest.approx(1.0)
    assert ch.referee_expected(typed) == pytest.approx(1.0), "a typed number is the plan's value too"
    assert ch.referee_expected({**working, "kind": "published_value"}) is None, "a published value is a measured fact"
    assert ch.referee_expected({**typed, "tolerance": None}) is None, "a check FI cannot judge"


def test_both_comparisons_of_the_referee_use_the_check_s_own_limit() -> None:
    """The recorded case: a p-value check expecting 0 exactly; the simulation measured 1.1e-16 and the referee's
    script 2.2e-16. With the limit taken from the second number, noise of one unit in the last place read as 'the code
    is wrong'; at the check's own limit the referee's number agrees with both and decides nothing."""
    exact = {"name": "p values", "kind": "special_case", "expected": 0.0, "tolerance": 0.0,
             "tolerance_mode": "absolute", "measure": "p_error"}
    assert ch.settle_referee(exact, 1.1102230246251565e-16, 0.0, 2.220446049250313e-16, "a sum")["outcome"] == "unsettled"
    assert ch._within(exact, 1e-16, 2e-16) == ch._within(exact, 2e-16, 1e-16)
    assert ch.settle_referee(exact, 0.3, 0.0, 0.0, "a sum")["outcome"] == "code", "a real fault is still found"
    noise = ch.settle_referee(exact, 1.1102230246251565e-16, 0.0, 0.0, "exact")
    assert noise["outcome"] == "unsettled", "a referee's exact 0 against noise in the last place finds no fault"


@pytest.mark.asyncio
async def test_a_referee_written_by_the_model_that_wrote_the_simulation_corrects_no_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 0.5))
    engine = Engine(_referee_cfg(tmp_path, referee="model-a", oracle_repair_attempts=1, oracle_check="warn"))
    await engine.run()
    record = _record(engine)
    assert calls.count("Numeric") == 1 and record["status"] != "ok"
    assert "n / 4" in (engine.quest_root / "plan.md").read_text(encoding="utf-8")
    triage = [t for a in record["attempts"] for t in a.get("triage") or [] if t.get("kind") == "referee"]
    assert triage[0]["outcome"] == "unsettled" and "not independent" in triage[0]["tried"]


@pytest.mark.asyncio
async def test_a_referee_whose_answer_could_only_be_said_is_not_asked_on_the_study_s_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored study (1 h for the whole study) spent 11 minutes of its run's time at the gate's last judgement on a
    referee written by the simulation's own model, with no repair left: no answer could change what FI does, and the
    study then had no time left to run. On a clock, it is not asked; the record says why. Off a clock, nothing changes
    (the test above)."""
    calls: list[str] = []
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 0.5))
    # raising=False: on a tree without it the old behaviour shows (the referee is asked), not an AttributeError
    monkeypatch.setattr(Engine, "_run_time_counted", lambda self, spend_s=0.0: True, raising=False)
    engine = Engine(_referee_cfg(tmp_path, referee="model-a", oracle_repair_attempts=1, oracle_check="warn"))
    await engine.run()
    record = _record(engine)
    assert calls.count("Numeric") == 0 and record["status"] != "ok"
    triage = [t for a in record["attempts"] for t in a.get("triage") or [] if t.get("kind") == "referee"]
    assert [t["outcome"] for t in triage] == ["not_asked"]
    assert "no repair is left" in triage[0]["tried"] and "model that wrote the simulation" in triage[0]["tried"]
    assert "points_to" not in triage[0], "not asked points to neither side"


@pytest.mark.asyncio
@pytest.mark.parametrize("number, side", [(0.5, "simulation"), (1.0, "plan"), (0.75, "neither")])
async def test_a_check_the_gate_had_no_time_to_compute_is_computed_after_the_run_and_the_paper_says_which_side_it_agrees_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, number: float, side: str,
) -> None:
    """A stored study's plan worked an expected value out from a wrong formula; its simulation was right. The gate did not
    compute the number from the definitions (its time would have been the run's), so the study said its simulation
    had failed the check. After the run the time is there: the record and the paper say which side the number agrees with."""
    from core import paper_facts

    calls: list[str] = []
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, number))
    monkeypatch.setattr(Engine, "_run_time_counted", lambda self, spend_s=0.0: True)
    engine = Engine(_referee_cfg(tmp_path, referee="model-a", oracle_repair_attempts=1))
    await engine.run()
    record = _record(engine)
    assert record["status"] == "went_on_failing", "the check is still not passed"
    assert calls.count("Numeric") == 1, "once, after the run"
    (entry,) = record["went_on"]
    assert entry["computed"]["agrees_with"] == side and entry["computed"]["same_model"] is True
    triage = [t for a in record["attempts"] for t in a.get("triage") or [] if t.get("kind") == "referee"]
    assert [t["outcome"] for t in triage] == ["after_run"]
    ((_key, _name, said),) = paper_facts.known_answer_items(engine.quest_root)
    assert "did not pass" in said and "not validated against it" in said
    words = {"simulation": "the expected value the plan worked out is likely the wrong one",
             "plan": "the simulation is likely wrong in this case", "neither": "agrees with neither"}
    assert [k for k, w in words.items() if w in said] == [side]
    assert words[side] in record["summary"]
    assert words[side] in " ".join(paper_facts.checks_sentences(engine.quest_root)), "the paper's own list says it too"
    from core import accepted_checks

    assert words[side] in accepted_checks.gap({**entry, "by": "the maintainer"}), "also when a person chose to go on"


@pytest.mark.asyncio
async def test_a_failed_check_whose_script_gave_no_number_after_the_run_still_waits_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, float("nan")))
    monkeypatch.setattr(Engine, "_run_time_counted", lambda self, spend_s=0.0: True)
    engine = Engine(_referee_cfg(tmp_path, referee="model-a", oracle_repair_attempts=1))
    await engine.run()
    record = _record(engine)
    assert "Numeric" in calls and "computed" not in record["went_on"][0]
    triage = [t for a in record["attempts"] for t in a.get("triage") or [] if t.get("kind") == "referee"]
    assert [t["outcome"] for t in triage] == ["not_asked"]


@pytest.mark.asyncio
async def test_with_no_time_left_after_the_run_the_failed_check_is_not_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 0.5))
    monkeypatch.setattr(Engine, "_run_time_counted", lambda self, spend_s=0.0: True)
    monkeypatch.setattr(Engine, "_time_room_s", lambda self: 5.0)
    engine = Engine(_referee_cfg(tmp_path, referee="model-a", oracle_repair_attempts=1))
    await engine.run()
    record = _record(engine)
    assert calls.count("Numeric") == 0 and "computed" not in record["went_on"][0]


def _check_named(name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return [{**_WORKED, "name": name}], [{"name": name, "value": 0.5, "passed_by_engine": False}]


@pytest.mark.asyncio
async def test_on_the_study_s_time_the_referee_is_still_asked_when_a_repair_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repair still left ("code" sends the code to it): asked on a clock too; a number an earlier run kept is used
    whatever the clock, as it costs nothing."""
    calls: list[str] = []
    clock = [False]
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 1.0))
    monkeypatch.setattr(Engine, "_run_time_counted", lambda self, spend_s=0.0: clock[0])
    protocol = {**_PROTOCOL, "oracles": [_WORKED]}
    check = _check_named

    same = Engine(_referee_cfg(tmp_path / "same", referee="model-a", oracle_repair_attempts=1, oracle_check="warn"))
    await same.run()
    assert calls.count("Numeric") == 1, "off a clock the referee is asked as before"
    clock[0] = True
    oracles, judged = check("second check")
    attempt: dict[str, Any] = {}
    assert await same._referee_failing_checks({}, oracles, judged, protocol, attempt, repair_left=True)
    assert calls.count("Numeric") == 2 and attempt["triage"][0]["outcome"] == "code"
    # The same check with no repair left: the number kept from the call above is used, no new call is made.
    same._oracle_refereed.clear()
    attempt = {}
    await same._referee_failing_checks({}, oracles, judged, protocol, attempt, repair_left=False)
    assert calls.count("Numeric") == 2 and attempt["triage"][0]["outcome"] == "code"
    oracles, judged = check("third check")
    attempt = {}
    assert not await same._referee_failing_checks({}, oracles, judged, protocol, attempt, repair_left=False)
    assert calls.count("Numeric") == 2 and attempt["triage"][0]["outcome"] == "not_asked"


@pytest.mark.asyncio
async def test_on_the_study_s_time_another_model_s_referee_is_asked_until_the_protocol_is_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no repair left, a script by another model may still correct the check (before the freeze): asked on a
    clock; once the protocol is frozen no answer could change anything, and it is not."""
    calls: list[str] = []
    clock = [False]
    monkeypatch.setattr("core.engine.LLMClient.chat", _referee_fake(calls, 1.0))
    monkeypatch.setattr(Engine, "_run_time_counted", lambda self, spend_s=0.0: clock[0])
    protocol = {**_PROTOCOL, "oracles": [_WORKED]}
    check = _check_named
    other = Engine(_referee_cfg(tmp_path / "other", referee="model-b", oracle_repair_attempts=1, oracle_check="warn"))
    await other.run()
    assert calls.count("Numeric") == 1
    clock[0] = True
    # The run froze the protocol: no correction can be made, so with no repair left nothing could change.
    oracles, judged = check("fourth check")
    attempt: dict[str, Any] = {}
    await other._referee_failing_checks({}, oracles, judged, protocol, attempt, repair_left=False)
    assert calls.count("Numeric") == 1 and attempt["triage"][0]["outcome"] == "not_asked"
    assert "the protocol is frozen" in attempt["triage"][0]["tried"]
    # Before the freeze another model's number may correct the check: asked.
    (other.quest_root / "needs" / "FROZEN_PROTOCOL.json").unlink()
    oracles, judged = check("fifth check")
    attempt = {}
    await other._referee_failing_checks({}, oracles, judged, protocol, attempt, repair_left=False)
    assert calls.count("Numeric") == 2 and attempt["triage"][0]["outcome"] == "code"


def test_the_referee_is_not_shown_the_check_s_expected_value_in_its_words() -> None:
    import string

    template = string.Template("$check")
    oracle = {**_WORKED, "check": "the size is 1.0 for n = 4, as n / 4 gives"}
    shown = ch.numeric_prompt(template, topic="", oracle=oracle, protocol={})
    assert "1.0" not in shown and "n = 4" in shown


def test_the_numerical_script_is_told_the_study_s_fixed_values_and_never_the_answer() -> None:
    """A script that was not told the value the plan fixes took one from memory, slightly another, and its number then
    agreed with neither the simulation nor the plan."""
    import string

    protocol = {"constants": {"density": 1.44, "speed": 193, "medium": "still air", "size": 1.0, "levels": [32, 64], "frozen": True}}
    shown = ch.numeric_prompt(string.Template("$fixed"), topic="", oracle={**_WORKED, "check": "the size"}, protocol=protocol)
    lines = shown.splitlines()
    assert lines[:3] == ["- density = 1.44", "- speed = 193", "- medium = still air"]
    assert lines[4:] == ["- levels = [32, 64]", "- frozen = True"]
    assert lines[3].startswith("- size: fixed by the study, its value not shown") and "1.0" not in shown, "the check's answer"
    assert "states none" in ch.numeric_prompt(string.Template("$fixed"), topic="", oracle=_WORKED, protocol={})
    prompt = (Path(__file__).parent.parent / "agents" / "oracle_numeric_reference.md").read_text(encoding="utf-8")
    assert "$fixed" in prompt


def test_a_ratio_of_the_case_s_settings_is_a_working_and_not_a_number_restated() -> None:
    ratio = {**ORACLE, "expected": 0.5, "tolerance": 0.01, "case": {"a": 2, "b": 4}}
    assert ch.computes(ratio, "a / b", measured=0.5) == pytest.approx(0.5), "moved alike, a ratio would not move"
    assert ch.computes(ratio, "a * 0 + 0.5", measured=0.5) is None


def test_a_working_from_the_plan_s_own_constants_is_a_working_even_when_the_case_does_not_enter_it() -> None:
    """A real repair disputed a check whose answer does not depend on the case's one setting: it gave the plan's own
    wavelength over its own aperture, written as numbers, and FI took it for the measurement restated. A number that is
    one of the plan's stated values is that value; a number no setting or constant gives is still refused."""
    check = {"name": "first_ring", "kind": "special_case", "expected": 900.0, "expected_formula": "0.61*500/(0.2*1.2)",
             "tolerance": 50, "tolerance_mode": "absolute", "case": {"spread": 0.2}, "measure": "ring_nm"}
    constants = {"wavelength_nm": 500.0, "aperture": 1.2, "steps": 40}
    step = "the first ring is set by the lens, not by the spread of the light"
    ask = {"name": "first_ring", "disputed_step": step, "expected": 416.7}
    taken, _why = ch.challenge_of(check, {**ask, "expected_formula": "500/1.2"}, 420.0, constants=constants)
    assert taken is not None and abs(taken["value"] - 500 / 1.2) < 1e-9
    for restated in ("416.7", "420.0*1", "416.7*1.0"):
        refused, why = ch.challenge_of(check, {**ask, "expected_formula": restated}, 420.0, constants=constants)
        assert refused is None and "stated values" in why, restated
    without, _ = ch.challenge_of(check, {**ask, "expected_formula": "500/1.2"}, 420.0)
    assert without is None, "with no constants given, nothing changed"


def test_a_stated_value_is_the_plans_where_the_working_names_it_or_writes_its_very_number() -> None:
    """Old code: a written number was taken for a stated value when it rounded to it at the digits written (499 for 500,
    and a one-digit 0.3 for 0.5), so a number restated beside it read as a working; a working that named the plan's
    value was refused, since only the case's settings were known by name."""
    check = {"name": "first_ring", "kind": "special_case", "expected": 900.0, "expected_formula": "0.61*500/(0.2*1.2)",
             "tolerance": 50, "tolerance_mode": "absolute", "case": {"spread": 0.2}, "measure": "ring_nm"}
    constants = {"length": 500.0, "speed": 1.2, "order": 2.0, "share": 0.5}
    ask = {"name": "first_ring", "disputed_step": "the first ring is set by the lens", "expected": 416.7}
    named, why = ch.challenge_of(check, {**ask, "expected_formula": "length / speed"}, 420.0, constants=constants)
    assert named is not None and abs(named["value"] - 500 / 1.2) < 1e-9, why
    mixed, why = ch.challenge_of(check, {**ask, "expected_formula": "500 / speed"}, 420.0, constants=constants)
    assert mixed is not None, why  # a written 500 and a named speed move together: a ratio of the plan's values
    small, why = ch.challenge_of(check, {**ask, "expected": 3.1416, "expected_formula": "order * pi / 2"}, 3.1,
                                 constants=constants)
    assert small is not None, why  # a small whole value is taken where it is named
    for restated in ("499*0.835", "0.3*1389"):  # numbers that only round to a stated value (500, 0.5)
        refused, why = ch.challenge_of(check, {**ask, "expected_formula": restated}, 420.0, constants=constants)
        assert refused is None and "stated values" in why, restated


# --- a referee script that crashed or was refused gets one fix ----------------------------------------------------------

_GOOD = "```python\nv = 0.5\nprint('NUMERIC_JSON: {\"value\": %r, \"how\": \"a sum\"}' % v)\n```"
_CRASHES = "```python\nimport numpy as np\nv = np.ones(3) + np.ones((3, 2))\nprint('NUMERIC_JSON: {\"value\": 1}')\n```"
_REFUSED = "```python\nm = __import__('math')\nprint('NUMERIC_JSON: {\"value\": %r}' % m.sqrt(0.25))\n```"
_SLOW = "```python\nimport time\ntime.sleep(60)\n```"


def _numeric_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replies: list[str], prompts: list[str]) -> Engine:
    """An engine whose referee model answers ``replies`` in turn and whose scripts are run by a stand-in that crashes on a
    broadcast, runs out of time on a sleep and otherwise prints the script's line (no environment is built)."""
    engine = Engine(_referee_cfg(tmp_path))

    async def chat(prompt: str, *, node: str | None = None, **_kw: Any) -> str:
        assert node == ch.NUMERIC_NODE, "the fix is asked of the same model as the script"
        prompts.append(prompt)
        return replies[len(prompts) - 1]

    async def run(argv: list[str], **_kw: Any) -> tuple[int, str, str]:
        script = (engine.quest_root / argv[0]).read_text(encoding="utf-8")
        if "np.ones((3, 2))" in script:
            return 1, "", ("Traceback (most recent call last):\n  File \"x.py\", line 2, in <module>\nValueError: "
                           "operands could not be broadcast together with shapes (3,) (3,2)")
        if "sleep" in script:
            return 1, "", "\n(timed out)"
        return 0, "NUMERIC_JSON: " + json.dumps({"value": 0.5, "how": "a sum"}), ""

    monkeypatch.setattr(engine, "_chat", chat)
    monkeypatch.setattr(engine, "_run_in_env", run)
    return engine


@pytest.mark.asyncio
async def test_a_referee_script_that_crashed_is_fixed_once_shown_its_own_error_and_nothing_of_either_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Old code: a script that crashed (a stored case: arrays of shapes that do not broadcast) left the check unsettled,
    with no second try in that run. Now the same model is shown its script and the end of the traceback, once."""
    prompts: list[str] = []
    engine = _numeric_engine(tmp_path, monkeypatch, [_CRASHES, _GOOD], prompts)
    got = await engine._numeric_reference({}, _WORKED)
    assert got["value"] == 0.5 and "could not be broadcast" in got["fixed_after"]
    assert len(prompts) == 2 and prompts[1].startswith("# Fix Your Script That Computes a Known Answer")
    fix = prompts[1]
    assert "np.ones((3, 2))" in fix and "could not be broadcast together" in fix and prompts[0] in fix
    assert "n / 4" not in fix, "never the plan's working"
    assert fix.replace(prompts[0], "").count("0.5") == 0 and "1.0" not in fix.replace(prompts[0], ""), \
        "nothing beyond the request, the script and its error: no expected or measured value"
    assert got["script"].endswith("_fixed.py") and (engine.quest_root / got["script"]).is_file()


@pytest.mark.asyncio
async def test_a_fixed_script_that_fails_again_gives_no_value_and_is_not_fixed_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts: list[str] = []
    engine = _numeric_engine(tmp_path, monkeypatch, [_CRASHES, _CRASHES, _GOOD], prompts)
    got = await engine._numeric_reference({}, _WORKED)
    assert got["value"] is None and len(prompts) == 2
    assert "fixed script gave no value either" in got["how"] and "fixed_after" not in got
    # Through the referee: unsettled, and not kept, so a resume asks again (as for any script that gave no value).
    attempt: dict[str, Any] = {}
    prompts.clear()
    engine2 = _numeric_engine(tmp_path / "b", monkeypatch, [_CRASHES, _CRASHES], prompts)
    # The gate's own state, as the gate sets it before it calls the referee (no gate runs here).
    engine2._oracle_proposals, engine2._oracle_kept_proposals, engine2._oracle_challenges = {}, {}, {}
    engine2._oracle_set_aside, engine2._oracle_challenge_hints = {}, {}
    engine2._oracle_disputed, engine2._oracle_noisy, engine2._oracle_undecided, engine2._oracle_refereed = (
        set(), set(), set(), set())
    judged = [{"name": _WORKED["name"], "value": 0.5, "passed_by_engine": False}]
    await engine2._referee_failing_checks({}, [_WORKED], judged, {**_PROTOCOL, "oracles": [_WORKED]}, attempt)
    assert attempt["triage"][0]["outcome"] == "unsettled" and len(prompts) == 2
    kept = json.loads((engine2.fi_dir / "oracle_triage.json").read_text(encoding="utf-8")) \
        if (engine2.fi_dir / "oracle_triage.json").is_file() else {}
    assert not (kept.get(ch.REFEREE_KEY) or {}), "a referee that gave no value is not kept"


@pytest.mark.asyncio
async def test_a_refused_referee_script_is_fixed_once_and_told_why_it_was_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stored case: a script used `__import__`, which FI refuses to run; it gave no value and nothing was tried."""
    prompts: list[str] = []
    engine = _numeric_engine(tmp_path, monkeypatch, [_REFUSED, _GOOD], prompts)
    got = await engine._numeric_reference({}, _WORKED)
    assert got["value"] == 0.5 and "__import__" in got["fixed_after"]
    assert "m = __import__('math')" in prompts[1] and "must compute the number from the definitions alone" in prompts[1]
    # A fix that is refused again is not run and gives no value.
    prompts.clear()
    again = await _numeric_engine(tmp_path / "b", monkeypatch, [_REFUSED, _REFUSED], prompts)._numeric_reference(
        {}, _WORKED)
    assert again["value"] is None and len(prompts) == 2


@pytest.mark.asyncio
async def test_a_referee_script_that_ran_out_of_time_or_held_no_script_is_not_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second run of a script that ran out of time would double the time; it is said as out of time (old code: 'the
    script failed ((timed out))')."""
    prompts: list[str] = []
    got = await _numeric_engine(tmp_path, monkeypatch, [_SLOW, _GOOD], prompts)._numeric_reference({}, _WORKED)
    assert got["value"] is None and len(prompts) == 1 and got["how"] == "the script ran out of time"
    prompts.clear()
    got = await _numeric_engine(tmp_path / "b", monkeypatch, ["no script here", _GOOD], prompts)._numeric_reference(
        {}, _WORKED)
    assert got["value"] is None and len(prompts) == 1


@pytest.mark.asyncio
async def test_through_the_gate_a_crashed_referee_script_fixed_once_corrects_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end in a real environment: the first script crashes, its one fix computes 0.5 as the simulation does, so
    the plan's wrong working is corrected (old code: unsettled, the quest went on with the check failing)."""
    calls: list[str] = []
    base = _fake(calls, implement=_MEASURES_HALF, protocol={**_PROTOCOL, "oracles": [_WORKED]})
    crash = "```python\nimport numpy as np\nprint(np.ones(3) + np.ones((3, 2)))\n```"

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        if prompt.startswith("# Compute a Known Answer Numerically"):
            calls.append("Numeric")
            return crash
        if prompt.startswith("# Fix Your Script That Computes a Known Answer"):
            calls.append("NumericFix")
            assert "could not be broadcast" in prompt
            return ("```python\ns = sum(0.5 / 1000 for _ in range(1000))\n"
                    "print('NUMERIC_JSON: {\"value\": %r, \"how\": \"a sum\"}' % s)\n```")
        return await base(self, messages, **kw)

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    engine = Engine(_referee_cfg(tmp_path, oracle_repair_attempts=1))
    await engine.run()
    record = _record(engine)
    assert calls.count("Numeric") == 1 and calls.count("NumericFix") == 1
    triage = [t for a in record["attempts"] for t in a.get("triage") or [] if t.get("kind") == "referee"]
    assert triage and triage[0]["outcome"] == "corrected", triage
    assert "could not be broadcast" in triage[0]["numeric"]["fixed_after"]
    assert record["status"] == "ok", record.get("status")
