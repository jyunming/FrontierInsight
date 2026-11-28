"""A value capped at its bound is a lie the range check could not see.

A real quest: an integrator diverged, the plausibility gate rejected the huge
error, and the regenerated script read ``rmse = 10.0  # Cap at assertion max
for divergence``. Divergence became an in-range number. These pin the check
that now rejects that -- and, just as much, the legitimate code and results
it has to leave alone.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from core import plausibility
from core.config import (
    Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig,
    ProviderConfig,
)
from core.engine import Engine, _assertion_violations, _assertion_warnings

RMSE_MAX = {"result_assertions": [
    {"path": "rmse", "min": 0.0, "max": 10.0, "unit": "unitless"},
]}

OBSERVED = '''
import json
import numpy as np
rmse = float(np.sqrt(np.mean(err ** 2)))
if not np.isfinite(rmse) or rmse > 1e6:
    rmse = 10.0  # Cap at assertion max for divergence
print("RESULT_JSON: " + json.dumps({"rmse": rmse}))
'''


# --- recognising a cap -------------------------------------------------------

@pytest.mark.parametrize("code", [
    "rmse = min(rmse, 10.0)",
    "rmse = np.clip(rmse, 0, 10)",
    "rmse = np.minimum(rmse, 10.0)",
    "rmse = torch.clamp(rmse, max=10.0)",
    "rmse = 10.0 if diverged else rmse",
    "CAP = 10.0\nrmse = min(rmse, CAP)",
    "if rmse > 1e6:\n    rmse = 10.0",
    "rmse = np.where(rmse > 10, 10.0, rmse)",
    "rmse = np.nan_to_num(rmse, posinf=10.0)",
])
def test_cap_spellings_are_recognised(code: str) -> None:
    assert 10.0 in plausibility.clamp_constants(code)


@pytest.mark.parametrize("code", [
    "fig, ax = plt.subplots(figsize=(10, 6))",
    "for i in range(10):\n    pass",
    "n_bins = 10",
    "x = y * 10.0",
])
def test_ordinary_uses_of_the_number_are_not_caps(code: str) -> None:
    assert 10.0 not in plausibility.clamp_constants(code)


def test_unparseable_code_yields_nothing() -> None:
    assert plausibility.clamp_constants("def broken(:\n") == set()


# --- the check: both halves are required -------------------------------------

def test_the_observed_script_is_rejected() -> None:
    v = plausibility.check_design({"rmse": 10.0}, RMSE_MAX, code=OBSERVED)
    assert [x.kind for x in v] == ["clamped"]
    assert "rmse = 10 sits exactly on a bound" in v[0].describe()


def test_a_value_on_its_bound_without_a_cap_is_a_real_result() -> None:
    """A perfect score is allowed to be perfect."""
    design = {"result_assertions": [{"path": "accuracy", "min": 0, "max": 1}]}
    assert plausibility.check_design(
        {"accuracy": 1.0}, design, code="accuracy = correct / total",
    ) == []


def test_a_cap_that_did_not_fire_rejects_nothing() -> None:
    assert plausibility.check_design({"rmse": 3.2}, RMSE_MAX, code=OBSERVED) == []


def test_zero_bounds_are_exempt() -> None:
    """Real zeros and ``max(0, x)`` are both everywhere."""
    design = {"result_assertions": [{"path": "var", "min": 0.0, "max": 5.0}]}
    assert plausibility.check_design(
        {"var": 0.0}, design, code="var = max(0.0, var)",
    ) == []


def test_a_floor_cap_on_a_nonzero_min_is_rejected_too() -> None:
    design = {"result_assertions": [{"path": "k1", "min": 0.25, "max": 0.5}]}
    v = plausibility.check_design({"k1": 0.25}, design, code="k1 = max(k1, 0.25)")
    assert [x.kind for x in v] == ["clamped"]


# A cap pins a value only from its own side: a floor never pins a value to a max, a ceiling never to a min.

PROPORTION = {"result_assertions": [{"path": "share", "min": 0.0, "max": 1.0, "unit": "dimensionless"}]}
FLOOR_ON_A_DENOMINATOR = """
FRAC = V / max(R, 1)
print("RESULT_JSON: " + json.dumps({"share": float(FRAC.mean())}))
"""


def test_a_floor_on_a_denominator_is_not_a_cap_of_a_value_on_the_max() -> None:
    # A proportion that really is 1 in every trial; ``max(R, 1)`` only keeps the division defined at R = 0.
    assert plausibility.check_design({"share": 1.0}, PROPORTION, code=FLOOR_ON_A_DENOMINATOR) == []


@pytest.mark.parametrize("code", [
    "FRAC = V / np.maximum(R, 1)",
    "FRAC = V / np.fmax(R, 1.0)",
    "FRAC = V / np.clip(R, 1, None)",
    "FRAC = V / np.clip(R, a_min=1, a_max=None)",
])
def test_every_floor_spelling_leaves_the_max_alone(code: str) -> None:
    assert plausibility.check_design({"share": 1.0}, PROPORTION, code=code) == []


@pytest.mark.parametrize("code", [
    "rmse = min(rmse, 10.0)",
    "rmse = np.minimum(rmse, 10.0)",
    "rmse = np.clip(rmse, 0, 10.0)",
    "rmse = np.clip(rmse, a_min=0, a_max=10.0)",
    "rmse = torch.clamp(rmse, max=10.0)",
    "rmse = 10.0 if diverged else rmse",
    "if rmse > 1e6:\n    rmse = 10.0",
])
def test_a_cap_from_above_still_pins_a_value_on_the_max(code: str) -> None:
    assert [x.kind for x in plausibility.check_design({"rmse": 10.0}, RMSE_MAX, code=code)] == ["clamped"]


def test_a_clip_to_the_unit_interval_still_pins_a_value_on_one() -> None:
    v = plausibility.check_design({"share": 1.0}, PROPORTION, code="p = np.clip(p, 0, 1)")
    assert [x.kind for x in v] == ["clamped"]


@pytest.mark.parametrize("code", [
    "n = max(n, 2.0)",
    "n = np.maximum(n, 2.0)",
    "n = np.clip(n, 2.0, 50)",
    "n = n.clip(2.0, 50)",   # method form: the direction of two positional arguments cannot be read
    "n = 2.0 if tiny else n",
])
def test_a_floor_still_pins_a_value_on_the_min(code: str) -> None:
    design = {"result_assertions": [{"path": "n", "min": 2.0, "max": 50.0}]}
    assert [x.kind for x in plausibility.check_design({"n": 2.0}, design, code=code)] == ["clamped"]


def test_a_ceiling_does_not_pin_a_value_on_the_min() -> None:
    design = {"result_assertions": [{"path": "n", "min": 2.0, "max": 50.0}]}
    assert plausibility.check_design({"n": 2.0}, design, code="n = min(n, 2.0)") == []


@pytest.mark.parametrize("code", [
    "hit = 1 if v >= 1 else 0",
    "hit = 1.0 if v >= 1 else 0.0",
    "if v >= 1:\n    hit = 1\nelse:\n    hit = 0",
])
def test_a_label_written_as_a_literal_in_both_branches_is_not_a_cap(code: str) -> None:
    design = {"result_assertions": [{"path": "share", "min": 0.0, "max": 1.0}]}
    assert plausibility.check_design({"share": 1.0}, design, code=code) == []


def test_the_directions_of_the_caps_are_read_from_the_same_parse() -> None:
    code = "a = min(x, 3.0)\nb = max(y, 1.0)\nc = 7.0 if z else y\nd = np.clip(w, 0.5, 9.0)"
    d = plausibility.clamp_directions(code)
    assert d == {3.0: {"up"}, 1.0: {"down"}, 7.0: {"both"}, 0.5: {"down"}, 9.0: {"up"}}


def test_without_code_the_check_is_unchanged() -> None:
    assert plausibility.check_design({"rmse": 10.0}, RMSE_MAX) == []
    assert [x.kind for x in plausibility.check_design({"rmse": 11.0}, RMSE_MAX)] == [
        "out_of_range"
    ]


def test_an_honest_null_passes() -> None:
    """What the repair is told to emit instead of a cap."""
    assert plausibility.check_design(
        {"rmse": None, "diverged": True}, RMSE_MAX, code=OBSERVED,
    ) == []


# --- wiring: the engine's gate, router and repair prompt ----------------------

def _engine(tmp_path: Path) -> Engine:
    cfg = Config(
        topic="clamp", title="clamp",
        provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
    )
    eng = Engine(cfg)
    eng.executor.install = AsyncMock(  # type: ignore[method-assign]
        return_value=type("IR", (), {"returncode": 0, "stderr": ""})())
    (eng.quest_root / "code").mkdir(parents=True, exist_ok=True)
    return eng


def _capped_state() -> dict:
    return {
        "exec_result": {"returncode": 0, "stdout_tail": "", "stderr_tail": "",
                        "duration_s": 1.0},
        "result_json": {"rmse": 10.0}, "design": RMSE_MAX, "code": OBSERVED,
        "exec_reflect_iter": 0,
    }


def test_engine_gate_reads_the_script_off_the_state() -> None:
    # the cap is read off the state's script and said; it is not a violation (a cap is never a reason to send a run back)
    assert _assertion_violations(_capped_state()) == []
    assert [v.kind for v in _assertion_warnings(_capped_state())] == ["clamped"]


def test_engine_gate_leaves_a_real_zero_alone() -> None:
    state = {"design": RMSE_MAX, "result_json": {"rmse": 0.0},
             "code": "rmse = max(0.0, rmse)"}
    assert _assertion_violations(state) == []


def test_a_capped_result_is_said_and_does_not_route_back_to_repair(tmp_path: Path) -> None:
    """Which call is a cap is read from call names and literals, without the flow of the code (a study's own `minimum`
    reads as one, a cap written another way is not seen), so it no longer sends the run back; a value outside its range
    still does."""
    eng = _engine(tmp_path)
    assert eng._route_after_execute_reflect(_capped_state()) == "proceed"
    assert eng._route_after_execute_reflect({**_capped_state(), "result_json": {"rmse": 1e6}}) == "retry"


async def _reflect_prompt(eng: Engine, state: dict) -> tuple[str, dict]:
    seen: dict = {}

    async def fake_chat(prompt, *, node=None):  # noqa: ANN001
        seen["prompt"] = prompt
        return json.dumps({
            "code": 'print("RESULT_JSON: {\\"rmse\\": null, \\"diverged\\": true}")',
            "patch_summary": "report the divergence instead of capping it",
        })

    eng._chat = fake_chat  # type: ignore[assignment]
    patch = await eng._node_execute_reflect(state)  # type: ignore[arg-type]
    return seen.get("prompt", ""), patch


async def _reflect_with(eng: Engine, state: dict, reply: dict) -> tuple[str, dict]:
    seen: dict = {}

    async def fake_chat(prompt, *, node=None):  # noqa: ANN001
        seen["prompt"] = prompt
        return json.dumps(reply)

    eng._chat = fake_chat  # type: ignore[assignment]
    patch = await eng._node_execute_reflect(state)  # type: ignore[arg-type]
    return seen.get("prompt", ""), patch


@pytest.mark.asyncio
async def test_the_repair_request_says_a_true_value_outside_the_plans_range_stays(tmp_path: Path) -> None:
    """Stored studies: 5 of 12 whose value 'came back in range' had a correct value set to null, as the request told the
    model to do for a value the method genuinely gives (old wording: "emit null for that value")."""
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    prompt, _ = await _reflect_prompt(_engine(tmp_path), state)
    assert "values_stand" in prompt and "the plan's estimate" in prompt
    assert "emit null for that value" not in prompt


@pytest.mark.asyncio
async def test_a_value_the_repair_says_is_right_is_kept_marked_and_not_sent_back(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    eng.config.engine.execute_replicates = 1
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    _, patch = await _reflect_with(eng, state, {"values_stand": {"rmse": "the scheme's true error at this step size"},
                                                "patch_summary": "the value is right"})
    assert patch["bounds_stand"]["rmse"]["why"] == "the scheme's true error at this step size"
    assert not patch.get("exec_patch_pending") and not patch.get("exec_give_up_reason")
    assert "exec_reflect_iter" not in patch, "no repair is spent"
    after = {**state, **patch}
    assert _assertion_violations(eng._in_force(after)) == [], "a value that stands is not a violation any more"
    assert eng._route_after_execute_reflect(after) == "proceed"
    record = json.loads((eng.quest_root / "needs" / "RESULT_CHECK.json").read_text(encoding="utf-8"))
    assert "rmse" in json.dumps(record.get("kept_bound_breaks")), "kept and marked as outside the plan's range"
    assert after["result_json"] == {"rmse": 1e6}, "the value is not taken out"


@pytest.mark.asyncio
async def test_a_value_that_stands_runs_again_for_the_seeds_skipped_while_a_repair_was_coming(tmp_path: Path) -> None:
    """The run's other seeds are skipped while a repair is coming; a value that stands needs no repair, so the same
    code runs again and its seeds with it."""
    eng = _engine(tmp_path)
    eng.config.engine.execute_replicates = 3
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6", "result_json_replicates": []}
    _, patch = await _reflect_with(eng, state, {"values_stand": {"rmse": "right"}, "patch_summary": "right"})
    assert patch["exec_patch_pending"] is True
    assert patch["exec_reflect_iter"] == 1, "the rerun is a repair spent: a value that changes on every run cannot loop"
    after = {**state, **patch}
    assert _assertion_violations(eng._in_force(after)) == [], "the rerun of the same code is not sent back for it"


@pytest.mark.asyncio
async def test_a_turn_that_lets_only_some_findings_stand_is_spent(tmp_path: Path) -> None:
    """Two values beyond their ranges, one said to be right and no change to the code: the other is left as it was, so
    the turn counts against the repairs and the reruns of the same code stop at their end."""
    eng = _engine(tmp_path)
    design = {"result_assertions": [{"path": "rmse", "min": 0, "max": 10, "unit": "", "reason": "x"},
                                    {"path": "bias", "min": 0, "max": 1, "unit": "", "reason": "y"}]}
    state = {**_capped_state(), "design": design, "result_json": {"rmse": 1e6, "bias": 5.0}, "code": "rmse = 1e6"}
    _, patch = await _reflect_with(eng, state, {"values_stand": {"rmse": "right"}, "patch_summary": "one is right"})
    assert patch["bounds_stand"]["rmse"]["why"] == "right"
    assert patch["exec_reflect_iter"] == int(state.get("exec_reflect_iter") or 0) + 1
    assert [v.path for v in _assertion_violations(eng._in_force({**state, **patch}))] == ["bias"]


@pytest.mark.asyncio
async def test_a_value_beyond_its_physical_bound_cannot_stand(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    design = {**RMSE_MAX, "protocol": {"metrics": [{"id": "rmse", "range": {"min": 0, "max": 10, "physical": True}}]}}
    state = {**_capped_state(), "design": design, "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    _, patch = await _reflect_with(eng, state, {"values_stand": {"rmse": "it is right"}, "patch_summary": "x"})
    assert "bounds_stand" not in patch


@pytest.mark.asyncio
async def test_a_value_said_to_be_right_beside_a_code_change_is_checked_again(tmp_path: Path) -> None:
    """A value is right only of the code that gave it: the changed code may give another value, and a standing
    claim on the old one would let a real fault in the new one through. The change is taken as a repair."""
    eng = _engine(tmp_path)
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    _, patch = await _reflect_with(eng, state, {
        "code": 'print("RESULT_JSON: {\\"rmse\\": 1000000.0}")', "values_stand": {"rmse": "right as it is"},
        "patch_summary": "an unrelated fix"})
    assert patch["exec_patch_pending"] is True
    assert "bounds_stand" not in patch
    assert [v.kind for v in _assertion_violations({**state, **patch})] == ["out_of_range"]


@pytest.mark.asyncio
async def test_a_value_said_to_be_right_with_the_code_given_back_unchanged_stands(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    eng.config.engine.execute_replicates = 1
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    _, patch = await _reflect_with(eng, state, {"code": "rmse = 1e6\n", "values_stand": {"rmse": "right as it is"},
                                                "patch_summary": "nothing to change"})
    assert patch["bounds_stand"]["rmse"]["why"] == "right as it is"
    assert not patch.get("exec_patch_pending")


@pytest.mark.asyncio
async def test_a_value_said_to_be_right_with_only_a_comment_added_to_the_code_stands(tmp_path: Path) -> None:
    """Stored replies that said a value is right gave the code back with a comment on why (3 of 5): the program is the
    same, so the value stands."""
    eng = _engine(tmp_path)
    eng.config.engine.execute_replicates = 1
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    _, patch = await _reflect_with(eng, state, {
        "code": "# the scheme's true error at this step size, not a fault\nrmse = 1e6  # as it is\n",
        "values_stand": {"rmse": "right as it is"}, "patch_summary": "a comment only"})
    assert patch["bounds_stand"]["rmse"]["why"] == "right as it is"
    assert not patch.get("exec_patch_pending")


@pytest.mark.asyncio
async def test_a_value_that_stood_is_checked_again_when_later_code_gives_another_value(tmp_path: Path) -> None:
    """A stand is said of the value the code gave: a later change (another repair, an improve round, a redesign) that
    gives a worse value at the same place is a finding again, not hidden by the old claim."""
    eng = _engine(tmp_path)
    eng.config.engine.execute_replicates = 1
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    _, patch = await _reflect_with(eng, state, {"values_stand": {"rmse": "right as it is"}, "patch_summary": "right"})
    after = {**state, **patch}
    assert _assertion_violations(eng._in_force(after)) == []
    later = {**after, "result_json": {"rmse": 5e7}, "code": "rmse = 5e7"}
    assert [v.kind for v in _assertion_violations(eng._in_force(later))] == ["out_of_range"]


@pytest.mark.asyncio
async def test_a_value_that_stood_is_checked_again_when_changed_code_gives_the_same_value(tmp_path: Path) -> None:
    """Changed code that still gives the same number (another fault, the same output) is checked again: a stand holds
    for the code that gave the value. So is the same value against a bound a redesign made physical."""
    eng = _engine(tmp_path)
    eng.config.engine.execute_replicates = 1
    code = eng.quest_root / "code"
    code.mkdir(parents=True, exist_ok=True)
    (code / "simulate.py").write_text("rmse = 1e6\n", encoding="utf-8")
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    _, patch = await _reflect_with(eng, state, {"values_stand": {"rmse": "right as it is"}, "patch_summary": "right"})
    after = {**state, **patch}
    assert _assertion_violations(eng._in_force(after)) == []
    (code / "simulate.py").write_text("rmse = 1e6  # another computation, the same number\nx = 1\n", encoding="utf-8")
    assert [v.kind for v in _assertion_violations(eng._in_force(after))] == ["out_of_range"]
    (code / "simulate.py").write_text("rmse = 1e6\n", encoding="utf-8")
    narrower = {**after, "design": {"result_assertions": [{"path": "rmse", "min": 0, "max": 5, "unit": "", "reason": "z"}]}}
    assert [v.kind for v in _assertion_violations(eng._in_force(narrower))] == ["out_of_range"]


@pytest.mark.asyncio
async def test_a_stand_does_not_pass_a_bound_a_redesign_made_physical(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    eng.config.engine.execute_replicates = 1
    expected = {**RMSE_MAX, "protocol": {"metrics": [{"id": "rmse", "range": {"min": 0, "max": 10, "physical": False}}]}}
    state = {**_capped_state(), "design": expected, "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    _, patch = await _reflect_with(eng, state, {"values_stand": {"rmse": "right as it is"}, "patch_summary": "right"})
    after = {**state, **patch}
    assert after["bounds_stand"]["rmse"]["at"], "the value stood against the range the plan expected"
    assert _assertion_violations(eng._in_force(after)) == []
    # the same endpoints, now marked physical by a redesign
    physical = {**RMSE_MAX, "protocol": {"metrics": [{"id": "rmse", "range": {"min": 0, "max": 10, "physical": True}}]}}
    assert [v.kind for v in _assertion_violations(eng._in_force({**after, "design": physical}))] == ["out_of_range"]


@pytest.mark.asyncio
async def test_a_new_stand_beside_a_stand_record_of_another_shape_is_kept(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    eng.config.engine.execute_replicates = 1
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6",
             "bounds_stand": {"old": [], "older": {"why": "w", "at": [{"a": 1}, "kept=1.0"]}}}
    _, patch = await _reflect_with(eng, state, {"values_stand": {"rmse": "right as it is"}, "patch_summary": "right"})
    assert patch["bounds_stand"]["rmse"]["why"] == "right as it is"
    assert patch["bounds_stand"]["older"]["at"] == ["kept=1.0"] and "old" not in patch["bounds_stand"]


@pytest.mark.parametrize("record", [[], {"rmse": "right"}, {"rmse": {"why": "r", "at": [{"a": 1}, None]}},
                                    {"rmse": {"why": "r", "at": "rmse=1000000.0"}}])
def test_a_stand_record_of_another_shape_drops_no_finding(record: object) -> None:
    """A quest stored by an older FI, or a damaged record: the record is left out, every finding stays."""
    state = {"design": RMSE_MAX, "result_json": {"rmse": 1e6}, "code": "rmse = 1e6", "bounds_stand": record}
    assert [v.kind for v in _assertion_violations(state)] == ["out_of_range"]


def test_a_value_that_stands_is_still_a_violation_when_only_its_name_is_missing() -> None:
    state = {"design": RMSE_MAX, "result_json": {}, "bounds_stand": {"rmse": {"why": "right", "at": ["rmse=1000000.0"]}},
             "bounded_seen": ["rmse"]}
    assert [v.kind for v in _assertion_violations(state)] == ["missing"]


@pytest.mark.asyncio
async def test_repair_prompt_names_the_bound_and_forbids_the_cap(tmp_path: Path) -> None:
    """The model used to see rc=0 and nothing else, so it invented a bug."""
    state = {**_capped_state(), "result_json": {"rmse": 1e6}}
    prompt, patch = await _reflect_prompt(_engine(tmp_path), state)
    assert "IMPLAUSIBLE RESULT" in prompt
    assert "rmse = 1e+06 violates rmse must be [0, 10]" in prompt
    assert "NEVER clamp" in prompt and "remove that cap" not in prompt
    assert patch["exec_reflect_iter"] == 1


@pytest.mark.asyncio
async def test_out_of_range_prompt_names_the_bound_without_the_cap_note(
    tmp_path: Path,
) -> None:
    state = {**_capped_state(), "result_json": {"rmse": 1e6}, "code": "rmse = 1e6"}
    prompt, _ = await _reflect_prompt(_engine(tmp_path), state)
    assert "rmse = 1e+06 violates rmse must be [0, 10]" in prompt
    assert "remove that cap" not in prompt
    assert "sits exactly on a bound in several settings" not in prompt


@pytest.mark.asyncio
async def test_a_quantity_on_its_bound_in_several_settings_is_disclosed_and_not_repaired(
    tmp_path: Path,
) -> None:
    """Old code: the run went back to repair with a note on the trivial answer. An undeclared bound hit is a guess about
    the computation, so it is said in the paper's record and the code is not sent back."""
    from core.engine import _assertion_violations, _assertion_warnings

    state = {
        **_capped_state(),
        # One non-zero value, or the all-zero guard answers first.
        "result_json": {"by_h": {"0.1": {"rmse": 0.0}, "0.5": {"rmse": 0.0}, "1.0": {"rmse": 2.5}}},
        "code": "rmse = compute(h)",
    }
    assert _assertion_violations(state) == []
    (said,) = _assertion_warnings(state)
    assert said.kind == "at_bound" and "rmse equals its bound 0 in 2 settings" in said.disclosure()
    prompt, _ = await _reflect_prompt(_engine(tmp_path), state)
    assert "sits exactly on a bound in several settings" not in prompt
