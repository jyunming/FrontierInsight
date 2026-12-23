"""Two options of one setting that are one option (core/same_option.py): after FI's small run, the study's own trial
function is called through FI's harness with one seed at option A, at option B and at option B with a signed setting
negated; an option that is another only with the sign turned is said, and the analysis and the writer are told. Neutral
made-up studies, run for real through the harness."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from core import same_option as so
from core import small_run
from core.execution import VenvExecutor

# `c` is `a` seen with `k` negated; `b` and `d` are other computations. The result changes with k and with the draw.
SIM_ONE = '''
import random

def run_trial(cell, trial, seed):
    rng = random.Random(seed)
    m = rng.gauss(0.0, 1.0)
    form, k, w = cell["form"], cell["k"], cell["w"]
    if form == "a":
        y = k * m
    elif form == "c":
        y = -k * m
    elif form == "b":
        y = k * m + 0.5 * w
    else:
        y = (k * m) ** 2 + 1.0
    return {"y": y, "z": y * y}
'''
SIM_DIFFERENT = SIM_ONE.replace("y = -k * m", "y = 2.0 * k * m")
SIM_CONSTANT = SIM_ONE.replace("    return {\"y\": y, \"z\": y * y}", "    return {\"y\": 0.37}")
SIM_ZERO_ONE = SIM_ONE.replace("    return {\"y\": y, \"z\": y * y}", "    return {\"hit\": 1.0 if y == y else 0.0, \"miss\": 0.0}")
SIM_NEGATIVE_FAILS = SIM_ONE.replace("    form, k, w", "    if cell[\"k\"] < 0:\n        raise ValueError(\"k must not be negative\")\n    form, k, w")
GRID = {"form": ["a", "b", "c"], "k": [-2.0, 1.0, 3.0], "w": [0.5, 1.5]}
GRID_POSITIVE = {"form": ["a", "b", "c"], "k": [1.0, 2.0, 3.0], "w": [0.5, 1.5]}


class _Ex(VenvExecutor):
    runs = 0

    def python_path(self, root: Path) -> Path:
        return Path(sys.executable)

    async def execute(self, cmd: Any, **kw: Any) -> Any:
        type(self).runs += 1
        return await super().execute(cmd, **kw)


def _quest(tmp_path: Path, source: str) -> Path:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(source, encoding="utf-8")
    return root


def _check(root: Path, grid: dict[str, Any], **kw: Any) -> dict[str, Any]:
    return asyncio.run(so.check(_Ex(), sys.executable, root, "code/simulate.py", grid, deterministic=False,
                                budget_s=60.0, **kw))


def test_an_option_that_is_another_with_a_setting_negated_is_found(tmp_path: Path) -> None:
    got = _check(_quest(tmp_path, SIM_ONE), GRID)
    assert [(p["setting"], p["a"], p["b"], p["negated"]) for p in got["pairs"]] == [("form", "a", "c", ["k"])]
    assert got["pairs"][0]["at"] == 3 and got["not_tried"] == 0 and got["calls"] > 0
    line = so.says(got["pairs"][0])
    assert "`form` = c gives exactly what `form` = a gives when `k` has the opposite sign" in line
    assert "same random numbers, 3 settings" in line
    assert "it is a with the sign of `k` turned round, not a separate option" in line


def test_three_truly_different_options_give_nothing(tmp_path: Path) -> None:
    assert _check(_quest(tmp_path, SIM_DIFFERENT), GRID)["pairs"] == []


@pytest.mark.parametrize("source", [SIM_CONSTANT, SIM_ZERO_ONE])
def test_options_equal_only_because_nothing_was_computed_give_nothing(tmp_path: Path, source: str) -> None:
    # every option returns the same constant, or only 0 and 1: nothing that could tell them apart was computed
    assert _check(_quest(tmp_path, source), GRID)["pairs"] == []


def test_a_simulation_that_fails_for_negative_values_gives_nothing_and_no_error(tmp_path: Path) -> None:
    # c equals a only with k negated, which the simulation refuses: no evidence, and nothing raised
    got = _check(_quest(tmp_path, SIM_NEGATIVE_FAILS), GRID_POSITIVE)
    assert got["pairs"] == [] and got["calls"] > 0


SIM_SATURATED = '''
def run_trial(cell, trial, seed):
    return {"n_used": 10.0 * cell["w"], "reject": 0.0}
'''
SIM_SMALL_DIFFERENCE = '''
def run_trial(cell, trial, seed):
    k, turn = cell["k"], -1.0 if cell["form"] == "c" else 1.0
    return {"freq": turn * k + cell["w"], "gap": 1e-15 * cell["w"] * (3.0 if cell["form"] == "c" else 1.0)}
'''


@pytest.mark.parametrize("source", [SIM_SATURATED, SIM_SMALL_DIFFERENCE, SIM_ONE.replace("-k * m", "k * m")])
def test_options_that_agree_without_a_negation_or_differ_in_a_small_number_are_not_called_one(
        tmp_path: Path, source: str) -> None:
    # a saturated result beside a number the option does not touch; a very small number that is three times as large;
    # two options that agree as they are (nothing tells a saturated or unread option from a relabelled one)
    assert _check(_quest(tmp_path, source), GRID)["pairs"] == []


def test_a_grid_with_no_negative_value_still_shows_the_relation_and_says_it_is_one_of_sign(tmp_path: Path) -> None:
    got = _check(_quest(tmp_path, SIM_ONE), GRID_POSITIVE)
    assert [(p["a"], p["b"], p["negated"]) for p in got["pairs"]] == [("a", "c", ["k"])]


def test_no_time_left_says_nothing_and_counts_what_was_not_tried(tmp_path: Path) -> None:
    root = _quest(tmp_path, SIM_ONE)
    got = asyncio.run(so.check(_Ex(), sys.executable, root, "code/simulate.py", GRID, deterministic=False, budget_s=0.0))
    assert got["pairs"] == [] and got["calls"] == 0 and got["not_tried"] > 0


def test_the_turn_must_make_the_one_the_other_at_two_settings_and_wherever_it_changes_anything() -> None:
    a = [{"y": 0.4}, {"y": 0.9}, {"y": 0.2}]
    other, turned = [{"y": -0.4}, {"y": -0.9}, {"y": 0.7}], [{"y": 0.4}, {"y": 0.9}, None]
    assert so.pair_is_one(a, other, turned) == 2
    assert so.pair_is_one(a, other, [*turned[:2], {"y": 0.7}]) == 2  # the turn changes nothing there: it says nothing
    assert so.pair_is_one(a, other, [*turned[:2], {"y": 0.3}]) == 0  # it changes something there, into another number
    assert so.pair_is_one(a, [*other[:2], {"y": 0.2}], [*turned[:2], {"y": 0.3}]) == 0  # equal as they are, apart turned
    assert so.pair_is_one(a, [{"y": -0.4}, {"y": 0.9}, None], turned) == 0  # one setting only
    assert so.pair_is_one(a, [None, {"y": -0.9}, None], turned) == 0
    assert so.pair_is_one(a, other, [{"y": 0.4}, {"y": 0.9, "z": 1.0}, None]) == 0  # one returns more than the other


def test_a_number_too_large_for_a_float_is_no_setting_to_negate() -> None:
    assert so.signed_axes({"form": ["a", "b"], "k": [1.0, 10 ** 400], "w": [0.5]}, "form", set()) == ["w"]


def test_sizes_counts_and_the_plan_s_numerical_settings_are_not_negated() -> None:
    grid = {"form": ["a", "b"], "n": [100, 200], "k": [-1.0, 2.0], "dt": [0.01], "steps": [5, 50], "mode": ["x", "y"]}
    assert so.signed_axes(grid, "form", {"dt"}) == ["k", "steps"]
    assert so.variants(["k", "steps"]) == [("k",), ("steps",), ("k", "steps")]
    assert so.variants(["a", "b", "c", "d"])[-1] == ("d",)


def _engine(root: Path) -> Any:
    from tests.test_disclosure import _engine as make

    eng = make(root)
    eng.executor = _Ex()
    eng._trial_entries = {"run_trial"}
    eng._protocol_block = lambda state: {"grid": GRID}
    (root / "plan.md").write_text("# Plan\n\n## Checks already made\n\n- nothing yet\n", encoding="utf-8")
    (root / ".fi").mkdir(exist_ok=True)
    (root / ".fi" / "small_run.json").write_text(json.dumps({"key": "code-1", "crashed": False}), encoding="utf-8")
    return eng


def test_the_line_the_record_and_the_prompts_and_no_second_run(tmp_path: Path) -> None:
    root = _quest(tmp_path, SIM_ONE)
    eng = _engine(root)
    record = small_run.read_record(root)
    _Ex.runs = 0
    asyncio.run(so.disclose(eng, {}, sys.executable, {}, record))
    made = _Ex.runs
    kept = small_run.read_record(root)["same_option"]
    assert made > 0 and kept["key"] == "code-1" and len(kept["pairs"]) == 1
    assert "not a separate option" in (root / "plan.md").read_text(encoding="utf-8")
    # (f) the same code: the record is read back, no new run, no second line
    asyncio.run(so.disclose(eng, {}, sys.executable, {}, small_run.read_record(root)))
    assert _Ex.runs == made
    assert (root / "plan.md").read_text(encoding="utf-8").count("not a separate option") == 1
    # (e) the analysis and the writer are given the fact with the instruction to count one option
    fact = so.note(root)
    assert "count each such pair as ONE option" in fact and "is the effect of that sign" in fact
    assert fact in eng._run_checks_note()
    prompts: dict[str, str] = {}

    async def capture(prompt: str, *, node: str | None = None, **kw: Any) -> str:
        prompts.setdefault(node or "", prompt)
        return json.dumps({"summary": "ok", "key_findings": []}) if node == "analyze" else "# T\n\n## Results\n\nText.\n"

    eng._chat = capture  # type: ignore[assignment]
    asyncio.run(eng._node_analyze({"topic": "t", "iteration": 0, "result_json": {"y": 1.0}}))
    assert fact in prompts["analyze"]
    try:
        asyncio.run(eng._node_write({"topic": "t", "title": "t", "iteration": 0}))
    except Exception:  # noqa: BLE001 -- the writer's own checks may stop a bare state after the prompt was built
        pass
    assert fact in prompts["write"]


def test_a_search_study_and_a_crashed_small_run_are_left_alone(tmp_path: Path) -> None:
    root = _quest(tmp_path, SIM_ONE)
    eng = _engine(root)
    _Ex.runs = 0
    asyncio.run(so.disclose(eng, {}, sys.executable, {}, {"key": "k", "crashed": True}))
    eng._protocol_block = lambda state: {"grid": {"k": [1.0, 2.0]}}  # no label setting
    asyncio.run(so.disclose(eng, {}, sys.executable, {}, small_run.read_record(root)))
    assert _Ex.runs == 0 and "same_option" not in small_run.read_record(root)
