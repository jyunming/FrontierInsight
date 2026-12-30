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


# `form` is read and never used; the result changes with the draw, and with w where the source says so
SIM_UNUSED = '''
import random

def run_trial(cell, trial, seed):
    form = cell["form"]
    return {"y": random.Random(seed).gauss(0.0, 1.0) * cell["w"]}
'''
GRID_NO_SIGN = {"form": ["a", "b"], "w": [0.5, 1.5, 2.5], "on": [True, False]}


@pytest.mark.parametrize("grid", [GRID, GRID_NO_SIGN])
def test_a_setting_that_is_read_and_never_used_is_found(tmp_path: Path, grid: dict[str, Any]) -> None:
    got = _check(_quest(tmp_path, SIM_UNUSED), grid)
    alike = {a["setting"]: a for a in got["alike"]}
    assert set(alike) == set(grid) - {"w", "k"} and got["pairs"] == []  # a setting of numbers is not asked
    assert alike["form"]["values"] == grid["form"] and alike["form"]["at"] == 6


@pytest.mark.parametrize("source", [
    SIM_DIFFERENT, SIM_CONSTANT, SIM_UNUSED.replace('cell["w"]', '(cell["w"] if form == "a" else 2.0)'),
    SIM_UNUSED.replace('cell["w"]', '(cell["w"] + (form == "b" and cell["w"] > 2))'),  # used at one setting only
    SIM_UNUSED.replace('cell["w"]', '(cell["w"] + (form == "b" and seed % 5 == 0))'),  # and for some draws only
])
def test_a_setting_that_changes_a_result_somewhere_or_results_that_never_change_say_nothing(tmp_path: Path, source: str) -> None:
    grid = GRID if '"k"' in source else {**GRID_NO_SIGN, "w": [float(i) for i in range(1, 11)]}
    assert "form" not in [a["setting"] for a in _check(_quest(tmp_path, source), grid)["alike"]]


def test_the_settings_tried_take_every_value_of_the_others() -> None:
    grid = {"rate": [0.1, 0.2, 0.3], "method": list("abcd"), "w": list(range(9))}
    found = so.settings_that_compare(grid, "rate")
    assert len(found) == so.CONFIRM and all(v == [0.1, 0.2, 0.3] for _c, v in found)
    assert {c["method"] for c, _v in found[:4]} == set("abcd") and {c["w"] for c, _v in found} == set(range(9))


def test_settings_of_sub_studies_are_used_where_the_setting_really_takes_both_values() -> None:
    from core.optimise_search import study_grid

    grid = study_grid({"grid": {"form": ["a", "b"], "w": [1, 2, 3], "k": [1, 2]}, "sub_studies": [
        {"name": "both", "vary": ["form", "w"], "hold": {"k": 1}}, {"name": "one", "vary": ["k"], "hold": {"form": "a", "w": 3}}]})
    cells = so.settings_that_compare(grid, "form")
    assert sorted((c["w"], c["k"]) for c, _v in cells) == [(1, 1), (2, 1), (3, 1)]


def _unused_gate(tmp_path: Path, comparisons: list[str], **state: Any) -> tuple[Any, Any]:
    from tests.test_disclosure import _engine

    eng = _engine(tmp_path)
    eng._draft_protocol = lambda state: {"grid": GRID_NO_SIGN}  # type: ignore[assignment]
    (tmp_path / "plan.md").write_text("# Plan\n\n## Method\nx\n", encoding="utf-8")
    (tmp_path / "code").mkdir(exist_ok=True)
    simulate = tmp_path / "code" / "simulate.py"
    simulate.write_text(SIM_UNUSED, encoding="utf-8")
    (tmp_path / small_run.RECORD).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / small_run.RECORD).write_text(json.dumps({"same_option": {"alike": [
        {"setting": "form", "values": ["a", "b"], "at": 6, "times": 20}]}}), encoding="utf-8")
    return eng, eng._unused_in_small_run({"design": {"comparisons": comparisons}, "iteration": 0, "exec_reflect_iter": 0, **state},
                                         simulate)


def test_a_compared_setting_that_changes_nothing_goes_back_once(tmp_path: Path) -> None:
    eng, sent = _unused_gate(tmp_path, ["form"])
    message = sent["exec_result"]["stderr_tail"]
    assert "with `form` at a and b" in message and "each of 20 times at 6 setting(s)" in message and "leave that setting's code as it is" in message
    assert _unused_gate(tmp_path, ["form"])[1] is None, "sent back once in a quest"
    assert "with `form` at a and b" in (tmp_path / "plan.md").read_text(encoding="utf-8")


def test_another_setting_that_changes_nothing_is_one_line_in_the_plan(tmp_path: Path) -> None:
    assert _unused_gate(tmp_path, [])[1] is None
    assert "with `form` at a and b" in (tmp_path / "plan.md").read_text(encoding="utf-8")
    other = tmp_path / "again"
    other.mkdir()
    assert _unused_gate(other, ["form"], iteration=1)[1] is None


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
    assert "same_option" not in small_run.read_record(root)
    eng._protocol_block = lambda state: {"grid": {"k": [1.0, 2.0]}}  # no label setting
    asyncio.run(so.disclose(eng, {}, sys.executable, {}, small_run.read_record(root)))
    assert _Ex.runs == 0


@pytest.mark.parametrize("form, found", [("0.5", ["form"]), ("float(cell['form'] == 'b')", []),
                                         ("0.5 + (cell['form'] == 'b' and seed % 23 == 0)", [])])
def test_a_study_of_one_setting_is_asked_with_many_draws(tmp_path: Path, form: str, found: list[str]) -> None:
    # read and never used, used by one option, used for one draw in 23
    source = ("import random\n\ndef run_trial(cell, trial, seed):\n    f = cell['form']\n"
              f"    return {{'y': random.Random(seed).gauss({form}, 1.0)}}\n")
    got = _check(_quest(tmp_path, source), {"form": ["a", "b", "c"]})["alike"]
    assert [a["setting"] for a in got] == found and (not found or (got[0]["times"], got[0]["at"]) == (so.TIMES, 1))


def test_a_setting_of_numbers_is_not_asked(tmp_path: Path) -> None:
    source = SIM_UNUSED.replace('cell["form"]', 'cell["level"]')
    assert _check(_quest(tmp_path, source), {"level": [0.1, 0.2], "w": [0.5, 1.5]})["alike"] == []


def test_a_study_of_very_many_settings_is_not_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(so, "MOST_LISTED", 17)
    assert so.settings_that_compare(GRID, "form") == [] and so.settings_that_compare(GRID_NO_SIGN, "form")
