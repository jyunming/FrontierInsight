"""The speed goal of the improve loop (core/improve_speed.py, ``RunChecksMixin._speed_up``) and the two small switches of the
correctness loop (retry after a round not kept; a check that now meets its bar is better). A fake model answers; FI runs
the sample itself on this interpreter. No real model is called."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core import frozen_protocol as fp, improve, improve_speed as sp, plan
from core import run_estimate as est
from core import trial_runner as tr
from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, PausesConfig, ProviderConfig
from core.engine import Engine

SLOW = '''import numpy as np


def run_trial(cell, trial_id, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=2000)
    total = 0.0
    for v in x:
        total += v * v
    return {"mean_square": total / len(x), "scale": float(cell["s"])}
'''
FAST = ("    total = float(np.sum(x * x))\n")
LOOP = "    total = 0.0\n    for v in x:\n        total += v * v\n"
CHEAT = "    x = x[:200]\n    total = 0.0\n    for v in x:\n        total += v * v\n"
ANALYSIS = "print('RESULT_JSON: {}')\n"


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """The time FI measures for a sample comes from the test, not from the machine. The sample still runs for real (its
    numbers are what FI compares); only the seconds it reports are replaced, by a fixed cost worked out from the simulation's
    text: one unit and one more for every loop in it, so code with fewer loops is faster and code with more is slower, on
    a fast runner, a slow one or a busy one alike."""
    real = sp.run_sample

    async def run_sample(executor: Any, python: Any, quest_root: Any, module: str, *args: Any, **kw: Any) -> sp.Sample:
        out = await real(executor, python, quest_root, module, *args, **kw)
        if not out.failed:
            text = (Path(quest_root) / module).read_text(encoding="utf-8")
            cost = 0.01 * (1 + text.count("for "))
            out.seconds, out.times = cost, [cost] * max(1, len(out.times))
        return out

    real_time_one = est._time_one

    async def time_one(*args: Any, **kw: Any) -> Any:
        # A setting timed for the step is given a generous limit (the process start on a busy machine can pass the few
        # seconds the step's share leaves) and reports a fixed cost when it finished, so which settings the sample keeps
        # and the time each is allowed do not depend on how fast the machine ran it.
        kw["timeout_s"] = max(int(kw.get("timeout_s") or 0), 60)
        probe, why = await real_time_one(*args, **kw)
        if probe is not None and not probe.at_least:
            probe = dataclasses.replace(probe, seconds=0.5, fixed_s=None, per_trial_s=None)
        return probe, why

    monkeypatch.setattr(sp, "run_sample", run_sample)
    monkeypatch.setattr(est, "_time_one", time_one)


class _Model:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def chat(self, messages, **kw):  # noqa: ANN001
        self.prompts.append(messages[-1]["content"])
        assert messages[-1]["content"].startswith("# Make the Simulation Faster")
        return self.replies.pop(0) if self.replies else "{}"

    async def aclose(self) -> None:
        return None


def _edit(find: str, replace: str) -> str:
    return json.dumps({"file": "simulate.py", "find": find, "replace": replace, "why": "test"})


#: The same simulation, which also reports a number that is different on every run of the same code.
NOISY = SLOW.replace("import numpy as np\n", "import time\n\nimport numpy as np\n", 1).replace(
    '"scale": float(cell["s"])}', '"scale": float(cell["s"]), "elapsed": time.perf_counter()}')


def _engine(tmp_path: Path, rounds: int = 3, source: str = SLOW) -> Engine:
    cfg = Config(
        topic="sum of squares", title="speed", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, execute_replicates=1, pilot_run=False, improve_rounds=rounds),
        execution=ExecutionConfig(sandbox="venv", timeout_s=120, split_analysis=True),
        knowledge=KnowledgeConfig(enabled=False), output=OutputConfig(output_dir=tmp_path / "outputs"),
        pauses=PausesConfig(plan="off", papers=False, review="off"),
    )
    engine = Engine(cfg)
    root = engine.quest_root
    (root / "code").mkdir(parents=True, exist_ok=True)
    (root / "code" / "simulate.py").write_bytes(source.encode("utf-8"))
    (root / "code" / "experiment.py").write_bytes(ANALYSIS.encode("utf-8"))
    protocol = plan.normalize_protocol({"grid": {"s": [1, 2, 3]}, "runs_per_setting": 50, "oracles": [], "criteria": [],
                                        "metrics": [{"id": "ms", "kind": "mean", "estimand": "m", "unit": "run"}]})[0]
    fp.freeze(root, protocol, approved_by="human: test", source="plan.md")
    engine._trial_mode = True
    return engine


async def _speed(engine: Engine, model: _Model, seconds: float = 10.0) -> dict[str, Any]:
    """The speed-up on a study FI estimates at ``seconds`` (unpadded) for 10 s allowed: too slow to fit. A long one
    (``seconds`` in hours) lets the rounds go on, since a round then costs far less than a tenth of the study."""
    engine._client = model
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=False)
    grid = {"s": [1, 2, 3]}
    big = SimpleNamespace(seconds=seconds)
    return await engine._speed_up({}, runner, engine.executor.python_path(root), None, grid, 50, {}, {}, big, 10.0)


def test_the_sample_must_return_the_same_numbers_and_take_clearly_less_time() -> None:
    a = sp.Sample(seconds=1.0, values={"k": [{"x": 1.0, "n": {"y": 2.0}}]})
    same = sp.Sample(seconds=0.5, values={"k": [{"x": 1.0 + 1e-12, "n": {"y": 2.0}}]})
    off = sp.Sample(seconds=0.5, values={"k": [{"x": 1.001, "n": {"y": 2.0}}]})
    gone = sp.Sample(seconds=0.5, values={"k": [{"x": 1.0}]})
    assert sp.disagreements(a, same) == []
    assert len(sp.disagreements(a, off)) == 1 and "x" in sp.disagreements(a, off)[0]
    assert sp.disagreements(a, gone) and "only in one" in sp.disagreements(a, gone)[0]
    assert sp.fast_enough(1.0, 0.7) and not sp.fast_enough(0.0, 0.0)


def test_a_number_that_differs_only_at_rounding_level_is_the_same_number_and_a_larger_change_is_not() -> None:
    """A speed-up that only adds the same terms in another order (a vectorised sum, a matrix product regrouped) moved
    stored results by 1e-8 of their value and was rejected by the nine-digit rule, so a real speed-up was lost. A
    difference within a millionth of how much that number varies over the unchanged code's sample is now the same
    number; any larger change, a not-a-number or an infinity still is not."""
    a = sp.Sample(values={"s=1": [{"x": 1.0}], "s=2": [{"x": 5.0}], "s=3": [{"x": 11.0}]})  # x varies by 10

    def moved(**values: float) -> sp.Sample:
        return sp.Sample(values={key: [{"x": values.get(key.replace("=", ""), row[0]["x"])}]
                                 for key, row in a.values.items()})

    reordered = sp.Sample(values={k: [{"x": r[0]["x"] * (1 + 1e-8)}] for k, r in a.values.items()})
    assert sp.disagreements(a, reordered) == []
    same = sp.compare(a, reordered)
    assert same.bad == [] and same.rounded == 3 and 1e-8 < same.largest < 1.2e-8
    assert same.note() == "3 number(s) differ only by rounding, by at most 1e-08 of how much each varies over the sample"
    assert sp.compare(a, a).note() == ""
    # a hundred-thousandth of the range is a change, as are a not-a-number, an infinity and a garbage value
    for wrong in (moved(s2=5.0 + 1e-4), moved(s2=float("nan")), moved(s2=float("inf")), moved(s2=3.6e14)):
        assert len(sp.disagreements(a, wrong)) == 1, wrong.values
    # one setting: the number does not vary there, so only nine digits count, unless another sample of the unchanged
    # code says how much it varies (the check on a setting of the plan, after a sample of coarser copies)
    one, one_moved = sp.Sample(values={"s=2": [{"x": 5.0}]}), sp.Sample(values={"s=2": [{"x": 5.0 + 5e-8}]})
    assert sp.disagreements(one, one_moved) and sp.disagreements(one, one_moved, reference=(a,)) == []
    # one huge value of a number in the unchanged code's sample (a stand-in for "no answer") does not widen its range so
    # far that a real change at another setting fits in a millionth of it: the number itself bounds rounding level too
    with_huge = sp.Sample(values={**a.values, "s=4": [{"x": 1e14}]})
    assert sp.disagreements(with_huge, sp.Sample(values={**moved(s2=5.0 + 1e-4).values, "s=4": [{"x": 1e14}]}))
    assert sp.disagreements(with_huge, sp.Sample(values={**reordered.values, "s=4": [{"x": 1e14}]})) == []
    # a number that moves at all between two runs of the same code is still left out of the comparison, as before
    assert sp.varying(a, reordered) == {("s=1", 0, "/x"), ("s=2", 0, "/x"), ("s=3", 0, "/x")}


@pytest.mark.asyncio
async def test_a_faster_edit_whose_numbers_differ_only_by_rounding_is_kept_and_says_so(tmp_path: Path, fake_clock: None) -> None:
    engine = _engine(tmp_path, rounds=1)
    rounded = "    total = float(np.sum(x * x)) * (1.0 + 1e-8)\n"  # what a reordered sum does to a result, made certain
    out = await _speed(engine, _Model([_edit(LOOP, rounded)]), seconds=10_000.0)
    entry = out["rounds"][0]
    assert entry["outcome"] == "kept", entry
    assert "with the same numbers (" in entry["reason"] and "differ only by rounding" in entry["reason"]
    assert entry["rounding"]["numbers"] > 0 and entry["rounding"]["largest_share"] < sp.ROUNDING
    assert "differ only by rounding" in (engine.quest_root / "code" / "CHANGELOG.md").read_text(encoding="utf-8")


def test_a_change_is_kept_when_it_saves_a_tenth_and_more_than_two_runs_of_the_same_code_differ() -> None:
    """The step kept a change only at a quarter less time, so a study that a change made 15% faster ran at its old speed.
    The rule is now a tenth, and more than the noise FI measured: the two samples of the unchanged code."""
    assert sp.fast_enough(1.0, 0.85) and sp.fast_enough(1.0, 0.89)
    assert not sp.fast_enough(1.0, 0.95)
    # a saving of 0.15 s is not a saving when two runs of the same code already differ by 0.2 s
    assert not sp.fast_enough(1.0, 0.85, 0.2) and sp.fast_enough(1.0, 0.85, 0.1)


def test_a_study_is_sped_up_when_fi_expects_it_to_take_ten_minutes_or_more_whether_it_fits_or_not() -> None:
    """A study that fit its time but took hours was never sped up: the step ran only when FI's estimate said it would not
    fit. The gate is now the padded whole-study estimate alone."""
    assert sp.worth_speeding_up(600.0) and sp.worth_speeding_up(5 * 3600.0)
    assert not sp.worth_speeding_up(599.0) and not sp.worth_speeding_up(None)
    # a study that does not fit is sped up before it is cut, however short
    assert sp.worth_speeding_up(30.0, fits=False) and not sp.worth_speeding_up(30.0, fits=True)
    assert sp.not_worth_it_line(300.0) == ("The study fits and is expected to take about 5 minutes, under 10 minutes, so FI "
                                           "does not try to make the simulation faster.")


@pytest.mark.asyncio
async def test_a_change_that_alters_a_number_is_not_kept_and_one_that_keeps_them_and_is_faster_is_kept(tmp_path: Path, fake_clock: None) -> None:
    engine = _engine(tmp_path)
    model = _Model([_edit(LOOP, CHEAT), _edit(LOOP, FAST)])
    out = await _speed(engine, model, seconds=10_000.0)
    text = (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")
    assert out["rounds"][0]["outcome"] == "not kept" and "value(s) of the sample changed" in out["rounds"][0]["reason"]
    # a change not kept does not end the step: the model is asked again, with the reason
    assert out["rounds"][1]["outcome"] == "kept" and out["kept"] is True and out["calls"] >= 2
    assert "value(s) of the sample changed" in model.prompts[1]
    assert "np.sum(x * x)" in text and "x[:200]" not in text
    assert out["speedup"] > 1.5


def test_numbers_left_out_are_exactly_the_ones_named_and_another_change_still_counts() -> None:
    a = sp.Sample(seconds=1.0, values={"k": [{"x": 1.0, "t": 5.0}, {"x": 1.0, "t": 6.0}]})
    b = sp.Sample(seconds=1.0, values={"k": [{"x": 1.0, "t": 7.0}, {"x": 1.5, "t": 8.0}]})
    both = {("k", 0, "/t"), ("k", 1, "/t")}
    assert len(sp.disagreements(a, b)) == 3
    assert sp.disagreements(a, b, ignore=both) == ["k trial 1 /x: 1 -> 1.5"]
    assert sp.varying(a, b) == both | {("k", 1, "/x")}
    assert sp.varying(a, a) == set() and sp.count_numbers(a) == 4


@pytest.mark.asyncio
async def test_a_number_that_changes_between_two_runs_of_the_same_code_does_not_stop_a_faster_edit_being_kept(tmp_path: Path, fake_clock: None) -> None:
    engine = _engine(tmp_path, source=NOISY)
    out = await _speed(engine, _Model([_edit(LOOP, FAST)]))
    assert out["rounds"][0]["outcome"] == "kept" and out["kept"] is True
    assert out["varying"] and all("elapsed" in v for v in out["varying"])
    assert "np.sum(x * x)" in (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_an_edit_that_changes_a_real_result_is_not_kept_though_a_varying_number_is_left_out(tmp_path: Path, fake_clock: None) -> None:
    engine = _engine(tmp_path, rounds=1, source=NOISY)
    out = await _speed(engine, _Model([_edit(LOOP, CHEAT)]))
    assert out["kept"] is False and out["rounds"][0]["outcome"] == "not kept"
    assert "mean_square" in out["rounds"][0]["reason"] and "elapsed" not in out["rounds"][0]["reason"]
    assert (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == NOISY


@pytest.mark.asyncio
async def test_a_change_that_is_not_faster_is_put_back(fake_clock: None, tmp_path: Path) -> None:
    # The change does the same sum three more times and throws it away: the same numbers, clearly slower. (A change that
    # does nothing at all can come out faster by chance on a loaded machine, so it does not test this reliably.)
    engine = _engine(tmp_path, rounds=1)
    slower = LOOP + "    for _ in range(3):\n        sum(v * v for v in x)\n"
    out = await _speed(engine, _Model([_edit(LOOP, slower)]))
    assert out["kept"] is False and out["rounds"][0]["outcome"] == "not kept"
    assert "not faster" in out["rounds"][0]["reason"], out["rounds"][0]
    assert (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == SLOW


# ---- the speed is judged on repeated, alternating timings, never on one pair (fixed fake timings, not the machine's) ----

#: A rewrite of the loop that computes the same numbers at the same speed (what a model may offer that changes nothing).
SAME_SUM = "total = total + v * v"
SAME = "    total = 0.0\n    for v in x:\n        " + SAME_SUM + "\n"
#: The unchanged code's four timings (a busy machine: they spread by a tenth) and a change that does nothing, whose
#: timings come from the same spread: its first look can pass by chance, its repeats do not stay below the old ones beside them.
BUSY_OLD = [1.0, 1.1, 0.95, 1.05]
DO_NOTHING = [0.85, 1.0, 0.9, 1.05]
REAL_GAIN = [0.70, 0.75, 0.68, 0.72]


def test_a_gain_inside_the_spread_of_the_repeats_is_not_a_gain_and_a_real_one_is() -> None:
    assert not sp.clearly_faster(BUSY_OLD, DO_NOTHING)
    assert sp.clearly_faster(BUSY_OLD, REAL_GAIN)
    # every new time under every old time, but the medians differ by less than a tenth: not kept
    assert not sp.clearly_faster([1.0, 1.02, 1.01, 1.03], [0.97, 0.98, 0.96, 0.99])
    # the medians differ by a third, but one run of the new version is slower than the old one's just before it: not kept
    assert not sp.clearly_faster([1.0, 1.1, 1.05, 1.02], [0.6, 0.62, 0.61, 1.03])
    # the machine got busy half way: each new run beats the old ones beside it, though the slowest new one is above the fastest old one
    assert sp.clearly_faster([514.4, 475.6, 808.8, 893.7], [317.6, 384.4, 516.0, 444.3])
    # too few timings to judge
    assert not sp.clearly_faster([1.0], [0.5]) and not sp.clearly_faster([], [])


@pytest.mark.asyncio
async def test_the_two_versions_are_timed_alternately_and_a_run_that_fails_ends_the_timing() -> None:
    order: list[str] = []

    def timer(name: str, seconds: list[float], fail_at: int | None = None):
        async def call() -> sp.Sample:
            order.append(name)
            n = order.count(name)
            return sp.Sample(seconds=seconds[n - 1], failed="boom" if fail_at == n else "")
        return call

    said: list[str] = []
    old_t, new_t, why = await sp.alternate(timer("old", BUSY_OLD), timer("new", REAL_GAIN), pairs=4, say=said.append)
    assert len(said) == 8 and said[0].startswith("timing 1 of 8: the old version took") and "the new version" in said[-1]
    assert order == ["old", "new"] * 4 and old_t == BUSY_OLD and new_t == REAL_GAIN and why == ""
    order.clear()
    old_t, new_t, why = await sp.alternate(timer("old", BUSY_OLD), timer("new", REAL_GAIN, fail_at=2), pairs=4)
    assert why == "boom" and order == ["old", "new", "old", "new"] and len(new_t) == 1


def _scripted(monkeypatch: pytest.MonkeyPatch, engine: Engine, old: list[float], new: list[float],
              marker: str = SAME_SUM) -> list[str]:
    """Replace the timing by fixed numbers: each run of the sample takes the next ``repeats`` numbers of the version whose
    code is on disk (the one with ``marker`` in simulate.py is the new one). Returns the order of versions timed."""
    queues = {"old": list(old), "new": list(new)}
    seen: list[str] = []

    async def fake(executor, python, quest_root, module, cells, *, repeats: int = sp.REPEATS, **kw):  # noqa: ANN001
        which = "new" if marker in (Path(quest_root) / "code" / "simulate.py").read_text(encoding="utf-8") else "old"
        (Path(quest_root) / tr.HARNESS_PATH).write_text(tr.HARNESS_SOURCE, encoding="utf-8")  # the breakdown step needs it
        times = [queues[which].pop(0) for _ in range(repeats)]
        seen.append(which)
        return sp.Sample(seconds=min(times), times=times, wall_s=0.01,
                         values={tr.cell_key(c): [{"x": 1.0}] for c in cells})

    monkeypatch.setattr(sp, "run_sample", fake)
    return seen


async def _one_round(engine: Engine, replace: str) -> dict[str, Any]:
    return await _speed(engine, _Model([_edit(LOOP, replace)]), seconds=10_000.0)


@pytest.mark.asyncio
async def test_a_change_that_does_nothing_is_put_back_though_its_first_timing_looks_faster(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a busy machine the first look (the least of two runs of each) can show a do-nothing change a tenth faster and
    beyond the gap between two runs of the same code; of the repeats, old and new alternating, one is not below the old
    timings beside it."""
    engine = _engine(tmp_path, rounds=1)
    # first look: old 1.0 / 0.95 (two samples of the unchanged code, noise 0.05); new 0.85: a saving of 0.10 beyond the noise
    seen = _scripted(monkeypatch, engine, old=[1.0, 1.1, 1.05, 0.95] + BUSY_OLD, new=[0.85, 0.9] + DO_NOTHING)
    assert sp.fast_enough(0.95, 0.85, 0.05)  # the old rule alone keeps it
    out = await _one_round(engine, SAME)
    assert out["kept"] is False and out["rounds"][0]["outcome"] == "not kept"
    assert "not faster" in out["rounds"][0]["reason"] and out["rounds"][0]["repeats_new"] == DO_NOTHING
    assert seen[-8:] == ["old", "new"] * 4
    assert (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == SLOW


@pytest.mark.asyncio
async def test_a_change_that_is_a_third_faster_in_every_repeat_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine(tmp_path, rounds=1)
    _scripted(monkeypatch, engine, old=[1.0, 1.1, 1.05, 0.95] + BUSY_OLD, new=[0.7, 0.75] + REAL_GAIN)
    out = await _one_round(engine, SAME)
    assert out["kept"] is True and out["rounds"][0]["outcome"] == "kept"
    assert out["rounds"][0]["repeats_old"] == BUSY_OLD and out["rounds"][0]["repeats_new"] == REAL_GAIN
    assert SAME_SUM in (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


def _confirm_setup(tmp_path: Path, run) -> tuple[Path, dict[str, str], dict[str, str], sp.Sample]:  # noqa: ANN001
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    old, new = {"simulate.py": "A = 1" + chr(10)}, {"simulate.py": "A = 2" + chr(10)}
    improve.restore(root, new)
    after = sp.Sample(seconds=0.7, times=[0.7, 0.75], wall_s=1.0, values={"k": [{"x": 1.0}]})
    return root, old, new, after


@pytest.mark.asyncio
async def test_a_repeat_that_returns_other_numbers_or_touches_a_guarded_file_or_raises_is_not_kept(tmp_path: Path) -> None:
    def runner(second_x: float = 1.0, boom: bool = False):
        calls: list[int] = []

        async def sample(repeats: int = 1) -> sp.Sample:
            calls.append(1)
            if boom and len(calls) == 3:
                raise OSError("disk")
            new = "A = 2" in (root / "code" / "simulate.py").read_text(encoding="utf-8")
            x = second_x if new and len(calls) > 2 else 1.0
            t = REAL_GAIN[(len(calls) - 1) // 2] if new else BUSY_OLD[(len(calls) - 1) // 2]
            return sp.Sample(seconds=t, times=[t], wall_s=0.1, values={"k": [{"x": x}]})
        return sample

    root, old, new, after = _confirm_setup(tmp_path, None)
    # a number that is not the same in a repeat of the new code (a result that depends on what ran before)
    entry: dict[str, Any] = {}
    assert not await sp.confirm(root, old, new, runner(second_x=2.0), entry, after, 1e6)
    assert entry["outcome"] == "not kept" and "changed" in entry["reason"]
    # the same repeats with the numbers equal are kept
    entry = {}
    assert await sp.confirm(root, old, new, runner(), entry, after, 1e6) and entry["repeats_new"] == REAL_GAIN
    # a repeated run that changed a file FI judges the code by
    entry = {}
    assert not await sp.confirm(root, old, new, runner(), entry, after, 1e6, guards_touched=lambda: ["needs/FROZEN_PROTOCOL.json"])
    assert entry["outcome"] == "aborted" and entry["touched"] == ["needs/FROZEN_PROTOCOL.json"]
    # a run that raises leaves the code as the version that was kept
    improve.restore(root, new)
    with pytest.raises(OSError):
        await sp.confirm(root, old, new, runner(boom=True), {}, after, 1e6)
    assert (root / "code" / "simulate.py").read_text(encoding="utf-8") == old["simulate.py"]


@pytest.mark.asyncio
async def test_the_repeats_are_held_to_the_unchanged_code_and_their_rounding_is_recorded(tmp_path: Path) -> None:
    """The repeats of the new code were compared with its own first run, and how much a number varies was taken from it;
    what they differed by at rounding level was never recorded. They are now held to the unchanged code's sample, and the
    first comparison's record takes the most numbers and the largest share any repeat showed."""
    unchanged = sp.Sample(values={"s=1": [{"x": 1.0}], "s=2": [{"x": 5.0}], "s=3": [{"x": 11.0}]})

    def runner(factor: float):
        calls: list[int] = []

        async def sample(repeats: int = 1) -> sp.Sample:
            calls.append(1)
            new = "A = 2" in (root / "code" / "simulate.py").read_text(encoding="utf-8")
            t = REAL_GAIN[(len(calls) - 1) // 2] if new else BUSY_OLD[(len(calls) - 1) // 2]
            values = {k: [{"x": r[0]["x"] * (factor if new else 1.0)}] for k, r in unchanged.values.items()}
            return sp.Sample(seconds=t, times=[t], wall_s=0.1, values=values)
        return sample

    root, old, new, _after = _confirm_setup(tmp_path, None)
    after = sp.Sample(seconds=0.7, times=[0.7, 0.75], wall_s=1.0, values=unchanged.values)
    seen = sp.compare(unchanged, after)
    assert seen.rounded == 0
    assert await sp.confirm(root, old, new, runner(1 + 1e-8), {}, after, 1e6, unchanged=unchanged, seen=seen)
    assert seen.rounded == 3 and 1e-8 < seen.largest < 1.2e-8
    # repeats that drift past rounding level from the unchanged code are a changed number
    entry: dict[str, Any] = {}
    assert not await sp.confirm(root, old, new, runner(1 + 1e-5), entry, after, 1e6, unchanged=unchanged)
    assert entry["outcome"] == "not kept" and "changed" in entry["reason"]


def test_whole_numbers_yes_no_values_texts_and_infinities_are_compared_exactly() -> None:
    """A whole number was turned into a float and allowed nine digits (1000000000 -> 1000000001 passed), and a yes/no
    value or a text was never compared at all (False -> True passed). A number that became infinite, or an infinity that
    changed sign, passed too, while an unchanged infinity was flagged. Only two floats may now differ, at rounding level;
    every other value is the same only when it is equal."""
    inf, nan = float("inf"), float("nan")

    def judged(values: list[Any], first: Any) -> bool:
        rows = {f"s={i}": [{"v": v}] for i, v in enumerate(values)}
        moved = {**rows, "s=0": [{"v": first}]}
        return not sp.disagreements(sp.Sample(values=rows), sp.Sample(values=moved))

    assert not judged([1_000_000_000, 999_000_000, 1_001_000_000], 1_000_000_001)
    assert not judged([False, True, False], True) and not judged(["control", "control"], "treated")
    assert not judged([1, 2], True) and not judged(["1", 2], 1)  # a yes/no is not a 1, a text is not a number
    assert judged([3, 2], 3.0) and judged([True, False], True) and judged(["a", "b"], "a")
    assert judged([inf, 1.0, 2.0], inf) and judged([nan, 1.0, 2.0], nan)
    for before, after in ((5.0, inf), (inf, 5.0), (-inf, inf), (5.0, nan), (nan, 5.0)):
        assert not judged([before, 1.0, 9.0], after), (before, after)
    # a text in a row counts as one of the sample's values
    assert sp.count_numbers(sp.Sample(values={"k": [{"v": 1.0, "label": "a", "ok": True}]})) == 3


def test_a_sample_of_only_texts_and_yes_no_values_is_counted_and_compared_value_by_value() -> None:
    """A simulation whose outputs are all texts or yes/no values: every one is a value of the sample (counted, and left
    out only when it changes between two runs of the unchanged code), and a change to any of them is a changed value."""
    a = sp.Sample(values={"s=1": [{"label": "control", "ok": True}], "s=2": [{"label": "treated", "ok": False}]})
    again = sp.Sample(values={"s=1": [{"label": "control", "ok": True}], "s=2": [{"label": "other", "ok": False}]})
    flipped = sp.Sample(values={"s=1": [{"label": "control", "ok": False}], "s=2": [{"label": "treated", "ok": False}]})
    assert sp.count_numbers(a) == 4
    assert sp.varying(a, again) == {("s=2", 0, "/label")} and sp.varying(a, a) == set()
    assert sp.disagreements(a, flipped) == ["s=1 trial 0 /ok: True -> False"]
    assert sp.disagreements(a, flipped, ignore=sp.varying(a, again)) == ["s=1 trial 0 /ok: True -> False"]


def test_the_repeats_are_skipped_when_they_would_cost_more_than_the_change_saves() -> None:
    # four runs of each version, 300 s each, against a saving of 1000 s on the study: judged on the first look, as before
    assert not sp.can_afford_repeats(300.0, 300.0, 1000.0) and sp.can_afford_repeats(300.0, 300.0, 2400.0)
    # the old version is slower, so its runs count too: 4 * (1 + 10) = 44 s against 20 s saved
    assert not sp.can_afford_repeats(1.0, 10.0, 20.0) and sp.can_afford_repeats(0.5, 0.5, 10.0)


def _row(name: str, value: float, met: bool, *, target: float = 0.0, tolerance: float = 1e-3, **more: Any) -> dict[str, Any]:
    return {"name": name, "value": value, "met": met, "direction": "lower", "target": target, "tolerance": tolerance,
            "counts": True, **more}


def test_a_check_that_now_meets_its_bar_is_better_however_small_the_step() -> None:
    before = [_row("c", 1.1e-16, False, tolerance=1e-12)]
    after = [_row("c", 0.0, True, tolerance=1e-12)]
    assert improve.compare(before, after)[0]["change"] == "better"
    assert improve.compare(after, before)[0]["change"] == "worse"  # and one that stops meeting it is still worse
    assert improve.verdict(improve.compare(before, after))["best"] is True


def test_the_loop_does_not_start_for_a_flagged_check_or_one_already_within_its_tolerance() -> None:
    flagged = _row("a", 0.0, False, why=improve.FLAGGED_WHY + " that the code is flagged (x)")
    noise = _row("b", 0.0012, False, tolerance=0.0025)
    assert improve.only_noise([flagged]) and improve.only_noise([noise]) and improve.only_noise([flagged, noise])
    # a check that fails by more than its tolerance, one with no bar, or a mix that holds one of them, still starts it
    assert improve.only_noise([_row("c", 0.5, False)]) == ""
    assert improve.only_noise([noise, _row("c", 0.5, False)]) == ""
    assert improve.only_noise([{**_row("d", 3.0, False), "target": None}]) == ""
    assert improve.only_noise([_row("e", 0.0, True)]) == ""
    assert improve.only_noise([_row("f", 5.0, False, direction="higher", target=5.001, tolerance=0.01)])


SECOND = """def loop_count(p):
    return sum(1 for x in p if x < 0.5)


def run_trial(cell, trial_id, seed):
    p = [0.1, 0.9]
    out = {}
    out["R"] = len([x for x in p if x < 0.5])
    out["R_loop"] = float(loop_count(p))
    return out
"""


def test_a_speed_up_may_not_make_an_independent_check_read_the_other_side() -> None:
    oracle = {"name": "agree", "kind": "second_implementation", "expected": 0, "case": {"m": 20},
              "measure": "abs(R - R_loop)"}
    expected, measures, settings = improve.guards({}, [oracle], [], set())
    assert {"R", "R_loop"} <= measures and settings == {"m": [20]}
    files = {"simulate.py": SECOND}
    bend = improve.Edit(file="simulate.py", find='out["R_loop"] = float(loop_count(p))',
                        replace='out["R_loop"] = float(out["R"])', why="faster")
    new, why = improve.check_edit(files, bend, ["simulate.py"], tried=set(), expected=expected, measures=measures,
                                  settings=settings)
    assert new is None and "worked out where the simulation returns it" in why
    honest = improve.Edit(file="simulate.py", find="    return sum(1 for x in p if x < 0.5)",
                          replace="    return len([x for x in p if x < 0.5])", why="faster")
    new, why = improve.check_edit(files, honest, ["simulate.py"], tried=set(), expected=expected, measures=measures,
                                  settings=settings)
    assert new is not None, why


def test_estimate_module_still_exposes_what_the_speed_loop_uses() -> None:
    assert callable(est.probe_cells) and callable(est.plain_duration) and est.SAFETY > 1


@pytest.mark.asyncio
async def test_a_quest_whose_unmet_check_is_inside_its_own_tolerance_makes_no_change_and_says_why(tmp_path: Path) -> None:
    from tests import test_improve as ti

    noisy = {**ti.C_ERR, "tolerance": 0.05}  # Euler's error at dt=0.1 is about 0.018: not met, but inside 0.05 of the bar
    engine, model = await ti._quest(tmp_path, [ti._edit(ti.FIRST_ORDER, ti.RK4)], criteria=[noisy])
    out = await engine._node_improve(dict(ti.STATE))
    assert out == {"improve_rerun": False} and model.prompts == []
    assert "already within its own tolerance of its bar" in ti._log(engine)
    assert ti.FIRST_ORDER in (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


def _probe(cell: dict, seconds: float, at_least: bool = False, axis: Any = "s") -> est.Probe:
    return est.Probe(axis, 0, dict(cell), seconds, at_least)


def test_the_sample_takes_only_settings_the_timing_saw_finish_and_fits_the_time_for_timing() -> None:
    """A live quest's speed step gave every sampled setting the whole study's limit (8 h), including the base setting the
    timing had not seen finish: one setting of the sample ran for half an hour and the step could take hours."""
    cells = [{"s": 2}, {"s": 1}, {"s": 3}]
    probes = [_probe({"s": 2}, 1000.0, at_least=True, axis=None), _probe({"s": 1}, 2.0), _probe({"s": 3}, 500.0)]
    kept, timeouts, why = sp.bounded_sample(cells, probes, runs=50, deterministic=False, budget_s=600.0, samples=4)
    # the base did not finish when timed (left out); s=3 costs 12/50 * 500 = 120 s, over 600 / 4 samples / 2 repeats
    assert kept == [{"s": 1}]
    assert why == ("2 of the sample's 3 settings are left out (FI's timing did not see 1 finish; 1 would not fit in "
                   "the time left for timing)")
    assert timeouts == {tr.cell_key({"s": 1}): 60}  # three times its 0.48 s, at least a minute
    # a setting the timing never ran is not costed as another one (the step times it first, untimed_cells)
    more, more_t, more_why = sp.bounded_sample([{"s": 1}, {"s": 9}], [_probe({"s": 1}, 50.0, axis=None)], runs=50,
                                        deterministic=False, budget_s=10_000.0, samples=1)
    assert more == [{"s": 1}] and tr.cell_key({"s": 9}) not in more_t and "did not see 1 finish" in more_why
    assert sp.untimed_cells([{"s": 1}, {"s": 9}], [_probe({"s": 1}, 50.0, axis=None)]) == [{"s": 9}]
    # nothing fits, or nothing finished: the step is skipped and says why
    none, _, why = sp.bounded_sample(cells, probes, runs=50, deterministic=False, budget_s=1.0, samples=4)
    assert none == [] and "more than the" in why
    unseen, _, why = sp.bounded_sample(cells, [_probe({"s": 2}, 9.0, at_least=True, axis=None)], runs=50,
                                       deterministic=False, budget_s=600.0, samples=4)
    assert unseen == [] and "did not see any of the sample's settings finish" in why


@pytest.mark.asyncio
async def test_a_setting_the_timing_could_not_finish_is_not_sampled(tmp_path: Path) -> None:
    import time

    engine = _engine(tmp_path, rounds=1)
    slow = SLOW.replace("    rng = np.random.default_rng(seed)\n",
                        "    rng = np.random.default_rng(seed)\n    if cell['s'] == 2:\n        import time; time.sleep(60)\n")
    (engine.quest_root / "code" / "simulate.py").write_bytes(slow.encode("utf-8"))
    engine._client = _Model(["{}"])  # no edit: only the sample before any change runs (a kept edit times the study again)
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=False)
    probes = [_probe({"s": 2}, 300.0, at_least=True, axis=None), _probe({"s": 1}, 1.0), _probe({"s": 3}, 1.0)]
    started = time.monotonic()
    record = await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"s": [1, 2, 3]}, 50, {}, {},
                                    SimpleNamespace(seconds=10.0), 10.0, budget_s=600.0, probes=probes)
    assert time.monotonic() - started < 50, "the setting that sleeps a minute was sampled"
    assert record["rounds"] and record["rounds"][0]["outcome"] == "refused"  # the sample ran, and the model was asked


@pytest.mark.asyncio
async def test_the_model_is_shown_where_the_time_goes_measured_by_fi(tmp_path: Path) -> None:
    """The model guessed from the code where a simulation spends its time; a real one spent nine tenths of it in one
    function called a hundred thousand times. FI measures it and shows the costliest functions with their call counts."""
    engine = _engine(tmp_path)
    model = _Model([_edit(LOOP, FAST)])
    out = await _speed(engine, model)
    assert out["profiled"] is True
    shown = model.prompts[0]
    assert "Where the time goes, measured by FI" in shown
    assert re.search(r"run_trial \(simulate\.py:\d+\): [\d.]+ s of its own \(\d+% of the setting\), called \d+ times", shown)


@pytest.mark.asyncio
async def test_a_refused_change_is_kept_with_its_refusal(tmp_path: Path) -> None:
    """A guard refused a real speed-up and only its reason was kept, so whether the refusal was right could not be judged."""
    engine = _engine(tmp_path)
    out = await _speed(engine, _Model([_edit("this text is not in the file", "x")]))
    entry = out["rounds"][0]
    assert entry["outcome"] == "refused" and "this text is not in the file" in entry["diff"]
    assert entry["file"] == "simulate.py"


@pytest.mark.asyncio
async def test_an_answer_that_cannot_be_read_is_kept_with_its_refusal(tmp_path: Path) -> None:
    """A live answer that rewrote a whole function was refused as "not the JSON object asked for", and nothing of it was
    kept: whether the answer or the reading was at fault could not be judged."""
    engine = _engine(tmp_path)
    out = await _speed(engine, _Model(["here is the new function: def f(x): return x"]))
    entry = out["rounds"][0]
    assert entry["outcome"] == "refused" and "here is the new function" in entry["reply"]


@pytest.mark.asyncio
async def test_an_answer_with_a_first_try_and_a_correction_is_read_as_the_correction(tmp_path: Path, fake_clock: None) -> None:
    """A live answer wrote one edit with a placeholder, then "Correction, the exact-text version:" and the edit it meant;
    the two objects were read as one and the answer was refused as "not the JSON object asked for"."""
    engine = _engine(tmp_path)
    first = json.loads(_edit("this text is not in the file", ""))
    first["why"] = "placeholder"
    reply = json.dumps(first) + "\n\nCorrection, the exact-text version:\n\n" + _edit("this text is not in the file", "x")
    out = await _speed(engine, _Model([reply]))
    entry = out["rounds"][0]
    assert "not the JSON object" not in entry["reason"], entry["reason"]
    assert "this text is not in the file" in entry["diff"] and entry["why"] != "placeholder"


@pytest.mark.asyncio
async def test_a_setting_the_timing_never_ran_is_timed_first_and_its_limit_is_its_own(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A live quest's only speed-up try never ran: a known-answer case's setting, finer than the base, was costed as the
    base (about 5 s) and given a minute; it did not finish, and the step stopped. Such a setting is timed on its own first,
    and its limit in the sample comes from that timing."""
    engine = _engine(tmp_path, rounds=1)
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=True)
    timed: list[dict[str, Any]] = []

    async def time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001, ANN003
        timed.append(dict(cell))
        return est.Probe(None, None, dict(cell), 100.0, fixed_s=100.0, per_trial_s=0.0, timed_trials=1), ""

    seen: dict[str, Any] = {}

    async def run_sample(*a: Any, **k: Any) -> sp.Sample:
        seen.update(cells=a[4], timeouts=k.get("timeouts"))
        return sp.Sample(failed="stop here")

    monkeypatch.setattr(est, "_time_one", time_one)
    monkeypatch.setattr(sp, "run_sample", run_sample)
    probes = [_probe({"s": 1}, 2.0, axis=None), _probe({"s": 2}, 2.0), _probe({"s": 3}, 2.0)]
    record = await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"s": [1, 2, 3]}, 1, {}, {},
                                    SimpleNamespace(seconds=10_000.0), 100_000.0, budget_s=100_000.0, probes=probes,
                                    deterministic=True, extra_cells=[{"s": 9}])
    assert timed == [{"s": 9}], "only the setting the timing never ran is timed first"
    assert {"s": 9} in seen["cells"]
    assert seen["timeouts"][tr.cell_key({"s": 9})] == 300  # three times its own 100 s, not a minute from the base
    assert "stop here" in record["stopped"]


SOMETIMES_FAILS = SLOW.replace("    rng = np.random.default_rng(seed)\n",
                               "    rng = np.random.default_rng(seed)\n    if cell['s'] == 2:\n"
                               "        raise ValueError('no stable answer at this setting')\n")


@pytest.mark.asyncio
async def test_a_sample_that_does_not_run_says_why(tmp_path: Path) -> None:
    """A live quest's sample stopped at '0 of 1 trials ran at <setting>' and kept no reason: the trial's error and the
    time limit it reached were both dropped. The reason now reaches the record (and run.log, which says the same)."""
    engine = _engine(tmp_path, source=SOMETIMES_FAILS)
    out = await _speed(engine, _Model([]))
    assert "trials ran at s=2" in out["stopped"]
    assert "a trial failed" in out["stopped"] and "no stable answer at this setting" in out["stopped"]
    saved = json.loads((engine.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert saved["stopped"] == out["stopped"]
    slow = SLOW.replace("    rng = np.random.default_rng(seed)\n",
                        "    rng = np.random.default_rng(seed)\n    if cell['s'] == 2:\n        import time; time.sleep(30)\n")
    root = engine.quest_root
    (root / "code" / "simulate.py").write_bytes(slow.encode("utf-8"))
    sample = await sp.run_sample(engine.executor, engine.executor.python_path(root), root,
                                 "code/simulate.py", [{"s": 2}], deterministic=False, thresholds={}, in_each_run={},
                                 env=None, timeout_s=60, timeouts={tr.cell_key({"s": 2}): 3})
    assert "reached its time limit of 3 seconds" in sample.failed


@pytest.mark.asyncio
async def test_the_rounds_go_on_while_each_saves_a_tenth_even_when_the_study_already_fits(tmp_path: Path) -> None:
    """The rounds stopped as soon as the study would fit the time allowed; a study that already fits was never made
    faster. They now go on to the cap of engine.improve_rounds, a round not kept included."""
    engine = _engine(tmp_path, rounds=3)
    model = _Model([_edit(LOOP, FAST), _edit("this text is not in the file", "x")])
    engine._client = model
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=False)
    # FI expects about 4 h for a limit of 28 h: it fits, and it is long
    out = await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"s": [1, 2, 3]}, 50, {}, {},
                                 SimpleNamespace(seconds=10_000.0), 100_000.0)
    assert out["rounds"][0]["outcome"] == "kept" and out["calls"] == 3
    assert out["rounds"][1]["outcome"] == "refused" and out["rounds"][2]["outcome"] == "refused"
    assert out["stopped"] == "all 3 round(s) of engine.improve_rounds were used"
    assert out["noise_s"] >= 0 and out["rounds"][0]["saves_on_study_s"] > 0
    assert "It fits, but it is long" in model.prompts[0] and "times faster to fit" not in model.prompts[0]


@pytest.mark.asyncio
async def test_the_rounds_stop_when_a_round_costs_more_time_than_it_saves_on_the_study(fake_clock: None, tmp_path: Path) -> None:
    """A round's wall time (the model's answer and the sample) is set against what it saves on the study: on a study of a
    hundredth of a second, a kept change saves less than any round can take (it runs the sample in a new process), so the
    rounds stop there on any machine."""
    engine = _engine(tmp_path, rounds=3)
    engine._client = _Model([_edit(LOOP, FAST), _edit(LOOP, FAST)])
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=False)
    out = await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"s": [1, 2, 3]}, 50, {}, {},
                                 SimpleNamespace(seconds=0.01), 100.0)
    assert out["rounds"][0]["outcome"] == "kept" and len(out["rounds"]) == 1
    assert "it saves on the study" in out["stopped"], out["stopped"]


@pytest.mark.asyncio
async def test_a_refused_first_change_is_followed_by_a_second_ask_and_a_kept_second_change_is_kept(tmp_path: Path, fake_clock: None) -> None:
    """A round that is not kept (here a change whose text is not in the file) does not end the step: FI asks again with the
    reason, and a second change that keeps every number and is faster is kept."""
    engine = _engine(tmp_path, rounds=3)
    model = _Model([_edit("this text is not in the file", "x"), _edit(LOOP, FAST)])
    out = await _speed(engine, model, seconds=10_000.0)
    assert out["rounds"][0]["outcome"] == "refused"
    assert len(model.prompts) >= 2 and "this text is not in the file" in model.prompts[1]
    assert out["rounds"][1]["outcome"] == "kept" and out["kept"] is True
    assert "np.sum(x * x)" in (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")


# A simulation whose cost follows the plan's own numerical setting ``dx`` (finer = smaller): at the plan's resolution a
# setting is slower than the time for timing allows, a copy made coarser finishes in a moment.
MESH = '''import time

import numpy as np


def run_cell(cell):
    dx = float(cell["dx"])
    n = int(round(1.0 / dx))
    if n > 4:
        time.sleep(1)
    total = 0.0
    for i in range(n * 30000):
        total += (i % 7) * dx
    return {"area": total, "points": float(n)}
'''
MESH_LOOP = "    total = 0.0\n    for i in range(n * 30000):\n        total += (i % 7) * dx\n"
MESH_FAST = "    total = float(np.sum(np.arange(n * 30000) % 7)) * dx\n"
#: Exact on a coarse copy (n of 5 or fewer), off by a ten-thousandth at the plan's resolution (a millionth would sit at
#: the edge of rounding level: the check there takes how much a number varies from the copies' sample too).
MESH_COARSE_ONLY = ("    total = float(np.sum(np.arange(n * 30000) % 7)) * dx\n"
                    "    if n > 5:\n        total *= 1.0001\n")


def _mesh_engine(tmp_path: Path) -> Engine:
    engine = _engine(tmp_path, rounds=1, source=MESH)
    protocol = plan.normalize_protocol({
        "grid": {"dx": [0.1]}, "runs_per_setting": 1, "oracles": [], "criteria": [],
        "numerical_settings": {"dx": {"search": 0.1, "check": [0.05], "finer": "smaller"}},
        "metrics": [{"id": "area", "kind": "deterministic", "estimand": "a", "unit": "run"}]})[0]
    fp.freeze(engine.quest_root, protocol, approved_by="human: test", source="plan.md")
    return engine


async def _mesh_speed(engine: Engine, edit: str) -> dict[str, Any]:
    engine._client = _Model([edit])
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=True)
    full = _probe({"dx": 0.1}, 120.0, at_least=True, axis=None)  # the timing did not see the plan's setting finish
    engine._protocol_block = lambda state: {"numerical_settings": {"dx": {"search": 0.1, "check": [0.05],
                                                                          "finer": "smaller"}}}
    return await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"dx": [0.1]}, 1, {}, {},
                                  SimpleNamespace(seconds=100_000.0), 10.0, budget_s=24.0, probes=[full],
                                  deterministic=True)


def test_a_copy_of_a_setting_is_made_coarser_only_in_the_plan_s_numerical_settings() -> None:
    settings = sp.numerical_settings({"numerical_settings": {"dx": {"finer": "smaller"}, "points": {"finer": "larger"},
                                                             "kind": {"finer": "other"}},
                                      "optimisation": {"numerical_settings": {"dt": {"finer": "Smaller"}}}})
    assert settings == {"dx": "smaller", "points": "larger", "dt": "smaller"}
    cell = {"dx": 0.5, "points": 400, "dt": 20, "size": 3}
    assert sp.coarser_copy(cell, settings, 2) == {"dx": 1.0, "points": 200, "dt": 40, "size": 3}
    assert sp.coarser_copy({"points": 1, "size": 3}, settings, 4) is None  # a count already at 1 has no coarser copy
    assert sp.coarser_copy({"size": 3}, settings, 2) is None
    assert sp.numerical_settings(None) == {} and sp.numerical_settings({"optimisation": None}) == {}


def test_a_copy_counts_only_when_it_finishes_with_real_numbers() -> None:
    """A copy of a live study's setting with its tolerance made coarser returned at once, every number missing (the
    installed library could not take that tolerance): a copy that merely ends is no sample."""
    ok = est.Probe(None, None, {"dx": 1}, 2.0, trials=[{"area": 1.5, "points": 2.0}])
    assert sp.real_values(ok)
    assert not sp.real_values(est.Probe(None, None, {"dx": 1}, 0.1, trials=[{"area": float("nan")}]))
    assert not sp.real_values(est.Probe(None, None, {"dx": 1}, 0.1, trials=[]))
    assert not sp.real_values(est.Probe(None, None, {"dx": 1}, 9.0, True, trials=[{"area": 1.5}]))
    assert not sp.real_values(None)


def test_the_step_has_time_of_its_own_when_the_timing_used_its_share() -> None:
    """A live 8 h study's timing spent its whole share (96 min); the step was left one second a sample."""
    assert sp.own_budget_s(4.0, padded_s=18 * 3600.0, limit_s=8 * 3600.0, frac=0.2) == pytest.approx(0.2 * 8 * 3600.0)
    assert sp.own_budget_s(4.0, padded_s=600.0, limit_s=8 * 3600.0, frac=0.2) == pytest.approx(60.0)
    assert sp.own_budget_s(5000.0, padded_s=600.0, limit_s=8 * 3600.0, frac=0.2) == 5000.0


@pytest.mark.asyncio
async def test_a_study_whose_settings_never_finish_is_sped_up_on_coarser_copies(fake_clock: None, tmp_path: Path) -> None:
    """Two live studies were never sped up: no setting of the sample finished in the time for timing (one took minutes,
    one hours). The sample is now copies of them made coarser in the plan's numerical settings, coarser until one
    finishes, and a kept change is checked once more on the plan's own setting."""
    engine = _mesh_engine(tmp_path)
    out = await _mesh_speed(engine, _edit(MESH_LOOP, MESH_FAST))
    log = (engine.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")
    assert out.get("coarser", {}).get("factor") in (2, 4), out
    assert "copies of them" in log and "times coarser in dx" in log
    assert out["kept"] is True, out
    assert out["full_check"]["passed"] is True and out["full_check"]["cell"] == {"dx": 0.1}
    assert MESH_FAST in (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")
    assert "speed-up 1" in (engine.quest_root / "code" / "CHANGELOG.md").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_the_check_on_the_plan_s_own_setting_stays_within_the_step_s_own_time(
        fake_clock: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The check on the plan's setting had a one-minute floor for each of its runs: a step with less time of its own
    ran over it. Its runs share the step's own time (24 s here)."""
    from core import improve_speed as _speed

    real = _speed.run_sample
    caps: list[float] = []

    async def spy(*args: Any, **kw: Any) -> Any:
        if list(args[4]) == [{"dx": 0.1}]:
            caps.append(float(kw["timeout_s"]))
        return await real(*args, **kw)

    monkeypatch.setattr(_speed, "run_sample", spy)
    engine = _mesh_engine(tmp_path)
    out = await _mesh_speed(engine, _edit(MESH_LOOP, MESH_FAST))
    assert out["full_check"]["passed"] is True, out
    assert len(caps) >= 2 and sum(caps) <= 24.0, caps


@pytest.mark.asyncio
async def test_a_change_exact_on_the_coarse_copy_and_not_at_the_plan_s_resolution_is_not_kept(
        fake_clock: None, tmp_path: Path) -> None:
    """Planted fault: a change that gives the same numbers on every coarse copy and other numbers at the plan's own
    resolution passes the coarse sample; the check on the plan's setting catches it and the code is left as it was."""
    engine = _mesh_engine(tmp_path)
    out = await _mesh_speed(engine, _edit(MESH_LOOP, MESH_COARSE_ONLY))
    assert out["rounds"] and out["rounds"][0]["outcome"] == "kept", out["rounds"]
    assert out["kept"] is False and out["full_check"]["passed"] is False
    assert "value(s) changed" in out["full_check"]["why"]
    assert MESH_LOOP in (engine.quest_root / "code" / "simulate.py").read_text(encoding="utf-8")
    # the change log does not say a change was kept that the check at the plan's resolution dropped
    changelog = engine.quest_root / "code" / "CHANGELOG.md"
    assert not changelog.exists() or "speed-up 1" not in changelog.read_text(encoding="utf-8")
    assert out["speedup"] == 1.0


@pytest.mark.asyncio
async def test_without_numerical_settings_a_study_whose_settings_never_finish_says_so(tmp_path: Path) -> None:
    engine = _mesh_engine(tmp_path)
    engine._client = _Model([])
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=True)
    engine._protocol_block = lambda state: {}
    out = await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"dx": [0.1]}, 1, {}, {},
                                 SimpleNamespace(seconds=100_000.0), 10.0, budget_s=24.0,
                                 probes=[_probe({"dx": 0.1}, 120.0, at_least=True, axis=None)], deterministic=True)
    assert out["kept"] is False and "did not see any of the sample's settings finish" in out["stopped"]
    assert "coarser" not in out


@pytest.mark.asyncio
async def test_settings_no_sample_could_hold_are_not_timed_at_full_size_first(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings of the sample the timing never ran were each timed at full size, one after another, before the step
    could look at anything else: on a study whose timed setting already did not fit a sample, that was all its time."""
    engine = _mesh_engine(tmp_path)
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=True)
    timed: list[dict[str, Any]] = []

    async def time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001, ANN003
        timed.append(dict(cell))
        return est.Probe(None, None, dict(cell), 1.0, trials=[{"area": 1.0}]), ""

    async def run_sample(*a: Any, **k: Any) -> sp.Sample:
        return sp.Sample(failed="stop here")

    monkeypatch.setattr(est, "_time_one", time_one)
    monkeypatch.setattr(sp, "run_sample", run_sample)
    engine._protocol_block = lambda state, **kw: {"numerical_settings": {"dx": {"finer": "smaller"}}}
    record = await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"dx": [0.1], "s": [1, 2, 3]}, 1,
                                    {}, {}, SimpleNamespace(seconds=100_000.0), 10.0, budget_s=60.0,
                                    probes=[_probe({"dx": 0.1, "s": 2}, 900.0, axis=None)], deterministic=True)
    assert timed and all(c["dx"] == 0.2 for c in timed), timed  # only copies, none at the plan's 0.1
    assert record.get("coarser") is None and "stop here" in record["stopped"]


@pytest.mark.asyncio
async def test_the_timing_terms_from_before_any_change_are_kept_in_the_speed_record(tmp_path: Path, fake_clock: None) -> None:
    """The sizing after a kept change writes the cost record again: the speed record keeps the terms as they stood before,
    so what a change saved on each term (a search's designs, the scan) can be told afterwards."""
    engine = _engine(tmp_path, rounds=1)
    terms = {"per_evaluation": {"seconds": 7.5, "basis": "measured", "at_least": False}}
    (engine.quest_root / ".fi").mkdir(parents=True, exist_ok=True)
    (engine.quest_root / ".fi" / "cost_model.json").write_text(
        json.dumps({"terms": terms, "at_once": 4, "slowdown": 2.5}), encoding="utf-8")
    out = await _speed(engine, _Model([_edit(LOOP, FAST)]), seconds=10_000.0)
    assert out["kept"], "no change was kept, so this test shows nothing"
    # the sizing after the kept change writes the cost record again; the copy in the speed record stays
    (engine.quest_root / ".fi" / "cost_model.json").write_text(
        json.dumps({"terms": {"per_evaluation": {"seconds": 2.0, "basis": "measured", "at_least": False}}}),
        encoding="utf-8")
    saved = json.loads((engine.quest_root / ".fi" / "improve_speed.json").read_text(encoding="utf-8"))
    assert saved["cost_before"] == {"terms": terms, "at_once": 4, "slowdown": 2.5}


def test_no_cost_record_gives_no_copy(tmp_path: Path) -> None:
    from core import cost_model

    assert cost_model.terms_now(tmp_path) is None
    (tmp_path / ".fi").mkdir()
    (tmp_path / ".fi" / "cost_model.json").write_text("{not json", encoding="utf-8")
    assert cost_model.terms_now(tmp_path) is None


KIND_TOLD = '''
import os

def run_trial(cell, trial, seed):
    return {"told_search": 1.0 if os.environ.get("FI_CELL_KIND") == "search" else 0.0}
'''


@pytest.mark.asyncio
async def test_a_search_design_in_the_sample_is_run_as_the_search_calls_it(tmp_path: Path) -> None:
    """A code may do a whole search for a row of the study and one evaluation for a design: the sample's search designs
    are run as search calls, its other settings as rows."""
    engine = _engine(tmp_path)
    root = engine.quest_root
    (root / "code" / "simulate.py").write_text(KIND_TOLD, encoding="utf-8")
    row, design = {"s": 1}, {"s": 2}
    sample = await sp.run_sample(engine.executor, engine.executor.python_path(root), root, "code/simulate.py",
                                 [row, design], deterministic=False, thresholds={}, in_each_run={}, env=None,
                                 timeout_s=60, kinds={tr.cell_key(design): "search"})
    assert not sample.failed, sample.failed
    told = {k: {v["told_search"] for v in vals} for k, vals in sample.values.items()}
    assert told == {tr.cell_key(row): {0.0}, tr.cell_key(design): {1.0}}


def _timed(**cells: float) -> sp.Sample:
    return sp.Sample(seconds=sum(cells.values()), cell_seconds=dict(cells))


def test_a_change_that_only_speeds_the_scan_saves_only_the_scans_share_of_a_search():
    """A kept change made the sample three times faster, all of it in the scan's settings, while nine tenths of the study
    was the search's designs, which it did not touch: it was counted as saving two thirds of the study."""
    before, after = _timed(row=100.0, design=1.0), _timed(row=33.0, design=1.0)
    left = sp.study_left(before, after, {"design"}, 0.9)
    assert left == pytest.approx(0.9 + 0.1 * 0.33)
    # the search's designs made faster too: the saving follows
    assert sp.study_left(before, _timed(row=33.0, design=0.5), {"design"}, 0.9) == pytest.approx(0.45 + 0.033)


def test_a_measurement_keeps_the_whole_samples_ratio():
    """The known positive: with no search, what the sample saves is what the study saves."""
    before, after = _timed(a=60.0, b=40.0), _timed(a=30.0, b=20.0)
    assert sp.study_left(before, after, set(), None) == pytest.approx(0.5)


def test_a_search_the_sample_holds_no_design_of_saves_nothing_on_the_search():
    before, after = _timed(row=100.0), _timed(row=50.0)
    assert sp.study_left(before, after, {"design"}, 0.8) == pytest.approx(0.8 + 0.2 * 0.5)


def test_a_part_that_changed_within_the_noise_is_counted_as_unchanged():
    """Real sample: the search's designs took 0.04 s before a change and 0.05 s after it, within the 3.8 s two runs of
    the same code differed; counted as 25% slower, the search made the round look like a loss on the study."""
    before, after = _timed(row=105.6, design=0.04), _timed(row=36.25, design=0.05)
    assert sp.study_left(before, after, {"design"}, 0.9, noise_s=3.8) == pytest.approx(0.9 + 0.1 * 36.25 / 105.6)


@pytest.mark.asyncio
async def test_the_study_after_a_kept_change_is_counted_as_the_sizing_counts_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: None) -> None:
    """The record said a scan would now take about 3 h 11 min (one setting after another) while the sizing, 16 at a time
    and as much slower as measured, said half an hour: the time after a kept change is counted the sizing's way."""
    from core import cost_model

    engine = _engine(tmp_path)
    cost_model.keep_measured(engine.quest_root, at_once=4, slowdown=2.0, limit_s=10.0)
    counted: list[dict[str, Any]] = []
    real = est.estimate

    def estimate(*a: Any, **k: Any) -> Any:
        counted.append(dict(k))
        return real(*a, **k)

    monkeypatch.setattr(est, "estimate", estimate)
    out = await _speed(engine, _Model([_edit(LOOP, FAST)]))
    assert out["kept"] is True and out.get("estimate_after_s")
    assert counted and all(k.get("at_once") == 4 and k.get("slowdown") == 2.0 for k in counted)


ROWS_AND_DESIGNS = '''
import os
import time

def run_trial(cell, trial, seed):
    if os.environ.get("FI_CELL_KIND") == "search":
        time.sleep(0.001)  # a design
        return {"y": 1.0}
    time.sleep(0.1)  # a row
    return {"y": float(cell["s"])}
'''


@pytest.mark.asyncio
async def test_a_change_that_makes_the_sample_faster_but_the_search_slower_is_not_kept(tmp_path: Path) -> None:
    """Rows made faster, the search's designs slower, with nearly all of the study in the search: the sample is faster,
    the study is not, and the change is not kept."""
    engine = _engine(tmp_path, source=ROWS_AND_DESIGNS)
    engine._client = _Model([_edit("    time.sleep(0.001)  # a design\n        return {\"y\": 1.0}\n    time.sleep(0.1)  # a row",
                                   "    time.sleep(0.15)  # a design\n        return {\"y\": 1.0}\n    time.sleep(0.001)  # a row")])
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=False)
    out = await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"s": [1, 2, 3]}, 50, {}, {},
                                 SimpleNamespace(seconds=36_000.0), 10.0, extra_cells=[{"s": 9}], search_share=0.99)
    first = out["rounds"][0]
    assert first["outcome"] == "not kept" and "does not shorten the study" in first["reason"], first


TABLE_PER_DESIGN = '''
import os
import time


def reference_table():
    time.sleep(0.2)  # the same for every design
    return 1.0


def row_work(s):
    time.sleep(0.05)
    return float(s)


def run_trial(cell, trial, seed):
    if os.environ.get("FI_CELL_KIND") == "search":
        return {"y": reference_table()}
    return {"y": row_work(cell["s"])}
'''


@pytest.mark.asyncio
@pytest.mark.parametrize("share", [0.99, 0.2])
async def test_the_speed_up_looks_where_the_study_spends_its_time(tmp_path: Path, share: float) -> None:
    """A search spent nine tenths of its study on its designs, each in a process of its own, redoing work that does not
    depend on the design; the speed-up was shown a row's profile and spent both rounds on the rows. With the search most of
    the study, the model is shown a design's profile and told that each design runs in a process of its own; otherwise,
    the costliest row's, as before."""
    engine = _engine(tmp_path, rounds=1, source=TABLE_PER_DESIGN)
    model = _Model(["{}"])
    engine._client = model
    root = engine.quest_root
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=False)
    await engine._speed_up({}, runner, engine.executor.python_path(root), None, {"s": [1, 2, 3]}, 50, {}, {},
                           SimpleNamespace(seconds=36_000.0), 10.0, extra_cells=[{"s": 9}], search_share=share)
    shown = model.prompts[0]
    told = "FI runs every design the search tries in a process of its own" in shown
    if share > 0.5:
        assert told and "99% of the study's time is its search" in shown
        # no design at another numerical setting in the sample: a key that leaves one out could not be caught, so the
        # cache folder is not suggested
        assert "data/results/cache/" not in shown
        assert "measured by FI on one design of the search" in shown
        assert re.search(r"reference_table \(simulate\.py:\d+\)", shown) and "row_work (" not in shown
    else:
        assert not told and "measured by FI on one setting of the sample" in shown
        assert re.search(r"row_work \(simulate\.py:\d+\)", shown) and "reference_table (" not in shown


def test_a_change_is_held_to_every_run_of_its_sample() -> None:
    """A value kept on disk is written in one run of the sample and read in the next: a wrong value read back shows only
    in a later run, and the change is not kept."""
    before = sp.Sample(values={"k": [{"y": 1.0}]})
    right = sp.Sample(values={"k": [{"y": 1.0}]}, later=[{"k": [{"y": 1.0}]}])
    wrong = sp.Sample(values={"k": [{"y": 1.0}]}, later=[{"k": [{"y": 2.0}]}])
    assert sp.compare_runs(before, right).bad == []
    assert sp.compare(before, wrong).bad == []
    bad = sp.compare_runs(before, wrong).bad
    assert len(bad) == 1 and "in run 2 of the sample" in bad[0]


def test_the_cache_folder_is_named_only_where_the_run_shares_it() -> None:
    """A container does not share data/results/cache/ between the processes of a run: a value kept there is not read by
    the next design, so the model is not pointed at it."""
    assert "data/results/cache/" in sp.search_line(0.9, cache_shared=True)
    assert "process of its own" in sp.search_line(0.9, cache_shared=False)
    assert "data/results/cache/" not in sp.search_line(0.9, cache_shared=False)
    assert sp.search_line(0.3, cache_shared=True) == "" and sp.search_line(None, cache_shared=True) == ""

ONE_SLOW_CALL = '''
import pathlib
import time

def run_cell(cell):
    counter = pathlib.Path("calls.txt")
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    time.sleep({0: 0.3, 3: 0.5}.get(n, 0.0))  # the first run slow at a, the second at b
    return {"y": float(cell["s"])}
'''


@pytest.mark.asyncio
async def test_each_settings_time_comes_from_the_same_run_as_the_samples_time(tmp_path: Path) -> None:
    engine = _engine(tmp_path, source=ONE_SLOW_CALL)
    root = engine.quest_root
    a, b = {"s": 1}, {"s": 2}
    sample = await sp.run_sample(engine.executor, engine.executor.python_path(root), root, "code/simulate.py", [a, b],
                                 deterministic=True, thresholds={}, in_each_run={}, env=None, timeout_s=60, repeats=2)
    assert not sample.failed, sample.failed
    assert sample.seconds == pytest.approx(sum(sample.cell_seconds.values()))
    assert sample.cell_seconds[tr.cell_key(a)] > 0.2  # the faster run is the first, slow at a


def test_a_sample_with_no_settings_times_shows_nothing_saved_on_a_search():
    before = _timed(row=100.0, design=10.0)
    assert sp.study_left(before, sp.Sample(seconds=5.0), {"design"}, 0.9) == 1.0
    assert sp.study_left(before, sp.Sample(seconds=0.0, failed="did not run"), {"design"}, 0.9) == 1.0


def test_a_sample_is_priced_from_fi_s_own_timing_of_each_setting() -> None:
    """One run of the sample costs what FI timed of each of its settings; a setting with no finished timing counts nothing."""
    cells = [{"n": 1}, {"n": 2}, {"n": 3}]
    probes = [est.Probe(None, None, {"n": 1}, 10.0), est.Probe(None, None, {"n": 2}, 30.0),
              est.Probe(None, None, {"n": 3}, 99.0, True)]
    assert sp.sample_cost_s(cells, probes, runs=1, deterministic=True) == pytest.approx(40.0)
    assert sp.sample_cost_s([{"n": 4}], probes, runs=1, deterministic=True) == 0.0


def test_the_step_costs_too_much_when_six_runs_of_its_sample_pass_8_percent_of_the_study() -> None:
    """Made-up study of 10,000 s: six runs of a 130 s sample (780 s) stay under its 8%; of a 140 s sample (840 s) do not.
    A study of no measured length is never priced out."""
    assert sp.PAID_SAMPLES == 6 and sp.MOST_OF_STUDY == pytest.approx(0.08)
    assert not sp.costs_too_much(130.0, 10_000.0)
    assert sp.costs_too_much(140.0, 10_000.0)
    assert not sp.costs_too_much(0.0, 0.0)
    assert "more than 8% of the study" in sp.costs_too_much_line(140.0, 10_000.0)


def test_a_kept_change_is_checked_on_the_settings_left_out_for_time_that_the_timing_saw_finish() -> None:
    a, b, c, d, e = {"x": 0}, {"x": 1}, {"x": 2}, {"x": 3}, {"x": 4}
    probes = [est.Probe(None, None, a, 1.0, fixed_s=0.0, per_trial_s=0.5),
              est.Probe(None, None, b, 2.0, fixed_s=1.0, per_trial_s=0.5),
              est.Probe(None, None, c, 9.0, at_least=True),  # not seen to finish
              est.Probe(None, None, d, 50.0, fixed_s=10.0, per_trial_s=20.0)]  # e was never timed
    cells, trials, caps, unchecked = sp.left_out_settings([a, b, c, d, e], [a], probes, runs=4, deterministic=False,
                                                          budget_s=10.0)
    # b (2 trials: 2 s) fits; d (50 s) does not and is counted; c and e have no finished timing
    assert cells == [b] and trials == {tr.cell_key(b): 2} and caps == {tr.cell_key(b): 60} and unchecked == 1
    cells, _t, _c, unchecked = sp.left_out_settings([a, b, c, d, e], [a], probes, runs=4, deterministic=False,
                                                    budget_s=1000.0)
    assert cells == [b, d] and unchecked == 0  # in the sample's order
    assert sp.left_out_settings([a, b], [a, b], probes, runs=4, deterministic=False, budget_s=1000.0)[0] == []
    assert sp.left_out_settings([a, b], [a], probes, runs=4, deterministic=True, budget_s=1000.0)[1] == {tr.cell_key(b): 1}


def test_a_study_that_needs_half_again_the_time_left_or_more_gets_no_rounds() -> None:
    """A study whose time is counted and that needs 1.5 times the time left or more is not sped up (the gate,
    ``RunChecksMixin._speed_up_if_long``): exactly 1.5 times is no rounds, just under is the rounds as before."""
    assert sp.no_rounds(15_000.0, 10_000.0)  # the boundary: exactly 1.5 times
    assert not sp.no_rounds(14_999.0, 10_000.0)
    assert sp.no_rounds(84_000.0, 4_000.0)  # 21 times the time left
    assert sp.no_rounds(100.0, 0.0)  # no time left at all
    assert not sp.no_rounds(5_000.0, 10_000.0)  # a study that fits


def test_the_no_rounds_line_says_how_many_times_the_time_left_the_study_needs() -> None:
    line = sp.no_rounds_line(15_000.0, 10_000.0)
    assert "about 1.5 times the 2 h 47 min left" in line and "spends none of that time" in line
    # the study is then cut or handed back: the line never says the simulation is run
    assert "leaves the simulation as it is" in line and "runs the simulation" not in line
    assert "about 21 times the 1 h 7 min left" in sp.no_rounds_line(84_000.0, 4_000.0)
    assert "about 10 times" in sp.no_rounds_line(9_960.0, 1_000.0)  # rounded first: never "10.0 times"
    assert "about 9.5 times" in sp.no_rounds_line(9_500.0, 1_000.0)
    gone = sp.no_rounds_line(15_000.0, 0.0)  # no time left: no ratio to give
    assert "no time is left" in gone and "times" not in gone and "spends none" not in gone
    # FI's estimate of a study it did not see finish is a lower bound: said as one
    least = sp.no_rounds_line(84_000.0, 4_000.0, at_least=True)
    assert "needs at least 21 times the 1 h 7 min left" in least and "about" not in least
    assert "needs at least 4 h 10 min and no time is left" in sp.no_rounds_line(15_000.0, 0.0, at_least=True)


def test_a_checks_case_is_sampled_whole_with_what_the_grid_does_not_vary():
    """A real study's checks ran one source point (`sigma_point`, no setting of the grid); the sample dropped that name, the
    simulation failed on the case and the speed-up was held to three checks fewer."""
    from core import improve_speed

    oracles = [{"name": "one point", "expected": 0, "case": {"kind": "point", "where": 0.99}, "measure": "contrast"}]
    cells = improve_speed.sample_cells({"kind": ["ring", "point"], "pitch": [70, 80]}, oracles, {})
    assert {"kind": "point", "where": 0.99} in cells
    assert all("where" not in c for c in cells[:-1])


CASE_OR_ROW = '''
import os

def run_cell(cell):
    if "part" not in cell and os.environ.get("FI_CELL_KIND") != "check":
        raise ValueError("a setting of the study needs part")
    return {"y": sum(i * i for i in range(20000)) * 0.0 + float(cell["s"])}
'''


@pytest.mark.asyncio
async def test_a_check_s_case_is_sampled_as_the_check_calls_it(tmp_path: Path, monkeypatch) -> None:
    """A code that tells a check's case from a row of the study refused 15 of a sample's 23 settings, which were called as rows."""
    engine = _engine(tmp_path, source=CASE_OR_ROW)
    engine._client = _Model(["{}"])
    root = engine.quest_root
    told: dict[str, str] = {}
    real = sp.run_sample

    async def seen(*a, **k):
        told.update(k.get("kinds") or {})
        got = await real(*a, **k)
        assert not got.failed, got.failed
        return got

    monkeypatch.setattr(sp, "run_sample", seen)
    grid = {"s": [1, 2, 3], "part": ["a"]}
    cases = sp.sample_cells(grid)
    monkeypatch.setattr(sp, "sample_cells", lambda g, oracles=None, protocol=None: cases + ([{"s": 9}] if oracles is not None else []))
    runner = SimpleNamespace(simulate=root / "code" / "simulate.py", deterministic=True)
    await engine._speed_up({}, runner, engine.executor.python_path(root), None, grid, 1, {}, {}, SimpleNamespace(seconds=36_000.0), 10.0)
    assert told == {tr.cell_key({"s": 9}): "check"}
