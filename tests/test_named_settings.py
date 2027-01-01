"""What is owed and what is accounted for is worked out from the plan's values and FI's record, never from a list of every
setting: a study of a few settings that compares four lists inside each run has over a million combinations, and its finished
run was stopped for them. The answers are those of the full list, in small and in large studies. No model is called."""

from __future__ import annotations

import copy
import itertools
import random
import time
from collections import Counter
from typing import Any

import pytest

from core import named_settings, optimise_search, trial_runner, worked_out
from core import run_manifest as rm

GRID = {"shape": ["round", "flat", "ribbed", "open", "bent"], "size": [1, 2, 4, 8]}
#: What each run compares inside it: 88,200 combinations, 1.76 million with the settings above.
INSIDE = {"speed": [i / 10 for i in range(21)], "load": list(range(1, 21)), "gap": [i / 4 for i in range(15)],
          "share": [round(i / 13, 6) for i in range(14)]}
PROTOCOL: dict[str, Any] = {"grid": GRID, "in_each_run": INSIDE, "runs_per_setting": 3,
                            "metrics": [{"id": "wear", "kind": "mean"}]}


def _key(**named: Any) -> str:
    return ",".join(f"{a}={v}" for a, v in named.items())


@pytest.fixture(scope="module")
def study() -> tuple[dict[str, dict[str, Counter]], dict[str, Any]]:
    """FI's record of a result given over two of the lists in some settings and over the two others in the rest, and the
    lists of an honest analysis."""
    rng = random.Random(5)
    record: dict[str, dict[str, Counter]] = {}
    listed: dict[str, Any] = {}
    for shape, size in itertools.product(*GRID.values()):
        two = ("speed", "load") if size < 4 else ("gap", "share")
        for a, b in itertools.product(*(INSIDE[n] for n in two)):
            key = _key(shape=shape, size=size, **{two[0]: a, two[1]: b})
            values = [round(rng.random(), 9) for _ in range(3)]
            record[key] = {"wear": Counter(rm._tr_value_key(v) for v in values)}
            listed[key] = {"wear": sum(values) / 3, "wear_values": values}
    return record, listed


def _found(record: dict[str, dict[str, Counter]], result: Any) -> list[Any]:
    manifest = {"successful_per_cell": {_key(shape=s, size=n): 3 for s, n in itertools.product(*GRID.values())}}
    recorded = trial_runner.pooled(record)
    return [f for f, _ in rm._value_count_findings(PROTOCOL, manifest, result, trial_mode=True, recorded=recorded,
                                                   recorded_by_cell=record)] + trial_runner.reported_values_not_run(recorded, result)


def test_a_study_with_more_combinations_than_fi_lists_is_accounted_for_quickly(study) -> None:
    record, listed = study
    grid = rm.metric_grid(PROTOCOL, "wear", record)
    assert optimise_search.grid_size(grid) > optimise_search.MAX_LISTED_SETTINGS and len(record) > 5000
    began = time.process_time()
    assert _found(record, {"by_setting": listed}) == []
    assert time.process_time() - began < 60


PLACE = _key(shape="flat", size=2, speed=0.7, load=9)
OTHER = _key(shape="bent", size=8, gap=1.5, share=INSIDE["share"][4])


def _planted(listed: dict[str, Any], fault: str) -> dict[str, Any]:
    result = {k: v for k, v in listed.items()}
    mine = result[PLACE] = copy.deepcopy(listed[PLACE])
    if fault == "a value missing":
        mine["wear_values"].pop()
    elif fault == "a value too many":
        mine["wear_values"].append(listed[OTHER]["wear_values"][0])
    elif fault == "a value no trial gave":
        mine["wear_values"][1] = 7.25
    elif fault == "another setting's list":
        mine["wear_values"] = list(listed[OTHER]["wear_values"])
    elif fault == "a setting left out":
        del result[PLACE]
    return {"by_setting": result}


@pytest.mark.parametrize("fault, made_up", [("a value missing", False), ("a value too many", True), ("a value no trial gave", True),
                                            ("another setting's list", True), ("a setting left out", False)])
def test_one_fault_in_a_large_study_is_found_at_its_setting(study, fault: str, made_up: bool) -> None:
    record, listed = study
    found = _found(record, _planted(listed, fault))
    assert any(PLACE in f for f in found), found
    assert found and any((rm.kind_of(f) == rm.FABRICATED) == made_up for f in found), found


def test_a_part_of_the_settings_named_by_some_of_their_values_is_held_to_all_of_them(study) -> None:
    record, listed = study
    rest = {k: v for k, v in listed.items() if "shape=round" not in k}
    whole = {"wear_values": [x for k, v in listed.items() if "shape=round" in k for x in v["wear_values"]]}
    assert _found(record, {"by_setting": {**rest, "shape=round": whole}}) == []
    short = {"wear_values": whole["wear_values"][:-1]}
    found = _found(record, {"by_setting": {**rest, "shape=round": short}})
    assert len(found) == 1 and "shape=round" in found[0], found


def test_the_means_printed_without_lists_are_held_to_each_setting(study) -> None:
    record, listed = study
    means = {k: {"wear": v["wear"]} for k, v in listed.items()}
    assert _found(record, {"by_setting": means}) == []
    gone = {k: v for k, v in means.items() if k != PLACE}
    assert len(_found(record, {"by_setting": gone})) == 1
    wrong = {**means, PLACE: {"wear": means[PLACE]["wear"] + 0.01}}
    assert len(_found(record, {"by_setting": wrong})) == 1


def _grids() -> Any:
    rng = random.Random(2)
    for _ in range(150):
        grid: dict[str, list[Any]] = {a: list(range(rng.randint(1, 4))) for a in "abcd"[:rng.randint(1, 4)]}
        if rng.random() < 0.6:
            parts = []
            for _part in range(rng.randint(1, 14)):
                vary = rng.sample(list(grid), rng.randint(1, len(grid)))
                parts.append({"vary": vary, "hold": {a: rng.choice(grid[a]) for a in grid if a not in vary and rng.random() < 0.7}})
            grid = optimise_search.StudyGrid(grid, parts)
            if rng.random() < 0.5:
                grid = optimise_search.with_everywhere(grid, {"x": [[1, 2], "up", rm.PER_RUN]})
        yield rng, grid


def test_every_answer_is_the_one_of_the_full_list_of_settings() -> None:
    for rng, grid in _grids():
        every = rm._all_cells(grid)
        settings = named_settings.Settings(grid, rm.freeze)
        places, taken, named = named_settings.Places(settings), set(), []
        ran = named_settings.BySetting(
            (frozenset((a, rm.freeze(rng.choice(vs))) for a, vs in grid.items()), 1) for _ in range(12))
        for _ in range(8):
            pairs = frozenset((a, rm.freeze(rng.choice([*grid[a], "none"]))) for a in rng.sample(list(grid), rng.randint(0, len(grid))))
            one, cells = settings.named(pairs), {c for c in every if pairs <= c}
            assert one.size == len(cells) and bool(one) == bool(cells)
            assert one.only() == (next(iter(cells)) if len(cells) == 1 else None)
            assert places.shares(one) == bool(cells & taken)
            assert set(ran.at(one)) == set(ran) & cells
            assert all(one.inside(other) == (bool(cells) and cells < those) for other, those in named)
            if cells:
                places.add(one)
                taken |= cells
            named.append((one, cells))
            assert all((c in places) == (c in taken) and settings.has(c) == (c in every) and (c in one) == (c in cells)
                       for c in ran)
        assert settings.size_together([n.pairs for n, _c in named]) == len(set().union(*[c for _n, c in named]))


def test_a_result_of_a_plan_of_very_many_settings_is_not_taken_for_a_setting_that_did_not_run() -> None:
    plan = {"grid": {"shape": ["round", "flat"], **INSIDE}}
    assert optimise_search.grid_size(plan["grid"]) < optimise_search.MAX_LISTED_SETTINGS < 2 * 4 * optimise_search.grid_size(INSIDE)
    plan["grid"]["size"] = GRID["size"]
    ran = {"shape": "flat", "size": 2, "speed": 0.7, "load": 9, "gap": 1.5, "share": INSIDE["share"][4]}
    settings = worked_out._Settings([{"key": _key(**ran), "cell": ran, "metrics": {}}], plan)
    whole = _key(**dict(reversed(ran.items())))
    assert settings.place(whole, ()) == _key(**ran)
    assert settings.place(_key(shape="flat", size=2), ()) is None      # the plan has others of that shape and size
    assert settings.place(_key(shape="flat", size=3), ()) is None


def test_repeated_and_close_values_are_held_to_the_record_without_passing_them_again_for_each() -> None:
    """A record of 0/1 outcomes, and a pooled list printed with two digits: each value of the list used to step over every
    recorded value already taken, 200,000 of them three minutes long."""
    n = 10_000
    plan = {"grid": {"load": list(range(20))}, "runs_per_setting": n,
            "metrics": [{"id": "hit", "kind": "proportion"}, {"id": "depth", "kind": "mean", "given": "hit"}]}
    record = {f"load={i}": {"hit": Counter({"1": n // 2, "0": n // 2}), "depth": Counter({"1": n // 2, "0": n // 2})}
              for i in range(20)}

    def told(ones: int) -> list[Any]:
        return trial_runner.given_values_not_run(
            plan, record, {"summary": {"depth_values": [1.0] * ones, "hit_count": n * 10, "hit_total": n * 20}})

    rng = random.Random(3)
    values = [rng.random() for _ in range(30_000)]
    wear = Counter(trial_runner._value_key(v) for v in values)
    rounded = [round(v, 2) for v in values]
    began = time.process_time()
    assert told(n * 10) == [] and len(told(n * 10 + 1)) == 1
    assert trial_runner._not_among(rounded, wear) == [] and trial_runner._not_among([*rounded, 0.5], wear) != []
    assert time.process_time() - began < 30


def test_a_list_takes_each_recorded_value_once_whatever_repeats() -> None:
    def one_by_one(values: list[float], pool: list[float]) -> int:
        left, missing = sorted(pool), 0
        for v in values:
            tol = max(abs(v) * trial_runner._VALUE_REL_TOL, 1e-12)
            near = next((p for p in left if v - tol <= p <= v + tol), None)
            missing += near is None
            if near is not None:
                left.remove(near)
        return missing

    def nearest_left(values: list[float], pool: list[float]) -> list[float]:
        left, extra = sorted(pool), []
        for v in sorted(values, key=trial_runner._half_step):
            exact = v if v in left else None
            near = [p for p in left if trial_runner._near(p, v, trial_runner._half_step(v))]
            if exact is None and not near:
                extra.append(v)
            else:
                left.remove(exact if exact is not None else min(near, key=lambda p: (abs(p - v), p)))
        return extra

    rng = random.Random(8)
    for _ in range(1500):
        few = [rng.choice([0.0, 1.0, 2.0, 0.5]) + rng.choice([0.0, 0.0, 4e-7, -3e-7, 8e-7]) for _ in range(rng.randint(1, 5))]
        pool = [rng.choice(few) for _ in range(rng.randint(0, 14))]
        values = [rng.choice(few) for _ in range(rng.randint(0, 14))]
        assert trial_runner._missing_in(values, sorted(pool)) == one_by_one(values, pool)
        fine = [round(rng.random(), 3) for _ in range(rng.randint(0, 14))]
        coarse = [round(rng.choice(fine or [0.3]) + rng.choice([0, 0, 0.004]), 2) for _ in range(rng.randint(0, 14))]
        coarse = [v for v in coarse if v not in fine]  # a value the record has as it is is matched before the others
        assert trial_runner._not_among(coarse, Counter(map(trial_runner._value_key, fine))) == nearest_left(coarse, fine)


@pytest.mark.parametrize("mean", ["of the longer list", "left out", "of the trials"])
def test_a_trial_s_own_value_given_twice_never_counts_as_a_trial(study, mean: str) -> None:
    """A list that repeats one of its setting's values is read as drawn from the trials (a resample), never as the trials:
    with no mean, or the longer list's, the setting lacks its trials; the trials' own mean is not that of the list beside it."""
    record, listed = study
    mine = copy.deepcopy(listed[PLACE])
    mine["wear_values"].append(max(mine["wear_values"]))
    if mean == "of the longer list":
        mine["wear"] = sum(mine["wear_values"]) / 4
    elif mean == "left out":
        del mine["wear"]
    found = _found(record, {"by_setting": {**listed, PLACE: mine}})
    assert any(PLACE in f for f in found), (mean, found)
