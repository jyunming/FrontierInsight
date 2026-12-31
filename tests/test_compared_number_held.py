"""A number the scan of a search compares needs no second entry under `fixed`: FI holds it itself, as it holds a named
alternative. (Plans that had to write it in both places often did not, and lost the setting; a reader of a plan that did took
the second place for a contradiction.) Neutral made-up names; no model is called."""
from __future__ import annotations

import copy
from typing import Any

from core import optimisation_plan as op

BASE: dict[str, Any] = {
    "objective": {"quantity": "gain", "direction": "maximise"},
    "design_variables": [{"name": "spacing", "low": 0, "high": 1, "kind": "continuous"},
                         {"name": "mode", "kind": "choice", "values": ["p", "q"]}],
    "baseline": {"values": {"spacing": 0.5, "mode": "p"}, "source": "the topic"},
    "evaluation_budget": {"starts": 2, "per_start": 10},
    "numerical_settings": {"mesh": {"search": 0.4}},
}


def _read(**parts: Any) -> tuple[dict[str, Any] | None, list[Any]]:
    return op.block_faults(copy.deepcopy({**BASE, **parts}))


def test_a_compared_number_is_held_at_the_middle_one_of_its_values() -> None:
    for values, held in (([40, 10, 20], 20), ([10, 20], 20), ([0.1, 0.2, 0.3, 0.4], 0.3), ([7], 7)):
        block, faults = _read(grid={"load": values})
        assert not faults and block is not None
        assert block["fixed"] == {"load": held} and block["grid"] == {"load": values}, "the scan stays as the plan wrote it"


def test_the_value_the_plan_names_wins_over_the_middle_one() -> None:
    block, faults = _read(grid={"load": [10, 20, 40]}, fixed={"load": 10, "gap": 3})
    assert not faults and block is not None and block["fixed"] == {"load": 10, "gap": 3}
    # a part of the scan that keeps the setting still names the value too
    subs = [{"name": "one", "vary": ["spacing"], "hold": {"load": 40}}, {"name": "two", "vary": ["load"], "hold": {"spacing": 0.5}}]
    block, faults = _read(grid={"load": [10, 20, 40], "spacing": [0.2, 0.5]}, sub_studies=subs)
    assert not faults and block is not None and block["fixed"] == {"load": 40}


def test_a_number_that_looks_like_a_typo_of_a_design_variable_is_refused_with_both_ways_out() -> None:
    block, faults = _read(grid={"spacings": [0.2, 0.5]})
    assert block is None and [f.path for f in faults] == ["protocol.optimisation.grid.spacings"]
    assert "misspelling of the design variable `spacing`" in faults[0].reason
    assert faults[0].also == ("protocol.optimisation.fixed.spacings",)
    block, faults = _read(grid={"spacings": [0.2, 0.5]}, fixed={"spacings": 0.2})
    assert not faults and block is not None, "the plan says it is another setting"


def test_a_numerical_setting_and_a_mix_are_never_held_by_fi() -> None:
    for grid in ({"mesh": [0.2, 0.4]}, {"load": [10, "high"]}, {"load": []}, {"load": [True, False]}, {"load": [1.0, float("nan")]}):
        block, faults = _read(grid=grid)
        assert block is None and faults[0].path.startswith("protocol.optimisation.grid."), grid


def test_what_fi_holds_itself_is_no_second_place_the_plan_wrote() -> None:
    _block, faults = _read(grid={"load": [10, 20]}, in_each_run={"load": [10, 20]})
    assert [f.path for f in faults] == ["protocol.optimisation.in_each_run.load"]
    assert ".fixed" not in faults[0].reason and faults[0].copies == ("protocol.optimisation.grid.load",)


def test_the_plan_shows_the_held_value() -> None:
    block, _faults = _read(grid={"load": [10, 20, 40]})
    lines = op.plan_lines({"study_type": "find_best_design", "protocol": {"optimisation": block}})
    assert "**Held fixed:** load = 20" in lines


def test_a_numerical_setting_repeated_in_the_scan_at_the_value_the_search_uses_is_one_statement() -> None:
    subs = [{"name": "one", "vary": ["load"], "hold": {"mesh": 0.4}}]
    block, faults = _read(grid={"load": [10, 20], "mesh": [0.4]}, sub_studies=subs)
    assert not faults and block is not None
    assert block["grid"] == {"load": [10, 20]} and block["fixed"] == {"load": 20}
    assert block["numerical_settings"]["mesh"]["search"] == 0.4 and block["sub_studies"][0]["hold"] == {}
    block, faults = _read(grid={"mesh": [0.4]})
    assert not faults and block is not None and "grid" not in block
    for values in ([0.2], [0.4, 0.2]):  # another value is another statement: refused, as before
        assert _read(grid={"mesh": values})[0] is None


def test_a_repeated_numerical_setting_that_says_more_than_the_copy_is_not_taken_out() -> None:
    # a part that varies it: taking it out would drop the part, and a point of the study with it
    subs = [{"name": "one", "vary": ["load"], "hold": {"mesh": 0.4}}, {"name": "two", "vary": ["mesh"], "hold": {"load": 10}}]
    assert _read(grid={"load": [10, 20], "mesh": [0.4]}, sub_studies=subs)[0] is None
    # a part, or a known design, at another value of it
    assert _read(grid={"load": [10, 20], "mesh": [0.4]}, sub_studies=[{"name": "one", "vary": ["load"], "hold": {"mesh": 0.2}}])[0] is None
    known = [{"name": "a stated design", "values": {"spacing": 0.2, "mode": "p"}, "source": "[1]", "value": 5,
              "at": {"family": "u", "mesh": 0.2}}]
    assert _read(grid={"family": ["u", "v"], "mesh": [0.4]}, known_designs=known)[0] is None
    # at the same value it is the same statement, also for one design written without its list
    known[0]["at"]["mesh"] = 0.4
    for written in (known, known[0]):
        block, faults = _read(grid={"family": ["u", "v"], "mesh": [0.4]}, known_designs=written)
        assert block is not None, faults
    # two whole numbers a float cannot tell apart are two values
    assert op.values_listed([2**53 + 1]) != op.values_listed([2**53]) and op.values_listed([[1, 2.5]]) == op.values_listed([[1.0, 2.5]])


def test_a_value_that_is_no_number_never_becomes_the_held_one() -> None:
    subs = [{"name": "one", "vary": ["spacing"], "hold": {"load": True}}, {"name": "two", "vary": ["load"], "hold": {"spacing": 0.5}}]
    block, _faults = _read(grid={"load": [1, 2], "spacing": [0.2, 0.5]}, sub_studies=subs)
    assert block is None or block["fixed"] == {"load": 2}
