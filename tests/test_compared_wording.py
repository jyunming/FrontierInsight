"""The line that sizes a search says what the plan compares in plain words: several named conditions are their
combinations, with each condition's number of names, never "N alternatives" for a product a person reads as a wider plan.
Neutral made-up conditions."""

from __future__ import annotations

from core import optimise_search as search


def _block() -> dict:
    return {"grid": {"route": ["near", "far"], "speed": ["slow", "mid", "fast"], "load": [1.0, 2.0]},
            "fixed": {"route": "near", "speed": "slow"}}


def test_two_named_conditions_are_said_as_their_combinations() -> None:
    levels = search.compared_levels(_block())
    assert len(levels) == 6
    names = search.level_names(levels)
    assert names == {"route": 2, "speed": 3}
    said = search.compared_says(len(levels), names)
    assert said == "6 combinations of route and speed the plan compares (2 names of route x 3 names of speed)"
    assert "6 alternatives" not in said


def test_one_named_condition_keeps_its_plain_alternatives() -> None:
    block = {"grid": {"route": ["near", "far", "mid"]}, "fixed": {"route": "near"}}
    levels = search.compared_levels(block)
    assert search.compared_says(len(levels), search.level_names(levels)) == "3 alternatives the plan compares"


def test_a_study_with_fewer_combinations_than_the_product_says_so() -> None:
    assert search.compared_says(4, {"route": 2, "speed": 3}) == (
        "4 combinations of route and speed the plan compares (2 names of route x 3 names of speed; 4 of the 6 are in "
        "the study)")


def test_the_request_to_fit_names_the_combinations() -> None:
    from core.engine import _fit_request

    fit = {"seconds_per_setting": 3.0, "at_least": False, "settings": 20000, "settings_that_fit": 900, "limit_s": 28800.0,
           "search": True, "alternatives": 6, "alternatives_searched": 6, "per_alternative": 100, "probes": 0,
           "alternative_conditions": ["route", "speed"], "alternative_names": {"route": 2, "speed": 3}}
    text = _fit_request("too long", fit)
    assert "come from 6 combinations of route and speed the plan compares (2 names of route x 3 names of speed)" in text
    assert "6 alternatives" not in text
