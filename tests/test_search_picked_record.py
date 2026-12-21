"""What FI's search record says of a value it picked among noisy evaluations (core/optimise_search.py ``picked_value``,
``best_design``; core/optimise.py ``summary_lines``).

A search's best value, and each compared alternative's, is the largest (or smallest) of many evaluations at the search's own
settings. With noise in them that pick sits above (or below) its design's own value. FI writes, when the search ends, what
the value was picked among (how many evaluations, how many distinct values, the picked row's own error) into the record, so
the report and the analysis read one fact; the record's own sentence and run.log say the pick for what it is. A value FI
knows is exact, or picked among one value only, is said as before. Neutral made-up topics: cups and mugs, their yield.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from core import optimisation_plan as op
from core import optimise
from core import optimise_search as osearch

BLOCK: dict[str, Any] = {
    "objective": {"quantity": "yield", "direction": "maximise", "unit": "kg"},
    "design_variables": [{"name": "x", "low": -5.0, "high": 5.0, "kind": "continuous"}],
    "fixed": {"shape": "cup"},
    "grid": {"shape": ["cup", "mug"]},
    "baseline": {"values": {"x": 0.0}, "source": "the design in use"},
    "numerical_settings": {"mesh": {"search": 0.5}},
    "evaluation_budget": {"starts": 1, "per_start": 14},
    "search_method": "bounded_local",
}


def _block(**changes: Any) -> dict[str, Any]:
    block = copy.deepcopy(BLOCK)
    block.update(changes)
    fixed, why = op.normalize(block)
    assert why is None, why
    return fixed


def _cups(error: float | None = 0.04):
    def f(cell: dict[str, Any]) -> dict[str, float]:
        x = cell["x"]
        shift = {"cup": 0.0, "mug": -0.3}[cell["shape"]]
        out = {"yield": 9.37 - (x - 1.0) ** 2 + shift}
        if error is not None:
            out["yield_error"] = error
        return out
    return f


def _best(outcome: dict[str, Any], block: dict[str, Any], **kw: Any) -> dict[str, Any]:
    """The record, as FI writes it with the keep list it gave the search (the objective's own error)."""
    return osearch.best_design(outcome, block, errors=["yield_error"], **kw)


def _outcome(error: float | None = 0.04, **changes: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    block = _block(**changes)
    keep = ["yield_error"]
    return osearch.run_sync(block, _cups(error), seed=0, results=[], keep=keep), block


# ---- the fact ------------------------------------------------------------------------------------------------------------


def test_the_fact_counts_the_rows_the_best_is_picked_among() -> None:
    block = {"objective": {"quantity": "yield", "direction": "maximise"}}
    rows = [
        {"n": 1, "status": "ok", "feasible": True, "stage": "scan", "objective": 3.0, "level": {"shape": "cup"}},
        {"n": 2, "status": "ok", "feasible": True, "stage": "local", "objective": 4.0, "level": {"shape": "cup"},
         "results": {"yield_error": 0.2}},
        {"n": 3, "status": "ok", "feasible": True, "stage": "local", "objective": 3.0, "level": {"shape": "cup"}},
        {"n": 4, "status": "failed", "feasible": False, "stage": "local", "objective": None, "level": {"shape": "cup"}},
        {"n": 5, "status": "ok", "feasible": False, "stage": "local", "objective": 9.0, "level": {"shape": "cup"}},
        {"n": 6, "status": "ok", "feasible": True, "stage": "reference", "objective": 8.0, "level": {"shape": "cup"}},
        {"n": 7, "status": "ok", "feasible": True, "stage": "local", "objective": 5.0, "level": {"shape": "mug"}},
    ]
    cup = osearch.picked_value(rows, block, {"shape": "cup"}, "yield_error")
    assert cup == {"among": 3, "scan": 1, "distinct": 2, "error": 0.2, "evaluation": 2}
    assert osearch.picked_value(rows, block, {"shape": "cup"})["error"] is None, "no name FI kept: no error is read"
    every = osearch.picked_value(rows, block, None, "yield_error")
    assert every["among"] == 4 and every["evaluation"] == 7 and every["error"] is None
    smallest = osearch.picked_value(rows, {"objective": {"quantity": "yield", "direction": "minimise"}}, {"shape": "cup"})
    assert smallest["evaluation"] == 1, "the first of two equal values, as the search picks"
    assert osearch.picked_value(rows, block, {"shape": "bowl"}) is None


def test_the_quantile_of_a_pick_is_fis_own() -> None:
    """This file runs alone in a quest and cannot import FI: its quantile must stay core/extremes.py's."""
    from core import extremes

    for m in (1, 2, 7, 300, 9000):
        assert osearch.z_simultaneous(m) == pytest.approx(extremes.z_simultaneous(m), rel=1e-12)


def test_the_record_keeps_the_fact_on_the_best_and_on_each_alternative() -> None:
    outcome, block = _outcome()
    record = _best(outcome, block, seed=0, entry="run_trial")
    fact = record["best"]["picked"]
    assert fact["among"] == sum(1 for r in outcome["rows"] if r["status"] == "ok" and r["feasible"])
    assert fact["of"] == outcome["evaluations"] and fact["error"] == 0.04 and fact["distinct"] > 1
    for p in record["compared"]["levels"]:
        if p.get("best"):
            assert p["best"]["picked"]["of"] == p["evaluations"]
            assert p["best"]["picked"]["evaluation"] == p["best"]["evaluation"]


WORDS = "the largest of {n} evaluations at the search's settings, which can sit above its design's own value"


def test_the_records_sentence_says_the_winner_and_each_alternative_are_picks() -> None:
    outcome, block = _outcome()
    record = _best(outcome, block, seed=0, entry="run_trial")
    n = record["best"]["picked"]["among"]
    assert f"({WORDS.format(n=n)}; one evaluation's standard error 0.04 kg)" in record["says"]
    assert "kg, one evaluation's standard error 0.04 kg" in record["says"]
    assert ("Each value given with its error (or a note that it has none) is the largest of that alternative's "
            "evaluations at the search's settings, which can sit above its design's own value.") in record["says"]
    assert "evaluated again" not in record["says"], "written before FI's check: it says nothing of it"


def test_run_log_says_the_winner_and_each_alternative_are_picks() -> None:
    outcome, block = _outcome()
    record = _best(outcome, block, seed=0, entry="run_trial")
    lines = optimise.summary_lines(record)
    n = record["best"]["picked"]["among"]
    best = next(x for x in lines if x.startswith("[optimise] best design:"))
    assert best.endswith(f"({WORDS.format(n=n)}; one evaluation's standard error 0.04 kg)")
    each = next(x for x in lines if "Best of each:" in x)
    assert "kg, one evaluation's standard error 0.04 kg" in each
    assert each.endswith("Each value given with its error (or a note that it has none) is the largest of that "
                         "alternative's evaluations at the search's settings, which can sit above its design's own value.")


def test_no_error_recorded_is_said_so() -> None:
    outcome, block = _outcome(error=None)
    record = _best(outcome, block, seed=0, entry="run_trial")
    n = record["best"]["picked"]["among"]
    assert f"({WORDS.format(n=n)}; its error was not recorded)" in record["says"]
    assert "kg, its error not recorded" in record["says"]
    zero, block = _outcome(error=0.0)
    record = _best(zero, block, seed=0, entry="run_trial")
    assert "its error was returned as 0, but the objective is not declared exact" in record["says"]


def test_a_minimised_objective_says_smallest_and_below() -> None:
    outcome, block = _outcome(objective={"quantity": "yield", "direction": "minimise", "unit": "kg"})
    record = _best(outcome, block, seed=0, entry="run_trial")
    n = record["best"]["picked"]["among"]
    assert (f"(the smallest of {n} evaluations at the search's settings, which can sit below its design's own value; "
            "one evaluation's standard error 0.04 kg)") in record["says"]
    assert "largest" not in record["says"] and "above its design" not in record["says"]


def _says_without_fact(outcome: dict[str, Any], block: dict[str, Any], **kw: Any) -> str:
    return _best(outcome, block, seed=0, **kw)["says"]


def test_guard_an_exact_objective_a_run_cell_without_error_and_one_value_say_what_they_said() -> None:
    outcome, block = _outcome(error=None)
    plain = _says_without_fact(outcome, block)
    assert "the largest of" not in plain, "no entry given: nothing is said of the pick (as before)"
    assert _says_without_fact(outcome, block, entry="run_cell") == plain
    assert _says_without_fact(outcome, block, entry="run_trial", exact=True) == plain
    record = _best(outcome, block, seed=0, entry="run_trial", exact=True)
    assert record["best"]["picked"]["exact"] is True
    # a run_cell code that returns an error above 0: the words
    with_error, block = _outcome(error=0.04)
    assert "the largest of" in _says_without_fact(with_error, block, entry="run_cell")

    def flat(cell: dict[str, Any]) -> dict[str, float]:
        return {"yield": 7.0, "yield_error": 0.5}

    block = _block()
    one = osearch.run_sync(block, flat, seed=0, results=[], keep=["yield_error"])
    assert "the largest of" not in _says_without_fact(one, block, entry="run_trial")


def test_guard_an_error_too_small_to_move_the_printed_digits_says_nothing() -> None:
    outcome, block = _outcome(error=1e-12)
    says = _says_without_fact(outcome, block, entry="run_trial")
    assert "the largest of" not in says and "standard error" not in says


def test_a_float_that_happens_to_be_whole_is_judged_by_the_digits_it_is_printed_with() -> None:
    """A value of 1.0 or 10.0 prints as "1" or "10", but a value its error could move it to (10.28) prints with its
    significant digits: the error is judged against those digits, not against the units digit."""
    fact = {"among": 6, "distinct": 6, "error": 0.02}
    assert osearch.z_simultaneous(6) * 0.02 > 0.0005
    assert osearch.picked_kind(fact, 1.0, entry="run_trial", digits=4) == "error"
    assert osearch.picked_kind({"among": 20, "distinct": 20, "error": 0.1}, 10.0, entry="run_trial", digits=4) == "error"
    assert osearch.picked_kind({"among": 20, "distinct": 20, "error": 0.1}, 10.01, entry="run_trial", digits=4) == "error"
    # a whole number FI holds as a whole number (an int, a count) is printed whole: half a unit is its digit
    assert osearch.picked_kind({"among": 20, "distinct": 20, "error": 0.1}, 10, entry="run_trial", digits=4) == ""
    assert osearch.picked_kind({"among": 20, "distinct": 20, "error": 0.2}, 10, entry="run_trial", digits=4) == "error"


def test_the_record_names_the_entry_point_it_was_said_by() -> None:
    """The entry point that decides the words is kept on the record itself, so a caller that gives no ``extra`` (code/run.py)
    still writes it, and run.log made from that record says the same as the record's sentence."""
    outcome, block = _outcome(error=None)
    record = osearch.best_design(outcome, block, seed=0, entry="run_trial")
    assert record["entry"] == "run_trial"
    best = next(x for x in optimise.summary_lines(record) if x.startswith("[optimise] best design:"))
    assert best.endswith("its error was not recorded)")


def test_a_best_value_recorded_at_the_start_alone_is_said_as_a_pick_too(monkeypatch) -> None:
    """When FI's count says the winner's search evaluated only its start, the record says so; the value it gives is still
    the largest of every alternative's evaluations, and the alternatives' notes are said by the same entry point."""
    outcome, block = _outcome(error=None)
    monkeypatch.setattr(osearch, "_best_only_start", lambda _o, _b: ("its search evaluated only its start", "only_start"))
    record = _best(outcome, block, seed=0, entry="run_trial")
    n = record["best"]["picked"]["among"]
    assert f"({WORDS.format(n=n)}; its error was not recorded)" in record["says"]
    assert "kg, its error not recorded" in record["says"]
