"""A comparison's alternatives share the search's time evenly (core/optimise.py ``LevelClock``).

The alternatives of a comparison are searched one after another. Before, every alternative ran against the whole
limit, so the first one used all of it and the others were never evaluated (a recorded search: 3400 evaluations of
the first alternative, 0 of the second). Neutral toy objective only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from core import optimise
from core import optimise_search as osearch
from tests.test_optimise_runner import LocalExecutor, _block, _quest


def test_each_alternative_gets_an_even_share_of_the_time_left_when_it_starts() -> None:
    clock = optimise.LevelClock(deadline=100.0, levels=4)
    assert clock.until({"m": "a"}, now=0.0) == 25.0
    assert clock.until({"m": "a"}, now=10.0) == 25.0  # the same alternative keeps its end
    # the next one starts early (the first ended on its budget): the unused time goes to the ones left
    assert clock.until({"m": "b"}, now=10.0) == pytest.approx(10.0 + 90.0 / 3)


def test_one_search_without_alternatives_has_the_whole_limit() -> None:
    clock = optimise.LevelClock(deadline=50.0, levels=1)
    assert clock.until({}, now=0.0) == 50.0


def test_a_probe_of_the_first_alternative_after_its_share_is_in_the_next_ones_time() -> None:
    clock = optimise.LevelClock(deadline=100.0, levels=2)
    assert clock.until({"m": "a"}, now=0.0) == 50.0
    # the first alternative's own search past its share stops
    assert clock.until({"m": "a"}, now=60.0) == 50.0
    # the comparison's probe of the first alternative before the second is searched: the second's share, kept for it
    assert clock.until({"m": "a"}, now=60.0, probe=True) == 100.0
    assert clock.until({"m": "b"}, now=61.0) == 100.0


def test_a_comparison_never_ends_past_the_whole_limit() -> None:
    clock = optimise.LevelClock(deadline=30.0, levels=2)
    clock.until({"m": "a"}, now=0.0)
    assert clock.until({"m": "b"}, now=40.0) == 30.0


SLOW = '''\
import time


def run_cell(cell):
    time.sleep(0.25)
    shift = 1.0 if cell["family"] == "wide" else 3.0
    return {"f": (cell["x"] - shift) ** 2 + (cell["y"] + 1) ** 2}
'''


@pytest.mark.asyncio
async def test_a_slow_comparison_evaluates_every_alternative_within_the_limit(tmp_path: Path) -> None:
    root = _quest(tmp_path, SLOW)
    block = _block(fixed={"scale": 1.0, "family": "narrow"}, grid={"family": ["narrow", "wide"]},
                   evaluation_budget={"starts": 1, "per_start": 2000})
    block.pop("numerical_settings", None)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", {"optimisation": block},
                                    base_seed=0, timeout_s=40, at_once=4)
    record = json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))
    counts = {json.dumps(level["level"], sort_keys=True): level.get("evaluations") for level in record["compared"]["levels"]}
    assert len(counts) == 2, counts
    # (the second alternative's share also pays for the probes that compare it with the first)
    assert all(isinstance(n, int) and n >= 3 for n in counts.values()), counts
    assert run is not None


def test_a_comparison_whose_time_fits_one_search_searches_the_first_and_says_the_others_were_not() -> None:
    """``most``: the searches the time allowed fits. The alternatives after them are neither asked nor searched; their
    entries, the record's sentence and the record itself say so, and the record keeps the count for code/run.py."""
    from tests.test_compare_alternatives_fairly import _block, sim

    block = _block()
    every = osearch.run_sync(block, sim("objective"), seed=0)
    assert all(p.get("status") != osearch.NOT_SEARCHED for p in every["levels"]), "without a cut every one is searched"
    outcome = osearch.run_sync(block, sim("objective"), seed=0, most=1)
    searched = [p for p in outcome["levels"] if p.get("status") != osearch.NOT_SEARCHED]
    left = [p for p in outcome["levels"] if p.get("status") == osearch.NOT_SEARCHED]
    assert [p["level"] for p in searched] == [{"shape": "cup"}] and len(left) == 2
    assert all(p["evaluations"] == 0 and "the time allowed fits 1 search" in p["not_searched_because"] for p in left)
    assert not any(r["level"] != {"shape": "cup"} for r in outcome["rows"]), "nothing was evaluated at the others"
    record = osearch.best_design(outcome, block, seed=0)
    assert record["compared"]["searches_that_fit"] == 1
    assert "was not searched: the time allowed fits 1 search" in record["says"]
    assert "names no best alternative" in record["says"]


def test_a_search_smaller_than_a_search_needs_is_said_to_be_so_in_the_record() -> None:
    """``each`` below the evaluations a search needs (30 per number): the record and its sentence say the best design
    found may be far from the best, with or without alternatives; at or above it nothing is added (known negative)."""
    from tests.test_compare_alternatives_fairly import _block, sim

    block = _block()
    outcome = osearch.run_sync(block, sim("objective"), seed=0, most=1, each=5)
    record = osearch.best_design(outcome, block, seed=0)
    assert record["search_too_small"] == {"evaluations": 5, "least": 30}
    assert "fewer than the 30 a search over a design of 1 numbers needs" in record["says"]
    assert "the time allowed fits one search, of about 5 evaluations" in record["says"]
    alone = _block(fixed={"shape": "cup"}, grid={"x": [-4.0, 0.0, 4.0]})
    record = osearch.best_design(osearch.run_sync(alone, sim("none"), seed=0, each=5), alone, seed=0)
    assert record["search_too_small"]["evaluations"] == 5 and "may be far from the best" in record["says"]
    record = osearch.best_design(osearch.run_sync(alone, sim("none"), seed=0, each=30), alone, seed=0)
    assert "search_too_small" not in record and "may be far from the best" not in record["says"]
