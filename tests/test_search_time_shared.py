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


def test_work_done_for_every_alternative_is_not_taken_from_the_first_ones_share() -> None:
    clock = optimise.LevelClock(deadline=100.0, levels=4)
    clock.after_shared_work(now=0.0)  # nothing is searched yet: nothing to give anew
    assert clock.until({"m": "a"}, now=0.0) == 25.0
    clock.after_shared_work(now=40.0)  # the coarse scan of all four took longer than one share
    assert clock.until({"m": "a"}, now=40.0) == pytest.approx(40.0 + 60.0 / 4)
    assert clock.until({"m": "b"}, now=55.0) == pytest.approx(55.0 + 45.0 / 3)
    clock.after_shared_work(now=55.0)  # a later alternative keeps the count of the ones left
    assert clock.until({"m": "b"}, now=56.0) == pytest.approx(55.0 + 45.0 / 3)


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


QUICK = '''\
def run_cell(cell):
    shift = float(len(cell["family"]))
    return {"f": (cell["x"] - shift) ** 2 + (cell["y"] + 1) ** 2}
'''


@pytest.mark.asyncio
async def test_the_scan_of_every_alternative_is_not_in_the_held_settings_share(tmp_path: Path, monkeypatch) -> None:
    """The recorded failure: 42 alternatives, a scan of 2.5 minutes, a share of 1.5: the setting the plan holds, first in
    the order, was stopped by the time limit after its baseline while every other one was searched. The share is read
    from the clock, not from how many designs a loaded machine got through."""
    given_anew: list[tuple[str, float, bool]] = []

    class Watched(optimise.LevelClock):
        def after_shared_work(self, now: float | None = None) -> None:
            before = self.ends.get(self.current)
            super().after_shared_work(now)
            if before is not None:
                scanned = (root / "raw" / "trials.json").is_file()
                given_anew.append((self.current, self.ends[self.current] - before, scanned))

    monkeypatch.setattr(optimise, "LevelClock", Watched)
    root = _quest(tmp_path, QUICK)
    block = _block(fixed={"scale": 1.0, "family": "narrow"}, grid={"family": ["narrow", "a", "bb"]},
                   evaluation_budget={"starts": 1, "per_start": 4})
    block.pop("numerical_settings", None)
    await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", {"optimisation": block},
                              base_seed=0, timeout_s=600, at_once=1)
    after_scan = [(level, longer) for level, longer, scanned in given_anew if scanned]
    assert after_scan and all(json.loads(level) == {"family": "narrow"} and longer > 0 for level, longer in after_scan)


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
    assert "no best alternative is named" in record["says"]


def test_a_search_smaller_than_a_search_needs_is_said_to_be_so_in_the_record() -> None:
    """``each`` below the evaluations a search needs (30 per number): the record and its sentence say the best design
    found may be far from the best, with or without alternatives; at or above it nothing is added (known negative)."""
    from tests.test_compare_alternatives_fairly import _block, sim

    block = _block()
    outcome = osearch.run_sync(block, sim("objective"), seed=0, most=1, each=5)
    record = osearch.best_design(outcome, block, seed=0)
    assert record["search_too_small"] == {"evaluations": 5, "least": 30}
    assert "fewer than the 30 a search over a design of 1 numbers needs" in record["says"]
    assert "FI's estimate of the time before the run fitted one search, of about 5 evaluations" in record["says"]
    assert "the time allowed fits one search" not in record["says"]
    alone = _block(fixed={"shape": "cup"}, grid={"x": [-4.0, 0.0, 4.0]})
    record = osearch.best_design(osearch.run_sync(alone, sim("none"), seed=0, each=5), alone, seed=0)
    assert record["search_too_small"]["evaluations"] == 5 and "may be far from the best" in record["says"]
    record = osearch.best_design(osearch.run_sync(alone, sim("none"), seed=0, each=30), alone, seed=0)
    assert "search_too_small" not in record and "may be far from the best" not in record["says"]


def test_a_search_too_small_says_the_count_was_fis_estimate_before_the_run_and_what_the_search_recorded() -> None:
    """The count a search is judged too small by is FI's estimate of the time before the run; the search may record more
    designs than that estimate fitted. The record's sentence names the estimate as such and gives the evaluations the
    searched alternative recorded, so the two numbers do not read as one contradicting the other. An estimate that fitted
    nothing beyond the coarse scan says so, never "about 0 evaluations"."""
    from tests.test_compare_alternatives_fairly import _block, sim

    block = _block()
    outcome = osearch.run_sync(block, sim("objective"), seed=0, most=1, each=5)
    record = osearch.best_design(outcome, block, seed=0)
    searched = [p for p in outcome["levels"] if p.get("status") != osearch.NOT_SEARCHED and not p.get("same_as")]
    recorded = sum(int(p["evaluations"]) for p in searched)
    assert recorded > 5
    assert (f"FI's estimate of the time before the run fitted about 5 evaluations for the search (it recorded "
            f"{recorded:,}), fewer than the 30 a search over a design of 1 numbers needs") in record["says"]
    assert "may be far from the best" in record["says"]
    alone = _block(fixed={"shape": "cup"}, grid={"x": [-4.0, 0.0, 4.0]})
    lone = osearch.run_sync(alone, sim("none"), seed=0, each=5)
    says = osearch.best_design(lone, alone, seed=0)["says"]
    assert f"fitted about 5 evaluations for the search (it recorded {int(lone['evaluations']):,})" in says
    nothing = osearch.run_sync(block, sim("objective"), seed=0, most=1, each=0)
    record = osearch.best_design(nothing, block, seed=0)
    assert record["search_too_small"] == {"evaluations": 0, "least": 30}
    assert "FI's estimate of the time before the run fitted no evaluation beyond the coarse scan" in record["says"]
    assert "about 0 evaluations" not in record["says"]


def test_a_search_that_recorded_only_its_start_is_never_headed_best_design_found() -> None:
    """FI's own count says the search evaluated one design, its start, and its best is that start: the record's sentence
    says so, never "Best design found" (with or without alternatives); an alternative that was searched and recorded
    only its start is not "the best design found over" the alternatives either. Known negative: a search that evaluated
    a second design keeps the headline."""
    from tests.test_optimise_runner import _f
    from tests.test_settings_at_the_best_design import _block as start_block

    alone = start_block(fixed={"scale": 1.0, "shape": "cup"}, grid={"scale": [1.0]})
    says = osearch.best_design(osearch.run_sync(alone, _f, seed=0, max_evaluations=1), alone, seed=0)["says"]
    assert says.startswith("The search reached the time limit before it evaluated any design but its starting design "
                           "(1 evaluation(s), of 80 allowed): x = 0, y = 0; f = 5 J."), says
    assert "Best design found" not in says and "not better" not in says
    two = osearch.best_design(osearch.run_sync(alone, _f, seed=0, max_evaluations=2), alone, seed=0)["says"]
    assert two.startswith("Best design found in 2 evaluation(s)"), two
    block = start_block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug", "bowl"]})
    outcome = osearch.run_sync(block, _f, seed=0, most=1, each=1, max_evaluations=1)
    says = osearch.best_design(outcome, block, seed=0)["says"]
    assert says.startswith("The search of shape = cup reached the time limit before it evaluated any design but its "
                           "starting design (1 evaluation(s), of 80 allowed): x = 0, y = 0; f = 5 J."), says
    assert "the plan allowed 240" not in says  # the comparison's merged budget (80 for each of 3), not this search's
    assert "Best design found" not in says and "best design found over" not in says
    assert "It is the best value recorded over 3 alternatives" in says
    assert says.count("may be far from the best") == 0
    assert ("fewer than the 60 a search over a design of 2 numbers needs to find a good one, and the search evaluated "
            "no design but its start.") in says


def test_the_reason_an_alternative_was_left_out_counts_the_designs_the_plan_names() -> None:
    """The one search that fits has none of its own beyond the coarse scan and the designs the plan names: the reason
    the alternatives after it were not searched names those designs instead of "about 0 evaluations"."""
    from tests.test_compare_alternatives_fairly import _block, sim

    block = _block()
    block["known_designs"] = [{"values": {"x": 4.0}, "source": "a corner"}, {"values": {"x": -4.0}, "source": "b"}]
    normalized, _why = __import__("core.optimisation_plan", fromlist=["x"]).normalize(block)
    outcome = osearch.run_sync(normalized, sim("objective"), seed=0, most=1, each=1)
    record = osearch.best_design(outcome, normalized, seed=0)
    assert record["search_too_small"]["evaluations"] == 0
    assert ("was not searched: FI's estimate of the time before the run fitted no evaluation beyond the coarse scan and "
            "the 2 designs the plan names, and the time there was went to the alternative before it") in record["says"]
    assert ("FI's estimate of the time before the run fitted no evaluation beyond the coarse scan and the 2 designs the "
            "plan names for the search") in record["says"]
    assert "about 0" not in record["says"] and "-1" not in record["says"]


def _one_evaluation_each(block: dict, evaluate) -> dict:
    """FI's real comparison (:func:`core.optimise_search.compare`) where each alternative's search is stopped by the time
    limit at its second evaluation: every alternative evaluates its start alone. The probes of the alternatives after the
    first are answered (they are outside every search's budget)."""
    gen = osearch.compare(block, seed=0)
    names = [str(v["name"]) for v in block["design_variables"]]
    used: dict[str, int] = {}
    request = next(gen)
    try:
        while True:
            if request["kind"] == "scan":
                reply: object = [{"design": {n: c[n] for n in names}, "values": evaluate(c), "reason": ""}
                                 for c in osearch.grid_cells(request["grid"])]
            elif request["kind"] == "evaluate_many":
                reply = [{"values": evaluate(r["cell"])} for r in request["requests"]]
            else:
                key = json.dumps(request.get("level"), sort_keys=True, default=str)
                if used.get(key, 0) >= 1:
                    reply = {"stop": "time"}
                else:
                    used[key] = used.get(key, 0) + 1
                    reply = {"values": evaluate(request["cell"])}
            request = gen.send(reply)
    except StopIteration as done:
        return done.value


def test_the_headline_of_a_search_that_recorded_only_its_start_counts_that_search_s_own_evaluations() -> None:
    """Two alternatives, each searched once (its start, then the time limit), the first wins at its start: the record's
    sentence about the winner's search gives that search's own count and budget (1 of 80), never the comparison's merged
    ones (2 of 160), which would say the search evaluated two designs."""
    from tests.test_optimise_runner import _f
    from tests.test_settings_at_the_best_design import _block as start_block

    def by_shape(cell: dict) -> dict:
        out = _f(cell)
        out["f"] *= {"cup": 1.0, "mug": 2.0}[cell["shape"]]  # the two alternatives give other results: both are searched
        return out

    block = start_block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug"]})
    outcome = _one_evaluation_each(block, by_shape)
    assert [(p["evaluations"], p["budget"], p.get("same_as")) for p in outcome["levels"]] == [(1, 80, None), (1, 80, None)]
    assert outcome["evaluations"] == 2 and outcome["budget"] == 160
    says = osearch.best_design(outcome, block, seed=0)["says"]
    assert says.startswith("The search of shape = cup reached the time limit before it evaluated any design but its "
                           "starting design (1 evaluation(s), of 80 allowed): x = 0, y = 0; f = 5 J."), says
    assert "2 evaluation(s)" not in says and "160" not in says


def test_alternatives_that_gave_the_results_of_a_search_that_recorded_only_its_start_follow_it_in_rows_and_headline() -> None:
    """The first alternative's search recorded only its start and the others gave its results at every probe
    (``same_as``): the winner is the first one (an alternative that only agreed has no best of its own, so it never wins),
    the headline says its search evaluated only its start, and every row is at the starting design. Pins that the rows
    and the headline read the same search."""
    from tests.test_optimise_runner import _f
    from tests.test_settings_at_the_best_design import _block as start_block

    block = start_block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug", "bowl"]})
    outcome = _one_evaluation_each(block, _f)  # _f does not read the shape: every alternative gives cup's results
    assert [p.get("same_as") for p in outcome["levels"]] == [None, {"shape": "cup"}, {"shape": "cup"}]
    assert all(p["best"] is None for p in outcome["levels"] if p.get("same_as"))
    assert outcome["best"]["level"] == {"shape": "cup"}
    record = osearch.best_design(outcome, block, seed=0)
    assert record["says"].startswith("The search of shape = cup reached the time limit before it evaluated any design "
                                     "but its starting design (1 evaluation(s), of 80 allowed)"), record["says"]
    assert "Best design found" not in record["says"]
    summary = {"cells": [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, "x": 0.0, "y": 0.0}}
                         for s in ("cup", "mug", "bowl")]}
    rows = osearch.at_best_plan(summary, record, block)[1]
    assert [(r["at"], r.get("kept")) for r in rows] == [("start", osearch.KIND_ONLY_START)] * 3
