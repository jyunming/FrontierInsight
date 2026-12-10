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
