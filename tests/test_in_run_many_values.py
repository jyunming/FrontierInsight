"""A run that goes through many values together: reading its numbers costs the numbers it returned, not every combination
of the lists (a run of 35 seconds took over an hour to be read)."""

import time

import pytest

from core import in_run
from core.trial_runner import CellRun, record_cells

LISTS = {"dose": [float(i) for i in range(21)], "k": list(range(1, 13)), "zone": [i / 10 for i in range(22)],
         "p": [i / 13 for i in range(1, 14)]}


def _returned(axes):
    levels = in_run.level_cells(LISTS)
    return {in_run.level_key(level): float(i) for i, level in enumerate(in_run.sub_levels(levels, axes))}


def test_numbers_over_some_of_many_values_are_read_quickly():
    levels = in_run.level_cells(LISTS)
    assert len(levels) == 72072
    values = {"y": _returned({"dose", "zone", "p"}), "spread": _returned({"dose", "zone", "p"}), "mean": 1.0}
    began = time.perf_counter()
    kept, why = in_run.read_returned(values, levels, "run_trial")
    assert why == "" and kept == values
    rows = [{"trial": i, "status": "ok", "values": kept} for i in range(10)]
    cells = in_run.summary_cells({"film": 1}, "film=1", 10, rows, levels)
    runs = record_cells([CellRun(key="film=1", cell={"film": 1}, planned=10, returncode=0, timed_out=False, stderr="",
                                 load_error="", rows=rows, levels=levels)])
    assert time.perf_counter() - began < 60  # over an hour before
    assert len(cells) == len(runs) == 1 + len(values["y"])
    assert cells[1]["metrics"]["y"]["values"] == [0.0] * 10


@pytest.mark.parametrize("key, level", [
    ("a=1, b = 2", {"a": 1, "b": 2}),                          # written with spaces
    ("b=2,a=1", {"a": 1, "b": 2}),                             # in another order
    ("b=2.0", {"b": 2}),                                       # one factor alone
    ("a=x,b=1,b=2", {"a": "x,b=1", "b": 2}),                   # a text value that holds a comma and an equals sign
    ("a=3,b=2", None), ("a=1,a=1", None), ("2", None), ("c=1", None),
])
def test_a_key_names_the_same_value_as_before(key, level):
    lists = {"a": [1, "x", "x,b=1"], "b": [1, 2]}
    levels = in_run.level_cells(lists)
    assert in_run._level_of(key, levels) == level
    assert in_run._level_of(key, list(levels)) == level        # the list of levels an older record wrote


def test_a_missing_or_unknown_value_is_still_refused():
    levels = in_run.level_cells({"a": [1, 2], "b": [1, 2]})
    assert "without b=2" in in_run.read_returned({"y": {"b=1": 1.0}}, levels, "run_trial")[1]
    assert "not one of the values" in in_run.read_returned({"y": {"b=1": 1.0, "b=9": 2.0}}, levels, "run_trial")[1]
