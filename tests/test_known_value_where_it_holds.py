"""A true value the plan gives can hold in some settings and not in others (``known_value.holds_when``).

Without a place to say so FI judged an estimate against it everywhere: an estimate that reaches the value only past a
threshold was called grossly wrong below it, and withheld from the paper. Neutral toy records."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

import pytest

from core import frame_table, metric_spec, paper_values, trial_checks

KNOWN = {"true_value": 2.0, "estimate": "est", "standard_error": "est_se", "interval": ["est_lo", "est_hi"], "level": 0.95}
METRIC = {"id": "est", "estimand": "the plateau", "kind": "mean", "unit": "one trial", "known_value": KNOWN}


def _protocol(**known: Any) -> dict[str, Any]:
    return {"grid": {"load": [1, 2, 3]}, "runs_per_setting": 40, "metrics": [{**METRIC, "known_value": {**KNOWN, **known}}]}


def _cells(wrong_at: tuple[int, ...] = ()) -> list[dict[str, Any]]:
    """At load 1 the estimate has not reached its plateau (0.5); at 2 and 3 it is 2, or 3 where ``wrong_at`` says so."""
    out = []
    for load in (1, 2, 3):
        rng = random.Random(load)
        centre = 3.0 if load in wrong_at else 0.5 if load == 1 else 2.0
        est = [rng.gauss(centre, 0.1) for _ in range(40)]
        values = {"est": est, "est_se": [0.1] * 40, "est_lo": [v - 0.196 for v in est], "est_hi": [v + 0.196 for v in est]}
        out.append({"key": f"load={load}", "cell": {"load": load},
                    "metrics": {k: {"values": v, "trials": list(range(40))} for k, v in values.items()}})
    return out


def _judged(cells: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    return {q.kind: q for q in trial_checks.calibration(cells, protocol).quantities}


def test_an_estimate_is_judged_only_where_the_value_holds() -> None:
    everywhere, there = _judged(_cells(), _protocol()), _judged(_cells(), _protocol(holds_when={"load": [2, 3]}))
    assert everywhere["bias"].fault and not there["bias"].fault and not there["coverage"].fault
    assert [s.key for s in there["bias"].settings] == ["load=2", "load=3"]


def test_a_wrong_estimate_where_the_value_holds_is_still_a_fault() -> None:
    assert _judged(_cells(wrong_at=(3,)), _protocol(holds_when={"load": [2, 3]}))["bias"].fault


def test_the_standard_errors_are_judged_in_every_setting() -> None:
    assert len(_judged(_cells(), _protocol(holds_when={"load": [2, 3]}))["se_ratio"].settings) == 3


def test_the_paper_gets_no_true_value_where_it_does_not_hold(tmp_path: Path) -> None:
    protocol = _protocol(holds_when={"load": 2})
    metrics, why = metric_spec.normalize(protocol["metrics"])
    assert why is None and metrics is not None
    protocol["metrics"] = metrics
    assert paper_values.known_truth(protocol, "est", {"load": 2}) == 2.0
    assert paper_values.known_truth(protocol, "est", {"load": 1}) is None and paper_values.known_truth(protocol, "est") == 2.0


@pytest.mark.parametrize("when, cell, holds", [(None, {"a": 1}, True), ({"a": 2}, {"a": 2}, True), ({"a": "23"}, {"a": 2}, False), ({"a": [1, 2]}, {"a": 2.0}, True), ({"a": ["1"]}, {"a": 1}, True),
                                               ({"a": [1]}, {"a": 3}, False), ({"a": [1]}, {"b": 1}, False),
                                               ({"a": [1], "b": ["x"]}, {"a": 1, "b": "y"}, False)])
def test_where_a_value_holds(when: Any, cell: dict[str, Any], holds: bool) -> None:
    assert frame_table.holds(when, cell) is holds


def test_a_plan_that_names_a_setting_it_does_not_run_is_told_so() -> None:
    assert not metric_spec.known_value_problems(_protocol(holds_when={"load": [2, 3]}))
    (gone,) = metric_spec.known_value_problems(_protocol(holds_when={"load": [2, 9]}))
    (none,) = metric_spec.known_value_problems(_protocol(holds_when={"speed": [2]}))
    assert not metric_spec.known_value_problems(_protocol(holds_when={"load": 2}))  # as a plan may write one value
    assert "load=9" in gone and "neither a grid parameter" in none


def test_a_malformed_place_is_refused() -> None:
    bad = copy.deepcopy(METRIC)
    bad["known_value"]["holds_when"] = "past the threshold"
    assert "holds_when" in str(metric_spec.normalize([bad])[1])
