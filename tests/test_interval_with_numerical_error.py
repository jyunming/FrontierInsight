"""An interval narrower than the numerical error FI measured at finer numerical settings is widened by it.

core/refinement_check.py ``numerical_errors`` / ``with_numerical_error`` and core/trial_table.py ``widened``: a result's
95% interval from its trials says nothing of the error of the numerical settings (a time step); when FI's check measured
that error and it is larger than the interval's half-width, every table and paper number built from the trial record
widens the interval by it and says so. An interval already wider than the error is left as it is. Neutral toy records."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core import paper_values, refinement_check, trend, trial_table


def _cell(key: str, a: float, values: list[float]) -> dict:
    return {"key": key, "cell": {"a": a, "b": "x"}, "metrics": {"y": {"values": values}}}


def _quest(tmp_path: Path, errors: dict[str, float]) -> Path:
    (tmp_path / "raw").mkdir(parents=True)
    cells = [_cell("a=1,b=x", 1.0, [1.0, 1.001, 0.999, 1.0]), _cell("a=2,b=x", 2.0, [2.0, 2.001, 1.999, 2.0]),
             _cell("a=3,b=x", 3.0, [3.0, 3.1, 2.9, 3.0])]
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    record = {"settings": {"dt": {"results": [{"setting": k, "result": "y", "error": e} for k, e in errors.items()]}}}
    (tmp_path / refinement_check.RECORD).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / refinement_check.RECORD).write_text(json.dumps(record), encoding="utf-8")
    return tmp_path


def _half(rows: list[dict], key: str) -> tuple[float, str]:
    row = next(r for r in rows if r["setting"] == key and r["metric"] == "y")
    return (row["ci_upper"] - row["ci_lower"]) / 2, row["method"]


def test_an_interval_narrower_than_the_numerical_error_is_widened_by_it_and_says_so(tmp_path: Path) -> None:
    rows = trial_table.rows(_quest(tmp_path, {"a=1,b=x": 0.05}))
    half, how = _half(rows, "a=1,b=x")
    assert abs(half - (0.05 + 0.0013)) < 0.0005 and refinement_check.WIDENED in how


def test_an_interval_wider_than_the_numerical_error_is_left_as_it_is(tmp_path: Path) -> None:
    rows = trial_table.rows(_quest(tmp_path, {"a=3,b=x": 0.01}))
    half, how = _half(rows, "a=3,b=x")
    assert abs(half - 0.13) < 0.01 and refinement_check.WIDENED not in how


def test_a_setting_not_run_again_takes_the_error_of_the_nearest_one_that_was(tmp_path: Path) -> None:
    cells = [_cell("a=1,b=x", 1.0, [1.0]), {"key": "a=1,b=z", "cell": {"a": 1.0, "b": "z"}, "metrics": {"y": {"values": [1.0]}}},
             _cell("a=2,b=x", 2.0, [2.0])]
    errors = {"y": {"by_setting": {"a=1,b=z": 0.5, "a=2,b=x": 0.1}, "largest": 0.5, "measured": 2}}
    out = {c["key"]: c["metrics"]["y"] for c in refinement_check.with_numerical_error(cells, errors)}
    assert out["a=1,b=x"]["numerical_error"] == 0.5 and out["a=1,b=x"]["numerical_error_measured"] is False
    assert out["a=2,b=x"]["numerical_error"] == 0.1 and out["a=2,b=x"]["numerical_error_measured"] is True


def test_without_the_checks_record_nothing_changes(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir(parents=True)
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": [_cell("a=1,b=x", 1.0, [1.0, 1.001, 0.999])]}),
                                                  encoding="utf-8")
    half, how = _half(trial_table.rows(tmp_path), "a=1,b=x")
    assert half < 0.01 and refinement_check.WIDENED not in how


def _with_plan(root: Path, metric: dict) -> Path:
    from core import frozen_protocol

    frozen_protocol.freeze(root, {"metrics": [metric]}, approved_by="a test", source="a test")
    return root


def test_a_widened_interval_stays_within_the_range_the_plan_says_the_result_cannot_leave(tmp_path: Path) -> None:
    plan = {"id": "y", "range": {"min": 0, "max": None, "physical": True}}
    row = trial_table.rows(_with_plan(_quest(tmp_path, {"a=1,b=x": 1.5}), plan))[0]
    assert row["ci_lower"] == 0.0 and row["ci_upper"] > 2.4 and refinement_check.WIDENED in row["method"]


def test_a_range_the_plan_only_expects_cuts_nothing(tmp_path: Path) -> None:
    plan = {"id": "y", "range": {"min": 0, "max": 2}}
    row = trial_table.rows(_with_plan(_quest(tmp_path, {"a=1,b=x": 1.5}), plan))[0]
    assert row["ci_lower"] < -0.4


def test_a_result_at_a_value_compared_inside_each_run_is_widened_by_its_own_error() -> None:
    cells = [{"key": "a=1,p=2", "cell": {"a": 1.0, "p": 2}, "level": {"p": 2}, "metrics": {"y": {"values": [1.0, 1.1]}}},
             {"key": "a=1,p=3", "cell": {"a": 1.0, "p": 3}, "level": {"p": 3}, "metrics": {"y": {"values": [1.0, 1.1]}}}]
    run = refinement_check._trial_runner.cell_key({"a": 1.0})
    errors = {"p=2: y": {"by_setting": {run: 0.5}, "largest": 0.5, "measured": 1}}
    out = refinement_check.with_numerical_error(cells, errors)
    assert out[0]["metrics"]["y"]["numerical_error"] == 0.5 and out[0]["metrics"]["y"]["numerical_error_measured"] is True
    assert "numerical_error" not in out[1]["metrics"]["y"]


def test_a_change_within_the_margin_of_a_few_trials_is_no_error_measured(tmp_path: Path) -> None:
    root = _quest(tmp_path, {})
    row = {"setting": "a=1,b=x", "result": "y", "error": 0.5, "values": [1.0, 1.025], "se": 0.01, "trials": 4}
    for change, kept in ((0.025, False), (0.04, True)):  # 2.5 and 4 standard errors; the margin of 4 trials is 3.18
        record = {"settings": {"dt": {"results": [{**row, "values": [1.0, 1.0 + change]}]}}}
        (root / refinement_check.RECORD).write_text(json.dumps(record), encoding="utf-8")
        assert bool(refinement_check.numerical_errors(root)) is kept


# --- a value each trial finds between two sides -------------------------------------------------------------------


def _between(tmp_path: Path, values: list[float], lows: list[float] | None, highs: list[float] | None,
             second: tuple[float, float, float] = (5.0, 4.5, 5.0)) -> Path:
    """Two settings whose trials return ``y`` with the two sides it lies between."""
    def metrics(vs: list[float], ls: list[float] | None, hs: list[float] | None) -> dict:
        given = {"y": vs, "y_low": ls, "y_high": hs}
        return {k: {"values": v, "trials": list(range(len(v)))} for k, v in given.items() if v is not None}

    n = len(values)
    cells = [{"key": "a=1", "cell": {"a": 1, "b": "x"}, "metrics": metrics(values, lows, highs)},
             {"key": "a=2", "cell": {"a": 2, "b": "x"}, "metrics": metrics(*([v] * n for v in second))}]
    (tmp_path / "raw").mkdir(parents=True)
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return tmp_path


def test_a_value_the_same_in_every_trial_reaches_to_the_two_sides_it_lies_between(tmp_path: Path) -> None:
    root = _between(tmp_path, [4.0] * 5, [3.0] * 5, [4.0] * 5)
    row = next(r for r in trial_table.rows(root) if r["setting"] == "a=1" and r["metric"] == "y")
    assert {"y_low", "y_high"} <= {r["metric"] for r in trial_table.rows(root)}  # the paper names the two sides
    assert (row["ci_lower"], row["ci_upper"]) == (3.0, 4.0) and trial_table.TO_SIDES in row["method"]
    text = paper_values.fill("{{v:y:mean_ci @ a=1}}", paper_values.load(root))[0]
    assert "4.0 (3.0 to 4.0 with its numerical error; the same in all 5 trials)" in text
    # said once for the paper, not beside every number
    assert "between two steps includes the gap between them." in paper_values.intervals_sentence(paper_values.load(root))


def test_the_sides_widen_an_interval_the_trials_spread_already_gives(tmp_path: Path) -> None:
    root = _between(tmp_path, [4.0, 4.1, 3.9, 4.0], [3.5, 3.6, 3.4, 3.5], [4.5, 4.6, 4.4, 4.5])
    row = next(r for r in trial_table.rows(root) if r["setting"] == "a=1" and r["metric"] == "y")
    assert abs((row["ci_upper"] - row["ci_lower"]) / 2 - (0.5 + 0.13)) < 0.01


@pytest.mark.parametrize("lows, highs", [(None, [4.5] * 3), ([4.2] * 3, [4.5] * 3), ([3.5, float("nan"), 3.5], [4.5] * 3),
                                         ([4.0] * 3, [4.0] * 3)])
def test_no_sides_when_one_is_missing_or_does_not_hold_the_value(tmp_path: Path, lows: list[float] | None,
                                                                highs: list[float]) -> None:
    rows = trial_table.rows(_between(tmp_path, [4.0] * 3, lows, highs))
    assert not any(trial_table.TO_SIDES in r["method"] for r in rows if r["setting"] == "a=1")


def test_a_change_no_larger_than_the_two_gaps_is_not_shown(tmp_path: Path) -> None:
    near = paper_values.load(_between(tmp_path / "near", [4.0] * 3, [3.0] * 3, [4.0] * 3, (4.5, 3.5, 4.5)))
    far = paper_values.load(_between(tmp_path / "far", [4.0] * 3, [3.0] * 3, [4.0] * 3, (9.0, 8.0, 9.0)))
    assert "no change beyond its 95% interval" in trend.trend_text(near, "y over a @ b=x")[0]
    assert "rises" in trend.trend_text(far, "y over a @ b=x")[0]


def test_a_change_beyond_the_gaps_that_face_each_other_is_shown(tmp_path: Path) -> None:
    rec = paper_values.load(_between(tmp_path, [4.0] * 3, [3.0] * 3, [4.0] * 3, (5.2, 5.2, 6.2)))
    text = trend.trend_text(rec, "y over a @ b=x")[0]
    assert "rises" in text and "+1.2 (1.2 to 3.2)" in text


def _alike(tmp_path: Path, per_setting: dict[float, list[float]], errors: dict[str, float]) -> paper_values.Records:
    (tmp_path / "raw").mkdir(parents=True)
    cells = [_cell(f"a={a:g},b=x", a, values) for a, values in per_setting.items()]
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    record = {"settings": {"dt": {"results": [{"setting": k, "result": "y", "error": e} for k, e in errors.items()]}}}
    (tmp_path / refinement_check.RECORD).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / refinement_check.RECORD).write_text(json.dumps(record), encoding="utf-8")
    rec = paper_values.load(tmp_path)
    assert rec is not None
    return rec


def test_a_number_alike_in_every_trial_has_a_numerical_error_and_no_confidence_interval(tmp_path: Path) -> None:
    rec = _alike(tmp_path / "one", {1.0: [0.9] * 40, 2.0: [2.0, 2.4, 1.6, 2.0]}, {"a=1,b=x": 0.05})
    assert paper_values.resolve("y:mean_ci @ a=1", rec).text == (
        "0.900 (0.850 to 0.950 with its numerical error; the same in all 40 trials)")
    assert paper_values.resolve("y:pm @ a=1", rec).text == "0.900 ± 0.050 (numerical error)"
    refused = paper_values.resolve("y:ci @ a=1", rec)
    assert not refused.filled and "not a confidence interval" in refused.hit.reason
    assert "95% CI" in paper_values.resolve("y:mean_ci @ a=2", rec).text, "trials that differ still have one"


def test_settings_that_each_hold_one_number_have_no_interval_over_them(tmp_path: Path) -> None:
    # What a solver leaves over is of the machine's rounding: a mean of it, never "95% CI ...; 80 trials".
    rest = _alike(tmp_path / "rest", {1.0: [3e-16] * 40, 2.0: [-1e-16] * 40}, {})
    assert paper_values.resolve("y:mean_ci @ a=all", rest).text == "1.000e-16 (mean over 2 settings)"
    # Two different numbers have no mean, and a third setting where nothing was measured does not change that.
    two = _alike(tmp_path / "two", {1.0: [0.9] * 40, 2.0: [0.7] * 40, 3.0: []}, {})
    assert not paper_values.resolve("y:mean_ci @ a=all", two).filled
