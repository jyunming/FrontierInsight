"""FI's own table of what every trial gave, per setting (replay of suite r9k first_order_kinetics: the analysis and the
paper gave the OLS Ea SD at 8% noise and 5 points as 1,920; the 400 trials give 1,849.0)."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any

import pytest

from core import frame_table
from core import stats
from core import trial_table

FIXTURE = Path(__file__).parent / "fixtures" / "trial_table_r9k"
FIVE = "concentration_noise_sd_fraction_of_c0=0.08,n_time_points=5"


def _quest(tmp_path: Path) -> Path:
    shutil.copytree(FIXTURE, tmp_path, dirs_exist_ok=True)
    return tmp_path


def _row(table: list[dict[str, Any]], setting: str, metric: str) -> dict[str, Any]:
    return next(r for r in table if r["setting"] == setting and r["metric"] == metric)


def test_r9k_s_sd_comes_from_the_trials(tmp_path: Path) -> None:
    table = trial_table.rows(_quest(tmp_path))
    row = _row(table, FIVE, "ols_Ea_hat_J_mol")
    assert row["n"] == 400 and round(row["sd"], 1) == 1849.0
    assert row["method"] == "t interval of the mean" and row["ci_lower"] < row["mean"] < row["ci_upper"]


def test_index_and_constant_values_are_left_out(tmp_path: Path) -> None:
    metrics = {r["metric"] for r in trial_table.rows(_quest(tmp_path))}
    assert "trial_id" not in metrics  # 0..399 in every setting
    assert "noise_level" not in metrics  # the same in every trial of every setting


def _write_cells(root: Path, cells: list[dict[str, Any]]) -> Path:
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return root


def test_a_count_that_gave_0_1_2_in_some_order_is_a_result_not_a_trial_index(tmp_path: Path) -> None:
    # A count per trial that happened to give 0, 1 and 2 once each in every setting: sorted, the values read as a trial
    # index, and the old table dropped a real result. FI's record says which trial each value came from; the count does
    # not equal its trial's number, so it is kept.
    cells = [{"cell": {"load": load}, "key": f"load={load}",
              "metrics": {"defects": {"values": vals, "trials": [0, 1, 2]},
                          "width": {"values": [1.5, 1.7, 1.6], "trials": [0, 1, 2]}}}
             for load, vals in ((1, [2.0, 0.0, 1.0]), (2, [1.0, 2.0, 0.0]))]
    root = _write_cells(tmp_path, cells)
    assert {r["metric"] for r in trial_table.rows(root)} == {"defects", "width"}


def test_a_value_equal_to_its_own_trial_number_in_every_trial_is_the_trial_index(tmp_path: Path) -> None:
    cells = [{"cell": {"load": load}, "key": f"load={load}",
              "metrics": {"trial_id": {"values": [0.0, 1.0, 2.0], "trials": [0, 1, 2]},
                          "width": {"values": [1.5, 1.7, 1.6], "trials": [0, 1, 2]}}}
             for load in (1, 2)]
    assert {r["metric"] for r in trial_table.rows(_write_cells(tmp_path, cells))} == {"width"}
    # one setting where it is not its trial's number (another trial order) and it is a result again
    cells[1]["metrics"]["trial_id"] = {"values": [1.0, 0.0, 2.0], "trials": [0, 1, 2]}
    assert "trial_id" in {r["metric"] for r in trial_table.rows(_write_cells(tmp_path, cells))}


def test_a_result_the_plan_declares_is_never_taken_for_the_trial_index(tmp_path: Path) -> None:
    # A 0/1 flag with two trials that gave 0 in trial 0 and 1 in trial 1 of every setting equals its trial numbers; the
    # plan declares it a result, so it stays in the table.
    cells = [{"cell": {"load": load}, "key": f"load={load}",
              "metrics": {"flag": {"values": [0.0, 1.0], "trials": [0, 1]},
                          "width": {"values": [1.5, 1.7], "trials": [0, 1]}}}
             for load in (1, 2)]
    root = _write_cells(tmp_path, cells)
    plan = {"metrics": [{"id": "flag", "kind": "proportion", "estimand": "chance a part is flagged", "unit": "one part"}]}
    results = trial_table.declared_results(plan)
    assert {r["metric"] for r in trial_table.rows(root, (), (), results)} == {"flag", "width"}
    # what the plan does not declare and equals the trial numbers is the index (the limit of the record's own fact)
    assert {r["metric"] for r in trial_table.rows(root)} == {"width"}


def test_without_trial_numbers_in_the_record_nothing_is_taken_for_a_trial_index(tmp_path: Path) -> None:
    # an older record: no value says which trial it came from, so the values' pattern decides nothing
    cells = [{"cell": {"load": 1}, "key": "load=1", "metrics": {"trial_id": {"values": [0.0, 1.0, 2.0]},
                                                               "width": {"values": [1.5, 1.7, 1.6]}}}]
    assert "trial_id" in {r["metric"] for r in trial_table.rows(_write_cells(tmp_path, cells))}


def test_a_value_the_plan_declares_a_proportion_gets_a_wilson_interval(tmp_path: Path) -> None:
    cells = [{"cell": {"m": m}, "key": f"m={m}", "metrics": {"any_false_discovery": {"values": vals}}}
             for m, vals in ((20, [0, 1, 1, 0, 1]), (200, [1, 1, 1, 0, 1]))]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    row = _row(trial_table.rows(tmp_path, (), {"any_false_discovery"}), "m=20", "any_false_discovery")
    assert row["method"] == "Wilson" and (row["ci_lower"], row["ci_upper"]) == stats.wilson_interval(3, 5)
    # a result the plan names without calling it a proportion keeps its t interval, and the method column says so
    row = _row(trial_table.rows(tmp_path, (), (), {"any_false_discovery"}), "m=20", "any_false_discovery")
    assert row["method"].startswith("t interval of the mean") and "does not declare" in row["method"]
    # without the plan's word the record says it too: every trial of the study gave 0 or 1, and one setting gave both
    row = _row(trial_table.rows(tmp_path), "m=20", "any_false_discovery")
    assert row["method"] == "Wilson" and (row["ci_lower"], row["ci_upper"]) == stats.wilson_interval(3, 5)


@pytest.mark.parametrize("elsewhere", [[2, 0, 1], [0.4, 1, 0]])
def test_a_result_with_another_value_anywhere_keeps_its_t_interval(tmp_path: Path, elsewhere: list[float]) -> None:
    # a code of three states and a fraction worked out inside each trial: their mean is no share of the trials
    cells = [{"cell": {"m": m}, "key": f"m={m}", "metrics": {"outcome": {"values": vals}}}
             for m, vals in ((20, [0, 1, 1, 0, 1]), (200, elsewhere))]
    row = _row(trial_table.rows(_write_cells(tmp_path, cells)), "m=20", "outcome")
    assert row["method"].startswith("t interval of the mean") and "does not declare" in row["method"]


def test_a_result_each_setting_fixes_at_0_or_1_is_no_share_of_its_trials() -> None:
    fixed = [{"metrics": {"above": {"values": [0, 0, 0]}}}, {"metrics": {"above": {"values": [1, 1, 1]}}}]
    assert frame_table.yes_no_results(fixed) == frozenset()
    mixed = [*fixed, {"metrics": {"above": {"values": [0, float("nan"), 1]}}}]
    assert frame_table.yes_no_results(mixed) == {"above"}  # a trial that gave no number says nothing
    worked_out = [{"metrics": {"above": {"values": [v], "derived": True}}} for v in (0, 1)]
    assert frame_table.yes_no_results(worked_out) == frozenset()
    number = [{"metrics": {"above": {"values": [0, 1], "trials": [0, 1]}}}] * 2
    assert frame_table.yes_no_results(number) == frozenset()  # the number FI gave each of the two trials
    outcome = [*number, {"metrics": {"above": {"values": [1, 0], "trials": [0, 1]}}}]
    assert frame_table.yes_no_results(outcome) == {"above"}


def test_the_file_and_the_writer_s_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path)
    table = trial_table.write(root)
    text = (root / "paper" / "results_table.md").read_text(encoding="utf-8")
    assert f"| {FIVE} | ols_Ea_hat_J_mol | 400 |" in text and "| 1849 |" in text
    assert len(table) <= trial_table.WRITER_MAX_ROWS and "| 1849 |" in trial_table.write_note(table)
    monkeypatch.setattr(trial_table, "WRITER_MAX_ROWS", len(table) - 1)
    assert trial_table.write_note(table) == ""
    assert trial_table.write(tmp_path / "none") == [] and not (tmp_path / "none" / "paper").exists()


def test_the_writer_gets_the_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_disclosure import _engine

    seen: list[str] = []

    async def fake_chat(self: Any, messages: Any, **kw: Any) -> str:
        seen.append(messages[-1]["content"] if isinstance(messages, list) else str(messages))
        return "# T\n\n## Results\nThe OLS SD was 1,849.0 J/mol.\n\n## Limitations\nNone.\n"

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    root = _quest(tmp_path)
    eng = _engine(root)
    asyncio.run(eng._node_write({"topic": "t", "title": "t", "iteration": 0,  # type: ignore[arg-type]
                                 "exec_result": {"returncode": 0}, "result_json": {"x": 1.5}}))
    assert (root / "paper" / "results_table.md").exists()
    assert any("FI's table of what every trial gave" in p and "| 1849 |" in p for p in seen)


def test_malformed_records_are_skipped_not_fatal(tmp_path: Path) -> None:
    cells = [{"cell": {"m": 1}, "key": "m=1", "metrics": {"loss": 0.05, "x": {"values": 3.0},
                                                          "y": {"values": [1.0, float("nan"), 2.0, "a", None]}}},
             {"cell": {"m": 2}, "key": "m=2", "metrics": {"y": {"values": [4.0, 5.0]}}}]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}).replace("NaN", "NaN"), encoding="utf-8")
    table = trial_table.rows(tmp_path)
    assert {r["metric"] for r in table} == {"y"} and _row(table, "m=1", "y")["n"] == 2
    assert "nan" not in trial_table.markdown(table)




def _left_out_quest(tmp_path: Path, record: str = "RESULT_CHECK.json") -> Path:
    cells = [{"cell": {"m": m}, "key": f"m={m}",
              "metrics": {"est": {"values": [1.0 + m, 2.0 + m, 3.5]}, "gone": {"values": [float(m), m * 2.0, 7.0 * m]}}}
             for m in (1, 2)]
    (tmp_path / "raw").mkdir(parents=True)
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (tmp_path / "needs").mkdir()
    (tmp_path / "needs" / record).write_text(
        json.dumps({"removed_quantities": ["gone"], "note": "typed into the code"}), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("record", ["RESULT_CHECK.json", "TYPED_RESULTS_CHECK.json"])
def test_a_quantity_fi_left_out_is_in_no_table_shown_to_the_writer(tmp_path: Path, record: str) -> None:
    from core import results_by_setting
    root = _left_out_quest(tmp_path, record)
    assert {r["metric"] for r in trial_table.rows(root)} == {"est"}
    note = trial_table.write(root)
    assert {r["metric"] for r in note} == {"est"}
    assert "gone" not in (root / "paper" / "results_table.md").read_text(encoding="utf-8")
    plan = {"metrics": [{"id": "est", "kind": "mean"}, {"id": "gone", "kind": "mean"}]}
    built = results_by_setting.write(root, plan)
    assert built is not None and "gone" not in json.dumps(built.references, default=str)
    for rel in ("paper/results_by_setting.md", "paper/results_by_setting.csv", ".fi/results_table.md"):
        f = root / rel
        if f.is_file():
            assert "gone" not in f.read_text(encoding="utf-8"), rel
    # FI's own record is unchanged
    assert "gone" in (root / "raw" / "trials.json").read_text(encoding="utf-8")


def test_without_a_left_out_record_the_same_quantity_is_tabulated(tmp_path: Path) -> None:
    root = _left_out_quest(tmp_path)
    (root / "needs" / "RESULT_CHECK.json").unlink()
    assert {r["metric"] for r in trial_table.rows(root)} == {"est", "gone"}


def _one_trial_per_setting(root: Path) -> Path:
    """A deterministic study: 6 settings, one trial each; ``score`` varies across settings, ``unit`` is 3.5 everywhere."""
    cells = [{"cell": {"size": k}, "key": f"size={k}", "metrics": {"score": {"values": [2 + k * 0.25]}, "unit": {"values": [3.5]}}}
             for k in (1, 2, 3, 4, 5, 6)]
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return root


def test_one_trial_per_setting_is_tabulated_without_an_interval(tmp_path: Path) -> None:
    table = trial_table.rows(_one_trial_per_setting(tmp_path))
    assert {r["metric"] for r in table} == {"score"}  # 'unit' is the same number in every trial of every setting
    assert [r["n"] for r in table] == [1] * 6 and [r["mean"] for r in table] == [2 + 0.25 * k for k in (1, 2, 3, 4, 5, 6)]
    assert all(r["ci_lower"] is None and r["ci_upper"] is None for r in table)  # no interval is invented


def test_a_value_constant_in_every_setting_is_left_out_of_the_per_setting_tables(tmp_path: Path) -> None:
    from core import results_by_setting

    root = _one_trial_per_setting(tmp_path)
    _rows, built = results_by_setting.from_quest(root, None)
    assert built is not None and [t.value for t in built.tables] == ["score"]
    text = results_by_setting.markdown(built.tables[0])
    assert "| 3 | 1 | 2.75 |  |" in text  # the value with no interval, and no SD of one trial
    assert "no table of their own" not in "\n".join(built.notes)
    assert results_by_setting.paper_block(built) != ""


def test_several_trials_per_setting_that_agree_inside_each_setting_are_still_left_out(tmp_path: Path) -> None:
    cells = [{"cell": {"size": k}, "key": f"size={k}", "metrics": {"echo": {"values": [float(k)] * 3}}} for k in (1, 2, 3)]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    assert trial_table.rows(tmp_path) == []


# --- a result the plan declares the largest of several candidates (core/extremes.py) ----------------------------------

_TOP_PLAN = {"grid": {"temperature": [300, 350]},
             "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}]}


def _top_cells() -> list[dict[str, Any]]:
    # Two runs per setting that ran different designs (their design records differ): the mean of the two is the value of
    # neither design.
    return [{"cell": {"temperature": t}, "key": f"temperature={t}", "planned": 2, "ok": 2, "failed": 0,
             "metrics": {"peak_yield": {"values": [a, b], "trials": [0, 1]},
                         "peak_yield_error": {"values": [0.01, 0.01], "trials": [0, 1]},
                         "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]}}}
            for t, a, b in ((300, 1.0, 2.0), (350, 4.0, 3.0))]


def test_a_declared_largest_is_tabulated_as_fis_value_not_as_a_mean_over_runs(tmp_path: Path) -> None:
    root = _write_cells(tmp_path, _top_cells())
    table = trial_table.rows(root, protocol=_TOP_PLAN)
    row = _row(table, "temperature=300", "peak_yield")
    assert row["mean"] == pytest.approx(2.0), "the larger candidate, not the mean 1.5"
    assert row["bound"] == pytest.approx(2.0 - NormalDist().inv_cdf(1 - 0.05 / 2) * 0.01)
    assert row["method"].startswith("at least") and row["n"] == 2
    assert {r["metric"] for r in table} == {"peak_yield"}, "its error and design record are not results of their own"
    text = trial_table.markdown(table)
    assert "at least 1.9" in text and "FI's own value" in text
    # without the plan the same record is tabulated as before (a mean per setting)
    assert _row(trial_table.rows(root), "temperature=300", "peak_yield")["mean"] == pytest.approx(1.5)


def test_a_precision_target_on_a_declared_largest_is_held_to_its_reported_candidate(tmp_path: Path) -> None:
    root = _write_cells(tmp_path, _top_cells())
    got = trial_table.per_setting_precision(root, "peak_yield", 0.05, protocol=_TOP_PLAN)
    assert got is not None and got["settings"] == 2 and got["met"] == 2
    assert got["widest"] == pytest.approx(NormalDist().inv_cdf(1 - 0.05 / 2) * 0.01)  # z over its 2 candidates
    assert trial_table.per_setting_precision(root, "peak_yield", 0.001, protocol=_TOP_PLAN)["met"] == 0


def test_a_precision_target_on_an_at_least_bound_uses_the_distance_the_bound_is_reported_at(tmp_path: Path) -> None:
    # Ten candidates judged together: the reported bound sits z_m x se below its point (z_10 = 2.576), not 1.96 x se, so a
    # target between the two is not met.
    cells = [{"cell": {"temperature": 300}, "key": "temperature=300", "planned": 10, "ok": 10, "failed": 0,
              "metrics": {"peak_yield": {"values": [1.0 + 0.001 * i for i in range(10)], "trials": list(range(10))},
                          "peak_yield_error": {"values": [0.012] * 10, "trials": list(range(10))},
                          "peak_yield_design_steps": {"values": [float(i) for i in range(10)], "trials": list(range(10))}}}]
    plan = {"grid": {"temperature": [300]}, "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"],
                                                         "estimand": "e", "unit": "u"}]}
    root = _write_cells(tmp_path, cells)
    got = trial_table.per_setting_precision(root, "peak_yield", 0.025, protocol=plan)
    z10 = NormalDist().inv_cdf(1 - 0.05 / 10)
    assert got["widest"] == pytest.approx(z10 * 0.012) and got["met"] == 0


def test_the_method_words_of_a_declared_largest_say_the_candidates_left_out_for_no_recorded_error() -> None:
    entry = {"how": "at_least", "m": 1, "unrecorded": [{"runs": [1]}]}
    assert "1 of 2 candidates had no recorded error above 0 and were not judged" in trial_table.how_words(entry)
    assert "not judged" not in trial_table.how_words({"how": "at_least", "m": 1, "unrecorded": []})


def _split_cells(second: float) -> list[dict[str, Any]]:
    # The pick (run 0, picked on the selection sample) is 5.00 +- 0.05; at 5.60 +- 0.01 run 1's design is confirmed above
    # the pick's interval, at 5.01 it is level with it.
    return [{"cell": {"temperature": 300}, "key": "temperature=300", "planned": 2, "ok": 2, "failed": 0,
             "metrics": {"peak_yield": {"values": [5.00, second], "trials": [0, 1]},
                         "peak_yield_error": {"values": [0.05, 0.01], "trials": [0, 1]},
                         "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]},
                         "pick_value": {"values": [6.0, 5.5], "trials": [0, 1]}}}]


_SPLIT_PLAN = {"grid": {"temperature": [300, 350]},
               "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u",
                            "select_by": "pick_value"}]}


def test_the_table_names_the_higher_designs_found_beside_a_split_pick(tmp_path: Path) -> None:
    root = _write_cells(tmp_path / "p2", _split_cells(5.60))
    row = _row(trial_table.rows(root, protocol=_SPLIT_PLAN), "temperature=300", "peak_yield")
    assert row["mean"] == pytest.approx(5.00)
    assert "higher, among the designs found: 5.6 at temperature=300, run 1" in row["method"], row["method"]
    assert "5.6 at temperature=300" in trial_table.markdown(trial_table.rows(root, protocol=_SPLIT_PLAN))
    level = _write_cells(tmp_path / "n2", _split_cells(5.01))
    assert "higher" not in _row(trial_table.rows(level, protocol=_SPLIT_PLAN), "temperature=300", "peak_yield")["method"]


def test_the_method_words_of_an_at_least_value_over_several_candidates_name_its_point_and_where_it_is() -> None:
    from core import extremes

    cells = [{"cell": {"temperature": 300, "material": m}, "key": f"temperature=300,material={m}",
              "metrics": {"peak_yield": {"values": [v], "trials": [0]}, "peak_yield_error": {"values": [0.004], "trials": [0]}}}
             for m, v in (("A", 0.50), ("B", 0.60))]
    plan = {"grid": {"temperature": [300], "material": ["A", "B"]},
            "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run", "material"], "estimand": "e", "unit": "u"}]}
    entry = next(iter(extremes.compute({"cells": cells}, plan)["peak_yield"]["groups"].values()))
    assert entry["how"] == "at_least" and entry["m"] == 2
    assert trial_table.how_words(entry) == ("at least: one-sided bound over 2 candidates judged together (95%); from the "
                                            "candidate at material = B, which gives 0.6000; the candidate it comes from was "
                                            "picked on the same data")
    # equal at the four significant figures printed, at another setting: no place, and how many candidates give it
    tied = [{"cell": {"temperature": t}, "key": f"temperature={t}",
             "metrics": {"peak_yield": {"values": [1.0], "trials": [0]}, "peak_yield_error": {"values": [1e-7], "trials": [0]}}}
            for t in (300, 350)]
    over = {"grid": {"temperature": [300, 350]},
            "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run", "temperature"], "estimand": "e", "unit": "u"}]}
    tie = next(iter(extremes.compute({"cells": tied}, over)["peak_yield"]["groups"].values()))
    assert trial_table.how_words(tie) == ("at least: one-sided bound over 2 candidates judged together (95%); both candidates "
                                          "give 1.000 to four significant figures; both candidates are not shown to fall below "
                                          "0.9999; the candidate it comes from was picked on the same data")
    # no point recorded (an entry read in part): the words written before
    assert trial_table.how_words({"how": "at_least", "m": 2, "unrecorded": [], "winner": None, "value": 1.0}) == (
        "at least: one-sided bound over 2 candidates judged together (95%); its point was picked on the same data")
    # one candidate, and a split pick: as before
    one = {"how": "at_least", "m": 1, "unrecorded": []}
    assert trial_table.how_words(one) == "at least: one-sided 95% bound of one candidate, no selection"
    split = {"how": "split", "m": 2, "select_by": "pick_value", "unrecorded": [], "beyond": []}
    assert trial_table.how_words(split) == ("the candidate picked on a separate sample (`pick_value`), 95% interval of its own "
                                            "value; 2 candidates")


# --- a declared largest that is 0 or 1 in every run: a count, never a bound ------------------------------------------------

_FLAG_PLAN = {"grid": {"size": [100, 200]},
              "metrics": [{"id": "over_limit", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u",
                           "select_by": "pick_score", "range": {"min": 0, "max": 1, "physical": True, "unit": "yes/no"}}]}


def _flag_cells() -> list[dict[str, Any]]:
    # a sorting study: `over_limit` is 1 when a run went over its time limit; the code returned a tiny error for it
    return [{"cell": {"size": s}, "key": f"size={s}", "planned": 2, "ok": 2, "failed": 0,
             "metrics": {"over_limit": {"values": vals, "trials": [0, 1]},
                         "over_limit_error": {"values": [2e-17, 0.0], "trials": [0, 1]},
                         "pick_score": {"values": [0.9, 0.1], "trials": [0, 1]}}}
            for s, vals in ((100, [0.0, 1.0]), (200, [0.0, 0.0]))]


def test_a_zero_one_largest_is_tabulated_as_a_count_with_no_interval_or_bound(tmp_path: Path) -> None:
    root = _write_cells(tmp_path, _flag_cells())
    table = trial_table.rows(root, protocol=_FLAG_PLAN)
    row = _row(table, "size=100", "over_limit")
    assert row["mean"] == 0.0 and row["ci_lower"] is None and row["ci_upper"] is None and "bound" not in row
    assert row["method"] == ("the candidate picked on `pick_score`: 0 in its one run; 1 in 1 of the group's 2 runs, 0 in "
                             "the other 1 (2 candidates)"), row["method"]
    assert row["extreme"] == "count" and row["n"] == 2
    text = trial_table.markdown(table)
    assert "at least" not in text and "e-1" not in text
    got = trial_table.per_setting_precision(root, "over_limit", 0.01, protocol=_FLAG_PLAN)
    assert got["met"] == got["settings"] == 2 and got["without_value"] == [], "judged on its recorded errors (2e-17), as before the count"


def test_a_probability_estimated_0_in_every_run_keeps_its_errors_for_the_precision_target(tmp_path: Path) -> None:
    # every run's estimate of a failure probability came out 0, each with an error of 0.01 the code recorded: said as a
    # count, but its precision is judged on those errors as for any declared smallest, never met by a zero width
    plan = {"grid": {"size": [100, 200]},
            "metrics": [{"id": "p_fail", "kind": "smallest", "over": ["run"], "estimand": "e", "unit": "u",
                         "range": {"min": 0, "max": 1, "physical": True}}]}
    cells = [{"cell": {"size": s}, "key": f"size={s}", "planned": 6, "ok": 6, "failed": 0,
              "metrics": {"p_fail": {"values": [0.0] * 6, "trials": list(range(6))},
                          "p_fail_error": {"values": [0.01] * 6, "trials": list(range(6))}}}
             for s in (100, 200)]
    root = _write_cells(tmp_path, cells)
    assert _row(trial_table.rows(root, protocol=plan), "size=100", "p_fail")["extreme"] == "count"
    got = trial_table.per_setting_precision(root, "p_fail", 0.005, protocol=plan)
    from core import extremes
    assert got["met"] == 0 and got["settings"] == 2, got
    assert got["widest"] == pytest.approx(extremes.z_simultaneous(6) * 0.01), got


def test_how_words_of_a_split_pick_counts_the_candidates_that_returned_no_selection_value() -> None:
    from core import extremes
    cells = [{"cell": {"temperature": 300}, "key": "temperature=300",
              "metrics": {"peak_yield": {"values": [0.9990, 1.0000, 1.0011, 0.9998], "trials": [0, 1, 2, 3]},
                          "peak_yield_error": {"values": [0.0006] * 4, "trials": [0, 1, 2, 3]},
                          "peak_yield_design_steps": {"values": [3.0, 4.0, 5.0, 6.0], "trials": [0, 1, 2, 3]},
                          "pick_value": {"values": [0.2, 0.4, 0.9, None], "trials": [0, 1, 2, 3]}}}]
    entry = next(iter(extremes.compute({"cells": cells}, _SPLIT_PLAN)["peak_yield"]["groups"].values()))
    assert entry["how"] == "split" and entry["m"] == 4
    assert trial_table.how_words(entry) == ("the candidate picked on a separate sample (`pick_value`), 95% interval of its "
                                            "own value; 4 candidates; 1 of the 4 judged candidates returned no selection "
                                            "value")
    # every judged candidate returned one: as before
    cells[0]["metrics"]["pick_value"]["values"][3] = 0.3
    entry = next(iter(extremes.compute({"cells": cells}, _SPLIT_PLAN)["peak_yield"]["groups"].values()))
    assert trial_table.how_words(entry) == ("the candidate picked on a separate sample (`pick_value`), 95% interval of its "
                                            "own value; 4 candidates")


def test_how_words_of_a_split_pick_count_all_its_candidates_and_name_the_judged_ones() -> None:
    # four runs: run 3 has no recorded error (not judged), run 1 returned no selection value. The table counts all four
    # candidates, as the left-out words do, and calls the 3 it judged "judged": one total for one group
    from core import extremes
    cells = [{"cell": {"temperature": 300}, "key": "temperature=300",
              "metrics": {"peak_yield": {"values": [0.9990, 1.0000, 1.0011, 0.9998], "trials": [0, 1, 2, 3]},
                          "peak_yield_error": {"values": [0.0006, 0.0006, 0.0006, 0.0], "trials": [0, 1, 2, 3]},
                          "peak_yield_design_steps": {"values": [3.0, 4.0, 5.0, 6.0], "trials": [0, 1, 2, 3]},
                          "pick_value": {"values": [0.2, None, 0.9, 0.3], "trials": [0, 1, 2, 3]}}}]
    entry = next(iter(extremes.compute({"cells": cells}, _SPLIT_PLAN)["peak_yield"]["groups"].values()))
    assert entry["how"] == "split" and entry["m"] == 3 and len(entry["unrecorded"]) == 1
    assert trial_table.how_words(entry) == ("the candidate picked on a separate sample (`pick_value`), 95% interval of its "
                                            "own value; 4 candidates; 1 of the 3 judged candidates returned no selection "
                                            "value; 1 of 4 candidates had no recorded error above 0 and were not judged")
    # with no candidate left out the words are unchanged
    plain = {"how": "split", "m": 3, "select_by": "pick_value", "unrecorded": [], "beyond": []}
    assert trial_table.how_words(plain) == ("the candidate picked on a separate sample (`pick_value`), 95% interval of its "
                                            "own value; 3 candidates")


def _glaze_cells(values: tuple[float, float]) -> list[dict[str, Any]]:
    # Two runs of a mug glaze at different designs, one kiln: the bound over the two lies between six-figure steps
    return [{"cell": {"kiln": 1}, "key": "kiln=1", "planned": 2, "ok": 2, "failed": 0,
             "metrics": {"glaze_yield": {"values": list(values), "trials": [0, 1]},
                         "glaze_yield_error": {"values": [0.004, 0.004], "trials": [0, 1]},
                         "glaze_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]}}}]


@pytest.mark.parametrize("kind, values, shown", [
    ("largest", (0.6234966, 0.58), "at least 0.615656 (point 0.623497)"),
    ("smallest", (0.6078033, 0.65), "at most 0.615644 (point 0.607803)"),
])
def test_a_bound_row_prints_its_bound_on_its_safe_side_and_its_point_as_it_is(tmp_path: Path, kind: str,
                                                                              values: tuple[float, float],
                                                                              shown: str) -> None:
    plan = {"grid": {"kiln": [1]},
            "metrics": [{"id": "glaze_yield", "kind": kind, "over": ["run"], "estimand": "e", "unit": "u"}]}
    row = next(r for r in trial_table.rows(_write_cells(tmp_path, _glaze_cells(values)), protocol=plan)
               if r["metric"] == "glaze_yield")
    bound = row["bound"]
    # the nearest six figures would claim more than the bound
    assert (float(f"{bound:.6g}") > bound) if kind == "largest" else (float(f"{bound:.6g}") < bound), bound
    assert row["shown"] == shown, row["shown"]
    assert shown in trial_table.markdown([row])


def test_a_largest_with_no_recorded_error_is_tabulated_alone_and_meets_no_precision_target(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    cells = [{"cell": {"temperature": 300}, "key": "temperature=300", "metrics": {"peak_yield": {"values": [7.5], "trials": [0]}}}]
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    plan = {"grid": {"temperature": [300, 350]},
            "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}]}
    (row,) = trial_table.rows(tmp_path, protocol=plan)
    assert (row["mean"], row["ci_lower"], row["status"]) == (7.5, None, "")
    assert row["method"] == "one candidate, no selection; no interval: no error above 0 is recorded for it"
    assert "| 7.5 |" in trial_table.markdown([row])
    assert trial_table.per_setting_precision(tmp_path, "peak_yield", 100.0, protocol=plan) is None  # never met without an error
    from core import metric_spec

    got = metric_spec.statistics([{"peak_yield": 7.5}], plan, quest_root=tmp_path)
    assert not got["estimates"] and got["unsupported"] == [
        {"id": "peak_yield @ temperature=300", "reason": "no interval: no error above 0 is recorded for it"}]


@pytest.mark.parametrize("first", ["run_checks", "result_checks", "trial_table", "results_by_setting"])
def test_each_module_around_the_table_can_be_imported_first(first: str) -> None:
    """A test file run alone stopped at its first line: the results check and this table imported each other."""
    done = subprocess.run([sys.executable, "-c", f"import core.{first}"], cwd=Path(__file__).parents[1], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
