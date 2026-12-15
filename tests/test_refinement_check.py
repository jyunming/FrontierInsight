"""A measurement's numerical settings: FI runs the headline results again at finer values and judges them itself
(core/refinement_check.py). A value lost at a finer level is not converged; a refinement that changed nothing checked
nothing; an error is judged against the result's spread over the study, never against a value near zero."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from core import plan
from core import refinement_check as rc
from core import run_estimate

PROTOCOL: dict[str, Any] = {
    "grid": {"gap_mm": [1.0, 2.0, 3.0, 4.0]},
    "numerical_settings": {"step_mm": {"search": 0.1, "check": [0.05, 0.025]}},
}


def test_a_numerical_setting_is_a_setting_of_the_study_at_its_one_value() -> None:
    out, why = plan.normalize_protocol(dict(PROTOCOL))
    assert why is None, why
    assert out["grid"]["step_mm"] == [0.1]
    again, why = plan.normalize_protocol(out)
    assert why is None and again == out, "reading it twice changes nothing"


@pytest.mark.parametrize("change, words", [
    ({"grid": {"gap_mm": [1.0, 2.0], "step_mm": [0.1, 0.05]}}, "has one value in the study"),
    ({"numerical_settings": {"step_mm": {"search": 0.1, "check": [0.1]}}}, "is not finer than"),
    ({"numerical_settings": {"step_mm": {"search": -1}}}, "positive number"),
    ({"optimisation": {}}, "cannot stand beside `protocol.optimisation`"),
])
def test_what_cannot_be_a_numerical_setting_is_refused(change: dict[str, Any], words: str) -> None:
    _out, why = plan.normalize_protocol({**PROTOCOL, **change})
    assert why and words in why and "`protocol.numerical_settings`" in why, why


def test_the_levels_and_ratios_come_from_the_plan_or_fis_rule() -> None:
    s = rc.settings({"numerical_settings": {"step": {"search": 0.1, "check": [0.05, 0.025]},
                                            "points": {"search": 64, "finer": "larger"}}})
    assert s["step"]["levels"] == [0.1, 0.05, 0.025] and s["step"]["ratios"] == pytest.approx([2.0, 2.0])
    assert s["points"]["levels"] == [64, 128, 256] and s["points"]["from"] == "rule"
    assert rc.settings({"optimisation": {}, "numerical_settings": {"step": {"search": 0.1}}}) == {}


SETTING = {"levels": [0.1, 0.05, 0.025], "ratios": [2.0, 2.0], "tolerance": 0.05}


def test_a_value_lost_at_a_finer_level_is_not_converged() -> None:
    v = rc.judge(SETTING, {"gap=1": [{"width": 51.4}, {"width": float("nan")}, {"width": float("nan")}]},
                 {"width": 30.0})
    assert v["verdict"] == "not_converged" and v["results"][0]["status"] == "lost"


def test_a_refinement_that_changed_nothing_checked_nothing() -> None:
    same = [{"width": 12.0, "depth": 3.0}] * 3
    v = rc.judge(SETTING, {"gap=1": same, "gap=4": same}, {"width": 5.0, "depth": 1.0})
    assert v["verdict"] == "no_effect" and "checked nothing" in v["why"]


def test_a_value_near_zero_is_judged_against_its_spread_not_itself() -> None:
    # 0.02 -> 0.011 -> 0.0105 would be a 90% relative change, but the study's values span 0 to 40
    v = rc.judge(SETTING, {"gap=1": [{"width": 0.02}, {"width": 0.011}, {"width": 0.0105}]}, {"width": 40.0})
    assert v["verdict"] == "converged", v


def test_a_result_that_moves_with_the_step_is_not_converged() -> None:
    v = rc.judge(SETTING, {"gap=1": [{"width": 40.0}, {"width": 30.0}, {"width": 25.0}]}, {"width": 20.0})
    assert v["verdict"] == "not_converged" and v["results"][0]["share_of_spread"] > 0.05


def test_the_settings_run_again_are_where_each_headline_is_lowest_and_highest() -> None:
    cells = [{"cell": {"gap_mm": g, "step_mm": 0.1}, "metrics": {"width": {"values": [w]}, "other": {"values": [1.0]}}}
             for g, w in ((1.0, 5.0), (2.0, 9.0), (3.0, 1.0), (4.0, 7.0))]
    cells.append({"cell": {"gap_mm": 1.0, "step_mm": 0.1, "case": 1}, "level": {"case": 1},
                  "metrics": {"width": {"values": [-100.0]}}})
    picked = rc.pick_cells(cells, {"width"}, most=2)
    # the lowest width is at one value compared inside the run at gap 1: that run setting is picked, without the value
    assert picked == [{"gap_mm": 1.0, "step_mm": 0.1}, {"gap_mm": 2.0, "step_mm": 0.1}]


@pytest.mark.asyncio
async def test_fi_runs_the_settings_again_and_says_what_it_found(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    cells = [{"cell": {"gap_mm": g, "step_mm": 0.1}, "metrics": {"width": {"values": [10.0 * g]}}}
             for g in (1.0, 2.0, 3.0, 4.0)]
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    asked: list[dict[str, Any]] = []

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        asked.append(dict(cell))
        # the result at the smallest gap is lost at the finest step; every other is the same at every step
        width = float("nan") if cell["gap_mm"] == 1.0 and cell["step_mm"] == 0.025 else 10.0 * cell["gap_mm"]
        return run_estimate.Probe(None, None, dict(cell), 1.0, trials=[{"width": width}]), ""

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = await rc.run(None, "python", tmp_path, protocol, deterministic=True, timeout_s=60, env=None,
                          thresholds=None, in_each_run=None, names={"width"})
    rc.write(tmp_path, record)
    assert {c["step_mm"] for c in asked} == {0.1, 0.05, 0.025}
    step = record["settings"]["step_mm"]
    assert step["verdict"] == "not_converged" and step["settings_run"] >= 2
    gaps = rc.evidence_gaps(tmp_path, protocol)
    # A value missing at a level stays not converged in the verdict and a gap, worded as missing, never as "not converged".
    assert gaps and "could not be shown converged" in gaps[0] and "none at another" in gaps[0]


@pytest.mark.asyncio
async def test_a_study_with_random_numbers_is_not_judged_here(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = await rc.run(None, "python", tmp_path, protocol, deterministic=False, timeout_s=60, env=None,
                          thresholds=None, in_each_run=None, names=set())
    assert record["status"] == "not_judged" and rc.lines(record)
    rc.write(tmp_path, record)
    gaps = rc.evidence_gaps(tmp_path, protocol)
    assert gaps and "random numbers" in gaps[0], "a check the plan asked for and FI did not make is a gap, not a pass"
    # The gap names the one check that did not run and what it runs again. A search's check of its best design runs at
    # finer settings by itself, and a note saying "the numerical settings were not run again" read as if nothing had.
    assert rc.CHECK_NAME in gaps[0] and "did not run" in gaps[0]
    assert "the numerical settings were not run again" not in gaps[0]


def test_a_missing_record_says_only_that_there_is_no_record(tmp_path: Path) -> None:
    gaps = rc.evidence_gaps(tmp_path, plan.normalize_protocol(dict(PROTOCOL))[0])
    # Without a record FI cannot say the check did not run, only that nothing shows it did.
    assert gaps == [f"there is no record of {rc.CHECK_NAME}"]


def test_no_record_on_a_plan_with_numerical_settings_is_a_gap_and_none_without_them(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    assert rc.evidence_gaps(tmp_path, protocol)
    assert rc.evidence_gaps(tmp_path, {"grid": {"a": [1, 2]}}) == []
    assert math.isfinite(rc.DEFAULT_TOLERANCE)


def test_a_search_s_first_scan_is_run_again_at_the_search_s_finer_settings() -> None:
    block = {"grid": {"gap_mm": [1.0, 2.0]}, "numerical_settings": {"step_mm": {"search": 0.1, "check": [0.05]}}}
    s = rc.settings({"optimisation": block})
    assert s["step_mm"]["levels"] == [0.1, 0.05]
    assert rc.settings({"optimisation": {**block, "grid": None}}) == {}, "a search with no scan: its own check covers it"


@pytest.mark.parametrize("values", [[1.0, 0.8, 0.79], [1.0, 0.5, 0.5]])
def test_the_error_judged_is_the_study_s_value_not_the_finest_level_s(values: list[float]) -> None:
    # The finest two levels agree, but the study's value (the paper's number) is far from them.
    v = rc.judge(SETTING, {"gap=1": [{"width": x} for x in values]}, {"width": 1.0}, {"width"})
    assert v["verdict"] == "not_converged"
    assert v["results"][0]["error"] >= abs(values[0] - values[-1])


def test_a_result_that_stays_put_is_converged() -> None:
    v = rc.judge(SETTING, {"gap=1": [{"width": 10.0}, {"width": 10.001}, {"width": 10.0011}]}, {"width": 5.0}, {"width"})
    assert v["verdict"] == "converged"


def test_only_the_headline_results_are_judged_but_any_change_counts() -> None:
    # An iteration count the study never moves changes a little with the step: not a headline, not judged.
    runs = {"gap=1": [{"width": 10.0, "iterations": 40.0}, {"width": 10.0, "iterations": 41.0},
                      {"width": 10.0, "iterations": 41.5}]}
    v = rc.judge(SETTING, runs, {"width": 5.0, "iterations": 0.0}, {"width"})
    assert v["verdict"] == "converged" and {r["result"] for r in v["results"]} == {"width"}


def test_a_headline_result_the_study_never_moves_is_judged_against_its_own_value() -> None:
    v = rc.judge(SETTING, {"gap=1": [{"width": 10.0}, {"width": 10.5}, {"width": 10.6}]}, {"width": 0.0}, {"width"})
    assert v["verdict"] == "not_converged" and v["results"][0]["against"] == "value"


@pytest.mark.asyncio
async def test_a_setting_that_could_not_be_run_again_is_a_gap_even_when_the_rest_converge(monkeypatch,
                                                                                          tmp_path: Path) -> None:
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    cells = [{"cell": {"gap_mm": g, "step_mm": 0.1}, "metrics": {"width": {"values": [10.0 * g]}}}
             for g in (1.0, 2.0, 3.0, 4.0)]
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    allowed: list[int] = []

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        allowed.append(kw["timeout_s"])
        if cell["gap_mm"] == 4.0 and cell["step_mm"] == 0.025:  # the highest setting does not finish at the finest step
            return run_estimate.Probe(None, None, dict(cell), 1.0, trials=[], at_least=True), "did not finish in time"
        return run_estimate.Probe(None, None, dict(cell), 1.0, trials=[{"width": 10.0 * cell["gap_mm"]
                                                                         + cell["step_mm"] * 1e-3}]), ""

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = await rc.run(None, "python", tmp_path, protocol, deterministic=True, timeout_s=600, env=None,
                          thresholds=None, in_each_run=None, names={"width"})
    rc.write(tmp_path, record)
    step = record["settings"]["step_mm"]
    assert step["verdict"] == "converged" and step["not_run"] == 1 and record["status"] == "gaps"
    gaps = rc.evidence_gaps(tmp_path, protocol)
    assert gaps and "could not be run again" in gaps[0]
    assert max(allowed) > allowed[0], "a later run gets the time the earlier, quicker runs did not use"


def test_a_record_on_other_settings_is_a_gap(tmp_path: Path) -> None:
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    rc.write(tmp_path, {"code_sha256": rc._hidden.code_sha(tmp_path), "key": rc.key(protocol), "status": "converged",
                        "settings": {"step_mm": {"verdict": "converged"}}})
    assert rc.evidence_gaps(tmp_path, protocol) == []
    other, _why = plan.normalize_protocol({**PROTOCOL, "grid": {"gap_mm": [1.0, 2.0, 3.0, 5.0]}})
    assert "other settings" in rc.evidence_gaps(tmp_path, other)[0]


def test_a_record_an_older_fi_wrote_on_the_same_code_is_not_on_other_code(tmp_path: Path) -> None:
    """main kept its own hash of ``code/`` in the record: on the same code it reads as made on it, on changed code not."""
    from tests.test_reuse_key import main_digest

    simulate = b"def run_cell(cell):\n    return {}\n"
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_bytes(simulate)
    (tmp_path / "code" / "requirements.txt").write_text("numpy\n", encoding="utf-8")
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    rc.write(tmp_path, {"code_sha256": main_digest({"simulate.py": simulate}), "key": rc.key(protocol),
                        "status": "converged", "settings": {"step_mm": {"verdict": "converged"}}})
    assert rc.evidence_gaps(tmp_path, protocol) == []
    (tmp_path / "code" / "simulate.py").write_bytes(simulate + b"# changed\n")
    assert "other code" in rc.evidence_gaps(tmp_path, protocol)[0]


def test_one_unreadable_numerical_setting_is_left_out_not_all_of_them() -> None:
    protocol = {"grid": {"gap_mm": [1.0, 2.0, 3.0, 4.0, 5.0], "step_mm": [0.1, 0.2, 0.3, 0.4, 0.5]},
                "numerical_settings": {"step_mm": {"search": 0.1}, "points": {"search": 64, "finer": "larger"}}}
    fixed, notes = plan.repair_protocol(protocol)
    assert fixed is not None and set(fixed["numerical_settings"]) == {"points"}
    assert fixed["grid"]["step_mm"] == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert any("`step_mm` was left out" in n for n in notes)


def test_numerical_settings_beside_a_search_are_moved_into_it() -> None:
    protocol = {"optimisation": {"objective": {"quantity": "width", "goal": "max"},
                                 "variables": {"gap_mm": {"min": 1.0, "max": 5.0}}},
                "numerical_settings": {"step_mm": {"search": 0.1}}}
    fixed, notes = plan.repair_protocol(protocol)
    assert any("moved into `protocol.optimisation.numerical_settings`" in n for n in notes), notes


def test_a_headline_named_as_the_headline_check_names_it_is_judged() -> None:
    # criteria.headline_names gives "meanwidth" for a result returned as "mean_width"
    runs = {"gap=1": [{"mean_width": 10.0}, {"mean_width": 9.0}, {"mean_width": 8.9}]}
    v = rc.judge(SETTING, runs, {"mean_width": 5.0}, {"meanwidth"})
    assert v["verdict"] == "not_converged" and v["results"][0]["result"] == "mean_width"


def test_a_headline_that_names_no_result_judges_every_result() -> None:
    runs = {"gap=1": [{"width": 10.0}, {"width": 9.0}, {"width": 8.9}]}
    v = rc.judge(SETTING, runs, {"width": 5.0}, {"something_else"})
    assert v["verdict"] == "not_converged"


def test_a_spread_of_round_off_is_no_spread() -> None:
    runs = {"gap=1": [{"width": 10.0}, {"width": 10.0001}, {"width": 10.00011}]}
    v = rc.judge(SETTING, runs, {"width": 1e-9}, {"width"})
    assert v["verdict"] == "converged" and v["results"][0]["against"] == "value"


def test_a_result_with_nothing_to_compare_its_error_with_is_not_said_to_be_zero_percent_off() -> None:
    record = {"settings": {"mesh": {"levels": [0.5, 0.25], "verdict": "not_converged", "results": [
        {"result": "t_out", "setting": "flow=1", "values": [0.0, 0.2], "status": "not_converged",
         "share_of_spread": None, "error": 0.35, "error_at_finest": 0.15}]}}}
    text = " ".join(rc.lines(record))
    assert "0%" not in text and "0.35, with no spread or value to compare it with" in text, text
    record["settings"]["mesh"]["results"][0]["error"] = None
    assert "could not be estimated" in " ".join(rc.lines(record))


def test_the_project_files_fi_writes_after_the_run_do_not_make_the_check_look_stale(tmp_path: Path) -> None:
    """A live quest's refinement check ran, then FI updated code/requirements.txt for the project you can run on its own,
    and the evidence said the check "ran on other code"; a change to the simulation itself is still caught."""
    from core import code_project

    code = tmp_path / "code"
    code.mkdir()
    (code / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    (code / code_project.REQUIREMENTS).write_text("numpy\n", encoding="utf-8")
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    rc.write(tmp_path, {"code_sha256": rc._hidden.code_sha(tmp_path), "key": rc.key(protocol), "status": "converged",
                        "settings": {"step_mm": {"verdict": "converged"}}})
    (code / code_project.REQUIREMENTS).write_text("numpy\nscipy\nmatplotlib\n", encoding="utf-8")
    (code / code_project.STUDY).write_text('{"grid": {}}\n', encoding="utf-8")
    assert rc.evidence_gaps(tmp_path, protocol) == []
    (code / "simulate.py").write_text("def run_cell(cell):\n    return {'x': 1}\n", encoding="utf-8")
    assert "other code" in rc.evidence_gaps(tmp_path, protocol)[0]


def test_a_setting_with_no_headline_number_at_any_level_is_not_judged_and_not_converged() -> None:
    """Before: that setting was skipped and the verdict was converged from the others."""
    nan = float("nan")
    runs = {"gap=1": [{"width": nan}, {"width": nan}, {"width": nan}],
            "gap=4": [{"width": 10.0}, {"width": 10.001}, {"width": 10.0005}]}
    v = rc.judge(SETTING, runs, {"width": 30.0}, {"width"})
    assert v["verdict"] == "not_converged"
    assert [(r["setting"], r["status"]) for r in v["results"] if r["setting"] == "gap=1"] == [("gap=1", "lost")]
    other = rc.judge(SETTING, {"gap=4": runs["gap=4"]}, {"width": 30.0}, {"width"})
    assert other["verdict"] == "converged"  # known positive: the finite setting alone still converges


def test_a_setting_whose_headline_key_is_absent_at_every_level_is_not_converged_and_named() -> None:
    """Before: the setting returned {} at each level, added nothing, and the others made the verdict converged."""
    runs = {"gap=1": [{}, {}, {}],
            "gap=4": [{"width": 10.0}, {"width": 10.001}, {"width": 10.0005}]}
    v = rc.judge(SETTING, runs, {"width": 30.0}, {"width"})
    assert v["verdict"] == "not_converged"
    lost = [r for r in v["results"] if r["setting"] == "gap=1"]
    assert [(r["result"], r["status"]) for r in lost] == [("width", "lost")] and "width" in lost[0]["how"]
    # a setting that returns only other results has no headline number either
    other = {"gap=1": [{"iterations": 4.0}, {"iterations": 5.0}, {"iterations": 6.0}], "gap=4": runs["gap=4"]}
    assert rc.judge(SETTING, other, {"width": 30.0}, {"width"})["verdict"] == "not_converged"
    # known positive: every setting returning the headline still converges
    fine = {"gap=1": [{"width": 5.0}, {"width": 5.001}, {"width": 5.0005}], "gap=4": runs["gap=4"]}
    assert rc.judge(SETTING, fine, {"width": 30.0}, {"width"})["verdict"] == "converged"


@pytest.mark.asyncio
async def test_the_settings_run_again_beside_each_other_each_with_its_own_files(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    cells = [{"cell": {"gap_mm": g, "step_mm": 0.1}, "metrics": {"width": {"values": [10.0 * g]}}}
             for g in (1.0, 2.0, 3.0, 4.0)]
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    running, most, names_used = [0], [0], []

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        names_used.append(kw["name"])
        running[0] += 1
        most[0] = max(most[0], running[0])
        await asyncio.sleep(0.05 if cell["gap_mm"] == 1.0 else 0.01)  # the first setting chosen finishes last
        running[0] -= 1
        return run_estimate.Probe(None, None, dict(cell), 1.0, trials=[{"width": 10.0 * cell["gap_mm"]}]), ""

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    said: list[str] = []
    record = await rc.run(None, "python", tmp_path, protocol, deterministic=True, timeout_s=60, env=None,
                          thresholds=None, in_each_run=None, names={"width"}, at_once=4, progress=said.append)
    alone = await rc.run(None, "python", tmp_path, protocol, deterministic=True, timeout_s=60, env=None,
                         thresholds=None, in_each_run=None, names={"width"})
    step = record["settings"]["step_mm"]
    assert most[0] > 1, "the settings chosen run beside each other"
    assert len(set(names_used)) == len(names_used) // 2, "each run beside the others has its own trial files"
    assert len(said) == step["settings_chosen"] and said[-1].startswith(f"{step['settings_chosen']} of ")
    # The same record as one at a time, in the order the settings were chosen, whichever finished first.
    assert record["settings"] == alone["settings"]


@pytest.mark.asyncio
async def test_fis_harness_is_not_written_again_while_a_run_beside_may_read_it(monkeypatch, tmp_path: Path) -> None:
    from core import trial_runner

    harness = tmp_path / trial_runner.HARNESS_PATH
    harness.parent.mkdir(parents=True, exist_ok=True)
    harness.write_text(trial_runner.HARNESS_SOURCE, encoding="utf-8")
    before = harness.stat().st_mtime_ns

    async def no_run(*a, **kw):  # noqa: ANN002, ANN003
        return type("R", (), {"returncode": 1, "timed_out": False, "stderr": ""})()

    monkeypatch.setattr(run_estimate._outside, "execute_keeping_only_finished", no_run)
    await run_estimate._time_one(None, "python", tmp_path, "code/simulate.py", {"a": 1}, runs=1, deterministic=True,
                                 timeout_s=5, env=None, thresholds=None)
    assert harness.stat().st_mtime_ns == before
    harness.write_text("old harness", encoding="utf-8")
    await run_estimate._time_one(None, "python", tmp_path, "code/simulate.py", {"a": 1}, runs=1, deterministic=True,
                                 timeout_s=5, env=None, thresholds=None)
    assert harness.read_text(encoding="utf-8") == trial_runner.HARNESS_SOURCE
    harness.write_bytes(bytes([255, 254, 0]) + b" not text")
    await run_estimate._time_one(None, "python", tmp_path, "code/simulate.py", {"a": 1}, runs=1, deterministic=True,
                                 timeout_s=5, env=None, thresholds=None)
    assert harness.read_text(encoding="utf-8") == trial_runner.HARNESS_SOURCE


def _study(tmp_path: Path) -> None:
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    cells = [{"cell": {"gap_mm": g, "step_mm": 0.1}, "metrics": {"width": {"values": [10.0 * g]}}}
             for g in (1.0, 2.0, 3.0, 4.0)]
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")


@pytest.mark.asyncio
async def test_each_run_again_is_from_its_own_copy_giving_back_only_its_result_file(monkeypatch, tmp_path: Path) -> None:
    from core import outside_run

    _study(tmp_path)
    seen: list[Any] = []

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        seen.append(executor)
        return run_estimate.Probe(None, None, dict(cell), 1.0, trials=[{"width": 10.0 * cell["gap_mm"]}]), ""

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    await rc.run(None, "python", tmp_path, protocol, deterministic=True, timeout_s=60, env=None, thresholds=None,
                 in_each_run=None, names={"width"}, at_once=4)
    assert seen and all(isinstance(e, outside_run.OutsideExecutor) and e._only_named for e in seen)


@pytest.mark.asyncio
async def test_no_run_starts_once_the_time_is_up_and_one_error_stays_with_its_setting(monkeypatch,
                                                                                      tmp_path: Path) -> None:
    _study(tmp_path)
    called: list[dict[str, Any]] = []

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        called.append(dict(cell))
        if cell["gap_mm"] == 2.0:
            raise OSError("disk full")
        return run_estimate.Probe(None, None, dict(cell), 1.0, trials=[{"width": 10.0 * cell["gap_mm"]}]), ""

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = await rc.run(None, "python", tmp_path, protocol, deterministic=True, timeout_s=600, env=None,
                          thresholds=None, in_each_run=None, names={"width"}, at_once=4)
    step = record["settings"]["step_mm"]
    assert step["not_run"] == 1 and "could not run it" in step["could_not_run"][0] and "disk full" in step["could_not_run"][0]
    assert step["settings_run"] == step["settings_chosen"] - 1, "the other settings ran to the end"
    called.clear()
    late = await rc.run(None, "python", tmp_path, protocol, deterministic=True, timeout_s=0, env=None,
                        thresholds=None, in_each_run=None, names={"width"}, at_once=4)
    assert not called, "nothing starts once the time for the check is up"
    assert "ran out" in late["settings"]["step_mm"]["could_not_run"][0]


@pytest.mark.asyncio
async def test_a_run_stopped_for_its_time_still_says_how_much_memory_it_held(monkeypatch, tmp_path: Path) -> None:
    async def timed_out(*a, **kw):  # noqa: ANN002, ANN003
        return type("R", (), {"returncode": None, "timed_out": True, "stderr": "", "peak_mb": 900.0})()

    monkeypatch.setattr(run_estimate._outside, "execute_keeping_only_finished", timed_out)
    probe, _why = await run_estimate._time_one(None, "python", tmp_path, "code/simulate.py", {"a": 1}, runs=1,
                                               deterministic=True, timeout_s=5, env=None, thresholds=None)
    assert probe is not None and probe.at_least and probe.peak_mb == 900.0


@pytest.mark.asyncio
async def test_a_run_from_its_own_copy_is_not_cleaned_up_again_in_the_quest_folder(monkeypatch, tmp_path: Path) -> None:
    from core import outside_run

    async def must_not(*a, **kw):  # noqa: ANN002, ANN003
        raise AssertionError("a cleanup of the quest folder around a run from its own copy")

    monkeypatch.setattr(run_estimate._outside, "execute_keeping_only_finished", must_not)
    box = outside_run.OutsideExecutor(None, tmp_path, only_named=True)
    ran: list[list[str]] = []

    async def execute(cmd, *, cwd, timeout_s, env=None):  # noqa: ANN001
        ran.append(cmd)
        return type("R", (), {"returncode": None, "timed_out": True, "stderr": "", "peak_mb": None})()

    box.execute = execute  # type: ignore[method-assign]
    probe, _why = await run_estimate._time_one(box, "python", tmp_path, "code/simulate.py", {"a": 1}, runs=1,
                                               deterministic=True, timeout_s=5, env=None, thresholds=None)
    assert ran and probe is not None and probe.at_least


@pytest.mark.asyncio
async def test_the_first_runs_get_the_share_of_the_runs_beside_them_and_the_shared_folder_is_settled(
        monkeypatch, tmp_path: Path) -> None:
    from core import outside_run

    _study(tmp_path)
    allowed: list[int] = []
    settled: list[bool] = []

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        allowed.append(kw["timeout_s"])
        return run_estimate.Probe(None, None, dict(cell), 1.0, trials=[{"width": 10.0 * cell["gap_mm"]}]), ""

    async def settle(self) -> None:  # noqa: ANN001
        settled.append(True)

    def bad_line(line: str) -> None:
        raise ValueError("no log")

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    monkeypatch.setattr(outside_run.OutsideExecutor, "settle", settle)
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = await rc.run(None, "python", tmp_path, protocol, deterministic=True, timeout_s=600, env=None,
                          thresholds=None, in_each_run=None, names={"width"}, at_once=4, progress=bad_line)
    step = record["settings"]["step_mm"]
    runs = len(step["levels"]) * step["settings_chosen"]
    # Four settings run beside each other: the first run may take four of the shares, not the one share of one at a time.
    assert allowed[0] >= int(600 * 4 / runs) - 1 > int(600 / runs)
    assert settled == [True], "what a stopped run left in the shared folder is settled once the runs are done"
    assert step["settings_run"] == step["settings_chosen"], "a progress line that fails does not stop the check"


@pytest.mark.asyncio
@pytest.mark.parametrize("share", [None, 0.5, 0.0])
async def test_the_run_again_is_held_to_the_time_the_study_has_left(monkeypatch, tmp_path: Path, share) -> None:
    """A study whose run ended at its time: the run again at finer settings took 11 more minutes and the step was
    stopped at its deadline with no analysis and no paper. It may take only what the study has left."""
    from core import engine_improve
    from core.engine import Engine
    from tests.test_oracle_gate import _cfg

    eng = Engine(_cfg(tmp_path))
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    monkeypatch.setattr(eng, "_protocol_block", lambda state: protocol)
    own = max(60, int(eng.config.execution.timeout_s * eng.config.engine.pilot_timeout_frac))
    monkeypatch.setattr(eng, "_time_room_s", lambda: None if share is None else own * share)
    monkeypatch.setattr(eng, "_headline_result_names", lambda state, protocol: {"width"})
    given: list[int] = []

    async def fake_run(*args, timeout_s, **kw):  # noqa: ANN001
        given.append(timeout_s)
        return {"status": "gaps", "settings": {}}

    monkeypatch.setattr(engine_improve._refine, "run", fake_run)
    monkeypatch.setattr(engine_improve._refine, "write", lambda root, record: None)
    await eng._refinement_check({}, "python", None)
    assert given == [own if share is None else int(own * share)]


# What the writer is told about this check follows its record (core/refinement_check.py::write_note). A paper said no
# finer comparison was made because the note's header said FI ran the results again while the record said the check did
# not run, and another paper called values missing at a level "not converged" because FI's own line did.

def _quest(tmp_path: Path, protocol: dict[str, Any], record: dict[str, Any], *, other_code: bool = False,
           other_key: bool = False) -> Path:
    (tmp_path / "code").mkdir(exist_ok=True)
    (tmp_path / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    rc.write(tmp_path, {"code_sha256": "0" * 64 if other_code else rc._hidden.code_sha(tmp_path),
                        "key": "other" if other_key else rc.key(protocol), **record})
    return tmp_path


def _lost(setting: str, values: list[Any]) -> dict[str, Any]:
    return {"setting": setting, "result": "width", "values": values, "status": "lost"}


def _off(setting: str, share: float) -> dict[str, Any]:
    return {"setting": setting, "result": "width", "values": [1.0, 1.2, 1.3], "error": 0.4, "share_of_spread": share,
            "against": "spread", "status": "not_converged"}


_OK = {"setting": "gap_mm=4.0", "result": "width", "values": [1.0, 1.0, 1.0], "error": 0.0, "share_of_spread": 0.0,
       "against": "spread", "status": "converged"}
_NOT_JUDGED = {"status": "not_judged", "settings": {},
               "why": "the simulation uses random numbers: the levels would differ by noise as well"}
_SEARCH = {"optimisation": {"grid": {"gap_mm": [1.0, 2.0]},
                            "numerical_settings": {"step_mm": {"search": 0.1, "check": [0.05, 0.025]}}}}


def _setting(results: list[dict[str, Any]], verdict: str = "not_converged", run: int = 8, chosen: int = 8) -> dict:
    return {"levels": [0.1, 0.05, 0.025], "settings_run": run, "settings_chosen": chosen, "not_run": chosen - run,
            "tolerance": 0.05, "verdict": verdict, "results": results}


def test_a_check_that_did_not_run_is_not_told_to_the_writer_as_run(tmp_path: Path) -> None:
    root = _quest(tmp_path, _SEARCH, _NOT_JUDGED)
    note = rc.write_note(root, _SEARCH)
    assert "ran the headline results again" not in note
    assert note.startswith("FI's check of the study's results at finer numerical settings did not run")
    assert rc.lines(rc.read(root))[0] in note, "the record's own line still goes to the writer"


def test_results_missing_at_a_level_could_not_be_shown_converged_and_are_not_called_not_converged(
        tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    nan = float("nan")
    record = {"status": "gaps", "settings": {
        "step_mm": _setting([_OK, _lost("gap_mm=1.0", [nan, nan, nan]), _lost("gap_mm=2.0", [1.0, nan, nan]),
                             _lost("gap_mm=5.0", [nan, 2.0, nan])], run=6, chosen=7),
        "tol": _setting([_lost("gap_mm=3.0", [nan, nan, nan])])}}
    root = _quest(tmp_path, protocol, record)
    note = rc.write_note(root, protocol)
    assert note.startswith("FI ran the headline results again at finer numerical settings"), "a setting ran"
    found = rc.lines(rc.read(root))
    assert "3 result(s) could not be shown converged" in found[0] and "1 result(s) could not be shown" in found[1]
    assert not any("are not converged" in line for line in found), found
    # Each says what is missing: no number at any level, or a number at one level and none at another.
    assert "gap_mm=1.0: none, none, none (has no number at any level)" in found[0]
    assert "gap_mm=2.0: 1, none, none (has a value at one level and none at another)" in found[0]
    assert "1 of the 7 setting(s) chosen could not be run again" in found[0]
    # The verdict is the record's: a lost value is still not converged, and still a gap in the evidence.
    assert rc.read(root)["settings"]["step_mm"]["verdict"] == "not_converged"
    gaps = rc.evidence_gaps(root, protocol)
    assert len(gaps) == 2 and "could not be shown converged" in gaps[0]


def test_a_setting_with_both_kinds_gives_both_counts(tmp_path: Path) -> None:
    record = {"status": "gaps", "settings": {"step_mm": _setting(
        [_off("gap_mm=1.0", 0.3), _lost("gap_mm=2.0", [1.0, None, None]), _lost("gap_mm=3.0", [None, 2.0, None])])}}
    line = rc.lines(record)[0]
    assert "1 result(s) are not converged and 2 result(s) could not be shown converged" in line


def test_a_setting_not_converged_by_its_numbers_keeps_its_line() -> None:
    line = rc.lines({"settings": {"step_mm": _setting([_off("gap_mm=1.0", 0.3), _off("gap_mm=2.0", 0.2)])}})[0]
    assert line == ("`step_mm` run again at finer values (0.1, 0.05, 0.025): 2 result(s) are not converged: "
                    "width at gap_mm=1.0: 1, 1.2, 1.3 (numerical error of the study's value 30% of its spread); "
                    "width at gap_mm=2.0: 1, 1.2, 1.3 (numerical error of the study's value 20% of its spread)")


@pytest.mark.parametrize("change", [{"other_code": True}, {"other_key": True}])
def test_a_record_on_other_code_or_settings_is_not_told_as_this_run_s(tmp_path: Path, change: dict) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = {"status": "converged", "settings": {"step_mm": _setting([_OK], verdict="converged")}}
    root = _quest(tmp_path, protocol, record, **change)
    note = rc.write_note(root, protocol)
    assert "no record of FI's check of the study's results at finer numerical settings for the code and settings " \
           "that ran" in note
    assert "ran the headline results again" not in note and "`step_mm`" not in note, "no line of the other record"
    # The note says so exactly when the evidence does.
    assert any("other code" in g or "other settings" in g for g in rc.evidence_gaps(root, protocol))


def test_a_check_that_could_run_no_setting_again_is_not_told_as_run(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = {"status": "gaps", "settings": {"step_mm": {
        "levels": [0.1, 0.05, 0.025], "settings_run": 0, "settings_chosen": 8, "not_run": 8, "verdict": "not_run",
        "results": [], "could_not_run": ["gap_mm=1.0 at step_mm=0.05: did not finish in time"]}}}
    root = _quest(tmp_path, protocol, record)
    note = rc.write_note(root, protocol)
    assert "ran the headline results again" not in note
    assert note.startswith("FI's check of the study's results at finer numerical settings could not run any setting")
    assert "did not finish in time" in note


def test_a_converged_check_keeps_its_header(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    root = _quest(tmp_path, protocol, {"status": "converged",
                                       "settings": {"step_mm": _setting([_OK], verdict="converged")}})
    note = rc.write_note(root, protocol)
    assert note.startswith("FI ran the headline results again at finer numerical settings (needs/REFINEMENT_CHECK.json)")
    assert "every result is converged" in note


def test_no_note_without_numerical_settings_or_without_a_record(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    assert rc.write_note(tmp_path, protocol) == "", "no record: nothing to tell (the evidence says there is none)"
    root = _quest(tmp_path, protocol, {"status": "converged", "settings": {"step_mm": _setting([_OK], "converged")}})
    assert rc.write_note(root, {"grid": {"gap_mm": [1.0, 2.0]}}) == ""


def test_the_writer_is_told_the_study_s_check_is_not_the_best_design_s(tmp_path: Path) -> None:
    """A search has two checks at finer settings: the study's and its best design's. Papers gave one check's result as
    the other's: the note names this one, asks one sentence on it whatever the other's section says, and points to FI's
    section only for the other check (a paper pointed to the section and said nothing of the study's check)."""
    from core import best_design_report

    root = _quest(tmp_path, _SEARCH, _NOT_JUDGED)
    _searched(root)
    note = rc.write_note(root, _SEARCH)
    assert "the paper says what this found" not in note
    assert (f'FI\'s check of the search\'s best design at finer settings is a different check, stated in FI\'s section '
            f'"{best_design_report.HEADING}": never give one check\'s result as the other\'s, and for that check point to '
            "that section.") in note
    assert "or point to that section" not in note, "the pointer is not an answer for the study's check"
    assert "Say in one sentence that this check did not run." in note
    assert rc.lines(rc.read(root))[0] in note


def _searched(root: Path) -> None:
    """The search's record FI's section is written from (core/best_design_report.py)."""
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "best_design.json").write_text(json.dumps({"best": {"design": {"gap_mm": 1.5}}}),
                                                         encoding="utf-8")


def test_a_check_that_did_not_run_is_not_asked_which_check_ran(tmp_path: Path) -> None:
    """No check at finer settings ran (a measurement, no search): the writer is asked to say that, never "which check ran
    and what it found", and the header names the check once."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    note = rc.write_note(_quest(tmp_path, protocol, _NOT_JUDGED), protocol)
    assert "which check ran" not in note and "what it found" not in note
    assert "Say in one sentence that this check did not run." in note
    assert "This is the check of the study's results." not in note, "the header already names it"
    nothing = {"status": "gaps", "settings": {"step_mm": {
        "levels": [0.1, 0.05, 0.025], "settings_run": 0, "settings_chosen": 8, "not_run": 8, "verdict": "not_run",
        "results": [], "could_not_run": ["gap_mm=1.0 at step_mm=0.05: did not finish in time"]}}}
    note = rc.write_note(_quest(tmp_path, protocol, nothing), protocol)
    assert "which check ran" not in note and "Say in one sentence that this check could not run any setting again." \
        in note


def test_a_search_with_no_record_of_its_best_design_points_to_no_section(tmp_path: Path) -> None:
    """FI's section is written only from the search's record: with none, there is no section to point to."""
    note = rc.write_note(_quest(tmp_path, _SEARCH, _NOT_JUDGED), _SEARCH)
    assert "Best design found" not in note and "point to that section" not in note
    assert "Say in one sentence that this check did not run." in note


def test_a_measurement_with_a_leftover_search_record_points_to_no_section(tmp_path: Path) -> None:
    """FI's section is written only when the plan searches (core/engine_write.py): a best-design record left in the quest
    folder by an earlier search is no section to point to."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    root = _quest(tmp_path, protocol, {"status": "converged",
                                       "settings": {"step_mm": _setting([_OK], verdict="converged")}})
    _searched(root)
    note = rc.write_note(root, protocol)
    assert "Best design found" not in note and "a different check" not in note and "point to that section" not in note
    stale = _quest(tmp_path, protocol, _NOT_JUDGED, other_code=True)
    assert "a different check" not in rc.write_note(stale, protocol)


@pytest.mark.parametrize("searched", [False, True])
def test_a_record_on_other_code_asks_for_no_finding(tmp_path: Path, searched: bool) -> None:
    """With no record for the code that ran there is nothing to report: the writer is not asked what the check found."""
    root = _quest(tmp_path, _SEARCH, _NOT_JUDGED, other_code=True)
    if searched:
        _searched(root)
    note = rc.write_note(root, _SEARCH)
    assert note.startswith("There is no record of FI's check of the study's results") and "Say in one sentence" not in note
    assert ("a different check" in note) is searched


def test_without_a_search_the_note_names_no_other_check(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    root = _quest(tmp_path, protocol, {"status": "converged",
                                       "settings": {"step_mm": _setting([_OK], verdict="converged")}})
    note = rc.write_note(root, protocol)
    assert note.startswith("FI ran the headline results again at finer numerical settings (needs/REFINEMENT_CHECK.json)")
    assert "This is FI's check of the study's results at finer numerical settings." in note
    assert "best design" not in note and "point to that section" not in note
    assert "Say in one sentence what this check found." in note


def test_the_record_and_the_evidence_name_the_check_as_the_note_does(tmp_path: Path) -> None:
    """One name for the study's check in every line FI writes of it (the note, its record lines, the evidence gaps): a
    second name ("convergence check", "refinement check") read as a second check."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    assert rc.CHECK_NAME.startswith(rc.STUDY_CHECK)
    assert rc.lines(_NOT_JUDGED)[0].startswith(f"{rc.STUDY_CHECK} (up to {rc.MAX_CELLS} of its settings")
    record = {"status": "converged", "settings": {"step_mm": _setting([_OK], verdict="converged")}}
    for change in ({"other_code": True}, {"other_key": True}):
        gaps = rc.evidence_gaps(_quest(tmp_path, protocol, record, **change), protocol)
        assert gaps and gaps[0].startswith(rc.STUDY_CHECK) and "refinement" not in gaps[0], gaps


@pytest.mark.parametrize("named", [True, False])
def test_the_write_step_gives_both_notes_from_the_plan_it_writes_for(tmp_path: Path, named: bool) -> None:
    """The write step's two notes on FI's checks at finer settings (core/engine_write.py): the best design's only for a
    plan that searches, naming the study's check apart only when the plan has numerical settings; the study's from the
    same plan, so a measurement's study note points to no section."""
    import inspect

    from core import engine_write

    search = _SEARCH if named else {"optimisation": {"grid": {"gap_mm": [1.0, 2.0]}}}
    root = _quest(tmp_path, search, _NOT_JUDGED)
    _searched(root)
    (root / "needs").mkdir(exist_ok=True)
    (root / "needs" / "OPTIMUM_CHECK.json").write_text(json.dumps({"verdict": "unverified", "passed": False}),
                                                        encoding="utf-8")
    best, study = engine_write._finer_check_notes(root, search)
    assert "FI's section states what this check found" in best
    assert (rc.STUDY_CHECK in best) is named, best
    assert ("a different check" in study) is named, "no numerical settings: no study note at all"
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    best, study = engine_write._finer_check_notes(root, protocol)
    assert best == "" and "a different check" not in study
    source = inspect.getsource(engine_write.WriteStageMixin._write_whole_paper)
    assert "_finer_check_notes(self.quest_root, self._protocol_block(state))" in source
