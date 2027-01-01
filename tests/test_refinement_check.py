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
async def test_many_values_inside_a_run_are_judged_reading_each_result_s_name_a_few_times(monkeypatch, tmp_path: Path) -> None:
    """Each result at each of many values compared inside a run has its own name, and choosing which are judged read every
    name once for every other: a study with thousands of them stood still after its last run again."""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text("def run_trial(cell, seed):\n    return {}\n", encoding="utf-8")
    loads, gaps = [float(k) for k in range(400)], (1.0, 2.0)
    cells = [{"cell": {"gap_mm": g, "step_mm": 0.1, "load": x}, "level": {"load": x}, "ok": 4,
              "metrics": {"width": {"values": [g * x + t for t in range(4)]}}} for g in gaps for x in loads]

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        # one value moves with the step at the larger gap, every other is the same at every step
        trials = [{"width": {f"load={x}": cell["gap_mm"] * x + t + (50.0 * cell["step_mm"] if x == 7.0 and cell["gap_mm"] == 2.0 else 0.0)
                             for x in loads}} for t in range(kw["fixed_trials"])]
        return run_estimate.Probe(None, None, dict(cell), 1.0, trials=trials, fixed_s=0.1, per_trial_s=0.1), ""

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    real, read = rc._judged, [0]

    def counted(*a: Any, **k: Any) -> bool:
        read[0] += 1
        return real(*a, **k)

    monkeypatch.setattr(rc, "_judged", counted)
    protocol, _why = plan.normalize_protocol({**PROTOCOL, "grid": {"gap_mm": list(gaps)}})
    record = await rc.run(None, "python", tmp_path, protocol, deterministic=False, timeout_s=600, env=None,
                          thresholds=None, in_each_run={"load": loads}, names={"a name no result has"}, measured=cells)
    step = record["settings"]["step_mm"]
    assert len(step["results"]) == len(gaps) * len(loads)
    assert [(r["result"], r["setting"]) for r in step["results"] if r["status"] != "converged"] \
        == [("load=7.0: width", "gap_mm=2.0,step_mm=0.1")], "the one that moves is still found"
    assert read[0] < 30 * len(loads)


def test_a_record_an_older_fi_wrote_as_not_judged_is_still_a_gap(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text("def run_trial(cell, trial, seed):\n    return {}\n", encoding="utf-8")
    record = {"code_sha256": rc._hidden.code_sha(tmp_path), "key": rc.key(protocol), "status": "not_judged",
              "why": "the simulation uses random numbers"}
    assert rc.lines(record)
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


@pytest.mark.parametrize("role", ["diagnostic", "timing"])
def test_a_result_the_plan_does_not_report_never_says_the_study_is_too_coarse(role: str) -> None:
    """A run's time grows with every finer value: named among the headline results it made a study eight times finer."""
    aside = rc.not_findings({"metrics": [{"id": "width"}, {"id": "seconds_taken", "role": role}]})
    assert aside == {"seconds_taken"}
    runs = {"gap=1": [{"width": 10.0, "seconds_taken": 60.0}, {"width": 10.0, "seconds_taken": 180.0}]}
    setting = {**SETTING, "ratios": SETTING["ratios"][:1]}
    for names in ({"width", "seconds_taken"}, {"a headline said in words"}, set()):
        v = rc.judge(setting, runs, {"width": 5.0, "seconds_taken": 1.0}, names, None, aside)
        assert v["verdict"] == "converged" and {r["result"] for r in v["results"]} == {"width"}
        trials = {k: [[level] * 4 for level in levels] for k, levels in runs.items()}
        v = rc.judge_trials(setting, trials, {"width": 5.0, "seconds_taken": 1.0}, names, None, aside)
        assert v["verdict"] == "converged" and {r["result"] for r in v["results"]} == {"width"}
    runs["gap=1"][1]["width"] = 11.0  # a result the plan reports still says it
    assert rc.judge(setting, runs, {"width": 5.0}, {"width", "seconds_taken"}, None, aside)["verdict"] == "not_converged"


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
    # FI states this check in its Run paragraph (run_sentence): the writer gets no record line to restate.
    assert rc.lines(rc.read(root))[0] not in note and rc.RUN_POINTER in note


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
    # The reason is FI's Run paragraph's (run_sentence), not the writer's to restate.
    assert "did not finish in time" not in note and "did not finish in time" in rc._run_sentence(root, protocol)


def test_a_converged_check_keeps_its_header(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    root = _quest(tmp_path, protocol, {"status": "converged",
                                       "settings": {"step_mm": _setting([_OK], verdict="converged")}})
    note = rc.write_note(root, protocol)
    assert note.startswith("FI ran the headline results again at finer numerical settings (needs/REFINEMENT_CHECK.json)")
    # The outcome in one phrase, the record lines left to FI's Run paragraph.
    assert "within this check's own tolerance" in note and "a limit the topic sets" in note
    assert "every result is converged" not in note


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
    # The study's check is stated by FI's Run paragraph (run_sentence), not asked of the writer.
    assert "Say in one sentence" not in note and rc.RUN_POINTER in note
    assert rc.lines(rc.read(root))[0] not in note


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
    assert "Say in one sentence" not in note and rc.RUN_POINTER in note
    assert "This is the check of the study's results." not in note, "the header already names it"
    nothing = {"status": "gaps", "settings": {"step_mm": {
        "levels": [0.1, 0.05, 0.025], "settings_run": 0, "settings_chosen": 8, "not_run": 8, "verdict": "not_run",
        "results": [], "could_not_run": ["gap_mm=1.0 at step_mm=0.05: did not finish in time"]}}}
    note = rc.write_note(_quest(tmp_path, protocol, nothing), protocol)
    assert "which check ran" not in note and "Say in one sentence" not in note and rc.RUN_POINTER in note


def test_a_search_with_no_record_of_its_best_design_points_to_no_section(tmp_path: Path) -> None:
    """FI's section is written only from the search's record: with none, there is no section to point to."""
    note = rc.write_note(_quest(tmp_path, _SEARCH, _NOT_JUDGED), _SEARCH)
    assert "Best design found" not in note and "point to that section" not in note
    assert rc.RUN_POINTER in note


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
    # Nothing in FI's Run paragraph to point to: a record on other code gives no sentence there.
    assert rc.RUN_POINTER not in note and rc._run_sentence(root, _SEARCH) == ""


def test_without_a_search_the_note_names_no_other_check(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    root = _quest(tmp_path, protocol, {"status": "converged",
                                       "settings": {"step_mm": _setting([_OK], verdict="converged")}})
    note = rc.write_note(root, protocol)
    assert note.startswith("FI ran the headline results again at finer numerical settings (needs/REFINEMENT_CHECK.json)")
    assert "This is FI's check of the study's results at finer numerical settings." in note
    assert "best design" not in note and "point to that section" not in note
    assert "Say in one sentence" not in note and rc.RUN_POINTER in note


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
    source = inspect.getsource(engine_write.WriteStageMixin._study_notes)
    assert "_finer_check_notes(self.quest_root, self._protocol_block(state))" in source
    assert "self._study_notes(state)" in inspect.getsource(engine_write.WriteStageMixin._write_whole_paper)


# FI states the study's check itself, in its Run paragraph (core/refinement_check.py::run_sentence): the writer was asked
# for a sentence on it and wrote it freely, dropping which check it meant ("the check at finer settings did not run",
# false of the best design's check that ran) or giving the best design's result under its name, and the claim check,
# with no record of the study's check, judged the true sentences against the best design's.

_S_NOT_JUDGED = {"status": "not_judged", "settings": {}, "why": rc.NOT_JUDGED_WHY}
_S_RAN = {"status": "gaps", "settings": {"step_mm": {
    **_setting([_off("gap_mm=1.0", 0.3)], run=5, chosen=7),
    "could_not_run": ["gap_mm=2.0 at step_mm=0.025: did not finish in time"]}}}
_S_NOTHING = {"status": "gaps", "settings": {"step_mm": {
    "levels": [0.1, 0.05, 0.025], "settings_run": 0, "settings_chosen": 6, "not_run": 6, "verdict": "not_run",
    "results": [], "could_not_run": ["gap_mm=1.0 at step_mm=0.05: did not finish in time",
                                     "gap_mm=2.0 at step_mm=0.05: did not finish in time"]}}}
_S_CONVERGED = {"status": "converged", "settings": {"step_mm": _setting(
    [_OK, {**_OK, "setting": "gap_mm=1.0", "share_of_spread": 0.012}], verdict="converged")}}
_TWO = {"grid": {"gap_mm": [1.0, 2.0, 3.0, 4.0]},
        "numerical_settings": {"step_mm": {"search": 0.1, "check": [0.05, 0.025]},
                               "tol": {"search": 0.1, "check": [0.05, 0.025]}}}

#: What the writer is told of the study's check now: the header, the outcome when it ran, and that FI's Run paragraph
#: states it. Re-pinned from the ask "Say in one sentence ..." and the record lines the note carried before: the
#: sentence is FI's own now (run_sentence), so the writer is no longer asked for it.
_NOTE_PINS = {
    "not_run_searched": "FI's check of the study's results at finer numerical settings did not run (needs/REFINEMENT_CHECK.json). FI's Run paragraph (the {{run_facts}} block) states this check and its outcome in FI's own words; do not state this check's outcome or its details yourself. FI's check of the search's best design at finer settings is a different check, stated in FI's section \"Best design found\": never give one check's result as the other's, and for that check point to that section.",
    "ran": "FI ran the headline results again at finer numerical settings (needs/REFINEMENT_CHECK.json). This is FI's check of the study's results at finer numerical settings. Not every headline result was shown converged at the finer settings. FI's Run paragraph (the {{run_facts}} block) states this check and its outcome in FI's own words; do not state this check's outcome or its details yourself.",
    "could_not_run": "FI's check of the study's results at finer numerical settings could not run any setting again (needs/REFINEMENT_CHECK.json). FI's Run paragraph (the {{run_facts}} block) states this check and its outcome in FI's own words; do not state this check's outcome or its details yourself.",
    "other_code_searched": "There is no record of FI's check of the study's results at finer numerical settings for the code and settings that ran (needs/REFINEMENT_CHECK.json holds one made on other code or other settings). FI's check of the search's best design at finer settings is a different check, stated in FI's section \"Best design found\": never give one check's result as the other's, and for that check point to that section.",
    "converged": "FI ran the headline results again at finer numerical settings (needs/REFINEMENT_CHECK.json). This is FI's check of the study's results at finer numerical settings. The numerical error of every headline result was within this check's own tolerance; whether a limit the topic sets is met is read from the study's results. FI's Run paragraph (the {{run_facts}} block) states this check and its outcome in FI's own words; do not state this check's outcome or its details yourself.",
}


def _shapes(tmp_path: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    cases = {"not_run_searched": (_SEARCH, _S_NOT_JUDGED, {}, True), "ran": (protocol, _S_RAN, {}, False),
             "could_not_run": (protocol, _S_NOTHING, {}, False),
             "other_code_searched": (_SEARCH, _S_NOT_JUDGED, {"other_code": True}, True),
             "converged": (protocol, _S_CONVERGED, {}, False)}
    out = {}
    for i, (name, (p, record, kw, searched)) in enumerate(cases.items()):
        (tmp_path / str(i)).mkdir()
        root = _quest(tmp_path / str(i), p, record, **kw)
        if searched:
            _searched(root)
        out[name] = (root, p)
    return out


def test_the_writer_is_pointed_to_fis_sentence_and_never_asked_for_one(tmp_path: Path) -> None:
    for name, (root, p) in _shapes(tmp_path).items():
        note = rc.write_note(root, p)
        assert note == _NOTE_PINS[name], name
        assert "Say in one sentence" not in note and "This check's record" not in note, name
        assert not any(line in note for line in rc.lines(rc.read(root))), "no record line goes to the writer"
        assert (rc.RUN_POINTER in note) is bool(rc._run_sentence(root, p)), "the pointer only when FI states it"


def test_fis_sentence_when_the_check_did_not_run(tmp_path: Path) -> None:
    root, p = _shapes(tmp_path)["not_run_searched"]
    assert rc._run_sentence(root, p) == (
        f"{rc._STUDY_CHECK_SAID} did not run, because the simulation uses random numbers, so its results at finer values would "
        "differ by noise as well.")


def test_a_check_that_did_not_run_for_another_or_no_reason_says_no_reason(tmp_path: Path) -> None:
    """Only FI's own reason is said: a record's other text (or none) is not put into the paper ("did not run: .")."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    for i, why in enumerate(("", None, "a reason $x$ at C:/data/in.csv")):
        (tmp_path / str(i)).mkdir()
        record = {"status": "not_judged", "settings": {}, **({"why": why} if why is not None else {})}
        root = _quest(tmp_path / str(i), protocol, record)
        assert rc._run_sentence(root, protocol) == f"{rc._STUDY_CHECK_SAID} did not run.", why


def test_fis_sentence_when_every_headline_result_was_converged(tmp_path: Path) -> None:
    root, p = _shapes(tmp_path)["converged"]
    assert rc._run_sentence(root, p) == (
        "Of the study's settings, 8 were run again with finer values of the numerical setting `step_mm`. At the settings "
        "run again, the numerical error of every headline result was within the tolerance; the largest was 1.2% of that result's range over the study "
        "(tolerance 5%).")


def test_fis_sentence_when_a_result_was_not_converged_and_settings_did_not_run(tmp_path: Path) -> None:
    root, p = _shapes(tmp_path)["ran"]
    assert rc._run_sentence(root, p) == (
        "Of the study's settings, 5 were run again with finer values of the numerical setting `step_mm`. Not every "
        "headline result was shown converged. With finer values of `step_mm`, `width` was not converged at 1 of the 5 "
        "settings run again. With finer values of `step_mm`, 2 of the 7 settings chosen could not be run again (recorded "
        "reason: did not finish in time).")


def test_fis_sentence_when_no_setting_could_run_again(tmp_path: Path) -> None:
    root, p = _shapes(tmp_path)["could_not_run"]
    assert rc._run_sentence(root, p) == (
        f"{rc._STUDY_CHECK_SAID} could not run any of the 6 settings it chose again (recorded reason: did not finish in time).")


def test_a_check_that_found_no_setting_to_run_again_says_so(tmp_path: Path) -> None:
    """No study setting was chosen (the study's trials were not there to choose from): nothing was chosen and failed."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = {"status": "gaps", "settings": {"step_mm": {
        "levels": [0.1, 0.05, 0.025], "settings_run": 0, "settings_chosen": 0, "not_run": 0, "verdict": "not_run",
        "results": [], "why": "no setting could be run again at the finer levels"}}}
    root = _quest(tmp_path, protocol, record)
    assert rc._run_sentence(root, protocol) == f"{rc._STUDY_CHECK_SAID} found no setting of the study to run again."


def test_no_sentence_without_settings_a_record_or_one_for_the_code_that_ran(tmp_path: Path) -> None:
    root, p = _shapes(tmp_path)["other_code_searched"]
    assert rc._run_sentence(root, p) == "", "a record on other code: nothing of it is the run's"
    assert rc._run_sentence(root, {"grid": {"gap_mm": [1.0, 2.0]}}) == "", "no numerical settings"
    assert rc._run_sentence(root, None) == ""
    (tmp_path / "bare").mkdir()
    assert rc._run_sentence(tmp_path / "bare", _SEARCH) == "", "no record"


def test_a_record_fi_cannot_read_gives_no_note_and_no_sentence(tmp_path: Path) -> None:
    """A record whose settings are not FI's shape is no record: neither the writer's note nor FI's sentence raises."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    for i, shape in enumerate(([1, 2], {"step_mm": "x"}, {"step_mm": {**_setting([_OK]), "results": ["x"]}})):
        (tmp_path / str(i)).mkdir()
        root = _quest(tmp_path / str(i), protocol, {"status": "gaps", "settings": shape})
        assert rc.write_note(root, protocol) == "" and rc._run_sentence(root, protocol) == "", shape


def test_two_numerical_settings_run_at_different_counts_are_each_counted(tmp_path: Path) -> None:
    """One count for the whole check would be false of one setting: here 5 of 8 ran at one and 8 of 8 at the other."""
    nan = float("nan")
    record = {"status": "gaps", "settings": {
        "step_mm": {**_setting([_OK, _lost("gap_mm=2.0", [1.0, nan, nan])], run=5, chosen=8),
                    "could_not_run": ["gap_mm=3.0 at step_mm=0.025: did not finish in time"] * 3},
        "tol": _setting([_OK], verdict="converged")}}
    root = _quest(tmp_path, _TWO, record)
    assert rc.run_sentence(root, _TWO) == (
        "Settings of the study were run again with finer values of step mm and tol, one at a time, and not every headline "
        "result was shown converged (without a number at one value or more: width).")
    table = rc.check_table(root, _TWO)
    assert "could not be run again (recorded reason: did not finish in time)." in table.split("\n")[0], table
    assert "| 5 of 8 | width | a number was missing at one level or more at 1; converged at 1 |" in table, table
    assert "| 8 | width | converged |" in table, table


def test_a_setting_that_could_not_run_beside_one_that_ran(tmp_path: Path) -> None:
    record = {"status": "gaps", "settings": {
        "step_mm": {"levels": [0.1, 0.05, 0.025], "settings_run": 0, "settings_chosen": 8, "not_run": 8,
                    "verdict": "not_run", "results": [],
                    "could_not_run": ["gap_mm=1.0 at step_mm=0.05: FI could not run it (ValueError('bad'))"]},
        "tol": _setting([_OK], verdict="converged")}}
    root = _quest(tmp_path, _TWO, record)
    said = rc._run_sentence(root, _TWO)
    assert said == (
        "Of the study's settings, 8 were run again with finer values of the numerical setting `tol`. Not every headline "
        "result was shown converged. With finer values of `step_mm`, none of the 8 settings chosen could be run again "
        "(recorded reason: FI could not run it).")
    assert "ValueError" not in said and "bad" not in said, "the exception's text stays in the quality report"


def test_a_refinement_that_changed_nothing_is_not_called_converged(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = {"status": "gaps", "settings": {"step_mm": {
        **_setting([_OK], verdict="no_effect"), "why": "every result was the very same number at every level"}}}
    root = _quest(tmp_path, protocol, record)
    assert rc._run_sentence(root, protocol) == (
        "Of the study's settings, 8 were run again with finer values of the numerical setting `step_mm`. Not every "
        "headline result was shown converged. The finer values of `step_mm` changed no result, so they checked nothing "
        "(the code may not read this setting).")


def test_converged_results_with_settings_not_run_say_only_what_did_not_run(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = {"status": "gaps", "settings": {"step_mm": {
        **_setting([_OK], verdict="converged", run=7, chosen=8),
        "could_not_run": ["gap_mm=2.0 at step_mm=0.025: did not finish in time"]}}}
    root = _quest(tmp_path, protocol, record)
    assert rc._run_sentence(root, protocol) == (
        "Of the study's settings, 7 were run again with finer values of the numerical setting `step_mm`. Not every "
        "headline result was shown converged. With finer values of `step_mm`, 1 of the 8 settings chosen could not be "
        "run again (recorded reason: did not finish in time).")


def test_one_result_at_several_settings_is_one_result(tmp_path: Path) -> None:
    """Each entry of a setting's results is one result at one study setting (and one value compared inside the run):
    one result not converged at every setting run again is one result, named, at that many settings."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    entries = [{**_off(f"gap_mm={g}.0", 0.3), "result": f"speed={s}: width"} for g in range(8) for s in (1, 2)]
    root = _quest(tmp_path, protocol, {"status": "gaps", "settings": {"step_mm": _setting(entries)}})
    said = rc._run_sentence(root, protocol)
    assert "With finer values of `step_mm`, `width` was not converged at 8 of the 8 settings run again." in said, said
    assert "16" not in said and "result(s)" not in said


def test_results_not_converged_under_two_numerical_settings_are_named_once(tmp_path: Path) -> None:
    """One result can fail at the same study setting under two numerical settings: it is one result, named once."""
    record = {"status": "gaps", "settings": {
        "step_mm": _setting([_off("gap_mm=1.0", 0.3), _off("gap_mm=2.0", 0.2)]),
        "tol": _setting([_off("gap_mm=1.0", 0.4)])}}
    root = _quest(tmp_path, _TWO, record)
    said = rc._run_sentence(root, _TWO)
    assert "(not converged at one setting or more: `width`)" in said and said.count("`width`") == 1, said
    assert rc.check_table(root, _TWO).count("| width | not converged |") == 2


def test_many_results_are_named_up_to_three(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    nan = float("nan")
    entries = ([{**_off("gap_mm=1.0", 0.3), "result": f"out_{k}"} for k in range(5)]
               + [{**_lost("gap_mm=2.0", [1.0, nan, nan]), "result": "spare"}])
    root = _quest(tmp_path, protocol, {"status": "gaps", "settings": {"step_mm": _setting(entries)}})
    assert ("With finer values of `step_mm`, `out_0`, `out_1`, `out_2` and 2 more were not converged across 1 of the 8 "
            "settings run again and `spare` could not be shown converged at 1 of the 8 settings run again (a number was "
            "missing at one level or more).") in rc._run_sentence(root, protocol)


def test_settings_are_counted_for_each_kind_of_result_apart(tmp_path: Path) -> None:
    """A result not converged at two settings and missing a number at a third is said not converged at 2, not at 3:
    the third is not a setting where it was shown off."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    nan = float("nan")
    entries = [_off("gap_mm=1.0", 0.3), _off("gap_mm=2.0", 0.3), _lost("gap_mm=3.0", [1.0, nan, nan])]
    root = _quest(tmp_path, protocol, {"status": "gaps", "settings": {"step_mm": _setting(entries)}})
    said = rc._run_sentence(root, protocol)
    assert "`width` was not converged at 2 of the 8 settings run again." in said, said
    assert "could not be shown converged" not in said, "a result shown off is not also said to be only missing"


def test_a_numerical_setting_that_changed_nothing_or_did_not_run_is_said_beside_the_table(tmp_path: Path) -> None:
    """No result failed, and the check is still not whole: the paper says why. A count or a number of trials the record does
    not hold is never printed as one, and a bar in a result's name does not break the table."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    bar = {**_OK, "result": "left|right"}
    idle = _quest(tmp_path / "a", _TWO, {"status": "gaps", "settings": {
        "step_mm": _setting([bar], verdict="converged"), "tol": _setting([_OK], verdict="no_effect")}})
    assert "(the finer values of tol changed no result, so they checked nothing)" in rc.run_sentence(idle, _TWO)
    old = {**_setting([_OK], verdict="converged")}
    old.pop("settings_run", None)
    cut = _quest(tmp_path / "b", _TWO, {"status": "gaps", "settings": {
        "step_mm": {**old, "trials": 4}, "tol": {**_setting([_OK], run=5, chosen=8, verdict="converged"), "not_run": 3}}})
    assert "(not every setting chosen could be run again with finer values of tol)" in rc.run_sentence(cut, _TWO)
    table = rc.check_table(cut, _TWO)
    assert "| not recorded |" in table and "Every value ran" not in table, table
    assert "left\\|right" in rc.check_table(idle, _TWO)


def test_the_sentence_stays_short_with_many_numerical_settings(tmp_path: Path) -> None:
    """A clause for each numerical setting ran to over a thousand characters, and a paper's Run paragraph to 400 words: the
    paper names the results not shown converged, and the table has the outcome for each numerical setting."""
    nan = float("nan")
    names = [f"knob_{k}" for k in range(6)]
    protocol = {"grid": {"gap_mm": [1.0, 2.0, 3.0, 4.0]},
                "numerical_settings": {n: {"search": 0.1, "check": [0.05, 0.025]} for n in names}}
    found = {}
    for k, n in enumerate(names):
        run = 8 - k % 3
        entries = ([{**_off(f"gap_mm={g}.0", 0.3), "result": f"out_{(k + j) % 9}"} for g in range(run) for j in range(4)]
                   + [{**_lost(f"gap_mm={g}.0", [1.0, nan, nan]), "result": f"lost_{k}_{j}"} for g in range(run)
                      for j in range(5)])
        found[n] = {**_setting(entries, run=run, chosen=8),
                    "could_not_run": [f"gap_mm=9.0 at {n}=0.05: did not finish in time"] * (k % 3)}
    root = _quest(tmp_path, protocol, {"status": "gaps", "settings": found})
    said = rc._run_sentence(root, protocol)
    assert len(said) <= 500, (len(said), said)
    assert "finer values of 6 numerical settings, one at a time" in said and "`out_0`, `out_1`, `out_2` and 6 more" in said, said
    assert "The table" not in said, "a table that is not in the paper is not pointed to"
    table = rc.check_table(root, protocol)
    assert all(f"| knob {k} | " in table for k in range(6)), table
    assert "lost 5 4" in table and "out 8" in table, "every result is in the table"
    # the paper names the supplement once the table stands there
    from core import asked_results
    path = root / asked_results.MORE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(asked_results.for_supplement([table]), encoding="utf-8")
    assert 'settings" (in the supplement) gives the outcome' in rc._run_sentence(root, protocol)


def test_reasons_are_fixed_phrases_never_the_reasons_own_text(tmp_path: Path) -> None:
    """A reason can carry a simulation's exception, a path, a `$` pair that the PDF reads as maths, or the code's own
    words, and no check reads FI's sentence: each reason FI's runs give is one fixed phrase, anything else FI could not
    run it, and the reason's text stays in the quality report (:func:`lines`)."""
    import inspect

    given = {  # each reason as FI's runs write it (core/run_estimate.py ``_time_one``, refinement_check.run)
        "did not finish in time": "did not finish in time",
        "the time for this check ran out before it started": "the time for this check ran out",
        "a trial failed: KeyError('x') $a$ (at code/simulate.py line 3)": "a trial failed with an error",
        "the simulation could not be loaded (No such file: C:/data/in.csv)": "the simulation could not be loaded",
        "the trial did not report (exit code 1)": "the trial reported no result",
        "FI could not run it (ValueError('bad'))": "FI could not run it",
        "words the model's code wrote $x^2$ at /home/u/f.txt": "FI could not run it",
    }
    for raw, phrase in given.items():
        assert rc._reason_phrase(f"gap_mm=1.0 at step_mm=0.05: {raw}", "step_mm") == phrase, raw
    # Each prefix is still the text FI's runs write: a reworded reason fails here instead of going generic.
    sources = inspect.getsource(run_estimate._time_one) + inspect.getsource(rc.run)
    for prefix, _phrase in rc._REASON_PHRASES:
        assert prefix in sources, prefix
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    record = {"status": "gaps", "settings": {"step_mm": {**_setting([_OK], verdict="converged", run=6, chosen=8),
                                                         "could_not_run": [f"gap_mm=1.0 at step_mm=0.05: {r}"
                                                                           for r in list(given)[2:4]]}}}
    said = rc._run_sentence(_quest(tmp_path, protocol, record), protocol)
    assert "(recorded reasons: a trial failed with an error, the simulation could not be loaded)" in said, said
    for bad in ("$", "C:/", "KeyError", "simulate.py", "\n"):
        assert bad not in said, bad


def test_numbers_are_plain_decimals(tmp_path: Path) -> None:
    """A share of the range is a plain decimal, never e-notation, and one FI does not hold is not said as 0%."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    for i, (share, said) in enumerate(((1.2e-7, "less than 0.001%"), (0.000123, "0.012%"), (0.4567, "46%"),
                                       (None, None))):
        (tmp_path / str(i)).mkdir()
        result = {**_OK, "share_of_spread": share}
        root = _quest(tmp_path / str(i), protocol,
                      {"status": "converged", "settings": {"step_mm": _setting([result], verdict="converged")}})
        text = rc._run_sentence(root, protocol)
        assert "e-0" not in text and "e+0" not in text, text
        if said is None:
            assert text.endswith("At the settings run again, the numerical error of every headline result was within the tolerance.") and "0%" not in text, text
        else:
            assert f"was {said} of that result's range over the study" in text, text
    assert [rc._percent(x) for x in (5.0, 0.5, 12.34, 123.4, 0.0)] == ["5", "0.5", "12", "123", "0"]


def test_each_sentence_has_at_most_one_colon(tmp_path: Path) -> None:
    for name, (root, p) in _shapes(tmp_path).items():
        for sentence in rc._run_sentence(root, p).split(". "):
            assert sentence.count(":") <= 1, (name, sentence)


def test_names_stay_on_one_line_in_their_code_marks() -> None:
    assert rc._code("a`b\nc") == "`a'b c`"


def test_the_sentence_is_one_line(tmp_path: Path) -> None:
    """FI places its Run paragraph by its one line (core/paper_facts.py): a newline in a reason would break it. A long
    setting key or reason never reaches it."""
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    key_text = ",".join(f"part_{k}={k}.5" for k in range(60))
    record = {"status": "gaps", "settings": {"step_mm": {
        **_setting([_off("gap_mm=1.0", 0.3)], run=6, chosen=8),
        "could_not_run": [f"{key_text} at step_mm=0.05: it stopped\nwith an error", "x" * 900]}}}
    root = _quest(tmp_path, protocol, record)
    said = rc._run_sentence(root, protocol)
    assert "\n" not in said and "part_0" not in said and "xxx" not in said and len(said) < 400, said
    (tmp_path / "b").mkdir()
    root2 = _quest(tmp_path / "b", protocol, {"status": "not_judged", "settings": {}, "why": "y\n" * 400})
    said = rc._run_sentence(root2, protocol)
    assert "\n" not in said and len(said) < 400


def test_a_record_without_its_counts_gives_no_made_up_number(tmp_path: Path) -> None:
    protocol, _why = plan.normalize_protocol(dict(PROTOCOL))
    bare = {k: v for k, v in _setting([_off("gap_mm=1.0", 0.3)]).items()
            if k not in ("settings_run", "settings_chosen", "not_run")}
    root = _quest(tmp_path, protocol, {"status": "gaps", "settings": {"step_mm": bare}})
    said = rc._run_sentence(root, protocol)
    assert said == ("The study's settings were run again with finer values of the numerical setting `step_mm`. Not every "
                    "headline result was shown converged. With finer values of `step_mm`, `width` was not converged."), said
    assert " 0 of " not in said and "None" not in said


def test_a_check_that_could_run_nothing_under_two_numerical_settings_counts_no_reasons(tmp_path: Path) -> None:
    """The record keeps reasons for each numerical setting's runs: a count of them is not a count of settings."""
    nothing = {"levels": [0.1, 0.05, 0.025], "settings_run": 0, "settings_chosen": 6, "not_run": 6, "verdict": "not_run",
               "results": [], "could_not_run": [f"gap_mm={g}.0 at step_mm=0.05: did not finish in time" for g in range(5)]}
    other = {**nothing, "could_not_run": [x.replace("step_mm=", "tol=") for x in nothing["could_not_run"]]}
    root = _quest(tmp_path, _TWO, {"status": "gaps", "settings": {"step_mm": nothing, "tol": other}})
    assert rc._run_sentence(root, _TWO) == (
        f"{rc._STUDY_CHECK_SAID} could not run any of the 6 settings it chose again (recorded reason: did not finish in time).")


# ---- a simulation with random numbers: the same trials at every level --------------------------------------------------

def _runs(rows: list[list[float]]) -> list[list[dict[str, float]]]:
    """``rows``: for each level, the value of each trial; the result is one called ``width``."""
    return [[{"width": v} for v in level] for level in rows]


def test_trials_on_the_same_seeds_that_stay_put_are_converged() -> None:
    noise = [0.01, -0.01, 0.02, -0.02]  # the same draw at every level: the same seeds
    runs = {"gap=1": _runs([[10.0 + e + shift for e in noise] for shift in (0.002, 0.001, 0.0005)])}
    v = rc.judge_trials(SETTING, runs, {"width": 30.0}, {"width"})
    r = v["results"][0]
    assert v["verdict"] == "converged" and r["status"] == "converged" and r["trials"] == 4 and r["se"] >= 0
    assert r["values"] == pytest.approx([10.0 + 0.002, 10.0 + 0.001, 10.0 + 0.0005])


def test_trials_that_move_with_the_setting_are_not_converged_whatever_the_noise() -> None:
    noise = [0.5, -0.5, 1.0, -1.0]
    runs = {"gap=1": _runs([[40.0 + e for e in noise], [30.0 + e for e in noise], [25.0 + e for e in noise]])}
    v = rc.judge_trials(SETTING, runs, {"width": 20.0}, {"width"})
    assert v["verdict"] == "not_converged" and v["results"][0]["share_of_spread"] > 0.05


def test_a_gap_the_trials_cannot_tell_from_noise_is_undecided_and_a_gap() -> None:
    # the study's mean is 2 off the finest, the allowance is 2 (5% of 40), and the per-trial differences scatter by +-1.3
    runs = {"gap=1": _runs([[11.0, 13.0, 9.0, 15.0], [10.0] * 4, [10.0] * 4])}
    v = rc.judge_trials(SETTING, runs, {"width": 40.0}, {"width"})
    r = v["results"][0]
    assert v["verdict"] == "undecided" and r["status"] == "undecided" and r["se"] > 1.0
    record = {"settings": {"step_mm": {"levels": [0.1, 0.05, 0.025], "trials": 4, **v}}}
    text = " ".join(rc.lines(record))
    assert "could not be told from noise" in text and "with the same 4 trials at each level" in text, text


def test_a_trial_that_loses_its_value_at_one_level_is_lost() -> None:
    runs = {"gap=1": _runs([[10.0] * 4, [10.0] * 4, [10.0, 10.0, float("nan"), 10.0]])}
    v = rc.judge_trials(SETTING, runs, {"width": 30.0}, {"width"})
    assert v["verdict"] == "not_converged" and v["results"][0]["status"] == "lost"


def test_a_trial_where_the_result_does_not_exist_at_any_level_is_left_out_not_lost() -> None:
    # A result defined only in some trials (e.g. a crossing that a trial never reaches) is missing at every level of that
    # trial: it is not lost to the setting, and the other trials are judged.
    nan = float("nan")
    runs = {"gap=1": _runs([[10.0, nan, 10.0, 10.0], [10.0, nan, 10.0, 10.0], [10.0, nan, 10.0, 10.0]])}
    v = rc.judge_trials(SETTING, runs, {"width": 30.0}, {"width"})
    assert v["results"][0]["status"] == "converged" and v["results"][0]["trials"] == 3


def test_a_result_the_study_has_no_number_of_at_a_setting_is_not_lost_there() -> None:
    # A width that only one part of the study returns is no number in the study's own runs of the other part either: the
    # finer runs lost nothing. Known positive: where the study has a number, none at any level is still a loss.
    nan = float("nan")
    cells = [{"cell": {"gap": 1}, "metrics": {"width": {"values": [10.0, 10.1]}, "depth": {"values": [2.0, 2.0]}}},
             {"cell": {"gap": 4}, "metrics": {"width": {"values": [nan, nan]}, "depth": {"values": [3.0, 3.1]}}}]
    had = rc.measured_at(cells)
    assert had == {"gap=1": {"width": (2, 2), "depth": (2, 2)}, "gap=4": {"depth": (2, 2)}}
    level = [{"width": nan, "depth": 3.0}] * 4
    names = {"width", "depth"}
    trials = rc.judge_trials(SETTING, {"gap=4": [level, level, level]}, {"width": 30.0, "depth": 1.0}, names, had)
    assert [r["result"] for r in trials["results"]] == ["depth"]
    single = rc.judge(SETTING, {"gap=4": [level[0]] * 3}, {"width": 30.0, "depth": 1.0}, names, had)
    assert [r["result"] for r in single["results"]] == ["depth"]
    for verdict in (rc.judge_trials(SETTING, {"gap=1": [level, level, level]}, {"width": 30.0, "depth": 1.0}, names, had),
                    rc.judge(SETTING, {"gap=1": [level[0]] * 3}, {"width": 30.0, "depth": 1.0}, names, had),
                    rc.judge(SETTING, {"gap=4": [level[0]] * 3}, {"width": 30.0, "depth": 1.0}, names)):
        assert any(r["result"] == "width" and r["status"] == "lost" for r in verdict["results"])


def test_a_result_only_one_trial_has_is_not_judged_converged() -> None:
    nan = float("nan")
    v = rc.judge_trials(SETTING, {"gap=1": _runs([[10.0, nan, nan, nan]] * 3)}, {"width": 30.0}, {"width"})
    assert v["results"][0]["status"] == "undecided" and v["verdict"] != "converged"


def test_the_spread_picks_are_settings_that_measured_a_headline() -> None:
    # A part of the study that never returns the headline (another kind of run) is not picked to judge it.
    cells = [{"cell": {"part": "a", "gap_mm": g}, "metrics": {"width": {"values": [g]}}} for g in (1.0, 2.0, 3.0)]
    cells += [{"cell": {"part": "b", "gap_mm": g}, "metrics": {"count": {"values": [1.0]}}} for g in range(20)]
    picked = rc.pick_cells(cells, {"width"}, most=4)
    assert picked and all(c["part"] == "a" for c in picked), picked


def test_trials_that_are_the_very_same_numbers_at_every_level_checked_nothing() -> None:
    rows = [[10.0, 10.5, 9.5, 10.2]] * 3
    v = rc.judge_trials(SETTING, {"gap=1": _runs(rows), "gap=4": _runs(rows)}, {"width": 30.0}, {"width"})
    assert v["verdict"] == "no_effect" and "same seeds" in v["why"]


def test_noise_alone_is_never_a_change() -> None:
    # Different trials with the same seeds at each level would be identical; trials that differ across levels by the
    # code's own draws are judged by the paired differences, so small ones cannot make a not-converged verdict.
    runs = {"gap=1": _runs([[10.01, 9.98, 10.03, 10.0], [10.0, 10.02, 9.99, 10.01], [10.02, 9.99, 10.0, 10.0]])}
    assert rc.judge_trials(SETTING, runs, {"width": 30.0}, {"width"})["verdict"] in ("converged", "undecided")


STOCHASTIC_PROTOCOL: dict[str, Any] = {
    "grid": {"gap_mm": [1.0, 2.0, 3.0, 4.0]},
    "numerical_settings": {"step_mm": {"search": 0.1, "check": [0.05, 0.025]}},
}


def _stochastic_quest(tmp_path: Path, body: str) -> Path:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(
        "import random\n\ndef run_trial(cell, trial, seed):\n    rng = random.Random(seed)\n" + body, encoding="utf-8")
    (root / "raw").mkdir()
    cells = [{"cell": {"gap_mm": g, "step_mm": 0.1}, "metrics": {"width": {"values": [10.0 * g]}}}
             for g in (1.0, 2.0, 3.0, 4.0)]
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return root


async def _check_stochastic(root: Path) -> dict[str, Any]:
    import sys

    from core.execution import SharedInterpreterExecutor

    protocol, why = plan.normalize_protocol(dict(STOCHASTIC_PROTOCOL))
    assert why is None, why
    return await rc.run(SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, protocol,
                        deterministic=False, timeout_s=300, env=None, thresholds=None, in_each_run=None,
                        names={"width"})


@pytest.mark.asyncio
async def test_a_simulation_with_random_numbers_is_run_again_and_a_step_bias_is_found(tmp_path: Path) -> None:
    # the value carries a bias that grows with the step, and noise; the code draws a different number of values by step,
    # so the noise differs by level too
    root = _stochastic_quest(tmp_path, (
        "    for _ in range(int(1 / cell['step_mm'])):\n        rng.random()\n"
        "    return {'width': 10.0 * cell['gap_mm'] + 100.0 * cell['step_mm'] + rng.gauss(0, 0.01)}\n"))
    record = await _check_stochastic(root)
    assert record["status"] == "gaps", record
    step = record["settings"]["step_mm"]
    assert step["verdict"] == "not_converged" and step["trials"] == rc.STOCHASTIC_TRIALS
    assert all(r["status"] == "not_converged" and r["trials"] == rc.STOCHASTIC_TRIALS for r in step["results"])
    rc.write(root, record)
    gaps = rc.evidence_gaps(root, plan.normalize_protocol(dict(STOCHASTIC_PROTOCOL))[0])
    assert gaps and "not converged" in gaps[0] and "with the same 4 trials at each level" in gaps[0]


@pytest.mark.asyncio
async def test_noise_alone_does_not_make_a_simulation_with_random_numbers_not_converged(tmp_path: Path) -> None:
    root = _stochastic_quest(tmp_path, (
        "    for _ in range(int(1 / cell['step_mm'])):\n        rng.random()\n"
        "    return {'width': 10.0 * cell['gap_mm'] + rng.gauss(0, 0.01)}\n"))
    record = await _check_stochastic(root)
    step = record["settings"]["step_mm"]
    assert record["status"] != "not_judged" and step["verdict"] in ("converged", "undecided"), step


@pytest.mark.asyncio
async def test_a_simulation_with_random_numbers_that_ignores_the_step_checked_nothing(tmp_path: Path) -> None:
    root = _stochastic_quest(tmp_path, "    return {'width': 10.0 * cell['gap_mm'] + rng.gauss(0, 0.01)}\n")
    record = await _check_stochastic(root)
    assert record["settings"]["step_mm"]["verdict"] == "no_effect" and record["status"] == "gaps"


@pytest.mark.asyncio
async def test_each_level_gets_the_same_trials_on_the_same_seeds(monkeypatch, tmp_path: Path) -> None:
    root = _stochastic_quest(tmp_path, "    return {'width': 1.0}\n")
    asked: list[tuple[dict[str, Any], dict[str, Any]]] = []

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        asked.append((dict(cell), dict(kw)))
        return run_estimate.Probe(None, None, dict(cell), 1.0,
                                  trials=[{"width": 10.0 * cell["gap_mm"]}] * kw["fixed_trials"]), ""

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    protocol, _why = plan.normalize_protocol(dict(STOCHASTIC_PROTOCOL))
    await rc.run(None, "python", root, protocol, deterministic=False, timeout_s=60, env=None, thresholds=None,
                 in_each_run=None, names={"width"})
    assert asked and all(kw["fixed_trials"] == rc.STOCHASTIC_TRIALS and kw["deterministic"] is False for _c, kw in asked)
    by_gap: dict[float, set[str]] = {}
    levels: dict[float, set[float]] = {}
    for cell, kw in asked:
        by_gap.setdefault(cell["gap_mm"], set()).add(kw["seed_key"])
        levels.setdefault(cell["gap_mm"], set()).add(cell["step_mm"])
    assert all(len(keys) == 1 for keys in by_gap.values()), "one seed key for every level of a setting"
    assert all(len(v) == 3 for v in levels.values())
    assert all("step_mm" not in key for keys in by_gap.values() for key in keys), "the numerical setting is not in it"
    assert len({next(iter(k)) for k in by_gap.values()}) == len(by_gap), "other settings keep their own seeds"


@pytest.mark.asyncio
async def test_a_level_that_gives_fewer_trials_than_asked_ends_that_setting(monkeypatch, tmp_path: Path) -> None:
    root = _stochastic_quest(tmp_path, "    return {'width': 1.0}\n")

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        return run_estimate.Probe(None, None, dict(cell), 1.0, trials=[{"width": 1.0}] * 2), ""

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    protocol, _why = plan.normalize_protocol(dict(STOCHASTIC_PROTOCOL))
    record = await rc.run(None, "python", root, protocol, deterministic=False, timeout_s=60, env=None, thresholds=None,
                          in_each_run=None, names={"width"})
    step = record["settings"]["step_mm"]
    assert step["verdict"] == "not_run" and step["not_run"] == step["settings_chosen"]


def test_a_setting_with_one_result_not_converged_and_one_undecided_names_each_for_what_it_is() -> None:
    runs = {"gap=1": _runs([[40.0, 40.5, 39.5, 40.0], [30.0, 30.5, 29.5, 30.0], [25.0, 25.5, 24.5, 25.0]])}
    other = {"gap=4": [[{"width": v} for v in level] for level in
                       [[11.0, 13.0, 9.0, 15.0], [10.0] * 4, [10.0] * 4]]}
    v = rc.judge_trials(SETTING, {**runs, **other}, {"width": 40.0}, {"width"})
    assert v["verdict"] == "not_converged"
    assert {r["status"] for r in v["results"]} == {"not_converged", "undecided"}
    text = " ".join(rc.lines({"settings": {"step_mm": {"levels": [0.1, 0.05, 0.025], "trials": 4, **v}}}))
    assert "1 result(s) are not converged" in text and "1 more could not be told from noise" in text, text


async def _spec_of_one_call(monkeypatch, tmp_path: Path, **kw: Any) -> dict[str, Any]:  # noqa: ANN401
    """The spec ``_time_one`` writes for the harness, read inside the fake run."""
    seen: dict[str, Any] = {}

    async def fake_run(executor, cmd, *, cwd, timeout_s, env=None):  # noqa: ANN001
        seen.update(json.loads((tmp_path / cmd[2]).read_text(encoding="utf-8")))
        return type("R", (), {"returncode": 1, "timed_out": False, "stderr": "", "peak_mb": None})()

    monkeypatch.setattr(run_estimate._outside, "execute_keeping_only_finished", fake_run)
    await run_estimate._time_one(None, "python", tmp_path, "code/simulate.py", {"a": 1}, runs=10, deterministic=False,
                                 timeout_s=5, env=None, thresholds=None, **kw)
    return seen


@pytest.mark.asyncio
async def test_a_timing_stops_early_and_seeds_trials_from_the_setting_s_own_key_by_default(monkeypatch,
                                                                                          tmp_path: Path) -> None:
    from core import trial_runner

    spec = await _spec_of_one_call(monkeypatch, tmp_path)
    assert spec["stop_after_s"] and len(spec["trials"]) > 1
    assert [t["seed"] for t in spec["trials"]] == [
        trial_runner.trial_seed(0, trial_runner.cell_key({"a": 1}), t) for t in range(len(spec["trials"]))]


@pytest.mark.asyncio
async def test_fixed_trials_have_no_early_stop_and_take_their_seeds_from_the_seed_key(monkeypatch,
                                                                                    tmp_path: Path) -> None:
    from core import trial_runner

    spec = await _spec_of_one_call(monkeypatch, tmp_path, fixed_trials=4, seed_key="shared")
    assert "stop_after_s" not in spec and len(spec["trials"]) == 4
    assert [t["seed"] for t in spec["trials"]] == [trial_runner.trial_seed(0, "shared", t) for t in range(4)]


def test_the_sentence_says_the_same_trials_were_run_and_what_noise_hides(tmp_path: Path) -> None:
    from core import refinement_check as r

    ran = {"dt": {"settings_run": 8, "trials": 4, "verdict": "undecided", "results": [
        {"setting": "a", "result": "drag", "status": "undecided"}, {"setting": "b", "result": "drag", "status": "converged"}]}}
    assert r._opening(ran) == ("Of the study's settings, 8 were run again with finer values of the numerical setting `dt`, with "
                               "the same 4 trials (the same random seeds) at every value.")
    assert r._not_converged(ran) == []
    assert r._undecided(ran) == ["With finer values of `dt`, the change of `drag` could not be told from the scatter of the "
                                 "trials run again at one setting or more."]
    ran["dt"]["results"].append({"setting": "c", "result": "drag", "status": "not_converged"})
    assert r._undecided(ran) == [] and "`drag` was not converged" in r._not_converged(ran)[0]


def test_a_change_within_the_trials_scatter_is_no_numerical_error_measured(tmp_path: Path) -> None:
    rows = [{"setting": "a", "result": "drag", "values": [1.0, 1.2, 1.25], "se": 0.2, "error": 0.3},
            {"setting": "b", "result": "drag", "values": [1.0, 1.2, 1.25], "se": 0.01, "error": 0.3},
            {"setting": "c", "result": "lift", "values": [1.0, 1.1], "error": 0.15}]
    rc.write(tmp_path, {"settings": {"dt": {"results": rows}}})
    found = rc.numerical_errors(tmp_path)
    assert found["drag"]["by_setting"] == {"b": 0.3} and found["lift"]["by_setting"] == {"c": 0.15}


def test_the_paper_is_told_of_the_check_in_the_plan_s_words(tmp_path: Path) -> None:
    root, p = _shapes(tmp_path)["ran"]
    assert "`step_mm`" in rc._run_sentence(root, p) and "`width`" in rc._run_sentence(root, p)
    said = rc.run_sentence(root, {**p, "labels": {"width": "Width of the pan (mm)"}})
    assert "finer values of step mm, width of the pan was not converged" in said and "`" not in said and "_" not in said
