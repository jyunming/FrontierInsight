"""What the analysis reports for a setting must be what ran at that setting (core/reported_settings.py, made after the run
through core/result_checks.py). Neutral toy records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import reported_settings as rs
from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
from core.engine import Engine
from core.execution import ExecutionResult

RATES = [1.0, 2.0, 4.0, 8.0, 16.0]


def _record(rates: list[float] = RATES, sizes: tuple[int, ...] = (10,)) -> dict[str, Any]:
    cells = []
    for size in sizes:
        for r in rates:
            cells.append({"cell": {"rate": r, "size": size}, "key": f"rate={r}", "planned": 1, "ok": 1, "failed": 0,
                          "metrics": {"gain": {"values": [r * 3.0 + size]}, "loss": {"values": [100.0 / r]},
                                      "rate_hz": {"values": [r]}, "flat": {"values": [7.0]}}})
    return {"schema": "fi.trials/v1", "cells": cells}


def _rows(rate_of: Any) -> list[dict[str, float]]:
    return [{"rate_hz": rate_of(r), "gain": r * 3.0 + 10, "loss": 100.0 / r} for r in RATES]


def _cells() -> list[dict[str, Any]]:
    return rs.cells_of(_record())


def test_rows_that_carry_one_settings_results_under_another_are_caught_with_the_real_values() -> None:
    found = rs.problems(_cells(), [("", {"series": _rows(lambda r: 1.0)})])
    assert len(found) == 1
    m = found[0]
    assert (m.path, m.column, m.axis, m.wrong, m.rows) == ("series", "rate_hz", "rate", 4, 5)
    assert m.reported == [1.0] and m.ran[:3] == [2.0, 4.0, 8.0]
    assert "reports `rate_hz` as 1 in 4 of 5 rows whose results ran at `rate` = 2, 4, 8, 16" in m.says()
    assert m.top == "series"


def test_rows_that_carry_what_ran_pass_in_every_table_shape() -> None:
    assert rs.problems(_cells(), [("", {"series": _rows(lambda r: r)})]) == []
    columns = {"rate_hz": RATES, "gain": [r * 3.0 + 10 for r in RATES], "loss": [100.0 / r for r in RATES]}
    assert rs.problems(_cells(), [("summary", columns)]) == []
    bad = dict(columns, rate_hz=[1.0] * 5)
    assert [m.column for m in rs.problems(_cells(), [("summary", bad)])] == ["rate_hz"]


def test_a_slice_of_the_grid_reported_at_one_setting_is_not_a_collapsed_axis() -> None:
    cells = rs.cells_of(_record(RATES, sizes=(10, 20)))
    rows = [{"size": 20, "rate_hz": r, "gain": r * 3.0 + 20, "loss": 100.0 / r} for r in RATES]
    assert rs.problems(cells, [("", {"sweep": rows})]) == []


def test_rows_that_match_no_cell_are_not_judged_and_a_table_with_one_row_per_cell_is_a_collapsed_axis() -> None:
    derived = [{"rate_hz": 1.0, "gain": 123.0 + i, "other": 5.0 * i} for i in range(5)]
    found = rs.problems(_cells(), [("", {"d": derived})])
    assert len(found) == 1 and found[0].collapsed and "in all 5 rows" in found[0].says() and found[0].ran == RATES
    # fewer rows than cells: could be any slice
    assert rs.problems(_cells(), [("", {"d": derived[:3]})]) == []


def test_a_study_that_varies_nothing_or_a_report_with_no_table_has_nothing_to_compare() -> None:
    assert rs.problems(rs.cells_of(_record([1.0])), [("", {"series": _rows(lambda r: 1.0)})]) == []
    assert rs.problems(_cells(), [("", {"mean": 3.0, "name": "x"})]) == []
    assert rs.problems([], [("", {"series": _rows(lambda r: 1.0)})]) == []


def test_a_column_is_a_setting_only_when_named_for_one() -> None:
    assert rs.names_setting("rate", "rate") and rs.names_setting("rate_hz", "rate") and rs.names_setting("rate", "rate_hz")
    assert rs.names_setting("RateHz", "rate")
    assert not rs.names_setting("rate_error", "rate") and not rs.names_setting("max_rate_hz", "rate")
    assert not rs.names_setting("rateless", "rate") and not rs.names_setting("", "rate")


def test_the_request_says_what_differs_and_ends_with_the_instruction() -> None:
    found = rs.problems(_cells(), [("", {"series": _rows(lambda r: 1.0)})])
    text = rs.directive(found, _cells())
    assert text.startswith("FI compared what the analysis reports for each setting with the settings that really ran")
    assert "The study's settings are `rate`." in text
    assert text.rstrip().endswith("Change nothing else.") and 'entry["cell"]' in text
    assert "left out" in rs.writer_note(found) and "in the discussion" in rs.writer_note(found)
    assert rs.keys_to_leave_out(found) == ["series", "rate_hz"]


def test_the_summaries_under_data_results_are_read_with_the_printed_result(tmp_path: Path) -> None:
    folder = tmp_path / "data" / "results"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({"series": _rows(lambda r: 1.0)}), encoding="utf-8")
    (folder / "broken.json").write_text("{", encoding="utf-8")
    got = rs.reported_of(tmp_path, {"x": 1})
    assert [w for w, _ in got] == ["", "summary"]
    assert [m.top for m in rs.problems(_cells(), got)] == [""]


# ---- through the engine ---------------------------------------------------------------------------------------------------


def _engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: Any) -> Engine:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    eng = Engine(Config(
        topic="a neutral topic", title="reported", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, oracle_check="off"),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60, split_analysis=True),
        knowledge=KnowledgeConfig(enabled=False), output=OutputConfig(output_dir=tmp_path / "outputs"),
    ))
    eng._trial_mode = True
    (eng.quest_root / "raw").mkdir(parents=True, exist_ok=True)
    (eng.quest_root / "raw" / "trials.json").write_text(json.dumps(_record()), encoding="utf-8")
    eng._rows = rows  # type: ignore[attr-defined]
    return eng


def _run(eng: Engine) -> ExecutionResult:
    printed = {"series": eng._rows, "mean_gain": 5.0}  # type: ignore[attr-defined]
    return ExecutionResult(0, "log line\nRESULT_JSON: " + json.dumps(printed), "", 1.0, False)


@pytest.mark.asyncio
async def test_results_that_do_not_match_what_ran_are_sent_back_like_a_failed_run_twice_then_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _engine(tmp_path, monkeypatch, _rows(lambda r: 1.0))
    state: dict[str, Any] = {"iteration": 0}
    for n in (1, 2):
        result, script = await eng._results_match_run(state, _run(eng), None, True)
        assert result.returncode == 1 and script == "experiment.py", n
        assert "RESULT_JSON" not in result.stdout and "log line" in result.stdout
        assert "FI compared what the analysis reports" in result.stderr and "reports `rate_hz` as 1" in result.stderr
        assert not (eng.quest_root / "needs" / "RESULT_CHECK.json").exists()
    # the third time the repairs are spent: the run is kept as it is and what is wrong is left out
    result, script = await eng._results_match_run(state, _run(eng), None, True)
    assert result.returncode == 0 and script is None
    record = json.loads((eng.quest_root / "needs" / "RESULT_CHECK.json").read_text(encoding="utf-8"))
    assert record["removed_quantities"] == ["rate_hz", "series"]
    assert eng._left_out_quantities() == {"rate_hz", "series"}
    assert eng._without_typed_results({"series": [1], "rate_hz": 1, "mean_gain": 5.0}) == {"mean_gain": 5.0}
    note = eng._run_checks_note()
    assert "left out" in note and "in the discussion" in note and "reports `rate_hz`" in note
    # a new design iteration has its own repairs, and a clean run removes the record
    again, _ = await eng._results_match_run({"iteration": 1}, _run(eng), None, True)
    assert again.returncode == 1
    eng._rows = _rows(lambda r: r)  # type: ignore[attr-defined]
    clean, script = await eng._results_match_run({"iteration": 1}, _run(eng), "experiment.py", True)
    assert clean.returncode == 0 and script == "experiment.py"
    assert not (eng.quest_root / "needs" / "RESULT_CHECK.json").exists() and eng._left_out_quantities() == set()
    assert eng._run_checks_note() == ""


@pytest.mark.asyncio
async def test_no_repair_is_asked_when_the_quest_has_none_left_or_the_run_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(tmp_path, monkeypatch, _rows(lambda r: 1.0))
    spent = {"iteration": 0, "exec_reflect_iter": eng.config.engine.exec_reflect_max_iterations}
    result, _ = await eng._results_match_run(spent, _run(eng), None, True)
    assert result.returncode == 0 and (eng.quest_root / "needs" / "RESULT_CHECK.json").is_file()
    failed = ExecutionResult(1, "", "Traceback", 1.0, False)
    got, script = await eng._results_match_run({"iteration": 0}, failed, "simulate.py", True)
    assert got is failed and script == "simulate.py"
    eng._trial_mode = False
    got, _ = await eng._results_match_run({"iteration": 0}, _run(eng), None, True)
    assert got.returncode == 0


# ---- the numbers printed under a result's own name ------------------------------------------------------------------------

DOSES, SIZES = [0.5, 1.5, 3.0], [10, 50]
HITS = {0.5: 4, 1.5: 11, 3.0: 17}  # yes-trials of 20 at each dose
WIDTHS = [2.0, 2.5, 3.0, 9.0] * 5
TOY = {"metrics": [{"id": "hit_rate", "kind": "proportion", "role": "result", "label": "Hit rate",
                    "estimand": "the share of trials that hit", "unit": "trial"},
                   {"id": "width", "kind": "mean", "role": "result", "label": "Width (mm)",
                    "estimand": "the mean width", "unit": "trial"}],
       "grid": {"dose": DOSES, "size": SIZES}}


def _toy(**lost: Any) -> dict[str, Any]:
    """Each dose and size with 20 trials, each a yes or no and a width, and two entries of parts of each trial without the yes/no."""
    cells = []
    for dose in DOSES:
        for size in SIZES:
            cell = {"dose": dose, "size": size}
            hits = [1.0] * HITS[dose] + [0.0] * (20 - HITS[dose])
            cells.append({"cell": cell, "ok": 20, "failed": 0, "metrics": {
                "hit_rate": {"values": hits}, "width": {"values": [w * dose + size for w in WIDTHS], **lost}}})
            cells += [{"cell": {**cell, "part": part}, "level": {"part": part}, "ok": 20, "failed": 0,
                       "metrics": {"depth": {"values": [1.0, 2.0]}}} for part in ("front", "back")]
    return {"cells": cells}


def _rates(at: Any = lambda dose: HITS[dose] / 20) -> dict[str, Any]:
    return {"by_dose": {str(d): {str(s): {"hit_rate": at(d), "hit_rate_count": 0} for s in SIZES} for d in DOSES}}


def _last_entry_wins(record: dict[str, Any]) -> dict[str, Any]:
    """An analysis that writes every entry of one dose and size over the one before: only the last, a part, is left."""
    kept = {(c["cell"]["dose"], c["cell"]["size"]): c["metrics"].get("hit_rate", {}).get("values", []) for c in record["cells"]}
    return {"by_dose": {str(d): {str(s): {"hit_rate": sum(v) / len(v) if (v := kept[(d, s)]) else 0.0} for s in SIZES} for d in DOSES}}


def test_a_result_printed_as_0_where_the_trials_gave_another_is_contradicted_with_both_numbers() -> None:
    record = _toy()
    found = rs.contradicted(record, TOY, _last_entry_wins(record))
    assert len(found) == 6 and {q.result for q in found} == {"hit_rate"}
    assert found[0].says() == "`hit_rate` at dose=0.5, size=10: printed 0, FI's record of the 20 trials there gives 0.2"
    said = rs.value_directive(found)
    assert found[-1].says() in said and said.endswith("Change nothing else.") and "Do not type in the numbers above" in said
    assert rs.contradicted(record, TOY, _rates()) == []


@pytest.mark.parametrize("name, printed", [
    ("the mean", lambda v: sum(v) / len(v)), ("the median", lambda v: (v[1] + v[2]) / 2), ("a trimmed mean", lambda v: (v[1] + v[2]) / 2),
    ("a bound", min), ("rounded", lambda v: round(sum(v) / len(v), 1)), ("four digits", lambda v: float(f"{sum(v) / len(v):.4g}")),
    ("another unit", lambda v: 100 * sum(v) / len(v)),
])
def test_an_honest_statistic_of_the_trials_is_not_contradicted(name: str, printed: Any) -> None:
    record = _toy()
    whole = {f"dose={c['cell']['dose']}, size={c['cell']['size']}": {"width": printed(c["metrics"]["width"]["values"])}
             for c in record["cells"] if "width" in c["metrics"]}
    assert rs.contradicted(record, TOY, whole) == [], name
    assert [q.verdict for q in rs.printed_places(record, TOY, whole)] == ["right"] * 6
    half = {k: {"width": v["width"] / 20} for k, v in whole.items()}
    assert len(rs.contradicted(record, TOY, half)) == 6, "another factor than a unit is found"


def test_a_share_as_a_percentage_and_a_pooled_value_pass_and_a_wrong_pooled_one_does_not() -> None:
    record = _toy()
    assert rs.contradicted(record, TOY, _rates(lambda d: 100 * HITS[d] / 20)) == []
    pooled = {"by_dose": {str(d): {"hit_rate": HITS[d] / 20, "width": sum(WIDTHS) / 20 * d + 30} for d in DOSES}}
    assert rs.contradicted(record, TOY, pooled) == []
    pooled["by_dose"]["3.0"]["width"] = 500.0
    assert [(q.setting, q.printed) for q in rs.contradicted(record, TOY, pooled)] == [("dose=3", 500.0)]


def test_a_setting_where_a_trial_gave_no_value_is_not_judged() -> None:
    printed = {f"dose={d}, size={s}": {"width": 0.0} for d in DOSES for s in SIZES}
    record = _toy()
    assert len(rs.contradicted(record, TOY, printed)) == 6
    for c in record["cells"]:
        if "width" in c["metrics"]:
            c["metrics"]["width"]["values"][0] = float("nan")
    assert rs.contradicted(record, TOY, printed) == [], "an analysis may count such a trial as it likes"
    record = _toy()
    for c in record["cells"]:
        c["failed"] = 1
    assert rs.contradicted(record, TOY, printed) == []
    record = _toy()
    for c in record["cells"]:
        if "width" in c["metrics"]:
            c["metrics"]["width"]["values"].pop()
    assert rs.contradicted(record, TOY, printed) == [], "a trial that ended without the name gave no value either"


def test_a_share_in_a_unit_that_is_no_percentage_is_contradicted() -> None:
    assert len(rs.contradicted(_toy(), TOY, _rates(lambda d: 10 * HITS[d] / 20))) == 6


def test_fis_value_never_goes_under_a_heading_of_the_scripts() -> None:
    """The script prints a formula's value beside its own summary, both under the result's name, and the summary is 0 at one
    dose: FI cannot tell which of the two was the summary, so its value stands under the setting alone, and what the trials
    contradict goes at every dose."""
    def table(at: Any) -> dict[str, Any]:
        return {f"dose={d}, size={s}": {"hit_rate": at(d)} for d in DOSES for s in SIZES}

    record, printed = _toy(), {"formula": table(lambda d: 0.99), "summary": table(lambda d: HITS[d] / 20 if d > 1 else 0.0)}
    places = rs.printed_places(record, TOY, printed)
    assert sorted(q.verdict for q in places) == ["right"] * 4 + ["wrong"] * 8
    after = rs.with_recorded(printed, rs.replacements(places), ["hit_rate", "width"])
    for s in SIZES:
        assert after["formula"][f"dose=0.5, size={s}"] == after["summary"][f"dose=0.5, size={s}"] == {}
        assert after[f"dose=0.5, size={s}"] == {"hit_rate": 0.2}
        assert after["formula"][f"dose=3.0, size={s}"] == {} and after[f"dose=3, size={s}"] == {"hit_rate": 0.85}
        assert after["summary"][f"dose=3.0, size={s}"] == {"hit_rate": 0.85}
    only = {"formula": printed["formula"]}
    after = rs.with_recorded(only, rs.replacements(rs.printed_places(record, TOY, only)), ["hit_rate"])
    assert not any(after["formula"].values()) and after["dose=3, size=10"] == {"hit_rate": 0.85}


def test_a_number_under_the_results_own_name_and_setting_alone_is_the_result_whatever_stands_beside_it() -> None:
    """The script's main table is all 0 and a finer run it also prints is right. The main table was taken for something else."""
    record = _toy()
    printed = {**_last_entry_wins(record), "finer": _rates()}
    assert {(q.setting, q.printed) for q in rs.contradicted(record, TOY, printed)} == {
        (f"dose={d:g}, size={s}", 0.0) for d in DOSES for s in SIZES}
    after = rs.with_recorded(printed, rs.replacements(rs.printed_places(record, TOY, printed)), ["hit_rate", "width"])
    assert after["by_dose"]["0.5"]["10"] == {"hit_rate": 0.2} and after["finer"]["by_dose"]["0.5"]["10"]["hit_rate"] == 0.2
    assert rs.contradicted(record, TOY, {**_rates(), "finer": _last_entry_wins(record)}) == [], "under a heading FI cannot tell"


def test_a_table_is_something_else_as_a_whole_or_not_at_all() -> None:
    """The main table stands under a heading and is all 0; a finer run of one dose is right. The zeros of that dose were taken
    for something else and stayed in the results beside FI's own values."""
    record = _toy()
    printed = {"results": _last_entry_wins(record), "finer": {f"dose=0.5, size={s}": {"hit_rate": 0.2} for s in SIZES}}
    assert len(rs.contradicted(record, TOY, printed)) == 6
    after = rs.with_recorded(printed, rs.replacements(rs.printed_places(record, TOY, printed)), ["hit_rate", "width"])
    assert not any(cell for by in after["results"]["by_dose"].values() for cell in by.values())


def test_what_cannot_be_told_is_not_judged() -> None:
    record = _toy()
    right = _rates()
    beside = {**right, "theory": {"by_dose": {str(d): {str(s): {"hit_rate": 0.99} for s in SIZES} for d in DOSES}}}
    assert rs.contradicted(record, TOY, beside) == [], "printed right elsewhere: this one is something else"
    assert rs.contradicted(record, TOY, {"hit_rate": 0.0}) == [], "no setting is named"
    assert rs.contradicted(record, TOY, {"dose=0.7": {"hit_rate": 0.0}}) == [], "a setting that never ran"
    assert rs.contradicted(record, TOY, {"dose=0.5": {"reference": {"hit_rate": 0.0}}}) == [], "the reference's own number"
    assert rs.contradicted(record, {**TOY, "optimisation": {"objective": "width"}}, _last_entry_wins(record)) == []
    assert rs.contradicted(record, {"metrics": []}, _last_entry_wins(record)) == [] and rs.contradicted({}, TOY, _rates()) == []


@pytest.mark.parametrize("printed", [
    {"rows": [{"dose": d, "size": s, "hit_rate": 0.0} for d in DOSES for s in SIZES]},
    {"dose": [0.5, 1.5, 3.0], "hit_rate": [0.0, 0.0, 0.0]},
    {"hit_rate": {f"dose={d}, size={s}": {"mean": 0.0} for d in DOSES for s in SIZES}},
    {"hit_rate": {"0.5": 0.0, "1.5": 0.0, "3.0": 0.0}},
])
def test_the_forms_an_analysis_prints_its_results_in_are_read(printed: dict[str, Any]) -> None:
    assert {q.result for q in rs.contradicted(_toy(), TOY, printed)} == {"hit_rate"}


def test_fis_own_values_take_the_place_of_the_contradicted_ones() -> None:
    record = _toy()
    printed = _last_entry_wins(record)
    printed["by_dose"]["0.5"]["10"].update(hit_rate_count=0, hit_rate_total=0, width=12.0, note="x")
    printed["hit_rate"] = 0.0
    places = rs.printed_places(record, TOY, printed)
    after = rs.with_recorded(printed, rs.replacements(places), ["hit_rate", "width"])
    assert after["by_dose"]["0.5"]["10"] == {"hit_rate": 0.2, "width": 12.0, "note": "x"}, "the counts of the wrong number go too"
    assert after["by_dose"]["3.0"]["50"] == {"hit_rate": 0.85} and "hit_rate" not in after, "a number at no setting goes"
    assert printed["hit_rate"] == 0.0 and rs.with_recorded(printed, []) is printed
    kept = rs.with_recorded(printed, rs.replacements(places), ["hit_rate", "hit_rate_total"])
    assert kept["by_dose"]["0.5"]["10"]["hit_rate_total"] == 0, "a result of the plan is never taken for a list of another's"


def _drawn(root: Path, stem: str, ylabel: str, lines: list[dict[str, Any]]) -> None:
    for folder in ("figures", ".fi/figure_records"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / "figures" / f"{stem}.png").write_bytes(b"x")
    (root / ".fi" / "figure_records" / f"{stem}.seed0.json").write_text(
        json.dumps({"axes": [{"xlabel": "Dose", "ylabel": ylabel, "lines": lines}]}), encoding="utf-8")


def _figures(root: Path) -> None:
    _drawn(root, "labelled", "Hit rate", [{"x": DOSES, "y": [0.3, 0.2, 0.1]}])
    _drawn(root, "drawn", "Share", [{"x": DOSES, "y": [0.0, 0.0, 0.0]}])
    _drawn(root, "other", "Width (mm)", [{"x": DOSES, "y": [w * 4.125 + 10 for w in DOSES]}])
    _drawn(root, "limit", "Share", [{"x": [0.0, 1.0], "y": [0.0, 0.0]}])


@pytest.mark.asyncio
async def test_contradicted_numbers_are_sent_back_and_then_fis_values_stand_without_the_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import file_tables, quality_report, result_checks

    eng = _engine(tmp_path, monkeypatch, None)
    root, record = eng.quest_root, _toy()
    (root / "raw" / "trials.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(eng, "_protocol_block", lambda state, **_k: TOY)
    ran = ExecutionResult(0, "hit_rate is 0.0 everywhere\nall read\nRESULT_JSON: " + json.dumps(_last_entry_wins(record)), "", 1.0, False)
    for _ in range(result_checks.REPAIRS):
        _figures(root)
        result, script = await eng._results_match_run({"iteration": 0}, ran, None, True)
        assert result.returncode == 1 and script == "experiment.py"
        assert "`hit_rate` at dose=0.5, size=10: printed 0, FI's record of the 20 trials there gives 0.2" in result.stderr
    _figures(root)
    result, _ = await eng._results_match_run({"iteration": 0}, ran, None, True)
    assert result.returncode == 0
    kept = json.loads((root / "needs" / "RESULT_CHECK.json").read_text(encoding="utf-8"))
    assert kept["removed_quantities"] == [] and result_checks.left_out_by_record(root) == {}, "FI's record of the result stays usable"
    assert kept["removed_figures"] == ["drawn.png", "labelled.png"]
    assert sorted(p.name for p in (root / "figures").glob("*.png")) == ["limit.png", "other.png"]
    assert result_checks.replaced_names(root) == {"hit_rate"}
    after = eng._with_recorded_values(_last_entry_wins(record), {})
    assert after == {"by_dose": {str(d): {str(s): {"hit_rate": HITS[d] / 20} for s in SIZES} for d in DOSES}}
    note = eng._run_checks_note()
    assert "report `hit_rate` from them" in note and "`drawn.png`" in note and "not in the simulation" in note
    shown = eng._stdout_for_models(ran.stdout)
    assert "0.0 everywhere" not in shown and "all read" in shown and "FI's own values" in shown
    said = [p["text"] for p in quality_report._checks_problems(quality_report._Quest(root))]
    assert any("the analysis script printed numbers for hit_rate that the trials contradict" in t for t in said)
    # the files the script wrote hold the wrong numbers too: no table of the paper is made of them
    (root / "data" / "results").mkdir(parents=True, exist_ok=True)
    (root / "data" / "results" / "hit_rate.csv").write_text("dose,10,50\n0.5,0.0,0.0\n", encoding="utf-8")
    (root / "data" / "results" / "all.csv").write_text("dose,hit_rate,hit_rate_total,width\n0.5,0.0,0,17\n", encoding="utf-8")
    (root / file_tables.WRITTEN).write_text(json.dumps({f"data/results/{n}.csv": [1, 1] for n in ("hit_rate", "all")}), encoding="utf-8")
    assert [(s.name, s.columns) for s in file_tables.sheets(root)] == [("all.csv", ["dose", "width"])]
    # a clean run removes the record, and what it prints stands
    clean = ExecutionResult(0, "RESULT_JSON: " + json.dumps(_rates()), "", 1.0, False)
    await eng._results_match_run({"iteration": 0}, clean, None, True)
    assert result_checks.recorded_instead(root) == [] and eng._with_recorded_values(_rates(), {}) == _rates()
