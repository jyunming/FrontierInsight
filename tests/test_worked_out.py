"""What the study's own analysis worked out for each setting from its runs together (core/worked_out.py) reaches FI's tables
of every setting, the values the writer can name and the table of the results asked for. No model is called."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

from core import asked_results, paper_values as pv, quality_report, results_by_setting as rbs, worked_out

PLAN = {"metrics": [{"id": i, "kind": "mean", "label": label, "estimand": label, "unit": "one run"} for i, label in (
            ("height", "Plant height"), ("n_shapes", "Number of shapes"), ("odd_share", "Share of odd runs"))],
        "grid": {"water": [1, 2, 3], "soil": ["clay", "sand"]}}


def _key(water: int, soil: str) -> str:
    return f"water={water},soil={soil}"


def _quest(tmp_path, trials: int = 3):
    cells = [{"cell": {"water": w, "soil": s}, "key": _key(w, s), "planned": trials, "ok": trials, "failed": 0,
              "metrics": {"height": {"values": [w + 0.1 * i + (s == "sand") for i in range(trials)], "trials": list(range(trials))}}}
             for w in (1, 2, 3) for s in ("clay", "sand")]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return tmp_path


def _result() -> dict:
    """The run's result as an analysis the model wrote prints it: maps keyed by the settings, and one number for the study."""
    return {"n_shapes": 1, "odd_share": 0.31,
            "by_setting": {_key(w, s): {"n_shapes": w if s == "sand" else 1, "odd_share": (w - 1) / 2, "note": "ok"}
                           for w in (1, 2, 3) for s in ("clay", "sand")}}


def test_what_is_kept_is_a_declared_result_no_trial_returns_at_a_setting_that_ran(tmp_path):
    root = _quest(tmp_path)
    result = _result()
    result["by_setting"]["water=9,soil=clay"] = {"n_shapes": 7}                 # no such setting ran
    result["by_setting"][_key(1, "clay")].update(height=99.0, other=4.0)       # a trial returns one, the plan names no other
    result["by_setting"][_key(2, "clay")]["odd_share"] = float("nan")
    result["again"] = {_key(3, "clay"): {"n_shapes": 5}}                       # two numbers for one setting: neither
    kept = worked_out.keep(root, result, PLAN)
    assert set(kept) == {"n_shapes", "odd_share"}
    assert set(kept["n_shapes"]) == {_key(w, s) for w in (1, 2, 3) for s in ("clay", "sand")} - {_key(3, "clay")}
    assert _key(2, "clay") not in kept["odd_share"]
    assert worked_out.by_setting(root)["n_shapes"]["by_setting"] == kept["n_shapes"]


def test_a_count_every_trial_names_without_a_value_is_kept_and_reaches_the_paper(tmp_path):
    """A trial that names a count of all the runs, and says it has none of its own, does not take the analysis's away."""
    root = _quest(tmp_path)
    path = root / "raw" / "trials.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    for c in record["cells"]:
        c["metrics"]["n_shapes"] = {"values": [float("nan")] * 3, "trials": [0, 1, 2]}
    record["cells"][0]["metrics"]["odd_share"] = {"values": [None, 0.5, None], "trials": [0, 1, 2]}  # one trial did give it
    path.write_text(json.dumps(record), encoding="utf-8")
    kept = worked_out.keep(root, _result(), PLAN)
    assert set(kept) == {"n_shapes"} and len(kept["n_shapes"]) == 6
    rec = pv.load(root, PLAN)
    assert rec.worked_out() == {"n_shapes"}
    assert pv.resolve("n_shapes @ water=3, soil=sand", rec).text == "3"
    assert "n_shapes" in {t.value for t in rbs.from_quest(root, PLAN)[1].tables}


def test_a_key_that_leaves_settings_out_is_placed_only_where_one_setting_fits(tmp_path):
    root = _quest(tmp_path)
    path = root / "raw" / "trials.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["cells"] = [c for c in record["cells"] if c["key"] != _key(3, "clay")]
    path.write_text(json.dumps(record), encoding="utf-8")

    def kept(result, **plan):
        return worked_out.keep(root, result, {**PLAN, **plan}).get("n_shapes")

    small = {"grid": {"water": [3], "soil": ["sand"]}}                                          # a plan of that one setting
    assert kept({"r": {"water=3": {"n_shapes": 4}}}, **small) == {_key(3, "sand"): 4.0}
    assert kept({"r": {"water=3": {"n_shapes": 4}}}) is None                                    # the plan's other one did not run
    assert kept({"r": {"soil=sand, water=3.0": {"n_shapes": 4}}}) == {_key(3, "sand"): 4.0}
    assert kept({"r": {"water=1": {"n_shapes": 4}}}) is None                                   # two settings have it
    assert kept({"r": {"soil=sand": {"water=1": {"n_shapes": 4}}}}) == {_key(1, "sand"): 4.0}  # the key above says which
    assert kept({"r": {"sand": {"water=1": {"n_shapes": 4}}}}) is None                         # a word alone selects nothing
    assert kept({"r": {"clay": {"water=3": {"n_shapes": 4}}}}, **small) is None                # and contradicts another soil's
    assert kept({"seed": {"0": {"water=3": {"n_shapes": 4}}}}, **small) == {_key(3, "sand"): 4.0}  # an index says nothing
    assert kept({"r": {"soil=clay": {"soil=sand,water=1": {"n_shapes": 4}}}}) is None
    assert kept({"r": {"a_vs_b,water=3": {"n_shapes": 4}, "water=3,light=2": {"n_shapes": 5}}}) is None
    assert kept({"r": {"water=1_0": {"n_shapes": 4}}}) is None
    # two settings have the values, and the plan says which part of the study varies just these
    parts = [{"name": "one", "vary": ["water"], "hold": {"soil": "clay"}}]
    assert kept({"r": {"water=1": {"n_shapes": 4}}}, sub_studies=parts) == {_key(1, "clay"): 4.0}
    assert kept({"r": {"water=3": {"n_shapes": 4}}}, sub_studies=parts) is None                # that part's setting did not run
    assert kept({"r": {"water=1": {"n_shapes": 4}}}, sub_studies=parts + [{"vary": ["water"], "hold": {"soil": "sand"}}]) is None


def test_a_result_is_not_taken_where_the_plan_says_it_has_none_and_the_report_does_not_call_a_given_one_missing(tmp_path):
    root = _quest(tmp_path)
    path = root / "raw" / "trials.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    for c in record["cells"]:
        c["metrics"]["n_shapes"] = {"values": [None] * 3, "trials": [0, 1, 2]}
    path.write_text(json.dumps(record), encoding="utf-8")
    plan = {**PLAN, "metrics": [{**m, **({"undefined_when": {"soil": "clay"}} if m["id"] == "n_shapes" else {})} for m in PLAN["metrics"]]}
    assert set(worked_out.keep(root, _result(), plan)["n_shapes"]) == {_key(w, "sand") for w in (1, 2, 3)}
    checks = {"undefined": [{"key": _key(1, s), "metric": "n_shapes", "trials": 3, "ran": 3, "all": True} for s in ("clay", "sand")]}
    said = [x for x in quality_report._trial_checks_summary(SimpleNamespace(root=root, trial_checks=checks))["lines"] if "n_shapes" in x]
    assert len(said) == 1 and "soil=clay" in said[0]


def test_a_later_result_without_any_takes_the_record_away_and_fis_own_record_comes_first(tmp_path):
    root = _quest(tmp_path)
    worked_out.keep(root, _result(), PLAN)
    assert worked_out.keep(root, {"n_shapes": 1}, PLAN) == {} and worked_out.by_setting(root) == {}
    (root / "data" / "results").mkdir(parents=True)
    (root / worked_out.DERIVED).write_text(json.dumps({"derived": {"n_shapes": {"status": "ok", "by_setting": {_key(1, "clay"): 4}}}}),
                                           encoding="utf-8")
    assert worked_out.keep(root, _result(), PLAN) == {}
    assert worked_out.by_setting(root) == {"n_shapes": {"by_setting": {_key(1, "clay"): 4.0}, "inputs": []}}


def test_the_table_of_every_setting_has_them_with_no_count_of_runs_and_no_interval(tmp_path):
    root = _quest(tmp_path)
    before = rbs.from_quest(root, PLAN)[1]
    assert [t.value for t in before.tables] == ["height"]
    worked_out.keep(root, _result(), PLAN)
    rows, built = rbs.from_quest(root, PLAN)
    tables = {t.value: t for t in built.tables}
    assert set(tables) == {"height", "n_shapes", "odd_share"}
    shapes = tables["n_shapes"]
    assert shapes.columns == ["water", "soil", "n", "n_shapes"]
    assert ["3", "sand", "–", "3"] in shapes.rows
    assert "It is 1 at 4 settings, 2 at 1 setting and 3 at 1 setting." in shapes.caption
    assert "±" not in shapes.caption + "".join(map("".join, shapes.rows)) + "".join(map("".join, tables["odd_share"].rows))
    assert not any("no table of their own" in n for n in built.notes)
    assert {r["metric"] for r in rows} == {"height"}  # the table of what every trial gave holds only what trials gave
    note = rbs.writer_note(rows, built)
    assert "worked out by the study's analysis" in note and "| 3 | sand | – | 3 |" in note
    line = next(x for x in rbs.csv_text(built).splitlines() if x.startswith("n_shapes") and "sand" in x and ",3," in x)
    assert ",1,3" not in line  # no count of runs is written for it


def test_many_values_are_said_by_their_smallest_median_and_largest():
    assert rbs._tally([0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]) == (
        "It runs from 0 at 2 settings to 1 at 1 setting; its median over the settings is 0.25.")


def test_cells_pooled_into_one_setting_keep_a_worked_out_value_only_when_they_agree():
    def cell(x: int, seed_block: int, shapes: float) -> dict:
        base = {"sd": 0.0, "binary": False, "successes": None, "index": False, "constant": True}
        return {"cell": {"x": x, "block": seed_block}, "key": f"x={x},block={seed_block}", "level": None, "metrics": {
            "n_shapes": {**base, "n": 1, "mean": shapes, "digest": f"{shapes}", "derived": True}}}
    found = rbs.distinct([cell(1, 1, 2.0), cell(1, 2, 2.0), cell(2, 1, 1.0), cell(2, 2, 3.0)], None, ["block"])
    assert [s.metrics.get("n_shapes", {}).get("mean") for s in found.settings] == [2.0, None]
    assert any("`n_shapes`" in n for n in found.notes) and not any("exactly the same trials" in n for n in found.notes)


def test_the_writer_can_place_the_value_at_a_setting_and_never_a_count_of_runs(tmp_path):
    root = _quest(tmp_path)
    assert "n_shapes" not in pv.load(root, PLAN).metrics()
    worked_out.keep(root, _result(), PLAN)
    rec = pv.load(root, PLAN)
    assert pv.resolve("odd_share @ water=3, soil=clay", rec).text == "1.000"
    assert pv.resolve("odd_share:n @ water=3, soil=clay", rec).hit is not None
    assert "one value each" in pv.resolve("odd_share @ water=all, soil=clay", rec).text
    assert "{{v:odd_share @ water=2, soil=sand}} -> 0.5000" in pv.sheet(rec)


def test_a_result_asked_at_no_setting_is_answered_by_its_range_not_by_a_mean_or_one_setting(tmp_path):
    root = _quest(tmp_path)
    worked_out.keep(root, _result(), PLAN)
    rec = pv.load(root, PLAN)
    table = pv.fill(asked_results.table(rec, [{"metric": "n_shapes", "name": "shapes"}], PLAN), rec)[0]
    assert ">1 to 3<" in table
    assert [v.text for v in rec.answer_keys("n_shapes", {"soil": "clay"})] == ["1"]  # one value there: that value
    assert [v.text for v in rec.answer_keys("odd_share", {"soil": "clay"})] == ["0 to 1.000"]


def test_a_quantity_left_out_of_the_results_does_not_come_back_by_this_record(tmp_path):
    root = _quest(tmp_path)
    plan = {**PLAN, "derived": [{"id": "gap"}]}
    result = _result()
    for i, entry in enumerate(result["by_setting"].values()):
        entry["gap"] = 1.5 + i
    worked_out.keep(root, result, plan)
    assert "gap" in {t.value for t in rbs.from_quest(root, plan)[1].tables}
    (root / "needs").mkdir()
    (root / "needs" / "RESULT_CHECK.json").write_text(json.dumps({"removed_quantities": ["gap", "n_shapes"], "note": "left out"}), encoding="utf-8")
    built = rbs.from_quest(root, plan)[1]
    assert {t.value for t in built.tables} == {"height", "odd_share"} and not any("gap" in n for n in built.notes)
    assert {"gap", "n_shapes"}.isdisjoint(pv.load(root, plan).metrics())


def test_a_cut_table_keeps_its_own_settings_when_one_has_no_value(tmp_path):
    waters = [1, 2, 3, 4, 5]
    base = {"n": 1, "sd": 0.0, "binary": False, "successes": None, "index": False, "constant": True, "derived": True}
    cells = [{"cell": {"water": w, "soil": s}, "key": _key(w, s), "level": None,
              "metrics": {} if (w, s) == (1, "clay") else {"odd_share": {**base, "mean": w / 10, "digest": f"{w}{s}"}}, "not_run": (w, s) == (1, "clay")}
             for w in waters for s in ("clay", "sand")]
    del cells[0]["not_run"]
    cells[0]["metrics"] = {"height": {**base, "derived": False, "mean": 1.0, "digest": "h"}}
    built = rbs.build(cells, {**PLAN, "grid": {"water": waters, "soil": ["clay", "sand"]}}, {})
    cut = next(t for t in rbs._slice(built) if t.value == "odd_share")
    assert [(r[0], r[1]) for r in cut.rows] == [("1", "sand"), ("3", "clay"), ("3", "sand"), ("5", "clay"), ("5", "sand")]


def test_where_trials_returned_some_values_those_keep_their_runs_and_interval():
    base = {"binary": False, "successes": None, "index": False, "constant": False}
    cells = [{"cell": {"water": 1, "soil": "clay"}, "key": "a", "level": None, "metrics": {"odd_share": {**base, "n": 4, "mean": 0.2, "sd": 0.1, "digest": "a"}}},
             {"cell": {"water": 2, "soil": "clay"}, "key": "b", "level": None, "metrics": {"odd_share": {**base, "n": 1, "mean": 0.5, "sd": 0.0, "digest": "b", "derived": True}}}]
    table = next(t for t in rbs.build(cells, PLAN, {}).tables if t.value == "odd_share")
    assert [r[2] for r in table.rows] == ["4", "–"] and "±" in table.rows[0][3] and "SD" in table.columns
    assert not table.worked_out and "Where n is a dash" in table.caption


def test_the_literature_check_reads_the_range_the_table_prints(tmp_path):
    from core import cross_check_items as cc

    root = _quest(tmp_path)
    worked_out.keep(root, _result(), PLAN)
    said, why = cc._value_sentence(pv.load(root, PLAN), {}, "n_shapes", "Number of shapes")
    assert why == "" and said.startswith("Number of shapes: 1 to 3 over the study's settings.") and "mean" not in said


def test_a_value_after_a_formula_is_set_off_so_the_formula_stays_one(tmp_path):
    rec = pv.load(_quest(tmp_path), PLAN)
    out = pv.fill_values("the plant is $h=${{v:height @ water=2, soil=clay}} high and ({{v:height @ water=1, soil=clay}})", rec)[0]
    assert "$h=$ <!-- fi:v" in out and "(<!-- fi:v" in out
    assert "$h=$ 2.1" in pv.without_marks(out)


def test_the_write_step_keeps_the_record_of_a_study_that_has_none(tmp_path, caplog):
    """The engine's own call: a name it did not import was caught as any other fault, so no study ever got the record."""
    from core.engine_write import WriteStageMixin

    root = _quest(tmp_path)
    engine = SimpleNamespace(quest_root=root, _log=logging.getLogger("fi.test"), _protocol_block=lambda _state: PLAN)
    WriteStageMixin._keep_worked_out(engine, _result(), {})
    assert "n_shapes" in worked_out.by_setting(root) and not caplog.records


def test_a_declared_smallest_the_analysis_worked_out_is_one_value_in_the_table_the_text_and_the_list(tmp_path):
    """The table of every setting was empty and the key of the text read "not recorded", while the analysis had the value."""
    root = _quest(tmp_path)
    plan = {**PLAN, "metrics": [({**m, "kind": "smallest", "over": ["design"]} if m["id"] == "n_shapes" else m) for m in PLAN["metrics"]]}
    worked_out.keep(root, _result(), plan)
    table = {t.value: t for t in rbs.from_quest(root, plan)[1].tables}["n_shapes"]
    assert len(table.rows) == 6 and "no n and no interval" in table.caption and "over `design`" not in table.caption
    row = next(r for r in table.rows if r[:2] == ["3", "sand"])
    assert row[-2:] == ["–", "3"]
    rec = pv.load(root, plan)
    assert pv.resolve("n_shapes @ water=3, soil=sand", rec).text == "3 (no interval: no error above 0 is recorded for it)"
    assert "n_shapes" in rec.fillable() and "No value FI can place" not in pv.sheet(rec)


def test_a_declared_smallest_returned_at_some_settings_and_worked_out_at_others_has_every_row(tmp_path):
    root = _quest(tmp_path)
    plan = {**PLAN, "metrics": [({**m, "kind": "smallest", "over": ["run"]} if m["id"] == "n_shapes" else m) for m in PLAN["metrics"]]}
    path = root / "raw" / "trials.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["cells"][0]["metrics"] |= {"n_shapes": {"values": [5.0, 6.0], "trials": [0, 1]},
                                      "n_shapes_error": {"values": [0.1, 0.1], "trials": [0, 1]}}
    path.write_text(json.dumps(record), encoding="utf-8")
    rest = {_key(w, s): w for w in (1, 2, 3) for s in ("clay", "sand")}  # FI's own analysis gave one at every setting
    (root / worked_out.DERIVED).parent.mkdir(parents=True, exist_ok=True)
    (root / worked_out.DERIVED).write_text(json.dumps({"derived": {"n_shapes": {"status": "ok", "by_setting": rest}}}), encoding="utf-8")
    rows, built = rbs.from_quest(root, plan)
    table = {t.value: t for t in built.tables}["n_shapes"]
    assert len(table.rows) == 6 and sorted({r[-3] for r in table.rows}) == ["2", "–"]
    assert "worked out from the runs of the setting together; no interval: no error above 0 is recorded for it" in {r[-1] for r in table.rows}
    # FI's table of what the trials returned holds no value the analysis worked out
    assert len([r for r in rows if r["metric"] == "n_shapes"]) == 1


def _with_methods(root):
    """The quest whose runs each compare two ways of watering: FI records each way under the run's own setting."""
    path = root / "raw" / "trials.json"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    inside = [{**c, "cell": {**c["cell"], "way": way}, "key": f"{c['key']},way={way}", "level": {"way": way}}
              for c in cells for way in ("drip", "spray")]
    path.write_text(json.dumps({"cells": [*cells, *inside]}), encoding="utf-8")
    return root


def test_a_result_given_for_each_value_compared_inside_a_run_is_taken_at_each(tmp_path):
    root = _with_methods(_quest(tmp_path))
    result = {"by_setting": {_key(w, "clay"): {"odd_share": {"drip": w / 10, "spray": w / 5}} for w in (1, 2)}}
    result["by_setting"][_key(3, "clay")] = {"odd_share": {"drip": 0.9, "hose": 0.1}}   # a name no run compared
    result["by_setting"][_key(1, "sand")] = {"odd_share": {"drip": None, "spray": 0.7}}  # no value for one of them
    kept = worked_out.keep(root, result, PLAN)["odd_share"]
    assert kept == {_key(1, "clay") + ",way=drip": 0.1, _key(1, "clay") + ",way=spray": 0.2, _key(2, "clay") + ",way=drip": 0.2,
                    _key(2, "clay") + ",way=spray": 0.4, _key(1, "sand") + ",way=spray": 0.7}
    rec = pv.load(root, PLAN)
    assert pv.resolve("odd_share @ water=2, soil=clay, way=spray", rec).text == "0.4000"
    assert "height" not in worked_out.keep(root, {"by_setting": {_key(1, "clay"): {"height": {"drip": 5.0, "spray": 6.0}}}}, PLAN)

def test_a_result_given_for_each_combination_compared_inside_a_run_is_taken_at_each(tmp_path):
    root = _quest(tmp_path)
    path = root / "raw" / "trials.json"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    both = [{"way": way, "dose": dose} for way in ("drip", "spray") for dose in (1, 2)]
    path.write_text(json.dumps({"cells": [*cells, *({**c, "cell": {**c["cell"], **level}, "level": level,
                                                     "key": f"{c['key']},way={level['way']},dose={level['dose']}"}
                                                    for c in cells for level in both)]}), encoding="utf-8")
    result = {"by_setting": {
        _key(1, "clay"): {"odd_share": {"way=drip,dose=1": 0.1, "dose=2.0, way=drip": 0.2}},     # in any order, a number said any way
        _key(2, "clay"): {"odd_share": {"way=drip,dose=3": 0.3}},                                 # a combination no run compared
        _key(3, "clay"): {"odd_share": {"drip": 0.4}}}}                                           # one value of two names none
    assert worked_out.keep(root, result, PLAN)["odd_share"] == {_key(1, "clay") + ",way=drip,dose=1": 0.1,
                                                                _key(1, "clay") + ",way=drip,dose=2": 0.2}
    for given in ({"way=drip,dose=1": 0.1, "dose=1,way=drip": 0.9}, {"dose=99,dose=1,way=drip": 0.1}):    # two values for one; a setting named twice
        assert not worked_out.keep(root, {"by_setting": {_key(1, "clay"): {"odd_share": given}}}, PLAN)
    # with one setting compared, its name may stand with the value too
    (other := tmp_path / "one").mkdir()
    root = _with_methods(_quest(other))
    result = {"by_setting": {_key(1, "clay"): {"odd_share": {"way=drip": 0.5, "spray": 0.6}}}}
    assert worked_out.keep(root, result, PLAN)["odd_share"] == {_key(1, "clay") + ",way=drip": 0.5, _key(1, "clay") + ",way=spray": 0.6}
