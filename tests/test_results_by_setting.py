"""The slice of a long table of every setting (core/results_by_setting.py ``_slice``): a study run as sub-studies is cut
part by part, and a fully crossed grid keeps its old picks. No model is called."""

from __future__ import annotations

from core import results_by_setting as rbs

X = list(range(1, 35))
Y = [1, 2, 3, 4]


def _cell(x: int, y: int) -> dict:
    summary = {"n": 3, "mean": x * 10.0 + y, "sd": 0.5, "binary": False, "successes": None, "index": False,
               "constant": False, "digest": f"d{x}-{y}"}
    return {"cell": {"x": x, "y": y}, "key": f"x={x},y={y}", "level": None, "metrics": {"out": summary}}


def _two_part_built(sub_studies: bool = True) -> rbs.Built:
    # part A varies x and holds y = 2; part B varies y and holds x = 17
    cells = [_cell(x, 2) for x in X] + [_cell(17, y) for y in Y if y != 2]
    protocol: dict = {"grid": {"x": X, "y": Y}}
    if sub_studies:
        protocol["sub_studies"] = [{"name": "sweep of x", "vary": ["x"], "hold": {"y": 2}},
                                   {"name": "sweep of y", "vary": ["y"], "hold": {"x": 17}}]
    return rbs.build(cells, protocol, {})


def _rows(table: rbs.Table) -> list[tuple[str, str]]:
    return [(r[table.columns.index("x")], r[table.columns.index("y")]) for r in table.rows]


def test_a_part_of_the_study_is_not_cut_away_and_every_row_shows_its_held_setting() -> None:
    built = _two_part_built()
    assert len(built.tables[0].rows) == 37
    cut = rbs._slice(built)[0]
    rows = _rows(cut)
    # part A at the first, middle and last x with the y it holds, part B at the first, middle and last y with its x
    assert sorted(rows) == sorted([("1", "2"), ("18", "2"), ("34", "2"), ("17", "1"), ("17", "3"), ("17", "4")])


def test_two_parts_that_hold_a_setting_at_two_values_are_told_apart() -> None:
    """Both parts vary x at another y: with y written as a dash, their rows read as one setting with two results."""
    cells = [_cell(x, y) for y in (2, 4) for x in (1, 2, 3)]
    protocol = {"grid": {"x": [1, 2, 3], "y": [2, 4]},
                "sub_studies": [{"name": "small", "vary": ["x"], "hold": {"y": 2}}, {"name": "large", "vary": ["x"], "hold": {"y": 4}}]}
    cut = rbs._slice(rbs.build(cells, protocol, {}))[0]
    assert sorted(_rows(cut)) == sorted((str(x), str(y)) for y in (2, 4) for x in (1, 2, 3))


def test_a_slice_over_the_cap_keeps_the_first_and_last_value_of_each_part() -> None:
    cut = rbs._slice(_two_part_built(), cap=4)[0]
    assert sorted(_rows(cut)) == sorted([("1", "2"), ("34", "2"), ("17", "1"), ("17", "4")])
    assert "first and last value" in cut.caption


def test_a_fully_crossed_grid_keeps_its_old_picks() -> None:
    cells = [_cell(x, y) for x in X for y in Y]
    plan = {"grid": {"x": X, "y": Y}}
    cut = rbs._slice(rbs.build(cells, plan, {}))[0]
    assert sorted(_rows(cut)) == sorted((str(x), str(y)) for x in (1, 18, 34) for y in (1, 3, 4))
    assert cut.caption.endswith("Only the first, middle and last value of each setting are shown here.")
    # sub_studies left empty in the plan: the same table
    again = rbs._slice(rbs.build(cells, {**plan, "sub_studies": []}, {}))[0]
    assert again.rows == cut.rows and again.caption == cut.caption


def test_a_declared_largest_gets_fis_value_per_group_not_a_mean_of_two_designs(tmp_path) -> None:
    import json

    # Two runs per setting at different designs (their returned design records differ): the mean of the two runs is the
    # value of neither design, and the table printed it as the result.
    cells = [{"cell": {"temperature": t}, "key": f"temperature={t}", "planned": 2, "ok": 2, "failed": 0,
              "metrics": {"peak_yield": {"values": [a, b], "trials": [0, 1]},
                          "peak_yield_error": {"values": [0.01, 0.01], "trials": [0, 1]},
                          "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]}}}
             for t, a, b in ((300, 1.0, 2.0), (350, 4.0, 3.0))]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    protocol = {"grid": {"temperature": [300, 350]},
                "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}]}
    rows, built = rbs.from_quest(tmp_path, protocol)
    assert built is not None
    (table,) = [t for t in built.tables if t.value == "peak_yield"]
    assert table.columns == ["temperature", "runs", "peak_yield", "how found"]
    first = dict(zip(table.columns, table.rows[0]))
    assert first["temperature"] == "300" and first["peak_yield"].startswith("at least 1.9") and "(point 2)" in first["peak_yield"]
    assert "never a mean over runs" in table.caption
    assert not [t for t in built.tables if t.value in ("peak_yield_error", "peak_yield_design_steps")]
    assert [r["mean"] for r in built.rows if r["value"] == "peak_yield"] == [2.0, 4.0]
    assert {r["metric"] for r in rows} == {"peak_yield"}


def test_a_reference_the_plan_gives_a_declared_largest_is_said_not_dropped_silently(tmp_path) -> None:
    import json

    cells = [{"cell": {"temperature": t}, "key": f"temperature={t}", "planned": 2, "ok": 2, "failed": 0,
              "metrics": {"peak_yield": {"values": [a, b], "trials": [0, 1]},
                          "peak_yield_error": {"values": [0.01, 0.01], "trials": [0, 1]}}}
             for t, a, b in ((300, 1.0, 2.0), (350, 4.0, 3.0))]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    protocol = {"grid": {"temperature": [300, 350]},
                "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u",
                             "reference": {"formula": "2.5", "kind": "value"}}]}
    _rows, built = rbs.from_quest(tmp_path, protocol)
    (table,) = [t for t in built.tables if t.value == "peak_yield"]
    assert "reference" in table.caption and "`2.5`" in table.caption and "not compared" in table.caption
    assert "not compared" in table.paper_caption


def test_the_results_table_names_the_higher_designs_found_beside_a_split_pick(tmp_path) -> None:
    import json

    protocol = {"grid": {"temperature": [300, 350]},
                "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u",
                             "select_by": "pick_value"}]}
    for second, higher in ((5.60, True), (5.01, False)):
        root = tmp_path / str(second)
        cells = [{"cell": {"temperature": 300}, "key": "temperature=300", "planned": 2, "ok": 2, "failed": 0,
                  "metrics": {"peak_yield": {"values": [5.00, second], "trials": [0, 1]},
                              "peak_yield_error": {"values": [0.05, 0.01], "trials": [0, 1]},
                              "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]},
                              "pick_value": {"values": [6.0, 5.5], "trials": [0, 1]}}}]
        (root / "raw").mkdir(parents=True)
        (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
        _rows, built = rbs.from_quest(root, protocol)
        (table,) = [t for t in built.tables if t.value == "peak_yield"]
        how = dict(zip(table.columns, table.rows[0]))["how found"]
        assert ("higher, among the designs found: 5.6 at temperature=300, run 1" in how) is higher, how


def test_a_zero_one_largest_is_a_count_in_the_results_table_with_no_interval(tmp_path) -> None:
    import json

    # a sorting study: `over_limit` is 1 when a run went over its time limit, with a tiny invented error; one run gave 1
    cells = [{"cell": {"size": s}, "key": f"size={s}", "planned": 2, "ok": 2, "failed": 0,
              "metrics": {"over_limit": {"values": vals, "trials": [0, 1]},
                          "over_limit_error": {"values": [2e-17, 1e-17], "trials": [0, 1]},
                          "pick_score": {"values": [0.9, 0.1], "trials": [0, 1]}}}
             for s, vals in ((100, [0.0, 1.0]), (200, [0.0, 0.0]))]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    protocol = {"grid": {"size": [100, 200]},
                "metrics": [{"id": "over_limit", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u",
                             "select_by": "pick_score",
                             "range": {"min": 0, "max": 1, "physical": True, "unit": "yes/no"}}]}
    _rows, built = rbs.from_quest(tmp_path, protocol)
    (table,) = [t for t in built.tables if t.value == "over_limit"]
    first = dict(zip(table.columns, table.rows[0]))
    assert first["over_limit"] == "0", first
    assert first["how found"] == ("the candidate picked on `pick_score`: 0 in its one run; 1 in 1 of the group's 2 runs, "
                                  "0 in the other 1 (2 candidates)"), first
    flat = [r for r in built.rows if r["value"] == "over_limit"]
    assert [(r["mean"], r["ci_lower"], r["ci_upper"]) for r in flat] == [(0.0, None, None), (0.0, None, None)]
    for caption in (table.caption, table.paper_caption):
        assert "at least" not in caption and "interval" not in caption and "recorded error" not in caption, caption


def test_a_bound_row_of_a_declared_largest_prints_its_bound_on_its_safe_side(tmp_path) -> None:
    import json

    # Two runs of a mug glaze at different designs: the bound over the two (0.61565...) would print 0.6157 at the nearest
    # four figures, above the bound; the point is printed as it is
    out = []
    for kind, values in (("largest", (0.6234966, 0.58)), ("smallest", (0.6078033, 0.65))):
        root = tmp_path / kind
        cells = [{"cell": {"kiln": 1}, "key": "kiln=1", "planned": 2, "ok": 2, "failed": 0,
                  "metrics": {"glaze_yield": {"values": list(values), "trials": [0, 1]},
                              "glaze_yield_error": {"values": [0.004, 0.004], "trials": [0, 1]},
                              "glaze_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]}}}]
        (root / "raw").mkdir(parents=True)
        (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
        protocol = {"grid": {"kiln": [1]},
                    "metrics": [{"id": "glaze_yield", "kind": kind, "over": ["run"], "estimand": "e", "unit": "u"}]}
        _rows, built = rbs.from_quest(root, protocol)
        (table,) = [t for t in built.tables if t.value == "glaze_yield"]
        out.append(dict(zip(table.columns, table.rows[0]))["glaze_yield"])
    assert out == ["at least 0.6156 (point 0.6235)", "at most 0.6157 (point 0.6078)"], out
