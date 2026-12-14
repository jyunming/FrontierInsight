"""FI's own value of a declared largest / smallest (core/extremes.py), on made-up records of a neutral study: the peak
yield of a process over its recipes, at a few temperatures."""

import json
import math
from statistics import NormalDist

import pytest

from core import extremes

Z975 = NormalDist().inv_cdf(0.975)


def _metric(values, trials=None):
    return {"values": list(values), "trials": list(trials if trials is not None else range(len(values)))}


def _cell(cell, metrics, key=None, level=None):
    out = {"cell": dict(cell), "key": key or ",".join(f"{k}={v}" for k, v in cell.items()), "metrics": metrics}
    if level:
        out["level"] = dict(level)
    return out


def _protocol(over=("run",), kind="largest", select_by=None, exact=None, grid=None, in_each_run=None, ident="peak_yield"):
    m = {"id": ident, "kind": kind, "over": list(over), "estimand": "e", "unit": "u"}
    if select_by:
        m["select_by"] = select_by
    if exact is not None:
        m["exact"] = exact
    out = {"metrics": [m], "grid": grid if grid is not None else {"temperature": [300, 350]}}
    if in_each_run:
        out["in_each_run"] = in_each_run
    return out


def _one_group(protocol, cells, ident="peak_yield"):
    got = extremes.compute({"cells": cells}, protocol)[ident]
    assert len(got["groups"]) == 1
    return next(iter(got["groups"].values()))


def test_noisy_high_candidate_does_not_win_over_a_tight_one():
    # P1: a noisy high value and a tight lower one, no select_by: "at least" comes from the tight one
    cells = [_cell({"temperature": 300}, {"peak_yield": _metric([2.40, 2.10]), "peak_yield_error": _metric([0.30, 0.001])})]
    e = _one_group(_protocol(), cells)
    z = NormalDist().inv_cdf(1 - 0.05 / 2)
    assert e["how"] == "at_least" and e["m"] == 2
    assert e["bound"] == pytest.approx(2.10 - z * 0.001)
    assert e["value"] == pytest.approx(2.10) and e["winner"]["runs"] == [1]
    assert e["same_data"] is True
    assert [c["runs"] for c in e["not_separated"]] == [[0]]  # the noisy one may still be higher
    assert "at least 2.098" in extremes.says(e)


def test_split_winner_keeps_its_value_and_names_a_separated_higher_candidate():
    # P2: picked on the selection sample; another candidate's confirmed value is clearly higher
    metrics = {"peak_yield": _metric([5.00, 5.60]), "peak_yield_error": _metric([0.05, 0.01]),
               "pick_value": _metric([6.0, 5.5])}
    e = _one_group(_protocol(select_by="pick_value"), [_cell({"temperature": 300}, metrics)])
    assert e["how"] == "split" and e["value"] == pytest.approx(5.00)
    assert (e["low"], e["high"]) == (pytest.approx(5.00 - Z975 * 0.05), pytest.approx(5.00 + Z975 * 0.05))
    assert [c["value"] for c in e["beyond"]] == [pytest.approx(5.60)]
    assert "higher, among the designs found" in extremes.says(e)
    assert "not judged" not in extremes.says(e)


def test_a_split_pick_says_the_candidates_left_out_for_no_recorded_error():
    # the candidate with no recorded error may hold the best selection value: the pick is among the others, and said so
    metrics = {"peak_yield": _metric([5.00, 5.60, 5.40]), "peak_yield_error": _metric([0.05, 0.01, 0.0]),
               "pick_value": _metric([6.0, 5.5, 9.0])}
    e = _one_group(_protocol(select_by="pick_value"), [_cell({"temperature": 300}, metrics)])
    assert e["how"] == "split" and e["value"] == pytest.approx(5.00)
    assert "1 of 3 candidates had no recorded error and were not judged" in extremes.says(e)


def test_split_names_none_when_no_candidate_is_separated():
    # N2: the other candidate is level with the winner
    metrics = {"peak_yield": _metric([5.00, 5.01]), "peak_yield_error": _metric([0.05, 0.01]),
               "pick_value": _metric([6.0, 5.5])}
    e = _one_group(_protocol(select_by="pick_value"), [_cell({"temperature": 300}, metrics)])
    assert e["how"] == "split" and e["beyond"] == []


def test_runs_without_an_error_are_never_picked():
    # P3: two identical runs, no error and no exact: no value at all, with the reason
    e = _one_group(_protocol(), [_cell({"temperature": 300}, {"peak_yield": _metric([7.5, 7.5])})])
    assert e["value"] is None and e["how"] is None and "no candidate has a recorded error" in e["why"]
    assert len(e["unrecorded"]) == 2
    assert "has no value" in extremes.says(e, "peak_yield")


@pytest.mark.parametrize("records,candidates", [((1.0, 2.0), 2), ((1.0, 1.0), 1)])
def test_runs_pool_only_when_their_design_records_agree(records, candidates):
    # P4: two runs with different design records are two candidates; the same record pools them as one design
    metrics = {"peak_yield": _metric([3.0, 2.9]), "peak_yield_error": _metric([0.01, 0.01]),
               "peak_yield_design_steps": _metric(records)}
    e = _one_group(_protocol(), [_cell({"temperature": 300}, metrics)])
    assert len(e["candidates"]) == candidates == e["m"]
    if candidates == 1:
        assert e["value"] == pytest.approx(2.95)
        assert e["candidates"][0]["se"] == pytest.approx(math.sqrt(2 * 0.01 ** 2) / 2)
        assert e["winner"]["design"] == {"peak_yield_design_steps": 1.0}


def test_a_returned_error_of_zero_counts_only_when_the_metric_is_exact():
    # P5: an error of 0 returned for a metric not declared exact is "not recorded"; taking it would report the highest
    metrics = {"peak_yield": _metric([3.0, 3.3, 2.9]), "peak_yield_error": _metric([0.0, 0.0, 0.05])}
    cells = [_cell({"temperature": 300}, metrics)]
    e = _one_group(_protocol(), cells)
    assert e["m"] == 1 and e["bound"] == pytest.approx(2.9 - NormalDist().inv_cdf(0.95) * 0.05)
    assert len(e["unrecorded"]) == 2
    # the two left out are said, so "one candidate" never reads as the study's only one
    assert "one candidate judged, no selection" in extremes.says(e)
    assert extremes.unrecorded_words(e) == "2 of 3 candidates had no recorded error and were not judged"
    assert extremes.unrecorded_words(e) in extremes.says(e)
    exact = _one_group(_protocol(exact=True), cells)
    assert extremes.unrecorded_words(exact) == "" and "not judged" not in extremes.says(exact)
    assert exact["bound"] == pytest.approx(3.3) and exact["m"] == 3


def test_a_smallest_mirrors_the_largest():
    metrics = {"lowest_cost": _metric([4.0, 3.0]), "lowest_cost_error": _metric([0.1, 0.1])}
    got = extremes.compute({"cells": [_cell({"temperature": 300}, metrics)]},
                           _protocol(kind="smallest", ident="lowest_cost"))["lowest_cost"]
    e = next(iter(got["groups"].values()))
    z = NormalDist().inv_cdf(1 - 0.05 / 2)
    assert e["how"] == "at_most" and e["bound"] == pytest.approx(3.0 + z * 0.1) and e["low"] is None
    assert e["high"] == pytest.approx(3.0 + z * 0.1)
    assert "at most" in extremes.says(e)


def _two_settings():
    return [_cell({"temperature": t}, {"peak_yield": _metric([v, v + 0.5]), "peak_yield_error": _metric([0.01, 0.01])})
            for t, v in ((300, 1.0), (350, 2.0))]


def test_groups_follow_the_settings_not_in_over_and_union_takes_them_together():
    got = extremes.compute({"cells": _two_settings()}, _protocol())["peak_yield"]
    assert got["by"] == ["temperature"] and len(got["groups"]) == 2
    per = {g["where"]["temperature"]: g for g in got["groups"].values()}
    assert per[300]["value"] == pytest.approx(1.5) and per[350]["value"] == pytest.approx(2.5)
    both = extremes.union(got)
    assert both["m"] == 4 and both["how"] == "at_least" and both["winner"]["at"] == {"temperature": 350}
    assert both["bound"] == pytest.approx(2.5 - extremes.z_simultaneous(4) * 0.01)
    assert extremes.matching(got, {"temperature": 300}) == ["temperature=300"]
    assert set(extremes.matching(got, {})) == set(got["groups"])


def test_a_setting_named_in_over_is_maximised_over():
    got = extremes.compute({"cells": _two_settings()}, _protocol(over=["run", "temperature"]))["peak_yield"]
    assert got["by"] == [] and len(got["groups"]) == 1
    assert next(iter(got["groups"].values()))["m"] == 4


def test_over_run_design_or_both_give_the_same_candidates_and_a_stray_name_is_noted():
    cells = _two_settings()
    picks = []
    for over in (["run"], ["design"], ["run", "design"]):
        got = extremes.compute({"cells": cells}, _protocol(over=over))["peak_yield"]
        assert got["notes"] == []
        picks.append({k: (g["value"], g["bound"], g["m"]) for k, g in got["groups"].items()})
    assert picks[0] == picks[1] == picks[2]
    stray = extremes.compute({"cells": cells}, _protocol(over=["run", "batch_size"]))["peak_yield"]
    assert stray["by"] == ["temperature"]
    assert stray["notes"] and "`batch_size`" in stray["notes"][0]


def test_a_grid_setting_named_design_is_that_setting():
    cells = [_cell({"temperature": 300, "design": d}, {"peak_yield": _metric([v]), "peak_yield_error": _metric([0.01])})
             for d, v in (("plain", 1.0), ("tuned", 1.4))]
    got = extremes.compute({"cells": cells}, _protocol(over=["design"], grid={"temperature": [300, 350],
                                                                            "design": ["plain", "tuned"]}))["peak_yield"]
    assert got["by"] == ["temperature"]
    e = next(iter(got["groups"].values()))
    assert e["m"] == 2 and e["winner"]["at"] == {"temperature": 300, "design": "tuned"}


def test_values_compared_inside_each_run_group_by_their_level_records():
    cells = [_cell({"temperature": 300}, {}, key="temperature=300")]
    for size, v in ((10, 1.0), (20, 1.3)):
        cells.append(_cell({"temperature": 300, "size": size},
                           {"peak_yield": _metric([v, v - 0.1]), "peak_yield_error": _metric([0.01, 0.01])},
                           key=f"temperature=300,size={size}", level={"size": size}))
    got = extremes.compute({"cells": cells}, _protocol(in_each_run={"size": [10, 20]}))["peak_yield"]
    assert got["by"] == ["temperature", "size"] and len(got["groups"]) == 2
    over_size = extremes.compute({"cells": cells}, _protocol(over=["run", "size"], in_each_run={"size": [10, 20]}))
    e = next(iter(over_size["peak_yield"]["groups"].values()))
    assert e["m"] == 4 and e["winner"]["at"]["size"] == 20


def test_select_by_missing_everywhere_falls_back_to_at_least_with_the_reason():
    metrics = {"peak_yield": _metric([5.0, 5.2]), "peak_yield_error": _metric([0.05, 0.05])}
    e = _one_group(_protocol(select_by="pick_value"), [_cell({"temperature": 300}, metrics)])
    assert e["how"] == "at_least" and "pick_value" in e["why_not_split"]


def test_reserved_names():
    protocol = _protocol(select_by="pick_value")
    assert extremes.is_reserved("peak_yield_error", protocol)
    assert extremes.is_reserved("peak_yield_design", protocol)
    assert extremes.is_reserved("peak_yield_design_steps", protocol)
    assert extremes.is_reserved("pick_value", protocol)
    assert not extremes.is_reserved("peak_yield", protocol)
    assert not extremes.is_reserved("other_error", protocol)
    assert extremes.declared({"metrics": [{"id": "m", "kind": "mean"}]}) == []


def test_write_and_read_the_file(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "trials.json").write_text(json.dumps({"cells": _two_settings()}), encoding="utf-8")
    written = extremes.write(raw / "trials.json", _protocol())
    assert written == raw / extremes.FILE_NAME
    data = json.loads(written.read_text(encoding="utf-8"))
    assert data["schema"] == extremes.SCHEMA and "peak_yield" in data["metrics"]
    monkeypatch.setenv(extremes.ENV, str(written))
    assert set(extremes.read()["peak_yield"]["groups"]) == {"temperature=300", "temperature=350"}
    # no extreme declared: nothing written
    assert extremes.write(raw / "trials.json", {"metrics": [{"id": "x", "kind": "mean"}]}, tmp_path / "other.json") is None
    assert not (tmp_path / "other.json").exists()
    # an unreadable record removes an older file, so the analysis never reads a stale one
    (raw / "trials.json").write_text("{not json", encoding="utf-8")
    assert extremes.write(raw / "trials.json", _protocol()) is None
    assert not written.exists()


class _Line:
    def __init__(self):
        self.gid = None

    def set_gid(self, gid):
        self.gid = gid

    def get_color(self):
        return "C0"


class _Axes:
    def __init__(self):
        self.calls = []

    def plot(self, xs, ys, **kw):
        self.calls.append(("plot", list(xs), list(ys), kw))
        return [_Line()]

    def errorbar(self, xs, ys, yerr=None, **kw):
        self.calls.append(("errorbar", list(xs), list(ys), kw))

        class _Made:
            lines = [_Line()]
        return _Made()


def test_draw_tags_each_line_as_fis(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "trials.json").write_text(json.dumps({"cells": _two_settings()}), encoding="utf-8")
    path = extremes.write(raw / "trials.json", _protocol())
    ax = _Axes()
    lines = extremes.draw(ax, "peak_yield", x="temperature", path=str(path))
    assert [line.gid for line in lines] == ["fi_extreme:peak_yield"]
    kind, xs, ys, kw = ax.calls[0]
    assert kind == "plot" and xs == [300, 350] and kw["marker"] == "^"
    assert ys[0] == pytest.approx(1.5 - extremes.z_simultaneous(2) * 0.01)
    with pytest.raises(KeyError):
        extremes.draw(ax, "not_declared", x="temperature", path=str(path))


def _split_cells(second=5.60, kind_sign=1.0):
    # P2 (second 5.60: confirmed above the pick's interval) or N2 (second 5.01: level with it); the pick is run 0
    metrics = {"peak_yield": _metric([kind_sign * 5.00, kind_sign * second]), "peak_yield_error": _metric([0.05, 0.01]),
               "pick_value": _metric([kind_sign * 6.0, kind_sign * 5.5])}
    return [_cell({"temperature": 300}, metrics)]


def test_the_higher_designs_found_are_one_phrase_with_their_value_and_where():
    e = _one_group(_protocol(select_by="pick_value"), _split_cells())
    assert extremes.higher_words(e) == "higher, among the designs found: 5.6 at temperature=300, run 1"
    assert extremes.higher_words(e, number=lambda x: f"{x:.3f}") == (
        "higher, among the designs found: 5.600 at temperature=300, run 1")
    assert extremes.higher_words(e) in extremes.says(e)
    assert extremes.higher_words(_one_group(_protocol(select_by="pick_value"), _split_cells(5.01))) == ""
    low = _one_group(_protocol(kind="smallest", select_by="pick_value"), _split_cells(kind_sign=-1.0))
    assert extremes.higher_words(low).startswith("lower, among the designs found: -5.6")


def test_draw_marks_the_higher_designs_found_beside_the_split_pick(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for second, marked in ((5.60, [[300], [5.60]]), (5.01, None)):
        (raw / "trials.json").write_text(json.dumps({"cells": _split_cells(second)}), encoding="utf-8")
        path = extremes.write(raw / "trials.json", _protocol(select_by="pick_value"))
        ax = _Axes()
        extremes.draw(ax, "peak_yield", x="temperature", path=str(path))
        marks = [c for c in ax.calls if str(c[3].get("label", "")).startswith("higher, among the designs found")]
        if marked is None:
            assert marks == [], "no candidate is confirmed above the pick: nothing is marked"
        else:
            assert [[m[1], [pytest.approx(y) for y in m[2]]] for m in marks] == [marked]


def test_draw_gives_each_higher_mark_its_series_colour_and_leaves_the_next_series_colour_alone(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = tmp_path / "raw"
    raw.mkdir()
    cells = []
    for method in ("plain", "tuned"):
        for t in (300, 350):
            metrics = {"peak_yield": _metric([5.00, 5.60]), "peak_yield_error": _metric([0.05, 0.01]),
                       "pick_value": _metric([6.0, 5.5])}
            cells.append(_cell({"temperature": t, "method": method}, metrics))
    (raw / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    protocol = _protocol(select_by="pick_value", grid={"temperature": [300, 350], "method": ["plain", "tuned"]})
    path = extremes.write(raw / "trials.json", protocol)
    fig, ax = plt.subplots()
    try:
        drawn = extremes.draw(ax, "peak_yield", x="temperature", path=str(path))
        series = [d for d in drawn if not str(d.get_label()).startswith("higher")]
        marks = [d for d in drawn if str(d.get_label()).startswith("higher")]
        assert len(series) == 2 and len(marks) == 2
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        # the second series keeps the second colour of the cycle: a mark takes no colour from it
        assert [s.get_color() for s in series] == cycle[:2]
        # each mark is drawn in its own series' colour
        assert [m.get_color() for m in marks] == [s.get_color() for s in series]
    finally:
        plt.close(fig)
