"""FI's own value of a declared largest / smallest (core/extremes.py), on made-up records of a neutral study: the peak
yield of a process over its recipes, at a few temperatures."""

import json
import math
import sys
from pathlib import Path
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


def test_the_error_of_a_study_without_random_numbers_is_a_bound_not_a_standard_error():
    """A value of 70 with an error of one step of 5 was printed as "60.2 to 79.8": 1.96 errors, as if the step were the
    spread of repeated runs. A record that says its runs drew nothing gives value +- error, for many candidates too."""
    one = {"peak_yield": _metric([70.0]), "peak_yield_error": _metric([5.0])}
    cells = [{**_cell({"temperature": 300}, one), extremes.NO_RANDOM: True}]
    e = _one_group(_protocol(), cells)
    assert (e["low"], e["high"], e["numerical"]) == (65.0, 75.0, True)
    assert "within its numerical error 65 to 75" in extremes.says(e) and "95%" not in extremes.says(e)
    assert _one_group(_protocol(), [_cell({"temperature": 300}, one)])["low"] == pytest.approx(70 - Z975 * 5)  # as before

    several = {"peak_yield": _metric([70.0, 60.0, 68.0]), "peak_yield_error": _metric([5.0, 5.0, 1.0])}
    e = _one_group(_protocol(), [{**_cell({"temperature": 300}, several), extremes.NO_RANDOM: True}])
    assert e["value"] == 70.0 and e["bound"] == 67.0, "the largest measured; the best bound is the exact candidate's"
    metric = extremes.compute({"cells": [{**c, "metrics": several} for c in cells]}, _protocol())["peak_yield"]
    assert extremes.union(metric)["bound"] == 67.0
    # one setting whose record does not say so: the errors are read as standard errors, for every setting
    mixed = [*cells, _cell({"temperature": 350}, one)]
    assert "numerical" not in extremes.compute({"cells": mixed}, _protocol())["peak_yield"]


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
    assert "1 of 3 candidates had no recorded error above 0 and were not judged" in extremes.says(e)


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
    assert extremes.unrecorded_words(e) == "2 of 3 candidates had no recorded error above 0 and were not judged"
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
        self.calls.append(("errorbar", list(xs), list(ys), {**kw, "yerr": yerr}))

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


def _two_methods(tmp_path):
    """FI's file for a 2 x 2 grid (temperature x method): one series per method along temperature."""
    raw = tmp_path / "raw"
    raw.mkdir()
    cells = []
    for method, shift in (("plain", 0.0), ("tuned", 1.0)):
        for t in (300, 350):
            cells.append(_cell({"temperature": t, "method": method},
                               {"peak_yield": _metric([1.0 + shift, 1.5 + shift]),
                                "peak_yield_error": _metric([0.01, 0.01])}))
    (raw / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return extremes.write(raw / "trials.json", _protocol(grid={"temperature": [300, 350], "method": ["plain", "tuned"]}))


def test_draw_without_where_draws_one_series_for_each_value_of_the_other_settings(tmp_path):
    path = _two_methods(tmp_path)
    ax = _Axes()
    lines = extremes.draw(ax, "peak_yield", x="temperature", path=str(path))
    assert len(lines) == 2
    assert [c[3]["label"] for c in ax.calls] == ["peak_yield (method = plain) (at least)", "peak_yield (method = tuned) (at least)"]


def test_over_a_map_the_call_says_which_axis_the_value_is_measured_along(tmp_path):
    """A threshold over a map whose horizontal axis is what it is measured in was drawn with its two axes swapped."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = str(_two_methods(tmp_path))
    pick = {"x": "temperature", "path": path, "where": {"method": "plain"}}
    low = 1.5 - extremes.z_simultaneous(4) * 0.01
    for show in (lambda ax: ax.pcolormesh([0, 1, 2], [300, 350], [[1, 2, 3], [4, 5, 6]], shading="nearest"),
                 lambda ax: ax.imshow([[1, 2], [3, 4]]), lambda ax: ax.contourf([0, 1], [300, 350], [[1, 2], [3, 4]])):
        fig, ax = plt.subplots()
        show(ax)
        with pytest.raises(ValueError, match="value_on='x'"):
            extremes.draw(ax, "peak_yield", **pick)
        [across] = extremes.draw(ax, "peak_yield", value_on="x", **pick)
        [up] = extremes.draw(ax, "peak_yield", value_on="y", **pick)
        assert list(across.get_ydata()) == [300, 350] == list(up.get_xdata())
        assert list(across.get_xdata()) == list(up.get_ydata()) and across.get_xdata()[0] == pytest.approx(low, abs=0.02)
        assert (across.get_marker(), up.get_marker()) == (">", "^") and across.get_gid() == "fi_extreme:peak_yield"
        plt.close(fig)
    fig, ax = plt.subplots()
    ax.scatter([300, 350], [1.0, 1.1], c=[1.0, 1.1])  # coloured points are no map
    assert extremes.draw(ax, "peak_yield", **pick)
    with pytest.raises(ValueError, match="'x' or 'y'"):
        extremes.draw(ax, "peak_yield", value_on="K", **pick)
    plt.close(fig)


def test_draw_where_keeps_only_the_series_of_the_named_values(tmp_path):
    """One panel for each value of another setting: each panel draws its own series, never every panel's."""
    path = _two_methods(tmp_path)
    for method, low in (("plain", 1.5), ("tuned", 2.5)):
        ax = _Axes()
        lines = extremes.draw(ax, "peak_yield", x="temperature", path=str(path), where={"method": method})
        assert len(lines) == 1 and [line.gid for line in lines] == ["fi_extreme:peak_yield"]
        kind, xs, ys, kw = ax.calls[0]
        assert xs == [300, 350] and ys[0] == pytest.approx(low - extremes.z_simultaneous(2) * 0.01)
        assert kw["label"] == "peak_yield (at least)", "the panel says which method it is"


def test_two_draws_on_one_axes_never_name_two_lines_alike(tmp_path):
    """A script that draws each method by its own call on one panel: the setting the calls fixed tells the lines apart."""
    plt = pytest.importorskip("matplotlib.pyplot")
    path = _two_methods(tmp_path)
    fig, ax = plt.subplots()
    try:
        for method in ("plain", "tuned"):
            extremes.draw(ax, "peak_yield", x="temperature", path=str(path), where={"method": method})
        assert ax.get_legend_handles_labels()[1] == ["peak_yield (method = plain) (at least)", "peak_yield (method = tuned) (at least)"]
    finally:
        plt.close(fig)
    one = tmp_path / "one"
    (one / "raw").mkdir(parents=True)
    cells = [_cell({"temperature": t, "method": m}, {"peak_yield": _metric([2.0]), "peak_yield_error": _metric([0.1])})
             for m in ("plain", "tuned") for t in (300, 350)]
    (one / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    path = extremes.write(one / "raw" / "trials.json", _protocol(grid={"temperature": [300, 350], "method": ["plain", "tuned"]}))
    fig, ax = plt.subplots()
    try:  # one candidate each: drawn with error bars, whose name is the container's
        for method in ("plain", "tuned"):
            (line,) = extremes.draw(ax, "peak_yield", x="temperature", path=str(path), where={"method": method})
            assert list(line.get_ydata()) == [2.0, 2.0], "the value itself, not a bound below it"
        assert ax.get_legend_handles_labels()[1] == ["peak_yield (method = plain)", "peak_yield (method = tuned)"]
        ax.clear()
        ax.__dict__.pop("_fi_extreme_names", None)
        extremes.draw(ax, "peak_yield", x="temperature", path=str(path), where={"method": "plain"})
        extremes.draw(ax, "peak_yield", x="temperature", path=str(path))  # every method: the first line says which it is
        assert ax.get_legend_handles_labels()[1] == ["peak_yield (method = plain)"] * 2 + ["peak_yield (method = tuned)"]
    finally:
        plt.close(fig)


def test_several_lines_of_one_result_are_named_by_what_tells_them_apart_and_the_axis_says_the_result(tmp_path):
    """A delivered figure's legend gave the result's long name five times and covered the lines."""
    plt = pytest.importorskip("matplotlib.pyplot")
    path = _two_methods(tmp_path)
    fig, (ax, other) = plt.subplots(1, 2)
    try:
        extremes.draw(ax, "peak_yield", x="temperature", path=str(path))
        assert ax.get_legend_handles_labels()[1] == ["method = plain (at least)", "method = tuned (at least)"]
        assert ax.get_ylabel() == "peak_yield"
        both = plt.figure().subplots()
        for metric in ("peak_yield", "other"):
            extremes._said_by_axis(both, metric, {}, False)
            both.plot([1], [1], label=metric)
        assert both.get_ylabel() == "", "two results on one axis: it takes neither name"
        other.plot([300, 350], [1, 2], label="Earlier work")
        other.set_ylabel("Yield")
        extremes.draw(other, "peak_yield", x="temperature", path=str(path))  # another line is there: the result is named
        assert other.get_legend_handles_labels()[1][1] == "peak_yield (method = plain) (at least)" and other.get_ylabel() == "Yield"
    finally:
        plt.close(fig)


def test_a_line_is_named_in_the_plans_words_and_by_what_tells_the_lines_apart(tmp_path):
    """A legend that gives the code's names and every setting the study held at one value ("peak_yield (method=plain, size=38,
    pressure=1)") says nothing to a reader, and FI reads the name back to say which design a line is at."""
    from core import results_by_setting as rbs

    raw = tmp_path / "raw"
    raw.mkdir()
    cells = [_cell({"temperature": t, "method": m, "size": 38}, {"peak_yield": _metric([1.0, 1.5]), "peak_yield_error": _metric([0.01, 0.01])})
             for m in ("plain", "tuned") for t in (300, 350)]
    cells.append(_cell({"temperature": 300, "method": "plain", "size": 40}, {"peak_yield": _metric([math.nan])}))  # no value there
    (raw / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    protocol = {**_protocol(grid={"temperature": [300, 350], "method": ["plain", "tuned"], "size": [38, 40]}),
                "labels": {"peak_yield": "Peak yield $Y_p$ (%)", "method": "Method", "size": "Size"}}
    path = extremes.write(raw / "trials.json", protocol)
    entry = extremes.read(path)["peak_yield"]
    ax = _Axes()
    extremes.draw(ax, "peak_yield", x="temperature", path=str(path), where={"method": "tuned"})
    assert [c[3]["label"] for c in ax.calls] == ["Peak yield $Y_p$ (%) (at least)"], "the panel says which method it is"
    for said in ("Peak yield $Y_p$ (%) (Method = tuned) (at least)", "Peak yield Y_p (%) (Method = tuned) (at least)",
                 "Method = tuned, Size = 38 (at least)", "peak_yield (method=tuned, size=38) (at least)"):
        assert [g["where"]["method"] for g in rbs._extreme_line_groups(entry, "peak_yield", said)] == ["tuned", "tuned"], said
    ax = _Axes()  # a label of the study's own names the result; every line keeps what tells it apart
    extremes.draw(ax, "peak_yield", x="temperature", path=str(path), label="Best")
    assert [c[3]["label"] for c in ax.calls] == ["Best (Method = plain) (at least)", "Best (Method = tuned) (at least)"]
    ax = _Axes()
    extremes.draw(ax, "peak_yield", x="temperature", path=str(path), where={"method": "plain"}, label="Plain")
    assert [c[3]["label"] for c in ax.calls] == ["Plain (at least)"], "one line: the study's own words for it"


def test_a_plans_label_never_stops_a_figure():
    assert extremes._drawable("Yield $Y_p$ (%)") == "Yield $Y_p$ (%)" and extremes._drawable("Yield") == "Yield"
    assert extremes._drawable("Yield $\\nosuchmacro{Y}$") == "Yield nosuchmacro{Y}"
    protocol = {"labels": {"a": "Speed", "b": "Speed", "c": " "}, "metrics": [{"id": "y", "label": "Yield"}]}
    assert extremes._reader_names(protocol, ["y", "a", "b", "c"]) == {"y": "Yield"}, "two settings of one name keep their own"


def test_draw_where_names_a_setting_or_value_the_file_does_not_split_by(tmp_path):
    """A misspelt setting or value is an error that names what the file holds, never every series drawn in silence."""
    path = _two_methods(tmp_path)
    with pytest.raises(KeyError, match="method"):
        extremes.draw(_Axes(), "peak_yield", x="temperature", path=str(path), where={"methd": "plain"})
    with pytest.raises(KeyError, match="tuned"):
        extremes.draw(_Axes(), "peak_yield", x="temperature", path=str(path), where={"method": "Tuned"})


def test_draw_where_leaves_out_a_group_whose_records_lack_the_named_setting():
    """Records of one kind that do not carry a setting at all are not at any of its values: never in every panel."""
    entry = {"by": ["temperature", "method"], "groups": {
        "a": {"where": {"temperature": 300, "method": "plain"}, "how": "at_least", "value": 1.0, "bound": 1.0},
        "b": {"where": {"temperature": 300}, "how": "at_least", "value": 2.0, "bound": 2.0}}}
    assert list(extremes.series(entry, "temperature", {"method": "plain"})) == ["method=plain"]
    assert sorted(extremes.series(entry, "temperature")) == ["", "method=plain"]


def test_draw_where_names_a_combination_no_group_holds(tmp_path):
    """Each named value is held by some group, but no group holds them together: an error naming the combinations the
    file holds, never a panel drawn empty in silence."""
    entry = {"by": ["temperature", "method", "solvent"], "groups": {
        "a": {"where": {"temperature": 300, "method": "plain", "solvent": "water"}, "how": "at_least", "value": 1.0,
              "bound": 1.0},
        "b": {"where": {"temperature": 300, "method": "tuned", "solvent": "ethanol"}, "how": "at_least", "value": 2.0,
              "bound": 2.0}}}
    path = tmp_path / "extremes.json"
    path.write_text(json.dumps({"metrics": {"peak_yield": entry}}), encoding="utf-8")
    with pytest.raises(KeyError, match="method=plain, solvent=water"):
        extremes.draw(_Axes(), "peak_yield", x="temperature", path=str(path),
                      where={"method": "plain", "solvent": "ethanol"})
    ax = _Axes()
    assert len(extremes.draw(ax, "peak_yield", x="temperature", path=str(path),
                             where={"method": "tuned", "solvent": "ethanol"})) == 1


def test_draw_where_on_a_result_with_no_value_yet_draws_nothing_and_raises_nothing(tmp_path):
    """FI's file before any record holds the result (the stand-in a test gets before the run): there is nothing to tell a
    wrong value from, so a panel drawn with where is empty, as it is without where, and FI's empty-panel check judges it."""
    path = tmp_path / "extremes.json"
    path.write_text(json.dumps(extremes.document({"cells": []}, _protocol())), encoding="utf-8")
    assert extremes.draw(_Axes(), "peak_yield", x="temperature", path=str(path), where={"method": "plain"}) == []
    with pytest.raises(KeyError):
        extremes.draw(_Axes(), "not_declared", x="temperature", path=str(path), where={"method": "plain"})


def test_the_agent_is_told_how_to_draw_one_panel_of_a_declared_extreme():
    assert "where={" in extremes.AGENT_RULE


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


def test_panels_that_share_an_axis_take_the_name_once_on_the_one_that_shows_its_numbers(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "trials.json").write_text(json.dumps({"cells": _split_cells(5.60)}), encoding="utf-8")
    path = extremes.write(raw / "trials.json", _protocol(select_by="pick_value"))
    for shared, names in ((True, ["peak_yield", ""]), (False, ["peak_yield", "peak_yield"])):
        fig, axes = plt.subplots(1, 2, sharey=shared)
        try:
            for ax in axes:
                extremes.draw(ax, "peak_yield", x="temperature", path=str(path))
            assert [ax.get_ylabel() for ax in axes] == names
        finally:
            plt.close(fig)
    # the neighbour that shows the numbers holds something else: nothing there names this panel's values
    fig, axes = plt.subplots(1, 2, sharey=True)
    try:
        axes[0].set_ylabel("pressure")
        extremes.draw(axes[1], "peak_yield", x="temperature", path=str(path))
        assert axes[1].get_ylabel() == "peak_yield"
    finally:
        plt.close(fig)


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
        series, marks = drawn[::2], drawn[1::2]
        assert len(series) == 2 and len(marks) == 2
        # the marks are named once in the legend: with a name for each line the legend grew past the panels
        assert [t for t in ax.get_legend_handles_labels()[1] if t.startswith("higher")] == [extremes.HIGHER_LABEL]
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        # the second series keeps the second colour of the cycle: a mark takes no colour from it
        assert [s.get_color() for s in series] == cycle[:2]
        # each mark is drawn in its own series' colour
        assert [m.get_color() for m in marks] == [s.get_color() for s in series]
    finally:
        plt.close(fig)


# ---- an at-least value names its point and where it is (point_words) -------------------------------------------------

def _materials(kind="largest", extra=None):
    # A yield at two temperatures from two materials; the result is the largest over the material, so a group is one
    # temperature and its candidates are the two materials' runs. ``extra`` adds cells ``{(temperature, material): (value,
    # error)}``.
    values = {(300, "A"): (0.50, 0.004), (300, "B"): (0.60, 0.004), (350, "A"): (0.55, 0.004), (350, "B"): (0.585, 0.004)}
    values.update(extra or {})
    if kind == "smallest":
        values = {k: (1.0 - v, e) for k, (v, e) in values.items()}
    materials = sorted({m for _t, m in values})
    protocol = _protocol(over=["run", "material"], kind=kind, grid={"temperature": [300, 350], "material": materials})
    cells = [_cell({"temperature": t, "material": m}, {"peak_yield": _metric([v]), "peak_yield_error": _metric([e])})
             for (t, m), (v, e) in values.items()]
    return extremes.compute({"cells": cells}, protocol)["peak_yield"]


def _union(rows, grid, over=("run",)):
    # ``rows``: ``[(cell, values, errors, designs or None)]``, one record per setting
    cells = []
    for cell, values, errors, designs in rows:
        metrics = {"peak_yield": _metric(values), "peak_yield_error": _metric(errors)}
        if designs is not None:
            metrics["peak_yield_design_steps"] = _metric(designs)
        cells.append(_cell(cell, metrics))
    return extremes.union(extremes.compute({"cells": cells}, _protocol(over=over, grid=grid))["peak_yield"])


def test_an_at_least_value_over_several_candidates_names_its_point_and_the_settings_that_tell_them_apart():
    entry = _materials()
    both = extremes.union(entry)
    assert both["how"] == "at_least" and both["m"] == 4
    # every setting whose values differ among the candidates is named, with the point's values, in plain words; the
    # candidates whose own bound reaches the value are counted against it
    assert extremes.point_words(both) == ("from the candidate at temperature = 300, material = B, which gives 0.6000; 2 of "
                                          "the 4 candidates are not shown to fall below 0.5910")
    assert extremes.point_words(both) in extremes.says(both)
    assert extremes.says(both).startswith("at least 0.5910 (")
    assert "the candidate it comes from was picked on the same data" in extremes.says(both)
    # inside one temperature only the material tells the candidates apart
    one = entry["groups"]["temperature=300"]
    assert extremes.point_words(one) == "from the candidate at material = B, which gives 0.6000"
    assert extremes.point_words(one, number=lambda x, digits: f"{x:.3f}", where=lambda at: "; ".join(
        f"{a} is {v}" for a, v in at.items())) == "from the candidate at material is B, which gives 0.600"


def test_a_point_printed_like_a_candidate_elsewhere_names_no_place_and_says_how_many_give_it():
    # separated by their tiny errors, but equal at the four significant figures printed: no place is named
    both = _union([({"temperature": t}, [v], [1e-7], None) for t, v in ((300, 1.00001), (350, 1.00000))],
                  {"temperature": [300, 350]})
    assert both["m"] == 2 and both["not_separated"] == [], "statistically separated"
    assert extremes.point_words(both) == "both candidates give 1.000 to four significant figures"
    three = _union([({"temperature": t}, [v], [1e-7], None) for t, v in ((300, 1.0), (350, 1.0), (400, 0.9))],
                   {"temperature": [300, 350, 400]})
    words = ("2 of the 3 candidates give 1.000 to four significant figures; 2 of the 3 candidates are not shown to fall "
             "below 0.9999")
    assert extremes.point_words(three) == words
    assert words in extremes.says(three) and "temperature" not in extremes.says(three)
    # two methods, four runs each, equal at four significant figures: no method is named
    runs = _union([({"method": "A"}, [1.00042] * 4, [2e-6] * 4, None), ({"method": "B"}, [1.00038] * 4, [2e-6] * 4, None)],
                  {"method": ["A", "B"]})
    assert runs["m"] == 8
    assert extremes.point_words(runs) == ("all 8 candidates give 1.000 to four significant figures; 4 of the 8 candidates "
                                          "are not shown to fall below 1.000")
    # another candidate at the point's own setting printing the same number does not hide the setting
    here = _union([({"temperature": 300}, [1.00042, 1.00042], [2e-6, 2e-6], [3.0, 7.0]),
                   ({"temperature": 350}, [0.9], [2e-6], None)], {"temperature": [300, 350]})
    assert extremes.point_words(here) == ("from the candidate at temperature = 300, which gives 1.000; 2 of the 3 candidates "
                                          "are not shown to fall below 1.000")


def test_candidates_at_one_setting_name_no_place_and_never_a_list_of_runs():
    # every candidate at one setting: nothing to name, and the words are those written before
    metrics = {"peak_yield": _metric([2.40, 2.10]), "peak_yield_error": _metric([0.30, 0.001])}
    e = _one_group(_protocol(), [_cell({"temperature": 300}, metrics)])
    assert extremes.point_words(e) == ""
    assert extremes.says(e) == ("at least 2.098 (the largest of 2 candidates judged together; its point 2.1 was picked on the "
                                "same data, not separated from 1 other(s))")
    # sixty runs returning one of three designs: the design's runs are not listed
    values = [(0.9001, 0.85, 0.80)[t % 3] for t in range(60)]
    many = _one_group(_protocol(), [_cell({"temperature": 300}, {
        "peak_yield": _metric(values), "peak_yield_error": _metric([0.003] * 60),
        "peak_yield_design_steps": _metric([float(t % 3) for t in range(60)])})])
    assert many["m"] == 3 and extremes.point_words(many) == ""
    assert "run" not in extremes.says(many)
    # over two settings the place is the setting alone, with no runs, even where the setting holds several designs
    rows = [({"temperature": t}, [(v, v - 0.05, v - 0.1)[r % 3] for r in range(6)], [0.003] * 6, [float(r % 3) for r in range(6)])
            for t, v in ((300, 0.9001), (350, 0.80))]
    both = _union(rows, {"temperature": [300, 350]})
    assert extremes.point_words(both) == "from the candidate at temperature = 300, which gives 0.9001"


def test_a_split_pick_one_candidate_and_no_value_have_no_point_words():
    split = _one_group(_protocol(select_by="pick_value"), _split_cells())
    assert split["how"] == "split" and extremes.point_words(split) == ""
    single = _one_group(_protocol(), [_cell({"temperature": 300}, {"peak_yield": _metric([3.0]),
                                                                     "peak_yield_error": _metric([0.1])})])
    assert single["m"] == 1 and extremes.point_words(single) == ""
    assert extremes.says(single) == "3 (95% interval 2.804 to 3.196): one candidate, no selection, at temperature=300 (run 0)"
    asked = _one_group(_protocol(select_by="pick_value"), [_cell({"temperature": 300}, {
        "peak_yield": _metric([3.0]), "peak_yield_error": _metric([0.1])})])
    assert asked["m"] == 1 and "selection value" not in extremes.says(asked), "one candidate needs none to be picked by"
    none = _one_group(_protocol(), [_cell({"temperature": 300}, {"peak_yield": _metric([7.5, 7.5])})])
    assert none["how"] is None and extremes.point_words(none) == ""
    # an entry over several candidates with no point recorded (written by hand, or read in part) says what it said before
    bare = {"how": "at_least", "kind": "largest", "m": 2, "value": 1.1, "bound": 1.0, "winner": None,
            "not_separated": [{}], "unrecorded": []}
    assert extremes.point_words(bare) == ""
    assert extremes.says(bare) == ("at least 1 (the largest of 2 candidates judged together; its point 1.1 was picked on the "
                                   "same data, not separated from 1 other(s))")


def test_an_at_most_value_names_its_point_and_where_it_is():
    both = extremes.union(_materials(kind="smallest"))
    assert both["how"] == "at_most"
    assert extremes.point_words(both) == ("from the candidate at temperature = 300, material = B, which gives 0.4000; 2 of "
                                          "the 4 candidates are not shown to rise above 0.4090")
    assert extremes.says(both).startswith("at most 0.4090 (")


def test_a_candidate_with_no_recorded_error_is_never_the_point_nor_counted_among_those_giving_it():
    entry = _materials(extra={(300, "C"): (0.90, 0.0)})
    both = extremes.union(entry)
    assert both["m"] == 4 and [c["value"] for c in both["unrecorded"]] == [pytest.approx(0.90)]
    assert both["winner"]["at"] == {"temperature": 300, "material": "B"}
    assert extremes.point_words(both) == ("from the candidate at temperature = 300, material = B, which gives 0.6000; 2 of "
                                          "the 4 candidates are not shown to fall below 0.5910")
    assert "1 of 5 candidates had no recorded error above 0 and were not judged" in extremes.says(both)


def test_the_computed_values_are_what_they_were():
    # only words change: the fields and numbers of FI's file of values (raw/extremes.json) are those written before
    entry = _materials()
    assert sorted(entry) == ["axes", "by", "exact", "groups", "kind", "notes", "over", "select_by"]
    one = entry["groups"]["temperature=300"]
    assert sorted(one) == ["beyond", "bound", "candidates", "high", "how", "kind", "low", "m", "not_separated", "same_data",
                           "unrecorded", "value", "where", "winner"]
    assert sorted(one["winner"]) == ["at", "design", "runs", "se", "setting", "value"]
    assert one["value"] == pytest.approx(0.60) and one["bound"] == pytest.approx(0.60 - extremes.z_simultaneous(2) * 0.004)
    assert one["m"] == 2 and one["not_separated"] == [] and one["winner"]["setting"] == "temperature=300, material=B"
    both = extremes.union(entry)
    assert both["bound"] == pytest.approx(0.60 - extremes.z_simultaneous(4) * 0.004)
    assert [c["at"] for c in both["not_separated"]] == [{"temperature": 350, "material": "B"}]


# ---- a result that is 0 or 1 in every run: said as how many runs gave it, never a bound ----------------------------------
# A sorting study run at two input sizes: `over_limit` is 1 when a run went over its time limit and 0 otherwise, and
# `share_idle` the share of a run's workers left idle; both have the physical range 0..1 the plan's roles answer gives.

_ZERO_ONE = {"min": 0, "max": 1, "physical": True, "unit": "yes/no"}


def _zo_protocol(ident="over_limit", kind="largest", select_by=None, exact=None, rng=_ZERO_ONE, sizes=(100, 200)):
    p = _protocol(kind=kind, select_by=select_by, exact=exact, grid={"size": list(sizes)}, ident=ident)
    if rng is not None:
        p["metrics"][0]["range"] = dict(rng)
    return p


def _zo_cells(by_size, ident="over_limit", errors=None, picks=None, designs=None):
    """One record per input size: ``by_size`` ``{size: [run values]}``; errors default to tiny invented ones."""
    cells = []
    for size, values in by_size.items():
        n = len(values)
        metrics = {ident: _metric(values),
                   ident + "_error": _metric((errors or {}).get(size, [2e-17] * n))}
        if picks:
            metrics["pick_score"] = _metric(picks[size])
        if designs:
            metrics[ident + "_design"] = _metric(designs[size])
        cells.append(_cell({"size": size}, metrics))
    return cells


def test_a_zero_one_result_0_in_every_run_is_said_as_a_count_not_a_bound_below_0():
    # every run gave 0 and the code returned a tiny error for it (some returned none): main printed "at least -8e-17"
    cells = _zo_cells({100: [0.0, 0.0, 0.0], 200: [0.0, 0.0, 0.0]},
                      errors={100: [2e-17, 0.0, 3e-17], 200: [1e-17, 1e-17, 0.0]},
                      picks={100: [0.4, 0.9, 0.1], 200: [0.2, 0.3, 0.5]})
    got = extremes.compute({"cells": cells}, _zo_protocol(select_by="pick_score"))["over_limit"]
    groups = got["groups"]
    assert [g["how"] for g in groups.values()] == ["count", "count"]
    assert got.get("counted") is True
    for g in groups.values():
        assert g["value"] == 0.0 and g["low"] == g["high"] == g["bound"] == 0.0
        assert g["unrecorded"] == [] and g["m"] == 3 and g["n_runs"] == 3 and g["n_at_value"] == 3
    small = groups["size=100"]
    # the pick reads no error: the run without one holds the best selection value and is picked
    assert small["winner"]["runs"] == [1]
    assert extremes.count_words(small) == ("the candidate picked on `pick_score`: 0 in its one run; 0 in all 3 of the "
                                           "group's runs (3 candidates)")
    both = extremes.union(got)
    assert both["how"] == "count" and both["value"] == 0.0 and both["n_runs"] == 6 and both["m"] == 6
    assert min(both["low"], both["bound"]) >= 0.0
    assert extremes.count_words(both) == "0 in all 6 runs, 6 candidates"
    assert extremes.says(both, "over_limit") == "`over_limit` 0 (0 in all 6 runs, 6 candidates)"
    for text in (extremes.says(both), extremes.says(small)):
        assert "at least" not in text and "interval" not in text and "e-1" not in text and "not judged" not in text


def test_a_counted_pick_counts_the_candidates_that_returned_no_selection_value_on_its_own_basis():
    # a count reads no error, so every candidate is in m: "1 of the 3 candidates", never "judged"
    cells = _zo_cells({100: [0.0, 1.0, 0.0], 200: [0.0, 0.0, 0.0]}, picks={100: [0.9, None, 0.1], 200: [0.9, 0.2, 0.1]})
    groups = extremes.compute({"cells": cells}, _zo_protocol(select_by="pick_score"))["over_limit"]["groups"]
    short, full = groups["size=100"], groups["size=200"]
    assert short["how"] == "count" and short["m"] == 3
    assert extremes.unselected_words(short) == "1 of the 3 candidates returned no selection value"
    assert extremes.count_words(short) == ("the candidate picked on `pick_score`: 0 in its one run; 1 in 1 of the group's 3 "
                                           "runs, 0 in the other 2 (3 candidates); 1 of the 3 candidates returned no "
                                           "selection value")
    assert extremes.unselected_words(full) == "" and "selection value" not in extremes.count_words(full)
    assert extremes.counted_pick(short) and extremes.counted_pick(full)
    # a split pick keeps its words: pick_words stays empty for a count, whose own words say the pick
    assert extremes.pick_words(short) == ""
    # with no select_by the count is the largest, no pick
    plain = next(iter(extremes.compute({"cells": _zo_cells({100: [0.0, 1.0]})},
                                       _zo_protocol(sizes=(100,)))["over_limit"]["groups"].values()))
    assert plain["how"] == "count" and not extremes.counted_pick(plain) and extremes.unselected_words(plain) == ""


def test_a_counted_result_of_one_candidate_is_not_said_to_be_a_picked_one():
    # size 100: a pick of 2 candidates; size 200: one run, so one candidate and no pick (as counted_pick holds)
    cells = _zo_cells({100: [0.0, 1.0], 200: [0.0]}, picks={100: [0.9, 0.1], 200: [0.5]})
    groups = extremes.compute({"cells": cells}, _zo_protocol(select_by="pick_score"))["over_limit"]["groups"]
    two, lone = groups["size=100"], groups["size=200"]
    assert extremes.counted_pick(two) and not extremes.counted_pick(lone)
    assert extremes.count_words(two) == ("the candidate picked on `pick_score`: 0 in its one run; 1 in 1 of the group's 2 "
                                         "runs, 0 in the other 1 (2 candidates)")
    words = extremes.count_words(lone)
    assert "picked" not in words and words.endswith("one candidate"), words
    assert "picked" not in extremes.says(lone)


def test_a_zero_one_result_with_some_1s_says_how_many_runs_gave_1():
    got = extremes.compute({"cells": _zo_cells({100: [0.0, 1.0, 0.0], 200: [0.0, 0.0, 1.0]})}, _zo_protocol())["over_limit"]
    one = got["groups"]["size=100"]
    assert one["how"] == "count" and one["value"] == 1.0
    assert extremes.count_words(one) == "1 in 1 of the 3 runs, 0 in the other 2, 3 candidates"
    both = extremes.union(got)
    assert both["value"] == 1.0 and both["n_at_value"] == 2
    assert extremes.says(both) == "1 (1 in 2 of the 6 runs, 0 in the other 4, 6 candidates)"


def test_a_zero_one_smallest_says_the_runs_at_its_smallest():
    every = extremes.union(extremes.compute({"cells": _zo_cells({100: [1.0, 1.0], 200: [1.0, 1.0]})},
                                            _zo_protocol(kind="smallest"))["over_limit"])
    assert every["how"] == "count" and every["value"] == 1.0
    assert extremes.count_words(every) == "1 in all 4 runs, 4 candidates"
    one = extremes.union(extremes.compute({"cells": _zo_cells({100: [1.0, 0.0], 200: [1.0, 1.0]})},
                                          _zo_protocol(kind="smallest"))["over_limit"])
    assert one["value"] == 0.0 and extremes.count_words(one) == "0 in 1 of the 4 runs, 1 in the other 3, 4 candidates"


def test_a_split_pick_of_a_zero_one_result_also_says_the_groups_count():
    # runs 0 and 1 ran one design (pooled: one candidate of two runs, both 0); run 2 another design that gave 1. The pick
    # (run 0's design, best on the selection sample) gave 0: the group's 1 is said beside it, never hidden.
    cells = _zo_cells({100: [0.0, 0.0, 1.0]}, picks={100: [0.9, 0.9, 0.1]}, designs={100: [3.0, 3.0, 7.0]})
    one = _one_group(_zo_protocol(select_by="pick_score", sizes=(100,)), cells, ident="over_limit")
    assert one["how"] == "count" and one["value"] == 0.0 and one["winner"]["runs"] == [0, 1] and one["m"] == 2
    assert extremes.count_words(one) == ("the candidate picked on `pick_score`: 0 in all 2 of its runs; 1 in 1 of the "
                                         "group's 3 runs, 0 in the other 2 (2 candidates)")
    assert extremes.says(one) == "0 (" + extremes.count_words(one) + ")"


def test_a_fraction_that_came_out_0_in_every_run_is_said_by_its_value_not_as_a_yes_or_no():
    cells = _zo_cells({100: [0.0, 0.0], 200: [0.0, 0.0]}, ident="share_idle")
    both = extremes.union(extremes.compute({"cells": cells}, _zo_protocol(ident="share_idle"))["share_idle"])
    assert both["how"] == "count" and extremes.says(both) == "0 (0 in all 4 runs, 4 candidates)"
    assert "yes" not in extremes.says(both) and "none" not in extremes.says(both)


def test_a_deterministic_zero_one_result_declared_exact_is_said_as_a_count():
    # three designs, one run each, no error returned: main printed "at least 1.000 (... from the candidate at ...)"
    cells = [_cell({"size": 100, "variant": v}, {"over_limit": _metric([x])}) for v, x in (("a", 0.0), ("b", 1.0), ("c", 0.0))]
    proto = _zo_protocol(exact=True, sizes=(100,))
    proto["metrics"][0]["over"] = ["run", "variant"]
    proto["grid"]["variant"] = ["a", "b", "c"]
    both = extremes.union(extremes.compute({"cells": cells}, proto)["over_limit"])
    assert both["how"] == "count" and both["value"] == 1.0
    assert extremes.says(both) == "1 (1 in 1 of the 3 runs, 0 in the other 2, 3 candidates)"


def test_an_estimate_that_came_out_exactly_1_everywhere_is_counted_too_the_stated_limit():
    # FI's record cannot tell a 0/1 outcome from an estimated probability whose every estimate came out exactly 1: both
    # are said by the record ("1 in all 4 runs"); the estimate's own interval is no longer printed
    cells = _zo_cells({100: [1.0, 1.0], 200: [1.0, 1.0]}, ident="share_idle",
                      errors={100: [0.01, 0.01], 200: [0.01, 0.01]})
    both = extremes.union(extremes.compute({"cells": cells}, _zo_protocol(ident="share_idle"))["share_idle"])
    assert both["how"] == "count" and extremes.says(both) == "1 (1 in all 4 runs, 4 candidates)"


def _same_as_without_range(cells, proto, ident="over_limit"):
    bare = json.loads(json.dumps(proto))
    bare["metrics"][0].pop("range", None)
    got = extremes.compute({"cells": cells}, proto)
    want = extremes.compute({"cells": cells}, bare)
    limits = got[ident].pop("limits", None)
    for g in want[ident]["groups"].values():  # the one thing a physical range changes: a bound never lies past its end
        if limits and limits[0] is not None and g["bound"] < limits[0]:
            assert not g["not_separated"] or g["bound"] < 0
            g["bound"] = g["low"] = limits[0]
    assert got == want, "a result that is not counted keeps main's rule"
    assert "counted" not in got[ident]
    assert all(g["how"] != "count" for g in got[ident]["groups"].values())
    return got[ident]


@pytest.mark.parametrize("values,rng,exact", [
    ([1.0, 1.0, 1.0], {"min": 0, "max": None, "physical": True}, True),     # N1: an exact ratio, range 0..none
    ([0.3, 0.7, 0.55], _ZERO_ONE, None),                                     # N2: a continuous probability
    ([0.5, 0.0, 1.0], _ZERO_ONE, None),                                      # N3: one value between 0 and 1
    ([0.0, 1.0, 0.0], {"min": 0, "max": None, "physical": True}, None),     # N4: a count, range 0..none
    ([0.0, 1.0, 0.0], {"min": 0, "max": 1, "unit": "yes/no"}, None),        # N7: a range the plan wrote itself
    ([0.0, 1.0, 0.0], {"min": False, "max": True, "physical": True}, None),  # ends that are not numbers
])
def test_a_result_that_is_not_zero_one_by_its_record_and_range_keeps_mains_rule(values, rng, exact):
    cells = _zo_cells({100: values, 200: values}, errors={100: [0.05] * 3, 200: [0.05] * 3})
    _same_as_without_range(cells, _zo_protocol(rng=rng, exact=exact))


def test_one_design_whose_runs_disagree_keeps_the_whole_result_on_mains_rule():
    # P3: at size 100 two runs of one design gave 0 and 1 (a rate estimated at that design, pooled 0.5); size 200 is all 0.
    # One such candidate sends the whole result back to main's rule, every group alike.
    cells = _zo_cells({100: [0.0, 1.0, 0.0], 200: [0.0, 0.0, 0.0]},
                      errors={100: [0.05] * 3, 200: [0.05] * 3}, designs={100: [3.0, 3.0, 7.0], 200: [1.0, 2.0, 3.0]})
    entry = _same_as_without_range(cells, _zo_protocol())
    assert any(c["value"] == pytest.approx(0.5) for c in entry["groups"]["size=100"]["candidates"])


def test_draw_gives_a_counted_result_as_plain_points_never_at_least(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "trials.json").write_text(json.dumps({"cells": _zo_cells({100: [0.0, 0.0], 200: [0.0, 1.0]})}), encoding="utf-8")
    path = extremes.write(raw / "trials.json", _zo_protocol())
    ax = _Axes()
    lines = extremes.draw(ax, "over_limit", x="size", path=str(path))
    assert [line.gid for line in lines] == ["fi_extreme:over_limit"]
    kind, xs, ys, kw = ax.calls[0]
    assert kind == "plot" and xs == [100, 200] and ys == [0.0, 1.0]
    assert kw["marker"] == "o" and "at least" not in kw["label"]
    assert extremes.series(extremes.read(path)["over_limit"], "size")[""][0][1]["how"] == "count"


def _pick_misses_a_1():
    # at size 100 the pick (run 0, best on the selection sample) gave 0 and run 1, another design, gave 1; size 200 is all 0
    return _zo_cells({100: [0.0, 1.0], 200: [0.0, 0.0]}, errors={100: [2e-17, 1e-17], 200: [2e-17, 1e-17]},
                     picks={100: [0.9, 0.1], 200: [0.9, 0.1]})


def test_a_counted_split_pick_keeps_the_1_it_did_not_pick_beside_it():
    # the run that gave 1 is past the pick by the record alone (a count reads no error): every reader that marks the designs
    # found past a pick (the `| range` note, FI's figure, draw) reads it from `beyond`, as it did before the count
    got = extremes.compute({"cells": _pick_misses_a_1()}, _zo_protocol(select_by="pick_score"))["over_limit"]
    small, large = got["groups"]["size=100"], got["groups"]["size=200"]
    assert small["how"] == "count" and small["value"] == 0.0
    assert [(c["runs"], c["value"]) for c in small["beyond"]] == [([1], 1.0)]
    assert large["beyond"] == []
    assert extremes.higher_points([(100, small), (200, large)]) == [(100, 1.0)]
    # no pick, no "past the pick": the largest over the settings is the 1 itself
    assert extremes.union(got)["beyond"] == []


def test_draw_marks_the_1_a_counted_split_pick_did_not_pick(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "trials.json").write_text(json.dumps({"cells": _pick_misses_a_1()}), encoding="utf-8")
    path = extremes.write(raw / "trials.json", _zo_protocol(select_by="pick_score"))
    ax = _Axes()
    lines = extremes.draw(ax, "over_limit", x="size", path=str(path))
    assert len(lines) == 2
    assert ax.calls[0][2] == [0.0, 0.0]
    kind, xs, ys, kw = ax.calls[1]
    assert (kind, xs, ys, kw["markerfacecolor"]) == ("plot", [100], [1.0], "none")
    assert kw["label"].startswith(extremes.HIGHER_LABEL)


def test_runs_that_gave_no_value_are_said_beside_a_count():
    # one run of three gave no value: "0 in all 2 runs" alone reads as the whole study
    cells = _zo_cells({100: [0.0, float("nan"), 0.0], 200: [0.0, 0.0, None]})
    got = extremes.compute({"cells": cells}, _zo_protocol())["over_limit"]
    small = got["groups"]["size=100"]
    assert small["how"] == "count" and small["n_runs"] == 2 and small["n_missing"] == 1
    assert extremes.says(small) == "0 (0 in all 2 runs, 2 candidates; 1 of the 3 runs gave no value)"
    both = extremes.union(got)
    assert extremes.count_words(both) == "0 in all 4 runs, 4 candidates; 2 of the 6 runs gave no value"
    one = extremes.within(got, ["size=100", "size=200"], {"size": 200})
    assert one["n_missing"] == 1 and one["n_runs"] == 2
    # every run gave a value: the words and the entry are as before
    full = _one_group(_zo_protocol(sizes=(100,)), _zo_cells({100: [0.0, 0.0]}), ident="over_limit")
    assert full["how"] == "count" and "n_missing" not in full and "missing" not in full
    assert extremes.says(full) == "0 (0 in all 2 runs, 2 candidates)"


def test_runs_that_gave_no_value_are_said_beside_a_split_pick_count():
    cells = _zo_cells({100: [0.0, 1.0, float("nan")]}, picks={100: [0.9, 0.1, 0.5]})
    one = _one_group(_zo_protocol(select_by="pick_score", sizes=(100,)), cells, ident="over_limit")
    assert extremes.count_words(one) == ("the candidate picked on `pick_score`: 0 in its one run; 1 in 1 of the group's 2 "
                                         "runs, 0 in the other 1 (2 candidates); 1 of the group's 3 runs gave no value")


def test_a_setting_where_no_run_gave_a_value_keeps_its_runs_in_the_group_and_the_union():
    got = extremes.compute({"cells": _zo_cells({100: [float("nan"), float("nan")], 200: [0.0, 0.0]})},
                           _zo_protocol())["over_limit"]
    empty = got["groups"]["size=100"]
    assert empty["how"] is None and empty["n_missing"] == 2 and empty["missing"][0]["runs"]
    assert empty["why"] == "none of the 2 runs gave a value"
    both = extremes.union(got)
    assert both["n_missing"] == 2
    assert extremes.count_words(both) == "0 in all 2 runs, 2 candidates; 2 of the 4 runs gave no value"


# --- what a split pick of several candidates is, in the words every reader prints beside it ---------------------------

def _picked(picks, designs=(3.0, 4.0, 5.0, 6.0), errors=None):
    # four runs at one temperature; the run with the largest selection value is picked and measured again on its own sample
    n = len(picks)
    metrics = {"peak_yield": _metric([0.9990, 1.0000, 1.0011, 0.9998][:n]),
               "peak_yield_error": _metric(errors or [0.0006] * n), "pick_value": _metric(picks)}
    if designs is not None:
        metrics["peak_yield_design_steps"] = _metric(designs[:n])
    return _one_group(_protocol(select_by="pick_value"), [_cell({"temperature": 300}, metrics)])


def test_pick_words_say_a_split_pick_of_several_candidates_is_one_picked_candidate_and_how_many():
    four = _picked([0.2, 0.4, 0.9, 0.3])
    assert four["how"] == "split" and four["m"] == 4 and four["winner"]["runs"] == [2]
    assert extremes.pick_words(four) == "the candidate picked on a separate sample, one of 4 candidates"
    assert extremes.unselected_words(four) == ""
    # runs with no design record are candidates of their own: the words name no design
    assert extremes.pick_words(_picked([0.2, 0.4, 0.9, 0.3], designs=None)) == (
        "the candidate picked on a separate sample, one of 4 candidates")


def test_pick_words_count_the_judged_candidates_that_returned_no_selection_value():
    one_short = _picked([0.2, 0.4, 0.9, None])
    assert one_short["m"] == 4 and one_short["winner"]["runs"] == [2]
    assert extremes.unselected_words(one_short) == "1 of the 4 judged candidates returned no selection value"
    assert extremes.pick_words(one_short) == ("the candidate picked on a separate sample, one of 4 candidates; 1 of the 4 "
                                              "judged candidates returned no selection value")
    only_one = _picked([None, None, 0.9, None])
    assert extremes.pick_words(only_one) == ("the candidate picked on a separate sample, one of 4 candidates; 3 of the 4 "
                                             "judged candidates returned no selection value")
    # a candidate left out for no recorded error is not judged, so not counted here (unrecorded_words says it, of all 4):
    # the pick says it is one of the judged ones, so the two totals beside each other count on one basis
    left_out = _picked([0.2, 0.4, 0.9, None], errors=[0.0006, 0.0006, 0.0006, 0.0])
    assert left_out["m"] == 3 and extremes.unselected_words(left_out) == ""
    assert extremes.pick_words(left_out) == "the candidate picked on a separate sample, one of 3 judged candidates"
    assert extremes.unrecorded_words(left_out) == "1 of 4 candidates had no recorded error above 0 and were not judged"


def test_pick_words_are_empty_for_one_candidate_a_bound_and_no_value():
    pooled = _picked([0.2, 0.4, 0.9, 0.3], designs=(3.0, 3.0, 3.0, 3.0))
    assert pooled["how"] == "split" and pooled["m"] == 1 and extremes.pick_words(pooled) == ""
    bound = _one_group(_protocol(), [_cell({"temperature": 300}, {"peak_yield": _metric([1.0, 1.4]),
                                                                    "peak_yield_error": _metric([0.01, 0.01])})])
    assert bound["how"] == "at_least" and extremes.pick_words(bound) == "" and extremes.unselected_words(bound) == ""
    none = _one_group(_protocol(select_by="pick_value"), [_cell({"temperature": 300}, {"peak_yield": _metric([7.5, 7.5])})])
    assert none["how"] is None and extremes.pick_words(none) == ""
    # an entry read in part (no candidates listed) still says what it is, with no count it cannot make
    assert extremes.pick_words({"how": "split", "m": 3}) == "the candidate picked on a separate sample, one of 3 candidates"
    assert extremes.unselected_words({"how": "split", "m": 3}) == ""


def test_says_of_a_split_pick_counts_its_candidates_as_pick_words_does():
    # says() is the sentence of the statistics and of RESULT_JSON: a pick of several says it is one of them, on the same
    # basis as the paper's values, with the judged candidates that returned no selection value
    four = _picked([0.2, 0.4, 0.9, 0.3])
    assert extremes.says(four).startswith("1.001 (95% interval 0.9999 to 1.002): the candidate picked on a separate sample, "
                                          "one of 4 candidates, at "), extremes.says(four)
    one_short = _picked([0.2, 0.4, 0.9, None])
    assert extremes.says(one_short).endswith("; 1 of the 4 judged candidates returned no selection value"), \
        extremes.says(one_short)
    assert "one of 4 candidates, at " in extremes.says(one_short)
    # candidates left out for no recorded error: the pick is one of the judged ones, the left-out ones counted of all
    left_out = _picked([0.2, None, 0.9, 0.3], errors=[0.0006, 0.0006, 0.0006, 0.0])
    said = extremes.says(left_out, "peak_yield")
    assert said.startswith("`peak_yield` 1.001 (95% interval 0.9999 to 1.002): the candidate picked on a separate sample, "
                           "one of 3 judged candidates, at "), said
    assert said.endswith("; 1 of the 3 judged candidates returned no selection value; 1 of 4 candidates had no recorded "
                         "error above 0 and were not judged"), said
    # one candidate (its runs pooled): nothing was picked, so no words say it was
    pooled = _picked([0.2, 0.4, 0.9, 0.3], designs=(3.0, 3.0, 3.0, 3.0))
    assert pooled["m"] == 1 and "one of" not in extremes.says(pooled)
    assert ": one candidate, no selection, at " in extremes.says(pooled) and "picked" not in extremes.says(pooled), extremes.says(pooled)


# ---- a one-sided bound is printed on its own safe side (outward, bound_text) --------------------------------------------

@pytest.mark.parametrize("how, bound, text", [
    # a yield bound whose nearest four figures would claim more than the bound
    ("at_least", 0.7321568, "at least 0.7321"),
    ("at_most", 0.7321432, "at most 0.7322"),
    # a negative bound: an at least toward minus infinity, an at most toward plus infinity
    ("at_least", -0.7321432, "at least -0.7322"),
    ("at_most", -0.7321568, "at most -0.7321"),
    # across a power of ten
    ("at_least", 0.99996, "at least 0.9999"),
    ("at_most", 9.99912, "at most 10.00"),
    # in e-notation
    ("at_least", 1.23456e-6, "at least 1.234e-06"),
    ("at_most", 1.23446e-6, "at most 1.235e-06"),
])
def test_a_one_sided_bound_is_never_printed_past_itself(how, bound, text):
    assert extremes.bound_text(how, bound) == text
    shown = float(text.split()[-1])
    assert shown <= bound if how == "at_least" else shown >= bound
    # the nearest rounding these cases replace claims more than the bound
    near = float(f"{bound:.3e}")
    assert near > bound if how == "at_least" else near < bound


@pytest.mark.parametrize("how, bound, text", [
    # the nearest already on the safe side, or the bound exact at the printed figures: the nearest
    ("at_least", 0.7321432, "at least 0.7321"),
    ("at_most", 0.7321568, "at most 0.7322"),
    ("at_most", 0.99996, "at most 1.000"),
    ("at_least", 0.3, "at least 0.3000"),
    ("at_most", 12345.6, "at most 12350"),
    ("at_least", 0.0, "at least 0"),
    # a bound off its printed figures by float round-off alone (within 1e-14 of them) keeps the nearest
    ("at_least", 0.8999999999999984, "at least 0.9000"),
    ("at_most", 0.1 + 0.2, "at most 0.3000"),
])
def test_a_bound_the_nearest_rounding_already_holds_keeps_it(how, bound, text):
    assert extremes.bound_text(how, bound) == text


def test_outward_rounds_a_point_or_an_interval_end_to_the_nearest():
    for how in (None, "split", "count"):
        assert extremes.outward(0.7321568, 4, how) == 0.7322
        assert extremes.outward(0.7321432, 4, how) == 0.7321
    # a percent is shifted in decimal before it is rounded: 73.21568% at least is 73.21%
    assert extremes.outward(0.007321568, 4, "at_least", 100.0) == 0.7321
    assert extremes.outward(0.7321568, 4, "at_least", 100.0) == 73.21
    assert extremes.outward(0.7321432, 6, "at_most") == 0.732144
    assert extremes.bound_text("at_least", 0.7321568, number=lambda x, digits: f"{x:.6g}", digits=6) == "at least 0.732156"
    assert math.isnan(extremes.outward(float("nan"), 4, "at_least"))


def test_says_prints_a_bound_on_its_safe_side_in_both_its_forms():
    # one candidate: the bound at its own digits
    one = {"how": "at_least", "kind": "largest", "m": 1, "value": 0.7512, "bound": 0.7321568, "unrecorded": []}
    assert extremes.says(one) == "at least 0.7321 (one candidate, no selection)"
    assert extremes.says({**one, "how": "at_most", "kind": "smallest", "bound": 0.7321432}).startswith("at most 0.7322 (")
    # with the point's words beside it, the head and the tail print the same bound
    two = {"how": "at_least", "kind": "largest", "m": 2, "value": 0.7512, "bound": 0.7321568,
           "winner": {"at": {"temperature": 300}, "value": 0.7512, "se": 0.004},
           "candidates": [{"at": {"temperature": 300}, "value": 0.7512, "se": 0.004},
                          {"at": {"temperature": 350}, "value": 0.7404, "se": 0.004}],
           "not_separated": [{"at": {"temperature": 350}}], "unrecorded": []}
    assert extremes.point_words(two) == ("from the candidate at temperature = 300, which gives 0.7512; both candidates are "
                                         "not shown to fall below 0.7321")
    assert extremes.says(two).startswith("at least 0.7321 (the largest of 2 candidates judged together; from the candidate"), \
        extremes.says(two)
    low = {**two, "how": "at_most", "kind": "smallest", "bound": 0.7321432}
    assert extremes.point_words(low).endswith("not shown to rise above 0.7322")
    assert extremes.says(low).startswith("at most 0.7322 (")


@pytest.mark.parametrize("how, bound, text", [
    # past its printed figures by more than float round-off (equal to them at 12 significant figures, but not within
    # 1e-14 of them): rounded outward like any other bound
    ("at_least", 0.89999999999995, "at least 0.8999"),
    ("at_most", 1.00000000000005, "at most 1.001"),
])
def test_a_bound_past_its_figures_by_more_than_round_off_is_rounded_outward(how, bound, text):
    assert extremes.bound_text(how, bound) == text


def test_a_bound_whose_outward_rounding_overflows_is_printed_as_before():
    # rounding the largest float up (or a percent of it) at four figures leaves the floats: the bound is printed as it is
    big = sys.float_info.max
    assert math.isfinite(extremes.outward(big, 4, "at_most"))
    assert extremes.bound_text("at_most", big) == "at most " + extremes._sig(big)
    assert math.isfinite(extremes.outward(-big, 4, "at_least"))
    assert extremes.outward(big, 4, "at_least") == 1.797e308


def _record(folder):
    folder.mkdir(parents=True)
    path = folder / "trials.json"
    path.write_text(json.dumps({"cells": _two_settings()}), encoding="utf-8")
    return path


@pytest.mark.parametrize("why", ["no declared extreme", "no record"])
def test_an_inherited_file_of_extremes_is_not_handed_on(tmp_path, why):
    # the environment FI was started in, or an earlier run's, already names a file: with none of this run's own the name
    # goes, so the analysis never draws another study's values
    record = _record(tmp_path / "raw")
    protocol = _protocol()
    if why == "no record":
        record.unlink()
    else:
        protocol["metrics"][0].pop("kind")
        protocol["metrics"][0].pop("over")
    env = {extremes.ENV: "elsewhere/extremes.json", "KEPT": "1"}
    assert extremes.provide(env, tmp_path, record, protocol) is env
    assert env == {"KEPT": "1"}


def test_the_file_of_a_record_kept_outside_the_quest_is_named_by_its_full_path(tmp_path):
    record = _record(tmp_path / "big_disk" / "raw")
    env = extremes.provide({}, tmp_path / "quest", record, _protocol())
    assert Path(env[extremes.ENV]).is_absolute() and Path(env[extremes.ENV]).samefile(record.with_name("extremes.json"))
    assert (tmp_path / "quest" / "code" / extremes.HELPER_FILE).is_file()


def test_a_bound_never_lies_past_the_end_of_the_physical_range():
    """A length searched for its largest came out 0 with an error of 1.4: "at least -2.4" was printed and drawn below zero."""
    def run(values, rng, kind="largest"):
        metric = {"id": "reach", "kind": kind, "over": ["design"], "range": rng}
        cells = [{"cell": {"size": k}, "metrics": {"reach": {"values": [v], "trials": [0]},
                                                   "reach_error": {"values": [1.4], "trials": [0]}}}
                 for k, v in enumerate(values)]
        got = extremes.compute({"cells": cells}, {"grid": {"size": list(range(len(values)))}, "metrics": [metric]})["reach"]
        ends = [g["low" if kind == "largest" else "high"] for g in got["groups"].values()]
        assert all(g["how"] == "split" and "bound" not in g and g["low"] <= g["value"] <= g["high"] for g in got["groups"].values()
                   if g["value"] >= 0), "one candidate is its own value with its interval, not a bound"
        return ends, extremes.union(got).get("bound", ends[0])
    physical = {"min": 0, "max": 90, "physical": True}
    low, over_all = run([0.0, 60.0], physical)
    assert low[0] == 0.0 and low[1] == pytest.approx(60 - 1.96 * 1.4, abs=0.01) and over_all > 50
    assert run([0.0], physical)[1] == 0.0, "the value over all settings keeps the end too"
    assert run([90.0, 60.0], physical, "smallest")[0][0] == 90.0
    assert run([0.0], {"min": 0, "max": 90})[0][0] < 0, "a range the plan only expects is no end"
    assert run([-5.0], physical)[0][0] < -5.0, "a value past the end keeps its own bound: the range check says it"


def test_one_candidate_with_no_recorded_error_is_its_own_value_with_no_interval():
    """Nothing is picked from one candidate, so its value is known; its error is not, so no interval and no bound is said."""
    e = _one_group(_protocol(), [_cell({"temperature": 300}, {"peak_yield": _metric([7.5])})])
    assert (e["how"], e["value"], e["low"], e["high"]) == ("no_interval", 7.5, None, None) and "bound" not in e
    assert extremes.says(e, "peak_yield") == (
        "`peak_yield` 7.5 (no interval: no error above 0 is recorded for it): one candidate, no selection, at temperature=300 (run 0)")
    # an error of 0 of a metric not declared exact is no recorded error either
    zero = {"peak_yield": _metric([7.5]), "peak_yield_error": _metric([0.0])}
    assert _one_group(_protocol(), [_cell({"temperature": 300}, zero)])["how"] == "no_interval"


def test_no_value_is_picked_between_settings_whose_errors_are_not_recorded():
    cells = [_cell({"temperature": t}, {"peak_yield": _metric([v])}) for t, v in ((300, 7.5), (350, 7.6))]
    entry = extremes.compute({"cells": cells}, _protocol())["peak_yield"]
    assert [g["how"] for g in entry["groups"].values()] == ["no_interval", "no_interval"]
    over = extremes.union(entry)
    assert over["how"] is None and over["value"] is None and len(over["unrecorded"]) == 2


def test_a_worked_out_zero_or_one_is_not_counted_as_runs():
    """A value the analysis worked out from a setting's runs together is no run: "1 in the one run" would be false."""
    plan = _protocol()
    plan["metrics"][0]["range"] = {"min": 0, "max": 1, "physical": True}
    value = {"peak_yield": {"values": [1.0], "trials": [0], "derived": True}}
    e = _one_group(plan, [_cell({"temperature": 300}, value)])
    assert e["how"] == "no_interval" and e["candidates"][0]["worked_out"] is True
    del value["peak_yield"]["derived"]
    assert _one_group(plan, [_cell({"temperature": 300}, value)])["how"] == "count"  # a run's own 0 or 1 is still a count


def test_draw_gives_a_value_with_no_recorded_error_as_a_plain_point_and_never_as_a_bound(tmp_path):
    def drawn(values, errors):
        """One run with no recorded error at 300; at 350 these runs and their errors."""
        at_350 = {"peak_yield": _metric(values), **({"peak_yield_error": _metric(errors)} if errors else {})}
        cells = [_cell({"temperature": 300}, {"peak_yield": _metric([1.0])}), _cell({"temperature": 350}, at_350)]
        (tmp_path / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
        ax = _Axes()
        extremes.draw(ax, "peak_yield", x="temperature", path=str(extremes.write(tmp_path / "trials.json", _protocol())))
        calls[:] = ax.calls
        return ax.calls[0]

    calls = []
    kind, xs, ys, kw = drawn([1.5], None)
    assert (kind, xs, ys, kw["marker"]) == ("plot", [300, 350], [1.0, 1.5], "o") and "at least" not in kw["label"]
    kind, xs, ys, kw = drawn([1.5], [0.1])  # beside a value with an interval: a point with no bar
    assert kind == "errorbar" and ys == [1.0, 1.5] and math.isnan(kw["yerr"][0][0]) and kw["yerr"][0][1] == pytest.approx(Z975 * 0.1)
    kind, xs, ys, kw = drawn([1.5, 1.4], [0.1, 0.1])  # on a line named "at least" it would claim a bound
    assert kind == "plot" and xs == [350] and "at least" in kw["label"]
    kind, xs, ys, kw = calls[1]  # so it stands beside the line, under a name of its own
    assert (kind, xs, ys, kw["linestyle"]) == ("plot", [300], [1.0], "none") and kw["label"].endswith("(no interval)")


def test_a_value_with_no_interval_says_that_it_is_a_mean_and_how_many_runs_gave_none():
    def words(**returned):
        return extremes.no_interval_words(_one_group(_protocol(), [_cell({"temperature": 300}, {k: _metric(v) for k, v in returned.items()})]))

    none = "no interval: no error above 0 is recorded for it"
    assert words(peak_yield=[7.5]) == words(peak_yield=[7.5], peak_yield_error=[0.0]) == none  # an error of 0 is recorded: not denied
    assert words(peak_yield=[7.0, 8.0, 9.0], peak_yield_design=[1, 1, 1]) == none + "; the mean of its 3 runs"
    assert words(peak_yield=[math.nan, None, 7.5]) == none + "; 2 of the 3 runs gave no value"


def test_a_worked_out_value_at_one_setting_takes_no_count_from_the_others():
    plan = _protocol()
    plan["metrics"][0]["range"] = {"min": 0, "max": 1, "physical": True}
    runs = _cell({"temperature": 300}, {"peak_yield": _metric([1.0, 1.0, 1.0])})
    for worked in (1.0, 0.5):
        other = _cell({"temperature": 350}, {"peak_yield": {"values": [worked], "trials": [0], "derived": True}})
        entry = extremes.compute({"cells": [runs, other]}, plan)["peak_yield"]
        first, second = entry["groups"].values()
        assert extremes.count_words(first) == "1 in all 3 runs, 3 candidates" and second["how"] == "no_interval"
        assert extremes.union(entry)["how"] is None  # "1 in all 4 runs" would count a value no run gave


def test_a_point_left_out_of_a_line_of_bounds_is_not_said_to_be_drawn_by_it():
    """The line draws the bound alone; reading the other setting as drawn said that the figure shows the starting design."""
    from core import results_by_setting as rbs

    plain = _cell({"temperature": 300}, {"peak_yield": _metric([5.0])})
    bound = _cell({"temperature": 350}, {"peak_yield": _metric([6.0, 6.1]), "peak_yield_error": _metric([0.1, 0.1])})
    for cell, at in ((plain, "start"), (bound, "best")):
        cell["design_from"] = {"at": at, "results": ["peak_yield"]}
    entry = extremes.compute({"cells": [plain, bound]}, _protocol())["peak_yield"]
    drawn = rbs._extreme_line_groups(entry, "peak_yield", "peak_yield (at least)")
    assert [g["how"] for g in drawn] == ["at_least"] and [w["at"] for w in rbs._winners(drawn)] == ["best"]
    beside = rbs._extreme_line_groups(entry, "peak_yield", "peak_yield (no interval)")
    assert [w["at"] for w in rbs._winners(beside)] == ["start"]  # the points beside the line are said to be drawn by theirs
    alone = extremes.compute({"cells": [plain]}, _protocol())["peak_yield"]  # a line of such points draws them
    assert [w["at"] for w in rbs._winners(rbs._extreme_line_groups(alone, "peak_yield", "peak_yield"))] == ["start"]


def test_the_table_says_which_row_has_no_number_of_runs():
    """One setting's runs give 0 or 1, another's value was worked out from them: not "each row gives how many runs gave it" alone."""
    from core import results_by_setting as rbs

    plan = _protocol()
    plan["metrics"][0]["range"] = {"min": 0, "max": 1, "physical": True}
    runs = _cell({"temperature": 300}, {"peak_yield": _metric([1.0, 1.0, 1.0])})
    other = _cell({"temperature": 350}, {"peak_yield": {"values": [0.5], "trials": [0], "derived": True}})
    for cells, said in (([runs, other], True), ([runs], False)):
        entry = extremes.compute({"cells": cells}, plan)["peak_yield"]
        table, _rows = rbs._extreme_table("peak_yield", entry, plan)
        assert ("a row with – under runs" in table.caption) is said and any(r[1] == "–" for r in table.rows) is said
