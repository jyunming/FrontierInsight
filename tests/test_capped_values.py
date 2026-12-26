"""A result the study's code holds at a limit it returns itself (core/capped_values.py): a value on the limit is a bound.

The study is a made-up cup of tea: ``cool_minutes`` is the time to cool to drinking temperature, which the code returns
as 60 when the tea has not cooled within an hour (a cap). No model is called."""

from __future__ import annotations

import copy

import pytest

from core import asked_tables as at
from core import capped_values as cap
from core import contract as _contract
from core import contract_parts as cp
from core import paper_values as pv
from core import results_by_setting as rbs
from core import trial_table as tt

CAPPED = {"max": 60, "why": "an hour without cooling is returned as 60"}
PROTOCOL = {
    "grid": {"cup": ["thin", "thick"], "room": [10, 20, 30]},
    "metrics": [{"id": "cool_minutes", "label": "Time to cool (min)", "capped_at": CAPPED},
                {"id": "start_temp", "label": "Start temperature"}],
    "labels": {"cup": "Cup", "room": "Room temperature (C)"},
}
PLAIN = {**PROTOCOL, "metrics": [{k: v for k, v in m.items() if k != "capped_at"} for m in PROTOCOL["metrics"]]}
TABLE = {"shows": ["cool_minutes"], "rows": ["cup"], "columns": "room"}


def _cell(cup: str, room: int, *values: float) -> dict:
    return {"cell": {"cup": cup, "room": room}, "metrics": {"cool_minutes": {"values": list(values)}, "start_temp": {"values": [90.0] * len(values)}}}


CELLS = [_cell("thin", 10, 21.5), _cell("thin", 20, 40.25), _cell("thin", 30, 60.0),
         _cell("thick", 10, 33.0), _cell("thick", 20, 59.9996), _cell("thick", 30, 60.0)]


def _records(protocol: dict = PROTOCOL, cells: list | None = None) -> pv.Records:
    return pv.from_cells(copy.deepcopy(cells or CELLS), protocol)


def test_a_value_is_at_its_limit_only_when_a_trial_equals_it() -> None:
    assert cap.limits(PROTOCOL, "cool_minutes") == {"max": 60.0}
    assert cap.limits(PROTOCOL, "start_temp") == {}
    assert cap.of_values(PROTOCOL, "cool_minutes", [21.5, 60.0]) == cap.AT_LEAST  # one trial of two on the cap
    assert cap.of_values(PROTOCOL, "cool_minutes", [59.9996]) == ""  # prints as 60.0, is not the cap
    assert cap.of_values(PROTOCOL, "start_temp", [60.0]) == ""
    assert cap.of_values(PLAIN, "cool_minutes", [60.0]) == ""  # the plan states no limit: nothing is guessed from the number
    floor = {"metrics": [{"id": "x", "capped_at": {"min": 0.5}}]}
    assert cap.of_values(floor, "x", [0.5, 2.0]) == cap.AT_MOST


def test_a_key_fills_a_value_on_the_cap_as_a_bound_and_others_as_before() -> None:
    rec = _records()
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=30}}", rec).text == "at least 60.00"
    assert pv.resolve("{{v:cool_minutes:mean_ci @ cup=thin, room=30}}", rec).text == "at least 60.00"
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=10}}", rec).text == "21.50"
    # 59.9996 prints as 60.00 but no trial gave the limit: it is a measured value
    assert pv.resolve("{{v:cool_minutes @ cup=thick, room=20}}", rec).text == "60.00"
    assert pv.resolve("{{v:cool_minutes:ci @ cup=thin, room=30}}", rec).hit is not None  # a bound has no interval


def test_the_same_record_without_the_typed_limit_prints_as_before() -> None:
    rec = _records(PLAIN)
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=30}}", rec).text == "60.00"


def test_a_mean_with_one_trial_on_the_cap_is_a_lower_bound() -> None:
    rec = _records(cells=[_cell("thin", 30, 50.0, 60.0), _cell("thin", 10, 20.0, 22.0)])
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=30}}", rec).text == "at least 55.00"
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=10}}", rec).text.startswith("21.")  # no cap reached: the usual value


def test_a_range_and_a_largest_value_over_settings_keep_the_bound() -> None:
    rec = _records()
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=each | range}}", rec).text == "21.50 to at least 60.00"
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=each | max}}", rec).text == "at least 60.00"
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=each | min}}", rec).text == "21.50"


def test_a_difference_with_a_bound_is_refused() -> None:
    rec = _records()
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=30 | diff start_temp}}", rec).hit is not None


def test_the_writer_is_told_what_a_bound_is() -> None:
    assert "at least X" in pv.writer_block(_records())
    assert "at least X" not in pv.writer_block(_records(PLAIN))


def test_a_declared_table_marks_a_cell_on_the_cap_and_says_so_in_its_caption() -> None:
    made, wrong, _shown = at.tables(_records(), {**PROTOCOL, "tables": [TABLE]})
    assert not wrong
    lines = made[0].split("\n")
    assert "≥ marks a value the study's code held at its limit of 60: the true value is at least that." in lines[0]
    assert lines[2:] == ["| Cup | 10 | 20 | 30 |", "|---|---:|---:|---:|", "| thin | 21.5 | 40.2 | \u2265 60.0 |",
                         "| thick | 33.0 | 60.0 | \u2265 60.0 |"]
    plain, _wrong, _shown = at.tables(_records(PLAIN), {**PLAIN, "tables": [TABLE]})
    assert "≥" not in plain[0] and "limit" not in plain[0]


def test_the_table_of_every_setting_marks_a_cell_on_the_cap() -> None:
    kinds = (set(), set())
    summarised = tt.summaries(CELLS, *kinds)
    built = rbs.build(summarised, PROTOCOL, {})
    table = next(t for t in built.tables if t.value == "cool_minutes")
    shown = [row[table.columns.index("cool_minutes")] for row in table.rows]
    assert shown.count("≥ 60") == 2 and "21.5" in shown
    assert "≥ marks a value the study's code held at its limit of 60" in table.caption
    assert [r.get("at_limit") for r in built.rows if r["value"] == "cool_minutes"].count(cap.AT_LEAST) == 2
    again = rbs.build(tt.summaries(CELLS, *kinds), PLAIN, {})
    assert not any("at_limit" in r for r in again.rows)
    assert not any("≥" in c for t in again.tables for row in t.rows for c in row)


def test_a_limit_a_cell_on_the_cap_could_be_beyond_is_not_shown_as_met() -> None:
    table = {"from": "smallest", "rows": ["cup"], "columns": "room",
             "conditions": [[{"metric": "cool_minutes", "at_most": 100}]]}
    protocol = {**PROTOCOL, "tables": [table]}
    made, _wrong, _shown = at.tables(_records(protocol=protocol), protocol)
    text = "\n".join(made)
    assert "counts as not meeting a limit the true value could be beyond" in text
    plain = {**PLAIN, "tables": [table]}
    made_plain, _w, _s = at.tables(_records(plain), plain)
    assert "counts as not meeting" not in "\n".join(made_plain)


def test_the_summary_keeps_the_smallest_and_largest_value() -> None:
    s = tt.summary([3.0, 1.0, 2.0])
    assert (s["low"], s["high"]) == (1.0, 3.0)
    pooled = rbs.pooled([tt.summary([1.0, 5.0]), tt.summary([0.5, 2.0])])
    assert (pooled["low"], pooled["high"]) == (0.5, 5.0)


# --- the plan's answer -----------------------------------------------------------------------------------------------


def _row(**over: object) -> dict:
    return {"role": "result", "depends_on": ["cup"], "returned": "each_run", "shape": "number", "bound": None, "capped": None, **over}


def _design() -> dict:
    return {"protocol": copy.deepcopy(PLAIN)}


@pytest.mark.parametrize("capped, said", [
    ({"max": 60, "why": "x"}, None),
    ({"min": 1, "why": "x"}, None),
    ({"min": 5, "max": 5}, "not below"),
    ({"why": "x"}, "gives `max`, `min` or both"),
    ({"max": "sixty"}, "finite numbers"),
    ("60", "must be a mapping"),
])
def test_the_answer_is_checked(capped: object, said: str | None) -> None:
    got = _contract.check_capped("cool_minutes", capped, _design())
    assert (not got) if said is None else any(said in g for g in got), got


def test_an_answer_with_a_limit_is_written_on_the_metric_and_none_writes_nothing() -> None:
    answer = {"cool_minutes": _row(capped=CAPPED), "start_temp": _row()}
    bad, problems = cp._roles_extras({}, answer, _design())
    assert not bad and not problems
    kept = cp._apply_role_extras(copy.deepcopy(PLAIN), answer, {}, bad)
    by_id = {m["id"]: m for m in kept["metrics"]}
    assert by_id["cool_minutes"]["capped_at"] == CAPPED and "capped_at" not in by_id["start_temp"]
    none = {"cool_minutes": _row(), "start_temp": _row()}
    assert cp._apply_role_extras(copy.deepcopy(PLAIN), none, {}, {}) == PLAIN  # the protocol and its hash stay as they were


def test_an_answer_that_cannot_be_used_is_asked_again_then_left_out_alone() -> None:
    answer = {"cool_minutes": _row(capped={"min": 9, "max": 3, "why": "x"}), "start_temp": _row()}
    bad, problems = cp._roles_extras({}, answer, _design())
    assert list(bad["capped"]) == ["cool_minutes"] and problems
    kept = cp._apply_role_extras(copy.deepcopy(PLAIN), answer, {}, bad)
    assert not any("capped_at" in m for m in kept["metrics"])
    assert any("did not give the limit" in n and "cool_minutes" in n for n in cp._left_out_note(bad))


def test_a_redrafted_plan_loses_the_limit_it_was_given_for_the_old_one() -> None:
    assert "capped_at" not in str(cp.without_answers({"protocol": copy.deepcopy(PROTOCOL)}))


def test_the_contract_reads_the_limit() -> None:
    design = {"protocol": {**copy.deepcopy(PROTOCOL), "form": "contract"}}
    results = {r.id: r for r in _contract.from_design(design).results}
    assert results["cool_minutes"].capped == CAPPED and results["start_temp"].capped is None


def test_a_value_held_at_its_limit_judges_a_reference_only_where_the_true_value_cannot_cross_back() -> None:
    assert cap.decides(cap.AT_LEAST, "bound", 50.0, 60.0)  # at least 60 is above "at most 50"
    assert not cap.decides(cap.AT_LEAST, "bound", 100.0, 60.0)  # at least 60 could still be above 100
    assert cap.decides(cap.AT_LEAST, "lower_bound", 50.0, 60.0)
    assert not cap.decides(cap.AT_LEAST, "value", 60.0, 60.0)  # "agrees" with a value is not known
    assert cap.decides(cap.AT_MOST, "lower_bound", 10.0, 0.0) and cap.decides(cap.AT_MOST, "bound", 10.0, 0.0)
    assert not cap.decides(cap.AT_MOST, "bound", -5.0, 0.0)


# --- every place that prints or counts a held value ---------------------------------------------------------------------


def _with_reference(formula: str, kind: str) -> dict:
    metrics = [({**m, "reference": {"formula": formula, "kind": kind}} if m["id"] == "cool_minutes" else m) for m in PROTOCOL["metrics"]]
    return {**PROTOCOL, "metrics": metrics}


def test_a_bound_keeps_its_words_inside_math() -> None:
    rec = _records()
    for key in ("cool_minutes @ cup=thin, room=30", "cool_minutes @ cup=thin, room=each | max"):
        v = pv.resolve("{{v:" + key + "}}", rec)
        assert v.bare == "60.00" and v.after == " (at least this value)"
        assert pv.span_text("$t = {{v:x}}$", [v]) == "$t = 60.00$ (at least this value)"
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=10}}", rec).after == ""  # a measured value has none


def test_count_where_does_not_count_a_mean_the_limit_cannot_place() -> None:
    rec = _records(_with_reference("80", "bound"))
    got = pv.resolve("{{v:cool_minutes @ cup=thin, room=each | count_where:within bound}}", rec)
    assert got.hit is not None and "limit" in got.hit.reason  # at least 60 may be above 80
    rec = _records(_with_reference("50", "bound"))
    assert pv.resolve("{{v:cool_minutes @ cup=thin, room=each | count_where:above bound}}", rec).hit is None  # at least 60 is above 50


def test_count_where_counts_a_held_mean_the_limit_places_without_the_interval_of_its_held_trials() -> None:
    # two trials, one at the limit: the mean is at least 55 and the interval of the two held trials reaches below 40,
    # but no true value can bring the mean under the limit, so it is above a reference of at most 40
    rec = _records(_with_reference("40", "bound"), [_cell("thin", 30, 50.0, 60.0)])
    got = pv.resolve("{{v:cool_minutes @ cup=thin, room=each | count_where:above bound}}", rec)
    assert got.hit is None and got.numbers == [1]


def test_a_comparison_with_the_reference_is_made_where_the_limit_decides_it() -> None:
    many = [_cell("thin", 30, 60.0, 60.0, 60.0)]
    rec = _records(_with_reference("50", "bound"), many)
    got = pv.resolve("{{v:cool_minutes @ cup=thin, room=30 | vs ref}}", rec)
    assert got.hit is None and "above" in got.text
    rec = _records(_with_reference("80", "bound"), many)
    got = pv.resolve("{{v:cool_minutes @ cup=thin, room=30 | vs ref}}", rec)
    assert got.hit is not None and "does not say how it compares" in got.hit.reason and "ran once" not in got.hit.reason
    # a value that is not at the limit is judged by its interval as before
    rec = _records(_with_reference("50", "bound"), [_cell("thin", 30, 20.0, 21.0, 22.0)])
    assert "below" in pv.resolve("{{v:cool_minutes @ cup=thin, room=30 | vs ref}}", rec).text


def test_a_caption_names_each_results_own_limit() -> None:
    protocol = {"metrics": [{"id": "ratio", "capped_at": {"max": 10}}, {"id": "wait", "capped_at": {"max": 50}}]}
    text = cap.caption(protocol, {("ratio", cap.AT_LEAST), ("wait", cap.AT_LEAST)}, lambda m: m.upper())
    assert "(RATIO: 10, WAIT: 50)" in text and "at least that" in text
    assert "of 50:" in cap.caption(protocol, {("wait", cap.AT_LEAST)})  # the first result with a limit is not the one named
    assert cap.caption(protocol, set()) == ""


def test_a_table_with_two_capped_results_names_both_limits() -> None:
    protocol = {**PROTOCOL, "metrics": [*PROTOCOL["metrics"], {"id": "wait", "capped_at": {"max": 50}}]}
    cells = [{"cell": {"cup": c, "room": 10}, "metrics": {"cool_minutes": {"values": [60.0]}, "wait": {"values": [50.0]}}} for c in ("thin", "thick")]
    table = {"shows": ["cool_minutes", "wait"], "rows": ["cup"], "columns": "results", "at": {"room": 10}}
    made, wrong, _shown = at.tables(pv.from_cells(cells, protocol), {**protocol, "tables": [table]})
    assert not wrong and "60" in made[0] and "50" in made[0].split("\n")[0]


def test_the_spread_of_a_result_with_a_trial_at_the_limit_is_not_given() -> None:
    rec = _records(cells=[_cell("thin", 30, 50.0, 60.0), _cell("thin", 10, 20.0, 22.0)])
    for form in ("sd", "sd_ci", "se"):
        got = pv.resolve("{{v:cool_minutes:" + form + " @ cup=thin, room=30}}", rec)
        assert got.hit is not None and "spread" in got.hit.reason, form
    assert pv.resolve("{{v:cool_minutes:sd @ cup=thin, room=10}}", rec).hit is None  # no trial at the limit there


def test_the_table_of_every_setting_gives_no_spread_for_a_cell_at_the_limit() -> None:
    cells = [_cell("thin", 30, 50.0, 60.0), _cell("thin", 10, 20.0, 22.0)]
    built = rbs.build(tt.summaries(cells, set(), set()), PROTOCOL, {})
    table = next(t for t in built.tables if t.value == "cool_minutes")
    sd = [row[table.columns.index("SD")] for row in table.rows]
    assert "–" in sd and "No SD is given" in table.caption
    assert [r["sd"] for r in built.rows if r["value"] == "cool_minutes"].count(None) == 1


def test_a_trend_or_comparison_over_a_held_result_is_refused() -> None:
    rec = _records()
    got = pv.resolve("{{v:comparison:cool_minutes mean vs start_temp mean @ cup=thin, room=each}}", rec)
    assert got.hit is not None and "limit" in got.hit.reason


def test_a_value_compared_with_a_held_value_is_refused() -> None:
    rec = _records()
    got = pv.resolve("{{v:start_temp @ cup=thin, room=30 | ratio cool_minutes}}", rec)
    assert got.hit is not None
