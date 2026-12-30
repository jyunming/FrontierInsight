"""A mean over the named alternatives a study compares is the result of none of them, whatever the numbers and however few
trials one of them has: FI refuses it wherever a value is measured, offers no such key, and says which keys fill instead."""

from __future__ import annotations

import pytest

from core import asked_results, paper_values as pv


def _cell(where: dict, **metrics: list[float]) -> dict:
    n = len(next(iter(metrics.values())))
    return {"cell": where, "key": ",".join(f"{k}={v}" for k, v in where.items()), "planned": n, "ok": n, "failed": 0,
            "metrics": {k: {"values": v} for k, v in metrics.items()}}


def _bakery(steam: int = 12) -> pv.Records:
    """A loaf that rises (1) or not (0), baked 40 times at each oven size by the test oven and worked out once by a formula that
    calls every loaf risen: the formula's 2 values hardly move a mean over both."""
    cells = []
    for size in (1, 2):
        cells.append(_cell({"size": size, "way": "baked"}, risen=[1.0] * steam + [0.0] * (40 - steam), limit=[0.5] * 40))
        cells.append(_cell({"size": size, "way": "formula"}, risen=[1.0], limit=[0.5]))
    return pv.from_cells(cells)


@pytest.fixture()
def bakery() -> pv.Records:
    return _bakery()


def test_a_share_over_two_methods_is_refused_though_one_has_too_few_trials_to_move_it(bakery):
    got = pv.resolve("risen:mean_ci @ size=all, way=all", bakery)
    assert not got.filled
    assert "risen is 0.3000 at way = baked, 1.000 at way = formula" in got.hit.reason
    assert "the result of none of them" in got.hit.fact_text()
    kept = pv.resolve("risen:mean_ci @ size=all, way=baked", bakery)  # a mean over the swept size of one method stays
    assert kept.filled and "80 trials" in kept.text and kept.text.startswith("0.30 (")


def test_every_way_to_read_that_mean_is_refused(bakery):
    for key in ("risen @ size=1, way=all | %", "risen:ci @ size=1, way=all", "risen:pm @ size=1, way=all",
                "risen @ size=each, way=all | range", "risen @ size=each, way=all | max", "risen @ size=1, way=all | ratio limit",
                "risen @ size=each, way=all | vs limit", "risen @ size=1, way=baked | diff @ size=1, way=all"):
        got = pv.resolve(key, bakery)
        assert not got.filled and "the result of none of them" in got.hit.reason, key
    got = pv.fill_values("{{v:risen:count @ size=1, way=all}}", bakery)[1][0]  # "13 of 41" is the same share
    assert not got.filled and "{{v:risen:count @ size=1, way=baked}} (reads: 12 of 40)" in got.hit.reason
    assert pv.resolve("risen:count @ size=all, way=baked", bakery).text == "24 of 80"
    assert pv.resolve("risen:n @ size=1, way=all", bakery).text == "41"  # how many trials ran is a count, not a mean


def test_the_writer_is_given_keys_that_fill(bakery):
    text, values = pv.fill_values("Across oven sizes {{v:risen:mean_ci @ size=all, way=all}} of the loaves rose.", bakery)
    assert pv.NOT_RECORDED in text
    reason = values[0].hit.reason
    assert "{{v:risen:mean_ci @ size=all, way=baked}} (reads: 0.30 (" in reason
    assert "{{v:risen @ size=all, way=each | range}} (reads: 0.3000 to 1.000)" in reason
    for key in pv._PLACEHOLDER.findall(reason):
        assert pv.resolve(key, bakery).filled, key


def test_the_keys_put_in_its_place_keep_the_rest_of_the_key(bakery):
    _text, values = pv.fill_values("{{v:risen @ size=1, way=all | ratio limit}} and {{v:risen @ size=1, way=all | %}}", bakery)
    assert "{{v:risen @ size=1, way=baked | ratio limit}} (reads: 0.600)" in values[0].hit.reason
    assert "{{v:risen @ size=1, way=each | ratio limit | range}}" in values[0].hit.reason
    assert "{{v:risen @ size=1, way=each | range | %}} (reads: 30.00% to 100.0%)" in values[1].hit.reason


def test_a_swept_number_that_is_refused_gets_keys_that_fill_too():
    rec = pv.from_cells([_cell({"heat": h}, crust=[v, v + 0.1, v - 0.1]) for h, v in ((180, 1.0), (220, 5.0))])
    _text, values = pv.fill_values("{{v:crust:mean_ci @ heat=all}}", rec)
    assert "crust changes with heat" in values[0].hit.reason
    assert "{{v:crust @ heat=each | range}} (reads: 1.000 to 5.000)" in values[0].hit.reason


def test_a_value_that_reads_the_same_at_each_alternative_stays_without_a_common_interval(bakery):
    assert pv.resolve("limit @ size=all, way=all", bakery).text == "0.5000"
    assert pv.resolve("limit:mean_ci @ size=1, way=all", bakery).filled  # one number in every trial has no interval to widen
    never = pv.from_cells([_cell({"way": w}, burnt=[0.0] * n) for w, n in (("baked", 40), ("formula", 1))],
                          {"metrics": [{"id": "burnt", "kind": "proportion"}]})
    assert pv.resolve("burnt:mean_ci @ way=all", never).text == "0 (the same in all 41 trials)"
    half = pv.from_cells([_cell({"way": w}, burnt=[0.0, 1.0] * n) for w, n in (("baked", 20), ("formula", 5))])
    assert pv.resolve("burnt @ way=all", half).filled
    got = pv.resolve("burnt:mean_ci @ way=all", half)
    assert not got.filled and "burnt is 0.5000 at each way" in got.hit.reason and "have no common interval" in got.hit.reason


def test_the_keys_put_in_its_place_name_only_values_that_ran_there():
    cells = [_cell({"size": 1, "way": w}, risen=[r]) for w, r in (("baked", 0.2), ("formula", 0.9))]
    cells += [_cell({"size": 2, "way": w}, risen=[0.5]) for w in ("steamed", "fried", "grilled")]
    _text, values = pv.fill_values("{{v:risen @ size=1, way=all}}", pv.from_cells(cells))
    keys = pv._PLACEHOLDER.findall(values[0].hit.reason)
    assert "risen @ size=1, way=baked" in keys and "risen @ size=1, way=formula" in keys and not any("fried" in k for k in keys)


def test_numbers_and_text_that_is_a_number_are_not_names():
    for a, b in ((1, 2), ("1", "2.5"), (None, 2)):
        rec = pv.from_cells([_cell({"x": a}, risen=[0.0, 1.0, 1.0]), _cell({"x": b}, risen=[1.0, 0.0, 0.0])])
        assert not rec.names_alternatives("x") and pv.resolve("risen @ x=all", rec).filled, (a, b)
    switched = pv.from_cells([_cell({"x": v}, risen=[0.0, 1.0, 1.0]) for v in (True, False)])
    assert switched.names_alternatives("x")


def test_the_list_offers_no_mean_over_the_alternatives_and_offers_each_ones_own(bakery):
    offered = pv.sheet(bakery)
    risen = [ln for ln in offered.splitlines() if ln.startswith("- {{v:risen")]
    assert risen and not any("way=all" in ln.split("}}")[0] for ln in risen)
    assert any("size=all, way=baked}} -> 0.30 (" in ln for ln in risen)
    assert "size=all, way=all}} -> 0.5000" in offered  # the same limit for both


def test_the_table_of_asked_results_has_a_row_for_each_alternative():
    rec = pv.from_cells([_cell({"way": w}, risen=v) for w, v in (("baked", [1.0] * 12 + [0.0] * 28), ("formula", [1.0]))])
    table = asked_results.table(rec, [{"name": "share of loaves that rise", "metric": "risen"}], None)
    assert "way=baked" in table and "way=formula" in table and "way=all" not in table


def test_one_name_beside_a_run_without_it_or_beside_numbers_is_a_choice_too():
    for a, b in ((None, "steamed"), (0.5, "by eye")):
        rec = pv.from_cells([_cell({"cover": a}, risen=[1.0] * 120 + [0.0] * 180), _cell({"cover": b}, risen=[1.0])])
        _text, values = pv.fill_values("{{v:risen:mean_ci @ cover=all}}", rec)
        assert values[0].hit and "risen is 0.4000 at " in values[0].hit.reason, (a, b)  # 0.402 over 301 trials before
        assert "300 trials" in values[0].hit.reason


def test_a_correlation_or_a_standard_error_is_judged_by_its_own_value_at_each_alternative():
    up, down = [0.0, 1.0, 2.0, 3.0, 1.0, 3.0], [3.0, 2.0, 1.0, 0.0, 2.0, 1.0]
    rise = [0.0, 1.0, 2.0, 3.0, 1.5, 2.2]
    rec = pv.from_cells([_cell({"way": w}, rise=rise, crumb=c) for w, c in (("baked", up), ("fried", down))])
    assert pv.resolve("rise @ way=all", rec).filled  # the mean is the same for both
    _text, values = pv.fill_values("{{v:rise:corr:crumb @ way=all}} {{v:rise:corr_ci:crumb @ way=all}} {{v:rise:se @ way=all}}", rec)
    corr, with_interval, se = (v.hit.reason for v in values)
    assert "the correlation of rise is 0." in corr and "a correlation over them is the result of none of them" in corr
    assert "{{v:rise:corr:crumb @ way=each | range}}" in with_interval  # never the range of the mean
    assert "no common interval" in se  # equal at both, yet not the one of twelve repeats


def test_a_correlation_of_pairs_on_one_line_has_no_interval_and_ends_no_draft():
    rec = pv.from_cells([_cell({"way": w}, rise=[0.0, 1.0, 2.0, 3.0], crumb=c)
                         for w, c in (("baked", [0.0, 1.0, 2.0, 3.0]), ("fried", [3.0, 2.0, 1.0, 0.0]))])
    text, values = pv.fill_values("{{v:rise:corr_ci:crumb @ way=baked}} {{v:rise:corr_ci:crumb @ way=all}}", rec)
    assert not any(v.filled for v in values) and "lie on one line" in values[0].hit.reason


def test_a_refusal_always_says_what_to_do_and_a_reader_is_told_only_the_fact(bakery):
    # both sides average over the ways: no single value put in one place mends it, so the words must
    got = pv.fill_values("{{v:risen @ size=1, way=all | rel_diff @ size=2, way=all}}", bakery)[1][0]
    assert "name one value of way, or mark it =each" in got.hit.reason
    inside = pv.fill_values("{{v:risen @ size=each, way=all | range}}", bakery)[1][0]
    assert "Put in its place: " in inside.hit.reason
    assert inside.hit.fact_text().endswith("the result of none of them") and "{{" not in inside.hit.fact_text()


def test_the_value_all_alternatives_share_is_offered_without_its_interval_first():
    half = pv.from_cells([_cell({"way": w}, burnt=[0.0, 1.0] * n) for w, n in (("baked", 20), ("formula", 5))])
    got = pv.fill_values("{{v:burnt:mean_ci @ way=all}}", half)[1][0]
    assert "Put in its place: {{v:burnt @ way=all}} (reads: 0.5000)" in got.hit.reason


def test_a_correlation_equal_at_each_alternative_is_not_the_one_of_their_trials_together():
    """Two ovens where a hotter loaf rises more, one far hotter and lower: 1.000 in each, and close to -1 together."""
    rec = pv.from_cells([_cell({"way": "baked"}, rise=[0.0, 1.0, 2.0, 3.0], crumb=[100.0, 101.0, 102.0, 103.0]),
                         _cell({"way": "fried"}, rise=[100.0, 101.0, 102.0, 103.0], crumb=[0.0, 1.0, 2.0, 3.0])])
    got = pv.resolve("rise:corr:crumb @ way=all", rec)
    assert not got.filled and "is 1.000 at each way, and -0.99" in got.hit.reason
    assert pv.resolve("rise:corr:crumb @ way=baked", rec).text.startswith("1.000")
    one_line = pv.from_cells([_cell({"way": w}, rise=[0.0, 1.0, 2.0, 3.0], crumb=[5.0, 6.0, 7.0, 8.0]) for w in ("baked", "fried")])
    assert pv.resolve("rise:corr:crumb @ way=all", one_line).filled
