"""A result that by the plan only the first trials of a setting measure (a costly sweep): the other trials say so in the fixed
words (core/paper_values.py NOT_MEASURED). core/trial_checks.py does not count them as trials that ran and gave no number,
neither for the estimate of a known true value nor for a result. A trial that was to measure it and gave nothing still
counts, also when it uses the fixed words between trials that did measure it. Made-up settings, no model."""

from __future__ import annotations

from core import trial_checks as tc
from core.paper_values import NOT_MEASURED

NAN = float("nan")
TRUE = 2.0
N = 100


def _cell(measured: list[int], why: dict[str, int], half: float = 0.05) -> dict:
    est = [TRUE + 0.01 * ((i % 7) - 3) if i in set(measured) else NAN for i in range(N)]

    def rec(values: list[float]) -> dict:
        return {"values": values, "trials": list(range(N)), "count": N, "why_missing": dict(why)}

    return {"key": "s=1", "cell": {"s": 1}, "planned": N, "failed": 0,
            "metrics": {"rate_hat": rec(est), "rate_lo": rec([e - half for e in est]), "rate_hi": rec([e + half for e in est]),
                        "share": {"values": [1.0] * N, "trials": list(range(N)), "count": N}}}


KNOWN = {"metrics": [{"id": "rate", "estimand": "rate", "kind": "mean", "unit": "one trial", "label": "Recovered rate",
                      "known_value": {"true_value": TRUE, "estimate": "rate_hat", "interval": ["rate_lo", "rate_hi"],
                                      "level": 0.95}}]}
RESULT = {"metrics": [{"id": "rate_hat", "estimand": "rate", "kind": "mean", "unit": "one trial"}]}


def _empty(cell: dict) -> tc.Quantity | None:
    return next((q for q in tc.calibration([cell], KNOWN).quantities if q.kind == "no_estimate"), None)


def test_a_known_value_only_the_first_trials_estimate_is_judged_over_those() -> None:
    cell = _cell(list(range(30)), {NOT_MEASURED: 70})
    assert _empty(cell) is None
    cal = tc.calibration([cell], KNOWN)
    cover = next(q for q in cal.quantities if q.kind == "coverage")
    assert [(s.value, s.n) for s in cover.settings] == [(1.0, 30)] and not cover.fault
    assert not cal.counted_as_misses  # nor are the 70 misses in the count over every trial
    assert tc.judge([cell], KNOWN, None, {}, repairs_left=False).action == tc.OK


def test_the_last_trials_may_be_the_ones_that_measure_it() -> None:
    assert _empty(_cell(list(range(70, 100)), {NOT_MEASURED: 70})) is None


def test_a_result_only_the_first_trials_measure_is_not_said_to_have_no_number() -> None:
    assert tc.undefined([_cell(list(range(30)), {NOT_MEASURED: 70})], RESULT) == []


def test_trials_that_failed_to_give_the_estimate_still_count() -> None:
    cell = _cell(list(range(30)), {"the fit did not converge": 70})
    empty = _empty(cell)
    assert empty is not None and empty.gross
    [said] = tc.undefined([cell], RESULT)
    assert (said.trials, said.ran) == (70, N)


def test_the_words_hide_no_failure_between_the_trials_that_measured_it() -> None:
    cell = _cell(list(range(0, N, 3)), {NOT_MEASURED: N - len(range(0, N, 3))})
    empty = _empty(cell)
    assert empty is not None and empty.gross
    assert tc.undefined([cell], RESULT)


def test_failures_among_the_trials_that_were_to_measure_it_are_counted_over_those() -> None:
    few = _empty(_cell([i for i in range(30) if i != 7], {NOT_MEASURED: 70, "the fit did not converge": 1}))
    assert few is not None and not few.fault and [(round(s.value, 3), s.n) for s in few.settings] == [(0.033, 30)]
    most = _empty(_cell(list(range(12)), {NOT_MEASURED: 70, "the fit did not converge": 18}))
    assert most is not None and most.gross and [(s.value, s.n) for s in most.settings] == [(0.6, 30)]


def test_a_setting_where_every_trial_that_was_to_measure_it_failed_counts_those() -> None:
    cell = _cell([], {NOT_MEASURED: 70, "the fit did not converge": 30})
    empty = _empty(cell)
    assert empty is not None and empty.gross and [(s.value, s.n) for s in empty.settings] == [(1.0, 30)]
    [said] = tc.undefined([cell], RESULT)
    assert (said.trials, said.ran) == (30, 30)


def test_a_part_of_the_study_that_does_not_measure_it_is_passed_over() -> None:
    other = {**_cell([], {NOT_MEASURED: N}), "key": "s=2", "cell": {"s": 2}}
    cells = [_cell(list(range(N)), {}), other]
    assert not any(q.kind == "no_estimate" or q.fault for q in tc.calibration(cells, KNOWN).quantities)
    assert tc.undefined(cells, RESULT) == []


def test_a_result_no_trial_of_the_study_measured_is_still_said() -> None:
    cell = _cell([], {NOT_MEASURED: N})
    empty = _empty(cell)
    assert empty is not None and empty.gross
    [said] = tc.undefined([cell], RESULT)
    assert said.all
