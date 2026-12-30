"""The paper's *Best design found* section says a searched value for what it is (core/best_design_report.py).

Each compared alternative's value in the list, and the best design's value at the search's settings, is the largest (or
smallest) of that search's evaluations at its own settings. With noise in them the pick sits above (or below) its design's
own value. The section says so on the value itself, gives one evaluation's error when FI recorded it, and says whether FI's
check evaluated that same design again. It reads FI's fact of the pick from the search's record, or, for a record written
before FI kept it, from the search's ledger when that ledger is the one the record names (its hash). A value FI knows is
exact, picked among one value, or with an error too small to move the printed digits is printed as before. Neutral made-up
topics: cups and mugs, their yield.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from core import best_design_report as report

WORDS = "the largest of 20 evaluations at the search's settings, which can sit above its design's own value"
AGAIN_FINER = "evaluated again at finer settings by the check (see its rows)"


def _fact(**kw: Any) -> dict[str, Any]:
    return {"among": 20, "scan": 0, "of": 20, "distinct": 14, "error": 0.04, "evaluation": 7, **kw}


def _record(cup: dict | None = None, mug: dict | None = None, *, entry: str | None = "run_trial",
            direction: str = "maximise", winner: dict | None = None) -> dict[str, Any]:
    cup_fact = _fact() if cup is None else cup
    mug_fact = _fact(error=None, evaluation=27) if mug is None else mug
    best = {"design": {"a": 1.5}, "objective": 10.5, "level": {"shape": "cup"}, "evaluation": 7}
    if winner is not False:
        best["picked"] = winner or _fact(among=40, of=40, distinct=30)
    if cup_fact is False:
        cup_best = {"design": {"a": 1.5}, "objective": 10.5, "evaluation": 7}
    else:
        cup_best = {"design": {"a": 1.5}, "objective": 10.5, "evaluation": 7, "picked": cup_fact}
    mug_best = {"design": {"a": 1.2}, "objective": 10.2, "evaluation": 27}
    if mug_fact is not False:
        mug_best["picked"] = mug_fact
    rec = {
        "objective": {"quantity": "yield", "unit": "kg", "direction": direction},
        "baseline": {"design": {"a": 1.0}, "objective": 10.0},
        "best": best,
        "improvement": {"value": 0.5},
        "evaluations": {"search": 40, "budget": 100, "stopped_because": "converged"},
        "method": {"requested": "bounded_local", "used": "bounded_local", "why": ""},
        "compared": {"levels": [
            {"level": {"shape": "cup"}, "best": cup_best, "evaluations": 20},
            {"level": {"shape": "mug"}, "best": mug_best, "evaluations": 20}]},
    }
    if entry:
        rec["entry"] = entry
    return rec


def _plain() -> dict[str, Any]:
    """The record as an older FI wrote it, with no fact of the pick and no entry: printed as before."""
    return _record(cup=False, mug=False, winner=False, entry=None)


def _checked(named: bool = True, design: dict | None = None, **extra: Any) -> dict[str, Any]:
    """FI's check, which evaluated the search's pick (a = 1.5) again."""
    return {"verdict": "verified", "passed": True, "says": "Checked.",
            "settings": {"named": named, "levels": [{"mesh": 0.25}, {"mesh": 0.125}]},
            "best": {"design": design or {"a": 1.5}, "objective": {"search": 10.5, "check": [10.42, 10.41]},
                     "status": ["ok", "ok"], "replaces_search_best": False},
            "baseline": {"design": {"a": 1.0}, "objective": {"search": 10.0, "check": [10.0, 10.0]}},
            "improvement": {"value": 0.41}, "checks": {}, **extra}


def _section(monkeypatch, best: dict, check: dict | None = None, root: Path = Path(".")) -> str:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": best, "optimum_check": check})
    return report.section(root)


def _line(text: str, shape: str) -> str:
    return next(x for x in text.splitlines() if x.startswith(f"- shape = {shape}"))


def test_each_picked_value_says_it_is_a_pick_with_one_evaluations_error(monkeypatch) -> None:
    text = _section(monkeypatch, _record())
    cup = _line(text, "cup")
    assert cup == (f"- shape = cup (the best design found is here): yield = 10.5 kg ({WORDS}; one evaluation's standard "
                   "error 0.04 kg; not evaluated again) at a = 1.5."), cup
    assert "±" not in cup and "interval" not in cup


def test_no_error_and_a_zero_error_are_said_as_they_are(monkeypatch) -> None:
    text = _section(monkeypatch, _record())
    assert _line(text, "mug") == (f"- shape = mug: yield = 10.2 kg ({WORDS}; its error was not recorded; not evaluated "
                                  "again) at a = 1.2.")
    zero = _section(monkeypatch, _record(mug=_fact(error=0.0)))
    assert (f"yield = 10.2 kg ({WORDS}; its error was returned as 0, but the objective is not declared exact; not "
            "evaluated again)") in _line(zero, "mug")


def test_evaluated_again_follows_the_checks_own_record(monkeypatch) -> None:
    finer = _section(monkeypatch, _record(), _checked())
    assert f"({WORDS}; one evaluation's standard error 0.04 kg; {AGAIN_FINER})" in _line(finer, "cup")
    same = _section(monkeypatch, _record(), _checked(named=False))
    assert "evaluated again at the same settings by the check)" in _line(same, "cup")
    # the check holds no number for that design: not evaluated again
    other = _checked()
    other["best"]["objective"]["check"] = []
    assert "; not evaluated again)" in _line(_section(monkeypatch, _record(), other), "cup")
    # an alternative the check evaluated again at its own best design: no row of it is printed, so the check's own value
    # is said on its line, with the level it has
    against = {"checked": True, "against": [{"level": {"shape": "mug"}, "design": {"a": 1.2},
                                             "objective": {"search": 10.2, "check": [10.1, 10.12]}}]}
    alt = _section(monkeypatch, _record(), _checked(alternatives=against))
    assert "its error was not recorded; evaluated again by the check: 10.12 kg at the finest settings)" in _line(alt, "mug")
    assert "see its rows" not in _line(alt, "mug")
    moved = {"checked": True, "against": [{**against["against"][0], "design": {"a": 1.3}}]}
    assert "; not evaluated again)" in _line(_section(monkeypatch, _record(), _checked(alternatives=moved)), "mug")
    # no value at the finest settings: the value it has, at the level it has
    failed = {"checked": True, "against": [{**against["against"][0], "objective": {"search": 10.2, "check": [10.1, None]}}]}
    assert ("; evaluated again by the check: 10.1 kg at the first finer settings only)"
            in _line(_section(monkeypatch, _record(), _checked(alternatives=failed)), "mug"))


def test_the_searchs_pick_the_check_did_not_report_gets_the_checks_own_value_on_its_line(monkeypatch) -> None:
    """FI's check reported another design: the table's rows are that design's. The check evaluated the search's own pick
    too (its candidates' entry of that design), so the pick's line says that value, at the level it has, never "(see its
    rows)"; only a check that holds no value of the pick makes it "not evaluated again"."""
    kept = _checked(design={"a": 1.4})
    kept["best"]["replaces_search_best"] = True
    kept["candidates"] = [{"design": {"a": 1.5}, "objective": {"search": 10.5, "check": [10.3, 10.31]},
                           "status": ["ok", "ok"]}]
    text = _section(monkeypatch, _record(), kept)
    line = _line(text, "cup")
    assert line.startswith("- shape = cup (the design reported is from here):")
    assert ("the search's own best here gave 10.5 kg (" + WORDS + "; one evaluation's standard error 0.04 kg; evaluated "
            "again by the check: 10.31 kg at the finest settings)") in line
    assert "see its rows" not in text
    kept["candidates"][0]["objective"]["check"] = [10.3, None]
    assert ("; evaluated again by the check: 10.3 kg at the first finer settings only)"
            in _line(_section(monkeypatch, _record(), kept), "cup"))
    kept["candidates"] = []
    assert "; not evaluated again)" in _line(_section(monkeypatch, _record(), kept), "cup")
    same = _checked(named=False, design={"a": 1.4})
    same["best"]["replaces_search_best"] = True
    same["candidates"] = [{"design": {"a": 1.5}, "objective": {"search": 10.5, "check": [10.33]}, "status": ["ok"]}]
    assert ("; evaluated again by the check: 10.33 kg at the same settings)"
            in _line(_section(monkeypatch, _record(), same), "cup"))


NO_VALUE_NOTE = ("yield of the best design at the search's settings (and so the improvement there): the largest of 40 "
                 "evaluations at the search's settings, which can sit above its design's own value; one evaluation's "
                 "standard error 0.04 kg; ")


def test_with_no_design_reported_by_the_check_the_pick_is_said_with_the_value_the_check_holds(monkeypatch) -> None:
    """The check reported no design (its ``best`` is empty), so the table prints no row of the check. When the check holds a
    value of the pick (its candidates' entry) the pick's line says it; the note under the table and the person's one line
    say the pick only when the check holds no value of it (or, the note, when no line of a list says that value)."""
    none = _checked()
    none.update(best=None, improvement=None, verdict="unverified", passed=False)
    none["candidates"] = [{"design": {"a": 1.5}, "objective": {"search": 10.5, "check": [10.3, 10.2]},
                           "status": ["ok", "ok"]}]
    text = _section(monkeypatch, _record(), none)
    assert "see its rows" not in text
    assert "; evaluated again by the check: 10.2 kg at the finest settings)" in _line(text, "cup")
    assert NO_VALUE_NOTE not in text
    # the person's one line says the pick with the same words and the check's own value of it
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _record(), "optimum_check": none})
    assert ("(the best design's yield: the largest of 40 evaluations at the search's settings, which can sit above its "
            "design's own value; one evaluation's standard error 0.04 kg; evaluated again by the check: 10.2 kg at the "
            "finest settings)") in report.summary_line(Path("."))
    # one search, no list: the note under the table says the value the check holds
    alone = _record()
    del alone["compared"]
    assert (NO_VALUE_NOTE + "evaluated again by the check: 10.2 kg at the finest settings.") in _section(
        monkeypatch, alone, none)
    # the check holds no value of the pick: the note and the one line say so
    none["candidates"] = []
    text = _section(monkeypatch, _record(), none)
    assert "; not evaluated again)" in _line(text, "cup")
    assert (NO_VALUE_NOTE + "not evaluated again.") in text
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _record(), "optimum_check": none})
    assert "(the best design's yield: the largest of 40 evaluations" in report.summary_line(Path("."))
    assert "; not evaluated again)" in report.summary_line(Path("."))


def _baseline_pick() -> dict[str, Any]:
    """Nothing beat the baseline: the search's pick is the baseline design (a = 1.0)."""
    rec = _record()
    rec["best"].update(design={"a": 1.0}, objective=10.0)
    rec["improvement"] = {"value": 0.0}
    rec["compared"]["levels"][0]["best"].update(design={"a": 1.0}, objective=10.0)
    return rec


def test_a_pick_that_is_the_baseline_reads_the_checks_baseline_value(monkeypatch) -> None:
    """The check evaluates the baseline on its own (never among its candidates): when the search's pick is the baseline
    design, its line and the one line give the check's baseline value, never "not evaluated again"."""
    none = _checked()
    none.update(best=None, improvement=None, verdict="unverified", passed=False)
    none["baseline"] = {"design": {"a": 1.0}, "objective": {"search": 10.0, "check": [9.8, 9.7]}}
    text = _section(monkeypatch, _baseline_pick(), none)
    assert "; evaluated again by the check: 9.7 kg at the finest settings)" in _line(text, "cup")
    assert "not evaluated again" not in _line(text, "cup")
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _baseline_pick(), "optimum_check": none})
    assert "; evaluated again by the check: 9.7 kg at the finest settings)" in report.summary_line(Path("."))
    # the check reported another design: the pick's line in the list gives the baseline's value too
    other = _checked(design={"a": 1.4})
    other["best"]["replaces_search_best"] = True
    other["baseline"] = {"design": {"a": 1.0}, "objective": {"search": 10.0, "check": [9.8, 9.7]}}
    other["candidates"] = [{"design": {"a": 1.4}, "objective": {"search": 9.9, "check": [10.42, 10.41]}}]
    line = _line(_section(monkeypatch, _baseline_pick(), other), "cup")
    assert "the search's own best here gave 10 kg (" in line
    assert "; evaluated again by the check: 9.7 kg at the finest settings)" in line


def test_the_sentence_on_the_list_as_a_whole_is_gone(monkeypatch) -> None:
    kept = _checked(design={"a": 1.25})
    kept["best"]["replaces_search_best"] = True
    text = _section(monkeypatch, _record(), kept)
    assert "The values in this list are at the search's settings" not in text
    line = _line(text, "cup")
    assert line.startswith("- shape = cup (the design reported is from here): yield = 10.5 kg at the design reported")
    assert (f"the search's own best here gave 10.5 kg ({WORDS}; one evaluation's standard error 0.04 kg; not evaluated "
            "again).") in line


LIST_NOTE = ("The values in this list are at the search's settings; FI's check of the best design at finer settings looked "
             "only at the designs of shape = cup.")


def test_the_sentence_on_the_list_stays_when_a_line_has_no_words_of_its_own(monkeypatch) -> None:
    """FI's check reported another design and did not compare the alternatives: a line the new words do not cover (here a
    study with no randomness whose code returned no error) keeps the note it had before, that its value is at the search's
    settings and the check did not look at it."""
    kept = _checked(design={"a": 1.25})
    kept["best"]["replaces_search_best"] = True
    bare = _record(entry="run_cell", cup=_fact(error=None), mug=_fact(error=None))
    text = _section(monkeypatch, bare, kept)
    assert LIST_NOTE in text
    assert text.index("- shape = mug") < text.index(LIST_NOTE)
    # one line with words and one without: the note stays for the one without
    mixed = _record(entry="run_cell", mug=_fact(error=None))
    assert "standard error 0.04 kg" in _line(_section(monkeypatch, mixed, kept), "cup")
    assert LIST_NOTE in _section(monkeypatch, mixed, kept)
    # every line has its own words: the note is not needed
    assert LIST_NOTE not in _section(monkeypatch, _record(), kept)


def test_guard_an_exact_objective_prints_as_before(monkeypatch) -> None:
    before = _section(monkeypatch, _plain())
    assert _line(before, "cup") == "- shape = cup (the best design found is here): yield = 10.5 kg at a = 1.5; 20 evaluation(s)."
    exact = _record(cup=_fact(exact=True), mug=_fact(exact=True, error=None), winner=_fact(exact=True, among=40, of=40))
    assert _section(monkeypatch, exact) == before


def test_guard_run_cell_without_an_error_prints_as_before_and_with_one_gets_the_words(monkeypatch) -> None:
    plain = _section(monkeypatch, _plain())
    cell = _record(entry="run_cell", cup=_fact(error=None), winner=_fact(error=None, among=40, of=40))
    assert _section(monkeypatch, cell) == plain
    with_error = _section(monkeypatch, _record(entry="run_cell"))
    assert f"({WORDS}; one evaluation's standard error 0.04 kg; not evaluated again)" in _line(with_error, "cup")


def test_guard_one_distinct_value_and_a_tiny_error_print_as_before(monkeypatch) -> None:
    plain = _section(monkeypatch, _plain())
    one = _record(cup=_fact(distinct=1), mug=_fact(distinct=1, error=None), winner=_fact(distinct=1, among=40, of=40))
    assert _section(monkeypatch, one) == plain
    tiny = _record(cup=_fact(error=1e-6), mug=_fact(error=1e-6), winner=_fact(error=1e-6, among=40, of=40))
    assert _section(monkeypatch, tiny) == plain


def test_a_minimised_objective_says_smallest_and_below(monkeypatch) -> None:
    text = _section(monkeypatch, _record(direction="minimise"))
    assert ("(the smallest of 20 evaluations at the search's settings, which can sit below its design's own value; one "
            "evaluation's standard error 0.04 kg; not evaluated again)") in _line(text, "cup")


def test_the_count_says_what_it_counts_when_it_is_not_the_lines_count(monkeypatch) -> None:
    failed = _section(monkeypatch, _record(mug=_fact(among=8, error=None)))
    assert _line(failed, "mug") == (
        "- shape = mug: yield = 10.2 kg (the largest of the 8 of its 20 evaluations that worked and met every limit, at the "
        "search's settings, which can sit above its design's own value; its error was not recorded; not evaluated again) "
        "at a = 1.2; 20 evaluation(s).")
    scanned = _section(monkeypatch, _record(mug=_fact(among=4, scan=3, of=1, error=None)))
    assert _line(scanned, "mug").startswith(
        "- shape = mug: yield = 10.2 kg (the largest of 4 evaluated designs, 3 of them in the coarse scan, at the search's "
        "settings, which can sit above its design's own value;")
    assert _line(scanned, "mug").endswith("at a = 1.2; 20 evaluation(s).")


NOTE = ("yield of the best design at the search's settings (and so the improvement there): the largest of 40 evaluations "
        "at the search's settings, which can sit above its design's own value; one evaluation's standard error 0.04 kg; not "
        "evaluated again.")


def test_the_note_under_the_table_only_when_the_check_holds_no_number_for_the_best(monkeypatch) -> None:
    unchecked = _section(monkeypatch, _record())
    assert NOTE in unchecked
    assert unchecked.index("| at the search's settings") < unchecked.index(NOTE) < unchecked.index("**How the search ran.**")
    assert NOTE not in _section(monkeypatch, _record(), _checked())
    assert "of the best design at the search's settings" not in _section(monkeypatch, _plain())


def _alone() -> dict[str, Any]:
    """One search (no list of compared alternatives): the value at the search's settings is printed only in the table."""
    rec = _record()
    del rec["compared"]
    return rec


PICK_AGAIN = ("yield of the best design at the search's settings (and so the improvement there): the largest of 40 "
              "evaluations at the search's settings, which can sit above its design's own value; one evaluation's standard "
              "error 0.04 kg; ")


def test_one_search_keeps_the_pick_words_when_the_check_evaluated_the_design_again(monkeypatch) -> None:
    """The check's rows of the best design are printed beside the value at the search's settings, but they say nothing of
    how that value was found: the words that it is the largest of the search's evaluations stay under the table, with
    the pointer to the check's rows (at finer settings) or the check's repeat (at the same settings)."""
    finer = _section(monkeypatch, _alone(), _checked())
    assert (PICK_AGAIN + AGAIN_FINER + ".") in finer
    assert finer.index("| at the search's settings") < finer.index(PICK_AGAIN) < finer.index("**How the search ran.**")
    same = _section(monkeypatch, _alone(), _checked(named=False))
    assert (PICK_AGAIN + "evaluated again at the same settings by the check.") in same


def test_guard_one_search_with_a_check_prints_no_pick_words_where_there_are_none(monkeypatch) -> None:
    """An objective the plan declares exact, a value picked among one value, or a study without randomness whose code
    returned no error: no words, with or without the check."""
    exact = _alone()
    exact["best"]["picked"] = _fact(exact=True, among=40, of=40)
    one = _alone()
    one["best"]["picked"] = _fact(distinct=1, among=40, of=40)
    cell = _alone()
    cell.update(entry="run_cell")
    cell["best"]["picked"] = _fact(error=None, among=40, of=40)
    for rec in (exact, one, cell):
        assert "of the best design at the search's settings" not in _section(monkeypatch, rec, _checked())


def _fresh(values: list[float], errors: list[Any] | None = None, *, contradicted: bool = True,
           search: float = 10.5) -> dict[str, Any]:
    """FI's check's runs of the search's pick again at the search's settings, on seeds the search never used."""
    mean = sum(values) / len(values)
    return {"values": list(values), "runs": len(values),
            "returned_errors": list(errors) if errors is not None else [0.0] * len(values), "mean": mean,
            "gap": search - mean, "zero_error_contradicted": contradicted, "search_runs": 1}


def _with_fresh(fresh: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return _checked(search_best={"design": {"a": 1.5}, "objective": 10.5, "fresh": fresh}, **extra)


AGAIN_ON_NEW = ("The same design run again on 2 new sets of random numbers at the search's settings gave 10.3 and 10.4 kg "
                "(mean 10.35 kg); the search's value was found on the one set of random numbers it used for every design.")
CONTRADICTED = ("The error the simulation returned as 0 with each of these values is contradicted by FI's runs of the same "
                "design on new random numbers: they are 0.1 kg apart.")


def test_the_pick_run_again_on_new_random_numbers_is_said_under_it(monkeypatch) -> None:
    """Two runs are no error estimate: their values are printed as they are, with their mean, never as a value ± an
    error. Values that differ while each was returned with an error of 0 contradict that error, and the section says so."""
    text = _section(monkeypatch, _alone(), _with_fresh(_fresh([10.3, 10.4])))
    assert AGAIN_ON_NEW in text and CONTRADICTED in text
    assert text.index(PICK_AGAIN) < text.index(AGAIN_ON_NEW) < text.index(CONTRADICTED)
    assert "±" not in text[text.index(AGAIN_ON_NEW):text.index(CONTRADICTED) + len(CONTRADICTED)]
    # an error returned with each value: the values are said, no contradiction
    honest = _section(monkeypatch, _alone(), _with_fresh(_fresh([10.3, 10.4], [0.05, 0.05], contradicted=False)))
    assert AGAIN_ON_NEW in honest and "contradicted" not in honest
    # a list of compared alternatives: the winner's line carries the pick words, the runs again are said under the table
    listed = _section(monkeypatch, _record(), _with_fresh(_fresh([10.3, 10.4])))
    assert AGAIN_ON_NEW in listed and CONTRADICTED in listed
    # three runs on new random numbers, and a search that used two sets for every design
    three = _fresh([10.3, 10.4, 10.35])
    three["search_runs"] = 2
    assert ("on 3 new sets of random numbers at the search's settings gave 10.3, 10.4 and 10.35 kg (mean 10.35 kg); the "
            "search's value was found on the 2 sets of random numbers it used for every design.") in _section(
        monkeypatch, _alone(), _with_fresh(three))


def test_guard_runs_again_that_no_printed_digit_tells_apart_add_nothing(monkeypatch) -> None:
    """The same value on new random numbers, and a gap to the search's value below the last printed digit: nothing is
    added. The check reported another design: the runs again are of the search's pick, whose row the table does not
    print, so nothing is added either."""
    same = _fresh([10.5, 10.5], contradicted=False, search=10.5 + 8e-8)
    text = _section(monkeypatch, _alone(), _with_fresh(same))
    assert "new sets of random numbers" not in text and "contradicted" not in text
    replaced = _with_fresh(_fresh([10.3, 10.4]))
    replaced["best"].update(design={"a": 1.4}, replaces_search_best=True)
    assert "new sets of random numbers" not in _section(monkeypatch, _alone(), replaced)
    not_run = _with_fresh({"values": [], "runs": 0, "not_run": "the check's time limit ran out"})
    assert "new sets of random numbers" not in _section(monkeypatch, _alone(), not_run)


def _under(monkeypatch, fresh: dict[str, Any]) -> str:
    text = _section(monkeypatch, _alone(), _with_fresh(fresh))
    return text[text.index("| at the search's settings"):text.index("**How the search ran.**")]


def test_a_contradicted_error_always_names_its_values_at_digits_that_tell_them_apart(monkeypatch) -> None:
    """The values the contradicted sentence speaks of are printed, every time, and at as many digits as it takes for them
    to print differently: never "each of these values" with none printed, never two equal values said to be apart."""
    from core import optimum_check

    # (values further apart than half run.log's sixth digit: the check's own rule finds an error of 0 contradicted)
    for pair in ([10.50001, 10.50012], [10.30001, 10.30013]):
        assert optimum_check._fresh({"trials": [{"f": v, "f_error": 0.0} for v in pair]}, "f", "f_error", 10.5, 1,
                                    asked=2)["zero_error_contradicted"] is True
    # the values sit at the search's printed value: the gap moves no digit, but the error is contradicted
    near = _under(monkeypatch, _fresh([10.50001, 10.50012]))
    assert ("gave 10.5 and 10.5001 kg (mean 10.5001 kg); the search's value was found on the one set of random "
            "numbers it used for every design.") in near
    assert "they are 0.0001 kg apart." in near
    # values four digits cannot tell apart, the gap to the search's value printed: more digits for the values
    apart = _under(monkeypatch, _fresh([10.30001, 10.30013]))
    assert "gave 10.3 and 10.3001 kg (mean 10.3001 kg)" in apart and "they are 0.0001 kg apart." in apart


def test_how_far_apart_the_values_are_is_read_from_the_values_printed(monkeypatch) -> None:
    text = _under(monkeypatch, _fresh([10.33, 10.4449]))
    assert "gave 10.33 and 10.44 kg" in text and "they are 0.11 kg apart." in text


def test_guard_values_that_print_alike_beside_the_searchs_printed_value_add_nothing(monkeypatch) -> None:
    """Values more than half a printed digit apart that still print the same, with a mean that prints as the search's
    value: no sentence ("gave 10.35 and 10.35" says nothing)."""
    text = _under(monkeypatch, _fresh([10.496, 10.504], [0.01, 0.01], contradicted=False))
    assert "new sets of random numbers" not in text


def test_the_one_line_says_the_pick_only_when_the_check_holds_no_number(monkeypatch) -> None:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _record(), "optimum_check": None})
    line = report.summary_line(Path("."))
    assert ("(the best design's yield: the largest of 40 evaluations at the search's settings, which can sit above its "
            "design's own value; one evaluation's standard error 0.04 kg; not evaluated again)") in line
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _record(), "optimum_check": _checked()})
    assert "the largest of" not in report.summary_line(Path("."))
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _plain(), "optimum_check": None})
    assert "the largest of" not in report.summary_line(Path("."))


# ---- a record written before FI kept the fact: its ledger, when it is the one the record names --------------------------


def _rows() -> list[dict[str, Any]]:
    rows, n = [], 0
    for shape, top, error in (("cup", 10.5, 0.04), ("mug", 10.2, None)):
        for k in range(6):
            n += 1
            value = top - 0.1 * k
            row = {"event": "evaluation", "n": n, "stage": "local", "start": 0, "design": {"a": 1.0 + 0.1 * k},
                   "objective": value, "constraints": {}, "feasible": True, "status": "ok", "level": {"shape": shape}}
            if k == 0 and error is not None:
                row["results"] = {"yield_error": error}
            rows.append(row)
    return rows


def _old_record(tmp_path: Path, sha: str | None = None) -> dict[str, Any]:
    text = "\n".join(json.dumps(r) for r in [{"event": "search"}, *_rows()]) + "\n"
    (tmp_path / "raw").mkdir(exist_ok=True)
    (tmp_path / "raw" / "optimisation_ledger.jsonl").write_bytes(text.encode("utf-8"))
    rec = _record(cup=False, mug=False, winner=False)
    rec["compared"]["levels"][0]["evaluations"] = rec["compared"]["levels"][1]["evaluations"] = 6
    rec["evaluations"]["search"] = 12
    rec["best"]["evaluation"] = 1
    rec["compared"]["levels"][0]["best"]["evaluation"] = 1
    rec["compared"]["levels"][1]["best"]["evaluation"] = 7
    rec["ledger"] = "raw/optimisation_ledger.jsonl"
    rec["ledger_sha256"] = sha or hashlib.sha256(text.encode("utf-8")).hexdigest()
    return rec


def _frozen(monkeypatch, protocol: dict[str, Any]) -> None:
    """The quest's frozen protocol, as FI reads it for a record written before FI kept the fact."""
    from core import frozen_protocol

    monkeypatch.setattr(frozen_protocol, "protocol_of", lambda _root: protocol)


PROTOCOL = {"optimisation": {"objective": {"quantity": "yield", "direction": "maximise", "unit": "kg"}}}


def test_an_older_record_is_read_from_its_own_ledger(monkeypatch, tmp_path: Path) -> None:
    _frozen(monkeypatch, PROTOCOL)
    text = _section(monkeypatch, _old_record(tmp_path), None, tmp_path)
    assert _line(text, "cup") == ("- shape = cup (the best design found is here): yield = 10.5 kg (the largest of 6 "
                                  "evaluations at the search's settings, which can sit above its design's own value; one "
                                  "evaluation's standard error 0.04 kg; not evaluated again) at a = 1.5.")
    assert "(the largest of 6 evaluations" in _line(text, "mug") and "its error was not recorded" in _line(text, "mug")


def test_an_older_records_result_the_plan_declares_under_that_name_is_not_read_as_its_error(monkeypatch,
                                                                                            tmp_path: Path) -> None:
    """The plan declares a result of its own called ``yield_error``: the ledger's number under that name is the plan's
    result, never one evaluation's standard error."""
    _frozen(monkeypatch, {**PROTOCOL, "metrics": [{"id": "yield_error", "kind": "mean", "unit": "one cup",
                                                   "estimand": "the deviation of one cup's yield from its target"}]})
    text = _section(monkeypatch, _old_record(tmp_path), None, tmp_path)
    assert "standard error" not in text
    assert "its error was not recorded" in _line(text, "cup")


def test_a_ledger_the_record_does_not_name_is_not_read(monkeypatch, tmp_path: Path) -> None:
    text = _section(monkeypatch, _old_record(tmp_path, sha="0" * 64), None, tmp_path)
    assert _line(text, "cup") == ("- shape = cup (the best design found is here): yield = 10.5 kg (the largest of its "
                                  "evaluations at the search's settings, which can sit above its design's own value; its "
                                  "error was not recorded; not evaluated again) at a = 1.5; 6 evaluation(s).")


def test_the_records_fact_is_read_before_the_ledger(monkeypatch, tmp_path: Path) -> None:
    rec = _old_record(tmp_path)
    rec["compared"]["levels"][0]["best"]["picked"] = _fact(among=6, of=6, error=0.5)
    text = _section(monkeypatch, rec, None, tmp_path)
    assert "one evaluation's standard error 0.5 kg" in _line(text, "cup")


def _quest_with(tmp_path: Path, check: dict[str, Any] | None) -> Path:
    from core import optimise
    from core import optimum_check

    root = tmp_path / "quest"
    (root / optimise.BEST_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / optimise.BEST_PATH).write_text(json.dumps(_alone()), encoding="utf-8")
    (root / optimum_check.CHECK_PATH).unlink(missing_ok=True)
    if check is not None:
        (root / optimum_check.CHECK_PATH).parent.mkdir(parents=True, exist_ok=True)
        (root / optimum_check.CHECK_PATH).write_text(json.dumps(check), encoding="utf-8")
    return root


QUALITY_SAYS = ("The error the simulation returned as 0 for yield is contradicted by FI's runs of the search's best design "
                "on 2 new sets of random numbers at the search's settings: they gave 10.3 and 10.4 kg, 0.1 kg apart.")


def test_the_quality_report_says_the_returned_error_fis_runs_contradict(tmp_path: Path) -> None:
    """QUALITY.md, as the paper, says that the error the simulation returned as 0 is contradicted by FI's runs on new random
    numbers, with the values on its own line (it stands without the paper's section)."""
    from core import quality_report

    root = _quest_with(tmp_path, _with_fresh(_fresh([10.3, 10.4])))
    quality_report.write(root)
    assert QUALITY_SAYS in (root / "QUALITY.md").read_text(encoding="utf-8")


def _float_noise_runs() -> dict[str, Any]:
    """Three runs again, each returned with an error of 0: two differ only by float noise, the third clearly; the check's
    own rule (core/optimum_check.py ``_fresh``) finds the error contradicted."""
    from core import optimum_check

    x = 0.7312345
    values = [x, x + 2e-16, 0.7356]
    assert values[0] != values[1]
    judged = optimum_check._fresh({"trials": [{"f": v, "f_error": 0.0} for v in values]}, "f", "f_error", 10.5, 1,
                                  asked=3)
    assert judged["zero_error_contradicted"] is True
    return _fresh(values)


def _digits_printed(text: str) -> int:
    """The most significant digits of any decimal number in ``text``."""
    import re

    return max((len(m.lstrip("0.").replace(".", "")) for m in re.findall(r"\d+\.\d+", text)), default=0)


def test_values_apart_only_by_float_noise_print_at_the_digits_runs_are_read_to(monkeypatch, tmp_path: Path) -> None:
    """Values are told apart only beyond half the last digit run.log prints (six significant digits): two runs that
    differ by float noise print alike, the values and their mean at the digits that tell the others apart, never at the
    sixteen or seventeen digits float noise would take; the paper and QUALITY.md alike."""
    from core import optimum_check, quality_report

    fresh = _float_noise_runs()
    text = _under(monkeypatch, fresh)
    assert "gave 0.7312, 0.7312 and 0.7356 kg (mean 0.7327 kg)" in text
    assert "they are 0.0044 kg apart." in text
    assert _digits_printed(text[text.index("The same design run again"):]) <= optimum_check.FRESH_DIGITS + 1
    root = _quest_with(tmp_path, _with_fresh(fresh))
    quality_report.write(root)
    quality = (root / "QUALITY.md").read_text(encoding="utf-8")
    said = next(line for line in quality.splitlines() if "contradicted by FI's runs" in line)
    assert "they gave 0.7312, 0.7312 and 0.7356 kg, 0.0044 kg apart." in said
    assert _digits_printed(said[said.index("they gave"):]) <= optimum_check.FRESH_DIGITS + 1


def test_guard_the_quality_report_says_nothing_of_runs_that_contradict_nothing(tmp_path: Path) -> None:
    from core import quality_report

    for check in (_with_fresh(_fresh([10.3, 10.4], [0.05, 0.05], contradicted=False)), _checked(), None):
        root = _quest_with(tmp_path, check)
        quality_report.write(root)
        assert "contradicted by FI's runs" not in (root / "QUALITY.md").read_text(encoding="utf-8")


def test_the_paper_gives_the_best_design_measured_again_and_not_the_value_it_was_picked_on(monkeypatch) -> None:
    """A referee read the largest of many noisy evaluations, printed in the paper's section, as a result that contradicted the
    ones measured afresh. The full record keeps it, with how it was picked."""
    def paper(best: dict, check: dict | None) -> str:
        monkeypatch.setattr(report, "records", lambda _root: {"best_design": best, "optimum_check": check})
        return report.section(Path("."), short=True)

    text = paper(_alone(), _checked())
    assert "at the finest settings | 10 | 10.41 | 0.41 kg" in text and "10.5" not in text, text
    assert "is not given as a result" in text and "mesh" not in text
    assert "| at the search's settings | 10 | 10.5 |" in _section(monkeypatch, _alone(), _checked()).replace(" (mesh = 0.5)", "")
    # Known negatives: with nothing measured again the value stays, with how it was picked; so does one that is no pick.
    assert "| 10.5 |" in paper(_alone(), None) and "which can sit above its design's own value" in paper(_alone(), None)
    plain = _plain()
    del plain["compared"]
    assert "| 10.5 | 0.5 kg |" in paper(plain, _checked())
    failed = _checked()
    failed["baseline"]["objective"]["check"] = [None, None]
    assert "| at the search's settings | 10 | 10.5 |" in paper(_alone(), failed)  # the baseline's only value stays
