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
