"""Designs the plan names (``optimisation.known_designs``) join the search and its report.

A search reports its best design against the baseline only. When the plan can name a design whose value is known without
the search (a limiting case), nothing compared the search's best with it, so a search that never reached that design was
reported as an improvement over the baseline. Now each design the plan names is admitted only as written (every design
variable, inside its range, before any value is clipped; a stated value says the one alternative it is given at), is
evaluated once beside the search (outside its budget and every watch), is checked at the finer levels beside the
baseline, and the report states the search's best against it in FI's numbers, naming it by its values. The baseline line
uses the check's own test ("shown"), not the sign of the difference.
Neutral toy topic only (a heat sink).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

from core import best_design_report as report
from core import evidence
from core import optimisation_plan as op
from core import optimise_search as search
from core import optimum_check
from core import run_checks
from tests.test_search_no_effect import _block

NAMED = {"values": {"fin": 6.0, "gap": 0.0}, "source": "the limiting case of the plan's own check", "value": 34.004,
         "tolerance": 0.01}


def _peak(cell: dict[str, Any]) -> dict[str, Any]:
    """A smooth heat sink: best at fin 6, gap 0 (the design the plan names), a mesh error of 0.01 per unit of mesh."""
    return {"peak": 40.0 - cell["fin"] + cell["gap"] + 0.01 * cell["mesh"], "mass": 2.0 + cell["fin"]}


def _run(gen: Any, answer: Callable[[dict[str, Any]], dict[str, Any]]) -> Any:
    request = next(gen)
    try:
        while True:
            if request["kind"] == "scan":
                reply: Any = []
            elif request["kind"] == "evaluate_many":
                reply = [{"values": answer(r["cell"])} for r in request["requests"]]
            else:
                reply = {"values": answer(request["cell"])}
            request = gen.send(reply)
    except StopIteration as done:
        return done.value


def _search(block: dict[str, Any], answer: Callable[[dict[str, Any]], dict[str, Any]],
            results: list[str] | None = None) -> dict[str, Any]:
    return _run(search.search(block, seed=0, results=results), answer)


def _with_named(*entries: dict[str, Any], **changes: Any) -> dict[str, Any]:
    block = _block(**changes)
    block["known_designs"] = copy.deepcopy(list(entries))
    return block


# --- the search ----------------------------------------------------------------------------------------------------------


def test_a_named_design_is_evaluated_once_outside_the_budget_and_is_never_the_search_best() -> None:
    block = _with_named(NAMED, evaluation_budget={"starts": 2, "per_start": 6})
    outcome = _search(block, _peak, ["mass"])
    named = [r for r in outcome["rows"] if r["stage"] == search.REFERENCE]
    assert len(named) == 1 and named[0]["counted"] is False and named[0]["start"] == search.REFERENCE
    assert named[0]["design"] == {"fin": 6.0, "gap": 0.0}
    assert outcome["evaluations"] == sum(1 for r in outcome["rows"] if r["counted"]) <= outcome["budget"]
    assert outcome["scan_evaluations"] == 0, "a named design is not a design of the coarse scan"
    assert outcome["best"]["stage"] != search.REFERENCE and outcome["best"]["design"] != {"fin": 6.0, "gap": 0.0}
    [entry] = outcome["references"]
    assert entry["used"] and entry["evaluated"] and entry["objective"] == named[0]["objective"]
    assert entry["stated_check"]["agrees"] is True and entry["stated_check"]["tolerance"] == 0.01
    # A starting point of the local search, after the baseline.
    assert outcome["start_designs"][:2] == [{"fin": 1.0, "gap": 1.0}, {"fin": 6.0, "gap": 0.0}]


def test_a_search_without_named_designs_records_nothing_of_them() -> None:
    outcome = _search(_block(evaluation_budget={"starts": 2, "per_start": 6}), _peak, ["mass"])
    assert "references" not in outcome and all(r["stage"] != search.REFERENCE for r in outcome["rows"])
    record = search.best_design(outcome, _block(), seed=0)
    assert "references" not in record


def _flat_but_named(cell: dict[str, Any]) -> dict[str, Any]:
    named = cell["fin"] == 6.0 and cell["gap"] == 0.0
    return {"peak": -5.0 if named else 0.0, "mass": 3.0 if named else 2.0 + cell["fin"]}


def test_a_named_design_never_ends_the_watch_of_an_objective_that_does_not_move() -> None:
    block = _with_named({"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"}, search_method="global_then_local",
                        evaluation_budget={"starts": 2, "per_start": 100})
    outcome = _search(block, _flat_but_named, ["mass"])
    assert outcome["stopped_because"] == "flat_objective"
    assert outcome["evaluations"] == 1 + search.NO_EFFECT_DESIGNS
    assert outcome["references"][0]["objective"] == -5.0


def _still_but_named(cell: dict[str, Any]) -> dict[str, Any]:
    named = cell["fin"] == 6.0 and cell["gap"] == 0.0
    return {"peak": 30.0 if named else 40.0, "mass": 3.0 if named else 2.0}


def test_a_named_design_never_ends_or_counts_in_the_watch_of_a_design_that_changes_nothing() -> None:
    outcome = _search(_with_named({"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"}), _still_but_named, ["mass"])
    assert outcome["stopped_because"] == "no_effect"
    assert outcome["evaluations"] == 1 + search.NO_EFFECT_DESIGNS
    assert outcome["no_effect"]["designs"] == search.NO_EFFECT_DESIGNS
    assert outcome["references"][0]["objective"] == 30.0


def test_a_named_design_outside_the_ranges_is_refused_before_a_value_is_clipped() -> None:
    """Clipped, fin 7 would run as fin 6: another design under the plan's label. It is refused with its reason."""
    outside = {"values": {"fin": 7.0, "gap": 0.0}, "source": "a corner", "value": 33.0}
    admitted, refused = search.reference_designs(_with_named(outside))
    assert admitted == [] and "outside the range" in refused[0]["why"] and "`fin` = 7.0" in refused[0]["why"]
    outcome = _search(_with_named(outside), _peak, ["mass"])
    assert all(r["stage"] != search.REFERENCE for r in outcome["rows"])
    assert outcome["references"] == [{"index": 1, "values": {"fin": 7.0, "gap": 0.0}, "source": "a corner",
                                      "used": False, "why": refused[0]["why"]}]


def test_a_named_design_must_give_every_design_variable() -> None:
    _admitted, refused = search.reference_designs(_with_named({"values": {"fin": 6.0}, "source": "a corner"}))
    assert "gap" in refused[0]["why"]


def test_the_baseline_s_own_design_is_the_baseline_reported_once() -> None:
    block = _with_named({"values": {"fin": 1.0, "gap": 1.0}, "source": "the design in use, under another name"})
    outcome = _search(block, _peak, ["mass"])
    assert all(r["stage"] != search.REFERENCE for r in outcome["rows"])
    assert outcome["references"][0]["baseline"] is True and outcome["references"][0]["used"] is False


def _compared(**changes: Any) -> dict[str, Any]:
    raw = {
        "objective": {"quantity": "peak", "direction": "minimise", "unit": "K"},
        "design_variables": [{"name": "fin", "low": 0.0, "high": 6.0, "kind": "continuous"},
                             {"name": "gap", "low": 0.0, "high": 6.0, "kind": "continuous"}],
        "baseline": {"values": {"fin": 1.0, "gap": 1.0}, "source": "the design in use"},
        "fixed": {"coolant": "air"},
        "grid": {"coolant": ["air", "water"]},
        "numerical_settings": {"mesh": {"search": 0.4}},
        "evaluation_budget": {"starts": 2, "per_start": 6},
        "search_method": "bounded_local",
    }
    raw.update(copy.deepcopy(changes))
    return raw


def _cooled(cell: dict[str, Any]) -> dict[str, Any]:
    return {"peak": _peak(cell)["peak"] - (3.0 if cell.get("coolant") == "water" else 0.0), "mass": 2.0 + cell["fin"]}


def test_a_stated_value_needs_the_one_alternative_it_is_given_at() -> None:
    without = _compared(known_designs=[{"values": {"fin": 6.0, "gap": 0.0}, "value": 31.0, "source": "a corner"}])
    block, why = op.normalize(without)
    assert block is None and "known_designs" in why and "`at`" in why
    kept, notes = op.repair(without)
    assert kept is not None and "known_designs" not in kept and any("known_designs" in n for n in notes)
    wrong = _compared(known_designs=[{"values": {"fin": 6.0, "gap": 0.0}, "value": 31.0, "at": {"coolant": "oil"},
                                      "source": "a corner"}])
    assert op.normalize(wrong)[0] is None
    # Without a stated value the design is a start and a reference at every alternative: no `at` needed.
    start_only = _compared(known_designs=[{"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"}])
    assert op.normalize(start_only)[1] is None


def test_a_bad_entry_is_left_out_alone_and_a_good_block_reads_back_as_written() -> None:
    good = {"values": {"fin": 6.0, "gap": 0.0}, "value": 31.004, "at": {"coolant": "water"}, "source": "a corner",
            "tolerance": 0.01}
    bad = {"values": {"fin": 9.0, "gap": 0.0}, "source": "past the range"}
    kept, notes = op.repair(_compared(known_designs=[bad, good]))
    assert kept["known_designs"] == [good] and len(notes) == 1 and "entry 1" in notes[0]
    read, why = op.normalize(_compared(known_designs=[good]))
    assert why is None and read["known_designs"] == [good], "the block reads back as written (its hash depends on it)"


def test_a_stated_value_is_compared_only_at_its_alternative_with_its_own_tolerance() -> None:
    entry = {"values": {"fin": 6.0, "gap": 0.0}, "value": 31.004, "at": {"coolant": "water"}, "source": "a corner",
             "tolerance": 0.01}
    block, why = op.normalize(_compared(known_designs=[entry]))
    assert why is None
    outcome = _run(search.compare(block, seed=0, results=["mass"]), _cooled)
    named = {e["level"]["coolant"]: e for e in outcome["references"]}
    assert set(named) == {"air", "water"}, "evaluated at every searched alternative"
    assert "stated_check" not in named["air"]
    assert named["water"]["stated_check"]["agrees"] is True
    rows = [r for r in outcome["rows"] if r["stage"] == search.REFERENCE]
    assert [r["n"] for r in rows] == [named["air"]["evaluation"], named["water"]["evaluation"]]


def test_a_stated_value_fi_does_not_reproduce_is_a_plan_derived_gap_not_a_stop(tmp_path: Path) -> None:
    planted = dict(NAMED, value=30.0)
    outcome = _search(_with_named(planted, evaluation_budget={"starts": 2, "per_start": 6}), _peak, ["mass"])
    said = outcome["references"][0]["stated_check"]
    assert said["agrees"] is False and outcome["stopped_because"] != "failures"
    record = search.best_design(outcome, _with_named(planted), seed=0)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "best_design.json").write_text(json.dumps(record), encoding="utf-8")
    gaps = evidence._named_design_gaps(tmp_path)
    assert len(gaps) == 1 and "plan's own model worked out" in gaps[0] and "not read as a code error" in gaps[0]
    (tmp_path / "results" / "best_design.json").write_text(json.dumps(search.best_design(
        _search(_with_named(NAMED), _peak, ["mass"]), _with_named(NAMED), seed=0)), encoding="utf-8")
    assert evidence._named_design_gaps(tmp_path) == []


# --- the check at finer settings ----------------------------------------------------------------------------------------


def _checked(entry: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    block = _with_named(entry, evaluation_budget={"starts": 2, "per_start": 6})
    outcome = _search(block, _peak, ["mass"])
    record = search.best_design(outcome, block, seed=0)
    asked: list[dict[str, Any]] = []

    def answer(cell: dict[str, Any]) -> dict[str, Any]:
        asked.append(dict(cell))
        return _peak(cell)

    return optimum_check.check_sync(block, record, outcome["rows"], answer), record, asked


def test_the_check_evaluates_a_named_design_beside_the_baseline_and_reports_it_only_when_it_is_better() -> None:
    check, record, asked = _checked(NAMED)
    levels = check["settings"]["levels"]
    assert sum(1 for c in asked[: (len(check["candidates"]) + 2) * len(levels)]
               if c["fin"] == 6.0 and c["gap"] == 0.0) == len(levels), "in the first request, at every finer level"
    assert all(c["design"] != {"fin": 6.0, "gap": 0.0} for c in check["candidates"]), "outside the candidates' cut"
    [named] = check["references"]
    assert named["against"]["reference_better"] is True and named["against"]["gap"] < 0
    assert check["best"]["reference"] is True and check["best"]["design"] == {"fin": 6.0, "gap": 0.0}
    assert check["evaluations"]["planned"] == op.budget(_with_named(NAMED, evaluation_budget={"starts": 2, "per_start": 6}))["check"]
    # A design the search beats is checked and stated, never reported.
    worse, _record, _asked = _checked({"values": {"fin": 0.0, "gap": 6.0}, "source": "the other corner"})
    assert worse["references"][0]["against"]["search_better"] is True
    assert not worse["best"].get("reference")


def test_a_named_row_is_neither_a_candidate_nor_a_starting_point_of_the_check() -> None:
    block = _with_named(NAMED)
    rows = [{"event": "evaluation", "n": 1, "stage": "baseline", "start": 0, "design": {"fin": 1.0, "gap": 1.0},
             "objective": 40.0, "status": "ok", "feasible": True},
            {"event": "evaluation", "n": 2, "stage": search.REFERENCE, "start": search.REFERENCE,
             "design": {"fin": 6.0, "gap": 0.0}, "objective": 34.0, "status": "ok", "feasible": True},
            {"event": "evaluation", "n": 3, "stage": "local", "start": 0, "design": {"fin": 2.0, "gap": 1.0},
             "objective": 39.0, "status": "ok", "feasible": True}]
    assert [c["design"] for c in optimum_check.candidates(block, rows, 3)] == [{"fin": 2.0, "gap": 1.0}]
    assert optimum_check._starts(rows) == {0}


def test_the_plan_s_check_count_and_its_first_request_count_each_named_design() -> None:
    plain = _block(evaluation_budget={"starts": 2, "per_start": 6})
    named = _with_named(NAMED, evaluation_budget={"starts": 2, "per_start": 6})
    levels = op.budget(plain)["levels"]
    assert op.budget(named)["check"] == op.budget(plain)["check"] + levels
    assert "references" not in op.budget(plain) and op.budget(named)["references"] == 1
    assert op.check_batches(named)[0] == op.check_batches(plain)[0] + levels


def test_a_search_s_time_is_sized_with_one_evaluation_of_each_named_design() -> None:
    assert search.least_with_references(_with_named(NAMED)) == search.least_evaluations(_block()) + 1
    assert search.least_with_references(_block()) == search.least_evaluations(_block())


def test_the_speed_up_sample_holds_a_change_to_each_named_design() -> None:
    block = _with_named(NAMED)
    cells = run_checks._search_sample({"optimisation": block}, block)
    assert any(c.get("fin") == 6.0 and c.get("gap") == 0.0 for c in cells)
    assert not any(c.get("fin") == 6.0 and c.get("gap") == 0.0 for c in run_checks._search_sample({"optimisation": _block()}, _block()))


# --- the report -----------------------------------------------------------------------------------------------------------


def _records(gap: float, *, bar: float, search_better: bool = False, reference_better: bool = False,
             reported: bool = False, why: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
    base = {"fin": 1.0, "gap": 1.0}
    own = {"fin": 5.9, "gap": 0.0}
    named = {"fin": 6.0, "gap": 0.0}
    best = {"objective": {"quantity": "peak", "direction": "minimise", "unit": "K"},
            "best": {"design": own, "objective": 34.1}, "baseline": {"design": base, "objective": 40.0},
            "improvement": {"value": 5.9, "better": True},
            "references": [{"index": 1, "design": named, "source": "the limiting case of the plan's own check",
                            "used": True, "evaluated": True, "objective": 34.0, "status": "ok", "feasible": True}]}
    check = {"verdict": "verified", "passed": True,
             "best": {"design": named if reported else own, "objective": {"check": [34.0]}, "status": ["ok"],
                      **({"reference": True, "replaces_search_best": True} if reported else {})},
             "improvement": {"value": 6.0, "shown": True, "beyond_numerical_error": True},
             "references": [{"design": named, "objective": {"search": 34.0, "check": [34.0]}, "index": 1,
                             "source": "the limiting case of the plan's own check",
                             **({"reported": True, "reported_because": "it is better at the finest settings than every "
                                                                       "design the search found"} if reported else {}),
                             "against": {"gap": gap, "bar": bar, "rule": "rule", "value": 34.0,
                                         "search_better": search_better, "reference_better": reference_better,
                                         **({"why": why} if why else {})}}]}
    return best, check


LABEL_WORDS = ("limiting case", "plan's own check", "known", "confirmed")


def test_the_headline_states_the_search_s_best_against_a_named_design_in_four_ways() -> None:
    said = report.search_outcome(*_records(0.3, bar=0.01, search_better=True))
    assert "The best design the search found is better than the baseline's design with fin = 6, gap = 0, by 0.3." in said
    said = report.search_outcome(*_records(-0.3, bar=0.01, reference_better=True, reported=True))
    assert said.startswith("The search found no design better than the baseline's design with fin = 6, gap = 0: that "
                           "design is better than the best design found, by 0.3 (numerical error 0.01), and is the one "
                           "reported. It is better than the baseline")
    said = report.search_outcome(*_records(-0.001, bar=0.01, reported=True,
                                           why="one run of each design cannot tell them apart from chance"))
    assert ("The search found no design better than the baseline's design with fin = 6, gap = 0 (0.001 apart at the "
            "finest settings, numerical error 0.01; one run of each design cannot tell them apart from chance); that "
            "design is the one reported.") in said
    said = report.search_outcome(*_records(0.001, bar=0.01))
    assert ("The search found no design shown to be better than the baseline's design with fin = 6, gap = 0 (0.001 apart "
            "at the finest settings, numerical error 0.01); the search's best is the one reported.") in said
    for gap, kw in ((0.3, {"search_better": True}), (-0.3, {"reference_better": True, "reported": True}),
                    (-0.001, {"reported": True}), (0.001, {})):
        assert not any(w in report.search_outcome(*_records(gap, bar=0.01, **kw)) for w in LABEL_WORDS)


def test_the_plan_s_label_is_only_in_its_own_column() -> None:
    best, check = _records(0.3, bar=0.01, search_better=True)
    rows = report._named_rows(best, check, "peak", "K")
    assert rows[0].startswith("| Design the plan names | The plan's description |")
    assert "| the baseline's design with fin = 6, gap = 0 | the limiting case of the plan's own check | 34 | 34 |" in rows


def test_a_check_that_did_not_compare_the_named_design_says_so_and_keeps_the_search_s_best() -> None:
    best, _check = _records(0.3, bar=0.01)
    said = report.reference_outcome(best, {"verdict": "unverified", "references": [
        {"design": {"fin": 6.0, "gap": 0.0}, "against": None,
         "why": "not every design was evaluated at the finest settings before the check's time ran out"}]})
    assert said == ("The search found no design better than the baseline's design with fin = 6, gap = 0 at the search's "
                    "settings (not compared at finer settings: not every design was evaluated at the finest settings "
                    "before the check's time ran out); the design reported is the search's.")


def test_without_a_named_design_the_report_says_nothing_of_one() -> None:
    best, check = _records(0.3, bar=0.01, search_better=True)
    best.pop("references")
    check.pop("references")
    assert report.reference_outcome(best, check) == "" and report._named_rows(best, check, "peak", "K") == []


# --- the search, the check and the report together ------------------------------------------------------------------------


def _together(block: dict[str, Any], answer: Callable[[dict[str, Any]], dict[str, Any]],
              results: list[str] | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The real search, its record, and the real check at finer settings over the same simulation."""
    outcome = _search(block, answer, results)
    record = search.best_design(outcome, block, seed=0)
    return outcome, record, optimum_check.check_sync(block, record, outcome["rows"], answer)


def _write(root: Path, record: dict[str, Any], check: dict[str, Any]) -> Path:
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "needs").mkdir(parents=True, exist_ok=True)
    record = dict(record, check=optimum_check.attach_summary(check))
    (root / "results" / "best_design.json").write_text(json.dumps(record), encoding="utf-8")
    (root / "needs" / "OPTIMUM_CHECK.json").write_text(json.dumps(check), encoding="utf-8")
    return root


def _limited(cell: dict[str, Any]) -> dict[str, Any]:
    """Every design the search finds breaks the mass limit at the finer mesh; the baseline and the named design do not."""
    named = cell["fin"] == 6.0 and cell["gap"] == 0.0
    base = cell["fin"] == 1.0 and cell["gap"] == 1.0
    mass = 3.0 if (named or base or cell["mesh"] >= 0.4) else 20.0
    return {"peak": 40.0 - cell["fin"] + cell["gap"] + 0.01 * cell["mesh"], "mass": mass}


def test_a_named_design_reported_because_no_searched_design_meets_a_limit_is_said_to_be_the_one_reported(
        tmp_path: Path) -> None:
    block = _with_named({"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"},
                        constraints=[{"quantity": "mass", "limit": "<= 10", "unit": "g"}],
                        evaluation_budget={"starts": 2, "per_start": 6})
    _outcome, record, check = _together(block, _limited, ["mass"])
    assert check["best"].get("reference") is True and check["best"]["design"] == {"fin": 6.0, "gap": 0.0}
    why = "no design the search found meets every limit at the finest settings"
    said = report.search_outcome(record, check)
    assert "the design reported is the search's" not in said
    assert said.startswith("The design that meets every limit at the finest settings is one the plan names, the "
                           "baseline's design with fin = 6, gap = 0; no design the search found meets them.")
    section = report.section(_write(tmp_path, record, check), block)
    line = next(x for x in section.splitlines() if x.startswith("The design reported is one the plan names"))
    assert why in line and "better at the finest settings than" not in line
    assert "the design reported is the search's" not in report.summary_line(tmp_path)


def _run_with_scan(gen: Any, answer: Callable[[dict[str, Any]], dict[str, Any]]) -> Any:
    request = next(gen)
    try:
        while True:
            if request["kind"] == "scan":
                reply: Any = [{"design": cell, "values": answer({**cell, "mesh": 0.4})}
                              for cell in search.grid_cells(request["grid"])]
            elif request["kind"] == "evaluate_many":
                reply = [{"values": answer(r["cell"])} for r in request["requests"]]
            else:
                reply = {"values": answer(request["cell"])}
            request = gen.send(reply)
    except StopIteration as done:
        return done.value


def _integer_peak(cell: dict[str, Any]) -> dict[str, Any]:
    return {"peak": 40.0 - cell["fin"] + cell["gap"] + 0.01 * cell["mesh"]}


def test_a_named_design_the_search_itself_found_best_is_never_compared_with_itself() -> None:
    integer = [{"name": "fin", "low": 0, "high": 6, "kind": "integer"},
               {"name": "gap", "low": 0, "high": 6, "kind": "integer"}]
    block = _with_named({"values": {"fin": 6, "gap": 0}, "source": "a corner"}, design_variables=integer,
                        baseline={"values": {"fin": 1, "gap": 1}, "source": "the design in use"},
                        search_method="exhaustive", evaluation_budget={"starts": 2, "per_start": 40})
    _outcome, record, check = _together(block, _integer_peak)
    assert record["best"]["design"] == {"fin": 6, "gap": 0}
    said = report.search_outcome(record, check)
    assert "no design better than" not in said and "not compared" not in said, said
    assert "The best design the search found is the design the plan names (the baseline's design with fin = 6, gap = 0)" \
        in said
    # The same when a coarse scan held the named design and it stayed the best.
    scanned = _with_named({"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"},
                          grid={"fin": [1.0, 6.0], "gap": [0.0, 1.0]}, evaluation_budget={"starts": 2, "per_start": 6})
    outcome = _run_with_scan(search.search(scanned, seed=0), _integer_peak)
    record = search.best_design(outcome, scanned, seed=0)
    assert record["best"]["design"] == {"fin": 6.0, "gap": 0.0}
    check = optimum_check.check_sync(scanned, record, outcome["rows"], _integer_peak)
    said = report.search_outcome(record, check)
    assert "no design better than" not in said and "not compared" not in said, said
    assert "is the design the plan names" in said


def test_a_plan_that_names_no_numerical_setting_is_said_not_checked_at_finer_settings() -> None:
    block = _block(evaluation_budget={"starts": 2, "per_start": 20})
    block.pop("numerical_settings")
    _outcome, record, check = _together(block, lambda cell: {"peak": 40.0 - cell["fin"] + cell["gap"]})
    assert check["verdict"] == "unverified"
    assert report.search_outcome(record, check) == ("The best design the search found is better than the baseline (the "
                                                    "best design could not be checked at finer numerical settings).")


def test_the_one_line_follows_the_check_s_own_test_like_the_headline(tmp_path: Path) -> None:
    best = {"objective": {"quantity": "peak", "direction": "minimise", "unit": "K"},
            "best": {"design": {"fin": 5.0, "gap": 1.0}, "objective": 35.0},
            "baseline": {"design": {"fin": 1.0, "gap": 1.0}, "objective": 40.0},
            "improvement": {"value": 5.0, "better": True}}
    check = {"verdict": "unverified", "best": {"design": {"fin": 5.0, "gap": 1.0}, "status": ["ok", "ok"]},
             "improvement": {"value": 0.3985, "shown": False, "numerical_error": 3.3e-15}}
    (tmp_path / "results").mkdir()
    (tmp_path / "needs").mkdir()
    (tmp_path / "results" / "best_design.json").write_text(json.dumps(best), encoding="utf-8")
    (tmp_path / "needs" / "OPTIMUM_CHECK.json").write_text(json.dumps(check), encoding="utf-8")
    assert report.search_outcome(best, check) == "The search did not find a design shown to be better than the baseline."
    line = report.summary_line(tmp_path)
    assert "better than the baseline" not in line.replace("not shown to be better than the baseline", ""), line
    assert "not shown to be better than the baseline" in line
    check["improvement"]["shown"] = True
    (tmp_path / "needs" / "OPTIMUM_CHECK.json").write_text(json.dumps(check), encoding="utf-8")
    assert "peak 0.3985 K better than the baseline" in report.summary_line(tmp_path)


def test_a_stated_value_is_held_to_the_finest_settings_the_check_ran(tmp_path: Path) -> None:
    """At the search's coarse mesh the named design gives 34.004, beyond a tolerance of 0.002 from the stated 34.0; at the
    finest mesh the check ran it gives 34.001, within it: no possible error in the plan's working is reported."""
    entry = {"values": {"fin": 6.0, "gap": 0.0}, "source": "the limiting case", "value": 34.0, "tolerance": 0.002}
    block = _with_named(entry, evaluation_budget={"starts": 2, "per_start": 6})
    outcome, record, check = _together(block, _peak, ["mass"])
    assert outcome["references"][0]["stated_check"]["agrees"] is False, "at the search's settings it misses"
    [named] = check["references"]
    assert named["stated_check"]["agrees"] is True and named["stated_check"]["where"] == "the finest settings the check ran"
    assert evidence._named_design_gaps(_write(tmp_path, record, check)) == []
    # A stated value FI misses at the finest settings too is still reported.
    wrong = dict(entry, value=30.0)
    block = _with_named(wrong, evaluation_budget={"starts": 2, "per_start": 6})
    _outcome, record, check = _together(block, _peak, ["mass"])
    gaps = evidence._named_design_gaps(_write(tmp_path / "wrong", record, check))
    assert len(gaps) == 1 and "the finest settings the check ran" in gaps[0]


def _named_breaks(cell: dict[str, Any]) -> dict[str, Any]:
    named = cell["fin"] == 6.0 and cell["gap"] == 0.0
    return {"peak": _peak(cell)["peak"], "mass": 20.0 if named else 3.0}


def test_a_named_design_s_failure_or_limit_is_never_counted_as_the_scan_s_or_the_search_s() -> None:
    block = _with_named({"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"},
                        constraints=[{"quantity": "mass", "limit": "<= 10", "unit": "g"}],
                        grid={"fin": [1.0, 2.0]}, evaluation_budget={"starts": 2, "per_start": 6})
    outcome = _run_with_scan(search.search(block, seed=0, results=["mass"]), _named_breaks)
    assert any(r["stage"] == search.REFERENCE and not r["feasible"] for r in outcome["rows"])
    assert outcome["scan_infeasible"] == 0 and outcome["infeasible"] == 0
    plain = _with_named({"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"},
                        evaluation_budget={"starts": 2, "per_start": 6})
    outcome = _search(plain, lambda c: {"peak": float("nan")} if c["fin"] == 6.0 and c["gap"] == 0.0 else _peak(c))
    assert any(r["stage"] == search.REFERENCE and r["status"] != "ok" for r in outcome["rows"])
    assert outcome["failed"] == 0 and outcome["scan_failed"] == 0


def test_the_search_s_size_rule_and_the_size_check_count_named_designs_alike() -> None:
    """``each`` is what one search fits, the named designs' evaluations included: the search's own share of it is held to
    the fewest evaluations a search needs, in the record's rule as in the size check."""
    block = _with_named(NAMED)
    least = search.least_evaluations(block)
    assert search.search_share(block, least + 1) == (least, least)
    assert search._too_small(block, least + 1) is None
    assert search._too_small(block, least) == {"evaluations": least - 1, "least": least}
    assert search._too_small(_block(), least) is None


def test_the_time_of_a_study_that_fits_counts_each_named_design() -> None:
    plain = _block(evaluation_budget={"starts": 2, "per_start": 6, "seconds_per_evaluation": 2.0})
    named = _with_named(NAMED, evaluation_budget={"starts": 2, "per_start": 6, "seconds_per_evaluation": 2.0})
    assert op.budget(named)["seconds"] == op.budget(plain)["seconds"] + 2.0
    # The rehearsal of the search's waits counts its own evaluations only: each named design is added once per search.
    widths = search.rehearse(named, batch=True)
    assert widths and sum(widths) <= op.budget(named)["search"]
    assert run_checks._named_evaluations(named, 3) == 3 and run_checks._named_evaluations(plain, 3) == 0


def test_the_settings_are_run_again_at_a_named_design_the_check_reports() -> None:
    block = _with_named(NAMED, grid={"mesh_free": [1.0, 2.0]}, fixed={"mesh_free": 1.0})
    summary = {"cells": [{"cell": {"fin": 1.0, "gap": 1.0, "mesh": 0.4, "mesh_free": s}} for s in (1.0, 2.0)]}
    record = {"best": {"design": {"fin": 5.0, "gap": 0.5}},
              "check": {"design": {"fin": 6.0, "gap": 0.0}, "reference": True}}
    cells, rows, why = search.at_best_plan(summary, record, block)
    assert why == "" and all(c["fin"] == 6.0 and c["gap"] == 0.0 for c in cells)
    assert all(r["at"] == "best" and r.get("named") for r in rows)
    says = search.at_best_says({"done": True, "runs": 1, "rows": rows})
    assert "one the plan names" in says and "best design the search found" not in says
    assert "one the plan names" in search.design_says([{"at": "best", "named": True, "alternative": {}}])
    record["check"].pop("reference")
    cells, rows, _why = search.at_best_plan(summary, record, block)
    assert all(c["fin"] == 5.0 for c in cells) and not any(r.get("named") for r in rows)


def test_the_analysis_is_told_the_best_so_far_leaves_out_named_designs() -> None:
    from core import engine_base

    text = " ".join(engine_base._SEARCH_PROTOCOL.split())
    assert "leave out the evaluations whose `stage` is `reference`" in text


def test_a_named_design_replaces_the_search_s_best_only_beyond_float_noise() -> None:
    """A named design better than the search's best by 1e-15 at the finest settings is the same value, not a better one:
    the search's best stays the design reported."""
    def answer(cell: dict[str, Any]) -> dict[str, Any]:
        named = cell["fin"] == 6.0 and cell["gap"] == 0.0
        return {"peak": 1.0 - 1e-15 if named else max(1.0, 6.0 - cell["fin"] + cell["gap"]), "mass": 2.0}

    block = _with_named({"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"},
                        evaluation_budget={"starts": 2, "per_start": 20})
    _outcome, record, check = _together(block, answer, ["mass"])
    own = record["best"]["design"]
    assert own != {"fin": 6.0, "gap": 0.0} and record["best"]["objective"] == 1.0
    assert not check["best"].get("reference") and check["best"]["design"] == own


def test_the_prompt_lines_for_named_designs_carry_no_study_s_own_inputs() -> None:
    """The sentence on cases written in other inputs gives no list of examples (a list there is one study's own inputs)."""
    import re

    from core import engine_base

    for text in (op.KNOWN_DESIGNS_LINE, engine_base._STUDY_TYPE_DIRECTIVE):
        [sentence] = re.findall(r"A case written in [^.]*is not a reference design", text)
        assert "(" not in sentence and "," not in sentence, sentence


def test_an_exhaustive_search_that_fits_its_budget_counts_no_named_design_twice() -> None:
    integer = [{"name": "fin", "low": 0, "high": 6, "kind": "integer"},
               {"name": "gap", "low": 0, "high": 6, "kind": "integer"}]
    base = {"values": {"fin": 1, "gap": 1}, "source": "the design in use"}
    named = {"values": {"fin": 6, "gap": 0}, "source": "a corner"}
    fits = _with_named(named, design_variables=integer, baseline=base, search_method="exhaustive",
                       evaluation_budget={"starts": 2, "per_start": 40})
    assert search.named_count(fits) == 0 and search.search_share(fits, 49) == (49, search.least_evaluations(fits))
    too_many = _with_named(named, design_variables=integer, baseline=base, search_method="exhaustive",
                           evaluation_budget={"starts": 2, "per_start": 20})
    assert search.named_count(too_many) == 1, "it falls back to a local search, which evaluates the named design apart"



def _drive(block: dict[str, Any], record: dict[str, Any], rows: list[dict[str, Any]],
           answer: Callable[[dict[str, Any]], dict[str, Any]], stop_after: int | None = None) -> dict[str, Any]:
    """The real check, answered by ``answer``; after ``stop_after`` answers its time runs out (``{"stop": "time"}``)."""
    gen = optimum_check.check(block, record, rows)
    count = 0

    def one(cell: dict[str, Any]) -> dict[str, Any]:
        nonlocal count
        count += 1
        if stop_after is not None and count > stop_after:
            return {"stop": "time"}
        try:
            values = dict(answer(cell))
        except RuntimeError as exc:
            return {"failed": str(exc)}
        return {"values": values, "trials": [values]}

    request = next(gen)
    try:
        while True:
            request = gen.send([one(r["cell"]) for r in request["requests"]] if request.get("kind") == "evaluate_many"
                               else one(request["cell"]))
    except StopIteration as done:
        return done.value


def _scan_named_candidate(answer: Callable[[dict[str, Any]], dict[str, Any]],
                          **changes: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """A coarse scan whose best is the design the plan names (fin 5, gap 0), so it is one of the check's candidates, while
    the search's own best is another design (fin 6, gap 0)."""
    block = _with_named({"values": {"fin": 5.0, "gap": 0.0}, "source": "a corner"},
                        grid={"fin": [1.0, 5.0], "gap": [0.0, 1.0]}, evaluation_budget={"starts": 2, "per_start": 6},
                        **changes)
    outcome = _run_with_scan(search.search(block, seed=0, results=["mass"]), answer)
    record = search.best_design(outcome, block, seed=0)
    assert record["best"]["design"] == {"fin": 6.0, "gap": 0.0}
    assert {"fin": 5.0, "gap": 0.0} in [c["design"] for c in optimum_check.candidates(block, outcome["rows"], 5)]
    return block, record, outcome


def _named_fails_finer(cell: dict[str, Any]) -> dict[str, Any]:
    if cell["fin"] == 5.0 and cell["gap"] == 0.0 and cell["mesh"] < 0.4:
        raise RuntimeError("no value")
    return _peak(cell)


def _breaks_finer(cell: dict[str, Any]) -> dict[str, Any]:
    base = cell["fin"] == 1.0 and cell["gap"] == 1.0
    return {"peak": _peak(cell)["peak"], "mass": 3.0 if (base or cell["mesh"] >= 0.4) else 20.0}


def test_a_named_design_that_is_one_of_the_candidates_is_never_called_the_search_s_best(tmp_path: Path) -> None:
    """The named design is one of the check's candidates (the scan's best), not the search's own pick. Whether the check
    is cut short, finishes with the named design failing at a finer level, or finishes with no searched design meeting
    the limit, the headline and the one line state the search's best against it at the search's settings."""
    limits = [{"quantity": "mass", "limit": "<= 10", "unit": "g"}]
    cases = [("unverified", _peak, 1, {}), ("verified", _named_fails_finer, None, {}),
             ("infeasible", _breaks_finer, None, {"constraints": limits})]
    for verdict, answer, stop, changes in cases:
        block, record, outcome = _scan_named_candidate(answer, **changes)
        check = _drive(block, record, outcome["rows"], answer, stop_after=stop)
        assert check["verdict"] == verdict
        assert not any(e.get("search_pick") for e in check["references"])
        said = report.search_outcome(record, check)
        line = report.summary_line(_write(tmp_path / verdict, record, check))
        for text in (said, line):
            assert "is the design the plan names" not in text, (verdict, text)
            assert ("best design the search found is better than the baseline's design with fin = 5, gap = 0 at the "
                    "search's settings (not compared at finer settings") in text, (verdict, text)
            assert "the design reported is the search's" in text, (verdict, text)
    # The search's pick gives no value at a finer level, so the check reports the named candidate in its place: it is said
    # to be one the search found that the plan names, never the search's own best.

    def pick_fails(cell: dict[str, Any]) -> dict[str, Any]:
        if cell["fin"] == 6.0 and cell["gap"] == 0.0 and cell["mesh"] < 0.4:
            raise RuntimeError("no value")
        return _peak(cell)

    block, record, outcome = _scan_named_candidate(pick_fails)
    check = _drive(block, record, outcome["rows"], pick_fails)
    assert check["best"]["design"] == {"fin": 5.0, "gap": 0.0} and check["best"]["replaces_search_best"] is True
    line = report.summary_line(_write(tmp_path / "replaced", record, check))
    for text in (report.search_outcome(record, check), line):
        assert "is the design the plan names" not in text, text
        assert "he design reported is one the search found, and the plan names it (the baseline's design with fin = 5, " \
               "gap = 0)" in text, text


def test_a_named_design_lifts_the_verdict_only_with_a_sentence_that_says_no_searched_design_met_the_limits(
        tmp_path: Path) -> None:
    """The verdict describes the design reported. When that is the plan's named design because no design the search found
    meets the limits, every sentence that carries the verdict says the design that meets them is the one the plan names
    and that no searched design does; the same study without the named design is ``infeasible``."""
    limits = [{"quantity": "mass", "limit": "<= 10", "unit": "g"}]
    block = _with_named({"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"}, constraints=limits,
                        evaluation_budget={"starts": 2, "per_start": 6})
    _outcome, record, check = _together(block, _limited, ["mass"])
    assert check["verdict"] == "verified" and check["best"]["reference"] is True
    assert check["best"]["only_named"] == "limits"
    said = ("the design that meets every limit at the finest settings is one the plan names (fin = 6, gap = 0); no design "
            "the search found meets them")
    assert said[0].upper() + said[1:] in check["says"], check["says"]
    assert said in check["checks"]["constraints"]["says"] and "next best" not in check["checks"]["constraints"]["says"]
    named = ("he design that meets every limit at the finest settings is one the plan names, the baseline's design with "
             "fin = 6, gap = 0; no design the search found meets them")
    assert report.search_outcome(record, check).startswith("T" + named + ". It is better than the baseline")
    root = _write(tmp_path / "named", record, check)
    line = report.summary_line(root)
    assert "; t" + named in line, line
    assert "T" + named in report.section(root, block)
    # The same study without the named design: no design meets every limit.
    plain = _block(constraints=limits, evaluation_budget={"starts": 2, "per_start": 6})
    _o, r0, c0 = _together(plain, _limited, ["mass"])
    assert c0["verdict"] == "infeasible" and "plan names" not in report.search_outcome(r0, c0)
    # A named design reported because it is better than the search's best: said so, not as the only one meeting the limits.
    better, _record, _asked = _checked(NAMED)
    assert better["best"]["reference"] is True and not better["best"].get("only_named")
    assert "meets every limit at the finest settings is one the plan names" not in better["says"]
    # No limit at all, and no design the search found gives a value at the finest settings: said so, never as a limit.

    def no_value(cell: dict[str, Any]) -> dict[str, Any]:
        kept = (cell["fin"], cell["gap"]) in ((6.0, 0.0), (1.0, 1.0))
        if not kept and cell["mesh"] < 0.4:
            raise RuntimeError("no value")
        return _peak(cell)

    free = _with_named({"values": {"fin": 6.0, "gap": 0.0}, "source": "a corner"},
                       evaluation_budget={"starts": 2, "per_start": 6})
    _o, r1, c1 = _together(free, no_value, ["mass"])
    assert c1["best"]["reference"] is True and c1["best"]["only_named"] == "no_value"
    alone = ("the only design evaluated at the finest settings beside the baseline is one the plan names (fin = 6, "
             "gap = 0); no design the search found could be evaluated there")
    assert alone[0].upper() + alone[1:] in c1["says"], c1["says"]
    [entry] = c1["references"]
    assert entry["reported_because"] == "no design the search found could be evaluated at the finest settings"
    said = report.search_outcome(r1, c1)
    line = report.summary_line(_write(tmp_path / "no_value", r1, c1))
    for text in (said, line, c1["says"]):
        assert "limit" not in text, text
    assert said.startswith("The only design evaluated at the finest settings beside the baseline is one the plan names, "
                           "the baseline's design with fin = 6, gap = 0; no design the search found could be evaluated "
                           "there."), said


def test_a_check_cut_short_after_every_level_ran_is_said_alike_in_the_headline_and_the_one_line(tmp_path: Path) -> None:
    block = _block(evaluation_budget={"starts": 2, "per_start": 6})
    outcome = _search(block, _peak, ["mass"])
    record = search.best_design(outcome, block, seed=0)
    check = _drive(block, record, outcome["rows"], _peak, stop_after=6)
    assert check["verdict"] == "unverified" and check["best"]["status"] == ["ok", "ok"]
    partly = "checked at finer numerical settings, but not every part of the check could be done"
    assert partly in report.search_outcome(record, check)
    root = _write(tmp_path, record, check)
    line = report.summary_line(root)
    assert partly in line and "not checked at finer numerical settings" not in line, line
    assert partly in report.write_note(root)


def test_a_pass_at_a_named_design_the_time_cut_short_says_its_runs() -> None:
    rows = [{"cell": {"fin": 6.0, "gap": 0.0, "mesh_free": s}, "alternative": {}, "design": {"fin": 6.0, "gap": 0.0},
             "at": "best", "named": True} for s in (1.0, 2.0, 3.0)]
    says = search.at_best_says({"done": True, "runs": 4, "rows": rows, "runs_each": {"a": 4, "b": 3, "c": 1}})
    assert says == ("Each setting was run again at the design reported, one the plan names (not one the search found) "
                    "(4 runs each, on seeds the search did not use; 3 runs at 1 and 1 run at 1 of the 3 settings: the "
                    "time left cut off the rest)."), says
