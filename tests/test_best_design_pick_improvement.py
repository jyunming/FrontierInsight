"""What FI says of a search whose alternatives were only partly searched, and of a value that is a pick (core/best_design_report.py).

Two faults are fixed here. The note for the paper's writer said nothing of which compared alternatives were searched on
their own, so a writer could say that every family was searched when only one was. And the row "at the search's settings"
printed the difference between the best design's value (the largest of many evaluations) and one evaluation of the
baseline as an improvement. Neutral made-up topics: cups and mugs, their yield.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core import best_design_report as report

SHAPES = ["cup", "mug", "jug", "bowl", "pot", "vase", "urn", "tin"]


def _alt(shape: str, dose: float, kind: str) -> dict[str, Any]:
    return {"level": {"shape": shape, "dose": dose}, "kind": kind, "evaluations": 5 if kind == "searched" else 0}


def _record(kinds: list[str], *, picked: bool = True, entry: str | None = "run_trial") -> dict[str, Any]:
    pick = {"among": 40, "scan": 0, "of": 40, "distinct": 30, "error": 0.04, "evaluation": 7}
    alts = [_alt(SHAPES[i % len(SHAPES)], 1.0 + i // len(SHAPES), k) for i, k in enumerate(kinds)]
    levels = [{"level": a["level"], "evaluations": a["evaluations"],
               "best": {"design": {"a": 1.5}, "objective": 10.0 + i * 0.1, "evaluation": i + 1,
                        **({"picked": pick} if picked else {})}} for i, a in enumerate(alts)]
    best = {"design": {"a": 1.5}, "objective": 10.5, "level": alts[0]["level"], "evaluation": 7}
    if picked:
        best["picked"] = pick
    rec = {
        "objective": {"quantity": "yield", "unit": "kg", "direction": "maximise"},
        "baseline": {"design": {"a": 1.0}, "objective": 10.0},
        "best": best,
        "improvement": {"value": 0.5},
        "evaluations": {"search": 40, "budget": 100, "stopped_because": "converged"},
        "method": {"requested": "bounded_local", "used": "bounded_local", "why": ""},
        "compared": {"conditions": ["shape", "dose"], "levels": levels, "comparison": {"alternatives": alts}},
    }
    if entry:
        rec["entry"] = entry
    return rec


def _use(monkeypatch, best: dict[str, Any], check: dict[str, Any] | None = None) -> None:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": best, "optimum_check": check})
    monkeypatch.setattr(report, "account_note", lambda _root: "")


def _checked() -> dict[str, Any]:
    return {"verdict": "verified", "passed": True, "says": "Checked.",
            "settings": {"named": True, "levels": [{"mesh": 0.25}, {"mesh": 0.125}]},
            "best": {"design": {"a": 1.5}, "objective": {"search": 10.5, "check": [10.42, 10.41]},
                     "status": ["ok", "ok"], "replaces_search_best": False},
            "baseline": {"design": {"a": 1.0}, "objective": {"search": 10.0, "check": [10.0, 10.0]}},
            "improvement": {"value": 0.41}, "checks": {}}


def test_the_note_says_which_values_were_searched_and_which_were_not(monkeypatch) -> None:
    """Three of eight alternatives were searched: the writer is told how many, and which values of each setting."""
    _use(monkeypatch, _record(["searched"] * 3 + ["not_searched"] * 5))
    note = report.write_note(Path("."))
    assert "Only 3 of the 8 alternatives compared were searched on their own." in note
    assert "shape: searched cup, mug and jug; not searched bowl, pot, vase, urn and tin" in note
    assert "dose: " not in note  # every value of dose has a searched alternative
    assert "their numbers are the starting design's" in note


def test_the_note_names_at_most_six_values_of_a_setting(monkeypatch) -> None:
    kinds = ["searched"] + ["not_searched"] * 7
    best = _record(kinds)
    for a in best["compared"]["comparison"]["alternatives"]:
        a["level"]["dose"] = 1.0
    _use(monkeypatch, best)
    note = report.write_note(Path("."))
    assert "not searched mug, jug, bowl, pot, vase, urn and 1 more" in note


def test_the_note_is_silent_when_all_or_none_were_searched(monkeypatch) -> None:
    for kinds in (["searched"] * 4, ["not_searched"] * 4):
        _use(monkeypatch, _record(kinds))
        assert "were searched on their own" not in report.write_note(Path("."))


def test_a_pick_prints_no_improvement_over_one_evaluation_of_the_baseline(monkeypatch) -> None:
    """The value at the search's settings is the largest of 40 evaluations: its difference from the baseline's one
    evaluation is not an improvement, and the section says why under the table."""
    _use(monkeypatch, _record(["searched"] * 2), _checked())
    text = report.section(Path("."))
    row = next(x for x in text.splitlines() if x.startswith("| at the search's settings"))
    assert row.endswith("| 10 | 10.5 |  |"), row
    assert "0.5 kg" not in row
    assert "The improvement at the search's settings is not printed: yield of the best design there is the largest of 40" in text
    finest = next(x for x in text.splitlines() if x.startswith("| at the finest settings"))
    assert "0.41 kg" in finest


def test_a_value_that_is_not_a_pick_keeps_its_improvement(monkeypatch) -> None:
    """A deterministic search (no recorded pick and no randomness) prints exactly what it printed before."""
    _use(monkeypatch, _record(["searched"] * 2, picked=False, entry=None), _checked())
    text = report.section(Path("."))
    row = next(x for x in text.splitlines() if x.startswith("| at the search's settings"))
    assert row.endswith("| 10 | 10.5 | 0.5 kg |"), row
    assert "is not printed" not in text


def test_the_best_design_marked_in_the_table_gets_its_own_measured_value(monkeypatch) -> None:
    """Many alternatives are one table; the mark of the best design found says what the check measured of that design."""
    _use(monkeypatch, _record(["searched"] * 7), _checked())
    text = report.section(Path("."))
    mark = next(x for x in text.splitlines() if "the best design found" in x and x.startswith("|"))
    assert "(the best design found; evaluated again by the check: 10.41 kg at the finest settings)" in mark, mark
    _use(monkeypatch, _record(["searched"] * 7), None)
    assert "(the best design found)" in report.section(Path("."))
