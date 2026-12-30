"""The paper's *Best design found* section is written for the paper's reader: no file path, no FI identifier of a
search method, and no negative zero (``core/best_design_report.py``). Neutral made-up records."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core import best_design_report as report


def _best(method: str = "bounded_local", why: str = "", improvement: float = 0.5) -> dict:
    return {
        "objective": {"quantity": "yield", "unit": "kg", "direction": "maximise"},
        "baseline": {"design": {"a": 1.0}, "objective": 10.0},
        "best": {"design": {"a": 1.5}, "objective": 10.5},
        "improvement": {"value": improvement},
        "evaluations": {"search": 40, "budget": 100, "stopped_because": "converged"},
        "method": {"requested": method, "used": method, "why": why},
    }


def _section(monkeypatch, best: dict, check: dict | None = None) -> str:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": best, "optimum_check": check})
    return report.section(Path("."))


def test_the_section_names_no_file(monkeypatch) -> None:
    text = _section(monkeypatch, _best())
    assert "FI's own record of the search" in text
    for path in ("results/", "raw/", "needs/", ".json", ".jsonl"):
        assert path not in text


@pytest.mark.parametrize("method_id", ["bounded_local", "global_then_local", "exhaustive",
                                       "scipy:differential_evolution", "optuna:tpe", "something_new"])
def test_the_section_names_no_method_id(monkeypatch, method_id: str) -> None:
    text = _section(monkeypatch, _best(method=method_id))
    assert method_id not in text
    assert re.search(r"Method: \S", text)


def test_a_known_method_reads_as_what_it_does() -> None:
    assert report.method_name("bounded_local").startswith("a local search")
    assert "SciPy" in report.method_name("scipy:differential_evolution")
    assert report.method_name("") == report.method_name("never_seen_before")


def test_an_id_inside_the_reason_is_replaced(monkeypatch) -> None:
    text = _section(monkeypatch, _best(method="exhaustive", why="too many values; the built-in bounded_local search was used"))
    assert "bounded_local" not in text and "exhaustive" not in text
    assert "a local search inside the ranges" in text


def test_a_negative_zero_prints_as_zero(monkeypatch) -> None:
    assert report._fmt(-0.0) == "0"
    assert report._fmt(-0.00001) == "-1e-05"
    assert report._fmt(-0.5) == "-0.5"
    text = _section(monkeypatch, _best(improvement=-0.0))
    assert not re.search(r"(?<![\d.])-0(?:\.0+)?(?![\d.e])", text)


def test_the_one_line_for_a_zero_improvement(monkeypatch) -> None:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(improvement=-0.0), "optimum_check": None})
    line = report.summary_line(Path("."))
    assert "-0" not in line and "no better than the baseline" in line


def test_the_starting_points_said_are_those_that_ran_not_the_plans_count(monkeypatch) -> None:
    best = _best(method="global_then_local")
    best["evaluations"].update(starts=6, per_start=10)
    best["starts"] = [{"start": 0, "evaluations": 30, "stopped_because": "budget"}]
    text = _section(monkeypatch, best)
    assert "for each of 6 starting points; the local search ran from 1 starting point)" in text
    best["starts"] = [{"start": k} for k in range(6)]
    assert "the local search ran from" not in _section(monkeypatch, best), "as planned: nothing more to say"


# ---- one "Best design found" heading in the paper -----------------------------------------------------------------

_PAPER = ("# A study\n\n## Abstract\n\nA.\n\n## Results\n\nThe search ran.\n\n## Best design found\n\n"
          "The writer's reading of the best design.\n\n## Discussion\n\nIt worked.\n\n---\n\n## References\n\n1. x\n")


def _headings_named(text: str, name: str) -> int:
    return sum(1 for ln in text.split("\n") if re.match(r"^#{1,6}[ \t]+(?:\d+(?:\.\d+)*\.?\s+)?" + name + r"[ \t]*$", ln))


def test_a_writer_section_of_fis_heading_keeps_one_heading_with_fis_record_at_its_end(monkeypatch) -> None:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": None})
    text = report.for_paper(Path("."), None, _PAPER)
    out = report.mark_paper(_PAPER, text)
    assert _headings_named(out, report.HEADING) == 1, out
    # The writer's text stays under its heading, outside the markers; FI's record ends the section, before the discussion.
    assert (out.index("## Best design found") < out.index("The writer's reading") < out.index(report.BEGIN)
            < out.index("The numbers from here to the end of this section are read from the record of the search") < out.index(report.END)
            < out.index("## Discussion"))
    # Every later draft: FI's record goes in again, once, and the writer's section is kept as it is.
    assert report.mark_paper(out, report.for_paper(Path("."), None, out)) == out
    # The claim check leaves FI's part out when it is exactly FI's, as for a section with its own heading.
    stripped = report.strip_for_checks(out, report.for_paper(Path("."), None, out))
    assert report.BEGIN not in stripped and "The writer's reading" in stripped
    # The writer's section taken out in a later draft: FI's own section, with its heading, before the discussion.
    gone = out.replace("## Best design found\n\nThe writer's reading of the best design.\n\n", "")
    again = report.mark_paper(gone, report.for_paper(Path("."), None, gone))
    assert _headings_named(again, report.HEADING) == 1
    assert again.index(report.BEGIN) < again.index("## Best design found") < again.index("## Discussion")
    assert "The numbers in this section are read from the record of the search" in again


@pytest.mark.parametrize("heading", ["## 4. Best design found", "### Best design found", "## Best Design Found"])
def test_the_writers_heading_is_found_by_fis_heading_whatever_its_number_level_or_case(monkeypatch, heading: str) -> None:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": None})
    paper = _PAPER.replace("## Best design found", heading)
    out = report.mark_paper(paper, report.for_paper(Path("."), None, paper))
    assert sum(1 for ln in out.split("\n") if re.match(r"^#+\s+(?:\d+\.\s+)?best design found\s*$", ln, re.I)) == 1, out
    assert out.index(heading) < out.index(report.BEGIN) < out.index("## Discussion")


def test_a_heading_in_a_code_block_or_in_other_words_is_not_the_writers_section(monkeypatch) -> None:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": None})
    fenced = _PAPER.replace("## Best design found\n\nThe writer's reading of the best design.\n\n",
                            "```\n## Best design found\n```\n\n")
    out = report.mark_paper(fenced, report.for_paper(Path("."), None, fenced))
    assert "The numbers in this section are read from the record of the search" in out and out.count("## Best design found") == 2
    other = _PAPER.replace("## Best design found", "## The best design found by the search")
    out = report.mark_paper(other, report.for_paper(Path("."), None, other))
    assert "The numbers in this section are read from the record of the search" in out
    assert out.index("## The best design found by the search") < out.index(report.BEGIN) < out.index("## Discussion")


def test_a_writer_section_of_fis_heading_after_the_discussion_takes_fis_record_there(monkeypatch) -> None:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": None})
    paper = ("# A study\n\n## Results\n\nR.\n\n## Discussion\n\nD.\n\n## Best design found\n\nW.\n\n---\n\n"
             "## References\n\n1. x\n")
    out = report.mark_paper(paper, report.for_paper(Path("."), None, paper))
    assert _headings_named(out, report.HEADING) == 1
    rule = out.index("\n---\n")
    assert out.index("W.") < out.index(report.BEGIN) < out.index(report.END) < rule < out.index("## References")


def test_the_writer_is_told_the_heading_is_fis(monkeypatch) -> None:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": None})
    note = report.write_note(Path("."))
    assert f'"{report.HEADING}"' in note and "do not give a section of your own that heading" in note


def test_the_writer_is_told_a_search_s_best_value_is_only_a_bound(monkeypatch) -> None:
    """A paper called a hypothesis refuted because a search found no value past a level, while FI's own check said the
    starting points disagreed: the best a search reached never shows that nothing does better."""
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": None})
    note = report.write_note(Path("."))
    assert "a lower bound on the largest value" in note and "a hypothesis that one exists is refuted" in note
    assert "starting points found different best designs" not in note
    lowest = _best()
    lowest["objective"]["direction"] = "minimise"
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": lowest, "optimum_check": None})
    assert "an upper bound on the smallest value" in report.write_note(Path("."))


def test_the_writer_is_told_when_the_starting_points_disagreed(monkeypatch) -> None:
    check = {"verdict": "verified", "passed": False,
             "checks": {"starts": {"status": "failed", "says": "the starting points found different designs"}}}
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": check})
    note = report.write_note(Path("."))
    assert "starting points found different best designs, so even the search's own best is not settled" in note


def test_a_search_that_evaluated_every_combination_is_not_called_a_bound(monkeypatch) -> None:
    """Every combination evaluated and none failed: none of them does better at the search's settings. It is not only a
    bound; a search that failed some, or compared alternatives, still is."""
    whole = _best(method="exhaustive")
    whole["evaluations"] = {"search": 12, "budget": 100, "stopped_because": "finished", "failed": 0}
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": whole, "optimum_check": None})
    note = report.write_note(Path("."))
    assert "evaluated every combination of the designs it searched" in note
    assert "never that no design outside those combinations could" in note
    assert "a lower bound on the largest value" not in note
    whole["evaluations"]["failed"] = 2
    assert "a lower bound on the largest value" in report.write_note(Path("."))


def test_a_single_starting_point_is_not_said_to_disagree(monkeypatch) -> None:
    """``unverified`` is one start, or starts with nothing to compare: nothing disagreed."""
    check = {"verdict": "unverified", "passed": False, "checks": {"starts": {"status": "unverified"}}}
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": check})
    assert "starting points found different best designs" not in report.write_note(Path("."))


def test_an_exhaustive_search_with_designs_that_broke_a_limit_says_so(monkeypatch) -> None:
    """The best is chosen among the designs that meet every limit: one that broke a limit may give a better objective, and
    with none that meets them there is no best to compare with."""
    whole = _best(method="exhaustive")
    whole["evaluations"] = {"search": 12, "budget": 100, "stopped_because": "finished", "failed": 0, "infeasible": 3}
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": whole, "optimum_check": None})
    assert "say that none of those that meet every limit does better" in report.write_note(Path("."))
    whole["best"] = None
    assert "evaluated every combination" not in report.write_note(Path("."))


def test_better_than_the_baseline_is_the_check_s_own_test_not_the_sign_of_the_difference() -> None:
    """A design ahead of the baseline by less than the bar the check holds "better" to is not called better; one the
    check ran at every finer level is said to have been checked there, with a part of the check left undone."""
    best = {"objective": {"quantity": "peak", "direction": "minimise"}, "best": {"design": {"a": 5.0}, "objective": 35.0},
            "baseline": {"design": {"a": 1.0}, "objective": 40.0}, "improvement": {"value": 5.0, "better": True}}
    check = {"verdict": "unverified", "best": {"design": {"a": 5.0}, "status": ["ok", "ok"]},
             "improvement": {"value": 0.02, "shown": False}, "checks": {"refinement": {"status": "passed"}}}
    assert report.search_outcome(best, check) == "The search did not find a design shown to be better than the baseline."
    check["improvement"]["shown"] = True
    assert report.search_outcome(best, check) == ("The best design the search found is better than the baseline (checked "
                                                  "at finer numerical settings, but not every part of the check could be "
                                                  "done).")
    # Without the check's own word that the finer levels ran (a plan with no numerical setting), it was not checked there.
    check["checks"]["refinement"]["status"] = "not_checked"
    assert report.search_outcome(best, check) == ("The best design the search found is better than the baseline (the best "
                                                  "design could not be checked at finer numerical settings).")


@pytest.mark.parametrize("check", [{"verdict": "unverified", "passed": False}, {"verdict": "verified", "passed": False},
                                   {"verdict": "unverified", "passed": False, "settings": {"named": None}},
                                   {"verdict": "unverified", "passed": False, "settings": None}])
def test_a_check_not_passed_is_left_to_fis_section_not_to_the_writer(monkeypatch, check: dict) -> None:
    """The writer was told to "say what the check found" and moved what the best design's check found onto the study's
    check at finer settings: FI's section states it, and the writer refers to it there. The study's check is named by
    the name the study's own note gives it, and only when the plan has one (numerical settings)."""
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": check})
    study = "FI's check of the study's results at finer numerical settings"
    note = report.write_note(Path("."), study_check=study)
    assert "say what the check found" not in note
    assert (f"FI's section states what this check found: refer to it there, and never give it as {study}, which is a "
            "different check.") in note
    assert "never optimal or the best possible." in note
    # No numerical settings in the plan: there is no study check to keep it apart from.
    alone = report.write_note(Path("."))
    assert "FI's section states what this check found: refer to it there." in alone
    assert "study's results" not in alone and "a different check" not in alone


def test_a_check_that_passed_says_nothing_of_it(monkeypatch) -> None:
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(),
                                                          "optimum_check": {"verdict": "verified", "passed": True}})
    note = report.write_note(Path("."))
    assert "Not every check of the best design passed" not in note and "FI's section states what this check found" \
        not in note


def test_the_note_names_the_best_design_s_check_as_the_best_design_s(monkeypatch) -> None:
    """The note's list of what FI's section holds names the best design's check as that design's, never as "the check
    at finer settings", the words a writer uses for the study's check."""
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _best(), "optimum_check": None})
    note = report.write_note(Path("."))
    assert "its check of the best design at finer settings" in note and "the check at finer settings" not in note


def _compared_best() -> dict:
    """A search over two alternatives (cup, mug) whose pick (a = 1.5) is at cup."""
    return {**_best(), "best": {"design": {"a": 1.5}, "objective": 10.5, "level": {"shape": "cup"}},
            "compared": {"levels": [
                {"level": {"shape": "cup"}, "best": {"design": {"a": 1.5}, "objective": 10.5}, "evaluations": 20},
                {"level": {"shape": "mug"}, "best": {"design": {"a": 1.2}, "objective": 10.2}, "evaluations": 20}]}}


def _kept_check(**best: object) -> dict:
    """FI's check (its full record) reporting another of the search's best designs (a = 1.25) than the pick."""
    return {"verdict": "unverified", "says": "The design reported is another of the search's best designs.",
            "best": {"design": {"a": 1.25}, "objective": {"search": 10.4, "check": [10.3, 10.35]},
                     "status": ["ok", "ok"], "replaces_search_best": True, **best},
            "baseline": {"design": {"a": 1.0}, "objective": {"search": 10.0, "check": [10.0, 10.0]}},
            "improvement": {"value": 0.35, "search": 0.4, "shown": False}, "checks": {}}


KEPT_LINE = ("- shape = cup (the design reported is from here): yield = 10.4 kg at the design reported (the table above); "
             "the search's own best here gave 10.5 kg at the search's settings; 20 evaluation(s).")
LOOKED_ONLY = ("The values in this list are at the search's settings; FI's check of the best design at finer settings "
               "looked only at the designs of shape = cup.")
PICK_LINE = "- shape = cup (the best design found is here): yield = 10.5 kg at a = 1.5; 20 evaluation(s)."


def test_the_marked_alternative_shows_the_design_the_check_kept(monkeypatch) -> None:
    """The alternative of the design reported is marked with that design's own value, not the search's pick's, and the
    pick's value is named as the search's own; the list says its values are at the search's settings when the check
    compared no alternative at finer settings and a line has no words of its own (tests/test_best_design_picked_value.py)."""
    text = _section(monkeypatch, _compared_best(), _kept_check())
    assert KEPT_LINE in text, text
    assert "best design found is here" not in text
    assert LOOKED_ONLY in text
    # The check compared the alternatives at finer settings: its own statement says how they stand there.
    checked = _section(monkeypatch, _compared_best(), {**_kept_check(), "alternatives": {"checked": True}})
    assert KEPT_LINE in checked and LOOKED_ONLY not in checked
    # A design the plan names that the check reported: the same marker.
    named = _section(monkeypatch, _compared_best(), _kept_check(reference=True))
    assert KEPT_LINE in named and LOOKED_ONLY in named
    # A named design not evaluated at the search's settings: no value is printed for it.
    unvalued = _kept_check(reference=True)
    unvalued["best"]["objective"]["search"] = None
    assert ("- shape = cup (the design reported is from here): the design reported is in the table above; the search's "
            "own best here gave 10.5 kg at the search's settings; 20 evaluation(s).") in _section(
                monkeypatch, _compared_best(), unvalued)
    # known negatives: the check kept the search's pick, or there is no check: the marker and the line as they were.
    for check in (_kept_check(design={"a": 1.5}, replaces_search_best=False), None):
        same = _section(monkeypatch, _compared_best(), check)
        assert PICK_LINE in same and "the design reported is from here" not in same and LOOKED_ONLY not in same


def test_the_replacement_sentence_does_not_say_the_pick_failed(monkeypatch) -> None:
    text = _section(monkeypatch, _compared_best(), _kept_check())
    assert "did not hold" not in text
    assert ("The design reported is not the one the search chose (a = 1.5): FI's check of the best design at finer "
            "settings reported another of the search's best designs (see the check below).") in text


def test_a_check_with_no_finer_settings_is_not_said_to_have_looked_at_finer_settings(monkeypatch) -> None:
    """The plan names no numerical setting, so the check evaluated the designs again at the search's own settings
    (``settings.named`` false): the section's sentences on the design reported say "FI's check", never "at finer
    settings"; a check that had finer settings keeps the words."""
    plain = {**_kept_check(), "settings": {"named": False}}
    text = _section(monkeypatch, _compared_best(), plain)
    assert "at finer settings" not in text, text
    assert ("The design reported is not the one the search chose (a = 1.5): FI's check reported another of the search's "
            "best designs (see the check below).") in text
    assert ("The values in this list are at the search's settings; FI's check looked only at the designs of shape = "
            "cup.") in text
    # known positive: the check had finer settings: the words stay.
    finer = _section(monkeypatch, _compared_best(), {**_kept_check(), "settings": {"named": True}})
    assert LOOKED_ONLY in finer and "FI's check of the best design at finer settings reported another" in finer


def _only_start_best(count: int = 1, compared: bool = True) -> dict:
    """A search over two alternatives (cup, mug) whose winner, cup, recorded only its start (FI's own count: one
    evaluation, its best is the baseline) before the time limit; mug's search evaluated 20 designs and found a worse one.
    ``compared=False``: one search, no alternatives."""
    start = {"a": 1.0}
    record = {**_best(improvement=0.0), "best": {"design": dict(start), "objective": 10.0},
              "baseline": {"design": dict(start), "objective": 10.0},
              "evaluations": {"search": count, "budget": 100, "stopped_because": "time"}}
    if compared:
        record["best"]["level"] = {"shape": "cup"}
        record["evaluations"] = {"search": count + 20, "budget": 200, "stopped_because": "time"}
        record["compared"] = {"levels": [
            {"level": {"shape": "cup"}, "best": {"design": dict(start), "objective": 10.0},
             "baseline": {"design": dict(start), "objective": 10.0}, "evaluations": count, "budget": 100,
             "stopped_because": "time"},
            {"level": {"shape": "mug"}, "best": {"design": {"a": 1.2}, "objective": 9.0},
             "baseline": {"design": dict(start), "objective": 8.0}, "evaluations": 20, "budget": 100,
             "stopped_because": "budget"}]}
    return record


ONLY_START_MARK = ("- shape = cup (the best value recorded is here; its search reached the time limit before it evaluated "
                   "any design but the starting design): yield = 10 kg at a = 1; 1 evaluation(s).")


def test_a_winner_whose_search_recorded_only_its_start_is_never_called_the_best_design_found(monkeypatch) -> None:
    """FI's own count says the winner's search evaluated only its start: the alternatives list marks it as the best value
    recorded and says why, "Limits of this result" says the design is the starting design, and the opening line does
    not call it a best design found (the rule the rows and the record's sentence follow). Known negatives: a winner whose
    search evaluated a second design, and a stored count of none, keep the best design found."""
    failing = {"verdict": "not_better", "passed": False, "checks": {}}
    for check in (None, failing):
        text = _section(monkeypatch, _only_start_best(), check)
        assert ONLY_START_MARK in text, text
        assert "best design found" not in text.split("**What was optimised.**", 1)[0], text
        limits = text.split("**Limits of this result.**", 1)[1]
        assert "best design the search found" not in limits and "best design found" not in limits, limits
        if check is failing:
            assert limits.startswith(" Not every check passed (see above), and the search of shape = cup reached the "
                                     "time limit before it evaluated any design but its starting design, so this is "
                                     "the starting design, not one shown to be the best there is."), limits
    opening = _section(monkeypatch, _only_start_best(), None).split("**What the search found.**", 1)[1].split("\n", 1)[0]
    assert opening.strip() == ("The search did not find a design better than the baseline; the search of shape = cup "
                               "reached the time limit before it evaluated any design but its starting design."), opening
    alone = _section(monkeypatch, _only_start_best(compared=False), failing)
    assert "Not every check passed (see above), and the search reached the time limit before it evaluated any design " \
           "but its starting design, so this is the starting design" in alone, alone
    # A design FI's check reported in place of the search's pick (one the plan names, or another the search kept): the
    # section reports that design, so it is not said to be the starting design.
    for reported in (_kept_check(reference=True), _kept_check()):
        text = _section(monkeypatch, _only_start_best(), {**reported, "passed": False})
        assert "so this is the starting design" not in text and "best value recorded is here" not in text, text
        assert "(the design reported is from here)" in text
    for negative in (_only_start_best(count=2), _only_start_best(count=0)):
        text = _section(monkeypatch, negative, failing)
        assert "(the best design found is here)" in text and "best value recorded is here" not in text
        assert "so this is the best design the search found" in text


def test_the_one_line_summary_says_a_winner_that_recorded_only_its_start_is_at_the_starting_design(monkeypatch) -> None:
    """The one line the CLI, the web page and VS Code show reads the same rule as the section: a winner whose search
    evaluated only its start is said to be at the starting design, with why. Known negatives: a search that evaluated a
    second design, and a design FI's check reported in place of the search's pick, keep the plain line."""
    monkeypatch.setattr(report, "records", lambda _root: {"best_design": _only_start_best(), "optimum_check": None})
    line = report.summary_line(Path("."))
    assert ("at the starting design: the search of shape = cup reached the time limit before it evaluated any design "
            "but its starting design") in line, line
    for best, check in ((_only_start_best(count=2), None), (_only_start_best(), {**_kept_check(), "passed": False})):
        monkeypatch.setattr(report, "records", lambda _root, b=best, c=check: {"best_design": b, "optimum_check": c})
        assert "at the starting design" not in report.summary_line(Path(".")), (best, check)
