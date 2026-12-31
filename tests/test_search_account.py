"""FI states its own search for the best design, from its own records (``core/best_design_report.py``
``search_account``): the conditions it held, what it used of each run, the design each setting ran at, and which design
variables the runs of the settings never read. The same sentences end the paper section's "How the search ran" paragraph
and go to the analysis, the writer, the claim check and the review, with a line that the plan's prose about a search is
not FI's record of what ran when FI adopted the search's block. A study with no search is unchanged. Neutral made-up
records: a heat-sink fin search. No model is called."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from core import best_design_report as report
from core import frozen_protocol
from core import optimise_search as search
from core import paper_facts
from core import results_by_setting
from core import trial_runner

NAMES = ("fin_pitch", "fin_height")


def _block(*, inside: bool = True, constraints: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    block: dict[str, Any] = {
        "objective": {"quantity": "peak_temp", "direction": "minimise", "unit": "K"},
        "design_variables": [{"name": "fin_pitch", "low": 1.0, "high": 5.0, "unit": "mm"},
                             {"name": "fin_height", "low": 10.0, "high": 40.0, "unit": "mm"}],
        "baseline": {"values": {"fin_pitch": 2.0, "fin_height": 20.0}},
        "constraints": list(constraints or []),
        "budget": 40,
        "grid": {"airflow": [1.0, 2.0, 3.0], "coating": ["bare", "black"]},
        "fixed": {"airflow": 2.0, "coating": "bare"},
    }
    if inside:
        block["in_each_run"] = {"load": [10, 20]}
    return block


def _best(conditions: list[str]) -> dict[str, Any]:
    return {
        "objective": {"quantity": "peak_temp", "unit": "K", "direction": "minimise"},
        "baseline": {"design": {"fin_pitch": 2.0, "fin_height": 20.0}, "objective": 350.0},
        "best": {"design": {"fin_pitch": 3.0, "fin_height": 30.0}, "objective": 340.0},
        "improvement": {"value": 10.0},
        "evaluations": {"search": 40, "budget": 40, "stopped_because": "budget"},
        "method": {"requested": "bounded_local", "used": "bounded_local"},
        "fixed": {"airflow": 2.0, "coating": "bare"},
        "compared": {"conditions": conditions, "levels": []},
    }


#: The best design the search found for each alternative (each coating): the pass at the best design gives each setting
#: its alternative's design, so the design varies across the settings, as in a study that compared alternatives.
BEST_OF = {"bare": {"fin_pitch": 3.0, "fin_height": 30.0}, "black": {"fin_pitch": 2.5, "fin_height": 25.0}}


def _at_best(done: bool = True) -> dict[str, Any]:
    if not done:
        return {"done": False, "why": "no time was left after the search and its check"}
    rows = [{"cell": {"airflow": a, "coating": c, **BEST_OF[c]}, "alternative": {"coating": c},
             "design": dict(BEST_OF[c]), "at": "best"} for a in (1.0, 2.0, 3.0) for c in ("bare", "black")]
    return {"done": True, "runs": 1, "rows": rows}


def _trials(reads: list[str] | None, design_of: Any = None) -> dict[str, Any]:
    """FI's trial record of the settings, built by FI's own runner (core/trial_runner.py ``summary_of``) from runs whose
    trials asked for ``reads`` (``None``: an older run, with no record of what the code read). ``design_of(coating)``: the
    design each setting ran at (its alternative's best design by default)."""
    runs = []
    for a in (1.0, 2.0, 3.0):
        for c in ("bare", "black"):
            cell = {"airflow": a, "coating": c, **(design_of or BEST_OF.__getitem__)(c)}
            row: dict[str, Any] = {"trial": 0, "status": "ok", "peak_temp": 340.0}
            if reads is not None:
                row["read"] = list(reads)
            runs.append(trial_runner.CellRun(key=trial_runner.cell_key(cell), cell=cell, planned=1, rows=[row]))
    return trial_runner.summary_of(runs)


def _study(root: Path, *, conditions: tuple[str, ...] = ("coating",), inside: bool = True, at_best: str = "done",
           reads: list[str] | None = None, outcome: str | None = "kept", best: bool = True,
           constraints: list[dict[str, Any]] | None = None) -> Path:
    """A finished search study's records in ``root``. ``reads``: the settings every trial of the pass asked for."""
    frozen_protocol.freeze(root, {"optimisation": _block(inside=inside, constraints=constraints)}, approved_by="test",
                           source="test")
    if best:
        (root / "results").mkdir(parents=True, exist_ok=True)
        (root / "results" / "best_design.json").write_text(json.dumps(_best(list(conditions))), encoding="utf-8")
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "raw" / "trials.json").write_text(json.dumps(_trials(reads)), encoding="utf-8")
    if at_best != "none":
        rec = _at_best(at_best == "done")
        if rec["done"]:  # as core/optimise.py ``run_at_best`` writes it: the hash of the trial record it wrote
            rec["trials_sha256"] = hashlib.sha256((root / "raw" / "trials.json").read_bytes()).hexdigest()
        path = root / search.AT_BEST_RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec), encoding="utf-8")
    if outcome is not None:
        (root / ".fi").mkdir(parents=True, exist_ok=True)
        (root / ".fi" / "search_block_asked.json").write_text(json.dumps({"outcome": outcome}), encoding="utf-8")
    return root


#: What each trial asks for when the code reads none of the design (only the conditions), and when it reads one of the
#: two design variables (fin_pitch) but not the other.
READS_NONE = ["airflow", "coating"]
READS_PITCH = ["airflow", "coating", "fin_pitch"]


def _account(root: Path) -> str:
    return " ".join(report.search_account(root, report.search_block(root)))


def _how_the_search_ran(root: Path) -> str:
    text = report.section(root, report.search_block(root))
    return next(line for line in text.split("\n") if line.startswith("**How the search ran.**"))


# ---- the conditions held: from the record of what the search compared ---------------------------------------------


def test_a_condition_the_search_compared_is_not_said_to_be_held(tmp_path: Path) -> None:
    root = _study(tmp_path, conditions=("coating", "airflow"))
    assert "FI's search ran with" not in _account(root)
    assert "did not search at" not in _how_the_search_ran(root)


def test_a_condition_the_search_did_not_compare_is_said_to_be_held(tmp_path: Path) -> None:
    root = _study(tmp_path, conditions=("coating",))
    line = _how_the_search_ran(root)
    assert "FI's search ran with airflow = 2 only; it did not search at airflow = 1 or 3." in line
    assert "coating = bare only" not in line, "coating was compared"


def test_two_held_conditions_are_both_named(tmp_path: Path) -> None:
    root = _study(tmp_path, conditions=())
    assert ("FI's search ran with airflow = 2 and coating = bare only; it did not search at airflow = 1 or 3, nor at "
            "coating = black.") in _account(root)


def test_the_settings_at_a_held_conditions_other_values_were_given_its_design(tmp_path: Path) -> None:
    root = _study(tmp_path, conditions=("coating",))
    assert "The settings at airflow = 1 and 3 were therefore given the design found at airflow = 2." in _account(root)


# ---- what the search used of each run ----------------------------------------------------------------------------


def test_the_values_each_run_returns_itself_are_not_said_to_be_searched(tmp_path: Path) -> None:
    root = _study(tmp_path)
    assert ("Each run was given one design and returned its results for each load (10, 20) itself; FI's search used only "
            "peak_temp from those runs, and every other result is what the runs returned, not a value FI searched "
            "for.") in _account(root)


def test_without_values_inside_each_run_the_search_used_only_its_objective(tmp_path: Path) -> None:
    root = _study(tmp_path, inside=False)
    account = _account(root)
    assert ("FI's search used only peak_temp; every other result is what the runs returned, not a value FI searched "
            "for.") in account
    assert "Each run was given one design" not in account


# ---- the design each setting ran at ------------------------------------------------------------------------------


def test_the_pass_at_the_best_design_is_said(tmp_path: Path) -> None:
    root = _study(tmp_path)
    assert ("Each setting was run again at the best design the search found for its alternative (1 run each, on seeds "
            "the search did not use).") in _account(root)


def test_a_pass_that_did_not_run_leaves_the_settings_at_the_start(tmp_path: Path) -> None:
    root = _study(tmp_path, at_best="not_done")
    account = _account(root)
    assert ("Each setting is at the starting design (the baseline), as the coarse scan ran it, not at the best design the "
            "search found: no time was left after the search and its check.") in account
    assert "were therefore given" not in account


def test_no_record_of_the_pass_says_nothing_about_it(tmp_path: Path) -> None:
    root = _study(tmp_path, at_best="none")
    account = _account(root)
    assert "Each setting" not in account and "were therefore given" not in account


def test_without_never_read_the_tables_sentence_is_as_before() -> None:
    assert search.at_best_says(_at_best()) == (
        "Each setting was run again at the best design the search found for its alternative (1 run each, on seeds the "
        "search did not use).")
    assert search.at_best_says(_at_best(), ["airflow"]) == search.at_best_says(_at_best()), (
        "a setting that is not a design variable changes nothing")


# ---- which design variables the runs of the settings read ---------------------------------------------------------


def test_runs_that_read_none_of_the_design_did_not_use_it(tmp_path: Path) -> None:
    root = _study(tmp_path, reads=READS_NONE)
    assert json.loads((root / "raw" / "trials.json").read_text(encoding="utf-8"))["never_read"] == list(NAMES), (
        "FI's runner wrote the record")
    account = _account(root)
    assert ("Each setting was run again with the best design the search found for its alternative as its input (1 run "
            "each, on seeds the search did not use). " + search.AT_BEST_NONE_READ) in account
    assert ("FI's record of what the code read covers the runs of the study's settings, not the search's own "
            "evaluations; it lists all 2 design variables FI's search set as never read in those runs (fin_pitch, "
            "fin_height).") in account
    assert account.count("did not use the design") == 1, "said once"
    assert "were therefore given the design" not in account, "a design not read was not given to the settings"


def test_the_record_of_reads_is_not_said_of_the_searchs_own_evaluations(tmp_path: Path) -> None:
    """``never_read`` is written from the runs of the study's settings (the trial record), never from the search's own
    evaluations: FI's account says what it covers, so a writer is not handed a claim about the search's evaluations."""
    for reads in (READS_NONE, READS_PITCH):
        root = _study(tmp_path / str(len(reads)), reads=reads)
        account = _account(root)
        assert "covers the runs of the study's settings, not the search's own evaluations" in account
        assert "its runs read" not in account and "the search's evaluations did not" not in account


@pytest.mark.parametrize("at_best", ["not_done", "none"])
def test_a_trial_record_not_written_by_the_pass_says_nothing_of_reads(tmp_path: Path, at_best: str) -> None:
    """A pass at the best design that did not finish puts the coarse scan's record back as the trial record (core/optimise.py
    ``run_at_best``), and an older run has no pass at all: its rows are then the scan's, which may be the search's own
    evaluations, so the record's reads are not said of the settings' runs."""
    root = _study(tmp_path, reads=READS_NONE, at_best=at_best)
    assert json.loads((root / "raw" / "trials.json").read_text(encoding="utf-8"))["never_read"] == list(NAMES)
    account = _account(root)
    assert "record of what the code read" not in account and "did not use the design" not in account
    assert "as its input" not in account and "never read" not in account
    assert "as its input" not in results_by_setting.design_note(root)


def test_a_pass_of_another_trial_record_says_nothing_of_reads(tmp_path: Path) -> None:
    """A finished pass is paired with the trial record only when the record is the one it wrote (its hash), as
    core/optimise.py ``stamp_stored`` pairs them: a record rewritten since is not the pass's."""
    root = _study(tmp_path, reads=READS_NONE)
    path = root / search.AT_BEST_RECORD
    rec = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**rec, "trials_sha256": "0" * 64}), encoding="utf-8")
    account = _account(root)
    assert "record of what the code read" not in account and "as its input" not in account
    assert "as its input" not in results_by_setting.design_note(root)
    del rec["trials_sha256"]  # an older pass, which recorded no hash
    path.write_text(json.dumps(rec), encoding="utf-8")
    assert "record of what the code read" not in _account(root)


def test_runs_that_read_part_of_the_design_name_only_what_they_never_read(tmp_path: Path) -> None:
    root = _study(tmp_path, reads=["coating", "fin_pitch"])  # airflow and fin_height never read
    assert json.loads((root / "raw" / "trials.json").read_text(encoding="utf-8"))["never_read"] == ["airflow", "fin_height"]
    account = _account(root)
    assert ("FI's record of what the code read covers the runs of the study's settings, not the search's own "
            "evaluations: those runs never read 1 of the 2 design variables FI's search set (fin_height).") in account
    assert "with the best design the search found for its alternative as its input" in account
    assert search.AT_BEST_NONE_READ not in account and "did not use the design" not in account
    assert "runs read 1 of" not in account and "were never read" not in account, (
        "a variable missing from the record is not shown to be read")


def test_no_record_of_reads_says_nothing_about_them(tmp_path: Path) -> None:
    for name, reads in (("older", None), ("all_read", [*READS_NONE, *NAMES])):
        root = _study(tmp_path / name, reads=reads)
        assert "never_read" not in json.loads((root / "raw" / "trials.json").read_text(encoding="utf-8"))
        account = _account(root)
        assert "never read" not in account and "as its input" not in account and "record of what the code read" not in account


def test_one_design_for_every_setting_gives_no_record_of_reads(tmp_path: Path) -> None:
    """FI's runner lists only settings with more than one value (core/trial_runner.py ``unread_axes``): with one design
    for every setting (a study with one alternative), the record cannot say the design was not read, so nothing is said."""
    one = {"fin_pitch": 3.0, "fin_height": 30.0}
    summary = _trials(READS_NONE, design_of=lambda coating: one)
    assert "never_read" not in summary
    root = _study(tmp_path, reads=READS_NONE)
    (root / "raw" / "trials.json").write_text(json.dumps(summary), encoding="utf-8")
    rec = json.loads((root / search.AT_BEST_RECORD).read_text(encoding="utf-8"))
    rec["trials_sha256"] = hashlib.sha256((root / "raw" / "trials.json").read_bytes()).hexdigest()
    (root / search.AT_BEST_RECORD).write_text(json.dumps(rec), encoding="utf-8")
    account = _account(root)
    assert "record of what the code read" not in account and "as its input" not in account


def test_the_tables_of_every_setting_say_the_same(tmp_path: Path) -> None:
    root = _study(tmp_path, reads=READS_NONE)
    note = results_by_setting.design_note(root)
    assert "as its input" in note and note.endswith(search.AT_BEST_NONE_READ)
    assert results_by_setting.design_note(_study(tmp_path / "all_read")) == search.at_best_says(_at_best())


# ---- the limits the search ranked designs by ---------------------------------------------------------------------


@pytest.mark.parametrize("inside", [True, False])
def test_a_quantity_with_a_limit_is_said_to_be_used(tmp_path: Path, inside: bool) -> None:
    """The search ranks a design that breaks a limit by how far it breaks it (core/optimise_search.py ``judge``): the
    quantity a limit is set on is used, not a result the runs merely returned."""
    root = _study(tmp_path, inside=inside, constraints=[{"quantity": "pressure_drop", "limit": "<= 120"},
                                                        {"quantity": "mass", "limit": "<= 2"}])
    account = _account(root)
    used = "FI's search used only peak_temp and the limits on pressure_drop and mass"
    assert used + (" from those runs, and every other" if inside else "; every other") in account
    one = _study(tmp_path / "one", inside=False, constraints=[{"quantity": "pressure_drop", "limit": "<= 120"}])
    assert "FI's search used only peak_temp and the limit on pressure_drop; every other" in _account(one)


# ---- one account, everywhere it goes -----------------------------------------------------------------------------


def test_the_prompts_get_the_sentences_the_section_carries(tmp_path: Path) -> None:
    root = _study(tmp_path, reads=READS_PITCH)
    account = _account(root)
    assert account and account in _how_the_search_ran(root)
    note = report.account_note(root)
    method, said = note.split(account)
    assert method.startswith("What looked for the best design was ") and said.strip() == report.PLAN_TEXT_NOTE
    assert report.write_note(root).endswith("\n\n" + note)


@pytest.mark.parametrize("numbers, name", [(2, "a Nelder-Mead simplex"), (9, "a CMA-ES (covariance matrix adaptation evolution strategy)")])
def test_the_local_search_is_named_to_the_writer_and_the_reader(numbers: int, name: str) -> None:
    """A plan said "differential evolution"; the search that ran was another, no text named it, and the paper gave the plan's."""
    from core import optimisation_plan

    block, why = optimisation_plan.normalize({
        "design_variables": [{"name": "w", "kind": "continuous", "shape": [numbers], "low": 0.0, "high": 1.0}],
        "objective": {"quantity": "drag", "direction": "minimise"}, "baseline": {"values": {"w": [0.5] * numbers}, "source": "x"},
        "evaluation_budget": {"starts": 2, "per_start": 50}, "search_method": "global_then_local", "fixed": {}, "numerical_settings": {}})
    assert block is not None, why

    def said(used: str, starts: int = 1, block: Any = block, levels: int = 0, continued: Any = (), **evaluations: Any) -> str:
        return report.ran_as({"method": {"used": used}, "starts": [{"start": 0}] * starts, "evaluations": evaluations,
                              "continued": list(continued),
                              "compared": {"levels": [{"level": {"a": i}} for i in range(levels)]}}, block)

    assert said("global_then_local") == f"differential evolution over the whole range of the designs, then {name} from the best of them"
    assert said("global_then_local", scan=9) == f"a coarse scan of the designs, then {name} from the best of them"
    assert said("bounded_local") == f"{name} that began at the baseline"
    # the alternatives of a comparison begin at the same designs: no stage over the whole range comes first
    assert said("global_then_local", starts=2, levels=2) == f"{name} that began at the baseline, for each alternative on its own"
    assert said("global_then_local", starts=3, levels=2, scan=9) == (
        f"{name} that began at the baseline and, with evaluations left, at the best designs of the coarse scan or designs spread "
        "over the ranges, for each alternative on its own")
    assert said("scipy:differential_evolution") == "the differential_evolution method of SciPy"
    assert name not in said("exhaustive") + said("global_then_local", block=None) + said("global_then_local", starts=0)
    for used in ("bounded_local", "exhaustive", "scipy:differential_evolution"):  # what is added begins with a simplex
        assert said(used, continued=[{"evaluations": 50, "starts": 1}], starts=2).count("Nelder-Mead simplex") == 1
    # a round that could not run adds no method, and the start a round added is not one the search began from
    if numbers == 9:
        assert said("bounded_local", continued=[{"evaluations": 0}], added_budget=50) == f"{name} that began at the baseline"
    for more in ({"evaluations": 50, "starts": 1}, {"evaluations": 50}):
        assert "spread over the ranges" not in said("bounded_local", starts=2, continued=[more])
    assert "spread over the ranges" in said("bounded_local", starts=3, continued=[{"evaluations": 50, "starts": 1}])


@pytest.mark.parametrize("outcome", ["asked_again", None])
def test_the_plan_text_line_only_when_fi_adopted_the_search_block(tmp_path: Path, outcome: str | None) -> None:
    root = _study(tmp_path, outcome=outcome)
    note = report.account_note(root)
    assert note.endswith(_account(root)), "the account, with no line about the plan's text"
    assert report.PLAN_TEXT_NOTE not in report.write_note(root)


@pytest.mark.parametrize("record, name", [
    ({"outcome": "no answer", "adopted": True}, "search_block_asked.json"),  # kept in part, then asked again in vain
    ({"outcome": "same refusal again", "adopted": True}, "search_block_asked.json"),
    ({"count": 1, "model": "m", "iteration": 1, "adopted": True}, "drafted_search_asked.json"),  # a redesign's block
])
def test_every_block_fi_took_from_a_model_counts_as_adopted(tmp_path: Path, record: dict[str, Any], name: str) -> None:
    root = _study(tmp_path, outcome=None)
    assert not report.block_adopted(root)
    (root / ".fi").mkdir(exist_ok=True)
    (root / ".fi" / name).write_text(json.dumps(record), encoding="utf-8")
    assert report.block_adopted(root)
    assert report.account_note(root).endswith(report.PLAN_TEXT_NOTE)


@pytest.mark.parametrize("record", [{"outcome": "no answer"}, {"outcome": "asking", "adopted": False}])
def test_a_block_fi_never_took_is_not_adopted(tmp_path: Path, record: dict[str, Any]) -> None:
    root = _study(tmp_path, outcome=None)
    (root / ".fi").mkdir(exist_ok=True)
    (root / ".fi" / "search_block_asked.json").write_text(json.dumps(record), encoding="utf-8")
    assert not report.block_adopted(root)


def test_an_adopted_block_without_a_record_of_the_search_still_gets_the_plan_text_line(tmp_path: Path) -> None:
    """The search stopped before it wrote its record: the plan's prose about the search is then the only description of
    it, and nothing else says it is not a record. The line stands alone (there is no account above it to point to)."""
    root = _study(tmp_path, best=False)
    assert _account(root) == ""
    assert report.account_note(root) == report.PLAN_TEXT_NOTE_ALONE
    assert "above" not in report.PLAN_TEXT_NOTE_ALONE
    assert report.write_note(root) == report.PLAN_TEXT_NOTE_ALONE
    from core.engine import _search_account_part

    part = _search_account_part(root)
    assert part.endswith(report.PLAN_TEXT_NOTE_ALONE) and "WHAT FI RECORDED ABOUT ITS SEARCH" not in part
    (root / ".fi" / "run_facts.json").write_text(json.dumps({"wall_s": 125.0}), encoding="utf-8")
    assert "Best design found" not in paper_facts.run_facts_text(root, fallback_s=125.0), "no section to point to"
    assert report.account_note(_study(tmp_path / "not_adopted", best=False, outcome=None)) == ""


def test_the_run_paragraph_points_to_the_section_once(tmp_path: Path) -> None:
    root = _study(tmp_path)
    (root / ".fi").mkdir(exist_ok=True)
    (root / ".fi" / "run_facts.json").write_text(json.dumps({"wall_s": 125.0}), encoding="utf-8")
    text = paper_facts.run_facts_text(root, fallback_s=125.0)
    assert text.count(report.RUN_POINTER) == 1 and text.endswith(report.RUN_POINTER)
    assert "airflow = 2 only" not in text, "the account itself is in the section, not written twice"


def test_the_run_pointer_names_only_what_the_record_in_the_supplement_says(tmp_path: Path) -> None:
    root = _study(tmp_path, conditions=("coating", "airflow"), at_best="none")  # nothing held, no pass
    assert report.run_pointer(root) == "How the search ran is in the supplement (`paper/supplement.md`)."
    root = _study(tmp_path / "pass", conditions=("coating", "airflow"))
    assert report.run_pointer(root) == ("How the search ran and the design each setting ran at are in the supplement "
                                        "(`paper/supplement.md`).")
    assert report.run_pointer(_study(tmp_path / "held")) == report.RUN_POINTER


# ---- a study with no search is unchanged --------------------------------------------------------------------------


def test_a_study_with_no_search_gets_nothing(tmp_path: Path) -> None:
    frozen_protocol.freeze(tmp_path, {"grid": {"airflow": [1.0, 2.0]}}, approved_by="test", source="test")
    (tmp_path / ".fi").mkdir(exist_ok=True)
    (tmp_path / ".fi" / "search_block_asked.json").write_text(json.dumps({"outcome": "kept"}), encoding="utf-8")
    (tmp_path / ".fi" / "run_facts.json").write_text(json.dumps({"wall_s": 125.0}), encoding="utf-8")
    assert report.account_note(tmp_path) == "" and report.write_note(tmp_path) == ""
    assert report.section(tmp_path, None) == ""
    assert report.RUN_POINTER not in paper_facts.run_facts_text(tmp_path, fallback_s=125.0)
    from core.engine import _search_account_part

    assert _search_account_part(tmp_path) == ""


def test_a_search_record_without_its_block_gets_no_account(tmp_path: Path) -> None:
    root = _study(tmp_path)
    assert report.search_account(root, None) == []
    text = report.section(root, None)
    assert "FI's search used only" not in text and "Each setting was run again" not in text


def test_a_record_fi_cannot_read_loses_only_the_account(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = _study(tmp_path)
    (root / search.AT_BEST_RECORD).write_text(json.dumps({"done": True, "runs": "many", "rows": []}), encoding="utf-8")
    text = report.section(root, report.search_block(root))
    assert "**How the search ran.**" in text and "Each setting was run again" not in text
    with caplog.at_level("WARNING"):
        assert report.account_note(root) == report.PLAN_TEXT_NOTE_ALONE, "the block was adopted: the line stays"
    assert any("account of its search could not be read" in r.getMessage() for r in caplog.records), "said in run.log"
    assert report.run_pointer(root) == "", "no account in the section to point to"


# ---- the prompts of the analysis, the claim check and the review --------------------------------------------------


def _engine(tmp_path: Path):  # noqa: ANN202
    from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
    from core.engine import Engine

    eng = Engine(Config(
        topic="t", title="t", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=2, review_loop=False),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
    ))
    eng.quest_root = tmp_path  # type: ignore[attr-defined]
    eng.fi_dir = tmp_path / ".fi"  # type: ignore[attr-defined]
    return eng


def test_the_claim_check_and_the_review_are_given_the_account(tmp_path: Path) -> None:
    root = _study(tmp_path, reads=READS_NONE)
    eng = _engine(root)
    paper = root / "paper.md"
    paper.write_text("# Fins\n\n## Methods\n\nA search over the fin pitch ran.\n", encoding="utf-8")
    prompts: dict[str, str] = {}

    async def capture(prompt, *, node=None):  # noqa: ANN001
        prompts[node or ""] = prompt
        if node == "claim_check":
            return json.dumps({"claims": []})
        return json.dumps({"verdict": "accept", "score": 4, "suggestions": [], "must_flag_hits": []})

    eng._chat = capture  # type: ignore[assignment]
    asyncio.run(eng._node_claim_check({"topic": "t", "paper_md": str(paper), "literature": []}))  # type: ignore[arg-type]
    asyncio.run(eng._node_review({"topic": "t", "iteration": 0, "review": {}, "paper_md": str(paper)}))  # type: ignore[arg-type]
    note = report.account_note(root)
    for node in ("claim_check", "review"):
        assert "WHAT FI RECORDED ABOUT ITS SEARCH" in prompts[node], node
        assert note in prompts[node], node
        assert report.PLAN_TEXT_NOTE in prompts[node], node


def test_the_analysis_is_given_the_account(tmp_path: Path) -> None:
    root = _study(tmp_path)
    eng = _engine(root)
    prompts: dict[str, str] = {}

    async def capture(prompt, *, node=None, **kw):  # noqa: ANN001, ARG001
        prompts.setdefault(node or "", prompt)
        return json.dumps({"summary": "ok", "key_findings": []})

    eng._chat = capture  # type: ignore[assignment]
    asyncio.run(eng._node_analyze({"topic": "t", "iteration": 0, "result_json": {"peak_temp": 340.0}}))  # type: ignore[arg-type]
    assert "[FI NOTE] " + report.account_note(root) in prompts["analyze"]


def test_the_writer_is_given_the_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _study(tmp_path)
    (root / "paper").mkdir(parents=True, exist_ok=True)
    prompts: list[str] = []

    async def fake_chat(self: Any, messages: Any, **kw: Any) -> str:  # noqa: ARG001
        prompts.append(json.dumps(messages, default=str))
        return "# Fins\n\n## Abstract\nA search.\n\n## Methods\nA search ran.\n\n## Discussion\nIt is small.\n"

    async def nothing() -> None:
        return None

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    eng = _engine(root)
    eng.config.output.kinds = ["paper_md"]
    eng._writing_skills_block = lambda state: ""  # type: ignore[assignment]
    eng._resolve_write_persona = lambda state: ""  # type: ignore[assignment]
    eng._check_code_project = nothing  # type: ignore[assignment]
    asyncio.run(eng._connect_llm())
    asyncio.run(eng._node_write({"topic": "t", "title": "t", "iteration": 0}))  # type: ignore[arg-type]
    note = json.dumps(report.account_note(root))[1:-1]
    assert prompts and any(note in p for p in prompts)


def test_a_pass_the_time_cut_short_says_which_runs_it_cut_off() -> None:
    each = {f"s{k}": 2 for k in range(6)}
    rec = {**_at_best(), "runs": 2, "runs_each": each}
    plain = search.at_best_says(rec)
    assert plain == ("Each setting was run again at the best design the search found for its alternative (2 runs each, "
                     "on seeds the search did not use)."), "known negative: every setting got its runs, word for word"
    assert search.at_best_says({**rec, "runs_each": None}) == plain, "an older record without the count"
    ragged = search.at_best_says({**rec, "runs_each": {**each, "s1": 1, "s4": 1}})
    assert ragged == ("Each setting was run again at the best design the search found for its alternative (2 runs each, "
                      "on seeds the search did not use; 1 run at 2 of the 6 settings: the time left cut off the second).")
    every = search.at_best_says({**rec, "runs_each": {k: 1 for k in each}})
    assert "(1 run each of the 2 asked, on seeds the search did not use; the time left cut off the second)" in every
    asked = search.at_best_says({**rec, "runs": 3, "runs_each": {**{k: 2 for k in each}, "s2": 1}})
    assert ("(2 runs each of the 3 asked, on seeds the search did not use; 1 run at 1 of the 6 settings: the time left "
            "cut off the rest)") in asked, "the count asked is said when no setting got it"
    gone = search.at_best_says({**rec, "runs_each": {**each, "s5": 0}})
    assert "(2 runs each, on seeds the search did not use)" in gone, "a setting with no run is said in the start list"


def test_settings_at_the_start_among_settings_at_the_best_design_are_counted_with_every_why() -> None:
    """A study with no alternatives where the time cut off every run of one setting: the start list names "1 of the 3
    settings", not "every setting" (which said all three were at the start, after saying all were at the best design);
    and an alternative with two whys keeps both (the first one alone was kept), each with its count."""
    rows = [{"cell": {"airflow": a}, "alternative": {}, "design": {"fin": 1.0}, "at": "best"} for a in (1.0, 2.0)]
    rows.append({"cell": {"airflow": 3.0}, "alternative": {}, "design": {"fin": 0.0}, "at": "start",
                 "why": search.AT_BEST_NONE_RAN})
    says = search.at_best_says({"done": True, "runs": 2, "rows": rows})
    assert says.endswith(f"instead: 1 of the 3 settings ({search.AT_BEST_NONE_RAN})."), says
    every = [{**r, "at": "start", "why": "it was not searched"} for r in rows]
    assert search.at_best_says({"done": True, "runs": 2, "rows": every}) == (
        "Each setting was run again (2 runs each, on seeds the search did not use); these are at the starting design "
        "(the baseline): every setting (it was not searched)."), "known negative: every row at the start"
    alt = _at_best()
    alt["rows"][0].update(at="start", why=search.WORSE_THAN_START)
    alt["rows"][2].update(at="start", why=search.AT_BEST_NONE_RAN)
    alt["rows"][4].update(at="start", why=search.AT_BEST_NONE_RAN)
    says = search.at_best_says(alt)
    assert (f"instead: coating = bare at 1 of its 3 settings ({search.WORSE_THAN_START}); coating = bare at 2 of its 3 "
            f"settings ({search.AT_BEST_NONE_RAN})") in says, says
    one = _at_best()
    one["rows"][0].update(at="start", why=search.WORSE_THAN_START)
    one["rows"][2].update(at="start", why=search.WORSE_THAN_START)
    assert search.at_best_says(one).endswith(f"instead: coating = bare ({search.WORSE_THAN_START})."), (
        "known negative: one why for an alternative is said as before, word for word")


# ---- the count form where the body speaks: the start rows listed once, in the tables' note ------------------------------

NOT_SEARCHED = "it was not searched: the time allowed fits 1 search"


def _counted_study(root: Path) -> Path:
    """A study whose pass left the black coating's three settings at the start (not searched) and one bare setting at
    the start because its best measured worse on the fresh runs."""
    _study(root)
    trials_path = root / "raw" / "trials.json"
    trials = json.loads(trials_path.read_text(encoding="utf-8"))
    for n, c in enumerate(trials["cells"]):  # values that vary, so FI has tables to build
        c.update(planned=2, ok=2, failed=0, metrics={"peak_temp": {"values": [340.0 + n, 341.0 + n]},
                                                    "pressure_drop": {"values": [5.0 + n, 5.5 + n]}})
    trials_path.write_text(json.dumps(trials), encoding="utf-8")
    path = root / search.AT_BEST_RECORD
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["trials_sha256"] = hashlib.sha256(trials_path.read_bytes()).hexdigest()
    for row in rec["rows"]:
        if row["alternative"] == {"coating": "black"}:
            row.update(at="start", why=NOT_SEARCHED, kept="not_searched")
    rec["rows"][0].update(at="start", why=search.WORSE_THAN_START, kept="worse")
    path.write_text(json.dumps(rec), encoding="utf-8")
    return root


def test_the_writer_and_a_cut_table_get_the_count_and_the_tables_note_keeps_the_list(tmp_path: Path) -> None:
    root = _counted_study(tmp_path)
    protocol = frozen_protocol.load(root)
    rows, built = results_by_setting.from_quest(root, protocol)
    listed = results_by_setting.design_note(root)
    assert "coating = black (" + NOT_SEARCHED + ")" in listed, "known positive: the listed note names each"
    counted = "3 of the 6 settings are at the starting design (the baseline), as their alternatives were not searched"
    writer = results_by_setting.writer_note(rows, built)
    assert counted in writer and "coating = black (" not in writer, writer[:600]
    assert "so is coating = bare (1 of its 3 settings), whose best design measured worse" in writer, (
        "the setting measured worse stays named")
    assert listed in results_by_setting.paper_block(built), "tables whole in the body carry the list"
    cut = results_by_setting.paper_block(built, cap=6)  # one of the two tables fits: the other is left to the files
    assert counted in cut and listed not in cut and search.LIST_IN_FILE in cut, cut[:600]
    results_by_setting.write(root, protocol)
    assert listed in (root / "paper" / "results_by_setting.md").read_text(encoding="utf-8")


def test_the_best_design_section_counts_and_points_to_where_the_list_is(tmp_path: Path) -> None:
    root = _counted_study(tmp_path)
    protocol = frozen_protocol.load(root)
    counted = "3 of the 6 settings are at the starting design (the baseline), as their alternatives were not searched"
    loose = _account(root)
    assert counted in loose and "coating = black (" not in loose and search.LIST_IN_FILE in loose, loose
    results_by_setting.write(root, protocol)  # the tables go into the body whole, with their note
    placed = _account(root)
    assert counted in placed and search.LIST_IN_TABLES in placed and search.LIST_IN_FILE not in placed, placed
    assert results_by_setting.design_note(root) in (root / results_by_setting.PAPER_BLOCK).read_text(encoding="utf-8")


# ---- "Alternatives compared": the alternatives not searched for one reason are counted, as the note names each --------

UNSEARCHED_WHY = "the time allowed fits 1 search, and it went to the alternative before it"


def _many_alternatives(root: Path, *, done: bool = True) -> Path:
    """A widget-line search over six alternatives: L0 searched with a best design, L1 searched with no design that meets
    every limit, L2-L4 not searched for one reason, L5 not searched for another; one setting each, and the pass at the
    best design (``done``) left every setting but L0's at the start. Neutral made-up records."""
    names = [f"L{i}" for i in range(6)]
    levels = [{"level": {"widget_line": "L0"}, "best": {"design": {"alpha": 1.0}, "objective": 2.0}, "evaluations": 9,
               "budget": 9, "stopped_because": "budget"},
              {"level": {"widget_line": "L1"}, "best": None, "evaluations": 9, "budget": 9, "stopped_because": "budget"}]
    levels += [{"level": {"widget_line": n}, "best": None, "evaluations": 0, "budget": 0, "status": "not_searched",
                "stopped_because": search.NOT_SEARCHED_TIME, "not_searched_because": UNSEARCHED_WHY} for n in names[2:5]]
    levels += [{"level": {"widget_line": "L5"}, "best": None, "evaluations": 1, "budget": 9, "status": "not_searched",
                "stopped_because": search.NOT_SEARCHED, "not_searched_because": search.NOT_SEARCHED_BECAUSE}]
    best = {"objective": {"quantity": "widget_yield", "unit": "", "direction": "maximise"},
            "baseline": {"design": {"alpha": 0.0}, "objective": 1.0},
            "best": {"design": {"alpha": 1.0}, "objective": 2.0, "level": {"widget_line": "L0"}},
            "evaluations": {"search": 19, "budget": 54, "stopped_because": "budget"},
            "method": {"requested": "bounded_local", "used": "bounded_local"}, "fixed": {},
            "compared": {"conditions": ["widget_line"], "levels": levels}}
    (root / "results").mkdir(parents=True)
    (root / "results" / "best_design.json").write_text(json.dumps(best), encoding="utf-8")
    rows = []
    for p in levels:
        n = p["level"]["widget_line"]
        row = {"cell": {"widget_line": n, "alpha": 0.0}, "alternative": dict(p["level"]), "design": {"alpha": 0.0}}
        if n == "L0":
            row.update(at="best", cell={"widget_line": n, "alpha": 1.0}, design={"alpha": 1.0})
        elif n == "L1":
            row.update(at="start", why=search.NONE_FOUND_HERE, kept="none_found")
        else:
            row.update(at="start", why=search.NOT_SEARCHED_PREFIX + p["not_searched_because"], kept="not_searched")
        rows.append(row)
    path = root / search.AT_BEST_RECORD
    path.parent.mkdir(parents=True)
    rec = {"done": True, "runs": 1, "rows": rows} if done else {"done": False, "why": "no time was left"}
    path.write_text(json.dumps(rec), encoding="utf-8")
    return root


def _compared(root: Path) -> list[str]:
    text = report.section(root, None)
    block = text.split("**Alternatives compared.**", 1)[1].split("\n\n", 2)[1]
    return [line for line in block.split("\n") if line.startswith("- ")]


def test_alternatives_not_searched_for_one_reason_are_one_line_that_says_where_each_is_named(tmp_path: Path) -> None:
    root = _many_alternatives(tmp_path)
    assert all(f"widget_line = L{i} (" in results_by_setting.design_note(root) for i in (2, 3, 4)), (
        "known positive: the tables' note names each one")
    lines = _compared(root)
    assert len(lines) == 4, lines
    assert lines[0].startswith("- widget_line = L0 (the best design found is here): widget_yield = 2"), lines[0]
    assert lines[1].startswith("- widget_line = L1: no design that meets every limit was found;"), (
        "a searched alternative's result stays named")
    assert lines[2] == (f"- 3 alternatives were not searched, each because {UNSEARCHED_WHY}; 0 evaluation(s) in all; "
                        f"each is named in {search.LIST_IN_FILE}."), lines[2]
    assert lines[3] == (f"- widget_line = L5: not searched, because {search.NOT_SEARCHED_BECAUSE}; 1 evaluation(s)."), (
        "one alternative alone keeps its own line, word for word")


def test_alternatives_not_searched_stay_one_line_each_when_the_note_does_not_name_them(tmp_path: Path) -> None:
    """Known negative: the pass at the best design did not run, so the tables' note names no setting: each alternative
    that was not searched keeps its own line."""
    root = _many_alternatives(tmp_path, done=False)
    lines = _compared(root)
    assert len(lines) == 6 and all(f"- widget_line = L{i}: not searched, because {UNSEARCHED_WHY}" in lines[i]
                                   for i in (2, 3, 4)), lines


def test_a_pass_record_fi_cannot_read_keeps_the_section_with_one_line_each(tmp_path: Path, monkeypatch) -> None:
    """Reading the tables' note fails: the section is still written, each alternative not searched on its own line."""
    root = _many_alternatives(tmp_path)

    def broken(_root):
        raise ValueError("a record FI cannot read")

    monkeypatch.setattr(results_by_setting, "design_note", broken)
    lines = _compared(root)
    assert len(lines) == 6 and all(f"- widget_line = L{i}: not searched, because {UNSEARCHED_WHY}" in lines[i]
                                   for i in (2, 3, 4)), lines


# ---- "Alternatives compared": many searched alternatives are one table in the paper, each in words in the file --------


def _all_searched(root: Path, count: int, *, error: float | None = None) -> Path:
    """A search over ``count`` alternatives, each searched with a best design; the last one is best. Neutral records."""
    def best_of(i: int) -> dict[str, Any]:
        return {"design": {"alpha": float(i)}, "objective": 1.0 + i, **({"objective_error": error} if error else {})}

    levels = [{"level": {"widget_line": f"L{i}", "shift": "day"}, "best": best_of(i), "evaluations": 9 + i, "budget": 20,
               "stopped_because": "converged"} for i in range(count)]
    record = {"objective": {"quantity": "widget_yield", "unit": "kg", "direction": "maximise"},
              "baseline": {"design": {"alpha": 0.0}, "objective": 0.5},
              "best": {**best_of(count - 1), "level": dict(levels[-1]["level"])},
              "evaluations": {"search": sum(p["evaluations"] for p in levels), "budget": 99, "stopped_because": "converged"},
              "method": {"requested": "bounded_local", "used": "bounded_local"}, "fixed": {},
              "compared": {"conditions": ["widget_line", "shift"], "levels": levels}}
    (root / "results").mkdir(parents=True)
    (root / "results" / "best_design.json").write_text(json.dumps(record), encoding="utf-8")
    return root


def _comparison(text: str) -> str:
    return text.split("**Alternatives compared.**", 1)[1]


def test_many_searched_alternatives_are_one_table_in_the_paper_and_in_words_in_the_file(tmp_path: Path) -> None:
    count = report.LISTED_IN_WORDS + 1
    root = _all_searched(tmp_path, count)
    paper = _comparison(report.section(root, None))
    rows = [line for line in paper.split("\n") if line.startswith("| L")]
    assert len(rows) == count, paper
    for i, row in enumerate(rows):  # the known positive: every alternative's value and evaluations are in the paper
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert cells[0] == f"L{i}" and cells[1].split(" ")[0] == str(1 + i) and str(9 + i) in cells, row
    assert [("(the best design found)" in row) for row in rows] == [False] * (count - 1) + [True], rows
    assert "| widget_line | widget_yield (kg) |" in paper, "a condition that is the same in every row is no column"
    assert "All of them hold shift = day." in paper and "`results/best_design.md`" in paper, paper
    assert not [line for line in paper.split("\n") if line.startswith("- widget_line")], paper

    path = report.write_readable(root, None)
    assert path is not None
    words = [line for line in _comparison(path.read_text(encoding="utf-8")).split("\n") if line.startswith("- widget_line")]
    assert len(words) == count and all(f"alpha = {i}" in line for i, line in enumerate(words)), words


def test_the_paper_counts_many_alternatives_and_leaves_their_lines_to_the_supplement(tmp_path: Path) -> None:
    root = _all_searched(tmp_path, report.LISTED_IN_WORDS + 1)
    path = root / "results" / "best_design.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["compared"]["levels"] += [{"level": {"widget_line": f"N{i}", "shift": "day"}, "best": None, "evaluations": 3} for i in (1, 2)]
    path.write_text(json.dumps(record), encoding="utf-8")
    paper, whole = _comparison(report.section(root, None, short=True)), _comparison(report.section(root, None))
    assert paper.startswith(f" {report.LISTED_IN_WORDS + 3} alternatives were compared; for 2 of them no design that meets every limit "
                            "was found; the best design found is at widget_line = L5, shift = day."), paper
    assert "- widget_line = N1" in whole and "- widget_line" not in paper and "| L0 |" in paper


def test_a_table_of_the_section_that_is_in_the_supplement_is_a_sentence_with_its_number(tmp_path: Path) -> None:
    from core import asked_results

    count = 40
    root = _all_searched(tmp_path, count)
    tables = report.tables(root, None)
    assert [rank for rank, _t in tables] == [asked_results.VARIABLES, asked_results.BASELINE, asked_results.ALTERNATIVES]
    listed = tables[2][1]
    assert listed.startswith("**Table {n}.** The best value found for each alternative that was searched. ")
    assert sum(line.startswith("| L") for line in listed.split("\n")) == count and "All of them hold shift = day." in listed
    assert "| L0 |" in report.section(root, None), "nothing is in the supplement yet: the section has all its tables"
    (root / ".fi").mkdir(exist_ok=True)
    (root / asked_results.MORE_FILE).write_text(asked_results.for_supplement(["**Table {n}.** Other.", listed]), encoding="utf-8")
    paper = report.section(root, None)
    assert "| widget_yield (kg) | Baseline |" in paper and "| L0 |" not in _comparison(paper)
    assert ("The table of the best value found for each alternative that was searched is Table S2 of the supplement "
            "(`paper/supplement.md`).") in _comparison(paper)
    assert "alpha = 39" in report.section(root, None, full=True) and "supplement" not in report.section(root, None, full=True)


def test_a_few_searched_alternatives_keep_one_line_each_with_the_design(tmp_path: Path) -> None:
    """Known negative: as many as the paper lists in words, so there is no table and the file says the same."""
    root = _all_searched(tmp_path, report.LISTED_IN_WORDS)
    paper = _comparison(report.section(root, None))
    words = [line for line in paper.split("\n") if line.startswith("- widget_line")]
    assert len(words) == report.LISTED_IN_WORDS and all(f"alpha = {i}" in line for i, line in enumerate(words)), paper
    assert "| L0 |" not in paper
    path = report.write_readable(root, None)
    assert path is not None and all(line in path.read_text(encoding="utf-8") for line in words)


def _table_row(name: str, *, kind: str = "", again: str = report.NOT_AGAIN, starts: int = 2, **level: Any) -> tuple:
    picked = {"error": 0.1, "among": 2, "of": 3} if kind == "error" else {}
    return ({"level": {"widget_line": name, **level}, "evaluations": 3}, {"objective": 2.0, "picked": picked}, kind, again,
            {"starts": starts, "failed": 0})


def test_the_table_of_alternatives_says_only_what_the_record_holds() -> None:
    """A value picked among the evaluations that met the limits is not the best of all of them; a design evaluated again
    is said so whatever its value's error; a condition one alternative does not have is not held by all; a name with the
    table's own separator stays in its cell; starting points that differ are a column."""
    def table(rows: list[tuple]) -> str:
        return "\n".join(report._alternatives_table(rows, quantity="widget_yield", unit="", sign=-1.0, won=None))

    text = table([_table_row("a|b", kind="error", mode=None), _table_row("c", again="evaluated again by the check: 1.9", starts=3)])
    assert "evaluations that worked and met every limit" in text, text
    assert "evaluated again by the check: 1.9" in text and "None of these designs was evaluated again" not in text, text
    assert "All of them hold" not in text and "| widget_line | mode |" in text, text
    assert "| a\\|b | None |" in text and "| Starting points | Evaluations |" in text, text

    plain = table([_table_row("a", kind="none", mode="m"), _table_row("c", kind="none", mode="m")])
    assert "None of these designs was evaluated again." in plain and "All of them hold mode = m." in plain, plain
    assert "met every limit" not in plain and "Each search ran from 2 starting points." in plain, plain
