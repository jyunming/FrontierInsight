"""The commission's published values get a status of their own in FI's Run paragraph (core/paper_facts.py
``checks_sentences``): each known value the commission gives is named with the verdict of the check FI judged under its
name, read from FI's judged record against the commission's typed number (never from the plan's words), with the label
the paper's own reference list gives its source (``.fi/run_facts.json`` ``source_labels``, written by the write step).
The other checks follow as today. The writer's note no longer carries the prompt's own example of an unmet requirement.

No model is called; the study is made up here (a cantilever beam with two published values)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core import commission, known_values, run_facts
from core import paper_facts as pf
from core import topic_requirements as tr

DEFLECTION, FREQUENCY = "tip deflection at 2 kN", "first natural frequency"
#: The commission's known values: a value to reproduce from [1] and a limit from [2].
COMMISSION = {"known_values": [
    {"name": DEFLECTION, "value": 3.6, "tolerance": 0.1, "case": "a 2 kN load at the free end",
     "passage": "the tip deflects by 3.6 mm under 2 kN", "source": {"file": "beam_handbook.txt", "title": "Beams"}},
    {"name": FREQUENCY, "value": 40.0, "tolerance": 0.5, "bound": "at_least", "case": "the unloaded beam",
     "passage": "the first mode lies above 40 Hz", "source": {"file": "vibration_notes.txt", "title": "Modes"}}]}
LABELS = {"beam_handbook.txt": "1", "vibration_notes.txt": "2"}


def _met(name: str, value: float, expected: float, limit: float, **extra: Any) -> dict[str, Any]:
    return {"name": name, "value": value, "expected": expected, "limit": limit, "passed_by_engine": True,
            "measured_by": "engine", **extra}


def _judged() -> list[dict[str, Any]]:
    return [_met(DEFLECTION, 3.62, 3.6, 0.1),
            _met("mesh symmetry", 0.0, 0.0, 1e-9),
            _met(FREQUENCY, 0.0, 0.0, 0.5),
            _met("load-free deflection", 0.0, 0.0, 1e-6)]


def _quest(root: Path, judged: list[dict[str, Any]] | None = None, *, commissioned: bool = True,
           labels: dict[str, str] | None = LABELS) -> Path:
    (root / "needs").mkdir(parents=True, exist_ok=True)
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    judged = _judged() if judged is None else judged
    checks = [{"name": j["name"], "value": j.get("value"), "measured_by": "engine"} for j in judged]
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(
        {"status": "ok", "judged_by": "engine", "attempts": [{"attempt": 0, "checks": checks, "judged": judged}]}),
        encoding="utf-8")
    if commissioned:
        (root / "inputs").mkdir(exist_ok=True)
        commission.staged_path(root).write_text(json.dumps(COMMISSION), encoding="utf-8")
    if labels is not None:  # the record the write step keeps (written here as a plain file, not through FI's call)
        (root / ".fi" / "run_facts.json").write_text(json.dumps({"source_labels": labels}), encoding="utf-8")
    return root


def _replace(judged: list[dict[str, Any]], name: str, /, **changes: Any) -> list[dict[str, Any]]:
    return [{**j, **changes} if j["name"] == name else j for j in judged]


LEAD = "Before the main run the code was checked against 4 known answers given in the study's plan: 4 met."
OTHERS = "The other 2 checks of the code were met as well; the table of the checks gives the number of each."
CLOSING = "The study was given no published value for its other results: they are its own, not reproductions of a source."


# ---- 1, 2: a met value and a met limit, the lead unchanged, the rest listed as today ---------------------------------


def test_a_met_value_reads_reproduced_and_a_met_limit_reads_at_or_above_it(tmp_path: Path) -> None:
    """Old code: one list of every check under "known answers the plan gives"; nothing said which number a source
    publishes, nor that a limit's check shows only that the result is past the limit."""
    out = pf.checks_sentences(_quest(tmp_path))
    assert out == [
        LEAD,
        f"The check has its own runs, separate from the study's results. Against the 2 published values: {DEFLECTION} [1], reproduced (3.62 against 3.6 ± 0.1); "
        f"{FREQUENCY} [2], at or above the published limit 40.",
        OTHERS,
        CLOSING]
    assert "reproduced" not in out[1].split("; ")[1], "a limit is never 'reproduced'"


def test_the_checks_a_sentence_only_counts_are_listed_in_a_table_with_their_numbers(tmp_path: Path) -> None:
    """A paper said "the other 13 checks of the code were met as well": which properties, and how closely, was nowhere."""
    judged = _replace(_judged(), "mesh symmetry", value=4.743240441381678e-16)
    table = pf.checks_table(_quest(tmp_path / "a", judged)).splitlines()
    assert table[0].startswith("**Table {n}.** Checks of the code") and len(table) == 4 + 4
    assert f"| {DEFLECTION} | 3.62 | 3.6 | 0.1 | met |" in table
    assert r"| mesh symmetry | $4.7\times 10^{-16}$ | 0 | $1\times 10^{-9}$ | met |" in table
    unmet = pf.checks_table(_quest(tmp_path / "b", _replace(_judged(), "mesh symmetry", value=0.4, passed_by_engine=False)))
    assert "| 0.4 | 0 |" in unmet and "| not met |" in unmet, "one not met does not take the others' numbers out of the paper"
    near = pf.checks_table(_quest(tmp_path / "n", _replace(_judged(), "mesh symmetry", value=1.00004, expected=1.00003, limit=1e-6, passed_by_engine=False)))
    assert "| 1.00004 | 1.00003 |" in near, "a miss never reads as the same number twice"
    plain = pf.checks_table(_quest(tmp_path / "c", commissioned=False)).splitlines()
    assert len(plain) == 4 + 4, "a study with no commission has the table too: its paragraph only counts the met ones"
    assert pf.checks_table(tmp_path / "nothing") == ""


def test_the_check_of_a_limit_shows_the_quantity_beside_its_limit_not_zero_against_zero(tmp_path: Path) -> None:
    """A paper's table read "measured 0, expected 0" for a limit that was kept: a reader took it for a check of nothing."""
    root = _quest(tmp_path)
    path = root / "needs" / "ORACLE_CHECK.json"
    record = json.loads(path.read_text(encoding="utf-8"))

    def row(returned: Any, value: float = 0.0, measure: str = "max(0, 40.0 - (frequency))") -> str:
        for c in record["attempts"][0]["checks"]:
            if c["name"] == FREQUENCY:
                c.update(value=value, computed_as=measure, returned=returned)
        path.write_text(json.dumps(record), encoding="utf-8")
        return next(line for line in pf.checks_table(root).splitlines() if FREQUENCY in line)

    assert "| 42.7 | at least 40 | 0.5 | met |" in row({"frequency": 42.7})
    assert "| 31.5 | at most 40 | 0.5 | met |" in row({"frequency": 31.5}, measure="max(0, (frequency) - 40.0)")
    for returned in ({}, None, {"frequency": float("nan")}, {"frequency": 38.0}):  # 38 does not give the judged 0
        assert "| 0 | 0 | 0.5 | met |" in row(returned)


# ---- 3: the judged number decides, never the plan's words -------------------------------------------------------------


def test_a_check_that_tested_another_number_says_so_whatever_the_plan_on_disk_says(tmp_path: Path) -> None:
    judged = _replace(_judged(), DEFLECTION, expected=3.7, value=3.68)
    root = _quest(tmp_path, judged)
    row = (f"{DEFLECTION} [1]: its check tested 3.7 ± 0.1 (met), not the published 3.6 ± 0.1, so the published value "
           "is not judged")
    plan_check = {"name": DEFLECTION, "kind": "published_value", "expected": 3.6, "tolerance": 0.1,
                  "reference": "[1], where it states: \"the tip deflects by 3.6 mm under 2 kN\""}
    outs = []
    for oracle in (plan_check, {**plan_check, "kind": "special_case", "expected": 3.7}, None):
        path = root / "needs" / "FROZEN_PROTOCOL.json"
        if oracle is None:
            path.unlink()
        else:
            path.write_text(json.dumps({"protocol": {"oracles": [oracle]}}), encoding="utf-8")
        outs.append(pf.checks_sentences(root))
    assert row in outs[0][1]
    assert outs[0] == outs[1] == outs[2], "the plan's protocol is never read"


# ---- 4: a partial pass -----------------------------------------------------------------------------------------------


def test_a_value_met_on_part_of_its_trials_says_how_many_were_judged_in_time(tmp_path: Path) -> None:
    judged = _replace(_judged(), DEFLECTION, partial={"judged": 7, "planned": 50})
    out = pf.checks_sentences(_quest(tmp_path, judged))
    assert (f"{DEFLECTION} [1], reproduced (3.62 against 3.6 ± 0.1) on each of the 7 trials judged in time "
            "(50 planned)") in out[1]
    assert "met on 7 of 50" not in out[1]


def test_one_other_check_not_met_is_said_in_full_and_the_met_ones_are_counted(tmp_path: Path) -> None:
    judged = _replace(_judged(), "mesh symmetry", value=0.4, passed_by_engine=False)
    out = pf.checks_sentences(_quest(tmp_path, judged))
    assert out[2].startswith("The other 2 checks: mesh symmetry: 0.4 against 0 ± 1e-09, ") and "not met" in out[2]
    assert out[2].endswith("; the remaining one was met; the table of the checks gives the number of each.")


# ---- 5: FI's check against its own computation of the source's construction ------------------------------------------


def test_the_check_against_fis_own_computation_of_the_construction_is_named_beside_its_limit(tmp_path: Path) -> None:
    own = known_values.construction_name(FREQUENCY)
    judged = _judged() + [_met(own, 40.3, 40.25, 0.2)]
    out = pf.checks_sentences(_quest(tmp_path, judged))
    assert (f"{FREQUENCY} [2], at or above the published limit 40, and at the source's own construction the code gives "
            "40.3, which agrees with a direct computation of that construction (40.25 ± 0.2)") in out[1]
    assert own not in out[2], "it is not listed again with the other checks"
    assert out[0] == "Before the main run the code was checked against 5 known answers given in the study's plan: 5 met."


# ---- 6: the check's band against the published tolerance ----------------------------------------------------------------


def test_the_checks_band_is_compared_with_the_published_tolerance(tmp_path: Path) -> None:
    stricter = pf.checks_sentences(_quest(tmp_path / "a", _replace(_judged(), DEFLECTION, limit=0.05)))
    assert (f"{DEFLECTION} [1], reproduced (3.62 against 3.6 ± 0.05, a stricter band than the published ± 0.1)"
            in stricter[1])
    wider = pf.checks_sentences(_quest(tmp_path / "b", _replace(_judged(), DEFLECTION, limit=0.5)))
    assert (f"{DEFLECTION} [1], its check was met only at the wider ± 0.5 (3.62 against 3.6), so the published ± 0.1 "
            "is not judged") in wider[1]
    failed = pf.checks_sentences(_quest(tmp_path / "c", _replace(_judged(), DEFLECTION, limit=0.05, value=3.67,
                                                                    passed_by_engine=False)))
    assert (f"{DEFLECTION} [1], its check at the stricter ± 0.05 was not met (3.67 against 3.6), so the published ± 0.1 "
            "is not judged") in failed[1]
    missed = pf.checks_sentences(_quest(tmp_path / "d", _replace(_judged(), DEFLECTION, value=3.75,
                                                                    passed_by_engine=False)))
    assert f"{DEFLECTION} [1], not reproduced (3.75 against 3.6 ± 0.1)" in missed[1]
    below = pf.checks_sentences(_quest(tmp_path / "e", _replace(_judged(), FREQUENCY, value=1.5,
                                                                   passed_by_engine=False)))
    assert f"{FREQUENCY} [2], below the published limit 40, by 1.5" in below[1]


# ---- 6b: a limit met inside its tolerance, short of the limit --------------------------------------------------------


def _with_known(root: Path, **changes: Any) -> Path:
    """The commission of ``root`` with its limit (the second known value) changed."""
    data = {"known_values": [COMMISSION["known_values"][0], {**COMMISSION["known_values"][1], **changes}]}
    commission.staged_path(root).write_text(json.dumps(data), encoding="utf-8")
    return root


def test_a_limit_met_inside_its_tolerance_but_short_of_it_says_by_how_much(tmp_path: Path) -> None:
    """A limit's check is the shortfall against 0 at the published tolerance, so a quantity short of the limit by less
    than the tolerance is met; the old code called that "at or above the published limit", which FI's record
    contradicts."""
    short = pf.checks_sentences(_quest(tmp_path / "a", _replace(_judged(), FREQUENCY, value=0.3)))
    assert (f"{FREQUENCY} [2], below the published limit 40 by 0.3, within the published tolerance ± 0.5, so met"
            in short[1])
    assert "at or above" not in short[1]
    stricter = pf.checks_sentences(_quest(tmp_path / "b", _replace(_judged(), FREQUENCY, value=0.3, limit=0.4)))
    assert (f"{FREQUENCY} [2], below the published limit 40 by 0.3, within the published tolerance ± 0.5, so met"
            in stricter[1])
    part = pf.checks_sentences(_quest(tmp_path / "c", _replace(_judged(), FREQUENCY, value=0.3,
                                                                  partial={"judged": 7, "planned": 50})))
    assert (f"{FREQUENCY} [2], below the published limit 40 by 0.3, within the published tolerance ± 0.5, so met on "
            "each of the 7 trials judged in time (50 planned)") in part[1]
    ceiling = pf.checks_sentences(_with_known(_quest(tmp_path / "d", _replace(_judged(), FREQUENCY, value=0.3)),
                                              bound="at_most"))
    assert (f"{FREQUENCY} [2], above the published limit 40 by 0.3, within the published tolerance ± 0.5, so met"
            in ceiling[1])
    on_side = pf.checks_sentences(_with_known(_quest(tmp_path / "e"), bound="at_most"))
    assert f"{FREQUENCY} [2], at or below the published limit 40." in on_side[1]


def test_a_limit_met_with_no_shortfall_is_on_its_side_whatever_the_band(tmp_path: Path) -> None:
    """A shortfall of exactly 0 is on the limit's side at any band; only a met shortfall above 0 depends on it."""
    wider = pf.checks_sentences(_quest(tmp_path / "a", _replace(_judged(), FREQUENCY, limit=5.0)))
    assert f"{FREQUENCY} [2], at or above the published limit 40." in wider[1]
    short_wider = pf.checks_sentences(_quest(tmp_path / "b", _replace(_judged(), FREQUENCY, value=0.3, limit=5.0)))
    assert (f"{FREQUENCY} [2], its check of the limit used ± 5 in place of the published ± 0.5, so the limit is not "
            "judged") in short_wider[1]


# ---- 6c: a published tolerance of 0 is judged at the rounding band FI reads it as ------------------------------------


def test_a_published_tolerance_of_0_is_judged_at_the_band_fi_reads_it_as(tmp_path: Path) -> None:
    """A tolerance of 0 is valid in a commission (and its template's default); FI judges it as rounding of a number of
    the expected value's size (core/oracle_check.py ``limit_of``). The old code compared the judged band with the raw 0,
    so such a value could never read reproduced, nor such a limit at or above."""
    from core import oracle_check

    def judged_at_0(name: str, expected: float, value: float) -> dict[str, Any]:
        e, lim, _mode = oracle_check.limit_of({"expected": expected, "tolerance": 0.0})
        return _met(name, value, e, lim, passed_by_engine=abs(value - e) <= lim)

    root = _quest(tmp_path / "a", [judged_at_0(DEFLECTION, 3.6, 3.6), judged_at_0(FREQUENCY, 0.0, 0.0)])
    data = {"known_values": [{**kv, "tolerance": 0.0} for kv in COMMISSION["known_values"]]}
    commission.staged_path(root).write_text(json.dumps(data), encoding="utf-8")
    out = pf.checks_sentences(root)
    assert (f"The check has its own runs, separate from the study's results. Against the 2 published values: {DEFLECTION} [1], reproduced (3.6 against 3.6 ± 0); "
            f"{FREQUENCY} [2], at or above the published limit 40.") == out[1]
    _quest(tmp_path / "b", [judged_at_0(DEFLECTION, 3.6, 3.6), judged_at_0(FREQUENCY, 0.0, 1e-15)])
    commission.staged_path(tmp_path / "b").write_text(json.dumps(data), encoding="utf-8")
    rounding = pf.checks_sentences(tmp_path / "b")
    assert f"{FREQUENCY} [2], at or above the published limit 40." in rounding[1], "a shortfall inside rounding is none"
    _quest(tmp_path / "c", [_met(DEFLECTION, 3.6, 3.6, 0.01)])
    commission.staged_path(tmp_path / "c").write_text(json.dumps(data), encoding="utf-8")
    wider = pf.checks_sentences(tmp_path / "c")
    assert (f"{DEFLECTION} [1], its check was met only at the wider ± 0.01 (3.6 against 3.6), so the published ± 0 is "
            "not judged") in wider[1]


# ---- 7, 7b: no check under the name, and a check with no number ---------------------------------------------------------


def test_a_known_value_with_no_judged_check_says_so_and_the_counts_add_up(tmp_path: Path) -> None:
    judged = [j for j in _judged() if j["name"] != FREQUENCY]
    out = pf.checks_sentences(_quest(tmp_path, judged))
    assert out[0] == "Before the main run the code was checked against 3 known answers given in the study's plan: 3 met."
    assert f"{FREQUENCY} [2] (published at least 40): no check was judged under this name" in out[1]
    assert out[1].startswith("The check has its own runs, separate from the study's results. Against the 2 published values:")
    assert out[2] == OTHERS, "1 named + 2 others = the 3 of the lead"


def test_a_known_value_check_with_no_number_to_judge_names_no_none(tmp_path: Path) -> None:
    judged = _replace(_judged(), FREQUENCY, value=None, expected=None, limit=None, passed_by_engine=None)
    out = pf.checks_sentences(_quest(tmp_path, judged))
    assert (f"{FREQUENCY} [2] (published at least 40): its check names no number that can be judged (the plan gave it "
            "no quantity to measure), so it was not judged") in out[1]
    assert "None" not in " ".join(out)


# ---- 8: no commission, or nothing judged ---------------------------------------------------------------------------------


def test_without_a_commission_the_met_checks_are_counted_and_the_others_told(tmp_path: Path) -> None:
    out = pf.checks_sentences(_quest(tmp_path / "a", commissioned=False, labels=None))
    assert out == [LEAD, "The table of the checks gives the number of each."]
    judged = _replace(_judged(), "mesh symmetry", name="mesh_symmetry_error", value=0.4, passed_by_engine=False)
    out = pf.checks_sentences(_quest(tmp_path / "b", judged, commissioned=False, labels=None))
    assert out[0].endswith(": 3 met, 1 not met.")
    assert out[1] == "Mesh symmetry error: 0.4 against 0 ± 1e-09, not met; the table of the checks gives the number of each."


def test_the_paragraph_names_no_identifier_and_no_formula_of_the_plan(tmp_path: Path) -> None:
    judged = _replace(_judged(), "mesh symmetry", name="mesh_symmetry_error", value=0.4, passed_by_engine=False,
                      formula="abs(left_sum - right_sum) / n_nodes", expected_formula="0 * n_nodes")
    for commissioned in (True, False):
        root = _quest(tmp_path / str(commissioned), judged, commissioned=commissioned)
        said = " ".join(pf.checks_sentences(root)) + pf.checks_table(root)
        assert "esh symmetry error" in said and "mesh_symmetry_error" not in said and "n_nodes" not in said, said


def test_a_commission_with_nothing_judged_adds_nothing(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": "failed", "attempts": []}), encoding="utf-8")
    assert pf.checks_sentences(root) == []


# ---- 9: labels from the paper's own reference list ------------------------------------------------------------------------


def test_the_label_is_the_papers_own_never_the_plans(tmp_path: Path) -> None:
    root = _quest(tmp_path, labels={"beam_handbook.txt": "1"})
    (root / "needs" / "FROZEN_PROTOCOL.json").write_text(json.dumps({"protocol": {"oracles": [
        {"name": DEFLECTION, "kind": "published_value", "expected": 3.6, "tolerance": 0.1,
         "reference": "[2], where it states: \"the tip deflects by 3.6 mm under 2 kN\""}]}}), encoding="utf-8")
    out = pf.checks_sentences(root)
    assert f"{DEFLECTION} [1], reproduced" in out[1]
    assert f"{FREQUENCY}, at or above the published limit 40" in out[1], "no record of its label: no label"
    bare = pf.checks_sentences(_quest(tmp_path / "old", labels=None))
    assert f"{DEFLECTION}, reproduced" in bare[1] and "[" not in bare[1], "a quest written by an older FI: no label"


# ---- 10: the writer's note no longer carries the prompt's own example -----------------------------------------------------


def test_the_writers_note_has_no_example_requirement_and_the_typed_code_files_item_stays(tmp_path: Path) -> None:
    root = tmp_path
    (root / ".fi").mkdir()
    (root / ".fi" / tr.FILE).write_text(json.dumps({"constraints": ["Run on one laptop.", "Keep it under an hour."]}),
                                        encoding="utf-8")
    (root / ".fi" / tr.COVERED_FILE).write_text(json.dumps({"not_done": [
        {"name": "the code in one file", "kind": "code_files"}]}), encoding="utf-8")
    note = tr.write_note(root)
    assert "The topic set these requirements on the study and the paper: Run on one laptop; Keep it under an hour." in note
    assert "For each requirement the study did not meet, say plainly in the discussion" in note
    # neither is named to a writer whose topic sets none: a paper said "the topic sets no run-time limit"
    assert "seed" not in note and "run time against" not in note and "never says that all were met" in note
    assert "the code files" not in note and "uncertainty of every number" not in note
    assert [i.name for i in pf.required_items(root)] == ["the code in one file"]


def test_the_writers_note_asks_for_the_seed_and_the_time_a_topic_sets(tmp_path: Path) -> None:
    (tmp_path / ".fi").mkdir()
    (tmp_path / ".fi" / tr.FILE).write_text(json.dumps({"constraints": ["Use a fixed seed.", "It must run in under 60 seconds."]}),
                                            encoding="utf-8")
    assert "State the seed the code used and the measured run time against the topic's limit in the Methods" in tr.write_note(tmp_path)
    # a duration of the subject beside another requirement that says "run" is no time limit of the study
    (tmp_path / ".fi" / tr.FILE).write_text(json.dumps({"constraints": ["The mixing time is under 60 seconds", "The code must run on a laptop"]}),
                                            encoding="utf-8")
    assert "run time against" not in tr.write_note(tmp_path)
    from core import disclosure

    assert disclosure._topic_limit(["The mixing time is under 60 seconds", "The code must run on a laptop"], "") is None
    assert disclosure._topic_limit(["It must run in under 60 seconds", "Run it on one laptop"], "") == 60.0


# ---- 11: the write step keeps the labels the paper's reference list gives --------------------------------------------------


def _engine(tmp_path: Path, audience: str = "external") -> Any:
    from core.config import Config, KnowledgeConfig, OutputConfig, ProviderConfig
    from core.engine import Engine

    eng = Engine(Config(topic="How far does a made-up cantilever beam bend?", provider=ProviderConfig(name="openai"),
                        knowledge=KnowledgeConfig(enabled=False),
                        output=OutputConfig(output_dir=tmp_path / "out", audience=audience)))
    root = eng.quest_root
    _quest(root, labels=None)
    eng.config.commission = commission.staged_path(root)
    return eng


def _literature(root: Path) -> list[dict[str, Any]]:
    names = commission.staged_names(COMMISSION)
    papers = root / "inputs" / "papers"
    return [
        {"content": "an earlier note", "metadata": {"kind": "fi_critique", "title": "An internal note", "year": "2025"}},
        {"content": "modes", "metadata": {"source": "user_supplied", "title": "Modes", "year": "2020",
                                          "path": str(papers / names["vibration_notes.txt"])}},
        {"content": "beams", "metadata": {"source": "user_supplied", "title": "Beams", "year": "2019",
                                          "path": str(papers / names["beam_handbook.txt"])}}]


def test_the_write_step_records_the_labels_of_the_papers_reference_list(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    state = {"topic": "t", "literature": _literature(eng.quest_root), "exec_result": {"duration_s": 3.0}}
    section = eng._paper_record_section(state)
    assert run_facts.read(eng.quest_root)["source_labels"] == {"vibration_notes.txt": "1", "beam_handbook.txt": "2"}
    assert f"{DEFLECTION} [2], reproduced" in section and f"{FREQUENCY} [1], at or above" in section
    assert f"{DEFLECTION} [2], reproduced" in eng._patch_record_block(state), "the passage editor reads the same label"


def test_the_write_step_records_the_papers_number_for_each_source_the_plan_lists(tmp_path: Path) -> None:
    """The plan numbered its sources before the paper's list existed; the record kept at the write step says which number
    the paper gives each, and a plan that lists none clears an earlier record."""
    eng = _engine(tmp_path)
    lit = _literature(eng.quest_root)
    (eng.quest_root / "plan.md").write_text(
        "# Plan\n\n## The sources this quest found\n\n- [12] Beams\n- [7] A work the paper does not hold\n", encoding="utf-8")
    eng._keep_plan_source_numbers(lit, cited=2)
    assert run_facts.plan_sources(eng.quest_root) == {"12": "2", "7": ""}
    (eng.quest_root / "plan.md").write_text("# Plan\n", encoding="utf-8")
    eng._keep_plan_source_numbers(lit, cited=2)
    assert run_facts.plan_sources(eng.quest_root) == {}, "no stale record of an earlier plan"


def test_the_labels_follow_the_papers_audience(tmp_path: Path) -> None:
    eng = _engine(tmp_path, audience="internal")
    lit = _literature(eng.quest_root)
    assert known_values.labels(lit, COMMISSION) == {"vibration_notes.txt": "1", "beam_handbook.txt": "2"}
    assert known_values.labels(lit, COMMISSION, audience="internal") == {"vibration_notes.txt": "2",
                                                                         "beam_handbook.txt": "3"}
    eng._paper_record_section({"topic": "t", "literature": lit})
    assert run_facts.read(eng.quest_root)["source_labels"] == {"vibration_notes.txt": "2", "beam_handbook.txt": "3"}


def test_numbers_are_compared_relative_to_their_size(tmp_path: Path) -> None:
    """A published value given at a tiny scale: a band five times the published tolerance is a wider band, never the
    same one because both are close to 0."""
    root = _quest(tmp_path, [_met(DEFLECTION, 3.1e-10, 3e-10, 5e-10)])
    data = {"known_values": [{**COMMISSION["known_values"][0], "value": 3e-10, "tolerance": 1e-10}]}
    commission.staged_path(root).write_text(json.dumps(data), encoding="utf-8")
    out = pf.checks_sentences(root)
    assert (f"{DEFLECTION} [1], its check was met only at the wider ± 5e-10 (3.1e-10 against 3e-10), so the published "
            "± 1e-10 is not judged") in out[1]


# ---- 12: FI's Run paragraph is not one of the writer's citations ---------------------------------------------------------


def test_the_citation_check_leaves_fis_run_paragraph_to_fi(tmp_path: Path) -> None:
    """The Run paragraph now names a source's label ([1]) beside a published value; it is FI's text from its records,
    filled again on every render. The citation check read it as the writer's citation and could judge and repair it."""
    from core import citation_support as cs

    run = pf.run_facts_text(_quest(tmp_path))
    paper = ("# Beam\n\n## Methods\nThe beam bends as the handbook predicts [1].\n\n<!-- fi:fact-run_facts -->" + run
             + "<!-- /fi:fact-run_facts -->\n\n## References\n1. Beams.\n2. Modes.\n")
    assert "[1], reproduced" in run
    sites = cs.find_sites(paper)
    assert [s.text.strip() for s in sites] == ["The beam bends as the handbook predicts [1]."]


# ---- 13: the labels are the References', after FI numbers them in the order the text first cites them ---------------------


def test_the_labels_kept_after_the_references_are_numbered_are_the_references(tmp_path: Path) -> None:
    """The write step kept the labels of the writer's literature block; FI then numbers the References in the order the
    text first cites them, so a source the text cites first became [1] while the Run paragraph still called it [2]."""
    from core.engine_base import _finalize_paper_sources_numbered

    eng = _engine(tmp_path)
    lit = _literature(eng.quest_root)
    eng._keep_source_labels(lit)
    assert run_facts.source_labels(eng.quest_root) == {"vibration_notes.txt": "1", "beam_handbook.txt": "2"}
    body, ordered, _dropped, numbering = _finalize_paper_sources_numbered(
        "# Beam\n\nThe tip deflects as the handbook gives [2]. The first mode is as the notes give [1].\n", lit, "external")
    eng._keep_source_labels(ordered, cited=len(numbering))
    assert run_facts.source_labels(eng.quest_root) == {"beam_handbook.txt": "1", "vibration_notes.txt": "2"}
    assert "1. (2019). Beams" in body and "2. (2020). Modes" in body
    assert f"{DEFLECTION} [1], reproduced" in pf.checks_sentences(eng.quest_root)[1]
    _b, ordered, _d, numbering = _finalize_paper_sources_numbered("# Beam\n\nAs the handbook gives [2].\n", lit, "external")
    eng._keep_source_labels(ordered, cited=len(numbering))
    assert run_facts.source_labels(eng.quest_root) == {"beam_handbook.txt": "1"}, "a source the text does not cite: no label"


def test_after_the_citation_check_numbers_the_references_again_the_paragraph_and_the_record_agree(tmp_path: Path) -> None:
    """After the citation check FI numbers the References again on the delivered paper, where the Run paragraph is
    filled: its own labels are renumbered with the text, and the record kept then names the same numbers."""
    from core.engine_base import _finalize_paper_sources_numbered, _finalize_with_numbering

    eng = _engine(tmp_path)
    lit = _literature(eng.quest_root)
    draft = "# Beam\n\nThe first mode is as the notes give [1]. The tip deflects as the handbook gives [2].\n"
    paper, ordered, _dropped, numbering = _finalize_paper_sources_numbered(draft, lit, "external")
    eng._keep_source_labels(ordered, cited=len(numbering))
    run = pf.run_facts_text(eng.quest_root)
    assert f"{FREQUENCY} [1], at or above" in run and f"{DEFLECTION} [2], reproduced" in run
    filled = paper.replace("\n\n## References", f"\n\n<!-- fi:fact-run_facts -->{run}<!-- /fi:fact-run_facts -->"
                                                  "\n\n## References", 1)
    # the citation check took the notes' citation out: the handbook is now the first source the text cites
    edited = filled.replace("The first mode is as the notes give [1]. ", "")
    final, again, numbering = _finalize_with_numbering(edited, ordered, "external")
    eng._keep_source_labels(again, cited=len(numbering))
    assert "The tip deflects as the handbook gives [1]." in final and "1. (2019). Beams" in final
    assert run_facts.source_labels(eng.quest_root)["beam_handbook.txt"] == "1"
    shown = final.split("<!-- fi:fact-run_facts -->", 1)[1].split("<!-- /fi:fact-run_facts -->", 1)[0]
    assert f"{DEFLECTION} [1], reproduced" in shown and f"{DEFLECTION} [1], reproduced" in pf.run_facts_text(eng.quest_root)
    refs = final.split("## References", 1)[1]
    # The text no longer cites the notes, but FI's paragraph does: the References keep them, under the paragraph's label.
    assert run_facts.source_labels(eng.quest_root) == {"beam_handbook.txt": "1", "vibration_notes.txt": "2"}
    assert "2. (2020). Modes" in refs and f"{FREQUENCY} [2], at or above" in shown


# ---- 14: the write step and the citation check, as nodes of the graph, keep the References' labels ------------------------

NOTES = "The first mode of the unloaded beam lies above 40 Hz."
HANDBOOK = "Under a 2 kN load at the free end the tip deflects by 3.6 mm."


def _node_engine(tmp_path: Path) -> Any:
    eng = _engine(tmp_path)
    eng.config.output.kinds = ["paper_md"]
    eng.config.pauses.review = "off"  # type: ignore[assignment]
    (eng.quest_root / "paper").mkdir(parents=True, exist_ok=True)
    return eng


def _node_literature(root: Path) -> list[dict[str, Any]]:
    lit = _literature(root)
    lit[1]["content"], lit[2]["content"] = NOTES, HANDBOOK
    return lit


def test_the_write_node_keeps_the_labels_the_references_give(tmp_path: Path) -> None:
    """The writer cites by its literature block (notes [1], handbook [2]); FI numbers the References in the order the
    text first cites them (handbook 1). The node must keep the References' labels, not the block's."""
    import asyncio

    eng = _node_engine(tmp_path)

    async def chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        return ("# Beam\n\n## Abstract\nA made-up beam.\n\n## Methods\nThe tip deflects as the handbook gives [2]. "
                "The first mode is as the notes give [1].\n\n{{run_facts}}\n\n## Results\nAs planned.\n")

    eng._chat = chat  # type: ignore[method-assign]
    out = asyncio.run(eng._node_write({"topic": "t", "literature": _node_literature(eng.quest_root)}))  # type: ignore[arg-type]
    text = Path(out["paper_md"]).read_text(encoding="utf-8")
    assert run_facts.source_labels(eng.quest_root) == {"beam_handbook.txt": "1", "vibration_notes.txt": "2"}
    assert "The tip deflects as the handbook gives [1]." in text and "1. (2019). Beams" in text
    assert f"{DEFLECTION} [1], reproduced" in text and f"{FREQUENCY} [2], at or above" in text


def test_the_citation_check_node_keeps_the_labels_of_the_references_it_numbers_again(tmp_path: Path) -> None:
    """The citation check takes out the text's only citation of the notes, so the handbook becomes [1]; the record kept
    after the write still says notes 1. The node must keep the labels the References now give."""
    import asyncio
    import re

    eng = _node_engine(tmp_path)

    async def writer(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        return ("# Beam\n\n## Abstract\nA made-up beam.\n\n## Methods\nThe first mode is as the notes give [1]. "
                "The tip deflects as the handbook gives [2].\n\n{{run_facts}}\n\n## Results\nAs planned.\n")

    eng._chat = writer  # type: ignore[method-assign]
    state = {"topic": "t", "literature": _node_literature(eng.quest_root)}
    state = {**state, **asyncio.run(eng._node_write(state))}  # type: ignore[arg-type]
    assert run_facts.source_labels(eng.quest_root) == {"vibration_notes.txt": "1", "beam_handbook.txt": "2"}
    asked: list[str] = []

    async def reader(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        if "**Citation Reader**" in prompt:
            pairs = re.findall(r"^(\S+) \| cites \[(\w+)\] \| (.*)$", prompt, re.M)
            asked.extend(sentence for _pid, _label, sentence in pairs)
            return json.dumps({"verdicts": [
                {"id": pid, "supported": True, "quote": HANDBOOK} if "handbook" in sentence else
                {"id": pid, "supported": False, "quote": "", "why": "the notes give no such passage"}
                for pid, _label, sentence in pairs]})
        if "**Citation Fixer**" in prompt:
            return json.dumps({"fixes": [{"id": item, "action": "drop_sentence"}
                                         for item in re.findall(r"^Item (\S+) \(", prompt, re.M)]})
        return json.dumps({"claims": []})

    eng._chat = reader  # type: ignore[method-assign]
    out = asyncio.run(eng._node_citation_check({**state, "review": {"verdict": "accept", "must_flag_hits": []},
                                                "iteration": 1}))  # type: ignore[arg-type]
    final = Path(state["paper_md"]).read_text(encoding="utf-8")
    assert asked and not any("published" in s for s in asked), "FI's paragraph is not judged"
    assert f"{DEFLECTION} [1], reproduced" in final and f"{FREQUENCY} [2], at or above" in final, \
        "nor edited: it keeps the label of every source it names"
    shown = final.split("<!-- fi:fact-run_facts -->", 1)[1].split("<!-- /fi:fact-run_facts -->", 1)[0]
    assert shown.strip() == pf.run_facts_text(eng.quest_root).strip(), "nor changed: it is the paragraph FI renders"
    assert "notes give" not in final and "The tip deflects as the handbook gives [1]." in final
    assert run_facts.source_labels(eng.quest_root) == {"beam_handbook.txt": "1", "vibration_notes.txt": "2"}
    assert f"{DEFLECTION} [1], reproduced" in pf.run_facts_text(eng.quest_root), "the next render reads the same labels"
    assert out.get("citation_next") == "done"
