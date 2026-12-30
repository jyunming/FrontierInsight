"""The run's facts reach the paper as one paragraph FI writes and places itself, ``{{run_facts}}`` (core/paper_facts.py):
composed from FI's records (the counts and the measured run time; the delivered code's own run and the topic's time
limit are QUALITY.md's), put at the end of the Methods, never asked of the writer. No model is called; the quests are
made up here (a neutral study of a made-up bridge sensor)."""

from __future__ import annotations

import json
from pathlib import Path

from core import code_project
from core import paper_facts as pf

TOPIC = "Compare two sensor filters on a simulated bridge. Keep the run under 60 seconds."


def _quest(tmp_path: Path, trials_run: dict | None, *, settings: int = 0, per: int = 0, failed: int = 0) -> Path:
    (tmp_path / ".fi").mkdir(parents=True, exist_ok=True)
    if trials_run is not None:
        (tmp_path / ".fi" / "run_facts.json").write_text(json.dumps({"trials_run": trials_run}), encoding="utf-8")
    if settings:
        (tmp_path / "raw").mkdir(exist_ok=True)
        rows = []
        for s in range(settings):
            rows.append({"event": "planned", "cell": f"gain={s}", "trials": per})
            rows += [{"event": "trial", "cell": f"gain={s}", "trial": t, "seed": 100 + t,
                      "status": "failed" if failed and s == 0 and t < failed else "ok", "duration_s": 0.1}
                     for t in range(per)]
        (tmp_path / "raw" / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return tmp_path


AT_ONCE = {"wall_s": 611.11, "trials": 680, "cells": 680, "trial_sum_s": 31.27, "at_once": 16, "settings_s": 9200.32}
PAPER = "# A title\n\n## Abstract\nShort.\n\n## Methods\nWe ran it.\n\n## Results\nIt agrees.\n\n## Limitations\nFew.\n"


# ---- the paragraph ---------------------------------------------------------------------------------------------------


def test_settings_run_at_the_same_time_read_as_whole_sentences(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    text = pf.run_facts_text(root)
    assert text == (
        "**Run.** The 680 settings ran 16 at a time; the run took 611.1 s (about 10.2 minutes). The trials' own "
        "computation adds up to 31.3 s.")
    assert "((" not in text and ") (" not in text, "no nested or stacked brackets"


def test_the_delivered_codes_own_run_and_the_time_limit_are_not_in_the_paragraph(tmp_path: Path) -> None:
    """Before: the paragraph also described how the delivered code runs and judged it against the topic's time limit."""
    over = _quest(tmp_path / "a", {**AT_ONCE, "trial_sum_s": 75.0, "settings_s": 400.0})
    assert "topic's limit" not in pf.run_facts_text(over) and "delivered code" not in pf.run_facts_text(over)
    timed = _quest(tmp_path / "b", {**AT_ONCE, "trial_sum_s": 5.0, "settings_s": 50.0})
    (timed / "code").mkdir()
    (timed / "code" / "run.py").write_text("print(1)", encoding="utf-8")
    (timed / "needs").mkdir()
    (timed / code_project.CHECK_RECORD).write_text(json.dumps(
        {"ok": True, "status": "ran", "seconds": 96, "run_seconds": 21.4, "code": code_project.code_digest(timed)}),
        encoding="utf-8")
    text = pf.run_facts_text(timed)
    assert "clean environment" not in text and "21.4" not in text and "topic's limit" not in text
    assert text.startswith("**Run.** The 680 settings ran 16 at a time; the run took 611.1 s")


def test_the_paragraph_says_how_the_printed_intervals_are_made_not_how_the_plan_meant_to(tmp_path: Path) -> None:
    """Before: the only statement of a method was the plan's (a bootstrap), copied by the writer beside intervals FI had
    made with another one."""
    from core import frozen_protocol

    root = _quest(tmp_path, AT_ONCE)
    frozen_protocol.freeze(root, {
        "metrics": [{"id": "drift", "kind": "mean", "estimand": "the drift in one run", "unit": "one run"},
                    {"id": "alarm", "kind": "proportion", "estimand": "the share of runs with an alarm", "unit": "one run"}], "grid": {"gain": [1, 2]},
        "ci_method": "percentile bootstrap, 2000 resamples; Clopper-Pearson for the share"}, approved_by="auto: test", source="test")
    cells = [{"cell": {"gain": g}, "key": f"gain={g}", "planned": 4, "ok": 4, "failed": 0,
              "metrics": {"drift": {"values": [1.0, 1.2, 0.9, 1.4]}, "alarm": {"values": [0, 1, 1, 0]}}} for g in (1, 2)]
    (root / "raw").mkdir()
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    text = pf.run_facts_text(root)
    assert ("Of the 95% intervals, that of a share of the trials is a Wilson interval and that of a mean is a Student t "
            "interval over the trials that gave a value.") in text
    assert "bootstrap" not in text and "Clopper" not in text
    told = pf.writer_section(root)
    assert "name no method of an interval from it" in told and "Student t interval" in told
    # the claim check reads the same statement beside the plan, whose own words name another method
    from core.engine_base import _claim_method_block

    block = _claim_method_block(root, {})  # type: ignore[typeddict-item]
    assert "bootstrap" in block and "HOW THE PAPER'S INTERVALS ARE MADE" in block and "is a Student t interval over the trials" in block


def test_the_analysis_is_given_the_printed_intervals_as_the_only_ones(tmp_path: Path) -> None:
    """Before: the analysis saw only the script's own interval of a mean, made by another method, and wrote a finding
    ("just outside") that the paper's printed interval of the same mean does not bear."""
    import asyncio

    from tests.test_disclosure import _engine

    eng = _engine(tmp_path)
    protocol = {"metrics": [{"id": "drift", "kind": "mean", "estimand": "the drift in one run", "unit": "one run"}],
                "grid": {"gain": [1, 2]}}
    eng._protocol_block = lambda state: protocol  # type: ignore[assignment,method-assign]
    cells = [{"cell": {"gain": g}, "key": f"gain={g}", "planned": 4, "ok": 4, "failed": 0,
              "metrics": {"drift": {"values": [1.0, 1.2, 0.9, 1.4]}}} for g in (1, 2)]
    (eng.quest_root / "raw").mkdir(parents=True, exist_ok=True)
    (eng.quest_root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    prompts: dict[str, str] = {}

    async def capture(prompt: str, *, node: str | None = None, **kw: object) -> str:
        prompts.setdefault(node or "", prompt)
        return json.dumps({"summary": "ok", "key_findings": []})

    eng._chat = capture  # type: ignore[assignment,method-assign]
    asyncio.run(eng._node_analyze({"topic": "t", "iteration": 0, "result_json": {"drift": 1.125, "drift_boot_ci": [0.95, 1.3]}}))
    assert "- drift at gain = 1: 1.1250 (0.77222 to 1.4778)" in prompts["analyze"]
    assert "the only intervals of these results" in prompts["analyze"]


def test_settings_run_one_after_another_and_the_counts(tmp_path: Path) -> None:
    root = _quest(tmp_path, {"wall_s": 42.0, "trials": 12, "cells": 4, "trial_sum_s": 41.0, "at_once": 1},
                  settings=4, per=3, failed=2)
    text = pf.run_facts_text(root)
    assert text == ("**Run.** The study ran 4 settings, 3 trials in each. 2 trials failed. The run took 42 s. "
                    "The computation of one setting took 0.3 s (the median of the 3 settings without a failed trial).")
    clean = _quest(tmp_path / "c", {"wall_s": 42.0, "trials": 12, "cells": 4, "trial_sum_s": 41.0, "at_once": 1},
                   settings=4, per=3)
    assert "No trial failed." in pf.run_facts_text(clean)


def test_the_paragraph_says_what_one_setting_took(tmp_path: Path) -> None:
    """A commission asked for the time per setting, FI's ledger held it, and every paper said it was not recorded."""
    root = _quest(tmp_path, AT_ONCE, settings=5, per=2)
    rows = []
    for cell, times in (("gain=0", [0.01, 0.02]), ("gain=1", [1.0, 1.5]), ("gain=2", [4.0, 5.0]), ("gain=3", [9.0, None])):
        rows.append({"event": "planned", "cell": cell, "trials": 2})
        rows += [{"event": "trial", "cell": cell, "trial": i, "status": "ok" if t else "failed", "duration_s": t}
                 for i, t in enumerate(times)]
    ledger = root / "raw" / "ledger.jsonl"

    def said() -> str:
        ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return pf.run_facts_text(root)

    # the setting with a failed trial is left out
    assert said().endswith("The computation of one setting took 2.5 s (the median of the 3 settings without a failed "
                           "trial; the shortest under 0.1 s, the longest 9 s).")
    # a setting that was run again counts with its last run, and one whose rows stop short does not count
    rows += [{"event": "planned", "cell": "gain=2", "trials": 2}]
    rows += [{"event": "trial", "cell": "gain=2", "trial": i, "status": "ok", "duration_s": 3.0} for i in range(2)]
    assert "the longest 6 s)." in said()
    rows.append({"event": "planned", "cell": "gain=1", "trials": 2})
    assert "of the 2 settings without a failed trial; the shortest under 0.1 s, the longest 6 s)." in said()
    rows += [{"event": "trial", "cell": "gain=1", "trial": 0, "status": "ok", "duration_s": 1.0},
             {"event": "trial", "cell": "gain=1", "trial": 1, "status": "ok", "duration_s": -1.0}]
    assert "of the 2 settings without a failed trial" in said(), "a time that cannot be one is left out"
    del rows[3:]  # one setting alone: the run's own time says it
    assert "one setting" not in said()


def test_no_record_gives_no_block(tmp_path: Path) -> None:
    root = _quest(tmp_path, None)
    assert pf.run_facts_text(root) == ""
    assert pf.block_text(root, "run_facts") == ""
    assert pf.place_blocks(PAPER, root) == PAPER, "nothing to place"


# ---- where FI puts it ------------------------------------------------------------------------------------------------


def _at(text: str, root: Path) -> str:
    return pf.place_blocks(text, root)


def test_fi_puts_the_block_at_the_end_of_the_methods(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    out = _at(PAPER, root)
    assert out.index("We ran it.") < out.index("{{run_facts}}") < out.index("## Results")
    assert "We ran it.\n\n{{run_facts}}\n\n## Results" in out


def test_without_a_methods_heading_it_goes_before_the_results_or_after_the_abstract(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    no_methods = "# T\n\n## Abstract\nShort.\n\n## Results\nIt agrees.\n"
    out = _at(no_methods, root)
    assert out.index("Short.") < out.index("{{run_facts}}") < out.index("## Results")
    only_abstract = "# T\n\n## Abstract\nShort.\n\n## Introduction\nPlain text.\n"
    out = _at(only_abstract, root)
    assert out.index("Short.") < out.index("{{run_facts}}") < out.index("Plain text.")
    bare = "# T\n\nJust text.\n"
    assert _at(bare, root).index("{{run_facts}}") < _at(bare, root).index("Just text.")


def test_the_writers_own_place_is_kept_and_a_second_pass_adds_nothing(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    own = PAPER.replace("It agrees.", "It agrees.\n\n{{run_facts}}")
    assert _at(own, root) == own, "the writer put it in the Results; FI leaves it there"
    placed = _at(PAPER, root)
    filled = pf.render(placed, root, topic=TOPIC).text
    assert filled.count("**Run.**") == 1 and "{{" not in filled
    again = pf.render(_at(filled, root), root, topic=TOPIC).text
    assert again == filled, "FI's own filled block comes back from a review and gets no second copy"
    assert again.count("**Run.**") == 1


def test_render_fills_the_block_between_markers_and_a_re_render_takes_the_records_as_they_are(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    filled = pf.render(_at(PAPER, root), root, topic=TOPIC).text
    assert "<!-- fi:fact-run_facts -->\n**Run.** The 680 settings ran" in filled
    assert "The 680 settings ran" not in pf.without_blocks(filled)
    assert "{{run_facts}}" in pf.to_placeholders(filled)
    _quest(tmp_path, {**AT_ONCE, "wall_s": 700.0})
    assert "the run took 700 s" in pf.render(filled, root, topic=TOPIC).text


# ---- the checks -------------------------------------------------------------------------------------------------------


def test_a_missing_seed_or_run_time_placeholder_is_no_fault_of_the_paper(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    bare = pf.render(PAPER, root, topic=TOPIC).text
    assert pf.placement_hits(bare, root, topic=TOPIC) == []
    assert pf.check(bare, root, topic=TOPIC) == []
    # an unknown name between double braces is still sent back
    assert pf.placement_hits(pf.render("# T\n\n## Methods\nIt used {{bogus}}.\n", root, topic=TOPIC).text, root, topic=TOPIC)


def test_the_typed_number_check_does_not_read_fis_block_as_numbers_the_writer_typed(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    filled = pf.render(_at(PAPER, root), root, topic=TOPIC).text
    assert "611.1 s" in filled and "680" in filled
    assert pf.typed_hits(filled, {}, TOPIC) == []
    assert pf.untraced_typed(filled, {}, TOPIC) == []
    # a known positive: the same number typed by the writer outside the block is read
    typed = filled.replace("We ran it.", "We ran it in 611.1 s.")
    assert any("611.1" in h for h in pf.typed_hits(typed, {}, TOPIC)) or pf.untraced_typed(typed, {}, TOPIC)


def test_the_writer_is_told_about_the_paragraph_and_no_longer_about_required_placeholders(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    text = pf.writer_section(root)
    assert "Required" not in text and "{{seed}}" not in text and "{{run_time}}" not in text
    assert "Example (in the Methods)" not in text
    assert "the run facts in the Methods" not in text and "The 680 settings ran 16 at a time" in text
    assert "Do not state these facts yourself" in text
    assert pf.writer_section(_quest(tmp_path / "none", None)) == ""


def test_the_old_placeholders_of_a_resumed_draft_are_still_filled(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    out = pf.render("# T\n\n## Methods\nIt took {{run_time}}.\n", root, topic=TOPIC)
    assert not out.unfilled and "611.1 s" in out.text


def test_one_trial_in_each_setting_reads_singular(tmp_path: Path) -> None:
    """A deterministic study runs one trial per setting: the count reads "1 trial", not "1 trials"."""
    root = _quest(tmp_path, None, settings=3, per=1)
    text = pf.run_facts_text(root)
    assert "The study ran 3 settings, 1 trial in each." in text
    assert "1 trials" not in text


def test_a_draft_holding_fis_paragraph_without_its_markers_gets_no_second_one(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    filled = pf.render(_at(PAPER, root), root, topic=TOPIC).text
    bare = pf.without_marks(filled)
    again = pf.render(_at(bare, root), root, topic=TOPIC).text
    assert again.count("**Run.**") == 1


def test_a_heading_inside_a_structured_abstract_is_never_where_the_paragraph_goes(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    paper = ("# T\n\n## Abstract\n\n### Background\nb\n\n### Methods\nm\n\n### Results\nr\n\n"
             "## 2 Study design\nWe ran it.\n\n## 3 Results\nIt agrees.\n")
    out = _at(paper, root)
    assert out.index("We ran it.") < out.index("{{run_facts}}") < out.index("## 3 Results")
    assert out.index("### Results") < out.index("{{run_facts}}")


def test_singular_settings(tmp_path: Path) -> None:
    root = _quest(tmp_path, {"wall_s": 5.0, "trials": 3, "cells": 1, "trial_sum_s": 4.0, "at_once": 4,
                             "settings_s": 20.0}, settings=1, per=3)
    text = pf.run_facts_text(root)
    assert "The study ran 1 setting, 3 trials in each." in text and "The 1 setting ran 4 at a time" in text
    assert "1 settings" not in text


def test_trials_cut_off_by_the_time_limit_are_said_beside_no_failure(tmp_path: Path) -> None:
    from core import trial_runner

    root = _quest(tmp_path, None, settings=2, per=3, failed=3)
    (root / ".fi" / "trial_checks.json").write_text(json.dumps({"out_of_time": [{"key": "gain=0", "planned": 3, "trials": 3}]}),
                                                    encoding="utf-8")
    # FI's ledger records each trial the time limit cut off as failed, with its reason (OUT_OF_TIME)
    path = root / "raw" / "ledger.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    path.write_text("\n".join(json.dumps({**r, "reason": trial_runner.OUT_OF_TIME} if r.get("status") == "failed" else r)
                              for r in rows) + "\n", encoding="utf-8")
    text = pf.run_facts_text(root)
    assert "No trial failed; 3 were cut off by the time limit." in text


def test_with_only_the_trials_least_time_the_paragraph_says_the_whole_run_was_not_timed(tmp_path: Path) -> None:
    root = _quest(tmp_path, None)
    (root / "raw").mkdir()
    rows = [{"event": "trial", "cell": "a", "trial": 0, "seed": 1, "status": "ok", "duration_s": 100.0}]
    (root / "raw" / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    text = pf.run_facts_text(root)  # only the trials' least time is known
    assert text.endswith("The trials alone took at least 100 s. The whole run was not timed.")


def test_a_paper_resumed_straight_into_review_gets_the_run_paragraph(tmp_path: Path) -> None:
    from tests.test_disclosure import _engine

    root = _quest(tmp_path, AT_ONCE)
    eng = _engine(root)
    eng.config.topic = TOPIC
    paper = root / "paper" / "paper.md"
    paper.write_text(PAPER, encoding="utf-8")
    state = {"topic": TOPIC, "paper_md": str(paper), "exec_result": {"duration_s": 5.0}}
    eng._refresh_paper_facts(state)  # type: ignore[arg-type]
    first = paper.read_text(encoding="utf-8")
    assert first.count("**Run.**") == 1 and first.index("We ran it.") < first.index("**Run.**") < first.index("## Results")
    eng._refresh_paper_facts(state)  # type: ignore[arg-type]
    assert paper.read_text(encoding="utf-8") == first


def test_a_stale_or_writer_typed_run_line_is_replaced_by_fis_current_paragraph(tmp_path: Path) -> None:
    root = _quest(tmp_path, AT_ONCE)
    stale = PAPER.replace("We ran it.\n", "We ran it.\n\n**Run.** The run took 3.0 s.\n")
    out = pf.render(_at(stale, root), root, topic=TOPIC).text
    assert out.count("**Run.**") == 1
    assert "3.0 s" not in out and "611.1 s" in out


# ---- the known-answer checks FI judged before the main run --------------------------------------------------------------

#: FI's record of three checks of the made-up sensor study: one met, one bound check met on part of its trials (its
#: measure names a returned value), one not met.
ORACLE = {"status": "warned", "judged_by": "engine", "attempts": [{
    "attempt": 0,
    "checks": [{"name": "filter gain at rest", "value": 0.5, "measured_by": "engine"},
               {"name": "settling time stays under its limit", "value": 0.0, "measured_by": "engine",
                "computed_as": "max(settle_s - 2.5, 0)", "returned": {"settle_s": 2.41, "gain": 0.5}},
               {"name": "noise floor", "value": 0.031, "measured_by": "engine"}],
    "judged": [{"name": "filter gain at rest", "value": 0.5, "expected": 0.5, "limit": 0.001, "passed_by_engine": True,
                "measured_by": "engine"},
               {"name": "settling time stays under its limit", "value": 0.0, "expected": 0.0, "limit": 1e-6,
                "passed_by_engine": True, "measured_by": "engine", "partial": {"judged": 12, "planned": 40}},
               {"name": "noise floor", "value": 0.031, "expected": 0.02, "limit": 0.005, "passed_by_engine": False,
                "measured_by": "engine"}]}]}


def test_the_run_paragraph_states_each_known_answer_check_with_its_measured_number(tmp_path: Path) -> None:
    """Old code: the paragraph said nothing of the checks, and the writer (told only of failed ones) called checks that ran
    and passed "planned" and printed the plan's values. FI's own record now states each one."""
    q = _quest(tmp_path, None, settings=2, per=3)
    (q / "needs").mkdir()
    (q / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(ORACLE), encoding="utf-8")
    text = pf.run_facts_text(q)
    assert "the code was checked against 3 known answers given in the study's plan: 2 met (1 of them on part of their planned " \
           "trials), 1 not met." in text
    assert "Noise floor: 0.031 against 0.02 ± 0.005, not met; the table of the checks gives the number of each." in text
    # the met ones are counted here and have their numbers in the table; no formula of the plan stands in either
    table = pf.checks_table(q)
    assert "| filter gain at rest | 0.5 | 0.5 | 0.001 | met |" in table
    assert "settling time stays under its limit" in table and "met on 12 of 40 trials" in table
    assert "filter gain at rest" not in text and "settle_s" not in text + table
    assert "gain = 0.5" not in text, "a returned value the measure does not name is not listed"


def test_a_check_the_run_went_on_without_deciding_is_said_not_confirmed(tmp_path: Path) -> None:
    """A check its trials could not decide at its tolerance, which the run went on without, was called "not judged":
    the paragraph did not say the result is not confirmed against it."""
    q = _quest(tmp_path, None, settings=2, per=3)
    (q / "needs").mkdir()
    attempt = {**ORACLE["attempts"][0], "judged": ORACLE["attempts"][0]["judged"][:1] + [
        {"name": "noise floor", "value": 0.021, "expected": 0.02, "limit": 0.005, "passed_by_engine": None,
         "undecided": True, "measured_by": "engine"}]}
    (q / "needs" / "ORACLE_CHECK.json").write_text(
        json.dumps({**ORACLE, "status": "went_on_failing", "attempts": [attempt]}), encoding="utf-8")
    text = pf.run_facts_text(q)
    assert "2 known answers given in the study's plan: 1 met, 1 not decided." in text
    assert ("Noise floor: 0.021 against 0.02 ± 0.005, not decided at its tolerance, so the result is not confirmed "
            "against it") in text
    assert "not judged" not in text


def test_a_check_that_gave_no_number_is_said_so_not_as_none(tmp_path: Path) -> None:
    q = _quest(tmp_path, None, settings=2, per=3)
    (q / "needs").mkdir()
    attempt = {**ORACLE["attempts"][0], "judged": ORACLE["attempts"][0]["judged"][:1] + [
        {"name": "noise floor", "value": None, "expected": 0.02, "limit": 0.005, "passed_by_engine": None}]}
    (q / "needs" / "ORACLE_CHECK.json").write_text(
        json.dumps({**ORACLE, "status": "went_on_failing", "attempts": [attempt]}), encoding="utf-8")
    text = pf.run_facts_text(q)
    assert "None" not in text and "Noise floor: not judged (it gave no number; 0.02 ± 0.005 expected)" in text, text


def test_no_judged_checks_adds_nothing(tmp_path: Path) -> None:
    q = _quest(tmp_path, None, settings=2, per=3)
    assert pf.checks_sentences(q) == []
    (q / "needs").mkdir()
    (q / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({**ORACLE, "status": "failed"}), encoding="utf-8")
    assert pf.checks_sentences(q) == [], "a record that did not let the run go on is not the run's"
    assert "known answer" not in pf.run_facts_text(q)


# ---- FI's check of the study's results at finer numerical settings -------------------------------------------------------

#: The made-up sensor study's plan with one numerical setting (the filter's time step), as FI froze it.
FINER = {"grid": {"gain": [1.0, 2.0]}, "numerical_settings": {"dt_s": {"search": 0.01, "check": [0.005, 0.0025]}}}
NOT_RUN = {"status": "not_judged", "settings": {}, "why": ("the simulation uses random numbers: the levels would differ "
                                                          "by noise as well, and FI does not tell the two apart here")}
#: What FI says of that check in its Run paragraph (core/refinement_check.py::run_sentence).
SAID = ("The check of the study's results at finer numerical settings did not run, because the simulation uses random "
        "numbers, so its results at finer values would differ by noise as well.")


def _checked(root: Path, record: dict | None = NOT_RUN, protocol: dict | None = None) -> Path:
    """FI's frozen plan, the study's code, and FI's record of its check at finer settings for that code and plan."""
    from core import frozen_protocol
    from core import refinement_check

    protocol = FINER if protocol is None else protocol
    frozen_protocol.freeze(root, protocol, approved_by="test", source="test")
    (root / "code").mkdir(exist_ok=True)
    (root / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    if record is not None:
        refinement_check.write(root, {"code_sha256": refinement_check._hidden.code_sha(root),
                                      "key": refinement_check.key(protocol), **record})
    return root


def test_the_run_paragraph_states_the_study_s_check_once_after_the_known_answers(tmp_path: Path) -> None:
    """Before: the writer was asked for this sentence and wrote it without saying which check it meant."""
    q = _checked(_quest(tmp_path, AT_ONCE))
    (q / "needs" / "ORACLE_CHECK.json").write_text(json.dumps(ORACLE), encoding="utf-8")
    text = pf.run_facts_text(q)
    assert text.count(SAID) == 1, text
    assert text.index("known answers given in the study's plan") < text.index(SAID) < text.index("the run took 611.1 s"), text


def test_without_numerical_settings_or_a_record_the_paragraph_is_as_before(tmp_path: Path) -> None:
    before = ("**Run.** The 680 settings ran 16 at a time; the run took 611.1 s (about 10.2 minutes). The trials' own "
              "computation adds up to 31.3 s.")
    plain = _checked(_quest(tmp_path / "a", AT_ONCE), protocol={"grid": {"gain": [1.0, 2.0]}})
    assert pf.run_facts_text(plain) == before, "no numerical settings: a stray record says nothing"
    unrecorded = _checked(_quest(tmp_path / "b", AT_ONCE), record=None)
    assert pf.run_facts_text(unrecorded) == before, "no record: nothing (the quality report keeps the gap)"


def test_a_quest_with_only_this_check_gets_a_run_paragraph(tmp_path: Path) -> None:
    q = _checked(_quest(tmp_path, None))
    assert pf.run_facts_text(q) == f"**Run.** {SAID}"


def test_the_claim_check_never_reads_fis_sentence_as_the_writer_s(tmp_path: Path) -> None:
    q = _checked(_quest(tmp_path, AT_ONCE))
    filled = pf.render(_at(PAPER, q), q, topic=TOPIC).text
    assert SAID in filled
    assert SAID not in pf.without_blocks(filled), "FI's block is left out of the text its checks judge"


def test_a_record_fi_cannot_read_never_stops_the_paragraph(tmp_path: Path, monkeypatch) -> None:
    from core import refinement_check

    q = _checked(_quest(tmp_path, AT_ONCE))

    def broken(*_a, **_k):
        raise ValueError("a record FI cannot read")
    monkeypatch.setattr(refinement_check, "run_sentence", broken)
    assert pf.run_facts_text(q).startswith("**Run.** The 680 settings ran 16 at a time")


def test_a_record_not_in_fis_shape_leaves_the_paragraph_as_without_one(tmp_path: Path) -> None:
    """A real record FI cannot read (its settings not a mapping, or a setting not one): no sentence, nothing raised."""
    before = ("**Run.** The 680 settings ran 16 at a time; the run took 611.1 s (about 10.2 minutes). The trials' own "
              "computation adds up to 31.3 s.")
    for i, shape in enumerate(([1, 2], {"dt_s": "not a record"})):
        q = _checked(_quest(tmp_path / str(i), AT_ONCE), record={"status": "gaps", "settings": shape})
        assert pf.run_facts_text(q) == before, shape


def test_what_the_settings_names_stand_for_goes_above_the_run_paragraph(tmp_path: Path, monkeypatch) -> None:
    root = _quest(tmp_path, AT_ONCE)
    plan = {"grid": {"filter": ["F1", "F2"]}, "value_meanings": {"filter": {"F1": "a mean of 5 readings", "F2": "a median of 5 readings"}}}
    monkeypatch.setattr(pf, "plan_protocol", lambda *_a, **_k: plan)
    assert "value_names" not in pf.place_blocks(PAPER, root), "the paper uses none of the names"
    paper = PAPER.replace("It agrees.", "F1 agrees.")
    placed = pf.place_blocks(paper, root)
    out = pf.render(placed, root).text
    said = "**Names of the settings.** filter: F1 = a mean of 5 readings; F2 = a median of 5 readings."
    assert out.count(said) == 1
    assert out.index("We ran it.") < out.index(said) < out.index("**Run.**") < out.index("## Results")
    again = pf.render(pf.place_blocks(out, root), root).text
    assert again == out, "put in again, nothing moves and nothing doubles"
    gone = pf.render(pf.place_blocks(out.replace("F1 agrees.", "It agrees."), root), root).text
    assert "Names of the settings" not in gone, "FI's own paragraph is not a use of the names"
    (root / ".fi" / "asked_results.md").write_text("**Table {n}.** Yield.\n\n| filter | yield |\n|---|---:|\n| F2 | 3 |\n", encoding="utf-8")
    assert pf.render(pf.place_blocks(PAPER, root), root).text.count(said) == 1, "a table FI puts in the paper uses them"


def test_the_names_of_the_settings_cite_the_papers_number_of_a_source_the_plan_numbered_otherwise(tmp_path: Path, monkeypatch) -> None:
    """The plan listed its sources before the paper's list existed: its [12] is the paper's [4]. The paragraph FI writes
    from the plan's words must send a reader to the work the paper numbers 4, never to the paper's own 12th."""
    from core import run_facts

    root = _quest(tmp_path, AT_ONCE)
    plan = {"grid": {"part": ["P1", "P2"]}, "value_meanings": {"part": {"P1": "the study itself",
            "P2": "comparison with [12] and [7], on x[12] and in [0, 1]"}}}
    monkeypatch.setattr(pf, "plan_protocol", lambda *_a, **_k: plan)
    run_facts.record_plan_sources(root, {"12": "4", "7": ""})
    paper = PAPER.replace("It agrees.", "P1 agrees.")
    out = pf.render(pf.place_blocks(paper, root), root).text
    assert "P2 = comparison with [4] and, on x[12] and in [0, 1]." in out
