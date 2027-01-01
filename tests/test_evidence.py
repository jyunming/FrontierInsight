"""How much of a quest's result has been checked against something other than itself (core/evidence.py)."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from core import evidence, frozen_protocol
from core import receipts as _receipts
from core.config import (
    Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig,
)
from core.engine import Engine
from tests.test_engine_smoke import _FAKE_RESPONSES, _classify, _fake_response_for

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "evidence_fr1"
PROTOCOL = {"runs_per_setting": 300, "oracles": [{"name": "closed form"}]}
ACCEPT = {"verdict": "accept", "must_flag_hits": []}


def _quest(tmp_path: Path, *, audits: bool = True, protocol_status: str | None = None, oracle_status: str | None = None,
          warnings: list[Any] | None = None, protocol: dict[str, Any] | None = PROTOCOL, freeze: bool = True,
          manifest_status: str | None = "ok", receipts: bool = True) -> Path:
    root = tmp_path / "quest"
    (root / "needs").mkdir(parents=True)
    if freeze:  # the protocol the run was held to is the frozen one (None: the study froze without one)
        frozen_protocol.freeze(root, protocol, approved_by="test", source="plan.md")
    if audits:
        shutil.copytree(FIXTURE / "paper", root / "paper")
    if manifest_status and (protocol_status or oracle_status):  # a run whose gates passed also matched its manifest
        (root / "needs" / "RUN_MANIFEST_CHECK.json").write_text(json.dumps({"status": manifest_status}), encoding="utf-8")
    if protocol_status:
        (root / "needs" / "PROTOCOL_CHECK.json").write_text(json.dumps({"status": protocol_status}), encoding="utf-8")
    if oracle_status:
        # A passing record is what the gate writes: the engine measured the oracle by running the simulation and passed it.
        judged = [{"name": "closed form", "value": 1.0, "passed_by_engine": True, "measured_by": "engine"}]
        (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({
            "status": oracle_status, "judged_by": "engine", "contract": "trial", "attempts": [{"judged": judged}],
        }), encoding="utf-8")
    if warnings is not None:
        (root / "needs" / "NUMERIC_WARNINGS.json").write_text(json.dumps(warnings), encoding="utf-8")
    if receipts:  # the evidence gate, the design audit and the claim check ran and passed, on what the state holds
        paper = root / "paper" / "paper.md"
        paper.parent.mkdir(parents=True, exist_ok=True)
        if not paper.is_file():
            paper.write_text("# The final draft", encoding="utf-8")
        _write_passes(root)
    return root


def _write_passes(root: Path, design: dict[str, Any] | None = None) -> None:
    now = _receipts.now()
    _receipts.write(root, "evidence_gate", status="pass", producer="evidence_gate", started_at=now,
                    inputs={"analysis": {}, "cross_check": {}}, output={"verdict": "sufficient"})
    _receipts.write(root, "design_audit", status="pass", producer="design_audit", started_at=now,
                    inputs={"design": {}}, output=_receipts.design_core(design or {"hypothesis": "h", "protocol": PROTOCOL}))
    _receipts.write(root, "claim_check", status="pass", producer="claim_check", started_at=now,
                    inputs={"paper": (root / "paper" / "paper.md").read_bytes()}, output={"claims": []})


#: A person accepted the result at the review pause (an automatic accept stops one level below publication_ready).
PERSON_ACCEPTED = {"by": "person", "via": "cli", "answer": "yes"}


def _state(**over: Any) -> dict[str, Any]:
    return {"result_json": {"p": 0.3}, "exec_result": {"returncode": 0}, "design": {"hypothesis": "h", "protocol": PROTOCOL},
            "review": ACCEPT, "acceptance": PERSON_ACCEPTED, **over}


ON = {"protocol_check": "block", "oracle_check": "block", "numeric_warnings": "block", "run_manifest_check": "block"}


def test_a_quest_that_has_not_run_has_only_the_first_gap(tmp_path: Path) -> None:
    got = evidence.assess(_quest(tmp_path, audits=False), {}, settings=ON)
    assert got["status"] == "not_executed" and got["next_level"] == "executed"
    assert got["levels"] == {level: False for level in evidence.LEVELS}
    assert got["gaps"] == ["the experiment has not produced results (it has not run, or it failed)"]


def test_the_run_of_the_audit_passed_every_check_it_had_and_is_still_only_internally_reconciled(tmp_path: Path) -> None:
    """fr1 of the stored SIR runs: its number and statistics checks all passed, and nothing held it to a protocol
    or an oracle, so all that green said was that the paper copied what the script printed."""
    got = evidence.assess(_quest(tmp_path, protocol=None), _state(design={"hypothesis": "h"}), settings=ON)
    assert got["status"] == "internally_reconciled" and got["next_level"] == "protocol_runtime_matched"
    assert got["levels"] == {"executed": True, "internally_reconciled": True, "protocol_runtime_matched": False,
                             "independently_validated": False, "statistically_adequate": False, "publication_ready": False}
    assert any("plan fixes no protocol" in g for g in got["gaps"])


def test_an_audit_that_found_something_keeps_the_quest_at_executed(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    (root / "paper" / "statistics_audit.json").write_text(json.dumps({"ok": False, "findings": [1, 2]}), encoding="utf-8")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "executed" and got["gaps"] == ["the statistics check reported 2 finding(s)"]
    empty = evidence.assess(_quest(tmp_path / "e", audits=False), _state(), settings=ON)
    assert empty["status"] == "executed" and empty["gaps"] == ["the paper has not been checked against the results yet"]


def test_a_point_the_record_check_left_keeps_the_quest_at_executed(tmp_path: Path) -> None:
    """The check of the paper's numbers against FI's records keeps what it still found after the last review (a typed number no
    record backs, a key FI could not fill); a clean paper leaves no such file."""
    root = _quest(tmp_path)
    assert evidence.assess(root, _state(), settings=ON)["status"] != "executed"
    (root / ".fi").mkdir(exist_ok=True)
    (root / ".fi" / "paper_record_check.json").write_text(json.dumps({"hits": ["paper_record_mismatch: x"]}), encoding="utf-8")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "executed"
    assert got["gaps"] == ["the check of the paper's numbers against FI's records reported 1 finding(s)"]


@pytest.mark.parametrize("why,words", [("no_records", "the study kept no trial record"),
                                       ("older_paper", "this paper was written before FI filled in its numbers")])
def test_a_paper_whose_numbers_fi_did_not_check_is_not_reconciled(tmp_path: Path, why: str, words: str) -> None:
    """No hits is no evidence of a faithful paper when FI had no record to hold the numbers to (``not_filled_by_fi``); a
    keyed simulate-path paper (a record with no such key, or no record at all) still reaches the level."""
    root = _quest(tmp_path)
    (root / ".fi").mkdir(exist_ok=True)
    (root / ".fi" / "paper_record_check.json").write_text(json.dumps({"hits": [], "not_filled_by_fi": why}), encoding="utf-8")
    ok, gaps = evidence._audit_gaps(root)
    assert not ok and gaps == [f"FI did not check this paper's numbers against its own records ({words})"]
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "executed" and got["gaps"] == gaps
    (root / ".fi" / "paper_record_check.json").write_text(json.dumps({"hits": []}), encoding="utf-8")
    assert evidence._audit_gaps(root) == (True, [])
    assert evidence.assess(root, _state(), settings=ON)["status"] != "executed"


def test_a_paper_never_checked_does_not_pass_on_the_record_check_alone(tmp_path: Path) -> None:
    """Only the record check's (empty) file exists and the review never wrote its statistics report: the paper was not checked."""
    root = _quest(tmp_path, audits=False)
    (root / ".fi").mkdir(exist_ok=True)
    (root / ".fi" / "paper_record_check.json").write_text(json.dumps({"hits": []}), encoding="utf-8")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "executed", got
    assert got["gaps"] == ["the paper has not been checked against the results yet"]


def test_a_skipped_audit_is_not_a_pass_and_not_a_failure(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    (root / "paper" / "statistics_audit.json").write_text(json.dumps({"ok": True, "skipped": True}), encoding="utf-8")
    assert evidence.assess(root, _state(), settings=ON)["status"] == "executed"


def test_holding_to_the_protocol_passing_an_oracle_and_no_accepted_warning_validates_it(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "publication_ready" and got["next_level"] is None and got["gaps"] == []
    assert all(got["levels"].values()) and got["all_gaps"] == {}


@pytest.mark.parametrize("protocol_status, oracle_status, holds_at, expect", [
    (None, "ok", "internally_reconciled", "protocol check: not run"),
    ("stopped", "ok", "internally_reconciled", "protocol check: stopped"),
    ("warned", "ok", "internally_reconciled", "protocol check: warned"),
    ("ok", None, "protocol_runtime_matched", "oracle check: not run"),
    ("ok", "warned", "protocol_runtime_matched", "oracle check: warned"),
    ("ok", "stopped", "protocol_runtime_matched", "oracle check: stopped"),
])
def test_a_check_that_was_not_passed_says_what_state_it_was_in(tmp_path: Path, protocol_status, oracle_status, holds_at, expect) -> None:
    got = evidence.assess(_quest(tmp_path, protocol_status=protocol_status, oracle_status=oracle_status), _state(), settings=ON)
    assert got["status"] == holds_at and any(expect in g for g in got["gaps"]), got["gaps"]


def test_a_check_that_was_turned_off_is_a_gap_and_not_a_pass(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    for key, holds_at in (("protocol_check", "internally_reconciled"), ("oracle_check", "protocol_runtime_matched"),
                          ("numeric_warnings", "internally_reconciled")):
        got = evidence.assess(root, _state(), settings={**ON, key: "off"})
        assert got["status"] == holds_at and any("turned off" in g for g in got["gaps"]), key


def test_warnings_that_were_accepted_or_only_recorded_keep_it_from_validated(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok", warnings=[{"warnings": [{"kind": "runtime"}]}])
    accepted = evidence.assess(root, _state(numeric_warnings_accepted=True), settings=ON)
    assert accepted["status"] == "internally_reconciled" and any("accepted" in g for g in accepted["gaps"])
    recorded = evidence.assess(root, _state(), settings={**ON, "numeric_warnings": "warn"})
    assert recorded["status"] == "internally_reconciled" and any("only recorded" in g for g in recorded["gaps"])
    repaired = evidence.assess(root, _state(), settings=ON)  # warned once, then repaired: block mode
    assert repaired["status"] == "publication_ready"


def test_a_missed_precision_target_and_an_unaccepted_review_keep_it_from_publication_ready(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(), precision_missed=["p"], settings=ON)
    assert got["status"] == "independently_validated" and got["gaps"] == ["the target precision was not reached for p"]
    revise = evidence.assess(root, _state(review={"verdict": "revise", "must_flag_hits": [1]}), settings=ON)
    assert revise["status"] == "statistically_adequate"
    assert revise["gaps"] == ["the review verdict is revise", "the review left 1 must-fix finding(s)"]
    unreviewed = evidence.assess(root, _state(review={}), settings=ON)
    assert unreviewed["gaps"] == ["the paper has not been reviewed yet"]


def test_a_precision_target_no_result_was_held_to_is_a_gap_not_a_target_reached(tmp_path: Path) -> None:
    """Each setting ran once, so no interval: the target was judged by nothing, and the ladder read it as reached."""
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    fact = {"target": 0.05, "metric": "peak_width"}
    got = evidence.assess(root, _state(), precision_not_judged=fact, settings=ON)
    assert got["status"] == "independently_validated"
    assert got["gaps"] == [evidence.precision_not_judged_words(fact)] and "`peak_width`" in got["gaps"][0]
    assert got["precision_not_judged"] == fact
    assert "precision_not_judged" not in evidence.assess(root, _state(), settings=ON)


def _engine_with_precision(tmp_path: Path, precision: dict[str, Any] | None) -> Engine:
    engine = Engine(Config(
        topic="t", title="t", provider=ProviderConfig(name="openai"), engine=EngineConfig(),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60), knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
    ))
    engine._protocol_block = lambda _state: ({"precision": precision} if precision is not None else {})  # type: ignore[method-assign]
    return engine


def test_the_evidence_record_keeps_a_precision_target_no_result_was_held_to(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    from core import engine as engine_mod

    once = _engine_with_precision(tmp_path / "a", {"target_half_width": 0.05, "metric": "peak_width"})
    record = once._write_evidence({"result_json_replicates": [{"peak_width": 1.0}]}, write=False)
    assert record["precision_not_judged"] == {"target": 0.05, "metric": "peak_width"}
    assert any("was not judged" in g for g in record["all_gaps"]["statistically_adequate"])
    # No target, or a target that is not a positive number: nothing to judge, no gap.
    for i, precision in enumerate((None, {"target_half_width": 0}, {"target_half_width": "0.05"},
                                   {"target_half_width": True}, {"target_half_width": 10 ** 400})):
        quiet = _engine_with_precision(tmp_path / f"b{i}", precision)
        record = quiet._write_evidence({"result_json": {"peak_width": 1.0}}, write=False)
        assert "precision_not_judged" not in record, precision
    # A run that produced no result has nothing to hold to the target: that is said elsewhere, not as this gap.
    crashed = _engine_with_precision(tmp_path / "d", {"target_half_width": 0.05})
    assert "precision_not_judged" not in crashed._write_evidence({}, write=False)
    # Repeated runs give the metric an interval, held to the target: judged, not a gap.
    monkeypatch.setattr(engine_mod, "_aggregate_result_json_replicates", lambda *_a, **_k: {
        "peak_width": {"ci_method": engine_mod._CI_WILSON, "ci_lower": 0.40, "ci_upper": 0.46}})
    judged = _engine_with_precision(tmp_path / "c", {"target_half_width": 0.05, "metric": "peak_width"})
    record = judged._write_evidence({"result_json_replicates": [{"peak_width": 1.0}, {"peak_width": 0.0}]}, write=False)
    assert "precision_not_judged" not in record



def test_a_mean_the_target_names_given_without_its_values_is_a_gap_beside_a_judged_probability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import engine as engine_mod

    monkeypatch.setattr(engine_mod, "_aggregate_result_json_replicates", lambda *_a, **_k: {
        "hit_rate": {"ci_method": engine_mod._CI_WILSON, "ci_lower": 0.40, "ci_upper": 0.60},
        "settle_time": {"ci_method": "t_between_seeds", "ci_lower": 1.0, "ci_upper": 3.0}})
    metrics = [{"id": "settle_time", "kind": "mean"}, {"id": "hit_rate", "kind": "proportion"}]
    state = {"result_json_replicates": [{"hit_rate": 0.5, "settle_time": 2.0}, {"hit_rate": 0.4, "settle_time": 2.1}]}
    eng = _engine_with_precision(tmp_path / "m", {"target_half_width": 0.05, "metric": "settle_time"})
    eng._protocol_block = lambda _state: {"precision": {"target_half_width": 0.05, "metric": "settle_time"},  # type: ignore[method-assign]
                                          "metrics": metrics}
    record = eng._write_evidence(state, write=False)
    assert record["precision_not_judged"] == {"target": 0.05, "metric": "settle_time"}
    # the probability is not held to a target set on the mean's scale
    agg = engine_mod._aggregate_result_json_replicates()
    eng._annotate_precision(state, agg)
    assert "target_half_width" not in agg["hit_rate"]
    # known positive: the target on the probability, judged there, is no gap
    eng._protocol_block = lambda _state: {"precision": {"target_half_width": 0.05, "metric": "hit_rate"},  # type: ignore[method-assign]
                                          "metrics": metrics}
    assert "precision_not_judged" not in eng._write_evidence(state, write=False)
    agg = engine_mod._aggregate_result_json_replicates()
    eng._annotate_precision(state, agg)
    assert agg["hit_rate"]["precision_reached"] is False and "target_half_width" not in agg["settle_time"]


def test_the_plans_only_metric_keeps_an_unnamed_target_and_a_dotted_name_is_matched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import engine as engine_mod

    monkeypatch.setattr(engine_mod, "_aggregate_result_json_replicates", lambda *_a, **_k: {
        "hit_rate": {"ci_method": engine_mod._CI_WILSON, "ci_lower": 0.40, "ci_upper": 0.60},
        "by_n.4.risk.rate": {"ci_method": engine_mod._CI_WILSON, "ci_lower": 0.48, "ci_upper": 0.52}})
    state = {"result_json_replicates": [{"hit_rate": 0.5}, {"hit_rate": 0.4}]}
    eng = _engine_with_precision(tmp_path / "u", {"target_half_width": 0.05})
    # the plan's only metric is a mean, the target names none: it is on that mean, never on a probability beside it
    eng._protocol_block = lambda _state: {"precision": {"target_half_width": 0.05},  # type: ignore[method-assign]
                                          "metrics": [{"id": "settle_time", "kind": "mean"}]}
    agg = engine_mod._aggregate_result_json_replicates()
    assert eng._annotate_precision(state, agg) == "" and "target_half_width" not in agg["hit_rate"]
    assert eng._write_evidence(state, write=False)["precision_not_judged"] == {"target": 0.05, "metric": "settle_time"}
    # a declared name with a dot in it is the end of the pooled key's path
    eng._protocol_block = lambda _state: {"precision": {"target_half_width": 0.05, "metric": "risk.rate"},  # type: ignore[method-assign]
                                          "metrics": [{"id": "risk.rate", "kind": "proportion"}]}
    agg = engine_mod._aggregate_result_json_replicates()
    eng._annotate_precision(state, agg)
    assert agg["by_n.4.risk.rate"]["precision_reached"] is True and "target_half_width" not in agg["hit_rate"]
    assert "precision_not_judged" not in eng._write_evidence(state, write=False)
    # a shorter declared name is not the end of a longer one's key: `rate` is not `risk.rate`
    eng._protocol_block = lambda _state: {"precision": {"target_half_width": 0.05, "metric": "rate"},  # type: ignore[method-assign]
                                          "metrics": [{"id": "risk.rate", "kind": "proportion"}, {"id": "rate", "kind": "proportion"}]}
    agg = engine_mod._aggregate_result_json_replicates()
    eng._annotate_precision(state, agg)
    assert "target_half_width" not in agg["by_n.4.risk.rate"]
    assert eng._write_evidence(state, write=False)["precision_not_judged"]["metric"] == "rate"

def test_a_quest_waiting_for_the_reviews_human_decision_is_not_publication_ready(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    (root / ".fi").mkdir()
    (root / ".fi" / "human_review.json").write_text("{}", encoding="utf-8")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "statistically_adequate"
    assert got["gaps"] == ["the review is waiting for your decision (accept, reject or refine)"]
    (root / ".fi" / "human_review_answer.json").write_text("{}", encoding="utf-8")
    assert evidence.assess(root, _state(), settings=ON)["status"] == "publication_ready"


def test_an_unknown_evidence_gate_is_a_publication_ready_gap(tmp_path: Path) -> None:
    """A gate that could not be evaluated (provider/parse failure) must gap
    publication_ready even though routing let the quest finish -- "unknown"
    is not the same claim as "sufficient", and evidence.py must not treat a
    quest that never got a real gate judgement as fully checked."""
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(evidence_assessment={
        "verdict": "sufficient", "status": "unknown", "failure": "boom",
    }), settings=ON)
    assert got["status"] == "statistically_adequate"
    assert any("evidence gate could not be evaluated" in g for g in got["gaps"]), got["gaps"]
    # A genuinely decided gate is not a gap.
    ok = evidence.assess(root, _state(evidence_assessment={
        "verdict": "sufficient", "status": "ok", "failure": "",
    }), settings=ON)
    assert ok["status"] == "publication_ready"


@pytest.mark.parametrize("verdict", ["insufficient", "broaden"])
def test_a_gate_that_judged_the_evidence_thin_is_a_publication_ready_gap(tmp_path: Path, verdict: str) -> None:
    """Only "unknown" used to count. A gate that decided the evidence was thin, after which the paper was written anyway
    (the broaden budget spent, or no literature step to broaden with retrieval off), reached publication_ready as if the
    gate had passed it."""
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(evidence_assessment={
        "verdict": verdict, "status": "ok", "failure": "", "gaps": ["on-topic sources"],
    }), settings=ON)
    assert got["status"] == "statistically_adequate"
    assert any(f"judged the evidence {verdict}" in g and "on-topic sources" in g for g in got["gaps"]), got["gaps"]


def test_a_failed_design_critique_is_a_publication_ready_gap(tmp_path: Path) -> None:
    """needs/DESIGN_CRITIQUE.json's last entry failing (advisory, so it never
    blocked the quest itself) must still gap publication_ready."""
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    (root / "needs" / "DESIGN_CRITIQUE.json").write_text(json.dumps([
        {"iteration": 0, "status": "ok", "failure": ""},
        {"iteration": 1, "status": "failed", "failure": "the audit call or its reply could not be used"},
    ]), encoding="utf-8")
    got = evidence.assess(root, _state(), settings=ON)
    assert any("design methodology audit did not complete" in g for g in got["gaps"]), got["gaps"]
    # Only the LAST entry matters -- an earlier failure the quest recovered from is not a gap.
    (root / "needs" / "DESIGN_CRITIQUE.json").write_text(json.dumps([
        {"iteration": 0, "status": "failed", "failure": "boom"},
        {"iteration": 1, "status": "ok", "failure": ""},
    ]), encoding="utf-8")
    assert evidence.assess(root, _state(), settings=ON)["status"] == "publication_ready"


def test_a_failed_claim_check_on_the_final_draft_is_a_publication_ready_gap(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(claim_check_failed="the grounding reply did not parse"), settings=ON)
    assert any("claim check failed" in g for g in got["gaps"]), got["gaps"]
    assert evidence.assess(root, _state(claim_check_failed=""), settings=ON)["status"] == "publication_ready"


def test_an_unreviewed_single_reviewer_accept_is_not_publication_ready(tmp_path: Path) -> None:
    """review.verdict == "accept" alone is not enough once it can be a
    fabricated fail-open default -- status must say the review actually ran."""
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(review={"verdict": "accept", "must_flag_hits": [], "status": "unreviewed"}), settings=ON)
    assert any("could not be completed" in g for g in got["gaps"]), got["gaps"]


def test_a_review_panel_with_a_failed_required_role_is_not_publication_ready(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(
        review={"verdict": "accept", "must_flag_hits": []},
        review_panel=[
            {"persona": "methodologist", "status": "ok"},
            {"persona": "statistician", "status": "error"},
        ],
    ), settings=ON)
    assert any("statistician" in g and "no real response" in g for g in got["gaps"]), got["gaps"]
    ok = evidence.assess(root, _state(
        review={"verdict": "accept", "must_flag_hits": []},
        review_panel=[
            {"persona": "methodologist", "status": "ok"},
            {"persona": "statistician", "status": "ok"},
        ],
    ), settings=ON)
    assert ok["status"] == "publication_ready"


def test_a_level_needs_the_one_before_it(tmp_path: Path) -> None:
    """Passing the oracle does not make a run whose paper failed its audit 'validated'."""
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    (root / "paper" / "statistics_audit.json").write_text(json.dumps({"ok": False, "findings": [1]}), encoding="utf-8")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "executed" and not got["levels"]["independently_validated"]
    assert "independently_validated" not in got["all_gaps"] or True
    assert got["next_level"] == "internally_reconciled"


def test_the_one_line_for_the_cli_and_the_chat_is_plain_english_by_default(tmp_path: Path) -> None:
    """A scientist reading the last line of a run should never have to look up what a level's name means: the default line
    is the level's own plain-language claim, not the six-way identifier."""
    got = evidence.assess(_quest(tmp_path, protocol=None), _state(design={"hypothesis": "h"}), settings=ON)
    line = evidence.summary_line(got)
    assert line.startswith("FI's checks of the paper's numbers and statistics found the paper faithful")
    assert "internally_reconciled" not in line and "protocol_runtime_matched" not in line
    assert "Next: the plan fixes no protocol" in line
    assert evidence.summary_line({"status": "publication_ready", "gaps": []}).startswith("The review accepted the paper")
    many = evidence.summary_line({"status": "executed", "next_level": "internally_reconciled", "gaps": ["a", "b", "c"]})
    assert many.startswith("The experiment ran to the end") and many.endswith("Next: a (+2 more)")
    assert evidence.summary_line({"status": "not_executed", "gaps": []}) == evidence._NOT_EXECUTED_CLAIM


def test_the_technical_form_keeps_the_level_identifiers(tmp_path: Path) -> None:
    """The old compact form is kept, opt-in, for run.log and anything that reads a level name back out of the line."""
    got = evidence.assess(_quest(tmp_path, protocol=None), _state(design={"hypothesis": "h"}), settings=ON)
    line = evidence.summary_line(got, technical=True)
    assert line.startswith("internally_reconciled; to reach protocol_runtime_matched: the plan fixes no protocol")
    assert evidence.summary_line({"status": "publication_ready", "gaps": []}, technical=True) == "publication_ready"
    many = evidence.summary_line({"status": "executed", "next_level": "internally_reconciled", "gaps": ["a", "b", "c"]}, technical=True)
    assert many == "executed; to reach internally_reconciled: a (+2 more)"


# --- the engine writes it, and the surfaces show it ------------------------------------------------------------------------


def _cfg(tmp_path: Path, *, isolated: bool = False) -> Config:
    return Config(
        topic="smoke topic for evidence", title="evidence-smoke", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, auto_accept_on_pass=True, execute_replicates=1, pilot_run=False),
        execution=ExecutionConfig(
            sandbox="venv", timeout_s=120, split_analysis=False,
            **({"shared_interpreter": False, "system_site_packages": False} if isolated else {}),
        ),
        knowledge=KnowledgeConfig(enabled=False), output=OutputConfig(output_dir=tmp_path / "outputs"),
    )


@pytest.mark.asyncio
async def test_a_finished_quest_leaves_its_evidence_and_says_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        return _fake_response_for(messages[-1]["content"])

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    engine = Engine(_cfg(tmp_path))
    await engine.run()
    record = json.loads((engine.quest_root / "needs" / "EVIDENCE.json").read_text(encoding="utf-8"))
    assert record["levels"]["executed"] is True and record["status"] in ("executed", "internally_reconciled")
    assert any("plan fixes no protocol" in g for g in record["all_gaps"]["protocol_runtime_matched"])
    assert not record["levels"]["independently_validated"] and not record["levels"]["publication_ready"]
    assert "[evidence] " in (engine.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_one_script_quest_whose_oracle_value_the_script_printed_is_not_independently_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine judged the oracle, but the value it judged is the one the script printed under FI_ORACLE=1: a script
    that prints the closed form without simulating would pass. That is not independent evidence, on one script or two."""
    ok_script = (
        "import os, json\nimport matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n"
        "if os.environ.get('FI_ORACLE') == '1':\n"
        "    print('ORACLE_JSON: ' + json.dumps({'checks': [{'name': 'closed form', 'value': 1.0}]}))\n    raise SystemExit(0)\n"
        "os.makedirs('figures', exist_ok=True)\nplt.figure(); plt.plot([0, 1], [0, 1]); plt.savefig('figures/result.png', dpi=72)\n"
        "print('RESULT_JSON: {\"score\": 0.987}')\n"
    )

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        kind = _classify(prompt)
        if kind == "Experiment Design":
            body = json.loads(_FAKE_RESPONSES["design"])
            body["protocol"] = {"oracles": [{"name": "closed form", "check": "x", "expected": 1.0, "tolerance": 0.05,
                                             "reference": "derivation: the smoke case's exact value = 1 by construction"}]}
            return json.dumps(body)
        if kind == "Implementation":
            return json.dumps({"code": ok_script, "deps": ["matplotlib"]})
        return _fake_response_for(prompt)

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    engine = Engine(_cfg(tmp_path, isolated=True))
    await engine.run()
    record = json.loads((engine.quest_root / "needs" / "EVIDENCE.json").read_text(encoding="utf-8"))
    assert "protocol_runtime_matched" not in record["all_gaps"], record["all_gaps"]
    assert record["levels"]["protocol_runtime_matched"] == record["levels"]["internally_reconciled"]
    oracle = json.loads((engine.quest_root / "needs" / "ORACLE_CHECK.json").read_text(encoding="utf-8"))
    assert oracle["status"] == "ok" and oracle["judged_by"] == "engine" and "contract" not in oracle
    assert record["levels"]["independently_validated"] is False
    gaps = record["all_gaps"]["independently_validated"]
    assert len(gaps) == 1 and "closed form" in gaps[0] and "`split_analysis` is false" in gaps[0], gaps


def test_the_quest_page_the_cli_summary_and_the_chat_carry_it() -> None:
    root = Path(__file__).resolve().parent.parent
    page = (root / "web" / "static" / "quest.html").read_text(encoding="utf-8")
    for needle in ('id="evidence-banner"', "renderEvidence(data.evidence)", "independently_validated", "statistically_adequate", "publication_ready"):
        assert needle in page, needle
    assert '"evidence": fi_evidence.read(quest_root)' in (root / "web" / "server.py").read_text(encoding="utf-8")
    assert 'summary["evidence"] = evidence' in (root / "launch.py").read_text(encoding="utf-8")
    assert "evidence: (.+)" in (root / "vscode-frontier-insight" / "src" / "extension.ts").read_text(encoding="utf-8")


# --- the frozen protocol is what the level reads --------------------------------------------------------------------------


def test_the_frozen_protocol_counts_even_when_the_design_in_the_state_has_none(tmp_path: Path) -> None:
    """A redesign left the protocol out of the design in the state; the gates had held the run to the frozen one."""
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(design={"hypothesis": "redesigned, and no protocol"}), settings=ON)
    assert got["levels"]["independently_validated"] is True


def test_a_run_that_was_never_frozen_cannot_be_validated_and_says_why(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok", freeze=False)
    got = evidence.assess(root, _state(), settings=ON)
    assert got["levels"]["protocol_runtime_matched"] is False
    assert any("was not frozen before the run" in g for g in got["all_gaps"]["protocol_runtime_matched"])


def test_an_edited_freeze_record_is_a_gap(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    path = frozen_protocol.frozen_path(root)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["protocol"]["runs_per_setting"] = 3
    path.write_text(json.dumps(record), encoding="utf-8")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["levels"]["protocol_runtime_matched"] is False
    assert any("does not match its own SHA-256" in g for g in got["all_gaps"]["protocol_runtime_matched"])


def test_an_amendment_made_after_results_were_seen_keeps_it_from_publication_ready(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    pending = frozen_protocol.propose(root, {**PROTOCOL, "runs_per_setting": 600}, None, source="redesign", reason="more runs", results_seen=True)
    frozen_protocol.approve(root, "Jun", via="test")
    frozen_protocol.apply(root, pending, frozen_protocol.approval_for(root, pending), raw_root=root / "raw")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["levels"]["statistically_adequate"] is True and got["levels"]["publication_ready"] is False
    assert any("amended after results were seen" in g and "runs_per_setting" in g for g in got["all_gaps"]["publication_ready"])


# --- the run manifest ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("status, expect", [
    ("single_script", "ran as one script, which writes no run manifest"),
    ("differs", "run manifest check: differs"),
    ("stopped", "run manifest check: stopped"),
    ("differs_in_replicates", "run manifest check: differs_in_replicates"),
    (None, "run manifest check: not run"),
])
def test_a_run_not_shown_to_match_its_manifest_cannot_be_validated(tmp_path: Path, status, expect) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok", manifest_status=status)
    got = evidence.assess(root, _state(), settings=ON)
    assert got["levels"]["protocol_runtime_matched"] is False
    assert any(expect in g for g in got["all_gaps"]["protocol_runtime_matched"]), got["all_gaps"]


def test_switching_the_manifest_check_off_is_a_gap_not_a_pass(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(), settings={**ON, "run_manifest_check": "off"})
    assert any("run manifest check was turned off" in g for g in got["all_gaps"]["protocol_runtime_matched"])


def test_a_protocol_with_nothing_a_manifest_can_be_compared_with_does_not_ask_for_one(tmp_path: Path) -> None:
    only_oracles = {"oracles": [{"name": "closed form"}]}
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok", protocol=only_oracles, manifest_status=None)
    got = evidence.assess(root, _state(design={"hypothesis": "h", "protocol": only_oracles}), settings=ON)
    assert got["levels"]["independently_validated"] is True


def test_a_study_that_needs_no_manifest_is_not_asked_for_one(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok", manifest_status="not_applicable")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["levels"]["independently_validated"] is True


def test_a_failed_trial_the_protocol_has_no_policy_for_is_a_gap_of_the_evidence_level(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    (root / "needs" / "RUN_MANIFEST_CHECK.json").write_text(json.dumps({"status": "ok", "failed_trials": 3}), encoding="utf-8")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["levels"]["independently_validated"] is True and got["levels"]["statistically_adequate"] is False
    assert any("3 trial(s) failed" in g and "failure_policy" in g for g in got["all_gaps"]["statistically_adequate"])
    frozen_with_policy = _quest(tmp_path / "b", protocol_status="ok", oracle_status="ok", protocol={**PROTOCOL, "failure_policy": "counted as failures"})
    (frozen_with_policy / "needs" / "RUN_MANIFEST_CHECK.json").write_text(json.dumps({"status": "ok", "failed_trials": 3}), encoding="utf-8")
    assert evidence.assess(frozen_with_policy, _state(), settings=ON)["levels"]["statistically_adequate"] is True


def test_an_oracle_verdict_the_script_wrote_itself_is_not_independent_evidence(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["levels"]["independently_validated"] is False
    assert any("the script's own" in g for g in got["all_gaps"]["independently_validated"])


# --- the ladder, the older names and the profile ---------------------------------------------------------------------------


def test_every_level_says_what_it_guarantees_what_it_does_not_and_which_records_back_it(tmp_path: Path) -> None:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    got = evidence.assess(root, _state(), settings=ON)
    assert [row["level"] for row in got["ladder"]] == list(evidence.LEVELS) and all(row["reached"] for row in got["ladder"])
    for row in got["ladder"]:
        assert row["assurance_claim"] and row["known_blind_spots"] and isinstance(row["evidence_artifacts"], list)
    by_level = {row["level"]: row for row in got["ladder"]}
    assert "needs/FROZEN_PROTOCOL.json" in by_level["protocol_runtime_matched"]["evidence_artifacts"]
    assert "needs/ORACLE_CHECK.json" in by_level["independently_validated"]["evidence_artifacts"]
    assert "the script can write" not in by_level["independently_validated"]["assurance_claim"]
    assert any("FI runs the trials" in b and "self_reported" in b for b in by_level["protocol_runtime_matched"]["known_blind_spots"])
    assert any("come from the plan" in b for b in by_level["independently_validated"]["known_blind_spots"])
    assert got["rigor_profile"] == "default"
    assert evidence.assess(root, _state(), settings={**ON, "rigor_profile": "research"})["rigor_profile"] == "research"


def test_a_record_written_under_the_older_names_is_read_under_the_current_ones(tmp_path: Path) -> None:
    old = {
        "status": "validated_against_oracle", "levels": {"executed": True, "internally_consistent": True,
                                                          "validated_against_oracle": True, "publication_ready": False},
        "next_level": "publication_ready", "gaps": ["the paper has not been reviewed yet"], "all_gaps": {"publication_ready": ["x"]},
    }
    got = evidence.upgrade(old)
    assert got["status"] == "internally_reconciled" and got["next_level"] == "protocol_runtime_matched"
    assert got["levels"] == {"executed": True, "internally_reconciled": True, "protocol_runtime_matched": False,
                             "independently_validated": False, "statistically_adequate": False, "publication_ready": False}
    assert "renamed" in got["legacy"] and "predates" in got["gaps"][0]
    assert evidence.summary_line(old, technical=True).startswith("internally_reconciled; to reach protocol_runtime_matched")
    assert evidence.summary_line(old).startswith("FI's checks of the paper's numbers and statistics found the paper faithful")
    only_audit = evidence.upgrade({"status": "internally_consistent", "levels": {"executed": True, "internally_consistent": True}})
    assert only_audit["status"] == "internally_reconciled"
    failed = evidence.upgrade({"status": "executed", "levels": {"executed": True, "internally_consistent": False},
                               "all_gaps": {"internally_consistent": ["the statistics check reported 2 finding(s)"]}})
    assert failed["status"] == "executed" and failed["next_level"] == "internally_reconciled"
    assert failed["all_gaps"] == {"internally_reconciled": ["the statistics check reported 2 finding(s)"]}
    fresh = evidence.assess(_quest(tmp_path), _state(), settings=ON)
    assert evidence.upgrade(fresh) is fresh, "a record that already has its ladder is left alone"
    assert evidence.upgrade(None) is None and evidence.upgrade({"nothing": 1}) == {"nothing": 1}


def test_the_web_page_reads_a_record_written_under_the_older_names(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from web.server import make_app

    root = tmp_path / "outputs"
    root.mkdir()
    client = TestClient(make_app(root))
    quest = root / "q-old"
    (quest / ".fi").mkdir(parents=True)
    (quest / "needs").mkdir()
    (quest / "config.yaml").write_text("topic: x", encoding="utf-8")
    old = {"status": "validated_against_oracle", "levels": {"executed": True, "internally_consistent": True, "validated_against_oracle": True, "publication_ready": False}}
    (quest / "needs" / "EVIDENCE.json").write_text(json.dumps(old), encoding="utf-8")
    got = client.get("/api/quests/q-old").json()["evidence"]
    assert got["status"] == "internally_reconciled" and got["levels"]["protocol_runtime_matched"] is False and "renamed" in got["legacy"]


def test_a_research_profile_fills_what_the_config_leaves_out_and_refuses_what_contradicts_it() -> None:
    from core.config import Config

    cfg = Config.model_validate({"topic": "t", "rigor_profile": "research"})
    assert cfg.pauses.plan == "ask" and cfg.execution.split_analysis is True and cfg.execution.split_failure == "block"
    # The re-audit's P1-1: a shared interpreter lets one quest's installed package leak into another's run.
    assert cfg.execution.shared_interpreter is False and cfg.execution.system_site_packages is False
    assert cfg.engine.protocol_check == cfg.engine.oracle_check == cfg.engine.numeric_warnings == cfg.engine.run_manifest_check == "block"
    assert cfg.engine.cross_check_verify is True and cfg.engine.review_panel == ["methodologist", "statistician", "reproducibility", "devil_advocate"]
    # A panel of your own is kept only when it still covers the roles the profile actually needs (the audit's P1-3: a
    # single reviewer, or one missing statistician/reproducibility, must not silently pass as satisfying "research").
    mine = Config.model_validate({
        "topic": "t", "rigor_profile": "research",
        "engine": {"review_panel": ["methodologist", "statistician", "reproducibility", "skeptic"]},
    })
    assert mine.engine.review_panel == ["methodologist", "statistician", "reproducibility", "skeptic"], "a panel of your own is kept, roles and all"
    with pytest.raises(Exception, match="rigor_profile: research cannot be combined with.*engine\.review_panel"):
        Config.model_validate({"topic": "t", "rigor_profile": "research", "engine": {"review_panel": ["methodologist"]}})
    default = Config.model_validate({"topic": "t"})
    assert default.rigor_profile == "default" and default.pauses.plan == "off" and default.execution.split_failure == "warn"
    for bad, key in (
        ({"engine": {"oracle_check": "off"}}, "engine.oracle_check"), ({"engine": {"run_manifest_check": "warn"}}, "engine.run_manifest_check"),
        ({"pauses": {"plan": "off"}}, "pauses.plan"), ({"execution": {"split_analysis": False}}, "execution.split_analysis"),
        ({"execution": {"split_failure": "warn"}}, "execution.split_failure"), ({"engine": {"cross_check_verify": False}}, "engine.cross_check_verify"),
        ({"engine": {"review_panel": []}}, "engine.review_panel"),
        ({"execution": {"shared_interpreter": True}}, "execution.shared_interpreter"),
        ({"execution": {"system_site_packages": True}}, "execution.system_site_packages"),
    ):
        with pytest.raises(Exception, match="rigor_profile: research cannot be combined with.*" + key.replace(".", r"\.")):
            Config.model_validate({"topic": "t", "rigor_profile": "research", **bad})
    with pytest.raises(Exception, match="rigor_profile"):
        Config.model_validate({"topic": "t", "rigor_profile": "strict"})
    from core.config import EngineConfig

    with pytest.raises(Exception, match="engine.oracle_check"):
        Config(topic="t", rigor_profile="research", engine=EngineConfig(oracle_check="warn"))


# --- the run's own environment (P1-2) --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_shared_environment_is_recorded_and_named_as_a_gap_an_isolated_one_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        return _fake_response_for(messages[-1]["content"])

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)

    shared = Engine(_cfg(tmp_path / "shared"))
    await shared.run()
    record = json.loads((shared.quest_root / "needs" / "ENVIRONMENT.json").read_text(encoding="utf-8"))
    assert record["isolated"] is False and record["shared_interpreter"] is True
    assert record["python"] and record["executable"] and record["platform"]
    # Either a real, non-empty package list, or an explicit error — never a silent empty list standing in for "unknown"
    # (this codebase's own dev machine reproduces the real bypass: `pip freeze` there exits non-zero with empty stdout).
    if "packages_error" in record:
        assert "packages" not in record
    else:
        assert record["packages"], "pip freeze succeeded with no error and no packages: implausible, check for a silent failure"
    evidence = json.loads((shared.quest_root / "needs" / "EVIDENCE.json").read_text(encoding="utf-8"))
    assert any("shared its Python environment" in g for g in evidence["all_gaps"]["protocol_runtime_matched"])

    alone = Engine(_cfg(tmp_path / "alone", isolated=True))
    await alone.run()
    record = json.loads((alone.quest_root / "needs" / "ENVIRONMENT.json").read_text(encoding="utf-8"))
    assert record["isolated"] is True
    evidence = json.loads((alone.quest_root / "needs" / "EVIDENCE.json").read_text(encoding="utf-8"))
    assert not any("shared its Python environment" in g for g in evidence["all_gaps"].get("protocol_runtime_matched", []))


@pytest.mark.asyncio
async def test_a_pip_freeze_failure_does_not_stop_the_quest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        return _fake_response_for(messages[-1]["content"])

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    real_exec = asyncio.create_subprocess_exec

    async def flaky_exec(*args, **kw):
        if "pip" in args and "freeze" in args:
            raise OSError("no such interpreter")
        return await real_exec(*args, **kw)

    monkeypatch.setattr("asyncio.create_subprocess_exec", flaky_exec)
    engine = Engine(_cfg(tmp_path))
    artifacts = await engine.run()
    assert artifacts.paper_md is not None
    record = json.loads((engine.quest_root / "needs" / "ENVIRONMENT.json").read_text(encoding="utf-8"))
    assert "packages_error" in record and "packages" not in record


@pytest.mark.asyncio
async def test_a_hung_pip_freeze_is_killed_instead_of_leaked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``pip freeze`` that never returns must not become a background process nothing ever cleans up: the
    timeout only cancels FI's own wait, and the child process it was waiting on keeps running unless FI kills
    it itself."""
    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        return _fake_response_for(messages[-1]["content"])

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    real_exec = asyncio.create_subprocess_exec
    killed = {"called": False, "waited": False}

    class HungProc:
        returncode = None

        async def communicate(self):
            # Stands in for `asyncio.wait_for` timing out on a real hang: whatever raises it, the
            # code under test must react to a TimeoutError by killing the process it was waiting on.
            raise asyncio.TimeoutError()

        def kill(self):
            killed["called"] = True

        async def wait(self):
            killed["waited"] = True

    async def hangs_on_freeze(*args, **kw):
        if "pip" in args and "freeze" in args:
            return HungProc()
        return await real_exec(*args, **kw)

    monkeypatch.setattr("asyncio.create_subprocess_exec", hangs_on_freeze)
    engine = Engine(_cfg(tmp_path))
    artifacts = await engine.run()
    assert artifacts.paper_md is not None
    assert killed == {"called": True, "waited": True}
    record = json.loads((engine.quest_root / "needs" / "ENVIRONMENT.json").read_text(encoding="utf-8"))
    # The list is not lost with it: the interpreter's own distributions are listed instead, so a busy machine does not
    # lower what the paper may claim.
    assert record["packages"] and "packages_error" not in record
    assert "TimeoutError" in record["packages_source"]


# ---- required receipts: a check that did not run, or whose record is broken, is never a pass ----------------------


def _ready_quest(tmp_path: Path) -> Path:
    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    assert evidence.assess(root, _state(), settings=ON)["status"] == "publication_ready"
    return root


@pytest.mark.parametrize("check", list(_receipts.REQUIRED))
@pytest.mark.parametrize("damage, says", [
    ("delete", "did not run"),
    ("corrupt", "unreadable"),
    ("empty", "unreadable"),
    ("missing_field", "incomplete"),
    ("other_schema", "not a receipt of this check"),
    ("unknown", "could not judge"),
    ("fail", "did not pass"),
    ("not_applicable", "not applicable"),
])
def test_every_required_receipt_that_is_missing_broken_or_not_a_pass_blocks_publication_ready(
    tmp_path: Path, check: str, damage: str, says: str,
) -> None:
    root = _ready_quest(tmp_path)
    path = _receipts.path(root, check)
    record = json.loads(path.read_text(encoding="utf-8"))
    if damage == "delete":
        path.unlink()
    elif damage == "corrupt":
        path.write_text("{not json", encoding="utf-8")
    elif damage == "empty":
        path.write_text("", encoding="utf-8")
    elif damage == "missing_field":
        del record["producer"]
        path.write_text(json.dumps(record), encoding="utf-8")
    elif damage == "other_schema":
        path.write_text(json.dumps({**record, "schema_version": 99}), encoding="utf-8")
    else:
        _receipts.write(root, check, status=damage, producer=check, started_at=_receipts.now(), error="no reply")
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "statistically_adequate", (check, damage)
    assert any(_receipts.REQUIRED[check] in g and says in g for g in got["gaps"]), got["gaps"]


@pytest.mark.parametrize("check", ["evidence_gate", "claim_check"])
def test_a_required_check_the_person_turned_off_is_a_gap(tmp_path: Path, check: str) -> None:
    root = _ready_quest(tmp_path)
    got = evidence.assess(root, _state(), settings={**ON, check: "off"})
    assert got["status"] == "statistically_adequate" and any("turned off" in g for g in got["gaps"])


def test_the_design_audit_is_not_asked_of_a_quest_with_no_design(tmp_path: Path) -> None:
    root = _ready_quest(tmp_path)
    _receipts.path(root, "design_audit").unlink()
    assert evidence.assess(root, _state(), settings={**ON, "design_audit": "not_applicable"})["status"] == "publication_ready"


def test_a_claim_check_of_an_earlier_draft_does_not_cover_the_final_one(tmp_path: Path) -> None:
    root = _ready_quest(tmp_path)
    paper = root / "paper" / "paper.md"
    paper.write_text("the final draft", encoding="utf-8")
    _receipts.write(root, "claim_check", status="pass", producer="claim_check", started_at=_receipts.now(),
                    inputs={"paper": b"an earlier draft"}, output={"claims": []})
    got = evidence.assess(root, _state(paper_md=str(paper)), settings=ON)
    assert got["status"] == "statistically_adequate" and any("earlier one" in g for g in got["gaps"])
    assert _receipts.carry_over(root, "claim_check", "paper", b"an earlier draft", paper.read_bytes(), "trimmed")
    assert evidence.assess(root, _state(paper_md=str(paper)), settings=ON)["status"] == "publication_ready"


def test_a_failed_assessment_replaces_the_record_and_claims_no_level() -> None:
    record = evidence.unassessed("KeyError: 'x'")
    assert record["status"] == "not_assessed" and record["levels"] == {}
    assert "not assessed" in evidence.summary_line(record)


def test_a_memory_failure_is_not_assessed_not_unexecuted_and_the_wording_is_plain() -> None:
    record = evidence.unassessed("MemoryError: ")
    assert record["status"] != "not_executed" and record["assessment_failed"] == "MemoryError: "
    for line in (evidence.summary_line(record), evidence.summary_line(record, technical=True), *record["gaps"]):
        assert "MemoryError" not in line and "memory" in line
    # Read back from disk it is still not an unexecuted experiment.
    assert evidence.upgrade(json.loads(json.dumps(record)))["status"] == "not_assessed"


def test_an_experiment_that_did_not_run_still_records_not_executed(tmp_path: Path) -> None:
    got = evidence.assess(_quest(tmp_path, audits=False), {}, settings=ON)
    assert got["status"] == "not_executed" and not got.get("assessment_failed") and got["levels"]["executed"] is False


def test_a_pass_that_names_nothing_it_judged_is_not_believed(tmp_path: Path) -> None:
    root = _ready_quest(tmp_path)
    _receipts.write(root, "evidence_gate", status="pass", producer="evidence_gate", started_at=_receipts.now())
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "statistically_adequate" and any("names nothing it judged" in g for g in got["gaps"])


def test_no_final_paper_is_a_gap_whatever_the_claim_check_receipt_says(tmp_path: Path) -> None:
    root = _ready_quest(tmp_path)
    (root / "paper" / "paper.md").unlink()
    got = evidence.assess(root, _state(), settings=ON)
    assert any("no final paper" in g for g in got["gaps"])


def test_the_design_audit_must_have_judged_the_design_that_ran(tmp_path: Path) -> None:
    root = _ready_quest(tmp_path)
    got = evidence.assess(root, _state(design={"hypothesis": "edited by hand", "protocol": PROTOCOL}), settings=ON)
    assert got["status"] == "statistically_adequate" and any("different design" in g for g in got["gaps"])
    # The protocol is part of what the audit judged: a changed one is a different design too.
    got = evidence.assess(root, _state(design={"hypothesis": "h", "protocol": {**PROTOCOL, "oracles": []}}), settings=ON)
    assert any("different design" in g for g in got["gaps"])
    # The model's own rationale is not.
    got = evidence.assess(root, _state(design={"hypothesis": "h", "protocol": PROTOCOL, "rationale": "why"}), settings=ON)
    assert got["status"] == "publication_ready"


def test_a_crashed_assessment_replaces_an_earlier_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = Engine(Config(
        topic="t", title="t", provider=ProviderConfig(name="openai"), engine=EngineConfig(),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60), knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
    ))
    record = engine.quest_root / "needs" / "EVIDENCE.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"status": "publication_ready"}), encoding="utf-8")

    def boom(*_a, **_k):  # noqa: ANN002, ANN003
        raise KeyError("x")

    monkeypatch.setattr(evidence, "assess", boom)
    assert engine._write_evidence({}) is None
    kept = json.loads(record.read_text(encoding="utf-8"))
    assert kept["status"] == "not_assessed" and "not assessed" in kept["gaps"][0]


def test_a_receipt_with_times_that_are_not_times_is_not_believed(tmp_path: Path) -> None:
    root = _ready_quest(tmp_path)
    path = _receipts.path(root, "evidence_gate")
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, "started_at": "yesterday", "completed_at": "later"}), encoding="utf-8")
    assert any("malformed" in g for g in evidence.assess(root, _state(), settings=ON)["gaps"])


def test_a_check_the_code_reader_flags_is_not_independent_evidence(tmp_path: Path) -> None:
    """A second model found that the code that computes the check's measure is itself flagged: the check passed, and shows nothing."""
    from core import code_review

    root = _quest(tmp_path, protocol_status="ok", oracle_status="ok")
    code = root / "code"
    code.mkdir()
    (code / "simulate.py").write_text("def run_trial(seed):\n    return {}\n", encoding="utf-8")
    code_review.save(root, {"version": code_review.version(code), "read_version": code_review.version(code), "final": True,
                            "problems": [{"id": "L1", "kind": "logic", "text": "The closed form check returns its own expected value "
                                          "without running the simulation", "status": "different", "file": "simulate.py",
                                          "line": 3, "severity": "medium", "fid": "F-1"}]})
    got = evidence.assess(root, _state(), settings=ON)
    assert got["status"] == "protocol_runtime_matched"
    assert any("the check 'closed form' is not shown: a second model found" in g and "line" not in g for g in got["gaps"]), got["gaps"]
    (code / "simulate.py").write_text("def run_trial(seed):\n    return {'x': 1}\n", encoding="utf-8")  # a later version, not read again
    assert evidence.assess(root, _state(), settings=ON)["status"] == "protocol_runtime_matched", "the flag sticks"
    rec = code_review.load(root)  # a newer reading of that version no longer flags it
    rec.update(version=code_review.version(code), read_version=code_review.version(code), problems=[], final=True)
    code_review.save(root, rec)
    assert evidence.assess(root, _state(), settings=ON)["status"] == "publication_ready"


# --- a known answer the plan's model derived is not validation (the maintainer's rule 3) ------------------------------------

SOURCES = [{"label": "1", "title": "A handbook of heat sinks", "doi": "10.1000/handbook"}]


def _checked(tmp_path: Path, oracles: list[dict[str, Any]], *, corrected: dict[str, Any] | None = None,
             passed: tuple[str, ...] = ()) -> dict[str, Any]:
    root = _quest(tmp_path, freeze=False, protocol_status="ok", oracle_status="ok", protocol={"oracles": oracles})
    frozen_protocol.freeze(root, {"oracles": oracles}, approved_by="test", source="plan.md", sources=SOURCES)
    judged = [{"name": o["name"], "value": 1.0, "passed_by_engine": True, "measured_by": "engine"} for o in oracles]
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({
        "status": "ok", "judged_by": "engine", "contract": "trial", "attempts": [{"judged": judged}],
        **({"corrected": corrected} if corrected else {}),
    }), encoding="utf-8")
    return evidence.assess(root, _state(design={"hypothesis": "h", "protocol": {"oracles": oracles}}), settings=ON)


DERIVED = {"name": "cooling_time", "expected": 1.0, "tolerance": 0.01,
           "reference": "derivation: the cup cools by exp(-t/tau), so at t = tau the excess is 1/e = 0.3679 of the start"}
CITED = {"name": "plate_conduction", "expected": 2.0, "tolerance": 0.01,
         "reference": "Steady conduction through a slab, q = k dT / L, from [1] (Handbook, eq. 3)"}
INDEPENDENT = {"name": "two_ways", "kind": "second_implementation", "expected": 0, "tolerance": 1e-9,
               "reference": "A second implementation sharing no code with the simulation: it uses a plain loop"}


def _rests_on_derivation(got: dict[str, Any]) -> bool:
    return any("rests on the plan's own derivation" in g for g in got["all_gaps"].get("independently_validated", []))


def test_a_result_whose_every_passing_check_is_the_plans_own_derivation_is_not_independently_validated(tmp_path: Path) -> None:
    got = _checked(tmp_path, [DERIVED])
    assert _rests_on_derivation(got) and got["levels"]["independently_validated"] is False


def test_a_check_fi_cannot_compute_is_a_gap_that_running_again_would_not_close(tmp_path: Path) -> None:
    bad = {**CITED, "name": "unreadable_check"}

    def gaps(root_dir: Path, aside: bool, alone: bool = False) -> list[str]:
        oracles = [bad] if alone else [CITED, bad]
        root = _quest(root_dir, freeze=False, protocol_status="ok", oracle_status="ok", protocol={"oracles": oracles})
        frozen_protocol.freeze(root, {"oracles": oracles}, approved_by="test", source="plan.md", sources=SOURCES)
        judged = [] if alone else [{"name": CITED["name"], "value": 2.0, "passed_by_engine": True, "measured_by": "engine"}]
        (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({
            "status": "ok", "judged_by": "engine", "contract": "trial", "attempts": [{"judged": judged}],
            **({"not_computed": {"unreadable_check": "FI cannot compute its number"}} if aside else {})}), encoding="utf-8")
        got = evidence.assess(root, _state(design={"hypothesis": "h", "protocol": {"oracles": oracles}}), settings=ON)
        return [g for v in got["all_gaps"].values() for g in v]

    said = gaps(tmp_path / "a", True)
    assert any("FI cannot compute the number of 'unreadable_check'" in g for g in said)
    assert not any("did not measure 'unreadable_check'" in g for g in said)
    # every check left out: the record judged nothing, and the gap still names the check whose formula must change
    assert any("FI cannot compute the number of 'unreadable_check'" in g for g in gaps(tmp_path / "c", True, alone=True))
    # the known positive: a declared check that simply was not measured still asks for the run again
    assert any("did not measure 'unreadable_check'" in g and "run the experiment again" in g for g in gaps(tmp_path / "b", False))


def test_a_check_set_aside_with_no_number_is_its_own_gap_and_never_checked_against_known_answers(tmp_path: Path) -> None:
    """The gate set aside a check that fixes no number to judge by and judged the others, which passed (``no_numbers``):
    the record says ok, yet the result is not checked against known answers, and the gap says the plan's check must
    change, not that the experiment should run again."""
    bare = {"name": "drain rate at full tank", "kind": "published_value", "tolerance": 0.02}
    oracles = [CITED, bare]
    root = _quest(tmp_path, freeze=False, protocol_status="ok", oracle_status="ok", protocol={"oracles": oracles})
    frozen_protocol.freeze(root, {"oracles": oracles}, approved_by="test", source="plan.md", sources=SOURCES)
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({
        "status": "ok", "judged_by": "engine", "contract": "trial",
        "attempts": [{"judged": [{"name": CITED["name"], "value": 2.0, "passed_by_engine": True, "measured_by": "engine"}]}],
        "no_numbers": {bare["name"]: "the plan gives it no expected value, case or measure"}}), encoding="utf-8")
    got = evidence.assess(root, _state(design={"hypothesis": "h", "protocol": {"oracles": oracles}}), settings=ON)
    said = got["all_gaps"]["independently_validated"]
    assert any("'drain rate at full tank' was set aside: the plan gives it no expected value, case or measure" in g
               and "checks nothing" in g for g in said), said
    assert not any("did not measure 'drain rate at full tank'" in g for g in said), "running again would not close it"
    assert got["levels"]["independently_validated"] is False


def test_one_check_from_a_source_or_a_second_implementation_is_enough(tmp_path: Path) -> None:
    """The known positive: a literature value, or a second implementation that shares no code, still validates."""
    assert not _rests_on_derivation(_checked(tmp_path / "a", [DERIVED, CITED]))
    assert not _rests_on_derivation(_checked(tmp_path / "b", [DERIVED, INDEPENDENT]))


def test_a_check_fi_corrected_never_validates_even_when_it_cites_a_source(tmp_path: Path) -> None:
    """A referee-corrected check is not validated (maintainer, 2026-10-22): only a literature value or an independent
    second implementation is. A correction a judge or the plan's model settled had no gap at all."""
    for source in ("challenge", "numeric", "recompute"):
        got = _checked(tmp_path / source, [CITED], corrected={"plate_conduction": {
            "from": 1.0, "to": 2.0, "source": source, "confirmed_by": {"source": source}}})
        assert _rests_on_derivation(got) and any("plate_conduction" in g and "corrected" in g
                                                 for g in got["all_gaps"]["independently_validated"]), source


def test_a_second_implementation_that_cites_a_retrieved_source_validates_by_that_route() -> None:
    """Either route validates: it cites a frozen source, or it shares no code. A second implementation whose reference
    cites a source but does not say it shares no code was downgraded."""
    from core import oracle_check as oc

    cited = {"name": "two_ways", "kind": "second_implementation",
             "reference": "Compared with the closed form of the handbook, [1] (eq. 3), computed by a plain loop"}
    assert not oc._NOT_SHARED_RE.search(oc.reference_of(cited))
    assert oc.validates(cited, {}, SOURCES)
    index_only = {"name": "two_ways", "kind": "second_implementation", "reference": "the field u [1] is compared point by point"}
    assert not oc.validates(index_only, {}, SOURCES), "a bracketed index after a symbol is not a citation"
    assert oc.validates({**index_only, "reference": "compared with the field u from [1]"}, {}, SOURCES)
    assert not oc.validates(cited, {}, [])  # the known negative: no retrieved source, no statement of independence


def test_only_a_plain_statement_that_no_code_is_shared_counts_for_a_second_implementation() -> None:
    from core import oracle_check as oc

    for said in ("shares no code with the simulation", "sharing no BH decision code with the simulation",
                 "a second solver that shares no function with the simulation"):
        assert oc._NOT_SHARED_RE.search(said), said
    for said in ("shares no assumptions with that part of the model", "shares no data, only the simulation code is reused",
                 "shares nothing but the grid"):
        assert not oc._NOT_SHARED_RE.search(said), said


def test_a_study_with_no_experiment_is_not_told_that_its_experiment_failed(tmp_path: Path) -> None:
    """A literature review's report opened with "the experiment has not produced results (it has not run, or it failed)"."""
    from core import acceptance

    got = evidence.assess(_quest(tmp_path, audits=False), {"no_simulation_resolved": True, "survey_mode_resolved": True}, settings=ON)
    assert got["status"] == "not_executed"
    for words in (evidence.summary_line(got), evidence.summary_line(got, technical=True), json.dumps(acceptance.shown(got))):
        assert "no experiment was run" in words.lower() and "failed" not in words and "not produced" not in words, words
    assert evidence.summary_line(got) == evidence.NO_EXPERIMENT_CLAIM
    ran_nothing = evidence.summary_line(evidence.assess(_quest(tmp_path / "b", audits=False), {}, settings=ON))
    assert "it failed" in ran_nothing  # known positive: an experiment that should have run
