"""A number must be the QUANTITY the paper says it is.

The claim check asks a model whether a sentence is supported; it does not ask what a number IS. Delivered papers shipped
through that gap: three-seed t-intervals labelled "exact binomial". (The effect-size, threshold-as-p-value, axis-limit-as-count and seed checks are gone: a result is a key FI
fills in, and a number the writer types that is not the plan's is found by core/typed_numbers.py.)

Every check here is a RECOMPUTATION, so each test comes in a fire / don't-fire
pair: the don't-fire half is the one that matters, because a false positive
costs a whole rewrite and FI has already paid for two checks that cried wolf.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.engine import (
    Engine,
    _TEXT_ONLY_HITS,
    _hit_name,
    _hits_need_only_a_rewrite,
    _review_sends_the_experiment_back,
)
from core.stat_claims import check

def _kinds(report) -> list[str]:
    return [f.kind for f in report.findings]


# --- 1. an interval labelled as a method that did not produce it --------------

S3_INTERVALS = {
    "by_R0.1.5.by_N.100.p_major": {
        "mean": 0.28, "ci_lower": 0.25133, "ci_upper": 0.30867,
    },
}
S3_TABLE = (
    "| R0 | N | p_major (95% exact binomial CI) | theory |\n"
    "|---|---|---|---|\n"
    "| 1.5 | 100 | 0.280 (0.251–0.309) | 0.333 |\n"
)


def test_a_t_interval_labelled_exact_binomial() -> None:
    """The label sits in the table HEADER and the intervals in the cells, so a
    sentence-only search would never see them together."""
    report = check(S3_TABLE, intervals=S3_INTERVALS, n_seeds=3)
    assert "interval_method_mismatch" in _kinds(report)
    msg = next(f.message for f in report.findings
               if f.kind == "interval_method_mismatch")
    assert "exact binomial" in msg and "3 replicate seeds" in msg


def test_an_unlabelled_interval_is_not_anyones_business() -> None:
    """A paper may print the seed-to-seed interval without naming a method;
    that is honest and must stay silent."""
    table = S3_TABLE.replace(" (95% exact binomial CI)", " (95% CI)")
    report = check(table, intervals=S3_INTERVALS, n_seeds=3)
    assert _kinds(report) == []


def test_a_labelled_interval_that_is_not_the_t_interval_is_left_alone() -> None:
    """A real exact-binomial interval is wider than the t-interval. The check
    proves the label wrong only by reproducing the t-interval exactly."""
    report = check(
        S3_TABLE.replace("0.251–0.309", "0.231–0.333"),
        intervals=S3_INTERVALS, n_seeds=3,
    )
    assert _kinds(report) == []


def test_one_finding_per_labelled_table_not_one_per_cell() -> None:
    """Six cells under one wrong header is one mislabel to fix; six bullets
    would bury every other finding in the review."""
    rows = "".join(
        f"| 1.5 | {n} | 0.280 (0.251–0.309) | 0.333 |\n" for n in (100, 1000, 5000)
    )
    report = check(
        "| R0 | N | p_major (95% exact binomial CI) | theory |\n|---|---|---|---|\n" + rows,
        intervals=S3_INTERVALS, n_seeds=3,
    )
    assert _kinds(report).count("interval_method_mismatch") == 1


def test_a_pooled_wilson_interval_printed_under_its_own_name_is_not_a_mislabel() -> None:
    """A real quest (Kimi K2.6) reported counts beside its probabilities, FI pooled them into a Wilson interval, the paper
    printed that interval as "Wilson", and the check called it "really the Student-t interval over the seeds" because the
    interval it was handed was Wilson's and it assumed every one was a seed-level t interval."""
    wilson = {"by_r0.3.0.p": {"mean": 0.41519, "ci_lower": 0.39673, "ci_upper": 0.43388, "ci_method": "wilson_pooled_counts"}}
    table = (
        "| R0 | p (95% Wilson CI, pooled across 2,700 runs) |\n|---|---|\n"
        "| 3.0 | 0.415 (0.397–0.434) |\n"
    )
    assert _kinds(check(table, intervals=wilson, n_seeds=3)) == []
    # The same numbers as a seed-level t interval under that label are still the mislabel.
    as_t = {"by_r0.3.0.p": {**wilson["by_r0.3.0.p"], "ci_method": "t_between_seeds"}}
    assert "interval_method_mismatch" in _kinds(check(table, intervals=as_t, n_seeds=3))
    # And an interval with no method recorded (older callers) is treated as the t interval it always was.
    bare = {"by_r0.3.0.p": {k: v for k, v in wilson["by_r0.3.0.p"].items() if k != "ci_method"}}
    assert "interval_method_mismatch" in _kinds(check(table, intervals=bare, n_seeds=3))


def test_the_engines_intervals_say_which_kind_they_are(tmp_path) -> None:
    from core.engine import _replicate_result_intervals

    reps = [{"_seed": i, "p": k / 300, "p_count": k, "p_total": 300, "rmse": 0.1 + i / 100} for i, k in enumerate((100, 99, 98))]
    got = _replicate_result_intervals({"result_json_replicates": reps})  # type: ignore[arg-type]
    assert got["p"]["ci_method"] == "wilson_pooled_counts" and got["rmse"]["ci_method"] == "t_between_seeds"
    assert isinstance(got["p"]["ci_lower"], float)


def test_no_word_of_a_topic_decides_a_finding() -> None:
    """A check that knew the events of one topic by their words is gone: the audit names the checks that ran, and a
    sentence about any event is left to the claim check."""
    report = check(
        "There is a probability of 0.28 that the queue will vanish, and one of 0.28 that it will never form.",
        intervals=S3_INTERVALS, n_seeds=3,
    )
    assert _kinds(report) == [] and report.checks_run == ["interval_method_mismatch"]


# --- the quiet cases ----------------------------------------------------------

def test_an_empty_paper_is_skipped() -> None:
    report = check("   ")
    assert report.skipped and report.ok


def test_a_paper_with_nothing_to_check_is_silent() -> None:
    """A survey quest runs no experiment: no replicates, no figures, no
    comparisons. The check must stay out of its way entirely."""
    report = check(
        "The literature reports outbreak probabilities between 0.2 and 0.7 "
        "across 300 runs in several studies.",
    )
    assert report.ok and not report.skipped


# --- wiring: the hit must be able to fire, and must take the rewrite route -----

class _Recorder:
    """Only what the engine helper touches."""

    def __init__(self, tmp: Path) -> None:
        self.quest_root = tmp
        self.msgs: list = []
        self._log = SimpleNamespace(
            warning=lambda *a, **k: self.msgs.append(("warn", a)),
            info=lambda *a, **k: self.msgs.append(("info", a)),
        )

    def hits(self, paper: str, state: dict) -> list[str]:
        return Engine._statistics_claim_hits(self, paper, state)  # type: ignore[arg-type]


DIRTY_PAPER = (
    "| load | p_overload (95% exact binomial CI) |\n"
    "|---|---|\n"
    "| 1.5 | 0.280 (0.251\u20130.309) |\n"
)
#: Three seeds' estimates whose t-interval is the one the table prints.
SEEDS = [{"_seed": i, "p_overload": v} for i, v in enumerate((0.2683, 0.2917, 0.28))]


def _dirty_state() -> dict:
    return {"result_json": SEEDS[0], "result_json_replicates": SEEDS, "design": {}}


def test_the_helper_returns_a_named_hit(tmp_path: Path) -> None:
    hits = _Recorder(tmp_path).hits(DIRTY_PAPER, _dirty_state())
    assert len(hits) == 1
    assert hits[0].startswith("mislabelled_statistic:")
    assert "exact binomial" in hits[0] and "3 replicate seeds" in hits[0]


def test_the_audit_is_written_clean_and_dirty(tmp_path: Path) -> None:
    """A clean run must leave evidence the check ran — silence would be
    indistinguishable from the check being skipped."""
    rec = _Recorder(tmp_path)
    rec.hits("Nothing statistical here at all.", _dirty_state())
    audit = tmp_path / "paper" / "statistics_audit.json"
    assert json.loads(audit.read_text(encoding="utf-8"))["ok"] is True

    rec2 = _Recorder(tmp_path / "b")
    rec2.hits(DIRTY_PAPER, _dirty_state())
    data = json.loads(
        (tmp_path / "b" / "paper" / "statistics_audit.json").read_text(encoding="utf-8")
    )
    assert data["ok"] is False
    assert data["findings"][0]["kind"] == "interval_method_mismatch"


def test_a_bug_in_the_checker_is_never_quest_fatal(tmp_path: Path, monkeypatch) -> None:
    """Blocking a paper over a defect in the checker is strictly worse than
    not checking."""
    from core import stat_claims

    def boom(*_a, **_k):
        raise RuntimeError("checker exploded")

    monkeypatch.setattr(stat_claims, "check", boom)
    rec = _Recorder(tmp_path)
    assert rec.hits(DIRTY_PAPER, _dirty_state()) == []
    assert any(kind == "warn" for kind, _ in rec.msgs)


def test_the_hit_is_classified_as_a_text_problem() -> None:
    """The experiment computed the right numbers; the paper described them
    wrongly. Routing this to ``design`` or re-running the experiment would fix
    the wrong thing."""
    hit = "mislabelled_statistic: the paper reports 231 as a count of runs"
    assert _hit_name(hit) in _TEXT_ONLY_HITS
    assert _hits_need_only_a_rewrite([hit])


def test_the_hit_does_not_send_the_experiment_back() -> None:
    """The finding names a ``result_json`` path, and ``_rerun_evidence``
    matches such names against the review's PROSE. Were the finding copied
    into ``weaknesses``/``suggestions``, a mislabelled caption would re-run the
    whole experiment. It lives in ``must_flag_hits`` only, so it does not."""
    review = {
        "verdict": "accept",
        "must_flag_hits": [
            "mislabelled_statistic: the paper gives 34% as the probability the "
            "disease dies out, but that is `by_R0.1.5.100.outbreak_probability`"
        ],
        "weaknesses": [], "suggestions": [], "blocking": "",
    }
    state = {"code": "print(1)",
             "result_json": {"by_R0": {"1.5": {"outbreak_probability": 0.37}}}}
    assert _review_sends_the_experiment_back(review, state) == ""  # type: ignore[arg-type]


def _route_engine() -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(
            engine=SimpleNamespace(max_iterations=4, review_loop=False),
            pauses=SimpleNamespace(review="off"),
        ),
        _log=SimpleNamespace(info=lambda *a, **k: None),
    )


def test_the_route_is_rewrite_not_revise_or_re_execute() -> None:
    state = {
        "review": {"verdict": "accept", "must_flag_hits": [
            "mislabelled_statistic: 231 is the y-axis upper limit of fig2.png"]},
        "iteration": 0, "code": "print(1)",
    }
    assert Engine._route_after_review(_route_engine(), state) == "rewrite"  # type: ignore[arg-type]


# --- wiring: it reaches must_flag_hits on both review paths --------------------

def _review_engine(tmp_path: Path) -> Engine:
    from core.config import (
        Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig,
        ProviderConfig,
    )
    eng = Engine(Config(
        topic="t", title="t", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(review_loop=True, max_iterations=2),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "outputs"),
    ))
    eng.quest_root = tmp_path  # type: ignore[attr-defined]
    eng.fi_dir = tmp_path / ".fi"  # type: ignore[attr-defined]
    return eng


@pytest.mark.parametrize("panel", [False, True])
def test_review_forces_the_hit_even_when_the_reviewer_accepts(
    tmp_path: Path, panel: bool,
) -> None:
    """Panel mode once skipped the numeric oracle entirely, so asking for more
    reviewers meant fewer checks. Both paths run this one."""
    import asyncio

    eng = _review_engine(tmp_path)
    if panel:
        eng.config.engine.review_panel = ["methodologist", "statistician"]

    async def accepting(prompt, *, node=None):  # noqa: ANN001, ARG001
        if node == "review_moderator":
            return json.dumps({"rationale": "both accept"})
        return json.dumps({"verdict": "accept", "score": 5,
                           "suggestions": [], "must_flag_hits": []})

    eng._chat = accepting  # type: ignore[assignment]
    paper = tmp_path / "paper.md"
    paper.write_text(DIRTY_PAPER, encoding="utf-8")
    patch = asyncio.run(eng._node_review({  # type: ignore[arg-type]
        "topic": "t", "iteration": 0, "review": {}, "paper_md": str(paper),
        **_dirty_state(),
    }))
    review = patch["review"]
    assert any(str(h).startswith("mislabelled_statistic") for h in review["must_flag_hits"])
    assert patch["iteration"] == 1, "a forced hit spends an iteration"
    # and it is a TEXT problem, so the experiment is not re-run
    assert _review_sends_the_experiment_back(review, {"code": "x"}) == ""  # type: ignore[arg-type]
    assert eng._route_after_review(  # type: ignore[arg-type]
        {"review": review, "iteration": 1, "code": "x"}
    ) == "rewrite"


def test_a_clean_paper_adds_no_hit(tmp_path: Path) -> None:
    import asyncio

    eng = _review_engine(tmp_path)

    async def accepting(prompt, *, node=None):  # noqa: ANN001, ARG001
        return json.dumps({"verdict": "accept", "score": 5,
                           "suggestions": [], "must_flag_hits": []})

    eng._chat = accepting  # type: ignore[assignment]
    paper = tmp_path / "paper.md"
    paper.write_text("The epidemic was simulated in a closed population.",
                     encoding="utf-8")
    patch = asyncio.run(eng._node_review({  # type: ignore[arg-type]
        "topic": "t", "iteration": 0, "review": {}, "paper_md": str(paper),
        "result_json": {},
    }))
    assert patch["review"]["must_flag_hits"] == []
    assert "iteration" not in patch
