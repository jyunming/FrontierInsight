"""A numerical setting only a part of the study reads is made finer in that part (core/refinement_check.py ``readers``).

A study compared two models of the same cooling cup, one of them by steps in time. The step was made finer at eight settings of
the other model, which never reads it: nothing moved, and the paper said the step "checked nothing" and that not every headline
result was shown converged. The real study is replayed in ``D:/fi_runs/replays/2026-12-29_ratio_of_sums``. No model calls."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from core import plan, refinement_check as rc, run_estimate

PROTOCOL: dict[str, Any] = {"grid": {"model": ["formula", "steps"], "size": [1.0, 2.0, 3.0]},
                            "raw_data": {"warmth": "headline", "drift": "diagnostic"},
                            "numerical_settings": {"dt": {"search": 0.1, "check": [0.05, 0.025]}}}


def _study(tmp_path: Path, monkeypatch: Any, *, unread: tuple[str, ...] = ("formula",), says: bool = True, slope: float = 0.0,
           shared: bool = False) -> tuple[dict[str, Any], str, list[str], set[str]]:
    """The check's record of the step, FI's sentence, the gaps and the models run again. ``unread``: the models that never read
    ``dt``; ``slope``: the error of the step in the model that reads it; ``shared``: that model gives the headline result."""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    (tmp_path / "raw").mkdir()

    def result(cell: dict[str, Any]) -> dict[str, float]:
        if cell["model"] == "formula":
            return {"warmth": 10.0 * cell["size"]}
        step = cell["dt"] if "steps" not in unread else 0.0
        return {"warmth" if shared else "drift": 10.0 * cell["size"] + (slope + 1e-6) * step}

    cells = []
    for model in PROTOCOL["grid"]["model"]:
        for size in PROTOCOL["grid"]["size"]:
            cell = {"model": model, "size": size, "dt": 0.1}
            cells.append({"key": f"model={model},size={size:g},dt=0.1", "cell": cell,
                          "metrics": {n: {"values": [v]} for n, v in result(cell).items()},
                          **({"never_read": ["dt"] if model in unread else []} if says else {})})
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    again: set[str] = set()

    async def fake_time_one(executor, python, quest_root, module, cell, **kw):  # noqa: ANN001
        again.add(cell["model"])
        return run_estimate.Probe(None, None, dict(cell), 1.0, trials=[result(cell)]), ""

    monkeypatch.setattr(run_estimate, "_time_one", fake_time_one)
    protocol, why = plan.normalize_protocol(json.loads(json.dumps(PROTOCOL)))
    assert why is None, why
    record = asyncio.run(rc.run(None, "python", tmp_path, protocol, deterministic=True, timeout_s=60, env=None, thresholds=None,
                                in_each_run=None, names={"warmth"}))
    rc.write(tmp_path, record)
    return record["settings"]["dt"], rc.run_sentence(tmp_path, protocol), rc.evidence_gaps(tmp_path, protocol), again


def test_the_step_is_made_finer_where_it_is_read_and_the_paper_says_where(monkeypatch, tmp_path: Path) -> None:
    step, said, gaps, again = _study(tmp_path, monkeypatch)
    assert again == {"steps"} and step["verdict"] == "converged" and not gaps, step
    assert "Only 3 of the study's 6 settings use dt, those with model at steps" in said
    assert "the results of the other settings do not depend on it" in said
    assert "No headline result is measured there, so drift was compared." in said
    assert "Not every" not in said and "checked nothing" not in said


def test_a_real_error_of_the_step_in_the_part_that_reads_it_is_found(monkeypatch, tmp_path: Path) -> None:
    step, said, gaps, _again = _study(tmp_path, monkeypatch, slope=60.0)
    assert step["verdict"] == "not_converged" and {r["result"] for r in step["results"]} == {"drift"}
    assert "Not every result compared was shown converged." in said and "drift was not converged" in said
    assert gaps and "drift" in gaps[0]


@pytest.mark.parametrize("slope", [0.0, 60.0])
def test_a_headline_result_measured_there_is_what_is_judged(monkeypatch, tmp_path: Path, slope: float) -> None:
    step, said, _gaps, again = _study(tmp_path, monkeypatch, shared=True, slope=slope)
    assert again == {"steps"} and {r["result"] for r in step["results"]} == {"warmth"}
    assert step["verdict"] == ("not_converged" if slope else "converged")
    assert "headline result" in said and "No headline result is measured there" not in said


def test_a_step_no_setting_reads_is_still_a_finding(monkeypatch, tmp_path: Path) -> None:
    step, said, gaps, again = _study(tmp_path, monkeypatch, unread=("formula", "steps"))
    assert step["verdict"] == "no_effect" and again == {"formula"}, "judged where the headline result is, as before"
    assert gaps and "checked nothing" in gaps[0] and "checked nothing" in said and "Only " not in said


def test_a_record_that_does_not_say_what_is_read_is_run_again_as_before(monkeypatch, tmp_path: Path) -> None:
    step, said, _gaps, again = _study(tmp_path, monkeypatch, says=False)
    assert again == {"formula"} and "read_in" not in step and "Only " not in said


STEP = {"levels": [0.1, 0.05, 0.025], "ratios": [2.0, 2.0], "tolerance": 0.05}


def _trials(peaks: list[float | None], moved: float = 0.0) -> list[list[dict[str, Any]]]:
    """Four trials at each of three steps; ``peak`` as given (none in some trials), ``other`` moving with the step."""
    return [[{"peak": p if p is None else p + moved * k, "other": 5.0 + 0.001 * k} for p in peaks] for k in range(3)]


def test_a_result_the_step_never_moves_leaves_nothing_open_where_few_trials_have_it() -> None:
    had = {f"size={s}": {"peak": (n, 100), "other": (100, 100)} for s, n in ((1, 6), (2, 100))}
    spread, names = {"peak": 3.0, "other": 3.0}, {"peak", "other"}
    still = {"size=1": _trials([None] * 4), "size=2": _trials([1.0, 2.0, 3.0, 4.0])}
    v = rc.judge_trials(STEP, still, spread, names, had)
    assert v["verdict"] == "converged" and [r["setting"] for r in v["unmoved_elsewhere"]] == ["size=1"]
    # It moved in the trials that have it: the setting without enough of them stays open.
    moves = {**still, "size=2": _trials([1.0, 2.0, 3.0, 4.0], moved=1e-4)}
    v = rc.judge_trials(STEP, moves, spread, names, had)
    assert v["verdict"] == "undecided" and "unmoved_elsewhere" not in v


def test_no_numerical_error_is_given_to_a_setting_that_never_reads_the_step(tmp_path: Path) -> None:
    cells = [{"key": f"model={m},size={s}", "cell": {"model": m, "size": s}, "metrics": {"warmth": {"values": [1.0]}},
              "never_read": unread} for m, unread in (("formula", ["dt"]), ("steps", ["nodes"])) for s in (1, 2)]

    def errors(**measured: tuple[str, float]) -> dict[str, tuple[float, bool] | None]:
        """Each setting's error and whether it was measured there, when each numerical setting had ``(model, error)`` at size 1."""
        (tmp_path / rc.RECORD).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rc.RECORD).write_text(json.dumps({"settings": {n: {"results": [
            {"setting": f"model={m},size=1", "result": "warmth", "error": e}]} for n, (m, e) in measured.items()}}), encoding="utf-8")
        found = {c["key"]: c["metrics"]["warmth"] for c in rc.with_numerical_error(cells, rc.numerical_errors(tmp_path))}
        return {k: (m["numerical_error"], m["numerical_error_measured"]) if "numerical_error" in m else None for k, m in found.items()}

    steps = {"model=steps,size=1": (0.5, True), "model=steps,size=2": (0.5, False)}
    assert errors(dt=("steps", 0.5)) == {"model=formula,size=1": None, "model=formula,size=2": None, **steps}
    assert errors(dt=("steps", 0.5), nodes=("formula", 0.02)) == {
        "model=formula,size=1": (0.02, True), "model=formula,size=2": (0.02, False), **steps}


def test_a_time_is_never_judged_in_place_of_a_headline_result() -> None:
    protocol = {"metrics": [{"id": "took", "role": "timing"}, {"id": "drift", "role": "diagnostic"}]}
    aside = rc.not_findings(protocol)
    assert rc.judged_there(protocol, {"took", "flux"}, {"warmth", "took", "flux"}, {"warmth"}, aside)[::2] == ({"flux"}, True)
    assert rc.judged_there(protocol, {"took", "drift"}, {"warmth", "took", "drift"}, {"warmth"}, aside)[::2] == ({"drift"}, True)
    assert rc.judged_there(protocol, {"took"}, {"warmth", "took"}, {"warmth"}, aside)[2] is False


def test_the_paper_says_no_more_than_the_record_of_each_step() -> None:
    def step(model: str, **more: Any) -> dict[str, Any]:
        return {"verdict": "converged", "settings_run": 3, "read_in": 3, "of_settings": 6, "where": {"model": [model]}, **more}

    assert "(3 settings for `dt`, 3 for `dx`)" in rc._opening({"dt": step("a"), "dx": step("b")}), "not the same three"
    assert rc._where_read({"dt": step("a", not_all_said=True)})[0].startswith("Only 3 of the study's 6 settings may use")
    (said,) = rc._unmoved({"dt": step("a", unmoved_elsewhere=[{"setting": "size=1", "result": "peak", "trials": 0, "trials_run": 4}])})
    assert "too few" in said and "`peak`" in said and rc._unmoved({"dt": step("a")}) == []
