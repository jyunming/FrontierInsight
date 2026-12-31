"""FI checks the best design its search found, at finer numerical settings, before anything is written about it.

The check is the ENGINE's (core/optimum_check.py): it evaluates the search's best designs and the baseline again at the
finer levels of the plan's numerical settings, estimates each design's numerical error from how its value changes, and
reports plainly what holds and what does not. A check that fails is the study's result: the quest goes on, and the
evidence level is limited with a plain sentence.

The toy problems run in-process (``check_sync``): the check asks for evaluations and is sent the answers, as FI's
harness answers it in a quest.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from core import evidence
from core import optimisation_plan as op
from core import optimise
from core import optimise_search as osearch
from core import optimum_check as oc


def _block(**changes: Any) -> dict[str, Any]:
    block = {
        "objective": {"quantity": "f", "direction": "minimise", "unit": "K"},
        "design_variables": [
            {"name": "x", "low": -5.0, "high": 5.0, "kind": "continuous"},
            {"name": "y", "low": -5.0, "high": 5.0, "kind": "continuous"},
        ],
        "baseline": {"values": {"x": 0.0, "y": 0.0}, "source": "the design in use"},
        "numerical_settings": {"mesh": {"search": 0.4}},
        "evaluation_budget": {"starts": 3, "per_start": 80},
        "search_method": "bounded_local",
    }
    block.update(copy.deepcopy(changes))
    fixed, why = op.normalize({k: v for k, v in block.items() if v is not None})
    assert why is None, why
    return fixed


def _search_then_check(block: dict[str, Any], sim, *, seed: int = 0) -> dict[str, Any]:
    """The search as FI runs it, then the check, both calling ``sim(cell)``."""
    outcome = osearch.run_sync(block, sim, seed=seed)
    record = osearch.best_design(outcome, block, seed=seed)
    return oc.check_sync(block, record, outcome["rows"], sim)


def _bowl(cell: dict[str, Any]) -> dict[str, float]:
    # A real optimum at (2, -1); the mesh adds the same second-order error to every design.
    x, y = cell["x"], cell["y"]
    return {"f": (x - 2) ** 2 + (y + 1) ** 2 + 0.5 * cell["mesh"] ** 2, "g": x + y}


# --- (a) a real optimum survives refinement ----------------------------------------------------------------------------


def test_a_real_optimum_survives_the_finer_settings() -> None:
    record = _search_then_check(_block(), _bowl)
    assert record["verdict"] == "verified", record["says"]
    assert record["checks"]["refinement"]["status"] == "passed"
    assert record["checks"]["improvement"]["status"] == "passed"
    assert record["checks"]["neighbourhood"]["status"] == "passed", record["checks"]["neighbourhood"]
    assert record["checks"]["starts"]["status"] == "passed", record["checks"]["starts"]
    best = record["best"]
    assert abs(best["design"]["x"] - 2) < 0.05 and abs(best["design"]["y"] + 1) < 0.05
    # The finer levels come from FI's fixed rule (half, then a quarter of the search's mesh), and the record says so.
    assert record["settings"]["levels"] == [{"mesh": 0.2}, {"mesh": 0.1}]
    assert record["settings"]["where"] == {"mesh": "rule"}
    # The observed order of the mesh error is the one put in (2), and the error is small against the improvement.
    assert best["observed_order"] == pytest.approx(2.0, abs=1e-6)
    imp = record["improvement"]
    assert imp["value"] == pytest.approx(5.0, abs=0.01) and imp["rule"] == "rule"
    assert imp["numerical_error"] < 0.05 and imp["beyond_numerical_error"] is True
    assert record["evaluations"]["check"] <= record["evaluations"]["planned"]
    assert "holds at finer numerical settings" in record["says"]


def test_the_check_is_not_taken_from_the_search_budget_and_its_count_is_planned() -> None:
    block = _block()
    count = op.budget(block)
    # (3 best + the baseline) × 2 finer levels + 2 × 2 nudges = 12
    assert count["check"] == 12
    text = "\n".join(op.plan_lines({"study_type": "find_best_design", "protocol": {"optimisation": block}}))
    assert "12 evaluations at most" in text and "not taken from the search's budget" in text
    assert "does not yet recompute" not in text


# --- (b) an optimum that exists only because the search's mesh is coarse ----------------------------------------------


def _artefact(cell: dict[str, Any]) -> dict[str, float]:
    # The true objective is x² (the baseline, x = 0, is best); a coarse mesh digs a false valley at x = 3.
    x = cell["x"]
    return {"f": x ** 2 - 60.0 * cell["mesh"] ** 2 * math.exp(-((x - 3.0) ** 2))}


def test_a_gain_that_only_a_coarse_mesh_shows_disappears_and_is_reported() -> None:
    block = _block(design_variables=[{"name": "x", "low": -1, "high": 5, "kind": "integer"}],
                   baseline={"values": {"x": 0}, "source": "s"}, numerical_settings={"mesh": {"search": 0.5}},
                   evaluation_budget={"starts": 1, "per_start": 20}, search_method="exhaustive")
    outcome = osearch.run_sync(block, _artefact, seed=0)
    record = osearch.best_design(outcome, block, seed=0)
    assert record["best"]["design"] == {"x": 3} and record["improvement"]["better"] is True, "the search is fooled"
    check = oc.check_sync(block, record, outcome["rows"], _artefact)
    assert check["verdict"] == "improvement_not_shown", check["says"]
    assert "disappears at finer settings" in check["checks"]["improvement"]["says"]
    assert check["improvement"]["value"] < 0 and check["improvement"]["search"] > 0
    assert "disappears at finer settings" in check["says"]


# --- (c) a limit broken at finer settings ---------------------------------------------------------------------------------


def _rows(block: dict[str, Any], designs: list[tuple[int, dict[str, Any], float, dict[str, float]]]) -> tuple[
        dict[str, Any], list[dict[str, Any]]]:
    """A search's record by hand: ``(start, design, objective at the search's settings, constraints)`` per row, the
    baseline first."""
    rows = []
    sign = 1.0 if block["objective"]["direction"] == "minimise" else -1.0
    for n, (start, design, value, constraints) in enumerate(designs, start=1):
        judged = osearch.judge(block, {"f": value, **constraints})
        rows.append({"event": "evaluation", "n": n, "stage": "baseline" if n == 1 else "local", "start": start,
                     "design": design, "objective": value, "constraints": dict(constraints),
                     "feasible": judged["feasible"], "status": "ok", "method": "bounded_local", "counted": True})
    feasible = [r for r in rows if r["feasible"]]
    best = min(feasible, key=lambda r: sign * r["objective"])
    base = rows[0]
    record = {"best": {"design": best["design"], "objective": best["objective"], "constraints": best["constraints"],
                       "feasible": True},
              "baseline": {"design": base["design"], "objective": base["objective"], "constraints": base["constraints"],
                           "feasible": base["feasible"]},
              "evaluations": {"starts": 2, "search": len(rows), "budget": 100, "stopped_because": "converged"},
              "method": {"used": "bounded_local"}}
    return record, rows


def test_a_limit_the_best_design_breaks_at_finer_settings_moves_the_answer_to_the_next_best(tmp_path: Path) -> None:
    # A coarse mesh underestimates the mass: design A (just under the limit) meets it at the search's settings and breaks
    # it at finer ones; design B, a little warmer, meets it at every setting.
    block = _block(constraints=[{"quantity": "mass", "limit": "<= 120"}])

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        x = cell["x"]
        f = {0.0: 10.0, 1.0: 6.0, 2.0: 6.5}[x]
        mass = {0.0: 100.0, 1.0: 119.9, 2.0: 110.0}[x] + (0.4 - cell["mesh"]) * 2.0  # heavier at a finer mesh
        return {"f": f, "mass": mass}

    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 10.0, {"mass": 100.0}),
                                 (0, {"x": 1.0, "y": 0.0}, 6.0, {"mass": 119.9}),
                                 (1, {"x": 2.0, "y": 0.0}, 6.5, {"mass": 110.0})])
    check = oc.check_sync(block, record, rows, sim)
    constraints = check["checks"]["constraints"]
    assert constraints["status"] == "failed"
    assert "breaks the limit on mass at finer settings" in constraints["says"] and "next best" in constraints["says"]
    assert check["best"]["design"] == {"x": 2.0, "y": 0.0} and check["best"]["replaces_search_best"] is True
    assert check["verdict"] in ("verified", "not_local_optimum")
    gaps = _gaps(tmp_record=check, block=block, root=tmp_path / 'q')
    assert any("breaks the limit on mass" in g for g in gaps.get("independently_validated", []))


def test_no_design_that_meets_every_limit_at_finer_settings_is_infeasible() -> None:
    block = _block(constraints=[{"quantity": "g", "limit": ">= 2"}], baseline={"values": {"x": 2.0, "y": 1.0},
                                                                                "source": "s"})

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        # x + y is overestimated by a coarse mesh: the search hugs a limit it does not really meet.
        x, y = cell["x"], cell["y"]
        return {"f": (x - 2) ** 2 + (y + 1) ** 2, "g": x + y + 0.5 * cell["mesh"]}

    check = _search_then_check(block, sim)
    assert check["checks"]["constraints"]["status"] == "failed"
    assert "breaks the limit on g at finer settings" in check["checks"]["constraints"]["says"]
    assert check["verdict"] == "infeasible", check["says"]


# --- (d) an optimum on the edge of its range ------------------------------------------------------------------------------


def test_an_optimum_on_the_edge_of_its_range_is_a_note_not_a_failure(tmp_path: Path) -> None:
    block = _block(design_variables=[{"name": "t", "low": 0.4, "high": 2.0}], baseline={"values": {"t": 1.0},
                                                                                        "source": "s"},
                   evaluation_budget={"starts": 2, "per_start": 40})

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        return {"f": (cell["t"] - 3.0) ** 2 + 0.1 * cell["mesh"] ** 2}  # the best is outside the range, at t = 3

    check = _search_then_check(block, sim)
    hood = check["checks"]["neighbourhood"]
    assert check["best"]["design"]["t"] == pytest.approx(2.0)
    # the edge may be a bound no design can pass: only a better neighbour fails the check, the edge is a note
    assert hood["status"] == "passed" and hood["at_bound"][0]["edge"] == "high"
    assert "upper edge of the range allowed for t" in hood["says"] and "were not tried" in hood["says"]
    assert "may be better" not in hood["says"]
    assert check["verdict"] == "verified", "the improvement itself holds"
    gaps = _gaps(tmp_record=check, block=block, root=tmp_path / 'q')
    assert not any("edge" in g for g in gaps.get("publication_ready", [])), "an edge alone is not a gap"
    lines = "\n".join(oc.summary_lines(check))
    assert "ok: no nearby design is better; note: the best design sits at the upper edge" in lines


def test_a_variable_the_simulation_ignores_is_named() -> None:
    def sim(cell: dict[str, Any]) -> dict[str, float]:
        return {"f": (cell["x"] - 2) ** 2 + 0.5 * cell["mesh"] ** 2}  # y is never read

    check = _search_then_check(_block(), sim)
    assert "y" in check["checks"]["neighbourhood"]["no_effect"]
    assert "nudging y changes nothing" in check["checks"]["neighbourhood"]["says"]


def test_a_nearby_better_design_means_the_search_had_not_finished() -> None:
    block = _block()

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        return {"f": (cell["x"] - 2) ** 2 + (cell["y"] + 1) ** 2}

    # The search stopped at (1.5, -1): its record says so, and a nudge of x finds better.
    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 5.0, {}), (0, {"x": 1.5, "y": -1.0}, 0.25, {})])
    check = oc.check_sync(block, record, rows, sim)
    assert check["verdict"] == "not_local_optimum", check["says"]
    assert "the search had not finished" in check["checks"]["neighbourhood"]["says"]


def test_starting_points_that_end_at_different_designs_are_reported() -> None:
    block = _block()

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        x, y = cell["x"], cell["y"]
        return {"f": min((x - 2) ** 2 + (y + 1) ** 2, (x + 3) ** 2 + (y - 3) ** 2 + 1.0)}

    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 5.0, {}), (0, {"x": 2.0, "y": -1.0}, 0.0, {}),
                                 (1, {"x": -3.0, "y": 3.0}, 1.0, {})])
    check = oc.check_sync(block, record, rows, sim)
    assert check["checks"]["starts"]["status"] == "failed"
    assert "different designs" in check["checks"]["starts"]["says"]


def test_a_search_from_one_starting_point_is_not_called_agreement() -> None:
    check = _search_then_check(_block(evaluation_budget={"starts": 1, "per_start": 80}), _bowl)
    assert check["checks"]["starts"]["status"] == "not_checked"
    assert "one starting point" in check["checks"]["starts"]["says"]


def test_a_search_that_ran_out_of_budget_is_reported() -> None:
    check = _search_then_check(_block(evaluation_budget={"starts": 2, "per_start": 6}), _bowl)
    assert check["checks"]["budget"]["status"] == "failed"
    assert "whole budget" in check["checks"]["budget"]["says"] or "share" in check["checks"]["budget"]["says"]
    # The search's budget line does not take the place of the check's own settings in the record (the paper's table
    # names each finer setting from them).
    assert check["settings"]["levels"] == [{"mesh": 0.2}, {"mesh": 0.1}]


# --- (e) the plan's threshold, and FI's default rule ------------------------------------------------------------------------


def _two_designs(slope: float, tolerance: Any = None) -> dict[str, Any]:
    """The baseline (x = 0) and one better design (x = 1), 0.5 K apart at every mesh, each with a first-order mesh
    error: with three levels (0.4, 0.2, 0.1) each design's error is 0.125 × slope."""
    block = _block(improvement_tolerance=tolerance) if tolerance is not None else _block()

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        return {"f": (10.0 if cell["x"] == 0 else 9.5) + slope * cell["mesh"]}

    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 10.0 + slope * 0.4, {}),
                                 (0, {"x": 1.0, "y": 0.0}, 9.5 + slope * 0.4, {})])
    return oc.check_sync(block, record, rows, sim)


def test_without_a_threshold_better_means_more_than_the_numerical_error_of_the_two_designs() -> None:
    small = _two_designs(1.6)  # errors 0.2 + 0.2 = 0.4 < 0.5
    assert small["improvement"]["numerical_error"] == pytest.approx(0.4)
    assert small["improvement"]["rule"] == "rule" and small["improvement"]["shown"] is True
    assert small["checks"]["improvement"]["status"] == "passed"
    large = _two_designs(2.4)  # errors 0.3 + 0.3 = 0.6 > 0.5
    assert large["improvement"]["shown"] is False and large["verdict"] == "improvement_not_shown"
    assert "within the numerical error of the two designs" in large["checks"]["improvement"]["says"]


def test_the_plans_threshold_wins_when_it_gives_one_and_the_numerical_error_is_still_recorded(tmp_path: Path) -> None:
    strict = _two_designs(1.6, tolerance={"value": 1.0, "mode": "absolute"})
    assert strict["improvement"]["rule"] == "plan" and strict["improvement"]["shown"] is False
    assert "not more than the plan's threshold of 1" in strict["checks"]["improvement"]["says"]
    lenient = _two_designs(2.4, tolerance=0.1)
    assert lenient["improvement"]["shown"] is True and lenient["verdict"] == "verified"
    assert lenient["improvement"]["beyond_numerical_error"] is False
    # The level says so: above the plan's threshold, but within the numerical error.
    gaps = _gaps(tmp_record=lenient, block=_block(improvement_tolerance=0.1), root=tmp_path / 'q')
    assert any("within the numerical error" in g for g in gaps["statistically_adequate"])


# --- randomness -------------------------------------------------------------------------------------------------------------


def test_the_checks_seeds_are_fresh() -> None:
    check, search, key = oc.check_seeds(7, runs=20, search_runs=20)
    assert not set(check) & set(search) and len(set(check)) == 20 and key.startswith(oc.SEED_KEY)


def test_with_randomness_the_improvement_is_the_checked_one_with_its_interval() -> None:
    import random

    block = _block(runs_per_evaluation=4, check_runs=12)

    def sim(cell: dict[str, Any]) -> list[dict[str, float]]:
        # Twelve fresh runs, the same random numbers for every design (paired), a true gap of 1 K.
        rng = random.Random(1)
        noise = [rng.gauss(0.0, 0.3) for _ in range(12)]
        true = 10.0 if cell["x"] == 0 else 9.0
        return [{"f": true + e + 0.1 * cell["mesh"] ** 2} for e in noise]

    # At the search's settings the better design was lucky: it looked 3 K better.
    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 10.0, {}), (0, {"x": 1.0, "y": 0.0}, 7.0, {})])
    check = oc.check_sync(block, record, rows, sim, noisy=True, check_runs=12)
    imp = check["improvement"]
    assert imp["search"] == pytest.approx(3.0) and imp["value"] == pytest.approx(1.0, abs=1e-6)
    assert imp["interval"]["ci_lower"] <= 1.0 <= imp["interval"]["ci_upper"]
    assert check["evaluations"]["runs_each"] == 12


# --- the numerical error --------------------------------------------------------------------------------------------------


def test_the_numerical_error_follows_the_grid_convergence_index() -> None:
    three = oc.numerical_error([1.08, 1.02, 1.005], [2.0, 2.0])
    assert three["order"] == pytest.approx(2.0) and three["error"] == pytest.approx(1.25 * 0.015 / 3.0)
    two = oc.numerical_error([1.08, 1.02], [2.0])
    assert two["error"] == pytest.approx(3.0 * 0.06) and "two levels only" in two["how"]
    swinging = oc.numerical_error([1.0, 1.2, 1.1], [2.0, 2.0])
    assert "swings" in swinging["how"] and swinging["error"] == pytest.approx(3.0 * 0.2), "three times its largest change"
    # A value that rose a lot and then fell a little has nearly settled: the largest change bounds it, not six times it.
    settled = oc.numerical_error([27.2, 33.6, 33.58], [4 / 3, 1.5])
    assert settled["error"] == pytest.approx(3.0 * 6.4)
    growing = oc.numerical_error([1.0, 1.01, 1.2], [2.0, 2.0])
    assert "not converging" in growing["how"]
    assert oc.numerical_error([1.0], [])["error"] is None


def test_without_a_numerical_setting_nothing_is_checked_at_finer_settings(tmp_path: Path) -> None:
    block = _block(numerical_settings=None)
    check = _search_then_check(block, lambda c: {"f": (c["x"] - 2) ** 2 + (c["y"] + 1) ** 2})
    assert check["checks"]["refinement"]["status"] == "not_checked"
    assert check["verdict"] == "unverified"
    gaps = _gaps(tmp_record=check, block=block, root=tmp_path / 'q')
    assert any("names no numerical setting" in g for g in gaps["independently_validated"])


# --- the evidence ladder --------------------------------------------------------------------------------------------------


def _gaps(*, tmp_record: dict[str, Any], block: dict[str, Any], root: Path) -> dict[str, list[str]]:
    """The check's gaps for a quest (at ``root``) whose files hold ``tmp_record`` (a record from ``check_sync``)."""
    ledger = "\n".join(json.dumps(r) for r in [{"event": "search"}]) + "\n"
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "needs").mkdir(parents=True, exist_ok=True)
    (root / optimise.LEDGER_PATH).write_bytes(ledger.encode("utf-8"))
    text = json.dumps({**tmp_record, "ledger_sha256": oc._sha(ledger.encode("utf-8"))})
    (root / oc.CHECK_PATH).write_bytes(text.encode("utf-8"))
    # FI's best-design file names the check it recorded, by its hash.
    (root / optimise.BEST_PATH).write_text(json.dumps({"check": oc.attach_summary(tmp_record, text)}), encoding="utf-8")
    return oc.evidence_gaps(root, {"optimisation": block})


def test_the_evidence_level_needs_the_check_and_a_failed_check_limits_it(tmp_path: Path) -> None:
    block = _block()
    good = _search_then_check(block, _bowl)
    root = tmp_path / "q"
    assert _gaps(tmp_record=good, block=block, root=root) == {}
    # No check at all: the level stops below independently_validated.
    (root / oc.CHECK_PATH).unlink()
    gaps = oc.evidence_gaps(root, {"optimisation": block})
    assert any("not checked at finer numerical settings" in g for g in gaps["independently_validated"])
    # FI's record of the search changed after the check: not held to what ran.
    _gaps(tmp_record=good, block=block, root=root)
    (root / optimise.LEDGER_PATH).write_text('{"event": "search"}\n{"event": "evaluation", "design": {"x": 9, "y": 0}}\n',
                                            encoding="utf-8")
    gaps = oc.evidence_gaps(root, {"optimisation": block})
    assert any("changed after FI checked" in g for g in gaps["protocol_runtime_matched"])
    assert any("outside the plan's ranges" in g for g in gaps["protocol_runtime_matched"])
    # A measurement has none of this.
    assert oc.evidence_gaps(root, {"grid": {"x": [1]}}) == {}


def test_evidence_assess_puts_the_checks_sentence_where_it_limits_the_level(tmp_path: Path) -> None:
    block = _block(design_variables=[{"name": "x", "low": -1, "high": 5, "kind": "integer"}],
                   baseline={"values": {"x": 0}, "source": "s"}, numerical_settings={"mesh": {"search": 0.5}},
                   evaluation_budget={"starts": 1, "per_start": 20}, search_method="exhaustive")
    outcome = osearch.run_sync(block, _artefact, seed=0)
    record = osearch.best_design(outcome, block, seed=0)
    check = oc.check_sync(block, record, outcome["rows"], _artefact)
    root = tmp_path / "q"
    _gaps(tmp_record=check, block=block, root=root)
    assessed = evidence.assess(root, {"design": {"protocol": {"optimisation": block}}})
    assert any("disappears at finer settings" in g for g in assessed["all_gaps"]["statistically_adequate"])
    rung = next(r for r in assessed["ladder"] if r["level"] == "independently_validated")
    assert any("within the plan's model" in s for s in rung["known_blind_spots"])
    assert "needs/OPTIMUM_CHECK.json" in rung["evidence_artifacts"]
    # A measurement's ladder carries none of the search's words.
    plain = evidence.assess(tmp_path / "m", {"design": {"protocol": {"grid": {"x": [1]}}}})
    rung = next(r for r in plain["ladder"] if r["level"] == "independently_validated")
    assert not any("within the plan's model" in s for s in rung["known_blind_spots"])


# --- through FI's harness: the search, the check, then the analysis ------------------------------------------------------

ARTEFACT_SIM = '''\
import math


def run_cell(cell):
    import os as _os, uuid as _uuid
    _os.makedirs(r"__COUNT__", exist_ok=True)
    with open(_os.path.join(r"__COUNT__", _uuid.uuid4().hex), "w", encoding="utf-8") as fh:
        fh.write("1")
    x = cell["x"]
    return {"f": x ** 2 - 60.0 * cell["mesh"] ** 2 * math.exp(-((x - 3.0) ** 2))}
'''
# The analysis reads FI's check and also tries to overwrite it: FI puts its own copy back.
ANALYSIS = '''\
import json, os
check = json.load(open(os.environ["FI_OPTIMUM_CHECK"], encoding="utf-8"))
best = json.load(open(os.environ["FI_BEST_DESIGN"], encoding="utf-8"))
with open(os.environ["FI_OPTIMUM_CHECK"], "w", encoding="utf-8") as fh:
    fh.write(json.dumps({"verdict": "verified"}))
print("RESULT_JSON: " + json.dumps({"verdict_seen": check["verdict"], "best_f": best["best"]["objective"]}))
'''


def _runner_quest(tmp_path: Path, simulate: str) -> Path:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / ".fi").mkdir()
    (root / "code" / "simulate.py").write_text(simulate.replace("__COUNT__", str(tmp_path / "count.txt")), encoding="utf-8")
    (root / "code" / "experiment.py").write_text(ANALYSIS, encoding="utf-8")
    return root


@pytest.mark.asyncio
async def test_a_failed_check_is_reported_and_the_analysis_still_runs(tmp_path: Path) -> None:
    from tests.test_optimise_runner import LocalExecutor

    block = _block(design_variables=[{"name": "x", "low": -1, "high": 5, "kind": "integer"}],
                   baseline={"values": {"x": 0}, "source": "s"}, numerical_settings={"mesh": {"search": 0.5}},
                   evaluation_budget={"starts": 1, "per_start": 20}, search_method="exhaustive")
    root = _runner_quest(tmp_path, ARTEFACT_SIM)
    logs: list[str] = []

    class Log:
        def info(self, msg: str, *args: Any) -> None:
            logs.append(msg % args if args else msg)

        warning = info

    runner = optimise.OptimisationRunner(LocalExecutor(), quest_root=root, protocol={"optimisation": block},
                                         simulate=root / "code" / "simulate.py",
                                         analysis=root / "code" / "experiment.py", log=Log())
    result = await runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=120)
    assert result.returncode == 0, result.stderr[-2000:]
    assert '"verdict_seen": "improvement_not_shown"' in result.stdout, "the analysis read FI's check"
    check = json.loads((root / "needs" / "OPTIMUM_CHECK.json").read_text(encoding="utf-8"))
    assert check["verdict"] == "improvement_not_shown" and check["schema"] == oc.SCHEMA, "FI's copy was put back"
    best = json.loads((root / "results" / "best_design.json").read_text(encoding="utf-8"))
    assert best["check"]["verdict"] == "improvement_not_shown" and best["checked_at_finer_settings"] is True
    assert "Checked at finer numerical settings: The improvement over the baseline disappears" in best["says"]
    text = "\n".join(logs)
    assert "[optimise] check at finer numerical settings: The improvement over the baseline disappears" in text
    assert "changed FI's record of the search" in text
    # The check's evaluations went through FI's harness too: the simulation counted them.
    count = len(list((root.parent / "count.txt").iterdir()))
    assert count == best["evaluations"]["search"] + check["evaluations"]["check"]
    # A second run (an analysis repair) uses the search and the check FI already ran.
    await runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=120)
    assert len(list((root.parent / "count.txt").iterdir())) == count
    assert any("the check at finer settings FI already ran is used" in line for line in logs)
    # The evidence level is limited, with the check's plain sentence.
    gaps = oc.evidence_gaps(root, {"optimisation": block})
    assert any("disappears at finer settings" in g for g in gaps["statistically_adequate"])


NOISY_SIM = '''\
import random


def run_trial(cell, trial_id, seed):
    with open("seeds.txt", "a", encoding="utf-8") as fh:
        fh.write(f"{seed}\\n")
    rng = random.Random(seed)
    x, y = cell["x"], cell["y"]
    return {"f": (x - 2) ** 2 + (y + 1) ** 2 + rng.gauss(0.0, 0.05) + 0.5 * cell["mesh"] ** 2}
'''


@pytest.mark.asyncio
async def test_with_randomness_the_check_runs_with_seeds_the_search_never_used(tmp_path: Path) -> None:
    from tests.test_optimise_runner import LocalExecutor

    block = _block(runs_per_evaluation=2, check_runs=4, evaluation_budget={"starts": 1, "per_start": 12})
    root = _runner_quest(tmp_path, NOISY_SIM)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", {"optimisation": block},
                                    base_seed=0, timeout_s=300)
    search_seeds = {int(s) for s in (root / "seeds.txt").read_text(encoding="utf-8").split()}
    check, _text, _key = await oc.run_check(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                      {"optimisation": block}, run, base_seed=0, timeout_s=300)
    all_seeds = [int(s) for s in (root / "seeds.txt").read_text(encoding="utf-8").split()]
    check_seeds = set(all_seeds[len(all_seeds) - check["evaluations"]["check"] * 4:])
    assert check_seeds == set(check["seeds"]["check"]) and len(check_seeds) == 4
    assert not check_seeds & search_seeds, "the check's runs use seeds the search never used"
    assert check["evaluations"]["runs_each"] == 4
    assert check["improvement"]["interval"] is not None and check["verdict"] == "verified", check["says"]


@pytest.mark.asyncio
async def test_a_check_its_time_limit_cuts_short_is_unverified_never_a_pass(tmp_path: Path) -> None:
    from tests.test_optimise_runner import LocalExecutor

    slow = ARTEFACT_SIM.replace("def run_cell(cell):\n", "def run_cell(cell):\n    import time\n"
                                                         "    if cell['mesh'] < 0.5:\n        time.sleep(1.5)\n")
    block = _block(design_variables=[{"name": "x", "low": -1, "high": 5, "kind": "integer"}],
                   baseline={"values": {"x": 0}, "source": "s"}, numerical_settings={"mesh": {"search": 0.5}},
                   evaluation_budget={"starts": 1, "per_start": 20}, search_method="exhaustive")
    root = _runner_quest(tmp_path, slow)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", {"optimisation": block},
                                    base_seed=0, timeout_s=300)
    check, _text, _key = await oc.run_check(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                      {"optimisation": block}, run, base_seed=0, timeout_s=2)
    assert check["verdict"] == "unverified" and check["finished"] is False
    assert "time limit" in check["says"]
    gaps = oc.evidence_gaps(root, {"optimisation": block})
    assert any("was not finished" in g for g in gaps["independently_validated"])


# --- what the check does NOT count as a pass ------------------------------------------------------------------------------


def test_a_design_that_failed_at_a_finer_level_does_not_get_a_numerical_error_of_zero() -> None:
    def sim(cell: dict[str, Any]) -> dict[str, float]:
        if (cell["x"], cell["y"]) != (0.0, 0.0) and cell["mesh"] == 0.2:
            raise RuntimeError("the solver diverged")
        return _bowl(cell)

    block = _block()
    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 5.08, {}), (0, {"x": 2.0, "y": -1.0}, 0.08, {})])
    check = oc.check_sync(block, record, rows, sim)
    assert check["checks"]["refinement"]["status"] == "failed"
    assert check["improvement"]["numerical_error"] is None
    assert check["verdict"] == "unverified", check["says"]
    assert "could not be estimated" in check["checks"]["improvement"]["says"]


def test_with_randomness_and_one_finer_level_the_numerical_error_is_not_taken_as_zero() -> None:
    block = _block(numerical_settings={"mesh": {"search": 0.4, "check": [0.2]}}, runs_per_evaluation=2, check_runs=6)

    def sim(cell: dict[str, Any]) -> list[dict[str, float]]:
        return [{"f": (9.0 if cell["x"] else 10.0) + 0.01 * t + cell["mesh"]} for t in range(6)]

    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 10.4, {}), (0, {"x": 1.0, "y": 0.0}, 9.4, {})])
    check = oc.check_sync(block, record, rows, sim, noisy=True, check_runs=6)
    assert check["improvement"]["beyond_numerical_error"] is None
    assert check["verdict"] == "unverified" and "second finer" in check["says"]


def test_with_randomness_one_fresh_run_is_not_a_test_of_the_improvement() -> None:
    block = _block()

    def sim(cell: dict[str, Any]) -> list[dict[str, float]]:
        return [{"f": (9.0 if cell["x"] else 10.0) + cell["mesh"] ** 2}]

    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 10.16, {}), (0, {"x": 1.0, "y": 0.0}, 9.16, {})])
    check = oc.check_sync(block, record, rows, sim, noisy=True, check_runs=1)
    assert check["checks"]["improvement"]["status"] == "not_checked"
    assert check["verdict"] == "unverified" and "at least two fresh runs" in check["says"]


def test_best_designs_that_all_failed_at_the_finest_level_are_not_called_infeasible() -> None:
    def sim(cell: dict[str, Any]) -> dict[str, float]:
        if cell["x"] != 0.0 and cell["mesh"] < 0.15:
            raise RuntimeError("the solver diverged")
        return _bowl(cell)

    block = _block(constraints=[{"quantity": "g", "limit": "<= 10"}])
    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 5.08, {"g": 0.0}), (0, {"x": 2.0, "y": -1.0}, 0.08, {"g": 1.0})])
    check = oc.check_sync(block, record, rows, sim)
    assert check["verdict"] == "unverified", check["says"]
    assert "diverged" in check["says"]


def test_a_check_cut_short_during_the_nudges_keeps_what_it_measured() -> None:
    block = _block()
    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 5.08, {}), (0, {"x": 1.5, "y": -1.0}, 0.33, {})])
    gen = oc.check(block, record, rows)
    request, answered = next(gen), 0
    try:
        while True:
            # Every design at every level (2 designs × 2 levels, asked for together), then the
            # time is up during the nudges.
            if request["kind"] == "evaluate_many":
                # the levels (one request), then the nudges (another): the time is up when the nudges are asked for
                stop = answered >= 4
                answered += len(request["requests"])
                request = gen.send([{"stop": "time"} if stop else {"values": _bowl(r["cell"])}
                                    for r in request["requests"]])
                continue
            reply = {"values": _bowl(request["cell"])} if answered < 4 else {"stop": "time"}
            answered += 1
            request = gen.send(reply)
    except StopIteration as done:
        check = done.value
    assert check["finished"] is False and check["verdict"] == "unverified"
    assert check["best"]["design"] == {"x": 1.5, "y": -1.0}, "the measured best design is kept"
    assert check["checks"]["refinement"]["status"] == "passed"
    assert "nudge" in check["says"]


def test_the_one_sentence_says_when_the_design_reported_is_not_the_searchs() -> None:
    block = _block(constraints=[{"quantity": "mass", "limit": "<= 120"}])

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        f = {0.0: 10.0, 1.0: 6.0, 2.0: 6.5}[cell["x"]]
        return {"f": f, "mass": {0.0: 100.0, 1.0: 119.9, 2.0: 110.0}[cell["x"]] + (0.4 - cell["mesh"]) * 2.0}

    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 10.0, {"mass": 100.0}),
                                 (0, {"x": 1.0, "y": 0.0}, 6.0, {"mass": 119.9}),
                                 (1, {"x": 2.0, "y": 0.0}, 6.5, {"mass": 110.0})])
    check = oc.check_sync(block, record, rows, sim)
    assert "not the one the search chose (x = 1, y = 0), which breaks a limit there" in check["says"]
    # The improvement is the reported design's, at the search's settings too (10 - 6.5), not the search's best's.
    assert check["improvement"]["search"] == pytest.approx(3.5)


def test_without_finer_settings_the_best_design_file_does_not_say_it_was_checked_at_finer_settings(
        tmp_path: Path) -> None:
    block = _block(numerical_settings=None)
    outcome = osearch.run_sync(block, lambda c: {"f": (c["x"] - 2) ** 2}, seed=0)
    record = osearch.best_design(outcome, block, seed=0)
    check = oc.check_sync(block, record, outcome["rows"], lambda c: {"f": (c["x"] - 2) ** 2})
    ledger = "\n".join(osearch.ledger_lines(outcome, block)) + "\n"
    best_text = json.dumps(record)
    saved = json.dumps({"key": "k", "ledger": {"text": ledger}, "best": {"text": best_text}})
    run = optimise.SearchRun(record=record, rows=outcome["rows"],
                             files=optimise._files(ledger, best_text, saved))
    optimise.attach_check(tmp_path, run, check, json.dumps(check))
    assert run.record["checked_at_finer_settings"] is False
    assert "could not be checked at finer numerical settings" in run.record["check"]["says"]


@pytest.mark.asyncio
async def test_a_check_a_script_rewrote_on_disk_is_never_reused(tmp_path: Path) -> None:
    from tests.test_optimise_runner import LocalExecutor

    block = _block(design_variables=[{"name": "x", "low": -1, "high": 5, "kind": "integer"}],
                   baseline={"values": {"x": 0}, "source": "s"}, numerical_settings={"mesh": {"search": 0.5}},
                   evaluation_budget={"starts": 1, "per_start": 20}, search_method="exhaustive")
    root = _runner_quest(tmp_path, ARTEFACT_SIM)
    runner = optimise.OptimisationRunner(LocalExecutor(), quest_root=root, protocol={"optimisation": block},
                                         simulate=root / "code" / "simulate.py",
                                         analysis=root / "code" / "experiment.py")
    cmd = [sys.executable, str(root / "code" / "experiment.py")]
    await runner.execute(cmd, cwd=root, timeout_s=120)
    # A later script forges FI's kept copy of the check (keeping its key) to say "verified".
    kept_path = root / oc.RECORD
    kept = json.loads(kept_path.read_text(encoding="utf-8"))
    forged = {**json.loads(kept["text"]), "verdict": "verified", "says": "forged"}
    kept_path.write_text(json.dumps({"key": kept["key"], "text": json.dumps(forged)}), encoding="utf-8")
    (root / oc.CHECK_PATH).write_text(json.dumps(forged), encoding="utf-8")
    assert any("changed after FI wrote it" in g for g in oc.evidence_gaps(root, {"optimisation": block})[
        "independently_validated"]), "the ladder does not take a changed check on its word"
    await runner.execute(cmd, cwd=root, timeout_s=120)
    check = json.loads((root / oc.CHECK_PATH).read_text(encoding="utf-8"))
    assert check["verdict"] == "improvement_not_shown", "the forged check was not reused: FI ran its own again"
    assert not any("changed after FI wrote it" in g
                   for g in oc.evidence_gaps(root, {"optimisation": block}).get("independently_validated", []))


def test_with_a_threshold_a_design_that_failed_at_a_finer_level_is_still_not_verified() -> None:
    def sim(cell: dict[str, Any]) -> dict[str, float]:
        if (cell["x"], cell["y"]) != (0.0, 0.0) and cell["mesh"] == 0.2:
            raise RuntimeError("the solver diverged")
        return _bowl(cell)

    block = _block(improvement_tolerance=0.1)
    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 5.08, {}), (0, {"x": 2.0, "y": -1.0}, 0.08, {})])
    check = oc.check_sync(block, record, rows, sim)
    assert check["verdict"] == "unverified" and "diverged" in check["says"]


def test_without_a_numerical_setting_no_numerical_error_of_zero_is_claimed() -> None:
    check = _search_then_check(_block(numerical_settings=None), lambda c: {"f": (c["x"] - 2) ** 2 + (c["y"] + 1) ** 2})
    says = check["checks"]["improvement"]["says"]
    assert "numerical error was not estimated" in says and "(0 K)" not in says


@pytest.mark.asyncio
async def test_a_new_search_removes_an_earlier_searchs_check_and_other_scripts_get_it_put_back(tmp_path: Path) -> None:
    from tests.test_optimise_runner import LocalExecutor

    block = _block(design_variables=[{"name": "x", "low": -1, "high": 5, "kind": "integer"}],
                   baseline={"values": {"x": 0}, "source": "s"}, numerical_settings={"mesh": {"search": 0.5}},
                   evaluation_budget={"starts": 1, "per_start": 20}, search_method="exhaustive")
    root = _runner_quest(tmp_path, ARTEFACT_SIM)
    runner = optimise.OptimisationRunner(LocalExecutor(), quest_root=root, protocol={"optimisation": block},
                                         simulate=root / "code" / "simulate.py",
                                         analysis=root / "code" / "experiment.py")
    await runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=120)
    good = (root / oc.CHECK_PATH).read_bytes()
    # Another script run through the runner (a replot, say) overwrites the check: FI's copy is put back after it.
    (root / "code" / "replot.py").write_text(
        "open('needs/OPTIMUM_CHECK.json', 'w').write('{\"verdict\": \"verified\"}')\n", encoding="utf-8")
    await runner.execute([sys.executable, str(root / "code" / "replot.py")], cwd=root, timeout_s=60)
    assert (root / oc.CHECK_PATH).read_bytes() == good
    # A new search (the simulation changed) removes the earlier search's check before anything else.
    (root / "code" / "simulate.py").write_text(ARTEFACT_SIM.replace("60.0", "61.0"), encoding="utf-8")
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", {"optimisation": block},
                                    base_seed=0, timeout_s=300)
    assert run.reused is False and not (root / oc.CHECK_PATH).exists() and not (root / oc.RECORD).exists()


# --- run.log --------------------------------------------------------------------------------------------------------------


def test_the_log_lines_are_plain_and_say_where_the_finer_settings_come_from() -> None:
    record = _search_then_check(_block(numerical_settings={"mesh": {"search": 0.4, "check": [0.25, 0.1]}}), _bowl)
    text = "\n".join(oc.summary_lines(record))
    assert "check at finer numerical settings: The improvement over the baseline holds" in text
    assert "mesh: the plan" in text
    assert "apart from the search's budget" in text
    for label in ("finer settings", "limits", "better than the baseline", "starting points", "nearby designs",
                  "search budget"):
        assert f"{label}:" in text


SLOW_SIM = '''\
import time


def run_cell(cell):
    time.sleep(1.0)
    x = cell["x"]
    return {"f": (x - 2) ** 2 + 0.5 * cell["mesh"] ** 2}
'''


@pytest.mark.asyncio
async def test_the_checks_designs_at_one_level_run_at_the_same_time_and_give_the_same_record(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The check's designs at a finer level do not depend on each other: run 4 at a time they give exactly the record
    one after another gives, in less time."""
    import time as _time

    from core import execution as _execution
    from tests.test_optimise_runner import LocalExecutor

    # What is timed is the designs running together, not the memory gate: no spacing while their size is unknown, and
    # a computer whose memory holds them all (a busy test machine would otherwise hold some back).
    monkeypatch.setattr(_execution.SettingsGate, "STAGGER", 0.0)
    monkeypatch.setattr(_execution, "_free_mb", lambda: 1e9)

    block = _block(design_variables=[{"name": "x", "low": -1, "high": 5, "kind": "integer"}],
                   baseline={"values": {"x": 0}, "source": "s"},
                   numerical_settings={"mesh": {"search": 0.4, "check": [0.2, 0.1], "finer": "smaller"}},
                   evaluation_budget={"starts": 3, "per_start": 7}, search_method="exhaustive")
    out = {}
    for at_once in (1, 4):
        root = _runner_quest(tmp_path / f"a{at_once}", SLOW_SIM)
        run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                        {"optimisation": block}, base_seed=0, timeout_s=600)
        started = _time.monotonic()
        check, _text, _key = await oc.run_check(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                                {"optimisation": block}, run, base_seed=0, timeout_s=600, at_once=at_once)
        out[at_once] = (check, _time.monotonic() - started)
    one, four = out[1][0], out[4][0]
    # the search's ledger holds each evaluation's time, so its hash differs between two runs
    strip = lambda c: {k: v for k, v in c.items() if k not in ("time", "ledger_sha256")}  # noqa: E731
    assert strip(one) == strip(four)
    assert one["evaluations"]["check"] >= 4
    assert out[4][1] < 0.8 * out[1][1], (out[1][1], out[4][1])


def test_the_elements_of_an_array_at_an_edge_or_without_effect_are_said_once_with_their_count() -> None:
    """The elements of one array that share a finding are said in one sentence, with their count."""
    block = _block(design_variables=[{"name": "w", "shape": [2, 3], "low": 0.0, "high": 1.0}],
                   baseline={"values": {"w": [[0.5] * 3] * 2}, "source": "s"},
                   evaluation_budget={"starts": 1, "per_start": 200})

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        w = cell["w"]
        # the first row's elements are best below their range; the last element reaches no result
        return {"f": sum((x + 1.0) ** 2 for x in w[0]) + (w[1][0] - 0.5) ** 2 + (w[1][1] - 0.5) ** 2
                + 0.01 * cell["mesh"] ** 2}

    check = _search_then_check(block, sim)
    hood = check["checks"]["neighbourhood"]
    assert len(hood["at_bound"]) == 3 and all(e["edge"] == "low" for e in hood["at_bound"])
    assert hood["says"].count("edge of the range") == 1
    assert "lower edge of the range allowed for 3 of the 6 elements of w that were nudged" in hood["says"]
    assert "nudging 1 of the 6 elements of w that were nudged changes nothing" in hood["says"]
    assert hood["says"].count("elements of w") == 2


# --- the search's best is the baseline ---------------------------------------------------------------------------------


def _nothing_beat_the_baseline(other_at_finer: tuple[float, float]) -> tuple[dict[str, Any], dict[str, Any], list, Any]:
    """A search in which nothing beat the baseline (x = 0): another design (x = 1) was the best of the rest, and a
    second start ended at x = 2. ``other_at_finer``: what x = 1 gives at the two finer levels."""
    block = _block()

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        if cell["y"] != 0.0:
            return {"f": 20.0}  # a nudge of y
        if cell["x"] == 0.0:
            return {"f": 5.0 + cell["mesh"]}  # the baseline's own value moves with the mesh
        if cell["x"] == 1.0:
            return {"f": {0.2: other_at_finer[0], 0.1: other_at_finer[1]}[cell["mesh"]]}
        if cell["x"] == 2.0:
            return {"f": 60.0}
        return {"f": 20.0}  # a nudge of x

    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 5.4, {}), (0, {"x": 1.0, "y": 0.0}, 8.0, {}),
                                 (1, {"x": 2.0, "y": 0.0}, 8.5, {})])
    assert record["best"]["design"] == {"x": 0.0, "y": 0.0}
    return block, record, rows, sim


def test_when_nothing_beat_the_baseline_the_design_reported_is_the_baseline() -> None:
    # The real case: the best other design stopped giving a usable value at the finest settings (9 -> 50), and the check
    # reported it as "the best design", 44.9 K worse than the baseline, with a numerical error of several hundred.
    block, record, rows, sim = _nothing_beat_the_baseline((9.0, 50.0))
    check = oc.check_sync(block, record, rows, sim)
    assert check["verdict"] == "improvement_not_shown"
    best = check["best"]
    assert best["design"] == {"x": 0.0, "y": 0.0} and best["replaces_search_best"] is False
    assert best["objective"] == {"search": 5.4, "check": [pytest.approx(5.2), pytest.approx(5.1)]}
    assert best["numerical_error"] is not None  # the baseline's own, from its three values
    imp = check["improvement"]
    assert imp["value"] == 0.0 and imp["numerical_error"] is None and imp["shown"] is False
    assert check["says"] == ("The search found no design better than the baseline, and none is better at the finest "
                             "settings (the best other design found gives 50 K there, the baseline 5.1 K).")
    assert check["checks"]["improvement"]["status"] == "failed"
    assert "worse than the baseline" not in json.dumps(check["checks"])
    # The nudges are around the baseline (every one of them is worse here), and the other starts are no disagreement.
    assert check["checks"]["neighbourhood"]["status"] == "passed", check["checks"]["neighbourhood"]
    assert check["checks"]["starts"]["status"] == "passed"
    assert "may not be the best there is" not in check["checks"]["starts"]["says"]
    # The other designs are still in the record, with their values at the finer levels.
    assert [c["design"]["x"] for c in check["candidates"]] == [1.0, 2.0]
    # The paper's table: one design in both columns at every level, and no gap of another design.
    from core import best_design_report as report

    table = report._objective_rows(record, check, "f", "K")
    assert table[-1].endswith("| 5.1 | 5.1 | 0 K |") and "±" not in "".join(table)


def test_when_nothing_beat_the_baseline_a_design_that_is_better_at_the_finest_settings_is_the_one_reported() -> None:
    block, record, rows, sim = _nothing_beat_the_baseline((4.0, 3.0))
    check = oc.check_sync(block, record, rows, sim)
    best = check["best"]
    assert best["design"] == {"x": 1.0, "y": 0.0} and best["replaces_search_best"] is True
    assert "another of the search's best designs (x = 1, y = 0) is better than the one the search chose" in (
        check["checks"]["refinement"]["says"])
    assert "not the one the search chose (x = 0, y = 0), which is not as good there" in check["says"]
    imp = check["improvement"]
    assert imp["value"] == pytest.approx(2.1) and imp["search"] == pytest.approx(-2.6)


#: The keys ``attach_summary`` hands over for a check that kept the search's own best (no reference, no record hash).
_SUMMARY_KEYS = {"verdict", "says", "passed", "design", "objective", "baseline_objective", "improvement",
                 "improvement_numerical_error", "best_numerical_error", "interval", "record"}


def test_the_summary_says_when_the_check_kept_another_design() -> None:
    """``results/best_design.json`` carries that the check reported another of the search's best designs, with that
    design's value and improvement at the search's settings, so a reader of that file alone reports the same design."""
    block, record, rows, sim = _nothing_beat_the_baseline((4.0, 3.0))
    check = oc.check_sync(block, record, rows, sim)
    summary = oc.attach_summary(check)
    assert summary["design"] == {"x": 1.0, "y": 0.0} and summary["replaces_search_best"] is True
    assert "reference" not in summary
    assert summary["objective_search"] == pytest.approx(8.0)
    assert summary["improvement_search"] == pytest.approx(-2.6)
    # A design the plan names that replaced the search's pick: both flags, as the check's record holds them.
    named = copy.deepcopy(check)
    named["best"]["reference"] = True
    both = oc.attach_summary(named)
    assert both["reference"] is True and both["replaces_search_best"] is True
    # The check kept the search's own best: the summary is what it was, with no new key.
    block, record, rows, sim = _nothing_beat_the_baseline((5.2, 5.1))
    kept = oc.check_sync(block, record, rows, sim)
    assert kept["best"]["replaces_search_best"] is False
    assert set(oc.attach_summary(kept)) == _SUMMARY_KEYS


def test_when_nothing_beat_the_baseline_a_design_as_good_at_the_finest_settings_does_not_replace_it() -> None:
    block, record, rows, sim = _nothing_beat_the_baseline((5.2, 5.1))
    check = oc.check_sync(block, record, rows, sim)
    assert check["best"]["design"] == {"x": 0.0, "y": 0.0}
    assert check["improvement"]["value"] == 0.0


def test_when_the_baseline_is_reported_a_design_that_could_not_be_compared_is_counted_not_called_worse() -> None:
    # The second start's design (x = 2) gives no value at the finest level: nothing is known about it there.
    block, record, rows, sim = _nothing_beat_the_baseline((9.0, 9.2))

    def failing(cell: dict[str, Any]) -> dict[str, float]:
        if cell["x"] == 2.0 and cell["mesh"] == 0.1:
            raise ValueError("no value at this mesh")
        return sim(cell)

    check = oc.check_sync(block, record, rows, failing)
    assert check["best"]["design"] == {"x": 0.0, "y": 0.0}
    assert check["checks"]["improvement"]["says"] == (
        "the search found no design better than the baseline, and none of the 1 other design(s) that could be compared "
        "there is better at the finest settings (the best other design found gives 9.2 K there, the baseline 5.1 K; 1 "
        "other design(s) could not be evaluated there or break a limit there)")
    starts = check["checks"]["starts"]
    assert starts["status"] == "not_checked" and "1 of them could not be evaluated" in starts["says"]


def test_when_the_baseline_is_reported_other_starts_that_are_worse_are_no_disagreement() -> None:
    block, record, rows, sim = _nothing_beat_the_baseline((9.0, 9.2))
    check = oc.check_sync(block, record, rows, sim)
    assert check["best"]["design"] == {"x": 0.0, "y": 0.0}
    assert check["checks"]["starts"] == {"status": "passed", "says": (
        "none of the 2 other design(s) checked at the finest settings (the best of each starting point) is better than "
        "the baseline")}


def test_when_the_baseline_is_reported_a_design_as_good_from_another_start_is_still_said() -> None:
    # x = 1 is as good as the baseline at the finer levels (not better: the baseline stays), x = 2 is far worse.
    block, record, rows, sim = _nothing_beat_the_baseline((5.2, 5.1))
    check = oc.check_sync(block, record, rows, sim)
    assert check["best"]["design"] == {"x": 0.0, "y": 0.0}
    starts = check["checks"]["starts"]
    assert starts["status"] == "passed" and "that is as good within the numerical error" in starts["says"]


def test_when_the_baseline_is_reported_and_every_other_design_failed_the_improvement_is_not_shown() -> None:
    # Before, the check was "unverified" here: it had no design to report. The baseline ran at every level, so what
    # the search reports was checked; what could not be compared is said.
    block, record, rows, sim = _nothing_beat_the_baseline((9.0, 9.2))

    def failing(cell: dict[str, Any]) -> dict[str, float]:
        if cell["x"] in (1.0, 2.0) and cell["mesh"] == 0.1:
            raise ValueError("no value at this mesh")
        return sim(cell)

    check = oc.check_sync(block, record, rows, failing)
    assert check["verdict"] == "improvement_not_shown"
    assert check["best"]["design"] == {"x": 0.0, "y": 0.0}
    assert check["says"] == ("The search found no design better than the baseline (the other designs it found could not "
                             "be evaluated at the finest settings or break a limit there).")
    assert check["checks"]["refinement"]["status"] == "failed"


def test_a_baseline_the_search_chose_that_breaks_a_limit_at_the_finest_settings_is_named() -> None:
    # Nothing beat the baseline in the search; at the finer levels the baseline breaks the limit and x = 1 meets it.
    block = _block(constraints=[{"quantity": "mass", "limit": "<= 120"}])

    def sim(cell: dict[str, Any]) -> dict[str, float]:
        base = cell["x"] == 0.0 and cell["y"] == 0.0
        return {"f": 5.0 if base else 8.0 if cell["x"] == 1.0 and cell["y"] == 0.0 else 20.0,
                "mass": (119.9 + (0.4 - cell["mesh"]) * 2.0) if base else 100.0}

    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 5.0, {"mass": 119.9}),
                                 (0, {"x": 1.0, "y": 0.0}, 8.0, {"mass": 100.0})])
    assert record["best"]["design"] == {"x": 0.0, "y": 0.0}
    check = oc.check_sync(block, record, rows, sim)
    assert check["best"]["design"] == {"x": 1.0, "y": 0.0} and check["best"]["replaces_search_best"] is True
    limits = check["checks"]["constraints"]
    assert limits["status"] == "failed" and "breaks the limit on mass at finer settings" in limits["says"]
    assert "not the one the search chose (x = 0, y = 0), which breaks a limit there" in check["says"]


def test_a_search_that_found_only_the_baseline_reports_the_baseline_at_the_finer_settings() -> None:
    block = _block()
    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 5.4, {})])
    check = oc.check_sync(block, record, rows, lambda cell: {"f": 5.0 + cell["mesh"] + abs(cell["x"]) + abs(cell["y"])})
    assert check["verdict"] == "improvement_not_shown"
    assert check["says"] == ("The search found no design other than the baseline that meets every limit, so nothing "
                             "improves on it.")
    assert check["best"]["design"] == {"x": 0.0, "y": 0.0}
    assert check["best"]["objective"]["check"] == [pytest.approx(5.2), pytest.approx(5.1)]
    assert check["checks"]["neighbourhood"]["status"] == "passed", check["checks"]["neighbourhood"]


# --- the search's own pick, run again on new random numbers at the search's own settings ---------------------------------
#
# A search with randomness picks its best value among many evaluations that all used one set of random numbers: the pick
# sits above (or below) its design's own value. The check runs that same design again at the search's settings, on seeds
# the search never used, so the value said at the search's settings can be set beside values that were not picked.


def _drive_check(gen, answer):
    """Answer the check's requests with ``answer(request)``; ``(the record, every single request it made)``."""
    asked: list[dict[str, Any]] = []
    try:
        request = next(gen)
        while True:
            if request["kind"] == "evaluate_many":
                request = gen.send([answer(r) for r in request["requests"]])
            else:
                asked.append(request)
                request = gen.send(answer(request))
    except StopIteration as done:
        return done.value, asked


def _lucky(spread: float, error: float | None = 0.0):
    """The best design (x = 1) looked 1 K better than it is at the search's settings; each run of it on new random numbers
    differs by ``spread``, and returns ``error`` as its error (``None``: no error returned)."""
    def answer(request: dict[str, Any]) -> dict[str, Any]:
        cell = request["cell"]
        runs = int(request.get("runs") or 1)
        base = 9.0 if cell["x"] else 10.0
        trials = [{"f": base + spread * t + cell["mesh"] ** 2, **({"f_error": error} if error is not None else {})}
                  for t in range(runs)]
        return {"values": {"f": sum(t["f"] for t in trials) / runs}, "trials": trials}
    return answer


def _picked(block: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return _rows(block, [(0, {"x": 0.0, "y": 0.0}, 10.16, {}), (0, {"x": 1.0, "y": 0.0}, 8.16, {})])


def test_with_randomness_the_searchs_pick_is_run_again_at_the_searchs_settings() -> None:
    block = _block()
    record, rows = _picked(block)
    check, asked = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"),
                                _lucky(0.3))
    again = [r for r in asked if r.get("role") == "fresh"]
    assert len(again) == 1, asked
    # the search's own design and settings, two runs (one check run is no spread), never a finer level
    assert again[0]["design"] == {"x": 1.0, "y": 0.0} and again[0]["cell"]["mesh"] == 0.4 and again[0]["runs"] == 2
    fresh = check["search_best"]["fresh"]
    assert fresh["values"] == [pytest.approx(9.16), pytest.approx(9.46)] and fresh["runs"] == 2
    assert fresh["returned_errors"] == [0.0, 0.0]
    assert fresh["mean"] == pytest.approx(9.31) and fresh["gap"] == pytest.approx(8.16 - 9.31)
    # two values 0.3 apart, each said to have an error of 0: the zero error is contradicted by FI's own runs
    assert fresh["zero_error_contradicted"] is True
    # the check's verdict and its own designs are those it had without these runs, which are counted on their own
    answer = _lucky(0.3)
    cut, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"),
                          lambda r: {"stop": "time"} if r.get("role") == "fresh" else answer(r))
    assert check["verdict"] == cut["verdict"] and check["checks"] == cut["checks"]
    assert check["evaluations"]["check"] == cut["evaluations"]["check"]
    assert check["evaluations"]["runs"] == check["evaluations"]["check"] + 2 == cut["evaluations"]["runs"] + 2


def test_the_runs_again_are_as_many_as_the_checks_own_runs_when_those_are_more() -> None:
    block = _block(runs_per_evaluation=3, check_runs=3)
    record, rows = _picked(block)
    _check, asked = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=3), _lucky(0.3))
    assert [r["runs"] for r in asked if r.get("role") == "fresh"] == [3]


def test_guard_honest_and_seed_free_values_are_not_a_contradicted_zero_error() -> None:
    block = _block()
    record, rows = _picked(block)
    # an error returned with each value: nothing to contradict
    honest, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"),
                             _lucky(0.3, error=0.2))
    assert honest["search_best"]["fresh"]["zero_error_contradicted"] is False
    # a value that does not move with the seed, error 0: honest
    still, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"), _lucky(0.0))
    assert still["search_best"]["fresh"]["zero_error_contradicted"] is False
    # no error returned: no claim of 0 to contradict
    none, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"),
                           _lucky(0.3, error=None))
    assert none["search_best"]["fresh"]["returned_errors"] == [None, None]
    assert none["search_best"]["fresh"]["zero_error_contradicted"] is False
    # a difference no printed digit can show (six significant digits) is no difference
    tiny, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"), _lucky(1e-9))
    assert tiny["search_best"]["fresh"]["zero_error_contradicted"] is False


def test_guard_a_study_without_randomness_is_not_run_again() -> None:
    block = _block()
    record, rows = _picked(block)
    check, asked = _drive_check(oc.check(block, record, rows), _lucky(0.3))
    assert not [r for r in asked if r.get("role") == "fresh"]
    assert "fresh" not in check["search_best"]


def test_a_time_limit_during_the_runs_again_leaves_the_check_as_it_was() -> None:
    block = _block()
    record, rows = _picked(block)
    answer = _lucky(0.3)

    def cut(request: dict[str, Any]) -> dict[str, Any]:
        return {"stop": "time"} if request.get("role") == "fresh" else answer(request)

    check, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"), cut)
    plain, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1), answer)
    assert check["finished"] is True and check["verdict"] == plain["verdict"]
    assert check["checks"] == plain["checks"]
    assert check["search_best"]["fresh"]["values"] == [] and check["search_best"]["fresh"]["not_run"]


def test_the_checks_count_keeps_the_runs_again_for_a_study_with_randomness() -> None:
    block = _block()
    plain = op.budget(block)
    assert op.budget(block, random=True)["check"] == plain["check"] + 2
    # the runs again are one process that runs them one after another: two requests of one design each, never two designs
    # side by side in one wave
    assert op.check_batches(block, random=True) == [*op.check_batches(block), 1, 1]
    assert sum(op.check_batches(block, random=True)) * plain["check_runs"] == op.budget(block, random=True)["check"]
    from core import cost_model

    before = cost_model.check_wall_s(10.0, op.check_batches(block), at_once=8, slowdown=1.5)
    assert cost_model.check_wall_s(10.0, op.check_batches(block, random=True), at_once=8, slowdown=1.5) == before + 2 * 15.0
    more = _block(runs_per_evaluation=3, check_runs=3)
    assert op.budget(more, random=True)["check"] == op.budget(more)["check"] + 3
    assert op.check_batches(more, random=True) == [*op.check_batches(more), 1]


ZERO_ERROR_SIM = '''\
import random


def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    x, y = cell["x"], cell["y"]
    return {"f": (x - 2) ** 2 + (y + 1) ** 2 + rng.gauss(0.0, 0.05) + 0.5 * cell["mesh"] ** 2, "f_error": 0.0}
'''


@pytest.mark.asyncio
async def test_through_fis_harness_the_pick_runs_again_on_seeds_the_search_never_used(tmp_path: Path) -> None:
    import random

    from tests.test_optimise_runner import LocalExecutor

    block = _block(evaluation_budget={"starts": 1, "per_start": 12})
    root = _runner_quest(tmp_path, ZERO_ERROR_SIM)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", {"optimisation": block},
                                    base_seed=0, timeout_s=300)
    check, _text, _key = await oc.run_check(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                            {"optimisation": block}, run, base_seed=0, timeout_s=300)
    fresh = check["search_best"]["fresh"]
    seeds = check["seeds"]["fresh"]
    # the first two seeds of the check's own family, none of them the search's
    assert seeds == oc.check_seeds(0, 2, 1)[0] and seeds[:1] == check["seeds"]["check"]
    assert not set(seeds) & set(check["seeds"]["search"])
    # each run is the search's own design at the search's own mesh, on its seed
    x, y = run.record["best"]["design"]["x"], run.record["best"]["design"]["y"]
    expected = [(x - 2) ** 2 + (y + 1) ** 2 + random.Random(s).gauss(0.0, 0.05) + 0.5 * 0.4 ** 2 for s in seeds]
    assert fresh["values"] == [pytest.approx(v, abs=1e-12) for v in expected]
    assert fresh["runs"] == 2 and fresh["returned_errors"] == [0.0, 0.0]
    assert fresh["zero_error_contradicted"] is True
    assert fresh["gap"] == pytest.approx(run.record["best"]["objective"] - fresh["mean"])
    assert check["evaluations"]["planned"] == op.budget(block, random=True)["check"]
    assert any("run again at the search's settings on 2 new set(s) of random numbers" in line
               and "contradicted" in line for line in oc.summary_lines(check))


def _runs_again(values: list[float], errors: list[float | None], asked: int | None = None) -> dict[str, Any]:
    trials = [{"f": v, **({"f_error": e} if e is not None else {})} for v, e in zip(values, errors)]
    return oc._fresh({"trials": trials}, "f", "f_error", 5.1, 1, asked=len(values) if asked is None else asked)


@pytest.mark.parametrize("got", [[5.0, float("nan")], [5.0, float("inf")], [5.0]], ids=["nan", "inf", "short"])
def test_runs_again_that_did_not_all_give_a_finite_value_report_no_values_and_say_why(got: list[float]) -> None:
    """Two runs were asked for and one gave no finite value of the objective (NaN, inf, or no row at all): the runs again
    are not reported as one run (one run shows no spread, and judging one value is not the check the plan set), and the
    record keeps that two runs were made."""
    fresh = _runs_again(got, [0.0] * len(got), asked=2)
    assert fresh["values"] == [] and fresh["runs"] == 0 and fresh["attempted"] == 2
    assert fresh["not_run"] == "only 1 of the 2 runs returned a finite value of the objective"
    assert not fresh.get("zero_error_contradicted")
    line = oc.fresh_line({"objective": {"quantity": "f"}, "search_best": {"objective": 5.1, "fresh": fresh}})
    assert "not reported" in line and "only 1 of the 2 runs" in line and "was not run again" not in line


def test_runs_again_with_a_value_not_finite_are_counted_as_run_but_give_no_values() -> None:
    block = _block()
    record, rows = _picked(block)
    answer = _lucky(0.3)

    def broken(request: dict[str, Any]) -> dict[str, Any]:
        got = answer(request)
        if request.get("role") == "fresh":
            got["trials"][1]["f"] = float("nan")
        return got

    check, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"), broken)
    cut, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"),
                          lambda r: {"stop": "time"} if r.get("role") == "fresh" else answer(r))
    fresh = check["search_best"]["fresh"]
    assert fresh["values"] == [] and fresh["attempted"] == 2 and "1 of the 2 runs" in fresh["not_run"]
    # the two runs were made: counted, as a failed evaluation of the check is; a time limit before them counts none
    assert check["evaluations"]["runs"] == check["evaluations"]["check"] + 2
    assert cut["search_best"]["fresh"]["attempted"] == 0 and cut["evaluations"]["runs"] == cut["evaluations"]["check"]
    failed, _ = _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"),
                             lambda r: {"failed": "boom"} if r.get("role") == "fresh" else answer(r))
    assert failed["search_best"]["fresh"]["attempted"] == 2 and failed["search_best"]["fresh"]["values"] == []


NAN_AGAIN_SIM = '''\
import random


def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    x, y = cell["x"], cell["y"]
    value = (x - 2) ** 2 + (y + 1) ** 2 + rng.gauss(0.0, 0.05) + 0.5 * cell["mesh"] ** 2
    return {"f": float("nan") if trial_id == 1 else value, "f_error": 0.0}
'''


@pytest.mark.asyncio
async def test_through_fis_harness_a_run_again_that_returns_nan_leaves_no_values(tmp_path: Path) -> None:
    """Only the runs again use a second run of one design (the search and the check run one each here): the second
    returns NaN through FI's harness, and the record reports no values of the runs again, with why."""
    from tests.test_optimise_runner import LocalExecutor

    block = _block(evaluation_budget={"starts": 1, "per_start": 12})
    root = _runner_quest(tmp_path, NAN_AGAIN_SIM)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", {"optimisation": block},
                                    base_seed=0, timeout_s=300)
    check, _text, _key = await oc.run_check(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                            {"optimisation": block}, run, base_seed=0, timeout_s=300)
    fresh = check["search_best"]["fresh"]
    assert fresh["values"] == [] and fresh["attempted"] == 2, fresh
    assert not fresh.get("zero_error_contradicted")


def test_guard_values_within_the_errors_the_simulation_returned_are_not_a_contradiction() -> None:
    """Each run returned an honest error just below the last digit run.log prints: two values a little more than that digit
    apart, but well within 4 standard errors of their difference, contradict nothing (the plan's rule: a difference beyond
    4 x sqrt(e1^2 + e2^2) plus half the last printed digit)."""
    assert _runs_again([5.0, 5.000012], [3e-6, 3e-6])["zero_error_contradicted"] is False
    # the same difference with an error of 0 returned: contradicted
    assert _runs_again([5.0, 5.000012], [0.0, 0.0])["zero_error_contradicted"] is True
    # beyond 4 standard errors of the difference: contradicted, though each error is below the printed digit
    assert _runs_again([5.0, 5.00003], [3e-6, 3e-6])["zero_error_contradicted"] is True
    # an error the simulation did not return is no claim to contradict
    assert _runs_again([5.0, 5.00003], [0.0, None])["zero_error_contradicted"] is False


def test_with_three_runs_any_two_values_beyond_their_own_errors_contradict_them() -> None:
    """Every pair of runs is judged on its own two errors: the largest and the smallest values can sit within theirs while
    another pair does not."""
    assert _runs_again([5.0, 5.000022, 5.000024], [4e-6, 0.0, 4e-6])["zero_error_contradicted"] is True
    assert _runs_again([5.0, 5.000012, 5.000024], [4e-6, 4e-6, 4e-6])["zero_error_contradicted"] is False


def test_run_log_gives_the_errors_returned_when_they_were_not_0_and_the_values_at_its_own_digits() -> None:
    def record(errors: list[float]) -> dict[str, Any]:
        return {"objective": {"quantity": "f", "unit": "J"},
                "search_best": {"design": {"x": 1.0}, "objective": 4.9,
                                "fresh": _runs_again([5.0, 5.00003], errors)}}

    small = oc.fresh_line(record([3e-6, 3e-6]))
    assert "f = 5, 5.00003 J (the search's value 4.9 J)" in small
    assert "returned as 0" not in small and "(3e-06, 3e-06 J)" in small and "contradicted" in small
    zero = oc.fresh_line(record([0.0, 0.0]))
    assert "the error the simulation returned as 0 with each of these values is contradicted by these runs" in zero


NO_SETTING_SIM = '''\
import random


def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    x, y = cell["x"], cell["y"]
    return {"f": (x - 2) ** 2 + (y + 1) ** 2 + rng.gauss(0.0, 0.05), "f_error": 0.0}
'''


def test_with_no_numerical_setting_named_the_runs_again_take_seeds_after_the_checks_own() -> None:
    """With no numerical setting named, the check's own level is the search's settings: it has already run the search's
    pick there on its first seeds, so the runs again start after them (never the same cell on the same seed twice). With
    finer settings named, the runs again take the family's first seeds, as before."""
    block = _block(numerical_settings=None)
    record, rows = _rows(block, [(0, {"x": 0.0, "y": 0.0}, 10.0, {}), (0, {"x": 1.0, "y": 0.0}, 8.0, {})])
    asked: list[dict[str, Any]] = []

    def answer(request: dict[str, Any]) -> dict[str, Any]:
        asked.append(request)
        return {"values": {"f": 9.0}, "trials": [{"f": 9.0}] * int(request.get("runs") or 1)}

    _drive_check(oc.check(block, record, rows, noisy=True, check_runs=1, error_name="f_error"), answer)
    again = [r for r in asked if r.get("role") == "fresh"]
    pick_at_level = [r for r in asked if r.get("role") != "fresh" and r["design"] == {"x": 1.0, "y": 0.0}]
    assert pick_at_level and pick_at_level[0]["cell"] == again[0]["cell"]
    assert again[0]["first"] == 1 and again[0]["runs"] == 2
    named = _block()
    record, rows = _picked(named)
    _check, asked = _drive_check(oc.check(named, record, rows, noisy=True, check_runs=1, error_name="f_error"),
                                 _lucky(0.3))
    assert "first" not in next(r for r in asked if r.get("role") == "fresh")


@pytest.mark.asyncio
async def test_through_fis_harness_with_no_setting_named_the_runs_again_do_not_repeat_the_checks_runs(
        tmp_path: Path) -> None:
    import random

    from tests.test_optimise_runner import LocalExecutor

    block = _block(numerical_settings=None, evaluation_budget={"starts": 1, "per_start": 12})
    root = _runner_quest(tmp_path, NO_SETTING_SIM)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", {"optimisation": block},
                                    base_seed=0, timeout_s=300)
    check, _text, _key = await oc.run_check(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                            {"optimisation": block}, run, base_seed=0, timeout_s=300)
    seeds = check["seeds"]
    assert len(seeds["fresh"]) == 2 and not set(seeds["fresh"]) & set(seeds["check"])
    assert not set(seeds["fresh"]) & set(seeds["search"])
    assert seeds["fresh"] == oc.check_seeds(0, 3, 1)[0][1:]
    x, y = run.record["best"]["design"]["x"], run.record["best"]["design"]["y"]
    expected = [(x - 2) ** 2 + (y + 1) ** 2 + random.Random(s).gauss(0.0, 0.05) for s in seeds["fresh"]]
    assert check["search_best"]["fresh"]["values"] == [pytest.approx(v, abs=1e-12) for v in expected]


@pytest.mark.asyncio
async def test_a_check_cut_short_before_the_runs_again_records_no_seeds_for_them(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no numerical setting named, the runs again would take the seeds after the check's own; a check whose time
    ran out before it asked for them records no seeds of runs again (never the check's own first seeds)."""
    from tests.test_optimise_runner import LocalExecutor

    block = _block(numerical_settings=None, evaluation_budget={"starts": 1, "per_start": 12})
    root = _runner_quest(tmp_path, NO_SETTING_SIM)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", {"optimisation": block},
                                    base_seed=0, timeout_s=300)
    asked: list[Any] = []

    async def out_of_time(*_a: Any, **k: Any) -> Any:
        asked.append(k.get("first"))
        return {"stop": "time"}, "", ""

    async def all_out_of_time(_ex: Any, _py: Any, _root: Any, _module: Any, _entry: Any, cells: list[Any],
                              **_k: Any) -> Any:
        return [({"stop": "time"}, "", "")] * len(cells)

    monkeypatch.setattr(optimise, "_evaluate", out_of_time)
    monkeypatch.setattr(optimise, "evaluate_many", all_out_of_time)
    check, _text, _key = await oc.run_check(LocalExecutor(), sys.executable, root, "code/simulate.py",
                                            {"optimisation": block}, run, base_seed=0, timeout_s=300)
    assert check["finished"] is False and check["search_best"]["fresh"]["values"] == []
    assert check["seeds"]["fresh"] == [] and check["seeds"]["check"]


@pytest.mark.asyncio
async def test_runs_that_start_later_in_the_seed_family_keep_the_first_run_numbers(tmp_path: Path) -> None:
    """``first`` moves the seed only. The code still sees runs 0 and 1, so a simulation that shares its work out by the
    run number does the same work in the runs again as it did in the search, on new random numbers."""
    from core.trial_runner import trial_seed
    from tests.test_optimise_runner import LocalExecutor

    root = _runner_quest(tmp_path, (
        "def run_trial(cell, trial_id, seed):\n"
        "    return {'f': cell['x'], 'number': trial_id, 'seed_mod': seed % 1000003}\n"))
    answer, _err, load_error = await optimise._evaluate(
        LocalExecutor(), sys.executable, root, "code/simulate.py", "run_trial", {"x": 1.0}, runs=2, base_seed=5,
        timeout_s=120, env=None, thresholds=None, seed_key="again", first=3)
    assert not load_error and "failed" not in answer, answer
    assert [t["number"] for t in answer["trials"]] == [0, 1]
    assert [t["seed_mod"] for t in answer["trials"]] == [trial_seed(5, "again", n) % 1000003 for n in (3, 4)]


def test_run_here_the_runs_again_are_as_many_as_the_check_asks() -> None:
    """``check_sync`` gives each request as many runs as it asks for (``runs``): one call of a simulation that gives one
    fresh run is not the two runs again the check asked for."""
    import itertools

    block = _block()
    record, rows = _picked(block)
    draws = itertools.count()

    def sim(cell: dict[str, Any]) -> list[dict[str, float]]:
        return [{"f": (9.0 if cell["x"] else 10.0) + cell["mesh"] ** 2 + 0.01 * next(draws)}]

    check = oc.check_sync(block, record, rows, sim, noisy=True, check_runs=1, error_name="f_error")
    fresh = check["search_best"]["fresh"]
    assert fresh["runs"] == 2 and len(set(fresh["values"])) == 2


def test_a_design_with_an_array_variable_is_said_with_the_figures_of_the_papers_section() -> None:
    """A sentence of the check gave each number of an array variable twelve digits; the section on the best design gave four."""
    said = oc._describe({"weights": [0.844399444057, 0.0, [6.0, -3.13572347525]], "gap": 0.123456789, "kind": "cup"})
    assert said == "weights = [0.8444, 0, [6, -3.136]], gap = 0.1235, kind = cup"
