"""FI's search keeps the objective's own error in its record (core/optimise_search.py, core/optimise.py).

FI asks the simulation, on every call of a search, for the objective's standard error under the objective's name followed
by ``_error`` (core/engine_base.py ``_SEARCH_PROTOCOL``), unless the plan declares the objective exact. The search's record
keeps that name in each evaluation's row beside the plan's named results, whatever the list of results the search watches
for an effect says: an error that may sit at 0 is rightly left out of the watch, and must not be lost from the record. A
mean over several runs of one design gives the error of that mean. Neutral made-up topics: cups and mugs, their yield.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from core import optimisation_plan as op
from core import optimise
from core import optimise_search as osearch
from core import skeleton

BLOCK: dict[str, Any] = {
    "objective": {"quantity": "yield", "direction": "maximise", "unit": "kg"},
    "design_variables": [{"name": "x", "low": -5.0, "high": 5.0, "kind": "continuous"}],
    "fixed": {"shape": "cup"},
    "baseline": {"values": {"x": 0.0}, "source": "the design in use"},
    "numerical_settings": {"mesh": {"search": 0.5}},
    "evaluation_budget": {"starts": 1, "per_start": 12},
    "search_method": "bounded_local",
}


def _block(**changes: Any) -> dict[str, Any]:
    block = copy.deepcopy(BLOCK)
    block.update(changes)
    fixed, why = op.normalize(block)
    assert why is None, why
    return fixed


def _cups(cell: dict[str, Any]) -> dict[str, float]:
    x = cell["x"]
    shift = {"cup": 0.0, "mug": 0.5}[cell["shape"]]
    return {"yield": 9.0 - (x - 1.0) ** 2 + shift, "yield_error": 0.01 + 0.001 * abs(x), "mass": 2.0 + x}


def _ok_rows(outcome: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in outcome["rows"] if r["status"] == "ok"]


# ---- the search's rows keep the error ----------------------------------------------------------------------------------


def test_each_row_keeps_the_objectives_error_beside_the_named_results() -> None:
    outcome = osearch.run_sync(_block(), _cups, seed=0, results=["mass"], keep=["yield_error"])
    rows = _ok_rows(outcome)
    assert rows and all(set(r["results"]) == {"mass", "yield_error"} for r in rows)
    assert all(r["results"]["yield_error"] == pytest.approx(0.01 + 0.001 * abs(r["design"]["x"])) for r in rows)


def test_the_error_is_kept_when_the_plan_names_no_other_result() -> None:
    outcome = osearch.run_sync(_block(), _cups, seed=0, results=[], keep=["yield_error"])
    assert all(set(r["results"]) == {"yield_error"} for r in _ok_rows(outcome))


def test_the_kept_error_is_not_watched_for_an_effect() -> None:
    """A kept name is recorded, never watched: a search whose watched results never move says so with or without it."""
    def still(cell: dict[str, Any]) -> dict[str, float]:
        return {"yield": 5.0 + 0.1 * cell["x"], "yield_error": 0.0, "mass": 3.0}

    without = osearch.run_sync(_block(), still, seed=0, results=["mass"])
    kept = osearch.run_sync(_block(), still, seed=0, results=["mass"], keep=["yield_error"])
    assert [r["design"] for r in without["rows"]] == [r["design"] for r in kept["rows"]]
    assert without.get("no_effect") == kept.get("no_effect")
    assert all(r["results"]["yield_error"] == 0.0 for r in _ok_rows(kept))


def test_the_probe_rows_of_a_later_alternative_keep_the_error() -> None:
    """A later alternative that gives the first one's numbers is not searched; its probe rows keep the error too."""
    block = _block(grid={"shape": ["cup", "mug"], "x": [-4.0, 0.0, 4.0]})

    def same(cell: dict[str, Any]) -> dict[str, float]:
        return {"yield": 9.0 - (cell["x"] - 1.0) ** 2, "yield_error": 0.02, "mass": 1.0}

    outcome = osearch.run_sync(block, same, seed=0, results=["mass"], keep=["yield_error"])
    probes = [r for r in outcome["rows"] if r["stage"] == "probe"]
    assert probes and all(r["results"].get("yield_error") == 0.02 for r in probes)


def test_the_scan_gives_the_error_of_a_mean_over_its_runs() -> None:
    """The coarse scan's rows average each returned number over the runs of a setting; the objective's error is the error
    of that mean, sqrt(e1^2 + e2^2) / 2, never the mean of the two errors."""
    block = _block()
    summary = {"cells": [{"cell": {"x": 1.0, "shape": "cup", "mesh": 0.5}, "ok": 2, "planned": 2,
                          "metrics": {"yield": {"values": [8.0, 9.0]}, "yield_error": {"values": [0.3, 0.4]}}}]}
    row = osearch.scan_rows(summary, block, errors=("yield_error",))[0]
    assert row["values"]["yield"] == pytest.approx(8.5)
    assert row["values"]["yield_error"] == pytest.approx(math.sqrt(0.3 ** 2 + 0.4 ** 2) / 2)
    pooled = osearch.scan_candidates(summary, block, errors=("yield_error",))[0]
    assert pooled["values"]["yield_error"] == pytest.approx(math.sqrt(0.3 ** 2 + 0.4 ** 2) / 2)


def test_a_mean_over_runs_gives_the_error_of_that_mean() -> None:
    rows = [{"values": {"yield": 8.0, "yield_error": 0.3, "mass": 1.0}},
            {"values": {"yield": 9.0, "yield_error": 0.4, "mass": 3.0}}]
    got = optimise._mean_values(rows, errors=("yield_error",))
    assert got["yield"] == pytest.approx(8.5) and got["mass"] == pytest.approx(2.0)
    assert got["yield_error"] == pytest.approx(math.sqrt(0.3 ** 2 + 0.4 ** 2) / 2)
    # without the name, every number is a plain mean, as before
    assert optimise._mean_values(rows)["yield_error"] == pytest.approx(0.35)


# ---- which name FI keeps: the plan's own declaration decides ------------------------------------------------------------


def test_the_kept_name_is_the_objectives_error_unless_the_plan_declares_the_objective_exact() -> None:
    protocol = {"optimisation": _block()}
    assert osearch.error_names(protocol) == ["yield_error"]
    exact = {**protocol, "metrics": [{"id": "yield", "kind": "mean", "estimand": "the yield of one cup", "unit": "one cup",
                                      "exact": True}]}
    assert osearch.error_names(exact) == []
    measured = {**protocol, "metrics": [{**exact["metrics"][0], "exact": False}]}
    assert osearch.error_names(measured) == ["yield_error"]
    assert osearch.error_names({"grid": {"x": [1]}}) == []


# ---- a result the plan itself declares under that name is the plan's, never FI's error ----------------------------------

#: The plan declares a result of its own under the name FI would keep the objective's error under (here a deviation).
DECLARED = {"id": "yield_error", "kind": "mean", "estimand": "the deviation of one cup's yield from its target",
            "unit": "one cup"}


def test_a_name_the_plan_declares_itself_is_not_kept_as_the_objectives_error() -> None:
    protocol = {"optimisation": _block(), "metrics": [DECLARED]}
    assert osearch.error_names(protocol) == []
    assert "yield_error" not in skeleton.required_names(protocol)


def test_the_scan_averages_a_declared_result_of_that_name_as_any_result() -> None:
    """Without FI's keep list naming it, a result called ``<objective>_error`` is averaged over the runs like any other
    result: it is the error of a mean only when FI kept it as the objective's own error."""
    block = _block()
    summary = {"cells": [{"cell": {"x": 1.0, "shape": "cup", "mesh": 0.5}, "ok": 2, "planned": 2,
                          "metrics": {"yield": {"values": [8.0, 9.0]}, "yield_error": {"values": [0.3, 0.4]}}}]}
    assert osearch.scan_rows(summary, block)[0]["values"]["yield_error"] == pytest.approx(0.35)


def test_the_search_rules_do_not_ask_for_a_name_the_plan_declares() -> None:
    from core.engine_base import _SEARCH_PROTOCOL

    head = " ".join(_SEARCH_PROTOCOL[:_SEARCH_PROTOCOL.index("- experiment.py does not read `FI_TRIALS` for the search.")]
                    .split())
    assert "or the plan declares a result of that name itself" in head


SIMULATE = '''\
def run_cell(cell):
    x = cell["x"]
    return {"yield": 9.0 - (x - 1.0) ** 2, "yield_error": 0.01 + 0.001 * abs(x), "mass": 2.0 + x}
'''


def _quest(tmp_path: Path, simulate: str = SIMULATE) -> Path:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / ".fi").mkdir()
    (root / "code" / "simulate.py").write_text(simulate, encoding="utf-8")
    return root


def _ledger(root: Path) -> list[dict[str, Any]]:
    lines = (root / "raw" / "optimisation_ledger.jsonl").read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r.get("event") == "evaluation"]


@pytest.mark.asyncio
async def test_fis_search_record_keeps_the_error_beside_a_result_a_bound_leaves_out_of_the_watch(tmp_path: Path) -> None:
    """The plan declares a result of its own and bounds it (so the watch leaves it out, as a result that may sit on its
    bound): the record keeps the objective's own error all the same, and a search continued from that record reads it
    back."""
    from tests.test_optimise_runner import LocalExecutor

    protocol = {"optimisation": _block(evaluation_budget={"starts": 1, "per_start": 6}),
                "metrics": [{"id": "mass", "kind": "mean", "estimand": "the mass of one cup", "unit": "one cup"}],
                "bounds": {"mass": [-100.0, 100.0]}}
    assert "mass" not in optimise.watched_results(protocol)
    root = _quest(tmp_path)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                    timeout_s=300)
    assert not run.problems, run.problems
    rows = [r for r in _ledger(root) if r["status"] == "ok"]
    assert rows and all("yield_error" in r["results"] for r in rows)
    text = (root / "raw" / "optimisation_ledger.jsonl").read_text(encoding="utf-8")
    replay, _scan, _rows = optimise._recorded_answers(text, protocol["optimisation"])
    assert all("yield_error" in a["values"] for a in replay.values() if "values" in a)


@pytest.mark.asyncio
async def test_a_declared_result_of_that_name_is_never_read_as_one_evaluations_error(tmp_path: Path) -> None:
    """The plan's own result called ``yield_error`` is kept as the plan's result, and the record's fact of the pick holds
    no error for it: FI's keep list did not ask for it, so it is not one evaluation's standard error."""
    from tests.test_optimise_runner import LocalExecutor

    protocol = {"optimisation": _block(evaluation_budget={"starts": 1, "per_start": 6}), "metrics": [DECLARED]}
    root = _quest(tmp_path)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                    timeout_s=300)
    assert not run.problems, run.problems
    assert any("yield_error" in (r.get("results") or {}) for r in _ledger(root)), "the plan's own result is kept"
    assert run.record["best"]["picked"]["error"] is None
    assert "standard error" not in run.record["says"]


@pytest.mark.asyncio
async def test_an_exact_objective_keeps_no_error(tmp_path: Path) -> None:
    from tests.test_optimise_runner import LocalExecutor

    protocol = {"optimisation": _block(evaluation_budget={"starts": 1, "per_start": 6}),
                "metrics": [{"id": "yield", "kind": "mean", "estimand": "the yield of one cup", "unit": "one cup",
                             "exact": True}]}
    root = _quest(tmp_path)
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                    timeout_s=300)
    assert not run.problems, run.problems
    assert not any("yield_error" in (r.get("results") or {}) for r in _ledger(root))


# ---- FI asks for it, and the frame lets the trial return it -------------------------------------------------------------


def test_the_search_rules_ask_for_the_objectives_error() -> None:
    from core.engine_base import _SEARCH_PROTOCOL

    head = " ".join(_SEARCH_PROTOCOL[:_SEARCH_PROTOCOL.index("- experiment.py does not read `FI_TRIALS` for the search.")]
                    .split())
    assert "`<objective.quantity>_error`" in head and "`exact: true`" in head
    assert "standard error for this one call" in head


def _design(exact: bool | None = None) -> dict[str, Any]:
    metrics = [{"id": "mass", "kind": "mean", "estimand": "the mass of one cup", "unit": "one cup"}]
    if exact is not None:
        metrics.append({"id": "yield", "kind": "mean", "estimand": "the yield of one cup", "unit": "one cup",
                        "exact": exact})
    return {"protocol": {"optimisation": _block(), "metrics": metrics, "form": "contract"}}


def test_the_frame_lists_the_objectives_error_and_a_strict_trial_may_return_it() -> None:
    protocol = _design()["protocol"]
    assert "yield_error" in skeleton.required_names(protocol)
    assert "yield_error" in skeleton.returnable_names(protocol)
    assert "yield_error" in skeleton.diagnostic_names(protocol), "a diagnostic, never a result of the plan"
    space: dict[str, Any] = {}
    exec(compile(skeleton.RUNTIME, "fi_frame.py", "exec"), space)  # noqa: S102
    trial = space["TrialResult"]
    trial.declare(skeleton.returnable_names(protocol), strict=True)
    out = trial()
    out["yield_error"] = 0.01  # not refused
    with pytest.raises(space["UnknownResult"]):
        out["yield_se"] = 0.01
    # the objective declared exact: FI asks for no error, and the frame does not list one
    assert "yield_error" not in skeleton.required_names(_design(exact=True)["protocol"])
    assert "yield_error" in skeleton.required_names(_design(exact=False)["protocol"])


def test_an_older_frame_without_the_name_is_healed_with_it() -> None:
    design = _design()
    frame = skeleton.frame_source(design, stochastic=False, strict=True)
    full = tuple(skeleton.returnable_names(design["protocol"]))
    old = frame.replace(repr(full), repr(tuple(n for n in full if n != "yield_error")), 1)
    assert old != frame
    assert skeleton.heal_results(old, design, stochastic=False, strict=True) == frame


@pytest.mark.asyncio
async def test_code_run_py_keeps_the_error_as_fis_search_does(tmp_path: Path) -> None:
    """code/run.py repeats FI's search without FI: its record keeps the same error in the same rows, and its sentence says
    the pick from the same fact."""
    import subprocess

    from core import code_project
    from tests.test_optimise_runner import LocalExecutor

    protocol = {"optimisation": _block(evaluation_budget={"starts": 1, "per_start": 6})}
    root = _quest(tmp_path)
    (root / "code" / "experiment.py").write_text("print('RESULT_JSON: {}')\n", encoding="utf-8")
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                    timeout_s=300)
    assert not run.problems, run.problems
    code_project.refresh(root, protocol=protocol)
    study = json.loads((root / "code" / "study.json").read_text(encoding="utf-8"))
    assert study["keep"] == ["yield_error"] and "exact" not in study
    done = subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    lines = (root / "run_output" / "raw" / "optimisation_ledger.jsonl").read_text(encoding="utf-8").splitlines()
    theirs = [r.get("results") for r in map(json.loads, lines) if r.get("event") == "evaluation"]
    assert theirs == [r.get("results") for r in _ledger(root)]
    again = json.loads((root / "run_output" / "results" / "best_design.json").read_text(encoding="utf-8"))
    assert again["best"]["picked"] == run.record["best"]["picked"]


#: A study with randomness (``run_trial``) whose code returns no error of the objective.
SIMULATE_TRIAL = '''\
def run_trial(cell, trial_id, seed):
    x = cell["x"]
    return {"yield": 9.0 - (x - 1.0) ** 2}
'''


@pytest.mark.asyncio
async def test_the_record_code_run_py_writes_names_its_entry_point(tmp_path: Path) -> None:
    """code/run.py's record says the simulation's entry point as FI's does, so what is made from it (run.log's lines, the
    report) knows a study with randomness and says a pick with no recorded error as one."""
    import subprocess

    from core import code_project
    from tests.test_optimise_runner import LocalExecutor

    protocol = {"optimisation": _block(evaluation_budget={"starts": 1, "per_start": 6})}
    root = _quest(tmp_path, SIMULATE_TRIAL)
    (root / "code" / "experiment.py").write_text("print('RESULT_JSON: {}')\n", encoding="utf-8")
    run = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                    timeout_s=300)
    assert not run.problems, run.problems
    assert run.record["entry"] == "run_trial"
    code_project.refresh(root, protocol=protocol)
    done = subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    again = json.loads((root / "run_output" / "results" / "best_design.json").read_text(encoding="utf-8"))
    assert again.get("entry") == "run_trial"
    best = next(x for x in optimise.summary_lines(again) if x.startswith("[optimise] best design:"))
    assert best == next(x for x in optimise.summary_lines(run.record) if x.startswith("[optimise] best design:"))
    assert best.endswith("its error was not recorded)")


class _Log:
    """run.log's lines, as FI's logger is given them."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, msg: str, *args: Any) -> None:
        self.lines.append(msg % args if args else msg)

    warning = error = debug = info


def _as_before_the_fact(real: Any) -> Any:
    """``optimise._kept`` as it reads a search record written before FI kept its fact of each pick (no ``picked``)."""
    def older(*args: Any, **kw: Any) -> Any:
        got = real(*args, **kw)
        if got is None:
            return None
        best, rows, files = got
        best = json.loads(json.dumps(best))
        best["best"].pop("picked", None)
        for p in (best.get("compared") or {}).get("levels") or []:
            if isinstance(p.get("best"), dict):
                p["best"].pop("picked", None)
        return best, rows, files
    return older


@pytest.mark.asyncio
async def test_a_search_reused_from_before_fi_kept_the_fact_says_its_picks_by_the_plans_own_facts(
        tmp_path: Path, monkeypatch) -> None:
    """A search FI ran before it kept its fact of each pick is used again (nothing changed): run.log's lines read the fact
    from that search's own rows and the plan, as the paper does. An objective the plan declares exact is said as it is,
    never as a pick that can sit above its own value."""
    from tests.test_optimise_runner import LocalExecutor

    protocol = {"optimisation": _block(evaluation_budget={"starts": 1, "per_start": 6}),
                "metrics": [{"id": "yield", "kind": "mean", "estimand": "the yield of one cup", "unit": "one cup",
                             "exact": True}]}
    root = _quest(tmp_path, SIMULATE_TRIAL)
    first = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                      timeout_s=300)
    assert not first.problems, first.problems
    monkeypatch.setattr(optimise, "_kept", _as_before_the_fact(optimise._kept))
    log = _Log()
    again = await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                      timeout_s=300, log=log)
    assert again.reused and "picked" not in again.record["best"]
    best = next(x for x in log.lines if x.startswith("[optimise] best design:"))
    assert "the largest of" not in best and "not recorded" not in best, best
    # known positive: the same reused search with an objective the plan does not declare exact says the pick
    measured = {**protocol, "metrics": [{**protocol["metrics"][0], "exact": False}]}
    root2 = _quest(tmp_path / "measured", SIMULATE_TRIAL)
    monkeypatch.undo()
    await optimise.run_search(LocalExecutor(), sys.executable, root2, "code/simulate.py", measured, base_seed=0,
                              timeout_s=300)
    monkeypatch.setattr(optimise, "_kept", _as_before_the_fact(optimise._kept))
    log = _Log()
    await optimise.run_search(LocalExecutor(), sys.executable, root2, "code/simulate.py", measured, base_seed=0,
                              timeout_s=300, log=log)
    best = next(x for x in log.lines if x.startswith("[optimise] best design:"))
    assert "(the largest of" in best and best.endswith("its error was not recorded)"), best


def test_run_logs_lines_read_an_older_records_alternatives_from_its_rows() -> None:
    """An alternative whose evaluations all gave one value is said as it is; one picked among several is said as a pick,
    from the rows of a record written before FI kept the fact."""
    record = {"objective": {"quantity": "yield", "unit": "kg", "direction": "maximise"}, "entry": "run_trial",
              "baseline": {"design": {"x": 0.0}, "objective": 7.0},
              "best": {"design": {"x": 1.0}, "objective": 9.0, "level": {"shape": "cup"}},
              "improvement": {"value": 2.0, "better": True},
              "evaluations": {"search": 6, "budget": 6, "stopped_because": "budget"},
              "method": {"requested": "bounded_local", "used": "bounded_local"},
              "compared": {"levels": [{"level": {"shape": "cup"}, "best": {"design": {"x": 1.0}, "objective": 9.0},
                                       "evaluations": 3},
                                      {"level": {"shape": "mug"}, "best": {"design": {"x": 0.0}, "objective": 7.0},
                                       "evaluations": 3}]}}
    rows = [{"event": "evaluation", "n": n, "status": "ok", "feasible": True, "stage": "local", "level": {"shape": shape},
             "design": {"x": x}, "objective": value}
            for n, (shape, x, value) in enumerate([("cup", 0.0, 8.0), ("cup", 1.0, 9.0), ("cup", 2.0, 8.0),
                                                   ("mug", 0.0, 7.0), ("mug", 1.0, 7.0), ("mug", 2.0, 7.0)], start=1)]
    lines = optimise.summary_lines(record, rows=rows)
    each = next(x for x in lines if "Best of each:" in x)
    assert "shape = cup: 9 kg, its error not recorded" in each
    assert "shape = mug: 7 kg;" in each or each.split("shape = mug: ")[1].startswith("7 kg.")
    assert "its error not recorded" not in each.split("shape = mug: ")[1]
    exact = optimise.summary_lines(record, rows=rows, exact=True)
    assert not any("the largest of" in x or "not recorded" in x for x in exact)
