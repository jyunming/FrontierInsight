"""A result the plan compares with a formula is what the runs measured, not the theory value: the plan's ``reference`` field says
what the number should be. FI gave it the role ``reference``, and each reader of the role then left the study's main result
out. A made-up study of a queue."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import (asked_results, contract, contract_parts, cross_check_items, degenerate_results, disclosure, kept_bodies, plan,
                  reference_values, refinement_check, rerun_check, result_checks, run_estimate)

LOADS = [0.2, 0.4, 0.6, 0.8]


def _protocol(role: str | None = "reference", **more: Any) -> dict[str, Any]:
    """``long_wait`` is counted in the runs and compared with a formula, ``ideal_wait`` is that kind of formula written out by
    the code, ``ideal_line`` a theory value with no formula, ``mean_wait`` a plain result. ``role``: the word an older FI
    wrote on every result with a formula."""
    said = {"role": role} if role else {}
    return {"grid": {"load": LOADS}, "constants": {"servers": 2}, "runs_per_setting": 4,
            "metrics": [
                {"id": "mean_wait", "label": "Mean wait", "kind": "mean", "role": "result", "returned": "each_run", "depends_on": ["load"]},
                {"id": "long_wait", "label": "Share of long waits", "kind": "mean", "returned": "each_run", "depends_on": ["load"], **said,
                 "reference": {"formula": "load ** servers", "kind": "value"}},
                {"id": "ideal_wait", "label": "Ideal share", "kind": "mean", "returned": "each_run", "depends_on": ["load"], **said,
                 "reference": {"formula": "load ** servers", "kind": "value"}},
                {"id": "ideal_line", "label": "Ideal line", "kind": "mean", "role": "reference", "returned": "each_run"}],
            "oracles": [{"name": "light load", "label": "The share of long waits at a light load", "kind": "special_case",
                         "measure": "long_wait", "case": {"load": 0.2}, "expected": 0.04, "tolerance": 0.01}], **more}


def _cells(plain: bool = False) -> list[dict[str, Any]]:
    out = []
    for x in LOADS:
        values = {"mean_wait": [x, x + 0.1], "long_wait": [x ** 2 + 0.03, x ** 2 - 0.01], "ideal_wait": [x ** 2, x ** 2], "ideal_line": [1.0, 1.0]}
        out.append({"cell": {"load": x}, "key": f"load={x}", "planned": 2, "ok": 2, "failed": 0, "metrics": values if plain else {
            k: {"values": v, "trials": [0, 1], "count": 2, "total": sum(v), "non_finite": 0} for k, v in values.items()}})
    return out


def _quest(root: Path, protocol: dict[str, Any]) -> Path:
    from core import frozen_protocol

    (root / "needs").mkdir(parents=True, exist_ok=True)
    (root / "raw").mkdir()
    frozen_protocol.freeze(root, protocol, approved_by="test", source="test")
    (root / "raw" / "trials.json").write_text(json.dumps({"schema": "fi.trials/v1", "thresholds": {}, "cells": _cells()}), encoding="utf-8")
    return root


@pytest.mark.parametrize("written", ["reference", None])
def test_a_formula_to_compare_with_does_not_make_a_result_a_reference(written: str | None) -> None:
    p = _protocol(written)
    roles = {"mean_wait": "result", "long_wait": "result", "ideal_wait": "result", "ideal_line": "reference"}
    assert contract.raw_roles(p) == roles, "also in a plan an older FI froze with its own word on it"
    c = contract.from_design({"protocol": p})
    assert {r.id: r.role for r in c.results} == roles
    assert contract.raw_roles({"metrics": [{"id": "a", "role": "physical_bound", "reference": {"formula": "1"}}]}) == {"a": "physical_bound"}


def test_the_record_says_which_result_is_the_formulas_own_value() -> None:
    p = _protocol()
    assert reference_values.formula_values(p, _cells()) == {"ideal_wait"} == reference_values.formula_values(p, _cells(plain=True))
    assert reference_values.formula_values(p, []) == set(), "with no record nothing is said to be a theory value"
    off = _cells()
    off[-1]["metrics"]["ideal_wait"]["values"][1] += 1e-4
    assert reference_values.formula_values(p, off) == set(), "one value beside the formula is a number the runs give"
    p["metrics"][2]["reference"]["kind"] = "bound"
    assert reference_values.formula_values(p, _cells()) == set(), "a limit is not what a number is"


def test_a_failed_known_answer_check_marks_the_measured_result_it_reads(tmp_path: Path) -> None:
    p = _protocol()
    assert disclosure._failed_check_results(p, p["oracles"][0]) == ["long_wait"]
    root = _quest(tmp_path, p)
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": "went_on_failing", "went_on": [
        {"name": "light load", "expected": 0.04, "tolerance": 0.01, "measured": 0.2, "case": {"load": 0.2}}]}), encoding="utf-8")
    said = disclosure._failed_checks_sentence(root)
    assert "Share of long waits comes from the calculation it checks and is not confirmed" in said
    assert disclosure._failed_check_results(p, {"measure": "ideal_line"}) == [], "a theory value is still not a reported result"


def test_a_rerun_that_moves_the_measured_result_counts_it() -> None:
    def moved(ident: str) -> dict[str, Any]:
        return {"key": f"derived/derived/{ident}/by_setting/load=0.2", "old": 0.04, "new": 0.2}

    kept, notes = rerun_check.counted([moved("long_wait"), moved("ideal_line")], _protocol(), {"cells": _cells()}, redrawn=False)
    assert [c["key"] for c in kept] == [moved("long_wait")["key"]]
    assert any(n.startswith("1 changed value(s) are references") for n in notes), "the theory value is still set aside"


def test_the_literature_check_takes_the_measured_results_and_no_theory_value(tmp_path: Path) -> None:
    p = _protocol()
    p["metrics"].append({"id": "full", "label": "Share of time full", "role": "physical_bound", "returned": "each_run"})
    got = cross_check_items.items(quest_root=_quest(tmp_path, p), protocol=p, requirements=None, covered={}, design={}, context="queues")
    assert [i.result for i in got] == ["mean_wait", "long_wait", "full"]


def test_a_result_is_as_flat_as_its_formula_only_when_it_is_the_formulas_value() -> None:
    p = _protocol()
    for m in p["metrics"][1:3]:
        m["reference"]["formula"] = "servers / 4"
    cells = _cells(plain=True)
    for c in cells:
        c["metrics"].update(long_wait=[0.7, 0.7], ideal_wait=[0.5, 0.5])
    found = degenerate_results.quantity_problems(cells, {"mean_wait", "long_wait", "ideal_wait", "ideal_line"},
                                                 degenerate_results.expected_constants(p), p)
    judged, _kept = degenerate_results.split_flat(found, p)
    assert [q.name for q in judged] == ["long_wait"], "0.7 at every load where the plan expects 0.5 shows nothing"


def test_a_result_compared_with_a_formula_is_judged_at_finer_numerical_settings() -> None:
    assert refinement_check.not_findings(_protocol()) == {"ideal_line"}


def test_the_plans_model_is_told_of_the_formula_and_its_word_for_the_number_is_kept() -> None:
    p = _protocol(None)
    lines = contract_parts._results_lines(p).splitlines()
    assert "compares it with a formula" in lines[1] and "[" not in lines[1] and "formula" not in lines[0]
    for word, kept in (("physical_bound", "physical_bound"), ("result", "result"), ("reference", "result")):
        row = {"role": word, "depends_on": ["load"], "returned": "each_run"}
        out = contract_parts._apply_roles(p, {"long_wait": row, "ideal_line": {**row, "role": "reference"}})
        assert [m.get("role") for m in out["metrics"]][1::2] == [kept, "reference"]


def test_a_figure_may_still_draw_the_formula_of_a_result_beside_another_one() -> None:
    p = _protocol()
    c = contract.from_design({"protocol": p})
    assert contract.reference_ids(c.results, c.derived, ["mean_wait"]) == ["long_wait", "ideal_wait", "ideal_line"]
    lines = contract_parts._references_lines({"protocol": p})
    assert "- long_wait: the value of the plan's formula for Share of long waits" in lines


def test_a_function_kept_from_an_older_record_is_not_asked_for_again() -> None:
    """The digest of what a kept function read holds the role's word: it stays the word an older FI wrote there."""
    p = _protocol(form="contract", derived=[{"id": "peak", "inputs": ["long_wait"]}])
    old, new = json.loads(json.dumps(p)), json.loads(json.dumps(p))
    new["metrics"][1]["role"] = "result"
    digest = kept_bodies.reads({"protocol": old}, "derive_peak")
    assert digest and digest == kept_bodies.reads({"protocol": new}, "derive_peak")


def test_the_plan_and_the_comparison_table_read_the_same_role(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "\n".join(plan._returns_lines(_protocol()))
    assert "- `long_wait`: a measured result, compared with the plan's formula for it; may change with `load`" in text
    assert "- `ideal_line`: a theory or reference value" in text and "- `mean_wait`: a measured result; may" in text


def test_the_table_of_compared_settings_has_a_column_for_the_measured_result(tmp_path: Path) -> None:
    from core import paper_values

    p = _protocol()
    rec = paper_values.records_of(_quest(tmp_path, p), p)
    table, _held = asked_results.comparison(rec, [{"metric": "mean_wait"}], p, ["load"])
    assert "Share of long waits" in table and "Ideal line" not in table


def test_a_run_with_fewer_runs_than_planned_marks_the_measured_result(tmp_path: Path) -> None:
    p = _protocol()
    p["metrics"].append({"id": "full", "label": "Share of time full", "role": "physical_bound", "returned": "each_run"})
    root = _quest(tmp_path, p)
    run_estimate.write_record(root, {"reduced": {"to": {"runs_per_setting": 2}, "marked_unconfirmed": True}})
    marked = result_checks.fewer_runs_marks(root)
    assert {"mean_wait", "long_wait", "full"} <= set(marked) and "ideal_line" not in marked


FLAT_SOURCE = "def run_trial(cell, rng):\n    return {'mean_wait': cell['load'] + rng.random(), 'long_wait': 0.7, 'ideal_wait': 0.5}\n"


def test_the_trials_before_the_study_do_not_send_back_the_formulas_own_value() -> None:
    """A theory value the code writes out is as flat as its formula; the measured one that never moves is still found."""
    p = _protocol()
    for m in p["metrics"][1:3]:
        m["reference"]["formula"] = "servers / 4"
    obs = [({"load": x}, {"mean_wait": x + i / 100, "long_wait": 0.7, "ideal_wait": 0.5}) for x in LOADS for i in range(3)]
    kinds = {m["id"]: "mean" for m in p["metrics"]}
    pilot = run_estimate.pilot_problems(obs, kinds, exempt=degenerate_results.expected_constants(p), source=FLAT_SOURCE, protocol=p)
    assert [(x.metric, x.kind) for x in pilot.problems] == [("long_wait", "constant")]
    only = run_estimate.pilot_problems([(c, {"ideal_wait": 0.5}) for c, _v in obs], kinds, protocol=p,
                                       source="def run_trial(cell, rng):\n    return {'ideal_wait': 0.5}\n")
    assert [x.kind for x in only.problems] == ["flat"], "a simulation that returns nothing else and reads no setting is a fault"
