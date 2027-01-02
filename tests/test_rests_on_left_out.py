"""What is worked out from a result FI left out goes with it (core/result_checks.py ``_leave_out_what_rests``, the evidence gate's
last step; core/asked_tables.py, a table of limits): the results the analysis worked out from it, the figures that draw it, and
a verdict of several limits one of which is on it. Neutral made-up studies; no model is called."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import asked_tables, paper_facts, quality_report, result_checks
from tests.test_asked_tables import PROTOCOL as MIXER
from tests.test_asked_tables import _records
from tests.test_shown_reach import RESULT, _engine, _quest


def _left_out(tmp_path: Path, checks: list[dict[str, Any]], **more: Any) -> tuple[Any, Path]:
    engine = _engine(tmp_path)
    root = _quest(engine)
    keys = sorted({k for c in checks for k in c["keys"]})
    record = {"removed_quantities": keys, "removed_figures": [], "removed_values": {}, "checks": checks, "note": "", "say": "First.", **more}
    (root / "needs" / "RESULT_CHECK.json").write_text(json.dumps(record), encoding="utf-8")
    return engine, root


def _gate_end(engine: Any, figures: list[str] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    patch = engine._what_rests_taken_out({"result_json": RESULT, "figures": figures or [], "figure_records": {}})
    return patch, json.loads((engine.quest_root / "needs" / "RESULT_CHECK.json").read_text(encoding="utf-8"))


DOUBTED = {"kind": "shown_fault", "note": "a test failed on `est_a`", "quantity": "est_a", "keys": ["est_a"]}


def _drawn(root: Path, stem: str, lines: list[dict[str, Any]]) -> None:
    folder = root / ".fi" / "figure_records"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.seed0.json").write_text(json.dumps({"file": f"{stem}.png", "axes": [{"lines": lines}]}), encoding="utf-8")
    (root / "figures" / f"{stem}.png").write_bytes(b"png")


def test_a_result_worked_out_from_a_left_out_one_is_left_out_and_every_reader_says_why(tmp_path: Path) -> None:
    engine, root = _left_out(tmp_path, [DOUBTED])
    _, record = _gate_end(engine)
    assert record["removed_quantities"] == ["corr_ab", "est_a"]
    assert record["removed_values"]["corr_ab"] == [0.41, 0.43] and record["removed_values"]["est_a"] == [2.1, 2.3]
    assert record["say"].startswith("First.") and "`corr_ab` is worked out from `est_a`" in record["say"]
    assert set(result_checks.left_out_by_record(root)) == {"est_a", "corr_ab"}
    said = [i.sentence for i in paper_facts.required_items(root) if i.kind == paper_facts.LEFT_OUT]
    assert any("worked out from" in s and "which is not reported" in s for s in said), said
    quest = quality_report._Quest.__new__(quality_report._Quest)
    quest.result_check = record
    assert {e["quantity"] for e in quality_report._left_out_of_paper(quest)} == {"est_a", "corr_ab"}
    assert _gate_end(engine)[1] == record  # the gate entered again decides the same


def test_a_result_not_worked_out_from_it_stays(tmp_path: Path) -> None:
    engine, _ = _left_out(tmp_path, [{**DOUBTED, "quantity": "est_b", "keys": ["est_b"]}])
    assert _gate_end(engine)[1]["removed_quantities"] == ["est_b"]


@pytest.mark.parametrize("check", [
    {"kind": "code_reader", "note": "x", "quantity": "est_a", "keys": ["est_a"], "measured": {"status": "changed", "metrics": ["est_a"]}},
    {"kind": result_checks.COPY_KIND, "note": "x", "quantity": "est_a", "keys": ["est_a"]},
])
def test_nothing_rests_on_a_result_a_rerun_compared_or_an_equal_copy(tmp_path: Path, check: dict[str, Any]) -> None:
    engine, _ = _left_out(tmp_path, [check])
    assert _gate_end(engine)[1]["removed_quantities"] == ["est_a"]


def test_what_rested_on_a_result_given_back_returns_with_it(tmp_path: Path) -> None:
    engine, root = _left_out(tmp_path, [DOUBTED])
    _, record = _gate_end(engine)
    record["checks"] = [c for c in record["checks"] if c["kind"] != "shown_fault"]
    record["removed_quantities"].remove("est_a")
    (root / "needs" / "RESULT_CHECK.json").write_text(json.dumps(record), encoding="utf-8")
    again = _gate_end(engine)[1]
    assert again["removed_quantities"] == [] and again["checks"] == [] and "corr_ab" not in again["say"]


def test_a_figure_whose_line_holds_the_left_out_numbers_goes_whoever_drew_it(tmp_path: Path) -> None:
    engine, root = _left_out(tmp_path, [DOUBTED])
    _drawn(root, "gone", [{"x": [0.1, 0.2], "y": [2.1, 2.3]}, {"x": [0.1, 0.2], "y": [5.2, 5.4]}])
    _drawn(root, "stays", [{"x": [0.1, 0.2], "y": [5.2, 5.4]}, {"x": [0.1, 0.2], "y": [2.1, 2.1]}, {"x": [0, 1, 2], "y": [2.1, 2.3, 9.0]}])
    patch, record = _gate_end(engine, ["gone.png", "stays.png"])
    assert record["removed_figures"] == ["gone.png"] and patch["figures"] == ["stays.png"]
    assert not (root / "figures" / "gone.png").exists() and (root / "figures" / "stays.png").exists()
    assert "`gone.png` out of the figures" in record["say"]


def test_a_line_another_result_holds_too_is_not_taken_for_the_left_out_one(tmp_path: Path) -> None:
    engine, root = _left_out(tmp_path, [DOUBTED])
    _drawn(root, "both", [{"x": [0.1, 0.2], "y": [2.1, 2.3]}])
    same = {k: {**v, "other": v["est_a"]} for k, v in RESULT.items()}
    assert result_checks.figures_of_values(root, {"est_a"}, same) == []


def test_a_line_of_the_plans_own_numbers_is_not_taken_for_a_result_that_holds_them(tmp_path: Path) -> None:
    engine, root = _left_out(tmp_path, [DOUBTED])
    _drawn(root, "along", [{"x": [0.1, 0.2], "y": [7.0, 8.0]}])
    result = {"noise=0.1": {"est_a": 0.1}, "noise=0.2": {"est_a": 0.2}}  # the settings of the plan's grid
    assert result_checks.figures_of_values(root, {"est_a"}, result) == ["along.png"]
    assert engine._figures_that_show(None, [], ["est_a"], result) == []


def _derived(root: Path, **entries: dict[str, Any]) -> None:
    path = root / "data" / "results" / "derived.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    for name, change in entries.items():
        record["derived"][name] = {**record["derived"].get(name, {}), **change}
    path.write_text(json.dumps(record), encoding="utf-8")


def test_what_a_function_asked_for_decides_and_not_a_name_in_its_text(tmp_path: Path) -> None:
    engine, root = _left_out(tmp_path, [DOUBTED])
    (root / "code" / "derive.py").write_text("def derive_corr_ab(table):\n    print('est_a')\n    return 0.5\n", encoding="utf-8")
    _derived(root, corr_ab={"inputs": [], "asked": ["est_b"]})
    assert _gate_end(engine)[1]["removed_quantities"] == ["est_a"]
    _derived(root, corr_ab={"inputs": [], "asked": ["est_a", "est_b"]})  # served to another result before: only `asked` names it
    assert _gate_end(engine)[1]["removed_quantities"] == ["corr_ab", "est_a"]


def test_a_result_left_out_for_its_own_reason_still_passes_it_on_when_the_other_reason_ends(tmp_path: Path) -> None:
    engine, root = _left_out(tmp_path, [DOUBTED])
    _derived(root, cover={"inputs": ["corr_ab"], "asked": ["corr_ab"]})
    _, record = _gate_end(engine)
    assert record["removed_quantities"] == ["corr_ab", "cover", "est_a"]
    record["checks"] = [c for c in record["checks"] if c["kind"] != "shown_fault"]  # est_a is given back
    record["removed_quantities"].remove("est_a")
    (root / "needs" / "RESULT_CHECK.json").write_text(json.dumps(record), encoding="utf-8")
    typed = {"removed_quantities": ["corr_ab"], "note": "typed into the code"}
    (root / "needs" / "TYPED_RESULTS_CHECK.json").write_text(json.dumps(typed), encoding="utf-8")
    again = _gate_end(engine)[1]
    assert [(c["quantity"], c["rests_on"]) for c in again["checks"]] == [("cover", ["corr_ab"])]
    assert set(result_checks.left_out_by_record(root)) == {"corr_ab", "cover"}


def test_a_number_two_left_out_results_share_is_still_kept_from_the_paper(tmp_path: Path) -> None:
    engine, root = _left_out(tmp_path, [])
    (root / ".fi").mkdir(exist_ok=True)
    (root / ".fi" / "pilot_check.json").write_text(json.dumps({"left_out": [{"metric": "est_a", "says": "never a number"}]}), encoding="utf-8")
    _derived(root, corr_ab={"by_setting": {"noise=0.1": 2.1, "noise=0.2": 0.43}})  # 2.1 is also the number of est_a
    assert _gate_end(engine)[1]["removed_values"] == {"corr_ab": [0.43, 2.1]}


def test_nothing_is_written_when_nothing_was_left_out(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    root = _quest(engine)
    assert engine._what_rests_taken_out({"result_json": RESULT}) == {} and not (root / "needs" / "RESULT_CHECK.json").exists()


LIMITS = {"from": "smallest", "rows": ["mixer"], "columns": "speed", "at": {"step": 0.05},
          "conditions": [[{"metric": "yield", "at_least": 15}], [{"metric": "yield", "at_least": 15}, {"metric": "clarity", "at_least": 0.5}]]}


def test_limits_on_a_left_out_result_are_not_judged(tmp_path: Path) -> None:
    protocol = {**MIXER, "tables": [LIMITS]}
    whole = asked_tables.tables(_records(), protocol)
    assert not whole[1] and "Clarity" in whole[0][0]
    rec = _records()
    rec.left_out = {"clarity": "a test failed"}
    made, wrong, _ = asked_tables.tables(rec, protocol)
    assert len(made) == 1 and "Clarity" not in made[0] and "| M1 | 1 to 2 |" in made[0]  # the limit that stands is still answered
    assert len(wrong) == 1 and "holds no number for clarity" in wrong[0] and "not judged" in wrong[0]
    only = {**MIXER, "tables": [{**LIMITS, "conditions": LIMITS["conditions"][1:]}]}
    made, wrong, _ = asked_tables.tables(rec, only)
    assert made == [] and len(wrong) == 1
    plain = {**MIXER, "tables": [{"shows": ["clarity"], "rows": ["mixer"], "columns": "speed", "at": {"step": 0.05}}]}
    made, wrong, _ = asked_tables.tables(rec, plain)
    assert made == [] and wrong == ["the table of clarity: FI left clarity out of the results (a test failed)"]


def test_limits_on_a_result_no_trial_gave_are_not_judged() -> None:
    protocol = {**MIXER, "metrics": [*MIXER["metrics"], {"id": "colour"}],
                "tables": [{**LIMITS, "conditions": [[{"metric": "yield", "at_least": 15}, {"metric": "colour", "at_least": 1}]]}]}
    made, wrong, _ = asked_tables.tables(_records(), protocol)
    assert made == [] and "holds no number for colour" in wrong[0]
