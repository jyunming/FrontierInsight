"""A yes/no result that turns on where the plan put its cut-off is said to the analysis and the writer (core/cut_off.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import cut_off, frozen_protocol

PLAN = {"thresholds": {"tall": 0.2, "rounds": 3},
        "metrics": [{"id": "grew", "label": "Plants that grew", "kind": "proportion"},
                    {"id": "height", "label": "Height", "kind": "mean"}]}


def _cell(dose: float, heights: list[float], *, grew: Any = None, extra: dict[str, list[float]] | None = None) -> dict[str, Any]:
    flags = [1 if h > 0.2 else 0 for h in heights] if grew is None else grew
    columns = {"height": heights, "grew": flags, **(extra or {})}
    return {"cell": {"dose": dose, "pot": "clay"}, "key": f"dose={dose},pot=clay", "ok": len(heights),
            "metrics": {k: {"values": v, "trials": list(range(len(v)))} for k, v in columns.items()}}


def _record(near: float = 0.19) -> dict[str, Any]:
    """Far below the cut-off, just under it (or at ``near``), far above it."""
    return {"cells": [_cell(d, [mid + 0.0001 * i for i in range(20)]) for d, mid in ((1, 0.02), (2, near), (3, 0.9))]}


def _study(root: Path, record: dict[str, Any], plan: dict[str, Any] = PLAN) -> Path:
    (root / "raw").mkdir()
    (root / "raw" / "trials.json").write_text(json.dumps(record), encoding="utf-8")
    frozen_protocol.freeze(root, plan, approved_by="test", source="test")
    return root


def test_the_setting_that_turns_on_the_cut_off_is_found_and_said(tmp_path: Path) -> None:
    [found] = cut_off.find(PLAN, _record())
    assert (found["result"], found["number"], found["cut"], found["side"], found["settings"]) == ("grew", "height", 0.2, "above", 3)
    [moved] = found["moved"]
    assert moved["setting"] == 1 and (moved["lower"], moved["own"], moved["higher"]) == (1.0, 0.0, 0.0)
    said = cut_off.note(_study(tmp_path, _record()))
    assert "dose = 2: 1.00 with the cut-off at 0.15, 0.00 at 0.2, 0.00 at 0.25" in said and "at 1 of 3 settings" in said
    assert "clay" not in said and "dose = 1" not in said and "dose = 3" not in said


def test_nothing_is_said_when_every_setting_is_far_from_the_cut_off(tmp_path: Path) -> None:
    assert [f["moved"] for f in cut_off.find(PLAN, _record(near=0.6))] == [[]]
    assert cut_off.note(_study(tmp_path, _record(near=0.6))) == ""


def test_the_link_holds_in_every_run_or_is_not_made() -> None:
    record = _record()
    record["cells"][2]["metrics"]["grew"]["values"][5] = 0  # one run where the number does not explain the result
    assert cut_off.find(PLAN, record) == []
    few = {"cells": [_cell(1, [0.02] * 30), _cell(2, [0.9] * 5)]}  # five runs on one side: could be chance
    assert cut_off.find(PLAN, few) == []
    assert cut_off.find({**PLAN, "thresholds": {}}, _record()) == []
    assert cut_off.find({**PLAN, "metrics": PLAN["metrics"][1:]}, _record()) == []  # not a result of the plan


def test_a_class_that_repeats_the_result_does_not_hide_the_number(tmp_path: Path) -> None:
    record = _record()
    for cell in record["cells"]:  # the same yes/no written as a class, nowhere near the cut-off
        cell["metrics"]["size_class"] = {"values": [9.0 if h > 0.2 else 0.0 for h in cell["metrics"]["height"]["values"]], "trials": list(range(20))}
    assert [f["number"] for f in cut_off.find(PLAN, record)] == ["height"]
    assert "dose = 2" in cut_off.note(_study(tmp_path, record))


def test_of_two_numbers_that_explain_it_the_one_that_moves_least_is_said() -> None:
    record = _record()
    for cell in record["cells"]:
        cell["metrics"]["weight"] = {"values": [h * 50 if h > 0.2 else h / 50 for h in cell["metrics"]["height"]["values"]], "trials": list(range(20))}
    assert [(f["number"], f["moved"]) for f in cut_off.find(PLAN, record)] == [("weight", [])]


def test_a_value_at_the_cut_off_and_a_negative_cut_off_are_read_right() -> None:
    at = {"cells": [_cell(d, h, grew=[int(x >= 0.2) for x in h]) for d, h in
                    ((1, [0.01 * i for i in range(20)]), (2, [0.2] * 20), (3, [0.5 + 0.01 * i for i in range(20)]))]}
    [found] = cut_off.find(PLAN, at)
    assert found["side"] == "at or above" and [m["setting"] for m in found["moved"]] == [1]
    below = {"cells": [_cell(d, h, grew=[int(x > -0.2) for x in h]) for d, h in
                       ((1, [-0.9 - 0.01 * i for i in range(20)]), (2, [-0.19 + 0.0001 * i for i in range(20)]))]}
    [found] = cut_off.find({**PLAN, "thresholds": {"low": -0.2}}, below)
    assert [(m["lower"], m["own"], m["higher"]) for m in found["moved"]] == [(1.0, 1.0, 0.0)], "-0.25 is the lower one"


def test_a_value_whose_run_is_not_known_is_not_used() -> None:
    record = _record()
    for cell in record["cells"]:
        cell["metrics"]["height"]["trials"] = [None] * 20
    assert cut_off.find(PLAN, record) == []


def test_settings_past_the_list_are_counted_and_not_called_steady(tmp_path: Path) -> None:
    many = {"cells": [_cell(d, [0.19 + 0.0001 * i for i in range(20)]) for d in range(15)] + [_cell(99, [0.9] * 20)]}
    said = cut_off.note(_study(tmp_path, many))
    assert "at 15 of 16 settings" in said and "and 3 more settings, not listed here" in said and "not among these" in said


def test_the_two_sides_of_one_cut_off_are_said_once(tmp_path: Path) -> None:
    plan = {**PLAN, "metrics": [*PLAN["metrics"], {"id": "stayed_small", "kind": "proportion"}]}
    record = _record()
    for cell in record["cells"]:
        cell["metrics"]["stayed_small"] = {"values": [1 - v for v in cell["metrics"]["grew"]["values"]], "trials": list(range(20))}
    said = cut_off.note(_study(tmp_path, record, plan))
    assert said.count("dose = 2") == 1 and "The same settings hold for `stayed_small`" in said


@pytest.mark.parametrize("record", [{}, {"cells": None}, {"cells": [None, {"metrics": 3}, {"metrics": {"grew": {"values": ["x", None]}}}]}])
def test_a_record_it_cannot_read_says_nothing(tmp_path: Path, record: Any) -> None:
    assert cut_off.note(_study(tmp_path, record)) == ""
    assert cut_off.note(tmp_path / "nowhere") == ""


def test_the_writer_is_given_the_note(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from core.engine import Engine

    root = _study(tmp_path, _record())
    stub = SimpleNamespace(quest_root=root)
    for name in ("_result_checks_note", "_static_checks_note", "_no_difference_note"):
        setattr(stub, name, lambda: "")
    stub._cannot_repair_problems = lambda: []
    stub._withhold_left_out_values = lambda text: text
    assert cut_off.note(root) in Engine._run_checks_note(stub)
