"""How finely a result is recorded is read from the runs and said to the analysis and the writer (core/value_steps.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import frozen_protocol, value_steps

PLAN = {"metrics": [{"id": "reach", "label": "Reach"}, {"id": "mass", "label": "Mass"}]}


def _record(reach: list[float], runs: int = 1) -> dict[str, Any]:
    return {"cells": [{"cell": {"dose": i}, "key": f"dose={i}", "ok": runs,
                       "metrics": {"reach": {"values": [v] * runs}, "mass": {"values": [0.1 + v / 7 + 0.013 * i * i] * runs}}}
                      for i, v in enumerate(reach)]}


@pytest.mark.parametrize("values,step", [
    ([0, 10, 20, 20, 40, 40, 70, 70, 10, 0, 20, 40], 10),          # every sweep step of 5 counted on both sides
    ([0.1 + 0.3 * k for k in (0, 1, 1, 3, 5, 5, 0, 1, 3, 3, 5, 0)], 0.3),
    ([4, 10, 10, 4, 25, 25, 4, 10, 25, 4, 10, 25], 3),               # no two neighbours are one step apart
    ([1, 2, 3, 3, 2, 1, 5, 5, 1, 2, 3, 5], None),                    # a count
    ([0, 1] * 10, None),
    ([0, 10, 20, 30], None),                                         # too few
    ([k * 1.37 + k * k * 0.01 for k in range(20)], None),            # hardly any repeated
    ([0.5, 0.5 + 1e-16 * 3, 0.5 + 1e-15] * 6, None),                 # the last digits of one number
    ([0.0, 2.0 ** -53, 3 * 2.0 ** -53] * 6, None),                   # what is left of a difference that is 0
    ([0.0, 1.6e-19, 4.8e-19] * 6, 1.6e-19),                          # a small unit is a step like any other
])
def test_the_step_is_read_from_the_values(values: list[float], step: float | None) -> None:
    got = value_steps.step([float(v) for v in values])
    assert got == (pytest.approx(step) if step else None)


def test_the_note_names_the_step_of_a_result_measured_once_at_each_setting(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(frozen_protocol, "protocol_of", lambda root: PLAN)
    (tmp_path / "raw").mkdir()
    reach = [0, 10, 20, 20, 40, 40, 70, 70, 10, 0, 20, 40]
    assert value_steps.note(tmp_path) == ""
    (tmp_path / "raw" / "trials.json").write_text(json.dumps(_record(reach)), encoding="utf-8")
    assert "`reach` moves by 10." in value_steps.note(tmp_path) and "`mass`" not in value_steps.note(tmp_path)
    (tmp_path / "raw" / "trials.json").write_text(json.dumps(_record(reach, runs=3)), encoding="utf-8")
    assert value_steps.note(tmp_path) == "", "a mean of several runs lies between the steps"
    (tmp_path / "raw" / "trials.json").write_text("{", encoding="utf-8")
    assert value_steps.note(tmp_path) == ""
