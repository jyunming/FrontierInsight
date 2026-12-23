"""A result a run gives per value of what it compares inside it at some settings (a sweep, per direction) and once per run at
others (a run from random starting points): FI's record holds it both ways, and the analysis's lists are held to the record of
the setting they name. No model is called."""

from __future__ import annotations

import copy
import random
from collections import Counter
from typing import Any

from core import run_manifest as rm

PROTOCOL: dict[str, Any] = {
    "grid": {"shape": ["a", "b"], "kind": ["sweep", "single"]},
    "in_each_run": {"direction": ["up", "down"]},
    "runs_per_setting": 6,
    "metrics": [{"id": "level", "kind": "mean"}],
}


def _study() -> tuple[dict[str, dict[str, Counter]], dict[str, Any]]:
    """FI's record and the lists of an honest analysis."""
    rng = random.Random(3)
    record: dict[str, dict[str, Counter]] = {}
    listed: dict[str, Any] = {}
    for shape in ("a", "b"):
        for key in (f"shape={shape},kind=sweep,direction=up", f"shape={shape},kind=sweep,direction=down",
                    f"shape={shape},kind=single"):
            values = [round(rng.random(), 6) for _ in range(6)]
            record[key] = {"level": Counter(values)}
            listed[key] = {"level": sum(values) / 6, "level_values": values}
    return record, listed


def _found(record: dict[str, dict[str, Counter]], listed: dict[str, Any]) -> list[Any]:
    pooled: Counter = Counter()
    for by in record.values():
        pooled.update(by["level"])
    return [f for f, _ in rm._value_count_findings(PROTOCOL, {"successful_per_cell": {}}, listed, trial_mode=True,
                                                   recorded={"level": pooled}, recorded_by_cell=record)]


def test_the_lists_of_both_kinds_of_setting_are_the_records_own() -> None:
    record, listed = _study()
    assert _found(record, listed) == []


def test_another_settings_list_at_a_setting_with_one_number_per_run_is_still_found() -> None:
    record, listed = _study()
    listed["shape=a,kind=single"] = copy.deepcopy(listed["shape=b,kind=single"])
    found = _found(record, listed)
    assert any(rm.kind_of(f) == rm.FABRICATED and "shape=a,kind=single" in f for f in found), found


def test_one_directions_list_under_the_other_is_still_found() -> None:
    record, listed = _study()
    listed["shape=a,kind=sweep,direction=up"] = copy.deepcopy(listed["shape=a,kind=sweep,direction=down"])
    assert any(rm.kind_of(f) == rm.FABRICATED for f in _found(record, listed))


def test_a_setting_with_one_number_per_run_left_out_is_still_found_and_named_in_plain_words() -> None:
    record, listed = _study()
    del listed["shape=b,kind=single"]
    found = _found(record, listed)
    assert found and "shape=b,kind=single" in found[0]
    assert rm.PER_RUN not in " ".join(found)


def test_a_mean_without_a_list_at_a_setting_with_one_number_per_run_is_held_to_its_own_trials() -> None:
    record, listed = _study()
    for by in listed.values():
        del by["level_values"]
    assert _found(record, listed) == []
    listed["shape=a,kind=single"]["level"] += 0.1
    assert _found(record, listed)


def test_a_result_the_record_holds_only_one_way_is_owed_as_before() -> None:
    record, _ = _study()
    both = rm.metric_grid(PROTOCOL, "level", record)
    assert both["direction"] == ["up", "down", rm.PER_RUN]
    sweeps = {k: v for k, v in record.items() if "sweep" in k}
    assert rm.metric_grid(PROTOCOL, "level", sweeps)["direction"] == ["up", "down"]
    singles = {k: v for k, v in record.items() if "single" in k}
    assert "direction" not in rm.metric_grid(PROTOCOL, "level", singles)


def test_a_list_under_a_sweep_named_without_its_direction_is_held_to_both_directions() -> None:
    record, listed = _study()
    up, down = (listed.pop(f"shape=a,kind=sweep,direction={d}")["level_values"] for d in ("up", "down"))
    listed["shape=a,kind=sweep"] = {"level": sum(up + down) / 12, "level_values": up + down}
    assert _found(record, listed) == []
    listed["shape=a,kind=sweep"] = {"level": sum(up) / 6, "level_values": up}  # the other direction left out
    found = _found(record, listed)
    assert found and "shape=a,kind=sweep" in found[0]
