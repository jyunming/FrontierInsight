"""Which results the study's own analysis asks FI's record for (core/record_reads.py): an analysis that reads a result
under a name no trial returned reports 0 for it, and is found on the small run. A neutral made-up study, run for real."""
from __future__ import annotations

import asyncio
import copy
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import pytest

from core import pipeline_gate, record_reads, small_run

PROTOCOL = {"metrics": [{"id": "hit_rate", "role": "result", "returned": "each_run"},
                        {"id": "spread", "role": "diagnostic", "returned": "each_run"}], "grid": {"w": [1, 2]}}
RECORD = {"settings": [{"planned": 3, "ok": 3, "failed": 0}], "returned": ["hit_rate", "spread"]}


def _analysis(read: str) -> str:
    return f"""import json, os
import sys
data = json.load(open(os.environ["FI_TRIALS"]))
out = {{}}
for c in data["cells"]:
    m = c["metrics"]
    {read}
    out[str(c["cell"]["w"])] = sum(v) / len(v) if v else 0.0
print("RESULT_JSON: " + json.dumps({{"rate": out}}))
"""


def _gate(tmp_path: Path, read: str) -> pipeline_gate.GateResult:
    code, raw = tmp_path / "quest" / "code", tmp_path / "quest" / "raw"
    code.mkdir(parents=True)
    raw.mkdir()
    (code / "experiment.py").write_text(_analysis(read), encoding="utf-8")
    metric = {"values": [1.0, 0.0, 1.0], "count": 3, "total": 2.0, "non_finite": 0}
    (raw / "trials.json").write_text(json.dumps({"cells": [
        {"cell": {"w": w}, "key": f"w={w}", "planned": 3, "ok": 3, "failed": 0,
         "metrics": {"hit_rate": metric, "spread": metric}} for w in (1, 2)]}), encoding="utf-8")
    return asyncio.run(pipeline_gate.analysis_gate(tmp_path / "quest", code, None, python=sys.executable, search=False))


def _faults(got: pipeline_gate.GateResult, record: dict[str, Any] = RECORD) -> list[small_run.Fault]:
    return small_run.names_not_returned(PROTOCOL, record, got.reads)


def test_an_analysis_that_keeps_an_old_name_is_found(tmp_path: Path) -> None:
    got = _gate(tmp_path, 'v = m.get("hit", {}).get("values", [])')
    assert got.ok, "it runs from start to end and reports 0"
    [fault] = _faults(got)
    assert fault.send and fault.script == "experiment.py"
    assert "`hit`, which no trial returned" in fault.why and "neither reads nor reports `hit_rate`" in fault.why
    assert _faults(got, {"settings": [{"planned": 3, "ok": 2, "failed": 1}]}) == [], "a failed trial might have returned it"


@pytest.mark.parametrize("read", [
    'v = m["hit_rate"]["values"]',
    'v = (m.get("hit") or m.get("hit_rate"))["values"]',            # another name tried first
    'v = m["hit_rate"]["values"] if "hit" not in m else []',
    'v = {k: x["values"] for k, x in m.items()}.get("hit", [])',    # taken as a whole: what is used is not seen
    'v = dict(m).get("hit", {}).get("values", [])',
    'v = m["spread"]["values"]; out["hit_rate"] = 1.0 if m.get("hit") is None else 0.0',  # worked out from another result
])
def test_an_analysis_that_reads_the_result_or_takes_the_whole_record_is_left_alone(tmp_path: Path, read: str) -> None:
    assert _faults(_gate(tmp_path, read)) == []


def test_a_result_that_is_not_read_is_no_fault_of_a_name(tmp_path: Path) -> None:
    got = _gate(tmp_path, 'v = m["spread"]["values"]')
    assert got.reads == {"asked": ["spread"], "returned": ["hit_rate", "spread"], "reported": ["1", "2", "rate"]} and _faults(got) == []


def test_the_watch_changes_nothing_the_analysis_sees(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": [{"metrics": {"a": 1}}, {"metrics": None}, 3]}), encoding="utf-8")
    env: dict[str, str] = {}
    record_reads.watch(tmp_path, env)
    assert record_reads.read(tmp_path, "RESULT_JSON: {}") == {}, "nothing ran: no claim"
    space: dict[str, Any] = {}
    import os

    before, os.environ[record_reads.OUT_ENV] = json.loads, str(tmp_path / "x.json")
    try:
        exec(record_reads.WATCH, space)
        got = json.loads('{"cells": [{"metrics": {"a": 1, "b": 2}}]}')["cells"][0]["metrics"]
        assert got == {"a": 1, "b": 2} and dict(got) == {"a": 1, "b": 2} and json.loads(json.dumps(got)) == got
        assert type(copy.deepcopy(got)) is dict and pickle.loads(pickle.dumps(got)) == {"a": 1, "b": 2}
        assert isinstance(got, dict) and len(got) == 2 and list(got) == ["a", "b"] and got.get("c", 5) == 5
        with pytest.raises(KeyError):
            got["c"]
    finally:
        json.loads = before
        import atexit

        atexit.unregister(space["_write"])


# ---- the numbers it prints from what it read (core/reported_settings.py) ----------------------------------------------------


OWN = """import json, os
kept = {}
for c in json.load(open(os.environ["FI_TRIALS"]))["cells"]:
    READ
print("RESULT_JSON: " + json.dumps({"by_dose": {str(d): {str(n): {"hit_rate": sum(v) / len(v) if v else 0.0}}
                                                for (d, n), v in kept.items()}}))
"""
DOSE = {"metrics": [{"id": "hit_rate", "kind": "proportion", "role": "result", "estimand": "the share of trials that hit", "unit": "trial"}],
        "grid": {"dose": [0.5, 1.5, 3.0], "size": [10, 50, 90]}}


def _small(tmp_path: Path, read: str) -> pipeline_gate.GateResult:
    """A small run: each value of each setting once, and beside each setting an entry of a part of the trial."""
    code, raw = tmp_path / "quest" / "code", tmp_path / "quest" / "raw"
    code.mkdir(parents=True)
    raw.mkdir()
    (code / "experiment.py").write_text(OWN.replace("READ", read), encoding="utf-8")
    cells = []
    for dose, size, values in ((0.5, 10, [0.0, 0.0, 1.0]), (1.5, 50, [1.0, 0.0, 1.0]), (3.0, 90, [1.0, 1.0, 1.0])):
        entry = {"planned": 3, "ok": 3, "failed": 0}
        cells.append({"cell": {"dose": dose, "size": size}, "key": f"dose={dose},size={size}", **entry,
                      "metrics": {"hit_rate": {"values": values, "trials": [0, 1, 2]}}})
        cells.append({"cell": {"dose": dose, "size": size, "part": "front"}, "key": f"dose={dose},size={size},part=front",
                      "level": {"part": "front"}, **entry, "metrics": {"depth": {"values": [1.0, 2.0, 3.0], "trials": [0, 1, 2]}}})
    (raw / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return asyncio.run(pipeline_gate.analysis_gate(tmp_path / "quest", code, DOSE, python=sys.executable, search=False))


def test_an_analysis_whose_numbers_the_small_runs_trials_contradict_is_sent_back(tmp_path: Path) -> None:
    key = 'kept[(c["cell"]["dose"], c["cell"]["size"])] = '
    got = _small(tmp_path, key + 'c["metrics"].get("hit_rate", {}).get("values", [])')
    assert got.ok and _faults(got) == [], "it runs to its end and asks for the result by its name"
    [fault] = small_run.values_contradicted(got.contradicted)
    assert fault.send and fault.script == "experiment.py" and fault.key == "analysis:printed_values"
    assert "`hit_rate` at dose=3, size=90: printed 0, FI's record of the 3 trials there gives 1" in fault.why
    assert pipeline_gate.GateResult(**got.record()).contradicted == got.contradicted
    right = _small(tmp_path / "right", 'if "hit_rate" in c["metrics"]: ' + key + 'c["metrics"]["hit_rate"]["values"]')
    assert right.ok and right.contradicted == [] and small_run.values_contradicted(right.contradicted) == []
