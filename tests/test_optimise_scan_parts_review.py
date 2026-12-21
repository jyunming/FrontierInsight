"""The second look at a search's coarse scan in parts (tests/test_optimise_scan_parts.py): a part that leaves a value of
the scan unrun loses only the parts, not the search; what each evaluation goes through is read as strictly as a
measurement's; a run's numbers per value are not designs of their own; ``code/run.py`` scans what FI scanned."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

from core import code_project
from core import in_run
from core import optimisation_plan as op
from core import optimise_search as osearch
from tests.test_optimise_runner import BLOCK
from tests.test_optimise_scan_parts import PARTS, _parts


def test_a_part_that_leaves_a_value_unrun_loses_the_parts_not_the_search() -> None:
    one_part = _parts(sub_studies=[{"name": "spread", "vary": ["spread"], "hold": {"kind": "spread", "offset": 0.0}}])
    _, why = op.normalize(one_part)
    assert why and why.startswith("`protocol.optimisation.sub_studies`") and "would never be run" in why
    repaired, notes = op.repair(one_part)
    assert repaired is not None, notes
    assert "sub_studies" not in repaired and repaired["design_variables"], "the search stays; only its parts go"


def test_what_each_evaluation_goes_through_is_read_as_a_measurement_s() -> None:
    for bad, words in (({"case": [1, 1]}, "same value twice"), ({"case": [1, "a"]}, "mixes names and numbers"),
                       ({"mesh": [0.5, 0.25]}, "numerical setting")):
        _, why = op.normalize({**BLOCK, "in_each_run": bad})
        assert why and words in why and why.startswith("`protocol.optimisation.in_each_run"), (bad, why)
    block, why = op.normalize({**BLOCK, "in_each_run": {"case": ["a", "b"]}})
    assert why is None and block["in_each_run"] == {"case": ["a", "b"]}


def test_a_run_s_numbers_per_value_are_not_designs_of_their_own() -> None:
    block, why = op.normalize({**BLOCK, "in_each_run": {"case": [1, 2]}, "grid": {"x": [-1.0, 1.0]}})
    assert why is None
    cells = []
    for x in (-1.0, 1.0):
        cell = {"x": x, "y": 0.0, "scale": 1.0, "mesh": 0.5}
        cells.append({"cell": cell, "ok": True, "failed": 0, "metrics": {"f": {"values": [x * x]}}})
        cells += [{"cell": {**cell, "case": c}, "level": {"case": c}, "ok": True, "failed": 0,
                   "metrics": {"f_case": {"values": [c * x]}}} for c in (1, 2)]
    rows = osearch.scan_rows({"cells": cells}, block)
    assert [r["design"]["x"] for r in rows] == [-1.0, 1.0]


def test_code_run_py_scans_the_parts_and_gives_each_cell_what_it_goes_through(tmp_path, monkeypatch) -> None:
    block, why = op.normalize(_parts(in_each_run={"case": [1.0, 2.0]}))
    assert why is None, why
    namespace: dict[str, Any] = {"__name__": "fi_run_py", "__file__": str(tmp_path / "run.py")}
    exec(compile(code_project.RUN_SOURCE, "run.py", "exec"), namespace)  # noqa: S102 -- FI's own file
    (tmp_path / "raw").mkdir()
    namespace["WORK"] = tmp_path
    asked: list[dict[str, Any]] = []

    def fake_run_trials(study: dict[str, Any]) -> dict[str, Any]:
        asked.append(json.loads(json.dumps(study)))
        return {"schema": "fi.trials/v1", "cells": []}

    namespace["run_trials"] = fake_run_trials
    fake = types.ModuleType("fi_search")
    fake.scan_rows = lambda summary, blk, **kw: []
    fake.design_from = lambda summary, rec, blk, results, **kw: summary
    fake.run_sync = lambda blk, evaluate, **kw: (kw["scan_step"](osearch.scan_grid(blk)), {"rows": [{"status": "ok"}]})[1]
    fake.best_design = lambda outcome, blk, **kw: {"says": "done"}
    fake.ledger_lines = lambda outcome, blk: []
    fake.each_of = osearch.each_of
    monkeypatch.setitem(sys.modules, "fi_search", fake)
    namespace["search"]({"optimisation": block, "entry": "run_cell"})
    assert len(asked) == 1
    study = asked[0]
    assert study["sub_studies"] == PARTS["sub_studies"]
    assert study["in_each_run"] == {"case": [1.0, 2.0]}
    assert "case" not in study["grid"], "what each run goes through is not a setting of the scan"
    # The settings run.py lists are the parts' settings, the same as FI's own scan.
    assert namespace["cells"](study["grid"], study["sub_studies"]) == osearch.grid_cells(osearch.scan_grid(block))


def test_one_scan_setting_that_cannot_be_read_is_left_out_not_the_scan_and_its_parts() -> None:
    # `level` is a number the scan compares, but the plan does not say the value the search holds it at
    bad = _parts(grid={**PARTS["grid"], "level": [0.3, 0.6]})
    _, why = op.normalize(bad)
    assert why and "scans `level`" in why, "the plan itself is still refused: it must say the held value"
    repaired, notes = op.repair(bad)
    assert repaired is not None and repaired["grid"] == PARTS["grid"], "the other settings of the scan stay"
    assert [s["name"] for s in repaired["sub_studies"]] == ["spread", "offset"], "and so do its parts"
    assert any("`level`" in n and "left out" in n and "protocol.optimisation.fixed" in n for n in notes), notes
    # a part that varies only the setting left out goes with it; the others stay
    alone = _parts(grid={**PARTS["grid"], "level": [0.3, 0.6]},
                   sub_studies=[*PARTS["sub_studies"], {"name": "level", "vary": ["level"], "hold": {"kind": "spread"}}])
    repaired, notes = op.repair(alone)
    assert repaired is not None and [s["name"] for s in repaired["sub_studies"]] == ["spread", "offset"], notes
    # what stays of a part is exact: the setting is taken out of its vary and hold, nothing is added
    both = _parts(grid={**PARTS["grid"], "level": [0.3, 0.6]},
                  sub_studies=[{"name": "spread", "vary": ["spread", "level"], "hold": {"kind": "spread", "offset": 0.0, "level": 0.3}},
                               PARTS["sub_studies"][1]])
    repaired, _notes = op.repair(both)
    assert repaired is not None and repaired["sub_studies"][0]["vary"] == ["spread"]
    assert repaired["sub_studies"][0]["hold"] == {"kind": "spread", "offset": 0.0}
    # known positive: a scan of that one setting alone is left out whole, as before
    only, _notes = op.repair({**BLOCK, "grid": {"level": [0.3, 0.6]}})
    assert only is not None and "grid" not in only
    # and a design variable's own scan values that cannot be used still cost the whole scan, as before
    outside, _notes = op.repair({**BLOCK, "grid": {"x": [0.0, 9.0], "y": [0.0, 1.0]}})
    assert outside is not None and "grid" not in outside


_PER_VALUE_SUMMARY = {"cells": [{
    "level": {"x": 2.0, "method": "a"},
    "cell": {"y": 2, "x": 2.0, "method": "a"},
    "ok": 3, "planned": 3,
    "metrics": {"err": {"values": [1.0, 3.0, 2.0]}},
}]}


def test_the_copied_search_reads_per_value_rows_without_the_fi_package(tmp_path: Path) -> None:
    """code/fi_search.py runs alone beside run.py with no ``core`` package, so the per-value rows it reads must not need one.
    The copy's import of ``core.in_run`` raised ImportError here."""
    shutil.copy(Path(osearch.__file__), tmp_path / "fi_search.py")
    (tmp_path / "summary.json").write_text(json.dumps(_PER_VALUE_SUMMARY), encoding="utf-8")
    script = ("import json, fi_search as s; summary = json.load(open('summary.json', encoding='utf-8')); "
              "print(json.dumps(s._per_value(summary, {'cell': {'y': 2}}, 'err')))")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"x=2.0,method=a": 2.0}


def test_the_private_level_key_writes_the_same_text_as_in_run_level_key() -> None:
    levels = [{"x": 1}, {"x": 2.0}, {"x": 0.25}, {"method": "a"}, {"x": [1.0, 2.5], "method": "a"}, {"x": 1, "y": "b"}]
    for level in levels:
        assert osearch._level_key(level) == in_run.level_key(level), level
