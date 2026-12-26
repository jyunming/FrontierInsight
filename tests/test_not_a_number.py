"""A comparison with a value that is not a number is seen where the analysis makes it (core/not_a_number.py)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import types
from pathlib import Path

from core import not_a_number as nan
from core import numeric_warnings as nw
from core.engine_code import CodeStageMixin

# A made-up study: how fast cups of tea cool. One cup's cooling time could not be evaluated (a NaN in the record).
ANALYSIS = '''\
import json, math, os

record = json.load(open(os.environ["FI_TRIALS"]))
times = {c["cell"]["cup"]: c["metrics"]["minutes"]["values"][0] for c in record["cells"]}

def drinkable(minutes):
    return minutes <= 10.0

def guarded(minutes):
    return math.isfinite(minutes) and minutes <= 10.0

def missing(minutes):
    return minutes != minutes

verdict = {cup: drinkable(m) for cup, m in times.items()}
safe = {cup: guarded(m) for cup, m in times.items()}
slowest = max(times.values())
print("RESULT_JSON: " + json.dumps({"drinkable": verdict, "guarded": safe, "missing": {c: missing(m) for c, m in times.items()}}))
'''


def _trials(path: Path, minutes: dict[str, float]) -> None:
    cells = [{"cell": {"cup": cup}, "key": f"cup={cup}", "ok": 1, "failed": 0,
              "metrics": {"minutes": {"values": [v], "trials": [0], "count": 1, "non_finite": int(v != v)}}}
             for cup, v in minutes.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": "fi.trials/v1", "thresholds": {}, "cells": cells}), encoding="utf-8")


def _study(root: Path, minutes: dict[str, float], source: str = ANALYSIS) -> Path:
    (root / "code").mkdir(parents=True)
    (root / "code" / "experiment.py").write_text(source, encoding="utf-8")
    _trials(root / "raw" / "trials.json", minutes)
    return root


def _observer(root: Path) -> dict:
    tool = root / "fi_not_a_number.py"
    tool.write_text(nan.helper_text(), encoding="utf-8")
    env = {**os.environ, "FI_TRIALS": "raw/trials.json"}
    ran = subprocess.run([sys.executable, "-B", str(tool), "code/experiment.py"], cwd=root, env=env, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    return json.loads((root / nan.SITES_NAME).read_text(encoding="utf-8"))


def test_a_comparison_with_a_missing_value_is_named_by_its_line(tmp_path: Path) -> None:
    root = _study(tmp_path / "q", {"a": 8.0, "b": float("nan"), "c": 12.0})
    places = nan.places_of(_observer(root), root / "code")
    lines = {(p["file"], p["line"]): p for p in places}
    source = ANALYSIS.splitlines()
    wanted = {i + 1 for i, text in enumerate(source) if "return minutes <= 10.0" in text or "max(times.values())" in text}
    assert {line for _, line in lines} == wanted
    assert all(p["file"] == "experiment.py" for p in places)
    assert any("minutes <= 10.0" in p["text"] and p["count"] == 1 for p in places)


def test_a_record_with_no_missing_value_and_a_guarded_comparison_say_nothing(tmp_path: Path) -> None:
    whole = _study(tmp_path / "whole", {"a": 8.0, "b": 9.0, "c": 12.0})
    assert nan.places_of(_observer(whole), whole / "code") == []
    guarded = _study(tmp_path / "guarded", {"a": 8.0, "b": float("nan")}, source=(
        "import json, math, os\n"
        "record = json.load(open(os.environ['FI_TRIALS']))\n"
        "values = [c['metrics']['minutes']['values'][0] for c in record['cells']]\n"
        "found = [v for v in values if math.isfinite(v) and v <= 10.0]\n"
        "gap = [v != v for v in values]\n"
        "print('RESULT_JSON: ' + json.dumps({'n': len(found), 'gap': gap}))\n"))
    assert nan.places_of(_observer(guarded), guarded / "code") == []


def test_the_printed_answer_is_the_one_the_run_gives_without_the_observer(tmp_path: Path) -> None:
    root = _study(tmp_path / "q", {"a": 8.0, "b": float("nan")})
    plain = subprocess.run([sys.executable, "-B", "code/experiment.py"], cwd=root, env={**os.environ, "FI_TRIALS": "raw/trials.json"},
                           capture_output=True, text=True).stdout
    _observer(root)
    assert '"b": false' in plain  # the cup that could not be evaluated is shown as not drinkable, with no word that it is missing


def test_a_study_reading_a_missing_value_is_asked_for_a_repair_and_goes_on_when_it_stands() -> None:
    found = nw.NumericWarning(nan.KIND, "experiment.py line 9 asked whether a value that is not a number is less than another, 2 times, and was told no")
    other = nw.NumericWarning("runtime", "overflow encountered in exp")
    text = nw.directive([found])
    assert "line 9" in text and "math.isfinite" in text and "Do not turn the value into a number" in text
    assert "math.isfinite" not in nw.directive([other])
    assert nw.stands_after_repairs(found) and not nw.stands_after_repairs(other)

    def engine(max_repairs: int) -> types.SimpleNamespace:
        cfg = types.SimpleNamespace(engine=types.SimpleNamespace(numeric_warnings="block", exec_reflect_max_iterations=max_repairs))
        return types.SimpleNamespace(config=cfg)

    def state(repairs: int) -> dict:
        return {"exec_result": {"numeric_warnings": [{"kind": found.kind, "text": found.text}, {"kind": other.kind, "text": other.text}]},
                "exec_reflect_history": [{"for": nw.REPAIR_FOR}] * repairs}

    both = CodeStageMixin._numeric_findings(engine(2), state(1))
    assert [w.kind for w in both] == [nan.KIND, "runtime"]  # repairs left: it is repaired for
    after = CodeStageMixin._numeric_findings(engine(2), state(2))
    assert [w.kind for w in after] == ["runtime"]  # repairs spent: the one that stands no longer stops the study; the other does


def test_the_engine_observes_the_analysis_on_its_stored_trials(tmp_path: Path) -> None:
    root = _study(tmp_path / "q", {"a": 8.0, "b": float("nan")})

    class Done:
        def __init__(self, p):
            self.returncode, self.timed_out = p.returncode, False

    class Executor:
        def python_path(self, _root):
            return Path(sys.executable)

        async def execute(self, cmd, cwd=None, timeout_s=60, env=None):
            return Done(await asyncio.to_thread(subprocess.run, cmd, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True))

    engine = types.SimpleNamespace(
        quest_root=root, executor=Executor(), _log=logging.getLogger("t"), _protocol_block=lambda state: {}, _last_exec_env={},
        config=types.SimpleNamespace(engine=types.SimpleNamespace(numeric_warnings="block")))
    found = asyncio.run(CodeStageMixin._observe_not_a_number(engine, {}, 1.0))
    assert [w.kind for w in found] == [nan.KIND, nan.KIND]
    assert "experiment.py line" in found[0].text
    saved = json.loads((root / "needs" / nan.RECORD_NAME).read_text(encoding="utf-8"))
    assert len(saved["places"]) == 2
    assert not (root / ".fi" / "not_a_number").exists()  # the copy it ran in is gone
    # the study with its record whole is observed and says nothing, and the saved note says so too
    _trials(root / "raw" / "trials.json", {"a": 8.0, "b": 9.0})
    assert asyncio.run(CodeStageMixin._observe_not_a_number(engine, {}, 1.0)) == []
    assert json.loads((root / "needs" / nan.RECORD_NAME).read_text(encoding="utf-8"))["places"] == []
    # a run that was not observed (its results were sent back, say) leaves no note of an older run's code
    _trials(root / "raw" / "trials.json", {"a": 8.0, "b": float("nan")})
    assert len(asyncio.run(CodeStageMixin._observe_not_a_number(engine, {}, 1.0))) == 2
    assert asyncio.run(CodeStageMixin._observe_not_a_number(engine, {}, 1.0, observe=False)) == []
    assert not (root / "needs" / nan.RECORD_NAME).exists()


def test_the_observer_and_every_path_of_its_command_lie_in_the_folder_the_analysis_runs_in(tmp_path: Path) -> None:
    """A container sees only the folder it runs in (its working folder): a helper beside it would never run there."""
    root = _study(tmp_path / "q", {"a": 8.0, "b": float("nan")})
    seen: dict = {}

    class Done:
        returncode, timed_out = 1, False

    class Executor:
        def python_path(self, _root):
            return Path(sys.executable)

        async def execute(self, cmd, cwd=None, timeout_s=60, env=None):
            run = Path(cwd).resolve()
            seen["cwd"] = run
            seen["paths"] = [Path(a) for a in cmd[1:] if a != "-B" and not a.startswith("-")]
            seen["exists"] = [(run / p).is_file() if not p.is_absolute() else p.is_file() for p in seen["paths"]]
            return Done()

    engine = types.SimpleNamespace(
        quest_root=root, executor=Executor(), _log=logging.getLogger("t"), _protocol_block=lambda state: {}, _last_exec_env={},
        config=types.SimpleNamespace(engine=types.SimpleNamespace(numeric_warnings="block")))
    asyncio.run(CodeStageMixin._observe_not_a_number(engine, {}, 1.0))
    run = seen["cwd"]
    assert len(seen["paths"]) == 2 and all(seen["exists"])
    for p in seen["paths"]:
        assert not p.is_absolute() or run in (p.resolve(), *p.resolve().parents)
        assert ".." not in p.parts
    from core.execution import _to_container  # the way the container's command is written: only what is under the folder maps
    for p in seen["paths"]:
        assert _to_container(str(p), str(run)).startswith("/work") or not p.is_absolute()
