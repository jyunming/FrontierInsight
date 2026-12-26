"""The request to repair a known-answer check says which settings of its case the code never used (core/trial_runner.py
``unused_settings``, core/oracle_check.py ``unread_words``), and a check that fails for real gets a repair even when earlier
repairs went to checks that could not be run (core/engine_code.py, the request the gate keeps).

The real case: a repair gave a simulation silent defaults for settings its checks name; three checks then failed only
because the code ignored one setting of their case, and nothing told the repair so.
FI's harness records which settings the code asked for; these tests use a neutral made-up simulation and the real trial
runner in its own process. No model is called.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from core import oracle_check, trial_runner
from core.execution import SharedInterpreterExecutor

# ``scale`` is read from the case; ``shift`` is not (the code uses its own 1.0); ``mode`` is a setting the study varies that
# the code takes a default for when the case leaves it out.
SIMULATION = '''
def run_cell(cell):
    scale = cell["scale"]
    mode = cell.get("mode", "plain")
    return {"y": scale * 2.0 + 1.0, "z": 5.0 if mode == "plain" else 7.0}
'''

PROTOCOL = {"grid": {"scale": [1.0, 2.0], "mode": ["plain", "fancy"], "fixed_part": [4.0]}}


def _check(name: str, case: dict[str, Any], expected: float, measure: str = "y") -> dict[str, Any]:
    return {"name": name, "kind": "special_case", "check": name, "expected": expected, "tolerance": 1e-6, "case": case,
            "measure": measure, "reference": "derivation: y = 2 * scale + 1"}


def _measure(tmp_path: Path, oracles: list[dict[str, Any]], code: str = SIMULATION,
             protocol: dict[str, Any] | None = PROTOCOL) -> tuple[list[dict[str, Any]], list[str]]:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True, exist_ok=True)
    (root / "code" / "simulate.py").write_text(code, encoding="utf-8")
    checks, problems, _ = asyncio.run(trial_runner.measure_oracles(
        SharedInterpreterExecutor(python_version="3.11"), sys.executable, root, "code/simulate.py", oracles,
        timeout_s=300, in_each_run=None, most_trials=4, protocol=protocol))
    return checks, problems


def test_a_setting_the_case_names_and_the_code_never_asks_for_is_recorded_on_the_check(tmp_path: Path) -> None:
    named = _check("named", {"scale": 3.0, "shift": 9.0}, 7.0)
    plain = _check("plain", {"scale": 3.0}, 7.0)
    checks, problems = _measure(tmp_path, [named, plain])
    assert not problems, problems
    by = {c["name"]: c for c in checks}
    assert by["named"]["unread"] == ["shift"] and "unread" not in by["plain"]
    # the code took its own value for the setting the study varies and the case leaves out
    assert by["named"]["defaults"] == ["mode"] and by["plain"].get("defaults") is None


def test_a_setting_the_study_holds_at_the_same_value_in_every_run_is_not_part_of_what_the_case_says(tmp_path: Path) -> None:
    held = _check("held", {"scale": 3.0, "fixed_part": 4.0}, 7.0)
    other = _check("other value", {"scale": 3.0, "fixed_part": 5.0}, 7.0)
    checks, problems = _measure(tmp_path, [held, other])
    assert not problems, problems
    by = {c["name"]: c for c in checks}
    assert "unread" not in by["held"] and by["other value"]["unread"] == ["fixed_part"]


def test_a_design_variable_named_at_its_baseline_value_is_still_what_the_case_says() -> None:
    protocol = {"optimisation": {"design_variables": [{"name": "width", "kind": "continuous", "low": 0.0, "high": 4.0}],
                                 "baseline": {"values": {"width": 1.0}}, "fixed": {"load": 2.0}}}
    rows = [{"status": "ok", "read": ["scale"]}]
    assert trial_runner.unused_settings(rows, {"scale": 3.0, "width": 1.0, "load": 2.0}, protocol)[0] == ["width"]


def test_no_claim_where_the_code_takes_the_whole_case_or_a_run_failed(tmp_path: Path) -> None:
    whole = SIMULATION.replace('scale = cell["scale"]', 'scale = dict(cell)["scale"]')
    checks, _ = _measure(tmp_path, [_check("named", {"scale": 3.0, "shift": 9.0}, 7.0)], whole)
    assert "unread" not in checks[0], "the code reads the case as a whole: which setting it uses cannot be told"
    crash = SIMULATION.replace('mode = cell.get("mode", "plain")', 'raise RuntimeError("boom")')
    checks, problems = _measure(tmp_path, [_check("named", {"scale": 3.0, "shift": 9.0}, 7.0)], crash)
    assert not checks and "could not be run" in problems[0] and "never used" not in problems[0]


def test_a_check_that_is_not_judged_says_which_settings_the_code_never_used(tmp_path: Path) -> None:
    lacking = _check("lacking", {"scale": 3.0, "shift": 9.0}, 7.0, measure="w")
    checks, problems = _measure(tmp_path, [lacking])
    assert not checks and len(problems) == 1
    assert "'shift'" in problems[0] and "never used" in problems[0] and "must take every setting of the case" in problems[0]


def _reported(*rows: tuple[str, float, list[str], list[str]]) -> dict[str, Any]:
    return {"engine_measured": True, "checks": [
        {"name": n, "value": v, "measured_by": "engine", **({"unread": u} if u else {}), **({"defaults": d} if d else {})}
        for n, v, u, d in rows]}


def test_a_failed_check_names_the_settings_the_code_never_used() -> None:
    oracles = [_check("fails", {"scale": 3.0, "shift": 9.0}, 7.0), _check("passes", {"scale": 3.0, "shift": 9.0}, 7.0)]
    reported = _reported(("fails", 8.0, ["shift"], ["mode"]), ("passes", 7.0, ["shift"], ["mode"]))
    assert [j["passed_by_engine"] for j in oracle_check.judged(oracles, reported)] == [False, True]
    assert [j["unread"] for j in oracle_check.judged(oracles, reported)] == [["shift"]] * 2, "kept on the record of a pass too"
    found = oracle_check.problems(oracles, reported, 0)
    assert len(found) == 1
    assert "'shift'" in found[0] and "took its own value for 'mode'" in found[0] and "failed" in found[0]


# --- the gate's repairs: a request for checks that could not run is not one of those a failing check needs ---------------

_ENGINE = pytest.importorskip("tests.test_oracle_gate")


@pytest.mark.asyncio
async def test_repairs_spent_on_a_crash_do_not_leave_the_check_that_then_fails_without_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two repairs allowed. The script crashes twice (two different errors), then runs and fails its check. With one count the
    two crashes used both repairs and the failing check was gone on with unconfirmed; with one request kept
    for a check that runs and fails, it gets its repair, and the third script passes."""
    g = _ENGINE
    crash_a = g._HEAD + 'if os.environ.get("FI_ORACLE") == "1":\n    raise TypeError("first problem")\n' + g._TAIL
    crash_b = g._HEAD + 'if os.environ.get("FI_ORACLE") == "1":\n    raise ValueError("second problem")\n' + g._TAIL
    replies = iter([crash_b, g._FAILING, g._PASSING])
    calls: list[str] = []
    protocol = {**g._PROTOCOL, "oracles": [g.ORACLE]}
    inner = g._fake(calls, implement=crash_a, repair=g._PASSING, protocol=protocol)

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        if g._classify(prompt) == "ExecuteReflect" and "FI_ORACLE=1 to check its oracles" in prompt:
            calls.append("OracleRepair")
            return json.dumps({"code": next(replies), "deps": [], "patch_summary": "next try"})
        return await inner(self, messages, **kw)

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    engine = g.Engine(g._cfg(tmp_path, oracle_repair_attempts=2))
    artifacts = await engine.run()
    assert artifacts.paper_md is not None
    assert calls.count("OracleRepair") == 3
    record = g._record(engine)
    assert record["status"] == "ok", record["status"]
    assert [a["judged"][0]["passed_by_engine"] if a["judged"] else None for a in record["attempts"]] == [None, None, False, True]


@pytest.mark.asyncio
async def test_the_requests_for_checks_that_could_not_run_are_still_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A script that keeps crashing in a new way gets the repairs it always had (two), not more."""
    g = _ENGINE
    crashes = iter([g._HEAD + f'if os.environ.get("FI_ORACLE") == "1":\n    raise ValueError("problem {i}")\n' + g._TAIL for i in range(9)])
    calls: list[str] = []
    protocol = {**g._PROTOCOL, "oracles": [g.ORACLE]}
    inner = g._fake(calls, implement=next(crashes), repair=g._PASSING, protocol=protocol)

    async def fake_chat(self, messages, **kw):  # noqa: ANN001
        prompt = messages[-1]["content"]
        if g._classify(prompt) == "ExecuteReflect" and "FI_ORACLE=1 to check its oracles" in prompt:
            calls.append("OracleRepair")
            return json.dumps({"code": next(crashes), "deps": [], "patch_summary": "next try"})
        return await inner(self, messages, **kw)

    monkeypatch.setattr("core.engine.LLMClient.chat", fake_chat)
    engine = g.Engine(g._cfg(tmp_path, oracle_repair_attempts=2))
    await engine.run()
    assert calls.count("OracleRepair") == 2
