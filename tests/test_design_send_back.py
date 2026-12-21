"""FI sends the simulation back once when its scan rows compute their own design instead of the one FI gives them.

FI records what the code took the value of in every call (core/in_run.py ``Cell``). A search-kind call (FI's search asks
for one design) that takes the value of a design variable, beside scan-kind rows at the same alternative that take the
value of none of it, means the scan rows run a search of their own inside each row: their results are not of the design
FI gave them. The small run (core/small_run.py ``design_faults``) and, for an alternative the small run did not judge,
the coarse scan of the search (core/optimise.py ``run_search``) find it on the rows that finished, so a setting cut by
the time limit still tells; the simulation is sent back once per quest, told that FI's search replaces the in-row search.
Neutral made-up topic only (a cooling plate with ribs and slots, two layouts).
"""
from __future__ import annotations

import asyncio
import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from core import optimisation_plan as op
from core import optimise, optimise_search, small_run, trial_runner
from core.execution import SharedInterpreterExecutor
from tests.test_optimise_runner import LocalExecutor

NAMES = ["rib", "slot"]


def _row(read: list[str], status: str = "ok", tested: list[str] | None = None) -> dict[str, Any]:
    return {"trial": 0, "status": status, "read": read, **({"tested": tested} if tested else {})}


# --- the rows that finished tell, a cut trial does not hide them --------------------------------------------------------


def test_the_rows_that_finished_tell_what_was_read_when_another_trial_was_cut() -> None:
    rows = [_row(["layout"]), {"status": "cut"}, {"status": "cut"}]
    assert trial_runner.design_read_facts(rows, NAMES)["measurable"] is False, "the default keeps PR 1's rule"
    facts = trial_runner.design_read_facts(rows, NAMES, finished=True)
    assert facts["measurable"] is True and facts["never"] == NAMES and facts["read"] == []


def test_a_failed_trial_still_counts_its_reads_and_no_finished_row_makes_no_claim() -> None:
    facts = trial_runner.design_read_facts([_row(["layout"]), _row(["rib"], status="failed")], NAMES, finished=True)
    assert facts["measurable"] and facts["read"] == ["rib"] and facts["never"] == ["slot"]
    assert not trial_runner.design_read_facts([{"status": "cut"}], NAMES, finished=True)["measurable"]
    assert not trial_runner.design_read_facts([{**_row(["layout"]), "read_all": True}], NAMES, finished=True)["measurable"]
    assert not trial_runner.design_read_facts([_row([])], NAMES, finished=True)["measurable"]
    tested = trial_runner.design_read_facts([_row(["layout", "rib"], tested=["rib"])], NAMES, finished=True)
    assert tested["never"] == NAMES, "a key only tested with `in` is not a value the code used"


def test_the_rule_flags_what_a_search_call_read_and_no_scan_row_did() -> None:
    scan = {"measurable": True, "read": [], "never": NAMES, "why": ""}
    search = {"measurable": True, "read": NAMES, "never": [], "why": ""}
    assert optimise_search.design_unread_at(scan, search) == NAMES
    assert optimise_search.design_unread_at({**scan, "read": ["rib"], "never": ["slot"]}, search) == ["slot"]
    assert optimise_search.design_unread_at(scan, {**search, "read": [], "never": NAMES}) == [], "a design-free alternative"
    assert optimise_search.design_unread_at({**scan, "measurable": False, "never": []}, search) == []
    assert optimise_search.design_unread_at(scan, {**search, "measurable": False, "read": []}) == []
    assert optimise_search.design_unread_at(scan, None) == []


# --- the small run --------------------------------------------------------------------------------------------------------

#: The plate's search: the layout the plan holds (``open``) has no design to search; ``tuned`` has two design variables.
BLOCK: dict[str, Any] = {
    "objective": {"quantity": "loss", "direction": "minimise", "unit": "W"},
    "design_variables": [{"name": "rib", "low": 0.0, "high": 4.0, "kind": "continuous", "unit": "mm"},
                         {"name": "slot", "low": 0.0, "high": 4.0, "kind": "continuous", "unit": "mm"}],
    "baseline": {"values": {"rib": 1.0, "slot": 1.0}, "source": "the plate in use"},
    "fixed": {"layout": "open"},
    "grid": {"layout": ["open", "tuned"]},
    "evaluation_budget": {"starts": 1, "per_start": 4},
}

_HEAD = ("import os, time\n"
         "def _loss(rib, slot):\n"
         "    return (rib - 2.0) ** 2 + (slot - 3.0) ** 2 + 1.0\n")
#: Scan rows at ``tuned`` run their own search over the design and never take the value FI gives them.
SEARCHES_IN_ROW = _HEAD + (
    "def run_trial(cell, trial_id, seed):\n"
    "    if cell['layout'] == 'open':\n"
    "        return {'loss': 5.0}\n"
    "    if os.environ.get('FI_CELL_KIND', 'check') == 'search':\n"
    "        return {'loss': _loss(float(cell['rib']), float(cell['slot']))}\n"
    "    return {'loss': min(_loss(r / 2.0, s / 2.0) for r in range(9) for s in range(9))}\n")
#: Every call computes the design it is given.
COMPUTES_GIVEN = _HEAD + (
    "def run_trial(cell, trial_id, seed):\n"
    "    if cell['layout'] == 'open':\n"
    "        return {'loss': 5.0}\n"
    "    return {'loss': _loss(float(cell['rib']), float(cell['slot']))}\n")
#: As SEARCHES_IN_ROW, but a scan row after the first is slower than the small run's time: its setting is cut.
CUT_AFTER_ONE = _HEAD + (
    "_calls = [0]\n"
    "def run_trial(cell, trial_id, seed):\n"
    "    if cell['layout'] == 'open':\n"
    "        return {'loss': 5.0}\n"
    "    if os.environ.get('FI_CELL_KIND', 'check') == 'search':\n"
    "        return {'loss': _loss(float(cell['rib']), float(cell['slot']))}\n"
    "    _calls[0] += 1\n"
    "    if _calls[0] > 1:\n"
    "        time.sleep(120)\n"
    "    return {'loss': min(_loss(r / 2.0, s / 2.0) for r in range(9) for s in range(9))}\n")
#: Every scan row is slower than the small run's time: no row at ``tuned`` finishes.
CUT_AT_ONCE = CUT_AFTER_ONE.replace("if _calls[0] > 1:", "if _calls[0] > 0:")


def _engine(tmp_path: Path, code: str, block: dict[str, Any] | None = None) -> Any:
    from tests.test_disclosure import _engine as make

    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(code, encoding="utf-8")
    (root / "plan.md").write_text("# Plan\n", encoding="utf-8")
    eng = make(root)
    eng.executor = SharedInterpreterExecutor(python_version=f"{sys.version_info[0]}.{sys.version_info[1]}")
    eng._trial_mode, eng._trial_entries = True, {"run_trial"}  # type: ignore[attr-defined]
    eng._protocol_block = lambda state: {"optimisation": copy.deepcopy(block or BLOCK)}  # type: ignore[assignment]
    return eng


@pytest.mark.usefixtures("this_python")
def test_scan_rows_that_search_on_their_own_are_sent_back_once_with_the_search_replacing_theirs(tmp_path: Path) -> None:
    """The failing input's shape: the plan's held alternative has no design (the search's own call of its baseline reads
    none), and the scan rows at the searched alternative read none of the design while FI's search-kind call there reads
    both. The simulation is sent back once on its own counter, told that FI's search replaces the in-row search, never to
    repair the code to the plan; the same fact after that is a line in plan.md."""
    eng = _engine(tmp_path, SEARCHES_IN_ROW)
    state = {"exec_reflect_iter": eng.config.engine.exec_reflect_max_iterations}
    sent = asyncio.run(eng._small_run_gate(state, sys.executable, {}))
    assert sent is not None, "the scan rows' own search was not sent back"
    result = sent["exec_result"]
    assert result["failed_script"] == "simulate.py" and result["gate_repair"] is True
    text = result["stderr_tail"]
    assert "FI's search replaces the plan's in-row search" in text
    assert "`layout=tuned`" in text and "`rib`" in text and "`slot`" in text
    assert "Repair the code so that it gives what the plan declares" not in text
    record = small_run.read_record(eng.quest_root)
    by_alt = {json.dumps(a["alternative"], sort_keys=True): a for a in record["design_reads"]["alternatives"]}
    tuned = by_alt[json.dumps({"layout": "tuned"})]
    assert tuned["scan"]["never"] == NAMES and tuned["search"]["read"] == NAMES
    assert (eng.quest_root / optimise.UNREAD_SENT).is_file(), "the backstop of the search must not send it again"
    assert asyncio.run(eng._small_run_gate(state, sys.executable, {})) is None
    assert "sent back to be repaired once" in (eng.quest_root / "plan.md").read_text(encoding="utf-8")


@pytest.mark.usefixtures("this_python")
def test_a_small_run_of_the_same_code_made_without_the_search_calls_is_judged_from_its_rows(tmp_path: Path) -> None:
    """A repair's check runs the small run without the search's own calls; the gate that reads that record back makes them
    and judges the rows on disk, as a new run's."""
    eng = _engine(tmp_path, SEARCHES_IN_ROW)
    first = asyncio.run(eng._small_run({"exec_reflect_iter": 0}, sys.executable, {}, baseline=False))
    assert first and "design_reads" not in first and "baseline" not in first
    sent = asyncio.run(eng._small_run_gate({"exec_reflect_iter": 0}, sys.executable, {}))
    assert sent is not None and "FI's search replaces the plan's in-row search" in sent["exec_result"]["stderr_tail"]


@pytest.mark.usefixtures("this_python")
def test_a_setting_cut_after_one_trial_still_sends_it_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The in-row search is what makes a scan setting slow, so the small run's time cuts it: the one trial that finished
    is enough (on the cut-row rule alone FI made no claim and went quiet on the breach it is for)."""
    monkeypatch.setattr(small_run, "budget", lambda timeout_s: 20)  # room for a loaded machine
    eng = _engine(tmp_path, CUT_AFTER_ONE)
    sent = asyncio.run(eng._small_run_gate({"exec_reflect_iter": 0}, sys.executable, {}))
    record = small_run.read_record(eng.quest_root)
    tuned = [s for s in record["settings"] if "tuned" in s["key"]]
    assert tuned and tuned[0]["timed_out"] and tuned[0]["ok"] == 1, record["settings"]
    assert sent is not None and "FI's search replaces the plan's in-row search" in sent["exec_result"]["stderr_tail"]


@pytest.mark.usefixtures("this_python")
def test_a_setting_with_no_finished_row_makes_no_claim_at_the_small_run(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """No scan row at the alternative finished: nothing is judged there (the search's coarse scan judges it later)."""
    monkeypatch.setattr(small_run, "budget", lambda timeout_s: 20)  # room for a loaded machine
    eng = _engine(tmp_path, CUT_AT_ONCE)
    assert asyncio.run(eng._small_run_gate({"exec_reflect_iter": 0}, sys.executable, {})) is None
    assert not (eng.quest_root / optimise.UNREAD_SENT).exists()


@pytest.mark.usefixtures("this_python")
@pytest.mark.parametrize("code", [COMPUTES_GIVEN, _HEAD + "def run_trial(cell, trial_id, seed):\n    return {'loss': 5.0}\n"])
def test_rows_that_compute_the_given_design_or_a_design_read_nowhere_are_not_sent_back(tmp_path: Path, code: str) -> None:
    """Known negatives: every call reads the design it is given; the code reads the design in no call at all (the design
    may reach it another way, so no claim); the design-free alternative reads none in both kinds."""
    eng = _engine(tmp_path, code)
    assert asyncio.run(eng._small_run_gate({"exec_reflect_iter": 0}, sys.executable, {})) is None
    assert not (eng.quest_root / optimise.UNREAD_SENT).exists()


@pytest.mark.usefixtures("this_python")
def test_the_baseline_call_stands_for_its_alternative_only_at_a_cell_the_rows_ran(tmp_path: Path,
                                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """The scan lists other values of a design variable than the baseline's: the search's call of the baseline is not of
    a cell the rows ran, so FI makes its own search-kind call at the rows' cell (the kind the only difference)."""
    block = copy.deepcopy(BLOCK)
    block["grid"] = {"layout": ["open", "tuned"], "rib": [0.5, 3.0]}
    eng = _engine(tmp_path, COMPUTES_GIVEN.replace("return {'loss': 5.0}", "return {'loss': 5.0 + 0.0 * cell['rib']}"),
                  block)
    called: list[str] = []
    real = optimise._evaluate

    async def spy(*args: Any, **kw: Any) -> Any:
        called.append(str(kw.get("name")))
        return await real(*args, **kw)

    monkeypatch.setattr(optimise, "_evaluate", spy)
    asyncio.run(eng._small_run({"exec_reflect_iter": 0}, sys.executable, {}))
    assert any(n.startswith("small_run_design_") for n in called), called


def test_the_fault_is_judged_per_alternative_from_the_record() -> None:
    names = {"names": NAMES}
    quiet = {"alternative": {"layout": "open"}, "settings": ["layout=open"],
             "scan": {"measurable": True, "read": [], "never": NAMES, "why": ""},
             "search": {"measurable": True, "read": [], "never": NAMES, "why": ""}}
    breach = {"alternative": {"layout": "tuned"}, "settings": ["layout=tuned"],
              "scan": {"measurable": True, "read": [], "never": NAMES, "why": ""},
              "search": {"measurable": True, "read": NAMES, "never": [], "why": ""}}
    assert small_run.design_faults({"design_reads": {**names, "alternatives": [quiet]}}) == []
    faults = small_run.design_faults({"design_reads": {**names, "alternatives": [quiet, breach]}})
    assert len(faults) == 1 and faults[0].send and faults[0].key == small_run.design_fault_key()
    assert "`layout=tuned`" in faults[0].why and "`layout=open`" not in faults[0].why
    assert small_run.design_faults({}) == [], "a record written before the field: no claim"


# --- the search's coarse scan: the backstop --------------------------------------------------------------------------------

ANALYSIS = '''\
import json, os
best = json.load(open(os.environ["FI_BEST_DESIGN"], encoding="utf-8"))
print("RESULT_JSON: " + json.dumps({"evaluated": best["evaluations"]["search"]}))
'''


def _search_block() -> dict[str, Any]:
    block = copy.deepcopy(BLOCK)
    # the layout the plan holds is the searched one here, so the search itself has a design to search there
    block.update(fixed={"layout": "tuned"}, grid={"layout": ["tuned", "open"]}, search_method="bounded_local")
    fixed, why = op.normalize(block)
    assert why is None, why
    return fixed


def _quest(tmp_path: Path, code: str) -> Path:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / ".fi").mkdir()
    (root / "code" / "simulate.py").write_text(code.replace("run_trial(cell, trial_id, seed)", "run_cell(cell)"),
                                              encoding="utf-8")
    (root / "code" / "experiment.py").write_text(ANALYSIS, encoding="utf-8")
    return root


def _runner(root: Path) -> Any:
    return optimise.OptimisationRunner(LocalExecutor(), quest_root=root, protocol={"optimisation": _search_block()},
                                       simulate=root / "code" / "simulate.py", analysis=root / "code" / "experiment.py")


@pytest.mark.asyncio
async def test_the_coarse_scan_stops_the_search_and_sends_the_simulation_back_once(tmp_path: Path) -> None:
    """No small run judged it: the coarse scan's rows at an alternative read none of the design while FI's own search-kind
    call there reads it, so the search stops before it spends its budget on designs the rows ignore, and the simulation is
    sent back once. After that the search runs."""
    root = _quest(tmp_path, SEARCHES_IN_ROW)
    cmd = [sys.executable, str(root / "code" / "experiment.py")]
    first = _runner(root)
    result = await first.execute(cmd, cwd=root, timeout_s=300)
    assert result.returncode == 1 and first.failed_script == "simulate.py", result.stderr[-1500:]
    assert "FI's search replaces the plan's in-row search" in result.stderr and "`layout=tuned`" in result.stderr
    sent = json.loads((root / optimise.UNREAD_SENT).read_text(encoding="utf-8"))
    assert [level for level, _names, _item in small_run.design_unread(sent)] == [{"layout": "tuned"}]
    again = _runner(root)  # sent once: the search runs
    result = await again.execute(cmd, cwd=root, timeout_s=300)
    assert result.returncode == 0, result.stderr[-1500:]


def test_the_coarse_scan_leaves_out_what_the_small_run_of_the_same_code_judged(tmp_path: Path) -> None:
    root = _quest(tmp_path, COMPUTES_GIVEN)
    names = {"names": NAMES, "code": small_run.code_key(root, "code/simulate.py")}
    judged = {"alternative": {"layout": "open"}, "scan": {"measurable": True, "read": [], "never": NAMES},
              "search": {"measurable": True, "read": [], "never": NAMES}}
    not_judged = {"alternative": {"layout": "tuned"}, "scan": {"measurable": True, "read": [], "never": NAMES},
                  "search": None}
    (root / small_run.RECORD).write_text(json.dumps({"design_reads": {**names, "alternatives": [judged, not_judged]}}),
                                         encoding="utf-8")
    assert optimise._small_run_judged(root, "code/simulate.py", NAMES) == {optimise_search.level_key({"layout": "open"})}
    (root / "code" / "simulate.py").write_text(COMPUTES_GIVEN + "\n# changed\n", encoding="utf-8")
    assert optimise._small_run_judged(root, "code/simulate.py", NAMES) == set(), "the record is of other code"


@pytest.mark.asyncio
async def test_a_coarse_scan_whose_rows_compute_the_given_design_runs_the_search(tmp_path: Path) -> None:
    root = _quest(tmp_path, COMPUTES_GIVEN)
    result = await _runner(root).execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=300)
    assert result.returncode == 0, result.stderr[-1500:]
    assert not (root / optimise.UNREAD_SENT).exists()


# --- after the review: what each check judges, where it calls, how it shares its time, what it says ----------------------


def _spy_evaluate(monkeypatch: pytest.MonkeyPatch, reads: list[str] | None = None, raises: Exception | None = None) -> list:
    """``optimise._evaluate`` replaced by a call that returns at once, reading ``reads``; each call's cell, time and name."""
    calls: list[dict[str, Any]] = []

    async def fake(*args: Any, **kw: Any) -> Any:
        calls.append({"cell": dict(args[5]), "timeout_s": kw.get("timeout_s"), "name": kw.get("name")})
        if raises is not None:
            raise raises
        if isinstance(kw.get("reads"), list):
            kw["reads"].append({"trial": 0, "status": "ok", "read": ["layout", *(NAMES if reads is None else reads)]})
        return {"values": {"loss": 1.0}}, "", ""

    monkeypatch.setattr(optimise, "_evaluate", fake)
    return calls


def _three_block() -> dict[str, Any]:
    block = copy.deepcopy(BLOCK)
    block.update(fixed={"layout": "tuned"}, grid={"layout": ["tuned", "open", "wide"]}, search_method="bounded_local")
    fixed, why = op.normalize(block)
    assert why is None, why
    return fixed


def _scan_cells(values: list[str], read: list[str] | None = None) -> list[Any]:
    import types

    return [types.SimpleNamespace(key=f"layout={v}", cell={"layout": v, "rib": 1.0, "slot": 1.0},
                                  rows=[{"trial": 0, "status": "ok", "read": ["layout", *(read or [])]}]) for v in values]


@pytest.mark.usefixtures("this_python")
def test_the_coarse_scan_judges_again_what_the_small_run_flagged_but_could_not_send(tmp_path: Path) -> None:
    """The small run of this code flagged `tuned`, but no send-back of the small run was left (no marker): the coarse scan
    must not skip `tuned` as judged, so it stops and sends on its own counter. Only an alternative the small run judged
    quiet is left out, and only for the same code (by its key, not the file times)."""
    eng = _engine(tmp_path, SEARCHES_IN_ROW)
    cap = eng.config.engine.exec_reflect_max_iterations
    asyncio.run(eng._small_run({"exec_reflect_iter": 0}, sys.executable, {}))
    small_run.update_record(eng.quest_root, **{small_run.SENT: {"faults": ["x:y"], "count": cap}})
    assert asyncio.run(eng._small_run_gate({"exec_reflect_iter": 0}, sys.executable, {})) is None  # spent
    assert not (eng.quest_root / optimise.UNREAD_SENT).exists()
    judged = optimise._small_run_judged(eng.quest_root, "code/simulate.py", NAMES)
    assert judged == {optimise_search.level_key({"layout": "open"})}, judged
    simulate = eng.quest_root / "code" / "simulate.py"
    simulate.write_text(simulate.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    small_run.update_record(eng.quest_root, note="written after the code changed")  # newer file, still other code
    assert optimise._small_run_judged(eng.quest_root, "code/simulate.py", NAMES) == set()


@pytest.mark.asyncio
async def test_with_the_small_run_spent_the_coarse_scan_sends_what_it_flagged(tmp_path: Path) -> None:
    root = _quest(tmp_path, SEARCHES_IN_ROW)
    reads = {"names": NAMES, "code": small_run.code_key(root, "code/simulate.py"), "alternatives": [
        {"alternative": {"layout": "tuned"}, "scan": {"measurable": True, "read": [], "never": NAMES, "why": ""},
         "search": {"measurable": True, "read": NAMES, "never": [], "why": ""}}]}
    (root / small_run.RECORD).write_text(json.dumps({"key": "k", "design_reads": reads,
                                                     small_run.SENT: {"faults": [], "count": 9}}), encoding="utf-8")
    first = _runner(root)
    result = await first.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=300)
    assert result.returncode == 1 and (root / optimise.UNREAD_SENT).is_file(), result.stderr[-1500:]


def test_the_small_runs_call_is_made_at_a_cell_whose_rows_finished(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two settings at `tuned`: the first cut with nothing finished, the second finished reading none of the design. The
    search-kind call is made at the second's cell (the kind then the only difference), never at the first's."""
    root = _quest(tmp_path, COMPUTES_GIVEN)
    calls = _spy_evaluate(monkeypatch, reads=[])
    first = small_run.Setting("layout=tuned,n=5", 3, timed_out=True, cell={"layout": "tuned", "rib": 1.0, "slot": 1.0, "n": 5},
                              rows=[{"trial": 0, "status": "cut"}])
    second = small_run.Setting("layout=tuned,n=1", 3, ok=1, cell={"layout": "tuned", "rib": 1.0, "slot": 1.0, "n": 1},
                               rows=[{"trial": 0, "status": "ok", "read": ["layout", "n"]}])
    got = asyncio.run(small_run.design_reads(None, sys.executable, root, "code/simulate.py", _search_block(),
                                             small_run.SmallRun([first, second]), timeout_s=30, env={}, thresholds=None))
    assert [c["cell"]["n"] for c in calls] == [1], calls
    assert got and got["alternatives"][0]["search"]["measurable"] and not small_run.design_unread(got)


def test_the_baseline_call_stands_in_only_at_a_cell_whose_rows_finished(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path, COMPUTES_GIVEN)
    calls = _spy_evaluate(monkeypatch, reads=[])
    block = _search_block()
    held = optimise_search.cell_of(block, {"rib": 1.0, "slot": 1.0})
    cut = small_run.Setting("held", 3, timed_out=True, cell=dict(held), rows=[{"trial": 0, "status": "cut"}])
    other = small_run.Setting("other", 3, ok=1, cell={**held, "n": 2},
                              rows=[{"trial": 0, "status": "ok", "read": ["layout", "n"]}])
    baseline = [{"trial": 0, "status": "ok", "read": ["layout", *NAMES]}]
    got = asyncio.run(small_run.design_reads(None, sys.executable, root, "code/simulate.py", block,
                                             small_run.SmallRun([cut, other]), timeout_s=30, env={}, thresholds=None,
                                             baseline_rows=baseline))
    assert [c["cell"].get("n") for c in calls] == [2], "the baseline call is not of a cell whose rows finished"
    assert got and not small_run.design_unread(got)


def test_the_coarse_scans_calls_share_its_time_call_by_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three alternatives to call at: the first call may take only its share of the time, so a slow call at a design-free
    alternative listed first cannot leave the searched one without a claim."""
    root = _quest(tmp_path, COMPUTES_GIVEN)
    calls = _spy_evaluate(monkeypatch, reads=[])
    import time as _time

    asyncio.run(optimise.scan_design_unread(None, sys.executable, root, "code/simulate.py", "run_cell", _three_block(),
                                            _scan_cells(["tuned", "open", "wide"]), deadline=_time.monotonic() + 3600,
                                            env={}, thresholds=None, budget_s=90))
    assert len(calls) == 3 and calls[0]["timeout_s"] <= 31, calls


def test_the_small_runs_calls_share_its_time_call_by_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path, COMPUTES_GIVEN)
    calls = _spy_evaluate(monkeypatch, reads=[])
    settings = [small_run.Setting(f"layout={v}", 3, ok=1, cell={"layout": v, "rib": 1.0, "slot": 1.0},
                                  rows=[{"trial": 0, "status": "ok", "read": ["layout"]}]) for v in ("tuned", "open", "wide")]
    asyncio.run(small_run.design_reads(None, sys.executable, root, "code/simulate.py", _three_block(),
                                       small_run.SmallRun(settings), timeout_s=90, env={}, thresholds=None))
    assert len(calls) == 3 and calls[0]["timeout_s"] <= 31, calls


def test_with_many_calls_each_still_gets_a_floor_of_the_time() -> None:
    """An equal share alone cut every call of a stored study with dozens of alternatives to call."""
    assert small_run.call_time(120, 12, 120) == 20, "a floor of the whole time, not 10 s each"
    assert small_run.call_time(180, 3, 180) == 60, "the share when it is larger"
    assert small_run.call_time(5, 3, 180) == 5, "never more than is left"


def test_a_quiet_coarse_scan_check_is_not_paid_again_for_the_same_code(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """The calls found every alternative quiet: a later search of the same code makes none of them again (nor at an
    alternative the small run of this code judged quiet); changed code is judged again."""
    import time as _time

    root = _quest(tmp_path, COMPUTES_GIVEN)
    calls = _spy_evaluate(monkeypatch, reads=[])

    def once() -> Any:
        return asyncio.run(optimise.scan_design_unread(
            None, sys.executable, root, "code/simulate.py", "run_cell", _three_block(), _scan_cells(["tuned", "open", "wide"]),
            deadline=_time.monotonic() + 3600, env={}, thresholds=None, budget_s=90))

    assert once() is None and len(calls) == 3
    assert once() is None and len(calls) == 3, "paid twice for the same code"
    (root / "code" / "simulate.py").write_text(COMPUTES_GIVEN + "\n# changed\n", encoding="utf-8")
    assert once() is None and len(calls) == 6


def test_a_coarse_scan_check_that_cannot_be_made_makes_no_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time as _time

    root = _quest(tmp_path, COMPUTES_GIVEN)
    _spy_evaluate(monkeypatch, raises=OSError("the copy could not be made"))
    assert asyncio.run(optimise.scan_design_unread(
        None, sys.executable, root, "code/simulate.py", "run_cell", _three_block(), _scan_cells(["tuned", "open"]),
        deadline=_time.monotonic() + 3600, env={}, thresholds=None, budget_s=90)) is None


def _item(level: dict[str, Any], scan_read: list[str], search_read: list[str] | None) -> dict[str, Any]:
    names = NAMES if len(scan_read) <= len(NAMES) else scan_read
    return {"alternative": level, "settings": [],
            "scan": {"measurable": True, "read": scan_read, "never": [n for n in names if n not in scan_read], "why": ""},
            "search": None if search_read is None else
            {"measurable": True, "read": search_read, "never": [n for n in names if n not in search_read], "why": ""}}


def test_a_partial_read_is_said_as_measured_without_an_in_row_search() -> None:
    reads = {"names": NAMES, "alternatives": [_item({"layout": "tuned"}, ["rib"], NAMES)]}
    why, text = small_run.design_why(reads), small_run.design_message(reads)
    assert "`slot`" in why and "search inside each row" not in why and "in-row search" not in text
    assert "`slot`" in text and "every design variable from that call's cell" in text
    full = {"names": NAMES, "alternatives": [_item({"layout": "tuned"}, [], NAMES)]}
    assert "FI's search replaces the plan's in-row search" in small_run.design_message(full)
    assert "search inside each row" in small_run.design_why(full)


def test_the_message_keeps_design_free_alternatives_when_the_search_compares_alternatives() -> None:
    """The backstop's record: the held alternative was judged by the small run (no call here), `tuned` flagged."""
    reads = {"names": NAMES, "alternatives": [_item({"layout": "open"}, [], None), _item({"layout": "tuned"}, [], NAMES)]}
    assert "Keep the alternatives that have no design variables as they are" in small_run.design_message(reads)
    alone = {"names": NAMES, "alternatives": [_item({}, [], NAMES)]}
    assert "Keep the alternatives" not in small_run.design_message(alone)


def test_the_words_for_one_design_variable_and_for_a_search_comparing_nothing() -> None:
    one = {"names": ["rib"], "alternatives": [_item({}, [], ["rib"])]}
    one["alternatives"][0]["scan"]["never"] = ["rib"]
    one["alternatives"][0]["search"]["never"] = []
    text = small_run.design_message(one, "FI's coarse scan of the search")
    why = small_run.design_why(one, "the coarse scan")
    for said in (text, why):
        assert "all 1" not in said and "the 1 design variables" not in said, said
        assert "the small run's settings" not in said, said


def test_run_log_and_the_stop_words_use_plain_words() -> None:
    from core import best_design_report, optimum_check

    reads = {"names": NAMES, "alternatives": [_item({"layout": "tuned"}, [], NAMES)]}
    assert "search-kind" not in small_run.design_why(reads)
    assert "search-kind" not in optimise._STOPPED["design_unread"]
    assert "search-kind" not in best_design_report._STOPPED["design_unread"]
    assert "search-kind" not in Path(optimum_check.__file__).read_text(encoding="utf-8")


def test_many_flagged_alternatives_are_named_up_to_three() -> None:
    reads = {"names": NAMES, "alternatives": [_item({"layout": f"v{i}"}, [], NAMES) for i in range(5)]}
    text = small_run.design_message(reads)
    assert "`layout=v2`" in text and "`layout=v3`" not in text and "2 more" in text
    assert "FI's search replaces the plan's in-row search" in text


@pytest.mark.usefixtures("this_python")
def test_after_the_coarse_scan_sent_it_the_small_run_says_it_and_sends_nothing(tmp_path: Path) -> None:
    eng = _engine(tmp_path, SEARCHES_IN_ROW)
    marker = eng.quest_root / optimise.UNREAD_SENT
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"found_by": "coarse_scan", "names": NAMES, "alternatives": []}), encoding="utf-8")
    assert asyncio.run(eng._small_run_gate({"exec_reflect_iter": 0}, sys.executable, {})) is None
    plan = (eng.quest_root / "plan.md").read_text(encoding="utf-8")
    assert "sent back to be repaired once and is still there" in plan


@pytest.mark.usefixtures("this_python")
def test_after_the_send_back_the_code_reader_is_told_the_search_replaces_the_in_row_one(tmp_path: Path) -> None:
    """The repaired code is quiet: the reader must not take the missing in-row search for a fault to restore."""
    eng = _engine(tmp_path, COMPUTES_GIVEN)
    marker = eng.quest_root / optimise.UNREAD_SENT
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"found_by": "small_run", "names": NAMES, "alternatives": []}), encoding="utf-8")
    assert asyncio.run(eng._small_run_gate({"exec_reflect_iter": 0}, sys.executable, {})) is None
    assert "FI's search replaces the plan's in-row search" in eng._small_run_note


def test_rows_written_after_the_record_are_not_of_it(tmp_path: Path) -> None:
    import os

    grid = {"layout": ["open", "tuned"]}
    (tmp_path / ".fi").mkdir()
    (tmp_path / small_run.RECORD).write_text(json.dumps({"key": "k", "settings": []}), encoding="utf-8")
    for i in range(2):
        folder = tmp_path / small_run.DIR / f"s{i}"
        folder.mkdir(parents=True)
        (folder / "cell0.out.jsonl").write_text(json.dumps({"trial": 0, "status": "ok", "read": []}) + "\n",
                                                encoding="utf-8")
    written = (tmp_path / small_run.RECORD).stat().st_mtime
    os.utime(tmp_path / small_run.DIR / "s0" / "cell0.out.jsonl", (written - 10, written - 10))  # of the recorded run
    os.utime(tmp_path / small_run.DIR / "s1" / "cell0.out.jsonl", (written + 10, written + 10))  # of a later one
    got = small_run.stored_settings(tmp_path, grid, {"settings": []})
    assert [len(s.rows) for s in got] == [1, 0]


@pytest.mark.usefixtures("this_python")
def test_a_check_of_the_reads_that_fails_is_a_warning_never_a_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(tmp_path, SEARCHES_IN_ROW)

    async def broken(*args: Any, **kw: Any) -> Any:
        raise RuntimeError("no room")

    monkeypatch.setattr(small_run, "design_reads", broken)
    said: list[str] = []
    monkeypatch.setattr(eng._log, "warning", lambda msg, *a: said.append(msg % a if a else msg))
    record = asyncio.run(eng._small_run({"exec_reflect_iter": 0}, sys.executable, {}))
    assert record and "design_reads" not in record
    assert any("could not record which design variables" in s for s in said), said


# --- what a kept judgement and a kept search are of -----------------------------------------------------------------------

def _with_fin(block: dict[str, Any]) -> dict[str, Any]:
    """The same plan with one more design variable (a plan revision that keeps the code)."""
    more = copy.deepcopy(block)
    more["design_variables"] = [*more["design_variables"],
                                {"name": "fin", "low": 0.0, "high": 4.0, "kind": "continuous", "unit": "mm"}]
    more["baseline"] = {**more["baseline"], "values": {**more["baseline"]["values"], "fin": 1.0}}
    fixed, why = op.normalize(more)
    assert why is None, why
    return fixed


def test_a_quiet_judgement_is_of_the_design_variables_it_judged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan revision kept the code but added a design variable: what FI found quiet for the old variables (its own coarse
    scan's calls, and the small run's) says nothing of the new one, so the calls are made again and a new variable only
    the search-kind call reads is flagged."""
    import time as _time

    root = _quest(tmp_path, COMPUTES_GIVEN)

    def once(block: dict[str, Any]) -> Any:
        return asyncio.run(optimise.scan_design_unread(
            None, sys.executable, root, "code/simulate.py", "run_cell", block, _scan_cells(["tuned", "open", "wide"]),
            deadline=_time.monotonic() + 3600, env={}, thresholds=None, budget_s=90))

    calls = _spy_evaluate(monkeypatch, reads=[])
    assert once(_three_block()) is None and len(calls) == 3
    assert once(_three_block()) is None and len(calls) == 3, "paid twice for the same code and variables"
    calls = _spy_evaluate(monkeypatch, reads=["fin"])
    found = once(_with_fin(_three_block()))
    assert len(calls) == 3, "a quiet judgement of the old variables was taken for the new ones"
    assert found is not None and found["names"] == [*NAMES, "fin"]
    # the small run's record of this code, judged for the old variables only
    (root / optimise.UNREAD_QUIET).unlink()
    reads = {"names": NAMES, "code": small_run.code_key(root, "code/simulate.py"), "alternatives": [
        {"alternative": {"layout": level}, "scan": {"measurable": True, "read": [], "never": NAMES, "why": ""},
         "search": {"measurable": True, "read": [], "never": NAMES, "why": ""}} for level in ("tuned", "open", "wide")]}
    (root / small_run.RECORD).write_text(json.dumps({"design_reads": reads}), encoding="utf-8")
    calls = _spy_evaluate(monkeypatch, reads=["fin"])
    assert once(_with_fin(_three_block())) is not None and len(calls) == 3, "the small run's judgement was of other variables"
    calls = _spy_evaluate(monkeypatch, reads=[])
    assert once(_three_block()) is None and calls == [], "the small run's judgement of the same variables still stands"


@pytest.mark.asyncio
async def test_a_search_kept_while_the_scan_check_was_off_is_not_used_once_it_is_on(tmp_path: Path) -> None:
    """Whether the coarse scan's check of the reads runs decides the search (it can stop it there), so a search FI ran
    while it was off is another search than one with it on: the rows that ignore the design are found, not skipped by a
    kept record. A search kept with the check on that did not stop on it stands for the same search with it off."""
    root = _quest(tmp_path, SEARCHES_IN_ROW)
    protocol = {"optimisation": _search_block()}

    async def search(stop_unread: bool) -> Any:
        return await optimise.run_search(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                         timeout_s=300, stop_unread=stop_unread)

    off = await search(False)
    assert off.record and "design_unread" not in off.record, off.problems
    on = await search(True)
    assert not on.reused, "the search kept while the check was off was used with the check on"
    assert on.record.get("design_unread"), on.record.get("evaluations")
    # the other way: a search with the check on that did not stop on it is the same search with the check off
    clean = _quest(tmp_path / "clean", COMPUTES_GIVEN)
    first = await optimise.run_search(LocalExecutor(), sys.executable, clean, "code/simulate.py", protocol, base_seed=0,
                                      timeout_s=300, stop_unread=True)
    assert first.record and not first.reused and "design_unread" not in first.record
    again = await optimise.run_search(LocalExecutor(), sys.executable, clean, "code/simulate.py", protocol, base_seed=0,
                                      timeout_s=300, stop_unread=False)
    assert again.reused
    assert optimise.kept_search(clean, "code/simulate.py", protocol, base_seed=0) is not None
    assert optimise.kept_search(clean, "code/simulate.py", protocol, base_seed=0, stop_unread=True) is not None


def test_a_search_with_every_stop_armed_keeps_the_key_it_had(tmp_path: Path) -> None:
    """The check of the reads, armed, adds nothing to the key: a search with every stop armed has the key it had before
    the check existed; only a stop that is off is named."""
    from core import reuse_key

    def stops(inputs: Any) -> Any:
        return inputs.as_json()["settings"].get("stops")

    root = _quest(tmp_path, COMPUTES_GIVEN)
    block = _search_block()
    assert stops(reuse_key.computed("search", root, block, config={"entry": "run_cell", "rounds": []})) is None
    assert stops(optimise._run_inputs(root, block, 0, "run_cell", None, [])) is None
    assert stops(optimise._run_inputs(root, block, 0, "run_cell", None, [], stop_unread=False)) == {"stop_unread": False}
