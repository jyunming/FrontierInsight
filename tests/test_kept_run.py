"""A finished run stands until a later run of the same design gives results (core/kept_run.py). The run step and the repair
step are the engine's own, FI runs the trials of a small made-up study; only the model's replies are typed here."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from core import disclosure, kept_run
from core.engine import Engine
from tests.test_split_analysis import SIMULATE as OWN_LOOP, _engine as _split_engine, _faked_model, _write

SIMULATE = '''
def run_trial(cell, trial_id, seed):
    return {"gain": 3.0 * cell["load"] + 0.001 * (seed % 7), "level": 2.5}
'''
#: What the repair leaves: every trial fails.
BROKEN = '''
def run_trial(cell, trial_id, seed):
    raise RuntimeError("the repaired simulation does not run")
'''
#: A repair that works: both results move with the setting.
MENDED = '''
def run_trial(cell, trial_id, seed):
    return {"gain": 3.0 * cell["load"] + 0.001 * (seed % 7), "level": 2.5 * cell["load"]}
'''
ANALYSIS = '''
import json, os, pathlib
data = json.load(open(os.environ["FI_TRIALS"], encoding="utf-8"))
rows = [{"load": c["cell"]["load"], **{n: sum(m["values"]) / len(m["values"]) for n, m in c["metrics"].items() if m["values"]}}
        for c in data["cells"]]
pathlib.Path("figures").mkdir(exist_ok=True)
pathlib.Path("figures/gain.png").write_bytes(b"drawn from " + str(len(rows)).encode())
print("RESULT_JSON: " + json.dumps({"rows": rows}))
'''
PROTOCOL = {"grid": {"load": [1.0, 2.0, 3.0, 4.0]}, "runs_per_setting": 2, "seed_policy": {"base_seed": 0},
            "metrics": [{"id": "gain", "kind": "mean", "role": "result"}, {"id": "level", "kind": "mean", "role": "result"}]}
STATE: dict[str, Any] = {"deps": [], "iteration": 0, "design": {"protocol": PROTOCOL}}


def _study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Engine:
    eng = _split_engine(tmp_path)
    for name, value in {"oracle_check": "off", "run_manifest_check": "off", "protocol_check": "off", "pipeline_gate": False,
                        "numeric_warnings": "off", "code_review": "off"}.items():
        if hasattr(eng.config.engine, name):
            monkeypatch.setattr(eng.config.engine, name, value)
    _write(eng, simulate=SIMULATE, analysis=ANALYSIS)

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def passed(*_a: Any, **_k: Any) -> tuple[None, None, bool]:
        return None, None, False

    async def no_repair(*_a: Any, **_k: Any) -> tuple[int, bool]:
        return 0, False

    # the checks before the run and the finer run have tests of their own
    for name in ("_size_the_run", "_code_review_gate", "_settle_plan_sources", "_study_follows_protocol", "_refinement_check",
                 "_dependence_check", "_simulation_repair_fault"):
        monkeypatch.setattr(eng, name, nothing)
    monkeypatch.setattr(eng, "_gate_pass", passed)
    monkeypatch.setattr(eng, "_verify_gated_code", passed)
    monkeypatch.setattr(eng, "_figures_from_results", no_repair)
    monkeypatch.setattr(eng, "_freeze_protocol_if_due", lambda state: None)
    return eng


def _replies(*texts: str | None) -> list[str]:
    return [json.dumps({"code": t, "patch_summary": "changed"} if t else {"give_up_reason": "nothing more to change"})
            for t in texts]


async def _until_it_goes_on(eng: Engine, state: dict[str, Any], most: int = 6) -> dict[str, Any]:
    """The run step and the repair step in turn, as the graph runs them, until the study goes on."""
    for _ in range(most):
        state = {**state, **await eng._node_execute(state)}
        state = {**state, **await eng._node_execute_reflect(state)}
        if eng._route_after_execute_reflect(state) != "retry":
            return state
    raise AssertionError("the repairs did not end")


def _files(root: Path) -> dict[str, bytes]:
    names = ["code/simulate.py", "raw/trials.json", "raw/ledger.jsonl", "figures/gain.png"]
    return {n: (root / n).read_bytes() for n in names}


def test_a_finished_run_is_put_back_whole_when_the_repaired_run_gives_no_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    eng = _study(tmp_path, monkeypatch)
    _faked_model(eng, _replies(BROKEN, None))
    first: dict[str, bytes] = {}
    keep = Engine._keep_finished_run if hasattr(Engine, "_keep_finished_run") else None

    async def seen(self: Engine, state: Any, patch: Any) -> None:
        first.update(_files(self.quest_root))
        await keep(self, state, patch)

    if keep is not None:
        monkeypatch.setattr(Engine, "_keep_finished_run", seen)
    state = asyncio.run(_until_it_goes_on(eng, dict(STATE)))
    root = eng.quest_root
    assert not eng._run_has_no_result(state), "the study goes on with the finished run"
    rows = state["result_json"]["rows"]
    assert [r["load"] for r in rows] == [1.0, 2.0, 3.0, 4.0] and all("gain" in r for r in rows)
    assert all("level" not in r for r in rows), "what was found wrong with it is left out"
    assert _files(root) == first, "code, trials, ledger and figures are those of the finished run"
    assert state["run_put_back"] is True and state["figures"] == ["gain.png"]
    note = eng._run_checks_note()
    assert "`level`" in note and "in the discussion" in note, "and said"
    counts = disclosure.runs(root)
    assert counts["total"] == 2 and counts["process_error"] == 1 and counts["replaced"] == 0
    assert eng._route_after_execute_reflect(state) == "proceed"


def test_a_repair_that_works_takes_the_place_of_the_finished_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _study(tmp_path, monkeypatch)
    _faked_model(eng, _replies(MENDED))
    state = asyncio.run(_until_it_goes_on(eng, dict(STATE)))
    assert not state.get("run_put_back")
    assert [r["level"] for r in state["result_json"]["rows"]] == [2.5, 5.0, 7.5, 10.0]
    assert not (eng.quest_root / "needs" / "RESULT_CHECK.json").exists()


def test_a_run_that_is_sent_back_looks_like_a_failed_run_to_the_repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _study(tmp_path, monkeypatch)
    out = asyncio.run(eng._node_execute(dict(STATE)))
    ran = out["exec_result"]
    assert ran["returncode"] == 1 and ran["result_check_sent_back"] is True and ran["results_produced"] is False
    assert ran["failed_script"] == "simulate.py" and "`level` is 2.5" in ran["stderr_tail"]
    assert out["result_json"] == {} and out["figures"] == [] and out["result_json_replicates"] == []
    assert not list((eng.quest_root / "figures").glob("*.png"))
    assert not (eng.quest_root / "needs" / "RESULT_CHECK.json").exists()


def test_a_run_of_another_protocol_is_never_put_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _study(tmp_path, monkeypatch)
    out = asyncio.run(eng._node_execute(dict(STATE)))
    assert eng._kept_run({**STATE, **out}) is not None
    other = {**PROTOCOL, "runs_per_setting": 3}
    assert eng._kept_run({**STATE, **out, "design": {"protocol": other}}) is None


def test_a_redesign_that_keeps_the_frozen_protocol_is_another_design(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import frozen_protocol

    eng = _study(tmp_path, monkeypatch)
    frozen_protocol.freeze(eng.quest_root, PROTOCOL, approved_by="a test", source="plan.md")
    _write(eng, simulate=MENDED, analysis=ANALYSIS)
    state = {**STATE, "design": {"protocol": PROTOCOL, "method": "one way"}}
    state = asyncio.run(_until_it_goes_on(eng, state))
    assert state["result_json"]["rows"]
    _write(eng, simulate=BROKEN, analysis=ANALYSIS)  # the redesign's code, which does not run
    _faked_model(eng, _replies(None))
    state = {**state, "iteration": 1, "design": {"protocol": PROTOCOL, "method": "another way"}}
    state = asyncio.run(_until_it_goes_on(eng, state))
    assert not state.get("run_put_back") and eng._run_has_no_result(state)
    assert (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == BROKEN


def test_a_repaired_run_with_results_stands_also_when_the_time_limit_cut_it_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _study(tmp_path, monkeypatch)
    _faked_model(eng, _replies(MENDED))
    state = dict(STATE)
    state.update(asyncio.run(eng._node_execute(state)))
    state.update(asyncio.run(eng._node_execute_reflect(state)))
    assert eng._route_after_execute_reflect(state) == "retry"
    monkeypatch.setattr(kept_run, "cut_by_time", lambda root: 1)
    state.update(asyncio.run(eng._node_execute(state)))
    state.update(asyncio.run(eng._node_execute_reflect(state)))
    assert not state.get("run_put_back"), "the run before it was sent back for a fault"
    assert [r["level"] for r in state["result_json"]["rows"]] == [2.5, 5.0, 7.5, 10.0]


def test_an_improved_version_cut_short_does_not_take_the_place_of_the_whole_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _study(tmp_path, monkeypatch)
    _write(eng, simulate=MENDED, analysis=ANALYSIS)
    state = asyncio.run(_until_it_goes_on(eng, dict(STATE)))
    changed = MENDED.replace("3.0", "3.5")
    _write(eng, simulate=changed, analysis=ANALYSIS)
    monkeypatch.setattr(kept_run, "cut_by_time", lambda root: 5)
    state = asyncio.run(_until_it_goes_on(eng, {**state, "improve_rerun": True}))
    assert state["run_put_back"] is True
    assert (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == MENDED


def test_what_the_later_version_typed_into_its_code_is_not_left_out_of_the_run_put_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _study(tmp_path, monkeypatch)
    _faked_model(eng, _replies(BROKEN, None))
    state = dict(STATE)
    state.update(asyncio.run(eng._node_execute(state)))
    state.update(asyncio.run(eng._node_execute_reflect(state)))
    state.update(asyncio.run(eng._node_execute(state)))
    eng._typed_result_keys = {"gain"}
    state.update(asyncio.run(eng._node_execute_reflect(state)))
    assert state["run_put_back"] is True and eng._left_out_quantities() == {"level"}


def test_a_new_copy_that_could_not_take_its_place_is_still_the_one_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    for n, text in enumerate(("first", "second")):
        (root / "code" / "simulate.py").write_text(text, encoding="utf-8")
        if n:
            def held(self: Path, target: Any) -> None:
                raise PermissionError("a file of the folder is open")

            monkeypatch.setattr(Path, "rename", held)
            with pytest.raises(PermissionError):
                kept_run.save(root, {"identity": "a", "patch": {"n": n}})
        else:
            assert kept_run.save(root, {"identity": "a", "patch": {"n": n}}) == ""
    (root / "code" / "simulate.py").write_text("third", encoding="utf-8")
    assert (kept_run.load(root) or {}).get("patch") == {"n": 1}
    kept_run.put_back(root)
    assert (root / "code" / "simulate.py").read_text(encoding="utf-8") == "second"


def test_the_repair_giving_up_puts_the_run_back_without_running_it_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _study(tmp_path, monkeypatch)
    _faked_model(eng, _replies(None))
    state = dict(STATE)
    state.update(asyncio.run(eng._node_execute(state)))
    state.update(asyncio.run(eng._node_execute_reflect(state)))
    assert eng._route_after_execute_reflect(state) == "proceed" and state["result_json"]["rows"]


def test_a_copy_cut_short_is_not_put_back_and_a_read_only_file_is(tmp_path: Path) -> None:
    root = tmp_path / "quest"
    for rel, text in {"code/simulate.py": "first", "raw/trials.json": "{}", "needs/REFINEMENT_CHECK.json": "{}"}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    assert kept_run.load(root) is None
    assert kept_run.save(root, {"identity": "a", "patch": {"x": 1}}) == ""
    (root / "code" / "simulate.py").write_text("second", encoding="utf-8")
    (root / "code" / "simulate.py").chmod(0o444)
    (root / "code" / "added.py").write_text("later", encoding="utf-8")
    (root / "needs" / "OPTIMUM_CHECK.json").write_text("{}", encoding="utf-8")
    kept_run.put_back(root)
    assert (root / "code" / "simulate.py").read_text(encoding="utf-8") == "first"
    assert not (root / "code" / "added.py").exists() and not (root / "needs" / "OPTIMUM_CHECK.json").exists()
    assert (root / "needs" / "REFINEMENT_CHECK.json").exists()
    (root / ".fi" / "improve" / "kept_run" / "state.json").write_text('{"patch": {', encoding="utf-8")
    assert kept_run.load(root) is None


def test_the_improve_loop_does_not_run_the_first_version_again_when_its_run_was_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import improve

    eng = _study(tmp_path, monkeypatch)
    _write(eng, simulate=MENDED, analysis=ANALYSIS)
    state = dict(STATE)
    state.update(asyncio.run(eng._node_execute(state)))
    assert state["result_json"]["rows"]
    improve.save(eng.quest_root, {"started": True, "stopped": "done", "kept_from": "round 2", "best_round": 2})
    _write(eng, simulate=BROKEN, analysis=ANALYSIS)  # the version the loop kept, in its full run
    _faked_model(eng, _replies(None))
    state = {**state, "improve_rerun": True}
    state = asyncio.run(_until_it_goes_on(eng, state))
    assert state["run_put_back"] is True and state["result_json"]["rows"]
    state.update(asyncio.run(eng._node_improve(state)))
    assert state["improve_rerun"] is False
    record = improve.load(eng.quest_root)
    assert record["fell_back"] == "round 2" and record["best_round"] == 0


def test_the_raw_files_go_back_where_the_study_keeps_them(tmp_path: Path) -> None:
    """``execution.raw_dir`` names a folder outside the quest, and the simulation writes its own raw files there. The later
    version empties that folder and fails: the code and the results came back, the raw files did not."""
    raw_root = tmp_path / "big-disk"
    eng = _split_engine(tmp_path, raw_dir=str(raw_root))
    _write(eng)
    state: dict[str, Any] = {"deps": [], "design": {}, "iteration": 0}
    state = {**state, **asyncio.run(eng._node_execute(state))}
    ran = {p.relative_to(raw_root): p.read_bytes() for p in raw_root.glob("seed*/**/*") if p.is_file()}
    assert ran and state["result_json"]
    (raw_root / "notes.txt").write_text("a person's own file", encoding="utf-8")
    (raw_root / "seed0_mine").mkdir()  # a person's own copy: not a folder FI writes
    _write(eng, simulate="import os, pathlib\n(pathlib.Path(os.environ['FI_RAW_DIR']) / 'values.json').write_text('{}')\nraise SystemExit(1)\n")
    state = {**state, **asyncio.run(eng._node_execute(state))}
    assert eng._run_has_no_result(state) and (raw_root / "seed0" / "values.json").read_bytes() == b"{}"
    (raw_root / "seed1").mkdir()
    back = asyncio.run(eng._stand_on_the_finished_run(state, {"exec_give_up_reason": "nothing more to change"}))
    assert back["run_put_back"] is True and (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == OWN_LOOP
    assert {p.relative_to(raw_root): p.read_bytes() for p in raw_root.glob("seed*/**/*") if p.is_file()} == ran
    assert not (raw_root / "seed1").exists() and (raw_root / "notes.txt").is_file() and (raw_root / "seed0_mine").is_dir()
