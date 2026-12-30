"""A study FI starts from a commission file instead of a topic, and hands back when its run cannot fit.

The rules a commission must meet are refused at the door, before any model call (core/commission.py ``problems``); a
commission is frozen into the quest with its full texts and its hash; a resume with another commission stops before
any step; the literature step reads only the commission's sources; the plan's model is shown what the commission fixes, and
plan.md says which known value the plan has no check for; a run FI times as too long is made smaller by the plan's model,
told FI's cost, and timed again, and is handed back (``needs/STUCK.json`` ``return_reason`` first) only when that still
does not fit; FI itself never cuts a commissioned grid.

The topic of these tests is a made-up draining tank.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, PausesConfig, ProviderConfig
from core import commission
from tests import exact_timing

PASSAGE = "The drain constant of the reference tank is 0.25 per hour under the stated inlet conditions"
CASE = "the reference tank, half full, outlet open"
SOURCE_TEXT = ("A made-up note on a draining tank, used only to test FI. " * 6) + PASSAGE + ". More text follows here."


def _commission(folder: Path, **changes: Any) -> Path:
    """A valid commission in ``folder`` with its one full text, changed by ``changes`` (``None`` removes a key)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tank_note.md").write_text(SOURCE_TEXT, encoding="utf-8")
    data: dict[str, Any] = {
        "question": "How fast does a tank drain through outlets of three sizes?",
        "scope": "three outlet diameters, one fill level",
        "limits": {"hours": 2, "model_calls": 60},
        "known_values": [{"name": "drain constant", "value": 0.25, "tolerance": 0.01, "case": CASE, "passage": PASSAGE,
                          "source": {"title": "A made-up tank note", "doi": "10.0000/tank.1", "file": "tank_note.md"}}],
        "success": [{"condition": "the drain time falls with the outlet size", "verify": "compare the three runs"}],
        "failure": [{"condition": "the drain time does not depend on the outlet", "verify": "compare the three runs"}],
        "doubts": [],
    }
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path = folder / "commission.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _known(**changes: Any) -> list[dict[str, Any]]:
    kv: dict[str, Any] = {"name": "drain constant", "value": 0.25, "tolerance": 0.01, "case": CASE, "passage": PASSAGE,
                          "source": {"title": "A made-up tank note", "file": "tank_note.md"}}
    for key, value in changes.items():
        if value is None:
            kv.pop(key, None)
        else:
            kv[key] = value
    return [kv]


def _engine(tmp_path: Path, commission: Path | None, **engine: Any) -> Any:
    from core.engine import Engine

    eng = Engine(Config(
        commission=commission, provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, **engine),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60), knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
    ))
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=AssertionError("no model call is made")),
                                    "aclose": AsyncMock()})()
    return eng


# ---- refused at the door ---------------------------------------------------------------------------------------------

REFUSALS: list[tuple[str, dict[str, Any], str]] = [
    ("no question", {"question": None}, "`question`"),
    ("no scope", {"scope": None}, "`scope`"),
    ("no limits", {"limits": None}, "`limits`"),
    ("hours not a number", {"limits": {"hours": "two", "model_calls": 60}}, "`limits.hours`"),
    ("no model_calls", {"limits": {"hours": 2}}, "`limits.model_calls`"),
    ("no known_values", {"known_values": None}, "`known_values`"),
    ("empty known_values unsaid", {"known_values": []}, "`no_known_values: true`"),
    ("no tolerance", {"known_values": _known(tolerance=None)}, "no `tolerance` for the known value 'drain constant'"),
    ("tolerance not a number", {"known_values": _known(tolerance="1%")}, "`tolerance` of the known value 'drain constant'"),
    ("value not a number", {"known_values": _known(value="0.25")}, "`value` of the known value 'drain constant'"),
    ("no passage", {"known_values": _known(passage=None)}, "'drain constant' has no `passage`"),
    ("no source", {"known_values": _known(source=None)}, "'drain constant' has no `source`"),
    ("no source file", {"known_values": _known(source={"title": "t"})}, "has no `file`"),
    ("no case", {"known_values": _known(case=None)}, "'drain constant' has no `case`"),
    ("empty case", {"known_values": _known(case="  ")}, "'drain constant' has no `case`"),
    ("value not in its passage", {"known_values": _known(value=0.3)},
     "passage of the known value 'drain constant' does not state its value 0.3"),
    ("no success", {"success": None}, "`success`"),
    ("no failure", {"failure": None}, "`failure`"),
    ("no doubts", {"doubts": None}, "`doubts`"),
    ("missing file", {"known_values": _known(source={"title": "t", "file": "gone.md"})}, "'gone.md'"),
    ("passage not in its file", {"known_values": _known(passage="The drain constant of the reference tank is 0.25 per minute")},
     "passage of the known value 'drain constant' is not in its source file"),
    ("passage too short to find", {"known_values": _known(passage="0.25 per hour")},
     "give the sentence of the source that states it, at least 15 characters"),
    ("breakdown not a list", {"breakdown": "two parts: run and report"}, "`breakdown` is not a list"),
]


@pytest.mark.parametrize("why,changes,named", REFUSALS, ids=[r[0] for r in REFUSALS])
def test_a_commission_that_breaks_a_rule_is_refused_naming_it(tmp_path: Path, why: str, changes: dict[str, Any],
                                                             named: str) -> None:
    from core import commission

    found = commission.problems(_commission(tmp_path, **changes))
    assert found and any(named in p for p in found), found
    with pytest.raises(commission.CommissionRefused, match="no study was started"):
        commission.validate(_commission(tmp_path, **changes))


def test_a_source_file_with_under_200_characters_of_text_is_refused(tmp_path: Path) -> None:
    from core import commission

    path = _commission(tmp_path)
    (tmp_path / "tank_note.md").write_text(PASSAGE, encoding="utf-8")
    assert any("'tank_note.md' has under 200 characters" in p for p in commission.problems(path))


def test_a_valid_commission_has_no_problem(tmp_path: Path) -> None:
    from core import commission

    assert commission.problems(_commission(tmp_path)) == []
    assert commission.problems(_commission(tmp_path, known_values=[], no_known_values=True)) == []


def test_a_number_json_dumps_writes_with_an_exponent_is_a_number(tmp_path: Path) -> None:
    from core import commission

    path = _commission(tmp_path, known_values=_known(tolerance=0.00005))
    assert "5e-05" in path.read_text(encoding="utf-8"), "how another program's json.dumps writes it"
    assert commission.problems(path) == []
    as_yaml = tmp_path / "commission.yaml"
    as_yaml.write_text("tolerance: 5e-05\nvalue: -2E3\nname: 1e5 cycles\n", encoding="utf-8")
    assert commission.read(as_yaml) == {"tolerance": 5e-05, "value": -2000.0, "name": "1e5 cycles"}


@pytest.mark.asyncio
@pytest.mark.parametrize("changes,named", [({"doubts": None}, "`doubts`"),
                                           ({"known_values": _known(passage="The drain constant is 0.25 per day, said nowhere")},
                                            "not in its source file")])
async def test_the_command_line_refuses_it_before_any_model_call_and_exits_nonzero(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        changes: dict[str, Any], named: str) -> None:
    import launch

    monkeypatch.setattr("core.engine.LLMClient.chat", AsyncMock(side_effect=AssertionError("no model call is made")))
    _commission(tmp_path / "order", **changes)
    yaml = tmp_path / "order" / "quest.yaml"
    yaml.write_text(f"commission: commission.json\nprovider:\n  name: ollama\noutput:\n  output_dir: "
                    f"{(tmp_path / 'outputs').as_posix()}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # the commission is read against the YAML's folder, not this one
    assert await launch.main_async(launch.parse_args(["--config", str(yaml), "--no-axon-sidecar"])) == 2
    err = capsys.readouterr().err
    assert named in err and "no study was started" in err and "Traceback" not in err
    assert not (tmp_path / "outputs").exists() or not list((tmp_path / "outputs").iterdir()), "no quest folder"


# ---- the config ------------------------------------------------------------------------------------------------------

def test_the_question_becomes_the_topic_and_the_steps_it_gives_stay_off_whatever_the_config_says(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _commission(tmp_path / "order")
    yaml = tmp_path / "order" / "quest.yaml"
    yaml.write_text("commission: commission.json\npauses:\n  clarify: ask\n  scope: ask\nengine:\n  clarify_mode: auto\n"
                    "knowledge:\n  web_search: false\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with caplog.at_level("INFO", logger="frontier_insight.config"):
        cfg = Config.from_yaml(yaml)
    assert cfg.commission == (tmp_path / "order" / "commission.json").resolve()
    assert cfg.topic == "How fast does a tank drain through outlets of three sizes?"
    # The setup questions are gone: the keys load, and the log says once for each that it does nothing.
    gone = sorted(r.getMessage() for r in caplog.records if "no longer does anything" in r.getMessage())
    assert gone == ["config: engine.clarify_mode no longer does anything; the line can be removed.",
                    "config: pauses.clarify no longer does anything; the line can be removed.",
                    "config: pauses.scope no longer does anything; the line can be removed."], gone
    assert not [r for r in caplog.records if "are not used" in r.getMessage()], "nothing the commission overrides"
    assert cfg.pauses.papers is False
    assert cfg.engine.enable_analyze_reroute is False
    assert cfg.execution.timeout_s == 2 * 3600, "the commission's hours are the run's time limit when the config is silent"
    plain = Config(topic="a draining tank")
    assert plain.commission is None and plain.engine.enable_analyze_reroute is True


def test_the_commission_s_hours_cap_the_run_s_time_limit_the_config_sets(tmp_path: Path) -> None:
    _commission(tmp_path / "order")
    yaml = tmp_path / "order" / "quest.yaml"
    for given, limit in ((99999, 2 * 3600), (600, 600)):  # the smaller one is kept
        yaml.write_text(f"commission: commission.json\nexecution:\n  timeout_s: {given}\n", encoding="utf-8")
        assert Config.from_yaml(yaml).execution.timeout_s == limit
    in_code = Config(commission=tmp_path / "order" / "commission.json", execution=ExecutionConfig(sandbox="venv"))
    assert in_code.execution.timeout_s == 2 * 3600, "a limit left unset in code is the commission's"


@pytest.mark.parametrize("written", ['"99999"', "99999.0"])
def test_a_time_limit_written_in_another_form_the_config_accepts_is_capped_too(tmp_path: Path, written: str) -> None:
    _commission(tmp_path / "order")
    yaml = tmp_path / "order" / "quest.yaml"
    yaml.write_text(f"commission: commission.json\nexecution:\n  timeout_s: {written}\n", encoding="utf-8")
    assert Config.from_yaml(yaml).execution.timeout_s == 2 * 3600


@pytest.mark.asyncio
async def test_a_watch_checks_the_commission_again_after_its_wait_before_it_resumes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import argparse

    import launch
    from core import commission, job_watch

    path = _commission(tmp_path / "order")
    cfg = Config(commission=path, provider=ProviderConfig(name="openai"), knowledge=KnowledgeConfig(enabled=False),
                 output=OutputConfig(output_dir=tmp_path / "outputs"))
    root = tmp_path / "outputs" / "q9"
    commission.stage(path, root)
    job_watch.write_pending(root / ".fi", {"status": "pending", "id": "J1"}, "experiment.py")
    data = json.loads(path.read_text(encoding="utf-8"))

    async def wait(*_a: Any, **_k: Any) -> str:  # the commission is changed while the job runs
        path.write_text(json.dumps({**data, "scope": "five outlet diameters"}), encoding="utf-8")
        return "done"

    monkeypatch.setattr(job_watch, "watch", wait)
    monkeypatch.setattr(launch, "run_one", AsyncMock(side_effect=AssertionError("the quest is not resumed")))
    args = argparse.Namespace(watch="q9", watch_every=1, watch_max_hours=0.0, config=tmp_path / "order" / "quest.yaml",
                              auto_accept_on_pass=None)
    assert await launch._watch_quest(cfg, args, supervisor=None) == 2
    assert "not the one quest q9 was started from" in capsys.readouterr().err


def test_a_commission_with_a_missing_key_is_refused_on_load_and_at_the_door(tmp_path: Path) -> None:
    from core import commission

    path = _commission(tmp_path / "order", question=None)
    yaml = tmp_path / "order" / "quest.yaml"
    yaml.write_text("commission: commission.json\n", encoding="utf-8")
    with pytest.raises(commission.CommissionRefused, match="`question`"):
        Config.from_yaml(yaml)
    with pytest.raises(commission.CommissionRefused, match="`question`"):
        commission.door(path, None)  # a config built in code is refused at the door every start path runs


# ---- frozen into the quest; a resume with another stops -----------------------------------------------------------------

class _Stop(Exception):
    pass


@pytest.mark.asyncio
async def test_the_commission_and_its_full_texts_are_copied_into_the_quest_with_its_hash(tmp_path: Path) -> None:
    from core import audit_log, commission

    path = _commission(tmp_path / "order")
    eng = _engine(tmp_path, path)

    async def stop(_root: Any) -> None:
        raise _Stop()

    eng.executor.setup = stop  # the run is stopped just after the inputs are staged
    with pytest.raises(_Stop):
        await eng.run()
    root = eng.quest_root
    assert (root / "inputs" / "commission.json").read_bytes() == path.read_bytes()
    assert (root / "inputs" / "papers" / "tank_note.md").read_text(encoding="utf-8") == SOURCE_TEXT
    events = [e for e in audit_log.read(root / ".fi" / "audit.jsonl") if e.get("kind") == "commission_recorded"]
    assert events and events[-1]["sha256"] == commission.sha256(path) == commission.recorded_sha(root)


def test_a_resume_with_a_changed_commission_stops_and_an_unchanged_one_goes_on(tmp_path: Path) -> None:
    from core import commission

    path = _commission(tmp_path / "order")
    root = tmp_path / "out" / "q1"
    commission.stage(path, root)
    commission.door(path, root)  # the same file: goes on
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "scope": "five outlet diameters"}), encoding="utf-8")
    with pytest.raises(commission.CommissionRefused, match="not the one quest q1 was started from"):
        commission.door(path, root)
    with pytest.raises(commission.CommissionRefused, match="no longer names one"):
        commission.door(None, root)


def test_a_commission_given_to_a_quest_that_already_has_a_plan_is_refused(tmp_path: Path) -> None:
    from core import commission

    root = tmp_path / "out" / "q2"
    root.mkdir(parents=True)
    (root / "plan.md").write_text("# a plan\n", encoding="utf-8")
    with pytest.raises(commission.CommissionRefused, match="q2 was started without a commission file"):
        commission.door(_commission(tmp_path / "order"), root)


@pytest.mark.asyncio
async def test_the_command_line_stops_a_resume_with_a_changed_commission_before_the_quest_config_is_replaced(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import launch
    from core import commission

    monkeypatch.setattr("core.engine.LLMClient.chat", AsyncMock(side_effect=AssertionError("no model call is made")))
    path = _commission(tmp_path / "order")
    root = tmp_path / "outputs" / "q3"
    commission.stage(path, root)
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    (root / ".fi" / "state.sqlite").write_bytes(b"")
    own = "commission: commission.json\nprovider:\n  name: ollama\n"
    (root / "config.yaml").write_text(own, encoding="utf-8")
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "scope": "five outlet diameters"}), encoding="utf-8")
    yaml = tmp_path / "order" / "quest.yaml"
    yaml.write_text(own + f"output:\n  output_dir: {(tmp_path / 'outputs').as_posix()}\n", encoding="utf-8")
    rc = await launch.main_async(launch.parse_args(["--config", str(yaml), "--resume", "q3", "--no-axon-sidecar"]))
    assert rc == 2 and "not the one quest q3 was started from" in capsys.readouterr().err
    assert (root / "config.yaml").read_text(encoding="utf-8") == own, "the quest's own config was not replaced"


def test_the_quest_s_own_config_finds_its_frozen_commission(tmp_path: Path) -> None:
    from core import commission

    root = tmp_path / "out" / "q4"
    commission.stage(_commission(tmp_path / "order"), root)
    (root / "config.yaml").write_text("commission: commission.json\n", encoding="utf-8")
    assert Config.from_yaml(root / "config.yaml").commission == commission.staged_path(root).resolve()


# ---- the steps the commission gives -------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_skill_picker_and_the_design_are_given_the_commission_s_question_and_scope(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FI makes no research ideas, so the slot that carried the chosen idea was an empty ``{}``: the skill picker never
    saw what the study is limited to. It is given the commission's question and scope, and so are the design's
    prompts (the same slot)."""
    from core.skills import approval
    from core.skills.base import EXTERNAL_SOURCE, Skill

    monkeypatch.delenv("FI_EXTERNAL_SKILLS_DIRS", raising=False)
    monkeypatch.setenv("FI_SKILLS_DIR", str(tmp_path / "own_skills"))
    monkeypatch.setenv("FI_SKILLS_APPROVALS", str(tmp_path / "approvals.json"))
    folder = tmp_path / "agent" / "skills" / "flow-units"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: flow-units\ndescription: units for flow rates\n---\nUse SI.\n",
                                     encoding="utf-8")
    skill = Skill(name="flow-units", path=folder, source=EXTERNAL_SOURCE)
    approval.approve(skill.ledger_name, skill.content_hash(), approved_by="me", note="t")
    eng = _engine(tmp_path, _commission(tmp_path / "order"), skills_dirs=[str(folder.parent)],
                  skills_scan_known_dirs=False)
    asked: list[str] = []

    async def chat(prompt: str, node: str | None = None, **_kw: Any) -> str:
        if node == "select_skills":
            asked.append(prompt)
        return json.dumps({"skills": [], "declined": []})

    eng._chat = chat  # type: ignore[method-assign]
    await eng._node_select_skills({"topic": eng.config.topic})
    (prompt,) = asked
    given = ("Question: How fast does a tank drain through outlets of three sizes?\n"
             "Scope: three outlet diameters, one fill level")
    assert f"## The study\n\n{given}\n" in prompt and "flow-units" in prompt
    old = {"chosen_idea": {"title": "an old checkpoint's idea"}}
    assert eng._study_given(old) == given, "the commission fixes the study, whatever a checkpoint holds"
    # A quest with no commission: the direction an earlier FI's checkpoint chose, else nothing.
    eng._commissioned = lambda: False  # type: ignore[method-assign]
    assert eng._study_given({}) == "(none)"
    assert '"title": "an old checkpoint\'s idea"' in eng._study_given(old)


@pytest.mark.asyncio
async def test_the_literature_step_reads_only_the_commission_s_sources_and_says_so(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import commission

    monkeypatch.setattr("core.engine.Knowledge.asearch", AsyncMock(side_effect=AssertionError("nothing is searched")))
    path = _commission(tmp_path / "order")
    eng = _engine(tmp_path, path)
    commission.stage(path, eng.quest_root)
    said: list[str] = []
    eng._progress = said.append  # type: ignore[method-assign]
    eng._progress_stage("literature")
    assert said == ["[literature] Reading the sources the commission gives."]
    out = await eng._node_literature({"topic": eng.config.topic})
    [entry] = out["literature"]
    assert entry["metadata"]["source"] == "user_supplied" and PASSAGE in entry["content"]
    assert entry["metadata"]["title"] == "A made-up tank note" and entry["metadata"]["doi"] == "10.0000/tank.1"
    assert eng._client.chat.call_count == 0


@pytest.mark.asyncio
async def test_a_rerun_from_a_step_the_commission_gives_says_so_and_changes_nothing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    eng = _engine(tmp_path, _commission(tmp_path / "order"))

    async def no_env(*_a: Any, **_k: Any) -> None:
        return None

    eng.executor.setup = no_env
    eng._record_environment = no_env  # type: ignore[method-assign]
    eng._connect_llm = no_env  # type: ignore[method-assign]
    await eng.run(from_step="literature")
    assert "the literature step is not one FI did" in capsys.readouterr().out
    assert eng._client.chat.call_count == 0


# ---- the plan ------------------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_plan_is_shown_what_the_commission_fixes_and_plan_md_names_a_known_value_with_no_check(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import commission
    from core.engine import Engine
    from tests.test_plan_optimisation import EXTRA, _NO_OBJECTIONS
    from tests.test_run_checks import _draft

    async def off(self: Any, state: Any) -> None:
        return None

    monkeypatch.setattr(Engine, "_read_topic_before_the_prompt", off)
    path = _commission(tmp_path / "order")
    eng = _engine(tmp_path, path)
    commission.stage(path, eng.quest_root)
    lit = await eng._node_literature({"topic": eng.config.topic})
    prompts: list[str] = []

    async def chat(messages: list[dict[str, str]], **_kw: Any) -> str:
        if messages[-1]["content"].startswith("# Compute a Known Value"):
            return "(no program)"  # the known value is left unconfirmed (tests/test_known_values.py)
        if messages[-1]["content"].startswith("# Break the Study Into Parts"):
            return '{"breakdown": []}'  # the study split into parts before the plan (tests/test_breakdown.py)
        prompts.append(messages[-1]["content"])
        return json.dumps({**_draft({"n": [1, 2, 4]}, 4), "plan": EXTRA}) if len(prompts) == 1 else _NO_OBJECTIONS

    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=chat)})()
    await eng._node_plan({"topic": eng.config.topic, "iteration": 0, **lit})
    assert "WHAT THE COMMISSION FIXES" in prompts[0]
    assert "name 'drain constant': 0.25 with tolerance 0.01, for " + CASE + "; stated in [1]" in prompts[0] and PASSAGE in prompts[0]
    plan_md = (eng.quest_root / "plan.md").read_text(encoding="utf-8")
    assert "known value 'drain constant' (0.25 with tolerance 0.01) has no check in this plan" in plan_md
    assert commission.oracle_gaps(commission.read(path), {"oracles": [{"name": "Drain  Constant", "kind": "published_value"}]}) == []


# ---- handed back -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("reason", ["known_value_mismatch", "plan_contradicts_sources", "scope_exceeds_cap"])
def test_the_return_record_leads_with_its_reason_and_quality_json_says_it(tmp_path: Path, reason: str) -> None:
    from core import quality_report

    eng = _engine(tmp_path, _commission(tmp_path / "order"))
    eng._return_to_qc(reason, "the study cannot be done as commissioned", {"seconds_per_setting": 3.0}, ["timed it"])
    text = (eng.quest_root / "needs" / "STUCK.json").read_text(encoding="utf-8")
    record = json.loads(text)
    assert list(record)[:3] == ["return_reason", "kind", "evidence"] and text.lstrip("{\n ").startswith('"return_reason"')
    assert record["return_reason"] == reason and record["kind"] == "returned"
    assert record["evidence"] == {"seconds_per_setting": 3.0} and record["problem"] and record["say"]
    outcome = quality_report.build(eng.quest_root, running=False)["outcome"]
    assert outcome["kind"] == "honest_stop" and outcome["return_reason"] == reason
    assert outcome["line"].startswith(f"FI handed the commissioned study back ({reason}): the study cannot be done")


def test_a_reason_that_is_not_one_of_the_three_is_refused(tmp_path: Path) -> None:
    eng = _engine(tmp_path, _commission(tmp_path / "order"))
    with pytest.raises(ValueError, match="scope_exceeds_cap"):
        eng._return_to_qc("missing_field", "p", {}, [])


@pytest.fixture
def _timing(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine import Engine

    exact_timing.install(monkeypatch)

    async def off(self: Any, state: Any) -> None:
        return None

    monkeypatch.setattr(Engine, "_read_topic_before_the_prompt", off)


async def _too_long(tmp_path: Path) -> tuple[Any, dict[str, Any]]:
    """A study about one of whose 60 settings fits the time allowed: FI's own timing stops it as too long."""
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=8, grid={"n": [1, 2, 4], "k": list(range(20))})
    return eng, runner


RESIZE_ASK = "This study is commissioned, so FI does not leave"


def _resize_answers(eng: Any, answers: list[Any]) -> list[str]:
    """The plan's model answers FI's asks to make a commissioned study smaller with ``answers`` in turn (a dict is sent as
    JSON; the last one is repeated); every other request goes to the model the test had. Returns the asks, as sent."""
    asked: list[str] = []
    before = eng._client.chat

    async def chat(messages: list[dict[str, str]], **kw: Any) -> str:
        prompt = messages[-1]["content"]
        if RESIZE_ASK not in prompt:
            return await before(messages, **kw)
        asked.append(prompt)
        answer = answers[min(len(asked), len(answers)) - 1]
        return json.dumps(answer) if isinstance(answer, dict) else str(answer)

    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=chat)})()
    return asked


#: A smaller study that keeps every value of `n` (three values: all stay) and both ends of the swept `k` with five of its
#: values: 15 settings, which fit the time at 2 runs each.
FITS = {"n": [1, 2, 4], "k": [0, 5, 10, 15, 19]}
#: A smaller study by the same rules that does not fit the time even at 10 runs each (18 settings).
TOO_BIG = {"n": [1, 2, 4], "k": [0, 4, 8, 12, 16, 19]}
#: The second answer, made smaller again from TOO_BIG (only values it has): 15 settings.
AGAIN = {"n": [1, 2, 4], "k": [0, 4, 8, 16, 19]}


def _smaller(grid: dict[str, list[Any]], runs: int | None = None, sid: str = "S90") -> dict[str, Any]:
    """A re-size answer: the grid (and runs per setting) it keeps, with its entry (a new id) in the simplifications."""
    protocol: dict[str, Any] = {"grid": grid, "simplifications": [
        {"id": sid, "replaces": "the whole grid", "because": "it fits the time", "effect": "fewer outlet values",
         "probe": "compare with the whole grid"}]}
    if runs is not None:
        protocol["runs_per_setting"] = runs
    return {"protocol": protocol}


@pytest.mark.asyncio
async def test_a_commissioned_grid_that_does_not_fit_is_made_smaller_by_its_plan_and_timed_again(tmp_path: Path,
                                                                                               _timing: None) -> None:
    """The failing input of backlog -705: a commissioned grid of which fewer than one in ten settings fit was handed back as
    'a commissioned grid of settings is not made smaller'. Now its plan is asked to make it smaller, with FI's cost, before
    the speed-up and the shared-process check, and the smaller study is timed again and runs."""
    from core import paper_facts, plan, run_estimate
    from core.engine_base import RESIZE_NOTE

    eng, runner = await _too_long(tmp_path)
    assert not [i for i in paper_facts.required_items(eng.quest_root) if i.name == paper_facts.SMALLER_STUDY_NAME]
    eng.config.commission = _commission(tmp_path / "order")
    shared: list[int] = []

    async def sharing(*_a: Any, **_k: Any) -> None:
        shared.append(1)

    eng._group_settings = sharing  # type: ignore[method-assign]
    asked = _resize_answers(eng, [_smaller(FITS, runs=2)])
    state = {"iteration": 0}
    assert await eng._size_the_run(state, runner, sys.executable, None) is None, "the smaller study goes on to its run"
    assert len(asked) == 1 and not shared, "asked once, before the shared-process check"
    ask = asked[0]
    assert "60 settings" in ask and "fewer than one in ten" in ask
    assert " to start and " in ask and " for each run" in ask, "FI's cost per setting start and per run"
    assert "keeps both its ends and at least 5" in ask and "What the commission fixes" in ask
    protocol = plan.load_design(eng.quest_root)[0]["protocol"]
    assert protocol["grid"] == FITS and protocol["runs_per_setting"] == 2
    entry = protocol["simplifications"][-1]
    assert "FI's count: 60 settings -> 15" in entry["because"], "FI writes the size of the cut from its own count"
    assert any(r.get("note") == RESIZE_NOTE for r in plan.history(eng.quest_root))
    said = [i.sentence for i in paper_facts.required_items(eng.quest_root) if i.name == paper_facts.SMALLER_STUDY_NAME]
    assert len(said) == 1 and "15 settings instead of 60" in said[0], "the paper says how much smaller the study is"
    record = run_estimate.read_record(eng.quest_root)
    assert record["fits"] is True and record["cells"] == 15, "the smaller study was timed again and fits"
    assert eng._design_after_sizing(state)["protocol"]["grid"] == FITS
    assert not (eng.quest_root / "needs" / "STUCK.json").exists()
    # designed again since: the study is no longer the one the cut gave, so nothing is said of the cut
    text = plan.plan_path(eng.quest_root).read_text(encoding="utf-8")
    again = plan.edit_design_block(text, lambda d: {**d, "protocol": {**d["protocol"], "runs_per_setting": 1}})
    plan.plan_path(eng.quest_root).write_text(again, encoding="utf-8")
    assert not [i for i in paper_facts.required_items(eng.quest_root) if i.name == paper_facts.SMALLER_STUDY_NAME]


@pytest.mark.asyncio
async def test_the_smaller_study_is_held_to_the_fewest_runs_of_each_part(tmp_path: Path, _timing: None) -> None:
    """The plan's minimum of 50 is for the share its quick runs measure: an answer that takes that share below 50 is refused
    and asked once more, and one that gives the long sweeps 20 runs is used."""
    from core import plan
    from tests.test_runs_per_part import MIXER, _estimated, _timed

    eng, _runner = await _too_long(tmp_path)
    eng.config.commission = _commission(tmp_path / "order")
    path = plan.plan_path(eng.quest_root)
    path.write_text(plan.edit_design_block(path.read_text(encoding="utf-8"), lambda d: {
        **d, "protocol": {"simplifications": [], **MIXER}}), encoding="utf-8")

    def parts(quick: int, sweep: int) -> dict[str, Any]:
        answer = _smaller(MIXER["grid"])
        return {"protocol": {**answer["protocol"], "sub_studies": [
            {**part, "runs": n} for part, n in zip(MIXER["sub_studies"], (quick, sweep))]}}

    asked = _resize_answers(eng, [parts(40, 20), parts(50, 20)])
    probes = _timed()
    assert await eng._resize_commissioned({"iteration": 0}, _estimated(probes), 9000.0, probes) is True
    assert len(asked) == 2 and "`quick runs` has 40 `runs`, where the plan allows 50 to 100" in asked[1]
    kept = plan.load_design(eng.quest_root)[0]["protocol"]
    assert [part["runs"] for part in kept["sub_studies"]] == [50, 20] and kept["grid"] == MIXER["grid"]
    assert "100 runs each -> 20 in `long sweeps`" in kept["simplifications"][-1]["because"]


@pytest.mark.asyncio
async def test_the_plan_is_asked_for_the_time_left_after_the_check_of_shared_processes(
        tmp_path: Path, _timing: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """A live study spent 3 h on that check and its plan was then asked to fit the 6 h 13 min there had been before it."""
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=150, grid={"n": [1, 2, 4], "k": list(range(20))})
    eng.config.commission = _commission(tmp_path / "order")
    clock, given = {"left": 150.0}, []

    async def sharing(*_a: Any, **_k: Any) -> None:
        clock["left"] = 80.0

    async def resize(_state: Any, _est: Any, limit_s: float, _probes: Any) -> None:
        given.append(limit_s)

    eng._time_left_s = lambda: clock["left"]  # type: ignore[method-assign]
    eng._group_settings, eng._resize_commissioned = sharing, resize  # type: ignore[method-assign]
    monkeypatch.setattr("core.run_estimate.runs_alone_too_long", lambda *_a, **_k: False)  # the check is worth running
    await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert clock["left"] == 80.0 and given and set(given) == {80.0}, (clock, given)


@pytest.mark.asyncio
async def test_a_smaller_study_that_still_does_not_fit_is_asked_once_more_with_fi_s_timing_of_it(tmp_path: Path,
                                                                                              _timing: None) -> None:
    from core import plan

    eng, runner = await _too_long(tmp_path)
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [_smaller(TOO_BIG, 10), _smaller(AGAIN, 2, sid="S91")])
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert len(asked) == 2
    assert "FI timed the smaller study you gave before: the experiment's 18 settings" in asked[1]
    assert plan.load_design(eng.quest_root)[0]["protocol"]["grid"] == AGAIN


@pytest.mark.asyncio
async def test_a_commissioned_study_still_too_long_after_two_asks_is_handed_back(tmp_path: Path, _timing: None) -> None:
    from core import plan

    eng, runner = await _too_long(tmp_path)
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [_smaller(TOO_BIG, 10), _smaller(AGAIN, 8, sid="S91")])
    record = await _handed_back(eng, await eng._size_the_run({"iteration": 0}, runner, sys.executable, None))
    assert len(asked) == 2, "two asks at most"
    assert record["return_reason"] == "scope_exceeds_cap" and record["evidence"]["settings"] == 15
    assert plan.load_design(eng.quest_root)[0]["protocol"]["grid"] == AGAIN
    # a resume does not ask a third time
    assert (await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)) is not None and len(asked) == 2


@pytest.mark.asyncio
async def test_the_resizes_of_a_study_make_three_model_calls_at_most_also_across_a_resume(tmp_path: Path,
                                                                                         _timing: None) -> None:
    """Review finding: two re-sizes with the ask's built-in retry could make four calls. A refused answer is asked once
    more with FI's reason while calls are left (here the first ask took two), and the calls are counted in the quest's
    record."""
    from core import run_checks

    eng, runner = await _too_long(tmp_path)
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [{"protocol": {}}, _smaller(TOO_BIG, 10), {"protocol": {}}, _smaller(FITS, 2, "S92")])
    record = await _handed_back(eng, await eng._size_the_run({"iteration": 0}, runner, sys.executable, None))
    assert len(asked) == 3, "the refused first answer, its retry, and the second ask, with no call left for a retry"
    assert record["return_reason"] == "scope_exceeds_cap"
    assert json.loads((eng.quest_root / ".fi" / run_checks.RESIZE_CALLS_FILE).read_text(encoding="utf-8")) == {"calls": 3}
    # a resume (a new session, the same quest) asks no more
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is not None and len(asked) == 3


@pytest.mark.asyncio
async def test_a_refused_second_answer_is_asked_once_more_when_the_first_ask_needed_no_retry(tmp_path: Path,
                                                                                            _timing: None) -> None:
    """A commissioned study was handed back over one refused second answer although one of its three calls was left."""
    from core import plan

    eng, runner = await _too_long(tmp_path)
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [_smaller(TOO_BIG, 10), {"protocol": {}}, _smaller(AGAIN, 2, sid="S91")])
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None, "the study goes on to its run"
    assert len(asked) == 3 and plan.load_design(eng.quest_root)[0]["protocol"]["grid"] == AGAIN


@pytest.mark.asyncio
async def test_a_plan_written_by_the_resize_is_always_timed_again(tmp_path: Path, _timing: None) -> None:
    """Review finding: an error after plan.md was written handed the study back with the old timing. Now the plan as
    written is timed again."""
    from core import plan, run_estimate

    eng, runner = await _too_long(tmp_path)
    eng.config.commission = _commission(tmp_path / "order")
    _resize_answers(eng, [_smaller(FITS, 2)])
    real = eng._revise_plan_parts

    async def written_then_failed(*a: Any, **k: Any) -> Any:
        await real(*a, **k)
        raise OSError("the plan's record could not be written just now")

    eng._revise_plan_parts = written_then_failed  # type: ignore[method-assign]
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None
    assert plan.load_design(eng.quest_root)[0]["protocol"]["grid"] == FITS
    record = run_estimate.read_record(eng.quest_root)
    assert record["fits"] is True and record["cells"] == 15, "the plan as written was timed again"


@pytest.mark.parametrize("answer,why", [
    (_smaller({"n": [1, 2]}), "`k` is in the plan now and missing from your answer"),
    (_smaller({"n": [1, 2], "k": [0, 5, 10, 15, 19]}, 2), "leaves out 4, an end of the range it sweeps"),
    (_smaller({"n": [1, 2, 4], "k": [0, 19]}, 2), "keeps 2 of its 20 values: a swept number keeps at least 5"),
    (_smaller({"n": [1, 2, 4], "k": [0, 5, 10, 15, 40]}, 2), "takes 40, which it did not have"),
    (_smaller({"n": [1, 2, 4], "k": [0, 5, 10, 15, 19]}, 80), "more than the plan's 40"),
    ({"protocol": {**_smaller(FITS)["protocol"], "in_each_run": {"k": list(range(20))}}},
     "which this request does not concern"),
])
@pytest.mark.asyncio
async def test_a_smaller_study_that_drops_a_comparison_or_moves_it_inside_a_run_is_refused(
        tmp_path: Path, _timing: None, answer: dict[str, Any], why: str) -> None:
    from core import plan

    eng, runner = await _too_long(tmp_path)
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [answer])
    await _handed_back(eng, await eng._size_the_run({"iteration": 0}, runner, sys.executable, None))
    assert len(asked) == 2 and why in asked[1], "asked once more with FI's reason"
    assert plan.load_design(eng.quest_root)[0]["protocol"]["grid"] == {"n": [1, 2, 4], "k": list(range(20))}


@pytest.mark.asyncio
async def test_a_commissioned_study_that_fits_is_not_asked_to_be_smaller(tmp_path: Path, _timing: None) -> None:
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=3600, grid={"n": [1, 2, 4], "k": [0, 1]})
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [_smaller({"n": [1, 2], "k": [0, 1]})])
    assert await eng._size_the_run({"iteration": 0}, runner, sys.executable, None) is None and asked == []


@pytest.mark.asyncio
async def test_a_commissioned_study_not_one_of_whose_settings_fits_is_handed_back_unasked(tmp_path: Path,
                                                                                        _timing: None) -> None:
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=2, grid={"n": [2, 4], "k": [0, 1]})
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [_smaller({"n": [2, 4], "k": [0, 1]}, 10)])
    record = await _handed_back(eng, await eng._size_the_run({"iteration": 0}, runner, sys.executable, None))
    assert asked == [] and record["return_reason"] == "scope_exceeds_cap"


def test_fi_s_reading_of_a_resize_keeps_every_comparison() -> None:
    from core.engine_base import _resize_problems

    rate = [1, 2, 3, 4, 5, 6, 7, 8]
    before = {"grid": {"method": ["A", "B", "C"], "rate": rate, "size": [10]},
              "sub_studies": [{"name": "rates", "vary": ["method", "rate"], "hold": {}},
                              {"name": "methods", "vary": ["method"], "hold": {"rate": 1}}],
              "controls": [{"name": "at rest", "setting": {"method": "A", "rate": 3, "size": 10}}],
              "comparisons": [{"id": "pair", "result": "level", "across": "rate", "values": [1, 5], "how": "difference"}],
              "in_each_run": {"level": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}, "runs_per_setting": 50, "min_runs_per_setting": 20}
    good = {**before, "grid": {"method": ["A", "B", "C"], "rate": [1, 3, 5, 6, 8], "size": [10]},
            "in_each_run": {"level": [0.1, 0.2, 0.4, 0.5, 0.6]}, "runs_per_setting": 20}
    assert _resize_problems(before, good) == []

    def grid(**axes: Any) -> dict[str, Any]:
        return {**good, "grid": {**good["grid"], **axes}}

    assert _resize_problems(before, grid(method=["A", "B", "C", "D"]))
    dropped = _resize_problems(before, grid(method=["A", "C"]))
    assert dropped and "leaves out B: a named value is one side of a comparison" in dropped[0], \
        "a named value is a comparison: it is never thinned"
    assert any("leaves out 3, which the plan's controls or comparisons run at" in p for p in
               _resize_problems(before, grid(rate=[1, 4, 5, 6, 8]))), "a control's value"
    assert any("leaves out 5, which the plan's controls or comparisons run at" in p for p in
               _resize_problems(before, grid(rate=[1, 3, 4, 6, 8]))), "a comparison's value"
    # a swept number keeps both its ends, at least SWEEP_FLOOR of its values, and only values it had
    assert any("leaves out 8, an end of the range it sweeps" in p for p in _resize_problems(before, grid(rate=[1, 3, 5, 6, 7])))
    assert any("keeps 3 of its 8 values: a swept number keeps at least 5" in p
               for p in _resize_problems(before, grid(rate=[1, 5, 8])))
    assert any("keeps 4 of its 8 values: a swept number keeps at least 5" in p
               for p in _resize_problems(before, grid(rate=[1, 3, 5, 8])))
    assert not any("a swept number keeps at least" in p for p in _resize_problems(before, grid(rate=[1, 3, 5, 6, 8]))), \
        "both ends and five of its own values is enough"
    assert any("takes 4.5, which it did not have" in p for p in _resize_problems(before, grid(rate=[1, 3, 4.5, 5, 8])))
    # the same for each list a run goes through
    assert any("`protocol.in_each_run` `level` keeps 3 of its 6 values" in p
               for p in _resize_problems(before, {**good, "in_each_run": {"level": [0.1, 0.3, 0.6]}}))
    assert _resize_problems(before, {**good, "sub_studies": before["sub_studies"][:1]}), "a sub-study left out"
    moved = [before["sub_studies"][0], {**before["sub_studies"][1], "hold": {"rate": 8}}]
    assert any("the sub-study `methods` holds `rate` at other values" in p
               for p in _resize_problems(before, {**good, "sub_studies": moved})), "a sub-study's held value moved"
    # Review finding (pass 2): sub-studies that vary the same setting are matched whole, in any order, and a held value
    # added where none was held is a moved value too.
    twins = {**before, "sub_studies": [{"name": "plain", "vary": ["rate"], "hold": {}},
                                       {"name": "held", "vary": ["rate"], "hold": {"method": "A"}}]}
    assert _resize_problems(twins, {**good, "sub_studies": twins["sub_studies"][::-1]}) == [], "only reordered"
    added = [twins["sub_studies"][0], {**twins["sub_studies"][1], "hold": {"method": "A", "size": 10}}]
    assert any("the sub-study `held` holds `size` at other values" in p
               for p in _resize_problems(twins, {**good, "sub_studies": added})), "a held value added"
    unheld = {**before, "sub_studies": [{"name": "plain", "vary": ["rate"]}]}
    assert _resize_problems(unheld, {**good, "sub_studies": [{"name": "plain", "vary": ["rate"], "hold": {"method": "B"}}]}), \
        "a sub-study that held nothing now holds a value"
    assert _resize_problems(before, {**good, "sub_studies": [{**s, "levels": {"rate": [1]}} for s in before["sub_studies"]]})
    assert _resize_problems(before, {**good, "in_each_run": {"level": [*before["in_each_run"]["level"], 0.7]}}), \
        "more points in a run"
    assert _resize_problems(before, {**good, "in_each_run": {"level": [0.1], "rate": [1, 2]}}), "a setting moved inside"
    assert _resize_problems(before, {**good, "runs_per_setting": 10}), "below the plan's minimum"
    assert _resize_problems(before, grid(extra=[1, 2])), "a new setting"


def test_a_resize_keeps_the_numbered_cases_of_a_setting_and_its_range() -> None:
    """Review finding: an all-number setting is not only a sweep. `case: [10, 20, 30, 40]` -> `[20, 30]` dropped two of
    its cases and shrank its range, and FI's reading took it."""
    from core.engine_base import _resize_problems

    before = {"grid": {"case": [10, 20, 30, 40]}, "runs_per_setting": 10}
    problems = _resize_problems(before, {"grid": {"case": [20, 30]}, "runs_per_setting": 10})
    assert problems and "leaves out 10, 40, an end of the range it sweeps" in problems[0]
    assert _resize_problems(before, {"grid": {"case": [10, 20, 40]}, "runs_per_setting": 10}), \
        "four values, fewer than the floor: all stay"
    assert _resize_problems(before, {"grid": {"case": [10, 20, 30, 40]}, "runs_per_setting": 5}) == []


def test_a_resize_never_gives_a_setting_more_runs() -> None:
    """Review finding: 100 settings x 10 runs -> 2 settings x 40 runs was counted smaller and taken."""
    from core.engine_base import _resize_problems

    before = {"grid": {"a": [f"m{i}" for i in range(10)], "x": list(range(10))}, "runs_per_setting": 10}
    after = {"grid": {"a": [f"m{i}" for i in range(10)], "x": [0, 2, 4, 6, 9]}, "runs_per_setting": 40}
    assert any("`protocol.runs_per_setting` is 40, more than the plan's 10" in p for p in _resize_problems(before, after))
    assert _resize_problems(before, {**after, "runs_per_setting": 10}) == []


@pytest.mark.asyncio
async def test_a_commissioned_study_whose_plan_cannot_make_it_fit_is_handed_back_with_its_plan_as_it_was(
        tmp_path: Path, _timing: None) -> None:
    from core import plan

    eng, runner = await _too_long(tmp_path)
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [{"protocol": {}}])
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and "handed back" in patch["exec_result"]["too_long"]
    assert "the plan was asked to make the commissioned study smaller and it still does not fit" in \
        patch["exec_result"]["too_long"]
    assert len(asked) == 2 and plan.load_design(eng.quest_root)[0]["protocol"]["grid"]["k"] == list(range(20))
    state = {"exec_result": patch["exec_result"], "result_json": {}, "iteration": 0,
             "exec_give_up_reason": patch["exec_result"]["too_long"]}
    verdict = eng._no_results_verdict(state)
    assert verdict is not None and not verdict.get("redesign") and not verdict.get("fit_request")
    assert verdict["stuck"] is True and verdict["stuck_reason"] == "too_long"
    await eng._node_stuck_no_findings({**state, "evidence_assessment": verdict})
    record = json.loads((eng.quest_root / "needs" / "STUCK.json").read_text(encoding="utf-8"))
    assert list(record)[0] == "return_reason" and record["return_reason"] == "scope_exceeds_cap"
    assert record["kind"] == "returned" and record["evidence"]["settings"] == 60
    assert record["evidence"]["seconds_per_setting"] > 0, "FI's measured time of one setting"
    assert "cannot be done in the time allowed" in record["problem"] and "handed back" in record["problem"]


@pytest.mark.asyncio
async def test_too_long_without_a_commission_still_asks_the_plan_once_for_a_study_that_fits(tmp_path: Path,
                                                                                          _timing: None) -> None:
    eng, runner = await _too_long(tmp_path)
    patch = await eng._size_the_run({"iteration": 0}, runner, sys.executable, None)
    assert patch is not None and "asks the plan once for a study that fits" in patch["exec_result"]["too_long"]
    verdict = eng._no_results_verdict({"exec_result": patch["exec_result"], "result_json": {}, "iteration": 0,
                                       "exec_give_up_reason": patch["exec_result"]["too_long"]})
    assert verdict is not None and verdict["redesign"] is True and verdict.get("fit_request")


@pytest.mark.asyncio
async def test_the_summary_carries_the_commission_s_hash(tmp_path: Path) -> None:
    import launch
    from core import commission
    from core.engine import QuestArtifacts

    path = _commission(tmp_path / "order")
    eng = _engine(tmp_path, path)
    commission.stage(path, eng.quest_root)
    eng._return_to_qc("scope_exceeds_cap", "too long", {}, [])
    summary = await launch._finish_outputs(eng.config, QuestArtifacts(quest_id=eng.quest_id, quest_root=eng.quest_root),
                                           supervisor=None)  # type: ignore[arg-type]
    assert summary["commission_sha256"] == commission.sha256(path)


@pytest.mark.parametrize("value,passage", [(0.888, "measured as 0.8880 at rest"), (0.888, "a ratio of .888"),
                                           (1200, "about 1,200 cycles"), (0.001, "an error of 1e-3"),
                                           (0.001, "an error of 1 x 10^-3"), (-0.3, "a change of −0.3 per step"),
                                           (25000.0, "a load of 2.5E4 newtons")])
def test_a_value_is_found_in_its_passage_however_the_number_is_written(value: float, passage: str) -> None:
    from core import commission

    assert commission.number_in_text(value, passage)
    assert not commission.number_in_text(value * 1.01, passage)
    assert not commission.number_in_text(-value, passage), "the sign is part of the number"


def test_the_web_page_refuses_it_before_a_quest_folder_is_made(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from web.server import make_app

    path = _commission(tmp_path / "order", known_values=_known(passage="The drain constant is 0.25 per day, said nowhere"))
    out = tmp_path / "outputs"
    out.mkdir()
    r = TestClient(make_app(out)).post("/api/quests/start", json={"yaml": f"commission: {path.as_posix()}\n"})
    assert r.status_code == 400 and "not in its source file" in r.json()["detail"]
    assert [p for p in out.iterdir() if p.is_dir() and (p / ".fi").exists()] == [], "no quest folder"


async def _handed_back(eng: Any, patch: dict[str, Any] | None) -> dict[str, Any]:
    """The stop FI's sizing returned, carried through the gate and the stop step: the record in needs/STUCK.json."""
    assert patch is not None and patch["exec_result"].get("too_long"), "the study stops instead of being made smaller"
    state = {"exec_result": patch["exec_result"], "result_json": {}, "iteration": 0,
             "exec_give_up_reason": patch["exec_result"]["too_long"]}
    verdict = eng._no_results_verdict(state)
    assert verdict is not None and verdict["stuck"] is True and not verdict.get("fit_request")
    await eng._node_stuck_no_findings({**state, "evidence_assessment": verdict})
    return json.loads((eng.quest_root / "needs" / "STUCK.json").read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_a_commissioned_study_one_in_ten_of_whose_settings_fit_is_asked_to_be_smaller_never_cut(
        tmp_path: Path, _timing: None) -> None:
    from core import run_estimate
    from tests.test_too_big_to_fit import _sizing

    eng, _model, runner = await _sizing(tmp_path, timeout_s=8, grid={"n": [1, 2, 4], "k": [0, 1]})  # 6 settings, 1 fits
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [{"protocol": {}}])
    record = await _handed_back(eng, await eng._size_the_run({"iteration": 0}, runner, sys.executable, None))
    assert len(asked) == 2 and "fewer than one in ten" not in asked[0], "asked after the speed-up, at the cut"
    assert "truncated" not in run_estimate.read_record(eng.quest_root), "nothing was run cut at the time limit"
    assert record["return_reason"] == "scope_exceeds_cap" and record["evidence"]["settings"] == 6


@pytest.mark.asyncio
async def test_a_commissioned_study_whose_runs_fi_would_lower_is_handed_back_with_its_runs_kept(tmp_path: Path,
                                                                                              _timing: None) -> None:
    from core import plan, run_estimate
    from tests.test_run_checks import _sizing

    eng, _model, runner, _ex = await _sizing(tmp_path, timeout_s=8, min_runs_per_setting=8)
    eng.config.commission = _commission(tmp_path / "order")
    asked = _resize_answers(eng, [{"protocol": {}}])
    record = await _handed_back(eng, await eng._size_the_run({"iteration": 0}, runner, sys.executable, None))
    assert len(asked) == 2, "the plan was asked (FI does not lower a commissioned study's runs itself)"
    assert plan.load_design(eng.quest_root)[0]["protocol"]["runs_per_setting"] == 40, "the plan's runs are kept"
    assert not run_estimate.read_record(eng.quest_root).get("reduced")
    assert record["return_reason"] == "scope_exceeds_cap" and record["kind"] == "returned"


# ---- every door that continues a quest; what is frozen stays frozen ------------------------------------------------------

@pytest.mark.asyncio
async def test_a_resume_stops_when_the_quest_s_own_copy_of_the_commission_or_a_source_changed(tmp_path: Path) -> None:
    from core import commission

    path = _commission(tmp_path / "order")
    eng = _engine(tmp_path, path)

    async def stop(_root: Any) -> None:
        raise _Stop()

    eng.executor.setup = stop
    with pytest.raises(_Stop):
        await eng.run()
    root = eng.quest_root
    commission.door(path, root)  # nothing changed: goes on
    for rel in ("inputs/commission.json", "inputs/papers/tank_note.md"):  # the file handed over is unchanged
        before = (root / rel).read_bytes()
        (root / rel).write_bytes(before.replace(b"0.25", b"0.35"))
        with pytest.raises(commission.CommissionRefused, match=f"{rel} changed or missing"):
            commission.door(path, root)
        (root / rel).write_bytes(before)
    (root / "inputs" / "papers" / "tank_note.md").unlink()
    with pytest.raises(commission.CommissionRefused, match="changed or missing"):
        commission.door(path, root)


@pytest.mark.asyncio
async def test_watching_a_quest_runs_the_same_door_before_it_continues_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import launch
    from core import commission

    monkeypatch.setattr(launch, "_watch_quest", AsyncMock(side_effect=AssertionError("the quest is not continued")))
    path = _commission(tmp_path / "order")
    root = tmp_path / "outputs" / "q5"
    commission.stage(path, root)
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    (root / ".fi" / "state.sqlite").write_bytes(b"")
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "scope": "five outlet diameters"}), encoding="utf-8")
    yaml = tmp_path / "order" / "quest.yaml"
    yaml.write_text(f"commission: commission.json\nprovider:\n  name: ollama\noutput:\n  output_dir: "
                    f"{(tmp_path / 'outputs').as_posix()}\n", encoding="utf-8")
    rc = await launch.main_async(launch.parse_args(["--config", str(yaml), "--watch", "q5", "--no-axon-sidecar"]))
    assert rc == 2 and "not the one quest q5 was started from" in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["--config", "--fleet"])
async def test_a_refused_commission_starts_no_service_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str], flag: str) -> None:
    import launch
    from core import axon_sidecar

    started: list[int] = []
    monkeypatch.setattr(axon_sidecar, "ensure_axon_up", lambda *a, **k: started.append(1))
    monkeypatch.setattr("core.engine.LLMClient.chat", AsyncMock(side_effect=AssertionError("no model call is made")))
    _commission(tmp_path / "order", doubts=None)
    yaml = tmp_path / "order" / "quest.yaml"
    yaml.write_text(f"commission: commission.json\nprovider:\n  name: ollama\noutput:\n  output_dir: "
                    f"{(tmp_path / 'outputs').as_posix()}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert await launch.main_async(launch.parse_args([flag, str(yaml)])) == 2
    assert started == [], "the knowledge service was not started for a study that is refused"
    assert "`doubts`" in capsys.readouterr().err


def test_a_number_that_is_one_side_of_a_fraction_is_not_the_value() -> None:
    from core import commission

    assert not commission.number_in_text(1, "a ratio of 1/2 at rest")
    assert not commission.number_in_text(2, "a ratio of 1 / 2 at rest")
    assert commission.number_in_text(1, "a ratio of 1 to 2 at rest")
    assert commission.number_in_text(0.25, "a drain constant of 0.25/h at rest"), "a unit written with / is no fraction"
    assert commission.number_in_text(10, "a flow of 10 / min at rest")
    for bracketed in ("a ratio of 1/(2) at rest", "a ratio of (1)/2 at rest", "a ratio of (1)/(2) at rest"):
        assert not commission.number_in_text(1, bracketed) and not commission.number_in_text(2, bracketed)
    for nested in ("a ratio of 1/((2)) at rest", "a ratio of ((1))/2 at rest", "a ratio of [(1)] / [(2)] at rest"):
        assert not commission.number_in_text(1, nested) and not commission.number_in_text(2, nested)
    assert commission.number_in_text(0.5, "a share of (0.5) at rest"), "a bracket alone makes no fraction"


def test_an_exponent_is_read_on_its_own_line_only_and_one_no_float_holds_is_no_number() -> None:
    from core import commission

    header = "Revista, vol. 45, e20230014, 2023\n\ne20230014-4\nThe period of a made-up swing"
    assert commission.number_in_text(2023, header), "the year of a page header is the year, not 2023e20230014"
    assert not commission.number_in_text(1.01741, header)
    assert commission.number_in_text(0.0015, "a drain of 1.5 e-3 per hour") and commission.number_in_text(0.002, "2 x 10^-3")
    assert not commission.number_in_text(2.0, "a drain of 2e400 per hour"), "an exponent no float holds is no number"


def _staged_and_read(tmp_path: Path, files: tuple[str, ...]) -> tuple[dict[str, str], int]:
    """The commission's sources at ``files`` staged into a quest: their staged names, and how many the reader read."""
    import logging

    from core import commission
    from core.engine_base import _ingest_user_dropped_papers

    folder = tmp_path / "order"
    known = [{**_known()[0], "name": f"value {i}", "source": {"title": f"note {i}", "file": rel}}
             for i, rel in enumerate(files)]
    path = _commission(folder, known_values=known)
    for i, rel in enumerate(files):
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(f"Source {i}. " + SOURCE_TEXT, encoding="utf-8")
    root = tmp_path / "out" / "q6"
    commission.stage(path, root)
    return commission.staged_names(commission.read(path)), _ingest_user_dropped_papers(
        root, [], set(), logging.getLogger("test"))[1]


def test_two_sources_whose_names_differ_only_in_case_are_both_kept(tmp_path: Path) -> None:
    names, read = _staged_and_read(tmp_path, ("a/Tank.md", "b/tank.md"))
    assert len({n.lower() for n in names.values()}) == 2, names
    assert read == 2, "both sources are read"


def test_a_source_named_as_the_papers_reader_skips_is_staged_under_a_name_it_reads(tmp_path: Path) -> None:
    names, read = _staged_and_read(tmp_path, ("README.md", ".hidden.md"))
    assert not any(n.startswith(".") or n.lower() == "readme.md" for n in names.values()), names
    assert read == 2, "every source the commission gives is read"


@pytest.mark.asyncio
async def test_the_settings_a_commission_overrides_are_named_once_in_the_quest_s_run_log(tmp_path: Path) -> None:
    from core.engine import Engine

    path = _commission(tmp_path / "order")
    eng = Engine(Config(commission=path, provider=ProviderConfig(name="openai"), pauses=PausesConfig(papers=True),
                        engine=EngineConfig(max_iterations=1, review_loop=False),
                        execution=ExecutionConfig(sandbox="venv", timeout_s=60), knowledge=KnowledgeConfig(enabled=False),
                        output=OutputConfig(output_dir=tmp_path / "out")))
    eng._client = type("Stub", (), {"chat": AsyncMock(side_effect=AssertionError("no model call is made")),
                                    "aclose": AsyncMock()})()

    async def stop(_root: Any) -> None:
        raise _Stop()

    eng.executor.setup = stop
    with pytest.raises(_Stop):
        await eng.run()
    log = (eng.quest_root / ".fi" / "run.log").read_text(encoding="utf-8")
    assert log.count("settings of the config are not used: pauses.papers.") == 1, log[-2000:]


@pytest.mark.asyncio
async def test_a_resume_by_a_shortened_id_with_a_changed_commission_stops(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import launch
    from core import commission

    monkeypatch.setattr("core.engine.LLMClient.chat", AsyncMock(side_effect=AssertionError("no model call is made")))
    path = _commission(tmp_path / "order")
    root = tmp_path / "outputs" / "tank-quest-q8"
    commission.stage(path, root)
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    (root / ".fi" / "state.sqlite").write_bytes(b"")
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "scope": "five outlet diameters"}), encoding="utf-8")
    yaml = tmp_path / "order" / "quest.yaml"
    yaml.write_text(f"commission: commission.json\nprovider:\n  name: ollama\noutput:\n  output_dir: "
                    f"{(tmp_path / 'outputs').as_posix()}\n", encoding="utf-8")
    rc = await launch.main_async(launch.parse_args(["--config", str(yaml), "--resume", "tank-quest", "--no-axon-sidecar"]))
    assert rc == 2 and "not the one quest tank-quest-q8 was started from" in capsys.readouterr().err


def test_a_quest_stopped_after_staging_and_before_the_trace_event_still_checks_its_files(tmp_path: Path) -> None:
    from core import commission

    path = _commission(tmp_path / "order")
    root = tmp_path / "out" / "q9"
    files = commission.stage(path, root)  # the process stops here: no commission_recorded event was written
    commission.door(path, root)  # nothing changed: goes on
    assert commission.staged_files(root) == files
    text = next(root / rel for rel in files if rel.startswith("inputs/papers/"))
    before = text.read_bytes()
    text.write_bytes(before.replace(b"0.25", b"0.35"))
    with pytest.raises(commission.CommissionRefused, match="changed or missing"):
        commission.door(path, root)


def test_a_staging_that_stops_in_the_middle_of_the_commission_copy_leaves_no_staged_marker(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import commission

    path = _commission(tmp_path / "order")
    root = tmp_path / "out" / "q10"
    real = commission.shutil.copy2

    def stops(src: Any, dst: Any, **kw: Any) -> Any:
        if Path(src) == path:
            Path(dst).write_bytes(Path(src).read_bytes()[:10])
            raise OSError("stopped")
        return real(src, dst, **kw)

    monkeypatch.setattr(commission.shutil, "copy2", stops)
    with pytest.raises(OSError):
        commission.stage(path, root)
    assert not commission.staged_path(root).exists()
    monkeypatch.setattr(commission.shutil, "copy2", real)
    commission.stage(path, root)
    commission.door(path, root)  # the original file is still the one the quest was started from


def test_a_staged_quest_with_no_trace_event_and_no_manifest_is_refused_but_one_with_the_event_goes_on(tmp_path: Path) -> None:
    from core import commission

    path = _commission(tmp_path / "order")
    root = tmp_path / "out" / "q11"
    files = commission.stage(path, root)
    manifest = root / ".fi" / "commission_files.json"
    for broken in (None, "{not json", "[1]"):
        if broken is None:
            manifest.unlink(missing_ok=True)
        else:
            manifest.write_text(broken, encoding="utf-8")
        with pytest.raises(commission.CommissionRefused, match="record of its files is missing"):
            commission.door(path, root)
    (root / ".fi" / "audit.jsonl").write_text(
        json.dumps({"kind": "commission_recorded", "sha256": files["inputs/commission.json"], "files": files}) + "\n",
        encoding="utf-8")
    commission.door(path, root)  # an older quest: its trace event checks the files, as before


# ---- a study without a commission ------------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["--config", "--fleet"])
async def test_a_topic_only_config_is_refused_before_any_folder_service_or_model_call(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str) -> None:
    import launch
    from core import axon_sidecar

    started: list[int] = []
    monkeypatch.setattr(axon_sidecar, "ensure_axon_up", lambda *a, **k: started.append(1))
    chat = AsyncMock(side_effect=AssertionError("no model call is made"))
    monkeypatch.setattr("core.engine.LLMClient.chat", chat)
    yaml = tmp_path / "quest.yaml"
    yaml.write_text(f"topic: How fast does a tank drain?\nprovider:\n  name: ollama\noutput:\n  output_dir: "
                    f"{(tmp_path / 'outputs').as_posix()}\n", encoding="utf-8")
    assert await launch.main_async(launch.parse_args([flag, str(yaml)])) == 2
    err = capsys.readouterr().err
    assert "no study was started: every study starts from a commission file" in err and "`fi new`" in err
    assert err.count("\n") == 1 and "Traceback" not in err, "one sentence"
    assert not (tmp_path / "outputs").exists() and started == [] and chat.await_count == 0


def test_the_web_start_refuses_a_topic_only_config_before_a_quest_folder_is_made(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from web.server import make_app

    out = tmp_path / "outputs"
    out.mkdir()
    r = TestClient(make_app(out)).post("/api/quests/start", json={"yaml": "topic: How fast does a tank drain?\n"})
    assert r.status_code == 400 and "every study starts from a commission file" in r.json()["detail"]
    assert list(out.iterdir()) == [], "no quest folder"


def test_an_old_quest_without_a_commission_is_not_resumed(tmp_path: Path) -> None:
    from core import commission

    root = tmp_path / "out" / "q-old"
    (root / ".fi").mkdir(parents=True)
    (root / "config.yaml").write_text("topic: How fast does a tank drain?\n", encoding="utf-8")
    with pytest.raises(commission.CommissionRefused, match="q-old was started without a commission file") as e:
        commission.door(None, root)
    assert "`fi new`" in str(e.value)


@pytest.mark.parametrize("flag", ["--resume", "--rerun", "--watch"])
def test_the_early_check_leaves_a_resumed_quest_to_the_check_that_knows_its_folder(tmp_path: Path, flag: str) -> None:
    """A quest that goes on is judged with its folder (it may have been started from a commission, or not); the check
    before any service starts judges only a new study's config, so it never says "no study was started" for one."""
    import launch

    cfg = tmp_path / "q-old" / "config.yaml"
    cfg.parent.mkdir()
    cfg.write_text("topic: How fast does a tank drain?\n", encoding="utf-8")
    args = launch.parse_args(["--config", str(cfg), flag, "q-old"])
    assert launch._commission_refusal(args) is None
    assert "no study was started" in launch._commission_refusal(launch.parse_args(["--config", str(cfg)]))


@pytest.mark.asyncio
async def test_update_refuses_an_old_quest_without_a_commission_and_approves_nothing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import launch

    root = tmp_path / "out" / "q-old"
    (root / ".fi").mkdir(parents=True)
    (root / "config.yaml").write_text("topic: How fast does a tank drain?\nprovider:\n  name: ollama\n", encoding="utf-8")
    rc = await launch._run_update(quest_root=root, vscode_bridge_port=0, interactive=False, supervisor=None)
    assert rc == 2 and "started without a commission file" in capsys.readouterr().err
    assert not (root / ".fi" / "approved_plan.json").exists()


@pytest.mark.parametrize("planted,named", [
    ({"scope": None}, "The commission has no `scope` (a sentence)."),
    ({"known_values": _known(passage="The drain constant of the reference tank is 0.25 per minute")},
     "is not in its source file"),
    ({"known_values": _known(value=0.3)}, "does not state its value 0.3"),
], ids=["missing key", "passage not in its source", "passage without its value"])
def test_fi_check_says_each_problem_in_one_sentence_and_exits_2(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], planted: dict[str, Any], named: str) -> None:
    import launch

    assert launch._check([str(_commission(tmp_path, **planted))]) == 2
    lines = capsys.readouterr().out.splitlines()
    assert any(named in line for line in lines), lines
    assert all(line.endswith(".") for line in lines)


def test_fi_check_passes_a_good_commission_and_one_its_config_names(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import launch

    path = _commission(tmp_path)
    assert launch._check([str(path)]) == 0
    assert "can be used: every key is there and each passage is in its source." in capsys.readouterr().out
    config = tmp_path / "study.yaml"
    config.write_text("commission: commission.json\nprovider:\n  name: ollama\n", encoding="utf-8")
    assert launch._check([str(config)]) == 0
    assert launch._check([]) == 2


def test_fi_new_writes_a_template_the_check_refuses_until_it_is_filled_in(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import yaml as _yaml

    import launch
    from core import commission, demo

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(demo, "set_up_providers", lambda: ["ollama"])
    assert launch._new([]) == 0
    assert "check commission.yaml" in capsys.readouterr().out
    template, config = tmp_path / "commission.yaml", tmp_path / "study.yaml"
    assert not config.read_text(encoding="utf-8").startswith("# Auto-generated by"), "never taken for an old interview's"
    usable, lines = commission.check(template)
    assert not usable and any("no `question`" in line for line in lines) and any("`failure`" in line for line in lines)
    assert launch._new([]) == 0 and (tmp_path / "commission-2.yaml").is_file() and (tmp_path / "study-2.yaml").is_file()
    data = _yaml.safe_load(template.read_text(encoding="utf-8"))
    assert set(data) == {"question", "method", "scope", "limits", "known_values", "no_known_values", "success", "failure",
                         "doubts", "sources"}
    data.update(question="How fast does a tank drain?", scope="three outlets", no_known_values=True,
                success=[{"condition": "c", "verify": "v"}], failure=[{"condition": "c", "verify": "v"}])
    template.write_text(_yaml.safe_dump(data), encoding="utf-8")
    assert commission.check(template)[0]
    cfg = Config.from_yaml(config)
    assert cfg.commission == template.resolve() and cfg.provider.name == "ollama"
    commission.door(cfg.commission, None)


@pytest.mark.asyncio
async def test_analyze_takes_a_commission_and_refuses_a_bad_one_before_a_quest_folder_is_made(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import launch

    monkeypatch.setattr("core.engine.LLMClient.chat", AsyncMock(side_effect=AssertionError("no model call is made")))
    data = tmp_path / "data"
    data.mkdir()
    (data / "runs.csv").write_text("outlet,seconds\n1,30\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        launch.parse_args(["--analyze", str(data)])  # a commission is required
    bad = _commission(tmp_path / "order", doubts=None)
    args = launch.parse_args(["--analyze", str(data), "--commission", str(bad), "--output-root", str(tmp_path / "out"),
                              "--no-axon-sidecar"])
    assert await launch.main_async(args) == 2
    assert "`doubts`" in capsys.readouterr().err and not (tmp_path / "out").exists()


# --- the review's five points: a started quest, the settings baseline, the topic, finite limits ----------------------


def test_a_quest_started_without_a_commission_cannot_take_one_before_its_plan(tmp_path: Path) -> None:
    """A quest stopped before plan.md (in its setup questions, say) began without a commission: its own checkpoint says
    it started, so a commission given on resume is refused, not taken as a new study's."""
    from core import commission

    root = tmp_path / "out" / "q-old"
    (root / ".fi").mkdir(parents=True)
    (root / ".fi" / "state.sqlite").write_bytes(b"")
    with pytest.raises(commission.CommissionRefused, match="q-old was started without a commission file"):
        commission.door(_commission(tmp_path / "order"), root)
    commission.door(_commission(tmp_path / "order"), tmp_path / "out" / "q-new")  # a folder with no record: a new quest


def test_a_commissioned_quest_records_its_settings_at_the_first_start_and_a_looser_one_asks_for_update(
        tmp_path: Path) -> None:
    from core import plan_settings
    from core.config import Config

    root = tmp_path / "q"
    (root / ".fi").mkdir(parents=True)
    first = Config(commission=_commission(tmp_path / "order"), rigor_profile="research")
    assert plan_settings.check(root, root / ".fi", first) == []
    assert (root / ".fi" / plan_settings.NAME).is_file(), "the commissioned quest's settings are its baseline"
    looser = Config(commission=first.commission)
    changed = plan_settings.check(root, root / ".fi", looser)
    assert changed and any("how strictly the quest is checked" in line for line in changed)


@pytest.mark.asyncio
async def test_a_config_topic_that_is_not_the_commissions_question_is_refused(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import launch
    from core import commission

    path = _commission(tmp_path / "order")
    question = commission.read(path)["question"]
    yaml = tmp_path / "quest.yaml"
    yaml.write_text(f"topic: Something else entirely\ncommission: {path.as_posix()}\nprovider:\n  name: ollama\n"
                    f"output:\n  output_dir: {(tmp_path / 'outputs').as_posix()}\n", encoding="utf-8")
    assert await launch.main_async(launch.parse_args(["--config", str(yaml)])) == 2
    err = capsys.readouterr().err
    assert "`topic:` is not the commission's question" in err and err.count("\n") == 1
    assert not (tmp_path / "outputs").exists()
    assert launch._check([str(yaml)]) == 2
    commission.door(path, None, topic=f"  {question}  ")  # the same words are fine
    commission.door(path, None, topic=None)


@pytest.mark.parametrize("hours", [".inf", ".nan", "1.0e+308"])
def test_hours_that_are_not_a_finite_number_fail_the_check_and_the_start_alike(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], hours: str) -> None:
    import launch
    from core import commission

    path = tmp_path / "order" / "commission.yaml"
    path.parent.mkdir()
    path.write_text(f"question: How fast does a tank drain?\nscope: one tank\nlimits: {{hours: {hours}, model_calls: 9}}\n"
                    "known_values: []\nno_known_values: true\nsuccess: [{condition: c, verify: v}]\n"
                    "failure: [{condition: c, verify: v}]\ndoubts: []\n", encoding="utf-8")
    assert launch._check([str(path)]) == 2
    assert "`limits.hours` is missing, is not a number above 0, or is too large to count" in capsys.readouterr().out
    with pytest.raises(commission.CommissionRefused, match="limits.hours"):
        commission.door(path, None)


@pytest.mark.parametrize("hours", ["1.0e+308"])
def test_hours_too_large_to_count_in_seconds_are_refused_when_the_config_is_read(tmp_path: Path, hours: str) -> None:
    """The start counts the time limit in seconds: an hour count whose seconds overflow is refused in one sentence when
    the config is read, never an OverflowError."""
    from core import commission
    from core.config import Config

    order = tmp_path / "order"
    order.mkdir()
    (order / "commission.yaml").write_text(
        f"question: How fast does a tank drain?\nscope: one tank\nlimits: {{hours: {hours}, model_calls: 9}}\n"
        "known_values: []\nno_known_values: true\nsuccess: [{condition: c, verify: v}]\n"
        "failure: [{condition: c, verify: v}]\ndoubts: []\n", encoding="utf-8")
    config = tmp_path / "study.yaml"
    config.write_text("commission: order/commission.yaml\n", encoding="utf-8")
    with pytest.raises(commission.CommissionRefused, match="too large to count"):
        Config.from_yaml(config)
    built = Config(commission=order / "commission.yaml")  # the web start builds it from the text: no crash either
    assert built.execution.timeout_s < 10 ** 12


@pytest.mark.asyncio
async def test_a_first_start_that_stops_at_the_reviewer_check_is_resumed_as_a_commissioned_quest(
        tmp_path: Path) -> None:
    """Research with every reviewer on one model stops before anything runs; the quest it leaves is still the
    commission's (staged before the run's first record), so the resume is not refused as an old one."""
    from core import commission
    from core.config import Config
    from core.engine import Engine

    path = _commission(tmp_path / "order")
    cfg = Config.model_validate({
        "commission": str(path), "rigor_profile": "research", "provider": {"name": "openai", "model": "m-main"},
        "knowledge": {"enabled": False}, "output": {"output_dir": str(tmp_path / "out")},
    })
    engine = Engine(cfg)
    await engine.run()
    assert json.loads((engine.fi_dir / "pause.json").read_text(encoding="utf-8"))["kind"] == "review_models"
    commission.door(path, engine.quest_root, topic=cfg.topic)  # accepted: no CommissionRefused



# ---- method and title: how the study gets its evidence, and what it is called ----------------------------------------


def test_fi_check_refuses_a_method_that_is_not_one_of_the_three_in_one_sentence(tmp_path: Path) -> None:
    path = _commission(tmp_path / "order", method="experiment")
    usable, lines = commission.check(path)
    assert not usable and len(lines) == 1
    assert "`method` is 'experiment'" in lines[0] and "`simulate`, `analyze_data`, `review_literature`" in lines[0]
    for good in ("simulate", "analyze_data", "review_literature"):
        assert commission.check(_commission(tmp_path / good, method=good))[0]
    assert commission.check(_commission(tmp_path / "none"))[0], "no method: every existing commission stays valid"
    assert not commission.check(_commission(tmp_path / "t", title="  "))[0], "an empty title is no title"


def test_the_template_fi_new_writes_names_method_and_title() -> None:
    assert "method: simulate" in commission.TEMPLATE and "# title:" in commission.TEMPLATE


@pytest.mark.parametrize("method,modes", [("simulate", (False, False)), ("analyze_data", (True, False)),
                                          ("review_literature", (True, True))])
def test_the_method_sets_the_two_modes_of_the_config(tmp_path: Path, method: str, modes: tuple[bool, bool]) -> None:
    cfg = Config(commission=_commission(tmp_path / "order", method=method))
    assert (cfg.engine.no_simulation, cfg.engine.survey_mode) == modes
    assert commission.modes(commission.read(cfg.commission)) == modes
    assert commission.modes(commission.read(_commission(tmp_path / "none"))) is None


def _yaml_with(tmp_path: Path, commission_changes: dict[str, Any], engine: str) -> Path:
    _commission(tmp_path / "order", **commission_changes)
    cfg = tmp_path / "order" / "study.yaml"
    cfg.write_text("commission: commission.json\nengine:\n  " + engine + "\n", encoding="utf-8")
    return cfg


@pytest.mark.parametrize("key,method", [("no_simulation", "analyze_data"), ("survey_mode", "review_literature")])
def test_the_door_refuses_a_mode_in_the_config_the_commission_does_not_give_and_accepts_it_when_it_does(
        tmp_path: Path, key: str, method: str) -> None:
    refused = Config.from_yaml(_yaml_with(tmp_path / "a", {}, f"{key}: true"))
    with pytest.raises(commission.CommissionRefused) as e:
        commission.door(refused.commission, None, topic=refused.topic, asked=refused.modes_asked())
    assert f"`engine.{key}: true`" in str(e.value) and f"`method: {method}`" in str(e.value) and "\n" not in str(e.value)
    wrong = Config.from_yaml(_yaml_with(tmp_path / "b", {"method": "simulate"}, f"{key}: true"))
    with pytest.raises(commission.CommissionRefused) as e2:
        commission.door(wrong.commission, None, topic=wrong.topic, asked=wrong.modes_asked())
    assert "`method: simulate`" in str(e2.value) and "the commission decides" in str(e2.value)
    agree = Config.from_yaml(_yaml_with(tmp_path / "c", {"method": method}, f"{key}: true"))
    commission.door(agree.commission, None, topic=agree.topic, asked=agree.modes_asked())  # goes on
    none = Config.from_yaml(_yaml_with(tmp_path / "d", {}, "max_iterations: 1"))
    commission.door(none.commission, None, topic=none.topic, asked=none.modes_asked())  # no mode asked: goes on
    # A quest that has begun carries its modes in its checkpoint: the check is for a new start only.
    root = tmp_path / "out" / "q"
    (root / ".fi").mkdir(parents=True)
    commission.stage(refused.commission, root)
    commission.door(refused.commission, root, topic=refused.topic, asked=refused.modes_asked())


def test_the_early_check_of_launch_says_the_same_before_anything_starts(tmp_path: Path) -> None:
    import launch

    bad = _yaml_with(tmp_path / "a", {}, "no_simulation: true")
    args = launch.parse_args(["--config", str(bad)])
    said = launch._commission_refusal(args)
    assert said and "`method: analyze_data`" in said
    ok = _yaml_with(tmp_path / "b", {"method": "analyze_data"}, "no_simulation: true")
    assert launch._commission_refusal(launch.parse_args(["--config", str(ok)])) is None


@pytest.mark.asyncio
async def test_the_first_node_makes_no_model_call_for_a_commissioned_study(tmp_path: Path) -> None:
    eng = _engine(tmp_path, _commission(tmp_path / "order", method="review_literature"))
    patch = await eng._node_clarify({"topic": eng.config.topic})  # the stub model raises if it is asked
    assert patch == {"clarify_done": True, "no_simulation_resolved": True, "survey_mode_resolved": True}
    eng._client.chat.assert_not_awaited()


def test_a_title_in_the_commission_is_the_studys_title(tmp_path: Path) -> None:
    cfg = Config(commission=_commission(tmp_path / "order", title="Draining a tank"))
    assert cfg.title == "Draining a tank"
    assert _quest_id_has(cfg, "draining-a-tank")


def _quest_id_has(cfg: Config, part: str) -> bool:
    from core.engine import Engine

    cfg = cfg.model_copy(update={"output": OutputConfig(output_dir=cfg.output.output_dir)})
    return part in Engine(cfg).quest_id


# ---- review round: the protocol, the person's own data, the title, an old checkpoint's venue -------------------------------


@pytest.mark.parametrize("method,topic_type,policy", [("review_literature", "survey", "mixed"),
                                                      ("analyze_data", "data_analysis", "user_data"),
                                                      ("simulate", "simulation", None)])
def test_the_protocol_takes_the_kind_of_study_from_the_commissions_method(
        tmp_path: Path, method: str, topic_type: str, policy: str | None) -> None:
    from core.protocol import derive_protocol

    eng = _engine(tmp_path, _commission(tmp_path / "order", method=method))
    out = asyncio.run(eng._node_clarify({"topic": eng.config.topic}))
    protocol = derive_protocol({"topic": eng.config.topic, **out}, eng.config)
    assert protocol.topic_type == topic_type
    if policy:
        assert protocol.source_policy == policy


def test_an_old_checkpoints_topic_shape_still_sets_the_protocol_when_no_mode_says_otherwise() -> None:
    from core.protocol import derive_protocol

    state = {"topic": "a plain question", "no_simulation_resolved": True, "survey_mode_resolved": False,
             "clarify_answers": {"topic_shape": "case_study"}}
    assert derive_protocol(state, None).topic_type == "case_study"


def test_analysing_the_persons_data_needs_the_commission_to_say_so(tmp_path: Path) -> None:
    import launch

    for changes, said in (({}, "no `method`"), ({"method": "simulate"}, "`method: simulate`")):
        order = _commission(tmp_path / ("a" + said[:4]), **changes)
        with pytest.raises(commission.CommissionRefused) as e:
            commission.door(order, None, asked={"analyze_local_first": True})
        assert "`method: analyze_data`" in str(e.value) and said in str(e.value) and "\n" not in str(e.value)
        # ``--analyze <data> --commission <file>`` is refused the same way, before a folder is made or a file copied.
        data = tmp_path / "mydata"
        data.mkdir(exist_ok=True)
        (data / "t.csv").write_text("x,y\n1,2\n", encoding="utf-8")
        code = asyncio.run(launch._run_analyze(data_path=data, commission=order, output_root=tmp_path / "o",
                                               provider_name="openai", vscode_bridge_port=0, supervisor=None))  # type: ignore[arg-type]
        assert code == 2 and not (tmp_path / "o").exists()
    ok = _commission(tmp_path / "ok", method="analyze_data")
    commission.door(ok, None, asked={"analyze_local_first": True})
    # A config that sets ``engine.analyze_local_first: true`` is refused at the door the same way.
    cfg = tmp_path / "cfgs"
    _commission(cfg)
    (cfg / "study.yaml").write_text("commission: commission.json\nengine:\n  analyze_local_first: true\n", encoding="utf-8")
    loaded = Config.from_yaml(cfg / "study.yaml")
    with pytest.raises(commission.CommissionRefused):
        commission.door(loaded.commission, None, topic=loaded.topic, asked=loaded.modes_asked())


@pytest.mark.asyncio
async def test_a_commission_title_is_the_title_the_writer_is_told_to_use(tmp_path: Path) -> None:
    eng = _engine(tmp_path, _commission(tmp_path / "order", title="Draining a tank"))
    out = await eng._node_clarify({"topic": eng.config.topic})
    assert out["title"] == "Draining a tank" and out["title_confirmed"] is True
    plain = _engine(tmp_path / "p", _commission(tmp_path / "porder"))
    out = await plain._node_clarify({"topic": plain.config.topic})
    assert "title_confirmed" not in out, "no title given: the writer proposes one"


def test_the_writer_authors_the_title_of_a_stored_study_whose_run_name_counted_as_the_title() -> None:
    from core import quest_title

    for state, own in (({"title": "tank-drain_v2", "title_confirmed": True}, False), ({"title": "Tank Drainage"}, False),
                       ({"title": "Tank Drainage", "title_confirmed": True}, True), ({}, False)):
        assert quest_title.for_the_writer(state).startswith("The user chose this title") is own, state


@pytest.mark.asyncio
@pytest.mark.parametrize("given, chosen", [
    ("q1-tank-drain", False), ("tank_drain_v2", False), ("run3-tank", False),
    ("Tank Drainage", True), ("drainage", True), ("how a tank drains", True), ("RK4-based drainage", True)])
async def test_a_title_written_like_a_file_name_names_the_run_and_the_writer_authors_the_papers_title(
        tmp_path: Path, given: str, chosen: bool) -> None:
    eng = _engine(tmp_path, _commission(tmp_path / "order", title=given))
    out = await eng._node_clarify({"topic": eng.config.topic})
    assert (out.get("title"), out.get("title_confirmed")) == ((given, True) if chosen else (None, None))


OTHER = {"title": "A made-up outlet survey", "file": "survey.md", "authors": ["A. Reader"], "year": 2019}


def _with_other_source(folder: Path, **changes: Any) -> Path:
    path = _commission(folder, sources=[{**OTHER, **changes}])
    (folder / "survey.md").write_text("Outlets of many sizes were surveyed in twelve tanks. " * 10, encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_a_source_with_no_known_value_is_read_and_can_be_cited(tmp_path: Path) -> None:
    order = _with_other_source(tmp_path / "order")
    assert commission.problems(order) == []
    eng = _engine(tmp_path, order)
    copies = commission.stage(order, eng.quest_root)
    assert "inputs/papers/survey.md" in copies and "inputs/papers/tank_note.md" in copies
    out = await eng._node_literature({"topic": eng.config.topic})
    by_title = {e["metadata"]["title"]: e for e in out["literature"]}
    assert set(by_title) == {"A made-up tank note", "A made-up outlet survey"}
    assert by_title["A made-up outlet survey"]["metadata"]["authors"] == ["A. Reader"]
    assert "surveyed in twelve tanks" in by_title["A made-up outlet survey"]["content"]
    block = eng._commission_block(out)
    assert "A made-up outlet survey" in block and "Other sources" in block
    assert "Other sources" not in commission.prompt_block(commission.read(_commission(tmp_path / "plain")), {})


def test_a_file_given_twice_is_one_source(tmp_path: Path) -> None:
    order = _commission(tmp_path, sources=[{"title": "The same note again", "file": "tank_note.md"},
                                           {"title": "And again", "file": "./tank_note.md"}])
    data = commission.read(order)
    assert commission.problems(order) == [] and list(commission.staged_names(data)) == ["tank_note.md"]
    entry = {"metadata": {"source": "user_supplied", "path": "inputs/papers/tank_note.md"}}
    assert commission.given_sources([entry], data)[0]["metadata"]["title"] == "A made-up tank note"


def test_a_file_two_known_values_name_is_cited_as_the_last_of_them_says(tmp_path: Path) -> None:
    # as before `sources` was a key: a commission already written keeps what its paper cites
    path = _commission(tmp_path)
    data = commission.read(path)
    second = {**data["known_values"][0], "name": "again"}
    second["source"] = {**second["source"], "title": "The note's second title"}
    data["known_values"].append(second)
    entry = {"metadata": {"source": "user_supplied", "path": "inputs/papers/tank_note.md"}}
    assert commission.given_sources([entry], data)[0]["metadata"]["title"] == "The note's second title"


RECORD = {"title": "A rule of thumb for outlets", "authors": ["B. Moore", "C. Reed"], "year": 1987, "doi": "10.1000/rule"}


@pytest.mark.asyncio
async def test_a_work_given_without_a_text_joins_the_literature_by_its_record(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import named_works, retractions

    async def answer(doi: str, *, transport: Any = None) -> tuple[dict[str, Any], str]:
        if doi != "10.1000/rule":
            return {}, "not asked here"
        return {"title": "A rule of thumb for outlets", "author": [{"given": "Bo", "family": "Moore"}],
                "issued": {"date-parts": [[1987]]}, "container-title": "Tank Letters"}, ""

    monkeypatch.setattr(retractions, "reference_of", answer)
    order = _commission(tmp_path / "order", sources=[RECORD])
    assert commission.problems(order) == [] and list(commission.staged_names(commission.read(order))) == ["tank_note.md"]
    eng = _engine(tmp_path, order)
    commission.stage(order, eng.quest_root)
    out = await eng._node_literature({"topic": eng.config.topic})
    assert [e["metadata"]["title"] for e in out["literature"]] == ["A made-up tank note", RECORD["title"]]
    work = out["literature"][1]["metadata"]
    assert work["source"] == named_works.RECORD and work["authors"] == ["Bo Moore"] and work["venue"] == "Tank Letters"
    again = await eng._node_literature({**out, "topic": eng.config.topic})
    assert len(again["literature"]) == 2, "a second pass does not add it again"


@pytest.mark.parametrize("sources, said", [
    ("survey.md", "`sources` is not a list"), (["survey.md"], "source 1 is not a set of named keys"),
    ([{"file": "survey.md"}], "source 1 has no `title`"), ([{"title": "T"}], "source 1 has no `file`"),
    ([{**OTHER, "year": "soon"}], "`year` of source 1"), ([{**OTHER, "authors": "A"}], "`authors` of source 1"),
    ([{**OTHER, "file": "nowhere.md"}], "'nowhere.md'"), ([{k: v for k, v in RECORD.items() if k != "year"}], "also needs `year`"),
    ([{k: v for k, v in RECORD.items() if k not in ("authors", "year")}], "also needs `authors`, `year`"),
    ([RECORD | {"doi": "a shelf mark"}], "is not a DOI or an arXiv id")])
def test_a_source_that_cannot_be_used_is_refused_by_name(tmp_path: Path, sources: Any, said: str) -> None:
    path = _with_other_source(tmp_path)
    data = commission.read(path)
    path.write_text(json.dumps({**data, "sources": sources}), encoding="utf-8")
    found = commission.problems(path)
    assert len(found) == 1 and said in found[0], found


def test_an_old_checkpoints_paper_venue_still_picks_the_write_persona_and_the_final_render(tmp_path: Path) -> None:
    import launch

    eng = _engine(tmp_path, _commission(tmp_path / "order"))
    assert eng._write_venue({}) == eng.config.output.paper_format
    assert eng._write_venue({"clarify_answers": {"paper_venue": "Report"}}) == "report"

    class Art:
        raw_state = {"clarify_answers": {"paper_venue": "report"}}

    cfg = Config(commission=_commission(tmp_path / "o2"))
    launch._apply_paper_venue_override(cfg, Art())  # type: ignore[arg-type]
    assert cfg.output.paper_format == "report"
    Art.raw_state = {}
    cfg2 = Config(commission=_commission(tmp_path / "o3"))
    launch._apply_paper_venue_override(cfg2, Art())  # type: ignore[arg-type]
    assert cfg2.output.paper_format == type(cfg2.output).model_fields["paper_format"].default


# ---- second review: a commission's modes always apply; one rule for an old checkpoint's venue -----------------------------


@pytest.mark.asyncio
async def test_a_data_commission_with_analyze_local_first_goes_to_the_persons_data_not_to_implement(tmp_path: Path) -> None:
    order = tmp_path / "o"
    _commission(order, method="analyze_data")
    (order / "study.yaml").write_text("commission: commission.json\nengine:\n  analyze_local_first: true\n", encoding="utf-8")
    cfg = Config.from_yaml(order / "study.yaml")
    assert cfg.engine.no_simulation is True and cfg.engine.survey_mode is False
    commission.door(cfg.commission, None, topic=cfg.topic, asked=cfg.modes_asked())  # a valid pair
    eng = _engine(tmp_path / "q", cfg.commission, analyze_local_first=True)
    out = await eng._node_clarify({"topic": eng.config.topic})
    assert out["no_simulation_resolved"] is True
    assert eng._route_after_design({"topic": eng.config.topic, **out, "design": {}}) == "wait_for_data"


def test_analyze_gives_the_commissions_title_or_none_never_the_questions_slug(tmp_path: Path) -> None:
    from core.analyze_cli import build_analyze_config

    plain = build_analyze_config(commission=_commission(tmp_path / "a", method="analyze_data"), output_dir=tmp_path / "out")
    assert not (plain.title or "").strip(), "no title given: the writer proposes one"
    titled = build_analyze_config(commission=_commission(tmp_path / "b", method="analyze_data", title="Draining a tank"),
                                  output_dir=tmp_path / "out")
    assert titled.title == "Draining a tank"


def test_the_persona_the_page_check_and_the_final_render_use_one_rule_for_an_old_venue(tmp_path: Path) -> None:
    import launch
    from core.config import paper_format_with_old_venue

    eng = _engine(tmp_path, _commission(tmp_path / "order"))
    old = {"clarify_answers": {"paper_venue": " Report "}}  # an earlier FI's answer, as it was typed

    class Art:
        raw_state = old

    default = Config(commission=_commission(tmp_path / "o2"))  # the paper format is the default
    assert eng._write_venue(old) == "report"
    launch._apply_paper_venue_override(default, Art())  # type: ignore[arg-type]
    assert default.output.paper_format == "report"
    assert paper_format_with_old_venue("article", old["clarify_answers"]) == "report"  # what the page check uses
    # A format written in the config wins, in all three places.
    explicit = Config(commission=_commission(tmp_path / "o3"), output=OutputConfig(paper_format="neurips"))
    eng2 = _engine(tmp_path / "e2", _commission(tmp_path / "order2"))
    eng2.config.output.paper_format = "neurips"
    assert eng2._write_venue(old) == "neurips"
    launch._apply_paper_venue_override(explicit, Art())  # type: ignore[arg-type]
    assert explicit.output.paper_format == "neurips"
    assert paper_format_with_old_venue("neurips", old["clarify_answers"]) == "neurips"
    assert paper_format_with_old_venue("article", {"paper_venue": "not-a-format"}) == "article"


def test_a_re_size_keeps_the_values_its_sub_studies_hold_and_may_shorten_only_what_a_run_goes_through() -> None:
    from core.engine_base import _fit_made_smaller, _resize_problems

    ten = list(range(1, 11))
    before = {"grid": {"a": ten, "b": ten}, "runs_per_setting": 5, "in_each_run": {"load": ten}, "sub_studies": [
        {"name": "a", "vary": ["a"], "hold": {"b": 4}}, {"name": "b", "vary": ["b"], "hold": {"a": 4}}]}
    lost = {**before, "grid": {"a": [1, 2, 6, 9, 10], "b": [1, 4, 6, 9, 10]}}
    assert _resize_problems(before, lost) == ["`protocol.grid` `a` leaves out 4, which the sub-study `b` holds it at: it stays"]
    assert _resize_problems(before, {**before, "grid": {"a": [1, 4, 6, 9, 10], "b": [1, 4, 6, 9, 10]}}) == []
    first = {"grid": {"a": ten, "b": [5, 1, 2, 3, 4, 9]}, "sub_studies": [{"name": "a", "vary": ["a"]}, {"name": "b", "vary": ["b"]}]}
    assert any("no longer starts with 5" in p for p in _resize_problems(first, {**first, "grid": {"a": ten, "b": [1, 5, 2, 4, 9]}}))
    shorter = {**before, "in_each_run": {"load": [1, 3, 5, 8, 10]}}
    assert _fit_made_smaller(before, shorter) and not _fit_made_smaller(shorter, before) and not _fit_made_smaller(before, before)
