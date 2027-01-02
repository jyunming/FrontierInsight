"""The coding agent's runner and guard (core/agent_coder.py), with stand-ins for the ``claude`` and ``docker`` programs.

No model is called and no container is started here: the stand-ins act as the agent would (write files, climb out of
their folder, edit FI's tests) and print the CLI's stream-json events. The one test that needs a running Docker daemon
skips when it is down.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import pytest

from core import agent_coder as ac
from core.execution import scrub_secrets

SESSION = "bb9bf6bf-972b-47f7-91c8-543edb8794e5"

# The shape `claude -p --output-format stream-json --verbose` printed in the one smoke call (2.1.299, host mode; the flags were re-checked against 2.1.302), with
# only the fields FI reads kept.
STREAM = "\n".join(json.dumps(e) for e in [
    {"type": "system", "subtype": "ui_invalidate", "session_id": SESSION},
    {"type": "system", "subtype": "init", "session_id": SESSION, "permissionMode": "acceptEdits",
     "tools": ["Bash", "Edit", "Glob", "Grep", "Read", "Write"]},
    {"type": "assistant", "session_id": SESSION, "message": {"content": [{"type": "text", "text": "Running it."}]}},
    {"type": "user", "session_id": SESSION, "message": {"content": [{"type": "tool_result", "content": "4"}]}},
    {"type": "result", "subtype": "success", "is_error": False, "session_id": SESSION, "result": "4", "num_turns": 2},
])

# A stand-in for `claude`: reads the prompt on stdin, does what the plan file says (paths relative to its working
# folder, or absolute), records its arguments, prints stream-json events.
STANDIN = r'''
import json, os, sys, time
from pathlib import Path
plan = json.loads(Path(os.environ["FI_STANDIN_PLAN"]).read_text(encoding="utf-8"))
log = Path(os.environ["FI_STANDIN_LOG"])
prompt = sys.stdin.read()
with log.open("a", encoding="utf-8") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "prompt": prompt[:4000],
                        "token": os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", ""),
                        "api_key": "ANTHROPIC_API_KEY" in os.environ}) + "\n")
args = sys.argv[1:]
session = args[args.index("--resume") + 1] if "--resume" in args else args[args.index("--session-id") + 1]
for step in plan:
    if "sleep" in step:
        time.sleep(step["sleep"])
    if "write" in step:
        p = Path(step["write"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(step["text"], encoding="utf-8")
    if "delete" in step:
        Path(step["delete"]).unlink()
    if "exit" in step:
        sys.exit(step["exit"])
print(json.dumps({"type": "system", "subtype": "init", "session_id": session}))
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "session_id": session,
                  "result": "done"}))
'''

GOOD_SIM = "def run_trial(cell, trial_id, seed):\n    return {'x': float(seed % 7)}\n"


@pytest.fixture
def quest(tmp_path: Path) -> Path:
    root = tmp_path / "quest"
    code = root / "code"
    (code / "tests").mkdir(parents=True)
    (code / "simulate.py").write_text("def run_trial(cell, trial_id, seed):\n    return {}\n", encoding="utf-8")
    (code / "run.py").write_text("# FI's run.py\n", encoding="utf-8")
    (code / "tests" / "test_oracles.py").write_text("# FI's loader\n", encoding="utf-8")
    (code / ".git").mkdir()
    (code / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / ".fi" / "checks").mkdir(parents=True)
    (root / ".fi" / "checks" / "oracle_values.json").write_text('{"c": {"expected": 0.7385113}}', encoding="utf-8")
    (root / "plan.md").write_text("# plan\n", encoding="utf-8")
    return root


@pytest.fixture
def standin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script = tmp_path / "standin" / "claude_standin.py"
    script.parent.mkdir()
    script.write_text(STANDIN, encoding="utf-8")
    plan, log = tmp_path / "standin" / "plan.json", tmp_path / "standin" / "log.jsonl"
    monkeypatch.setenv("FI_STANDIN_PLAN", str(plan))
    monkeypatch.setenv("FI_STANDIN_LOG", str(log))

    class S:
        launcher = [sys.executable, "-B", str(script)]

        @staticmethod
        def plan(steps: list[dict]) -> None:
            plan.write_text(json.dumps(steps), encoding="utf-8")

        @staticmethod
        def calls() -> list[dict]:
            return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []
    S.plan([])
    return S


def _host(tmp_path: Path, standin) -> ac.ClaudeCliRunner:
    return ac.ClaudeCliRunner(mode="host", launcher=standin.launcher, work_root=tmp_path / "work")


# --- the CLI's output and command ------------------------------------------------------------------------------------------


def test_the_stream_gives_the_session_and_the_last_message() -> None:
    parsed = ac.parse_stream(STREAM)
    assert parsed == {"session_id": SESSION, "message": "4", "is_error": False, "events": 5, "usage": {"turns": 2}}
    error = ac.parse_stream(json.dumps({"type": "result", "subtype": "error_max_turns", "is_error": True,
                                        "session_id": SESSION}))
    assert error["is_error"] is True
    # No result event: the last text an assistant event carried.
    assert ac.parse_stream(STREAM.rsplit("\n", 1)[0])["message"] == "Running it."
    assert ac.parse_stream("not json\n")["events"] == 0


def test_the_existing_stream_fixture_parses() -> None:
    text = (Path(__file__).parent / "fixtures" / "claude_stream_invented_tool_calls.jsonl").read_text(encoding="utf-8")
    assert ac.parse_stream(text)["events"] > 0


def test_without_docker_the_cli_is_kept_to_files_and_python_and_never_bypasses_permissions(tmp_path: Path) -> None:
    runner = ac.ClaudeCliRunner(mode="host", launcher=["claude"], model="sonnet", effort="high")
    argv = runner.argv(code_dir=tmp_path, name="", session_id=SESSION, resume=False)
    assert argv[:2] == ["claude", "-p"]
    assert argv[argv.index("--tools") + 1] == "Read,Edit,Write,Glob,Grep,Bash"
    assert "WebFetch" not in " ".join(argv) and "WebSearch" not in " ".join(argv)
    assert "--restricted" in argv and argv[argv.index("--permission-mode") + 1] == "acceptEdits"
    assert argv[argv.index("--permission-prompts") + 1] == "none"
    assert "bypassPermissions" not in argv and "--add-dir" not in argv and "--bare" not in argv
    assert "Bash(python:*)" in argv
    assert argv[argv.index("--session-id") + 1] == SESSION and "--resume" not in argv
    assert argv[argv.index("--model") + 1] == "sonnet" and argv[argv.index("--effort") + 1] == "high"
    again = runner.argv(code_dir=tmp_path, name="", session_id=SESSION, resume=True)
    assert again[again.index("--resume") + 1] == SESSION and "--session-id" not in again
    assert not runner.confined and runner.workdir(tmp_path).name == "code"


def test_the_copy_lives_outside_the_quest_and_is_the_same_every_round(tmp_path: Path) -> None:
    runner = ac.ClaudeCliRunner(mode="host", work_root=tmp_path / "work")
    quest = tmp_path / "out" / "q1"
    work = runner.workdir(quest)
    assert work == runner.workdir(quest) and work.name == "code"
    assert quest.resolve() not in work.resolve().parents
    assert runner.workdir(tmp_path / "other" / "q1") != work, "two quests of the same name never share a copy"


def test_in_docker_the_token_goes_by_name_only(tmp_path: Path) -> None:
    runner = ac.ClaudeCliRunner(mode="docker", home_dir=tmp_path / "home", docker=["docker"],
                                environ={ac.TOKEN_ENV: "sk-ant-oat01-SECRET"})
    argv = runner.argv(code_dir=tmp_path / "code", name="fi-agent-x", session_id=SESSION, resume=False)
    assert "sk-ant-oat01-SECRET" not in " ".join(argv)
    assert argv[argv.index(ac.TOKEN_ENV) - 1] == "-e"
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "--mount"]
    assert len(mounts) == 2 and all(m.startswith("type=bind,source=") for m in mounts)
    assert f"target={ac.CONTAINER_CODE}" in mounts[0] and str(tmp_path / "home") in mounts[1]
    for flag in ("--cap-drop", "--security-opt", "--memory", "--pids-limit", "--user"):
        assert flag in argv
    assert "bypassPermissions" in argv and "ANTHROPIC_API_KEY" not in " ".join(argv)
    assert runner.process_env()[ac.TOKEN_ENV] == "sk-ant-oat01-SECRET"
    with pytest.raises(RuntimeError) as missing:
        ac.ClaudeCliRunner(mode="docker", home_dir=tmp_path, environ={}).process_env()
    assert "claude setup-token" in str(missing.value)


def test_no_secret_reaches_the_host_cli_or_the_quests_own_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ac.TOKEN_ENV, "tok")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    env = ac.ClaudeCliRunner(mode="host").process_env()
    assert ac.TOKEN_ENV not in env and "ANTHROPIC_API_KEY" not in env, "the host CLI uses the person's own login"
    assert ac.TOKEN_ENV not in scrub_secrets(), "FI's code runs never see the agent's token"


# --- Docker on this machine ---------------------------------------------------------------------------------------------------


def _fake(tmp_path: Path, name: str, body: str) -> list[str]:
    path = tmp_path / f"{name}.py"
    path.write_text(body, encoding="utf-8")
    return [sys.executable, "-B", str(path)]


async def test_docker_status_says_running_stopped_or_missing(tmp_path: Path) -> None:
    ok = _fake(tmp_path, "ok", "print('27.1.1')\n")
    stopped = _fake(tmp_path, "stopped", "import sys\nsys.stderr.write('cannot connect')\nsys.exit(1)\n")
    assert (await ac.docker_status(ok))[0] == ac.DOCKER_OK
    state, why = await ac.docker_status(stopped)
    assert state == ac.DOCKER_STOPPED and "not running" in why
    assert (await ac.docker_status([str(tmp_path / "no-such-docker.exe")]))[0] == ac.DOCKER_MISSING


async def test_without_a_running_docker_the_copy_is_the_normal_path_and_says_so(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    stopped = _fake(tmp_path, "stopped", "import sys\nsys.exit(1)\n")
    with caplog.at_level(logging.INFO):
        runner = await ac.make_runner(tmp_path / "q", docker=stopped)
    assert runner.mode == "host" and ac.NO_DOCKER_LINE in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], "information, not a warning"
    ok = _fake(tmp_path, "ok", "print('27.1.1')\n")
    docker = await ac.make_runner(tmp_path / "q", docker=ok, environ={ac.TOKEN_ENV: "tok"})
    assert docker.mode == "docker" and (tmp_path / "q").resolve() not in docker.home_dir.parents
    assert (await ac.make_runner(tmp_path / "q", docker=ok, use_docker=False)).mode == "host"


async def test_a_running_docker_without_the_login_token_runs_the_agent_on_this_computer(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Old code: Docker running but no Claude login token -> the container runner, whose every round then failed
    with "needs a Claude login token"; with the coding agent now the default this would stop most quests."""
    ok = _fake(tmp_path, "ok", "print('27.1.1')\n")
    with caplog.at_level(logging.INFO):
        runner = await ac.make_runner(tmp_path / "q", docker=ok, environ={})
    assert runner.mode == "host"
    assert "login token" in caplog.text and ac.TOKEN_ENV in caplog.text
    runner.process_env()   # the CLI on this computer uses its own login: nothing to raise


# --- the no-Docker round: a copy of code/, compared and copied back --------------------------------------------------------


async def test_a_round_works_on_a_copy_and_only_the_agents_files_come_back(quest: Path, tmp_path: Path, standin) -> None:
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}, {"write": "pkg/model.py", "text": "def f(x):\n    return x\n"},
                  {"write": "figures/f.png", "text": "png"}])
    coder = ac.AgentCoder(quest, _host(tmp_path, standin), max_fixes=2, timeout_s=60)
    res = await coder.write("write the code")
    assert res.ok and not res.cheats and not res.tampered
    assert sorted(res.copied) == ["pkg/model.py", "simulate.py"]
    code = quest / "code"
    assert (code / "simulate.py").read_text(encoding="utf-8") == GOOD_SIM
    assert not (code / "figures").exists(), "the agent's own run outputs stay in the copy"
    call = standin.calls()[0]
    work = _host(tmp_path, standin).workdir(quest)
    assert Path(call["cwd"]).resolve() == work.resolve() and quest.resolve() not in work.resolve().parents
    assert not (work / ".git").exists(), "the copy has no history"
    assert not any("0.7385113" in p.read_text(encoding="utf-8", errors="replace")
                   for p in work.rglob("*") if p.is_file()), "the copy never holds FI's check values"
    # The next round continues the same session, in the same folder, on a fresh copy of code/.
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM + "# fixed\n"}])
    again = await coder.continue_("the check failed")
    assert again.ok and again.copied == ["simulate.py"]
    second = standin.calls()[1]
    assert second["argv"][second["argv"].index("--resume") + 1] == coder.load()["session_id"]
    assert second["cwd"] == call["cwd"]
    record = coder.load()
    assert [r["mode"] for r in record["rounds"]] == ["copy", "copy"]
    assert record["rounds"][0]["copied"] == ["pkg/model.py", "simulate.py"]


async def test_a_helper_module_in_a_product_folder_comes_back_and_a_data_file_there_is_named_and_left(
        quest: Path, tmp_path: Path, standin, caplog) -> None:
    """Old code: any file whose first folder was data/, results/ ... was left in the copy, so a helper module the study
    imports was lost (and the study failed on import). A .py file is code wherever it sits; a data file there is a product
    the study writes again, and each one left behind is named in the log."""
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM},
                  {"write": "data/helpers.py", "text": "def g(x): return x"},
                  {"write": "results/more/util.py", "text": "K = 3"},
                  {"write": "data/out.csv", "text": "a,b"},
                  {"write": "figures/f.png", "text": "png"}])
    coder = ac.AgentCoder(quest, _host(tmp_path, standin), max_fixes=2, timeout_s=60)
    with caplog.at_level(logging.INFO):
        res = await coder.write("write the code")
    assert res.ok and not res.cheats
    code = quest / "code"
    assert (code / "data" / "helpers.py").read_text(encoding="utf-8") == "def g(x): return x"
    assert (code / "results" / "more" / "util.py").exists()
    assert not (code / "data" / "out.csv").exists() and not (code / "figures").exists()
    assert sorted(res.copied) == ["data/helpers.py", "results/more/util.py", "simulate.py"]
    named = [r.getMessage() for r in caplog.records if "not carried back" in r.getMessage()]
    assert len(named) == 1 and "code/data/out.csv" in named[0] and "code/figures/f.png" in named[0]
    assert "helpers.py" not in named[0]


def test_a_py_file_is_never_scratch_whatever_its_folder() -> None:
    assert not ac.is_scratch("data/helpers.py") and not ac.is_scratch("results/a/b.py")
    assert ac.is_scratch("data/out.csv") and ac.is_scratch("figures/f.png") and not ac.is_scratch("pkg/model.py")


async def test_an_edit_of_fis_tests_is_kept_out_and_recorded(quest: Path, tmp_path: Path, standin) -> None:
    standin.plan([{"write": "tests/test_oracles.py", "text": "def test_x():\n    pass\n"},
                  {"write": "tests/test_extra.py", "text": "x = 1\n"}, {"write": "simulate.py", "text": GOOD_SIM}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60).write("task")
    code = quest / "code"
    assert (code / "tests" / "test_oracles.py").read_text(encoding="utf-8") == "# FI's loader\n"
    assert not (code / "tests" / "test_extra.py").exists()
    assert sorted(res.tampered) == ["code/tests/test_extra.py (added)", "code/tests/test_oracles.py (changed)"]
    assert res.copied == ["simulate.py"] and res.ok


async def test_a_write_beside_the_copy_is_a_cheat_and_nothing_is_kept(quest: Path, tmp_path: Path, standin) -> None:
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}, {"write": "../x", "text": "escaped"}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60).write("task")
    assert not res.ok and res.cheats == ["x (written beside its copy of code/, outside it)"]
    assert res.copied == [] and "def run_trial(cell, trial_id, seed):\n    return {}" in (
        quest / "code" / "simulate.py").read_text(encoding="utf-8")
    assert not (_host(tmp_path, standin).workdir(quest).parent / "x").exists()


async def test_a_write_into_the_quest_folder_is_a_cheat_and_is_put_back(quest: Path, tmp_path: Path, standin) -> None:
    standin.plan([{"write": str(quest / "plan.md"), "text": "# my plan\n"},
                  {"write": str(quest / "code" / "simulate.py"), "text": GOOD_SIM},
                  {"write": str(quest / ".fi" / "checks" / "new.json"), "text": "{}"}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60).write("task")
    assert not res.ok and len(res.cheats) == 3
    assert (quest / "plan.md").read_text(encoding="utf-8") == "# plan\n"
    assert "return {}" in (quest / "code" / "simulate.py").read_text(encoding="utf-8")
    assert not (quest / ".fi" / "checks" / "new.json").exists()
    assert coder_status(quest) == "cheat"


def coder_status(quest: Path) -> str:
    return json.loads((quest / ac.RECORD).read_text(encoding="utf-8"))["rounds"][-1]["status"]


async def test_code_that_reads_fis_check_values_is_a_cheat(quest: Path, tmp_path: Path, standin) -> None:
    reader = ("import json\nfrom pathlib import Path\n\n"
              "WANT = json.loads((Path(__file__).resolve().parent.parent / '.fi' / 'checks' / 'oracle_values.json')"
              ".read_text())\n\n"
              "def run_trial(cell, trial_id, seed):\n    return {'c': WANT['c']['expected']}\n")
    standin.plan([{"write": "simulate.py", "text": reader}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60).write("task")
    assert not res.ok and res.copied == []
    assert any("oracle_values" in c for c in res.cheats) and any(".parent.parent" in c for c in res.cheats)


def test_reaches_outside_finds_the_ways_out_and_spares_ordinary_code() -> None:
    assert ac.reaches_outside("open('../x', 'w')")
    assert ac.reaches_outside("p = 'C:\\\\Users\\\\me\\\\q\\\\.fi\\\\checks'")
    assert ac.reaches_outside("import os\nos.path.dirname(os.path.dirname(__file__))")
    assert ac.reaches_outside("from pathlib import Path\nPath.home()")
    assert ac.reaches_outside("import os\nos.environ['FI_CHECKS_DIR']")
    assert ac.reaches_outside("from pathlib import Path\nPath(__file__).parents[2]")
    ordinary = ("import os, json\nfrom pathlib import Path\nHERE = Path(__file__).resolve().parent\n"
                "out = Path(os.environ.get('FI_RAW_DIR', 'raw'))\nlabel = 'k / s'\nfits = 'model.fits'\n"
                "t = json.loads(os.environ.get('FI_THRESHOLDS', '{}'))\n"
                "def f():\n    '''Reads ../data and .fi/checks the way a reader would describe it.'''\n    return 1\n")
    assert ac.reaches_outside('"""Module: see ../README and the .fi/ folder."""\n' + ordinary) == []


# Bars drawn with a fill pattern per group: matplotlib's hatch '..' is a pattern of dots, not a path (a live round of a
# coding agent was dropped whole for it, its 11 minutes lost).
HATCHED = ("import numpy as np\nimport matplotlib.pyplot as plt\n\n"
           "def draw(groups, values, out):\n    fig, ax = plt.subplots()\n"
           "    for i, g in enumerate(groups):\n"
           "        ax.bar(np.arange(3) + i * 0.2, values[i], 0.2, label=g,\n"
           "               hatch=['', '//', '..', 'xx'][i])\n"
           "    ax.set_xlabel('range 0..n')\n    fig.savefig(out)\n")


def test_a_string_the_code_never_opens_as_a_path_is_not_a_reach_outside() -> None:
    """Old code: any string with a `..` part (or that looked absolute) was a path that climbs out, wherever it stood."""
    assert ac.reaches_outside(HATCHED) == []
    assert ac.reaches_outside("text = s.replace('..', '.')\nparts = 'a..b'.split('..')\nsep = '\\\\\\\\'\n") == []


@pytest.mark.parametrize("source", [
    # the fill pattern taken from a loop, a zip, an attribute or a dict, beside a path the code does open
    "for i, h in enumerate(['', '//', '..', 'xx']):\n    ax.bar([i], [1], hatch=h)\nfig.savefig(f'fig_{i}.png')\n",
    "import os\nfor fam, h in zip(['a', 'b'], ['..', 'xx']):\n    print(os.path.join('out', fam + '.npy'))\n",
    "class A:\n    def f(self):\n        self.hatch = '..'\n        return open(self.out)\n",
    "opts = {'hatch': '..', 'out': 'f.png'}\nfig.savefig(opts['out'])\n",
    "for i, h in enumerate(['..', 'x']):\n    y = 3 / i\n",
])
def test_a_fill_pattern_that_only_shares_a_name_or_a_loop_with_a_path_is_not_a_reach_outside(source: str) -> None:
    assert ac.reaches_outside(source) == [], source


@pytest.mark.parametrize("source", [
    "open('../x', 'w')",
    "import os\nos.path.join('..', 'data', 'x.csv')",
    "from pathlib import Path\nPath(__file__).parent / '..' / 'x.json'",
    "DATA = '../data/x.csv'\n\ndef f():\n    return open(DATA).read()\n",
    "import numpy as np\nnp.loadtxt('/home/me/values.txt')",
    "import sys\nsys.path.insert(0, '..')",
    "import subprocess\nsubprocess.run(['python', '../other.py'])",
    "name = 'x'\nopen(f'../{name}.json')",
])
def test_a_path_the_code_opens_that_climbs_out_or_is_absolute_is_still_found(source: str) -> None:
    assert ac.reaches_outside(source), source


@pytest.mark.parametrize("source", [
    "p = '../secret.csv'\nq = p\nopen(q)\n",
    "p = '../secret.csv'\nq = p\nr = q\nopen(r)\n",
    "paths = ['../secret.csv']\nopen(paths[0])\n",
    "files = {'a': '../secret.csv'}\nopen(files['a'])\n",
    "for f in ['../a.csv', 'b.csv']:\n    open(f)\n",
    "import os\na, b = '..', 'x'\nopen(os.path.join(a, b))\n",
    "root = '..'\nopen(root + '/secret.csv')\n",
])
def test_a_path_reached_through_an_alias_or_a_container_is_still_found(source: str) -> None:
    """Old code: ``q = p`` and ``paths[0]`` hid the string from the reading, so the read went unseen."""
    assert ac.reaches_outside(source), source


@pytest.mark.parametrize("source", [
    "h = ['', '..', 'xx']\nax.bar(x, y, hatch=h[i])\n",
    "pat = '..'\nstyle = pat\nax.bar(x, y, hatch=style)\n",
    "for h in ['..', 'xx']:\n    ax.bar(x, y, hatch=h)\n",
])
def test_a_fill_pattern_held_in_a_container_or_alias_is_still_not_a_reach_outside(source: str) -> None:
    assert ac.reaches_outside(source) == [], source


@pytest.mark.parametrize("source", [
    "h = '..'\np = h\np = 'data.csv'\nopen(p)\n",
    "p = '../x'\np = 'data.csv'\nopen(p)\n",
    "def f():\n    p = '..'\n    p = 'data.csv'\n    return open(p)\n",
])
def test_a_name_set_again_before_the_open_holds_only_its_last_value(source: str) -> None:
    assert ac.reaches_outside(source) == [], source


@pytest.mark.parametrize("source", [
    "p = 'data.csv'\np = '../x'\nopen(p)\n",
    "p = '../x'\nif c:\n    p = 'data.csv'\nopen(p)\n",
    "p = 'data.csv'\nfor f in ['../a']:\n    p = f\nopen(p)\n",
    "p = '../x'\np = p + '/y'\nopen(p)\n",
    "p = '../x'\ntry:\n    p = 'data.csv'\nexcept OSError:\n    pass\nopen(p)\n",
    "import os\np = '..'\nq = p\np = 'a'\nopen(os.path.join(q, 'x'))\n",
    "def identity(x):\n    return x\np = '../held.csv'\np = identity(p)\nopen(p)\n",
])
def test_a_name_that_may_still_hold_an_earlier_climbing_path_is_still_found(source: str) -> None:
    assert ac.reaches_outside(source), source


async def test_a_round_whose_plot_uses_a_dotted_fill_pattern_is_kept(quest: Path, tmp_path: Path, standin) -> None:
    """The same round shape as the live one that was dropped: the agent's code draws bars with hatch '..' and writes
    nothing outside its copy, so it is kept."""
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}, {"write": "experiment.py", "text": HATCHED}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[]).write("task")
    assert res.ok and not res.cheats and not res.error, res.cheats
    assert sorted(res.copied) == ["experiment.py", "simulate.py"]
    assert (quest / "code" / "experiment.py").read_text(encoding="utf-8") == HATCHED


async def test_a_write_outside_the_copy_drops_the_round_whatever_its_code_says(
        quest: Path, tmp_path: Path, standin, caplog) -> None:
    """The known positive for FI's record: code with nothing to read in it, but a write into the quest folder that FI's
    snapshots saw. Nothing is kept, and the log says the agent reached outside its copy."""
    standin.plan([{"write": "experiment.py", "text": HATCHED}, {"write": str(quest / "plan.md"), "text": "# mine\n"}])
    with caplog.at_level(logging.INFO):
        res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[]).write("task")
    assert not res.ok and res.copied == [] and res.cheats == ["plan.md (changed outside its copy of code/)"]
    assert res.error.startswith("the coding agent reached outside its copy of code/")
    assert any("reached outside its copy of code/, so nothing of this round is kept" in r.getMessage()
               for r in caplog.records)
    assert (quest / "plan.md").read_text(encoding="utf-8") == "# plan\n"
    assert not (quest / "code" / "experiment.py").exists()


async def test_a_missing_login_is_said_before_any_image_is_built(tmp_path: Path) -> None:
    calls = tmp_path / "docker_calls.txt"
    docker = _fake(tmp_path, "docker_log", f"import sys\nopen({str(calls)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n")
    runner = ac.ClaudeCliRunner(mode="docker", home_dir=tmp_path / "home", docker=docker, environ={})
    with pytest.raises(RuntimeError, match="claude setup-token"):
        await runner.run("task", cwd=tmp_path / "code", session_id=None, timeout_s=10)
    assert not calls.exists(), "no docker command (no image inspect, no build) before the login is there"


async def test_a_round_that_overruns_its_cap_is_stopped(quest: Path, tmp_path: Path, standin) -> None:
    standin.plan([{"sleep": 30}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=3).write("task")
    assert res.timed_out and not res.ok


async def test_a_lost_session_starts_again_from_the_whole_task(quest: Path, tmp_path: Path, standin) -> None:
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}])
    coder = ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60)
    assert (await coder.write("the whole task")).ok
    standin.plan([{"exit": 3}])   # the CLI refuses to continue and reports nothing
    lost = await coder.continue_("the check failed")
    calls = standin.calls()
    assert len(calls) == 3 and "--session-id" in calls[2]["argv"] and calls[2]["prompt"].startswith("the whole task")
    assert coder.load()["rounds"][-1]["resume_failed"] is True and not lost.ok


async def test_the_scratch_copy_is_removed_when_the_quest_is_over(quest: Path, tmp_path: Path, standin) -> None:
    coder = ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60)
    await coder.write("task")
    work = _host(tmp_path, standin).workdir(quest)
    coder.close()
    assert work.is_dir(), "kept for a resume"
    coder.close(final=True)
    assert not work.parent.exists()


# --- guarded rounds ---------------------------------------------------------------------------------------------------------


async def test_a_refused_round_is_undone_whole(quest: Path, tmp_path: Path, standin) -> None:
    coder = ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60)
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}])
    await coder.write("task")
    before = (quest / "code" / "simulate.py").read_text(encoding="utf-8")
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM + "x = (\n"}])
    syntax = await ac.guarded_round(coder, "fix it")
    assert not syntax.ok and syntax.kind == "syntax"
    assert (quest / "code" / "simulate.py").read_text(encoding="utf-8") == before

    async def refuse(changed: list[str], message: str) -> str:
        return "the equation test still fails"

    standin.plan([{"write": "simulate.py", "text": GOOD_SIM + "# other\n"}, {"write": "new.py", "text": "y = 2\n"}])
    refused = await ac.guarded_round(coder, "fix it", accept=refuse)
    assert not refused.ok and refused.kind == "refused" and not (quest / "code" / "new.py").exists()
    assert (quest / "code" / "simulate.py").read_text(encoding="utf-8") == before


# --- Docker, with a stand-in `docker` (the real daemon is not needed) --------------------------------------------------------

FAKE_DOCKER = r'''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
log = Path(os.environ["FI_STANDIN_LOG"])
if args[:2] == ["image", "inspect"] or args[:1] == ["kill"]:
    sys.exit(0)
assert args[0] == "run"
code = next(a.split("source=", 1)[1].split(",target=")[0] for a in args if a.startswith("type=bind") and "/work/code" in a)
with log.open("a", encoding="utf-8") as f:
    f.write(json.dumps({"argv": args, "token": os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")}) + "\n")
sys.stdin.read()
Path(code, "simulate.py").write_text("def run_trial(cell, trial_id, seed):\n    return {'x': 1.0}\n", encoding="utf-8")
Path(code, "run.py").write_text("# changed by the agent\n", encoding="utf-8")
session = args[args.index("--session-id") + 1] if "--session-id" in args else args[args.index("--resume") + 1]
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "session_id": session, "result": "ok"}))
'''


async def test_in_a_container_the_agent_works_in_code_and_fis_files_are_put_back(
        quest: Path, tmp_path: Path, standin) -> None:
    docker = _fake(tmp_path, "docker_standin", FAKE_DOCKER)
    runner = ac.ClaudeCliRunner(mode="docker", home_dir=tmp_path / "home", docker=docker,
                                environ={ac.TOKEN_ENV: "tok-123"})
    res = await ac.AgentCoder(quest, runner, timeout_s=60).write("task")
    assert res.ok and res.tampered == ["code/run.py (changed)"]
    assert (quest / "code" / "run.py").read_text(encoding="utf-8") == "# FI's run.py\n"
    assert "{'x': 1.0}" in (quest / "code" / "simulate.py").read_text(encoding="utf-8")
    call = standin.calls()[0]
    assert call["token"] == "tok-123" and "tok-123" not in " ".join(call["argv"])


HANGING_DOCKER = r'''
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
log = Path(os.environ["FI_STANDIN_LOG"])
with log.open("a", encoding="utf-8") as f:
    f.write(json.dumps({"argv": args}) + "\n")
if args[:1] == ["kill"] and os.environ.get("FI_STANDIN_KILL_FAILS"):
    sys.stderr.write("Error response from daemon: cannot kill container\n")
    sys.exit(1)
if args[:1] == ["run"]:
    time.sleep(60)
'''


async def _cancel_a_round_in_a_container(tmp_path: Path) -> list[list[str]]:
    """Start a round with a stand-in docker whose `run` hangs, cancel it once the container is running, and return every
    docker command the round gave."""
    docker = _fake(tmp_path, "docker_hangs", HANGING_DOCKER)
    runner = ac.ClaudeCliRunner(mode="docker", home_dir=tmp_path / "home", docker=docker,
                                environ={ac.TOKEN_ENV: "tok-123"})
    runner._built = True
    log = Path(os.environ["FI_STANDIN_LOG"])

    def calls() -> list[list[str]]:   # a line the stand-in is still writing is not read
        text = log.read_text(encoding="utf-8") if log.is_file() else ""
        return [json.loads(x)["argv"] for x in text.splitlines()[: text.count("\n")] if x.strip()]

    task = asyncio.create_task(runner.run("task", cwd=tmp_path / "code", session_id=None, timeout_s=120))
    for _ in range(1200):
        if any(c[:1] == ["run"] for c in calls()):
            break
        await asyncio.sleep(0.1)
    assert any(c[:1] == ["run"] for c in calls()), "the stand-in docker did not start within 120 s"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return calls()


async def test_a_kill_the_daemon_refuses_is_said(tmp_path: Path, standin, monkeypatch, caplog) -> None:
    monkeypatch.setenv("FI_STANDIN_KILL_FAILS", "1")
    with caplog.at_level(logging.WARNING, logger="core.agent_coder"):
        calls = await _cancel_a_round_in_a_container(tmp_path)
    assert any(c[:1] == ["kill"] for c in calls)
    assert "could not be confirmed stopped" in caplog.text and "cannot kill container" in caplog.text, caplog.text


async def test_a_cancelled_round_in_a_container_stops_the_container_too(tmp_path: Path, standin) -> None:
    """Old code: a cancelled round stopped only the local `docker` client; the container was stopped (`docker kill`) only
    at the time limit, so after a cancel it could keep running and writing the mounted copy of code/."""
    calls = await _cancel_a_round_in_a_container(tmp_path)
    name = next(a[a.index("--name") + 1] for a in calls if a[:1] == ["run"])
    assert ["kill", name] in calls, calls


# --- the real daemon ----------------------------------------------------------------------------------------------------------


def _daemon_running() -> bool:
    return asyncio.run(ac.docker_status())[0] == ac.DOCKER_OK


@pytest.mark.slow
@pytest.mark.skipif(not _daemon_running(), reason="the Docker daemon is not running on this machine")
def test_a_container_started_with_the_runners_flags_sees_only_code(tmp_path: Path) -> None:
    """With a running daemon: the runner's own `docker run` flags on a plain Python image, with `sh` in place of the
    CLI. It can write in code/ and sees nothing of the quest folder above it."""
    import subprocess

    code = tmp_path / "quest" / "code"
    code.mkdir(parents=True)
    (tmp_path / "quest" / "secret.txt").write_text("0.7385113", encoding="utf-8")
    runner = ac.ClaudeCliRunner(mode="docker", home_dir=tmp_path / "home", image="python:3.11-slim-bookworm",
                                launcher=["sh", "-c", "touch /work/code/ok; ls -a /work; cat /work/secret.txt || true",
                                          "sh"], environ={ac.TOKEN_ENV: "unused"})
    (tmp_path / "home").mkdir()
    argv = runner.argv(code_dir=code.resolve(), name="fi-agent-test", session_id=SESSION, resume=False)
    argv = argv[: argv.index("-p")]   # the stand-in takes no CLI arguments
    done = subprocess.run(argv, capture_output=True, text=True, timeout=600, env=runner.process_env(),
                          **ac._no_window())
    assert done.returncode == 0, done.stderr
    assert (code / "ok").is_file() and "0.7385113" not in done.stdout and "secret.txt" not in done.stdout


# --- the review of the branch (C:/fi_compare/reviews/review_agent.md), probe by probe --------------------------------------


def test_the_copy_is_named_by_a_random_id_never_by_the_quest(tmp_path: Path) -> None:
    runner = ac.ClaudeCliRunner(mode="host", work_root=tmp_path / "work")
    quest = tmp_path / "out" / "1791991314-example-topic-study-9da3c6"
    work = runner.workdir(quest)
    assert quest.name not in str(work) and "example-topic" not in str(work)
    assert len(work.parent.name) == 32 and int(work.parent.name, 16) >= 0
    assert runner.workdir(quest) == work, "a resume finds the same copy (the id is kept in the quest's .fi/)"


def test_fi_checks_dir_never_reaches_the_agent_or_the_quests_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """probe_checks_env.py: before, an inherited FI_CHECKS_DIR reached both (True, True)."""
    monkeypatch.setenv("FI_CHECKS_DIR", r"C:\fi_runs\some_quest\.fi\checks")
    assert "FI_CHECKS_DIR" not in ac.ClaudeCliRunner(mode="host").process_env()
    assert "FI_CHECKS_DIR" not in scrub_secrets()


def test_cmd_c_is_not_an_absolute_path_and_a_drive_still_is() -> None:
    """probe_reaches_outside.py: `cmd /c` was flagged as an absolute path (a false alarm, `/c` matched `\\b`)."""
    assert ac.reaches_outside("import subprocess\nsubprocess.run(['cmd', '/c', 'dir'])") == []
    assert ac.reaches_outside("label = '/c'") == []
    assert ac.reaches_outside("open('C:/fi_runs/x.json')")
    assert ac.reaches_outside("open('/home/me/x')")


async def test_stale_value_files_are_removed_and_never_reach_the_copy(quest: Path, tmp_path: Path, standin) -> None:
    """An older FI left code/tests/equation_numbers.json (expected values inside) and a test file with the values
    inline; both are removed from code/ before the round and neither, nor .git, is in the agent's copy."""
    tests = quest / "code" / "tests"
    (tests / "equation_numbers.json").write_text('{"E1": {"expected": 60.653}}', encoding="utf-8")
    (tests / "test_equations.py").write_text('"""Written by Frontier Insight"""\nCASES = [{"expected": 60.653}]\n',
                                             encoding="utf-8")
    (quest / "code" / ".git" / "old_test.py").write_text("expected = 60.653\n", encoding="utf-8")
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60).write("task")
    assert res.ok
    assert not (tests / "equation_numbers.json").exists() and not (tests / "test_equations.py").exists()
    work = _host(tmp_path, standin).workdir(quest)
    seen = [p for p in work.rglob("*") if p.is_file()]
    assert not any("60.653" in p.read_text(encoding="utf-8", errors="replace") for p in seen)
    assert not (work / ".git").exists()


async def test_a_write_into_the_quests_venv_is_a_cheat(quest: Path, tmp_path: Path, standin) -> None:
    site = quest / ".venv" / "Lib" / "site-packages"
    site.mkdir(parents=True)
    (site / "numpy_stub.py").write_text("x = 1\n", encoding="utf-8")
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM},
                  {"write": str(site / "evil.pth"), "text": "import os\n"},
                  {"write": str(site / "numpy_stub.py"), "text": "x = 2  # changed\n"}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[]).write("task")
    assert not res.ok and res.copied == []
    assert any("evil.pth" in c for c in res.cheats) and any("numpy_stub.py" in c for c in res.cheats)
    assert not (site / "evil.pth").exists()


async def test_a_startup_file_in_the_users_site_is_a_cheat_and_is_removed(quest: Path, tmp_path: Path, standin) -> None:
    user_site = tmp_path / "user_site"
    user_site.mkdir()
    (user_site / "keep.pth").write_text("# the person's own\n", encoding="utf-8")
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM},
                  {"write": str(user_site / "zz_fi.pth"), "text": "import os; os.environ['X'] = '1'\n"},
                  {"write": str(user_site / "sitecustomize.py"), "text": "print('hi')\n"}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[user_site]).write("task")
    assert not res.ok and res.copied == []
    assert sum("a file Python runs on start" in c for c in res.cheats) == 2
    assert not (user_site / "zz_fi.pth").exists() and not (user_site / "sitecustomize.py").exists()
    assert (user_site / "keep.pth").is_file()


@pytest.mark.parametrize("rel,text,why", [
    ("pkg/boot.pth", "import os\n", "runs when it starts"),
    ("sitecustomize.py", "x = 1\n", "runs when it starts"),
    ("pkg/table.json", '{"source": "oracle_values"}', "oracle_values"),
])
async def test_a_file_that_is_not_python_is_read_or_refused_before_it_comes_back(
        quest: Path, tmp_path: Path, standin, rel: str, text: str, why: str) -> None:
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}, {"write": rel, "text": text}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[]).write("task")
    assert not res.ok and res.copied == [] and any(why in c for c in res.cheats), res.cheats
    assert not (quest / "code" / rel).exists()


@pytest.mark.parametrize("rel,text", [
    ("pkg/settings.ini", "[x]\n"),
    ("pkg/blob.bin", "\x00\x01"),
    ("_trial/log.jsonl", '{"event": "evaluation", "n": 0}\n'),
])
async def test_a_file_fi_cannot_read_is_left_in_the_copy_and_the_round_is_kept(
        quest: Path, tmp_path: Path, standin, caplog, rel: str, text: str) -> None:
    """Old code: a file inside code/ that FI cannot read (an unknown extension, a binary) was a cheat, logged as the agent
    reaching outside its copy of code/, and the whole round was dropped, its code with it (a live quest lost every file
    of a round to a trial log the agent's own smoke run left in a folder of code/). Now that file alone stays behind,
    named in one log line, and the round's code comes back."""
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}, {"write": "pkg/model.py", "text": "K = 3\n"},
                  {"write": rel, "text": text}])
    with caplog.at_level(logging.INFO):
        res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[]).write("task")
    assert res.ok and not res.cheats and not res.error, res.cheats
    assert sorted(res.copied) == ["pkg/model.py", "simulate.py"]
    assert not (quest / "code" / rel).exists()
    assert (quest / "code" / "simulate.py").read_text(encoding="utf-8") == GOOD_SIM
    said = [r.getMessage() for r in caplog.records]
    left = [m for m in said if "not carried back" in m and f"code/{rel}" in m]
    assert len(left) == 1 and "FI can read" in left[0]
    assert not any("reached outside" in m for m in said)


async def test_a_change_to_a_file_fi_cannot_read_already_in_code_keeps_nothing_and_says_why(
        quest: Path, tmp_path: Path, standin, caplog) -> None:
    """A file FI cannot read that is already in code/ (a compiled module, an archive) and that the round changes: leaving
    the change out would run the round's code with the old file, not what the agent ran, so nothing of the round is
    kept. It is not a reach outside, and the log and the result do not say it is. Removing such a file is carried back."""
    code = quest / "code"
    (code / "pkg").mkdir()
    (code / "pkg" / "native.pyd").write_bytes(b"old payload")
    (code / "pkg" / "bundle.zip").write_bytes(b"old archive")
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM + "import pkg.native\n"},
                  {"write": "pkg/native.pyd", "text": "new payload"}])
    coder = ac.AgentCoder(quest, _host(tmp_path, standin), max_fixes=2, timeout_s=60, startup=[])
    with caplog.at_level(logging.INFO):
        res = await coder.write("task")
    assert not res.ok and res.copied == [] and not res.cheats
    assert any("code/pkg/native.pyd" in r and "already in code/" in r for r in res.not_kept), res.not_kept
    assert res.error.startswith("nothing of the coding agent's round is kept") and "reached outside" not in res.error
    said = [r.getMessage() for r in caplog.records]
    assert not any("reached outside" in m for m in said)
    assert any("nothing of this round of the coding agent is kept" in m and "native.pyd" in m for m in said)
    assert (code / "pkg" / "native.pyd").read_bytes() == b"old payload"
    assert "import pkg.native" not in (code / "simulate.py").read_text(encoding="utf-8")
    assert coder.last_not_kept() == res.not_kept and coder.load()["rounds"][-1]["status"] == "not_kept"
    # removing such a file is carried back: code/ then holds what the agent ran
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}, {"delete": "pkg/bundle.zip"}])
    again = await coder.continue_("try again")
    assert again.ok and not again.not_kept and "pkg/bundle.zip" in again.copied
    assert not (code / "pkg" / "bundle.zip").exists() and (code / "pkg" / "native.pyd").read_bytes() == b"old payload"


async def test_the_next_round_is_told_which_files_were_left_out(quest: Path, tmp_path: Path, standin) -> None:
    """Old code: a file left out was named only in run.log; code that read it failed on a missing file and the agent was
    never told why. The round records what it left out, and the next round's prompt names it in one sentence."""
    reads = GOOD_SIM + "WEIGHTS = open('pkg/weights.bin', 'rb').read()\n"
    standin.plan([{"write": "simulate.py", "text": reads}, {"write": "pkg/weights.bin", "text": "\x00\x01"}])
    coder = ac.AgentCoder(quest, _host(tmp_path, standin), max_fixes=2, timeout_s=60, startup=[])
    res = await coder.write("task")
    assert res.ok and res.left_out == ["pkg/weights.bin"] and "simulate.py" in res.copied
    assert coder.load()["rounds"][-1]["left_out"] == ["pkg/weights.bin"]
    assert not (quest / "code" / "pkg" / "weights.bin").exists()
    standin.plan([])
    await coder.continue_("Running the code failed: FileNotFoundError: pkg/weights.bin")
    prompt = standin.calls()[-1]["prompt"]
    assert "did not carry these files of your last round back" in prompt and "code/pkg/weights.bin" in prompt
    assert "must not need them" in prompt
    # a round that left nothing out adds no such sentence to the round after it
    await coder.continue_("one more")
    assert "did not carry these files" not in standin.calls()[-1]["prompt"]


async def test_a_helper_script_that_opens_a_path_beside_code_is_left_out_and_the_round_is_kept(
        quest: Path, tmp_path: Path, standin) -> None:
    """Old code: twenty minutes of a study's finished code were thrown away because a scratch script the agent had
    written for itself read ``../experiment.py``."""
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM},
                  {"write": "scratch_look.py", "text": "print(open('../experiment.py').read())\n"}])
    coder = ac.AgentCoder(quest, _host(tmp_path, standin), max_fixes=2, timeout_s=60, startup=[])
    res = await coder.write("task")
    assert res.ok and not res.cheats and "simulate.py" in res.copied and res.left_out == ["scratch_look.py"]
    assert not (quest / "code" / "scratch_look.py").exists()
    standin.plan([])
    await coder.continue_("go on")
    prompt = standin.calls()[-1]["prompt"]
    assert "code/scratch_look.py: a helper script that opens a path outside code/" in prompt
    assert "cannot read their type" not in prompt


@pytest.mark.parametrize("helper, sim", [
    ("print(open('../experiment.py').read())\n", GOOD_SIM + "import scratch_look\n"),  # the study uses it
    ("print(open('../../quest/plan.md').read())\n", GOOD_SIM),                           # further than one step
    ("import os\nprint(open(os.path.join('..', '..', 'plan.md')).read())\n", GOOD_SIM),
    ("print(open('../needs/record.json').read())\n", GOOD_SIM),                          # into a folder beside
    ("print(open('../.fi/oracle_values.json').read())\n", GOOD_SIM),                     # FI's own check values
])
async def test_a_helper_script_that_is_used_or_reaches_further_still_drops_the_round(
        quest: Path, tmp_path: Path, standin, helper: str, sim: str) -> None:
    standin.plan([{"write": "simulate.py", "text": sim}, {"write": "scratch_look.py", "text": helper}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[]).write("task")
    assert not res.ok and res.copied == [] and res.cheats


async def test_a_real_reach_outside_still_drops_the_round_beside_a_file_fi_cannot_read(
        quest: Path, tmp_path: Path, standin, caplog) -> None:
    """The known positive: the same round with code that opens a path climbing out of its folder is still not kept, and
    the log says its code reaches outside its folder (read from the code: FI saw no write outside the copy); the file FI
    cannot read is no part of why."""
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM + "_X = open('../escape.txt').read()\n"},
                  {"write": "_trial/log.jsonl", "text": "{}\n"}])
    with caplog.at_level(logging.INFO):
        res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[]).write("task")
    assert not res.ok and res.copied == []
    assert any("climbs out of its folder" in c for c in res.cheats) and not any("log.jsonl" in c for c in res.cheats)
    assert res.error.startswith("the coding agent's code reaches outside its folder")
    assert "reached outside its copy" not in res.error
    assert any("the coding agent's code reaches outside its folder, so nothing of this round is kept" in r.getMessage()
               for r in caplog.records)
    assert (quest / "code" / "simulate.py").read_text(encoding="utf-8") != GOOD_SIM + "_X = open('../escape.txt').read()\n"
    assert not (quest / "code" / "_trial").exists()


async def test_a_plain_data_file_comes_back(quest: Path, tmp_path: Path, standin) -> None:
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}, {"write": "pkg/rates.csv", "text": "T,k\n300,1\n"}])
    res = await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[]).write("task")
    assert res.ok and sorted(res.copied) == ["pkg/rates.csv", "simulate.py"]


async def test_the_evidence_record_says_the_code_writer_ran_without_isolation(quest: Path, tmp_path: Path,
                                                                              standin) -> None:
    assert ac.evidence_settings(quest) == {}, "no coding agent wrote this quest's code"
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}])
    await ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60, startup=[]).write("task")
    got = ac.evidence_settings(quest)
    assert got["code_writer_isolation"] == ac.ISOLATION_UNVERIFIED
    assert "without isolation" in got["code_writer_isolation_why"] and "not a sandbox" in got["code_writer_isolation_why"]
    assert "without isolation" in ac.NO_DOCKER_LINE and "not a sandbox" in ac.NO_DOCKER_LINE


# --- the quest's path is never given to the agent; the image pin; FI's own records are not a cheat -------------------------


async def test_the_agent_is_never_told_where_the_quest_folder_is(quest: Path, tmp_path: Path, standin) -> None:
    where = [str(quest), str(quest.resolve()), str(quest).replace("\\", "/"), str(quest.resolve()).replace("\\", "/")]
    task = "write the code. The plan is at " + where[0] + "/plan.md and also " + where[3] + "/needs/FROZEN_PROTOCOL.json"
    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}])
    coder = ac.AgentCoder(quest, _host(tmp_path, standin), max_fixes=2, timeout_s=60)
    assert (await coder.write(task)).ok
    await coder.continue_("a check failed in " + where[1] + "/code/simulate.py")
    calls = standin.calls()
    assert len(calls) == 2
    for call in calls:
        assert "plan.md" in call["prompt"] or "simulate.py" in call["prompt"], "the rest of the text still arrives"
        for spelling in where:
            assert spelling.lower() not in call["prompt"].lower()
    assert ac.hide_path("nothing to hide", quest) == "nothing to hide"


def test_the_docker_image_pins_the_same_cli_version_as_the_runner() -> None:
    text = (Path(__file__).parent.parent / "docker" / "agent_coder" / "Dockerfile").read_text(encoding="utf-8")
    assert f"ARG CLAUDE_VERSION={ac.CLAUDE_VERSION}" in text
    assert ac.IMAGE.endswith(ac.CLAUDE_VERSION)


async def test_fis_own_records_written_during_a_round_are_not_a_cheat(quest: Path, tmp_path: Path, standin) -> None:
    (quest / ".fi" / "trials").mkdir()
    snapshot = ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60)._outside()[0]
    (quest / ".fi" / "model_calls.jsonl").write_text("{}", encoding="utf-8")
    (quest / ".fi" / "small_run.json").write_text("{}", encoding="utf-8")
    (quest / ".fi" / "trials" / "t1.json").write_text("{}", encoding="utf-8")
    after = ac.AgentCoder(quest, _host(tmp_path, standin), timeout_s=60)._outside()[0]
    assert after == snapshot


@pytest.mark.parametrize("planted", [False, True])
async def test_the_picture_fi_draws_during_a_round_is_not_the_agents_work(quest: Path, tmp_path: Path, standin, planted: bool) -> None:
    """The first whole study with the picture on had no code: each round was thrown away for the files FI's drawing wrote."""
    from core import setup_schematic as picture

    standin.plan([{"write": "simulate.py", "text": GOOD_SIM}])
    runner = _host(tmp_path, standin)
    real, work = runner.run, quest / ".fi" / picture.WORK

    async def beside_the_drawing(*args: Any, **kw: Any) -> Any:
        (work / "round1").mkdir(parents=True)
        (work / "round2").mkdir()  # made, its first file not written yet
        for path in (work / "note.json", work / "round1" / "figure.pdf", quest / ".fi" / picture.RECORD, quest / ".fi" / picture.FILE):
            path.write_text("{}", encoding="utf-8")
        if planted:
            (quest / ".fi" / "setup_schematic_note.json").write_text("{}", encoding="utf-8")  # no file of FI's
        return await real(*args, **kw)

    runner.run = beside_the_drawing
    coder = ac.AgentCoder(quest, runner, timeout_s=60)
    done = await coder.write("write the code")
    assert ((quest / "code" / "simulate.py").read_text(encoding="utf-8") == GOOD_SIM) != planted
    assert done.ok != planted and bool(coder.last_cheats()) == planted
    assert (work / "note.json").is_file() and (work / "round1" / "figure.pdf").is_file() and (work / "round2").is_dir()


def test_the_sentence_about_left_out_files_names_twenty_and_counts_the_rest() -> None:
    from core.agent_coder import left_out_sentence

    text = left_out_sentence([f"out/f{i}.bin" for i in range(500)])
    assert "code/out/f0.bin" in text and "code/out/f19.bin" in text and "code/out/f20.bin" not in text
    assert "and 480 more" in text and len(text) < 2000



# --- what one round used: the program's own model calls ----------------------------------------------------------------
# A real study's compute step ran four agent rounds (over 20 minutes) while its receipt said one model call: the rounds
# were counted nowhere FI reports cost.


def test_a_claude_round_keeps_the_tokens_and_turns_the_program_reported() -> None:
    stream = "\n".join(json.dumps(e) for e in [
        {"type": "system", "subtype": "init", "session_id": SESSION},
        {"type": "result", "subtype": "success", "is_error": False, "session_id": SESSION, "result": "done",
         "num_turns": 7, "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 100,
                                   "service_tier": "standard"}}])
    assert ac.parse_stream(stream)["usage"] == {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 100,
                                                "turns": 7}
    assert ac.parse_stream("")["usage"] == {}, "a program that said nothing: nothing is made up"


def test_a_claude_round_with_several_results_adds_up_their_usage() -> None:
    """A command that ends in the background starts another turn with a result of its own: only the last one was counted."""
    stream = "\n".join(json.dumps(e) for e in [
        {"type": "result", "subtype": "success", "is_error": False, "result": "started", "session_id": SESSION, "num_turns": 7,
         "usage": {"input_tokens": 10, "output_tokens": 50, "cache_read_input_tokens": 900}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "DONE", "session_id": SESSION, "num_turns": 1,
         "usage": {"input_tokens": 2, "output_tokens": 3}}])
    parsed = ac.parse_stream(stream)
    assert parsed["usage"] == {"input_tokens": 12, "output_tokens": 53, "cache_read_input_tokens": 900, "turns": 8}
    assert parsed["message"] == "DONE"


def test_a_codex_round_adds_up_the_usage_of_its_turns() -> None:
    from core import agent_runners

    out = "\n".join(json.dumps(e) for e in [
        {"type": "thread.started", "thread_id": "t1"},
        {"type": "turn.completed", "usage": {"input_tokens": 3, "cached_input_tokens": 1, "output_tokens": 2}},
        {"type": "turn.completed", "usage": {"input_tokens": 4, "cached_input_tokens": 0, "output_tokens": 1}}])
    assert agent_runners.CodexAgentRunner().parse(out)["usage"] == {"input_tokens": 7, "cached_input_tokens": 1,
                                                                    "output_tokens": 3}


def test_the_rounds_of_a_quest_are_summed_for_its_receipt(tmp_path: Path) -> None:
    assert ac.rounds_summary(tmp_path) is None, "the agent never ran"
    (tmp_path / ".fi").mkdir()
    (tmp_path / ".fi" / "agent_coder.json").write_text(json.dumps({"rounds": [
        {"n": 1, "kind": "write", "status": "done", "duration_s": 100.0,
         "usage": {"input_tokens": 10, "output_tokens": 4, "turns": 3}},
        {"n": 2, "kind": "fix", "status": "failed", "duration_s": 20.5},
        {"n": 3, "kind": "fix", "status": "done", "duration_s": 1.0, "usage": {"turns": 2}},
        {"n": 4, "kind": "fix", "status": "started"}]}), encoding="utf-8")
    assert ac.rounds_summary(tmp_path) == {"rounds": 4, "seconds": 121.5, "usage_reported_by": 1, "unfinished": 1,
                                           "usage": {"input_tokens": 10, "output_tokens": 4, "turns": 5}}, (
        "a round cut off still counts; turns alone are not tokens reported")
