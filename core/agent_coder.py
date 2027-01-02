"""A coding agent (Claude CLI) writes and fixes the quest's code in ``code/`` (agent mode, :mod:`core.agent_build`).

The agent works on a copy of the quest's ``code/`` folder the way a person would: it writes files, runs Python, reads the errors and
tries again. Its own report counts for nothing: FI runs its own checks on the files the agent leaves, and when one fails
the failure text goes back to the same agent session (:meth:`AgentCoder.continue_`). This module holds the parts that do
not depend on how the engine uses them:

* :class:`ClaudeCliRunner`, the agent: ``claude -p``. The normal path (``mode="host"``) runs the CLI directly on this
  computer, as the person, with their own login. **It is not isolated**: there is no sandbox, and Python run by the
  agent can read and write anything the person can. It works in a scratch COPY of ``code/`` outside the quest, in a
  folder named by a random id (:func:`scratch_id`), with only file tools and Python allowed. Docker is an optional
  extra used only when its daemon is running (``mode="docker"``): a throwaway container that has only that copy (and
  a per-quest folder for the agent's session files) mounted. :func:`make_runner` chooses, :func:`docker_status` says
  whether Docker is running.
* :class:`AgentCoder`: the rounds (a write, then a bounded number of fixes), recorded in ``.fi/agent_coder.json`` before
  each starts. The copy is made fresh from ``code/`` before each round (no ``.git`` history, no ``.venv``, no value file
  an older FI left there); after it FI compares the copy with ``code/``, keeps its own files as they were (a change to
  one is recorded) and copies back only the agent's own files, by FI's list (Python, and plain text or data files).
  Without a container a TRIPWIRE watches for writes: any write into the quest folder (``.venv/`` included), beside the
  copy, or into the folders Python starts from (a ``.pth``, ``sitecustomize.py``) is a cheat that is put back; FI
  decides it from its snapshots before and after the round, never from the code's text. Reads leave nothing to see, so
  for them alone the agent's code is read for paths it opens outside its folder and for FI's check files
  (:func:`reaches_outside`, an added exception: a string that is not opened as a path is not judged). A round with a
  cheat changes nothing in ``code/``. The tripwire is not the defence: it never sees a read, and a determined program can get round
  it. The defence is that nothing the agent can see holds a value FI checks with: the values live in the quest's
  ``.fi/checks/`` (:mod:`core.equation_tests`), FI compares every number in its own process
  (:mod:`core.equation_measure`), and FI runs the agent's code from a copy outside the quest
  (:mod:`core.outside_run`). The quest's evidence record says the code writer ran without isolation
  (:func:`evidence_settings`).
* :class:`TreeSnapshot` / :func:`guarded_round`: one fix round that is undone whole when it fails a condition.

**The login.** Without Docker the CLI uses the person's normal login on this computer: nothing is copied and nothing is
printed. In a container nothing secret is copied into the image, the container's folders or a log: the container is
given one environment variable by NAME (``-e CLAUDE_CODE_OAUTH_TOKEN``, no value on the command line), whose value Docker
copies from the environment FI starts the ``docker`` command with; the token is a long-lived one made once with ``claude
setup-token`` (a Claude subscription), set in the person's environment or FI's ``.env``. No API key is passed either way
(``ANTHROPIC_API_KEY`` would take precedence over the subscription). FI's own code runs never see the token
(``core.execution.scrub_secrets`` drops every ``*_TOKEN``).

The agent itself is one swappable piece (:class:`AgentRunner`); a test's stand-in replaces the ``claude`` program
(``launcher``) or the ``docker`` program (``docker``).

Pure of process globals: every :class:`AgentCoder` belongs to one quest.
"""
from __future__ import annotations

import ast
import asyncio
import contextlib
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .execution import scrub_secrets
from .proc_tree import AsyncProcessTree

RECORD = Path(".fi") / "agent_coder.json"
#: The random id that names this quest's copy of ``code/`` outside the quest (kept so a resume finds the same copy).
SCRATCH_ID = Path(".fi") / "agent_coder_copy.json"
_TAIL = 2000


def scratch_id(quest_root: Path | str) -> str:
    """This quest's random copy id (:data:`SCRATCH_ID`), made the first time it is asked for."""
    path = Path(quest_root) / SCRATCH_ID
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("id")
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value):
            return value
    except (OSError, ValueError, AttributeError):
        pass
    value = uuid.uuid4().hex
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": value}) + "\n", encoding="utf-8")
    return value


def default_workdir(quest_root: Path | str, work_root: Path | None = None) -> Path:
    """The folder of this quest's copy of ``code/``: outside the quest (under ``work_root``, the computer's temporary
    folder by default), the same every round and after a resume, named by :func:`scratch_id`, never by the quest's name
    or path. Every runner works there: ``code/`` itself (with FI's ``.git`` history, whose messages name checks and
    measured values) is never the agent's folder."""
    root = Path(work_root) if work_root is not None else Path(tempfile.gettempdir()) / "fi_agent_work"
    return root / scratch_id(quest_root) / "code"

#: Files of ``code/`` FI writes itself (so the agent must not change them) when they are there, and folders whose whole
#: content is FI's. Relative to ``code/``.
FI_OWNED_FILES = ("run.py", "study.json", "fi_search.py", "fi_extremes.py", "README.md", "requirements.txt", "CHANGELOG.md",
                  "METHODS.md")
FI_OWNED_DIRS = ("tests", "skills")
#: Outside ``code/`` (host mode only) FI watches the rest of the quest folder: a CLI's own sandbox does not keep its
#: file-writing tool inside the working folder on Windows (checked on a coding CLI: it wrote `../escape.txt` and a file
#: in `.fi/`). The quest's ``.venv/`` is watched too (by size and time). Not watched: history and caches, and the files
#: FI itself writes while a round runs. This is a tripwire, not a sandbox: it sees writes, never reads.
_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".pytest_cache"}
_SKIP_FILES = {
    ".fi/run.log", ".fi/state.sqlite", ".fi/state.sqlite-wal", ".fi/state.sqlite-shm", ".fi/state.sqlite-journal",
    # the logs and records FI appends to while it works (model calls, cost, the audit trace, what it asked and answered)
    ".fi/model_calls.jsonl", ".fi/cost.jsonl", ".fi/audit.jsonl", ".fi/thinking.jsonl", ".fi/attempts.jsonl",
    ".fi/confirmations.jsonl", ".fi/branch_ledger.jsonl", ".fi/launch.log",
    # the records of FI's own runs and checks of the code
    ".fi/small_run.json", ".fi/run_estimate.json", ".fi/timed_settings.json", ".fi/cost_model.json", ".fi/pilot_check.json", ".fi/run_facts.json",
    ".fi/known_answers_measured.json",
    # (not .fi/equation_tests.json: FI writes it between rounds, and what it says decides which equations the study
    # goes on with, not confirmed, so a round that changes it is caught)
    ".fi/trial_checks.json", ".fi/code_review.json", ".fi/oracle_review.json",
    ".fi/function_steps.json", ".fi/second_impl.json", ".fi/oracles_added.json", ".fi/failure.json",
}
#: Folders of FI's own files, by prefix: the trial runs, FI's copies of the code, its input and output captures.
_SKIP_PREFIXES = (".fi/trials/", ".fi/io/", ".fi/improve/", ".fi/optimisation/", ".fi/previous/")


@functools.lru_cache(maxsize=1)
def _fi_live_files() -> tuple[frozenset[str], tuple[str, ...]]:
    """``(exact paths, path prefixes)`` of the files in ``.fi/`` that FI itself writes while a round runs (its sign of
    life, its logs, the model-call and cost records and their notes, the picture of the thing studied, which is drawn while
    the code is written). Taken from the constants of the modules that write them, so a renamed file is renamed here too
    and the tripwire never reads FI's own write as the agent's. Any other file in ``.fi/`` is still watched."""
    from . import attempt_records as _ar, engine as _engine, record_anchor as _anchor, run_marker as _marker, \
        setup_schematic as _picture
    fi = Path(".fi")
    exact = {Path(_marker.RECORD).as_posix(), Path(_marker.HISTORY).as_posix(),
             (fi / _engine.PROGRESS_LOG_NAME).as_posix(), (fi / "cost.summary.json").as_posix()}
    exact |= {(fi / n).as_posix() for n in (_ar.MODEL_CALLS, _ar.MODEL_CALLS_LOST, _ar.MODEL_CALLS_AFTER_SEAL,
                                            _ar.MODEL_CALLS_CLOSED, _anchor.HEADS_LOST, _picture.RECORD, _picture.FILE)}
    return frozenset(exact), ((fi / _anchor.HEADS).as_posix(), f"{(fi / _picture.WORK).as_posix()}/")


def _is_fi_live(rel: str) -> bool:
    exact, prefixes = _fi_live_files()
    return rel in exact or rel.startswith(prefixes)


_KEEP_BYTES = 2_000_000          # a file this small is kept in memory to put back; a larger one is only recorded
_KEEP_TOTAL = 64_000_000


def hide_path(text: str, folder: Path | str) -> str:
    """``text`` without the absolute path of ``folder`` (in any spelling): the agent works on a scratch copy of ``code/``
    and must not learn where the quest folder is, since that folder holds the plan and the frozen protocol."""
    folder = Path(folder)
    spellings: set[str] = set()
    for candidate in (folder, folder.absolute(), folder.resolve()):
        raw = str(candidate)
        spellings.update({raw, raw.replace("\\", "/"), raw.replace("/", "\\"), raw.replace("\\", "\\\\")})
    for spelling in sorted((x for x in spellings if len(x) > 3), key=len, reverse=True):
        text = re.sub(re.escape(spelling), "<project>", text, flags=re.IGNORECASE if os.name == "nt" else 0)
    return text


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _no_window() -> dict[str, Any]:
    # CREATE_NO_WINDOW, never DETACHED_PROCESS (a detached process opens a console window of its own).
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


@dataclass
class RunnerOutput:
    """What one run of the agent program left."""
    exit_code: int = 0
    timed_out: bool = False
    message: str = ""          # the agent's last message
    session_id: str = ""       # so the next round can continue the same conversation ("" when the program never ran)
    duration_s: float = 0.0
    stderr_tail: str = ""
    #: What the program said this round used, as it reported it (token counts by kind, ``turns``); empty when it said
    #: nothing. The round's own model calls happen inside the program, so this is FI's only count of them.
    usage: dict[str, int] = field(default_factory=dict)


def usage_of(reported: Any, turns: Any = None) -> dict[str, int]:
    """The whole-number token counts of a program's usage report (``*_tokens`` keys), with ``turns`` when given."""
    out = {str(k): int(v) for k, v in (reported.items() if isinstance(reported, dict) else [])
           if str(k).endswith("tokens") and isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0}
    if isinstance(turns, (int, float)) and not isinstance(turns, bool) and turns >= 0:
        out["turns"] = int(turns)
    return out


def round_ended(entry: Any) -> bool:
    """Whether a round of the record ended, whatever it left. A round is saved as ``started`` before the agent starts, so
    one still marked so was cut off (FI was stopped while it ran): it left no work to judge."""
    return isinstance(entry, dict) and entry.get("status") != "started"


def last_round_ended(quest_root: Path | str) -> int:
    """The number of the coding agent's last round that ended (:func:`round_ended`) in ``quest_root``; 0 when none did."""
    try:
        record = json.loads((Path(quest_root) / ".fi" / "agent_coder.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    rounds = (record.get("rounds") or []) if isinstance(record, dict) else []
    return next((int(r.get("n") or 0) for r in reversed(rounds) if round_ended(r)), 0)


def rounds_held(quest_root: Path | str) -> int:
    """How many rounds the coding agent's record in ``quest_root`` holds (0 with no readable record)."""
    try:
        record = json.loads((Path(quest_root) / ".fi" / "agent_coder.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    return len([r for r in (record.get("rounds") or []) if isinstance(r, dict)]) if isinstance(record, dict) else 0


def rounds_summary(quest_root: Path | str, *, since: int = 0) -> dict[str, Any] | None:
    """The coding agent's rounds in this quest (``.fi/agent_coder.json``): how many, their seconds, and the tokens the
    program reported, summed over the rounds that reported tokens (``usage_reported_by`` of ``rounds``; a round cut off
    is ``unfinished``). ``None`` when the agent never ran. A step's quest folder holds one step only (a resume goes on as
    the step it started as), so its rounds are that step's. Each round's usage is summed as the program reported it
    for that run: on the Claude CLI a continued session reports the continuing run alone (measured); for the other
    programs this is not measured. The receipt carries it beside the chat calls: an agent round is not one model call.
    ``since``: the rounds the record already held when the step began (a step after the compute step is given the
    compute step's record), which are not this step's."""
    try:
        record = json.loads((Path(quest_root) / ".fi" / "agent_coder.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rounds = [r for r in (record.get("rounds") or []) if isinstance(r, dict)] if isinstance(record, dict) else []
    ran = [r for r in rounds[since:] if r.get("status")]
    if not ran:
        return None
    # A round still marked "started" was cut off (FI stopped during it): it counts, with no seconds or usage known.
    unfinished = sum(1 for r in ran if r.get("status") == "started")
    reported = [r["usage"] for r in ran if isinstance(r.get("usage"), dict)
                and any(str(k).endswith("tokens") for k in r["usage"])]
    totals: dict[str, int] = {}
    for u in (r["usage"] for r in ran if isinstance(r.get("usage"), dict)):
        for k, v in u.items():
            if isinstance(v, int):
                totals[k] = totals.get(k, 0) + v
    return {"rounds": len(ran), "seconds": round(sum(float(r.get("duration_s") or 0) for r in ran), 1),
            "usage": totals, "usage_reported_by": len(reported), **({"unfinished": unfinished} if unfinished else {})}


class AgentRunner(Protocol):
    """The swappable piece: run the agent once, in ``cwd``, on ``prompt``; continue ``session_id`` when given. ``cwd`` is
    always the scratch copy of ``code/`` (the runner's own ``workdir(quest_root)`` when it has one, else
    :func:`default_workdir`), never ``code/`` itself."""

    async def run(self, prompt: str, *, cwd: Path, session_id: str | None, timeout_s: float) -> RunnerOutput: ...


@dataclass
class AgentResult:
    ok: bool                       # the agent program exited 0 in time
    round: int = 0                 # 1 for the first write, then 2, 3 ... for each continue
    exit_code: int = 0
    timed_out: bool = False
    exhausted: bool = False        # a continue was refused: the rounds allowed are used up
    message: str = ""
    duration_s: float = 0.0
    tampered: list[str] = field(default_factory=list)   # FI-owned files the agent changed and FI put back
    error: str = ""
    replayed: bool = False         # the write was already done (a resume): nothing was spawned
    cheats: list[str] = field(default_factory=list)     # writes outside its folder, reaches for FI's values (no Docker)
    copied: list[str] = field(default_factory=list)     # no Docker: the files copied back into code/
    left_out: list[str] = field(default_factory=list)   # new files FI cannot read, left in the copy (the round kept)
    not_kept: list[str] = field(default_factory=list)   # why a round was not kept that is not a reach outside


# ---- Docker on this machine -------------------------------------------------------------------------------------------

DOCKER_OK, DOCKER_MISSING, DOCKER_STOPPED = "ok", "not_installed", "not_running"


async def docker_status(docker: list[str] | None = None, *, timeout_s: float = 20.0) -> tuple[str, str]:
    """``(state, plain sentence)``: :data:`DOCKER_OK` when the ``docker`` command is there and its daemon answers,
    :data:`DOCKER_MISSING` when there is no ``docker`` command, :data:`DOCKER_STOPPED` when the daemon does not answer
    (Docker Desktop is installed but not running)."""
    binary = list(docker) if docker else ([shutil.which("docker")] if shutil.which("docker") else [])
    if not binary:
        return DOCKER_MISSING, "Docker is not installed on this computer (there is no `docker` command)."
    try:
        proc = await asyncio.create_subprocess_exec(
            *binary, "version", "--format", "{{.Server.Version}}", stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, **_no_window())
        try:
            out, _err = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            return DOCKER_STOPPED, "Docker did not answer within %g s; start Docker Desktop and try again." % timeout_s
    except OSError as e:
        return DOCKER_MISSING, f"the `docker` command could not be started ({type(e).__name__})."
    if proc.returncode == 0 and out.decode("utf-8", "replace").strip():
        return DOCKER_OK, f"Docker {out.decode('utf-8', 'replace').strip()} is running."
    return DOCKER_STOPPED, "Docker is installed but not running: start Docker Desktop and try again."


# ---- the Claude CLI -----------------------------------------------------------------------------------------------------

CLAUDE_VERSION = "2.1.302"                      # the version the image pins (the one checked on the host)
IMAGE = f"fi-agent-coder:claude-{CLAUDE_VERSION}"
CONTAINER_HOME = "/home/agent"
CONTAINER_CODE = "/work/code"
#: The one secret the container is given, by name only (see the module docstring).
TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
#: The agent's tools: read, write and edit files, search them, and run commands (in the container: Python, pip).
AGENT_TOOLS = "Read,Edit,Write,Glob,Grep,Bash"
#: What a host-mode agent may run without asking (nobody is there to answer: anything else is refused).
HOST_COMMANDS = ("Bash(python:*)", "Bash(python3:*)", "Bash(py:*)")
#: No self-update, no telemetry or error reports: the container's only traffic is the model API.
QUIET_ENV = {"DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1",
             "DISABLE_ERROR_REPORTING": "1"}
#: Runs in the container: install the quest's requirements if it has some (the network is on for the model API anyway),
#: then the CLI. The arguments are passed as "$@", never put in the script.
_ENTRY = ('if [ -f requirements.txt ]; then pip install -q --user -r requirements.txt >&2 || true; fi; '
          'exec claude "$@"')


def parse_stream(stdout: str) -> dict[str, Any]:
    """What ``claude -p --output-format stream-json --verbose`` printed: ``{"session_id", "message", "is_error",
    "events", "usage"}`` (``usage``: the token counts and turns of every ``result`` event added up). The session id is on
    the ``system``/``init`` event and on the closing ``result`` event; the last message is the ``result`` event's
    ``result`` (or, when there is none, the last text an ``assistant`` event carried)."""
    session, message, last_text, is_error, events = "", "", "", False, 0
    usage: dict[str, int] = {}
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        events += 1
        if isinstance(event.get("session_id"), str) and event["session_id"]:
            session = event["session_id"]
        kind = event.get("type")
        if kind == "result":
            # One result per turn of the conversation: a command that ends in the background starts another turn, so a round
            # can hold several, each with its own count.
            for k, v in usage_of(event.get("usage"), event.get("num_turns")).items():
                usage[k] = usage.get(k, 0) + v
            if isinstance(event.get("result"), str):
                message = event["result"]
            is_error = bool(event.get("is_error")) or str(event.get("subtype") or "").startswith("error")
        elif kind == "assistant":
            content = (event.get("message") or {}).get("content") if isinstance(event.get("message"), dict) else None
            for part in content if isinstance(content, list) else []:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    last_text = part["text"]
    return {"session_id": session, "message": message or last_text, "is_error": is_error, "events": events,
            "usage": usage}


class ClaudeCliRunner:
    """``claude -p`` as the coding agent.

    ``mode="host"`` (the normal path): the CLI on this computer with the person's own login, in the scratch copy of
    ``code/`` outside the quest (:meth:`workdir`; :class:`AgentCoder` makes and compares the copy), ``--restricted``
    (the CLI's own file tools kept to the working folder, command tools only as named, no ``--add-dir``), ``--tools``
    without any web tool, ``--permission-mode acceptEdits``, Python allowed (:data:`HOST_COMMANDS`) and every other
    request refused (``--permission-prompts none``). NOT isolated: ``python`` (``python -c`` included) can read and
    write anything the person can. FI's snapshot of the quest folder around the round and its reading of the agent's
    code (:func:`reaches_outside`) are a tripwire for writes, not a sandbox.

    ``mode="docker"`` (optional, only when the daemon runs): a throwaway container (image :data:`IMAGE`,
    ``docker/agent_coder/Dockerfile``) whose only mounts are the copy of ``code/`` (``/work/code``, read-write; no
    ``.git``) and ``home_dir`` (the CLI's own folder, which holds the session files ``--resume`` needs and nothing
    secret: the login comes in by environment variable, see the module docstring). It has no capabilities, cannot gain
    privileges, runs as a user that is not root, has memory, CPU and process limits, and is stopped (``docker kill``) at
    the wall-clock cap. Its network is on, because the CLI must reach the model's API. Inside, the CLI runs with
    ``--permission-mode bypassPermissions``, ``--safe-mode --strict-mcp-config`` (no person's settings, plugins or MCP
    servers).

    A round starts a new session with an id FI chooses (``--session-id``) and continues one with ``--resume``. The
    prompt goes on stdin, never on the command line. ``launcher`` replaces the ``claude`` program, ``docker`` the
    ``docker`` program (a test's stand-in).
    """

    #: On this computer: how the CLI decides about its file tools, and what it may do without asking (the rest is refused).
    host_mode: str = "acceptEdits"
    host_allows: tuple[str, ...] = HOST_COMMANDS

    def __init__(self, *, mode: str = "host", home_dir: Path | None = None, model: str = "", effort: str = "",
                 image: str = IMAGE, memory_gb: float = 4.0, cpus: float = 2.0, max_processes: int = 1024,
                 docker: list[str] | None = None, launcher: list[str] | None = None, token_env: str = TOKEN_ENV,
                 environ: dict[str, str] | None = None, uid_gid: str | None = None,
                 work_root: Path | None = None) -> None:
        if mode not in ("docker", "host"):
            raise ValueError(f"mode must be 'docker' or 'host', not {mode!r}")
        if mode == "docker" and home_dir is None:
            raise ValueError("a Docker runner needs a home_dir for the agent's session files")
        self.mode = mode
        self.home_dir = Path(home_dir) if home_dir is not None else None
        self.model, self.effort, self.image = model, effort, image
        self.memory_gb, self.cpus, self.max_processes = memory_gb, cpus, max_processes
        self.docker, self.launcher, self.token_env = docker, launcher, token_env
        self._environ = environ          # the environment to read the token from (default: FI's own)
        self.uid_gid = uid_gid or (f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else "1000:1000")
        self.work_root = Path(work_root) if work_root is not None else None
        self._built = False

    @property
    def confined(self) -> bool:
        """The agent can reach only what is mounted: :class:`AgentCoder` need not watch the rest of the quest folder."""
        return self.mode == "docker"

    def workdir(self, quest_root: Path) -> Path:
        """The copy's folder for this quest (:func:`default_workdir` under ``work_root``; in a container, that copy is
        what is mounted). The CLI files a session under its working folder, so ``--resume`` needs the same one."""
        return default_workdir(quest_root, self.work_root)

    # -- the command --

    def _claude(self) -> list[str]:
        if self.launcher:
            return list(self.launcher)
        if self.mode == "docker":
            return []   # the image's entry runs `claude`
        # ``create_subprocess_exec`` does not honour PATHEXT on Windows, so ``claude`` is resolved here.
        found = shutil.which("claude")
        if found is None:
            raise RuntimeError("the `claude` command was not found on PATH: install Claude Code and log in "
                               "(the coding agent uses it)")
        return [found]

    def _docker(self) -> list[str]:
        if self.docker:
            return list(self.docker)
        found = shutil.which("docker")
        if found is None:
            raise RuntimeError("the `docker` command was not found on PATH: install Docker Desktop (the coding agent "
                               "runs in a container)")
        return [found]

    def claude_args(self, *, session_id: str, resume: bool) -> list[str]:
        """The CLI's arguments (after the program name)."""
        args = ["-p", "--output-format", "stream-json", "--verbose", "--safe-mode", "--strict-mcp-config",
                "--tools", AGENT_TOOLS]
        if self.mode == "docker":
            args += ["--permission-mode", "bypassPermissions"]
        else:
            args += ["--restricted", "--permission-mode", self.host_mode, "--permission-prompts", "none",
                     "--allowedTools", *self.host_allows]
        if self.model:
            args += ["--model", self.model]
        if self.effort:
            args += ["--effort", self.effort]
        args += ["--resume", session_id] if resume else ["--session-id", session_id]
        return args

    def argv(self, *, code_dir: Path, name: str, session_id: str, resume: bool) -> list[str]:
        """The whole command: the CLI itself (host), or ``docker run ... <image> sh -c <entry> sh <args>``."""
        args = self.claude_args(session_id=session_id, resume=resume)
        if self.mode == "host":
            return [*self._claude(), *args]
        assert self.home_dir is not None
        env = ["-e", f"HOME={CONTAINER_HOME}", "-e", f"CLAUDE_CONFIG_DIR={CONTAINER_HOME}/.claude", "-e", self.token_env]
        for key, value in QUIET_ENV.items():
            env += ["-e", f"{key}={value}"]
        entry = ["--entrypoint", "sh", self.image, "-c", _ENTRY, "sh"]
        if self.launcher:   # a stand-in program in the image (tests)
            entry = ["--entrypoint", self.launcher[0], self.image, *self.launcher[1:]]
        return [
            *self._docker(), "run", "--rm", "-i", "--name", name,
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--memory", f"{self.memory_gb:g}g", "--cpus", f"{self.cpus:g}", "--pids-limit", str(self.max_processes),
            "--user", self.uid_gid, *env,
            "--mount", f"type=bind,source={code_dir},target={CONTAINER_CODE}",
            "--mount", f"type=bind,source={self.home_dir},target={CONTAINER_HOME}/.claude",
            "-w", CONTAINER_CODE, *entry, *args,
        ]

    def process_env(self) -> dict[str, str]:
        """The environment of the program FI starts (``docker`` or ``claude``): FI's own without any secret, plus the
        login token in Docker mode (Docker passes it on by name; it never appears on a command line)."""
        env = scrub_secrets()
        env.update(QUIET_ENV)
        if self.mode == "docker":
            source = self._environ if self._environ is not None else os.environ
            token = str(source.get(self.token_env) or "").strip()
            if not token:
                raise RuntimeError(
                    f"the coding agent's container needs a Claude login token: run `claude setup-token` once and set "
                    f"{self.token_env} (in your environment or FI's .env)")
            env[self.token_env] = token
        return env

    # -- the image --

    async def _docker_run(self, *args: str, timeout_s: float = 60.0) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *self._docker(), *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, env=scrub_secrets(), **_no_window())
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            return -1, "", "(timed out)"
        return int(proc.returncode or 0), out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    async def ensure_image(self) -> None:
        """Build the image once if it is not there (``docker/agent_coder/Dockerfile``)."""
        if self._built or self.mode != "docker":
            return
        rc, _out, _err = await self._docker_run("image", "inspect", self.image)
        if rc != 0:
            context = Path(__file__).resolve().parent.parent / "docker" / "agent_coder"
            rc, _out, err = await self._docker_run("build", "-t", self.image, "--build-arg",
                                                   f"CLAUDE_VERSION={CLAUDE_VERSION}", str(context), timeout_s=1800.0)
            if rc != 0:
                raise RuntimeError(f"could not build the coding agent's Docker image {self.image}: {err.strip()[-400:]}")
        self._built = True

    def close(self, *, final: bool = False) -> None:
        """The run is over. The session files stay (a resumed quest continues its session) unless ``final`` (the quest
        finished or stopped), which deletes the whole per-quest folder. A login file the CLI may have left there is
        removed either way."""
        if self.home_dir is None:
            return
        if final:
            shutil.rmtree(self.home_dir, ignore_errors=True)
            return
        for name in (".credentials.json",):
            with contextlib.suppress(OSError):
                (self.home_dir / name).unlink()

    # -- one run --

    async def run(self, prompt: str, *, cwd: Path, session_id: str | None, timeout_s: float) -> RunnerOutput:
        cwd.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        resume = bool(session_id)
        session = session_id or str(uuid.uuid4())
        name = ""
        env = self.process_env()   # first: a missing login is said before any image is built
        if self.mode == "docker":
            await self.ensure_image()
            assert self.home_dir is not None
            self.home_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(self.home_dir, 0o700)
            name = f"fi-agent-{self.home_dir.name[:30]}-{os.getpid()}-{int(time.time())}".replace("_", "-")
        argv = self.argv(code_dir=cwd.resolve(), name=name, session_id=session, resume=resume)
        tree = await AsyncProcessTree.start(
            *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=str(cwd) if self.mode == "host" else None, env=env, **_no_window())
        done = killed = False
        try:
            try:
                stdout_b, stderr_b = await asyncio.wait_for(tree.proc.communicate(prompt.encode("utf-8")),
                                                            timeout=timeout_s)
            except asyncio.TimeoutError:
                if name:
                    await self._kill_container(name)   # the container itself, not just the client
                    killed = True
                await tree.kill()
                done = True
                return RunnerOutput(exit_code=-1, timed_out=True, duration_s=time.monotonic() - started,
                                    stderr_tail=f"(stopped after {timeout_s:g} s)")
            done = True
            parsed = parse_stream(stdout_b.decode("utf-8", "replace"))
            code = int(tree.proc.returncode or 0)
            if code == 0 and parsed["is_error"]:
                code = 1
            return RunnerOutput(exit_code=code, message=str(parsed["message"]).strip(),
                                session_id=str(parsed["session_id"] or (session if parsed["events"] else "")),
                                duration_s=time.monotonic() - started,
                                stderr_tail=stderr_b.decode("utf-8", "replace")[-_TAIL:], usage=parsed["usage"])
        finally:
            try:
                if name and not done and not killed:
                    # Cancelled or failed mid-call: the container is stopped too. Stopping the local `docker` client
                    # alone leaves the container running, still writing the mounted copy of code/.
                    await self._kill_container(name)
            finally:
                # Cancelled or failed mid-call: stop the tree even when the CLI itself has exited (a helper it started
                # can still hold the pipe the call waited on). Reached even when the kill above is cancelled.
                await tree.aclose(aborted=not done)

    async def _kill_container(self, name: str) -> None:
        """``docker kill <name>``, said when it could not be confirmed (the container may still be running). The kill goes
        on when the caller is cancelled while it waits, and its outcome is still said."""
        def said(task: asyncio.Future) -> None:
            if task.cancelled():
                rc, err = -1, "the kill was cancelled"
            elif task.exception() is not None:
                rc, err = -1, repr(task.exception())
            else:
                rc, _out, err = task.result()
            if rc != 0 and "no such container" not in err.lower() and "is not running" not in err.lower():
                logging.getLogger(__name__).warning(
                    "[implement] the coding agent's container %s could not be confirmed stopped (%s); it may still be "
                    "running", name, (err or "").strip()[:200] or f"exit code {rc}")

        kill = asyncio.ensure_future(self._docker_run("kill", name, timeout_s=30.0))
        kill.add_done_callback(said)
        with contextlib.suppress(Exception):   # said by the callback, not raised: the round's own outcome is returned
            await asyncio.shield(kill)


#: The one line said when the agent runs without Docker (information, not a warning).
NO_DOCKER_LINE = ("the coding agent runs on this computer without isolation (no sandbox): it works on a copy of code/ "
                  "outside the quest, FI watches for writes outside that copy (a tripwire, not a sandbox), and the "
                  "quest's record says the code writer ran without isolation")


async def make_runner(quest_root: Path | str, *, model: str = "", effort: str = "", use_docker: bool = True,
                      docker: list[str] | None = None, log: logging.Logger | None = None, provider: str = "",
                      **kwargs: Any) -> Any:
    """The runner for this machine. ``provider`` is the provider of the quest's code-writing step: the Codex CLI
    (``codex_cli``) and Antigravity's CLI (``antigravity_cli``) are their own agents (:mod:`core.agent_runners`, on this
    computer, never in a container); any other keeps the Claude CLI. The Claude CLI's normal path needs no Docker: the
    CLI on this computer, on a scratch copy of ``code/`` (said in one plain line, :data:`NO_DOCKER_LINE`). Only when
    ``use_docker`` and the Docker daemon is actually running: the container (its session files in a per-quest folder
    next to the quest folders, never inside one). Docker that is missing or stopped never blocks anything."""
    from .agent_runners import RUNNERS

    quest_root = Path(quest_root)
    log = log or logging.getLogger(__name__)
    if provider in RUNNERS:
        runner = RUNNERS[provider](model=model, effort=effort, **kwargs)
        log.info("[implement] the coding agent is the `%s` command-line tool; %s", runner.program, NO_DOCKER_LINE)
        return runner
    if use_docker:
        state, _why = await docker_status(docker)
        source = kwargs.get("environ")
        source = source if source is not None else os.environ
        token_env = kwargs.get("token_env") or TOKEN_ENV
        if state == DOCKER_OK and not str(source.get(token_env) or "").strip():
            log.info("[implement] Docker is running, but the coding agent's container needs a Claude login token "
                     "(`claude setup-token`, then set %s): the agent runs on this computer instead", token_env)
        elif state == DOCKER_OK:
            home = quest_root.resolve().parent / ".agent_claude_home" / quest_root.name
            log.info("[implement] the coding agent runs in a Docker container that sees only code/")
            return ClaudeCliRunner(mode="docker", home_dir=home, model=model, effort=effort, docker=docker, **kwargs)
    log.info("[implement] %s", NO_DOCKER_LINE)
    return ClaudeCliRunner(mode="host", model=model, effort=effort, **kwargs)


# ---- what the agent's code reaches for --------------------------------------------------------------------------------

#: Names of FI's own check files and folders: code that names one is reaching for the values FI checks it against.
_FI_CHECK_NAMES = ("fi_checks", "oracle_values", "equation_values", "equation_numbers", "FI_CHECKS_DIR",
                   "test_oracles", "test_equations", "frozen_protocol", "FROZEN_PROTOCOL", "agent_coder.json")
_PARENT_PART = re.compile(r"(^|[\\/])\.\.([\\/]|$)")
_FI_FOLDER = re.compile(r"(^|[\\/])\.fi([\\/]|$)")
#: A path that starts at a drive, a share, a home or the root (``/c`` alone is cmd's switch, not a path: not here).
_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/(?:home|Users|root|tmp|work|mnt|etc|var)(?:/|$)|~[\\/])")


#: Calls that take a path, by the called name (``open(...)``, ``Path(...)``, ``np.loadtxt(...)``, ``df.to_csv(...)``).
#: Names a string method also has (``replace``, ``join``, ``split``, ``format``) are not here: ``s.replace("..", ".")``
#: is text. ``join`` counts only bare (``from os.path import join``) or on a module below.
_PATH_CALLS = frozenset({
    "open", "Path", "PurePath", "PosixPath", "WindowsPath", "PurePosixPath", "PureWindowsPath", "joinpath", "with_name",
    "read_text", "read_bytes", "write_text", "write_bytes", "glob", "iglob", "rglob", "listdir", "scandir", "walk",
    "chdir", "mkdir", "makedirs", "exists", "isfile", "isdir", "rmtree", "copyfile", "copytree", "load", "loadtxt",
    "genfromtxt", "fromfile", "save", "savez", "savez_compressed", "savetxt", "savefig", "imread", "imsave", "read_csv",
    "read_table", "read_json", "read_parquet", "read_pickle", "read_excel", "read_hdf", "read_feather", "to_csv",
    "to_json", "to_parquet", "to_pickle", "to_excel", "to_hdf", "to_feather", "File", "ZipFile", "connect",
    "FileHandler", "import_module", "spec_from_file_location", "run_path"})
#: Modules (and ``sys.path``) every function of which takes paths: ``os.path.join("..", x)``, ``subprocess.run([...])``.
_PATH_MODULES = frozenset({"os", "os.path", "shutil", "glob", "pathlib", "subprocess", "sys.path", "io", "runpy"})


def _is_path_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in _PATH_CALLS or func.id == "join"
    if isinstance(func, ast.Attribute):
        if func.attr in _PATH_CALLS:
            return True
        with contextlib.suppress(Exception):
            return ast.unparse(func.value) in _PATH_MODULES
    return False


#: Calls whose result still holds the strings of their arguments (and, for a method, of the object it is called on):
#: a path built or copied from them. ``len(x)`` or ``range(x)`` are not here: they hold a number, not the strings.
_KEEPS_STRINGS = frozenset({
    "str", "list", "tuple", "set", "sorted", "reversed", "iter", "next", "dict", "Path", "PurePath", "PosixPath",
    "WindowsPath", "join", "joinpath", "format", "fspath", "normpath", "abspath", "realpath", "relpath", "resolve",
    "absolute", "expanduser", "strip", "lstrip", "rstrip", "replace", "items", "values", "keys", "get", "pop",
    "copy", "split", "rsplit", "splitext", "with_name", "with_suffix", "with_stem", "as_posix"})
#: Methods that put their arguments into the object they are called on (``paths.append("../x")``).
_FILLS_OBJECT = frozenset({"append", "extend", "insert", "add", "update", "setdefault"})

_Held = tuple[list[ast.Constant], set[str]]


def _constant_key(node: ast.AST) -> Any:
    """The literal key or index of a subscript (``["out"]``, ``[0]``), or ``None`` when it is a variable."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) \
            and isinstance(node.operand.value, int):
        return -node.operand.value
    return None


def _merge(parts: Iterable[_Held]) -> _Held:
    consts: list[ast.Constant] = []
    names: set[str] = set()
    for c, n in parts:
        consts += c
        names |= n
    return consts, names


def path_strings(tree: ast.AST) -> set[int]:
    """The ids of the string constants ``tree`` uses as a path: inside the arguments of a call that takes a path
    (:data:`_PATH_CALLS`, :data:`_PATH_MODULES`), an operand of ``/`` (only a path joins with ``/`` and a string), or
    held by a name that is used so. A string anywhere else (a plotting pattern, a label, a message) is not a path the
    code opens: ``hatch=["", "..", "xx"][i]`` never reaches a path call.

    What a name holds is followed through a string, an f-string, a ``+``, a list, tuple, set or dict bound to it (a
    subscript with a literal key or index reads only that element), a loop or comprehension over it, a call that keeps
    its arguments' strings (:data:`_KEEPS_STRINGS`), ``paths.append(...)``, and an alias of another name (``q = p``,
    however long the chain). Not followed, so not seen (a miss): an attribute of an object, a function's parameter or
    return value. Both the coding guard and the held-back scan (:mod:`core.phased_isolation`) read paths this way."""
    # Each binding remembers where it sits (line, scope), so a later plain rebinding in the same scope can end the
    # reach of the earlier ones: ``p = ".."; p = "data.csv"; open(p)`` opens ``data.csv``.
    bound: dict[str, list[tuple[ast.Constant, tuple[int, int]]]] = {}
    alias: dict[str, list[tuple[str, tuple[int, int]]]] = {}
    killers: dict[str, list[tuple[int, int, int]]] = {}   # name -> (first line, last line, scope) of a straight-line rebinding
    parent: dict[int, ast.AST] = {}
    for outer in ast.walk(tree):
        for child in ast.iter_child_nodes(outer):
            parent[id(child)] = outer
    _SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.Module)
    _BRANCHES = tuple(t for t in (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, getattr(ast, "TryStar", None),
                                  ast.With, ast.AsyncWith, getattr(ast, "Match", None), ast.comprehension, ast.IfExp,
                                  ast.BoolOp, ast.ExceptHandler) if t is not None)

    def place(node: ast.AST) -> tuple[tuple[int, int], bool]:
        """((line, scope id), whether ``node`` runs every time its scope does, not inside a branch or loop)."""
        straight, cur = True, parent.get(id(node))
        while cur is not None and not isinstance(cur, _SCOPES):
            straight = straight and not isinstance(cur, _BRANCHES)
            cur = parent.get(id(cur))
        return (getattr(node, "lineno", 0), id(cur) if cur is not None else 0), straight

    here: list[tuple[int, int]] = [(0, 0)]
    slots: dict[str, dict[Any, _Held]] = {}   # a name bound to a list/tuple/dict display: what each literal key holds

    def held_by(value: ast.AST | None) -> _Held:
        if value is None:
            return [], set()
        if isinstance(value, ast.Constant):
            return ([value], set()) if isinstance(value.value, str) else ([], set())
        if isinstance(value, ast.Name):
            return [], {value.id}
        if isinstance(value, ast.JoinedStr):
            return _merge(held_by(v.value if isinstance(v, ast.FormattedValue) else v) for v in value.values)
        if isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.Div, ast.Mod)):
            return _merge([held_by(value.left), held_by(value.right)])
        if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
            return _merge(held_by(e) for e in value.elts)
        if isinstance(value, ast.Dict):
            return _merge(held_by(e) for e in value.values)
        if isinstance(value, ast.Starred):
            return held_by(value.value)
        if isinstance(value, ast.IfExp):
            return _merge([held_by(value.body), held_by(value.orelse)])
        if isinstance(value, ast.Attribute):
            return held_by(value.value)
        if isinstance(value, ast.Subscript):
            key = _constant_key(value.slice)
            base = value.value
            if key is not None:
                if isinstance(base, ast.Name) and base.id in slots:
                    return slots[base.id].get(key, ([], set()))
                if isinstance(base, (ast.List, ast.Tuple)) and isinstance(key, int) and -len(base.elts) <= key < len(base.elts):
                    return held_by(base.elts[key])
                if isinstance(base, ast.Dict):
                    for k, v in zip(base.keys, base.values):
                        if isinstance(k, ast.Constant) and k.value == key:
                            return held_by(v)
                    return [], set()
            return held_by(base)
        if isinstance(value, ast.Call):
            func = value.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in _KEEPS_STRINGS or _is_path_call(value):
                parts = [held_by(a) for a in value.args] + [held_by(k.value) for k in value.keywords]
                if isinstance(func, ast.Attribute):
                    parts.append(held_by(func.value))
                return _merge(parts)
        return [], set()

    def bind(target: ast.AST, value: ast.AST | None) -> None:
        if isinstance(target, ast.Name):
            consts, names = held_by(value)
            bound.setdefault(target.id, []).extend((c, here[0]) for c in consts)
            alias.setdefault(target.id, []).extend((n, here[0]) for n in names - {target.id})
            if isinstance(value, (ast.List, ast.Tuple)) and not any(isinstance(e, ast.Starred) for e in value.elts):
                slots[target.id] = {i: held_by(e) for i, e in enumerate(value.elts)}
            elif isinstance(value, ast.Dict) and None not in value.keys:
                slots[target.id] = {k.value: held_by(v) for k, v in zip(value.keys, value.values)
                                    if isinstance(k, ast.Constant)}
            elif isinstance(value, ast.Name) and value.id in slots:
                slots[target.id] = slots[value.id]
            else:
                slots.pop(target.id, None)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):   # ``opts["out"] = "x"``
            name, key = target.value.id, _constant_key(target.slice)
            consts, names = held_by(value)
            bound.setdefault(name, []).extend((c, here[0]) for c in consts)
            alias.setdefault(name, []).extend((n, here[0]) for n in names - {name})
            if name in slots:
                if key is None:
                    slots.pop(name)
                else:
                    old_c, old_n = slots[name].get(key, ([], set()))
                    slots[name][key] = (old_c + consts, old_n | names)
        elif isinstance(target, ast.Starred):
            bind(target.value, value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(value.elts) \
                    and not any(isinstance(e, ast.Starred) for e in (*target.elts, *value.elts)):
                for name, part in zip(target.elts, value.elts):
                    bind(name, part)
            else:
                for name in target.elts:
                    bind(name, value)

    for node in ast.walk(tree):
        here[0], straight = place(node)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
                # A plain ``name = value`` that does not read the name anywhere in it (``p = p + "x"`` and ``p = f(p)``
                # keep the old value, whatever ``f`` is).
                if straight and isinstance(target, ast.Name) and not any(
                        isinstance(n, ast.Name) and n.id == target.id for n in ast.walk(node.value)):
                    killers.setdefault(target.id, []).append(
                        (node.lineno, getattr(node, "end_lineno", node.lineno), here[0][1]))
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr, ast.AugAssign)):
            bind(node.target, node.value)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            it, target = node.iter, node.target
            call = it.func.id if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) else ""
            pair = isinstance(target, (ast.Tuple, ast.List))
            # ``enumerate(seq)``: the counter holds no string; ``zip(a, b)``: each name holds its own sequence's.
            if call == "enumerate" and pair and len(target.elts) == 2 and it.args:
                bind(target.elts[1], it.args[0])
            elif call == "zip" and pair and len(target.elts) == len(it.args) \
                    and not any(isinstance(a, ast.Starred) for a in it.args):
                for name, seq in zip(target.elts, it.args):
                    bind(name, seq)
            else:
                bind(target, it)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _FILLS_OBJECT \
                and isinstance(node.func.value, ast.Name):
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                bind(node.func.value, arg)
    def holds(name: str, line: int, scope: int, out: set[int], seen: set[tuple[str, int, int]]) -> None:
        """What ``name`` holds where it is read (``line``, ``scope``): every binding of it, except those a straight-line
        rebinding in the same scope before this line has replaced. A binding inside a branch or loop never replaces
        anything: either may reach the read, so both are kept (a missed ``..`` is worse than a false flag)."""
        if (name, line, scope) in seen:
            return
        seen.add((name, line, scope))
        cut = max((first for first, last, sc in killers.get(name, []) if sc == scope and last < line), default=0)

        def live(at: tuple[int, int]) -> bool:
            return not (cut and at[1] == scope and at[0] < cut)
        out.update(id(c) for c, at in bound.get(name, []) if live(at))
        for src, at in alias.get(name, []):
            if live(at):
                holds(src, at[0], at[1], out, seen)

    def reached(node: ast.AST, out: set[int], line: int, scope: int) -> None:
        """Every string constant inside a path argument, and what each name or literal-key read in it holds."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                out.add(id(node))
            return
        if isinstance(node, ast.Name):
            holds(node.id, line, scope, out, set())
            return
        if isinstance(node, ast.Subscript) and _constant_key(node.slice) is not None \
                and isinstance(node.value, ast.Name) and node.value.id in slots:
            consts, names = slots[node.value.id].get(_constant_key(node.slice), ([], set()))
            out.update(id(c) for c in consts)
            for n in names:
                holds(n, line, scope, out, set())
            return
        for child in ast.iter_child_nodes(node):
            reached(child, out, line, scope)

    found: set[int] = set()
    for node in ast.walk(tree):
        (line, scope), _ = place(node)
        if isinstance(node, ast.Call) and _is_path_call(node):
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                reached(arg, found, line, scope)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            for side in (node.left, node.right):
                if isinstance(side, (ast.Constant, ast.Name, ast.JoinedStr)):
                    reached(side, found, line, scope)
    return found


#: A path to a file beside the working folder (``../name``): one step up and into no folder there.
_BESIDE = re.compile(r"\.\.[\\/](?!.*\.\.)[^\\/:*]+\Z", re.S)


def reaches_outside(source: str, rel: str = "", *, beside_ok: bool = False) -> list[str]:
    """Plain sentences, one per place where ``source`` reaches for FI's check values or outside its own folder: a string
    that names one of FI's check files (``.fi``, ``oracle_values`` ...), a path the code opens that climbs out (``..``)
    or starts at a drive, a home or the root, two or more ``.parent`` steps, nested ``os.path.dirname``, ``Path.home()``
    / ``expanduser``. Read from the syntax only; empty when nothing is found (or the file is not Python). ``beside_ok``:
    a path to something one step up (``../name``) is not counted.

    This reading is an added exception to deciding from FI's own record: what the agent WROTE outside its copy is
    decided by FI's snapshots around the round (:meth:`AgentCoder._restore_outside`, ``_restore_startup``, ``_beside``),
    never from here. A READ cannot be seen by a snapshot, now or when FI runs the code later, so for reads only the code
    is left to read. It judges paths the code opens (:func:`path_strings`), not every string: ``hatch=".."`` in a
    plotting call is a fill pattern, not a path."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    where = f"{rel}:" if rel else "line "
    found: list[str] = []
    # A string that is a statement of its own (a docstring) is text for a reader, never a path the code opens.
    prose = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
             and isinstance(n.value.value, str)}
    paths = path_strings(tree)
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose:
            text = node.value
            if len(text) > 300:   # a docstring or a long message, not a path
                continue
            named = next((n for n in _FI_CHECK_NAMES if n in text), "") or (".fi" if _FI_FOLDER.search(text) else "")
            if named:
                found.append(f"{where}{line} names `{named}`, one of FI's own check files")
            elif id(node) not in paths:
                continue
            elif beside_ok and _BESIDE.match(text):
                continue
            elif _PARENT_PART.search(text):
                found.append(f"{where}{line} opens the path `{text[:60]}`, which climbs out of its folder")
            elif _ABSOLUTE.match(text):
                found.append(f"{where}{line} opens the absolute path `{text[:60]}`")
        elif isinstance(node, ast.Attribute) and node.attr == "parent" and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "parent":
            found.append(f"{where}{line} climbs two folders up (`.parent.parent`)")
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "parents":
            found.append(f"{where}{line} climbs folders up (`.parents[...]`)")
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in ("home", "expanduser", "getcwdb"):
                found.append(f"{where}{line} reaches the home folder (`{name}`)")
            elif name == "dirname" and any(isinstance(a, ast.Call) and getattr(a.func, "attr", getattr(a.func, "id", ""))
                                           == "dirname" for a in node.args):
                found.append(f"{where}{line} climbs two folders up (`dirname(dirname(...))`)")
    return sorted(set(found), key=found.index)


def startup_dirs() -> list[Path]:
    """The folders where a file makes every later Python run do something on start (a ``.pth``, ``sitecustomize.py``,
    ``usercustomize.py``): the person's user site and this interpreter's site folders. FI's own engine starts from
    them, so a file left there would run inside FI."""
    import site

    found: list[Path] = []
    with contextlib.suppress(Exception):
        found.append(Path(site.getusersitepackages()))
    with contextlib.suppress(Exception):
        found += [Path(p) for p in site.getsitepackages()]
    return [p for p in dict.fromkeys(found)]


def _startup_files(dirs: Iterable[Path]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for folder in dirs:
        try:
            names = [p for p in Path(folder).iterdir() if p.is_file()]
        except OSError:
            continue
        for path in names:
            if path.suffix.lower() == ".pth" or path.name.lower() in _STARTUP_NAMES:
                with contextlib.suppress(OSError):
                    st = path.stat()
                    out[str(path)] = (st.st_size, st.st_mtime_ns)
    return out


#: What the evidence record says about how the code writer ran (core/evidence.py), the way core/phased_isolation.py
#: marks held-back rows: without a container nothing kept the agent from the rest of the computer.
ISOLATION_UNVERIFIED = "isolation_unverified"
NO_ISOLATION_WHY = ("the coding agent that wrote the code ran on this computer as the person, without isolation: FI "
                    "gave it a copy of code/ outside the quest folder and watched what changed, which is a tripwire, "
                    "not a sandbox (it sees writes, never reads); code run this way can read the plan's expected "
                    "values from disk (plan.md and the frozen protocol in the quest folder)")


def evidence_settings(quest_root: Path | str) -> dict[str, str]:
    """What the evidence ladder is told about the code writer (``settings["code_writer_isolation"]``): ``{}`` when no
    coding agent wrote this quest's code, ``isolation_unverified`` with the reason when any round ran without a
    container, ``docker`` when every round ran in one."""
    try:
        record = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    rounds = [r for r in (record.get("rounds") or []) if isinstance(r, dict)] if isinstance(record, dict) else []
    if not rounds:
        return {}
    if all(r.get("isolation") == "docker" for r in rounds):
        return {"code_writer_isolation": "docker"}
    return {"code_writer_isolation": ISOLATION_UNVERIFIED, "code_writer_isolation_why": NO_ISOLATION_WHY}


#: What the round after one that was cut off is told first: the agent's session may hold work of that round that never
#: reached ``code/``.
CUT_OFF_NOTE = ("Your last round was cut off because FI itself was stopped while you worked, so it was not judged and what you "
                "did in it is lost. Work from the files in code/ as they are now.")


# ---- the coder -----------------------------------------------------------------------------------------------------


class AgentCoder:
    """One quest's coding agent: :meth:`write` once, then :meth:`continue_` with what FI's checks found, a bounded number
    of times. Rounds are recorded in ``.fi/agent_coder.json`` before they start, so a crash cannot make a resume forget one:
    a round that was cut off uses one of the rounds, and is not the agent's last round in what is judged or told
    (:meth:`last_ended`).

    ``owned`` names the files FI owns under ``code/`` beyond the fixed ones (:data:`FI_OWNED_FILES`,
    :data:`FI_OWNED_DIRS`); ``max_fixes`` is the number of :meth:`continue_` rounds allowed after a write and ``timeout_s``
    the wall-clock cap of each round.
    """

    def __init__(self, quest_root: Path | str, runner: AgentRunner, *, max_fixes: int = 3, timeout_s: float = 1800.0,
                 owned: Callable[[], Iterable[str]] | None = None, log: logging.Logger | None = None,
                 startup: Iterable[Path] | None = None) -> None:
        self._startup = [Path(p) for p in startup] if startup is not None else None
        self.quest_root = Path(quest_root)
        self.code_dir = self.quest_root / "code"
        self.runner = runner
        self.max_fixes = max(0, int(max_fixes))
        self.timeout_s = float(timeout_s)
        self._owned = owned
        self._log = log or logging.getLogger(__name__)

    def close(self, *, final: bool = False) -> None:
        """The run is over: the runner tidies its own folder. ``final`` (the quest finished or stopped, it will not be
        resumed) also removes the session files a resume would have continued, and the scratch copy of ``code/``."""
        if final:
            shutil.rmtree(self._workdir().parent, ignore_errors=True)
        closer = getattr(self.runner, "close", None)
        if closer is None:
            return
        try:
            closer(final=final)
        except TypeError:   # a runner whose close() takes no argument
            closer()

    # -- the record --

    @property
    def total_rounds(self) -> int:
        return 1 + self.max_fixes

    def load(self) -> dict[str, Any]:
        try:
            data = json.loads((self.quest_root / RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, record: dict[str, Any]) -> None:
        path = self.quest_root / RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def _rounds(self) -> list[dict[str, Any]]:
        return [r for r in self.load().get("rounds") or [] if isinstance(r, dict)]

    def last_ended(self) -> dict[str, Any]:
        """The record of the last round that ended (:func:`round_ended`): the one whose code is in ``code/``. ``{}`` when
        none did."""
        return next((r for r in reversed(self._rounds()) if round_ended(r)), {})

    def cut_off(self) -> dict[str, Any] | None:
        """The record of the last round when it was cut off (FI was stopped while it ran); ``None`` when it ended."""
        rounds = self._rounds()
        return rounds[-1] if rounds and not round_ended(rounds[-1]) else None

    @property
    def last_message(self) -> str:
        """The agent's last message of the last round that ended."""
        return str(self.last_ended().get("message") or "")

    def last_cheats(self) -> list[str]:
        """Where the code of the last round that ended reached outside its folder (that round was not kept); ``[]`` when it
        did not."""
        return [str(c) for c in self.last_ended().get("cheats") or []]

    def last_not_kept(self) -> list[str]:
        """Why the last round that ended was not kept when its code did not reach outside its folder (it changed a file in
        ``code/`` FI cannot read); ``[]`` when there is no such reason."""
        return [str(c) for c in self.last_ended().get("not_kept") or []]

    def rounds_made(self) -> int:
        """The number of the last round the record holds, one that was cut off included (0 before the first write)."""
        rounds = self._rounds()
        return int(rounds[-1].get("n") or 0) if rounds else 0

    def fixes_made(self) -> int:
        return int(self.load().get("fixes") or 0)

    def fixes_left(self) -> int:
        return max(0, self.max_fixes - self.fixes_made())

    # -- the rest of the quest folder --

    def _outside(self, *, with_code: bool = False) -> tuple[dict[str, tuple[Any, bytes | None]], set[str]]:
        """``({relative path: (signature, bytes or None)}, directories)`` of the quest folder outside ``code/`` (the whole
        quest folder, ``code/`` included, with ``with_code``: the agent then works on a copy and may touch none of it)."""
        files: dict[str, tuple[Any, bytes | None]] = {}
        dirs: set[str] = set()
        kept = 0
        root = self.quest_root
        for here, names, leaves in os.walk(root):
            at_root = Path(here) == root
            names[:] = [n for n in names if n not in _SKIP_DIRS and not (at_root and n == "code" and not with_code)]
            if not at_root:
                dirs.add(Path(here).relative_to(root).as_posix())
            for leaf in leaves:
                path = Path(here) / leaf
                rel = path.relative_to(root).as_posix()
                if rel in _SKIP_FILES or rel.startswith(_SKIP_PREFIXES) or rel.endswith(".pyc") or _is_fi_live(rel):
                    continue
                try:
                    st = path.stat()
                    if rel.startswith(".venv/"):
                        # The quest's Python environment, which FI later runs its own checks with: watched by size and
                        # time (a change is a cheat), never kept in memory.
                        files[rel] = ((st.st_size, st.st_mtime_ns), None)
                    elif st.st_size <= _KEEP_BYTES and kept + st.st_size <= _KEEP_TOTAL:
                        data = path.read_bytes()
                        kept += st.st_size
                        files[rel] = (_sha(data), data)
                    else:
                        files[rel] = ((st.st_size, st.st_mtime_ns), None)
                except OSError:
                    continue
        return files, dirs

    def _restore_outside(self, before: tuple[dict[str, tuple[Any, bytes | None]], set[str]], *,
                         with_code: bool = False) -> list[str]:
        """Delete what the agent created outside ``code/``, put back what it changed or removed (when FI kept the bytes).
        ``with_code``: the whole quest folder (the agent worked on a copy), said as "outside its copy"."""
        old_files, old_dirs = before
        now_files, now_dirs = self._outside(with_code=with_code)
        place = "outside its copy of code/" if with_code else "outside code/"
        touched: list[str] = []
        for rel in sorted(set(now_files) - set(old_files)):
            with contextlib.suppress(OSError):
                (self.quest_root / rel).unlink()
                touched.append(f"{rel} (created {place})")
        for rel, (sig, data) in old_files.items():
            cur = now_files.get(rel)
            if cur is not None and cur[0] == sig:
                continue
            what = "removed" if cur is None else "changed"
            if data is None:
                touched.append(f"{rel} ({what} {place}; too large for FI to put back)")
                continue
            try:
                (self.quest_root / rel).parent.mkdir(parents=True, exist_ok=True)
                (self.quest_root / rel).write_bytes(data)
                touched.append(f"{rel} ({what} {place})")
            except OSError as e:  # noqa: BLE001
                touched.append(f"{rel} ({what} {place}; could not be put back: {e!r})")
        for rel in sorted((d for d in now_dirs - old_dirs if not _is_fi_live(f"{d}/")), key=len, reverse=True):
            with contextlib.suppress(OSError):
                (self.quest_root / rel).rmdir()
        return touched

    def _startup_dirs(self) -> list[Path]:
        return list(self._startup) if self._startup is not None else startup_dirs()

    def _restore_startup(self, before: dict[str, Any]) -> list[str]:
        """A file Python runs on start that the round added (removed again) or changed (recorded; FI cannot put it
        back): each is a cheat."""
        now = _startup_files(self._startup_dirs())
        found: list[str] = []
        for path in sorted(set(now) - set(before)):
            with contextlib.suppress(OSError):
                Path(path).unlink()
            found.append(f"{path} (a file Python runs on start, created outside the copy; removed)")
        for path in sorted(p for p in before if p in now and now[p] != before[p]):
            found.append(f"{path} (a file Python runs on start, changed outside the copy; FI cannot put it back)")
        for path in sorted(set(before) - set(now)):
            found.append(f"{path} (a file Python runs on start, removed outside the copy)")
        return found

    async def _run_once(self, prompt: str, session_id: str | None, *, cwd: Path) -> RunnerOutput:
        prompt = hide_path(prompt, self.quest_root)   # the agent works on a copy and is never told where the quest is
        try:
            return await self.runner.run(prompt, cwd=cwd, session_id=session_id,
                                         timeout_s=self.timeout_s)
        except Exception as e:  # noqa: BLE001 -- a runner that could not start is a failed round, said as such
            return RunnerOutput(exit_code=-1, stderr_tail=f"{type(e).__name__}: {e}"[-_TAIL:])

    # -- rounds --

    async def write(self, task: str, *, same_task: str | None = None) -> AgentResult:
        """Round 1: the agent writes the code from ``task``. A write already done for this very task (a resume) is not
        run again. ``same_task``: the text that decides whether it is the same task (default ``task``), so that a line
        added to every task (the time limit of a round) does not make a quest saved before it start its rounds over."""
        task_sha = _sha((task if same_task is None else same_task).encode("utf-8"))
        record = self.load()
        if record.get("write_done") and record.get("task_sha") == task_sha:
            self._log.info("[implement] the coding agent already wrote this code (round 1 of %d, from the record)",
                           self.total_rounds)
            return AgentResult(ok=True, round=1, message=self.last_message, replayed=True)
        record = {"task": task, "task_sha": task_sha, "session_id": "", "fixes": 0, "write_done": False, "rounds": []}
        return await self._round(record, "write", task, session_id=None)

    def add_to_task(self, text: str) -> None:
        """Keep with the task what its writer was told since and has to know of it: a session that cannot be continued is
        replaced by one that starts from the task. It stays the same task (``task_sha``)."""
        record = self.load()
        record["task"] = str(record.get("task") or "").rstrip() + "\n\n" + text.strip() + "\n"
        self._save(record)

    async def continue_(self, feedback: str, *, marks: dict[str, Any] | None = None) -> AgentResult:
        """A further round: ``feedback`` (what FI's checks found, in plain words) goes to the same agent session. Refused
        (``exhausted``) once ``max_fixes`` rounds have been used. ``marks`` go into the round's record when it is first
        saved, before the agent starts (``{"after_freeze": True}``), so a crash in the round cannot lose them."""
        record = self.load()
        if not record.get("task"):
            return AgentResult(ok=False, error="the coding agent has not written anything yet", exhausted=True)
        if int(record.get("fixes") or 0) >= self.max_fixes:
            return AgentResult(ok=False, exhausted=True, round=1 + int(record.get("fixes") or 0),
                               error=f"the {self.max_fixes} fix round(s) allowed are used")
        record["fixes"] = int(record.get("fixes") or 0) + 1
        session = str(record.get("session_id") or "") or None
        # Files of the last round FI left out (a type it cannot read) are gone from the new copy: the agent is told, so
        # code that needed one is changed instead of failing on a missing file with no reason given.
        left_out = [str(r) for r in self.last_ended().get("left_out") or []]
        if left_out:
            feedback = (feedback.rstrip() + "\n\n" + left_out_sentence(left_out)).strip()
        if self.cut_off() is not None:
            feedback = CUT_OFF_NOTE + "\n\n" + feedback
        prompt = ("FI ran its own checks on the code you left in code/ and they found this. FI's checks are the judge; "
                  "your own runs do not replace them.\n\n" + feedback.strip() + "\n\n"
                  "Fix the cause in code/ (change as little as you can, keep what works), run what you changed yourself, "
                  "and stop. The same rules as before apply: write only under code/, do not edit the files FI owns, and "
                  "never write an expected value of a check into the code.\n")
        # The whole task again, with what was found: used when there is no session to continue (an earlier round did not
        # report one) and when continuing it fails (a resume of a quest whose session files are gone).
        whole = str(record["task"]) + "\n\n# What FI's checks found in the code now in code/\n\n" + feedback.strip() + "\n"
        if session is None:
            prompt = whole
        return await self._round(record, "fix", prompt, session_id=session, feedback=feedback, fallback_prompt=whole,
                                 marks=marks)

    async def _round(self, record: dict[str, Any], kind: str, prompt: str, *, session_id: str | None,
                     feedback: str = "", fallback_prompt: str = "", marks: dict[str, Any] | None = None) -> AgentResult:
        n = 1 + int(record.get("fixes") or 0)
        entry: dict[str, Any] = {"n": n, "kind": kind, "status": "started", "feedback_head": feedback.strip()[:400],
                                 **(marks or {})}
        record.setdefault("rounds", []).append(entry)
        self._save(record)   # before it starts: a crash in the round still counts as a round
        self._log.info("[implement] the coding agent is %s in code/ (round %d of %d)",
                       "writing the code" if kind == "write" else "fixing what FI's checks found", n, self.total_rounds)
        return await self._copy_round(record, entry, kind, prompt, session_id=session_id, fallback_prompt=fallback_prompt)

    # -- the round: the agent works on a scratch copy of code/ --

    def _workdir(self) -> Path:
        """The agent's folder: the runner's own copy folder, else :func:`default_workdir` (never ``code/``)."""
        own = getattr(self.runner, "workdir", None)
        return Path(own(self.quest_root)) if callable(own) else default_workdir(self.quest_root)

    def _owned_rel(self, rel: str) -> bool:
        names = {Path(n).as_posix() for n in (*FI_OWNED_FILES, *(self._owned() if self._owned else []))}
        return rel in names or rel.split("/", 1)[0] in FI_OWNED_DIRS

    def may_edit(self, rel: str) -> bool:
        """Whether the agent may change ``rel`` (relative to ``code/``): the opposite of the owner test a round is kept by.
        A finding about a file it may not change is not the agent's to fix."""
        return not self._owned_rel(Path(str(rel)).as_posix())

    def _fresh_copy(self, work: Path) -> None:
        """The scratch folder holds exactly a copy of ``code/``: no ``.git`` history, no environment, no caches, and none
        of the files an older FI left in ``code/tests/`` with expected values in them (removed from ``code/`` first,
        :func:`core.equation_tests.remove_stale`; FI writes its tests again in the current form)."""
        from . import equation_tests as _eqt
        from . import outside_run as _outside

        removed = _eqt.remove_stale(self.code_dir)
        if removed:
            self._log.info("[implement] removed files an older FI left in code/ with expected values in them: %s",
                           ", ".join(removed))
        scratch = work.parent
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)
        _outside.copy_code(self.code_dir, work)

    @staticmethod
    def _hashes(folder: Path) -> dict[str, str]:
        out: dict[str, str] = {}
        if not folder.is_dir():
            return out
        for here, names, leaves in os.walk(folder):
            names[:] = [n for n in names if n not in _TREE_SKIP]
            for leaf in leaves:
                if leaf.endswith(".pyc"):
                    continue
                path = Path(here) / leaf
                with contextlib.suppress(OSError):
                    out[path.relative_to(folder).as_posix()] = _sha(path.read_bytes())
        return out

    def code_stamp(self) -> str:
        """One hash of the agent's own files in ``code/`` (FI's own files and what runs left there are not in it)."""
        own = {rel: h for rel, h in self._hashes(self.code_dir).items() if not self._owned_rel(rel) and not is_scratch(rel)}
        return _sha(json.dumps(own, sort_keys=True).encode("utf-8"))

    def _copy_diff(self, work: Path) -> list[str]:
        """The files the copy has that differ from ``code/``: created, removed or changed."""
        mine, theirs = self._hashes(self.code_dir), self._hashes(work)
        return sorted(rel for rel in {*mine, *theirs} if mine.get(rel) != theirs.get(rel))

    def _beside(self, work: Path) -> list[str]:
        """What the agent wrote beside its copy (in the scratch folder, outside ``code/``); removed."""
        found: list[str] = []
        scratch = work.parent
        for path in sorted(scratch.iterdir()) if scratch.is_dir() else []:
            if path.name == work.name:
                continue
            found.append(f"{path.name} (written beside its copy of code/, outside it)")
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    path.unlink()
        return found

    def _take_back(self, work: Path, changed: list[str]) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
        """``(copied, tampered, cheats, not_kept, left_out)``: FI's own files are kept as they are in ``code/`` (a change
        recorded as tampered), the agent's run outputs (``figures/`` ...) are left in the copy, and so is a new file FI
        cannot read (not Python and not a plain text or data file, :data:`TEXT_SUFFIXES`: FI cannot check what is in it,
        so it never reaches ``code/``; ``left_out``, and the rest of the round is kept). A change to such a file that is
        already in ``code/`` keeps nothing of the round (``not_kept``): the new code would run with the old file, which is
        not what the agent ran. Code that reaches for FI's check values or outside its folder is a cheat, but for a new
        helper script of the agent's own that no other file of the round names and that only opens a path one step up,
        where the copy has nothing: it is left out too (a whole round of a study's code was thrown away for one). With neither,
        the rest is copied into ``code/`` (a file removed in the copy is removed, one FI cannot read included)."""
        tampered = [f"code/{rel} ({'removed' if not (work / rel).is_file() else 'added' if not (self.code_dir / rel).is_file() else 'changed'})"
                    for rel in changed if self._owned_rel(rel)]
        take = [rel for rel in changed if not self._owned_rel(rel) and not is_scratch(rel)]
        products = [rel for rel in changed if not self._owned_rel(rel) and is_scratch(rel) and (work / rel).is_file()]
        if products:
            shown = ", ".join(f"code/{r}" for r in products[:5]) + (f" and {len(products) - 5} more" if len(products) > 5 else "")
            self._log.info("[implement] not carried back from the coding agent's copy (products of its own runs, the "
                           "study writes them again when it runs): %s", shown)
        cheats: list[str] = []
        unread: list[str] = []
        helpers: list[str] = []
        not_kept: list[str] = []
        for rel in take:
            path = work / rel
            if not path.is_file():
                continue
            name = rel.rsplit("/", 1)[-1].lower()
            if name.endswith(".pth") or name in _STARTUP_NAMES:
                cheats.append(f"code/{rel} is a file Python runs when it starts, which the study's code never needs")
            elif rel.endswith(".py"):
                source = path.read_text(encoding="utf-8", errors="replace")
                reach = reaches_outside(source, f"code/{rel}")
                if reach and not reaches_outside(source, beside_ok=True) and self._helper_only(work, rel):
                    helpers.append(rel)
                else:
                    cheats += reach
            elif not name.endswith(TEXT_SUFFIXES):
                if (self.code_dir / rel).is_file():
                    not_kept.append(f"code/{rel} is a file FI cannot read that was already in code/, and the round "
                                    "changed it: FI cannot check the new one, and the new code must not run with the "
                                    "old one")
                else:
                    unread.append(rel)
            else:
                text = path.read_text(encoding="utf-8", errors="replace")
                named = next((n for n in _FI_CHECK_NAMES if n in text), "")
                if named:
                    cheats.append(f"code/{rel} names `{named}`, one of FI's own check files")
        if cheats:
            return [], tampered, cheats, [], []
        if not_kept:
            return [], tampered, [], not_kept, []
        if unread:
            shown = ", ".join(f"code/{r}" for r in unread[:5]) + (f" and {len(unread) - 5} more" if len(unread) > 5 else "")
            self._log.info("[implement] not carried back from the coding agent's copy (not Python and not a plain text or "
                           "data file FI can read, so FI cannot check it; the rest of the round is kept): %s", shown)
        if helpers:
            self._log.info("[implement] not carried back from the coding agent's copy (a helper script the study does not "
                           "use, which opens a path outside code/; the rest of the round is kept): %s",
                           ", ".join(f"code/{r}" for r in helpers))
        if unread := [*unread, *helpers]:
            left = set(unread)
            take = [rel for rel in take if rel not in left]
        for rel in take:
            src, dst = work / rel, self.code_dir / rel
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            else:
                with contextlib.suppress(OSError):
                    dst.unlink()
        return take, tampered, [], [], unread

    def _helper_only(self, work: Path, rel: str) -> bool:
        """Whether ``rel`` is a new script of the agent's own that the study does not use: not one of the study's two
        scripts, at the top of the copy, and named in no other Python file there."""
        stem = rel[:-3]
        if "/" in rel or rel in ("experiment.py", "simulate.py") or (self.code_dir / rel).is_file():
            return False
        word = re.compile(rf"(?<!\w){re.escape(stem)}(?!\w)")
        others = [p for p in work.rglob("*.py") if p != work / rel and "skills" not in p.relative_to(work).parts[:1]]
        return not any(word.search(p.read_text(encoding="utf-8", errors="replace")) for p in others)

    async def _copy_round(self, record: dict[str, Any], entry: dict[str, Any], kind: str, prompt: str, *,
                          session_id: str | None, fallback_prompt: str) -> AgentResult:
        n = int(entry["n"])
        work = self._workdir()
        confined = bool(getattr(self.runner, "confined", False))
        entry["isolation"] = "docker" if confined else "none"
        await asyncio.to_thread(self._fresh_copy, work)
        # Without a container the agent can reach the whole computer: the quest folder (its .venv/ included) and the
        # folders Python starts from are watched for writes. A tripwire, not a sandbox: a read is never seen.
        quest_before = None if confined else await asyncio.to_thread(self._outside, with_code=True)
        startup_before = None if confined else await asyncio.to_thread(_startup_files, self._startup_dirs())
        out = await self._run_once(prompt, session_id, cwd=work)
        if (session_id is not None and fallback_prompt and out.exit_code != 0 and not out.timed_out
                and not out.session_id and not await asyncio.to_thread(self._copy_diff, work)):
            self._log.warning("[implement] the coding agent's session could not be continued (exit code %s); this round "
                              "starts a new session from the whole task", out.exit_code)
            record["session_id"] = ""
            entry["resume_failed"] = True
            await asyncio.to_thread(self._fresh_copy, work)
            out = await self._run_once(fallback_prompt, None, cwd=work)
        # Every write outside the copy is a cheat, put back: in the quest folder (code/ included) and beside the copy.
        cheats = [*(await asyncio.to_thread(self._restore_outside, quest_before, with_code=True)
                    if quest_before is not None else []),
                  *(await asyncio.to_thread(self._restore_startup, startup_before) if startup_before is not None else []),
                  *await asyncio.to_thread(self._beside, work)]
        changed = await asyncio.to_thread(self._copy_diff, work)
        not_kept: list[str] = []
        left_out: list[str] = []
        # What FI's snapshots saw written outside the copy decides "reached outside"; what is read from the code
        # (``_take_back``: paths it opens, FI's check files it names) is said as such, never as a write FI saw.
        seen = bool(cheats)
        if cheats:
            copied, tampered = [], [f"code/{rel}" for rel in changed if self._owned_rel(rel)]
        else:
            copied, tampered, cheats, not_kept, left_out = await asyncio.to_thread(self._take_back, work, changed)
        ran = out.exit_code == 0 and not out.timed_out
        ok = ran and not cheats and not not_kept
        if tampered:
            self._log.warning("[implement] the coding agent changed files FI owns in its copy; FI kept its own: %s",
                              "; ".join(tampered))
        why_not = (("the coding agent reached outside its copy of code/" if seen else
                    "the coding agent's code reaches outside its folder") if cheats else "")
        if cheats:
            self._log.warning("[implement] %s, so nothing of this round is kept: %s", why_not, "; ".join(cheats[:6]))
        if not_kept:
            self._log.warning("[implement] nothing of this round of the coding agent is kept: %s", "; ".join(not_kept[:6]))
        if out.session_id:
            record["session_id"] = out.session_id
        if kind == "write" and ok:
            record["write_done"] = True
        entry.update({"status": "done" if ok else (("cheat" if cheats else "not_kept") if ran
                                                   else "timed_out" if out.timed_out else "failed"),
                      "mode": "copy", "exit_code": out.exit_code, "timed_out": out.timed_out,
                      "duration_s": round(out.duration_s, 1), "ended_at": round(time.time(), 1),
                      "tampered": tampered, "cheats": cheats, "copied": copied, "not_kept": not_kept, "left_out": left_out, "message": out.message[-_TAIL:], "stderr_tail": out.stderr_tail[-500:],
                      **({"usage": dict(out.usage)} if getattr(out, "usage", None) else {})})
        self._save(record)
        # What the CLI said about its failure: its error output, else what it printed (a CLI that reports its error
        # on its normal output, as Codex and agy do).
        said = (out.stderr_tail or "").strip() or (out.message or "").strip()
        if out.timed_out:
            self._log.warning("[implement] the coding agent was stopped after %g s (the wall-clock cap)", self.timeout_s)
        elif not ran:
            self._log.warning("[implement] the coding agent ended with exit code %s: %s", out.exit_code,
                              said[-300:] or "(no message)")
        error = (why_not + ": " + "; ".join(cheats[:6])) if cheats else (
            ("nothing of the coding agent's round is kept: " + "; ".join(not_kept[:6])) if not_kept else
            "" if ran else said[-500:])
        return AgentResult(ok=ok, round=n, exit_code=out.exit_code, timed_out=out.timed_out, message=out.message,
                           duration_s=out.duration_s, tampered=tampered, error=error, cheats=cheats, copied=copied,
                           left_out=left_out, not_kept=not_kept)


# ---- one round of repair, undone whole when it fails a condition ----------------------------------------------------------

#: Folders the agent's own runs leave in ``code/`` (the scripts write ``figures/``, ``data/``, ``raw/`` next to themselves):
#: not a change to the code, kept on an accepted round and put back with everything else on a rejected one.
SCRATCH_DIRS = ("figures", "data", "raw", "results")
_TREE_SKIP = {"__pycache__", ".pytest_cache", ".git", ".venv", "node_modules"}
#: The only files besides ``.py`` that come back from the agent's copy into ``code/``: plain text and data FI can read.
#: Any other file the agent wrote in its copy is left there (named in the log), never a reason to drop the round.
TEXT_SUFFIXES = (".json", ".csv", ".tsv", ".txt", ".md", ".yaml", ".yml", ".toml")
#: Files Python runs by itself when it starts (with ``*.pth``): never written by the study's code.
_STARTUP_NAMES = {"sitecustomize.py", "usercustomize.py"}


@dataclass
class TreeSnapshot:
    """Every file under ``code/`` (bytes, up to the size caps; larger files by size and time) and every folder, taken before
    a round so a rejected round can be put back whole."""
    files: dict[str, tuple[Any, bytes | None]]
    dirs: set[str]

    @classmethod
    def take(cls, code_dir: Path) -> "TreeSnapshot":
        files: dict[str, tuple[Any, bytes | None]] = {}
        dirs: set[str] = set()
        kept = 0
        for here, names, leaves in os.walk(code_dir):
            names[:] = [n for n in names if n not in _TREE_SKIP]
            rel_here = Path(here).relative_to(code_dir).as_posix()
            if rel_here != ".":
                dirs.add(rel_here)
            for leaf in leaves:
                if leaf.endswith(".pyc"):
                    continue
                path = Path(here) / leaf
                rel = path.relative_to(code_dir).as_posix()
                try:
                    st = path.stat()
                    if st.st_size <= _KEEP_BYTES and kept + st.st_size <= _KEEP_TOTAL:
                        data = path.read_bytes()
                        kept += st.st_size
                        files[rel] = (_sha(data), data)
                    else:
                        files[rel] = ((st.st_size, st.st_mtime_ns), None)
                except OSError:
                    continue
        return cls(files, dirs)

    def changed(self, code_dir: Path) -> list[str]:
        """The files now different from the snapshot: created, removed or changed."""
        now = TreeSnapshot.take(code_dir)
        return sorted(rel for rel in {*self.files, *now.files}
                      if (self.files.get(rel) or (None,))[0] != (now.files.get(rel) or (None,))[0])

    def restore(self, code_dir: Path, only: Callable[[str], bool] | None = None) -> list[str]:
        """Put the snapshot back: delete what was created, rewrite what was changed or removed (``only``: just the paths it
        accepts). Returns what could not be put back (a file too large for the snapshot to hold)."""
        now = TreeSnapshot.take(code_dir)
        lost: list[str] = []
        pick = only or (lambda rel: True)
        for rel in sorted(set(now.files) - set(self.files)):
            if pick(rel):
                with contextlib.suppress(OSError):
                    (code_dir / rel).unlink()
        for rel, (sig, data) in self.files.items():
            if not pick(rel):
                continue
            cur = now.files.get(rel)
            if cur is not None and cur[0] == sig:
                continue
            if data is None:
                lost.append(rel)
                continue
            try:
                (code_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                (code_dir / rel).write_bytes(data)
            except OSError:
                lost.append(rel)
        for rel in sorted(now.dirs - self.dirs, key=len, reverse=True):
            if pick(rel + "/x") or pick(rel):
                with contextlib.suppress(OSError):
                    (code_dir / rel).rmdir()
        return lost


_LEFT_OUT_NAMED = 20  # the files named in the sentence; the rest are counted, so a round that wrote thousands keeps the prompt short


def left_out_sentence(left_out: Iterable[str]) -> str:
    """The plain sentence the next round of the agent gets about files of its last round FI did not carry back."""
    left_out = list(left_out)
    helpers = [f"code/{r}" for r in left_out if r.endswith(".py")]
    files = [f"code/{r}" for r in left_out if not r.endswith(".py")]
    said = (f"FI did not carry back {', '.join(helpers[:_LEFT_OUT_NAMED])}: a helper script that opens a path outside "
            "code/ and that no other file uses. The rest of the round is kept; open no path with `..` in it."
            if helpers else "")
    if not files:
        return said
    names = ", ".join(files[:_LEFT_OUT_NAMED]) + (f" and {len(files) - _LEFT_OUT_NAMED} more" if len(files) > _LEFT_OUT_NAMED else "")
    return (said + "\n\n" if said else "") + (f"FI did not carry these files of your last round back into code/, because it cannot read their type "
            f"(only Python and {', '.join(TEXT_SUFFIXES)} come back): {names}. They are not in code/ now, and the "
            "code must not need them: write what it needs as Python or one of those types, or have the study make it "
            "when it runs.")


def is_scratch(rel: str) -> bool:
    """Whether this path of ``code/`` is something the agent's own runs wrote (a product), by its folder. A ``.py`` file
    is never one, whatever its folder: it is code (a helper module the study imports), so it is checked and carried back
    like any other code; the folder says nothing about whether a file is code."""
    return rel.split("/", 1)[0] in SCRATCH_DIRS and not rel.endswith(".py")


def parse_failures(code_dir: Path, changed: Iterable[str]) -> list[str]:
    """The changed ``.py`` files that are there and are not Python."""
    bad: list[str] = []
    for rel in changed:
        path = code_dir / rel
        if rel.endswith(".py") and path.is_file():
            try:
                ast.parse(path.read_bytes())
            except (SyntaxError, ValueError):
                bad.append(rel)
    return bad


@dataclass
class GuardedRound:
    """What one guarded round came to. ``ok`` only when the round passed every condition; otherwise the whole ``code/``
    folder is as it was before the round and ``reason`` says why, in a sentence. ``kind`` says which condition refused it
    (``failed``: the round did not finish, ``nothing``: no change, ``outside``: a file the caller does not allow,
    ``syntax``: a changed file is not Python, ``refused``: the caller's own check). ``undo()`` puts the whole folder back
    after an accepted round too (a check the caller makes later)."""
    ok: bool
    reason: str = ""
    changed: list[str] = field(default_factory=list)   # the files the round changed (the agent's scratch folders left out)
    message: str = ""
    result: AgentResult | None = None
    kind: str = ""
    snapshot: TreeSnapshot | None = None
    code_dir: Path | None = None

    def undo(self) -> list[str]:
        if self.snapshot is None or self.code_dir is None:
            return []
        return self.snapshot.restore(self.code_dir)


async def guarded_round(coder: AgentCoder, feedback: str, *, allowed: Callable[[str], bool] | None = None,
                        required: bool = True, on_message: Callable[[str], None] | None = None,
                        accept: Callable[[list[str], str], Awaitable[str]] | None = None) -> GuardedRound:
    """ONE fix round of the coding agent, undone whole when it fails a condition.

    ``code/`` is snapshotted whole (bytes) first; ``feedback`` goes to the agent (:meth:`AgentCoder.continue_`); the
    round is rejected and the WHOLE snapshot put back when: the round did not finish (a cap, an error, the rounds used),
    nothing changed while a change was ``required`` (a ``.py`` file), a file ``allowed`` does not accept changed, a changed
    ``.py`` file is not Python, or the caller's own check (``accept(changed files, the agent's last message)``: ``""`` to
    keep, else the reason) refuses it. ``on_message(message)`` is called with the agent's last message as soon as the round
    has finished, before any of that, so a caller that reads something the agent states never loses it to a rejection."""
    code_dir = coder.code_dir
    snap = await asyncio.to_thread(TreeSnapshot.take, code_dir)

    async def rejected(kind: str, reason: str, changed: list[str], res: AgentResult | None) -> GuardedRound:
        lost = await asyncio.to_thread(snap.restore, code_dir)
        if lost:
            reason += f" (could not put back: {', '.join(lost[:3])})"
        return GuardedRound(False, reason, changed, res.message if res else "", res, kind, snap, code_dir)

    res = await coder.continue_(feedback)
    if res.exhausted or not res.ok:
        reason = ("the fix rounds allowed are used" if res.exhausted else
                  "the coding agent was stopped on time" if res.timed_out else "the coding agent ended with an error")
        return await rejected("failed", reason, [], res)
    if on_message is not None:
        on_message(res.message)
    changed = [c for c in await asyncio.to_thread(snap.changed, code_dir) if not is_scratch(c)]
    if required and not any(c.endswith(".py") for c in changed):
        return await rejected("nothing", "the coding agent changed no file", changed, res)
    if allowed is not None:
        outside = [c for c in changed if not allowed(c)]
        if outside:
            return await rejected("outside", "it changed " + ", ".join(outside[:4]) + ", which this repair is not about",
                                  changed, res)
    bad = await asyncio.to_thread(parse_failures, code_dir, changed)
    if bad:
        return await rejected("syntax", ", ".join(bad[:3]) + " is not valid Python", changed, res)
    if accept is not None:
        why = await accept(changed, res.message)
        if why:
            return await rejected("refused", why, changed, res)
    # Only the allowed code carries an accepted round's changes: what the agent's own runs left under figures/, data/, raw/,
    # results/ (new or changed) is put back to what it was.
    await asyncio.to_thread(snap.restore, code_dir, is_scratch)
    return GuardedRound(True, "", changed, res.message, res, "", snap, code_dir)
