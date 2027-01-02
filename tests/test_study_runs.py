"""The sign that FI runs a study's code now (core/study_runs.py), and what a render does while it is there."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from core import study_runs
from core.code_project import REQUIREMENTS, RUN, verify  # by name: conftest puts a stand-in for the module's own in every test
from core.drawing import host
from core.execution import DockerExecutor, ExecutionResult, VenvExecutor

ROOT = Path(__file__).resolve().parent.parent
BEAT = "import time\nwhile True:\n    open(r'{0}', 'w').write(str(time.time()))\n    time.sleep(0.05)\n"


ASKS = ("import sys\nfrom pathlib import Path\nsys.path.insert(0, sys.argv[1])\nfrom core import study_runs\n"
        "study_runs._folder = lambda: Path(sys.argv[2])\nprint(study_runs.being_timed())\n")


def _another_process_says() -> str:
    """What a process of its own (the agent that draws, another study) sees now."""
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    return subprocess.run([sys.executable, "-c", ASKS, str(ROOT), str(study_runs._folder())], capture_output=True, text=True,
                          timeout=120, **flags).stdout.strip()


@pytest.fixture(autouse=True)
def _own_signs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No study on this computer but the test's own."""
    folder = tmp_path / "signs"
    monkeypatch.setattr(study_runs, "_folder", lambda: folder)
    return folder


def test_a_run_is_seen_while_it_goes_and_a_little_after(monkeypatch: pytest.MonkeyPatch) -> None:
    runs, other = study_runs.Runs(), study_runs.Runs()
    assert not study_runs.being_timed()
    with runs:
        with runs:                                                       # two at once
            assert study_runs.being_timed()
        assert study_runs.being_timed()
        with other:
            pass
    assert study_runs.being_timed(), "the next run of a series starts at once: a render must not begin between two"
    monkeypatch.setattr(study_runs, "GAP_S", 0.0)
    assert not study_runs.being_timed()


def test_a_long_run_and_a_long_series_are_left_alone_only_at_first(monkeypatch: pytest.MonkeyPatch, _own_signs: Path) -> None:
    clock = [1000.0]
    monkeypatch.setattr(study_runs.time, "time", lambda: clock[0])
    runs = study_runs.Runs()
    with runs:
        clock[0] += study_runs.LEFT_ALONE_S - 1
        assert study_runs.being_timed()
        clock[0] += 2
        assert not study_runs.being_timed(), "a run of hours does not hold the picture up for good"
    clock[0] += 100
    for _ in range(100):                                                 # a search: 300 s of short runs, one after the other
        with runs:
            clock[0] += 3
            early = study_runs.being_timed()
    assert not early
    assert not list(_own_signs.glob("*")), "nothing is left behind by a series that is past its first minutes"
    clock[0] += 60
    with runs:
        assert study_runs.being_timed(), "a new stretch of runs"


def test_the_sign_of_an_fi_that_was_stopped_does_not_hold_for_ever(monkeypatch: pytest.MonkeyPatch, _own_signs: Path) -> None:
    runs = study_runs.Runs()
    runs.__enter__()
    sign = next(_own_signs.glob("*.json"))
    now = time.time()
    monkeypatch.setattr(study_runs.time, "time", lambda: now + study_runs.LEFT_ALONE_S + 1)
    assert not study_runs.being_timed() and sign.exists(), "its run may still go on"
    monkeypatch.setattr(study_runs.time, "time", lambda: now + 2 * 86400)
    assert not study_runs.being_timed() and not sign.exists()
    (_own_signs / "x.json").write_text("{", encoding="utf-8")
    assert not study_runs.being_timed(), "a file being written is no sign and no error"


@pytest.mark.parametrize("ahead, counts", [(1.0, True), (60.0, False), (86400.0, False)])
def test_a_sign_from_before_the_clock_was_set_back_holds_nothing_up(_own_signs: Path, ahead: float, counts: bool) -> None:
    """An FI ended in the middle of a run, then the clock went back a day: every drawing waited a day. A second ahead is no clock
    set back: two processes may read the clock that far apart."""
    _own_signs.mkdir()
    sign = _own_signs / "left.json"
    sign.write_text(json.dumps({"since": time.time() + ahead, "ended": None}), encoding="utf-8")
    assert study_runs.being_timed() is counts and sign.exists() is counts


def test_runs_after_the_clock_was_set_back_are_seen_again(monkeypatch: pytest.MonkeyPatch) -> None:
    runs, now = study_runs.Runs(), time.time()
    with runs:
        pass
    monkeypatch.setattr(study_runs.time, "time", lambda: now - 3600)
    assert not study_runs.being_timed()
    with runs:
        assert study_runs.being_timed()


def test_a_folder_that_cannot_be_written_stops_no_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "file").write_text("", encoding="utf-8")
    monkeypatch.setattr(study_runs, "_folder", lambda: tmp_path / "file" / "signs")
    with study_runs.Runs():
        assert not study_runs.being_timed()


@pytest.mark.parametrize("kind", [VenvExecutor, DockerExecutor])
def test_every_run_of_a_studys_code_puts_the_sign_up(kind: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []

    async def ran(self: Any, cmd: Any, **kw: Any) -> ExecutionResult:
        seen.append(study_runs.being_timed())
        if cmd == ["fails"]:
            raise RuntimeError("the run broke off")
        return ExecutionResult(0, "", "", 0.1)

    monkeypatch.setattr(kind, "_run", ran)
    monkeypatch.setattr(study_runs, "GAP_S", 0.0)
    ex = kind()
    ex.beside_picture = True
    asyncio.run(ex.execute(["x"], cwd=tmp_path, timeout_s=5))
    with pytest.raises(RuntimeError):
        asyncio.run(ex.execute(["fails"], cwd=tmp_path, timeout_s=5))
    assert seen == [True, True] and not study_runs.being_timed()


@pytest.mark.parametrize("kind", [VenvExecutor, DockerExecutor])
def test_a_study_without_a_picture_leaves_no_file(kind: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _own_signs: Path) -> None:
    """The default: each run of each study left a file in the temporary folder that nobody read."""
    async def ran(self: Any, cmd: Any, **kw: Any) -> ExecutionResult:
        return ExecutionResult(0, "", "", 0.1)

    monkeypatch.setattr(kind, "_run", ran)
    asyncio.run(kind().execute(["x"], cwd=tmp_path, timeout_s=5))
    (tmp_path / "quest" / "code").mkdir(parents=True)
    (tmp_path / "quest" / "code" / REQUIREMENTS).write_text("", encoding="utf-8")
    (tmp_path / "quest" / "code" / RUN).write_text("print('ran')\n", encoding="utf-8")
    if kind is VenvExecutor:
        assert verify(tmp_path / "quest")["status"] == "ran"
    assert not _own_signs.exists()


@pytest.mark.parametrize("asked", [False, True])
def test_the_engine_says_whether_a_picture_is_asked_for(asked: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import code_project
    from tests.test_fi_places_figures import Config, Engine, KnowledgeConfig, OutputConfig, ProviderConfig

    eng: Any = Engine(Config(topic="t", title="t", provider=ProviderConfig(name="openai"), knowledge=KnowledgeConfig(enabled=False),
                             output=OutputConfig(output_dir=tmp_path / "out", system_schematic=asked)))
    told: list[Any] = []
    monkeypatch.setattr(code_project, "verify", lambda *a, **k: told.append(k["beside_picture"]) or {"ok": True, "says": "stub"})
    (eng.quest_root / "code").mkdir(parents=True)
    (eng.quest_root / "code" / RUN).write_text("print('ran')\n", encoding="utf-8")
    (eng.quest_root / "code" / REQUIREMENTS).write_text("", encoding="utf-8")
    asyncio.run(eng._check_code_project())
    assert eng.executor.beside_picture is asked and told == [asked]


def test_another_process_sees_the_sign_while_the_delivered_code_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The try of ``code/`` starts run.py itself, without an executor. Here run.py goes on until another process was asked."""
    monkeypatch.setattr(study_runs, "GAP_S", 0.0)
    runs, asked, quest = tmp_path / "runs.txt", tmp_path / "asked.txt", tmp_path / "quest"
    (quest / "code").mkdir(parents=True)
    (quest / "code" / REQUIREMENTS).write_text("", encoding="utf-8")
    (quest / "code" / RUN).write_text(
        f"import os, time\nopen(r'{runs}', 'w').close()\nend = time.time() + 100\nwhile not os.path.exists(r'{asked}') and time.time() < end: time.sleep(.05)\n",
        encoding="utf-8")
    assert _another_process_says() == "False"
    tried: list[Any] = []
    worker = threading.Thread(target=lambda: tried.append(verify(quest, run_timeout_s=110, beside_picture=True)))
    worker.start()
    try:
        for _ in range(2400):                                # a fresh environment is made first
            if runs.exists() or not worker.is_alive():
                break
            time.sleep(0.05)
        assert runs.exists(), f"run.py never ran: the test proves nothing ({tried})"
        assert _another_process_says() == "True"
    finally:
        asked.write_text("", encoding="utf-8")
        worker.join(120)
    assert tried[0]["status"] == "ran" and not study_runs.being_timed()


def _later(seconds: float, what: Any) -> None:
    threading.Timer(seconds, what).start()


def _wait_for(path: Path) -> None:
    for _ in range(600):
        if path.exists():
            return
        time.sleep(0.05)
    raise AssertionError("the program never ran: the test proves nothing")


def test_a_program_of_the_drawing_stands_still_while_a_run_is_timed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With what it started; the time it stands still does not count against its limit."""
    monkeypatch.setattr(study_runs, "GAP_S", 0.0)
    beat, done = tmp_path / "beat.txt", tmp_path / "done.txt"
    parent = (f"import subprocess, sys, time\np = subprocess.Popen([sys.executable, '-c', {BEAT.format(beat.as_posix())!r}])\n"
              f"while not __import__('os').path.exists(r'{done.as_posix()}'): time.sleep(.1)\np.kill()\nprint('ready')\n")
    out: list[Any] = []
    worker = threading.Thread(target=lambda: out.append(host.child([sys.executable, "-c", parent], 8, str(tmp_path))))
    worker.start()
    _wait_for(beat)
    runs = study_runs.Runs()
    with runs:
        time.sleep(1.5)
        still = beat.stat().st_mtime
        time.sleep(8)
        assert beat.stat().st_mtime == still, "what the program started went on beside the timed run"
    time.sleep(1.5)
    assert beat.stat().st_mtime > still, "it goes on afterwards"
    done.write_text("", encoding="utf-8")
    worker.join(30)
    assert out == [("ready\n", False)], "its own 8 seconds were not used up by the wait"


def test_no_program_of_the_drawing_starts_beside_a_timed_run_and_one_that_waits_can_be_stopped(tmp_path: Path) -> None:
    mark, stop = tmp_path / "ran.txt", threading.Event()
    with study_runs.Runs():
        _later(1.0, stop.set)
        began = time.monotonic()
        assert host.child([sys.executable, "-c", f"open(r'{mark}', 'w')"], 60, str(tmp_path), stop) == ("", True)
        assert time.monotonic() - began < 20 and not mark.exists()


def test_another_process_sees_the_sign(tmp_path: Path) -> None:
    """The agent that draws renders from a process of its own."""
    assert _another_process_says() == "False"
    with study_runs.Runs():
        assert _another_process_says() == "True"
        assert json.loads(next(study_runs._folder().glob("*.json")).read_text(encoding="utf-8"))["ended"] is None
