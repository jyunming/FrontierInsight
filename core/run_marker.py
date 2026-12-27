"""FI's own record of whether a quest's process is running, and how an earlier one ended.

A quest process can be stopped from outside Python (a kill, a restart, the system's low-memory stop): it then leaves no
traceback and no log line. Without a record of its own, the next session cannot tell that from a clean end. The marker
is that record, ``.fi/process.json``: the process id and start time, a sign of life every :data:`BEAT_S` seconds, and
at the end the way it ended. A session that finds an earlier record with no end and no process behind it knows the
earlier session was stopped from outside, says so, and clears what that session could not: the locks and temporary
files it left in the shared cache (``core/outside_run.py``), which no later setting would ever see finished.

Every session appends one line to ``.fi/process_history.jsonl`` (started, ended, or found stopped), so what happened to
a quest is a list a person or a later check can read.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any

RECORD = ".fi/process.json"
#: Held (exclusive create) only while a session reads the record, decides and writes its own: two starts at the same
#: instant cannot both pass the check.
LOCK = ".fi/process.lock"
#: Seconds a start waits for the lock, then refuses; and after how long a lock that names no process is taken over.
LOCK_WAIT_S = 10.0
LOCK_STALE_S = 5.0
#: A start lock made on another computer (a shared folder) is taken over after this many seconds: its process cannot be
#: asked from here, and a start holds it for milliseconds.
LOCK_FOREIGN_S = 600.0
HISTORY = ".fi/process_history.jsonl"
#: Seconds between the signs of life.
BEAT_S = 30.0
#: A record from another computer whose last sign of life is older than this is taken to have stopped.
STALE_S = 4 * BEAT_S


def _clock(t: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) if t else "unknown"


def stopped_s(quest_root: Path | str) -> float:
    """The seconds between the sessions of :data:`HISTORY`, when no process ran the quest: from the end one session
    recorded (or, stopped from outside, its last sign of life) to the start of the next. 0 when the list cannot be read."""
    try:
        lines = (Path(quest_root) / HISTORY).read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0.0
    total, ended = 0.0, None
    for text in lines:
        try:
            line = json.loads(text)
            at = time.mktime(time.strptime(line["at"], "%Y-%m-%d %H:%M:%S"))
            if line.get("event") == "started":
                total += max(0.0, at - ended) if ended is not None else 0.0
                ended = None
            else:
                ended = at if line.get("event") == "ended" else float(line["seen_at"])
        except (ValueError, TypeError, KeyError, OverflowError):
            ended = None  # an unreadable line: the time around it counts as run
    return total


def _started_at(pid: int) -> float | None:
    """When the process ``pid`` started, or ``None`` when no such process runs (or it cannot be told)."""
    try:
        import psutil

        return float(psutil.Process(pid).create_time())
    except Exception:  # noqa: BLE001 -- no process, no access, no psutil: all "not known to run"
        return None


def is_running(record: dict[str, Any]) -> bool:
    """Whether the process a record names is still the one running (the same id, started at the same time)."""
    try:
        pid = int(record.get("pid"))
        began = float(record.get("started"))
    except (TypeError, ValueError):
        return False
    now = _started_at(pid)
    return now is not None and abs(now - began) < 5.0


def _host() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return ""


def alive(record: dict[str, Any], *, now: float | None = None) -> bool:
    """Whether the session a record names is running now: it has not recorded an end, and either it runs on this
    computer as the same process (:func:`is_running`), or, for a quest folder another computer shares (its ``host``
    differs), its last sign of life is under :data:`STALE_S` seconds old: a process id means nothing on another
    computer. A record from before ``host`` was written is taken to be from this computer."""
    if record.get("ended") is not None:
        return False
    host = record.get("host")
    if host and host != _host():
        try:
            seen = float(record.get("seen_at"))
        except (TypeError, ValueError):
            return False
        return (time.time() if now is None else now) - seen < STALE_S
    return is_running(record)


def _unlink(path: Path) -> None:
    """Remove ``path``; on Windows a file another process has open for a moment cannot be removed, so try again."""
    for _ in range(100):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.02)


@contextlib.contextmanager
def _start_lock(quest_root: Path) -> Any:
    """The exclusive lock around a session's read-record, decide, write-record (``os.O_EXCL``: no dependency, atomic on
    every file system FI runs on). A lock is taken over only when its owner is known to be gone: on this computer, the
    process it names (the same id, started at the same time) no longer runs, or it names none and is older than
    :data:`LOCK_STALE_S` seconds (a start killed between making the lock and writing it); from another computer, older
    than :data:`LOCK_FOREIGN_S`. A lock still held after :data:`LOCK_WAIT_S` refuses the start
    (:class:`QuestStillRunning`): going on without it could let two runs write one quest. A lock that cannot be made at
    all (e.g. a read-only folder) does not stop a run that could otherwise be written."""
    path = quest_root / LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    deadline = time.monotonic() + LOCK_WAIT_S
    owner: Any = {}
    while fd is None:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"pid": os.getpid(), "host": _host(),
                                     "started": _started_at(os.getpid())}).encode())
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
            except FileNotFoundError:
                continue  # released between the two calls: try again
            except OSError:
                age = 0.0
            try:
                owner = json.loads(path.read_text(encoding="utf-8") or "{}")
            except (OSError, ValueError):
                owner = {}  # being written, or never written: judged by its age below
            if not isinstance(owner, dict):
                owner = {}
            here = owner.get("host") in (None, "", _host())
            if owner.get("pid") is None:
                gone = age > LOCK_STALE_S
            elif here and owner.get("started") is not None:
                gone = not is_running(owner)
            elif here:
                gone = _started_at(int(owner["pid"])) is None
            else:
                gone = age > LOCK_FOREIGN_S
            if gone:
                _unlink(path)
                continue
            if time.monotonic() > deadline:
                import sys

                message = (f"Quest {quest_root.name} is being started by another process "
                           f"({owner.get('pid', 'unknown')}); nothing was started.")
                print(f"[FI] {message}", file=sys.stderr)
                raise QuestStillRunning(message)
            time.sleep(0.02)
        except OSError:
            break
    try:
        yield
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
            _unlink(path)


class QuestStillRunning(RuntimeError):
    """A start of a quest whose own record says another process is running it. Said in one plain line already
    (:func:`refuse_if_running`), so ``launch.py`` exits 1 without a traceback."""

    _fi_failure_shown = True


def running_elsewhere(quest_root: Path | str) -> dict[str, Any] | None:
    """The record of the other process that is running this quest now, or ``None`` (no record, an ended or stopped one,
    or this same process: a quest run again in the process that ran it goes on as before)."""
    try:
        record = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("ended") or not alive(record):
        return None
    if record.get("host") in (None, "", _host()) and int(record.get("pid") or 0) == os.getpid():
        return None
    return record


def refuse_if_running(quest_root: Path | str) -> None:
    """Stop, before anything of the quest is touched, when another process runs it: a second run would overwrite the
    first one's files. One plain line on stderr and :class:`QuestStillRunning` (exit 1). The one place this is decided,
    so every way of starting a quest (``--resume``, ``--from``, the web page, VS Code) is refused alike, whatever path
    the folder was reached by."""
    record = running_elsewhere(quest_root)
    if record is None:
        return
    import sys

    message = (f"Quest {Path(quest_root).name} is still running (process {record.get('pid')}, started "
               f"{_clock(record.get('started'))}); nothing was started.")
    print(f"[FI] {message}", file=sys.stderr)
    raise QuestStillRunning(message)


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


class RunMarker:
    """One session's marker for the quest at ``quest_root``: :meth:`start`, then :meth:`finish`."""

    def __init__(self, quest_root: Path | str, *, log: Any = None, beat_s: float = BEAT_S) -> None:
        self.quest_root = Path(quest_root)
        self._log = log if log is not None else logging.getLogger(f"frontier_insight.{self.quest_root.name}")
        self._beat_s = beat_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._record: dict[str, Any] = {}

    @property
    def path(self) -> Path:
        return self.quest_root / RECORD

    def _history(self, line: dict[str, Any]) -> None:
        with contextlib.suppress(OSError):
            with (self.quest_root / HISTORY).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"at": _clock(time.time()), **line}) + "\n")

    def start(self) -> dict[str, Any] | None:
        """Begin this session; refused (:class:`QuestStillRunning`) while another process runs the quest. Returns what
        the earlier session's record says when it was stopped from outside (its
        ``pid``, ``started``, ``seen_at``), else ``None``."""
        with _start_lock(self.quest_root):
            try:
                earlier = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                earlier = None
            found: dict[str, Any] | None = None
            if isinstance(earlier, dict) and not earlier.get("ended"):
                if running_elsewhere(self.quest_root) is not None:
                    refuse_if_running(self.quest_root)  # before this session writes anything
                else:
                    found = earlier
                    self._log.warning(
                        "[run] the earlier run of this quest (started %s) ended without recording an end; its last sign of "
                        "life was at %s. It was stopped from outside (a kill, a restart, or the system running out of "
                        "memory); this run goes on from the saved state", _clock(earlier.get("started")),
                        _clock(earlier.get("seen_at")))
                    self._history({"event": "found_stopped", "pid": earlier.get("pid"), "started": earlier.get("started"),
                                   "seen_at": earlier.get("seen_at")})
                    self._clear_leftovers()
            now = time.time()
            pid = os.getpid()
            self._record = {"pid": pid, "host": _host(), "started": _started_at(pid) or now, "seen_at": now, "ended": None}
            _write(self.path, self._record)
            self._history({"event": "started", "pid": pid})
        self._stop.clear()
        self._thread = threading.Thread(target=self._beat, name="fi-run-marker", daemon=True)
        self._thread.start()
        return found

    def _clear_leftovers(self) -> None:
        """The locks and temporary files the stopped session left in the shared cache: no process is left to finish them,
        and a later setting would wait on a lock for ever. A finished value stays (core/outside_run.unfinished_shared)."""
        from . import outside_run as _outside

        left: list[str] = []
        names = _outside.unfinished_shared(_outside._shared_names(self.quest_root))
        if names:
            gone = _outside._remove_files(self.quest_root, names, left)
            _outside.say_removed(self._log, gone, left, cause="the earlier run, stopped from outside,")

    def _beat(self) -> None:
        while not self._stop.wait(self._beat_s):
            self._record["seen_at"] = time.time()
            with contextlib.suppress(OSError):
                _write(self.path, self._record)

    def finish(self, how: str = "finished") -> None:
        """End this session: ``how`` is recorded (``finished``, ``stopped``, or what failed)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        if not self._record:
            return
        self._record.update(seen_at=time.time(), ended=str(how)[:200] or "finished")
        with contextlib.suppress(OSError):
            _write(self.path, self._record)
        self._history({"event": "ended", "pid": self._record.get("pid"), "how": self._record["ended"]})
