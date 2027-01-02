"""A sign that FI runs a study's code now, which every FI process on this computer can see.

FI times the code it runs: the tries that say how long the study will take, a speed-up against the code before it, the run
whose time the paper gives. A picture rendered beside such a run makes it slower: a run of 9 s took 16 s beside a render on
the graphics chip, and 10 s beside one that stood still (three each, one computer). So whoever renders
(``core/drawing/host.py``) asks :func:`being_timed` and stands still; the run never waits for anything. The sign counts for
the first :data:`LEFT_ALONE_S` seconds of a stretch of runs: a run of hours would hold the picture up for good, and the few
minutes a picture is rendered are little of its time.

A file in the temporary folder, since the one who renders may be another process (another study, or the agent that draws).
Only a study that asks for a picture puts it up: every other one writes nothing (``Runs(False)``, the default of an executor).
Nothing here raises or waits: without the sign a render goes on beside the run."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from types import TracebackType

#: How long a stretch of runs is left alone (seconds from its first run).
LEFT_ALONE_S = 120.0
#: Runs with less than this between them are one stretch (seconds).
GAP_S = 10.0
#: A sign older than this was left by an FI that was stopped; whoever reads it takes it away.
_OLD_S = 86400.0
#: A time further ahead than this (seconds) was written before the computer's clock was set back: it says nothing about now.
_AHEAD_S = 5.0


def _folder() -> Path:
    return Path(tempfile.gettempdir()) / "fi_study_runs"


class Runs:
    """The runs of one study: ``with runs:`` around each of them, also several at once. ``seen`` false: no sign is put up."""

    def __init__(self, seen: bool = True) -> None:
        self._seen = seen
        self._file = _folder() / f"{os.getpid()}-{uuid.uuid4().hex}.json"
        self._going = 0
        self._since = self._ended = 0.0

    def __enter__(self) -> "Runs":
        now = time.time()
        if not self._going and not -_AHEAD_S <= now - self._ended <= GAP_S:
            self._since = now
        self._going += 1
        if self._going == 1:
            self._write(None)
        return self

    def __exit__(self, kind: type[BaseException] | None, exc: BaseException | None, trace: TracebackType | None) -> None:
        self._going -= 1
        if not self._going:
            self._ended = time.time()
            self._write(self._ended)

    def _write(self, ended: float | None) -> None:
        if not self._seen:
            return
        with contextlib.suppress(OSError):
            if not -_AHEAD_S <= time.time() - self._since <= LEFT_ALONE_S + GAP_S:  # the clock was set back, or the stretch is past the time it is left alone
                self._file.unlink(missing_ok=True)
                return
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(json.dumps({"since": self._since, "ended": ended}), encoding="utf-8")


def being_timed() -> bool:
    """Whether some FI on this computer runs a study's code that is to be left alone now."""
    now, busy = time.time(), False
    with contextlib.suppress(OSError):
        for file in _folder().glob("*.json"):
            try:
                sign = json.loads(file.read_text(encoding="utf-8"))
                since, ended = float(sign["since"]), sign["ended"]
            except (OSError, ValueError, KeyError, TypeError):
                continue  # being written or taken away at this moment
            if -_AHEAD_S <= now - since < LEFT_ALONE_S and (ended is None or now - float(ended) < GAP_S):
                busy = True
            elif now - since < -_AHEAD_S or now - since > (_OLD_S if ended is None else LEFT_ALONE_S + GAP_S):
                with contextlib.suppress(OSError):
                    file.unlink(missing_ok=True)
    return busy


__all__ = ["GAP_S", "LEFT_ALONE_S", "Runs", "being_timed"]
