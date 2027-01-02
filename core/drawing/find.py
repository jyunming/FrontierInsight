"""Finds Blender 5 or newer for the drawing of the studied object, and says in one plain sentence why there is none.

Used by the drawing and by ``fi --doctor``. Nothing here raises: a program that is missing, too old, does not answer or
fails counts as "not found". Blender is asked for its version only (``blender --version``), with a time limit, in a
process tree that is stopped as a whole, with no secret of FI's environment."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from core.execution import scrub_secrets
from core.proc_tree import ProcessTree

MIN_MAJOR = 5
VERSION_S = 20  # seconds Blender has to say its version
_REPO_ROOT = Path(__file__).resolve().parents[2]


_NAME = "blender.exe" if sys.platform == "win32" else "blender"


def _newest_first(paths: list[str]) -> list[Path]:
    """Install folders such as ``Blender 4.2`` and ``Blender 5.3``, the highest version first."""
    def key(p: str) -> tuple[int, ...]:
        return tuple(int(n) for n in re.findall(r"\d+", Path(p).parent.name)) or (0,)
    return [Path(p) for p in sorted(paths, key=key, reverse=True)]


def candidates() -> list[Path]:
    """Where a Blender may be, in the order it is tried: PATH, FI's own tools folder, the usual install folders."""
    found: list[Path] = []
    on_path = shutil.which("blender")
    if on_path:
        found.append(Path(on_path))
    found += _newest_first(glob.glob(str(_REPO_ROOT / "tools" / "blender*" / _NAME)))
    if sys.platform == "win32":
        for base in dict.fromkeys([os.environ.get("ProgramFiles", ""), "C:/Program Files"]):
            if base:
                found += _newest_first(glob.glob(str(Path(base) / "Blender Foundation" / "Blender *" / "blender.exe")))
    else:
        found += _newest_first(glob.glob("/opt/blender*/blender"))
        found += _newest_first(glob.glob(os.path.expanduser("~/blender*/blender")))
        found.append(Path("/snap/bin/blender"))
    return [Path(p) for p in dict.fromkeys(str(p) for p in found) if Path(p).is_file()]


def version_of(path: str | Path, limit: float = VERSION_S, stop: threading.Event | None = None) -> str | None:
    """The version Blender says (``"5.3.0"``), or ``None`` when it does not start, does not answer within ``limit``
    seconds or before ``stop`` is set (then it and what it started are stopped) or says nothing that reads as a version."""
    try:
        with ProcessTree([str(path), "--version"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         encoding="utf-8", errors="replace", env=scrub_secrets()) as tree:
            end, out = time.monotonic() + limit, None
            while out is None:
                try:
                    out = tree.proc.communicate(timeout=max(.01, min(end - time.monotonic(), .5)))[0]
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= end or (stop is not None and stop.is_set()):
                        tree.kill()
                        tree.proc.communicate()
                        return None
    except Exception:  # noqa: BLE001 - "not found" is the answer for anything that goes wrong
        return None
    m = re.search(r"Blender\s+(\d+(?:\.\d+)*)", out or "")
    return m[1] if m else None


def blender_status(limit: float = VERSION_S, stop: threading.Event | None = None) -> tuple[tuple[Path, str] | None, str]:
    """``((path, version), "")`` for the first Blender of version 5 or newer, else ``(None, one plain sentence)``."""
    try:
        old: list[str] = []
        silent: list[str] = []
        for path in candidates():
            version = version_of(path, limit, stop)
            if version is None:
                silent.append(str(path))
            elif int(version.split(".")[0]) >= MIN_MAJOR:
                return (path, version), ""
            else:
                old.append(f"{version} ({path})")
        if old:
            return None, f"Blender {old[0]} was found, but the drawing needs version {MIN_MAJOR} or newer."
        if silent:
            return None, f"{silent[0]} did not say which Blender version it is within {limit:g} s."
        return None, f"Blender {MIN_MAJOR} or newer is not installed (looked on PATH and in the usual install folders)."
    except Exception as exc:  # noqa: BLE001 - never raises
        return None, f"Blender could not be looked for ({exc})."


def find_blender(limit: float = VERSION_S) -> tuple[Path, str] | None:
    """``(path, version)`` of Blender 5 or newer, or ``None``."""
    return blender_status(limit)[0]
