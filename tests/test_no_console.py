"""A program a study starts (git for code/'s history, the quest's Python) starts even when the console of the process
that started FI is gone: a launcher whose shell was closed kept running, and every git and Python call it made failed to
start (3221225794) for the rest of the run."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="a console that goes away is a Windows matter")

ROOT = Path(__file__).resolve().parents[1]

_CHILD = r'''
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
go = Path(sys.argv[3])  # written by the test once this process's console host is stopped
while not go.exists():
    time.sleep(0.1)
from core import code_project, proc_tree
work = Path(sys.argv[2])
work.mkdir()
git = code_project._git(work, "init", "-q").returncode
py = proc_tree.run_quietly([sys.executable, "-c", "print(1)"], capture_output=True).returncode
print(f"{git} {py}", flush=True)
'''


def _stop_console_host(pid: int) -> tuple[list[str], str]:
    """The hosts of ``pid`` that were stopped, and what PowerShell said when it could not look for them or stop one."""
    query = ("Get-CimInstance Win32_Process -Filter \"Name='conhost.exe'\" | Where-Object { $_.ParentProcessId -eq %d } "
             "| ForEach-Object { $h = $_.ProcessId; Stop-Process -Id $h -Force -ErrorAction Stop; "
             "Wait-Process -Id $h -Timeout 10 -ErrorAction SilentlyContinue; "
             "if (-not (Get-Process -Id $h -ErrorAction SilentlyContinue)) { $h } }" % pid)  # only a host that is gone
    done = subprocess.run(["powershell", "-NoProfile", "-Command", query], capture_output=True, text=True, timeout=60,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    return done.stdout.split(), done.stderr.strip()


@pytest.mark.skipif(shutil.which("git") is None or shutil.which("powershell") is None, reason="needs git and powershell")
def test_git_and_python_start_after_the_launchers_console_is_gone(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", _CHILD, str(ROOT), str(tmp_path / "work"), str(tmp_path / "go")],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        stopped, said = [], ""
        for _ in range(50):  # the host appears a moment after the process
            stopped, said = _stop_console_host(child.pid)
            if stopped:
                break
            time.sleep(0.2)
        (tmp_path / "go").write_text("", encoding="utf-8")
        out, err = child.communicate(timeout=120)
    finally:
        if child.poll() is None:
            child.kill()
    assert stopped, "the test could not take the console away, so it shows nothing: " + (said or "no host found")
    # before: git gave 3221225794 (0xC0000142: the program could not start), and so did a plain Python start
    assert out.strip() == "0 0", (out, err[-2000:])
    assert (tmp_path / "work" / ".git").is_dir()
