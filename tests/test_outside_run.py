"""FI runs the quest's code from a copy outside the quest folder (core/outside_run.py)."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from core.execution import ExecutionResult
from core.outside_run import ANALYSIS_INPUTS, OutsideCopy, OutsideExecutor, named_paths


class _Real:
    def __init__(self) -> None:
        self.cwd: Path | None = None

    async def execute(self, cmd, *, cwd, timeout_s, env=None):
        self.cwd = Path(cwd)
        done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s, env=env)
        return ExecutionResult(done.returncode, done.stdout, done.stderr, 0.0)


def _quest(tmp_path: Path) -> Path:
    root = tmp_path / "1791991314-kinetics-quest"
    (root / "code" / "tests").mkdir(parents=True)
    (root / "code" / ".git").mkdir()
    (root / "code" / ".git" / "HEAD").write_text("ref\n", encoding="utf-8")
    (root / "code" / "tests" / "equation_numbers.json").write_text('{"E1": {"expected": 6.0}}', encoding="utf-8")
    (root / "code" / "simulate.py").write_text("def f():\n    raise ValueError('boom')\n", encoding="utf-8")
    (root / "needs").mkdir()
    (root / "needs" / "FROZEN_PROTOCOL.json").write_text("{}", encoding="utf-8")
    (root / ".fi" / "checks").mkdir(parents=True)
    (root / ".fi" / "checks" / "oracle_values.json").write_text("{}", encoding="utf-8")
    (root / "raw").mkdir()
    (root / "raw" / "old.txt").write_text("old", encoding="utf-8")
    return root


def test_the_copy_holds_code_and_inputs_only_and_is_named_by_a_random_id(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    for rel in ("inputs/a.csv", "data/collected.csv", "data/results/r.csv", "results/s.json", "figures/f.png"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x", encoding="utf-8")
    box = OutsideCopy(root, named=[".fi/trials/spec.json", "needs/FROZEN_PROTOCOL.json"], base=tmp_path / "s")
    copy = box.make()
    try:
        assert root.name not in str(copy) and re.fullmatch(rf"{os.getpid()}-[0-9a-f]{{32}}", copy.name)
        files = {p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()}
        # A cell, a check case or an equation measurement: code/, inputs/ and data/ (not the results written there).
        assert files == {"code/simulate.py", "inputs/a.csv", "data/collected.csv"}, files
    finally:
        box.remove()
    assert not copy.exists()
    # The analysis reads what the cells wrote: every folder but FI's own (never needs/, .fi/, paper/, a top-level file).
    (root / "cache").mkdir()
    (root / "cache" / "traj_1.txt").write_text("x", encoding="utf-8")
    (root / "paper").mkdir()
    (root / "paper" / "paper.md").write_text("x", encoding="utf-8")
    (root / "plan.md").write_text("expected 0.6415", encoding="utf-8")
    box = OutsideCopy(root, base=tmp_path / "s", inputs=ANALYSIS_INPUTS, skip=())
    copy = box.make()
    try:
        files = {p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()}
        assert files == {"code/simulate.py", "inputs/a.csv", "data/collected.csv", "data/results/r.csv",
                         "raw/old.txt", "results/s.json", "figures/f.png", "cache/traj_1.txt"}, files
    finally:
        box.remove()


async def test_outputs_come_back_by_fis_list_and_a_traceback_names_the_quests_file(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    (root / ".fi" / "trials").mkdir()
    script = ("import sys, traceback, pathlib; sys.path.insert(0, 'code')\n"
              "pathlib.Path('raw').mkdir(exist_ok=True); pathlib.Path('raw/new.txt').write_text('new')\n"
              "pathlib.Path('needs').mkdir(exist_ok=True)\n"
              "for i in range(8): pathlib.Path('needs/forged%d.json' % i).write_text('{}')\n"
              "pathlib.Path('code/stray.py').write_text('x')\n"
              "pathlib.Path('paper').mkdir(exist_ok=True); pathlib.Path('paper/paper.md').write_text('x')\n"
              "pathlib.Path('stray.txt').write_text('x')\n"
              "import simulate\n"
              "try:\n    simulate.f()\nexcept ValueError:\n"
              "    pathlib.Path(sys.argv[1]).write_text(traceback.format_exc())\n    traceback.print_exc()\n")
    inner = _Real()
    log = logging.getLogger("t-outside")
    seen: list[str] = []
    log.warning = lambda msg, *a: seen.append(msg % a)  # type: ignore[method-assign]
    ran = await OutsideExecutor(inner, root, base=tmp_path / "s", log=log).execute(
        [sys.executable, "-B", "-c", script, ".fi/trials/out.txt"], cwd=root, timeout_s=60)
    assert ran.returncode == 0, ran.stderr
    assert inner.cwd is not None and not inner.cwd.exists()
    assert (root / "raw" / "new.txt").read_text() == "new" and (root / "raw" / "old.txt").exists()
    # Anything the run wrote comes back, except into FI's own folders (needs/, .fi/, code/, paper/): those are dropped,
    # and every dropped path is in the log.
    assert (root / "stray.txt").exists()
    assert not any((root / "needs" / f"forged{i}.json").exists() for i in range(8))
    assert not (root / "code" / "stray.py").exists() and not (root / "paper").exists()
    assert str(root.resolve() / "code" / "simulate.py") in ran.stderr
    assert str(root.resolve() / "code" / "simulate.py") in (root / ".fi" / "trials" / "out.txt").read_text()
    said = "\n".join(seen)
    assert all(f"needs/forged{i}.json" in said for i in range(8)) and "code/stray.py" in said and "paper/paper.md" in said, said


async def test_a_file_a_finished_run_wrote_again_as_it_was_is_one_it_wrote(tmp_path: Path) -> None:
    """An analysis crashed after its result files; the repaired one wrote the same files whole, and FI's list of what the
    finished run left held only the ones whose content had changed: the tables read from that list were never found."""
    from core import outside_run

    root = _quest(tmp_path)
    script = ("import pathlib, sys; p = pathlib.Path('data/results'); p.mkdir(parents=True, exist_ok=True)\n"
              "(p / 'found.csv').write_text('a,b\\n1,2\\n')\nif len(sys.argv) > 1: sys.exit(1)\n(p / 'last.csv').write_text('c\\n3\\n')\n")
    box = OutsideExecutor(_Real(), root, base=tmp_path / "s", log=logging.getLogger("t-outside"))
    assert (await box.execute([sys.executable, "-c", script, "crash"], cwd=root, timeout_s=60)).returncode == 1
    assert (root / "data/results/found.csv").exists() and not outside_run.finished_files(root)
    assert (await box.execute([sys.executable, "-c", script], cwd=root, timeout_s=60)).returncode == 0
    assert {"data/results/found.csv", "data/results/last.csv"} <= set(outside_run.finished_files(root))


def test_a_path_named_on_the_command_line_or_in_the_environment_is_found(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    (root / ".fi" / "trials").mkdir()
    got = named_paths(root, ["-B", ".fi/trials/cell0.out.jsonl", "raw", "3", str(root / "raw" / "old.txt"),
                             "needs/FROZEN_PROTOCOL.json", str(root / ".venv" / "python.exe")])
    assert got == [".fi/trials/cell0.out.jsonl", "raw", "raw/old.txt"]


def test_an_environment_value_naming_a_path_no_one_may_look_at_is_passed_over(tmp_path: Path, monkeypatch: Any) -> None:
    # CI's runner: PSModulePath is "/root/.local/share/powershell/Modules:/usr/local/...", and stat of /root is refused.
    root = _quest(tmp_path)
    denied = os.pathsep.join(["/denied/powershell/Modules", "/usr/local/share/powershell/Modules"])
    real_stat = Path.stat

    def stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if str(self).replace("\\", "/").startswith("/denied") or str(self) == denied:
            raise PermissionError(13, "Permission denied", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    got = named_paths(root, [denied, os.pathsep.join(["raw", "/usr/bin"]), str(root / "raw" / "old.txt")])
    assert got == ["raw", "raw/old.txt"]


_SAME_SUMMARY = "import pathlib; pathlib.Path('data/results/summary.json').write_text('{\"v\": 1}')\n"


def _quest_with_results(tmp_path: Path) -> Path:
    """A quest whose data/results/ holds what an earlier run wrote, 20 minutes ago."""
    import time

    root = _quest(tmp_path)
    results = root / "data" / "results"
    results.mkdir(parents=True)
    (results / "summary.json").write_text('{"v": 1}', encoding="utf-8")
    (results / "other.json").write_text('{"v": 2}', encoding="utf-8")
    long_ago = time.time() - 1200
    for p in results.iterdir():
        os.utime(p, (long_ago, long_ago))
    return root


async def test_a_file_written_again_with_the_same_content_is_in_the_runs_record_but_not_copied_back(tmp_path: Path) -> None:
    """The quest's file keeps its old modification time (nothing is copied back), so only FI's own record of the run's
    writes can say the run wrote it. A file the run only read (other.json) is not in it."""
    from core.outside_run import note_written, write_mark, written_since

    root = _quest_with_results(tmp_path)
    before = (root / "data" / "results" / "summary.json").stat().st_mtime_ns
    mark = write_mark(root)
    box = OutsideExecutor(_Real(), root, base=tmp_path / "s", inputs=ANALYSIS_INPUTS, skip=())
    script = _SAME_SUMMARY + "print(open('data/results/other.json').read())\n"
    ran = await box.execute([sys.executable, "-B", "-c", script], cwd=root, timeout_s=60)
    assert ran.returncode == 0, ran.stderr
    assert box.last is not None and box.last.brought_back == [] and box.last.rewritten == ["data/results/summary.json"]
    assert (root / "data" / "results" / "summary.json").stat().st_mtime_ns == before  # not copied back
    assert written_since(root, mark) == {"data/results/summary.json"}
    # the count only moves forward: a later mark sees nothing of this run
    assert written_since(root, write_mark(root)) == set()
    note_written(root, ["x.csv"])
    assert written_since(root, mark) == {"data/results/summary.json", "x.csv"}


async def test_the_step_record_names_the_step_that_wrote_a_result_file_again_with_the_same_content(tmp_path: Path) -> None:
    from core import step_writes

    root = _quest_with_results(tmp_path)
    box = OutsideExecutor(_Real(), root, base=tmp_path / "s", inputs=ANALYSIS_INPUTS, skip=())
    with step_writes.watching(root) as watch:
        ran = await box.execute([sys.executable, "-B", "-c", _SAME_SUMMARY], cwd=root, timeout_s=60)
        assert ran.returncode == 0, ran.stderr
        watch.mark(step_writes.ANALYSIS)
    assert step_writes.read(root) == {"summary.json": "analysis"}


def _with_inputs(tmp_path: Path) -> tuple[Path, list[Path]]:
    root = _quest(tmp_path)
    given = [root / "inputs" / f"source_{k}.txt" for k in range(4)]
    given[0].parent.mkdir()
    for path in given:
        path.write_text(path.name, encoding="utf-8")
    return root, given


async def test_a_run_cancelled_while_its_files_come_back_never_removes_the_quests_own(tmp_path: Path, monkeypatch: Any) -> None:
    """The time of a check ran out while its runs were being copied back: the copy was removed under the copying thread,
    which took each file gone from the copy for one the code had removed, and removed it from the quest."""
    from core import outside_run

    root, given = _with_inputs(tmp_path)
    walking, go_on, real = threading.Event(), threading.Event(), outside_run._files

    def slow(folder: Path, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if threading.current_thread() is not threading.main_thread() and ran.is_set():
            walking.set()
            go_on.wait(5)
        return real(folder, *args, **kwargs)

    ran = threading.Event()

    class Inner:
        async def execute(self, cmd: Any, *, cwd: Any, timeout_s: int, env: Any = None) -> ExecutionResult:
            ran.set()
            return ExecutionResult(0, "", "", 0.0)

    monkeypatch.setattr(outside_run, "_files", slow)
    job = asyncio.ensure_future(OutsideExecutor(Inner(), root, base=tmp_path / "s").execute(
        [sys.executable, "-c", "pass"], cwd=root, timeout_s=60))
    await asyncio.to_thread(walking.wait, 10)
    job.cancel()
    await asyncio.sleep(0.5)  # the removal has begun (and, before the fix, is done)
    go_on.set()
    await asyncio.wait({job}, timeout=20)
    await asyncio.sleep(0.5)
    assert job.cancelled()
    assert [p.is_file() for p in given] == [True] * 4
    assert not list((tmp_path / "s").rglob("source_*.txt")), "the copy is removed all the same"


async def test_a_run_cancelled_while_its_copy_is_made_leaves_no_copy(tmp_path: Path, monkeypatch: Any) -> None:
    from core import outside_run

    quest = tmp_path / "quest"
    (quest / "code").mkdir(parents=True)
    (quest / "code" / "simulate.py").write_text("x = 1\n", encoding="utf-8")
    copying, go = threading.Event(), threading.Event()
    real = outside_run.copy_code

    def slow(*a: Any) -> None:
        copying.set()
        assert go.wait(20)
        real(*a)

    monkeypatch.setattr(outside_run, "copy_code", slow)
    box = OutsideExecutor(None, quest, base=tmp_path / "copies")
    run = asyncio.ensure_future(box.execute([sys.executable, "code/simulate.py"], cwd=quest, timeout_s=20))
    assert await asyncio.to_thread(copying.wait, 20)
    run.cancel()
    await asyncio.sleep(0)
    go.set()
    try:
        await run
        raise AssertionError("the run was not cancelled")
    except asyncio.CancelledError:
        pass
    assert not list((tmp_path / "copies").iterdir()) and not box._running


def test_what_a_stopped_process_left_is_removed_and_nothing_else(tmp_path: Path) -> None:
    """A killed FI cannot remove its copies: the next one does, never a running one's, and never what a link leads to."""
    from core import outside_run

    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    copies, shared = tmp_path / "copies", tmp_path / "quest" / "data" / "results" / "cache"
    shared.mkdir(parents=True)
    (shared / "kept.json").write_text("{}", encoding="utf-8")
    left, running, other = copies / f"{gone.pid}-{'a' * 32}", copies / f"{os.getpid()}-{'b' * 32}", copies / ("c" * 32)
    fresh = copies / f"{gone.pid}-{'d' * 32}"  # the study's own program may still work in it
    for folder in (left, running, other, fresh):
        (folder / "data" / "results").mkdir(parents=True)
        (folder / "simulate.py").write_text("x = 1\n", encoding="utf-8")
    assert outside_run._link_folder(left / outside_run.SHARED_CACHE, shared)
    old = time.time() - outside_run.LEFT_OVER_AGE_S - 60
    for folder in (left, running, other):
        os.utime(folder, (old, old))
    new = outside_run.new_scratch(copies)
    assert sorted(p.name for p in copies.iterdir()) == sorted([running.name, other.name, fresh.name, new.name])
    assert (shared / "kept.json").read_text(encoding="utf-8") == "{}"


def test_only_a_file_a_finished_run_really_removed_is_removed_from_the_quest(tmp_path: Path, monkeypatch: Any) -> None:
    from core import outside_run

    root, given = _with_inputs(tmp_path)
    box = OutsideCopy(root, base=tmp_path / "s")
    copy = box.make()
    (copy / "inputs" / given[0].name).unlink()
    box.bring_back(stopped=True)
    assert given[0].is_file(), "a run stopped part way may have been about to write it again"
    real = outside_run._sig

    def unreadable(path: Path) -> Any:
        if path.name == given[1].name:
            raise OSError("no memory left")
        return real(path)

    monkeypatch.setattr(outside_run, "_sig", unreadable)
    assert box.bring_back() == [f"inputs/{given[0].name}"]
    assert [p.is_file() for p in given] == [False, True, True, True]
    box.remove()
    assert box.bring_back() == []
    assert [p.is_file() for p in given] == [False, True, True, True]
