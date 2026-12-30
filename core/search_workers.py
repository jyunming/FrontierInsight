"""The designs of a search, evaluated in processes that stay open.

A search asks for hundreds to thousands of designs. Each one ran in a process of its own: the interpreter started, the
libraries were imported and the simulation was loaded again for every design. In seven stored searches that took 97 to 99%
of the search's time (a design of 0.1 s was counted at 4 to 23 s), so the search ended after a few of the comparisons its
plan asked for. Here a process loads the simulation once and is then given one design after another
(:class:`SearchWorkers`), each with its own cell and the seeds it would have had alone.

A process that stays open can carry something over from one design to the next (a counter, a generator that is not seeded,
a cache that is changed). So FI first evaluates a few designs both ways (:func:`measure`) and shares processes only when
every result is the same. While the search runs, the last design of every process is evaluated again as the first one of
the process that takes its place (nothing went before it there): when the two differ, ``wrong`` says so, and the search
is made again with a process for each design. A design that fails after others in its process is evaluated again as the
first of a new one before it counts as failed. A number that differs between two runs of a design on its own as well (the
run's own time) is not compared."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

from . import cost_model as _cost_model
from . import execution as _execution
from . import in_run as _in_run
from . import outside_run as _outside
from . import trial_runner as _trials

#: Where FI writes the worker (the grouped harness of the trials, given its members one at a time).
HARNESS_PATH = Path(".fi") / "search_worker.py"
#: What :func:`measure` found, beside the search's other files.
RECORD = Path(".fi") / "optimisation" / "workers.json"
#: A search of fewer evaluations is not worth the designs evaluated twice to compare the two ways.
SHARE_FROM = 100
#: The designs evaluated both ways before processes are shared.
COMPARED = 4
#: The designs one process evaluates, at least, before a new one takes its place (what a simulation keeps in memory ends
#: with it, and its last design is evaluated again).
DESIGNS_PER_PROCESS = 100
#: And the time it evaluates them, at least, in times of what its start took: of a design that takes 0.02 s, a hundred are
#: done in half the time the next process needs to start, and the search would wait for starts most of its time.
STARTS_WORTH = 20.0
#: Seconds a process may still use for a design whose time is over, before FI ends it (and with it what it wrote).
GRACE_S = 10.0
#: Seconds a process with nothing to do waits for its next design (it ends by itself when FI is gone).
IDLE_S = 300

_JOBS_SOURCE = f'''
def _fi_jobs(inbox, out, nonce):
    """The designs FI puts into ``inbox``, one after another, until it says there are no more."""
    import os
    out.write(json.dumps({{"nonce": nonce, "ready": True}}) + "\\n")
    out.flush()
    n, since = 0, time.perf_counter()
    while True:
        path = os.path.join(inbox, "job%d.json" % n)
        job = None
        try:
            with open(path, encoding="utf-8") as f:
                job = json.load(f)
        except (OSError, ValueError):
            pass
        if job is not None:
            try:
                os.remove(path)
            except OSError:
                pass
            n += 1
            yield job
            since = time.perf_counter()
        elif os.path.exists(os.path.join(inbox, "end")) or time.perf_counter() - since > {IDLE_S}:
            return
        else:
            time.sleep(0.002)
'''


def _worker_source() -> str:
    def swap(text: str, old: str, new: str) -> str:
        if text.count(old) != 1:
            raise ValueError("the harness text changed: the search's worker cannot be derived from it")
        return text.replace(old, new)

    text = swap(_trials.GROUP_HARNESS_SOURCE, '    members = spec.pop("members", None) or []\n',
                '    members = spec.pop("members", None) or []\n    inbox = spec.pop("inbox")\n')
    text = swap(text, "    for member in (members or [None]):\n", "    for member in _fi_jobs(inbox, out, nonce):\n")
    return swap(text, "\ndef main():\n", _JOBS_SOURCE + "\ndef main():\n")


HARNESS_SOURCE = _worker_source()


def job_of(cell: dict[str, Any], *, entry: str, runs: int, base_seed: int, seed_key: str = "",
           in_each_run: dict[str, list[Any]] | None = None, first: int = 0) -> dict[str, Any]:
    """What a harness is given for one design: its cell, the seeds of its runs and a name of its own (``nonce``)."""
    inside = {str(k): list(v) for k, v in (in_each_run or {}).items()}
    return {"cell": {**cell, **inside}, "levels": _in_run.levels_json(_in_run.level_cells(inside)),
            "trials": [{"trial": t, "seed": None if entry == "run_cell"
                        else _trials.trial_seed(base_seed, seed_key, max(0, first) + t)}
                       for t in range(1 if entry == "run_cell" else max(1, runs))],
            "nonce": os.urandom(12).hex()}


def _close(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=0.0)
    return a == b


def differing(a: dict[str, Any], b: dict[str, Any]) -> set[str]:
    """The names two answers of one design do not agree on, in their means or in any one run (``failed``: only one of them
    has results)."""
    if ("values" in a) != ("values" in b):
        return {"failed"}
    runs, others = a.get("trials") or [], b.get("trials") or []
    if len(runs) != len(others):
        return {"the number of runs"}
    names: set[str] = set()
    for x, y in ((a.get("values") or {}, b.get("values") or {}), *zip(runs, others)):
        names |= {str(k) for k in {*x, *y} if k not in x or k not in y or not _close(x[k], y[k])}
    return names


#: The last design with results of a process: its cell, its answer, the name its seeds are drawn from, the process.
Last = tuple[dict[str, Any], dict[str, Any], str, str]


class _Worker:
    def __init__(self, number: int, inbox: Path) -> None:
        self.number, self.inbox, self.out = number, inbox, inbox / "out.jsonl"
        self.given = 0  # the designs put into its inbox
        self.nonce = os.urandom(12).hex()
        self.task: asyncio.Task[Any] | None = None
        self.started = time.monotonic()
        self.start_s = 0.0
        self.busy_s = 0.0  # the time its designs took
        self.last: Last | None = None  # its last design with results
        self._at, self._part = 0, b""

    @property
    def ended(self) -> bool:
        return self.task is None or self.task.done()

    @property
    def replaced(self) -> bool:
        """Whether a new process is to take its place: it has done its designs, and enough of them to be worth its start."""
        return self.given >= DESIGNS_PER_PROCESS and self.busy_s >= STARTS_WORTH * self.start_s

    def new_rows(self) -> list[dict[str, Any]]:
        """The whole lines written since the last call."""
        try:
            with self.out.open("rb") as fh:
                fh.seek(self._at)
                data = fh.read()
        except OSError:
            return []
        self._at += len(data)
        *lines, self._part = (self._part + data).split(b"\n")
        rows = []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows


class SearchWorkers:
    """Up to ``at_once`` processes that evaluate one design after another. :meth:`evaluate` answers as
    ``core.optimise._evaluate`` does; :meth:`close` ends the processes. ``unsteady``: the names not compared. Every process,
    one for a single design among them, runs in a place of ``gate``, so the computer's memory holds them all.
    ``keep(row)``: writes down which designs are still to be evaluated again (:func:`unchecked` reads them back from the
    rows), so a search that is stopped and goes on checks the processes it had (``to_check``)."""

    def __init__(self, executor: Any, python: Any, quest_root: Path, module: str, entry: str, *, at_once: int, runs: int,
                 base_seed: int, env: dict[str, str] | None, thresholds: dict[str, Any] | None, gate: Any = None,
                 in_each_run: dict[str, list[Any]] | None = None, reads: list[dict[str, Any]] | None = None,
                 errors: Any = (), unsteady: Any = (), limit_s: float = 86400.0, beside: int = 0, log: Any = None,
                 keep: Any = None, to_check: Any = ()) -> None:
        self.executor, self.python, self.quest_root = executor, python, Path(quest_root)
        self.module, self.entry, self.at_once = module, entry, max(1, int(at_once))
        self.runs, self.base_seed, self.thresholds = runs, base_seed, dict(thresholds or {})
        self.in_each_run, self.reads, self.errors = in_each_run, reads, tuple(errors or ())
        self.unsteady = set(unsteady or ())
        self.limit_s = limit_s
        self.log = log or logging.getLogger(__name__)
        # (``beside``: how many run at the same time in the study these are measured for, when that is more than here)
        self.env = _execution.threads_beside(env, max(self.at_once, beside), _execution.quest_cores(executor))
        self.gate = gate if gate is not None else _execution.SettingsGate(self.at_once, log=log)
        self.outside = _outside.OutsideExecutor(executor, self.quest_root, log=log)
        self.outside.meter = self.gate.note
        for rel, text in ((HARNESS_PATH, HARNESS_SOURCE), (_trials.HARNESS_PATH, _trials.HARNESS_SOURCE)):
            (self.quest_root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.quest_root / rel).write_text(text, encoding="utf-8")
        #: Why designs are evaluated in a process of their own after all (``""``: they are not).
        self.stopped = ""
        #: What differed when a process's last design was evaluated again: no result of a shared process is to be used.
        self.wrong = ""
        self.evaluated = 0
        self.start_s: list[float] = []  # how long each process took until its first design was done (what is paid once)
        self.design_s: list[float] = []  # how long each design after the first of its process took
        self._live: set[_Worker] = set()
        self._idle: list[_Worker] = []
        self._kept_free = 0  # places no new process takes: for a design on its own, or for the first design of a new process
        self._to_check: list[Last] = list(to_check)  # the last designs of processes that ended
        self._no_answer = 0  # of them, those whose second evaluation ended without an answer
        self._keep = keep if keep is not None else (lambda row: None)
        self._changed = asyncio.Event()
        self._work: set[asyncio.Task[Any]] = set()
        self._ending: set[asyncio.Task[Any]] = set()
        self._scratch: list[Path] = []
        self._number = 0

    @property
    def start_cost_s(self) -> float:
        """What a process took until its first design was done, as a rule (0 before one was)."""
        return statistics.median(self.start_s) if self.start_s else 0.0

    @property
    def not_checked(self) -> int:
        """The processes whose last design has not been compared with a second evaluation of it."""
        return len(self._to_check) + self._no_answer

    # -- the processes ------------------------------------------------------------------------------------------------

    def _spawn(self, work: Any, among: set[asyncio.Task[Any]]) -> asyncio.Task[Any]:
        task = asyncio.ensure_future(work)
        among.add(task)
        task.add_done_callback(among.discard)
        return task

    def _say_changed(self) -> None:
        """Wake every design that waits for a process: one is free, or there is room for a new one."""
        self._changed.set()
        self._changed = asyncio.Event()

    async def _run(self, worker: _Worker, spec: Path) -> Any:
        try:
            async with self.gate.slot():
                worker.started = time.monotonic()
                return await self.outside.execute(
                    [str(self.python), HARNESS_PATH.as_posix(), spec.relative_to(self.quest_root).as_posix(), str(worker.out)],
                    cwd=self.quest_root, timeout_s=max(1, math.ceil(self.limit_s)), env=self.env)
        finally:
            self._live.discard(worker)
            spec.unlink(missing_ok=True)
            self._say_changed()

    async def _started(self, worker: _Worker) -> bool:
        """Whether ``worker`` has loaded the simulation (else it ended before that)."""
        while True:
            ended = worker.ended
            rows = [r for r in worker.new_rows() if r.get("nonce") == worker.nonce]
            if any(r.get("ready") for r in rows):
                worker.start_s = time.monotonic() - worker.started
                return True
            if ended:
                return False
            await asyncio.sleep(0.05)

    async def _new(self, until: float, first: bool = False) -> _Worker | None:
        """A new process, once there is room for one (``None``: not by ``until``, or processes are not shared any more).
        The last design of a process that ended is evaluated in it again, unless ``first``: the caller's design must be the
        first one of the process (called as another process is ended: its place is kept for this one)."""
        self._kept_free += first
        try:
            while len(self._live) + self._kept_free - first >= self.at_once and not self.stopped:
                if not first and self._idle:
                    return self._idle.pop(0)
                changed, left = self._changed, until - time.monotonic()
                try:
                    await asyncio.wait_for(changed.wait(), max(0.0, left))
                except (asyncio.TimeoutError, TimeoutError):
                    return None
            if self.stopped:
                return None
            worker = self._start()
        finally:
            self._kept_free -= first
        starting = self._spawn(self._started(worker), self._work)
        while not starting.done():
            # (it may wait long for memory, while another process gets free)
            if self._idle and not first or time.monotonic() >= until:
                starting.add_done_callback(lambda t: None if t.cancelled() else self._give_back(worker))
                return self._idle.pop(0) if self._idle and not first else None
            change = asyncio.ensure_future(self._changed.wait())
            await asyncio.wait({starting, change}, timeout=max(0.0, until - time.monotonic()),
                               return_when=asyncio.FIRST_COMPLETED)
            change.cancel()
        if not starting.result():
            # It could not load the simulation, or was stopped: the designs are evaluated on their own, which says why.
            self._stop_sharing("a process that evaluates several designs ended before its first one")
            return None
        if self._to_check and not first:
            item = self._to_check.pop(0)
            again: dict[str, Any] = {"stop": "ended"}
            try:
                again = (await self._do(worker, item[0], item[2], until))[0]
            finally:
                if "stop" in again:
                    self._to_check.append(item)
            if "stop" in again:
                return None
            if self._differs(item, again):
                # The process ends first: its place is the one the design is evaluated on its own in.
                self._spawn(self._end(worker), self._ending)
                self._spawn(self._confirm(item, time.monotonic() + self.limit_s), self._work)
                return await self._new(until)
        return worker

    def _start(self) -> _Worker:
        self._number += 1
        worker = _Worker(self._number, _outside.new_scratch())
        self._scratch.append(worker.inbox)
        spec = self.quest_root / ".fi" / "optimisation" / f"worker{worker.number}.json"
        spec.parent.mkdir(parents=True, exist_ok=True)
        # The harness takes the settings of its first design from the spec; here every design comes through the inbox.
        spec.write_text(json.dumps({"module": self.module, "entry": self.entry, "cell": {}, "kind": "search", "trials": [],
                                    "nonce": worker.nonce, "inbox": str(worker.inbox), "thresholds": self.thresholds},
                                   default=str), encoding="utf-8")
        self._live.add(worker)
        worker.task = asyncio.ensure_future(self._run(worker, spec))
        return worker

    async def _take(self, until: float) -> _Worker | None:
        """A process with nothing to do, or a new one."""
        while not self.stopped and time.monotonic() < until:
            worker = self._idle.pop(0) if self._idle else await self._new(until)
            if worker is None:
                return None
            if not worker.ended:
                return worker
            self._leave(worker)
        return None

    def _leave(self, worker: _Worker) -> None:
        """``worker`` gets no more designs: its last one is to be evaluated again (when others went before it)."""
        if worker.last is not None and worker.given > 1:
            self._to_check.append(worker.last)
        worker.last = None

    def _give_back(self, worker: _Worker) -> None:
        if worker.ended or self.stopped or worker.replaced:
            self._spawn(self._end(worker), self._ending)
        else:
            self._idle.append(worker)
            self._say_changed()

    async def _end(self, worker: _Worker, wait_s: float = GRACE_S) -> None:
        """No more designs for ``worker``: it ends by itself, and what the simulation wrote comes back to the quest. One
        still busy after ``wait_s`` is stopped (then nothing it wrote comes back, as for any run FI stops)."""
        self._leave(worker)
        try:
            (worker.inbox / "end").touch()
        except OSError:
            pass
        if worker.task is not None and not worker.task.done():
            await asyncio.wait({worker.task}, timeout=wait_s)
            if not worker.task.done():
                worker.task.cancel()
            await asyncio.gather(worker.task, return_exceptions=True)
        shutil.rmtree(worker.inbox, ignore_errors=True)

    def _stop_sharing(self, why: str) -> None:
        if self.stopped:
            return
        self.stopped = why
        self.log.warning("[optimise] each design is evaluated in a process of its own from here on: %s", why)
        idle, self._idle = self._idle, []
        for worker in idle:
            self._give_back(worker)
        self._say_changed()

    # -- a design -----------------------------------------------------------------------------------------------------

    async def evaluate(self, cell: dict[str, Any], *, left_s: float, seed_key: str = "",
                       name: str = "eval") -> tuple[dict[str, Any], str, str]:
        """``(answer, stderr, load error)`` of one design. Cancelled (the search no longer wants it), the process finishes
        it and goes on with the next: ending the process would cost the search its start again."""
        return await asyncio.shield(self._spawn(self._evaluate(cell, left_s, seed_key, name), self._work))

    async def alone(self, cell: dict[str, Any], left_s: float, seed_key: str = "",
                    name: str = "eval") -> tuple[dict[str, Any], str, str]:
        """The same from a process of its own."""
        from .optimise import _evaluate

        until = time.monotonic() + left_s
        files = f"{name}_alone{os.urandom(4).hex()}"
        self._kept_free += 1
        try:
            while True:
                place = self.gate.slot()
                try:
                    async with asyncio.timeout(min(1.0, max(0.0, until - time.monotonic()))):
                        await place.__aenter__()
                    break
                except TimeoutError:
                    if time.monotonic() >= until:
                        return {"stop": "time"}, "", ""
                    if self._idle:  # a process with nothing to do holds the place, or the memory
                        self._spawn(self._end(self._idle.pop()), self._ending)
            try:
                return await _evaluate(
                    self.executor, self.python, self.quest_root, self.module, self.entry, cell, runs=self.runs,
                    base_seed=self.base_seed, timeout_s=max(1.0, until - time.monotonic()), env=self.env,
                    thresholds=self.thresholds, seed_key=seed_key, name=files, outside=self.outside,
                    in_each_run=self.in_each_run, reads=self.reads, errors=self.errors)
            finally:
                await place.__aexit__(None, None, None)
        finally:
            self._kept_free -= 1
            self._say_changed()
            for left_over in (f"{files}.json", f"{files}.out.jsonl"):
                (self.quest_root / ".fi" / "optimisation" / left_over).unlink(missing_ok=True)

    async def _rows(self, worker: _Worker, job: dict[str, Any], rows: list[dict[str, Any]], until: float) -> bool:
        """Add to ``rows`` what ``worker`` writes for ``job``; whether it is done with it (or has ended) by ``until``."""
        pause = 0.002
        while len(rows) < len(job["trials"]):
            ended = worker.ended
            rows += [r for r in worker.new_rows() if r.get("nonce") == job["nonce"]]
            if ended or len(rows) >= len(job["trials"]):
                return True
            if time.monotonic() >= until:
                return False
            await asyncio.sleep(pause)
            pause = min(0.05, pause * 1.2)
        return True

    async def _let_finish(self, worker: _Worker, job: dict[str, Any], rows: list[dict[str, Any]]) -> None:
        """A design whose time is over: its process may finish it (its answer is not used) and goes on with others."""
        if await self._rows(worker, job, rows, time.monotonic() + GRACE_S):
            self._give_back(worker)
        else:
            self._spawn(self._end(worker, 0.0), self._ending)

    async def _do(self, worker: _Worker, cell: dict[str, Any], seed_key: str, until: float) -> tuple[dict[str, Any], str, str]:
        """``cell`` evaluated by ``worker`` (a ``stop`` answer: not by ``until``, and the worker is not the caller's any
        more)."""
        from .optimise import answer_of

        job = job_of(cell, entry=self.entry, runs=self.runs, base_seed=self.base_seed, seed_key=seed_key,
                     in_each_run=self.in_each_run)
        rows: list[dict[str, Any]] = []
        began = time.perf_counter()  # not monotonic: on Windows that moves in steps of about 16 ms, and a quick design cost 0
        path = worker.inbox / f"job{worker.given}.json"
        part = path.with_suffix(".part")
        part.write_text(json.dumps(job, default=str), encoding="utf-8")
        os.replace(part, path)
        worker.given += 1
        done = await self._rows(worker, job, rows, until)
        elapsed = round(time.perf_counter() - began, 4)
        worker.busy_s += elapsed
        if not done:
            self._spawn(self._let_finish(worker, job, rows), self._work)
            return {"stop": "time", "elapsed_s": elapsed}, "", ""
        answer, load_error = answer_of(rows, job["trials"], elapsed_s=elapsed, errors=self.errors, reads=self.reads,
                                       returncode="of a process that evaluates several designs")
        if "values" in answer:
            if worker.given == 1:
                self.start_s.append(worker.start_s + elapsed)
            else:
                self.design_s.append(elapsed)
            worker.last = (cell, answer, seed_key, worker.nonce)
            if worker.given > 1:
                self._keep({"process": worker.nonce, "last": worker.last[:3]})
        return answer, "\n".join(str(w) for r in rows for w in r.get("warnings") or []), load_error

    async def _evaluate(self, cell: dict[str, Any], left_s: float, seed_key: str, name: str) -> tuple[dict[str, Any], str, str]:
        until = time.monotonic() + left_s
        worker = await self._take(until)
        got = await self._do(worker, cell, seed_key, until) if worker is not None else None
        if got is not None and worker.given > 1 and "failed" in got[0]:
            # Not blamed on the design yet: what the process evaluated before may be the reason.
            why = str(got[0]["failed"])
            self._spawn(self._end(worker), self._ending)
            worker = await self._new(until, first=True)
            got = await self._do(worker, cell, seed_key, until) if worker is not None else None
            if got is not None and "values" in got[0]:
                self._stop_sharing(f"a design failed in a process that had evaluated others ({why}) and not on its own")
                self._spawn(self._check(time.monotonic() + self.limit_s), self._work)
        if got is None:
            if not self.stopped:
                return {"stop": "time"}, "", ""
            return await self.alone(cell, until - time.monotonic(), seed_key, name)
        if "stop" not in got[0]:
            self.evaluated += 1
            self._give_back(worker)
        return got

    def _differs(self, item: Last, again: dict[str, Any]) -> bool:
        """Whether a second evaluation, one that was not stopped, gave another result. One whose process ended without an
        answer tells nothing: the first result is counted as not checked."""
        if again.get("process"):
            self._no_answer += 1
            return False
        if differing(item[1], again) - self.unsteady:
            return True
        self._keep({"process": item[3], "same": True})
        return False

    async def _check(self, until: float) -> None:
        """The last design of every process that ended, each evaluated again in a process of its own."""
        todo, self._to_check = self._to_check, []

        async def one(item: Last) -> None:
            again: dict[str, Any] = {"stop": "ended"}
            try:
                again = (await self.alone(item[0], until - time.monotonic(), item[2], "again"))[0]
            finally:
                if "stop" in again:
                    self._to_check.append(item)
            if "stop" not in again and self._differs(item, again):
                await self._confirm(item, until)

        await asyncio.gather(*(one(item) for item in todo))

    async def _confirm(self, item: Last, until: float) -> None:
        """A result that was not the same, evaluated twice more on its own: what differs between those two as well is a
        number that changes by itself, not something a process carried over."""
        cell, _answer, seed_key, _process = item
        pair: list[dict[str, Any]] = [{"stop": "ended"}]
        try:
            pair = [a for a, _e, _l in await asyncio.gather(*(
                self.alone(cell, until - time.monotonic(), seed_key, f"again{k}") for k in (1, 2)))]
        finally:
            if any("stop" in a for a in pair):
                self._to_check.append(item)
        if any("stop" in a for a in pair):
            return
        if all("values" in a for a in pair):
            self.unsteady |= differing(*pair)
        if self._differs(item, next((a for a in pair if a.get("process")), pair[0])) and not self.wrong:
            names = differing(item[1], pair[0]) - self.unsteady
            self.wrong = f"{', '.join(sorted(names)[:5])} differed when a design was evaluated on its own"
            self._stop_sharing(self.wrong)

    async def close(self, check_s: float = 0.0) -> None:
        """End the processes. In at most ``check_s`` seconds the last design of each is evaluated again on its own."""
        for work in list(self._work):
            work.cancel()
        await asyncio.gather(*list(self._work), return_exceptions=True)
        await asyncio.gather(*list(self._ending), *(self._end(w) for w in list(self._live)), return_exceptions=True)
        if check_s > 0 and self._to_check and not self.wrong:
            await self._check(time.monotonic() + check_s)
        await self.outside.settle()
        for left_over in self._scratch:
            shutil.rmtree(left_over, ignore_errors=True)


# -- before the search: may processes be shared, and what does a design cost then ----------------------------------------


def can_share(executor: Any, evaluations: int | None) -> bool:
    """Whether FI tries it: not in a container (it sees no folder but the one mounted into it), nor for a small search."""
    return not isinstance(executor, _execution.DockerExecutor) and int(evaluations or 0) >= SHARE_FROM


def key_of(block: dict[str, Any], simulate: Path | str, thresholds: dict[str, Any] | None = None) -> str:
    """What was found is found again by: the plan's search, the files the simulation may read, and its thresholds."""
    return f"{_cost_model.design_key(block, simulate)}|{json.dumps(thresholds or {}, sort_keys=True, default=str)}"


def _keep(quest_root: Path, key: str, record: dict[str, Any]) -> dict[str, Any]:
    path = Path(quest_root) / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**record, "key": key}, indent=1), encoding="utf-8")
    return record


def found(quest_root: Path, key: str) -> dict[str, Any] | None:
    """What :func:`measure` found for this search of the code as it is now (``None``: nothing)."""
    try:
        record = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("key") == key else None


def unchecked(rows: list[Any]) -> list[Last]:
    """From the rows a :class:`SearchWorkers` kept: the last design of every process that no second evaluation agreed with."""
    last: dict[str, Last] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("same"):
            last.pop(str(row.get("process")), None)
        elif isinstance(row, dict) and isinstance(row.get("last"), list) and len(row["last"]) == 3:
            cell, answer, seed_key = row["last"]
            last[str(row.get("process"))] = (cell, answer, seed_key, str(row.get("process")))
    return list(last.values())


def forbid(quest_root: Path, key: str, why: str) -> None:
    """A search found that a process carried something over: this one shares no process again."""
    _keep(quest_root, key, {"ok": False, "why": why})


async def measure(executor: Any, python: Any, quest_root: Path, module: str, entry: str, cells: list[dict[str, Any]], *,
                  key: str, objective: str, at_once: int, runs: int, base_seed: int, env: dict[str, str] | None,
                  thresholds: dict[str, Any] | None, in_each_run: dict[str, list[Any]] | None = None, errors: Any = (),
                  budget_s: float, log: Any = None) -> dict[str, Any]:
    """The designs ``cells`` evaluated each on its own and one after another in one process, and then ``at_once`` processes
    at the same time. ``{"ok", "why"}`` and, when processes may be shared, what a design costs then: ``alone_s`` (one process),
    ``together_s`` (beside the others), ``start_s`` (until a process has done its first design); ``own_process_s`` is what a
    design in a process of its own took. Kept in the quest (:data:`RECORD`) for the search ``key`` (:func:`key_of`)."""
    until = time.monotonic() + max(0.0, budget_s)
    cells = cells[:COMPARED]
    log = log or logging.getLogger(__name__)
    kwargs: dict[str, Any] = dict(runs=runs, base_seed=base_seed, env=env, thresholds=thresholds, in_each_run=in_each_run,
                                  errors=errors, limit_s=budget_s + 60, gate=_execution.SettingsGate(max(1, at_once), log=log),
                                  log=log)

    def kept(**what: Any) -> dict[str, Any]:
        log.info("[optimise] %s", (
            f"a process evaluates one design after another: the {len(cells)} designs FI evaluated both ways gave the same "
            f"results, and a design takes {what['together_s']:.2g} s, not {what['own_process_s']:.2g} s") if what["ok"]
            else f"each design is evaluated in a process of its own: {what['why']}")
        return what if what.get("why") == no_time else _keep(quest_root, key, what)  # (tried again when there is time)

    no_time = "there was no time to compare the two ways"
    if len(cells) < 2:
        return kept(ok=False, why="there is one design")
    one = SearchWorkers(executor, python, quest_root, module, entry, at_once=1, beside=at_once, **kwargs)

    async def each_alone(which: list[int]) -> dict[int, dict[str, Any]]:
        got = await asyncio.gather(*(one.alone(cells[i], until - time.monotonic(), name=f"own{i}") for i in which))
        return {i: a for i, (a, _e, _l) in zip(which, got)}

    try:
        alone = await each_alone(list(range(len(cells))))
        if any("stop" in a for a in alone.values()):
            return kept(ok=False, why=no_time)
        if not any(objective in (a.get("values") or {}) for a in alone.values()):
            return kept(ok=False, why="none of the designs FI tried gave the objective")
        shared: list[tuple[int, dict[str, Any]]] = []
        for i in [*range(len(cells)), 0]:
            answer = (await one.evaluate(cells[i], left_s=until - time.monotonic()))[0]
            if "stop" in answer or one.stopped:
                return kept(ok=False, why=one.stopped or no_time)
            shared.append((i, answer))
    finally:
        await one.close()
    odd = sorted({i for i, answer in shared if differing(answer, alone[i])})
    if odd:  # a number that differs between two runs on their own as well changes by itself: it is not compared
        for i, again in (await each_alone(odd)).items():
            if "stop" in again:
                return kept(ok=False, why=no_time)
            if "values" in again and "values" in alone[i]:
                one.unsteady |= differing(alone[i], again)
        names = {n for i, answer in shared for n in differing(answer, alone[i])} - one.unsteady
        if names:
            return kept(ok=False, why=f"{', '.join(sorted(names)[:5])} differed")
        if objective in one.unsteady:
            return kept(ok=False, why=f"`{objective}` differs between two runs of one design as well")
    own = statistics.median(float(a["elapsed_s"]) for a in alone.values() if a.get("elapsed_s"))
    if not one.design_s:
        return kept(ok=False, why="no design after the first of its process gave results")
    alone_s = statistics.mean(one.design_s)
    if alone_s > own / 2:
        return kept(ok=False, why=f"a design itself takes about {alone_s:.2g} s, so little is lost")
    together_s, start_s = alone_s, statistics.median(one.start_s)
    if at_once > 1:
        many = SearchWorkers(executor, python, quest_root, module, entry, at_once=at_once, unsteady=one.unsteady, **kwargs)
        try:
            await asyncio.gather(*(many.evaluate(cells[k % len(cells)], left_s=until - time.monotonic())
                                   for k in range(at_once * 6)))
        finally:
            await many.close()
        if many.stopped or not many.design_s:
            return kept(ok=False, why=many.stopped or no_time)
        together_s, start_s = max(alone_s, statistics.mean(many.design_s)), statistics.median(many.start_s)
    return kept(ok=True, why="", alone_s=round(alone_s, 4), together_s=round(together_s, 4), start_s=round(start_s, 3),
                own_process_s=round(own, 3), unsteady=sorted(one.unsteady))


def search_seconds(cost: dict[str, Any], alone: int, batches: int) -> float:
    """Seconds of a search that asks for ``alone`` designs one at a time and for ``batches`` rounds of designs side by
    side, at what :func:`measure` found: every process starts again after :data:`DESIGNS_PER_PROCESS` designs and
    :data:`STARTS_WORTH` times its start, those side by side at about the same time, and at the end the last design of each
    is evaluated again on its own."""
    busy, start = float(cost["alone_s"]) * alone + float(cost["together_s"]) * batches, float(cost["start_s"])
    lives = (alone + batches) / DESIGNS_PER_PROCESS
    if STARTS_WORTH * start > 0:
        lives = min(lives, busy / (STARTS_WORTH * start))
    return busy + start * (math.ceil(lives) + 1)
