"""Agent mode (``engine.code_writer: agent``): one coding agent writes the whole program, and FI's own checks judge it.

In chat mode (the default) a chat model writes the code and every check of the code repairs what it finds by asking that
model again. In agent mode the code is the agent's (:mod:`core.agent_coder`, the Claude command-line tool on a copy of
``code/``), and FI's checks only judge it:

* :meth:`AgentBuildMixin._implement_by_agent` replaces the code-writing chat of the implement step: the agent writes the
  code from the design as a code writer may see it (no expected value of a check, no worked example's answer, never the
  quest's folder), keeping the function names of the outline the equation tests call;
* :meth:`AgentBuildMixin._agent_build` replaces the one call of the checks before the run (``Engine._gate_pass``): the
  checks run with every repair turned into a report (:class:`RepairForAgent`), and what they found goes back to the same
  agent session, at most :data:`FIX_ROUNDS` times, :data:`ROUND_S` seconds a round and :data:`TOTAL_S` seconds in all.
  Each round is judged check by check against the best earlier round (:func:`compare_rounds`): a check that passes
  now and failed there is newly passing, one that passed there and fails now is broken. A round is progress only when
  something newly passes and nothing is broken; a round that broke a check is said so, naming it, to the agent and in
  the run log, and gets one round to put it back. The loop ends early when a round makes nothing newly pass, or when a
  round that broke a check is followed by another round that is not progress, except that a round stopped at its time
  limit (the agent's task states it) is not judged so: it gets the next round, told that it was stopped, within the rounds
  and :data:`TOTAL_S` (checked before a round starts). A round that left no script fails only :data:`CODE_WRITTEN`, so
  the round that writes the script has made progress even when its first run fails. Only a round that ended is judged: one
  that was cut off (FI was stopped while it ran) left no work, so a resumed quest gives the agent the same findings again as
  the next round (:meth:`AgentBuildMixin._give_again`), and the rounds still bound it. And no progress is said only of what
  the agent was given: a fault seen for the first time is sent while a round is left (:func:`first_seen`). FI does not undo a
  round: its checks
  judge the code the last round left. The agent's own account counts for nothing: the code is accepted only when FI's
  checks pass it, and a stop says which check did not. A round that changes how the code is laid out (one script or
  two, the function simulate.py gives) goes back to the run step, which sets up again for it (:data:`LAYOUT_CHANGED`);
  the round after the freeze is not taken from the :data:`FIX_ROUNDS` (:func:`fixes_before_the_run`);
* after the freeze the run's own failure gets :data:`AFTER_FREEZE_ROUNDS` agent round, whatever the repairs before it used
  (:meth:`AgentBuildMixin._reflect_by_agent`), then the stop the chat path has; the improve loop does not run.

Report mode is one switch read in one place: ``Engine._chat`` refuses a request that would write or repair code
(:func:`writes_code`) by raising :class:`RepairForAgent`, so no repair site needs its own branch and chat mode is
unchanged. What goes to the agent is what the checks found, in plain words, and never a value a check compares with:
the run log's lines are passed with their numbers taken out (:func:`without_numbers`), and the verdicts of
:func:`core.code_checks.check_code` carry no expected value by construction.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Awaitable

from . import agent_coder as _agent_coder
from . import agent_scope as _agent_scope
from . import agent_runners as _agent_runners
from . import plan_news as _plan_news
from .agent_runners import RUNNERS as _AGENT_CLIS
from .finding_repair import finding_block as _finding_block
from . import frozen_protocol as _frozen
from .split_run import ANALYSIS_NAME as _ANALYSIS_NAME

#: Fix rounds of the coding agent before the run (after its first write).
FIX_ROUNDS = 3
#: The wall-clock cap of one round of the agent, stated in its task (:func:`round_limit_words`). Stored agent rounds that
#: ended by themselves took at most 1,117 s (the 22 that first delivered the code: median 316 s; the fix rounds after
#: that: at most 217 s). A share of the commission's time would have cut some of them on short commissions, and a longer
#: cap was not shown to help, so it is one constant.
#: A round it stops is not judged as the agent's finished attempt (:func:`round_was_capped`).
ROUND_S = 20 * 60
#: The least a repair round after a failed run is given, however little time the study has left.
MIN_ROUND_S = 120
#: The time the coding agent may take before the run, its first write included.
TOTAL_S = 45 * 60
#: Rounds of the agent after the protocol is frozen (a failure of the study's own run).
AFTER_FREEZE_ROUNDS = 1
#: How the agent's last message says that a value outside the range the plan expected is right as it is, one line for each:
#: ``VALUE_STANDS: <name> - <why>``.
VALUE_STANDS = "VALUE_STANDS:"

#: The model requests that write or repair the experiment's code. In agent mode none is made.
CODE_WRITING_NODES = frozenset({
    "implement", "implement_figures", "implement_protocol", "implement_oracle", "implement_seed", "execute_reflect",
    "implement.finding_repair",
})

#: What a refused request was for, in a scientist's words (the check that wanted the code changed).
_SITE = {
    "implement": "a test of one of the model's functions against the plan's worked example",
    "implement_figures": "the check that each figure is drawn from computed numbers",
    "implement_protocol": "the check that the script follows the plan's protocol (settings, runs, seeds)",
    "implement_oracle": "a known-answer check of the plan",
    "implement_seed": "the check that each run uses the seed FI gives it",
    "execute_reflect": "a check of the code before the run (a result typed into the code, or a static fault)",
    "implement.finding_repair": "a fault another model found in the code and FI's test showed",
    "second_impl.repair": "the comparison with a second, independently written version of one of the model's functions",
    "plan_changed.repair": "the comparison of the plan as it is now with the plan the code was written from",
}

#: The request a judge's "the first version is wrong" makes in agent mode (core/engine_code.py::_second_version_gate): a
#: repair, so refused and reported to the agent (:func:`writes_code`).
SECOND_VERSION_REPAIR = "second_impl.repair"
#: The node a fault another model found is handed to the agent under, and how each one is named among a round's checks.
FINDING_REPAIR = "implement.finding_repair"
FINDING = "finding "
#: The plan changed since the agent was given it, and nothing else asks for a round (:meth:`AgentBuildMixin._plan_changes`).
PLAN_CHANGED = "plan_changed.repair"


#: The check that the round left the analysis script in the folder. Its own check, not ``run``: a round that writes the
#: code for the first time has made progress even when its first run fails (a real study was stopped at round 2 of 5 as
#: "no progress": round 1 left no script, round 2 wrote all of it and its first run failed, and both were ``run``).
CODE_WRITTEN = "code_written"

#: The checks of :func:`core.code_checks.check_code` and the run of the code, in a scientist's words.
_CHECK_WORDS = {
    CODE_WRITTEN: "the check that the code is written (experiment.py is in the folder)",
    "run": "running the code",
    "before_run": "a check of the code before the run (the code was not run)",
    "code_layout": "the check that the code folder is laid out as the quest needs (equation labels, package, tests)",
    "fis_stub": "the check that each function of derive.py a result needs is written, not FI's stub",
    "unread_compared_setting": "the check that the simulation reads every setting the study compares",
    "pilot_run": "FI's trial run of the study before it starts",
    "small_run_crash": "FI's small run of the simulation (it failed)",
    "small_run_plan": "FI's small run of the simulation compared with the plan",
    "small_run_analysis": "FI's run of the study's analysis on the trials of its small run",
    "small_run_design_unread": "FI's small run of the simulation: whether each scan row computes the design FI gives it",
    "analysis_gate": "the run of the analysis on the recorded results",
    "two_scripts": "the check that the simulation is in simulate.py, as the function FI calls for each setting",
    "protocol": "the check that the code runs the plan's settings, runs and results as the plan gives them",
    "typed_results": "the check that the results are computed, not typed into the code",
    "grid_keys": "the check that the code reads only settings the study has",
    "typed_constants": "the check for numbers typed into the model's functions that the plan never gives",
    "independent_check": "the check that a second implementation does not compare a value with itself",
    "small_run": "FI's small run of the simulation",
    "trial_checks": "the check of the trials that failed in FI's small run",
    "equation_tests": "the test of each equation against the plan's worked example",
    "known_answers": "the plan's known-answer checks",
    "unread_settings": "the check that the code reads every setting the study compares",
    "figure_data": "the check that each figure is drawn from computed numbers",
    "figure_dry_run": "the trial of each figure function on stand-in data",
}


def check_words(check: str) -> str:
    """One of FI's checks of the code (a :func:`core.code_checks.check_code` name, a refused repair's node, ``run``, a
    check before the run ``before_run:<check>``), in plain words."""
    if check.startswith(BEFORE_RUN + ":"):
        return _CHECK_WORDS.get(check.split(":")[1]) or _CHECK_WORDS[BEFORE_RUN]
    if check.startswith(FINDING):
        return f"a fault another model found in the code ({check[len(FINDING):]})"
    base, _, about = check.partition(":")
    if about and base in _SITE:
        return f"{_SITE[base]} ({about})"
    if about and base in _CHECK_WORDS:
        return f"{_CHECK_WORDS[base]} ({about})"
    return _CHECK_WORDS.get(check) or _SITE.get(check) or check


ITEM_CHECKS = ("equation_tests", "known_answers")


def item_results(verdict: Any) -> dict[str, bool | None]:
    """``{<check>:<item>: passed}`` for each equation or known-answer check one verdict judged on its own (the verdict's
    details: ``tested`` and ``failed`` of the equation tests, ``checks`` of the known answers). The verdict passes only
    when every item does, so a round that fixed two of three equations was judged no better than the one before it, and
    a real study stopped at round 2 of 5 as "no progress". An item the verdict did not judge (an equation no longer
    found in the code) is left out here, and one judged in an earlier round and missing now fails
    (:func:`with_missing_items`); a known-answer check the trials could not decide, or one the gate settled as not the
    code's to fix, is ``None``, not judged. Two items of
    one name pass only when both do. Empty for a verdict with no items."""
    details = getattr(verdict, "details", None)
    check = str(getattr(verdict, "check", "") or "")
    if not isinstance(details, dict) or check not in ITEM_CHECKS:
        return {}
    rows: list[tuple[str, bool | None]] = []
    if check == "equation_tests":
        failed = {str(r.get("id")) for r in details.get("failed") or [] if isinstance(r, dict) and r.get("id")}
        rows = [(item, item not in failed) for item in [str(i) for i in details.get("tested") or [] if i] + sorted(failed)]
    else:
        # a check whose number could not be measured fails as the verdict counts it; one the trials could not decide,
        # or one FI's known-answer gate settled as not the code's to fix, is not judged
        rows = [(str(row["name"]), None if row.get("undecided") or row.get("settled") else row.get("passed") is True)
                for row in details.get("checks") or [] if isinstance(row, dict) and row.get("name")]
    out: dict[str, bool | None] = {}
    for item, ok in rows:
        key = f"{check}:{item}"
        had = out.get(key, True)
        out[key] = False if False in (had, ok) else (None if None in (had, ok) else True)
    return out


def with_missing_items(earlier: list[tuple[int, dict[str, bool | None]]],
                       now: dict[str, bool | None]) -> dict[str, bool | None]:
    """``now`` with every item (:func:`item_results`) an earlier round had and this one does not, under a check this
    round ran (whatever its verdict), as failed: an equation renamed away from FI's test, or every equation so that none
    can be tested, is not a fix, and one that passed before and is gone now is a break. A check this round did not reach
    (the round stopped before it) leaves its items out."""
    ran = {c.partition(":")[0] for c in now}
    seen = {c for _n, r in earlier for c in r if c.partition(":")[0] in ITEM_CHECKS and ":" in c}
    return {**now, **{c: False for c in sorted(seen) if c not in now and c.partition(":")[0] in ran}}


def _from_gate(check: str) -> bool:
    """A check the gate reports by stopping at it (a refused repair's node, ``run``, a check before the run that sent the
    code back): it is never seen to pass, so a later round that gets past it counts as having fixed it."""
    if check.split(":", 1)[0] == SECOND_VERSION_REPAIR:
        return False  # seen to pass in FI's record of the comparison (:func:`second_versions_agreed`), never by absence
    return check in ("run", "two_scripts") or check.startswith(BEFORE_RUN) or writes_code(check)


def second_versions_agreed(quest_root: Path) -> dict[str, bool]:
    """``{second_impl.repair:<function>: True}`` for every function FI's record of the second versions says agrees with
    its second version on the code as it is now (:func:`core.second_impl.agree_now`). A function shown wrong counts as
    fixed only so: not when a round stopped at an earlier check before it was compared again, not on an agreement about
    code changed since, nor when the function was removed. The bare ``second_impl.repair`` (a round stored by an older
    FI, which did not name the function) passes when a function agrees now and none is waiting for a repair."""
    from . import second_impl as _second_impl

    agreed = _second_impl.agree_now(quest_root)
    out: dict[str, bool] = {f"{SECOND_VERSION_REPAIR}:{name}": True for name in agreed}
    funcs = _second_impl.load(quest_root).get("functions") or {}
    if agreed and not any(isinstance(e, dict) and e.get("status") == _second_impl.WORKING for e in funcs.values()):
        out[SECOND_VERSION_REPAIR] = True
    return out


#: The repair the known-answer gate asks for (``Engine._oracle_gate``). In agent mode each check it sends back is judged on
#: its own (``implement_oracle:<check>``: False when sent back, True only when the gate measured it passing), and every
#: round it sent back uses one of the gate's repairs (:func:`oracle_rounds`).
ORACLE_NODE = "implement_oracle"


def oracle_rounds(quest_root: Path, before: int | None = None) -> int:
    """How many judged rounds (before round ``before``, when given) the known-answer gate sent back to the agent: each is
    one repair of the gate's
    ``engine.oracle_repair_attempts``. The gate runs again in every round with its count afresh, so without this an agent
    was sent the same failing check round after round and the gate's own end (FI's referee, then going on with the check
    marked unconfirmed) was never reached: a study stopped as "no progress" on a check the plan had worked out itself."""
    return sum(1 for n, checks in judged_rounds(quest_root) if before is None or n < before
               if any(v is False and c.partition(":")[0] == ORACLE_NODE for c, v in checks.items()))


#: The checks before the run that send the code back (``exec_result["check"]`` of ``Engine._code_review_failed_run``):
#: ``before_run:<check>``, each its own check; ``before_run`` alone for one that does not name itself.
BEFORE_RUN = "before_run"

#: What the agent is given of one finding at most; a longer one loses its middle, never its opening sentence or its end.
FINDING_CHARS = 8000


def before_run_check(check: Any, finding: str = "") -> str:
    """The name a check before the run is judged under: ``before_run:<check>:<what it found>``, the last part a short
    fingerprint of the finding with its numbers and spacing set aside. One check can find one fault after another (the
    first of several functions still FI's stub): a round that fixes the one it was sent and meets the next has made
    progress, and the same finding again has not. ``before_run`` alone for a check that does not name itself."""
    if not check:
        return BEFORE_RUN
    said = " ".join(without_numbers(str(finding or "")).split())
    return f"{BEFORE_RUN}:{check}:{hashlib.sha256(said.encode('utf-8')).hexdigest()[:10]}" if said else f"{BEFORE_RUN}:{check}"


#: What a stop's record (needs/STUCK.json ``findings``) keeps of all the findings together; the earliest are kept whole.
RECORD_CHARS = 40000


def findings_for_record(found: list[str]) -> list[str]:
    """The findings a stop's record keeps: each at most :data:`FINDING_CHARS` (its middle cut, :func:`shorten_middle`),
    the earliest whole while they fit :data:`RECORD_CHARS` together, then one line saying how many were left out."""
    out: list[str] = []
    total = 0
    items = [shorten_middle(f, FINDING_CHARS) for f in found if f.strip()]
    for i, f in enumerate(items):
        if total + len(f) > RECORD_CHARS:
            out.append(f"[{len(items) - i} more finding(s) left out: the record keeps {RECORD_CHARS} characters]")
            break
        out.append(f)
        total += len(f)
    return out


def shorten_middle(text: str, limit: int) -> str:
    """``text`` as it is when it fits ``limit``, else its opening and its end with what was left out said in the middle:
    a finding's opening sentence names the check and its end the detail (a traceback's last frame)."""
    text = str(text or "")
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head - 60
    return text[:head] + f"\n[... {len(text) - head - tail} characters left out ...]\n" + text[-tail:]


def one_line(finding: str, limit: int = 300) -> str:
    """A finding on one line, its words kept: what a stop and its list of what was tried say. A finding's first line can be
    a heading alone ("FI ran ... and compared it with the plan:"), so the whole finding is joined, never only that line."""
    text = " ".join(str(finding or "").split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def compare_rounds(earlier: list[tuple[int, dict[str, bool | None]]], now: dict[str, bool | None]) -> dict[str, Any]:
    """This round's checks (``{check: True passed | False failed | None not judged}``) against the best earlier round
    (``(round, checks)``; among the rounds that left code when there are any, the one with the fewest failing checks,
    the later on a tie: a round that left no script failed only :data:`CODE_WRITTEN`, so writing the code is progress
    once, against a round with no code, and never again). ``{"best": its round or None,
    "newly_passed", "newly_failed", "still_broken"}``: a check failing there that passes now (or that the gate got
    past), one passing there that fails now, and one that passed in any earlier round and fails now."""
    out: dict[str, Any] = {"best": None, "newly_passed": [], "newly_failed": [], "still_broken": []}
    if not earlier:
        return out
    with_code = [r for r in earlier if r[1].get(CODE_WRITTEN) is not False] or earlier
    best_n, best = min(reversed(with_code), key=lambda r: sum(1 for v in r[1].values() if v is False))
    out["best"] = best_n
    out["newly_passed"] = sorted(c for c, v in best.items() if v is False and (
        now.get(c) is True or (c not in now and _from_gate(c))))
    out["newly_failed"] = sorted(c for c, v in best.items() if v is True and now.get(c) is False)
    out["still_broken"] = sorted(c for c in now if now[c] is False and any(r[1].get(c) is True for r in earlier))
    return out


def first_seen(earlier: list[tuple[int, dict[str, bool | None]]], now: dict[str, bool | None]) -> list[str]:
    """The checks failing ``now`` that no ``earlier`` round was judged on: faults the agent was never given, so not ones it
    failed to fix. One that passed in an earlier round is not among them (the agent broke it), nor one it was given under
    the other name of the same check (:func:`_fault_name`)."""
    judged = {_fault_name(c) for _n, r in earlier for c, v in r.items() if v is not None}
    return sorted(c for c, v in now.items() if v is False and _fault_name(c) not in judged)


def _fault_name(check: str) -> str:
    """One name for a check that the gate and FI's list of the code's faults name differently: a known answer the gate sends
    back (``implement_oracle:<check>``) is ``known_answers:<check>`` in the list, a static check's request
    (``execute_reflect:<check>``) is ``<check>`` there."""
    node, _, about = check.partition(":")
    if about and node == ORACLE_NODE:
        return f"known_answers:{about}"
    return about if about and node == "execute_reflect" else check


def verdict_files(details: Any) -> set[str]:
    """The files (relative to ``code/``) a verdict's details name: every ``script`` of the records the static checks and
    the typed-results check keep (``{"functions": [{"script": ..., "line": ...}]}``). Empty when the verdict names none
    (a check of a run, which is about the agent's code as a whole)."""
    out: set[str] = set()
    if isinstance(details, dict):
        if isinstance(details.get("script"), str) and details["script"]:
            out.add(details["script"])
        for value in details.values():
            if isinstance(value, (dict, list)):
                out |= verdict_files(value)
    elif isinstance(details, list):
        for item in details:
            out |= verdict_files(item)
    return out


def writes_code(node: str | None) -> bool:
    """A request (by its node name) that writes or repairs the experiment's code: refused in agent mode."""
    node = str(node or "")
    return node in CODE_WRITING_NODES or node.endswith(".repair")


class RepairForAgent(BaseException):
    """A check asked for the code to be repaired while the code is the coding agent's. A ``BaseException`` so that the
    ``except Exception`` a check keeps for a failed model call does not take it for one: it reaches the agent loop."""

    def __init__(self, node: str, about: str = "") -> None:
        super().__init__(node)
        self.node = node
        self.about = about

    @property
    def check(self) -> str:
        """The name the agent loop judges this under (:func:`compare_rounds`): ``<node>:<what it is about>`` when the check
        names what it found wrong (the function a second version shows is wrong), so a round that fixes that one and meets
        the next has made progress, and the same one again has not; ``<node>`` alone otherwise."""
        return f"{self.node}:{self.about}" if self.about else self.node

    @property
    def what(self) -> str:
        return _SITE.get(self.node, "a check of the code")


_NUMBER = re.compile(r"(?<![A-Za-z_\d.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![A-Za-z_\d])")


def without_numbers(text: str) -> str:
    """``text`` with every stand-alone number replaced by ``…`` (a name like ``E1`` or ``size80`` is kept): a line of the
    run log can name a check's expected value, which the agent must never see."""
    return _NUMBER.sub("…", text)


class _Lines(logging.Handler):
    """The warnings the engine logs while the checks run (what each check found)."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(record.getMessage())
        except Exception:  # noqa: BLE001 -- a line that cannot be formatted is left out
            pass


def _record(quest_root: Path) -> dict[str, Any]:
    try:
        data = json.loads((quest_root / _agent_coder.RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_record(quest_root: Path, data: dict[str, Any]) -> None:
    path = quest_root / _agent_coder.RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str) + "\n", encoding="utf-8")


def seconds_used(quest_root: Path) -> float:
    """The time the coding agent's rounds have taken in this quest, from its record."""
    return sum(float(r.get("duration_s") or 0.0) for r in _record(quest_root).get("rounds") or [] if isinstance(r, dict))


def repair_cycle_s(quest_root: Path, *, repairs_only: bool = False) -> float:
    """How long one repair of the code takes in this quest, from the coding agent's record: a repair round's seconds plus
    the seconds FI's checks took after it (``checks_s``), taken from the most recent repair round that has both. With no
    repair judged yet, the most recent repair round's seconds alone; with no repair at all, the first round (the one that
    wrote the code), its checks time too when it has one. ``0.0`` when no round is recorded (a chat-written study):
    nothing is known, so only the run itself is counted. ``repairs_only``: the first round is no measure of a repair, so
    ``0.0`` until one was made."""
    rounds = [r for r in _record(quest_root).get("rounds") or [] if isinstance(r, dict) and float(r.get("duration_s") or 0.0) > 0]
    fixes = [r for r in rounds if r.get("kind") == "fix"]
    pool = fixes or ([] if repairs_only else rounds[:1])
    if not pool:
        return 0.0
    chosen = ([r for r in pool if float(r.get("checks_s") or 0.0) > 0] or pool)[-1]
    return float(chosen.get("duration_s") or 0.0) + float(chosen.get("checks_s") or 0.0)


def note_judgement(quest_root: Path, *, claimed: str, found: list[str], passed: bool, after_freeze: bool = False,
                   checks: dict[str, bool | None] | None = None, compared: dict[str, Any] | None = None,
                   fi_own: list[str] | None = None, checks_done: bool = False) -> None:
    """FI's judgement of the code the last round that ended left, beside what the agent said of it (``.fi/agent_coder.json``):
    ``claimed`` is the agent's last message, ``found`` what FI's checks found; ``checks`` each check's result
    (recorded as ``checks`` and the list ``passed``), ``compared`` the comparison with the best earlier round
    (:func:`compare_rounds`: ``compared_with``, ``newly_passed``, ``newly_failed``); ``fi_own`` the findings about a
    file the agent may not change (FI's own finding, kept as ``fi_own_findings``: not sent to the agent, not counted
    against its progress). ``checks_done``: the judgement is made right after all FI's checks of the round (it stamps the
    seconds they took, ``checks_s``)."""
    data = _record(quest_root)
    rounds = [r for r in data.get("rounds") or [] if _agent_coder.round_ended(r)]
    if not rounds:
        return
    rounds[-1].pop("settled", None)  # of an earlier judgement of this same round
    rounds[-1]["claimed"] = claimed[-600:]
    ended = rounds[-1].get("ended_at")
    if checks_done and "checks_s" not in rounds[-1] and isinstance(ended, (int, float)):
        # FI's time to judge the round (its checks, second versions, known answers), from the round's end to now: stamped
        # once, by the judgement made right after all the checks (a round judged again later, on a resume, keeps it).
        rounds[-1]["checks_s"] = round(max(0.0, time.time() - float(ended)), 1)
    rounds[-1]["found"] = [f[:600] for f in found][:20]
    rounds[-1]["fi_passed"] = passed
    if checks is not None:
        rounds[-1]["checks"] = dict(checks)
        rounds[-1]["passed"] = sorted(c for c, v in checks.items() if v is True)
    if compared is not None:
        rounds[-1]["compared_with"] = compared.get("best")
        rounds[-1]["newly_passed"] = list(compared.get("newly_passed") or [])
        rounds[-1]["newly_failed"] = list(compared.get("newly_failed") or [])
    if fi_own:
        rounds[-1]["fi_own_findings"] = [f[:600] for f in fi_own][:20]
    if after_freeze:
        rounds[-1]["after_freeze"] = True
    _save_record(quest_root, data)


def _saved_checks(r: dict[str, Any]) -> dict[str, bool | None] | None:
    """A judged round's checks as this code names them. A round saved before :data:`CODE_WRITTEN` existed named a missing
    script ``run``: ``{"run": False}`` with the missing script as its finding is ``{CODE_WRITTEN: False}``, any other saved
    round had code; ``{"run": False}`` with no finding saved cannot tell, so it is ``None`` (not compared with)."""
    checks = dict(r["checks"])
    if CODE_WRITTEN in checks:
        return checks
    if checks == {"run": False}:
        found = r.get("found") if isinstance(r.get("found"), list) else []
        if not found:
            return None
        if str(found[0]).startswith(f"There is no `{_ANALYSIS_NAME}`"):
            return {CODE_WRITTEN: False}
    return {**checks, CODE_WRITTEN: True}


def note_gate_end(quest_root: Path, outcome: str, settled: list[str] | None = None) -> None:
    """What the known-answer gate's own end did after the last round made no progress (``gate_end`` in that round's record,
    beside the round's judgement, which it does not replace). ``settled``: the readings that pass wrote down
    (:func:`settled_readings`)."""
    data = _record(quest_root)
    rounds = [r for r in data.get("rounds") or [] if _agent_coder.round_ended(r)]
    if rounds:
        rounds[-1]["gate_end"] = outcome
        if settled:
            rounds[-1]["settled"] = list(settled)
        _save_record(quest_root, data)


def settled_readings(quest_root: Path, before: int) -> frozenset[str]:
    """The checks resting on FI's reading of the code (:func:`reading_check`) that a pass after a round before ``before``
    wrote down without ending the study, when it then found a fault the agent had not been given. They stay written down in
    the judgements that follow: asked about first again, they would hide whether that fault is repaired."""
    return frozenset(str(c) for r in _record(quest_root).get("rounds") or []
                     if _agent_coder.round_ended(r) and int(r.get("n") or 0) < before for c in r.get("settled") or [])


def reading_check(check: str) -> str:
    """The bare name of a check named with what it stands for (``before_run:<check>:<what it found>``,
    ``execute_reflect:<check>``)."""
    parts = check.split(":")
    if parts[0] == SECOND_VERSION_REPAIR:
        return check  # the function is what it is about: one settled says nothing of another
    return parts[1] if parts[0] in (BEFORE_RUN, "execute_reflect") and len(parts) > 1 else parts[0]


def is_reading(check: str) -> bool:
    """``check`` (a name of the ``checks`` of one judgement) rests only on FI's reading of the code, not on a measurement:
    the source is the one each check states where it is defined (``SOURCE`` of the static checks and of the protocol
    check, :mod:`core.stop_power`), never a list here. The name may carry what it stands for (``before_run:<check>:<what it
    found>``, ``execute_reflect:<check>``); a check whose source is not stated counts as measured. A fault another model
    found is that model's reading, and so is the test that shows it: one the agent did not repair is written down, and its
    test is run again on the code that gave the results (:mod:`core.code_review`), as with the chat writer's code."""
    from . import protocol_check as _protocol_check
    from . import stop_power as _stop_power
    from .static_checks import static_checks

    if check == FINDING_REPAIR or check.startswith(FINDING):
        return True
    if check == PLAN_CHANGED:
        return True  # nothing was measured on the code: only that its writer did not see this plan
    if check.split(":", 1)[0] == SECOND_VERSION_REPAIR:
        return True  # that two versions differ is measured, but that the study's is the wrong one is one model's reading
    key = reading_check(check)
    source = _protocol_check.SOURCE if key == "protocol" else next((m.SOURCE for n, m, _ in static_checks() if n == key), None)
    return source is not None and not _stop_power.may_stop(source)


def _gate_check(name: str) -> bool:
    """``name`` is one of the known-answer gate's checks: the gate as a whole, or one of its checks (``implement_oracle:<check>``,
    ``known_answers:<check>``)."""
    return name in (ORACLE_NODE, "known_answers") or name.startswith((f"{ORACLE_NODE}:", "known_answers:"))


def judged_rounds(quest_root: Path) -> list[tuple[int, dict[str, bool | None]]]:
    """``(round, checks)`` of every round of the record FI's checks judged before the run, in order (a round saved by an
    older FI whose checks cannot be read as this code names them is left out, :func:`_saved_checks`, and so is one that was
    cut off, which an older FI judged on the code of the round before it)."""
    out = []
    for r in _record(quest_root).get("rounds") or []:
        if _agent_coder.round_ended(r) and isinstance(r.get("checks"), dict):
            checks = _saved_checks(r)
            if checks is not None:
                out.append((int(r.get("n") or 0), checks))
    return out


def _record_round(quest_root: Path, n: int) -> dict[str, Any]:
    """Round ``n`` of the record (``{}`` when there is none)."""
    return next((r for r in _record(quest_root).get("rounds") or [] if isinstance(r, dict) and r.get("n") == n), {})


def round_was_capped(quest_root: Path, n: int) -> bool:
    """Round ``n`` was stopped at :data:`ROUND_S` (``timed_out`` in its record): the agent was stopped, not done, so the
    round is not judged as making no progress; the rounds and :data:`TOTAL_S` still bound the loop."""
    return bool(_record_round(quest_root, n).get("timed_out"))


def round_limit_words(seconds: float) -> str:
    """A round's time limit as the agent is told it (``20 minutes``)."""
    minutes = float(seconds) / 60
    return f"{minutes:g} minutes" if minutes >= 1 else f"{float(seconds):g} seconds"


def stopped_note(seconds: float) -> str:
    """What the round after one stopped at its limit is told first: told only what the checks found ("the code was not
    written"), a live agent started its work over."""
    return (f"FI stopped your last round at its limit of {round_limit_words(seconds)}, before it ended, and judged what it "
            "left in the folder. Continue from what is there instead of starting again: write the files the checks below "
            "need first, and keep each of your own runs to a few minutes, so that they are in the folder when this round "
            "ends.")


def after_freeze_rounds(quest_root: Path) -> int:
    return sum(1 for r in _record(quest_root).get("rounds") or [] if isinstance(r, dict) and r.get("after_freeze"))


def repair_cut_off_after_freeze(quest_root: Path) -> bool:
    """The last round is the one for a failure of the study's own run, and it was cut off (FI was stopped while it ran)."""
    last = next((r for r in reversed(_record(quest_root).get("rounds") or []) if isinstance(r, dict)), {})
    return bool(last.get("after_freeze")) and not _agent_coder.round_ended(last)


def fixes_before_the_run(quest_root: Path) -> int:
    """The coding agent's fix rounds for the checks before the run: every fix round of the record but the round(s) given
    to a failure of the study's own run after the freeze (:data:`AFTER_FREEZE_ROUNDS`), which are not taken from these."""
    return sum(1 for r in _record(quest_root).get("rounds") or [] if isinstance(r, dict) and r.get("kind") == "fix"
               and not r.get("after_freeze"))


class _LayoutChanged:
    """The mark :meth:`AgentBuildMixin._agent_build` returns in place of a stop when a round changed how the code is
    laid out: the run step sets up again for the code that is there (``Engine._node_execute_steps``)."""

    def __repr__(self) -> str:
        return "LAYOUT_CHANGED"


LAYOUT_CHANGED: Any = _LayoutChanged()


def layout_words(layout: tuple[bool, frozenset[str]]) -> str:
    """A layout of the code (``Engine._script_layout``) in plain words, for run.log."""
    split, entries = layout
    if not split:
        return "one script"
    return ("simulate.py and experiment.py, simulate.py giving " + " and ".join(f"`{e}`" for e in sorted(entries))
            if entries else "simulate.py and experiment.py, simulate.py running its own loop")


class AgentBuildMixin:
    """Methods of :class:`core.engine.Engine`; see the module docstring."""

    def _agent_mode(self) -> bool:
        """The coding agent writes this quest's code: ``engine.code_writer`` as the engine resolved it at start
        (:func:`core.agent_runners.resolve_code_writer`; ``auto`` decided by the code-writing step's provider)."""
        writer = getattr(self.config.engine, "code_writer", "chat")  # type: ignore[attr-defined]
        if writer == "auto":
            writer = getattr(self, "_code_writer", None) or "chat"
        return writer == "agent"

    def _code_agent_provider(self) -> tuple[str, str]:
        """The provider of the code-writing step (its own ``provider.node_providers`` entry, else the main provider) and
        its reasoning level: the CLI that is the coding agent."""
        return _agent_runners.step_provider(self.config)  # type: ignore[attr-defined]

    def _close_code_agent(self) -> None:
        """The run is over: the coding agent's runner tidies up. A quest that reached its end (``_quest_recorded``) also
        loses the scratch copy of ``code/`` and the agent's session files (agy's home among them), which only a resume
        would have used; a stopped, paused or failed run keeps them for its resume. Never in the way of the outcome."""
        coder = getattr(self, "_agent_coder_obj", None)
        if coder is None:
            return
        try:
            coder.close(final=bool(getattr(self, "_quest_recorded", False)))
        except Exception as exc:  # noqa: BLE001 -- tidying up never changes how the run ended
            self._log.warning("[implement] the coding agent's scratch folder could not be removed: %s", exc)  # type: ignore[attr-defined]

    async def _code_agent(self) -> _agent_coder.AgentCoder:
        """The quest's coding agent (one per engine). The runner is the one a test gave (``self._agent_runner``), else the
        command-line tool of the code-writing step's provider when it is one that can be an agent (Codex, Antigravity),
        else the Claude command-line tool on this computer (in a container only when Docker is running)."""
        coder = getattr(self, "_agent_coder_obj", None)
        if coder is not None:
            return coder
        runner = getattr(self, "_agent_runner", None)
        if runner is None:
            name, effort = self._code_agent_provider()
            runner = await _agent_coder.make_runner(self.quest_root, model=self._model_for_node("implement") or "",  # type: ignore[attr-defined]
                                                    log=self._log, provider=name,  # type: ignore[attr-defined]
                                                    effort=effort if name in _AGENT_CLIS else "")
        coder = _agent_coder.AgentCoder(self.quest_root, runner, max_fixes=FIX_ROUNDS + AFTER_FREEZE_ROUNDS,  # type: ignore[attr-defined]
                                        timeout_s=ROUND_S, log=self._log)  # type: ignore[attr-defined]
        self._agent_coder_obj = coder
        return coder

    # -- the first write -----------------------------------------------------------------------------------------------

    def _agent_task(self, state: Any, outline: dict[str, Any], extra: str = "", *, round_limit: bool = True) -> str:
        """The agent's task: the design as a code writer may see it, and the names of the functions FI's equation tests
        call (the outline's). ``round_limit=False``: without the line that states a round's time limit, the text whose
        hash says whether a saved write is this same task (:meth:`AgentCoder.write`): a quest saved before that line
        existed keeps its rounds, its session and its budget on resume."""
        from . import engine as _e

        task = _with_round_limit(self._prompts["implement_agent"], round_limit).substitute(  # type: ignore[attr-defined]
            topic_block=self._topic_block(),  # type: ignore[attr-defined]
            design_block=self._code_design_block(state),  # type: ignore[attr-defined]
            clarify_block=_e._format_clarify(state),
            timeout_s=self._planning_limit(state),  # type: ignore[attr-defined]
            # The limit the runner enforces on each of the agent's rounds: told nothing of it, a live agent spent two whole
            # rounds on its own long trial runs and never wrote the script.
            round_limit=round_limit_words(getattr(getattr(self, "_agent_coder_obj", None), "timeout_s", ROUND_S)),
            skills_block=(self._skills_block(state, in_code=True) + self._dropped_skills_note(state))  # type: ignore[attr-defined]
            or "(no skills selected for this quest)",
            inputs_block=self._inputs_block(),  # type: ignore[attr-defined]
            # The two-script contract the chat writer is given (simulate.py's run_cell / run_trial, which FI calls for
            # every setting): without it an agent writes one script, which none of FI's checks of a simulation can run.
            job_block=(self._split_block(state) or self._job_block(state)),  # type: ignore[attr-defined]
        )
        functions = [f for f in (outline or {}).get("functions") or [] if isinstance(f, dict) and f.get("name")]
        if functions:
            task += ("\n\n# The functions FI tests by name\n\nFI calls these functions of the model itself, with these "
                     "parameter names, to test each equation; keep the names and parameters exactly:\n\n"
                     + json.dumps(functions, indent=1) + "\n")
        return task + extra

    async def _implement_by_agent(self, state: Any, outline: dict[str, Any], extend: list[str]) -> dict[str, Any]:
        """The implement step in agent mode: the agent writes the code in ``code/``; nothing here repairs it (the checks
        before the run judge it, :meth:`_agent_build`)."""
        from . import engine as _e

        extra = ""
        if extend:
            extra = ("\n\n# Extend the code that is there\n\nA reader of the result asked for: "
                     + "; ".join(p[:200] for p in extend)
                     + ". Add what computes it to the code in this folder and report it in RESULT_JSON; change "
                       "nothing else.\n")
        coder = await self._code_agent()
        self._skill_files_to_code(state)  # type: ignore[attr-defined]
        task, plan = self._agent_task(state, outline, extra, round_limit=False), self._plan_for_the_agent()
        result = await coder.write(self._agent_task(state, outline, extra), same_task=task)
        task = hashlib.sha256(task.encode("utf-8")).hexdigest()
        # A write taken from the record was given the plan of its own day, which is not known to be today's.
        if plan and not result.replayed and _plan_news.load(self.quest_root).get("task") != task:  # type: ignore[attr-defined]
            _plan_news.save(self.quest_root, plan, task)  # type: ignore[attr-defined]
        if not extend and self._goes_beyond_protocol_by_request():  # type: ignore[attr-defined]
            # Code written again without a person's extension (a redesign, a rewrite after the evidence gate) is held to
            # the frozen protocol as a whole, as the chat writer's is: an earlier extension no longer excuses anything.
            (self.quest_root / "needs" / "PROTOCOL_CHECK.json").unlink(missing_ok=True)  # type: ignore[attr-defined]
        if extend:
            # What the extension added beyond the frozen protocol is recorded as the person's request, as the chat
            # writer's is (Engine._enforce_protocol with ``extended``), so the checks before the run do not fight it.
            protocol = self._protocol_of(state)  # type: ignore[attr-defined]
            if protocol is not None:
                from . import protocol_check as _protocol_check

                added = [m.message() for m in _protocol_check.check(protocol, self._scripts_on_disk())]  # type: ignore[attr-defined]
                self._protocol_record({"status": "extended_by_person", "attempts": [], "differences": added,  # type: ignore[attr-defined]
                                       "protocol": protocol, "written_by": "the coding agent"})
        code_path = self.quest_root / "code" / "experiment.py"  # type: ignore[attr-defined]
        code = code_path.read_text(encoding="utf-8") if code_path.is_file() else ""
        if not result.ok and not code:
            self._log.warning("[implement] the coding agent did not write the code (%s); FI's checks will say what is "  # type: ignore[attr-defined]
                              "missing", (result.error or "no message").strip()[:200])
        deps = sorted({*(_agent_deps(result.message)),
                       *_e._coerce_dep_list((state.get("design") or {}).get("dependencies"))})
        await self._refresh_code_project(state, deps, "code written by the coding agent", category="added")  # type: ignore[attr-defined]
        out: dict[str, Any] = {**_e._FRESH_SCRIPT, "code": code, "deps": deps, "refine_extend": [], "extend_missed": []}
        if not extend:
            out["extend_check"], out["extend_unreported"] = {}, []
        return out

    # -- the checks before the run ---------------------------------------------------------------------------------------

    def _agent_protocol(self, state: Any, found: list[str], checks: dict[str, bool | None]) -> bool:
        """Compare the agent's scripts with the plan's protocol and record it in ``needs/PROTOCOL_CHECK.json`` (the record
        the evidence reads). ``True`` when the code goes back to the agent: it differs and ``engine.protocol_check`` is
        ``block``; with ``warn`` the difference is recorded and the checks go on, with ``off`` nothing is compared."""
        from . import protocol_check as _protocol_check
        from . import stop_power as _stop_power

        protocol = self._protocol_of(state)  # type: ignore[attr-defined]
        if protocol is None:
            return False
        # What a reader's extension added beyond the frozen protocol is the person's request (Engine._enforce_protocol
        # with ``extended``): sent back as a difference, the agent was told to take out what the person asked for.
        by_person = self._goes_beyond_protocol_by_request()  # type: ignore[attr-defined]
        scripts = self._scripts_on_disk()  # type: ignore[attr-defined]
        # The same reading as the chat writer's repair (Engine._enforce_protocol): a difference that rests only on a ``for``
        # loop's literal values never sends the code back; it is a note.
        differences = [m.message() for m in _protocol_check.check_repairable(protocol, scripts)
                       if m.message() not in set(by_person)]
        notes = _protocol_check.loop_hints(protocol, scripts)
        checks["protocol"] = not differences
        if by_person and not differences:
            return False  # the record of the person's extension stays as it is
        block = self.config.engine.protocol_check == "block"  # type: ignore[attr-defined]
        self._protocol_record({  # type: ignore[attr-defined]
            "status": "ok" if not differences else (
                "stopped" if block and _stop_power.may_stop(_protocol_check.SOURCE) else "warned"),
            "attempts": [{"attempt": 0, "differences": differences}], "differences": differences,
            "protocol": protocol, "written_by": "the coding agent",
            **({"added_by_person": by_person} if by_person else {}), **({"notes": notes} if notes else {})})
        if not differences:
            return False
        found.append("The code differs from the plan's protocol: " + "; ".join(differences[:8])
                     + ". Make the code run the settings, the runs and the results the plan gives, as the plan names "
                       "them; change nothing else.")
        return block

    def _shown_findings(self, state: Any, found: list[str], checks: dict[str, bool | None]) -> None:
        """Each fault another model found in the code that FI's test showed, from FI's record of them
        (.fi/code_review.json): one check per fault (``finding <id>``: passed once the record no longer flags it), so a
        round that fixes one and has a new one shown is judged as the progress it is, and the fault still flagged is sent
        to the agent as the chat repair is given it (the finding and how its test failed with the plan's checked values
        taken out, the test whole). The gate's one line for them ("did not pass") named none of it."""
        from . import code_findings as _issues
        from . import code_review as _review
        from . import review_pairs as _pairs

        record = _review.load(self.quest_root)  # type: ignore[attr-defined]
        values = _pairs.plan_values(self._protocol_block(state))  # type: ignore[attr-defined]

        def scrub(text: str) -> str:
            return _pairs.scrub(text, values)

        for issue in _issues.ranked(record, only_open=False):
            if issue.get("demonstrated") is not True or issue.get("plan_conflict"):
                continue
            still = _issues.flagged_now(issue)
            checks[f"{FINDING}{issue.get('id')}"] = not still
            if not still:
                continue
            test = str(issue.get("test") or "")
            try:
                source = (self.quest_root / test).read_text(encoding="utf-8") if test else ""  # type: ignore[attr-defined]
            except OSError:
                source = ""
            text = ("A fault another model found in the code, which FI's test shows on your code:\n"
                    + _finding_block(issue, scrub))
            if source:
                # As the chat repair is given it (core/finding_repair.py): the test whole, so that it still runs.
                text += f"\nFI's test (it imports your files from the code folder):\n```python\n{source.rstrip()}\n```"
            if issue.get("failure"):
                text += "\nHow it failed: " + scrub(str(issue["failure"]))[:800]
            found.append(text)

    async def _gate_end_without_a_round(self, state: Any, py: Any, exec_env: Any, seed_path: Path, used: int,
                                        failing: list[str]) -> tuple[
            tuple[Any, str | None, bool] | None, list[str], dict[str, bool | None]]:
        """The known-answer gate run again on the code the agent's last round left, with no repair left to ask for: its own
        end decides the checks still failing (FI's referee, then on with each marked unconfirmed, or a commissioned study
        handed back). ``((the stop or None, the script as the gate left it, whether the gate rewrote it), [], {})``; when
        the gate still found a fault in the code, ``(None, what it found, {its check: False})``, and the caller sends it to
        the agent if it was never given it, else stops. The round's own judgement stays in the record; what the gate's end
        did is added to it (``gate_end``).

        When some of ``failing`` rest only on FI's reading of the code (:func:`is_reading`), the whole gate pass is made
        again with no round after it: each such finding is then written down with what it rests on, as it is with the chat
        writer's code (:mod:`core.stop_power`), the paper and QUALITY.md say it, and the study goes on; the known-answer
        checks end as above. Anything measured that the pass still finds is a fault of the code, as above."""
        readings = [c for c in failing if is_reading(c)]
        self._log.warning(  # type: ignore[attr-defined]
            "[implement] the coding agent's last round fixed none of the checks still failing (%s), and nothing else "
            "fails: FI makes its checks once more without asking the agent again, so " + (
                "what rests only on FI's reading of the code is written down and the study goes on"
                if len(readings) == len(failing) else
                "the plan's known-answer checks end as they do (FI's referee, then on with each marked unconfirmed)"
                if not readings else
                "the plan's known-answer checks end as they do (FI's referee, then on with each marked unconfirmed) and what "
                "rests only on FI's reading of the code is written down and the study goes on"),
            "; ".join(check_words(c) for c in failing if c not in (ORACLE_NODE, "known_answers")) or "the gate")
        if "protocol" in readings:
            self._write_down_protocol_reading(state)
        before = seed_path.read_text(encoding="utf-8") if seed_path.is_file() else ""
        package_before = self._package_snapshot()  # type: ignore[attr-defined]
        self._pending_return = None  # a hand-back of this run of the gate only (:meth:`_returned_stop`)
        found: list[str] = []
        checks: dict[str, bool | None] = {}

        async def gate_alone() -> tuple[Any, str | None, bool]:
            return None, await self._oracle_gate(state, py, exec_env, seed_path), False  # type: ignore[attr-defined]

        try:
            self._oracle_repairs_used, self._no_agent_round_after = used, True  # type: ignore[attr-defined]
            result = await self._gate_said(
                self._gate_pass(state, py, exec_env, seed_path) if readings else gate_alone(), found, checks)  # type: ignore[attr-defined]
            if result is None:
                note_gate_end(self.quest_root, "still finds a fault")  # type: ignore[attr-defined]
                return None, found, checks
            if readings:
                note_gate_end(self.quest_root, "went on" if result[0] is None else "stopped")  # type: ignore[attr-defined]
                return result, [], {}
            oracle_code = result[1]
        finally:
            self._oracle_repairs_used = None  # type: ignore[attr-defined]
            self._no_agent_round_after = False  # type: ignore[attr-defined]
        back = self._returned_stop()  # type: ignore[attr-defined]
        if back is not None:
            note_gate_end(self.quest_root, "handed back")  # type: ignore[attr-defined]
            return (back, None, False), [], {}
        rewrote = oracle_code is not None or (seed_path.is_file() and seed_path.read_text(encoding="utf-8") != before) or (
            self._package_snapshot() != package_before)  # type: ignore[attr-defined]
        if rewrote:
            # The code changed while the gate ran: read again as the gate pass reads a rewrite of its own
            # (Engine._gate_pass), before anything runs it.
            oracle_code, unchecked = await self._typed_results_stable(  # type: ignore[attr-defined]
                state, py, exec_env, seed_path, oracle_code)
            if unchecked is not None:
                note_gate_end(self.quest_root, "stopped on the changed code")  # type: ignore[attr-defined]
                return (unchecked, None, False), [], {}
            stop = self._code_problems_stop(state)  # type: ignore[attr-defined]
            if stop is not None:
                note_gate_end(self.quest_root, "stopped on the changed code")  # type: ignore[attr-defined]
                return (stop, None, False), [], {}
        note_gate_end(self.quest_root, "went on")  # type: ignore[attr-defined]
        return (None, oracle_code, rewrote), [], {}

    def _write_down_protocol_reading(self, state: Any) -> None:
        """What FI reads of the code against the plan's protocol, written down as a problem that was not repaired."""
        from . import protocol_check as _protocol_check

        differences = _protocol_check.check_repairable(self._protocol_of(state), self._scripts_on_disk())  # type: ignore[attr-defined]
        if differences:
            self._stop_for_protocol(differences)  # type: ignore[attr-defined]

    async def _gate_said(self, gate: Awaitable[tuple[Any, str | None, bool]], found: list[str],
                         checks: dict[str, bool | None]) -> tuple[Any, str | None, bool] | None:
        """One run of the checks that end at the first fault (``gate``): its result when the code passed, or when it is a
        stop that is not the code's to fix; else ``None``, with what it found added to ``found`` and ``checks``."""
        lines = _Lines()
        self._log.addHandler(lines)  # type: ignore[attr-defined]
        try:
            stop, oracle_code, repaired = await gate
        except RepairForAgent as asked:
            # The known-answer gate names the checks it sends back: each is judged on its own, so a round that fixes one of
            # two is progress (one check for the whole gate stopped a study whose round had fixed one of its two).
            sent = getattr(self, "_oracle_failing", ()) if asked.node == ORACLE_NODE else ()
            for name in sent or (asked.check,):
                checks[f"{ORACLE_NODE}:{name}" if sent else name] = False
            if sent:
                # a known-answer check counts as fixed only when the gate measured it passing, never by its absence (a
                # round stopped before the gate, or a check set aside, has not fixed it)
                for name in getattr(self, "_oracle_passing", ()):
                    checks.setdefault(f"{ORACLE_NODE}:{name}", True)
            found.append(f"{asked.what} did not pass.")
            if asked.node != FINDING_REPAIR:  # each shown fault is given whole from its record (:meth:`_shown_findings`)
                found.extend(without_numbers(line) for line in lines.lines[-6:])
            if asked.node == ORACLE_NODE:
                # FI's check of its own computation of the source's construction: the source's parameters, whole (they
                # are the source's, not the check's expected value, which the agent never sees)
                found.extend(getattr(self, "_oracle_agent_notes", ()))
            return None
        finally:
            self._log.removeHandler(lines)  # type: ignore[attr-defined]
        if stop is None:
            return None, oracle_code, repaired
        result = stop.get("exec_result") or {}
        if stop.get("exec_give_up_reason"):
            return stop, None, False   # a stop that is not the code's (a plan's fault, FI's limit)
        text = str(result.get("stderr_tail") or "").strip()
        if result.get("directive"):
            # A check before the run sent the code back with what it found (FI's small run, the layout of the code
            # folder, a stub of FI's): the code did not run, and the finding is the check's own text, whole. Each
            # check is its own (``before_run:<check>``), so a round that fixes one and meets the next is progress.
            checks[before_run_check(result.get("check"), text)] = False
            found.append(shorten_middle(text, FINDING_CHARS)
                         or "A check of the code before the run sent it back without saying why.")
        else:
            checks["run"] = False
            found.append(f"Running the code failed (exit code {result.get('returncode', '?')}): "
                         + (shorten_middle(text, FINDING_CHARS) or "it printed no error message."))
        return None

    async def _agent_judge(self, state: Any, py: Any, exec_env: Any, seed_path: Path) -> tuple[
            tuple[Any, str | None, bool] | None, list[str], dict[str, bool | None]]:
        """FI's checks of the code the agent left, every repair turned into a report. ``(the gate's result when the code
        passed, or a stop that is not the code's to fix; what the checks found; each check's result: True passed, False
        failed, None not judged)``. The gate stops at the first check that fails, so only that one of its checks is seen."""
        from . import code_checks as _code_checks

        from . import split_run as _split_run

        found: list[str] = []
        checks: dict[str, bool | None] = {}
        self._fi_own_findings = []  # type: ignore[attr-defined]
        # A round that left no script (it ran out of time before writing one) is a finding for the next round: the
        # checks below read the script, and one real round that wrote nothing in its 20 minutes stopped the quest there.
        # It is its own check (CODE_WRITTEN), not a failed run: the round that then writes the script has made progress.
        if not (self.quest_root / "code" / _split_run.ANALYSIS_NAME).is_file():  # type: ignore[attr-defined]
            checks[CODE_WRITTEN] = False
            found.append(f"There is no `{_split_run.ANALYSIS_NAME}` in the folder: the code was not written. Write "
                         f"`{_split_run.ANALYSIS_NAME}` (and `{_split_run.SIMULATE_NAME}` where the plan needs it) "
                         "first, then run it on a small case; keep each of your own runs short.")
            return None, found, checks
        checks[CODE_WRITTEN] = True
        # A quest whose simulation FI runs itself (execution.split_analysis): the code is not the study's until
        # simulate.py defines the function FI calls for each setting. One script passes none of the checks that need it
        # (FI running a check's case itself, FI's record of every trial), so it is sent back, not run as it is.
        if self._split_on(state):  # type: ignore[attr-defined]
            from . import trial_runner as _trials

            simulate = self.quest_root / "code" / _split_run.SIMULATE_NAME  # type: ignore[attr-defined]
            entries = _trials.entries(simulate) if simulate.is_file() else set()
            if not ({"run_cell", "run_trial"} & set(entries)):
                checks["two_scripts"] = False
                found.append(
                    f"`{_split_run.SIMULATE_NAME}` "
                    + ("is missing" if not simulate.is_file() else "defines neither `run_cell(cell)` nor "
                       "`run_trial(cell, trial_id, seed)`")
                    + ": this study keeps the simulation apart from the analysis, and FI calls the simulation's "
                    f"function itself for every setting. Move the computation of one setting into `{_split_run.SIMULATE_NAME}` "
                    "as `run_cell(cell)` (no randomness) or `run_trial(cell, trial_id, seed)` (with randomness), with no "
                    f"loop over settings and no `__main__` block, and make `{_split_run.ANALYSIS_NAME}` read FI's record "
                    "of the trials (the path in `FI_TRIALS`), as the section on two scripts above says.")
                return None, found, checks
        # The plan's protocol held against the code, as the chat writer's code is (Engine._enforce_protocol): the agent's
        # code was never compared with it, so no agent quest could show that its script follows the plan.
        settled = getattr(self, "_settled_readings", frozenset())
        if self._agent_protocol(state, [] if "protocol" in settled else found, checks):
            if "protocol" not in settled:
                return None, found, checks
            self._write_down_protocol_reading(state)
        result = await self._gate_said(self._gate_pass(state, py, exec_env, seed_path), found, checks)  # type: ignore[attr-defined]
        if result is not None:
            return result, [], {}
        self._shown_findings(state, found, checks)
        try:
            # The known-answer checks are judged once, by the gate: its own word on whose fault each failing one is (and its
            # measurement of this very code) goes with them, so a check it settled is never sent back as the code's.
            verdicts = await _code_checks.check_code(
                self.quest_root, self._protocol_block(state), executor=self.executor, python=py,  # type: ignore[attr-defined]
                env=exec_env if isinstance(exec_env, dict) else None, log=self._log,  # type: ignore[attr-defined]
                design=state.get("design") if isinstance(state.get("design"), dict) else None,
                gate=self._known_answers_from_gate(seed_path),  # type: ignore[attr-defined]
                # which function implements each equation: the outline's, as the engine's own equation test reads it
                equation_names=self._outline_equation_names(state))  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 -- the gate's own finding is reason enough
            self._log.info("[implement] FI's list of the code's faults could not be made (%r)", exc)  # type: ignore[attr-defined]
            verdicts = []
        coder = await self._code_agent()
        fi_own: list[str] = []
        for v in verdicts:
            # A fault in a file the agent may not change (FI's own copies, the tests FI writes) cannot be cleared by it: it
            # is FI's finding, kept and disclosed, and neither sent to the agent nor counted as a check it fails.
            files = verdict_files(v.details) if v.passed is False else set()
            if files and not any(coder.may_edit(f) for f in files):
                fi_own.append(f"{check_words(v.check)}: {v.says} (in {', '.join(sorted(files))}, which the coding agent may "
                              "not change)")
                continue
            if checks.get(v.check) is not False:
                checks[v.check] = v.passed
            for item, ok in item_results(v).items():
                if checks.get(item) is not False:
                    checks[item] = ok
            if v.passed is False and v.check not in settled:
                found.append(v.says)
        self._fi_own_findings = fi_own  # type: ignore[attr-defined]
        for line in fi_own:
            self._log.warning("[implement] FI's own finding, not the coding agent's to fix: %s", line)  # type: ignore[attr-defined]
        return None, found, checks

    async def _agent_build(self, state: Any, py: Any, exec_env: Any, seed_path: Path, *,
                           layout: tuple[bool, frozenset[str]] | None = None) -> tuple[Any, str | None, bool]:
        """The checks before the run in agent mode, in place of ``Engine._gate_pass`` and with its result: the agent fixes
        what FI's checks find, round by round, until they pass, the rounds or the time run out, or the rounds stop making
        progress (:func:`compare_rounds`) on what the agent was given; then the honest stop names what still fails. A round is
        never undone: FI's checks judge the code the last round that ended left.

        ``layout`` is how the code was laid out when the run step set up (``Engine._script_layout``: one script or two, the
        function simulate.py gives). When a round changes it, :data:`LAYOUT_CHANGED` is returned before the checks judge
        the new code: the runner, the script the checks run and whether FI runs the trials were all set up for the old
        layout, and the checks made on them judged code FI would not run that way."""
        coder = await self._code_agent()
        self._repairs_go_to = "agent"
        await self._give_again(coder)
        while True:
            if layout is not None and self._script_layout(state) != layout:  # type: ignore[attr-defined]
                return LAYOUT_CHANGED, None, False
            # the known-answer gate's repairs the rounds before this one used (a round judged again on a resume is not one)
            n = int(coder.last_ended().get("n") or 0) or coder.rounds_made()  # the round whose code is judged
            used = oracle_rounds(self.quest_root, before=n)  # type: ignore[attr-defined]
            # No round of the agent's can follow this judgement (the same limits as the stop below): a repair the gate asked
            # for now could only end the study, so the gate takes its own end instead (a real study's last fix round was
            # spent while the gate still had a repair to ask for, and the study stopped on a check the plan worked out).
            last = self._no_round_left(coder)
            try:
                self._oracle_repairs_used, self._no_agent_round_after = used, last  # type: ignore[attr-defined]
                self._oracle_round_now = n  # type: ignore[attr-defined]
                self._settled_readings = settled_readings(self.quest_root, n)  # type: ignore[attr-defined]
                passed, found, checks = await self._agent_judge(state, py, exec_env, seed_path)
            finally:
                # this judgement's only: a gate run after the loop (a check run again later) counts from the record
                self._oracle_repairs_used = None  # type: ignore[attr-defined]
                self._oracle_round_now = None  # type: ignore[attr-defined]
                self._settled_readings = frozenset()
                self._no_agent_round_after = False  # type: ignore[attr-defined]
            if passed is None:
                checks = {**second_versions_agreed(self.quest_root), **checks}  # type: ignore[attr-defined]
            earlier = [r for r in judged_rounds(self.quest_root) if r[0] < n]  # type: ignore[attr-defined]
            new = first_seen(earlier, checks)
            if passed is None:
                checks = with_missing_items(earlier, checks)  # recorded so, for the rounds after this one too
            compared = compare_rounds(earlier, checks) if passed is None else None
            note_judgement(self.quest_root, claimed=coder.last_message, found=found, passed=passed is not None  # type: ignore[attr-defined]
                           and passed[0] is None, checks=checks if passed is None else None, compared=compared,
                           fi_own=list(getattr(self, "_fi_own_findings", None) or []), checks_done=True)
            if passed is not None:
                if passed[0] is None:
                    self._log.info("[implement] FI's checks pass the coding agent's code")  # type: ignore[attr-defined]
                return passed
            broke = [check_words(c) for c in compared["newly_failed"]]
            if broke:
                self._log.warning("[implement] the coding agent's last round broke what passed before, so it is not "  # type: ignore[attr-defined]
                                  "progress: %s", "; ".join(broke))
            # The last earlier round that ended by itself broke a check, and this is its one round to put it back (a round
            # stopped at its limit in between is not that round).
            ended = [r for r in earlier if not round_was_capped(self.quest_root, r[0])]  # type: ignore[attr-defined]
            after_break = bool(ended) and bool(_record_round(self.quest_root, ended[-1][0]).get("newly_failed"))  # type: ignore[attr-defined]
            progress = bool(compared["newly_passed"]) and not broke
            # A round stopped at its time limit did not end: what it left is judged and sent back, but it is not the
            # agent's finished attempt, so it gets the next round (two real rounds stopped at the limit before the script
            # was written ended a study as "no progress" with three of its five rounds unused).
            capped = round_was_capped(self.quest_root, n)  # type: ignore[attr-defined]
            # A fault seen for the first time was never given to the agent, so the round did not fail to fix it: it is sent
            # while a round is left. (One beside a check the round broke is taken as the round's own doing.)
            excused = capped or (bool(new) and not broke)
            why = ""
            if earlier and not compared["newly_passed"] and not excused:
                why = "its last round made no check of FI's pass that failed before"
            elif earlier and after_break and not progress and not excused:
                why = "its round to put back what it broke was not progress either"
            elif coder.fixes_left() <= 0:
                why = f"all {coder.total_rounds} of its rounds are used (round {coder.rounds_made()} of {coder.total_rounds})"
            elif fixes_before_the_run(self.quest_root) >= FIX_ROUNDS:  # type: ignore[attr-defined]
                why = (f"its {FIX_ROUNDS} round(s) of fixes before the run are used (round {coder.rounds_made()} of {coder.total_rounds}; "
                       f"the last {AFTER_FREEZE_ROUNDS} is kept for a failure of the study's own run)")
            elif seconds_used(self.quest_root) >= TOTAL_S:  # type: ignore[attr-defined]
                why = f"its {TOTAL_S // 60} minutes for the code are used"
            if why and capped:
                why += f" (its last round was stopped at its limit of {round_limit_words(coder.timeout_s)})"
            if why and coder.cut_off() is not None:
                why += " (FI was stopped while its last round ran, so that round left nothing)"
            failing = [c for c, v in checks.items() if v is False]
            # With no round left (``last``) the gate has already ended on this code, so only readings, which the protocol
            # check leaves to this branch, are made once more.
            only_readings = bool(failing) and all(is_reading(c) for c in failing)
            if why and failing and (not last or only_readings) and all(_gate_check(c) or is_reading(c) for c in failing):
                # The rounds made no progress and the only checks still failing are the known-answer gate's, or rest only
                # on FI's reading of the code: the checks are made once more with no round after it, so the gate's checks
                # end as its own do (FI's referee, then on with each marked unconfirmed), and a reading is written down and
                # the study goes on (core/stop_power.py), rather than the study stopping one round before that end. When
                # only the gate's checks fail, only the gate runs again: every other check passed on this very code.
                result, late, late_checks = await self._gate_end_without_a_round(state, py, exec_env, seed_path, used, failing)
                if result is not None:
                    return result
                late = [f for f in late if f not in found]
                if not last and first_seen([*earlier, (n, checks)], late_checks):
                    # The pass got further than the round's judgement, which had ended at what it wrote down, and found a
                    # fault the agent was never given: it is sent, alone (what was written down is not asked about again).
                    self._log.info("[implement] those checks found a fault the coding agent was not given before, and it "  # type: ignore[attr-defined]
                                   "has a round left: the fault goes to it")
                    checks = with_missing_items(earlier, {**checks, **late_checks})
                    note_judgement(self.quest_root, claimed=coder.last_message, found=[*late, *found], passed=False,  # type: ignore[attr-defined]
                                   checks=checks, compared=compared)
                    note_gate_end(self.quest_root, "found a fault the agent was not given before",  # type: ignore[attr-defined]
                                  settled=sorted({reading_check(c) for c in failing if is_reading(c)}))
                    why, found, checks = "", late, late_checks
                else:
                    found = [*found, *late]
            if why:
                still = [check_words(c) for c in compared["still_broken"]]
                if still:
                    why += " (passed in an earlier round and fails now: " + "; ".join(still) + ")"
                text = ("FI's checks still find faults in the coding agent's code, and " + why + ": "
                        + "; ".join(one_line(f) for f in found if f.strip()))
                if getattr(self, "_fi_own_findings", None):
                    text += (" FI's own findings, which the agent may not change and which did not count against it: "
                             + "; ".join(self._fi_own_findings)[:800])  # type: ignore[attr-defined]
                stop = self._stop_before_run(text, "cannot_repair", tried=[  # type: ignore[attr-defined]
                    "the coding agent wrote the code and fixed what FI's checks found, round by round",
                    *[one_line(f) for f in found[:3] if f.strip()]])
                # every finding whole, for needs/STUCK.json (the stop's line above is the short form)
                stop["exec_result"]["cannot_repair_findings"] = findings_for_record(found)
                return stop, None, False
            if broke:
                found.insert(0, "Your last round broke what passed before (" + "; ".join(broke) + "). Put it back "
                             "while you keep what you fixed: a round that breaks a check that passed is not progress.")
            if capped:
                found.insert(0, stopped_note(coder.timeout_s))
            # A round FI did not keep (its code reached outside its folder) says why, first: the checks only see that no
            # code is there, and a live agent told only that wrote the same code again.
            outside = coder.last_cheats()
            if outside:
                found.insert(0, "FI did not keep your last round, because its code reaches outside its folder: "
                             + "; ".join(outside[:6]) + ". FI keeps no round whose code reads or writes outside the "
                             "folder you are given (no path it opens into the home folder, no absolute path, no `..` "
                             "in a path): write it "
                             "again without that.")
            else:
                held = coder.last_not_kept()
                if held:
                    found.insert(0, "FI did not keep your last round: " + "; ".join(held[:6]) + ". Leave a file FI "
                                 "cannot read as it is in code/ (or remove it if the code does not need it), and make "
                                 "the change in Python or a plain text or data file instead.")
            self._log.info("[implement] FI's checks found %d problem(s) in the coding agent's code; sending them back to "  # type: ignore[attr-defined]
                           "it", len(found))
            # A round that has only the run's failure to fix is limited to the code the traceback names; a round with
            # other findings (the checks before the run) is not, since FI cannot name their place.
            failing = [c for c, ok in checks.items() if ok is False]
            only_run = len(failing) == 1 and (failing[0] == "run" or failing[0].startswith(BEFORE_RUN))
            await self._give_round(coder, "\n\n".join(found), only_run, n)

    def _no_round_left(self, coder: _agent_coder.AgentCoder) -> bool:
        """The agent can be given no further round before the run: the rounds or the time for the code are used."""
        return (coder.fixes_left() <= 0 or fixes_before_the_run(self.quest_root) >= FIX_ROUNDS  # type: ignore[attr-defined]
                or seconds_used(self.quest_root) >= TOTAL_S)  # type: ignore[attr-defined]

    def _judged_on(self, coder: _agent_coder.AgentCoder) -> str:
        """What a judgement of the code rests on that a person may change while the quest is stopped: the agent's files and
        ``plan.md``."""
        try:
            plan = (self.quest_root / "plan.md").read_bytes()  # type: ignore[attr-defined]
        except OSError:
            plan = b""
        return coder.code_stamp() + ":" + hashlib.sha256(plan).hexdigest()

    async def _give_round(self, coder: _agent_coder.AgentCoder, feedback: str, only_run: bool, judged: int) -> None:
        """One round of the agent for what the judgement of round ``judged`` found. All it is given is in the round's record
        (``sent``) before the agent starts, so that a round that is cut off can be given again as it was: some of FI's
        checks send a fault once in a quest, and would not find it a second time."""
        plan = self._plan_for_the_agent()
        news, known = self._plan_changes(plan)
        if news:
            only_run = False                # what changed in the plan can sit anywhere in the code
            if news not in feedback:        # a round given again holds it already
                feedback = f"{news}\n\n{feedback}"
            self._log.info("[implement] the plan changed since the coding agent was given it: it is told what")  # type: ignore[attr-defined]
        scope = _agent_scope.scope_from_traceback(feedback, self.quest_root) if only_run else None  # type: ignore[attr-defined]
        result = await _agent_scope.scoped_continue(coder, feedback, scope, self._log, marks={"sent": {  # type: ignore[attr-defined]
            "feedback": feedback, "only_run": only_run, "judged_round": judged, "judged_on": self._judged_on(coder)}})
        # A round that broke off, or that FI threw away, brought nothing in line: the next one is told again.
        if news and result.ok and not (coder.last_cheats() or coder.last_not_kept()):
            coder.add_to_task(news)         # a new session starts from the task
            _plan_news.save(self.quest_root, known, str(_plan_news.load(self.quest_root).get("task") or ""))  # type: ignore[attr-defined]

    def _plan_for_the_agent(self) -> dict[str, str]:
        """The plan as it is now, part by part, as the coding agent may see it (:mod:`core.plan_news`); empty when it cannot
        be read."""
        from . import plan as _plan

        try:
            design = _plan.parse(_plan.plan_path(self.quest_root).read_text(encoding="utf-8")).design  # type: ignore[attr-defined]
        except OSError:
            design = None
        if not isinstance(design, dict):
            return {}
        seen = json.loads(self._code_design_block({"design": design}))  # type: ignore[attr-defined]
        seen.pop("proposed_by_the_methodology_audit_not_applied", None)  # no part of the plan
        return _plan_news.parts(seen)

    def _plan_changes(self, plan: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
        """What changed in the plan since the coding agent was given it, as it is told it, and the plan it knows once it was
        told; ``""`` when nothing did, or when FI did not keep what the agent was given (a quest an older FI began)."""
        known = _plan_news.load(self.quest_root).get("parts")  # type: ignore[attr-defined]
        plan = self._plan_for_the_agent() if plan is None else plan
        if not known or not plan:
            return "", {}
        news, parts = _plan_news.told(_plan_news.changes(known, plan))
        return news, {**{k: v for k, v in known.items() if k not in parts}, **{k: plan[k] for k in parts if k in plan}}

    async def _give_again(self, coder: _agent_coder.AgentCoder) -> None:
        """The quest was stopped while a round before the run was running: the round left no work and is not judged. What it
        was given goes to the agent again, while a round is left and the code and the plan are as they were; otherwise the
        code is judged again as the last round that ended left it."""
        cut = coder.cut_off()
        if cut is None:
            return
        sent = cut["sent"] if isinstance(cut.get("sent"), dict) else {}
        again = (bool(sent.get("feedback")) and sent.get("judged_round") == coder.last_ended().get("n")
                 and sent.get("judged_on") == self._judged_on(coder) and not self._no_round_left(coder))
        self._log.warning("[implement] FI was stopped while round %s of the coding agent ran, so that round is not judged: %s",  # type: ignore[attr-defined]
                          cut.get("n"), "what it was asked to fix goes to the agent again" if again else
                          "FI checks the code again as the last round that ended left it")
        if again:
            await self._give_round(coder, str(sent["feedback"]), bool(sent.get("only_run")), int(sent["judged_round"]))

    # -- after the freeze ------------------------------------------------------------------------------------------------

    async def _reflect_by_agent(self, state: Any, iters: int, bump: int, returncode: str, stdout: str,
                                exec_result: dict[str, Any], spent: dict[str, Any], *, own_failure: str = "", tag: str = "",
                                attempt: int | None = None, beyond: list[Any] | None = None) -> dict[str, Any]:
        """A failed run in agent mode: one round of the agent with what the run said, in place of the chat repair. After
        the freeze the agent has :data:`AFTER_FREEZE_ROUNDS` round(s); then the failure stands, as in chat mode. ``tag``:
        what the repair is for when it has a budget of its own (the history entry says so); ``attempt``: its number in
        the one sequence of repairs (default ``iters + 1``). ``beyond``: the run gave its results and all FI asks about is these
        values outside the range the plan expected. Such a range is the plan's estimate, so the run is no failure: the
        agent repairs the code, or changes nothing and the values are kept and marked, and unchanged code is not run again."""

        def ends(why: str) -> dict[str, Any]:
            """No repair came: a failed run's failure stands, and a run with results keeps them (``beyond`` is marked)."""
            if beyond:
                self._log.warning("[execute_reflect] %s; the run's results are kept, and %d value(s) outside the range the "  # type: ignore[attr-defined]
                                  "plan expected are marked", why, len(beyond))
                # As when the repairs are used up: the run goes on to the analysis.
                last = self.config.engine.exec_reflect_max_iterations  # type: ignore[attr-defined]
                spent_up = {**spent, "exec_reflect_iter": max(iters, last)}
                if iters < last and self._seeds_left_out(state):  # type: ignore[attr-defined]
                    # The other seeds waited for a repair: the same code runs once more, with them, and no repair is left.
                    # What is done with each value is decided on that run's results, not on the ones it replaces.
                    return {**spent_up, "exec_patch_pending": True}
                return {**spent_up, **self._bounds_after_repairs(state, beyond)}  # type: ignore[attr-defined]
            why += "; the run's failure stands"
            self._log.warning("[execute_reflect] %s", why)  # type: ignore[attr-defined]
            return {**spent, "exec_give_up_reason": why}

        frozen = _frozen.load(self.quest_root) is not None  # type: ignore[attr-defined]
        # A round for this that was cut off (FI was stopped while it ran) repaired nothing: it is given again while a round of
        # the agent's total is left, as one stopped at its limit is (below).
        again = frozen and repair_cut_off_after_freeze(self.quest_root) and (await self._code_agent()).fixes_left() > 0  # type: ignore[attr-defined]
        if frozen and after_freeze_rounds(self.quest_root) >= AFTER_FREEZE_ROUNDS and not again:  # type: ignore[attr-defined]
            kept = self._result_check_gave_up(state)  # type: ignore[attr-defined]
            if kept is not None:  # a run the results check sent back keeps its results
                return {**spent, **kept}
            return ends("the coding agent's round after the freeze is used")
        coder = await self._code_agent()
        if frozen and coder.fixes_left() <= 0:
            # A failure before the freeze (FI timing the scan, the small run) may take the last round of the count. The
            # study's own run still has its round: without it hours of runs ended on a fault nobody was asked to repair.
            coder.max_fixes = coder.fixes_made() + AFTER_FREEZE_ROUNDS - after_freeze_rounds(self.quest_root)  # type: ignore[attr-defined]
        # ``stdout`` is FI's own account of the run with what was printed already cut to fit: cut again from the front, it lost
        # the values it was about.
        feedback = (("FI ran the code: it ended without an error and gave its results, and some values are outside the range "
                     "the plan expected.\n\n" if beyond else
                     f"FI ran the code and the run did not give a usable result (exit code {returncode}).\n\nWhat it printed (end):\n")
                    + f"{stdout}\n\nErrors (end):\n"
                    f"{str(exec_result.get('stderr_tail') or '')[-2000:]}")
        feedback = own_failure + feedback  # the failed function's own failure from FI's record (worded by its template)
        scope = _agent_scope.scope_from_traceback(feedback, self.quest_root)  # type: ignore[attr-defined]
        whole, last = coder.timeout_s, [coder.timeout_s]  # the limit of a round, and of the last one

        async def one_round(text: str) -> Any:
            """When only the analysis failed, a round that ends while the study still has time to run it again."""
            again = exec_result.get("analysis_s") if exec_result.get("failed_script") == _ANALYSIS_NAME else None
            room = self._time_room_s() if again is not None else None  # type: ignore[attr-defined]
            if room is not None:
                last[0] = min(whole, max(MIN_ROUND_S, room - float(again)))
                if last[0] < whole:
                    text += (f"\n\nThe study has little time left: this round is stopped after "
                             f"{round_limit_words(int(last[0] // 60) * 60)}. Correct what failed and nothing else.")
            coder.timeout_s = last[0]
            try:
                return await _agent_scope.scoped_continue(coder, text, scope, self._log,  # type: ignore[attr-defined]
                                                          marks={"after_freeze": True} if frozen else None)
            finally:
                coder.timeout_s = whole

        stamp = coder.code_stamp()
        result = await one_round(feedback)
        # A round stopped at its limit did not end: while a round is left it gets the next one, told to continue from
        # what it left (as before the run, AgentBuildMixin._agent_build).
        def time_left() -> bool:
            return seconds_used(self.quest_root) < TOTAL_S and last[0] >= whole  # type: ignore[attr-defined]

        while result.timed_out and not result.cheats and not result.not_kept and coder.fixes_left() > 0 and time_left():
            self._log.info("[execute_reflect] the coding agent's round was stopped at its limit; it continues in the "  # type: ignore[attr-defined]
                           "next round")
            result = await one_round(stopped_note(last[0]) + "\n\n" + feedback)
        if result.timed_out and not result.cheats and not result.not_kept and not time_left():
            # the same bound as before the run (AgentBuildMixin._agent_build): no round starts once the time is used
            kept = self._result_check_gave_up(state)  # type: ignore[attr-defined]
            if kept is not None:  # a run the results check sent back keeps its results
                return {**spent, **kept}
            return ends(
                f"{'the study has' if last[0] < whole else f'its {TOTAL_S // 60} minutes for the code are used and it has'} "
                f"no time for another round (its last round was stopped at its limit of {round_limit_words(int(last[0] // 60) * 60)})")
        if result.exhausted:
            kept = self._result_check_gave_up(state)  # type: ignore[attr-defined]
            if kept is not None:  # a run the results check sent back keeps its results
                return {**spent, **kept}
            return ends("the coding agent's rounds are used")
        if not result.ok:  # the round did not finish, or FI undid it (invalid Python, a file it could not put back)
            return ends(f"the coding agent's round did not give usable code ({(result.error or 'no message').strip()[:150]})")
        note_judgement(self.quest_root, claimed=result.message, found=[feedback.splitlines()[0]], passed=False,  # type: ignore[attr-defined]
                       after_freeze=frozen)
        history = list(state.get("exec_reflect_history") or [])
        if beyond and coder.code_stamp() == stamp:
            # The agent changed nothing: the same code would give the same values, so the run is not made again.
            from .engine_base import _stand_quantity

            stand = self._values_that_stand(state, {"values_stand": _agent_stands(result.message)}, beyond)  # type: ignore[attr-defined]
            stood = self._let_stand(state, stand, beyond, history,  # type: ignore[attr-defined]
                                    attempt if attempt is not None else iters + 1) if stand else {}
            if {_stand_quantity(v) for v in beyond} <= set(stand):
                return {**spent, **stood}
            # Some are not said to be right (or may not be: one beyond its physical bound is left out): no repair came.
            return {**stood, **ends("the coding agent looked at the values and changed nothing")}
        history.append({**({"for": tag} if tag else {}), "iter": attempt if attempt is not None else iters + 1,
                        "returncode": exec_result.get("returncode"),
                        "stderr_tail": str(exec_result.get("stderr_tail") or "")[-400:],
                        "patch_summary": "the coding agent fixed the code"})
        code_path = self.quest_root / "code" / "experiment.py"  # type: ignore[attr-defined]
        patch: dict[str, Any] = {**spent, "exec_reflect_iter": iters + bump, "exec_reflect_history": history,
                                 "exec_patch_pending": True}
        if code_path.is_file():
            patch["code"] = code_path.read_text(encoding="utf-8")
        return patch

    def _agent_failure_as_run(self, asked: RepairForAgent, lines: list[str]) -> dict[str, Any]:
        """A check outside the checks before the run asked for a repair: a failed run, for the agent's round in the repair
        step."""
        text = "\n".join([f"{asked.what} did not pass.", *(without_numbers(x) for x in lines[-6:])])
        return self._code_review_failed_run(text)  # type: ignore[attr-defined]


def _with_round_limit(template: Any, keep: bool) -> Any:
    """The agent's prompt template as it is (``keep``), or without its line that states a round's time limit: the text a
    quest saved before that line existed was hashed from."""
    from string import Template

    if keep:
        return template
    return Template("".join(line for line in template.template.splitlines(keepends=True) if "$round_limit" not in line))


def _agent_stands(message: str) -> dict[str, str]:
    """The values the agent's last message says are right as they are (:data:`VALUE_STANDS` lines), with the reason."""
    out: dict[str, str] = {}
    for line in (message or "").splitlines():
        text = line.strip().strip("`*- ")
        if text.upper().startswith(VALUE_STANDS):
            name, _, why = text[len(VALUE_STANDS):].strip().partition(" ")
            if name.strip("`*:,") and why.strip(" -:\u2013\u2014"):
                out[name.strip("`*:,")] = why.strip(" -:\u2013\u2014")
    return out


def _agent_deps(message: str) -> list[str]:
    """The packages the agent's last message names on a ``DEPS:`` line, read as a chat reply's are (only what pip can be
    asked for: ``engine_base._deps_from_tail``)."""
    from .engine_base import _deps_from_tail

    out: list[str] = []
    for line in (message or "").splitlines():
        if line.strip().upper().startswith("DEPS:"):
            out.extend(_deps_from_tail(line.strip()))
    return out

