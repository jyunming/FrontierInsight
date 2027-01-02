"""The quest's quality report: where it went wrong, who caught it, what was fixed, and what it cost.

``QUALITY.md`` (plain words, at the quest root) and ``.fi/quality.json`` (the same, structured) are written at every stop
a quest reaches: finished, an honest stop, a pause, a crash (``Engine.run``'s last step calls :func:`write_quietly`). The
report only READS records FI already wrote (the model-call log, the audit trace, the checks' own files, ``needs/``,
``paper/``); it never calls a model, never changes the quest, and a missing or old-format file just leaves its row
shorter. The suggestions are rules over those records (each one names the record line it comes from), not a model's
opinion.

``fi tools quality <folder>...`` reads the same records (or ``.fi/quality.json``) of many quests and prints one row per
quest so configurations can be compared (:func:`table`).
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from . import review_pairs as _pairs
from . import stop_power as _stop_power

SCHEMA = "fi.quality/v1"
STAGES = ("plan", "checks", "design", "code", "run", "analysis", "paper", "review")
STAGE_NAME = {"plan": "Plan", "checks": "Checks", "design": "Design", "code": "Code", "run": "Run",
              "analysis": "Analysis", "paper": "Paper", "review": "Review"}
#: Which stage a model call belongs to (the step name, without any ``.suffix``). The ``ideate`` steps are an earlier
#: FI's, in the record of a quest it ran.
_NODE_STAGE = {
    "clarify": "plan", "ideate": "plan", "ideate_query": "plan", "ideate_reflect": "plan", "ideate_tournament": "plan",
    "literature_query": "plan", "literature_foundational": "plan", "literature_screen": "plan", "source_router": "plan",
    "select_skills": "plan", "plan": "plan", "plan_revise": "plan", "plan_criteria": "plan", "plan_contract": "plan",
    "oracle_review": "checks", "implement_oracle": "checks", "oracle_recompute": "checks",
    "design": "design", "design_self_critique": "design", "design_review": "design",
    "implement_outline": "code", "implement": "code", "implement_body": "code", "implement_function": "code",
    "implement_function_repair": "code", "implement_module_repair": "code", "code_review_repair": "code",
    "code_review": "code", "oracle_review.code": "code", "code_review.repair": "code", "oracle_review.code.repair": "code",
    "code_review.finding_test": "code", "oracle_review.code.finding_test": "code",
    "oracle_review.topic": "plan", "breakdown": "plan",
    "execute_reflect": "run", "improve": "run",
    "analyze": "analysis", "cross_check": "analysis",
    "write": "paper", "figures": "paper", "claim_check": "paper", "citation_check": "paper",
    "oracle_review.citations": "paper",
    "review": "review",
}
#: The steps that write a stage's work, and the steps that read it (the step a person routes with
#: ``provider.node_models.<step>``).
_WRITERS = {"plan": ("plan", "plan_revise"), "checks": ("implement_oracle",), "design": ("design",),
            "code": ("implement", "implement_outline", "implement_body", "implement_function",
                     "implement_function_repair", "implement_module_repair", "code_review_repair"),
            "run": ("execute_reflect", "improve"), "analysis": ("analyze",), "paper": ("write", "figures"),
            "review": ("review",)}
_READERS = {"plan": ("oracle_review.topic",), "checks": ("oracle_review", "oracle_recompute"),
            "design": ("design_review", "design_self_critique"), "code": ("code_review", "oracle_review.code"),
            "analysis": ("cross_check",), "paper": ("claim_check", "citation_check", "oracle_review.citations")}
#: A stage's step to name when a person asks for another model to write (or read) it.
_KEY = {"plan": "plan", "checks": "oracle_review", "design": "design", "code": "implement", "run": "execute_reflect",
        "analysis": "analyze", "paper": "write", "review": "review"}
_RECORD_FILES = ("model_calls.jsonl", "audit.jsonl", "oracle_review.json", "code_review.json", "equation_tests.json",
                 "function_steps.json", "second_impl.json", "oracle_corrections.json")


def _is_choice(text: str) -> bool:
    """A record's advice is quoted only when it is a genuine choice (a model, more time), never a request to fix code or
    edit a file: people do not debug."""
    low = text.lower()
    if any(w in low for w in ("fix ", "edit", "debug", "script", "code", "file", "rewrite", "by hand", "yourself", "patch")):
        return False
    return any(w in low for w in ("model", "provider.", "timeout", "time limit", "more time", "faster"))


# ----------------------------------------------------------------------------------------------------- reading

def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    out.append(row)
    except OSError:
        pass
    return out


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _one(text: Any, limit: int = 160) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _epoch(ts: Any) -> float | None:
    if isinstance(ts, (int, float)):
        return float(ts)
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _stage_of(node: str) -> str | None:
    node = str(node or "")
    return _NODE_STAGE.get(node) or _NODE_STAGE.get(node.split(".")[0])


def _reads(stage: str, node: Any) -> bool:
    """Whether a call of ``node`` is a reviewer's call for ``stage`` (``oracle_review.code`` is the code's, not the
    plan's checks'; any other ``oracle_review.<x>`` is the checks')."""
    node = str(node or "")
    names = _READERS.get(stage, ())
    return node in names or (node.split(".")[0] in names and node not in _NODE_STAGE)


def _model_name(row: dict[str, Any]) -> str:
    return str(row.get("served_model") or row.get("requested_model") or row.get("model") or "").strip()


def _who(row: dict[str, Any]) -> str:
    model = _model_name(row)
    provider = str(row.get("provider") or "").strip()
    return f"{provider}/{model}" if provider and model else (model or provider or "unknown")


class _Quest:
    """Every record of one quest, read once. Any of them may be missing."""

    def __init__(self, root: Path) -> None:
        self.root = root
        fi = root / ".fi"
        # A study run one step at a time (core/rerun_from.py ALONE): the report is of the study, so the model calls and
        # the trace events of the steps before this one (kept in .fi/earlier/) come first. ``audit`` stays this folder's
        # own trace (when its run began, its quest id); ``study_audit`` is the whole study's.
        from . import rerun_from as _rerun_from

        self.calls = [*_rerun_from.earlier_lines(root, "model_calls.jsonl"), *_jsonl(fi / "model_calls.jsonl")]
        self.audit = _jsonl(fi / "audit.jsonl")
        self.study_audit = [*_rerun_from.earlier_events(root), *self.audit]
        self.oracle_review = _dict(_json(fi / "oracle_review.json"))
        self.code_review = _dict(_json(fi / "code_review.json"))
        self.equation_tests = _dict(_json(fi / "equation_tests.json"))
        self.function_steps = _dict(_json(fi / "function_steps.json"))
        self.second_impl = _dict(_json(fi / "second_impl.json"))
        self.oracle_corrections = _dict(_json(fi / "oracle_corrections.json"))
        self.search_asked = _dict(_json(fi / "search_block_asked.json"))
        self.protocol_asked = _dict(_json(fi / "protocol_part_asked.json"))
        self.contract_parts = _dict(_json(fi / "contract_parts.json"))
        self.pilot = _dict(_json(fi / "pilot_check.json"))
        self.cannot_repair = _dict(_json(fi / "cannot_repair.json"))
        self.trial_checks = _dict(_json(fi / "trial_checks.json"))
        self.drafted_asked = _dict(_json(fi / "drafted_parts_asked.json"))
        self.design_acted = _list(_json(fi / "design_audit_acted.json"))
        self.audit_open = [x for x in _list(_dict(_json(fi / "audit_open_items.json")).get("open")) if isinstance(x, dict)]
        self.pause = _dict(_json(fi / "pause.json"))
        self.cost = _dict(_json(fi / "cost.summary.json"))
        self.stuck = _dict(_json(root / "needs" / "STUCK.json"))
        self.critique = [x for x in _list(_json(root / "needs" / "DESIGN_CRITIQUE.json")) if isinstance(x, dict)]
        self.oracle_check = _dict(_json(root / "needs" / "ORACLE_CHECK.json"))
        self.protocol_check = _dict(_json(root / "needs" / "PROTOCOL_CHECK.json"))
        self.result_check = _dict(_json(root / "needs" / "RESULT_CHECK.json"))
        self.evidence = _dict(_json(root / "needs" / "EVIDENCE.json"))
        self.summary = _dict(_json(root / "frontier_insight_summary.json"))
        self.paper_check = _dict(_json(root / ".fi" / "paper_record_check.json"))
        self.record_words = _record_words(root, self.oracle_check)
        self.citations_removed = _list(_dict(_json(root / ".fi" / "citations_removed.json")).get("removed"))
        unsupported = _dict(_json(root / ".fi" / "unsupported_claims.json"))
        self.unsupported_removed = _list(unsupported.get("removed"))
        self.unsupported_standing = _list(unsupported.get("claims"))
        self.numeric_warnings = _dict(_json(root / "needs" / "NUMERIC_WARNINGS.json"))
        self.receipts = {p.stem: _dict(_json(p)) for p in sorted((root / "needs" / "receipts").glob("*.json"))} \
            if (root / "needs" / "receipts").is_dir() else {}
        self.failed_md = _text(root / "quest_failed.md")
        self.config = _read_yaml(root / "config.yaml")

    def checks(self, name: str) -> list[dict[str, Any]]:
        return [e for e in self.study_audit if e.get("kind") == "check_result" and e.get("check") == name]

    def decisions(self, node: str) -> list[dict[str, Any]]:
        return [e for e in self.study_audit if e.get("kind") == "route_decision" and e.get("node") == node]


def _where(e: dict[str, Any]) -> str:
    """Where a trace event is: its trace (an earlier step's, for a study run one step at a time) and its number."""
    return f"{e.get('_trace') or '.fi/audit.jsonl'} seq {e.get('seq')}"


def _record_words(root: Path, oracle: dict[str, Any]) -> list[str]:
    """The lines for the paper's own sentences that word what FI states itself (the search against the baseline, the
    known-answer checks) in a way FI's record says is not so (core/record_claims.py). They are read here, from the
    delivered paper, so the list is always the paper's: nothing is changed in the paper or kept in a file of its own."""
    try:
        from . import best_design_report as best_report
        from . import paper_facts
        from . import record_claims

        paper = next((p for p in (root / "paper" / "paper.md", root / "paper.md") if p.is_file()), None)
        if paper is None:
            return []
        rec = best_report.records(root)
        text = paper_facts.without_blocks(best_report.without_block(_text(paper)))
        found = record_claims.unchecked(text, best_design=rec["best_design"], optimum_check=rec["optimum_check"],
                                        oracle=oracle)
        return [record_claims.disclosure(e, 240) for e in found]
    except Exception:  # noqa: BLE001 -- the report never fails over one record
        return []


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
        data = yaml.safe_load(_text(path))
    except Exception:  # noqa: BLE001 -- a config that cannot be read leaves the config line shorter
        return {}
    return data if isinstance(data, dict) else {}


# ------------------------------------------------------------------------------------------------------ stages

def _first_said(item: dict[str, Any]) -> str:
    for o in _list(item.get("origins")):
        o = _dict(o)
        if o.get("objection") or o.get("fix"):
            return str(o.get("objection") or o.get("fix"))
    return ""


# What a sentence the claim check took out of the paper did wrong, by its fault (core/engine.py _CLAIM_FAULTS_TAKEN_OUT);
# an entry written before faults were named is the old take-out's: a sentence with a number.
_TAKEN_OUT_BECAUSE = {
    "number": "that stated a number the claim check did not find in the run's results",
    "scope": "that stated a true value of the run under the wrong setting, label or interval",
    "no_source": "that rested on a source that backs nothing (held as its title only, retracted, or read and found not to say it)",
    "unread": "whose claim check verdict could not be read after asking once more",
    "": "that stated a number the claim check did not find in the run's results",
}


def _problem(stage: str, text: str, by: str, status: str, source: str) -> dict[str, str]:
    return {"stage": stage, "text": _one(text, 220), "found_by": by, "status": status, "source": source}


def _pending_names(problems: list[Any]) -> set[str]:
    names = set()
    for p in problems:
        m = re.search(r"(?:oracle|known-answer check) '([^']+)'", str(p))
        names.add(m.group(1) if m else _one(p, 60))
    return names


def _oracle_problems(q: _Quest) -> list[dict[str, str]]:
    """The known-answer checks the engine judged: what failed, and whether the last look still had it failing."""
    from . import oracle_check as _oracle

    rounds: list[tuple[str, list[Any], str]] = []
    for e in q.checks("oracle"):
        rounds.append((str(e.get("status") or ""), _list(e.get("problems")), _where(e)))
    if not rounds:
        for a in _list(q.oracle_check.get("attempts")):
            a = _dict(a)
            rounds.append(("ok" if not a.get("problems") else "failing", _list(a.get("problems")),
                           f"needs/ORACLE_CHECK.json attempt {a.get('attempt')}"))
        if rounds and q.oracle_check.get("status"):
            rounds[-1] = (str(q.oracle_check["status"]), rounds[-1][1], rounds[-1][2])
    if not rounds:
        return []
    out: list[dict[str, str]] = []
    seen: dict[str, int] = {}
    kinds: dict[str, dict[str, int]] = {}
    latest: dict[str, tuple[str, str]] = {}
    for status, problems, src in rounds:
        for p in problems:
            key = next(iter(_pending_names([p])))
            seen[key] = seen.get(key, 0) + 1
            # Each round is named by its own sentence: a check its trials could not decide did not fail.
            kind = "not decided" if " was not decided" in str(p) else "failed"
            kinds.setdefault(key, {})[kind] = kinds.setdefault(key, {}).get(kind, 0) + 1
            latest[key] = (str(p), src)  # the latest round: the sentence says what the check is now
    last_status, last_problems, _ = rounds[-1]
    still = _pending_names(last_problems)
    # Met before the run and not on the trials the study reports: its number is in the paper with that said, not left out.
    missed = {str(e.get("name")) for e in _list(q.oracle_check.get("went_on")) if _oracle.missed_on_main_run(e)}
    for key, (text, src) in latest.items():
        if key in still:
            status = ("disclosed" if key in missed else "left out") if last_status == "went_on_failing" else "not fixed"
        else:
            status = "fixed"
        tries = (" (" + ", ".join(f"{k} {n} time{'s' if n != 1 else ''}" for k, n in kinds[key].items()) + ")"
                 if seen[key] > 1 else "")
        out.append(_problem("run", text + tries, "FI's own known-answer check", status, src))
    return out


def _plan_oracle_rows(root: Path) -> list[list[dict[str, Any]]]:
    """The oracle rows of each kept plan version (``.fi/plan_versions``), oldest first. A version that cannot be read is
    skipped; the report is never stopped by it."""
    from . import plan as _plan

    versions = sorted((root / ".fi" / "plan_versions").glob("plan.v*.md"),
                      key=lambda p: _int(re.sub(r"\D", "", p.stem)))
    out: list[list[dict[str, Any]]] = []
    for path in versions:
        try:
            block = _plan.raw_design_block(path.read_text(encoding="utf-8"))
            protocol = _dict(block.get("protocol")) if isinstance(block, dict) else {}
            out.append([_dict(r) for r in _list(protocol.get("oracles"))])
        except (OSError, ValueError):
            continue
    return out


def _original_reference(versions: list[list[dict[str, Any]]], name: str, old: Any, new: Any) -> str:
    """The ``reference`` the plan gave check ``name`` before FI changed its expected value: from the last version before the
    first one that holds the new value, the last version that holds the old one. Empty when the kept versions do not
    show it; it is never guessed."""
    found = ""
    for rows in versions:
        row = next((r for r in rows if str(r.get("name") or "").strip() == name), None)
        if row is None:
            continue
        if row.get("expected") == new and row.get("expected") != old:
            break
        if row.get("expected") == old:
            found = str(row.get("reference") or "")
    return found


def _correction_proposer(rec: dict[str, Any]) -> str:
    """Who worked the new value out, in plain words (from the record's ``source`` and ``confirmed_by``)."""
    second = _dict(rec.get("confirmed_by"))
    model = str(second.get("model") or "")
    if rec.get("source") == "numeric":
        return "a script that computed it from the definitions alone, never shown the plan's working or the measurement"
    if rec.get("source") == "challenge":
        return "FI's own computation of the code's formula and of the corrected formula"
    if rec.get("source") == "arithmetic":
        return ("FI's own recomputation of the plan's formula, confirmed by another model"
                + (f" ({model})" if model else "") + " that was not shown the measured value")
    return "FI's recheck of the plan's value"


def _num(value: Any) -> str:
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return _one(value, 12)


def _correction_problems(q: _Quest) -> list[dict[str, str]]:
    """Each known answer FI changed in the plan before the protocol was frozen (``.fi/oracle_corrections.json``): the
    new value is never counted as independently validated, so a reader is told."""
    out: list[dict[str, str]] = []
    versions = _plan_oracle_rows(q.root) if q.oracle_corrections else []
    for name, rec in q.oracle_corrections.items():
        rec = _dict(rec)
        if not rec:
            continue
        ref = _original_reference(versions, str(name), rec.get("from"), rec.get("to"))
        # The QUALITY.md table shows about 90 characters of a row: the check (cut when long), both values and "not
        # validated" come first; who proposed it, why and the plan's original source follow.
        change = f"{_num(rec.get('from'))} -> {_num(rec.get('to'))}"
        tail = f"' changed by FI: {change}, not validated"
        short = _one(name, max(8, 85 - len("known answer '") - len(tail)))
        text = (f"known answer '{short}{tail}; the new value was not independently validated; "
                f"{_correction_proposer(rec)}: {_one(rec.get('why'), 120)}"
                + ("; the check now passes because its expected value was set to what was measured"
                   if rec.get("agrees_with_measurement") else "")
                + (f"; the plan's original source was: {_one(ref, 160)}" if ref else ""))
        # "disclosed": neither fixed (it must not raise the fixed rate) nor a failure (the quest did not fail here).
        row = _problem("checks", text, "FI's known-answer check", "disclosed", ".fi/oracle_corrections.json")
        row["text"] = _one(text, 480)  # the row names who, why and the original source: longer than a usual row
        out.append(row)
    return out


def _checks_problems(q: _Quest) -> list[dict[str, str]]:
    # First: QUALITY.md shows only the first three items of a stage, and a changed known answer must be among them.
    out: list[dict[str, str]] = _correction_problems(q)
    orv = q.oracle_review
    reviewer = str(orv.get("reviewer") or "a second model")
    for f in _list(orv.get("findings")):
        text = _one(f, 200)
        text = re.sub(r"^a check to add:.*", "the reviewer proposed a check that was missing", text)
        out.append(_problem("checks", text, f"{reviewer} (reads the checks)",
                            "fixed" if orv.get("written") else "left out", ".fi/oracle_review.json"))
    from . import result_checks as _result_checks

    if replaced := sorted(_result_checks.replaced_names(q.root)):
        out.append(_problem("checks", f"the analysis script printed numbers for {', '.join(replaced[:6])} that the trials contradict; "
                            "the paper has FI's own values from the trials, without the figures that drew the script's",
                            "FI's check of the results", "disclosed", "needs/RESULT_CHECK.json"))
    eq = q.equation_tests
    eqs = _dict(eq.get("equations"))
    repairs = _dict(eq.get("repairs"))
    for item in _list(eq.get("failed")):
        item = _dict(item)
        eid = str(item.get("id") or "")
        held = eid in _dict(eq.get("unconfirmed"))
        ok = _dict(eqs.get(eid)).get("state") == "ok" and not held
        n = _int(repairs.get(eid))
        if held:  # the study went on with it (core/engine_code.py _settle_unconfirmed)
            out.append(_problem("checks", f"equation {eid} could not be confirmed before the run ({item.get('reason') or ''}); "
                                f"the study went on with it, and every result it may reach rests on an equation FI did not confirm",
                                "FI's equation test", "went on, not confirmed", ".fi/equation_tests.json"))
            continue
        out.append(_problem("checks", f"equation {eid}: its function {item.get('function') or ''} failed its test"
                            + (f", repaired {n} time{'s' if n != 1 else ''}" if n else ""),
                            "FI's equation test", "fixed" if ok else "not fixed", ".fi/equation_tests.json"))
    for note in _list(eq.get("not_tested")):  # each entry is FI's own sentence about one equation, said as it is
        if "is not confirmed before the run" in str(note):
            continue  # said above, with the failure
        out.append(_problem("checks", str(note), "FI's equation test", "left out", ".fi/equation_tests.json"))
    from . import code_review as _cr

    now = _cr.version(q.root / "code")
    for p in map(_dict, _list(q.cannot_repair.get("problems"))):
        if p.get("text") and not _stop_power.may_stop(p.get("source")):
            stale = bool(p.get("code_version")) and p.get("code_version") != now
            out.append(_problem("checks", str(p["text"]), _stop_power.source_words(p.get("source")),
                                "not checked again after a later repair" if stale else "not fixed",
                                ".fi/cannot_repair.json"))
    for note in _list(q.protocol_check.get("notes")):
        out.append(_problem("checks", str(note), "FI's reading of the code (a note, not a stop)", "left out",
                            "needs/PROTOCOL_CHECK.json"))
    return out


def _code_problems(q: _Quest) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    cr = q.code_review
    reviewer = str(cr.get("reviewer") or "a second model")
    final = bool(cr.get("final"))
    from . import result_checks as _result_checks

    taken_out = {str(c.get("quantity")) for c in map(_dict, _list(q.result_check.get("checks")))
                 if c.get("quantity") and _result_checks.takes_out(q.result_check, c)}
    for p in _list(cr.get("problems")):
        p = _dict(p)
        if p.get("kind") in ("dependent variable", "metric") and str(p.get("name") or "") in taken_out:
            out.append(_problem("code", f"the plan's {p.get('kind')} '{_one(p.get('text'), 100)}' is "
                                f"{p.get('status') or 'missing'} in the code; the paper leaves it out",
                                f"{reviewer} (reads the code)", "left out", "needs/RESULT_CHECK.json"))
            continue
        if p.get("kind") == "logic":
            where = f" ({p['where']})" if p.get("where") else ""
            out.append(_problem("code", f"{_one(p.get('text'), 140)}{where} [{p.get('severity') or 'medium'}]",
                                f"{reviewer} (checks the code's logic)",
                                "not fixed" if final else "fixed", ".fi/code_review.json"))
            continue
        out.append(_problem("code", f"the plan's {p.get('kind') or 'requirement'} '{_one(p.get('text'), 100)}' is "
                            f"{p.get('status') or 'missing'} in the code", f"{reviewer} (reads the code)",
                            "not fixed" if final else "fixed", ".fi/code_review.json"))
    for item in _list(cr.get("not_reviewed")):
        out.append(_problem("code", f"not answered by the reader: {_one(item, 120)}", "the code review", "left out",
                            ".fi/code_review.json"))
    fs = q.function_steps
    for name, f in _dict(fs.get("functions")).items():
        f = _dict(f)
        attempts = _int(f.get("attempts"))
        eqn = f.get("equation") or ""
        if f.get("status") == "failed":
            out.append(_problem("code", f"function {name} (equation {eqn}) did not pass its checks after {attempts} "
                                "tries" + (f": {_one(f.get('error'), 120)}" if f.get("error") else ""),
                                "FI's equation test", "not fixed", ".fi/function_steps.json"))
        elif f.get("status") == "done" and attempts > 1:
            out.append(_problem("code", f"function {name} (equation {eqn}) needed {attempts} tries",
                                "FI's equation test", "fixed", ".fi/function_steps.json"))
    # A second, independently written version of a key function (core/second_impl.py): said in plain words, never a stop.
    for name, f in _dict(q.second_impl.get("functions")).items():
        f = _dict(f)
        if f.get("status") in ("unresolved", "unconfirmed") and f.get("limitation"):
            out.append(_problem("code", _one(f.get("limitation"), 220), "a second, independently written version",
                                "not fixed" if f.get("status") == "unresolved" else "left out", ".fi/second_impl.json"))
        elif _dict(f.get("adjudication")).get("outcome") == "repair accepted":
            out.append(_problem("code", f"function {name} differed from a second, independently written version; the first "
                                "was wrong and was repaired", "a second, independently written version", "fixed",
                                ".fi/second_impl.json"))
    return out


def _design_problems(q: _Quest) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    critic = _first_model(q.calls, ("design_review", "design_self_critique")) or "a second look"
    for it in q.critique:
        kind = _dict(it.get("review")).get("kind")
        label = "design review" if kind == "independent_review" else "design self-critique"
        for o in _list(it.get("objections")):
            o = _dict(o)
            out.append(_problem("design", o.get("objection") or o.get("check") or "", f"{critic} ({label})",
                                "fixed" if o.get("fix") else "not fixed", "needs/DESIGN_CRITIQUE.json"))
        if it.get("status") not in (None, "ok") and it.get("failure"):
            out.append(_problem("design", f"the design's self-critique could not be used: {_one(it['failure'], 120)}",
                                "FI", "left out", "needs/DESIGN_CRITIQUE.json"))
    for rec in (q.receipts.get("design_audit"),):
        if rec and rec.get("status") == "fail":
            detail = re.sub(r"^it objected to the design that ran:\s*", "", str(rec.get("detail") or ""))
            parts = [x.strip() for x in re.split(r";\s+", detail) if x.strip()] or [detail]
            for part in parts:
                out.append(_problem("design", part, "the design audit",
                                    "fixed" if q.design_acted else "not fixed", "needs/receipts/design_audit.json"))
    for it in q.audit_open:
        out.append(_problem("design", f"proposed by the audit, not applied: `{it.get('path')}` "
                                      f"({_one(_first_said(it), 120)}); {it.get('reason')}",
                            "the design audit", "not fixed", ".fi/audit_open_items.json"))
    substituted = [str(x) for x in _list(q.drafted_asked.get("substituted"))]
    if substituted:
        names = {"grid": "settings to vary", "metrics": "metrics", "runs_per_setting": "runs per setting"}
        listed = ", ".join(names.get(x, x.replace("_", " ")) for x in substituted)
        out.append(_problem("design", f"the redesign's {listed} could not be read, so FI ran the plan's own instead; "
                                      "the results belong to the plan's settings, not to what the redesign meant",
                            "FI's design check", "left out", ".fi/drafted_parts_asked.json"))
    return out


def _plan_problems(q: _Quest) -> list[dict[str, str]]:
    from . import known_values as _known_values

    # A known value FI's two programs computed otherwise, or one FI did not finish computing for the study's time, goes
    # on unconfirmed: said here, not a stop.
    record = _dict(_json(q.root / ".fi" / _known_values.RECORD))
    out: list[dict[str, str]] = [
        _problem("plan", said, "FI's computation of the known values", "disclosed", f".fi/{_known_values.RECORD}")
        for said in _known_values.computed_other(record) + _known_values.not_computed_for_time(record)]
    sb = q.search_asked
    if sb:
        out.append(_problem("plan", "the plan did not say how the search for the best design runs", "FI's plan check",
                            "fixed" if sb.get("outcome") == "kept" else "not fixed", ".fi/search_block_asked.json"))
    pp = q.protocol_asked
    if pp:
        parts = ", ".join(str(x) for x in _list(pp.get("parts"))) or "a part"
        out.append(_problem("plan", f"the plan left out its {parts}", "FI's plan check",
                            "fixed" if pp.get("outcome") in ("kept", "told in the plan") else "not fixed",
                            ".fi/protocol_part_asked.json"))
    from . import asked_tables as _asked_tables

    out += [_problem("paper", f"a table the plan declares is not in the paper: {why}", "FI's check of the paper", "not fixed",
                     f".fi/{_asked_tables.RECORD.name}") for why in _asked_tables.not_made(q.root)]
    from . import file_tables as _file_tables

    out += [_problem("paper", f"a table the commission asks for is not in the paper: {why}", "FI's look at the study's files",
                     "not fixed", f".fi/{_file_tables.RECORD.name}") for why in _file_tables.not_made(q.root)]
    for part, rec in _dict(q.contract_parts.get("parts")).items():
        rec = _dict(rec)
        for key, what in _dict(rec.get("left_out") if rec.get("valid") else None).items():
            # an extra answer of the roles or figures question left out alone: the part itself, and the plan's form, stand
            from . import contract_parts as _cparts

            names = ", ".join(f"`{i}`" for i in _dict(what)) if isinstance(what, dict) else ""
            out.append(_problem("plan", f"the plan was not given {_cparts.EXTRA_WORDS.get(key, key)}"
                                + (f" for {names}" if names else "") + " in a form FI could use; left out",
                                "FI's plan check", "disclosed", ".fi/contract_parts.json"))
        if rec and not rec.get("valid"):
            from . import contract_parts as _cparts

            why = "the call failed" if rec.get("error") else "its answer could not be used after " + str(rec.get("asks")) + " asks"
            if part == "dependents":  # asked alone: it never moves the plan's form
                out.append(_problem("plan", f"the plan was not given {_cparts.PART_WORDS[part]} ({why}); they stay unplaced",
                                    "FI's plan check", "disclosed", ".fi/contract_parts.json"))
                continue
            out.append(_problem("plan", f"the plan was not given {_cparts.PART_WORDS.get(part, part)} ({why}); it stays in the "
                                "older form", "FI's plan check", "disclosed", ".fi/contract_parts.json"))
    out.extend(_unit_problems(q))
    out.extend(_candidate_problems(q))
    out.extend(_unplaced_problems(q))
    if q.pause.get("kind") == "plan":
        out.append(_problem("plan", q.pause.get("headline") or "the plan cannot be run as written", "FI's plan check",
                            "not fixed", ".fi/pause.json"))
    return out


def _unplaced_problems(q: _Quest) -> list[dict[str, str]]:
    """What FI knows of the plan's dependent variables that are not exactly a declared result (the plan's own words for them
    are free text): one row for what the plan's model answered about them (and which model), one for those still unplaced. It
    never says the study does not report an entry on FI's own word; only the plan's model's answer says that."""
    try:
        from . import code_review as _cr
        from . import dependent_map as _dep
        from . import frozen_protocol as _fp
        from . import plan as _plan

        protocol = _fp.protocol_of(q.root)
        text = (q.root / "plan.md").read_text(encoding="utf-8", errors="replace")
        names = _cr.unplaced_dependents(_plan.parse(text).design, protocol)
        given = _dep.rows_of(protocol)
    except Exception:  # noqa: BLE001 -- the report only reads; a record it cannot read leaves the row out
        return []
    out: list[dict[str, str]] = []
    if given:
        models = sorted({_who(r) for r in q.calls if str(r.get("node", "")).split(".")[0] == "plan_contract"} - {""})
        said = "; ".join(_dep.sentence(entry, row) for entry, row in list(given.items())[:5]) + (
            f" and {len(given) - 5} more" if len(given) > 5 else "")
        out.append(_problem("plan", f"the plan's model ({', '.join(models) or 'model not recorded'}) said {said}; added to the checks "
                            "only, and a small model ties wrongly 1 time in 20", "FI's plan check", "disclosed",
                            ".fi/contract_parts.json"))
    names = [n for n in names if n not in given]
    if names:
        shown = "; ".join(f"\"{_one(n, 70)}\"" for n in names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
        out.append(_problem("plan", f"the plan names {shown} as a dependent variable; FI did not place it on any declared result, "
                            "so its check of the code is on the plan's words alone", "FI's plan check", "disclosed", "plan.md"))
    return out


def _asked_point_problems(q: _Quest) -> list[dict[str, str]]:
    """The parts the commission asks for that a reader of the first draft did not find and that were not added to it, each with
    the writer's reason (core/asked_points.py)."""
    from . import asked_points as _asked

    return [_problem("paper", f"asked for and not added to the paper: {_one(r['part'], 140)}"
                     + (f" ({_one(r.get('why'), 200)})" if r.get("why") else ""), "the paper's writer", "disclosed",
                     _asked.FILE.as_posix()) for r in _asked.left_out(q.root)]


def _candidate_problems(q: _Quest) -> list[dict[str, str]]:
    """A question for which the answers part named a result worked out from the plan's own result for it (``other_candidate``
    on the plan's ``topic_map`` entry), listed once. The paper answers by the plan's result; the other may be the number the
    question asks for, which only a person can say, so it is ``disclosed``."""
    from . import paper_facts as _paper_facts

    try:
        found = _paper_facts.other_candidates(q.root)
    except Exception:  # noqa: BLE001 -- the report only reads; a record it cannot read leaves the row out
        return []
    return [_problem("plan", f"the question \"{_one(c['name'], 80)}\" is answered by the plan's result `{c['planned']}`; the answers step "
                     f"names `{c['candidate']}`, worked out from it, which may be what the question asks for, and FI kept the plan's result",
                     "FI's plan check", "disclosed", ".fi/contract_parts.json") for c in found]


def _unit_problems(q: _Quest) -> list[dict[str, str]]:
    """A question the topic asks in one unit that the plan answers with a result in another (``unit_conflict`` on the plan's
    ``topic_map`` entry), listed once. Status follows what the paper shows: the paper answers with that result and states both
    units (``disclosed``); a result FI holds no value for, or a plan of the older form (the question printed as not answered),
    is ``left out``."""
    from . import paper_facts as _paper_facts

    out: list[dict[str, str]] = []
    try:
        found = _paper_facts.unit_conflicts(q.root)
    except Exception:  # noqa: BLE001 -- the report only reads; a record it cannot read leaves the row out
        return out
    for u in found:
        name, gap = _one(u["name"], 80), u["conflict"]
        if isinstance(gap, dict) and u["valued"]:
            said = _paper_facts._unit_words(gap)
            out.append(_problem("plan", f"the question \"{name}\" asks in {said[1]}; the plan's result for it is in {said[0]} and "
                                "FI did not convert it", "FI's plan check", "disclosed", ".fi/contract_parts.json"))
        else:
            why = _one(gap, 120) if isinstance(gap, str) else "FI holds no value for the result the plan links to it"
            out.append(_problem("plan", f"the question \"{name}\" is not answered in the paper ({why})", "FI's plan check",
                                "left out", ".fi/contract_parts.json"))
    return out


def _flagged_check_problems(q: _Quest) -> list[dict[str, str]]:
    """The known-answer checks that passed but that a second model's reading of the code flags as computed by flagged code:
    not shown, so they do not count as evidence (``core/code_review.py:flagged_checks``)."""
    from . import code_review as _cr
    from . import oracle_check as _oc

    names = [str(j["name"]) for j in _oc.last_judged(q.oracle_check)]
    return [_problem("run", f"the check {n!r} is {_oc.not_shown_words(text)}", "a second model reading the code", "not fixed",
                     ".fi/code_review.json")
            for n, text in _cr.flagged_checks(q.root, q.root / "code", names).items()]


def _run_problems(q: _Quest) -> list[dict[str, str]]:
    out = [*_oracle_problems(q), *_flagged_check_problems(q)]
    crashes = q.decisions("execute_reflect")
    retries = [d for d in crashes if str(d.get("chosen")) == "retry"]
    ended_ok = bool(crashes) and str(crashes[-1].get("chosen")) == "proceed"
    for i, d in enumerate(retries, 1):
        out.append(_problem("run", f"the script stopped with an error (try {i})", "the run itself",
                            "not fixed" if i == len(retries) and not ended_ok else "fixed",
                            _where(d)))
    manifest = q.checks("run_manifest")
    # ``warned`` (engine.run_manifest_check: warn, the default) is recorded and not acted on: it is listed as not fixed.
    if any(e.get("status") in ("repairing", "stopped", "warned") for e in manifest):
        first = next(e for e in manifest if e.get("status") in ("repairing", "stopped", "warned"))
        last = manifest[-1].get("status")
        found_by = "FI's run-record check" + (" (recorded only)" if last == "warned" else "")
        # what FI's own analysis printed (core/analysis_frame.py): a fault of FI's, which no repair of the study's code changes
        fis = _dict(_json(q.root / "needs" / "RUN_MANIFEST_CHECK.json")).get("fault") == "FI's own analysis"
        out.append(_problem("run", ("a fault of FI's own analysis, not of the study's code: " if fis else "")
                            + _one((_list(first.get("problems")) or ["the run did not report what the protocol fixed"])[0], 200),
                            found_by, "fixed" if last in ("ok", "pass", "not_applicable") else "not fixed",
                            _where(first)))
    # What the analysis did not print of trials FI holds whole is not a difference in the results: it is here, not in the paper.
    unprinted = _list(_dict(_json(q.root / "needs" / "RUN_MANIFEST_CHECK.json")).get("unprinted"))
    if unprinted:
        out.append(_problem("run", _one(f"the analysis prints no per-trial list for {len(unprinted)} metric(s) FI holds trial "
                                        f"by trial; first: {unprinted[0]}", 300),
                            "FI's run-record check (recorded only)", "not fixed", "needs/RUN_MANIFEST_CHECK.json"))
    pilot = q.pilot
    if _list(pilot.get("problems")):
        out.append(_problem("run", _one(str(_list(pilot["problems"])[0]), 200), "FI's pilot check",
                            "fixed" if pilot.get("outcome") == "passed" else "not fixed", ".fi/pilot_check.json"))
    out += _precision_not_judged(q)
    out += _precision_per_setting(q)
    # A kept search of a frozen study whose simulation changed only in comments or line endings, or FI's own code, after it (core/optimise.py).
    reused = _dict(_dict(_json(q.root / ".fi" / "optimisation" / "run.json")).get("reuse")).get("note")
    if reused:
        out.append(_problem("run", _one(str(reused), 400), "FI's reuse check (recorded only)", "not fixed",
                            ".fi/optimisation/run.json"))
    stop = _dict(_json(q.root / ".fi" / "run_manifest_stop.json"))
    if stop and not any(p["found_by"].startswith("FI's run-record check") for p in out):
        out.append(_problem("run", stop.get("headline") or stop.get("problem") or "the run did not report what the protocol fixed",
                            "FI's run-record check", "not fixed", ".fi/run_manifest_stop.json"))
    return out


def _precision_not_judged(q: _Quest) -> list[dict[str, str]]:
    """The plan's precision target is the half-width of a 95% interval from repeated runs of a setting. When no result
    of the run had such an interval (each setting ran once), FI judged nothing against the target; the evidence record
    keeps that fact from the precision check itself (``needs/EVIDENCE.json`` ``precision_not_judged``)."""
    from . import evidence as _evidence

    fact = _dict(q.evidence.get("precision_not_judged"))
    target = fact.get("target")
    if not isinstance(target, (int, float)) or isinstance(target, bool) or not abs(target) < 1e300:
        return []
    return [_problem("run", _evidence.precision_not_judged_words(fact), "FI's precision check", "left out",
                     "needs/EVIDENCE.json")]


def _precision_per_setting(q: _Quest) -> list[dict[str, str]]:
    """The plan's precision target held to each setting's own trials (``needs/EVIDENCE.json`` ``precision_per_setting``),
    when not every setting met it."""
    from . import evidence as _evidence

    words = _evidence.precision_per_setting_words(_dict(q.evidence.get("precision_per_setting")))
    return [_problem("run", words, "FI's precision check", "not fixed", "needs/EVIDENCE.json")] if words else []


def _pilot_summary(q: _Quest) -> dict[str, Any] | None:
    """What the pilot before the full run showed and how many repairs it caused, or ``None`` when no pilot ran."""
    p = q.pilot
    if not p or not p.get("outcome"):
        return None
    repairs = _int(p.get("repairs"))
    trials, settings = _int(p.get("trials")), _int(p.get("settings"))
    read = f"{trials} trial(s) at {settings} setting(s) were read before the full run"
    if p["outcome"] == "passed":
        left = [str(d.get("metric")) for d in _list(p.get("left_out")) if isinstance(d, dict)]
        if left:
            said = (f"{read}; {len(left)} planned result(s) ({', '.join(f'`{n}`' for n in left)}) were not a number at any "
                    "setting and the repairs of the simulation did not give them a value, so they are left out and the study "
                    "ran for the rest")
        else:
            said = f"{read}; nothing was wrong" + (" once the simulation was repaired" if repairs else "")
    elif p["outcome"] == "stopped":
        said = f"{read}; they showed the simulation does not measure what the protocol names, and its repairs did not remove it"
    else:
        said = f"{read}; they showed the simulation does not measure what the protocol names, and it was sent back to be repaired"
    return {"outcome": p["outcome"], "trials": trials, "settings": settings, "repairs": repairs,
            "problems": [str(x) for x in _list(p.get("problems"))], "says": said}


def _share3(v: Any) -> str:
    """A share of trials as three decimals (``"?"`` when it is not a number)."""
    return f"{float(v):.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "?"


def _trial_checks_summary(q: _Quest) -> dict[str, Any] | None:
    """FI's own checks of what the trials gave (core/trial_checks.py): the settings with failed trials, those left out, each
    reported interval or standard error judged against the true values, and what could not be checked. ``None`` when the
    checks did not run (no trials of FI's own)."""
    rec = q.trial_checks
    if not rec:
        return None
    if rec.get("not_run"):
        from . import trial_checks as _tc

        why = _tc.NOT_RUN.get(str(rec["not_run"]), str(rec["not_run"]))
        return {"action": "", "left_out": [], "checked": False, "faults": 0, "not_run": True,
                "lines": [f"FI's checks of the trials did not run: {why}"]}
    fails =[f for f in _list(rec.get("failures")) if isinstance(f, dict)]
    left = [str(k) for k in _list(rec.get("left_out_settings"))]
    cal = _dict(rec.get("calibration"))
    quantities = [x for x in _list(cal.get("quantities")) if isinstance(x, dict)]
    consistency = [x for x in _list(cal.get("inside")) if isinstance(x, dict)]
    lines = []
    if fails:
        lines.append(f"{len(fails)} of {_int(rec.get('settings'))} setting(s) had failed trials"
                     + (f"; {len(left)} left out of the results because most of their trials failed ({', '.join(left[:6])})"
                        if left else ""))
        lines += [f"{f.get('key') or 'the one setting'}: {f.get('failed')} of {f.get('planned')} failed"
                  + (f" ({_one(_list(f.get('reasons'))[0][0], 160)})" if _list(f.get("reasons"))
                     and isinstance(_list(f.get("reasons"))[0], list) else "") for f in fails[:8]]
    else:
        lines.append(f"no trial failed in the {_int(rec.get('settings'))} setting(s)")
    for x in [*quantities, *consistency]:
        disclosed = rec.get("action") == "disclose" and x.get("fault") and x.get("kind") in ("coverage", "se_ratio")
        aside = rec.get("action") == "set_aside" and x.get("fault")
        state = ("not matched over the study; it only serves to check the code and passes its "
                 "own known-answer checks, so the study went on without it and the paper says so" if aside else
                 "measured not to match the trials, and the repairs did not remove it: the study went on and the paper "
                 "says at which settings; " + ("the interval reported there is" if x.get("kind") == "coverage" else
                                               "the standard error reported there, and any interval formed from it, is")
                 + " not presented as valid"
                 if disclosed else
                 ("not the multiplier the plan fixes (a fault)" if x.get("kind") == "multiplier" else "grossly wrong (a fault)")
                 if x.get("fault") else
                 f"off in {_int(x.get('below'))} setting(s): the rows of the record may not belong together, so a statistic that pairs "
                 "this estimate with another across trials may not be right (not a repairable fault)"
                 if _int(x.get("below")) and x.get("kind") == "inside" else
                 f"below the level in {_int(x.get('below'))} setting(s): reported, not a fault" if _int(x.get("below"))
                 else f"above the level in {_int(x.get('above'))} setting(s) (wider than need be): reported, not a fault"
                 if _int(x.get("above")) else "as it should be")
        lines.append(f"{_one(x.get('says'), 300)} - {state}")
        if disclosed:
            marked = [t for t in _list(x.get("settings")) if isinstance(t, dict) and t.get("gross")]
            lines.append("measured not to match at: " + (
                "; ".join(f"{t.get('key') or 'the one setting'}: {t.get('value')} from {_int(t.get('n')):,} trials"
                          for t in marked[:8]) + (f"; and {len(marked) - 8} more" if len(marked) > 8 else "")
                if marked else "the settings taken together")
                + ((f" (the other {_int(x.get('judged')) - len(marked)} of {_int(x.get('judged'))} settings: within the range "
                    "FI accepts" + (f", except {sum(1 for t in _list(x.get('settings')) if isinstance(t, dict) and not t.get('gross') and t.get('below'))} "
                                    "off by more than chance explains, though not grossly"
                                    if any(isinstance(t, dict) and not t.get("gross") and t.get("below")
                                           for t in _list(x.get("settings"))) else "") + ")")
                   if marked and len(marked) < _int(x.get("judged")) else ""))
    # The coverage counting each trial that gave no interval as a miss, where it is grossly low and the coverage the verdict
    # reads (the trials that gave an estimate) is not: stated, never a fault.
    for x in [x for x in _list(cal.get("counted_as_misses")) if isinstance(x, dict)]:
        lines.append(f"{_one(x.get('says'), 300)} - FI judged the intervals on the trials that gave an estimate; the paper "
                     "states this count too")
        marked = [t for t in _list(x.get("settings")) if isinstance(t, dict) and t.get("gross")]
        pooled = _dict(x.get("pooled"))
        shown = marked[:8] if marked else ([{**pooled, "key": "all settings together"}] if pooled.get("gross") else [])
        if shown:
            lines.append("counting each trial with no interval as a miss, grossly low at: " + "; ".join(
                f"{t.get('key') or 'the one setting'}: {_share3(t.get('value'))} from {_int(t.get('n')):,} trials"
                + (f" ({_share3(t.get('given'))} over the trials that gave an estimate)"
                   if isinstance(t.get("given"), (int, float)) else "")
                for t in shown) + (f"; and {len(marked) - 8} more" if len(marked) > 8 else ""))
    from . import trial_checks as _tc, worked_out as _worked_out

    # a result the analysis worked out from all the runs of the setting has a value there, though no trial gave one
    given = {(n, k) for n, item in _worked_out.by_setting(q.root).items() for k in item["by_setting"]}
    for u in [u for u in _list(rec.get("undefined")) if isinstance(u, dict)
              and not (u.get("all") and (u.get("metric"), u.get("key")) in given)][:8]:
        lines.append(_one(_tc.said_undefined(u), 300) + ("" if u.get("all") else " (not a failed trial; the paper says so)"))
    not_checked = [str(n) for n in _list(cal.get("not_checked"))]
    if not cal.get("checked"):
        lines.append("calibration not checked: " + _one("; ".join(not_checked), 400))
    elif not_checked:
        lines += [f"not checked: {_one(n, 200)}" for n in not_checked[:4]]
    return {"action": str(rec.get("action") or ""), "left_out": left, "checked": bool(cal.get("checked")),
            "faults": sum(1 for x in quantities if x.get("fault")), "lines": lines}


def _analysis_problems(q: _Quest) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for e in q.checks("numeric_warnings"):
        if e.get("status") == "block":
            out.append(_problem("analysis", _one((_list(e.get("problems")) or [e.get("summary")])[0], 200),
                                "FI's number check", "not fixed" if q.stuck else "fixed", _where(e)))
            break
    if q.stuck and _stuck_stage(q) == "analysis":
        out.append(_problem("analysis", q.stuck.get("problem") or "the analysis could not be read", "FI", "not fixed",
                            "needs/STUCK.json"))
    # The analysis FI writes (core/analysis_frame.py): each declared quantity its last run did not work out, from FI's record.
    from . import analysis_frame as _analysis

    said = {"not_written": "the study's function for it was not written", "no_data": "no trial gave a value for it",
            "failed": "the study's function for it failed", "refused": "FI refused what the study's function for it returned",
            "blocked": "a quantity it is worked out from was not computed",
            "missing": "the study's function for it gave no value at any setting",
            "held_back": "FI's record could not have moved the value the study's function gave, so it is not reported"}
    record = _analysis.read_record(q.root)
    for item in _analysis.not_computed(record):
        out.append(_problem("analysis", f"{item['id']} was not computed: {said.get(item['status'], item['status'])}"
                            + (f" ({_one(item['why'], 200)})" if item["why"] and item["status"] != "not_written" else ""),
                            "FI's analysis", "left out", _analysis.DERIVED_PATH.as_posix()))
    out.extend(_planned_output_problems(q, record))
    out.extend(_planned_figure_problems(q))
    out.extend(_control_problems(q))
    return out


def _control_problems(q: _Quest) -> list[dict[str, str]]:
    """The plan's own controls as FI judged them on the last full run (``.fi/controls.json``, core/controls.py): each that
    failed, could not be judged, or passed after failing before the redesign."""
    from . import controls as _controls

    return [_problem("analysis", text, "FI's control check", status, _controls.RECORD_PATH.as_posix())
            for text, status in _controls.quality_rows(_controls.read_record(q.root))]


def _holds_value(rec: Any) -> bool:
    """Whether FI's record of one derived quantity (``derived.json``) holds a finite value at some setting."""
    if not isinstance(rec, dict):
        return False
    values = [rec.get("value"), *_dict(rec.get("by_setting")).values(), *_dict(_dict(rec.get("by_level")).get("values")).values()]
    return any(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def _planned_output_problems(q: _Quest, record: dict[str, Any]) -> list[dict[str, str]]:
    """What FI's records say of the plan's results after the run, beyond a result with no value (its own row above): a result
    with a value although a quantity the plan works it out from (``derived[].inputs``) has none, so it is worked out without
    it; and a result the plan states is a curve or a map in each run (core/small_run.py ``planned_shapes``), which FI's record
    of a trial cannot hold (numbers only). Only after a run FI's analysis recorded; disclosed, never a stop or a changed number."""
    from . import analysis_frame as _analysis
    from . import paper_facts as _pf
    from . import small_run as _small

    derived = _dict(record.get("derived"))
    if not record or not isinstance(record.get("derived"), dict) or record.get("from_earlier_run"):
        return []  # no record of this run's analysis (a plan with no derived quantity still has an empty one)
    try:
        protocol = _pf.plan_protocol(q.root) or {}
    except Exception:  # noqa: BLE001 -- a plan that cannot be read names nothing
        protocol = {}
    missing = {str(x["id"]) for x in _analysis.not_computed(record)}
    out: list[dict[str, str]] = []
    for d in (x for x in _list(protocol.get("derived")) if isinstance(x, dict) and x.get("id")):
        ident = str(d["id"])
        lost = [str(i) for i in _list(d.get("inputs")) if str(i) in missing and str(i) != ident]
        if lost and ident not in missing and _holds_value(derived.get(ident)):
            names = ", ".join(f"`{i}`" for i in lost)
            out.append(_problem("analysis", f"`{ident}` has a value, though {names}, which the plan works it out from, "
                                f"{'has' if len(lost) == 1 else 'have'} none, so `{ident}` is worked out without "
                                f"{'it' if len(lost) == 1 else 'them'}.", "FI's analysis", "left out",
                                _analysis.DERIVED_PATH.as_posix()))
    for ident, shape in _small.planned_shapes(protocol).items():
        out.append(_problem("analysis", f"The plan states `{ident}` is {shape} in each run; FI keeps one number per run for a "
                            f"result, so the study's results hold no such {shape.split()[1]}.", "FI's analysis", "left out",
                            "needs/FROZEN_PROTOCOL.json"))
    return out


def _planned_figure_problems(q: _Quest) -> list[dict[str, str]]:
    """One row for each planned figure FI's record (``derived.json``) does not show fully drawn: drawn in part (it was declared
    to show a result FI holds no value of, ``declared.no_value``), recorded as drawn with no file (also when the figures
    folder is missing or empty: FI keeps no record of a folder cleaned on purpose), or not drawn (a figure FI left out on its own account, ``skipped``, says why itself). A figure FI could not draw
    already has its row from ``cannot_repair.json`` (core/engine_code.py), so it gets none here; a result with no value has its
    row in :func:`_analysis_problems`. It is disclosed; nothing stops and no number changes."""
    from . import analysis_figures as _figures
    from . import analysis_frame as _analysis

    out: list[dict[str, str]] = []
    has_row = " ".join(str(p.get("text") or "") for p in map(_dict, _list(q.cannot_repair.get("problems")))
                       if p.get("check") in ("figure_dropped", "figure_fi_fault"))
    folder = q.root / "figures"
    declared_refs = _declared_references(q.root)
    for o in (x for x in _list(_analysis.read_record(q.root).get("figures")) if isinstance(x, dict) and x.get("id")):
        fid, name = str(o["id"]), Path(str(o.get("file") or "")).name
        if o.get("status") == "skipped" or f"Figure `{fid}`" in has_row:
            continue
        left = _figures.partly_drawn(o)
        if left:
            text = f"Figure `{fid}` was drawn in part: FI holds no value of " + ", ".join(f"`{r}`" for r in left) + ", which the plan says it shows"
        elif o.get("status") == "ok" and name and not (folder / name).is_file():
            text = f"Figure `{fid}` is recorded as drawn, but its file `{name}` is not in the figures folder"
        elif o.get("status") != "ok":
            text = f"Figure `{fid}` was not drawn" + (f": {_one(o['why'], 160).rstrip('.')}" if o.get("why") else "")
        else:
            text = ""
        if text:
            out.append(_problem("analysis", text + ".", "FI's analysis", "left out", _analysis.DERIVED_PATH.as_posix()))
        if o.get("status") == "ok":
            undrawn = _undrawn_references(q, o, declared_refs)
            if undrawn:
                out.append(_problem("analysis", f"Figure `{fid}` draws no line of " + ", ".join(f"`{r}`" for r in undrawn)
                                    + (", a reference line" if len(undrawn) == 1 else ", reference lines")
                                    + " the plan names for it.", "FI's check of the figure's record against the plan",
                                    "left out", f".fi/figure_records/{Path(name).stem}.calls.json"))
    return out


def _declared_references(root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The frozen plan, and ``{figure file: {"shows", "references"}}`` for each figure whose plan entry
    (``figure_declarations``) names reference lines, keeping only those FI holds as a reference of the figure
    (core/contract.py ``reference_ids``, as the contract keeps them)."""
    from . import contract as _contract
    from . import paper_facts as _pf

    try:
        protocol = _pf.plan_protocol(root) or {}
        decls = protocol.get("figure_declarations") if isinstance(protocol.get("figure_declarations"), dict) else {}
        decls = {str(k): v for k, v in decls.items() if isinstance(v, dict) and isinstance(v.get("references"), list)
                 and v["references"]}
        if not decls:
            return protocol, {}
        c = _contract.from_design({"protocol": {k: v for k, v in protocol.items() if k != "figures"}})
    except Exception:  # noqa: BLE001 -- a plan that cannot be read names nothing
        return {}, {}
    out: dict[str, dict[str, Any]] = {}
    for name, d in decls.items():
        shows = [str(s) for s in _list(d.get("shows"))]
        known = set(_contract.reference_ids(c.results, c.derived, shows))
        refs = [str(r) for r in d["references"] if str(r) in known]
        if refs:
            out[_contract.figure_file(name)] = {"shows": shows, "references": refs}
    return protocol, out


def _undrawn_references(q: _Quest, outcome: dict[str, Any],
                        declared: tuple[dict[str, Any], dict[str, dict[str, Any]]]) -> list[str]:
    """The reference lines the plan names for a drawn figure that FI's record of its drawing does not show
    (core/figure_text_check.py ``undrawn_declared_references``); none without a record of the drawing."""
    from . import contract as _contract
    from . import figure_text_check as _ftc

    protocol, refs = declared
    entry = refs.get(_contract.figure_file(str(outcome.get("file") or "")))
    if not entry:
        return []
    try:
        calls = json.loads((q.root / ".fi" / "figure_records" / f"{Path(str(outcome['file'])).stem}.calls.json")
                           .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(calls, dict):
        return []  # not a record FI wrote: nothing FI can read
    try:
        return _ftc.undrawn_declared_references(calls, entry["references"], protocol, entry["shows"])
    except Exception:  # noqa: BLE001 -- a record FI cannot read names nothing
        return []


def _scale_problems(root: Any) -> list[dict[str, str]]:
    """One disclosed row for each figure whose axis scale FI chose (the plan was silent) or refused (a declared log axis FI drew
    linear): the figure's own labels say a log scale, but not that the plan did not ask for it."""
    from . import figure_text_check as _ftc

    return [_problem("paper", f"{f.get('file')}: {f.get('said')}", "FI's choice of axis scale", "disclosed", str(f.get("record") or ""))
            for f in _ftc.scale_notes(root)]


def _paper_problems(q: _Quest) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    from . import figure_text_check as _ftc
    from . import setup_flow as _setup_flow

    out.extend(_scale_problems(q.root))
    out.extend(_asked_point_problems(q))
    # FI's set-up figure was not drawn (records too thin, or a fault): the paper goes without it, said once.
    no_setup = _setup_flow.quality_line(q.root)
    if no_setup:
        out.append(_problem("paper", no_setup, "FI's set-up figure", "disclosed", f".fi/{_setup_flow.RECORD}"))
    from . import setup_schematic as _setup_schematic

    # A picture of the thing studied was asked for (output.system_schematic) and the paper shows the chart instead: said once.
    no_picture = _setup_schematic.quality_line(q.root)
    if no_picture:
        out.append(_problem("paper", no_picture, "FI's picture of the thing studied", "disclosed",
                            f".fi/{_setup_schematic.RECORD}"))

    # A figure whose legend or caption says something its record does not draw (FI writes both from the record, so a
    # finding here is FI's own fault, disclosed; it stops nothing).
    for f in _ftc.quest_findings(q.root):
        out.append(_problem("paper", f"{f.get('file')}: {f.get('said')}", "FI's check of the figure's legend and caption "
                            "against its record of what it draws", "not fixed", str(f.get("record") or "")))
    # A series the figure's code declared as a result of the plan whose values FI did not find to be its record of it: one
    # FI compared and found different is left out of the figure; one FI could not compare is drawn under the plan's name.
    for f in _ftc.quest_neutral_declared(q.root):
        said = ("could not be confirmed as FI's record of that result" if f.get("kind") == "image"
                else "does not match FI's record of that result" if f["checked"] == "differs"
                else "could not be checked against FI's record of that result")
        shown = ("it is left out of the figure" if not f.get("drawn", True)
                 else "it is drawn under another name" if f["checked"] == "differs" else "it is drawn under that name")
        what = "a map" if f.get("kind") == "image" else "a series"
        out.append(_problem("paper", f"Figure {f['number']}: {what} declared as {_one(f['label'], 80)} {said}; {shown}.",
                            "FI's check of the figure's values against its record",
                            "left out" if not f.get("drawn", True) else "disclosed", str(f.get("record") or "")))
    # A reference the plan gives for a result a figure draws, and the figure does not draw (the paper says so).
    from . import paper_facts as _pf

    try:
        missing_refs = _ftc.quest_missing_references(q.root, _pf.plan_protocol(q.root))
    except Exception:  # noqa: BLE001 -- a check that cannot be made names nothing
        missing_refs = []
    for f in missing_refs:
        where = f"Figure {f['number']}" if f.get("number") else f"{f.get('file')}"
        out.append(_problem("paper", (f"{where} draws a line that FI did not take from the plan, so FI cannot confirm it is the plan's reference for "
                            f"{_one(f['label'], 80)}" if f.get("other_line") else
                            f"{where} draws no line for the plan's reference for {_one(f['label'], 80)}")
                            + (f" ({_one(f['formula'], 80)})" if f.get("formula") else "") + ".",
                            "FI's check of the figure's record against the plan's references", "not fixed",
                            str(f.get("record") or "")))
    claim_model = _first_model(q.calls, ("claim_check",)) or "claim check"
    rec = q.receipts.get("claim_check")
    if rec and rec.get("status") == "fail":
        out.append(_problem("paper", rec.get("detail") or "claims in the draft are unsupported",
                            f"{claim_model} (claim check)",
                            "not fixed" if not _paper_exists(q.root) else "left out", "needs/receipts/claim_check.json"))
    for r in _list(q.paper_check.get("untraced_numbers")):
        r = _dict(r)
        out.append(_problem("paper", f"the number {r.get('number')} is not traced to the plan or FI's records; it stays in the "
                            f"paper as the writer typed it: {_one(r.get('sentence'), 200)}",
                            "FI's check of the paper's numbers", "not fixed", ".fi/paper_record_check.json"))
    # A record an older FI wrote: those numbers WERE replaced by "[number removed]" in that paper.
    for r in _list(q.paper_check.get("removed_numbers")):
        r = _dict(r)
        out.append(_problem("paper", f"the number {r.get('number')} was not traced to the plan or FI's records, so it was "
                            f"replaced by \"[number removed]\" in the paper: {_one(r.get('sentence'), 200)}",
                            "FI's check of the paper's numbers", "left out", ".fi/paper_record_check.json"))
    for r in _list(q.paper_check.get("taken_out_values")):
        r = _dict(r)
        out.append(_problem("paper", f"FI could not fill the value {r.get('key')} from its records ({r.get('how')}): "
                            f"{_one(r.get('sentence'), 200)}",
                            "FI's check of the paper's numbers", "left out", ".fi/paper_record_check.json"))
    from . import paper_values as _pv

    marks = _pv.read_marks_record(q.root)
    for r in _list(marks.get("repaired")):
        r = _dict(r)
        out.append(_problem("paper", f"FI put its own value back where the paper's text had changed {_one(r.get('key'), 60)} "
                            f"from \"{_one(r.get('now'), 30)}\" to \"{_one(r.get('was'), 30)}\"",
                            "FI's check of the paper's values", "fixed", ".fi/value_marks.json"))
    for r in _list(marks.get("unverified")):
        r = _dict(r)
        out.append(_problem("paper", f"the value {_one(r.get('text'), 60)} ({_one(r.get('key'), 120)}) could not be worked out "
                            f"again from FI's records ({_one(r.get('why'), 160)}), so it is not checked",
                            "FI's check of the paper's values", "not fixed", ".fi/value_marks.json"))
    for label in q.citations_removed:
        out.append(_problem("paper", f"the writer cited [{_one(label, 40)}], which is no source of the prior-work block, "
                            "so the citation was taken out of the paper (no number is invented for it)",
                            "FI's citation rendering", "left out", ".fi/citations_removed.json"))
    for r in q.unsupported_removed:
        r = _dict(r)
        out.append(_problem("paper", f"a sentence {_TAKEN_OUT_BECAUSE.get(str(r.get('fault') or ''), _TAKEN_OUT_BECAUSE[''])} "
                            f"was taken out of the paper: {_one(r.get('claim'), 200)} (why: {_one(r.get('evidence'), 300)})",
                            "FI's claim check", "left out", ".fi/unsupported_claims.json"))
    # A sentence the claim check found unsupported that stays in the paper as written (the paper carries no mark of it).
    for r in q.unsupported_standing:
        r = _dict(r)
        out.append(_problem("paper", f"a sentence of the paper was not found supported by the run's results or a cited "
                            f"source and stays as written: {_one(r.get('claim'), 200)} (why: {_one(r.get('evidence'), 300)})",
                            "FI's claim check", "not fixed", ".fi/unsupported_claims.json"))
    if q.stuck and _stuck_stage(q) == "paper":
        out.append(_problem("paper", q.stuck.get("problem") or "the paper contradicts FI's records",
                            "FI's records", "not fixed", "needs/STUCK.json"))
    # A poster problem the visual check found but could name no part of the poster for is not redone (the poster is
    # written again part by part): it is listed here.
    poster = _dict(_dict(_json(q.root / ".fi" / "visual_check.json")).get("poster"))
    unplaced = list(dict.fromkeys(str(t) for a in _list(poster.get("attempts")) for t in _list(_dict(a).get("unresolved"))))
    for text in unplaced:
        out.append(_problem("paper", f"a poster problem in no single part of it, so not fixed: {_one(text, 160)}",
                            "FI's visual check of the poster", "not fixed", ".fi/visual_check.json"))
    pdf = _paper_pdf(q)
    if pdf and not pdf["typeset"] and _paper_exists(q.root):
        out.append(_problem("paper", "paper.pdf is not typeset (a browser drew it): " + _one(pdf["reason"], 200),
                            "FI's PDF render", "not fixed", ".fi/paper_render.json"))
    return out


def _paper_pdf(q: _Quest) -> dict[str, Any] | None:
    """How ``paper.pdf`` was made (``.fi/paper_render.json``, written by the paper generator): typeset by LaTeX or
    drawn by the browser, every character set in another form or font than the text's, and any no font here could
    set. ``None`` when there is no record."""
    try:
        from generation.paper import read_render_record
        rec = _dict(read_render_record(q.root))
    except Exception:  # noqa: BLE001 — the report never fails over one record
        return None
    if not rec:
        return None
    return {"typeset": bool(rec.get("typeset")), "engine": str(rec.get("engine") or ""),
            "reason": str(rec.get("reason") or ""), "pages": rec.get("pages"), "format": rec.get("format"),
            "glyphs_replaced": [_dict(g) for g in _list(rec.get("glyphs_replaced"))],
            "glyphs_not_set": [_dict(g) for g in _list(rec.get("glyphs_not_set"))]}


def _citations(q: _Quest) -> dict[str, Any] | None:
    """The citation check's ledger of the delivered paper (``paper/citations.json``): every citation with the passage that
    backs it or what was done instead, and the counts. ``None`` when the check did not run."""
    data = _json(q.root / "paper" / "citations.json")
    return data if isinstance(data, dict) and isinstance(data.get("citations"), list) else None


def _citation_problems(q: _Quest) -> list[dict[str, str]]:
    """Each citation the retrieved text did not support: found by the citation reader, fixed by FI."""
    data = _citations(q)
    if not data:
        return []
    reader = str(data.get("reader") or "") or "the citation reader"
    out: list[dict[str, str]] = []
    for r in map(_dict, _list(data.get("citations"))):
        if r.get("status") == "supported" or str(r.get("action") or "").startswith("added"):
            continue
        fixed = r.get("status") != "unchecked"
        out.append(_problem("paper", f"[{r.get('label')}] {_one(r.get('sentence'), 90)}: {_one(r.get('problem'), 140)}",
                            f"{reader} (citation check)", "fixed" if fixed else "not fixed", "paper/CITATIONS.md"))
    return out


def _review_problems(q: _Quest) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    reviewer = _first_model(q.calls, ("review",)) or "the review"
    ds = q.decisions("review")
    for i, d in enumerate(ds):
        facts = _dict(d.get("facts"))
        if str(facts.get("verdict")) not in ("revise", "reject"):
            continue
        hits = {str(h) for h in _list(facts.get("must_flag_hits"))}
        if i + 1 < len(ds):
            nxt = _dict(ds[i + 1].get("facts"))
            nxt_hits = {str(h) for h in _list(nxt.get("must_flag_hits"))}
            fixed = str(nxt.get("verdict")) == "accept" or bool(hits - nxt_hits)
        else:
            fixed = False  # the last look still asked for a revision (the rounds allowed were spent)
        out.append(_problem("review", "the review asked for a revision" + (f": {', '.join(sorted(hits))}" if hits else "")
                            + ("" if i + 1 < len(ds) else " (the rounds allowed were spent; delivered as it was)"),
                            f"{reviewer} (review)", "fixed" if fixed else "not fixed", _where(d)))
    return out


def _call_problems(q: _Quest) -> list[dict[str, str]]:
    """Model calls that got no usable answer (a timeout, a refusal by the provider), per step: fixed when the step
    got an answer afterwards."""
    out: list[dict[str, str]] = []
    by_node: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in q.calls:
        by_node[str(r.get("node", "")).split(".")[0]].append(r)
    for node, rows in by_node.items():
        stage = _stage_of(node)
        bad = [r for r in rows if r.get("outcome") not in (None, "ok")]
        if not stage or not bad:
            continue
        kinds = ", ".join(f"{k} x{n}" for k, n in Counter(str(r["outcome"]) for r in bad).most_common())
        out.append(_problem(stage, f"the model did not answer the step '{node}': {kinds}", "the provider",
                            "fixed" if rows[-1].get("outcome") in (None, "ok") else "not fixed", ".fi/model_calls.jsonl"))
    return out


def _first_model(calls: list[dict[str, Any]], nodes: tuple[str, ...]) -> str:
    c = Counter(_model_name(r) for r in calls if str(r.get("node", "")).split(".")[0] in nodes and _model_name(r))
    return c.most_common(1)[0][0] if c else ""


def _paper_exists(root: Path) -> bool:
    return (root / "paper" / "paper.md").is_file() or (root / "paper.md").is_file()


def _stuck_stage(q: _Quest) -> str:
    text = str(q.stuck.get("problem") or "")
    if "contradict" in text or "claims" in text:
        return "paper"
    if "main quantity" in text or "typed in" in text or "shown by a failing test" in text or "text still could not be checked" in text:
        return "code"
    if "no number" in text or "could not run" in text or "the same result" in text or "time allowed" in text \
            or "nothing was run" in text:
        return "run"
    return "analysis"


def _durations(audit: list[dict[str, Any]]) -> dict[str, float]:
    """Seconds spent per stage, from each step's start to its end (or the next step's start) in the audit trace."""
    totals: dict[str, float] = defaultdict(float)
    open_at: dict[str, float] = {}
    for e in audit:
        node, t = str(e.get("node") or ""), _epoch(e.get("ts"))
        if t is None:
            continue
        kind = e.get("kind")
        if kind == "node_started":
            open_at[node] = t
        elif kind in ("node_completed", "node_paused", "node_failed") and node in open_at:
            stage = _stage_of(node)
            if stage:
                totals[stage] += max(0.0, t - open_at.pop(node))
    return dict(totals)


# ------------------------------------------------------------------------------------------------------ report

def _stage_models(q: _Quest, stage: str) -> tuple[list[str], str, bool | None, str]:
    """(writers, reviewer, same model?, note) for one stage."""
    writers = Counter(_who(r) for r in q.calls if str(r.get("node", "")).split(".")[0] in _WRITERS.get(stage, ()))
    wrote = [w for w, _ in writers.most_common()]
    reader = ""
    same: bool | None = None
    note = ""
    if stage == "checks":
        orv = q.oracle_review
        reader = str(orv.get("reviewer") or "")
        if not wrote and orv.get("planner"):
            wrote = [str(orv["planner"])]
        if orv.get("same_model") is not None:
            same = bool(orv.get("same_model"))
    elif stage == "code":
        cr = q.code_review
        reader = str(cr.get("reviewer") or "")
        skipped = str(cr.get("skipped") or "")
        if skipped and not reader:
            m = re.search(r"\(([^()]+)\)\s*$", skipped)
            if "the reader is the model that wrote" in skipped:
                same, reader = True, (m.group(1) if m else "")
            note = skipped
        elif cr.get("same_model") is not None:
            same = bool(cr.get("same_model"))
        if cr.get("skipped") and not note:
            note = str(cr["skipped"])
    elif stage == "run":
        reader = "the engine's own checks (no model)"
    elif stage in _READERS:
        readers = Counter(_who(r) for r in q.calls if _reads(stage, r.get("node")))
        reader = readers.most_common(1)[0][0] if readers else ""
        if reader and wrote:
            same = _bare(reader) == _bare(wrote[0])
    if stage in ("design", "analysis", "paper") and reader and wrote and same is None:
        same = _bare(reader) == _bare(wrote[0])
    if stage == "design" and q.critique:
        # What the design audit recorded about who read the design against who wrote it (an independent review, or the
        # writer's own self-review) is what the report says; the call log only fills in when it recorded nothing.
        kind = _dict(q.critique[-1].get("review")).get("kind")
        if kind in ("independent_review", "self_review"):
            same = kind == "self_review"
    return wrote, reader, same, note


def _review_cost(q: _Quest, stage: str) -> dict[str, Any] | None:
    """What a stage's reading cost: the calls its reviewer made (``None`` for a stage no model reads), their tokens, and
    their price when the cost record has one (``cost.summary.json``, per step). A person reads this beside who the reader
    was to see which readings are worth a stronger model."""
    if stage not in _READERS:
        return None
    rows = [r for r in q.calls if _reads(stage, r.get("node"))]
    if stage == "plan" and not rows:
        return None  # the plan is read only by the reading of the topic, which a quest may not have made
    usd: float | None = None
    for node, bucket in _dict(q.cost.get("by_node")).items():
        price = _dict(bucket).get("cost_usd")
        if _reads(stage, node) and isinstance(price, (int, float)):
            usd = (usd or 0.0) + float(price)
    return {"calls": len(rows), "failed_calls": sum(1 for r in rows if r.get("outcome") not in (None, "ok")),
            "prompt_tokens": sum(_int(_dict(r.get("usage")).get("prompt_tokens")) for r in rows),
            "completion_tokens": sum(_int(_dict(r.get("usage")).get("completion_tokens")) for r in rows),
            "usd": round(usd, 4) if usd is not None else None}


def _bare(who: str) -> str:
    # The provider is dropped on purpose: one model reached through two providers is still one model, and a reading by it
    # is not an independent one. FI's own check does the same (``oracle_review.same_model`` ignores the provider), so this
    # report must agree with it.
    return who.split("/", 1)[-1]


def _evidence_line(q: _Quest) -> str:
    record = _dict(q.summary.get("evidence")) or q.evidence
    if not record:
        return ""
    try:
        from . import evidence as _evidence
        return _evidence.summary_line(record)
    except Exception:  # noqa: BLE001 -- an old record leaves the plain status
        return str(record.get("status") or "")


def _outcome(q: _Quest) -> dict[str, Any]:
    root = q.root
    marks = {"stop": _mtime(root / "needs" / "STUCK.json") if q.stuck else 0.0,
             "crash": _mtime(root / "quest_failed.md") if q.failed_md else 0.0,
             "pause": _mtime(root / ".fi" / "pause.json") if q.pause else 0.0,
             "paper": _mtime(root / "paper" / "paper.md") or _mtime(root / "paper.md")}
    kind = max(marks, key=lambda k: marks[k]) if any(marks.values()) else ""
    ev = _evidence_line(q)
    out: dict[str, Any] = {"kind": "unknown", "line": "No end record was found: the quest may still be running, or it "
                           "stopped before FI could write one.", "evidence": ev, "needs_person": False}
    if kind == "paper":
        out.update(kind="finished", line="A paper was delivered.")
    elif kind == "stop" and q.stuck.get("return_reason"):
        # A commissioned study handed back (core/commission.py): the reason leads the line a caller quotes.
        out.update(kind="honest_stop", return_reason=str(q.stuck["return_reason"]),
                   line=f"FI handed the commissioned study back ({q.stuck['return_reason']}): "
                   + _one(q.stuck.get("problem") or q.stuck.get("say"), 300) + ".")
    elif kind == "stop":
        out.update(kind="honest_stop", line="FI stopped without a paper, on purpose: "
                   + _one(q.stuck.get("problem") or q.stuck.get("say"), 300) + ".")
    elif kind == "crash":
        what = re.search(r"\*\*What happened:\*\*\s*(.+)", q.failed_md)
        node = re.search(r"\*\*Failing node:\*\*\s*`?([A-Za-z0-9_.]+)", q.failed_md)
        out.update(kind="crashed", line="The quest stopped on an error: "
                   + (_one(what.group(1), 300) if what else "see quest_failed.md.")
                   + (f" (step: {node.group(1)})" if node else ""), failing_node=node.group(1) if node else "")
    elif kind == "pause":
        decide = _one(q.pause.get("decide"), 200)
        out.update(kind="paused", line=f"Paused: {_one(q.pause.get('headline'), 200)}."
                   + (f" It waits for you: {decide}" if decide else ""), needs_person=True)
    receipt = _dict(_json(root / "needs" / "STEP_RECEIPT.json"))
    if out["kind"] == "unknown" and receipt.get("step"):
        # One step of a commissioned study run on its own (core/rerun_from.py ALONE) ends without a paper by design.
        ended, name = str(receipt.get("ended") or ""), str(receipt["step"])
        failed = [("design check" if c == "design_audit" else c.replace("_", " ")) for c, v in
                  _dict(receipt.get("checks")).items() if isinstance(v, dict) and v.get("status") == "fail"]
        out.update(kind="step_ended", step=name, line=f"The {name} step was run on its own and " + (
            "finished" + (f" with its {' and '.join(failed)} not passed" if failed else "") + "; its receipt "
            "(needs/STEP_RECEIPT.json) says what it was given, what it made and what its checks judged."
            if ended == "done" else f"stopped: {_one(receipt.get('stopped_because'), 300)}." if ended == "stopped"
            else f"ended {ended}."))
    return out


def _failure(q: _Quest, outcome: dict[str, Any], problems: list[dict[str, str]]) -> dict[str, Any] | None:
    kind = outcome["kind"]
    stage = ""
    if kind == "honest_stop":
        stage = _stuck_stage(q)
    elif kind == "crashed":
        stage = _stage_of(outcome.get("failing_node", "")) or ""
    elif kind == "paused":
        stage = {"plan": "plan", "oracle": "run", "manifest": "run", "model_output": _stage_of(
            str(_last_node(q, "node_paused"))) or "plan", "review": "review"}.get(str(q.pause.get("kind")), "")
        stage = stage or _stage_of(_last_node(q, "node_paused")) or ""
    else:
        for wanted in ("not fixed", "left out"):
            bad = sorted((p for p in problems if p["status"] == wanted), key=lambda p: STAGES.index(p["stage"]))
            if bad:
                stage = bad[0]["stage"]
                break
    if not stage:
        return None
    chain = [f"{p['found_by']}: {p['text']} -> {p['status']}" for p in problems if p["stage"] == stage]
    if kind in ("honest_stop", "crashed", "paused"):
        chain.append(outcome["line"])
    if kind == "honest_stop":
        chain = [*[f"FI tried: {_one(t, 200)}" for t in _list(q.stuck.get("tried"))], *chain]
    return {"stage": stage, "chain": chain}


def _last_node(q: _Quest, kind: str) -> str:
    for e in reversed(q.audit):
        if e.get("kind") == kind and e.get("node"):
            return str(e["node"])
    return ""


def _suggestions(q: _Quest, stages: dict[str, dict[str, Any]], outcome: dict[str, Any],
                 failure: dict[str, Any] | None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []

    def add(text: str, source: str) -> None:
        if not any(s["text"] == text for s in out):
            out.append({"text": text, "source": source})

    # What the record itself says to do comes first.
    if outcome["kind"] == "crashed":
        m = re.search(r"\*\*What to do:\*\*\s*(.+)", q.failed_md)
        if m and _is_choice(m.group(1)):
            add(_one(m.group(1), 300), "quest_failed.md")
    if outcome["kind"] == "paused" and _is_choice(str(q.pause.get("recommended") or "")):
        add(_one(q.pause["recommended"], 300), ".fi/pause.json")
    # The paper's "Preliminary result" line says what is wrong with the result, not how to change it: the key is told here.
    try:
        marked = "**Preliminary result.**" in (q.root / "paper" / "paper.md").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        marked = False
    if marked:
        add("The paper is marked as a preliminary result because the study was set up to explore, or did not say what its "
            "result is for: to run it for research, set `result_use: research` in the configuration.", "paper/paper.md")
    # A step that timed out or was limited, again and again.
    errors: dict[tuple[str, str], int] = Counter()
    for r in q.calls:
        if r.get("outcome") not in (None, "ok"):
            errors[(str(r.get("node", "")).split(".")[0], str(r["outcome"]))] += 1
    for (node, what), n in sorted(errors.items(), key=lambda kv: -kv[1]):
        if n < 2:
            continue
        if what == "ReadTimeout":
            add(f"The step '{node}' timed out {n} times: raise provider.node_http_timeout_s for it, or give it a faster "
                f"model (provider.node_models.{node}).", ".fi/model_calls.jsonl")
        elif what == "HTTPStatusError":
            add(f"The step '{node}' was refused by the provider {n} times (an HTTP error, such as a rate limit): wait, or "
                f"route that step to another provider (provider.node_providers.{node}).", ".fi/model_calls.jsonl")
        else:
            add(f"The step '{node}' ended with '{what}' {n} times: try another model for it "
                f"(provider.node_models.{node}).", ".fi/model_calls.jsonl")
    # A stage read by the model that wrote it.
    order = [failure["stage"]] if failure else []
    order += [s for s in STAGES if s not in order]
    for stage in order:
        row = stages[stage]
        if row["same_model"] and stage in _READERS:
            reader_key = _pairs.READER_STEP.get(stage) or _READERS[stage][0]
            if row["problems"]["total"] or stage == (failure or {}).get("stage") or stage == "code":
                add(f"The {STAGE_NAME[stage].lower()} stage was read by the model that wrote it "
                    f"({row['reviewed_by'] or 'the same model'}): give the reading step another provider's model "
                    f"(provider.node_providers.{reader_key}: name, model, base_url, api_key_env)"
                    + (" - until it is set, the code is read by `oracle_review`, the step that reads the plan's checks"
                       if stage == "code" else "") + ".",
                    {"checks": ".fi/oracle_review.json", "code": ".fi/code_review.json"}.get(stage, ".fi/model_calls.jsonl"))
    # The stage with the most problems left.
    left = {s: stages[s]["problems"]["not_fixed"] + stages[s]["problems"]["left_out"] for s in STAGES}
    worst = max(left, key=lambda s: left[s])
    if left[worst] >= 2 and worst in ("code", "design", "plan", "run"):
        who = f" (now {stages[worst]['wrote'][0]})" if stages[worst]["wrote"] else ""
        add(f"Most problems left are in the {STAGE_NAME[worst].lower()}: try a stronger model for it{who} "
            f"(provider.node_models.{_KEY[worst]}, or another provider with provider.node_providers.{_KEY[worst]}).", "QUALITY: problems per stage")
    # A check that kept failing for a reason the record names.
    repeated = [p for p in _oracle_problems(q) if "failed " in p["text"] and "times" in p["text"] and p["status"] != "fixed"]
    for p in repeated[:2]:
        add(f"A known-answer check kept failing ({_one(p['text'], 170)}). Either the check or the code is wrong; "
            f"try another model for the code (provider.node_models.implement) or the plan (provider.node_models.plan).",
            p["source"])
    # A pause or an honest stop with no record advice: the stage's own model.
    if outcome["kind"] == "honest_stop" and not any("provider.node_models" in s["text"] for s in out):
        stage = failure["stage"] if failure else "analysis"
        add(f"Run it again with another model for the {STAGE_NAME[stage].lower()} (provider.node_models.{_KEY[stage]}).",
            "needs/STUCK.json")
    return out


def _cost(q: _Quest) -> dict[str, Any]:
    by_model: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failed_calls": 0})
    for r in q.calls:
        row = by_model[_who(r)]
        u = _dict(r.get("usage"))
        row["calls"] += 1
        row["prompt_tokens"] += _int(u.get("prompt_tokens"))
        row["completion_tokens"] += _int(u.get("completion_tokens"))
        row["failed_calls"] += 0 if r.get("outcome") in (None, "ok") else 1
    if not by_model and _dict(q.cost.get("by_node")):
        by_model["(not recorded per model)"] = {"calls": _int(q.cost.get("total_requests")),
                                                "prompt_tokens": _int(q.cost.get("total_prompt_tokens")),
                                                "completion_tokens": _int(q.cost.get("total_completion_tokens")),
                                                "failed_calls": 0}
    usd = q.cost.get("total_cost_usd")
    return {"by_model": dict(by_model),
            "calls": sum(m["calls"] for m in by_model.values()),
            "prompt_tokens": sum(m["prompt_tokens"] for m in by_model.values()),
            "completion_tokens": sum(m["completion_tokens"] for m in by_model.values()),
            "usd": usd if isinstance(usd, (int, float)) else None}


def _config(q: _Quest, stages: dict[str, dict[str, Any]]) -> dict[str, Any]:
    prov = _dict(q.config.get("provider"))
    c = Counter(_who(r) for r in q.calls)
    main = str(prov.get("model") or "")
    if main and prov.get("name"):
        main = f"{prov['name']}/{main}"
    main = main or (c.most_common(1)[0][0] if c else "")
    routed: dict[str, str] = {}
    for node, model in _dict(prov.get("node_models")).items():
        routed[str(node)] = str(model)
    if not routed:
        per_node: dict[str, Counter] = defaultdict(Counter)
        for r in q.calls:
            per_node[str(r.get("node", "")).split(".")[0]][_who(r)] += 1
        for node, cnt in per_node.items():
            who = cnt.most_common(1)[0][0]
            if who != main and node in {n for names in (*_WRITERS.values(), *_READERS.values()) for n in names}:
                routed[node] = who
    return {"main_model": main, "routed": dict(sorted(routed.items()))}


def _run_started(q: _Quest) -> float | None:
    """When the current run began: the latest ``quest_started`` in the audit trace (a resume writes one too)."""
    for e in reversed(q.audit):
        if e.get("kind") == "quest_started":
            return _epoch(e.get("ts"))
    return None


def _stamp(t: float | None) -> str | None:
    return datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds") if t else None


def _day(iso: Any) -> str:
    return str(iso or "an unknown time").replace("T", " ")[:16]


def _code_metrics(q: _Quest) -> dict[str, Any]:
    """What the code step measured about itself: how many functions of the model's package were written and passed their
    check (``.fi/function_steps.json``), and what the second model's reading of the code came to (``.fi/code_review.json``):
    whether the final version was read, the open findings in each reading and whether the repairs converged."""
    functions = [f for f in _dict(q.function_steps.get("functions")).values() if isinstance(f, dict)]
    cr = q.code_review
    readings = [r for r in _list(cr.get("readings")) if isinstance(r, dict)]
    return {"functions_done": sum(1 for f in functions if f.get("status") == "done"), "functions_total": len(functions),
            "final_version_read": bool(cr.get("final_read")) if (readings or cr.get("read_version") or cr.get("skipped")
                                                                  or cr.get("error")) else None,
            "open_per_reading": [_int(r.get("open")) for r in readings],
            "open_high_per_reading": [_int(r.get("high")) for r in readings],
            "repairs_converged": cr.get("converged") if isinstance(cr.get("converged"), bool) else None,
            "repair_requests": _int(cr.get("repair_calls")), "repair_rounds": _int(cr.get("send_backs")),
            "repairs_stopped": str(cr.get("repairs_stopped") or ""),
            "parts_not_read": [str(x) for x in _list(cr.get("parts_not_read"))],
            "issues": _issue_rows(cr, getattr(q, "root", None)), "issue_summary": _issue_summary(cr),
            "open_changing_per_reading": [_int(r.get("changing", r.get("high"))) for r in readings]}


def _issue_rows(cr: dict[str, Any], root: Path | None = None) -> list[dict[str, Any]]:
    """One row per issue of the code reader (a stable id; :mod:`core.code_findings`): what it concerns, whether it can change
    a reported result, whether a failing test showed it, whether and by which model it was repaired, and whether it is
    still open after the last reading."""
    from . import code_findings as _issues
    from . import code_reach as _code_reach

    never_run = _code_reach.never_run_in(root) if root is not None else (lambda _f, _g: False)
    rows = []
    for issue in _issues.ranked(cr, only_open=False):
        outcome = str(issue.get("outcome") or "")
        readings = [r for r in _list(issue.get("readings")) if isinstance(r, dict)]
        still = bool(readings) and readings[-1].get("status") == "open" and outcome != _issues.FIXED
        rows.append({
            "id": str(issue.get("id") or ""), "what": _one(issue.get("text"), 110),
            "where": " ".join(x for x in (str(issue.get("file") or ""), str(issue.get("function") or "")) if x),
            "changes_result": bool(issue.get("changes_result")),
            "demonstrated": issue.get("demonstrated") if isinstance(issue.get("demonstrated"), bool) else None,
            "repaired": outcome == _issues.FIXED, "not_repaired_shown": _issues.shown_not_repaired(issue), "repaired_by": str(issue.get("fixed_by") or ""),
            "about_fi": bool(issue.get("fi_own")), "open": still and not issue.get("fi_own"), "outcome": outcome, "plan_problem": bool(issue.get("plan_conflict")) or outcome == _issues.PLAN_PROBLEM,
            "reason": _one(issue.get("reason"), 140), "seen_in": len(readings),
            "reported_as": [str(k) for k in _list(issue.get("reported_as"))],
            "at_gate": issue.get("at_gate") if isinstance(issue.get("at_gate"), dict) else {},
            "about_plan_text": bool(issue.get("about_plan_text")),
            "refuted_by": [str(n) for n in _list(issue.get("refuted_by"))],
            "untied_plan_item": [str(n) for n in _list(issue.get("untied_plan_item"))],
            "rerun_unchanged": bool(issue.get("rerun_unchanged")),
            "rerun_moved_checks": bool(issue.get("rerun_moved_checks")),
            "rerun_redrawn": bool(issue.get("rerun_redrawn")),
            "never_run": bool(issue.get("never_run")) or never_run(issue.get("file"), issue.get("function"))})
    return rows


def _issue_summary(cr: dict[str, Any]) -> dict[str, Any]:
    from . import code_findings as _issues

    summary = _issues.summary(cr)
    return {**summary, "line": _issues.convergence_line(cr)}


def _left_out_of_paper(q: _Quest) -> list[dict[str, Any]]:
    """The quantities FI took out of the results the paper may use, and why (``needs/RESULT_CHECK.json``): one entry per
    quantity, with the names it was found under in the results."""
    out: list[dict[str, Any]] = []
    record = q.result_check
    from . import result_checks as _result_checks

    named = {str(k) for c in map(_dict, _list(record.get("checks"))) for k in _list(c.get("keys"))}
    for c in map(_dict, _list(record.get("checks"))):
        if c.get("quantity") and _result_checks.takes_out(record, c):
            out.append({"quantity": str(c["quantity"]), "why": _one(c.get("note"), 300),
                        "names_in_results": [str(k) for k in _list(c.get("keys"))]})
    rest = [str(k) for k in _list(record.get("removed_quantities")) if str(k) not in named]
    if rest:
        out.append({"quantity": ", ".join(rest[:6]), "why": _one(record.get("note"), 300), "names_in_results": rest})
    return out


def _kept_outside_range(q: _Quest) -> list[dict[str, Any]]:
    """The quantities kept in the results although their values are outside the range the plan expected
    (``kept_bound_breaks`` of ``needs/RESULT_CHECK.json``): one entry per quantity, with the range and the furthest value."""
    from . import result_checks as _result_checks

    return [{"quantity": name, "bound": _one(r.get("bound"), 120), "note": _one(r.get("note"), 400)}
            for name, r in _result_checks.kept_bound_breaks(q.root).items()]


def _paper_records(q: _Quest) -> dict[str, Any]:
    """What FI recorded about the run that the paper itself does not carry (``core/paper_facts.py``): how the result was
    reached (design revisions, runs), the run record (seed, measured run time, trial counts, a reduced size, the topic's
    requirements not done, reviewer objections), the open points in the code, and what FI's check of the paper against these
    records found the last time it ran. Each part is empty when its record says nothing."""
    from . import code_review as _cr
    from . import disclosure as _d
    from . import paper_facts as _pf

    root = q.root
    engine = _dict(q.config.get("engine"))
    topic = str(q.config.get("topic") or "")
    out: dict[str, Any] = {"how_reached": "", "run_record": "", "code_findings": "", "page_limit": "", "paper_check": {},
                           "unchecked_words": list(q.record_words), "not_done": [],
                           # every sentence the claim check found unsupported that stays in the paper, in full with
                           # its reason: the paper carries no mark of them, so this is where a reader finds them
                           "unsupported_standing": [{"claim": " ".join(str(_dict(r).get("claim") or "").split()),
                                                     "why": " ".join(str(_dict(r).get("evidence") or "").split())}
                                                    for r in q.unsupported_standing
                                                    if str(_dict(r).get("claim") or "").strip()]}
    # The study as the quest resolved it (the commission's method decides whether a quest needs no simulation, or is a survey):
    # the last design route records both. A quest with no such record falls back to the YAML.
    resolved = next((_dict(e.get("facts")) for e in reversed(q.decisions("design")) if _dict(e.get("facts"))), {})
    no_sim = bool(resolved.get("no_simulation", engine.get("no_simulation")))
    survey = bool(resolved.get("survey_mode", engine.get("survey_mode")))
    try:
        out["how_reached"] = _d.paragraph(root, no_simulation=no_sim, survey=survey).replace(_d.LEAD + " ", "")
        wall, least = _pf.measured_run_time(root, None)
        out["run_record"] = _d.run_record(root, topic=topic, duration_s=wall).replace(_d._RECORD_LEAD + " ", "")
        if wall is None and least is not None:
            out["run_record"] += (f" FI did not record how long the whole experiment took; the trials alone took at least "
                                  f"{_d._plain_seconds(least)}.")
        out["code_findings"] = _cr.findings_block(root, root / "code").replace(
            "**Open points in the code that produced these results.** ", "")
        out["page_limit"] = _pf.page_limit_text(root)
        # what the study did not do, from FI's records (the paper carries none of it): an open point in the code is in
        # the code section and each unsupported claim has a row of its own among the paper's problems
        out["not_done"] = [i.sentence for i in _pf.required_items(root)
                           if i.kind not in (_pf.CODE_FINDING, _pf.UNSUPPORTED_CLAIMS)]
        kept = _pf.kept_check(root)
        out["paper_check"] = {"hits": [str(h) for h in _list(kept.get("hits"))],
                              "unfilled": [str(u) for u in _list(kept.get("unfilled"))],
                              "untraced": [_dict(r) for r in _list(kept.get("untraced_numbers"))],
                              "removed": [_dict(r) for r in _list(kept.get("removed_numbers"))],
                              "taken_out": [_dict(r) for r in _list(kept.get("taken_out_values"))],
                              "not_filled": str(kept.get("not_filled_by_fi") or "")}
    except Exception:  # noqa: BLE001 -- a record that cannot be read leaves its part out
        pass
    return out


def build(quest_root: Path | str, *, running: bool | None = None) -> dict[str, Any]:
    """The report of one quest, from its records. Never raises for a missing or old-format record.

    ``running`` says whether the quest is running now; ``None`` finds out the way the quest list does
    (``quest_title.looks_running``). A running quest's outcome is "running", never an earlier run's stop or paper."""
    root = Path(quest_root)
    q = _Quest(root)
    if running is None:
        try:
            from . import quest_title
            running = quest_title.looks_running(root)
        except Exception:  # noqa: BLE001
            running = False
    started = _run_started(q)
    problems: list[dict[str, str]] = [*_plan_problems(q), *_checks_problems(q), *_design_problems(q), *_code_problems(q),
                                      *_run_problems(q), *_analysis_problems(q), *_paper_problems(q), *_citation_problems(q),
                                      *_review_problems(q),
                                      *_call_problems(q)]
    seconds = _durations(q.study_audit)
    stages: dict[str, dict[str, Any]] = {}
    for stage in STAGES:
        wrote, reader, same, note = _stage_models(q, stage)
        calls = [r for r in q.calls if _stage_of(str(r.get("node", ""))) == stage]
        mine = [p for p in problems if p["stage"] == stage]
        count = Counter(p["status"].replace(" ", "_") for p in mine)
        stages[stage] = {
            "stage": stage, "wrote": wrote, "reviewed_by": reader, "same_model": same, "review_note": note,
            "problems": {"total": len(mine) - count["disclosed"], "fixed": count["fixed"], "not_fixed": count["not_fixed"],
                         "left_out": count["left_out"], "disclosed": count["disclosed"], "items": mine},
            "calls": len(calls), "failed_calls": sum(1 for r in calls if r.get("outcome") not in (None, "ok")),
            "prompt_tokens": sum(_int(_dict(r.get("usage")).get("prompt_tokens")) for r in calls),
            "completion_tokens": sum(_int(_dict(r.get("usage")).get("completion_tokens")) for r in calls),
            "seconds": round(seconds[stage]) if stage in seconds else None,
            "review_cost": _review_cost(q, stage),
        }
    outcome = _outcome(q)
    if running:
        previous = _dict(_json(root / ".fi" / "quality.json")).get("written_at")
        outcome = {"kind": "running", "needs_person": False, "evidence": "",
                   "line": "The quest is running now" + (f" (this run started {_day(_stamp(started))})" if started else "")
                   + ". This report is built from the records so far; the outcome is not known yet."
                   + (f" The QUALITY.md in the quest folder is from the previous run of {_day(previous)}." if previous else "")}
    failure = None if running else _failure(q, outcome, problems)
    totals = Counter(p["status"].replace(" ", "_") for p in problems)
    total = len(problems) - totals["disclosed"]  # a disclosure is neither fixed nor failed: it is not in the rate
    quest_id = str(q.summary.get("quest_id") or (q.audit[0].get("quest_id") if q.audit else "") or root.name)
    return {
        "schema": SCHEMA, "written_at": _stamp(time.time()), "run_started_at": _stamp(started), "running": bool(running),
        "quest_id": quest_id, "title": str(q.summary.get("title") or q.config.get("title") or ""),
        "outcome": outcome, "stages": [stages[s] for s in STAGES], "failure": failure, "code": _code_metrics(q),
        "pilot": _pilot_summary(q),
        "trial_checks": _trial_checks_summary(q),
        "citations": _citations(q),
        "paper_pdf": _paper_pdf(q),
        "left_out_of_paper": _left_out_of_paper(q),
        "kept_outside_range": _kept_outside_range(q),
        "paper_records": _paper_records(q),
        "suggestions": _suggestions(q, stages, outcome, failure), "cost": _cost(q), "config": _config(q, stages),
        "problems": {"total": total, "fixed": totals["fixed"], "not_fixed": totals["not_fixed"],
                     "left_out": totals["left_out"],
                     "disclosed": totals["disclosed"],
                     "fixed_rate": round(totals["fixed"] / total, 3) if total else None},
        "seconds": sum(seconds.values()) if seconds else None,
    }


# ------------------------------------------------------------------------------------------------- rendering

def _n(value: int | None) -> str:
    return "-" if value is None else f"{value:,}"


def _span(seconds: int | None) -> str:
    if seconds is None:
        return "-"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m" if h else (f"{m}m {s:02d}s" if m else f"{s}s")


def _issue_lines(code: dict[str, Any]) -> list[str]:
    """The code reader's findings by stable id: shown by a test or not, repaired and by which model, still open and whether
    it changes a result. The convergence statement counts the issues a test showed to change a result, not findings per
    reading (the same issue comes back reworded)."""
    summary = code.get("issue_summary") or {}
    lines = ["", "### Findings of the code reader, by id", ""]
    if summary.get("line"):
        lines += [summary["line"] + ".", ""]
    models = summary.get("fixed_by") or {}
    if models:
        lines += ["Repaired by: " + ", ".join(f"{m} ({n})" for m, n in sorted(models.items())) + ".", ""]
    lines += ["| id | where | what | changes a result | shown by a failing test | repaired | still open |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in code["issues"][:40]:
        if row.get("refuted_by"):
            shown = "no: a repair of it broke a known-answer check the code meets, and the model that reads the code judged it not to be a fault"
        elif row["demonstrated"] is False:
            shown = ("no: the test passed on the code, so it was not repaired" if "passes on the current code" in row["reason"]
                     else "no usable test could be written, so it was not repaired")
        else:
            shown = "yes" if row["demonstrated"] else "not tested"
        repaired = f"yes, by {row['repaired_by']}" if row["repaired"] else ("no" + (f" ({row['reason']})" if row["reason"] else ""))
        if row.get("about_fi"):
            shown = "not tested"
            repaired = "no: it is about lines FI wrote, not the study's code"
            still = "no: it is about FI's own lines, so it is kept here for FI to fix; it was not repaired and changes nothing"
        elif row["plan_problem"]:
            still = "plan problem: the plan contradicts itself, asked of the plan's model"
            if row.get("not_repaired_shown"):
                still += "; it was shown by a failing test and is not repaired"
        elif row["open"] and row.get("refuted_by"):
            still = "no: judged not to be a fault"
        elif row["open"] and row.get("never_run"):
            still = "yes, but the run never calls this code, so it changes nothing reported; it is kept here, not in the paper"
        elif row["open"] and row.get("at_gate", {}).get("outcome") == "left_out":
            keys = ", ".join(str(k) for k in _list(row["at_gate"].get("keys"))[:3])
            why_out = ("still fails, and a repair that passes it changes the reported number"
                       if row["at_gate"].get("rerun") == "changed"
                       else "still fails, and FI did not establish whether the value is wrong or missing")
            still = f"yes: its test {why_out}, so FI left {keys} out of the results the paper uses, and the paper says so"
        elif row["open"] and row.get("rerun_moved_checks"):
            same = "with new random numbers" if row.get("rerun_redrawn") else "with the same random numbers"
            still = (f"yes, but the study run again on a repaired copy of the code, {same}, moves only numbers FI checks the "
                     "code with: no reported result moves beyond its uncertainty, and it is kept here")
        elif row["open"] and row.get("rerun_unchanged"):
            still = ("yes, but the study run again on a repaired copy of the code, with the same random numbers, reports no other "
                     "number beyond its uncertainty: it changes no reported number, and it is kept here")
        elif row["open"] and row.get("untied_plan_item"):
            still = ("yes, but the plan names " + ", ".join(row["untied_plan_item"][:2]) + ", and FI did not place it on any "
                     "declared result; its test fails on text FI wrote from the plan, not on a number the code computed, so no "
                     "reported number is changed, and it is kept here")
        elif row["open"] and row.get("about_plan_text"):
            still = ("yes, but its test fails on text FI wrote from the plan, not on a number the code computed; no reported "
                     "number is changed, and it is kept here")
        elif row["open"] and row.get("at_gate", {}).get("outcome") == "not_computed":
            still = "yes: the code does not compute it, and the paper says so as a part not done"
        elif row["open"]:
            still = ("yes, and it changes a result" if row["changes_result"] else
                     f"yes, but the results hold it as {', '.join(row['reported_as'][:3])}: a difference of names"
                     if row.get("reported_as") else "yes, but it changes nothing reported")
        elif row.get("not_repaired_shown"):
            still = "no, the last reading no longer flags it, but it was shown by a failing test and is not repaired"
        else:
            still = "no"
        lines.append(f"| {_cell(row['id'])} | {_cell(row['where'] or '-')} | {_cell(row['what'])} | "
                     f"{'yes' if row['changes_result'] else 'no'} | {_cell(shown)} | {_cell(repaired)} | {_cell(still)} |")
    if len(code["issues"]) > 40:
        lines.append(f"(+{len(code['issues']) - 40} more in .fi/code_review.json)")
    return lines


def _cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def _paper_pdf_line(pdf: dict[str, Any]) -> str:
    pages = f", {pdf['pages']} pages" if pdf.get("pages") else ""
    if not pdf["typeset"]:
        return f"paper.pdf is **not typeset**: a browser drew it{pages}. Why: {_one(pdf['reason'], 300)}"
    changed = len(pdf["glyphs_replaced"])
    return (f"paper.pdf is typeset by {pdf['engine'] or 'LaTeX'}{pages}."
            + (f" {changed} character(s) are printed in another form or font than the text's:" if changed else ""))


def _citations_line(c: dict[str, Any]) -> str:
    n = c.get("counts") or {}
    who = (f" Read by {c.get('reader')}" + (", the model that wrote the paper." if c.get("reader_is_writer") else ".")
           if c.get("reader") else "")
    return (f"{n.get('citations', 0)} citation(s): {n.get('supported', 0)} backed by a passage of the retrieved text as "
            f"written, {n.get('found_unsupported', 0)} found unsupported and fixed ({n.get('replaced', 0)} cited to another "
            f"source, {n.get('reworded', 0)} reworded, {n.get('citation_dropped', 0)} citation dropped, "
            f"{n.get('sentence_dropped', 0)} sentence dropped)"
            + (f", {n.get('unchecked')} could not be checked" if n.get("unchecked") else "") + "." + who)


def _paper_record_lines(records: dict[str, Any]) -> list[str]:
    """The section of what FI recorded about the run that the paper does not carry, and what its check of the paper found."""
    labels = (("how_reached", "How this result was reached"), ("run_record", "What FI recorded about the run"),
              ("code_findings", "Open points in the code that produced the results"),
              ("page_limit", "Page limit and supplement"))
    parts = [(title, records.get(key)) for key, title in labels if records.get(key)]
    check = records.get("paper_check") or {}
    hits = [h for h in check.get("hits") or [] if h]
    unfilled = [u for u in check.get("unfilled") or [] if u]
    untraced = [r for r in check.get("untraced") or [] if isinstance(r, dict)]
    removed = [r for r in check.get("removed") or [] if isinstance(r, dict)]
    taken_out = [r for r in check.get("taken_out") or [] if isinstance(r, dict)]
    not_filled = str(check.get("not_filled") or "")
    unchecked = [str(x) for x in records.get("unchecked_words") or [] if x]
    not_done = [str(x) for x in records.get("not_done") or [] if x]
    standing = [_dict(c) for c in records.get("unsupported_standing") or [] if _dict(c).get("claim")]
    if (not parts and not hits and not unfilled and not untraced and not removed and not taken_out
            and not not_filled and not unchecked and not not_done and not standing):
        return []
    lines = ["", "## What FI recorded that the paper does not carry", "",
             "These are FI's records of the run. The paper's measured run time and trial counts are filled in by FI from "
             "these records; the rest is kept here, not put into the paper.", ""]
    for title, text in parts:
        lines += [f"### {title}", "", str(text).strip(), ""]
    if not_done:
        lines += ["### What the study did not do", "", *[f"- {_cell(x)}" for x in not_done], ""]
    if standing:
        lines += ["### Sentences the claim check found unsupported, left in the paper as written", "",
                  "The run's results and the cited sources were not found to support these sentences; the paper "
                  "has no mark beside them, and its body ends with one sentence that points to this report.", ""]
        lines += [f"- {_cell(str(c['claim']))}" + (f" (why: {_cell(str(c['why']))})" if c.get("why") else "")
                  for c in standing]
        lines.append("")
    if hits:
        lines += ["### Where the paper still disagrees with these records", "",
                  "FI sent the paper back to be rewritten for these and the review rounds ended before they were settled:", ""]
        lines += [f"- {_cell(_one(h, 300))}" for h in hits]
        lines.append("")
    if untraced:
        lines += ["### Numbers not traced to the plan or FI's records", "",
                  "The writer typed these numbers instead of using the results FI fills in from its own records, and the "
                  "review rounds ended before the writer fixed them. They stay in the paper as written; FI cannot say they "
                  "are right, and check them before you rely on them:", ""]
        lines += [f"- {_cell(str(r.get('number')))}: {_cell(_one(r.get('sentence'), 240))}" for r in untraced]
        lines.append("")
    if removed:
        lines += ["### Numbers taken out of the paper", "",
                  "An earlier FI wrote this record. The writer typed these numbers instead of using the results FI fills in from "
                  "its own records, and the review rounds ended before the writer fixed them, so each is replaced by "
                  "\"[number removed]\" in that paper:", ""]
        lines += [f"- {_cell(str(r.get('number')))}: {_cell(_one(r.get('sentence'), 240))}" for r in removed]
        lines.append("")
    if taken_out:
        lines += ["### Values taken out of the paper", "",
                  "The paper asked for these values, but FI has no record that fills them and the review rounds ended before "
                  "the writer fixed the key. FI put no number in their place: the sentence, table row or line that held "
                  "each is removed (a record an older FI wrote may say a value was replaced by \"[number removed]\"):", ""]
        lines += [f"- {_cell(str(r.get('how')))}: {_cell(_one(r.get('sentence'), 240))} (`{_cell(str(r.get('key')))}`)"
                  for r in taken_out]
        lines.append("")
    if unchecked:
        lines += ["### The paper's own words FI did not check", "",
                  "FI states what the search found against the baseline and which known-answer checks did not pass itself, "
                  "from its records. These sentences of the writer's word the same facts, and FI's records say otherwise; "
                  "FI does not read free text to decide, so they stay in the paper as written:", ""]
        lines += [f"- {_cell(x)}" for x in unchecked]
        lines.append("")
    if not_filled:
        lines += ["### Result numbers in this paper", "",
                  ("The study has no per-setting trial record, so FI could not fill in the paper's result numbers from its "
                   "records, and they were not checked against the plan." if not_filled == "no_records" else
                   "This paper was written before FI filled in its result numbers from its own records, so its numbers were "
                   "not checked against the plan; run the write step again to have them filled in."), ""]
    if unfilled:
        lines += ["### Values FI could not fill in", "",
                  "The paper asks for these values, but FI has no record of them, so the paper reads \"not recorded\" there:",
                  ""]
        lines += [f"- `{_cell(u)}`" for u in unfilled]
        lines.append("")
    return lines


def render(report: dict[str, Any]) -> str:
    """QUALITY.md: plain words for a scientist."""
    o = report["outcome"]
    lines = ["# Quality report", "", f"Written {_day(report.get('written_at'))}"
             + (f", for the run that started {_day(report['run_started_at'])}" if report.get("run_started_at") else "") + ".", "",
             f"Quest `{report['quest_id']}`" + (f" - {report['title']}" if report.get("title") else ""),
             "", "## Outcome", "", o["line"] + (f" Evidence: {o['evidence']}" if o.get("evidence") else ""), "",
             "## Stage by stage", "",
             "| Stage | Written by | Read by | Reading cost | Problems found | Fixed / not fixed / left out | Calls | Tokens (prompt/completion) | Time |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in report["stages"]:
        p = s["problems"]
        reader = s["reviewed_by"] or "-"
        if s["same_model"] and s["reviewed_by"]:
            reader += " (same model)"
        elif s["review_note"] and not s["reviewed_by"]:
            reader = _one(s["review_note"], 60)
        first = "; ".join(f"{_one(i['text'], 90)} [{i['found_by']}]" for i in p["items"][:3])
        more = f" (+{len(p['items']) - 3} more)" if len(p["items"]) > 3 else ""
        shown = f"{p['total']}" + (f" ({p['disclosed']} disclosed)" if p.get("disclosed") else "")
        rc = s.get("review_cost")
        cost = "-" if not rc or not rc["calls"] else (
            f"{rc['calls']} call{'s' if rc['calls'] != 1 else ''}, {_n(rc['prompt_tokens'])} / {_n(rc['completion_tokens'])} tokens"
            + (f", ${rc['usd']:.2f}" if rc.get("usd") is not None else ""))
        lines.append(f"| {STAGE_NAME[s['stage']]} | {_cell(', '.join(s['wrote']) or '-')} | {_cell(reader)} | {_cell(cost)} | "
                     f"{shown}{(': ' + _cell(first) + more) if first else ''} | "
                     f"{p['fixed']} / {p['not_fixed']} / {p['left_out']} | {s['calls']}"
                     f"{(' (' + str(s['failed_calls']) + ' failed)') if s['failed_calls'] else ''} | "
                     f"{_n(s['prompt_tokens'])} / {_n(s['completion_tokens'])} | {_span(s['seconds'])} |")
    code = report.get("code") or {}
    if code.get("functions_total"):
        lines += ["", f"Functions written and tested: {code['functions_done']} of {code['functions_total']}."]
    if code.get("final_version_read") is not None:
        lines += ["", "The final version of the code was " + ("" if code["final_version_read"] else "not ")
                  + "read by a second model."
                  + (" The reading stopped before these parts of the code were read: "
                     + "; ".join(code["parts_not_read"]) + "." if code.get("parts_not_read") else "")
                  + (" Open findings per reading: " + ", ".join(
                      f"{n} ({h} high-severity)" for n, h in zip(code["open_per_reading"], code["open_high_per_reading"]))
                     + "." if code.get("open_per_reading") else "")
                  + ("" if code.get("repairs_converged") is None else
                     " The repairs " + ("converged." if code["repairs_converged"] else
                                        "did not converge (they were stopped when a round did not reduce the open "
                                        "findings that change a result)."))
                  + (f" Repairs ended because {code['repairs_stopped']}; {code['repair_rounds']} round(s) and "
                     f"{code['repair_requests']} request(s) were used." if code.get("repairs_stopped") else "")]
    if code.get("issues"):
        lines += _issue_lines(code)
    pilot = report.get("pilot")
    if pilot:
        lines += ["", f"Pilot check: {pilot['says']}. Repairs it caused: {pilot['repairs']}."]
    trials = report.get("trial_checks")
    if trials:
        lines += ["", "## FI's checks of the trials", ""]
        if trials.get("not_run"):
            lines += [f"{line}." for line in trials["lines"]]
        else:
            lines += ["FI counted the failed trials of each setting and measured the intervals and standard errors the "
                      "simulation reports against the true values it was given:"]
            lines += [f"- {line}" for line in trials["lines"]]
    lines += ["", "## Where it failed", ""]
    f = report.get("failure")
    if f:
        lines.append(f"The first stage where something could not be fixed: **{STAGE_NAME[f['stage']]}**.")
        lines += ["", *[f"{i}. {_one(c, 300)}" for i, c in enumerate(f["chain"], 1)]]
    else:
        lines.append("Nothing was left unfixed that stopped the quest." if o["kind"] == "finished"
                     else "The records name no stage where the quest could not go on.")
    cites = report.get("citations")
    if cites:
        lines += ["", "## Citations", "", _citations_line(cites), ""]
        for r in cites["citations"]:
            if str(r.get("action") or "").startswith("added"):
                lines.append(f"- [{r['label']}] cited in the fixed sentence: \"{_one(r.get('passage'), 200)}\"")
                continue
            # core/citation_support.py Source.kind(): FI has not read the work
            unread = r.get("kind") in ("what another source says of it", "library record only")
            backed = f"backed by {r['kind']}: " if unread else "backed by: "
            what = (f"{backed}\"{_one(r.get('passage'), 200)}\"" if r["status"] == "supported"
                    else f"{str(r['status']).replace('_', ' ')} ({_one(r.get('problem'), 160)})")
            lines.append(f"- [{r['label']}] {_one(r.get('sentence'), 90)} -- {what}")
    pdf = report.get("paper_pdf")
    if pdf:
        lines += ["", "## The PDF", "", _paper_pdf_line(pdf)]
        lines += [f"- `{_cell(str(g.get('glyph', '')))}` ({g.get('code_point', '')}) printed as "
                  f"{_cell(str(g.get('became', '')))}, {g.get('count', 1)} time(s)" for g in pdf["glyphs_replaced"]]
        lines += [f"- `{_cell(str(g.get('glyph', '')))}` ({g.get('code_point', '')}): no font here has it"
                  for g in pdf["glyphs_not_set"]]
    if report.get("left_out_of_paper"):
        lines += ["", "## Left out of the paper", "",
                  "These quantities are not in the paper's results; FI checks that the paper says so:", ""]
        lines += [f"- `{_cell(x['quantity'])}`: {_cell(x['why'])}" for x in report["left_out_of_paper"]]
    if report.get("kept_outside_range"):
        lines += ["", "## Kept outside the plan's expected range", "",
                  "These values stayed beyond the range the plan expected after the repairs; FI did not establish whether the "
                  "value or the range is wrong. They are printed as they are; the paper's closing sentence points here:", ""]
        lines += [f"- `{_cell(x['quantity'])}`: {_cell(x['note'])}" for x in report["kept_outside_range"]]
    lines += _paper_record_lines(report.get("paper_records") or {})
    lines += ["", "## What to try", ""]
    if report["suggestions"]:
        lines += [f"- {s['text']} (from {s['source']})" for s in report["suggestions"]]
    else:
        lines.append("Nothing in the records points to a change.")
    c = report["cost"]
    lines += ["", "## Cost", "", f"Total: {_n(c['calls'])} model calls, {_n(c['prompt_tokens'])} prompt and "
              f"{_n(c['completion_tokens'])} completion tokens"
              + (f", ${c['usd']:.2f}" if c.get("usd") is not None else ", price not known")
              + (f", {_span(report['seconds'])} of work" if report.get("seconds") else "") + ".", "",
              "| Model | Calls | Failed calls | Prompt tokens | Completion tokens |", "|---|---|---|---|---|"]
    for name, m in sorted(c["by_model"].items(), key=lambda kv: -kv[1]["calls"]):
        lines.append(f"| {_cell(name)} | {m['calls']} | {m['failed_calls']} | {_n(m['prompt_tokens'])} | {_n(m['completion_tokens'])} |")
    lines += ["", "Read from the records FI wrote while it ran; no model was asked and nothing was changed. "
              "A suggestion names the record it comes from.", ""]
    return "\n".join(lines)


def write(quest_root: Path | str, out_dir: Path | str | None = None, *, running: bool | None = None) -> dict[str, Any]:
    """Build the report and write ``QUALITY.md`` and ``quality.json``: at the quest root and in ``.fi/``, or both into
    ``out_dir`` when one is given (the quest is then left untouched)."""
    root = Path(quest_root)
    report = build(root, running=running)
    if out_dir is None:
        md, js = root / "QUALITY.md", root / ".fi" / "quality.json"
    else:
        target = Path(out_dir)
        md, js = target / "QUALITY.md", target / "quality.json"
    js.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(report), encoding="utf-8")
    js.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


def write_quietly(quest_root: Path | str) -> None:
    """The engine's call: a report that cannot be written never changes the quest."""
    try:
        write(quest_root, running=False)  # the engine calls this as its run ends: the run is over
    except Exception:  # noqa: BLE001
        pass


# ----------------------------------------------------------------------------------------- the cross-quest table

def quest_dirs(folders: list[Path | str]) -> list[Path]:
    """Every quest under the folders (a quest folder itself counts): a folder with a ``.fi`` or ``needs`` inside."""
    found: list[Path] = []

    def is_quest(p: Path) -> bool:
        return (p / ".fi").is_dir() or (p / "needs").is_dir()

    def walk(p: Path, depth: int) -> None:
        if is_quest(p):
            found.append(p)
            return
        if depth <= 0:
            return
        try:
            kids = sorted(k for k in p.iterdir() if k.is_dir() and not k.name.startswith("."))
        except OSError:
            return
        for k in kids:
            walk(k, depth - 1)

    for folder in folders:
        walk(Path(folder), 3)
    seen: set[Path] = set()
    return [p for p in found if not (p.resolve() in seen or seen.add(p.resolve()))]


def load(quest_root: Path) -> dict[str, Any]:
    """The stored report when there is one, else one built from the records (never written)."""
    stored = _dict(_json(Path(quest_root) / ".fi" / "quality.json"))
    if stored.get("schema") != SCHEMA:
        return build(quest_root)
    # A quest that is running now has moved on from its stored report: say so, built from the records so far.
    if build_running(Path(quest_root)):
        return build(quest_root, running=True)
    return stored


def build_running(root: Path) -> bool:
    try:
        from . import quest_title
        return bool(quest_title.looks_running(root))
    except Exception:  # noqa: BLE001
        return False


def _row(root: Path, report: dict[str, Any]) -> dict[str, Any]:
    cfg = report.get("config") or {}
    per = {s["stage"]: s["problems"]["total"] for s in report["stages"]}
    p = report["problems"]
    fail = report.get("failure") or {}
    c = report["cost"]
    return {
        "quest": report["quest_id"], "folder": str(root), "outcome": report["outcome"]["kind"],
        "main_model": cfg.get("main_model", ""),
        "routed_steps": "; ".join(f"{k}={v}" for k, v in (cfg.get("routed") or {}).items()),
        "failing_stage": fail.get("stage", ""),
        **{f"problems_{s}": per.get(s, 0) for s in STAGES},
        "problems_total": p["total"], "fixed_rate": "" if p["fixed_rate"] is None else f"{p['fixed_rate']:.0%}",
        "prompt_tokens": c["prompt_tokens"], "completion_tokens": c["completion_tokens"],
        "minutes": "" if report.get("seconds") is None else round(report["seconds"] / 60, 1),
    }


def table(folders: list[Path | str]) -> tuple[list[dict[str, Any]], str, str]:
    """One row per quest under the folders: (rows, Markdown, CSV)."""
    rows = [_row(d, load(d)) for d in quest_dirs(folders)]
    if not rows:
        return [], "No quests found.\n", ""
    cols = list(rows[0])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    shown = ["quest", "outcome", "main_model", "routed_steps", "failing_stage", *[f"problems_{s}" for s in STAGES],
             "fixed_rate", "prompt_tokens", "completion_tokens", "minutes"]
    head = {"quest": "Quest", "outcome": "Outcome", "main_model": "Main model", "routed_steps": "Routed steps",
            "failing_stage": "Failed at", "fixed_rate": "Fixed", "prompt_tokens": "Prompt tokens",
            "completion_tokens": "Completion tokens", "minutes": "Minutes",
            **{f"problems_{s}": f"Problems: {s}" for s in STAGES}}
    md = ["| " + " | ".join(head[c] for c in shown) + " |", "|" + "---|" * len(shown)]
    for r in rows:
        md.append("| " + " | ".join(_cell(str(r[c]) if c != "quest" else _one(r[c], 48)) for c in shown) + " |")
    return rows, "\n".join(md) + "\n", buf.getvalue()


def write_table(folders: list[Path | str], out_dir: Path | str) -> tuple[list[dict[str, Any]], str]:
    rows, md, csv_text = table(folders)
    if rows:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "quality_table.md").write_text(md, encoding="utf-8")
        (out / "quality_table.csv").write_text(csv_text, encoding="utf-8", newline="")
    return rows, md
