"""Going on with checks whose expected value has no stated source: the person's choice, recorded.

Under ``rigor_profile: research`` a quest stops at the plan when a check against a known answer (an oracle) does not say
where the value it expects comes from (``core/oracle_check.py::source_gaps``). Filling that in is the way on FI recommends,
and FI asks the model once itself before it stops. Some expected values need no source a person has to hunt for, and some
people know the value is right and have no time to write why. So the stop offers a third way: go on as it is.

That choice is an act of its own, like approving a change to a frozen protocol (``core/frozen_protocol.py``): it needs a
name (``--accept-checks <quest> --approve-as <you>``, the web page's *Go on as it is* button, ``@fi /accept-checks``),
and it covers only the checks the stop named. Nothing about the check itself is relaxed: each still runs and is still
judged; the evidence record keeps the gap below *independently validated* (marked "source not confirmed", with who chose
to go on), the audit trace records the choice, and the paper is told to say so plainly.

Two records under ``needs/``: ``UNSOURCED_CHECKS.json`` (which checks, why, the plan version) and
``UNSOURCED_CHECKS_ACCEPTED.json`` (who went on with them).

Where a check's expected value comes from is not something a person is asked to work out: when FI's own ask of a model
(core/engine.py ``_fill_plan_sources``) finds no source, the quest goes on by itself (:func:`go_on_by_itself`),
recorded as :data:`AUTOMATIC`, with each check marked "source not confirmed" exactly as a person's choice marks it. A
person can still make the choice under their own name (``--accept-checks``) for a stop an older FI wrote.

A check that WAS measured and failed (``Engine._oracle_gate``) is never put to a person: FI goes on by itself, the
check marked unconfirmed, recorded as automatic (:func:`offer` names the measured failures, :func:`went_on_entries`
every other check it could not confirm). The record is bound to the check's :func:`fingerprint` and to the version of the
code that computed the number (:func:`script_version`: the script the check ran, the helper modules beside it and the
model's package in ``code/``). ``needs/ORACLE_CHECK.json`` holds what the quest went on with (status ``went_on_failing``,
``went_on``). Either way the evidence keeps the result below *independently validated* (:func:`gap`), so never
publication-ready, and the paper says so (:func:`failing_disclosure`).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PENDING_NAME = "UNSOURCED_CHECKS.json"
ACCEPTED_NAME = "UNSOURCED_CHECKS_ACCEPTED.json"
#: The words a person reads for a check they went on with.
NOT_CONFIRMED = "source not confirmed"
#: Who went on, when nobody chose it: FI went on by itself (an exploration quest with a failed check, or checks whose
#: source FI could not find).
AUTOMATIC = "automatic"


def _needs(quest_root: Path) -> Path:
    return Path(quest_root) / "needs"


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write(path: Path, record: dict[str, Any]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return True
    except OSError:
        return False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _key(name: Any) -> str:
    return " ".join(str(name or "").split()).lower()


def fingerprint(oracle: dict[str, Any]) -> str:
    """What a choice to go on binds to: the check's name and the numbers it is judged by (``expected``, ``tolerance``,
    ``tolerance_mode``, ``case``, ``measure``). A check changed after the choice is a check nobody chose to go on with."""
    import hashlib

    fields = {"name": _key(oracle.get("name")),
              **{k: oracle.get(k) for k in ("expected", "tolerance", "tolerance_mode", "case", "measure")}}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def pending(quest_root: Path) -> dict[str, Any] | None:
    """What the stop named (``checks``: ``[{name, why, expected, fingerprint}]``, ``plan_version``), or ``None`` when the
    quest is not stopped for it."""
    record = _read(_needs(quest_root) / PENDING_NAME)
    return record if record and isinstance(record.get("checks"), list) and record["checks"] else None


def write_pending(quest_root: Path, checks: list[dict[str, Any]], *, plan_version: int | None,
                  model_missing: list[str] | None = None) -> dict[str, Any]:
    """Record what the stop names, and return the record with ``previous``: what the stop before this one named and at
    which plan version (``None`` the first time), so the stop can say what changed since."""
    earlier = pending(quest_root)
    record = {
        "checks": [{"name": str(c.get("name") or ""), "why": str(c.get("why") or ""), "expected": c.get("expected"),
                    "fingerprint": str(c.get("fingerprint") or "")}
                   for c in checks],
        "model_missing": list(model_missing or []),
        "plan_version": plan_version,
        "at": _now(),
        "previous": ({"checks": earlier.get("checks"), "plan_version": earlier.get("plan_version")}
                     if earlier else None),
    }
    _write(_needs(quest_root) / PENDING_NAME, record)
    return record


def clear_pending(quest_root: Path) -> None:
    try:
        (_needs(quest_root) / PENDING_NAME).unlink(missing_ok=True)
    except OSError:
        pass


def accepted(quest_root: Path) -> dict[str, Any] | None:
    """The person's choice to go on (``by``, ``via``, ``at``, ``checks``: the names), or ``None``."""
    record = _read(_needs(quest_root) / ACCEPTED_NAME)
    return record if record and record.get("by") and isinstance(record.get("checks"), list) else None


def accept(quest_root: Path, who: str, *, via: str) -> tuple[bool, str]:
    """Record that ``who`` goes on with the checks the stop named, as they are. ``(ok, what to tell the person)``.

    For a quest stopped at the plan for checks with no stated source."""
    who = " ".join(str(who or "").split())
    if not who:
        return False, ("say who is choosing to go on (--approve-as <you>): going on with checks whose expected "
                       "value has no stated source is a choice a person makes, and it is "
                       "recorded with their name")
    record = pending(quest_root)
    if record is None:
        return False, ("this quest is not stopped for checks without a stated source (needs/UNSOURCED_CHECKS.json is "
                       "not there): nothing to go on with")
    named = [c for c in record["checks"] if str(c.get("name") or "").strip() and c.get("fingerprint")]
    if not named:
        return False, ("the stop did not name its checks, so there is nothing to go on with yet: resume the quest, and "
                       "the stop names them")
    earlier = accepted(quest_root)
    # Each choice binds to the check as the stop showed it (its name and numbers), and is kept per check.
    chosen = dict((earlier or {}).get("chosen") or {})
    for c in named:
        chosen[_key(c["name"])] = {"name": c["name"], "fingerprint": c["fingerprint"], "by": who, "via": via,
                                   "at": _now(), "why": c.get("why"), "expected": c.get("expected")}
    names = [str(c["name"]) for c in named]
    entry = {
        "by": who, "via": via, "at": _now(), "checks": [v["name"] for v in chosen.values()], "chosen": chosen,
        "plan_version": record.get("plan_version"),
        "history": [*((earlier or {}).get("history") or []),
                    {"by": who, "via": via, "at": _now(), "checks": names}],
    }
    if not _write(_needs(quest_root) / ACCEPTED_NAME, entry):
        return False, "the choice could not be written to needs/ (check the folder can be written to)"
    listed = ", ".join(repr(n) for n in names)
    return True, (f"recorded: {who} goes on with {len(names)} check(s) whose expected value has no stated source "
                  f"({listed}). They still run and are still judged; each is marked “{NOT_CONFIRMED}”, and the result "
                  "and the paper say so. A check whose numbers change after this stops the quest again. Resume the "
                  "quest to go on.")


def go_on_by_itself(quest_root: Path, checks: list[dict[str, Any]], *,
                    plan_version: int | None) -> dict[str, Any] | None:
    """Record that FI goes on by itself with ``checks`` (``[{name, why, expected, fingerprint}]``: the checks whose
    expected value still has no source after FI asked a model for one), each marked "source not confirmed". Returns
    the record (as :func:`accepted` reads it), or ``None`` when there is nothing to record. A check a person already
    chose to go on with, as it is now, keeps the person's name; nothing else about any check changes."""
    named = [c for c in checks if str(c.get("name") or "").strip() and c.get("fingerprint")]
    if not named:
        return None
    write_pending(quest_root, named, plan_version=plan_version)
    earlier = accepted(quest_root)
    chosen = dict((earlier or {}).get("chosen") or {})
    for c in named:
        entry = chosen.get(_key(c["name"]))
        if isinstance(entry, dict) and entry.get("fingerprint") == c["fingerprint"]:
            continue  # a person's choice about this check, as it is now, stays theirs
        chosen[_key(c["name"])] = {"name": c["name"], "fingerprint": c["fingerprint"], "by": AUTOMATIC,
                                   "via": AUTOMATIC, "at": _now(), "why": c.get("why"), "expected": c.get("expected")}
    names = [str(c["name"]) for c in named]
    entry = {
        "by": (earlier or {}).get("by") or AUTOMATIC, "via": (earlier or {}).get("via") or AUTOMATIC, "at": _now(),
        "checks": [v["name"] for v in chosen.values()], "chosen": chosen, "plan_version": plan_version,
        "history": [*((earlier or {}).get("history") or []),
                    {"by": AUTOMATIC, "via": AUTOMATIC, "at": _now(), "checks": names}],
    }
    if not _write(_needs(quest_root) / ACCEPTED_NAME, entry):
        return None
    clear_pending(quest_root)
    return {**entry, "by": AUTOMATIC}


def who_text(by: Any) -> str:
    """Who went on with a check, as a sentence's subject: a person's name, or FI when it went on by itself."""
    return "FI (no source could be found)" if str(by or "") == AUTOMATIC else str(by or "")


def chose(quest_root: Path, oracle: dict[str, Any]) -> str | None:
    """Who chose to go on with ``oracle`` exactly as it is now (its name and numbers), or ``None``."""
    record = accepted(quest_root)
    entry = ((record or {}).get("chosen") or {}).get(_key(oracle.get("name")))
    return str(entry.get("by")) if isinstance(entry, dict) and entry.get("fingerprint") == fingerprint(oracle) else None


def changed_since(quest_root: Path, oracle: dict[str, Any]) -> bool:
    """Whether someone chose to go on with a check of this name whose numbers have changed since."""
    record = accepted(quest_root)
    entry = ((record or {}).get("chosen") or {}).get(_key(oracle.get("name")))
    return isinstance(entry, dict) and entry.get("fingerprint") != fingerprint(oracle)


def covers(quest_root: Path, oracles: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The choice to go on when it covers every check in ``oracles`` as they are now, else ``None``."""
    record = accepted(quest_root)
    if record is None or not oracles:
        return None
    return record if all(chose(quest_root, o) for o in oracles) else None


def disclosure(quest_root: Path, names: list[str]) -> str:
    """What the paper must say about ``names`` (the checks gone on with that still have no stated source), or ``""``."""
    record = accepted(quest_root)
    if record is None or not names:
        return ""
    chosen = record.get("chosen") or {}
    who = sorted({who_text((chosen.get(_key(n)) or {}).get("by") or record["by"]) for n in names})
    listed = ", ".join(repr(str(n)) for n in names)
    return (
        f"The expected values of these checks against known answers have no stated source: {listed}. "
        f"{' and '.join(who)} went on without one. Say so plainly where the checks are described (and in the "
        "discussion): each check shows the code agrees with the value the plan expected, not that the value itself is "
        "right. Do not describe these checks as validated against an independent source."
    )


# --- A check that was measured and failed: mark it unconfirmed and go on -------------------------------------------

ORACLE_RECORD = "ORACLE_CHECK.json"
#: The status of ``needs/ORACLE_CHECK.json`` when the quest went on although a check failed.
WENT_ON = "went_on_failing"
#: The word a person reads for a failed check the quest went on with.
UNCONFIRMED = "unconfirmed"


def script_version(files: dict[str, str]) -> str:
    """The version of the code that computed a check's number: one hash of each file's path and text (the script the
    check ran, the helper modules beside it and the model's package in ``code/``). Any change to any of them is a new version."""
    import hashlib

    body = json.dumps(sorted((str(k), str(v)) for k, v in (files or {}).items()), ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _mc_said(judged: dict[str, Any], limit: Any) -> dict[str, Any]:
    """What a check's entry keeps about the settings and the trials it was judged on (:func:`core.oracle_check.how_measured`):
    how its number was had (``mc_words``) and, for a check those trials could not decide, ``undecided`` with why (``undecided_words``)."""
    from . import mc_error as _mc
    from . import oracle_check as _oracle

    mc = _oracle.mc_of(judged)
    words = _oracle.how_measured(judged)
    out: dict[str, Any] = {"mc_words": words} if words else {}
    if judged.get("undecided"):
        out.update(undecided=True,
                   undecided_words=_mc.undecided_words(mc, limit if isinstance(limit, (int, float)) else None))
    return out


def offer(found: list[str], oracles: list[dict[str, Any]],
          judged: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], str]:
    """The measured failures the gate goes on with: ``(checks, "")`` when every problem in ``found`` is a check that was
    measured and is outside its tolerance (each check: its name, conditions, fingerprint and the measured value), else
    ``([], why not)``."""
    from . import oracle_check as _oracle

    if not oracles:
        return [], "the plan has no known-answer check, so there is no failed check to go on with"
    # A check with no number to judge by is set aside (the gate records it apart, ``no_numbers``): the measured
    # failures of the others are still what the gate goes on with. Only when no check has numbers was nothing judged.
    oracles = _oracle.judgeable(oracles)[0]
    if _oracle.unjudgeable(oracles):
        return [], "a check gives no number to compare with, so nothing was judged and there is no failure to record"
    duplicate = _oracle.duplicate_names(oracles)
    if duplicate:
        return [], f"{duplicate[0]}, so a failure cannot be told apart from the other check's"
    by_name = {str(j.get("name") or "").strip().lower(): j for j in judged or [] if isinstance(j, dict)}
    failing: list[dict[str, Any]] = []
    unmeasured: list[str] = []
    for oracle in oracles:
        name = str(oracle.get("name") or "").strip()
        j = by_name.get(name.lower()) or {}
        value = _oracle._num(j.get("value"))  # noqa: SLF001 -- the one finite-number test the checks use
        if value is None:
            unmeasured.append(name)
        elif j.get("passed_by_engine") is False or j.get("undecided"):
            expected, limit, mode = _oracle.limit_of(oracle)
            failing.append({
                "name": name, "fingerprint": fingerprint(oracle), "expected": expected, "limit": limit,
                "tolerance": oracle.get("tolerance"), "tolerance_mode": mode, "case": oracle.get("case"),
                "measure": oracle.get("measure"), "measured": value, "measured_by": j.get("measured_by") or "",
                **_mc_said(j, limit),
            })
    if unmeasured:
        return [], (f"nothing was measured for {', '.join(repr(n) for n in unmeasured)} (the run stopped before it "
                    "reported a number, or reported no number), so there is no failure to record: the script has to "
                    "be fixed first")
    names = [repr(c["name"]) for c in failing]
    other = [f for f in found or [] if not any(n in f for n in names)]
    if other:
        return [], f"the run has a problem besides the failed checks ({other[0][:200]}), which going on would not record"
    if not failing:
        return [], "no check failed with a measured number"
    return failing, ""


def went_on_entries(found: list[str], oracles: list[dict[str, Any]],
                    judged: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Every check the gate could not confirm, for going on by itself when :func:`offer` names nothing (a check that
    measured nothing, a check with no number, no check at all): the measured failures as :func:`offer` gives them, and
    each other one with ``measured`` ``None`` and ``unmeasured``: why, in the gate's words. Never empty when ``found``
    is not: a run with no check to name gets one entry with no name."""
    from . import oracle_check as _oracle

    by_name = {str(j.get("name") or "").strip().lower(): j for j in judged or [] if isinstance(j, dict)}
    out: list[dict[str, Any]] = []
    for oracle in oracles or []:
        name = str(oracle.get("name") or "").strip()
        j = by_name.get(name.lower()) or {}
        if j.get("passed_by_engine") is True:
            continue
        expected, limit, mode = _oracle.limit_of(oracle)
        value = _oracle._num(j.get("value"))  # noqa: SLF001
        said = next((f for f in found or [] if repr(name) in f or f"'{name}'" in f), "")
        if value is None and not said and j:
            said = "it reported no number"
        if value is None and not said:
            continue
        out.append({"name": name, "fingerprint": fingerprint(oracle), "expected": expected, "limit": limit,
                    "tolerance": oracle.get("tolerance"), "tolerance_mode": mode, "case": oracle.get("case"),
                    "measure": oracle.get("measure"), "measured": value, "measured_by": j.get("measured_by") or "",
                    **({"unmeasured": said[:300]} if value is None else _mc_said(j, limit))})
    if not out and found:
        out.append({"name": "", "measured": None, "unmeasured": str(found[0])[:300]})
    return out


def conditions_text(check: dict[str, Any]) -> str:
    """A failed check's conditions in one line: expected ± limit, case, measure, and what was measured."""
    from . import oracle_check as _oracle

    expected, measured, limit = check.get("expected"), check.get("measured"), check.get("limit")
    try:
        shown_measured, shown_expected = _oracle.fmt_pair(measured, expected, limit)
    except (OverflowError, ValueError, TypeError):
        shown_measured, shown_expected = str(measured), str(expected)
    case = check.get("case")
    case_text = ", ".join(f"{k}={v}" for k, v in case.items()) if isinstance(case, dict) and case else ""
    parts = [f"expected {shown_expected} within ±{_oracle.fmt_digits(limit)} ({check.get('tolerance_mode') or 'absolute'})"]
    if case_text:
        parts.append(f"case {case_text}")
    if check.get("measure"):
        parts.append(f"measure `{check['measure']}`")
    parts.append(f"measured {shown_measured}")
    return "; ".join(parts)


def computed_words(entry: dict[str, Any]) -> str:
    """What the number a second script computed from the study's own equations says of a failed check (``computed``,
    :func:`core.oracle_challenge.separate_computation`), as a clause, or ``""`` when there is none or it cannot tell the run
    from the expected value: which of the two it agrees with, so a wrong expected value is not read as a fault of the
    simulation. The check stays failed and unconfirmed either way."""
    from . import oracle_check as _oracle

    found = entry.get("computed")
    if not isinstance(found, dict) or found.get("value") is None or found.get("agrees_with") == "both":
        return ""
    said = ("a second script, which computes the number directly from the study's equations, gives "
            f"{_oracle.fmt_digits(found['value'])}")
    side = found.get("agrees_with")
    if side == "simulation" and found.get("by_form"):
        return f"{said}, as the run does"
    if side == "simulation":
        return f"{said}, as the run does, so the expected value the plan worked out is likely the wrong one"
    if side == "plan":
        return f"{said}, as the plan expects, so the simulation is likely wrong in this case"
    return f"{said}, which agrees with neither the run nor the expected value"


def gap(entry: dict[str, Any]) -> str:
    """The evidence's sentence for one failed check the quest went on with."""
    from . import oracle_check as _oracle

    name = str(entry.get("name") or "")
    if entry.get("measured") is None and "unmeasured" in entry:
        if not name:
            return f"FI went on by itself although no known-answer check could be judged ({entry.get('unmeasured')})"
        return (f"FI went on by itself although the known-answer check '{name}' could not be judged "
                f"({entry.get('unmeasured')}); it is marked {UNCONFIRMED}")
    how = conditions_text(entry) + (f"; {entry['mc_words']}" if entry.get("mc_words") else "")
    if entry.get("disagreement"):
        # The code questioned the plan's own working and the plan's model, and a judge, did not settle it
        # (core/oracle_challenge.py): neither the simulation nor the plan's value is confirmed.
        return (f"{entry['disagreement']} ({how}); the result is not validated against this check, and it is marked "
                f"{UNCONFIRMED}")
    if _oracle.missed_on_main_run(entry):
        # Met before the run and missed on the trials the study reports (core/oracle_check.py rejudge_on_delivered).
        return (f"the known-answer check '{name}' was {_oracle.main_run_words(entry)} ({how}): the study's own result does "
                f"not reproduce this known value, and it is marked {UNCONFIRMED}")
    if entry.get("undecided"):
        # The trials FI could run could not decide it (core/mc_error.py): it is neither confirmed nor refuted.
        who = "FI went on by itself" if entry.get("by") == AUTOMATIC else f"{entry.get('by')} chose to go on"
        why = f": {entry['undecided_words']}" if entry.get("undecided_words") else ""
        return (f"{who} although the known-answer check '{name}' was not decided ({how}){why}; the result is not "
                f"validated against it, and it is marked {UNCONFIRMED}")
    if entry.get("source_construction") and entry.get("by") == AUTOMATIC:
        # FI's check of its own computation of a commission's limit at the source's construction (core/known_values.py)
        return (f"FI went on by itself although the code did not reproduce FI's own computation of the source's "
                f"construction of the known value '{entry['source_construction']}' (the check '{name}': {how}), so the "
                f"study's model may not be the source's; it is marked {UNCONFIRMED}")
    computed = computed_words(entry)
    if entry.get("by") == AUTOMATIC:
        return (f"FI went on by itself although the known-answer check '{name}' failed ({how}); "
                + (f"{computed}; " if computed else "") + f"it is marked {UNCONFIRMED}")
    return (f"{entry.get('by')} chose to go on although the known-answer check '{name}' failed ({how})"
            + (f"; {computed}" if computed else ""))


def failing_disclosure(record: Any) -> str:
    """What the writer is told about the failed checks the quest went on with (``needs/ORACLE_CHECK.json``), or ``""``:
    the paper's closing sentence says there are such results and the quality report lists each, so the writer does not.
    A check its trials could not decide is said as not decided and not validated against, in neutral words."""
    if not isinstance(record, dict) or record.get("status") != WENT_ON:
        return ""
    entries = [e for e in record.get("went_on") or [] if isinstance(e, dict) and (e.get("name") or e.get("unmeasured"))]
    if not entries:
        return ""
    from . import oracle_check as _oracle

    disagree = [e for e in entries if e.get("disagreement")]
    missed = [e for e in entries if _oracle.missed_on_main_run(e)]
    failed = [e for e in entries if not e.get("undecided") and not e.get("disagreement") and e not in missed]
    undecided = [e for e in entries if e.get("undecided")]
    out: list[str] = []
    if disagree:
        out.append(f"For these known-answer checks the simulation and the plan's own working of the expected value "
                   f"disagree, and neither is confirmed: {'; '.join(gap(e) for e in disagree)}. It is not a failure of the "
                   "code shown, and nothing here may be described as checked against these known answers.")
    if failed:
        out.append(f"These known-answer checks FAILED and the run went on anyway: {'; '.join(gap(e) for e in failed)}. "
                   "The result is not validated against these known answers, and nothing here may be described as checked "
                   "against them.")
    if missed:
        out.append(f"A result of this study DOES NOT REPRODUCE ITS KNOWN VALUE: {'; '.join(gap(e) for e in missed)}. The "
                   "check was met on the few trials run before the study and is not met on the trials the paper reports. "
                   "Wherever the paper reports that number, or a finding that rests on it (abstract, results, discussion, "
                   "conclusions), say in the same place that it does not reproduce the known value and give that value; "
                   "do not present the difference as a finding of the study without saying so. Report the number as it is.")
    if undecided:
        out.append(f"These known-answer checks could not be decided at the precision their tolerance needs, and the run "
                   f"went on: {'; '.join(gap(e) for e in undecided)}. Each check was "
                   "not decided, so the result is not validated against it.")
    # FI lists each check itself, with its numbers, in its quality report: the writer does not word the status.
    out.append("FI lists each of these checks itself in its quality report, with its numbers. Do not write, in your own "
               "sentence anywhere (abstract, methods, results, conclusions), that the results or the code were validated, "
               "verified or confirmed against known answers, and do not describe these checks yourself"
               + (", except to say of a result that it does not reproduce its known value, as asked above." if missed else "."))
    return " ".join(out)
