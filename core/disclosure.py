"""FI's text about how a result was reached: how often the design was revised, how many runs were made, the run record and
the checks' strip helpers.

The records are kept as the quest runs: ``needs/DESIGN_HISTORY.json`` (each version of the design; a later one is
``post_hoc``, and ``after_results`` says whether the experiment had run, or the data had been analysed, by then) and
``.fi/attempts.jsonl`` (one ``run`` line per complete run of the experiment, all its seeds together, with its outcome).
:func:`paragraph`, :func:`run_record` and ``core/code_review.py:findings_block`` build plain-words text from those records.

**None of the three blocks is written into the paper any more.** They used to be (between ``<!-- fi:attempts -->``,
``<!-- fi:run-record:<checksum> -->`` and ``<!-- fi:code-findings:<checksum> -->`` markers), and in graded papers they carried
false facts (a run time that was the analysis' rather than the experiment's, a base seed the code never used, reviewer quotes
about text no longer in the paper) and states a reader cannot use. The text is printed in the quality report
(``core/quality_report.py``), and the paper states what it did not do in the writer's own words, which FI checks against its
records (``core/paper_facts.py``). :func:`mark_paper`, :func:`mark_run_record` and :func:`mark_findings` are kept to build an
old-style paper (tests) and are not called by the engine.

What stays: :func:`without_block` takes every such block, marker and lead-word paragraph out of a draft (the write node calls
it on what the writer returns), so an old paper from a resume or a refine is cleaned and the blocks do not come back;
:func:`strip_for_checks` leaves an old block out of the number checks (``core/numeric_oracle.py``,
``core/stat_claims.py``, ``core/number_provenance.py``) only while every word of it is the engine's grammar
(:data:`_CONTENT`) or, for the other two, while a checksum of its text in the opening marker still matches.

:func:`unconfirmed_gap` is what the evidence ladder (``core/evidence.py``) reads: a design revised after the experiment
had run, with no confirm run on data or seeds exploration never saw after the last revision (``core/phased.py``),
keeps the result below ``publication_ready``. It reads whether the confirm run happened (``.fi/phased.json``), not
whether ``engine.phased`` is set.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import math_safe_cut as _math_safe

BEGIN = "<!-- fi:attempts -->"
END = "<!-- /fi:attempts -->"

LEAD = "**How this result was reached.**"

SIMULATION, DATA, SURVEY = "simulation", "data", "survey"

#: When the design was revised, by the kind of study. None says "after the results were seen": a run that produced no
#: result also sends the quest back to the design.
_AFTER = {
    SIMULATION: "after the experiment had first been run",
    DATA: "after the data had first been analysed",
    SURVEY: "after the literature had first been analysed",
}

#: The reason a design was revised, in plain words. Only these phrases are ever written (the record's own text is not),
#: so the paragraph stays inside the grammar :func:`strip_for_checks` recognises.
REASON_ANOTHER_EXPERIMENT = "the analysis asked for another experiment"
REASON_MORE_LITERATURE = "the analysis asked for more literature"
REASON_REVIEW = "the review asked for changes"
REASON_OTHER = "a later step asked for a new design"
REASONS = (REASON_ANOTHER_EXPERIMENT, REASON_MORE_LITERATURE, REASON_REVIEW, REASON_OTHER)

_RUNS_NOTE = "(a run includes all its seeds)"
_EXPLORATORY = "Numbers from before the last design revision are exploratory."

#: Run outcomes (``core/attempt_records.OUTCOMES``) of a run that was not kept, and how the paragraph says it. The last
#: run is the one kept (its result is the one analysed, even when a check only warned about it); an earlier run that
#: finished was replaced by a later one.
_FAILED = {
    "process_error": "failed or gave no result",
    "protocol_mismatch": "did not follow the protocol",
    "oracle_failure": "failed a known-answer check",
}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def kind(*, no_simulation: bool = False, survey: bool = False) -> str:
    """The kind of study, as the paragraph words it."""
    return SURVEY if survey else DATA if no_simulation else SIMULATION


def design_history(quest_root: Path) -> list[dict[str, Any]]:
    """Every entry of ``needs/DESIGN_HISTORY.json`` (empty when there is none or it cannot be read)."""
    history = _read_json(Path(quest_root) / "needs" / "DESIGN_HISTORY.json")
    return [e for e in history if isinstance(e, dict)] if isinstance(history, list) else []


def revisions(quest_root: Path) -> list[dict[str, Any]]:
    """The design versions made after the experiment had run (``post_hoc``), oldest first. A version recorded with
    ``after_results: false`` (a rerun of the design before anything had run) is not one; an older record without the
    field counts."""
    return [e for e in design_history(quest_root) if e.get("post_hoc") and e.get("after_results", True) is not False]


def reason_phrase(reason: Any) -> str:
    """The plain phrase for a revision's recorded ``reason`` (one of :data:`REASONS`)."""
    text = str(reason or "")
    if "next_step=re_experiment" in text:
        return REASON_ANOTHER_EXPERIMENT
    if "next_step=broaden_lit" in text:
        return REASON_MORE_LITERATURE
    verdict = re.search(r"review verdict=(\w+)", text)
    if verdict and verdict.group(1).lower() in ("revise", "reject", "rejected"):
        return REASON_REVIEW
    return REASON_OTHER


def runs(quest_root: Path) -> dict[str, int]:
    """The complete runs of the experiment in ``.fi/attempts.jsonl``: ``total``, ``discarded`` (every run but the one kept:
    the last, or the one put back after it, core/kept_run.py) and why each was (``process_error``, ``protocol_mismatch``, ``oracle_failure``,
    ``replaced``: it finished, and a later run took its place)."""
    from . import attempt_records as _attempts

    records: list[dict[str, Any]] = []
    for r in _attempts.read(Path(quest_root) / ".fi", _attempts.ATTEMPTS):
        if r.get("kind") == "run":
            records.append(r)
        elif r.get("kind") == "run_put_back":  # that run is the kept one again: it counts last
            records.sort(key=lambda x: x.get("record_id") == r.get("run_record_id"))
    counts = {key: 0 for key in _FAILED}
    counts["replaced"] = 0
    for record in records[:-1]:
        outcome = str(record.get("outcome") or "")
        counts[outcome if outcome in _FAILED else "replaced"] += 1
    counts["total"] = len(records)
    counts["discarded"] = max(len(records) - 1, 0)
    return counts


def _times(n: int) -> str:
    return "1 time" if n == 1 else f"{n} times"


def _design_sentence(changed: list[dict[str, Any]], study: str) -> str:
    after = _AFTER[study]
    if not changed:
        return f"The design was not revised {after}."
    reasons = list(dict.fromkeys(reason_phrase(e.get("reason")) for e in changed))
    return f"The design was revised {_times(len(changed))} {after} (reasons: {'; '.join(reasons)})."


def _runs_sentence(counts: dict[str, int]) -> str:
    total = counts["total"]
    head = f"The complete experiment was run {'once' if total == 1 else f'{total} times'} {_RUNS_NOTE}"
    discarded = counts["discarded"]
    if not discarded:
        return head + "."
    items = [f"{counts[key]} {words}" for key, words in _FAILED.items() if counts[key]]
    if counts["replaced"]:
        items.append(f"{counts['replaced']} {'was' if counts['replaced'] == 1 else 'were'} replaced by a later run")
    which = "1 of these runs was" if discarded == 1 else f"{discarded} of these runs were"
    return f"{head}; {which} discarded ({', '.join(items)})."


#: How a study confirmed more than once (a version changed after its confirmation is a new one) says it.
_CONFIRMS_HEAD = "confirmed once on data or seeds that exploration never saw (a version changed after its " \
                 "confirmation is confirmed on its own)"
_ALL_HELD = "every confirmation held"
_LAST_UNCONFIRMED = "The current version was changed after the last confirmation and is not confirmed itself."


def _versions(n: int) -> str:
    return "1 version of the study was" if n == 1 else f"{n} versions of the study were"


def confirmations(quest_root: Path) -> dict[str, int]:
    """The versions of the study that reached a confirm run (``.fi/confirmations.jsonl``): ``versions``, ``failed``
    (whose confirmation did not hold, or was run again after its result was seen) and ``current_unconfirmed`` (1 when the current version came
    after the last confirmed one and has no confirmation of its own)."""
    from . import confirmations as _confirmations
    from . import phased as _phased

    done = _confirmations.candidates(quest_root)
    if not done:  # nothing was ever confirmed (and a quest without the two stages never reads their record)
        return {"versions": 0, "failed": 0, "current_unconfirmed": 0}
    current = _phased.candidate(_phased.load(Path(quest_root)))
    last = max((c["candidate"] for c in done), default=0)
    return {"versions": len(done), "failed": sum(1 for c in done if c["verdict"] != _confirmations.CONFIRMED),
            "current_unconfirmed": int(bool(done) and current > last)}


def _confirms_sentence(counts: dict[str, int]) -> str:
    """Said only when there is more than one confirmed version, a confirmation that did not hold, or a version changed
    after its confirmation: a study confirmed once, as planned, has the stage note under its title for that."""
    n, failed, after = counts["versions"], counts["failed"], counts["current_unconfirmed"]
    if not n or (n == 1 and not failed and not after):
        return ""
    held = _ALL_HELD if not failed else (
        f"{'1 confirmation did not hold or was' if failed == 1 else f'{failed} confirmations did not hold or were'} "
        "run again, and only the last version's own confirmation counts for the result")
    return f"{_versions(n)} {_CONFIRMS_HEAD}; {held}." + (f" {_LAST_UNCONFIRMED}" if after else "")


def paragraph(quest_root: Path, *, no_simulation: bool = False, survey: bool = False) -> str:
    """The paragraph the engine writes into the paper's methods, or ``""`` when there is nothing to say (no run of the
    experiment and no revision of the design). With no revision it still says so, in one short sentence: otherwise a
    reader cannot tell a design that was not revised from one whose revisions were not disclosed. A survey has no
    numbers of its own, so its paragraph does not call any exploratory. A study confirmed more than once (each changed
    version on its own, ``core/confirmations.py``) says how many versions were confirmed and how many did not hold."""
    study = kind(no_simulation=no_simulation, survey=survey)
    changed = revisions(quest_root)
    counts = runs(quest_root)
    if not changed and not counts["total"]:
        return ""
    parts = [LEAD, _design_sentence(changed, study)]
    if counts["total"]:
        parts.append(_runs_sentence(counts))
    if study != SURVEY and (confirms := _confirms_sentence(confirmations(quest_root))):
        parts.append(confirms)
    if changed and study != SURVEY:
        parts.append(_EXPLORATORY)
    return " ".join(parts)


# ---- the run record ------------------------------------------------------------------------------------------------

_RECORD_LEAD = "**What FI recorded about this run.**"
_SHOWN = 3  # sentences of one record listed in the paper; the rest are counted
_LIMIT_PHRASE = re.compile(
    r"\b(?:under|within|at most|less than|no more than|below)\s+(?:about\s+|roughly\s+|approximately\s+)?"
    r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?|s|h)\b", re.I)
#: A word that says the limit is about how long the run takes (not about, say, a time inside the study).
_RUN_WORD = re.compile(r"\b(?:run[ \t-]?times?|runtimes?|runs?|running|comput\w*|execut\w*|wall[ \t-]?clock)\b", re.I)
_UNIT_SECONDS = (("h", 3600.0), ("m", 60.0), ("s", 1.0))


def _whole(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _plain_seconds(seconds: float) -> str:
    """A duration the way the paper says it: ``73.6 s``, ``60 s``, ``1,200 s``."""
    return f"{seconds:,.0f} s" if float(seconds).is_integer() else f"{seconds:,.1f} s"


def _limits_in(text: str) -> set[float]:
    """The distinct run-time limits (in seconds) that ``text`` states: a phrase such as "under 60 seconds" with a word
    about the run itself ("runtime", "runs", "computing") within a few words of it."""
    found: set[float] = set()
    for m in _LIMIT_PHRASE.finditer(text):
        around = text[max(0, m.start() - 60):m.end() + 60]
        if not _RUN_WORD.search(around):
            continue
        scale = next(s for u, s in _UNIT_SECONDS if m.group(2).lower().startswith(u))
        found.add(round(float(m.group(1)) * scale, 6))
    return found


def _topic_limit(constraints: list[str], topic: str) -> float | None:
    """The one run-time limit the topic states (in seconds), or ``None`` when it states none or several different ones.
    The topic's constraints are read first; its text only when they state none."""
    for sources in (constraints, [topic]):  # each constraint by itself: one's duration is not read with another's "run"
        limits = {s for text in sources for s in _limits_in(text)}
        if limits:
            return next(iter(limits)) if len(limits) == 1 else None
    return None


def _items(value: Any) -> list[str]:
    """FI's sentences from a record's list (plain sentences, or objects that hold one under ``sentence``)."""
    out: list[str] = []
    for item in value if isinstance(value, list) else []:
        text = item.get("sentence") if isinstance(item, dict) else item
        if isinstance(text, str) and text.strip() and text.strip() not in out:
            out.append(text.strip())
    return out


def _listed(lead: str, sentences: list[str]) -> str:
    """``lead`` and the first few of ``sentences`` (each a sentence of its own), then how many more there are."""
    shown = [s[:1].upper() + s[1:] + ("" if s.endswith((".", "!", "?")) else ".") for s in sentences[:_SHOWN]]
    more = len(sentences) - _SHOWN
    return " ".join([lead, *shown, *([f"And {more} more."] if more > 0 else [])])


def _ledger_read(quest_root: Path) -> tuple[dict[str, int], dict[tuple[str, int], tuple[str, int | None, bool]]] | None:
    """FI's trial ledger read once: the trials planned per setting, and each trial's ``(status, seed, cut off)`` (cut off:
    the study's time cut it off, :data:`core.trial_runner.OUT_OF_TIME`; a later line for the same trial replaces an
    earlier one). ``None`` when there is no readable ledger."""
    try:
        handle = (Path(quest_root) / "raw" / "ledger.jsonl").open(encoding="utf-8")
    except OSError:
        return None
    from .trial_runner import OUT_OF_TIME

    planned: dict[str, int] = {}
    trials: dict[tuple[str, int], tuple[str, int | None, bool]] = {}
    for row in _stream_rows(handle):
        if not isinstance(row, dict) or not isinstance(row.get("cell"), str):
            continue
        if row.get("event") == "planned" and (n := _whole(row.get("trials"))) is not None:
            planned[row["cell"]] = n
        elif row.get("event") == "trial" and (t := _whole(row.get("trial"))) is not None:
            trials[(row["cell"], t)] = (str(row.get("status")), _whole(row.get("seed")),
                                        str(row.get("reason") or "").startswith(OUT_OF_TIME))
    return planned, trials


def _ledger_rows(quest_root: Path) -> tuple[dict[str, int], dict[tuple[str, int], tuple[str, int | None]]] | None:
    """What FI's trial ledger holds: the trials planned per setting, and each trial's ``(status, seed)`` (a later line
    for the same trial replaces an earlier one). ``None`` when there is no readable ledger or it holds no trial."""
    read = _ledger_read(quest_root)
    if read is None or not read[1]:
        return None
    return read[0], {k: (status, seed) for k, (status, seed, _late) in read[1].items()}


def ledger_counts(quest_root: Path) -> dict[str, Any] | None:
    """FI's trial ledger counted once, for every sentence that counts the run's trials (the paper's facts,
    :mod:`core.paper_facts`, and the run record, :func:`run_record`), so they cannot differ: ``runs_each`` (as
    :func:`runs_each_setting` gives it), ``settings`` (every setting planned or with a trial), ``finished``, ``failed``
    (not counting the trials the time cut off) and ``cut_off`` (the trials the study's time cut off). ``None`` when there
    is no readable ledger or it holds no trial."""
    read = _ledger_read(quest_root)
    if read is None or not read[1]:
        return None
    planned, trials = read
    late = sum(1 for _s, _seed, was_late in trials.values() if was_late)
    if late:
        # the time cut off trials: the runs that ran, as the paragraph of a study cut at the limit counts them
        # (:func:`_setting_counts`: the trials recorded that the time did not cut off), a setting with none left out
        ran: dict[str, int] = {}
        for (cell, _t), (_s, _seed, was_late) in trials.items():
            ran[cell] = ran.get(cell, 0) + (0 if was_late else 1)
        each = {cell: n for cell, n in ran.items() if n > 0}
    elif planned:
        each = dict(planned)
    else:
        each = {}
        for cell, _t in trials:
            each[cell] = each.get(cell, 0) + 1
    statuses = [status for status, _seed, _late in trials.values()]
    return {"runs_each": each, "settings": len({cell for cell, _t in trials} | set(planned)),
            "finished": sum(1 for status in statuses if status == "ok"),
            "failed": max(0, sum(1 for status in statuses if status == "failed") - late), "cut_off": late}


def runs_each_setting(quest_root: Path) -> dict[str, int]:
    """The runs FI's trial ledger holds for each setting (``{cell key: runs}``): the trials planned for it, or, in a ledger
    with no planned count, the trials it records. When the study's time cut off trials
    (:data:`core.trial_runner.OUT_OF_TIME`), the runs that ran instead, as :func:`_setting_counts` counts them (the trials
    the ledger records that the time did not cut off), and a setting with none is left out (the paragraph of a study cut at
    the time limit counts it as one that ran none). ``{}`` when there is no readable ledger. One reader for the paper's run
    paragraph, its "fewer runs" item and the set-up figure (:func:`ledger_counts`)."""
    counts = ledger_counts(quest_root)
    return dict(counts["runs_each"]) if counts else {}


def trials_cut_off(quest_root: Path) -> int:
    """How many trials FI's trial ledger records as cut off by the study's time (not failures of the code)."""
    counts = ledger_counts(quest_root)
    return int(counts["cut_off"]) if counts else 0


def ledger_entries(quest_root: Path) -> frozenset[str]:
    """The simulation functions FI called for the settings, as its trial ledger's planned rows record them (``run_trial``:
    one run per trial with its own seed; ``run_cell``: once per setting, for a simulation with no randomness). Empty when
    there is no readable ledger or its rows do not say (a ledger written before they did)."""
    try:
        handle = (Path(quest_root) / "raw" / "ledger.jsonl").open(encoding="utf-8")
    except OSError:
        return frozenset()
    return frozenset(str(row["entry"]) for row in _stream_rows(handle)
                     if isinstance(row, dict) and row.get("event") == "planned" and isinstance(row.get("entry"), str))


def recorded_seeds(quest_root: Path) -> tuple[int | None, frozenset[int]]:
    """What the run's own records say its seeds were: the base seed in the study record (``code/study.json``) and
    every trial seed in FI's ledger (``raw/ledger.jsonl``); ``None`` and an empty set where a record is missing."""
    study = _read_json(Path(quest_root) / "code" / "study.json")
    base = _whole(study.get("base_seed")) if isinstance(study, dict) else None
    rows = _ledger_rows(quest_root)
    trial = frozenset(seed for _status, seed in rows[1].values() if seed is not None) if rows else frozenset()
    return base, trial


def _seeds_paired(trials: dict[tuple[str, int], tuple[str, int | None]]) -> bool | None:
    """Whether the ledger shows every setting using the same seed for the same trial number (``True``), or no two
    settings sharing one (``False``); ``None`` when it shows neither (one setting only, or a mixture)."""
    by_trial: dict[int, list[int]] = {}
    for (_cell, t), (_status, seed) in trials.items():
        if seed is not None:
            by_trial.setdefault(t, []).append(seed)
    shared = [seeds for seeds in by_trial.values() if len(seeds) > 1]
    if not shared:
        return None
    if all(len(set(seeds)) == 1 for seeds in shared):
        return True
    if all(len(set(seeds)) == len(seeds) for seeds in shared):
        return False
    return None


def _inside_sentence(study: Any) -> str:
    """What each run compared on its own random numbers (``in_each_run`` of ``code/study.json``), or ``""``."""
    inside = study.get("in_each_run") if isinstance(study, dict) else None
    if not isinstance(inside, dict) or not inside:
        return ""
    said = " and of ".join(f"`{name}` ({', '.join(str(v) for v in values)})" for name, values in inside.items()
                           if isinstance(values, list))
    return (f" Within each run, every value of {said} was used on the same simulated data, so differences between those "
            "values do not come from different random draws.") if said else ""


def _seed_sentence(quest_root: Path, rows: Any) -> str:
    from . import run_facts as _run_facts

    verdict = _run_facts.seed_verdict(quest_root)
    if verdict.get("verdict") == _run_facts.PARTLY:
        return (f"The seed FI gives each trial seeds a generator, but not the only one: {verdict['why']}. The trials depend "
                "on both.")
    if verdict["fi_seed_reaches"] is False:
        used: dict[int, list[str]] = {}
        for lit in verdict.get("driving_seeds") or []:
            used.setdefault(lit["value"], []).append(lit["where"])
        written = "; ".join(f"{v} ({', '.join(w[:3])})" for v, w in list(used.items())[:4])
        return (f"The seed FI gives each trial does not reach the simulation: {verdict['why']}. The trials' generators are "
                f"seeded from numbers written in the code: {written or 'FI found none'}.")
    if verdict.get("verdict") == _run_facts.UNKNOWN:
        return f"FI could not tell from the code whether the seed it gives each trial reaches the simulation ({verdict['why']})."
    study = _read_json(Path(quest_root) / "code" / "study.json")
    base = _whole(study.get("base_seed")) if isinstance(study, dict) else None
    if base is None:
        return ""
    return _settings_seed_sentence(study, base, rows) + _inside_sentence(study)


def _settings_seed_sentence(study: dict[str, Any], base: int, rows: Any) -> str:
    stated = study.get("paired") if isinstance(study.get("paired"), bool) else None
    shown = _seeds_paired(rows[1]) if rows else None
    if shown is not None and shown != stated:
        # The ledger is what happened; the study's own setting does not override it.
        if shown:
            return (f"Each trial's random seed is derived from base seed {base}; the run's ledger shows that every "
                    "setting used the same seeds for the same trial number (common random numbers), so the settings' "
                    "results are paired, not independent.")
        return (f"Each trial's random seed is derived from base seed {base}; the run's ledger shows that different "
                "settings used different seeds for the same trial number.")
    if stated is True:
        return (f"Each trial's random seed is derived from base seed {base} and the trial number; every setting uses "
                "the same seeds for the same trial number (common random numbers), so the settings' results are "
                "paired, not independent.")
    if stated is False:
        return (f"Each trial's random seed is derived from base seed {base}, the setting and the trial number, so "
                "different settings use different seeds.")
    return f"Each trial's random seed is derived from base seed {base}."


def topic_limit(quest_root: Path, topic: str) -> float | None:
    """The one run-time limit (in seconds) the topic states, from the topic's constraints (``.fi/topic_requirements.json``)
    or its text; ``None`` when it states none or several different ones."""
    required = _read_json(Path(quest_root) / ".fi" / "topic_requirements.json")
    constraints = [c if isinstance(c, str) else c.get("stated", "") if isinstance(c, dict) else ""
                   for c in (required.get("constraints") if isinstance(required, dict) else None) or []]
    return _topic_limit([c for c in constraints if isinstance(c, str)], topic or "")


def _time_sentence(quest_root: Path, topic: str, duration_s: float | None) -> str:
    from . import run_facts as _run_facts

    said = _time_sentence_alone(quest_root, topic, duration_s)
    if _run_facts.settings_shared(quest_root):
        check = _run_facts.shared_check(quest_root)
        sample = (f" and that a sample of {check['alone']} settings matched running alone" if check and check["alone"] else "")
        said = (said + " " if said else "") + ("Settings shared a process to save start-up time; FI checked that every setting "
                                               f"gave the same numbers in either order{sample}.")
    return said


def _time_sentence_alone(quest_root: Path, topic: str, duration_s: float | None) -> str:
    from . import run_facts as _run_facts

    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)) or not 0 <= duration_s < float("inf"):
        # No wall time (FI did not time the whole run): the trials' own times can still show the limit missed or kept.
        limit, reader = topic_limit(quest_root, topic), _run_facts.reader_run(quest_root)
        if limit is None or reader is None:
            return ""
        return (f"FI did not time the whole run; one after another the settings take "
                f"{_run_facts.reader_words(reader, _plain_seconds)}, which is {_run_facts.reader_verdict(reader, limit)} "
                f"the topic's limit of {_plain_seconds(limit)}.")
    limit = topic_limit(quest_root, topic)
    ran = f"The experiment ran for {_plain_seconds(float(duration_s))}"
    if limit is None:
        return f"{ran}; FI did not check it against a limit in the topic."

    # A reader's run of code/run.py runs the settings one after another (run_facts.reader_run, the one place that time is
    # worked out): when FI ran them at the same time, the limit is judged against that, and both times are said.
    reader = _run_facts.reader_run(quest_root)
    if reader is not None:
        verdict = _run_facts.reader_verdict(reader, limit)
        said = verdict
        clause = _run_facts.reader_clause(reader)
        return (f"{ran}{' ' if clause.startswith('with') else '; '}{clause}; one after another the settings take "
                f"{_run_facts.reader_words(reader, _plain_seconds)}, which is {said} the topic's limit of "
                f"{_plain_seconds(limit)}.")
    return f"{ran}; the topic sets a limit of {_plain_seconds(limit)}, and the run was {'within' if duration_s <= limit else 'over'} it."


def _count_sentence(counts: dict[str, Any] | None) -> str:
    """The run record's count of the trials (:func:`ledger_counts`, the count the paper's facts read too): the trials per
    setting that ran, and a trial the study's time cut off said apart from a failed one."""
    if not counts:
        return ""
    per = sorted(set(counts["runs_each"].values()))
    each = "0" if not per else f"{per[0]:,}" if len(per) == 1 else f"{per[0]:,} to {per[-1]:,}"
    n, finished, failed, late = counts["settings"], counts["finished"], counts["failed"], counts["cut_off"]
    settings = f"{n:,} setting{'' if n == 1 else 's'}"
    head = (f"The run had {settings} with {each} trial{'' if per == [1] else 's'} per setting; "
            f"{finished:,} trial{'' if finished == 1 else 's'} finished")
    if not late:
        return f"{head} and {failed:,} failed."
    return f"{head}, {failed:,} failed and {late:,} {'was' if late == 1 else 'were'} cut off by the time limit."


_UNTESTED_ID = re.compile(r"\bequation\s+(\S+?)\s+is not tested( at all)?\b", re.I)


def _code_faults_sentence(quest_root: Path) -> str:
    """The quantities FI left out because a test it ran on the code that produced the results failed (said to change the
    reported numbers only when the study run again with a repair reported other numbers), and the plan's quantities the code does not compute (the evidence gate's record of each, in
    ``.fi/code_review.json``)."""
    record = _read_json(quest_root / ".fi" / "code_review.json")
    issues = record.get("issues") if isinstance(record, dict) and isinstance(record.get("issues"), dict) else {}
    changed: list[str] = []
    unknown: list[str] = []
    missing: list[str] = []
    about_plan: list[str] = []
    same_numbers: list[str] = []
    from . import code_findings as _code_findings

    for issue in issues.values():
        gate = issue.get("at_gate") if isinstance(issue, dict) else None
        if isinstance(issue, dict) and issue.get("rerun_unchanged") and _code_findings.flagged_now(issue):
            same_numbers.append(str(issue.get("text") or issue.get("quantity") or "").strip()[:120])
        if isinstance(issue, dict) and issue.get("about_plan_text") and _code_findings.flagged_now(issue):
            about_plan.append(str(issue.get("text") or issue.get("quantity") or "").strip()[:120])
        if not isinstance(gate, dict) or not _code_findings.flagged_now(issue):
            continue
        if gate.get("outcome") == "left_out" and str(gate.get("quantity") or "").strip():
            name = str(gate["quantity"]).strip()
            bucket = changed if gate.get("rerun") == "changed" else unknown
            if name not in bucket:
                bucket.append(name)
        elif gate.get("outcome") == "not_computed":
            for n in gate.get("names") if isinstance(gate.get("names"), list) else []:
                if str(n).strip() and str(n).strip() not in missing:
                    missing.append(str(n).strip())
    said = []
    if changed:
        said.append("Tests FI ran on the code that produced these results failed for " + _names(changed)
                    + ", and a repair that passes them changes the reported numbers, so "
                    + ("this quantity is" if len(changed) == 1 else "these quantities are")
                    + " left out of the results reported here.")
    if unknown:
        said.append("Tests FI ran on the code that produced these results failed for " + _names(unknown)
                    + "; FI did not establish whether the value is wrong or missing, so "
                    + ("this quantity is" if len(unknown) == 1 else "these quantities are")
                    + " left out of the results reported here.")
    if missing:
        said.append("The code does not compute " + _names(missing) + ", which the plan asks for.")
    same_numbers = [a for a in dict.fromkeys(same_numbers) if a]
    if same_numbers:
        said.append("A test of the study's code showed a difference from what the plan describes (" + "; ".join(same_numbers[:3])
                    + "). FI ran the study again on a repaired copy of the code with the same random numbers: no reported number "
                    "changed beyond its Monte Carlo uncertainty, so the difference changes no reported number.")
    about_plan = [a for a in dict.fromkeys(about_plan) if a]
    if about_plan:
        said.append("A test of the study's code failed on text FI wrote from the plan, not on a number the code computed; no "
                    "reported number is changed by it (" + "; ".join(about_plan[:3]) + ").")
    return " ".join(said)


def _names(names: list[str]) -> str:
    shown = [f"`{n}`" for n in names[:_SHOWN]]
    more = len(names) - _SHOWN
    if more > 0:
        return ", ".join(shown) + f" and {more} more"
    return shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]


#: The probabilities whose pooled 95% interval was wider than the plan's precision target, as the writing step found them
#: in the run it writes up (``Engine._precision_shortfalls``): ``[{"name", "half_width", "target", "trials"}]``.
PRECISION_RECORD = Path(".fi") / "precision_missed.json"


def write_precision_record(quest_root: Path, missed: list[dict[str, Any]]) -> None:
    """Keep ``missed`` for FI's record: the item FI fills into the paper's Limitations (:mod:`core.paper_facts`), the
    quality report and the claim check read it; no record when none was missed."""
    path = Path(quest_root) / PRECISION_RECORD
    if missed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(missed, indent=1) + "\n", encoding="utf-8")
    else:
        path.unlink(missing_ok=True)


#: A reviewer's objections to the design that no check of FI's confirms, kept by the review step when the paper is
#: written again after it (``Engine._note_design_objections``), cleared when a new design is made:
#: ``[{"names": [...], "hits": [...], "said": str}]`` (``names`` are the keys a repeated objection is found by).
OBJECTIONS_RECORD = Path(".fi") / "review_objections.json"


def _objection_rows(quest_root: Path) -> list[dict[str, Any]]:
    rows = _read_json(Path(quest_root) / OBJECTIONS_RECORD)
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def stated_objections(quest_root: Path) -> set[str]:
    """The objections the record holds, by name."""
    return {str(n) for r in _objection_rows(quest_root) for n in r.get("names") or [] if str(n).strip()}


def reason_key(said: Any) -> str:
    """A reviewer's own reason in a form two wordings of the same sentence share: lower case, one space between words,
    no closing full stop."""
    return " ".join(str(said or "").lower().split()).rstrip(".!? ")


def stated_reasons(quest_root: Path) -> set[str]:
    """The reviewer's own reasons (free text, as :func:`reason_key` reads them) the record already holds."""
    return {k for k in (reason_key(r.get("said")) for r in _objection_rows(quest_root)) if k}


def add_objections(quest_root: Path, hits: list[tuple[str, str]], said: str) -> None:
    """Add one review's objections (``hits``: each ``(key, the hit as the reviewer wrote it)``, and the reviewer's own
    reason ``said``) to the record."""
    rows = _objection_rows(quest_root) + [{"names": [str(k) for k, _t in hits], "hits": [str(t) for _k, t in hits],
                                           "said": str(said or "").strip()}]
    path = Path(quest_root) / OBJECTIONS_RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


def mark_unresolved(quest_root: Path, said: Any) -> None:
    """The reviewer gave this reason again after the paper was written again for it: the rewrite did not answer it. The
    record's rows with that reason are marked ``unresolved`` (the quality report and the paper's Limitations say so)."""
    key = reason_key(said)
    rows = _objection_rows(quest_root)
    changed = False
    for r in rows:
        if key and reason_key(r.get("said")) == key and not r.get("unresolved"):
            r["unresolved"], changed = True, True
    if changed:
        path = Path(quest_root) / OBJECTIONS_RECORD
        path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


def unresolved_reasons(rows: Any) -> list[str]:
    """The reviewer's reasons (one line each, in its words) that the paper written again for them did not answer."""
    out: list[str] = []
    for r in rows if isinstance(rows, list) else []:
        if isinstance(r, dict) and r.get("unresolved"):
            reason = " ".join(str(r.get("said") or "").split()).rstrip(".")
            if reason and reason not in out:
                out.append(reason)
    return out


def unresolved_sentence(rows: Any) -> str:
    """The sentence for the quality report and the Limitations: the reviewer's verdict stays revise on these reasons."""
    said = unresolved_reasons(rows)
    if not said:
        return ""
    more = f" and {len(said) - _SHOWN} more" if len(said) > _SHOWN else ""
    return ("The reviewer still asked for a revision after the paper was written again for its reason, and no check of FI's "
            f"confirms or rules out that reason, so it is not resolved: {'; '.join(chr(34) + w + chr(34) for w in said[:_SHOWN])}"
            f"{more}.")


LAST_REVIEW_RECORD = Path(".fi") / "last_review.json"


def _line(text: Any) -> str:
    return " ".join(str(text or "").split())


def _review_said(review: Any) -> dict[str, Any]:
    """What a review said, in the form the record keeps it: the verdict, the weaknesses and the reason it blocked on."""
    review = review if isinstance(review, dict) else {}
    weaknesses = review.get("weaknesses")
    return {"verdict": _line(review.get("verdict")).lower(),
            "weaknesses": [_line(w) for w in (weaknesses if isinstance(weaknesses, list) else []) if _line(w)],
            "blocking": _line(review.get("blocking"))}


def write_last_review(quest_root: Path, review: Any) -> None:
    """Keep what the review just said (``.fi/last_review.json``): its verdict, its weaknesses and the reason it blocked on,
    each round, so the last one is on record when no round is left to answer it. ``final`` stays false until
    :func:`mark_last_review_final`. Best-effort: a record that cannot be written is not a reason to stop."""
    if not isinstance(review, dict):
        return
    record = {**_review_said(review), "final": False}
    path = Path(quest_root) / LAST_REVIEW_RECORD
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass


def _last_review(quest_root: Path) -> dict[str, Any]:
    record = _read_json(Path(quest_root) / LAST_REVIEW_RECORD)
    return record if isinstance(record, dict) else {}


def last_review_points(quest_root: Path, *, final_only: bool = True) -> list[str]:
    """The points of the last review that nothing answered: its reason for revising and its weaknesses, one line each, when
    that review saw the paper as delivered (``final``) and did not accept it. A point FI's record of the reviewer's
    objections already holds (:data:`OBJECTIONS_RECORD`, the same text) is left out: it is stated from there."""
    record = _last_review(quest_root)
    if (final_only and not record.get("final")) or record.get("verdict", "accept") == "accept":
        return []
    held: set[str] = set()
    for row in _objection_rows(quest_root):
        held.add(_line(row.get("said")))
        held.update(_line(h) for h in row.get("hits") or [])
    weaknesses = record.get("weaknesses")
    points = [_line(record.get("blocking")), *[_line(w) for w in (weaknesses if isinstance(weaknesses, list) else [])]]
    return [p for i, p in enumerate(points) if p and p not in held and p not in points[:i]]


def mark_last_review_final(quest_root: Path, review: Any) -> bool:
    """The paper goes out as the last review saw it, with no round left: its points that nothing answered are now
    disclosed (:func:`last_review_points`). ``review`` is the review the quest holds now: the record is used only when it
    says the same (a record of another round or another run of the quest is not this paper's). Returns whether there are
    any points."""
    record = _last_review(quest_root)
    said = _review_said(review)
    if record and any(record.get(k) != said[k] for k in ("verdict", "weaknesses", "blocking")):
        if record.get("final"):  # another round's record that was final: it must not come back for a later paper
            record["final"] = False
            try:
                (Path(quest_root) / LAST_REVIEW_RECORD).write_text(
                    json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            except OSError:
                pass
        return False
    if not record or record.get("verdict", "accept") == "accept":
        return False
    if not record.get("final"):
        record["final"] = True
        try:
            (Path(quest_root) / LAST_REVIEW_RECORD).write_text(
                json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        except OSError:
            return False
    return bool(last_review_points(quest_root))


def _quoted_point(point: str, cap: int | None) -> str:
    """One point of a review as it is quoted: no double quotes, no comment or placeholder marks (they would break FI's
    own markers), cut after a whole word at ``cap`` characters when given."""
    one = _line(_math_safe.no_placeholder(point.replace(chr(34), "'").replace("<!--", "").replace("-->", "")))
    if cap is not None and len(one) > cap:
        one = one[:cap].rsplit(" ", 1)[0].rstrip(" ,;:.") + "\u2026"
    return chr(34) + one + chr(34)


def note_wording_repair(quest_root: Path, *, named: int, repaired: int) -> None:
    """Keep in ``.fi/last_review.json`` how many sentences the last review named as unreadable and how many FI wrote again
    (``Engine._repair_named_wording``), so the quality report says so beside the review's own words. Best-effort."""
    record = _last_review(quest_root)
    if not record:
        return
    record["wording_named"], record["wording_repaired"] = int(named), int(repaired)
    try:
        (Path(quest_root) / LAST_REVIEW_RECORD).write_text(
            json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass


def wording_repair_sentence(quest_root: Path) -> str:
    """What FI did about the sentences the final review named as unreadable, or ``""`` when it wrote none again."""
    record = _last_review(quest_root)
    repaired, named = record.get("wording_repaired"), record.get("wording_named")
    if not record.get("final") or not isinstance(repaired, int) or not isinstance(named, int) or repaired < 1:
        return ""
    return (f"FI wrote {repaired} of the {named} sentence{'s' if named != 1 else ''} that review named as unreadable again, "
            "with the same numbers and citations, so a point about a sentence's wording may no longer stand.")


def review_reading_sentence(quest_root: Path) -> str:
    """What came of reading the finished paper against the final review's points (``Engine._read_findings_in_paper``), or ``""``
    when it was not read so. A statement found unsupported was corrected, or is among the statements listed as unsupported."""
    record = _read_json(Path(quest_root) / ".fi" / "findings_in_paper.json")
    answer = record.get("answer") if isinstance(record, dict) else None
    if not isinstance(answer, dict) or "review" not in answer:
        return ""
    found = len(record.get("reviewed") or [])
    return "FI then had the paper read against these points and the study's record: " + (
        f"{found} statement{'s' if found != 1 else ''} did not hold as written; each was corrected, or is listed as not supported."
        if found else "no statement had to change.")


def last_review_sentence(points: list[str], note: str = "") -> str:
    """The sentence for the quality report: every point, whole, quoted (they are the reviewer's, FI does not say they are
    right), then ``note`` (what FI did about some of them) when there is one."""
    if not points:
        return ""
    said = ("The final review raised these points, and no later draft was written: "
            + "; ".join(_quoted_point(p, None) for p in points) + ".")
    return f"{said} {note}" if note else said


def clear_objections(quest_root: Path) -> None:
    (Path(quest_root) / OBJECTIONS_RECORD).unlink(missing_ok=True)


def _objections_sentence(rows: Any) -> str:
    """The reviewer's objections, each in the reviewer's own words: its reason when it gave one, else each objection as
    it wrote it (an identifier read as words). The same words twice are said once."""
    said: list[str] = []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict):
            continue
        reason = " ".join(str(r.get("said") or "").split()).rstrip(".")
        hits = [re.sub(r"^\s*\[[^\]]*\]\s*", "", str(h)) for h in r.get("hits") or r.get("names") or []]
        words = [reason] if reason else [" ".join(h.replace("_", " ").split()).rstrip(".") for h in hits if h.strip()]
        said += [f"\"{w}\"" for w in words if f"\"{w}\"" not in said]
    if not said:
        return ""
    more = f" and {len(said) - _SHOWN} more" if len(said) > _SHOWN else ""
    return ("A reviewer objected to the design in ways FI's records neither confirm nor rule out, and the study was not "
            f"changed for them: {'; '.join(said[:_SHOWN])}{more}.")


def _contract_sentence(record: Any) -> str:
    """What FI could not place when it read the plan into the study contract (``.fi/contract.json``, its ``shown`` list:
    the gaps every older plan has are kept in the file and not shown), in one line."""
    shown = record.get("shown") if isinstance(record, dict) else None
    gaps = [g.strip().rstrip(".") for g in shown if isinstance(g, str) and g.strip()] if isinstance(shown, list) else []
    if not gaps:
        return ""
    more = f"; and {len(gaps) - _SHOWN} more" if len(gaps) > _SHOWN else ""
    return "In reading the plan, FI noted: " + "; ".join(gaps[:_SHOWN]) + more + "."


def _edge_sentence(record: Any) -> str:
    """The results of the last run that sit on their physical bound in every setting, on a bound in several settings, or on
    a constant the script caps them at (``.fi/edge_everywhere.json``, ``core/engine_run.py::_said_on_bounds``), one
    sentence each."""
    rows = record.get("results") if isinstance(record, dict) else None
    said: list[tuple[str, str]] = []  # (full sentence, short clause); the short clause still names the result
    for r in rows if isinstance(rows, list) else []:
        if isinstance(r, str) and r.strip():
            said.append((r.strip().rstrip(".") + ".", r.strip().rstrip(".") + "."))
        elif isinstance(r, dict) and str(r.get("text") or "").strip():
            full = str(r["text"]).strip().rstrip(".") + "."
            said.append((full, str(r.get("short") or "").strip().rstrip(".") + "." if r.get("short") else full))
    # Every result with an entry is named (a result that may be a failed computation is never hidden behind a count);
    # only the detail of the entries past the first few is shortened.
    return " ".join(full if i < _SHOWN else short for i, (full, short) in enumerate(said))


def _precision_sentence(missed: Any) -> str:
    """The plan's precision target and the quantities that missed it, with the half-width each reached."""
    rows = [m for m in missed if isinstance(m, dict) and m.get("name")] if isinstance(missed, list) else []
    try:
        target = float(rows[0]["target"]) if rows else None
        said = [f"{m['name']} (±{float(m['half_width']):.3g}"
                + (f" from {int(m['trials']):,} trials)" if isinstance(m.get("trials"), (int, float)) else ")")
                for m in rows[:_SHOWN]]
    except (KeyError, TypeError, ValueError):
        return ""
    if not rows or target is None:
        return ""
    more = f" and {len(rows) - _SHOWN} more" if len(rows) > _SHOWN else ""
    return (f"The plan's precision target (a 95% interval of ±{target:g}) was not reached for "
            f"{', '.join(said)}{more}.")


def _failed_check_results(protocol: dict[str, Any], oracle: dict[str, Any]) -> list[str]:
    """The reported results that rest on a known-answer check, from the plan's own structure (never from words): the
    results whose id, or whose declared estimate, standard error or interval, is a name the check's ``measure`` reads,
    and the derived quantities computed from one of them. Diagnostics and references are not reported results; a result the
    plan compares with a formula is one (:func:`core.contract.settled_role`)."""
    from . import contract as _contract
    from . import oracle_forms as _forms

    read = set(_forms.read_names(oracle.get("measure")))
    try:  # a measure FI's formula language does not run (it calls float()) still names what it reads
        tree = ast.parse(str(oracle.get("measure") or "").strip(), mode="eval")
        called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        read |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in called}
    except (SyntaxError, ValueError):
        pass
    roles = _contract.raw_roles(protocol)
    marked: list[str] = []
    for m in protocol.get("metrics") or []:
        if not isinstance(m, dict) or not m.get("id") or roles.get(str(m["id"])) in ("diagnostic", "reference", "timing"):
            continue
        known = m.get("known_value") if isinstance(m.get("known_value"), dict) else {}
        owned = {str(m["id"])}
        for key in ("estimate", "standard_error", "interval"):
            owned |= {str(v) for v in (known.get(key) if isinstance(known.get(key), list) else [known.get(key)])}
        if owned & read:
            marked.append(str(m["id"]))
    derived = [d for d in protocol.get("derived") or [] if isinstance(d, dict) and d.get("id")]
    grew = True
    while grew:
        grew = False
        for d in derived:
            inputs = d.get("inputs") if isinstance(d.get("inputs"), list) else []
            if str(d["id"]) not in marked and any(str(i) in marked for i in inputs):
                marked.append(str(d["id"]))
                grew = True
    return marked


def _check_words(oracle: dict[str, Any]) -> str:
    """A check as the plan words it for a reader: its label, else what it is, else the first sentence of its description;
    empty when the plan gives none (the caller then falls back to the check's id)."""
    for key in ("label", "what", "description", "check"):
        text = " ".join(str(oracle.get(key) or "").split())
        if text:
            first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0].rstrip(".")
            return first
    return ""


def _not_computed_sentence(quest_root: Path) -> str:
    """The known-answer checks FI did not run because it cannot compute their number from the plan's own measure
    (``needs/ORACLE_CHECK.json`` ``not_computed``, :func:`core.oracle_check.computable`), named in the plan's words: they
    check nothing, so a result they were to check is not confirmed by them."""
    from . import accepted_checks as _accepted
    from . import frozen_protocol as _frozen

    record = _read_json(Path(quest_root) / "needs" / _accepted.ORACLE_RECORD)
    left = record.get("not_computed") if isinstance(record, dict) else None
    if not isinstance(left, dict) or not left:
        return ""
    protocol = _frozen.protocol_of(Path(quest_root)) or {}
    oracles = {str(o.get("name") or "").strip().lower(): o for o in protocol.get("oracles") or [] if isinstance(o, dict)}
    named = [f"\"{_check_words(oracles[n.strip().lower()]) or n}\"" if n.strip().lower() in oracles else f"\"{n}\""
             for n in left]
    listed = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
    return ((f"The known-answer check {listed} was" if len(named) == 1 else f"The known-answer checks {listed} were")
            + " not run: the plan writes how the number is computed in a form FI cannot compute, so "
            + ("it checks" if len(named) == 1 else "they check") + " nothing in this study.")


def _no_numbers_sentence(quest_root: Path) -> str:
    """The known-answer checks the gate set aside because they fix no number to judge by while it ran the others
    (``needs/ORACLE_CHECK.json`` ``no_numbers``, :func:`core.oracle_check.judgeable`), named in the plan's words: they
    check nothing, so a result they were to check is not confirmed by them."""
    from . import accepted_checks as _accepted
    from . import frozen_protocol as _frozen

    record = _read_json(Path(quest_root) / "needs" / _accepted.ORACLE_RECORD)
    left = record.get("no_numbers") if isinstance(record, dict) else None
    if not isinstance(left, dict) or not left:
        return ""
    protocol = _frozen.protocol_of(Path(quest_root)) or {}
    oracles = {str(o.get("name") or "").strip().lower(): o for o in protocol.get("oracles") or [] if isinstance(o, dict)}
    named = [f"\"{_check_words(oracles[n.strip().lower()]) or n}\"" if n.strip().lower() in oracles else f"\"{n}\""
             for n in left]
    listed = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
    return ((f"The known-answer check {listed} was" if len(named) == 1 else f"The known-answer checks {listed} were")
            + " not run: the plan gives " + ("it" if len(named) == 1 else "them") + " no number to judge by, so "
            + ("it checks" if len(named) == 1 else "they check") + " nothing in this study.")


def _failed_checks_sentence(quest_root: Path) -> str:
    """For each known-answer check the quest went on with although it failed (``needs/ORACLE_CHECK.json``), the reported
    results that rest on it, once: a check, its result and the results computed from that one come from the same
    calculation, so none of them is confirmed. A check that names no reported result adds nothing here."""
    from . import accepted_checks as _accepted
    from . import frozen_protocol as _frozen
    from . import oracle_check as _oracle

    record = _read_json(Path(quest_root) / "needs" / _accepted.ORACLE_RECORD)
    if not isinstance(record, dict) or record.get("status") != _accepted.WENT_ON:
        return ""
    protocol = _frozen.protocol_of(Path(quest_root)) or {}
    oracles = {str(o.get("name") or "").strip().lower(): o for o in protocol.get("oracles") or [] if isinstance(o, dict)}
    labels = {str(m["id"]): " ".join(str(m.get("label") or m["id"]).split())
              for m in [*(protocol.get("metrics") or []), *(protocol.get("derived") or [])]
              if isinstance(m, dict) and m.get("id")}
    said: list[str] = []
    for e in record.get("went_on") or []:
        oracle = oracles.get(str(e.get("name") or "").strip().lower()) if isinstance(e, dict) else None
        ids = _failed_check_results(protocol, oracle) if oracle else []
        if not ids:
            continue
        named = _check_words(oracle) or str(e.get("name"))
        if _oracle.missed_on_main_run(e):
            what = (f"was {_oracle.main_run_words(e)} "
                    f"({_accepted.conditions_text({k: v for k, v in e.items() if k != 'measure'})})")
        elif e.get("unmeasured"):
            what = "could not be judged"
        elif e.get("disagreement"):
            what = "disagreed with the plan's own working of the expected value"
        elif e.get("undecided"):
            what = "was not decided at the precision its tolerance needs"
        elif e.get("source_construction"):
            what = (f"did not reproduce FI's own computation of the source's construction "
                    f"({_accepted.conditions_text({k: v for k, v in e.items() if k != 'measure'})})")
        else:
            what = f"failed ({_accepted.conditions_text({k: v for k, v in e.items() if k != 'measure'})})"
            if computed := _accepted.computed_words(e):
                what += f"; {computed}"
        shown = [labels.get(i, i) for i in ids]
        listed = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]
        said.append(f"The known-answer check \"{named}\" {what}; the reported "
                    + (f"result {listed} comes" if len(shown) == 1 else f"results {listed} come")
                    + " from the calculation it checks and "
                    + ("is" if len(shown) == 1 else "are") + " not confirmed.")
    return " ".join(said)


def _widened_sentence(record: Any) -> str:
    """The known-answer checks whose tolerance is tighter than the digits their expected value is written to, after the
    plan, asked once, left it (``Engine._note_tight_tolerances`` keeps the sentences in ``.fi/oracle_review.json`` as
    ``tolerance_kept``; a record of an earlier version holds ``tolerance_widened``, whose sentences say what FI did then)."""
    if not isinstance(record, dict):
        return ""
    told = [t.strip() for key in ("tolerance_widened", "tolerance_kept") for t in record.get(key) or []
            if isinstance(t, str) and t.strip()]
    return " ".join(t if t.endswith(".") else t + "." for t in told)


def _untested_sentence(notes: list[str]) -> str:
    """The equations FI did not test before the run, by id, in one short sentence (the paper has little room; the reasons
    are in the quality report, from the same record). A note whose id cannot be read is kept as written."""
    ids, never, other = [], [], []
    for note in notes:
        m = _UNTESTED_ID.search(note)
        if not m:
            other.append(note)
            continue
        if m.group(1) not in ids:
            ids.append(m.group(1))
        if m.group(2) and m.group(1) not in never:
            never.append(m.group(1))
    text = ""
    if ids:
        text = (("Equation " + ids[0] + " was") if len(ids) == 1 else
                ("Equations " + ", ".join(ids[:-1]) + " and " + ids[-1] + " were")) + \
            " not tested against a worked example before the run" + \
            (" (" + ", ".join(never) + (" is" if len(never) == 1 else " are") + " not tested at all)" if never else "") + \
            "; the quality report says why."
    if other:
        text = (text + " " + _listed("", other)).strip()
    return text


def _stream_rows(handle: Any):
    """The rows of an open ledger, one line at a time (a ledger of a large study is never read whole into memory); the
    file is closed when the rows are used up."""
    with handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            yield row


def _setting_counts(quest_root: Path, run_id: str = "", ledger: Path | None = None) -> tuple[int, int, int, int] | None:
    """``(settings planned, settings all of whose planned trials ran, settings some of whose trials ran, trials not run)``
    from FI's trial ledger (``ledger``, by default ``raw/ledger.jsonl``), or ``None`` when it holds none of this run's
    rows. A trial counts as run when the ledger records it and the study's time limit did not cut it off (one that failed
    for another reason ran); a planned trial the ledger does not record was not run. With ``run_id`` only the rows FI
    wrote for that run are read."""
    try:
        handle = (ledger or Path(quest_root) / "raw" / "ledger.jsonl").open(encoding="utf-8")
    except OSError:
        return None
    from .trial_runner import OUT_OF_TIME

    planned: dict[str, int] = {}
    seen: dict[tuple[str, int], bool] = {}  # (setting, trial) -> cut off by the time limit
    for row in _stream_rows(handle):
        if not isinstance(row, dict) or not isinstance(row.get("cell"), str):
            continue
        if run_id and row.get("run_id") != run_id:
            continue
        if row.get("event") == "planned" and (n := _whole(row.get("trials"))) is not None:
            planned[row["cell"]] = n
        elif row.get("event") == "trial" and (t := _whole(row.get("trial"))) is not None:
            seen[(row["cell"], t)] = str(row.get("reason") or "").startswith(OUT_OF_TIME)
    if not seen and not planned:
        return None
    ran: dict[str, int] = {}
    for (cell, _t), was_late in seen.items():
        ran[cell] = ran.get(cell, 0) + (0 if was_late else 1)
    cells = set(planned) | {c for c, _t in seen}
    wanted = {c: planned.get(c, ran.get(c, 0)) for c in cells}
    whole = sum(1 for c in cells if ran.get(c, 0) >= wanted[c])
    none = sum(1 for c in cells if ran.get(c, 0) == 0 and wanted[c] > 0)
    return len(cells), whole, len(cells) - whole - none, sum(max(0, wanted[c] - ran.get(c, 0)) for c in cells)


def cut_short_text(quest_root: Path) -> str:
    """What the paper and the quality report must say of a study FI ran only up to the time limit because its own timing
    said the whole study would not fit (``.fi/run_estimate.json`` ``truncated``, written by the run's sizing): the time it
    estimated against the time allowed, the order the settings ran in (spread over the plan's values for a grid FI cut,
    ``order: spread``; the plan's own for a search and for an older record), and, from FI's trial ledger and its record of
    the search, how much of the plan ran and how much did not. ``""`` when the study was not cut. Nothing is asked of a
    model: every number is FI's own record."""
    from .run_estimate import plain_duration

    root = Path(quest_root)
    estimate = _read_json(root / ".fi" / "run_estimate.json")
    cut = estimate.get("truncated") if isinstance(estimate, dict) else None
    if not isinstance(cut, dict):
        return ""
    est, limit = cut.get("estimate_s"), cut.get("limit_s")
    if not (isinstance(est, (int, float)) and isinstance(limit, (int, float))):
        return ""
    spread = cut.get("order") == "spread" and cut.get("kind") != "search"
    said = (f"FI estimated that the plan's study would take {'at least ' if cut.get('at_least') else 'about '}"
            f"{plain_duration(float(est))}, more than the {plain_duration(float(limit))} allowed, so it ran the plan's "
            + ("settings in an order spread over the plan's values instead of the plan's order" if spread
               else "settings in the plan's order")
            + " until the time limit; the results cover only what ran")
    parts: list[str] = []
    listed, total_settings = _whole(cut.get("planned_settings")), _whole(cut.get("settings"))
    if listed and total_settings and listed < total_settings:
        parts.append(f"the plan has {total_settings:,} settings, more than FI lists, so it planned them "
                     + ("in that spread-out order" if spread else "in the plan's order")
                     + ", a few at a time, and only as far as the time limit allowed")
    run_id = str(cut.get("run_id") or "")
    counts = None
    if cut.get("kind") == "search":
        # The pass at the best design writes the trial ledger under the cut's own run id: the scan's counts are read from the
        # search's copy of the scan (core/optimise.py ``SCAN_DIR``), and from the trial ledger only when there is no copy.
        from .optimise import SCAN_DIR
        from .trial_runner import LEDGER_NAME

        counts = _setting_counts(root, run_id, root / SCAN_DIR / LEDGER_NAME)
    if counts is None:
        counts = _setting_counts(root, run_id)
    if counts is not None:
        total, whole, partly, late = counts
        none = total - whole - partly
        what = "scan settings" if cut.get("kind") == "search" else "settings"
        parts.append(f"of {total:,} {what}, {whole:,} ran all their trials, {partly:,} ran some and {none:,} ran none "
                     f"({late:,} trial{'' if late == 1 else 's'} {'was' if late == 1 else 'were'} not run)")
    if cut.get("kind") == "search" and _whole(cut.get("evaluations")) and _whole(cut.get("evaluations_lowered_to")):
        parts.append(f"the plan asked for {cut['evaluations']:,} search evaluations; FI lowered them to {cut['evaluations_lowered_to']:,}, "
                     "what its measured cost of one evaluation leaves after the coarse scan, FI's check of the best design "
                     "at finer settings and the analysis")
    if cut.get("kind") == "search":
        best = _read_json(root / "results" / "best_design.json")
        if not (isinstance(best, dict) and run_id and best.get("run_id") == run_id):
            best = None  # a record of another design or run is not this study's
        ev = best.get("evaluations") if isinstance(best, dict) else None
        if isinstance(ev, dict) and _whole(ev.get("search")) is not None and _whole(ev.get("budget")) is not None:
            parts.append(f"the search made {ev['search']:,} of the {ev['budget']:,} evaluations the plan allows"
                         + (", and stopped at the time limit" if ev.get("stopped_because") == "time" else ""))
        compared = best.get("compared") if isinstance(best, dict) else None
        levels = [p for p in (compared.get("levels") if isinstance(compared, dict) else None) or []
                  if isinstance(p, dict) and not p.get("same_as")]
        if compared and levels and all(_whole(p.get("evaluations")) is not None and _whole(p.get("budget")) is not None
                                   for p in levels):
            whole = sum(1 for p in levels if p["evaluations"] >= p["budget"] and p.get("status") != "not_searched")
            none = sum(1 for p in levels if p["evaluations"] == 0 or p.get("status") == "not_searched")
            parts.append(f"of the {len(levels):,} alternative{'' if len(levels) == 1 else 's'} the plan compares, searched with their whole budget: "
                         f"{whole:,}, searched only in part: {len(levels) - whole - none:,}, not searched: {none:,}")
    return said + ("; " + "; ".join(parts) if parts else "") + "."


def _contradicted_error_sentence(quest_root: Path) -> str:
    """A search's simulation that returned its objective's error as 0 (or too small to move a printed digit) while FI's
    check ran its best design again on new random numbers and got values that differ beyond it: the paper's section says
    it, and so does FI's record of the run (core/best_design_report.py ``contradicted_error_note``)."""
    from . import best_design_report as _best

    return _best.contradicted_error_note(quest_root)


def run_record(quest_root: Path, *, topic: str = "", duration_s: float | None = None) -> str:
    """One paragraph (no heading) of what FI recorded about the run, for the quality report and the claim check (the
    paper does not carry it: its facts go into the paper through placeholders FI fills, :mod:`core.paper_facts`): the seeds, the run
    time against any limit the topic states, the trial counts, a reduced size, the topic's requirements that were not
    done, the equations not tested before the run, and an error the search's simulation returned that FI's own runs
    contradict. Each sentence is written only from a record that exists and can
    be read; a missing record leaves its sentence out. ``duration_s`` is the measured wall time of the experiment
    run; ``topic`` is the topic's text (its limits are read from it when the topic's constraints state none).
    Nothing here is asked of a model."""
    quest_root = Path(quest_root)
    rows = _ledger_rows(quest_root)
    parts = [_seed_sentence(quest_root, rows), _time_sentence(quest_root, topic, duration_s),
             _count_sentence(ledger_counts(quest_root))]
    estimate = _read_json(quest_root / ".fi" / "run_estimate.json")
    reduced = estimate.get("reduced") if isinstance(estimate, dict) else None
    if isinstance(reduced, dict) and isinstance(reduced.get("note"), str) and reduced["note"].strip():
        parts.append(reduced["note"].strip())
    over = estimate.get("over_topic_limit") if isinstance(estimate, dict) else None
    if isinstance(over, dict) and isinstance(over.get("note"), str) and over["note"].strip():
        parts.append(over["note"].strip())
    parts.append(cut_short_text(quest_root))
    parts.append(_contradicted_error_sentence(quest_root))
    covered = _read_json(quest_root / ".fi" / "topic_covered.json")
    left = _items(covered.get("left")) if isinstance(covered, dict) else []
    if left:
        parts.append(_listed("FI's check did not find all of the topic's requirements in the study's plan.", left))
    not_done = _items(covered.get("not_done")) if isinstance(covered, dict) else []
    if not_done:
        parts.append(_listed("The study did not do all it was asked to, as written.", not_done))
    parts.append(_code_faults_sentence(quest_root))
    tests = _read_json(quest_root / ".fi" / "equation_tests.json")
    untested = _items(tests.get("not_tested")) if isinstance(tests, dict) else []
    if untested:
        parts.append(_untested_sentence(untested))
    parts.append(_precision_sentence(_read_json(quest_root / PRECISION_RECORD)))
    parts.append(_contract_sentence(_read_json(quest_root / ".fi" / "contract.json")))
    parts.append(_edge_sentence(_read_json(quest_root / ".fi" / "edge_everywhere.json")))
    parts.append(_widened_sentence(_read_json(quest_root / ".fi" / "oracle_review.json")))
    parts.append(_failed_checks_sentence(quest_root))
    parts.append(_not_computed_sentence(quest_root))
    parts.append(_no_numbers_sentence(quest_root))
    parts.append(_objections_sentence(_read_json(quest_root / OBJECTIONS_RECORD)))
    parts.append(unresolved_sentence(_read_json(quest_root / OBJECTIONS_RECORD)))
    parts.append(last_review_sentence(last_review_points(quest_root), " ".join(
        s for s in (wording_repair_sentence(quest_root), review_reading_sentence(quest_root)) if s)))
    parts = [p for p in parts if p]
    return f"{_RECORD_LEAD} " + " ".join(parts) if parts else ""


# ---- the paper -----------------------------------------------------------------------------------------------------

#: Any block between the markers, whoever wrote it (with the blank lines around it), a marker left on its own, and a
#: paragraph under the engine's lead words outside the markers (the passage editor can drop a marker and keep the rest).
_ANY_BLOCK = re.compile(r"\n*[ \t]*" + re.escape(BEGIN) + r".*?" + re.escape(END) + r"[ \t]*\n*", re.S)
_STRAY_MARKER = re.compile(r"(?:" + re.escape(BEGIN) + "|" + re.escape(END) + r")")
_RECORD_LEAD_LINE = re.compile(r"\n*^[ \t]*" + re.escape(_RECORD_LEAD) + r"[^\n]*(?:\n|\Z)\n*", re.M)
_LEAD_LINE = re.compile(r"\n*^[ \t]*" + re.escape(LEAD) + r"[^\n]*(?:\n|\Z)\n*", re.M)

_SECTION_NUMBER = r"(?:(?:\d+(?:\.\d+)*|[IVXLC]+)\.?[ \t]+)?"
_METHODS = re.compile(
    r"^#{1,6}[ \t]+" + _SECTION_NUMBER + r"(?:.*\bmethods?\b|.*\bmethodology\b|(?:simulation|experimental|numerical)"
    r"[ \t]+(?:setup|design)\b|study[ \t]+design\b|approach\b|setup\b)",
    re.I,
)
#: A heading that is the methods section by name alone ("Methods", "2. Methodology", "Materials and Methods").
_EXACT_METHODS = re.compile(
    r"^#{1,6}[ \t]+" + _SECTION_NUMBER + r"(?:materials[ \t]+and[ \t]+)?(?:methods?|methodology)[ \t]*$", re.I)
#: A heading that names methods but is another section (a results, introduction or discussion that compares methods).
_NOT_METHODS = re.compile(
    r"\b(?:results?|findings|introduction|background|related|prior|previous|discussion|conclusions?|limitations?)\b", re.I)
_RESULTS = re.compile(r"^#{1,6}[ \t]+" + _SECTION_NUMBER + r"(?:results|findings)\b", re.I)
_ABSTRACT = re.compile(r"^#{1,6}[ \t]+" + _SECTION_NUMBER + r"abstract\b", re.I)
_HEADING = re.compile(r"^(#{1,6})[ \t]+\S")
_FRONT_MATTER_KEY = re.compile(r"^[A-Za-z_][\w-]*[ \t]*:")


#: The open code findings block (see the module docstring): the checksum of its text is in the opening marker.
FINDINGS_END = "<!-- /fi:code-findings -->"
_FINDINGS_OPEN = r"<!-- fi:code-findings(?::[0-9a-f]*)? -->"
_FINDINGS_ANY = re.compile(r"\n*[ \t]*" + _FINDINGS_OPEN + r".*?" + re.escape(FINDINGS_END) + r"[ \t]*\n*", re.S)
_FINDINGS_STRAY = re.compile(r"(?:" + _FINDINGS_OPEN + "|" + re.escape(FINDINGS_END) + r")")
_FINDINGS_BLOCK = re.compile(
    r"<!-- fi:code-findings:([0-9a-f]{12}) -->[ \t]*\r?\n(.*?)\r?\n[ \t]*" + re.escape(FINDINGS_END), re.S)


#: The run record block (:func:`run_record`): the same scheme as the findings block, its own markers.
RUN_RECORD_END = "<!-- /fi:run-record -->"
_RECORD_OPEN = r"<!-- fi:run-record(?::[0-9a-f]*)? -->"
_RECORD_ANY = re.compile(r"\n*[ \t]*" + _RECORD_OPEN + r".*?" + re.escape(RUN_RECORD_END) + r"[ \t]*\n*", re.S)
_RECORD_STRAY = re.compile(r"(?:" + _RECORD_OPEN + "|" + re.escape(RUN_RECORD_END) + r")")
_RECORD_BLOCK = re.compile(
    r"<!-- fi:run-record:([0-9a-f]{12}) -->[ \t]*\r?\n(.*?)\r?\n[ \t]*" + re.escape(RUN_RECORD_END), re.S)


#: The markers around a value FI filled in for a placeholder (core/paper_facts.py).
_FACT_TAG = re.compile(r"<!-- /?fi:fact-[\w-]+ -->")


def findings_checksum(text: str) -> str:
    """The checksum in the opening marker of the open code findings block: 12 hex digits of the SHA-256 of its text
    (line ends and outer blank lines not counted)."""
    return hashlib.sha256(text.replace("\r\n", "\n").strip().encode("utf-8")).hexdigest()[:12]


def _gap(m: re.Match[str]) -> str:
    # What was before and after a block is left one blank line apart, as two paragraphs are.
    return "" if m.start() == 0 else "\n" if m.end() == len(m.string) else "\n\n"


def without_block_findings(markdown: str) -> str:
    """``markdown`` with only the open code findings block (and any marker of it left on its own) taken out."""
    text = markdown
    while True:
        before = text
        text = _FINDINGS_ANY.sub(_gap, text)
        text = _FINDINGS_STRAY.sub("", text)
        if text == before:
            return text


def without_block_run_record(markdown: str) -> str:
    """``markdown`` with only the run record block (and any marker of it left on its own) taken out, and a paragraph
    under the record's lead words that lost its markers: a copy the writer carried over is FI's text, not the
    writer's, and is put back by :func:`mark_run_record` with its markers."""
    text = markdown
    while True:
        before = text
        text = _RECORD_ANY.sub(_gap, text)
        text = _RECORD_STRAY.sub("", text)
        text = _RECORD_LEAD_LINE.sub(_gap, text)
        if text == before:
            return text


def without_block(markdown: str) -> str:
    """``markdown`` with every block between the markers, every marker left on its own, and every paragraph under the
    engine's lead words taken out. Repeated until nothing is left to take out, so taking one piece out cannot join
    what is around it into a new marker. The open code findings block (:func:`mark_findings`) and the run record block (:func:`mark_run_record`) go too."""
    text = markdown
    while True:
        before = text
        text = _ANY_BLOCK.sub(_gap, text)
        text = _STRAY_MARKER.sub("", text)
        text = _LEAD_LINE.sub(_gap, text)
        text = without_block_findings(text)
        text = without_block_run_record(text)
        if text == before:
            return text


def _headings(lines: list[str], start: int) -> list[tuple[int, int, str]]:
    """``(line, level, text)`` of each heading outside a fenced code block."""
    out: list[tuple[int, int, str]] = []
    fenced = False
    for i in range(start, len(lines)):
        line = lines[i]
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        heading = None if fenced else _HEADING.match(line)
        if heading:
            out.append((i, len(heading.group(1)), line))
    return out


def _section_end(headings: list[tuple[int, int, str]], at: int, level: int, total: int) -> int:
    return next((i for i, lv, _t in headings if i > at and lv <= level), total)


def _insert_at(lines: list[str]) -> int:
    """The line the paragraph goes before: the end of the methods section (the shallowest heading that names methods,
    a methodology, a setup, a study design or an approach; to before the next heading of its level or higher), else
    before the results, else at the end of the abstract, else under the title, else the top (after any YAML front
    matter)."""
    start = 0
    if lines and lines[0].strip() == "---" and len(lines) > 1 and _FRONT_MATTER_KEY.match(lines[1]):
        end = next((i for i in range(1, len(lines)) if lines[i].strip() in ("---", "...")), None)
        if end is not None:
            start = end + 1
    headings = _headings(lines, start)
    # Never the title (the first level-1 heading), never a heading that is another section; a heading that is the
    # methods by name alone comes before one that only mentions them, then the shallowest, then the first.
    title_line = next((i for i, lv, _t in headings if lv == 1), None)
    # A heading inside the abstract (a structured abstract's "Methods") is never where the paragraph goes.
    abstract_at = next((h for h in headings if h[0] != title_line and _ABSTRACT.match(h[2])), None)
    inside = (set(range(abstract_at[0] + 1, _section_end(headings, abstract_at[0], abstract_at[1], len(lines))))
              if abstract_at else set())
    all_headings, headings = headings, [h for h in headings if h[0] not in inside]
    methods = [h for h in headings
               if h[0] != title_line and _METHODS.match(h[2]) and not _NOT_METHODS.search(h[2])]
    if methods:
        at, level, _text = min(methods, key=lambda h: (not _EXACT_METHODS.match(h[2]), h[1], h[0]))
        return _section_end(all_headings, at, level, len(lines))
    results = next((h for h in headings if _RESULTS.match(h[2])), None)
    if results:
        return results[0]
    abstract = next((h for h in headings if _ABSTRACT.match(h[2])), None)
    if abstract:
        return _section_end(all_headings, abstract[0], abstract[1], len(lines))
    title = next((h for h in headings if h[1] == 1), None)
    return title[0] + 1 if title else start


def mark_paper(markdown: str, text: str) -> str:
    """``markdown`` with the engine's paragraph ``text`` (:func:`paragraph`) in its methods, once. Whatever was between
    the markers before, or under the paragraph's lead words (an earlier pass's paragraph, or anything the writer put
    there), is taken out first; an empty ``text`` leaves no paragraph."""
    markdown = without_block(markdown)
    if not text:
        return markdown
    lines = markdown.split("\n")
    at = _insert_at(lines)
    head = lines[:at]
    while head and not head[-1].strip():
        head.pop()
    tail = lines[at:]
    while tail and not tail[0].strip():
        tail.pop(0)
    block = [BEGIN, text, END]
    return "\n".join([*head, *([""] if head else []), *block, *([""] if tail else []), *tail])


_LIMITS = re.compile(
    r"^#{1,6}[ \t]+" + _SECTION_NUMBER + r".*\b(?:limitations?|threats[ \t]+to[ \t]+validity)\b", re.I)
_BEFORE_END = re.compile(
    r"^#{1,6}[ \t]+" + _SECTION_NUMBER + r"(?:references|bibliography|further[ \t]+reading|acknowledg|appendix|appendices)",
    re.I)


def mark_findings(markdown: str, body: str, *, heading: str = "Limitations") -> str:
    """``markdown`` with the open code findings ``body`` (``core/code_review.py:findings_block``) once, between its
    checksummed markers, at the end of the paper's limitations section (the last heading that names limitations or
    threats to validity). A paper with none gets a ``heading`` section of its own, before the references (else at the
    end). Whatever an earlier pass or the writer put between those markers is taken out first; an empty ``body``
    leaves no block."""
    markdown = without_block_findings(markdown)
    if not body.strip():
        return markdown
    return _put_block(markdown, body, "code-findings", FINDINGS_END, heading, heading_inside=True)


def _put_block(markdown: str, text: str, name: str, end: str, heading: str, *, heading_inside: bool) -> str:
    """``markdown`` with ``text`` between ``<!-- fi:NAME:checksum -->`` and ``end`` at the end of the paper's limitations
    section (the last heading that names limitations or threats to validity). A paper with none gets a ``heading``
    section of its own, before the references (else at the end); that heading is inside the block (and its checksum)
    when ``heading_inside``, else just above it. The block is not in ``markdown`` yet."""
    lines = markdown.split("\n")
    start = 0
    if lines and lines[0].strip() == "---" and len(lines) > 1 and _FRONT_MATTER_KEY.match(lines[1]):
        end_fm = next((i for i in range(1, len(lines)) if lines[i].strip() in ("---", "...")), None)
        start = end_fm + 1 if end_fm is not None else 0
    headings = _headings(lines, start)
    title_line = next((i for i, lv, _t in headings if lv == 1), None)
    levels = [lv for i, lv, _t in headings if i != title_line]
    level = min(levels) if levels else 2
    text = text.strip("\n")
    own = [h for h in headings if h[0] != title_line and _LIMITS.match(h[2])]
    lead = ""
    if own:
        at, lv, _t = own[-1]
        place = _section_end(headings, at, lv, len(lines))
    else:
        lead = "#" * level + f" {heading}\n\n"
        if heading_inside:
            text, lead = lead + text, ""
        refs = next((h for h in headings if h[0] != title_line and h[1] <= level and _BEFORE_END.match(h[2])), None)
        place = refs[0] if refs else len(lines)
    if place < len(lines):
        # The engine's references follow a rule line: the block goes before it.
        while place > 0 and not lines[place - 1].strip():
            place -= 1
        if place > 0 and lines[place - 1].strip() == "---":
            place -= 1
    head = lines[:place]
    while head and not head[-1].strip():
        head.pop()
    tail = lines[place:]
    while tail and not tail[0].strip():
        tail.pop(0)
    block = [f"<!-- fi:{name}:{findings_checksum(text)} -->", text, end]
    if lead:
        block = [lead.rstrip("\n"), "", *block]
    return "\n".join([*head, *([""] if head else []), *block, *([""] if tail else []), *tail]) + ("" if tail else "\n")


_FINDINGS_INNER = re.compile(_FINDINGS_OPEN + r"[ \t]*\r?\n?(.*?)\r?\n?[ \t]*" + re.escape(FINDINGS_END), re.S)
_OWN_HEADING = re.compile(r"\A(#{1,6}[ \t]+[^\n]*)\n\n(.*)\Z", re.S)


def mark_run_record(markdown: str, text: str, *, heading: str = "Limitations") -> str:
    """``markdown`` with the run record ``text`` (:func:`run_record`) once, between its checksummed markers, at the end
    of the paper's limitations section, the place :func:`mark_findings` uses. The run record always comes before the
    open code findings: a findings block already in ``markdown`` is taken out and put back after it. Whatever was
    between the run record markers before is taken out first; an empty ``text`` leaves no block."""
    markdown = without_block_run_record(markdown)
    if not text.strip():
        return markdown
    body = ""
    found = _FINDINGS_INNER.search(markdown)
    if found:
        body = found.group(1).strip("\n")
        # A limitations heading the findings block made for itself stays in the paper, above both blocks.
        own = _OWN_HEADING.match(body)
        keep = ""
        if own:
            keep, body = own.group(1), own.group(2)
        markdown = _FINDINGS_ANY.sub(lambda m: f"\n\n{keep}\n\n" if keep else _gap(m), markdown, count=1)
        markdown = without_block_findings(markdown)
    out = _put_block(markdown, text, "run-record", RUN_RECORD_END, heading, heading_inside=False)
    return mark_findings(out, body, heading=heading) if body.strip() else out


# ---- what the number checks leave out ------------------------------------------------------------------------------

_NUM = r"[1-9]\d*"
_REASON = "(?:" + "|".join(re.escape(r) for r in REASONS) + ")"
_DESIGN = (
    r"The design was (?:not revised|revised (?:1 time|" + _NUM + r" times)) (?:"
    + "|".join(re.escape(a) for a in _AFTER.values())
    + r")(?: \(reasons: " + _REASON + r"(?:; " + _REASON + r")*\))?\."
)
_ITEM = (
    r"(?:" + _NUM + r" (?:" + "|".join(re.escape(w) for w in _FAILED.values()) + r")"
    r"|(?:1 was|" + _NUM + r" were) replaced by a later run)"
)
_RUNS = (
    r"The complete experiment was run (?:once|" + _NUM + r" times) " + re.escape(_RUNS_NOTE)
    + r"(?:; (?:1 of these runs was|" + _NUM + r" of these runs were) discarded \(" + _ITEM + r"(?:, " + _ITEM
    + r")*\))?\."
)
_CONFIRMS = (
    r"(?:1 version of the study was|" + _NUM + r" versions of the study were) " + re.escape(_CONFIRMS_HEAD)
    + r"; (?:" + re.escape(_ALL_HELD) + r"|(?:1 confirmation did not hold or was|" + _NUM + r" confirmations did not hold or "
    r"were) run again, and only the last version's own confirmation counts for the result)\.(?: " + re.escape(_LAST_UNCONFIRMED) + r")?"
)
#: Everything the engine's paragraph can say, and nothing else.
_CONTENT = re.compile(
    re.escape(LEAD) + " " + _DESIGN + "(?: " + _RUNS + ")?(?: " + _CONFIRMS + ")?(?: " + re.escape(_EXPLORATORY) + ")?"
)
_BLOCK = re.compile(re.escape(BEGIN) + r"[ \t]*\r?\n(.*?)\r?\n[ \t]*" + re.escape(END), re.S)


def is_engine_paragraph(text: str) -> bool:
    """Whether ``text`` is something :func:`paragraph` writes (its grammar, whole)."""
    return bool(_CONTENT.fullmatch(text.strip()))


def strip_for_checks(text: str) -> str:
    """``text`` with the engine's paragraph taken out, for the checks that hold the paper's numbers to the results and
    for the claim check. Only a block whose every word is the engine's grammar is taken out; anything else between
    the markers stays and is checked. The open code findings block is left out while its text matches the checksum in
    its opening marker (:func:`findings_checksum`); so is the run record block (:func:`run_record`). The markers around a
    value FI filled into the paper from its records (``core/paper_facts.py``) are taken out and the value is kept: the
    checks read the values, never a placeholder or a marker."""
    if "fi:fact-" in text:
        text = _FACT_TAG.sub("", text)
    if "fi:code-findings:" in text:
        text = _FINDINGS_BLOCK.sub(
            lambda m: " " if findings_checksum(m.group(2)) == m.group(1) else m.group(0), text)
    if "fi:run-record:" in text:
        text = _RECORD_BLOCK.sub(
            lambda m: " " if findings_checksum(m.group(2)) == m.group(1) else m.group(0), text)
    if BEGIN not in text:
        return text
    return _BLOCK.sub(lambda m: " " if is_engine_paragraph(m.group(1)) else m.group(0), text)


# ---- the evidence ladder -------------------------------------------------------------------------------------------


def confirmed_after_last_change(quest_root: Path) -> bool:
    """Whether a confirm run (``core/phased.py``) finished, once and untouched, after the design's last revision: the
    record says ``confirmed`` and the design history had no more entries when the confirm stage began than it has
    now. A record that does not say how long the history was then (written before it did) cannot show it."""
    from . import phased as _phased

    record = _phased.load(Path(quest_root))
    if _phased.status(record) != _phased.CONFIRMED:
        return False
    at_confirm = (record or {}).get("design_revisions_at_confirm")
    if not isinstance(at_confirm, int) or isinstance(at_confirm, bool):
        return False
    return len(design_history(quest_root)) <= at_confirm


def unconfirmed_gap(quest_root: Path, *, no_simulation: bool = False, survey: bool = False) -> str:
    """The ``publication_ready`` gap for a design revised after the experiment had run with no confirm run shown to
    have come after the last revision, or ``""``. A survey has no numbers to confirm, so it has none. A revision that
    an approved protocol amendment made after results were seen is that amendment's gap already
    (``frozen_protocol.post_hoc``), so only the revisions beyond those amendments count here."""
    from . import frozen_protocol as _frozen

    if survey:
        return ""
    changed = len(revisions(quest_root)) - len(_frozen.post_hoc(Path(quest_root)))
    if changed <= 0 or confirmed_after_last_change(quest_root):
        return ""
    study = kind(no_simulation=no_simulation)
    how = ("a study that analyses data is confirmed only when part of one table it was given can be held back before "
           "the data is first analysed: explore, then confirm, `engine.phased: true`" if study == DATA
           else "explore, then confirm: `engine.phased: true`")
    return (
        f"the design was revised {_times(changed)} {_AFTER[study]}, and no confirm run on data or seeds the earlier "
        f"runs never saw is shown to have come after the last revision, so the numbers are exploratory ({how})"
    )
