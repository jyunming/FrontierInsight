"""Cheap checks made on a run's results before the paper, as methods the engine mixes in (no model reads anything here).

After the run has finished and FI's own checks of it passed, the results are compared with what ran:

* what the analysis reports for each setting must be what ran at that setting, and a number it prints for a declared result
  must be one the trials of that setting can give (:mod:`core.reported_settings`);
* the figures and the reported quantities must show something: no empty panel, no series at one x, no quantity that is
  the same at every setting or stuck at a bound (:mod:`core.degenerate_results`);
* a quantity the plan names that a second model found the code computes differently, and that the repairs did not change,
  is not reported under the plan's name: it is left out of the results and the paper says so
  (:meth:`ResultChecksMixin._code_reader_findings`; nothing is sent back for it, the repairs were already spent).

A fault is sent back like a failed run, in plain words and with no expected value in the request: the analysis is repaired
(or the simulation, when the fault is in what it returns), and the study's trials are not run again unless the simulation
changed. At most :data:`REPAIRS` times per design iteration (and never more than the repairs the quest has left); what is still
there afterwards is left out of the results the paper may use, and the paper says so. Nobody is asked to
edit code, and the quest does not stop for it.

They live here and not in ``engine.py`` so the node only calls :meth:`ResultChecksMixin._results_match_run`.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import code_findings as _code_findings
from . import code_reach as _code_reach
from . import code_review as _code_review
from .contract import figure_file
from . import degenerate_results as _degenerate
from . import reported_settings as _reported
from . import setup_flow as _setup_flow

#: Why a quantity a failing test is about is left out, as the must-fix hit for a paper that quotes it says it. FI holds no record
#: that tells a wrong value from a missing one: only the study run again with a repair says more, and only when it changed numbers.
SHOWN_FAULT_WHY = ("a test FI ran on the code that produced the results failed; FI did not establish whether the value is wrong "
                   "or missing")
SHOWN_FAULT_CHANGED_WHY = ("a test FI ran on the code that produced the results failed, and a repair that passes the test "
                           "changes the reported number")
SHOWN_FAULT_FIGURE_WHY = ("a test FI ran on the code that produced the results failed; FI did not establish whether the figure "
                          "is wrong or missing")

#: How many times, in all, the results of one design iteration are sent back for the checks of this module.
REPAIRS = 2
_COUNTER = "result_checks.json"
RECORD = "RESULT_CHECK.json"
TYPED_RECORD = "TYPED_RESULTS_CHECK.json"
ANALYSIS = "analysis"
SIMULATION = "simulation"


def _mark_dropped_figures(quest_root: Path, names: list[str], reasons: dict[str, str], log: Any) -> None:
    """The figures' entries in FI's record of the run (``data/results/derived.json``) become ``dropped``, with the reason FI
    took each out (``reasons``, else a plain default). Nothing else in the record changes; a record that is not there is left."""
    from . import analysis_frame as _analysis

    path = quest_root / _analysis.DERIVED_PATH
    if not names or not path.is_file():
        return
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("[execute] could not mark the dropped figures in the record (%r)", exc)
        return
    entries = record.get("figures") if isinstance(record, dict) else None
    if not isinstance(entries, list):
        return
    changed = False
    for name in names:
        file_name = Path(name).name
        why = reasons.get(name) or reasons.get(file_name) or "FI took it out of the results"
        for entry in entries:
            if isinstance(entry, dict) and Path(str(entry.get("file") or "")).name == file_name:
                entry.update({"status": "dropped", "why": why,
                              "said": f"Figure `{entry.get('id')}` was left out of the results: {why}."})
                changed = True
    if changed:
        from . import analysis_figures as _figures

        # The record's own sentence about the figures, built as the run builds it (so it counts the dropped one as not drawn).
        record["figures_said"] = _figures.said(entries)
        try:
            path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        except OSError as exc:
            log.warning("[execute] could not write the dropped figures to the record (%r)", exc)


@dataclass
class Found:
    """What one check found in the results."""

    kind: str
    fix: str  # ANALYSIS or SIMULATION: the script a repair is sent to
    directive: str
    note: str
    say: str
    keys: list[str] = field(default_factory=list)  # to take out of the results
    figures: list[str] = field(default_factory=list)  # to take out of the figures
    quantity: str = ""  # the plan's name of the quantity the keys belong to, when the check is about one
    contested: str = ""  # "twice" (the plan defines the name two ways) or "plan_problem", when FI holds no passing check of the value
    claimed: list[str] = field(default_factory=list)  # the keys of a second model's claim that stay in the results until a measurement moves a number
    recorded: list[dict[str, Any]] = field(default_factory=list)  # FI's own values to put in the place of the printed ones (reported_settings.replacements)


#: ``Found.kind`` of a declared result that equals an earlier declared one in every trial.
COPY_KIND = "copy_of_result"
#: ``Found.kind`` of declared results the analysis printed other numbers of than the trials can give: the script's numbers go, FI's
#: own record of the results stays (:func:`recorded_instead`).
VALUE_KIND = "printed_value"
VALUE_FIGURE_WHY = "it draws numbers of the analysis script that the trials contradict"
#: Where FI's own values that take the place of the script's are recorded in ``needs/RESULT_CHECK.json``.
RECORDED = "recorded_instead"
#: ``Found.kind`` of a result worked out from one FI left out (:meth:`ResultChecksMixin._leave_out_what_rests`).
RESTS_KIND = "rests_on_left_out"
RESTS_FIGURE_WHY = "it draws a result FI left out"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def removed_figure_stems(quest_root: Path | str) -> set[str]:
    """The stems of the figures FI took out of the paper's figures: ``removed_figures`` of ``needs/RESULT_CHECK.json``, the
    one record of it. A drawing saved in several formats is one figure, so a stem names all its files."""
    record = _read_json(Path(quest_root) / "needs" / RECORD)
    return {Path(str(n)).stem for n in record.get("removed_figures") or [] if str(n).strip()}


def recorded_instead(quest_root: Path | str) -> list[dict[str, Any]]:
    """FI's own values that take the place of what the analysis script printed (:data:`RECORDED`). These results are not left
    out: FI's record of their trials is right, and the tables and the paper's values read it."""
    record = _read_json(Path(quest_root) / "needs" / RECORD)
    return [r for r in record.get(RECORDED) or [] if isinstance(r, dict) and r.get("quantity") and isinstance(r.get("path"), list)]


def replaced_names(quest_root: Path | str) -> set[str]:
    """The results of :func:`recorded_instead`: a file or an output line of the script that names one holds the wrong numbers."""
    return {str(r["quantity"]) for r in recorded_instead(quest_root)}


def _keep_measured(record: dict[str, Any], kept: list[dict[str, Any]]) -> None:
    """Change ``record`` (``needs/RESULT_CHECK.json``) in place for the checks of a second model's finding that no measurement
    showed to move a number (``kept``, each with its ``measured`` answer: ``unchanged``, or ``not_shown`` when no test showed
    the claim): their quantities are no longer taken out of the results. Only the keys that really return to the results are
    said to (``kept_differences``, the writer's note and the quality report's item are made for those alone): a key another check
    still takes out stays out, with that check's own words, and the kept check says nothing about it."""
    if not kept:
        return
    gone = {id(c) for c in kept}
    left = [c for c in record.get("checks") or [] if id(c) not in gone]
    held = {str(k) for c in left for k in c.get("keys") or []}
    back = {str(k) for c in kept for k in c.get("keys") or []} - held
    keys = [k for k in record.get("removed_quantities") or [] if str(k) not in back]
    names = {str(c["quantity"]) for c in kept}
    paragraphs = [p for p in str(record.get("say") or "").split("\n\n")
                  if p.strip() and not any(f"found that `{n}` is " in p for n in names)]
    returned = [{"quantity": c["quantity"], "keys": [k for k in c.get("keys") or [] if str(k) in back],
                 "note": c.get("note") or "", "measured": c.get("measured")} for c in kept]
    returned = [d for d in returned if d["keys"]]
    for d in returned:
        why = f"A second model found that `{d['quantity']}` is computed differently from the plan ({str(d['note']).rstrip('.')}). "
        if (d["measured"] or {}).get("status") == "unchanged":
            paragraphs.append(why + "FI observed this: a test written for the claim failed on the code that produced the results, "
                              "it passed on a repair, and the numbers the study reported with that repair did not move beyond their "
                              f"allowance. The value of `{d['quantity']}` stays in the results. Report it, and say plainly, in the "
                              "discussion, that a second model claims the method differs from the plan's definition and that these "
                              "three things were observed; do not say that the plan's definition was run.")
        else:
            paragraphs.append(why + "FI asked for a test that shows it and none did, so the claim is not shown and the value stays in "
                              f"the results. Report it, and say plainly, in the discussion, that a second model claims the code "
                              f"computes `{d['quantity']}` differently from the plan's definition and that FI could not show it.")
    record.update({"checks": left, "removed_quantities": keys,
                   "removed_values": {k: v for k, v in (record.get("removed_values") or {}).items() if str(k) in keys},
                   "kept_differences": [*(record.get("kept_differences") or []), *returned],
                   "note": "; ".join(str(c.get("note")) for c in left if c.get("note")), "say": "\n\n".join(paragraphs)})


def takes_out(record: dict[str, Any], check: dict[str, Any]) -> bool:
    """Whether a check of ``needs/RESULT_CHECK.json`` took its quantity out of the results. A second model's claim that is only
    recorded (kept until the evidence gate measures it, or kept after it) takes nothing out: none of its keys is in
    ``removed_quantities``. Neither does one that put FI's own values in the place of the script's (:data:`VALUE_KIND`). Every
    other check with a quantity takes it out."""
    if check.get("kind") == VALUE_KIND:
        return False
    if check.get("kind") != "code_reader":
        return True
    gone = {str(k) for k in record.get("removed_quantities") or []}
    return any(str(k) in gone for k in check.get("keys") or [])


def _only_resting(checks: list[dict[str, Any]]) -> set[str]:
    """The keys that only a :data:`RESTS_KIND` check takes out."""
    of = {kind: {str(k) for c in checks if (c.get("kind") == RESTS_KIND) is kind for k in c.get("keys") or []} for kind in (True, False)}
    return of[True] - of[False]


def left_out_by_record(quest_root: Path | str, resting: bool = True) -> dict[str, str]:
    """The quantities FI left out of the results, each with the check's own note: what the results check
    (``needs/RESULT_CHECK.json``) and the typed-number check (``needs/TYPED_RESULTS_CHECK.json``) wrote as
    ``removed_quantities``, the results the pilot left out as never a number (``.fi/pilot_check.json`` ``left_out``), and
    an estimate that only serves to check the code (``.fi/trial_checks.json`` ``set_aside``). ``resting=False``: without
    what is left out only because it is worked out from another (:data:`RESTS_KIND`). The one place that names them; the analysis (core/run_checks.py) and the paper's values
    (core/paper_values.py) both read it."""
    out: dict[str, str] = {}
    for name in (RECORD, TYPED_RECORD):
        record = _read_json(Path(quest_root) / "needs" / name)
        note = str(record.get("note") or "")
        checks = [c for c in record.get("checks") or [] if isinstance(c, dict) and c.get("note")]
        rests = set() if resting else _only_resting(checks)
        for k in record.get("removed_quantities") or []:
            if str(k) in rests:
                continue
            # the notes of the checks that name this key; the record's whole note only when none does
            own = [str(c["note"]) for c in checks if str(k) in {str(x) for x in c.get("keys") or []} or c.get("quantity") == k]
            out.setdefault(str(k), "; ".join(dict.fromkeys(own)) or note)
    # A result the pilot found never a number at any setting FI tried, once the repairs ended (core/run_estimate.py
    # ``left_out_metrics``): left out here too, so a value the full run gives it at a setting the pilot did not try
    # reaches neither the analysis, the tables, the figures nor the paper.
    pilot = _read_json(Path(quest_root) / ".fi" / "pilot_check.json")
    for d in pilot.get("left_out") or []:
        if isinstance(d, dict) and d.get("metric"):
            out.setdefault(str(d["metric"]), str(d.get("says") or ""))
    from . import trial_checks as _trial_checks

    for name, why in _trial_checks.set_aside(quest_root).items():  # an estimate that only checks the code (core/trial_checks.py)
        out.setdefault(name, why)
    return out


#: ``Found.kind`` of a quantity left out because a value of it breaks the bound the plan flags as physical (``range`` with
#: ``physical: true``) after the repairs ran out (:func:`bound_breaks`).
PHYSICAL_KIND = "physical_bound"
#: Where the kept quantities of :func:`bound_breaks` are recorded in ``needs/RESULT_CHECK.json``.
KEPT_BREAKS = "kept_bound_breaks"


@dataclass(frozen=True)
class BoundBreak:
    """A quantity with values beyond the bound the plan declares for it, when the repairs have run out: ``leave_out`` when
    one of them breaks the bound the plan flags as physical (``lo``/``hi`` are that bound), else it is kept (``lo``/``hi``
    are the bound the run was checked against). ``value`` is the one furthest beyond it, at ``setting``; ``count`` how many
    values are beyond it."""

    quantity: str
    leave_out: bool
    lo: float | None
    hi: float | None
    unit: str
    value: float
    setting: str
    count: int

    def bound_text(self) -> str:
        unit = f" {self.unit}" if self.unit else ""
        if self.lo is not None and self.hi is not None:
            return f"{self.lo:g} to {self.hi:g}{unit}"
        if self.lo is not None:
            return f"at least {self.lo:g}{unit}"
        return f"at most {self.hi:g}{unit}" if self.hi is not None else "finite"

    def value_text(self) -> str:
        more = f" (and {self.count - 1} other value(s) beyond it)" if self.count > 1 else ""
        return f"{self.value:g}" + (f" at {self.setting}" if self.setting else "") + more

    def note(self) -> str:
        what = "breaks its physical bound" if self.leave_out else "is outside the range the plan expected"
        return f"`{self.quantity}` {what} ({self.bound_text()}): {self.value_text()}"

    def as_record(self) -> dict[str, Any]:
        return {"quantity": self.quantity, "min": self.lo, "max": self.hi, "unit": self.unit, "value": self.value,
                "setting": self.setting, "count": self.count, "bound": self.bound_text(), "note": self.note()}


def _beyond(value: float, lo: float | None, hi: float | None) -> float:
    """How far ``value`` lies beyond ``[lo, hi]``: 0 inside it, and on a bound to the bound's own precision (the range
    check's rule, core/plausibility.py)."""
    from . import plausibility as _pl

    if _pl._on_bound(value, _pl.Assertion("", lo, hi)) is not None:
        return 0.0
    return max((lo - value) if lo is not None else 0.0, (value - hi) if hi is not None else 0.0, 0.0)


def _physical_range(design: Any, quantity: str) -> tuple[float | None, float | None, str] | None:
    """The bound the plan flags as physical on ``quantity`` (its metric's ``range`` with ``physical: true``):
    ``(min, max, unit)``, or ``None`` when the plan flags none."""
    protocol = design.get("protocol") if isinstance(design, dict) else None
    for m in (protocol.get("metrics") if isinstance(protocol, dict) else None) or []:
        r = m.get("range") if isinstance(m, dict) else None
        if not (isinstance(r, dict) and r.get("physical") is True and str(m.get("id") or "").strip() == quantity):
            continue
        ends = [float(r[k]) if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) else None
                for k in ("min", "max")]
        if all(e is None for e in ends) or any(e is not None and not math.isfinite(e) for e in ends):
            return None
        return ends[0], ends[1], str(m.get("physical_unit") or r.get("unit") or "")
    return None


def bound_breaks(violations: Any, design: Any) -> list[BoundBreak]:
    """What FI does with each quantity whose values the range check still finds beyond its bound once the repairs have run
    out (``violations``: :func:`core.engine._assertion_violations`). Only ``out_of_range`` findings count: a quantity that
    is missing, or that only sits on a bound, is not one. A value beyond the bound the plan flags as physical (``design``:
    the design in force, its metrics' ``range`` with ``physical: true``) cannot be a result, so the quantity is left out.
    Any other bound is what the plan expected, and in the stored studies it was wrong more often than the value: the
    quantity is kept and marked where it is printed. One entry per quantity, in the order of the findings. No model is
    asked."""
    by_quantity: dict[str, list[Any]] = {}
    for v in violations or []:
        if getattr(v, "kind", "") != "out_of_range" or not isinstance(getattr(v, "value", None), (int, float)):
            continue
        quantity = str(v.assertion.path).rsplit(".", 1)[-1].strip()
        if quantity:
            by_quantity.setdefault(quantity, []).append(v)
    out: list[BoundBreak] = []
    for quantity, found in by_quantity.items():
        physical = _physical_range(design, quantity)
        broken = [(v, _beyond(float(v.value), physical[0], physical[1])) for v in found] if physical else []
        broken = [(v, d) for v, d in broken if d > 0]
        if broken:
            lo, hi, unit = physical  # type: ignore[misc]
            rows = broken
        else:
            a = found[0].assertion
            lo, hi, unit = a.min, a.max, a.unit
            rows = [(v, _beyond(float(v.value), v.assertion.min, v.assertion.max)) for v in found]
        worst = max(rows, key=lambda r: r[1])[0]
        path = str(worst.path)
        setting = path[: -len(quantity) - 1] if path.endswith("." + quantity) else ("" if path == quantity else path)
        out.append(BoundBreak(quantity, bool(broken), lo, hi, unit, float(worst.value), setting[:300], len(rows)))
    return out


def figures_of_values(quest_root: Path | str, keys: set[str] | list[str], result_json: Any, derived: Any = None,
                      protocol: Any = None) -> list[str]:
    """The saved figures (file names in ``figures/``) with a line whose drawn numbers are those of a left-out result of
    ``keys``, by FI's record of what each figure draws (``.fi/figure_records/<stem>.seed0.json``): every number of the line
    is one of that result's, and at least one is held by no result that stays and is no number of the plan (``protocol``: a
    setting along an axis, a limit). This needs no declaration of what the figure shows, so it also reads a figure the
    study's own code drew. A line that repeats one number is not read: one equal number is no evidence."""
    root = Path(quest_root)
    folder, records = root / "figures", root / ".fi" / "figure_records"
    if not keys or not records.is_dir() or not folder.is_dir():
        return []
    held, kept = _numbers_by_key(result_json, {str(k) for k in keys}, derived)
    kept |= _numbers_by_key(protocol, set())[1]
    stems: set[str] = set()
    for path in records.glob("*.seed0.json"):
        panels = _read_json(path).get("axes")
        for line in (x for p in (panels if isinstance(panels, list) else []) if isinstance(p, dict) for x in p.get("lines") or []):
            for side in ("x", "y"):
                drawn = {float(v) for v in (line.get(side) or []) if isinstance(v, (int, float)) and not isinstance(v, bool)}
                if len(drawn) > 1 and any(drawn <= set(vals) and drawn - kept for vals in held.values()):
                    stems.add(path.name[: -len(".seed0.json")])
    return sorted(f.name for f in folder.iterdir() if f.is_file() and f.stem in stems and f.suffix.lower() != ".json")


def figures_of_printed(quest_root: Path | str, places: list[Any], protocol: dict[str, Any] | None) -> list[str]:
    """The saved figures (file names in ``figures/``) that draw a number of the analysis script the trials contradict
    (``places``: :func:`core.reported_settings.printed_places`), by FI's record of what each figure draws. A panel shows such a
    result when an axis carries the plan's own label (or name) of it and of no other result, or when a line of it runs over the
    values of a setting and has at each of them what the script printed there (at one value of the other settings, or averaged
    over them), one of them contradicted, and no result that stands has the same line."""
    from . import reported_settings as _rs
    from .run_manifest import freeze

    root = Path(quest_root)
    folder, records = root / "figures", root / ".fi" / "figure_records"
    wrong = {q.result for q in places if q.verdict == _rs.WRONG}
    if not wrong or not records.is_dir() or not folder.is_dir():
        return []
    protocol = protocol if isinstance(protocol, dict) else {}
    given = protocol.get("labels") if isinstance(protocol.get("labels"), dict) else {}
    of_label: dict[str, set[str]] = {}
    for m in protocol.get("metrics") or []:
        if isinstance(m, dict) and m.get("id"):
            for label in (m["id"], m.get("label"), given.get(m["id"])):
                if isinstance(label, str) and label.strip():
                    of_label.setdefault(" ".join(label.split()), set()).add(str(m["id"]))
    labels = {label for label, ids in of_label.items() if len(ids) == 1 and ids <= wrong}
    # per result and setting: what is printed at each of its values, by the values of the other settings
    curves: dict[tuple[str, str], dict[Any, list[tuple[float, bool]]]] = {}
    pools: dict[tuple[str, str], dict[float, list[tuple[float, bool]]]] = {}
    for q in places:
        for axis, x in q.settings:
            if _rs._is_number(x):
                rest = frozenset((a, freeze(v)) for a, v in q.settings if a != axis)
                point = (q.printed, q.verdict == _rs.WRONG)
                curves.setdefault((q.result, axis), {}).setdefault(rest, {})[float(x)] = point  # type: ignore[index]
                pools.setdefault((q.result, axis), {}).setdefault(float(x), []).append(point)

    def drawn(line: dict[str, Any]) -> set[str]:
        """The results whose printed numbers the line draws; ``""`` among them when a result that stands gives it too."""
        points = [(float(x), float(y)) for x, y in zip(line.get("x") or [], line.get("y") or []) if _rs._is_number(x) and _rs._is_number(y)]
        out: set[str] = set()
        for (name, axis), by_rest in curves.items() if points else ():
            pool = {x: (sum(v for v, _w in ps) / len(ps), any(w for _v, w in ps)) for x, ps in pools[(name, axis)].items()}
            for curve in [*by_rest.values(), pool]:
                at = [curve.get(x) for x, _y in points]  # type: ignore[attr-defined]
                if all(p is not None and any(_rs.same(y, p[0] * unit) for unit in (1.0, 100.0)) for p, (_x, y) in zip(at, points)):
                    out.add(name if any(p[1] for p in at) else "")
        return out

    stems: set[str] = set()
    for path in records.glob("*.seed0.json"):
        panels = _read_json(path).get("axes")
        for p in (x for x in (panels if isinstance(panels, list) else []) if isinstance(x, dict)):
            shown = {" ".join(str(p.get(k) or "").split()) for k in ("xlabel", "ylabel")}
            lines = [drawn(x) for x in p.get("lines") or [] if isinstance(x, dict)]
            if shown & labels or any(names and "" not in names for names in lines):
                stems.add(path.name[: -len(".seed0.json")])
    return sorted(f.name for f in folder.iterdir() if f.is_file() and f.stem in stems and f.suffix.lower() != ".json")


def figures_on_axis(quest_root: Path | str, quantities: set[str] | list[str]) -> list[str]:
    """The saved figures (file names in ``figures/``) that draw one of ``quantities`` on an axis or as a series, by FI's
    record of each drawing call (``.fi/figure_records/<stem>.calls.json``: a panel's ``x.id``, ``y.what`` and series
    ids). A y axis several results share counts for each of them, and so does the result each series records it draws
    (``what``), and so does a reference line (``refs``: the result a line read from the table is drawn at, ``at``, or the
    plan's reference id). Only what FI tied to the quantity counts: an axis or a series the record calls ``neutral`` (FI could not check
    that it draws that quantity, core/frame_figure.py) does not. A figure with no such record is not listed."""
    root, wanted = Path(quest_root), {str(q) for q in quantities}
    folder, records = root / "figures", root / ".fi" / "figure_records"
    if not wanted or not records.is_dir() or not folder.is_dir():
        return []
    stems: set[str] = set()
    for path in records.glob("*.calls.json"):
        panels = _read_json(path).get("panels")
        for p in panels if isinstance(panels, list) else []:
            if not isinstance(p, dict):
                continue
            x, y = p.get("x") if isinstance(p.get("x"), dict) else {}, p.get("y") if isinstance(p.get("y"), dict) else {}
            series = [s for s in p.get("series") or [] if isinstance(s, dict) and not s.get("neutral")]
            # A y axis two results share is recorded as their ids joined by " / " (core/frame_figure.py _set_y), split the
            # same way; each series also keeps the result it draws (`what`). "other" is FI's word for a y it could not tie.
            named = {str(x.get("id") or "") if not x.get("neutral") else "",
                     *(str(y.get("what") or "").split(" / ") if not y.get("neutral") else ()),
                     *(str(s.get("id") or "") for s in series), *(str(s.get("what") or "") for s in series),
                     # a reference line: the result a line read from the table is drawn at, or the plan's reference id
                     *(str(r.get("at") or "") if r.get("source") == "table" else str(r.get("id") or "")
                       for r in p.get("refs") or [] if isinstance(r, dict))} - {"", "other"}
            if named & wanted:
                stems.add(path.name[: -len(".calls.json")])
    return sorted(f.name for f in folder.iterdir() if f.is_file() and f.stem in stems and f.suffix.lower() != ".json")


def marked_quantities(quest_root: Path | str) -> dict[str, dict[str, Any]]:
    """Every quantity FI holds a qualification for: the ones kept although they break a range the plan expected
    (:func:`kept_bound_breaks`), the ones an equation FI could not confirm may reach
    (:func:`core.equation_tests.unconfirmed_marks`) and the ones a run with fewer runs than the plan's minimum gave
    (:func:`fewer_runs_marks`). Nothing is printed beside a value for them: the quality report lists them, and the
    paper's closing sentence (core/quality_pointer.py) names the first two kinds."""
    from . import equation_tests as _equation_tests

    return {**fewer_runs_marks(quest_root), **_equation_tests.unconfirmed_marks(quest_root), **kept_bound_breaks(quest_root)}


def _reaches_trials(ident: str, record: dict[str, Any], trial_ids: set[str], seen: set[str] | None = None) -> bool:
    """Whether the derived result ``ident`` rests on a value a trial returns, by FI's own record of the analysis
    (``derived.json``, core/analysis_frame.py): a formula's ``inputs`` (the results and derived quantities it read), a
    body's ``asked`` (every name its call asked the record for), followed through the derived quantities they name. A
    result with no such record (no record, a record of a run that did not finish, no list of what it read) is unclear and
    counts as resting on the trials: nothing is left unmarked on a guess."""
    seen = set() if seen is None else seen
    rec = record.get(ident)
    if ident in seen or not isinstance(rec, dict):
        return ident not in seen  # no record of it: unclear, marked
    seen.add(ident)
    if rec.get("by") == "formula":
        read = rec.get("inputs") if rec.get("status") == "ok" else None
    else:
        read = rec.get("asked")
    if not isinstance(read, list):
        return True
    for name in (str(n) for n in read):
        if name in trial_ids:
            return True
        if name in record and name != ident and _reaches_trials(name, record, trial_ids, seen):
            return True
    return False


def fewer_runs_marks(quest_root: Path | str) -> dict[str, dict[str, Any]]:
    """``{quantity: {"quantity", "note"}}`` for each result of the plan when FI ran fewer runs per setting than the plan's own
    minimum because the minimum did not fit the time allowed (``reduced.marked_unconfirmed`` of ``.fi/run_estimate.json``,
    core/run_checks.py): every direct trial result, and each derived result whose recorded inputs reach one
    (:func:`_reaches_trials`; unclear = marked). Never a quantity FI left out."""
    from . import frozen_protocol as _frozen
    from . import plan as _plan
    from . import run_estimate as _estimate

    reduced = _estimate.read_record(Path(quest_root)).get("reduced")
    if not isinstance(reduced, dict) or not reduced.get("marked_unconfirmed"):
        return {}
    protocol = _frozen.protocol_of(Path(quest_root))
    if protocol is None:
        design = _plan.load_design(Path(quest_root))[0]
        protocol = design.get("protocol") if isinstance(design, dict) else None
    protocol = protocol if isinstance(protocol, dict) else {}
    from . import analysis_frame as _analysis
    from . import contract as _contract

    record = _analysis.read_record(Path(quest_root)).get("derived")
    record = record if isinstance(record, dict) else {}
    trial_ids = {str(m["id"]).strip() for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("id")}
    roles = _contract.raw_roles(protocol)
    ids: list[str] = []
    for key in ("metrics", "derived"):
        for m in protocol.get(key) or []:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            ident = str(m["id"]).strip()
            role = roles.get(str(m["id"]), "result") if key == "metrics" else str(m.get("role") or "result")
            if role in ("result", "physical_bound"):  # both are measured: a probability may sit on 0 or 1
                if key == "metrics" or _reaches_trials(ident, record, trial_ids):
                    ids.append(ident)
    gone = set(left_out_by_record(quest_root))
    to = (reduced.get("to") or {}).get("runs_per_setting") if isinstance(reduced.get("to"), dict) else None
    note = f"the run has {to} runs per setting, fewer than the plan's minimum" if to else "the run has fewer runs per setting than the plan's minimum"
    return {q: {"quantity": q, "note": note} for q in dict.fromkeys(ids) if q not in gone}


def kept_bound_breaks(quest_root: Path | str) -> dict[str, dict[str, Any]]:
    """The quantities whose values break a bound the plan only expected and that FI kept (``kept_bound_breaks`` of
    ``needs/RESULT_CHECK.json``, :meth:`ResultChecksMixin._record_bound_breaks`), each with its record; never one FI left
    out. The paper's marks (core/paper_values.py), its tables of every setting and QUALITY.md read it."""
    record = _read_json(Path(quest_root) / "needs" / RECORD)
    gone = set(left_out_by_record(quest_root))
    return {str(r["quantity"]): r for r in record.get(KEPT_BREAKS) or []
            if isinstance(r, dict) and r.get("quantity") and str(r["quantity"]) not in gone}


def _derived_numbers(derived: Any) -> dict[str, list[float]]:
    """``{id: its numbers}`` for each quantity FI's record of its analysis (``data/results/derived.json``) worked out: its value
    for each setting and its one value for the study. These live nowhere else: the printed results do not hold them."""
    items = derived.get("derived") if isinstance(derived, dict) and isinstance(derived.get("derived"), dict) else {}
    out: dict[str, list[float]] = {}
    for ident, item in items.items():
        if not isinstance(item, dict) or item.get("status") != "ok":
            continue
        by_setting = item.get("by_setting") if isinstance(item.get("by_setting"), dict) else {}
        for v in [*by_setting.values(), item.get("value")]:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(float(v)) != float("inf"):
                out.setdefault(str(ident), []).append(float(v))
    return out


def _values_left_out(result_json: Any, keys: set[str], derived: Any = None) -> dict[str, list[float]]:
    """``{key: its numbers}`` for each left-out key of ``result_json`` (at any depth), without a number that a quantity that
    stays also holds: the paper is checked for quoting the first, and a value both hold is not one that can be told apart.
    ``derived``: FI's record of its analysis; a left-out quantity that only that record holds (worked out by
    ``derive_<id>``, never printed) has its numbers listed from it too, or the check of the paper would have nothing to
    look for."""
    out, kept = _numbers_by_key(result_json, keys, derived)
    return {k: sorted({v for v in vals if v not in kept}) for k, vals in out.items() if any(v not in kept for v in vals)}


def _numbers_by_key(result_json: Any, keys: set[str], derived: Any = None) -> tuple[dict[str, list[float]], set[float]]:
    """``({key: every number it holds} for each of keys, the numbers held under any other name)`` of ``result_json`` (at any
    depth) and of FI's record of its analysis (``derived``)."""
    out: dict[str, list[float]] = {}
    kept: set[float] = set()
    for ident, vals in _derived_numbers(derived).items():
        if ident in keys:
            out.setdefault(ident, []).extend(vals)
        else:
            kept.update(vals)

    def walk(node: Any, inside: str | None) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, inside or (str(k) if str(k) in keys else None))
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v, inside)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            if inside is not None:
                out.setdefault(inside, []).append(float(node))
            else:
                kept.add(float(node))

    walk(result_json, None)
    return out, kept


class ResultChecksMixin:
    """Methods of :class:`core.engine.Engine`; see the module docstring."""

    def _result_findings(self, state: Any, result_json: Any) -> list[Found]:
        """What the checks of this module find in the run's results. A check that cannot be made finds nothing."""
        found: list[Found] = []
        cells = _reported.read_record(self.quest_root)  # type: ignore[attr-defined]
        try:
            mismatches = _reported.problems(cells, _reported.reported_of(self.quest_root, result_json))  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 -- a check that cannot be made flags nothing
            self._log.warning("[execute] could not compare the reported settings with the run (%r)", exc)  # type: ignore[attr-defined]
            mismatches = []
        if mismatches:
            found.append(Found("reported_settings", ANALYSIS, _reported.directive(mismatches, cells),
                               _reported.plain_note(mismatches), _reported.writer_note(mismatches),
                               keys=_reported.keys_to_leave_out(mismatches)))
        try:
            found.extend(self._printed_value_findings(state, result_json))
        except Exception as exc:  # noqa: BLE001 -- a check that cannot be made flags nothing
            self._log.warning("[execute] could not compare the printed numbers with FI's record of the trials (%r)", exc)  # type: ignore[attr-defined]
        try:
            found.extend(self._degenerate_findings(state, result_json, cells))
        except Exception as exc:  # noqa: BLE001 -- a check that cannot be made flags nothing
            self._log.warning("[execute] could not check the run's results for empty figures and constants (%r)", exc)  # type: ignore[attr-defined]
        try:
            found.extend(self._coverage_recount_findings(state, result_json))
        except Exception as exc:  # noqa: BLE001 -- a check that cannot be made flags nothing
            self._log.warning("[execute] could not recount the coverages the analysis reports (%r)", exc)  # type: ignore[attr-defined]
        try:
            found.extend(self._undrawn_figure_findings(state))
        except Exception as exc:  # noqa: BLE001 -- a check that cannot be made flags nothing
            self._log.warning("[execute] could not compare the figures drawn with the plan's (%r)", exc)  # type: ignore[attr-defined]
        return found

    def _printed_value_findings(self, state: Any, result_json: Any) -> list[Found]:
        """The numbers printed under a declared result's name that the trials of that setting cannot give
        (:func:`core.reported_settings.printed_places`): sent back to the analysis. When the repairs do not settle it, FI's own
        values take their place in the results, and the figures that draw them are taken out."""
        try:
            record = json.loads((self.quest_root / "raw" / "trials.json").read_text(encoding="utf-8"))  # type: ignore[attr-defined]
        except (OSError, ValueError):
            return []
        protocol = self._protocol_block(state)  # type: ignore[attr-defined]
        places = _reported.printed_places(record, protocol, result_json)
        wrong = [q for q in places if q.verdict == _reported.WRONG]
        if not wrong:
            return []
        figures = figures_of_printed(self.quest_root, places, protocol)  # type: ignore[attr-defined]
        note = f"the analysis prints numbers the trials contradict ({_reported.value_note(wrong)})"
        return [Found(VALUE_KIND, ANALYSIS, _reported.value_directive(wrong), note, _reported.value_writer_note(wrong, figures),
                      figures=figures, recorded=_reported.replacements(places))]

    def _with_recorded_values(self, result_json: Any, state: Any) -> Any:
        """``result_json`` with FI's own values where the analysis script printed others (:func:`recorded_instead`)."""
        replaced = recorded_instead(self.quest_root)  # type: ignore[attr-defined]
        if not replaced:
            return result_json
        metrics = (self._protocol_block(state) or {}).get("metrics") or []  # type: ignore[attr-defined]
        return _reported.with_recorded(result_json, replaced, [m["id"] for m in metrics if isinstance(m, dict) and m.get("id")])

    def _undrawn_figure_findings(self, state: Any) -> list[Found]:
        """The run saved figures, but not every one the plan names (an analysis that prints a figure's error and goes on ends
        like a good run): sent back to the analysis. A plan's figure is matched by its file name, in any format; one the plan
        gives no file name for, or was said not to be drawable, is not judged, and nothing is said when as many figures the
        plan does not name were saved (the missing one under another name). Where FI writes the analysis it has its own
        record of each figure."""
        saved = {Path(n).stem.lower() for n in self._saved_figures()}
        if not saved or self._analysis_on():  # type: ignore[attr-defined]
            return []
        from . import engine as _e

        design = state.get("design") or {}
        protocol = design.get("protocol") if isinstance(design.get("protocol"), dict) else {}
        planned = protocol["figures"] if "figures" in protocol else design.get("figures_planned")
        said = protocol.get("figure_declarations") if isinstance(protocol.get("figure_declarations"), dict) else {}
        names = [n for n in dict.fromkeys(figure_file(f) for f in (planned if isinstance(planned, list) else []) if str(f).strip())
                 if Path(n).suffix.lower() in _e._FIGURE_SUFFIXES
                 and not (isinstance(said.get(n), dict) and said[n].get("drop") is True)]
        gone = [n for n in names if Path(n).stem.lower() not in saved]
        if len(gone) <= len(saved - {Path(n).stem.lower() for n in names}):
            return []
        listed = ", ".join(f"`{n}`" for n in gone[:6])
        one = len(gone) == 1
        note = f"the plan has the figure{'' if one else 's'} {listed} and the run did not save {'it' if one else 'them'}"
        directive = (f"FI looked at what the run produced: {note}. What the run printed about {'it' if one else 'them'}, if "
                     "anything, is in its output. Find out why, and draw each from the saved results under that file name; an "
                     "error while a figure is drawn has to end the run, not be printed and passed over. Change nothing else.")
        say = (f"{note[0].upper()}{note[1:]}. Do not describe or cite {'it' if one else 'them'}: say plainly, in the discussion, "
               f"that {'this figure was' if one else 'these figures were'} not drawn.")
        return [Found("figure_not_drawn", ANALYSIS, directive, note, say)]

    def _coverage_recount_findings(self, state: Any, result_json: Any) -> list[Found]:
        """A coverage of a declared known value that the analysis reports and FI, counting the same trials against the
        plan's true value, does not get (:func:`core.trial_checks.reported_coverage_mismatches`): sent back to the analysis."""
        from . import trial_checks as _trial_checks

        protocol = self._protocol_block(state)  # type: ignore[attr-defined]
        cells = _trial_checks.read_cells(self.quest_root)  # type: ignore[attr-defined]
        wrong = _trial_checks.reported_coverage_mismatches(
            cells, protocol, result_json, _trial_checks.read_thresholds(self.quest_root) or None)  # type: ignore[attr-defined]
        if not wrong:
            return []
        shown = "; ".join(f"`{w['id']}` at {w['where']}: reported {w['reported']:.4g}, FI counts {w['fi']:.4g} of "
                          f"{w['n']} trials" for w in wrong[:4])
        directive = ("FI counted, from the trials themselves, how often each trial's interval covers the true value the plan "
                     f"declares, and the analysis reports other coverages: {shown}. Compute each coverage as the share of "
                     "the trials whose interval (the two ends run_trial returns, or the estimate plus and minus the critical "
                     "value of the declared level times its standard error) contains the plan's true value, and change "
                     "nothing else.")
        note = f"the coverage the analysis reports is not FI's count of the same trials ({shown})"
        say = (f"The analysis reported coverages FI's own count of the trials does not give ({shown}); those numbers are "
               "left out: do not report them.")
        ids = sorted({w["id"] for w in wrong})
        return [Found("coverage_recount", ANALYSIS, directive, note, say, keys=ids, quantity=ids[0])]

    def _result_copy_findings(self) -> list[Found]:
        """A declared result that is the same number as an earlier declared one in every trial (FI's own comparison of the
        trials, :func:`core.flat_output.copied_results`): it is not reported as a quantity of its own, whatever the plan says it
        is (a half-width or an error written as a copy of the value). It is reported once, under the first. Nothing is repaired
        or stopped: the numbers stand under the first name, and the paper says the second was the same number."""
        from . import flat_output as _flat

        found: list[Found] = []
        for copy, (first, trials) in sorted(_flat.read_copies(self.quest_root).items()):  # type: ignore[attr-defined]
            note = f"`{copy}` was the same number as `{first}` in every one of {trials} trials"
            say = (f"{note[0].upper()}{note[1:]}, so it is not a second result: FI took `{copy}` out of the results. Do NOT "
                   f"report it as a quantity of its own or under its declared meaning; its numbers are those of `{first}`. "
                   f"Say plainly, in the discussion, that the study returned `{copy}` as a copy of `{first}` and reports it "
                   "once.")
            found.append(Found(COPY_KIND, ANALYSIS, "", note, say, keys=[copy], quantity=copy))
        return found

    def _saved_figures(self) -> list[str]:
        from . import engine as _e

        folder = self.quest_root / "figures"  # type: ignore[attr-defined]
        found = sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _e._FIGURE_SUFFIXES) if folder.is_dir() else []
        return _setup_flow.without(self.quest_root, found)  # type: ignore[attr-defined]  # FI's set-up figure is no result

    def _no_figures_standing(self, state: Any) -> list[Found]:
        try:
            return self._no_figures_findings(state)
        except Exception as exc:  # noqa: BLE001 -- a check that cannot be made flags nothing
            self._log.warning("[execute] could not check whether the planned figures were drawn (%r)", exc)  # type: ignore[attr-defined]
            return []

    def _no_figures_findings(self, state: Any) -> list[Found]:
        """The plan has figures and the run, which finished, saved none: nothing was drawn, so the paper has no figure. Not
        sent back (the results stand); the writer is told, and the paper says so."""
        planned = (state.get("design") or {}).get("figures_planned")
        names = [figure_file(f) for f in planned if str(f).strip()] if isinstance(planned, list) else []
        if not names or self._saved_figures():
            return []
        listed = ", ".join(f"`{n}`" for n in names[:6])
        directive = (f"FI looked at what the run produced: the plan has figures ({listed}) and the run saved none. Draw each from "
                     "the saved results and save it to the figures folder. If there is nothing valid to draw because the results "
                     "are not valid, find out why and fix that first. Change nothing else.")
        note = f"the plan has figures ({listed}) and the run saved none"
        say = (f"{note[0].upper()}{note[1:]}, so the paper has no figure. Do not describe, cite or caption a figure, and do not "
               "write \"as shown in Figure N\": say plainly, in the discussion, that no figure was drawn.")
        return [Found("no_figures", ANALYSIS, directive, note, say)]

    def _figure_gap_findings(self, dropped: set[str]) -> list[Found]:
        """Where a figure that stays has no point at a setting (:func:`core.degenerate_results.figure_gaps`): not repaired and
        nothing is left out, the writer is told which settings the figure does not show."""
        try:
            gaps = [g for g in _degenerate.figure_gaps(self.fi_dir / "figure_records", self._saved_figures())  # type: ignore[attr-defined]
                    if g.figure not in dropped]
        except Exception as exc:  # noqa: BLE001 -- a check that cannot be made flags nothing
            self._log.warning("[execute] could not check the figures for settings they do not show (%r)", exc)  # type: ignore[attr-defined]
            return []
        if not gaps:
            return []
        return [Found("figure_gaps", ANALYSIS, "", "a figure has no point at some settings (" + "; ".join(g.says() for g in gaps[:3]) + ")",
                      _degenerate.gap_note(gaps))]

    def _code_reader_findings(self, result_json: Any) -> list[Found]:
        """The quantities the plan names that the code computes differently (a second model's finding on the version that ran,
        left standing by the repairs) and that the run's results hold under a name that begins with the plan's. They are kept
        as a claim (``claimed``): the keys stay in the results until FI's rerun of the finding at the evidence gate
        (``_measure_reader_findings``) shows a number moves, and are left out then. A finding about a quantity the
        results do not hold has nothing to leave out (the writer's note about requirements not met covers it)."""
        try:
            differing = _code_review.differing_quantities(self.quest_root, self.quest_root / "code")  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 -- a check that cannot be made flags nothing
            self._log.warning("[execute] could not read the code reader's findings against the results (%r)", exc)  # type: ignore[attr-defined]
            return []
        found: list[Found] = []
        issues = _code_review.load(self.quest_root).get("issues") or {}  # type: ignore[attr-defined]
        never_run = _code_reach.never_run_in(self.quest_root)  # type: ignore[attr-defined]
        twice = _code_review.plan_defined_twice(self.quest_root)  # type: ignore[attr-defined]
        for q in differing:
            # Only "computed differently": a quantity called missing that the results hold is one the reader got wrong
            # (:func:`core.code_review.resolve_headline` says so for the headline; the writer's note covers the rest).
            if q["status"] != _code_review.DIFFERENT:
                continue
            # Not taken out when FI's own record contradicts the reader: a test written to show the fault passed on the code
            # (it was not shown), or the function it names is never run (core/code_reach.py). A finding no test was written
            # for still takes the quantity out: a real paper reported standard deviations under the plan's name for mean
            # absolute errors, and its reader, never tested, was right.
            issue = issues.get(q.get("fid")) if isinstance(issues, dict) else None
            if (isinstance(issue, dict) and issue.get("demonstrated") is False) or never_run(q.get("file_rel"), q.get("function")):
                continue
            # A name the plan defines two ways, or a finding marked as one about the plan, is not left out by the reader's word
            # alone but not kept by that mark either (the mark is a model's judgement): the value stays only when FI holds a
            # check it measured itself, that passed, and that reads this quantity.
            contested = ("twice" if _code_review.is_defined_twice(q["name"], twice) else
                         "plan_problem" if isinstance(issue, dict) and (issue.get("plan_conflict")
                                                                       or issue.get("outcome") == _code_findings.PLAN_PROBLEM) else "")
            if contested and _code_review.passing_checks(self.quest_root, q["name"]):  # type: ignore[attr-defined]
                continue
            keys = sorted(_code_review.named_in_results(q["name"], result_json))
            if not keys:
                continue
            what = "computed differently from the plan"
            why = q["note"].rstrip(".") or what
            if contested:
                why += ("; the plan defines it in two ways" if contested == "twice" else "; the finding is marked as one about the plan")
                why += ", and FI holds no passing check of its value"
            note = f"the plan's {q['kind']} `{q['name']}` is {what} in the code ({why})"
            # A second model's word alone never keeps a result out of the analysis (core/run_checks.py would strip it from the
            # input of derive.py): the evidence gate decides after a test shows the claim and a rerun moves a number
            # (engine._measure_reader_findings, _keep_measured). Until then the claim is recorded with its keys, which stay in.
            say = (f"A second model compared the code with the plan and found that `{q['name']}` is {what} ({why}). No test of "
                   f"FI's has shown it yet, so {', '.join('`' + k + '`' for k in keys[:6])} stays in the results for now.")
            found.append(Found("code_reader", ANALYSIS, "", note, say, quantity=q["name"], contested=contested, claimed=keys))
        return found

    def _degenerate_findings(self, state: Any, result_json: Any, cells: list[dict[str, Any]]) -> list[Found]:
        from . import engine as _e

        reported: set[str] = set()
        for _where, value in _reported.reported_of(self.quest_root, result_json):  # type: ignore[attr-defined]
            reported |= _degenerate.keys_in(value)
        folder = self.quest_root / "figures"  # type: ignore[attr-defined]
        figures = sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _e._FIGURE_SUFFIXES) if folder.is_dir() else []
        figures = _setup_flow.without(self.quest_root, figures)  # type: ignore[attr-defined]
        drawn = _degenerate.figure_problems(self.fi_dir / "figure_records", figures)  # type: ignore[attr-defined]
        protocol = self._protocol_block(state)  # type: ignore[attr-defined]
        found = _degenerate.quantity_problems(
            cells, reported, self._typed_result_exempt(state) | _degenerate.expected_constants(protocol, state.get("design")),  # type: ignore[attr-defined]
            protocol)
        quantities, kept = _degenerate.split_flat(found, protocol)
        self._result_kept = [_degenerate.kept_note(kept)] if kept else []
        if checking := [_degenerate.kept_says(q) for q in kept if q.kind == "checking"]:
            self._log.warning(  # type: ignore[attr-defined]
                "[execute] %s: the plan keeps this only to check the study and never reports it, so no reported number is wrong "
                "for it: the run is not sent back for it, and the paper is told not to use it as evidence", "; ".join(checking))
        if not (drawn or quantities):
            return []
        return [Found("degenerate_results", SIMULATION if quantities else ANALYSIS, _degenerate.directive(drawn, quantities),
                      _degenerate.plain_note(drawn, quantities), _degenerate.writer_note(drawn, quantities),
                      keys=[q.name for q in quantities], figures=sorted({p.figure for p in drawn}))]

    def _drop_figures(self, names: list[str], reasons: dict[str, str] | None = None) -> None:
        """Take exactly the named figure files out of ``figures/``; a figure's record (shared by its formats) goes with the last
        of them. The figure's entry in FI's record of the run (derived.json) is then ``dropped`` with its reason (``reasons``:
        figure file name -> why), so no reader takes it for a figure that was drawn."""
        folder = self.quest_root / "figures"  # type: ignore[attr-defined]
        gone: list[str] = []
        for name in names:
            stem = Path(name).stem
            targets = [folder / Path(name).name]
            others = [p for p in (folder.iterdir() if folder.is_dir() else [])
                      if p.is_file() and p.stem == stem and p.name != Path(name).name and p.suffix.lower() != ".json"]
            if not others:
                gone.append(name)
                targets += [folder / f"{stem}.json", self.fi_dir / "figure_records" / f"{stem}.json",  # type: ignore[attr-defined]
                            self.fi_dir / "figure_records" / f"{stem}.seed0.json"]  # type: ignore[attr-defined]
                # Its paper copy goes too: paper.pdf would otherwise show the figure through it.
                from .plot_style import remove_paper_copies

                remove_paper_copies(folder, name)
            for target in targets:
                try:
                    target.unlink(missing_ok=True)
                except OSError as exc:
                    self._log.warning("[execute] could not remove %s (%r)", target.name, exc)  # type: ignore[attr-defined]
        _mark_dropped_figures(self.quest_root, gone, reasons or {}, self._log)  # type: ignore[attr-defined]

    def _result_counter(self, state: Any) -> int:
        record = _read_json(self.fi_dir / _COUNTER)  # type: ignore[attr-defined]
        iteration = int(state.get("iteration", 0) or 0)
        return int(record.get("used") or 0) if record.get("iteration") == iteration else 0

    def _save_result_counter(self, state: Any, used: int) -> None:
        try:
            self.fi_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[attr-defined]
            (self.fi_dir / _COUNTER).write_text(  # type: ignore[attr-defined]
                json.dumps({"iteration": int(state.get("iteration", 0) or 0), "used": used}), encoding="utf-8")
        except OSError:
            pass

    def _result_check_gave_up(self, state: Any, history: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        """When the repair gives up (or writes no code) on a run this check sent back: the run's results are not lost
        with it. The finished run FI kept is put back (core/kept_run.py); with none kept the same code runs once more with
        this check's repairs counted as spent. Either way its results stand and what
        is still wrong is left out and said (:meth:`_leave_out_results`), as when the repairs run out. A reading of the
        results never ends a quest with nothing to write up. ``None`` when the last run was not sent back by this check."""
        if not (state.get("exec_result") or {}).get("result_check_sent_back"):
            return None
        self._save_result_counter(state, REPAIRS)
        ended = self._repairs_end_here(state, "no repair of what the results check found", history)  # type: ignore[attr-defined]
        if ended is not None:
            return ended
        self._log.warning(  # type: ignore[attr-defined]
            "[execute_reflect] no repair of what the results check found; the run is made once more and what is "
            "still wrong is left out of the results, as when its repairs run out")
        patch: dict[str, Any] = {
            "exec_patch_pending": True,
            "exec_reflect_iter": int(state.get("exec_reflect_iter") or 0) + 1,  # the repair asked counts, so this is bounded
        }
        if history is not None:
            patch["exec_reflect_history"] = history  # the repair's own reason for giving up, kept
        return patch

    async def _results_match_run(self, state: Any, result: Any, failed_script: str | None, split: bool, *,
                                 finish_first: bool = False) -> tuple[Any, str | None]:
        """After a run that finished: send the results back like a failed run when they do not match what ran (at most
        :data:`REPAIRS` times, and while the quest has repairs left), else leave out what is still wrong and say so.
        ``(the result to go on with, the script to repair)``. ``finish_first`` (the run step): a run that is sent back is
        finished and kept first, to stand if the repaired run gives no results (core/kept_run.py), so its figures are still
        there and ``_sent_back`` holds what :meth:`_leave_out_results` is to leave out of it."""
        from . import engine as _e
        from . import split_run as _split_run

        record_path = self.quest_root / "needs" / RECORD  # type: ignore[attr-defined]
        record_path.unlink(missing_ok=True)  # an earlier pass's record is not this run's
        self._analysis_sendback_body = ""  # the function of derive.py this run is sent back to, when FI wrote the analysis
        self._sent_back: tuple[Any, ...] | None = None
        if not self._run_produced(result):  # type: ignore[attr-defined]
            return result, failed_script
        result_json = _e._extract_result_json(result.stdout or "")
        self._result_kept = []
        # Off the event loop: the comparison reads every trial value, and with --fleet a blocked loop stalls the other quests.
        found = (await asyncio.to_thread(self._result_findings, state, result_json)
                 if getattr(self, "_trial_mode", False) else [])
        # What a second model found the code computes otherwise cannot be repaired here (its repairs were spent before the run).
        # A run that drew none of the planned figures still has its results: they stand, and the writer is told there is
        # no figure. Sent back like a failed run, a repair that gave up would have thrown the results away and stopped the
        # quest with nothing to write up (a false stop).
        standing = self._standing_findings(state, result_json, [])
        if not found and not standing:
            if self._result_kept:
                self._write_kept(record_path)
            return result, failed_script
        used = self._result_counter(state)
        repair_left = (int(state.get("exec_reflect_iter", 0) or 0) < self.config.engine.exec_reflect_max_iterations  # type: ignore[attr-defined]
                       and not state.get("exec_give_up_reason"))
        if (found and used < REPAIRS and repair_left and float(result.duration_s or 0.0) > 0
                and self._time_room_s() is not None):  # type: ignore[attr-defined]  # no deadline: nothing changes
            # The run just finished (not state["exec_result"], which may hold an earlier run): the repair, FI's checks after
            # it and the run again must fit in the time left, or the finished run is kept and not thrown away.
            no_fit, need_s, left_s = self._repair_would_not_fit(  # type: ignore[attr-defined]
                float(result.duration_s), analysis_only=split and not any(f.fix == SIMULATION for f in found))
            if no_fit:
                self._log.warning(  # type: ignore[attr-defined]
                    "[execute] the run is kept as it is: a repair, FI's checks and a run again would take about %.0f s, and "
                    "%.0f s are left; what the results check found is left out of the results and said", need_s, left_s)
                repair_left = False
        body = ""
        if found and split and not any(f.fix == SIMULATION for f in found) and self._analysis_on():  # type: ignore[attr-defined]
            # FI wrote the analysis (core/analysis_frame.py): what is flagged goes to the function of derive.py FI's record
            # says made it (the figure, the derived quantity). What FI's own lines made has no function of the study's to
            # repair it: a fault of FI's, left out of the results and said, never a stop.
            body = self._fis_body_of(found)
            if not body:
                self._log.warning(  # type: ignore[attr-defined]
                    "[execute] the results check found %s in what FI's own analysis made, not a function of the study's: "
                    "a fault of FI's, left out of the results and said", "; ".join(f.note for f in found))
                repair_left = False
        if found and used < REPAIRS and repair_left:
            self._save_result_counter(state, used + 1)
            self._log.warning(  # type: ignore[attr-defined]
                "[execute] the results do not match what ran (%s); sending the %s back (%d of %d)",
                "; ".join(f.note for f in found), "simulation" if any(f.fix == SIMULATION for f in found) else "analysis",
                used + 1, REPAIRS)
            to_fix = (_split_run.SIMULATE_NAME if any(f.fix == SIMULATION for f in found) else _split_run.ANALYSIS_NAME) if split else None
            if body:
                from . import analysis_frame as _analysis

                to_fix, self._analysis_sendback_body = _analysis.DERIVE_FILE, body
            kept = "\n".join(line for line in (result.stdout or "").splitlines() if not line.startswith("RESULT_JSON:"))
            why = "\n\n".join(f.directive for f in found[:2])
            result = _e.ExecutionResult(1, kept, (result.stderr or "") + "\n[FI] " + why, result.duration_s, result.timed_out)
            if finish_first:
                self._sent_back = ([*found, *self._standing_findings(state, result_json, found)], record_path, result_json)
            else:
                self._clear_stale_figures()  # type: ignore[attr-defined]
            return result, to_fix
        if found:
            standing = self._standing_findings(state, result_json, found)
        self._leave_out_results([*found, *standing], record_path, result_json)
        return result, failed_script

    def _standing_findings(self, state: Any, result_json: Any, found: list[Found]) -> list[Found]:
        """What is said of the run and never sent back (a figure of ``found`` is taken out, so it has no gap to report)."""
        return [*self._code_reader_findings(result_json), *self._result_copy_findings(),
                *self._figure_gap_findings({n for f in found for n in f.figures}), *self._no_figures_standing(state)]

    def _fis_body_of(self, found: list[Found]) -> str:
        """The function of derive.py FI's record of the run (data/results/derived.json) says made what ``found`` flags: a
        figure by its file, a derived quantity by its id (also one of the keys taken out). ``""``: FI's own lines made it."""
        from . import analysis_frame as _analysis

        record = _analysis.read_record(self.quest_root)  # type: ignore[attr-defined]
        if record.get("from_earlier_run"):
            return ""
        for f in found:
            for name in f.figures:
                body = _analysis.made_by(record, figure=name)
                if body:
                    return body
            for ident in [f.quantity, *f.keys]:
                body = _analysis.made_by(record, quantity=str(ident).rsplit(".", 1)[-1]) if ident else ""
                if body:
                    return body
        return ""

    def _leave_out_results(self, found: list[Found], record_path: Path, result_json: Any = None, *, quiet: bool = False) -> None:
        """What is still wrong after the repairs is left out of the results the paper may use: written to
        ``needs/RESULT_CHECK.json`` (read for the writer's note and for the quantities the analysis no longer sees).
        ``quiet``: of a run that is kept while a repair is tried, so nothing is said of the paper yet."""
        self._drop_figures(sorted({n for f in found for n in f.figures}),
                           {n: VALUE_FIGURE_WHY if f.kind == VALUE_KIND else f.note for f in found for n in f.figures})
        keys = sorted({k for f in found for k in f.keys})
        record = {"removed_quantities": keys, "removed_figures": sorted({n for f in found for n in f.figures}),
                  "removed_values": _values_left_out(result_json, set(keys), self._derived_record()),
                  "checks": [{"kind": f.kind, "note": f.note, **({"quantity": f.quantity, "keys": f.keys or f.claimed} if f.quantity else {}),
                              **({"contested": f.contested} if f.contested else {})}
                             for f in found],
                  "note": "; ".join(f.note for f in found),
                  "say": "\n\n".join([*(f.say for f in found), *self._kept_say()])}
        if recorded := [r for f in found for r in f.recorded]:
            record[RECORDED] = recorded
        try:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        except OSError as exc:
            self._log.warning("[execute] could not write needs/%s (%r)", RECORD, exc)  # type: ignore[attr-defined]
        if not quiet:
            self._log.warning(  # type: ignore[attr-defined]
                "[execute] %s. The paper is told and says so.", record["note"])

    def _derived_record(self) -> dict[str, Any]:
        """FI's record of the last run of its analysis (``data/results/derived.json``), or ``{}``."""
        from . import analysis_frame as _analysis

        return _analysis.read_record(self.quest_root)  # type: ignore[attr-defined]

    def _leave_out_shown_faults(self, left_out: list[tuple[str, list[str], str]], not_done: list[tuple[str, str]],
                                result_json: Any, figures: list[tuple[str, str]] | None = None,
                                changed: dict[str, set[str]] | None = None) -> None:
        """At the evidence gate: the quantities a failing test is about (``(quantity, keys, how)``) are left out of the
        results the paper may use, the plan's quantities the code does not compute (``(quantity, how)``) are named, and the
        figures a failing test is about (``(file, how)``) are taken out of ``figures/``, by adding them to
        ``needs/RESULT_CHECK.json`` (what the run's checks left out stays). The words say only what FI's records show: that a
        repair which passes the test changes the reported number (``changed``: per quantity, the printed keys the rerun of that finding showed changed; every other key left out gets the second),
        else that the test failed and FI did not establish whether the value is wrong or missing. The same issues found again
        add nothing."""
        path = self.quest_root / "needs" / RECORD  # type: ignore[attr-defined]
        record = _read_json(path)
        found: list[Found] = []
        for quantity, keys, how in left_out:
            taken = ", ".join("`" + k + "`" for k in keys[:6])
            mine = (changed or {}).get(quantity, set())
            moved = [k for k in keys if k in mine]
            rest = [k for k in keys if k not in mine]
            said_moved = ", ".join("`" + k + "`" for k in moved[:6])
            said_rest = ", ".join("`" + k + "`" for k in rest[:6])
            if not rest:
                note = (f"a test FI ran on the code that produced the results failed on `{quantity}`, and a repair that passes "
                        f"the test changes the reported number ({how})")
                say = (f"A test FI ran on the code that produced the results failed on `{quantity}` ({how}). The study run again "
                       f"with a repair that passes the test reports other numbers, so the repair changes the reported number. "
                       f"FI took {taken} out of the results. Do NOT report, describe or quote any value for `{quantity}`, and do "
                       f"not call another number by its name. Say plainly, in the discussion, that `{quantity}` is left out of "
                       "this paper because a repair that passes a test of the code changes the reported number.")
            elif not moved:
                note = (f"a test FI ran on the code that produced the results failed on `{quantity}`; FI did not establish "
                        f"whether the value is wrong or missing ({how})")
                say = (f"A test FI ran on the code that produced the results failed on `{quantity}` ({how}). FI did not "
                       f"establish whether the value is wrong or missing. FI took {taken} out of the results. Do NOT report, "
                       f"describe or quote any value for `{quantity}`, and do not call another number by its name. Say plainly, "
                       f"in the discussion, that `{quantity}` is left out of this paper because a test of the code failed and "
                       "FI did not establish whether the value is wrong or missing.")
            else:  # the rerun showed some of what is left out changed, not all of it
                note = (f"a test FI ran on the code that produced the results failed on `{quantity}`; a repair that passes the "
                        f"test changes the reported number of {said_moved}, and FI did not establish whether the value of "
                        f"{said_rest} is wrong or missing ({how})")
                say = (f"A test FI ran on the code that produced the results failed on `{quantity}` ({how}). The study run again "
                       f"with a repair that passes the test reports other numbers for {said_moved}, so the repair changes the "
                       f"reported number of those. For {said_rest} FI did not establish whether the value is wrong or missing. "
                       f"FI took {taken} out of the results. Do NOT report, describe or quote any value for them, and do not "
                       "call another number by their names. Say plainly, in the discussion, that "
                       f"{said_moved} is left out because a repair that passes a test of the code changes the reported number, "
                       f"and {said_rest} because a test of the code failed and FI did not establish whether the value is wrong "
                       "or missing.")
            found.append(Found("shown_fault", ANALYSIS, "", note, say, keys=list(keys), quantity=quantity))
        for quantity, how in not_done:
            note = f"the code does not compute the plan's `{quantity}` ({how})"
            say = (f"The code does not compute `{quantity}`, which the plan asks for ({how}). Do not report a value for it or "
                   f"call another number by its name. Say plainly, in the discussion, that `{quantity}` was not computed.")
            found.append(Found("not_computed", ANALYSIS, "", note, say, quantity=quantity))
        for file, how in figures or []:
            note = (f"a test FI ran on the code that produced the results failed on the figure `{file}`; FI did not establish "
                    f"whether it is wrong or missing ({how})")
            say = (f"A test FI ran on the code that produced the results failed on the figure `{file}` ({how}). FI did not "
                   f"establish whether it is wrong or missing. FI took it out of the figures. Do NOT include it, refer to it or "
                   f"describe what it showed. Say plainly, in the discussion, that `{file}` is left out of this paper because a "
                   "test of the code failed and FI did not establish whether it is wrong or missing.")
            found.append(Found("shown_fault_figure", ANALYSIS, "", note, say, figures=[file], quantity=file))
        checks = [c for c in record.get("checks") or [] if isinstance(c, dict)]
        seen = {(c.get("kind"), c.get("quantity")) for c in checks}
        new = [f for f in found if (f.kind, f.quantity) not in seen]
        if not new:
            return
        gone_figures = sorted({n for f in new for n in f.figures})
        if gone_figures:
            self._drop_figures(gone_figures, {n: SHOWN_FAULT_FIGURE_WHY for n in gone_figures})
        keys = sorted({*(str(k) for k in record.get("removed_quantities") or []), *(k for f in new for k in f.keys)})
        why = record.get("removed_why") if isinstance(record.get("removed_why"), dict) else {}
        for f in new:
            mine = (changed or {}).get(f.quantity, set())
            for k in f.keys:
                if k in mine:
                    why[k] = SHOWN_FAULT_CHANGED_WHY  # only the finding whose own rerun moved the key says so
                else:
                    why.setdefault(k, SHOWN_FAULT_WHY)
        record.update({
            "removed_quantities": keys, "removed_figures": sorted({*(record.get("removed_figures") or []), *gone_figures}),
            "removed_values": _values_left_out(result_json, set(keys), self._derived_record()), "removed_why": why,
            "checks": [*checks, *({"kind": f.kind, "note": f.note, "quantity": f.quantity, "keys": f.keys,
                                  **({"contested": f.contested} if f.contested else {})} for f in new)],
            "note": "; ".join(x for x in [str(record.get("note") or ""), *(f.note for f in new)] if x),
            "say": "\n\n".join(x for x in [str(record.get("say") or ""), *(f.say for f in new)] if x)})
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        except OSError as exc:
            self._log.warning("[evidence_gate] could not write needs/%s (%r)", RECORD, exc)  # type: ignore[attr-defined]

    def _figures_that_show(self, reach: Any, ids: list[str] | set[str], keys: list[str] | set[str], result_json: Any) -> list[str]:
        """The files of the figures that draw a result FI leaves out (``ids``: results; ``keys``: printed names), by everything FI
        records of a figure: what it declares it shows (``reach``, :mod:`core.shown_reach`, when the records could be read),
        what each drawing call drew (:func:`figures_on_axis`), and the numbers of its lines (:func:`figures_of_values`)."""
        from . import frozen_protocol as _frozen

        names = {str(k) for k in [*ids, *keys]}
        root = self.quest_root  # type: ignore[attr-defined]
        return sorted({*(reach.figures_drawing(sorted(ids), sorted(keys)) if reach is not None else []),
                       *figures_on_axis(root, names),
                       *figures_of_values(root, names, result_json, self._derived_record(), _frozen.protocol_of(root))})

    def _leave_out_what_rests(self, reach: Any, result_json: Any) -> None:
        """Last at the evidence gate, whatever left a result out: what is worked out from it goes with it. The results FI's record
        of the analysis works out from one (``reach``: the inputs each result read, directly or through others), and the
        figures that draw any of them, are added to ``needs/RESULT_CHECK.json`` under :data:`RESTS_KIND`, each naming what it
        rests on. A result a rerun of the study compared is judged by that rerun: nothing is left out for resting on one it
        showed changed, only what the rerun itself moved. An equal copy of a result that stays, and an estimate that only
        checks the code, have no doubted value, so nothing rests on them. A pass of the gate again decides this again."""
        path = self.quest_root / "needs" / RECORD  # type: ignore[attr-defined]
        record = _read_json(path)
        checks = [c for c in record.get("checks") or [] if isinstance(c, dict)]
        rested = [c for c in checks if c.get("kind") == RESTS_KIND]
        checks = [c for c in checks if c.get("kind") != RESTS_KIND]
        before = _only_resting([*checks, *rested])
        told = {str(c.get("say")) for c in rested}
        paragraphs = [p for p in str(record.get("say") or "").split("\n\n") if p.strip() and p not in told]
        keys = [str(k) for k in record.get("removed_quantities") or [] if str(k) not in before]
        from . import trial_checks as _trial_checks

        aside = set(_trial_checks.set_aside(self.quest_root))  # type: ignore[attr-defined]
        gone = set(left_out_by_record(self.quest_root, resting=False)) - aside  # type: ignore[attr-defined]
        # by its last check: a copy's value stands, and what rests on a value a rerun moved is what that rerun moved too
        copies = {str(k) for c in checks if c.get("kind") == COPY_KIND for k in c.get("keys") or []}
        why = record.get("removed_why") if isinstance(record.get("removed_why"), dict) else {}
        compared = {str(k) for c in checks if (c.get("measured") or {}).get("status") == "changed" for k in c.get("keys") or []} | {
            k for k in gone if why.get(k) == SHOWN_FAULT_CHANGED_WHY}
        new: list[dict[str, Any]] = []
        for i, on in (reach.resting_on(gone - copies - compared, result_json) if reach is not None else {}).items():
            taken = [k for k in reach.printed_keys([i], result_json) if k not in gone]
            if not taken or i in gone:
                continue
            named = ", ".join(f"`{o}`" for o in on[:6])
            say = (f"`{i}` is worked out from {named}, which FI left out of the results, so FI took `{i}` out too. Do NOT report, "
                   f"describe or quote any value for `{i}`, and do not call another number by its name. Say plainly, in the "
                   f"discussion, that `{i}` is left out of this paper because it is worked out from a result that is left out.")
            new.append({"kind": RESTS_KIND, "quantity": i, "keys": taken, "rests_on": on, "say": say,
                        "note": f"it is worked out from {', '.join(on[:6])}, which FI left out of the results"})
        keys = sorted({*keys, *(k for c in new for k in c["keys"])})
        names = (gone - copies) | {k for c in new for k in c["keys"]}
        drawn = [f for f in self._figures_that_show(reach, [c["quantity"] for c in new], sorted(names), result_json)
                 if f not in (record.get("removed_figures") or [])]
        if not (new or drawn or rested):
            return
        if drawn:
            self._drop_figures(drawn, {f: RESTS_FIGURE_WHY for f in drawn})
            listed = ", ".join(f"`{f}`" for f in drawn)
            paragraphs.append(f"FI took {listed} out of the figures: it draws a result FI left out. Do not include, cite or describe it."
                              if len(drawn) == 1 else
                              f"FI took {listed} out of the figures: each draws a result FI left out. Do not include, cite or describe them.")
        record.update({"removed_quantities": keys, "removed_figures": sorted({*(record.get("removed_figures") or []), *drawn}),
                       "removed_values": {k: v for k, v in {**(record.get("removed_values") or {}), **_values_left_out(
                           result_json, gone | set(keys), self._derived_record())}.items() if k in keys},
                       "removed_why": {k: v for k, v in why.items() if str(k) in keys} | {k: c["note"] for c in new for k in c["keys"]},
                       "checks": [*checks, *new], "say": "\n\n".join([*paragraphs, *(c["say"] for c in new)])})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        for c in new:
            self._log.warning("[evidence_gate] `%s` is left out of the results too: %s", c["quantity"], c["note"])  # type: ignore[attr-defined]
        if drawn:
            self._log.warning("[evidence_gate] %s left out of the paper's figures: %s", ", ".join(drawn), RESTS_FIGURE_WHY)  # type: ignore[attr-defined]

    def _record_bound_breaks(self, breaks: list[BoundBreak], result_json: Any, figures: list[str] | None = None) -> None:
        """When the repairs have run out with values still beyond a declared bound (``breaks``, :func:`bound_breaks`): a
        quantity that breaks the bound the plan flags as physical is left out of the results the paper may use, with the
        figures that draw it (``figures``), and a quantity that only breaks a bound the plan expected is kept and recorded
        as such (``kept_bound_breaks``), for the marks beside its printed numbers and QUALITY.md. Both
        are added to ``needs/RESULT_CHECK.json`` (what the run's checks left out stays); the same quantity found again
        replaces its own entry. The writer is told either way (``say``). Nothing is sent back and the study goes on."""
        if not breaks:
            return
        path = self.quest_root / "needs" / RECORD  # type: ignore[attr-defined]
        record = _read_json(path)
        found: list[Found] = []
        for b in (b for b in breaks if b.leave_out):
            q = b.quantity
            say = (f"A value of `{q}` breaks the physical bound the plan gives it ({b.bound_text()}): {b.value_text()}. A value "
                   f"beyond a physical bound cannot be a result of the system studied, and the repairs did not remove it, so FI "
                   f"took `{q}` out of the results. Do NOT report, describe or quote any value for `{q}`, and do not call another "
                   f"number by its name. Say plainly, in the discussion, that `{q}` is left out of this paper because a value "
                   "of it breaks its physical bound.")
            found.append(Found(PHYSICAL_KIND, ANALYSIS, "", b.note(), say, keys=[q], figures=list(figures or []), quantity=q))
        checks = [c for c in record.get("checks") or [] if isinstance(c, dict)]
        seen = {(c.get("kind"), c.get("quantity")) for c in checks}
        new = [f for f in found if (f.kind, f.quantity) not in seen]
        gone_figures = sorted({n for f in new for n in f.figures} - set(record.get("removed_figures") or []))
        if gone_figures:
            self._drop_figures(gone_figures, {n: "it draws a quantity whose value breaks its physical bound" for n in gone_figures})
        keys = sorted({*(str(k) for k in record.get("removed_quantities") or []), *(k for f in new for k in f.keys)})
        why = record.get("removed_why") if isinstance(record.get("removed_why"), dict) else {}
        for f in new:
            why.setdefault(f.quantity, "a value of it breaks the physical bound the plan gives it")
        kept = [b for b in breaks if not b.leave_out and b.quantity not in keys]
        bound_of = {b.quantity: b.bound_text() for b in breaks}
        earlier = [r for r in record.get(KEPT_BREAKS) or [] if isinstance(r, dict)
                   and str(r.get("quantity")) not in {b.quantity for b in breaks} and str(r.get("quantity")) not in keys]
        kept_say = [f"A value of `{b.quantity}` is outside the range the plan expected for it ({b.bound_text()}): "
                    f"{b.value_text()}. The repairs did not change it, and FI did not establish whether the value or the plan's "
                    f"expected range is wrong, so the value stays in the results. Report it as it is; do not call it confirmed "
                    f"and do not explain the difference away." for b in kept]
        record.update({
            "removed_quantities": keys,
            "removed_figures": sorted({*(record.get("removed_figures") or []), *gone_figures}),
            "removed_values": _values_left_out(result_json, set(keys), self._derived_record()), "removed_why": why,
            "checks": [*checks, *({"kind": f.kind, "note": f.note, "quantity": f.quantity, "keys": f.keys,
                                   "bound": bound_of.get(f.quantity, "")} for f in new)],
            KEPT_BREAKS: [*earlier, *(b.as_record() for b in kept)],
            "note": "; ".join(x for x in [str(record.get("note") or ""), *(f.note for f in new)] if x),
            "say": "\n\n".join(x for x in [str(record.get("say") or ""), *(f.say for f in new), *kept_say] if x)})
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        except OSError as exc:
            self._log.warning("[execute_reflect] could not write needs/%s (%r)", RECORD, exc)  # type: ignore[attr-defined]
            return
        for b in breaks:
            self._log.warning(  # type: ignore[attr-defined]
                "[execute_reflect] %s; %s", b.note(),
                "it is left out of the results and the paper says so" if b.leave_out
                else "it is kept as it is, and the quality report lists it")

    def _kept_say(self) -> list[str]:
        """For the writer: the flat quantities the plan does not say are estimated from the data, kept and stated."""
        return list(getattr(self, "_result_kept", None) or [])

    def _write_kept(self, record_path: Path) -> None:
        """Flat quantities the plan does not name are kept in the results and stated in the discussion, never dropped."""
        record = {"removed_quantities": [], "removed_figures": [], "checks": [], "note": "; ".join(self._result_kept),
                  "say": "\n\n".join(self._kept_say())}
        try:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        except OSError as exc:
            self._log.warning("[execute] could not write needs/%s (%r)", RECORD, exc)  # type: ignore[attr-defined]

    def _result_check_keys(self) -> set[str]:
        """The names the last run's results check took out of the results."""
        record = _read_json(self.quest_root / "needs" / RECORD)  # type: ignore[attr-defined]
        return {str(k) for k in record.get("removed_quantities") or []}

    def _result_checks_note(self) -> str:
        """For the writer: what the results check left out, so the paper says so."""
        record = _read_json(self.quest_root / "needs" / RECORD)  # type: ignore[attr-defined]
        say = record.get("say")
        return say if isinstance(say, str) and say.strip() else ""
