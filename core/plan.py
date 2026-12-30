"""The plan of a quest: one file a person can read, edit and ask to have changed.

Until now a quest's plan existed only as the ``design`` in its checkpoint (a hypothesis, variables, a method,
figures and result bounds) and, in ``needs/DESIGN_HISTORY.json``, the hypothesis of each version. Nothing
in the quest folder said what the literature had established, what the experiment was for, what would count
as support, or let a person change any of it before compute was spent. The ``plan`` step now writes
``plan.md`` in the quest folder, after the literature is in and before the experiment is designed.

The file has two kinds of section:

* prose for the reader and for the paper's methods: *In short*, *What the literature says* (each source
  named), *The gap this experiment addresses*, *The model behind the numbers* (shown from the protocol's ``model`` and
  ``oracles``: what model produces the numbers, its equations with their sources, and where each check's expected value
  comes from; only the design block is read back), *How we will judge whether the code got better* (the protocol's
  ``criteria``, :mod:`core.criteria`; also shown, not read back), *Success criteria*, *Risks*, *What this quest will not do*, and
  *Checks already made* (what the methodology audit objected to and how the design answers it);
* **the design**, a fenced YAML block under the heading *The design (used as written)*: the hypothesis,
  variables, method, expected outcome, planned figures, dependencies and result bounds. That block is the
  design, exactly. The design step reads it from the file, so what a person edits is what runs, and nothing
  re-derives it from prose. Its ``study_type`` says whether the study measures over settings chosen in advance or
  searches for the best design; a search's ``protocol.optimisation`` block is read by :mod:`core.optimisation_plan`,
  which also writes the *What is being optimised* section.

The file is the source of truth. A quest that pauses for the plan (``pauses.plan: ask``) stops once it is
written; the person edits it, or asks for a change (``--revise-plan``), and resumes. A block that cannot be
read stops the quest again with the reason rather than being guessed at.

Every version is kept under ``.fi/plan_versions/`` and listed in ``needs/PLAN_HISTORY.json`` with who wrote it
(the model, a request, the engine's oracle check, or the person) and its hash, and the first design entry of ``needs/DESIGN_HISTORY.json``
names the hash of the plan it came from: the plan is the pre-registered version of the hypothesis.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from . import answer_reading as _reading
from . import asked_tables as _asked_tables
from .latex_text import escape_latex_backslashes

PLAN_FILE = "plan.md"
DESIGN_HEADING = "The design (used as written)"
_HEADING_RE = re.compile(r"^#{2,3}\s+the design\b.*$", re.IGNORECASE | re.MULTILINE)
_FENCE_RE = re.compile(r"```[ \t]*(?:ya?ml|json)?[ \t]*\n(.*?)\n[ \t]*```", re.DOTALL | re.IGNORECASE)
_OUTER_FENCE_RE = re.compile(r"\A\s*```[a-z]*[ \t]*\n(.*)\n```\s*\Z", re.DOTALL | re.IGNORECASE)

# The design's keys and what each is allowed to hold. Keys a design has beyond these (a survey's outline,
# say) are kept untouched.
_LIST_KEYS = ("figures_planned", "dependencies")


def plan_path(quest_root: Path) -> Path:
    return quest_root / PLAN_FILE


def sha256(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def _as_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [part.strip() for part in re.split(r"[\n;]+", value) if part.strip()]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if isinstance(item, dict):
                text = "; ".join(f"{k}: {v}" for k, v in item.items() if v not in (None, ""))
            else:
                text = str(item).strip()
            if text:
                out.append(text)
        return out
    return [str(value)]


#: What a threshold must be, said with how to write one that grows with a setting: a model that meant "5% of the size" and was
#: told only "a number" wrote a constant instead, which is another share at every size.
THRESHOLD_IS_A_NUMBER = (
    "`protocol.thresholds` must map each name to a number; a cut-off that changes with a setting is written as the number it "
    "multiplies the setting by (for example `overload_share: 0.05`), and the `estimand` of the result it decides, and the "
    "method, say the product (`load > overload_share * capacity`), never as one constant for every setting")

#: The parts of the protocol. A model sometimes writes one of them beside ``protocol:`` (at the top level of the design
#: block) instead of under it; the plan's readers look only under ``protocol``, so the part read as absent.
PROTOCOL_PARTS = (
    "optimisation", "grid", "sub_studies", "in_each_run", "runs_per_setting", "min_runs_per_setting", "numerical_axes",
    "thresholds", "constants", "metrics",
    "oracles", "criteria", "precision", "seed_policy", "shared_draws", "ci_method", "failure_policy", "acceptance", "topic_map", "model",
    "controls",
)


def hoist_protocol_parts(design: Any) -> tuple[Any, list[str]]:
    """``(design, moved)``: ``design`` with each protocol part written at its top level moved under ``protocol``, and the
    names moved. A part the protocol already has stays as the protocol has it (the top-level one is then left where it
    is, and not moved; :func:`read_hoist` says when the two differ). ``design`` itself is not changed."""
    reading = read_hoist(design)
    return reading.kept, [m.path for m in reading.moved]


def read_hoist(design: Any) -> _reading.Reading:
    """The reading of :func:`hoist_protocol_parts`: ``kept`` is the design with each part written beside ``protocol``
    moved under it (a :class:`~core.answer_reading.Moved` each, by the part's name), and a ``conflict`` for each part
    written both beside ``protocol`` and in it with different content (the protocol's own is the one read, so the one
    beside it would be lost unsaid; both versions are in ``as_written``). The same part written twice alike is neither."""
    if not isinstance(design, dict):
        return _reading.Reading(kept=design)
    protocol = design.get("protocol")
    if protocol is not None and not isinstance(protocol, dict):
        return _reading.Reading(kept=design)
    written = [k for k in PROTOCOL_PARTS if k in design and design[k] not in (None, "", [], {})]
    stray = [k for k in written if not (isinstance(protocol, dict) and protocol.get(k) is not None)]
    faults = [_fault(k, (f"`{k}` is written beside `protocol` and also in it (`protocol.{k}`), and the two differ: the "
                         "protocol's own is the one read, so say which is meant"), "conflict",
                     {k: design[k], f"protocol.{k}": protocol[k]})
              for k in written if k not in stray and not _same(design[k], protocol[k])]
    if not stray:
        return _reading.Reading(kept=design, faults=faults)
    out = {k: v for k, v in design.items() if k not in stray}
    out["protocol"] = {**(protocol or {}), **{k: design[k] for k in stray}}
    return _reading.Reading(kept=out, faults=faults, moved=[_reading.Moved(k, f"protocol.{k}") for k in stray])


#: The parts of the protocol (and of its search block) whose keys name a setting.
_NAMED_SETTINGS = ("grid", "in_each_run", "numerical_settings", "fixed")


def short_setting_names(design: Any) -> tuple[Any, dict[str, str]]:
    """``(design, {name as written: name kept})``: a setting the plan named with a remark (``"dose (up, then down; pH = 7)"``)
    is kept under its name alone, everywhere the design writes it, and the remark goes to ``protocol.setting_notes``. FI
    writes a setting's values as ``name=value,name=value`` in its records, and a key of a value placed in the paper is
    written the same way, so a comma or an equals sign in a name cannot be told from the next setting: the numbers per value
    of a study named so were in no record, and its figures were empty. A name with neither sign ("dose (mM)"), one whose signs
    are not in a remark ("low, high"), and one whose short form another quantity of the plan has stay as they are. ``design`` itself is not changed."""
    protocol = design.get("protocol") if isinstance(design, dict) else None
    if not isinstance(protocol, dict):
        return design, {}
    search = protocol.get("optimisation") if isinstance(protocol.get("optimisation"), dict) else {}
    blocks = [b[k] for b in (protocol, search) for k in _NAMED_SETTINGS if isinstance(b.get(k), dict)]
    written = list(dict.fromkeys(str(k) for b in blocks for k in b))
    taken = set(written) | {str(m.get("id")) for m in protocol.get("metrics") or [] if isinstance(m, dict)}
    taken |= {str(k) for part in ("constants", "thresholds") if isinstance(protocol.get(part), dict) for k in protocol[part]}
    short: dict[str, str] = {}
    for name in written:
        head = name.split(" (", 1)[0].strip()
        inside_another = any(name != other and name in other for other in written)  # shortened, it would cut that one too
        if head and name.endswith(")") and re.search("[,=]", name) and not re.search("[,=]", head) and head not in taken and not inside_another:
            short[name] = head
            taken.add(head)
    if not short:
        return design, {}
    longest = sorted(short, key=len, reverse=True)

    def renamed(value: Any) -> Any:
        if isinstance(value, dict):
            return {renamed(k): renamed(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [renamed(v) for v in value]
        if isinstance(value, str):
            for name in longest:
                value = value.replace(name, short[name])
        return value

    out = renamed(design)
    notes = {short[n]: n[len(short[n]):].strip() for n in short}
    earlier = out["protocol"].get("setting_notes")
    out["protocol"]["setting_notes"] = {**(earlier if isinstance(earlier, dict) else {}), **notes}
    return out, short


_ENTRY_NAME = re.compile(r"entry `([^`]+)`|`protocol\.\w+(?:\.\w+)?` `([^`]+)`")
_ENTRY_INDEX = re.compile(r"entry (\d+)")
_PART_KEY = re.compile(r"`protocol\.(\w+)(?:\.(\w+))?`")


def offending_entry(protocol: Any, why: "str | _reading.Fault | None", limit: int = 500) -> str:
    """The entry of ``protocol`` that a reader's reason ``why`` names (``entry 2``, ``entry `id```, ``design_variables`
    `name```), as written, in one short line; ``""`` when the reason names none or it cannot be found. Given a
    :class:`~core.answer_reading.Fault`, the entry at its path (a reason in words is the older form, still read)."""
    if isinstance(why, _reading.Fault):
        # A fault says where it is: the entry is found by its path, not again in the words of its reason.
        steps = _reading.split(why.path)
        # The entry is the list entry or the named setting the fault is in, not the leaf inside it (`...mesh.search`).
        depth = 4 if len(steps) > 1 and steps[1] == "optimisation" else 3
        for n, step in enumerate(steps):
            if isinstance(step, int):
                depth = min(depth, n + 1)
                break
        entry_path = why.path
        if len(steps) > depth:
            entry_path = steps[0]
            for step in steps[1:depth]:
                entry_path = _reading.join(entry_path, step)
        found_at = _reading.value_at(protocol, entry_path, "protocol") if len(steps) > 2 else None
        if found_at is None and why.as_written is not None and len(steps) > 2 and entry_path == why.path:
            found_at = why.as_written
        return "" if found_at is None else _reading.shown(found_at, limit)
    if not isinstance(protocol, dict) or not why:
        return ""
    part = _PART_KEY.search(why)
    if part is None:
        return ""
    value: Any = protocol.get(part.group(1))
    if part.group(1) == "optimisation" and part.group(2) and isinstance(value, dict):
        value = value.get(part.group(2))
    named = _ENTRY_NAME.search(why)
    index = _ENTRY_INDEX.search(why)
    found: Any = None
    if isinstance(value, list):
        if index and 0 < int(index.group(1)) <= len(value):
            found = value[int(index.group(1)) - 1]
        elif named:
            key = named.group(1) or named.group(2)
            found = next((v for v in value if isinstance(v, dict) and key in {str(x) for x in v.values()}), None)
    elif isinstance(value, dict) and named:
        key = named.group(1) or named.group(2)
        found = value.get(key)
    if found is None:
        return ""
    try:
        text = json.dumps(found, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(found)
    return text if len(text) <= limit else text[:limit] + " ..."


def normalize_design(design: Any) -> tuple[dict[str, Any] | None, str | None]:
    """``(design, None)`` when ``design`` can drive the experiment, else ``(None, why)``.

    Lenient about form (a dependency list written as a comma string, a missing optional key) and strict about
    what would send the experiment somewhere else: no hypothesis, or a result bound that is not a bound."""
    if not isinstance(design, dict):
        return None, "the design block is not a mapping of names to values"
    design, _moved = hoist_protocol_parts(design)  # a part written beside `protocol` belongs under it
    out: dict[str, Any] = dict(design)
    hypothesis = out.get("hypothesis")
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        return None, "the design has no `hypothesis` (one sentence)"
    out["hypothesis"] = hypothesis.strip()
    variables = out.get("variables")
    if variables is None:
        out["variables"] = {"independent": [], "dependent": [], "controls": []}
    elif not isinstance(variables, dict):
        return None, "`variables` must list `independent`, `dependent` and `controls`"
    else:
        out["variables"] = {
            **variables,
            **{key: _as_list(variables.get(key)) for key in ("independent", "dependent", "controls")},
        }
    for key in ("method", "expected_outcome"):
        if out.get(key) is not None and not isinstance(out[key], str):
            return None, f"`{key}` must be text"
    for key in _LIST_KEYS:
        out[key] = _as_list(out.get(key))
    protocol = out.get("protocol")
    if protocol is not None:
        out["protocol"], why = normalize_protocol(protocol)
        if out["protocol"] is None:
            return None, why
    if out.get("study_type") is not None:
        # Measure, or find the best design (core/optimisation_plan.py). A plan that says find_best_design without its
        # optimisation block is readable (the quest stops before anything runs and says what is missing); one that says
        # measure beside an optimisation block contradicts itself, and is refused rather than run as a sweep.
        from . import optimisation_plan

        study_type, why = optimisation_plan.normalize_study_type(out["study_type"])
        if study_type is None:
            return None, why
        if study_type == "measure" and optimisation_plan.has_block(out):
            return None, ("`study_type` is measure, but the protocol has an `optimisation` block (a search for the best "
                          "design): set `study_type: find_best_design`, or replace the block with a `grid`")
        out["study_type"] = study_type
    assertions = out.get("result_assertions")
    if assertions is None:
        out["result_assertions"] = []
    elif not isinstance(assertions, list):
        return None, "`result_assertions` must be a list of bounds"
    else:
        for index, item in enumerate(assertions, start=1):
            if not isinstance(item, dict) or not str(item.get("path") or "").strip():
                return None, f"result_assertions entry {index} has no `path` (the name of the result)"
            for bound in ("min", "max"):
                value = item.get(bound)
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                    return None, f"result_assertions entry {index}: `{bound}` must be a number"
            low, high = item.get("min"), item.get("max")
            if low is not None and high is not None and low > high:
                return None, f"result_assertions entry {index}: `min` is above `max`"
    return out, None


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _grid_values(axis: Any, values: Any, part: str = "grid") -> tuple[list[Any] | None, str | None]:
    """``(the values of one grid axis, None)`` or ``(None, why)``.

    An axis takes numbers, names (text), or tuples (a list of equal-length lists of numbers, each inner list being ONE
    setting, such as an inner and an outer radius). A list that mixes names and numbers is refused with how to write it
    (it may be a numeric sweep with a stray piece of text, which must not silently become names), and so is a list that
    mixes tuples with anything else, since there is no single meaning for either."""
    where = f"`protocol.{part}.{axis}`"
    if not isinstance(values, list) or not values:
        return None, f"{where} must be a non-empty list of numbers, of names (text), or of tuples (lists of numbers)"
    if all(isinstance(v, (list, tuple)) for v in values):
        width = len(values[0])
        if not width or any(len(v) != width or not all(_number(x) and math.isfinite(x) for x in v) for v in values):
            return None, (f"{where}: when each value is a list, every one must be a list of the same number of numbers "
                          "(for example [[0.5, 0.8], [0.6, 0.9]]); each list is one setting")
        return [list(v) for v in values], None
    if any(isinstance(v, (list, tuple, dict)) for v in values):
        return None, (f"{where} mixes lists with single values: write every value as a number, every value as text, "
                      "or every value as a list of numbers of the same length")
    if all(_number(v) for v in values):
        return list(values), None
    if all(isinstance(v, str) and v.strip() for v in values):
        return [v.strip() for v in values], None
    if all(_number(v) or (isinstance(v, str) and v.strip()) for v in values):
        return None, (f"{where} mixes names and numbers: if the values are names, write every one as text in quotes "
                      "(for example [\"a\", \"3\"]); if they are numbers, write every one as a number, without units or text")
    return None, f"{where} must be a non-empty list of numbers, of names (text), or of tuples (lists of numbers)"


def _few_words(text: str, limit: int = 240) -> str:
    """The plan's words on one line, at most ``limit`` characters, ended where a clause ends: they are printed under a table of
    the paper, where words cut in the middle ("runs inside a r") read as broken. No clause that ends in the first third, nor at a
    colon, is taken for the whole: what comes after it may say the opposite."""
    said = " ".join(text.split())
    if len(said) <= limit:
        return said
    head = said[:limit]
    ends = [m.start() for m in re.finditer(r"[.;,](?= )| \(", head)]
    return (head[:ends[-1]] if ends and ends[-1] >= limit // 3 else head.rsplit(" ", 1)[0]).rstrip(" ,;:.")


def _mean_of_the_runs_that_have_it(metric: dict[str, Any]) -> dict[str, Any]:
    """A mean over the runs a proportion counts (``given``), where each run records a number per value: FI counts no subset of
    the runs value by value, but it leaves out a run whose number is null and says how many had one, so the metric says when
    it is null in place of ``given``, and ``undefined_when`` has FI record it as null there whatever the run returned
    (:func:`core.metric_spec.only_counted`). (Refused, one such metric took every metric and every control out of five plans.)"""
    given = metric.get("given") if isinstance(metric, dict) else None
    if not given:
        return metric
    return {**{k: v for k, v in metric.items() if k != "given"},
            "estimand": f"{str(metric.get('estimand') or '').rstrip(' .')}; null in a run that `{given}` does not count",
            "undefined_when": {**(metric.get("undefined_when") or {}), given: [0]}}


def _read_sub_study(number: int, sub: dict[str, Any], grid: dict[str, Any], inside: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """``(the entry, None)`` or ``(None, why)`` for ONE entry of ``protocol.sub_studies`` read on its own: its ``vary`` and
    ``hold`` against the grid. Whether the entries together run every value of every setting is not asked here
    (:func:`_sub_studies`)."""
    where = "`protocol.sub_studies`"
    name = " ".join(str(sub.get("name") or "").split())
    here = f"{where} entry {number}" + (f" (`{name}`)" if name else "")
    vary = sub.get("vary")
    if not isinstance(vary, list) or not vary or not all(isinstance(a, str) and a.strip() for a in vary):
        return None, f"{here} needs `vary`: the list of settings of `protocol.grid` it varies"
    vary = [a.strip() for a in vary]
    if len(set(vary)) < len(vary):
        return None, f"{here} lists a setting twice in `vary`"
    for axis in vary:
        if axis in inside:
            return None, (f"{here} varies `{axis}`, which every run goes through together "
                          "(`protocol.in_each_run`); it is not a setting of a sub-study")
        if axis not in grid:
            return None, (f"{here} varies `{axis}`, which is not a setting of `protocol.grid` "
                          f"(it has: {', '.join(str(a) for a in grid)})")
    hold = sub.get("hold")
    if hold is not None and not isinstance(hold, dict):
        return None, f"{here}: `hold` must map a setting of `protocol.grid` to the value it is held at"
    loose = sub.get("not_set")
    if loose not in (None, {}, []) and (not isinstance(loose, dict) or not all(isinstance(w, str) and w.strip() for w in loose.values())):
        return None, f"{here}: `not_set` must map a setting of `protocol.grid` to a few words on what it is in this part"
    not_set = {str(a).strip(): _few_words(w) for a, w in (loose or {}).items()}
    for axis in not_set:
        if axis not in grid:
            return None, f"{here} names `{axis}` in `not_set`, which is not a setting of `protocol.grid`"
        if axis in vary:
            return None, f"{here} both varies `{axis}` and names it in `not_set`: it is one or the other"
    held: dict[str, Any] = {}
    for axis, value in (hold or {}).items():
        if str(axis) in not_set:
            continue
        if axis not in grid:
            return None, f"{here} holds `{axis}`, which is not a setting of `protocol.grid`"
        if axis in vary:
            return None, f"{here} both varies and holds `{axis}`: it is one or the other"
        match = [v for v in grid[axis] if v == value]
        if not match:
            return None, f"{here} holds `{axis}` at {value!r}, which is not one of its values in `protocol.grid`: {grid[axis]}"
        held[str(axis)] = match[0]
    held.update({axis: grid[axis][0] for axis in not_set})  # a cell holds a value of every setting; here it means nothing
    unheld = [a for a, v in grid.items() if a not in vary and a not in held and len(v) > 1]
    if unheld:
        return None, (f"{here} does not say the value it holds {', '.join(f'`{a}`' for a in unheld)} at: add each to "
                      "`hold` (a value it has in `protocol.grid`), to `vary` if this part crosses it, or to `not_set` "
                      "with what it is there when this part gives it no value of its own")
    runs = sub.get("runs")
    if runs is not None and (not _number(runs) or runs < 1 or int(runs) != runs):
        return None, f"{here}: `runs` must be a whole number of at least 1 (the runs of each setting of this part)"
    return {"name": name, "vary": vary, "hold": held, **({"not_set": not_set} if not_set else {}),
            **({"runs": int(runs)} if runs is not None else {})}, None


def readable_sub_studies(subs: Any, grid: Any, inside: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """``(the entries of ``protocol.sub_studies`` that read on their own, one reason per entry that does not)``. One entry
    that cannot be read (it varies a setting the grid lacks, holds a value the setting does not have) used to cost the
    whole list its answer; the entries that read are kept as the model wrote them, and the reasons go back to the model.
    Whether the kept entries together run every value of the grid is still asked by :func:`normalize_protocol`: nothing
    is loosened."""
    if not isinstance(grid, dict) or not grid or not isinstance(subs, list):
        return [], []
    inside = inside if isinstance(inside, dict) else {}
    kept: list[dict[str, Any]] = []
    reasons: list[str] = []
    for number, sub in enumerate(subs, start=1):
        if not isinstance(sub, dict):
            reasons.append(f"`protocol.sub_studies` entry {number} is not a mapping with a `name`, `vary` and `hold`")
            continue
        one, why = _read_sub_study(number, sub, grid, inside)
        if one is None:
            reasons.append(f"{why}; this entry was not used")
        else:
            kept.append(sub)
    return kept, reasons


#: Between two problems in the one reason :func:`_sub_studies` gives (the same words as ``core.optimisation_plan.ALSO``,
#: which splits them again).
ALSO = "\nAnd also: "


def _sub_studies(subs: Any, grid: Any, inside: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    """``(the sub-studies, None)`` or ``(None, why)``, read from ``protocol.sub_studies``. Each sub-study names the settings of
    ``protocol.grid`` it varies (``vary``: all their values, crossed) and the value it holds each other setting
    at (``hold``: every setting of the grid it does not vary must say it). The study's settings are the settings of all of
    them together. A setting with several values is compared when some sub-study varies it or the sub-studies hold it at all
    its values between them; otherwise some of its values would never be run, so that is refused. ``why`` names every entry
    that cannot be read (one after the other, joined by :data:`ALSO`), not only the first; when one reads badly the
    settings of the entries together are not judged, as they cannot be known."""
    fixed, faults = sub_study_faults(subs, grid, inside)
    return (fixed, None) if not faults else (None, ALSO.join(f.reason for f in faults))


def _told_apart(subs: list[dict[str, Any]], grid: dict[str, Any]) -> str:
    """Why two parts of the study cannot be told apart, else ``""``: one gives a setting no value of its own (``not_set``), the
    other a real one, and some setting of the study would be a run of both, so one result would stand for two things."""
    def at(sub: dict[str, Any], axis: str) -> list[Any]:
        return grid[axis] if axis in sub["vary"] else [sub["hold"].get(axis, grid[axis][0])]

    for one in subs:
        for other in subs:
            loose = [a for a in one.get("not_set") or {} if a not in (other.get("not_set") or {})]
            if loose and all(any(v in at(other, axis) for v in at(one, axis)) for axis in grid):
                return (f"`{one['name'] or 'a part'}` gives `{loose[0]}` no value of its own (`not_set`) and `{other['name'] or 'another part'}` "
                        "does, but nothing in their settings tells a run of the one from a run of the other: add a setting to "
                        f"`protocol.grid` with two words as its values, and `hold` it at the one where `{loose[0]}` has no value "
                        f"of its own and at the other in every part that sets `{loose[0]}` (one and the same word for all of those, "
                        "so that a setting they share is still run once)")
    return ""


def sub_study_faults(subs: Any, grid: Any, inside: Any, where: str = "protocol") -> tuple[list[dict[str, Any]] | None, list[_reading.Fault]]:
    """:func:`_sub_studies` with each fault where it is: one per entry that cannot be read on its own
    (``<where>.sub_studies[n]``), then, when every entry reads, the check of the entries together
    (``<where>.sub_studies``, kind ``together``). ``where``: the container (``protocol``, or a search's block
    ``protocol.optimisation``); the reasons are worded for ``protocol`` as :func:`_sub_studies` words them."""
    part = f"`protocol.sub_studies`"
    path = f"{where}.sub_studies"
    if not isinstance(grid, dict) or not grid:
        return None, [_fault(path, f"{part} divides the settings of `protocol.grid`, which is missing", "missing", subs)]
    if not isinstance(subs, list) or not subs or not all(isinstance(s, dict) for s in subs):
        return None, [_fault(path, (f"{part} must be a list; each entry has a `name` and the `vary` list of the settings of "
                                    "`protocol.grid` that part of the study varies and `hold`: the value it holds every "
                                    "other setting at"), as_written=subs)]
    inside = inside if isinstance(inside, dict) else {}
    fixed: list[dict[str, Any]] = []
    faults: list[_reading.Fault] = []
    for number, sub in enumerate(subs, start=1):
        one, why = _read_sub_study(number, sub, grid, inside)
        if one is None:
            faults.append(_fault(_reading.join(path, number), str(why), as_written=sub))
        else:
            fixed.append(one)
    if faults:
        return None, faults
    for axis, values in grid.items():
        if len(values) > 1 and not any(axis in sub["vary"] for sub in fixed):
            held_at = [sub["hold"][axis] for sub in fixed if axis in sub["hold"] and axis not in (sub.get("not_set") or {})]
            missing = [v for v in values if not any(v == h for h in held_at)]
            if missing:
                return None, [_fault(path, (
                    f"`{axis}` is a setting of `protocol.grid` that no entry of {part} varies, and the entries do "
                    f"not hold it at {', '.join(repr(v) for v in missing)}, so those values would never be run: add "
                    "it to the `vary` of the sub-study it belongs to, or give a sub-study that value in its `hold`"),
                    "together")]
    if why := _told_apart(fixed, grid):
        return None, [_fault(path, f"{part}: {why}", "together")]
    return fixed, []


def _numerical_settings(settings: Any, protocol: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """``(the settings, None)`` or ``(None, why)``, read from a measurement's ``protocol.numerical_settings``: each numerical
    resolution of the simulation (a sampling density, a step, a mesh size) with the one value the study uses (``search``)
    and the finer values FI reruns the headline results at (``check``; FI's fixed rule when left out), as a search's
    ``numerical_settings`` are read (:func:`core.optimisation_plan.normalize`). The study runs each at its one value."""
    out, fault = _numerical_settings_fault(settings, protocol)
    return (out, None) if fault is None else (None, fault.reason)


def _numerical_settings_fault(settings: Any, protocol: dict[str, Any]) -> tuple[dict[str, Any] | None, _reading.Fault | None]:
    """:func:`_numerical_settings` with the first fault where it is: the whole part, or the one setting
    (``protocol.numerical_settings.<name>``)."""
    from . import optimisation_plan as _optim  # the reader of a search's numerical settings, the same rules

    where = "`protocol.numerical_settings`"
    if protocol.get("optimisation") is not None:
        return None, _fault("protocol.numerical_settings", (
            f"{where} cannot stand beside `protocol.optimisation`: a search's numerical settings are "
            "`protocol.optimisation.numerical_settings`"), "conflict", settings)
    if not isinstance(settings, dict) or not settings:
        return None, _fault("protocol.numerical_settings",
                            f"{where} must map each numerical setting of the simulation (a mesh size, a step) to its values",
                            as_written=settings)
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    inside = protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else {}
    out: dict[str, Any] = {}
    for name, item in settings.items():
        path = _reading.join("protocol.numerical_settings", name)
        setting, why = _optim._setting(str(name), item)
        if setting is None:
            return None, _fault(path, (why or "").replace("`protocol.optimisation.numerical_settings`", where).replace(
                "the value the search uses", "the value the study uses"), as_written=item)
        if str(name) in inside:
            return None, _fault(path, f"{where} `{name}` is also in `protocol.in_each_run`: a numerical setting has one "
                                      "value in a run", "conflict", {"protocol.numerical_settings": item,
                                                                     "protocol.in_each_run": inside[str(name)]})
        if str(name) in grid and [v for v in grid[str(name)]] != [setting["search"]]:
            return None, _fault(path, (f"{where} `{name}` is also a setting of `protocol.grid` with the values "
                                       f"{grid[str(name)]}: a numerical setting has one value in the study "
                                       f"({setting['search']}); its finer values are `check`, which FI reruns the results at"),
                                "conflict", {"protocol.numerical_settings": item, "protocol.grid": grid[str(name)]})
        out[str(name)] = setting
    return out, None


def lost_settings(before: Any, after: Any) -> list[str]:
    """The settings the plan ``before`` compared that ``after`` no longer has: a setting of ``protocol.grid`` or
    ``protocol.in_each_run`` that is in neither of them now. One that had a single value may have become a fixed number
    (``protocol.constants``); one that took several values may not (its other values would never be run). ``before`` and
    ``after`` are protocols. The check for every rewrite of the grid: a setting is never dropped without being said."""
    before = before if isinstance(before, dict) else {}
    after = after if isinstance(after, dict) else {}
    kept = {str(k) for key in ("grid", "in_each_run") if isinstance(after.get(key), dict) for k in after[key]}
    fixed = {str(k) for k in after.get("constants") or {}} if isinstance(after.get("constants"), dict) else set()
    lost: list[str] = []
    for key in ("grid", "in_each_run"):
        for name, values in (before.get(key) if isinstance(before.get(key), dict) else {}).items():
            many = isinstance(values, (list, tuple)) and len(values) > 1
            if str(name) not in kept and (many or str(name) not in fixed):
                lost.append(str(name))
    return lost


def lost_settings_reason(lost: list[str]) -> str:
    """The sentence that goes back to the plan's model when a rewrite dropped settings."""
    names = ", ".join(f"`{n}`" for n in lost)
    return (f"{names} {'is' if len(lost) == 1 else 'are'} in the plan now and missing from your answer. Every setting the plan "
            "has must stay in `protocol.grid` or `protocol.in_each_run`, with all its values (only a setting with a single "
            "value may become a fixed number in `protocol.constants`).")


def sub_studies_without(subs: Any, names: Any) -> list[dict[str, Any]]:
    """``subs`` (the entries of ``protocol.sub_studies``) without the settings ``names`` (settings that left the grid): each
    entry loses them from its ``vary`` and ``hold``, and an entry that varies nothing now is dropped."""
    gone = set(names)
    out: list[dict[str, Any]] = []
    for entry in subs if isinstance(subs, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("vary"), list):
            continue
        vary = [a for a in entry["vary"] if a not in gone]
        if vary:
            hold = entry.get("hold") if isinstance(entry.get("hold"), dict) else {}
            out.append({**entry, "vary": vary, "hold": {a: v for a, v in hold.items() if a not in gone},
                        **({"not_set": {a: w for a, w in entry["not_set"].items() if a not in gone}}
                           if isinstance(entry.get("not_set"), dict) else {})})
    return out


def parts_at_the_value_they_had(old: dict[str, Any], new: dict[str, Any]) -> tuple[Any, list[str]]:
    """``(sub_studies, said)``: the parts of ``new`` with the value the study ran them at written out, for each setting that
    had ONE value in the plan ``old`` (which no part had to say) and has more in ``new``: a part that neither varies nor
    holds it stays at the value it had. Only what the plan already said: nothing is filled when that value left the
    setting, or for a setting the plan gave several values or did not have. ``said``: one sentence per setting filled."""
    subs, before, after = new.get("sub_studies", old.get("sub_studies")), old.get("grid"), new.get("grid", old.get("grid"))
    if not (isinstance(subs, list) and isinstance(before, dict) and isinstance(after, dict)):
        return subs, []
    had: dict[str, Any] = {}
    for axis, values in before.items():
        one, now = values if isinstance(values, list) else [values], after.get(axis)
        if len(one) == 1 and isinstance(now, list) and len(now) > 1 and any(v == one[0] for v in now):
            had[str(axis)] = one[0]
    out: list[Any] = []
    filled: dict[str, list[str]] = {}
    for number, sub in enumerate(subs, start=1):
        vary, hold = (sub.get("vary"), sub.get("hold")) if isinstance(sub, dict) else (None, None)
        if isinstance(vary, list) and (hold is None or isinstance(hold, dict)):
            loose = sub.get("not_set") if isinstance(sub.get("not_set"), dict) else {}
            says = {str(a).strip() for a in [*vary, *(hold or {}), *loose]}
            add = {axis: value for axis, value in had.items() if axis.strip() not in says}
            if add:
                sub = {**sub, "hold": {**(hold or {}), **add}}
                for axis in add:
                    filled.setdefault(axis, []).append(f"`{sub['name']}`" if sub.get("name") else f"entry {number}")
        out.append(sub)
    if not filled:
        return subs, []
    return out, [f"`{axis}` stays at {had[axis]!r}, its one value in the plan, in the parts that did not say it: "
                 f"{', '.join(names)}" for axis, names in filled.items()]


def _values_gone(old_grid: Any, new_grid: Any) -> list[str]:
    """Each value of a setting to compare (`` `setting=value` ``) that ``old_grid`` runs and ``new_grid`` does not."""
    if not isinstance(old_grid, dict) or not isinstance(new_grid, dict):
        return []
    lists = [{str(a): (v if isinstance(v, list) else [v]) for a, v in g.items()} for g in (old_grid, new_grid)]
    return [f"`{a}={v}`" for a, values in lists[0].items() for v in values if v not in lists[1].get(a, [])]


def _sampled_as_finely(old_grid: Any, new_grid: Any) -> bool:
    """Whether every setting of ``old_grid`` is in ``new_grid`` with at least as many values, and no setting is new: values
    were added or a scan was sampled anew, and no part of the study can have lost what it runs."""
    if not isinstance(old_grid, dict) or not isinstance(new_grid, dict) or {*map(str, old_grid)} != {*map(str, new_grid)}:
        return False
    counts = [{str(a): len(v) if isinstance(v, list) else 1 for a, v in g.items()} for g in (old_grid, new_grid)]
    return all(counts[1][a] >= n for a, n in counts[0].items())


def _fixed_elsewhere(container: dict[str, Any], grid: Any) -> dict[str, tuple[Any, list[Any]]]:
    """``{setting: (its number in ``constants``, its values in the grid)}`` for each setting the plan states as a fixed
    number and compares at other values only: no part of the study would run at the number the plan states."""
    constants = container.get("constants")
    out: dict[str, tuple[Any, list[Any]]] = {}
    for axis, value in constants.items() if isinstance(constants, dict) and isinstance(grid, dict) else ():
        values = grid.get(axis)
        values = values if isinstance(values, list) else [values]
        numbers = [v for v in [value, *values] if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(numbers) == len(values) + 1 and value not in values:
            out[str(axis)] = (value, values)
    return out


def audit_scan_division(old: Any, new: Any, where: str = "protocol") -> tuple[dict[str, Any], str | None, list[str]]:
    """``(container, why, refused)``: ``new`` (the settings container an audit rewrote: ``protocol``, or the search block
    ``protocol.optimisation``, named by ``where``) with the settings to compare (``grid``) and the parts of the study
    (``sub_studies``) taken together or not at all. The parts are written against the settings, so a change to one is
    read with the other: ``grid`` as the audit wrote it with the audit's ``sub_studies``, else the plan's own parts.

    * The audit changed the settings and left the plan's parts: the parts must still read against the new settings. A
      change that would leave a part of the plan without its settings would drop that part (:func:`sub_studies_without`),
      so the change is refused.
    * The audit changed the parts: they must read against the settings it wrote. An entry that does not read is left to the
      caller's entry-by-entry repair as long as the entries that do read cover the settings and the audit took no value of
      the plan's settings out: a value taken out for a part that cannot be read would leave the study without what that
      part ran. Then, when none reads, or when the rest cannot stand, the change to the parts and to the settings is
      refused.
    * The audit changed both and its parts do not read, but the plan's own parts read against its settings, and every
      setting has at least as many values as before (:func:`_sampled_as_finely`): the settings are taken and only the
      parts refused. A needed value was once lost because the parts sent with it could not be read.
    * The audit gave a setting that had one value more of them: a part that does not say its value stays at the one it had
      (:func:`parts_at_the_value_they_had`).
    * The audit made a fixed number of the plan a setting at another value only (:func:`_fixed_elsewhere`: the value one part
      needs): a setting with one value is that for every part, so the whole study would run at it, and the change is refused.

    On a refusal both are put back as the plan had them, ``why`` says plainly what could not be read and ``refused`` names
    the keys the audit had changed (``grid``, ``sub_studies``). Otherwise ``why`` is ``None``, ``refused`` empty and
    ``new`` is returned as it was, but for the values written out above."""
    old = old if isinstance(old, dict) else {}
    if not isinstance(new, dict):
        return old, None, []
    new_grid = new.get("grid", old.get("grid"))
    new_subs = new.get("sub_studies", old.get("sub_studies"))
    grid_changed = new_grid != old.get("grid")
    subs_changed = new_subs != old.get("sub_studies")
    had = _fixed_elsewhere(old, old.get("grid"))
    moved = {a: v for a, v in _fixed_elsewhere({"constants": new.get("constants", old.get("constants"))}, new_grid).items()
             if grid_changed and a not in had}
    if not (grid_changed or subs_changed) or not moved and (not isinstance(new_subs, list) or not new_subs):
        return new, None, []  # nothing changed, or no parts to keep with the settings
    said_subs, filled = parts_at_the_value_they_had(old, new)
    if filled:
        new_subs = said_subs
        new = {**new, "sub_studies": said_subs}
    inside = new.get("in_each_run", old.get("in_each_run"))
    grid = ({str(a): (v if isinstance(v, list) else [v]) for a, v in new_grid.items()}
            if isinstance(new_grid, dict) else new_grid)
    why = _sub_studies(new_subs, grid, inside)[1] if isinstance(new_subs, list) and new_subs else None
    if moved:
        why = ALSO.join([why] * bool(why) + [
            f"`{axis}` is {value} in `{where}.constants`, but `protocol.grid` has it at {', '.join(str(v) for v in values)} "
            f"only, so nothing in the study would run at {value}: "
            + (f"list {value} and every other value a part needs in `protocol.grid`, and say in the `hold` of each part of "
               "`protocol.sub_studies` the one it runs at" if isinstance(new_subs, list) and new_subs else
               f"list {value} there too when the study compares it with the others, or leave `{axis}` out of `protocol.grid`")
            for axis, (value, values) in moved.items()])
    if why is None:
        return new, None, []
    if subs_changed and not moved:
        entries, _reasons = readable_sub_studies(new_subs, grid, inside)
        gone = _values_gone(old.get("grid"), grid)
        if entries and _sub_studies(entries, grid, inside)[1] is None:
            if not gone:
                return new, None, []  # the entries that read stand; the caller leaves the others out one by one
            why += f"; without that part the study would no longer run {', '.join(gone[:4])}, which the plan runs"
    why = " ".join(why.replace("`protocol.sub_studies`", f"`{where}.sub_studies`")
                   .replace("`protocol.grid`", f"`{where}.grid`")
                   .replace("`protocol.in_each_run`", f"`{where}.in_each_run`").split())
    out = dict(new)
    if grid_changed and subs_changed and not moved and _sampled_as_finely(old.get("grid"), grid) \
            and isinstance(old.get("sub_studies"), list) and _sub_studies(old["sub_studies"], grid, inside)[1] is None:
        out["sub_studies"] = old["sub_studies"]
        return out, (f"the parts of the study the audit wrote (`{where}.sub_studies`) cannot be read: {why}; the plan keeps "
                     f"its own parts, with the settings the audit wrote (`{where}.grid`)"), ["sub_studies"]
    refused = [k for k, changed in (("grid", grid_changed), ("sub_studies", subs_changed)) if changed]
    for key in ("grid", "sub_studies"):
        if key in old:
            out[key] = old[key]
        else:
            out.pop(key, None)
    if grid_changed and subs_changed:
        what = (f"the audit's change to the settings (`{where}.grid`) and to the parts of the study (`{where}.sub_studies`) "
                f"are made together or not at all, and together they cannot be read: {why}")
    elif grid_changed:
        what = (f"the audit's change to the settings (`{where}.grid`) does not read with the parts of the plan "
                f"(`{where}.sub_studies`): {why}; settings and parts are changed together")
    else:
        what = (f"the parts of the study the audit wrote (`{where}.sub_studies`) cannot be read against the plan's "
                f"settings (`{where}.grid`): {why}")
    return out, what + "; the plan keeps its own settings and parts", refused


def _setting_text(value: Any) -> str:
    """A setting's value or a declared name reduced to its letters and digits, lower case, for comparing the two."""
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def declared_outputs(protocol: Any) -> dict[str, str]:
    """``{normalised text: the name as the plan wrote it}`` for every result the plan itself declares: the ``id`` of each
    ``metrics``, ``derived`` and ``named_results`` entry, the ``name`` of each ``oracles`` and ``criteria`` entry, and the
    keys of ``labels`` that are not settings (the plan labels its settings there too). Only what the plan says; nothing is
    guessed from the wording of a value."""
    out: dict[str, str] = {}
    if not isinstance(protocol, dict):
        return out

    def add(name: Any, where: str) -> None:
        if isinstance(name, str) and _setting_text(name):
            out.setdefault(_setting_text(name), f"{name.strip()} ({where})")

    for key, field, where in (("metrics", "id", "a metric"), ("derived", "id", "a derived result"),
                              ("named_results", "id", "a named result"), ("oracles", "name", "a check"),
                              ("criteria", "name", "a criterion")):
        entries = protocol.get(key)
        for entry in entries if isinstance(entries, list) else [entries] if isinstance(entries, dict) else []:
            if isinstance(entry, dict):
                add(entry.get(field), where)
    labels = protocol.get("labels")
    settings = {_setting_text(a) for part in ("grid", "in_each_run", "constants", "numerical_settings")
                if isinstance(protocol.get(part), dict)
                for a in protocol[part]}
    for name in labels if isinstance(labels, dict) else []:
        if _setting_text(name) not in settings:
            add(name, "a labelled quantity")
    return out


def setting_names_a_result(part: str, axis: Any, values: Any, outputs: dict[str, str]) -> str | None:
    """The reason a setting is refused when one of its values is text equal to a result the plan declares it returns
    (:func:`declared_outputs`), else ``None``. A setting lists the alternative ways a run treats the same data, or the
    levels of an input; what a run returns is a ``metrics`` entry, not a value of a setting."""
    for value in values if isinstance(values, list) else []:
        if isinstance(value, str) and _setting_text(value) in outputs:
            return (f"`protocol.{part}.{axis}` lists `{value.strip()}`, which the plan itself declares as a result a run "
                    f"returns, {outputs[_setting_text(value)]}: a quantity the run returns is a `protocol.metrics` entry, "
                    "never a value of a setting. The values of a setting are the levels of an input, or alternative ways "
                    "to treat the same data that each give a different number for the SAME result")
    return None


def normalize_protocol(protocol: Any) -> tuple[dict[str, Any] | None, str | None]:
    """``(protocol, None)`` when the experiment protocol block can be checked against a script, else ``(None, why)``.

    The protocol fixes what an experiment is not allowed to change on its own (:mod:`core.protocol_check`): ``grid`` (each
    parameter it sweeps, with every value), ``runs_per_setting``, ``thresholds``, and the prose ``seed_policy``,
    ``ci_method``, ``failure_policy`` (how a trial that fails is treated) and ``acceptance`` (what would count as support). Every key is optional, and keys beyond these are kept.
    Strict about the numbers, which are what a check reads. ``why`` is the reason of the first fault
    (:func:`protocol_fault`, which also says where it is)."""
    out, fault = protocol_fault(protocol)
    return (out, None) if fault is None else (None, fault.reason)


def _fault(path: str, reason: str, kind: str = "unreadable", as_written: Any = None, **extra: Any) -> _reading.Fault:
    return _reading.Fault(path=path, kind=kind, reason=reason, as_written=as_written, **extra)


def protocol_fault(protocol: Any) -> tuple[dict[str, Any] | None, _reading.Fault | None]:
    """``(protocol, None)`` as :func:`normalize_protocol` reads it, or ``(None, the first fault)``: the reason with the path
    of the part or entry it is about, so a repair leaves out that one and nothing found by matching words."""
    if not isinstance(protocol, dict):
        return None, _fault("protocol", "`protocol` must be a mapping (`grid`, `runs_per_setting`, `thresholds`, ...)",
                            "form", protocol)
    out: dict[str, Any] = dict(protocol)
    outputs = declared_outputs(protocol)
    grid = out.get("grid")
    if grid is not None:
        if not isinstance(grid, dict):
            return None, _fault("protocol.grid", "`protocol.grid` must map each parameter to the list of values it takes",
                                as_written=grid, required=True)
        fixed: dict[str, list[Any]] = {}
        for axis, values in grid.items():
            if _number(values) or (isinstance(values, str) and values.strip()):
                values = [values]
            fixed_values, why = _grid_values(axis, values)
            if why:
                return None, _fault(_reading.join("protocol.grid", axis), why, as_written=grid[axis], required=True)
            why = setting_names_a_result("grid", axis, fixed_values, outputs)
            if why:
                return None, _fault(_reading.join("protocol.grid", axis), why, "not_allowed", grid[axis], required=True)
            fixed[str(axis)] = fixed_values
        out["grid"] = fixed
    if "in_each_run" in out and not out["in_each_run"]:  # `{}` or null: no run compares anything inside it
        del out["in_each_run"]
    inside = out.get("in_each_run")
    if inside is not None:
        # What every run goes through together (core/in_run.py): all five temperatures one fit uses, every procedure applied
        # to the same simulated data. Not a setting of its own: each run is given the whole list.
        if not isinstance(inside, dict):
            return None, _fault("protocol.in_each_run", (
                "`protocol.in_each_run` must map each thing every run compares inside it (all its values in "
                "one run, on the same random numbers) to the list of those values"), as_written=inside, required=True)
        fixed_inside: dict[str, list[Any]] = {}
        for factor, values in inside.items():
            where = _reading.join("protocol.in_each_run", factor)
            fixed_values, why = _grid_values(factor, values, part="in_each_run")
            if why:
                return None, _fault(where, why, as_written=values, required=True)
            why = setting_names_a_result("in_each_run", factor, fixed_values, outputs)
            if why:
                return None, _fault(where, why, "not_allowed", values, required=True)
            seen_values = [json.dumps(float(v) if _number(v) else v) for v in fixed_values or []]
            if len(set(seen_values)) < len(seen_values):
                return None, _fault(where, (f"`protocol.in_each_run.{factor}` lists the same value twice: each value is "
                                            "compared once, so list every value one time"), "duplicate", values, required=True)
            if len(fixed_values or []) < 2:
                return None, _fault(where, (f"`protocol.in_each_run.{factor}` has one value: a single value is not "
                                            "compared; it is a fixed setting of the run"), as_written=values, required=True)
            if str(factor) in (out.get("grid") or {}):
                return None, _fault(where, (
                    f"`{factor}` is both a setting of `protocol.grid` (each value run on its own) and in "
                    "`protocol.in_each_run` (all its values in one run): it is one or the other"), "conflict",
                    {"protocol.grid": (out.get("grid") or {}).get(str(factor)), "protocol.in_each_run": values}, required=True)
            fixed_inside[str(factor)] = fixed_values or []
        out["in_each_run"] = fixed_inside
    subs = out.get("sub_studies")
    if subs is not None and out.get("optimisation") is not None and out.get("grid") is None:
        from . import optimisation_plan as _optim_rule

        return None, _fault("protocol.sub_studies", (
            "`protocol.sub_studies` cannot stand beside `protocol.optimisation`: "
            + _optim_rule.SCAN_PARTS_RULE + " (the settings of `protocol.optimisation.grid` each part varies, "
            "and the value it holds the others at)"), "conflict", subs)
    if subs is not None:
        fixed_subs, why = _sub_studies(subs, out.get("grid"), out.get("in_each_run"))
        if why:
            return None, _fault("protocol.sub_studies", why, as_written=subs, required=True)
        out["sub_studies"] = fixed_subs
    numerical = out.get("numerical_settings")
    if numerical is not None:
        fixed_numerical, fault = _numerical_settings_fault(numerical, out)
        if fault is not None:
            return None, fault
        out["numerical_settings"] = fixed_numerical
        # Each is a setting of the study at its one value (every cell carries it); its finer values are FI's check.
        out["grid"] = {**(out.get("grid") or {}), **{n: [s["search"]] for n, s in fixed_numerical.items()}}
    runs = out.get("runs_per_setting")
    if runs is not None and (not _number(runs) or runs < 1 or int(runs) != runs):
        return None, _fault("protocol.runs_per_setting", "`protocol.runs_per_setting` must be a whole number of at least 1",
                            as_written=runs)
    thresholds = out.get("thresholds")
    if thresholds is not None:
        if not isinstance(thresholds, dict) or not all(_number(v) for v in thresholds.values()):
            first = (next((k for k, v in thresholds.items() if not _number(v)), None)
                     if isinstance(thresholds, dict) else None)
            return None, _fault("protocol.thresholds" if first is None else _reading.join("protocol.thresholds", first),
                                THRESHOLD_IS_A_NUMBER,
                                as_written=thresholds if first is None else thresholds[first])
    if out.get("shared_draws") is not None and not isinstance(out["shared_draws"], bool):
        return None, _fault("protocol.shared_draws", "`protocol.shared_draws` must be true or false", "not_allowed",
                            out["shared_draws"], allowed=("true", "false"))
    for key in ("seed_policy", "ci_method", "failure_policy"):
        if out.get(key) is not None and not isinstance(out[key], str):
            return None, _fault(f"protocol.{key}", f"`protocol.{key}` must be text", as_written=out[key])
    precision = out.get("precision")
    if precision is not None:
        if not isinstance(precision, dict) or not _number(precision.get("target_half_width")) or not (
            0 < precision["target_half_width"] < 1
        ):
            return None, _fault("protocol.precision", (
                "`protocol.precision` must be a mapping with a `target_half_width` between 0 and 1 (for example 0.03)"),
                as_written=precision)
        for key in ("metric", "reason"):
            if precision.get(key) is not None and not isinstance(precision[key], str):
                return None, _fault(f"protocol.precision.{key}", f"`protocol.precision.{key}` must be text",
                                    as_written=precision[key])
    metrics = out.get("metrics")
    if metrics is not None:
        from . import metric_spec

        fixed_metrics, why = metric_spec.normalize(metrics)
        if fixed_metrics is None:
            # The fault is put at the entry that cannot be read on its own, so a request quotes that entry as written; a
            # reason about the list as a whole (no entry fails alone) stays at the list.
            for index, metric in enumerate(metrics if isinstance(metrics, list) else [], start=1):
                if metric_spec.normalize([metric])[0] is None:
                    return None, _fault(_reading.join("protocol.metrics", index), str(why), as_written=metric)
            return None, _fault("protocol.metrics", str(why), as_written=None)
        out["metrics"] = fixed_metrics
        # A result each run returns is never also one worked out after the runs: the analysis reads a derived name from its
        # formula, so the trials' value of the same name is never read and the result leaves the paper. On the stored
        # plans every such overlap came from a revision that added a derived result to the metrics, so the fault is put at
        # that metric entry (the reading leaves it out and the derived result stands).
        # Names are compared exactly, as the study's contract reads a result by its name (`a_b` and `ab` are two).
        derived = out.get("derived")
        derived_ids = {str(d.get("id")).strip() for d in derived if isinstance(d, dict) and d.get("id")} \
            if isinstance(derived, list) else set()
        for index, metric in enumerate(fixed_metrics, start=1):  # as read: one metric written alone is a list of one
            rid = str(metric.get("id") or "").strip() if isinstance(metric, dict) else ""
            if rid and rid in derived_ids:
                return None, _fault(_reading.join("protocol.metrics", index), (
                    f"`{rid}` is in `protocol.metrics` (a result each run returns) and also in `protocol.derived` (a "
                    "result worked out from the runs' results after they finish): a result is one or the other, so give "
                    f"`{rid}` in only one of them"), "duplicate", metric)
        if out.get("in_each_run"):
            out["metrics"] = [_mean_of_the_runs_that_have_it(m) for m in fixed_metrics]
    oracles = out.get("oracles")
    if oracles is not None:
        if isinstance(oracles, (str, dict)):
            oracles = [oracles]
        if not isinstance(oracles, list):
            return None, _fault("protocol.oracles", "`protocol.oracles` must be a list of checks (each with a `name` and a `check`)",
                                as_written=oracles)
        fixed_oracles: list[dict[str, Any]] = []
        for index, item in enumerate(oracles, start=1):
            where = _reading.join("protocol.oracles", index)
            if isinstance(item, str) and item.strip():
                item = {"name": item.strip(), "check": item.strip()}
            if not isinstance(item, dict) or not str(item.get("name") or "").strip():
                return None, _fault(where, f"`protocol.oracles` entry {index} has no `name`", as_written=item)
            for key in ("check", "kind", "reference"):
                value = item.get(key)
                if isinstance(value, (list, tuple, dict)):
                    # A reference written as a list of sources, a kind as ["symmetry"], a check as its steps: one line
                    # of text, as written (a shape the plan refused before, so no frozen protocol holds it).
                    from .oracle_check import _text
                    item = {**item, key: _text(value)}
                elif value is not None and not isinstance(value, str):
                    return None, _fault(where, f"`protocol.oracles` entry {index}: `{key}` must be text", as_written=item)
            for key in ("expected", "tolerance"):
                if isinstance(item.get(key), (dict, list, bool)):
                    return None, _fault(where, (f"`protocol.oracles` entry {index}: `{key}` must be a number (the engine "
                                                "judges the script's value against it)"), as_written=item)
            # A `case`, `measure` or `order` that is not usable is left out (the oracle is then read from the script's
            # own oracle(), as before) instead of refusing a plan, or dropping every oracle of a draft, over one field.
            if not isinstance(item.get("case"), dict):
                item = {k: v for k, v in item.items() if k != "case"}
            if not isinstance(item.get("measure"), str):
                item = {k: v for k, v in item.items() if k != "measure"}
            if isinstance(item.get("order"), bool) or not isinstance(item.get("order"), (int, float)):
                item = {k: v for k, v in item.items() if k != "order"}
            mode = item.get("tolerance_mode")
            if mode is not None and str(mode).strip().lower() not in ("absolute", "relative"):
                return None, _fault(where, f"`protocol.oracles` entry {index}: `tolerance_mode` must be `absolute` or `relative`",
                                    "not_allowed", item, allowed=("absolute", "relative"))
            fixed_oracles.append({**item, "name": str(item["name"]).strip()})
        out["oracles"] = fixed_oracles
    if out.get("acceptance") is not None:
        out["acceptance"] = _as_list(out["acceptance"])
    if out.get("criteria") is not None:
        # After the checks and the metrics: a criterion names a check, and may not name a headline number.
        from . import criteria as _criteria

        fixed_criteria, why = _criteria.normalize(out["criteria"], out)
        if fixed_criteria is None:
            return None, _fault("protocol.criteria", str(why))
        out["criteria"] = fixed_criteria
    if out.get("controls") is not None:
        # The study's own controls (core/controls.py): after the grid and the declared results, which each names.
        from . import controls as _controls

        fixed_controls, index, why = _controls.normalize(out["controls"], out)
        if fixed_controls is None:
            entries = out["controls"] if isinstance(out["controls"], list) else [out["controls"]]
            return None, _fault(_reading.join("protocol.controls", index) if index else "protocol.controls", str(why),
                                as_written=entries[index - 1] if index and index <= len(entries) else out["controls"])
        out["controls"] = fixed_controls
    if out.get("optimisation") is not None:
        # A search for the best design (core/optimisation_plan.py). A coarse scan before the search is the block's own
        # `grid`: a protocol is either a sweep or a search, never both.
        from . import optimisation_plan

        if out.get("in_each_run") is not None:
            return None, _fault("protocol.in_each_run", (
                "`protocol.in_each_run` cannot stand beside `protocol.optimisation`: the values every evaluation "
                "of a design goes through together go in `protocol.optimisation.in_each_run`"), "conflict",
                protocol.get("in_each_run"))
        if out.get("grid") is not None:
            return None, _fault("protocol.grid", (
                "`protocol.optimisation` and a top-level `protocol.grid` cannot both be given: a search for the "
                "best design puts the settings it compares, and a coarse scan run before it, in "
                "`optimisation.grid` (a design variable, or a condition also listed under `optimisation.fixed` "
                "with the value the search holds it at)"), "conflict", protocol.get("grid"))
        block, faults = optimisation_plan.block_faults(out["optimisation"])
        if block is None:
            return None, _fault(faults[0].path if faults else "protocol.optimisation",
                                optimisation_plan.ALSO.join(f.reason for f in faults),
                                faults[0].kind if faults else "unreadable", faults[0].as_written if faults else None,
                                required=bool(faults and faults[0].required))
        out["optimisation"] = block
    if "model" in out:
        model, why = normalize_model(out.pop("model"))
        if model is None:
            return None, _fault("protocol.model", str(why))
        # Last, so a cut of the protocol (the claim check shows its first few thousand characters) keeps the grid and
        # the checks, which a long list of equations would push out.
        out["model"] = model
    if isinstance(out.get("metrics"), list) and any(isinstance(m, dict) and m.get("reference") is not None
                                                    for m in out["metrics"]):
        # A metric's reference value is computed from the grid, the fixed settings and the thresholds, and must agree
        # with the plan's own known-answer checks: all in reach only now (core/reference_values.py).
        from . import reference_values

        found = reference_values.problems(out)
        if found:
            return None, _fault("protocol.metrics", found[0])
    return out, None


# A key of a mapping of equations by their ids: E1, e2, 3.
_EQ_KEY_RE = re.compile(r"^\s*E?\d+\s*$", re.IGNORECASE)


def _equations_by_id(equations: dict[Any, Any]) -> list[Any]:
    """A mapping of equation id to formula (or to the rest of the equation) as a list, each id written as E<n>."""
    out = []
    for key, value in equations.items():
        eid = str(key).strip().upper()
        eid = eid if eid.startswith("E") else f"E{eid}"
        out.append({**value, "id": eid} if isinstance(value, dict) else {"id": eid, "formula": value})
    return out


def _equations_from_text(equations: list[Any]) -> list[Any]:
    """``equations`` with each one written as a line of text ("E1: q = ...", or a formula alone) made a mapping with an
    ``id`` (the one it names, else the next free E<n>) and a ``formula``; the others as they were."""
    if not any(isinstance(item, str) for item in equations):
        return equations
    from .oracle_check import _EQ_ID_RE

    taken = {str(e.get("id")).strip().upper() for e in equations if isinstance(e, dict) and e.get("id") is not None}
    taken |= {m.group(1).upper() for m in (_EQ_ID_RE.match(e) for e in equations if isinstance(e, str)) if m}
    out: list[Any] = []
    for item in equations:
        if isinstance(item, str):
            if not item.strip():
                continue
            found = _EQ_ID_RE.match(item)
            if found:
                item = {"id": found.group(1).upper(), "formula": item[found.end():].strip()}
            else:
                n = 1
                while f"E{n}" in taken:
                    n += 1
                item = {"id": f"E{n}", "formula": item.strip()}
                taken.add(item["id"])
        out.append(item)
    return out

# The two things an equation of the model can be for, and the words a model writes for each.
ROLES = {"generates": "produces the data", "analyses": "analyses the results"}
_ROLE_WORDS = {
    "generates": "generates", "generate": "generates", "generating": "generates", "generation": "generates",
    "simulation": "generates", "simulates": "generates", "produces": "generates",
    "analyses": "analyses", "analyzes": "analyses", "analyse": "analyses", "analyze": "analyses",
    "analysis": "analyses", "analysing": "analyses", "analyzing": "analyses",
}


def normalize_model(model: Any) -> tuple[dict[str, Any] | None, str | None]:
    """``(model, None)`` when the plan's model block can be read, else ``(None, why)``.

    The model block (``protocol.model``) says what produces the numbers: ``summary`` (what model, in a sentence),
    ``assumptions``, ``holds_for`` (the range where it holds) and ``equations``, each with an ``id`` (E1, E2...), the
    ``formula`` as the source writes it, its ``role`` (``generates``: it produces the data; ``analyses``: it is used on
    the results) and its ``source`` (a source the quest retrieved, by its [n], or ``derivation`` with the steps in
    ``derivation``). Strict about form only: whether each source was really retrieved is for
    :func:`core.oracle_check.model_notes`, which needs the quest's sources."""
    if isinstance(model, str) and model.strip():
        # A sentence, as a plan written before the block had its parts could carry: kept as it was written (the frozen
        # protocol's hash depends on it), shown as the summary, and the plan notes that its equations are missing.
        return model, None
    if not isinstance(model, dict):
        return None, "`protocol.model` must be a mapping (`summary`, `assumptions`, `holds_for`, `equations`)"
    out: dict[str, Any] = dict(model)
    for key in ("summary", "holds_for"):
        if out.get(key) is not None and not isinstance(out[key], str):
            return None, f"`protocol.model.{key}` must be text"
        if isinstance(out.get(key), str):
            out[key] = out[key].strip()
    if out.get("assumptions") is not None:
        out["assumptions"] = _as_list(out["assumptions"])
    equations = out.get("equations")
    if equations is None:
        return out, None  # left out, not added: a block read back must hash as it was written
    # The shapes a model writes equations in besides a list of mappings, each refused before (so no frozen protocol holds
    # one) and read now instead of losing every equation: one text with a line per equation, a mapping of id to formula
    # ({"E1": "q = ...", "E2": "..."}), or a list of lines ("E1: q = ...").
    if isinstance(equations, str):
        from .oracle_check import _EQ_SPLIT_RE

        equations = [part for part in _EQ_SPLIT_RE.split(equations) if part.strip()]
    if isinstance(equations, dict) and equations and all(_EQ_KEY_RE.match(str(k)) for k in equations):
        equations = _equations_by_id(equations)
    if isinstance(equations, dict):
        equations = [equations]
    if not isinstance(equations, list):
        return None, "`protocol.model.equations` must be a list (each with an `id`, a `formula`, a `role` and a `source`)"
    equations = _equations_from_text(equations)
    fixed: list[dict[str, Any]] = []
    for index, item in enumerate(equations, start=1):
        if not isinstance(item, dict):
            return None, f"`protocol.model` equation {index} is not a mapping (`id`, `formula`, `role`, `source`)"
        eq = dict(item)
        if eq.get("formula") in (None, ""):
            # A formula written under another name (`equation`, `expression`): refused before, read now.
            other = next((k for k in ("equation", "expression", "eq", "latex") if isinstance(eq.get(k), str) and eq[k].strip()), None)
            if other:
                eq["formula"] = eq.pop(other)
        for key in ("id", "formula", "role", "source", "derivation"):
            value = eq.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (str, int, float))):
                return None, f"`protocol.model` equation {index}: `{key}` must be text"
            if eq.get(key) is not None:
                eq[key] = str(eq[key]).strip()
        if not eq.get("id"):
            return None, f"`protocol.model` equation {index} has no `id` (E1, E2, ...)"
        if eq["id"].isdigit():
            eq["id"] = f"E{eq['id']}"  # a bare number is the equation's number: a check cites it as E<n>
        if not eq.get("formula"):
            return None, f"`protocol.model` equation {eq['id']} has no `formula`"
        role = str(eq.get("role") or "").strip().lower()
        if role:
            eq["role"] = _ROLE_WORDS.get(role, role)
        fixed.append(eq)
    ids = [eq["id"] for eq in fixed]
    twice = sorted({i for i in ids if ids.count(i) > 1})
    if twice:
        return None, f"`protocol.model` names equation {', '.join(twice)} more than once"
    out["equations"] = fixed
    return out, None


def repair_model(model: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """A drafted model block with each equation that cannot be read left out (and an equation with no ``id`` given the
    next free one), and a sentence per change, so the plan says what happened; ``(None, notes)`` when the block itself
    cannot be read."""
    if not isinstance(model, dict) or not isinstance(model.get("equations"), (list, dict)):
        fixed, why = normalize_model(model)
        return fixed, ([] if fixed is not None else [
            f"the model behind the numbers (`protocol.model`) was left out of the plan because it could not be read "
            f"({why}); it is not used"
        ])
    equations = model["equations"]
    if isinstance(equations, dict) and equations and all(_EQ_KEY_RE.match(str(k)) for k in equations):
        equations = _equations_by_id(equations)
    equations = _equations_from_text(equations if isinstance(equations, list) else [equations])
    notes: list[str] = []
    taken = {str(e.get("id")).strip() for e in equations if isinstance(e, dict) and str(e.get("id") or "").strip()}
    kept: list[Any] = []
    for index, item in enumerate(equations, start=1):
        if isinstance(item, dict) and not str(item.get("id") or "").strip() and str(item.get("formula") or "").strip():
            n = 1
            while f"E{n}" in taken:
                n += 1
            item = {**item, "id": f"E{n}"}
            taken.add(f"E{n}")
            notes.append(f"equation {index} of the model had no id and is called E{n} in this plan")
        fixed, why = normalize_model({**model, "equations": [item]})
        label = str(item.get("id") or index).strip() if isinstance(item, dict) else str(index)
        if fixed is None:
            notes.append(f"equation {label} was left out of the model behind the numbers because it could not be read "
                         f"({why}); it is not used")
            continue
        if any(str(k.get("id")).strip() == label for k in kept):
            notes.append(f"a second equation called {label} was left out of the model behind the numbers: it has the same id "
                         "as an earlier one")
            continue
        kept.append(item)
    fixed, why = normalize_model({**model, "equations": kept})
    if fixed is None:
        return None, notes + [f"the model behind the numbers (`protocol.model`) was left out ({why}); it is not used"]
    return fixed, notes


#: The parts of the protocol that change what is measured: when one cannot be read, FI asks the plan's model to write it
#: (``Engine._ask_plan_for_the_parts``), and the note says so in these words.
ASKED_PARTS = ("grid", "sub_studies", "in_each_run", "metrics", "runs_per_setting", "precision")
ASK_MARK = "FI asks the plan's model to write"
PART_RULES = {
    "grid": "`protocol.grid`: the settings the experiment varies, as a mapping from each setting's name to the list of "
            "values it takes. Each list is non-empty and holds only numbers, or only names (text), never a mix: numbers "
            "such as [0.1, 0.2, 0.4], or names such as [euler, rk4]. Take the settings to vary from `variables.independent`, "
            "the method and the topic.",
    "sub_studies": "`protocol.sub_studies`: the separate parts of the study, a list; each entry has a `name` and `vary`, the "
                   "list of settings of `protocol.grid` that part crosses with one another (all their values), and "
                   "`hold`, a mapping from EVERY other setting of the grid that has more than one value to the value the part "
                   "keeps it at (one of that setting's values in `protocol.grid`); a setting a part neither varies nor "
                   "holds is refused, it does not stay at its first value. A setting that has no value of its own in a part "
                   "(it follows from the settings that part varies, or it plays no role there) goes in `not_set` instead, a "
                   "mapping from its name to a few words on what it is there (\"twice the width\", \"no noise in this part\"): "
                   "never `hold` it at a value the part does not really run at (when other parts do set it, a setting of the "
                   "grid with two words as its values must tell them from this one: held at one word here, and at the other word in "
                   "all of those parts alike). Every value of every setting of the grid is run "
                   "by some part: the setting is in the `vary` of at least one part, or the parts' `hold` values between "
                   "them cover all of its values (a value that no part varies or holds is never run, and the answer is "
                   "refused).",
    "in_each_run": "`protocol.in_each_run`: what every run goes through together, all its values in one run on the same "
                   "random numbers (one fit across all of them, every method applied to the same simulated data), as a "
                   "mapping from each such factor's name to the list of ALL its values: at least two, each listed once, "
                   "only numbers or only names. A factor listed here is not also a setting of `protocol.grid` (FI takes it "
                   "out of the grid: a grid setting is run on its own, once per value). Each value is a level of an input or an "
                   "alternative way to treat the same data, giving a different number for the SAME result; a quantity the run "
                   "returns is a `protocol.metrics` entry, never a value here.",
    "metrics": "`protocol.metrics`: a list; each entry has an `id` (the name the script gives the number), a `kind` "
               "(`proportion`, `mean`, or `largest` / `smallest` for the largest or smallest of several candidates, which "
               "also gives `over`: a list of `run`, `design` and settings, what the candidates are), an `estimand` (text: what "
               "the number estimates), a `unit` (text: what one independent observation is) and, optionally, `select_by` (for "
               "a largest or smallest picked on a separate sample: the name the run returns for the value it was picked on), "
               "`exact` (`true` only when the number is a count, or a share of counts, "
               "so it is the same in every run; `false` or left out for a measurement or any value worked out with decimal arithmetic) and a `label` (the reader's name for the number: words, its "
               "symbol in $...$ and its unit, e.g. `Activation energy $E_a$ (kJ/mol)`).",
    "runs_per_setting": "`protocol.runs_per_setting`: a whole number of at least 1.",
    "precision": "`protocol.precision`: a mapping with `target_half_width`, a number between 0 and 1, and optionally "
                 "`metric` and `reason` (text).",
    # The plan's ledger parts (core/plan_ledger.py, core/plan_steps.py): asked once, never a stop.
    "simplifications": "`protocol.simplifications`: a list; each entry has an `id` (X1, X2, ...), `replaces` (what the topic "
                       "asks for that the plan leaves out or approximates), `because` (why), `effect` (what this could change "
                       "in the result) and `probe` (one sentence: how a run could show whether it matters).",
    "definitions": "`protocol.definitions`: a list with an entry for every metric: `metric` (its id), `defined_as` (one "
                   "line), `source` (the [n] of a source listed in the plan), `quote` (the passage of that source that states "
                   "the definition, word for word) and `differs` (empty, or the id of a `simplifications` entry when you "
                   "define it differently; then leave `quote` empty if you have no source for your own definition).",
    "value_meanings": "`protocol.value_meanings`: a mapping of each setting named below to a mapping of each of its values to "
                      "what that value is, in at most 15 words with the numbers that set it apart from the others, for a reader "
                      "who has only the paper (never the name again).",
    "tables": "`protocol.tables`. " + _asked_tables.DIRECTIVE_TEXT + " When a table needs a result that `protocol.metrics` does "
              "not have and each run can give, write that result's entry of `protocol.metrics` (`id`, `kind`, `estimand`, "
              "`unit`) in the same answer: it is added to the plan.",
    # A known-answer check on a number the plan declares as an average over trials (core/mc_error.py): asked once.
    "per_trial": "`protocol.oracles`, for each check named below and nothing else about it: does it hold in every "
                 "single trial, or only on average over trials? Write each as `{\"name\": \"<the check's name>\", "
                 "\"per_trial\": true}` when it must hold in every single trial, or `\"per_trial\": false` when it holds "
                 "only on average over trials (a false discovery rate at most q, an error rate at most alpha; a check that says nothing is read as an average). FI takes "
                 "only `per_trial` from your answer.",
    "steps": "`protocol.model.steps`: a list of step cards; each has an `id` (S1, S2, ...), `name`, `does`, `inputs` (a "
             "mapping of each input's name to its unit), `output`, and optionally `uses` (equation ids of the model), "
             "`source`, `example` and `relations`. Write the model's other keys again unchanged.",
}


def plan_labels(protocol: Any) -> dict[str, str]:
    """The reader's name for each quantity the plan names, by the name the code uses for it: the ``label`` of a
    ``protocol.metrics`` entry (an output) and ``protocol.labels`` (``{name: label}``, a setting of the grid or any other
    input). A label is words, the symbol in ``$...$`` and the unit (``Activation energy $E_a$ (kJ/mol)``). Both are
    optional, nothing gates on them, and an old plan without them gives ``{}``; an entry that is not text is skipped."""
    out: dict[str, str] = {}
    if not isinstance(protocol, dict):
        return out
    labels = protocol.get("labels")
    if isinstance(labels, dict):
        for name, label in labels.items():
            if isinstance(label, str) and label.strip() and str(name).strip():
                out[str(name).strip()] = " ".join(label.split())
    metrics = protocol.get("metrics")
    for metric in metrics if isinstance(metrics, list) else [metrics] if isinstance(metrics, dict) else []:
        if not isinstance(metric, dict):
            continue
        name, label = str(metric.get("id") or "").strip(), metric.get("label")
        if name and isinstance(label, str) and label.strip():
            out.setdefault(name, " ".join(label.split()))
    return out


def plan_names(protocol: Any) -> set[str]:
    """Every name the plan gives a quantity the code handles: the grid's and ``in_each_run``'s settings, the metrics'
    ids, the names ``protocol.labels`` labels and the inputs of the model's step cards. A figure axis labelled with one
    of these shows the code's name, not the reader's."""
    names: set[str] = set(plan_labels(protocol))
    if not isinstance(protocol, dict):
        return names
    for key in ("grid", "in_each_run"):
        if isinstance(protocol.get(key), dict):
            names |= {str(k).strip() for k in protocol[key] if str(k).strip()}
    metrics = protocol.get("metrics")
    for metric in metrics if isinstance(metrics, list) else []:
        if isinstance(metric, dict) and str(metric.get("id") or "").strip():
            names.add(str(metric["id"]).strip())
    model = protocol.get("model")
    steps = model.get("steps") if isinstance(model, dict) else None
    for step in steps if isinstance(steps, list) else []:
        inputs = step.get("inputs") if isinstance(step, dict) else None
        if isinstance(inputs, dict):
            names |= {str(k).strip() for k in inputs if str(k).strip()}
    return names


def part_request(topic: str, unread: dict[str, str]) -> str:
    """The request FI makes of the plan's model, in place of asking a person, for each protocol part that could not be read:
    the sentence that says what could not be read (quoted) and the rule the part must meet. Nothing else may change."""
    lines = [f"- {PART_RULES[part]}\n  {'What could not be read' if part in ASKED_PARTS else 'What is missing or wrong'}: {why}"
             for part, why in unread.items() if part in PART_RULES]
    lead = ("Parts of this plan's protocol could not be read, so the experiment would not run what the study needs."
            if any(part in ASKED_PARTS for part in unread) else
            "The plan has not yet said, for its known-answer checks, whether each holds in every single trial or only on "
            "average over trials." if set(unread) == {"per_trial"} else
            "Parts of this plan's protocol are missing or incomplete, so the plan does not say what it leaves out, how its "
            "metrics are defined, what its settings' names stand for or which tables it gives.")
    if "per_trial" in unread and set(unread) != {"per_trial"}:
        lead += (" The plan has also not yet said, for its known-answer checks, whether each holds in every single trial or "
                 "only on average over trials.")
    return (
        f"{lead} Write "
        f"each of them again in the design block, from the plan and the topic: “{' '.join(str(topic or '').split())[:600]}”.\n"
        + "\n".join(lines)
        + "\nChange nothing else in the plan: not a check, a threshold, a tolerance or a criterion, and not a part of the "
        "protocol that could be read.")


def grid_request(topic: str, problem: str) -> str:
    """The request FI makes of the plan's model when ``protocol.grid`` holds more settings than FI lists (``problem``, from
    :func:`core.optimise_search.grid_too_large`: the plan's own arithmetic). It says how the grid is run and what the plan
    can do; it chooses nothing for the plan."""
    return (
        "The experiment in this plan cannot run as written: " + problem + ". The topic: “"
        + " ".join(str(topic or "").split())[:600] + "”.\n"
        "How the grid is run:\n"
        "- FI runs every combination of the values of the settings in `protocol.grid`: each setting multiplies every other.\n"
        "- Settings that belong to separate parts of the study (each varied on its own, for example one study per method) "
        "must not be crossed with one another: together they multiply into a count nobody can run. Divide them in "
        "`protocol.sub_studies` instead.\n"
        "Rewrite the plan's settings so the study fits, in any of these ways:\n"
        "- keep every setting and its values in `protocol.grid`, and write `protocol.sub_studies`: one entry for each separate "
        "part of the study, with a `name`, `vary` (the settings that part crosses with one another) and `hold` (the value it "
        "keeps EVERY other setting of `protocol.grid` at: one of that setting's values). A setting can be in several parts, "
        "and a setting can be held at a different value in each part. The study then has the settings of each part, not "
        "every combination of all of them, and no comparison is lost;\n"
        "- fix at one value, in `protocol.constants`, a setting that has a single value already;\n"
        "- move a factor that each run compares inside it (all its values in one run) to `protocol.in_each_run`, where its "
        "values do not multiply the settings;\n"
        "- or give a setting fewer values.\n"
        "Write `protocol.grid` again, with `protocol.sub_studies` if you divide it, and `protocol.constants` and "
        "`protocol.in_each_run` as they must now be (each whole). "
        "Change nothing else in the plan.")


def exact_fraction(value: Any) -> float | None:
    """The fraction ``value`` is the rounding of (0.6667 is two thirds, 0.1429 a seventh), written to four decimals or more;
    ``None`` for any other number and for a fraction already exact."""
    if not isinstance(value, float):
        return None
    digits = len(repr(value).partition(".")[2]) if "e" not in repr(value) else 0
    for q in (3, 6, 7, 9) if 4 <= digits < 15 else ():
        n = round(value * q)
        if n % q and round(n / q, digits) == value:
            return n / q
    return None


def with_exact_fractions(protocol: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``(protocol, notes)`` with each threshold and constant that is a rounded fraction made exact, one sentence each. A
    limit of two thirds kept as 0.6667 calls 20 of 30 below it: four of thirteen cases in one paper were not cases."""
    out, notes = dict(protocol), []
    for part in ("thresholds", "constants"):
        for name, value in (out.get(part) or {}).items() if isinstance(out.get(part), dict) else ():
            exact = exact_fraction(value)
            if exact is not None:
                out[part] = {**out[part], name: exact}
                notes.append(f"`{name}` was written {value!r}, a rounded fraction; FI keeps the fraction itself, so a value exactly "
                             "at it is judged right")
    return out, notes


def repair_protocol(protocol: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """``(protocol, notes)``: ``protocol`` with each part or entry that cannot be checked left out, and a sentence per one
    saying so.

    A model asked for a protocol writes what it means in the shape it likes (a real quest wrote the thresholds as prose
    where numbers were asked for), and one such key used to cost the whole plan: the design was refused and drafted again
    without a plan. A draft is repaired instead, entry by entry (:func:`read_protocol`), and the plan says which were left
    out, so a person reads it and puts them right; a protocol that a person has edited in ``plan.md`` is still refused with
    the reason (:func:`normalize_protocol` is strict). ``(None, notes)`` only when the protocol is not a mapping at all."""
    reading, notes = _repair_protocol(protocol)
    return reading.kept, notes


def read_protocol(protocol: Any, base: Any = None) -> _reading.Reading:
    """``protocol`` (a model's answer, shaped like ``design.protocol``) read entry by entry: what is kept, each fault at the
    path of the part or entry it is about, and each part moved unchanged into an empty place (a search's scan written
    beside its block). One entry that cannot be read costs that entry: an oracle, a threshold, a numerical setting, a
    sub-study, a metric, a constraint of a search. A part written twice is kept once when the two are the same, and is a
    ``conflict`` (both versions in ``as_written``) when they differ. Only an answer that is not a mapping is
    ``nothing_read``. ``base``: the plan's own protocol, or ``None``; it is not merged in (a caller decides what of the
    plan to keep for a fault)."""
    return _reading.read_answer(protocol, base, lambda answer, _base: _repair_protocol(answer)[0], root="protocol")


def read_protocol_with_notes(protocol: Any) -> tuple[_reading.Reading, list[str]]:
    """``(reading, notes)``: :func:`read_protocol` and, with it, the sentence :func:`repair_protocol` gives for each part left
    out or moved (the plan says them to a person; the reading names each fault at its path)."""
    return _repair_protocol(protocol)


def _same(a: Any, b: Any) -> bool:
    """Whether two versions of a part are the same, as written."""
    try:
        return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return a == b


def _repair_protocol(protocol: Any) -> tuple[_reading.Reading, list[str]]:
    """``(reading, notes)`` of :func:`read_protocol` and :func:`repair_protocol`."""
    if not isinstance(protocol, dict):
        fault = _fault("protocol", "the protocol was not a mapping of names to values", "form", protocol)
        return (_reading.Reading(kept=None, faults=[fault], nothing_read=True),
                ["the protocol was not a mapping of names to values and was left out"])
    out = dict(protocol)
    notes: list[str] = []
    faults: list[_reading.Fault] = []
    moved: list[_reading.Moved] = []
    from .optimisation_plan import _size

    for _ in range(64 + _size(out)):  # each round leaves out one entry or part, so this many rounds always end it
        fixed, fault = protocol_fault(out)
        if fault is None:
            return _reading.Reading(kept=fixed, faults=faults, moved=moved), notes
        why = fault.reason
        steps = _reading.split(fault.path)
        key = str(steps[1]) if len(steps) > 1 else ""
        if key not in out:  # (every fault names a part of the protocol it read; kept for safety)
            faults.append(fault)
            return (_reading.Reading(kept=None, faults=faults, moved=moved),
                    notes + [f"the protocol could not be repaired ({why})"])
        block = out.get("optimisation") if isinstance(out.get("optimisation"), dict) else None
        if key in ("sub_studies", "in_each_run", "numerical_settings") and block is not None and fault.kind == "conflict" \
                and len(steps) == 2:
            # A search's scan parts, or what each of its evaluations goes through, written beside the block: moved into it
            # when the block has none; kept once when the block's own is the same; a conflict when they differ.
            to = f"protocol.optimisation.{key}"
            if block.get(key) is None:
                out["optimisation"] = {**block, key: out[key]}
                moved.append(_reading.Moved(f"protocol.{key}", to))
                notes.append(f"`protocol.{key}` was moved into `protocol.optimisation.{key}`: a search for the best design "
                             "keeps it in its own block")
            elif _same(block[key], out[key]):
                moved.append(_reading.Moved(f"protocol.{key}", to, into_empty=False))  # the same part twice: kept once
            else:
                faults.append(_fault(f"protocol.{key}", (
                    f"`protocol.{key}` is written beside the search's block, which has its own `{key}`, and the two "
                    "differ: a search keeps it in its block, so say which is meant"), "conflict",
                    {f"protocol.{key}": out[key], to: block[key]}))
                notes.append(f"`protocol.{key}` was left out: the search's block has its own `{key}`, and the two differ "
                             f"(beside the block: {_reading.shown(out[key], 300)}; in the block: "
                             f"{_reading.shown(block[key], 300)})")
            del out[key]
            continue
        if key == "grid" and block is not None and fault.kind == "conflict" and len(steps) == 2:
            to = "protocol.optimisation.grid"
            if block.get("grid") is None:
                out["optimisation"] = {**block, "grid": out["grid"]}
                moved.append(_reading.Moved("protocol.grid", to))
                notes.append("the sweep in `protocol.grid` was moved into `protocol.optimisation.grid`: a search for "
                             "the best design runs it as a coarse scan first, then searches from its best point")
            elif _same(block["grid"], out["grid"]):
                moved.append(_reading.Moved("protocol.grid", to, into_empty=False))
            else:
                faults.append(_fault("protocol.grid", (
                    "`protocol.grid` is written beside the search's block, whose coarse scan "
                    "(`protocol.optimisation.grid`) differs from it: a search has no separate sweep, so say which is meant"),
                    "conflict", {"protocol.grid": out["grid"], to: block["grid"]}))
                notes.append("`protocol.grid` was left out: a search for the best design has no separate sweep (its "
                             f"coarse scan is `protocol.optimisation.grid`), and the two differ (the sweep: "
                             f"{_reading.shown(out['grid'], 300)}; the scan: {_reading.shown(block['grid'], 300)})")
            del out["grid"]
            continue
        if key == "numerical_settings" and isinstance(out["numerical_settings"], dict) and len(steps) > 2 \
                and len(out["numerical_settings"]) > 1:
            # One numerical setting that cannot be read is left out, not every one of them.
            name = str(steps[2])
            if name in {str(n) for n in out["numerical_settings"]}:
                faults.append(fault)
                notes.append(f"the numerical setting `{name}` was left out of `protocol.numerical_settings` because it "
                             f"could not be read ({why}); the others are run again at their finer values")
                out["numerical_settings"] = {n: v for n, v in out["numerical_settings"].items() if str(n) != name}
                continue
        if key == "sub_studies" and isinstance(out["sub_studies"], list) and fault.kind != "together":
            # One part of the study that cannot be read is left out alone, when the parts that can be read still run every
            # value of every setting of the grid between them (the rule is asked of them as of any list of parts).
            grid_now = (protocol_fault({k: v for k, v in out.items() if k in ("grid", "in_each_run")})[0] or {})
            _kept, entry_faults = sub_study_faults(out["sub_studies"], grid_now.get("grid"), grid_now.get("in_each_run"))
            entry_faults = [f for f in entry_faults if len(_reading.split(f.path)) > 2]
            bad = {_reading.split(f.path)[2] for f in entry_faults}
            entries = [e for i, e in enumerate(out["sub_studies"], start=1) if i not in bad]
            if entries and bad and not sub_study_faults(entries, grid_now.get("grid"), grid_now.get("in_each_run"))[1]:
                faults.extend(entry_faults)
                notes.extend(f"an entry of `protocol.sub_studies` was left out of the plan because it could not be read "
                             f"({f.reason}); the other parts of the study are kept, and they run every value of every "
                             "setting between them" for f in entry_faults)
                out["sub_studies"] = entries
                continue
        if key == "in_each_run" and isinstance(out["in_each_run"], dict) and len(steps) == 3 and fault.kind == "unreadable":
            # A setting with one value, beside others that each run does compare, is a number the study holds: it goes with the
            # plan's constants and the comparison stays. (Alone, it may be a comparison whose other values were not written, so
            # the plan is asked.)
            inside_now = out["in_each_run"]
            name = next((n for n in inside_now if str(n) == str(steps[2])), None)
            others = {n: v for n, v in inside_now.items() if n != name}
            values = inside_now.get(name)
            constants = out.get("constants") if isinstance(out.get("constants"), dict) else {}
            if (isinstance(values, list) and len(values) == 1 and _grid_values(name, values)[1] is None
                    and any(isinstance(v, list) and len(v) > 1 for v in others.values()) and out.get("constants", {}) == constants):
                out["in_each_run"] = others
                held = {str(n) for part in (constants, out.get("grid"), out.get("numerical_settings")) if isinstance(part, dict)
                        for n in part}
                if str(name) not in held:
                    out["constants"] = {**constants, str(name): values[0]}
                    moved.append(_reading.Moved(_reading.join("protocol.in_each_run", str(name)),
                                                _reading.join("protocol.constants", str(name))))
                    notes.append(f"`{name}` has one value, which nothing is compared with, so it was moved from "
                                 "`protocol.in_each_run` to `protocol.constants`; what each run compares is kept")
                else:
                    faults.append(fault)
                    notes.append(f"`{name}` (written as {_reading.shown(values[0], 80)}) was left out of "
                                 f"`protocol.in_each_run` ({why}): the plan gives it elsewhere, and that is what is used; "
                                 "what each run compares is kept")
                continue
        if key == "metrics":
            # A reference value that cannot be used is left out, not the metric it belongs to.
            from . import reference_values

            without, note = reference_values.without_bad_reference(out, why)
            if without is not None:
                out = without
                faults.append(fault)
                notes.append(note)
                continue
            # A metric that is also a derived result is left out, not the list it is in: the derived result stands.
            listed_now = [out["metrics"]] if isinstance(out["metrics"], dict) else out["metrics"]
            if fault.kind == "duplicate" and len(steps) == 3 and isinstance(steps[2], int) and isinstance(listed_now, list) \
                    and 1 <= steps[2] <= len(listed_now):
                faults.append(fault)
                if len(listed_now) > 1:
                    notes.append(f"a `protocol.metrics` entry was left out of the plan: {why}")
                    out["metrics"] = [m for i, m in enumerate(listed_now, start=1) if i != steps[2]]
                else:  # the study keeps a result each run returns: the derived entry of that name goes instead
                    name = str(listed_now[0].get("id") or "").strip() if isinstance(listed_now[0], dict) else ""
                    notes.append(f"a `protocol.derived` entry was left out of the plan, because the result is the plan's "
                                 f"only metric: {why}")
                    out["derived"] = [d for d in out.get("derived") or []
                                      if not (isinstance(d, dict) and str(d.get("id") or "").strip() == name)]
                continue
            # One metric the check refuses is left out, not the list it is in.
            from . import metric_spec

            kept, partial, dropped = metric_spec.repair_parts(out["metrics"])
            if kept and (partial or dropped):
                listed = out["metrics"] if isinstance(out["metrics"], list) else [out["metrics"]]
                kept_ids = {str(m.get("id")) for m in kept if isinstance(m, dict)}
                for index, metric in enumerate(listed, start=1):  # each metric left out, at its own place in the list
                    ident = str(metric.get("id")) if isinstance(metric, dict) else None
                    if ident is None or ident not in kept_ids:
                        alone = metric_spec.normalize([metric])[1]
                        faults.append(_fault(_reading.join("protocol.metrics", index), str(alone or why), as_written=metric))
                for ident, parts, reason in partial:
                    at = next((i for i, m in enumerate(listed, start=1) if isinstance(m, dict) and str(m.get("id")) == ident), None)
                    faults.append(_fault(_reading.join("protocol.metrics", at) if at else "protocol.metrics", reason))
                out["metrics"] = kept
                notes.extend(
                    f"the `protocol.metrics` entry `{ident}` is kept without its {parts}, which could not be checked "
                    f"({reason})"
                    for ident, parts, reason in partial
                )
                notes.extend(
                    f"a `protocol.metrics` entry was left out of the plan because it could not be checked ({reason}); "
                    "the metrics that could be read are used"
                    for reason in dropped
                )
                continue
        if key == "thresholds" and isinstance(out["thresholds"], dict):
            # Likewise one threshold, not the block: a real plan listed a sweep of five cut-offs under one name beside
            # the numeric headline threshold, and lost both.
            kept_t = {name: v for name, v in out["thresholds"].items() if _number(v)}
            left_out = [name for name in out["thresholds"] if name not in kept_t]
            if kept_t and left_out:
                faults.extend(_fault(_reading.join("protocol.thresholds", name), f"the threshold `{name}` is not one number: {THRESHOLD_IS_A_NUMBER}",
                                     as_written=out["thresholds"][name]) for name in left_out)
                out["thresholds"] = kept_t
                notes.extend(
                    f"the threshold `{name}` was left out of `protocol.thresholds` because it is not one number "
                    f"({out_value!r}); it is not used"
                    for name, out_value in ((n, protocol["thresholds"][n]) for n in left_out)
                )
                continue
        if key == "criteria":
            # One criterion that cannot be computed is left out, not the list it is in.
            from . import criteria as _criteria

            kept_c, dropped_c = _criteria.repair(out["criteria"], {k: v for k, v in out.items() if k != "criteria"})
            notes.extend(dropped_c)
            faults.append(fault)
            if kept_c:
                out["criteria"] = kept_c
                continue
            del out[key]
            continue
        if key == "optimisation":
            # One part of a search for the best design that cannot be read is left out, not the block.
            from . import optimisation_plan

            block_reading, block_notes, usable = optimisation_plan._repair_block(out["optimisation"])
            notes.extend(block_notes)
            faults.extend(block_reading.faults)
            if usable:
                out["optimisation"] = block_reading.kept
                continue
            del out[key]
            continue
        if key == "oracles" and isinstance(out["oracles"], list):
            # One check that cannot be read is left out, not every check of the plan: a real plan lost all three of its
            # checks over one field, and the engine then asked for new ones that said nothing of where their values came from.
            kept_o: list[Any] = []
            for index, item in enumerate(out["oracles"], start=1):
                one, fault_one = protocol_fault({"oracles": [item]})
                if one is not None:
                    kept_o.append(item)
                    continue
                label = (str(item.get("name") or "").strip() if isinstance(item, dict) else "") or f"number {index}"
                reason = (fault_one.reason if fault_one else "").replace("`protocol.oracles` entry 1: ", "").replace(
                    "`protocol.oracles` entry 1 ", "")
                faults.append(_fault(_reading.join("protocol.oracles", index), reason,
                                     fault_one.kind if fault_one else "unreadable", item))
                notes.append(f"the check {label!r} was left out of `protocol.oracles` because it could not be read "
                             f"({reason}); it is not used")
            if len(kept_o) < len(out["oracles"]):
                if kept_o:
                    out["oracles"] = kept_o
                else:
                    del out["oracles"]
                continue
        if key == "controls" and isinstance(out["controls"], list):
            # One control that cannot be judged is left out, not every control of the plan (a plan with none is valid).
            from . import controls as _controls

            base = protocol_fault({k: v for k, v in out.items() if k != "controls"})[0] or out
            kept_k: list[Any] = []
            for index, item in enumerate(out["controls"], start=1):
                reason = _controls.entry_fault(index, item, base)
                if reason is None:
                    kept_k.append(item)
                    continue
                faults.append(_fault(_reading.join("protocol.controls", index), reason, as_written=item))
                notes.append(_controls.left_out_note(index, item, reason))
            if len(kept_k) < len(out["controls"]):
                if kept_k:
                    out["controls"] = kept_k
                else:
                    del out["controls"]
                continue
        if key == "model":
            # One equation that cannot be read is left out, not the model it is part of.
            fixed_model, model_notes = repair_model(out["model"])
            notes.extend(model_notes)
            faults.append(fault)
            if fixed_model is not None:
                out["model"] = fixed_model
                continue
            del out[key]
            continue
        faults.append(fault)
        if key == "grid":
            notes.append(
                f"The settings to sweep (`protocol.grid`) could not be read ({why}), so the plan has no settings to vary yet. "
                f"{ASK_MARK} them before the experiment runs; if that fails, the quest stops."
            )
        elif key in ASKED_PARTS:
            notes.append(f"`protocol.{key}` was left out of the plan because it could not be checked ({why}); "
                         f"{ASK_MARK} it before the experiment runs.")
        else:
            notes.append(f"`protocol.{key}` was left out of the plan because it could not be checked ({why}); it is not used")
        del out[key]
    return _reading.Reading(kept=None, faults=faults, moved=moved), notes


def _bullets(items: Any, empty: str) -> str:
    rows = _as_list(items)
    return "\n".join(f"- {row}" for row in rows) if rows else empty


def _literature_lines(items: Any) -> str:
    rows: list[str] = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                source = str(item.get("source") or item.get("title") or "").strip()
                says = str(item.get("says") or item.get("finding") or "").strip()
                if source and says:
                    rows.append(f"- **{source}**: {says}")
                elif source or says:
                    rows.append(f"- {source or says}")
            elif str(item).strip():
                rows.append(f"- {str(item).strip()}")
    elif isinstance(items, str) and items.strip():
        rows.append(items.strip())
    return "\n".join(rows) or "- (the model named no source that bears on this topic)"


MODEL_HEADING = "The model behind the numbers"
SOURCES_HEADING = "The sources this quest found"


def _sources_lines(sources: list[dict[str, str]] | None) -> list[str]:
    """The numbered list of the sources the quest retrieved, as a check or an equation cites them ([n]). Not read back."""
    from . import oracle_check

    rows = oracle_check.sources_block(sources or [])
    if not rows:
        return []
    return [f"## {SOURCES_HEADING}", "",
            "> A check's expected value or an equation of the model can cite one of these by its number ([2]); a source "
            "that is not listed here does not count.", "", *rows, ""]


def _flat(text: Any) -> str:
    """``text`` on one line with no backtick, so nothing in it can open a fence above the design block."""
    return " ".join(str(text if text is not None else "").replace("`", "'").split())


def _inline(text: Any) -> str:
    """``text`` on one line, as a code span (a formula's ``_`` and ``*`` are not emphasis)."""
    flat = _flat(text)
    return f"`{flat}`" if flat else ""


def _model_lines(protocol: Any) -> list[str]:
    """The readable form of the protocol's model and checks, for the section above the design block. Nothing here is
    read back: the block below is what runs, so an edit belongs there."""
    from . import oracle_check

    if not isinstance(protocol, dict):
        return []
    # Read as the engine reads it: a part written under another key (`description`, `governing_equations` ...) is shown.
    model = oracle_check.model_view(protocol.get("model"))
    oracles = oracle_check.declared(protocol)
    if model is None and not oracles:
        return []
    lines = [f"## {MODEL_HEADING}", "",
             f"> Shown from the design block below (`protocol.model` and `protocol.oracles`); edit it there.", ""]
    if model is None:
        lines += ["- (the plan does not say what model produces the numbers, what it assumes, or its equations: "
                  "add `model` to the protocol below)", ""]
    else:
        lines.append(f"**What produces the numbers:** {_flat(model.get('summary')) or '(not written)'}")
        lines.append("")
        assumptions = [_flat(a) for a in model.get("assumptions") or []]
        lines.append("**What it assumes:** " + ("; ".join(assumptions) if assumptions else "(not written)"))
        lines.append("")
        lines.append(f"**Where it holds:** {_flat(model.get('holds_for')) or '(not written)'}")
        lines.append("")
        equations = model.get("equations") or []
        lines.append("**Its equations:**")
        lines.append("")
        if not equations:
            lines.append("- (none written)")
        for eq in equations:
            role = ROLES.get(str(eq.get("role") or ""), f"role not given ({eq.get('role')})" if eq.get("role") else "role not given")
            source = _flat(eq.get("source")) or "no source given"
            if eq.get("derivation"):
                source += f": {_flat(eq['derivation'])}"
            lines.append(f"- **{eq.get('id')}** ({role}): {_inline(eq.get('formula'))}. Source: {source}")
        lines.append("")
    if oracles:
        lines.append("**The checks against known answers, and where each expected value comes from:**")
        lines.append("")
        for oracle in oracles:
            kind = oracle_check.KINDS.get(oracle_check.kind_of(oracle) or "", "")
            written = oracle_check.kind_written(oracle)
            kind = kind or (f"kind not recognised ({written})" if written else "kind not given")
            expected = oracle.get("expected")
            reference = _flat(oracle_check.reference_of(oracle)) or "(not said)"
            # How the number is computed: FI applies this formula to what the simulation returns on the check's case.
            case, measure = oracle.get("case"), oracle.get("measure")
            computed = (f"; computed as {_inline(measure)} from what the simulation returns on "
                        f"{_inline(', '.join(f'{k}={v}' for k, v in case.items()) or 'its default settings')}"
                        if isinstance(case, dict) and isinstance(measure, str) and measure.strip() else
                        "; its number is the script's own (it names no `case` and `measure` FI can run)")
            lines.append(f"- **{str(oracle['name']).strip()}**, {kind}: expects {expected if expected is not None else '(no value)'}"
                         f"{computed}; from: {reference}")
        lines.append("")
    return lines


CRITERIA_HEADING = "How we will judge whether the code got better"


def _criteria_lines(protocol: Any) -> list[str]:
    """The readable form of the protocol's criteria (``core/criteria.py``). Not read back: the block below is what runs."""
    from . import criteria as _criteria

    if not isinstance(protocol, dict):
        return []
    items = _criteria.declared(protocol)
    lines = [f"## {CRITERIA_HEADING}", "",
             "> Checks of correctness, never the study's own finding. FI computes each one itself after every run of the "
             "code and keeps the result in `.fi/criteria_history.jsonl`; they are fixed with the protocol before the "
             "first full run. Shown from `criteria` in the design block below; edit it there.",
             "> When one is not met after a run, FI changes the simulation one small step at a time (at most "
             "`engine.improve_rounds` times, 3 unless set) and keeps a change only when it makes a check better and "
             "none worse by more than that check's own tolerance; the study's own results never choose the version, "
             "and every round is in `code/CHANGELOG.md`.", ""]
    if not items:
        lines.append("- (none: FI records every run as having no criterion, so a later change to the code cannot be "
                     "shown to be better; add `criteria` to the protocol below)")
    lines += [f"- {_criteria.describe(c, protocol)}" for c in items]
    return lines + [""]


RETURNS_HEADING = "What the study returns"
_RESULT_ROLE_WORDS = {"result": "a measured result", "reference": "a theory or reference value", "timing": "a measured time",
               "physical_bound": "a number that may sit exactly at the end of its range",
               "diagnostic": "kept for checking, not reported as a finding"}


def _returns_lines(protocol: Any) -> list[str]:
    """What each result is and what it changes with, in plain words, from the roles the plan carries
    (``core/contract_parts.py``). Not read back: the block below is what runs. Nothing for a plan that names no role."""
    if not isinstance(protocol, dict):
        return []
    metrics = [m for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("role")]
    if not metrics:
        return []
    from . import contract as _contract

    lines = [f"## {RETURNS_HEADING}", ""]
    roles = _contract.raw_roles(protocol)
    for m in metrics:
        dep = m.get("depends_on")
        role = roles.get(str(m.get("id")), str(m["role"]))
        lines.append(f"- `{m['id']}`: {_RESULT_ROLE_WORDS.get(role, role)}"
                     + (", compared with the plan's formula for it" if _contract.own_formula(m) else "")
                     + ("; may change with " + ", ".join(f"`{s}`" for s in dep) if isinstance(dep, list) and dep else
                        "; changes with none of the settings" if isinstance(dep, list) else "")
                     + ("; computed afterwards from the runs" if m.get("returned") == "afterwards" else "")
                     + _shape_words(m) + _bound_words(m.get("range")))
    for d in protocol.get("derived") or []:
        if isinstance(d, dict) and d.get("id"):
            lines.append(f"- `{d['id']}`: " + ("a theory or reference value FI computes from `" + str(d["formula"]) + "`"
                                                 if d.get("formula") else "computed afterwards from "
                                                 + ", ".join(f"`{i}`" for i in d.get("inputs") or [])))
    for n in protocol.get("named_results") or []:
        if isinstance(n, dict) and n.get("id"):
            lines.append(f"- `{n['id']}`: " + ("only another name for " +", ".join(f"`{i}`" for i in n.get("of") or [])
                                              + " (each is reported as it is declared; no number of this name is computed)"
                                              if n.get("answer") == "label" else
                                              f"a reference value from equation {n['equation']} of the model (not checked)"
                                              if n.get("equation") else "a number the simulation is said to return (nothing requires it)"))
    for c in protocol.get("comparisons") or []:
        if isinstance(c, dict) and c.get("result"):
            lines.append(f"- compared: `{c['result']}` between values of `{c.get('across')}` ({c.get('how', 'difference')})")
    return lines + [""] + _system_lines(protocol.get("system"))


def _shape_words(metric: dict[str, Any]) -> str:
    """``; a curve along `time` in each run`` for a result the plan states is a curve or a map; nothing for a number."""
    along = [str(a) for a in metric.get("along") or []] if isinstance(metric.get("along"), list) else []
    if metric.get("shape") == "curve" and along:
        return f"; a curve along `{along[0]}` in each run"
    if metric.get("shape") == "map" and len(along) == 2:
        return f"; a map over `{along[0]}` and `{along[1]}` in each run"
    return ""


def _bound_words(rng: Any) -> str:
    """``; by its physics never below 0 (why)`` for a physical bound FI asked after the plan; nothing otherwise."""
    if not isinstance(rng, dict) or rng.get("physical") is not True:
        return ""
    unit = f" {rng['unit']}" if str(rng.get("unit") or "").strip() else ""
    lo, hi = rng.get("min"), rng.get("max")
    said = (f"between {lo:g} and {hi:g}{unit}" if lo is not None and hi is not None else
            f"never below {lo:g}{unit}" if lo is not None else f"never above {hi:g}{unit}" if hi is not None else "")
    why = str(rng.get("reason") or "").strip()
    return f"; by its physics {said}" + (f" ({why.rstrip('.')})" if why else "") if said else ""


def _system_lines(system: Any) -> list[str]:
    """The studied system the plan states (``protocol.system``), one line per entry and one per link, in plain words."""
    if not isinstance(system, dict) or not isinstance(system.get("parts"), list) or not system["parts"]:
        return []
    kinds = {"part": "a part", "boundary": "a boundary", "source": "a source"}
    names = {str(x.get("id")): str(x.get("name") or x.get("id")) for x in system["parts"] if isinstance(x, dict)}
    lines = ["The studied system:"]
    for x in system["parts"]:
        if isinstance(x, dict):
            carries = [str(c) for c in x.get("carries") or []]
            kind = kinds.get(str(x.get("kind") or "part"), "a part")
            if x.get("kind") == "boundary" and str(x.get("boundary") or "").strip():
                word = str(x["boundary"])
                kind = f"{'an' if word[:1] in 'aeiou' else 'a'} {word} boundary"
            lines.append(f"- {x.get('name')} (`{x.get('id')}`, {kind})"
                         + (": " + ", ".join(f"`{c}`" for c in carries) if carries else ""))
    for link in system.get("links") or []:
        if isinstance(link, dict):
            lines.append(f"- {names.get(str(link.get('from')), link.get('from'))} to {names.get(str(link.get('to')), link.get('to'))}"
                         + (f": {link['what']}" if str(link.get("what") or "").strip() else ""))
    direction = system.get("direction")
    if isinstance(direction, dict) and str(direction.get("what") or "").strip():
        lines.append(f"- {direction['what']} points {direction.get('points')}")
    return lines + [""]


def render(topic: str, extra: dict[str, Any] | None, design: dict[str, Any], audit: list[str] | None = None,
           sources: list[dict[str, str]] | None = None, code_layout: list[str] | None = None,
           confirm: list[str] | None = None, held_back: list[str] | None = None,
           breakdown: list[str] | None = None) -> str:
    """The text of ``plan.md``: the prose the model wrote around ``design``, and ``design`` itself in the block
    that is used as written. ``code_layout``: the lines saying how the code will be laid out and what that costs
    (``core/code_layout.py``). ``confirm``: the lines saying whether and how the result will be confirmed once more on
    data or seeds exploration never saw, and what that costs (``core/phased.py``). ``breakdown``: the lines saying how the
    study is split into parts before the plan (``core/breakdown.py``)."""
    from . import optimisation_plan

    extra = extra if isinstance(extra, dict) else {}
    block = yaml.safe_dump(design, sort_keys=False, allow_unicode=True, default_flow_style=False, width=100).rstrip()
    in_short = str(extra.get("in_short") or "").strip() or "(not written)"
    gap = str(extra.get("gap") or "").strip() or "(not written)"
    held = [f"> {line}" for line in held_back or []]  # what FI did not apply of the audit's change, beside the design
    checks = _bullets(audit, "- (the methodology audit had nothing to add)")
    return "\n".join([
        f"# Plan: {topic.strip().splitlines()[0][:150] if topic.strip() else 'this quest'}",
        "",
        "> Written by FI from the topic and the literature it found, before any experiment is run. **Edit this file,",
        "> then resume the quest** (`--resume <quest_id>`), or ask for a change (`--revise-plan \"...\"`). The prose is for",
        f"> you and for the paper's methods; the block under *{DESIGN_HEADING}* is the design, exactly: what it says is",
        "> what runs. Every version is kept in `.fi/plan_versions/`.",
        "",
        "## In short",
        "",
        in_short,
        "",
        *([*held, ""] if held else []),
        "## What the literature says",
        "",
        _literature_lines(extra.get("literature")),
        "",
        *_sources_lines(sources),
        "## The gap this experiment addresses",
        "",
        gap,
        "",
        *(breakdown or []),
        *optimisation_plan.plan_lines(design),
        *_model_lines(design.get("protocol") if isinstance(design, dict) else None),
        *_returns_lines(design.get("protocol") if isinstance(design, dict) else None),
        *_criteria_lines(design.get("protocol") if isinstance(design, dict) else None),
        *(code_layout or []),
        *(confirm or []),
        "## Success criteria",
        "",
        _bullets(extra.get("success_criteria"), "- (not written)"),
        "",
        "## Risks",
        "",
        _bullets(extra.get("risks"), "- (not written)"),
        "",
        "## What this quest will not do",
        "",
        _bullets(extra.get("out_of_scope"), "- (not written)"),
        "",
        "## Checks already made",
        "",
        checks,
        "",
        f"## {DESIGN_HEADING}",
        "",
        *([*held, ""] if held else []),
        "```yaml",
        block,
        "```",
        "",
    ])


class Parsed:
    def __init__(self, design: dict[str, Any] | None, error: str | None) -> None:
        self.design = design
        self.error = error


def parse(text: str) -> Parsed:
    """The design in a ``plan.md``: ``Parsed(design, None)`` or ``Parsed(None, why)``."""
    heading = _HEADING_RE.search(text or "")
    if heading is None:
        return Parsed(None, f"no `## {DESIGN_HEADING}` section was found")
    fenced = _FENCE_RE.search(text, heading.end())
    if fenced is None:
        return Parsed(None, f"the `{DESIGN_HEADING}` section has no fenced ```yaml block")
    try:
        loaded = yaml.safe_load(fenced.group(1))
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" (line {mark.line + 1} of the block)" if mark is not None else ""
        problem = str(getattr(e, "problem", "") or "invalid YAML").strip()
        return Parsed(None, f"the design block is not valid YAML{where}: {problem}")
    design, why = normalize_design(loaded)
    return Parsed(design, why)


# --- a design block that is not valid YAML ------------------------------------------------------------------------
#
# A model that rewrites the plan returns the whole file, and the design block in it is sometimes not valid YAML (most
# often a value that runs over several lines and has `: ` in it). The rest of the reply is good. So, before the rewrite
# is given up: a repair that changes no value is tried first (:func:`repair_block`), and only then is the model asked
# once more, for the block alone, with exactly where it is broken (:func:`block_fix_request`).

# A `key: value` line whose value is a plain (unquoted, not a block or a flow) scalar.
_PLAIN_ENTRY_RE = re.compile(r"^(?P<indent>[ ]*)(?P<dash>-[ ]+)?(?P<key>[^\s#'\"\-?:,\[\]{}&*!|>%@`][^:#]*?):[ ]+"
                             r"(?P<value>[^\s'\"|>\[{&*!#%@`].*)$")
#: At most this many places in one block are repaired (each pass repairs the place the parser stops at).
_MAX_REPAIRS = 40


def design_block(text: str) -> tuple[int, int, str] | None:
    """``(start, end, block)``: where the design block's YAML is in ``text``, and the block; ``None`` when there is none."""
    heading = _HEADING_RE.search(text or "")
    fenced = _FENCE_RE.search(text, heading.end()) if heading else None
    if fenced is None:
        return None
    return fenced.start(1), fenced.end(1), fenced.group(1)


def replace_design_block(text: str, block: str) -> str | None:
    """``text`` with its design block's YAML replaced by ``block``; ``None`` when ``text`` has no design block."""
    found = design_block(text)
    if found is None:
        return None
    start, end, _old = found
    return text[:start] + block.strip("\n") + text[end:]


def keep_latex_in_block(text: str) -> str:
    """``text`` with the LaTeX a model wrote with single backslashes in a double-quoted value of its design block kept as
    LaTeX (a double-quoted ``\\text`` or ``\\frac`` is a valid YAML escape that would read as a tab or a form feed).
    Any other block, and a text with none, is returned unchanged."""
    found = design_block(text)
    if found is None:
        return text
    fixed = escape_latex_backslashes(found[2], yaml=True, strict=True)
    return text if fixed == found[2] else (replace_design_block(text, fixed) or text)


def yaml_problem(block: str) -> dict[str, Any] | None:
    """Where ``block`` stops being valid YAML: ``{line, column, problem, lines}`` (1-based line and column; ``lines`` the
    numbered lines around the place, that one marked), or ``None`` when it is valid."""
    try:
        yaml.safe_load(block)
        return None
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        problem = str(getattr(e, "problem", "") or "").strip() or str(e).splitlines()[0][:200]
        if mark is None:
            return {"line": None, "column": None, "problem": problem, "lines": []}
        rows = block.split("\n")
        low, high = max(0, mark.line - 3), min(len(rows), mark.line + 2)
        width = len(str(high))
        lines = [f"{'>' if i == mark.line else ' '} {str(i + 1).rjust(width)} | {rows[i]}" for i in range(low, high)]
        return {"line": mark.line + 1, "column": mark.column + 1, "problem": problem, "lines": lines}


# A word written as the design's keys are written (``tolerance``, ``expected``, ``result_assertions``).
_KEYLIKE_RE = re.compile(r"^[a-z_][a-z0-9_]*:?$")
# A line that starts with such a key (``  tolerance: 1e-8``, ``- name: x``, ``sub:``).
_LINE_KEY_RE = re.compile(r"^\s*(?:-\s+)?([a-z_][a-z0-9_]*):(?:\s|$)")
# Any one-word name followed by `:` and nothing, or by a number, true/false or null (``T: 5``, ``relTol: 1e-8``,
# ``Sub:``): a key whatever its case (a grid axis may be ``N`` or ``T0``), never a sentence going on.
_SCALAR_ENTRY_RE = re.compile(r"(?:^|\s)(?:-\s+)?[A-Za-z_][\w.\-]*:\s*(?:[-+]?(?:\d[\d_]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
                              r"|true|false|null|~)?\s*$", re.IGNORECASE)


def _keys_in(value: Any) -> set[str]:
    """Every mapping key anywhere in ``value``, as text."""
    if isinstance(value, dict):
        return {str(k) for k in value} | {k for v in value.values() for k in _keys_in(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys_in(v)}
    return set()


def _owner_of(rows: list[str], line: int, column: int) -> int | None:
    """The line whose plain value runs on to (or holds) the `: ` the parser stopped at, or ``None``."""
    entry = _PLAIN_ENTRY_RE.match(rows[line])
    if entry is not None and column >= entry.start("value"):
        return line  # the stray `: ` is inside this line's own value
    indent = len(rows[line]) - len(rows[line].lstrip(" "))
    for j in range(line - 1, -1, -1):
        if not rows[j].strip():
            continue
        if len(rows[j]) - len(rows[j].lstrip(" ")) < indent:
            return j if _PLAIN_ENTRY_RE.match(rows[j]) else None
    return None


def _fold_plain_value(rows: list[str], owner: int) -> list[str] | None:
    """``rows`` with the plain value of line ``owner`` (and the lines it runs on to) written as a folded block (`>-`),
    which reads as exactly the same text; ``None`` when that cannot be done without changing it."""
    entry = _PLAIN_ENTRY_RE.match(rows[owner])
    if entry is None:
        return None
    key_column = len(entry.group("indent")) + len(entry.group("dash") or "")
    end = owner + 1
    while end < len(rows) and (not rows[end].strip() or len(rows[end]) - len(rows[end].lstrip(" ")) > key_column):
        end += 1
    while end > owner + 1 and not rows[end - 1].strip():
        end -= 1  # blank lines after the value are not part of it
    parts = [entry.group("value")] + rows[owner + 1:end]
    # A ` #` in a plain value starts a comment; in a folded block it would become text. Not repaired.
    if any(" #" in p or "\t" in p or p.strip().startswith("#") for p in parts):
        return None
    # Nor a line that starts with a key: a key indented one level too far is not text the value runs on to.
    if any(_LINE_KEY_RE.match(p) or _SCALAR_ENTRY_RE.match(p.strip()) for p in rows[owner + 1:end]):
        return None
    pad = " " * (key_column + 2)
    head = rows[owner][:entry.end("key")] + ": >-"
    body = [pad + p.strip() if p.strip() else "" for p in parts]
    return rows[:owner] + [head] + body + rows[end:]


def repair_block(block: str) -> tuple[str | None, list[str]]:
    """``(the block repaired, what was repaired)`` when a repair that changes no key and no value makes ``block`` valid
    YAML, else ``(None, [])``. Three repairs, nothing else: LaTeX in a double-quoted value keeps its single backslashes, a plain value with `: ` in it is written as a folded block (the
    same text), and an indentation made only of tabs is written with two spaces a tab."""
    if yaml_problem(block) is None:
        return block, []
    notes: list[str] = []
    # LaTeX a model wrote in a double-quoted value with single backslashes (`"$\\sigma$"`): the backslashes are kept as text.
    with_latex = escape_latex_backslashes(block, yaml=True)
    if with_latex != block:
        block = with_latex
        notes.append("a quoted value had LaTeX with single backslashes in it; they are kept as written")
    rows = block.split("\n")
    indented = [r for r in rows if r.strip() and r[:1] in (" ", "\t")]
    if indented and all(re.match(r"^\t+(?=[^ \t])", r) for r in indented):
        rows = [re.sub(r"^\t+", lambda m: "  " * len(m.group(0)), r) for r in rows]
        notes.append("its indentation was made of tabs; written with spaces")
    keys = {m.group(1) for m in (_LINE_KEY_RE.match(r) for r in block.split("\n")) if m}
    for _ in range(_MAX_REPAIRS):
        try:
            loaded = yaml.safe_load("\n".join(rows))
            # Every key written at the start of a line is still a key: a repair that made one into text is not used.
            if keys - _keys_in(loaded):
                return None, []
            return "\n".join(rows), notes
        except yaml.YAMLError as e:
            mark = getattr(e, "problem_mark", None)
            if mark is None or "mapping values are not allowed" not in str(getattr(e, "problem", "")):
                return None, []
            if not 0 <= mark.line < len(rows):
                return None, []
            # The `: ` the parser stopped at may be a key a model mis-indented or ran onto a line (`tolerance:`,
            # `expected:`), not text: a word written as the design's keys are (snake_case) is never folded into a value.
            before = re.search(r"(\S+)\s*$", rows[mark.line][:mark.column])
            if before is not None and (_KEYLIKE_RE.match(before.group(1))
                                       or _SCALAR_ENTRY_RE.match(rows[mark.line][before.start(1):])):
                return None, []  # also a one-word name holding a number (`N: 100 T: 5`), whatever its case
            owner = _owner_of(rows, mark.line, mark.column)
            folded = _fold_plain_value(rows, owner) if owner is not None else None
            if folded is None:
                return None, []
            key = _PLAIN_ENTRY_RE.match(rows[owner]).group("key").strip()  # type: ignore[union-attr]
            rows = folded
            notes.append(f"the value of `{key}` (line {owner + 1}) has `: ` in it; written as a folded block, same text")
    return None, []


def _entry_key(entry: Any) -> str | None:
    if isinstance(entry, dict):
        for name in ("id", "name"):
            if entry.get(name) is not None:
                return str(entry[name])
    return None


def _lost(had: Any, now: Any, depth: int = 2) -> bool:
    """Whether ``now`` lacks something ``had`` has: a key of a mapping, or a named entry of a list (by its ``id`` or
    ``name``), looked at ``depth`` levels down (a protocol's parts, and the entries and keys inside each)."""
    if isinstance(had, dict):
        if not isinstance(now, dict) or any(k not in now for k in had):
            return True
        return depth > 0 and any(_lost(v, now[k], depth - 1) for k, v in had.items())
    if isinstance(had, list) and any(_entry_key(e) is not None for e in had):
        if not isinstance(now, list):
            return True
        named = {_entry_key(x): x for x in now if _entry_key(x) is not None}
        return any(_entry_key(e) is not None and (_entry_key(e) not in named
                                                   or (depth > 0 and _lost(e, named[_entry_key(e)], depth - 1)))
                   for e in had)
    return False


def _put_back_inside(plan_part: Any, kept: Any) -> list[Any]:
    """The ways to put back, one at a time, what ``kept`` (the answer's version of a part) lost of the plan's own
    ``plan_part``: a named entry of a list that is missing added, or one that lost something mended the same way (the
    plan's own entry when it is neither a list nor a mapping inside); a key of a mapping that is missing or lost something
    likewise; the answer's own additions beside them stay. The whole part when it is neither."""
    if isinstance(plan_part, list) and isinstance(kept, list):
        out: list[Any] = []
        for entry in plan_part:
            name = _entry_key(entry)
            if name is None:
                continue
            at = next((i for i, x in enumerate(kept) if _entry_key(x) == name), None)
            if at is None:
                out.append([*kept, entry])
            elif _lost(entry, kept[at]):
                out.extend([*kept[:at], mended, *kept[at + 1:]] for mended in _put_back_inside(entry, kept[at]))
        return out
    if isinstance(plan_part, dict) and isinstance(kept, dict):
        out = []
        for key, value in plan_part.items():
            if key not in kept:
                out.append({**kept, key: value})
            elif _lost(value, kept[key]):
                out.extend({**kept, key: mended} for mended in _put_back_inside(value, kept[key]))
        return out
    return [plan_part]


def accept_answer(before: Any, after: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """``(protocol, refused)`` for a model's answer to a request to complete the plan: ``after`` as it is when it can be
    read whole; otherwise what can be read of it, part by part and entry by entry (:func:`repair_protocol`), with each
    part or entry of ``before`` (the plan as it was) that the answer broke put back as the plan had it, and one sentence
    per part or entry of the answer that was not taken (the reader's own reason, to send back to the model). A real plan
    request lost its whole answer, the metrics it added and the formula's mapping, to one metric whose `kind` the reader
    refuses. Nothing is loosened: what cannot be read is still not taken. ``(None, reasons)`` when nothing of the answer
    can be read, or taking it would cost the plan a part it had."""
    fixed, why = normalize_protocol(after)
    if fixed is not None:
        return fixed, []
    repaired, notes = repair_protocol(after)
    if repaired is None:
        return None, notes or [str(why)]
    base = before if isinstance(before, dict) else {}
    plan_now = normalize_protocol(base)[0] or base
    restored = True
    for _pass in range(16):  # again until nothing more comes back: a part can rest on one put back later in the pass
        if not restored:
            break
        restored = False
        for key, value in base.items():
            if key not in repaired:
                trials = [value]
            elif isinstance(value, list) and isinstance(repaired[key], list):
                trials = [e for e in value if _entry_key(e) is not None
                          and _entry_key(e) not in {_entry_key(x) for x in repaired[key]}]
            elif isinstance(value, dict) and isinstance(repaired[key], dict):
                trials = [{k: v} for k, v in value.items() if k not in repaired[key]]
            else:
                trials = []
            for item in trials:  # one at a time, each on what is already kept
                now = repaired.get(key)
                option = ([*now, item] if isinstance(now, list) else {**now, **item} if isinstance(now, dict) else item)
                trial, _ = normalize_protocol({**repaired, key: option})
                if trial is not None:
                    repaired, restored = trial, True
            # Something inside a part lost (an equation of the model, a key of an entry): the plan's own goes back, one
            # entry or key at a time, each on what is already kept; the answer's additions beside it stay.
            for _round in range(64):  # bounded: each round puts back one entry or key
                if not (key in repaired and key in plan_now and _lost(plan_now[key], repaired[key])):
                    break
                for option in _put_back_inside(plan_now[key], repaired[key]):
                    trial, _ = normalize_protocol({**repaired, key: option})
                    if trial is not None and trial != repaired:
                        repaired, restored = trial, True
                        break
                else:
                    break
    # Taken in part only when the part taken adds to the plan and costs it nothing it had, a part or anything in one.
    gained = any(k not in plan_now or repaired[k] != plan_now[k] for k in repaired)
    if not gained or _lost(plan_now, repaired, depth=3):
        return None, notes or [str(why)]
    return repaired, notes


def repair_design(text: str) -> tuple[str | None, list[str]]:
    """``text`` with its design block repaired by :func:`repair_block` (``(None, [])`` when there is no block, the block
    cannot be repaired that way, or it was valid already)."""
    found = design_block(text)
    if found is None or yaml_problem(found[2]) is None:
        return None, []
    fixed, notes = repair_block(found[2])
    if fixed is None:
        return None, []
    return replace_design_block(text, fixed), notes


def block_fix_request(block: str, why: str) -> str:
    """The one request for the design block alone, after a rewrite whose block could not be used: the block, exactly
    where (line and column) and why the parser stopped, the lines around that place, and what to return. Only the block
    is sent, not the plan again."""
    problem = yaml_problem(block)
    parts = ["The plan you returned could not be used: its design block (the fenced `yaml` block under *The design "
             "(used as written)*) " + (
                 "is not valid YAML." if problem else f"could not be read ({why}).")]
    if problem and problem["line"] is not None:
        parts.append(f"Where: line {problem['line']}, column {problem['column']} of the block. The YAML parser says: "
                     f"{problem['problem']}.\nThe lines around it (the line marked `>` is where it stopped):\n"
                     + "\n".join(problem["lines"]))
        if "mapping values are not allowed" in problem["problem"]:
            parts.append("This usually means a value has `: ` in it (often on a line it runs on to): put the value in "
                         "quotes, or write it as a folded block (`key: >-` with the text on the lines below, indented).")
    elif problem:
        parts.append(f"The YAML parser says: {problem['problem']}.")
    parts.append("The whole block as you wrote it:\n\n```yaml\n" + block.strip("\n") + "\n```")
    parts.append("Return ONLY the corrected block, as one fenced ```yaml block, and nothing else. Fix only what makes it "
                 "unusable: keep every key and every value as they are, add nothing and leave nothing out.")
    return "\n\n".join(parts)


def block_from_reply(reply: str) -> str | None:
    """The design block in a reply to :func:`block_fix_request`: the block of a whole plan when the model sent one back,
    else its first fenced block, else the reply itself when it has no fence."""
    found = design_block(reply or "")
    if found is not None:
        return found[2]
    fenced = _FENCE_RE.search(reply or "")
    if fenced is not None:
        return fenced.group(1)
    body = (reply or "").strip()
    # Unfenced, it is used only when it starts as a block does, with a key: a sentence before it would become a key.
    first = body.split("\n", 1)[0] if body else ""
    return body if body and "```" not in body and _LINE_KEY_RE.match(first) else None


def load_design(quest_root: Path) -> tuple[dict[str, Any] | None, str | None]:
    """The design in the quest's ``plan.md``. ``(None, None)`` when there is no plan file."""
    path = plan_path(quest_root)
    if not path.is_file():
        return None, None
    try:
        parsed = parse(path.read_text(encoding="utf-8"))
    except OSError as e:
        return None, f"plan.md could not be read: {e}"
    from . import known_values as _known_values

    # a commission's known values are checked by its own numbers, whatever a revision of the plan wrote over them
    return _known_values.kept(parsed.design, quest_root), parsed.error


def raw_design_block(text: str, *, as_written: bool = False) -> dict[str, Any] | None:
    """The design block of ``text`` (not normalised), or ``None`` when it cannot be read. A protocol part written beside
    ``protocol`` is shown under it (:func:`hoist_protocol_parts`), so every reader finds it where it looks; with
    ``as_written`` the block is exactly as the file has it."""
    heading = _HEADING_RE.search(text or "")
    fenced = _FENCE_RE.search(text, heading.end()) if heading else None
    if fenced is None:
        return None
    try:
        loaded = yaml.safe_load(fenced.group(1))
    except yaml.YAMLError:
        return None
    if not isinstance(loaded, dict):
        return None
    return loaded if as_written else hoist_protocol_parts(loaded)[0]


def edit_design_block(text: str, change: Any) -> str | None:
    """``text`` with its design block replaced by ``change(block)``, where ``block`` is the YAML of the block as written
    (not the normalised design, so no default key is added to what a person wrote); ``None`` when the block cannot be
    read or ``change`` returns ``None``. The block is written back as YAML (a comment in it is not kept; a block fenced
    as JSON is still read, YAML being a superset of JSON)."""
    heading = _HEADING_RE.search(text or "")
    fenced = _FENCE_RE.search(text, heading.end()) if heading else None
    loaded = raw_design_block(text)
    if fenced is None or loaded is None:
        return None
    changed = change(loaded)
    if not isinstance(changed, dict):
        return None
    block = yaml.safe_dump(changed, sort_keys=False, allow_unicode=True, default_flow_style=False, width=100).rstrip()
    return text[:fenced.start(1)] + block + text[fenced.end(1):]


def refresh_model_section(text: str) -> str:
    """``text`` with its *The model behind the numbers* section shown again from its design block, after the engine
    edited the block (the section is shown from it and never read back). Unchanged when either cannot be found."""
    parsed = parse(text)
    if parsed.design is None:
        return text
    found = re.search(rf"^##\s+{re.escape(MODEL_HEADING)}\s*$", text or "", re.MULTILINE)
    lines = _model_lines(parsed.design.get("protocol"))
    if not found:
        # Checks the plan had none of before: the section goes where render puts it (before the criteria, or the design).
        anchor = (re.search(rf"^##\s+{re.escape(CRITERIA_HEADING)}\s*$", text, re.MULTILINE)
                  or _HEADING_RE.search(text))
        if lines and anchor is not None:
            text = text[:anchor.start()] + "\n".join(lines).rstrip("\n") + "\n\n" + text[anchor.start():]
    else:
        if not lines:
            lines = [f"## {MODEL_HEADING}", "", "- (the plan no longer has a model or any check against a known answer)",
                     ""]
        after = re.search(r"^##\s+", text[found.end():], re.MULTILINE)
        end = found.end() + after.start() if after else len(text)
        text = text[:found.start()] + "\n".join(lines).rstrip("\n") + "\n\n" + text[end:]
    # What the study returns is shown from the block too (the roles and what each result changes with).
    returns = re.search(rf"^##\s+{re.escape(RETURNS_HEADING)}\s*$", text, re.MULTILINE)
    ret_lines = _returns_lines(parsed.design.get("protocol"))
    if returns and not ret_lines:  # the roles are gone: so is the section
        after = re.search(r"^##\s+", text[returns.end():], re.MULTILINE)
        text = text[:returns.start()] + (text[returns.end() + after.start():] if after else "")
    if ret_lines:
        if returns:
            after = re.search(r"^##\s+", text[returns.end():], re.MULTILINE)
            end = returns.end() + after.start() if after else len(text)
            text = text[:returns.start()] + "\n".join(ret_lines).rstrip("\n") + "\n\n" + text[end:]
        else:
            at = re.search(rf"^##\s+{re.escape(CRITERIA_HEADING)}\s*$", text, re.MULTILINE) or _HEADING_RE.search(text)
            if at is not None:
                text = text[:at.start()] + "\n".join(ret_lines).rstrip("\n") + "\n\n" + text[at.start():]
    # The criteria are shown from the block too, and read the checks: shown again with them.
    criteria = re.search(rf"^##\s+{re.escape(CRITERIA_HEADING)}\s*$", text, re.MULTILINE)
    crit_lines = _criteria_lines(parsed.design.get("protocol"))
    if criteria and crit_lines:
        after = re.search(r"^##\s+", text[criteria.end():], re.MULTILINE)
        end = criteria.end() + after.start() if after else len(text)
        text = text[:criteria.start()] + "\n".join(crit_lines).rstrip("\n") + "\n\n" + text[end:]
    return text


def refresh_optimisation_section(text: str) -> str:
    """``text`` with its section on the kind of study (*What is being optimised*, or *What kind of study this is*) shown
    again from its design block, after a rewrite changed the block (the section is shown from it and never read back).
    Unchanged when the block cannot be read or the design says nothing of its kind of study."""
    from . import optimisation_plan

    parsed = parse(text)
    if parsed.design is None:
        return text
    lines = optimisation_plan.plan_lines(parsed.design)
    if not lines:
        return text
    heads = "|".join(re.escape(h) for h in (optimisation_plan.HEADING, "What kind of study this is"))
    found = re.search(rf"^##\s+(?:{heads})\s*$", text or "", re.MULTILINE)
    body = "\n".join(lines).rstrip("\n") + "\n\n"
    if found:
        after = re.search(r"^##\s+", text[found.end():], re.MULTILINE)
        end = found.end() + after.start() if after else len(text)
        return text[:found.start()] + body + text[end:]
    anchor = None
    for heading in (MODEL_HEADING, CRITERIA_HEADING):
        anchor = re.search(rf"^##\s+{re.escape(heading)}\s*$", text, re.MULTILINE)
        if anchor:
            break
    anchor = anchor or _HEADING_RE.search(text)
    return text[:anchor.start()] + body + text[anchor.start():] if anchor else text


def add_to_section(text: str, heading: str, lines: list[str]) -> str:
    """``text`` with ``lines`` added at the end of its ``## heading`` section, which is made (above the design block)
    when there is none. Prose only: nothing in it is read back."""
    lines = [line for line in lines if line is not None]
    if not lines:
        return text
    body = "\n".join(lines).rstrip() + "\n"
    found = re.search(rf"^##\s+{re.escape(heading)}\s*$", text or "", re.MULTILINE)
    if found:
        after = re.search(r"^##\s+", text[found.end():], re.MULTILINE)
        end = found.end() + after.start() if after else len(text)
        section = text[found.end():end].rstrip("\n")
        return text[:found.end()] + section + "\n" + body + "\n" + text[end:]
    design = _HEADING_RE.search(text or "")
    block = f"## {heading}\n\n{body}\n"
    if design is None:
        return (text.rstrip("\n") + "\n\n" + block) if text else block
    return text[:design.start()] + block + text[design.start():]


_SOURCE_LINE_RE = re.compile(r"^-\s*\[(W?\d+)\]\s*(.*?)(?:\s*\(DOI\s+(\S+)\))?\s*$", re.IGNORECASE)


def listed_sources(text: str) -> list[dict[str, str]]:
    """The sources a ``plan.md`` lists under *The sources this quest found* (FI writes that list), as the checks of where
    an expected value comes from match them: ``{label, title, doi, url}``. Empty when the plan lists none."""
    found = re.search(rf"^##\s+{re.escape(SOURCES_HEADING)}\s*$", text or "", re.MULTILINE)
    if not found:
        return []
    after = re.search(r"^##\s+", text[found.end():], re.MULTILINE)
    section = text[found.end():found.end() + after.start()] if after else text[found.end():]
    out = []
    for line in section.splitlines():
        m = _SOURCE_LINE_RE.match(line.strip())
        if m:
            out.append({"label": m.group(1).upper(), "title": " ".join(m.group(2).split()),
                        "doi": (m.group(3) or "").strip().lower(), "url": ""})
    return out


def strip_outer_fence(reply: str) -> str:
    """A model that was asked for the file itself sometimes wraps it in a fence."""
    match = _OUTER_FENCE_RE.match(reply or "")
    return (match.group(1) if match else (reply or "")).strip() + "\n"


# --- versions -----------------------------------------------------------------


def _history_path(quest_root: Path) -> Path:
    return quest_root / "needs" / "PLAN_HISTORY.json"


def history(quest_root: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(_history_path(quest_root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def record_version(quest_root: Path, text: str, *, by: str, note: str = "") -> dict[str, Any]:
    """Keep this version of the plan (``.fi/plan_versions/plan.vN.md``) and list it in
    ``needs/PLAN_HISTORY.json``. ``by`` is ``"model"``, ``"request"``, ``"engine"`` (the oracle gate added
    or completed its checks) or ``"user"``."""
    rows = history(quest_root)
    entry = {
        "version": len(rows) + 1,
        "sha256": sha256(text),
        "by": by,
        "note": note,
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    rows.append(entry)
    try:
        versions = quest_root / ".fi" / "plan_versions"
        versions.mkdir(parents=True, exist_ok=True)
        (versions / f"plan.v{entry['version']}.md").write_text(text, encoding="utf-8")
        _history_path(quest_root).parent.mkdir(parents=True, exist_ok=True)
        _history_path(quest_root).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass  # a history that cannot be written must never stop a quest
    return entry


def note_edit(quest_root: Path, text: str) -> dict[str, Any] | None:
    """When the plan on disk is not the version last recorded, a person edited it: keep that version too."""
    rows = history(quest_root)
    if rows and rows[-1].get("sha256") == sha256(text):
        return None
    return record_version(quest_root, text, by="user", note="edited on disk before the quest went on")
