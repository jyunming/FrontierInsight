"""A different model reads the generated code against the plan's required outputs, before the study runs.

A script can run to the end, print a plausible ``RESULT_JSON`` and still leave out a quantity the plan requires (a
dependent variable, a metric, a planned figure, a swept parameter, the equation a function was meant to compute), or
compute it wrongly. The model that wrote the code reads its own code as the plan says; nothing else checks it. Here,
after the code is written (and the model's functions are checked one at a time) and before the equation tests and the
oracle gate, the model named for ``code_review`` (while no model is set for it, the one named for ``oracle_review``, so it
is the other provider when one is configured) reads the plan's required outputs against the scripts and says, per
requirement, whether it is **implemented**, **missing** or **implemented differently**, with the file and line.

The same reading also checks the LOGIC against the plan (core/review_pairs.py: a reviewer finds problems, each with where,
what, why, how to fix and how serious): that each ``# E<n>`` function matches its equation (normalisations, units,
factors), that a statistic is computed as the plan defines it, that a quantity the plan says depends on a setting uses that
setting, that a step the plan's model names is not skipped, that nothing reported is a constant, and that a check's case
is the plan's. Its findings go to a repair request of their own, each naming the place and the fault, never a value;
whatever value of the plan's checks a reviewer quotes is replaced in the findings (:func:`core.review_pairs.without_values`). A finding the run's own results
confirm (a quantity the reviewer calls constant that the results hold at one value, :func:`constant_in`) about a headline quantity
ends in the honest stop after the run; every other open finding is said in the paper as unresolved (one that
can change a reported result as an item FI fills in and checks is there, :mod:`core.paper_facts`).

* A reader that is the model that wrote the code is not a second reader: nothing is asked, and ``.fi/code_review.json``
  and ``run.log`` say that the code was not read by another model.
* What is missing or different goes to its OWN repair, not the repair of a crashed script: the code has not crashed, it
  does not do what the plan requires. Every finding is kept by a stable id (:mod:`core.code_findings`), the reader is asked
  for every finding (no cap) ranked by effect on the reported results, and :mod:`core.finding_repair` takes the issues one
  at a time, the ones that can change a reported result first: a test that must fail on the current code is asked for (a
  finding it does not show is "not demonstrated" and left alone), then a repair of the function(s) involved, kept only
  when the new test passes and nothing that passed before fails. A request of its own (``agents/code_review_repair.md``)
  holds the topic, the plan's equations (never an expected value) and the finding IN FULL. At most
  :data:`MAX_SEND_BACKS` passes and :data:`MAX_FINDING_CALLS` requests in a quest. After a pass the changed version is read
  again (against the findings still open, and anything new); when the open issues that change a result did not drop,
  repairing stops (no oscillation). A finding that says the PLAN contradicts itself is not sent to the code at all.
* One reading per code version (:func:`version`), at most :data:`MAX_REVIEWS` in a quest, and the last of them is
  reserved for the version that will run the full study: an intermediate version never spends it. The final version is
  read, and the record says whether it was (``final_read``), the open findings per reading and whether the repairs
  converged. A version that a repair of the run itself (a crash, a result the protocol's contract refuses) changed after
  that reading is read again before its results are used, within :data:`RUN_REPAIR_READS` more readings.
* What is still open afterwards is said in the paper by the writer (:func:`write_note`); an open finding that
  can change a reported result is also an item of FI's own record, listed in QUALITY.md (:mod:`core.paper_facts`,
  ``CODE_FINDING``). A high-severity finding about
  a headline quantity (the first dependent variable, the metric the precision target is for) that is still open in the
  final version ends in the honest stop (``stuck_no_findings``, no paper) after the run, unless the run's own results
  contradict it (a quantity the reviewer calls missing that the results hold, one it calls constant that they show
  varying); that disagreement is recorded and the paper is not told it was not computed. A reviewer's word alone never
  stops a quest before the run.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from . import code_reach as _code_reach
from .contract import figure_file, figure_says
from . import oracle_check as _oracle
from . import plan_ledger as _ledger
from . import review_pairs as _pairs

_LOG = logging.getLogger(__name__)

RECORD = Path(".fi") / "code_review.json"
#: Reviews of the code in a whole quest (one per code version; the last is reserved for the version that will run), the
#: rounds of repair of what a review found, the findings in one repair request, and all repair requests in a quest.
MAX_REVIEWS = 3
RESERVED_FOR_FINAL = 1
#: Further readings for the version that runs when a run that crashed or broke the protocol's contract was repaired by
#: ``execute_reflect`` AFTER the reserved reading was spent: that script is the one whose results are reported, so it is
#: read too (at most one per repair, and ``engine.exec_reflect_max_iterations`` bounds the repairs; 3 by default).
RUN_REPAIR_READS = 3
MAX_SEND_BACKS = 2
#: Rounds of repair that may be started again after one was cut short (a kill, a crash) before it finished: a round is counted in
#: ``send_backs`` when it ends, so only this bounds a round that keeps dying.
MAX_ROUND_RESTARTS = 2
#: Every model request the finding-by-finding repair may make in a quest (a failing test asked for, a repair, the other
#: model's one rewrite), each counted on disk before it is made. Each finding has its own smaller bounds
#: (:mod:`core.finding_repair`).
MAX_FINDING_CALLS = 60
#: The most findings read from one reply. The reader is asked for every finding, ranked by effect on the reported
#: results, so this is a guard against a runaway reply and not a cap on what is reported.
FINDING_LIMIT = 200
#: How much code one reading request holds; more code is read in several requests (:func:`source_parts`).
_MAX_CODE_CHARS = 60000
IMPLEMENTED, MISSING, DIFFERENT = "implemented", "missing", "different"
_STATUS_WORDS = {
    "implemented": IMPLEMENTED, "yes": IMPLEMENTED, "ok": IMPLEMENTED, "present": IMPLEMENTED, "done": IMPLEMENTED,
    "missing": MISSING, "absent": MISSING, "no": MISSING, "not implemented": MISSING,
    "different": DIFFERENT, "differently": DIFFERENT, "implemented differently": DIFFERENT, "differs": DIFFERENT,
}


def _text(value: Any, limit: int = 300) -> str:
    return " ".join(str(value if value is not None else "").replace("`", "'").split())[:limit]


def requirements(design: dict[str, Any] | None, protocol: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The plan's required outputs, as ``{"id", "kind", "text", "headline", "name", "defined_by"}`` (R1, R2 ...): the
    dependent variables, the metrics, the planned figures, the swept parameters, the checks' measures and the equations the
    simulation computes its data with. Names and descriptions only, never a number the code must reproduce (a figure's sentence, in the
    plan's words, may name the value a setting is held at or a line it draws).

    ``defined_by`` lists the plan items that define the requirement, as ``[section, key]`` pairs read from the plan's own
    structure (a metric's entry in ``metrics`` and its entry in ``definitions``, a swept setting's entry in ``grid`` or
    ``in_each_run``, a check's entry in ``checks``, an equation's entry in ``equations``). A dependent variable and a figure
    have none. It is what :func:`asked_ids` uses to ask a requirement only of the requests that were given its definition."""
    design = design if isinstance(design, dict) else {}
    protocol = protocol if isinstance(protocol, dict) else {}
    out: list[dict[str, Any]] = []

    def add(kind: str, text: str, headline: bool = False, name: str = "", defined_by: list[list[str]] | None = None) -> None:
        text = _text(text, 460 if kind == "figure" else 300)  # a planned figure's sentence ends with its reference lines
        if text and not any(r["kind"] == kind and r["text"] == text for r in out):
            out.append({"id": f"R{len(out) + 1}", "kind": kind, "text": text, "headline": headline, "name": _text(name, 80),
                        "defined_by": defined_by or []})

    precision = protocol.get("precision") if isinstance(protocol.get("precision"), dict) else {}
    headline_metric = _text(precision.get("metric")).lower()
    variables = design.get("variables") if isinstance(design.get("variables"), dict) else {}
    dependent = [d for d in (variables.get("dependent") if isinstance(variables.get("dependent"), list) else []) if _text(d)]
    for i, name in enumerate(dependent):
        add("dependent variable", f"the dependent variable {_text(name)} is computed and reported in the result", i == 0, str(name))
    # What the plan's model said its list of dependent variables is (core/dependent_map.py): only adds checks. The wording is
    # added to the item of each result it names (the original item for the entry above stays). It never makes an item the main
    # quantity: `headline` decides stops (a fault there stops the quest, elsewhere it is left out and said), and the model's
    # tie is not checked against anything FI knows (a small model ties wrongly about one time in twenty).
    mapped = _dependent_placements(protocol)
    named_by: dict[str, list[str]] = {}
    for entry, ids in mapped.items():
        for rid in ids:
            named_by.setdefault(rid, []).append(entry)

    def also(rid: str) -> str:
        names = named_by.get(rid)
        return "; the plan's list of dependent variables also names it as " + " and ".join(f'"{_text(n, 80)}"' for n in names) if names else ""

    for m in protocol.get("metrics") if isinstance(protocol.get("metrics"), list) else []:
        if isinstance(m, dict) and _text(m.get("id")):
            mid = _text(m["id"])
            est = _text(m.get("estimand"))
            defined = [["metrics", mid]]
            if any(isinstance(d, dict) and _text(d.get("metric")) == mid
                   for d in (protocol.get("definitions") if isinstance(protocol.get("definitions"), list) else [])):
                defined.append(["definitions", mid])
            add("metric", f"the result reports {mid}" + (f" ({est})" if est else "") + also(mid),
                bool(headline_metric) and (mid.lower() == headline_metric or headline_metric in mid.lower()),
                mid, defined)
    for fig in design.get("figures_planned") if isinstance(design.get("figures_planned"), list) else []:
        says = _text(figure_says(fig), 340)
        add("figure", f"the script draws the planned figure {figure_file(fig)}" + (f": {says}" if says else ""))
    grid, inside = _settings_of(protocol)  # where the plan view takes them from
    for name, values in grid.items():
        if isinstance(values, list) and len(values) > 1:
            add("sweep", f"the parameter {_text(name, 60)} is varied over all {len(values)} values of the plan's grid",
                defined_by=[["grid", str(name)]])
    for name, values in inside.items():
        if isinstance(values, list) and len(values) > 1:
            add("sweep", f"every run uses all {len(values)} values of {_text(name, 60)} it is given in its cell, on the same "
                "random numbers", defined_by=[["in_each_run", str(name)]])
    for o in _oracle.declared(protocol):
        item = check_item(o)
        if item:
            add("check", item, defined_by=[["checks", _check_names(o)[0]]])
    for eid in _oracle.generating_equations(protocol):
        add("equation", f"equation {eid} of the plan's model is computed in the code, in a function marked `# {eid}`",
            defined_by=[["equations", str(eid)]])
    have = {r["name"] for r in out if r["kind"] == "metric"}
    for rid in dict.fromkeys(i for ids in mapped.values() for i in ids):  # a derived result the plan's model named: one more item
        if _text(rid, 80) not in have:
            add("metric", f"the result reports {_text(rid)}" + also(rid), False, rid)
    return out


def _dependent_placements(protocol: dict[str, Any]) -> dict[str, list[str]]:
    """``{entry text: [declared result ids]}`` of the ``dependent_map`` the plan's model answered with ``result`` (the ids are
    kept to the metrics and derived results the frozen plan declares)."""
    raw = protocol.get("dependent_map") if isinstance(protocol.get("dependent_map"), dict) else {}
    ids = {_text(m.get("id")) for k in ("metrics", "derived") for m in (protocol.get(k) if isinstance(protocol.get(k), list) else [])
           if isinstance(m, dict) and _text(m.get("id"))}
    out: dict[str, list[str]] = {}
    for entry, row in raw.items():
        if isinstance(row, dict) and row.get("answer") == "result" and isinstance(row.get("by"), list):
            by = [_text(i) for i in row["by"] if _text(i) in ids]
            if by:
                out[_text(entry)] = by
    return out


_SENTENCE_END_RE = re.compile(r"(?<=[.;])\s+(?=[A-Z])")
_FORMULA_RE = re.compile(r"[=/*^+(|]|\s-\s")  # written as a formula, not as words


def leading_id(name: Any) -> str:
    """The identifier a plan entry begins with (``rate`` in ``rate = (a - b)/b``), else ``""``."""
    m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", str(name or ""))
    return m.group(1) if m else ""


def _formula_text(text: str) -> str:
    """A formula's text for comparison: lower case, no spaces, with its operators (``a+b`` and ``a-b`` differ)."""
    return re.sub(r"\s+", "", text.lower().replace("`", ""))


def plan_defines_twice(design: dict[str, Any] | None, protocol: dict[str, Any] | None) -> dict[str, dict[str, str]]:
    """The names the plan appears to define twice: a dependent variable written ``<id> = <formula>`` whose id is also a metric
    of the protocol, where the formula's text does not occur in the metric's definition (its first sentence that is written as
    a formula). ``{normalised id: {"id", "dependent", "metric"}}``.

    This is a comparison of TEXT, read from the plan's own structure; it does not know whether two formulas mean the same
    (``b+a`` against ``a+b``, or two names for one quantity, are told apart), and it does not read a second definition that is
    only in the method's prose. So it is never a reason to keep or to take out a value; it only changes what is said about
    the name and when the plan counts as completed."""
    design = design if isinstance(design, dict) else {}
    variables = design.get("variables") if isinstance(design.get("variables"), dict) else {}
    metrics = {}
    for m in (protocol or {}).get("metrics") if isinstance((protocol or {}).get("metrics"), list) else []:
        if isinstance(m, dict) and _text(m.get("id")) and _text(m.get("estimand")):
            metrics.setdefault(_norm(m["id"]), (_text(m["id"]), _text(m["estimand"])))
    out: dict[str, dict[str, str]] = {}
    for entry in variables.get("dependent") if isinstance(variables.get("dependent"), list) else []:
        ident = leading_id(entry)
        key = _norm(ident)
        written = _text(entry)[len(_text(ident)):]  # what follows the id: "= <formula>"
        if key not in metrics or key in out or not _FORMULA_RE.search(written):
            continue
        # The metric's own definition: the first sentence written as a formula (later ones may quote other formulas to say they are not it).
        first = next((x for x in _SENTENCE_END_RE.split(metrics[key][1]) if _FORMULA_RE.search(x)), "")
        formula = _formula_text(written.lstrip(" =:"))
        if first and formula and formula not in _formula_text(first):
            out[key] = {"id": metrics[key][0], "dependent": _text(entry), "metric": metrics[key][1]}
    return out


def double_definition_gaps(design: dict[str, Any] | None, protocol: dict[str, Any] | None = None) -> list[str]:
    """One plain sentence per name ``design`` still appears to define twice (:func:`plan_defines_twice`), for the check that
    the plan's model resolved a contradiction: complete only when none is left. ``protocol`` defaults to the design's own."""
    if protocol is None and isinstance(design, dict):
        protocol = design.get("protocol") if isinstance(design.get("protocol"), dict) else None
    return [f"{v['id']} is defined as `{v['dependent']}` and as `{v['metric']}`" for v in plan_defines_twice(design, protocol).values()]


def plan_defined_twice(quest_root: Path) -> dict[str, dict[str, str]]:
    """:func:`plan_defines_twice` for a quest: the plan (``plan.md``) against the frozen protocol, else the plan's own
    protocol. ``{}`` when either cannot be read."""
    from . import frozen_protocol as _frozen
    from . import plan as _plan

    try:
        design = _plan.parse(_plan.plan_path(Path(quest_root)).read_text(encoding="utf-8")).design
        protocol = _frozen.protocol_of(Path(quest_root))
    except (OSError, ValueError):
        return {}
    if not isinstance(design, dict):
        return {}
    if protocol is None:
        protocol = design.get("protocol") if isinstance(design.get("protocol"), dict) else None
    return plan_defines_twice(design, protocol)


def is_defined_twice(name: Any, twice: dict[str, dict[str, str]]) -> bool:
    """Whether the quantity ``name`` (a plan name, possibly written with its formula) is one of ``twice``."""
    return bool(twice) and _norm(leading_id(name)) in twice


def passing_checks(quest_root: Path, name: Any) -> list[str]:
    """The names of the plan's known-answer checks that FI itself measured and that passed (``needs/ORACLE_CHECK.json``),
    whose measure is a formula that reads the quantity ``name`` (the plan's name for it, compared exactly, is one of the names FI
    evaluates in the check's measure, ``oracle_forms.names``; a measure that is not a formula links to no quantity), and that
    the second model's reading of the code does not flag. ``[]`` when there is none: FI then holds no check of the value."""
    from . import frozen_protocol as _frozen
    from . import oracle_forms as _forms

    root = Path(quest_root)
    try:
        record = json.loads((root / "needs" / "ORACLE_CHECK.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    passed = set(_oracle.engine_passed(_oracle.last_judged(record)))
    protocol = _frozen.protocol_of(root)
    from . import shown_reach as _reach

    # the executor reads a measure as ONE returned key first (trial_runner._check_from), and parses it only when it is none
    returned = set(_reach._trial_names(root)) | set(declared_names(None, protocol))
    ident = str(name or "").strip() if str(name or "").strip() in returned else leading_id(name)
    if not passed or not ident:
        return []

    def reads_it(measure: Any) -> bool:
        text = str(measure or "").strip()
        if text in returned:
            return text == ident
        try:
            return ident in _forms.names(text, across=True)
        except Exception:  # noqa: BLE001 -- a measure that cannot be read links to nothing
            return False

    reads = [str(o["name"]) for o in _oracle.declared(protocol) if str(o["name"]) in passed and reads_it(o.get("measure"))]
    flagged = flagged_checks(root, root / "code", reads) if reads else {}
    return [n for n in reads if n not in flagged]


def _settings_of(protocol: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(grid, in_each_run)`` of the plan: the protocol's own, else those of its search (``optimisation``). The one place
    both the plan view (:func:`_raw_sections`) and the requirements (:func:`requirements`) take them from."""
    optimisation = protocol.get("optimisation") if isinstance(protocol.get("optimisation"), dict) else {}
    def own(key: str) -> dict[str, Any]:
        value = protocol.get(key) if isinstance(protocol.get(key), dict) and protocol.get(key) else optimisation.get(key)
        return value if isinstance(value, dict) else {}

    return own("grid"), own("in_each_run")


def check_item(oracle: dict[str, Any]) -> str:
    """The reader's item for a known-answer check, as FI writes it (``""`` for a check with no measure). The one place the
    item is worded: :func:`requirements` asks the reader this, and :func:`flagged_checks` finds the reader's answer to
    a check by the same text, so the two cannot drift apart."""
    name, measure = _check_names(oracle)  # as the plan view shows them, without the values the check owns
    return _text(f"the simulation returns what the measure '{measure}' of the check '{name}' uses") if measure else ""


def _check_names(oracle: dict[str, Any]) -> tuple[str, str]:
    """``(name, measure)`` of a check as the reader is shown them: without the values the check owns
    (:func:`_owned_values`). The one place both the plan view (:func:`plan_sections`) and the requirements take them from."""
    values = _owned_values(oracle)
    return (_pairs.scrub(_text(oracle.get("name"), 60), values), _pairs.scrub(_text(oracle.get("measure"), 160), values))


def _code_files(code_dir: Path) -> dict[str, str]:
    """Every file the study runs: simulate.py, experiment.py, the other scripts beside them (run.py, FI's own search), the
    model's package and the study's settings (study.json)."""
    from . import code_layout as _layout

    code_dir = Path(code_dir)
    files: dict[str, str] = {}
    first = ("simulate.py", "experiment.py")
    last = ("fi_search.py", "fi_extremes.py")  # FI's own code: the study's own files come first and fill the first requests
    rest: list[str] = []
    if code_dir.is_dir():
        rest = sorted(p.name for p in code_dir.glob("*.py")
                      if p.is_file() and p.name not in (*first, *last) and not p.name.startswith("test_"))
    for name in (*first, *rest, "study.json"):
        if (code_dir / name).is_file():
            files[name] = (code_dir / name).read_text(encoding="utf-8", errors="replace")
    files.update(_layout.package_sources(code_dir))
    for name in last:
        if (code_dir / name).is_file():
            files[name] = (code_dir / name).read_text(encoding="utf-8", errors="replace")
    return files


def source_parts_detail(code_dir: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """The code the reader is shown, as parts of at most ``limit`` characters (``_MAX_CODE_CHARS``) each, every line of every
    file in some part, with FI's own record of what each part holds: ``{"text", "shown": {file: [[first, last], ...]},
    "cut": [{"file", "line", "chars"}]}``. A file that does not fit in a part is cut by its own line ranges (the header names
    the range; the numbers are the file's own). A line longer than a quarter of ``limit`` is cut and the cut is in ``cut``:
    the reader never sees the rest of that line. An empty list when there is no code."""
    limit = _MAX_CODE_CHARS if limit is None else limit
    line_cap = max(200, limit // 4)
    units: list[dict[str, Any]] = []
    cuts: list[dict[str, Any]] = []

    def unit(header: str, name: str, first: int, shown: list[str]) -> dict[str, Any]:
        lang = "json" if name.endswith(".json") else "python"
        return {"text": f"### {header}\n```{lang}\n" + "\n".join(shown) + "\n```\n", "file": name,
                "range": [first, first + len(shown) - 1]}

    for name, text in _code_files(code_dir).items():
        lines: list[str] = []
        for i, line in enumerate(text.splitlines(), start=1):
            if len(line) > line_cap:
                cuts.append({"file": name, "line": i, "chars": len(line) - line_cap})
                line = line[:line_cap] + f" ...[{len(line) - line_cap} more characters of this line are not shown]"
            lines.append(f"{i:4d}  {line}")
        whole = unit(name, name, 1, lines)
        if len(whole["text"]) <= limit:
            units.append(whole)
            continue
        start, size = 0, 0
        for i, line in enumerate([*lines, None]):
            if line is None or (size + len(line) + 1 > limit - 200 and i > start):
                units.append(unit(f"{name} (lines {start + 1}-{i} of {len(lines)}; the other lines are in other parts)",
                                  name, start + 1, lines[start:i]))
                start, size = i, 0
            if line is not None:
                size += len(line) + 1
    packed: list[list[dict[str, Any]]] = []  # each unit goes into the first part that still has room
    for u in units:
        for group in packed:
            if sum(len(x["text"]) + 1 for x in group) + len(u["text"]) <= limit:
                group.append(u)
                break
        else:
            packed.append([u])
    parts: list[dict[str, Any]] = []
    for group in packed:
        shown: dict[str, list[list[int]]] = {}
        for u in group:
            shown.setdefault(u["file"], []).append(u["range"])
        parts.append({"text": "\n".join(u["text"] for u in group), "shown": shown,
                      "cut": [c for c in cuts if c["file"] in shown]})
    return parts


def source_parts(code_dir: Path, limit: int | None = None) -> list[str]:
    """The text of each part of :func:`source_parts_detail`: one text when the code fits in one request."""
    return [p["text"] for p in source_parts_detail(code_dir, limit)]


def part_note(index: int, count: int) -> str:
    """What the reader is told when the code comes in parts (empty for the one part of a short code)."""
    if count <= 1:
        return ""
    return (f"(Part {index} of {count} of the code. The files and line ranges in the other parts are read separately, "
            "each against the same requirements. Judge only the code shown here: if a requirement is not in this part, "
            "answer missing for this part. Every finding names a file and line shown in this part; make no finding "
            "about something that is absent from the code shown, it may be in another part.)\n\n")


def part_files(part: str) -> set[str]:
    """The names (without folders) of the files a part of the code holds, from its headers."""
    return {m.group(1).replace("\\", "/").split("/")[-1] for m in re.finditer(r"^### (\S+)", part, re.M)}


def shown_in_part(shown: dict[str, list[list[int]]], file: str, line: int | None,
                  cut: list[dict[str, Any]] | None = None) -> bool:
    """Whether a request that holds ``shown`` (:func:`source_parts_detail`) was shown the place ``file`` (a name, with or
    without its folder) and ``line`` name: the file AND a line within a line range of it, and not a line that was cut
    (``cut``, :func:`source_parts_detail`: a cut line is not fully shown). A citation without a line is not a place."""
    base = str(file or "").replace("\\", "/").split("/")[-1]
    ranges = [r for name, rs in shown.items() if name.replace("\\", "/").split("/")[-1] == base for r in rs]
    if not base or not ranges or not isinstance(line, int) or isinstance(line, bool):
        return False
    if any(c["line"] == line and str(c["file"]).replace("\\", "/").split("/")[-1] == base for c in cut or []):
        return False
    return any(a <= line <= b for a, b in ranges)


def keep_seen(verdicts: list[dict[str, Any]], shown: dict[str, list[list[int]]], outside: list[dict[str, Any]],
              cut: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The verdicts of one request that count: a ``missing`` as it is, and an ``implemented`` or ``different`` only when it
    cites a place the request was shown (:func:`shown_in_part`: a file AND a line within what it was given, not a line that
    was cut). One that does not is not counted: the requirement stays unjudged by this request (the reading asks again for
    it, and says it was not reviewed when it stays so), and the place cited goes to ``outside`` (``cut`` true when the line
    was cut)."""
    out: list[dict[str, Any]] = []
    for v in verdicts:
        if v["status"] != MISSING and not shown_in_part(shown, v.get("file", ""), v.get("line"), cut):
            outside.append(outside_entry(v, v["status"], shown, cut))
            continue
        out.append(v)
    return out


def outside_entry(item: dict[str, Any], status: str, shown: dict[str, list[list[int]]],
                  cut: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The record of a citation that was not counted: what was cited, and whether the line was one that was cut."""
    line = item.get("line")
    was_cut = bool(cut) and shown_in_part(shown, item.get("file", ""), line) and not shown_in_part(
        shown, item.get("file", ""), line, cut)
    return {"id": item["id"], "status": status, "file": item.get("file", ""), "line": line, **({"cut": True} if was_cut else {})}


def merge_parts(per_part: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """One verdict per requirement from the verdicts of the readings of the code's parts (each already limited to what its
    part was shown, :func:`keep_seen`). A part that does not hold the code of a requirement says ``missing``; so a
    requirement is missing only when no part found it, implemented when a part found it implemented at a place it was shown,
    and different when a part found something there that is not what the plan says. The file and line are those of the part
    that decided it."""
    rank = {MISSING: 0, IMPLEMENTED: 1, DIFFERENT: 2}
    best: dict[str, dict[str, Any]] = {}
    for verdicts in per_part:
        for v in verdicts:
            if v["id"] not in best or rank[v["status"]] > rank[best[v["id"]]["status"]]:
                best[v["id"]] = v
    for rid, v in best.items():
        # a check is a test of the code only when every part that found it says so
        said = [x.get("no_test") for part in per_part for x in part if x["id"] == rid and x["status"] != MISSING]
        if v.get("no_test") is False and any(x is not False for x in said):
            best[rid] = {**{k: x for k, x in v.items() if k != "no_test"}, **({"no_test": True} if True in said else {})}
    return list(best.values())


def sources_text(code_dir: Path) -> tuple[str, bool]:
    """``(the first part of the scripts with line numbers, whether there are more parts)``; see :func:`source_parts`."""
    parts = source_parts(code_dir)
    return (parts[0] if parts else ""), len(parts) > 1


def version(code_dir: Path) -> str:
    """A short hash of the code the review reads: exactly the files the reader is given (:func:`_code_files`), so a change to
    any of them is another code version."""
    h = hashlib.sha256()
    for rel, text in _code_files(Path(code_dir)).items():
        h.update(rel.encode() + b"\0" + text.encode("utf-8", errors="replace") + b"\0")
    return h.hexdigest()[:16]


def parse(reply: Any, reqs: list[dict[str, Any]], values: list[float] | None = None) -> list[dict[str, Any]] | None:
    """The reader's verdict per requirement the plan has, or ``None`` when the answer names none of them. A requirement it
    does not mention is not judged (and so is never repaired); an id the plan does not have is dropped."""
    items = reply.get("requirements") if isinstance(reply, dict) else None
    if not isinstance(items, list):
        return None
    known = {r["id"].upper(): r for r in reqs}
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        req = known.get(_text(item.get("id"), 20).upper())
        status = _STATUS_WORDS.get(_text(item.get("status"), 40).lower().rstrip("."))
        if req is None or status is None or any(o["id"] == req["id"] for o in out):
            continue
        line = item.get("line")
        out.append({"id": req["id"], "kind": req["kind"], "text": req["text"], "headline": req["headline"],
                    "name": req.get("name", ""), "status": status, "file": _text(item.get("file"), 80),
                    "line": line if isinstance(line, int) and not isinstance(line, bool) else None,
                    "note": _pairs.scrub(_text(item.get("note")), values),
                    "changes_result": _pairs._flag(item.get("changes_result")),
                    # of a check: whether its number comes out right whatever the code does (the reader's word, kept as said)
                    **({"no_test": item["no_test"]} if req["kind"] == "check" and isinstance(item.get("no_test"), bool) else {})})
    return out or None


def problems(verdicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [v for v in verdicts if v["status"] in (MISSING, DIFFERENT)]


#: How much of the plan one reading request holds. A plan longer than this is split by whole sections across the requests
#: of the reading (a list section by its items); a section is left out only when it cannot fit a request alone. The record
#: names what each request got and what was left out.
_MAX_PLAN_CHARS = 40000
#: The section of the audit's open items (core/audit_open_items.py): first.
_AUDIT_SECTION = "proposed_by_the_methodology_audit_not_applied"
#: The sections that hold the plan's settings: numbers in them are shown as they are, whatever a check's expected value is.
_SETTING_SECTIONS = ("settings_varied", "grid", "in_each_run", "value_meanings", "held_fixed", "sub_studies")
_WHERE_RE = re.compile(r"([\w./\-]+\.py)(?:\s*[:,]?\s*(?:lines?\s*)?(\d+))?", re.I)
_NUMBER_RE = re.compile(r"(?<![A-Za-z_\d.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _pick(items: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    return [{k: e.get(k) for k in keys if e.get(k) not in (None, "", [], {})}
            for e in (items if isinstance(items, list) else []) if isinstance(e, dict)]


def _text_numbers(node: Any) -> list[float]:
    """Every number written in ``node`` as JSON text (a number inside a string too)."""
    out: list[float] = []
    for m in _NUMBER_RE.finditer(json.dumps(node, default=str)):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            continue
    return out


def _raw_sections(design: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    model = protocol.get("model") if isinstance(protocol.get("model"), dict) else {}
    optimisation = protocol.get("optimisation") if isinstance(protocol.get("optimisation"), dict) else {}
    precision = protocol.get("precision") if isinstance(protocol.get("precision"), dict) else {}
    variables = design.get("variables") if isinstance(design.get("variables"), dict) else {}
    held = {k: protocol.get(k) for k in ("constants", "thresholds") if isinstance(protocol.get(k), dict) and protocol.get(k)}
    if isinstance(optimisation.get("fixed"), dict) and optimisation["fixed"]:
        held["fixed_values_of_the_settings"] = optimisation["fixed"]
    if held:
        held = {"note": "The plan holds these values fixed: code that uses them as constants follows the plan and is "
                        "not a hardcoding fault.", **held}
    grid, inside = _settings_of(protocol)
    sub = optimisation.get("sub_studies")
    # In the order of what matters for judging the code: the model, the statistics and checks, the settings, the method,
    # then the policies.
    view = {
        "model": _text(model.get("summary"), 2000),
        "assumptions": model.get("assumptions"), "holds_for": model.get("holds_for"),
        "equations": _pick(model.get("equations"), ("id", "formula", "role", "source")),
        "steps": _pick(model.get("steps"), ("id", "name", "does", "inputs", "output", "uses", "source", "relations")),
        "metrics": _pick(protocol.get("metrics"), ("id", "label", "estimand", "kind", "unit")),
        "headline_metric": _text(precision.get("metric"), 80),
        "definitions": _pick(protocol.get("definitions"), ("metric", "defined_as", "source")),
        "checks": [{"name": _text(o.get("name"), 60), "kind": _text(o.get("kind"), 30), "check": _text(o.get("check"), 600),
                    "case": o.get("case"), "measure": _text(o.get("measure"), 160)} for o in _oracle.declared(protocol)],
        "settings_varied": variables.get("independent") if isinstance(variables.get("independent"), list) else [],
        "grid": grid,
        "in_each_run": inside,
        "value_meanings": _ledger.parse_value_meanings(protocol)[0],
        "held_fixed": held,
        "sub_studies": sub if isinstance(sub, list) else [],
        "method": _text(design.get("method"), 6000),
        "ci_method": _text(protocol.get("ci_method"), 600), "seed_policy": _text(protocol.get("seed_policy"), 400),
        "failure_policy": _text(protocol.get("failure_policy"), 1500),
    }
    return {k: v for k, v in view.items() if v not in ("", [], {}, None)}


def hidden_values(design: dict[str, Any] | None, protocol: dict[str, Any] | None) -> list[float]:
    """The values replaced in what the reader WRITES: the plan's hidden values (:func:`core.review_pairs.plan_values`: a
    check's expected value, tolerance and formula result, a worked example's inputs and output) that the plan does not also
    show as a setting (a held-fixed value, the grid, a value compared in each run, a check's case). A number the plan shows
    as a setting tells nothing about a check's answer, so a finding that quotes it keeps it."""
    design = design if isinstance(design, dict) else {}
    protocol = protocol if isinstance(protocol, dict) else {}
    raw = _raw_sections(design, protocol)
    shown = _text_numbers({k: raw[k] for k in _SETTING_SECTIONS if k in raw})
    shown += _text_numbers([c.get("case") for c in raw.get("checks", [])])
    return [v for v in _pairs.plan_values(protocol)
            if not any(abs(v - n) <= 1e-6 * max(abs(v), abs(n)) for n in shown)]


def answers(design: dict[str, Any] | None, protocol: dict[str, Any] | None) -> list[float]:
    """The hidden values (:func:`hidden_values`) taken out of the topic's own text where code is written: a check's
    expected value or tolerance and a worked example's output. A number a worked example is computed AT is a setting, and
    one significant digit (2, 0.1, 100) names no answer: taken out, either leaves a hole where the topic fixes the study."""
    protocol = protocol if isinstance(protocol, dict) else {}
    from . import equation_tests as _equation_tests

    rows = _equation_tests.example_rows(protocol)
    inputs = [float(v) for row in rows for v in (row.get("inputs") or {}).values()
              if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return [v for v in hidden_values(design, protocol)
            if len(f"{abs(v):.12g}".split("e")[0].replace(".", "").strip("0")) > 1 and not _pairs.equals_one_of(v, inputs)]


def _owned_values(oracle: dict[str, Any]) -> list[float]:
    """The values a check entry owns and hides: its expected value, tolerance and the result of its ``expected_formula``."""
    from . import oracle_forms as _forms

    out: list[float] = []
    for v in (_oracle._num(oracle.get("expected")), _oracle._num(oracle.get("tolerance")),
              _forms.formula_value(oracle)[0] if oracle.get("expected_formula") else None):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) not in (0, 1, float("inf")):
            out.append(float(v))
    return out


def plan_sections(design: dict[str, Any] | None, protocol: dict[str, Any] | None,
                  open_items: dict[str, Any] | None = None) -> dict[str, Any]:
    """The plan the code must implement, section by section, in the order the reader gets them: the model (equations as
    written, steps), the method, the settings varied and their grid, the values held fixed by the plan (marked as such),
    the values compared inside each run, the definitions of the statistics, and the checks' cases and measures.

    What is hidden is hidden by location. Each check's ``expected``, ``expected_formula``, ``tolerance`` and ``reference``
    and the worked ``example`` of equations and steps are not copied; and the values a check entry owns (its expected value,
    tolerance and formula result; an equation's worked outputs) are taken out of that entry's own text and nowhere else.
    Every other section is shown as the plan wrote it; a worked example's inputs are settings of its case and stay.

    ``open_items``: what the methodology audit proposed and the plan does not hold (core/audit_open_items.py), the first
    section, its note then one entry per item (so a long list is split by items, never left out whole), shown so the reader
    does not take it for the plan."""
    design = design if isinstance(design, dict) else {}
    protocol = protocol if isinstance(protocol, dict) else {}
    view = _raw_sections(design, protocol)

    def clean(node: Any, values: list[float]) -> Any:
        if isinstance(node, str):
            return _pairs.scrub(node, values)
        if isinstance(node, list):
            return [clean(x, values) for x in node]
        if isinstance(node, dict):
            return {k: clean(v, values) for k, v in node.items()}
        return node

    if "checks" in view:
        owners = _oracle.declared(protocol)
        view["checks"] = [{**c, "check": clean(c["check"], _owned_values(o)),
                           **dict(zip(("name", "measure"), _check_names(o)))} for c, o in zip(view["checks"], owners)]
    if "equations" in view:
        try:
            from . import equation_tests as _eqt

            worked = {str(r["id"]): _text_numbers(r.get("expected")) for r in _eqt.example_rows(protocol)}
        except Exception:  # noqa: BLE001 -- a plan whose examples cannot be read shows its equations as written
            worked = {}
        view["equations"] = [clean(e, [v for v in worked.get(str(e.get("id")), []) if abs(v) not in (0, 1)])
                             for e in view["equations"]]
    if open_items and open_items.get("items"):
        view = {_AUDIT_SECTION: [{"note": open_items.get("note")}, *open_items["items"]], **view}
    return view


#: The key that names one item of a list section of the plan (what :func:`requirements` lists in ``defined_by``).
_ITEM_KEY = {"metrics": "id", "equations": "id", "steps": "id", "definitions": "metric", "checks": "name"}


def _holds(sections: dict[str, Any]) -> dict[str, list[str]]:
    """The plan items a request holds, ``{section: [key, ...]}``, from the sections it was given: a dict section holds its
    keys, a list section the identifying key of each item it holds (:data:`_ITEM_KEY`)."""
    out: dict[str, list[str]] = {}
    for name, value in sections.items():
        key = _ITEM_KEY.get(name)
        if isinstance(value, dict):
            out[name] = [str(k) for k in value]
        elif isinstance(value, list) and key:
            out[name] = [_text(item.get(key)) for item in value if isinstance(item, dict) and _text(item.get(key))]
        else:
            out[name] = []
    return out


def _dump(sections: dict[str, Any], note: str = "") -> str:
    return json.dumps(sections, indent=1, default=str) + note


def plan_views(design: dict[str, Any] | None, protocol: dict[str, Any] | None,
               limit: int | None = None, open_items: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The plan as text for the requests of a reading: ``[{"text", "sections", "left_out", "holds"}]`` (``holds``: the plan
    items the entry shows, ``{section: [key, ...]}``), one entry when the plan fits in
    ``limit`` characters. A plan that does not fit is split by whole sections into several entries (a section that is a
    list of items is split by its items), each saying which sections the others hold; nothing is dropped to make it fit.
    A section that does not fit a request alone is left out, whole, and named in ``left_out`` (a list section loses only
    an item that does not fit alone, and the entry counts them). No entry is longer than ``limit``."""
    limit = _MAX_PLAN_CHARS if limit is None else limit
    sections = plan_sections(design, protocol, open_items)
    left_out: list[str] = []

    def note_for(shared: list[str], elsewhere: list[str], partial: list[str], told: bool = True) -> str:
        parts = []
        if left_out and told:
            parts.append(f"these sections of the plan are not shown: {', '.join(left_out)}")
        if elsewhere:
            parts.append(f"these sections are in the plan given with the other requests of this reading: {', '.join(elsewhere)}")
        if partial:
            parts.append(f"the other items of these sections are in the plan given with the other requests of this "
                         f"reading: {', '.join(partial)}")
        return "\n(" + "; ".join(parts) + ")" if parts else ""

    def fit(text: str) -> str:
        return text if len(text) <= limit else text[:limit]  # only when the note alone is longer than a request

    if len(_dump(sections, note_for([], [], []))) <= limit:
        return [{"text": _dump(sections, note_for([], [], [])), "sections": list(sections), "left_out": left_out,
                 "holds": _holds(sections)}]
    # A piece is a section, or a run of items of a list section. It is left out only when it does not fit a request alone
    # (a request holds the piece and the shortest note); the pieces are packed by a bound on the notes, then every request
    # is composed with its real note and, when that is over the cap, the piece goes into a request of its own.
    least = len(note_for([], [], []))
    omitted: dict[str, int] = {}  # items too long for a request alone, counted once per section
    alone = limit - least
    room = max(limit // 2, limit - 2500)
    pieces: list[tuple[str, Any]] = []
    for name, value in sections.items():
        if len(_dump({name: value})) <= room:
            pieces.append((name, value))
        elif isinstance(value, list) and value:
            chunk: list[Any] = []
            for item in value:
                if len(_dump({name: [*chunk, item]})) > room and chunk:
                    pieces.append((name, chunk))
                    chunk = []
                if len(_dump({name: [item]})) > alone:
                    omitted[name] = omitted.get(name, 0) + 1
                    continue
                chunk.append(item)
            if chunk:
                pieces.append((name, chunk))
        elif len(_dump({name: value})) <= alone:
            pieces.append((name, value))
        else:
            left_out.append(name)
    left_out.extend(f"{n}: {k} item{'s' if k != 1 else ''} left out" for n, k in omitted.items())
    solo: set[int] = set()  # pieces that go into a request of their own
    ids = list(range(len(pieces)))
    while True:
        groups: list[dict[str, Any]] = []
        members: list[list[int]] = []
        for i in ids:
            name, value = pieces[i]
            for g, m in zip(groups, members):
                if i not in solo and not (m[0] in solo) and name not in g and len(_dump({**g, name: value})) <= room:
                    g[name] = value
                    m.append(i)
                    break
            else:
                groups.append({name: value})
                members.append([i])
        every = list(dict.fromkeys(n for g in groups for n in g))
        split = {n for n in every if sum(1 for g in groups if n in g) > 1}
        texts = [_dump(g, note_for(list(g), [n for n in every if n not in g], sorted(n for n in g if n in split)))
                 for g in groups]
        told = [True] * len(groups)
        for k, g in enumerate(groups):
            if len(texts[k]) > limit and len(members[k]) == 1:
                # a section that fits alone is not lost to the note about ANOTHER section: this request goes without the
                # line about what was left out (the record names it, and a request that has room carries the line)
                for others in ([n for n in every if n not in g], []):
                    short = _dump(g, note_for(list(g), others, sorted(n for n in g if n in split), False))
                    if len(short) <= limit:
                        texts[k], told[k] = short, False
                        break
        over = next((k for k, t in enumerate(texts) if len(t) > limit), None)
        if over is None:
            break
        if len(members[over]) > 1:  # too long with its real note: the biggest piece goes alone
            solo.add(max(members[over], key=lambda i: len(_dump({pieces[i][0]: pieces[i][1]}))))
            continue
        name, value = pieces[members[over][0]]  # does not fit even alone with its note: left out
        ids.remove(members[over][0])
        left_out.append(f"{name}: {len(value)} item{'s' if len(value) != 1 else ''} left out"
                        if isinstance(value, list) else name)
    if not groups:  # nothing fits: the request says so and holds no section
        return [{"text": fit(_dump({}, note_for([], [], []))), "sections": [], "left_out": left_out, "holds": {}}]
    out = [{"text": t, "sections": list(g), "left_out": left_out, "holds": _holds(g)} for t, g in zip(texts, groups)]
    if left_out and not any(told):  # no request had room to say what was left out: one with no section says it
        out.append({"text": fit(_dump({}, note_for([], every, []))), "sections": [], "left_out": left_out, "holds": {}})
    return out


def plan_view_fit(design: dict[str, Any] | None, protocol: dict[str, Any] | None,
                  limit: int | None = None, open_items: dict[str, Any] | None = None) -> tuple[str, list[str]]:
    """``(the first request's plan text, the sections left out)`` of :func:`plan_views`."""
    first = plan_views(design, protocol, limit, open_items)[0]
    return first["text"], first["left_out"]


def plan_view(design: dict[str, Any] | None, protocol: dict[str, Any] | None,
              open_items: dict[str, Any] | None = None) -> str:
    """What the reading is made against, as JSON text (:func:`plan_sections`). Never a check's expected value, tolerance
    or worked answer: the reader is asked what is wrong, not what a number should be."""
    return plan_view_fit(design, protocol, open_items=open_items)[0]


def reportable_values(design: dict[str, Any] | None, protocol: dict[str, Any] | None) -> list[float]:
    """The values replaced in what the reader writes: the plan's hidden values (:func:`hidden_values`)."""
    return hidden_values(design, protocol)


#: Reader requests in a quest (every part of every reading, each counted on disk before it is made). A reading of code the
#: size of the longest study measured so far takes 6 requests; a quest has at most MAX_REVIEWS + RUN_REPAIR_READS = 6
#: readings, 36 requests when every reading asks each part once. 60 leaves room for the second ask of 24 of them. When it
#: is spent a reading is not made and the record says so.
MAX_READER_CALLS = 60


class BudgetSpent(Exception):
    """The quest's reader requests (:data:`MAX_READER_CALLS`) are used up."""


#: The least an open item of the audit is shown with (characters of its text), however many there are.
_MIN_ITEM_CHARS = 200


def _cut(text: Any, n: int) -> str:
    text = text if isinstance(text, str) else json.dumps(text, default=str)
    return text if len(text) <= n else text[:max(n - 3, 0)] + "..."


#: The most of the audit's note the reader is shown.
_NOTE_CAP = 500
_ITEM_FIELDS = ("proposed", "not_applied_because", "audit_said", "audit_fix")


def compact_items(open_items: dict[str, Any] | None, room: int) -> tuple[str, list[dict[str, Any]]]:
    """The audit's open items as the reader is shown them: ``(text, [{"part", "chars", "cut", "shown", ...}])``, the text
    never longer than ``room``. Each item has an equal share of ``room`` (never under :data:`_MIN_ITEM_CHARS`) and keeps its
    ``part`` whole; the share goes first to ``proposed`` and ``not_applied_because``, then ``audit_said`` from what is left,
    and ``audit_fix`` only from leftover room. When the items do not fit even at the least share, fields are dropped in the
    order ``audit_fix``, ``audit_said``, ``proposed`` (never ``part``); when ``part`` and the reason of every item do not fit,
    as many whole items as fit are shown, in record order, and the text says how many more are in the record. The full items
    stay in the record and go to the code writer unchanged."""
    items = list((open_items or {}).get("items") or [])
    if not items:
        return "", []
    note = _cut(str((open_items or {}).get("note") or ""), _NOTE_CAP)
    head = (note + "%s%s" % (chr(10), chr(10)) if note else "") + "```json" + chr(10)
    full = [{k: (it.get(k) if isinstance(it.get(k), str) else json.dumps(it.get(k), default=str)) for k in _ITEM_FIELDS}
            for it in items]
    for f in full:
        for k in _ITEM_FIELDS:
            if f[k] == "null":
                f[k] = ""

    def row_of(i: int, share: int, fields: tuple[str, ...]) -> dict[str, Any]:
        f = full[i]
        left = share
        got: dict[str, str] = {}
        plen, rlen = len(f["proposed"]) if "proposed" in fields else 0, len(f["not_applied_because"])
        p_take = min(plen, max(left // 2, left - rlen))
        r_take = min(rlen, left - p_take)
        for k, n in (("proposed", p_take), ("not_applied_because", r_take)):
            if k in fields and f[k]:
                got[k], left = _cut(f[k], n), left - n
        for k in ("audit_said", "audit_fix"):
            if k in fields and f[k] and left > 0:
                got[k] = _cut(f[k], left)
                left -= len(got[k])
        return {"part": items[i].get("part"), **got}

    def build(share: int, fields: tuple[str, ...], count: int) -> tuple[str, list[dict[str, Any]]]:
        shown = [row_of(i, share, fields) for i in range(count)]
        tail = (chr(10) + f"{len(items) - count} more open item{'s' if len(items) - count != 1 else ''} "
                "are in the record, not shown here") if count < len(items) else ""
        info = []
        for i in range(len(items)):
            row = shown[i] if i < count else {}
            info.append({"part": items[i].get("part"), "shown": i < count, "chars": len(json.dumps(row, default=str)),
                         "cut": i >= count or any(len(row.get(k, "")) < len(full[i][k]) or (k not in row and full[i][k])
                                                  for k in _ITEM_FIELDS),
                         "proposed_whole": i < count and row.get("proposed", "") == full[i]["proposed"],
                         "reason_whole": i < count and row.get("not_applied_because", "") == full[i]["not_applied_because"]})
        return head + json.dumps(shown, indent=1, default=str) + chr(10) + "```" + tail, info

    levels = [_ITEM_FIELDS, _ITEM_FIELDS[:3], _ITEM_FIELDS[:2], ("not_applied_because",)]
    for fields in levels:
        share = max(_MIN_ITEM_CHARS, room // len(items))
        text, info = build(share, fields, len(items))
        for _ in range(12):  # the keys and quotes of an item are not part of its share: shrink until the whole text fits
            if len(text) <= room or share <= _MIN_ITEM_CHARS:
                break
            share = max(_MIN_ITEM_CHARS, int(share * room / len(text)) - 1)
            text, info = build(share, fields, len(items))
        if len(text) <= room:
            return text, info
    for count in range(len(items) - 1, -1, -1):  # as many whole items as fit, in record order
        text, info = build(_MIN_ITEM_CHARS, ("not_applied_because",), count)
        if len(text) <= room:
            return text, info
    return "", [{**x, "shown": False, "chars": 0, "cut": True, "proposed_whole": False, "reason_whole": False} for x in info]


def plan_requests(design: dict[str, Any] | None, protocol: dict[str, Any] | None,
                  open_items: dict[str, Any] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    """The plan for the requests of a reading: ``[{"text", "sections", "left_out", "holds", "open_items", "items"}]``. The plan
    proper is whole in every request (one entry); the audit's open items come beside it in a compact form
    (:func:`compact_items`) cut to the room the plan leaves under ``limit``. Only a plan proper that does not leave
    :data:`_MIN_ITEM_CHARS` an item under the cap is split (:func:`plan_views`) into several entries, and then every code
    part is read with every one of them (:func:`reading_calls`); each entry carries the items too."""
    limit = _MAX_PLAN_CHARS if limit is None else limit
    n_items = len((open_items or {}).get("items") or [])
    # the heading, the note and the json skeleton of the items take a little more than the items themselves
    overhead = 400 + min(len(str((open_items or {}).get("note") or "")), _NOTE_CAP) if n_items else 0
    floor = n_items * (_MIN_ITEM_CHARS + 120) + overhead
    views = plan_views(design, protocol, limit=limit - floor if n_items else limit)
    out = []
    for v in views:
        room = limit - len(v["text"])
        text, info = compact_items(open_items, room)
        out.append({"text": v["text"], "sections": v["sections"], "left_out": v["left_out"], "holds": v["holds"],
                    "open_items": text, "items": info})
    return out


def asked_ids(reqs: list[dict[str, Any]], plans: list[dict[str, Any]]) -> list[list[str]]:
    """For each plan entry of a reading (``plans``, each with ``holds``), the ids of the requirements its requests must
    judge. A verdict is made only by a request that was given the plan's definition of what it judges: when the plan is
    split, a request whose plan part lacks the entry that defines a requirement (a metric's entry in ``metrics`` or
    ``definitions``, a setting's in ``grid``, a check's, an equation's) would judge it without that definition and could
    return ``different`` where the requests that have it say ``implemented``; ranked above ``implemented`` when the verdicts
    are merged, it would win. So a requirement is asked of the entries that hold every plan item that defines it. Items no
    entry holds (left out of every request) are ignored; a requirement with no item held anywhere (a dependent variable, a
    figure, or all its items left out) is asked of every entry. When no entry holds all of its items, it is asked of the
    entries that hold the most of them. Every code part is read with every plan part, so the code that implements it is
    still read beside its definition."""
    held = [{(s, k) for s, keys in (p.get("holds") or {}).items() for k in keys} for p in plans]
    anywhere = set().union(*held) if held else set()
    asked: list[list[str]] = [[] for _ in plans]
    for r in reqs:
        present = {(s, k) for s, k in (tuple(x) for x in r.get("defined_by") or []) if (s, k) in anywhere}
        counts = [len(present & h) for h in held]
        best = max(counts, default=0)
        for j, n in enumerate(counts):
            if not present or n == best:
                asked[j].append(r["id"])
    return asked


def reading_calls(code_dir: Path, design: dict[str, Any] | None, protocol: dict[str, Any] | None,
                  open_items: dict[str, Any] | None = None, reqs: list[dict[str, Any]] | None = None,
                  limit: int | None = None) -> list[dict[str, Any]]:
    """The requests of one reading, from FI's own record of what each is given: ``[{"code", "shown", "cut", "plan",
    "open_items", "items", "plan_sections", "holds", "left_out", "files", "code_index", "plan_index", "asked"}]``. The plan
    proper is whole in every request, so each code part is one request; a plan that cannot be had whole is split, and then
    every code part is read with every part of the plan. ``asked`` is the ids of the requirements (``reqs``,
    :func:`requirements`) the request must judge (:func:`asked_ids`); ``None``, every requirement, when ``reqs`` is not
    given. ``limit`` is the plan's size cap (default :data:`_MAX_PLAN_CHARS`)."""
    parts = source_parts_detail(code_dir) or [{"text": "", "shown": {}, "cut": []}]
    plans = plan_requests(design, protocol, open_items, limit)
    asked = asked_ids(reqs, plans) if reqs is not None else [None] * len(plans)
    out = []
    for i, part in enumerate(parts):
        for j, plan in enumerate(plans):
            out.append({"code_index": i, "plan_index": j, "code": part["text"], "shown": part["shown"], "cut": part["cut"],
                        "plan": plan["text"], "open_items": plan["open_items"], "items": plan["items"],
                        "plan_sections": plan["sections"], "holds": plan["holds"], "left_out": plan["left_out"],
                        "files": sorted(part["shown"]), "asked": asked[j]})
    return out


#: What a reading of one part of the code left behind, kept so a request whose text nobody changed is not asked again (:func:`core.reuse_key.answer_key`).
READING_CACHE = Path(".fi") / "code_reading_cache.json"


def part_label(call: dict[str, Any], count: int) -> str:
    """A part of the code in plain words, for the quality report: "part 3 of 12 (simulate.py lines 400-520)"."""
    where = []
    for name, ranges in sorted((call.get("shown") or {}).items()):
        where.append(name + " lines " + ", ".join(f"{a}-{b}" for a, b in ranges))
    return f"part {int(call.get('code_index', 0)) + 1} of {count} ({'; '.join(where)})"


def load_reading_cache(quest_root: Path) -> dict[str, Any]:
    try:
        data = json.loads((Path(quest_root) / READING_CACHE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_reading_cache(quest_root: Path, cache: dict[str, Any]) -> None:
    path = Path(quest_root) / READING_CACHE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, default=str), encoding="utf-8")
    except OSError:
        pass


def parse_logic(reply: Any, reqs: list[dict[str, Any]], values: list[float] | None = None) -> list[dict[str, Any]]:
    """The problems the reader found in how the code computes what the plan says (``findings`` of its reply), as
    problems like a requirement's: ``{"id": "L1", "kind": "logic", "text", "status": "different", "file", "line", "note",
    "fix", "severity", "name" (the quantity), "constant", "headline"}``. A value of the plan's checks or equation
    examples a reader quoted is replaced (:func:`core.review_pairs.without_values`); the other numbers stay."""
    if not isinstance(reply, dict):
        return []
    headline = {_norm(r["name"]) for r in reqs if r.get("headline") and r.get("name")}
    out: list[dict[str, Any]] = []
    for f in _pairs.findings(reply.get("findings"), limit=FINDING_LIMIT):
        f = _pairs.without_values(f, values)
        match = _WHERE_RE.search(f["where"])
        quantity = f["quantity"]
        out.append({"id": f"L{len(out) + 1}", "kind": "logic", "text": f["what"], "status": DIFFERENT,
                    "file": match.group(1).replace("\\", "/").split("/")[-1] if match else "",
                    "line": int(match.group(2)) if match and match.group(2) else None,
                    "note": f["why"], "fix": f["fix"], "severity": f["severity"], "name": quantity,
                    "constant": bool(f.get("constant")), "where": f["where"],
                    "changes_result": f.get("changes_result"), "plan_conflict": bool(f.get("plan_conflict")),
                    "headline": bool(quantity) and _norm(quantity) in headline})
    return out


def merge_logic(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``old`` with the findings of ``new`` that say something it does not (one finding is one place and one fault)."""
    out = list(old)
    seen = {(v["where"], v["text"]) for v in out}
    for v in new:
        if (v["where"], v["text"]) not in seen:
            out.append({**v, "id": f"L{len(out) + 1}"})
            seen.add((v["where"], v["text"]))
    return out


def reply_said_nothing(verdicts: list[dict[str, Any]] | None, logic: list[dict[str, Any]], listed: list[str]) -> bool:
    """Whether the reader's answers add up to no review: no requirement is missing or different, no problem of logic is
    named, nothing it checked is listed, and no requirement it calls implemented says where (file or line) or why."""
    shown = any(v["file"] or v["line"] or v["note"] for v in verdicts or [] if v["status"] == IMPLEMENTED)
    return _pairs.said_nothing(logic, listed, other_problem=bool(problems(verdicts or [])), evidence=shown)


_ORDER = {"high": 0, "medium": 1, "low": 2}
_SIMULATION_KINDS = ("sweep", "check", "equation", "logic")


def severity_of(v: dict[str, Any]) -> str:
    """How serious an open problem is: a finding says so itself; a requirement of the plan that is missing or different is
    high when it is about a headline quantity, else medium."""
    if v.get("kind") == "logic":
        return v.get("severity") if v.get("severity") in _ORDER else "medium"
    return "high" if v.get("headline") else "medium"


def open_counts(problems: list[dict[str, Any]]) -> tuple[int, int]:
    """``(open findings, open high-severity findings)``."""
    return len(problems), sum(1 for v in problems if severity_of(v) == "high")


def files_for(problems: list[dict[str, Any]], code_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """The file each problem is to be repaired in, ``{"<path under code/>": [problems]}`` (the most serious first). The file
    a finding names wins (``model.py`` is the model's package, ``simulate.py``, ``experiment.py``); a finding that names
    none, or one that is not a file of the code, goes by what it is about: the simulation for a swept parameter, a check's
    measure, an equation or a fault of logic, the analysis for the rest."""
    from . import code_layout as _layout

    code_dir = Path(code_dir)
    scripts = [n for n in ("simulate.py", "experiment.py") if (code_dir / n).is_file()]
    candidates = [*scripts, *sorted(_layout.package_sources(code_dir))]
    by_name: dict[str, str] = {}
    for rel in candidates:
        by_name.setdefault(Path(rel).name.lower(), rel)
    fallback = {"simulation": "simulate.py" if "simulate.py" in scripts else (scripts[0] if scripts else ""),
                "analysis": "experiment.py" if "experiment.py" in scripts else (scripts[0] if scripts else "")}
    out: dict[str, list[dict[str, Any]]] = {}
    ranked = sorted(enumerate(problems), key=lambda iv: (_ORDER[severity_of(iv[1])], not iv[1].get("headline"), iv[0]))
    for _i, v in ranked:
        named = Path(str(v.get("file") or "").replace("\\", "/")).name.lower()
        rel = by_name.get(named) if named else None
        if rel is None:
            rel = fallback["simulation" if v.get("kind") in _SIMULATION_KINDS else "analysis"]
        if rel:
            out.setdefault(rel, []).append(v)
    return out


def findings_text(items: list[dict[str, Any]]) -> str:
    """The findings of one repair request, each IN FULL (where, what, why, fix, severity): nothing is cut."""
    lines = []
    for n, v in enumerate(items, 1):
        where = (v.get("where") or "") if v.get("kind") == "logic" else ""
        if not where and v.get("file"):
            where = f"{v['file']}" + (f":{v['line']}" if v.get("line") else "")
        head = f"{n}. [{severity_of(v)}] "
        if v.get("kind") == "logic":
            lines.append(head + f"Where: {where or 'not stated'}\n   What is wrong: {v['text']}\n"
                         f"   Why it is wrong against the plan: {v.get('note') or 'not stated'}\n"
                         f"   How to fix it: {v.get('fix') or 'not stated'}")
        else:
            what = "is missing from the code" if v["status"] == MISSING else "is implemented differently from the plan"
            lines.append(head + f"Where: {where or 'not stated'}\n   What is wrong: the plan's {v.get('kind')} \"{v['text']}\" {what}\n"
                         f"   Why it is wrong against the plan: {v.get('note') or 'the plan requires it'}\n"
                         "   How to fix it: make the code compute it as the plan states, and put it where the plan says")
    return "\n\n".join(lines)


def equations_view(protocol: dict[str, Any] | None, values: list[float] | None = None) -> str:
    """The plan's equations for a repair request as JSON text: id, formula, role and source, never an example. The formula
    is whole, as the writer of the code was given it: with the numbers that equal a check's value taken out, ``1 - b^2``
    lost its exponent and tests and repairs were written from a formula with a hole."""
    model = (protocol or {}).get("model") if isinstance(protocol, dict) else None
    items = (model.get("equations") if isinstance(model, dict) and isinstance(model.get("equations"), list) else [])
    rows = [{k: _text(e.get(k), 400) if k == "formula" else _pairs.scrub(_text(e.get(k), 400), values)
             for k in ("id", "formula", "role", "source") if e.get(k)}
            for e in items if isinstance(e, dict)]
    return json.dumps(rows, indent=1)


_FILE_LINE = re.compile(r"^\s*#\s*file\s*:\s*([\w.\-/\\]+)\s*$", re.IGNORECASE)
_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_files(reply: str, allowed: list[str]) -> dict[str, str]:
    """The files a repair reply gives back, ``{"<path under code/>": text}``: each a fenced Python block whose first line is
    ``# file: <name>``; only a file of ``allowed`` (by path, else by its name alone) and only one that parses."""
    import ast

    by_name = {Path(a).name.lower(): a for a in allowed}
    out: dict[str, str] = {}
    reply = reply or ""
    after = 0  # where the prose before the next fence starts (the text inside a fence is never read as prose)
    for m in _BLOCK.finditer(reply):
        lines = m.group(1).strip("\n").splitlines()
        first = next((i for i, line in enumerate(lines) if line.strip()), None)
        marker = _FILE_LINE.match(lines[first]) if first is not None else None
        outside = False
        if not marker:
            # a marker written in prose, on the line right before the opening fence, names the file of that block
            prose = reply[after:m.start()].rstrip().splitlines()
            marker = _FILE_LINE.match(prose[-1]) if prose else None
            outside = marker is not None
        after = m.end()
        if not marker:
            continue
        if outside:
            first = -1
        name = marker.group(1).replace("\\", "/").strip("/")
        name = name[len("code/"):] if name.startswith("code/") else name
        rel = name if name in allowed else by_name.get(Path(name).name.lower())
        text = "\n".join(lines[first + 1:]).strip("\n") + "\n"
        if rel is None or not text.strip():
            continue
        try:
            ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        out[rel] = text
    return out


_MARK = "RESULT_JSON:"


def _starts_with_mark(node: ast.AST, names: dict[str, list[ast.AST]], depth: int = 0) -> bool:
    """Whether an expression is, statically, a text that begins with ``RESULT_JSON:`` (a literal, an f-string, a
    concatenation or ``%`` on one, a ``.format`` of one, or a name assigned one)."""
    if depth > 4:
        return False
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value.lstrip().startswith(_MARK)
    if isinstance(node, ast.JoinedStr):
        first = node.values[0] if node.values else None
        return isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value.lstrip().startswith(_MARK)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return _starts_with_mark(node.left, names, depth + 1)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        return _starts_with_mark(node.func.value, names, depth + 1)
    if isinstance(node, ast.Name):
        return any(_starts_with_mark(v, names, depth + 1) for v in names.get(node.id, []))
    return False


def prints_result_json(source: str) -> bool:
    """Whether the script has an executable statement that writes a line beginning ``RESULT_JSON:`` (``print(...)`` or a
    ``.write(...)``), the line FI reads the result from: not a comment, not a string that is never printed."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    names: dict[str, list[ast.AST]] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    names.setdefault(t.id, []).append(n.value)
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not n.args:
            continue
        f = n.func
        if (isinstance(f, ast.Name) and f.id == "print") or (isinstance(f, ast.Attribute) and f.attr == "write"):
            if _starts_with_mark(n.args[0], names):
                return True
    return False


def repair_problem(old: str, new: str, rel: str, *, equations: list[str], package: str = "") -> str:
    """Why a repaired file cannot replace the file (``""`` when it can): the repair changes what the findings name and
    nothing else, so it must keep every top-level function and constant the file had, every equation label, and (for the
    analysis) the line it prints its result on and its not importing the package."""
    from . import code_layout as _layout

    dropped = _layout.dropped_functions(old, new)
    if dropped:
        return "it dropped " + ", ".join(f"`{d}`" for d in dropped[:5]) + ", which the file had"
    for eid in equations:
        if _oracle._labelled_in(eid, old) and not _oracle._labelled_in(eid, new):
            return f"it lost the label `# {eid}`"
    if Path(rel).name == "experiment.py":
        if prints_result_json(old) and not prints_result_json(new):
            return "it no longer prints the RESULT_JSON line"
        if package and _layout.imports(new, package) and not _layout.imports(old, package):
            return f"it made experiment.py import the package `{package}`"
    return ""


#: What a record keeps from one code version to the next (the quest-wide counters and the history of the readings).
CARRIED = ("reviews_total", "send_backs", "round_starts", "repair_calls", "finding_calls", "test_calls", "readings", "converged", "repaired",
           "read_version", "issues", "same_model", "accepted_tests", "dropped_tests", "plan_conflicts", "read_problems", "round_fixed",
           "reader_calls")


def carried(record: dict[str, Any]) -> dict[str, Any]:
    """What a record for a new version of the code starts from: the quest-wide counters and the history of the readings,
    and, once a version was read, what the last reading left open (:func:`still_open`, as ``problems`` of a finished
    record). A flag sticks: a version no one reads (the readings are spent, a reading fails, the reader is the model that
    wrote the code) keeps those findings, so the paper and the gate still see them; a reading of the new
    version replaces them."""
    out = {k: record[k] for k in CARRIED if k in record}
    if record.get("read_version"):
        out.update(problems=still_open(record), final=True)
    return out


def earlier_block(previous: list[dict[str, Any]]) -> str:
    """For the reading of a version a repair made: the findings still open in the version before, to be judged again in this
    one (``""`` for a first reading)."""
    if not previous:
        return ""
    lines = []
    for v in previous:
        where = v.get("where") or (v.get("file") or "") + (f":{v['line']}" if v.get("line") else "")
        lines.append(f"- [{severity_of(v)}] {v['text']}" + (f" ({where})" if where else "")
                     + (f". Why: {v['note']}" if v.get("note") else ""))
    return ("# Findings still open in the version before this one\n\nThe code above is the version after a repair. An earlier "
            "reading of the version before it left these findings open. For each, say whether it still holds in THIS version: "
            "if it does, list it again under `findings` (the same place, what, why and fix); if it does not, leave it out. "
            "Then judge the plan's requirements again, and add any new problem you find.\n\n" + "\n".join(lines) + "\n")


def may_repair(record: dict[str, Any]) -> str:
    """Why the problems the last reading found are not to be repaired now (``""`` when they are): the rounds or the requests
    are spent, no reading is left to read the repaired version, or the last round made no fault a failing test showed
    pass its test (:func:`note_reading`)."""
    if int(record.get("send_backs") or 0) >= MAX_SEND_BACKS:
        return f"the {MAX_SEND_BACKS} rounds of repair allowed in a quest are spent"
    if int(record.get("round_starts") or 0) >= MAX_SEND_BACKS + MAX_ROUND_RESTARTS:
        return f"{MAX_ROUND_RESTARTS} rounds of repair were cut short and started again; no more are started"
    if int(record.get("finding_calls") or 0) >= MAX_FINDING_CALLS:
        return f"the {MAX_FINDING_CALLS} model requests allowed for repairing findings in a quest are spent"
    if int(record.get("reviews_total") or 0) >= MAX_REVIEWS:
        return "no reading is left to read a repaired version"
    if record.get("converged") is False:
        return "the last round of repairs made no fault a failing test showed pass its test"
    return ""


def read_cap(*, final: bool, after_run_repair: bool = False) -> int:
    """The most readings a quest may have spent for a read to be made now: all but the reserved one for an intermediate
    version, all of them for the version about to run, and :data:`RUN_REPAIR_READS` more for a version a repair of the run
    itself changed (its results are the ones reported, so it is read)."""
    if not final:
        return MAX_REVIEWS - RESERVED_FOR_FINAL
    return MAX_REVIEWS + (RUN_REPAIR_READS if after_run_repair else 0)


def may_read(record: dict[str, Any], *, final: bool, after_run_repair: bool = False) -> bool:
    """Whether a reading is left (:func:`read_cap`)."""
    return int(record.get("reviews_total") or 0) < read_cap(final=final, after_run_repair=after_run_repair)


def note_reading(record: dict[str, Any], version_now: str, problems: list[dict[str, Any]],
                 code_dir: Path | None = None) -> None:
    """Record a reading: the open findings in it (distinct issues, when ``code_dir`` is given: the id of each finding is
    stable, :mod:`core.code_findings`) and the ones that can change a reported result. When it is the reading of a version
    a repair made, the repairs have converged while each round made a fault a failing test showed pass its test
    (``round_fixed``, counted by the repair round): FI's own test runs, not the reader's list, which can name the same
    problem again under a new id (a real quest stopped its repairs when the second reading reworded three findings). A
    record without that count compares the open issues that change a result with the reading before."""
    from . import code_findings as _issues
    from . import finding_repair as _repair

    readings = [r for r in record.get("readings") or [] if isinstance(r, dict)]
    n = len(readings) + 1
    if code_dir is not None:
        _issues.index_problems(problems, Path(code_dir))
        _issues.update_issues(record, problems, n, version_now)
        _repair.reopen_changed(record, Path(code_dir))
        _issues.set_aside_own(record, Path(code_dir), version_now)
        problems[:] = [v for v in problems if not (record.get("issues", {}).get(v.get("fid")) or {}).get("fi_own")]
        total = len(_issues.open_issues(record))
        changing = len(_issues.changing_open(record))
        high = sum(1 for i in _issues.open_issues(record) if i.get("severity") == "high")
    else:
        total, high = open_counts(problems)
        changing = high
    entry: dict[str, Any] = {"n": n, "version": version_now, "open": total, "high": high, "changing": changing}
    if code_dir is not None:
        entry["ids"] = [i["id"] for i in _issues.open_issues(record)]
    fixed = record.pop("round_fixed", None)
    if code_dir is not None:
        entry["shown_failing"] = sum(1 for i in _issues.issues_of(record).values() if isinstance(i, dict)
                                     and i.get("demonstrated") is True and i.get("outcome") not in (_issues.FIXED, _issues.GONE))
    if record.get("repaired") and readings:
        before = readings[-1]
        before_changing = int(before.get("changing", before.get("high")) or 0)
        if isinstance(fixed, int) and not isinstance(fixed, bool):
            improved = fixed > 0
            entry["fixed_in_round"] = fixed
        else:
            improved = changing < before_changing or (
                changing == before_changing == 0 and total < int(before.get("open") or 0))
        entry["improved"] = improved
        record["converged"] = bool(improved) and record.get("converged") is not False
    record["repaired"] = False
    readings.append(entry)
    record["readings"] = readings


def final_read(quest_root: Path, code_dir: Path) -> bool:
    """Whether the version of the code that is there now is the one a second model read last."""
    record = load(quest_root)
    return bool(record.get("read_version")) and record.get("read_version") == version(code_dir)


def metrics_line(record: dict[str, Any]) -> str:
    """The readings in one sentence: the open findings in each (for run.log and the quality report)."""
    readings = [r for r in record.get("readings") or [] if isinstance(r, dict)]
    if not readings:
        return ""
    from . import code_findings as _issues

    return ("open issues per reading: " + ", ".join(
        f"{r.get('open')} ({r.get('changing', r.get('high'))} can change a result)" for r in readings)
        + ("; the repairs converged" if record.get("converged") else
           "; the repairs did not converge" if record.get("converged") is False else "")
        + (f"; {line}" if (line := _issues.convergence_line(record)) else ""))


def directive(items: list[dict[str, Any]]) -> str:
    """What stands where a traceback would in the repair request: plain, naming each requirement, never a number."""
    lines = []
    for v in items:
        where = f" (see {v['file']}" + (f", line {v['line']}" if v["line"] else "") + ")" if v["file"] else ""
        if v.get("kind") == "logic":
            # A fault in how something is computed: where, what, why and how to fix, without any value.
            fix = f" Fix: {v['fix']}" if v.get("fix") else ""
            lines.append(f"- {v['text'].rstrip('.')}{where}" + (f". Why: {v['note']}" if v["note"] else "") + f".{fix}")
            continue
        what = "is missing from the code" if v["status"] == MISSING else "is implemented differently from the plan"
        lines.append(f"- {v['text']}: this {what}{where}" + (f". {v['note']}" if v["note"] else "."))
    return ("This code has NOT been run, and it has not failed: the account of a crash above does not apply. FI "
            "compared it with what the plan requires it to compute, and these requirements are not met:\n"
            + "\n".join(lines)
            + "\n\nChange exactly this: make the code do each of them as the plan states, and nothing else. Keep "
            "everything else unchanged: the same functions, the handling of FI_PILOT and FI_REPLICATE_SEED, and the "
            "final RESULT_JSON line (with the added quantities in it). Do not invent a value for a quantity: compute it.")


def load(quest_root: Path) -> dict[str, Any]:
    try:
        data = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save(quest_root: Path, record: dict[str, Any]) -> None:
    path = Path(quest_root) / RECORD
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    except OSError:
        pass


def not_computed(quest_root: Path, code_dir: Path) -> list[dict[str, Any]]:
    """The requirements the final version of the code still does not meet (empty when the record is for other code)."""
    record = load(quest_root)
    if not record.get("final") or record.get("version") != version(code_dir):
        return []
    from . import code_findings as _issues

    refuted = {fid for fid, i in _issues.issues_of(record).items() if isinstance(i, dict) and i.get("refuted_by")}
    return [v for v in record.get("problems") or [] if isinstance(v, dict) and v.get("fid") not in refuted]


def headline_missing(quest_root: Path, code_dir: Path) -> list[str]:
    """The headline requirements the code is still said to miss. (A problem of logic is not a missing quantity: see
    :func:`headline_constant`.)"""
    return [v["text"] for v in not_computed(quest_root, code_dir)
            if v.get("headline") and not v.get("contradicted") and v.get("kind") != "logic" and v.get("status") == MISSING]


def headline_constant(quest_root: Path, code_dir: Path) -> list[str]:
    """The headline quantities a high-severity finding calls constant and the run's own results confirm are constant
    (:func:`resolve_logic`)."""
    return [v["text"] for v in not_computed(quest_root, code_dir) if v.get("confirmed") and v.get("headline")]


def _norm(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def in_results(name: str, result: Any) -> bool:
    """Whether the run's own results hold a value under exactly ``name``, ignoring case, punctuation and underscores
    (``Quality_Factor`` and ``qualityFactor`` are one name; ``error_count`` is not ``error``): a number, or a
    non-empty list or mapping, never null or a flag."""
    want = _norm(name)
    if not want:
        return False

    def holds(value: Any) -> bool:
        if isinstance(value, bool) or value is None:
            return False
        if isinstance(value, (int, float)):
            return True
        return isinstance(value, (list, tuple, dict)) and len(value) > 0

    def walk(node: Any) -> bool:
        if isinstance(node, dict):
            return any((_norm(k) == want and holds(v)) or walk(v) for k, v in node.items())
        if isinstance(node, (list, tuple)):
            return any(walk(v) for v in node if isinstance(v, (dict, list)))
        return False

    return walk(result)


def _holds_numbers(value: Any) -> bool:
    """Whether ``value`` is a number, or a list or mapping with a number somewhere in it (a flag, null and text are not)."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, dict):
        return any(_holds_numbers(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_numbers(v) for v in value)
    return False


def _keys_with_numbers(result: Any) -> list[str]:
    """Every key, at any depth, whose value holds a number."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if _holds_numbers(v):
                    out.append(str(k))
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(result)
    return out


#: Words that make a key the interval or uncertainty of the quantity before them (``_ci95``, ``_lo``, ``_bootstrap_95``,
#: ``_se``); any other word after a quantity's name makes another quantity of its own (``_bias``, ``_coverage``).
_INTERVAL_WORDS = frozenset({"ci", "lo", "hi", "low", "high", "lower", "upper", "se", "stderr", "interval", "intervals",
                             "bound", "bounds", "bootstrap", "wilson", "student", "t", "percentile", "band"})


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", str(text)).lower()) if t]


def _interval_remainder(key: str, stem_tokens: list[str]) -> bool:
    """Whether ``key`` is ``stem_tokens`` followed only by interval or uncertainty words (and numbers: ``_95``)."""
    toks = _tokens(key)
    if toks[:len(stem_tokens)] != stem_tokens or len(toks) == len(stem_tokens):
        return False
    rest = toks[len(stem_tokens):]
    return all(t in _INTERVAL_WORDS or re.fullmatch(r"ci?\d*|\d+", t) for t in rest)


def names_a_key(name: Any) -> bool:
    """Whether a plan's name for a quantity is written as an identifier a result can carry as a key (``settle_time``,
    ``Hit-Rate``), not as a sentence ("the mean time to settle, per setting"). FI matches a name to the run's keys only
    for the first kind: a sentence is a description the plan wrote for a reader, no key of any result is ever spelled like
    it, and a match of words would need a new exception for every new wording."""
    text = str(name or "").strip()
    return 0 < len(text) <= 80 and not re.search(r"\s", text)


def _the_longer_form_of(want_tokens: list[str], keys: list[str]) -> str | None:
    """The one key of the results that is the plan's name written with more words in it (``Ea_lnA_correlation`` for
    ``Ea_lnA_empirical_correlation``): the plan's words, in the plan's order, all inside the key's words. Only when the
    name has two words or more and exactly one such key exists (the intervals of a key go with it, not beside it); with
    none, or with several that could each be it, ``None``: FI does not choose between them."""
    if len(want_tokens) < 2:
        return None

    def inside(key: str) -> bool:
        it = iter(_tokens(key))
        return all(any(t == u for u in it) for t in want_tokens)

    found = {k for k in keys if inside(k)}
    alone = [k for k in found if not any(o != k and _interval_remainder(k, _tokens(o)) for o in found)]
    return alone[0] if len(alone) == 1 else None


def named_in_results(name: str, result: Any, others: Any = ()) -> set[str]:
    """The keys of the run's results (at any depth, holding a number) that are the quantity the plan calls ``name``, and its
    intervals. Case, punctuation and underscores are ignored. ``others``: results FI's own record shows are not ``name``
    (declared results a rerun of the study compared and found unchanged): a key that is one of them is never taken as
    ``name`` or its interval by the likeness of the names (``x`` is not the key of ``x_stderr`` when the rerun moved only
    ``x_stderr``).

    * When a key is the quantity itself (the same name, or a shorter key the plan's name is a longer form of, at least six
      characters), those keys are it, and a key that only begins with the name goes with it only when what follows is an
      interval or uncertainty form (``_ci95``, ``_lo``, ``_bootstrap_95``, ``_se``). Another quantity's word after the name
      (``accuracy_bias`` beside ``accuracy``) stays.
    * When no key is the quantity itself, a key that begins with the name stands for it when it is the one such key whose
      remainder is not an interval form (a unit-suffixed name); with several, the one with the shortest remainder if that is
      unique, else none. Keys that are intervals of the name go too."""
    want = _norm(name)
    if len(want) < 2:
        return set()
    apart = {_norm(d) for d in others or ()} - {want, ""}
    keys = [k for k in _keys_with_numbers(result) if _norm(k) not in apart]
    normed = {k: _norm(k) for k in keys}
    own = {k for k, n in normed.items() if n and (n == want or (len(n) >= 6 and want.startswith(n)))}
    stems: list[list[str]] = []
    if own:
        found = set(own)
        stems = [_tokens(k) for k in own]
    else:
        prefixed = [k for k, n in normed.items() if n.startswith(want) and n != want]
        wt = _tokens(name)
        plain = [k for k in prefixed if not _interval_remainder(k, wt)]
        found = {k for k in prefixed if _interval_remainder(k, wt)}
        pick = None
        if len(plain) == 1:
            pick = plain[0]
        elif plain:
            shortest = min(len(normed[k]) for k in plain)
            ties = [k for k in plain if len(normed[k]) == shortest]
            pick = ties[0] if len(ties) == 1 else None
        if pick is None and not prefixed and names_a_key(name):
            pick = _the_longer_form_of(wt, keys)
        if pick is not None:
            found.add(pick)
            stems = [_tokens(pick)]
        stems.append(wt)
    for k in keys:
        if any(_interval_remainder(k, st) for st in stems if st):
            found.add(k)
    return found


def reported_under_another_name(record: dict[str, Any], issue: dict[str, Any], result: Any) -> list[str]:
    """The keys under which the run's results hold what an issue calls missing, when that is all the issue says: every
    requirement it stands for in the latest reading is a quantity of the plan (a dependent variable, a metric) the reader
    called missing, and the results hold each one (:func:`named_in_results`: the name itself, or a longer key such as
    ``k_relative_bias_by_temp`` for ``k_relative_bias``). The reader is then contradicted by the results: the number is
    reported, under another name. ``[]`` otherwise -- a quantity said to be computed differently, a problem of logic, a
    figure, a check, an issue the latest reading does not list, or a quantity the results do not hold.

    A real run stopped without a paper on such an issue: its test asserted the plan's key in a dictionary that held the
    same per-temperature values under ``k_relative_bias_by_temp``."""
    names = missing_quantities(record, issue)
    keys: set[str] = set()
    for name in names:
        found = named_in_results(name, result)
        if not found:
            return []
        keys |= found
    return sorted(keys)


def _requirements_of(record: dict[str, Any], issue: dict[str, Any]) -> list[dict[str, Any]]:
    """The requirements of the latest reading that an issue stands for (by its ``fid``)."""
    fid = issue.get("id")
    return [v for v in record.get("read_problems") or [] if isinstance(v, dict) and fid and v.get("fid") == fid]


def missing_quantities(record: dict[str, Any], issue: dict[str, Any]) -> list[str]:
    """What the plan asks for that an issue says the code does not produce, when that is all the issue says: every
    requirement it stands for in the latest reading is one the reader called missing (a quantity of the plan, a planned
    figure, a swept setting, a check). ``[]`` otherwise. Such an issue makes no reported number wrong, whatever the reader
    says about its effect: a thing that is not there changes no value that is. It is a part not done, which the paper
    states; it never rests a stop on the reader's word. A quantity is named by the plan's name for it; any other kind by
    the requirement's own text (FI wrote it, from the plan)."""
    reqs = _requirements_of(record, issue)
    if not reqs or any(v.get("kind") == "logic" or v.get("status") != MISSING for v in reqs):
        return []
    names = [str(v.get("name") or "").strip() if v.get("kind") in QUANTITY_KINDS else str(v.get("text") or "").strip()
             for v in reqs]
    return list(dict.fromkeys(n for n in names if n))


def quantity_names(record: dict[str, Any], issue: dict[str, Any]) -> list[str]:
    """The names of the quantities an issue is about: those the latest reading gives its requirements, else the issue's
    own quantity."""
    names: list[str] = []
    for v in _requirements_of(record, issue):
        for n in [v.get("name"), *(v.get("quantities") if isinstance(v.get("quantities"), list) else [])]:
            if (n := str(n or "").strip()) and n not in names:
                names.append(n)
    if not names and str(issue.get("quantity") or "").strip():
        names.append(str(issue["quantity"]).strip())
    return names


def untied_dependents(record: dict[str, Any], issue: dict[str, Any], ids: list[str], headline: list[str]) -> list[str]:
    """The plan's dependent variables an issue is about when it is about nothing else and FI placed none of them on a declared
    result: every requirement the issue stands for (its stored reading) is a dependent variable the reader called missing, and
    the name is no declared result's id (``ids``: the metrics and derived results of the frozen plan), equal to none by case and
    punctuation, and is not the plan's main quantity (``headline``). No tie is made from a prefix or a contained id: a name is
    placed only by being exactly an id. ``[]`` otherwise."""
    reqs = _requirements_of(record, issue)
    if not reqs or not missing_quantities(record, issue):
        return []
    declared = {_norm(i) for i in ids} - {""}
    main = {_norm(h) for h in headline} - {""}
    names: list[str] = []
    for v in reqs:
        name = str(v.get("name") or "").strip()
        if v.get("kind") != "dependent variable" or v.get("headline") or not _norm(name) or _norm(name) in declared | main:
            return []
        names.append(name)
    return list(dict.fromkeys(names))


def unplaced_dependents(design: Any, protocol: Any, contract_only: bool = True) -> list[str]:
    """The plan's dependent variables (its own free text) that are not exactly a declared result's id (a metric or a derived
    result of the frozen plan, case and punctuation ignored): FI has not placed them on any declared result. Empty when the
    plan declares nothing. ``contract_only``: only a frozen plan of the contract form (the plan's model is asked before
    that form is written, so it passes False)."""
    protocol = protocol if isinstance(protocol, dict) else {}
    ids = [str(m.get("id")) for key in ("metrics", "derived") for m in (protocol.get(key) if isinstance(protocol.get(key), list) else [])
           if isinstance(m, dict) and str(m.get("id") or "").strip()]
    if not ids or (contract_only and protocol.get("form") != "contract"):
        return []
    variables = design.get("variables") if isinstance(design, dict) and isinstance(design.get("variables"), dict) else {}
    dependent = variables.get("dependent") if isinstance(variables.get("dependent"), list) else []
    declared = {_norm(i) for i in ids}
    return list(dict.fromkeys(_text(d, 120) for d in dependent if _text(d) and _norm(d) not in declared))


def headline_names(design: Any, protocol: Any) -> list[str]:
    """The names of the plan's main quantity: its first dependent variable and the metric its precision target is for."""
    reqs = requirements(design if isinstance(design, dict) else None, protocol if isinstance(protocol, dict) else None)
    return [str(r["name"]) for r in reqs if r.get("headline") and str(r.get("name") or "").strip()]


def headline_ids(headline: list[str], ids: list[str], labels: dict[str, str] | None = None,
                 families: dict[str, list[str]] | None = None) -> set[str]:
    """The declared results (``ids``) that the plan's main quantity names (``headline``: :func:`headline_names`): an id that is
    the name, an id whose words are all inside the name's words, or one whose plan label's words are. This is the same
    reading of the plan's words as :func:`about_headline` makes of a finding's; a headline written as a sentence matches the ids
    it spells out, and one that names no id leaves the set empty. ``families``: a name the plan's model said is only another
    word for several declared results (:func:`core.contract.family_labels`); a headline that is that name is those results."""
    labels = labels or {}
    out: set[str] = set()
    for name in headline:
        words = set(_tokens(name))
        for label, members in (families or {}).items():
            if _norm(label) == _norm(name):
                out |= {i for i in members if i in ids}
        for i in ids:
            mine = set(_tokens(i))
            label = set(_tokens(labels.get(i, "")))
            if _norm(i) == _norm(name) or (mine and mine <= words) or (label and label <= words):
                out.add(i)
    return out


def about_headline(record: dict[str, Any], issue: dict[str, Any], result: Any, headline: list[str]) -> bool:
    """Whether an issue may be about the study's main quantity: the reading says so, or one of its quantity names and a
    headline name hold one another (``yield`` and ``total_yield``), or the keys of the results it names are among the
    headline's. When in doubt it is: a fault there leaves nothing to report."""
    if missing_quantities(record, issue):
        # Said to be missing, not wrong: there is no number of the main quantity to be wrong, and the reader's word that
        # it is absent stops nothing (:func:`resolve_headline`); it is a part not done, which the paper states.
        return False
    if issue.get("headline"):
        return True
    exact = {n for n in (_norm(h) for h in headline) if n}
    wanted = [n for n in exact if len(n) >= 4]  # one name inside another only for names long enough to mean something
    for name in quantity_names(record, issue):
        n = _norm(name)
        if n in exact or (len(n) >= 4 and any(n in w or w in n for w in wanted)):
            return True
    mine = set(keys_of_issue(record, issue, result))
    return bool(mine) and any(mine & named_in_results(h, result) for h in headline)


def keys_of_issue(record: dict[str, Any], issue: dict[str, Any], result: Any) -> list[str]:
    """The keys of the run's results that hold the quantities an issue is about (:func:`named_in_results` for each of
    :func:`quantity_names`). ``[]`` when the results hold none of them."""
    keys: set[str] = set()
    names = quantity_names(record, issue)
    for name in names:
        keys |= named_in_results(name, result)
    if not keys:
        # The quantity's own key holding no number (an empty list, null, a text): it is still the result the issue is
        # about, and leaving it out removes it.
        wanted = {_norm(n) for n in names} - {""}
        keys = {k for k in _all_keys(result) if _norm(k) in wanted}
    return sorted(keys)


def declared_names(design: Any, protocol: Any, derived: Any = None) -> list[str]:
    """The names of the quantities the plan declares as results: its dependent variables and its metrics (FI's own
    reading of the plan, :func:`requirements`), and the id of each quantity the frozen protocol declares as worked out from
    the results (``derived``) in a counting role: the name the analysis records it under, whatever words the design used
    for it. With ``derived`` (FI's record of the last run of its analysis,
    ``data/results/derived.json``), only those that record lists as not worked out (``not_computed``: no trial gave a
    value for it, a function that failed): FI's own fact that the run holds no value for the quantity, never a guess from
    the names of the results."""
    reqs = requirements(design if isinstance(design, dict) else None, protocol if isinstance(protocol, dict) else None)
    names = [str(r["name"]) for r in reqs if r.get("kind") in QUANTITY_KINDS and str(r.get("name") or "").strip()]
    from .numeric_warnings import COUNTING_ROLES

    worked_out = protocol.get("derived") if isinstance(protocol, dict) and isinstance(protocol.get("derived"), list) else []
    have = {_norm(n) for n in names}
    for d in worked_out:
        ident = str(d.get("id") or "").strip() if isinstance(d, dict) else ""
        if ident and (d.get("role") or "result") in COUNTING_ROLES and _norm(ident) not in have:
            names.append(ident)
            have.add(_norm(ident))
    if derived is None:
        return names
    if isinstance(derived, dict) and derived.get("from_earlier_run"):
        return []  # an earlier run's record says nothing about the code that ran now
    from . import analysis_frame as _analysis_frame

    none = {_norm(i["id"]) for i in _analysis_frame.not_computed(derived)}
    return [n for n in names if _norm(n) in none]


DECLARED_RESULTS = Path(".fi") / "declared_results.json"


def write_declared_results(quest_root: Path, design: Any, protocol: Any) -> list[str]:
    """Keep the names of the results the plan declares (:func:`declared_names`) with the hash of the frozen protocol they
    were read with, so the paper's side reads FI's own fact and not the design it no longer holds. Returns the names."""
    names = declared_names(design, protocol)
    from . import frozen_protocol as _frozen

    frozen = _frozen.protocol_of(Path(quest_root))
    record = {"names": names, "protocol_sha": _frozen.sha256(frozen) if frozen else None}
    path = Path(quest_root) / DECLARED_RESULTS
    try:
        if _read_declared(path) != record:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=1) + chr(10), encoding="utf-8")
    except OSError as exc:
        _LOG.warning("[code_review] could not write %s (%r)", DECLARED_RESULTS, exc)
    return names


def _read_declared(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def not_obtained(record: dict[str, Any], issue: dict[str, Any], result: Any, declared: list[str] | None) -> list[str]:
    """The declared results an issue is about when FI's record of the run says no value was worked out for them
    (``declared``: :func:`declared_names` with that record) and the run's results hold no number for any of them under any
    name (the key absent altogether, which :func:`keys_of_issue` cannot find). Such a result was not obtained: no number of it can
    reach the paper, so a fault shown in how it is computed leaves nothing wrong that can stand, and it is a part not
    done, which the paper states. ``[]`` when the issue names nothing, when any name it is about is not one the plan
    declares (FI then cannot tell what it changes), or when the results hold a number for one (:func:`named_in_results`)."""
    wanted = {_norm(n) for n in declared or []} - {""}
    names = quantity_names(record, issue)
    if not names or not all(_norm(n) in wanted for n in names):
        return []
    if any(named_in_results(n, result) for n in names):
        return []
    return list({_norm(n): n for n in reversed(names)}.values())[::-1]  # one entry per name, as the plan writes it


def holds_no_number(result: Any, keys: set[str]) -> bool:
    """Whether every value under ``keys`` (at any depth of the results) holds no number: an empty list, null, a text."""
    found = False

    def walk(node: Any) -> None:
        nonlocal found
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k) in keys and _holds_numbers(v):
                    found = True
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(result)
    return not found


def _all_keys(result: Any) -> list[str]:
    """Every key of the results, at any depth."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                out.append(str(k))
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(result)
    return out


def absent_from_results(names: list[str], result: Any) -> list[str]:
    """Of the plan's quantities ``names``, those the run's results hold no number for under any key that contains the name
    (case, punctuation and underscores ignored). Containment, not equality: an analysis that writes ``variant_metric_c``
    for ``metric_c`` has the quantity, and a stop must never rest on a name written another way."""
    keys = [_norm(k) for k in _keys_with_numbers(result)]
    out = []
    for name in names:
        want = _norm(name)
        if want and not any(want in k or (len(k) >= 6 and k in want) for k in keys):
            out.append(name)
    return out


_FAILURE_KEYS = frozenset({"error", "errors", "failure", "failures", "failed", "exception"})
_FAILURE_WORDS = re.compile(r"invalid|fail|error|incomplete|abort|not[_ ]?run|no[_ ]?data", re.IGNORECASE)


def reports_failure(result: Any) -> str:
    """What the run's own result says about itself when it reports it did not produce its results (a key such as ``errors``
    holding something, or a ``status`` that says invalid, failed or incomplete), else ``""``. The script's word about its
    own failure; the engine does not guess one."""
    found = ""

    def walk(node: Any) -> None:
        nonlocal found
        if found:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                n = _norm(k)
                if n in _FAILURE_KEYS and v not in (None, False, "", [], {}, 0) and not _holds_numbers(v):  # text, not error statistics
                    found = f"{k}: {str(v)[:120]}"
                    return
                if n == "status" and isinstance(v, str) and _FAILURE_WORDS.search(v):
                    found = f"{k}: {v[:120]}"
                    return
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(result)
    return found


#: The kinds of requirement that name one quantity of the plan (a dependent variable, a metric).
QUANTITY_KINDS = ("dependent variable", "metric")


def differing_quantities(quest_root: Path, code_dir: Path) -> list[dict[str, Any]]:
    """The quantities the plan names that a second model found the final version of the code computes differently (or not
    at all) and that the repairs did not change: ``{"name", "kind", "status", "text", "note"}``, one per name. Only a finding
    of the version that ran (:func:`not_computed`), only one the run's results did not contradict, and only a requirement
    that names a quantity. A problem of logic is not one (its ``name`` lists several things)."""
    seen: dict[str, dict[str, Any]] = {}
    for v in not_computed(quest_root, code_dir):
        name = str(v.get("name") or "").strip()
        if (v.get("kind") not in QUANTITY_KINDS or v.get("status") not in (DIFFERENT, MISSING) or not name
                or v.get("contradicted") or name in seen):
            continue
        seen[name] = {"name": name, "kind": v.get("kind"), "status": v.get("status"), "text": str(v.get("text") or ""),
                      "note": str(v.get("note") or ""), "fid": v.get("fid"), "file_rel": v.get("file_rel"),
                      "function": v.get("function")}
    return list(seen.values())


def resolve_headline(quest_root: Path, code_dir: Path, result: Any) -> list[str]:
    """After a run: of the headline requirements a reader still called missing, those the run's results do not hold
    either (the paper says that they are not computed, or, for one the plan wrote in words, that it was not found:
    :func:`only_read`; a reading never ends the quest). The ones the results do hold are recorded as a disagreement between the
    reader and the results (the reader was wrong, and the paper is not told they were not computed). Only a requirement
    the reader called missing: one it called computed differently from the plan is computed, by its own reading, so it
    never stops the quest as "not computed" (the paper says it is not as the plan defines it, and FI leaves its values out
    of the results unless its own record contradicts the reader: :meth:`core.result_checks.ResultChecks._code_reader_findings`)."""
    record = load(quest_root)
    if not record.get("final") or record.get("version") != version(code_dir):
        return []
    absent: list[str] = []
    changed = False
    for v in record.get("problems") or []:
        if (not isinstance(v, dict) or not v.get("headline") or v.get("contradicted") or v.get("kind") == "logic"
                or v.get("status") != MISSING):
            continue
        name = str(v.get("name") or "")
        if in_results(name, result) or (names_a_key(name) and _the_longer_form_of(_tokens(name), _keys_with_numbers(result)) is not None):
            v["contradicted"] = True
            changed = True
        else:
            absent.append(v["text"])
    if changed:
        record["disagreement"] = [v["text"] for v in record["problems"] if v.get("contradicted")]
        save(quest_root, record)
    return absent


def _numbers(value: Any) -> list[float]:
    """Every number in a value (a number, or a list or mapping of them), booleans left out."""
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, (list, tuple)):
        return [n for x in value for n in _numbers(x)]
    if isinstance(value, dict):
        return [n for x in value.values() for n in _numbers(x)]
    return []


def constant_in(name: str, result: Any) -> bool | None:
    """Whether the run's results hold ``name`` (ignoring case and punctuation) at the same value everywhere it appears:
    ``True`` when it does (at least two values, all equal), ``False`` when they differ, ``None`` when the results cannot
    tell (the name is absent, or it appears once). This is the one claim of a reader about the logic that the results can
    confirm or rule out."""
    want = _norm(name)
    if not want:
        return None
    values: list[float] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if _norm(k) == want:
                    values.extend(_numbers(v))
                else:
                    walk(v)
        elif isinstance(node, (list, tuple)):
            for x in node:
                walk(x)

    walk(result)
    if len(values) < 2:
        return None
    return all(abs(x - values[0]) <= 1e-12 * max(1.0, abs(values[0])) for x in values)


def resolve_logic(quest_root: Path, code_dir: Path, result: Any) -> list[str]:
    """After a run: of the problems of logic a reader still names after the repairs, those that say a quantity is a
    constant are decided by the run's results. A quantity the results hold at differing values contradicts the reader (a
    disagreement, recorded, and the paper is not told); one they hold at one value everywhere confirms it. Returns the
    texts of the confirmed ones that are about a headline quantity and were called high severity: only then does the
    quest stop. A finding the results cannot decide (a normalisation, a statistic, a skipped step) never stops the
    quest on the reader's word: the paper says that a second model flagged it and it was not resolved."""
    record = load(quest_root)
    if not record.get("final") or record.get("version") != version(code_dir):
        return []
    confirmed: list[str] = []
    changed = False
    for v in record.get("problems") or []:
        if not isinstance(v, dict) or v.get("kind") != "logic" or not v.get("constant") or v.get("contradicted"):
            continue
        verdict = constant_in(str(v.get("name") or ""), result)
        if verdict is False:
            v["contradicted"] = True
            changed = True
        elif verdict is True:
            if not v.get("confirmed"):
                v["confirmed"] = True
                changed = True
            if v.get("headline") and v.get("severity") == "high":
                confirmed.append(v["text"])
    if changed:
        record["disagreement"] = [v["text"] for v in record["problems"] if v.get("contradicted")]
        save(quest_root, record)
    return confirmed


#: How many findings of one kind the writer's note and the paper's block name; the rest are counted and left to the record.
NOTE_CAP = 8
BLOCK_CAP = 20


def _listed(items: list[str], cap: int) -> str:
    """``a; b; c`` for the first ``cap`` items, then how many more there are and where they are listed (never a silent cut)."""
    out = "; ".join(items[:cap])
    more = len(items) - cap
    return out + (f"; and {more} more (all are listed in {RECORD.as_posix()})" if more > 0 else "")


def _second_record() -> str:
    from . import second_impl as _second

    return _second.RECORD.as_posix()


def second_version_sentences(quest_root: Path) -> list[str]:
    """The finding of kind ``second_version``: a key function of the model whose second, independently written version
    (:mod:`core.second_impl`) could not be settled against the first, or could not be compared. Plain sentences from
    ``.fi/second_impl.json``; empty when the check was not made or every function agreed."""
    try:
        from . import second_impl as _second

        return [_plain_text(s) for s in _second.limitations(_second.load(quest_root))]
    except Exception:  # noqa: BLE001 -- a record that cannot be read adds nothing
        return []


def open_findings(quest_root: Path, code_dir: Path) -> dict[str, Any]:
    """What a second model's reading of the code left unresolved on the version that ran, by kind: ``unread`` (why the
    code was not read by another model, else ``""``), ``reread`` (the final version was changed after the reading and
    not read again), ``not_reviewed`` (requirements the reader did not check) and ``not_reviewed_headline``, ``missing`` /
    ``different`` (requirements not computed / computed differently from the plan), ``conflicts`` (the plan's parts
    disagree), ``unshown`` (flagged, and no test could show the fault), ``flagged`` (flagged logic problems, still open),
    ``stopped`` (repairs ended because a round did not reduce what is open), ``not_rechecked`` (the code was changed after
    the reading, and a finding no test could show, because every test written for it errored, was not checked again; the
    same exclusions apply as to the others). A finding the run's own results contradict is not in it. Everything is empty for a quest with no record."""
    record = load(quest_root)
    out: dict[str, Any] = {"unread": "", "reread": False, "not_reviewed": [], "not_reviewed_headline": False,
                           "missing": [], "different": [], "conflicts": [], "unshown": [], "flagged": [], "stopped": False,
                           "never_run": [], "not_rechecked": [],
                           "second_version": second_version_sentences(quest_root),
                           "reviewed": bool(record.get("read_version"))}
    if not record:
        return out
    now = version(code_dir)
    if not record.get("read_version"):
        # The code that runs was never read by another model (the reading failed, the same model was the reader, or the
        # readings allowed are spent).
        out["unread"] = str(record.get("error") or record.get("skipped") or "no reading was made")
    elif record["read_version"] != now:
        out["reread"] = True
    elif record.get("version") == now and record.get("not_reviewed"):
        out["not_reviewed"] = [str(x) for x in record["not_reviewed"]]
        out["not_reviewed_headline"] = bool(record.get("not_reviewed_headline"))
    issues = record.get("issues") if isinstance(record.get("issues"), dict) else {}
    # A quantity the results hold under another name (reported_under_another_name, recorded at the evidence gate) is
    # computed: it is not "not computed". A finding the run's own results contradict is not open.
    def kept(v: dict[str, Any]) -> bool:
        return not v.get("contradicted") and not (issues.get(v.get("fid")) or {}).get("reported_as")

    # A finding about a function the run never calls cannot change a reported number: it stays in FI's record
    # (QUALITY.md), not in the paper (core/code_reach.py). A quantity said to be missing is about the whole code.
    never_run = _code_reach.never_run_in(quest_root)

    def never_called(v: dict[str, Any]) -> bool:
        return v.get("status") != MISSING and never_run(v.get("file_rel"), v.get("function"))

    still = [v for v in not_computed(quest_root, code_dir) if kept(v)]
    if record.get("final") and record.get("version") != now:
        # The code was changed after the reading: a finding no test could show (every test written for it errored) was not
        # looked at again for this version. Same exclusions as above.
        out["not_rechecked"] = [
            v for v in record.get("problems") or [] if isinstance(v, dict) and kept(v) and not never_called(v)
            and (issues.get(v.get("fid")) or {}).get("errored_only") is True
            and (issues.get(v.get("fid")) or {}).get("demonstrated") is not True]
    out["never_run"] = [v for v in still if never_called(v)]
    still = [v for v in still if v not in out["never_run"]]
    logic = [v for v in still if v.get("kind") == "logic"]
    left = [v for v in still if v.get("kind") != "logic"]
    out["missing"] = [v for v in left if v.get("status") == MISSING]
    out["different"] = [v for v in left if v.get("status") != MISSING]
    out["conflicts"] = [v for v in logic if v.get("plan_conflict")]
    rest = [v for v in logic if not v.get("plan_conflict")]
    out["unshown"] = [v for v in rest if (issues.get(v.get("fid")) or {}).get("outcome") == "not demonstrated"]
    out["flagged"] = [v for v in rest if v not in out["unshown"]]
    out["stopped"] = record.get("converged") is False and bool(out["flagged"] or out["unshown"] or left)
    return out


def _words(text: Any) -> list[str]:
    """The lower-case alphanumeric words of ``text``; case, punctuation and underscores do not matter."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _names_check(finding: str, name: str) -> bool:
    """Whether ``finding`` names the check ``name``: the check's words appear in it one after the other (``Grid_Convergence_Check``
    is named by "the grid convergence check", not by "grid" and "check" far apart). A check with a one-word name is
    named only when that word, as a whole word (case does not matter), is in the finding."""
    want = _words(name)
    if not want:
        return False
    if len(want) == 1 and want[0] not in (w.lower() for w in re.findall(r"\w+", str(finding))):
        return False
    have = _words(finding)
    return any(have[i:i + len(want)] == want for i in range(len(have) - len(want) + 1))


def still_open(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The findings of the latest reading still open after the repairs that followed it: the record's ``problems``, or,
    when a later reading failed, the ``read_problems`` it carried, less what a test showed fixed or a later reading no
    longer names. A flag sticks: these stay open for a later version of the code no one has read (a repair after the run,
    a round of the improve loop) until a reading of that version no longer flags them."""
    from . import code_findings as _issues

    found = record["problems"] if "problems" in record else record.get("read_problems")
    issues = record.get("issues") if isinstance(record.get("issues"), dict) else {}
    return [v for v in (found if isinstance(found, list) else []) if isinstance(v, dict)
            and (issues.get(v.get("fid")) or {}).get("outcome") not in (_issues.FIXED, _issues.GONE)
            and not (issues.get(v.get("fid")) or {}).get("refuted_by")]  # judged not to be a fault (core/finding_repair.py ``_refuted``)


def flagged_checks(quest_root: Path, code_dir: Path, names: list[str]) -> dict[str, str]:
    """The checks of correctness (``names``) that an OPEN finding of the second model's reading of the code concerns, as
    ``{name: the finding in its own words}`` (no line number). A check is evidence only if the code that computes its measure
    is not itself flagged: a check whose measure the code fakes (a closed form put where the simulation should run) passes
    whatever the simulation does.

    A flag sticks: the findings of the latest reading stay open for every later version of the code (a repair, a round of
    the improve loop) until a newer reading, one of that later version, no longer flags the check; a version nobody has
    read yet is not trusted more than the one that was. A finding the run's results contradict is not open, and a
    contradiction in the plan is not a fault of the code. A finding concerns a check only when it names it
    (:func:`_names_check`); a likeness of words is not a match. A check whose OWN item (:func:`check_item`) a finding answers
    "implemented differently" and says it changes a result is named too, by the item and not by words, so a name cut short
    in the item still finds its check. Left alone is a check whose own item the reader calls different while it says that
    the number still comes out of the study's code (``no_test`` false: another case, another normalisation than the plan's):
    it tests the code, and that it is computed differently is told as for every such requirement (:func:`write_note`).
    Without that answer (a reading by an older FI) the check is flagged. Reads the record only."""
    if not names:
        return {}
    record = load(quest_root)
    if not record:
        return {}
    if ("problems" in record and record.get("version") == version(code_dir) and not record.get("final")
            and not record.get("not_tested")):
        return {}  # a reading in progress: the gate has not finished with this version
    out: dict[str, str] = {}
    by_item = _checks_by_item(quest_root)
    for v in still_open(record):
        if v.get("contradicted") or v.get("plan_conflict"):
            continue
        text = _plain_text(v.get("text"))
        mine = by_item.get(_text(v.get("text"))) if v.get("kind") == "check" else None
        if v.get("kind") == "check" and v.get("status") == DIFFERENT and v.get("no_test") is False:
            continue
        if mine in names and v.get("status") == DIFFERENT and v.get("changes_result") is True:
            out.setdefault(mine, _plain_text(v.get("note")) or text)  # found by FI's own item, whatever the name's length
        for name in names:
            if name not in out and _names_check(f"{v.get('text') or ''}", str(name)):
                out[name] = text
    return out


def _checks_by_item(quest_root: Path) -> dict[str, str]:
    """``{the reader's item (:func:`check_item`): the name of the plan's known-answer check}``. Two checks with one item are
    one question to the reader, and neither is named: its answer cannot tell which of them it was about."""
    from . import frozen_protocol as _frozen

    found: dict[str, list[str]] = {}
    for o in _oracle.declared(_frozen.protocol_of(Path(quest_root))):
        if check_item(o):
            found.setdefault(check_item(o), []).append(str(o.get("name")))
    return {item: names[0] for item, names in found.items() if len(names) == 1}


def _where(v: dict[str, Any], *, line: bool) -> str:
    if not v.get("file"):
        return ""
    return f" (in {v['file']}" + (f", line {v['line']}" if line and v.get("line") else "") + ")"


def only_read(v: dict[str, Any]) -> bool:
    """Whether a quantity called missing rests on the reader's word alone: a dependent variable the plan wrote in words, not
    as a result's name, so no look in the results can say that it is not there (they may hold it under other words). A
    declared result, or a name of one, is looked up (:func:`resolve_headline`)."""
    return v.get("status") == MISSING and v.get("kind") == "dependent variable" and not names_a_key(v.get("name"))


def write_note(quest_root: Path, code_dir: Path) -> str:
    """For the write prompt: what the code does not compute and what is still flagged, to be said plainly in the
    discussion. ``""`` when nothing. A requirement not met, a plan that contradicts itself and what is still flagged are
    named; a long list is cut for the prompt's size and says how many more there are. What the writer is not told, because a
    reader of the paper cannot use it: that no second model read the code, that it was changed after it was read, which
    requirements it did not check, that the repairs stopped, and the second version of a function that could not be
    settled. Those are in the quality report (:func:`findings_block`), and the claim check and the review still read them."""
    f = open_findings(quest_root, code_dir)
    notes: list[str] = []
    missing, different = [v for v in f["missing"] if not only_read(v)], f["different"]
    unseen = [v for v in f["missing"] if only_read(v)]
    if missing or different:
        names = _listed([f"{v['text']} ({'not computed' if v['status'] == MISSING else 'computed differently from the plan'})"
                         for v in [*missing, *different]], NOTE_CAP)
        notes.append("A second model compared the code with what the plan requires, and the code was sent back to be "
                     f"repaired; these requirements are still not met: {names}. Say so plainly (in the discussion): a "
                     "quantity listed as not computed was not computed, and do not write a value, a figure or a claim for it.")
    if unseen:
        listed = _listed([str(v.get("name") or v["text"]) + (f" ({v['note']})" if v.get("note") else "") for v in unseen], NOTE_CAP)
        notes.append("The plan names these quantities in words, and a second model did not find them, or a part of them, in the "
                     f"code: {listed}. It can be wrong, and FI cannot look them up by name. Where one of the study's results is "
                     "such a quantity, report that result and do not say that it was not computed; for what no result holds, say "
                     "in the discussion that the study reports no value for it, and write none.")
    if f["conflicts"]:
        listed = _listed([f"{v['text']}" + (f" ({v['note']})" if v.get("note") else "") for v in f["conflicts"]], NOTE_CAP)
        notes.append("A second model found that the PLAN contradicts itself: two of its parts define one thing differently "
                     f"({listed}). This is not a fault of the code. The plan's model was asked to make the plan consistent "
                     "and the code follows the plan as it stands now: say plainly in the discussion that the plan's own "
                     "definitions disagreed, and which one the study used.")
    if f["unshown"]:
        listed = _listed([f"{v['text']}" for v in f["unshown"]], NOTE_CAP)
        notes.append("A second model flagged these, and FI could not show any of them by a test that fails on the code, so "
                     f"the code was left as it is: {listed}. Say plainly in the discussion that they are unconfirmed.")
    if f["flagged"]:
        listed = _listed([f"{v['text']}{_where(v, line=True)} [{v.get('severity', 'medium')}]" for v in f["flagged"]], NOTE_CAP)
        notes.append("A second model read how the code computes what the plan says, and the code was sent back to be "
                     f"repaired; it still flags: {listed}. The run's results cannot settle this, and the reader can be wrong: "
                     "say plainly in the discussion that a second model flagged these and they were not resolved, and do "
                     "not present the quantities they concern as established.")
    return " ".join(notes)


# ---- the paper's block ---------------------------------------------------------------------------------------------


def _plain_text(text: Any) -> str:
    """One finding's words for the paper: one line, and nothing that could open or close an HTML comment (the engine's
    own block is found by its markers)."""
    out = re.sub(r"\s+", " ", str(text or "")).strip()
    out = out.replace("<!--", "").replace("-->", "")
    out = out[len("the result reports "):] if out.startswith("the result reports ") else out
    return out.rstrip(" .;")


def findings_block(quest_root: Path, code_dir: Path) -> str:
    """The paragraph of what the second model's reading of the code left unresolved on the version that ran, in plain words,
    from the same record the writer's note (:func:`write_note`) is built from. ``""`` when nothing is open (no record, or
    every requirement met and no problem flagged). It is no longer put into the paper (graded papers carried states a reader
    cannot use): the quality report prints it (``core/quality_report.py``), and the review and the claim check read it.
    ``disclosure.without_block`` takes such a block out of an old paper.

    Its findings are the reader's own sentences, which carry numbers (a tolerance, a size). The number checks
    (``core/numeric_oracle.py``, ``core/number_provenance.py``, ``core/stat_claims.py``) hold every number in the paper to the
    run's results, so those numbers must not count as claims of the paper's. They are left out the way every other
    engine-written block is, but by a checksum of this text in the block's opening marker (``disclosure.strip_for_checks``)
    and not by a grammar: the block is left out only while it is exactly what this function returned, so it cannot carry a
    claim of anyone's. No line number is printed (a place in the code is the record's, not the paper's)."""
    f = open_findings(quest_root, code_dir)

    def names(items: list[dict[str, Any]], *, severity: bool = False) -> list[str]:
        return [_plain_text(v.get("text")) + _where(v, line=False) + (f" [{v.get('severity') or 'medium'}]" if severity else "")
                for v in items]

    points: list[str] = []
    if unseen := [v for v in f["missing"] if only_read(v)]:
        points.append("**Not found, or only in part, by the second model.** The plan names these quantities in words, so the "
                      "results cannot be searched for them; they may stand there under another name: "
                      f"{_listed([_plain_text(v.get('name') or v.get('text')) + (f' ({note})' if (note := _plain_text(v.get('note'))) else '') for v in unseen], BLOCK_CAP)}.")
    if missing := [v for v in f["missing"] if not only_read(v)]:
        points.append("**Not computed.** The plan asks for these quantities and the second model found that the code does "
                      "not compute them, so no value for them is established by this study: "
                      f"{_listed(names(missing), BLOCK_CAP)}.")
    if f["different"]:
        points.append("**Not as the plan defines them.** These are in the code, but done differently from the plan, so what "
                      f"they show may not be what the plan meant: {_listed(names(f['different']), BLOCK_CAP)}.")
    if f["flagged"]:
        points.append("**Problems still flagged in how the results are computed** (how serious, as the second model rated "
                      "it). The repairs did not settle them, the run's results cannot show whether they are real, and the "
                      "quantities they concern should not be taken as established: "
                      f"{_listed(names(f['flagged'], severity=True), BLOCK_CAP)}.")
    if f["unshown"]:
        points.append("**Flagged, not confirmed.** No test that fails on the code could be written for these, so the code "
                      f"was left as it is and the points remain open: {_listed(names(f['unshown']), BLOCK_CAP)}.")
    if f["conflicts"]:
        points.append("**The plan disagrees with itself.** Two of its parts define one thing differently; the study followed "
                      f"the plan as it stood at the end: {_listed(names(f['conflicts']), BLOCK_CAP)}.")
    if f["unread"]:
        points.append("**The code was not compared with the plan by another model** "
                      f"({_plain_text(f['unread'])}).")
    elif f["reread"]:
        points.append("**The final code was not read again.** A second model read the code against the plan, but the code "
                      "was changed afterwards and the version that produced these results was not read by another model.")
    elif f["not_reviewed"]:
        points.append("**Not checked against the code.** The second model did not check these requirements"
                      + (" (the study's main quantity among them)" if f["not_reviewed_headline"] else "")
                      + f": {_listed([_plain_text(x) for x in f['not_reviewed']], BLOCK_CAP)}.")
    if f["stopped"]:
        points.append("**Repairs stopped.** They ended because a round did not reduce the open findings that change a "
                      "result, so what is listed above is open as it stands.")
    # No second model read the code at all (nothing else is open, or the only other point is that it was not read):
    only_second = bool(f["second_version"]) and (not points or (bool(f["unread"]) and len(points) == 1))
    if f["second_version"]:
        points.append("**A second, independent version of a key function was not settled.** FI had these functions written "
                      "a second time from the plan's description alone and compared the two on many inputs: "
                      f"{_listed(f['second_version'], BLOCK_CAP)}.")
    if not points:
        return ""
    if only_second:
        # No second model read the code: the only point is FI's own comparison of two versions of a function.
        return ("**Open points in the code that produced these results.** FI compared two independently written versions of "
                "key functions of the model. The points below were still open on the version that ran, and none of them was "
                f"settled by the run; the full record is in `{_second_record()}`.\n\n"
                + "\n\n".join(f"- {p}" for p in points))
    return ("**Open points in the code that produced these results.** A second model read the code against the plan. "
            "These points were still open on the version that ran. The second model can be wrong, and none of them was "
            f"settled by the run; the full record is in `{RECORD.as_posix()}`.\n\n"
            + "\n\n".join(f"- {p}" for p in points))


def review_block(quest_root: Path, code_dir: Path) -> str:
    """For the paper's reviewer: the same open points as :func:`findings_block`, with how to weigh them (``""`` when none
    are open). The paper does not carry them (the quality report does); this tells the reviewer what they mean for its
    judgement."""
    text = findings_block(quest_root, code_dir)
    if not text:
        return ""
    return ("\n\n## Open points in the code (a second model's reading, not resolved)\n"
            f"{text}\n\n"
            "A claim, a figure or a number in the paper that rests on a quantity named here, other than one listed "
            "as not found, must not be presented as established: treat it as a problem to report (a weakness, and a required fix when the paper states it as fact). "
            "A quantity listed as not computed must not have a value anywhere in the paper. A quantity listed as not found "
            "may be one of the study's results under another name: a value the record holds for it is no problem to report. The list above is FI's own record, "
            "kept in the quality report and not in the paper; do not ask for it to be pasted into the paper. The paper must "
            "name a quantity that is not computed, in the discussion.")


def plain_lines(record: dict[str, Any]) -> str:
    """One sentence for run.log about a record."""
    if record.get("skipped"):
        return f"the code was not read by another model ({record['skipped']})"
    if record.get("error"):
        return f"the code could not be compared with the plan ({record['error']})"
    items = [v for v in record.get("problems") or [] if isinstance(v, dict)]
    n = sum(1 for v in items if v.get("kind") != "logic")
    m = len(items) - n
    out = f"the code was read by {record.get('reviewer') or 'another model'}: " + (
        (f"{n} requirement(s) of the plan are missing or implemented differently" if n else "")
        + (" and " if n and m else "")
        + (f"{m} problem(s) in how it computes what the plan says" if m else "")
        if items else "every requirement is met and no problem was found")
    if record.get("plan_not_shown"):
        out += f" (parts of the plan not shown to it: {', '.join(record['plan_not_shown'])})"
    return out


