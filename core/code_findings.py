"""One issue is one thing: the findings of the code reader, kept by a stable id across readings.

The reader's wording changes from one reading to the next, and a requirement that is "different" and a fault of logic
about the same quantity are one fault told twice. Counting findings per reading therefore says little: the same issue
comes back reworded, and a list that is cut short at a fixed length rotates instead of shrinking. Here every finding gets
an id that does NOT depend on the reader's words:

    hash(file, the function that encloses the place it names, the kind of finding, the planned quantity or requirement
    it concerns)

Findings with one id are one issue. Requirement findings (a quantity, a metric) and findings of logic about the same
quantity in the same function merge. The record ``.fi/code_review.json`` keeps, per id, the full history: when it was
first seen, each reading's status, whether a test showed it, the repairs tried (which model, how it ended) and the
outcome (:func:`update_issues`). :func:`ranked` puts the findings that can change a reported number first.

Pure functions over the record and the code on disk; no model is called here and the engine is not imported.
"""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path
from typing import Any

#: How an issue ended (the ``outcome`` of an issue). ``open`` and ``reopened`` are still to be worked on.
OPEN, REOPENED = "open", "reopened"
FIXED = "fixed"
NOT_DEMONSTRATED = "not demonstrated"
#: How a test showed an issue: by its own assertion about values (the only way that counts; ``failure_kind``).
ASSERTION = "assertion"
PLAN_PROBLEM = "plan problem"
GAVE_UP = "not repaired"
GONE = "no longer flagged"
#: A finding whose place lies in lines FI wrote (its frame, a file FI writes whole): it is about FI, not the study's code.
ABOUT_FI = "about FI's own lines"
#: The "function" of a finding whose place is in FI's own lines (it enters the finding's id).
FI_PLACE = "<FI's lines>"
#: Outcomes from which nothing more is tried.
FINAL = (FIXED, NOT_DEMONSTRATED, PLAN_PROBLEM, GAVE_UP, GONE)

#: The requirement kinds that name one quantity of the plan; for them the id rests on the quantity's name.
QUANTITY_KINDS = ("dependent variable", "metric")
_SEVERITY = {"high": 0, "medium": 1, "low": 2}
_WORDINGS = 6
#: Where several quantities are written in one finding (``a, b`` / ``a and b`` / ``a/b``).
_SPLIT = re.compile(r"\s*(?:,|;|/|&|\+|\band\b)\s*", re.IGNORECASE)


def norm(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


# --- the function a finding is in ---------------------------------------------------------------------------------------


class Code:
    """The files of ``code/`` read once, to ask what is at a place (a file and a line)."""

    def __init__(self, code_dir: Path) -> None:
        from . import code_layout as _layout

        self.dir = Path(code_dir)
        self.sources: dict[str, str] = {}
        for name in ("simulate.py", "experiment.py"):
            path = self.dir / name
            if path.is_file():
                self.sources[name] = path.read_text(encoding="utf-8", errors="replace")
        self.sources.update(_layout.package_sources(self.dir))
        self._trees: dict[str, ast.Module | None] = {}
        self._by_name: dict[str, str] = {}
        for rel in self.sources:
            self._by_name.setdefault(Path(rel).name.lower(), rel)

    def resolve(self, name: str) -> str:
        """The path under ``code/`` of the file called ``name`` (``""`` when the code has none by that name)."""
        name = str(name or "").replace("\\", "/")
        if name in self.sources:
            return name
        return self._by_name.get(Path(name).name.lower(), "") if name else ""

    def tree(self, rel: str) -> ast.Module | None:
        if rel not in self._trees:
            try:
                self._trees[rel] = ast.parse(self.sources[rel])
            except (KeyError, SyntaxError, ValueError):
                self._trees[rel] = None
        return self._trees[rel]

    def function_at(self, rel: str, line: int | None) -> str:
        """The innermost function (``Class.method`` for a method) that holds ``line``; ``<module>`` outside any."""
        tree = self.tree(rel) if rel else None
        if tree is None or not line:
            return ""
        best: tuple[int, str] | None = None

        def walk(node: ast.AST, prefix: str) -> None:
            nonlocal best
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    first = min([child.lineno, *[d.lineno for d in child.decorator_list]])
                    name = f"{prefix}{child.name}"
                    if first <= line <= (child.end_lineno or child.lineno):
                        size = (child.end_lineno or child.lineno) - first
                        if best is None or size <= best[0]:
                            best = (size, name)
                    walk(child, name + ".")
                elif isinstance(child, ast.ClassDef):
                    walk(child, f"{prefix}{child.name}.")
                else:
                    walk(child, prefix)

        walk(tree, "")
        return best[1] if best else "<module>"

    def anchor_at(self, rel: str, line: int | None) -> str:
        """What the statement at ``line`` assigns (or ``return``): a name read from the code, never from the reader's
        words. Used only when a finding names no quantity."""
        tree = self.tree(rel) if rel else None
        if tree is None or not line:
            return ""
        found = ""
        for node in ast.walk(tree):
            if not isinstance(node, ast.stmt) or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if node.lineno <= line <= (node.end_lineno or node.lineno):
                if isinstance(node, ast.Assign) and node.targets and isinstance(node.targets[0], ast.Name):
                    found = node.targets[0].id
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    found = node.target.id
                elif isinstance(node, ast.Return):
                    found = "return"
        return found


# --- the id --------------------------------------------------------------------------------------------------------------


def kind_class(v: dict[str, Any]) -> str:
    """The kind of a finding as far as the id is concerned: a requirement about a quantity and a fault of logic about a
    quantity are the same kind (they are one issue told twice); a figure, a swept setting, a check and an equation each
    have their own."""
    kind = str(v.get("kind") or "")
    if kind == "logic":
        return "quantity" if str(v.get("name") or "").strip() else "logic"
    if kind in QUANTITY_KINDS:
        return "quantity"
    return kind or "requirement"


def quantities(v: dict[str, Any]) -> list[str]:
    """The planned quantities or requirements a finding concerns, normalised, in the order written."""
    kind = str(v.get("kind") or "")
    if kind == "logic" or kind in QUANTITY_KINDS:
        parts = [norm(p) for p in _SPLIT.split(str(v.get("name") or "")) if norm(p)]
        return parts
    text = norm(v.get("text"))
    return [text] if text else []


def _id(file: str, function: str, kind: str, quantity: str) -> str:
    raw = "|".join([file.lower(), function, kind, quantity])
    return "F-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]


def index_problems(problems: list[dict[str, Any]], code_dir: Path) -> None:
    """Give each problem of a reading its stable id (``fid``), in place. A finding of logic that names several
    quantities takes the id one of them already has from a requirement in the same function (the two are one issue),
    else the id of the first."""
    code = Code(code_dir)
    taken: set[str] = set()
    placed: list[tuple[dict[str, Any], str, str, str, list[str]]] = []
    for v in problems:
        rel = code.resolve(str(v.get("file") or ""))
        line = v.get("line") if isinstance(v.get("line"), int) else None
        # A place in FI's own lines is never the same issue as one in the study's function of that file.
        v["place"] = place_of(v)
        own = place_in_fi_lines(code_dir, v["place"])
        function = FI_PLACE if own else code.function_at(rel, line)
        qs = quantities(v)
        if not qs and str(v.get("kind")) == "logic":
            qs = [code.anchor_at(rel, line)]
        placed.append((v, rel, function, kind_class(v), qs or [""]))
    for v, rel, function, kind, qs in placed:
        if str(v.get("kind")) != "logic":
            v["fid"] = _id(rel, function, kind, qs[0])
            taken.add(v["fid"])
    for v, rel, function, kind, qs in placed:
        if str(v.get("kind")) != "logic":
            continue
        ids = [_id(rel, function, kind, q) for q in qs]
        v["fid"] = next((i for i in ids if i in taken), ids[0])
        v["file_rel"], v["function"], v["quantities"] = rel, function, qs
    for v, rel, function, _kind, qs in placed:
        v.setdefault("file_rel", rel)
        v.setdefault("function", function)
        v.setdefault("quantities", qs)


# --- findings about FI's own lines -----------------------------------------------------------------------------------------


def _line_spans(source: str) -> list[tuple[int, int]]:
    """The ``(first line, last line)`` of every part of one file that FI wrote and the study's model may not change: the
    frame of ``derive.py``, the two parts of the frame of ``simulate.py`` and the block of the plan's numbers."""
    from . import analysis_frame as _analysis
    from . import function_steps as _steps
    from . import skeleton as _skeleton

    chars: list[tuple[int, int]] = []
    span = _analysis._frame_span(source)
    if span is not None:
        chars.append(span)
    for part in _skeleton._spans(source) or []:
        chars.append((part[0], part[2]))
    chars += [(m.start(), m.end()) for m in _steps._PLAN_BLOCK_RE.finditer(source)]
    return [(source.count("\n", 0, a) + 1, source.count("\n", 0, max(a, b - 1)) + 1) for a, b in chars]


def _fi_whole_file(code_dir: Path, rel: str, text: str) -> bool:
    """Whether the file ``rel`` is one FI writes whole (it holds FI's own text, so a module of the study's with the same
    name is not): the analysis, its runtime and helpers, the runner and the search."""
    from . import analysis_frame as _analysis
    from . import optimise_search as _search
    from . import skeleton as _skeleton

    name = Path(rel).name
    if rel == _analysis.EXPERIMENT_FILE:
        return _analysis.is_fis(text)
    if _analysis.analysis_file(code_dir, rel):
        return rel != _analysis.DERIVE_FILE  # derive.py holds the study's functions too: only its frame is FI's
    if rel == _skeleton.RUNTIME_FILE:
        return text.startswith("\"\"\"FI's frame of simulate.py")
    if rel == _skeleton.TABLE_FILE:
        return text.lstrip("\ufeff") == _skeleton.TABLE_SOURCE
    if rel == _skeleton.FIGURE_CALLS_FILE:
        return text.lstrip("\ufeff") == _skeleton.FRAME_FIGURE_SOURCE
    if rel == "run.py":
        return "Written by Frontier Insight" in text[:300]
    if rel == "fi_search.py":
        try:
            return text == Path(_search.__file__).read_text(encoding="utf-8")
        except OSError:
            return False
    if rel == "fi_extremes.py":
        from . import extremes as _extremes

        return _extremes.is_helper(text)
    return False


def fi_files(code_dir: Path) -> str:
    """The files of this study's code FI wrote whole, for the reader: who wrote ``experiment.py`` differs between studies
    (FI's frame, or the study's own analysis), so the list is read from the files, by the rule that sets findings aside: a
    file of the study's own is never in it, whatever its name."""
    base = Path(code_dir)
    names: list[str] = []
    for path in sorted(base.rglob("*.py")) if base.is_dir() else []:
        rel = path.relative_to(base).as_posix()
        if "__pycache__" in rel:
            continue
        try:
            if _fi_whole_file(base, rel, path.read_text(encoding="utf-8")):
                names.append(f"`{rel}`")
        except Exception:  # noqa: BLE001 - a file that cannot be judged is the study's (:func:`in_fi_lines`)
            continue
    return ", ".join(names) or "(none)"


def in_fi_lines(code_dir: Path, file: Any, line: Any) -> bool:
    """Whether the place a finding names (a file and a line) lies in lines FI wrote, by position. ``False`` whenever the
    place cannot be resolved (no such file, several files of that name, no line, a line outside the file): a finding is
    then handled as one about the study's code, as before."""
    name = str(file or "").replace("\\", "/").strip()
    if not name:
        return False
    base = Path(code_dir)
    candidates = [name] if (base / name).is_file() else sorted(
        p.relative_to(base).as_posix() for p in base.rglob(Path(name).name)
        if p.is_file() and "__pycache__" not in p.parts) if base.is_dir() else []
    if not candidates and Path(name).name == "trial_harness.py":
        return True  # FI's harness of the trials lives in .fi/, never in code/: a file of that name in code/ is judged by its content
    if len(candidates) != 1:
        return False
    rel = candidates[0]
    try:
        text = (base / rel).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    try:
        if _fi_whole_file(base, rel, text):
            return True
        if not isinstance(line, int) or isinstance(line, bool) or line < 1 or line > text.count("\n") + 1:
            return False
        return any(a <= line <= b for a, b in _line_spans(text))
    except Exception:  # noqa: BLE001 - a place that cannot be judged is the study's, as before
        return False


_PLACE = re.compile(r"([\w./\-]+\.py)(?:\s*[:,]?\s*(?:lines?\s*)?(\d+)(?:\s*[-–]\s*(\d+))?)?", re.I)
_MAX_RANGE = 500


def place_of(v: dict[str, Any]) -> str:
    """The place a finding names, as one string: what the reader wrote (``where``), else its file and line. The one source of
    the place, stored on the issue and used to decide both its id and whether it is about FI's own lines."""
    where = str(v.get("where") or "").strip()
    if where:
        return where
    file = str(v.get("file") or "").strip()
    line = v.get("line")
    return f"{file}:{line}" if file and isinstance(line, int) and not isinstance(line, bool) else file


def place_in_fi_lines(code_dir: Path, where: Any) -> bool:
    """Whether a place as the reader wrote it (``file:line``, a range ``file:20-30``, or several places) lies wholly in FI's
    lines: every place and every line of a range must be. Any other place is the study's (``False``)."""
    places = list(_PLACE.finditer(str(where or "")))
    if not places:
        return False
    for m in places:
        first = int(m.group(2)) if m.group(2) else None
        last = int(m.group(3)) if m.group(3) else first
        if first is None or last is None or last < first or last - first > _MAX_RANGE:
            if not in_fi_lines(code_dir, m.group(1), None):
                return False
            continue
        if not all(in_fi_lines(code_dir, m.group(1), n) for n in range(first, last + 1)):
            return False
    return True


def set_aside_own(record: dict[str, Any], code_dir: Path, version: str) -> list[str]:
    """Take the findings about FI's own lines out of the study's handling, by the place each names: an issue is marked
    (``fi_own``, outcome :data:`ABOUT_FI`) and no longer open (:func:`open_issues`), and its findings leave the record's
    ``problems`` and ``read_problems`` that the repairs, the gate and the paper's notes read. Recorded once in
    ``record["about_fi"]`` so FI can be fixed. Only ever sets the mark; running it again changes nothing. A position is
    judged only against the code it was read from: an issue is looked at only when its latest reading is of ``version``
    (the code as it is now) and flags it, and only while its outcome is still open (a final outcome is never changed).
    Returns the ids newly set aside."""
    new: list[str] = []
    for fid, issue in issues_of(record).items():
        if not isinstance(issue, dict) or issue.get("fi_own") or issue.get("outcome") not in (OPEN, REOPENED):
            continue
        last = (issue.get("readings") or [{}])[-1]
        if not version or last.get("status") != "open" or last.get("version") != version:
            continue
        place = str(issue.get("place") or "") or place_of(issue)
        if place and place_in_fi_lines(code_dir, place):
            issue.update(fi_own=True, outcome=ABOUT_FI,
                         reason="the place it names is in lines FI wrote, not in the study's code")
            new.append(str(fid))
    fi_ids = {str(i) for i, v in issues_of(record).items() if isinstance(v, dict) and v.get("fi_own")}
    for key in ("problems", "read_problems"):
        if isinstance(record.get(key), list):
            record[key][:] = [v for v in record[key] if not (isinstance(v, dict) and str(v.get("fid")) in fi_ids)]
    if new:
        seen = [x for x in record.get("about_fi") or [] if isinstance(x, dict)]
        for fid in new:
            issue = issues_of(record)[fid]
            seen.append({"id": fid, "where": str(issue.get("where") or issue.get("file") or ""),
                         "text": " ".join(str(issue.get("text") or "").split())[:300]})
        record["about_fi"] = seen
    return new


# --- the history of an issue ---------------------------------------------------------------------------------------------


def _flag(value: Any, default: bool) -> bool:
    return default if value is None else bool(value)


def changes_result(v: dict[str, Any]) -> bool:
    """Whether the reader says the finding can change a reported number or figure; for a finding that does not say, a
    high severity or a requirement about a quantity does."""
    if v.get("changes_result") is not None:
        return bool(v["changes_result"])
    if str(v.get("kind")) == "logic":
        return v.get("severity") == "high"
    return str(v.get("kind")) in QUANTITY_KINDS


def severity_of(v: dict[str, Any]) -> str:
    """How serious a problem is: a finding of logic says so itself; a requirement that is missing or different is high
    when it is about a headline quantity, else medium (as :func:`core.code_review.severity_of`)."""
    if v.get("kind") == "logic":
        return v.get("severity") if v.get("severity") in _SEVERITY else "medium"
    return "high" if v.get("headline") else "medium"


def issues_of(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    issues = record.get("issues")
    return issues if isinstance(issues, dict) else {}


def update_issues(record: dict[str, Any], problems: list[dict[str, Any]], n: int, version: str = "") -> None:
    """Fold one reading's problems (each with its ``fid``) into ``record["issues"]``: a new id is a new issue, a known id
    is the same issue seen again, whatever it was called; an issue the reading does not flag is marked so, unless its own
    test, run again on this version after the coding agent was given it, still fails (:func:`still_fails`). An issue that
    had been fixed and is flagged again is reopened (once more tried, within its own bound)."""
    issues = record.setdefault("issues", {})
    seen: set[str] = set()
    by_id: dict[str, list[dict[str, Any]]] = {}
    for v in problems:
        if v.get("fid"):
            by_id.setdefault(v["fid"], []).append(v)
    for fid, group in by_id.items():
        seen.add(fid)
        first = group[0]
        issue = issues.get(fid)
        if issue is None:
            issue = issues[fid] = {
                "id": fid, "first_seen": n, "readings": [], "demonstrated": None, "outcome": OPEN, "repairs": [],
                "tests": 0, "wordings": [], "fixed_by": "", "calls": {"test": 0, "repair": 0, "other": 0}, "rounds": 0}
        issue["last_seen"] = n
        kinds = sorted({str(g.get("kind")) for g in group})
        issue.update({
            "kind": kind_class(first), "kinds": kinds, "file": first.get("file_rel") or first.get("file") or "",
            "function": first.get("function") or "", "quantity": next((q for g in group for q in g.get("quantities") or [] if q), ""),
            "severity": min((severity_of(g) for g in group), key=lambda s: _SEVERITY.get(s, 1)),
            "changes_result": any(changes_result(g) for g in group),
            "headline": any(bool(g.get("headline")) for g in group),
            "plan_conflict": any(bool(g.get("plan_conflict")) for g in group),
            "where": next((g.get("where") for g in group if g.get("where")), ""),
            "place": next((g.get("place") for g in group if g.get("place")), ""),
            "text": first.get("text", ""), "why": next((g.get("note") for g in group if g.get("note")), ""),
            "fix": next((g.get("fix") for g in group if g.get("fix")), ""),
            "problem_ids": [g.get("id") for g in group],
            "statement": _statement(group),
        })
        for g in group:
            text = " ".join(str(g.get("text") or "").split())[:300]
            if text and text not in issue["wordings"]:
                issue["wordings"] = [*issue["wordings"], text][-_WORDINGS:]
        issue["readings"].append({"n": n, "status": "open", "version": version})
        if issue["outcome"] in (FIXED, GONE):
            issue["outcome"] = REOPENED
            issue["rounds"] = int(issue.get("rounds") or 0) + 1
            issue["demonstrated"] = None
    for fid, issue in issues.items():
        if fid in seen:
            continue
        if still_fails(issue, version):
            issue["readings"].append({"n": n, "status": "open", "version": version, "by": "its test"})
            continue
        issue["readings"].append({"n": n, "status": "not flagged", "version": version})
        if issue["outcome"] in (OPEN, REOPENED):
            issue["outcome"] = GONE


def still_fails(issue: dict[str, Any], version: str) -> bool:
    """FI ran this open issue's own test again on this version of the code and its assertion still fails
    (``Engine._test_what_the_agent_was_given``)."""
    return bool(version) and issue.get("fails_on") == version and issue.get("outcome") in (OPEN, REOPENED)


def _statement(group: list[dict[str, Any]]) -> str:
    """The problems of one issue as the requests show them, each in full (where, what, why, how to fix)."""
    from . import code_review as _review

    return "\n\n".join(re.sub(r"^1\. ", "", _review.findings_text([g])) for g in group)


def _open_now(issue: dict[str, Any]) -> bool:
    readings = issue.get("readings") or []
    return bool(readings) and readings[-1].get("status") == "open"


def open_issues(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The issues the latest reading flags in the study's own code. One about FI's own lines (:func:`set_aside_own`) is
    never among them: it is not repaired, takes no result out and stops nothing."""
    return [i for i in issues_of(record).values() if isinstance(i, dict) and _open_now(i) and not i.get("fi_own")]


def rank_key(issue: dict[str, Any]) -> tuple[Any, ...]:
    """Most to least urgent: what can change a reported number first, then severity, then the headline quantity, then
    the one seen first."""
    return (not issue.get("changes_result"), _SEVERITY.get(str(issue.get("severity")), 1), not issue.get("headline"),
            int(issue.get("first_seen") or 0), str(issue.get("id")))


def ranked(record: dict[str, Any], *, only_open: bool = True) -> list[dict[str, Any]]:
    pool = open_issues(record) if only_open else [i for i in issues_of(record).values() if isinstance(i, dict)]
    return sorted(pool, key=rank_key)


def changing_open(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Open issues that can change a result and are not shown to be harmless: the ones the repairs are for. An issue
    whose test did not fail on the current code (not demonstrated) and a contradiction of the plan itself are left out."""
    return sorted((i for i in open_issues(record) if i.get("changes_result") and i.get("demonstrated") is not False
                   and not i.get("plan_conflict") and i.get("outcome") not in (FIXED, GONE)), key=rank_key)


#: The most shown issues whose test is run again at the evidence gate, and each run's time limit (a test runs at most twice).
MAX_SHOWN_RERUNS = 10
SHOWN_TEST_TIMEOUT_S = 60


def flagged_now(issue: dict[str, Any]) -> bool:
    """The latest reading of the code still flags this issue, and no repair since made its test pass."""
    return _open_now(issue) and issue.get("outcome") not in (FIXED, GONE)


def shown_by_assertion(issue: dict[str, Any]) -> bool:
    """Whether a test showed the issue by its own assertion about values when it was first shown (``failure_kind``). An
    issue recorded before FI kept how its test failed has no ``failure_kind``: it counts as not shown (its test may have
    turned an exception into ``assert False``)."""
    return issue.get("demonstrated") is True and issue.get("failure_kind") == ASSERTION


def shown_open(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Open issues that change a reported result and were shown by a test's own assertion about values, most urgent first:
    the candidates for the evidence gate's stop. An issue the reading no longer flags, one repaired, one whose test passed
    on the code, one whose test only errored (an exception, in the code or in the test, shows nothing), one never tested
    and a contradiction inside the plan are left out. The reader's word is not enough to stop a quest: the gate runs each
    one's test again on the code that produced the results, and only a failing assertion there counts.

    Repaired and no-longer-flagged issues are left out on purpose: after a repair changes a function's interface, its old
    test can fail on correct code. Re-running them stopped both trustworthy papers of the suite (a fixed fault whose test
    now indexes a shorter return value)."""
    return sorted((i for i in open_issues(record) if i.get("changes_result") is True and shown_by_assertion(i)
                   and not i.get("plan_conflict") and i.get("outcome") not in (FIXED, GONE)), key=rank_key)


def shown_not_repaired(issue: dict[str, Any]) -> bool:
    """A test showed this issue to change a reported result and no repair has passed it (whether or not the latest reading
    still flags it). The one fact the sentence of :func:`convergence_line` and the findings table both read."""
    return (not issue.get("fi_own") and bool(issue.get("changes_result")) and issue.get("demonstrated") is True
            and issue.get("outcome") not in (FIXED, GONE))


def summary(record: dict[str, Any]) -> dict[str, Any]:
    """Counts for the reports: distinct issues, those that change a result, how many a test demonstrated, how many were
    repaired (and by which models), and what is still open."""
    every = [i for i in issues_of(record).values() if isinstance(i, dict) and not i.get("fi_own")]
    opened = open_issues(record)
    changing = [i for i in every if i.get("changes_result")]
    demonstrated = [i for i in changing if i.get("demonstrated") is True or i.get("outcome") == FIXED]
    models: dict[str, int] = {}
    for i in every:
        if i.get("outcome") == FIXED and i.get("fixed_by"):
            models[i["fixed_by"]] = models.get(i["fixed_by"], 0) + 1
    return {
        "issues": len(every), "result_changing": len(changing), "demonstrated": len(demonstrated),
        "not_demonstrated": sum(1 for i in every if i.get("outcome") == NOT_DEMONSTRATED),
        "fixed": sum(1 for i in every if i.get("outcome") == FIXED), "fixed_by": models,
        "plan_problems": sum(1 for i in every if i.get("outcome") == PLAN_PROBLEM or i.get("plan_conflict")),
        "open": len(opened),
        "about_fi": sum(1 for i in issues_of(record).values() if isinstance(i, dict) and i.get("fi_own")),
        "open_result_changing_demonstrated": sum(1 for i in every if shown_not_repaired(i)),
        "open_result_changing_not_shown": sum(1 for i in opened if i.get("changes_result") and not shown_not_repaired(i)
                                              and not i.get("refuted_by")
                                              and i.get("outcome") not in (FIXED, GONE)),
    }


def convergence_line(record: dict[str, Any]) -> str:
    """One sentence on whether the repairs converged, from the issues a test demonstrated that change a result (the count of
    findings per reading is not used: the same issue comes back reworded)."""
    s = summary(record)
    if not s["issues"]:
        return ""
    line = (f"{s['issues']} distinct issue(s), {s['result_changing']} can change a reported result; {s['demonstrated']} of "
            f"those were shown by a failing test and {s['fixed']} issue(s) were repaired; "
            f"{s['open_result_changing_demonstrated']} shown result-changing issue(s) are not repaired")
    if s["open_result_changing_not_shown"]:  # still flagged by the last reading, not (or no longer) shown by a test
        line += f"; {s['open_result_changing_not_shown']} more are flagged and not shown by a failing test"
    return line


#: The parts of the plan's protocol in which a contradiction about a definition can sit, and so the only parts the plan's
#: model may rewrite to resolve one. A check, a threshold, a tolerance and a precision target are never among them.
PLAN_PARTS = ("metrics", "ci_method", "model")


def plan_conflict_request(topic: Any, conflicts: list[tuple[str, str]], values: list[float] | None = None) -> str:
    """The request to the plan's model to make the plan consistent: each contradiction as the reader found it (what and
    why, with the plan's own check values taken out), the topic as the specification, and what it may change."""
    from . import review_pairs as _pairs

    lines = []
    for n, (what, why) in enumerate(conflicts, 1):
        lines.append(f"{n}. {_pairs.scrub(what, values)}" + (f" ({_pairs.scrub(why, values)})" if why else ""))
    return (
        "A second model read the study's code against this plan and found that the plan contradicts itself: two parts of "
        "it define the same thing differently, so no code can satisfy both.\n\n"
        + "\n".join(lines)
        + "\n\nThe topic is the specification:\n\n" + str(topic or "")[:1500]
        + "\n\nWrite `protocol.metrics`, `protocol.ci_method` and `protocol.model` again so that each of these is defined in "
        "ONE way, the way the topic asks for, and say that definition in every place those parts mention it. Answer with "
        "those parts only (the ones that need to change). Do not change a check, a threshold, a "
        "tolerance, an expected value, a precision target, the grid or the number of runs.")
