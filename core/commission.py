"""A study FI is commissioned to run from one file (``Config.commission``), and handed back when it cannot be done.

The file's rules live here only: :func:`problems` / :func:`validate` are what FI runs before any model call, and what
another program runs to check a file before it hands it over. FI refuses a file that breaks one; it never fills one in.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

STAGED_NAME = "commission.json"  # the quest's frozen copy, in inputs/
# The fourth: a study run one step at a time (Config.step) whose step would go back to an earlier one (its ``step``).
RETURN_REASONS = ("known_value_mismatch", "plan_contradicts_sources", "scope_exceeds_cap", "needs_earlier_step")
GIVEN_STEPS = ("literature",)  # the --from steps the commission gives
GIVEN_STAGES = {"literature": "Reading the sources the commission gives."}
MIN_TEXT_CHARS = 200  # the floor of a paper dropped in inputs/papers/
# How the study gets its evidence (the commission's ``method``): ``simulate`` (the default when it is absent) runs an
# experiment of FI's own; ``analyze_data`` analyses the data the person puts in data/; ``review_literature`` runs no
# experiment and needs no data. Each maps to (no experiment, no data) flags of the run.
METHODS = ("simulate", "analyze_data", "review_literature")
# A known value whose source gives a limit, not the value itself (``bound``): ``at_least`` (the result is that value or
# more) or ``at_most``. Left out, the result should equal the value within its tolerance.
BOUNDS = ("at_least", "at_most")
# A number as a passage may write it: a sign, thousands separators, a bare leading point, an exponent (e-3, x 10^-3)
# on the same line (a page header "2023" over a line "e20230014" is two numbers, not 2023e20230014).
_NUMBER = re.compile(r"(?<![\w.])([-+−]?)(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d*\.\d+|\d+)"
                     r"(?:[^\S\r\n]*(?:[eE]|[x×·][^\S\r\n]*10\^?)[^\S\r\n]*([-+−]?\d+))?")


class CommissionRefused(ValueError):
    """A commission FI cannot start from; the message names the key, file or value."""


def _number(v: Any) -> bool:
    """A finite number (not a bool, not infinity, not NaN): the one rule `fi check` and the start both use."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def hours_ok(v: Any) -> bool:
    """A time limit in hours FI can use: a finite number above 0 whose seconds are finite too (the start counts in
    seconds). The one rule `fi check` and the start (``Config._apply_commission``) both use."""
    return _number(v) and v > 0 and math.isfinite(float(v) * 3600)


def _text(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def bound_of(kv: Any) -> str:
    """The known value's ``bound`` (one of :data:`BOUNDS`), or ``""`` for a value the result should equal."""
    word = str(kv.get("bound") or "").strip().lower().replace(" ", "_") if isinstance(kv, dict) else ""
    return word if word in BOUNDS else ""


def stated(value: Any, tolerance: Any, bound: str = "") -> str:
    """A known value in words: ``0.25 within 0.01``, or ``at least 0.25 (within 0.01)`` for a limit."""
    if bound:
        return f"{bound.replace('_', ' ')} {value:g} (within {tolerance:g})"
    return f"{value:g} within {tolerance:g}"


def _given(kv: dict[str, Any]) -> str:
    """A commission's known value as the plan is told it: ``0.25 with tolerance 0.01``, or ``at least 0.25 (within
    0.01)`` for a limit."""
    bound = bound_of(kv)
    return stated(float(kv["value"]), float(kv["tolerance"]), bound) if bound else f"{kv['value']} with tolerance {kv['tolerance']}"


ORDERED_KEY = "checks"  # the commission's checks of the code that a person orders (beside ``known_values``)


def _ordered_problems(item: Any, who: str, taken: set[str]) -> list[str]:
    """What is wrong with one ordered check ``item`` (``who``: how the sentences name it; ``taken``: the names already
    used, folded, which this one is added to)."""
    if not isinstance(item, dict):
        return [f"{who} is not a set of named keys"]
    out: list[str] = []
    name = " ".join(item["name"].split()) if isinstance(item.get("name"), str) else ""
    if not name:
        out.append(f"{who} has no `name`")
    else:
        who = f"the check {name!r}"
        if name.lower() in taken:
            out.append(f"the name {name!r} is used twice (by two checks, or by a check and a known value)")
        taken.add(name.lower())
    if not _text(item.get("case")):
        out.append(f"{who} has no `case` (the situation it is judged at: which form, which parameter values)")
    if "cases" in item and not (isinstance(item["cases"], list) and item["cases"] and all(_text(c) for c in item["cases"])):
        out.append(f"the `cases` of {who} is not a list of settings in words (leave it out when `case` is the only one)")
    if "expected" not in item:
        out.append(f"the commission has no `expected` for {who}")
    elif not _number(item["expected"]):
        out.append(f"the `expected` of {who} is not a number")
    if "tolerance" not in item:
        out.append(f"the commission has no `tolerance` for {who}")
    elif not _number(item["tolerance"]) or item["tolerance"] <= 0:
        out.append(f"the `tolerance` of {who} is not a number above 0")
    if not _text(item.get("why")):
        out.append(f"{who} has no `why` (the formula or source its expected value follows from, in one line)")
    return out


def ordered(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The checks the commission orders (``checks``), each in the shape of a known value, so the code that holds the plan to a
    known value holds it to these: ``name``, ``value`` (its ``expected``), ``tolerance``, ``case`` (its ``case`` and each of
    its ``cases`` in words), ``passage`` (its ``why``) and ``ordered: True``; it has no ``source``. Only a well formed one
    (:func:`form_problems` refuses the others at the door)."""
    out: list[dict[str, Any]] = []
    items = data.get(ORDERED_KEY) if isinstance(data, dict) else None
    taken = {" ".join(str(kv.get("name") or "").split()).lower() for kv in data.get("known_values") or [] if isinstance(kv, dict)}
    for item in items if isinstance(items, list) else []:
        if _ordered_problems(item, "", taken):  # (a name used twice is refused at the door; a hand-edited file keeps the first)
            continue
        case = " ".join(str(item["case"]).split())
        if more := [" ".join(str(c).split()) for c in item.get("cases") or []]:
            case += "; at each of these settings: " + "; ".join(more)
        out.append({"name": " ".join(str(item["name"]).split()), "value": item["expected"], "tolerance": item["tolerance"],
                    "case": case, "settings": 1 + len(more), "passage": " ".join(str(item["why"]).split()), "ordered": True})
    return out


def pinned(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Every value the plan's checks are held to by name: the commission's known values, then its ordered checks."""
    known = [kv for kv in data.get("known_values") or [] if isinstance(kv, dict)] if isinstance(data, dict) else []
    return known + ordered(data)


def number_value(m: re.Match[str]) -> float | None:
    """The number a match of :data:`_NUMBER` writes, with its sign; ``None`` for one whose exponent no float holds
    (it is no value of a commission)."""
    sign, digits, exp = m.groups()
    try:
        found = float(digits.replace(",", "")) * 10.0 ** int((exp or "0").replace("−", "-"))
    except OverflowError:
        return None
    return -found if sign in ("-", "−") else found


def number_in_text(value: float, text: str) -> bool:
    """Whether ``text`` writes ``value`` with its sign (0.375 as 0.3750 or .375, 1200 as 1,200, 0.001 as 1e-3); a
    number that is one side of a fraction or ratio of two numbers written with "/" (1/2, 1/((2))) is not that value, while a
    unit written with one (0.25/h) leaves it the value."""
    text = str(text or "")
    for m in _NUMBER.finditer(text):
        if (re.search(r"\d[\s)\]]*/[\s(\[]*$", text[:m.start()])
                or re.match(r"[\s)\]]*/[\s(\[]*[-+−]?\.?\d", text[m.end():])):
            continue
        found = number_value(m)
        if found is not None and math.isclose(found, float(value), rel_tol=1e-9, abs_tol=0.0):
            return True
    return False


def _too_short(passage: str) -> int:
    """The length ``engine_base._quote_in_source`` needs when ``passage`` is shorter (measured as it does), else 0."""
    from core.engine_base import _QUOTE_MIN_CHARS, _normalized_text

    have = sum(len(p.strip(" .,;:[]")) for p in re.split(r"\.\.\.", _normalized_text(passage)))
    return _QUOTE_MIN_CHARS if have < _QUOTE_MIN_CHARS else 0


def read(path: Path) -> dict[str, Any]:
    """The commission at ``path``: JSON (as another program writes it), else YAML, where 5e-05 is a number too."""
    import yaml

    class Loader(yaml.SafeLoader):  # YAML 1.1 reads an exponent without a dot (json.dumps's 5e-05) as text
        pass

    Loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(r"^[-+]?\d+[eE][-+]?\d+$"), list("-+0123456789"))
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise CommissionRefused(f"the commission {Path(path)} cannot be read ({e.strerror or e})") from e
    try:
        data = json.loads(text)
    except ValueError:
        try:
            data = yaml.load(text, Loader=Loader)  # noqa: S506 - a SafeLoader with one more number form
        except yaml.YAMLError as e:
            raise CommissionRefused(f"the commission {Path(path)} is not valid JSON") from e
    if not isinstance(data, dict):
        raise CommissionRefused(f"the commission {Path(path)} is not a set of named keys")
    return data


def method_of(data: dict[str, Any]) -> str | None:
    """The commission's ``method`` as written (None when it has none, or it is not a name FI knows)."""
    method = data.get("method")
    return method if isinstance(method, str) and method in METHODS else None


def modes(data: dict[str, Any]) -> tuple[bool, bool] | None:
    """What the commission's ``method`` sets for the run: ``(no_simulation, survey_mode)``, or None when it names no method.
    ``review_literature`` is a survey, which is also a study with no experiment."""
    method = method_of(data)
    if method is None:
        return None
    return method != "simulate", method == "review_literature"


def _source_form(src: dict[str, Any], who: str, *, record: bool = False) -> list[str]:
    """What is missing or of the wrong type in one source (``who``: how the sentences name it). ``record``: it may come
    with no ``file`` when it says who wrote it and when (:func:`record_sources`)."""
    out = [f"{who} has no `{k}`" for k in ("title", "file") if not _text(src.get(k))]
    if record and out == [f"{who} has no `file`"]:
        missing = [f"`{k}`" for k in ("authors", "year") if not src.get(k)]
        out = [f"{who} has no `file`; a work FI is to cite without its text also needs {', '.join(missing)}"] if missing else []
        if not missing and src.get("doi") and not _identified(src):
            out = [f"the `doi` of {who} is not a DOI or an arXiv id, so FI cannot look the work up (leave it out when it has none)"]
    if "doi" in src and not isinstance(src["doi"], str):
        out.append(f"the `doi` of {who} is not text")
    if "authors" in src and not (isinstance(src["authors"], list) and all(_text(a) for a in src["authors"])):
        out.append(f"the `authors` of {who} is not a list of names")
    if "year" in src and not re.fullmatch(r"\d{4}", str(src["year"]).strip()):
        out.append(f"the `year` of {who} is not a year")
    return out


def _identified(src: dict[str, Any]) -> bool:
    """Whether the source's ``doi`` is an identifier a library record can be looked up by."""
    from .named_works import _identifier

    return bool(_identifier(_cited_as(src)))


def record_sources(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The works the commission gives with no ``file``, as the References print them: ``title``, ``authors``, ``year`` and,
    when it has one, ``doi`` or ``arxiv_id``. The paper may cite one for who introduced or studied what its title names,
    and when."""
    return [{"title": str(src["title"]).strip(), **_cited_as(src)} for src in data.get("sources") or []
            if isinstance(src, dict) and not _text(src.get("file")) and not _source_form(src, "", record=True)]


def sources_of(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each source file the commission gives -> its source: those of the known values, then the ones it gives with no
    known value (``sources``). A file given twice is one source, as the last known value that names it says, else as
    ``sources`` gives it first; ``paper.md`` and ``./paper.md`` are one file there."""
    out: dict[str, dict[str, Any]] = {}
    for kv in data.get("known_values") or []:
        src = kv.get("source") if isinstance(kv, dict) else None
        if isinstance(src, dict) and str(src.get("file") or ""):
            out[str(src["file"])] = src
    given = {_same_file(raw) for raw in out}
    for src in data.get("sources") or []:
        if isinstance(src, dict) and str(src.get("file") or "") and _same_file(str(src["file"])) not in given:
            given.add(_same_file(str(src["file"])))
            out[str(src["file"])] = src
    return out


def _same_file(raw: str) -> str:
    """One spelling for a path written in several ways (``./a.md``, ``x/../a.md``)."""
    return os.path.normcase(os.path.normpath(os.path.expanduser(raw)))


def form_problems(data: dict[str, Any]) -> list[str]:
    """What is missing or of the wrong type in the commission ``data``, one plain sentence each."""
    out = [f"the commission has no `{k}` (a sentence)" for k in ("question", "scope") if not _text(data.get(k))]
    if "method" in data and method_of(data) is None:
        out.append(f"`method` is {data['method']!r}; it is one of {', '.join(f'`{m}`' for m in METHODS)} "
                   "(or leave it out to run an experiment)")
    if "title" in data and not _text(data["title"]):
        out.append("`title` is empty or not text (a short phrase; leave it out to use the question)")
    limits = data.get("limits") if isinstance(data.get("limits"), dict) else None
    if limits is None:
        out.append("the commission has no `limits` (`hours` and `model_calls`)")
    else:
        if not hours_ok(limits.get("hours")):
            out.append("`limits.hours` is missing, is not a number above 0, or is too large to count")
        if not (_number(limits.get("model_calls")) and float(limits["model_calls"]).is_integer() and limits["model_calls"] > 0):
            out.append("`limits.model_calls` is missing or is not a whole number above 0")
    known = data.get("known_values")
    if not isinstance(known, list):
        out.append("the commission has no `known_values` (a list; it may be empty only with `no_known_values: true`)")
        known = []
    elif not known and data.get("no_known_values") is not True:
        out.append("`known_values` is empty: give the values already known, or say `no_known_values: true`")
    for i, kv in enumerate(known):
        if not isinstance(kv, dict):
            out.append(f"known value {i + 1} is not a set of named keys")
            continue
        who = f"the known value {kv['name']!r}" if _text(kv.get("name")) else f"known value {i + 1}"
        if not _text(kv.get("name")):
            out.append(f"{who} has no `name`")
        for key in ("value", "tolerance"):
            if key not in kv:
                out.append(f"the commission has no `{key}` for {who}")
            elif not _number(kv[key]) or (key == "tolerance" and kv[key] < 0):
                out.append(f"the `{key}` of {who} is not a number" + (" of 0 or more" if key == "tolerance" else ""))
        if "bound" in kv and not bound_of(kv):
            out.append(f"the `bound` of {who} is {kv['bound']!r}; it is `at_least` or `at_most` when the source gives a "
                       "limit (leave it out for a value the result should equal)")
        if not _text(kv.get("case")):
            out.append(f"{who} has no `case` (the situation it applies to: which form, which parameter values)")
        if not _text(kv.get("passage")):
            out.append(f"{who} has no `passage` (the sentence of its source that states it)")
        elif (need := _too_short(kv["passage"])):
            out.append(f"the passage of {who} is too short to be found in its source: give the sentence of the source "
                       f"that states it, at least {need} characters")
        elif _number(kv.get("value")) and not number_in_text(kv["value"], kv["passage"]):
            out.append(f"the passage of {who} does not state its value {kv['value']}")
        src = kv.get("source") if isinstance(kv.get("source"), dict) else None
        if src is None:
            out.append(f"{who} has no `source` (`title`, `file`, and `doi` when it has one)")
            continue
        out += _source_form(src, f"the source of {who}")
    others = data.get("sources")
    if others is not None and not isinstance(others, list):
        out.append("`sources` is not a list (each with a `title` and a `file`; leave it out when there are none)")
        others = None
    for i, src in enumerate(others or []):
        out += (_source_form(src, f"source {i + 1}", record=True) if isinstance(src, dict)
                else [f"source {i + 1} is not a set of named keys"])
    ordered_items = data.get(ORDERED_KEY)
    if ordered_items is not None and not isinstance(ordered_items, list):
        out.append("`checks` is not a list (each with a `name`, `case`, `expected`, `tolerance` and `why`; leave it out when "
                   "you order none)")
    else:
        taken = {" ".join(str(kv.get("name") or "").split()).lower() for kv in known if isinstance(kv, dict)}
        for i, item in enumerate(ordered_items or []):
            out += _ordered_problems(item, f"check {i + 1}", taken)
    for key in ("success", "failure"):
        items = data.get(key)
        if not isinstance(items, list) or not items:
            out.append(f"the commission has no `{key}` (a list of `condition` and `verify`)")
            continue
        out += [f"`{key}` item {i + 1} needs both a `condition` and how to `verify` it" for i, item in enumerate(items)
                if not (isinstance(item, dict) and _text(item.get("condition")) and _text(item.get("verify")))]
    if not isinstance(data.get("doubts"), list) or not all(isinstance(d, str) for d in data["doubts"]):
        out.append("the commission has no `doubts` (a list of sentences; `[]` when there are none)")
    # How the study is split into parts (core/breakdown.py): optional; a part FI cannot use is left out with a note there.
    if data.get("breakdown") is not None and not isinstance(data["breakdown"], list):
        out.append("`breakdown` is not a list of the study's parts (leave it out and FI splits the study itself)")
    return out


def source_problems(data: dict[str, Any], base: Path) -> list[str]:
    """Each full text that is missing, unreadable, under :data:`MIN_TEXT_CHARS` characters, or without its passage."""
    from core import pdf_text
    from core.engine_base import _quote_in_source

    out: list[str] = []
    texts: dict[str, str | None] = {}
    known = [(str(kv["source"]["file"]), kv) for kv in data.get("known_values") or []]
    for raw, kv in known + [(raw, None) for raw in sources_of(data) if raw not in dict(known)]:
        if raw not in texts:
            path, texts[raw] = _resolve(raw, base), None
            if not path.is_file():
                of = f" of the known value {kv['name']!r}" if kv else ""
                out.append(f"the source file {raw!r}{of} does not exist ({path})")
            elif path.suffix.lower() not in (".pdf", ".md", ".txt"):
                out.append(f"the source file {raw!r} is not one FI reads (.pdf, .md or .txt)")
            else:
                try:
                    text = ((pdf_text.extract(path.read_bytes()).text or "") if path.suffix.lower() == ".pdf"
                            else path.read_text(encoding="utf-8", errors="replace")).strip()
                except (OSError, ValueError) as e:
                    out.append(f"the source file {raw!r} cannot be read ({e})")
                else:
                    if len(text) < MIN_TEXT_CHARS:
                        out.append(f"the source file {raw!r} has under {MIN_TEXT_CHARS} characters of text")
                    else:
                        texts[raw] = text
        if kv and texts[raw] is not None and not _quote_in_source(str(kv["passage"]), texts[raw]):
            out.append(f"the passage of the known value {kv['name']!r} is not in its source file {raw!r}")
    return out


def problems(path: Path) -> list[str]:
    """Every rule the commission at ``path`` breaks (empty: FI can start from it). Reads the full texts it supplies."""
    try:
        data = read(path)
    except CommissionRefused as e:
        return [str(e)]
    return form_problems(data) or source_problems(data, Path(path).resolve().parent)


def validate(path: Path, *, sources: bool = True) -> None:
    """Raise :class:`CommissionRefused` naming every problem; ``sources=False`` reads no full text."""
    found = problems(path) if sources else form_problems(read(path))
    if found:
        raise CommissionRefused(f"the commission {Path(path)} cannot be used, so no study was started: "
                                + "; ".join(found) + ". Correct the file and start again.")


def locate(raw: Any, folder: Path) -> Path:
    """A config's commission, read against its folder; a quest's own config.yaml falls back to the frozen copy."""
    path, staged = _resolve(str(raw), folder), staged_path(folder)
    return staged if not path.is_file() and staged.is_file() else path


def _resolve(raw: str, folder: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else Path(folder) / path


def staged_path(quest_root: Path) -> Path:
    return Path(quest_root) / "inputs" / STAGED_NAME


def words_of(data: dict[str, Any]) -> str:
    """Every sentence the commission ``data`` says itself: its texts without its sources' own particulars and passages."""
    from .breakdown import _strings

    known = [{k: v for k, v in kv.items() if k not in ("source", "passage")} for kv in data.get("known_values") or []
             if isinstance(kv, dict)]
    return "\n".join(_strings({**{k: v for k, v in data.items() if k != "sources"}, "known_values": known}))


_ANY_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[-+]?\d+)?", re.I)  # also "3.1mm" and ".5"


#: A success item that loses more numbers than this is a check against numbers, not a result to show.
_LEFT_OUT, _LEFT_OUT_MOST = "(number left out)", 2


def shown_at_the_end(data: dict[str, Any]) -> list[str]:
    """What the commission's success items say the study must show, for a request that writes or reads its code. Such an item
    also holds the values the results are checked against, and code is never written to those: every number that the question,
    the scope and the known values' settings do not give is left out, and so is every known value; an item that is mostly
    such numbers is not shown (the plan's checks tell the code what to measure for it)."""
    from core import known_values

    # An ordered check's expected value hides only when a number can be told from a computed one (not 0 or 1: an identity
    # expects 0, and a 0 hidden from every item would hide the rest of the commission's words).
    cases = pinned(data)
    given = " ".join([str(data.get("question") or ""), str(data.get("scope") or ""), *(str(kv.get("case") or "") for kv in cases)])
    secret = [kv for kv in cases if not kv.get("ordered") or known_values.decisive(kv["value"])]
    answers = {round(abs(float(n)) * by, 12) for kv in secret for n in _ANY_NUMBER.findall(str(kv.get("value"))) for by in (1, 100)}
    known = {abs(float(n)) for n in _ANY_NUMBER.findall(given)} | set(range(10))  # "part 2", "at most 6"

    def stays(number: str) -> bool:
        size = abs(float(number))
        return size in known and round(size, 12) not in answers

    def shown(text: Any) -> str:
        """The text without the numbers left out; ``""`` when it is mostly those."""
        out = _ANY_NUMBER.sub(lambda m: m.group(0) if stays(m.group(0)) else _LEFT_OUT, " ".join(str(text or "").split()))
        return out if out.count(_LEFT_OUT) <= _LEFT_OUT_MOST else ""

    items = [i for i in (data.get("success") if isinstance(data.get("success"), list) else []) if isinstance(i, dict)]
    said = ("; shown as: ".join(t for t in (shown(i.get("condition")), shown(i.get("verify"))) if t) for i in items)
    return [t for t in said if t]


def study_text(data: dict[str, Any], scrub: Any = None) -> str:
    """What the commission fixes about how the study is done, for a request that writes or reads its code: the scope, the
    setting each known value holds at, without the value, and what the study must show in the end (a comparison over all
    parts that only a success item asks for was computed by no code). The question alone names the parts of a study and gives
    none of their values: code written from it and a plan that left one out had to assume it. ``scrub(text)`` takes the
    answers of the plan's checks out of the scope; a setting a known value holds at is never one."""
    scope = str(data.get("scope") or "").strip()
    lines = ["The study's scope, as the person fixed it (its settings, its measures and their definitions hold for the code, "
             "also where the plan leaves one out):", scrub(scope) if callable(scrub) else scope]
    known = [kv for kv in pinned(data) if str(kv.get("case") or "").strip()]
    if known:
        lines += ["", "The settings of the numbers FI checks the code against (FI keeps the numbers themselves):",
                  *(f"- {kv.get('name')}: {' '.join(str(kv['case']).split())}" for kv in known)]
    if asked := shown_at_the_end(data):
        lines += ["", "What the study must show in the end (the code works out and saves every result this needs; FI draws the "
                  "plan's figures, prints the tables and writes the text):",
                  *(f"- {scrub(a) if callable(scrub) else a}" for a in asked)]
    return "\n".join(lines)


def staged_names(data: dict[str, Any]) -> dict[str, str]:
    """Each source file -> its name in inputs/papers/, from the file's words alone: numbered when two share one (case
    aside), and never a name the papers reader skips (``engine_base._ingest_user_dropped_papers``: a leading "." or
    README.md)."""
    out: dict[str, str] = {}
    for raw in sources_of(data):
        path, n = Path(raw), 1
        stem = path.stem.lstrip(".")
        if path.name.startswith(".") or path.name.lower() == "readme.md":
            stem = f"source_{stem}"
        name = f"{stem}{path.suffix}"
        while name.lower() in {v.lower() for v in out.values()}:
            n += 1
            name = f"{stem}-{n}{path.suffix}"
        out[raw] = name
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage(path: Path, quest_root: Path) -> dict[str, str]:
    """Copy the commission to inputs/commission.json and its full texts to inputs/papers/; return each copy (its path
    in the quest) -> its sha256, the commission's first."""
    papers = Path(quest_root) / "inputs" / "papers"
    papers.mkdir(parents=True, exist_ok=True)
    texts = {}
    for raw, name in staged_names(read(path)).items():
        shutil.copy2(_resolve(raw, Path(path).resolve().parent), papers / name)
        texts[f"inputs/papers/{name}"] = sha256(papers / name)
    files = {f"inputs/{STAGED_NAME}": sha256(path), **texts}  # the copy is the file itself, byte for byte
    manifest = _manifest_path(quest_root)  # the hashes are on disk before the copy that says the quest was staged
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.with_name(manifest.name + ".tmp").write_text(json.dumps(files, indent=1), encoding="utf-8")
    os.replace(manifest.with_name(manifest.name + ".tmp"), manifest)
    copy = staged_path(quest_root).with_name(STAGED_NAME + ".tmp")  # whole or not there: never half a file
    shutil.copy2(path, copy)
    os.replace(copy, staged_path(quest_root))  # last: this copy is what says the quest was staged
    return files


def _manifest_path(quest_root: Path) -> Path:
    return Path(quest_root) / ".fi" / "commission_files.json"


def _manifest(quest_root: Path) -> dict[str, str] | None:
    """The manifest written with the staging; ``None`` when it is missing or unreadable."""
    try:
        kept = json.loads(_manifest_path(quest_root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return kept if isinstance(kept, dict) else None


def staged_files(quest_root: Path) -> dict[str, str]:
    """Each file the staging copied (its path in the quest) -> its sha256: the manifest written with the staging, with
    what the trace recorded laid over it (so a quest stopped before the trace event is checked all the same)."""
    return {**(_manifest(quest_root) or {}), **(_recorded(quest_root).get("files") or {})}


def _recorded(quest_root: Path) -> dict[str, Any]:
    """The last ``commission_recorded`` event of the quest's trace (empty when there is none)."""
    from core import audit_log

    trace = Path(quest_root) / ".fi" / "audit.jsonl"
    named = trace.is_file() and "commission_recorded" in trace.read_text(encoding="utf-8", errors="replace")
    events = [e for e in (audit_log.read(trace) if named else []) if e.get("kind") == "commission_recorded"]
    return events[-1] if events else {}


def recorded_sha(quest_root: Path) -> str | None:
    """The sha256 of the commission the quest was started from: the one its trace recorded, else its copy's."""
    if _recorded(quest_root).get("sha256"):
        return str(_recorded(quest_root)["sha256"])
    return sha256(staged_path(quest_root)) if staged_path(quest_root).is_file() else None


def topic_problem(path: Path, topic: Any) -> str | None:
    """Why a config's ``topic:`` cannot go with the commission at ``path`` (it is not the commission's question), or
    None: no topic, or the same text. The commission sets the question, so the config cannot ask another one."""
    if not _text(topic):
        return None
    question = read(path).get("question")
    if _text(question) and " ".join(str(topic).split()) == " ".join(str(question).split()):
        return None
    return ("the config's `topic:` is not the commission's question, and the commission sets the question; remove "
            "`topic:` from the config (or make it the commission's question word for word)")


def _started(quest_root: Path) -> bool:
    """Whether the quest has a record of its own (its checkpoint, its trace or its plan): it has begun."""
    root = Path(quest_root)
    return any(p.is_file() for p in (root / ".fi" / "state.sqlite", root / ".fi" / "audit.jsonl", root / "plan.md"))


def mode_problem(path: Path, asked: Any) -> str | None:
    """Why a config's ``engine.no_simulation`` / ``engine.survey_mode`` cannot go with the commission at ``path``, or None:
    neither is on, or the commission's ``method`` says the same. ``asked`` is the config's ``engine`` section (a mapping)
    or anything with those two attributes; a mode the config turns on is the commission's to say, not the config's."""
    def on(name: str) -> bool:
        return (asked.get(name) if isinstance(asked, dict) else getattr(asked, name, None)) is True

    if on("analyze_local_first"):  # ``--analyze <data>`` or ``engine.analyze_local_first: true``: the person's own data
        method = method_of(read(path))
        if method != "analyze_data":
            said = f"it says `method: {method}`" if method else "it has no `method`"
            return ("analysing the data you give (`--analyze`, or `engine.analyze_local_first: true`) needs the commission "
                    f"to say so, and {said}; put `method: analyze_data` in the commission")
    no_sim, survey = on("no_simulation"), on("survey_mode")
    if not (no_sim or survey):
        return None
    key = "engine.survey_mode" if survey else "engine.no_simulation"
    say = "review_literature" if survey else "analyze_data"
    method = method_of(read(path))
    if method is None:
        return (f"the config sets `{key}: true`, and the commission says how the study is done; put `method: {say}` in "
                "the commission (and remove the line from the config)")
    if (survey and method != "review_literature") or (no_sim and method == "simulate"):
        return (f"the config sets `{key}: true` but the commission says `method: {method}`; the commission decides, so "
                "remove the line from the config or change the commission's method")
    return None


def door(path: Path | None, quest_root: Path | None, *, topic: Any = None, asked: Any = None) -> None:
    """Before any model call: a new quest's commission is validated; a resumed quest's must be the one it began with.
    A study without a commission is refused, new or resumed (``Engine`` itself does not refuse: every start path calls
    this first), and so is a config whose ``topic`` is not the commission's question (:func:`topic_problem`) or whose
    ``engine`` section (``asked``) turns on a mode the commission's ``method`` does not give (:func:`mode_problem`;
    a new quest only, since a quest already begun has its modes in its checkpoint)."""
    had = recorded_sha(quest_root) if quest_root is not None else None
    name = Path(quest_root).name if quest_root is not None else ""
    if had is None and path is None:
        raise CommissionRefused(
            "no study was started: every study starts from a commission file, which this config does not name "
            "(`commission: <file>`); `fi new` writes one to fill in, with a config that names it, and `fi check <file>` "
            "checks it" if quest_root is None
            else f"quest {name} was started without a commission file, and FI no longer goes on with a study that has "
            "none; start a new study from a commission (`fi new`)")
    if had is None and path is not None and quest_root is not None and _started(quest_root):
        raise CommissionRefused(f"quest {name} was started without a commission file, so the commission {path} "
                                "cannot be given to it now; start a new quest with it")
    if had is not None and path is None:
        raise CommissionRefused(f"quest {name} was started from a commission and the config given no longer names one; "
                                "resume it with the config it was started with")
    if had is not None and sha256(path) != had:  # type: ignore[arg-type]
        raise CommissionRefused(f"the commission {path} is not the one quest {name} was started from (its content "
                                "changed), and a commission cannot change after it is handed over; nothing was run. "
                                "Resume with the file as it was, or start a new quest")
    root = Path(quest_root or ".")
    if had is not None and not _recorded(root) and _manifest(root) is None:
        raise CommissionRefused(f"quest {name} was staged from a commission but the record of its files is missing, so "
                                "its copies cannot be checked; nothing was run. Start a new quest")
    changed = [rel for rel, want in (staged_files(root) if had else {}).items()
               if not (root / rel).is_file() or sha256(root / rel) != want]
    if changed:
        raise CommissionRefused(f"quest {name}'s own copy of what its commission gave is no longer the one it was started "
                                f"with ({', '.join(changed)} changed or missing); nothing was run. Put the files back as "
                                "they were, or start a new quest")
    if path is not None and had is None:
        validate(path)
    if path is not None and (why := topic_problem(path, topic)) is not None:
        raise CommissionRefused(why)
    if path is not None and had is None and (why := mode_problem(path, asked)) is not None:
        raise CommissionRefused(why)


def given_sources(literature: list[Any], data: dict[str, Any]) -> list[Any]:
    """The literature with each supplied full text titled from the commission, so it can be cited by a label. A title
    that is only a file's name ("hill_2011.txt") says no more than the file does: it is marked so, and it never replaces
    the title FI has found since (core/named_works.py ``fill_in``)."""
    names = staged_names(data)
    by_name = {names[raw]: src for raw, src in sources_of(data).items()}
    out = []
    for entry in literature:
        meta = entry.get("metadata") if isinstance(entry, dict) else None
        src = by_name.get(Path(str(meta.get("path") or "")).name) if meta else None
        if src and meta.get("source") == "user_supplied":
            cited = _cited_as(src)
            # the commission's identifier replaces whatever one the supplied file's own reading found (both kept, the
            # References would print the DOI over the arXiv id the commission gives)
            dropped = {"title_from_file"} | ({"doi", "arxiv_id"} if {"doi", "arxiv_id"} & cited.keys() else set())
            title: dict[str, Any] = {"title": str(src["title"])}
            file, text = src.get("file"), entry.get("content")
            if _a_file_name(src["title"], file, text):
                found = meta.get("title") and not (meta.get("title_from_file") or _a_file_name(meta.get("title"), file, text))
                title = {"title": meta["title"]} if found else {**title, "title_from_file": True}
            entry = {**entry, "metadata": {**{k: v for k, v in meta.items() if k not in dropped}, **title, **cited}}
        out.append(entry)
    return out


def _a_file_name(title: Any, file: Any, text: Any) -> bool:
    """Whether a ``title`` only names the file, and its ``text`` does not print it: it is the name of the commission's own
    ``file``, with or without its ending, or one word with an underscore or an ending ("hill_2011", "hill_2011.docx"), or a
    name and a year ("hill 2011")."""
    def plain(words: Any) -> str:
        return re.sub(r"[\W_]+", "", str(words or "")).casefold()

    said, own = str(title or "").strip(), Path(str(file or ""))
    return plain(said) not in plain(str(text or "")[:4000]) and (plain(said) in {plain(own.name), plain(own.stem)} or re.fullmatch(
        r"\S*_\S*|\S+\.[A-Za-z]{2,5}|[^\W\d_]+(?:[ -]et[ -]al\.?)?[ -]?(?:1[6-9]|20)\d\d[a-z]?", said) is not None)


def _cited_as(src: dict[str, Any]) -> dict[str, Any]:
    """What the References print of a commission's source besides its title: its authors and year when the commission
    gives them, and its identifier: an arXiv id given as the ``doi`` (``arXiv:2607.01234``) is printed as an arXiv id,
    not as a DOI."""
    out: dict[str, Any] = {}
    ident = str(src.get("doi") or "").strip()
    if arxiv := re.fullmatch(r"(?i)arxiv:\s*(\S+)", ident):
        out["arxiv_id"] = arxiv.group(1)
    elif ident:
        out["doi"] = ident
    if isinstance(src.get("authors"), list) and src["authors"]:
        out["authors"] = [str(a).strip() for a in src["authors"] if str(a).strip()]
    if re.fullmatch(r"\d{4}", str(src.get("year") or "").strip()):
        out["year"] = str(src["year"]).strip()
    return out


def prompt_block(data: dict[str, Any], labels: dict[str, str]) -> str:
    """What the commission fixes, for the plan's model; ``labels``: source file -> its [n] in the literature."""
    lim = data.get("limits") or {}
    lines = ["WHAT THE COMMISSION FIXES (the study was commissioned; do not change the question, the scope or these values)",
             f"Question: {data.get('question')}", f"Scope: {data.get('scope')}",
             f"Limits: at most {lim.get('hours')} hours for the whole study, the analysis and the paper included, and "
             f"{lim.get('model_calls')} model calls."]
    known = data.get("known_values") or []
    lines.append("Known values. Give each one a check in `protocol.oracles` with this exact `name`, the study's `case` and "
                 "its `measure`; FI writes its kind, expected value, tolerance and source from the commission:"
                 if known else "Known values: none were given.")
    for kv in known:
        label = labels.get(str(kv["source"]["file"]))
        where = f"[{label}]" if label else f"the supplied full text {Path(str(kv['source']['file'])).name}"
        bound = bound_of(kv)
        limit = (f" (a limit: FI checks that the quantity is {bound.replace('_', ' ')} this value, so give `measure` as "
                 "the quantity itself, and a criterion on this check uses its `error`)" if bound else "")
        lines.append(f"- name {kv['name']!r}: {_given(kv)}{limit}, for "
                     f"{kv['case']}; stated in {where} ({kv['source']['title']}): \"{kv['passage']}\"")
    if orders := ordered(data):
        lines.append("Ordered checks. A person ordered these checks of the code, and each must pass before any result is "
                     "reported. Give each one a check in `protocol.oracles` with this exact `name`, the study's `case` "
                     "and its `measure`; when an order names several settings, the `case` gives each parameter of "
                     "`grid` that differs between them the list of its values, or \"every\" for all of them, never words such "
                     "as \"all of them\". FI writes its kind, expected value, tolerance and "
                     "reason from the commission. Stronger checks may be added; none of these may be left out or loosened:")
        lines += [f"- name {kv['name']!r}: {_given(kv)}, for {kv['case']}; it follows from: {kv['passage']}" for kv in orders]
    of_known = {str(kv["source"]["file"]) for kv in known}
    if others := {raw: src for raw, src in sources_of(data).items() if raw not in of_known}:
        lines.append("Other sources the commission gives, with no known value to check (use and cite them where the study "
                     "rests on them or is compared with them):")
        for raw, src in others.items():
            lines.append(f"- {f'[{labels[raw]}] ' if labels.get(raw) else ''}{src['title']}")
    for key, head in (("success", "Counts as supported"), ("failure", "Counts as not supported")):
        lines += [f"{head}:", *(f"- {i['condition']} (checked by: {i['verify']})" for i in data.get(key) or [])]
    doubts = data.get("doubts") or []
    lines += ["Known doubts:" if doubts else "Known doubts: none.", *(f"- {d}" for d in doubts)]
    return "\n".join(lines)


def values_note(data: dict[str, Any]) -> str:
    """The commission's scope and conditions, after a short question that asks for a part of the plan: the values it fixes for a
    setting are to be listed as they are. Asked with the question alone, the plan's model made up a round list."""
    lines = [f"- {i['condition']}" for i in data.get("success") or []]
    return ("\n\nWhat the study's commission fixes. Where it gives the values of a setting, list exactly those, each one, "
            f"and no others:\nScope: {data.get('scope')}" + ("\nThe study must show:\n" + "\n".join(lines) if lines else ""))


def oracle_gaps(data: dict[str, Any], protocol: Any) -> list[str]:
    """plan.md audit notes: each known value no entry of ``protocol.oracles`` is named for (case and spaces aside), for
    which FI adds a check (``known_values.fill_checks``) when the plan has a protocol."""
    from core import oracle_check

    def fold(name: Any) -> str:
        return re.sub(r"\s+", " ", str(name or "")).strip().lower()

    from core import known_values

    have = {fold(o.get("name")) for o in oracle_check.declared(protocol if isinstance(protocol, dict) else None)}
    criteria = protocol.get("criteria") if isinstance(protocol, dict) else None
    _kept, left_out = known_values.limit_criteria(criteria, data) if isinstance(criteria, list) else ([], [])
    return [f"The criterion {name!r} sets a bar on the value of a check of a commission's limit, whose number is how "
            "far the quantity falls beyond the limit, so FI left it out" for name in left_out] + [
            f"The commission's {'ordered check' if kv.get('ordered') else 'known value'} {kv['name']!r} ({_given(kv)}) has no check "
            f"in this plan's draft: no entry of `protocol.oracles` is named {kv['name']!r}"
            + (", so FI added one from the commission "
               + ("(its reason; the plan gives it no case or measure, so it has no number FI can judge it by: it is set aside "
                  "and the paper says it was not run)." if kv.get("ordered") else
                  "(its number, tolerance and source; the plan gives it no case or measure).") if isinstance(protocol, dict) else ".")
            for kv in pinned(data) if fold(kv.get("name")) not in have]


def too_long_problem(fit: dict[str, Any] | None, said: str) -> str:
    """The sentence of a study handed back as too long, from what FI measured (``too_long_fit``)."""
    if isinstance(fit, dict) and fit.get("seconds_per_setting") is not None and fit.get("settings"):
        from core.run_estimate import SAFETY, plain_duration

        # One budget, the one the stop's own sentence names, with what FI takes off it said: its margin on its timing and
        # the time kept for its check at finer settings (core/run_checks.py ``_what_fits``).
        kept = float(fit.get("kept_s") or 0.0)
        about = "at least " if fit.get("at_least") else "about "
        said = ((f"the longest of the study's {int(fit['settings']):,} settings alone takes {about}"
                 f"{plain_duration(float(fit['one_setting_s']))} of the run, as FI measured it, too long for the "
                 if fit.get("one_setting_s") else
                 f"FI measured {about}{float(fit['seconds_per_setting']):g} s "
                 f"for each of the study's {int(fit['settings']):,} settings, and only "
                 f"{int(fit.get('settings_that_fit') or 0):,} of them fit the ") +
                f"{plain_duration(float(fit.get('limit_s') or 0))} allowed, with FI's margin of "
                f"{float(fit.get('margin') or SAFETY):g} times its timing"
                + (f" and {plain_duration(kept)} of it kept for FI's check of the best design at finer settings"
                   if kept > 0 else ""))
    # A commissioned grid is never cut by FI: its plan is asked to make it smaller first, and it stops here when that still
    # does not fit (core/run_checks.py ``_resize_commissioned``); a commissioned search is cut to its time and stops here
    # only when not even one design fits (``_run_up_to_the_limit``), so the sentence claims neither cut.
    return (f"the commissioned study cannot be done in the time allowed ({said or 'FI timed it as too long'}), "
            "so it is handed back")


def mismatch_reason(oracle: dict[str, Any], data: dict[str, Any]) -> str:
    """Why a check whose numbers disagree hands the study back, by where its expected value came from: the commission
    or a quoted source (a published value) gives ``known_value_mismatch``; the plan's own working ``plan_contradicts_sources``."""
    from core import oracle_check

    def fold(name: Any) -> str:
        return re.sub(r"\s+", " ", str(name or "")).strip().lower()

    given = {fold(kv.get("name")) for kv in pinned(data)}
    return ("known_value_mismatch" if oracle_check.kind_of(oracle) == "published_value" or fold(oracle.get("name")) in given
            else "plan_contradicts_sources")


def known_answer_problem(name: str, found: dict[str, Any], reason: str) -> str:
    """The sentence of a study handed back because a known-answer check's three numbers disagree
    (core/oracle_challenge.py::three_disagree), in a scientist's words."""
    n = found["numbers"]
    expected = "the commission's known value" if reason == "known_value_mismatch" else "the plan's expected value"
    return (f"the known-answer check {name!r} has three numbers that disagree beyond their own errors: FI's simulation "
            f"measured {n['simulation']['value']:.6g} (± {n['simulation']['error']:.2g}), FI's independent recomputation "
            f"gives {n['reference']['value']:.6g} (± {n['reference']['error']:.2g}) and {expected} is {n['plan']:.6g}; "
            "FI did not run the study, so it is handed back")


def write_return(quest_root: Path, reason: str, problem: str, evidence: Any, tried: list[str], **rest: Any) -> dict[str, Any]:
    """Write needs/STUCK.json for a study handed back, ``return_reason`` first, and return the record."""
    if reason not in RETURN_REASONS:
        raise ValueError(f"a study is handed back for one of {', '.join(RETURN_REASONS)}, not {reason!r}")
    rest = {k: v for k, v in rest.items() if k not in ("kind", "problem", "tried", "say", "evidence", "return_reason")}
    record = {"return_reason": reason, "kind": "returned", "evidence": evidence, "problem": problem, "tried": list(tried),
              "say": f"FI handed the study back: {problem}. No paper was written; the results are kept.",
              "at": rest.pop("at", time.time()), **rest}
    (Path(quest_root) / "needs").mkdir(parents=True, exist_ok=True)
    (Path(quest_root) / "needs" / "STUCK.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


# What `fi new` writes: every key a commission has, each with a line saying what goes there. Left as it is, `fi check`
# names every key still to fill in.
TEMPLATE = """\
# The study FI is asked to run, written by `fi new`. Fill in every key, then check the file:  fi check {name}
# FI runs the study as written here and never changes it; a study it cannot do is handed back with the reason.

# The research question, in one sentence.
question: ""

# A short phrase to call the study by; leave it out and the question is used.
# title: ""

# How the study gets its evidence: simulate (FI runs an experiment; the default), analyze_data (you put the data in
# the study's data/ folder) or review_literature (no experiment and no data: a review of the sources).
method: simulate

# What the study covers and what it leaves out: the cases, the ranges of the parameters, the methods compared.
scope: ""

# The most the study may use: hours for the whole study (the analysis and the paper included) and model calls.
limits:
  hours: 1
  model_calls: 60

# Values already known for a case of the study, each stated in a source whose full text you give. FI checks its own
# results against them. One block per value (remove the leading "# "):
# - name: ""          # a short name for the value
#   value: 0.0        # the number
#   tolerance: 0.0    # how far a result may be from it and still agree
#   bound: at_least   # only when the source gives a limit, not the value: at_least or at_most (else leave it out)
#   case: ""          # the situation it applies to: which form, which parameter values
#   passage: ""       # the sentence of the source that states the value, copied as it is written
#   source:
#     title: ""       # the source's title
#     file: ""        # its full text (.pdf, .md or .txt), relative to this file
#     doi: ""         # its DOI, when it has one (an arXiv paper: arXiv:<id>)
#     authors: []     # its authors, as the paper's References should print them
#     year: ""        # the year it appeared
known_values: []

# true when no value is known yet (the results then have no outside value to agree with).
no_known_values: false

# Checks of the code that must pass before any result is reported, each with the number it must give (a formula, a limit,
# an identity). FI keeps them in the plan as they are written here: none is left out or loosened. Optional; one block per
# check (remove the leading "# "):
# checks:
# - name: ""          # a short name for the check
#   case: ""          # the situation it is judged at: which form, which parameter values
#   cases: []         # only when it must hold at several settings: each one in words
#   expected: 0.0     # the number the code must give
#   tolerance: 0.0    # how far from it still passes (above 0)
#   why: ""           # the formula or source the number follows from, one line

# Other papers the study should read and may cite, with no value to check against: FI searches for none itself.
# One block per paper (remove the leading "# "); doi, authors and year as above:
# - title: ""
#   file: ""          # its full text (.pdf, .md or .txt), relative to this file; leave it out for a work you have no
#                     # text of (authors and year are then needed; FI looks it up, and leaves out one that no library
#                     # has a record of): the paper may name it for who introduced or studied what its title names,
#                     # never for a result, a number or a formula
sources: []

# What counts as the question answered yes, and how each is checked.
success:
  - condition: ""
    verify: ""

# What counts as the question answered no, and how each is checked.
failure:
  - condition: ""
    verify: ""

# What you already doubt about the study, one sentence each; [] when there is nothing.
doubts: []
"""

# The config `fi new` writes beside it: the commission gives the study, the config how FI runs it.
CONFIG_TEMPLATE = """\
# How FI runs the study in {commission}, written by `fi new`. Fill in the commission, then start:  fi --config {name}

commission: {commission}

# The model: provider.name (openai, gemini, claude_cli, codex_cli, gemini_cli, ollama or vscode_extension) and, if
# you like, provider.model.
provider:
  name: {provider}

output:
  output_dir: ./outputs
"""


def write_new(folder: Path, provider: str) -> tuple[Path, Path]:
    """``fi new``: a commission to fill in and the config that names it, in ``folder``; never over an existing file
    (``commission-2.yaml`` with ``study-2.yaml``, and so on). Returns (commission, config)."""
    n = 1
    while True:
        tail = "" if n == 1 else f"-{n}"
        commission, config = Path(folder) / f"commission{tail}.yaml", Path(folder) / f"study{tail}.yaml"
        if not (commission.exists() or config.exists()):
            break
        n += 1
    for path, text in ((commission, TEMPLATE.format(name=commission.name)),
                       (config, CONFIG_TEMPLATE.format(commission=commission.name, name=config.name, provider=provider))):
        with open(path, "x", encoding="utf-8", newline="\n") as fh:  # "x": never over a file that appeared meanwhile
            fh.write(text)
    return commission, config


def check(path: Path) -> tuple[bool, list[str]]:
    """``fi check <file>``: whether the commission can be used, and one plain sentence per rule it breaks (the rules
    FI runs before a study starts), or one saying it can be used. No model is asked."""
    path = Path(path)
    try:
        raw = read(path)
    except CommissionRefused:
        raw = {}
    topic = None
    if raw.get("commission") and "question" not in raw:  # a config that names its commission: that file is checked
        path, topic = locate(raw["commission"], path.resolve().parent), raw.get("topic")
    found = problems(path)
    if not found and (why := topic_problem(path, topic)) is not None:
        found = [why]
    if found:
        return False, [f"{p[:1].upper()}{p[1:]}." for p in found]
    sources = " and each passage is in its source" if (read(path).get("known_values") or []) else ""
    return True, [f"The commission {path} can be used: every key is there{sources}."]
