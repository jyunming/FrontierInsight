"""The plan of a study that looks for the best design, rather than measuring over settings chosen in advance.

A quest's design says what kind of study it is in ``study_type``:

* ``measure`` (the default): how a result changes, or which of fixed alternatives does better, over settings the plan
  chooses. The protocol has a ``grid``.
* ``find_best_design``: the design (the fin spacing and thickness, the truss cross-section, the controller gain) that
  makes one result as low or as high as possible, within limits. The protocol has an ``optimisation`` block instead of a
  ``grid``: what to minimise or maximise (``objective``), what may change and over what range (``design_variables``),
  what is held fixed (``fixed``), the limits the design must meet (``constraints``), the design to beat (``baseline``),
  the numerical settings the search uses and the finer ones the best design is checked at (``numerical_settings``), how
  many evaluations the search may spend (``evaluation_budget``), the search method (``search_method``), an optional coarse
  scan run first (``grid``), an optional threshold for "better" (``improvement_tolerance``) and an optional ``target``.

This module reads and checks that block, as :mod:`core.metric_spec` does for ``protocol.metrics``: lenient about form,
strict about the numbers. Nothing it returns adds a key the plan did not write (a block read back must hash as it was
written; the frozen protocol's hash depends on it): what FI does when a part is left out (the finer check settings, the
method, the threshold) is computed by the helpers below at the time it is used, and said in ``plan.md``.

It also decides, from the topic's words alone, whether the topic is clear about the kind of study (:func:`classify_topic`).

The search itself is not run here: the engine runs it (:mod:`core.optimise`). A plan of that kind never runs as a plain
sweep; one the engine cannot search (no block, no budget, one script, a cluster) stops before anything runs
(``core/engine.py::_stop_if_the_search_cannot_start``).
"""

from __future__ import annotations

import difflib
import itertools
import json
import math
import re
from typing import Any, Iterable

from . import answer_reading as _reading
from . import optimise_search as _optimise_search

STUDY_TYPES = {
    "measure": "measure how a result changes over settings chosen in advance",
    "find_best_design": "find the best design",
}
_STUDY_TYPE_WORDS = {
    "measure": "measure", "measurement": "measure", "sweep": "measure", "scan": "measure",
    "find_best_design": "find_best_design", "find best design": "find_best_design", "find the best design": "find_best_design",
    "best_design": "find_best_design", "best design": "find_best_design", "optimisation": "find_best_design",
    "optimization": "find_best_design", "optimise": "find_best_design", "optimize": "find_best_design",
}

DIRECTIONS = {"minimise": "minimise", "minimize": "minimise", "min": "minimise", "minimum": "minimise",
              "maximise": "maximise", "maximize": "maximise", "max": "maximise", "maximum": "maximise"}
KINDS = ("continuous", "integer", "choice")
BUILT_IN_METHODS = {
    "bounded_local": "a local search inside the ranges, from several starting points",
    "global_then_local": "a search over the whole range first, then a local search from the best point found",
    "exhaustive": "every combination is evaluated (only when the variables take few values)",
}


#: The fields of the search block that take exactly one value out of a closed list, each with that list (the validator's own
#: constants): ``(field as the request names it, the values)``. A request that asks for the block shows them
#: (:func:`closed_choices_note`), so the answer writes the bare value.
CLOSED_CHOICES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("search_method", (*BUILT_IN_METHODS, "scipy:<function>", "optuna:<sampler>")),
    ("objective.direction", tuple(dict.fromkeys(DIRECTIONS.values()))),
    ("design_variables[].kind", KINDS),
    ("improvement_tolerance.mode", ("absolute", "relative")),
)


def closed_values(field: str) -> tuple[str, ...]:
    """The values of a closed-choice field, read from :data:`CLOSED_CHOICES` when asked (so a value added to the table is
    both shown and accepted)."""
    return dict(CLOSED_CHOICES)[field]


def in_closed_choices(field: str, value: str) -> bool:
    """Whether ``value`` is one of the field's values in :data:`CLOSED_CHOICES`. A table entry written ``prefix:<what>`` stands
    for any ``prefix:`` followed by a name (a library function or sampler)."""
    for allowed in closed_values(field):
        if "<" in allowed:
            if re.fullmatch(re.escape(allowed.split(":", 1)[0]) + r":[A-Za-z][A-Za-z0-9_.-]*", value):
                return True
        elif value == allowed:
            return True
    return False


def choice_refusal(field: str, given: Any = None) -> str:
    """The reason a closed-choice field is refused, for every field of :data:`CLOSED_CHOICES`: the field as the request names
    it and the values it takes, quoted from the table (the one list the checks and the ask both read)."""
    values = dict(CLOSED_CHOICES)[field]
    seen = "" if given is None else f" (you wrote {' '.join(str(given).split())[:120]!r})"
    return f"{_P}.{field}` must be exactly one of {', '.join(values)}{seen}"


def closed_choices_note(parts: Any = ("optimisation",)) -> str:
    """For the closed-choice fields of the parts a request asks for, the values each takes and where an explanation goes
    (empty when the asked parts have none)."""
    if "optimisation" not in set(parts):
        return ""
    fields = "; ".join(f"`{name}` is one of {', '.join(values)}" for name, values in CLOSED_CHOICES)
    return (f"In the search block each of these fields takes exactly one of the values listed, written bare: {fields}. "
            "Write any explanation in your `simplifications` entry, never in these fields.")


# A method from a library the quest's environment may have: ``scipy:<function>`` or ``optuna:<sampler>``.
_LIBRARY_METHOD = re.compile(r"^(scipy|optuna):([A-Za-z][A-Za-z0-9_.-]*)$")
_LIMIT = re.compile(r"^\s*(<=|>=|<|>|≤|≥|=<|=>)\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")
_OPS = {"<=": "<=", "<": "<=", "≤": "<=", "=<": "<=", ">=": ">=", ">": ">=", "≥": ">=", "=>": ">="}
# Each level of the finer check must be at least this much finer than the one before it: a ratio near 1 makes the
# numerical error look small only because the two levels are almost the same (Roache's grid-convergence rule).
MIN_REFINEMENT = 1.1
# How many of the best designs the check recomputes at the finer settings, besides the baseline.
CHECK_CANDIDATES = 3
#: The fewest runs FI's check gives the search's best design again at the search's own settings (:func:`fresh_runs`).
FRESH_RUNS = 2
_P = "`protocol.optimisation"

#: An array design variable (a vector or an image of values the search changes): its largest size, and how many of its
#: elements the check nudges. 1024 elements is a 32 x 32 image: the plan, the records and every evaluation carry the whole
#: array, and the built-in searches need one evaluation per element just to start a local search, so a larger array is not
#: searched; a design with more freedom is described with the few numbers that shape it. The nudge probes the elements of an
#: array evenly spread (at most this many per array): two evaluations per element would otherwise be the whole check.
MAX_ARRAY_ELEMENTS = 1024
MAX_ARRAY_RANK = 3
PROBE_ELEMENTS = 32


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _whole(value: Any) -> bool:
    return _number(value) and float(value).is_integer()


def _text(value: Any) -> str:
    return " ".join(str(value).split()) if isinstance(value, (str, int, float)) and not isinstance(value, bool) else ""


# --- the kind of study ----------------------------------------------------------------------------------------------


def normalize_study_type(value: Any) -> tuple[str | None, str | None]:
    """``(canonical, None)`` for a ``study_type`` a plan wrote, else ``(None, why)``."""
    key = " ".join(str(value).strip().lower().replace("-", " ").split()) if isinstance(value, str) else ""
    canonical = _STUDY_TYPE_WORDS.get(key) or _STUDY_TYPE_WORDS.get(key.replace(" ", "_"))
    if canonical is None:
        return None, "`study_type` must be `measure` (how a result changes over chosen settings) or `find_best_design`"
    return canonical, None


def repair_study_type(design: Any) -> list[str]:
    """Put a model's draft ``study_type`` right in place (a draft, not a person's edit, which is refused instead): one that
    cannot be read is left out, and ``measure`` beside an ``optimisation`` block becomes ``find_best_design`` (the block
    asks for a search, and a search is never run as a sweep). A sentence per change."""
    if not isinstance(design, dict) or design.get("study_type") is None:
        return []
    canonical, _why = normalize_study_type(design["study_type"])
    if canonical is None:
        written = design.pop("study_type")
        return [f"the plan's `study_type` ({written!r}) was left out: it must be `measure` or `find_best_design`"]
    if canonical == "measure" and has_block(design):
        design["study_type"] = "find_best_design"
        return ["the draft said `study_type: measure` but wrote an `optimisation` block (a search for the best design); "
                "the plan says `find_best_design`. Set `study_type: measure` and give a `grid` if a measurement is meant."]
    return []


def has_block(design: Any) -> bool:
    protocol = design.get("protocol") if isinstance(design, dict) else None
    return isinstance(protocol, dict) and isinstance(protocol.get("optimisation"), dict)


def study_type_of(design: Any) -> str:
    """``find_best_design`` when the design says so or its protocol has an ``optimisation`` block (the safe reading: a
    block that asks for a search is never run as a sweep), else ``measure``."""
    if has_block(design):
        return "find_best_design"
    if isinstance(design, dict) and design.get("study_type") is not None:
        canonical, _why = normalize_study_type(design.get("study_type"))
        return canonical or "measure"
    return "measure"


# --- the block -----------------------------------------------------------------------------------------------------


def is_array(variable: Any) -> bool:
    """Whether a design variable is an array (it declares a ``shape``)."""
    return isinstance(variable, dict) and variable.get("shape") is not None


def shape_of(variable: dict[str, Any]) -> list[int]:
    """The declared shape of an array variable (validated by :func:`normalize`); ``[]`` for a scalar."""
    shape = variable.get("shape") if isinstance(variable, dict) else None
    return [int(n) for n in shape] if isinstance(shape, list) else []


def indices(shape: list[int]) -> list[tuple[int, ...]]:
    """Every index of an array of ``shape``, in row-major order."""
    return list(itertools.product(*[range(n) for n in shape]))


def element_count(variable: dict[str, Any]) -> int:
    """How many numbers a design variable holds: one for a scalar, the product of its shape for an array."""
    return math.prod(shape_of(variable)) if is_array(variable) else 1


def free_count(variable: dict[str, Any]) -> int:
    """How many of a design variable's numbers the search changes: an array's element whose ``low`` equals its ``high``
    is held at that one value (an element outside the region the design may use), not searched."""
    if not is_array(variable):
        return 1
    return sum(1 for index in indices(shape_of(variable))
               if bound_at(variable["low"], index) != bound_at(variable["high"], index))


def element_name(name: str, index: tuple[int, ...]) -> str:
    """How an element of an array variable is named in the records of a check: ``source[1,3]``."""
    return f"{name}[{','.join(str(i) for i in index)}]"


def bound_at(bound: Any, index: tuple[int, ...]) -> Any:
    """The ``low`` or ``high`` that applies to the element at ``index``: the number itself, or the entry of the list."""
    for i in index:
        if not isinstance(bound, list):
            break
        bound = bound[i]
    return bound


def _nested_problem(value: Any, shape: list[int], leaf: Any, path: str = "") -> str | None:
    """Why ``value`` is not a nested list of ``shape`` whose every entry satisfies ``leaf`` (a reason, or ``None``)."""
    if not shape:
        return None if leaf(value) else f"the entry{path} is not allowed ({value!r})"
    if not isinstance(value, list) or len(value) != shape[0]:
        size = len(value) if isinstance(value, list) else "a single value"
        return f"{('the entry' + path) if path else 'it'} must be a list of {shape[0]} (it is {size})"
    for i, item in enumerate(value):
        why = _nested_problem(item, shape[1:], leaf, f"{path}[{i}]")
        if why:
            return why
    return None


def kind_of(variable: dict[str, Any]) -> str:
    """A design variable's kind; ``continuous`` when the plan left it out (``choice`` when it lists ``values``)."""
    kind = str(variable.get("kind") or "").strip().lower()
    if kind:
        return kind
    return "choice" if isinstance(variable.get("values"), list) else "continuous"


#: A kind written as a sentence that says the variable is a set of values, not one number.
_ARRAY_WORDS = re.compile(
    r"\b(?:array|vector|matrix|tensor|pixels?|pixelated)\b|\b\d+\s*[x×]\s*\d+\b|\b(?:list|set|sequence|collection) of\b"
    r"|\bper[- ](?:pixel|element|cell|entry|sample)\b", re.IGNORECASE)

#: What to tell the plan's model when the search is asked to change a set of values: the search takes one number each.
SCALAR_NOTE = ("A plain design variable is ONE number per design variable (`continuous` or `integer`), or one of a list of "
               "`values` (`choice`). A set of values (a vector or an image, for example the pixels of a source) is an "
               "array variable: give its `shape` (a list of whole numbers such as [5, 5], at most "
               f"{MAX_ARRAY_ELEMENTS} elements), `kind` `continuous` or `integer`, `low` and `high` (one number for every "
               "element, or a list of the same shape), and write the baseline value as a list of the same shape. A `kind` "
               "that only describes an array is not read: declare the `shape`. A set of more than "
               f"{MAX_ARRAY_ELEMENTS} values is described with the few numbers that shape it.")


def read_kind(value: Any) -> tuple[str | None, str | None]:
    """``(kind, None)`` when ``value`` is one of :data:`KINDS` or a sentence that names exactly one of them and says
    nothing of a set of values; else ``(None, why)`` with the exact reason, which is what the plan's model is shown."""
    text = " ".join(str(value).split())
    shown = text if len(text) <= 160 else text[:160] + " ..."
    values = closed_values("design_variables[].kind")
    if text.lower() in values:
        return text.lower(), None
    named = [k for k in values if re.search(rf"\b{k}\b", text, re.IGNORECASE)]
    if _ARRAY_WORDS.search(text):
        return None, (f"`kind` is “{shown}”, which says the variable is an array of values; the search changes one "
                      "number per variable, so FI does not read it as `" + (named[0] if named else "continuous")
                      + "` (that would search a single number in place of the array). " + SCALAR_NOTE)
    if len(named) == 1:
        return named[0], None
    if not named:
        return None, f"`kind` is “{shown}”; it must be exactly one of {', '.join(values)}"
    return None, (f"`kind` is “{shown}”, which names more than one of {', '.join(values)}; "
                  "it must be exactly one of them")


def _variable(item: Any, index: int) -> tuple[dict[str, Any] | None, str | None]:
    where = f"{_P}.design_variables` entry {index}"
    if not isinstance(item, dict):
        return None, f"{where} is not a mapping (`name`, `low`, `high`, `kind`)"
    out = dict(item)
    name = _text(out.get("name"))
    if not name:
        return None, f"{where} has no `name` (the name the simulation reads it under)"
    out["name"] = name
    where = f"{_P}.design_variables` `{name}`"
    if out.get("shape") is not None:
        return _array_variable(out, where)
    if isinstance(out.get("low"), list) or isinstance(out.get("high"), list):
        return None, (f"{where}: `low` and `high` are lists, but the variable declares no `shape`; an array variable gives "
                      "its `shape` (a list of whole numbers such as [5, 5])")
    if out.get("kind") is not None:
        kind, kind_why = read_kind(out["kind"])
        if kind is None:
            return None, f"{where}: {kind_why}"
        if kind != str(out["kind"]).strip().lower():
            # A sentence that names one kind and says nothing of a set of values: the word is the kind, and the sentence stays.
            said = " ".join(str(out["kind"]).split())
            out["meaning"] = f"{out['meaning']} ({said})" if out.get("meaning") else said
        out["kind"] = kind
    kind = kind_of(out)
    for key in ("unit", "meaning"):
        if out.get(key) is not None and not isinstance(out[key], (str, int, float)):
            return None, f"{where}: `{key}` must be text"
    if kind == "choice":
        values = out.get("values")
        if not isinstance(values, list) or not values or not all(_number(v) or (isinstance(v, str) and v.strip())
                                                                  for v in values):
            return None, f"{where}: a `choice` lists the `values` it may take (numbers or names)"
        if len({str(v) for v in values}) != len(values):
            return None, f"{where}: a value is listed twice in `values`"
        return out, None
    low, high = out.get("low"), out.get("high")
    if not _number(low) or not _number(high):
        return None, f"{where}: `low` and `high` must be numbers (the range the search may use)"
    if low >= high:
        return None, f"{where}: `low` ({low}) must be below `high` ({high})"
    if kind == "integer" and not (_whole(low) and _whole(high)):
        return None, f"{where}: an `integer` variable has whole-number `low` and `high`"
    return out, None


def _array_variable(out: dict[str, Any], where: str) -> tuple[dict[str, Any] | None, str | None]:
    """An array design variable: ``shape``, ``kind`` (``continuous`` or ``integer``) and per-element ``low`` / ``high``."""
    shape = out["shape"]
    if (not isinstance(shape, list) or not 1 <= len(shape) <= MAX_ARRAY_RANK
            or not all(_whole(n) and n >= 1 for n in shape)):
        return None, (f"{where}: `shape` must be a list of 1 to {MAX_ARRAY_RANK} whole numbers of at least 1, such as "
                      f"[5, 5] (it is {shape!r})")
    shape = [int(n) for n in shape]
    total = math.prod(shape)
    if total > MAX_ARRAY_ELEMENTS:
        return None, (f"{where}: `shape` {shape} has {total} elements; at most {MAX_ARRAY_ELEMENTS} are searched. Describe "
                      "a larger set with the few numbers that shape it")
    out["shape"] = shape
    if out.get("values") is not None:
        return None, f"{where}: an array variable takes numbers in a range (`low`, `high`), not a list of `values`"
    if out.get("kind") is not None:
        kind, kind_why = read_kind(out["kind"])
        if kind is None:
            return None, f"{where}: {kind_why}"
        out["kind"] = kind
    kind = kind_of(out)
    if kind not in ("continuous", "integer"):
        return None, f"{where}: the elements of an array variable are `continuous` or `integer`, not `{kind}`"
    for key in ("unit", "meaning"):
        if out.get(key) is not None and not isinstance(out[key], (str, int, float)):
            return None, f"{where}: `{key}` must be text"
    for key in ("low", "high"):
        bound = out.get(key)
        if isinstance(bound, list):
            why = _nested_problem(bound, shape, _number)
        else:
            why = None if _number(bound) else "it must be a number or a list of numbers"
        if why:
            return None, f"{where}: `{key}` must be a number, or a list of numbers of shape {shape} ({why})"
    # An element whose `low` equals its `high` is held at that value (the design may not use it: a pixel outside the
    # region a source may fill, a node on a fixed edge); the search changes the others.
    for index in indices(shape):
        low, high = bound_at(out["low"], index), bound_at(out["high"], index)
        at = f" at {list(index)}" if len(indices(shape)) > 1 else ""
        if low > high:
            return None, f"{where}: `low` ({low}) must not be above `high` ({high}){at}"
        if kind == "integer" and not (_whole(low) and _whole(high)):
            return None, f"{where}: an `integer` variable has whole-number `low` and `high`{at}"
    if not free_count(out):
        return None, (f"{where}: every element has `low` equal to `high`, so there is nothing to search: a value that "
                      "does not change is a setting in `fixed`")
    return out, None


def array_problem(variable: dict[str, Any], value: Any) -> str | None:
    """Why ``value`` is not a value of the array variable (a list of its shape, every element inside its own range, whole
    numbers for an ``integer`` one), or ``None``."""
    shape = shape_of(variable)
    kind = kind_of(variable)
    why = _nested_problem(value, shape, _number)
    if why:
        return f"it must be a list of numbers of shape {shape} ({why})"
    for index in indices(shape):
        x = value
        for i in index:
            x = x[i]
        low, high = bound_at(variable["low"], index), bound_at(variable["high"], index)
        at = f" at {list(index)}" if len(shape) > 1 or shape[0] > 1 else ""
        if low == high and x != low:
            return (f"{x!r}{at} is not the value {_fmt(low)} this element is held at (its `low` equals its `high`): "
                    f"write {_fmt(low)} there")
        if not low <= x <= high:
            return f"{x!r}{at} is outside its range {_fmt(low)} to {_fmt(high)}"
        if kind == "integer" and not _whole(x):
            return f"{x!r}{at} is not a whole number"
    return None


def _inside(variable: dict[str, Any], value: Any) -> bool:
    if is_array(variable):
        return array_problem(variable, value) is None
    kind = kind_of(variable)
    if kind == "choice":
        return any(value == v for v in variable["values"])
    if not _number(value):
        return False
    if kind == "integer" and not _whole(value):
        return False
    return variable["low"] <= value <= variable["high"]


#: Keys a bound is written under instead of `limit`, and those of them that bound from below.
_LIMIT_OTHER_KEYS = ("max", "maximum", "min", "minimum", "<=", "<", ">=", ">", "upper", "lower")
_LIMIT_LOW_KEYS = {"min", "minimum", ">=", ">", "lower"}
#: A limit that puts another quantity (a name) where the number should be, such as "<= other_quantity".
_NAMES_A_QUANTITY = re.compile(r"^\s*(?:<=|>=|<|>|≤|≥|=<|=>)\s*[A-Za-z_]")


def _limit(value: Any) -> tuple[str, float] | None:
    match = _LIMIT.match(str(value)) if isinstance(value, str) else None
    if match is None:
        return None
    number = float(match.group(2))
    if not math.isfinite(number):
        return None  # "<= 1e999" would be written back as "<= inf", which cannot be read again
    return _OPS[match.group(1)], number


def _leaves(value: Any) -> list[Any]:
    return [x for item in value for x in _leaves(item)] if isinstance(value, list) else [value]


def _fmt(value: Any) -> str:
    if _number(value):
        return str(int(value)) if float(value).is_integer() and abs(value) < 1e15 else repr(float(value))
    if isinstance(value, list):
        leaves = _leaves(value)
        if len(leaves) > 16:  # a long array is shown by its first values and its size
            return "[" + ", ".join(_fmt(x) for x in leaves[:8]) + f", ... ({len(leaves)} values)]"
        return "[" + ", ".join(_fmt(x) for x in value) + "]"
    return str(value)


#: What a refused limit says about expressing a limit between two quantities. The format reads a limit as a bound and a
#: number on ONE quantity the simulation returns (:func:`core.optimise_search.judge` checks that returned number), so a
#: comparison of two quantities is written as a limit on one returned quantity that holds their difference.
LIMIT_BETWEEN_NOTE = ("A limit that compares one quantity with another is written as a limit on one quantity the "
                      "simulation returns: have the simulation return their difference as a quantity, and limit that, for "
                      "example `quantity` that difference and `limit` \">= 0\"")

#: What a refused numerical setting says about a value that is worked out from the design. The search runs the simulation
#: with the plain number given as ``search`` (and the finer values of ``check``).
SETTING_FROM_DESIGN_NOTE = ("a setting the simulation works out from the design (it depends on the design variables) is "
                            "computed inside the simulation, not listed here: this entry gives the plain number the "
                            "simulation uses or scales it by, or leave the entry out")


def _constraint_problems(item: Any, index: int) -> tuple[dict[str, Any] | None, list[str]]:
    """``(the constraint, [])`` or ``(None, every problem found in it)``."""
    where = f"{_P}.constraints` entry {index}"
    if not isinstance(item, dict):
        return None, [f"{where} is not a mapping (`quantity`, `limit`)"]
    out = dict(item)
    problems: list[str] = []
    quantity = _text(out.get("quantity"))
    if not quantity:
        problems.append(f"{where} has no `quantity` (the name the simulation returns it under)")
    out["quantity"] = quantity
    parsed = _limit(out.get("limit"))
    if parsed is None:
        here = f"{where}{f' (`{quantity}`)' if quantity else ''}"
        written = [(k, item[k]) for k in _LIMIT_OTHER_KEYS if k in item and item[k] is not None]
        if out.get("limit") is None and written:
            # The bound is written under another key (`max`, `min`, `<`): say how it is written, not that a limit is unreadable.
            key, value = written[0]
            number = _fmt(value) if _number(value) else "n"
            problems.append(f"{here} has no `limit`; you wrote `{key}`. Write it as `limit`: "
                            f"\"{'>=' if key in _LIMIT_LOW_KEYS else '<='} {number}\" (a bound and a number)")
        elif out.get("limit") is None:
            problems.append(f"{here} has no `limit`: write it like \"<= 120\" or \">= 3\" (a bound and a number)")
        else:
            problems.append(f"{here}: `limit` must read like \"<= 120\" or \">= 3\" (a bound and a number); "
                            f"{out.get('limit')!r} cannot be read."
                            + (f" {LIMIT_BETWEEN_NOTE}" if _NAMES_A_QUANTITY.match(str(out.get("limit"))) else ""))
    else:
        out["limit"] = f"{parsed[0]} {_fmt(parsed[1])}"  # a bound is inclusive: "< 120" is read as "<= 120"
    if out.get("unit") is not None and not isinstance(out["unit"], (str, int, float)):
        problems.append(f"{where}: `unit` must be text")
    return (None, problems) if problems else (out, [])


def _constraint(item: Any, index: int) -> tuple[dict[str, Any] | None, str | None]:
    out, problems = _constraint_problems(item, index)
    return out, (problems[0] if problems else None)


def _setting_problems(name: str, item: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """``(the setting, [])`` or ``(None, every problem found in it)``. The check against ``search`` is made only when both
    ``search`` and ``finer`` can be read."""
    out, found = _setting_faults(name, item)
    return out, [text for _part, text in found]


def _setting_faults(name: str, item: Any) -> tuple[dict[str, Any] | None, list[tuple[str | None, str]]]:
    """:func:`_setting_problems` with the key of the setting each problem is about (``check``, ``search``, ...; ``None``
    for the setting as a whole), so a repair can leave out only the finer check values when only they cannot be read."""
    where = f"{_P}.numerical_settings` `{name}`"
    if _number(item):
        item = {"search": item}
    if not isinstance(item, dict):
        return None, [(None, f"{where} must be a mapping with `search` (and `check`, the finer values)")]
    out = dict(item)
    problems: list[tuple[str | None, str]] = []
    search = out.get("search")
    search_ok = _number(search) and search > 0
    if not search_ok:
        problems.append(("search", f"{where}: `search` must be a positive number (the value the search uses); "
                                   f"{SETTING_FROM_DESIGN_NOTE}"))
    finer = str(out.get("finer") or "smaller").strip().lower()
    finer_ok = finer in ("smaller", "larger")
    if not finer_ok:
        problems.append(("finer", f"{where}: `finer` must be `smaller` (a mesh size, a time step) or `larger` (a count of "
                                  "elements)"))
    elif out.get("finer") is not None:
        out["finer"] = finer
    if out.get("unit") is not None and not isinstance(out["unit"], str):
        problems.append(("unit", f"{where}: `unit` must be text (the setting's unit, such as nm), or leave it out"))
    tolerance = out.get("tolerance")
    if tolerance is not None and not (_number(tolerance) and 0 < tolerance < 1):
        problems.append(("tolerance", f"{where}: `tolerance` must be a fraction between 0 and 1 (0.05 means a change of "
                                      "5% of the result's spread counts as converged), or leave it out"))
    check = out.get("check")
    if check is not None:
        levels = check if isinstance(check, list) else [check]
        if not levels or not all(_number(v) and v > 0 for v in levels):
            problems.append(("check", f"{where}: `check` must be one or more positive numbers (the finer values)"))
        elif search_ok and finer_ok:
            before = search
            for level in levels:
                ratio = before / level if finer == "smaller" else level / before
                if ratio < MIN_REFINEMENT:
                    problems.append(("check", f"{where}: the check value {_fmt(level)} is not finer than {_fmt(before)} "
                                              f"(each level must be at least {MIN_REFINEMENT} times "
                                              f"{'smaller' if finer == 'smaller' else 'larger'} than the one before it)"))
                    break
                before = level
            else:
                out["check"] = list(levels)
        else:
            out["check"] = list(levels)
    return (None, problems) if problems else (out, [])


def _setting(name: str, item: Any) -> tuple[dict[str, Any] | None, str | None]:
    out, problems = _setting_problems(name, item)
    return out, (problems[0] if problems else None)


def _whole_at_least_one(value: Any) -> bool:
    return _whole(value) and value >= 1


def _grid(grid: Any, variables: dict[str, dict[str, Any]], fixed: dict[str, Any] | None = None,
          unread: set[str] | None = None) -> list[str]:
    """The reasons of :func:`_grid_faults`."""
    return [f.reason for f in _grid_faults(grid, variables, fixed, unread)]


def _grid_faults(grid: Any, variables: dict[str, dict[str, Any]], fixed: dict[str, Any] | None = None,
                 unread: set[str] | None = None) -> list[_reading.Fault]:
    """The problems of the scan run before the search, one for each axis that has one (empty when it can be read): each
    axis is a design variable (its values inside its range) or a condition the plan holds fixed for the search
    (``fixed``; any values: the scan compares the study across them, and only the cells at the held value can start the
    search). ``unread``: names of design variables that could not be read; an axis with such a name is not judged here."""
    if not isinstance(grid, dict) or not grid:
        return [_reading.Fault(f"{BLOCK}.grid", "unreadable", f"{_P}.grid` (the scan run first) must map each design "
                               "variable, or each condition held fixed that is compared across settings, to the values it "
                               "takes", as_written=grid)]
    fixed = fixed or {}
    unread = unread or set()
    problems: list[_reading.Fault] = []
    for axis, values in grid.items():
        written = values
        values = values if isinstance(values, list) else [values]

        def add(reason: str, axis: Any = axis, written: Any = written, also: tuple[str, ...] = ()) -> None:
            problems.append(_reading.Fault(_reading.join(f"{BLOCK}.grid", str(axis)), "unreadable", reason,
                                           as_written=written, also=also))

        if str(axis) in variables:
            if is_array(variables[str(axis)]):
                add(f"{_P}.grid` `{axis}`: `{axis}` is an array variable; a scan axis takes single numbers, so "
                                "scan another setting (the search changes the array from its baseline)")
            elif not values or not all(_inside(variables[str(axis)], v) for v in values):
                add(f"{_P}.grid` `{axis}`: every value must lie inside that variable's range")
        elif str(axis) in unread:
            continue
        elif str(axis) in fixed:
            if not values or not all(isinstance(v, (str, int, float)) and not isinstance(v, bool) and
                                     (not isinstance(v, float) or math.isfinite(v)) for v in values):
                add(f"{_P}.grid` `{axis}`: give the settings to compare as a list of numbers or a list of names")
            elif len({isinstance(v, str) for v in values}) > 1:
                add(f"{_P}.grid` `{axis}`: the settings to compare are all numbers or all names, not a mix")
        else:
            near = _near_a_variable(str(axis), variables)
            typo = _near_a_number(str(axis), variables)
            held = (_reading.join(f"{BLOCK}.fixed", str(axis)),)
            if not _comparable(values):
                add(f"{_P}.grid` scans `{axis}` at values that are not all numbers or all names: give the settings to "
                    "compare as a list of numbers or a list of names")
            elif near and all(isinstance(v, str) for v in values):
                add(f"{_P}.grid` scans `{axis}`, which looks like a misspelling of the design variable "
                                f"`{near}`: write `{near}`, or rename the comparison so it is not mistaken for it")
            elif typo:
                add(f"{_P}.grid` scans `{axis}`, which looks like a misspelling of the design variable `{typo}`: write "
                    f"`{typo}`, or, when `{axis}` is another setting, also list it under `protocol.optimisation.fixed` with "
                    "the value the search holds it at", also=held)
            else:
                add(f"{_P}.grid` scans `{axis}`, which is neither a design variable nor a condition held "
                                f"fixed: to compare the study across `{axis}`, also list it under "
                                "`protocol.optimisation.fixed` with the value the search holds it at", also=held)
    return problems


def _comparable(values: Any) -> bool:
    """Whether a scan can compare the study across ``values``: a list of numbers, or of names, not a mix."""
    return isinstance(values, list) and bool(values) and (
        all(_number(v) for v in values) or all(isinstance(v, str) and bool(v.strip()) for v in values))


def middle(values: list[Any]) -> Any:
    """The value a search holds a compared setting at when the plan names none: the middle one of numbers (the upper of the
    two middle ones), the first of names (their order is the plan's own). Of 330 compared numbers whose held value stored
    plans wrote themselves, 210 were held at this one and 33 at the first listed."""
    return sorted(values)[len(values) // 2] if all(_number(v) for v in values) else str(values[0]).strip()


def _searched_at(settings: dict[str, Any], name: str) -> Any:
    """The value of the numerical setting ``name`` the search runs at (a plain number is that value)."""
    entry = next((v for k, v in settings.items() if str(k) == name), None)
    return entry.get("search") if isinstance(entry, dict) else entry


def _only_a_copy(name: str, value: Any, block: dict[str, Any]) -> bool:
    """Whether taking the setting ``name`` out of the scan, where it stands at the one ``value`` the search uses, loses nothing: no
    part of the scan (``sub_studies``) varies it, and wherever a part or a known design names it, it is at that value."""
    parts = [p for p in block.get("sub_studies") or [] if isinstance(p, dict)] if isinstance(block.get("sub_studies"), list) else []
    if any(isinstance(p.get("vary"), list) and name in [str(a).strip() for a in p["vary"]] for p in parts):
        return False
    known = block.get("known_designs")
    said = [p.get("hold") for p in parts] + [r.get("at") for r in (known if isinstance(known, list) else [known]) if isinstance(r, dict)]
    return all(values_listed([v]) == values_listed([value])
               for one in said if isinstance(one, dict) for k, v in one.items() if str(k) == name)


def _held_at(axis: str, values: list[Any], subs: Any) -> Any:
    """The value FI holds the compared setting ``axis`` at: for a number, the one a part of the scan holds it at
    (``sub_studies[].hold``, the plan's own word on it), else :func:`middle`."""
    for part in subs if isinstance(subs, list) and _number(values[0]) else []:
        hold = part.get("hold") if isinstance(part, dict) else None
        for name, value in hold.items() if isinstance(hold, dict) else []:
            if str(name) == axis and _number(value) and value in values:
                return value
    return middle(values)


def values_listed(lists: Iterable[Any]) -> set[str]:
    """Every value the ``lists`` hold (one value counts as a list of one), each as a word two equal values share (1 and 1.0)."""
    return {json.dumps(int(v) if isinstance(v, float) and v.is_integer() else v, default=str)
            for one in lists for v in (one if isinstance(one, list) else [one])}


def _near_a_variable(axis: str, variables: dict[str, dict[str, Any]]) -> str | None:
    """The design variable that takes names (a ``choice``) whose misspelling ``axis`` looks like (a close spelling, or one
    name inside the other), else ``None``: such an axis is not taken as an outer comparison; the plan is refused, so the
    typo is seen. A variable that takes numbers is never matched: names are never its values, so a named scan near its
    name (``source_family`` beside ``source_pixels``) is a comparison, not a typo of it."""
    names = [str(n) for n, v in (variables or {}).items() if isinstance(v, dict) and kind_of(v) == "choice"]
    a = axis.lower()
    close = difflib.get_close_matches(axis, names, n=1, cutoff=0.6)
    if close:
        return close[0]
    return next((n for n in names if len(n) >= 3 and len(a) >= 3 and (n.lower() in a or a in n.lower())), None)


def _near_a_number(axis: str, variables: dict[str, dict[str, Any]]) -> str | None:
    """The design variable that takes numbers whose misspelling ``axis`` looks like (nearly the same letters), else ``None``: FI
    does not hold such an axis on its own, since a typo of a design variable would become a condition of the study."""
    names = [str(n) for n, v in (variables or {}).items() if isinstance(v, dict) and kind_of(v) != "choice"]
    return next(iter(difflib.get_close_matches(axis, names, n=1, cutoff=0.85)), None)


#: Between two problems in the one reason :func:`normalize` gives. The first problem comes first, as it always did, so a
#: reader that looks at the start of the reason (a regular expression on its first words) still sees that one.
ALSO = "\nAnd also: "


def split_problems(why: str | None) -> list[str]:
    """The problems in a reason :func:`normalize` gave, one each (empty for no reason)."""
    return [p for p in (why or "").split(ALSO) if p]


def first_problem(why: str | None) -> str:
    """The first problem of a reason (``""`` for none): what a reader that acts on one problem at a time looks at."""
    found = split_problems(why)
    return found[0] if found else ""


def problems_of(block: Any) -> list[str]:
    """Every problem the optimisation block has, in the order the block is read (empty when it can be read)."""
    return _read(block)[1]


def normalize(block: Any) -> tuple[dict[str, Any] | None, str | None]:
    """``(block, None)`` when the optimisation block can be read and checked, else ``(None, why)``. ``why`` holds every
    problem found in one pass, the first as it has always been, the others after it (joined by :data:`ALSO`;
    :func:`split_problems` splits them). A part that cannot be read skips only the checks that need it."""
    out, problems = _read(block)
    return (out, None) if out is not None else (None, ALSO.join(problems))


def _read(block: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """``(the block read, [])`` or ``(None, every problem found)``, in the order the block is read."""
    out, faults = block_faults(block)
    return out, [f.reason for f in faults]


#: Where the block is in a protocol (each fault's path starts here).
BLOCK = "protocol.optimisation"
#: The parts a search cannot do without: when one cannot be read the search cannot start, and it is never dropped unsaid.
REQUIRED_PARTS = ("objective", "design_variables", "baseline", "constraints")


def _f(path: str, reason: str, kind: str = "unreadable", as_written: Any = None, **extra: Any) -> _reading.Fault:
    top = _reading.split(path)[2:3]
    required = bool(top and top[0] in REQUIRED_PARTS) and extra.pop("required", True)
    return _reading.Fault(path=path, kind=kind, reason=reason, as_written=as_written, required=required, **extra)


def _at(*steps: Any) -> str:
    path = BLOCK
    for step in steps:
        path = _reading.join(path, step)
    return path


def block_faults(block: Any) -> tuple[dict[str, Any] | None, list[_reading.Fault]]:
    """``(the block read, [])`` or ``(None, every fault found)``, in the order the block is read: each with the path of
    the part or entry it is about (``protocol.optimisation.constraints[2]``,
    ``protocol.optimisation.numerical_settings.mesh_size``), so a repair leaves out that one entry and nothing else."""
    problems: list[_reading.Fault] = []
    if not isinstance(block, dict):
        return None, [_reading.Fault(BLOCK, "form", f"{_P}` must be a mapping (`objective`, `design_variables`, `baseline`, ...)",
                                     as_written=block)]
    out: dict[str, Any] = dict(block)
    objective = out.get("objective")
    if not isinstance(objective, dict):
        problems.append(_f(_at("objective"), f"{_P}.objective` must say the `quantity` to minimise or maximise and its "
                                             "`direction`", as_written=objective))
    else:
        objective = dict(objective)
        if not _text(objective.get("quantity")):
            problems.append(_f(_at("objective", "quantity"), f"{_P}.objective` has no `quantity` (the name the simulation "
                                                             "returns it under)", "missing", block.get("objective")))
        else:
            objective["quantity"] = _text(objective["quantity"])
        word = str(objective.get("direction") or "").strip().lower()
        direction = DIRECTIONS.get(word, word)
        if direction not in closed_values("objective.direction"):
            problems.append(_f(_at("objective", "direction"), choice_refusal("objective.direction", objective.get("direction")),
                               "not_allowed", objective.get("direction"), allowed=closed_values("objective.direction")))
        else:
            objective["direction"] = direction
        for key in ("unit", "meaning"):
            if objective.get(key) is not None and not isinstance(objective[key], (str, int, float)):
                problems.append(_f(_at("objective", key), f"{_P}.objective.{key}` must be text", as_written=objective[key]))
        out["objective"] = objective

    items = out.get("design_variables")
    if isinstance(items, dict):
        items = [items]
    variables: dict[str, dict[str, Any]] = {}  # the design variables that were read
    named: dict[str, None] = {}  # the names of all design variables, read or not, in order
    names_known = True  # whether every design variable's name is known, so what is checked by name can be
    fixed_items: list[dict[str, Any]] = []
    if not isinstance(items, list) or not items:
        problems.append(_f(_at("design_variables"), f"{_P}.design_variables` must list what the search may change (each "
                                                    "with a `name` and a range)", "missing", out.get("design_variables")))
        names_known = False
    else:
        for index, item in enumerate(items, start=1):
            variable, why = _variable(item, index)
            if variable is None:
                problems.append(_f(_at("design_variables", index), why or f"{_P}.design_variables` entry {index} cannot be read",
                                   as_written=item))
                label = _text(item.get("name")) if isinstance(item, dict) else ""
                if label:
                    named.setdefault(label)
                else:
                    names_known = False
                continue
            if variable["name"] in named:
                first = next(x for x in items if isinstance(x, dict) and _text(x.get("name")) == variable["name"])
                alike = json.dumps(first, sort_keys=True, default=str) == json.dumps(item, sort_keys=True, default=str)
                problems.append(_f(_at("design_variables", index), f"{_P}.design_variables` names `{variable['name']}` twice",
                                   "duplicate" if alike else "conflict", item if alike else [first, item],
                                   required=False))
                continue
            variables[variable["name"]] = variable
            named.setdefault(variable["name"])
            fixed_items.append(variable)
        out["design_variables"] = fixed_items
    unread = set(named) - set(variables)  # the names of those that could not be read

    fixed = out.get("fixed")
    if fixed is not None:
        if not isinstance(fixed, dict):
            problems.append(_f(_at("fixed"), f"{_P}.fixed` must map each condition held fixed to its value", as_written=fixed))
        else:
            clash = sorted(set(map(str, fixed)) & set(named))
            if clash:
                held = next(v for k, v in fixed.items() if str(k) == clash[0])
                variable = next((v for v in (items or []) if isinstance(v, dict) and _text(v.get("name")) == clash[0]), None)
                problems.append(_f(_at("fixed", clash[0]), f"{_P}.fixed` holds `{clash[0]}` fixed, but it is also a design "
                                                           "variable the search may change", "conflict",
                                   {f"{BLOCK}.fixed": {clash[0]: held}, f"{BLOCK}.design_variables": variable}))
            # A condition the scan compares is held by the search at ONE of the values the scan compares: a list, or a value
            # the scan does not hold, is passed whole to every evaluation (a live plan held a scanned setting at its whole
            # list of values, and no scan row matched the search's held setting).
            scan = out.get("grid") if isinstance(out.get("grid"), dict) else {}
            for name, held in fixed.items():
                scanned = next((v for k, v in scan.items() if str(k) == str(name)), None)
                if not isinstance(scanned, list) or not scanned or not all(
                        isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in scanned):
                    continue

                def _key(v: Any) -> str:
                    return json.dumps(float(v) if _number(v) else v, default=str)

                if isinstance(held, (list, dict)) or _key(held) not in {_key(v) for v in scanned}:
                    problems.append(_f(_at("fixed", str(name)), f"{_P}.fixed` holds `{name}` at {json.dumps(held, default=str)}, but the "
                                                               f"scan compares `{name}` at {json.dumps(scanned, default=str)}: hold it at "
                                                               "one of those values (the one the search keeps)",
                                       as_written=held))

    baseline = out.get("baseline")
    if not isinstance(baseline, dict) or not isinstance(baseline.get("values"), dict):
        problems.append(_f(_at("baseline"), f"{_P}.baseline` must give the design to beat: `values` ({BASELINE_VALUES_RULE}) "
                                            "and `source` (where it comes from)", as_written=baseline))
    else:
        values = {_text(k): v for k, v in baseline["values"].items()}  # a name is read with its spaces collapsed
        out["baseline"] = {**baseline, "values": values}
        if names_known:
            missing = [name for name in named if name not in values]
            if missing:
                problems.append(_f(_at("baseline", "values", missing[0]), (
                    f"{_P}.baseline.values` has no value for `{missing[0]}` (the baseline gives every design variable)"),
                    "missing"))
            extra = [str(name) for name in values if str(name) not in named]
            if extra:
                problems.append(_f(_at("baseline", "values", extra[0]), (
                    f"{_P}.baseline.values` names `{extra[0]}`, which is not a design variable"), "not_allowed",
                    values[extra[0]], required=False))
        for name, variable in variables.items():
            if name not in values:
                continue
            if is_array(variable):
                why = array_problem(variable, values[name])
                if why:
                    problems.append(_f(_at("baseline", "values", name), f"{_P}.baseline.values` `{name}`: {why}",
                                       as_written=values[name]))
            elif not _inside(variable, values[name]):
                problems.append(_f(_at("baseline", "values", name), (
                    f"{_P}.baseline.values` `{name}` = {values[name]!r} is outside the range the search may use "
                    "(or not a value that variable takes)"), "not_allowed", values[name]))
        if baseline.get("source") is not None and not isinstance(baseline["source"], (str, int, float)):
            problems.append(_f(_at("baseline", "source"), f"{_P}.baseline.source` must be text", as_written=baseline["source"],
                               required=False))

    constraints = out.get("constraints")
    if constraints is not None:
        if isinstance(constraints, dict):
            constraints = [constraints]
        if not isinstance(constraints, list):
            problems.append(_f(_at("constraints"), f"{_P}.constraints` must be a list (each a `quantity` and a `limit` such "
                                                   "as \"<= 120\")", as_written=constraints))
        else:
            fixed_constraints = []
            for index, item in enumerate(constraints, start=1):
                constraint, found = _constraint_problems(item, index)
                if constraint is None:
                    problems.extend(_f(_at("constraints", index), one, as_written=item) for one in found)
                else:
                    fixed_constraints.append(constraint)
            out["constraints"] = fixed_constraints

    settings = out.get("numerical_settings")
    if settings is not None:
        if not isinstance(settings, dict):
            problems.append(_f(_at("numerical_settings"), f"{_P}.numerical_settings` must map each setting (a mesh size, a "
                                                          "time step) to its values", as_written=settings))
        else:
            fixed_settings: dict[str, Any] = {}
            for name, item in settings.items():
                setting, found = _setting_faults(str(name), item)
                if setting is None:
                    problems.extend(_f(_at("numerical_settings", str(name), *([part] if part else [])), one,
                                       as_written=item) for part, one in found)
                else:
                    fixed_settings[str(name)] = setting
            out["numerical_settings"] = fixed_settings

    budget = out.get("evaluation_budget")
    if budget is not None:
        if not isinstance(budget, dict):
            problems.append(_f(_at("evaluation_budget"), f"{_P}.evaluation_budget` must give `starts` and `per_start` "
                                                         "(whole numbers)", as_written=budget))
        else:
            for key in ("starts", "per_start"):
                if not _whole_at_least_one(budget.get(key)):
                    problems.append(_f(_at("evaluation_budget", key), f"{_P}.evaluation_budget.{key}` must be a whole "
                                                                      "number of at least 1", as_written=budget.get(key)))
            seconds = budget.get("seconds_per_evaluation")
            if seconds is not None and (not _number(seconds) or seconds <= 0):
                problems.append(_f(_at("evaluation_budget", "seconds_per_evaluation"), (
                    f"{_P}.evaluation_budget.seconds_per_evaluation` must be a positive number (an estimate)"),
                    as_written=seconds))
    for key in ("runs_per_evaluation", "check_runs"):
        if out.get(key) is not None and not _whole_at_least_one(out[key]):
            problems.append(_f(_at(key), f"{_P}.{key}` must be a whole number of at least 1", as_written=out[key]))

    method = out.get("search_method")
    if method is not None:
        word = str(method).strip() if isinstance(method, str) else ""
        if not in_closed_choices("search_method", word):
            problems.append(_f(_at("search_method"), choice_refusal("search_method", method), "not_allowed", method,
                               allowed=closed_values("search_method")))
        else:
            out["search_method"] = word

    tolerance = out.get("improvement_tolerance")
    if tolerance is not None:
        if isinstance(tolerance, dict):
            value, mode = tolerance.get("value"), str(tolerance.get("mode") or "absolute").strip().lower()
            if not _number(value) or value < 0:
                problems.append(_f(_at("improvement_tolerance", "value"), (
                    f"{_P}.improvement_tolerance.value` must be a number of at least 0"), as_written=value))
            if mode not in closed_values("improvement_tolerance.mode"):
                problems.append(_f(_at("improvement_tolerance", "mode"), choice_refusal("improvement_tolerance.mode",
                                                                                        tolerance.get("mode")),
                                   "not_allowed", tolerance.get("mode"), allowed=closed_values("improvement_tolerance.mode")))
            elif _number(value) and value >= 0:
                if mode == "relative" and value > 1:
                    problems.append(_f(_at("improvement_tolerance", "value"), (
                        f"{_P}.improvement_tolerance.value` is a fraction when `mode` is relative (0.05 means "
                        f"5%); {_fmt(value)} would mean more than 100%"), as_written=value))
                elif tolerance.get("mode") is not None:
                    out["improvement_tolerance"] = {**tolerance, "mode": mode}
        elif not _number(tolerance) or tolerance < 0:
            problems.append(_f(_at("improvement_tolerance"), (
                f"{_P}.improvement_tolerance` must be a number (how much better counts), or leave it out"),
                as_written=tolerance))

    target = out.get("target")
    if target is not None:
        value = target.get("value") if isinstance(target, dict) else target
        if not _number(value):
            problems.append(_f(_at("target"), (f"{_P}.target` must be a number (the value of the objective you hope to "
                                               "reach), or leave it out"), as_written=target))

    margin = out.get("constraint_margin")
    if margin is not None and (not _number(margin) or margin < 0):
        problems.append(_f(_at("constraint_margin"), f"{_P}.constraint_margin` must be a number of at least 0",
                           as_written=margin))

    grid = out.get("grid")
    grid_ok = True
    if isinstance(grid, dict) and isinstance(settings, dict):
        # A numerical setting written in the scan too, with the one value the search uses, is the same statement twice: the
        # copy in the scan goes. (All 53 such entries of the stored answers were so.)
        held_names = {str(k) for k in fixed} if isinstance(fixed, dict) else set()
        copies_of = {str(a) for a, v in grid.items() if str(a) in {str(k) for k in settings} - held_names - set(named)
                     and values_listed([v]) == values_listed([_searched_at(settings, str(a))])
                     and _only_a_copy(str(a), v, out)}
        if copies_of:
            grid = {a: v for a, v in grid.items() if str(a) not in copies_of}
            if isinstance(out.get("sub_studies"), list):
                out["sub_studies"] = _without_axes(out["sub_studies"], copies_of)
            if out.get("known_designs") is not None:  # (one design may stand there without its list)
                out["known_designs"] = [{**ref, "at": {k: v for k, v in ref["at"].items() if str(k) not in copies_of}}
                                        if isinstance(ref, dict) and isinstance(ref.get("at"), dict) else ref
                                        for ref in (out["known_designs"] if isinstance(out["known_designs"], list)
                                                    else [out["known_designs"]])]
            out["grid"] = grid
            if not grid:
                grid = None
                del out["grid"]
    fixed_written = fixed  # (what FI holds itself, below, is no second place the plan wrote a setting in)
    if isinstance(grid, dict) and names_known and (fixed is None or isinstance(fixed, dict)):
        # A setting the scan compares that is not a design variable is an outer comparison (a family, a mode, a level). The
        # plan need not also list it as held fixed: FI does (:func:`_held_at`). A plan that had to write it in both places
        # often did not, and a reader of one that did took the second place for a contradiction. FI searches every named
        # alternative on its own (core/optimise_search.py ``compare``), and a number where the study asks for it
        # (core/search_values.py).
        held = dict(fixed) if isinstance(fixed, dict) else {}
        numerical = {str(k) for k in settings} if isinstance(settings, dict) else set()
        for axis, values in grid.items():
            values = values if isinstance(values, list) else [values]
            if (str(axis) not in named and str(axis) not in {str(k) for k in held} and _comparable(values)
                    and not (_near_a_number(str(axis), variables) or str(axis) in numerical if _number(values[0])
                             else _near_a_variable(str(axis), variables))):
                held[str(axis)] = _held_at(str(axis), values, out.get("sub_studies"))
        if held and held != (fixed if isinstance(fixed, dict) else {}):
            out["fixed"] = fixed = held
    if grid is not None:
        if names_known or not (isinstance(grid, dict) and grid):
            # (a scan can be judged only against the design variables' names; without them only its form is)
            found = _grid_faults(grid, variables, {str(k): v for k, v in fixed.items()} if isinstance(fixed, dict) else None,
                                 unread)
            problems.extend(found)
            grid_ok = not found
        else:
            grid_ok = False
        if grid_ok:
            out["grid"] = {str(axis): (v if isinstance(v, list) else [v]) for axis, v in grid.items()}

    # What every evaluation goes through together (all the values in one run, as a measurement's `in_each_run`): the
    # objective of one design can be a result over all of them.
    if "in_each_run" in out and not out["in_each_run"]:  # `{}` or null: no evaluation compares anything inside it
        del out["in_each_run"]
    inside = out.get("in_each_run")
    inside_ok = True
    inside_read: dict[str, list[Any]] = {}  # the axes of `in_each_run` that could be read, whether or not all of them could
    if inside is not None:
        if not isinstance(inside, dict):
            problems.append(_f(_at("in_each_run"), f"{_P}.in_each_run` must map each setting every evaluation goes through "
                                                   "to its list of values", as_written=inside))
            inside_ok = False
        else:
            from . import plan as _plan

            read: dict[str, list[Any]] = {}
            grid_names = {str(k) for k in grid} if isinstance(grid, dict) else set()
            setting_names = {str(k) for k in settings} if isinstance(settings, dict) else set()
            held_names = {str(k) for k in fixed_written} if isinstance(fixed_written, dict) else set()
            for name, values in inside.items():
                where = _at("in_each_run", str(name))
                # Read as a measurement's `in_each_run` is: numbers, names or tuples, each value once.
                kept, why = _plan._grid_values(name, values, part="optimisation.in_each_run")
                if why:
                    problems.append(_f(where, why, as_written=values))
                    inside_ok = False
                    continue
                if len({json.dumps(float(v) if _number(v) else v, default=str) for v in kept or []}) < len(kept or []):
                    problems.append(_f(where, f"{_P}.in_each_run` `{name}` lists the same value twice: list every value one "
                                              "time", "duplicate", values))
                    inside_ok = False
                    continue
                if len(kept or []) < 2:
                    problems.append(_f(where, f"{_P}.in_each_run` `{name}` must list two or more values (one value is a "
                                              f"condition: put it under `{_P[1:]}.fixed`)", as_written=values))
                    inside_ok = False
                    continue
                if str(name) in named or str(name) in held_names or str(name) in grid_names or str(name) in setting_names:
                    # The reason says where else it stands and what is written there, and the request offers both ways out:
                    # its other copies taken out (every evaluation goes through the values), or this one (the scan compares
                    # them). Which one the study means is the plan's to say; the answer is used only when no value is lost
                    # (``Engine._keep_only_the_search``).
                    written_there = {"in_each_run": values}
                    places = []
                    for part, there in (("fixed", fixed_written), ("grid", grid)):
                        if isinstance(there, dict) and str(name) in {str(k) for k in there}:
                            written_there[part] = next(v for k, v in there.items() if str(k) == str(name))
                            places.append(f"{_P}.{part}` ({_reading.shown(written_there[part], 120)})")
                    copies = tuple(_at(part, str(name)) for part in written_there if part != "in_each_run")
                    if str(name) in named:
                        places.append(f"{_P}.design_variables`")
                    if str(name) in setting_names:
                        places.append(f"{_P}.numerical_settings`")
                    free = str(name) not in named and str(name) not in setting_names
                    everywhere = values_listed(written_there.values())
                    scan_has_all = "grid" in written_there and values_listed([written_there["grid"]]) == everywhere
                    problems.append(_f(where, f"{_P}.in_each_run` `{name}` also stands in {' and in '.join(places)}: every "
                                              "evaluation goes through all the values listed in `in_each_run`, so the setting "
                                              "cannot also be held, scanned or changed by the search", "conflict", written_there,
                                       also=((_at("grid", str(name)),) if not scan_has_all else ())
                                       + ((where,) if values_listed([values]) != everywhere else ()) if free else (),
                                       removable=free, copies=copies if free else ()))
                    inside_ok = False
                    continue
                read[str(name)] = list(kept or [])
            inside_read = read
            if inside_ok:
                out["in_each_run"] = read

    # The scan divided into parts, each varying only some of its settings, as a measurement's `sub_studies` divide its grid.
    # They are read against the scan and what every evaluation goes through, so they wait for both to be readable.
    subs = out.get("sub_studies")
    if subs is not None and (grid_ok and inside_ok or problems):
        from . import plan as _plan

        if grid_ok and inside_ok:
            sub_grid, sub_inside = out.get("grid"), out.get("in_each_run")
        else:
            # The scan or what every evaluation goes through has a problem, but the parts are read all the same, against
            # what could be read of them, so that one answer names the parts' problems beside theirs: only an axis that
            # cannot be read is left out (of the scan and of the parts that name it), the rest is judged as written.
            sub_grid, sub_inside = _readable_scan(grid), inside_read
            if isinstance(subs, list) and sub_grid:
                unreadable_axes = ({str(a) for a in grid} - set(sub_grid)) | (
                    {str(a) for a in inside} - set(inside_read) - set(sub_grid) if isinstance(inside, dict) else set())
                subs = _without_axes(subs, unreadable_axes)
        if grid_ok and inside_ok or sub_grid:  # (else nothing of the scan could be read: its own problems say so)
            fixed_subs, found = _plan.sub_study_faults(subs, sub_grid, sub_inside, where=BLOCK)
            if found:
                for fault in found:
                    one = fault.reason
                    for old, new in (("`protocol.sub_studies`", f"{_P}.sub_studies`"), ("`protocol.grid`", f"{_P}.grid`"),
                                     ("`protocol.in_each_run`", f"{_P}.in_each_run`")):
                        one = one.replace(old, new)
                    if not one.startswith(_P):  # the block's repair reads the part a message is about from its first words
                        one = f"{_P}.sub_studies`: {one}"
                    problems.append(_reading.Fault(fault.path, fault.kind, one, as_written=fault.as_written))
            elif grid_ok and inside_ok:
                out["sub_studies"] = fixed_subs

    # The designs the plan names for the search's best to be compared with (``known_designs``), read against the rest of
    # the block (its variables, ranges and the alternatives it compares), so only once the rest reads. One that cannot be
    # used is a fault of its own entry: a repair leaves that one out and keeps the rest of the block.
    if out.get("known_designs") is not None and not problems:
        written = out["known_designs"] if isinstance(out["known_designs"], list) else [out["known_designs"]]
        for ref in _optimise_search.reference_designs(out)[1]:
            if ref.get("baseline") or ref["why"].startswith("it names the same design"):
                continue  # the baseline's design, or one named twice: kept as written, evaluated once
            problems.append(_f(_at("known_designs", ref["index"]), f"{_P}.known_designs` entry {ref['index']}: "
                                                                   f"{ref['why']}", "not_allowed",
                               written[ref["index"] - 1] if ref["index"] <= len(written) else None))
    return (None, problems) if problems else (out, [])


def _readable_scan(grid: Any) -> dict[str, list[Any]]:
    """The axes of a scan that can be read, each as a list of values (an axis that cannot be read is not in it)."""
    from . import plan as _plan

    if not isinstance(grid, dict):
        return {}
    read: dict[str, list[Any]] = {}
    for axis, values in grid.items():
        kept, why = _plan._grid_values(axis, values if isinstance(values, list) else [values], part="optimisation.grid")
        if kept is not None and not why:
            read[str(axis)] = list(kept)
    return read


def _without_axes(subs: list[Any], axes: set[str]) -> list[Any]:
    """``subs`` with the settings in ``axes`` taken out of each part's ``vary`` and ``hold``; a part left varying nothing
    is dropped (what it varied could not be read)."""
    if not axes:
        return subs
    out: list[Any] = []
    for sub in subs:
        if not (isinstance(sub, dict) and isinstance(sub.get("vary"), list) and sub["vary"]):
            out.append(sub)
            continue
        vary = [a for a in sub["vary"] if not (isinstance(a, str) and a.strip() in axes)]
        if not vary:
            continue
        out.append({**sub, "vary": vary, **{key: {k: v for k, v in sub[key].items() if str(k) not in axes}
                                            for key in ("hold", "not_set") if isinstance(sub.get(key), dict)}})
    return out


def scan_size(block: dict[str, Any]) -> int:
    """How many designs the coarse scan runs (0 without one): every combination of its settings, or with
    ``sub_studies`` the settings of its parts together (a setting two parts share is run once). 0 for a block that cannot
    be read that far (the plan check says why)."""
    if not (isinstance(block.get("grid"), dict) and block["grid"]):
        return 0
    try:
        return int(_optimise_search.grid_size(_optimise_search.scan_grid(block)))
    except (KeyError, TypeError, ValueError):
        return 0


#: How :func:`repair` says that a part of the block was left out (the engine finds a left-out first scan by it).
LEFT_OUT_UNREAD = "was left out of the plan because it could not be read"
#: How FI's note says one setting of a search's first scan was left out (the rest of the scan kept): the plan step asks
#: for it back while the scan still lacks it (core/engine.py ``_scan_left_out``).
SCAN_SETTING_LEFT_OUT = "was left out of the scan (`protocol.optimisation.grid`) because it could not be read"


def scan_setting_left_out(note: str) -> str | None:
    """The setting a note of FI's says was left out of the first scan (:data:`SCAN_SETTING_LEFT_OUT`), else ``None``."""
    found = re.search(r"the setting `([^`]+)` " + re.escape(SCAN_SETTING_LEFT_OUT), note or "")
    return found.group(1) if found else None


def repair(block: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """A drafted block with each part that cannot be read left out, and a sentence per part saying so; ``(None, notes)``
    when what is left cannot drive a search (no objective, no design variable, or no usable baseline).

    Left out one at a time, each found by the path its fault names (:func:`read_block`): a design variable (held at its
    baseline value, under ``fixed``, when the baseline gives one; its coarse-scan axis with it), a constraint, a
    numerical setting, or an optional part. A ``check`` that is not finer than ``search`` is left out on its own: FI's
    fixed rule then gives the finer values, and the plan says so."""
    reading, notes, usable = _repair_block(block)
    return (reading.kept if usable else None), notes


def read_block(block: Any, base: Any = None) -> _reading.Reading:
    """``block`` (a search's ``protocol.optimisation``) read entry by entry: what is kept, each fault at its path (the
    parts a search cannot do without marked ``required``), and nothing else. A block whose objective, baseline or list of
    design variables cannot be read keeps its other parts in ``kept`` (as written, the faulted parts out), with the
    faults that stop the search; only a block that is not a mapping at all is ``nothing_read``. ``base`` is not used: a
    draft has no plan of its own to fall back on."""
    return _repair_block(block)[0]


def _held_at_baseline(out: dict[str, Any], name: str) -> Any:
    """The baseline's value of the design variable ``name``, or :data:`_reading._ABSENT` when the baseline gives none."""
    values = out.get("baseline", {}).get("values") if isinstance(out.get("baseline"), dict) else None
    if not isinstance(values, dict):
        return _reading._ABSENT
    return next((v for k, v in values.items() if _text(k) == name), _reading._ABSENT)


def _without_faults(block: dict[str, Any], faults: list[_reading.Fault]) -> dict[str, Any]:
    """``block`` with what each fault is about left out, and nothing else (what a search that cannot start still kept):
    the one entry of a list or a mapping when the fault names one, else the part."""
    out = dict(block)
    marked = object()
    for fault in faults:
        steps = _reading.split(fault.path)[2:]
        key = next((k for k in out if steps and str(k) == str(steps[0])), None)
        if key is None:
            continue
        part = out[key]
        if len(steps) > 1 and isinstance(steps[1], int) and isinstance(part, list) and 0 < steps[1] <= len(part):
            out[key] = part[:steps[1] - 1] + [marked] + part[steps[1]:]  # marked, so the others keep their numbers
        elif len(steps) > 1 and isinstance(part, dict) and str(steps[1]) in {str(k) for k in part}:
            out[key] = {k: v for k, v in part.items() if str(k) != str(steps[1])}
        else:
            del out[key]
    return {k: ([e for e in v if e is not marked] if isinstance(v, list) else v) for k, v in out.items()}


def _size(value: Any) -> int:
    """How many entries ``value`` holds at any depth (each round of a repair leaves out at least one)."""
    if isinstance(value, dict):
        return 1 + sum(_size(v) for v in value.values())
    if isinstance(value, list):
        return 1 + sum(_size(v) for v in value)
    return 1


def _repair_block(block: Any) -> tuple[_reading.Reading, list[str], bool]:
    """``(reading, notes, usable)``: the reading of :func:`read_block`, the sentences :func:`repair` gives, and whether
    what is kept can drive a search."""
    if not isinstance(block, dict):
        fault = _reading.Fault(BLOCK, "form", "the optimisation block (`protocol.optimisation`) was not a mapping",
                               as_written=block)
        return (_reading.Reading(kept=None, faults=[fault], nothing_read=True),
                ["the optimisation block (`protocol.optimisation`) was not a mapping and was left out"], False)
    out: dict[str, Any] = dict(block)
    notes: list[str] = []
    faults: list[_reading.Fault] = []
    # Where each entry of a list now read was in the answer, so a fault found after others were left out still names
    # the entry by the number it had as written.
    order = {key: list(range(1, len(out[key]) + 1)) if isinstance(out.get(key), list) else [1]
             for key in ("design_variables", "constraints", "sub_studies", "known_designs")}

    def placed(fault: _reading.Fault) -> _reading.Fault:
        steps = _reading.split(fault.path)
        if len(steps) > 3 and isinstance(steps[3], int) and str(steps[2]) in order \
                and 0 < steps[3] <= len(order[str(steps[2])]):
            path = _at(steps[2], order[str(steps[2])][steps[3] - 1], *steps[4:])
            return _reading.Fault(path, fault.kind, fault.reason, fault.allowed, fault.as_written, fault.required)
        return fault

    def stop(found: list[_reading.Fault], note: str) -> tuple[_reading.Reading, list[str], bool]:
        # A part the search cannot do without: every fault of the block is said, the rest of it is kept as written.
        said = faults + [placed(f) for f in found if placed(f) not in faults]
        return _reading.Reading(kept=_without_faults(out, found), faults=said), notes + [note], False

    entries = _size(out)
    for _ in range(64 + entries):  # each round leaves out one entry or part, so this many rounds always end it
        fixed, found = block_faults(out)
        if fixed is not None:
            return _reading.Reading(kept=fixed, faults=faults), notes, True
        # One fault at a time, the first in reading order: the block is read again after each part is left out, so a
        # later one (the scan's, say) is found the next time round.
        fault = found[0]
        why = fault.reason
        steps = _reading.split(fault.path)
        key = str(steps[2]) if len(steps) > 2 else ""
        entry = steps[3] if len(steps) > 3 else None
        written = ""  # the entry the fault is about, as written (found by its path, not again in the reason's words)
        if key in ("design_variables", "constraints") and isinstance(entry, int):
            items = out.get(key) if isinstance(out.get(key), list) else [out.get(key)]
            written = _reading.shown(items[entry - 1]) if 0 < entry <= len(items) else ""
        elif key in ("numerical_settings", "grid") and entry is not None and isinstance(out.get(key), dict):
            value = next((v for k, v in out[key].items() if str(k) == str(entry)), None)
            written = _reading.shown(value) if value is not None else ""
        shown = f"; the entry as written: {written}" if written and written != "null" else ""
        cannot = f"the optimisation block was left out because it cannot drive a search ({why}{shown})"
        if key in ("", "objective"):
            return stop(found, cannot)
        if key == "design_variables":
            items = out["design_variables"] if isinstance(out.get("design_variables"), list) else []
            drop = entry - 1 if isinstance(entry, int) else None
            if drop is None or not (0 <= drop < len(items)) or len(items) <= 1:
                return stop(found, cannot)
            gone = items[drop]
            name = _text(gone.get("name")) if isinstance(gone, dict) else ""
            if fault.kind in ("duplicate", "conflict"):
                out["design_variables"] = items[:drop] + items[drop + 1:]
                faults.append(placed(fault))
                order["design_variables"].pop(drop)
                notes.append(f"the design variable {name} was listed twice; the second entry was left out"
                             + ("" if fault.kind == "duplicate" else
                                f" (the two differ: {_reading.shown(fault.as_written, 300)})"))
                continue
            value = _held_at_baseline(out, name) if name else _reading._ABSENT
            if value is _reading._ABSENT:
                # The search cannot hold it at the design to beat, so it cannot leave it out either: it stops, as for an
                # objective that cannot be read.
                faults.append(placed(_reading.Fault(fault.path, fault.kind, why, as_written=gone, required=True)))
                return stop(found, cannot)
            out["design_variables"] = items[:drop] + items[drop + 1:]
            faults.append(placed(_reading.Fault(fault.path, fault.kind, why, as_written=gone, required=True)))
            order["design_variables"].pop(drop)
            out["baseline"] = {**out["baseline"], "values": {k: v for k, v in out["baseline"]["values"].items()
                                                             if _text(k) != name}}
            held = out.get("fixed") if isinstance(out.get("fixed"), dict) else {}
            out["fixed"] = {**held, name: value}
            if isinstance(out.get("grid"), dict):
                out["grid"] = {k: v for k, v in out["grid"].items() if str(k) != name} or None
                if out["grid"] is None:
                    del out["grid"]
            notes.append(f"a design variable ({name}) could not be read ({why}{shown}); the search holds it at its baseline "
                         f"value ({_reading.shown(value, 120)}, under `fixed`) and does not change it, and the best design "
                         f"is reported as found with {name} held there. Put it right in the plan if the search should "
                         "change it")
            continue
        if key == "fixed" and fault.kind == "conflict" and isinstance(out.get("fixed"), dict) and entry is not None:
            out["fixed"] = {k: v for k, v in out["fixed"].items() if str(k) != str(entry)}
            faults.append(fault)
            notes.append(f"{entry} is a design variable the search may change, so it is not held fixed; the other fixed "
                         f"conditions are kept (both as written: {_reading.shown(fault.as_written, 300)})")
            continue
        if key == "baseline":
            if fault.kind == "not_allowed" and not fault.required and entry == "values" and len(steps) > 4:
                extra = str(steps[4])
                out["baseline"] = {**out["baseline"], "values": {k: v for k, v in out["baseline"]["values"].items()
                                                                 if str(k) != extra}}
                faults.append(fault)
                notes.append(f"the baseline's value of `{extra}` was left out: it is not one of the design "
                             "variables (hold it fixed under `fixed` if the simulation needs it)")
                continue
            return stop(found, f"the optimisation block was left out because its baseline cannot be used ({why})")
        if key == "constraints" and isinstance(out.get("constraints"), list) and isinstance(entry, int):
            index = entry - 1
            if 0 <= index < len(out["constraints"]):
                gone = out["constraints"][index]
                label = _text(gone.get("quantity")) if isinstance(gone, dict) else ""
                out["constraints"] = out["constraints"][:index] + out["constraints"][index + 1:]
                faults.append(placed(fault))
                order["constraints"].pop(index)
                notes.append(f"the limit on {label or f'entry {index + 1}'} was left out of the optimisation because it "
                             f"could not be read ({why}); write it in the plan, or the search will not respect it")
                continue
        if key == "numerical_settings" and isinstance(out.get("numerical_settings"), dict) and entry is not None:
            name = str(entry)
            settings = dict(out["numerical_settings"])
            if name in settings:
                part = steps[4] if len(steps) > 4 else None
                if part == "check" and isinstance(settings[name], dict) and "check" in settings[name]:
                    settings[name] = {k: v for k, v in settings[name].items() if k != "check"}
                    notes.append(f"the finer check values of `{name}` were left out ({why}); FI's fixed rule gives them "
                                 "instead (half, then a quarter of the search value, or twice and four times for a count)")
                else:
                    del settings[name]
                    notes.append(f"the numerical setting `{name}` was left out of the optimisation because it could not "
                                 f"be read ({why}); write it in the plan if the check should refine it")
                faults.append(fault)
                out["numerical_settings"] = settings
                continue
        if key == "grid" and isinstance(out.get("grid"), dict) and len(out["grid"]) > 1 and entry is not None:
            # One setting of the scan that cannot be read is left out, not the scan and its parts with it: real plans lost
            # every setting they compared, and the parts that divide them, over one condition with no held value.
            name = str(entry)
            variables = {_text(v.get("name")) for v in out.get("design_variables") or [] if isinstance(v, dict)}
            # Only a compared condition: a design variable's own scan axis stays the whole scan's to rewrite, since the
            # search would otherwise scan without it and still change it.
            if name in {str(k) for k in out["grid"]} and name not in variables:
                out["grid"] = {k: v for k, v in out["grid"].items() if str(k) != name}
                if isinstance(out.get("sub_studies"), list):
                    kept_parts = []
                    kept_order = []
                    for place, sub in zip(order["sub_studies"], out["sub_studies"]):
                        if not isinstance(sub, dict):
                            kept_parts.append(sub)
                            kept_order.append(place)
                            continue
                        part = dict(sub)
                        if isinstance(sub.get("vary"), list):
                            part["vary"] = [v for v in sub["vary"] if str(v) != name]
                            if sub["vary"] and not part["vary"]:
                                continue  # a part that varied only that setting goes with it
                        for key in ("hold", "not_set"):
                            if isinstance(sub.get(key), dict):
                                part[key] = {k: v for k, v in sub[key].items() if str(k) != name}
                        kept_parts.append(part)
                        kept_order.append(place)
                    out["sub_studies"] = kept_parts
                    order["sub_studies"] = kept_order
                faults.append(fault)
                notes.append(f"the setting `{name}` {SCAN_SETTING_LEFT_OUT} ({why}{shown}); the other settings of the "
                             "scan are kept. Put it back, with what it needs, if the study should be compared across it")
                continue
        if key == "known_designs" and isinstance(entry, int):
            # One design the plan names that FI cannot use is left out alone; the search is compared with the others.
            items = out["known_designs"] if isinstance(out["known_designs"], list) else [out["known_designs"]]
            if 0 < entry <= len(items):
                where = placed(fault)
                faults.append(where)
                order["known_designs"].pop(entry - 1)
                kept = items[:entry - 1] + items[entry:]
                if kept:
                    out["known_designs"] = kept
                else:
                    del out["known_designs"]
                notes.append(f"a design the plan names for comparison ({_P}.known_designs` entry "
                             f"{where.path.rsplit('[', 1)[-1].rstrip(']')}) was left out: {why.split(': ', 1)[-1]}")
                continue
        if key == "sub_studies" and isinstance(out.get("sub_studies"), list):
            # One scan part that cannot be read is left out alone, read as the plan step reads a measurement's parts
            # (:func:`core.plan.readable_sub_studies`); the other parts stay, and the rule that every value of the scan is
            # run is still asked of them (when it fails, the next round leaves the list out as before).
            from . import plan as _plan_parts

            entries, entry_reasons = _plan_parts.readable_sub_studies(out["sub_studies"], out.get("grid"), out.get("in_each_run"))
            if entries and entry_reasons and len(entries) < len(out["sub_studies"]):
                faults.extend(placed(f) for f in found if _reading.split(f.path)[2:3] == ["sub_studies"])
                order["sub_studies"] = [n for n, e in zip(order["sub_studies"], out["sub_studies"]) if any(e is k for k in entries)]
                out["sub_studies"] = entries
                notes.extend(f"an entry of {_P}.sub_studies` {LEFT_OUT_UNREAD}: {reason.replace('`protocol.sub_studies`', _P + '.sub_studies`')}"
                             for reason in entry_reasons)
                continue
        if key in out:
            # each entry of the part that could not be read, at its own place; else the part itself
            entry_faults = [placed(f) for f in found if _reading.split(f.path)[2:3] == [key] and len(_reading.split(f.path)) > 3]
            del out[key]
            faults.extend(entry_faults or [_reading.Fault(_at(key), fault.kind, why, as_written=block.get(key),
                                                          required=fault.required)])
            notes.append(f"`protocol.optimisation.{key}` {LEFT_OUT_UNREAD} ({why}); it is not used")
            continue
        return stop(found, f"the optimisation block was left out because it could not be repaired ({why})")
    return stop([], "the optimisation block was left out because it could not be repaired")


# --- what FI does with what the plan left out ---------------------------------------------------------------------


def check_levels(setting: dict[str, Any]) -> tuple[list[float], str]:
    """``(the finer values the check uses, where they come from)``: the plan's ``check``, or FI's fixed rule (half, then a
    quarter of the search value; twice and four times for a setting where larger is finer)."""
    if isinstance(setting.get("check"), list) and setting["check"]:
        return list(setting["check"]), "plan"
    search = setting["search"]
    if str(setting.get("finer") or "smaller") == "larger":
        levels = [search * 2, search * 4]
    else:
        levels = [search / 2, search / 4]
    if _whole(search) and all(_whole(v) for v in levels):
        levels = [int(v) for v in levels]
    return levels, "rule"


def effective_method(block: dict[str, Any]) -> tuple[str, str]:
    """``(method, where it comes from)``: the plan's ``search_method``, or FI's choice (``exhaustive`` when every
    variable takes few values and all of them fit the budget, ``global_then_local`` with a coarse scan, else
    ``bounded_local``)."""
    method = block.get("search_method")
    if isinstance(method, str) and method:
        return method, "plan"
    variables = block.get("design_variables") or []
    if variables and all(kind_of(v) in ("integer", "choice") for v in variables):
        combos = 1
        for v in variables:
            if kind_of(v) == "choice":
                combos *= len(v["values"])
            elif is_array(v):
                for index in indices(shape_of(v)):
                    combos *= int(bound_at(v["high"], index) - bound_at(v["low"], index) + 1)
            else:
                combos *= int(v["high"] - v["low"] + 1)
        search, _scan = evaluations(block)
        if search is not None and combos <= search:
            return "exhaustive", "rule"
    if isinstance(block.get("grid"), dict) and block["grid"]:
        return "global_then_local", "rule"
    return "bounded_local", "rule"


def evaluations(block: dict[str, Any]) -> tuple[int | None, int]:
    """``(search evaluations the budget allows, or None when no budget is written; evaluations of the coarse scan)``. A
    study that compares named alternatives searches each one with the whole budget."""
    budget = block.get("evaluation_budget")
    search = int(budget["starts"]) * int(budget["per_start"]) if isinstance(budget, dict) else None
    if search is not None:
        search *= _optimise_search.level_count(block)  # one search for each named alternative the plan compares
    return search, scan_size(block)


def fresh_runs(check_runs: int) -> int:
    """How many runs FI's check gives the search's best design again at the search's own settings, on seeds the search
    never used, in a study with randomness (core/optimum_check.py): as many as the check's own runs, and never fewer
    than :data:`FRESH_RUNS` (one run shows no spread)."""
    return max(FRESH_RUNS, int(check_runs or 1))


def budget(block: dict[str, Any], *, random: bool = False) -> dict[str, Any]:
    """The evaluations a plan asks for, worked out when the plan is written (every number FI will count against):

    * ``scan``: the coarse scan's designs; ``search``: ``starts × per_start`` (a limit, not a target);
    * ``check`` (core/optimum_check.py, not taken from the search's budget): (the best ``min(3, starts)`` designs + the
      baseline + each design the plan names, ``references``) × the finer levels, plus two nudges of each variable that
      takes numbers (continuous or whole-numbered) around the best design; at most this many, fewer when a nudge would
      leave the range or starting points agree;
    * each times ``runs_per_evaluation`` / ``check_runs`` (by default as many as ``runs_per_evaluation``) for a study
      with randomness;
    * with ``random`` (the study's code draws random numbers: its entry is ``run_trial``, known once the code exists),
      ``check`` also counts the search's best design run again at the search's own settings (``fresh``,
      :func:`fresh_runs` runs);
    * ``seconds``: the search's time from the plan's own estimate per evaluation (the scan, the search and one evaluation
      of each design the plan names in each search), or ``None`` (not measured yet)."""
    search, scan = evaluations(block)
    budget_block = block.get("evaluation_budget") if isinstance(block.get("evaluation_budget"), dict) else {}
    starts = int(budget_block.get("starts") or 0)
    candidates = min(CHECK_CANDIDATES, starts) if starts else CHECK_CANDIDATES
    settings = block.get("numerical_settings") if isinstance(block.get("numerical_settings"), dict) else {}
    levels = max((len(check_levels(s if isinstance(s, dict) else {"search": s})[0]) for s in settings.values()),
                 default=0) or 1
    continuous = sum(min(PROBE_ELEMENTS, free_count(v)) for v in block.get("design_variables") or []
                     if kind_of(v) in ("continuous", "integer"))
    runs = int(block.get("runs_per_evaluation") or 1)
    check_runs = int(block.get("check_runs") or block.get("runs_per_evaluation") or 1)
    references = reference_count(block)
    fresh = fresh_runs(check_runs) if random else 0
    check = ((candidates + 1 + references) * levels + 2 * continuous) * check_runs + fresh
    seconds_each = budget_block.get("seconds_per_evaluation")
    # (each design the plan names is evaluated once in each search, outside its budget: counted in its time)
    searched = (search or 0) * runs + scan * runs + _optimise_search.named_count(block) * _optimise_search.level_count(block) * runs
    return {
        "scan": scan * runs, "search": search * runs if search is not None else None, "check": check,
        "starts": starts or None, "per_start": budget_block.get("per_start"), "candidates": candidates,
        **({"references": references} if references else {}),
        "levels": levels, "continuous": continuous, "runs_per_evaluation": runs, "check_runs": check_runs,
        **({"fresh": fresh} if random else {}),
        "seconds": searched * seconds_each if _number(seconds_each) and search is not None else None,
        "seconds_per_evaluation": seconds_each if _number(seconds_each) else None,
    }


def reference_count(block: dict[str, Any]) -> int:
    """How many designs the plan names that FI evaluates beside the search (``known_designs``,
    :func:`core.optimise_search.reference_designs`): each is checked at the finer levels beside the baseline."""
    if not isinstance(block, dict) or "known_designs" not in block:
        return 0
    try:
        return len(_optimise_search.reference_designs(block)[0])
    except (KeyError, TypeError, ValueError):
        return 0


def _named_entries(block: Any) -> list[Any]:
    entries = block.get("known_designs") if isinstance(block, dict) else None
    return [] if entries is None else entries if isinstance(entries, list) else [entries]


def hold_named_designs(old: Any, new: Any) -> tuple[list[Any], bool]:
    """``(entries, changed)``: the ``known_designs`` a rewrite of the search block made after FI's record was shown
    (``new``) may keep, against the block before it (``old``). The design may change, so an entry of ``old`` that no longer
    fits ``new`` (a design variable renamed or dropped, a range narrowed past it) goes; one that still fits stays exactly
    as it was, with its stated value, tolerance and alternative. An entry ``new`` adds is kept as a design to compare with,
    without a stated value, tolerance or alternative (a value written after the results were seen does not judge them).
    ``changed``: the entries differ from what ``new`` wrote."""
    written = _named_entries(new)
    kept: list[Any] = []
    for entry in _named_entries(old):
        try:
            fits = bool(_optimise_search.reference_designs({**new, "known_designs": [entry]})[0])
        except (KeyError, TypeError, ValueError, AttributeError):
            fits = False
        if fits:
            kept.append(entry)
    seen = [e.get("values") for e in kept if isinstance(e, dict)]
    for entry in written:
        if isinstance(entry, dict) and entry.get("values") not in seen:
            kept.append({k: v for k, v in entry.items() if k not in ("value", "tolerance", "at")})
    return kept, kept != written


def check_batches(block: dict[str, Any], *, random: bool = False) -> list[int]:
    """The designs of FI's check at finer settings, as the requests it makes (core/optimum_check.py): the baseline and the
    best designs at every finer level together, then every nudge of the best design together (at most this many). Each
    design is ``check_runs`` runs of the simulation; ``budget(block)["check"]`` counts the runs. With ``random``, last, the
    search's best design run again at the search's own settings: its :func:`fresh_runs` runs are one process that runs
    them one after another, so they are counted as requests of one design each (``check_runs`` runs a design, as many
    requests as that takes), never as designs side by side in one wave; priced at a finer level's cost, which is at
    least that of the search's settings."""
    count = budget(block, random=random)
    first = (count["candidates"] + 1 + count.get("references", 0)) * count["levels"]
    fresh = -(-int(count.get("fresh") or 0) // max(1, int(count["check_runs"])))
    return [n for n in (first, 2 * count["continuous"]) if n > 0] + [1] * fresh


def improvement_rule(block: dict[str, Any]) -> tuple[str, str]:
    """``(the rule for "better than the baseline", where it comes from)``."""
    unit = _text((block.get("objective") or {}).get("unit"))
    tolerance = block.get("improvement_tolerance")
    if isinstance(tolerance, dict) and _number(tolerance.get("value")):
        if str(tolerance.get("mode") or "absolute") == "relative":
            return f"better than the baseline by more than {_fmt(round(tolerance['value'] * 100, 6))}%", "plan"
        return f"better than the baseline by more than {_fmt(tolerance['value'])}{' ' + unit if unit else ''}", "plan"
    if _number(tolerance):
        return f"better than the baseline by more than {_fmt(tolerance)}{' ' + unit if unit else ''}", "plan"
    return "better than the baseline by more than the numerical error of the two designs", "rule"


def missing_parts(design: Any, limit_s: float | None = None) -> list[str]:
    """What a ``find_best_design`` design lacks before a search could start, in plain words (empty when nothing).
    ``limit_s``: the time one run may take (``execution.timeout_s``), for the coarse scan's time (:func:`scan_problem`)."""
    if study_type_of(design) != "find_best_design":
        return []
    if not has_block(design):
        return ["the plan asks for the best design but has no `optimisation` block (what to make as low or as high as "
                "possible, which settings may change and over what range, and the design to beat)"]
    block = design["protocol"]["optimisation"]
    out = []
    if not isinstance(block.get("evaluation_budget"), dict):
        out.append("no evaluation budget (`evaluation_budget`: how many starting points, and how many evaluations each)")
    if scan := scan_problem(design, limit_s):
        out.append(scan)
    return out


def scan_problem(design: Any, limit_s: float | None = None) -> str:
    """Why the coarse scan of a plan's search cannot run, in plain words with the plan's own arithmetic, or ``""`` when it
    fits (or the block cannot be read: that is another problem). The scan runs every setting of the grid (each axis times
    every other); it cannot run when it is more settings than FI lists (:data:`core.optimise_search.MAX_LISTED_SETTINGS`)
    or when the settings, at the plan's own time for one evaluation, take longer than one run may (``limit_s``). One run
    per setting is counted here (a deterministic simulation runs each setting once; whether it is one is known only when
    the code exists), so this is never stricter than the check at the run step, which times one real evaluation, counts
    the runs, and stays."""
    block, _why = normalize(design["protocol"]["optimisation"]) if has_block(design) else (None, None)
    if block is None or not (isinstance(block.get("grid"), dict) and block["grid"]):
        return ""
    try:
        scan = _optimise_search.scan_grid(block)
        axes = {k: v for k, v in scan.items() if len(v) > 1}
        total = int(_optimise_search.grid_size(scan))
    except (KeyError, TypeError, ValueError):
        return ""
    if total <= 1:
        return ""
    limit = _optimise_search.MAX_LISTED_SETTINGS
    seconds = (block.get("evaluation_budget") or {}).get("seconds_per_evaluation")
    needed = total * float(seconds) if _number(seconds) else None
    too_many = total > limit
    too_long = bool(limit_s and needed is not None and needed > limit_s)
    if not (too_many or too_long):
        return ""
    held = set(cell_of_names(block))
    listing = ", ".join(f"`{k}` {len(v)} value{'s' if len(v) != 1 else ''}"
                        + (" (a condition the plan holds fixed)" if k in held else "") for k, v in axes.items())
    if getattr(scan, "sub_studies", None):
        parts = ", ".join(f"`{name}` {n:,}" for name, n in _optimise_search.sub_study_sizes(scan))
        sentence = (f"the coarse scan cannot run: it is {total:,} settings, the settings of its parts "
                    f"(`protocol.optimisation.sub_studies`, each every combination of the settings it varies): {parts}")
    else:
        sentence = (f"the coarse scan cannot run: it is {total:,} settings, every combination of the {len(axes)} settings "
                    f"of `protocol.optimisation.grid` that have more than one value (each multiplies every other): {listing}")
    if too_many:
        sentence += f"; FI does not list or run more than {limit:,}"
    if too_long:
        sentence += (f"; at the plan's own {_fmt(float(seconds))} s for one evaluation"
                     + f" that is about {_span(needed)}, and one run may take {_span(limit_s)}"
                     if needed is not None and limit_s else "")
    return sentence


def _span(seconds: float) -> str:
    """A time in the unit a person reads it in."""
    if seconds >= 7200:
        return f"{_fmt(round(seconds / 3600, 1))} h"
    return f"{_fmt(round(seconds / 60, 1))} min" if seconds >= 120 else f"{_fmt(round(seconds))} s"


def cell_of_names(block: dict[str, Any]) -> list[str]:
    """The conditions a search holds fixed (``fixed``), by name."""
    fixed = block.get("fixed")
    return [str(k) for k in fixed] if isinstance(fixed, dict) else []


#: How a request to the plan's model says what the reader does with a compared setting the plan does not hold (:func:`_held_at`).
HELD_BY_FI = ("it needs no entry under `protocol.optimisation.fixed`: FI holds the search at the middle one of its numbers, or "
              "at the first of its names, unless the plan holds it there at another of its values")

#: What the reader requires of ``baseline.values``; the request to the plan's model and the reader's refusal both say it.
BASELINE_VALUES_RULE = ("a mapping from each design variable's name to its value, for example "
                        '{"<design variable name>": <its value>}; a variable that is an array has its list as that value')

#: The parts of a measurement a search for the best design keeps inside its own block, never beside it
#: (``core.plan.normalize_protocol`` refuses them at the top level of ``protocol``).
BLOCK_OWN_PARTS = ("grid", "sub_studies", "in_each_run", "numerical_settings")

#: The rule the reader applies to those parts; the reader's refusal and the request to the plan's model both say it.
SCAN_PARTS_RULE = ("a search for the best design keeps its coarse scan and the parts that divide it inside "
                   "`protocol.optimisation`: `protocol.optimisation.grid`, `.sub_studies`, `.in_each_run` and "
                   "`.numerical_settings`; the same names at the top level of `protocol` cannot stand beside it")

#: What a part of a divided scan holds (the same sentence the request about a scan that cannot run gives in its own words).
HOLD_RULE = ("Each `sub_studies` entry lists in `vary` the settings of the scan it crosses, and in `hold` a value (one it has "
             "in `protocol.optimisation.grid`) for every other setting of the scan that has more than one value.")


def scan_request(topic: str, problems: list[str], *, left_out: bool = False) -> str:
    """The request FI makes of the plan's model when the coarse scan of its search cannot run: the plan's own arithmetic
    (``problems``, from :func:`scan_problem`), the rule behind it, and what to rewrite. FI chooses nothing for the plan.
    ``left_out``: the scan could not be read and FI's reading left it out (``problems`` are FI's notes saying why); the
    search would start without it, and what it was to compare would not be run."""
    opening = ("This study is a search for the best design, and a part of it in the plan could not be read (its first scan, "
               "or what every evaluation goes through), so FI left it out: the search would start without it, and what that "
               "part was to compare would not be run."
               if left_out else
               "This study is a search for the best design, and the coarse scan in the plan cannot run as written, so the "
               "search would stop before it starts.")
    return (
        opening + " The topic: “" + " ".join(str(topic or "").split())[:600] + "”.\n"
        + ("What was left out, and why:\n" if left_out else "What cannot run:\n")
        + "\n".join(f"- {p}" for p in problems) + "\n\n"
        "How the scan counts:\n"
        "- Every setting in `protocol.optimisation.grid` multiplies every other one: the scan is every combination, "
        "unless `protocol.optimisation.sub_studies` divides it into parts (each with a `name`, the `vary` list of the "
        "settings it crosses, and `hold`: the value it keeps every other setting of the scan at); the scan is then the "
        "settings of its parts.\n"
        "- A condition the plan holds fixed (`fixed`) that is also in the scan is measured at each of its values, but only "
        "its held value can start the search, so it makes the scan larger without helping the search.\n"
        "- A setting that matters for only some of the settings compared (for example a parameter of just one of the "
        "alternatives) multiplies all the others when it is a setting of the scan: give it a part of its own.\n"
        "- A setting of the scan that is not a design variable is a condition: " + HELD_BY_FI + ".\n"
        + ("Write the part that was left out (`protocol.optimisation.grid` and `protocol.optimisation.sub_studies`, or "
           "`protocol.optimisation.in_each_run`) again so it can be read, with what the plan meant it to hold. "
           "`in_each_run` holds only what the objective is computed over (the cases one design is judged across at once), "
           "never a setting of the scan, a condition held fixed or a numerical setting. Keep everything else in the block "
           "as it is." if left_out else
           "Rewrite `protocol.optimisation.grid` (and `protocol.optimisation.sub_studies`) so the scan fits: parts that do "
           "not multiply one another, fewer settings, or fewer values for each. Keep everything else in the block as it is."))


#: The one plain request a person can make to turn a search for the best design into a measurement over the settings the
#: plan already lists (``--revise-plan``, the quest page's Plan box, ``@fi /plan``): the plan's model does the rewrite.
MEASURE_INSTEAD = "measure over the planned settings instead of searching"

_PLAIN_PARTS = {
    "objective": "what the search should make as low or as high as possible",
    "design_variables": "which settings the search may change, and over what range",
    "baseline": "the design to beat",
    "evaluation_budget": "how many designs the search may try",
}


def plain_gaps(design: Any, why: str | None = None, limit_s: float | None = None) -> list[str]:
    """What a search for the best design still lacks, in the words a scientist uses (no field names): the parts of the
    ``optimisation`` block that are absent, and the part ``why`` (the reading of the block, ``normalize``'s reason) names."""
    block = design["protocol"]["optimisation"] if has_block(design) else None
    gaps: list[str] = []
    if block is None:
        return list(_PLAIN_PARTS.values())
    objective = block.get("objective")
    if not (isinstance(objective, dict) and objective.get("quantity") and objective.get("direction")):
        gaps.append(_PLAIN_PARTS["objective"])
    if not (isinstance(block.get("design_variables"), list) and block["design_variables"]):
        gaps.append(_PLAIN_PARTS["design_variables"])
    if not (isinstance(block.get("baseline"), dict) and isinstance(block["baseline"].get("values"), dict)):
        gaps.append(_PLAIN_PARTS["baseline"])
    if not isinstance(block.get("evaluation_budget"), dict):
        gaps.append(_PLAIN_PARTS["evaluation_budget"])
    # every part the block's reading faults, by the path of each fault (not found again in the words of ``why``)
    for fault in (block_faults(block)[1] if why else []):
        steps = _reading.split(fault.path)
        plain = _PLAIN_PARTS.get(str(steps[2]) if len(steps) > 2 else "")
        if plain and plain not in gaps:
            gaps.append(plain)
    if scan_problem(design, limit_s):
        gaps.append("a first scan of the settings small enough to run")
    if why and not gaps:
        gaps.append("a part of the search description that could not be read")
    return gaps


#: What a limit of the search is; the plan's own directive and the request for the block both say it.
LIMIT_RULE = ("A limit is something the design itself must meet (its mass, its stress), and FI holds every evaluation of the "
              "search to it, at the search's own coarse settings. How precisely a number is computed (its standard error, "
              "its spread between starting points) is not a limit: no design could meet it while the search is coarse, and the "
              "search would look for the smallest error. Precision is set by the `check` values of `numerical_settings`.")


def ask_request(topic: str, problems: list[str], left_out: list[str] | None = None) -> str:
    """The request FI makes of the plan's model, in place of asking a person, when a search for the best design has no
    usable ``optimisation`` block: what is missing or unreadable (quoted), what each part means in one line, and that the
    goal is to be taken from the topic. The plan's model writes the block; nothing else changes."""
    parts = [
        "This study is a search for the best design, but the plan has no `protocol.optimisation` block FI can search "
        "with yet. Write it (set `study_type: find_best_design`), taking the goal from the topic: "
        f"“{' '.join(str(topic or '').split())[:600]}”.",
    ]
    if problems:
        parts.append("What is missing or cannot be read:\n" + "\n".join(f"- {p}" for p in problems))
    if left_out:
        parts.append("An earlier draft of the block was left out because:\n" + "\n".join(f"- {n}" for n in left_out))
    parts.append(
        "Each part of the block, in one line:\n"
        "- `objective`: the ONE result to improve: `quantity` (the name of the number the simulation returns), "
        "`direction` (`minimise` or `maximise`), and optionally `unit` and `meaning`. A second goal becomes a limit "
        "under `constraints` (each a `quantity` the simulation returns and a `limit` such as \"<= 120\"). " + LIMIT_RULE + "\n"
        "- `design_variables`: what the search may change: a list, each with `name`, `low` and `high` (the range it may "
        "use), optionally `unit` and `kind` (exactly one word: `continuous`, `integer`, or `choice` with `values`). A "
        "set of values (a vector or an image) is ONE variable with a `shape` such as [5, 5] (`low` and `high` a number, "
        "or a list of that shape; its baseline value a list of that shape).\n"
        "- `baseline`: the design to beat: `values` (" + BASELINE_VALUES_RULE + ", each inside its range) and `source` "
        "(where it comes from: the topic, or a source in the plan's list).\n"
        "- `evaluation_budget`: how many designs the search may try: `starts` (starting points) and `per_start` "
        "(evaluations from each), whole numbers.")
    if not any(SCALAR_NOTE in p for p in problems):
        parts.append(SCALAR_NOTE)
    parts.append("Write the block under `protocol` (as `protocol.optimisation`), not at the top level of the design block. "
                 "If the plan has a plain `protocol.grid`, remove it: a plan cannot hold both a sweep and a search (a "
                 "setting to compare goes in `protocol.optimisation.grid`: a design variable, or a condition; "
                 + HELD_BY_FI + "). "
                 "The rule FI applies: " + SCAN_PARTS_RULE + ". So the plan's own top-level `grid`, `sub_studies`, "
                 "`in_each_run` and `numerical_settings` are not kept beside the block (FI removes them): what they "
                 "compared is written again inside the block, where `sub_studies` entries vary settings of "
                 "`protocol.optimisation.grid`. " + HOLD_RULE + " The baseline's `values` is " + BASELINE_VALUES_RULE + ". "
                 "Change nothing else in the plan: not a check, a threshold, a tolerance or a criterion.")
    return "\n\n".join(parts)


# --- the section of plan.md ------------------------------------------------------------------------------------------

HEADING = "What is being optimised"


def _flat(text: Any) -> str:
    return " ".join(str(text if text is not None else "").replace("`", "'").split())


def _range(variable: dict[str, Any]) -> str:
    unit = _flat(variable.get("unit"))
    kind = kind_of(variable)
    if is_array(variable):
        shape = shape_of(variable)
        low, high = variable["low"], variable["high"]
        span = (f"{_fmt(low)} to {_fmt(high)}{' ' + unit if unit else ''}" if not isinstance(low, list)
                and not isinstance(high, list) else f"its own range for each element{' (' + unit + ')' if unit else ''}")
        held = element_count(variable) - free_count(variable)
        return (f"an array of shape {shape} ({element_count(variable)} numbers"
                + (f", {held} of them held at their one value" if held else "") + f"); each element {span}"
                + (" (whole numbers)" if kind == "integer" else ""))
    if kind == "choice":
        return "one of " + ", ".join(_flat(v) for v in variable["values"])
    span = f"{_fmt(variable['low'])} to {_fmt(variable['high'])}{' ' + unit if unit else ''}"
    return span + (" (whole numbers)" if kind == "integer" else "")


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def plan_lines(design: Any) -> list[str]:
    """The readable form of ``study_type`` and ``protocol.optimisation``, for ``plan.md`` above the design block. Nothing
    here is read back. Empty for a design that does not say what kind of study it is."""
    if not isinstance(design, dict):
        return []
    kind = study_type_of(design)
    if kind == "measure":
        if design.get("study_type") is None:
            return []
        return ["## What kind of study this is", "",
                "**A measurement** (`study_type: measure`): how the result changes over the settings in the protocol's "
                "grid. To look for the best design instead, set `study_type: find_best_design` and give an "
                "`optimisation` block in the design below.", ""]
    lines = [f"## {HEADING}", "",
             "> Shown from the design block below (`study_type` and `protocol.optimisation`) as it was when the plan was "
             "written; edit the block, not this section (after an edit, only the block counts). FI runs the search "
             "itself, within the budget below, and records every evaluation; the best design is found at the search's "
             "own numerical settings, then FI evaluates it and the baseline again at the finer check settings below, "
             "nudges it, and compares the starting points. A check that fails is reported as the result and limits the "
             "evidence level; it does not stop the quest.", "",
             "**Kind of study:** find the best design (`study_type: find_best_design`), not a measurement over "
             "settings chosen in advance.", ""]
    if not has_block(design):
        lines += ["- (the plan does not yet say what to make as low or as high as possible, which settings may change and "
                  "over what range, and the design to beat: FI asks the plan's model to write that before anything "
                  "runs. To measure over chosen settings instead, say so with the plan box: "
                  f"“{MEASURE_INSTEAD}”)", ""]
        return lines
    block = design["protocol"]["optimisation"]
    objective = block["objective"]
    unit = _flat(objective.get("unit"))
    meaning = _flat(objective.get("meaning"))
    goal = "as low as possible" if objective["direction"] == "minimise" else "as high as possible"
    lines += [f"**Goal:** make {_flat(objective['quantity'])}{f' ({meaning})' if meaning else ''} {goal}"
              f"{f', in {unit}' if unit else ''}.", ""]
    lines += ["**What the search may change:**", ""]
    lines += [f"- {_flat(v['name'])}: {_range(v)}" for v in block["design_variables"]]
    lines.append("")
    fixed = block.get("fixed")
    if isinstance(fixed, dict) and fixed:
        lines += ["**Held fixed:** " + "; ".join(f"{_flat(k)} = {_flat(_fmt(v))}" for k, v in fixed.items()), ""]
    constraints = block.get("constraints") or []
    if constraints:
        margin = block.get("constraint_margin")
        rows = "; ".join(f"{_flat(c['quantity'])} {c['limit'].replace('<=', '≤').replace('>=', '≥')}"
                         f"{' ' + _flat(c.get('unit')) if c.get('unit') else ''}" for c in constraints)
        lines += [f"**Limits every design must meet:** {rows}"
                  f"{f' (with a margin of {_fmt(margin)})' if _number(margin) and margin else ''}. A second goal is "
                  "written as one of these limits: there is one goal.", ""]
    else:
        lines += ["**Limits every design must meet:** none.", ""]
    baseline = block["baseline"]
    values = "; ".join(f"{_flat(k)} = {_flat(_fmt(v))}" for k, v in baseline["values"].items())
    source = _flat(baseline.get("source")) or "(not said: name where this design comes from)"
    lines += [f"**The design to beat (baseline):** {values}. From: {source}", ""]
    try:
        admitted, rejected = (_optimise_search.reference_designs(block) if "known_designs" in block else ([], []))
    except (KeyError, TypeError, ValueError):
        admitted, rejected = [], []
    if admitted or rejected:
        for ref in admitted:
            values = "; ".join(f"{_flat(k)} = {_flat(_fmt(v))}" for k, v in ref["design"].items())
            lines.append(f"**A design the plan names for comparison:** {values}. The plan's description: "
                         f"{_flat(ref['source']) or '(none)'}. FI evaluates it beside the search, outside its budget, and "
                         "states the best design found against it in FI's own numbers.")
        for ref in rejected:
            lines.append(f"**A design the plan names that FI does not use** (entry {ref['index']}): {_flat(ref['why'])}.")
        lines.append("")
    rule, where = improvement_rule(block)
    lines += [f"**When a design counts as better:** {rule}"
              f"{' (the plan sets this)' if where == 'plan' else ' (FI’s default: the plan sets no threshold)'}.", ""]
    target = block.get("target")
    value = target.get("value") if isinstance(target, dict) else target
    if _number(value):
        lines += [f"**Your own target:** {_fmt(value)}{' ' + unit if unit else ''}. The result says how close the best "
                  "design comes to it; it is not a condition for success.", ""]
    method, where = effective_method(block)
    library = _LIBRARY_METHOD.match(method)
    described = (BUILT_IN_METHODS.get(method) or
                 (f"the {library.group(2)} method of {library.group(1)}, used only when the quest's environment has "
                  f"{library.group(1)} (otherwise bounded_local); each of its steps starts the quest's Python again, so "
                  "a large budget takes noticeably longer than the evaluations alone" if library else method))
    lines += [f"**How the search runs:** {method}: {described}"
              f"{'' if where == 'plan' else ' (FI’s choice: the plan names no method)'}.", ""]
    grid = block.get("grid")
    if isinstance(grid, dict) and grid:
        axes = " × ".join(f"{_flat(k)} [{', '.join(_flat(_fmt(v)) for v in vals)}]" for k, vals in grid.items())
        lines += [f"**A coarse scan first:** {axes}; plotted, and its best point is where the search goes on from.", ""]
    settings = block.get("numerical_settings") if isinstance(block.get("numerical_settings"), dict) else {}
    if settings:
        lines += ["**Numerical settings (the search's, and the finer ones the best design and the baseline are "
                  "recomputed at, so an improvement that is only a numerical error does not count):**", ""]
        for name, setting in settings.items():
            levels, where = check_levels(setting)
            said = ("the plan's values" if where == "plan" else
                    "FI's fixed rule, because the plan gave none: "
                    + ("twice, then four times the search value" if str(setting.get("finer") or "smaller") == "larger"
                       else "half, then a quarter of the search value"))
            lines.append(f"- {_flat(name)}: the search uses {_fmt(setting['search'])}; the check uses "
                         f"{', then '.join(_fmt(v) for v in levels)} ({said})")
        lines.append("")
    else:
        lines += ["**Numerical settings:** none named. If the simulation has a mesh size, a time step or a tolerance, "
                  "name it under `numerical_settings`: otherwise the best design is only recomputed at the same "
                  "settings, which cannot tell a real improvement from a numerical error.", ""]
    dims = sum(free_count(v) for v in block["design_variables"] if kind_of(v) != "choice")
    per_start = (block.get("evaluation_budget") or {}).get("per_start") if isinstance(block.get("evaluation_budget"), dict) else None
    if (any(is_array(v) for v in block["design_variables"]) and _whole(per_start) and per_start < dims + 1
            and method in ("bounded_local", "global_then_local")):
        lines += [f"**A note on the size of the search:** the design has {dims} numbers to change, and a local search "
                  f"needs {dims + 1} evaluations just to start (one for each number, plus one); {int(per_start)} per "
                  "starting point is fewer, so each starting point may stop before it improves anything. A library method "
                  "(`scipy:` or `optuna:`) or a larger `per_start` fits an array of this size better.", ""]
    count = budget(block)
    lines += ["**How many evaluations (worked out now, before anything runs):**", ""]
    if count["scan"]:
        lines.append(f"- coarse scan: {count['scan']} evaluations")
    if count["search"] is None:
        lines.append("- search: no evaluation budget is written (`evaluation_budget`: `starts` and `per_start`); the "
                     "search cannot start without one")
    else:
        starts, per_start = int(count["starts"]), int(count["per_start"])
        runs = (f" × {count['runs_per_evaluation']} runs each = {count['search']} runs"
                if count["runs_per_evaluation"] > 1 else "")
        lines.append(f"- search: {starts} starting points × {per_start} = {starts * per_start} evaluations{runs}, "
                     "at most (a limit, not a target)")
    check_runs = f", × {count['check_runs']} fresh runs each" if count["check_runs"] > 1 else ""
    named = (f" + {count['references']} design{'s' if count['references'] != 1 else ''} the plan names"
             if count.get("references") else "")
    lines.append(f"- check: ({count['candidates']} best designs + the baseline{named}) × {count['levels']} finer "
                 f"level{'s' if count['levels'] != 1 else ''} + 2 × {count['continuous']} nudges around the best design"
                 f"{check_runs} = {count['check']} evaluations at most, at the finer settings (each costs more than a "
                 "search evaluation); not taken from the search's budget, and with its own time limit "
                 "(`execution.timeout_s`)")
    if count["seconds"] is not None:
        lines.append(f"- time: about {_duration(count['seconds'])} for the scan and the search "
                     f"({_fmt(count['seconds_per_evaluation'])} s per evaluation, the plan's own estimate; not measured "
                     "yet)")
    else:
        lines.append("- time per evaluation: not measured yet")
    lines.append("- the scan and the search stop at the run's time limit (`execution.timeout_s`), whatever is left of the "
                 "budget; the results say which came first")
    lines.append("")
    return lines


# --- the kind of study, from the topic's words and an earlier FI's recorded answer -------------------------------------------------------------------------------

# Words of looking for the best that are enough to ask the person (narrow: "maximum likelihood", "minimum spanning tree"
# or "best response" are not a search for a design) ...
_SEEK = re.compile(
    r"\b(optim(?:al|um|ums|a|i[sz]e[sd]?|i[sz]ing|i[sz]ation)|best(?!\s+(?:response|practice|practices|known|fit)\b)|"
    r"minimi[sz]e[sd]?|minimi[sz]ing|maximi[sz]e[sd]?|maximi[sz]ing)\b|"
    r"最佳|最優|最优|最適|最小化|最大化|優化|优化",
    re.IGNORECASE,
)
# ... and the broader set that is enough to tell the plan how to write a search, should it be one (the plan decides).
_SEEK_BROAD = re.compile(
    _SEEK.pattern + r"|\b(minimum|maximum|lowest|highest|smallest|largest|lightest|cheapest|fastest|coolest)\b|"
    r"最好|最低|最高|最輕|最轻",
    re.IGNORECASE,
)
_FIND = re.compile(
    r"\b(find|choose|select|design|pick|determine|identify)\b[^.?!]{0,80}\b(best|optimal|optimum|minimi[sz]e[sd]?|"
    r"maximi[sz]e[sd]?|minimi[sz]ing|maximi[sz]ing|lowest|highest|smallest|largest|lightest)\b|"
    r"\boptimi[sz]e\s+(the\s+)?\w+|(找出|找到|求出|設計出|设计出|選出|选出)[^。？?!！]{0,30}(最|極|极)|最佳化|最优化",
    re.IGNORECASE,
)
_MEASURE = re.compile(
    r"\b(how\s+(does|do|much|strongly)|effect\s+of|effects\s+of|influence\s+of|impact\s+of|depend(s|ence)?\s+on|"
    r"as\s+a\s+function\s+of|vary|varies|varying|sweep|scan|sensitivity|trade-?off|compare|comparison|versus|vs\.?)\b|"
    r"如何|怎麼|怎么|影響|影响|隨著|随着|變化|变化|比較|比较",
    re.IGNORECASE,
)


def classify_topic(topic: str) -> str:
    """``measure``, ``find_best_design``, or ``ambiguous``, from the topic's words alone.

    A topic with no word of looking for the best (best, optimal, minimise, lowest, 最佳 ...) is a measurement. One that asks
    to find, choose or design the best (or to optimise something) and has no word of measuring (how does, effect of, as a
    function of, compare ...) is a search for the best design. Anything else is ambiguous, and the person is asked."""
    text = topic or ""
    if _FIND.search(text) and not _MEASURE.search(text):
        return "find_best_design"
    if not _SEEK.search(text):
        return "measure"
    return "ambiguous"


def may_seek_best(topic: str) -> bool:
    """Whether the topic has any word of looking for the best (broader than :func:`classify_topic`'s): the plan prompt
    then carries the rules for writing a search for the best design. A topic with none of them is planned as before."""
    return classify_topic(topic) != "measure" or bool(_SEEK_BROAD.search(topic or ""))


LET_THE_PLAN_DECIDE = "let the plan decide"


def resolve_answer(value: Any) -> str | None:
    """The kind of study an answer recorded by an earlier FI names (``1``/``2``, or the words), or ``None`` (the plan
    decides). FI asks no such question now, so a new study's answer is always empty."""
    text = " ".join(str(value or "").strip().lower().split())
    if not text or text == LET_THE_PLAN_DECIDE:
        return None
    if re.search(r"(?<!\d)1(?!\d)", text) and re.search(r"(?<!\d)2(?!\d)", text):
        return None  # "1 or 2": no choice made
    if text in ("1", "(1)", "1.") or text.startswith("1 ") or text.startswith("(1)"):
        return "measure"
    if text in ("2", "(2)", "2.") or text.startswith("2 ") or text.startswith("(2)"):
        return "find_best_design"
    canonical, _why = normalize_study_type(text)
    if canonical:
        return canonical
    best = re.search(r"\b(best|optim|minimi|maximi)|最佳|最好|最優|最优", text)
    measure = re.search(r"\b(measure|how|change|sweep|scan)|量測|测量|變化|变化", text)
    if bool(best) == bool(measure):
        return None  # both, or neither: the plan decides rather than a guess
    return "find_best_design" if best else "measure"


def answer_label(value: Any) -> str:
    kind = resolve_answer(value)
    return STUDY_TYPES[kind] if kind else LET_THE_PLAN_DECIDE


def numbers(block: Any) -> list[tuple[float, str]]:
    """Every number the optimisation block fixes, with where it sits (for the check that the plan keeps the numbers the
    topic sets, :func:`core.protocol_check.plan_notes`)."""
    out: list[tuple[float, str]] = []
    if not isinstance(block, dict):
        return out
    for v in block.get("design_variables") or []:
        if isinstance(v, dict):
            for key in ("low", "high"):
                if _number(v.get(key)):
                    out.append((float(v[key]), f"range of {v.get('name')}"))
            for value in v.get("values") or [] if isinstance(v.get("values"), list) else []:
                if _number(value):
                    out.append((float(value), f"values of {v.get('name')}"))
    for name, value in (block.get("fixed") or {}).items() if isinstance(block.get("fixed"), dict) else []:
        if _number(value):
            out.append((float(value), f"fixed {name}"))
    for c in block.get("constraints") or [] if isinstance(block.get("constraints"), list) else []:
        parsed = _limit(c.get("limit")) if isinstance(c, dict) else None
        if parsed:
            out.append((parsed[1], f"limit on {c.get('quantity')}"))
    baseline = block.get("baseline")
    if isinstance(baseline, dict) and isinstance(baseline.get("values"), dict):
        for name, value in baseline["values"].items():
            if _number(value):
                out.append((float(value), f"baseline {name}"))
    budget_block = block.get("evaluation_budget")
    if isinstance(budget_block, dict):
        for key in ("starts", "per_start"):
            if _number(budget_block.get(key)):
                out.append((float(budget_block[key]), f"evaluation budget {key}"))
    target = block.get("target")
    value = target.get("value") if isinstance(target, dict) else target
    if _number(value):
        out.append((float(value), "target"))
    tolerance = block.get("improvement_tolerance")
    value = tolerance.get("value") if isinstance(tolerance, dict) else tolerance
    if _number(value):
        out.append((float(value), "improvement threshold"))
    for axis, values in (block.get("grid") or {}).items() if isinstance(block.get("grid"), dict) else []:
        for value in values if isinstance(values, list) else []:
            if _number(value):
                out.append((float(value), f"coarse scan {axis}"))
    return out
