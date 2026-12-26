"""What the topic asks for, read once from the topic text by a model other than the plan's, and held against the plan.

A plan can drift from the topic it was written for: a factor the topic says to compare is not among the settings the
experiment sweeps, a quantity it says to report is not measured, a formula it states in full is replaced by another the
code then implements. Each of these is invisible to every later check, which judges the plan and the code against the
plan. So at plan time (:meth:`core.engine.Engine._cover_the_topic_in_the_plan`):

1. ONE call (``agents/topic_requirements.md``, node ``oracle_review.topic``, so the model named for ``oracle_review``
   answers it) lists from the topic text alone: the factors to vary or compare (with the levels or range the topic states),
   the quantities to report, the formulas it states, the comparisons and the constraints, and which of them the question
   cannot be answered without. It is kept in ``.fi/topic_requirements.json``.
2. Each is looked for in the plan: a factor as a setting to sweep (``protocol.grid``) or a design variable of a search, with
   the stated levels or range covered; a quantity as a metric; a formula as an equation of the model. What a name match can
   settle is settled here; the rest (a different name, a formula written another way) goes to ONE more call
   (``agents/topic_cover.md``) that judges only those items.
3. What is missing goes back to the plan in one bounded request (the same one as the other missing parts of a plan).
   What is still missing after that stops the quest before anything runs when it is what the question is about, and is said
   in the paper when it is not.

This module holds the parts that need no model: reading the reply, matching, the plain sentences, merging an answer,
and the text the code-writing requests are shown (:func:`code_block`).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any


def _extreme(bound: Any, pick: Any) -> Any:
    """A design variable's ``low`` or ``high`` as one number: an array variable gives one per element, and the smallest low
    (the largest high) stands for the range it covers."""
    if not isinstance(bound, list):
        return bound
    leaves = [x for item in bound for x in ([_extreme(item, pick)] if isinstance(item, list) else [item])]
    leaves = [x for x in leaves if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return pick(leaves) if leaves else None

#: The file in ``.fi/`` that holds the requirements, and the one that holds how far they are met.
FILE = "topic_requirements.json"
COVERED_FILE = "topic_covered.json"
#: The call's node: ``oracle_review`` answers it (a dot name falls back to its first part).
NODE = "oracle_review.topic"
#: plan.md's section.
HEADING = "What the topic asks for"
#: The most chat calls the judgement of unresolved items may make in a quest.
MAX_JUDGE_CALLS = 4

_SECTIONS = ("factors", "quantities", "formulas")
_STOP_WORDS = frozenset({
    "a", "an", "the", "of", "by", "per", "and", "or", "in", "on", "for", "to", "at", "as", "with", "vs", "versus",
    "type", "types", "value", "values", "level", "levels", "parameter", "parameters", "setting", "settings", "factor",
    "factors", "number", "amount", "size", "nm", "mm", "um", "s", "ms", "hz", "unit", "units", "used", "use", "each",
    "every", "different", "which", "what", "how", "its", "their", "is", "are", "be", "from", "than", "across",
})
#: A sentence of the topic that says what the study should find or what a number should come out as is a result, not a
#: specification: it is not shown to a request that writes code.
_RESULT_MARKERS = re.compile(
    r"\b(expected (value|result|outcome|answer)s?|should (give|yield|equal|come out|reach|be (about|close|equal|near))|"
    r"known (answer|value|result)s?|reference (value|answer|result)s?|correct (answer|value|result)s?|ground[- ]truth|"
    r"is expected to (give|yield|be|reach|equal)|results? (should|must) (be|equal|match|agree))\b", re.IGNORECASE)


# ---------------------------------------------------------------------------------------------------------------------
# reading the extraction
# ---------------------------------------------------------------------------------------------------------------------

def _text(value: Any, limit: int = 300) -> str:
    return " ".join(str(value if value is not None else "").replace("`", "'").split())[:limit]


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    try:
        out = float(str(value).strip().replace(",", ""))
    except ValueError:
        return None
    return out if math.isfinite(out) else None


def _levels(value: Any) -> list[Any]:
    """The levels a topic states for a factor: numbers or names (not a mix), at most 40."""
    items = value if isinstance(value, list) else ([] if value in (None, "") else [value])
    numbers = [n for n in (_number(v) for v in items) if n is not None]
    if numbers and len(numbers) == len(items):
        return numbers[:40]
    names = [_text(v, 80) for v in items if _text(v, 80)]
    return names[:40]


def parse(obj: Any) -> dict[str, Any] | None:
    """The requirements from the reader's reply, strictly: ``None`` when the reply names no factor, quantity or formula
    and no comparison (nothing was read). Only these keys are kept; every text is one bounded line."""
    if not isinstance(obj, dict):
        return None
    factors: list[dict[str, Any]] = []
    for item in obj.get("factors") if isinstance(obj.get("factors"), list) else []:
        item = item if isinstance(item, dict) else {"name": item}
        name = _text(item.get("name"), 100)
        if not name:
            continue
        rng = [n for n in (_number(v) for v in (item.get("range") if isinstance(item.get("range"), list) else [])) if n is not None]
        factors.append({"name": name, "levels": _levels(item.get("levels")),
                        "range": sorted(rng[:2]) if len(rng) == 2 else [],
                        "stated": _text(item.get("stated")), "main": item.get("main") is True,
                        **({"compared": item["compared"]} if isinstance(item.get("compared"), bool) else {})})
    quantities: list[dict[str, Any]] = []
    for item in obj.get("quantities") if isinstance(obj.get("quantities"), list) else []:
        item = item if isinstance(item, dict) else {"name": item}
        name = _text(item.get("name"), 100)
        if name:
            quantities.append({"name": name, "stated": _text(item.get("stated")), "main": item.get("main") is True})
    formulas: list[dict[str, Any]] = []
    for item in obj.get("formulas") if isinstance(obj.get("formulas"), list) else []:
        item = item if isinstance(item, dict) else {"text": item}
        text = _text(item.get("text"), 400)
        if text:
            formulas.append({"name": _text(item.get("name"), 100) or text[:40], "text": text, "main": item.get("main") is True})
    comparisons = []
    for item in obj.get("comparisons") if isinstance(obj.get("comparisons"), list) else []:
        item = item if isinstance(item, dict) else {"what": item}
        what = _text(item.get("what"))
        if what:
            between = item.get("between") if isinstance(item.get("between"), list) else []
            comparisons.append({"what": what, "between": [_text(b, 80) for b in between if _text(b, 80)][:8]})
    constraints = [_text(c) for c in (obj.get("constraints") if isinstance(obj.get("constraints"), list) else []) if _text(c)]
    results = [_text(r, 200) for r in (obj.get("stated_results") if isinstance(obj.get("stated_results"), list) else [])
               if _text(r, 200)]
    searches: list[dict[str, Any]] = []
    for item in obj.get("searches") if isinstance(obj.get("searches"), list) else []:
        item = item if isinstance(item, dict) else {"what": item}
        what = _text(item.get("what"), 160)
        if what:
            searches.append({"name": what, "objective": _text(item.get("objective"), 200),
                             "stated": _text(item.get("stated")), "main": item.get("main") is True})
    if not (factors or quantities or formulas or comparisons or searches):
        return None
    files = code_files(obj)
    return {"factors": factors[:20], "quantities": quantities[:30], "formulas": formulas[:12],
            "comparisons": comparisons[:12], "constraints": constraints[:30], "stated_results": results[:20],
            "searches": searches[:8], **({"code_files": files} if files is not None else {})}


def searched(req: Any) -> list[dict[str, Any]]:
    """The designs the topic asks the study itself to search for (the reader's ``searches``: a design whose values the topic
    does not give, made as good as possible for a result), the ones the question cannot be answered without first. ``[]``
    for a reading without any (or one made before FI read them)."""
    items = [s for s in (req.get("searches") if isinstance(req, dict) else None) or [] if isinstance(s, dict) and s.get("name")]
    return sorted(items, key=lambda s: not s.get("main"))


def code_files(req: Any) -> int | None:
    """How many files of code the topic asks for (the reader's ``code_files``: a whole number, ``1`` for one script),
    or ``None`` when it does not say. Read from the reader's structured answer only, never from the topic's prose."""
    value = req.get("code_files") if isinstance(req, dict) else None
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value if isinstance(value, int) and 1 <= value <= 1000 else None


def is_empty(req: Any) -> bool:
    return not (isinstance(req, dict) and any(req.get(k) for k in (*_SECTIONS, "searches")))


# ---------------------------------------------------------------------------------------------------------------------
# the topic's own words, and what it compares
# ---------------------------------------------------------------------------------------------------------------------

def _sentences(topic: Any) -> list[str]:
    """The topic's sentences, each on one line as written (a line break or ``.``/``!``/``?`` and a space ends one)."""
    out: list[str] = []
    for line in str(topic or "").splitlines():
        for piece in re.split(r"(?<=[.!?])\s+", line.strip()):
            piece = " ".join(piece.split())
            if piece:
                out.append(piece)
    return out


def _squash(text: Any) -> str:
    return " ".join(str(text or "").lower().replace("`", "'").split())


def topic_sentence(topic: Any, stated: Any = "", text: Any = "", limit: int = 320) -> str:
    """The topic's own sentence for an item, word for word: the sentence that holds ``stated`` (the phrase the topic's
    reader copied), else, for an item the reader wrote in its own words (``text``: a constraint, a comparison), the one
    sentence that holds most of its words (at least two, and at least three in five of them). ``""`` when the topic has
    no such sentence: the item is then shown only as the reader wrote it."""
    sentences = _sentences(topic)
    if not sentences:
        return ""
    want = _squash(stated)
    if len(want) >= 3:
        for sentence in sentences:
            if want in _squash(sentence):
                return sentence[:limit]
        # A phrase that runs over two sentences of the topic: the first one it starts in.
        joined = _squash(" ".join(sentences))
        if want in joined:
            head = want[:40]
            for sentence in sentences:
                if head and head in _squash(sentence):
                    return sentence[:limit]
    words = _tokens(text)
    if len(words) >= 2:
        best, best_share = "", 0.0
        for sentence in sentences:
            share = len(words & _tokens(sentence)) / len(words)
            if share > best_share:
                best, best_share = sentence, share
        if best_share >= 0.6:
            return best[:limit]
    return ""


def carries_result(text: Any, req: Any = None) -> bool:
    """Whether ``text`` states a result: a sentence such as "the expected value is ..." or one that holds a result the
    topic's reader listed (``stated_results``). Such a sentence is never quoted to the plan or in plan.md."""
    text = str(text or "")
    if not text.strip():
        return False
    if _RESULT_MARKERS.search(text):
        return True
    squashed = _squash(text)
    for result in (req.get("stated_results") if isinstance(req, dict) else None) or []:
        said = result.get("stated") or result.get("text") if isinstance(result, dict) else result
        said = _squash(said)
        if len(said) >= 3 and said in squashed:
            return True
    return False


def quotable(topic: Any, req: Any, stated: Any = "", text: Any = "") -> str:
    """What may be quoted for an item: the topic's own sentence (:func:`topic_sentence`), else the reader's copied phrase,
    and ``""`` when that sentence or phrase states a result (:func:`carries_result`)."""
    sentence = topic_sentence(topic, stated, text)
    if sentence:
        return "" if carries_result(sentence, req) else sentence
    phrase = " ".join(str(stated or "").split())[:320]
    return "" if not phrase or carries_result(phrase, req) else phrase


def compared_axes(req: Any, design: Any, protocol: Any = None) -> dict[str, str]:
    """``{setting of the plan: the topic's factor}`` for each factor the topic compares (:func:`compared`), placed as the
    plan check places it: a setting whose name matches the factor's words, or the setting the plan's own topic map
    (``protocol.topic_map``) gives for it."""
    if not isinstance(req, dict):
        return {}
    plan = view(design, protocol)
    entries = [m for m in plan.get("topic_map") or [] if isinstance(m, dict)]
    out: dict[str, str] = {}
    for factor in req.get("factors") or []:
        if not isinstance(factor, dict) or not factor.get("name") or not compared(req, factor):
            continue
        wanted = _tokens(factor["name"])
        for axis in plan["axes"]:
            if wanted and _tokens(axis) and (_tokens(axis) <= wanted or wanted <= _tokens(axis)):
                out.setdefault(str(axis), str(factor["name"]))
        keys = _map_keys(req, "factors", factor)
        for entry in entries:
            by = str(entry.get("by") or "")
            if _name_key(entry.get("item")) in keys and by.startswith("setting:"):
                out.setdefault(by.split(":", 1)[1].strip(), str(factor["name"]))
    return out


def compared(req: Any, factor: Any) -> bool:
    """Whether the topic compares results across the values of ``factor`` (so each value is a setting the study runs on
    its own, or every value is compared inside each run), and not only uses them: five values fitted together in each run,
    a range every run samples. The reader's own answer (``compared``) when it gave one. A reading made before the reader was
    asked that: ``True`` when the topic states the factor's levels or range (values to cover, as before), and otherwise,
    when the reader listed the topic's comparisons, whether one of them names the factor; ``True`` when it listed none."""
    if not isinstance(factor, dict):
        return True
    if isinstance(factor.get("compared"), bool):
        return factor["compared"]
    if factor.get("levels") or factor.get("range"):
        return True
    comparisons = [c for c in (req.get("comparisons") if isinstance(req, dict) else None) or []
                   if isinstance(c, dict) and c.get("between")]
    if not comparisons:
        return True
    name = _tokens(factor.get("name"))
    for comparison in comparisons:
        for entry in comparison.get("between") or []:
            words = _tokens(entry)
            if words and name and (words <= name or name <= words):
                return True
    return False


# ---------------------------------------------------------------------------------------------------------------------
# the plan as it can be searched
# ---------------------------------------------------------------------------------------------------------------------

def _tokens(text: Any) -> set[str]:
    """Words of a name, lower case, without filler and with a plural's ``s`` taken off."""
    out: set[str] = set()
    for word in re.split(r"[^0-9a-zA-Z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))):
        word = word.lower()
        if not word or word in _STOP_WORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        out.add(word)
    return out


def view(design: Any, protocol: Any = None) -> dict[str, Any]:
    """What the plan can be searched for: ``axes`` ({name: values}, from ``protocol.grid``, what each run compares inside
    it: ``protocol.in_each_run``, a search's design variables and the settings its own scan compares:
    ``protocol.optimisation.grid``),
    ``metrics`` ([(id, text)]), ``equations`` ([{id, formula, source}]) and ``assumptions`` (text). ``protocol`` is the one
    that runs when it differs from the design's own (the frozen one)."""
    design = design if isinstance(design, dict) else {}
    if not isinstance(protocol, dict):
        protocol = design.get("protocol") if isinstance(design.get("protocol"), dict) else {}
    axes: dict[str, list[Any]] = {}
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    for axis, values in grid.items():
        axes[str(axis)] = list(values) if isinstance(values, list) else [values]
    # What each run compares inside it (all five temperatures of one fit, every procedure on the same data) is varied by
    # the study as much as a setting is: each run goes through all its values.
    inside = protocol.get("in_each_run") if isinstance(protocol.get("in_each_run"), dict) else {}
    for axis, values in inside.items():
        axes[str(axis)] = list(values) if isinstance(values, list) else [values]
    block = protocol.get("optimisation") if isinstance(protocol.get("optimisation"), dict) else {}
    for variable in block.get("design_variables") if isinstance(block.get("design_variables"), list) else []:
        if not isinstance(variable, dict) or not str(variable.get("name") or "").strip():
            continue
        values = variable.get("values") if isinstance(variable.get("values"), list) else [
            v for v in (_extreme(variable.get("low"), min), _extreme(variable.get("high"), max)) if v is not None]
        axes[str(variable["name"]).strip()] = list(values)
    # The block's own scan compares the study across settings (of a design variable, or of a condition held fixed): those
    # are the settings the plan varies, whatever the plan's kind of study.
    for axis, values in (block.get("grid") if isinstance(block.get("grid"), dict) else {}).items():
        axes[str(axis)] = list(values) if isinstance(values, list) else [values]
    # What every evaluation of a design goes through together is varied by the study as a measurement's `in_each_run` is.
    for axis, values in (block.get("in_each_run") if isinstance(block.get("in_each_run"), dict) else {}).items():
        axes[str(axis)] = list(values) if isinstance(values, list) else [values]
    metrics: list[tuple[str, str]] = []
    for metric in protocol.get("metrics") if isinstance(protocol.get("metrics"), list) else []:
        if isinstance(metric, dict) and metric.get("id"):
            metrics.append((str(metric["id"]), f"{metric.get('id')} {metric.get('estimand') or ''} {metric.get('unit') or ''}"))
    # A quantity the analysis works out from the results (a crossing, an order) is a result a topic item may be answered by.
    for d in protocol.get("derived") if isinstance(protocol.get("derived"), list) else []:
        if isinstance(d, dict) and d.get("id") and d.get("role", "result") == "result":
            metrics.append((str(d["id"]), f"{d.get('id')} {d.get('label') or ''}"))
    objective = block.get("objective") if isinstance(block.get("objective"), dict) else {}
    if objective.get("quantity"):
        metrics.append((str(objective["quantity"]), str(objective["quantity"])))
    variables = design.get("variables") if isinstance(design.get("variables"), dict) else {}
    for name in variables.get("dependent") if isinstance(variables.get("dependent"), list) else []:
        metrics.append((str(name), str(name)))
    model = protocol.get("model") if isinstance(protocol.get("model"), dict) else {}
    equations = [{"id": str(e.get("id") or ""), "formula": str(e.get("formula") or ""), "source": str(e.get("source") or "")}
                 for e in (model.get("equations") if isinstance(model.get("equations"), list) else []) if isinstance(e, dict)]
    assumptions = " ".join(str(a) for a in (model.get("assumptions") if isinstance(model.get("assumptions"), list) else []))
    topic_map = [m for m in (protocol.get("topic_map") if isinstance(protocol.get("topic_map"), list) else [])
                 if isinstance(m, dict) and str(m.get("item") or "").strip() and str(m.get("by") or "").strip()]
    # What FI's search changes (a design the topic asks to be searched for is one of these, never a value of a setting).
    searched_for = {str(v["name"]).strip(): " ".join(str(v.get("meaning") or "").split())
                    for v in (block.get("design_variables") if isinstance(block.get("design_variables"), list) else [])
                    if isinstance(v, dict) and str(v.get("name") or "").strip()}
    return {"axes": axes, "metrics": metrics, "equations": equations, "assumptions": assumptions, "topic_map": topic_map,
            "search": bool(block), "design_variables": searched_for}


def _norm_formula(text: Any) -> str:
    return re.sub(r"[\s*`$\\{}]+", "", str(text or "").lower())


def _covers(values: list[Any], factor: dict[str, Any]) -> str | None:
    """Why the values of a setting do not cover the levels or range the topic states for it, ``""`` when they do, and
    ``None`` when a name match cannot tell (named levels held as numbers, numbers held as names): a reader judges those."""
    wanted = factor.get("levels") or []
    numbers = [n for n in (_number(v) for v in values) if n is not None]
    if wanted and all(isinstance(w, (int, float)) for w in wanted):
        if not numbers:
            return None
        missing = [w for w in wanted if not any(math.isclose(w, n, rel_tol=1e-6, abs_tol=1e-12) for n in numbers)]
        return f"the values {', '.join(f'{m:g}' for m in missing[:6])} are not among its settings" if missing else ""
    if wanted:  # named levels
        have = {" ".join(str(v).lower().split()) for v in values if isinstance(v, str)}
        if not have:
            return None  # numbers standing for named levels: a reader judges them

        def named(w: Any, h: str) -> bool:
            # A level of words that say nothing by themselves ("with", "without") is that level only as written.
            mine, its = _tokens(w), _tokens(h)
            return " ".join(str(w).lower().split()) == h or bool(mine and its and (mine <= its or its <= mine))

        missing = [w for w in wanted if not any(named(w, h) for h in have)]
        if not missing:
            return ""
        # A name cannot tell an abbreviation from another level (``bh`` for Benjamini-Hochberg, ``holm`` for nothing the topic
        # states): it is a gap here only when no value is left over that could stand for the missing level, and otherwise a
        # reader judges (the values left over are shown to it with the settings).
        spare = [h for h in have if not any(named(w, h) for w in wanted)]
        if len(spare) >= len(missing):
            return None
        return (f"the levels {', '.join(str(m) for m in missing[:6])} are not among its settings"
                + (f" (it has {', '.join(sorted(have)[:8])})" if have else ""))
    rng = factor.get("range") or []
    if len(rng) == 2 and not numbers:
        return None
    if len(rng) == 2:
        lo, hi = min(numbers), max(numbers)
        slack = 0.02 * max(abs(rng[0]), abs(rng[1]), 1e-12)
        if lo > rng[0] + slack or hi < rng[1] - slack:
            return f"its settings run from {lo:g} to {hi:g}, not {rng[0]:g} to {rng[1]:g}"
    return ""


def _item_id(kind: str, index: int) -> str:
    return {"factors": "F", "quantities": "Q", "formulas": "M", "searches": "S"}[kind] + str(index + 1)


def _name_key(text: Any) -> str:
    return " ".join(re.sub(r"[^0-9a-zA-Z]+", " ", str(text or "")).lower().split())


def searched_levels(req: Any, plan: dict[str, Any], factor: dict[str, Any]) -> list[str]:
    """The levels of a factor that are a design the topic asks the study to search for (one of FI's reading's own
    ``searches``, in the same words): with a search in the plan they are its part, not values of a setting (the search
    item is checked on its own), so the factor is checked on its other levels."""
    if not plan.get("design_variables"):
        return []
    names = [_tokens(s.get("name")) for s in (req or {}).get("searches") or [] if isinstance(s, dict)]
    out = []
    for level in factor.get("levels") or []:
        mine = _tokens(level) if isinstance(level, str) else set()
        if mine and any(n and (mine == n or n <= mine or (mine <= n and len(mine) >= 2)) for n in names):
            out.append(level)
    return out


def _set_levels(req: Any, plan: dict[str, Any], factor: dict[str, Any]) -> dict[str, Any]:
    """The factor as its settings must cover it: without the levels FI's search covers (:func:`searched_levels`)."""
    searched = searched_levels(req, plan, factor)
    return {**factor, "levels": [lv for lv in factor.get("levels") or [] if lv not in searched]} if searched else factor


def _map_keys(req: dict[str, Any], kind: str, item: dict[str, Any]) -> set[str]:
    """What a ``protocol.topic_map`` entry's ``item`` may be for this topic item: FI's own id for it (``F11``, the one the
    request lists, :func:`request`), or its name or formula as FI wrote it."""
    keys = {_name_key(item.get("name")), _name_key(item.get("text"))}
    for index, other in enumerate(req.get(kind) or []):
        if other is item:
            keys.add(_name_key(_item_id(kind, index)))
    return keys - {""}


def map_entries(req: dict[str, Any], plan: dict[str, Any], kind: str, item: dict[str, Any]) -> list[dict[str, Any]]:
    """The plan's own ``protocol.topic_map`` entries for a topic item (by FI's id for it or its name), as written."""
    wanted = _map_keys(req, kind, item)
    return [m for m in plan.get("topic_map") or [] if isinstance(m, dict) and _name_key(m.get("item")) in wanted]


def answer_key(entry: dict[str, Any]) -> tuple[str, str, str] | None:
    """What one map entry makes the paper print: the result, the setting it is read at and the statistic, ``None`` for an
    entry that names no result. Two quantities with the same key are given the same number (a setting's value ``10`` and
    ``10.0`` are one value)."""
    by = str(entry.get("by") or "").strip()
    if not by or by == "none":
        return None
    at = entry.get("at") if isinstance(entry.get("at"), dict) else {}
    return by, setting_text(at), str(entry.get("statistic") or "value")


def setting_text(at: dict[str, Any]) -> str:
    """A map entry's setting (its ``at``) as one text, so one setting written two ways (``10`` and ``10.0``) is one."""
    return json.dumps({str(k): _one_value(v) for k, v in at.items()}, sort_keys=True)


def _one_value(value: Any) -> Any:
    """A setting's value as one number where it is one, else its text."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value).strip()


def names_a_result(plan: dict[str, Any], by: Any) -> bool:
    """Whether a map entry's ``by`` names something that can be the answer to a quantity: a result of the plan (written
    ``metric:<id>`` or as its bare id) or one of its equations. A setting is what a quantity is read along, never its answer."""
    head, sep, name = str(by or "").partition(":")
    head, name = (head.strip().lower(), name) if sep else ("metric", head)
    ids = [i for i, _t in plan["metrics"]] if head == "metric" else [e["id"] for e in plan["equations"]] if head == "equation" else []
    return any(_name_key(i) == _name_key(name) for i in ids if _name_key(i))


def shared_answers(req: dict[str, Any], protocol: dict[str, Any]) -> dict[str, list[str]]:
    """``{FI's id: [the other ids]}`` for the main quantities of the topic that the plan's map answers with one entry each,
    the same result at the same setting with the same statistic: the paper would print one number for different questions
    (a fact of the map, not a reading of the questions' words)."""
    plan = view({}, protocol)
    by_key: dict[tuple[str, str, str], list[str]] = {}
    for index, item in enumerate(req.get("quantities") or []):
        if not isinstance(item, dict) or item.get("main") is not True:
            continue
        entries = [m for m in map_entries(req, plan, "quantities", item) if names_a_result(plan, m.get("by"))]
        if len(entries) == 1 and (key := answer_key(entries[0])) is not None:
            by_key.setdefault(key, []).append(_item_id("quantities", index))
    return {i: [j for j in ids if j != i] for ids in by_key.values() if len(ids) > 1 for i in ids}


def quantities_to_place(req: dict[str, Any], protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The main quantities of the topic whose map in the plan does not yet say where in the study they are answered (no entry
    that names a result of the study, :func:`names_a_result`, or one without an ``at``), and those the map answers with the
    same number as another (:func:`shared_answers`):
    ``{FI's id: {"name", "stated", "by"[, "shared"]}}``, ``by`` being the plan's own map (``""`` for none) and ``shared`` the
    other quantities given that number. The plan is asked once for these (core/contract_parts.py, the ``answers`` part)."""
    plan = view({}, protocol)
    shared = shared_answers(req, protocol)
    out: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(req.get("quantities") or []):
        if not isinstance(item, dict) or item.get("main") is not True:
            continue
        ident = _item_id("quantities", index)
        entries = [m for m in map_entries(req, plan, "quantities", item) if names_a_result(plan, m.get("by"))]
        if entries and all("at" in m for m in entries) and ident not in shared:
            continue
        out[ident] = {"name": str(item.get("name") or ""), "stated": str(item.get("stated") or ""),
                      "by": str(entries[0].get("by") or "") if entries else "",
                      **({"shared": shared[ident]} if ident in shared else {})}
    return out


def mapped_at(req: dict[str, Any], plan: dict[str, Any], item: dict[str, Any], metric: str) -> dict[str, Any]:
    """The setting the plan's map asks a topic quantity at (``{setting: value}``, ``{}`` for none): the ``at`` of the
    quantity's first entry that names ``metric``, the entry :func:`mapping_of` reads."""
    for entry in map_entries(req, plan, "quantities", item):
        head, _sep, name = str(entry.get("by") or "").partition(":")
        if head.strip().lower() == "metric" and _name_key(name.strip()) == _name_key(metric):
            at = entry.get("at")
            return dict(at) if isinstance(at, dict) else {}
    return {}


def mapping_of(req: dict[str, Any], plan: dict[str, Any], kind: str, item: dict[str, Any]) -> tuple[str, str] | None:
    """What the plan itself says covers a topic item (``protocol.topic_map``: ``item`` = the item's name or formula, ``by`` =
    ``setting:<name>`` / ``metric:<id>`` / ``equation:<id>``), checked here and not taken on trust: ``("ok", element)`` when
    the named element exists, its name relates to the item's own words (as the name matcher judges) and, for a factor with
    stated levels or a range, its values cover them; ``("judge", element)`` when it exists and covers them but its name is
    unrelated (an axis whose values merely happen to fit): only a reader's confirmation makes that a cover; ``("bad",
    why)`` when it does not exist or does not cover; ``None`` when the plan maps nothing for the item."""
    wanted = _map_keys(req, kind, item)
    entries = [m for m in plan.get("topic_map") or [] if _name_key(m.get("item")) in wanted]
    if not entries:
        return None
    why = "nothing it names exists"
    for entry in entries:
        head, _sep, name = str(entry["by"]).partition(":")
        head, name = head.strip().lower(), name.strip()
        if kind == "searches":
            # Only what FI's search changes covers a design the topic asks to be searched for: a value of a setting, however
            # it is worded ("optimised for ..."), is a design given in advance.
            variables = plan.get("design_variables") or {}
            if head in ("setting", "design_variable", "variable") and any(_name_key(v) == _name_key(name) for v in variables):
                return "ok", name
            if head in ("optimisation", "optimization", "search") and variables:
                return "judge", "optimisation"
            why = (f"{name or entry['by']} is not a design variable of the plan's search" if variables else
                   "the plan has no search for the best design")
            continue
        if kind == "factors" and head in ("optimisation", "optimization", "search") and plan.get("search"):
            # What the search for the best design itself finds (a free-form design, the best member of a family) is not a
            # setting with values to cover: the plan says its block covers it, and a reader confirms that it does.
            return "judge", "optimisation"
        if kind == "factors" and head in ("setting", "grid", "design_variable", "variable"):
            axis = next((a for a in plan["axes"] if _name_key(a) == _name_key(name)), None)
            if axis is None:
                why = f"the setting {name} is not among the plan's settings"
                continue
            levels = _set_levels(req, plan, item)
            reach = _covers(plan["axes"][axis], levels)
            coded = reach is None and len(plan["axes"][axis]) >= len(levels.get("levels") or [0])
            if reach and not coded:
                why = f"{reach}"
                continue
            wanted_tokens, axis_tokens = _tokens(item.get("name")), _tokens(axis)
            related = bool(axis_tokens and wanted_tokens) and (axis_tokens <= wanted_tokens or wanted_tokens <= axis_tokens)
            return ("ok" if related else "judge"), axis
        if kind == "quantities" and head == "metric":
            found = next((i for i, _t in plan["metrics"] if _name_key(i) == _name_key(name)), None)
            if found is not None:
                wanted_tokens = _tokens(item.get("name"))
                text = next((t for i, t in plan["metrics"] if i == found), found)
                return ("ok" if wanted_tokens and wanted_tokens <= _tokens(text) else "judge"), found
            why = f"the metric {name} is not among the plan's metrics"
        if kind == "formulas" and head == "equation":
            found = next((e["id"] for e in plan["equations"] if _name_key(e["id"]) == _name_key(name) and e["formula"].strip()), None)
            if found is not None:
                return "judge", found  # an equation id says nothing about the formula: a reader confirms it implements it
            why = f"the equation {name} is not among the plan's equations"
    return "bad", why


def mapped_axis(req: dict[str, Any], plan: dict[str, Any], item: dict[str, Any]) -> str:
    """The setting of the plan its own topic map (``protocol.topic_map``) gives for a topic factor, when that setting is one
    of the plan's: the plan's key itself, however the topic words the factor. ``""`` when the map names none."""
    keys = _map_keys(req, "factors", item)
    for entry in plan.get("topic_map") or []:
        if not isinstance(entry, dict) or _name_key(entry.get("item")) not in keys:
            continue
        head, _sep, name = str(entry.get("by") or "").partition(":")
        if head.strip().lower() in ("setting", "grid", "design_variable", "variable"):
            axis = next((a for a in plan["axes"] if _name_key(a) == _name_key(name)), None)
            if axis is not None:
                return str(axis)
    return ""


def match(req: dict[str, Any], plan: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """``(gaps, unresolved)``: the gaps a name match settles (a factor named by a setting whose values do not cover what the
    topic states for it), and the ids (``F1``, ``Q2``, ``M1``) of the items it cannot settle either way. An item a name
    match finds is covered and appears in neither."""
    gaps: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for i, factor in enumerate(req.get("factors") or []):
        # What the plan itself says covers the item comes first, checked (the setting exists, its name relates to the
        # item's words, its values cover the topic's): a name match picks the first setting whose words fit, and
        # ``sigma_conventional`` fits "conventional sigma for ambit" as well as the plan's own ``sigma_conventional_ambit``.
        mapped = mapping_of(req, plan, "factors", factor)
        if mapped is not None and mapped[0] == "ok":
            continue
        if mapped is not None and mapped[0] == "judge":
            unresolved.append(_item_id("factors", i))
            continue
        # The plan's own map is the only thing that says which setting a topic factor is: no setting is picked by comparing
        # words (the first setting whose words fit named the wrong one). A factor the map does not place is left to the reader.
        axis = mapped_axis(req, plan, factor) or None
        if axis is None and not compared(req, factor):
            # The topic uses its values (all of them in each run, a range every run covers) and compares no result across
            # them: it is not a setting the study must sweep. Asking for one put five values fitted together into the grid
            # as five settings, each run five times over.
            continue
        if axis is None:
            unresolved.append(_item_id("factors", i))
            continue
        why = _covers(plan["axes"][axis], _set_levels(req, plan, factor))
        if why is None:
            unresolved.append(_item_id("factors", i))
        elif why:
            gaps.append(gap("level", factor, why=why, axis=axis, ident=_item_id("factors", i)))
    for i, quantity in enumerate(req.get("quantities") or []):
        wanted = _tokens(quantity["name"])
        if not (wanted and any(wanted <= _tokens(text) for _id, text in plan["metrics"])):
            mapped = mapping_of(req, plan, "quantities", quantity)
            if mapped is not None and mapped[0] == "ok":
                continue
            unresolved.append(_item_id("quantities", i))
    for i, formula in enumerate(req.get("formulas") or []):
        mine = _norm_formula(formula["text"])
        if not (mine and any(mine in _norm_formula(e["formula"]) or (_norm_formula(e["formula"]) and
                                                                    _norm_formula(e["formula"]) in mine)
                             for e in plan["equations"])):
            mapped = mapping_of(req, plan, "formulas", formula)
            if mapped is not None and mapped[0] == "ok":
                continue
            unresolved.append(_item_id("formulas", i))
    for i, wanted_search in enumerate(req.get("searches") or []):
        variables = plan.get("design_variables") or {}
        if not variables:
            # No search at all: the design is given in advance (a setting's value, or nothing), whatever the plan's words.
            gaps.append(gap("search", wanted_search))
            continue
        mapped = mapping_of(req, plan, "searches", wanted_search)
        if mapped is not None and mapped[0] == "ok":
            continue
        wanted = _tokens(wanted_search["name"])
        if mapped is None and any(wanted and _tokens(f"{v} {meaning}") and (_tokens(v) <= wanted or wanted <= _tokens(f"{v} {meaning}"))
                                  for v, meaning in variables.items()):
            continue
        unresolved.append(_item_id("searches", i))
    return gaps, unresolved


def item_of(req: dict[str, Any], ident: str) -> tuple[str, dict[str, Any]] | None:
    kind = {"F": "factors", "Q": "quantities", "M": "formulas", "S": "searches"}.get(ident[:1])
    try:
        return (kind, req[kind][int(ident[1:]) - 1]) if kind else None
    except (KeyError, ValueError, IndexError):
        return None


def gap(kind: str, item: dict[str, Any], *, why: str = "", axis: str = "", ident: str = "") -> dict[str, Any]:
    """One thing the topic asks for that the plan does not have, with the sentence a person reads."""
    name = item.get("name") or item.get("text") or ""
    stated = " ".join(str(item.get("stated") or "").split())
    if kind == "factor":
        levels = item.get("levels") or ([f"{item['range'][0]:g} to {item['range'][1]:g}"] if item.get("range") else [])
        sentence = (f"The topic says to vary or compare {name}"
                    + (f" ({', '.join(str(x) for x in levels[:8])})" if levels else "")
                    + (f" (its words: “{stated}”)" if stated else "")
                    + ", but the plan's settings do not include it.")
    elif kind == "level":
        sentence = f"The topic states which values of {name} to use, but {why}."
    elif kind == "quantity":
        sentence = (f"The topic asks to report {name}" + (f" (its words: “{stated}”)" if stated else "")
                    + ", but the plan does not measure it.")
    elif kind == "search":
        objective = " ".join(str(item.get("objective") or "").split())
        sentence = (f"The topic asks the study to search for {name}" + (f" ({objective})" if objective else "")
                    + (f" (its words: “{stated}”)" if stated else "")
                    + ", but the plan does not search for it: it must be a design variable of the plan's `optimisation` "
                    "block, so that FI runs the search, not a value of a setting or a search inside the simulation.")
    else:
        sentence = (f"The topic states the formula `{item.get('text')}`, but the plan's model does not use it and does not "
                    "say why it uses another.")
    out = {"kind": kind, "name": str(name), "main": bool(item.get("main")), "axis": axis, "sentence": sentence}
    if ident:
        out["id"] = ident  # FI's id for the item: an answer's topic map may name the item by it
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the judgement of what a name match could not settle
# ---------------------------------------------------------------------------------------------------------------------

def judge_parts(req: dict[str, Any], plan: dict[str, Any], unresolved: list[str]) -> tuple[str, str]:
    """``(items, plan)`` as the judging prompt shows them (JSON text)."""
    items = []
    for ident in unresolved:
        found = item_of(req, ident)
        if found is None:
            continue
        kind, item = found
        row = {"id": ident, "kind": {"quantities": "quantity", "searches": "search"}.get(kind, kind[:-1]),
               **{k: v for k, v in item.items() if k in ("name", "levels", "range", "text", "stated", "objective") and v}}
        if kind == "factors" and (searched := searched_levels(req, plan, item)):
            row["levels"] = [lv for lv in item.get("levels") or [] if lv not in searched]
            row["searched_by_fi"] = searched
        mapped = mapping_of(req, plan, kind, item)
        if mapped is not None and mapped[0] == "judge":
            row["plan_says_it_is_covered_by"] = mapped[1]
        items.append(row)
    # Everything the plan has, uncut: the reader answers "missing" for what it is not shown, so a value past a cut (the
    # 47th of 50 settings) was judged absent from a plan that sweeps it.
    shown = {
        "settings_swept": dict(plan["axes"]),
        "metrics": [{"id": i, "text": " ".join(t.split())} for i, t in plan["metrics"]],
        "equations": [{"id": e["id"], "formula": e["formula"], "source": e["source"]} for e in plan["equations"]],
        "assumptions": plan["assumptions"],
        "searched_for": [{"name": v, "meaning": m} for v, m in (plan.get("design_variables") or {}).items()],
    }
    return json.dumps(items, indent=2, ensure_ascii=False), json.dumps(shown, indent=2, ensure_ascii=False, default=str)


def parse_judgement(obj: Any, unresolved: list[str]) -> dict[str, str]:
    """``{id: "covered" | "replaced" | "missing"}`` for the ids asked about; an id the reply leaves out or answers with
    anything else is absent (not judged: never counted as missing)."""
    out: dict[str, str] = {}
    items = obj.get("items") if isinstance(obj, dict) else None
    for entry in items if isinstance(items, list) else []:
        if not isinstance(entry, dict):
            continue
        ident = str(entry.get("id") or "").strip().upper()
        verdict = str(entry.get("verdict") or "").strip().lower()
        if ident in unresolved and verdict in ("covered", "replaced", "missing"):
            out[ident] = verdict
    return out


def gaps_from(req: dict[str, Any], plan: dict[str, Any], verdicts: dict[str, str]) -> tuple[list[dict[str, Any]], list[str]]:
    """``(gaps, unjudged)``: the gaps a name match settled plus the unresolved items the judgement called missing, and the
    names of the items nobody could judge (no answer, a failed call, the calls spent). An item nobody judged is not
    called a gap, and is never passed in silence: plan.md and the paper says it was not checked."""
    gaps, unresolved = match(req, plan)
    unjudged: list[str] = []
    for ident in unresolved:
        found = item_of(req, ident)
        if found is None:
            continue
        kind, item = found
        if ident not in verdicts:
            unjudged.append(str(item.get("name") or item.get("text") or ident))
        elif verdicts[ident] == "missing" or (kind == "searches" and verdicts[ident] != "covered"):
            found_gap = gap({"factors": "factor", "quantities": "quantity", "formulas": "formula",
                             "searches": "search"}[kind], item, axis=mapped_axis(req, plan, item) if kind == "factors" else "",
                             ident=ident)
            found_gap["judged"] = True  # a reader's verdict, not a name match: see :func:`stands`
            named = mapping_of(req, plan, kind, item)
            if named is not None and named[0] == "judge":
                # The plan's own map names an element for the item and the reading did not accept it: both are said, so the
                # plan's model is not asked as if it had named nothing, and the paper does not say the plan had nothing.
                # ``map_keys`` / ``map_elements``: what an entry for the item may call it, and the elements the plan's own
                # entries for it name, for telling an answer that only repeats them.
                keys = _map_keys(req, kind, item)
                elements = sorted({_map_element(m.get("by")) for m in plan.get("topic_map") or []
                                   if isinstance(m, dict) and _name_key(m.get("item")) in keys} - {""})
                found_gap = {**found_gap, "named": named[1], "map_keys": sorted(keys), "map_elements": elements,
                             "sentence": found_gap["sentence"] + " " + named_sentence(kind, named[1])}
            gaps.append(found_gap)
    return gaps, unjudged


def verdict_history(record: Any) -> dict[str, list[str]]:
    """``{item id: every verdict the reader gave it}`` over the quest, from ``topic_covered.json`` (``judged``: one entry per
    reading, each on the plan as it was then)."""
    judged = record.get("judged") if isinstance(record, dict) else None
    out: dict[str, list[str]] = {}
    for verdicts in (judged.values() if isinstance(judged, dict) else []):
        for ident, verdict in (verdicts.items() if isinstance(verdicts, dict) else []):
            out.setdefault(str(ident), []).append(str(verdict))
    return out


def contradicted(history: dict[str, list[str]], ident: Any) -> bool:
    """True when the reader called the item covered (or replaced by another) in some reading of the quest: its own reading
    of the same item then disagrees with itself, and a single reading is not a fact the paper may state."""
    return any(v in ("covered", "replaced") for v in history.get(str(ident or ""), []))


def settled_covered(history: dict[str, list[str]], ident: Any, *, quantity: bool) -> bool:
    """Whether the readings leave an item covered: its last reading called it covered (or replaced), or, for a quantity (see
    :func:`stands`), any reading did."""
    seen = history.get(str(ident or ""), [])
    return contradicted(history, ident) if quantity else bool(seen) and seen[-1] in ("covered", "replaced")


def stands(found: dict[str, Any], history: dict[str, list[str]]) -> bool:
    """Whether a gap may be said in the paper. A gap a name match settled, and a gap about a setting, a formula or a search
    (which a redesign can really drop: the plan's text shows it), always stands. A quantity only a reader's verdict called
    missing stands unless that reader called the same quantity covered in another reading: what a study reports (the
    interval over repeats, the reference drawn, the run time) is made by FI from the run, which the reading of the plan
    cannot see, and the readings differ from one asking to the next (one quest's went covered, missing, missing, missing);
    the paper had said the study did not report what it reports."""
    return not (found.get("judged") and found.get("kind") == "quantity" and contradicted(history, found.get("id")))


_ELEMENT_WORD = {"factors": "the setting", "quantities": "the metric", "formulas": "the equation", "searches": "the search",
                 "factor": "the setting", "level": "the setting", "quantity": "the metric", "formula": "the equation",
                 "search": "the search"}


def _map_element(by: Any) -> str:
    """The element a ``protocol.topic_map`` entry's ``by`` names (``metric:x`` and ``x`` alike), as a name key."""
    text = str(by or "")
    return _name_key(text.partition(":")[2] if ":" in text else text)


def named_sentence(kind: str, element: str) -> str:
    """What is said of a gap whose item the plan's own map names an element for, which one model's reading did not accept."""
    what = "its search for the best design" if element == "optimisation" else f"{_ELEMENT_WORD.get(kind, 'the part')} `{element}`"
    return (f"The plan names {what} for it, which FI's check (one model's reading of the plan) did not accept as covering "
            "it.")


# ---------------------------------------------------------------------------------------------------------------------
# the request to the plan, and what is kept of its answer
# ---------------------------------------------------------------------------------------------------------------------

def mapped_items(req: dict[str, Any], plan: dict[str, Any]) -> dict[str, str]:
    """``{item name: the plan's element}`` for every topic item the plan's own mapping covers and a name match did not find
    (kept in the record: where the plan and a reader disagree, this is what overruled it)."""
    out: dict[str, str] = {}
    for kind in (*_SECTIONS, "searches"):
        for item in req.get(kind) or []:
            found = mapping_of(req, plan, kind, item)
            if found is not None and found[0] == "ok":
                out[str(item.get("name") or item.get("text"))] = found[1]
    return out


def restated(answer: Any, gaps: list[dict[str, Any]]) -> str:
    """When an answer that :func:`merge` took nothing from names again, in its ``protocol.topic_map``, the element the plan's
    own map already names for a gap (``gap["named"]``, which the reading did not accept): the reason sent back, in plain
    words, so the next answer adds what covers the item instead of the same map. Empty otherwise."""
    protocol = answer.get("protocol") if isinstance(answer, dict) and isinstance(answer.get("protocol"), dict) else {}
    entries = [m for m in protocol.get("topic_map") or [] if isinstance(m, dict)] if isinstance(protocol.get("topic_map"), list) else []
    given = {(_name_key(m.get("item")), _map_element(m.get("by"))) for m in entries}
    again = [g for g in gaps if g.get("named") and any(i in (g.get("map_keys") or []) and e in (g.get("map_elements") or [])
                                                       for i, e in given if i and e)]
    if not again:
        return ""
    which = "; ".join(f"{g['name']} to `{g['named']}`" for g in again)
    return (f"your answer gives again the plan's own map ({which}), which is already in the plan and which FI's check did not "
            "accept as covering it. Add what covers it (a setting, a metric or an equation), or map it in "
            "`protocol.topic_map` to another part of the plan that covers it")


def _item_lines(req: dict[str, Any] | None) -> list[str]:
    """FI's list of what the topic asks for, one line per item with FI's id for it, as :func:`request` shows it."""
    lines = []
    for kind in (*_SECTIONS, "searches"):
        for index, item in enumerate((req or {}).get(kind) or []):
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("text") or ""
            values = item.get("levels") or ([f"{item['range'][0]:g} to {item['range'][1]:g}"] if item.get("range") else [])
            lines.append(f"- {_item_id(kind, index)}: {name}" + (f" ({', '.join(str(v) for v in values[:8])})" if values else ""))
    return lines


def kept_when_smaller(req: dict[str, Any] | None) -> list[str]:
    """What a study made smaller must still vary, from FI's record of the topic: one line per setting the topic names,
    with every level it states, or the two ends of the range it states (the fewest values that still cover it, as
    :func:`_covers` judges a setting)."""
    lines = []
    for item in (req or {}).get("factors") or []:
        if not isinstance(item, dict) or not str(item.get("name") or "").strip():
            continue
        levels = [str(v) for v in item.get("levels") or []]
        rng = item.get("range") or []
        if levels:
            lines.append(f"- {item['name']}: every level ({', '.join(levels[:12])})")
        elif len(rng) == 2:
            lines.append(f"- {item['name']}: at least {rng[0]:g} and {rng[1]:g}, the two ends of the range the topic states")
        else:
            lines.append(f"- {item['name']}: at least two values")
    return lines


def request(topic: str, gaps: list[dict[str, Any]], *, search: bool = False, req: dict[str, Any] | None = None) -> str:
    """The request to the plan's model for what the topic asks and the plan lacks. Nothing else may change. ``search``:
    the plan is a search for the best design, which has no ``protocol.grid`` beside its block (the settings to compare
    belong to the block's own scan, ``protocol.optimisation.grid``). ``req``: FI's reading of the topic, listed with its
    ids so the plan's ``protocol.topic_map`` names each item by FI's id (a name the model rewords matches nothing)."""
    lines = [f"- {g['sentence']}" for g in gaps]
    items = _item_lines(req)
    where = (
        "A setting to vary or compare is a key of `protocol.optimisation.grid` with every value the topic states (this "
        "plan is a search for the best design, so do NOT write a `protocol.grid`): either one of the design variables, or "
        "a condition held fixed during the search, which you also list under `protocol.optimisation.fixed` with the value "
        "the search holds it at (a condition whose values are names, such as a family or a mode, needs no `fixed` entry: "
        "FI holds it at the first name listed). What the search itself finds (the best design) needs no setting: say in "
        "`protocol.topic_map` that `optimisation` covers it. When every evaluation of one design goes through all of a "
        "setting's values together (one result across all of them), it is a key of `protocol.optimisation.in_each_run` "
        "with all its values instead. Every setting of the scan is crossed with every other, unless the block divides it "
        "into parts in `protocol.optimisation.sub_studies` (each with a `name`, the `vary` list of the scan's settings it "
        "varies, and `hold`: the value it holds each other setting of the scan at), as a measurement's sub-studies do. "
        if search else
        "A setting to vary or compare is a key of `protocol.grid` with every value the topic states (or, for a search for "
        "the best design, a design variable of `protocol.optimisation` with its range, and its value in `protocol.optimisation.baseline.values`). "
        "When the topic's words put all its values into each run (one fit across all of them, every method applied to the "
        "same simulated data), it is a key of `protocol.in_each_run` with all its values instead, not a setting of "
        "`protocol.grid`: a grid setting is run on its own, once per value. "
        "Every setting of `protocol.grid` is crossed with every other, unless the plan divides the study into separate "
        "parts in `protocol.sub_studies` (each part lists, in `vary`, the settings it crosses; the others stay at one value). "
        "When a setting you add belongs to one part of the study only, do not cross it with the rest: write "
        "`protocol.sub_studies` with the part it belongs to (the parts the plan already has by their `name`, or a new part). ")
    searching = (
        "A design the topic asks the study to search for is a design variable of `protocol.optimisation.design_variables` "
        "(a set of numbers, such as the cells of a grid, is one array variable with its `shape`), with its value in "
        "`protocol.optimisation.baseline.values`; FI runs the search, and the simulation computes one given design per "
        "call and never searches by itself. A value of a setting worded as already optimised is not a search. "
        if any(g.get("kind") == "search" for g in gaps) else "")
    return (
        "The topic asks for things this plan does not yet include:\n" + "\n".join(lines)
        + f"\n\nThe topic: “{' '.join(str(topic or '').split())[:1500]}”\n\n"
        "Write them into the design block. " + where + searching + "A quantity "
        "to report is an entry of `protocol.metrics` (an `id`, a `kind`, an `estimand` and a `unit`). A formula the topic "
        "states is an equation of `protocol.model.equations`, written as the topic writes it; if the plan needs another "
        "formula in its place, keep that one and say in its `source` that it replaces the topic's, and why. Also say, in "
        "`protocol.topic_map`, which element of the plan covers each thing the topic asks for (the ones above and the ones the "
        "plan already has), with an entry for EVERY setting the topic asks to vary or compare that names the key of that setting: a list of entries `item` ("
        + ("FI's id for it, exactly as in the list below, such as `F1`" if items else
           "the name of the factor or quantity, or the formula, as the topic words it")
        + ") and `by` (`setting:<the key in protocol.grid or protocol.optimisation.grid, or the design variable>`,`metric:<the metric id>` or "
        "`equation:<the equation id>`). FI checks that each named element exists and covers what the topic states. Change "
        "nothing else: not a check, a threshold, a tolerance, a criterion, or a setting the plan already has right."
        + ("\n\nWhat FI read the topic to ask for, with its id for each:\n" + "\n".join(items) if items else ""))


def joined_sub_studies(old_protocol: dict[str, Any], grid: dict[str, Any], said: Any) -> list[dict[str, Any]] | None:
    """The ``protocol.sub_studies`` after settings were added to ``grid``, so that a setting added for one part of the study
    does not multiply the other parts. ``said``: the answer's own ``sub_studies`` (the part each added setting belongs to;
    a part it names that the plan already has takes its added settings, any other is a new part). ``None`` when the plan
    has no sub-studies and the answer names none (the added setting joins the one grid, as before). A plan without parts
    keeps its old settings crossed together except those the answer's parts vary (crossed in their part only). An added setting that no
    part has is a part of its own (every other setting held at its first value), never crossed with the rest. A part that
    held a setting at a value the new grid no longer has holds it at its first value, as a part that says none does (the
    plan would otherwise not be read, and what the topic asked for would be lost). Whether the result can be read is for
    :func:`core.plan.normalize_protocol` to say."""
    have = old_protocol.get("grid") if isinstance(old_protocol.get("grid"), dict) else {}
    added = [a for a in grid if a not in have]
    old = [dict(s) for s in old_protocol.get("sub_studies") or [] if isinstance(s, dict)]
    asked = [s for s in said if isinstance(s, dict)] if isinstance(said, list) else []

    def kept(hold: Any) -> dict[str, Any]:
        return {a: v for a, v in (hold.items() if isinstance(hold, dict) else ())
                if not isinstance(grid.get(a), list) or v in grid[a]}

    stale = any(kept(s.get("hold")) != (s.get("hold") or {}) for s in old)
    if not (added or stale) or not (old or asked):
        return None
    if old:
        subs = old
    else:
        # The plan declared no parts, so its grid was one crossed study. FI keeps that crossing for the settings the
        # answer's own parts do not vary; a setting an answer part varies is crossed there, in its part, not again with
        # every other setting of the old grid (that part would multiply them all and run cells no part asked for).
        in_parts = {a for e in asked if isinstance(e.get("vary"), list) for a in e["vary"] if isinstance(a, str) and a in grid}
        crossed = [a for a in have if a not in in_parts]
        subs = [{"name": "", "vary": crossed, "hold": {}}] if crossed else []
    subs = [{**s, "vary": list(s.get("vary") or []), "hold": kept(s.get("hold"))} for s in subs]
    by_name = {" ".join(str(s.get("name") or "").split()).lower(): s for s in subs if str(s.get("name") or "").strip()}
    for entry in asked:
        vary = [a for a in entry.get("vary") or [] if isinstance(a, str) and a in grid] if isinstance(entry.get("vary"), list) else []
        if not vary:
            continue
        name = " ".join(str(entry.get("name") or "").split())
        home = by_name.get(name.lower()) if name else None
        if home is not None:
            for axis in vary:
                if axis in added and axis not in home["vary"]:
                    home["vary"].append(axis)
                    home["hold"].pop(axis, None)
                    if isinstance(home.get("not_set"), dict):
                        home["not_set"] = {a: w for a, w in home["not_set"].items() if a != axis}
            continue
        hold = entry.get("hold") if isinstance(entry.get("hold"), dict) else {}
        fresh = {"name": name, "vary": vary,
                 "hold": {a: v for a, v in hold.items() if a in grid and a not in vary and v in grid[a]},
                 **({"not_set": loose} if (loose := {a: w for a, w in (entry["not_set"].items() if isinstance(entry.get("not_set"), dict)
                                                                          else ()) if a in grid and a not in vary}) else {})}
        subs.append(fresh)
        if name:
            by_name[name.lower()] = fresh
    varied = {a for s in subs for a in s["vary"]}
    subs += [{"name": a, "vary": [a], "hold": {}} for a in added if a not in varied]
    for s in subs:  # every part says the value it holds each setting it does not vary at (the first, if it did not say)
        for axis, values in grid.items():
            if axis not in s["vary"] and axis not in s["hold"] and isinstance(values, list) and len(values) > 1:
                s["hold"][axis] = values[0]
    return subs


def moved_holds(old_protocol: Any, new_protocol: Any) -> list[str]:
    """Each part of the study whose held value of a setting :func:`joined_sub_studies` had to change (the new values of the
    setting no longer have it), in plain words: what the part studies changed, and the person is told."""
    old = {str(s.get("name") or ""): s.get("hold") or {} for s in (old_protocol or {}).get("sub_studies") or []
           if isinstance(s, dict) and isinstance(s.get("hold"), dict)} if isinstance(old_protocol, dict) else {}
    out: list[str] = []
    for s in (new_protocol or {}).get("sub_studies") or [] if isinstance(new_protocol, dict) else []:
        if not isinstance(s, dict) or not isinstance(s.get("hold"), dict):
            continue
        name = str(s.get("name") or "")
        for axis, value in (old.get(name) or {}).items():
            if axis in s["hold"] and s["hold"][axis] != value:
                out.append(f"part `{name}` held `{axis}` at {value!r}, which the new values of `{axis}` no longer have; "
                           f"it now holds it at {s['hold'][axis]!r}")
    return out


def merge(old: dict[str, Any], new: dict[str, Any], gaps: list[dict[str, Any]],
          from_answer_map: list[str] | None = None) -> dict[str, Any] | None:
    """``old`` (a design block as written) with only what was asked taken from ``new``: settings of ``protocol.grid`` that
    are new, or that a gap names; what each run compares inside it (``protocol.in_each_run``) the same way, and a factor
    ``old`` compares inside each run stays there, whichever of the two places the answer wrote it in; metrics and equations
    whose id is new; design variables of a search that are new. Every check, threshold, tolerance and the rest are
    ``old``'s. ``None`` when nothing was taken. ``from_answer_map``, when a list is given, gets each key that was named by
    the answer's own topic map (for a gap that had no setting of its own), so the caller can say so."""
    if not isinstance(old, dict) or not isinstance(new, dict):
        return None
    o = old.get("protocol") if isinstance(old.get("protocol"), dict) else {}
    n = new.get("protocol") if isinstance(new.get("protocol"), dict) else {}
    protocol = dict(o)
    taken = False
    named = {g.get("axis") for g in gaps if g.get("axis")}
    # A setting the answer's own topic map gives for a gap's item is that gap's setting for this merge (a plan with no map
    # of its own left the gap without one): the answer states which setting stands for the item, FI does not guess it.
    # Only a gap that has no setting yet: a gap that has one is merged on that one, whatever the answer's map says.
    gap_keys = [({_name_key(g.get("id")), _name_key(g.get("name"))} - {""}) for g in gaps if not g.get("axis")]
    for entry in n.get("topic_map") if isinstance(n.get("topic_map"), list) else []:
        if not isinstance(entry, dict) or not any(_name_key(entry.get("item")) in keys for keys in gap_keys):
            continue
        head, _sep, mapped = str(entry.get("by") or "").partition(":")
        if head.strip().lower() in ("setting", "grid", "design_variable", "variable") and mapped.strip():
            named.add(mapped.strip())
            if from_answer_map is not None and mapped.strip() not in from_answer_map:
                from_answer_map.append(mapped.strip())
    new_grid = n.get("grid") if isinstance(n.get("grid"), dict) else {}
    search = isinstance(o.get("optimisation"), dict)
    if search:
        # A plan that is a search for the best design has no `protocol.grid` beside its block: the settings to compare
        # belong to the block's own scan (`optimisation.grid`), so the model's answer is read that way, whichever of the
        # two places it wrote them in.
        nb = n.get("optimisation") if isinstance(n.get("optimisation"), dict) else {}
        new_grid = {**(nb.get("grid") if isinstance(nb.get("grid"), dict) else {}), **new_grid}
        scan = dict(o["optimisation"].get("grid") if isinstance(o["optimisation"].get("grid"), dict) else {})
        for axis, values in new_grid.items():
            if axis not in scan or axis in named:
                if scan.get(axis) != values:
                    scan[axis] = values
                    taken = True
        held = dict(o["optimisation"].get("fixed") if isinstance(o["optimisation"].get("fixed"), dict) else {})
        for key, value in (nb.get("fixed") if isinstance(nb.get("fixed"), dict) else {}).items():
            if key not in held and key in scan:  # a condition the answer holds fixed so that the scan can compare it
                held[key] = value
                taken = True
        # What every evaluation goes through together, and the parts the scan is divided into, read the same way as a
        # measurement's: a setting the answer adds to one part does not multiply the others.
        inside = dict(o["optimisation"].get("in_each_run") if isinstance(o["optimisation"].get("in_each_run"), dict) else {})
        for axis, values in (nb.get("in_each_run") if isinstance(nb.get("in_each_run"), dict) else {}).items():
            if (axis not in inside or axis in named) and isinstance(values, list) and inside.get(axis) != values \
                    and axis not in scan:
                inside[axis] = values
                taken = True
        old_scan = {"grid": o["optimisation"].get("grid"), "sub_studies": o["optimisation"].get("sub_studies")}
        subs = joined_sub_studies(old_scan, scan, nb.get("sub_studies")) if scan else None
        if scan:
            protocol["optimisation"] = {**o["optimisation"], "grid": scan, **({"fixed": held} if held else {}),
                                        **({"in_each_run": inside} if inside else {}),
                                        **({"sub_studies": subs} if subs is not None else {})}
        elif inside:
            protocol["optimisation"] = {**o["optimisation"], "in_each_run": inside}
        new_grid = {}
    old_inside = o.get("in_each_run") if isinstance(o.get("in_each_run"), dict) else {}
    new_inside = n.get("in_each_run") if isinstance(n.get("in_each_run"), dict) else {}
    have_grid = o.get("grid") if isinstance(o.get("grid"), dict) else {}
    # A factor each run compares inside it is never a setting of the grid as well: the answer's values for it are read
    # as its list, and one the plan already sweeps as a setting stays a setting.
    asked_inside = {**{a: v for a, v in new_grid.items() if a in old_inside},
                    **{a: v for a, v in new_inside.items() if a not in have_grid}}
    new_grid = {a: v for a, v in new_grid.items() if a not in old_inside}
    if asked_inside:
        inside = dict(old_inside)
        for axis, values in asked_inside.items():
            if (axis not in inside or axis in named) and isinstance(values, list) and inside.get(axis) != values:
                inside[axis] = values
                taken = True
        protocol["in_each_run"] = inside
    if new_grid:
        grid = dict(o.get("grid") if isinstance(o.get("grid"), dict) else {})
        for axis, values in new_grid.items():
            if axis not in grid or axis in named:
                if grid.get(axis) != values:
                    grid[axis] = values
                    taken = True
        protocol["grid"] = grid
        subs = joined_sub_studies(o, grid, n.get("sub_studies"))
        if subs is not None:
            protocol["sub_studies"] = subs
    for key, ident in (("metrics", "id"),):
        added = [m for m in (n.get(key) if isinstance(n.get(key), list) else []) if isinstance(m, dict) and m.get(ident)]
        have = {str(m.get(ident)) for m in (o.get(key) if isinstance(o.get(key), list) else []) if isinstance(m, dict)}
        fresh = [m for m in added if str(m[ident]) not in have]
        if fresh:
            protocol[key] = [*(o.get(key) if isinstance(o.get(key), list) else []), *fresh]
            taken = True
    new_model = n.get("model") if isinstance(n.get("model"), dict) else {}
    old_model = o.get("model") if isinstance(o.get("model"), dict) else {}
    old_eq = old_model.get("equations") if isinstance(old_model.get("equations"), list) else []
    have_ids = {str(e.get("id")) for e in old_eq if isinstance(e, dict)}
    fresh_eq = [e for e in (new_model.get("equations") if isinstance(new_model.get("equations"), list) else [])
                if isinstance(e, dict) and e.get("id") and str(e["id"]) not in have_ids]
    # An old equation the answer says now replaces the topic's (its source says so) is taken as rewritten.
    new_by_id = {str(e.get("id")): e for e in (new_model.get("equations") or []) if isinstance(e, dict)}
    rewritten = [dict(new_by_id[str(e.get("id"))]) if (isinstance(e, dict) and str(e.get("id")) in new_by_id
                                                       and new_by_id[str(e.get("id"))].get("source") != e.get("source")
                                                       and "topic" in str(new_by_id[str(e.get("id"))].get("source") or "").lower())
                 else e for e in old_eq]
    if fresh_eq or rewritten != old_eq:
        protocol["model"] = {**old_model, "equations": [*rewritten, *fresh_eq]}
        taken = True
    block_old = o.get("optimisation") if isinstance(o.get("optimisation"), dict) else None
    block_new = n.get("optimisation") if isinstance(n.get("optimisation"), dict) else None
    if block_old is not None and block_new is not None:
        have_vars = {str(v.get("name")) for v in block_old.get("design_variables") or [] if isinstance(v, dict)}
        extra = [v for v in block_new.get("design_variables") or [] if isinstance(v, dict) and str(v.get("name")) not in have_vars]
        # A design variable the plan already has, which a gap (or the answer's own map) names: the answer's `values`, `low`
        # and `high` for it are taken. The baseline design keeps its value when it is still inside the new range; when it
        # is not, it takes the answer's baseline value for the variable if that is inside, else the nearest end of the range.
        named_keys = {_name_key(a) for a in named}
        answered = {_name_key(v.get("name")): v for v in block_new.get("design_variables") or [] if isinstance(v, dict)}
        moved: dict[str, Any] = {}
        variables = []
        for v in block_old.get("design_variables") or []:
            nv = answered.get(_name_key(v.get("name"))) if isinstance(v, dict) and _name_key(v.get("name")) in named_keys else None
            update = {k: nv[k] for k in ("values", "low", "high") if nv is not None and k in nv and nv[k] != v.get(k)}
            if update:
                v = {**v, **update}
                moved[str(v.get("name"))] = v
                taken = True
            variables.append(v)
        if moved:
            base = protocol.get("optimisation", block_old)
            old_base = base.get("baseline") if isinstance(base.get("baseline"), dict) else {}
            old_values = old_base.get("values") if isinstance(old_base.get("values"), dict) else {}
            new_base = block_new.get("baseline") if isinstance(block_new.get("baseline"), dict) else {}
            new_values = new_base.get("values") if isinstance(new_base.get("values"), dict) else {}
            fixed_values = dict(old_values)
            for name, v in moved.items():
                held = old_values.get(name)
                offered = new_values.get(name)
                if isinstance(v.get("values"), list) and v["values"]:
                    # A variable that takes one of a list of values: the baseline stays when it is one of them, else the
                    # answer's baseline if that is one, else the first listed. Never a value between the ends.
                    members = v["values"]
                    if name in old_values and held not in members:
                        fixed_values[name] = offered if offered in members else members[0]
                    continue
                ends = [x for x in (v.get("low"), v.get("high")) if isinstance(x, (int, float)) and not isinstance(x, bool)]
                if len(ends) >= 2 and isinstance(held, (int, float)) and not isinstance(held, bool) \
                        and not min(ends) <= held <= max(ends):
                    fixed_values[name] = offered if isinstance(offered, (int, float)) and min(ends) <= offered <= max(ends) \
                        else min(max(held, min(ends)), max(ends))
            protocol["optimisation"] = {**base, "design_variables": variables,
                                        **({"baseline": {**old_base, "values": fixed_values}} if old_base and fixed_values != old_values else {})}
        if extra:
            merged_block = {**protocol.get("optimisation", block_old),
                            "design_variables": [*(block_old.get("design_variables") or []), *extra]}
            # A variable the baseline has no value for is a block the plan reader refuses: the answer's baseline value of
            # each added variable comes with it (the design to beat keeps every value it already had).
            old_base = block_old.get("baseline") if isinstance(block_old.get("baseline"), dict) else {}
            new_base = block_new.get("baseline") if isinstance(block_new.get("baseline"), dict) else {}
            old_values = old_base.get("values") if isinstance(old_base.get("values"), dict) else {}
            new_values = new_base.get("values") if isinstance(new_base.get("values"), dict) else {}
            names = {" ".join(str(x.get("name")).split()) for x in extra}
            added = {k: v for k, v in new_values.items() if " ".join(str(k).split()) in names and k not in old_values}
            if added and old_base:
                merged_block["baseline"] = {**old_base, "values": {**old_values, **added}}
            protocol["optimisation"] = merged_block
            taken = True
    new_map = [m for m in (n.get("topic_map") if isinstance(n.get("topic_map"), list) else []) if isinstance(m, dict)]
    if new_map:
        old_map = [m for m in (o.get("topic_map") if isinstance(o.get("topic_map"), list) else []) if isinstance(m, dict)]
        keep = [m for m in old_map if _name_key(m.get("item")) not in {_name_key(x.get("item")) for x in new_map}]
        if [*keep, *new_map] != old_map:
            protocol["topic_map"] = [*keep, *new_map]
            taken = True
    out = {**old, "protocol": protocol}
    new_vars = new.get("variables") if isinstance(new.get("variables"), dict) else {}
    old_vars = old.get("variables") if isinstance(old.get("variables"), dict) else {}
    if new_vars and old_vars:
        merged = dict(old_vars)
        for key in ("independent", "dependent"):
            have = list(old_vars.get(key) or [])
            more = [v for v in (new_vars.get(key) or []) if v not in have]
            if more:
                merged[key] = [*have, *more]
        out["variables"] = merged
    return out if taken else None


# ---------------------------------------------------------------------------------------------------------------------
# plan.md, the paper, the stop
# ---------------------------------------------------------------------------------------------------------------------

def plan_lines(req: dict[str, Any], gaps: list[dict[str, Any]], *, reviewer: str, same_model: bool | None,
               unjudged: list[str] | None = None, topic: str = "") -> list[str]:
    """What plan.md says in *What the topic asks for*, in plain words, each factor and quantity with the topic's own
    sentence for it (``topic``; the reader's copied phrase when the topic is not given)."""
    who = ("another model than the plan's" if same_model is False else
           "the plan's own model (no other model is named for `oracle_review`)" if same_model else "a model")
    lines = [f"> Read from the topic by {who}{f' ({reviewer})' if reviewer else ''}, then looked for in the plan.", ""]
    open_names = {g["name"] for g in gaps}
    unchecked = set(unjudged or [])

    def words(item: dict[str, Any]) -> str:
        said = quotable(topic, req, item.get("stated"))
        return f" The topic: “{said}”" if said else ""

    for factor in req.get("factors") or []:
        levels = factor.get("levels") or ([f"{factor['range'][0]:g} to {factor['range'][1]:g}"] if factor.get("range") else [])
        head = ("- To vary or compare: " if compared(req, factor) else
                "- To use as the topic states, in every run (it compares no result across it, so it is not a setting to "
                "sweep): ")
        lines.append(f"{head}{factor['name']}" + (f" ({', '.join(str(x) for x in levels[:8])})" if levels else "")
                     + (" - NOT in the plan's settings" if factor["name"] in open_names else
                        " - could not be checked against the plan" if factor["name"] in unchecked else "")
                     + "." + words(factor))
    for quantity in req.get("quantities") or []:
        lines.append(f"- To report: {quantity['name']}" + (" - NOT measured in the plan" if quantity["name"] in open_names else
                                                                " - could not be checked against the plan" if quantity["name"] in unchecked else "")
                     + "." + words(quantity))
    for formula in req.get("formulas") or []:
        lines.append(f"- Formula the topic states: `{formula['text']}`"
                     + (" - NOT in the plan's model" if formula["name"] in open_names else
                      " - could not be checked against the plan" if formula["name"] in unchecked else "") + ".")
    for wanted in req.get("searches") or []:
        lines.append(f"- To search for (FI runs the search): {wanted['name']}"
                     + (f" (the topic's goal: {wanted['objective']})" if wanted.get("objective") else "")
                     + (" - NOT searched for in the plan" if wanted["name"] in open_names else
                        " - could not be checked against the plan" if wanted["name"] in unchecked else "")
                     + "." + words(wanted))
    for comparison in req.get("comparisons") or []:
        said = quotable(topic, req, text=comparison["what"])
        lines.append(f"- To compare: {comparison['what']}" + (f" (the topic: “{said}”)" if said else ""))
    for constraint in req.get("constraints") or []:
        said = quotable(topic, req, text=constraint)
        lines.append(f"- Constraint: {constraint}" + (f" (the topic: “{said}”)" if said and _squash(said) != _squash(constraint) else ""))
    return lines


def write_note(quest_root: Any, protocol: dict[str, Any] | None = None) -> str:
    """For the writer: what the topic asked for that the plan could not include, so the paper says it was not studied.
    Empty when nothing is open. ``protocol``: the plan, for the words a reader knows its results by."""
    from pathlib import Path
    try:
        record = json.loads((Path(quest_root) / ".fi" / COVERED_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = {}
    try:
        requirements = json.loads((Path(quest_root) / ".fi" / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        requirements = {}
    left = record.get("left") if isinstance(record, dict) else None
    left = left if isinstance(left, list) else []
    unjudged = [str(n) for n in (record.get("unjudged") if isinstance(record, dict) else None) or [] if str(n).strip()]
    parts: list[str] = []
    if isinstance(record, dict) and record.get("unreadable"):
        parts.append("FI could not read the topic for what it explicitly asks for (the factors to vary, the quantities and the "
                     "formulas), so the plan was not held against it. Say plainly in the discussion that this was not checked.")
    if left:
        sentences = "; ".join(str(g.get("sentence") or "").rstrip(".") for g in left if isinstance(g, dict))
        parts.append(f"FI's check of the plan against the topic did not find all it asks for: {sentences}. Say so in the "
                     "discussion, in your own words; do not write a result for them.")
    if unjudged:
        parts.append(f"FI could not check whether the plan includes what the topic asks for about {', '.join(unjudged)}. Say "
                     "plainly in the discussion that this was not checked.")
    ledger_left = [str(g).strip() for g in (record.get("ledger_left") if isinstance(record, dict) else None) or []
                   if str(g).strip()]
    if ledger_left:
        steps = any(g.startswith("`protocol.steps`") for g in ledger_left)
        parts.append("The plan did not give all of what it was asked for about what it simplifies and how its metrics are "
                     f"defined ({'; '.join(g.rstrip('.') for g in ledger_left)}). Say plainly in the discussion that the "
                     "simplifications or definitions of this study are not fully stated"
                     + (", and that the steps of the method are not all described in full" if steps else "")
                     + ", and do not present a metric's definition as taken from a source.")
    own = [str(m).strip() for m in (record.get("unsourced_definitions") if isinstance(record, dict) else None) or [] if str(m).strip()]
    if own:
        from .results_by_setting import plain_label

        names = [label if (label := plain_label(protocol, m)) != m else f"the one the code calls {m}" for m in own]
        parts.append("This study defines these measures itself, no source gives them: "
                     f"{'; '.join(names)}. Define each where the Methods first use it, in words and "
                     "symbols a reader knows (never by its name in the code), as this study's measure and with no citation for "
                     "the definition; the paper needs no list of them.")
    raw = requirements.get("constraints") if isinstance(requirements, dict) else None
    constraints = [str(c).strip().rstrip(".").strip() for c in (raw if isinstance(raw, list) else [])]
    constraints = [c for c in constraints if c]
    if constraints:
        from . import disclosure as _disclosure

        # A seed or a time limit the topic never set is not named: a paper answered with "the topic sets no run-time limit".
        given = [w for w, on in (("the seed the code used", any(re.search(r"\bseeds?\b", c, re.I) for c in constraints)),
                                 ("the measured run time against the topic's limit",
                                  any(_disclosure._limits_in(c) for c in constraints))) if on]
        parts.append(f"The topic set these requirements on the study and the paper: {'; '.join(constraints)}. "
                     + (f"State {' and '.join(given)} in the Methods, from FI's record of this run (below). " if given else "")
                     + "For each requirement the study did not meet, say plainly in the "
                     "discussion that it was not met and why; never leave one out silently. A requirement that was met needs no "
                     "sentence, and the paper never says that all were met.")
    return " ".join(parts)


# ---------------------------------------------------------------------------------------------------------------------
# what a request that writes code is shown
# ---------------------------------------------------------------------------------------------------------------------

def topic_for_code(topic: Any, req: Any = None) -> str:
    """The topic as a request that writes or repairs code may see it: whole sentences that state a result or an expected
    value are left out (the code is judged against such numbers by FI, never written toward them), and so is each result
    the topic's reader listed as one. What is stated as a formula, a setting or a constraint stays."""
    text = str(topic or "").strip()
    for result in (req.get("stated_results") if isinstance(req, dict) else None) or []:
        if len(str(result)) >= 3:
            text = text.replace(str(result), "(left out: a result)")
    kept: list[str] = []
    for line in text.splitlines():
        pieces = re.split(r"(?<=[.;!?])\s+", line)
        kept.append(" ".join(p for p in pieces if not _RESULT_MARKERS.search(p)))
    return "\n".join(kept).strip()


def code_block(topic: Any, req: Any = None, *, limit: int = 6000, scrub: Any = None, given: str = "") -> str:
    """The text every request that writes or repairs code is shown about the topic: the topic itself (minus any result it
    states) and the formulas it states, which are the specification the plan's equations are to agree with. ``scrub(text)``
    (when given) takes out the numbers the plan's checks hold. The size cap is for the whole block, formulas included: the
    formulas are kept first (at most a third of it), the topic fills the rest. ``given``: what a commission fixes besides
    its question (:func:`core.commission.study_text`), shown whole and outside the cap."""
    body, given = topic_for_code(topic, req), topic_for_code(given, req)
    if not body and not given:
        return "(the topic is not available)"
    formulas = [f for f in (req.get("formulas") if isinstance(req, dict) else None) or [] if isinstance(f, dict)]
    tail = ""
    if formulas:
        tail = ("\n\nFormulas the topic states (use exactly these, as the plan's equations do; a different formula is a "
                "different study):\n" + "\n".join(f"- {f.get('name')}: {f.get('text')}" for f in formulas))
        if len(tail) > limit // 3:
            tail = tail[:limit // 3].rstrip() + "\n(more formulas are not shown)"
    if callable(scrub):
        body, tail = scrub(body), scrub(tail)
    room = max(0, limit - len(tail))
    if len(body) > room:
        body = body[:max(0, room - 40)].rstrip() + "\n(the rest of the topic is not shown)"
    if given:
        body = f"{body}\n\n{given}".strip()
    return body + tail


#: Where the topic's words win over FI's own defaults, and where they never do.
PRECEDENCE = ("For what to vary, which values, how many runs, how long a run may take, how many code files there are and "
              "the page limit, the topic's words hold over FI's other instructions; FI's checks, its tests and its rules "
              "about results always apply, whatever the topic says")


#: The most characters the checklist shown to the plan may take (each item carries the topic's own sentence for it).
CHECKLIST_LIMIT = 4200


def checklist_block(req: Any, *, limit: int = CHECKLIST_LIMIT, topic: Any = "") -> str:
    """The topic's requirements as plain lines the plan is shown before it is written (``""`` for an empty or failed
    reading): factors with their stated levels or range, quantities to report, stated formulas, the comparisons and
    constraints, each with the topic's own sentence for it (:func:`topic_sentence`; the reader's copied phrase when
    ``topic`` is not given), so a reader's short name never stands in for what the topic says. A factor the topic uses
    without comparing a result across it is said to be that, not a setting to vary. Never ``stated_results`` (a plan is
    not shown the answer). Pure; at most ``limit`` characters, what does not fit is counted in a last line."""
    if not isinstance(req, dict) or is_empty(req):
        return ""

    shown: dict[str, str] = {}

    def said(stated: Any = "", text: Any = "") -> str:
        words = quotable(topic, req, stated, text)
        if not words:
            return ""
        if words in shown:  # a sentence quoted in full above is named by its mark
            return f" — the topic {shown[words]}"
        shown[words] = f"[T{len(shown) + 1}]"
        return f" — the topic {shown[words]}: “{words}”"

    lines: list[str] = []
    for index, item in enumerate(req.get("factors") or []):
        if not isinstance(item, dict) or not item.get("name"):
            continue
        mark = _item_id("factors", index)
        levels = item.get("levels") or []
        rng = item.get("range") or []
        if levels:
            listed = ", ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in levels[:10])
            detail = f": {listed}" + (f" (and {len(levels) - 10} more)" if len(levels) > 10 else "")
        else:
            detail = f": {rng[0]:g} to {rng[1]:g}" if len(rng) == 2 else ""
        if compared(req, item):
            lines.append(f"- {mark}: vary or compare {item['name']}{detail}{said(item.get('stated'))}")
        else:
            lines.append(f"- {mark}: use {item['name']}{detail} as the topic states it, in every run; the topic compares no result "
                         "across it, so it is not a setting of `protocol.grid` (all its values together in each run go in "
                         f"`protocol.in_each_run`){said(item.get('stated'))}")
    for index, item in enumerate(req.get("quantities") or []):
        if isinstance(item, dict) and item.get("name"):
            lines.append(f"- {_item_id('quantities', index)}: report {item['name']}{said(item.get('stated'))}")
    for index, item in enumerate(req.get("formulas") or []):
        if isinstance(item, dict) and item.get("text"):
            name = str(item.get("name") or "").strip()
            lines.append(f"- {_item_id('formulas', index)}: formula{' ' + name if name else ''}: {str(item['text'])[:160]}")
    for item in req.get("comparisons") or []:
        if isinstance(item, dict) and item.get("what"):
            lines.append(f"- compare: {str(item['what'])[:200]}{said(text=item['what'])}")
    for text in req.get("constraints") or []:
        if not str(text).strip():
            continue
        words = quotable(topic, req, text=text)
        if not words:
            lines.append(f"- constraint: {str(text)[:160]}")
        elif words not in shown:  # the topic's own sentence in place of the reader's words
            lines.append(f"- constraint{said(text=text).replace(' — the topic', ', the topic', 1)}")
        else:  # its sentence is quoted above already
            lines.append(f"- constraint: {str(text)[:160]} (the topic {shown[words]})")
    head = ("What the topic asks for (each item must appear as a setting, a metric or an equation of the plan, "
            "or be named in `simplifications`). Also write `protocol.topic_map`: an entry for every setting the topic asks to "
            "vary or compare, with `item` (its id as listed below, such as `F1`) and `by` (`setting:<the key of that setting>`). "
            + PRECEDENCE + ":")
    out = [head]
    used = len(head)
    for i, line in enumerate(lines):
        if used + len(line) + 1 > limit - 40:
            out.append(f"(and {len(lines) - i} more)")
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)
