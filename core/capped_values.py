"""A result the study's code holds at a limit it returns itself (a cap or a floor): what FI knows and how it is written.

A study may return a limit for a value beyond it (a ratio above 10 is returned as 10, a time not reached within the run as
the run's length). A value equal to the limit then means "this much or more" ("or less"), never a measurement. The plan's
model answers, in the question FI asks after the plan (agents/plan_roles.md), which results are held so and at which limit;
FI writes it on the metric as ``capped_at`` (``{"max": 10, "why": ...}``, ``min`` for a floor). Nothing here reads a word
of a name or a label.

A value is "at its limit" when a trial's own value equals the limit (never one that only prints the same, 9.9996 is not
10). The mean of a setting with any trial at the limit is a bound of the true mean: "at least" for a cap, "at most" for a
floor. Every place that prints such a value (the paper's value keys, FI's tables, the table of every setting, the writer's
sheet) asks this module, so they cannot disagree.
"""

from __future__ import annotations

import math
from typing import Any

#: The key the answer is written under, on a protocol metric.
KEY = "capped_at"
AT_LEAST, AT_MOST = "at_least", "at_most"
#: How a value at its limit is written: the sign a table prints and the words prose uses.
SIGN = {AT_LEAST: "≥", AT_MOST: "≤"}
WORDS = {AT_LEAST: "at least", AT_MOST: "at most"}
#: Two numbers within this share of each other are one (a limit written 6 and a value returned 6.0000000001).
_TOL = 1e-9


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def limits(protocol: Any, metric: str) -> dict[str, float]:
    """``{"min": x, "max": y}`` (only the sides given) that the plan says the code returns for ``metric`` instead of a value
    beyond it; ``{}`` when it says none."""
    metrics = protocol.get("metrics") if isinstance(protocol, dict) else None
    for m in metrics if isinstance(metrics, list) else []:
        if isinstance(m, dict) and m.get("id") == metric and isinstance(m.get(KEY), dict):
            return {side: float(m[KEY][side]) for side in ("min", "max") if _number(m[KEY].get(side))}
    return {}


def _equal(a: float, b: float) -> bool:
    return abs(a - b) <= _TOL * max(1.0, abs(b))


def side(protocol: Any, metric: str, low: Any, high: Any) -> str:
    """``at_least`` when the largest of the values (``high``) is at the plan's cap of ``metric``, ``at_most`` when the smallest
    (``low``) is at its floor, else ``""``. ``None`` for a side the record does not hold."""
    got = limits(protocol, metric)
    if "max" in got and _number(high) and _equal(float(high), got["max"]):
        return AT_LEAST
    if "min" in got and _number(low) and _equal(float(low), got["min"]):
        return AT_MOST
    return ""


def of_values(protocol: Any, metric: str, values: list[float]) -> str:
    """:func:`side` of a list of trial values."""
    return side(protocol, metric, min(values), max(values)) if values else ""


def of_summary(protocol: Any, metric: str, summary: dict[str, Any] | None) -> str:
    """:func:`side` of one setting's summary (core/trial_table.py :func:`~core.trial_table.summary`: ``low``, ``high``)."""
    return side(protocol, metric, (summary or {}).get("low"), (summary or {}).get("high"))


def table_text(text: str, how: str) -> str:
    """A number as a table cell writes it when it is at its limit: the sign before it."""
    return f"{SIGN[how]} {text}" if how else text


def caption(protocol: Any, used: set[tuple[str, str]], name: Any = str) -> str:
    """The sentence a table's caption gets for the signs its cells carry (``used``: ``(result, side)`` of each result that has
    a cell at its limit), ``""`` when none. It names each result's own limit (the plan's); with more than one result under a
    sign, each limit follows its result's name (``name``: a result's id to the words the table calls it)."""
    parts = []
    for how, key in ((AT_LEAST, "max"), (AT_MOST, "min")):
        of = sorted({m for m, h in used if h == how})
        if not of:
            continue
        found = [(m, limits(protocol, m).get(key)) for m in of]
        given = [(m, x) for m, x in found if x is not None]
        if len({x for _m, x in given}) == 1:
            limit = f" of {given[0][1]:g}"
        elif given:
            limit = " (" + ", ".join(f"{name(m)}: {x:g}" for m, x in given) + ")"
        else:
            limit = ""
        parts.append(f"{SIGN[how]} marks a value the study's code held at its limit{limit}: the true value is {WORDS[how]} that")
    return "; ".join(parts) + "." if parts else ""


def decides(how: str, kind: str, ref: float | None, mean: float) -> bool:
    """Whether a mean held at the study's limit (``how``) still settles a comparison with a reference of ``kind`` (``bound``:
    at most, ``lower_bound``: at least, else a value): only a limit that the true value, beyond the mean, cannot cross back."""
    if ref is None:
        return True
    if how == AT_LEAST:
        return (kind == "bound" and mean > ref) or (kind == "lower_bound" and mean >= ref)
    return (kind == "lower_bound" and mean < ref) or (kind == "bound" and mean <= ref)
