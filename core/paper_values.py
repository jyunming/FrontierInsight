"""Result numbers FI fills in from its own records, so the paper's writer never types one.

The writer places a key such as ``{{v:Ea_rel_bias:sd @ noise_sigma=0.01, n_points=all | %}}``; FI computes it from the
trial record (``raw/trials.json``) and the frozen plan, rounds it once (:func:`fmt`), and wraps it so the key survives::

    <!-- fi:v {{v:Ea_rel_bias:sd @ noise_sigma=0.01, n_points=all | %}} -->0.8244%<!-- /fi:v -->

The grammar::

    {{v:<metric>[:<form>] @ <where> [| <op> <operand>] [| <reducer>] [| %]}}

    <where>    every axis the trials vary, as ``axis=<value>`` (one setting), ``axis=all`` (the trials of every setting
               of that axis pooled) or ``axis=each`` (kept apart, for a reducer)
    <form>     mean (default) | mean_ci | ci | pm | sd | sd_ci | se | n | count | failed | ref | corr:<metric2> |
               corr_ci:<metric2>
    <op>       diff (A - B) | ratio (A / B) | rel_diff (A / B - 1); the operand is ``ref``, ``@ <where2>`` (the same
               metric and form there) or ``<metric2>[:<form2>]`` (at the same where)
    <reducer>  min | max | range | max_abs | argmin | argmax | count_where:<word> (over the ``each`` axes);
               ``range:brief`` says how many settings gave a number where ``range`` names each
    vs         ``| vs ref`` or ``| vs <metric2>`` (a value the plan or each setting sets): the comparison itself, worded by
               FI setting by setting, e.g. ``below the <metric2> at all 5 values of sigma (at n = 20; 0.914 to 0.927 times
               it)``, a whole sentence where the key stands by itself (:func:`stands`); "consistent with" means the reference
               lies inside the measured value's 95% interval at that setting
    as         ``| as <words>``, with ``| vs`` and in a trend: the name of a quantity the plan gives no reader's name

A quantity the plan names and no trial returns, which the analysis works out across the settings (a threshold, a fit
parameter: one value for the whole study), is placed as ``{{v:<metric>}}`` with no ``@``: FI reads it from the result it
recorded for the run (``.fi/analysis_answers.json``, :func:`write_answers`), the value under that exact plan name and no
other. It has one form (the value, with ``| %`` for a percent); it has no settings to name.

Naming every axis is deliberate: a key that left one out would render a pooled number that reads like a per-setting
one. A key that leaves one out is filled only when one value could be meant (:func:`_with_every_axis`). Pooling is defined once: the trials of the matching settings are concatenated (Wilson interval for a yes/no
outcome, t interval otherwise, :mod:`core.trial_table`). An ``sd`` is never pooled over settings: the settings the code reads have
different spreads, so one SD over several is the spread of none of them and the key is not filled (name one setting, or
``sd @ <axis>=each | range`` for the SD setting by setting). Only cells that share their random draws are pooled, over the
draws. A setting whose values are names (methods, materials) is never pooled where the value differs between them: a mean over
the alternatives a study compares is no result of it (:func:`_refuse_mean_over_changing_axis`).

A key FI cannot fill (an unknown metric, form or axis value, an axis left out where several values could be meant, a record that lacks the data) renders
``not recorded`` and is reported as a :class:`Hit`; it is never filled with a guess. No number is read from the
analysis script's output except a plan metric no trial returns, by its exact name (above): the rest comes from the trials
and the plan.

Nothing here knows what a metric or an axis means; the names are the plan's.
"""

from __future__ import annotations

import ast
import bisect
import json
import logging
import math
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, NamedTuple

from . import capped_values as _capped
from . import extremes as _extremes
from . import frame_table as _frame_table
from . import in_run as _in_run
from . import metric_spec as _metric_spec
from . import optimise_search as _optimise_search
from . import reference_values as _refs
from . import results_by_setting as _rbs
from . import stats as _stats
from . import trial_table as _tt
from .run_manifest import distinct, freeze

_log = logging.getLogger(__name__)

NOT_RECORDED = "not recorded"
FORMS = ("mean", "mean_ci", "ci", "pm", "sd", "sd_ci", "se", "n", "count", "failed", "ref", "corr", "corr_ci")
#: Which statistic of the quantity each form renders: ``mean`` is the quantity's own value (alone or with its interval), the
#: others are a spread, a count, a reference or a correlation. The paper places a quantity when a key renders its ``mean``.
FORM_STATISTIC = {"mean": "mean", "mean_ci": "mean", "ci": "mean", "pm": "mean", "sd": "sd", "sd_ci": "sd", "se": "se",
                  "n": "count", "count": "count", "failed": "count", "ref": "reference", "corr": "corr", "corr_ci": "corr"}
#: What a form gives for the trials of several settings put together: a count of successes ("280 of 903") is their share.
_TOGETHER = {**FORM_STATISTIC, "count": "mean"}
#: A statistic in the words of a reason.
_STATISTIC_WORDS = {"mean": "mean", "sd": "SD", "se": "standard error", "corr": "correlation"}
OPS = ("diff", "ratio", "rel_diff")
#: The reducers whose result is a value of the quantity (its lowest, highest or widest); the others (``argmin``, ``argmax``,
#: ``count_where``) give a setting or a count.
VALUE_REDUCERS = ("min", "max", "range", "max_abs")
REDUCERS = ("min", "max", "range", "max_abs", "argmin", "argmax", "count_where")
VS = "vs"
#: The words of the writer's for a quantity the plan gives no reader's name (``| as <words>``), printed where FI's text names it.
AS = "as"
#: The most characters of such words.
MAX_AS = 80
#: ``| range:brief``: a range for a table of FI's: over the settings the quantity was run at together with the ones the key
#: names (a grid need not hold every combination), saying at how many of them it gave a number instead of naming each that gave none.
RANGE_BRIEF = "brief"
#: The forms ``vs`` can judge, and the interval form it judges them by (a comparison is decided by the interval, never by a
#: fixed tolerance).
_VS_INTERVAL = {"mean": "mean_ci", "sd": "sd_ci", "corr": "corr_ci"}
#: The forms that are a statistic with its interval already: for ``| vs`` each is the statistic it carries the interval of.
_VS_WITH_INTERVAL = {"mean_ci": "mean", "sd_ci": "sd", "corr_ci": "corr"}
#: Forms that are one number, so an op or a reducer can work on them.
_SCALAR = frozenset({"mean", "sd", "se", "n", "failed", "ref", "corr"})
_INTERVAL_FORMS = frozenset({"mean_ci", "ci", "pm", "sd_ci", "corr_ci"})
#: The rendered text a key opens and closes with (markers never nest).
_OPEN = "<!-- fi:v {{{{v:{key}}}}} -->"
CLOSE = "<!-- /fi:v -->"
_MARK = re.compile(r"<!-- fi:v \{\{v:(.*?)\}\} -->(.*?)<!-- /fi:v -->", re.S)
#: A math span that holds keys: the span as the writer wrote it (keys in it) in the opening marker, the filled span between.
SPAN_OPEN = "<!-- fi:v-span {original} -->"
SPAN_CLOSE = "<!-- /fi:v-span -->"
_SPAN = re.compile(r"<!-- fi:v-span (.*?) -->(.*?)<!-- /fi:v-span -->", re.S)
#: A key as the paper holds it. No bound on its length: a key names every axis of the trials (``=all`` for one it pools), so a
#: study of many settings has keys of any length, FI's own among them; a bounded pattern left such a key unread, so it was
#: neither filled nor said to be "not recorded" and printed as raw text.
_PLACEHOLDER = re.compile(r"\{\{v:([^{}]+)\}\}")
#: What is left of a key after :data:`_PLACEHOLDER` has read every key it can (a brace inside it, spaces before ``v:``, no
#: closing braces on its line): a key all the same, which reads "not recorded" and never prints raw (:func:`stray_keys`). It
#: ends at its closing braces, else before the next marker on its line (a value FI filled there stays whole), else at the end
#: of the line.
_STRAY = re.compile(r"\{\{[\s{]*v\s*:((?:(?!<!--)[^\n])*?)(\}\}+|(?=<!--)|$)", re.M)
#: A number of the method FI computes from the plan's own numbers: the writer types ``{{calc:1 - alpha / 2}}``, FI keeps it
#: as the key ``calc:1 - alpha / 2`` (filled, marked and taken out like every other key) and shows it to the writer as typed.
CALC = "calc:"
#: ``{{trend:<result> over <axis> @ ...}}`` and ``{{comparison:<result> <form> vs <result> <form> @ ...}}`` are keys of the same
#: kind (:mod:`core.trend`): the direction and size of a change along a setting, and one result against another inside each
#: setting. Typed like ``calc``, kept as ``{{v:trend:...}}``.
TREND = "trend:"
COMPARISON = "comparison:"
_CALC_TYPED = re.compile(r"\{\{\s*(calc|trend|comparison)\s*:\s*([^{}\n]+?)\s*\}\}")  # no length bound, as for a key
_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


class _Unfilled(Exception):
    """A key the records cannot support; the message is the reason. ``fact`` is the reason without the words that tell the
    writer how to change the key (what anyone else is told); ``""`` when the whole reason is the fact. ``pools``: the setting
    whose values the key must not average over, when that is the reason (:func:`_instead` then finds the keys that fill)."""

    def __init__(self, reason: str = "", fact: str = "", pools: str = "") -> None:
        super().__init__(reason)
        self.fact = fact
        self.pools = pools


def _not_there(here: str, why: _Unfilled, more: str = "") -> _Unfilled:
    """``why`` as the reason of a key over several settings, one of which (``here``) has it."""
    at = f"not computable at {here}: "
    return _Unfilled(f"{at}{why}{more}", at + why.fact if why.fact else "", pools=why.pools)


class _NoNumbers(_Unfilled):
    """A setting whose every trial gave no number (undefined, crashed): a key over several settings may leave it out."""


# --- rounding: one function ---------------------------------------------------------------------------------------


def _clean(text: str) -> str:
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def sig(x: float, digits: int = 4) -> str:
    """``x`` to ``digits`` significant figures, trailing zeros kept (6.050, not 6.05: the zero is precision)."""
    if x == 0:
        return "0"
    if not math.isfinite(x):
        raise _Unfilled("the value is not a finite number")
    exp = math.floor(math.log10(abs(x)))
    if exp >= 6 or exp < -4:
        return f"{x:.{digits - 1}e}"
    rounded = float(f"{x:.{digits - 1}e}")  # 0.99996 rounds up to 1: the exponent is that of the rounded number
    exp = math.floor(math.log10(abs(rounded)))
    place = exp - (digits - 1)
    return _clean(f"{round(x, -place):.{max(0, -place)}f}")


#: The digits a float holds, as a share of a number: two numbers no further apart are one number.
ROUNDING = 10.0 ** -sys.float_info.dig


def difference(a: float, b: float) -> float:
    """``a - b``, and 0 when the two are one number to the digits a float holds (:data:`ROUNDING`): what is left of
    the subtraction is then the rounding of how each was worked out (1/3 and 1 - 2/3 are 5.6e-17 apart), no result. The
    size is read from ``a`` and ``b`` themselves, so a small difference of small numbers stays."""
    return 0.0 if math.isclose(a, b, rel_tol=ROUNDING) else a - b


def _shift(x: float, scale: float) -> float:
    """``x * scale`` in decimal, so a percent (x 100) adds no float noise to a value the record holds."""
    from decimal import Decimal
    return float(Decimal(repr(float(x))) * Decimal(repr(float(scale)))) if scale != 1.0 else x


#: An exact result that is not a whole number is printed in full up to this many significant digits (0.52817, a share of
#: counts); one that needs more is a computed real number whose last digits are the machine's, not the study's.
_EXACT_DIGITS = 6


def exact_text(x: float) -> str:
    """``x`` as a paper prints a result with no spread: an integer-valued number in full, any other in full when that takes
    at most ``_EXACT_DIGITS`` significant digits, else at four significant figures like every other value without an
    interval (sixteen digits in a sentence claim a precision no study has; ``paper/results_by_setting.csv`` keeps them)."""
    if not math.isfinite(x):
        raise _Unfilled("the value is not a finite number")
    if x == int(x):
        return str(int(x))
    full = repr(float(x))
    if len(re.sub(r"e.*", "", full).replace(".", "").strip("-0")) > _EXACT_DIGITS:
        return _clean(sig(float(x), 4))
    return _clean(full)


def _rounding_changes(x: float) -> bool:
    """Whether four significant figures would change the value the record holds for ``x`` (14281 is not 14280; 0.1160 and 50.00
    are held by four figures already). Float noise (50.00000000000001) is not a digit the record holds."""
    if not math.isfinite(x):
        return False
    x = float(f"{x:.12g}")
    return float(sig(x, 4)) != x


def declared_exact(rec: "Records", metric: str) -> bool | None:
    """What the plan says of ``metric``: ``True`` (a number with no error at all: a count, a share of counts or a value
    computed exactly; of a largest or smallest, every candidate such a value), ``False`` (a measurement), ``None`` (the
    plan does not say: a plan written before ``exact`` existed)."""
    metrics = rec.protocol.get("metrics") if isinstance(rec.protocol, dict) else None
    for m in metrics if isinstance(metrics, list) else []:
        if isinstance(m, dict) and m.get("id") == metric and isinstance(m.get("exact"), bool):
            return m["exact"]
    return None


def _exact_kind(rec: "Records", metric: str, cells: list[dict[str, Any]], values: list[float]) -> str | None:
    """How ``metric``'s value here is written when no trial differs from another: ``"exact"`` (the plan says it is a count or a
    share of counts, and FI's own record agrees: every trial of every setting gave the same value) is written as
    the record holds it. A plan that does not say (written before ``exact`` existed) gets ``"whole"``: a value every trial gave
    identically that is a whole number is never rewritten as another whole number (14281 is not 14280); any other value keeps
    four figures. A plan that says it is a measurement is believed (``None``)."""
    said = declared_exact(rec, metric)
    if said is False or not values:
        return None
    if not (all(len(set(_trials([c], metric))) <= 1 for c in cells) and len(set(values)) == 1):
        if said:
            _log.warning("[paper_values] %s is declared exact, but its trials differ: it is written as a measured value", metric)
        return None
    if said:
        return "exact"
    return "whole" if values[0] == int(values[0]) else None


def interval_places(value: float, lower: float, upper: float) -> tuple[str, str, str]:
    """``(value, lower, upper)`` all to one decimal place: that of the larger half-width at two significant figures."""
    half = max(value - lower, upper - value, 0.0)
    if half <= 1e-12 * abs(value):  # none, or only the rounding of the machine's own numbers
        return sig(value, 6), sig(lower, 6), sig(upper, 6)
    place = math.floor(math.log10(half)) - 1
    if math.floor(math.log10(round(half, -place))) - 1 > place:  # 0.0996 rounds up to 0.10
        place += 1
    decimals = max(0, -place)
    return tuple(_clean(f"{round(x, -place):.{decimals}f}") for x in (value, lower, upper))  # type: ignore[return-value]


@dataclass
class Measured:
    """A computed number as FI holds it, before it is written: ``kind`` says which rounding it gets."""

    value: float
    kind: str = "plain"  # plain | ratio | int | count | interval | words | over_settings (n = settings, one run each) | exact | whole
    lower: float | None = None
    upper: float | None = None
    method: str = ""  # "95% Wilson interval"
    n: int | None = None  # trials behind it
    draws: int | None = None  # the different random draws behind it, when the settings share their draws
    successes: int | None = None
    words: str = ""
    symmetric: bool = False  # a t interval: ``pm`` may print it as value +/- half-width
    parts: list[float] = field(default_factory=list)  # a range's two ends
    note: str = ""  # words that follow the value: the settings a reducer left out because they have no number
    #: The different settings a mean pools whose own means differ at the places printed (:func:`_pooled_settings`); 0
    #: for a mean at one setting, or over settings that all give one value. ``fmt`` then says it is a mean over them.
    settings: int = 0
    #: ``(trials that gave a value, trials that were to give one)`` when some gave none (:func:`_gave`), else ``None``: a mean
    #: over the runs that reached a threshold is not the mean of all of them, and the words after the value say so.
    gave: tuple[int, int] | None = None
    #: What ``gave`` counts: ``settings`` when several settings are pooled and each ran once (:func:`_gave_by`).
    gave_by: str = "trials"
    #: An at-least value whose words say the design the candidate it comes from ran at (:func:`_point_words`): the words
    #: after the value then speak of the other candidates (:func:`_design_tail`), never of that one.
    own_design: bool = False
    #: A bound over two or more candidates judged together: its note says how, and the paper's text leaves that to the
    #: supplement (:attr:`Value.brief`).
    judged: bool = False
    #: Of a value picked among two or more candidates: its note without how it was picked, which the paper says once
    #: (:func:`bounds_sentence`) and the supplement for each; ``None`` for any other value.
    brief_note: str | None = None
    #: Of a range over a declared extreme's settings: the ``how`` of the setting each end of ``parts`` comes from, so an
    #: end that is an "at least" ("at most") is rounded outward (:func:`core.extremes.outward`), a point to the nearest.
    sides: list[str] = field(default_factory=list)
    #: Of an interval of no width, since every trial gave the same number: the kind the number alone is written as. A
    #: check that compares the interval with another value still reads its (equal) ends.
    same: str = ""
    #: ``at_least`` / ``at_most`` when a trial's value is the limit the study's code returns for one beyond it (a cap, a
    #: floor; core/capped_values.py): the number is then a bound of the true value, and ``fmt`` says so in words.
    bound: str = ""


def bound_after(m: Measured) -> str:
    """The words that stay after a bound's number inside math, where the number stands alone (``fmt`` with ``bare``)."""
    return f" ({_capped.WORDS[m.bound]} this value)" if m.bound and m.kind not in ("int", "count") else ""


def gave_words(gave: tuple[int, int], by: str = "trials") -> str:
    return f"{gave[0]} of {gave[1]} {by} gave a value"


#: The ``method`` of an interval that no random draw stands behind: a value of a study without randomness, or one that is the
#: same in every trial, with the error the code gave or FI measured for it (a grid step, a refinement). It is never called a confidence interval.
NUMERICAL_ERROR = "numerical error"


def ci_name(method: str) -> str:
    """How an interval is named for a reader: its level and "CI", with the kind only where a reader needs it ("Wilson" for a
    proportion, "chi-square" for a spread, "Fisher" for a correlation). What FI did to get it (the plan declared or did not
    declare a proportion, the draws the settings share, the estimator) stays in the records."""
    level = re.match(r"\s*(\d+(?:\.\d+)?)\s*%", method or "")
    kind = next((k for k in ("Wilson", "chi-square", "Fisher") if k in (method or "")), "")
    return f"{level.group(1) if level else '95'}% " + (kind + " " if kind else "") + "CI"


def fmt(m: Measured, form: str = "mean", percent: bool = False, bare: bool = False) -> str:
    """The one rounding function. A value with an interval: the larger half-width at two significant figures, the value
    and both ends to that place; the ends are always written out, and ``+/-`` only for a symmetric (t) interval under
    ``pm``. A value without an interval: four significant figures, trailing zeros kept; a ratio three; a count exact.
    A mean over several settings that differ (``m.settings``) says so, with or without its interval; the number alone
    (``bare``), the interval's ends (``ci``) and ``pm`` do not."""
    if m.kind == "words":
        return m.words
    if m.bound and not bare and m.kind not in ("int", "count"):
        return f"{_capped.WORDS[m.bound]} " + fmt(replace(m, bound=""), form, percent, bare)
    if m.same:
        return fmt(Measured(m.value, m.same), form, percent, bare)
    if m.kind == "int":
        return f"{int(m.value)}"
    if m.kind in ("exact", "whole"):  # every trial gave this one value: it is printed as the record holds it (a percent shifts the point)
        v = _shift(m.value, 100.0) if percent else m.value
        # an exact result (the plan says so and every trial holds it) is written as the record holds it, nothing rounds it
        return (exact_text(v) if m.kind == "exact" or _rounding_changes(v) else sig(v, 4)) + ("%" if percent else "")
    if m.kind == "count":
        return f"{m.successes} of {m.n}"
    scale = 100.0 if percent else 1.0
    tail = "%" if percent else ""
    if m.kind == "over_settings":
        if bare:
            return f"{sig(m.value * scale, 4)}{tail}"
        return f"{sig(m.value * scale, 4)}{tail} (mean over {m.n} settings, one {m.words or 'run'} each)"
    if m.kind == "interval":
        assert m.lower is not None and m.upper is not None
        v, lo, hi = interval_places(m.value * scale, m.lower * scale, m.upper * scale)
        if bare:
            return f"{v}{tail}"
        if form == "ci":
            return f"{lo}{tail} to {hi}{tail}"
        if form == "pm":
            said = f" ({NUMERICAL_ERROR})" if m.method == NUMERICAL_ERROR else ""  # beside a bare ± a reader takes a 95% interval
            if m.symmetric:
                return f"{v}{tail} ± {interval_places(0.0, -(m.upper - m.value) * scale, (m.upper - m.value) * scale)[2]}{tail}{said}"
            return f"{lo}{tail} to {hi}{tail}{said}"
        # what "shared draws" are, and that an interval takes in the gap its value was found in, is said once
        # (:func:`intervals_sentence`): beside every number the words were longer than the results
        trials = (f"; {m.n} trial{'' if m.n == 1 else 's'}" if m.n else
                  f"; {m.draws} {SHARED_DRAWS}" if m.draws else "")
        if m.gave:
            trials = f"; {gave_words(m.gave, m.gave_by)}" if m.n in (None, 0, m.gave[0]) else f"{trials}; {gave_words(m.gave, m.gave_by)}"
        elif m.method == NUMERICAL_ERROR and m.n:
            trials = f"; the same in all {m.n} trials"
        over = f"mean over {m.settings} settings; " if m.settings > 1 and not bare else ""
        if m.method == NUMERICAL_ERROR:
            return f"{v}{tail} ({over}{lo}{tail} to {hi}{tail} with its {NUMERICAL_ERROR}{trials})"
        return f"{v}{tail} ({over}{ci_name(m.method)} {lo}{tail} to {hi}{tail}{trials})"
    digits = 3 if m.kind == "ratio" else 4
    text = sig(m.value * scale, digits) + tail
    if bare or m.kind not in ("plain", "exact", "whole"):
        return text
    said = ([f"mean over {m.settings} settings"] if m.settings > 1 and m.kind == "plain" else []) + ([gave_words(m.gave, m.gave_by)] if m.gave else [])
    return f"{text} ({'; '.join(said)})" if said else text


# --- the key ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pick:
    """What a key says about one axis: ``kind`` is ``value``, ``all`` or ``each``."""

    kind: str
    value: Any = None


@dataclass(frozen=True)
class Key:
    metric: str
    form: str
    where: dict[str, Pick]
    op: str = ""
    operand: str = ""  # "ref" | "where" | "metric"
    operand_where: dict[str, Pick] | None = None
    operand_metric: str = ""
    operand_form: str = "mean"
    reducer: str = ""
    word: str = ""  # count_where:<word>; range:brief (how many settings gave a number, not which gave none)
    percent: bool = False
    form_arg: str = ""  # corr:<metric2>
    said: str = ""  # | as <words>: the name of a quantity the plan gives none (:func:`own_words`)
    text: str = ""


@dataclass(frozen=True)
class Hit:
    """A key FI could not fill; the writer fixes the key in the next round."""

    key: str
    reason: str
    #: The reason without the writer's instruction (:class:`_Unfilled` ``fact``): why FI holds no value, as a reader other
    #: than the writer is told it; ``""`` when the reason is all fact (:meth:`fact_text`).
    fact: str = field(default="", compare=False, repr=False)
    #: The setting whose values the key must not average over (:class:`_Unfilled` ``pools``); ``""`` for any other reason.
    pools: str = field(default="", compare=False, repr=False)

    def text(self) -> str:
        return f"{placeholder(self.key)} is {NOT_RECORDED}: {self.reason}"

    def fact_text(self) -> str:
        """Why FI holds no value, without how the writer would change the key."""
        return self.fact or self.reason


@dataclass
class Value:
    key: str
    text: str
    hit: Hit | None = None
    numbers: list[float] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)
    bare: str = ""  # the value alone, with none of the words that qualify it: what goes inside math or code
    #: FI's own words end the text (a bracket, or the words of the design the rows ran at): where the writer's next sentence
    #: begins right after the mark, the sentence is FI's to close (:func:`closed`).
    words_end: bool = field(default=False, compare=False, repr=False)
    #: The words that qualify the value, which FI writes after the math span the bare value stands in (never inside it):
    #: what a declared largest's value says beside it, its interval, its "at least" or the higher designs found.
    after: str = ""
    #: What the paper's text prints when that is shorter than :attr:`text`: an "at least" ("at most") over several
    #: candidates as the bound alone, a picked value without how it was picked, and no word that some of the settings read
    #: ran at the starting design (the Run paragraph counts those once). Forty words after each number made an abstract
    #: nobody could read.
    brief: str = ""
    #: :attr:`brief` leaves out how the value was judged or picked: the supplement says it (:func:`bounds_list`).
    aside: bool = field(default=False, compare=False, repr=False)

    def in_text(self) -> "Value":
        """The value as the paper's text prints it (:attr:`brief`), else as it is."""
        if not self.brief:
            return self
        return replace(self, text=self.brief, brief="", after=self.brief[len(self.bare):] if self.aside else self.after,
                       words_end=bool(self.bare) and (self.brief.endswith(")") or (self.aside and not self.brief.endswith(self.bare))))

    @property
    def filled(self) -> bool:
        return self.hit is None

    @property
    def marked(self) -> str:
        return _OPEN.format(key=self.key) + self.text + CLOSE


def _number(text: str) -> Any:
    if re.fullmatch(r"[+-]?0\d+", text):
        return text  # a setting named with a leading zero ("01", a transition between two levels) is text, not the number 1
    try:
        return int(text) if re.fullmatch(r"[+-]?\d+", text) else float(text)
    except ValueError:
        return text


def _where(text: str) -> dict[str, Pick]:
    out: dict[str, Pick] = {}
    for part in (p for p in text.split(",") if p.strip()):
        axis, eq, value = part.partition("=")
        axis, value = axis.strip(), value.strip()
        if not eq or not axis or not value:
            raise _Unfilled(f"'{part.strip()}' is not axis=value, axis=all or axis=each")
        if axis in out:
            raise _Unfilled(f"axis {axis} is named twice")
        out[axis] = Pick(value) if value in ("all", "each") else Pick("value", _number(value))
    return out


def _metric_form(text: str) -> tuple[str, str, str]:
    metric, _, form = text.strip().partition(":")
    form = form.strip() or "mean"
    base, _, arg = form.partition(":")
    if base not in FORMS:
        raise _Unfilled(f"unknown form '{base}' (the forms are {', '.join(FORMS)})")
    if (base in ("corr", "corr_ci")) != bool(arg.strip()):
        raise _Unfilled("corr and corr_ci name the other metric as corr:<metric>; no other form takes an argument")
    if not metric.strip():
        raise _Unfilled("no metric")
    return metric.strip(), base, arg.strip()


def _grammar(text: str) -> str:
    """A key's text as its grammar reads it. A key written in a Markdown table cell escapes its pipe (``\\|``), since a raw
    ``|`` there ends the cell; that escape is the key's own ``|``. The key itself keeps the text as typed."""
    return text.replace("\\|", "|")


def own_words(part: str) -> str:
    """The words of ``as <words>``: what FI prints for a quantity the plan gives no reader's name. They stand inside FI's own
    mark, where no check of typed numbers looks, so that check's own reading refuses a number here (a whole number up to 10
    in a formula, ``$1-1/R$``, is none)."""
    from . import typed_numbers as _typed

    words = " ".join(part.partition(" ")[2].split())
    if not words or len(words) > MAX_AS or "--" in words:
        raise _Unfilled(f"| {AS} takes the quantity's name in a few plain words (at most {MAX_AS} characters)")
    typed = [n.token for n in _typed.numbers(f"{AS} {words}") if not _typed.allowed(n, frozenset())]
    if typed:
        raise _Unfilled(f"the words after | {AS} type a number ({', '.join(typed)}); name the quantity without it")
    return words


def parse(text: str) -> Key:
    """The key of a placeholder (``{{v:...}}`` or the text inside it); raises :class:`_Unfilled` with the reason."""
    body = text.strip()
    if body.startswith("{{"):
        body = body[2:-2] if body.endswith("}}") else body[2:]
    if body.startswith("v:"):
        body = body[2:]
    segments = [s.strip() for s in _grammar(body).split("|")]
    head, at, where = segments[0].partition("@")
    metric, form, arg = _metric_form(head)
    # with no '@' no axis is named: filled when one number only can be meant (:func:`_with_every_axis`)
    kw: dict[str, Any] = {"metric": metric, "form": form, "where": _where(where) if at else {}, "form_arg": arg}
    for seg in segments[1:]:
        if seg == "%":
            kw["percent"] = True
            continue
        word, _, rest = seg.partition(" ")
        if word == AS:
            kw["said"] = own_words(seg)
            continue
        if word in OPS or word == VS:
            if kw.get("op"):
                raise _Unfilled("at most one op")
            kw["op"] = word
            rest = rest.strip()
            if word == VS and re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?%?", rest):
                raise _Unfilled(
                    f"vs {rest}: FI does not compare with a number typed into a key. Compare with the plan's own reference "
                    f"with | vs ref; or, if {rest} comes from the plan's numbers, write it with {{{{calc:EXPR}}}} in words "
                    f"next to the value")
            if rest == "ref":
                kw["operand"] = "ref"
            elif rest.startswith("@"):
                kw.update(operand="where", operand_where=_where(rest[1:]))
            elif rest:
                m2, f2, a2 = _metric_form(rest)
                kw.update(operand="metric", operand_metric=m2, operand_form=f2 + (f":{a2}" if a2 else ""))
            else:
                raise _Unfilled(f"{word} needs an operand: ref, @ <where> or <metric>")
            continue
        name, _, arg2 = seg.partition(":")
        if name.strip() in REDUCERS:
            if kw.get("reducer"):
                raise _Unfilled("at most one reducer")
            if (name.strip() == "count_where") != bool(arg2.strip()) and not (
                    name.strip() == "range" and arg2.strip() == RANGE_BRIEF):
                raise _Unfilled("count_where takes a word (count_where:<word>), no other reducer does")
            kw.update(reducer=name.strip(), word=arg2.strip())
            continue
        raise _Unfilled(f"unknown part '{seg}' (an op {', '.join(OPS)}, {VS}; a reducer {', '.join(REDUCERS)}; or %)")
    if kw.get("said") and kw.get("op") != VS:
        raise _Unfilled(f"| {AS} names a quantity in a text FI words (| {VS}, {TREND}); this key prints a number alone")
    if kw.get("op") == VS and (kw.get("reducer") or kw.get("percent")):
        raise _Unfilled("vs already gives the whole comparison in words; add no reducer and no %")
    if kw.get("op") == VS and kw.get("operand") == "where":
        raise _Unfilled("vs compares with ref or with a value each setting sets (vs ref, vs <metric>), not with another setting")
    return Key(text=body, **kw)


# --- the records --------------------------------------------------------------------------------------------------


@dataclass
class Records:
    """What a key is computed from: the cells of ``raw/trials.json`` that carry metrics (a cell with none is an empty
    per-value record of a study that compares values inside each run, and is never counted), the frozen plan, and the
    axes nothing reads (their cells are pooled and their copies counted once, as :func:`core.results_by_setting.distinct`)."""

    cells: list[dict[str, Any]]
    protocol: dict[str, Any] | None = None
    unread: tuple[str, ...] = ()
    #: The quantities FI left out of the results (name -> the check's note); no key reads one (:func:`left_out_of`).
    left_out: dict[str, str] = field(default_factory=dict)
    #: The quantities kept although their values break a bound the plan only expected (name -> FI's note,
    #: core/result_checks.py ``kept_bound_breaks``): each value a key fills of one carries FI's mark (:func:`resolve`).
    bound_breaks: dict[str, str] = field(default_factory=dict)
    #: The plan's quantities that no trial returned and the analysis recorded one value for (name -> value): placed without
    #: settings, ``{{v:<name>}}`` (:func:`write_answers`).
    answers: dict[str, float] = field(default_factory=dict)
    #: The same kind of quantity when the analysis ran more than once (one run per replicate seed) and gave different values:
    #: name -> [(run, value)]. No single value stands for the study, so no key fills it (:meth:`fillable`).
    by_run: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    _refs_cache: dict[str, Any] = field(default_factory=dict)
    _alias_cache: dict[str, str] | None = None
    #: The topic as the person wrote it: its numbers may be used in a ``{{calc:...}}``, as they may be typed.
    topic: str = ""
    #: What :meth:`axes`, :meth:`metrics`, :meth:`in_run_axes` and :meth:`carrying` found, worked out once (the cells
    #: never change; the axes depend on ``unread`` too). A study with values compared inside each run has a record per
    #: value: a real one had 455,292, and each key worked these out again over all of them.
    _derived: dict[Any, Any] = field(default_factory=dict)
    #: The seed each trial ran on, from FI's ledger: ``{setting key: {trial number: seed}}``. Empty without a ledger.
    seeds: dict[str, dict[int, int]] = field(default_factory=dict)
    #: Whether the trials drew random numbers, from the harness row of each trial (``drew``): ``False`` when none did (the
    #: results are deterministic), ``True`` when all did, ``None`` when the record does not say or the trials differ.
    drew: bool | None = None

    def is_proportion(self, metric: str) -> bool:
        """Whether ``metric`` is a proportion: the plan declares it one, or does not name it and it is a yes/no outcome of each trial
        by the whole record (:func:`core.frame_table.yes_no_results`). Only then does it get a binomial interval."""
        if "proportions" not in self._derived:
            self._derived["proportions"] = _metric_spec.proportion_ids(self.protocol) | (
                _frame_table.yes_no_results(self.cells) - _tt.declared_results(self.protocol))
        return str(metric) in self._derived["proportions"]

    def seeds_of(self, cell: dict[str, Any]) -> dict[int, int]:
        """The seeds of the trials behind ``cell``. The record of a value compared inside each run is the run's own
        setting with that value added to its key; the trials, and so the seeds, are the setting's."""
        key = str(cell.get("key"))
        if key not in self.seeds and isinstance(cell.get("level"), dict) and cell["level"]:
            level = "," + _in_run.level_key(cell["level"])  # a name or a value may hold a comma itself
            key = key[: -len(level)] if key.endswith(level) else ",".join(key.split(",")[: -len(cell["level"])])
        return self.seeds.get(key, {})

    def share_draws(self, cells: list[dict[str, Any]]) -> bool:
        """Whether two of ``cells`` ran a trial on the same seed (FI's ledger): their trials are then not independent
        repeats, so one interval over all their trials would be narrower than the data allow."""
        used: set[int] = set()
        for c in cells:
            mine = set(self.seeds_of(c).values())
            if used & mine:
                return True
            used |= mine
        return False

    def _once(self, name: str, make: Any) -> Any:
        key = (name, self.unread)
        if key not in self._derived:
            self._derived[key] = make()
        return self._derived[key]

    def fillable(self) -> set[str]:
        """The names a key can fill: the quantities the trials recorded and the analysis's single recorded values, never
        one FI left out. The one set the sheet, the keys and the review's check of what the paper places all use."""
        return {m for m in (*self.metrics(), *self.answers) if m not in self.left_out and self._fills(m)}

    def _fills(self, metric: str) -> bool:
        """Whether at least one key for ``metric`` fills (:meth:`filling_key`)."""
        return self.filling_key(metric) is not None

    def filling_key(self, metric: str, at: dict[str, Any] | None = None) -> Value | None:
        """The first key for ``metric`` that fills, as :func:`resolve` fills it (the quantity pooled over every setting
        first, then each setting a trial recorded, then its range over the settings); ``None`` when none does (every value
        is missing or not a number).

        ``at`` (the plan's map of a topic quantity: ``{setting: value}``, the setting the topic asks the quantity at) gives
        exactly one key, :meth:`asked_value`'s. It fills or it is ``None``; it never falls back to the mean over every
        setting or to another setting. Without ``at`` the key shows how one is written; what answers a quantity asked at no
        setting is :meth:`answer_keys`'s, never the first setting that fills."""
        if at:
            got = self.asked_value(metric, at)
            return got if got.filled else None
        if metric in self.answers:
            got = resolve(placeholder(metric), self)
            return got if got.filled else None
        axes = {a: vs for a, vs in self.axes().items()}
        tries = [{a: Pick("all") for a in axes}]
        seen: set[str] = set()
        for c in self.carrying(metric):
            # a setting this quantity was not run along (another result's) is pooled: a key names every setting of the study
            where = {a: c["cell"].get(a, Pick("all")) for a in axes}
            mark = json.dumps({a: v for a, v in where.items() if not isinstance(v, Pick)}, default=str, sort_keys=True)
            if mark not in seen and all(isinstance(v, Pick) or _addressable(v) for v in where.values()):
                seen.add(mark)
                tries.append(where)
        short = self.aliases()
        for where in tries:
            got = resolve(_line_key(metric, "mean", where, short), self)
            if got.filled:
                return got
        return self._worked_out_range(metric, {})  # settings no key can name (a list of numbers): its range over them

    #: The most values of one setting a quantity asked at no setting is given a row for (:meth:`answer_keys`).
    MAX_ROWS_PER_QUANTITY = 20

    def answer_keys(self, metric: str, at: dict[str, Any] | None = None) -> list[Value]:
        """The keys that answer a quantity the topic asks for: the one at the setting it asks (``at``), or the value over
        every setting; when that is refused because the quantity changes along one setting alone, its value at each value of
        that setting. ``[]`` when it changes along several settings or along one of more values than a table row each
        suits, or when no key fills: the first setting of the record is not the answer to a quantity asked at none. A
        quantity worked out from each setting's runs together (:meth:`worked_out`) is answered from its smallest to its
        largest value over the settings, never with a mean of them: a mean count or share is no setting's value."""
        spread = self._worked_out_range(metric, at or {}) if metric in self.worked_out() else None
        if spread is not None:
            return [spread]
        first = self.filling_key(metric, at)
        if first is None or at or metric in self.answers:
            return [first] if first is not None else []
        pooled = self.asked_value(metric, {})
        if pooled.filled:
            return [pooled]
        for axis in self.varied():
            values = self.values_of(metric, axis)
            if 1 < len(values) <= self.MAX_ROWS_PER_QUANTITY:
                got = [self.asked_value(metric, {axis: v}) for v in values]
                if all(g.filled for g in got):
                    return got
        return []

    def _worked_out_range(self, metric: str, at: dict[str, Any]) -> Value | None:
        """The smallest to largest value of ``metric`` over the settings that ``at`` leaves open; ``None`` when they have
        one value (its own key says it) or the range does not fill."""
        where, _why = self._at_where(metric, at)
        if where is None:
            return None
        held = {a for c in self.carrying(metric) for a in c["cell"]}
        each = {a: Pick("each") if isinstance(p, Pick) and a in held else p for a, p in where.items()}
        got = resolve(_line_key(metric, "mean", each, self.aliases())[:-2] + " | range}}", self)
        return got if got.filled and len(set(got.numbers)) > 1 else None

    def asked_value(self, metric: str, at: dict[str, Any]) -> Value:
        """``metric`` at the setting ``at`` (``{setting: value}``, the plan's map of a topic quantity) pooled over every
        other setting, as :func:`resolve` fills that one key: filled, or not filled with the key's own reason (a setting
        the record does not have, a result that changes along a setting ``at`` does not name, a setting with no number).
        A value names the record's setting value as a key's value does (:func:`_key_names`: ``"2"`` names a 2.0)."""
        key = self.asked_key(metric, at)
        if key is None:
            key = f"{metric} @ " + ", ".join(f"{name}={value}" for name, value in at.items())
            return Value(key, NOT_RECORDED, Hit(key, self._at_where(metric, at)[1]))
        return resolve(placeholder(key), self)

    def asked_key(self, metric: str, at: dict[str, Any]) -> str | None:
        """The one key :meth:`asked_value` fills for ``metric`` at the setting ``at``, without filling it (so two quantities
        asked at one setting, however written, are one key); ``None`` when ``at`` names no setting of the record."""
        where, _why = self._at_where(metric, at)
        return None if where is None else _line_key(metric, "mean", where, self.aliases())[4:-2]

    def _at_where(self, metric: str, at: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        """``(where, "")``: every axis pooled (``=all``) but those ``at`` names, each at the record's own value that
        matches: the value equal to the one asked when the record holds it, else one within a key's tolerance
        (:func:`_key_names`); ``(None, why)`` when ``metric`` is a single value of the analysis (it has no setting), ``at``
        names an axis or a value the record does not have, or the value holds a character no key can name."""
        if metric in self.answers:
            return None, f"{metric} is one value for the whole study, at no setting"
        axes = self.axes()
        where: dict[str, Any] = {a: Pick("all") for a in axes}
        for name, wanted in at.items():
            axis = self.real(str(name))
            if axis not in axes:
                return None, (f"{name} is not an axis of the record (its axes: "
                              f"{', '.join(self.short(a) for a in axes) or 'none'})")
            match = ([v for v in axes[axis] if _exactly(v, wanted)]
                     or [v for v in axes[axis] if _key_names(v, wanted)])
            if not match:
                return None, (f"{self.short(axis)}={wanted} is not a setting of the record (it has "
                              f"{_values_said(axes[axis])})")
            named = [v for v in match if _addressable(v)]
            if not named:
                what = ("holds a comma, a | or a brace" if re.search(r"[,|{}]", str(match[0]))
                        else "is empty or begins or ends with a space")
                return None, (f"the record holds {self.short(axis)} = {match[0]}, but a key cannot name a setting whose "
                              f"value {what}")
            where[axis] = named[0]
        return where, ""

    def worked_out(self) -> frozenset[str]:
        """The quantities the analysis worked out for a setting from its runs together (:func:`with_derived`): one value a
        setting, with no interval and no count of runs."""
        return self._once("worked_out", lambda: frozenset(
            str(n) for c in self.cells for n, m in c["metrics"].items() if isinstance(m, dict) and m.get("derived")))

    def whole_numbers(self) -> frozenset[str]:
        """The quantities that are a whole number at every setting (a count, or a value read on a grid of whole steps),
        printed as one: 3, not 3.000, as the tables print them. One that is only ever 0 or 1 may be a share, and is printed
        as any other value; one the trials returned counts only when no two runs of a setting differ and it takes three or
        more values, so a few round values by chance are not read as a rule."""
        def make() -> frozenset[str]:
            worked, out = self.worked_out(), set()
            for m in self.metrics():
                each = [set(map(float, _tt._values(c["metrics"][m]))) for c in self.carrying(m)]
                seen = set().union(*each)
                if seen and all(v.is_integer() for v in seen) and not seen <= {0.0, 1.0} and (
                        m in worked or len(seen) >= 3 and all(len(e) <= 1 for e in each)):
                    out.add(m)
            return frozenset(out)
        return self._once("whole_numbers", make)

    def mean_sources(self) -> dict[str, set[str]]:
        """``{quantity: {per-trial quantity}}`` for each quantity the analysis worked out per setting from one quantity the
        trials recorded (FI's record of what it read, ``derived.json`` ``inputs``) that is that quantity's mean at every
        setting both are recorded at: the same number, so a key of either places it. Computed from the record, never
        from names."""
        def make() -> dict[str, set[str]]:
            out: dict[str, set[str]] = {}
            for metric in self.metrics():
                cells = self.carrying(metric)
                inputs = {tuple(c["metrics"][metric].get("inputs") or ()) for c in cells
                          if isinstance(c["metrics"][metric], dict) and c["metrics"][metric].get("derived")}
                if len(inputs) != 1 or len(next(iter(inputs))) != 1:
                    continue
                (source,) = next(iter(inputs))
                pairs = [(_tt._values(c["metrics"][metric]), _tt._values(c["metrics"][source])) for c in cells
                         if source in (c.get("metrics") or {})]
                if pairs and all(len(own) == 1 and theirs and math.isclose(own[0], sum(theirs) / len(theirs),
                                                                         rel_tol=1e-9, abs_tol=1e-12)
                                 for own, theirs in pairs):
                    out[metric] = {source}
            return out

        return self._once("mean_sources", make)

    def carrying(self, metric: str | None) -> list[dict[str, Any]]:
        """The cells that carry ``metric`` (every cell for ``None``), in the record's order."""
        if metric is None:
            return self.cells
        def make() -> dict[str, list[dict[str, Any]]]:
            out: dict[str, list[dict[str, Any]]] = {}
            for c in self.cells:
                for m in c["metrics"]:
                    out.setdefault(m, []).append(c)
            return out
        return self._once("carrying", make).get(metric, [])

    def values_of(self, metric: str, axis: str) -> list[Any]:
        """The values of ``axis`` at which ``metric`` has a record, in the record's order."""
        found: list[Any] = []
        for c in self.carrying(metric):
            if axis in c["cell"] and c["cell"][axis] not in found:
                found.append(c["cell"][axis])
        return found

    def levels(self, metric: str, axis: str) -> list[list[dict[str, Any]]]:
        """The cells carrying ``metric`` grouped by their value of ``axis`` (as its JSON text), in the record's order."""
        index = self._once("levels", dict)
        if (metric, axis) not in index:
            groups: dict[str, list[dict[str, Any]]] = {}
            for c in self.carrying(metric):
                if axis in c["cell"]:
                    groups.setdefault(json.dumps(c["cell"][axis], default=str), []).append(c)
            index[(metric, axis)] = list(groups.values())
        return index[(metric, axis)]

    def named(self, axis: str, value: Any) -> frozenset[int]:
        """The positions (:meth:`position`) of the cells at the setting a key names by ``axis=value``, compared as
        :func:`_key_names` compares them; for ``None``, of the cells without this axis. Kept for each value asked: a sheet
        of a study with many settings asks each value of an axis thousands of times."""
        index = self._once("named", dict)
        if axis not in index:
            table: dict[Any, list[int]] = {}
            recorded = _Recorded()
            none: list[int] = []
            for i, c in enumerate(self.cells):
                if c["cell"].get(axis) is None:
                    none.append(i)
                if axis in c["cell"]:
                    key = _exact(c["cell"][axis])
                    table.setdefault(key, []).append(i)
                    recorded.add(key, c["cell"][axis])
            index[axis] = (table, recorded, frozenset(none), {})
        table, recorded, without, asked = index[axis]
        if value is None:
            return without
        key = _exact(value)
        if key not in asked:
            asked[key] = frozenset(i for k in recorded.find(value) for i in table[k])
        return asked[key]

    def at_all(self, picks: list[tuple[str, Any]], metric: str | None = None) -> list[dict[str, Any]]:
        """The cells, in the record's order, at every ``(axis, value)`` of ``picks`` (:meth:`named`) that carry ``metric``
        (any cell for ``None``)."""
        sets = [self.named(a, v) for a, v in picks]
        if metric is not None or not sets:
            index = self._once("carried", dict)
            if metric not in index:
                index[metric] = frozenset(self.position(c) for c in self.carrying(metric))
            sets.append(index[metric])
        first, *rest = sorted(sets, key=len)
        return [self.cells[i] for i in sorted(first.intersection(*rest))]

    def once_per_run(self, metric: str) -> list[str]:
        """The axes compared inside each run whose values ``metric`` is not kept for: it is one number for each run, so a
        key that names a value of such an axis finds nothing."""
        kept = self._once("kept_for", dict)
        if metric not in kept:
            kept[metric] = {a for c in self.carrying(metric) for a in c["cell"]}
        return [a for a in self.in_run_axes() if a not in kept[metric]]

    def from_a_search(self) -> bool:
        """Whether any cell of the record says which design it ran at (:func:`core.optimise_search.design_from`)."""
        return self._once("from_a_search", lambda: any(c.get(_optimise_search.DESIGN_FROM) for c in self.cells))

    def position(self, cell: dict[str, Any]) -> int:
        return self._once("position", lambda: {id(c): i for i, c in enumerate(self.cells)})[id(cell)]

    def aliases(self) -> dict[str, str]:
        """FI's short name for each axis whose own name a key cannot hold (a name with a comma, ``=``, ``@``, ``|`` or a brace,
        such as a whole sentence naming the values compared inside each run): ``compared`` for a value the plan compares
        inside each run, else its first words as a slug, made unique among the axes. Every other axis keeps its name. The sheet shows the short name; a key may use either."""
        if self._alias_cache is None:
            names: list[str] = []
            for c in self.cells:
                names.extend(k for k in c["cell"] if k not in names)
            taken = {n for n in names if not _unkeyable(n)}
            out: dict[str, str] = {}
            for n in names:
                if not _unkeyable(n):
                    out[n] = n
                    continue
                inside = (self.protocol or {}).get("in_each_run") if isinstance(self.protocol, dict) else None
                base = ("compared" if isinstance(inside, dict) and n in inside
                        else "_".join(re.findall(r"[A-Za-z0-9]+", n)[:3]).lower()[:30] or "axis")
                short, i = base, 2
                while short in taken:
                    short, i = f"{base}_{i}", i + 1
                taken.add(short)
                out[n] = short
            self._alias_cache = out
        return self._alias_cache

    def short(self, axis: str) -> str:
        return self.aliases().get(axis, axis)

    def label(self, name: str) -> str:
        """What a reader is shown for a result or a setting (:func:`plain_label`); the alias of an axis whose own name a key
        cannot hold when the plan gives it no label."""
        return _rbs.plain_label(self.protocol, name, self.short(name))

    def sign(self, name: str) -> str:
        """The symbol the plan's label of a setting ends with (``Pump speed $v$ (mm/s)``: ``$v$``), when no other name of the
        plan has it; ``""``."""
        def of(n: str) -> str:
            m = _SIGN.fullmatch(_BRACKET.sub("", self.label(n)).strip())
            return m.group(1) if m else ""
        own = of(name)
        return own if own and all(of(n) != own for n in _named_by(self.protocol) if n != name) else ""

    def named_once(self, text: str) -> str:
        """A sentence of FI's with each setting named in full where it is first met and by its symbol after that ("at pump
        speed $v$ = 1, below it at $v$ = 2"): the whole label beside every value made one comparison run over three lines."""
        for name in self.varied():
            if sign := self.sign(name):
                words = _BRACKET.sub("", self.label(name)).strip()[:-len(sign)]
                first, *again = re.split(rf"(?<![\w-]){re.escape(words)}(?={re.escape(sign)})", text, flags=re.I)
                if again:
                    text = text[:len(first) + len(words)] + again[0] + "".join(again[1:])
        return text

    def in_sentence(self, name: str) -> str:
        """What the paper calls a result or a setting inside a sentence of FI's: the plan's label without its unit or remark in
        brackets (kept when another name of the plan would read the same without it), its first letter small when the plan
        itself writes that word small somewhere (a person's name, an abbreviation or a symbol it never does); a name the plan
        gives no label is its own words (``peak_load``: "peak load"). Never an identifier of the code."""
        label = self.label(name)
        if label in (name, self.short(name)):
            return label.replace("_", " ")
        bare = _BRACKET.sub("", label).strip()
        others = {_BRACKET.sub("", self.label(n)).strip().casefold() for n in _named_by(self.protocol) if n != name}
        said = bare if bare and bare.casefold() not in others else label
        first = re.match(r"[^\W\d_][a-z][\w-]*", said)  # not a symbol (N, pH) or an abbreviation (ODE)
        small = first.group(0)[0].lower() + first.group(0)[1:] if first else ""
        if not small or not re.search(rf"(?<![\w-]){re.escape(small)}(?![\w-])", self._plan_text()):
            return said
        return small + said[len(small):]

    def apart(self, metric: str, where: dict[str, Pick]) -> dict[str, Any]:
        """The settings a key names one value of that set its result apart: those ``metric`` was run at several values of,
        never one the whole study ran at one value."""
        return {a: p.value for a, p in where.items()
                if p.kind == "value" and a not in self.unread and len(self.values_of(metric, a)) > 1}

    def _plan_text(self) -> str:
        """The plan's protocol as prose: its texts of more than one word, without its names of the code."""
        def texts(node: Any) -> list[str]:
            if isinstance(node, str):
                return [node] if " " in node.strip() else []
            rows = node.values() if isinstance(node, dict) else node if isinstance(node, (list, tuple)) else ()
            return [t for x in rows for t in texts(x)]

        return self._once("plan_text", lambda: "\n".join(texts(self.protocol)))

    def real(self, name: str) -> str:
        """The axis a key's axis name stands for (its own name, or the short name FI gave it)."""
        for axis, short in self.aliases().items():
            if name == short:
                return axis
        return name

    def axes(self) -> dict[str, list[Any]]:
        """Every axis the cells carry and its values, in the record's order (an unread axis is not one)."""
        def make() -> dict[str, list[Any]]:
            found: dict[str, list[Any]] = {}
            for c in self.cells:
                for k, v in c["cell"].items():
                    if k not in self.unread and v not in found.setdefault(k, []):
                        found[k].append(v)
            return found
        return {k: list(vs) for k, vs in self._once("axes", make).items()}

    def varied(self) -> list[str]:
        return [k for k, vs in self.axes().items() if len(vs) > 1]

    def names_alternatives(self, axis: str) -> bool:
        """Whether the values of ``axis`` are names (two methods, four mixers, a correction on or off) and not points of a
        scale: one of them in the record is a text that is no number, or true or false (the others may be numbers, or none: a
        run without the correction). A study compares such values; it never samples them, so a mean over them is no result of it."""
        from .plan_ledger import _is_number as _reads_as_number

        def make() -> bool:
            return any(isinstance(v, bool) or isinstance(v, str) and not _reads_as_number(v) for v in self.axes().get(axis, []))
        return self._once(f"names_alternatives:{axis}", make)

    def extremes(self) -> dict[str, Any]:
        """FI's value of each result the plan declares largest or smallest (:func:`core.extremes.compute`), from these
        cells, worked out once."""
        return self._once("extremes", lambda: _tt.extremes_of(self.cells, self.protocol))

    def metrics(self) -> list[str]:
        def make() -> list[str]:
            from . import skeleton as _skeleton

            hidden = set(_skeleton.diagnostic_names(self.protocol))  # a contract plan's diagnostics are not its quantities
            return list(dict.fromkeys(m for c in self.cells for m in c["metrics"] if m not in hidden))
        return list(self._once("metrics", make))

    def in_run_axes(self) -> list[str]:
        """The axes whose values are compared inside each run (the plan's ``in_each_run``, and the ``level`` a value's own
        record carries): the values of such an axis come from the same trials, so no key pools them."""
        def make() -> list[str]:
            names: list[str] = [str(k) for k in (_in_run.of(self.protocol) or {})]
            for c in self.cells:
                names.extend(k for k in (c.get("level") or {}) if k not in names)
            axes = self.axes()
            return [k for k in names if k in axes]
        return list(self._once("in_run_axes", make))


#: What a label ends with in brackets: its unit, or a remark.
_BRACKET = re.compile(r"\s*\([^()]*\)$")
_SIGN = re.compile(r"[^$]*[^\W\d_]{2}[^$]*\s(\$[^$]+\$)")  # words, then one symbol


def _named_by(protocol: dict[str, Any] | None) -> set[str]:
    """Every result and setting the plan has a label for."""
    p = protocol if isinstance(protocol, dict) else {}
    return ({str(k) for k in p["labels"]} if isinstance(p.get("labels"), dict) else set()) | {
        str(m["id"]) for key in ("metrics", "derived") for m in p.get(key) or [] if isinstance(m, dict) and m.get("id")}


def _unkeyable(name: str) -> bool:
    return bool(re.search(r"[,|{}=@]", name)) or len(name) > 40


def from_cells(cells: list[Any], protocol: dict[str, Any] | None = None, unread: list[str] | tuple[str, ...] = (),
               left_out: dict[str, str] | None = None) -> Records:
    """The records of ``cells``; a quantity in ``left_out`` is not kept in them (it is not offered and no key fills it)."""
    gone = left_out or {}
    kept = []
    for c in cells:
        if not (isinstance(c, dict) and isinstance(c.get("metrics"), dict) and isinstance(c.get("cell"), dict)):
            continue
        metrics = {k: v for k, v in c["metrics"].items() if k not in gone}
        if metrics:
            kept.append({**c, "metrics": metrics})
    return Records(kept, protocol, tuple(unread), dict(gone))


def load(quest_root: Path | str, protocol: dict[str, Any] | None = None,
         unread: list[str] | tuple[str, ...] = (), left_out: dict[str, str] | None = None) -> Records | None:
    """The quest's records; ``None`` without a readable ``raw/trials.json`` (the paper's keys are then all not recorded)."""
    try:
        data = json.loads((Path(quest_root) / "raw" / "trials.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    cells = data.get("cells") if isinstance(data, dict) else None
    if isinstance(cells, list):
        from . import trial_checks as _checks

        # no key reads the error or interval of a setting whose reported uncertainty FI measured not to match
        cells = _checks.without_withheld(with_derived([c for c in cells if isinstance(c, dict)], quest_root),
                                         _checks.withheld_values(quest_root))
        from . import refinement_check as _refine

        # an interval narrower than the numerical error FI measured at finer settings is widened by it
        cells = _tt.with_sides(_refine.with_numerical_error(cells, _refine.numerical_errors(Path(quest_root))))
    rec = from_cells(cells, protocol, unread, left_out) if isinstance(cells, list) else None
    if rec is not None:
        rec.seeds = _ledger_seeds(Path(quest_root))
    return rec


def with_derived(cells: list[dict[str, Any]], quest_root: Path | str) -> list[dict[str, Any]]:
    """``cells`` with each quantity the analysis worked out for a setting (core/worked_out.py ``by_setting``) put in
    that setting's cell (or the cell of a value compared inside its runs) as a metric of one value: it has no interval (n is 1) and no key reads more of it than it is. A quantity
    a trial gave a number for keeps its own record, and a number that is not finite is not kept. Without a record, or for a quantity
    worked out once for the whole study, the cells are as they were."""
    from . import frame_table as _table, worked_out as _worked_out

    extra: dict[str, dict[str, Any]] = {}
    for ident, item in _worked_out.by_setting(quest_root).items():
        for key, value in item["by_setting"].items():
            extra.setdefault(key, {})[ident] = {"values": [value], "trials": [0], "derived": True,
                                                **({"inputs": item["inputs"]} if item["inputs"] else {})}
    if not extra:
        return cells
    out = []
    for c in cells:
        key = str(c.get("key") or _table.cell_key(c.get("cell") or {}))
        own = c.get("metrics") or {}
        add = {i: m for i, m in extra.get(key, {}).items() if not _worked_out.has_value(own.get(i))}
        out.append({**c, "metrics": {**(c.get("metrics") or {}), **add}} if add else c)
    return out


def _ledger_seeds(root: Path) -> dict[str, dict[int, int]]:
    """The seed of each trial from FI's ledger, ``{setting key: {trial number: seed}}``; empty without a readable ledger
    (the trials are then taken as independent)."""
    try:
        from . import disclosure as _disclosure

        got = _disclosure._ledger_rows(root)
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, dict[int, int]] = {}
    for (cell, trial), (_status, seed) in (got[1].items() if got else ()):
        if seed is not None:
            out.setdefault(cell, {})[trial] = seed
    return out


def _exact(value: Any) -> Any:
    """``value`` exactly as recorded, to keep the cells of one recorded value together (1, 1.0, True and "1" apart)."""
    if value is None or isinstance(value, (str, int, float)):
        return type(value).__name__, repr(value)
    return "json", json.dumps(value, default=str, sort_keys=True)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class _Recorded:
    """The values one axis holds in the record, each under its :func:`_exact` key, found again by a value as
    :func:`_same` compares them: by their text, and a number also by the numbers within its tolerance (sorted, so a
    look-up does not compare every value an axis holds)."""

    def __init__(self) -> None:
        self.values: dict[Any, Any] = {}
        self.by_text: dict[str, list[Any]] = {}
        self._numbers: list[tuple[float, Any]] = []
        self._sorted = True
        self._found: dict[Any, list[Any]] = {}  # a value looked up before (a sheet asks the same values many times)

    def add(self, key: Any, value: Any) -> None:
        if key in self.values:
            return
        self.values[key] = value
        self._found.clear()
        self.by_text.setdefault(str(value).strip().lower(), []).append(key)
        if _is_number(value) and math.isfinite(value):
            self._numbers.append((float(value), key))
            self._sorted = False

    def find(self, value: Any) -> list[Any]:
        asked = _exact(value)
        if asked not in self._found:
            self._found[asked] = self._find(value)
        return self._found[asked]

    def _find(self, value: Any) -> list[Any]:
        asked = value
        keys = list(self.by_text.get(str(value).strip().lower(), []))
        if isinstance(value, str):  # a key's text that reads as a number also finds the setting held as that number
            try:
                value = float(value)
            except ValueError:
                pass
        if _is_number(value) and math.isfinite(value):
            if not self._sorted:
                self._numbers.sort()
                self._sorted = True
            width = max(2e-9 * abs(value), 1e-12) * 1.01  # wider than _same's tolerance; each is compared below
            i = bisect.bisect_left(self._numbers, (value - width,))
            while i < len(self._numbers) and self._numbers[i][0] <= value + width:
                keys.append(self._numbers[i][1])
                i += 1
        return [k for k in dict.fromkeys(keys) if _key_names(self.values[k], asked)]


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return str(a).strip().lower() == str(b).strip().lower()


def _exactly(stored: Any, asked: Any) -> bool:
    """Whether ``asked`` is the setting value ``stored`` itself, not only one within a key's tolerance (:func:`_key_names`):
    a number equal to it (also written as text, ``"5e-7"``), or the same text."""
    if _is_number(stored) and not isinstance(asked, bool):
        try:
            return float(stored) == float(asked)
        except (TypeError, ValueError):
            return False
    return str(stored) == str(asked)


def _values_said(values: list[Any]) -> str:
    """A setting's values as a list a reader can split: a value that holds a comma is quoted."""
    return ", ".join(f'"{v}"' if "," in str(v) else str(v) for v in values)


def _key_names(stored: Any, asked: Any) -> bool:
    """Whether a key's value ``asked`` names the setting value ``stored`` the record holds: a value held as text is read
    as text (a transition held as "01" is not the number 1), a value held as a number by number (a key's "05" names 5)."""
    if _is_number(stored) and isinstance(asked, str):
        try:
            return math.isclose(float(stored), float(asked), rel_tol=1e-9, abs_tol=1e-12)
        except ValueError:
            return False
    return _same(stored, asked)


def _check_where(rec: Records, where: dict[str, Pick], *, allow_each: bool = True) -> None:
    axes = rec.axes()
    for name, pick in where.items():
        if name in rec.unread:
            raise _Unfilled(f"{rec.short(name)} is an axis nothing reads; FI pools it, do not name it")
        if name not in axes:
            raise _Unfilled(f"{name} is not an axis of the record (its axes: {', '.join(rec.short(a) for a in axes) or 'none'})")
        if pick.kind == "value" and not (any(_key_names(v, None) for v in axes[name]) if pick.value is None
                                         else rec.named(name, pick.value)):
            raise _Unfilled(f"{rec.short(name)}={pick.value} is not a setting of the record (it has "
                            f"{_values_said(axes[name])})")
        if pick.kind == "each" and not allow_each:
            raise _Unfilled("each is only for a key with a reducer")
    missing = [a for a in rec.varied() if a not in where]
    if missing:
        raise _Unfilled(f"the key does not name every axis the study varies; missing: {', '.join(rec.short(a) for a in missing)} "
                        "(after its '@' say =<value>, =all or =each)")


def _pooled_inside(rec: Records, axis: str, values: list[Any]) -> _Unfilled:
    fact = (f"{rec.short(axis)} is compared inside each run: its values ({_values_said(values)}) are computed from the "
            f"same trials, so FI does not pool them (the same trials would be counted once per value)")
    return _Unfilled(f"{fact}. Name one value of it, e.g. {rec.short(axis)}={values[0]}", fact, pools=axis)


def _matching(rec: Records, where: dict[str, Pick], metric: str) -> list[dict[str, Any]]:
    """The cells that carry ``metric`` at the setting ``where`` names; each setting's copies (the same trials under an
    axis nothing reads) once."""
    pooled = [a for a in rec.in_run_axes() if where.get(a, Pick("value")).kind == "all"]
    picks = [(a, p.value) for a, p in where.items() if p.kind == "value"]
    if not picks:
        # A key that names no value and pools an axis compared inside each run is refused from the first cell of each of
        # the axis's values, before the whole record is read for it (a real record had 450,840 cells of one quantity).
        for axis in pooled:
            firsts = [group[0] for group in rec.levels(metric, axis)]
            if len(firsts) > 1:
                raise _pooled_inside(rec, axis, [c["cell"][axis] for c in sorted(firsts, key=rec.position)])
    carrying = rec.at_all(picks, metric) if picks else list(rec.carrying(metric))
    if not carrying:
        once = [a for a, v in picks if v is not None and a in rec.once_per_run(metric)]
        if once and rec.at_all([p for p in picks if p[0] not in once], metric):
            fact = (f"{metric} is one number for each run, not kept for each value of "
                    f"{', '.join(rec.short(a) for a in once)}")
            raise _Unfilled(f"{fact}: in its key write {', '.join(f'{rec.short(a)}=all' for a in once)}, and do not say it "
                            "was found at one of those values", fact)
        raise _Unfilled(f"no trials of {metric} at that setting" if (rec.at_all(picks) if picks else rec.cells)
                        else "no trials at that combination of settings")
    for axis in pooled:
        levels: dict[str, Any] = {}
        for c in carrying:
            if axis in c["cell"]:
                levels.setdefault(json.dumps(c["cell"][axis], default=str), c["cell"][axis])
        if len(levels) > 1:
            raise _pooled_inside(rec, axis, list(levels.values()))
    if rec.unread:
        seen: set[tuple[str, str]] = set()
        out = []
        for c in carrying:
            ident = (json.dumps({k: v for k, v in c["cell"].items() if k not in rec.unread}, default=str),
                     _tt.summary(_tt._values(c["metrics"][metric]))["digest"])
            if ident not in seen:
                seen.add(ident)
                out.append(c)
        return out
    return carrying


def _trials(cells: list[dict[str, Any]], metric: str) -> list[float]:
    return [v for c in cells for v in _tt._values(c["metrics"][metric])]


#: The reason a run gives (``why_missing``, core/in_run.py) for a result it was not to give (a sweep only the first runs of a
#: setting do). Such a run is not one that failed to reach a value. Kept here and not in core/in_run.py: that file is part of
#: what runs each trial, so a change of it makes a study's recorded runs be made again.
NOT_MEASURED = "not measured"


def not_asked(metric: Any) -> int:
    """How many trials of one setting's record of a result (``{values, why_missing, ...}``) say they do not measure it
    (:data:`NOT_MEASURED`)."""
    why = metric.get("why_missing") if isinstance(metric, dict) else None
    return sum(int(k) for reason, k in (why if isinstance(why, dict) else {}).items()
               if str(reason).strip().rstrip(".").lower() == NOT_MEASURED)


def _gave(cells: list[dict[str, Any]], metric: str) -> tuple[int, int] | None:
    """``(trials that gave a number for ``metric``, trials that were to give one)`` over ``cells`` when some gave none, else
    ``None``. A trial that says it does not measure it (:data:`NOT_MEASURED`) was not to give one, and a value
    worked out from a setting's runs together is no trial's."""
    got = none = 0
    for c in cells:
        m = c["metrics"].get(metric)
        if not isinstance(m, dict) or m.get("derived") or not isinstance(m.get("values"), list):
            continue
        n = len(_tt._values(m))
        got += n
        none += max(0, len(m["values"]) - n - not_asked(m))
    return (got, got + none) if none else None


def _said_why(cells: list[dict[str, Any]], metric: str) -> bool:
    """Whether every setting without a number for ``metric`` says why in its record (``why_missing``): the result is not
    defined there ("no band edge between this pitch and the next"), which is no failure to give one."""
    for c in cells:
        m = c["metrics"].get(metric)
        if isinstance(m, dict) and isinstance(m.get("values"), list) and (gone := sum(not _finite(v) for v in m["values"])):
            why = m.get("why_missing")
            if not isinstance(why, dict) or sum(int(k) for r, k in why.items() if str(r).strip()) < gone:
                return False
    return True


def _gave_by(cells: list[dict[str, Any]], metric: str) -> str:
    """What :func:`_gave` counts, in the reader's words: ``settings`` when several settings are pooled and each ran the
    quantity once ("1 of 9 trials gave a value" reads as eight runs that failed at one setting), else ``trials``."""
    ran = [len(m["values"]) for c in cells if isinstance(m := c["metrics"].get(metric), dict) and isinstance(m.get("values"), list)]
    return "settings" if len(ran) > 1 and max(ran) == 1 else "trials"


def _draw_key(seeds: dict[int, int], c: dict[str, Any], ids: Any, i: int) -> Any:
    """The random draw behind the ``i``-th value of a cell's metric: its seed in FI's ledger (``seeds``, the cell's
    :meth:`Records.seeds_of`), else a draw of its own (a trial with no recorded seed, or a record that does not say which
    trial each value is)."""
    seed = seeds.get(ids[i]) if ids is not None else None
    return seed if seed is not None else ("own", str(c.get("key")), i)


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _draw_values(rec: Records, cells: list[dict[str, Any]], metric: str) -> dict[Any, float]:
    """``{random draw: the mean of the trials of ``metric`` that ran on it}`` over ``cells``, in any setting (the draw is
    the seed in FI's ledger, :func:`_draw_key`)."""
    groups: dict[Any, list[float]] = {}
    for c in cells:
        m = c["metrics"].get(metric)
        raw = m.get("values") if isinstance(m, dict) else None
        ids = m.get("trials") if isinstance(m, dict) else None
        if not isinstance(raw, (list, tuple)):
            continue
        ids = ids if isinstance(ids, (list, tuple)) and len(ids) == len(raw) else None
        seeds = rec.seeds_of(c)
        for i, v in enumerate(raw):
            if _finite(v):
                groups.setdefault(_draw_key(seeds, c, ids, i), []).append(float(v))
    return {k: sum(g) / len(g) for k, g in groups.items()}


def _per_draw(rec: Records, cells: list[dict[str, Any]], metric: str) -> list[float]:
    """One value per different random draw behind ``metric`` in ``cells``: the mean of the trials that ran on one seed
    (FI's ledger), in any setting."""
    return list(_draw_values(rec, cells, metric).values())


def _per_draw_pairs(rec: Records, cells: list[dict[str, Any]], a: str, b: str) -> tuple[list[float], list[float]]:
    """The pairs ``(a, b)`` of the trials of ``cells``, one pair per different random draw: the means of ``a`` and of ``b``
    over the trials that ran on one seed."""
    groups: dict[Any, list[tuple[float, float]]] = {}
    for c in cells:
        if a not in c["metrics"] or b not in c["metrics"]:
            raise _Unfilled(f"{b} is not recorded in every setting that records {a}")
        ma, mb = c["metrics"][a], c["metrics"][b]
        ra, rb = ma.get("values"), mb.get("values")
        ia, ib = ma.get("trials"), mb.get("trials")
        if not (isinstance(ra, (list, tuple)) and isinstance(rb, (list, tuple))) or len(ra) != len(rb):
            raise _Unfilled(f"{a} and {b} do not have one value per trial in the same trials, so they cannot be paired")
        # The two values of one trial are matched by the trial number the record gives each; with no such numbers, or
        # numbers that repeat or do not match, they cannot be matched and there is no interval: never by position.
        if not (isinstance(ia, (list, tuple)) and isinstance(ib, (list, tuple)) and len(ia) == len(ra) and len(ib) == len(rb)
                and len(set(ia)) == len(ia) and len(set(ib)) == len(ib)):
            raise _Unfilled(f"{a} and {b} do not say which trial each value is, so they cannot be paired by draw")
        by_b = dict(zip(ib, rb))
        ids, seeds = list(ia), rec.seeds_of(c)
        for i, (t, x) in enumerate(zip(ia, ra)):
            y = by_b.get(t)
            if _finite(x) and _finite(y):
                groups.setdefault(_draw_key(seeds, c, ids, i), []).append((float(x), float(y)))
    xs = [sum(p[0] for p in g) / len(g) for g in groups.values()]
    ys = [sum(p[1] for p in g) / len(g) for g in groups.values()]
    return xs, ys


def _observations(rec: Records, cells: list[dict[str, Any]], metric: str) -> tuple[list[float], bool]:
    """The observations the statistics of ``metric`` over ``cells`` use, and whether they are draws. Settings that ran
    trials on the same seed (FI's ledger) are not independent repeats: each different draw is one observation (the mean
    of the trials that ran on it). Otherwise every trial is one."""
    if len(cells) > 1 and rec.share_draws(cells):
        return _per_draw(rec, cells, metric), True
    return _trials(cells, metric), False


def _one_run_each(cells: list[dict[str, Any]], metric: str) -> int:
    """How many settings gave ``metric`` when each gave at most one value and two or more gave one (FI's trial record
    counts the values of each), else 0. Those values are of different settings, not repeated draws of one quantity, so
    no interval or standard error of their mean is a statement the data can make. A setting with no value (it failed)
    is not counted."""
    counts = [len(_tt._values(c["metrics"][metric])) for c in cells]
    ran = sum(1 for n in counts if n == 1)
    return ran if ran > 1 and all(n <= 1 for n in counts) else 0


def _interval(rec: Records, cells: list[dict[str, Any]], metric: str) -> tuple[float, float | None, float | None, str, int | None, bool, float | None, int | None]:
    """``(mean, lower, upper, method, n, symmetric, standard error, shared draws)`` of ``metric`` over ``cells``, from
    :func:`_observations`. With shared draws it is a t interval over the different draws, and for a proportion a Wilson
    interval at the number of independent trials the draws' proportions are worth (their spread; a t interval of a share of
    0.99 went to 1.01); with fewer than two draws there is no interval."""
    if ran := _one_run_each(cells, metric):
        raise _Unfilled(f"each of the {ran} settings ran once, so their values are not repeated draws and there is no interval")
    obs, shared = _observations(rec, cells, metric)
    summary = {**_tt.summary(obs, rec.is_proportion(metric)), **_numerical(cells, metric)}
    below, above = summary.get("sides") or (0.0, 0.0)
    even = math.isclose(below, above, rel_tol=1e-9)  # the two sides lie as far below as above: the interval stays symmetric
    if shared:
        if len(obs) < 2:
            raise _Unfilled("the settings share their random draws and fewer than two different draws gave a value, "
                            "so there is no interval")
        se = summary["sd"] / math.sqrt(len(obs))
        half = _stats._t95(len(obs) - 1) * se
        p, kind, ends = summary["mean"], "t", (summary["mean"] - half, summary["mean"] + half)
        if rec.is_proportion(metric) and se > 0 and 0.0 < p < 1.0:
            worth = p * (1.0 - p) / se ** 2
            kind, ends = "Wilson", _stats.wilson_interval(p * worth, worth) or ends
        lo, hi, how = _tt.widened(p, *ends, f"95% {kind} interval over {len(obs)} different random draws, which the settings share",
                                  summary)
        return p, lo, hi, how, None, even and kind == "t", se, len(obs)
    lo, hi, how = _tt.interval(summary)
    se = summary["sd"] / math.sqrt(summary["n"]) if summary["n"] >= 2 else None
    return (summary["mean"], lo, hi, "95% Wilson interval" if how == "Wilson" else f"95% {how}", summary["n"],
            how != "Wilson" and even, se, None)


def _numerical(cells: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """The largest numerical error FI measured for ``metric`` over ``cells``, and the farthest its trials' two sides lie from it
    there (:func:`core.trial_table.numerical`)."""
    found = [_tt.numerical((c.get("metrics") or {}).get(metric)) for c in cells if isinstance(c, dict)]
    errors, sides = [f for f in found if "numerical_error" in f], _sides(cells, metric)
    return {**(max(errors, key=lambda f: f["numerical_error"]) if errors else {}), **({"sides": sides} if any(sides) else {})}


def _sides(cells: list[dict[str, Any]], metric: str) -> tuple[float, float]:
    """The farthest below and above ``metric`` its trials' two sides lie in any of ``cells`` (:func:`core.trial_table.sides`)."""
    found = [_tt.sides((c.get("metrics") or {}).get(metric)) for c in cells if isinstance(c, dict)]
    return max((f[0] for f in found), default=0.0), max((f[1] for f in found), default=0.0)


def _setting_values(cells: list[dict[str, Any]], metric: str) -> list[float] | None:
    """The one value per setting when ``metric`` is the same in every trial of every setting in ``cells`` (at least two
    trials each, so a value that was only measured once is never taken for one; a setting where nothing gave a value is
    passed over), else ``None``. A value like that is set by the setting, not measured in it: a theory line, a reference, an input echoed back."""
    values: list[float] = []
    given = [_tt._values(c["metrics"][metric]) if metric in c["metrics"] else [] for c in cells]
    for got in filter(None, given):
        if len(got) < 2 or not all(math.isclose(v, got[0], rel_tol=1e-9, abs_tol=1e-12) for v in got):
            return None
        values.append(got[0])
    return values or None


def _no_draw_behind(cells: list[dict[str, Any]], metric: str) -> bool:
    """Whether every setting in ``cells`` that has a value of ``metric`` gives exactly one in all its trials."""
    given = [_tt._values(c["metrics"][metric]) for c in cells if metric in c["metrics"]]
    return all(math.isclose(v, got[0], rel_tol=1e-12) for got in given for v in got)


def _differs_between_settings(cells: list[dict[str, Any]], metric: str) -> bool:
    """Whether ``metric`` is a value each setting sets (:func:`_setting_values`) and the settings in ``cells`` do not agree
    on it. Its mean over them is then a number no setting has, set by how the grid happens to be laid out."""
    values = _setting_values(cells, metric)
    return values is not None and not all(math.isclose(v, values[0], rel_tol=1e-9, abs_tol=1e-12) for v in values)


def set_by_setting(rec: Records) -> list[str]:
    """The quantities of the record that are values each setting sets and that differ between settings, in the record's
    order (the theory lines): the ones that have no value over several settings."""
    return [m for m in rec.metrics()
            if _differs_between_settings(rec.carrying(m), m)]


# --- statistics ---------------------------------------------------------------------------------------------------


def _gamma_p(a: float, x: float) -> float:
    """Regularised lower incomplete gamma function P(a, x)."""
    if x <= 0:
        return 0.0
    log_front = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return total * math.exp(log_front)
    tiny = 1e-300
    b = x + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return 1 - math.exp(log_front) * h


def chi2_quantile(p: float, dof: float) -> float:
    """The ``p`` quantile of the chi-square distribution with ``dof`` degrees of freedom."""
    lo, hi = 0.0, max(10.0, dof * 4)
    while _gamma_p(dof / 2, hi / 2) < p:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _gamma_p(dof / 2, mid / 2) < p else (lo, mid)
    return (lo + hi) / 2


def _sd_of(rec: Records, cells: list[dict[str, Any]], metric: str) -> tuple[float, int]:
    """``(the SD of ``metric`` over ``cells``, its degrees of freedom)``: the one rule for an SD of several cells. Each cell
    is a different setting (copies under a setting nothing reads are already one cell), and different settings have different
    spreads, so one SD over them is the spread of none of them: refused, unless the cells share their random draws (then the
    caller's per-draw path applies). Name one setting, or ask for the SD setting by setting."""
    if len(cells) > 1 and not rec.share_draws(cells):
        raise _Unfilled(
            f"{metric} is measured at {len(cells)} different settings here, and one SD over them is the spread of none of "
            f"them; name one setting, or give the SD setting by setting: {{{{v:{metric}:sd @ <axis>=each, ... | range}}}}")
    return _pooled_sd(cells, metric)


def _pooled_sd(cells: list[dict[str, Any]], metric: str) -> tuple[float, int]:
    """``(the within-setting pooled SD, its degrees of freedom)`` of cells that are one population (use :func:`_sd_of`)."""
    num = dof = 0.0
    for c in cells:
        _, sd, n = _stats.mean_std(_tt._values(c["metrics"][metric]))
        if n >= 2:
            num += (n - 1) * sd * sd
            dof += n - 1
    if dof <= 0:
        raise _Unfilled(f"{metric} has fewer than two values in every setting here, so there is no SD over trials")
    return math.sqrt(num / dof), int(dof)


def _pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        raise _Unfilled("one of the two values is the same in every trial, so it has no correlation")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def _paired(cells: list[dict[str, Any]], a: str, b: str) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for c in cells:
        if a not in c["metrics"] or b not in c["metrics"]:
            raise _Unfilled(f"{b} is not recorded in every setting that records {a}")
        va, vb = _tt._values(c["metrics"][a]), _tt._values(c["metrics"][b])
        if len(va) != len(vb):
            raise _Unfilled(f"{a} and {b} do not have one value per trial in the same trials, so they cannot be paired")
        xs.extend(va)
        ys.extend(vb)
    if len(xs) < 4:
        raise _Unfilled("fewer than four paired trials")
    return xs, ys


# --- one setting's measure ----------------------------------------------------------------------------------------


def known_truth(protocol: dict[str, Any] | None, metric: str, cell: dict[str, Any] | None = None) -> float | None:
    """The true value the plan declares for ``metric`` (``known_value.true_value``) as a number FI computes from the plan's
    own fixed numbers, for the result or the estimate it names; ``None`` when the plan declares none or the value is a
    setting's own (it differs between settings, so it is no one number), and at a setting (``cell``) where the plan says it does
    not hold (``known_value.holds_when``)."""
    from . import frame_table as _table, metric_spec as _spec

    for m in (protocol or {}).get("metrics") or []:
        known = m.get("known_value") if isinstance(m, dict) else None
        if isinstance(known, dict) and metric in (m.get("id"), known.get("estimate")):
            if cell is not None and not _table.holds(known.get("holds_when"), cell):
                return None
            return _spec.fixed_value(known.get("true_value"), _spec.fixed_numbers(protocol))
    return None


def _reference(rec: Records, metric: str, cells: list[dict[str, Any]]) -> tuple[float, str]:
    """The plan's reference value for ``metric`` over ``cells`` (its ``kind``); one value, or the settings pooled must
    agree on it."""
    if not rec.protocol:
        raise _Unfilled("there is no frozen plan to take a reference value from")
    found: list[tuple[float, str, str]] = []
    for c in cells:
        ident = json.dumps({"metric": metric, "cell": c["cell"]}, sort_keys=True, default=str)
        if ident not in rec._refs_cache:
            computed = _refs.compute(rec.protocol, [dict(c["cell"])], {metric})
            kinds = {q["value"]: q.get("kind", "value") for q in computed["quantities"]
                     if q.get("status") == "computed" and q.get("value") == metric}
            row = next((r for r in computed["by_setting"] if r.get("value") == metric and r.get("reference") is not None), None)
            formula = next((q.get("formula") for q in computed["quantities"] if q.get("value") == metric), "")
            if row is None or metric not in kinds:
                # No reference value of its own: the true value the plan declares for the result is what it is measured from.
                truth = known_truth(rec.protocol, metric, c["cell"])
                rec._refs_cache[ident] = None if truth is None else (truth, "value", "")
            else:
                rec._refs_cache[ident] = (row["reference"], kinds[metric], formula)
        got = rec._refs_cache[ident]
        if got is None:
            raise _Unfilled(f"the plan gives no reference for {metric} at that setting")
        found.append(got)
    if not all(math.isclose(f[0], found[0][0], rel_tol=1e-9, abs_tol=1e-12) for f in found):
        raise _Unfilled(f"the reference for {metric} differs between the settings pooled; name one setting")
    return found[0][0], found[0][1]


_LITERAL = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def _pooled_settings(rec: Records, cells: list[dict[str, Any]], metric: str) -> int:
    """How many different settings a mean over ``cells`` pools, when two or more carry a finite value of ``metric`` and
    their own means are not all one value at the places printed; else 0. A setting is a cell without the axes nothing
    reads (their copies are one setting). Settings that all give one value at the places printed give that value, not a
    mean of different ones (the rule of the one-run-each mean), so they get no words."""
    per: dict[str, list[float]] = {}
    for c in cells:
        values = _trials([c], metric)
        if values:
            setting = json.dumps({k: v for k, v in c["cell"].items() if k not in rec.unread}, default=str, sort_keys=True)
            per.setdefault(setting, []).extend(values)
    if len(per) < 2 or len({sig(sum(v) / len(v)) for v in per.values()}) < 2:
        return 0
    return len(per)


def _held_spread_reason(metric: str) -> str:
    """Why a spread is not given of a result some of whose trials are held at the limit the study's code returns."""
    return (f"some trials of {metric} are at the limit the study's code returns there, so their values are bounds of the true "
            "ones and their spread is not the spread of the true values; use the value alone")


def refuse_held(rec: Records, metric: str, cells: list[dict[str, Any]], what: str) -> None:
    """Refuse ``what`` (words for a reader) of ``metric`` over ``cells`` when a trial is at the limit the study's code returns
    for a value beyond it: a mean or a spread of such values is not a value (core/capped_values.py)."""
    if _capped.of_values(rec.protocol, metric, _trials(cells, metric)):
        raise _Unfilled(f"{what} is not given: some trials of {metric} are at the limit the study's code returns there, so "
                        "their values are bounds of the true ones")


def _measure(rec: Records, metric: str, form: str, arg: str, where: dict[str, Pick]) -> Measured:
    cells = _matching(rec, where, metric)
    held = _capped.of_values(rec.protocol, metric, _trials(cells, metric)) if form in ("mean", "mean_ci", "ci", "pm", "sd", "sd_ci", "se") else ""
    if held and form in ("sd", "sd_ci", "se"):
        raise _Unfilled(_held_spread_reason(metric))
    if held:
        # a trial gave the limit the study's code returns for a value beyond it: the mean is a bound, with no interval
        if form == "ci":
            raise _Unfilled(f"{metric} is at the limit the study's code returns there, so it is a bound and has no interval; "
                            "use the value alone")
        base = _measure_cells(rec, metric, "mean", arg, cells)
        _refuse_mean_over_changing_axis(rec, metric, form, arg, where, cells, base)
        return replace(base, bound=held, **({"kind": "plain"} if base.kind == "interval" else {}))
    got = _measure_cells(rec, metric, form, arg, cells)
    if form in ("mean", "mean_ci") and got.kind in ("plain", "interval"):
        got.settings = _pooled_settings(rec, cells, metric)
    if form in ("mean", "mean_ci") and got.kind in ("plain", "interval", "exact", "whole"):
        got.gave, got.gave_by = _gave(cells, metric), _gave_by(cells, metric)
        if got.gave and got.gave_by == "settings" and not got.settings and _said_why(cells, metric):
            got.gave = None  # one value at every setting that has one, and the run says why the others have none: no mean
        if got.gave and got.same:  # the same number in every trial that gave one
            got.note = f" (the same in the {got.gave[0]} of {got.gave[1]} {got.gave_by} that gave a value)"
    _refuse_mean_over_changing_axis(rec, metric, form, arg, where, cells, got)  # last, so a refusal that names the cause comes first
    return got


def _measure_cells(rec: Records, metric: str, form: str, arg: str, cells: list[dict[str, Any]]) -> Measured:
    values = _trials(cells, metric)
    if not values and form not in ("failed",):
        raise _NoNumbers(f"{metric} has no numeric trials at that setting")
    if form not in ("ref", "n", "failed", "count") and _differs_between_settings(cells, metric):
        raise _Unfilled(
            f"{metric} is a value each setting sets, and it differs between the settings pooled here, so it has no single "
            f"value over them (a pooled spread is not comparable to the mean of such values); name one setting, or compare "
            f"the measured value with it setting by setting: {{{{v:<measured>:sd @ <axis>=each, ... | ratio {metric} | range}}}}")
    if form == "ref":
        value, _kind = _reference(rec, metric, cells)
        return Measured(value)
    worked_out = any(isinstance(c["metrics"].get(metric), dict) and c["metrics"][metric].get("derived") for c in cells)
    if worked_out and form in ("n", "failed", "count"):
        raise _Unfilled(f"{metric} is worked out from a setting's runs together (one value per setting), so it has no count of runs")
    if form == "n":
        return Measured(len(values), "int")
    if form == "failed":
        counts = [c.get("failed") for c in cells]
        if not all(isinstance(k, int) and not isinstance(k, bool) for k in counts):
            raise _Unfilled("the record does not say how many trials failed there")
        return Measured(sum(counts), "int")
    if form in ("mean", "mean_ci") and metric in rec.whole_numbers() and len({v for v in values}) == 1:
        return Measured(values[0], "exact")
    summary = _tt.summary(values)
    # No spread: every trial (one or more) gave the same value, so it is that value; it is printed as the record holds it
    # when the usual four figures would change it (14281 is not 14280), and as before when they would not (0.1160).
    exact = _exact_kind(rec, metric, cells, values)
    if form == "count":
        if not summary["zero_one"]:
            raise _Unfilled(f"{metric} is not a 0/1 value, so there is no count of successes")
        return Measured(summary["mean"], "count", n=summary["n"], successes=int(summary["successes"]))
    if worked_out and len(values) == 1:
        # One value for the setting, worked out from all its runs: it is no single trial, so it has no interval of its own.
        if form not in ("mean", "mean_ci"):
            raise _Unfilled(f"{metric} is worked out from the setting's runs together, so FI holds one value of it there and no "
                            f"interval; use the value alone")
        return Measured(values[0], exact or "plain")
    if form in ("mean", "mean_ci") and (ran := _one_run_each(cells, metric)):
        if exact:
            return Measured(values[0], exact)
        if len({sig(v) for v in values}) == 1:
            # Every setting gave the same value at the places printed: it is that one value (a deterministic result),
            # not a mean of different ones, so it is printed as it is.
            return Measured(values[0])
        return Measured(_tt.summary(values)["mean"], "over_settings", n=ran, words="value" if worked_out else "")
    if form == "mean":
        if exact:
            return Measured(values[0], exact)
        return Measured(_tt.summary(_observations(rec, cells, metric)[0])["mean"])
    if form in ("mean_ci", "ci", "pm"):
        mean, lo, hi, words, n, symmetric, _se, draws = _interval(rec, cells, metric)
        if lo is None or hi is None:
            raise _Unfilled("too few trials for an interval")
        if hi - lo <= 1e-12 * abs(mean):  # equal but for the rounding of their mean
            # Every trial gave the same number (a threshold read off a grid inside the run, say): the spread says nothing
            # about how far it is from the truth, and "8.00000 (95% CI 8.00000 to 8.00000)" read as great precision.
            same = f"the same in all {n} trials" if n else "the same in every trial"
            if form == "ci":
                raise _Unfilled(f"{metric} is {same}, so its trials give no interval")
            return Measured(mean, "interval", lo, hi, words, n, symmetric=symmetric, draws=draws, same=exact or "plain", note=f" ({same})")
        if "Wilson" not in words and _no_draw_behind(cells, metric):
            # Every setting gives one number in all its trials: no random draw is behind the interval, only the error FI
            # measured of the number (or the step it was found within). "95% CI, 400 trials" would name a sampling interval
            # there is not.
            if form != "ci" and not all(math.isclose(v, values[0], rel_tol=1e-12) for v in values):
                return Measured(mean)  # the settings differ by the rounding of the machine alone: a residual of 1e-16
            if form == "ci":
                raise _Unfilled(f"{metric} is the same in every trial: what lies around it is its {NUMERICAL_ERROR}, not a "
                                "confidence interval; use mean_ci, which says so")
            return Measured(mean, "interval", lo, hi, NUMERICAL_ERROR, n, symmetric=symmetric)
        return Measured(mean, "interval", lo, hi, words, n, symmetric=symmetric, draws=draws)
    if form == "se":
        _mean, _lo, _hi, _words, _n, _sym, se, _draws = _interval(rec, cells, metric)
        if se is None:
            raise _Unfilled("fewer than two trials, so there is no standard error")
        return Measured(se)
    if form in ("sd", "sd_ci"):
        sd, df = _sd_of(rec, cells, metric)
        if form == "sd":
            return Measured(sd)
        obs, shared = _observations(rec, cells, metric)
        if shared:
            # the settings ran on the same draws: the spread, and the interval of it, are those of the draws' values
            if len(obs) < 2:
                raise _Unfilled("the settings share their random draws and fewer than two different draws gave a value, "
                                "so there is no interval")
            sd, df = _tt.summary(obs)["sd"], len(obs) - 1
            if not sd > 0:
                raise _Unfilled("the different random draws all gave one value, so there is no interval of its spread")
        return Measured(sd, "interval", sd * math.sqrt(df / chi2_quantile(0.975, df)),
                        sd * math.sqrt(df / chi2_quantile(0.025, df)),
                        "95% chi-square interval" + (f" over {len(obs)} different random draws, which the settings share" if shared else ""),
                        None if shared else summary["n"], draws=len(obs) if shared else None)
    shared = len(cells) > 1 and rec.share_draws(cells)
    xs, ys = _per_draw_pairs(rec, cells, metric, arg) if shared else _paired(cells, metric, arg)
    if shared and len(xs) < 2:
        raise _Unfilled("the settings share their random draws and fewer than two different draws gave a pair")
    r = _pearson(xs, ys)
    if form == "corr":
        return Measured(r)
    if ran := _one_run_each(cells, metric):
        raise _Unfilled(f"each of the {ran} settings ran once, so their values are not repeated draws and there is no interval")
    if len(xs) < 4:
        raise _Unfilled("too few paired " + ("draws" if shared else "trials") + " for an interval")
    if abs(r) >= 1:
        raise _Unfilled("the pairs lie on one line, so their correlation has no interval")
    z, half = math.atanh(r), 1.96 / math.sqrt(len(xs) - 3)
    return Measured(r, "interval", math.tanh(z - half), math.tanh(z + half),
                    "95% Fisher interval" + (f" over {len(xs)} different random draws, which the settings share" if shared else ""),
                    None if shared else len(xs), draws=len(xs) if shared else None)


def _combine(key: Key, a: Measured, b: float) -> Measured:
    if a.bound:
        raise _Unfilled("the value is at the limit the study's code returns there, so it is a bound; a difference or a ratio "
                        "with it is not a value")
    if key.op == "diff":
        return Measured(difference(a.value, b))
    if b == 0:
        raise _Unfilled("the value it is compared with is 0")
    if key.op == "rel_diff":
        return Measured(a.value / b - 1 if difference(a.value, b) else 0.0)
    return Measured(a.value / b, "ratio")


def _operand_value(rec: Records, metric: str, where: dict[str, Pick]) -> float:
    """The mean of ``metric`` that another value is compared with; a bound (a mean held at the study's limit) is no value."""
    got = _measure(rec, metric, "mean", "", where)
    if got.bound:
        raise _Unfilled(f"{metric} is at the limit the study's code returns there, so it is a bound, not a value to compare with")
    return got.value


def _operand(rec: Records, key: Key, where: dict[str, Pick]) -> float:
    if key.operand == "ref":
        return _reference(rec, key.metric, _matching(rec, where, key.metric))[0]
    if key.operand == "where":
        assert key.operand_where is not None
        _check_where(rec, key.operand_where, allow_each=False)
        form = key.form
        got = _measure(rec, key.metric, form, key.form_arg, key.operand_where)
    else:
        form, _, arg = key.operand_form.partition(":")
        got = _measure(rec, key.operand_metric, form, arg, where)
    if got.bound:
        raise _Unfilled("the value it is compared with is at the limit the study's code returns there, so it is a bound, not a value")
    return got.value


def _refuse_mean_over_changing_axis(rec: Records, metric: str, form: str, arg: str, where: dict[str, Pick],
                                    cells: list[dict[str, Any]], got: Measured) -> None:
    """A value over ``axis=all`` is refused where it is the result of none of the axis's values, by what FI's own record
    says the axis is. Asked where the value is measured, so a comparison, a ratio or a range of such means is refused too.

    Values that are names (:meth:`Records.names_alternatives`) are what the study compares: their trials are never put
    together, whatever their numbers and however few one of them has. Only a value (the form's own: a mean, a correlation) that
    reads the same at each of them stays, and without an interval, which would count the trials of all of them as repeats of one.

    A swept number may be averaged over, so a mean over it is refused only when the record shows the value changes with it:
    two values of the axis have 95% intervals that do not overlap; with no interval (one run each) only when no trial drew
    random numbers (``rec.drew`` is ``False``) and the values differ by more than a relative 1e-9 (or 1e-12 absolute):
    differences between settings that drew random numbers may be noise, and a record that does not say whether they drew keeps
    the disclosed pool."""
    statistic = _TOGETHER[form]
    if statistic in ("count", "reference"):
        return
    # the names first: how a result changes along a number is only read from the trials of one of them
    for axis in sorted((a for a, p in where.items() if p.kind == "all"), key=lambda a: not rec.names_alternatives(a)):
        named = rec.names_alternatives(axis)
        if not named and FORM_STATISTIC[form] != "mean":
            continue
        groups: dict[Any, list[dict[str, Any]]] = {}
        for c in cells:
            groups.setdefault(freeze(c["cell"].get(axis)), []).append(c)
        if len(groups) < 2:
            continue
        found: list[tuple[float, float | None, float | None]] = []
        at: list[Any] = []
        for group in groups.values():
            values = _trials(group, metric)
            if not values:
                continue  # a setting that gave no number says nothing about a change
            mean, lo, hi = _tt.summary(values)["mean"], None, None
            try:
                if not named:
                    mean, lo, hi = _interval(rec, group, metric)[:3]
                elif statistic != "mean":
                    mean = _measure_cells(rec, metric, statistic, arg, group).value
            except _Unfilled:
                if named:
                    continue  # no such value at that one
            found.append((mean, lo, hi))
            at.append(group[0]["cell"].get(axis))
        if len(found) < 2:
            continue
        name = rec.short(axis)
        low, high = min(f[0] for f in found), max(f[0] for f in found)
        if named:
            same = _one_number(low, high) or sig(low) == sig(high)
            # the same correlation at each of two names that lie apart is not the correlation of their trials together
            other = same and statistic == "corr" and not (_one_number(got.value, low) or sig(got.value) == sig(low))
            if same and not other and (got.kind != "interval" and form != "se" or got.same):
                continue
            said = [_setting_words({name: v}) for v in at]
            word = _STATISTIC_WORDS[statistic]
            what = metric if statistic == "mean" else f"the {word} of {metric}"
            if other:
                fact = (f"{what} is {sig(low)} at each {name}, and {sig(got.value)} over the trials of all of them "
                        "together, which is the result of none of them")
            elif same:
                fact = f"{what} is {sig(low)} at each {name}, and the trials of different ones have no common interval"
            elif len(found) <= _NAMED_OUTCOMES:
                fact = (f"{what} is " + ", ".join(f"{sig(f[0])} at {w}" for f, w in zip(found, said))
                        + f"; a {word} over them is the result of none of them")
            else:
                fact = (f"{what} goes from {sig(low)} to {sig(high)} over the {len(found)} values of {name}, which are "
                        f"names; a {word} over them is the result of none of them")
            raise _Unfilled(f"{fact}: name one value of {name}, or mark it =each", fact, pools=axis)
        for i, (x, xl, xu) in enumerate(found):
            for y, yl, yu in found[i + 1:]:
                if _one_number(x, y):
                    continue  # the same value (a computed zero is not a change in the 15th place)
                if None not in (xl, xu, yl, yu):
                    apart = xu < yl or yu < xl  # type: ignore[operator]
                else:
                    apart = rec.drew is False
                if apart:
                    fact = (f"{metric} changes with {name} (from {sig(low, 4)} to {sig(high, 4)} over its values), "
                            f"so a mean over all of them describes none of them")
                    raise _Unfilled(f"{fact}: give {name} one value, or mark it =each", fact, pools=axis)


def _one_number(x: float, y: float) -> bool:
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)


def _one(rec: Records, key: Key, where: dict[str, Pick]) -> Measured:
    got = _measure(rec, key.metric, key.form, key.form_arg, where)
    if not key.op:
        return got
    if key.form not in _SCALAR:
        raise _Unfilled(f"{key.op} works on one number; {key.form} is not (use {', '.join(sorted(_SCALAR))})")
    return _combine(key, got, _operand(rec, key, where))


def _number_word(k: int) -> str:
    return _WORDS[k] if 0 <= k < len(_WORDS) else str(k)


def _setting_words(setting: dict[str, Any]) -> str:
    return ", ".join(f"no {a}" if v is None else f"{a} = {v}" for a, v in setting.items())


#: A setting's label in a plan: its words, then its unit (or another remark) in one bracket at the end.
_LABEL = re.compile(r"(.*\S)\s*\(([^()]*)\)")


def _paper_setting_words(setting: dict[str, Any], rec: Records | None) -> str:
    """:func:`_setting_words` as the paper says it: the plan's label of a setting for its name in the code, the label's unit
    after the number ("speed $v$ = 5 mm/s", never "speed_mm_s = 5"). A bracket with a word longer than any unit is a remark and
    stays in the name ("speed (nominal) = 5"); beside a value that is no number it is left out. A setting without a label
    keeps its name."""
    said = []
    for a, v in setting.items():
        label = rec.label(a) if rec is not None else a
        if label == a:
            said.append(_setting_words({a: v}))
            continue
        name, unit = m.groups() if (m := _LABEL.fullmatch(label)) else (label, "")
        name = name[0].lower() + name[1:] if name[1:2].islower() else name
        number = isinstance(v, (int, float)) and not isinstance(v, bool)
        if number and re.search(r"[^\W\d_]{5}", unit):
            name, unit = f"{name} ({unit})", ""
        said.append(f"no {name}" if v is None else f"{name} = {v}" + (f" {unit.strip()}" if number and unit.strip() else ""))
    return ", ".join(said)


def _missing_words(missing: list[tuple[Any, ...]], each: list[str], universe: list[tuple[Any, ...]]) -> str:
    """Which settings of a ``| range`` gave no number, said whole and compactly. A set that is every combination of some
    values of the axes (the usual case: every value of one setting at fixed others) is one clause; any other set is split by
    its first axis until each part is such a clause. Nothing is cut off with a count: the words name every missing setting."""
    values = [distinct(c[i] for c in universe) for i in range(len(each))]

    def at(name: str, vs: list[Any]) -> str:
        """The values ``vs`` of one axis; ``None`` is a setting run without it."""
        held = [str(v) for v in vs if v is not None]
        said = [f"{name} = " + (", ".join(held[:-1]) + " or " if held[1:] else "") + held[-1]] if held else []
        return " or ".join([*said, *([f"no {name}"] if len(held) < len(vs) else [])])

    def clause(group: list[tuple[Any, ...]], axes: list[int]) -> list[str]:
        seen = {i: distinct(c[i] for c in group) for i in axes}
        size = 1
        for i in axes:
            size *= len(seen[i])
        if size == len({freeze(tuple(c[i] for i in axes)) for c in group}):  # every combination of the values seen is missing
            every = [i for i in axes if len(seen[i]) > 1 and len(seen[i]) == len(values[i])]
            said = [at(each[i], seen[i]) for i in axes if i not in every]
            if every:
                said.append("for " + " and ".join(f"every {each[i]}" for i in every))
            return [", ".join(said)]
        i = next(i for i in axes if len(seen[i]) > 1)
        rest = [j for j in axes if j != i]
        rows = {freeze(v): {freeze(tuple(c[j] for j in rest)) for c in group if c[i] == v} for v in seen[i]}
        out: list[str] = []
        done: set[Any] = set()
        for v in seen[i]:
            if freeze(v) in done:
                continue
            same = [w for w in seen[i] if rows[freeze(w)] == rows[freeze(v)]]
            done.update(freeze(w) for w in same)
            out += [at(each[i], same) + (f", {t}" if t else "") for t in (clause([c for c in group if c[i] in same], rest) if rest else [""])]
        return out

    return "; ".join(clause(distinct(missing), list(range(len(each)))))


def _as_one(value: Any) -> Any:
    """``value`` as one text for every way Python holds it equal: 2, 2.0 and True == 1 are one setting (in a list too)."""
    if isinstance(value, (list, tuple)):
        return [_as_one(v) for v in value]
    return float(value) if isinstance(value, (int, float)) else value


def _combinations(cells: list[dict[str, Any]], each: list[str]) -> list[tuple[Any, ...]]:
    """Each combination of values of the axes ``each`` among ``cells``, once, in their order (``None`` for an axis a cell
    does not have)."""
    found: dict[str, tuple[Any, ...]] = {}
    for c in cells:
        combo = tuple(c["cell"].get(a) for a in each)
        found.setdefault(json.dumps([_as_one(v) for v in combo], default=str, sort_keys=True), combo)
    return list(found.values())


def _reduce(rec: Records, key: Key) -> tuple[Measured, str]:
    each = [a for a, p in key.where.items() if p.kind == "each"]
    if not each:
        raise _Unfilled(f"{key.reducer} works over axes marked =each; none is")
    if key.form not in _SCALAR and not (key.reducer == "count_where" and key.form == "mean"):
        raise _Unfilled(f"{key.reducer} works on one number per setting; {key.form} is not")
    cells = rec.carrying(key.metric)
    if key.word == RANGE_BRIEF:
        named = {a: p.value for a, p in key.where.items() if p.kind == "value"}
        cells = [c for c in cells if all(a in c["cell"] and _key_names(c["cell"][a], v) for a, v in named.items())]
    combos = _combinations(cells, each)
    if not combos:
        raise _Unfilled(f"no trials of {key.metric}")
    combos_all = list(combos)
    settings: list[dict[str, Any]] = []
    results: list[Measured] = []
    kept: list[tuple[Any, ...]] = []
    empty: list[tuple[Any, ...]] = []
    for combo in combos:
        fixed = {a: (Pick("value", combo[each.index(a)]) if a in each else p) for a, p in key.where.items()}
        here = _setting_words(dict(zip(each, combo)))
        try:
            results.append(_one(rec, key, fixed))
        except _NoNumbers as why:
            if key.reducer != "range":  # a largest, smallest or count over fewer settings than the sentence says is wrong, not partial
                raise _Unfilled(f"not computable at {here}: {why}") from None
            empty.append(combo)  # a range names the settings that gave a number and says which gave none
            continue
        except _Unfilled as why:
            raise _not_there(here, why) from None
        kept.append(combo)
        settings.append(dict(zip(each, combo)))
    if not results:
        raise _Unfilled(f"{key.metric} has no numeric trials at any of the settings")
    combos = kept
    if not empty:
        note = ""
    elif key.word == RANGE_BRIEF:
        # counted in the study's settings, not in the values compared inside each run (124 settings, never "672 of 692"):
        # one has a value when it has it at any of them
        outer = [i for i, a in enumerate(each) if a not in rec.in_run_axes()]
        held, ran = ({json.dumps([_as_one(c[i]) for i in outer], default=str, sort_keys=True) for c in some}
                     for some in (kept, combos_all))
        note = f" ({len(held)} of {len(ran)} settings)" if len(held) < len(ran) else ""
    else:
        note = f" (no number {'at' if len(empty) == 1 else 'where'} {_missing_words(empty, each, combos_all)})"
    xs = [m.value for m in results]
    r = key.reducer
    kind = results[0].kind if key.op == "" else ("ratio" if key.op == "ratio" else "plain")
    if key.op == "" and any(m.kind in ("exact", "whole") for m in results):
        kind = "exact" if any(m.kind == "exact" for m in results) else "whole"  # a value picked from settings, one of which is exact, is written exactly where four figures change it
    if r == "count_where":
        if key.form != "mean" or key.op:
            raise _Unfilled("count_where compares each setting's mean with the plan's reference; use form mean, no op")
        k = 0
        for combo, m in zip(combos, results):
            fixed = {a: (Pick("value", combo[each.index(a)]) if a in each else p) for a, p in key.where.items()}
            cells = _matching(rec, fixed, key.metric)
            ref, ref_kind = _reference(rec, key.metric, cells)
            if m.bound and not _capped.decides(m.bound, ref_kind, ref, m.value):
                raise _Unfilled(f"count_where cannot count a setting whose mean is at the limit the study's code returns "
                                f"({_capped.WORDS[m.bound]} {sig(m.value)}): the limit does not say whether it meets the reference")
            obs, shared = _observations(rec, cells, key.metric)
            s = {**_tt.summary(obs, rec.is_proportion(key.metric)), **_numerical(cells, key.metric)}
            if shared:
                if len(obs) < 2:
                    raise _Unfilled("the settings share their random draws and fewer than two different draws gave a "
                                    "value, so there is no interval to compare with the reference")
                half = _stats._t95(len(obs) - 1) * s["sd"] / math.sqrt(len(obs))
                lo, hi, _how = _tt.widened(s["mean"], s["mean"] - half, s["mean"] + half, "", s)
            else:
                lo, hi, _how = _tt.interval(s)
            if m.bound:
                lo = hi = m.value  # the limit decides it (checked above): the interval of the held trials adds no doubt
            k += _rbs.comparison(ref_kind, ref, m.value, lo, hi, s["n"]) == key.word
        return Measured(k, "words", words=_number_word(k), note=note), "count"
    if r in ("min", "max"):
        at = xs.index((min if r == "min" else max)(xs))
        return Measured(xs[at], kind, note=note, bound=results[at].bound), r
    if r == "max_abs":
        at = xs.index(max(xs, key=abs))
        side = results[at].bound
        if side and (side == _capped.AT_LEAST) != (xs[at] >= 0):
            raise _Unfilled("the largest size is a value held at the limit the study's code returns, on the side that does not "
                            "bound its size")
        return Measured(abs(xs[at]), kind, note=note, bound=_capped.AT_LEAST if side else ""), r
    if r == "range":
        if key.word == RANGE_BRIEF and sig(min(xs), 4) == sig(max(xs), 4):
            return Measured(xs[0], kind, note=note), r  # one number as the paper writes it, not "1.000 to 1.000"
        return Measured(min(xs), kind, parts=[min(xs), max(xs)], note=note,
                        sides=[results[xs.index(min(xs))].bound, results[xs.index(max(xs))].bound] if any(m.bound for m in results) else []), r
    pick = xs.index(min(xs) if r == "argmin" else max(xs))
    return Measured(xs[pick], "words", words=f"at {_paper_setting_words(settings[pick], rec)}", note=note), r


#: The forms of a key a declared largest or smallest answers with FI's own value; ``n``, ``failed`` and ``ref`` read the record
#: as for any result (how many trials, how many failed, the plan's reference).
_EXTREME_FORMS = ("mean", "mean_ci", "ci", "pm")
_EXTREME_AS_BEFORE = ("n", "failed", "ref")


def _higher_words(entry: dict[str, Any], percent: bool = False, rec: Records | None = None) -> str:
    """The designs found with a confirmed value past a split pick's interval, in the paper's words
    (:func:`core.extremes.higher_words`); ``""`` when there are none. A value of a result 0 or 1 in every run (``how:
    count``) is printed as the record holds it ("1"), never "1.000"."""
    exact = entry.get("how") == "count"
    return _extremes.higher_words(
        entry, number=lambda x: (_extremes.zero_one_text(x * (100.0 if percent else 1.0)) if exact
                                 else sig(x * (100.0 if percent else 1.0), 4)) + ("%" if percent else ""),
        where=lambda c: (_paper_setting_words(c.get("at") or {}, rec) or "the one setting") + ", " + _extremes.runs_words(c))


def _measured_leads(entry: dict[str, Any], rec: Records | None) -> bool:
    """Whether a bound over several candidates is printed after the value measured: in a study where no trial drew random
    numbers the largest of the measured values is itself a result, and the bound says only how far the numerical errors
    could move it. Leading with the bound gave the reader a number no run gave ("at least 42.23" for a measured 50)."""
    return (rec is not None and rec.drew is False and entry.get("how") in ("at_least", "at_most")
            and int(entry.get("m") or 0) >= 2 and _finite(entry.get("value")))


def _point_words(entry: dict[str, Any], percent: bool = False, rec: Records | None = None,
                 metric: str = "", leads: bool = False) -> tuple[str, bool]:
    """The candidate an at-least (at-most) value over several candidates comes from, in the paper's words
    (:func:`core.extremes.point_words`), with the design it ran at in a search study (its ``design_from``, for a result
    the search watches); ``("", False)`` for one candidate. The flag says whether the design was said."""
    said: list[str] = []

    def design(winner: dict[str, Any]) -> str:
        df = winner.get(_optimise_search.DESIGN_FROM)
        if rec is None or not isinstance(df, dict) or metric not in (df.get("results") or ()):
            return ""
        # the words of core.optimise_search.design_says for one row, without its alternative (among the settings named
        # already) or the reason a row is at the starting design (the label says it)
        words = {"start": "the starting design",
                 "best": ("the design reported, one the plan names" if df.get("named") else
                          "the design reported" if df.get("check_kept") else "the best design found")}.get(df.get("at"), "")
        said.extend([words] if words else [])
        return words

    text = _extremes.point_words(
        entry, number=lambda x, digits: sig(x * (100.0 if percent else 1.0), digits) + ("%" if percent else ""),
        where=lambda at: _paper_setting_words(at, rec), design=design, leads=leads)
    return text, bool(said)


def _same_places(value: str, bound: str) -> tuple[str, str]:
    """A value and the bound printed beside it without the zeros after the decimal point that both end with: "70" and "at
    least 65", never "70.00" beside an error of 5. A number with a digit there, in either of them, keeps both as they are."""
    pair = [re.fullmatch(r"(.*?\d+)\.(\d+)(%?)", t) for t in (value, bound)]
    if not all(pair):
        return value, bound
    zeros = min(len(m[2]) - len(m[2].rstrip("0")) for m in pair if m)
    cut = [m[2][:len(m[2]) - zeros] for m in pair if m]
    return tuple(m[1] + (f".{d}" if d else "") + m[3] for m, d in zip(pair, cut) if m)  # type: ignore[return-value]


def _extreme_how(entry: dict[str, Any], kind: str, many: bool) -> str:
    """How an at-least (at-most) value of a declared extreme was found, in a few words: how many candidates were judged
    together, and those left out for an error not recorded (:func:`core.extremes.unrecorded_words`)."""
    left = _extremes.unrecorded_words(entry)
    if entry.get("m") == 1:
        how = "one candidate judged" if left else "one candidate"
    else:
        how = f"the {kind} of {entry.get('m')} candidates judged together" + (" over the settings" if many else "")
    return how + (f"; {left}" if left else "")


def _extreme_measured(entry: dict[str, Any], kind: str, many: bool, percent: bool = False, rec: Records | None = None,
                      metric: str = "") -> Measured:
    """One entry of :func:`core.extremes.judge` as a value to print: the picked candidate's value with its 95% interval
    (with :func:`core.extremes.pick_words` when it was picked from two or more candidates, and the designs found with a
    confirmed value past it, when there are any), or "at least" / "at most" its bound (with the candidate it comes from
    and where it is, over two or more candidates); a result 0 or 1 in every run as its value and how many runs gave it
    (:func:`core.extremes.count_words`, which says a pick on ``select_by`` itself), never a bound. When no trial drew random
    numbers (``rec.drew`` is ``False``) the interval is the value's numerical error and is called that: "95% CI" beside one
    computed value read as a sampling interval the study cannot have; and a bound over several candidates follows the value
    measured instead of standing for it (:func:`_measured_leads`). One candidate with no recorded error is its value, said to have
    no interval."""
    if entry.get("how") is None:
        raise _Unfilled(f"FI has no value of it there: {entry.get('why') or 'no candidate'}")
    if entry["how"] == "no_interval":  # printed as any other value FI holds with no interval, and said to have none
        kind = None if rec is None else "exact" if metric in rec.whole_numbers() else _exact_kind(rec, metric, [], [entry["value"]])
        return Measured(entry["value"], kind or "plain", note=f" ({_extremes.no_interval_words(entry)})",
                        brief_note=f" ({_extremes.NO_INTERVAL.partition(':')[0]})")
    if entry["how"] == "count":
        shown = _extremes.zero_one_text(entry["value"] * (100.0 if percent else 1.0)) + ("%" if percent else "")
        return Measured(entry["value"], "words", words=shown, note=f" ({_extremes.count_words(entry)})")
    left = _extremes.unrecorded_words(entry)
    if entry["how"] == "split" and (entry.get("winner") or {}).get("se") == 0 and not _extremes.pick_words(entry):
        return Measured(entry["value"], "exact")  # one value the plan declares exact: an interval of no width is none
    if entry["how"] == "split":
        # what the value is (one candidate picked from several, so never a mean over them), the higher designs found and
        # the candidates left out, in one parenthesis: the writer's next words never read as the last design's
        said = [w for w in (_extremes.pick_words(entry), _higher_words(entry, percent, rec), left) if w]
        note = " (" + "; ".join(said) + ")" if said else ""
        return Measured(entry["value"], "interval", entry["low"], entry["high"],
                        NUMERICAL_ERROR if rec is not None and rec.drew is False else
                        "95% interval of the candidate picked on a separate sample", note=note,
                        brief_note=(" (" + "; ".join(said[1:]) + ")" if said[1:] else "") if _extremes.pick_words(entry) else None)
    shown = _extremes.bound_text(entry["how"], entry["bound"], lambda x, d: sig(x, d) + ("%" if percent else ""),
                                 4, 100.0 if percent else 1.0)
    if _measured_leads(entry, rec):
        point, own = _point_words(entry, percent, rec, metric, leads=True)
        # a reader meets it in the middle of a sentence, the Abstract's too: short, and no word of FI's own
        value, shown = _same_places(sig(entry["value"] * (100.0 if percent else 1.0), 4) + ("%" if percent else ""), shown)
        said = [f"the {kind} of {entry.get('m')}" + (f", {point}" if point.startswith("at ") else f"; {point}" if point else ""),
                f"{shown} with the numerical errors", left]
        # the paper's text leaves out what says nothing more there, and the supplement says it (bounds_list)
        brief = [said[0] if point.startswith("at ") else f"the {kind} of {entry.get('m')}", "" if shown.split()[-1] == value else said[1], left]
        return Measured(entry["value"], "words", words=value, note=f" ({'; '.join(s for s in said if s)})",
                        brief_note=f" ({'; '.join(s for s in brief if s)})" if brief != said else None, own_design=own)
    # the candidate it comes from and where, so a value over several settings can be matched with that candidate's own
    # value elsewhere (not in _extreme_how: | argmax reads that and already says where)
    point, own = _point_words(entry, percent, rec, metric)
    if not point and entry.get("m") == 1:  # the bound alone hides what was measured: a measured 5.0 met a limit of 5, its bound 4.8 does not
        point = f"measured {sig(entry['value'] * (100.0 if percent else 1.0), 4)}" + ("%" if percent else "")
    return Measured(entry["bound"], "words", words=shown, judged=int(entry.get("m") or 0) > 1,
                    note=f" ({_extreme_how(entry, kind, many)}" + (f"; {point}" if point else "") + ")", own_design=own)


def extreme_at(rec: Records, metric: str, cell: dict[str, Any]) -> dict[str, Any] | None:
    """FI's value (one entry of :func:`core.extremes.judge`) of a declared largest or smallest at the one setting ``cell`` (the
    settings of a record), for a table that has a number for each setting; ``None`` when the plan does not declare ``metric`` so."""
    whole = rec.extremes().get(metric)
    if not whole:
        return None
    over = set(whole.get("over") or []) & set(whole.get("axes") or [])
    keys, fixed = _extremes.matching(whole, cell), {a: v for a, v in cell.items() if a in over}
    if fixed or not keys:
        return _extremes.within(whole, keys, fixed)
    return whole["groups"][keys[0]] if len(keys) == 1 else _extremes.union(whole, keys)


def bound_only(rec: Records, entry: dict[str, Any] | None) -> str:
    """``at_least`` / ``at_most`` when such a value is printed as a bound (:func:`_measured_leads`), else ``""``."""
    how = str((entry or {}).get("how") or "")
    return how if entry and how in ("at_least", "at_most") and not _measured_leads(entry, rec) else ""


def _extreme_value(rec: Records, key: Key) -> Measured | None:
    """A key on a result the plan declares largest or smallest, from FI's own value (core/extremes.py): a plain key reads
    the group its settings name (several groups: one value over all their candidates, always "at least" / "at most");
    ``| max`` (``| min`` for a smallest) is that value over the settings marked =each; ``| range`` the range of FI's
    values of those settings; ``| argmax`` (``| argmin``) where the candidate FI reports over them is. A key that names one
    value of an axis the result is the largest over reads the candidates at that value only (:func:`core.extremes.within`):
    "the largest at one method" is the largest of that method's candidates, never the mean of its runs, which for runs at
    different designs is the value of no design. ``None`` for a form read as for any result (:data:`_EXTREME_AS_BEFORE`);
    ``| max_abs`` is refused (the largest absolute value of a largest or a smallest is not FI's value of either)."""
    entry = rec.extremes().get(key.metric) or {}
    kind = str(entry.get("kind") or "largest")
    if key.form in _EXTREME_AS_BEFORE:
        return None
    if key.reducer == "max_abs":
        raise _Unfilled(f"{key.metric} is the {kind} of several candidates: FI gives its {kind} (| "
                        f"{'max' if kind == 'largest' else 'min'}), not the largest absolute value")
    over = set(entry.get("over") or []) & set(entry.get("axes") or [])
    fixed = {a: p.value for a, p in key.where.items() if p.kind == "value" and a in over}
    if key.form not in _EXTREME_FORMS:
        raise _Unfilled(f"{key.metric} is the {kind} of several candidates: FI gives its value ({', '.join(_EXTREME_FORMS)}),"
                        f" not a {key.form}")
    if key.op:
        raise _Unfilled(f"{key.metric} is the {kind} of several candidates: FI does not take a difference or a ratio of it; "
                        "write its value with no op and say what it is compared with in words")
    picks = {a: p.value for a, p in key.where.items() if p.kind == "value"}
    keys = _extremes.matching(entry, picks)
    if not keys:
        raise _NoNumbers(f"FI has no value of {key.metric} at that setting")

    def one_of(group_keys: list[str]) -> dict[str, Any]:
        """FI's value over the candidates of ``group_keys`` (at the named values of ``over`` only, when the key names any)."""
        if fixed:
            got = _extremes.within(entry, group_keys, fixed)
            if not got.get("candidates"):
                raise _NoNumbers(f"FI has no candidate of {key.metric} at {_setting_words(fixed)}")
            return got
        return entry["groups"][group_keys[0]] if len(group_keys) == 1 else _extremes.union(entry, group_keys)

    if not key.reducer:
        if key.form in ("ci", "pm") and one_of(keys).get("how") == "no_interval":
            raise _Unfilled(f"{key.metric} has {_extremes.no_interval_words(one_of(keys))}; use the value alone")
        return _extreme_measured(one_of(keys), kind, len(keys) > 1, key.percent, rec, key.metric)
    top = "max" if kind == "largest" else "min"
    if key.reducer == "count_where":
        raise _Unfilled(f"{key.metric} is the {kind} of several candidates: FI does not count settings by it against a "
                        "reference")
    if key.reducer in ("max", "min"):
        if key.reducer != top:
            raise _Unfilled(f"{key.metric} is a {kind}; FI gives its {kind} over settings (| {top}), not its "
                            f"{'smallest' if top == 'max' else 'largest'}")
        return _extreme_measured(_extremes.within(entry, keys, fixed, select=False) if fixed else _extremes.union(entry, keys),
                                 kind, len(keys) > 1, key.percent, rec, key.metric)
    if key.reducer in ("argmax", "argmin"):
        if key.reducer != "arg" + top:
            raise _Unfilled(f"{key.metric} is a {kind}; FI says where its {kind} is (| arg{top})")
        one = _extremes.within(entry, keys, fixed, select=False) if fixed else _extremes.union(entry, keys)
        if one.get("how") is None:
            raise _Unfilled(f"FI has no value of it there: {one.get('why') or 'no candidate'}")
        if one["how"] == "count":
            raise _Unfilled(f"{key.metric} is 0 or 1 in every run ({_extremes.count_words(one)}): no one place holds its "
                            f"{kind}; write its value with no | arg{top}")
        at = dict((one.get("winner") or {}).get("at") or {})
        how = _extreme_how(one, kind, len(keys) > 1)
        return Measured(one["value"], "words", words=f"at {_paper_setting_words(at, rec)}",
                        note=f" ({how}; picked on the same data)" if one.get("same_data") else f" ({how})")
    if key.reducer == "range":
        groups = [one_of([k]) for k in keys]
        if any(g.get("how") is None for g in groups):
            empty = [k for k, g in zip(keys, groups) if g.get("how") is None]
            raise _Unfilled(f"FI has no value of {key.metric} at {'; '.join(empty)}")
        leads = [_measured_leads(g, rec) for g in groups]
        xs = [g["value"] if g["how"] in ("split", "count", "no_interval") or first else g["bound"] for g, first in zip(groups, leads)]
        # a count (a result 0 or 1 in every run) is no bound: only "at least" / "at most" settings are counted as bounds
        bounds = sum(1 for g, first in zip(groups, leads) if g["how"] in ("at_least", "at_most") and not first)
        word = "at least" if kind == "largest" else "at most"
        # what the plain key and | max say beside a value, said for the range too: the candidates left out for an error not
        # recorded, and the designs found with a confirmed value past a split pick. Each setting's words come from its own
        # value: the bound words count only the settings whose value is a bound
        said = ([f"{word}, " + ("in each setting" if bounds == len(groups) else f"in {bounds} of the {len(groups)} settings")]
                if bounds else [])
        if alone := [g for g in groups if g["how"] == "no_interval"]:
            said += [("in each setting" if len(alone) == len(groups) else f"in {len(alone)} of the {len(groups)} settings")
                     + f", {_extremes.no_interval_words(*alone)}"]
        if any(leads):
            said += [("in each setting" if all(leads) else f"in {sum(leads)} of the {len(groups)} settings")
                     + f", the {kind} measured over its candidates"]
        # a setting's value picked from several candidates is no mean over them, as the plain key says: a split pick, or a
        # count's pick on `select_by` (a metric's groups are all counts or none), each in its own plain key's words
        picks = [g for g in groups if _extremes.pick_words(g) or _extremes.counted_pick(g)]
        if picks:
            how = ("the candidate picked on a separate sample" if any(g["how"] == "split" for g in picks)
                   else f"the candidate picked on `{picks[0].get('select_by')}`")
            said += [("in each setting" if len(picks) == len(groups) else f"in {len(picks)} of the {len(groups)} settings")
                     + ", " + how]
            # the candidates of the picked settings that returned no selection value, as each plain key says them, in
            # one total on the same basis (judged ones for a split pick; every one for a count, which reads no error)
            unselected = _extremes.unselected_words({
                "how": picks[0]["how"], "m": sum(int(g.get("m") or 0) for g in picks),
                "candidates": [c for g in picks for c in g.get("candidates") or []],
                **({"picked": {}} if picks[0]["how"] == "count" else {})})
            if unselected:
                there = ("" if len(picks) == len(groups) else "in that setting, " if len(picks) == 1
                         else "in those settings, ")
                said += [there + unselected]
        left = _extremes.unrecorded_words({"unrecorded": [c for g in groups for c in g.get("unrecorded") or []],
                                           "m": sum(int(g.get("m") or 0) for g in groups)})
        said += [left] if left else []
        # the higher designs of every setting in one phrase, named up to the cap of core.extremes.higher_words in all
        # a result 0 or 1 in every run: its two ends as the record holds them (0 to 1), never rounded to 1.000
        counted = all(g["how"] == "count" for g in groups)
        higher = _higher_words({"kind": kind, "beyond": [c for g in groups for c in g.get("beyond") or []],
                                **({"how": "count"} if counted else {})}, key.percent, rec)
        said += [higher] if higher else []
        def side(end: float) -> str:
            """The ``how`` an end is printed as: a bound's when any setting whose value is that end is a bound (a bound
            and a point equal at an end print the bound's safe side, in any order of the settings), else the point's."""
            tied = ["measured" if first else str(g["how"]) for g, x, first in zip(groups, xs, leads) if x == end]
            return next((h for h in tied if h in ("at_least", "at_most")), tied[0])

        return Measured(min(xs), "exact" if counted else "plain", parts=[min(xs), max(xs)],
                        note=f" ({'; '.join(said)})" if said else "", sides=[side(min(xs)), side(max(xs))])
    raise _Unfilled(f"{key.reducer} does not apply to the {kind} of several candidates")


#: How each kind of interval FI prints is named in the paper, by what :func:`_interval` says it is.
_INTERVALS_SAID = (("Wilson", "of a share of the trials", "a Wilson interval"),
                   ("different random draws", "of a mean over settings that share their random draws",
                    "a Student t interval over the different draws"),
                   ("t interval", "of a mean", "a Student t interval over the trials that gave a value"))
#: The most settings and results whose intervals the analysis is given one by one.
MAX_INTERVAL_LINES = 150


def _printed_values(rec: Records) -> tuple[list[tuple[str, dict[str, Any], Measured]], bool]:
    """``(rows, whole)``: each result the plan declares, at each setting that gave a value: ``(result, setting, value)``,
    the value with the interval the paper's keys print (:func:`_measure`), or alone where there is none; ``whole`` is False
    when there are more than :data:`MAX_INTERVAL_LINES`. A largest or a smallest is not here: its interval is another kind."""
    declared = _tt.declared_results(rec.protocol)
    rows: list[tuple[str, dict[str, Any], Measured]] = []
    for metric in rec.metrics():
        if metric not in declared or metric in rec.extremes():
            continue
        each = [a for a in rec.varied() if a not in rec.once_per_run(metric)]
        for combo in _combinations(rec.carrying(metric), each):
            if len(rows) >= MAX_INTERVAL_LINES:
                return rows, False
            setting = {a: v for a, v in zip(each, combo) if v is not None}
            where = {a: Pick("value", setting[a]) if a in setting else Pick("all") for a in rec.varied()}
            for form in ("mean_ci", "mean"):
                try:
                    rows.append((metric, setting, _measure(rec, metric, form, "", where)))
                    break
                except _Unfilled:
                    continue
    return rows, True


#: The words of an interval over settings that ran on the same draws (:func:`fmt`), which the paper says once what they mean.
SHARED_DRAWS = "shared draws"


def says_shared_draws(text: str, rec: Records | None) -> bool:
    """Whether a value of ``text`` (filled, or still a key) counts "shared draws"."""
    return SHARED_DRAWS in without_marks(text) or rec is not None and any(
        SHARED_DRAWS in resolve(key, rec).text for key in keys_in(text))


def intervals_sentence(rec: Records | None, paper: str | None = None) -> str:
    """What the paper says once of its intervals: by which method they are made, read from the intervals the paper prints
    (:func:`_printed_values`), so it names no method the study only planned; that the interval of a value found between two
    steps takes in the gap between them; and what "shared draws" are. ``""`` when there is nothing to say.

    ``paper`` is the text the sentence goes into: the words are explained only where a value of it has them. Records in
    which settings share draws are not enough: two results of one run share its draws and no value averages them."""
    if rec is None:
        return ""
    methods = [m.method for _name, _setting, m in _printed_values(rec)[0] if m.kind == "interval" and not m.same]
    said = [f"that {of} is {what}" for kind, of, what in _INTERVALS_SAID
            if any(kind in m and ("different random draws" in m and "t interval" in m) == (kind == "different random draws")
                   for m in methods)]
    made = [f"Of the {round(float(INTERVAL_LEVEL) * 100)}% intervals, " + (
        said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]) + "."] if said else []
    if any(any(_tt.sides(m)) for c in rec.cells for m in c["metrics"].values()):
        made.append("The interval of a value a run finds between two steps includes the gap between them.")
    if rec.share_draws(rec.cells) and (paper is None or says_shared_draws(paper, rec)):
        made.append('"Shared draws": the settings averaged ran on the same sets of random numbers, and each set counts once.')
    return " ".join(made)


_HOW_MANY = "; the supplement says for each how many there were."


def _picks_sentence(rec: Records) -> str:
    """How a value picked among several candidates was found, said once, when FI prints such a value; ``""`` else."""
    kinds = {str(entry.get("kind") or "largest") for entry in rec.extremes().values() if isinstance(entry, dict)
             for g in (entry.get("groups") or {}).values() if g.get("how") == "split" and int(g.get("m") or 0) > 1}
    if not kinds:
        return ""
    return (f"Where a value is the {' or '.join(k for k in ('largest', 'smallest') if k in kinds)} of several candidates, the "
            "candidate was picked on one sample and its value measured on another" + _HOW_MANY)


def bounds_sentence(rec: Records | None) -> str:
    """How a picked value was found and what "at least" and "at most" mean in the paper, each said once, when FI prints such
    a value for a result; ``""`` else."""
    if rec is None:
        return ""
    picks, words = _picks_sentence(rec), _bound_words_sentence(rec)
    if picks and words:  # where the number of candidates is told is said once
        picks = picks.removesuffix(_HOW_MANY) + "."
    return " ".join(s for s in (picks, words) if s)


def _bound_words_sentence(rec: Records) -> str:
    """What "at least" and "at most" mean in the paper, when FI prints such a value for a result; ``""`` else."""
    # (each setting's value, and the one over all of them, which is a bound when no setting's own is)
    judged = [(entry.get("kind"), g) for entry in rec.extremes().values() if isinstance(entry, dict) and entry.get("groups")
              for g in (*entry["groups"].values(),
                        *([_extremes.union(entry, list(entry["groups"]))] if len(entry["groups"]) > 1 else []))
              if g.get("how") in ("at_least", "at_most") and int(g.get("m") or 0) > 1 and not _measured_leads(g, rec)]
    said = [f'"{word}"' for word, how in (("at least", "at_least"), ("at most", "at_most"))
            if any(g.get("how") == how for _k, g in judged)]
    if not said:
        return ""
    kinds = [k for k in ("largest", "smallest") if any((kind or "largest") == k for kind, _g in judged)]
    return (f"A value given as {' or '.join(said)} is a one-sided {round(_extremes.LEVEL * 100)}% bound on the "
            f"{' or '.join(kinds)} of several candidates judged together; the supplement says for each how many there were and which one gave it.")


def bounds_list(markdown: str, rec: Records | None) -> str:
    """For the supplement: how each picked value and each "at least" or "at most" of the paper ``markdown`` was found, one
    line each, with the words its text leaves out (:attr:`Value.aside`); ``""`` when the paper prints none."""
    lines: list[str] = []
    for shown in keys_in(markdown) if rec is not None else []:
        value = resolve(shown, rec)
        if not value.aside:
            continue
        key = _in_axis_names(rec, parse(shown))
        at = _paper_setting_words({a: p.value for a, p in key.where.items() if p.kind == "value"}, rec)
        lines.append(f"- {begins(rec.in_sentence(key.metric))}{f' at {at}' if at else ''}: {value.text}.")
    return "\n".join(dict.fromkeys(lines))


def analysis_intervals(rec: Records | None) -> str:
    """What the analysis is told of the intervals: the ones the paper prints, setting by setting, with enough figures to
    say on which side of an end a reference lies, and that they are the only ones. The study's own code also prints
    intervals, by a method of its own; the analysis then found a value just outside where the paper's interval holds it,
    and the paper said both. ``""`` when no result has an interval."""
    if not (method := intervals_sentence(rec)):
        return ""
    assert rec is not None
    rows, whole = _printed_values(rec)
    def said(m: Measured) -> str:
        value, ends = sig(m.value, 5), [sig(x, 5) for x in (m.lower, m.upper) if x is not None]
        # ends that read as the value itself are the rounding of one number repeated, no interval
        return value + (f" ({ends[0]} to {ends[1]})" if m.kind == "interval" and len(ends) == 2 and set(ends) != {value} else "")

    lines = [f"- {name}" + (f" at {_setting_words(at)}" if at else "") + f": {said(m)}" for name, at, m in rows]
    return ("The paper prints one interval for each result at each setting, computed from the trials. " + method + " They are "
            "the only intervals of these results: quote these, and say from these alone whether a reference or a theory "
            "value lies inside an interval, or whether an interval of a difference from such a value holds zero. An "
            "interval of the same result in the script's output that was made another way is not in the paper: do not "
            "quote it, name its method or rest a finding on it."
            + ("\n" + "\n".join(lines) if whole else " (There are too many settings to list them here.)"))


_ARTICLE = re.compile(r"(?:the|an?)\b", re.IGNORECASE)


def begins(words: str) -> str:
    """A quantity's name as a sentence of FI's begins with it. A name that begins with a small word takes "The" (a symbol or
    a capital of the plan's stays as it is); one that holds a comma ("Peak load, all runs") is closed by one."""
    if _ARTICLE.match(words):
        words = words[0].upper() + words[1:]
    elif re.match(r"[a-z]{2}", words):
        words = "The " + words
    return words + _closing(words)


def _closing(words: str) -> str:
    """The comma that closes a name holding one outside its math ("Peak load, all runs"), where the sentence goes on."""
    return "," if "," in re.sub(r"\$[^$]*\$", "", words) else ""


def _the(words: str) -> str:
    """A quantity's name as FI's words compare with it: "the rated lifetime"."""
    return f"the {words}" if words[:1].isalpha() and not _ARTICLE.match(words) else words


def stopped(text: str, typed_stop: bool) -> str:
    """FI's sentence with one full stop: its own, or none when the writer's (``typed_stop``) follows the mark."""
    if typed_stop:
        return text[:-1] if text.endswith(".") else text
    return text if text.endswith((".", "!", "?")) else text + "."


#: The most setting values that name where a comparison came out otherwise; past it their number is said.
_NAMED_OUTCOMES = 4


def _versus_instead(rec: Records, key: Key, why: str) -> str:
    """What the writer can do when ``| vs ref`` has no reference to judge by: the plan gave none for this value, so there is
    no key that compares it (no other value is offered: whether a value is the one to compare with is the plan's to say, not
    a guess from the record), and the comparison is left out of the paper or said in words with no number."""
    if key.operand != "ref" or "gives no reference" not in why:
        return ""
    return (f". FI has no reference value for {key.metric} to compare it with, so no key can make this comparison: leave it "
            "out of the paper, or say it in words with no number")


def _versus_subject(rec: Records, key: Key) -> str:
    """What a comparison is of, for the sentence it makes when it stands by itself."""
    name = rec.in_sentence(key.metric)
    form = _VS_WITH_INTERVAL.get(key.form, key.form)
    return begins(f"the SD of {name}" if form == "sd" else
                  f"the correlation of {name} with {rec.in_sentence(key.form_arg)}" if form == "corr" else name)


def _versus(rec: Records, key: Key) -> tuple[str, list[float]]:
    """The words for ``| vs <reference>``: FI judges the measured value against the reference at each setting kept apart by
    =each, by that setting's own 95% interval (above: the whole interval over the reference; below: under it; otherwise the
    reference is inside it), and counts the outcomes. Nothing is left to the writer's choice of word. The words go on "<the
    value> is ..." and name the setting they hold for."""
    each = [a for a, p in key.where.items() if p.kind == "each"]
    key = replace(key, form=_VS_WITH_INTERVAL.get(key.form, key.form))
    pooled = [a for a, p in key.where.items() if p.kind == "all"]
    if pooled and not each:
        # One setting is judged by its own interval; pooling settings that differ in a varied axis would give one interval
        # over unlike trials, and the words would still say "at that setting".
        n = len(_matching(rec, key.where, key.metric))
        if n > 1:
            axis = rec.short(pooled[0])
            raise _Unfilled(f"| vs judges one setting or each setting; with {axis}=all it would pool {n} settings into one "
                            f"interval: mark {axis}=each to judge each value, or give it one value")
    if key.form not in _VS_INTERVAL:
        raise _Unfilled(f"vs judges a mean, an sd or a corr by the 95% interval of the measured value; {key.form} has none "
                        f"(use form {', '.join(_VS_INTERVAL)})")
    combos = _combinations(rec.carrying(key.metric), each)
    if not combos:
        raise _Unfilled(f"no trials of {key.metric}")
    # No axis kept apart: the key names one setting (every axis a value or =all, which _check_where has ensured), and
    # that setting is the single combination compared.
    verdicts: list[str] = []
    ratios: list[float] = []
    for combo in combos:
        fixed = {a: (Pick("value", combo[each.index(a)]) if a in each else p) for a, p in key.where.items()}
        here = _setting_words(dict(zip(each, combo)) if each else
                              {a: p.value for a, p in key.where.items() if p.kind == "value"}) or "that setting"
        try:
            got = _measure(rec, key.metric, _VS_INTERVAL[key.form], key.form_arg, fixed)
            ref = (_reference(rec, key.metric, _matching(rec, fixed, key.metric))[0] if key.operand == "ref"
                   else _operand_value(rec, key.operand_metric, fixed))
            if key.operand == "metric":
                if _setting_values(_matching(rec, fixed, key.operand_metric), key.operand_metric) is None:
                    raise _Unfilled(f"{key.operand_metric} is measured, not set by the setting, so it has no single value to "
                                    f"compare with")
            if got.bound:
                # a mean held at the study's limit has no interval: the limit settles the comparison only where the true
                # value, beyond the mean, cannot cross back over the reference
                verdict = ("above" if got.bound == _capped.AT_LEAST and got.value > ref else
                           "below" if got.bound == _capped.AT_MOST and got.value < ref else "")
                if not verdict:
                    raise _Unfilled(f"{key.metric} is at the limit the study's code returns there, so it is {_capped.WORDS[got.bound]} "
                                    f"{sig(got.value)}, and that does not say how it compares with the reference")
            elif got.lower is None or got.upper is None:
                raise _Unfilled("each setting ran once, so there is no interval to compare with")
            else:
                verdict = "above" if got.lower > ref else "below" if got.upper < ref else "within"
        except _Unfilled as why:
            raise _not_there(here, why, _versus_instead(rec, key, str(why))) from None
        verdicts.append(verdict)
        if ref != 0 and not got.bound:
            ratios.append(got.value / ref)
    # in the words of the paper: the quantity's own name, never an identifier of the code or how FI came by the value
    name = "the reference value"
    if key.operand != "ref":
        named = rec.label(key.operand_metric) != key.operand_metric
        name = _the(key.said if key.said and not named else rec.in_sentence(key.operand_metric))
    k = len(verdicts)
    count = {v: verdicts.count(v) for v in ("above", "within", "below")}
    said = {"above": "above", "below": "below", "within": "consistent with"}
    present = [v for v in ("above", "within", "below") if count[v]]
    at = rec.apart(key.metric, key.where) | (dict(zip(each, combos[0])) if k == 1 else {})
    held = f"at {_paper_setting_words(at, rec)}" if at else ""
    notes = [held] if held and k > 1 else []
    unit = f"values of {rec.in_sentence(each[0])}" if len(each) == 1 else "settings"
    if len(present) == 1:
        v = present[0]
        inside = " (inside the measured 95% interval)" if v == "within" else _closing(name)
        head = f"{said[v]} {name}{inside}" + (f" at all {k} {unit}" if k > 1 else f" {held}" if held else "")
    else:
        def which(v: str) -> str:
            """The settings with this outcome: by name while they are few, else how many."""
            its = [c for c, verdict in zip(combos, verdicts) if verdict == v]
            if len(its) * len(each) > _NAMED_OUTCOMES:
                return f"{count[v]}"
            said_so = [_paper_setting_words(dict(zip(each, c)), rec) for c in its]
            if len(each) == 1 and len(its) > 1 and all(c[0] is not None for c in its):  # "span = 2, 3 and 4 mm"
                named, _, last = said_so[-1].rpartition(" = ")
                return f"{named} = {', '.join(str(c[0]) for c in its[:-1])} and {last}"
            return "; ".join(said_so)

        first, rest = present[0], present[1:]
        where = which(first)  # by name while they are few, as the others are
        head = (f"{said[first]} {name}{_closing(name)} at {f'{where} of {k} {unit}' if where.isdigit() else where}, "
                + ", ".join(f"{said[v]} it at {which(v)}" for v in rest))
    if len(ratios) == k:
        spread = sig(min(ratios), 3) if sig(min(ratios), 3) == sig(max(ratios), 3) else f"{sig(min(ratios), 3)} to {sig(max(ratios), 3)}"
        notes.append(f"{spread} times it")
    head += f" ({'; '.join(notes)})" if notes else ""
    return rec.named_once(head), ([min(ratios), max(ratios)] if len(ratios) == k else [])


def _inputs(rec: Records, key: Key) -> dict[str, Any]:
    """What a filled key was computed from: the value's name, how many settings and trials it pools (the settings it
    averages over; a key with ``each`` lists none)."""
    try:
        if any(p.kind == "each" for p in key.where.values()):
            return {"value": key.metric, "settings": "each"}
        cells = _matching(rec, key.where, key.metric)
        return {"value": key.metric, "settings": len(cells), "trials": len(_trials(cells, key.metric))}
    except _Unfilled:
        return {}


def _in_axis_names(rec: Records, key: Key) -> Key:
    """``key`` with each axis named by the short name FI gave it turned back to the axis's own name (:func:`_settings_named`)."""
    return replace(key, where=_settings_named(rec, key.where),
                   operand_where=None if key.operand_where is None else _settings_named(rec, key.operand_where))


def _settings_named(rec: Records, where: dict[str, Pick]) -> dict[str, Pick]:
    """``where`` by the axes' own names, with ``all`` or ``each`` read as the setting of that name on an axis that has one
    (groups ``all``, ``major``, ``minor``): read as "pool them", it mixed that setting with the others, and a value that
    differs between them had none."""
    named = {rec.real(a): p for a, p in where.items()}
    return {a: Pick("value", p.kind) if p.kind != "value" and p.kind in rec.axes().get(a, []) else p for a, p in named.items()}


def _settings_run(rec: Records, picks: list[tuple[str, Any]]) -> set[str]:
    """The settings of the study at ``picks``: the values compared inside one setting's runs are that one setting."""
    inside = {*rec.unread, *rec.in_run_axes()}
    return {json.dumps({a: v for a, v in c["cell"].items() if a not in inside}, default=str, sort_keys=True)
            for c in (rec.at_all(picks) if picks else rec.cells)}


def _with_every_axis(rec: Records, key: Key) -> Key:
    """``key`` with the axes it leaves out filled in when one value only can be meant at what the key does name: the quantity
    has the same number in every trial that gave one (a theory's value, computed again with every setting), or it was
    measured at one setting only: the only one of the study at what the key names, or the only one where the quantity has
    a number at all. Every other key stays as it is and :func:`_check_where` refuses it, as it does one with a reducer or a
    comparison: a value of one setting would read as one of them all. A key that also names a value of an axis the quantity
    is not kept for is refused with the whole key that works, so one correction is enough."""
    missing = [a for a in rec.varied() if a not in key.where]
    if not missing or key.reducer or key.op or key.metric not in rec.metrics() or \
            any(a not in rec.axes() or a in rec.unread for a in key.where):
        return key
    once = [a for a in rec.once_per_run(key.metric) if key.where.get(a, Pick("all")).kind == "value"]
    picks = [(a, p.value) for a, p in key.where.items() if p.kind == "value" and a not in once]

    def settings(cells: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """The cells by setting: the copies under an axis nothing reads are one setting (as in _matching)."""
        return {json.dumps({a: v for a, v in c["cell"].items() if a not in rec.unread}, default=str, sort_keys=True): c for c in cells}

    def measured(cells: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return settings([c for c in cells if _tt._values(c["metrics"][key.metric])])
    found = measured(rec.at_all(picks, key.metric))
    numbers = [v for c in found.values() for v in _tt._values(c["metrics"][key.metric])]
    if not numbers:
        return key
    count = key.form in ("n", "count", "failed")  # each setting has its own, whatever its numbers are
    if len(found) == 1 and not once and len(_settings_run(rec, picks)) == 1:
        only = next(iter(found.values()))["cell"]
        filled = {a: Pick("value", only[a]) if a in only else Pick("all") for a in missing}
    elif not count and (len(numbers) == 1 or len(found) > 1 and all(_one_number(numbers[0], v) for v in numbers)
                        or not once and len(measured(rec.carrying(key.metric))) == 1):
        filled = {a: Pick("all") for a in missing}  # the text then says how many of the settings gave a value
    else:
        return key
    whole = replace(key, where={**key.where, **{a: Pick("all") for a in once}, **filled})
    if once:
        fact = f"{key.metric} is one number for each run, not kept for each value of {', '.join(rec.short(a) for a in once)}"
        said = ", ".join(f"{rec.short(a)}={p.kind if p.kind != 'value' else p.value}" for a, p in whole.where.items())
        name = key.metric if key.form == "mean" else ":".join(x for x in (key.metric, key.form, key.form_arg) if x)
        raise _Unfilled(f"{fact}: write it as {placeholder(f'{name} @ {said}')}, and do not say it was found at one of those "
                        "values", fact)
    return whole


def _check_left_out(rec: Records, key: Key) -> None:
    """A key that names a quantity FI left out of the results is not recorded, and says why."""
    named = [key.metric, key.operand_metric] + ([key.form_arg] if key.form in ("corr", "corr_ci") else [])
    for name in named:
        if name and name in rec.left_out:
            note = rec.left_out[name].strip().rstrip(".")
            raise _Unfilled(f"FI left {name} out of the results" + (f": {note}" if note else "")
                            + "; say in the discussion that it was left out, do not report it")


def placeholder(key: str) -> str:
    """The key as the writer types it: ``{{calc:...}}`` for an expression, ``{{trend:...}}`` and ``{{comparison:...}}`` for a
    change along a setting and a result against another, ``{{v:...}}`` for a result."""
    return "{{" + key + "}}" if key.startswith((CALC, TREND, COMPARISON)) else "{{v:" + key + "}}"


def keyed_calcs(markdown: str) -> str:
    """``markdown`` with each ``{{calc:EXPR}}`` (and ``{{trend:...}}``, ``{{comparison:...}}``) the writer typed made the key
    ``{{v:calc:EXPR}}``, so FI fills it as a key."""
    return _CALC_TYPED.sub(lambda m: "{{v:" + m.group(1) + ":" + m.group(2) + "}}", markdown or "")


def _calc_text(x: float) -> str:
    """An expression's value as a method's number is written: four significant figures, no trailing zeros (``1.96``,
    ``0.975``, ``3.182``, ``400``)."""
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    text = sig(x, 4)
    if "e" in text:  # 1.500e-05 reads as 1.5e-05: the zeros of the mantissa say nothing
        mantissa, _e, exponent = text.partition("e")
        return (mantissa.rstrip("0").rstrip(".") if "." in mantissa else mantissa) + "e" + exponent
    return _clean(text.rstrip("0").rstrip(".")) if "." in text else text


#: The confidence level of every interval FI computes itself (the Wilson and t intervals of :func:`_interval`, and
#: :func:`core.trial_table.interval`): the paper's run facts state it, so it is FI's own number and a formula may use it.
INTERVAL_LEVEL = "0.95"


def _fi_own_numbers(rec: Records | None) -> tuple[frozenset[Any], frozenset[Any]]:
    """``(levels, counts)``: the numbers FI itself fixes for its intervals. ``levels`` are the interval level and the two
    quantile levels it gives (``0.975``, ``0.025``); ``counts`` are the numbers of trials each setting of the record ran
    (``n``) and their degrees of freedom (``n - 1``). A formula may use them only as the argument they exist for."""
    from decimal import Decimal

    level = Decimal(INTERVAL_LEVEL)
    tail = (1 - level) / 2
    counts: set[Any] = set()
    if rec is not None:
        ran = rec._derived.get("trials_per_setting")  # worked out once: a record can hold hundreds of thousands of cells
        if ran is None:
            ran = rec._derived["trials_per_setting"] = {
                c["ok"] for c in rec.cells
                if isinstance(c, dict) and isinstance(c.get("ok"), int) and not isinstance(c.get("ok"), bool) and c["ok"] > 0}
        for n in ran:
            counts.update((Decimal(n), Decimal(n - 1)))
    return frozenset({level, 1 - tail, tail}), frozenset(counts)


def _quantile_arguments(tree: ast.AST) -> tuple[set[int], set[int]]:
    """The ids of the constants that stand directly as the probability of ``ndtri``/``t_quantile`` and as the degrees of
    freedom of ``t_quantile``."""
    prob: set[int] = set()
    freedom: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("ndtri", "t_quantile"):
            for i, arg in enumerate(node.args[:2]):
                if isinstance(arg, ast.Constant):
                    if i == 0:
                        prob.add(id(arg))
                    elif node.func.id == "t_quantile":
                        freedom.add(id(arg))
    return prob, freedom


def calc(expression: str, protocol: dict[str, Any] | None, topic: str = "", rec: Records | None = None) -> Value:
    """``{{calc:expression}}`` computed by FI. The plan's numbers in it are written by the name the plan gives them (a key
    under ``protocol.constants`` or ``protocol.thresholds``, :func:`core.typed_numbers.declared_names`), never as digits, so
    a result that happens to equal a plan number is not the plan's. A digit is allowed only as a whole number from 0 to 10, or,
    as a quantile's probability or degrees of freedom, a number FI fixes for its own intervals (:func:`_fi_own_numbers`), so an
    expression can only work out what the plan already fixes (a quantile, a level, a reference value, a count from the grid).
    It may call FI's calculator functions, ``ndtr``/``ndtri`` (the standard normal distribution and its quantile) and
    ``t_quantile(p, df)`` (the Student-t quantile). An expression FI does not compute reads ``not recorded`` with why."""
    from decimal import Decimal

    from . import oracle_forms as _forms
    from . import typed_numbers as _typed

    key = CALC + expression
    try:
        if not isinstance(protocol, dict) or not protocol:
            raise _Unfilled("FI has no plan to compute it from")
        named = _typed.declared_names(protocol)
        levels, counts = _fi_own_numbers(rec)
        # The numbers are read from the parsed expression, not from its text: ``.97``, ``1_234`` or ``0x1F`` is a number of
        # its own however it is spelled.
        try:
            tree = ast.parse(expression, mode="eval")
        except (SyntaxError, ValueError) as e:
            raise _Unfilled(f"FI cannot read it ({e.__class__.__name__})") from None
        own: list[str] = []
        of_the_plan = 0
        prob, freedom = _quantile_arguments(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or isinstance(node.value, bool) \
                    or not isinstance(node.value, (int, float)):
                continue
            try:
                d = Decimal(repr(node.value))
            except ArithmeticError:
                d = None
            # A constant is never negative in the tree (``-0.5`` is a minus before 0.5), so a negative plan number counts.
            small = d is not None and d.is_finite() and d == d.to_integral_value() and 0 <= d <= 10
            if d is not None and d.is_finite() and id(node) in prob and d in levels:
                of_the_plan += 1  # FI's own interval level, as the probability a quantile is asked for
            elif d is not None and d.is_finite() and id(node) in freedom and d in counts:
                pass  # the trials FI ran, as degrees of freedom: a count, never a number the plan fixes
            elif not small:
                # A bare number is never the plan's, even when it equals one: the plan's number is written by the name the
                # plan gives it (a declared constant or threshold), so that FI puts the plan's value in.
                own.append(repr(node.value))
        # A name the plan declares (a constant or a threshold) is the plan's number however small: FI puts its value in.
        called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        used = {n.id: named[n.id] for n in ast.walk(tree)
                if isinstance(n, ast.Name) and id(n) not in called and n.id in named}
        of_the_plan += len(used)
        if own:
            raise _Unfilled(f"it uses {', '.join(dict.fromkeys(own))}, as digits; write the plan's numbers "
                            "by the name the plan gives them, as a constant or a threshold (a two-sided level is 1 - alpha / 2 "
                            "with the plan's alpha), or say the number in words")
        # Whole numbers alone make any number (6 / 7): an expression works out something from at least one of the plan's
        # or the topic's numbers, written by name (a digit equal to a plan number is no longer one).
        if not of_the_plan:
            raise _Unfilled("it uses none of the plan's named constants or thresholds, so it is not a number the plan fixes; type "
                            "a whole number as it is, or say the number in words")
        ev = _forms.evaluate(expression, used, special={"ndtr": _forms._ndtr, "ndtri": _forms._ndtri,
                                                      "t_quantile": _stats.t_quantile})
        if ev.value is None:
            why = (f"it names {', '.join(ev.missing)}, which is no number" if ev.missing
                   else ev.unreadable or ev.problem or "it cannot be computed")
            raise _Unfilled(f"FI cannot compute it ({why})")
        return Value(key, _calc_text(float(ev.value)), numbers=[float(ev.value)], inputs={"expression": expression})
    except _Unfilled as why:
        return Value(key, NOT_RECORDED, Hit(key, str(why)))


def _series_value(shown: str, rec: Records | None, prose: bool = False, typed_stop: bool = False, inside: bool = False) -> Value:
    """A ``trend:`` or ``comparison:`` key (:mod:`core.trend`), filled or ``not recorded`` with the reason. ``prose``: the key
    stands as a sentence of its own in the writer's running text, so it is filled as one sentence (the verb run on, a full stop;
    none added when the writer typed ``typed_stop`` right after the mark). The label is never re-cased. ``inside``: it stands
    within a sentence of the writer's, which a trend then goes on (``from ... to ... (score rises: change ...)``) and which a
    full stop ends when the next sentence begins right after the mark."""
    from . import trend as _trend

    try:
        if rec is None or not rec.cells:
            raise _Unfilled("this study has no per-setting trial record")
        body = shown.partition(":")[2]
        if shown.startswith(TREND):
            text, numbers, inputs = _trend.trend_text(rec, body, prose, inside)
        else:
            text, numbers, inputs = _trend.comparison_text(rec, body, prose)
        tail = _series_design_tail(rec, shown, body)
        if tail:  # which design the rows ran at, before the sentence's own stop
            alone = text
            text = text[:-1] + tail + "." if text.endswith(".") else text + tail
        brief = alone if tail and not _text_tail(tail) else ""
        if prose or inside:
            text, brief = stopped(text, typed_stop), stopped(brief, typed_stop) if brief else ""
        return Value(shown, text, numbers=numbers, inputs=inputs, brief=brief)
    except _Unfilled as why:
        return Value(shown, NOT_RECORDED, Hit(shown, str(why)))
    except Exception as why:  # noqa: BLE001 -- a statistic that cannot be worked out is a value FI does not hold, never a broken write
        return Value(shown, NOT_RECORDED, Hit(shown, f"the series could not be worked out ({type(why).__name__}: {why})"))


def _design_entries(rec: Records, key: Key) -> list[dict[str, Any]]:
    """Which design each row a key reads ran at (``design_from`` of FI's record, :func:`core.optimise_search.design_from`),
    for a key that prints a value of a result the search watches; ``[]`` for any other key (a count, the plan's
    reference, a setting picked by a reducer) or a record without it."""
    if FORM_STATISTIC.get(key.form) in ("count", "reference") or key.reducer in ("argmin", "argmax", "count_where"):
        return []
    if not rec.from_a_search():
        return []
    try:
        cells = _matching(rec, key.where, key.metric)
    except Exception:  # noqa: BLE001 -- a key whose rows cannot be listed says nothing of their design
        return []
    entries = [c.get(_optimise_search.DESIGN_FROM) for c in cells]
    return [e for e in entries if isinstance(e, dict) and key.metric in (e.get("results") or ())]


def _words_end(text: str, tail: str) -> bool:
    """Whether FI's own words end ``text``: the words of the design the rows ran at (``tail``) or a bracket."""
    return bool(tail) or text.endswith(")")


def _design_tail(rec: Records, key: Key, own_design: bool = False) -> str:
    """The words after a value whose rows ran at the starting design (:func:`core.optimise_search.design_tail`). A key
    that compares (``| vs``, ``| ratio``, ``| diff``) reads the rows of its operand too: another quantity at the same
    settings, or the same quantity at other settings. ``own_design``: the value's words already say the design of the
    candidate it comes from (:attr:`Measured.own_design`), so rows at both designs are said of the candidates ("some
    candidates at the starting design"), which never reads as that candidate's design."""
    entries = _design_entries(rec, key)
    if key.operand == "metric" and key.operand_metric:
        entries += _design_entries(rec, replace(key, metric=key.operand_metric, op="", operand=""))
    elif key.operand == "where" and key.operand_where:
        entries += _design_entries(rec, replace(key, where=key.operand_where, op="", operand=""))
    at = {e.get("at") for e in entries if isinstance(e, dict)}
    if own_design and {"start", "best"} <= at:
        return ", some candidates at the starting design"
    return _optimise_search.design_tail(entries)


#: The words of :func:`_design_tail` that say only some of the rows ran at the starting design. The paper counts those
#: settings once and the supplement names them, so its text does not say it again beside each number.
_SOME_AT_START = (", at the starting design at some settings", ", some candidates at the starting design")


def _text_tail(tail: str) -> str:
    """The words of ``tail`` (:func:`_design_tail`) the paper's text keeps beside the number."""
    return "" if tail in _SOME_AT_START else tail


def _series_design_tail(rec: Records, shown: str, body: str) -> str:
    """The words after a ``trend:`` or ``comparison:`` key's sentence: which design the rows of the quantities it reads
    (:func:`metrics_read`) at the settings it names ran at (:func:`core.optimise_search.design_tail`)."""
    where_text = _grammar(body).split("|")[0].partition("@")[2]
    try:
        where = _settings_named(rec, _where(where_text))
    except Exception:  # noqa: BLE001 -- a key FI cannot read names no rows
        return ""
    entries: list[dict[str, Any]] = []
    for metric in sorted(metrics_read(shown)):
        try:
            cells = _matching(rec, where, metric)
        except Exception:  # noqa: BLE001 -- not a quantity of the record, or no rows there
            continue
        entries += [e for e in (c.get(_optimise_search.DESIGN_FROM) for c in cells)
                    if isinstance(e, dict) and metric in (e.get("results") or ())]
    return _optimise_search.design_tail(entries)


def design_label(rec: Records | None, text: str) -> str:
    """The words FI puts after the label of the quantity the key ``text`` fills, saying which design its rows ran at
    (:func:`core.optimise_search.design_says`); ``""`` when they say nothing or the key cannot be read."""
    if rec is None:
        return ""
    try:
        key = _in_axis_names(rec, parse(text[2:-2] if text.startswith("{{") else text))
    except Exception:  # noqa: BLE001 -- a key FI cannot read names no rows
        return ""
    return _optimise_search.design_says(_design_entries(rec, key))


def resolve(text: str, rec: Records | None, prose: bool = False, typed_stop: bool = False, inside: bool = False) -> Value:
    """The key's value rendered, or ``not recorded`` with a :class:`Hit` saying why. Never a guess. The value is printed
    as it is: a quantity whose numbers break a bound the plan only expected (:attr:`Records.bound_breaks`) carries no mark
    in the paper, the quality report and the records say so."""
    return _resolve(text, rec, prose, typed_stop, inside)


def metrics_read(shown: str) -> set[str]:
    """The quantities whose values a key prints a number from, by the key's own grammar: its metric, the metric it is
    compared with or correlated with, and for a ``trend:`` or ``comparison:`` key the names before its ``@``. A key that
    prints a count of trials, the plan's reference or a setting (``n``, ``count``, ``failed``, ``ref``; ``argmin``,
    ``argmax``, ``count_where``) prints no value of the quantity, and a ``calc:`` key reads only the plan's numbers.
    Nothing is read from the paper's words."""
    shown = shown.strip()
    shown = shown[2:] if shown.startswith("v:") else shown
    if shown.startswith(CALC):
        return set()
    if shown.startswith((TREND, COMPARISON)):
        return set(re.findall(r"[A-Za-z_]\w*", shown.partition(":")[2].partition("@")[0]))
    try:
        key = parse(shown)
        if FORM_STATISTIC.get(key.form) in ("count", "reference") or key.reducer in ("argmin", "argmax", "count_where"):
            return set()
        return {n for n in (key.metric, key.operand_metric, key.form_arg) if n}
    except Exception:  # noqa: BLE001 - a key FI cannot read names its first word (a quantity of one value: {{v:<name>}})
        head = re.match(r"\s*([A-Za-z_]\w*)", shown)
        return {head.group(1)} if head else set()


def _resolve(text: str, rec: Records | None, prose: bool = False, typed_stop: bool = False, inside: bool = False) -> Value:
    shown = text.strip()
    if shown.startswith("{{"):
        shown = shown[2:-2] if shown.endswith("}}") else shown[2:]
    shown = shown[2:] if shown.startswith("v:") else shown
    if shown.startswith(CALC):
        return calc(shown[len(CALC):].strip(), rec.protocol if rec else None, rec.topic if rec else "", rec)
    if shown.startswith((TREND, COMPARISON)):
        return _series_value(shown, rec, prose, typed_stop, inside)
    answer = _answer(shown, rec)
    if answer is not None:
        return answer
    try:
        key = parse(shown)
        if rec is None or not rec.cells:
            raise _Unfilled("this study has no per-setting trial record")
        key = _in_axis_names(rec, key)
        _check_left_out(rec, key)
        if key.metric not in rec.metrics():
            raise _Unfilled(f"{key.metric} is not a value the trials recorded (they recorded: {', '.join(rec.metrics())})")
        key = _with_every_axis(rec, key)
        _check_where(rec, key.where)
        if key.percent and key.form in ("n", "count", "failed"):
            raise _Unfilled("% does not apply to a count")
        if not key.reducer and key.op != VS and any(p.kind == "each" for p in key.where.values()):
            raise _Unfilled("=each keeps settings apart for a reducer (min, max, range, ...); this key has none")
        if key.metric in rec.extremes() and (extreme := _extreme_value(rec, key)) is not None:
            percent = key.percent and extreme.kind != "words"
            if key.reducer == "range" and extreme.parts:
                # the ends of a result 0 or 1 in every run as the record holds them ("0 to 1"), any other at 4 figures
                # an end that is an "at least" ("at most") bound is rounded outward, so it never claims more than the bound
                sides = extreme.sides or [""] * len(extreme.parts)
                bare = " to ".join((exact_text(_shift(x, 100.0) if key.percent else x) if extreme.kind == "exact"
                                    else sig(_extremes.outward(x, 4, side, 100.0 if key.percent else 1.0), 4)
                                    if side in ("at_least", "at_most")
                                    else sig(x * (100.0 if key.percent else 1.0), 4)) + ("%" if key.percent else "")
                                   for x, side in zip(extreme.parts, sides))
                out = bare + extreme.note
            else:
                bare = fmt(extreme, key.form, percent, bare=True)
                out = fmt(extreme, key.form, percent) + extreme.note
            numbers = extreme.parts or [extreme.value] + ([extreme.lower, extreme.upper] if extreme.lower is not None else [])
            # inside math the number stands alone and what qualifies it (its interval, "at least", the higher designs
            # found) follows the math: a declared largest never reads as the largest found without its words
            tail = _design_tail(rec, key, extreme.own_design)
            aside = out.startswith(bare) and (extreme.judged or extreme.brief_note is not None)
            if extreme.judged and aside:
                brief = bare + ("" if extreme.own_design else _text_tail(tail))
            elif aside:
                brief = out.removesuffix(extreme.note) + (extreme.brief_note or "") + _text_tail(tail)
            else:
                brief = out if tail and not _text_tail(tail) else ""
            return Value(shown, out + tail, numbers=numbers, bare=bare, words_end=_words_end(out + tail, tail), brief=brief, aside=aside,
                         inputs=_inputs(rec, key) | ({"note": extreme.note.strip()} if extreme.note else {}),
                         after=out[len(bare):] if out.startswith(bare) else extreme.note)
        if key.op == VS:
            words, nums = _versus(rec, key)
            tail = _design_tail(rec, key)
            brief = words if tail and not _text_tail(tail) else ""
            words += tail
            if prose:
                words, brief = (f"{_versus_subject(rec, key)} is {w}" if w else "" for w in (words, brief))
            if prose or inside:
                words, brief = (stopped(w, typed_stop) if w else "" for w in (words, brief))
            return Value(shown, words, numbers=nums, inputs=_inputs(rec, key), brief=brief)
        if key.reducer:
            measured, how = _reduce(rec, key)
            tail = "%" if key.percent else ""
            if how == "range" and measured.parts:
                scale = 100.0 if key.percent else 1.0
                digits = 3 if measured.kind == "ratio" else 4
                # a range with an exact end is written at the places that end needs, both ends alike (41 to 52817)
                exactly = measured.kind == "exact" or (measured.kind == "whole" and any(_rounding_changes(x * scale) for x in measured.parts))
                out = " to ".join((f"{_capped.WORDS[side]} " if side else "") + (
                                      exact_text(_shift(x, scale)) if exactly and (measured.kind == "exact" or float(_shift(x, scale)).is_integer())
                                      else sig(x * scale, digits)) + tail
                                  for x, side in zip(measured.parts, measured.sides or [""] * len(measured.parts)))
            else:
                out = fmt(measured, key.form, key.percent and measured.kind != "words")
            out += measured.note
            # the bare form (inside math) is the number alone: the design words go after it in the text only
            bare = out if how == "range" and measured.parts else fmt(measured, key.form, key.percent and measured.kind != "words", bare=True)
            tail = _design_tail(rec, key)
            brief = out if tail and not _text_tail(tail) else ""
            out += tail
            return Value(shown, out, numbers=measured.parts or [measured.value], inputs=_inputs(rec, key), bare=bare, brief=brief,
                         words_end=_words_end(out, tail),
                         after="" if how == "range" and measured.parts else bound_after(measured))
        measured = _one(rec, key, key.where)
        if key.form == "sd" and not key.op:  # a spread is written with its own interval, as a mean's is
            measured = _measure(rec, key.metric, "sd_ci", key.form_arg, key.where)
        tail = _design_tail(rec, key)
        out = fmt(measured, key.form, key.percent) + measured.note + tail
        brief = out.removesuffix(tail) if tail and not _text_tail(tail) else ""
        return Value(shown, out, brief=brief, words_end=_words_end(out, tail), numbers=[measured.value] + ([measured.lower, measured.upper] if measured.lower is not None else []),
                     inputs=_inputs(rec, key), bare=fmt(measured, key.form, key.percent, bare=True), after=bound_after(measured))
    except _Unfilled as why:
        return Value(shown, NOT_RECORDED, Hit(shown, str(why), why.fact, why.pools))


def _instead(rec: Records, hit: Hit) -> Hit:
    """``hit`` with the keys the writer can put in the place of one that averages over what it must not (:attr:`Hit.pools`),
    each filled by FI first and shown with what it reads: the same key at each value of that setting while they are few, and
    its range over them (with every other setting whose mean is refused kept apart too). One correction is then enough."""
    shown, _, tail = _grammar(hit.key).partition("|")
    head, _, _where_text = shown.partition("@")
    key = _in_axis_names(rec, parse(hit.key))
    if key.where.get(hit.pools, Pick("")).kind != "all":
        return hit  # the other side of a comparison pools it
    offered: list[str] = []

    def offer(where: dict[str, Pick], head: str, tail: str) -> Value:
        at = ", ".join(f"{rec.short(a)}={_text_of(p.value) if p.kind == 'value' else p.kind}" for a, p in where.items())
        got = resolve(f"{head.strip()} @ {at}" + (f" | {tail.strip()}" if tail.strip() else ""), rec)
        if got.filled and placeholder(got.key) not in " ".join(offered):
            offered.append(f"{placeholder(got.key)} (reads: {got.text})")
        return got

    if key.form == "mean_ci":
        offer(key.where, key.metric, tail)  # one value at all of them has no interval over them, and stays without it
    at = rec.at_all([(a, p.value) for a, p in key.where.items() if p.kind == "value"], key.metric)
    values = {json.dumps(c["cell"].get(hit.pools), default=str): c["cell"].get(hit.pools) for c in at}
    if len(values) <= _NAMED_OUTCOMES:
        for v in filter(_addressable, values.values()):
            offer({**key.where, hit.pools: Pick("value", v)}, head, tail)
    where = {**key.where, hit.pools: Pick("each")}
    if not key.reducer and key.op != VS:
        statistic = _TOGETHER[key.form]
        head = head if key.form in _SCALAR else ":".join([key.metric, *([] if statistic == "mean" else filter(None, (statistic, key.form_arg)))])
        tail = " | ".join([*(t.strip() for t in tail.split("|") if t.strip() not in ("", "%")), "range", *(["%"] if key.percent else [])])
    for _ in key.where:
        got = offer(where, head, tail)
        if got.filled or not got.hit or where.get(got.hit.pools, Pick("")).kind != "all":
            break
        where[got.hit.pools] = Pick("each")
    return replace(hit, reason=f"{hit.reason}. Put in its place: " + "; or ".join(offered)) if offered else hit


# --- the paper -----------------------------------------------------------------------------------------------------


#: Where FI keeps every key the last draft used, its value, and the keys it could not fill.
RECORD = Path(".fi") / "paper_values.json"


_BLOCK_LINE = re.compile(r"\s*(?:[-*+]\s|\d+[.)]\s|\||#|>)")


def in_prose(text: str, offset: int) -> bool:
    """Whether the mark at ``offset`` stands in a paragraph of running text, by the structure of its line: not in a list item,
    a table row, a heading or a quotation (the blocks FI builds are lists and tables)."""
    start = text.rfind(chr(10), 0, offset) + 1
    return not _BLOCK_LINE.match(text[start:offset + 1])


def own_sentence(text: str, start: int, end: int) -> tuple[bool, bool]:
    """``(the mark at text[start:end] stands as a sentence of its own, the writer typed a full stop right after it)``. Own
    sentence: what precedes it on its line is empty or ends a sentence ('.', '!', '?'; a colon does not), and what follows is
    the end of the line, the writer's own full stop, or a space and a capital. Anywhere else (``see {{..}}).``, ``: {{..}} as
    stated``) the mark keeps the form it had as a fragment."""
    start_line = text.rfind(chr(10), 0, start) + 1
    before = text[start_line:start].rstrip().rstrip("*").rstrip()
    if before and before[-1] not in ".!?":
        return False, False
    line_end = text.find(chr(10), end)
    after = text[end:len(text) if line_end < 0 else line_end]
    if after[:1] == "." and not after[1:2].isalnum():
        return True, True
    rest = after.lstrip(" 	")
    return (not rest or (after[:1] in " 	" and rest[0].isupper())), False


def stands(text: str, start: int, end: int) -> tuple[bool, bool, bool]:
    """How the mark at ``text[start:end]`` is written (:func:`resolve`): ``(a sentence of its own, the writer typed its full stop,
    inside a sentence of the writer's)``; none of them in a list, a table or a heading. A mark after a colon ("The comparison
    is: {{..}}") begins words of its own, as one that begins a sentence does. A mark that begins a sentence the
    writer's words go on (``{{..}}, as stated``) is worded as a sentence of its own, never "from ... to ...". The second is also
    true when the writer's words go on after the mark, so a stop is added only where the next sentence or line begins at once."""
    if not in_prose(text, start):
        return False, False, False
    own, typed_stop = own_sentence(text, start, end)
    if own:
        return True, typed_stop, False
    after = text[end:].partition(chr(10))[0]
    rest = after.lstrip(" \t")
    goes_on = not (not rest or (after[:1] in " \t" and rest[0].isupper()))
    before = text[text.rfind(chr(10), 0, start) + 1:start].rstrip().rstrip("*").rstrip()
    first = not before or before[-1] in ".!?:"
    return first, goes_on, not first


def closed(text: str, start: int, end: int, value: Value, rec: Records | None = None) -> Value:
    """``value`` (the filling of the mark at ``text[start:end]``) with the full stop of the sentence it ends: FI's own words end
    it (:attr:`Value.words_end`), the mark stands inside the writer's sentence and the next sentence begins right after it,
    with no stop typed (:func:`stands`). A bare number is never closed, and neither is a value a unit follows (a unit the
    plan declares, or one the result's own name ends with, as :func:`_with_unit` reads it), since a unit begins with a
    capital as often as a sentence does."""
    _first, goes_on, inside = stands(text, start, end)
    if not (inside and not goes_on and value.words_end and value.hit is None) or value.text.endswith((".", "!", "?")):
        return value
    unit = _UNIT_AFTER.match(text, end)
    name = re.search(r"\{\{v:\s*(\w+)", text[start:end])
    if unit and ((name and name.group(1).lower().endswith("_" + unit.group(1).lower()))
                 or unit.group(1) in _declared_units(rec.protocol if rec is not None else None)):
        return value
    return replace(value, text=value.text + ".")


def _declared_units(block: Any) -> set[str]:
    """Every word of a unit the plan declares, for a result, a setting or a constant (``"unit"``)."""
    if isinstance(block, dict):
        own = set(re.findall(r"[A-Za-z]+", str(block.get("unit") or ""))) if not isinstance(block.get("unit"), (dict, list)) else set()
        return own.union(*(_declared_units(v) for v in block.values())) if block else own
    return set().union(*(_declared_units(v) for v in block)) if isinstance(block, list) and block else set()


#: A word of up to six letters right after a mark: a unit the writer typed (:func:`_with_unit` moves it beside the number).
_UNIT_AFTER = re.compile(r"[ \u00a0]([A-Za-z]{1,6})(?![\w/^$*-])")


def _said_once(text: str, start: int, value: Value) -> Value:
    """``value`` as it stands after the writer's words at ``text[:start]``: when they end with the very "at least" or "at
    most" FI's own text begins with, FI's is left out, so the paper does not say it twice ("at least at least 67.62"). After a
    colon on its own line a sentence of FI's begins with a small "the"; a paragraph of its own begins with a capital."""
    if value.text.startswith("The ") and text[:start].rstrip(" \t").endswith(":"):
        return replace(value, text="t" + value.text[1:])
    word = re.match(r"at (?:least|most) ", value.text)
    if word and re.search(r"\b" + word.group(0).strip() + r"\s+$", text[:start], re.IGNORECASE):
        return replace(value, text=value.text[word.end():])
    return value


def span_text(math: str, values: list[Value]) -> str:
    """What FI writes for the math span ``math`` whose keys ``values`` fill, in order: the math with each value bare, then
    the words that qualify any of them (:attr:`Value.after`) after the math, never inside it. When the span holds more
    than one value, each one's words follow its own number, so no word reads as another value's or as the whole
    expression's."""
    it = iter(values)
    filled = _PLACEHOLDER.sub(lambda _k: (lambda v: v.bare or v.text)(next(it)), math)
    said = [v for v in values if v.after]
    if len(values) == 1 and said:
        return filled + said[0].after
    return filled + (" (" + "; ".join(v.bare + v.after for v in said) + ")" if said else "")


def fill_values(markdown: str, rec: Records | None, plain: Any = None, span_of: Any = None) -> tuple[str, list[Value]]:
    """``markdown`` with every ``{{v:...}}`` filled and wrapped in its marker, and each key's :class:`Value`. ``plain``:
    a function of a text offset that says the key sits where no reader sees a marker as markup (math, code); its value is
    then written bare. ``span_of``: a function of such an offset that gives the ``(start, end)`` of the math span around
    it (or ``None``): the whole span is then wrapped in :data:`SPAN_OPEN` / :data:`SPAN_CLOSE` with its text as the writer
    wrote it, keys and all, so a later round restores the keys (:func:`to_placeholders`) and the paper still names them."""
    values: list[Value] = []

    def filled(key: str, *place: bool) -> Value:
        value = resolve(key, rec, *place).in_text()
        return replace(value, hit=_instead(rec, value.hit)) if rec is not None and value.hit and value.hit.pools else value

    def bare(m: re.Match[str]) -> str:
        value = filled(m.group(1))
        values.append(value)
        return value.bare or value.text

    def fill_span(math: str) -> str:
        inside = [filled(k.group(1)) for k in _PLACEHOLDER.finditer(math)]
        values.extend(inside)
        return span_text(math, inside)

    # A {{calc:...}} turned into its key keeps the length a caller's ``plain`` offsets were taken at only when none is
    # typed, so the caller makes the keys first (core/paper_facts.py:render); here they are made for any other caller.
    text = keyed_calcs(markdown)
    out: list[str] = []
    pos = 0
    for m in _PLACEHOLDER.finditer(text):
        if m.start() < pos:
            continue  # inside a span already filled
        if plain is not None and plain(m.start()):
            span = span_of(m.start()) if span_of is not None else None
            if span and "-->" not in text[span[0]:span[1]]:
                a, b = span
                out += [text[pos:a], SPAN_OPEN.format(original=text[a:b]), fill_span(text[a:b]), SPAN_CLOSE]
                pos = b
            else:
                out += [text[pos:m.start()], bare(m)]
                pos = m.end()
            continue
        value = closed(text, m.start(), m.end(), _said_once(text, m.start(), filled(m.group(1), *stands(text, m.start(), m.end()))), rec)
        values.append(value)
        # A value put straight after a formula's closing "$" ("$x=${{v:...}}") is set off by a space: "$x=$0.96" is no
        # formula to pandoc, which reads a "$" before a digit as money, and the PDF then prints the dollar signs.
        gap = " " if text[pos:m.start()].endswith("$") and value.text[:1].isdigit() else ""
        out += [text[pos:m.start()], gap, value.marked]
        pos = m.end()
    out.append(text[pos:])
    return "".join(out), values


def stray_keys(markdown: str, hidden: Any = None) -> tuple[str, list[Value]]:
    """``markdown`` (filled by :func:`fill_values`) with every key FI could not read turned into a key that reads "not
    recorded", and its :class:`Value`: it is then sent back, listed and taken out with its sentence like any other key FI
    cannot fill, and never prints as raw text. Its marker holds the key as typed with each brace made a parenthesis (a brace
    would end the marker), so a later round neither reads it as a different key nor fills it with a guess. ``hidden``: a
    function of a text offset that says no reader sees it there (math, code, a comment, FI's own markers); left as it is."""
    values: list[Value] = []

    def one(m: re.Match[str]) -> str:
        if hidden is not None and hidden(m.start()):
            return m.group(0)
        typed = (m.group(1) + m.group(2)[:-2]).translate(str.maketrans("{}", "()")).strip() or "unreadable"
        value = Value(typed, NOT_RECORDED, Hit(typed, "FI cannot read this key: a key is written "
                                                      "{{v:<result> @ <setting>=<value>, ...}} with no brace inside it"))
        values.append(value)
        # a key with no closing braces ends where the text after it begins: the space before that text stays
        return value.marked + ("" if m.group(2) else m.group(1)[len(m.group(1).rstrip()):])

    return _STRAY.sub(one, markdown or ""), values


def fill(markdown: str, rec: Records | None) -> tuple[str, list[Hit]]:
    """``markdown`` with every ``{{v:...}}`` filled and wrapped in its marker, and the keys FI could not fill."""
    text, values = fill_values(markdown, rec)
    return text, [v.hit for v in values if v.hit]


def keys_in(markdown: str) -> list[str]:
    """The keys of a paper, filled or not, in order of first use."""
    markdown = _SPAN.sub(lambda m: m.group(1), markdown or "")
    found = [m.group(1).strip() for m in _MARK.finditer(markdown)]
    found += [m.group(1).strip() for m in _PLACEHOLDER.finditer(keyed_calcs(_MARK.sub("", markdown)))]
    return list(dict.fromkeys(found))


def unfilled_in_span(original: str, shown: str) -> list[str]:
    """The keys of an equation (``fi:v-span``: the math as typed, ``original``, and as printed, ``shown``) that read ``not
    recorded``; the others of the same equation may be filled."""
    keys = [k.strip() for k in _PLACEHOLDER.findall(original)]
    if NOT_RECORDED not in shown or not keys:
        return []
    literal = [re.escape(part) for part in _PLACEHOLDER.split(original)[::2]]  # every second part is a key
    read = re.match("(.+?)".join(literal), shown, re.S)
    return [k for k, v in zip(keys, read.groups()) if v == NOT_RECORDED] if read else keys


def unfilled_in(markdown: str) -> list[str]:
    """The keys of a rendered paper that read ``not recorded``, the ones inside an equation (``fi:v-span``) too."""
    found = [(m.start(), m.group(1).strip()) for m in _MARK.finditer(markdown or "") if m.group(2).strip() == NOT_RECORDED]
    found += [(m.start(), k) for m in _SPAN.finditer(markdown or "") for k in unfilled_in_span(m.group(1), m.group(2))]
    return list(dict.fromkeys(k for _at, k in sorted(found, key=lambda f: f[0])))


def write_record(quest_root: Path | str, values: list[Value]) -> None:
    """Keep every key the paper used: its value, the numbers behind it, what it was computed from, and (for a key FI could
    not fill) why. This is the audit of "where did this number come from", and what the slides and poster can read."""
    path = Path(quest_root) / RECORD
    try:
        if not values:
            path.unlink(missing_ok=True)
            return
        seen: dict[str, Value] = {}
        for v in values:
            seen.setdefault(v.key, v)
        rows = [{"key": v.key, "text": v.text, "numbers": v.numbers, "inputs": v.inputs,
                 **({"not_recorded": v.hit.reason} if v.hit else {})} for v in seen.values()]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"keys": rows, "not_recorded": [r["key"] for r in rows if "not_recorded" in r]},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError):
        pass


def read_record(quest_root: Path | str) -> dict[str, Any]:
    try:
        data = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def unavailable_reasons(quest_root: Path | str) -> dict[str, str]:
    """Why each key of the last draft that FI could not fill was not filled."""
    return {r["key"]: str(r["not_recorded"]) for r in read_record(quest_root).get("keys") or []
            if isinstance(r, dict) and r.get("not_recorded")}


def records_of(quest_root: Path | str, protocol: dict[str, Any] | None) -> Records | None:
    """The quest's records for the keys: its trial record, the frozen plan, and the grid axes the simulation never reads
    (their cells are pooled, as the tables of every setting pool them). ``None`` without a trial record."""
    root = Path(quest_root)
    from . import result_checks as _checks

    rec = load(root, protocol, left_out=_checks.left_out_by_record(root))
    if rec is None or not rec.cells:
        return rec
    # A quantity that breaks a range the plan expected, and one an equation FI could not confirm may reach, carry the same
    # mark beside each of their printed numbers (the paper and QUALITY.md say which of the two it is).
    rec.bound_breaks = bound_break_names(protocol, _checks.marked_quantities(root))
    from . import paper_facts as _facts

    rec.drew = _facts._drew_record(root)
    if rec.drew is None and (_facts._read(root, "code/study.json") or {}).get("entry") == "run_cell":
        rec.drew = False  # FI gave the simulation a setting and no seed (the plan's study without randomness)
    # The plan's quantities no trial returned, which the analysis recorded one value for (never one FI left out); a plan in
    # the contract form names the quantities worked out from the results under ``derived``.
    planned = {str(m["id"]) for key in ("metrics", "derived")
               for m in (protocol.get(key) if isinstance(protocol, dict) else None) or []
               if isinstance(m, dict) and m.get("id")}
    single, by_run = _read_answers(root)
    rec.answers = {k: v for k, v in single.items() if k in planned and k not in rec.metrics() and k not in rec.left_out}
    rec.by_run = {k: v for k, v in by_run.items() if k in planned and k not in rec.metrics() and k not in rec.left_out}
    try:
        from . import grid_keys as _grid_keys

        formula_names: set[str] = set()
        metrics = protocol.get("metrics") if isinstance(protocol, dict) else None
        for m in metrics if isinstance(metrics, list) else []:
            ref = m.get("reference") if isinstance(m, dict) else None
            if isinstance(ref, dict) and ref.get("formula") is not None:
                from . import oracle_forms as _forms

                formula_names.update(_forms.names(str(ref["formula"]), {**_forms.FUNCTIONS, **_forms.SPECIAL_FUNCTIONS}))
        unread, _why = _rbs.unread_axes(protocol, _grid_keys.code_files(root / "code"), formula_names)
        rec.unread = tuple(unread)
    except Exception:  # noqa: BLE001 -- an axis FI cannot tell is unread counts as read: nothing is pooled by guess
        rec.unread = ()
    return rec


def bound_break_names(protocol: dict[str, Any] | None, kept: dict[str, dict[str, Any]]) -> dict[str, str]:
    """``{name: FI's note}`` for each quantity of ``kept`` (core/result_checks.py ``kept_bound_breaks``), under the plan's id
    and under the name of the value its trials return when the plan gives it another (``reference.value``)."""
    out = {q: str((r or {}).get("note") or "") for q, r in kept.items()}
    for m in (protocol.get("metrics") if isinstance(protocol, dict) else None) or []:
        if isinstance(m, dict) and str(m.get("id") or "").strip() in kept:
            out.setdefault(_refs.value_name(m), out[str(m["id"]).strip()])
    return out


#: Where FI keeps what the analysis recorded for the plan's quantities no trial returns.
ANSWERS = Path(".fi") / "analysis_answers.json"


def write_answers(quest_root: Path | str, result_json: Any, protocol: dict[str, Any] | None,
                  runs: list[Any] | None = None, scheduled: int | None = None, ids: list[str] | None = None) -> list[str]:
    """Keep, from each run of the analysis (``runs``: one result per replicate seed, as :class:`core.engine.Engine` publishes
    them; ``result_json`` alone is one run), the number under each name the plan gives a quantity
    (``protocol.metrics[].id``): the exact name and nothing matched by its words, after FI took out the quantities it left
    out. ``scheduled`` is how many runs FI scheduled (a run that failed is not among ``runs`` and counts as missing). An empty
    or missing result leaves the earlier record as it was (a run that failed recorded nothing). ``ids``: the names to keep
    instead of the plan's metrics (the analysis FI writes keeps its own record of the quantities it worked out, the plan's
    ``derived`` among them). Returns the names kept."""
    results = [r for r in (runs if runs and len(runs) > 1 else [result_json]) if isinstance(r, dict) and r]
    if not results:
        return []
    if ids is None:
        ids = list(dict.fromkeys(str(m["id"]) for m in (protocol.get("metrics") if isinstance(protocol, dict) else None) or []
                                 if isinstance(m, dict) and m.get("id")))
    rows = []
    for n, result in enumerate(results):
        values = {i: float(result[i]) for i in ids
                  if isinstance(result.get(i), (int, float)) and not isinstance(result.get(i), bool)
                  and math.isfinite(float(result[i]))}
        rows.append({"run": str(result.get("_seed", n)), "values": values})
    try:
        path = Path(quest_root) / ANSWERS
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"scheduled": max(int(scheduled or 0), len(rows)), "runs": rows}, indent=1) + "\n", encoding="utf-8")
    except OSError:
        return []
    return list(dict.fromkeys(k for row in rows for k in row["values"]))


def _read_answers(quest_root: Path | str) -> tuple[dict[str, float], dict[str, list[tuple[str, float]]]]:
    """``(single, by_run)``: a name every run of the analysis gave the same value for (one run always does), and a name the
    runs gave different values for, or not all gave (a failed run counts as one that did not), with each run's value. The values are compared exactly, not within a tolerance: the conservative reading, so a difference in the last digit is a difference and no value is offered. Nothing is picked among different values."""
    try:
        data = json.loads((Path(quest_root) / ANSWERS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, {}
    if isinstance(data, dict) and "runs" not in data and isinstance(data.get("values"), dict):
        data = {"runs": [{"run": "0", "values": data["values"]}]}  # a record written before runs were kept: one run
    runs = [r for r in (data.get("runs") if isinstance(data, dict) else None) or [] if isinstance(r, dict)]
    scheduled = max(len(runs), int(data.get("scheduled") or 0)) if isinstance(data, dict) and runs else 0
    per_name: dict[str, list[tuple[str, float]]] = {}
    for r in runs:
        for k, v in (r.get("values") if isinstance(r.get("values"), dict) else {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                per_name.setdefault(str(k), []).append((str(r.get("run")), float(v)))
    single: dict[str, float] = {}
    by_run: dict[str, list[tuple[str, float]]] = {}
    for name, found in per_name.items():
        # Every run FI scheduled gave it, and the same number each time (compared exactly: the conservative reading, a
        # difference in the last digit is a difference); a run that failed is missing, and then no value is offered.
        if len(found) == scheduled and len({v for _, v in found}) == 1:
            single[name] = found[0][1]
        else:
            by_run[name] = found
    return single, by_run


def _answer(shown: str, rec: Records | None) -> Value | None:
    """The value of a key that names a quantity the analysis recorded one value for (``{{v:<name>}}``); ``None`` when the
    key names no such quantity, so the settings' keys are read as always."""
    if rec is None or not (rec.answers or rec.by_run):
        return None
    segments = [s.strip() for s in _grammar(shown).split("|")]
    head = segments[0].partition("@")[0]
    metric = head.partition(":")[0].strip()
    if metric in rec.by_run:
        return Value(shown, NOT_RECORDED, Hit(shown, f"the analysis ran once per replicate and gave {metric} different "
                                              f"values ({_by_run_text(rec.by_run[metric])}): FI offers no single value "
                                              "for the study, so say it in words or leave it out"))
    if metric not in rec.answers:
        return None
    value = rec.answers[metric]
    if "@" in segments[0] or ":" in head or any(s != "%" for s in segments[1:]):
        return Value(shown, NOT_RECORDED, Hit(shown, f"{metric} is one value for the whole study, worked out by the analysis "
                                              f"across the settings: write it as {placeholder(metric)} (add | % for a "
                                              "percent), with no settings, form, comparison or reducer"))
    percent = "%" in segments[1:]
    return Value(shown, fmt(Measured(value), "mean", percent), numbers=[value],
                 inputs={"value": metric, "source": "the analysis's recorded result"})


def _by_run_text(found: list[tuple[str, float]]) -> str:
    return "; ".join(f"run {run}: {sig(v, 4)}" for run, v in found)


def _places_value(key_text: str) -> str | None:
    """The quantity a key renders the value of (its mean, with or without an interval, or the lowest, highest or widest of its
    settings), else ``None``: a count, a spread, a reference, a correlation, a comparison or a setting is not the quantity."""
    body = key_text.strip()
    if body.startswith((CALC, TREND, COMPARISON)):
        return None
    segments = [x.strip() for x in _grammar(body).split("|")]
    if "@" not in segments[0]:  # the key of a value the analysis recorded: {{v:<name>}} or {{v:<name> | %}}
        name = segments[0]
        return name if name and ":" not in name and all(x == "%" for x in segments[1:]) else None
    try:
        key = parse(body)
    except _Unfilled:
        return None
    if key.op or FORM_STATISTIC.get(key.form) != "mean" or (key.reducer and key.reducer not in VALUE_REDUCERS):
        return None
    return key.metric


def placed_metrics(markdown: str) -> set[str]:
    """The quantities the paper places with a key FI filled (a rendered key, or a key not yet rendered) that renders the
    quantity's value (:func:`_places_value`, from the form table :data:`FORM_STATISTIC`), by name."""
    unfilled = set(unfilled_in(markdown))
    return {m for k in keys_in(markdown) if k not in unfilled and (m := _places_value(k))}


def to_placeholders(markdown: str) -> str:
    """A filled paper turned back into keys, for the next writer round."""
    return _MARK.sub(lambda m: placeholder(m.group(1)), _SPAN.sub(lambda m: m.group(1), markdown or ""))


#: A filled value and the unit the writer typed right after it.
_MARK_UNIT = re.compile(_MARK.pattern + r"([ \u00a0]([A-Za-z]{1,6})(?![\w/^$*-]))?", re.S)


def _with_unit(m: re.Match[str]) -> str:
    """The value of one marker, the unit after it moved to the number when words in a bracket stand between them ("70 nm (the
    largest of 14)", never "70 (the largest of 14) nm"). Only a word the result's own name ends with (``width_nm``) is taken
    for a unit."""
    text, after = m.group(2), m.group(3) or ""
    name = re.match(r"\s*(\w+)", m.group(1))
    number, bracket, rest = text.partition(" (")
    if after and name and bracket and text.endswith(")") and name.group(1).lower().endswith("_" + m.group(4).lower()):
        return f"{number}{after}{bracket}{rest}"
    return text + after


#: An interval as :func:`fmt` writes it: what it is a mean over, its kind, its two ends, and the trials behind it.
_INTERVAL_WORDS = re.compile(r"\((?P<over>mean over \d+ settings; )?(?P<kind>\d+(?:\.\d+)?% (?:Wilson |chi-square |Fisher )?CI) "
                             r"(?P<ends>[^\s;()]+ to [^\s;()]+)(?P<trials>; [^()]+)?\)")
#: What a writer says of an interval or of a number of runs that is not FI's: what stands after it is said in full again.
_TYPED_INTERVAL = re.compile(r"\bCI\b|\bintervals?\b|\d\s+(?:trials|runs|simulations)\b")
#: A heading, where what was said of an interval is said again, and a mark.
_HEADING_OR_MARK = re.compile(r"^#{1,6} [^\n]*$|" + _MARK.pattern, re.S | re.M)


def intervals_said_once(markdown: str) -> str:
    """A filled paper as it is read: in each section an interval says its kind ("95% Wilson CI") and the trials behind it
    only where they are not those of the interval before it. With both beside every number, up to 70 times in a paper, the
    results could hardly be found. A table row or a caption is read alone and keeps its words. FI's own copy keeps them all."""
    text, last = markdown or "", {"kind": "", "trials": "", "end": 0}

    def one(m: re.Match[str]) -> str:
        if m.group(0).startswith("#"):
            last.update(kind="", trials="")
            return m.group(0)
        line = text[text.rfind("\n", 0, m.start()) + 1:m.start()].lstrip()
        block = text[text.rfind("\n\n", 0, m.start()) + 1:m.start()].lstrip()
        if line.startswith("|") or block.startswith(("![", "**Figure", "**Table", "Figure ", "Table ")):
            return m.group(0)
        if _TYPED_INTERVAL.search(text, last["end"], m.start()):
            last.update(kind="", trials="")  # the writer speaks of another interval, or of other runs, in between
        last["end"] = m.end()
        found = list(_INTERVAL_WORDS.finditer(m.group(2)))
        if len(found) != 1:
            if "%" in m.group(2) and " to " in m.group(2) or NUMERICAL_ERROR in m.group(2):
                last.update(kind="", trials="")  # an interval worded in another way stands between
            return m.group(0)
        said, words = found[0], ""
        if said["kind"] != last["kind"]:
            words = said["kind"] + " "
        trials = said["trials"] or ""
        short = f"({said['over'] or ''}{words}{said['ends']}{trials if trials != last['trials'] else ''})"
        last.update(kind=said["kind"], trials=trials)
        a, b = m.start(2) - m.start(), m.end(2) - m.start()
        return m.group(0)[:a] + m.group(2)[:said.start()] + short + m.group(2)[said.end():] + m.group(0)[b:]

    return _HEADING_OR_MARK.sub(one, text)


def without_marks(markdown: str) -> str:
    """The reader's text: the markers gone, the values kept, a value's unit beside its number (:func:`_with_unit`)."""
    return _MARK_UNIT.sub(_with_unit, _SPAN.sub(lambda m: m.group(2), markdown or ""))


# --- the sheet the writer is shown --------------------------------------------------------------------------------

#: The sheet lists at most this many lines before it falls back to pooled lines and each metric's extremes.
SHEET_MAX_LINES = 150
#: The most lines the fallback lists. Past studies' fallbacks were up to 676 lines and are listed whole; a study with 447
#: quantities over 455,292 records had 44,811 (16 MB) for the writer to read.
SHEET_MAX_SHOWN = 700
SHEET_GRAMMAR = (
    "Any key of this form can be placed, even one whose value is not listed here; FI fills it from its records: "
    "{{v:<value>[:<form>] @ axis=<value>|all, ...}}. Forms: " + ", ".join(FORMS) + ". Ops: " + ", ".join(OPS) + ". Comparison with a reference or theory value, worded by FI: | vs ref  or  | vs <value>" +
    ". Reducers over axes marked =each: " + ", ".join(REDUCERS) + ". Add | % for a percent. Name every axis.")


def _text_of(value: Any) -> str:
    return format(value, ".15g") if isinstance(value, float) else str(value)


def _addressable(value: Any) -> bool:
    return not re.search(r"[,|{}]", str(value)) and str(value).strip() == str(value) and str(value) != ""


def _line_key(metric: str, form: str, where: dict[str, Any], short: dict[str, str] | None = None) -> str:
    short = short or {}
    return "{{v:" + metric + (f":{form}" if form != "mean" else "") + " @ " + ", ".join(
        f"{short.get(a, a)}={_text_of(v) if not isinstance(v, Pick) else v.kind}" for a, v in where.items()) + "}}"


def _sheet_value(rec: Records, metric: str, where: dict[str, Any], sets: frozenset[str] = frozenset(),
                 no_interval: bool = False) -> tuple[str, float | None, str]:
    """The first part of a line of the sheet, the key and its value, and the number it prints first (``None`` when it prints
    none), by which a quantity's lowest and highest lines are ranked (:func:`_sheet_line` gives the whole line). A key that
    does not fill has no line (``""``); the last item is then the setting it must not average over (:attr:`Hit.pools`).
    ``no_interval``: the study holds no interval anywhere (one trial in every setting), so the mean is the key offered; the
    key fills with the note that a pooled mean is over different settings, one run each. A mixed study keeps ``:mean_ci``.
    A result the plan declares largest or smallest is offered with no form: FI's value of it is no mean, and its key prints
    the same text as the ``:mean_ci`` one."""
    short = rec.aliases()
    # a value a setting sets, or one worked out from a setting's runs together, has no interval
    bare = metric in sets or no_interval or metric in rec.extremes() or metric in rec.worked_out()
    key = _line_key(metric, "mean" if bare else "mean_ci", where, short)
    shown = resolve(key, rec)
    if shown.hit:
        return "", None, shown.hit.pools
    first = shown.numbers[0] if shown.numbers and math.isfinite(shown.numbers[0]) else None
    return f"- {key} -> {shown.text}", first, ""


def _sheet_line(rec: Records, metric: str, where: dict[str, Any], first: str, sets: frozenset[str] = frozenset()) -> str:
    """The whole line of the sheet that begins with ``first`` (:func:`_sheet_value`): with the SD and the plan's reference
    at that setting, where there are any. Asked only for a line the sheet shows."""
    if metric in sets:
        return first
    short, parts = rec.aliases(), [first]
    sd = resolve(_line_key(metric, "sd", where, short), rec)
    if sd.filled:
        parts.append(f"sd {_line_key(metric, 'sd', where, short)} -> {sd.text}")
    ref = resolve(_line_key(metric, "ref", where, short), rec)
    if ref.filled:
        parts.append(f"reference {_line_key(metric, 'ref', where, short)} -> {ref.text}")
    return "; ".join(parts)


def _set_by_setting_line(rec: Records, varied: list[str]) -> str:
    varied = [rec.short(a) for a in varied]
    """The sheet's line on the quantities each setting sets (a theory line): no pooled line is offered for them, so this
    says how to compare a measured value with one. ``""`` when the record has none."""
    names = set_by_setting(rec)
    if not names or not varied:
        return ""
    where = ", ".join(f"{a}=each" if i == 0 else f"{a}=<value>|all" for i, a in enumerate(varied))
    return ("Compare with a value each setting sets (" + ", ".join(names) + "): it has no value over several settings, and "
            "a pooled measured value is not comparable to it. Compare setting by setting: "
            "{{v:<measured>:sd @ " + where + " | vs " + names[0] + "}}; FI words the comparison itself (above, below or "
            "consistent with it, at how many settings, and the ratio range), so type no comparison word beside it. "
            "{{... | ratio " + names[0] + " | range}} gives only the range.\n")


class _Part(NamedTuple):
    """One quantity's part of the sheet."""
    settings: int  #: how many lines, one per setting, it has
    full: Callable[[], list[str]]  #: those lines, headed by its name; written out only when the sheet has room for them all
    extremes: list[str]  #: its lowest and highest line, headed
    pooled: list[tuple[str, str]]  #: each pooled line with the axis it is a line of (``""``: pinned to the values compared in a run)


def _metric_lines(rec: Records, metric: str, axes: dict[str, list[Any]], varied: list[str],
                  usable: dict[str, list[Any]], sets: frozenset[str], no_interval: bool = False) -> _Part:
    """One quantity's part of the sheet (:class:`_Part`).
    The lowest and highest lines are those whose printed value is lowest and highest (a tie: the first in record order; a
    line that prints no number never ranks, nor does a declared extreme's value with no interval). For a result the plan declares largest or smallest, the heading says the lines
    are FI's value of it, each one candidate's own value or a bound over several, never a mean: ranked by the trials' mean,
    a setting whose picked candidate sits under its other runs would be shown as the highest."""
    lines: list[tuple[float | None, str, dict[str, Any]]] = []
    seen: set[str] = set()

    def whole(line: tuple[float | None, str, dict[str, Any]]) -> str:
        return _sheet_line(rec, metric, line[2], line[1], sets)

    for c in rec.carrying(metric):
        where = {a: v for a, v in c["cell"].items() if a in axes and a not in rec.unread}
        if not all(_addressable(v) for v in where.values()) or json.dumps(where, default=str) in seen:
            continue
        seen.add(json.dumps(where, default=str))
        got = _sheet_value(rec, metric, where, sets, no_interval)
        if got[0]:
            lines.append((got[1], got[0], where))
    extremes: list[str] = []
    if lines:
        ranked = [line for line in lines if line[0] is not None] or lines[:1]
        entry = rec.extremes().get(metric)
        judged = ranked if entry is None else [line for line in ranked if (extreme_at(rec, metric, line[2]) or {}).get("how") != "no_interval"]
        if entry is None:
            heading = f"{metric}: lowest and highest mean"
        elif judged:
            heading = (f"{metric}: lowest and highest of FI's value of this declared {entry.get('kind') or 'largest'} (each line "
                       "is one candidate's own value or a bound over several candidates, not an average of them"
                       + (f"; {len(ranked) - len(judged)} of the {len(ranked)} settings have a value with no interval and are not ranked"
                          if len(judged) < len(ranked) else "") + ")")
        else:  # no setting's value is known to be the lowest: two lines still show how its keys are written
            heading = (f"{metric}: the first and the last of {len(ranked)} settings, each one candidate's own value with no interval "
                       "(so do not say which setting has the lowest or the highest)")
        ends = ((ranked[0], ranked[-1]) if not judged else (judged[0],) * 2 if len(judged) == 1
                else (min(judged, key=lambda x: x[0]), max(judged, key=lambda x: x[0])))
        extremes = [heading, *(whole(line) for line in ends)]
    pooled: list[tuple[str, str]] = []
    # A pooled line has no value where it would average over the names a study compares or over a setting compared inside
    # each run: it is then a line at each value of that setting. The line of one value of an axis is not split by a setting
    # compared inside each run, which can have hundreds of values, and no line names more than two settings for this: a line for
    # every combination of the names made a long study's list up to ten times as long.
    inside = rec.in_run_axes()

    def add(axis: str, pinned: dict[str, Any]) -> None:
        where = {a: pinned.get(a, Pick("all")) for a in varied}
        first, _number, over = _sheet_value(rec, metric, where, sets, no_interval)
        if first:
            pooled.append((axis, _sheet_line(rec, metric, where, first, sets)))
        elif over in varied and over not in pinned and (not axis if over in inside else len(pinned) < 2 and rec.names_alternatives(over)):
            for v in usable[over]:
                add(axis, {**pinned, over: v})

    for axis in varied:
        for value in usable[axis]:
            add(axis, {axis: value})
    if varied:
        add("", {})
    return _Part(len(lines), lambda: [f"{metric}:"] + [whole(line) for line in lines], extremes, pooled)


def _planned(rec: Records, names: list[str]) -> list[str]:
    """The quantities of the record the plan names (its ``metrics``, by ``id``), in the plan's order."""
    metrics = rec.protocol.get("metrics") if isinstance(rec.protocol, dict) else None
    ids = [str(m.get("id")) for m in metrics if isinstance(m, dict) and m.get("id")] if isinstance(metrics, list) else []
    return [m for m in dict.fromkeys(ids) if m in names]


def _no_key_lines(rec: Records, parts: dict[str, _Part]) -> str:
    """Which quantities of the sheet have no key that fills (:meth:`Records.fillable`), each with why, so the writer builds no
    sentence on one: the list of the study's quantities names it, and "any other key can be placed" offers it. ``""`` when each has one."""
    why: dict[str, list[str]] = {}
    for metric, part in parts.items():
        if part.settings or part.pooled or rec._fills(metric):
            continue
        at = next((c["cell"] for c in rec.carrying(metric)), {})
        where = {a: at.get(a, Pick("all")) for a in rec.axes()}
        hit = resolve(_line_key(metric, "mean", where, rec.aliases()), rec).hit
        why.setdefault(hit.fact_text() if hit else "no key can name its settings", []).append(metric)
    return "".join(f"No value FI can place, at any setting, so write no key and no sentence that needs one: {', '.join(names)} "
                   f"({reason}).\n" for reason, names in why.items())


def _keys(lines: list[str]) -> int:
    return sum(1 for line in lines if line.startswith("- "))


def _answers_block(rec: Records) -> str:
    """The sheet's lines for the quantities the analysis worked out across the settings: one value for the whole study, a key
    with no settings, the plan's label beside it. ``""`` when there are none."""
    if not (rec.answers or rec.by_run):
        return ""
    labels = {str(m["id"]): str(m.get("label") or "") for m in (rec.protocol.get("metrics") if isinstance(rec.protocol, dict) else None) or []
              if isinstance(m, dict) and m.get("id")}
    lines = []
    for name in [m for m in labels if m in rec.answers] + [m for m in rec.answers if m not in labels]:
        shown = resolve(placeholder(name), rec)
        lines.append(f"- {placeholder(name)} -> {shown.text}" + (f"  ({labels[name]})" if labels.get(name) else ""))
    text = ""
    if lines:
        text = ("Worked out by the analysis across the settings (one value for the whole study; its key has no '@' and no "
                "settings):\n" + "\n".join(lines) + "\n")
    if rec.by_run:
        text += ("Worked out once per replicate, with different values, so FI offers no key and no single value for the "
                 "study (do not state one):\n" + "\n".join(
                     f"- {name}: {_by_run_text(found)}" for name, found in rec.by_run.items()) + "\n")
    return text


def sheet(rec: Records | None, max_lines: int = SHEET_MAX_LINES, max_shown: int = SHEET_MAX_SHOWN,
          no_interval: bool | None = None) -> str:
    """The "Results you can place" block: for each value the trials recorded, a line per setting (the key and the value
    as FI will write it, with its SD and the plan's reference where there are any), then the pooled line of each axis.
    A pure function of the records. Over ``max_lines``, only the pooled lines and each value's lowest and highest
    setting are listed, and the grammar line says any key can still be placed. When those are over ``max_shown``, the
    lowest and highest of each quantity come first, the plan's quantities before the others (at most half the lines),
    then pooled lines taken in turn from each of the plan's quantities and axes, then from the others, ``max_shown``
    lines in all."""
    if rec is None or not rec.cells:
        return ("Results you can place: none. This study has no per-setting trial record, so FI cannot fill in "
                "any result number; do not type one.")
    axes = rec.axes()
    varied = rec.varied()
    usable = {a: [v for v in vs if _addressable(v)] for a, vs in axes.items()}
    names = [m for m in rec.metrics()]
    sets = frozenset(m for m in names if _setting_values(rec.carrying(m), m) is not None)
    if no_interval is None:
        no_interval = not _any_interval(rec)  # once per record, not per line
    planned = _planned(rec, names)
    order = planned + [m for m in names if m not in planned]
    parts: dict[str, _Part] = {}

    def part(metric: str) -> _Part:
        if metric not in parts:
            parts[metric] = _metric_lines(rec, metric, axes, varied, usable, sets, no_interval)
        return parts[metric]

    full_n = pooled_n = extremes_n = 0
    capped = False
    for i, metric in enumerate(order):
        settings, _full, ext, pool = part(metric)
        full_n, extremes_n = full_n + settings, extremes_n + _keys(ext)
        pooled_n += _keys(list(dict.fromkeys(line for _, line in pool)))
        # Over both limits, with every planned quantity worked out: the lines of the rest are worked out only
        # while there is room left to show them.
        if full_n + pooled_n > max_lines and pooled_n + extremes_n > max_shown and i + 1 >= len(planned):
            capped = True
            break
    head = ("Results you can place (FI fills each key in from its records; never type a result). "
            "A line shows the key and what it will read as.")
    if capped:
        body = ["Too many settings to list; the lowest and highest line of each quantity (as its heading says; the plan's "
                "first), then pooled lines, as many as fit (any other key can still be placed):"]
        room, ext_room = max_shown, max_shown // 2  # the extremes take at most half: pooled lines are kept too
        for metric in order:
            if min(room, ext_room) < 2:
                break
            ext = part(metric).extremes
            if ext and min(room, ext_room) >= _keys(ext):
                body.extend(ext)
                room, ext_room = room - _keys(ext), ext_room - _keys(ext)
        listed = set(body)
        for group in (planned, [m for m in order if m not in planned]):
            queues = []  # one per quantity and axis, taken in turn
            for metric in group:
                if room <= 0:
                    break
                for axis in dict.fromkeys(a for a, _ in part(metric).pooled):
                    queues.append([ln for a, ln in part(metric).pooled if a == axis])
            while room > 0 and any(queues):
                for q in queues:
                    if q and room > 0:
                        line = q.pop(0)
                        if line not in listed:  # a line pinned to one value can also be the line of its own axis
                            listed.add(line)
                            body.append(line)
                            room -= 1
        return (head + "\n" + "\n".join(body) + "\n" + _answers_block(rec) + _set_by_setting_line(rec, varied)
                + _no_key_lines(rec, parts) + SHEET_GRAMMAR)
    pooled = list(dict.fromkeys(line for m in names for _, line in parts[m].pooled))  # a line pinned to one value can also be the line of that value's own axis
    if full_n + _keys(pooled) > max_lines:
        body = (["Too many settings to list; the pooled lines and each value's extremes:"] + pooled
                + [line for m in names for line in parts[m].extremes])
    else:
        body = ([line for m in names for line in parts[m].full()]
                + ["Pooled (the trials of the other axes together; an sd is not pooled over settings, so a pooled line shows no SD):"]
                + pooled)
    return (head + "\n" + "\n".join(body) + "\n" + _answers_block(rec) + _set_by_setting_line(rec, varied)
            + _no_key_lines(rec, parts) + SHEET_GRAMMAR)


# --- what the prompts say -------------------------------------------------------------------------------------------

WRITER_RULES = """\
RESULT NUMBERS ARE FILLED IN BY FI. YOU DO NOT TYPE THEM.
Every number that is a result of this study (anything the run computed: a mean, an interval, an SD, a bias, a coverage, a
rate, a power, a correlation, a count of outcomes, a difference or ratio of these, the smallest or largest over settings) goes
into the paper as a key in double braces, never as digits. FI replaces each key with the value from its own records when the
paper is saved, so the reader sees the number.
You may type only: a number the plan or the topic states, written exactly as the plan writes it (a setting, a true value, a
nominal level, a constant of the method); the number of a figure, table, section or citation (Figure 2, Section 3, [4]); and a
whole number from 0 to 10 inside a formula. A typed result, or any other typed number, is sent back to you. The confidence
level of FI's own intervals is not typed: write {{interval_level}}% ("a {{interval_level}}% interval") and FI fills the number.
A number the method works out from the plan's numbers (a quantile, a cutoff or bound from a formula of the plan's constants, a
reference value, a count from the grid) is not typed either: write {{calc:EXPR}} and FI computes it, also inside a formula.
Build EXPR from the names of the plan's constants and thresholds (the keys under its constants and thresholds), never from
digits: {{calc:1 - alpha / 2}} for the two-sided level of a plan with an alpha, or, for a bound a / (b * c) - 1 of the plan's
own a, b and c, {{calc:a / (b * c) - 1}}. A digit typed in EXPR is refused even when it equals a number of the plan, except a
whole number from 0 to 10 and the level of FI's own intervals as a quantile's probability. EXPR may use + - * / ** and
parentheses and the functions <CALC_FUNCTIONS>.
How to write a key: {{v:<value> @ <where>}}. The value is a quantity from the list below. <where> names every setting the
study varied, each as name=<value it took> (one setting), name=all (the trials of all its settings together) or name=each (kept
apart, for a smallest, largest or range). Where a setting's values are names (two methods, three mixers) and the value differs
between them, name one of them or take name=each: a mean over them is the result of none of them. Add :<form> after the value
for another form of it (default is the mean). Add | % to write a percent. Examples: {{v:coverage @ noise=0.05, n=all}}, {{v:coverage:mean_ci @ noise=0.05, n=20}},
{{v:bias @ noise=each, n=each | range | %}}.
If FI cannot fill a key (a value the study did not record, a setting it did not run, a varied setting left out), it is sent back
to you. Write the key; FI computes the number, so never work one out yourself from the list.
To say how a measured value compares with a theory or reference value, place {{v:<value>:<form> @ <axis>=each, ... | vs
<theory value>}} (or | vs ref for the plan's reference; with no axis marked =each the key names one setting and the comparison is made there) as the comparison itself: FI writes the words, setting by setting. As a sentence by itself, or after a
colon, it reads "<value> is below <theory value> at all 5 values of sigma (at n = 20; 0.914 to 0.927 times it)."; after your own
"... is" it goes on your sentence, from "below" on. It reads "consistent with" where the value's 95% interval holds it.
Do not type above, below, larger, smaller, exceeds, within or equal for such a comparison; never set one pooled number beside
another. That key is also the only place that says whether an interval holds a reference value, or a difference holds zero: add
no sentence of your own that says so, or that a difference is resolved, barely resolved or not resolved.
The reader does not know how these numbers and words got into the paper: write around a key as if you had typed what it reads
as ("Across population sizes the mean is {{v:...}}"), and never say that FI, a tool or a record worded, filled in, computed or
checked something.
To say how a quantity changes along a setting (it rises, falls, or does not change; which step of a convergence series is
irregular), place {{trend:<value> over <setting> @ <every other setting>=each or =<value>}} as a whole sentence by itself, with
no words of yours in that sentence (FI writes "<value> rises from ... to ..., for ..."); add
| order for the pairwise orders of an error series (| order_size when the setting is a step size). FI words the direction and
size from the 95% interval of the change, or says it has none. To set one quantity against another inside each setting, place
{{comparison:<value> <mean|sd|rms> vs <value> <mean|sd|rms> @ <every setting>=each}} (an SD against the root-mean-square of a
reported error). Do not type rises, falls, flat, unchanged, stays, irregular, coarsest or finest for such a series.
A quantity listed under "Worked out by the analysis across the settings" is placed with its key as listed ({{v:<name>}}, no
settings): it is the study's answer for that quantity, so place it where the paper gives that quantity.
Numbers that are not available: a number that only the analysis script computed, and that no key on this list gives, is not
available. The Analysis block above shows such numbers; do not copy any of them as digits. Use the key for the same quantity
when the list has one, otherwise say it in words or leave it out."""


def calc_functions_said() -> str:
    """The functions an expression of ``{{calc:...}}`` may call (:func:`calc`), in words for the writer: the formula functions
    of :data:`core.oracle_forms.FUNCTIONS` and FI's statistical ones. Said from the calculator's own table, so the writer is
    never told fewer than FI computes."""
    from . import oracle_forms as _forms

    return (", ".join(sorted(_forms.FUNCTIONS)) + ", ndtr(x) (the standard normal distribution function, P(Z <= x)), ndtri(p) "
            "(its inverse, the standard normal quantile) and t_quantile(p, df) (the Student-t quantile)")


WRITER_RULES = WRITER_RULES.replace("<CALC_FUNCTIONS>", calc_functions_said())


def asked_lines(rec: Records | None, asked: list[dict[str, Any]]) -> str:
    """The sheet's lines for the results the topic asks for (``asked``, :func:`core.goal_coverage.asked_answers`), every
    one and never cut by the sheet's line cap: the quantity in the topic's words, its metric, and one key FI has checked
    fills, with what it reads as (for a quantity asked at a setting, the key at that setting: :meth:`Records.filling_key`).
    ``""`` when nothing is asked."""
    if rec is None or not asked:
        return ""
    lines = []
    for a in asked:
        got = rec.filling_key(a["metric"], a.get("at"))
        if got is None:
            continue
        label = f" ({a['label']})" if a.get("label") else ""
        answers = rec.answer_keys(a["metric"], a.get("at"))
        got = answers[0] if answers else got
        apart = "" if answers else (" (it changes with the settings, so it has no one value: "
                                    "place it at each setting the text speaks of)")
        lines.append(f"- {a['name']}: `{a['metric']}`{label}{apart}, e.g. {placeholder(got.key)} -> {got.text}")
    if not lines:
        return ""
    return ("The results the topic asks for (the key shown fills, and any other key of the same quantity can be placed "
            "instead). FI adds a table of these quantities to the results section; the text may refer to it and discuss "
            "the values, and need not repeat each number:\n" + "\n".join(lines) + "\n")


def _once_per_run_lines(rec: Records) -> str:
    """Which quantities are one number for each run although the run compares the values of a setting: a line for each group
    of such settings, with how their key is written. ``""`` when there is none. Said before the sheet, which lists only some
    keys of a study with many settings."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for metric in rec.metrics():
        if rec.carrying(metric):
            groups.setdefault(tuple(rec.short(a) for a in rec.once_per_run(metric)), []).append(metric)
    return "".join(f"One number for each run, not kept for each value of {', '.join(axes)} (in a key of one of these write "
                   f"{', '.join(f'{a}=all' for a in axes)}): {', '.join(names)}.\n" for axes, names in groups.items() if axes)


def writer_block(rec: Records | None, asked: list[dict[str, str]] | None = None) -> str:
    """The write prompt's "Results you can place" part: the rule in plain words, the quantities the trials recorded and the
    settings they vary, the results the topic asks for with a key for each (:func:`asked_lines`), the sheet of keys with
    their values, and the grammar. ``""`` when there is no trial record (the paper then has no result for FI to fill, and
    the rule is not applied: :func:`has_keys`)."""
    if not has_keys(rec):
        return ""
    assert rec is not None
    varied = ", ".join(rec.short(a) for a in rec.varied()) or "none (one setting)"
    named = [f"{m} ({rec.in_sentence(m)})" for m in rec.metrics() if rec.label(m) != m]
    names = "" if len(named) == len(rec.metrics()) else (
        "When FI words a comparison or a trend it names the quantity as the plan does"
        + (f": {', '.join(named)}" if named else "") + ". The plan gives "
        + ("the other quantities" if named else "the quantities") + f" no name a reader knows. In a key with | {VS} such a "
        f"value, or a trend of one, add | {AS} <its name in a few plain words, no number>, for example {{{{v:rate @ load=each | "
        f"{VS} rate_limit | {AS} light-load limit}}}}; FI prints those words for it.\n")
    head = (f"The study's quantities: {', '.join(rec.metrics())}. The settings it varied: {varied}"
            + (f". Settings the simulation never reads, pooled by FI: {', '.join(rec.short(a) for a in rec.unread)}" if rec.unread else "") + ".\n" + names)
    rules = WRITER_RULES
    no_interval = not _any_interval(rec)
    if no_interval:
        # Every setting ran once, so no interval exists: the example and the note name only what FI can fill here.
        rules = rules.replace("{{v:coverage:mean_ci @ noise=0.05, n=20}}", "{{v:coverage @ noise=0.05, n=20}}")
        rules += ("\nThis study has one trial in each setting, so no interval exists: place a mean as {{v:<value> @ <where>}}, "
                  "never with :mean_ci, :ci, :pm, :sd, :sd_ci or :se.\n")
    held = [m for m in rec.metrics() if _capped.limits(rec.protocol, m)]
    if held:
        rules += ("\nThe study's code returns a limit for a value beyond it for " + ", ".join(held) + ": a key that fills as \"at least X\" "
                  "(\"at most X\") is a value held at that limit, so the true value is not X. Write it as a bound, never as a "
                  "measured value, and keep FI's words with the key.\n")
    wanted = asked_lines(rec, asked or [])
    return rules + "\n" + head + "\n" + _once_per_run_lines(rec) + "\n" + (wanted + "\n" if wanted else "") + sheet(rec, no_interval=no_interval)


def _any_interval(rec: Records) -> bool:
    """Whether any setting of the record holds two or more values of a quantity, so an interval or SD can exist."""
    return any(len(_tt._values(m)) > 1 for c in rec.cells for m in c.get("metrics", {}).values())


def has_keys(rec: Records | None) -> bool:
    """Whether this study has trial records FI can fill keys from (else the paper is not held to the rule)."""
    return rec is not None and bool(rec.cells)


# --- the final check of every mark ---------------------------------------------------------------------------------

#: Where FI keeps the marks whose text a later round changed (put back from its record) and the ones it could not check.
MARKS_RECORD = Path(".fi") / "value_marks.json"


@dataclass
class MarkCheck:
    """What :func:`verify_marks` did: ``checked`` marks, ``repaired`` (key, text the paper carried, FI's value) and
    ``unverified`` (key, text, why) that FI could not work out again and so left as they are."""
    text: str
    checked: int = 0
    repaired: list[dict[str, str]] = field(default_factory=list)
    unverified: list[dict[str, str]] = field(default_factory=list)


def verify_marks(markdown: str, rec: Records | None) -> MarkCheck:
    """Every FI value mark of ``markdown`` worked out again from FI's own record and compared with the text inside it. A
    difference (a later round of the writer changed a digit inside the mark) is put right: FI's value goes back, from the
    mark's own key. A key FI cannot work out any more is not trusted either: its text stays, and it is listed as unverified,
    never kept as FI-filled. Spans of math (``fi:v-span``) are checked as a whole, from the keys of the span as typed."""
    out = MarkCheck(markdown or "")
    if not markdown:
        return out

    def fix(m: re.Match[str]) -> str:
        key, shown = m.group(1), m.group(2)
        out.checked += 1
        value = closed(text, m.start(), m.end(), _said_once(text, m.start(), resolve(placeholder(key), rec, *stands(text, m.start(), m.end())).in_text()), rec)
        if value.hit is not None:
            if shown.strip() != NOT_RECORDED:
                out.unverified.append({"key": key, "text": shown, "why": value.hit.reason})
            return m.group(0)
        if value.text == shown:
            return m.group(0)
        out.repaired.append({"key": key, "was": shown, "now": value.text})
        return value.marked

    def fix_span(m: re.Match[str]) -> str:
        original, shown = m.group(1), m.group(2)
        out.checked += 1
        values = [resolve(k.group(0), rec).in_text() for k in _PLACEHOLDER.finditer(keyed_calcs(original))]
        bad = next((v for v in values if v.hit is not None), None)
        if bad is not None:
            if shown != _PLACEHOLDER.sub(lambda k: NOT_RECORDED, original):
                out.unverified.append({"key": original, "text": shown, "why": bad.hit.reason if bad.hit else ""})
            return m.group(0)
        want = span_text(keyed_calcs(original), values)
        if want == shown:
            return m.group(0)
        out.repaired.append({"key": original, "was": shown, "now": want})
        return SPAN_OPEN.format(original=original) + want + SPAN_CLOSE

    text = _SPAN.sub(fix_span, markdown)
    # A span's inside holds no marks (its keys are filled bare), so what is left is the marks outside every span.
    out.text = _MARK.sub(fix, text)
    return out


def keep_marks_record(quest_root: Path | str, check: MarkCheck) -> None:
    """Add what :func:`verify_marks` repaired or could not check to ``.fi/value_marks.json`` (QUALITY.md prints it). A
    repair is kept even when a later check finds the paper clean, since the first one is the one that happened."""
    if not check.repaired and not check.unverified:
        return
    path = Path(quest_root) / MARKS_RECORD
    try:
        data: dict[str, Any] = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if not isinstance(data, dict):
            data = {}
        for name, rows in (("repaired", check.repaired), ("unverified", check.unverified)):
            kept = [r for r in data.get(name) or [] if isinstance(r, dict)]
            kept += [r for r in rows if r not in kept]
            data[name] = kept
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError):
        pass


def read_marks_record(quest_root: Path | str) -> dict[str, Any]:
    try:
        data = json.loads((Path(quest_root) / MARKS_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}
