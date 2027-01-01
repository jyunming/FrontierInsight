"""What each headline number is an estimate of, declared before the run, and the estimator that goes with it.

FI used to guess the statistics from the names in ``RESULT_JSON``: ``<name>_count`` and ``<name>_total`` meant independent
Bernoulli trials, ``<name>_values`` meant independent observations, and every comparison was a Cohen's d over the per-seed
summaries. Those methods need conditions the engine cannot see: whether trials are independent or come in clusters (trials of
one household, steps of one trajectory), whether two settings shared their random numbers and so are paired, whether a value is
a proportion or a mean. A wrong guess gives an interval that looks fine and is too narrow.

The plan's protocol therefore declares ``metrics``. Each is a **MetricSpec**::

    {"id": "overload_probability", "estimand": "P(overload | load, N)", "kind": "proportion",
     "unit": "trajectory", "cluster": null, "paired": false, "family": "load contrasts"}

``id`` is the name the script uses for the number in ``RESULT_JSON``, at any depth. ``estimand`` and ``unit`` are required text:
what the number actually estimates, and what one independent observation is -- a spec that only names an estimator (``kind``)
without saying what it is an estimator *of* is refused, the same as a protocol missing any other thing a gate needs. ``kind`` is
``proportion`` (a probability from trials that succeed or fail) or ``mean``; ``largest`` / ``smallest`` (the extreme of several
candidates, with ``over`` naming what they are and an optional ``select_by``) is FI's own computation over the candidates
(core/extremes.py), never one of the estimators below. ``cluster`` names a list in ``RESULT_JSON`` aligned
with the values that gives each observation's cluster (``true`` means ``<id>_clusters``). ``paired`` says trial *i* of every
setting used the same random numbers, so the settings are compared trial by trial. ``family`` is the set of comparisons a
multiplicity correction covers.

The engine dispatches only to estimators it has, and states which one it used:

============  ==================================  ==============================================================
kind          one setting                         a contrast between two settings
============  ==================================  ==============================================================
proportion    Wilson, pooled counts               two-proportion z test with Newcombe's interval
proportion    cluster bootstrap over clusters     cluster bootstrap of the difference
proportion    (paired)                            paired sign-flip permutation of the per-pair differences
mean          t interval, pooled values           bootstrap interval with a permutation p-value
mean          cluster bootstrap over clusters     cluster bootstrap of the difference
mean          (paired)                            paired sign-flip permutation of the per-pair differences
============  ==================================  ==============================================================

A paired design over clusters is not supported and is reported as such; so is any design whose data the script did not give (a
cluster design without ``<id>_clusters``). The p-values of each ``family`` are adjusted together (Holm). A metric that has
counts or values in ``RESULT_JSON`` and no spec keeps the old guess and is listed as ``undeclared``: the evidence level does not
call the statistics adequate while there is one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import frame_table as _table
from . import stats as _stats

KINDS = ("proportion", "mean")
#: A result that is the largest or the smallest of several candidates (designs, runs, or the values of a setting): a kind
#: of its own, so a plan never has to write it as a mean of each run's largest. Kept apart from ``KINDS``, which every
#: estimator here reads as "a mean or a proportion over every run"; FI computes the extreme itself (core/extremes.py).
EXTREME_KINDS = ("largest", "smallest")
# Plain words for "one measured number per run": the estimator is the mean over runs, so these read as `mean`.
KIND_ALIASES = {"value": "mean", "measure": "mean", "measurement": "mean", "number": "mean", "scalar": "mean",
                "average": "mean", "continuous": "mean", "numeric": "mean", "deterministic": "mean", "computed": "mean",
                "max": "largest", "maximum": "largest", "min": "smallest", "minimum": "smallest"}
DEFAULT_FAMILY = "all"


def normalize(metrics: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Check the shape of a protocol's ``metrics``: ``(clean list, None)`` or ``(None, why)``. Strict, because what is checked
    decides which estimator runs."""
    if isinstance(metrics, dict):
        metrics = [metrics]
    if not isinstance(metrics, list):
        return None, "`protocol.metrics` must be a list of metric specs (each with an `id` and a `kind`)"
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(metrics, start=1):
        if not isinstance(item, dict) or not str(item.get("id") or "").strip():
            return None, f"`protocol.metrics` entry {index} has no `id` (the name the script uses for the number in RESULT_JSON)"
        ident = str(item["id"]).strip()
        if ident in seen:
            return None, f"`protocol.metrics` names `{ident}` twice"
        seen.add(ident)
        kind = str(item.get("kind") or "").strip().lower()
        kind = KIND_ALIASES.get(kind, kind)
        if kind not in KINDS + EXTREME_KINDS:
            return None, (f"`protocol.metrics` entry `{ident}`: `kind` must be `proportion` (a share of runs that succeed), "
                          f"`mean` (a number measured once per run and averaged over runs; `value` is accepted for it), "
                          f"or `largest` / `smallest` (the largest or smallest of several candidates, with `over`)")
        over, select_by, why = _extreme_parts(ident, kind, item)
        if why:
            return None, why
        # `estimand` and `unit` are what make a spec say what the number actually is (a probability of what,
        # over what population) rather than just which estimator function to call -- required, the same as
        # every other gate here (a config missing what protocol_check/oracle_check need is refused, not
        # silently guessed at).
        for key in ("estimand", "unit"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                what = "what this number estimates" if key == "estimand" else "what one independent observation is"
                return None, f"`protocol.metrics` entry `{ident}` needs `{key}` (text saying {what})"
        if item.get("family") is not None and not isinstance(item["family"], str):
            return None, f"`protocol.metrics` entry `{ident}`: `family` must be text"
        cluster = item.get("cluster")
        if cluster is not None and not isinstance(cluster, (bool, str)):
            return None, f"`protocol.metrics` entry `{ident}`: `cluster` must be true, false, or the name of the list that holds each observation's cluster"
        exact = item.get("exact")
        if exact is not None and not isinstance(exact, bool):
            return None, (f"`protocol.metrics` entry `{ident}`: `exact` must be true (a number with no error at all: a "
                          "count, a share of counts or a value computed exactly; for a largest or smallest, every candidate "
                          "such a value) or false (a measurement)")
        paired = item.get("paired")
        if paired is not None and not isinstance(paired, bool):
            return None, f"`protocol.metrics` entry `{ident}`: `paired` must be true or false"
        # The value the number should take at each setting, as a formula FI computes itself (core/reference_values.py).
        # Its shape here; what it computes, with the grid and the checks in reach, in core/plan.py.
        if item.get("reference") is not None:
            from . import reference_values

            shape = reference_values.shape_problem(item["reference"])
            if shape:
                return None, f"`protocol.metrics` entry `{ident}`: its `reference` {shape}"
        # No `given` (left out, null or empty) is a mean over every trial. A live plan wrote `"given": null` on every
        # metric, the key survived into the spec, and every entry then read as declaring a subset: the list was dropped.
        given = item.get("given")
        if isinstance(given, str):
            given = given.strip() or None
        if given is not None and not isinstance(given, str):
            return None, f"`protocol.metrics` entry `{ident}`: `given` must be the id of a proportion metric"
        entry = {k: v for k, v in item.items() if k not in ("given", "over", "select_by")} | {"id": ident, "kind": kind}
        if given is not None:
            entry["given"] = given
        if over:
            entry["over"] = over
        if select_by:
            entry["select_by"] = select_by
        if item.get("known_value") is not None:
            known, why = _known_value(ident, item["known_value"])
            if known is None:
                return None, why
            entry["known_value"] = known
        if item.get("undefined_when") is not None:
            when = item["undefined_when"]
            if not isinstance(when, dict) or not when or not all(isinstance(k, str) and k for k in when):
                return None, (f"`protocol.metrics` entry `{ident}`: `undefined_when` must map a grid parameter to the "
                              "value (or the list of values) where this number has no value, for example "
                              "{\"effect_size\": 0}")
            entry["undefined_when"] = {k: (list(v) if isinstance(v, (list, tuple)) else [v]) for k, v in when.items()}
        out.append(entry)
    # A mean over a subset of the trials names the proportion whose successes are that subset (see ``given_counts``).
    kinds = {m["id"]: m["kind"] for m in out}
    for m in out:
        if "given" not in m:
            continue
        if m["kind"] != "mean":
            return None, f"`protocol.metrics` entry `{m['id']}`: only a `mean` can be `given` a subset of the trials"
        if kinds.get(m["given"]) != "proportion":
            return None, (
                f"`protocol.metrics` entry `{m['id']}`: `given` must name a declared `proportion` metric, "
                f"not `{m['given']}`"
            )
    return out, None


def subset_means(protocol: dict[str, Any] | None) -> dict[str, str]:
    """``{mean: proportion}``: each mean the plan says has no value in a run the proportion does not count (``undefined_when``
    naming a proportion, as :mod:`core.plan` writes a mean over some of the runs beside ``in_each_run``)."""
    specs = declared(protocol)
    shares = {m["id"] for m in specs if m.get("kind") == "proportion"}
    return {m["id"]: name for m in specs for name, values in (m.get("undefined_when") or {}).items()
            if name in shares and 0 in values}


def only_counted(values: dict, subset: dict) -> dict:
    """What one run returned, with no number (NaN) for a mean of ``subset`` (:func:`subset_means`) where the run's own
    proportion is 0, for the run or for the one value compared inside it. Also in ``code/run.py``: standard library only."""
    out = dict(values)
    for mean, share in subset.items():
        got, counted = values.get(mean), values.get(share)
        if isinstance(got, dict):
            out[mean] = {k: float("nan") if (counted.get(k) if isinstance(counted, dict) else counted) == 0 else x
                         for k, x in got.items()}
        elif got is not None and counted == 0:
            out[mean] = float("nan")
    return out


def _extreme_parts(ident: str, kind: str, item: dict[str, Any]) -> tuple[list[str], str | None, str | None]:
    """``(over, select_by, None)`` or ``([], None, why)``: what a ``largest`` / ``smallest`` metric is taken over (a list
    of names: ``run``, ``design`` or a setting; one name is a list of one), and the result the run returns for the value
    the candidate was picked on, when that is a separate sample. A null or empty ``over`` / ``select_by`` is left out (the
    plan template shows both on every metric). Which names resolve is not checked here: the grid is not in reach."""
    where = f"`protocol.metrics` entry `{ident}`: "
    over = item.get("over")
    if isinstance(over, str):
        over = [over]
    if over is None or over == []:
        over = []
    elif not isinstance(over, list) or not all(isinstance(x, str) and x.strip() for x in over):
        return [], None, where + ("`over` must be a list of names: `run`, `design`, or the name of a setting of the "
                                  "protocol, for what the candidates are")
    over = list(dict.fromkeys(x.strip() for x in over))
    select_by = item.get("select_by")
    if isinstance(select_by, str):
        select_by = select_by.strip() or None
    if select_by is not None and (not isinstance(select_by, str) or select_by == ident):
        return [], None, where + ("`select_by` must be the name the run returns for the value the candidate was picked "
                                  "on, a different number from the one reported")
    if kind in EXTREME_KINDS and not over:
        return [], None, where + (f"a `{kind}` needs `over`: what it is the {kind} of, as a list of `run` (the runs of "
                                  "one setting), `design` (the designs a run or a search tries) and settings of the "
                                  "protocol")
    if kind not in EXTREME_KINDS and (over or select_by):
        return [], None, where + ("`over` and `select_by` belong to only a `largest` or `smallest`; a `mean` or a "
                                  "`proportion` leaves them out")
    return over, select_by, None


#: What the plan is told about a result that is the largest or the smallest of several candidates (spliced into the plan
#: request by the engine, after :data:`PLAN_RULE`). A plan could declare only `proportion` or `mean`, and a review step
#: rewrote "the largest found" as the mean over runs of each run's largest: a different number.
EXTREME_RULE = (
    "A result that is the largest or the smallest of several candidates (the best design a search found, the worst "
    "case over the runs, the highest value over a set of methods) has `kind` `largest` or `smallest`, never a `mean`: "
    "the mean over runs of each run's largest is a different number. Such a metric also says in `over` what the "
    "candidates are: `run` (the runs of one setting), `design` (the designs a run or a search tries) and/or the name of "
    "a setting of the protocol; each setting it does not name gets its own value. A number each run, sweep or setting "
    "gives by itself is not one, whatever words define it: the smallest value of a swept setting at which something "
    "holds (a threshold, a starting or an end point) and a count of the different states found are each measured "
    "again by every repeat, so their `kind` is `mean`. When the study picks the candidate "
    "on one sample and measures it again on a separate one, `select_by` names the result the run returns for the value "
    "it was picked on; leave `select_by` out when the pick and the reported value come from the same data."
)


#: The parts of a metric's ``known_value``: what FI needs to measure the reported uncertainty against the truth itself.
KNOWN_VALUE_HELP = (
    "`known_value` holds `true_value` (a number, or the name of a threshold, of a constant or of a grid parameter that holds it, on the "
    "estimate's own scale), `estimate` (the name run_trial returns for the estimate), `standard_error` (the name it returns "
    "for its standard error) and/or `interval` ([the name of the lower end, the name of the upper end]), and `level` (the "
    "interval's level, for example 0.95), and, when the interval is the estimate plus and minus one multiple of its "
    "standard error in every setting, `degrees_of_freedom` (the whole number of the t distribution whose quantile is the "
    "multiple, or \"normal\" for the normal quantile; when the study compares values of a factor that give the interval "
    "different multiples, give it per value, {<factor>: {<value>: <whole number or \"normal\">}}; leave it out when the "
    "multiple changes between settings in any other way), and `scale` (\"log\" only when the interval is symmetric on the log "
    "scale of the estimate, the interval of ln(estimate) with the standard error of the estimate itself; leave it out otherwise), and "
    "`holds_when` (only when the true value holds in some settings and not in others: {<grid parameter>: [<the values where it "
    "holds>]})")


#: What the plan is told about declaring a known true value (spliced into the plan request by the engine, after the
#: paragraph that describes the fields). Real plans left the field out, so the calibration and quantile checks never ran:
#: the ask is therefore one per metric, with the reason each part is there.
PLAN_RULE = (
    "Go through EVERY metric in `metrics` and ask of each one: does the simulation know its true value because it "
    "builds it in (a parameter the data are generated with and then recovered, a rate or probability the simulation "
    "sets)? If so it gets a `known_value`, not only the headline metric; a metric without one is never checked against "
    "the truth, and the paper has to say so. For an estimate that comes with an uncertainty, name both the standard "
    "error and the interval's two ends, so that FI can count how often the interval covers the truth. When the "
    "interval is the estimate plus and minus one multiplier times the standard error with the same multiplier in every "
    "setting, ALWAYS give `degrees_of_freedom`: it is the multiplier you chose for the design, so choose it from the "
    "error model and write it down (\"normal\" when the standard error rests on a known variance or on a large "
    "sample; the whole number n-1, or whatever the estimator has, when the variance is estimated from n observations). "
    "When the study compares values of a factor (a grid parameter, or a method compared in each run) that give the "
    "interval different multipliers, give `degrees_of_freedom` per value instead, {<factor>: {<value>: <whole number "
    "or \"normal\">}}, one entry for every value. "
    "FI recovers the multiplier the code used from the trials' own intervals and sends the code back when it differs "
    "from yours; a plan that leaves `degrees_of_freedom` out gets no such check. When the interval is symmetric on the log "
    "scale of the estimate (exp(ln(estimate) -/+ multiplier x s), with the standard error of the estimate itself reported), "
    "give `scale`: \"log\"; FI does not guess the scale from the values. FI judges EVERY setting against the true value, so ask "
    "where it holds: an estimate that has it only once a threshold is passed, only in one regime, or only for one of the "
    "compared kinds gives a right number elsewhere that is not this one. Then name the settings where it holds in `holds_when`, "
    "{<grid parameter>: [<values>]}. `true_value` is always a number the "
    "study itself fixes (a constant, a threshold, a grid parameter, or a formula of them). Never put there a value you "
    "worked out for a quantity that comes out of the simulation (a rate you derived, a limit you recalled): that is a "
    "derivation, it belongs in `oracles` with a `derivation:` reference, and FI reports it as unverified without "
    "gating the run on it."
)


def _known_value(ident: str, raw: Any) -> tuple[dict[str, Any] | None, str]:
    """A metric's declared known value, checked for its shape: ``(clean mapping, "")`` or ``(None, why)``. Which names
    resolve (a threshold, a grid parameter) is the protocol's to say (:func:`known_value_problems`)."""
    where = f"`protocol.metrics` entry `{ident}`: "
    if not isinstance(raw, dict):
        return None, where + KNOWN_VALUE_HELP
    out: dict[str, Any] = {}
    truth = raw.get("true_value")
    if isinstance(truth, bool) or not (isinstance(truth, (int, float)) and math.isfinite(truth)
                                       or isinstance(truth, str) and truth.strip()):
        return None, where + "`known_value.true_value` is missing; " + KNOWN_VALUE_HELP
    out["true_value"] = truth.strip() if isinstance(truth, str) else float(truth)
    est = raw.get("estimate")
    if not isinstance(est, str) or not est.strip():
        return None, where + "`known_value.estimate` is missing; " + KNOWN_VALUE_HELP
    out["estimate"] = est.strip()
    for key in ("standard_error", "variance"):
        if raw.get(key) is not None:
            if not isinstance(raw[key], str) or not raw[key].strip():
                return None, where + f"`known_value.{key}` must be the name run_trial returns for it"
            out[key] = raw[key].strip()
    if raw.get("interval") is not None:
        ends = raw["interval"]
        if not (isinstance(ends, (list, tuple)) and len(ends) == 2 and all(isinstance(e, str) and e.strip() for e in ends)):
            return None, where + "`known_value.interval` must be [the name of the lower end, the name of the upper end]"
        out["interval"] = [ends[0].strip(), ends[1].strip()]
    if not any(k in out for k in ("standard_error", "variance", "interval")):
        return None, where + "`known_value` needs `standard_error` or `interval`; " + KNOWN_VALUE_HELP
    level = raw.get("level")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.5 < float(level) < 1.0:
        return None, where + "`known_value.level` must be the interval's level, a number between 0.5 and 1 (for example 0.95)"
    out["level"] = float(level)
    if raw.get("degrees_of_freedom") is not None:
        df = raw["degrees_of_freedom"]
        if isinstance(df, dict):  # one multiplier per value of a factor the study compares
            table, why = _df_by_value(df)
            if table is None:
                return None, where + why
            df = table
        elif not _is_df(df):
            return None, (where + "`known_value.degrees_of_freedom` must be a whole number from 1 (the t distribution the "
                          "interval's multiple comes from) or \"normal\"; when the study compares several values of a factor "
                          "that change the multiple, give it per value: {<factor>: {<value>: <whole number or \"normal\">}}")
        if "standard_error" not in out or "interval" not in out:
            return None, (where + "`known_value.degrees_of_freedom` says the interval is the estimate plus and minus a "
                          "multiple of the standard error, so it needs both `standard_error` and `interval`")
        out["degrees_of_freedom"] = df
    if raw.get("scale") is not None:
        if raw["scale"] not in ("own", "log"):
            return None, (where + "`known_value.scale` is \"log\" when the interval is symmetric on the log scale of the "
                          "estimate (the interval of ln(estimate), with the standard error of the estimate itself), or \"own\"; "
                          "leave it out for the estimate plus and minus a multiple of its standard error")
        if "standard_error" not in out or "interval" not in out:
            return None, where + "`known_value.scale` describes the interval, so it needs both `standard_error` and `interval`"
        out["scale"] = raw["scale"]
    if raw.get("holds_when") not in (None, {}):
        when = raw["holds_when"]
        if not isinstance(when, dict) or not all(isinstance(k, str) and k and v not in (None, [], ()) for k, v in when.items()):
            return None, (where + "`known_value.holds_when` must map a grid parameter to the values where the true value holds, for "
                          "example {\"load\": [2, 4]}; leave it out when it holds in every setting")
        out["holds_when"] = {k: (list(v) if isinstance(v, (list, tuple)) else [v]) for k, v in when.items()}
    return out, ""


def _is_df(df: Any) -> bool:
    return df == "normal" or isinstance(df, int) and not isinstance(df, bool) and df >= 1


def _df_by_value(raw: dict[Any, Any]) -> tuple[dict[str, dict[str, Any]] | None, str]:
    """``{factor: {value: degrees of freedom}}`` of a ``degrees_of_freedom`` given per value of one factor the study compares
    (values are keyed as text, as a record's setting values are matched), or ``(None, why)``."""
    if len(raw) != 1:
        return None, "`known_value.degrees_of_freedom` per value names exactly one factor: {<factor>: {<value>: <df>}}"
    (axis, vals), = raw.items()
    if not isinstance(axis, str) or not axis.strip() or not isinstance(vals, dict) or not vals:
        return None, "`known_value.degrees_of_freedom` per value is {<factor>: {<value>: <whole number or \"normal\">}}"
    bad = [str(v) for v, d in vals.items() if not _is_df(d)]
    if bad:
        return None, ("`known_value.degrees_of_freedom` of " + ", ".join(f"`{b}`" for b in bad[:3])
                      + " must be a whole number from 1 or \"normal\"")
    return {axis.strip(): {str(v): d for v, d in vals.items()}}, ""


def fixed_numbers(protocol: dict[str, Any] | None, thresholds: dict[str, Any] | None = None) -> dict[str, float]:
    """The numbers the plan fixes by name: its ``constants`` and its ``thresholds`` (``thresholds``: the ones the run
    recorded, which win over the plan's). A name whose value is not a number is left out."""
    protocol = protocol if isinstance(protocol, dict) else {}
    out: dict[str, float] = {}
    for part in (protocol.get("constants"), protocol.get("thresholds"), thresholds):
        for name, value in (part.items() if isinstance(part, dict) else ()):
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                out[str(name)] = float(value)
    return out


def fixed_value(truth: Any, fixed: dict[str, float]) -> float | None:
    """A declared true value as a number from the plan's own fixed numbers: the number itself, the name of one of them,
    or a formula of them that FI computes (``log(k_ref) + Ea / (R * T_ref)``); ``None`` when it is none of these."""
    if isinstance(truth, (int, float)) and not isinstance(truth, bool):
        return float(truth) if math.isfinite(truth) else None
    if not isinstance(truth, str):
        return None
    if truth in fixed:
        return fixed[truth]
    from . import oracle_forms

    if oracle_forms.is_name(truth):
        return None
    return oracle_forms.evaluate(truth, fixed).value


def shared_uncertainty_names(protocol: dict[str, Any] | None) -> dict[str, list[str]]:
    """The names the protocol's ``known_value`` declarations give to the standard error, variance or interval ends of more
    than one estimate: name -> those estimates, in the declared order. run_trial returns one value under a name, so it
    belongs to at most one of them, and the plan does not say which: FI judges none of them against it."""
    items = protocol.get("metrics") if isinstance(protocol, dict) else None
    # Read from the entries as written, not only from a list that passes as a whole: a draft (or a contract built from it)
    # whose other entries are still incomplete reads the same names.
    specs = [{"known_value": {k: (v.strip() if isinstance(v, str) else [e.strip() for e in v if isinstance(e, str)]
                                  if isinstance(v, (list, tuple)) else v) for k, v in m["known_value"].items()}}
             for m in (items if isinstance(items, list) else []) if isinstance(m, dict) and isinstance(m.get("known_value"), dict)]
    return _shared_in(specs)


def _shared_in(specs: list[dict[str, Any]]) -> dict[str, list[str]]:
    users: dict[str, list[str]] = {}
    for spec in specs:
        kv = spec.get("known_value") or {}
        est = kv.get("estimate")
        if not est:
            continue
        for name in [kv.get("standard_error"), kv.get("variance"), *(kv.get("interval") or [])]:
            if name and est not in users.setdefault(name, []):
                users[name].append(est)
    return {name: ests for name, ests in users.items() if len(ests) > 1}


def without_shared(kv: dict[str, Any], shared: dict[str, list[str]]) -> dict[str, Any]:
    """``kv`` (a metric's ``known_value``) with the standard error, variance or interval that names one of ``shared``
    taken out (:func:`shared_uncertainty_names`): what is left is the estimate's own, for a check that pairs an
    estimate with its uncertainty. The names the code is asked to return stay as the plan declares them. The interval's multiplier
    (``degrees_of_freedom``, ``scale``) describes the standard error and the interval together, so it goes with either."""
    if not shared or not isinstance(kv, dict):
        return kv
    def named(v: Any) -> bool:
        return isinstance(v, str) and v.strip() in shared

    out = {k: v for k, v in kv.items() if not (k in ("standard_error", "variance") and named(v)
                                               or k == "interval" and isinstance(v, (list, tuple)) and any(map(named, v)))}
    if len(out) != len(kv) and not (out.get("standard_error") and out.get("interval")):
        out = {k: v for k, v in out.items() if k not in ("degrees_of_freedom", "scale")}
    return out


def known_value_problems(protocol: dict[str, Any] | None) -> list[str]:
    """A declared true value that is neither a number, nor a threshold, a constant or a grid parameter of the protocol, nor
    a formula of the numbers it fixes, and a standard error or interval named for more than one estimate
    (:func:`shared_uncertainty_names`), one sentence each."""
    if not isinstance(protocol, dict):
        return []
    out = [f"The metrics give the same name `{name}` to the uncertainty of " + ", ".join(f"`{e}`" for e in ests)
           + "; run_trial returns one value under a name, so FI cannot tell whose it is and checks none of them against "
             "it. Give each estimate its own name for its standard error (and for its interval's ends), and return each."
           for name, ests in shared_uncertainty_names(protocol).items()]
    fixed = fixed_numbers(protocol)
    axes = {str(k) for part in ("grid", "in_each_run") if isinstance(protocol.get(part), dict) for k in protocol[part]}
    for spec in declared(protocol):
        df = (spec.get("known_value") or {}).get("degrees_of_freedom")
        if isinstance(df, dict):
            (axis, table), = df.items()
            part = next((protocol[k] for k in ("grid", "in_each_run")
                         if isinstance(protocol.get(k), dict) and axis in protocol[k]), None)
            if part is None:
                out.append(f"The metric `{spec['id']}` gives its interval's `degrees_of_freedom` per value of `{axis}`, which "
                           "is neither a grid parameter nor a value compared in each run of the protocol; name one that is.")
            else:
                listed = {str(v) for v in part[axis]} if isinstance(part[axis], (list, tuple)) else set()
                gone = [v for v in table if listed and v not in listed]
                unnamed = [v for v in sorted(listed) if v not in table]
                if unnamed:
                    out.append(f"The metric `{spec['id']}` gives `degrees_of_freedom` per value of `{axis}` but not for "
                               + ", ".join(f"`{u}`" for u in unnamed[:3])
                               + f", which {'is' if len(unnamed) == 1 else 'are'} among its values in the protocol; give one "
                                 "for every value.")
                if gone:
                    out.append(f"The metric `{spec['id']}` gives `degrees_of_freedom` for " + ", ".join(f"`{g}`" for g in gone[:3])
                               + f", which {'is' if len(gone) == 1 else 'are'} not among the values of `{axis}` in the protocol.")
        for axis, values in ((spec.get("known_value") or {}).get("holds_when") or {}).items():
            listed = next((protocol[k][axis] for k in ("grid", "in_each_run")
                           if isinstance(protocol.get(k), dict) and axis in protocol[k]), None)
            if listed is None:
                out.append(f"The metric `{spec['id']}` says its true value holds at values of `{axis}` (`holds_when`), which is neither "
                           "a grid parameter nor a value compared in each run of the protocol; name one that is.")
            elif isinstance(listed, (list, tuple)) and (gone := [v for v in (values if isinstance(values, (list, tuple)) else [values]) if not _table.holds({axis: listed}, {axis: v})]):
                out.append(f"The metric `{spec['id']}` says its true value holds at " + ", ".join(f"`{axis}={g}`" for g in gone[:3])
                           + f", which {'is' if len(gone) == 1 else 'are'} not among the values of `{axis}` in the protocol; a value "
                             "that is not run is judged nowhere.")
        truth = (spec.get("known_value") or {}).get("true_value")
        if isinstance(truth, str) and truth not in axes and fixed_value(truth, fixed) is None:
            out.append(f"The metric `{spec['id']}` declares its true value as `{truth}`, which is neither a threshold, a "
                       "constant nor a grid parameter of the protocol, so FI cannot measure its uncertainty against it; "
                       "give the number, or the name of the threshold, constant or grid parameter that holds it.")
    return out


def multiplier_unstated(protocol: dict[str, Any] | None) -> list[str]:
    """The ids of the metrics that declare a standard error and an interval for a known true value but no
    ``degrees_of_freedom``: FI counts their coverage, but it cannot hold the interval's multiplier (t or normal) to the
    one the design chose, so a multiplier that does not match the error model passes. One id each, in the declared order."""
    out = []
    for spec in declared(protocol):
        kv = spec.get("known_value") or {}
        if kv and "standard_error" in kv and "interval" in kv and "degrees_of_freedom" not in kv:
            out.append(str(spec["id"]))
    return out


#: The optional parts of a metric that :func:`repair_parts` leaves off, rather than the metric, when they cannot be read.
#: Tried in this order, so a largest keeps its `over` when only its `select_by` or its `known_value` is at fault.
_PARTS_LEFT_OFF = (("select_by",), ("over", "select_by"), ("known_value", "undefined_when"),
                   ("known_value", "undefined_when", "select_by"), ("known_value", "undefined_when", "over", "select_by"))


def repair_parts(metrics: Any) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], list[str]]:
    """``(the specs that pass, the metrics kept without a part, a sentence per metric left out)``: :func:`normalize`
    entry by entry, for a draft. A live plan declared one metric of a kind FI has no estimator for (`count`) beside valid
    ones, and the strict check threw the whole list away with it. A metric whose ``known_value``, ``undefined_when``,
    ``over`` or ``select_by`` could not be read stays without that part (a mean that says what it is ``over`` stays a
    mean); it is listed as ``(id, the parts left off, why)``, not as left out."""
    if isinstance(metrics, dict):
        metrics = [metrics]
    if not isinstance(metrics, list):
        return [], [], [normalize(metrics)[1] or "`protocol.metrics` is not a list"]
    kept: list[dict[str, Any]] = []
    partial: list[tuple[str, str, str]] = []
    dropped: list[str] = []
    # A `given` names another metric, so the metrics it can name are checked first, whatever the order they came in.
    ordered = [m for m in metrics if not (isinstance(m, dict) and m.get("given"))] + [
        m for m in metrics if isinstance(m, dict) and m.get("given")
    ]
    for item in ordered:
        clean, why = normalize(kept + [item])
        for off in _PARTS_LEFT_OFF if clean is None and isinstance(item, dict) else ():
            # the metric stands without the parts that could not be read, the fewest that let it stand; they are said
            if not any(k in item for k in off):
                continue
            again, _ = normalize(kept + [{k: v for k, v in item.items() if k not in off}])
            if again is not None:
                parts = " and ".join(f"`{k}`" for k in off if k in item)
                partial.append((str(item.get("id", "")), parts, why or ""))
                clean = again
                break
        if clean is None:
            dropped.append(why or "a `protocol.metrics` entry could not be checked")
        else:
            kept = clean
    return kept, partial, dropped


def proportion_ids(protocol: dict[str, Any] | None) -> frozenset[str]:
    """The ids the protocol declares as metrics of kind ``proportion`` over every run (a 0/1 outcome of each trial): the one
    list that says which results get a binomial (Wilson) interval. Nothing is read from the values a trial gave."""
    metrics = protocol.get("metrics") if isinstance(protocol, dict) else None
    if not metrics:
        return frozenset()
    kept, _dropped = repair(metrics)
    return frozenset(str(m["id"]) for m in kept if m.get("kind") == "proportion" and not m.get("given"))


def repair(metrics: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """``(the specs that pass, a sentence per problem)``: :func:`repair_parts` with the notes of the metrics kept without a
    part and of the metrics left out in one list. Say them apart with :func:`repair_parts`."""
    kept, partial, dropped = repair_parts(metrics)
    return kept, [f"{why}; the metric is kept without it" for _i, _p, why in partial] + dropped


def shares_draws(protocol: dict[str, Any] | None, quest_root: Path | str | None = None) -> bool:
    """Whether trial ``t`` of every setting runs on one seed (common random numbers): the plan says so with
    ``protocol.shared_draws: true``. That alone decides it (the metric marked ``paired`` only says the analysis
    compares the settings trial by trial, and that is read only when the draws are shared). A missing ``shared_draws``
    is false, except for a quest begun before the field existed: its ``code/study.json`` was written with
    ``paired: true`` and records the seeds it ran, which a resumed quest keeps (``quest_root`` names the quest)."""
    if not isinstance(protocol, dict):
        return False
    if protocol.get("shared_draws") is not None:
        return protocol["shared_draws"] is True
    if quest_root is None:
        return False
    try:
        study = json.loads((Path(quest_root) / "code" / "study.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(study, dict) and study.get("paired") is True


def result_forms(ident: str) -> tuple[str, ...]:
    """The names a run may return a metric under: the number itself, or the counts or values it is estimated from (the
    forms :func:`_settings` reads)."""
    return (ident, f"{ident}_count", f"{ident}_total", f"{ident}_values")


def declared(protocol: dict[str, Any] | None, quest_root: Path | str | None = None) -> list[dict[str, Any]]:
    """The valid metric specs of a protocol (an entry that is not a mapping with an id and a kind is left out). A spec is
    ``paired`` (a contrast joins the settings' trials by number) only when the settings share their draws
    (:func:`shares_draws`, the same answer the trial seeds follow); otherwise their trials are independent and are not
    joined."""
    items = protocol.get("metrics") if isinstance(protocol, dict) else None
    clean, _why = normalize(items) if items is not None else ([], None)
    shared = shares_draws(protocol, quest_root)
    return [{**spec, "paired": bool(spec.get("paired")) and shared} for spec in clean or []]


def _cluster_key(spec: dict[str, Any]) -> str | None:
    cluster = spec.get("cluster")
    if cluster is True:
        return f"{spec['id']}_clusters"
    return cluster if isinstance(cluster, str) and cluster.strip() else None


def _walk(obj: Any, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    """Every scalar number and list in a nested mapping, by path (``_seed`` at the top level is skipped)."""
    found: dict[tuple[str, ...], Any] = {}
    if not isinstance(obj, dict):
        return found
    for k, v in obj.items():
        if not prefix and k == "_seed":
            continue
        path = prefix + (str(k),)
        if isinstance(v, dict):
            found.update(_walk(v, path))
        elif isinstance(v, bool):
            continue
        elif isinstance(v, (int, float)) or isinstance(v, list):
            found[path] = v
    return found


def _numbers(value: Any) -> list[float] | None:
    if isinstance(value, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
        return [float(x) for x in value]
    return None


def undeclared(replicates: list[dict[str, Any]], specs: list[dict[str, Any]]) -> list[str]:
    """The metrics whose estimator matters (a proportion reported with counts, or numbers reported as ``<name>_values``) that
    no spec covers."""
    ids = {s["id"] for s in specs}
    names: set[str] = set()
    for replicate in replicates[:1]:
        for path in _walk(replicate):
            leaf = path[-1]
            for suffix in ("_count", "_total", "_values"):
                if leaf.endswith(suffix) and len(leaf) > len(suffix):
                    names.add(leaf[: -len(suffix)])
    return sorted(names - ids)


def _settings(replicates: list[dict[str, Any]], spec: dict[str, Any]) -> dict[tuple[str, ...], dict[str, Any]]:
    """Per setting (the mapping that holds the metric), what every seed reported for it: counts, values, clusters."""
    ident = spec["id"]
    cluster_key = _cluster_key(spec)
    walked = [_walk(r) for r in replicates]
    parents: set[tuple[str, ...]] = set()
    for path in walked[0]:
        if path[-1] in result_forms(ident):
            parents.add(path[:-1])
    out: dict[tuple[str, ...], dict[str, Any]] = {}
    for parent in sorted(parents):
        per_seed = []
        for w in walked:
            per_seed.append({
                "count": w.get(parent + (f"{ident}_count",)), "total": w.get(parent + (f"{ident}_total",)),
                "values": _numbers(w.get(parent + (f"{ident}_values",))),
                "clusters": w.get(parent + (cluster_key,)) if cluster_key else None,
                "pair_id": w.get(parent + (f"{ident}_pair_id",)),
            })
        out[parent] = {"per_seed": per_seed}
    return out


def _pooled(setting: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Counts, values and cluster ids of one setting pooled over the seeds; ``problem`` says what the design needs and lacks."""
    rows = setting["per_seed"]
    proportion = spec["kind"] == "proportion"
    out: dict[str, Any] = {"values": None, "clusters": None, "k": None, "n": None, "problem": None}
    if all(isinstance(r["values"], list) for r in rows):
        out["values"] = [x for r in rows for x in r["values"]]
        out["by_seed"] = [r["values"] for r in rows]
    if proportion:
        if all(isinstance(r["count"], (int, float)) and isinstance(r["total"], (int, float)) for r in rows):
            k, n = sum(r["count"] for r in rows), sum(r["total"] for r in rows)
            if float(k).is_integer() and float(n).is_integer() and 0 <= k <= n and n > 0:
                out["k"], out["n"] = int(k), int(n)
        elif out["values"] is not None and all(v in (0.0, 1.0) for v in out["values"]) and out["values"]:
            out["k"], out["n"] = int(sum(out["values"])), len(out["values"])
        if out["n"] is None:
            out["problem"] = f"no `{spec['id']}_count`/`{spec['id']}_total` (or 0/1 `{spec['id']}_values`) in every seed"
    elif out["values"] is None:
        out["problem"] = f"no `{spec['id']}_values` in every seed"
    if _cluster_key(spec):
        if all(isinstance(r["clusters"], list) for r in rows) and out["values"] is not None:
            out["clusters"] = [f"s{i}:{c}" for i, r in enumerate(rows) for c in r["clusters"]]
            if len(out["clusters"]) != len(out["values"]):
                out["clusters"], out["problem"] = None, f"`{_cluster_key(spec)}` is not the same length as `{spec['id']}_values`"
        else:
            out["problem"] = out["problem"] or f"a cluster design needs `{spec['id']}_values` and `{_cluster_key(spec)}` in every seed"
    if spec.get("paired") and out["values"] is None:
        out["problem"] = out["problem"] or f"a paired design needs `{spec['id']}_values` (one value per trial, the same trials in every setting) in every seed"
    if spec.get("paired") and out["values"] is not None:
        # An explicit `<id>_pair_id` per seed lets the contrast JOIN trial i of one setting to trial i of the
        # other by the id the script gave them, instead of trusting that both settings' lists happen to be in
        # the same order (a script that iterates a dict, or reorders for its own reasons, would otherwise
        # silently mismatch pairs and still produce a p-value). Three states, not two: no pair_id anywhere
        # (None -- legitimate, falls back to position); a well-formed pair_id in every seed with no id
        # repeated within a single seed's own list (the list itself, usable for the join); or pair_id given
        # but malformed somewhere -- wrong length, or an id that appears twice in the SAME seed's list (which
        # would let `dict(zip(ids, values))` silently drop a real observation) -- "invalid", a sentinel
        # distinct from None so a partially/incorrectly supplied pair_id is refused, not silently ignored.
        lists = [r["pair_id"] for r in rows]
        if all(x is None for x in lists):
            out["by_seed_pair_id"] = None
        elif all(
            isinstance(x, list) and len(x) == len(r["values"]) and len(set(x)) == len(x)
            for x, r in zip(lists, rows)
        ):
            out["by_seed_pair_id"] = lists
        else:
            out["by_seed_pair_id"] = "invalid"
    return out


def _estimate(pooled: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any] | None:
    if pooled["problem"]:
        return None
    proportion = spec["kind"] == "proportion"
    if _cluster_key(spec):
        ci = _stats.cluster_bootstrap_interval(pooled["values"], pooled["clusters"])
        if ci is None:
            return None
        return {"estimate": ci["mean"], "ci_lower": ci["ci_lower"], "ci_upper": ci["ci_upper"], "n_clusters": ci["n_clusters"],
                "n_observations": ci["n_observations"], "estimator": "cluster_bootstrap"}
    if proportion:
        wilson = _stats.wilson_interval(pooled["k"], pooled["n"])
        if wilson is None:
            return None
        return {"estimate": pooled["k"] / pooled["n"], "ci_lower": wilson[0], "ci_upper": wilson[1], "n_trials": pooled["n"], "estimator": "wilson_pooled_counts"}
    values = pooled["values"]
    ci = _stats.mean_interval(values)
    if ci is None:
        return None
    return {"estimate": sum(values) / len(values), "ci_lower": ci[0], "ci_upper": ci[1], "n_values": len(values), "estimator": "t_pooled_values"}


def _contrast(a: dict[str, Any], b: dict[str, Any], spec: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """``(result, None)`` or ``(None, why it is not supported)``."""
    for pooled in (a, b):
        if pooled["problem"]:
            return None, pooled["problem"]
    paired, clustered, proportion = bool(spec.get("paired")), bool(_cluster_key(spec)), spec["kind"] == "proportion"
    if paired and clustered:
        return None, "a paired design over clusters is not supported"
    if paired:
        ids_a, ids_b = a.get("by_seed_pair_id"), b.get("by_seed_pair_id")
        if ids_a == "invalid" or ids_b == "invalid":
            return None, "a paired design's `<id>_pair_id` was given but is malformed (wrong length, or repeats an id within one setting's own seed)"
        if (ids_a is None) != (ids_b is None):
            return None, "a paired design's `<id>_pair_id` was given by only one setting; both settings must give it, or neither"
        diffs: list[float] = []
        id_verified = ids_a is not None  # both None or both valid lists, by the checks above
        if id_verified:
            for sa, pa, sb, pb in zip(a["by_seed"], ids_a, b["by_seed"], ids_b):
                if set(pa) != set(pb):
                    return None, "a paired design's `<id>_pair_id` names different trials in the two settings in the same seed"
                by_id_a, by_id_b = dict(zip(pa, sa)), dict(zip(pb, sb))
                diffs.extend(by_id_a[pid] - by_id_b[pid] for pid in pa)
        else:
            for va, vb in zip(a["by_seed"], b["by_seed"]):
                if len(va) != len(vb):
                    return None, "a paired design needs the same number of trials in both settings in every seed"
                diffs.extend(x - y for x, y in zip(va, vb))
        result = _stats.paired_permutation_test(diffs)
        if result is not None:
            result["paired_id_verified"] = id_verified
        return result, None
    if clustered:
        return _stats.cluster_bootstrap_difference(a["values"], a["clusters"], b["values"], b["clusters"]), None
    if proportion:
        return _stats.two_proportion_test(a["k"], a["n"], b["k"], b["n"]), None
    return _stats.two_sample_mean_test(a["values"], b["values"]), None


# The statistics of one set of results are worked out once. The analysis and the evidence record (written again after the
# paper is delivered) read the same results with the same protocol; a large study takes tens of minutes to work out. The
# latest answers (a few, newest first) are kept in the quest's ``.fi`` folder under a hash of everything they were computed
# from: the results, the specs, and the source of the estimators themselves, so a resumed quest never gets an answer of
# older code. A rerun changes the results, so the hash, so it is worked out again.
STATISTICS_RECORD = ".fi/statistics_cache.json"
_KEPT_ANSWERS = 4
_source_hash_value: str | None = None


def _source_hash() -> str:
    """A hash of the source of this module and of the estimators it calls (computed once per process)."""
    global _source_hash_value
    if _source_hash_value is None:
        digest = hashlib.sha256()
        from . import extremes as _extremes

        for path in (Path(__file__), Path(_stats.__file__), Path(_extremes.__file__)):
            try:
                digest.update(path.read_bytes())
            except OSError:
                digest.update(str(time.time()).encode())  # unreadable source: never match an older answer
        _source_hash_value = digest.hexdigest()
    return _source_hash_value


def _inputs_key(replicates: list[dict[str, Any]], specs: list[dict[str, Any]], declared_contrasts: list[Any],
                extremes: Any = None) -> str | None:
    try:
        text = json.dumps([_source_hash(), replicates, specs, declared_contrasts, extremes], sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _kept_entries(quest_root: Path | str) -> list[dict[str, Any]]:
    try:
        record = json.loads((Path(quest_root) / STATISTICS_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = record.get("entries") if isinstance(record, dict) else None
    return [e for e in entries if isinstance(e, dict) and isinstance(e.get("statistics"), dict)] if isinstance(entries, list) else []


def _kept_statistics(quest_root: Path | str | None, key: str | None) -> dict[str, Any] | None:
    if quest_root is None or key is None:
        return None
    return next((e["statistics"] for e in _kept_entries(quest_root) if e.get("key") == key), None)


def _keep_statistics(quest_root: Path | str | None, key: str | None, computed: dict[str, Any]) -> None:
    if quest_root is None or key is None:
        return
    path = Path(quest_root) / STATISTICS_RECORD
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    entries = [{"key": key, "statistics": computed}] + [e for e in _kept_entries(quest_root) if e.get("key") != key]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"entries": entries[:_KEPT_ANSWERS]}), encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError):
        try:
            tmp.unlink()
        except OSError:
            pass  # a cache that cannot be written only costs the time again


_PROGRESS_EVERY_SECONDS = 30.0
_PROGRESS_EVERY_CONTRASTS = 50


def statistics(
    replicates: list[dict[str, Any]], protocol: dict[str, Any] | None, *, progress: Callable[[str], None] | None = None,
    quest_root: Path | str | None = None,
) -> dict[str, Any]:
    """What the declared metrics estimate, and every pairwise contrast between the settings of a factor, with the p-values of
    each family adjusted together. ``{}`` when the protocol declares no metric.

    ``progress`` receives one plain line ("[evidence] statistics: k of n contrasts") at most every ~30 seconds or 50
    contrasts, so a long run is not silent; without it the line goes to the ``frontier_insight.metric_spec`` logger."""
    specs = declared(protocol, quest_root)
    if not specs or not replicates or not all(isinstance(r, dict) for r in replicates):
        return {}
    say = progress or logging.getLogger("frontier_insight.metric_spec").info
    estimates: dict[str, dict[str, Any]] = {}
    contrasts: list[dict[str, Any]] = []
    unsupported: list[dict[str, str]] = []
    declared_contrasts = protocol.get("contrasts") if isinstance(protocol, dict) and isinstance(protocol.get("contrasts"), list) else []
    # A result declared largest or smallest is FI's own computation over its candidates, from FI's trial record
    # (core/extremes.py); it is never bootstrapped as a mean, and two settings' values are compared by separation, not by a
    # two-sample test.
    extreme_specs = [s for s in specs if s["kind"] in EXTREME_KINDS]
    specs = [s for s in specs if s["kind"] not in EXTREME_KINDS]
    found_extremes: dict[str, Any] = {}
    from . import extremes as _extremes

    if extreme_specs and quest_root is not None:
        from . import trial_table as _trial_table

        cells = _trial_table._record(Path(quest_root))
        found_extremes = _trial_table.extremes_of(cells, protocol) if cells else {}
    key = _inputs_key(replicates, specs, declared_contrasts, found_extremes) if quest_root is not None else None
    kept = _kept_statistics(quest_root, key)
    if kept is not None:
        say("[evidence] statistics: the results are unchanged since they were last worked out; that answer is used")
        return kept
    any_prespecified = False
    for spec in extreme_specs:
        entry = found_extremes.get(spec["id"])
        if not entry:
            unsupported.append({"id": spec["id"], "reason": (
                f"`{spec['id']}` is a declared {spec['kind']}: FI computes it from its own trial record, which is not in "
                "reach here")})
            continue
        for label, g in (entry.get("groups") or {}).items():
            if g.get("how") is None:
                unsupported.append({"id": f"{spec['id']} @ {label}", "reason": str(g.get("why") or "no candidate")})
                continue
            if g["how"] == "no_interval":  # a value, and no estimate with an interval
                unsupported.append({"id": f"{spec['id']} @ {label}", "reason": _extremes.no_interval_words(g)})
                continue
            # "at least" / "at most": the estimate is the bound FI reports; the point it comes from was picked on the same
            # data, so it is kept under that name and never as the estimate
            bound = g["how"] in ("at_least", "at_most")
            count = g["how"] == "count"  # 0 or 1 in every run: its value, with no interval
            estimates[f"{spec['id']} @ {label}"] = {
                "estimate": g.get("bound") if bound else g["value"], "ci_lower": None if count else g.get("low"),
                "ci_upper": None if count else g.get("high"),
                "how": g["how"], "m": g.get("m"), "estimator": f"declared_{spec['kind']}", "kind": spec["kind"],
                "cluster": None, "paired": False, "says": _extremes.says(g),
                **({"point_picked_on_the_same_data": g["value"]} if bound else {})}
    all_settings = [_settings(replicates, spec) for spec in specs]
    total_contrasts = 0
    for spec, found in zip(specs, all_settings):
        wanted_pairs = {
            frozenset((str(c.get("a")), str(c.get("b"))))
            for c in declared_contrasts if isinstance(c, dict) and c.get("metric") == spec["id"]
        }
        by_factor: dict[tuple[str, ...], list[str]] = {}
        for path in found:
            if path:
                by_factor.setdefault(path[:-1], []).append(path[-1])
        for labels in by_factor.values():
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    if not wanted_pairs or frozenset((labels[i], labels[j])) in wanted_pairs:
                        total_contrasts += 1
    started = last_said = time.monotonic()
    done = 0
    for spec, settings in zip(specs, all_settings):
        if not settings:
            unsupported.append({"id": spec["id"], "reason": f"`{spec['id']}` does not appear in the results"})
            continue
        pooled = {path: _pooled(s, spec) for path, s in settings.items()}
        for path, p in pooled.items():
            label = ".".join(path + (spec["id"],))
            est = _estimate(p, spec)
            if est is None:
                unsupported.append({"id": label, "reason": p["problem"] or "too few observations for an interval"})
            else:
                estimates[label] = {**est, "kind": spec["kind"], "cluster": _cluster_key(spec), "paired": bool(spec.get("paired"))}
        # A protocol may prespecify exactly which pairs to compare (protocol.contrasts:
        # [{"metric": <id>, "a": <setting>, "b": <setting>}, ...]) instead of leaving every
        # pairwise comparison of a factor's settings to be generated after the fact -- the audit's
        # point that an unplanned contrast set inflates the family (and lets a post-hoc "significant"
        # pair be picked from many) rather than testing what was decided before the results were
        # seen. Falls back to every pairwise comparison when the protocol names none for this metric.
        wanted = {
            frozenset((str(c.get("a")), str(c.get("b"))))
            for c in declared_contrasts if isinstance(c, dict) and c.get("metric") == spec["id"]
        }
        prespecified = bool(wanted)
        any_prespecified = any_prespecified or prespecified
        matched_wanted: set[frozenset[str]] = set()
        groups: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
        for path in pooled:
            if path:
                groups.setdefault(path[:-1], []).append(path)
        for factor, members in sorted(groups.items()):
            members.sort()
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a_label, b_label = members[i][-1], members[j][-1]
                    pair = frozenset((a_label, b_label))
                    if prespecified and pair not in wanted:
                        continue
                    matched_wanted.add(pair)
                    result, why = _contrast(pooled[members[i]], pooled[members[j]], spec)
                    done += 1
                    now = time.monotonic()
                    if now - last_said >= _PROGRESS_EVERY_SECONDS or (done % _PROGRESS_EVERY_CONTRASTS == 0 and done < total_contrasts):
                        last_said = now
                        say(f"[evidence] statistics: {done} of {total_contrasts} contrasts ({int(now - started)} s)")
                    tag = f"{'.'.join(factor)}: {a_label} vs {b_label}"
                    if result is None:
                        unsupported.append({"id": f"{spec['id']} {tag}", "reason": why or "too few observations"})
                        continue
                    contrasts.append({
                        "metric": spec["id"], "factor": ".".join(factor), "a": a_label, "b": b_label,
                        "family": str(spec.get("family") or DEFAULT_FAMILY), "prespecified": prespecified, **result,
                    })
        # A prespecified pair that names no real setting at all (a typo in `a`/`b`) would otherwise silently
        # produce zero contrasts with nothing to say why -- named here instead of failing quietly.
        for pair in wanted - matched_wanted:
            unsupported.append({
                "id": f"{spec['id']} {' vs '.join(sorted(pair))}",
                "reason": "protocol.contrasts names this pair, but no setting in the results matches both sides of it",
            })
    # A protocol.contrasts entry naming a metric id that matches none of the declared specs (a typo, e.g.
    # "outbrek_probability") would otherwise be silently ignored -- every real metric would then fall back to
    # all-pairwise with `contrasts_prespecified: false`, indistinguishable from a protocol that simply chose not
    # to prespecify anything for it.
    known_ids = {s["id"] for s in specs}
    for c in declared_contrasts:
        if isinstance(c, dict) and c.get("metric") is not None and c.get("metric") not in known_ids:
            unsupported.append({
                "id": f"protocol.contrasts: {c.get('metric')!r}",
                "reason": "names a metric id that matches none of the protocol's declared metric specs",
            })
    families: dict[str, list[int]] = {}
    for idx, c in enumerate(contrasts):
        families.setdefault(c["family"], []).append(idx)
    for members in families.values():
        adjusted = _stats.holm_adjust([contrasts[i]["p"] for i in members])
        for i, p_adj in zip(members, adjusted):
            contrasts[i]["p_holm"] = p_adj
            contrasts[i]["significant_after_holm"] = bool(p_adj < 0.05)
            contrasts[i]["comparisons_in_family"] = len(members)
    computed = {
        "specs": [{k: v for k, v in s.items() if k in ("id", "estimand", "kind", "unit", "cluster", "paired", "family")}
                  for s in specs + extreme_specs],
        "estimates": estimates,
        "contrasts": contrasts,
        "unsupported": unsupported,
        "undeclared": undeclared(replicates, specs + extreme_specs),
        "contrasts_prespecified": any_prespecified,
        "compared_by_separation": [s["id"] for s in extreme_specs],
    }
    _keep_statistics(quest_root, key, computed)
    return computed


def coverage_gaps(protocol: dict[str, Any] | None, replicates: list[dict[str, Any]], computed: dict[str, Any] | None) -> list[str]:
    """What keeps the statistics from being called adequate, one sentence each (for the evidence level)."""
    gaps: list[str] = []
    if not declared(protocol):
        if replicates and undeclared(replicates, []):
            gaps.append(
                "the protocol declares no metric specs, so the estimators (independence, pairing, clustering, proportion or mean) were "
                "guessed from the names in RESULT_JSON"
            )
        return gaps
    computed = computed or {}
    if computed.get("undeclared"):
        gaps.append("no metric spec covers " + ", ".join(computed["undeclared"][:5]) + ": its estimator was guessed from the names in RESULT_JSON")
    if computed.get("unsupported"):
        first = computed["unsupported"][0]
        gaps.append(f"{len(computed['unsupported'])} estimate(s) or contrast(s) could not be made (first: {first['id']}: {first['reason']})")
    by_position = [c for c in computed.get("contrasts") or [] if c.get("paired_id_verified") is False]
    if by_position:
        gaps.append(
            f"{len(by_position)} paired contrast(s) joined the two settings' trials by their position in the lists, not by "
            "a pair id (`<id>_pair_id`): a trial missing or out of order pairs the wrong trials"
        )
    if computed.get("contrasts") and not computed.get("contrasts_prespecified"):
        gaps.append(
            "the protocol names no prespecified contrasts, so every pairwise comparison of each factor's settings was "
            "computed after the fact (protocol.contrasts can fix the comparisons before the results are seen)"
        )
    if replicates:
        from .run_manifest import strata_coverage  # the manifest check reads strata the same way

        gaps.extend(strata_coverage(protocol, replicates[0]))
    return gaps


def missing_pair_ids(protocol: dict[str, Any] | None, result_json: Any, quest_root: Path | str | None = None) -> list[str]:
    """The paired metrics whose per-trial values the results print with no ``<id>_pair_id`` beside them: one sentence
    each. Without an id a paired comparison can only join trials by position (``rigor_profile: research`` stops for
    this; otherwise it is a gap in the evidence)."""
    paired = [spec["id"] for spec in declared(protocol, quest_root) if spec.get("paired")]
    lacking: set[str] = set()

    def walk(node: Any) -> None:
        # Looked for in each mapping on its own: one setting's ids do not stand for another setting's missing ones. A
        # single value (a setting run once) has nothing to pair.
        if isinstance(node, dict):
            for mid in paired:
                values = node.get(f"{mid}_values")
                if isinstance(values, list) and len(values) > 1 and f"{mid}_pair_id" not in node:
                    lacking.add(mid)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node[:200]:
                walk(value)

    walk(result_json)
    out = []
    for mid in paired:
        if mid in lacking:
            out.append(
                f"the paired metric `{mid}` prints `{mid}_values` with no `{mid}_pair_id` beside them: print, beside "
                f"each `{mid}_values`, the trial each value came from as `{mid}_pair_id` (FI_TRIALS gives it: "
                f"`metrics[...][\"trials\"]`), so the two settings' trials are joined by id, not by position"
            )
    return out
